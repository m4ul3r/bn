from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import re
import shlex
import unicodedata
from typing import Any, Callable, Iterator, Sequence

from .target_hint import instance_option, open_target_lines, target_option, target_row
from .transport import BridgeError

# FAILED_MUTATION_STATUSES is DEFINED in `mutation_statuses`, a stdlib-only leaf
# module symlinked into the bridge package, and re-exported here. Two owners is
# how #777 happened: this module classified the statuses while the BRIDGE
# produced them from its own narrower inline copy, so a `_verify_*` raising
# anything outside that copy would silently skip the revert-on-failure path.
# Re-exported under this name because CLAUDE.md documents it here and tests pin
# `bn.formatters.FAILED_MUTATION_STATUSES`.
from .mutation_statuses import FAILED_MUTATION_STATUSES  # noqa: E402,F401

# Text cells must not inject terminal controls, rows, or invisible direction
# changes. Keep printable Unicode intact; JSON output never uses this helper.
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\xad]|[^\x00-\xff]")


def _escape_control_chars(text: Any) -> str:
    def escape(match: re.Match[str]) -> str:
        char = match.group()
        if char in ("\n", "\r", "\t"):
            return {"\n": "\\n", "\r": "\\r", "\t": "\\t"}[char]
        if unicodedata.category(char) not in ("Cc", "Cf", "Zl", "Zp"):
            return char
        code = ord(char)
        return (f"\\x{code:02x}" if code <= 0xff else
                f"\\u{code:04x}" if code <= 0xffff else f"\\U{code:08x}")

    return _CONTROL_CHAR_RE.sub(escape, str(text))


def _render_fallback_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, sort_keys=True)


def _render_function_bundle_text(value: Any) -> str:
    """`bundle function` is a composite JSON artifact (function info + decompile +
    IL + xrefs + types) with no compact text form. Without a renderer the explicit
    --format text path emitted a single line of escaped JSON; pretty-print it with
    a note instead so a text-defaulting agent gets something readable (#362)."""
    if not isinstance(value, (dict, list)):
        return _render_fallback_text(value)
    try:
        body = json.dumps(value, indent=2, sort_keys=True)
    except (TypeError, ValueError):
        return _render_fallback_text(value)
    return ("# function bundle: composite JSON (use --format json for machine "
            "consumption)\n" + body)


def _as_dict(value: Any) -> dict[str, Any]:
    """Coerce a nested field to a dict for safe ``.get()`` chains.

    A renderer that does ``_field_dict(value, "function")`` still crashes when the
    field is present but a NON-dict (a string/list from a malformed or future
    bridge result), because the non-dict is truthy and reaches ``.get()``. This
    returns ``{}`` for anything that isn't a dict so the renderer degrades to
    placeholder text instead of an AttributeError (#101)."""
    return value if isinstance(value, dict) else {}


def _skew_note(*fields: str) -> str:
    """Disclose a container field that was PRESENT but held a value of the WRONG
    shape, instead of rendering it as if it were empty.

    ``_as_dict`` stops the AttributeError, but coercing a malformed
    field to ``{}``/``[]`` makes the row render byte-identically to a genuinely
    empty result: the caller reads a confident "nothing here" and cannot tell
    the payload was unusable. Base raised loudly, so degrading must stay loud --
    an undetectable wrong answer is worse than the crash it replaced (#619)."""
    plural = "s" if len(fields) > 1 else ""
    return (f"! malformed {', '.join(_escape_control_chars(f) for f in fields)} field{plural}: not the expected "
            "shape -- the rows or counts it carries may be missing or partial "
            "(use --format json)")


# The field names a renderer coerced away during the CURRENT render. Recorded at
# the coercion itself rather than declared per renderer: a declaration only ever
# sees the renderer's own top-level payload, so a container coerced on a nested
# dict, on a list ELEMENT, or inside a helper the renderer hands its whole
# payload to stayed silent -- which is how the first two attempts at this fix
# each closed the instances they enumerated and left the class open (#619).
_SKEWED_FIELDS: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "_skewed_fields", default=None)


def _record_skew(field: str) -> None:
    """Note one skewed field for the enclosing ``@_discloses`` render, if any.

    A no-op outside a render (the JSON path, a summary transform, a unit call to
    a helper), so coercion helpers stay usable everywhere."""
    seen = _SKEWED_FIELDS.get()
    if seen is not None and field not in seen:
        seen.append(field)


def _field_list(source: Any, *keys: str) -> list[Any]:
    """``source[key]`` as a list, recording the skew when the key is PRESENT but
    holds something that is neither ``None`` nor a list, at ANY depth.

    Three states, and the return value alone cannot carry all three -- it is a
    list, so ABSENT and PRESENT-AND-EMPTY both arrive as ``[]``. A renderer that
    must tell them apart asks ``_field_present``; it must never re-derive the
    answer from the raw payload, because a second definition of PRESENT drifts
    from this one (a round-6 repair did exactly that, and fabricated a count row
    for an explicit null). ABSENT is a missing key OR an explicit null -- nothing
    was claimed. PRESENT-AND-EMPTY is a real result: we looked and found none.
    PRESENT-BUT-WRONG-SHAPE is a skew to disclose. Testing the raw value for
    TRUTH instead of presence collapsed the third into the first for every FALSY
    wrong shape -- ``0``, ``""``, ``False``, a ``{}`` where a list belongs --
    which rendered a payload the renderer could not use as a confident empty
    result (#619).

    Extra ``keys`` are retained aliases (#651): the first that actually holds a
    non-empty list wins. ``source.get("items") or source.get("locals")`` instead
    short-circuits on a truthy MALFORMED canonical key, so the alias holding the
    real rows was never consulted and the renderer reported a confident empty
    listing (#619)."""
    src = _as_dict(source)
    rows: list[Any] = []
    for key in keys:
        if key not in src:
            continue
        raw = src[key]
        if isinstance(raw, list):
            if raw and not rows:
                rows = raw
        elif raw is not None:
            _record_skew(key)
    return rows


def _field_dict(source: Any, key: str) -> dict[str, Any]:
    """``source[key]`` as a dict, recording the skew when the key is PRESENT but
    holds something that is neither ``None`` nor a dict, at ANY depth. The dict
    mirror of ``_field_list``, including its three-state distinction (#619)."""
    src = _as_dict(source)
    if key not in src:
        return {}
    raw = src[key]
    if isinstance(raw, dict):
        return raw
    if raw is not None:
        _record_skew(key)
    return {}


# Two questions a renderer can ask about a container field, and they are NOT the
# same one. Both live here so a call site names which it means instead of
# spelling its own test: the whole defect class this module keeps re-growing is
# a SECOND place deciding a question the choke point already decides, which then
# drifts. A renderer that spelled PRESENT as ``key in source`` disagreed with the
# helpers about an explicit null and printed a confident zero for a payload that
# had claimed nothing (#619).
def _field_present(source: Any, key: str) -> bool:
    """Did ``source[key]`` CLAIM anything? The key is there AND is not an
    explicit null -- the same reading ``_field_list``/``_field_dict`` use, so
    "we looked and found none" is distinguishable from "nothing was said"."""
    src = _as_dict(source)
    return key in src and src[key] is not None


def _field_declared(source: Any, key: str) -> bool:
    """Does the ENVELOPE carry ``key`` at all, null included? A different
    question: it decides which SHAPE of payload arrived (a paged envelope versus
    a bare list, a callgraph with a callees section versus one without), not
    whether that field has contents. Null counts here and does not count for
    ``_field_present`` -- that is the distinction, stated once (#619)."""
    return key in _as_dict(source)


def _field_skewed(key: str) -> bool:
    """Was ``source[key]`` PRESENT but the WRONG SHAPE? The THIRD question, and
    the choke point is the only thing that can answer it.

    ``_field_list``/``_field_dict`` return the same empty container for a field
    that was genuinely empty and for one they could not use, and
    ``_field_present`` is True for both -- so a renderer that wanted "unusable"
    and spelled it ``_field_present`` was a SECOND decider over a question this
    module had already decided, and it answered wrong on the WELL-FORMED input:
    an empty ``definition`` object rendered as a raw Python repr where the
    diagnostic belonged, with nothing disclosed because nothing was wrong. This
    reads the record the choke point just wrote, so there is one answer (#619).

    Only meaningful inside a ``@_discloses`` boundary and after the read: a
    renderer asks it about a key it has already taken through the choke point.
    """
    return key in (_SKEWED_FIELDS.get() or ())


def _count_field(source: Any, key: str) -> int:
    """``source[key]`` as a count, recording the skew when the key is PRESENT but
    holds something no count can be read out of.

    The count sibling of ``_field_list``/``_field_dict``, and it exists for both
    of that pair's failure modes at once. ``int(source.get(key) or 0)`` RAISED on
    a string or a container -- each of `go rename`'s six counters cost the WHOLE
    summary, where the same payload with the counter ABSENT rendered cleanly --
    and quietly answering ``0`` instead is the other half of the same bug: a
    fabricated zero is indistinguishable from a real one, and a zero on this op
    is exactly the "nothing changed, don't save" reading that #683 discarded a
    rename batch to. A numeric string or an INTEGRAL float still reads, as it
    always did; anything else is a skew for the enclosing boundary to disclose
    (#619) -- including a NON-FINITE number, which JSON can spell (``1e999``
    decodes to ``inf``, and ``json.dumps`` round-trips it as ``Infinity``) and
    ``int()`` answers with an ``ArithmeticError``. That is refused like any
    other unreadable shape rather than costing the whole render.

    And the value must STATE the integer it is read as (#866). A bare
    ``int(raw)`` TRUNCATES every shape that carries a fraction -- ``1.5``,
    ``Decimal("2.5")``, ``Fraction(7, 2)`` -- so a header rendered ``arg[1]``
    for a payload that said ``1.5``: not a disclosure of a skew but a confident,
    plausible number the producer never wrote, which is worse than the ``?``
    the same reader gives a dict. Same rule the flag sibling applies to a
    non-flag: read it only when the value IS the thing being read.

    Two ways a count can be stated, and only two. It IS the integer (``2.0``,
    ``Decimal("2")``, ``Fraction(4, 2)``), or its TEXT reads back as one --
    whatever Python's own numeric parsers accept, because the numeric-string
    contract is about a producer that SPELLS counts as text: ``"2"``, and
    equally the honest spellings a canonical-rendering comparison used to
    reject (``"+2"``, ``"02"``, ``"0002"``, ``"-02"``, ``"+0"``, ``"1_0"``,
    ``" 2 "``), plus a text spelling of the integral VALUE (``"2.0"``,
    ``"2e0"``). A fraction is still refused in every spelling (``1.5``,
    ``"1.5"``, ``Decimal("2.5")``, ``Fraction(7, 2)``): truncation is the one
    thing this reader will not do.

    ``bytes``/``bytearray`` state neither: ``int(b"1")`` is a coercion Python
    hands out for the string-literal spelling, not a count a wire format states,
    so it is refused with everything else that is present but not the integer it
    looks like -- as is an ``__int__``-only object, whose integer nothing in the
    payload's own text corroborates."""
    src = _as_dict(source)
    if key not in src:
        return 0
    raw = src[key]
    if raw is None:
        return 0                       # an explicit null claimed nothing
    if isinstance(raw, bool):
        _record_skew(key)              # a flag where a count belongs
        return 0
    if isinstance(raw, int):
        return raw
    # ONE try, and ONE rule: every dunder and every parser below is fed an
    # untrusted payload, so anything a hostile shape raises is a skew for the
    # enclosing boundary rather than an exception out of a renderer -- EXCEPT a
    # BridgeError, which is the CLI refusing to trust the whole reply and must
    # reach `main()` as exit 2 (re-raised first, ahead of the catch-all).
    try:
        # Does the VALUE state the integer? A fraction that truncates must NOT
        # fall through to the text route with a truncated `exact`, so the two
        # routes are separate: this one either returns or declines.
        try:
            exact = int(raw)
        except (ArithmeticError, TypeError, ValueError):
            pass
        else:
            if raw == exact:
                return exact
        # Otherwise its TEXT must, parsed the way the count's own producers spell
        # numbers: as an integer, else as a number that has to BE integral.
        text = f"{raw}".strip()
        try:
            return int(text)
        except ValueError:
            number = float(text)
        if number.is_integer():
            return int(number)
    except BridgeError:
        raise
    except Exception:
        pass
    _record_skew(key)
    return 0


def _stated_count(source: Any, key: str) -> str:
    """``_count_field`` for a line that STATES the number: the count when it
    read, and ``?`` when the key was present in a shape no count reads out of.

    The trailing ``@_discloses`` note is not enough on its own for a HEADLINE a
    caller acts on: "go rename: 0 renamed, 0 failed, 0 skipped" from an
    unreadable counter reads byte-identically to a genuine all-noop run, which
    is the #683 fabricated-zero harm with a footnote attached. The compact
    status already states an unreadable count as unknown (``changed=None``);
    this is that rule for the text views (#619/#685).
    """
    count = _count_field(source, key)
    return "?" if _field_skewed(key) else str(count)


def _nonnegative_count(source: Any, key: str) -> int:
    """``_count_field`` for a key whose count is a CARDINALITY: how many rows a
    survey dropped, excluded or filtered. A negative one is not a count.

    The third member of the count family, and it exists because the reading
    rule and the DOMAIN rule are different questions. ``_count_field`` answers
    "does the value state this integer", and by the #866 contract ``-2`` --
    and the text spelling ``"-02"`` -- states one, correctly: a delta, an
    offset or a difference is legitimately negative. A count of things
    EXCLUDED is not, and a renderer that restates it as a quantity prints the
    confident wrong number the choke point exists to end.

    Round-4 review, on the imports trio: taking the paged listing and the
    ``--summary`` card off ``isinstance(int)`` fixed the READING but left the
    decision copied three times, and the copies disagreed on the one shape the
    agreement matrix did not probe -- the ``--count`` line stated
    "(-2 self-defined excluded)" while the other two tested ``> 0`` and said
    nothing at all. Base had agreed (all three silent), so the repair turned
    one consistent answer into a disagreement: exactly the harm the finding it
    answered had named. Deciding it HERE is what makes that unrepeatable --
    a surface cannot hold a different opinion about a value it never reads.

    Refused the way every other unreadable shape is refused: the skew is
    recorded for the enclosing ``@_discloses`` boundary and the caller gets 0,
    so the ``_field_skewed`` branch each surface already has states it instead
    of one surface restating an impossible quantity and two saying nothing."""
    count = _count_field(source, key)
    if count < 0:
        _record_skew(key)
        return 0
    return count


def _text_value(source: Any, key: str) -> str | None:
    """``source[key]`` as TEXT, recording the skew when the key is PRESENT but
    holds something no text can be read out of.

    The string sibling of ``_field_list``/``_field_dict``/``_count_field``, and
    it exists for the same reason they do: a renderer that tests the value's
    shape inline drops the whole line it was going to render, and the row then
    reads byte-identically to a row where the payload said NOTHING. The live
    case: ``set_prototype``'s verification line is the renderer's whole subject
    -- did the prototype I set actually land -- and an ``observed`` object
    carrying a non-string ``prototype`` rendered exactly like an op that
    reported no observation at all, undisclosed (#619).

    ``None`` means "no text here", which covers ABSENT, an explicit null and
    PRESENT-AND-EMPTY: an empty string is a real answer, so it is not a skew and
    a caller may legitimately render nothing for it. Anything that is present
    and is not a string is the third state, and the enclosing boundary says so.
    """
    src = _as_dict(source)
    if key not in src:
        return None
    raw = src[key]
    if raw is None:
        return None                    # an explicit null claimed nothing
    if isinstance(raw, str):
        return raw or None
    _record_skew(key)
    return None


def _flag_field(source: Any, key: str) -> bool | None:
    """``source[key]`` as a FLAG, recording the skew when the key is PRESENT but
    holds something no boolean reads out of.

    The flag sibling of ``_count_field``/``_text_value``, and it exists for the
    one shape a raw truthiness test gets exactly BACKWARDS: the string
    ``"false"`` is True to Python. ``has_more`` decides whether a paged view
    states a resume instruction at all -- the one actionable claim in the
    footer -- so a ``"false"`` there printed "rerun with --offset 51" on the
    LAST page, sending a pager after a window that does not exist, while the
    three counts beside it had just been given a shape contract (#619).

    A real bool reads as itself and so does the 0/1 a bridge may send for a
    flag -- ``bool`` IS an ``int`` and a wire format that numbers its booleans
    is stating one, exactly as ``_count_field`` accepts a numeric string.
    ``None`` means "no flag here" (ABSENT or an explicit null, neither of which
    claimed anything); anything else present is the third state and the
    enclosing boundary says so.
    """
    src = _as_dict(source)
    if key not in src:
        return None
    raw = src[key]
    if raw is None:
        return None                    # an explicit null claimed nothing
    if isinstance(raw, (bool, int)):
        return bool(raw)
    _record_skew(key)
    return None


def _row_list(source: Any, key: str) -> list[dict[str, Any]]:
    """``source[key]``'s ROWS, recording the skew when an ELEMENT of it is
    present but is not a row anything here can read.

    The ELEMENT-granularity sibling of ``_field_list``, and it exists because
    the field-level answer was only half of one. Four sites spelled it
    ``[r for r in _field_list(v, "results") if isinstance(r, dict)]``; the
    fifth (`go rename`'s failure list) took the list raw and let the shared
    builder's own ``isinstance`` filter drop the element instead. Either way it
    is DISCARDED silently -- so a batch carrying one row
    nobody could classify beside one that verified reported ``ok: true``,
    ``failed_count: 0`` and ``first_error: null``, and the text card showed
    only the readable row with nothing anywhere saying a row had been dropped.
    That is #683's fabrication at the row set: the same payload with the whole
    ``results`` field unreadable is already refused, and a list of the WRONG
    ELEMENTS is the shape this module's own element sweep calls the one "an
    older bridge version actually sends".

    Skipping the element is still the right RENDER -- there is nothing in it to
    show -- so what this adds is the third state: the enclosing boundary names
    the field, ``_add_mutation_ok`` and the compact summary withhold ``ok``
    rather than claiming it, and a count derived from the survivors is no
    longer a measurement of the whole batch. Exactly the answer
    ``_is_failed_status`` gives for an unreadable row STATUS, asked one level
    out about the row itself (#619/#685).

    A ``None`` ELEMENT is a skew too, and that is not the field-level rule
    turned around: an explicit null FIELD claimed nothing, while a null INSIDE
    the list is a row position the sender filled with no row -- one op of the
    batch that this summary cannot account for, exactly like any other element
    it cannot read."""
    rows: list[dict[str, Any]] = []
    dropped = False
    for item in _field_list(source, key):
        if isinstance(item, dict):
            rows.append(item)
        else:
            dropped = True
    if dropped:
        _record_skew(key)
    return rows


def _is_failed_status(row: Any) -> bool:
    """Does this op result's status NAME a failure? The one place the question is
    answered -- and it answers it in THREE states, not two.

    Three sites spelled it ``str(row.get("status")) in FAILED_MUTATION_STATUSES``
    and a fourth tested the RAW value against the set, which is the same
    second-decider defect this module keeps re-growing -- and this time the two
    answers did not merely differ, the raw one RAISED: an unhashable status (a
    dict or list from a malformed or future bridge result) is ``TypeError:
    cannot use 'dict' as a set element`` and it cost the WHOLE mutation card,
    where the same row with ``status`` absent rendered cleanly (#619).

    But coercing with ``str()`` is not the fix either, and that is the half the
    crash hid. ``str({...})`` is not in the set, so an UNREADABLE status would
    answer "not a failure" -- indistinguishable from a row that genuinely
    passed, on the value ``ok`` and the summary's ``failed`` count are derived
    from. That is the fabricated-zero shape (#683) wearing a different coat.
    The status goes through the text choke point instead, so the third state
    survives: FAILED (True), NOT-FAILED (False, silent), UNREADABLE (False AND
    a recorded skew, which the enclosing boundary discloses and which
    ``_add_mutation_ok`` turns into a withheld ``ok`` rather than a pass).

    ABSENT and an explicit null claim nothing and stay silent, exactly as they
    did before -- base read them as "not a failure" too."""
    return _text_value(row, "status") in FAILED_MUTATION_STATUSES


# #824: the empty-result vocabulary. Every text renderer with nothing to show
# returns the same shape -- parenthesized, lowercase, naming the noun it can
# name -- instead of the previous mix of "none", "no targets" and "(no tags)".
# `_render_paged_list_text` and `_render_name_address_list_text` compare a body
# against the marker to decide whether a footer or note stands alone, so the
# marker is a shared value rather than a literal each site spells out.
#
# Two renders stay outside it on purpose, and both say MORE than "empty": the
# init-array line names the authoritative reason an ELF has no constructors
# (#448) and the callsites line under a partial caller scan states what was
# actually established rather than claiming absence (#816). A reasoned absence
# is a different fact from an empty result, so it does not wear the empty
# result's clothes.
_EMPTY_RESULT = "(none)"


def _empty_result(noun: str | None = None) -> str:
    """The one empty-result line (#824): ``(no <noun>)``, or ``(none)``.

    A renderer that knows what is missing names it; one that merely found an
    empty list says ``(none)`` -- the generic form the paged-list helpers detect
    so a footer is not glued onto an empty body.
    """
    return _EMPTY_RESULT if noun is None else f"(no {noun})"


def _discloses(fn: Callable[..., str] | None = None, *,
               prefix: bool = False) -> Callable[..., str]:
    """Append the skew disclosure for every container this text renderer coerced
    away, however deep it was read.

    Coercing a malformed field to ``{}``/``[]`` stops the AttributeError, but
    the result renders byte-identically to a genuinely EMPTY one -- the caller
    reads a confident "nothing here" from data the renderer could not use, which
    is worse than the crash it replaced: a truncated taint run loses its
    "truncated @depth N" clause and reads as complete, and a forward-taint view
    prints "NO modeled sink reached" -- a security all-clear -- from an unusable
    payload. Wrapping the whole render covers EVERY return path, including the
    early ones (_EMPTY_RESULT, the no-possible-values return) that a
    per-branch line misses, and draining a recorded set rather than re-reading
    declared keys means there is no key list to drift from the code (#619).

    ``prefix=True`` marks a renderer whose output is concatenated AHEAD of
    another render -- the CLI builds `disasm` as note + steer + body -- so its
    note must END with a newline or it glues onto the next renderer's first
    line. Such a renderer being no boundary at all is the worse failure, and it
    was live: ``_resolution_note`` and ``_disasm_linear_steer_note`` read
    through the choke point, but every CLI caller invokes them BARE, so the skew
    they recorded landed in the default (absent) recorder and was dropped -- the
    containing-function note this module calls load-bearing vanished in silence
    on six text subcommands (#619)."""
    def decorate(inner: Callable[..., str]) -> Callable[..., str]:
        @functools.wraps(inner)
        def rendered(*args: Any, **kwargs: Any) -> str:
            token = _SKEWED_FIELDS.set([])
            try:
                out = inner(*args, **kwargs)
                skewed = sorted(_SKEWED_FIELDS.get() or ())
            finally:
                _SKEWED_FIELDS.reset(token)
            if not skewed or not isinstance(out, str):
                return out
            note = _skew_note(*skewed)
            if prefix:
                return out + note + "\n"
            return out + ("\n" if out else "") + note
        return rendered
    return decorate if fn is None else decorate(fn)


@contextlib.contextmanager
def disclosure_boundary() -> Iterator[list[str]]:
    """``@_discloses``, opened explicitly for a consumer that is NOT a renderer.

    The decorator is the boundary for everything that RETURNS text. The xrefs
    pipe note is the other shape: ``cli._call`` hands the SAME raw payload to a
    second consumer that answers a note-or-``None`` on stderr, and
    ``_record_skew`` is a no-op with no boundary on the stack -- so a skewed ref
    bucket coerced to ``[]``, counted zero caller groups, and the note reported
    "nothing was truncated" while the body renderer was disclosing that same
    payload as malformed. Yields the list the skew is recorded into, so the
    caller can state the third answer (unreadable) instead of the confident one.
    """
    skewed: list[str] = []
    token = _SKEWED_FIELDS.set(skewed)
    try:
        yield skewed
    finally:
        _SKEWED_FIELDS.reset(token)


def _discloses_in_summary(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``@_discloses`` for a transform that returns the #685 summary DICT rather
    than text.

    The CLI runs a mutation's compact status as a `result_transform`: the
    transform consumes the RAW payload and the text renderer is handed its
    OUTPUT, so by the time ``_discloses`` installs a recorder the payload -- and
    with it every skew the choke point recorded off it -- is already gone. A
    present-but-malformed ``results[]`` therefore produced a status
    byte-identical to one built from no ``results[]`` at all: the confident
    answer from an unusable payload that ``_discloses`` exists to stop, one hop
    UPSTREAM of every renderer, on the DEFAULT mutation text path. ``_record_skew``
    called a summary transform a no-op context; it is the opposite -- the only
    context where the payload does not survive to a renderer (#619).

    Same drain, different carrier: the note travels in ``first_error``, the one
    summary key the agent contract already tells a control loop to read, so the
    text render and the JSON path both carry it and no new key joins the
    documented schema."""
    @functools.wraps(fn)
    def transformed(value: Any, *args: Any, **kwargs: Any) -> Any:
        token = _SKEWED_FIELDS.set([])
        try:
            out = fn(value, *args, **kwargs)
            skewed = sorted(_SKEWED_FIELDS.get() or ())
        finally:
            _SKEWED_FIELDS.reset(token)
        # `out is value` is the idempotent short-circuit returning the caller's
        # own dict: never mutate that, and it read nothing to disclose anyway.
        if not skewed or not isinstance(out, dict) or out is value:
            return out
        note = _skew_note(*skewed)
        existing = out.get("first_error")
        return {**out, "first_error": f"{existing} ({note})" if existing else note}
    return transformed


def _fmt_count(value: Any) -> str:
    """Render a keyed-aggregate count for a right-aligned column, disclosing an
    uncoercible one instead of raising inside the format spec: ``f"{None:>5}"``
    is a TypeError, so one malformed count in a breakdown costs the whole text
    view. The placeholder stays one character wide so a degraded row cannot skew
    the column it sits in, and no real count renders as ``?`` (#619)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return "?"
    return str(value)


def _fmt_field_offset(value: Any) -> str:
    """Render a struct-field offset, disclosing an uncoercible one instead of
    fabricating ``+0x0`` -- a zero is a real, common offset, so a degraded row
    must not be able to impersonate one (#619)."""
    if isinstance(value, int) and not isinstance(value, bool):
        return f"+0x{value:x}"
    return f"+<unknown: {value!r}>"


def _int_or_default(value: Any, default: int = 0) -> int:
    """Coerce a field expected to be an int, degrading a ``None``/non-numeric
    value to ``default`` instead of raising inside ``int(...)`` or an ordering
    comparison. Distinct from ``read_evidence._as_int``, which parses hex
    strings and returns ``-1`` on failure -- same-named helpers with
    different contracts are a trap, so this one names its defaulting
    behavior explicitly (#619)."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _fmt_offset(value: Any) -> str:
    """Render a paging offset for a footer, disclosing an uncoercible one
    instead of fabricating a specific ``0`` the payload never stated. ``None``
    (an omitted offset) legitimately means "first page", so it alone renders
    as ``0`` (#619)."""
    if value is None:
        return "0"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return "<unknown>"


def _render_string_literal(value: Any, *, truncated: bool = False) -> str:
    text = json.dumps(value, ensure_ascii=True)
    if truncated:
        text += " [truncated]"
    return text


def _format_local_entry(item: dict[str, Any]) -> str:
    # Both cells are operator-set (`local rename` / `local retype`), so a control
    # char in either would split the `params:` / `locals:` row across two lines;
    # escape before the width padding so the column measures what actually prints
    # (#771). The type cell carries the same row, so it takes the same escaper --
    # one raw cell splits the row just as well as the name.
    name = _escape_control_chars(item.get("name", "<unknown>"))
    type_str = _escape_control_chars(item.get("type", "<unknown>"))
    line = f"  {name:<20} {type_str}"
    # local_id is the stable handle `local rename` / `local retype` take; show it
    # so the text view is self-sufficient and doesn't force a --format json
    # round-trip just to drive those commands (#122). Other internal fields
    # (storage / source / identifier) stay out of the slim view.
    local_id = item.get("local_id")
    if local_id:
        line += f"  [id: {local_id}]"
    return line


def _text_field(field: str) -> Callable[[Any], str]:
    def render(value: Any) -> str:
        if isinstance(value, dict):
            text = value.get(field)
            if isinstance(text, str):
                return text
        return _render_fallback_text(value)

    return render


def _slice_text_lines(
    text: str, lines_range: tuple[int, int] | None, *, marker: str = "//", flag: str = "--lines"
) -> str:
    """Return only lines START..END (1-indexed, inclusive) with a count header.

    Shared by `decompile`, `il`, `disasm`, and `structured-il` so every
    line-oriented view slices the same way. Slicing happens before the spill
    check, so `--lines` also keeps large functions inline. *flag* names the
    caller's flag in the out-of-range error so a `disasm --count N` failure
    reads `--count`, not `--lines` (#291.2 review).
    """
    if lines_range is None:
        return text
    all_lines = text.splitlines()
    total = len(all_lines)
    start, end = lines_range
    if start > total:
        # A start past the last line is a user error, not a result. Raising keeps
        # it from rendering as a `//` line (mistakable for code) and exiting 0:
        # BridgeError propagates to main() -> stderr diagnostic, non-zero exit, no
        # stdout a scripted consumer could read as a real slice (#253).
        raise BridgeError(
            f"{flag} start {start} is beyond the last line "
            f"(output has {total} line{'s' if total != 1 else ''}); "
            f"omit {flag} or choose a start within range"
        )
    sliced = all_lines[start - 1 : end]
    header = f"{marker} lines {start}-{min(end, total)} of {total}"
    return header + "\n" + "\n".join(sliced)


@_discloses
def _render_decompile_warnings(value: Any, *, explain: bool = False) -> str:
    """One `warning[<code>]: <summary>` line per decompile warning (#1000 item 1).

    The bridge sends `warning_rows` -- `{code, summary, detail, ...}` -- beside
    the `warnings` sentences every read op carries. Text printed each sentence
    as a 450-870 character paragraph, mostly the same boilerplate on every
    function, so agents filtered `^warning` wholesale and lost the
    dropped-argument findings with it (and harnesses cut the longest ones off
    before their advice). The summary is the finding; `--explain` adds the
    detail -- what it means and what to do -- indented under it. A bridge
    older than the rows sends only `warnings`, which print as they always did."""
    lines: list[str] = []
    explained = False
    for warning in _field_list(value, "warning_rows", "warnings"):
        if not isinstance(warning, dict):
            lines.append(f"warning: {warning}")
            continue
        # Through the choke point: a non-string field is a skew to disclose,
        # not a line to drop (#619). A row with neither text prints whole.
        code = _text_value(warning, "code")
        summary = _text_value(warning, "summary")
        detail = _text_value(warning, "detail")
        head = f"warning[{code}]: " if code else "warning: "
        body = summary or detail or json.dumps(warning, sort_keys=True, default=str)
        lines.append(head + body)
        if detail and detail != body:
            explained = True
            if explain:
                lines.extend(_wrap_detail(detail))
    if explained and not explain:
        lines.append("(--explain: what each warning means and what to do)")
    return "\n".join(lines)


_DETAIL_WIDTH = 120
# A word, where a backticked command counts as one word: wrapping must never
# split `bn evidence table 0x435ea0 --stride 4 --width 4` across lines. A
# backtick with no partner is an ordinary character.
_DETAIL_TOKEN = re.compile(r"(?:`[^`]*`|[^\s`]|`)+")


def _wrap_detail(detail: str) -> list[str]:
    """*detail* as indented lines of at most ~120 characters (#1000 review
    round 8). One 1100-character line was cut by agent harnesses at 768
    bytes, before the advice it ended with -- the original #1000 item 1
    problem, back in the opt-in view."""
    lines: list[str] = []
    current = ""
    for token in _DETAIL_TOKEN.findall(detail):
        if current and len(current) + 1 + len(token) > _DETAIL_WIDTH:
            lines.append(f"  {current}")
            current = token
        else:
            current = f"{current} {token}" if current else token
    if current:
        lines.append(f"  {current}")
    return lines


# A BOUNDARY, not just a reader: every CLI caller concatenates this note ahead of
# another render and none of them wraps it, so without one of its own the skew it
# records below reaches no recorder and the note disappears in silence (#619).
@_discloses(prefix=True)
def _resolution_note(value: Any) -> str:
    """A leading note when a function-scoped read annotated how it resolved the
    requested address (#193 Part 4).

    Two distinct disclosures share one `resolved_from` envelope, and text mode
    must say exactly what the JSON says:

    * a non-zero offset means an INTERIOR address resolved to its containing
      function -- without the note, text output silently shows a function whose
      start differs from what was asked, which reads like the wrong answer;
    * ``input_format: decimal`` means a digit-only token was read as an address
      rather than a symbol name. At offset ``+0x0`` that is the ONLY news: the
      read answered for exactly the function the caller named, so claiming
      containment there contradicts the payload.

    Returns '' when not applicable.
    """
    if not isinstance(value, dict):
        return ""
    # Through the choke point: a malformed resolution envelope used to drop this
    # whole note in silence, so a function-scoped read answered for a DIFFERENT
    # address than the caller asked for with the disclosure this docstring calls
    # load-bearing simply gone. An unusable envelope still yields no note -- it
    # states nothing it cannot support -- but the skew now reaches the render's
    # disclosure instead of disappearing (#619).
    resolved_from = _field_dict(value, "resolved_from")
    if not resolved_from:
        return ""
    function = _field_dict(value, "function")
    name = function.get("name", "?")
    address = function.get("address", "?")
    requested = resolved_from.get("requested_address")
    decimal = resolved_from.get("input_format") == "decimal"
    spelling = " (decimal input)" if decimal else ""
    if _is_exact_start(resolved_from):
        if not decimal:
            return ""
        return (
            f"// bn: decimal input resolved to {requested}, the exact start of "
            f"{name}\n"
        )
    return (
        f"// bn: {requested}{spelling} is inside {name} "
        f"@ {address} ({resolved_from.get('offset')}); showing the containing function\n"
    )


def _is_exact_start(resolved_from: dict[str, Any]) -> bool:
    """True when a `resolved_from` disclosure names the function's own start.

    Only a bare-decimal exact request is disclosed with a zero offset (so a
    digit-only token can't be mistaken for a symbol name); every containment
    resolution carries a non-zero offset.
    """
    offset = str(resolved_from.get("offset") or "")
    try:
        return int(offset.replace("+", "").replace("-", "") or "1", 16) == 0
    except ValueError:
        return False


# A BOUNDARY for the same reason as `_resolution_note`: `disasm` builds its text
# as note + steer + body, and nothing wraps the steer (#619).
@_discloses(prefix=True)
def _disasm_linear_steer_note(value: Any, *, sliced: bool) -> str:
    """A disasm-only note when a mid-function address was sliced (#371.3).

    `disasm <mid-addr> --count N` (or `--lines`) slices from the function
    PROLOGUE, not the requested address, so an agent inspecting a call site via
    an xref address silently gets the prologue. Point at `--linear`, which
    decodes N instructions from the exact address regardless of function
    membership. Fires only when a slice is active AND the address resolved
    mid-function -- an exact start or a whole-function dump has no trap. A
    bare-decimal EXACT start also carries `resolved_from` (offset +0x0) purely to
    disclose the spelling, and there the slice already begins at the requested
    address, so the steer would be false advice.
    """
    if not sliced or not isinstance(value, dict):
        return ""
    resolved_from = _field_dict(value, "resolved_from")
    if not resolved_from or _is_exact_start(resolved_from):
        return ""
    addr = resolved_from.get("requested_address", "?")
    return (
        f"// bn: --count/--lines slices from the function start, not {addr}; "
        f"to disassemble from {addr} itself use `disasm {addr} --linear N`\n"
    )


@_discloses
def _render_disasm_linear_text(value: Any) -> str:
    """Render a linear (non-function-bounded) disassembly: a leading `// bn:` note
    so it's clearly NOT a function listing, then the address/bytes/mnemonic lines
    (#314)."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    note = value.get("note")
    body = _text_field("text")(value)
    if note:
        return f"// bn: {note}\n{body}" if body else f"// bn: {note}"
    return body


@_discloses
def _render_capabilities_text(value: Any) -> str:
    """Render the #276 capability index as a grouped, scannable catalog: each
    top-level group, its commands with one-line help, and the prefer-when /
    see-also routing hints where a command overlaps a neighbor."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    items = _field_list(value, "items")
    lines: list[str] = []
    current_group: str | None = None
    for item in items:
        # A malformed list element (non-dict) must render as a placeholder line,
        # not crash the whole catalog with an AttributeError (#619).
        if not isinstance(item, dict):
            lines.append(f"  {item!r}")
            continue
        group = item.get("group", "")
        if group != current_group:
            if lines:
                lines.append("")
            lines.append(f"{group}:")
            current_group = group
        command = item.get("command", "")
        help_text = item.get("help", "")
        lines.append(f"  {command}  --  {help_text}" if help_text else f"  {command}")
        if item.get("prefer_when"):
            lines.append(f"      prefer when: {item['prefer_when']}")
        see_also = _field_list(item, "see_also")
        if see_also:
            lines.append(f"      see also: {', '.join(str(x) for x in see_also)}")
    return "\n".join(lines)


def _shown_name(entry: Any, *, mangled: bool = False, name_key: str = "name",
                display_key: str = "display_name") -> Any:
    """The function/symbol name a text row prints (#978): the demangled
    ``display_name`` the bridge sends beside the raw name -- the spelling
    ``decompile`` and ``class show`` print, so a name carries from one command to
    the next -- unless ``--mangled`` asked for the raw one. Falls back to the raw
    name when there is no display name (a C symbol, an older bridge)."""
    if not isinstance(entry, dict):
        return None
    if not mangled and entry.get(display_key):
        return entry[display_key]
    return entry.get(name_key)


@_discloses
def _render_function_info_text(value: Any, verbose: bool = False, mangled: bool = False) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)

    function = _field_dict(value, "function")
    header_name = _shown_name(function, mangled=mangled) or "<unknown>"
    lines = [
        f"{_escape_control_chars(header_name)} @ {function.get('address', '<unknown>')}",
        str(value.get("prototype", "")),
        f"calling convention: {value.get('calling_convention', '<unknown>')}",
        f"size: {value.get('size', '<unknown>')}",
        f"xrefs: {value.get('xref_count', 0)}",
    ]

    locals_only = _field_list(value, "locals")
    if locals_only:
        lines.append(f"locals: {len(locals_only)} variables")

    # Surface unlifted instructions (#206) -- a function whose computation BN
    # couldn't model otherwise reads as fully analyzed.
    unimpl = _field_dict(value, "unimplemented_instructions")
    if unimpl.get("count"):
        addrs = _field_list(unimpl, "addresses")
        shown = ", ".join(str(addr) for addr in addrs)
        if unimpl.get("truncated"):
            shown += ", …"
        suffix = f" (e.g. {shown})" if shown else ""
        lines.append(
            f"unlifted instructions: {unimpl['count']} — BN could not model these; "
            f"dataflow through them is not tracked{suffix}")

    if verbose:
        parameters = _field_list(value, "parameters")
        if parameters:
            lines.append("")
            lines.append("parameters:")
            for item in parameters:
                if not isinstance(item, dict):
                    lines.append(f"  {item!r}")
                    continue
                lines.append(_format_local_entry(item))
        lines.append("")
        if locals_only:
            lines.append("locals:")
            for item in locals_only:
                if not isinstance(item, dict):
                    lines.append(f"  {item!r}")
                    continue
                lines.append(_format_local_entry(item))
        else:
            lines.append("locals: none")

    # PRESENT through the choke point: a present-but-wrong-shaped `blocks`
    # dropped the whole block listing, so a huge dispatcher rendered exactly
    # like a function whose blocks were never reported (#619). A present-and-
    # EMPTY list still prints the section, the way base printed it.
    blocks = _field_list(value, "blocks")
    if _field_present(value, "blocks"):
        # #653.10: block ranges make a huge dispatcher readable a region at a time
        # (`disasm --linear <start>` / `--lines` once you know where you are)
        # instead of forcing a 6000-line decompile first.
        lines.append("")
        lines.append(f"basic blocks: {len(blocks)}")
        for b in blocks:
            if not isinstance(b, dict):
                continue
            out = ", ".join(str(edge) for edge in _field_list(b, "outgoing")) or "-"
            # Rows are ADDRESS-ordered (so they are targetable), while `index` is
            # BN's own block index -- label it, or the out-of-order numbers read
            # as a sort bug rather than as CFG order.
            lines.append(
                f"  blk{_fmt_count(b.get('index', '?')):<4} {b.get('start', '?')}..{b.get('end', '?')}  "
                f"{b.get('length', '?')} bytes  -> {out}")

    return _resolution_note(value) + "\n".join(lines)


@_discloses
def _render_proto_text(value: Any, *, mangled: bool = False) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    prototype = value.get("prototype")
    if not isinstance(prototype, str):
        return _render_fallback_text(value)
    # BN renders the prototype anonymously; show the same name spelling as
    # other function reads. Display names are descriptive, not C declarators.
    note = _resolution_note(value)
    # Disclose return widths inferred from the full register (#675 item 5).
    # Read through `_text_value`, not an inline isinstance: a shape test here
    # would drop a malformed note and render byte-identically to a payload that
    # carried none, which is the exact skew #619 made a suite-wide invariant.
    raw_width_note = _text_value(value, "return_width_note")
    width_note = f"\n\nnote: {raw_width_note}" if raw_width_note else ""
    # #966: a prototype with callee-saved/link-register parameters, or a body
    # BN split at a shared tail, is disclosed the same way.
    split_notes = _field_list(value, "split_body_notes") or []
    width_note += "".join(f"\n\nnote: {n}" for n in split_notes)
    object_note = _text_value(value, "implicit_object_note")
    if object_note:
        width_note += f"\n\nnote: {object_note}"
    # #1013: per-call-site first-argument fact and undefined-type advice.
    for key in ("first_argument_entry_value_note", "undefined_type_note"):
        extra = _text_value(value, key)
        if extra:
            width_note += f"\n\nnote: {extra}"
    fn = value.get("function")
    name = _shown_name(fn, mangled=mangled) if isinstance(fn, dict) else None
    head, sep, rest = prototype.partition("(")
    if name and sep:
        head = head.rstrip()
        # Skip only when the return-type already ENDS with the name as its own
        # declarator token (an already-named prototype) -- a naive `name in head`
        # substring test wrongly skipped when the name was a substring of the
        # return type (e.g. name "t" in "uint64_t") (#222 review).
        already_named = head.split()[-1:] == [name] if head else False
        if not already_named:
            return note + f"{head} {name}({rest}" + width_note
    return note + prototype + width_note


@_discloses
def _render_local_list_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    function = _field_dict(value, "function")
    # #651: `items` is the canonical container; `locals` is the retained alias.
    all_items = _field_list(value, "items", "locals")
    # A malformed (non-dict) element cannot say whether it is a parameter, so it
    # is counted as neither -- disclosing it separately keeps both counts honest
    # instead of raising or folding it into a group it may not belong to (#619).
    params = [item for item in all_items if isinstance(item, dict) and item.get("is_parameter")]
    locals_only = [item for item in all_items
                   if isinstance(item, dict) and not item.get("is_parameter")]
    malformed = [item for item in all_items if not isinstance(item, dict)]

    # The header name is escaped exactly like `function info`'s header (#370.1):
    # the same cell must not split this row just because a different renderer
    # prints it (#771).
    header = (f"{_escape_control_chars(function.get('name', '<unknown>'))} @ "
              f"{function.get('address', '<unknown>')}")
    header += f" ({len(params)} params, {len(locals_only)} locals)"
    lines = [header]

    if params:
        lines.extend(["", "params:"])
        for item in params:
            lines.append(_format_local_entry(item))
    if locals_only:
        lines.extend(["", "locals:"])
        for item in locals_only:
            lines.append(_format_local_entry(item))
    if malformed:
        lines.extend(["", f"malformed entries ({len(malformed)}):"])
        for item in malformed:
            lines.append(f"  {item!r}")
    if not params and not locals_only and not malformed:
        lines.extend(["", _empty_result("locals")])
    return _resolution_note(value) + "\n".join(lines)


def _fmt_frame_storage(value: Any) -> str:
    """A frame offset as decimal ``storage`` (what `local list --format json`
    reports) plus its signed hex, disclosing an uncoercible one (#619)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return f"<unknown: {value!r}>"
    sign = "-" if value < 0 else "+"
    return f"{value} ({sign}0x{abs(value):x})"


def _fmt_frame_distance(value: Any) -> str:
    """A byte distance cell: ``-`` for an explicit absence (``None``), ``?`` for a
    value that is present but not an int (#619)."""
    if value is None:
        return "-"
    if isinstance(value, bool) or not isinstance(value, int):
        return "?"
    return str(value)


@_discloses
def _render_local_frame_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    function = _field_dict(value, "function")
    slots = _field_list(value, "items")
    rows = [slot for slot in slots if isinstance(slot, dict)]
    malformed = [slot for slot in slots if not isinstance(slot, dict)]

    canary = value.get("canary_storage")
    canary_note = (f"canary at {_fmt_frame_storage(canary)}" if canary is not None
                   else "canary slot not found")
    header = (f"{_escape_control_chars(function.get('name', '<unknown>'))} @ "
              f"{function.get('address', '<unknown>')} "
              f"({_fmt_count(value.get('slot_count'))} stack slots, "
              f"{_fmt_count(value.get('variable_count'))} variables; {canary_note})")
    lines = [header]
    if rows:
        table = [("storage", "next", "to_canary", "kind", "type", "names")]
        for slot in rows:
            kind = slot.get("kind")
            table.append((
                _fmt_frame_storage(slot.get("storage")),
                _fmt_frame_distance(slot.get("distance_to_next_slot")),
                _fmt_frame_distance(slot.get("to_canary")),
                "" if kind == "local" else _escape_control_chars(kind if kind is not None else "?"),
                " | ".join(_escape_control_chars(t) for t in _field_list(slot, "types")) or "?",
                ", ".join(_escape_control_chars(n) for n in _field_list(slot, "names")) or "?",
            ))
        widths = [max(len(row[col]) for row in table) for col in range(5)]
        lines.append("")
        for row in table:
            cells = [row[0].ljust(widths[0]), row[1].rjust(widths[1]), row[2].rjust(widths[2]),
                     row[3].ljust(widths[3]), row[4].ljust(widths[4]), row[5]]
            lines.append("  " + "  ".join(cells).rstrip())
        lines.extend([
            "",
            "next: bytes to the next recovered slot (slot pitch, not object size -- BN can split "
            "one buffer into several slots); to_canary: bytes from this offset to the canary slot.",
        ])
    if malformed:
        lines.extend(["", f"malformed entries ({len(malformed)}):"])
        for item in malformed:
            lines.append(f"  {item!r}")
    if not rows and not malformed:
        lines.extend(["", _empty_result("stack slots")])
    return _resolution_note(value) + "\n".join(lines)


@_discloses
def _render_type_info_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    layout = value.get("layout")
    if isinstance(layout, str) and layout:
        return layout
    decl = value.get("decl")
    if isinstance(decl, str) and decl:
        return decl
    return _render_fallback_text(value)


@_discloses
def _render_field_xrefs_text(value: Any, *, mangled: bool = False) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)

    field = _field_dict(value, "field")
    lines = [
        f"{field.get('type_name', '<unknown>')}.{field.get('field_name', '<unknown>')} @ {_fmt_field_offset(field.get('offset'))}",
        f"type: {field.get('field_type', '<unknown>')}",
        "",
        "code refs:",
    ]
    # #275: refs come as a unified `items` list, each tagged with its `kind`.
    items = _field_list(value, "items")
    code_refs = [it for it in items if isinstance(it, dict) and it.get("kind") == "code"]
    data_refs = [it for it in items if isinstance(it, dict) and it.get("kind") == "data"]
    # A non-dict ref carries no `kind`, so both filters above drop it. Disclose
    # it as its own group rather than letting it leave the inventory silently.
    malformed_refs = [it for it in items if not isinstance(it, dict)]
    if code_refs:
        for ref in code_refs:
            details = [str(ref.get("address", "<unknown>"))]
            function = _shown_name(ref, mangled=mangled, name_key="function",
                                   display_key="function_display_name")
            if function:
                details.append(str(function))
            if ref.get("incoming_type"):
                details.append(f"type={ref['incoming_type']}")
            if ref.get("disasm"):
                details.append(str(ref["disasm"]))
            lines.append("- " + " | ".join(details))
    else:
        lines.append("- none")

    lines.extend(["", "data refs:"])
    if data_refs:
        for ref in data_refs:
            # Every part is str()'d before the join: the code-ref block above
            # already learned that one wrong-typed part costs the WHOLE listing,
            # and the data-ref block was the same bug with the lesson missing.
            details = [str(ref.get("address", "<unknown>"))]
            if ref.get("symbol"):
                details.append(str(ref["symbol"]))
            if ref.get("type"):
                details.append(f"type={ref['type']}")
            lines.append("- " + " | ".join(details))
    else:
        lines.append("- none")

    if malformed_refs:
        lines.extend(["", f"malformed refs ({len(malformed_refs)}):"])
        for ref in malformed_refs:
            lines.append(f"- {ref!r}")

    # #532/#770: field xrefs page like every other xref path, so the footer is the
    # SHARED one. This renderer's own "showing {n} of {total} refs (offset {o});
    # more available -- raise --limit or use --offset" was a second footer with a
    # second wording and none of the shared one's refusals: it stated a position
    # from counts it had read raw (a string `total` killed the footer silently,
    # an impossible window rendered like a partial page), and it said "more
    # available" where the shared footer states the actual resume offset. The
    # page key here is a literal, so the page's third state is askable at the
    # read above -- the same question `_render_paged_list_text` asks of its
    # runtime key (#619).
    footer = _paging_footer(value, items, _field_skewed("items"))
    if footer:
        lines.extend(["", footer])

    return "\n".join(lines)


@_discloses
def _render_comment_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    # `comment get --function` aggregates all in-function comments as a list (#203),
    # and, alongside them, the whole-function documentation (`fn.comment`) as
    # `function_doc` -- surfaced above the address comments so the two stores read
    # as one coherent view instead of the doc silently going missing from `get`.
    # The aggregate view is what a CLAIMED `comments` selects, asked as PRESENT
    # through the choke point: a present-but-wrong-shaped one used to fall
    # through to the single-comment form and render "(no comment)" -- byte
    # identical to a payload that never mentioned comments at all (#619).
    comments = _field_list(value, "comments")
    if _field_present(value, "comments"):
        lines = []
        doc = value.get("function_doc")
        if doc:
            # The doc rides at the top of this listing as a row (the same store
            # `comment list` marks `[doc] `), so a multi-line doc gets the same
            # escaping as the address rows below (#771).
            lines.append(f"[doc] {_session_mark(value, 'function_doc_written_this_session')}"
                         f"{_escape_control_chars(doc)}")
        if not comments and not doc:
            return _empty_result("comment")
        lines.extend(
            f"{c.get('address', '?')}  {_session_mark(c)}"
            f"{_escape_control_chars(c.get('comment', ''))}"
            for c in comments if isinstance(c, dict)
        )
        return "\n".join(lines)
    comment = value.get("comment")
    if isinstance(comment, str):
        # Single-comment form (`comment get <addr>`): the payload IS the comment,
        # a document rather than a row, so its own newlines are the content and
        # stay raw -- same as the decompile/IL/type-layout text renderers (#771).
        return comment if comment else _empty_result("comment")
    return _render_fallback_text(value)


@_discloses
def _render_comment_list_text(value: Any, *, mangled: bool = False) -> str:
    # Paged envelope ({items,total,...}) -> render the page + the shared footer;
    # a bare list falls through to the per-item body below (back-compat) (#131).
    if _field_declared(value, "items"):
        return _render_paged_list_text(
            value, "items", lambda items: _render_comment_list_text(items, mangled=mangled))
    if not isinstance(value, list):
        return _render_fallback_text(value)
    if not value:
        return _EMPTY_RESULT
    lines = []
    for item in value:
        if not isinstance(item, dict):
            lines.append(_render_fallback_text(item))
            continue
        address = item.get("address", "<unknown>")
        func = _shown_name(item, mangled=mangled, name_key="function",
                           display_key="function_display_name") or "<global>"
        comment = item.get("comment", "")
        # #643: mark function documentation comments so the two stores are
        # distinguishable in one listing -- same `[doc]` marker `comment get
        # --function` already uses.
        prefix = "[doc] " if item.get("scope") == "function_doc" else ""
        # Comments accept controls, and symbol names from existing databases or
        # external writers can contain them too. Either raw cell splits the row
        # (#771), even though bn symbol rename now rejects controls (#923).
        lines.append(f"{address}  {_escape_control_chars(func)}  {prefix}"
                     f"{_session_mark(item)}{_escape_control_chars(comment)}")
    return "\n".join(lines)


def _session_mark(row: Any, key: str = "written_this_session") -> str:
    """``[this session] `` for a comment row this bridge wrote and verified
    (#676 item 4) -- the decompile's own mark (#977). No mark is not a claim
    that someone else wrote it: the bridge marks only what its ledger holds."""
    return "[this session] " if _flag_field(row, key) is True else ""


@_discloses
def _render_tag_types_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    types = _field_list(value, "tag_types")
    if not types:
        return _EMPTY_RESULT
    lines = []
    for t in types:
        if not isinstance(t, dict):
            lines.append(_render_fallback_text(t))
            continue
        builtin = "  [builtin]" if t.get("is_builtin") else ""
        # Both cells are operator-set and pass to the view with no charset check
        # (`tag type create <name> [--icon]`), so they take the same escaper as
        # the tag row -- one raw cell splits the row (#771).
        lines.append(f"{_escape_control_chars(t.get('icon', ''))}  "
                     f"{_escape_control_chars(t.get('name', '<unknown>'))}{builtin}")
    return "\n".join(lines)


@_discloses
def _render_tag_get_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    tags = _field_list(value, "tags")
    if not tags:
        return _empty_result("tags")
    return "\n".join(_render_tag_row(t) for t in tags if isinstance(t, dict))


def _render_tag_row(t: dict) -> str:
    # A function-scope tag has no address; show the function name it belongs to
    # instead of a bare placeholder. The JSON already carries `function`, so the
    # text renderer just surfaces it (address scope keeps the address, which is
    # the more precise locator when both are present).
    loc = t.get("address") or t.get("function") or "<function>"
    # Every settable cell carries text that can split the row: `data` via
    # `tag add --data`, `type`/`icon` via `tag type create` (both reach the view
    # with no charset check), and the function-scope `loc` is a symbol name
    # (`rename` accepts a control char). Each takes the escaper -- one raw cell
    # splits the row just as well as `data` did (#771).
    return (f"{_escape_control_chars(loc)}  [{t.get('scope', '?')}]  "
            f"{_escape_control_chars(t.get('icon', ''))} "
            f"{_escape_control_chars(t.get('type', ''))}  "
            f"{_escape_control_chars(t.get('data', ''))}")


@_discloses
def _render_tag_list_text(value: Any) -> str:
    if _field_declared(value, "items"):
        return _render_paged_list_text(value, "items", _render_tag_list_text)
    if not isinstance(value, list):
        return _render_fallback_text(value)
    if not value:
        return _EMPTY_RESULT
    return "\n".join(_render_tag_row(t) for t in value if isinstance(t, dict))


@_discloses
def _render_refresh_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    target = value.get("target")
    if isinstance(target, dict):
        return f"refreshed: true\n\n{_render_target_summary(target)}"
    return _render_fallback_text(value)


@_discloses
def _render_load_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    suffix = "  [not analyzed]" if value.get("analyzed") is False else ""
    lines = [f"loaded: {_escape_control_chars(value.get('path', '<unknown>'))}{suffix}"]
    for note in _field_list(value, "notes"):
        lines.append(f"note: {_escape_control_chars(note)}")
    targets = _field_list(value, "targets")
    if targets:
        lines.append("")
        lines.append("targets:")
        for t in targets:
            if isinstance(t, dict):
                lines.append("- " + _escape_control_chars(t.get("selector") or t.get("basename") or "<unknown>"))
            else:
                lines.append("- " + _escape_control_chars(_render_fallback_text(t)))
    return "\n".join(lines)


@_discloses
def _render_close_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    closed = _field_list(value, "closed")
    if not closed:
        return _empty_result("binaries closed")

    def _row(entry: Any) -> tuple[str, bool]:
        if isinstance(entry, dict):
            return str(entry.get("path", "")), bool(entry.get("unsaved"))
        return str(entry), False

    rows = [_row(e) for e in closed]
    unsaved_any = any(unsaved for _, unsaved in rows)

    if len(rows) == 1:
        # #824: the marker belongs to the ROW, not to the listing form. The
        # single-entry branch dropped the one fact a reader needs when `bn
        # close` discarded edits, while the multi-entry branch printed it.
        path, unsaved = rows[0]
        marker = "  [unsaved changes discarded]" if unsaved else ""
        lines = [f"closed: {path}{marker}"]
    else:
        lines = ["closed:"]
        for path, unsaved in rows:
            marker = "  [unsaved changes discarded]" if unsaved else ""
            lines.append(f"- {path}{marker}")

    if unsaved_any:
        lines.append("")
        lines.append(
            "warning: unsaved mutations were discarded. "
            "use `bn save` before `bn close` to persist them."
        )
    return "\n".join(lines)


@_discloses
def _render_save_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    export = value.get("export") is True
    line = f"saved: {_escape_control_chars(value.get('path', '<unknown>'))}"
    if export:
        # #1036 item 5: an explicit-path save is a copy. Say where the target
        # itself still saves and restarts from, so neither this agent nor a
        # second one reading `target list` mistakes the copy for its home.
        restart = _escape_control_chars(value.get("restart_path") or "<unknown>")
        restart_what = (
            "its database" if value.get("restart_path_is_database")
            else "the raw file, without this analysis"
        )
        default = _escape_control_chars(_text_value(value, "default_save_path") or "<unknown>")
        fallback = _text_value(value, "default_cache_fallback")
        if fallback:
            fallback = _escape_control_chars(fallback)
        refused = _flag_field(value, "default_cache_fallback_refused") is True
        if fallback and refused:
            # Review round 1, finding 6: say what a plain save does TODAY, not
            # that it succeeds -- the cache entry it falls back to holds work
            # this target did not load, so that save is refused.
            plain = (f"tries {default}; if that is not writable it is refused, because "
                     f"its cache fallback {fallback} already holds a database this "
                     "target was not loaded from")
        elif fallback:
            plain = f"tries {default}, then the cache {fallback} if that is not writable"
        else:
            plain = f"writes {default}"
        line += (
            f"\nnote: an export, not this target's own database: a plain `bn save` "
            f"{plain}; `session restart` reopens {restart} ({restart_what})"
        )
    collision = _field_dict(value, "collides_with_open_target")
    if collision:
        # #857 r4: a save landing on a file another target already has open makes
        # the two targets one database, so a later restart returns one target for
        # both. Not silent.
        line += (
            "\nnote: also open as target "
            f"{_escape_control_chars(collision.get('selector', '<unknown>'))}; the two targets are now "
            "one database and a session restart will return one for both"
        )
    if value.get("fallback"):
        # The default path was unwritable (e.g. a read-only firmware mount); the
        # database landed in the writable cache instead (#214).
        line += (f"\nnote: {_escape_control_chars(value.get('requested_path'))} was not writable; "
                 f"saved to the cache instead")
    writer = _field_dict(value, "cache_writer")
    if writer:
        # #1036 item 1: the cache is shared, so say who a later load restores
        # this entry for -- and that everyone else gets the raw bytes.
        error = _text_value(writer, "error")
        if error:
            line += (f"\nnote: {_escape_control_chars(error)}; every later load will report this "
                     "cache entry instead of restoring it")
        else:
            roots = [_escape_control_chars(root) for root in _field_list(writer, "project_roots")]
            owners = []
            instance = _text_value(writer, "instance_id")
            pid = writer.get("pid")
            # Review round 2: ownership is this PROCESS -- a later process
            # reusing the instance name does not qualify -- so say so. No pid
            # means the platform gave no process identity, and only the
            # projects can claim the entry.
            if isinstance(pid, int) and not isinstance(pid, bool):
                owners.append(f"this bridge process (pid {pid}"
                              + (f", instance {_escape_control_chars(instance)})" if instance else ")"))
            if roots:
                owners.append(f"project {', '.join(roots)}")
            line += ("\nnote: this cache entry is restored by default only for "
                     f"{' or '.join(owners) or 'nobody'}; any other load of these "
                     "bytes opens the raw file and prints the `bn load` that restores it")
    if value.get("project_file_id"):
        # A project-backed target saves into the project,
        # never to a path of the caller's choosing; say which file and whether
        # this save created the database or snapshotted an existing one.
        line += (f"\nproject file: {_escape_control_chars(value.get('project_path', '<unknown>'))} "
                 f"({_escape_control_chars(value.get('mode', '<unknown>'))})")
    return line


def _project_file_kind(row: dict[str, Any]) -> str:
    return "bndb" if _flag_field(row, "is_database") else "raw"


def _render_project_open_targets(value: Any) -> list[str]:
    rows = _field_list(value, "open_targets")
    if not rows:
        return []
    lines = ["", "open targets:"]
    for row in rows:
        if not isinstance(row, dict):
            lines.append(f"- {_escape_control_chars(_render_fallback_text(row))}")
            continue
        lines.append(
            f"- {_escape_control_chars(row.get('project_path', '<unknown>'))}"
            f"  target={_escape_control_chars(row.get('target_id', '<unknown>'))}"
            f"  view={_escape_control_chars(row.get('view_id', '<unknown>'))}"
            f"  file={_escape_control_chars(str(row.get('project_file_id', ''))[:8])}"
        )
    return lines


@_discloses
def _render_project_attach_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    return (f"attached to instance {_escape_control_chars(value.get('instance_id', '<unknown>'))}"
            f"\n\tproject: {_escape_control_chars(value.get('path', '<unknown>'))}")


@_discloses
def _render_project_info_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    head = f"project: {_escape_control_chars(value.get('name', '<unknown>'))}"
    if value.get("opened") is False:
        head += "  [already open]"
    lines = [head]
    details = [
        ("instance", value.get("instance")),
        ("path", value.get("path")),
        ("id", value.get("id")),
        ("description", value.get("description")),
        ("files", value.get("file_count")),
        ("folders", value.get("folder_count")),
    ]
    for key, item in details:
        if item not in (None, ""):
            lines.append(f"\t{key}: {_escape_control_chars(item)}")
    lines.extend(_render_project_open_targets(value))
    return "\n".join(lines)


def _project_file_line(row: dict[str, Any]) -> str:
    size = row.get("size")
    size_text = str(size) if isinstance(size, int) and not isinstance(size, bool) else "-"
    line = (f"{_escape_control_chars(str(row.get('id', ''))[:8]):<8}  "
            f"{_project_file_kind(row):<4}  {size_text:>10}  "
            f"{_escape_control_chars(row.get('path', '<unknown>'))}")
    open_target = row.get("open_target_id")
    if open_target:
        # The selector `-t` accepts is the path-in-project without its leading
        # slash.
        selector = str(row.get("path", "")).lstrip("/") or str(open_target)
        line += f"  [open as -t {_escape_control_chars(selector)}]"
    sibling = row.get("sibling_database_id")
    if sibling and not _flag_field(row, "is_database"):
        line += f"  sibling db: {_escape_control_chars(str(sibling)[:8])}"
    if _flag_field(row, "exists_on_disk") is False:
        line += "  [missing on disk]"
    return line


@_discloses
def _render_project_file_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    line = "imported: " + _project_file_line(value)
    # Present only when the import followed a symlink: the project name is the
    # link's, the bytes are the target's (#1079).
    followed = _text_value(value, "source_symlink")
    if followed:
        line += f"  (symlink: {_escape_control_chars(followed)})"
    return line


def _project_folder_count_text(folder: dict[str, Any]) -> str | None:
    """`3 files`, or `1 file, 5 recursive` when the subtree count differs from
    the direct one (#1080); None when the row carries no count at all (a
    bridge from before the counts existed), so none is invented. The counts
    are cardinalities read through the choke point: an unreadable or negative
    one prints `?` and is disclosed, never a number."""
    if not _field_present(folder, "files"):
        return None
    direct = _project_count_text(folder, "files")
    text = f"{direct} file{'' if direct == '1' else 's'}"
    if _field_present(folder, "files_recursive"):
        recursive = _project_count_text(folder, "files_recursive")
        if recursive != direct:
            text += f", {recursive} recursive"
    return text


@_discloses
def _render_project_files_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    # `files` is the retained alias of the page (#1080 review): a bridge
    # started before the listing was paged still answers `{files, folders}`,
    # and reading only `items` printed no file row for it, undisclosed.
    files = _field_list(value, "items", "files")
    page_key = "items" if _field_present(value, "items") or not _field_present(value, "files") \
        else "files"
    page_unreadable = _field_skewed(page_key)
    # The summary counts the whole scope (`total`), not the page. Read before
    # the folder rows, whose own `files` count shares the alias's key name.
    total = (_project_count_text(value, "total") if _field_present(value, "total")
             else _project_rows_count(value, page_key))
    folders = _field_list(value, "folders")
    folder_count = _project_rows_count(value, "folders")
    # What a flat listing did not descend into.
    below = _field_dict(value, "below")
    below_files = _nonnegative_count(below, "files")
    below_folders = _nonnegative_count(below, "folders")
    scope_total = _count_field(value, "total")
    offset = _count_field(value, "offset")
    # Only a scope with nothing in it AND nothing below it is an empty project:
    # a page past the end, or the flat root of a project whose files all live
    # in folders, says where the rows are instead.
    if not files and not folders and not scope_total and not (below_files or below_folders):
        return _empty_result("project files")
    past_the_end = not files and bool(scope_total) and offset >= scope_total
    lines = []
    if past_the_end:
        # The sentence the other paged listings use for an over-shot page.
        lines.append(f"none (offset {offset} is past the end; {scope_total} total)")
    for row in files:
        lines.append(_project_file_line(row) if isinstance(row, dict)
                     else _escape_control_chars(_render_fallback_text(row)))
    if folders:
        if lines:
            lines.append("")
        lines.append("folders:")
        for folder in folders:
            if isinstance(folder, dict):
                counts = _project_folder_count_text(folder)
                lines.append(f"- {_escape_control_chars(folder.get('path', '<unknown>'))}"
                             + (f"  ({counts})" if counts else ""))
            else:
                lines.append(f"- {_escape_control_chars(_render_fallback_text(folder))}")
    if lines:
        lines.append("")
    summary = (f"{total} file{'' if total == '1' else 's'}, "
               f"{folder_count} folder{'' if folder_count == '1' else 's'}")
    if below_files or below_folders:
        summary += (f"; {below_files} file{'' if below_files == 1 else 's'} in "
                    f"{below_folders} folder{'' if below_folders == 1 else 's'} below "
                    "(not listed: --flat)")
    lines.append(summary)
    # The shared footer says how much of the scope this page shows (#1080).
    footer = None if past_the_end else _paging_footer(value, files, page_unreadable)
    if footer is not None:
        lines.append(footer)
    return "\n".join(lines)


@_discloses
def _render_project_load_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    text = _render_load_text(value)
    project_path = value.get("project_path")
    if project_path or value.get("project_file_id"):
        text += (f"\nProject file: {_escape_control_chars(project_path or '<unknown>')} "
                 f"({_escape_control_chars(value.get('project_file_id', '<unknown>'))})")
    # `substituted_from` is already explained by the bridge's own note in
    # `notes` (which `_render_load_text` prints); no second line for it.
    if _field_present(value, "link"):
        link = _field_dict(value, "link")
        status = _text_value(link, "status")
        success = _flag_field(link, "success")
        failed = status in FAILED_MUTATION_STATUSES or success is False
        counted = _field_present(link, "linked") or _field_present(link, "unresolved")
        if failed and not counted:
            # A link that failed by exception carries no counters; `?` would
            # claim an unreadable count where there is none to read (#1073
            # item 3). The linker's own failure return (a readback mismatch)
            # does carry them, with a note about them, so they are stated;
            # a SUCCESSFUL link lacking them still states `?`.
            text += "\nlinked: n/a (link failed)"
        else:
            text += (f"\nlinked: {_project_count_text(link, 'linked')} "
                     f"({_project_rows_count(link, 'unresolved')} unresolved)")
        if failed:
            text += f"\nauto-link FAILED: {_escape_control_chars(status or '<unknown>')}"
        message = _project_link_message(link)
        if message:
            text += f"\nauto-link note: {_escape_control_chars(message)}"
        for line in _rebind_lines(link, changed_only=True) + _refused_library_lines(link):
            text += "\n" + line.strip()
    return text


def _lookup_path_lines(rows: list[Any]) -> list[str]:
    if not rows:
        return ["lookup paths: " + _empty_result()]
    lines = ["lookup paths:"]
    for row in rows:
        if isinstance(row, dict):
            lines.append(f"  {_escape_control_chars(row.get('path', '<unknown>'))}"
                         f"  ({_escape_control_chars(row.get('source', '<unknown>'))})")
        else:
            lines.append(f"  {_escape_control_chars(_render_fallback_text(row))}")
    return lines


def _sync_counts_line(sync: dict[str, Any]) -> str:
    return (f"imported {_project_rows_count(sync, 'imported')} / "
            f"skipped {_project_count_text(sync, 'skipped_existing')} / "
            f"changed {_project_rows_count(sync, 'changed')}")


# `project init`/`project libs --sync` text listed every imported row (~450 on
# a real root); capped here, a module constant so both callers agree (#1096
# A5). `--format json` is unaffected: it renders the raw payload, not this.
_SYNC_IMPORTED_LISTING_CAP = 20


def _sync_detail_lines(sync: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    imported = _field_list(sync, "imported")
    for row in imported[:_SYNC_IMPORTED_LISTING_CAP]:
        lines.append("  " + (_project_file_line(row) if isinstance(row, dict)
                             else _escape_control_chars(_render_fallback_text(row))))
    if len(imported) > _SYNC_IMPORTED_LISTING_CAP:
        lines.append(f"  +{len(imported) - _SYNC_IMPORTED_LISTING_CAP} more; "
                     "`bn project libs` lists them")
    changed = _field_list(sync, "changed")
    if changed:
        lines.append("changed on disk (not replaced; delete and re-sync to update):")
        for row in changed:
            if isinstance(row, dict):
                lines.append(f"  {_escape_control_chars(row.get('rel_realpath', '<unknown>'))}  "
                             f"({_escape_control_chars(str(row.get('project_file_id', ''))[:8])})")
            else:
                lines.append(f"  {_escape_control_chars(_render_fallback_text(row))}")
    not_elf = sync.get("skipped_not_elf")
    if isinstance(not_elf, int) and not isinstance(not_elf, bool) and not_elf:
        lines.append(f"skipped (not ELF): {not_elf}")
    for note in _field_list(sync, "notes"):
        lines.append(f"note: {_escape_control_chars(note)}")
    return lines


@_discloses
def _render_project_sync_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    lines = [f"rootfs: {_escape_control_chars(value.get('root', '<unknown>'))}  "
             f"({_escape_control_chars(value.get('platform', '<unknown>'))})"]
    lines.extend(_lookup_path_lines(_field_list(value, "lookup_paths")))
    lines.append(_sync_counts_line(value))
    lines.extend(_sync_detail_lines(value))
    return "\n".join(lines)


@_discloses
def _render_project_init_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    markers = ", ".join(_escape_control_chars(m) for m in _field_list(value, "markers")) or _empty_result()
    lines = [
        f"rootfs: {_escape_control_chars(value.get('root', '<unknown>'))}",
        f"\tplatform: {_escape_control_chars(value.get('platform', '<unknown>'))}  (markers: {markers})",
    ]
    path = _escape_control_chars(value.get("project_path", "<unknown>"))
    fallback_from = _text_value(value, "fallback_from")
    fallback_reason = _text_value(value, "fallback_reason")
    # #1096 A6b: "not writable" was said alike for a read-only mount and a
    # permission denial; the fix differs (remount, versus chown/chmod/run as
    # the owner), so the note now says which.
    why = ("is on a read-only filesystem" if fallback_reason == "read_only"
          else "is not writable by this user")
    fallback_note = (f"fallback: parent {_escape_control_chars(fallback_from)} {why} "
                     f"\u2192 cache fallback {path}") if fallback_from else None
    dry_run = _flag_field(value, "dry_run")
    if dry_run is True:
        state = "exists" if _flag_field(value, "project_exists") else "new"
        lines.append(f"project: {path}  [{state}]")
        if fallback_note:
            lines.append(fallback_note)
        lines.extend(_lookup_path_lines(_field_list(value, "lookup_paths")))
        lines.append(f"candidate libraries: {_stated_count(value, 'candidate_libraries')}")
        for note in _field_list(value, "notes"):
            lines.append(f"note: {_escape_control_chars(note)}")
        lines.append("dry-run: nothing was created, opened or imported")
        return "\n".join(lines)
    if _field_skewed("dry_run"):
        state = "unknown (unreadable dry_run)"
    elif _flag_field(value, "attached"):
        state = "attached"
    elif _flag_field(value, "created"):
        state = "created"
    else:
        state = "opened"
    instance = value.get("instance")
    lines.insert(0, f"project: {path}  [{state}]"
                 + (f"  instance: {_escape_control_chars(instance)}" if instance else ""))
    if fallback_note:
        lines.insert(1, fallback_note)
    sync = _field_dict(value, "sync")
    if sync:
        lines.extend(_lookup_path_lines(_field_list(sync, "lookup_paths")))
        lines.append("libraries: " + _sync_counts_line(sync))
        lines.extend(_sync_detail_lines(sync))
    else:
        lines.extend(_lookup_path_lines(_field_list(value, "lookup_paths")))
        # The planner's loader notes (`skipped loader path containing NUL`):
        # with no sync result to carry them, they are the plan's (#1073 review).
        for note in _field_list(value, "notes"):
            lines.append(f"note: {_escape_control_chars(note)}")
        error = _text_value(value, "sync_error")
        if error:
            # The inventory was not updated (a new project is empty), so the
            # next step is the sync itself, not `bn project files` (#1075).
            lines.append(f"libraries: sync FAILED -- {_escape_control_chars(error)}")
            lines.append("retry: `bn project libs --sync` once the cause is fixed")
            return "\n".join(lines)
        if value.get("platform") == "unknown":
            lines.append("libraries: not synced (platform unknown: no loader lookup paths)")
        else:
            lines.append("libraries: not synced (--no-libs); `bn project libs --sync` imports them")
    lines.append("next: `bn project files` lists the project; "
                 "`bn project load <path-in-project>` opens a file and links its imports")
    return "\n".join(lines)


@_discloses
def _render_project_libs_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    head = (f"rootfs: {_escape_control_chars(value.get('root', '<unknown>'))}  "
            f"({_escape_control_chars(value.get('platform', '<unknown>'))})")
    if value.get("synced_at"):
        head += f"  synced: {_escape_control_chars(value['synced_at'])}"
    libs = _field_list(value, "libs")
    if not libs:
        return head + "\n" + _empty_result("rootfs libraries") + "; `bn project libs --sync` imports them"
    lines = [head]
    for row in libs:
        if not isinstance(row, dict):
            lines.append(_escape_control_chars(_render_fallback_text(row)))
            continue
        elf_class = row.get("elf_class")
        machine = row.get("e_machine")
        kind = _escape_control_chars(f"{elf_class if elf_class is not None else '?'}/{machine if machine is not None else '?'}")
        names = ", ".join(_escape_control_chars(n) for n in _field_list(row, "names"))
        soname = _text_value(row, "soname")
        if soname is None and _field_present(row, "soname"):
            soname = _render_fallback_text(row["soname"])
        line = (f"{_escape_control_chars(str(row.get('project_file_id', ''))[:8]):<8}  {kind:<7}  "
                f"{_escape_control_chars(soname or '-'):<24}  "
                f"{_escape_control_chars(row.get('project_path', '<unknown>'))}  {names}")
        if row.get("sibling_database_id"):
            line += f"  [db {_escape_control_chars(str(row['sibling_database_id'])[:8])}]"
        lines.append(line)
    return "\n".join(lines)


def _project_count_text(value: Any, key: str) -> str:
    count = _nonnegative_count(value, key)
    return str(count) if _field_present(value, key) and not _field_skewed(key) else "?"


def _project_rows_count(value: Any, key: str) -> str:
    rows = _row_list(value, key)
    return str(len(rows)) if _field_present(value, key) and not _field_skewed(key) else "?"


def _project_link_message(value: Any) -> str | None:
    message = _text_value(value, "message")
    notes = []
    for note in _field_list(value, "notes"):
        if isinstance(note, str):
            notes.append(note)
        else:
            _record_skew("notes")
    return message or "; ".join(notes) or None


def _project_link_lines(link: dict[str, Any]) -> list[str]:
    """The lines both `project link` views share: the libraries table, the
    counts line, the unresolved imports and the ambiguities."""
    lines: list[str] = []
    for row in _row_list(link, "libraries"):
        name = _escape_control_chars(_text_value(row, "name") or "<unknown>")
        resolved = _flag_field(row, "resolved")
        if resolved is True:
            lines.append(f"  {name:<24} -> {_escape_control_chars(_text_value(row, 'project_path') or '<unknown>')}"
                         f"  ({_escape_control_chars(_text_value(row, 'backing') or 'raw')})")
        elif resolved is None:
            lines.append(f"  {name:<24} -> (resolution unknown)")
        else:
            reason = _text_value(row, "reason")
            lines.append(f"  {name:<24} -> (not in project)" if not reason
                         else f"  {name:<24} -> (unresolved: {_escape_control_chars(reason)})")
    lines.append(f"linked {_project_count_text(link, 'linked')}  "
                 f"relinked {_project_count_text(link, 'relinked')}  "
                 f"rebound {_project_count_text(link, 'rebound')}  "
                 f"unresolved {_project_rows_count(link, 'unresolved')}")
    lines.extend(_rebind_lines(link))
    for row in _row_list(link, "unresolved"):
        lines.append(f"  {_escape_control_chars(_text_value(row, 'symbol') or '<unknown>')}  "
                     f"{_escape_control_chars(_text_value(row, 'reason') or '')}".rstrip())
    ambiguous = _field_list(link, "ambiguous_libraries")
    if ambiguous:
        lines.append("ambiguous (first lookup-path match used): "
                     + ", ".join(_escape_control_chars(_render_fallback_text(a))
                                 for a in ambiguous))
    return lines


@_discloses
def _render_project_link_text(value: Any) -> str:
    """The `--verbose` view of `project link`: status, then the shared lines."""
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    status = _escape_control_chars(_text_value(value, "status") or "<unknown>")
    preview = _flag_field(value, "preview")
    dry_run = _flag_field(value, "dry_run")
    head = f"project link: {status}" + ("  [preview]" if preview is True or dry_run is True else "")
    lines = [head, "libraries:"]
    lines.extend(_project_link_lines(value))
    message = _project_link_message(value)
    if message:
        lines.append(f"note: {_escape_control_chars(message)}")
    scope = [_escape_control_chars(s) for s in _field_list(value, "scope")]
    if scope:
        lines.append("scope: " + ", ".join(scope))
    return "\n".join(lines)


@_discloses
def _render_project_export_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    return (f"exported: {_escape_control_chars(value.get('dest', '<unknown>'))}"
            f"\n\tproject file: {_escape_control_chars(value.get('project_file_id', '<unknown>'))}")


def _rebind_lines(link: Any, *, changed_only: bool = False) -> list[str]:
    """One `rebound: <name> <old id> -> <new id>` line per provider change in a
    link result (#1078): the count alone hid WHICH file an import was moved
    onto. *changed_only* skips first bindings (no previous provider), which is
    what a restart replay reports -- a replayed database that comes back bound
    as it was saved prints nothing."""
    lines = []
    for row in _row_list(link, "rebinds"):
        from_id = _text_value(row, "from_id")
        if changed_only and not from_id:
            continue
        name = _escape_control_chars(_text_value(row, "name") or "<unknown>")
        to_id = _escape_control_chars(_text_value(row, "to_id") or "<unknown>")
        to_path = _text_value(row, "to_path")
        where = f" ({_escape_control_chars(to_path)})" if to_path else ""
        lines.append(
            f"  rebound: {name} {_escape_control_chars(from_id) if from_id else _empty_result()} "
            f"-> {to_id}{where}")
    return lines


def _refused_library_lines(link: Any) -> list[str]:
    """One `unresolved: <name> <reason>` line per NEEDED library the resolver
    REFUSED to bind although an inventory row matched (#1078) -- a provider
    gone and only a different-content alias left. Printed where the libraries
    table is not: a load's and a restart replay's summary."""
    lines = []
    for row in _row_list(link, "libraries"):
        reason = _text_value(row, "reason")
        if _flag_field(row, "resolved") is False and reason:
            lines.append(
                f"  unresolved: {_escape_control_chars(_text_value(row, 'name') or '<unknown>')}"
                f"  {_escape_control_chars(reason)}")
    return lines


@_discloses
def _render_project_delete_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    lines = [f"deleted: {_escape_control_chars(value.get('project_file_id', '<unknown>'))}"]
    dependents = _row_list(value, "dependents")
    if dependents:
        # #1078: a forced delete of a linked provider names what it orphaned.
        lines.append(
            f"warning: this file was the linked provider of {len(dependents)} target(s); "
            "their imports need relinking (`bn project link -t <selector>`):")
        for row in dependents:
            where = (f"open as {_escape_control_chars(_text_value(row, 'selector') or '?')}"
                     if _flag_field(row, "open") else "saved database")
            names = ", ".join(
                _escape_control_chars(str(n)) for n in _field_list(row, "libraries"))
            # The record names the library's other file (its database, or the
            # raw file behind one): say which, so the row explains itself.
            provider_path = _text_value(row, "provider_path")
            through = f" through {_escape_control_chars(provider_path)}" if provider_path else ""
            lines.append(
                f"  {_escape_control_chars(_text_value(row, 'project_path') or '<unknown>')}"
                f"  ({where}; {names}{through})")
    record_error = _text_value(value, "link_record_error")
    if record_error:
        # A forced delete past a link record that could not be read: nobody
        # could say what depended on the file.
        lines.append(
            "warning: could not tell which targets were linked to this file: "
            f"{_escape_control_chars(record_error)}")
    return "\n".join(lines)


@_discloses
def _render_project_close_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    lines = [f"closed project: {_escape_control_chars(value.get('path', '<unknown>'))}"]
    closed = _field_list(value, "targets_closed")
    if not closed:
        lines.append(_empty_result("targets closed"))
        return "\n".join(lines)
    lines.append("targets closed:")
    unsaved_any = False
    for row in closed:
        if not isinstance(row, dict):
            lines.append(f"- {_escape_control_chars(_render_fallback_text(row))}")
            continue
        unsaved = row.get("unsaved") is True
        unsaved_any = unsaved_any or unsaved
        marker = "  [unsaved changes discarded]" if unsaved else ""
        lines.append(f"- {_escape_control_chars(row.get('path', '<unknown>'))}{marker}")
    if unsaved_any:
        lines.append("")
        lines.append("warning: unsaved mutations were discarded (--force).")
    return "\n".join(lines)


_FINDING_CAVEAT = (
    "Freshness checks evidence currency, not claim truth; acceptance requires explicit review."
)


def _finding_heading(row: dict[str, Any]) -> str:
    for key in ("id", "type", "review_state", "freshness"):
        _text_value(row, key)
    _count_field(row, "revision")
    return (f"{_escape_control_chars(row.get('id', '<unknown>'))} "
            f"r{_escape_control_chars(row.get('revision', '?'))} "
            f"type={_escape_control_chars(row.get('type', '<unknown>'))} "
            f"review={_escape_control_chars(row.get('review_state', '<unknown>'))} "
            f"freshness={_escape_control_chars(row.get('freshness', 'unknown'))}")


def _finding_detail_lines(row: dict[str, Any]) -> list[str]:
    lines = [_finding_heading(row)]
    # Validate known shapes for disclosure, but render the original values:
    # malformed qualifications must not disappear into fake empty containers.
    for key in ("claim", "kind", "author", "claim_revision", "scope", "scope_evidence",
                "assumptions", "limitations", "next_steps", "dependencies", "tags", "evidence",
                "reviews", "freshness_reasons", "reasons", "checks", "replacement",
                "latest_revision", "created_at", "updated_at", "action"):
        if key not in row:
            continue
        value = row[key]
        if key in ("scope", "scope_evidence", "assumptions", "limitations",
                   "next_steps", "dependencies", "tags", "evidence", "reviews",
                   "freshness_reasons", "reasons", "checks"):
            _field_list(row, key)
            if isinstance(value, list):
                if not value:
                    continue
                lines.append(f"{key}:")
                lines.extend(f"  - {_escape_control_chars(json.dumps(item, ensure_ascii=False))}" for item in value)
            else:
                lines.append(f"{key}: {_escape_control_chars(json.dumps(value, ensure_ascii=False))}")
        else:
            if key == "action":
                _field_dict(row, key)
            elif key in ("claim_revision", "latest_revision"):
                _count_field(row, key)
            else:
                _text_value(row, key)
            lines.append(f"{key}: {_escape_control_chars(json.dumps(value, ensure_ascii=False))}")
    return lines


@_discloses
def _render_project_finding_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    return "\n".join([*_finding_detail_lines(value), _FINDING_CAVEAT])


def _finding_page_line(value: dict[str, Any]) -> str:
    return (f"total={_escape_control_chars(value.get('total', '?'))} "
            f"offset={_escape_control_chars(value.get('offset', '?'))} "
            f"limit={_escape_control_chars(value.get('limit', '?'))} "
            f"has_more={_escape_control_chars(str(value.get('has_more', '?')).lower())}")


@_discloses
def _render_project_findings_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    lines = [_finding_page_line(value)]
    rows = _field_list(value, "items")
    if _field_skewed("items"):
        lines.append(f"items: {_escape_control_chars(json.dumps(value['items'], ensure_ascii=False))}")
    elif not rows:
        lines.append(_empty_result("findings"))
    for index, row in enumerate(rows):
        if isinstance(row, dict):
            lines.extend(_finding_detail_lines(row))
        else:
            _record_skew(f"items[{index}]")
            lines.append(_escape_control_chars(json.dumps(row, ensure_ascii=False)))
    lines.append(_FINDING_CAVEAT)
    return "\n".join(lines)


@_discloses
def _render_project_finding_context_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    lines = [_finding_page_line(value)]
    # Record shape mismatches without disguising their raw payload as an empty
    # group. The other groups can still carry usable findings.
    groups = _field_dict(value, "groups")
    if _field_skewed("groups"):
        lines.append(f"groups: {_escape_control_chars(json.dumps(value['groups'], ensure_ascii=False))}")
    for group in groups:
        rows = _field_list(groups, group)
        lines.append(f"{_escape_control_chars(group)}:")
        if groups[group] is not None and not isinstance(groups[group], list):
            lines.append(f"  {_escape_control_chars(json.dumps(groups[group], ensure_ascii=False))}")
        elif not rows:
            lines.append("  " + _empty_result("findings"))
        for index, row in enumerate(rows):
            if isinstance(row, dict):
                detail = _finding_detail_lines(row)
            else:
                _record_skew(f"{group}[{index}]")
                detail = [_escape_control_chars(json.dumps(row, ensure_ascii=False))]
            lines.extend(f"  {line}" for line in detail)
    lines.append(_FINDING_CAVEAT)
    return "\n".join(lines)


@_discloses
def _render_project_finding_check_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    return "\n".join([*_finding_detail_lines(value),
                      "Read-only check: no review was added.", _FINDING_CAVEAT])


@_discloses
def _render_project_finding_types_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _escape_control_chars(_render_fallback_text(value))
    lines = ["Finding types (counts of latest records):"]
    for row in _field_list(value, "types"):
        if not isinstance(row, dict):
            lines.append(_escape_control_chars(_render_fallback_text(row)))
            continue
        lines.append(f"{_escape_control_chars(row.get('type', '<unknown>'))} "
                     f"count={_escape_control_chars(row.get('count', '?'))}")
        lines.append(f"  description: {_escape_control_chars(row.get('description', ''))}")
        lines.append(f"  action: {_escape_control_chars(row.get('action', ''))}")
    return "\n".join(lines)


@_discloses
def _render_session_start_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    lines = [
        f"instance: {value.get('instance_id', '<unknown>')}",
        f"pid: {value.get('pid', '<unknown>')}",
        f"socket: {value.get('socket_path', '<unknown>')}",
    ]
    # #992: which checkout this bridge runs.
    if value.get("source_dir"):
        lines.append(f"source: {value['source_dir']}")
    loaded = _field_list(value, "loaded")
    if loaded:
        lines.append("")
        lines.append("loaded:")
        for item in loaded:
            if isinstance(item, dict):
                error = item.get("error")
                if error:
                    # #857 r4 minor: name the path actually TRIED. A restart
                    # reloads a saved target from its backing database, so
                    # printing only the target's filename pointed the reader at a
                    # file that was never opened and hid the missing database.
                    attempted = item.get("attempted_path")
                    where = f"{item.get('path', '<unknown>')}"
                    if attempted and attempted != item.get("path"):
                        where += f" (tried {attempted})"
                    lines.append(f"- {where} [error: {error}]")
                elif value.get("detached"):
                    lines.append(
                        f"- {item.get('path', '<unknown>')} "
                        f"[job {item.get('job_id', '?')} "
                        f"{item.get('state', 'queued')}]"
                    )
                    if item.get("status_command"):
                        lines.append(f"  poll: {item['status_command']}")
                        # #1036 item 6: the blocking form, so no agent writes
                        # its own poll loop.
                        lines.append(f"  wait: {item['status_command']} --wait")
                else:
                    mark = "  [not analyzed]" if item.get("analyzed") is False else ""
                    lines.append(f"- {item.get('path', '<unknown>')}{mark}")
                    # #996: the target THIS load opened. `targets` is every open
                    # view, so listing it repeated earlier binaries' selectors
                    # under later paths; an older bridge without `target` keeps
                    # the full list.
                    lines.extend(_loaded_target_lines(item))
                    # #1078: a replayed project target whose auto-link moved
                    # an import onto a DIFFERENT provider says which; a
                    # count buried in `link` is not disclosure.
                    if _field_present(item, "link"):
                        link = _field_dict(item, "link")
                        lines.extend(_rebind_lines(link, changed_only=True))
                        lines.extend(_refused_library_lines(link))
                for note in _field_list(item, "notes"):
                    lines.append(f"  note: {note}")
            else:
                lines.append(f"- {_render_fallback_text(item)}")
    project = _field_dict(value, "project")
    if project:
        path = _escape_control_chars(project.get("path", "<unknown>"))
        error = _text_value(project, "error")
        lines.append("")
        if error:
            lines.append(f"project reopen FAILED: {path}: {_escape_control_chars(error)}")
        elif _flag_field(project, "opened") is True:
            lines.append(f"project reopened: {path}")
    project_roots = _field_list(value, "project_roots")
    if project_roots:
        lines.append("")
        lines.append(f"projects: {', '.join(str(root) for root in project_roots)}")
    association_error = value.get("project_association_error")
    if association_error:
        lines.append("")
        lines.append(f"project association error: {association_error}")
        lines.append(
            f"hint: bare `bn` commands from this checkout won't route to this "
            f"session; pass "
            f"{instance_option(str(value['instance_id'])) if value.get('instance_id') else '-i <id>'}"
        )
    if value.get("reload_capture_failed"):
        lines.append("")
        lines.append(
            f"target capture error: {value.get('reload_capture_error', '<unknown>')}"
        )
        lines.append(
            "hint: open targets could not be listed before the restart, so none were reloaded"
        )
    if value.get("stopped"):
        lines.append("")
        lines.append("session stopped: no binaries loaded successfully")
    elif value.get("stopped") is False:
        lines.append("")
        lines.append(
            f"cleanup error: {value.get('cleanup_error') or 'timed out waiting for teardown'}"
        )
        lines.append("warning: bridge process may still be running; no clean stop was confirmed")
    lines.extend(_discarded_unsaved_lines(value))
    lines.extend(_restart_env_lines(value))
    return "\n".join(lines)


def _restart_env_lines(value: dict[str, Any]) -> list[str]:
    """The one `env:` line `session restart` prints about the new bridge's
    BN_* environment (#1076): which keys came from the old bridge's record,
    which the caller overrode, which the caller added, and which credential
    keys the old bridge had that the record never held. Nothing when nothing
    differs; a note when the record predates the field (or is malformed) and
    so nothing could be replayed."""
    report = _field_dict(value, "env")
    if not report:
        return []
    if _flag_field(report, "recorded") is False:
        return [
            "env: no recorded environment for this instance; restarted with the "
            "caller's environment"
        ]
    def names(key: str) -> str:
        # Key names come from a registry file; escaped like every other
        # payload string so one cannot forge a line or carry an escape code.
        return ", ".join(_escape_control_chars(str(name)) for name in _field_list(report, key))

    parts = [
        f"{verb} {names(verb)}"
        for verb in ("replayed", "overridden", "added")
        if _field_list(report, verb)
    ]
    # A credential's value is never recorded; say which one the restart could
    # not carry, since the new bridge now runs without it.
    if _field_list(report, "not_recorded"):
        parts.append(f"not recorded: {names('not_recorded')} (re-export it)")
    return [f"env: {'; '.join(parts)}"] if parts else []


@_discloses
def _render_session_status_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    items = _field_list(value, "items")
    if not items:
        return _empty_result("load jobs")
    lines = []
    for item in items:
        if not isinstance(item, dict):
            lines.append(_render_fallback_text(item))
            continue
        result = _field_dict(item, "result")
        mark = "  [not analyzed]" if result.get("analyzed") is False else ""
        lines.append(
            f"{item.get('job_id', '<unknown>')}  "
            f"{item.get('state', '<unknown>')}  "
            f"{item.get('path', '<unknown>')}{mark}"
        )
        if item.get("error"):
            lines.append(f"  error: {item['error']}")
        if result:
            # #1035 item 3: the target THIS job opened, as the foreground start
            # prints it -- `targets` is every view open when it finished, so
            # each job listed every earlier binary too. #1036 item 2: and the
            # load's notes (a restored or skipped cache entry, inherited counts),
            # which a detached start otherwise showed only in JSON.
            lines.extend(_loaded_target_lines(result))
            for note in _field_list(result, "notes"):
                lines.append(f"  note: {note}")
    # A job-specific poll that has NOT finished names the exact command to
    # re-run, so text mode never leaves the caller reconstructing it. Terminal
    # jobs drop the hint: re-polling a finished job is pure waste and would
    # contradict `terminal: true`.
    status_command = value.get("status_command")
    if status_command and value.get("terminal") is False:
        lines.append(f"  poll: {status_command}")
    waited = _field_dict(value, "waited")
    if waited.get("timed_out"):
        lines.append(
            f"  wait: timed out after {waited.get('seconds', '?')}s with the job "
            "still running")
    return "\n".join(lines)


def _loaded_target_lines(item: dict[str, Any]) -> list[str]:
    """The `  target:` line of one completed load: the target THAT load opened
    (#996), with the `-t` argument quoted so it pastes as printed (#1033 item
    3). An older bridge without `target` keeps the full `targets` list."""
    own = _field_dict(item, "target")
    rows = [own] if own else _field_list(item, "targets")
    lines = []
    for tgt in rows:
        if isinstance(tgt, dict) and tgt.get("selector"):
            lines.append(
                f"  target: {tgt['selector']}"
                f"   (pass {target_option(str(tgt['selector']))}; "
                f"id {tgt.get('target_id', '?')})")
    return lines
    return "\n".join(lines)


@_discloses
def _render_session_stop_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    if value.get("stopped") is False:
        return "\n".join([
            f"stop failed: {value.get('instance_id', '<unknown>')}",
            f"error: {value.get('error') or 'timed out waiting for teardown'}",
            "warning: bridge process may still be running; no clean stop was confirmed",
        ])
    line = f"stopped: {value.get('instance_id', '<unknown>')}"
    method = value.get("method")
    if method:
        line += f" ({method})"
    return "\n".join([line, *_discarded_unsaved_lines(value)])


def _discarded_unsaved_lines(value: dict[str, Any]) -> list[str]:
    """The `[unsaved changes discarded]` disclosure for a `session stop` /
    `session restart --discard-unsaved` result -- the same marker and warning
    `bn close` prints, so a reader learns one shape for a discard."""
    discarded = _field_list(value, "discarded_unsaved")
    if not discarded:
        return []
    lines = ["", "discarded:"]
    for entry in discarded:
        path = entry.get("path") if isinstance(entry, dict) else entry
        lines.append(f"- {path or '<unknown>'}  [unsaved changes discarded]")
    lines.append("")
    lines.append(
        "warning: unsaved mutations were discarded. "
        "use `bn save` before stopping or restarting a session to persist them."
    )
    return lines


@_discloses
def _render_session_list_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    instances = _field_list(value, "items", "instances")
    if not instances:
        return _empty_result("sessions")
    lines = []
    for item in instances:
        if not isinstance(item, dict):
            lines.append(_render_fallback_text(item))
            continue
        head = str(item.get("selector") or item.get("instance_id") or "<unknown>")
        if item.get("sticky"):
            head += " [sticky]"
        parts = [head, f"pid={item.get('pid', '<unknown>')}"]
        rss = item.get("rss_mb")
        if rss is not None:
            parts.append(f"rss={rss}MB")
        if item.get("started_at"):
            parts.append(f"started={item['started_at']}")
        # The project this bridge owns, when it publishes one.
        project = _field_dict(item, "project")
        if project and project.get("name"):
            parts.append(f"project={project['name']}")
        lines.append("  ".join(parts))
        if item.get("socket_path"):
            lines.append(f"  socket: {item['socket_path']}")
        # #992: which checkout this bridge runs.
        if item.get("source_dir"):
            lines.append(f"  source: {item['source_dir']}")
        binaries = _field_list(item, "binaries")
        if binaries:
            lines.append(f"  open: {', '.join(str(b) for b in binaries)}")
        # #733 F1: read directly, NOT through `_stated_count` -- that helper
        # reads an explicit null as a real 0, which is exactly the fabricated
        # "nothing would be discarded" this field exists to avoid.
        unsaved = item.get("unsaved_targets")
        if isinstance(unsaved, int) and not isinstance(unsaved, bool):
            lines.append(f"  unsaved targets: {unsaved}")
        elif item.get("unsaved_targets_unavailable"):
            lines.append(
                f"  unsaved targets: unknown — {item['unsaved_targets_unavailable']}"
            )
        project_roots = _field_list(item, "project_roots")
        if project_roots:
            lines.append(
                f"  projects: {', '.join(str(root) for root in project_roots)}"
            )
    total_rss = value.get("total_rss_mb")
    if total_rss is not None and instances:
        lines.append("")
        lines.append(f"total rss: {total_rss}MB")
    return "\n".join(lines)


@_discloses
def _render_instance_find_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    items = _field_list(value, "items")
    if not items:
        return f"no instance has a binary matching {value.get('query')!r}"
    lines = []
    for item in items:
        if not isinstance(item, dict):
            lines.append(f"{item!r}")
            continue
        selector = str(item.get("selector") or item.get("instance_id") or "<unknown>")
        lines.append(f"{selector}  (instance {item.get('instance_id')})")
        lines.append(f"  {item.get('binary')}")
    return "\n".join(lines)


def _pointer_size_label(size: Any) -> str:
    """``4`` -> ``4 bytes``; anything not a usable byte count renders as nothing.

    A bogus or absent width must not print as a confident ``0 bytes`` -- the
    detail rows drop empty values, so an older bridge that doesn't report the
    field simply omits the line.
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 8:
        return ""
    return f"{size} byte{'s' if size != 1 else ''}"


def _yes_no(flag: Any) -> str:
    """``True``/``False`` -> ``yes``/``no``; anything else renders as nothing, so
    an older bridge that does not report the field simply omits the row."""
    return "yes" if flag is True else "no" if flag is False else ""


def _dynamic_section_notes(value: Any) -> list[str]:
    """The `dynamic_section_notes` a target info / imports payload carries: why
    part of the ELF dynamic section was out of range and skipped (#987 review),
    escaped for one text line each."""
    return [_escape_control_chars(str(note))
            for note in _field_list(value, "dynamic_section_notes")]


def _render_target_summary(value: dict[str, Any]) -> str:
    view_id = value.get("view_id")
    label = value.get("selector") or value.get("target_id") or "<unknown>"
    prefix = f"[{view_id}] " if view_id is not None else ""
    lines = [f"{prefix}{label}"]
    if value.get("active"):
        lines[0] += " [active]"
    if value.get("sticky"):
        lines[0] += " [sticky]"
    # Flag a --quick (unanalyzed) view in text, not just JSON, so a cold agent
    # doesn't trust an empty/partial result from a view whose analysis is pending.
    if value.get("analyzed") is False:
        lines[0] += " [not analyzed]"
    # #733 F1: the destructive question ("will closing this discard work?")
    # answered where a reader is already looking.
    if value.get("unsaved") is True:
        lines[0] += " [unsaved]"

    details = [
        # #996: which bridge answered. `target info` stamps it on the one row;
        # `target list` puts it on the envelope (one header line), so a row
        # without the key renders as before.
        ("instance", value.get("instance")),
        ("target", value.get("target_id")),
        ("view", value.get("view_id")),
        ("kind", value.get("view_name")),
        # Surface analysis_state (full/quick) in text too -- the bn-re methodology
        # tells agents to gate their survey on it, and on a quick-loaded view it
        # explains an apparently-empty result rather than "empty binary" (#378).
        ("analysis", value.get("analysis_state")),
        # The committed-but-unsaved ledger and BN's generic modified bit, both
        # rendered as text so an absent key drops out of the detail rows while a
        # real `False` still prints (#733 F1).
        ("unsaved", _yes_no(value.get("unsaved"))),
        ("engine modified", _yes_no(value.get("engine_modified"))),
        ("file", value.get("filename")),
        # #1036 item 5: where this target's analysis lives when that is not
        # `file` (a save re-homed and restored the live filename), and the
        # copies exported from it -- which are never where it saves or
        # restarts from.
        ("database", value.get("database_path")),
        # The path-in-project of a project-backed target;
        # absent (empty) on a standalone target, so the row drops out.
        ("project", value.get("project_path")),
        ("exported to", ", ".join(str(p) for p in _field_list(value, "exports"))),
        ("arch", value.get("arch")),
        ("platform", value.get("platform")),
        # Pointer width + byte order, so a text-mode reader decoding a raw dump
        # doesn't have to infer them from the arch *name* (which says nothing for
        # an architecture it hasn't memorized). Rendered as bytes, matching the
        # `address_size` field rather than restating it in bits.
        ("pointer size", _pointer_size_label(value.get("address_size"))),
        ("endianness", value.get("endianness")),
        # Preferred/image base BN loaded at (#564) -- for a PIE binary this is the
        # rebase anchor a debugger handoff needs, so surface it beside entry.
        ("image base", value.get("image_base")),
        ("entry", value.get("entry_point")),
    ]
    for key, item in details:
        if item not in (None, ""):
            lines.append(f"\t{key}: {item}")
    # Live analysis phase/counts while a long `bn refresh` runs (#321), so a text
    # user can watch a large-target analysis on another connection instead of
    # guessing it's wedged. Shown for any *active* phase -- some phases (Discovery,
    # ExtendedAnalyze) legitimately report 0/0 -- and hidden only when idle/not
    # started, so the line doesn't flicker away mid-analysis. Counts appended when
    # a meaningful total is known.
    prog = _field_dict(value, "analysis_progress")
    state = prog.get("state")
    if state and state not in ("IdleState", "InitialState"):
        total = prog.get("total") or 0
        counts = f" {prog.get('count')}/{total}" if total else ""
        lines.append(f"\tanalysis progress: {state}{counts}")
    # Function-count + named-vs-auto-named summary that every agent reaches for
    # first (#122). Counts reflect the current analysis state (a --quick view
    # reports what it has so far; analysis_state already flags that).
    fn_count = value.get("function_count")
    if fn_count is not None:
        summary = f"{fn_count} functions"
        named = value.get("named_function_count")
        unnamed = value.get("unnamed_function_count")
        if named is not None and unnamed is not None:
            parts = [f"{named} named", f"{unnamed} auto-named"]
            imported = value.get("imported_function_count")
            if imported:
                parts.append(f"{imported} imported")
            summary += f" ({', '.join(parts)})"
        lines.append(f"\tfunctions: {summary}")
        # #757: `_function_name_summary` now COLLAPSES duplicated start
        # addresses, so this number is no longer BN's raw record count. The
        # note goes here, under the count it modifies, rather than being
        # composed onto `target info` beside the annotations block: a
        # post-collapse number and the reason it shrank must not be separable,
        # and `target info` is the first command an agent runs. Absent keys add
        # nothing, so `target list` rows (which carry no collapse) and a clean
        # view render exactly as before.
        duplicate_starts = _duplicate_starts_note(value, total_key="function_count")
        if duplicate_starts:
            lines.append(f"\t{duplicate_starts}")
    import_symbols = value.get("import_symbol_count")
    if import_symbols is not None:
        imported_functions = value.get("imported_function_count")
        callable_suffix = (
            f", {imported_functions} callable function targets"
            if imported_functions is not None
            else ""
        )
        lines.append(
            f"\timports: {import_symbols} symbols{callable_suffix}"
        )
    # #969: the dependency list, on `target info` (target list rows carry no
    # such key and render nothing). Declared-but-empty is a real answer -- a
    # static or non-ELF target has no DT_NEEDED -- so it prints as a zero.
    if _field_declared(value, "needed_libraries"):
        needed = [_escape_control_chars(str(lib)) for lib in _field_list(value, "needed_libraries")]
        listed = ", ".join(needed) if needed else "0 (no DT_NEEDED entries)"
        lines.append(f"\tneeded libraries: {listed}")
    for key in ("soname", "rpath", "runpath"):
        text = _text_value(value, key)
        if text:
            lines.append(f"\t{key}: {_escape_control_chars(text)}")
    for note in _dynamic_section_notes(value):
        lines.append(f"\t! dynamic section: {note}")
    # Segment-level detail only when present -- target info --verbose adds it;
    # target list rows do not, so this stays out of the list view. (F21)
    segments = _field_list(value, "segments")
    if segments:
        lines.append("\tsegments:")
        for seg in (s for s in segments if isinstance(s, dict)):
            perms = "".join(
                flag if seg.get(name) else "-"
                for name, flag in (("readable", "r"), ("writable", "w"), ("executable", "x"))
            )
            lines.append(
                f"\t\t{seg.get('start')}-{seg.get('end')} {perms} ({seg.get('length')} bytes)"
            )
    return "\n".join(lines)


@_discloses
def _render_target_list_text(value: Any) -> str:
    # Accept both the {kind, items} envelope (#358) and a bare list (older
    # callers / raw socket clients).
    if _field_declared(value, "items"):
        # Called for its RECORDING side effect, not its value: a malformed
        # listing must reach the disclosure, but this renderer then echoes the
        # raw payload below, which is strictly MORE information than a note --
        # so the echo keeps the raw value and the skew is recorded anyway (#619).
        _field_list(value, "items")
        items = _as_dict(value)["items"]
    else:
        items = value
    if not isinstance(items, list):
        return _render_fallback_text(value)
    body = "\n\n".join(
        _render_target_summary(item) if isinstance(item, dict) else _render_fallback_text(item)
        for item in items
    ) if items else _empty_result("targets")
    # #996: the answering instance, once, above the rows it owns -- an empty
    # listing included, since "which bridge has nothing open" is the question.
    instance = _text_value(value, "instance") if isinstance(value, dict) else None
    return f"instance: {instance}\n{body}" if instance else body


@_discloses
def _render_target_info_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    return _render_target_summary(value)


def _database_flags_fragment(annotations: Any) -> str:
    """``, opened-from-database=<bool>, restored-from-cache=<bool>`` for the
    existing-annotations line of `target info` and `evidence orient` (#1036
    item 5: one flag used to mean "opened from any .bndb" while reading as
    "restored from the shared cache"). Through the flag choke point, for the
    one shape a raw truthiness test gets exactly backwards ("false")."""
    opened = _flag_field(annotations, "opened_from_database")
    restored = _flag_field(annotations, "restored_from_cache")
    return (f", opened-from-database={bool(opened)}"
            f", restored-from-cache={bool(restored)}")


def _own_save_lines(annotations: Any) -> list[str]:
    """The line saying the database this view opened is a FILE this bridge
    saved or exported (and still the file it wrote) -- which says who wrote
    the file, not who wrote its annotations (#1036 item 5)."""
    own = _field_dict(annotations, "written_by_this_bridge")
    if not own:
        return []
    kind = "exported" if own.get("kind") == "export" else "saved"
    source = _text_value(own, "filename") or _text_value(own, "target_id") or "<unknown>"
    saved_at = _text_value(own, "saved_at")
    when = f" at {saved_at}" if saved_at else ""
    lines = [(f"opened from a file this bridge {kind} from {source}{when}; that says who "
              "wrote the file, not who wrote its annotations")]
    return lines


def _source_verified_fragment(annotations: Any) -> str:
    """The ``, source-verified=<true|false|unknown>`` tail of the existing-
    annotations line, shared by `target info` and `evidence orient` so the
    load-time provenance verdict is readable in text as well as JSON. ``unknown``
    is the bridge's explicit null (no database was judged); an older bridge
    that never sent the key prints nothing, so its line is unchanged.
    """
    if not _field_declared(annotations, "source_verified"):
        return ""
    verdict = _flag_field(annotations, "source_verified")
    if verdict is None:
        return ", source-verified=unknown"
    return f", source-verified={'true' if verdict else 'false'}"


@_discloses
def _render_target_info_annotations_text(value: Any) -> str:
    """Render the #793 annotation counts / provenance block for `target info`.

    Its own function (composed onto `_render_target_info_text` by the command,
    NOT folded into `_render_target_summary`) because `target list` renders every
    row through that summary: folding it in would print a provenance block per
    named target, and the fact this block states is about ONE view.

    The wording is deliberately the same as `_render_orient_text`'s
    `existing_annotations` block: one bridge key, one fact, two commands -- an
    agent that read the line on `evidence orient` must recognize it here. The
    INDENT follows this renderer's own grammar (tab-indented detail lines).

    Returns "" when the payload carries no block at all -- an older bridge, or a
    `target list` row -- so ABSENT stays distinguishable from a block that
    reported zeroes, and the composed render is then byte-identical to the
    pre-#793 output.
    """
    if not _field_present(value, "existing_annotations"):
        return ""
    annotations = _field_dict(value, "existing_annotations")
    if annotations.get("unavailable"):
        return f"\texisting annotations: unavailable — {annotations['unavailable']}"
    # #619/#733 F2: every count goes through the choke point, so a counter the
    # bridge sent in a shape no count reads prints `?` ON THE LINE a caller acts
    # on, instead of a confident `0` that would read as "this view is pristine".
    # #733 F2's analyst/placeholder split prints only when the bridge reports it:
    # an absent key omits its fragment rather than fabricating a zero.
    row = (
        f"\texisting annotations: comments={_stated_count(annotations, 'comments')}, "
        f"function-docs={_stated_count(annotations, 'function_comments')}, "
        f"user-symbols={_stated_count(annotations, 'user_symbols')}"
    )
    if _field_present(annotations, "analyst_symbols"):
        row += f", analyst-symbols={_stated_count(annotations, 'analyst_symbols')}"
        if _field_present(annotations, "placeholder_symbols"):
            row += f", placeholders={_stated_count(annotations, 'placeholder_symbols')}"
    row += _database_flags_fragment(annotations)
    row += _source_verified_fragment(annotations)
    lines = [row]
    lines.extend(f"\t{line}" for line in _own_save_lines(annotations))
    hint = annotations.get("provenance_hint")
    if hint:
        lines.append(f"\t! {hint}")
    return "\n".join(lines)


def _render_target_choice(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    return target_row(value)


def _render_target_choices(value: Any) -> str:
    """The multi-target hint block, rendered from a `list_targets` reply.

    Byte-identical to what the bridge resolver prints for the same condition
    (#688): one grammar, `src/bn/target_hint.py`, so an agent that learned the
    pre-flight refusal parses the resolver's too. Row rendering stays per-item
    here because these rows come off the wire and a non-dict one must degrade
    rather than raise.
    """
    if not isinstance(value, list):
        return _render_fallback_text(value)
    if not value:
        return _EMPTY_RESULT
    return "\n".join(open_target_lines(value, row=_render_target_choice))


@_discloses
def _render_instance_use_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    line = f"instance: {value.get('instance_id', '<unknown>')}"
    cleared = value.get("cleared_target_pin")
    if cleared:
        line += f"\ncleared stale target pin {cleared!r} (belonged to the previous instance)"
    return line


@_discloses
def _render_target_use_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    return f"target: {value.get('target', '<unknown>')}"


@_discloses
def _render_pin_clear_text(value: Any) -> str:
    """Render `instance clear` / `target clear` confirmations."""
    return "cleared"


@_discloses
def _render_instance_gc_text(value: Any) -> str:
    """Render the `instance gc` cache-cleanup summary."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    # Counts are summed, so a non-numeric one raised a TypeError and cost the
    # whole text view -- the same crash #619 replaced everywhere else, still live
    # here because these fields are scalars rather than containers.
    # Through the count choke point: silently defaulting these to 0 stopped the
    # TypeError but made an unreadable count render as a confident "0 reaped",
    # which is the other half of the same bug (#619).
    # `_stated_count`, because every one of these numbers is STATED: "reaped 0
    # logs" from an unreadable counter reads byte-identically to a real zero,
    # and the caller's reading of it ("nothing was reaped") is a decision the
    # trailing disclosure note arrives too late for.
    logs = _stated_count(value, "logs_removed")
    socks = _stated_count(value, "sockets_removed")
    last = _stated_count(value, "last_used_removed")
    regs = _stated_count(value, "registries_purged")
    live = value.get("live_instances", 0)
    # The same rule twice on purpose: `_stated_count` for what is PRINTED, the
    # int for the "anything at all?" test. A refused counter must not be summed
    # into a confident "nothing to reap" either -- that is the same claim as a
    # fabricated zero, one branch up. (`_count_field` re-reads are idempotent;
    # `_record_skew` dedupes.)
    reaped = (_count_field(value, "logs_removed")
              + _count_field(value, "sockets_removed")
              + _count_field(value, "last_used_removed")
              + _count_field(value, "registries_purged"))
    if reaped == 0 and not any(_field_skewed(key) for key in
                               ("logs_removed", "sockets_removed",
                                "last_used_removed", "registries_purged")):
        return f"gc: nothing to reap ({live} live instance{'' if live == 1 else 's'})"
    return (
        f"gc: reaped {logs} log{'' if logs == '1' else 's'}, "
        f"{socks} orphan socket{'' if socks == '1' else 's'}, "
        f"{last} last-used sidecar{'' if last == '1' else 's'}, "
        f"{regs} dead registr{'y' if regs == '1' else 'ies'} "
        f"({live} live instance{'' if live == 1 else 's'} kept)"
    )


#: How `read_listing._function_list_row`'s `duplicate_start` marker reads in
#: text. `collapsed` means this record won the extent comparison at its start
#: address; `unresolved` means no comparison was possible there, so the row's
#: own `size_known: true` was never ranked against the other record (#757).
_DUPLICATE_START_ROW_LABELS = {
    "collapsed": "kept on extent",
    "unresolved": "not ranked",
}

@_discloses
def _render_spill_gc_text(value: Any) -> str:
    """Render the `spill gc` reclamation summary (#823).

    Every count here is STATED rather than coerced: "reclaimed 0 day(s)" from
    an unreadable counter is byte-identical to a real zero, and it is the
    reading a caller acts on -- `_stated_count` prints `?` instead (#619).

    The ACTION is the other thing that must not be inferred. A dry run and a
    real sweep carry the same candidate rows, so an unreadable `dry_run` flag
    prints `?` through the flag choke point rather than falling back to the
    destructive-looking half (`has_more: "false"` is the same shape, one
    command over).
    """
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    candidates = _stated_count(value, "candidate_count")
    candidate_bytes = _stated_count(value, "candidate_bytes")
    removed = _stated_count(value, "removed_count")
    reclaimed = _stated_count(value, "reclaimed_bytes")
    kept = _stated_count(value, "kept_count")
    dry_run = _flag_field(value, "dry_run")
    if dry_run is True:
        head = (f"spill gc: dry run, {candidates} day(s) would be reclaimed "
                f"({candidate_bytes} bytes), {kept} kept")
    elif dry_run is False:
        # Candidates vs removed, because the two differ exactly when a removal
        # failed -- which is reported per row below, not folded into a count.
        head = (f"spill gc: reclaimed {removed} of {candidates} candidate day(s) "
                f"({reclaimed} bytes), {kept} kept")
    else:
        head = (f"spill gc: ? dry run unknown -- {candidates} candidate day(s) "
                f"({candidate_bytes} bytes), {kept} kept")
    lines = [head]
    for row in _row_list(value, "candidates"):
        # `_stated_count` for the row counters too: they are PRINTED, so an
        # unreadable one must not appear as a real 0 beside the day it belongs
        # to (`0 bytes` on a day that holds a decompile is the fabricated-zero
        # harm with a footnote, exactly as the headline would be).
        files = _stated_count(row, "files")
        lines.append(f"  {_escape_control_chars(row.get('day', '?'))}  "
                     f"{_stated_count(row, 'bytes')} bytes  "
                     f"{files} file{'' if files == '1' else 's'}")
    for row in _row_list(value, "skipped"):
        reason = _text_value(row, "reason") or "?"
        lines.append("  left alone: "
                     f"{_escape_control_chars(row.get('path', '<unknown>'))} ({reason})")
    for row in _row_list(value, "errors"):
        detail = _text_value(row, "error") or "?"
        lines.append("  failed: "
                     f"{_escape_control_chars(row.get('path', '<unknown>'))} ({detail})")
    return "\n".join(lines)


def _render_name_address_rows(value: Any, *, mangled: bool = False) -> str:
    """Render a BARE list of name/address rows (imports, exports, function pages).
    A row's demangled ``display_name`` is shown unless ``mangled`` (#196/#978),
    so a C++ listing is greppable/clusterable without c++filt."""
    if not isinstance(value, list):
        return _render_fallback_text(value)
    if not value:
        return _EMPTY_RESULT

    lines = []
    for item in value:
        if not isinstance(item, dict):
            lines.append(_render_fallback_text(item))
            continue
        address = item.get("address", "<unknown>")
        name = (_shown_name(item, mangled=mangled) or item.get("function")
                or "<unknown>")
        line = f"{address}  {_escape_control_chars(name)}"
        kind = item.get("kind")
        if kind and kind != "function":
            line += f" ({kind})"
        library = item.get("library")
        if library:
            line += f" [{_escape_control_chars(library)}]"
        raw_name = item.get("raw_name")
        if raw_name and raw_name != name:
            # Both extra columns carry target-supplied text (an import's library
            # and the pre-demangle symbol), so escape them like the name cell
            # above -- one raw cell splits the row just as well (#771). The
            # `raw_name != name` test still compares the RAW values.
            line += f" (raw: {_escape_control_chars(raw_name)})"
        size = item.get("size")
        if size is not None:
            # #411: surface basic_block_count (a real complexity metric) here too,
            # since text is the DEFAULT read output -- otherwise agents only ever
            # see the misleading byte span. Omit the blocks clause when the count
            # is absent/None (e.g. an older bridge, or a guarded bad function).
            blocks = item.get("basic_block_count")
            if blocks is not None:
                line += f"  ({size} bytes, {blocks} blocks)"
            else:
                line += f"  ({size} bytes)"
        # #757: the row's own half of the duplicate-start disclosure. The two
        # envelope counts say how many ADDRESSES a whole answer touched, which
        # does not tell the reader whether THIS row won a comparison -- under
        # `--sort size` the two records of one start are not even adjacent.
        # Rendered here so the label reaches the text face, which is the whole
        # subject of this change. Through the text choke point, because a
        # marker in a shape no string reads out of would otherwise render
        # byte-identically to a row that was never part of a collision; an
        # unrecognized STRING prints verbatim rather than vanishing.
        duplicate_start = _text_value(item, "duplicate_start")
        if duplicate_start:
            label = _DUPLICATE_START_ROW_LABELS.get(
                duplicate_start, _escape_control_chars(duplicate_start))
            line += f"  [duplicate start: {label}]"
        # #1037 item 5 `imports --with-callers`: the calling functions, capped
        # by the bridge, with the stated total naming what the cap left out.
        if _field_declared(item, "callers"):
            line += _import_callers_suffix(item, mangled=mangled)
        lines.append(line)
    return "\n".join(lines)


def _capped_function_names(functions: list[Any], total: int, *, mangled: bool) -> str:
    """A capped list of function identities as text, with `(+N more)` when the
    stated *total* exceeds it. #978: the demangled display name, as every other
    function-name surface, unless *mangled*. Overloads share a display name, so
    a name that repeats in the list gets its address -- copying it back must
    name ONE function. Every read goes through the text choke point, so a
    non-text name is disclosed rather than silently dropped."""
    functions = [fn for fn in functions if isinstance(fn, dict)]
    shown = [((None if mangled else _text_value(fn, "display_name"))
              or _text_value(fn, "name")) for fn in functions]
    repeated = {name for name in shown if name and shown.count(name) > 1}
    names = []
    for fn, name in zip(functions, shown):
        if not name:
            names.append(_escape_control_chars(_text_value(fn, "address") or "?"))
            continue
        label = f"{name} @ {fn.get('address', '?')}" if name in repeated else name
        names.append(_escape_control_chars(label))
    text = ", ".join(names) if names else "0 functions"
    if total > len(names):
        text += f" (+{total - len(names)} more)"
    return text


def _import_callers_suffix(item: dict[str, Any], *, mangled: bool = False) -> str:
    """The `[callers: ...]` tail of one `imports --with-callers` row (#1037)."""
    unreadable = _text_value(item, "callers_note")
    if unreadable:
        return f"  [callers unknown: {_escape_control_chars(unreadable)}]"
    text = _capped_function_names(_field_list(item, "callers"),
                                  _nonnegative_count(item, "caller_count"), mangled=mangled)
    return f"  [callers: {text}]"


@_discloses
def _render_name_address_list_text(value: Any, *, mangled: bool = False) -> str:
    """Render imports/exports: the paged {items, total, ...} envelope (with a
    footer), or a bare list for back-compat / internal callers (#122)."""
    body = _render_paged_list_text(
        value, "items", lambda items: _render_name_address_rows(items, mangled=mangled))
    # Surface PIC self-references dropped from the survey so the exclusion isn't
    # silent (#202) -- through the ONE READER the three imports surfaces share,
    # so the decision cannot be made three ways. `isinstance(excluded, int)`
    # made this surface answer differently from the other two about the same
    # payload: a text-spelled count dropped the note entirely and a bool
    # rendered as a quantity (#619/#795 round-3 review); reading through the
    # choke point separately on each surface then disagreed about a negative
    # one (round-4 review).
    excluded = _nonnegative_count(value, "self_defined_excluded")
    if excluded:
        note = (
            f"// {excluded} self-defined export(s) excluded "
            "(this module's own symbols modeled as import veneers / GOT slots)"
        )
        body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
    elif _field_skewed("self_defined_excluded"):
        # STATED, not left to the trailing boundary note: omitting the line is
        # byte-identical to a page where nothing was excluded, which is the
        # fabricated zero the choke point exists to stop (#619/#683).
        note = ("// the payload's self-defined-excluded count is not a number "
                "that can be read (use --format json)")
        body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
    # #969: `library: null` rows are imports no ELF symbol version binds to a
    # library; name the DT_NEEDED list they can come from, so the null points at
    # the answer rather than reading as "no dependency".
    unattributed = _nonnegative_count(value, "library_unattributed")
    if unattributed:
        needed = ", ".join(_escape_control_chars(str(lib))
                           for lib in _field_list(value, "needed_libraries"))
        # #1037 item 6: disclosure only, with the bridge's reason -- which
        # says "unversioned" only when the symbol version table was read.
        why = _text_value(value, "unattributed_note") or "no symbol version names one"
        note = f"// {unattributed} import(s) carry no library ({_escape_control_chars(why)})"
        if needed:
            note += f"; this binary needs (DT_NEEDED): {needed} (also in `bn target info`)"
        body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
    # #1037 item 5: rows whose 0 callers is BN's recorded refs only. Counted
    # off the rows shown, so a collected listing counts every collected row.
    unrecorded = sum(1 for item in _field_list(value, "items")
                     if isinstance(item, dict) and _is_zero(item.get("code_ref_count")))
    if unrecorded:
        note = (f"// {unrecorded} import(s) show no recorded code refs; `bn xrefs <import>` "
                "also scans function LLIL for calls BN did not record")
        body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
    for dynamic_note in _dynamic_section_notes(value):
        note = f"// dynamic section: {dynamic_note}"
        body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
    return body


def _is_zero(value: Any) -> bool:
    """A measured zero: the int 0, not False, not null (unmeasured)."""
    return value == 0 and not isinstance(value, bool) and isinstance(value, int)


def _render_mangled_name_address_list_text(value: Any) -> str:
    """``exports --mangled``: :func:`_render_name_address_list_text` printing the
    raw symbol names instead of the demangled display names (#978)."""
    return _render_name_address_list_text(value, mangled=True)


@_discloses
def _render_go_rename_text(value: Any) -> str:
    """Render `go rename` (#217): a compact summary (verified / failed / skipped
    counts) with the preview/rollback banner and a capped FAILED list -- never a
    per-success wall, since a bulk auto-name renames hundreds/thousands at once.
    `results` carries only failures; the applied names are in the database."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    # Through the COUNT choke point, for the three counters this renderer
    # actually reads. The CLI installs it as the `--verbose` DETAIL view for
    # `go rename` (the compact status is the default since #645), and it read
    # `skipped_user_named`, `go_renamed_candidates` and `go_verified_count`
    # through a helper that silently defaults an unreadable count to 0 and
    # records nothing. A candidate counter arriving in the wrong shape
    # therefore rendered the confident "nothing to do -- no auto-named Go
    # functions to rename" for a batch that had just committed 1783 renames,
    # undisclosed: the #683 harm again, in the sibling of the transform that
    # was fixed for it. A second count contract beside the choke point is how
    # this keeps coming back, so there is now one (#619). The other three
    # counters -- `go_committed_count`, `go_failed_count` and
    # `skipped_changed_during_apply` -- this view never reads at all, which is
    # its own disclosure gap and is routed by name (see the ROUTED block in
    # `tests/test_cli_formatters.py`, item 1).
    # `_stated_count` for the three counters this view INTERPOLATES: an
    # unreadable one renders `?`, because "go rename: 0 renamed, 0 failed, 0
    # skipped" is byte-identical to a genuine all-noop run and the headline is
    # the line a caller acts on -- the trailing disclosure note arrives after
    # the decision. `targeted` stays an int: it GATES control flow below and
    # already has the stronger whole-line refusal.
    skipped = _stated_count(value, "skipped_user_named")
    targeted = _count_field(value, "go_renamed_candidates")
    if not targeted:
        if _field_skewed("go_renamed_candidates"):
            # "nothing to do" is an ACTIONABLE claim, not a missing detail: a
            # caller reads it and stops. A fabricated 0 must never be allowed
            # to make it, so say what is actually known instead -- the note the
            # boundary appends says which field could not be read.
            return ("go rename: cannot say what this run did -- the candidate "
                    "count was unreadable, so neither the renames nor the "
                    "skips can be reported; re-read with --format json")
        # #818 review: the two reasons below are the ones this op used to drop
        # SILENTLY, so this line is where a reader learned "1848 defined, 0
        # already user-named, nothing to do" with no way to reconcile it --
        # the envelope's two-totals defect, in text. Each is stated through the
        # count choke point and its fragment exists only when the bridge
        # reported the bucket, the same absent-key convention the analyst split
        # uses above.
        reasons = [
            f"{_stated_count(value, 'defined_count')} defined at pcln addresses",
            f"{skipped} already user-named",
        ]
        if _field_present(value, "skipped_interior_pc"):
            reasons.append(
                f"{_stated_count(value, 'skipped_interior_pc')} resolving only "
                "inside another function (no BN function starts there)"
            )
        if _field_present(value, "skipped_already_named"):
            reasons.append(
                f"{_stated_count(value, 'skipped_already_named')} already carrying "
                "the recovered name"
            )
        return ("go rename: nothing to do — no auto-named (sub_*) Go functions to rename "
                f"({', '.join(reasons)})")
    failed = _row_list(value, "results")
    # The default is a MEASUREMENT (targeted minus the failures), so it is used
    # only when the envelope claimed no verified count at all -- asking
    # `_count_field` for an absent key would fabricate a 0 over it.
    verified = (_stated_count(value, "go_verified_count")
                if _field_present(value, "go_verified_count")
                else str(targeted - len(failed)))
    preview = bool(value.get("preview"))
    committed = bool(value.get("committed", True))
    rolled_back = value.get("rolled_back")
    # The question the compact summary also answers -- a preview whose run
    # reported a failure is NOT a preview of what would land (#693 item 2). The
    # op is all-or-nothing, so the failure reverted the whole batch and a live
    # run of the same state commits zero; stating the rows that verified as
    # "would rename" misleads a caller that plans on it, and this view is the
    # one that CLAIMS those counts. It is asked here from `success` and the
    # failure ROWS only, and that is NOT the compact summary's question: the
    # summary refuses when `go_failed_count` disagrees with the rows and when
    # any counter it read came back in a shape no count reads out of, neither
    # of which this view asks -- and it classifies each row BY STATUS where
    # this view counts the raw list, which splits them the OTHER way (a
    # non-failure row beside a zero counter is `ok` to the summary and a
    # failure to this view). So on a skewed payload the two faces differ in
    # both directions. A pre-existing gap, named here rather than papered over
    # by a comment claiming they cannot (#693 r2/r3/r4).
    ok = value.get("success") is not False and not failed
    lines: list[str] = []
    # A revert that did not complete is the ONE state where no line here may
    # state a number for what is live: an unknown subset of the renames the
    # apply made is still in the view, which is exactly why the compact face of
    # this payload reports `changed=None` (#693 item 1). Both lines this branch
    # replaces stated a confident `0` -- "0 would rename" on the preview, "0
    # renamed" live -- so the two views of ONE payload disagreed, and on this op
    # a 0 is the "nothing changed, do not save" verdict a control loop acts on.
    #
    # The preview line also named "the failure" and pointed at "the failure(s)
    # below". A failed preview revert may have NO apply failure at all: the
    # bridge computes `rolled_back` whenever the run was a preview OR something
    # failed, so `results: []` beside `go_failed_count: 0` (every rename
    # verified, only the revert failed) is one of its two shapes -- the other
    # carries rows, and this branch prints them below either way. Naming "the
    # failure" was wrong on the first shape; directing a re-run was wrong on
    # both, at a view the banner above says may be left modified (#693 r2/r3).
    if rolled_back is False and not committed:
        lines.append(
            "rollback failed: the preview could not be reverted -- the view "
            "may be left modified by an unknown number of the renames"
            if preview else
            "rollback failed: the view may be left modified")
        lines.append(
            f"go rename{' (preview)' if preview else ''}: an unknown number of "
            f"the renames this run applied are still live -- the revert failed, "
            f"so this is neither a plan nor a zero ({verified} verified, "
            f"{len(failed)} failed, {skipped} skipped); re-read the view and "
            f"save or discard it deliberately")
    elif preview:
        lines.append("preview: renames applied + reverted (nothing committed)")
        if ok:
            lines.append(f"go rename (preview): {verified} would rename, {len(failed)} failed, "
                         f"{skipped} skipped (already user-named)")
        else:
            lines.append(f"go rename (preview): 0 would rename ({verified} verified before "
                         f"the failure, {len(failed)} failed, {skipped} skipped); "
                         f"fix the failure(s) below and re-run")
    elif not committed and not ok:
        # All-or-nothing: a failure reverted the WHOLE batch, so NOTHING landed --
        # don't claim "N renamed" for rows that passed readback before the revert.
        lines.append("rolled back: the batch was reverted because a rename failed — "
                     "NOTHING was committed")
        lines.append(f"go rename: 0 renamed ({verified} would have, {len(failed)} failed, "
                     f"{skipped} skipped); fix the failure(s) below and re-run")
    else:
        lines.append(f"go rename: {verified} renamed, {len(failed)} failed, "
                     f"{skipped} skipped (already user-named)")
    for r in failed[:50]:
        lines.append(f"  failed: {r.get('new_name', '?')} @ {r.get('address', '?')} "
                     f"({r.get('status', '?')})")
    if len(failed) > 50:
        lines.append(f"  ... and {len(failed) - 50} more failed")
    return "\n".join(lines)


@_discloses
def _render_go_functions_text(value: Any) -> str:
    """Render the Go pcln function lens (#217): a header with the detected Go
    version + how many recovered addresses already map to a BN function, the
    optional PIE-rebase note, then the name/address rows + paging footer."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    head = "go functions"
    if value.get("go_version"):
        head += f" ({value['go_version']})"
    parts = []
    if isinstance(value.get("total"), int):
        parts.append(f"{value['total']} recovered")
    if isinstance(value.get("defined_count"), int):
        parts.append(f"{value['defined_count']} mapped to a BN function")
    if parts:
        head += ": " + ", ".join(parts)
    lines = [head]
    if value.get("truncated"):
        # #528: a partial walk must not read as a complete count.
        lines.append(
            f"warning: partial pcln walk -- {value.get('recovered')} of "
            f"{value.get('expected')} declared functions recovered "
            f"({value.get('skipped')} skipped/truncated); the table is malformed or truncated."
        )
    if value.get("note"):
        lines.append(f"note: {value['note']}")
    lines.append(_render_paged_list_text(value, "items", _render_name_address_rows))
    return "\n".join(lines)


@_discloses
def _render_go_functions_summary_text(value: Any) -> str:
    """#414: compact go-metadata summary -- enough to decide whether to run
    `go rename` without listing every function."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    head = "go functions summary"
    if value.get("go_version"):
        head += f" ({value['go_version']})"
    lines = [head]
    for label, key in (("recovered", "recovered"), ("defined", "defined"),
                       ("undefined", "undefined"), ("renamable", "renamable")):
        if isinstance(value.get(key), int):
            lines.append(f"  {label}: {value[key]}")
    # #818 review: `defined` is satisfied by CONTAINMENT, so the split between
    # "resolved at its START" and "resolved only as an interior PC" is the number
    # that decides whether the addresses can be trusted -- and it was JSON-only
    # here, through a renderer that did not print it at all. Read in the same
    # isinstance style as the four counters above (this view's own convention).
    if isinstance(value.get("start_match_count"), int):
        lines.append(f"  start_matches: {value['start_match_count']}")
    if value.get("truncated"):
        # #528: disclose that the declared table was only partially recovered.
        lines.append(
            f"  expected: {value.get('expected')} (partial walk -- "
            f"{value.get('skipped')} skipped/truncated)"
        )
    ts, tsb = value.get("text_start"), value.get("text_start_bv")
    if ts is not None:
        rebase = "" if (tsb is None or tsb == ts) else f"  (BN text {tsb} -- rebase needed)"
        lines.append(f"  text_start: {ts}{rebase}")
    # #818 review: this view is the go/no-go headline before `go rename`, and the
    # rebase/containment warning is exactly what it must not lose -- pre-#818 it
    # was the view that said `defined 0 / undefined 1848` (loud and wrong), and
    # the note is what keeps the corrected counters from being quiet and wrong.
    if value.get("note"):
        lines.append(f"  note: {value['note']}")
    return "\n".join(lines)


# The conditions under which a page's three counts cannot describe any window,
# stated as a SET rather than as a chain of comparisons inside the footer.
#
# The first cut of this refusal was one comparison, `offset + returned > total`,
# and it was incomplete on its own stated terms: a readable NEGATIVE count
# walked past it and printed "showing -5 of 100 (105 more); rerun with --offset
# -5" -- a remaining count larger than the whole set and a resume offset no
# pager can use, with every count readable so no shape refusal fired either. A
# chain also cannot be enumerated: a test can only re-list the comparisons it
# believes are there, which is the second-declaration drift this module keeps
# growing. A named set can be walked, so
# `test_the_paging_footer_refuses_every_impossible_page_it_names` asserts each
# member actually refuses and is NAMED in the refusal -- a member that is
# deleted because a sibling happens to catch the same payload still fails (#619).
_IMPOSSIBLE_PAGE: tuple[tuple[str, Callable[[int, int, int], bool]], ...] = (
    ("total is negative", lambda total, returned, offset: total < 0),
    ("returned is negative", lambda total, returned, offset: returned < 0),
    ("offset is negative", lambda total, returned, offset: offset < 0),
    ("offset + returned exceeds total",
     lambda total, returned, offset: offset + returned > total),
)


def _paging_footer(value: dict[str, Any], items: list[Any],
                   page_unreadable: bool) -> str | None:
    """Build the "// showing N of TOTAL" footer for a paged-list envelope.

    Shared by every paged list renderer (function list/search, strings, imports,
    sections) so the honest-total convention reads identically across them (#59,
    #122). Returns None when the page IS the whole set (no paging happened), the
    envelope lacks a total to report against, or any field this footer reads
    arrived in a shape it could not be read out of -- the three counts, the
    `has_more` flag that decides whether a resume instruction exists at all, or
    the PAGE ITSELF. A footer states no count and no resume offset it could not
    derive (#619).

    Counts that are all readable but cannot describe any window (`_IMPOSSIBLE_PAGE`)
    get a stated refusal naming each condition instead of a footer, so a
    self-contradicting envelope does not render like an unpaged one.

    *page_unreadable* is the third state of the page, which only the caller can
    answer because the page key is a runtime argument."""
    # A page the caller could not read makes the third count a fabrication:
    # `returned` defaults to the length of *items*, and that is a MEASUREMENT
    # only while the page was readable -- the choke point hands back an empty
    # list for a page it could not use, so an unreadable page rendered
    # "showing 0 of 100 (50 more); rerun with --offset 50" from an offset of
    # 50, the non-advancing resume loop again, reached without any of the three
    # named counts being wrong. The skew is already recorded by the caller's
    # read, so the boundary still names the field (#619). Refused BELOW rather
    # than here, so that ONCE A TOTAL IS PRESENT the same keys are consulted
    # whichever refusal fires -- the no-total return above reads only `total`,
    # which is the one path that has nothing to footer against at all.

    # ONE count contract for all three of these. Spelling the total's test as
    # `isinstance(total, int)` made it a THIRD one: it rejected the numeric
    # string `_count_field` accepts two lines below, and which the go-rename
    # counter test asserts must NOT disclose, so a bridge reporting counts as
    # strings got "! malformed total" and no footer at all. Ask the choke point
    # instead -- and ask it the three-state question, because "absent" is not
    # "unusable": an envelope with no total has nothing to footer against and
    # nothing to disclose, while a present-but-unreadable one drops the footer
    # AND says so. Dropping it silently made a skewed envelope render
    # byte-identically to an unpaged one (#619).
    if not _field_present(value, "total"):
        return None
    # All three inside ONE capture, and every one of them refusing. The
    # comment above claimed one count contract for the three counts this footer
    # names, and only `total` actually had it: `returned` and `offset` reach
    # ARITHMETIC, so a skew there was absorbed into the 0 the choke point
    # returns and the footer went on to state a resume instruction DERIVED from
    # that fabrication -- `--offset 1` for a page that began at 50 (a pager
    # re-reads the window it already holds), or `--offset 0` with `has_more`
    # true, which does not ADVANCE at all and loops an unattended pager forever
    # on page one. A count nobody could derive is not stated, exactly as the
    # op row, the type row and the blast-radius line refuse theirs; the
    # enclosing boundary names the field. `returned` keeps its item-count
    # default, which is a measurement of a page the caller established was
    # readable, so it is asked for only when the envelope actually claimed one.
    #
    # Nested rather than asking `_field_skewed` three times: the ambient set
    # holds every skew this render recorded, including a `total`/`offset` key
    # on some unrelated ROW, and a footer suppressed by another field's skew
    # would be the mirror fabrication (#619).
    token = _SKEWED_FIELDS.set([])
    try:
        total = _count_field(value, "total")
        returned = (_count_field(value, "returned") if _field_present(value, "returned")
                    else len(items))
        offset = _count_field(value, "offset")
        # The flag goes through a choke point too, and inside the same capture:
        # it decides whether the footer states a resume instruction at all, so
        # a raw truthiness test on it was the one shape that reads BACKWARDS --
        # `has_more: "false"` is True to Python and printed "rerun with
        # --offset 51" on the last page.
        more = _flag_field(value, "has_more")
        unreadable = sorted(_SKEWED_FIELDS.get() or ())
    finally:
        _SKEWED_FIELDS.reset(token)
    for key in unreadable:
        _record_skew(key)
    if unreadable or page_unreadable:
        return None
    # The three counts must also agree with EACH OTHER, and with themselves.
    # Readable and impossible put a negative remaining count and a negative
    # `--offset -4` into an actionable instruction, and that arithmetic is not
    # a measurement of anything. Every refused condition is NAMED in the line,
    # and the payload's own numbers are stated instead of a derivation from
    # them, for the same reason `go rename` refuses a counter its own rows
    # contradict -- and stated rather than dropped, because a silent drop
    # renders a self-contradicting envelope byte-identically to an unpaged one.
    # The conditions live in `_IMPOSSIBLE_PAGE` so they can be enumerated by a
    # test rather than re-listed by one (#619).
    impossible = [name for name, holds in _IMPOSSIBLE_PAGE
                  if holds(total, returned, offset)]
    if impossible:
        return (f"// page position not stated: {'; '.join(impossible)} "
                f"(total {total}, returned {returned}, offset {offset})")
    if more:
        remaining = total - (offset + returned)
        next_offset = offset + returned
        return (
            f"// showing {returned} of {total} ({remaining} more); "
            f"rerun with --offset {next_offset} or a larger --limit"
        )
    if offset or returned != total:
        return f"// showing {returned} of {total}"
    return None


@_discloses
def _render_paged_list_text(
    value: Any, page_key: str, item_renderer: Callable[[Any], str]
) -> str:
    """Render a paged-list envelope ({<page_key>, total, ...}) with a footer.

    Delegates the body to *item_renderer* (which renders a bare list) and
    appends the shared paging footer. Falls back to rendering *value* as a bare
    list when it isn't an envelope, so internal callers or older bridges that
    still hand over a plain list keep working (#122)."""
    if not _field_declared(value, page_key):
        return item_renderer(value)  # back-compat / fallback for a bare list
    # The page key is a runtime argument, so this one site stands in for six
    # listing renderers -- and a raw `or []` here was invisible to the coercion
    # guard precisely because the key is not a literal (#619).
    items = _field_list(value, page_key)
    # The third state of the PAGE, asked HERE because the page key is a runtime
    # argument and this is the only site that knows it -- and asked BEFORE the
    # item renderer runs, so a row's own same-named field cannot answer for the
    # page. A footer measured off a page nobody could read is the fabrication
    # `_paging_footer` refuses for its three named counts (#619).
    page_unreadable = _field_skewed(page_key)
    body = item_renderer(items)
    footer = _paging_footer(value, items, page_unreadable)
    if footer is None:
        return body
    return footer if body == _EMPTY_RESULT else f"{body}\n\n{footer}"


_QUICK_PARTIAL_WARNING = (
    "WARNING: target is quick-loaded; {what} is partial. "
    "Run `bn refresh` for full analysis."
)


def _quick_partial_prefix(value: Any, what: str = "function list/count") -> str:
    """A leading warning line when a read envelope is quick-loaded/partial
    (#437), so a text reader doesn't trust a partial answer as a complete one.
    Empty for a fully-analyzed view.

    ``what`` names the partial artifact in the reader's own terms (#820): every
    op that answers on a quick view now carries the same `partial` flag, so the
    one message would otherwise tell a `decompile`/`class list`/`types`/
    `evidence function` reader that a "function list/count" was partial."""
    if isinstance(value, dict) and value.get("partial"):
        return _QUICK_PARTIAL_WARNING.format(what=what) + "\n"
    return ""


def _duplicate_starts_note(value: Any, *, total_key: str = "total") -> str:
    """The #757 duplicate-start counts for the TEXT face, or "" (#883 item 4).

    `duplicate_starts_collapsed` / `duplicate_starts_unresolved` reached JSON on
    every surface and no text renderer, so a text-mode reader was shown
    `Total functions: 15` with nothing saying a start address had carried more
    than one record. Both keys are published ONLY when the collapse actually
    happened (`read_listing._disclose_collapsed_starts` omits a zero), so this
    line appears exactly when it is true and a clean view renders byte-for-byte
    as it did before -- no alarm to explain away.

    The wording states WHOLE ADDRESSES, which is what the keys count:
    `collapsed` is the number of start addresses whose records were merged (the
    larger extent kept) -- NOT a number of dropped records, which the payload
    never states -- and `unresolved` the addresses whose records the extents
    could not rank, so NO record could be chosen there. The unresolved half
    names the finding and not one of its causes: BN holding a record whose
    extent cannot be read is one way to get there, two records claiming the
    SAME extent is the other, and a clause naming only the first is false on
    the second (#757 review round 9).

    The unresolved half used to read "left with duplicate records (an extent was
    unreadable, so none was dropped)". Both clauses describe the ANSWER, and the
    count describes the ADDRESS: a `--min-size` / `--named` answer carries the
    key with one row at that address because the filter dropped its twin, so the
    line sent a reader looking for a second row that is not in the listing and
    denied a drop that had happened (#757 review). It states the finding instead
    -- the row was not picked on extent -- which is the exact thing the
    collapsed half's "the larger extent was kept" promises and this half cannot.

    SCOPE, stated once and in the note itself: both counts are taken against
    the population the envelope's own total reports -- after every row filter
    and BEFORE `--offset`/`--limit` (`read_listing._disclose_collapsed_starts`)
    -- so a window can carry a count for an address none of its rows holds.
    Written as bare clauses ("the larger extent was kept", "no record was
    chosen there") both halves read as statements about the rows in front of
    the reader, which is false on exactly that window and is the defect the
    unresolved half already lost once. Naming the DENOMINATOR repairs both at
    once: "all 7 function(s) this answer reports" is visibly not the 3 rows on
    screen, and the per-row `duplicate_start` label is what speaks for the
    rows that are.

    *total_key* is the key holding the number the CALLING renderer is already
    printing (`total` on the listing, `count` on `--count`, `function_count` on
    `target info`), named by the caller rather than guessed from a fallback
    chain so the denominator in this line is always the number directly above
    it. Read directly rather than through `_count_field`: an unreadable one is
    already disclosed by the renderer that prints it, so this clause drops
    instead of recording a second skew for the same field.

    Both counts are read through `_count_field`, so an unreadable one states no
    number (the enclosing boundary's `! malformed ...` note is what discloses
    that the key was there) -- pinned by
    `test_function_list_text_discloses_the_duplicate_start_collapse_883`.
    """
    if not isinstance(value, dict):
        return ""
    parts = []
    collapsed = _count_field(value, "duplicate_starts_collapsed")
    if collapsed:
        parts.append(
            f"{collapsed} start address(es) carried duplicate function records "
            "-- the larger extent was kept"
        )
    unresolved = _count_field(value, "duplicate_starts_unresolved")
    if unresolved:
        parts.append(
            f"{unresolved} start address(es) hold records their extents could "
            "not rank, so no record was chosen there"
        )
    if not parts:
        return ""
    return (f"// duplicate starts ({_duplicate_starts_scope(value, total_key)}): "
            + "; ".join(parts))


def _duplicate_starts_scope(value: dict[str, Any], total_key: str) -> str:
    """Which population the #757 counts were taken against, for the note.

    *total_key* is the number the calling renderer prints beside this line, so
    the denominator here and the number above it are the same field by
    construction. A non-integer (or absent) one yields the un-numbered form
    rather than a fabricated `0`."""
    raw = value.get(total_key)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return f"counted across all {raw} function(s) this answer reports, not only the rows shown"
    return "counted across this whole answer, not only the rows shown"


@_discloses
def _render_function_count_text(value: Any, *, label: str = "Total functions",
                                what: str = "function list/count") -> str:
    """Render a `function list/search --count` result, prefixing the quick-load
    partiality warning when the count is partial (#437).

    ``what`` names the artifact in the warning text (#820); callers that reuse
    this renderer for non-function counts (e.g. ``types --count``) should pass
    a matching ``what`` so the warning is self-describing.

    #653.1: `function search <q> --count` used the SAME "Total functions:" label as
    the whole-binary `function list --count`, so "Total functions: 17" beside
    "Total functions: 175" read as a contradiction rather than as matches vs total.

    #795 round-4 review: the count is read through the CHOKE POINT, like every
    other `--count` line. Interpolated raw, `count: true` rendered "Total
    functions: True" -- a flag stated as a quantity -- a container rendered a
    Python repr, and a text-spelled count that IS a number was dropped to a
    fabricated 0, which on this line reads byte-identically to a binary with no
    functions (#683). Three CLI surfaces install this renderer, so it was the
    widest raw count read left in the module.
    """
    count = _stated_count(value, "count")
    line = f"{_quick_partial_prefix(value, what)}{label}: {count}"
    # #883 item 4: the count IS the post-collapse count (#757), so the collapse
    # has to be visible beside it in text too -- "Total functions: 15" with no
    # trace of the 16th record is the JSON-only disclosure the text face was
    # missing. Absent keys add nothing.
    note = _duplicate_starts_note(value, total_key="count")
    for extra in (note, _mangled_only_note(value)):
        if extra:
            line = f"{line}\n{extra}"
    return line


def _mangled_only_note(value: Any) -> str:
    """`function search` matches the demangled display name by default (#978);
    say how many functions only a raw (mangled) spelling would have matched, so
    a mangled query that now finds nothing points at `--mangled` instead of
    reading as absence."""
    count = _nonnegative_count(value, "mangled_only_matches")
    if not count:
        return ""
    noun = "function matches" if count == 1 else "functions match"
    return (f"// {count} more {noun} only by mangled name; "
            "pass --mangled to search raw symbol names")


@_discloses
def _render_function_list_text(value: Any, *, mangled: bool = False) -> str:
    """Render a paged function listing, with a footer stating the true total and
    remainder (#59). Prefers the canonical `items` key (every other list command
    uses it), falling back to the deprecated byte-identical `functions` alias for
    an older bridge that emits only the latter (#223). Rows show the demangled
    display_name unless ``mangled`` (#978). A quick-loaded (partial) listing is
    prefixed with a warning so the page isn't mistaken for the whole binary (#437)."""
    page_key = "items" if _field_declared(value, "items") else "functions"
    body = _quick_partial_prefix(value) + _render_paged_list_text(
        value, page_key, lambda items: _render_name_address_rows(items, mangled=mangled))
    # The #757 collapse counts ride the ENVELOPE, not a row, so the note survives
    # `--offset`/`--limit` slicing and sits after the paging footer -- the same
    # placement `_render_name_address_list_text` gives `self_defined_excluded`
    # (#883 item 4).
    #
    # APPENDED, never substituted. `_render_paged_list_text` replaces a `none`
    # body with its footer because the footer STATES the emptiness ("showing 0
    # of 15"); this note does not, so borrowing that rule rendered an empty
    # listing as a bare `// duplicate starts: ...` -- the alarm with no answer
    # beside it (#757 review).
    for note in (_duplicate_starts_note(value), _mangled_only_note(value),
                 _exact_first_note(value)):
        if note:
            body = f"{body}\n{note}"
    return body


def _exact_first_note(value: Any) -> str:
    """`function search` moves exact name matches ahead of the substring hits
    under its default order (#1037 item 9); say so, since the rows no longer
    read in plain address order."""
    count = _nonnegative_count(value, "exact_matches_first")
    if not count:
        return ""
    noun = "exact name match is" if count == 1 else "exact name matches are"
    return (f"// {count} {noun} listed first, then the other matches by "
            "address; --exact shows only exact matches")


def _group_refs_by_caller(refs: list[Any], *, mangled: bool = False) -> list[dict[str, Any]]:
    groups: dict[tuple, dict[str, Any]] = {}
    order: list[tuple] = []
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        # Through the choke point, so a malformed `caller_function` discloses
        # itself rather than silently grouping the ref as if it had no
        # containing function. The second test asks a different question from
        # `_field_present` -- "did it hold a usable dict?", not "did it claim
        # anything?" -- so a PRESENT but empty dict still takes the function
        # branch as it did before, while a malformed one keeps grouping by its
        # own label. Using presence here instead would merge refs with DIFFERENT
        # malformed callers into one group and lose their separate contexts,
        # which is the collapsing this grouping exists to prevent (#619).
        caller = _field_dict(ref, "caller_function")
        key: tuple
        if caller or isinstance(ref.get("caller_function"), dict):
            key = ("fn", str(caller.get("address")), str(caller.get("name")))
            caller_address = caller.get("address")
            caller_name = _shown_name(caller, mangled=mangled)
        else:
            # No containing function: group by the ref's own resolved label
            # (symbol, else section) so refs under DIFFERENT symbols/sections do
            # not collapse into one group that gets stamped with the first
            # ref's label (which mislabeled the others). A label-less ref is
            # never coalesced -- it keys on its own address so each renders as a
            # distinct "<unknown>" line with its own context.
            fn_label = ref.get("function")
            label = (_unknown_ref_label(_field_dict(ref, "context"))
                     or ("" if fn_label is None else str(fn_label)))
            if label:
                key = ("label", label)
            else:
                key = ("site", str(ref.get("address", "<unknown>")))
            caller_address = None
            caller_name = label or None
        if key not in groups:
            groups[key] = {
                "caller_address": caller_address,
                "caller_name": caller_name,
                "sites": [],
                "context": _field_dict(ref, "context") or None,
            }
            order.append(key)
        groups[key]["sites"].append(str(ref.get("address", "<unknown>")))
    return [groups[k] for k in order]


def _unknown_ref_label(context: Any) -> str:
    """A concise fallback label (symbol name, else section name) for a ref that
    has no containing function, so it isn't rendered as a bare "<unknown>".

    Reads through the choke point: a skewed `symbol` here silently downgraded the
    ref to "<unknown>", which reads as "this ref belongs to nothing" rather than
    "the label could not be read" (#619)."""
    if not isinstance(context, dict):
        return ""
    symbol = _field_dict(context, "symbol")
    if symbol.get("name"):
        return str(symbol["name"])
    for item in _field_list(context, "sections"):
        if isinstance(item, dict) and item.get("name"):
            return str(item["name"])
    return ""


def _xref_buckets(value: dict[str, Any]) -> tuple[list[Any], list[Any], int, int]:
    """Split an xrefs response into ``(code_refs, data_refs, total_code, total_data)``.

    Tolerates both shapes: the deprecated dual arrays (still embedded by
    ``function info`` and emitted by field xrefs) and the #184 items-only ``xrefs``
    op response (reconstruct the buckets by splitting ``items`` on ``kind``).
    Totals come from the full-set summary counts (``code_ref_count`` /
    ``data_ref_count``) when present, so the header stays honest even though the op
    no longer ships the full arrays."""
    code_refs = value.get("code_refs")
    data_refs = value.get("data_refs")
    if code_refs is None and data_refs is None:
        items = _field_list(value, "items")
        code_refs = [r for r in items if isinstance(r, dict) and r.get("kind") == "code"]
        data_refs = [r for r in items if isinstance(r, dict) and r.get("kind") == "data"]
    else:
        # A skewed bucket used to be counted element by element -- one "ref" per
        # CHARACTER in the header -- and then rendered as "- none" below it (#619).
        code_refs = _field_list(value, "code_refs")
        data_refs = _field_list(value, "data_refs")
    total_code = value.get("code_ref_count")
    total_code = len(code_refs) if total_code is None else total_code
    total_data = value.get("data_ref_count")
    total_data = len(data_refs) if total_data is None else total_data
    return code_refs, data_refs, total_code, total_data


@_discloses
def _render_xrefs_any_text(value: Any) -> str:
    """Render the multi-symbol sink-sweep (`xrefs --any`): one line per symbol,
    present (with counts) or absent (#218). When a probed symbol is a string
    address, close with a pointer to `strings --with-xrefs`: these rows only
    count the referencing functions, and agents mapping strings to functions
    otherwise loop `xrefs` once per address (#1002)."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    syms = _field_list(value, "items")  # #275: was `symbols`
    lines = [f"xrefs --any: {value.get('present', 0)}/{value.get('count', len(syms))} symbol(s) present"]
    string_targets = 0
    for s in syms:
        if not isinstance(s, dict):
            continue
        if s.get("present"):
            lines.append(
                f"  {s.get('symbol')}: {s.get('code_ref_count', 0)} code refs across "
                f"{s.get('caller_function_count', 0)} fn(s)  @ {s.get('address', '?')}"
                + (" [string]" if s.get("target_kind") == "string" else ""))
            if s.get("target_kind") == "string":
                string_targets += 1
        else:
            lines.append(f"  {s.get('symbol')}: absent")
    if string_targets:
        lines.append(
            f"tip: {string_targets} probed address(es) point into strings; "
            "`bn strings --query <text> --with-xrefs` names the functions "
            "referencing every matching string in one call")
    return "\n".join(lines)


@_discloses
def _render_xrefs_text(value: Any, limit: int | None = None, *, mangled: bool = False) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)

    code_refs, data_refs, total_code, total_data = _xref_buckets(value)

    import_label = ""
    if value.get("import_resolved"):
        scanned = " (scanned)" if value.get("code_refs_scanned") else ""
        import_label = f"import: {value.get('import_name', '<unknown>')}{scanned}"

    def _render_group(refs: list[Any], total: int, label: str) -> list[str]:
        groups = _group_refs_by_caller(refs, mangled=mangled)
        if not groups:
            return [f"{label}:", "- none"]
        site_word = "site" if total == 1 else "sites"
        # The groups are distinct CALLERS, which may be functions OR function-less
        # locations (a data ref whose caller_function is null). Only call them
        # "functions" when every group really is one; otherwise use the neutral
        # "locations" so a function-less bucket isn't miscounted as a function (#49).
        # A function group carries a caller_address; a function-less one has None
        # (its caller_name holds a fallback symbol/section label, so that field
        # can't be the discriminator).
        all_functions = all(group.get("caller_address") for group in groups)
        grp_singular = "function" if all_functions else "location"
        grp_plural = "functions" if all_functions else "locations"
        grp_word = grp_singular if len(groups) == 1 else grp_plural
        header = f"{label}: {total} {site_word} across {len(groups)} {grp_word}"
        shown = groups[:limit] if limit else groups
        rendered = [header]
        for group in shown:
            caller_addr = group["caller_address"] or "<unknown>"
            caller_name = (
                group["caller_name"]
                or _unknown_ref_label(_field_dict(group, "context"))
                or "<unknown>"
            )
            sites = group["sites"]
            if len(sites) == 1:
                suffix = f"(1 site: {sites[0]})"
            else:
                suffix = f"({len(sites)} sites: {', '.join(sites)})"
            rendered.append(f"  {caller_addr}  {caller_name}  {suffix}")
        if limit and len(groups) > limit:
            rendered.append(
                f"  ... {len(groups) - limit} more {grp_plural} "
                "(increase --limit or use --format json for all)"
            )
        return rendered

    lines = [f"xrefs to {value.get('address', '<unknown>')} ({total_code} code, {total_data} data)", ""]
    if import_label:
        lines.insert(0, import_label)
        lines.insert(1, "")
    # Ambiguous same-name collision (thunk/real): surface the note so a zero-caller
    # member is never mistaken for dead code (#220).
    amb = _field_dict(value, "ambiguous_symbol")
    if amb.get("note"):
        lines.insert(0, f"note: {amb['note']}")
        lines.insert(1, "")
    # Data-symbol resolution fallback (#224b), and a rendered `data_<hex>` no
    # symbol carries (#1042 item 2).
    for note in reversed(_resolved_symbol_notes(value)):
        lines.insert(0, "")
        lines.insert(0, note)
    lines.extend(_render_group(code_refs, total_code, "code refs"))
    lines.append("")
    lines.extend(_render_group(data_refs, total_data, "data refs"))
    # #622's honesty fields reached the JSON envelope only: a caller scan that
    # stopped at its budget rendered byte-identically to a complete one, so an
    # empty list read as "no callers" (see the fn_pointer_scan_truncated note
    # below for the same rule on the evidence card). Both reads go through the
    # choke point, so a SKEWED flag or note is disclosed rather than dropped.
    if _flag_field(value, "truncated"):
        note = _text_value(value, "scan_note")
        lines.append("")
        lines.append(
            "note: the caller scan was TRUNCATED -- this list is partial, so an "
            "empty or short result is NOT proof there are no callers"
            + (f" ({note})" if note else "")
        )
    # #1037 item 11: a 0-reference answer on a binary with C++ exception tables.
    unreferenced_note = _text_value(value, "unreferenced_note")
    if unreferenced_note:
        lines.append("")
        lines.append(f"note: {_escape_control_chars(unreferenced_note)}")
    return "\n".join(lines)


def _context_suffix(context: Any) -> str:
    """The `| section=… | seg=rwx | symbol=…` tail on a ref row.

    Every sub-field goes through the choke point. They used to be `.get()` plus
    an `isinstance` filter, which is the #619 defect one container down: a ref
    whose `symbol` or `sections` arrived skewed rendered a row with NO context at
    all -- byte-identical to a ref that genuinely has none -- and the caller
    reads the absence as fact. The filters stay (a wrong shape still renders
    nothing rather than garbage); what changes is that the skew is now RECORDED,
    so the render says so."""
    if not isinstance(context, dict):
        return ""
    parts = []
    sections = _field_list(context, "sections")
    if sections:
        names = [str(item.get("name", "")) for item in sections if isinstance(item, dict) and item.get("name")]
        if names:
            parts.append("section=" + ",".join(names))
    segment = _field_dict(context, "segment")
    if segment:
        perms = (
            ("r" if segment.get("readable") else "-")
            + ("w" if segment.get("writable") else "-")
            + ("x" if segment.get("executable") else "-")
        )
        parts.append(f"seg={perms}")
    symbol = _field_dict(context, "symbol")
    if symbol.get("name"):
        sym_type = symbol.get("type")
        if sym_type:
            parts.append(f"symbol={symbol['name']}[{sym_type}]")
        else:
            parts.append(f"symbol={symbol['name']}")
    string = _field_dict(context, "string")
    if string.get("value"):
        enc = string.get("encoding")
        label = "string" if enc in (None, "ascii") else f"string({enc})"
        parts.append(
            f"{label}={_render_string_literal(string['value'], truncated=bool(string.get('truncated')))}"
        )
    # Through the text choke point, not an inline isinstance: a
    # container-shaped `disasm` dropped the clause and left the ref row
    # byte-identical to a ref carrying NO context at all, undisclosed, on six
    # renderers -- the same defect as the prototype leaf, at the sub-field the
    # docstring above claimed already went through it (#619).
    disasm = _text_value(context, "disasm")
    if disasm:
        parts.append(f"disasm={disasm}")
    return " | " + " | ".join(parts) if parts else ""


@_discloses
def _render_evidence_xrefs_text(value: Any, limit: int | None = None) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    lines = [f"xrefs to {value.get('address', '<unknown>')}"]
    suffix = _context_suffix(_field_dict(value, "target_context"))
    if suffix:
        lines.append(f"target{suffix}")

    code_refs, data_refs, total_code, total_data = _xref_buckets(value)
    for nice, kind, refs, total in (
        ("code refs", "code", code_refs, total_code),
        ("data refs", "data", data_refs, total_data),
    ):
        shown = refs[:limit] if limit else refs
        lines.append("")
        # Report the true total and a truncation marker when capped, matching
        # the honesty convention used by strings/function list/evidence message
        # -- a bare cap with no "N more" would hide that refs exist (#31).
        if limit and total > len(shown):
            lines.append(f"{nice}: {total} total, showing first {len(shown)}")
        else:
            lines.append(f"{nice}:")
        if not shown:
            lines.append("- none")
            continue
        for ref in shown:
            if not isinstance(ref, dict):
                lines.append("- " + _render_fallback_text(ref))
                continue
            address = ref.get("address", "<unknown>")
            function = ref.get("function") or "<unknown>"
            ref_kind = ref.get("kind") or kind
            # A stored function pointer the back-link scan discovered (#323): mark
            # it [function pointer] so an analyst sees it's a scan-found callback
            # table slot, distinct from a BN-modeled data ref (the section is in
            # the context suffix).
            fp = " [function pointer]" if ref.get("function_pointer") else ""
            lines.append(
                f"- {address}  {ref_kind}  {function}{_context_suffix(_field_dict(ref, 'context'))}{fp}"
            )
    if value.get("fn_pointer_scan_truncated"):
        lines.append(
            "\nnote: the function-pointer back-link scan was truncated (data "
            "sections exceeded the scan budget); some table references may be missing"
        )
    return "\n".join(lines)


def _render_target_line(target: Any, *, mangled: bool = False) -> str:
    if not isinstance(target, dict):
        return "<unknown>"
    if target.get("status") == "unmapped":
        raw = target.get("raw") or "<unknown>"
        return f"{raw} [unmapped/non-pointer]"
    if target.get("status") == "null":
        return "0x0 [null]"
    raw = target.get("raw")
    normalized = target.get("normalized")
    fn = _field_dict(target, "function")
    # #978 (#994 comment): the demangled `display_name` the bridge sends beside
    # the raw name, unless --mangled; the raw name when there is none.
    fn_name = _shown_name(fn, mangled=mangled)
    if fn_name:
        fn_address = fn.get("address", normalized or raw or "<unknown>")
        base = f"{fn_name} @ {fn_address}"
        if fn.get("exact_start") is False:
            offset = fn.get("offset")
            if offset:
                base += str(offset) if str(offset).startswith("-") else f"+{offset}"
            actual = normalized or raw
            if actual and actual != fn_address:
                base += f" (target {actual}, not start)"
            else:
                base += " (not start)"
    else:
        addr = normalized or raw or "<unknown>"
        context = _field_dict(target, "context")
        # Through the choke point: a skewed `symbol`/`string`/`sections` here
        # silently downgraded a resolved target to a bare address, which reads
        # as "this pointer names nothing" (#619).
        symbol = _field_dict(context, "symbol")
        string = _field_dict(context, "string")
        sections = _field_list(context, "sections")
        section_name = None
        if sections and isinstance(sections[0], dict):
            section_name = sections[0].get("name")
        if symbol.get("name"):
            base = f"{symbol['name']} @ {addr}"
            annot = [str(a) for a in (section_name, symbol.get("type")) if a]
            if annot:
                base += f" [{', '.join(annot)}]"
        elif string.get("value"):
            enc = string.get("encoding")
            base = json.dumps(string["value"], ensure_ascii=True)
            annot = [
                str(a)
                for a in (
                    section_name,
                    (enc if enc and enc != "ascii" else None),
                    ("truncated" if string.get("truncated") else None),
                )
                if a
            ]
            if annot:
                base += f" [{', '.join(annot)}]"
        else:
            base = str(addr)
    if raw and normalized and raw != normalized:
        base += f" (raw {raw})"
    if target.get("thumb_adjusted"):
        base += " [thumb-adjusted]"
    if target.get("plausible") is False:
        base += " [low-confidence]"
    return base


@_discloses
def _render_function_evidence_text(value: Any, *, mangled: bool = False,
                                   verbose: bool = False, compact: bool = False) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    function = _field_dict(value, "function")
    lines = [
        f"{_escape_control_chars(_shown_name(function, mangled=mangled) or '<unknown>')} @ {function.get('address', '<unknown>')}",
        f"prototype: {value.get('prototype', '<unknown>')}",
        f"calling convention: {value.get('calling_convention', '<unknown>')}",
    ]
    # #820: the view-level analysis state leads the card. Prepended HERE rather
    # than at the final join because an empty call set returns early -- and a
    # quick-loaded read with no calls is exactly the card a reader would take for
    # a complete answer.
    quick_prefix = _quick_partial_prefix(value, "function evidence")
    if quick_prefix:
        lines.insert(0, quick_prefix.rstrip("\n"))
    thunk = _field_dict(value, "thunk")
    # The target envelope goes through the choke point too: a malformed one used
    # to vanish from the card because the raw truth test never told anyone the
    # payload was unusable (#619).
    thunk_target = _field_dict(thunk, "target")
    if thunk.get("is_candidate"):
        lines.append(f"thunk: candidate ({thunk.get('reason', 'no reason recorded')})")
        if thunk_target:
            lines.append(f"  target: {_render_target_line(thunk_target, mangled=mangled)}")
    elif thunk_target:
        lines.append("thunk: no (tail branch to a local function, not a trampoline)")
        lines.append(f"  tail branch -> {_render_target_line(thunk_target, mangled=mangled)}")
    else:
        lines.append("thunk: no")

    # The deferral the bridge records when a sliced read skipped the Pseudo-C
    # decompile: it writes the sentence into `warnings` AND sets the flag, and
    # TEXT mode printed neither -- it dropped the whole `warnings` list, so a
    # sliced card read like a full-fidelity one. Placed before the early
    # `return` on an empty call set, so it is reached either way.
    warnings = _field_list(value, "warnings")
    for warning in warnings:
        lines.append(f"warning: {warning}")
    if _flag_field(value, "decompile_deferred") and not warnings:
        # The flag without its sentence: the payload said the decompile was
        # skipped and carried no text saying so, so state it here rather than
        # render a sliced card that reads like a full-fidelity one. Guarded on
        # `not warnings` by design -- the bridge already writes the deferral
        # sentence there, and printing both states one claim twice.
        lines.append("warning: Pseudo-C decompile deferred for this sliced read; "
                     "decompiler warnings were not collected -- re-read unsliced "
                     "for full fidelity")

    calls = _field_list(value, "calls")
    lines.append("")
    # #471: show the slice window when the call set was paged/windowed.
    total_calls = value.get("total_calls")
    matched = value.get("matched_calls")
    # #1037: a callee filter always states what it kept out of how many.
    callee_filter = _field_dict(value, "callee_filter")
    call_hdr = f"calls: {len(calls)}"
    if callee_filter:
        call_hdr = _callee_filter_call_header(callee_filter, len(calls), total_calls, matched)
        paged = True
    else:
        paged = isinstance(total_calls, int) and (
            value.get("offset") or value.get("limit") is not None or matched != total_calls
        )
        if paged:
            call_hdr += f" of {matched if matched is not None else total_calls}"
            if matched is not None and matched != total_calls:
                call_hdr += f" in window (of {total_calls} total)"
    if paged and value.get("has_more"):
        # Through the count choke point, like every other arithmetic read of
        # a paging counter (see the paged-listing footer): `int(x or 0)`
        # RAISED on a string and on a container, and it cost the WHOLE
        # evidence card where the same payload with `offset` absent rendered
        # cleanly (#619). The choke point answers 0 and discloses instead.
        nxt = _count_field(value, "offset") + len(calls)
        if _field_skewed("offset"):
            # An ACTIONABLE number, not a descriptive one: a fabricated
            # resume offset sends an agent paging from a window the payload
            # never stated, which is the invented-offset harm the paging
            # footer was fixed for (#722). Refuse the hint instead.
            call_hdr += " -- more: page position unreadable, re-read with --format json"
        else:
            call_hdr += f" -- more: rerun with --offset {nxt}"
    lines.append(call_hdr)
    # #1037: a row's witness line is printed by default only when one of its
    # verdicts is a contradiction -- the only status that is evidence against
    # the row -- so a card of agreeing/unavailable witnesses is not one line per
    # call of noise. Decided once per row here, because the tally line above the
    # rows discloses how many were hidden.
    row_witnesses: list[tuple[dict[str, Any], bool]] = []
    for call in calls:
        witnesses = _field_dict(call, "arity_witnesses") if isinstance(call, dict) else {}
        row_witnesses.append((witnesses, _witnesses_contradict(witnesses)))
    hidden = 0 if verbose else sum(
        1 for witnesses, contradicts in row_witnesses if witnesses and not contradicts)
    hidden_clause = (f"per-row witness lines shown only for contradictions "
                     f"({hidden} hidden; --verbose shows all)") if hidden else ""
    witness_counts = _render_arity_witness_counts(_field_dict(value, "arity_witness_counts"),
                                                  total_calls)
    if witness_counts:
        lines.append(witness_counts + (f"; {hidden_clause}" if hidden_clause else ""))
    elif hidden_clause:
        lines.append(hidden_clause)
    if not calls:
        return "\n".join(lines)

    for call, (witnesses, contradicts) in zip(calls, row_witnesses):
        if not isinstance(call, dict):
            lines.append("- " + _render_fallback_text(call))
            continue
        if compact:
            lines.append(_render_compact_call_row(call, mangled=mangled,
                                                  contradicts=contradicts))
            # #1046 review: the witness rule (and --verbose) holds in compact
            # form too, so a contradiction keeps its compared counts.
            if witnesses and (verbose or contradicts):
                lines.append(_render_arity_witnesses(witnesses))
            continue
        call_addr = call.get("address", "<unknown>")
        operation = call.get("operation", "<unknown>")
        direct = "direct" if call.get("direct") else "indirect"
        lines.append(f"- {call_addr}  {operation}  {direct}")
        target = _field_dict(call, "target")
        if target:
            lines.append(f"  target: {_render_target_line(target, mangled=mangled)}")
        instr = _field_dict(call, "call_instruction")
        if instr:
            lines.append(f"  instruction: {instr.get('address', call_addr)}  {instr.get('text', '')}".rstrip())
        if call.get("hlil_statement"):
            lines.append(f"  hlil: {call['hlil_statement']}")
        elif call.get("hlil_statement_reason"):
            # #557: expose WHY the HLIL statement is null.
            lines.append(f"  hlil: null ({call['hlil_statement_reason']})")
        if call.get("mlil"):
            lines.append(f"  mlil: {call['mlil']}")
        if call.get("llil"):
            lines.append(f"  llil: {call['llil']}")
        argument_rows = _field_list(call, "arguments")
        args = [arg for arg in argument_rows if isinstance(arg, dict)]
        # Confidence and arity diagnostics also describe empty argument lists.
        if args or call.get("argument_confidence") or call.get("arity_mismatch"):
            source = call.get("argument_source")
            # #549/#865: mark whether `arguments` is what HLIL recovered for a
            # resolved callee (`recovered`), an HLIL list with a positive reason to
            # doubt its arity (`inferred`), or a heuristic lower-IL fallback, so an
            # agent traces the right field.
            confidence = call.get("argument_confidence")
            # The tag is joined, so a non-string source or confidence cost the
            # WHOLE evidence card -- and it renders cleanly with the field
            # absent, which is the asymmetry #619 is about.
            tag = " ".join(str(x) for x in (source, confidence) if x)
            lines.append("  arguments:" + (f" ({tag})" if tag else ""))
            for arg in args:
                lines.append(f"    {arg.get('text', '')}"
                             f"{_render_resolved_arg(_field_dict(arg, 'resolved'))}")
            if call.get("arity_unknown"):
                # #648: the callee has no recovered prototype, so BN assumed every
                # argument register was live and HLIL rendered whatever sat in them.
                note = ("  arity: UNKNOWN — callee has no recovered prototype, so these "
                        "arguments are BN's register guess, not its signature")
                if call.get("abi_register_saturated"):
                    note += "; the count saturates the ABI argument registers"
                lines.append(note + ". Confirm with `bn proto get <callee>` / `proto set`.")
            if call.get("arity_mismatch"):
                # #648/#704: a resolved, non-variadic callee's recovered prototype
                # declares a DIFFERENT argument count than the canonical list rendered
                # (extra OR missing). `_argument_arity_evidence` only sets this flag
                # when `argument_source == "hlil"` (#704 round-3), but name the layer
                # from `source` rather than hard-coding "HLIL" so this note can never
                # attribute the list to a layer that did not actually produce it.
                declared = call.get("declared_arity")
                # `str()` first: the layer name is only a LABEL, and a non-string
                # `argument_source` made `.upper()` an AttributeError that cost
                # the whole evidence card (#619).
                layer = str(source).upper() if source else "the rendered list"
                # A missing/malformed list or discarded member supplies no exact
                # count. Validate this row, not render-wide skew from other calls.
                if (
                    isinstance(declared, int)
                    and isinstance(call.get("arguments"), list)
                    and len(args) == len(argument_rows)
                ):
                    note = (f"  arity: MISMATCH — {layer} rendered {len(args)} argument(s) but "
                            f"the callee's recovered prototype declares {declared}")
                else:
                    note = (f"  arity: MISMATCH — {layer} rendered a different argument count "
                            "than the callee's recovered prototype declares")
                lines.append(note + "; the canonical list is not the declared signature. "
                             "Confirm with `bn proto get <callee>` / `proto set`.")
        if call.get("callee_unresolved") and not call.get("arity_unknown"):
            # #648/#704: the call's destination could not be matched to any callee
            # function at all (genuinely indirect, or a resolved-but-unmatched
            # direct destination) -- no signature exists to check arguments
            # against, so `argument_confidence` was demoted regardless of source.
            lines.append(
                "  arity: UNKNOWN — call target could not be resolved to a callee "
                "function, so no signature exists to check arguments against."
            )
        if call.get("prototype_unverified"):
            # #759/#862: the third demotion cause. `arity_unknown`,
            # `arity_mismatch` and `callee_unresolved` each explain themselves on
            # this surface; a row demoted because a bundled library CONTRADICTS
            # the callee's recovered prototype rendered a bare
            # `arguments: (hlil inferred)` with no reason, which is the silent
            # demotion this issue family exists to stop.
            declared_n = call.get("declared_arity")
            library_n = call.get("library_arity")
            source_lib = call.get("library_source")
            counts = (
                f"declares {declared_n} but {source_lib or 'an attached type library'} "
                f"declares {library_n}"
                if isinstance(declared_n, int) and isinstance(library_n, int)
                else "disagrees with an attached type library"
            )
            lines.append(
                f"  arity: UNVERIFIED — the callee's recovered prototype {counts}, "
                "so the recovered signature is not corroborated and these arguments "
                "may be under-recovered. That disagreement is one reason this row is "
                "not fully corroborated; any other `arity:` line above names another, "
                "and a list recovered from MLIL/LLIL is heuristic whatever the library "
                "says. Check `bn proto get <callee>`: if you "
                "pinned that prototype deliberately, this row disagrees with your "
                "statement -- BN cannot tell a pinned prototype from a recovered one "
                "here, so decide which is right for this binary."
            )
        if witnesses and (verbose or contradicts):
            lines.append(_render_arity_witnesses(witnesses))
        variadic = _field_dict(call, "variadic")
        if variadic.get("is_variadic"):
            # #558: surface variadic under-recovery / recovered format string.
            #
            # #827 item 6: both lines below are derived from an ABI+format
            # HEURISTIC -- `read_evidence` stamps the diagnostic
            # `confidence: heuristic` / `provenance: abi-format-heuristic` -- but
            # that stamp reached JSON only. A text reader saw "expected >= N
            # argument(s)" in the same firm voice the recovered facts on this
            # card use, with nothing saying the count came from counting
            # conversion specifiers in a string literal. Print the marker the
            # payload already carries rather than inventing a second vocabulary.
            #
            # This marker is the VARIADIC DIAGNOSTIC's own `confidence`, not
            # `argument_confidence` (#865 retired `authoritative` there). The
            # bridge only ever stamps it `heuristic`, so the only marker it
            # produces is `[count: heuristic]`. The renderer still prints
            # whatever word a payload carries: a firm word (a hypothetical
            # `[count: firm]`) states the count is firm and does not hedge it,
            # where a bare `[firm]` beside `UNDER-RECOVERED` would hedge the
            # whole finding -- so there is NO omission rule. An earlier cut
            # omitted the marker for a firm word, and that made a payload
            # CALLING the count firm render byte-identically to one that said
            # nothing about it, on a branch no producer in this repo reaches.
            #
            # Read through `_text_value`, not an inline isinstance: a bare shape
            # test DROPS a present-but-unreadable confidence with nothing
            # rendered and nothing recorded, so the line comes out
            # byte-identical to a payload that never carried the field -- the
            # same defect again. `_text_value` already treats PRESENT-AND-EMPTY
            # as a real "no text here" answer; a whitespace-only word is that
            # answer with padding, so it is stripped to nothing rather than
            # rendered as `[count:    ]`, a marker with no word in it.
            _conf = (_text_value(variadic, "confidence") or "").strip()
            _mark = f" [count: {_conf}]" if _conf else ""
            if variadic.get("under_recovered") and variadic.get("warning"):
                lines.append(f"  variadic: UNDER-RECOVERED{_mark} — {variadic['warning']}")
            elif variadic.get("format_string") is not None:
                lines.append(
                    f"  variadic: {variadic.get('callee', '?')}{_mark} "
                    f"format={variadic['format_string']!r} "
                    f"conversions={variadic.get('format_conversions')}"
                )
    return "\n".join(lines)


_WITNESS_STATUSES = ("agreement", "contradiction", "unavailable", "refused")
# Rendered first, in this order, whatever order the payload's keys arrive in
# (the wire sorts them); a witness this CLI does not know follows.
_WITNESS_ORDER = ("library", "callee_body")


def _witness_items(mapping: dict[str, Any]) -> list[tuple[str, Any]]:
    known = [(name, mapping[name]) for name in _WITNESS_ORDER if name in mapping]
    return known + [(str(name), value) for name, value in mapping.items()
                    if name not in _WITNESS_ORDER]


def _scoped_reads(read: Callable[[], str]) -> str:
    """Run *read* inside its own skew capture, then re-record what it refused.

    `_stated_count` answers `?` whenever `_field_skewed(key)` is true, and that
    record covers the WHOLE render keyed by field name only -- so one malformed
    `witness_arity` on one row would turn every later row's well-formed one into
    `?`, and one witness's malformed `agreement` tally the other's (#865
    review). The class listing's per-row `method_count` capture is the same
    repair; re-recording keeps the card's disclosure naming the field."""
    token = _SKEWED_FIELDS.set([])
    try:
        text = read()
        unreadable = list(_SKEWED_FIELDS.get() or ())
    finally:
        _SKEWED_FIELDS.reset(token)
    for key in unreadable:
        _record_skew(key)
    return text


def _render_arity_witness(name: str, verdict: dict[str, Any]) -> str:
    """One witness verdict as `name=status (detail)` (#865). Read through the
    field choke points, so a skewed field is disclosed rather than dropped, and
    inside its own capture, so it is disclosed for THIS verdict only."""
    return _scoped_reads(lambda: _arity_witness_text(name, verdict))


def _arity_witness_text(name: str, verdict: dict[str, Any]) -> str:
    if not verdict:
        return f"{name}=no verdict"
    status = _text_value(verdict, "status")
    detail = ""
    if status in ("agreement", "contradiction"):
        observed = _stated_count(verdict, "witness_arity")
        declared = _stated_count(verdict, "declared_arity")
        if name == "library":
            who = _text_value(verdict, "source") or "library"
            detail = f"{who} declares {observed}, prototype {declared}"
        elif name == "callee_body":
            register = _text_value(verdict, "register")
            via = f" up to {register}" if register else ""
            detail = f"body uses {observed}{via}, prototype {declared}"
        else:
            detail = f"witness {observed}, prototype {declared}"
    else:
        detail = _text_value(verdict, "reason") or ""
    return f"{name}={status or 'unreadable'}" + (f" ({detail})" if detail else "")


def _render_arity_witnesses(witnesses: dict[str, Any]) -> str:
    """The per-row arity witness line (#865), or "" when the row carries none."""
    if not witnesses:
        return ""
    return "  witnesses: " + "; ".join(
        _render_arity_witness(name, _field_dict(witnesses, name))
        for name, _ in _witness_items(witnesses))


def _render_arity_witness_counts(counts: dict[str, Any], total_calls: Any) -> str:
    """The function-level arity witness tally (#865), or "" when absent. The
    trailing clause is the contract an agent most needs: an `unavailable` or
    `refused` witness says nothing about the arguments either way."""
    if not counts:
        return ""
    parts = []
    for name, _ in _witness_items(counts):
        tally = _field_dict(counts, name)
        cells = _scoped_reads(lambda tally=tally: ", ".join(
            f"{status} {_stated_count(tally, status)}"
            for status in _WITNESS_STATUSES if status in tally))
        parts.append(f"{name} {cells}" if cells else f"{name} no tally")
    scope = f" over {total_calls} call(s)" if isinstance(total_calls, int) else ""
    return (f"arity witnesses{scope}: " + "; ".join(parts)
            + " -- only a contradiction is evidence against a row; unavailable/refused "
            "is neither")


def _witnesses_contradict(witnesses: dict[str, Any]) -> bool:
    """Does any verdict on this row state `contradiction` (#1037)?"""
    return any(_text_value(_field_dict(witnesses, name), "status") == "contradiction"
               for name, _ in _witness_items(witnesses))


def _callee_filter_call_header(callee_filter: dict[str, Any], shown: int,
                               total_calls: Any, matched: Any) -> str:
    """The `calls:` header when `evidence function --callee/--exclude-callee`
    narrowed the set (#1037): how many matched out of the full count, and how
    many the filter removed. Zero matches is stated as such, so the card never
    reads like a function that makes no calls."""
    total = str(total_calls) if isinstance(total_calls, int) else "?"
    excluded = _stated_count(callee_filter, "excluded") if "excluded" in callee_filter else None
    # A window applied on top of the filter shrinks `matched` below what the
    # filter alone kept; name it so the count is not blamed on the filter.
    scope = "the callee filter"
    if (isinstance(total_calls, int) and isinstance(matched, int)
            and excluded is not None and excluded.isdigit()
            and matched < total_calls - int(excluded)):
        scope = "the callee filter and address window"
    tail = f"of {total} total" + (f"; {excluded} excluded" if excluded is not None else "")
    if matched == 0:
        return f"calls: 0 -- no call matched {scope} ({tail})"
    of = str(matched) if isinstance(matched, int) else "?"
    return f"calls: {shown} of {of} matching {scope} ({tail})"


def _render_compact_call_row(call: dict[str, Any], *, mangled: bool,
                             contradicts: bool) -> str:
    """`evidence function --compact` (#1037): one line per call -- address,
    direct/indirect, target, argument texts with what each resolves to -- plus
    the operation when it is not a plain call, the argument source and
    confidence (how far the list can be trusted), and a tag carrying the facts
    of each diagnostic the full row explains in its own line (counts, library,
    variadic format and its confidence). Only the IL lines, the instruction
    context and the diagnostics' advice prose are left out (#1046 review)."""
    target = _field_dict(call, "target")
    shown_target = _render_target_line(target, mangled=mangled) if target else "?"
    direct = "direct" if call.get("direct") else "indirect"
    operation = _text_value(call, "operation")
    kind = direct if operation in (None, "LLIL_CALL") else f"{direct} {operation}"
    args = [arg for arg in _field_list(call, "arguments") if isinstance(arg, dict)]
    arg_text = ", ".join(
        f"{_text_value(arg, 'text') or ''}{_render_resolved_arg(_field_dict(arg, 'resolved'))}"
        for arg in args)
    tags = []
    trust = " ".join(t for t in (_text_value(call, "argument_source"),
                                 _text_value(call, "argument_confidence")) if t)
    if trust:
        tags.append(f"[args: {trust}]")
    if call.get("arity_unknown"):
        # No recovered prototype: the list is BN's register guess.
        saturated = ", saturates the ABI argument registers" if call.get(
            "abi_register_saturated") else ""
        tags.append(f"[arity: unknown, no recovered prototype{saturated}]")
    declared = call.get("declared_arity")
    declared_n = declared if isinstance(declared, int) and not isinstance(declared, bool) else None
    if call.get("arity_mismatch"):
        tags.append("[arity: mismatch" + (f", prototype declares {declared_n}"
                                          if declared_n is not None else "") + "]")
    if call.get("prototype_unverified"):
        library = call.get("library_arity")
        library_n = library if isinstance(library, int) and not isinstance(library, bool) else None
        source = _text_value(call, "library_source") or "a type library"
        detail = (f", prototype declares {declared_n} but {_escape_control_chars(source)} "
                  f"declares {library_n}"
                  if declared_n is not None and library_n is not None
                  else ", disagrees with an attached type library")
        tags.append(f"[arity: unverified{detail}]")
    if call.get("callee_unresolved") and not call.get("arity_unknown"):
        tags.append("[target unresolved, no signature to check against]")
    elif call.get("callee_unresolved"):
        tags.append("[target unresolved]")
    variadic = _field_dict(call, "variadic")
    if variadic.get("is_variadic"):
        # #1046 review: the variadic diagnostic is its own (heuristic) fact,
        # separate from the recovered argument list; keep it and its marker.
        conf = (_text_value(variadic, "confidence") or "").strip()
        mark = f", count: {conf}" if conf else ""
        if variadic.get("under_recovered") and variadic.get("warning"):
            tags.append(f"[variadic: under-recovered{mark}]")
        elif variadic.get("format_string") is not None:
            tags.append(f"[variadic: {variadic.get('callee', '?')} "
                        f"format={variadic['format_string']!r} "
                        f"conversions={variadic.get('format_conversions')}{mark}]")
    if contradicts:
        tags.append("[witness: contradiction]")
    row = f"- {call.get('address', '<unknown>')}  {kind}  {shown_target}  ({arg_text})"
    return row + "".join(f" {tag}" for tag in tags)


def _render_resolved_arg(resolved: Any) -> str:
    if not isinstance(resolved, dict):
        return ""
    section = resolved.get("section")
    suffix = f" [{section}]" if section else ""
    if resolved.get("string") is not None:
        value = json.dumps(resolved["string"], ensure_ascii=True)
        encoding = resolved.get("encoding")
        if encoding:
            value += f"({encoding})"
        if resolved.get("truncated"):
            value += " [truncated]"
        return f" -> {value}{suffix}"
    if resolved.get("symbol"):
        return f" -> {resolved['symbol']}{suffix}"
    if resolved.get("function"):
        return f" -> {resolved['function']}{suffix}"
    return ""


@_discloses
def _render_surface_text(value: Any) -> str:
    """#503: render the hidden code surface -- init/ctor pointers, candidate vtable/
    dispatch tables, and data-referenced code BN did not functionize."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    s = _field_dict(value, "summary")
    # An all-zero card is what a clean scan with nothing to report prints, so a
    # malformed summary must not be able to impersonate one (#619). `?`, not 0,
    # for the counts it should have carried; the disclosure names the field.
    miss: Any = "?" if value.get("summary") and not s else 0
    lines = [
        f"hidden surface: {s.get('init_sections', miss)} init section(s), "
        f"{s.get('candidate_tables', miss)} candidate table(s), "
        f"{s.get('missing_function_candidates', miss)} missing-function candidate(s)"
    ]
    for w in _field_list(value, "warnings"):
        lines.append(f"warning: {w}")

    init = _field_list(value, "init_sections")
    if init:
        lines.append("")
        lines.append("init / ctor sections (pre-main code):")
        for sec in init:
            if not isinstance(sec, dict):
                continue
            lines.append(
                f"  {sec.get('name', '?')}  {sec.get('start', '?')}..{sec.get('end', '?')}  "
                f"entries={sec.get('total_entries', '?')}  "
                f"fn={sec.get('resolved_functions', 0)}  missing={sec.get('missing_functions', 0)}")

    tables = _field_list(value, "candidate_tables")
    hidden = s.get("vtable_tables_hidden")
    if tables or (isinstance(hidden, int) and hidden):
        lines.append("")
        lines.append("candidate vtable / dispatch tables (runs of pointers-to-code):")
        labels_note = _surface_vtable_census_note(_field_dict(s, "vtable_labels"))
        if labels_note:
            lines.append(f"  {labels_note}")
        if isinstance(hidden, int) and hidden:
            lines.append(f"  {hidden} table(s) lying wholly inside ELF vtable objects hidden "
                         "(--hide-vtables); their missing slots stay listed as candidates")
        for t in tables:
            if not isinstance(t, dict):
                continue
            lines.append(
                f"  {t.get('address', '?')} [{t.get('section', '?')}]  "
                f"entries={t.get('entries', '?')}  fn={t.get('resolved_functions', 0)}"
                f"{_surface_interior_note(t)}  "
                f"missing={t.get('missing_functions', 0)}")
            lines.extend(_surface_vtable_lines(t))

    cands = _field_list(value, "missing_function_candidates")
    if cands:
        code_likely = [c for c in cands if isinstance(c, dict) and c.get("code_likely")]
        lines.append("")
        lines.append(
            f"missing-function candidates (executable, data- or code-referenced, "
            f"no BN function): {len(code_likely)} code-likely of {len(cands)}")
        # Show the high-confidence subset first; then the rest, marked with why.
        ordered = code_likely + [c for c in cands if isinstance(c, dict) and not c.get("code_likely")]
        for c in ordered:
            depth = c.get("decode_depth")
            why = []
            if not c.get("aligned"):
                why.append("unaligned")
            if isinstance(depth, int):
                why.append(f"decode={depth}")
            tag = "code-likely" if c.get("code_likely") else "weak"
            # #647: a candidate that resolves to a printable string is self-refuting --
            # show it, so a false lead reads as `-> "Set Channel Index"` rather than a
            # bare address the agent must spend a command disproving.
            preview = c.get("string")
            if preview:
                text = str(preview)
                clipped = text[:48]
                suffix = "  -> " + _render_string_literal(clipped, truncated=len(text) > 48)
            else:
                suffix = ""
            sites_total = c.get("referenced_from_total")
            more = (f" (+{sites_total - 1} more site(s))"
                    if isinstance(sites_total, int) and sites_total > 1 else "")
            lines.append(
                f"  {c.get('address', '?')}  [{c.get('section') or '?'}]  "
                f"via {c.get('provenance', '?')}{more}  [{tag}: {', '.join(why)}]{suffix}")
            # #1017 comment: where the referencing code stores the address, as
            # BN's MLIL writes the store. A fact about the store, no role guess.
            stores = [s for s in _field_list(c, "stored_to") if isinstance(s, dict)]
            for store in stores:
                lines.append(
                    f"    stored to {_escape_control_chars(str(store.get('destination', '?')))} "
                    f"in {_escape_control_chars(str(store.get('function', '?')))} "
                    f"@ {store.get('address', '?')}")
            # #1046 review: the producer lists the first few stores; say how
            # many more it counted, so a listed prefix is not read as all.
            stores_total = c.get("stored_to_total")
            if isinstance(stores_total, int) and not isinstance(stores_total, bool):
                if stores_total > len(stores):
                    lines.append(f"    +{stores_total - len(stores)} more store(s) of this "
                                 "address not listed")
            elif stores_total is not None:
                # Unreadable: say the listed stores may not be all, and record it.
                _record_skew("stored_to_total")
                lines.append("    (more stores of this address may exist: the total is unreadable)")
        # #1033: the bridge's verify command, already bound to this
        # invocation's -i/-t routing by the CLI (#1046 review).
        verify = _text_value(value, "next_action") or (
            "verify with `bn disasm <addr> --linear 16` (a candidate lies outside every "
            "function, so plain `disasm <addr>` refuses it), then `function create`")
        lines.append("")
        lines.append("(candidates -- NOT confirmed functions. `decode` = clean instructions "
                     "before an undefined one; a low decode reliably means data. Start with the "
                     f"code-likely subset; {verify}.)")
    return "\n".join(lines)


def _surface_interior_note(table: dict[str, Any]) -> str:
    """#1017 item 3: ` (N inside 1 function body, not entries: name @ addr)` when
    resolved slots point inside a function rather than at its entry."""
    interior = table.get("resolved_interior")
    if isinstance(interior, bool) or not isinstance(interior, int) or interior <= 0:
        return ""
    names = [f"{_escape_control_chars(str(fn.get('name', '?')))} @ {fn.get('address', '?')}"
             for fn in _field_list(table, "interior_functions") if isinstance(fn, dict)]
    total = table.get("interior_functions_total")
    count = total if isinstance(total, int) and not isinstance(total, bool) else len(names)
    more = f", +{count - len(names)} more" if count > len(names) else ""
    return (f" ({interior} inside {count} function bod{'y' if count == 1 else 'ies'}, "
            f"not entries: {', '.join(names)}{more})")


def _surface_vtable_census_note(census: dict[str, Any]) -> str | None:
    """Why `evidence surface` tables carry no (or only some) vtable labels. A
    complete `.symtab` read with no vtable objects needs no note: the binary
    simply defines none."""
    if not census:
        return None
    reason = _text_value(census, "reason")
    if not reason or (census.get("status") == "ok" and census.get("symtab") is True):
        return None
    if census.get("status") == "ok" and census.get("objects"):
        return f"vtable labels: partial -- {_escape_control_chars(reason)}"
    return f"vtable labels: none -- {_escape_control_chars(reason)}"


def _surface_vtable_lines(table: dict[str, Any]) -> list[str]:
    """#1017 item 1: the ELF `_ZTV`/`_ZTC` objects a candidate table lies in,
    by symbol size, and the entries that lie outside every one of them."""
    lines = []
    for obj in _field_list(table, "elf_vtables"):
        if not isinstance(obj, dict):
            continue
        label = _escape_control_chars(str(obj.get("label") or obj.get("object") or "?"))
        raw = _escape_control_chars(str(obj.get("object", "?")))
        where = f"{raw} @ {obj.get('object_address', '?')}, {obj.get('size', '?')} bytes"
        inside = obj.get("entries_inside", "?")
        first = _text_value(obj, "first_entry")
        slots = f"{inside} entr{'y' if inside == 1 else 'ies'}" + (f" from {first}" if first else "")
        lines.append(f"    in {label} ({where}): {slots}")
    outside = table.get("entries_outside_elf_vtables")
    if lines and isinstance(outside, int) and not isinstance(outside, bool) and outside > 0:
        past = (" -- the run continues past the object's st_size into data that is not "
                "part of it" if table.get("extends_past_elf_vtable") else "")
        lines.append(f"    {outside} entr{'y' if outside == 1 else 'ies'} outside every ELF "
                     f"vtable object{past}")
    return lines


@_discloses
def _render_call_descriptors_text(value: Any) -> str:
    """#469: one line per callsite of a registration API -- the declared descriptor
    field values (constants + resolved callback symbols), with unknown/computed
    fields marked explicitly rather than omitted."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    callee = value.get("callee", "<unknown>")
    lines = [f"descriptors passed to {callee} (arg {value.get('arg_index', '?')}): "
             f"{value.get('total', 0)} callsite(s)"]
    for warning in _field_list(value, "warnings"):
        lines.append(f"warning: {warning}")
    for row in _field_list(value, "items"):
        if not isinstance(row, dict):
            lines.append(_render_fallback_text(row))
            continue
        head = f"caller={row.get('caller', '?')} call={row.get('call_address', '?')}"
        status = row.get("status")
        # arg_out_of_range / not_a_local_descriptor: no fields to show. no_field_writes:
        # the descriptor was filled some other way (memcpy/template) -- still show the
        # (all-unknown) fields so the layout attempt is visible.
        if status in ("arg_out_of_range", "not_a_local_descriptor"):
            lines.append(f"{head} [{status}]")
            continue
        parts = []
        for f in _field_list(row, "fields"):
            if not isinstance(f, dict):
                continue
            name = f.get("name", "?")
            st = f.get("status")
            if st == "resolved":
                sym = f.get("symbol")
                mark = "~" if f.get("via") == "sibling_slot" else ""   # heuristic recovery
                val = f"{f.get('value')}" + (f" ({sym})" if sym else "")
                parts.append(f"{name}={mark}{val}")
            elif st == "computed":
                parts.append(f"{name}=<computed>")
            else:
                parts.append(f"{name}=<unknown>")
        suffix = "  [no field writes recovered -- memcpy/template init?]" if status == "no_field_writes" else ""
        lines.append(f"{head} " + " ".join(parts) + suffix)
    return "\n".join(lines)


@_discloses
def _render_virtual_call_text(value: Any) -> str:
    """#466: resolve an imported virtual call to provider vtable method(s)."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    factory = value.get("factory") or "<unresolved factory>"
    head = (f"virtual call @ {value.get('callsite', '?')} in {value.get('caller', '?')}: "
            f"vtable slot {value.get('slot_offset', '?')} (index {value.get('slot_index', '?')}), "
            f"object from {factory}")
    lines = [head]
    cands = _field_list(value, "candidates")
    if not cands:
        # #531: an unresolved slot (e.g. an unaligned offset that can't map to a slot
        # index) carries a concrete reason -- surface it instead of the generic hint.
        # #822: the typed discriminator rides along in parens (the
        # `hlil: null (reason_code)` shape) so a reader sees WHICH kind of
        # non-resolution this is: a capped scan is not an absent slot.
        reason = value.get("unresolved_reason")
        code = value.get("unresolved_reason_code")
        code_s = f" ({code})" if code else ""
        if reason:
            lines.append(f"  unresolved: {reason}{code_s}")
        else:
            lines.append("  no provider class implements this slot "
                         "(check --providers; a slot the provider's table ends "
                         f"before is absent, not truncated){code_s}")
        return "\n".join(lines)
    if value.get("ambiguous"):
        lines.append(f"  AMBIGUOUS: {len(cands)} provider classes implement slot "
                     f"{value.get('slot_offset', '?')}")
    # #706 follow-up (round-2 finding 9): a reason can be attached ALONGSIDE a
    # resolved/ambiguous candidate set (an unscanned provider's capped vtable
    # scan might supply another candidate) -- surface it here instead of only
    # inside the `not cands` branch above, which would silently drop it.
    for warning in _field_list(value, "warnings"):
        lines.append(f"  warning: {warning}")
    for c in cands:
        if not isinstance(c, dict):
            lines.append(f"  {c!r}")
            continue
        method = c.get("method") or "<unnamed>"
        entry = c.get("vtable_entry") or "?"
        # #533: include the concrete jump target (method_address) -- the pointer's
        # VALUE, distinct from vtable_entry (the slot's address). Render as hex when
        # present; tolerate None/absent (unrecovered target) without crashing.
        ma = c.get("method_address")
        if isinstance(ma, int):
            ma = hex(ma)
        target = str(ma) if ma else "?"
        lines.append(f"  {c.get('class', '?')}  ->  {method} @ {target}"
                     f"   [{c.get('provider', '?')} vtable {c.get('vtable', '?')} @ {entry}]")
    return "\n".join(lines)


@_discloses
def _render_record_table_text(value: Any) -> str:
    """#455: render a mixed-record dispatch table -- one block per record, each
    field labeled fn / data / scalar / null so a scalar isn't read as a bad slot."""
    if not isinstance(value, dict):
        # #824: the same gate its siblings carry (_render_pointer_table_text,
        # _render_message_lens_text). Unreachable through the CLI today -- the
        # one caller gates before dispatching on kind -- but the renderer is
        # reachable for internal callers, and a bare list died with
        # AttributeError on the first `.get` instead of falling back.
        return _render_fallback_text(value)
    lines = [
        f"record table @ {value.get('address', '<unknown>')}  "
        f"record-size: {value.get('record_size', '?')}  "
        f"ptr-fields: {', '.join(str(p) for p in _field_list(value, 'ptr_fields')) or _EMPTY_RESULT}"
    ]
    for warning in _field_list(value, "warnings"):
        lines.append(f"warning: {warning}")
    for row in _field_list(value, "items"):
        if not isinstance(row, dict):
            lines.append(_render_fallback_text(row))
            continue
        lines.append("")
        lines.append(f"[{row.get('row', '?')}] {row.get('base', '<unknown>')}")
        for f in _field_list(row, "fields"):
            if not isinstance(f, dict):
                continue
            off = f.get("offset", 0)
            off_s = f"+{off:#x}" if isinstance(off, int) else f"+{off}"
            kind = f.get("kind")
            # #467: a DECLARED typed field carries a name; show it so the record reads
            # as its struct fields (fn fields keep BN's resolved callee in `name`).
            fname = f.get("name") if kind in ("scalar", "char_array") else None
            nm = f" {fname}" if fname else ""
            if kind == "function_pointer":
                lines.append(f"  {off_s:<6} fn      {f.get('target', '?')}  {f.get('name') or ''}".rstrip())
            elif kind == "data_pointer":
                note = f'  "{f["preview"]}"' if f.get("preview") else (f"  {f['symbol']}" if f.get("symbol") else "")
                lines.append(f"  {off_s:<6} data    {f.get('target', '?')}{note}")
            elif kind == "char_array":  # #467 inline string field
                lines.append(f'  {off_s:<6} char[{f.get("size", "?")}]{nm}  "{f.get("value", "")}"'.rstrip())
            elif kind == "scalar":
                typ = f.get("type")
                if typ and str(typ).startswith("i") and isinstance(f.get("value"), int):
                    # #467: a SIGNED (i*) typed field shows its decimal value (+ hex),
                    # so -100 isn't rendered as 0xff9c and confused with 65436.
                    val_s = f"{f['value']} ({f.get('hex')})"
                elif f.get("hex"):
                    val_s = f["hex"]                       # unsigned typed field
                else:
                    val_s = f.get("value", "?")            # auto-scalar gap (hex string)
                lines.append(f"  {off_s:<6} scalar{nm}  {val_s}  ({f.get('size', '?')}B)")
            elif kind == "null":
                lines.append(f"  {off_s:<6} null")
            # Unmapped / unreadable: `kind` is whatever arrived, and a field row
            # with no kind at all is the shape an older bridge sends --
            # `{None:<7}` is a TypeError, so one such ELEMENT cost the whole
            # table (#619).
            else:
                lines.append(
                    f"  {off_s:<6} {'?' if kind is None else str(kind):<7} "
                    f"{f.get('value', '')}".rstrip())
    return "\n".join(lines)


@_discloses
def _render_pointer_table_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    if value.get("kind") == "record_table":  # #455 mixed-record mode
        return _render_record_table_text(value)
    lines = [
        f"pointer table @ {value.get('address', '<unknown>')}",
        f"pointer-size: {value.get('pointer_size', '<unknown>')}  stride: {value.get('stride', '<unknown>')}"
        f"  read-width: {value.get('read_width', value.get('pointer_size', '<unknown>'))}",
    ]
    if value.get("decode") == "relative-int32":
        lines[0] = f"relative-int32 table @ {value.get('address', '<unknown>')}"
        lines.append(f"decode: signed int32 + base {value.get('base', '<unknown>')}")
    # Through the choke point, so a malformed `context` envelope discloses
    # instead of rendering the table byte-identically to one with no context.
    suffix = _context_suffix(_field_dict(value, "context"))
    if suffix:
        lines.append(f"context{suffix}")
    for warning in _field_list(value, "warnings"):
        lines.append(f"warning: {warning}")
    lines.append("")
    for item in _field_list(value, "items"):  # #275: was `entries`
        if not isinstance(item, dict):
            lines.append(_render_fallback_text(item))
            continue
        prefix = f"[{_fmt_count(item.get('index', '?')):>2}] {item.get('entry_address', '<unknown>')}"
        if not item.get("readable", True):
            lines.append(f"{prefix}  <unreadable>")
            continue
        plausibility = "" if item.get("plausible", True) else "  [implausible]"
        raw = str(item.get("value", "<unknown>"))
        if value.get("decode") == "relative-int32":
            raw += f" (offset {item.get('offset', '<unknown>')})"
        lines.append(f"{prefix}  {raw} -> "
                     f"{_render_target_line(_field_dict(item, 'target'))}{plausibility}")
    return "\n".join(lines)


@_discloses
def _render_message_lens_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    shown = value.get("count", 0)
    total = value.get("total", shown)
    header = f"message lens: {value.get('query', '<unknown>')} ({total} matches"
    if value.get("truncated"):
        header += f"; showing first {shown}, increase --limit for the rest"
    header += ")"
    lines = [header]
    for match in _field_list(value, "items"):  # #275: was `matches`
        if not isinstance(match, dict):
            lines.append(_render_fallback_text(match))
            continue
        type_string = _field_dict(match, "type_string")
        lines.append("")
        lines.append(f"{type_string.get('address', '<unknown>')}  {json.dumps(type_string.get('value', ''), ensure_ascii=True)}")
        suffix = _context_suffix(_field_dict(type_string, "context"))
        if suffix:
            lines.append(f"  context{suffix}")
        xrefs = _field_dict(match, "xrefs")
        code_refs = _field_list(xrefs, "code_refs")
        data_refs = _field_list(xrefs, "data_refs")
        code_count = len(code_refs)
        data_count = len(data_refs)
        lines.append(f"  xrefs: {code_count} code, {data_count} data")
        # #770: the per-match rows are display-capped at 3, and the cap said
        # nothing -- an 8-code-ref match rendered three rows under a header that
        # stated 8, so the five missing ones were unaccounted for. State the true
        # total and how many are shown, the convention `_render_xrefs_text` uses
        # for the same cap (a bare cap with no "N more" hides that refs exist).
        code_shown = [r for r in code_refs[:3] if isinstance(r, dict)]
        for ref in code_shown:
            lines.append(f"    code {ref.get('address', '<unknown>')}  {ref.get('function') or '<unknown>'}{_context_suffix(_field_dict(ref, 'context'))}")
        if code_count > len(code_shown):
            lines.append(f"    code refs: {code_count} total, showing first {len(code_shown)}")
        data_shown = [r for r in data_refs[:3] if isinstance(r, dict)]
        for ref in data_shown:
            lines.append(f"    data {ref.get('address', '<unknown>')}{_context_suffix(_field_dict(ref, 'context'))}")
        if data_count > len(data_shown):
            lines.append(f"    data refs: {data_count} total, showing first {len(data_shown)}")
        table_windows = _field_list(match, "metadata_table_windows")
        if table_windows:
            lines.append(f"  metadata table windows: {len(table_windows)}")
            for table in table_windows[:2]:
                if isinstance(table, dict):
                    lines.append(f"    table @ {table.get('address', '<unknown>')}")
                    for warning in _field_list(table, "warnings")[:2]:
                        lines.append(f"      warning: {warning}")
    # Resolved RTTI data symbols (the real vtable/typeinfo the lens targets, #194)
    for sym in _field_list(value, "rtti_symbols"):
        if not isinstance(sym, dict):
            continue
        xr = _field_dict(sym, "xrefs")
        cc = len(_field_list(xr, "code_refs"))
        dc = len(_field_list(xr, "data_refs"))
        lines.append("")
        lines.append(f"rtti {sym.get('kind', '?')}: {sym.get('symbol', '')} @ {sym.get('address', '?')}"
                     f"  xrefs: {cc} code, {dc} data")
        tw = _field_dict(sym, "table_window")
        if tw:
            # #303: the table window is the #275 envelope keyed on `items`; the
            # pre-#275 `entries` key always read 0, so a resolved RTTI vtable
            # window falsely rendered "(0 slots)" in text while the JSON carried
            # the real slots. (entries fallback for any legacy producer.)
            slot_count = len(_field_list(tw, "items", "entries"))
            lines.append(f"    vtable window @ {tw.get('address', '?')} "
                         f"({slot_count} slots)")
    for hint in _field_list(value, "hints"):
        lines.append(f"hint: {hint}")
    return "\n".join(lines)


@_discloses
def _render_fanout_text(value: Any, inner_renderer: Callable[[Any], str] | None = None,
                        *, route_rows: bool = False) -> str:
    """Render an --all-instances fan-out (#169 L1): a header per instance, then
    that instance's result rendered by the command's own text renderer (or a
    fallback), and an ``error:`` line for instances that couldn't be reached/
    resolved. Failures are per-instance rows, not a hard failure."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    rows = _field_list(value, "instances")
    ok = sum(1 for r in rows if isinstance(r, dict) and r.get("ok"))
    lines = [f"fan-out: {value.get('command', '?')} — {len(rows)} result(s) "
             f"({ok} ok, {len(rows) - ok} failed)"]
    # Through the choke point: a non-iterable here used to raise (an int) or
    # render one bogus entry per CHARACTER (a string), and both cost the whole
    # fan-out view instead of one line (#619).
    expanded = _field_list(value, "auto_expanded_instances")
    if expanded:
        # #368: be explicit that a multi-target instance was surveyed in full, so
        # extra rows for one instance read as complete coverage, not a duplicate.
        lines.append(f"  (surveyed all targets of multi-target instance(s): {', '.join(map(str, expanded))})")
    slow = _field_list(value, "slow_rows")
    if slow:
        # #417: show where a broad survey spent its time so a long fan-out reads as
        # progress (which instance was slow), not a wedge.
        parts = []
        for s in slow:
            if not isinstance(s, dict):
                continue
            tgt = f"/{s['target']}" if s.get("target") else ""
            parts.append(f"{s.get('instance', '?')}{tgt} {s.get('duration_ms', '?')}ms")
        if parts:
            lines.append(f"  slowest: {', '.join(parts)}")
    for r in rows:
        if not isinstance(r, dict):
            continue
        header = f"\n== instance {r.get('instance', '?')}"
        if r.get("target"):
            header += f"  (target {r['target']})"
        header += " =="
        lines.append(header)
        if r.get("ok"):
            inner = r.get("result")
            if inner_renderer is not None:
                try:
                    if route_rows:
                        # Commands a row's renderer prints carry THIS row's
                        # instance and target (#1037 review).
                        with command_routing(target=r.get("target"),
                                             instance=r.get("instance")):
                            lines.append(inner_renderer(inner))
                    else:
                        lines.append(inner_renderer(inner))
                except BridgeError:
                    # A `BridgeError` is not a render failure: it is this CLI
                    # declaring it cannot TRUST the reply, and the documented
                    # contract for that is exit 2 from `main()`. Swallowing it
                    # here rendered a silent fallback at exit 0 for a payload
                    # the tool had just refused -- unparseable data reading as
                    # a clean result, and worse here than anywhere, because
                    # `--all-instances` is a SURVEY: a fallback row is
                    # indistinguishable from a row that genuinely had little to
                    # say (#619).
                    raise
                except Exception:
                    # Everything else still falls back, and the survey goes on.
                    # That intent is right: one instance's odd-but-parseable
                    # payload tripping a renderer must not cost the other nine
                    # rows. Different cause, different handling.
                    lines.append(_render_fallback_text(inner))
            else:
                lines.append(_render_fallback_text(inner))
        else:
            lines.append(f"  error: {r.get('error', '<unknown>')}")
    return "\n".join(lines)


@_discloses
def _render_orient_text(value: Any) -> str:
    """Render the orientation digest (#169 L2) as a compact triage card: analysis
    state up front (so an empty strings/function set from a --quick view isn't
    trusted), then function count, imports summary, sections, and the bounded
    strings sample."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    target = _field_dict(value, "target")
    name = target.get("basename") or target.get("filename") or target.get("name") or "<target>"
    state = value.get("analysis_state") or ("full" if value.get("analyzed") else "?")
    lines = [f"orientation: {name}  [analysis: {state}]"]
    if not value.get("analyzed", True):
        lines.append("  ! loaded with --quick — run `bn refresh` before trusting strings/functions")
    fc = value.get("function_count")
    if fc is not None:
        lines.append(f"  functions: {fc}")
        # #757: this count is the listing's POST-COLLAPSE total, so the note
        # that explains it belongs under it here for the same reason it does on
        # `target info` -- a first-contact card is exactly where a silently
        # reduced number is acted on.
        duplicate_starts = _duplicate_starts_note(value, total_key="function_count")
        if duplicate_starts:
            lines.append(f"  {duplicate_starts}")
    imp = _field_dict(value, "imports_summary")
    total = imp.get("total_symbols", imp.get("total"))
    by_kind = _field_dict(imp, "by_kind")
    kinds = ", ".join(f"{k}={v}" for k, v in list(by_kind.items())[:6])
    lines.append(f"  imports: {total if total is not None else '?'}" + (f" ({kinds})" if kinds else ""))
    secs = _field_dict(value, "sections")
    sec_items = _field_list(secs, "items")
    # Present-and-empty and present-but-malformed both render the count row, so
    # the malformed rendering is a strict SUPERSET of the empty one (the note is
    # appended by the decorator); a genuinely ABSENT listing omits it. PRESENT is
    # asked of the choke point, never re-derived: spelling it `"items" in secs`
    # disagreed with the helper about an explicit null and printed a confident
    # `sections: 0` for a payload that had claimed nothing (#619).
    if sec_items or _field_present(secs, "items"):
        # #997 item 1: every returned name. The section listing is the whole
        # table (not a sample), so a silent head cut read as the full list.
        names = " ".join(str(s.get("name", "?")) for s in sec_items if isinstance(s, dict))
        lines.append(f"  sections: {secs.get('total', len(sec_items))}  {names}")
    # PRESENT, not DECLARED and not raw truth: an `existing_annotations` the
    # payload CLAIMED renders its counts even when every count is zero (base
    # rendered a `{}` that way), and a malformed one discloses instead of
    # dropping the whole block as if the target had never been annotated (#619).
    ea = _field_dict(value, "existing_annotations")
    if _field_present(value, "existing_annotations"):
        # #561: disclose annotations already present so an agent doesn't over-credit
        # itself or trust inherited names/comments as current-run analysis.
        if ea.get("unavailable"):
            lines.append(f"  existing annotations: unavailable — {ea['unavailable']}")
        else:
            # #733 F2: the analyst/placeholder split is rendered only when the
            # bridge actually reports it, so an older bridge's digest prints
            # exactly the line it printed before rather than two fabricated
            # zeroes.
            row = (
                f"  existing annotations: comments={ea.get('comments', 0)}, "
                f"function-docs={ea.get('function_comments', 0)}, "
                f"user-symbols={ea.get('user_symbols', 0)}"
            )
            if _field_present(ea, "analyst_symbols"):
                # Each fragment gated on its OWN key and stated through
                # `_stated_count`: a bridge that reports `analyst_symbols`
                # without `placeholder_symbols` printed a bare
                # `placeholders=None`, and `_stated_count` alone would have
                # printed `0` for an absent key -- the fabricated zero this
                # module refuses everywhere else. Absent -> the fragment is
                # omitted; present but unreadable -> `?` (#733 F2 review).
                row += f", analyst-symbols={_stated_count(ea, 'analyst_symbols')}"
                if _field_present(ea, "placeholder_symbols"):
                    row += (
                        f", placeholders={_stated_count(ea, 'placeholder_symbols')}"
                    )
            row += _database_flags_fragment(ea)
            row += _source_verified_fragment(ea)
            lines.append(row)
            lines.extend(f"  {line}" for line in _own_save_lines(ea))
            if ea.get("provenance_hint"):
                lines.append(f"  ! {ea['provenance_hint']}")
    ss = _field_dict(value, "strings_sample")
    if ss.get("unavailable"):
        lines.append(f"  strings: unavailable — {ss['unavailable']}")
    else:
        items = _field_list(ss, "items")
        # Disclose the min-length filter so orient's total reconciles with the
        # `bn strings` total (which uses a lower default) (#357).
        mn = value.get("strings_min_length")
        filt = f"min-length {mn}; " if mn is not None else ""
        # #646: name the sections the sample came from, so a low-signal sample is
        # attributable instead of looking like the whole binary's flavour -- and
        # when the bridge had to fall back past the data sections (M-12), say so,
        # so instruction bytes are not read as literals.
        drawn = _field_list(ss, "sample_sections")
        from_where = f"; from {', '.join(str(d) for d in drawn)}" if drawn else ""
        fallback = ss.get("sample_fallback")
        if fallback:
            from_where += f"; {fallback}"
        # #997 item 1: name what `filtered` dropped, so `total` reconciles with
        # the candidates the reader expected to see.
        filtered = ss.get("filtered")
        if isinstance(filtered, int) and not isinstance(filtered, bool) and filtered > 0:
            from_where += f"; {filtered} dropped by min-length / non-data-section filter"
        lines.append(
            f"  strings ({filt}sample {len(items)} of {ss.get('total', len(items))}{from_where}):")
        # #997 item 1: the sample is already bounded by `--strings-limit`, and the
        # header states its size -- so the body prints every returned row rather
        # than a silent head cut that disagreed with that header.
        for s in items:
            if isinstance(s, dict):
                # `or ''` (not just the .get default) guards an explicit value:None.
                raw = s.get("value")
                shown = raw if isinstance(raw, str) else ("" if raw is None else repr(raw))
                lines.append(f"    {s.get('address', '?')}  {shown[:80]!r}")
        total = ss.get("total")
        if isinstance(total, int) and not isinstance(total, bool) and total > len(items):
            lines.append(f"  more strings: bn evidence orient --strings-limit {total}")
    return "\n".join(lines)


@_discloses
def _render_init_arrays_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    sections = _field_list(value, "items")  # #275: was `sections`
    if not sections:
        # #448: on a `.so` you'd expect constructors, so a bare "none" reads like a
        # possible miss. State the authoritative reason so an empty result is
        # self-evidently correct, not a suspected gap.
        return "init arrays: none (no DT_INIT / DT_INIT_ARRAY present)"
    lines = [f"init arrays: {len(sections)} section(s), pointer-size={value.get('pointer_size', '<unknown>')}"]
    for section in sections:
        if not isinstance(section, dict):
            lines.append(_render_fallback_text(section))
            continue
        lines.append("")
        lines.append(
            f"{section.get('name', '<unknown>')} "
            f"{section.get('start', '<unknown>')}-{section.get('end', '<unknown>')} "
            f"entries={section.get('total_entries', '?')}"
        )
        if section.get("truncated"):
            lines.append(f"  showing first {section.get('shown_entries', '?')} entries")
        table = _field_dict(section, "table")
        for warning in _field_list(table, "warnings"):
            lines.append(f"  warning: {warning}")
        for item in _field_list(table, "items"):  # #275: embedded table is canonical too
            if not isinstance(item, dict):
                continue
            prefix = f"  [{_fmt_count(item.get('index', '?')):>2}] {item.get('entry_address', '<unknown>')}"
            if not item.get("readable", True):
                lines.append(f"{prefix}  <unreadable>")
                continue
            lines.append(f"{prefix}  {item.get('value', '<unknown>')} -> "
                         f"{_render_target_line(_field_dict(item, 'target'))}")
    return "\n".join(lines)


@_discloses
def _render_callsites_text(value: Any, *, prefer_caller_static: bool = False,
                           mangled: bool = False, scoped: bool = True) -> str:
    # callsites returns the {items,total,...} envelope (#131 / item 11). Keep the
    # paging metadata (#454: callsites now pages bridge-side like xrefs) so a
    # truncated high-fan-in survey states the true total + remainder in a footer.
    total = None
    offset = None
    lower_bound = None
    callers_scanned = None
    caller_total = None
    scan_truncated = False
    has_more = False
    caller_scan_note = None
    data_ref_note = None
    if _field_declared(value, "items"):
        total = value.get("total")
        offset = value.get("offset")
        lower_bound = value.get("total_lower_bound")
        callers_scanned = value.get("callers_scanned")
        caller_total = value.get("caller_total")
        scan_truncated = bool(value.get("scan_truncated"))
        has_more = bool(value.get("has_more"))
        caller_scan_note = value.get("caller_scan_note")
        data_ref_note = _callsites_data_ref_note(value.get("callee_data_ref_count"),
                                                 value.get("callee_data_refs"),
                                                 value.get("callee_data_ref_vtables"),
                                                 value.get("callee_data_ref_objects"),
                                                 value.get("callee_data_ref_census"))
        value = _field_list(value, "items")
    if not isinstance(value, list):
        return _render_fallback_text(value)
    if not value and not isinstance(total, int):
        if total is not None:
            # #619 follow-up: a non-int `total` on an empty page is not a
            # confirmed zero -- it is a malformed/unusable count. Saying "no
            # callsites found" here would assert the same confident-zero the
            # over-shot-page fix above was written to stop fabricating.
            return (
                f"no callsites on this page (offset {_fmt_offset(offset)}); "
                "total count is not a number, so a zero result cannot be confirmed"
            )
        if caller_scan_note:
            # #816: an empty page under a partial caller scan is the one place
            # "no callsites found" is exactly the false certainty the scan note
            # exists to prevent -- say what was actually established.
            return (
                "no callsites found among the callers examined; the caller scan was "
                f"incomplete ({caller_scan_note}), so absence is not established"
            )
        return _empty_result("callsites")

    blocks = []
    for row in value:
        if not isinstance(row, dict):
            blocks.append(_render_fallback_text(row))
            continue

        callee = _field_dict(row, "callee")
        containing = _field_dict(row, "containing_function")
        call_addr = row.get("call_addr", "<unknown>")
        caller_static = row.get("caller_static", "<unknown>")
        call_index = row.get("call_index")
        # A tailcall (tail-branch into the target) has no real return site, so flag
        # it -- its caller_static is the byte after the branch, not a return addr (#47).
        kind_tag = "  [tailcall]" if row.get("call_kind") == "tailcall" else ""
        # #979: every label is the row's JSON key, so a filter written from the
        # text (`.containing_function`, `.hlil_statement`) finds the field.
        primary = (
            f"caller_static {caller_static} | call_addr {call_addr}{kind_tag}"
            if prefer_caller_static
            else f"call_addr {call_addr} | caller_static {caller_static}{kind_tag}"
        )
        # #978: the demangled display name, the spelling decompile prints.
        containing_name = _shown_name(containing, mangled=mangled) or "<unknown>"
        callee_name = _shown_name(callee, mangled=mangled) or "<unknown>"
        lines = [
            primary,
            (
                f"containing_function: {containing_name} @ "
                f"{containing.get('address', '<unknown>')}"
            ),
            f"callee: {callee_name} @ {callee.get('address', '<unknown>')}",
        ]
        if call_index is not None:
            lines.append(f"call_index: {call_index}")
        also_in = [f for f in _field_list(row, "also_in") if isinstance(f, dict)]
        if also_in:
            # #998 item 2: one call instruction in a block BN gives to several
            # functions is one call site; the other containers ride on it.
            lines.append("also_in: " + ", ".join(
                f"{_shown_name(f, mangled=mangled) or '<unknown>'} @ {f.get('address', '<unknown>')}"
                for f in also_in))
        if scoped and row.get("within_query"):
            # Verbatim, like every other labelled value: the text must carry
            # the JSON value a filter written from it will compare (#979).
            # Unscoped (no --within), the bridge fills it with the caller's raw
            # name, which the containing_function line already names, so the
            # line is left out rather than reintroducing a mangled name (#978).
            lines.append(f"within_query: {row['within_query']}")
        if row.get("hlil_statement"):
            lines.append(f"hlil_statement: {row['hlil_statement']}")
        elif row.get("hlil_statement_reason"):
            # #557: say WHY the HLIL statement is null instead of silently omitting it.
            lines.append(f"hlil_statement: null ({row['hlil_statement_reason']})")
        if row.get("pre_branch_condition"):
            lines.append(f"pre_branch_condition: {row['pre_branch_condition']}")
        arity_note = _text_value(_field_dict(row, "arity"), "note")
        if arity_note:
            # #1038 item 6: what `decompile` marks on this call -- the arguments
            # the statement above does not render, or that it guessed.
            lines.append(f"arity: {arity_note}")
        variadic = _field_dict(row, "callee_variadic")
        if variadic.get("is_variadic"):
            # #558: steer to the argument-recovery views for a variadic callee.
            # #1033 item 6: the commands are the bridge's note, which names the
            # caller by address (so it runs as printed) and carries this
            # invocation's -i/-t once `_call` has routed it.
            note = _text_value(variadic, "note")
            lines.append(
                f"callee_variadic: {variadic.get('name', '?')} — "
                + (note or f"HLIL may show only fixed args in {containing_name}")
            )

        call_instruction = _field_dict(row, "call_instruction")
        previous = _field_list(row, "previous_instructions")
        next_instructions = _field_list(row, "next_instructions")
        # The context block spans three JSON keys; name them once so the `>`
        # row is findable as `call_instruction` (#979).
        lines.append("context: previous_instructions, > call_instruction, next_instructions")
        for item in previous:
            if isinstance(item, dict):
                lines.append(f"  {item.get('address', '<unknown>')}  {item.get('text', '')}".rstrip())
        if row.get("disasm_context_reason"):
            # #816: the call site is real (its identity fields are usable) but the
            # disassembly sweep produced no entry at its address, so the context is
            # null by evidence, not by omission -- say WHY, mirroring
            # `hlil_statement: null (...)`.
            lines.append(f"> unavailable ({row['disasm_context_reason']})")
        else:
            lines.append(
                f"> {call_instruction.get('address', '<unknown>')}  {call_instruction.get('text', '')}".rstrip()
            )
        for item in next_instructions:
            if isinstance(item, dict):
                lines.append(f"  {item.get('address', '<unknown>')}  {item.get('text', '')}".rstrip())
        blocks.append("\n".join(lines))
    body = "\n\n".join(block for block in blocks if block)
    # #611: a partial LAST page (offset > 0, has_more false, fewer rows than the
    # total) must still say so -- otherwise it silently reads as the complete
    # result instead of one page of a paged survey. An over-shot page (offset
    # past the end) must footer too instead of hitting the empty-list early
    # return and reading as "never called" while JSON reports the real total.
    if isinstance(total, int) and (has_more or _int_or_default(offset) > 0 or len(value) != total):
        footer = f"... showing {len(value)} of {total} callsites (offset {_fmt_offset(offset)})"
        if has_more:
            # Only a mid-survey page has somewhere to page forward to -- a true
            # last page (has_more False) must not repeat the hint.
            footer += "; use --offset/--limit to page (or --format json for all)"
        body = f"{body}\n\n{footer}" if body else footer
    elif has_more and scan_truncated and isinstance(lower_bound, int):
        scan = (
            f"; scanned {callers_scanned} of {caller_total} callers"
            if isinstance(callers_scanned, int) and isinstance(caller_total, int)
            else ""
        )
        footer = (
            f"... showing {len(value)} rows; at least {lower_bound} "
            f"callsites{scan}; exact total not computed to keep the scan bounded. "
            "Use --offset/--limit to page."
        )
        body = f"{body}\n\n{footer}" if body else footer
    if caller_scan_note:
        # #816: the caller enumeration itself was partial, so everything printed
        # above is a LOWER BOUND. Name the reason -- a short caller list must never
        # read as "not called". Same disclosure shape as the truncated
        # function-pointer scan in `_render_evidence_xrefs_text`.
        note = (
            "note: the caller scan was incomplete "
            f"({caller_scan_note}); the callsites above are a lower bound, not the "
            "whole set"
        )
        body = f"{body}\n\n{note}" if body else note
    if not blocks and not body:
        body = _empty_result("callsites")
    if data_ref_note:
        body = f"{body}\n\n{data_ref_note}" if body else data_ref_note
    return body


def _callsites_data_ref_note(raw_count: Any, raw_refs: Any, raw_vtables: Any = None,
                             raw_objects: Any = None, raw_census: Any = None) -> str | None:
    """Data storage is not a recovered indirect caller; offer bounded next reads."""
    if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count <= 0:
        return None
    refs = [str(r) for r in _field_list({"callee_data_refs": raw_refs}, "callee_data_refs")]
    known = {}
    for row in _field_list({"callee_data_ref_vtables": raw_vtables}, "callee_data_ref_vtables"):
        if not isinstance(row, dict) or row.get("evidence") != "elf_symbol_size":
            continue
        address = _text_value(row, "address")
        class_name = _text_value(row, "class_name")
        address_point = _text_value(row, "address_point")
        if address and class_name and (address_point or row.get("address_point") is None):
            known[address] = {"class_name": class_name, "address_point": address_point}
    # #1018 item 1: sized ELF `_ZTV`/`_ZTC` objects holding a location whose
    # class navigation is not proven -- a label from the symbol extent only.
    objects: dict[str, list[str]] = {}
    for row in _field_list({"callee_data_ref_objects": raw_objects}, "callee_data_ref_objects"):
        if not isinstance(row, dict) or row.get("evidence") != "elf_symbol_size":
            continue
        address = _text_value(row, "address")
        labels = []
        for obj in _field_list(row, "objects"):
            if not isinstance(obj, dict):
                continue
            label = _escape_control_chars(str(obj.get("label") or obj.get("object") or "?"))
            raw = _escape_control_chars(str(obj.get("object", "?")))
            labels.append(f"{label} ({raw} @ {obj.get('object_address', '?')}, "
                          f"{obj.get('size', '?')} bytes)")
        if address and labels:
            objects[address] = labels
    lines = [f"note: the callee's address is stored in {raw_count} data location(s); "
             "data refs do not identify indirect callers."]
    unknown = False
    for ref in refs:
        row = known.get(ref)
        if row is not None:
            cls = str(row["class_name"])
            point = row["address_point"]
            point_note = f"primary address point {point}" if point else "primary address point not decoded"
            lines.append(f"  {ref}: inside the named vtable for {_escape_control_chars(cls)} "
                         f"({point_note}); "
                         f"inspect its class layout with `bn class show -- {shlex.quote(cls)}`")
        elif ref in objects:
            inside = objects[ref]
            what = (f"inside {inside[0]}" if len(inside) == 1
                    else f"inside overlapping ELF objects {', '.join(inside)}")
            lines.append(f"  {ref}: {what} by ELF symbol size; class navigation is not proven, "
                         f"so inspect references to this data location with "
                         f"`bn xrefs {shlex.quote(ref)}` (not a virtual-caller list)")
        else:
            unknown = True
            lines.append(f"  {ref}: table identity unknown; inspect references to this data "
                         f"location with `bn xrefs {shlex.quote(ref)}` (not a virtual-caller list)")
    if raw_count > len(refs):
        lines.append(f"  +{raw_count - len(refs)} unlisted data location(s)")
    census = _field_dict({"callee_data_ref_census": raw_census}, "callee_data_ref_census")
    reason = _text_value(census, "reason") if census else None
    if unknown and reason and not (census.get("status") == "ok" and census.get("symtab") is True):
        lines.append(f"  (vtable extents: {_escape_control_chars(reason)})")
    return "\n".join(lines)


@_discloses
def _render_structured_il_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    fn = _field_dict(value, "function")
    form = "ssa" if value.get("ssa") else "non-ssa"
    lines = [f"{fn.get('name', '<unknown>')} @ {fn.get('address', '<unknown>')}  ({value.get('view', 'mlil')} {form})"]
    for ins in _field_list(value, "instructions"):
        # A malformed list element (non-dict) must render as fallback text, not
        # crash the whole listing with an AttributeError (#101).
        if not isinstance(ins, dict):
            lines.append(f"  {ins}")
            continue
        reads = ",".join(str(_as_dict(v).get("ssa", _as_dict(v).get("name", "?")))
                         for v in _field_list(ins, "vars_read"))
        writes = ",".join(str(_as_dict(v).get("ssa", _as_dict(v).get("name", "?")))
                          for v in _field_list(ins, "vars_written"))
        head = f"  [{ins.get('il_index')}] {ins.get('address')}  {ins.get('op')}  {ins.get('text', '')}".rstrip()
        lines.append(head)
        if reads or writes:
            lines.append(f"        r:[{reads}]  w:[{writes}]")
    return "\n".join(lines)


@_discloses
def _render_defuse_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    fn = _field_dict(value, "function")
    var = _field_dict(value, "variable")
    lines = [
        f"{fn.get('name', '<unknown>')} @ {fn.get('address', '<unknown>')}",
        f"variable: {var.get('ssa', var.get('name', '?'))}  ({var.get('type', '?')})",
    ]
    definition = _field_dict(value, "definition")
    if definition:
        lines.append(f"def: {definition.get('address')}  {definition.get('op')}  {definition.get('text', '')}".rstrip())
    elif _field_skewed("definition"):
        # PRESENT but not a usable definition object. `<none (parameter/entry/
        # aliased)>` is a confident claim about WHY there is no definition, so a
        # falsy wrong shape (`0`, `""`, `False`, `[]`) rendering it read as that
        # diagnosis instead of as an unusable field -- render what arrived and
        # let the choke point's note disclose the skew (#619).
        #
        # Asked of the choke point, not re-derived: `_field_present` is True for
        # a WELL-FORMED empty dict too, so spelling the test that way printed
        # `def: {}` -- a raw Python literal, undisclosed -- for a payload that
        # had simply found no definition. One question, one answer.
        lines.append(f"def: {_as_dict(value).get('definition')!r}")
    else:
        lines.append("def: <none (parameter/entry/aliased)>")
    if value.get("is_phi"):
        srcs = ", ".join(
            (str(s.get("ssa", s.get("name", "?"))) if isinstance(s, dict) else repr(s))
            for s in _field_list(value, "phi_sources"))
        lines.append(f"phi sources: {srcs}")
    # #797 (the defuse half of #489): a use that is argument set-up for a call
    # whose recovered model DROPS its stack-passed arguments reads like any other
    # use -- and `trace` already says so in its frontier, so the same prose is
    # stated here, right above the listing it explains.
    for hint in _field_list(value, "hints"):
        lines.append(f"hint: {hint}")
    uses = _field_list(value, "uses")
    lines.append(f"uses ({len(uses)}):")
    for u in uses:
        if not isinstance(u, dict):
            lines.append(f"  {u!r}")
            continue
        lines.append(f"  {u.get('address')}  {u.get('op')}  {u.get('text', '')}".rstrip())
    others = _field_list(value, "other_versions")
    if others:
        lines.append(f"other versions of {var.get('name', '?')}: {others}")
    return "\n".join(lines)


_CALLGRAPH_SITES_SHOWN = 3


def _callgraph_site_list(sites: list[Any]) -> str:
    shown = ", ".join(str(s) for s in sites[:_CALLGRAPH_SITES_SHOWN])
    more = len(sites) - _CALLGRAPH_SITES_SHOWN
    return shown + (f", +{more} more" if more > 0 else "")


@_discloses
def _render_callgraph_text(value: Any, *, per_site: bool = False, mangled: bool = False) -> str:
    """`dataflow callgraph` text. By default each distinct direct callee and
    each distinct caller is one row with its call count and first sites
    (#1037 item 8: a constructor's 55 rows were 12 of one `operator delete`);
    *per_site* prints one row per call site. Indirect calls stay one row per
    site either way: each has its own expression and resolution. Names are
    the demangled display names unless *mangled* (#978); JSON is per site."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    fn = _field_dict(value, "function")
    lines = [f"{_shown_name(fn, mangled=mangled) or '<unknown>'} @ {fn.get('address', '<unknown>')}"]
    # PRESENT, not merely declared: an explicit null CLAIMED nothing about the
    # callees, so asserting `callees (0):` from it is the same confident zero
    # this change exists to refuse. A present-and-empty list still prints the
    # row -- that is a real "we looked and found none" (#619).
    if _field_present(value, "callees"):
        callees = _field_list(value, "callees")
        rows: list[Any] = []  # rendered strings, or a direct-target group key
        groups: dict[tuple[Any, Any], list[Any]] = {}
        for c in callees:
            if not isinstance(c, dict):
                rows.append(f"  {c!r}")
                continue
            if c.get("kind") == "direct":
                tgt = _field_dict(c, "target")
                name = _shown_name(tgt, mangled=mangled) or "<unknown>"
                if per_site:
                    rows.append(f"  {c.get('call_addr')}  direct -> {name} @ {tgt.get('address')}")
                    continue
                # Rendered spellings, so a malformed field still groups (#619).
                key = (f"{name}", f"{tgt.get('address')}")
                if key not in groups:
                    groups[key] = []
                    rows.append(key)  # a group row, rendered once its sites are known
                groups[key].append(c.get("call_addr"))
            else:
                resolved = _field_list(c, "resolved")
                if resolved:
                    tgts = ", ".join(
                        f"{_shown_name(_as_dict(r), mangled=mangled) or '?'}@{_as_dict(r).get('address')}"
                        for r in resolved)
                    suffix = f"resolved: {tgts}"
                else:
                    suffix = f"UNRESOLVED ({c.get('resolution_detail', 'indirect')})"
                rows.append(f"  {c.get('call_addr')}  indirect [{c.get('dest_expr', '')}]  {suffix}")
        if per_site or not callees:
            lines.append(f"callees ({len(callees)}):")
        else:
            distinct = sum(1 for row in rows if isinstance(row, tuple))
            lines.append(f"callees ({len(callees)} sites, {distinct} distinct direct; "
                         "--per-site lists each site):")
        for row in rows:
            if isinstance(row, tuple):
                sites = groups[row]
                lines.append(f"  direct -> {row[0]} @ {row[1]}  x{len(sites)}  at "
                             f"{_callgraph_site_list(sites)}")
            else:
                lines.append(row)
    if _field_present(value, "callers"):
        callers = _field_list(value, "callers")
        rows = []  # caller rows: strings, or a group key rendered below
        caller_groups: dict[tuple[Any, Any], list[Any]] = {}
        for c in callers:
            if not isinstance(c, dict):
                rows.append(f"  {c!r}")
                continue
            caller = _field_dict(c, "caller")
            name = _shown_name(caller, mangled=mangled) or "<unknown>"
            if per_site:
                site = f"{c.get('call_addr')}  " if c.get("call_addr") else ""
                rows.append(f"  {site}{name} @ {caller.get('address', '?')}")
                continue
            key = (f"{name}", f"{caller.get('address', '?')}")
            if key not in caller_groups:
                caller_groups[key] = []
                rows.append(key)
            if c.get("call_addr"):
                caller_groups[key].append(c.get("call_addr"))
        if per_site or not callers:
            lines.append(f"callers ({len(callers)}):")
        else:
            distinct = sum(1 for row in rows if isinstance(row, tuple))
            # BN's function-level fallback rows carry no call site.
            unit = ("sites" if all(isinstance(c, dict) and c.get("call_addr") for c in callers)
                    else "rows")
            lines.append(f"callers ({len(callers)} {unit}, {distinct} distinct):")
        for row in rows:
            if isinstance(row, tuple):
                sites = caller_groups[row]
                lines.append(f"  {row[0]} @ {row[1]}"
                             + (f"  x{len(sites)}  at {_callgraph_site_list(sites)}" if sites else ""))
            else:
                lines.append(row)
    return "\n".join(lines)


@_discloses
def _render_values_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    fn = _field_dict(value, "function")
    lines = [f"{fn.get('name', '<unknown>')} @ {fn.get('address', '<unknown>')}"]
    lines.append(f"at {value.get('at')}: {value.get('expression', '<no instruction at address>')}")
    value_sets = [("possible values", value)]
    if _field_present(value, "call_destination"):
        destination = _field_dict(value, "call_destination")
        lines.append(f"call destination: {destination.get('expression', '<unavailable>')}")
        value_sets.append(("call destination possible values", destination))
    for label, value_set in value_sets:
        pvs = _field_dict(value_set, "possible_values")
        if not pvs:
            # An absent set is unavailable, not malformed analysis (#619).
            lines.append(f"{label}: <malformed: {value_set['possible_values']!r}>"
                         if value_set.get("possible_values")
                         else f"{label}: <unavailable>")
            continue
        # Coerce the type before appending value details (#619).
        summary = str(pvs.get("type", "?"))
        if "value" in pvs:
            summary += f"  value={pvs['value']:#x}" if isinstance(pvs["value"], int) else f"  value={pvs['value']}"
        if pvs.get("values"):
            summary += f"  values={pvs['values']}"
        if pvs.get("ranges"):
            summary += f"  ranges={pvs['ranges']}"
        lines.append(f"{label}: {summary}")
        lines.append(f"  raw: {pvs.get('raw', '')}")
        basis = value_set.get("value_basis")
        if basis == "source_expression" and value_set.get("source_expression"):
            lines.append(f"  of source expression: {value_set['source_expression']}")
        elif basis == "instruction":
            lines.append("  of instruction")
        elif basis == "destination_expression":
            lines.append(f"  of destination expression: {value_set.get('expression')}")
    return "\n".join(lines)


def _render_leaf_line(leaf: Any, *, mangled: bool = False) -> str:
    """One text line for a single unresolved-frontier leaf. A callee/function is
    named by its demangled display name unless ``mangled`` (#1001 item 4)."""
    if not isinstance(leaf, dict):
        return f"  {leaf!r}"
    kind = leaf.get("kind")
    if kind == "unmodeled_callee":
        cal = _field_dict(leaf, "callee")
        args = _field_list(leaf, "tainted_args")
        return (
            f"  unmodeled_callee @ {leaf.get('address')}"
            f"  -> {_shown_name(cal, mangled=mangled) or '?'} @ {cal.get('address', '?')}"
            f"  (tainted arg(s) {args})"
            + (f"  -- {leaf.get('note')}" if leaf.get("note") else "")
        )
    if kind == "pointer_escape":
        return (
            f"  pointer_escape @ {leaf.get('address')}"
            f"  buffer={leaf.get('buffer', '?')}"
            + (f"  {leaf.get('dest')}" if leaf.get("dest") else "")
            + (f"  -- {leaf.get('detail')}" if leaf.get("detail") else "")
        )
    if kind == "field_load_unresolved":
        bits = []
        if leaf.get("base") is not None:
            bits.append(f"base={leaf['base']}")
        if leaf.get("offset") is not None:
            bits.append(f"offset={leaf['offset']}")
        if leaf.get("width") is not None:
            bits.append(f"width={leaf['width']}")
        meta = ("  " + " ".join(bits)) if bits else ""
        return (f"  field_load_unresolved @ {leaf.get('address')}{meta}"
                + (f"  -- {leaf.get('detail')}" if leaf.get("detail") else ""))
    if kind == "arg_under_recovered":
        cal = _field_dict(leaf, "callee")
        return (
            f"  arg_under_recovered @ {leaf.get('address')}"
            f"  -> {_shown_name(cal, mangled=mangled) or '?'} @ {cal.get('address', '?')}"
            f"  (recovered {leaf.get('recovered_params', '?')} param(s); "
            f"dropped arg(s) {_field_list(leaf, 'dropped_args')})"
            + (f"  -- {leaf.get('note')}" if leaf.get("note") else "")
        )
    if kind == "caller_sites_truncated":
        fn = _field_dict(leaf, "function")
        return (
            f"  caller_sites_truncated @ {leaf.get('address')}"
            f"  -> {_shown_name(fn, mangled=mangled) or '?'} @ {fn.get('address', '?')}"
            f"  ({leaf.get('callers_followed', '?')} of {leaf.get('callers_total', '?')} "
            f"caller(s) followed; {leaf.get('callers_dropped', '?')} dropped)"
            + (f"  -- {leaf.get('note')}" if leaf.get("note") else "")
        )
    return (
        f"  {kind} @ {leaf.get('address')}  [{leaf.get('dest_expr', leaf.get('il_text', ''))}]"
        + (f"  -- {leaf.get('detail')}" if leaf.get("detail") else "")
    )


def _leaf_group_key(leaf: Any) -> tuple:
    """Collapse near-identical frontier leaves: one group per callee for
    unmodeled calls, per (base, offset) for field loads, per kind otherwise."""
    if not isinstance(leaf, dict):
        # Group malformed leaves by (type, repr): a type key can't collide with a
        # real `kind` string, and keying on the repr too means two DISTINCT
        # broken leaves each render instead of one hiding behind a `[N leaves]`
        # count of rows that only look alike because both are broken.
        return (type(leaf), repr(leaf))
    kind = leaf.get("kind")
    kind = kind if isinstance(kind, str) else str(kind)
    if kind == "unmodeled_callee":
        return (kind, str(_field_dict(leaf, "callee").get("name", "?")))
    if kind == "field_load_unresolved":
        return (kind, str(leaf.get("base")), str(leaf.get("offset")))
    if kind == "arg_under_recovered":
        return (kind, str(_field_dict(leaf, "callee").get("name", "?")))
    return (kind,)


def _render_grouped_leaves(leaves: list[Any], *, top_n: int = 12, mangled: bool = False) -> list[str]:
    """Render unresolved leaves grouped by kind/callee with counts and a top-N
    cap (full detail stays in --format json) so real binaries don't flood the
    text output with a wall of near-identical leaves (#160)."""
    groups: dict[tuple, dict[str, Any]] = {}
    order: list[tuple] = []
    for leaf in leaves:
        gk = _leaf_group_key(leaf)
        g = groups.get(gk)
        if g is None:
            groups[gk] = {"rep": leaf, "count": 1}
            order.append(gk)
        else:
            g["count"] += 1
    order.sort(key=lambda gk: groups[gk]["count"], reverse=True)
    total = len(leaves)
    ngroups = len(order)
    hdr = f"frontiers ({total}"
    if ngroups != total:
        hdr += f" in {ngroups} group(s)"
    hdr += "):"
    out = [hdr]
    for gk in order[:top_n]:
        g = groups[gk]
        line = _render_leaf_line(g["rep"], mangled=mangled)
        if g["count"] > 1:
            # Spelled out, never `x{count}`: on AArch64 `x3` is a register (#959).
            line += f"  [{g['count']} leaves]"
        out.append(line)
    if ngroups > top_n:
        hidden = order[top_n:]
        hidden_leaves = sum(groups[gk]["count"] for gk in hidden)
        out.append(
            f"  ... and {len(hidden)} more group(s) ({hidden_leaves} leaf(s)); "
            "see --format json for the full list")
    return out


def _render_taint_path(steps: list[Any]) -> list[str]:
    out = []
    last = len(steps) - 1
    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        marker = ">" if i == last else " "
        reason = step.get("reason")
        line = f"  {marker} {step.get('address')}  {step.get('op')}  {step.get('il_text', '')}".rstrip()
        out.append(line)
        if reason:
            out.append(f"        <- {reason}")
        # #827 item 1: the bridge follows ONE predecessor per step, so a value
        # defined at a branch join has provenance this chain does not show. The
        # count of unfollowed parents is the only half of item 1 this change
        # delivers, and a JSON-only disclosure delivered it to nobody reading
        # text at all -- the same asymmetry #810 fixed for the truncation
        # verdict. It rides the rendered SSA path, which is a `--full` detail,
        # so unlike this PR's two sibling disclosures (analysis_incomplete, the
        # per-callsite frontier) it is NOT on the compact default view: the
        # chain it qualifies is not printed there either, and annotating a step
        # the reader cannot see would disclose nothing.
        #
        # A count of 0, an absent key, an unreadable value, a NEGATIVE count and
        # a value merely COERCIBLE to one all render nothing. A fabricated
        # disclosure is the same defect as a missing one, and `_count_field`
        # reads a float or a numeric string AS a number by design -- right for
        # the counters it serves, wrong here, where "1.5 parents" and a string
        # spelled like a count are claims the bridge never made. The raw value
        # decides, exactly as it does for the sibling frontier marker; the
        # helper still runs so a present-but-unreadable key is recorded as skew
        # for the enclosing boundary to disclose (#619).
        _count_field(step, "alternate_parents")
        _alt = step.get("alternate_parents")
        if isinstance(_alt, int) and not isinstance(_alt, bool) and _alt > 0:
            out.append(
                f"        <- joins {_alt} other tainted parent(s) not shown "
                "(this is one of several provenance paths)")
    return out


def _taint_truncation_note(stats: dict[str, Any]) -> str:
    """Verdict-line truncation clause that names the CAUSE (#579/#576).

    A fixpoint-exhaustion truncation and an interprocedural depth cutoff share
    the run-level ``truncated`` flag but mean different things: the former's
    ``max_depth`` stat is 0 (a same-function iteration limit), so the historical
    ``truncated @depth 0`` misreported it as a depth-recursion cutoff. Render each
    cause distinctly with its own remediation. When ``truncation_cause`` is absent
    (an older bridge), preserve the historical ``@depth N`` wording verbatim."""
    if not stats.get("truncated"):
        return ""
    causes = _field_list(stats, "truncation_cause")
    if not causes:
        return f" · truncated @depth {stats.get('max_depth')}"
    parts: list[str] = []
    if "max_depth" in causes:
        parts.append(f"@depth {stats.get('max_depth')} "
                     "(interprocedural depth bound; raise --max-depth)")
    if "fixpoint_exhausted" in causes:
        parts.append("fixpoint unconverged (intra-function iteration budget "
                     "exhausted; raise --max-iters or narrow the source)")
    if "recursion" in causes:
        parts.append("recursion limit (possible unresolved cycle)")
    if "caller_cap" in causes:
        # #810: the backward caller ascent follows only the first N caller sites of
        # a parameter-origin slice; the rest are dropped (no knob raises the cap).
        # Name the cause and where the dropped count lives -- the frontier leaf.
        parts.append("caller-site cap reached (not every caller was followed; "
                     "see the caller_sites_truncated frontier)")
    if "memory_chain" in causes:
        # The shared graph-discovery/fixed-point allowance was exhausted;
        # the cut can mean missing writers OR an unfinished proof.
        parts.append("memory-chain budget exhausted while proving a local "
                     "buffer's writers (discovery or fixed-point solve unfinished; "
                     "seed closer to the sink -- see the "
                     "address_of_local_unresolved frontier)")
    if not parts:
        return f" · truncated @depth {stats.get('max_depth')}"
    return " · truncated " + "; ".join(parts)


def _taint_forward_verdict(value: dict[str, Any]) -> str:
    """One-line verdict for a forward-taint result, derived from existing fields."""
    findings = _field_list(value, "reached_sinks")
    leaves = _field_list(value, "leaves")
    stats = _field_dict(value, "stats")
    fns = stats.get("functions_visited")
    fns_part = f" · taint crossed {fns} fn(s)" if fns else ""
    trunc = _taint_truncation_note(stats)
    if findings:
        sinks = [_field_dict(f, "sink") for f in findings]
        # #1001 item 1: a sink reached through a dropped ABI register, or one
        # whose model declares an arg BN's prototype dropped (an arity
        # mismatch), is counted like any other, and its class says how many of
        # its rows rest on the register / on a prototype missing model args.
        abi: dict[str, int] = {}
        mismatch: dict[str, int] = {}
        for s in sinks:
            cls = str(s.get("class") or "?")
            if s.get("via") == "abi_register":
                abi[cls] = abi.get(cls, 0) + 1
            elif _field_dict(s, "arity_mismatch"):
                mismatch[cls] = mismatch.get(cls, 0) + 1

        def _marks(cls: str) -> str:
            parts: list[str] = []
            if cls in abi:
                parts.append(f"{abi[cls]} via ABI register")
            if cls in mismatch:
                parts.append(f"{mismatch[cls]} arity mismatch")
            return f"[{', '.join(parts)}]" if parts else ""
        classes = ", ".join(cls + _marks(cls)
                            for cls in sorted({str(s.get("class") or "?") for s in sinks}))
        return f"verdict: {len(findings)} sink(s) reached ({classes}){fns_part}{trunc}"
    if leaves:
        return (f"verdict: NO modeled sink reached — {len(leaves)} tainted frontier(s) "
                f"(NOT an all-clear){fns_part}{trunc}")
    # Genuinely empty: no sink AND no frontier. This is the MOST caveated case, not
    # the least -- the engine reaching nothing does not mean the function is safe;
    # it is exactly the shape a structurally-invisible bug (use-after-free,
    # temporal, or an unmodeled source) produces. Carry the same "NOT an
    # all-clear" qualifier the partial-coverage paths do (#310).
    visited = f"visited {fns} fn(s)" if fns else "shallow coverage"
    return (f"verdict: no taint reached any sink or frontier — NOT an all-clear "
            f"({visited}; no modeled sink or tainted frontier found — also how a bug "
            f"the engine can't structurally see appears){trunc}")


def _taint_via_trail(value: dict[str, Any], finding: dict[str, Any]) -> str | None:
    """Compact callee trail for a sink, parsed from its path-step reasons:
    `<analyzed fn> → <callee> → … → <sink callee>`. None if no callees parse."""
    chain: list[str] = []
    fn = _field_dict(value, "function").get("name")
    if fn:
        chain.append(str(fn))
    for step in _field_list(finding, "path"):
        if not isinstance(step, dict):
            continue
        reason = str(step.get("reason") or "")
        m = re.search(r"calls (\S+) with tainted", reason)
        if not m:
            m = re.search(r"tainted arg\d+ reaches (\S+)", reason)
        if m:
            name = m.group(1)
            if not chain or chain[-1] != name:
                chain.append(name)
    return ("via: " + " → ".join(chain)) if len(chain) >= 2 else None


def _render_flow_line(f: dict[str, Any], *, mangled: bool = False) -> str:
    """One compact line for a forward finding: sink + address + arg + grouping
    signature + structural metrics. The full SSA path is shown only under --full.
    The sink callee is its demangled display name unless ``mangled`` (#1001)."""
    sink = _field_dict(f, "sink")
    ai = sink.get("tainted_arg_index")
    arg = ""
    if ai is not None:
        # #1001 item 1: a sink reached through a dropped ABI register says so
        # on its own row, not only in a frontier further down.
        arity = _field_dict(sink, "arity_mismatch")
        via = (f" via {arity.get('register') or 'ABI register'}, arity mismatch"
               if sink.get("via") == "abi_register"
               else (", arity mismatch" if arity else ""))
        arg = f" (arg {ai}{via})"
    m = _field_dict(f, "metrics")
    sig = _signature_text(_field_dict(f, "signature"), mangled=mangled)
    unresolved = "y" if m.get("traverses_unresolved") else "n"
    facts = f"{{steps={m.get('steps', '?')} fns={m.get('fns_spanned', '?')} unresolved={unresolved}}}"
    callee = _sink_callee_text(sink, mangled=mangled) or "?"
    if not mangled:
        # #1041 item 6: a flow through STL code printed ~800 bytes of template
        # arguments per line. The compact line names each function with its
        # template arguments elided; --verbose and JSON keep the full names.
        sig = _elide_template_args(str(sig))
        callee = _elide_template_args(str(callee))
    head = f"[{sink.get('class') or '?'}] {callee} @ {sink.get('address')}{arg}"
    # #1041 item 6: a flow several sources each reach on their own names them
    # as candidates; the signature keeps `multiple` (#1050 review finding 3).
    cands = [str(c) for c in _field_list(f, "source_candidates")]
    if len(cands) > 1:
        facts += f"  (reached by each of: {', '.join(cands)})"
    return f"  {head}   {sig}   {facts}".rstrip()


# `operator<`, `operator<<=`, `operator->`, ... : angle brackets that open no
# template argument list.
_OPERATOR_ANGLES = re.compile(r"operator\s*(?:<=>|<<=|>>=|<<|>>|<=|>=|->\*|->|<|>)")


def _elide_template_args(text: str) -> str:
    """``std::_Hashtable<std::string, ...>::clear`` -> ``std::_Hashtable<…>::clear``.
    Every outermost ``<...>`` collapses to ``<…>``; the angle brackets of an
    operator name are kept. Unbalanced text is returned unchanged rather than
    cut somewhere wrong."""
    out: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        op = _OPERATOR_ANGLES.match(text, i)
        if op is not None:
            if depth == 0:
                out.append(op.group(0))
            i = op.end()
            continue
        ch = text[i]
        before = text[:i].rstrip()
        if ch == "<" and (depth or (before and before[-1] not in "(,[{=→"
                                    and not before.endswith(("→", "->")))):
            if depth == 0:
                out.append("<…")
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
            if depth == 0:
                out.append(">")
        elif depth == 0:
            out.append(ch)
        i += 1
    return text if depth else "".join(out)


def _sink_callee_text(sink: dict[str, Any], *, mangled: bool = False) -> Any:
    """A taint sink's callee as text prints it (#1001 item 4): the demangled
    display name, or under ``--mangled`` the real raw symbol -- not the model
    key, which drops a C++ symbol's leading underscore. Falls back to the key
    (an older bridge, or no symbol by that name)."""
    return _shown_name(sink, mangled=mangled,
                       name_key="callee_symbol" if mangled and sink.get("callee_symbol") else "callee",
                       display_key="callee_display_name")


def _signature_text(sig: dict[str, Any], *, mangled: bool = False) -> str:
    """A flow signature as text prints it (#1001 item 4): demangled names, or
    under ``--mangled`` the real raw symbols -- the same spelling the row's sink
    head uses, not the model key `rendered` groups by. Falls back to
    `rendered` for an older bridge."""
    key = "rendered_symbol" if mangled and sig.get("rendered_symbol") else "rendered"
    return _shown_name(sig, mangled=mangled, name_key=key, display_key="rendered_display") or ""


def _render_forward_diagnostics(diag: dict[str, Any]) -> list[str]:
    """Compact frontier diagnostic for a zero-result forward taint query (#559).

    Factual only: where the seed reached and why the frontier stopped -- never a
    vulnerability verdict."""
    if not isinstance(diag, dict):
        return []
    fr = _field_dict(diag, "frontier")
    lu = _field_dict(diag, "last_use")
    out = ["diagnostics:"]
    out.append(
        f"  seed: matched {diag.get('source_callsites', 0)} source callsite(s), "
        f"produced {diag.get('tainted_values', 0)} tainted value(s)")
    # #805/#812: a per-callsite attributed union has no single last use, so the
    # scalar is deliberately null there and `last_use_by_source` carries the
    # real answer per callsite. Rendering only the scalar would print "seed did
    # not propagate" for a run where it propagated from every callsite -- the
    # union's null means AMBIGUOUS, not ABSENT, and the two must not share a
    # line. Fall through to the genuine "<none>" only when neither is present.
    _lu_by_src = _field_dict(diag, "last_use_by_source")
    if lu:
        _reason = f" ({lu['reason']})" if lu.get("reason") else ""
        out.append(f"  last propagated use: {lu.get('label', '?')} @ {lu.get('address', '?')}{_reason}")
    elif any(_lu_by_src.values()):
        out.append("  last propagated use: differs per source callsite --")
        for _addr, _u in _lu_by_src.items():
            _ud = _as_dict(_u)
            if _ud:
                _r = f" ({_ud['reason']})" if _ud.get("reason") else ""
                out.append(
                    f"    {_addr}: {_ud.get('label', '?')} @ {_ud.get('address', '?')}{_r}")
            else:
                out.append(f"    {_addr}: <none — this callsite did not propagate>")
    else:
        out.append("  last propagated use: <none — seed did not propagate>")
    out.append(
        f"  unmodeled call(s) reached: {'yes' if diag.get('unmodeled_calls_reached') else 'no'}")
    _fr = (f"  frontier: {fr.get('unresolved', 0)} unresolved, "
           f"{fr.get('coarse_memory', 0)} coarse-memory")
    _sm = fr.get("seed_misanchored", 0)
    if _sm:
        _fr += f", {_sm} seed-misanchored"
    out.append(_fr)
    # #562 honesty gate, folded into the same block: the anti-verdict, never a
    # vulnerability claim. Only present when the diagnostics carry it.
    if "safe_to_report_all_clear" in diag:
        gate = diag.get("safe_to_report_all_clear")
        out.append(f"  safe_to_report_all_clear: {'true' if gate else 'false'}"
                   + (" (may-analysis, not a proof)" if gate else ""))
        if diag.get("all_clear_reason"):
            out.append(f"    reason: {diag['all_clear_reason']}")
        # #1041 item 1: what an all-clear from a receive-family seed does not
        # cover (#1050 review round 5).
        for caveat in _field_list(diag, "all_clear_caveats"):
            out.append(f"    not covered: {caveat}")
    if diag.get("next_action"):
        out.append(f"  next: {diag['next_action']}")
    return out


def _render_backward_diagnostics(diag: dict[str, Any]) -> list[str]:
    """Compact completeness diagnostic for a backward taint slice (#812).

    The backward sibling of :func:`_render_forward_diagnostics`. Its gate is
    ``safe_to_report_complete_slice``, NOT ``safe_to_report_all_clear``: backward
    starts at a sink and walks toward origins, so it never answers forward's
    "no sink was reached" question, and rendering it under that name would put
    forward's meaning on a different claim."""
    if not isinstance(diag, dict):
        return []
    fr = _field_dict(diag, "frontier")
    out = ["diagnostics:"]
    # Counts go through the count helpers, not a raw `.get(k, 0)`: a key that is
    # PRESENT but holds an unreadable shape must be disclosed, never rendered as
    # a fabricated zero (#619/#866). That matters more here than almost anywhere
    # -- a zero in this block reads as "nothing dropped, nothing unresolved",
    # which is exactly the reassurance the block exists to withhold. The two
    # headline counters a caller acts on use `_stated_count`, so an unreadable
    # one renders `?` inline rather than a number the reader would trust.
    out.append(
        f"  walked: {_stated_count(diag, 'sinks_seeded')} seeded sink(s), "
        f"{_stated_count(diag, 'slices')} slice(s)")
    _fr = (f"  frontier: {_stated_count(fr, 'unresolved')} unresolved, "
           f"{_stated_count(fr, 'coarse_memory')} coarse-memory")
    _dropped = _count_field(fr, "dropped_callers")
    if _dropped:
        _fr += f", {_dropped} dropped-caller-site(s)"
    out.append(_fr)
    if "safe_to_report_complete_slice" in diag:
        gate = diag.get("safe_to_report_complete_slice")
        out.append(f"  safe_to_report_complete_slice: {'true' if gate else 'false'}"
                   + (" (may-analysis, not a proof)" if gate else ""))
        if diag.get("complete_slice_reason"):
            out.append(f"    reason: {diag['complete_slice_reason']}")
    if diag.get("next_action"):
        out.append(f"  next: {diag['next_action']}")
    return out


@_discloses
def _render_taint_text(value: Any, full: bool = False, *, mangled: bool = False) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    fn = _field_dict(value, "function")
    direction = value.get("direction", "forward")
    lines = [f"{direction} taint in {_shown_name(fn, mangled=mangled) or '<unknown>'} "
             f"@ {fn.get('address', '<unknown>')}"]

    if direction == "forward":
        srcs = _field_list(value, "sources")
        lines.append("sources: " + (", ".join(_describe_loc(s) for s in srcs) or "<none>"))
        findings = _field_list(value, "reached_sinks")
        lines.append(_taint_forward_verdict(value))
        # #811: a callee whose body could not be read is a coverage hole that
        # survives INTO a run with findings, where no diagnostics block is
        # attached at all -- so leaving it JSON-only would hide it in exactly
        # the case a reader is most likely to stop reading early. Printed right
        # under the verdict it qualifies, naming the functions so the reader
        # knows which region the result does not speak for.
        _stats = _field_dict(value, "stats")
        if _stats.get("analysis_incomplete"):
            _incomplete = [str(f) for f in _field_list(_stats, "analysis_incomplete_functions")]
            lines.append(
                "  NOTE: analysis incomplete -- "
                + (f"{len(_incomplete)} callee body/bodies could not be read "
                   f"({', '.join(_incomplete)})" if _incomplete
                   else "a callee body could not be read")
                + "; their contents were never examined")
        diagnostics = _field_dict(value, "diagnostics")
        if not findings and diagnostics:
            lines.extend(_render_forward_diagnostics(diagnostics))
        if findings:
            lines.append("")
            lines.append(f"flows ({len(findings)}):")
            for f in findings:
                # One compact line per flow by default (signature + metrics). Same-sink
                # findings are already unique per (callee,address,arg), so distinct sink
                # call-sites always render on their own line -- never folded behind a
                # count. --full appends the sink detail, via: trail, and full SSA path.
                if not isinstance(f, dict):
                    lines.append(f"  {f!r}")
                    continue
                lines.append(_render_flow_line(f, mangled=mangled))
                # Keep the class basis and the engine's prototype-aware recovery
                # guidance visible in the compact view as well as full detail.
                _arity = _field_dict(_field_dict(f, "sink"), "arity_mismatch")
                if _arity:
                    _reg = _text_value(_arity, "register")
                    _advice = _text_value(_arity, "recovery_advice")
                    _basis = (
                        "class from the recovered args only, without the dropped ones"
                        if _text_value(_arity, "class_from") == "recovered_args"
                        else "class unproven (the model's own)")
                    lines.append(
                        f"      {_basis}: BN recovered "
                        f"{_arity.get('recovered', '?')} param(s) for this call and dropped the "
                        f"model's arg(s) {_field_list(_arity, 'dropped')}"
                        + (f"; the tainted arg was read from ABI register {_reg}" if _reg else "")
                        + (f" -- {_advice}" if _advice else
                           " -- call argument recovery is incomplete; inspect its provenance"))
                # #980: a finding whose class differs from its catalog entry says
                # so, and why, on the compact view -- `taint models` lists the
                # call as `[overflow_len] memcpy`, and two names for one sink with
                # no explanation sent the reader to the source to find out.
                _sink_d = _field_dict(f, "sink")
                _cat = _text_value(_sink_d, "catalog_class")
                if _cat:
                    _why = _text_value(_sink_d, "relabel")
                    lines.append(f"      {_cat} → {_sink_d.get('class') or '?'}"
                                 + (f": {_why}" if _why else ""))
                if full:
                    _detail = _field_dict(f, "sink").get('detail') or ''
                    if _detail:
                        lines.append(f"      -- {_detail}")
                    _via = _taint_via_trail(value, f)
                    if _via:
                        lines.append(f"    {_via}")
                    lines.extend(_render_taint_path(_field_list(f, "path")))
    else:
        sinks = _field_list(value, "sinks")
        lines.append("sinks: " + (", ".join(_describe_loc(s) for s in sinks) or "<none>"))
        # #810: a truncated backward run is INCOMPLETE (capped caller ascent, or a
        # recursion-limited slice). Without this the text showed the same slice
        # list a complete run shows; a complete run adds no line, so its output is
        # byte-identical to before.
        trunc = _taint_truncation_note(_field_dict(value, "stats"))
        if trunc:
            lines.append(f"verdict: INCOMPLETE{trunc}")
        slices = _field_list(value, "slices")
        for sl in slices:
            if not isinstance(sl, dict):
                lines.append(f"  {sl!r}")
                continue
            sink = _field_dict(sl, "sink")
            origin = _field_dict(sl, "origin")
            m = _field_dict(sl, "metrics")
            sig = _signature_text(_field_dict(sl, "signature"), mangled=mangled)
            n = sl.get("reached_via_call_sites", 1)
            xn = (f"  (reached via {n} callsites)"
                  if isinstance(n, int) and not isinstance(n, bool) and n > 1 else "")
            unresolved = "y" if m.get("traverses_unresolved") else "n"
            lines.append("")
            # Compact one line per slice by default; "reached via N callsites" surfaces the engine's existing
            # per-(seed,sink,origin) call-site count. --full shows origin/crosses/steps.
            lines.append(
                f"  [{sink.get('class') or sink.get('kind') or '?'}] "
                f"{_sink_callee_text(sink, mangled=mangled) or sink.get('kind') or '?'} @ {sink.get('address')} "
                f"(seed {sink.get('seed', '?')})   {sig}   "
                f"{{steps={m.get('steps', '?')} fns={m.get('fns_spanned', '?')} "
                f"unresolved={unresolved}}}{xn}".rstrip())
            if full:
                lines.append(
                    f"  slice for {_sink_callee_text(sink, mangled=mangled) or sink.get('kind') or '?'} @ {sink.get('address')} (seed {sink.get('seed', '?')}):"
                )
                _ok = origin.get("kind")
                if _ok == "constant" and origin.get("value") is not None:
                    _val = origin["value"]
                    _vs = f"{_val:#x}" if isinstance(_val, int) else str(_val)
                    _extra = _vs + (f" ({origin['var']})" if origin.get("var") else "")
                else:
                    _extra = (((sl.get("origin_callee_display_name") if not mangled else None)
                               or origin.get("callee"))
                              or origin.get("var") or origin.get("address") or "")
                _spill = " (via spill)" if origin.get("via_spill") else ""
                lines.append(f"  origin: {_ok} {_extra}{_spill}".rstrip())
                crossed = _field_list(sl, "crossed_functions")
                if crossed:
                    lines.append(f"  crosses: {' <- '.join(str(c) for c in crossed)}")
                for step in _field_list(sl, "slice"):
                    if isinstance(step, dict):
                        lines.append(f"  {step.get('address')}  {step.get('op')}  {step.get('il_text', '')}".rstrip())
        status = _field_list(value, "sink_status")
        # A constant-length sink is "provably bounded" -- a SUCCESS, not a failed
        # seed -- so report it apart from genuinely-unseeded sinks (#310). A
        # malformed (non-dict) status row is neither.
        bounded = [s for s in status if isinstance(s, dict) and s.get("bounded")]
        unseeded = [s for s in status
                    if isinstance(s, dict) and not s.get("seeded", True) and not s.get("bounded")]
        if bounded:
            lines.append("")
            lines.append(f"provably bounded ({len(bounded)}):")
            for s in bounded:
                lines.append(f"  {_describe_loc(s)} -- {s.get('note', 'constant length, nothing to slice')}")
        if unseeded:
            lines.append("")
            lines.append(f"UNSEEDED SINKS ({len(unseeded)}):")
            for s in unseeded:
                lines.append(f"  {_describe_loc(s)} -- {s.get('note', 'could not seed')}")
        # #812: backward's completeness gate, rendered for every backward run
        # that carries one. Leaving it JSON-only would repeat the asymmetry #810
        # fixed for the truncation verdict -- a text reader could not tell a
        # slice that reached every origin from one that abandoned caller sites
        # at the cap or bottomed out at an unresolved field load.
        bdiag = _field_dict(value, "diagnostics")
        if bdiag:
            lines.append("")
            lines.extend(_render_backward_diagnostics(bdiag))

    by_source = _field_dict(value, "by_source")
    if direction == "forward" and by_source:
        lines.append("")
        lines.append(f"PER-SOURCE ({len(by_source)} call site(s)):")
        for addr, br in by_source.items():
            if not isinstance(br, dict):
                lines.append(f"  {addr}: {br!r}")
                continue
            bsinks = [s for s in _field_list(br, "reached_sinks") if isinstance(s, dict)]
            bleaves = _field_list(br, "leaves")
            if bsinks:
                desc = ", ".join(
                    f"{_field_dict(s, 'sink').get('class', '?')} "
                    f"{_sink_callee_text(_field_dict(s, 'sink'), mangled=mangled) or '?'}"
                    for s in bsinks)
            else:
                desc = "no sinks"
            # #812: the frontier count is computed by the bridge against the
            # canonical blocking-leaf vocabulary and carried on the row. It used
            # to be recomputed here against one hard-coded kind, which reported
            # zero for the other NINE of the ten canonical blocking kinds and
            # dropped the marker. Absent (a bridge
            # older than this CLI) -> show no marker rather than a number this
            # side cannot derive correctly.
            nfront = br.get("frontier")
            if bleaves:
                desc += f"; {len(bleaves)} leaf(s)"
                # `isinstance(True, int)` is True in Python, so a bridge that
                # sent a FLAG where a count belongs rendered "(True frontier)":
                # a number-shaped claim made out of a boolean. Excluded, so an
                # unreadable value degrades to no marker like every other shape
                # -- as does a NEGATIVE count, which reads as a number and
                # states a thing no count can mean.
                if isinstance(nfront, int) and not isinstance(nfront, bool) and nfront > 0:
                    desc += f" ({nfront} frontier)"
            lines.append(f"  {addr}: {desc}")

    leaves = _field_list(value, "leaves")
    if leaves:
        lines.append("")
        lines.extend(_render_grouped_leaves(leaves, mangled=mangled))
    assumptions = _field_list(value, "assumptions")
    if assumptions:
        lines.append("")
        lines.append(f"caveats ({len(assumptions)}):")
        for a in assumptions:
            lines.append(f"  - {a}")
    msrc = _render_model_sources(_field_list(value, "model_sources"))
    if msrc:
        lines.append("")
        lines.append(msrc)
    if value.get("soundness"):
        lines.append("")
        lines.append(f"soundness: {value['soundness']}")
    return "\n".join(lines)


@_discloses
def _render_taint_models_text(value: Any, *, mangled: bool = False,
                              callsite_limit: int = 0) -> str:
    """``callsite_limit`` caps the callsite rows printed under each model (0 =
    all): `operator new` alone listed 225 rows ahead of every other class
    (#1041 item 6). The count line names how many were left out."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    lines: list[str] = []
    # #555: lead with the non-findings disclaimer so the callsite inventory below
    # is never skimmed as a taint/vuln findings list.
    note = value.get("catalog_note")
    if note:
        lines.append("NOTE: " + str(note))
        lines.append("")
    srcs = _field_list(value, "sources")
    if srcs:
        lines.append(f"sources ({len(srcs)}):")
        for s in srcs:
            if not isinstance(s, dict):
                lines.append(f"  {s!r}")
                continue
            p = " [present]" if s.get("present") else (" [absent]" if "present" in s else "")
            # #958: `--callsites` expands sources too; the JSON always carried
            # them and the text dropped them, so the flag read as ignored.
            lines.append(f"  {s.get('symbol', '<unknown>')}  ->  {s.get('to', '')}{p}"
                         f"{_callsite_count_note(s)}")
            lines.extend(_render_callsite_rows(s, indent="    ", mangled=mangled,
                                               limit=callsite_limit))
    sbc = _field_dict(value, "sinks_by_class")
    if sbc:
        lines.append("")
        # A class whose entry list is malformed contributes NO sink rows: this
        # inventory is read as ground truth, so counting a row that may not
        # exist is worse than disclosing the class as unusable. The per-class
        # skew is recorded by key, so the render's own note names it.
        #
        # The class itself is still LISTED and still counted, whether its entry
        # list is empty, absent or unusable. "We looked at this class and found
        # no modeled sink" is a real result, and dropping it from "in N class(es)"
        # understates the inventory in exactly the direction -- fewer classes
        # examined than were -- that this whole change exists to refuse (#619).
        classes = {cls: _field_list(sbc, cls) for cls in sbc}
        total = sum(len(entries) for entries in classes.values())
        lines.append(f"sinks ({total} in {len(classes)} class(es)); NOT findings:")
        for cls, entries in classes.items():
            lines.append(f"  [{cls}]")
            for e in entries:
                if not isinstance(e, dict):
                    lines.append(f"    {e!r}")
                    continue
                lines.extend(_render_taint_sink_entry(e, mangled=mangled,
                                                      callsite_limit=callsite_limit))
    props = _field_list(value, "propagators")
    if props:
        lines.append("")
        lines.append(f"propagators ({len(props)}):")
        for p in props:
            if not isinstance(p, dict):
                lines.append(f"  {p!r}")
                continue
            lines.append(f"  {p.get('symbol', '<unknown>')}  {p.get('from_to', '')}")
    ov = _field_list(value, "overlays")
    if ov:
        lines.append("")
        lines.append("overlays: " + ", ".join(
            str(_as_dict(o).get("path", _as_dict(o).get("kind", "?"))) for o in ov))
    return "\n".join(lines) if lines else _empty_result("models matching the filter")


def _callsite_count_note(e: dict[str, Any]) -> str:
    """` (3 callsites)` / ` (4 callsites, 3 application)`, or "" without --callsites."""
    count = e.get("callsite_count")
    if count is None:
        return ""
    noun = "callsite" if count == 1 else "callsites"
    audit = e.get("audit_callsite_count")
    if isinstance(audit, int) and audit != count:
        return f" ({count} {noun}, {audit} application)"
    return f" ({count} {noun})"


def _sink_arg_spec(e: dict[str, Any]) -> str:
    """Which arguments arm a catalog sink: `arg [2]`, `len arg 2 into arg 1`
    (the read/recv bounded-write pair, #958 -- previously `arg []`), both for an
    entry that arms a format AND a length (snprintf), `unconditional` for gets."""
    parts = []
    targs = e.get("tainted_args")
    if targs:
        parts.append(f"arg {targs}")
    la = e.get("len_arg")
    if la is not None:
        ba = e.get("buf_arg")
        parts.append(f"len arg {la}" + (f" into arg {ba}" if ba is not None else ""))
    fa = e.get("format_arg")
    if fa is not None:
        parts.append(f"width-less %s/%[ in format arg {fa}")
    return ", ".join(parts) if parts else "unconditional"


_HIDDEN_KIND_LABELS = {"self_stub": "self stub",
                       "inline_builtin": "constant-argument inline builtin"}


def _render_callsite_rows(e: dict[str, Any], *, indent: str, mangled: bool = False,
                          limit: int = 0) -> list[str]:
    """The enriched callsite rows of a present model entry (address + containing
    function + non-audit kind + one line of disassembly), then a count of the
    non-audit rows the bridge left out (#958: `--all-sites` shows them). With a
    ``limit``, only the first ``limit`` rows print and a line counts the rest."""
    out = []
    rows = _field_list(e, "callsites")
    cut = rows[limit:] if limit > 0 else []
    for c in (rows[:limit] if limit > 0 else rows):
        if not isinstance(c, dict):
            out.append(f"{indent}{c!r}")
            continue
        # #978: the containing function by its demangled name unless --mangled.
        fn = _shown_name(c, mangled=mangled, name_key="function",
                         display_key="function_display_name") or "?"
        kind = c.get("kind")
        tag = f" [{kind}]" if kind and kind != "app_caller" else ""
        # #794: append the one-line disassembly the bridge now carries per row.
        # Address + function says WHERE the modeled sink is called; without the
        # instruction a reader still had to `bn disasm` every row to triage the
        # queue. Omitted when empty so a view that cannot disassemble (or a
        # bridge older than this CLI) renders exactly the previous row.
        dis = str(c.get("disasm") or "").strip()
        out.append(f"{indent}{c.get('address')}  {fn}{tag}" + (f"  {dis}" if dis else ""))
    if cut:
        out.append(f"{indent}+{len(cut)} more callsite(s) not shown; --callsite-limit 0 "
                   f"lists them all")
    hidden = _field_dict(e, "hidden_callsites")
    shown = [(k, n) for k, n in hidden.items()
             if isinstance(n, int) and not isinstance(n, bool) and n > 0]
    if shown:
        total = sum(n for _, n in shown)
        what = ", ".join(f"{n} {_HIDDEN_KIND_LABELS.get(k, k)}" for k, n in shown)
        out.append(f"{indent}+{total} non-audit row(s) hidden ({what}); --all-sites to show")
    return out


def _render_taint_sink_entry(e: dict[str, Any], *, mangled: bool = False,
                             callsite_limit: int = 0) -> list[str]:
    """One present/catalog sink entry: the model line plus, under --callsites, its
    enriched callsite rows (address + containing function + non-audit kind)."""
    p = " [present]" if e.get("present") else (" [absent]" if "present" in e else "")
    desc = f"  -- {e['model_description']}" if e.get("model_description") else ""
    head = (f"    {e.get('symbol', '<unknown>')} ({_sink_arg_spec(e)}){p}"
            f"{_callsite_count_note(e)}{desc}")
    out = [head]
    out.extend(_render_callsite_rows(e, indent="      ", mangled=mangled,
                                     limit=callsite_limit))
    return out


def _render_model_sources(sources: Any) -> str:
    """#415: one-line disclosure of the active taint-model overlays in TEXT mode
    (the default), so an agent can confirm a ``--models`` / ``BN_TAINT_MODELS``
    overlay landed without parsing JSON or restarting the bridge."""
    if not isinstance(sources, list):
        return ""
    parts: list[str] = []
    for s in sources:
        if not isinstance(s, dict):
            continue
        kind = s.get("kind")
        if kind == "builtin":
            parts.append("builtin")
        elif kind == "env_override":
            parts.append(f"env {s.get('env', 'BN_TAINT_MODELS')} ({s.get('path')})")
        elif kind == "override_default":
            parts.append(f"override ({s.get('path')})")
        elif kind == "user":
            loc = s.get("path") or s.get("via", "--models")
            # #915: `count` is the role-bearing entries; a benign `{}` marker
            # armed nothing and is shown as what it is, not as a model.
            benign = s.get("benign")
            tail = f", {benign} benign" if benign else ""
            parts.append(f"--models {loc} ({s.get('count', 0)} model(s){tail})")
    return ("models: " + " + ".join(parts)) if parts else ""


def _describe_loc(loc: Any) -> str:
    if not isinstance(loc, dict):
        return str(loc)
    kind = loc.get("kind")
    if kind == "param":
        return f"param:{loc.get('index')}"
    if kind == "var":
        return f"var:{loc.get('selector')}"
    if kind == "ret":
        return f"ret:{loc.get('callee')}"
    if kind == "arg":
        return f"arg:{loc.get('callee')}:{loc.get('index')}"
    if kind in ("call", "model"):
        # The header used to print a bare `call` while every flow line said
        # `call:<callee>` -- the one locator kind whose callee was dropped.
        return f"{kind}:{loc.get('callee')}"
    return str(kind)


@_discloses
def _render_type_list_text(value: Any) -> str:
    # Paged envelope ({items,total,...}) -> render the page + the shared footer;
    # a bare list falls through to the per-item body below (back-compat) (#131).
    # #820: the quick-load warning goes on the ENVELOPE branch only -- the
    # recursive call is handed the bare `items` list, which carries no state (and
    # could not: a list has no place to record it), so it cannot double-prefix.
    if _field_declared(value, "items"):
        return _quick_partial_prefix(value, "type list") + _render_paged_list_text(
            value, "items", _render_type_list_text)
    if not isinstance(value, list):
        return _render_fallback_text(value)
    if not value:
        return _EMPTY_RESULT

    lines = []
    for item in value:
        if not isinstance(item, dict):
            lines.append(_render_fallback_text(item))
            continue
        name = item.get("name", "<unknown>")
        kind = item.get("kind", "<unknown>")
        decl = item.get("decl")
        line = f"{name} | {kind}"
        if decl:
            line += f" | {decl}"
        lines.append(line)
    return "\n".join(lines)


@_discloses
def _render_imports_summary_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    total = value.get("total_symbols", 0)
    # Label matches the JSON key (`total_symbols`) instead of drifting to
    # "total imports".
    lines = [f"total symbols: {total}"]
    # The same ONE reader the `--count` line and the paged listing use, so the
    # three surfaces cannot decide this key three ways (#619/#795).
    excluded = _nonnegative_count(value, "self_defined_excluded")
    if excluded:
        lines.append(f"self-defined excluded: {excluded}")
    elif _field_skewed("self_defined_excluded"):
        # STATED on the card, for the same reason the sibling surfaces state
        # it: dropping the row renders byte-identically to a survey that
        # excluded nothing (#619/#683).
        lines.append("self-defined excluded: ?")
    needed = _field_list(value, "needed_libraries")
    if needed:
        lines.append("")
        lines.append("needed libraries (DT_NEEDED):")
        for lib in needed:
            lines.append(f"  {lib}")
    # #969: per-import library attribution (BN namespace or ELF symbol
    # version), aggregated. Shown only when at least one import IS attributed:
    # a lone "(unattributed)" row restates the total and says nothing.
    by_library = _field_dict(value, "by_library")
    if any(lib != "(unattributed)" for lib in by_library):
        lines.append("")
        lines.append("by library (BN namespace or symbol version requirement):")
        for lib, count in sorted(by_library.items(), key=lambda x: -_int_or_default(x[1])):
            lines.append(f"  {_fmt_count(count):>5}  {_escape_control_chars(lib)}")
    # #1037 item 6: why the rest are null -- stated also when EVERY import is.
    unattributed_note = _text_value(value, "unattributed_note")
    if unattributed_note:
        lines.append("")
        lines.append(f"unattributed: {_escape_control_chars(unattributed_note)}")
    notes = _dynamic_section_notes(value)
    if notes:
        lines.append("")
        lines.extend(f"! dynamic section: {note}" for note in notes)
    # Skip the breakdown sections entirely when empty (e.g. a 0-import target),
    # rather than printing dangling "by namespace:"/"by kind:" headers.
    namespaces = _field_dict(value, "namespaces")
    if namespaces:
        lines.append("")
        lines.append("by namespace:")
        for ns, count in sorted(namespaces.items(), key=lambda x: -_int_or_default(x[1])):
            lines.append(f"  {_fmt_count(count):>5}  {ns if ns else '(unnamed)'}")
    by_kind = _field_dict(value, "by_kind")
    if by_kind:
        lines.append("")
        lines.append("by kind:")
        for kind, count in sorted(by_kind.items(), key=lambda x: -_int_or_default(x[1])):
            lines.append(f"  {_fmt_count(count):>5}  {kind}")
    return "\n".join(lines)


# #1037 review: the routing a command THIS renderer prints must carry, set by
# the CLI around the render (`command_routing`) -- never recovered by scanning
# rendered text, which holds bytes from the target: a literal `bn read ...`
# string was rewritten in place, and a stray target backtick swallowed the
# generated command's delimiter.
_COMMAND_ROUTING: contextvars.ContextVar[tuple[str | None, str | None]] = (
    contextvars.ContextVar("bn_command_routing", default=(None, None)))


@contextlib.contextmanager
def command_routing(*, target: str | None, instance: str | None) -> Iterator[None]:
    """Bind the `-i`/`-t` that commands printed by a renderer must carry."""
    token = _COMMAND_ROUTING.set((None if target is None else str(target),
                                  None if instance is None else str(instance)))
    try:
        yield
    finally:
        _COMMAND_ROUTING.reset(token)


def _bn_command(*words: str) -> str:
    """A runnable `bn ...` command line for *words*, carrying the routing bound
    by `command_routing` (none outside it). The routing flags come from
    `target_hint` so an id or selector starting with `-` is attached
    (`--instance=-x`, `--target=-y`) rather than read as the next option
    (#1058 item 13)."""
    target, instance = _COMMAND_ROUTING.get()
    flags: list[str] = []
    if instance:
        flags.append(instance_option(instance))
    if target:
        flags.append(target_option(target))
    return " ".join(["bn", *flags, *(shlex.quote(w) for w in words)])


# #1037 item 1: the characters of one string value a text row shows. One
# `strings --query` matched inside five 16 KB blobs and printed all of them in
# one turn; the size note came after the flood. JSON keeps the value whole.
_STRING_VALUE_CLIP = 200


def _render_strings_rows(value: Any, *, mangled: bool = False) -> str:
    """Render a BARE list of string rows. ``mangled`` names `--with-xrefs`
    functions by their raw names instead of display names (#978)."""
    if not isinstance(value, list):
        return _render_fallback_text(value)
    if not value:
        return _EMPTY_RESULT

    lines = []
    for item in value:
        if not isinstance(item, dict):
            lines.append(_render_fallback_text(item))
            continue
        address = item.get("address", "<unknown>")
        length = item.get("length", "?")
        chars = item.get("chars")
        string_type = item.get("type", "")
        text = item.get("value", "")
        clipped = ""
        if isinstance(text, str) and len(text) > _STRING_VALUE_CLIP:
            # The tail names the exact bytes: `length` is the stored byte span.
            # Carries this invocation's -i/-t: printed bare, it failed with
            # several targets open (#1037 review).
            if isinstance(length, int) and not isinstance(length, bool):
                command = _bn_command("read", str(address), str(length), "--encoding", "escaped")
            else:
                command = _bn_command("read", str(address), "--encoding", "escaped")
            clipped = (f" … (+{len(text) - _STRING_VALUE_CLIP} chars; full value: "
                       f"--format json or `{command}`)")
            text = text[:_STRING_VALUE_CLIP]
        rendered = json.dumps(text, ensure_ascii=True) + clipped
        if chars is not None and isinstance(length, int) and chars != length:
            size = f"chars={chars} bytes={length}"
        elif chars is not None:
            size = f"chars={chars}"
        else:
            size = f"len={length}"
        row = f"{address}  {size}  {string_type}  {rendered}".rstrip()
        # --probable-format-strings enrichment: surface the recovered printf
        # directives and code-xref count so the survey is scannable without
        # re-reading the JSON. Absent on a plain strings dump.
        directives = _field_list(item, "format_directives")
        if directives:
            refs = item.get("code_ref_count")
            suffix = f"  [fmt: {' '.join(str(d) for d in directives)}"
            if not _field_declared(item, "xref_functions"):
                if isinstance(refs, int) and not isinstance(refs, bool):
                    suffix += f"; code_refs={refs}"
                elif _text_value(item, "code_ref_note"):
                    suffix += "; code_refs unknown"
            suffix += "]"
            row += suffix
        # #968 --with-xrefs: the functions that reference this string, capped
        # by the bridge; the stated total names how many the cap left out.
        if _field_declared(item, "xref_functions"):
            row += _string_xref_suffix(item, mangled=mangled)
        lines.append(row)
    return "\n".join(lines)


def _string_xref_suffix(item: dict[str, Any], *, mangled: bool = False) -> str:
    """The `[xrefs: ...]` tail of one `strings --with-xrefs` row (#968)."""
    code_unmeasured = _text_value(item, "code_ref_note")
    if code_unmeasured:
        # A failed enumeration is not "0 functions" (#1037 review).
        text = f"functions unknown ({_escape_control_chars(code_unmeasured)})"
    else:
        text = _capped_function_names(_field_list(item, "xref_functions"),
                                      _nonnegative_count(item, "xref_function_count"),
                                      mangled=mangled)
    # An unmeasured count arrives as null with a note: say so, never a zero.
    unmeasured = _text_value(item, "data_ref_note")
    if unmeasured:
        text += f"; data refs unknown ({_escape_control_chars(unmeasured)})"
    else:
        data_refs = _nonnegative_count(item, "data_ref_count")
        if data_refs:
            text += f"; {data_refs} data ref(s)"
    return f"  [xrefs: {text}]"


def _strings_listing_text(value: Any, *, narrowed: bool, mangled: bool = False) -> str:
    """The body of the two `strings` listing faces below: the paged {items,
    total, ...} envelope (with a footer), or a bare list for back-compat /
    internal callers (#122). *narrowed* is whether the caller's own filters
    (--query, --min-length, --no-crt, ...) already shaped the listing: the
    noise tip then states where the matches sit instead of recommending a
    flag the caller is already using. The faces are the `@_discloses`
    boundaries; this records through them."""
    body = _render_paged_list_text(
        value, "items", lambda items: _render_strings_rows(items, mangled=mangled))
    # #795: state how many strings the ACTIVE filter chain dropped, so the
    # denominator does not need a second unfiltered invocation (`strings --count`
    # reported 1359 where `--probable-format-strings --count` reported 30, and
    # nothing named the 1329 in between). Same shape as `imports`' note for the
    # exports its own filter excludes (#202).
    if isinstance(value, dict):
        # ONE read, through the CARDINALITY reader: absent/null answer 0
        # (nothing claimed, so nothing to say), a readable count states the
        # filter's denominator, and a count no filter could have produced --
        # unreadable, or negative -- is disclosed as unreadable rather than
        # rendered as an unfiltered page or as an impossible quantity (#619).
        dropped = _nonnegative_count(value, "filtered")
        if dropped:
            note = (f"// {dropped} string(s) filtered out by the active filters "
                    f"(--query/--regex, --min-length/--max-length, --section, "
                    f"--no-crt, --probable-format-strings)")
            body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
        elif _field_skewed("filtered"):
            note = ("// the payload's filtered-string count is not a number that "
                    "can be read (use --format json)")
            body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
        # #1037 item 2: a --query drops matches in code bytes / linker
        # metadata; say how many (of the filtered count above) and where.
        noise_dropped = _nonnegative_count(value, "noise_dropped")
        if noise_dropped:
            named = ", ".join(_escape_control_chars(str(n))
                              for n in _field_list(value, "noise_dropped_sections"))
            where = f" (in {named})" if named else ""
            note = (f"// {noise_dropped} of them matched in code bytes or linker "
                    f"metadata{where} and were dropped; add --include-noise to list them")
            body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
        elif _field_skewed("noise_dropped"):
            note = ("// the payload's dropped-noise count is not a number that "
                    "can be read (use --format json)")
            body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
        # #1037 item 11: a 0-reference row on a binary with C++ exception
        # tables. Counted off the rows shown, so a collected listing counts
        # every collected row; the note itself is a fact about the binary.
        unreferenced = sum(
            1 for row in _field_list(value, "items")
            if isinstance(row, dict) and _is_zero(row.get("code_ref_count"))
            and _is_zero(row.get("data_ref_count")))
        unreferenced_note = _text_value(value, "unreferenced_note")
        if unreferenced and unreferenced_note:
            note = (f"// {unreferenced} listed string(s) show no references: "
                    f"{_escape_control_chars(unreferenced_note)}")
            body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
        # M-12: the "narrow your noisy dump" tip names the sections that actually
        # contributed code / linker-metadata noise to THIS listing (the bridge
        # ranks them last), and is absent when there are none -- it used to blame
        # `.dynsym/.hash/.symtab` unconditionally, on static files that have none.
        # The `--section` it recommends is the view's own top data section
        # (`.rdata` on a PE, never an assumed `.rodata`), and under a filter the
        # caller chose it only states where the matches sit.
        noisy = _nonnegative_count(value, "noise_strings")
        if noisy:
            named = ", ".join(str(n) for n in _field_list(value, "noise_sections"))
            where = f" from {named}" if named else ""
            data_sections = _field_list(value, "data_sections")
            if narrowed:
                note = (f"// note: {noisy} of the listed string(s){where} are code "
                        f"bytes or linker metadata (ranked last).")
            elif data_sections:
                note = (f"// tip: {noisy} string(s){where} are code bytes or linker "
                        f"metadata (ranked last); narrow with --section "
                        f"{data_sections[0]} (or --query / --min-length) for signal.")
            else:
                note = (f"// tip: {noisy} string(s){where} are code bytes or linker "
                        f"metadata (ranked last); narrow with --query / --min-length "
                        f"for signal.")
            body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
        elif _field_skewed("noise_strings"):
            note = ("// the payload's noise-string count is not a number that "
                    "can be read (use --format json)")
            body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
    return body


@_discloses
def _render_strings_text(value: Any) -> str:
    """Render the unfiltered `strings` listing (the tip recommends how to narrow)."""
    return _strings_listing_text(value, narrowed=False)


@_discloses
def _render_strings_narrowed_text(value: Any) -> str:
    """Render a `strings` listing the caller's own filters (--query,
    --min-length/--max-length, --no-crt, --probable-format-strings) already
    shaped: the noise note states where the matches sit instead of
    recommending a flag in use (M-12)."""
    return _strings_listing_text(value, narrowed=True)


@_discloses
def _render_strings_mangled_text(value: Any) -> str:
    """``strings --mangled``: :func:`_render_strings_text` naming `--with-xrefs`
    functions by their raw (mangled) names (#978)."""
    return _strings_listing_text(value, narrowed=False, mangled=True)


@_discloses
def _render_strings_narrowed_mangled_text(value: Any) -> str:
    """``strings --mangled`` with the caller's own filters: the narrowed face
    naming `--with-xrefs` functions by their raw names (#978)."""
    return _strings_listing_text(value, narrowed=True, mangled=True)


def _render_sections_rows(value: Any) -> str:
    """Render a BARE list of section rows."""
    if not isinstance(value, list):
        return _render_fallback_text(value)
    if not value:
        return _EMPTY_RESULT

    lines = []
    for item in value:
        if not isinstance(item, dict):
            lines.append(_render_fallback_text(item))
            continue
        name = item.get("name", "<unknown>")
        start = item.get("start", "?")
        end = item.get("end", "?")
        length = item.get("length", "?")
        semantics = item.get("semantics", "")
        perms = ""
        if "readable" in item:
            perms = ("r" if item["readable"] else "-") + ("w" if item.get("writable") else "-") + ("x" if item.get("executable") else "-")
        line = f"{start}-{end}  {_fmt_count(length):>8}  {perms:>3}  {str(semantics):<20}  {name}"
        lines.append(line.rstrip())
    return "\n".join(lines)


@_discloses
def _render_cfg_text(value: Any) -> str:
    """Render the cfg result: a function header, then each block's rendered
    lines and outgoing edges. Block `start` / edge `to` are IL instruction
    indexes at IL levels (the identity contract), so they are echoed verbatim.
    Lines are `{address, text}` and edges `{to, branch_type}` (#682 item 2)."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    func = _field_dict(value, "function")
    parts = [f"{func.get('name', '?')} @ {func.get('address', '?')} ({value.get('view', '?')})"]
    for warning in _field_list(value, "warnings"):
        parts.append(f"// {warning}")
    for block in _field_list(value, "blocks"):
        parts.append("")
        if not isinstance(block, dict):
            parts.append(f"block {block!r}")
            continue
        parts.append(f"block {block.get('start', '?')}")
        for insn in _field_list(block, "insns"):
            if not isinstance(insn, dict):
                parts.append(f"  {insn!r}")
                continue
            parts.append(f"  {insn.get('address', '?')}  {insn.get('text', '')}")
        for edge in _field_list(block, "edges"):
            if not isinstance(edge, dict):
                parts.append(f"  -> {edge!r}")
                continue
            parts.append(f"  -> {edge.get('to', '?')} [{edge.get('branch_type', '?')}]")
        # #682 item 3, live half: a block BN could not resolve the successors
        # of emits no edges at all, so without this line it renders exactly
        # like a block that genuinely has none -- e.g. a `jmp rax` reading as
        # a dead end. Printed after the edges because a block can have both
        # known successors and undetermined ones.
        if block.get("undetermined_edges"):
            parts.append("  -> <undetermined> (analysis could not resolve the successors)")
    return "\n".join(parts)


@_discloses
def _render_data_vars_text(value: Any) -> str:
    """Render the data_vars window: one row per typed data variable, with the
    decoded scalar (`= value`), pointer target (`-> pointer pointer_symbol` /
    `-> pointer "pointer_string"`), and section, plus a resume hint when the row
    cap truncated the window. Row keys are spelled out (#682 item 2)."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    rows = _field_list(value, "items")  # #275: was `vars`
    lines = []
    for row in rows:
        if not isinstance(row, dict):
            lines.append(f"  {row!r}")
            continue
        cells = [str(row.get("address", "?")), str(row.get("type", "?")),
                 f"w={row.get('width', '?')}"]
        if row.get("name"):
            cells.append(str(row["name"]))
        if "value" in row:
            cells.append(f"= {row['value']}")
        if "pointer" in row:
            target = f"-> {row['pointer']}"
            if row.get("pointer_symbol"):
                target += f" {row['pointer_symbol']}"
            elif row.get("pointer_string") is not None:
                target += f' "{row["pointer_string"]}"'
            cells.append(target)
        if row.get("section"):
            cells.append(f"[{row['section']}]")
        lines.append("  ".join(cells))
    if lines:
        body = "\n".join(lines)
    elif _text_value(value, "at"):
        # `data vars --at X` asks about ONE variable: an empty answer must
        # name the address it looked at, not read as a view with no data.
        body = f"none: no typed data variable starts at {_text_value(value, 'at')}"
    else:
        body = _EMPTY_RESULT
    if value.get("has_more"):
        hint = ""
        # Through the choke point: a container-shaped address on the LAST row
        # dropped the resume hint, and a paged window with no way to resume is
        # exactly the confident-looking partial answer this module exists to
        # stop. The row cell above renders the container's repr, so the value is
        # not invisible -- the missing HINT was, and now it is named.
        last = _text_value(rows[-1], "address") if rows else None
        if last is not None:
            try:
                hint = f"; resume with --start {hex(int(last, 16) + 1)}"
            except ValueError:
                pass
        body += f"\n// more data vars remain in the window{hint}"
    return _with_resolved_notes(value, body)


def _resolved_symbol_notes(value: Any) -> list[str]:
    """One `note: resolved …` line per name an address operand resolved
    through (#224b, #1042 item 2): `resolved_symbol` (one operand) and
    `resolved_symbols` (several). The wording keeps xrefs' original data-symbol
    line, so a reader who learned it there reads the same line everywhere."""
    entries = []
    single = _field_dict(value, "resolved_symbol")
    if single:
        entries.append(single)
    entries.extend(e for e in _field_list(value, "resolved_symbols") if isinstance(e, dict))
    notes = []
    for entry in entries:
        how = {
            "data": "as a data symbol",
            "function": "as a function symbol",
            "placeholder": "as the address its name spells (no symbol has that name)",
        }.get(str(entry.get("kind")))
        if how is not None:
            notes.append(f"note: resolved '{entry.get('name')}' {how} @ {entry.get('address')}")
    return notes


def _with_resolved_notes(value: Any, body: str) -> str:
    notes = _resolved_symbol_notes(value)
    return "\n".join([*notes, "", body]) if notes else body


@_discloses
def _render_resolved_symbol_notes(value: Any) -> str:
    """The resolved-name notes alone, for an emit path whose stdout is the
    payload itself (`read --encoding bytes` prints them on stderr)."""
    return "\n".join(_resolved_symbol_notes(value))


@_discloses
def _render_data_symbols_text(value: Any) -> str:
    """Render the data_symbols listing, with a paging footer when the caller
    asked for a bounded page (`--limit`/`--offset`) and more remain."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    syms = _field_list(value, "items")  # #275: was `syms`
    if not syms:
        # #682 item 4: a bare "none" reads as "this view has no data symbols",
        # which is wrong -- and most misleading in the case that produces it,
        # an `--offset` past the end. Disclose the real total so the reader can
        # tell an empty view from an over-shot page and re-page. Both counts go
        # through the count choke point (#619) rather than a silent default.
        total = _count_field(value, "total")
        offset = _count_field(value, "offset")
        if total and offset >= total:
            return f"none (offset {offset} is past the end; {total} total)"
        return _EMPTY_RESULT
    body = "\n".join(
        f"{sym.get('a', '?')}  {sym.get('n', '')}" if isinstance(sym, dict) else f"  {sym!r}"
        for sym in syms)
    if value.get("has_more"):
        # Reaches arithmetic, so it goes through the count choke point rather
        # than a silent default: one count contract, not two (#619).
        shown = _count_field(value, "offset") + len(syms)
        if _field_skewed("offset"):
            # An ACTIONABLE number: a resume offset fabricated from an
            # unreadable page position sends a pager back over a window it
            # already read, or loops it on page one (#722's harm class).
            body += (f"\n// showing {len(syms)} of {value.get('total', '?')}"
                     f"; page position unreadable -- re-read with --format json")
        else:
            body += (f"\n// showing {shown} of {value.get('total', '?')}"
                     f"; resume with --offset {shown}")
    return body


@_discloses
def _render_sections_text(value: Any) -> str:
    """Render sections: the paged {items, total, ...} envelope (with a footer),
    or a bare list for back-compat / internal callers (#122). Prefixes a W+X
    verdict (#453) so the security question ("any writable+executable region?")
    has a direct answer instead of being inferred from per-row perms."""
    body = _render_paged_list_text(value, "items", _render_sections_rows)
    if isinstance(value, dict) and value.get("wx_verdict"):
        verdict = value["wx_verdict"]
        if verdict == "wx_sections_present":
            # Per ELEMENT, not just per field: an older bridge sent this as a
            # list of section ROWS rather than a list of names, and `", ".join`
            # raised TypeError -- which cost the whole sections listing AND
            # this W+X security verdict, the one line the view exists to
            # answer. A name that is not a name renders as itself instead
            # (#619).
            names = _field_list(value, "writable_executable_items")
            shown = ", ".join(n if isinstance(n, str) else f"<unknown: {n!r}>"
                              for n in names)
            line = f"w+x: {len(names)} section(s): {shown}"
        elif verdict == "no_wx_sections_observed":
            line = "w+x: none observed"
        else:  # unknown_insufficient_metadata (#461)
            line = ("w+x: unknown -- section metadata is insufficient (mapped/raw view "
                    "with no segment permissions); NOT an all-clear")
        return line + "\n" + body
    return body


@_discloses
def _render_read_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)

    hex_str = value.get("hex")
    if not isinstance(hex_str, str):
        return _render_fallback_text(value)

    try:
        data = bytes.fromhex(hex_str)
    except ValueError:
        return _render_fallback_text(value)

    address = value.get("address", "0x0")
    try:
        base = int(str(address), 16) if str(address).lower().startswith("0x") else int(address)
    except (TypeError, ValueError):
        base = 0

    lines: list[str] = []
    width = 16
    for offset in range(0, len(data), width):
        chunk = data[offset:offset + width]
        hex_bytes = " ".join(f"{b:02x}" for b in chunk)
        hex_bytes = f"{hex_bytes:<{width * 3 - 1}}"
        ascii_chunk = "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in chunk)
        lines.append(f"{base + offset:08x}: {hex_bytes}  {ascii_chunk}")

    if not lines:
        lines.append(f"{base:08x}: (no bytes)")

    # Choke point: a container-shaped `note` dropped the note ENTIRELY, so a
    # truncated or partial read rendered byte-identically to a complete one
    # (#619).
    note = _text_value(value, "note")
    if note:
        lines.append("")
        lines.append(f"note: {note}")

    return _with_resolved_notes(value, "\n".join(lines))


# #971: the C escapes `read --encoding escaped` writes. Every escape stands for
# exactly one byte AND reads back as that byte in C: a C octal escape takes up
# to three digits and `\x` takes every hex digit that follows, so `\0` before
# an octal digit is written `\000`, and `\xHH` before a hex digit is written
# as three-digit octal -- `b"a\x00" b"123"` is `a\000123`, never the `a\0123`
# that reads back as `a`, `\012`, `3` (#987 review).
_C_ESCAPES = {0x07: "\\a", 0x08: "\\b", 0x09: "\\t", 0x0A: "\\n",
              0x0B: "\\v", 0x0C: "\\f", 0x0D: "\\r", 0x22: '\\"', 0x5C: "\\\\"}
_OCTAL_DIGITS = frozenset(b"01234567")
_HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")


def _c_escape_bytes(data: bytes) -> str:
    """*data* as the body of one C string literal: printable ASCII verbatim,
    every other byte as exactly one unambiguous escape."""
    out: list[str] = []
    for index, byte in enumerate(data):
        following = data[index + 1] if index + 1 < len(data) else None
        if byte in _C_ESCAPES:
            out.append(_C_ESCAPES[byte])
        elif 0x20 <= byte < 0x7F:
            out.append(chr(byte))
        elif byte == 0:
            out.append("\\000" if following in _OCTAL_DIGITS else "\\0")
        elif following in _HEX_DIGITS:
            out.append(f"\\{byte:03o}")
        else:
            out.append(f"\\x{byte:02x}")
    return "".join(out)


# Source bytes per `read --encoding escaped` text line: short enough that a
# harness's line truncation cannot hide the tail of a string table.
_READ_ESCAPED_LINE_BYTES = 64


@_discloses
def _render_read_escaped_text(value: Any) -> str:
    """`read --encoding escaped`: each line an address and a quoted C-escaped
    run, so the NULs separating adjacent short strings stay visible on a
    terminal and in an agent harness, where raw bytes drop them (#971)."""
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    hex_str = value.get("hex")
    if not isinstance(hex_str, str):
        return _render_fallback_text(value)
    try:
        data = bytes.fromhex(hex_str)
    except ValueError:
        return _render_fallback_text(value)
    address = value.get("address", "0x0")
    try:
        base = int(str(address), 16) if str(address).lower().startswith("0x") else int(address)
    except (TypeError, ValueError):
        base = 0
    width = _READ_ESCAPED_LINE_BYTES
    lines = [f'{base + offset:08x}: "{_c_escape_bytes(data[offset:offset + width])}"'
             for offset in range(0, len(data), width)]
    if not lines:
        lines.append(f"{base:08x}: (no bytes)")
    note = _text_value(value, "note")
    if note:
        lines.append("")
        lines.append(f"note: {note}")
    return _with_resolved_notes(value, "\n".join(lines))



@_discloses
def _render_doctor_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)

    kernel_dirs = _field_list(value, "bn_kernel_skill_dirs")
    lines = [
        f"cli version: {value.get('cli_version', '<unknown>')}",
        f"plugin source: {value.get('plugin_source_dir', '<unknown>')}",
        f"plugin install: {value.get('plugin_install_dir', '<unknown>')}",
        f"plugin source build: {value.get('plugin_source_build_id', '<unknown>')}",
        f"plugin install build: {value.get('plugin_install_build_id', '<unknown>')}",
        # #1039 item 2: the bn-kernel bootstrap's `skill_dir`, so a reset kernel
        # can re-bootstrap without hunting for the install.
        *(f"bn-kernel skill_dir: {d}" for d in kernel_dirs),
        *(() if kernel_dirs or not _field_present(value, "bn_kernel_skill_dirs")
          else (("bn-kernel skill_dir: not installed in a default skill root "
                 "(bn skill install)"),)),
        "",
        "instances:",
    ]
    instances = _field_list(value, "instances")
    if not instances:
        lines.append("- none")
        return "\n".join(lines)

    for item in instances:
        if not isinstance(item, dict):
            lines.append("- " + _render_fallback_text(item))
            continue
        doctor = _field_dict(item, "doctor")
        # Prefer the status the JSON carries (L16) so text and JSON can't drift;
        # fall back to deriving it for any caller that built the dict the old way.
        status = item.get("status") or ("ok" if doctor and not doctor.get("error") else "error")
        lines.append(
            "- "
            + f"pid={item.get('pid', '<unknown>')} plugin={item.get('plugin_version', '<unknown>')} status={status}"
        )
        build_id = item.get("plugin_build_id")
        if build_id:
            lines.append(f"  build: {build_id}")
        # Name the engine the bridge is actually driving: with two BN majors in
        # play (5.x vs 6.x) the same command can behave differently, and nothing
        # else in doctor output distinguishes them.
        bn_version = item.get("bn_version")
        if bn_version:
            bn_build = item.get("bn_build_id")
            suffix = f" (build {bn_build})" if bn_build else ""
            lines.append(f"  binary ninja: {bn_version}{suffix}")
        # #992: the checkout this bridge's code came from.
        if item.get("bridge_source_dir"):
            lines.append(f"  source: {item['bridge_source_dir']}")
        if item.get("other_checkout"):
            lines.append(
                "  note: bridge built from another checkout: "
                f"{item.get('bridge_source_dir')} (this CLI runs "
                f"{value.get('plugin_source_dir', '<unknown>')}); its build is not "
                "compared with this CLI's. `bn session restart "
                + str(item.get("instance_id") or "<id>")
                + "` from this CLI would respawn it on this CLI's checkout")
        elif not item.get("gui", True) and item.get("bridge_source_unknown"):
            lines.append(
                "  note: bridge source is unknown (not reported by this bridge); "
                "`bn session restart " + str(item.get("instance_id") or "<id>")
                + "` from this CLI would respawn it on this CLI's checkout: "
                + str(value.get("plugin_source_dir", "<unknown>")))
        if item.get("stale_plugin_version"):
            lines.append("  stale: loaded plugin version differs from CLI version")
        # GUI comparisons use its actual reported package, not a guessed install.
        is_gui = item.get("gui", True)
        reference = (
            "reported plugin source on disk" if item.get("bridge_source_dir")
            else "installed plugin file"
        ) if is_gui else "this CLI's source"
        if item.get("stale_plugin_code"):
            lines.append(f"  stale: loaded plugin code does not match {reference}")
        if item.get("stale_engine"):
            remedy = (
                "reload Binary Ninja plugins or restart Binary Ninja"
                if is_gui else "run `bn session restart "
                + str(item.get("instance_id") or "<id>") + "`"
            )
            lines.append(
                f"  stale: loaded engine code (taint/IL modules) does not match {reference} -- "
                + remedy)
        if item.get("started_at"):
            lines.append(f"  started: {item['started_at']}")
        if item.get("socket_path"):
            lines.append(f"  socket: {item['socket_path']}")
        error = doctor.get("error")
        if error:
            lines.append(f"  error: {error}")
    return "\n".join(lines)


def _operation_row(item: dict[str, Any]) -> tuple[str, list[str]]:
    """One mutation op result as a row, plus the fields it could not read.

    The keys are read under a LOCAL recorder and handed back, because both
    callers need the answer and neither can rely on a boundary: `bn.cli`
    re-exports `_format_operation_result` so tests and scripts can call it
    DIRECTLY, and a direct caller installs no ``@_discloses`` boundary at all --
    so a skew recorded here drained nowhere and a malformed ``requested``
    rendered byte-identically to the field being absent (#619). Same idiom as
    ``_add_mutation_ok`` and the go-rename summary: decide locally, disclose in
    the row, and let the row say WHICH op could not be read, which an aggregate
    note at the end of the card cannot."""
    token = _SKEWED_FIELDS.set([])
    try:
        row = _operation_row_text(item)
        # #1042 review: an op that resolved a name (`data_<hex>`, a data
        # symbol) says how, in the row it describes.
        for note in _resolved_symbol_notes(item):
            row += f"  ({note.removeprefix('note: ')})"
        unreadable = sorted(_SKEWED_FIELDS.get() or ())
    finally:
        _SKEWED_FIELDS.reset(token)
    return row, unreadable


def _format_operation_result(item: dict[str, Any]) -> str:
    """The op row a DIRECT caller gets, disclosure included."""
    row, unreadable = _operation_row(item)
    return f"{row}  {_skew_note(*unreadable)}" if unreadable else row


def _operation_row_text(item: dict[str, Any]) -> str:
    op = item.get("op", "<unknown>")
    if not isinstance(op, str):                    # an unhashable op crashed the `in` test
        op = str(op)
    requested = _field_dict(item, "requested")

    def _get(key: str, default: str = "<unknown>") -> str:
        return item.get(key) or requested.get(key, default)

    if op == "function_create":
        name = item.get("function")
        suffix = f" ({name})" if name else ""
        overlaps = _row_list(item, "overlaps")
        if overlaps:
            # M-03: the verbose row names the host this create landed inside,
            # too. "inside", not "splits": BN truncates the host only at an
            # instruction boundary; elsewhere it leaves the host intact beside
            # the new function (#927 review), and the listing says which.
            suffix += f" -- inside {_overlap_listing(overlaps)}"
        return f"function_create {_get('address')}{suffix}"
    if op == "rename_symbol":
        return f"rename_symbol {_get('kind', 'auto')} {_get('address')} -> {_get('new_name')}"
    if op == "set_comment":
        target = item.get("function") or requested.get("function") or _get("address")
        return f"set_comment {target}"
    if op == "delete_comment":
        target = item.get("function") or requested.get("function") or _get("address")
        return f"delete_comment {target}"
    if op == "set_prototype":
        return f"set_prototype {_get('function')} @ {_get('address')}"
    if op in {"local_rename", "local_retype"}:
        target = item.get("local_id") or item.get("variable") or requested.get("variable", "<unknown>")
        return f"{op} {_get('function')}::{target}"
    if op == "struct_field_set":
        return (
            f"struct_field_set {_get('struct_name')} "
            f"{_get('offset')} {_get('field_name')} {_get('field_type')}"
        )
    if op == "struct_field_rename":
        return (
            f"struct_field_rename {_get('struct_name')} "
            f"{_get('old_name')} -> {_get('new_name')}"
        )
    if op == "struct_field_delete":
        return f"struct_field_delete {_get('struct_name')}::{_get('field_name')}"
    if op == "types_declare":
        # Name the type(s) defined, not a bare count -- "which type?" is the first
        # thing an agent needs. Parser bookkeeping (parsed functions/variables) is
        # internal noise and moves out of the default line.
        declared = _field_dict(item, "defined_types")
        names = [str(name) for name in declared]
        # #825 item 3: name the implicit include root when the declaration
        # came from a file. It is the reason a `#include "sibling.h"`
        # resolved, so a reader chasing a type that resolved to the wrong
        # sibling has the directory in front of them. Absent for an inline
        # declare, so the ordinary row is unchanged.
        root = item.get("include_root")
        suffix = f"  (include root: {root})" if root else ""
        # #890 obs 2: the #778 disclosure was JSON-only, so a text-mode reader
        # of a MIXED declare saw `verified` and was never told the prototype
        # or variable in the same source went unapplied -- the same family as
        # #883 and #887 item 6. The types really were defined, so the row
        # stays a success; it just stops being silent about the rest.
        unapplied = _field_dict(item, "unapplied_prototypes")
        extra = ""
        if unapplied:
            parts = []
            for kind in ("functions", "variables"):
                # Read through the choke point, not a bare isinstance: a
                # `functions` that arrives malformed would otherwise be
                # skipped and render BYTE-IDENTICALLY to a clean declare --
                # telling a reader nothing was unapplied on exactly the
                # payload that said otherwise. #619's boundary discloses it.
                entries = _field_list(unapplied, kind)
                if entries:
                    listed = ", ".join(str(name) for name in entries)
                    parts.append(f"{kind}: {listed}")
            if parts:
                extra = f"  [unapplied -- {'; '.join(parts)}]"
        if names:
            return f"types_declare {', '.join(names)}{suffix}{extra}"
        # No names, so the COUNT is the whole claim -- and it may only be stated
        # when the payload stated it. `item.get("count", 0)` over an UNREADABLE
        # listing printed "types_declare 0 types", which reads as a declare that
        # defined nothing: the fabricated zero #683 discarded a committed rename
        # batch to, one op over. Disclosing it is not enough either, because the
        # count is what a control loop reads and the note is not. So the row
        # REFUSES the claim, exactly as the go-rename view does.
        #
        # Three ways the payload can fail to state it, and the third was still
        # printing the fabricated zero: an unreadable listing, an unreadable
        # count, and NEITHER KEY AT ALL. A readable listing is a measurement
        # even when it is empty -- we looked and defined none -- so that zero
        # stays; an envelope carrying no listing and no count measured nothing,
        # and "0 types" is the exact reading #683 acted on.
        stated = _field_present(item, "count")
        if _field_skewed("defined_types") and not stated:
            return "types_declare <unreadable defined_types>"
        count = _count_field(item, "count")
        if _field_skewed("count"):
            return "types_declare <unreadable count>"
        if not stated and not _field_present(item, "defined_types"):
            return "types_declare <count not stated>"
        return f"types_declare {count} types"
    return _render_fallback_text(item)


_BN_CONVENTION_RE = re.compile(r'__convention\("([^"]+)"\)')


def _clean_prototype(proto: Any) -> str | None:
    """Render BN's prototype readably: ``__convention("cdecl")`` -> ``__cdecl``."""
    if not isinstance(proto, str) or not proto:
        return None
    return _BN_CONVENTION_RE.sub(r"__\1", proto).strip()


def _set_prototype_detail(item: dict[str, Any]) -> list[str]:
    # BOTH reads go through a choke point, not an inline isinstance. An unusable
    # `observed` dropped the prototype line and left the row byte-identical to a
    # row that carried no observation at all -- the renderer's whole subject is
    # that the prototype it SET was verified (#619). The same is true one level
    # in: a well-formed `observed` whose `prototype` is not a string dropped the
    # same line just as silently, which is the leaf under the container this
    # comment already claimed to have closed.
    proto = _clean_prototype(_text_value(_field_dict(item, "observed"), "prototype"))
    return ["  " + proto] if proto else []


def _layout_size(layout: Any) -> str | None:
    """Pull the ``size=0x..`` (or decimal) off a rendered type layout's header."""
    if not isinstance(layout, str) or not layout:
        return None
    match = re.search(r"size=(0x[0-9a-fA-F]+|\d+)", layout.splitlines()[0])
    return match.group(1) if match else None


def _layout_field_count(layout: Any) -> int:
    if not isinstance(layout, str):
        return 0
    return sum(1 for line in layout.splitlines()[1:] if line.strip().startswith("0x"))


def _size_delta(before_layout: Any, after_layout: Any) -> str | None:
    after = _layout_size(after_layout)
    if after is None:
        return None
    before = _layout_size(before_layout)
    if before is None or before == after:
        return f"size {after}"
    try:
        delta = int(after, 0) - int(before, 0)
    except (TypeError, ValueError):
        return f"size {before} -> {after}"
    return f"size {before} -> {after} ({'+' if delta >= 0 else ''}{delta})"


def _layout_field_deltas(layout_diff: Any) -> list[str]:
    """The +/- field lines from a unified layout diff (skips the struct-header and
    @@ hunk lines), so a type change shows just the fields that moved."""
    out: list[str] = []
    for line in (layout_diff or "").splitlines() if isinstance(layout_diff, str) else []:
        if len(line) >= 2 and line[0] in "+-" and line[1:].lstrip().startswith("0x"):
            out.append(f"  {line[0]} {line[1:].strip()}")
    return out


def _types_affected_lines(value: dict[str, Any]) -> list[str]:
    entries = [e for e in (_field_list(value, "affected_types")) if isinstance(e, dict)]
    multi = len(entries) > 1
    out: list[str] = []
    for entry in entries:
        name = entry.get("type_name") or entry.get("name") or "<type>"
        # Only prefix the type name when a batch touched more than one type --
        # for a single type the op-summary header already names it.
        prefix = f"{name}: " if multi else ""
        # All three layout reads go through the text choke point, ONCE each, and
        # the locals are passed on from there. Read raw, every one of them was an
        # inline `isinstance(..., str)` filter inside the layout helpers, and a
        # container-shaped value therefore dropped its clause byte-identically
        # to the key being ABSENT with nothing disclosed: no size line, no
        # field deltas. The unchanged branch was worse than silent -- `after`
        # kept the container (a dict is truthy, so `or ""` never fired) and
        # `after.strip()` was `AttributeError: 'dict' object has no attribute
        # 'strip'`, which cost the WHOLE mutation card where the same entry
        # without `after_layout` rendered cleanly (#619).
        # Read inside a per-ENTRY capture so the third state stays attributable
        # to THIS entry: `_field_skewed` answers for the whole render, and a
        # batch's earlier entry would otherwise decide this one's count. Then
        # re-record, so the card still discloses by name.
        token = _SKEWED_FIELDS.set([])
        try:
            before_layout = _text_value(entry, "before_layout")
            after_layout = _text_value(entry, "after_layout")
            layout_diff = _text_value(entry, "layout_diff")
            unreadable = list(_SKEWED_FIELDS.get() or ())
        finally:
            _SKEWED_FIELDS.reset(token)
        for key in unreadable:
            _record_skew(key)
        if entry.get("changed"):
            before_sz = _layout_size(before_layout)
            after_sz = _layout_size(after_layout)
            deltas = _layout_field_deltas(layout_diff)
            if before_sz is not None and after_sz is not None and before_sz != after_sz:
                out.append(f"  {prefix}{_size_delta(before_layout, after_layout)}")
            elif not deltas:
                # No field/size delta to show (e.g. a decl-only change) -- fall back
                # to the size so the line isn't empty.
                out.append(f"  {prefix}{_size_delta(before_layout, after_layout) or 'changed'}")
            # else: size unchanged but fields moved (e.g. a rename) -- the +/- field
            # lines below carry the change; a 'size 0xNN' line would just be noise.
            out.extend(deltas)
        else:
            after = after_layout or ""
            head = after.splitlines()[0].strip() if after.strip() else f"struct {name}"
            if "after_layout" in unreadable:
                # ONE count contract in this module, not two. A field count
                # derived from a layout nobody could read is #683's fabrication
                # -- "0 fields" is "this type is empty" to a reader -- and the
                # note beside it is not what a control loop reads. The op row
                # prints `<count not stated>` for exactly this class; so does
                # this row. An ABSENT or EMPTY layout is still a measured zero
                # and still says "0 fields".
                out.append(f"  {head}, field count not stated (unreadable layout)")
            else:
                count = _layout_field_count(after)
                out.append(f"  {head}, {count} field{'s' if count != 1 else ''}")
    return out


def _blast_radius_line(value: dict[str, Any]) -> str | None:
    """One line of blast radius for a type op: how many functions reference the
    type and how many actually reflowed, with a few names (reflowed first)."""
    # Through the choke point: a malformed summary dropped this entire line with
    # no note. An empty one yields no line either way (`referenced` is 0), so
    # only the silence changes (#619).
    summary = _field_dict(value, "affected_summary")
    if not summary:
        return None
    # Through the COUNT choke point, and refusing rather than fabricating. Both
    # of `int(source.get(key) or 0)`'s failure modes were live here -- the exact
    # expression `_count_field`'s docstring quotes as the bug it replaces. A
    # string, dict or list `referenced` RAISED, and the CLI degrades that to
    # exit 2 with empty stdout, so a mutation that COMMITTED reported no card at
    # all; a bool silently fabricated "referenced by 1 fn, 2 reflowed" with no
    # note, in the same render where the op row prints `<count not stated>`.
    # One count contract in this module, on every surface that states one.
    token = _SKEWED_FIELDS.set([])
    try:
        referenced = _count_field(summary, "referenced")
        reflowed = _count_field(summary, "reflowed")
        unreadable = sorted(_SKEWED_FIELDS.get() or ())
    finally:
        _SKEWED_FIELDS.reset(token)
    for key in unreadable:
        _record_skew(key)
    if unreadable:
        return ("  blast radius not stated: " + ", ".join(unreadable)
                + " could not be read")
    if referenced <= 0:
        return None
    # A directly-mutated function (set_prototype/rename target, tagged `direct`)
    # is not part of the type's reference set, so keep it out of these names --
    # in a mixed batch it belongs under the direct op's affected block instead.
    affected = [a for a in (_field_list(value, "affected_functions"))
                if isinstance(a, dict) and not a.get("direct")]
    names = [a.get("after_name") or a.get("before_name") for a in affected if a.get("changed")]
    names += [a.get("after_name") or a.get("before_name") for a in affected if not a.get("changed")]
    names = [n for n in names if n]
    line = f"  referenced by {referenced} fn{'s' if referenced != 1 else ''}, {reflowed} reflowed"
    if names[:5]:
        line += ": " + ", ".join(names[:5])
        if referenced > len(names[:5]):
            line += f" (+{referenced - len(names[:5])} more)"
    return line


def _is_type_result(result: Any) -> bool:
    """A type-shape result (type (re)declaration or struct field edit), whose
    blast radius is "functions referencing the type" -- as opposed to a direct op
    (rename/prototype/comment) that targets one specific function."""
    if not isinstance(result, dict):
        return False
    op = str(result.get("op") or "")
    return op == "types_declare" or op.startswith("struct_")


def _format_op_summary(item: dict[str, Any]) -> str:
    # The row's own status/message suffixes go on the ROW, and the disclosure
    # note goes last -- calling `_format_operation_result` here would append the
    # note first and leave ` [verified]` dangling after it.
    summary, unreadable = _operation_row(item)
    if item.get("status"):
        summary += f" [{item['status']}]"
    if item.get("changed") is False and item.get("status") not in (None, "noop"):
        summary += " [no change]"
    if item.get("message"):
        summary += f" ({item['message']})"
    return f"{summary}  {_skew_note(*unreadable)}" if unreadable else summary


def _add_mutation_ok(value: Any) -> Any:
    """Add a top-level ``ok`` boolean to a full mutation/batch result so a uniform
    ``jq '.ok'`` check works across read and mutation commands (#447). ``ok`` is
    the verification-aware success: the bridge-reported ``success`` AND no failed
    op status. Additive -- ``success``/``committed`` are unchanged, and an ``ok``
    the payload already carries is left alone.

    One exception, and it is the whole point of the exception: on an op that
    reports through its OWN counters (``go rename``) the op's compact status
    decides ``ok``, this transform does not re-derive it, and it OVERRIDES an
    ``ok`` already on the payload -- because the compact path overrides it too,
    and the two must not answer differently (#447)."""
    if not isinstance(value, dict):
        return value
    # `go rename` reports through its own counters, and this transform reads
    # only `success` and `results[]` -- which for that op holds the failure
    # rows ALONE. A counter arriving in a shape no count reads out of therefore
    # left `ok: true` HERE while the op's compact status -- the CLI's default
    # since #645 -- refused the identical payload, so a uniform `jq '.ok'`
    # flipped on whether the caller asked for detail: #447's half-parity again,
    # on the one channel `_go_rename_summary` exists to read. The CLI selects
    # between these two transforms on `--verbose`/`--out`/an explicit machine
    # `--format`, so the flip is one flag away on the op whose whole reason for
    # existing is #683.
    #
    # DELEGATED rather than re-derived. A second derivation of this op's `ok`
    # is what drifted in the first place, and it would drift again the next
    # time either side learns a new refusal -- the rows/counter contradiction
    # already exists on one side only.
    #
    # ABOVE the already-has-`ok` short-circuit, and OVERRIDING any `ok` the
    # payload arrived with, because the compact path overrides it too: the
    # summary builder states `ok` unconditionally. Left below the
    # short-circuit, an envelope that carried a stale `ok: true` kept it here
    # and was refused there -- the same flip the delegation exists to close,
    # surviving behind the guard that was supposed to make this transform
    # idempotent. One decider means one on EVERY input (#447/#619/#685).
    if value.get("kind") == "go_rename":
        rest = {key: val for key, val in value.items() if key != "ok"}
        # `ok` does not turn on the retained-import residue list (#1012), so
        # it is not read here; the compact summary still discloses it.
        decided = {key: val for key, val in rest.items() if key != "kept_library_imports"}
        return {"ok": bool(_go_rename_summary(decided)["ok"]), **rest}
    if "ok" in value:
        return value
    # Read inside a capture: this transform runs BEFORE any renderer, so the
    # choke point has no boundary to record into. `ok` is "the bridge reported
    # success AND no op row failed"; with the rows unreadable the second half is
    # not established, so it must not be claimed. Fail safe for the same reason
    # `dirty_after` does: a spurious `ok: false` costs a look, a fabricated
    # `ok: true` closes an agent's control loop on a batch nobody checked (#619).
    token = _SKEWED_FIELDS.set([])
    try:
        results = _row_list(value, "results")
        # INSIDE the capture, not after it. A row whose `status` is unreadable
        # is not a row that passed, and reading it outside the capture put its
        # skew in the default (absent) recorder: `unusable` stayed False and the
        # batch claimed `ok: true` over a row nobody could classify.
        failed = any(_is_failed_status(r) for r in results)
        unusable = bool(_SKEWED_FIELDS.get())
    finally:
        _SKEWED_FIELDS.reset(token)
    return {"ok": bool(value.get("success", True)) and not failed and not unusable,
            **value}


# The unmeasured explanation, in ONE place, with the cause as a hole.
#
# The text renderer has to name the CAUSE too -- `skills/bn/reference/mutating.md`
# quotes its warning line verbatim as documented sample output -- and the
# summary carries no separate key for it, because the key set IS the documented
# #685 contract. So the cause travels in `first_error` and the renderer reads it
# back out by splitting on this same template: the format and the parse come
# from one string, and moving the template moves both.
# `test_the_unmeasured_cause_round_trips_for_every_cause` asserts that.
_UNMEASURED_NOTE = (
    "unmeasured: {cause}, so changed/verified/noop/failed counts could not be "
    "derived (None, not a confirmed 0) and dirty_after defaults to True as a "
    "fail-safe -- do not assume nothing changed"
)
_UNMEASURED_HEAD, _UNMEASURED_TAIL = _UNMEASURED_NOTE.split("{cause}")


def _unmeasured_cause(first_error: Any) -> str:
    """The cause phrase back out of a summary's ``first_error``, or ``""``.

    Empty when the note is absent or malformed rather than guessing: a renderer
    that fabricated a cause would be asserting the one thing it does not know,
    which is exactly what the hardcoded "this op reported no results[] rows"
    warning did once a second cause existed (#619)."""
    text = first_error if isinstance(first_error, str) else ""
    start = text.find(_UNMEASURED_HEAD)
    if start < 0:
        return ""
    rest = text[start + len(_UNMEASURED_HEAD):]
    end = rest.find(_UNMEASURED_TAIL)
    return rest[:end] if end >= 0 else ""


def _build_mutation_summary(
    *,
    measured: bool,
    op_count: int,
    reported_success: bool,
    failure_rows: Sequence[dict[str, Any]],
    failed: int | None,
    changed: int | None,
    verified: int | None,
    noop: int | None,
    committed: bool,
    preview: bool,
    rolled_back: Any,
    message: Any,
    proto_residue: bool = False,
    default_error: str = "mutation failed",
    unmeasured_cause: str = "this op reported no results[] rows",
    unusable: bool = False,
    overlapping_functions: Sequence[dict[str, Any]] = (),
    declared_types: dict[str, Any] | None = None,
    replaced_members: Sequence[dict[str, Any]] = (),
    class_apply_types: dict[str, Any] | None = None,
    kept_library_imports: Sequence[str] = (),
    fallthrough_entries: Sequence[dict[str, Any]] = (),
    preview_skipped: Sequence[dict[str, Any]] = (),
    reverted: int = 0,
    function_deletions: Sequence[dict[str, Any]] = (),
    resolved_symbols: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """The ONE compact-status schema every mutation summary emits (#685).

    The callers differ only in their INPUTS: `_mutation_summary` derives its
    counts from `results[]`, while `go rename` reports through its own `go_*`
    counters. Everything that must not drift between them lives here -- the key
    set, the `ok`/`success` mirroring (#447), the `first_error` fallbacks, the
    `dirty_after` rule and the conditional residue key (#630). This table is
    documented in `skills/bn/reference/mutating.md`: a key change is a contract
    change.
    """
    # `unusable` is the one answer this module gives to "can success be claimed
    # off a payload we could not read". `_add_mutation_ok` already withholds
    # `ok` when `results[]` is unreadable; the compact summary claimed
    # `ok: true` on the same payload, so a uniform `jq '.ok'` -- the entire
    # point of #447 -- FLIPPED depending on whether `--summary` was passed.
    # Merely EMPTY rows are not unusable and both paths still say ok there,
    # which is what keeps this parity rather than a behaviour change (#619).
    success = reported_success and not failed and not unusable
    # The failure explanation, in the one order both ops share: the first failure
    # ROW's own message/status (an `unsupported` early return puts its only
    # explanation in `results[0]["message"]`), then the top-level `message` (a
    # revert that failed AFTER every op verified has no failure row at all), then
    # a per-op default. Gating on `not success` rather than on `failed` is what
    # keeps the last two reachable while `failed` is 0.
    # The explanation goes through the TEXT choke point, not a raw read: a
    # container `message` on a failure row landed in the documented schema's
    # `first_error` as a dict, and the compact renderer printed its Python
    # repr where an agent reads the one key its contract tells it to check.
    # Unreadable therefore means "this row explained nothing" -- the next
    # fallback answers instead -- and the boundary names the field (#619/#685).
    first_error: Any = None
    if not success:
        for row in failure_rows:
            first_error = _text_value(row, "message") or _text_value(row, "status")
            if first_error:
                break
        if first_error is None:
            first_error = message or default_error
    if proto_residue:
        # An unclearable has_user_type override left behind by a reverted
        # proto-set on an AUTO function is behaviorally meaningful residue that a
        # control loop must see even in the compact summary (#630): it means the
        # view is left modified. Prefer the residue-explaining top-level message
        # -- a bare failed-row status ("rollback_failed") does not tell the loop
        # what actually went wrong.
        first_error = message or first_error or (
            "prototype has_user_type override could not be cleared"
        )
    # A revert that did NOT complete leaves an unknown subset of the applied
    # changes LIVE. `skills/bn/reference/mutating.md` states that rule of the
    # ONE compact-status schema, so it belongs HERE and not in one caller:
    # shipped in `_go_rename_summary` alone it was a documented contract the
    # `results[]`-derived sibling did not obey, and a generic PREVIEW whose
    # non-journaled restore fails reaches exactly this state -- and reported a
    # confident plan for it while its own message said the view may be left
    # modified (#693 r2). The predicate is the one `dirty_after` uses below;
    # see its note for why `not committed` is part of it.
    revert_failed = rolled_back is False and not committed
    unmeasured = not measured
    if unmeasured:
        # Review of the first cut of this fix (#684): `dirty_after: None` is
        # FALSY under every truthiness check a control loop actually writes --
        # `jq 'if .dirty_after then'`, `if summary["dirty_after"]:`,
        # `if (!s.dirty_after) close()`. An unmeasured envelope and a confirmed
        # all-noop therefore produced the IDENTICAL "skip save" decision, which
        # made the original fix a no-op on the JSON path. Fail safe instead:
        # the derived counts are unknown (None, not a confident 0) and
        # `dirty_after` defaults to True, so a naive falsy check SAVES. A
        # spurious `bn save` is cheap; a discarded rename batch is the #683 bug
        # this guard exists to catch. Also load `first_error` -- the one
        # summary key an agent contract already tells callers to check -- with
        # the same explanation, layered on top of whatever failure message was
        # already found above.
        unmeasured_explanation = _UNMEASURED_NOTE.format(cause=unmeasured_cause)
        first_error = (f"{first_error} ({unmeasured_explanation})" if first_error
                       else unmeasured_explanation)
    summary = {
        "kind": "mutation_summary",
        # Top-level `ok` mirrors the read-command envelope so a uniform `jq '.ok'`
        # works across reads AND mutations (batch/mutation JSON used only
        # success/committed, so `.ok` read null -- #447).
        "ok": success,
        "success": success,
        "committed": committed,
        "preview": preview,
        # False when `results[]` came back empty on an op that was expected to
        # populate it. The four derived counts below are then UNKNOWN (None, not
        # a confident zero); `op_count` stays 0 (literally true -- zero rows) and
        # `dirty_after` is a deliberate fail-safe True, NOT unknown (#684).
        "measured": not unmeasured,
        "op_count": op_count,
        "changed_count": (None if unmeasured or revert_failed else changed),
        "verified_count": (None if unmeasured else verified),
        "noop_count": (None if unmeasured else noop),
        "failed_count": (None if unmeasured else failed),
        # True/False when a revert was attempted; None when none was needed.
        "rolled_back": (bool(rolled_back) if rolled_back is not None else None),
        "first_error": first_error,
        # The DB is left modified iff a live mutation actually CHANGED state
        # (committed AND something changed -- `committed` is True even for an
        # all-noop mutation, which leaves the DB clean), a failure's revert
        # itself failed, or an unclearable has_user_type override was left
        # behind (#630).
        #
        # The revert test is `rolled_back is False AND not committed`, not
        # `rolled_back is False` alone: #652 made the bridge emit `rolled_back`
        # unconditionally (`restored if (preview or failed) else False`), so the
        # SUCCESS path now carries an explicit False where the key used to be
        # absent. Since `committed` is `(not preview) and (not failed)`, the key
        # is meaningful exactly when `committed` is False -- gating on it is what
        # keeps an all-noop commit (which reverts nothing) from reading dirty.
        #
        # UNMEASURED overrides all of the above to True (not None): see the
        # fail-safe rationale above (#684 review). An agent that never reads
        # `measured` still gets the safe answer from `dirty_after` alone.
        "dirty_after": (True if unmeasured else (
            (committed and bool(changed))
            or revert_failed
            or proto_residue
        )),
    }
    if reverted:
        summary["reverted_count"] = None if unmeasured else reverted
    if proto_residue:
        summary["prototype_user_type_residue"] = True
    if overlapping_functions:
        # M-03: a `function create --allow-overlap` landed inside an existing
        # function (truncating it, or overlapping it -- the row says which).
        # That is the one fact the caller asked to be told
        # about by passing the flag, and it was reported only in the verbose
        # `results[].note` -- the compact status every loop reads said
        # `committed changed=1 verified=1` and nothing else. Conditional like
        # the residue key: an ordinary create must not grow an empty list for
        # every consumer to learn to ignore.
        summary["overlapping_functions"] = list(overlapping_functions)
    if replaced_members:
        # #999 item 4: the members a `struct field set` removed because the new
        # field overlaps them. Overwriting is the default and is fine; the
        # compact status saying only `changed=1 verified=1` while `_unk78`
        # vanished is not. Conditional like the keys above.
        summary["replaced_members"] = list(replaced_members)
    if declared_types:
        # #964: `types declare` is ONE op however many types it declares, so the
        # op counts above said `changed=1 verified=1` for a header of eleven
        # structs and the caller had to `struct show` each one to learn what
        # landed. Conditional like the keys above: only a declare carries it.
        summary["declared_types"] = declared_types
    if class_apply_types:
        # #993 item 3: what `class apply-types` planned beside its ops' counts --
        # the vptr's table type, what happened to the instance struct, and the
        # methods whose `this` it did NOT retype, with why.
        summary["class_apply_types"] = class_apply_types
    if kept_library_imports:
        # #993 review round 2: a rolled-back live declare keeps the library
        # types it imported (Binary Ninja cannot un-import one without
        # refusing to import it again), so the compact status names them.
        summary["kept_library_imports"] = list(kept_library_imports)
    if fallthrough_entries:
        # #997 item 2: a `function create` at an address the previous
        # instruction runs straight into -- may be mid-function. Conditional
        # like the keys above; the row's `note` carries the sentence.
        summary["fallthrough_entries"] = list(fallthrough_entries)
    if function_deletions:
        summary["function_deletions"] = list(function_deletions)
    if preview_skipped:
        # #999 item 5: a --preview that left ops out (a prototype it cannot
        # revert, and the ops that depend on it) previewed only the rest, and
        # the counts above say nothing about the ops it skipped. Conditional
        # like the keys above: a preview that covered every op has none.
        summary["preview_skipped"] = list(preview_skipped)
    if resolved_symbols:
        # #1042 review: how a name an op was given became an address (a
        # rendered `data_<hex>`, a data symbol name), so the compact status says
        # it as `read`/`xrefs` do. Conditional like the keys above.
        summary["resolved_symbols"] = list(resolved_symbols)
    return summary


# How many declared type names the compact summary lists before it truncates;
# the full set stays in the detailed result's `defined_types`.
_DECLARED_TYPE_NAME_CAP = 10


def _kept_library_imports(value: dict[str, Any],
                          results: Sequence[dict[str, Any]]) -> list[str]:
    """Library types left in the view: the envelope's own list, plus a
    declare row's imports when that row did not land -- or any declare row of
    a preview, which imports nothing on purpose, so an import stamped there is
    one BN made and kept."""
    return list(dict.fromkeys(
        [str(name) for name in _field_list(value, "kept_library_imports")] + [
            str(name) for r in results
            if value.get("preview") or r.get("status") not in ("verified", "noop")
            for name in _field_list(r, "imported_from_library")]))


def _declared_types_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """#964: the types a `types_declare` row set actually landed (verified or
    noop rows), counted per TYPE rather than per op, with the names capped, plus
    any base clause the declare could not record (#965), the existing types it
    only referenced and left unchanged, and the empty types it created only
    because a member mentioned an unknown name (#963 / #989 review). None when
    no declare row landed, so every other mutation's summary is unchanged."""
    names: list[str] = []
    unattached: dict[str, Any] = {}
    referenced: list[str] = []
    stubs: list[str] = []
    imported: list[str] = []
    landed = False
    for row in results:
        if row.get("op") != "types_declare" or row.get("status") not in ("verified", "noop"):
            continue
        landed = True
        row_referenced = [str(name) for name in _field_list(row, "referenced_existing_types")]
        row_stubs = [str(name) for name in _field_list(row, "created_by_reference")]
        referenced.extend(row_referenced)
        stubs.extend(row_stubs)
        imported.extend(str(name) for name in _field_list(row, "imported_from_library"))
        # Neither a referenced type nor an empty type created by a bare mention
        # was DECLARED; both are listed on their own lines instead.
        names.extend(str(name) for name in _field_dict(row, "defined_types")
                     if str(name) not in row_referenced and str(name) not in row_stubs)
        unattached.update(_field_dict(row, "unattached_bases"))
    if not landed:
        return None
    unique = list(dict.fromkeys(names))
    out: dict[str, Any] = {
        "count": len(unique),
        "names": unique[:_DECLARED_TYPE_NAME_CAP],
        "truncated": len(unique) > _DECLARED_TYPE_NAME_CAP,
    }
    if unattached:
        out["unattached_bases"] = unattached
    if referenced:
        out["referenced_existing"] = list(dict.fromkeys(referenced))
    if stubs:
        out["created_by_reference"] = list(dict.fromkeys(stubs))
    if imported:
        out["imported_from_library"] = list(dict.fromkeys(imported))
    return out


@_discloses_in_summary
def _mutation_summary(value: Any) -> Any:
    """#408: collapse a (single or batch) mutation result into a compact,
    schema-stable status object for an unattended agent control loop -- did
    anything change, did verification pass, was anything rolled back, what needs
    attention -- without parsing the full results/affected_functions/diff payload.
    The detailed result stays available without --summary.

    Derives the shared builder's inputs from `results[]` (#685)."""
    if not isinstance(value, dict):
        return value
    # Idempotent on its own output, which the CLI no longer requires: `_call`
    # evaluates `spill_status` against the RAW result (#693 item 4), and every
    # other caller here hands this function a fresh bridge payload. The guard
    # stays for a DIRECT double application -- without it the second pass sees no
    # `results` and re-zeroes every count -- and is pinned by
    # `test_mutation_summary_transforms_are_idempotent`.
    if value.get("kind") == "mutation_summary":
        return value
    # Read inside a NESTED capture so this transform can tell an UNREADABLE
    # listing from an empty one, then re-record so the enclosing drain still
    # discloses it by name. `_add_mutation_ok` withholds `ok` on exactly this
    # payload; the compact summary must give the same answer (#447/#619).
    token = _SKEWED_FIELDS.set([])
    try:
        results = _row_list(value, "results")
        # The THIRD state of the row set, asked of the choke point rather than
        # spelled here: a second decider over "was this readable" is the defect
        # this module keeps re-growing, and `_field_skewed` is where that
        # question already lives. Asked INSIDE the capture, so it answers about
        # THIS read and not about some same-named key an outer render recorded.
        rows_unreadable = _field_skewed("results")
        # The ROW STATUSES are classified inside the capture too, for exactly the
        # reason the listing is. Read outside it, an unreadable `status` still
        # DISCLOSED -- the enclosing summary drain caught it -- but it never
        # reached `unusable`, so this transform answered `ok: true` on the same
        # payload `_add_mutation_ok` refuses, and a uniform `jq '.ok'` FLIPPED
        # depending on whether `--summary` was passed. Half a parity is not a
        # parity: a row nobody could classify is not a row that passed, on both
        # derivations or on neither (#447/#619).
        failed = [r for r in results if _is_failed_status(r)]
        unreadable = list(_SKEWED_FIELDS.get() or ())
    finally:
        _SKEWED_FIELDS.reset(token)
    for key in unreadable:
        _record_skew(key)
    verified = sum(1 for r in results if r.get("status") == "verified")
    noop = sum(1 for r in results if r.get("status") == "noop")
    # #684: every genuine `mutation_engine` op populates at least one `results[]`
    # row per requested operation -- `_mutation()` refuses an empty operation list
    # outright -- so an op that reaches this GENERIC summary (no registered
    # `summary_transform`) with an EMPTY `results[]` is never reporting a real
    # zero-change measurement. It means the op reports through its OWN counters
    # instead (the shape `_go_rename_summary` exists to handle) and forgot to
    # register that escape hatch. A genuine zero-change result (e.g. a rename that
    # matched the current name already) still comes through as a `noop` STATUS ROW
    # inside a non-empty `results[]` -- it stays measured and distinct from the
    # unmeasured case the builder fails safe on.
    #
    # An unreadable ROW SET is unmeasured for the same reason an empty one is,
    # and at EVERY granularity it can be unreadable at: `results` arriving as
    # the wrong FIELD already landed here (the choke point hands back an empty
    # list), while a list one ELEMENT of which is not a row, or a row whose
    # STATUS nobody could read, used to leave the four derived counts stated
    # off what survived -- `failed_count: 0` over a batch carrying a row that
    # could not be classified, which is the fabricated zero the builder's
    # fail-safe exists to stop, with `dirty_after` falling to False beside it.
    # `ok` alone is not enough: a loop that branches on `dirty_after` or reads
    # `failed_count` never looks at it.
    #
    # Derived from the whole capture rather than from the row-set read alone,
    # because the sibling caller of the one builder derives it that way
    # (`_go_rename_summary`: `measured = not unreadable and ...`) and the two
    # answering `measured` differently for the same defect is the same drift
    # #685 exists to close, one key over from `ok` (#619/#685).
    unmeasured = not results or bool(unreadable)
    return _build_mutation_summary(
        measured=not unmeasured,
        # The rows this summary could READ, which is why it stays an int while
        # the four derived counts go unknown: it is a literal count of what
        # reached the classifier, not a claim about how many ops the batch
        # requested. When the summary is unmeasured that distinction matters
        # and the warning beside it names the CAUSE -- no rows, an unreadable
        # row set, an unclassifiable status -- without asserting any size for
        # the batch, because nothing here measured one.
        op_count=len(results),
        reported_success=bool(value.get("success", True)),
        failure_rows=failed,
        failed=len(failed),
        # An irreversible attempt remains changed/possibly changed even when
        # verification failed. Never let its failure status imply a clean DB.
        changed=verified + sum(
            row.get("irreversible_change") is True
            for row in failed
        ),
        verified=verified,
        noop=noop,
        reverted=sum(1 for r in results if r.get("status") == "reverted"),
        committed=bool(value.get("committed", False)),
        preview=bool(value.get("preview", False)),
        rolled_back=value.get("rolled_back"),
        # Through the text choke point for the same reason the failure row's
        # message is: this value IS the documented `first_error` on the
        # no-failure-row path, and a container there printed as a repr.
        message=_text_value(value, "message"),
        proto_residue=bool(value.get("prototype_user_type_residue")),
        unusable=bool(unreadable),
        # The public reference quotes the no-rows phrase verbatim as the
        # meaning "this op reports through its own counters instead", so an
        # unreadable ROW must not borrow it: a reader sent to look for a
        # missing `results[]` would find one, populated, and stop.
        unmeasured_cause=("this op's results[] could not be read"
                          if rows_unreadable
                          else "an op row's status could not be read" if unreadable
                          else "this op reported no results[] rows"),
        # M-03: the per-row `overlaps` a `function_create` carries after a
        # deliberate `--allow-overlap` split, collected across the batch so a
        # loop reading only the compact status still learns WHICH function
        # was cut. A reverted row's overlap is not a live split -- but a
        # `rollback_failed` one's is (#927 review): the created function, and
        # the cut it made, are still in the view when its revert failed.
        overlapping_functions=[
            o for r in results if r.get("status") in ("verified", "rollback_failed")
            for o in _row_list(r, "overlaps")
        ],
        declared_types=_declared_types_summary(results),
        # #999 item 4: every member a landed `struct field set` removed (a
        # preview's rows are `verified` too, so a preview names them first).
        replaced_members=[
            {"struct_name": r.get("struct_name"), **m}
            for r in results if r.get("op") == "struct_field_set"
            and r.get("status") in ("verified", "rollback_failed")
            for m in _row_list(r, "replaced_members")
        ],
        class_apply_types=(_field_dict(value, "class_apply_types")
                           if _field_declared(value, "class_apply_types") else None),
        kept_library_imports=_kept_library_imports(value, results),
        fallthrough_entries=[
            {"address": _text_value(r, "address") or "<unknown>",
             "fallthrough_from": _text_value(r, "fallthrough_from")}
            for r in results if r.get("status") in ("verified", "rollback_failed")
            and _text_value(r, "fallthrough_from")
        ],
        function_deletions=[
            {"address": _text_value(row, "address"),
             "message": _text_value(row, "message"),
             "observed": _field_dict(row, "observed")}
            for row in results if row.get("op") == "function_delete"
        ],
        preview_skipped=[row for row in _row_list(value, "preview_skipped")
                         if isinstance(row, dict)],
        resolved_symbols=[_field_dict(r, "resolved_symbol") for r in results
                          if _field_dict(r, "resolved_symbol")],
    )


# `go rename`'s own counters -- the ONE list, and the read loop below iterates
# it, so another counter cannot be read outside the capture that decides
# whether this summary was measured at all. A tuple maintained BESIDE the reads
# would be a second declaration to drift; this one IS the reads.
_GO_RENAME_COUNTERS = (
    "go_renamed_candidates",
    "go_committed_count",
    "go_verified_count",
    "go_failed_count",
    "skipped_user_named",
    "skipped_already_named",
    "skipped_interior_pc",
    "skipped_changed_during_apply",
)


@_discloses_in_summary
def _go_rename_summary(value: Any) -> Any:
    """Compact status for `go rename`, which reports through its OWN counters.

    `_mutation_summary` derives every count from `results[]`. For this op that
    array holds only the FAILURE rows (bridge `"results": failed_rows`), while
    the work done is reported via `go_renamed_candidates` / `go_verified_count`
    / `go_committed_count` / `go_failed_count` / `skipped_user_named`. Running it
    through the generic summary therefore rendered a run that renamed 1783
    functions as `changed=0 ... dirty_after=False`, and a caller reading that
    closes without saving and silently discards every recovered name.

    Derives the shared builder's inputs from those counters (#685), so the
    compact SCHEMA -- and with it the `first_error` and `dirty_after` rules --
    has exactly one definition.
    """
    if not isinstance(value, dict) or value.get("kind") != "go_rename":
        return _mutation_summary(value)
    committed = bool(value.get("committed", False))
    preview = bool(value.get("preview", False))
    # EVERY counter this summary derives a decision key from, read in ONE place
    # so "which counters feed the decision" and "which counters were readable"
    # cannot become two answers that drift apart. `measured` is DERIVED from
    # those reads; asserting it True was a live defect, because `_count_field`
    # answers 0 for a counter it could not read and 0 is this op's
    # "nothing happened, do not save" verdict (#619/#683).
    #
    # Read inside a NESTED capture and re-recorded afterwards: the enclosing
    # `@_discloses_in_summary` still discloses each unreadable counter by name,
    # and the answer here does not depend on a boundary being installed.
    token = _SKEWED_FIELDS.set([])
    try:
        counters = {key: _count_field(value, key) for key in _GO_RENAME_COUNTERS}
        # The failure ROWS are read inside the capture too. Read in the
        # builder's argument list -- after the reset -- an unreadable
        # `results[]` still DISCLOSED through the enclosing summary drain but
        # never reached `unusable`, so this op's compact status claimed
        # `ok: true` on the payload `_add_mutation_ok` refuses. The compact path
        # is the DEFAULT for `go rename`, so `jq '.ok'` flipped on whether the
        # caller asked for detail -- the same half-parity #447 forbids, on the
        # second caller of the one builder (#619/#685).
        failure_rows = _row_list(value, "results")
        # And the row STATUSES are classified here, which closing the list
        # granularity alone still left out. `ok` and `failed_count` came off
        # `go_failed_count` ALONE, so a row that NAMES a failure -- or one whose
        # status nobody could read -- beside a counter saying zero produced
        # `ok: true, failed_count: 0, first_error: null` with no disclosure,
        # while `_add_mutation_ok` classifies those same rows and refuses. The
        # compact path is this op's DEFAULT, so `jq '.ok'` flipped on the detail
        # flag again, one granularity in. Both of `_add_mutation_ok`'s
        # derivations now happen here: the unreadable status records its own
        # skew inside this capture, and a readable failure row is counted below.
        row_failures = [r for r in failure_rows if _is_failed_status(r)]
        unreadable = list(_SKEWED_FIELDS.get() or ())
    finally:
        _SKEWED_FIELDS.reset(token)
    for key in unreadable:
        _record_skew(key)
    candidates = counters["go_renamed_candidates"]
    committed_count = counters["go_committed_count"]
    verified = counters["go_verified_count"]
    failed = counters["go_failed_count"]
    skipped = counters["skipped_user_named"]
    rolled_back = value.get("rolled_back")
    reported_success = bool(value.get("success", True))
    # The rows and the counter answer the SAME question on this op, and the
    # bridge builds them from ONE list: `"results": failed_rows` beside
    # `"go_failed_count": len(failed_rows)`. So they may not disagree in
    # EITHER direction, and refusing is the only answer available here --
    # inventing a count from whichever side looks more trustworthy would be
    # the mirror fabrication.
    #
    # The earlier cut refused only `rows > counter` and excused the other
    # direction as a CAPPED failure listing. The payload is not capped: only
    # the `--verbose` text view's display is (`_render_go_rename_text` prints
    # 50 rows and then "... and N more"), and the failure count it states
    # beside them is the full row count. Believing the larger counter
    # therefore let that view and this compact summary state DIFFERENT failure
    # counts for one payload while both read `measured` -- the drift between
    # an op's two views that #685 exists to close, one key over from `ok`.
    rows_contradict = len(row_failures) != failed
    # Did this run SUCCEED, by the builder's own rule (`reported_success and not
    # failed and not unusable`)? Asked here as well because the count ladder
    # below turns on it, and a ladder that decided from `value["success"]` alone
    # would call a run with a failure row beside it clean -- while `ok` on the
    # same payload reports it failed. One decider, one answer (#619/#685).
    run_ok = (reported_success and not failed
              and not unreadable and not rows_contradict)

    # `changed` is what is LIVE in the view when the call returns, never the plan:
    #   committed      -> what actually landed;
    #   preview, ok    -> what WOULD land, i.e. the rows that verified (NOT the
    #                     candidate count, which over-reports every candidate the
    #                     apply skipped because it changed underneath us);
    #   revert FAILED  -> UNKNOWN, decided by the SHARED builder rather than
    #                     here: stating the rule in this caller alone left the
    #                     `results[]`-derived sibling reporting a confident
    #                     integer for the identical live state, while
    #                     `mutating.md` states it of the one compact-status
    #                     schema (#693 item 1 / r2). Whatever this ladder
    #                     computes for that state, `_build_mutation_summary`
    #                     overrides it to `None` beside the fail-safe
    #                     `dirty_after: true` it already sets; `measured` stays
    #                     True, because the counters DID read -- what is
    #                     unknown is the live delta, not the measurement;
    #   otherwise      -> nothing landed. A live run that failed and WAS
    #                     reverted, or a PREVIEW that failed: the op is
    #                     all-or-nothing, so running the same state live commits
    #                     zero and the rows that verified before the failure are
    #                     not "what would land" either (#693 item 2).
    # Reporting `candidates` OR `verified` in those last two cases is the mirror
    # image of the bug this function exists to fix, and `_render_go_rename_text`
    # already refuses to claim "N renamed" for rows that passed readback before a
    # revert.
    # The counter `changed` is READ FROM is this summary's measurement source,
    # and the third state matters here exactly as it does for a container:
    # ABSENT means the op claimed nothing, so there is nothing to report
    # against. `_count_field` answers 0 for an absent key, which on this op is
    # the "nothing changed, do not save" verdict -- so a partial or
    # version-skewed envelope with the counters MISSING produced the decision
    # keys of a genuine all-noop commit, reaching #683's harm by absence
    # instead of by wrong shape. `_mutation_summary` already calls its own
    # missing measurement source unmeasured; both callers of the one builder
    # must answer that the same way (#619/#685).
    if committed:
        changed = committed_count
        source = "go_committed_count"
    elif preview:
        # #693 item 2 changed the VALUE a failed preview reports (0 -- the op
        # is all-or-nothing, so a live run of that state commits zero), and it
        # must not also change what this rung MEASURES. `go_verified_count`
        # stays the source either way, because the summary still STATES it as
        # `verified_count` and the detail view still prints it: letting a
        # failed preview fall through to the sourceless rung below made an
        # envelope that omits the counter report a fabricated
        # `verified_count: 0` beside `measured: true`, switching off the #684
        # fail-safe that exists for exactly that version-skewed envelope
        # (#693 r2).
        changed = verified if run_ok else 0
        source = "go_verified_count"
    elif rolled_back is False:
        # A revert that did NOT complete. `changed` is 0 here only nominally --
        # the shared builder overrides it to `None`, because an unknown subset
        # of the renames is live -- so the counts this summary DOES state are
        # the only numbers a remediation pass has, and `_count_field` answers 0
        # for an absent key. A fabricated `verified_count: 0` is at its worst
        # in this cell: it sits beside `changed_count: null` and disagrees with
        # the detail view, which falls back to `candidates - failure rows` and
        # printed a DIFFERENT number for the same payload (#693 r4). So the
        # counter is required here even though the revert, not a counter,
        # established `changed`.
        changed = 0
        source = "go_verified_count"
    else:
        # A live run that WAS reverted: nothing landed, and that is established
        # by the revert rather than by a counter, so there is no measurement
        # source to require -- pinned by
        # `test_a_go_rename_summary_with_no_counters_is_not_a_measured_noop`.
        changed = 0
        source = None
    measured = (not unreadable and not rows_contradict
                and (source is None or _field_present(value, source)))

    # `measured` covers the counter `changed` is read from. The summary STATES
    # two more, and on the SOURCELESS rung nothing else gates them: a revert
    # that completed establishes what LANDED, never how many rows verified
    # before the failure, so an envelope omitting `go_verified_count` there
    # reported `verified_count: 0` beside `measured: true` -- while the detail
    # view of the SAME payload derived `candidates - failure rows` and printed
    # a different, non-zero figure. A count the envelope never STATED is not a
    # zero, on any rung: `_count_field` answers 0 for an absent key and 0 on
    # this op is the "nothing happened, do not save" verdict #683 discarded a
    # rename batch to (#693 r6).
    #
    # `failed` is deliberately not in this rule. The failure ROWS answer the
    # same question, `rows_contradict` above refuses when the two disagree,
    # and an empty `results[]` beside an absent counter is a zero the rows
    # established -- withholding it would refuse a count this payload does
    # support, which is the mirror of the fabrication.
    stated_verified = (verified if _field_present(value, "go_verified_count")
                       else None)
    stated_noop = (skipped if _field_present(value, "skipped_user_named")
                   else None)

    # The failure explanation (a failure row's message/status, then the top-level
    # `message`) and `dirty_after` come from the shared builder: gating on
    # `not success`, not on `failed`, is what keeps a revert that failed AFTER
    # every rename verified -- zero failure rows, message only -- from reporting
    # failed=0 with no error while the view sits partially renamed.
    summary = _build_mutation_summary(
        # This op measures through its own counters rather than through
        # `results[]` -- but "measures through" is not "measured": a counter
        # that arrived in a shape no count reads out of leaves the derived
        # counts exactly as unknown as an empty `results[]` does, and the
        # builder's fail-safe (counts None, dirty_after True) is what stops a
        # fabricated 0 from rendering the decision keys of a genuine all-noop
        # commit. Hardcoding True here made that fail-safe unreachable from the
        # one op whose whole reason for existing is #683.
        measured=measured,
        unusable=bool(unreadable) or rows_contradict,
        # Named precisely, because this phrase is what the compact TEXT prints
        # and what `_unmeasured_cause` reads back out: saying "counters" for an
        # unreadable ROW sends a reader to the wrong field.
        unmeasured_cause=(
            "this op's own counters could not be read"
            if any(key in _GO_RENAME_COUNTERS for key in unreadable)
            else "this op's failure rows could not be read" if unreadable
            else "this op's failure rows contradict its own counters"
            if rows_contradict
            else "this op reported none of its own counters"),
        # NOT disjoint sets: the wire `skipped_user_named` FOLDS apply-time
        # "changed underneath us" skips in (bridge: skipped_total =
        # skipped_user_named + skipped_during_apply) while those same rows stay
        # inside go_renamed_candidates. Already-named and interior-PC rows
        # are scan-only skips, not operations; disclose them separately.
        op_count=candidates + skipped
                 - counters["skipped_changed_during_apply"],
        reported_success=reported_success,
        # `results[]` holds only the FAILURE rows for this op.
        failure_rows=failure_rows,
        failed=failed,
        changed=changed,
        verified=stated_verified,
        # User-named skips retain the existing operation/noop population.
        noop=stated_noop,
        committed=committed,
        preview=preview,
        rolled_back=rolled_back,
        message=_text_value(value, "message"),
        default_error="go rename failed",
        # #1012: the same retained-import list the generic summary carries.
        kept_library_imports=_kept_library_imports(value, failure_rows),
    )
    # Preserve operation-count semantics while exposing the scan buckets.
    # The user-named wire counter includes apply-time skips; its overlap is
    # explicit here, just as it is in the detailed producer result.
    summary["go_rename"] = {
        name: (None if source in unreadable
               or (source in {"go_renamed_candidates", "skipped_user_named"}
                   and not _field_present(value, source))
               else counters[source])
        for name, source in (
            ("candidates", "go_renamed_candidates"),
            ("skipped_user_named", "skipped_user_named"),
            ("skipped_already_named", "skipped_already_named"),
            ("skipped_interior_pc", "skipped_interior_pc"),
            ("skipped_changed_during_apply", "skipped_changed_during_apply"),
        )
    }
    return summary


@_discloses_in_summary
def _project_finding_summary(value: Any) -> dict[str, Any]:
    """An append receipt measures a persisted finding, not its claim's truth."""
    with disclosure_boundary() as unreadable:
        row = _as_dict(value)
        action = _field_dict(row, "action")
        identity = _text_value(row, "id")
        integrity = _text_value(row, "integrity")
        project = _text_value(row, "project_id")
        revision = _nonnegative_count(row, "revision")
        claim_revision = _nonnegative_count(row, "claim_revision")
        schema = _nonnegative_count(row, "schema_version")
        kind = _text_value(action, "kind")
        actor = _text_value(action, "actor")
        timestamp = _text_value(action, "timestamp")
        status = _text_value(row, "status")
        message = _text_value(row, "message")
    for key in unreadable:
        _record_skew(key)
    failed = status in FAILED_MUTATION_STATUSES
    receipt = (not unreadable and schema == 1 and bool(project)
               and bool(re.fullmatch(r"F-[0-9a-f]{32}", identity or ""))
               and bool(re.fullmatch(r"[0-9a-f]{64}", integrity or ""))
               and 0 < claim_revision <= revision
               and kind in ("add", "update", "review") and bool(actor) and bool(timestamp))
    summary = _build_mutation_summary(
        measured=receipt,
        unusable=not receipt,
        unmeasured_cause="this finding's append receipt could not be read",
        op_count=1 if receipt else 0,
        reported_success=receipt and not failed,
        failure_rows=[row] if failed else [],
        failed=1 if failed else 0,
        changed=1 if receipt and not failed else 0,
        verified=1 if receipt and not failed else 0,
        noop=0,
        committed=receipt and not failed,
        preview=False,
        rolled_back=None,
        message=message,
        default_error="finding append failed",
    )
    if receipt and not failed:
        # The append was read back from project storage. There is no unsaved
        # BinaryView mutation for `bn save` to persist.
        summary["dirty_after"] = False
        summary["project_finding"] = {"id": identity, "revision": revision}
    elif not receipt:
        summary["op_count"] = None
    return summary


@_discloses_in_summary
def _project_link_summary(value: Any) -> Any:
    """Classify link writes from measured counters, never from fabricated zeroes."""
    if not isinstance(value, dict):
        return _mutation_summary(value)
    with disclosure_boundary() as unreadable:
        counts = {}
        for key in ("linked", "relinked", "rebound", "already_linked"):
            count = _nonnegative_count(value, key)
            counts[key] = (count if _field_present(value, key)
                           and not _field_skewed(key) else None)
        unresolved = _row_list(value, "unresolved")
        unresolved_readable = (_field_present(value, "unresolved")
                               and not _field_skewed("unresolved"))
        libraries = _row_list(value, "libraries")
        ambiguous = _field_list(value, "ambiguous_libraries")
        status = _text_value(value, "status")
        preview_flag = _flag_field(value, "preview")
        dry_run = _flag_field(value, "dry_run")
        success_flag = _flag_field(value, "success")
        committed_flag = _flag_field(value, "committed")
        measured_flag = _flag_field(value, "measured")
        rolled_back = _flag_field(value, "rolled_back")
        message = _project_link_message(value)
    for key in unreadable:
        _record_skew(key)
    failed_status = status in FAILED_MUTATION_STATUSES
    status_known = failed_status or status in ("verified", "noop")
    preview = preview_flag is True or dry_run is True
    reported_success = success_flag is not False and not failed_status
    committed = (committed_flag if committed_flag is not None
                 else not preview and reported_success)
    changed = sum(counts[key] or 0 for key in ("linked", "relinked", "rebound"))
    already = counts["already_linked"] or 0
    measured = (not unreadable and status_known and measured_flag is not False
                and all(count is not None for count in counts.values())
                and unresolved_readable)
    failure_rows = ([{"status": status, "message": message}] if failed_status else [])
    summary = _build_mutation_summary(
        measured=measured,
        unusable=bool(unreadable) or not status_known,
        unmeasured_cause=(
            "this op's own counters or flags could not be read" if unreadable
            else f"this op reported an unknown status {status!r}" if not status_known
            else "this op did not verify its planned writes" if measured_flag is False
            else "this op reported no counters"),
        # Unresolved imports have no provider and no attempted mutation. They
        # remain visible below, but cannot inflate the operation count beyond
        # its changed/noop/failed outcomes.
        op_count=changed + already,
        reported_success=reported_success,
        failure_rows=failure_rows,
        failed=1 if failed_status else 0,
        changed=changed,
        verified=changed if not failed_status else 0,
        noop=already,
        committed=committed,
        preview=preview,
        rolled_back=rolled_back,
        message=message,
        default_error="project link failed",
    )
    if not measured:
        summary["op_count"] = None
    # Link writes are not rolled back after a readback failure.
    if failed_status and not preview and changed:
        summary["dirty_after"] = True
    summary["project_link"] = {
        "status": status,
        **counts,
        "libraries": libraries,
        "unresolved": unresolved if unresolved_readable else None,
        "ambiguous_libraries": ambiguous,
    }
    return summary



@_discloses
def _render_mutation_summary_text(value: Any, *,
                                  save_command: Callable[[], str] | None = None) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    # This word is the ONLY place the compact TEXT carries `rolled_back` (the
    # JSON carries the key itself), so a revert that did NOT complete has to be
    # visible in it: calling such a run "preview" reads as "applied and cleanly
    # reverted" while an unknown subset of the renames is still live (#693 item
    # 1). `preview` stays in the word for that state, so the two facts travel
    # together instead of one replacing the other.
    if value.get("committed"):
        state = "committed"
    elif value.get("rolled_back") is False:
        state = "rollback failed (preview)" if value.get("preview") else "rollback failed"
    elif value.get("preview"):
        state = "preview"
    elif value.get("rolled_back"):
        state = "rolled back"
    else:
        state = "ok" if value.get("success") else "FAILED"
    parts = [
        f"mutation: {state}",
        f"changed={value.get('changed_count', 0)}",
        f"verified={value.get('verified_count', 0)}",
        f"noop={value.get('noop_count', 0)}",
        f"failed={value.get('failed_count', 0)}",
        f"dirty_after={value.get('dirty_after')}",
    ]
    if _field_declared(value, "reverted_count"):
        parts.append(f"reverted={_stated_count(value, 'reverted_count')}")
    # M-03: the split a `function create --allow-overlap` made is reported HERE,
    # on the line every loop reads, not only in the verbose row note. Count on
    # the line, hosts on the next, so the line stays grep-stable.
    overlaps = _overlap_rows(value)
    if overlaps:
        parts.append(f"overlaps={len(overlaps)}")
    replaced = _row_list(value, "replaced_members")
    if replaced:
        parts.append(f"replaced={len(replaced)}")
    line = "  ".join(parts)
    if overlaps:
        line += "\noverlapping_functions: " + _overlap_listing(overlaps)
    if replaced:
        line += "\nreplaced: " + ", ".join(
            f"{_text_value(m, 'struct_name') or '<unknown>'}::{_text_value(m, 'field_name') or '<unnamed>'} "
            f"({_text_value(m, 'field_type') or '<unknown>'} @{_text_value(m, 'offset') or '<unknown>'})"
            for m in replaced)
    if _field_declared(value, "declared_types"):
        declared = _field_dict(value, "declared_types")
        names = [str(name) for name in _field_list(declared, "names")]
        count = declared.get("count")
        hidden = count - len(names) if isinstance(count, int) and count > len(names) else 0
        shown = ", ".join(names) + (f", +{hidden} more" if hidden else "")
        kept = [str(name) for name in _field_list(declared, "referenced_existing")]
        stubs = [str(name) for name in _field_list(declared, "created_by_reference")]
        # A declare that only referenced existing types declared nothing; its
        # `referenced` line says all there is, so no "types: 0 declared".
        if not (count == 0 and not names and (kept or stubs)):
            line += f"\ntypes: {_fmt_count(count).strip()} declared" + (f" ({shown})" if shown else "")
        bases = _field_dict(declared, "unattached_bases")
        if bases:
            line += "\nbases not recorded: " + "; ".join(f"{name}: {why}" for name, why in bases.items())
        if kept:
            line += "\nreferenced, left unchanged: " + ", ".join(kept)
        if stubs:
            line += ("\ncreated empty (only mentioned, never defined -- check the spelling): "
                     + ", ".join(stubs))
        imported = [str(name) for name in _field_list(declared, "imported_from_library")]
        if imported:
            line += "\nimported from a type library: " + ", ".join(imported)
    kept = [str(name) for name in _field_list(value, "kept_library_imports")]
    if kept:
        line += "\nkept library imports (a rollback cannot remove them): " + ", ".join(kept)
    if _field_declared(value, "class_apply_types"):
        plan = _field_dict(value, "class_apply_types")
        action = _text_value(plan, "instance_struct") or "<unknown>"
        size_note = ""
        if action == "declared":
            size = _text_value(plan, "size")
            size_note = f" (size {size})" if size else " (size unknown: only the vptr is declared)"
        elif _field_declared(plan, "vptr_member_before"):
            before = _field_dict(plan, "vptr_member_before")
            size_note = (f" (was {_text_value(before, 'field_type') or '<unknown>'} "
                         f"{_text_value(before, 'field_name') or '<unnamed>'})")
        line += (f"\nclass: {_text_value(plan, 'class') or '<unknown>'}  "
                 f"vptr: struct `{_text_value(plan, 'vtable_type') or '<unknown>'}`*  "
                 f"instance struct: {action}{size_note}")
        # #993 review: count what each retype's own row says happened, not the
        # plan: `verified` retyped, `noop` already had the type, anything else
        # (a rolled-back run's `reverted`) did not land.
        methods = _row_list(plan, "retyped_methods")
        statuses = [_text_value(m, "status") for m in methods]
        retyped, already = statuses.count("verified"), statuses.count("noop")
        line += f"\nthis retyped: {retyped} method(s)"
        if already:
            line += f", already typed: {already}"
        if len(methods) - retyped - already:
            line += f", not applied: {len(methods) - retyped - already}"
        # #1049: skips are counted by reason, not listed -- a stripped class
        # can skip dozens -- and the JSON keeps every row with its `check`.
        skipped = _row_list(plan, "skipped_methods")
        if skipped:
            reasons: dict[str, int] = {}
            for m in skipped:
                reason = _text_value(m, "reason") or "unknown reason"
                reasons[reason] = reasons.get(reason, 0) + 1
            line += (f"\nskipped: {len(skipped)} method(s) -- "
                     + "; ".join(f"{n} {reason}" for reason, n in reasons.items())
                     + " (`--format json` lists each)")
            check = next((_text_value(m, "check") for m in skipped if _text_value(m, "check")), None)
            if check:
                line += (f"\nbefore typing a skipped method's parameters by hand, read its "
                         f"prototype: `{check}` (each row carries its own `check`)")
    for entry in _row_list(value, "fallthrough_entries"):
        line += (f"\nwarning: {_text_value(entry, 'address') or '<unknown>'}: preceding word "
                 f"decodes as a fall-through instruction at {_text_value(entry, 'fallthrough_from') or '<unknown>'}; "
                 "may be mid-function")
    for deletion in _row_list(value, "function_deletions"):
        line += (f"\nfunction delete {_text_value(deletion, 'address')}: "
                 f"{_text_value(deletion, 'message')}")
    if _field_declared(value, "go_rename"):
        go = _field_dict(value, "go_rename")
        line += "\ngo rename: " + "  ".join(
            f"{key}={_fmt_count(go.get(key))}" for key in (
                "candidates", "skipped_user_named", "skipped_already_named",
                "skipped_interior_pc", "skipped_changed_during_apply",
            )
        )
    if _field_declared(value, "project_link"):
        line += "\n" + "\n".join(_project_link_lines(_field_dict(value, "project_link")))
    if _field_declared(value, "project_finding"):
        finding = _field_dict(value, "project_finding")
        line += (f"\nfinding: {_escape_control_chars(_text_value(finding, 'id') or '<unknown>')} "
                 f"r{_project_count_text(finding, 'revision')}")
    if _field_declared(value, "preview_skipped"):
        # #999 item 5: one line per op the preview left out, so the line above
        # is never read as covering the whole batch.
        for row in _field_list(value, "preview_skipped"):
            if not isinstance(row, dict):
                continue
            reason = _text_value(row, "reason") or ""
            reason = reason.removeprefix("not previewed: ")
            line += (f"\nnot previewed: op {row.get('index')} {_text_value(row, 'op') or '?'}"
                     + (f" -- {reason}" if reason else ""))
    if value.get("measured") is False:
        # #684 review: `dirty_after` is no longer "UNKNOWN" here -- it is a
        # fail-safe True (see _mutation_summary) precisely so a naive
        # `if not dirty_after` consumer still saves. Only the derived counts
        # are genuinely unknown (None above, not a confirmed zero-change).
        # Advise INSPECTION, not a re-run: this mutation already committed (or
        # attempted to), so running it again is a different execution that
        # cannot recover what the first one did, and duplicates state for a
        # non-idempotent op.
        # It NAMES the cause, and does not assert it: there is more than one
        # way to be unmeasured (no `results[]` rows; an op's own counters
        # arriving in a shape no count reads out of; that op reporting none of
        # them at all), so the one place that knows puts the cause in
        # `first_error` and this reads it back through the shared template.
        # Hardcoding "this op reported no results[] rows" printed the WRONG
        # cause the moment a second one existed, and dropping the clause
        # entirely broke the sample output the public reference quotes
        # verbatim -- for the documented cause this line is byte-identical to
        # it again.
        # Through the choke point. Read raw, an unreadable `first_error` dropped
        # the CAUSE clause silently: the warning came out byte-identical to one
        # carrying no cause at all, on the one line whose whole job is to say
        # why the counts are unknown (#619).
        cause = _unmeasured_cause(_text_value(value, "first_error"))
        line += ("\nwarning: unmeasured -- "
                 + (f"{_escape_control_chars(cause)}; " if cause else "")
                 + "the changed/verified/noop/failed counts above are UNKNOWN. "
                 "dirty_after is reported True as a fail-safe, not confirmed. "
                 "Do not assume nothing changed: read the view back (e.g. "
                 "`bn target info` or a targeted readback) and `bn save` "
                 "before closing.")
    if value.get("first_error"):
        line += f"\nfirst_error: {_escape_control_chars(value['first_error'])}"
    # #1042 review: the same `note: resolved …` lines `read`/`xrefs` print.
    for note in _resolved_symbol_notes(value):
        line += f"\n{note}"
    if (save_command is not None and value.get("committed") is True
            and value.get("dirty_after") is True):
        # #1036 item 5: a committed change left the target dirty, so saving
        # is the next step; the command is routed like the mutation was. It
        # claims nothing about the outcome: the save's own gates (open-target
        # collision, cache fallback) decide, and its output says why and what
        # to do (predicting them failed review round 3 in both directions).
        line += (f"\nnext: `{save_command()}` to persist it; if it is refused, "
                 "its output says why and what to do")
    return line


def _overlap_rows(source: Any) -> list[dict[str, Any]]:
    """The `overlapping_functions` a compact summary carries after a deliberate
    `function create --allow-overlap` split (M-03) -- the rows of it that can
    be read, through the row choke point so a malformed one is disclosed."""
    return _row_list(source, "overlapping_functions")


def _overlap_listing(overlaps: Sequence[dict[str, Any]]) -> str:
    """`name @ start (+offset, fate)` per host; a missing field prints as
    `<unknown>` rather than dropping the row that says a function was cut.
    The fate is what the create DID to the host -- `truncated` at the new
    start, or `intact` beside an overlapping function -- when the bridge
    observed it (#927 review); a row without the observation shows none."""
    def _one(o: dict[str, Any]) -> str:
        text = (f"{_text_value(o, 'name') or '<unknown>'} @ "
                f"{_text_value(o, 'address') or '<unknown>'}")
        qualifiers = []
        if offset := _text_value(o, "offset"):
            qualifiers.append(f"+{offset}")
        truncated = o.get("truncated")
        if truncated is True:
            qualifiers.append("truncated")
        elif truncated is False:
            qualifiers.append("intact")
        return text + (f" ({', '.join(qualifiers)})" if qualifiers else "")

    return ", ".join(_one(o) for o in overlaps)


@_discloses
def _render_mutation_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)

    preview = bool(value.get("preview"))
    success = bool(value.get("success", True))
    committed = bool(value.get("committed", False))
    results = _row_list(value, "results")
    failed = [r for r in results if _is_failed_status(r)]

    lines: list[str] = []

    if not success or failed:
        if not committed:
            # Only claim a rollback we actually performed. When rolled_back is
            # explicitly False the revert failed and the view may be modified --
            # saying "rolled back" there contradicts the honest message and
            # re-states the very symptom #117 set out to fix.
            if value.get("rolled_back") is False:
                lines.append("rollback failed: the view may be left modified")
            else:
                lines.append("rolled back: live verification failed")
        # A non-string `message` (a dict/list from a malformed or future bridge
        # result) reached `"\n".join` and raised, so one wrong-typed field cost
        # every line of the failure report above it. Dump it instead (#619).
        msg = value.get("message")
        if msg:
            lines.append(msg if isinstance(msg, str) else _render_fallback_text(msg))
        for item in failed:
            lines.append("failed: " + _format_op_summary(item))
            if item.get("requested"):
                lines.append("  requested: " + json.dumps(item["requested"], sort_keys=True))
            if item.get("observed"):
                lines.append("  observed: " + json.dumps(item["observed"], sort_keys=True))
        lines.append("")
    elif preview:
        # The banner already says applied+reverted; the bridge's matching
        # "Preview verified and reverted." message would only repeat it. (A
        # restore-failure preview is success=False and renders above instead.)
        lines.append("preview: change applied + reverted")
        # A non-default message carries real information the banner does not --
        # e.g. the #582 has_user_type residue disclosure on an otherwise clean,
        # exit-0 preview. Surface it so text mode never drops the caveat.
        msg = value.get("message")
        if msg and msg != "Preview verified and reverted.":
            lines.append(msg if isinstance(msg, str) else _render_fallback_text(msg))
        lines.append("")

    has_type_op = any(_is_type_result(r) for r in results)
    has_direct_op = any(r.get("op") and not _is_type_result(r) for r in results)

    if results:
        if len(results) == 1 and success and not failed and not preview:
            lines.append(_format_op_summary(results[0]))
        else:
            lines.append(f"results ({len(results)}):")
            for item in results:
                lines.append("- " + _format_op_summary(item))

    # "What landed" detail so a verified mutation confirms itself without a
    # follow-up read: the live prototype for each set_prototype. Emitted per
    # result (not only single-op batches) so a mixed batch still surfaces it.
    if not failed:
        for item in results:
            if item.get("op") == "set_prototype" and not _is_failed_status(item):
                lines.extend(_set_prototype_detail(item))

    # Type and direct detail are independent: a mixed batch shows BOTH the type's
    # size/field delta + blast radius AND the direct ops' affected-function diffs.
    # The blast radius replaces the per-function dump for type ops (which was
    # either empty or a wall of unrelated callers).
    if has_type_op:
        lines.extend(_types_affected_lines(value))
        blast = _blast_radius_line(value)
        if blast:
            lines.append(blast)
    if has_direct_op:
        affected_functions = [a for a in (_field_list(value, "affected_functions")) if isinstance(a, dict)]
        # In a mixed batch, only the direct-op targets belong here -- the type's
        # reflowed callers are summarised by the blast-radius line above. With no
        # type op, every changed function is a direct-op effect.
        changed_functions = [
            a for a in affected_functions
            if a.get("changed") and (a.get("direct") if has_type_op else True)
        ]
        if changed_functions:
            lines.extend(["", f"affected functions ({len(changed_functions)}):"])
            for item in changed_functions:
                before_name = item.get("before_name") or item.get("after_name") or "<unknown>"
                after_name = item.get("after_name") or before_name
                summary = f"{item.get('address', '<unknown>')} {before_name}"
                if after_name != before_name:
                    summary += f" -> {after_name}"
                lines.append("- " + summary)
                if preview and item.get("diff"):
                    lines.append(str(item["diff"]))

    return "\n".join(lines).rstrip() + "\n"


@_discloses
def _render_py_exec_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)

    parts: list[str] = []
    # Choke point: a container-shaped `stdout` rendered the EMPTY STRING, which
    # is exactly what a run that printed nothing renders, undisclosed (#619).
    stdout = _text_value(value, "stdout")
    if stdout:
        parts.append(stdout.rstrip("\n"))

    result = value.get("result")
    if result is not None:
        body = result if isinstance(result, str) else json.dumps(result, indent=2, sort_keys=True)
        parts.append("result:\n" + body)

    warnings = _field_list(value, "warnings")
    if warnings:
        parts.append("warnings:\n" + "\n".join(f"- {warning}" for warning in warnings))

    artifact = _field_dict(value, "artifact")
    if artifact.get("artifact_path"):
        parts.append(f"artifact: {artifact['artifact_path']}")

    if not parts:
        return ""
    return "\n\n".join(parts)


@_discloses
def _render_plugin_install_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    if value.get("installed"):
        return f"Installed plugin ({value.get('mode')}): {value.get('destination')}\n"
    return f"Plugin {value.get('note', 'already installed')}.\n"


@_discloses
def _render_plugin_uninstall_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    if value.get("removed"):
        return f"Removed plugin: {value.get('destination')}\n"
    if value.get("install_source"):
        return (f"Plugin left in place: {value.get('destination')} is the "
                "install source itself, reached through a linked directory.\n")
    return f"Plugin not installed: {value.get('destination')}\n"


@_discloses
def _render_skill_uninstall_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    removed = _field_list(value, "removed_destinations")
    sources = _field_list(value, "install_source_destinations")
    text = ("Removed skills:\n" + "".join(f"- {dest}\n" for dest in removed)
            if removed else "No installed bn skills found.\n")
    if sources:
        text += ("Left in place (the install source itself, reached through a "
                 "linked skills root):\n" + "".join(f"- {dest}\n" for dest in sources))
    return text


def _force_rerun_line(force_args: list[Any], *, what: str = "them") -> str:
    """The rerun template a refused install prints (#1035 install comment 2,
    narrowed under the split rule in #1043 review 3; shared with `plugin
    install` by #1058 item 10): the refused arguments plus `--force`, spelled
    with `bn` as a TEMPLATE. Which executable ran (and so which checkout gets
    installed) cannot be proven, so the note says to reuse the caller's own
    invocation."""
    return (f"To replace {what}, rerun with the same bn invocation you just used, "
            "adding --force: " + shlex.join(["bn", *(str(word) for word in force_args)]))


@_discloses
def _render_skill_install_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)

    installed = _field_list(value, "installed_destinations")
    skipped = _field_list(value, "skipped_destinations")
    not_updated = [row for row in _field_list(value, "not_updated_destinations")
                   if isinstance(row, dict)]
    force_plan = [row for row in _field_list(value, "force_plan")
                  if isinstance(row, dict)]

    def identity(dest: Any) -> Any:
        row = next((row for row in force_plan if row.get("destination") == dest), None)
        return (_text_value(row, "destination_id") or dest) if row is not None else dest

    # A list, not a set: membership must not hash wire values (#619).
    not_updated_paths = [identity(row.get("destination")) for row in not_updated]
    up_to_date = [dest for dest in skipped if identity(dest) not in not_updated_paths]

    def advice_row(dest: Any) -> dict[str, Any] | None:
        exact = next((row for row in force_plan if row.get("destination") == dest), None)
        if exact is not None:
            return exact
        matches = [row for row in force_plan
                   if _text_value(row, "destination_id") == identity(dest)]
        if matches and all(row.get("detail") == matches[0].get("detail") for row in matches):
            return matches[0]
        return None

    # A forced run has already acted on its preflight: restating that preflight
    # after `Installed skills` read as if nothing had been written yet (#1035
    # install comment 1). The dry-run advice belongs to the unforced run only.
    forced = value.get("forced") is True

    def force_detail(dest: Any) -> str:
        row = None if forced else advice_row(dest)
        return f"; --force: {row.get('detail')}" if row is not None else ""

    # A normalized installed path can name several displayed roots. If their
    # advice differs, keep those roots separate instead of choosing one remedy.
    installed_display = []
    for dest in installed:
        matches = [row for row in force_plan
                   if _text_value(row, "destination_id") == identity(dest)]
        if matches and advice_row(dest) is None:
            installed_display.extend(row.get("destination") for row in matches)
        else:
            installed_display.append(dest)

    lines = []
    error = _text_value(value, "error")
    if error:
        lines.append(error)

    if installed:
        lines.append(f"Installed skills ({value.get('mode', 'unknown')}):")
        lines.extend(f"- {dest}{force_detail(dest)}" for dest in installed_display)
    elif not not_updated:
        lines.append("Skills already installed.")

    if up_to_date:
        lines.append("Already up to date:")
        lines.extend(f"- {dest}{force_detail(dest)}" for dest in up_to_date)

    # Existing destinations are not claimed as installed. The force verdicts
    # come from the forced run's own no-write preflight, including current rows.
    if not_updated:
        lines.append("Not updated, destination differs or is blocked:")
        lines.extend(
            f"- {row.get('destination')} ({row.get('detail')})"
            f"{force_detail(row.get('destination'))}" for row in not_updated
        )
    listed = [
        (identity(dest), row.get("detail"))
        for dest in installed_display + skipped
        if (row := advice_row(dest)) is not None
    ]
    other = [
        row for row in force_plan
        if (_text_value(row, "destination_id"), row.get("detail")) not in listed
    ]
    if other and not forced:
        lines.append("Other destinations (--force dry run):")
        lines.extend(
            f"- {row.get('destination')}{force_detail(row.get('destination'))}" for row in other
        )
    # The preflight VERDICT is for a run `--force` would change: one that left a
    # destination not updated, or one a forced rerun would refuse. A clean
    # install used to end with `--force preflight: ready. Checked without
    # writes` -- a dry-run verdict about a run that had just written (#1058
    # item 10). Per-destination detail above stays: a symlinked root's recovery
    # advice is about that root, not about this run's outcome.
    if force_plan and not forced and (not_updated or not value.get("force_ready")):
        ready = "ready" if value.get("force_ready") else "refused; fix every blocker first"
        lines.append(
            f"--force preflight: {ready}. Checked without writes; "
            "filesystem races or write errors can still fail the install."
        )
    force_note = _text_value(value, "force_note")
    if force_note and not forced:
        lines.append(force_note)
    force_args = _field_list(value, "force_args")
    if force_args:
        lines.append(_force_rerun_line(force_args))
    # #1039 item 2: the bn-kernel bootstrap's `skill_dir` after a kernel reset.
    lines.extend(
        f"bn-kernel skill_dir: {d}" for d in _field_list(value, "bn_kernel_skill_dirs")
    )

    return "\n".join(lines) + "\n"


_TRACE_REASON_LABELS: dict[str, str] = {
    "function_parameter": "function parameter",
    # A terminal with no reaching SSA definition that is NOT a confirmed
    # parameter: an undefined local or a global. Don't claim "function
    # parameter" — that misleads provenance/attacker-source slices.
    "undefined_or_global": "undefined / no reaching definition",
    "function_parameter_or_global": "function parameter, global, or undefined",
    "memory_load": "memory load",
    "field_load": "field load",
    "call_or_jump_boundary": "call boundary",
    "definition": "definition",
    "phi_source": "phi source",
    "cross_function": "crosses into callee",
    # #416/#672: the value was written by a callee through an out-pointer;
    # backward tracing follows return values, not out-parameters, in either
    # mode.
    "interprocedural_out_param_not_followed": "out-param fill not followed",
    "out_param_not_followed": "out-param fill not followed",
    # #1001 item 2: the value is a pointer to a stack object; the stores into
    # that object are what the call consumes, and trace does not follow them.
    "address_of_local": "address of local (stores into it not followed)",
}


@_discloses
def _render_trace_text(value: Any, *, mangled: bool = False) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    # #1001 item 4: the demangled display name `decompile` prints, unless --mangled.
    fn_name = _shown_name(value, mangled=mangled, name_key="function",
                          display_key="function_display_name") or "<unknown>"
    fn_addr = value.get("function_address", "<unknown>")
    target_addr = value.get("target_address", "<unknown>")
    # `_stated_count`, not a bare `.get`: the int sibling of the `_text_value`
    # reads below, and the third component of this one descriptor to need it.
    # A wrong-shaped index was interpolated raw -- `arg[{'a': 1}]`, `arg[[x]]`,
    # `arg[nan]` -- with no disclosure, which is the same defect rated major for
    # `register` one round earlier, two lines away (#858 review round 5). The
    # reader records the skew for the enclosing boundary and `_stated_count`
    # renders `?` for it, so the slot states "unreadable" rather than a value
    # nobody can act on.
    arg_index = _stated_count(value, "arg_index")
    trace = _field_list(value, "trace")
    hints = [h for h in _field_list(value, "hints") if h]

    # arg[N] of <callee> (reg) -- the callee resolved for this callsite plus
    # the calling-convention register (#662): the value being sliced is the
    # CALLER's operand at the callsite, not a named callee parameter, so the
    # header no longer prints a parameter name (which suggested a seed that
    # was never what was traced).
    arg_lbl = _field_dict(value, "arg_label")
    arg_desc = f"arg[{arg_index}]"
    # #755: never leave the callee slot silent when the producer COMPUTED one. An
    # indirect call (a vtable slot, a register target) resolves to no name, and
    # the header then said nothing about which call it answered -- two such calls
    # in one function rendered headers differing only by address, so an analyst
    # who copied a nearby address got an equally confident slice about a
    # different call with no signal to catch it with.
    #
    # What counts as "computed" is an `arg_label` that arrived as an OBJECT.
    # Neither a missing key nor an explicit null does, because in this module a
    # nulled field claims nothing: that is `_field_present`'s stated rule ("the
    # key is there AND is not an explicit null"), it is how `_field_list` and
    # `_field_dict` already read one, and it is the reading the mirror test
    # relies on when it feeds `{key: None}` as a BENIGN payload for every
    # discovered read. `_field_declared` answers a deliberately DIFFERENT
    # question -- which shape of envelope arrived -- so using it here made an
    # explicit `"arg_label": null` render the affirmative "we looked and found no
    # resolvable callee", which is the absent-vs-null conflation one level up
    # (#858 review round 2).
    #
    # A name may still arrive on either key; the top-level `callee` is the name
    # when known and, being nullable, claims nothing by itself.
    computed = isinstance(value.get("arg_label"), dict)
    # `_text_value`, not a bare `.get`: it is this module's string sibling of
    # `_field_list`/`_field_dict`/`_count_field`, so a key PRESENT in a shape no
    # name reads out of records the skew for the enclosing boundary to disclose
    # instead of interpolating a raw Python repr into the header (a dict rendered
    # as `arg[0] of {'name': 'x'}`) or reading a number as "unresolved" in
    # silence (#858 review round 2 minor).
    # Both keys go through the reader, and NOT with `or`: short-circuiting on a
    # truthy first key would leave a skew on the second one unrecorded, which is
    # the alias trap `_field_list`'s docstring names. Read both, then choose
    # (#858 review round 3 minor).
    label_callee = _text_value(arg_lbl, "callee")
    top_callee = _text_value(value, "callee")
    shown_callee = _text_value(arg_lbl, "callee_display_name")
    callee_name = ((shown_callee if not mangled else None)
                   or label_callee or top_callee)
    if callee_name:
        arg_desc += f" of {callee_name}"
    elif computed:
        arg_desc += " of <unresolved callee>"
    # The register is the SIBLING read one line down, and it had the same bare
    # `.get`: a wrong-shaped value was interpolated raw into the header with no
    # disclosure -- `arg[0] ({'reg': 'rdi'})`. Same reader, same rule (#858
    # review round 3 major).
    register = _text_value(arg_lbl, "register")
    if register:
        arg_desc += f" ({register})"
    header = f"backward trace of {arg_desc} in {fn_name} @ {target_addr}"
    step_word = "step" if len(trace) == 1 else "steps"
    info = f"  {fn_name} @ {fn_addr}  •  {len(trace)} {step_word}"
    if value.get("truncated"):
        info += "  •  truncated"

    if not trace:
        body = "\n".join(f"  hint: {h}" for h in hints) if hints \
            else "  constant or immediate — no SSA trace"
        # Defensive: every `assumptions` entry is carried on a step already
        # appended to `trace` (the depth cap, the out-param reasons, and the
        # --ip-depth/recursion-depth markers all require a non-empty trace),
        # so `assumptions` cannot actually be non-empty here today. Kept as
        # pure renderer robustness against a future producer relaxing that
        # invariant, not because this path is currently reachable.
        assumptions = [a for a in _field_list(value, "assumptions") if a]
        if assumptions:
            body += f"\n\ncaveats ({len(assumptions)}):\n" + \
                "\n".join(f"  - {a}" for a in assumptions)
        return f"{header}\n{info}\n\n{body}"

    lines = [header, info, ""]
    current_fn: str | None = None
    for step in trace:
        if not isinstance(step, dict):
            lines.append(f"  {step}")
            continue

        fn_ctx = step.get("function_context")
        cross_fn = step.get("cross_function")
        ssa_var = step.get("ssa_label") or step.get("ssa_var", "")
        addr = step.get("address")
        il_text = step.get("il_text") or ""
        reason = step.get("reason") or ""
        terminates = bool(step.get("terminates"))

        if cross_fn:
            callee = step.get("callee", "")
            shown = _shown_name(step, mangled=mangled, name_key="callee",
                                display_key="callee_display_name") or callee
            lines.append(f"  ── enters {shown} ──")
            current_fn = callee
            continue

        if fn_ctx and fn_ctx != current_fn:
            shown = _shown_name(step, mangled=mangled, name_key="function_context",
                                display_key="function_context_display_name") or fn_ctx
            lines.append(f"  ── in {shown} ──")
            current_fn = fn_ctx

        if terminates:
            label = _TRACE_REASON_LABELS.get(reason, reason.replace("_", " "))
            line = f"  {ssa_var}  —  {label}"
            # Name the resolved callee at a call boundary so a library-call origin
            # reads as `call boundary (strlen)` not a bare PLT address (#193).
            if reason == "call_or_jump_boundary" and step.get("callee"):
                line += f" ({_shown_name(step, mangled=mangled, name_key='callee', display_key='callee_display_name')})"
            if (reason in ("interprocedural_out_param_not_followed", "out_param_not_followed")
                    and step.get("out_param_callee")):
                _fill = _shown_name(step, mangled=mangled, name_key="out_param_callee",
                                    display_key="out_param_callee_display_name")
                line += f" (via {_fill})"
            if reason == "function_parameter":
                slot = _trace_param_slot(step)
                if slot:
                    line += f" ({slot})"
            if reason == "field_load":
                meta = " ".join(
                    f"{k}={step[k]}" for k in ("base", "offset", "width") if step.get(k) is not None)
                if meta:
                    line += f"  [{meta}]"
            if il_text:
                line += f"  @ {addr}  {il_text}" if addr else f"  {il_text}"
            lines.append(line)
        else:
            if addr:
                lines.append(f"  {addr}  {il_text}")
            else:
                lines.append(f"  {il_text}")

    # Through the choke point: a malformed `frontiers` container rendered a
    # backward trace byte-identically to one whose frontier was genuinely empty,
    # so the terminal steps a reader uses to judge the slice went missing with
    # no note (#619).
    lines.extend(_render_trace_frontiers(_field_list(value, "frontiers"), mangled=mangled))
    assumptions = [a for a in _field_list(value, "assumptions") if a]
    if assumptions:
        lines.append("")
        lines.append(f"caveats ({len(assumptions)}):")
        for a in assumptions:
            lines.append(f"  - {a}")

    for h in hints:
        lines.append(f"  hint: {h}")
    return "\n".join(lines)


def _trace_param_slot(step: Any) -> str:
    """`param 3, x3` for a function-parameter terminal (#959): the 0-based
    parameter position and the register it arrives in, or "" when the bridge
    sent neither. A malformed index renders nothing rather than a wrong slot."""
    if not isinstance(step, dict):
        return ""
    idx = step.get("param_index")
    parts = []
    if isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0:
        parts.append(f"param {idx}")
    reg = _text_value(step, "param_register")
    if reg:
        parts.append(reg)
    return ", ".join(parts)


def _render_trace_frontiers(frontiers: Any, *, mangled: bool = False) -> list[str]:
    """Concise top-level roll-up of where the slice stopped (#552): one line per
    reason group with its count and a couple of examples. A factual summary of
    stopping conditions, not a verdict."""
    if not isinstance(frontiers, list) or not frontiers:
        return []
    total = sum(c for c in (g.get("count", 0) for g in frontiers if isinstance(g, dict))
                if isinstance(c, int) and not isinstance(c, bool))
    out = ["", f"  frontiers ({total} terminal step(s) in {len(frontiers)} group(s)):"]
    for g in frontiers:
        if not isinstance(g, dict):
            continue
        reason = g.get("reason") or "unspecified"
        if not isinstance(reason, str):            # an unhashable reason crashed the lookup
            reason = str(reason)
        label = _TRACE_REASON_LABELS.get(reason, reason.replace("_", " "))
        # Name the resolved callee(s) at a boundary so the roll-up reads
        # `call boundary [3 steps] (strlen, memcpy)` rather than a bare count,
        # and the parameter(s) a slice ended at with their slot (#959).
        named = []
        for ex in (_field_list(g, "examples")):
            if not isinstance(ex, dict):
                continue
            nm = ((ex.get("callee_display_name") if not mangled else None) or ex.get("callee")
                  or (ex.get("out_param_callee_display_name") if not mangled else None)
                  or ex.get("out_param_callee") or ex.get("local"))
            if not nm and reason == "function_parameter":
                slot = _trace_param_slot(ex)
                var = str(ex.get("ssa_label") or "").split("#", 1)[0]
                nm = f"{var} ({slot})" if var and slot else (var or slot)
            if nm and nm not in named:
                named.append(str(nm))
        # #959: the count is bracketed and spelled out. `x{count}` collided with
        # AArch64 register names -- `function parameter  x1` read as "arrives in
        # x1" while the slice actually ended at the fourth parameter (x3).
        count = g.get("count", 0)
        noun = "step" if count == 1 else "steps"
        line = f"    {label}  [{count} {noun}]"
        if named and reason == "function_parameter":
            # A parameter entry has commas and parentheses of its own
            # (`arg1 (param 0, x0)`), so the list is introduced by `: ` and its
            # entries separated by `; ` to stay parseable.
            line += ": " + "; ".join(named)
        elif named:
            line += f" ({', '.join(named)})"
        out.append(line)
    return out


def _typeinfo_scan_candidates_note(value: Any) -> str:
    """#1035.5 / #1049 review round 3: aligned data words equal to an ABI
    class-typeinfo vtable's address point where BN put no typeinfo symbol --
    raw candidates, never classes: no row here comes from them."""
    if "typeinfo_scan_candidates" not in value:
        return ""
    n = _stated_count(value, "typeinfo_scan_candidates")
    return (f"\n! typeinfo byte scan: {n} candidate typeinfo record(s) Binary Ninja named "
            "nothing at; no class row comes from them. `--format json` lists the address and "
            "raw name string of the first 64 under typeinfo_scan_listing")


def _class_inputs_note(value: Any) -> str:
    """#653.6: on a ZERO-class result, print the empty inputs so the absence is
    ATTRIBUTABLE -- "this target is C" reads identically to "the lens failed to
    cluster" otherwise, and an agent had to prove RTTI absence by hand."""
    # PRESENT through the choke point, not a raw shape test: a malformed
    # `inputs` dropped the whole attribution note, so a zero-class result read
    # byte-identically to one the lens had never been given evidence for --
    # the exact confusion #653.6 added this note to end (#619).
    if not _field_present(value, "inputs"):
        return ""
    inputs = _field_dict(value, "inputs")
    return (
        f"\n  inputs: demangled C++ symbols: {inputs.get('demangled_cxx_methods', 0)}, "
        f"RTTI typeinfo: {inputs.get('rtti_typeinfo_symbols', 0)}, "
        f"vtable symbols: {inputs.get('rtti_vtable_symbols', 0)}"
        " — zero across all three means the target has no C++ type evidence, "
        "not that the lens failed"
    )


@_discloses
def _render_class_list_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    # #820: the class lens answers on a --quick view, so its inventory leads with
    # the analysis-state warning -- both the count-only line and the listing,
    # since either is read as the target's complete class set.
    quick_prefix = _quick_partial_prefix(value, "class list")
    # The recorded read happens BEFORE the count-only branch, never after it.
    # #484 count-only is a bare count envelope (no items), with the non-class
    # artifact (#481) share broken out so the domain-class count is honest --
    # but deciding that on the raw containers' truth returned before the choke
    # point ran, so a FALSY wrong-shaped listing (`{}`, `0`, `""`, `False`)
    # rendered the count line as if the listing had simply been absent, with no
    # disclosure. Reading first leaves the branch condition alone and still
    # makes the skew reach the note (#619).
    rows = _field_list(value, "items", "classes")
    # The third state of the PAGE, asked right after the read (and before any row
    # can record a same-named key of its own), exactly as
    # `_render_paged_list_text` asks it of its runtime key (#619). The page key
    # here is the `items`/`classes` alias pair, so either spelling being wrong is
    # a page nobody could read.
    page_unreadable = _field_skewed("items") or _field_skewed("classes")
    # Every number this renderer states besides its rows is folded-out share
    # bookkeeping: how many of the surveyed rows it did NOT show. That makes
    # each one a CARDINALITY, so each reads through `_nonnegative_count` -- a
    # survey cannot have folded out -2 rows -- and each states an unreadable
    # one as `?` through the `elif _field_skewed(...)` branch the imports card
    # beside it already uses. Dropping the share instead (what the raw `or 0`
    # did) renders byte-identically to a survey that folded out NOTHING, so
    # the boundary note would arrive after the reader had already decided
    # (#619/#683). The keys stay literal at every read on purpose: a local
    # helper taking the key as a parameter hides all five from the module's
    # own (renderer, key) count differential.
    if "count" in value and not value.get("items") and not value.get("classes"):
        # The headline STATES the number, so `_stated_count`. Read raw, this
        # line described a payload two ways depending on which surface the
        # caller hit: a flag as a quantity, a container as a Python repr, and
        # an impossible "-2 non-class artifacts" at rc 0 with nothing said.
        n = _stated_count(value, "count")
        art = _nonnegative_count(value, "artifact_count")
        if art:
            tail = f" ({art} non-class RTTI/type artifact{'s' if art != 1 else ''})"
        elif _field_skewed("artifact_count"):
            tail = " (? non-class RTTI/type artifacts)"
        else:
            tail = ""
        scan = ("\n! typeinfo byte scan stopped at its data cap; its candidate listing is "
                "incomplete."
                if value.get("abi_scan_truncated") else "")
        scan += _typeinfo_scan_candidates_note(value)
        return f"{quick_prefix}classes: {n}{tail}{_class_inputs_note(value)}{scan}"
    # #770: the count line states the PAGE, and the shared paging footer carries
    # the total/resume half -- the same split every other paged list uses. This
    # header used to assert "classes: N shown of TOTAL" unconditionally, so a
    # COMPLETE page claimed a paging comparison nobody asked for (and diverged
    # from the --count line, which has always been a bare `classes: N`), while a
    # partial page stated no resume instruction at all.
    header = f"classes: {len(rows)}"
    # Surface what was folded out so the count is self-documenting (#205/#309).
    hidden_parts = []
    cv = _nonnegative_count(value, "construction_vtables_suppressed")
    if cv:
        hidden_parts.append(f"{cv} construction-vtable artifact{'s' if cv != 1 else ''} "
                            "(--include-hidden to show)")
    elif _field_skewed("construction_vtables_suppressed"):
        hidden_parts.append("? construction-vtable artifacts (--include-hidden to show)")
    # #1040.3: typeinfo for non-class types is hidden by default, like the
    # construction-vtable artifacts above.
    nc = _nonnegative_count(value, "non_class_rtti_suppressed")
    if nc:
        hidden_parts.append(f"{nc} non-class RTTI artifact{'s' if nc != 1 else ''} "
                            "(--include-hidden to show)")
    elif _field_skewed("non_class_rtti_suppressed"):
        hidden_parts.append("? non-class RTTI artifacts (--include-hidden to show)")
    th = _nonnegative_count(value, "thunks_suppressed")
    if th:
        hidden_parts.append(f"{th} thunk{'s' if th != 1 else ''}")
    elif _field_skewed("thunks_suppressed"):
        hidden_parts.append("? thunks")
    # These are read INSIDE their gate, not before it. A share the run
    # never asked to fold out is a number this line was never going to print,
    # so reading it early recorded a skew and drew a `! malformed` note about
    # a value with nothing in the `hidden:` tail to act on -- a disclosure
    # pointing at nothing, which is its own kind of wrong number.
    if value.get("no_stl"):
        lib = _nonnegative_count(value, "library_suppressed")
        if lib:
            hidden_parts.append(f"{lib} library/STL")
        elif _field_skewed("library_suppressed"):
            hidden_parts.append("? library/STL")
    if value.get("no_vendor"):
        ven = _nonnegative_count(value, "vendor_suppressed")
        if ven:
            hidden_parts.append(f"{ven} vendored")
        elif _field_skewed("vendor_suppressed"):
            hidden_parts.append("? vendored")
    if value.get("local_only"):
        imp = _nonnegative_count(value, "imported_suppressed")
        if imp:
            hidden_parts.append(f"{imp} defined in another module")
        elif _field_skewed("imported_suppressed"):
            hidden_parts.append("? defined in another module")
    # #675.2: user-declared class types are folded out by the confidence gate the
    # way name-only clusters are, so the default listing says they exist instead
    # of reading as a lens that never saw the class the user declared.
    #
    # Read inside its OWN boundary, tight around these three reads so no other
    # field's skew is swallowed (the mutation card's per-entry layout reads use
    # the same pattern). The bridge sets this key to a sentinel ON PURPOSE when
    # it could not measure the set -- or one declaration in it -- and the
    # `@_discloses` note for a skewed read then says the payload's "rows or
    # counts may be missing or partial", which reads as a corrupt response
    # rather than the documented state (#907 review round 3). `_stated_count`
    # still prints `?` on the line a caller acts on, which IS the disclosure;
    # what is dropped is only the second, contradictory sentence.
    with disclosure_boundary():
        ds = _count_field(value, "declared_suppressed")
        skewed = _field_skewed("declared_suppressed")
        stated = _stated_count(value, "declared_suppressed")
    if ds or skewed:
        # `_stated_count`, not the raw count: an unreadable counter must not print
        # as `0 user-declared class types`, which reads as "the lens looked and
        # found none". The noun names the population exactly, because twice it did
        # not: it counted the view's WHOLE type table when it said "declared type",
        # and every type BN itself imported when it said "declared class type"
        # (#907 review). What it counts is what `--all` adds: the class types this
        # view's USER declared.
        # `(--all to show)` is ADVICE, so it is printed only while it is still
        # actionable. An `--all` run whose declared set could not be read still
        # states the unknown, and telling the reader to pass the flag they just
        # passed reads as a different, unsatisfied suggestion (#907 review r5).
        hidden_parts.append(
            f"{stated} user-declared class type{'s' if ds != 1 else ''}"
            + ("" if value.get("include_all") else " (--include-hidden to show)"))
    if hidden_parts:
        header += " (hidden: " + ", ".join(hidden_parts) + ")"
    header += _class_inputs_note(value)
    lines = [header]
    if value.get("abi_scan_truncated"):
        # #1035.5: the byte scan for typeinfo BN did not name hit its cap.
        lines.append(
            "! typeinfo byte scan stopped at its data cap; its candidate listing is "
            "incomplete.")
    unnamed = _typeinfo_scan_candidates_note(value)
    if unnamed:
        lines.append(unnamed.lstrip("\n"))
    if value.get("vtable_recovery_budget_exhausted"):
        lines.append(
            "! vtable recovery budget exhausted; unchecked rows are unknown, "
            "not proven missing. Use class show to inspect them.")
    for rec in rows:
        if not isinstance(rec, dict):
            lines.append(_render_fallback_text(rec))
            continue
        status = rec.get("vtable_status")
        if rec.get("has_vtable") is None and status == "budget_exhausted":
            vt = "vtable=? (unchecked)"
        elif rec.get("has_vtable") is None and status == "unavailable":
            vt = "vtable=? (unavailable)"
        elif status == "not_found":
            vt = "no-vtable (checked)"
        else:
            vt = "vtable" if rec.get("has_vtable") else "no-vtable"
        size = rec.get("size")
        size_s = size.get("value") if isinstance(size, dict) else size
        # `bases` arrives as name-dicts (what class show renders) or bare strings;
        # joining a dict crashed the whole listing (#619).
        bases = ", ".join(str((b.get("name") or "?") if isinstance(b, dict) else b)
                          for b in _field_list(rec, "bases") if b)
        # #481: mark a non-class RTTI/type-signature artifact (rtti confidence but no
        # methods and no vtable) so it doesn't read as a domain class.
        art_s = "  [artifact: non-class RTTI]" if rec.get("artifact") else ""
        # #1040.3: nothing of this class is defined here (`--local` hides it).
        if rec.get("imported"):
            art_s += "  [defined in another module]"
        # The row's method count is STATED, so `_stated_count` -- the one
        # number in this renderer the round-6 repair walked past, in the very
        # renderer that repair was filed against. Raw, it printed a flag as a
        # quantity and a container as a Python repr, undisclosed, at rc 0.
        #
        # Read inside a per-ROW capture, the same way the struct-batch card
        # reads a per-ENTRY one: `_field_skewed` answers for the WHOLE render,
        # so a single malformed row made every LATER row state `?` for a count
        # that read perfectly -- the fabricated reading this choke point exists
        # to end, pointed the other way, and position-dependent besides. Then
        # re-record, so the render's boundary note still names the field.
        token = _SKEWED_FIELDS.set([])
        try:
            methods = _stated_count(rec, "method_count")
            # #1040.4: a library base that many classes name as their only
            # base carries the count, so the row invites a check instead of
            # reading as an ordinary hierarchy edge.
            if bases and "base_sole_base_of" in rec:
                bases += f" (only base of {_stated_count(rec, 'base_sole_base_of')} classes here)"
            slot_s = ""
            if "vtable_slot_count" in rec:
                # A capped layout and a stopped/unsupported backwalk deliberately
                # leave the count null. They are unknown, not malformed payloads.
                if (rec["vtable_slot_count"] is None
                        and status in ("recovered", "budget_exhausted", "unavailable")):
                    slots = "?"
                else:
                    slots = _stated_count(rec, "vtable_slot_count")
                slot_s = f"  slots={slots}"
            row_unreadable = list(_SKEWED_FIELDS.get() or ())
        finally:
            _SKEWED_FIELDS.reset(token)
        for key in row_unreadable:
            _record_skew(key)
        base_s = f"  : {bases}" if bases else ""
        # #922 (d): the other demangled spellings this row absorbed, so a reader
        # who knows the class by the expanded template spelling finds the row.
        aliases = ", ".join(str(a) for a in _field_list(rec, "aliases") if a)
        aka_s = f"  (aka {aliases})" if aliases else ""
        lines.append(
            f"  {rec.get('name', '<unknown>')}  "
            f"methods={methods}  {vt}{slot_s}  "
            f"size={size_s if size_s is not None else '?'}  "
            f"[{rec.get('confidence', '?')}]{base_s}{art_s}{aka_s}"
        )
    footer = _paging_footer(value, rows, page_unreadable)
    if footer is not None:
        lines.extend(["", footer])
    return quick_prefix + "\n".join(lines)


def _vtable_slot_label(s: dict[str, Any]) -> str:
    """Label for a vtable slot: the demangled method, `__cxa_pure_virtual`, a
    named external (cross-module) slot, `<null>`, or `<unnamed>` (#441)."""
    if s.get("pure_virtual"):
        return "__cxa_pure_virtual"
    method = _field_dict(s, "method")
    slot_name = method.get("display_name") or method.get("name")
    if slot_name:
        return slot_name
    if s.get("external"):
        ext = s.get("external_name")
        return f"{ext} [external]" if ext else "<external>"
    if s.get("null"):
        return "<null>"
    return "<unnamed>"


def _vtable_slot_facts(s: dict[str, Any]) -> str:
    """#1040.2: the neutral body facts bn read for an UNNAMED slot, as one
    bracketed tail ("" when none were read). No role is inferred from them."""
    if not _field_present(s, "body"):
        return ""
    body = _field_dict(s, "body")
    if not body.get("read"):
        return f"  [body not read: {_text_value(body, 'reason') or 'unknown'}]"
    facts = []
    for write in _field_list(body, "writes_address_points"):
        if isinstance(write, dict):
            facts.append(f"writes {_text_value(write, 'class') or '?'}'s vtable address point"
                         + (" into parameter 0" if write.get("into_parameter0") is True else ""))
    calls = [c for c in _field_list(body, "calls") if isinstance(c, dict)]
    if calls:
        facts.append("calls " + ", ".join(
            (_text_value(c, "name") or _text_value(c, "address") or "?")
            + (" (tail)" if c.get("tail") else "") for c in calls))
    if body.get("calls_operator_delete") and not any(
            str(_text_value(c, "name") or "").startswith("operator delete") for c in calls):
        facts.append("calls operator delete")
    return f"  [{'; '.join(facts)}]" if facts else ""


@_discloses
def _render_class_show_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    if value.get("ambiguous"):
        # Count the rows actually rendered, not the raw field: a skewed `matches`
        # counted one match per CHARACTER of a string, which is invented data in
        # the one line a reader uses to decide how ambiguous the query was.
        matches = _field_list(value, "matches")
        out = [f"ambiguous class {value.get('query', '')!r}: {len(matches)} matches"]
        for rec in matches:
            out.append("")
            out.append(_render_one_class(rec))
        return "\n".join(out)
    return _render_one_class(value)


def _class_method_label(method: dict[str, Any]) -> str:
    label = f"{method.get('address', '?')}  {method.get('demangled', '')}"
    thunk = _field_dict(method, "thunk")
    target = _field_dict(thunk, "target")
    if thunk.get("is_candidate"):
        destination = f"target -> {_render_target_line(target)}" if target else "target unresolved"
        reason = thunk.get("reason") or "no reason recorded"
        label += f"  [thunk/veneer candidate: {reason}; {destination}]"
    elif target:
        label += f"  [local branch -> {_render_target_line(target)}; not a confirmed thunk/veneer]"
    return label


def _render_one_class(rec: Any) -> str:
    if not isinstance(rec, dict):
        return _render_fallback_text(rec)
    # `size` arrives as a `{value: N}` envelope OR as a bare scalar -- the list
    # view already renders both, and this card dropped the bare form, so a class
    # that DID state its size rendered byte-identically to one that never said
    # (#619). Not a choke-point read: a scalar is a legitimate shape here, not a
    # skew, so every PRESENT value renders rather than disclosing.
    size = rec.get("size")
    if isinstance(size, dict):
        # An envelope that carries no `value` still CLAIMED a size, so it
        # renders `?` rather than vanishing: dropping it made the card
        # byte-identical to a class whose size was never stated (#619).
        size_s = size.get("value")
        if size_s is None:
            size_s = "?"
    else:
        size_s = size
    # Through the choke point, so a malformed `vtable` container discloses
    # itself instead of rendering byte-identically to a class that simply has
    # none -- the cluster #619 names. `{}` is what absent and malformed both
    # degrade to, and every read below already treats it as "no vtable".
    vt = _field_dict(rec, "vtable")
    vt_addr = vt.get("address")
    # No element filter: a declared but EMPTY base entry is a base the payload
    # claimed, so it renders as `?` the way base rendered it. Dropping it turned
    # "has an unnamed base" into "has no such base" in a hierarchy view (#619).
    bases = ", ".join(str((b.get("name") or "?") if isinstance(b, dict) else (b if b else "?"))
                      for b in _field_list(rec, "bases"))
    head = f"class {rec.get('name', '<unknown>')}"
    bits = []
    if size_s is not None:
        bits.append(f"size {size_s}")
    if vt_addr:
        # #998 item 3: `address` is the object start the `_ZTV` symbol names;
        # objects (and so xrefs) hold the address point two words in.
        vt_ap = _text_value(vt, "address_point")
        bits.append(f"vtable @ {vt_addr}")
        if vt_ap:
            bits.append(f"address point {vt_ap}")
    if bases:
        bits.append(f"base: {bases}")
    if bits:
        head += "  (" + ", ".join(bits) + ")"
    lines = [head, f"  [{rec.get('confidence', '?')}]"]
    # #922 (d): one class, several demangled spellings -- the card is the merge.
    for alias in _field_list(rec, "aliases"):
        lines.append(f"  aka: {alias}")
    methods = _field_list(rec, "methods")
    for m in methods:
        if not isinstance(m, dict):
            lines.append(f"  method {m!r}")
            continue
        if m.get("kind") in ("ctor", "dtor"):
            lines.append(f"  {m.get('kind'):<6} {_class_method_label(m)}")
    # A malformed slot container must fall through to the explanation below, not
    # to a class card that shows a vtable address and then nothing at all -- that
    # rendered strictly LESS than the genuinely-empty case (#619).
    vt_slots = _field_list(vt, "slots")
    if vt_slots:
        for s in vt_slots:
            if not isinstance(s, dict):
                lines.append(f"  vtable {s!r}")
                continue
            lines.append(f"  vtable [{s.get('index')}] {s.get('address', '?')}  "
                         f"{_vtable_slot_label(s)}{_vtable_slot_facts(s)}")
    elif vt_addr:
        # A vtable symbol exists but no slots resolved. The causes differ (an
        # import/GOT slot for a vtable defined in another module, a PIE slot
        # relocated to zero, a header whose typeinfo word did not decode), and
        # naming one of them sent a reader after a shared library when the slots
        # were in the image all along (#960). Say what is known -- the slots were
        # not proven -- with the reason code and the next step.
        reason = _text_value(vt, "truncated_reason") or "unknown"
        lines.append(f"  vtable: symbol present, slots not proven ({reason}); "
                     f"inspect the table with `bn evidence table {vt_addr}`")
    if vt.get("truncated"):
        # #822: the cap note now carries the bound instead of only the cap, so a
        # reader can see how much the cap hid -- the validated minimum, never a
        # count. (At a fixed cap the bound does NOT recover the real total: an
        # 80-entry and a 4000-entry table both report `max_slots + 1`. An exact
        # total is what `total` is for, and it is present exactly when the
        # table's end was observed.)
        bound = vt.get("total_lower_bound")
        bound_s = f"of at least {bound} entries" if isinstance(bound, int) else "of an unknown total"
        lines.append(
            f"  vtable: showing {len(vt_slots)} slots {bound_s}; scan capped at "
            f"{vt.get('max_slots')} -- more may exist (raise the cap or inspect the "
            "table directly)"
        )
    elif vt.get("scan_truncated"):
        # #822 review (round 1): the total is not exact for a reason the display
        # cap did not cause -- the scan stopped at an entry it could not READ, so
        # the table's end was never observed. Say which, instead of claiming a
        # complete table or blaming a cap nothing hit.
        bound = vt.get("total_lower_bound")
        bound_s = f"of at least {bound} entries" if isinstance(bound, int) else "of an unknown total"
        lines.append(
            f"  vtable: showing {len(vt_slots)} slots {bound_s}; the scan stopped at an "
            "unreadable entry -- more may exist (inspect the table directly)"
        )
    # #412: secondary (multiple-inheritance) vtables -- shown compactly so a simple
    # single-inheritance class isn't cluttered (there are none to show there).
    for sec in _field_list(rec, "secondary_vtables"):
        if not isinstance(sec, dict):
            continue
        ott = sec.get("offset_to_top")
        ott_s = f" (offset-to-top {ott})" if ott is not None else ""
        # #922 (c): a backwalk-recovered secondary is a lead, not a recovered
        # fact; say so on the line an analyst would quote.
        conf = _text_value(sec, "confidence")
        conf_s = f" [{conf}]" if conf else ""
        sec_ap = _text_value(sec, "address_point")
        ap_s = f" (address point {sec_ap})" if sec_ap else ""
        lines.append(f"  secondary vtable @ {sec.get('address', '?')}{ap_s}{ott_s}{conf_s}:")
        for s in _field_list(sec, "slots"):
            if not isinstance(s, dict):
                lines.append(f"    {s!r}")
                continue
            lines.append(f"    [{s.get('index')}] {s.get('address', '?')}  {_vtable_slot_label(s)}")
        if sec.get("truncated"):
            sec_bound = sec.get("total_lower_bound")
            sec_bound_s = (f"of at least {sec_bound} entries" if isinstance(sec_bound, int)
                           else "of an unknown total")
            lines.append(
                f"    vtable: showing {len(_field_list(sec, 'slots'))} slots {sec_bound_s}; "
                f"scan capped at {sec.get('max_slots')} -- "
                "more may exist (raise the cap or inspect the table directly)"
            )
        elif sec.get("scan_truncated"):
            sec_bound = sec.get("total_lower_bound")
            sec_bound_s = (f"of at least {sec_bound} entries" if isinstance(sec_bound, int)
                           else "of an unknown total")
            lines.append(
                f"    vtable: showing {len(_field_list(sec, 'slots'))} slots {sec_bound_s}; "
                "the scan stopped at an unreadable entry -- "
                "more may exist (inspect the table directly)"
            )
    # Non-virtual member functions (kind=method). Virtual ones already appear as
    # vtable slots above; listing the symbol-side methods makes `class show`
    # useful for classes whose vtable is empty or absent (e.g. Controller).
    member_methods = [m for m in methods if isinstance(m, dict) and m.get("kind") == "method"]
    if member_methods:
        lines.append(f"  methods ({len(member_methods)}):")
        for m in member_methods:
            lines.append(f"    {_class_method_label(m)}")
    inst = _field_dict(rec, "instances")
    parts = []
    for site in _field_list(inst, "construction_sites"):
        if not isinstance(site, dict):
            parts.append(repr(site))
            continue
        # #1018.2: the allocation this ONE site constructs into, never a class
        # size -- the wording keeps it attached to the site.
        req = site.get("allocation_request")
        sz = (f" (this = {site.get('allocator') or 'operator new'}"
              f"({hex(req) if isinstance(req, int) else req}) @ {site.get('allocation_at', '?')})"
              if req is not None else "")
        fn = f" (in {site['function']})" if site.get("function") else ""
        parts.append(f"{site.get('kind', '?')} @ {site.get('address', '?')}{sz}{fn}")
    for g in _field_list(inst, "stored_globals"):
        if not isinstance(g, dict):
            parts.append(f"stored -> {g!r}")
            continue
        parts.append(f"stored -> {g.get('symbol') or '?'} @ {g.get('address', '?')}")
    if parts:
        lines.append("  instances: " + " ; ".join(parts))
    hidden = []
    for field, label in (("construction_sites", "construction sites"),
                         ("stored_globals", "stored globals")):
        if inst.get(f"{field}_truncated"):
            hidden.append(f"{label}: showing {len(_field_list(inst, field))} "
                          f"of {inst.get(f'{field}_total')}")
    if hidden:
        # #822: the 128-per-list cap is disclosed with exact totals, so a capped
        # result is never read as a complete one (the vtable cap's shape).
        lines.append("  instances (capped): " + "; ".join(hidden))
    # #675.2: a declared-type record states WHY its vtable/methods/instances are
    # empty (no RTTI class, no demangled methods, no construction sites for this
    # name in this view), which is the one line that tells absence from silence on
    # a card whose every other evidence block is legitimately empty. Through the
    # choke point, so a malformed `notes` container discloses instead of dropping
    # the line that carries the distinction.
    for note in _field_list(rec, "notes"):
        lines.append(f"  note: {note}")
    # #675.2: the DECLARATION itself. The record carries the canonical `types`
    # entry and no renderer read it, so the default format -- text -- printed a
    # size and the note and nothing else: an agent that had just declared a class
    # WITH members saw a card showing none, and the shipped reference promises
    # this card carries "object size and the canonical `types` entry" (#907
    # review round 3). Same precedence as `types show` (`_render_type_info_text`):
    # the rendered layout when there is one, else the decl line, so an
    # unfollowable alias states its reference rather than inventing members.
    entry = _field_dict(rec, "type")
    declaration = _text_value(entry, "layout") or _text_value(entry, "decl")
    if declaration:
        lines.append("  declared as:")
        lines.extend(f"    {line}" for line in declaration.splitlines())
    return "\n".join(lines)
