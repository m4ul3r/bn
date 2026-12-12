from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import re
import shlex
import unicodedata
from typing import Any, Callable, Iterator, Sequence

from .target_hint import instance_option, open_target_lines, pending_load_hint, target_option, target_row
from .transport import BridgeError
from . import session_state

# FAILED_MUTATION_STATUSES is DEFINED in `mutation_statuses`, a stdlib-only leaf
# module symlinked into the bridge package, and re-exported here. Two owners is
# how #777 happened: this module classified the statuses while the BRIDGE
# produced them from its own narrower inline copy, so a `_verify_*` raising
# anything outside that copy would silently skip the revert-on-failure path.
# Re-exported under this name because CLAUDE.md documents it here and tests pin
# `bn.formatters.FAILED_MUTATION_STATUSES`.
from .mutation_statuses import FAILED_MUTATION_STATUSES, project_auto_link_failed  # noqa: E402,F401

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
    a string or a container -- one such counter cost the WHOLE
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
    caller acts on: "0 renamed, 0 failed, 0 skipped" from an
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
    ``[r for r in _field_list(v, "results") if isinstance(r, dict)]``; a
    fifth took the list raw and let the shared builder's own ``isinstance``
    filter drop the element instead. Either way it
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
    is worse than the crash it replaced: a listing whose rows could not be read
    prints as an empty result. Wrapping the whole render covers EVERY return path, including the
    early ones (_EMPTY_RESULT, the no-possible-values return) that a
    per-branch line misses, and draining a recorded set rather than re-reading
    declared keys means there is no key list to drift from the code (#619).

    ``prefix=True`` marks a renderer whose output is concatenated AHEAD of
    another render -- the CLI builds `disasm` as note + body -- so its
    note must END with a newline or it glues onto the next renderer's first
    line. Such a renderer being no boundary at all is the worse failure, and it
    was live: ``_resolution_note`` read through the choke point, but every CLI
    caller invokes it BARE, so the skew it recorded landed in the default
    (absent) recorder and was dropped -- the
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
    comparison; it names its defaulting behavior explicitly (#619)."""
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
    text: str, lines_range: tuple[int, int] | list[tuple[int, int]] | None, *,
    marker: str = "//", flag: str = "--lines", window_start: int = 1,
    first_line: int = 1, last_line: int | None = None, total_lines: int | None = None,
) -> str:
    """Render sorted inclusive ranges, merging overlaps and adjacent runs.

    For disassembly the first returned row is `window_start` in the user's
    address-relative coordinates and `first_line` in the full listing.
    """
    if lines_range is None:
        return text
    ranges = [lines_range] if isinstance(lines_range, tuple) else lines_range
    all_lines = text.splitlines()
    if last_line is not None and len(all_lines) != last_line - first_line + 1:
        raise BridgeError("disasm row count does not match the returned line range")
    total = window_start - 1 + len(all_lines)
    if total_lines is None:
        total_lines = total
    # Check before merging: even a range contained in a clipped one must start
    # on a real line.
    start = ranges[-1][0]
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
    offset = first_line - window_start
    output: list[str] = []
    start, end = ranges[0]
    for index in range(1, len(ranges) + 1):
        if index < len(ranges) and ranges[index][0] <= end + 1:
            end = max(end, ranges[index][1])
            continue
        end = min(end, total)
        output.append(f"{marker} lines {start + offset}-{end + offset} of {total_lines}")
        output.extend(all_lines[start - window_start:end - window_start + 1])
        if index < len(ranges):
            start, next_end = ranges[index]
            output.append(f"{marker} ... lines {end + 1 + offset}-{start - 1 + offset} omitted ...")
            end = next_end
    return "\n".join(output)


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
# split `bn read 0x435ea0 64 --encoding hex` across lines. A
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

    Text mode must say exactly what the `resolved_from` envelope says:

    * a non-zero offset means an INTERIOR address resolved to its containing
      function -- without the note, text output silently shows a function whose
      start differs from what was asked, which reads like the wrong answer;
    * ``input_format: decimal`` means a digit-only token was read as an address
      rather than a symbol name;
    * ``normalized`` names the effective Thumb address. At offset zero
      neither this adjustment nor decimal parsing means containment.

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
    normalized = _text_value(resolved_from, "normalized")
    if normalized:
        requested = f"normalized Thumb tag {requested}{spelling} -> {normalized}"
        spelling = ""
    if _is_exact_start(resolved_from):
        if normalized:
            return f"// bn: {requested}, the exact start of {name}\n"
        if not decimal:
            return ""
        return (
            f"// bn: decimal input resolved to {requested}, the exact start of "
            f"{name}\n"
        )
    from_address = _text_value(value, "from_address")
    shown = f"listing from {from_address}" if from_address else "showing the containing function"
    return (
        f"// bn: {requested}{spelling} is inside {name} "
        f"@ {address} ({resolved_from.get('offset')}); {shown}\n"
    )


def _is_exact_start(resolved_from: dict[str, Any]) -> bool:
    """True when a `resolved_from` disclosure names the function's own start.

    Decimal inputs and normalized Thumb pointers can name the exact entry.
    """
    offset = str(resolved_from.get("offset") or "")
    try:
        return int(offset.replace("+", "").replace("-", "") or "1", 16) == 0
    except ValueError:
        return False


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
    ``decompile`` prints, so a name carries from one command to
    the next -- unless ``--mangled`` asked for the raw one. Falls back to the raw
    name when there is no display name (a C symbol, an older bridge)."""
    if not isinstance(entry, dict):
        return None
    if not mangled and entry.get(display_key):
        return entry[display_key]
    return entry.get(name_key)


def _stub_callers_note(value: dict[str, Any]) -> str:
    stubs = _field_list(value, "stub_callers_via")
    if not stubs:
        return ""
    noun = "stub" if len(stubs) == 1 else "stubs"
    return f" (via PLT {noun} {', '.join(map(str, stubs))})"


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
        f"xrefs: {value.get('code_ref_count', '?')} code, "
        f"{value.get('data_ref_count', '?')} data{_stub_callers_note(value)}",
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
    # Keep caller facts in JSON, but don't print C++ diagnostics on an
    # ordinary C signature. Older bridges didn't supply the observation flag.
    show_object = _flag_field(value, "demangled_object_observed") is not False
    for key in ("implicit_object_note", "first_argument_entry_value_note", "undefined_type_note"):
        extra = _text_value(value, key)
        if extra and (show_object or key == "undefined_type_note"):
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


def _local_page_note(value: dict[str, Any], items: list[Any]) -> str | None:
    if not items and _field_present(value, "total"):
        total = _count_field(value, "total")
        offset = _count_field(value, "offset")
        if offset > 0 and 0 <= total <= offset and not _field_skewed("total"):
            return f"none (offset {offset} is past the end; {total} total)"
    return _paging_footer(value, items, _field_skewed("items") or _field_skewed("locals"))


@_discloses
def _render_local_list_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    function = _field_dict(value, "function")
    # #651: `items` is the canonical container; `locals` is the retained alias.
    all_items = _field_list(value, "items", "locals")
    footer = _local_page_note(value, all_items)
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
    scope = " on this page" if footer else ""
    if value.get("query"):
        header += f" (name matches: {_fmt_count(value.get('total'))}"
        if all_items:
            header += f"; {len(params)} params, {len(locals_only)} locals{scope}"
        header += ")"
    else:
        header += f" ({len(params)} params, {len(locals_only)} locals{scope})"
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
    if footer:
        lines.extend(["", footer])
    elif not all_items:
        lines.extend(["", _empty_result("matching variables" if value.get("query") else "locals")])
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
    footer = _local_page_note(value, slots)
    rows = [slot for slot in slots if isinstance(slot, dict)]
    malformed = [slot for slot in slots if not isinstance(slot, dict)]

    canary = value.get("canary_storage")
    canary_note = (f"canary at {_fmt_frame_storage(canary)}" if canary is not None
                   else "canary slot not found")
    scope = (f"matching slots: {_fmt_count(value.get('total'))}; whole frame: "
             if value.get("query") else "")
    header = (f"{_escape_control_chars(function.get('name', '<unknown>'))} @ "
              f"{function.get('address', '<unknown>')} "
              f"({scope}{_fmt_count(value.get('slot_count'))} stack slots, "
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
    if footer:
        lines.extend(["", footer])
    elif not slots:
        lines.extend(["", _empty_result("matching stack slots" if value.get("query") else "stack slots")])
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
def _render_struct_verification_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    name = _escape_control_chars(_text_value(value, "name") or "<unknown>")
    count = _stated_count(value, "checks")
    status = "verified" if _flag_field(value, "ok") is True else "not verified"
    lines = [f"{name}: {status} ({count} {'check' if count == '1' else 'checks'})"]
    for row in _row_list(value, "mismatches"):
        field = _escape_control_chars(_text_value(row, "field") or "<unknown>")
        reason = _escape_control_chars(_text_value(row, "reason") or "unknown")
        lines.append(f"  {field}: expected {json.dumps(row.get('expected'))}, "
                     f"observed {json.dumps(row.get('observed'))} ({reason})")
    return "\n".join(lines)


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
        doc = _text_value(value, "function_doc")
        if doc:
            return f"[doc] {_escape_control_chars(doc)}" + (f"\n{comment}" if comment else "")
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
            plain = f"tries {default}"
        unsaved = _flag_field(value, "unsaved")
        reopen = "the restart path is" if unsaved else "`session restart` reopens"
        line += (
            f"\nnote: a complete copy of this analysis with every change so far; the target's "
            f"own database is separate: a plain `bn save` {plain}, and {reopen} "
            f"{restart} ({restart_what})"
        )
        if unsaved is not None:
            line += ("\nunsaved: yes (`session restart` refuses unsaved changes)"
                     if unsaved else "\nunsaved: no")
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
        from .target_hint import is_bare_view_id

        selector = str(row.get("path", "")).lstrip("/")
        # A path component can be a reserved selector when it stands alone.
        if selector.strip() in ("", "active") or is_bare_view_id(selector):
            selector = str(open_target)
        line += f"  [open as {_escape_control_chars(target_option(selector))}]"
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
    # The nested counters share names with top-level lists and folder rows.
    # Capture their skews separately so neither can mask the other.
    below = _field_dict(value, "below")
    with disclosure_boundary() as unreadable:
        below_files = _nonnegative_count(below, "files")
        below_folders = _nonnegative_count(below, "folders")
        nf = "?" if _field_skewed("files") else str(below_files)
        nd = "?" if _field_skewed("folders") else str(below_folders)
    for key in unreadable:
        _record_skew(f"below.{key}")
    has_below = bool(below_files or below_folders or unreadable)
    scope_total = _count_field(value, "total")
    offset = _count_field(value, "offset")
    # Only a scope with nothing in it AND nothing below it is an empty project:
    # a page past the end, or the flat root of a project whose files all live
    # in folders, says where the rows are instead.
    if not files and not folders and not scope_total and not has_below:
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
    if has_below:
        # A direct child is listed, its files aren't: they needn't be "in"
        # an unlisted folder.
        summary += (f"; {nf} file{'' if nf == '1' else 's'}, "
                    f"{nd} folder{'' if nd == '1' else 's'} below "
                    "(not listed: --flat)")
    lines.append(summary)
    # The shared footer says how much of the scope this page shows (#1080).
    footer = None if past_the_end else _paging_footer(value, files, page_unreadable)
    if footer is not None:
        lines.append(footer)
    return "\n".join(lines)


def _project_auto_link_failure(link: Any) -> str | None:
    """Failure status for a loaded view, or None for successful/skipped linking."""
    status = _text_value(link, "status")
    success = _flag_field(link, "success")
    if project_auto_link_failed(status, success):
        return status or "<unknown>"
    return None


@_discloses
def _render_project_load_status_text(value: Any) -> str:
    target = (_text_value(value, "target") or _text_value(value, "project_path")
              or _text_value(value, "project_file_id") or "<unknown>")
    state = "load unconfirmed"
    if _flag_field(value, "already_open"):
        state = "already open"
    elif _flag_field(value, "loaded"):
        state = "loaded"
    text = f"target {state}: {_escape_control_chars(target)}"
    if not _field_present(value, "link"):
        return text + "\nauto-link: not reported"
    link = _field_dict(value, "link")
    failed = _project_auto_link_failure(link)
    if failed:
        return text + f"\nauto-link FAILED: {_escape_control_chars(failed)}"
    status = _text_value(link, "status") or (
        "succeeded" if _flag_field(link, "success") else "<unknown>")
    return text + f"\nauto-link: {_escape_control_chars(status)}"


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
        failed = _project_auto_link_failure(link)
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
            text += f"\nauto-link FAILED: {_escape_control_chars(failed)}"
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
        if value.get("detached"):
            failed = any(isinstance(item, dict) and item.get("error") for item in loaded)
            lines.append("detached loads:" if failed else "queued:")
        else:
            lines.append("loaded:")
        for item in loaded:
            if isinstance(item, dict):
                error = item.get("error")
                notes = _field_list(item, "notes")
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
                        f"- {_escape_control_chars(item.get('path', '<unknown>'))} "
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
                        failure = _project_auto_link_failure(link)
                        if failure:
                            lines.append(f"  auto-link FAILED: {_escape_control_chars(failure)}")
                            if not notes:
                                reason = _text_value(link, "error") or _project_link_message(link)
                                if reason:
                                    lines.append(f"  auto-link note: {_escape_control_chars(reason)}")
                        lines.extend(_rebind_lines(link, changed_only=True))
                        lines.extend(_refused_library_lines(link))
                for note in notes:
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

    for note in _field_list(value, "elf_load_notes"):
        lines.append(f"\t! {_escape_control_chars(str(note))}")

    details = [
        # #996: which bridge answered. `target info` stamps it on the one row;
        # `target list` puts it on the envelope (one header line), so a row
        # without the key renders as before.
        ("instance", value.get("instance")),
        ("target", value.get("target_id")),
        ("view", value.get("view_id")),
        ("kind", value.get("view_name")),
        # Surface analysis_state (full/quick) in text too -- agents gate their
        # survey on it, and on a quick-loaded view it explains an apparently-empty
        # result rather than "empty binary" (#378).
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
    if _field_present(value, "pending_loads"):
        body += pending_load_hint(_row_list(value, "pending_loads"))
    return f"instance: {instance}\n{body}" if instance else body


@_discloses
def _render_target_info_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    return _render_target_summary(value)


def _database_flags_fragment(annotations: Any) -> str:
    """``, opened-from-database=<bool>, restored-from-cache=<bool>`` for the
    existing-annotations line of `target info` (#1036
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
    annotations line of `target info`, so the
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


def _inherited_annotation_lines(annotations: dict[str, Any]) -> list[str]:
    if not _flag_field(annotations, "opened_from_database"):
        return []
    # Only the open-time samples can distinguish inherited annotations from
    # this session's edits. GUI tabs and older bridges may have only live rows.
    captured = _field_present(annotations, "locations_at_open")
    at_open = _field_dict(annotations, "present_at_open")
    samples = _field_dict(annotations, "locations_at_open") if captured else annotations
    prefix = "inherited" if captured else "possibly inherited"
    lines = []
    for counter, locations, label in (
        ("analyst_symbols", "analyst_symbol_locations", "names"),
        ("function_comments", "function_comment_locations", "function docs"),
        ("comments", "comment_locations", "comments"),
    ):
        # Even a counts-only snapshot rules out inheritance for a zero.
        if not captured and _field_present(at_open, counter) and _count_field(at_open, counter) == 0:
            continue
        total = _count_field(at_open if captured else annotations, counter)
        if total <= 0:
            continue
        rows = _row_list(samples, locations)
        if not rows:
            continue
        entries = []
        for row in rows[:8]:
            entry = _text_value(row, "address") or "?"
            name = _text_value(row, "name")
            if counter == "analyst_symbols" or name:
                entry += f" {name or '?'}"
            if counter != "analyst_symbols":
                entry += f": {_text_value(row, 'comment') or '?'}"
                if _flag_field(row, "comment_truncated"):
                    entry += "…"
            entries.append(_escape_control_chars(entry))
        tail = ""
        if total > len(entries):
            # The bridge also caps its samples and may lack some addresses.
            listed = "all" if len(rows) == total else f"{len(rows)} of {total}"
            tail = f" (+{total - len(entries)}; --format json lists {listed})"
        lines.append(f"\t{prefix} {label}: {', '.join(entries)}{tail}")
    return lines


@_discloses
def _render_target_info_annotations_text(value: Any) -> str:
    """Render the #793 annotation counts / provenance block for `target info`.

    Its own function (composed onto `_render_target_info_text` by the command,
    NOT folded into `_render_target_summary`) because `target list` renders every
    row through that summary: folding it in would print a provenance block per
    named target, and the fact this block states is about ONE view.

    The INDENT follows this renderer's own grammar (tab-indented detail lines).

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
    lines.extend(_inherited_annotation_lines(annotations))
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
    live = value.get("live_instances", 0)
    prefix = f"gc ({value['instance_id']})" if value.get("instance_id") else "gc"
    if _flag_field(value, "dry_run") is True:
        count = _stated_count(value, "candidate_count")
        uncertain = _field_list(value, "uncertain_registries")
        action = "would remove at least" if uncertain else "would remove"
        lines = [f"{prefix}: dry run, {action} {count} file{'' if count == '1' else 's'} "
                 f"({live} live instance{'' if live == 1 else 's'} kept)"]
        lines.extend(f"  {_escape_control_chars(path)}" for path in _field_list(value, "candidates"))
        if uncertain:
            lines.append("  incomplete preview: socket binding unknown or endpoint cannot be "
                         "checked passively; cleanup may also affect these registries and their files:")
            lines.extend(f"    {_escape_control_chars(path)}" for path in uncertain)
        return "\n".join(lines)
    if _field_skewed("dry_run"):
        return f"{prefix}: ? dry run unknown"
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
        return f"{prefix}: nothing to reap ({live} live instance{'' if live == 1 else 's'})"
    return (
        f"{prefix}: reaped {logs} log{'' if logs == '1' else 's'}, "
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
            source = item.get("library_source")
            if source == "symbol-version":
                line += " (version requirement)"
            elif source == "namespace":
                line += " (BN namespace)"
            elif source in ("project_link", "external-location"):
                line += " (BN link)"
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
    collapsed = _stated_count(value, "duplicates_collapsed")
    if collapsed != "0":
        note = (f"// {collapsed} duplicate symbol record(s) collapsed "
                "(one row per address + raw name + kind)")
        body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
    # List the file's declared dependencies separately from row attribution.
    unattributed = _nonnegative_count(value, "library_unattributed")
    if unattributed:
        needed = ", ".join(_escape_control_chars(str(lib))
                           for lib in _field_list(value, "needed_libraries"))
        # Older bridges did not send the reason.
        why = _text_value(value, "unattributed_note") or "no symbol version names one"
        note = f"// {unattributed} import(s) carry no library ({_escape_control_chars(why)})"
        if needed:
            note += f"; this binary needs (DT_NEEDED): {needed} (also in `bn target info`)"
        body = note if body == _EMPTY_RESULT else f"{body}\n{note}"
    elif _field_skewed("library_unattributed"):
        note = "// cannot read how many imports carry no library (use --format json)"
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
    # them -- and stated rather than dropped, because a silent drop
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


def _partial_analysis_prefix(value: Any, what: str = "function list/count") -> str:
    """Warn before a partial answer, naming the affected artifact (#437, #820)."""
    if not isinstance(value, dict) or not value.get("partial"):
        return ""
    if value.get("analysis_state") == "unanalyzed":
        return (
            f"WARNING: target is unanalyzed; {what} is partial. "
            "The database restored only a raw container. "
            "Load the original binary with `bn load <binary> --no-bndb`.\n"
        )
    return (
        f"WARNING: target is quick-loaded; {what} is partial. "
        "Run `bn refresh` for full analysis.\n"
    )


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
    """Render a `function list/search --count` result, warning on partial counts.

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
    line = f"{_partial_analysis_prefix(value, what)}{label}: {count}"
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
    display_name unless ``mangled`` (#978). A partial listing is
    prefixed with a warning so the page isn't mistaken for the whole binary (#437)."""
    page_key = "items" if _field_declared(value, "items") else "functions"
    body = _partial_analysis_prefix(value) + _render_paged_list_text(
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
            if _flag_field(s, "ambiguous"):
                note = _text_value(s, "note")
                lines.append(f"  {s.get('symbol')}: present, ambiguous (counts unknown)"
                             + (f" -- {note}" if note else ""))
                continue
            refs = s.get("code_ref_count")
            callers = s.get("caller_function_count")
            partial = _flag_field(s, "truncated")
            if refs is None or callers is None or (partial and not refs):
                counts = "counts unknown"
            else:
                counts = f"{refs} code refs across {callers} fn(s)"
            if partial:
                counts = f"TRUNCATED scan (partial): {counts}"
            line = f"  {s.get('symbol')}: {counts}  @ {s.get('address', '?')}"
            if s.get("target_kind") == "string":
                string_targets += 1
                line += " [string]"
            ambiguity = _field_dict(s, "ambiguous_symbol")
            if ambiguity:
                line += f" -- ambiguous: {ambiguity.get('note')}"
            if partial and (note := _text_value(s, "scan_note")):
                line += f" -- {note}"
            lines.append(line)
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

    lines = [f"xrefs to {value.get('address', '<unknown>')} ({total_code} code, {total_data} data)"
             f"{_stub_callers_note(value)}", ""]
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
    # empty list read as "no callers". Both reads go through the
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
def _render_callsites_text(value: Any, *, prefer_caller_static: bool = False,
                           mangled: bool = False, scoped: bool = True, compact: bool = False) -> str:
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
    site_note = _text_value(value, "note")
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
        tail = row.get("call_kind") == "tailcall"
        caller_static = "null" if tail else row.get("caller_static", "<unknown>")
        containing_name = _shown_name(containing, mangled=mangled) or "<unknown>"
        if compact:
            site = f"null [tailcall @ {call_addr}]" if tail else caller_static
            statement = _text_value(row, "hlil_statement")
            if not statement:
                reason = _text_value(row, "hlil_statement_reason")
                statement = f"null ({reason})" if reason else "null"
            if _field_dict(row, "arity"):
                statement += " [check arity]"
            if _field_dict(row, "callee_variadic").get("is_variadic"):
                statement += " [variadic]"
            blocks.append(_escape_control_chars(
                f"{site} | {containing_name} @ {containing.get('address', '<unknown>')} | {statement}"))
            continue
        call_index = row.get("call_index")
        kind_tag = "  [tailcall]" if tail else ""
        # #979: every label is the row's JSON key, so a filter written from the
        # text (`.containing_function`, `.hlil_statement`) finds the field.
        primary = (
            f"caller_static {caller_static} | call_addr {call_addr}{kind_tag}"
            if prefer_caller_static
            else f"call_addr {call_addr} | caller_static {caller_static}{kind_tag}"
        )
        # #978: the demangled display name, the spelling decompile prints.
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
    body = ("\n" if compact else "\n\n").join(block for block in blocks if block)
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
        # read as "not called".
        note = (
            "note: the caller scan was incomplete "
            f"({caller_scan_note}); the callsites above are a lower bound, not the "
            "whole set"
        )
        body = f"{body}\n\n{note}" if body else note
    if not blocks and not body:
        body = _empty_result("callsites")
    if site_note:
        body += f"\n\nnote: {site_note}"
    if data_ref_note:
        body = f"{body}\n\n{data_ref_note}" if body else data_ref_note
    return body


def _callsites_data_ref_note(raw_count: Any, raw_refs: Any, raw_objects: Any = None,
                             raw_census: Any = None) -> str | None:
    """Data storage is not a recovered indirect caller; offer bounded next reads."""
    if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count <= 0:
        return None
    refs = [str(r) for r in _field_list({"callee_data_refs": raw_refs}, "callee_data_refs")]
    # #1018 item 1: sized ELF `_ZTV`/`_ZTC` objects holding a location -- a
    # label from the symbol extent only.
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
        if ref in objects:
            inside = objects[ref]
            what = (f"inside {inside[0]}" if len(inside) == 1
                    else f"inside overlapping ELF objects {', '.join(inside)}")
            lines.append(f"  {ref}: {what} by ELF symbol size; inspect references to "
                         f"this data location with "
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
                        f"{_shown_name(target, mangled=mangled) or '?'}"
                        + (" (import) " if target.get("kind") == "import" else "")
                        + f"@{target.get('address')}"
                        for target in map(_as_dict, resolved))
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


@_discloses
def _render_type_list_text(value: Any) -> str:
    # Paged envelope ({items,total,...}) -> render the page + the shared footer;
    # a bare list falls through to the per-item body below (back-compat) (#131).
    # #820: the partial-analysis warning goes on the ENVELOPE branch only -- the
    # recursive call is handed the bare `items` list, which carries no state (and
    # could not: a list has no place to record it), so it cannot double-prefix.
    if _field_declared(value, "items"):
        return _partial_analysis_prefix(value, "type list") + _render_paged_list_text(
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
    # #969: per-import library attribution, aggregated. Shown only when
    # at least one import IS attributed:
    # a lone "(unattributed)" row restates the total and says nothing.
    by_library = _field_dict(value, "by_library")
    if any(lib != "(unattributed)" for lib in by_library):
        lines.append("")
        sources = _field_dict(value, "by_library_source")
        if _field_present(sources, "project_link") or _field_present(sources, "external-location"):
            lines.append("by library (BN namespace, symbol version requirement or BN link):")
        else:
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
    blocks = _field_list(value, "blocks")
    for block in blocks:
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
    if "total_blocks" in value:
        total = _stated_count(value, "total_blocks")
        matched = _stated_count(value, "matched_blocks")
        offset = _stated_count(value, "offset")
        returned = _stated_count(value, "returned")
        window = _field_list(value, "address_window")
        if window or offset != "0" or returned != total or "?" in (total, matched, returned):
            scope = f"{matched} in window {':'.join(map(str, window))}" if window else matched
            line = (f"// showing {returned} block(s) from offset {offset} of {scope} "
                    f"(function has {total})")
            if _flag_field(value, "has_more") and "?" not in (offset, returned) and blocks:
                line += f"; rerun with --offset {int(offset) + len(blocks)} for the next page"
            parts.extend(("", line))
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
            note = f"note: resolved '{entry.get('name')}' {how} @ {entry.get('address')}"
            slot = _text_value(entry, "import_address")
            if slot:
                note += f" (local definition, not the import slot @ {slot})"
            notes.append(note)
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
    """Render named data symbols with the shared page footer."""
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
    footer = _paging_footer(value, syms, _field_skewed("items"))
    return body if footer is None else f"{body}\n\n{footer}"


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

    lines = [
        f"cli version: {value.get('cli_version', '<unknown>')}",
        f"cli source: {_escape_control_chars(value.get('cli_package_dir', '<unknown>'))} "
        f"(build {value.get('cli_build_id') or '<unknown>'})",
    ]
    if value.get("cwd_checkout_differs"):
        lines.append(
            f"note: this bn runs {_escape_control_chars(value['cli_source_dir'])}; "
            f"the current directory is in checkout {_escape_control_chars(value['cwd_checkout'])} "
            "(use `uv run bn`)"
        )
    if value.get("sticky_instance_status") in ("missing", "unreachable"):
        lines.append(
            f"note: this project's sticky pin {value['sticky_instance']!r} is "
            f"{value['sticky_instance_status']}. {session_state.STICKY_INSTANCE_ADVICE}"
        )
    lines.extend([
        f"plugin source: {value.get('plugin_source_dir', '<unknown>')}",
        f"plugin install: {value.get('plugin_install_dir', '<unknown>')}",
        f"plugin source build: {value.get('plugin_source_build_id', '<unknown>')}",
        f"plugin install build: {value.get('plugin_install_build_id', '<unknown>')}",
        "",
        "instances:",
    ])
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
                f"  stale: loaded engine code (bridge package modules) does not match {reference} -- "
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
    the payload already carries is left alone."""
    if not isinstance(value, dict):
        return value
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
# The text renderer has to name the CAUSE too, and the summary carries no
# separate key for it, because the key set IS the #685 contract. So the cause
# travels in `first_error` and the renderer reads it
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
    target_id: str | None = None,
    proto_residue: bool = False,
    default_error: str = "mutation failed",
    unmeasured_cause: str = "this op reported no results[] rows",
    unusable: bool = False,
    overlapping_functions: Sequence[dict[str, Any]] = (),
    declared_types: dict[str, Any] | None = None,
    replaced_members: Sequence[dict[str, Any]] = (),
    kept_library_imports: Sequence[str] = (),
    fallthrough_entries: Sequence[dict[str, Any]] = (),
    preview_skipped: Sequence[dict[str, Any]] = (),
    reverted: int = 0,
    function_deletions: Sequence[dict[str, Any]] = (),
    resolved_symbols: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """The ONE compact-status schema every mutation summary emits (#685).

    The callers differ only in their INPUTS: `_mutation_summary` derives its
    counts from `results[]`, while an op such as `project link` reports through
    its own counters. Everything that must not drift between them lives here -- the key
    set, the `ok`/`success` mirroring (#447), the `first_error` fallbacks, the
    `dirty_after` rule and the conditional residue key (#630). A key change is a
    contract change.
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
    # changes LIVE. That rule belongs to the ONE compact-status schema, so it
    # belongs HERE and not in one caller: a
    # generic PREVIEW whose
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
    if target_id:
        summary["target_id"] = target_id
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
    # instead (the shape `_project_link_summary` handles) and forgot to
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
    # because the sibling callers of the one builder derive it that way
    # (`_project_link_summary`: `measured = (not unreadable and ...`) and the two
    # answering `measured` differently for the same defect is the same drift
    # #685 exists to close, one key over from `ok` (#619/#685).
    unmeasured = not results or bool(unreadable)
    return _build_mutation_summary(
        target_id=_text_value(value, "target_id"),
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
        target_id=_text_value(value, "target_id"),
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
    for entry in _row_list(value, "fallthrough_entries"):
        line += (f"\nwarning: {_text_value(entry, 'address') or '<unknown>'}: preceding word "
                 f"decodes as a fall-through instruction at {_text_value(entry, 'fallthrough_from') or '<unknown>'}; "
                 "may be mid-function")
    for deletion in _row_list(value, "function_deletions"):
        line += (f"\nfunction delete {_text_value(deletion, 'address')}: "
                 f"{_text_value(deletion, 'message')}")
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


def _mutation_failure_banner(value: dict[str, Any], failed: Sequence[dict[str, Any]],
                             *, preview: bool) -> str:
    """Report the failed phase without assuming a rollback took place."""
    reverted = _flag_field(value, "rolled_back")
    prefix = "preview " if preview else ""
    if reverted is False or any(row["status"] == "rollback_failed" for row in failed):
        return f"{prefix}rollback failed: the view may be left modified"
    if reverted is None:
        return "preview failed" if preview else "mutation failed"

    head = f"{prefix}rolled back"
    phase = _text_value(value, "failure_phase")
    if phase is None and _field_list(value, "kept_library_imports"):
        # An import alone can fail a preview without an apply or readback
        # failure, and those imports survive even a successful undo.
        return "preview failed: library imports retained" if preview else "mutation failed: library imports retained"
    if phase is None and failed:
        # Standalone function creation and older bridges only have statuses.
        phase = ("verification" if any(row["status"] == "verification_failed" for row in failed)
                 else "apply")
    if phase == "verification":
        return f"{head}: verification failed" if preview else f"{head}: live verification failed"
    return f"{head}: apply failed" if phase == "apply" else head


@_discloses
def _render_mutation_text(value: Any, *, full_diffs: bool = False) -> str:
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
            lines.append(_mutation_failure_banner(value, failed, preview=preview))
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

    imported = dict.fromkeys(str(name) for row in results
                             for name in _field_list(row, "imported_from_library"))
    if imported:
        lines.append("imported from a type library: " + ", ".join(imported))
    kept = _kept_library_imports(value, results)
    if kept:
        lines.append("kept library imports (a rollback cannot remove them): " + ", ".join(kept))

    # "What landed" detail so a verified mutation confirms itself without a
    # follow-up read: the live prototype for each set_prototype. Emitted per
    # result (not only single-op batches) so a mixed batch still surfaces it.
    if not failed:
        for item in results:
            if item.get("op") == "set_prototype" and not _is_failed_status(item):
                lines.extend(_set_prototype_detail(item))

    # Type and direct detail are independent: a mixed batch shows BOTH the type's
    # size/field delta + blast radius AND the direct ops' affected-function diffs.
    # Inline, the blast radius replaces a wall of type-referencing callers.
    # A detailed preview file also includes their individual diffs.
    if has_type_op:
        lines.extend(_types_affected_lines(value))
        blast = _blast_radius_line(value)
        if blast:
            lines.append(blast)
    show_reflow = has_type_op and preview and full_diffs
    if has_direct_op or show_reflow:
        affected_functions = [a for a in (_field_list(value, "affected_functions")) if isinstance(a, dict)]
        changed_functions = [
            a for a in affected_functions
            if a.get("changed") and (not has_type_op or show_reflow or a.get("direct"))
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
                "install source itself.\n")
    return f"Plugin not installed: {value.get('destination')}\n"


@_discloses
def _render_skill_uninstall_text(value: Any) -> str:
    if not isinstance(value, dict):
        return _render_fallback_text(value)
    removed = _field_list(value, "removed_destinations")
    sources = _field_list(value, "install_source_destinations")
    if removed:
        text = "Removed skills:\n" + "".join(f"- {dest}\n" for dest in removed)
    elif sources:
        text = "Nothing removed.\n"
    else:
        text = "No installed bn skills found.\n"
    if sources:
        text += ("Left in place (the install source itself):\n"
                 + "".join(f"- {dest}\n" for dest in sources))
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

    return "\n".join(lines) + "\n"

