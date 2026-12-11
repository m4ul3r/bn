from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ..cli import (_call, _effective_limit, _int_or_hex, _non_negative_int, _pick,
                   _positive_int, _refuse_count_only_slices, arg, command,
                   mangled_arg, mutex, query_args, read_text_input)
from ..formatters import (
    _discloses,
    _field_skewed,
    _nonnegative_count,
    _render_data_symbols_text,
    _render_data_vars_text,
    _render_imports_summary_text,
    _render_mangled_name_address_list_text,
    _render_name_address_list_text,
    _render_py_exec_text,
    _render_read_escaped_text,
    _render_read_text,
    _render_sections_text,
    _render_resolved_symbol_notes,
    _render_strings_narrowed_mangled_text,
    _render_strings_narrowed_text,
    _render_strings_mangled_text,
    _render_strings_text,
    _stated_count,
)
from ..transport import BridgeError, unwrap_result


@_discloses
def _strings_count_text(value: Any) -> str:
    """The `strings --count` line, with the filter's denominator (#795).

    `Total strings: 30` from a `--probable-format-strings` run said nothing about
    the 1329 strings the filter dropped, so the denominator cost a SECOND
    unfiltered invocation. Mirrors `_imports_count_text`'s excluded-count tail:
    the bridge's own `filtered` count is disclosed parenthetically when it is
    non-zero, and the line is unchanged on an unfiltered dump.

    Both numbers are read through the COUNT CHOKE POINT, which is the same
    reading `_render_strings_text` gives them one surface over (#619 review).
    An `isinstance(int)` test here was a second decider over a question this
    codebase already answers, and it answered wrong in both directions: a
    producer that spells counts as text (`"1329"`) had its disclosure dropped
    entirely -- reinstating the extra invocation #795 removed -- while `bool` IS
    an `int`, so `filtered: true` rendered "(True filtered out by the active
    filters)". The headline goes through `_stated_count` for the same reason it
    does everywhere else: `Total strings: 0` fabricated from an unreadable
    counter reads byte-identically to an empty binary. The denominator goes
    through the CARDINALITY reader the listing surface uses, so a filter that
    claims to have dropped a negative number of strings is disclosed rather
    than restated as a quantity (#795 round-5 review)."""
    line = f"Total strings: {_stated_count(value, 'count')}"
    dropped = _nonnegative_count(value, "filtered")
    if dropped:
        line += f" ({dropped} filtered out by the active filters"
        # #1037 item 2: how many of those a --query dropped as metadata noise.
        noise = _nonnegative_count(value, "noise_dropped")
        if noise:
            line += (f"; {noise} of them in code bytes or linker metadata, "
                     f"listed with --include-noise")
        line += ")"
    elif _field_skewed("filtered"):
        # The same wording the listing surface uses, so one payload cannot be
        # described two ways depending on which flag the caller passed.
        line += ("\n// the payload's filtered-string count is not a number that "
                 "can be read (use --format json)")
    return line


@command("strings", help="List or search strings", target=True, paged=True,
         fanout=True,
         args=[
             *query_args("Substring to search for (or a regex with --regex); omit to list all"),
             mangled_arg("Name `--with-xrefs` functions by their raw (mangled) C++ "
                         "symbol names instead of demangled display names; JSON "
                         "always carries both"),
             arg("--regex", action="store_true", default=False,
                 help="Interpret the query as a case-insensitive regular expression"),
             arg("--min-length", type=_non_negative_int, default=None,
                 help="Exclude strings shorter than N characters (decoded code points, "
                      "not storage bytes: a UTF-16/UTF-32 string counts its characters). "
                      "Filters BN's existing list; cannot lower its discovery minimum "
                      "(analysis.limits.minStringLength, often 4). For shorter strings "
                      "use `bn read <addr> <len> --encoding escaped`."),
             arg("--max-length", type=_non_negative_int, default=None,
                 help="Exclude strings longer than N characters (decoded code points; "
                      "drops long resource/blob data)"),
             arg("--section",
                 help="Only include strings in this section (e.g. .rodata, .rdata)"),
             arg("--no-crt", action="store_true", default=False,
                 help="Heuristic filter: exclude likely CRT/locale strings (platform-biased, best-effort)"),
             arg("--probable-format-strings", action="store_true", default=False,
                 help="Keep only strings that plausibly are C printf format strings "
                      "(validate the %% sequences against the printf directive grammar "
                      "instead of raw substring matching); annotate each with its "
                      "directives and code-xref count. Labels candidates, does NOT "
                      "assert a format-string vulnerability."),
             arg("--count", action="store_true", default=False,
                 help="Show the matching string count instead of listing"),
             arg("--with-xrefs", action="store_true", default=False,
                 help="Annotate each listed string with the functions that reference "
                      "it (code refs; first 8 per row plus the total), so a filtered "
                      "string set maps to its users in one call"),
             arg("--include-noise", action="store_true", default=False,
                 help="With --query, keep matches in code bytes and linker metadata "
                      "(.dynstr import names, .symtab, .text, ...); they are dropped "
                      "from a --query by default, and the listing counts them"),
         ],
         estimable=True)
def _strings(args: argparse.Namespace) -> int:
    args.query = _pick(args.query, args.query_flag, "strings query", required=False)
    common = {
        "query": args.query,
        "min_length": args.min_length,
        "max_length": args.max_length,
        "section": args.section,
        "no_crt": args.no_crt,
        "regex": bool(args.regex),
        "probable_format_strings": bool(args.probable_format_strings),
        "include_noise": bool(args.include_noise),
    }
    if args.count:
        _refuse_count_only_slices(args, command="strings")
        return _call(
            args,
            "strings",
            {**common, "count_only": True},
            require_target=True,
            text_renderer=_strings_count_text,
            stem="strings-count",
            regex_hint_query=args.query,
        )
    # Bridge-authoritative paging (#122): forward the real limit/offset so the
    # bridge returns the page WITH the true total in a {items, total, ...}
    # envelope, matching function list/search. paged_spill keeps the
    # "--limit/--offset to page" spill hint without the client-side limit+1 probe.
    # The "narrow your noisy dump" tip is part of the rendered result (M-12):
    # `_render_strings_text` names the sections that actually contributed noise
    # from the bridge's `noise_sections`, so it cannot blame `.dynsym/.symtab`
    # on a static file that has none, and it never precedes a failure. Under a
    # filter the caller chose, the renderer states where the matches sit rather
    # than recommending the flag already in use (`--section` leaves the bridge's
    # noise counters empty, so it needs no flag here).
    narrowed = (args.query is not None or args.min_length is not None
                or args.max_length is not None or args.no_crt
                or args.probable_format_strings)
    return _call(
        args,
        "strings",
        {
            **common,
            "offset": args.offset,
            "limit": _effective_limit(args),
            "with_xrefs": bool(args.with_xrefs),
        },
        require_target=True,
        text_renderer=(
            (_render_strings_narrowed_mangled_text if args.mangled
             else _render_strings_narrowed_text) if narrowed
            else (_render_strings_mangled_text if args.mangled else _render_strings_text)),
        page_label="strings",
        paged_spill=True,
        stem="strings",
        regex_hint_query=args.query,
        # #1037 review: the clipped row's `bn read` must run as printed.
        route_rendered_commands=True,
    )


@_discloses
def _imports_count_text(value: Any) -> str:
    """The `imports --count` line, with the filter's excluded-count tail.

    The sibling `_strings_count_text` is modelled on this line, and #795's
    round-2 review found the model was the defective one: `isinstance(int)` is a
    SECOND decider over a question the count choke point already answers, and it
    gets all three of the same shapes wrong. `bool` IS an `int`, so
    `self_defined_excluded: true` rendered "(True self-defined excluded)" -- a
    flag printed as a quantity; a producer that spells counts as text dropped
    the tail entirely; and the headline was interpolated raw, so a container
    landed in the line as a Python repr. Both numbers go through the choke
    point, under the boundary that discloses what it could not read (#619) --
    and the excluded count through the ONE reader the paged listing and the
    `--summary` card share, so the three surfaces cannot decide it three ways
    (#795 round-4 review, where this line alone stated a negative count).
    """
    line = f"Total imports: {_stated_count(value, 'count')}"
    excluded = _nonnegative_count(value, "self_defined_excluded")
    if excluded:
        line += f" ({excluded} self-defined excluded)"
    elif _field_skewed("self_defined_excluded"):
        line += ("\n// the payload's self-defined-excluded count is not a number "
                 "that can be read (use --format json)")
    return line


def _plain_count_text(label: str, value: Any) -> str:
    """A `--count` line that states ONE number and nothing else.

    The three surfaces below were inline `lambda value: f"{label}:
    {value.get('count', 0)}"` renderers -- the raw read this module's two other
    count lines were just taken off, and invisible to any guard because a
    lambda has no name to probe. One named renderer each, all reading through
    the choke point, so every `--count` line in the module answers the same way
    and a new one cannot be written as a lambda without tripping the guard in
    `tests/test_cli_misc.py` (#619/#795)."""
    return f"{label}: {_stated_count(value, 'count')}"


@_discloses
def _exports_count_text(value: Any) -> str:
    return _plain_count_text("Total exports", value)


@_discloses
def _sections_count_text(value: Any) -> str:
    return _plain_count_text("Total sections", value)


@command("imports", help="List imports", target=True, paged=True,
         fanout=True,
         args=[arg("--summary", action="store_true", default=False,
                   help="Show aggregate counts by namespace and kind instead of the full list"),
               arg("--count", action="store_true", default=False,
                   help="Show the total import count instead of listing"),
               *query_args("Filter to imports matching this substring (or regex with --regex) "
                           "against name/raw_name/library, e.g. a sink sweep"),
               arg("--regex", action="store_true", default=False,
                   help="Treat the query as a case-insensitive regex (alternation for sink families)"),
               arg("--include-got", action="store_true", default=False,
                   help="Include GOT-slot (address) entries that duplicate a PLT import "
                        "(collapsed by default)"),
               arg("--with-callers", action="store_true", default=False,
                   help="Annotate each listed import with the functions that call it "
                        "(BN's recorded code refs; first 8 per row plus the total), so "
                        "an import set maps to its callers in one call")],
         estimable=True)
def _imports(args: argparse.Namespace) -> int:
    query = _pick(args.query, args.query_flag, "imports query", required=False)
    regex = bool(getattr(args, "regex", False))
    if args.count:
        # #767: --summary and the paging flags vanished silently here; refuse by
        # name instead of returning a number the flags did not shape.
        _refuse_count_only_slices(args, command="imports")
        return _call(
            args,
            "imports",
            {"count_only": True, "include_got": bool(args.include_got),
             "query": query, "regex": regex},
            require_target=True,
            text_renderer=_imports_count_text,
            stem="imports-count",
        )
    summary_mode = bool(args.summary)
    if summary_mode:
        # #872: the summary is ONE aggregate object, so --limit/--offset were
        # forwarded to a bridge that cannot apply them and vanished there --
        # the same accepts-and-discards shape #767/#768 refused for --count.
        _refuse_count_only_slices(args, command="imports", mode="--summary")
    # Summary is a single aggregate object, so it ignores paging entirely. The
    # full list (often 500+ entries on firmware libs) pages bridge-side like
    # strings/function list, returning a {items, total, ...} envelope (#122).
    params = {"summary": summary_mode, "include_got": bool(args.include_got),
              "query": query, "regex": regex}
    if not summary_mode:
        params["offset"] = args.offset
        params["limit"] = _effective_limit(args)
        params["with_callers"] = bool(args.with_callers)
    return _call(
        args,
        "imports",
        params,
        require_target=True,
        text_renderer=_render_imports_summary_text if summary_mode else _render_name_address_list_text,
        page_label="imports",
        # Only the list path pages; the summary aggregate has no remainder to
        # hint about, so it does not opt into the paging spill hint.
        paged_spill=not summary_mode,
        stem="imports-summary" if summary_mode else "imports",
    )


_EXPORT_ARGS = [
    arg(
        "--count",
        action="store_true",
        default=False,
        help="Count global/weak definitions from any symbol table, not loader-visible exports",
    ),
    mangled_arg(),
]


@command(
    "exports",
    help="List global/weak definitions from any symbol table, not loader-visible exports",
    target=True,
    paged=True,
    fanout=True,
    args=_EXPORT_ARGS,
         estimable=True
)
@command(
    "exports",
    "list",
    help="List global/weak definitions from any symbol table, not loader-visible exports "
         "(alias for `exports`)",
    target=True,
    paged=True,
    fanout=True,
    args=_EXPORT_ARGS,
         estimable=True
)
def _exports(args: argparse.Namespace) -> int:
    if args.count:
        _refuse_count_only_slices(args, command="exports")
        return _call(
            args,
            "list_exports",
            {"count_only": True},
            require_target=True,
            text_renderer=_exports_count_text,
            stem="exports-count",
        )
    params = {"offset": args.offset, "limit": _effective_limit(args)}
    return _call(
        args,
        "list_exports",
        params,
        require_target=True,
        text_renderer=(_render_mangled_name_address_list_text if args.mangled
                       else _render_name_address_list_text),
        page_label="exports",
        paged_spill=True,
        stem="exports",
    )


@command("sections", help="List binary sections with address ranges and permissions", target=True,
         fanout=True,
         paged=True, args=[*query_args(
                               "Filter by a substring of the section name OR its semantics "
                               "label (e.g. 'code' matches .text=ReadOnlyCode); broadens to "
                               "all matching-semantics sections, not just name matches"),
                           arg("--count", action="store_true", default=False,
                               help="Show the section count instead of listing")],
         estimable=True)
def _sections(args: argparse.Namespace) -> int:
    query = _pick(args.query, args.query_flag, "sections query", required=False)
    if args.count:
        _refuse_count_only_slices(args, command="sections")
        return _call(
            args,
            "sections",
            {"query": query, "count_only": True},
            require_target=True,
            text_renderer=_sections_count_text,
            stem="sections-count",
        )
    # Bridge-authoritative paging (#122): forward the real limit/offset so the
    # bridge returns the {items, total, ...} envelope with the true total.
    return _call(
        args,
        "sections",
        {"query": query, "offset": args.offset, "limit": _effective_limit(args)},
        require_target=True,
        text_renderer=_render_sections_text,
        page_label="sections",
        paged_spill=True,
        stem="sections",
    )


@command("data", "vars",
         help="Typed data variables in the half-open address window [start, end), "
              "or the one variable at --at",
         target=True,
         prefer_when="you want BN's typed view of a data region (widths, decoded values, "
                     "pointer targets), not raw bytes; `read` gives the raw bytes",
         see_also=("read", "sections", "data symbols"),
         args=[
             arg("--end", default=None, metavar="ADDR|NAME",
                 help="Window end, exclusive (hex 0x.., decimal or a symbol name); "
                      "needs --start"),
             arg("--limit", type=_positive_int, default=None, metavar="N",
                 help="Maximum rows to return (default 400); when truncated the result "
                      "sets has_more and text mode prints a --start resume hint"),
         ],
         mutex_groups=[
             # #1042 item 2: `--at NAME` is the one-variable question ("what does
             # sock_path point at?") that used to need a hand-built window.
             mutex(True,
                   arg("--at", default=None, metavar="ADDR|NAME",
                       help="The data variable that starts at this address, symbol name "
                            "or rendered data_<hex> name"),
                   arg("--start", default=None, metavar="ADDR|NAME",
                       help="Window start, inclusive (hex 0x.., decimal or a symbol "
                            "name); needs --end")),
         ],
         estimable=True)
def _data_vars(args: argparse.Namespace) -> int:
    if args.at is not None and args.end is not None:
        raise BridgeError("data vars --at takes no --end: it names one variable")
    if args.start is not None and args.end is None:
        raise BridgeError("data vars --start needs --end (or pass --at for one variable)")
    if args.end is not None and args.start is None:
        raise BridgeError("data vars --end needs --start (or pass --at for one variable)")
    params: dict[str, Any] = {"limit": args.limit}
    if args.at is not None:
        params["at"] = args.at
    else:
        params.update(start=args.start, end=args.end)
    return _call(
        args,
        "data_vars",
        params,
        require_target=True,
        text_renderer=_render_data_vars_text,
        stem="data-vars",
    )


@command("data", "symbols",
         help="List named data symbols (address + name), including internal ones "
              "the exports list omits. Every page rescans the full population; "
              "use --out FILE without --limit for one whole-set request",
         target=True,
         paged=True,
         prefer_when="you need addressable data globals (including renamed/internal ones); "
                     "`exports` filters definitions by global/weak binding, not loader visibility",
         see_also=("exports", "data vars"),
         args=[*query_args("Only symbols whose name contains this text (case-insensitive)")],
         estimable=True)
def _data_symbols(args: argparse.Namespace) -> int:
    # #682 item 1: paged like every sibling list read. This command used to
    # hand-roll --limit/--offset with `default=None`, i.e. build and serialize
    # EVERY data symbol unless told otherwise; on a large view that was the
    # read lock held for the whole build, the inverse of what this read-locked
    # family exists for. The page is the default now, and a caller who
    # genuinely wants the whole set asks for it with a large --limit -- or with
    # --out, which `_effective_limit` deliberately uncaps (#165) so a
    # full-body export is not silently capped at the page.
    #
    # That uncap must be spelled OUT on the wire: the bridge op defaults an
    # omitted `limit` to the same 100-row page (so the direct programmatic
    # caller the issue names is bounded too), and `"all"` is its explicit
    # whole-set request. Omitting the key would now cap the `--out` export.
    # The token is deliberately not `0`: a caller-visible zero already means
    # "the schema, not the rows" everywhere else in this repo.
    limit = _effective_limit(args)
    params: dict[str, Any] = {"offset": args.offset, "limit": "all" if limit is None else limit}
    query = _pick(args.query, args.query_flag, "data symbols query", required=False)
    if query:
        params["query"] = query
    return _call(
        args,
        "data_symbols",
        params,
        require_target=True,
        text_renderer=_render_data_symbols_text,
        page_label="data symbols",
        paged_spill=True,
        stem="data-symbols",
    )


@command("read", help="Read raw bytes at an address", target=True,
         args=[
             arg("address", nargs="?",
                 help="Address to read from (hex 0x.. or decimal), or a symbol name / "
                      "rendered data_<hex> name, resolved like `xrefs` resolves it"),
             arg("length_pos", nargs="?", metavar="length", type=_int_or_hex,
                 help="Number of bytes to read (same as --length: `bn read ADDR LEN`)"),
             arg("--address", dest="address_flag", default=None,
                 help="Address to read from (alias for the positional)"),
             arg("--length", "--size", dest="length", default=None, type=_int_or_hex,
                 help="Number of bytes to read (decimal or hex 0x..; --size is an alias; default 16)"),
             arg("--encoding", choices=("hex", "escaped", "bytes"), default="hex",
                 help="Byte payload encoding: hex hexdump (default); escaped, the bytes "
                      "as a quoted C-escaped string (\\0, \\n, \\xHH; one unambiguous "
                      "escape per byte, octal before a digit), so the NULs between short "
                      "strings stay visible; or raw "
                      "bytes, for redirection or --out (NULs are invisible on a terminal)"),
         ],
         estimable=True)
def _read(args: argparse.Namespace) -> int:
    # #972: `bn read ADDR LEN` -- the second positional is the length. It is
    # only ever the SECOND slot: `bn read --address A N` keeps reading N as a
    # (conflicting) address, so a typo'd address is never silently turned into
    # a byte count.
    address = _pick(args.address, args.address_flag, "read address")
    length = _pick(args.length_pos, args.length, "read length", required=False)
    args.length = 16 if length is None else length
    if args.encoding == "bytes":
        return _read_raw_bytes(args, address)
    return _call(
        args,
        "read",
        {"address": address, "length": args.length},
        require_target=True,
        # #971: a text face only; `--format json` already carries the exact
        # bytes in `hex`.
        text_renderer=(_render_read_escaped_text if args.encoding == "escaped"
                       else _render_read_text),
        stem="read",
    )


def _read_raw_bytes(args: argparse.Namespace, address: str) -> int:
    from .. import cli

    target = cli._resolve_target(args, require_target=True, allow_implicit_target=True)
    response = cli.send_request(
        "read",
        params={"address": address, "length": args.length},
        target=target,
        instance_id=getattr(args, "instance", None),
    )
    result = unwrap_result(response, "read")
    hex_payload = result.get("hex") if isinstance(result, dict) else None
    if not isinstance(hex_payload, str):
        raise BridgeError("bridge returned malformed read response (missing 'hex' payload)")
    try:
        data = bytes.fromhex(hex_payload)
    except ValueError:
        raise BridgeError("bridge returned malformed read response (invalid hex payload)") from None
    # #827 item 4 review: the bridge marks a PARTIAL read in the payload
    # (`capped` and/or `short_read`, plus `requested_length` and a `note`). The
    # hex renderer prints that note, but THIS path returns the bytes themselves
    # -- and a dump quietly shorter than the window the caller asked for is the
    # "bounded read that reads as the whole window" failure the note exists to
    # prevent, on the one path documented for piping a blob into another tool.
    # Both markers, not just the cap: a short read is the same dump with the
    # same consequence, and disclosing one of the two taught a reader that
    # silence here means a complete window. Disclose on stderr (stdout IS the
    # payload) and carry the markers into the --out summary.
    partial_fields: dict[str, Any] = {}
    # `result` is known to be a dict here: a non-dict one cannot carry the
    # string `hex` the refusal above requires.
    if result.get("capped") or result.get("short_read"):
        partial_fields = {key: True for key in ("capped", "short_read") if result.get(key)}
        if result.get("requested_length") is not None:
            # Absent rather than `null`: the summary states what the caller
            # asked for, and a bridge that did not send it has nothing to state.
            partial_fields["requested_length"] = result["requested_length"]
        note = str(result.get("note") or f"partial read: {len(data)} bytes returned")
        print(f"note: {note}", file=sys.stderr)
    # #1042 review: `address` is the ADDRESS the bytes were read from -- the
    # bridge's resolved hex -- never the name the caller typed; that name is in
    # `resolved_symbol` below.
    resolved_address = result.get("address")
    summary = {"kind": "bytes",
               "address": resolved_address if isinstance(resolved_address, str) else address,
               "length": len(data), **partial_fields}
    # #1042 item 2: stdout IS the payload here, so how a name resolved goes to
    # stderr, beside the partial-read note, and into the --out summary.
    resolved_notes = _render_resolved_symbol_notes(result)
    if resolved_notes:
        print(resolved_notes, file=sys.stderr)
    if isinstance(result.get("resolved_symbol"), dict):
        summary["resolved_symbol"] = result["resolved_symbol"]
    if getattr(args, "estimate_output", False):
        # #796: this is `read`'s SECOND emit path, and the flag has to mean the
        # same thing on it. `_call` -> `_render_result` implements the preflight
        # for the `--encoding hex` half; this branch returns above that call, so
        # asking here is the only place the raw-byte payload can be measured
        # instead of written. `--out` is refused beside the flag by the parser's
        # own mutually exclusive group, so there is no destination to resolve.
        from ..output import estimate_bytes_result

        estimate = estimate_bytes_result(
            data,
            fmt=args.format,
            summary=summary,
            rerun_hint=cli._slice_hint_for_args(args, args.format),
        )
        sys.stdout.write(estimate.rendered)
        return 0
    if args.out:
        from ..output import write_bytes_result

        result = write_bytes_result(
            data,
            out_path=args.out,
            fmt=args.format,
            summary=summary,
            provenance={
                "target": target,
                "instance": cli._answering_instance(response, getattr(args, "instance", None)),
            },
        )
        sys.stdout.write(result.rendered)
    else:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    return 0


@command("py", "exec", help="Execute a Python snippet", target=True,
         args=[arg("code_pos", nargs="?", metavar="CODE",
                   help="Inline Python code (positional; same as --code)"),
               arg("--no-target", action="store_true",
                   help="Run with `bv` = None, without resolving a target: works with no "
                        "target open, e.g. to close a GUI first-run dialog")],
         mutex_groups=[
             mutex(False,
                   arg("--script", type=Path, help="Read Python code from a file"),
                   arg("--code", help="Inline Python code"),
                   arg("--stdin", action="store_true")),
         ])
def _py_exec(args: argparse.Namespace) -> int:
    # Accept a bare positional as the code (the natural `bn py exec '<code>'`
    # form the skill examples imply), in addition to --code/--script/--stdin (#197).
    pos = getattr(args, "code_pos", None)
    flag = getattr(args, "code", None)
    if pos is not None and flag is not None:
        raise BridgeError("py exec: pass code positionally OR with --code, not both")
    inline = flag if flag is not None else pos
    if inline == "-":
        # Standard stdin idiom: a positional/`--code`
        # value of "-" reads the script from stdin, alongside the explicit
        # --stdin flag (#312).
        script = sys.stdin.read()
    elif inline is not None:
        script = inline
    elif args.script:
        # #864: one reader for every CLI text input -- it refuses a directory or
        # a FIFO/device by kind (a FIFO here blocked forever with no envelope)
        # and wraps the read, keeping #754's structured-refusal envelope.
        script = read_text_input(
            args.script, what="Script file", hint="Use --code for inline Python.")
    elif args.stdin:
        script = sys.stdin.read()
    else:
        raise BridgeError(
            "py exec needs code: pass it positionally (bn py exec '<code>'), "
            "or use --code / --script FILE / --stdin"
        )

    if getattr(args, "no_target", False):
        # #1035 item 2: no target is resolved, so nothing can refuse for want
        # of one. An explicit -t contradicts the flag; an ambient one (pin,
        # BN_TARGET) is simply not used.
        if getattr(args, "target", None) is not None and not getattr(args, "_sticky_target", False):
            raise BridgeError("py exec: pass -t/--target or --no-target, not both")
        args.target = None
        return _call(
            args,
            "py_exec_untargeted",
            {"script": script},
            require_target=False,
            text_renderer=_render_py_exec_text,
            stem="py-exec",
        )
    return _call(
        args,
        "py_exec",
        {"script": script},
        require_target=True,
        text_renderer=_render_py_exec_text,
        stem="py-exec",
    )
