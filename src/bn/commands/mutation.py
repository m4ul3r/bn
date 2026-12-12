from __future__ import annotations

import argparse

from ..cli import _call, _effective_limit, _is_count, _mutate, _mutation_preflight, _pick, arg, command, mangled_arg, mutation_output_args, preview_arg, query_args
from ..formatters import (
    _render_comment_list_text,
    _render_comment_text,
    _render_local_frame_text,
    _render_local_list_text,
    _render_proto_text,
)
from ..transport import BridgeError


_RENAME_ARGS = [
    arg("--kind", choices=("auto", "function", "data"), default="auto",
        help="Symbol kind to rename: auto-detect (default), function, or data"),
    preview_arg(), *mutation_output_args(),
    arg("identifier", help="Current symbol name or address (hex 0x.. or decimal)"),
    arg("new_name", help="New symbol name"),
]


@command("rename",
         help="Rename a function or data symbol (alias for `symbol rename`; "
              "use `local rename` / `struct field rename` for locals and fields)",
         target=True, mutation=True, args=_RENAME_ARGS)
@command("symbol", "rename", help="Rename a symbol", target=True, mutation=True, args=_RENAME_ARGS)
def _symbol_rename(args: argparse.Namespace) -> int:
    # Refuse empty names and actual controls before sending any op (#363/#923).
    # Printable punctuation, including literal quote characters, is a name.
    with _mutation_preflight(args):
        if not args.new_name.strip():
            raise BridgeError("new name must be non-empty")
        if any(ord(char) < 0x20 or 0x7f <= ord(char) <= 0x9f for char in args.new_name):
            raise BridgeError("new name must not contain control characters")
    return _mutate(
        args,
        "rename_symbol",
        {
            "kind": args.kind,
            "identifier": args.identifier,
            "new_name": args.new_name,
        },
        preview=bool(args.preview),
        stem="symbol-rename",
    )


@command("comment", "list", help="List comments", target=True, paged=True,
         args=[*query_args("Filter comments by substring"),
               # #643: function docs (fn.comment) live off bv.address_comments, so
               # listing only address comments made every `comment set --function`
               # write undiscoverable. Both stores by default; the old
               # address-only behaviour stays expressible.
               arg("--scope", choices=["all", "address", "function"], default="all",
                   help="Which comment store to list: address comments, function "
                        "documentation comments (fn.comment), or both (default: all)"),
               mangled_arg()],
         estimable=True)
def _comment_list(args: argparse.Namespace) -> int:
    return _call(
        args,
        "list_comments",
        {"query": _pick(args.query, args.query_flag, "comment list query", required=False),
         "offset": args.offset, "limit": _effective_limit(args),
         "scope": args.scope},
        require_target=True,
        text_renderer=lambda v: _render_comment_list_text(v, mangled=args.mangled),
        # Bridge returns the {items,total,...} envelope and applies the page, so
        # forward the real limit/offset (above) and keep the spill hint -- no
        # client-side limit+1 probe (#131, mirrors strings/imports/#130).
        paged_spill=True,
        page_label="comments",
        stem="comments",
    )


# A positional address mirrors `bn read 0x..` so the natural first guess
# `bn comment <verb> 0x1234 ...` works instead of erroring with the value
# silently dropped (#291.1). --address keeps working as the flag alias; both
# target a different location than --function.
def _comment_locator_args() -> list:
    return [
        arg("address", nargs="?",
            help="Address to comment (hex 0x.. or decimal); alias for --address"),
        arg("--address", dest="address_flag", default=None,
            help="Address to comment (alias for the positional)"),
        arg("--function", default=None,
            help="Target the function's documentation comment (fn.comment), "
                 "shown atop the function; NOT an address comment. For an "
                 "entry-line note use the function's entry address instead."),
    ]


def _comment_locator(args: argparse.Namespace, verb: str) -> tuple[str | None, str | None]:
    """Reconcile the positional address with --address, then enforce exactly one of
    address / function. --address and --function target different locations and the
    bridge checks function first, so accepting both silently dropped the address
    (#94); a missing locator is a clear error rather than a dropped value (#291.1)."""
    address = _pick(args.address, args.address_flag, "comment address", required=False)
    function = args.function
    if address is not None and function is not None:
        raise BridgeError(f"comment {verb} takes an address or --function, not both")
    if address is None and function is None:
        raise BridgeError(
            f"comment {verb} needs a location: an address (positional or --address) or --function")
    return address, function


@command("comment", "set", help="Set a comment", target=True, mutation=True,
         args=[
             preview_arg(), *mutation_output_args(),
             arg("address", nargs="?",
                 help="Address to comment (hex 0x.. or decimal); alias for --address"),
             arg("comment", help="Comment text"),
             # Catch the over-specified `comment set <fn> <addr> "text"` form so it
             # gets a clear arity error instead of argparse blaming the comment
             # text as "unrecognized arguments" (#312).
             arg("extra", nargs="*", help=argparse.SUPPRESS),
             arg("--address", dest="address_flag", default=None,
                 help="Address to comment (alias for the positional)"),
             arg("--function", default=None,
                 help="Target the function's documentation comment (fn.comment), "
                      "shown atop the function; NOT an address comment. For an "
                      "entry-line note use the function's entry address instead."),
         ])
def _comment_set(args: argparse.Namespace) -> int:
    with _mutation_preflight(args):
        if getattr(args, "extra", None):
            raise BridgeError(
                "comment set takes one address and one (quoted) comment: "
                "`comment set <addr> \"<text>\"`, or attach to a function with "
                "`comment set --function <name> \"<text>\"`. A comment is set at a "
                "single address, not at both a function and an address positionally; "
                f"got extra argument(s): {' '.join(args.extra)!r}. "
                "If the comment text has spaces, quote it as one argument."
            )
        address, function = _comment_locator(args, "set")
    return _mutate(
        args,
        "set_comment",
        {
            "address": address,
            "function": function,
            "comment": args.comment,
        },
        preview=bool(args.preview),
        stem="comment-set",
    )


@command("comment", "get", help="Get a comment", target=True,
         args=_comment_locator_args(),
         estimable=True)
def _comment_get(args: argparse.Namespace) -> int:
    address, function = _comment_locator(args, "get")
    return _call(
        args,
        "get_comment",
        {
            "address": address,
            "function": function,
        },
        require_target=True,
        text_renderer=_render_comment_text,
        stem="comment-get",
    )


@command("comment", "delete", help="Delete a comment", target=True, mutation=True,
         args=[preview_arg(), *mutation_output_args(), *_comment_locator_args()])
def _comment_delete(args: argparse.Namespace) -> int:
    with _mutation_preflight(args):
        address, function = _comment_locator(args, "delete")
    return _mutate(
        args,
        "delete_comment",
        {
            "address": address,
            "function": function,
        },
        preview=bool(args.preview),
        stem="comment-delete",
    )


@command("proto", "set", help="Set a prototype", target=True, mutation=True,
         args=[
             preview_arg(), *mutation_output_args(),
             arg("identifier", help="Function name or address (hex 0x.. or decimal)"),
             arg("prototype", help="Full C prototype string, e.g. \"int __cdecl f(Player* self)\""),
         ])
def _proto_set(args: argparse.Namespace) -> int:
    return _mutate(
        args,
        "set_prototype",
        {
            "identifier": args.identifier,
            "prototype": args.prototype,
        },
        preview=bool(args.preview),
        stem="prototype-set",
    )


@command("proto", "get", help="Show the current prototype", target=True,
         args=[arg("identifier", help="Function name or address (hex 0x.. or decimal)"),
               mangled_arg()],
         estimable=True)
def _proto_get(args: argparse.Namespace) -> int:
    return _call(
        args,
        "get_prototype",
        {"identifier": args.identifier},
        require_target=True,
        text_renderer=lambda v: _render_proto_text(v, mangled=args.mangled),
        stem="prototype-get",
    )


@command("local", "list", help="List locals with stable IDs", target=True, paged=True,
         args=[
             arg("--frame", action="store_true",
                 help="Stack frame map: one row per distinct stack offset (aliases collapsed), "
                      "with distance to the next slot, saved-register/canary markers and "
                      "bytes to the canary"),
             arg("function"),
             *query_args("Case-insensitive name substring; --frame keeps the whole slot "
                         "if any alias matches"),
         ],
         estimable=True)
def _local_list(args: argparse.Namespace) -> int:
    limit = _effective_limit(args)
    explicit_page = args.limit is not None or getattr(args, "_offset_explicit", False)
    query = _pick(args.query, args.query_flag, "local list query", required=False)
    params = {"identifier": args.function, "offset": args.offset, "limit": limit}
    if query:
        params["query"] = query

    def require_page(value: object) -> dict:
        if query and (not isinstance(value, dict) or value.get("query") != query):
            raise BridgeError("The running bridge did not confirm the local list query; "
                              "restart the bridge and retry.")
        # Older bridges accept but ignore both bounds. Never render, estimate
        # or export their whole result as if it were the requested page.
        if isinstance(value, dict) and _is_count(total := value.get("total")):
            remaining = max(0, total - args.offset)
            expected = remaining if limit is None else min(remaining, limit)
            if (value.get("offset") == args.offset and _is_count(value["offset"])
                    and "limit" in value and value["limit"] == limit
                    and (limit is None or _is_count(value["limit"]))
                    and value.get("returned") == expected and _is_count(value["returned"])
                    and value.get("has_more") is (expected < remaining)
                    and isinstance(value.get("items"), list) and len(value["items"]) == expected):
                return value
        raise BridgeError("The running bridge did not confirm the requested local list page; "
                          "restart the bridge and retry.")

    return _call(
        args,
        "list_frame" if args.frame else "list_locals",
        params,
        require_target=True,
        result_transform=require_page if explicit_page or query else None,
        text_renderer=_render_local_frame_text if args.frame else _render_local_list_text,
        paged_spill=True,
        page_label="stack slots" if args.frame else "locals",
        stem="local-frame" if args.frame else "local-list",
    )


@command("local", "rename", help="Rename a local", target=True, mutation=True,
         args=[
             preview_arg(), *mutation_output_args(),
             arg("function"),
             arg("variable", help="Stable local_id or legacy variable name"),
             arg("new_name"),
         ])
def _local_rename(args: argparse.Namespace) -> int:
    # An empty/whitespace-only name is not a usable identifier; reject it before
    # any op is sent rather than letting the bridge "verify" a degenerate
    # unnamed local (#605). The bridge enforces the same contract for batch /
    # raw-socket callers.
    with _mutation_preflight(args):
        if not args.new_name.strip():
            raise BridgeError("new name must be non-empty")
    return _mutate(
        args,
        "local_rename",
        {
            "function": args.function,
            "variable": args.variable,
            "new_name": args.new_name,
        },
        preview=bool(args.preview),
        stem="local-rename",
    )


@command("local", "retype", help="Retype a local", target=True, mutation=True,
         args=[
             preview_arg(), *mutation_output_args(),
             arg("function"),
             arg("variable", help="Stable local_id or legacy variable name"),
             arg("new_type"),
         ])
def _local_retype(args: argparse.Namespace) -> int:
    return _mutate(
        args,
        "local_retype",
        {
            "function": args.function,
            "variable": args.variable,
            "new_type": args.new_type,
        },
        preview=bool(args.preview),
        stem="local-retype",
    )
