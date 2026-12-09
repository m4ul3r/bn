from __future__ import annotations

import argparse

from ..cli import (
    _call,
    arg,
    command,
    mangled_arg,
)
from ..formatters import (
    _render_callgraph_text,
    _render_defuse_text,
    _render_values_text,
    _resolution_note,
)


@command("dataflow", "defuse",
         help="Show the SSA definition site and use sites of a variable",
         target=True,
         args=[
             arg("identifier", help="Function name or entry address (hex 0x.. or decimal)"),
             arg("--var", dest="var", required=True,
                 help="Variable selector: name, local_id, or name#version (SSA)"),
         ],
         estimable=True)
def _dataflow_defuse(args: argparse.Namespace) -> int:
    return _call(
        args,
        "defuse",
        {"identifier": args.identifier, "var": args.var},
        require_target=True,
        contextual_hints=True,
        text_renderer=lambda value: _resolution_note(value) + _render_defuse_text(value),
        stem="defuse",
    )


@command("dataflow", "callgraph", help="Resolved callees/callers (indirect targets via value-set)",
         target=True,
         args=[
             arg("identifier", help="Function name or entry address (hex 0x.. or decimal)"),
             arg("--direction", choices=("callees", "callers", "both"), default="both",
                 help="Which edges to resolve (default: both)"),
             arg("--no-resolve-indirect", dest="resolve_indirect", action="store_false", default=True,
                 help="Skip value-set resolution of indirect call targets"),
             arg("--per-site", action="store_true", default=False,
                 help="Text: one row per direct call site instead of one row per distinct "
                      "callee/caller with its count (JSON is always per site)"),
             mangled_arg(),
         ],
         estimable=True)
def _dataflow_callgraph(args: argparse.Namespace) -> int:
    return _call(
        args,
        "resolved_calls",
        {
            "identifier": args.identifier,
            "direction": args.direction,
            "resolve_indirect": bool(args.resolve_indirect),
        },
        require_target=True,
        text_renderer=lambda value: _resolution_note(value) + _render_callgraph_text(
            value, per_site=bool(args.per_site), mangled=bool(args.mangled)),
        stem="callgraph",
    )


@command("dataflow", "values", help="Instruction/source value-set and separate call-destination value-set",
         target=True,
         args=[
             arg("identifier", help="Function name or entry address (hex 0x.. or decimal)"),
             arg("--at", dest="at", required=True,
                 help="Instruction start address (hex 0x.. or decimal) within the function; "
                      "call destinations are reported separately, not as return values"),
         ],
         estimable=True)
def _dataflow_values(args: argparse.Namespace) -> int:
    return _call(
        args,
        "possible_values",
        {"identifier": args.identifier, "at": args.at},
        require_target=True,
        # #1033 item 8: the `--at` refusal prints a `bn il` command.
        contextual_hints=True,
        text_renderer=lambda value: _resolution_note(value) + _render_values_text(value),
        stem="values",
    )
