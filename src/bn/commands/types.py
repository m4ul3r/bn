from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ..cli import (
    _call, _effective_limit, _mutate, _mutation_preflight, _refuse_count_only_slices,
    arg, command, mutex, mutation_output_args, preview_arg, read_text_input,
)
from ..formatters import (
    _render_function_count_text,
    _render_struct_verification_text,
    _render_type_info_text,
    _render_type_list_text,
)
from ..layout_check import compare_layout, parse_layout_expectation
from ..transport import BridgeError


@command("types", help="List or search types", target=True, paged=True,
         fanout=True,
         args=[arg("--query"),
               arg("--count", action="store_true", default=False,
                   help="Show the total type count instead of listing")],
         estimable=True)
def _types(args: argparse.Namespace) -> int:
    if args.count:
        _refuse_count_only_slices(args, command="types")
        return _call(
            args,
            "types",
            {"query": args.query, "count_only": True},
            require_target=True,
            text_renderer=lambda value: _render_function_count_text(
                value, label="Total types", what="type list"),
            stem="types-count",
        )
    params = {"query": args.query, "offset": args.offset}
    limit = _effective_limit(args)
    if limit is not None:
        params["limit"] = limit
    return _call(
        args,
        "types",
        params,
        require_target=True,
        text_renderer=_render_type_list_text,
        # Bridge returns the {items,total,...} envelope and applies the page, so
        # forward the real limit/offset (above) and keep the spill hint -- no
        # client-side limit+1 probe (#131, mirrors strings/imports/#130).
        paged_spill=True,
        page_label="types",
        stem="types",
    )


@command("types", "show", help="Show one type", target=True,
         args=[arg("type_name")],
         estimable=True)
def _types_show(args: argparse.Namespace) -> int:
    return _call(
        args,
        "type_info",
        {
            "type_name": args.type_name,
            # The bridge accepts require_struct; `types show` never restricts
            # to structs (that's `struct show`), so this is always False.
            "require_struct": False,
        },
        require_target=True,
        text_renderer=_render_type_info_text,
        stem="type-show",
    )


@command("types", "declare", help="Import C declarations as user types", target=True, mutation=True,
         args=[
             preview_arg(), *mutation_output_args(),
             arg("--file", type=Path, help="Read declarations from a file"),
             arg("--stdin", action="store_true", help="Read declarations from stdin"),
             arg("declaration", nargs="?",
                 help="C declarations. Name an existing aggregate with its tag keyword "
                      "(`union pthread_mutex_t`) and a `::`-qualified type in backticks "
                      "(struct `ns::Foo::VTable`*)"),
         ])
def _types_declare(args: argparse.Namespace) -> int:
    # Exactly one declaration source. The handler used to pick file > stdin >
    # positional and silently ignore the rest, so a script could apply a
    # different declaration than the one it visibly passed (#94).
    provided = [
        label for label, present in (
            ("--file", args.file is not None),
            ("--stdin", bool(args.stdin)),
            ("a declaration string", args.declaration is not None),
        ) if present
    ]
    with _mutation_preflight(args):
        if not provided:
            raise BridgeError("Provide a declaration string, --file, or --stdin")
        if len(provided) > 1:
            raise BridgeError(
                f"Provide exactly one declaration source, but got {len(provided)}: "
                f"{', '.join(provided)}."
            )
    source_path = None
    if args.file is not None:
        # #864: the shared reader for CLI text inputs. It keeps #754's directory
        # refusal (and /dev/null as the deliberate empty-input exception) and
        # extends it to the shapes that could only hang: a FIFO with no writer
        # made `read_text` block forever, with no output and no envelope.
        declaration = read_text_input(args.file, what="Declaration file")
        source_path = str(args.file)
    elif args.stdin:
        declaration = sys.stdin.read()
    else:
        declaration = args.declaration

    return _mutate(
        args,
        "types_declare",
        {
            "declaration": declaration,
            "source_path": source_path,
        },
        preview=bool(args.preview),
        stem="types-declare",
    )


@command("struct", "show", help="Show one struct layout", target=True,
         args=[arg("struct_name")],
         estimable=True)
def _struct_show(args: argparse.Namespace) -> int:
    return _call(
        args,
        "type_info",
        {
            "type_name": args.struct_name,
            "require_struct": True,
        },
        require_target=True,
        text_renderer=_render_type_info_text,
        stem="struct-show",
    )


@command("struct", "verify", help="Check a live layout against partial JSON expectations (exit 2 on mismatch)",
         target=True, args=[arg("struct_name", metavar="NAME")],
         mutex_groups=[
             mutex(True,
                   arg("--expect", metavar="JSON", action="append",
                       help='Check size, alignment, kind (struct/union/class), or members by name. '
                            'Example: \'{"size":8,"members":{"x":{"offset":0,"signed":false}}}\'. '
                            'Member checks: offset, width, signed, kind (integer/struct/union/class/'
                            'pointer/array/other), embedded (registered by-value type name), type_id, '
                            'anonymous. Sizes and offsets are in bytes. Unknown facts fail.'),
                   arg("--file", metavar="PATH", action="append", type=Path,
                       help="Read the same JSON expectations from a file")),
         ])
def _struct_verify(args: argparse.Namespace) -> int:
    if not args.struct_name.strip():
        raise BridgeError("struct verify requires a non-empty type name")
    if len(args.expect or args.file) != 1:
        raise BridgeError("Provide exactly one --expect or --file")
    raw = (args.expect[0] if args.expect else
           read_text_input(args.file[0], what="Layout expectation file"))
    expected = parse_layout_expectation(raw)

    # _call hands the same raw reply to both callbacks. Compute one verdict for
    # the exit status, artifact result_ok and rendered report.
    verdict: dict[str, Any] | None = None

    def verify(result: Any) -> dict[str, Any]:
        nonlocal verdict
        if verdict is None:
            verdict = compare_layout(args.struct_name, expected, result)
        return verdict

    return _call(
        args,
        "type_info",
        {"type_name": args.struct_name, "require_struct": True, "verify_layout": True},
        require_target=True,
        text_renderer=_render_struct_verification_text,
        result_transform=verify,
        result_exit_code=lambda result: 0 if verify(result)["ok"] else 2,
        stem="struct-verify",
    )


@command("struct", "field", "set", help="Set or replace a field", target=True, mutation=True,
         args=[
             preview_arg(), *mutation_output_args(),
             arg("--no-overwrite", action="store_true"),
             arg("struct_name"),
             arg("offset"),
             arg("field_name"),
             arg("field_type",
                 help="Field type, e.g. uint32_t, `Foo*`, or a C++ type as "
                      "struct `ns::Foo::VTable`* (backticks are optional here; "
                      "a tag keyword must match the type's kind)"),
         ])
def _struct_field_set(args: argparse.Namespace) -> int:
    return _mutate(
        args,
        "struct_field_set",
        {
            "struct_name": args.struct_name,
            "offset": args.offset,
            "field_name": args.field_name,
            "field_type": args.field_type,
            "overwrite_existing": not args.no_overwrite,
        },
        preview=bool(args.preview),
        stem="struct-field-set",
    )


@command("struct", "field", "rename", help="Rename a field", target=True, mutation=True,
         args=[
             preview_arg(), *mutation_output_args(),
             arg("struct_name"),
             arg("old_name", help="Field name or offset (e.g. count or 0x8)"),
             arg("new_name"),
         ])
def _struct_field_rename(args: argparse.Namespace) -> int:
    # An empty/whitespace-only name is not a usable identifier; reject it before
    # any op is sent rather than letting the bridge "verify" a degenerate
    # unnamed field (#605). The bridge enforces the same contract for batch /
    # raw-socket callers.
    with _mutation_preflight(args):
        if not args.new_name.strip():
            raise BridgeError("new name must be non-empty")
    return _mutate(
        args,
        "struct_field_rename",
        {
            "struct_name": args.struct_name,
            "old_name": args.old_name,
            "new_name": args.new_name,
        },
        preview=bool(args.preview),
        stem="struct-field-rename",
    )


@command("struct", "field", "delete", help="Delete a field", target=True, mutation=True,
         args=[
             preview_arg(), *mutation_output_args(),
             arg("struct_name"),
             arg("field_name", help="Field name or offset (e.g. count or 0x8)"),
         ])
def _struct_field_delete(args: argparse.Namespace) -> int:
    return _mutate(
        args,
        "struct_field_delete",
        {
            "struct_name": args.struct_name,
            "field_name": args.field_name,
        },
        preview=bool(args.preview),
        stem="struct-field-delete",
    )


@command("data", "retype", help="Set the type of a data variable at an address",
         target=True, mutation=True,
         prefer_when="after `types declare` defines a struct, bind it to the address "
                     "of a recovered global/table (e.g. `cmd_entry[257]` at 0x460000) "
                     "through the verified mutation path instead of `py exec`",
         see_also=("types declare", "struct field set"),
         args=[
             preview_arg("Apply the type, capture diffs, then revert without committing"),
             *mutation_output_args(),
             arg("address", help="Address of the data variable (hex 0x.. or decimal), or a "
                                 "data symbol name / rendered data_<hex> name"),
             arg("new_type",
                 help="C type to bind at the address, e.g. 'uint32_t', 'char*', or a "
                      "declared struct/array like 'cmd_entry[257]'. Declare named "
                      "types first with `bn types declare`."),
         ])
def _data_retype(args: argparse.Namespace) -> int:
    # #649: struct-typing a recovered global table is a routine RE move that had
    # no first-class path -- `types declare` defines the struct but cannot apply
    # it, `symbol rename --kind data` renames without typing, and `struct field
    # set` edits a type rather than a variable's binding. The only way through was
    # `py exec`, outside --preview / verification / batch atomicity.
    return _mutate(
        args,
        "data_retype",
        {
            "address": args.address,
            "new_type": args.new_type,
        },
        preview=bool(args.preview),
        stem="data-retype",
    )
