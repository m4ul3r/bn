---
name: bn
description: "Inspects and annotates binaries through the bn CLI for Binary Ninja: decompilation, disassembly, cross-references, call sites, strings, types, dataflow, verified renames, retypes and comments, and headless bridge sessions. Use when reverse engineering a binary, firmware image or .bndb with Binary Ninja, or when a task mentions bn, Binary Ninja, decompiling or xrefs."
---

# bn

`bn` drives Binary Ninja. Text by default; add `--format json` for structured output. `bn help <group>` lists commands. `<fn>` is a function name or address.

Use native commands for common reads. For repeated reads or structured computation, run one `bn py exec --stdin` script against the live view `bv`; print or assign `result`. Return to native commands to verify findings, edit and save.

## Start

```bash
bn session start ./prog --instance-id work   # loads and analyses
bn -i work target info                       # architecture, image base, analysis state
```

Keep passing `-i <id>`. With several targets, use `-t <selector>` from `session start` or `bn target list` after restart. The process-local `view_id` is not a selector. Long load: `session start --detach`, then `bn -i work session status <job> --wait`.

`bn target info` samples inherited annotations; `analyst-symbols` doesn't prove authorship.

## Find code in a stripped binary

- `bn strings <text>` (or `--regex '<re>'`). `--with-xrefs` adds the functions that use each string. Likely-noise strings (code bytes, symbol names) are hidden unless you pass `--include-noise`.
- `bn imports <name>` then `bn callsites <import> [--within <fn>]`: direct and tail calls. `--compact`: one line/site: return address (null for tails), caller, statement.
- `bn function list --sort size --reverse --limit 20`; `bn function search <name>`.
- `bn xrefs <name|address>`: code and data refs, including PLT callers of unique definitions.

## Read

- `bn decompile <fn> [<fn> ...]`: `--addresses` labels lines; `--lines START:END` or `--lines N` slices.
- `bn disasm <fn> [<fn> ...]`: names/entries show whole functions; interior addresses start at the containing instruction. Batches (2-8): miss or >200 lines from that start exits 2; successes kept. Single only: `--linear`, `--mode`, `--snap-to-instruction`, `--lines`, `--limit`, `--count N` (instructions).
- Check bounds, widths and branches with `disasm`: decompiled types, sizes and signedness can be wrong.
- `bn function info <fn>`, `bn read <address> 64` (64 bytes as hex), `bn il <fn> --view mlil`.
- Below `strings`' floor (`analysis.limits.minStringLength`), use `bn read <addr> 4 --encoding escaped`.
- BN may prefix digit-leading ELF names with `_` in `exports`/`raw_name`.
- Lists print 100 rows by default and say on stderr when more exist: use `--limit N` / `--offset N`, or `--out FILE` for all of it.
- JSON lists: `kind`, `items`, and for pages `total`, `has_more`. `row_fields` lists shared keys; `row_fields_optional` explains conditional ones. `strings`: `address`, `value`; `function list`: `address`, `name`, `size`; `callsites`: `call_addr`, `containing_function.{name,address}`. `function info` nests `name` and `address` under `function`.

## Annotate and save

- `bn symbol rename <fn> <new_name>`
- `bn comment set <address> "text"` sets an address comment; `bn comment set --function <fn> "text"` documents the function. `bn comment get <address>` reads both at entry.
- `--preview` applies a change, captures the diff, then attempts to revert it. Add `--verbose` for diffs; `--out FILE` keeps complete diffs. The default is compact status. Check for retained types or `rollback_failed` before continuing.
- Changing a first user prototype and deleting a function cannot be previewed safely. Read back live edits before saving.
- For `data retype`, use the variable's start, not an interior address. Rename or delete a field by unique name or offset; use names for union members sharing an offset. `struct field set` replaces all overlapping members unless you pass `--no-overwrite`.
- `bn struct show T --format json` follows typedefs (hex byte offsets). Check `named_reference` and `type_id` for embedded types. `bn types show T` keeps aliases.
- `bn save` updates the database (default `<binary>.bndb`). Reopen the saved `.bndb` and compare the same readback to check persistence. `bn save <path>` elsewhere exports a copy, preserving unsaved status. `session stop`/`session restart` refuse unsaved edits without `--discard-unsaved`.

## Several agents on one machine

Give each agent its own `--instance-id`, pass `-i` and `-t` on every command, and leave `bn instance use` / `bn target use` alone: those pins are shared.

## More

- `bn <command> --help` lists every flag; `bn decompile <fn> --explain` explains each `warning[<code>]` line.
- Read `reference/install.md` before `skill uninstall`, `plugin uninstall` or any `--force`.
- Binary Ninja projects: the separate `bn-projects` skill (`bn skill install projects`).
