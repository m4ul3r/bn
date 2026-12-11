---
name: bn
description: "Inspects and annotates binaries through the bn CLI for Binary Ninja: decompilation, disassembly, cross-references, call sites, strings, types, dataflow, verified renames, retypes and comments, and headless bridge sessions. Use when reverse engineering a binary, firmware image or .bndb with Binary Ninja, or when a task mentions bn, Binary Ninja, decompiling or xrefs."
---

# bn

`bn` drives Binary Ninja from the shell. Commands print text; add `--format json` for structured output. `bn <command> --help` lists a command's flags; `bn help <group>` lists a group's commands. Below, `<fn>` is a function name or address.

## Start

```bash
bn session start ./prog --instance-id work   # loads and analyses; a large binary takes a minute
bn -i work target info                       # the `target info` command: architecture, image base, analysis state
```

Pass `-i <id>` on every later command. One open binary needs no `-t`; with several, pass the `-t <selector>` that `session start` printed. For a long load: `session start --detach`, then `bn -i work session status <job> --wait`.

In `bn target info`, `user-symbols` counts symbols BN marks non-automatic. `placeholders` includes generated names, debug names and automatic aliases. `analyst-symbols` is the remainder, not proof of authorship. On a fresh raw load these names come from BN or the binary, not prior edits. Database loads show up to eight inherited entries per category (JSON samples up to 20).

## Find code in a stripped binary

- `bn strings <text>` (or `--regex '<re>'`). `--with-xrefs` adds the functions that use each string. Likely-noise strings (code bytes, symbol names) are hidden unless you pass `--include-noise`.
- `bn imports <name>`, then `bn callsites <import>`: every call site with its containing function; `--within <fn>` keeps one caller's sites.
- `bn function list --sort size --reverse --limit 20`; `bn function search <name>`.
- `bn xrefs <address>` (or a name): code and data references to exactly that address.

## Read

- `bn decompile <fn> [<fn> ...]` decompiles several functions in one call. `--addresses` puts an address on each line; `--lines START:END` (or `--lines N`) slices.
- `bn disasm <fn>` lists the whole function; `bn disasm <address> --count 20` lists 20 instructions from an address inside it.
- Decompiled types, buffer sizes and signedness can be wrong. Before a bounds, width or branch claim, check the instructions with `disasm`.
- `bn function info <fn>`, `bn read <address> 64` (64 bytes as hex), `bn il <fn> --view mlil`.
- Lists print 100 rows by default and say on stderr when more exist: use `--limit N` / `--offset N`, or `--out FILE` for all of it.
- JSON lists are `{"kind", "items": [...], "total", "has_more"}`; `row_fields` names each row's keys. Examples: `strings` rows carry `address` and `value`; `function list` rows `address`, `name`, `size`; `callsites` rows `call_addr` and `containing_function.{name,address}`; `function info` nests the name and address under `function`.

## Annotate and save

- `bn symbol rename <fn> <new_name>`
- `bn comment set <address> "text"` sets an address comment; `bn comment set --function <fn> "text"` sets the function's own comment, shown above it. `bn comment get <address>` reads both at a function's entry.
- `--preview` applies a change, captures the diff, then attempts to revert it. Add `--verbose` for diffs; `--out FILE` keeps complete diffs. The default is compact status. Check for retained types or `rollback_failed` before continuing.
- Changing a first user prototype and deleting a function cannot be previewed safely. Read back live edits before saving.
- For `data retype`, use the variable's start, not an interior address. Rename or delete a field by unique name or offset; use names for union members sharing an offset. `struct field set` replaces all overlapping members unless you pass `--no-overwrite`.
- `bn save` writes `<binary>.bndb` beside the binary; `bn save <path>` writes a complete copy, with every change, to `<path>`. `session stop` refuses while changes are unsaved unless you pass `--discard-unsaved`.

## No command for it

`bn py exec --code '<python>'` (or `--stdin` for a script) runs Python inside Binary Ninja with the view bound as `bv`. Print what you need, or assign `result`.

## Several agents on one machine

Give each agent its own `--instance-id`, pass `-i` and `-t` on every command, and leave `bn instance use` / `bn target use` alone: those pins are shared.

## More

- `bn <command> --help` lists every flag; `bn decompile <fn> --explain` explains each `warning[<code>]` line.
- Read `reference/install.md` before `skill uninstall`, `plugin uninstall` or any `--force`.
- Binary Ninja projects: the separate `bn-projects` skill (`bn skill install projects`).
