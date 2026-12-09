---
name: bn
description: "Inspects and annotates binaries through the bn CLI for Binary Ninja: decompilation, disassembly, cross-references, call sites, strings, types, C++ classes, dataflow and taint analysis, verified renames, retypes and comments, and headless bridge sessions. Use when reverse engineering a binary, firmware image or .bndb with Binary Ninja, or when a task mentions bn, Binary Ninja, decompiling, xrefs or taint. The separate bn-kernel skill covers large retained-Python reads when that runtime is available."
---

# bn

Use `bn` for Binary Ninja reads and writes through the bridge. In an OMP session with a retained Python kernel, use `bn-kernel` for large collections that should stay out of the transcript. Ordinary sibling agents may share that eval namespace: use `bn_kernel.scoped()` for function-local bindings, but it does not isolate `os.environ`; use isolated kernels or the CLI when siblings need different cache directories. For one-off reads and lifecycle, use the CLI.

## Working rules

- Discover syntax with `bn help <group>` or `bn <command> --help`; `bn capabilities --format json` is the registry-derived command index. Open the reference the Command index names for the command in hand: it lists that command's flags and says where a neighbouring topic lives.
- Open these whatever the command:
  - `reference/dataflow.md` before reporting a taint all-clear or a complete slice.
  - `reference/decompile_warnings.md` when a decompile prints `warning[<code>]`.
  - `reference/install.md` **before** `skill uninstall`, `plugin uninstall` or any `--force`: each can discard local edits.
- Select the target shown by `bn target list`. One open target needs no `-t`; several require `-t <selector>` or a deliberate pin. When concurrent agents share a project or process environment, pass `-i <instance>` and `-t <selector>` explicitly on target commands, and do not change shared `instance use` / `target use` pins. Name a new headless bridge with `bn session start <path> --instance-id <id>`; that command returns the selector to use. `BN_CACHE_DIR` also scopes the instance registry: set it on every bn command or none. For a long load, `session start --detach`, then `bn -i <id> session status <job> --wait`.
- Check `analysis_state` before treating a short function or string list as complete. A quick-loaded view has partial function discovery, and analysis-dependent reads can refuse until `bn refresh`.
- Bound a large read with the command's own slicer: `--limit`/`--offset` on listings, `--lines` on decompile, IL and disasm. `--out FILE` moves a full result to a file, and `--estimate-output` measures one without printing it. `BN_SPILL_TOKENS` opt-in replaces oversized stdout with an artifact envelope, so a pipe may search the envelope rather than the data. Check stderr and the envelope before concluding that a search had no match.
- For a bounds, access-width, or branch-predicate claim, confirm the relevant instructions with `bn disasm`. Include a preceding Thumb `IT` instruction when its condition governs the window.
- Optional project workflows require the separately installed `bn-projects` skill: `bn skill install projects`.

## Command index

- **Read** — `target info/list`, `function list/search/info/cfg/structured-il`, `decompile`, `il`, `disasm`, `xrefs`, `callsites`, `go functions`, `proto get`, `local list`, `data vars/symbols`, `read`, `types [show]`, `struct show`, `strings`, `imports`, `exports`, `sections`, `tag list/get/types`, `comment list/get`, `bundle function` → `reference/reading.md`
- **Evidence** — `evidence function/xrefs/table/message/init/calls/orient/surface/virtual-call` → `reference/evidence.md`
- **Dataflow** — `trace`, `dataflow defuse/callgraph/values`, `taint forward/backward/models` → `reference/dataflow.md`
- **Classes** — `class list/show` → `reference/classes.md`
- **Mutate** — `symbol rename`, `proto set`, `local rename/retype`, `comment set/delete`, `struct field set/rename/delete`, `types declare`, `class apply-types`, `data retype`, `function create/delete`, `tag add/remove`, `tag type create/remove`, `go rename`, `batch apply` → `reference/mutating.md`
- **Discover** — `capabilities` → `reference/runtime.md`
- **Session** — `load`, `save`, `close`, `refresh`, `session start/list/stop/restart/status`, `instance list/find/gc`, `target close` → `reference/runtime.md`
- **Tooling** — `doctor`, `help`, `plugin install`, `plugin uninstall`, `skill install`, `skill uninstall`, `spill gc` → `reference/runtime.md`
- **Escape hatch** — `py exec` → `reference/runtime.md`

## Mutation loop

Preview, inspect, apply, read back, then `bn save` before closing.

- **`--preview` applies the change, captures the diff and reverts it.** The change itself lands only when the command runs again without `--preview`, and survives the session only after `bn save`. A preview that reports retained types did leave them in the view (`reference/mutating.md`).
- `session stop` and `session restart` refuse while a target is unsaved unless `--discard-unsaved` is passed.
- A first `proto set` on a function without a user prototype cannot be previewed: Binary Ninja cannot clear the `has_user_type` flag that preview would set. Apply it live only when intended, then read back with `bn proto get`.
- A failed batch attempts rollback; `rollback_failed` means the view may still be dirty.
- Mutations print a compact text status line by default; request `--format json --summary` for a machine-readable status or `--verbose` for diffs. See `reference/mutating.md` for status and batch details.
- `function delete <address>` removes an erroneous function entry and reanalyzes. It has **no clean undo**: `--preview` refuses without changes, and a batch containing `function_delete` must contain exactly that one operation. Its observed containing bodies are not proof that the whole tail merged; inspect the result and decompile again.
