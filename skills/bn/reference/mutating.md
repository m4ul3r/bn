# bn reference — mutating

Use this reference when changing a BNDB. Every mutation verifies its requested state by readback; a saved `.bndb` is the durable artifact.

**Contents:** Commands · The loop · Statuses and exit codes · Output and compact status (compact status keys) · Per-command notes (comments, `symbol rename`, type strings, `proto set`, `types declare`, `struct field set`, `function create`, `function delete`) · Previews and library types

## Commands

<!-- synopsis:begin -->
```bash
# Every command also takes -i/--instance ID, --format {text,json,ndjson} and --out FILE; a command that reads a target takes -t/--target SELECTOR.
bn symbol rename [--kind {auto,function,data}] [--preview] [--summary] [--verbose] identifier new_name  # Rename a symbol
bn proto set [--preview] [--summary] [--verbose] identifier prototype  # Set a prototype
bn local rename [--preview] [--summary] [--verbose] function variable new_name  # Rename a local
bn local retype [--preview] [--summary] [--verbose] function variable new_type  # Retype a local
bn comment set [--preview] [--summary] [--verbose] [--address ADDRESS_FLAG] [--function FUNCTION] [address] comment  # Set a comment
bn comment delete [--preview] [--summary] [--verbose] [--address ADDRESS_FLAG] [--function FUNCTION] [address]  # Delete a comment
bn struct field set [--preview] [--summary] [--verbose] [--no-overwrite] struct_name offset field_name field_type  # Set or replace a field
bn struct field rename [--preview] [--summary] [--verbose] struct_name old_name new_name  # Rename a field
bn struct field delete [--preview] [--summary] [--verbose] struct_name field_name  # Delete a field
bn types declare [--preview] [--summary] [--verbose] [--file FILE] [--stdin] [declaration]  # Import C declarations as user types
bn data retype [--preview] [--summary] [--verbose] address new_type  # Set the type of a data variable at an address
bn function create [--preview] [--summary] [--verbose] [--allow-overlap] address  # Create and analyze a function at an address auto-analysis missed
bn function delete [--preview] [--summary] [--verbose] address  # Remove a function and suppress its recreation; no clean undo
```
<!-- synopsis:end -->

A typical session, run live. A mutation line can be run with `--preview` first to see the diff without keeping it, except the first `proto set` on a function (see "The loop"); the reads and `save` take no `--preview`:

```bash
bn symbol rename sub_401000 parse_record
bn proto set parse_record 'int parse_record(char *buf, int len)'
bn local list parse_record --format json                 # take local_id from here
bn local rename parse_record <local_id> record_len
bn types declare 'struct Record { uint32_t length; };'
bn data retype 0x404000 'Record[8]'
bn struct field set Record 0x4 flags uint32_t
bn comment set --address 0x402010 'length comes from header'
bn proto get parse_record                                # read back
bn save
```

## The loop

Preview, apply, read back, `bn save`. `--preview` applies the change, captures the diff and reverts it.

- Use `local_id` from `local list --format json` for local edits: auto variable names change after analysis.
- A preview restores exactly what was there: an existing user prototype and its `has_user_type`, and a local's name, type and AUTO/USER provenance.
- **What cannot be previewed:**
  - A first `proto set` on a function with no user prototype, when it changes the signature. Setting it pins Binary Ninja's `has_user_type` flag, which cannot be cleared. Apply it live only when intended, then check `proto get` and the callers. A later change to that user prototype previews normally.
  - `function delete`: `--preview` returns `unsupported` before any write.
  - Anything that needs a type-library type the view does not have yet (see "Previews and library types").
- Read back and save before closing whenever `dirty_after` is true or the result cannot establish cleanliness.

## Statuses and exit codes

Per-op statuses:

- `verified` — requested change applied and read back.
- `noop` — the requested state already existed.
- `unsupported` — this operation is unavailable for the object.
- `verification_failed` — readback disagreed; the mutation attempts rollback.
- `invalid_request` — semantic request refusal, including an invalid field value.
- `rollback_failed` — restore failed; the view may contain some changes.
- `internal_error` — unexpected apply failure; rollback is attempted.

| Exit | Meaning |
|---|---|
| 0 | A measured run with no classified failure |
| 2 | CLI parser, file, routing, read or transport error; nothing was classified as a mutation failure |
| 3 | A failure status: `unsupported`, `verification_failed`, `invalid_request`, `rollback_failed`, `internal_error`. A refusal before send carries `observed.request_sent: false`; a bridge-side one may carry `observed: {}` |
| 4 | The result could not be measured (`measured: false`). Inspect the view; an unknown count is not zero |

Exit 3 wins over exit 4. A failed rollback sets `dirty_after: true` and may leave `changed_count: null`.

## Output and compact status

Mutations print a compact **text status line** by default. Use `--format json --summary` (alias `--quiet`) for a machine-readable status, `--verbose` (alias `--diffs`) for full diffs, or `--out FILE` to write detail to an artifact. A bare `--format json` is the full JSON result.

- A mutation never swaps its status for a spill envelope: when detail spills, stdout keeps the compact status and points to `detail_artifact_path`.
- With `--out`, stdout is an artifact envelope whose `ok` describes the **file write**, not the mutation. Read the artifact or the exit code for the verdict.
- Under a successful `--preview`, `changed_count` counts the changes that would land. After a failed run whose revert completed it is zero; after an incomplete revert it is unknown.
- When `measured` is false, a zero-looking `op_count` is not proof that nothing changed.

### Compact status keys

Keys of `--format json --summary`. Default text shows fewer; full JSON is the detailed audit. The keys through `dirty_after` are always present; the rest appear only when they apply.

| key | meaning |
|---|---|
| `kind` | `mutation_summary` |
| `ok` / `success` | classified operation outcome |
| `committed` | whether live apply reached commit, including all-noop |
| `preview` | whether preview was requested |
| `measured` | false when result rows or required counters cannot establish counts |
| `op_count` | operations counted |
| `changed_count`, `verified_count`, `noop_count`, `failed_count` | measured counts; an unknown count is `null`, not zero |
| `rolled_back` | meaningful when `committed` is false; false/null on a committed run does not mean a restore ran |
| `first_error` | first failure or measurement explanation; inspect it even when `dirty_after` is false |
| `dirty_after` | whether a live change may need saving; true is the safe value when measurement or rollback failed. It does not count library imports |
| `prototype_user_type_residue` | true only: an unclearable user-type override left by a failed or reverted prototype change |
| `kept_library_imports` | after a failed live mutation, the imports kept; in a preview, **every** new type ID retained, whatever its origin |
| `replaced_members` | `{struct_name, field_name, field_type, offset}` of each member a `struct field set` removed; text `replaced=N` |
| `declared_types` | `types declare` per-type view: `count`, first 10 `names`, `truncated`, `unattached_bases`, `referenced_existing`, `created_by_reference`, `imported_from_library` |
| `overlapping_functions` | `{name, address, offset, instruction_boundary, truncated}` of each host a `function create --allow-overlap` landed inside |
| `fallthrough_entries` | `{address, fallthrough_from}` of each `function create` whose previous instruction runs straight into the address: it may be mid-function. Advisory only; the create still goes ahead |
| `function_deletions` | `function delete` outcome rows `{address, message, observed}` |

## Per-command notes

**Comments.** `comment set/get/delete` take an address (positional or `--address`) or `--function` for the function's documentation comment, exactly one location per call; the comment body is positional.

**`symbol rename`** (alias `rename`)

- Accepts the `data_<hex>` / `sub_<hex>` names a stripped decompile prints: when no symbol has that name it targets the address the name spells (`data_` needs `--kind data` or `auto`), and the row carries `resolved_symbol` with `kind: "placeholder"`. A name some symbol carries always means that symbol.
- Rejects an empty, whitespace-only or control-character-bearing name with `invalid_request` (exit 3) before writing. Printable punctuation is kept: `bn rename f "''"` names the symbol with two quote characters, while `bn rename f ''` is an empty argument and is rejected.

**Type strings** (`types declare`, `struct field set`, `data retype`, `local retype`, `proto set`) follow C spelling.

- Backtick-quote a `::`-qualified name inside a declaration body: ``struct `ns::Widget::VTable`* vtable;``. A struct/union/enum that is not also a typedef may need its tag keyword (`union pthread_mutex_t m;`).
- A single-type argument (`struct field set`, `data retype`, `local retype`) also accepts the unquoted `ns::Widget::VTable*`.
- A parse failure on an unknown name lists the closest existing types in the spelling that resolves.
- `data retype` takes an address, data symbol name or `data_<hex>`. For an existing variable, use its start; an interior address is refused and the error names the start. Declare a named type before binding it.

**`proto set`**

- The function name in the prototype is ignored (a prototype sets a type, never a symbol) and may be omitted.
- `this` is rejected as a parameter name. Name it `self`, or keep the existing `this` and type it with `bn local retype <function> this '<type>'`.
- `__noreturn` sets `can_return`: `bn proto set fatal_error 'void fatal_error(int code) __noreturn'`. The same prototype without the attribute marks the function as returning. When the request changes the attribute, verification reads BN's effective `can_return` after reanalysis and fails (`verification_failed`) unless it matches; `observed.can_return` reports the value.
- Merging or extending function bounds is not available.

**`types declare`**

- Only types given a body are (re)defined. A type merely referenced (`struct Alpha* a;`) is left alone and listed in `referenced_existing_types`. A declaration made only of forward declarations of existing types is a `noop`.
- A type-library type the declaration uses (libc's `struct timespec`) is imported with its dependencies and listed in `imported_from_library`; a dependency whose name a user type already holds comes in renamed (`__time_t_1`).
- A new name that a member merely mentions, usually a misspelling, is still created as an empty struct and listed in `created_by_reference`.
- **C++ base clauses are not recorded.** `struct Derived : Base { ... };` declares Derived's own members at their offsets after the bases, with no base and no inherited field; every base clause is listed in `unattached_bases`. A base clause bn cannot read fails the declaration.
- `declared_types` counts types; the op count counts declarations.

**`struct field set`** replaces, by default, **every member the new field's byte range overlaps**, not only the one at its offset. Each removed member is named in `replaced_members` (text `replaced=N` and a `replaced:` line). Preview first when a struct carries padding arrays. `--no-overwrite` refuses instead of replacing.

**`struct field rename` and `struct field delete`** accept a unique field name or offset. If several members share an offset (as in a union), use a field name.

**`function create`** is for an address auto-analysis missed.

- An address **inside** an existing function is refused (`invalid_request`, exit 3), naming the containing function, the offset and whether the address is an instruction boundary. Binary Ninja would otherwise truncate the host at a boundary, or leave an overlapping function decoding a different instruction stream at a mid-instruction address.
- `--allow-overlap` is for a deliberate cut of an over-extended function. The status then carries `overlaps=N` and names each host as `truncated` or `intact`.
- A preview's revert verifies the host is back as it was; a host that cannot be restored is `rollback_failed` with `dirty_after` true.
- An unmapped, non-executable or `--quick`-loaded target is refused.

**`function delete <address>`** removes an erroneous function entry, such as the shared tail a split-body warning names, and waits for reanalysis.

- It has **no clean undo**: it leaves a user override suppressing automatic function creation at that address, and recreating the entry does not restore its analysis or annotations. Save a database first if you need a baseline.
- `observed` reports `function_removed`, `function_at_entry`, `bodies_containing_deleted_entry` (`{address, name}`), `reanalysis_completed` and `clean_undo_available: false`. Verification requires the entry absent and reanalysis complete.
- A body containing the deleted entry proves only that the address is contained, not that the tail merged. Read the reported bodies with `bn disasm` and `bn decompile`.
- An attempted live deletion carries `irreversible_change: true` and `dirty_after: true` even when removal or reanalysis raises: a partial write cannot be ruled out. Observations not obtained are `null`; `function_at_entry: null` proves absence only with `function_removed: true`.
- If the command is interrupted, reconnect and inspect before saving or discarding.

## Previews and library types

Binary Ninja cannot undo a type-library import, so **a preview parses without importing**. Analysis the preview triggers can still leave new type IDs behind, which is what the retained-type guard below catches.

- When the text needs a type-library or type-archive type the view lacks (`pid_t`, `FILE*`, `struct timespec` by value), the operation fails `unsupported` (exit 3) with a message starting `not previewed:`, and nothing is imported. Run it live to import.
- `observed.library_name_matches` is a by-name lookup of names in the text that a loaded library defines. It is not a dependency list: a member merely named `FILE` is listed too. `observed.library_types` (for a tag only pointed at, `struct timespec* p;`) comes from the parsed types' own references.
- **A preview also fails (exit 3) whenever any new type ID remains at the end of the request**, whatever brought it in. `kept_library_imports` lists every retained type; in a preview that field name does not establish library provenance. Operations with evidence are `unsupported`. When no operation can be credited the failure is request-level: `unattributed_library_imports` lists the types, per-op failed counts may be zero, and `ok` is still false.
- **`dirty_after` does not count library imports.** Do not use it alone to establish that no types remain.
- The guard covers every preview entry point, including `function create`.
- Live results report imports too: full JSON names each one's library in `library_sources` (`{"ipc_perm": "SYSCALLS"}`), including imports that analysis triggers (a `function create` on a raw syscall stub). An import defined outside the operation's own thread is listed in `unattributed_library_imports`. The exception is `function delete`: types its reanalysis imports are not reported.
- `parse_performed: true` discloses actual parsing.
