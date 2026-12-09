# bn reference — mutating

Use this reference when changing a BNDB. Every mutation verifies its requested state by readback; a saved `.bndb` is the durable artifact. `bundle function` is a read/export command in `reference/reading.md`.

**Contents:** Commands · The loop · Statuses and exit codes · Output and compact status (compact status keys) · Per-command notes (comments and tags, `symbol rename`, type strings, `proto set`, `types declare`, `struct field set`, `function create`, `function delete`, `class apply-types`, `go rename`) · Previews and library types · Batch apply (op kinds and required fields)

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
bn class apply-types [--preview] [--summary] [--verbose] name  # Type a C++ class for named virtual calls: its instance struct's vptr as BN's <Class>::VTable* and `this` on its methods, as one verified mutation
bn data retype [--preview] [--summary] [--verbose] address new_type  # Set the type of a data variable at an address
bn function create [--preview] [--summary] [--verbose] [--allow-overlap] address  # Create and analyze a function at an address auto-analysis missed
bn function delete [--preview] [--summary] [--verbose] address  # Remove a function and suppress its recreation; no clean undo
bn tag add [--preview] [--summary] [--verbose] [--address ADDRESS_FLAG] [--function FUNCTION] --type TYPE [--data DATA] [--data-scope] [address]  # Add a tag at an address or on a function
bn tag remove [--preview] [--summary] [--verbose] [--address ADDRESS_FLAG] [--function FUNCTION] [--id TAG_ID] [--type TYPE] [--data DATA_MATCH] [--data-scope] [address]  # Remove tag(s) by id, or by type at a location
bn tag type create [--preview] [--summary] [--verbose] --icon ICON name  # Create a custom tag type
bn tag type remove [--preview] [--summary] [--verbose] name  # Remove a custom tag type
bn go rename [--preview] [--summary] [--verbose]  # Apply recovered Go names from .gopclntab to the database (renames auto-named sub_*/nullsub_* only — never your manual names)
bn batch apply [--preview] [--summary] [--verbose] manifest  # Apply a JSON manifest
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
bn tag add 0x402010 --type Bookmarks --data 'review bound'
bn proto get parse_record                                # read back
bn save
```

## The loop

Preview, apply, read back, `bn save`. `--preview` applies the change, captures the diff and reverts it.

- Use `local_id` from `local list --format json` for local edits: auto variable names change after analysis.
- A preview restores exactly what was there: an existing user prototype and its `has_user_type`, and a local's name, type and AUTO/USER provenance. The same restoration runs when a later operation fails in a batch.
- **What cannot be previewed:**
  - A first `proto set` on a function with no user prototype, when it changes the signature. Setting it pins Binary Ninja's `has_user_type` flag, which cannot be cleared. Apply it live only when intended, then check `proto get` and the callers. A later change to that user prototype previews normally.
  - `function delete`: `--preview` returns `unsupported` before any write.
  - Anything that needs a type-library type the view does not have yet (see "Previews and library types").
- In `batch apply --preview`, a changing AUTO prototype is left out together with later local operations on that function, and the rest is previewed. The skipped writes are `not_previewed` rows and appear under `preview_skipped`. A batch with nothing reversible left is refused. A missing, ambiguous or malformed target still fails with the live resolver error.
- Read back and save before closing whenever `dirty_after` is true or the result cannot establish cleanliness.

## Statuses and exit codes

Per-op statuses:

- `verified` — requested change applied and read back.
- `noop` — the requested state already existed.
- `unsupported` — this operation is unavailable for the object.
- `verification_failed` — readback disagreed; the batch attempts rollback.
- `invalid_request` — semantic request refusal, including an invalid field value.
- `reverted` — an earlier successful sibling was undone after a later batch failure; not itself a failed status.
- `not_previewed` — left out of a `--preview` because it cannot be previewed reversibly or depends on an op that cannot; not itself a failed status.
- `not_attempted` — a later sibling was never run after a batch failure; not itself a failed status.
- `rollback_failed` — restore failed; the view may contain some changes.
- `internal_error` — unexpected apply failure; rollback is attempted.

A failed batch returns one row per submitted op.

| Exit | Meaning |
|---|---|
| 0 | A measured run with no classified failure. A partial preview also exits 0: inspect `preview_skipped` for `not_previewed` writes before applying |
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
| `committed` | whether live apply reached commit, including all-noop; `go rename` with no candidates reports false |
| `preview` | whether preview was requested |
| `measured` | false when result rows or required counters cannot establish counts |
| `op_count` | operations counted; for `go rename` see below |
| `changed_count`, `verified_count`, `noop_count`, `failed_count` | measured counts; an unknown count is `null`, not zero |
| `rolled_back` | meaningful when `committed` is false; false/null on a committed run does not mean a restore ran |
| `first_error` | first failure or measurement explanation; inspect it even when `dirty_after` is false |
| `dirty_after` | whether a live change may need saving; true is the safe value when measurement or rollback failed. It does not count library imports |
| `reverted_count` | siblings undone after a batch failure; text `reverted=N` |
| `prototype_user_type_residue` | true only: an unclearable user-type override left by a failed or reverted prototype change |
| `preview_skipped` | `{index, op, reason}` of each write left out of a preview; text `not previewed: op N <op> -- <reason>` |
| `kept_library_imports` | after a failed live mutation, the imports kept; in a preview, **every** new type ID retained, whatever its origin |
| `replaced_members` | `{struct_name, field_name, field_type, offset}` of each member a `struct field set` removed; text `replaced=N` |
| `declared_types` | `types declare` per-type view: `count`, first 10 `names`, `truncated`, `unattached_bases`, `referenced_existing`, `created_by_reference`, `imported_from_library` |
| `overlapping_functions` | `{name, address, offset, instruction_boundary, truncated}` of each host a `function create --allow-overlap` landed inside |
| `fallthrough_entries` | `{address, fallthrough_from}` of each `function create` whose previous instruction runs straight into the address: it may be mid-function. Advisory only; the create still goes ahead |
| `function_deletions` | `function delete` outcome rows `{address, message, observed}` |
| `class_apply_types` | `class`, `vtable_type`, `instance_struct` (`declared`, `vptr_retyped`, `vptr_added`, `unchanged`), `vptr_member_before`, `size`, `size_source`, `retyped_methods` (`{address, name, status}`), `skipped_methods` (`{address, name, reason, check}`) |
| `go_rename` | `candidates`, `skipped_user_named`, `skipped_already_named`, `skipped_interior_pc`, `skipped_changed_during_apply`; an unknown value is `null` and prints as `?` |

## Per-command notes

**Comments and tags.** `comment set/get/delete` take an address (positional or `--address`) or `--function` for the function's documentation comment, exactly one location per call; the comment body is positional. A bookmark is a tag with `--type Bookmarks`; a custom tag type must exist before use.

**`symbol rename`** (alias `rename`; batch op `rename_symbol`)

- Accepts the `data_<hex>` / `sub_<hex>` names a stripped decompile prints: when no symbol has that name it targets the address the name spells (`data_` needs `--kind data` or `auto`), and the row carries `resolved_symbol` with `kind: "placeholder"`. A name some symbol carries always means that symbol.
- Rejects an empty, whitespace-only or control-character-bearing name with `invalid_request` (exit 3) before writing; a batch checks every name before any sibling writes. Printable punctuation is kept: `bn rename f "''"` names the symbol with two quote characters, while `bn rename f ''` is an empty argument and is rejected.

**Type strings** (`types declare`, `struct field set`, `data retype`, `local retype`, `proto set`) follow C spelling.

- Backtick-quote a `::`-qualified name inside a declaration body: ``struct `ns::Widget::VTable`* vtable;``. A struct/union/enum that is not also a typedef may need its tag keyword (`union pthread_mutex_t m;`).
- A single-type argument (`struct field set`, `data retype`, `local retype`) also accepts the unquoted `ns::Widget::VTable*`.
- A parse failure on an unknown name lists the closest existing types in the spelling that resolves.
- `data retype` takes a data symbol name (or a `data_<hex>`) in place of the address. Declare a named type before binding it.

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

**`struct field set`** replaces, by default, **every member the new field's byte range overlaps**, not only the one at its offset. Each removed member is named in `replaced_members` (text `replaced=N` and a `replaced:` line). Preview first when a struct carries padding arrays. `--no-overwrite` refuses instead of replacing. `struct field delete` accepts a field name or an offset.

**`function create`** is for an address auto-analysis missed.

- An address **inside** an existing function is refused (`invalid_request`, exit 3), naming the containing function, the offset and whether the address is an instruction boundary. Binary Ninja would otherwise truncate the host at a boundary, or leave an overlapping function decoding a different instruction stream at a mid-instruction address.
- `--allow-overlap` (batch field `"allow_overlap": true`) is for a deliberate cut of an over-extended function. The status then carries `overlaps=N` and names each host as `truncated` or `intact`.
- A preview's revert verifies the host is back as it was; a host that cannot be restored is `rollback_failed` with `dirty_after` true.
- An unmapped, non-executable or `--quick`-loaded target is refused.

**`function delete <address>`** removes an erroneous function entry, such as the shared tail a split-body warning names, and waits for reanalysis.

- It has **no clean undo**: it leaves a user override suppressing automatic function creation at that address, and recreating the entry does not restore its analysis or annotations. Save a database first if you need a baseline.
- `observed` reports `function_removed`, `function_at_entry`, `bodies_containing_deleted_entry` (`{address, name}`), `reanalysis_completed` and `clean_undo_available: false`. Verification requires the entry absent and reanalysis complete.
- A body containing the deleted entry proves only that the address is contained, not that the tail merged. Read the reported bodies with `bn disasm` and `bn decompile`.
- An attempted live deletion carries `irreversible_change: true` and `dirty_after: true` even when removal or reanalysis raises: a partial write cannot be ruled out. Observations not obtained are `null`; `function_at_entry: null` proves absence only with `function_removed: true`.
- If the command is interrupted, reconnect and inspect before saving or discarding.

**`class apply-types <Class>`** types a class for named virtual calls as one verified mutation.

- It declares the instance struct with a vptr at offset 0 typed as BN's `<Class>::VTable`, padded to the class card's `size` when one was recovered.
- On an existing instance struct it leaves a correct vptr alone (`unchanged`), retypes a single pointer-width member at offset 0 (`vptr_retyped`), adds the vptr when the bytes are free (`vptr_added`), and **refuses** anything else there (an embedded base, a padding array, a union) rather than overwrite it.
- It then retypes `this` on each of the class's own methods that has a parameter BN **named** `this`, and nothing else. A stripped build names no `this`, so no parameter is retyped there: position, slot and a vptr store do not establish which argument is the object.
- Skipped methods are counted by reason on the `skipped:` line; JSON lists each with a `check` (`bn proto get <address>`). Read that prototype and the decompile, then retype by hand with `bn local retype`.
- It refuses a class with no primary vtable, or one BN made no VTable type for; the refusal names the derived tables.
- By hand, the same steps are:

```bash
bn types declare 'struct `ns::Widget` { struct `ns::Widget::VTable`* vtable; int32_t field; };'
bn local retype ns::dispatch <this_local_id> 'struct `ns::Widget`*'
```

**`go rename`** applies names recovered by `bn go functions` and renames **auto-named `sub_*`/`nullsub_*` functions only**, as recognized by the name shape: exactly `sub_<address>` or any `nullsub_` prefix. A user-chosen name of that shape is also replaced; other names are skipped. After Go names land, it is idempotent and safe to re-run.

- For `go rename`, `--verbose` (alias `--diffs`) requests detail and `--summary` (alias `--quiet`) forces the compact summary. It takes the standard mutation flags (`--preview`, `--summary`, `--verbose`, `--format`, `--out`) and nothing else.
- It counts through its own counters, not one row per rename: `op_count` is candidates plus scan-time `skipped_user_named`. Already-named and interior-PC rows are scan-only skips, disclosed in `go_rename` and not counted.
- A zero-candidate run reports `measured: true`, zero counts, `dirty_after: false`, `committed: false` and exit 0.

## Previews and library types

Binary Ninja cannot undo a type-library import, so **a preview parses without importing**. Analysis the preview triggers can still leave new type IDs behind, which is what the retained-type guard below catches.

- When the text needs a type-library or type-archive type the view lacks (`pid_t`, `FILE*`, `struct timespec` by value), the operation fails `unsupported` (exit 3) with a message starting `not previewed:`, and nothing is imported. Run it live to import.
- `observed.library_name_matches` is a by-name lookup of names in the text that a loaded library defines. It is not a dependency list: a member merely named `FILE` is listed too. `observed.library_types` (for a tag only pointed at, `struct timespec* p;`) comes from the parsed types' own references.
- **A preview also fails (exit 3) whenever any new type ID remains at the end of the request**, whatever brought it in. `kept_library_imports` lists every retained type; in a preview that field name does not establish library provenance. Operations with evidence are `unsupported` and undone siblings `reverted`. When no operation can be credited the failure is batch-level: `unattributed_library_imports` lists the types, per-op failed counts may be zero, and `ok` is still false.
- **`dirty_after` does not count library imports.** Do not use it alone to establish that no types remain.
- The guard covers every preview entry point, including `function create`, `go rename` and `class apply-types`.
- Live results report imports too: full JSON names each one's library in `library_sources` (`{"ipc_perm": "SYSCALLS"}`), including imports that analysis triggers (a `function create` on a raw syscall stub). An import defined outside the operation's own thread is listed in `unattributed_library_imports`. The exception is `function delete`: types its reanalysis imports are not reported.
- `parse_performed: true` discloses actual parsing, including for a write that was `not_attempted`.

## Batch apply

Use `batch apply` for related writes that should verify and revert as one unit. Give it a concrete selector; a CLI `-t` wins over a manifest `"target"`. Do not use `"target": "active"` in a multi-target headless manifest. A quoted heredoc keeps comments literal:

```bash
bn batch apply -t <selector> --preview - <<'BN_EOF'
{"ops": [
  {"op": "rename_symbol", "identifier": "sub_401000", "new_name": "parse_record"},
  {"op": "set_comment", "address": "0x401020", "comment": "length is validated by caller"}
]}
BN_EOF
```

- The manifest is an object with an `ops` array. Validation runs before apply: a missing field or an unknown op refuses the batch.
- Ops apply in order, and each resolves names against the state earlier ops left. After a `rename_symbol`, refer to that function by its new name or its address.
- **Do not write the same key twice.** Each op is verified against the final state, so a later write invalidates the earlier op's result. Renaming one symbol twice through a chain (`sub_401000` → `foo`, then `foo` → `bar`, or the second rename naming it by address) stops the batch with `invalid_request` naming both operations, and it is rolled back. The message prints the fix: drop the earlier rename and make the later one rename the symbol by its address.
- **`function_delete` must be the only operation in its batch.** Mixed batches and multiple deletes are refused before any write, as is a preview of a singleton delete. A singleton manifest is `{"ops":[{"op":"function_delete","address":"0x402000"}]}`. Do not rely on rollback to restore a deletion.
- Large batches hold the exclusive write lock; split a manifest that exceeds the default 5000-op or 32 MiB request limits.

### Batch op kinds and required fields

`bn batch apply --help` lists every accepted kind; this table gives the required fields. The field names are the operation's real ones and differ across commands.

| `op` | required fields | one of | interactive equivalent |
|---|---|---|---|
| `rename_symbol` | `identifier`, `new_name` | — | `bn symbol rename` |
| `set_comment` | `comment` | `function` \| `address` | `bn comment set` |
| `delete_comment` | — | `function` \| `address` | `bn comment delete` |
| `set_prototype` | `identifier`, `prototype` | — | `bn proto set` |
| `local_rename` | `function`, `variable`, `new_name` | — | `bn local rename` |
| `local_retype` | `function`, `variable`, `new_type` | — | `bn local retype` |
| `data_retype` | `address`, `new_type` | — | `bn data retype` |
| `struct_field_set` | `struct_name`, `field_type`, `offset`, `field_name` | — | `bn struct field set` |
| `struct_field_rename` | `struct_name`, `old_name`, `new_name` | — | `bn struct field rename` |
| `struct_field_delete` | `struct_name`, `field_name` | — | `bn struct field delete` |
| `types_declare` | `declaration` | — | `bn types declare` |
| `function_create` | `address` | — | `bn function create` |
| `function_delete` | `address` | — | `bn function delete` (singleton batch only; no preview or clean undo) |
| `tag_add` | `type` | `function` \| `address` | `bn tag add` |
| `tag_remove` | — | `tag_id` \| `address` \| `function` | `bn tag remove` |
| `tag_type_create` | `name`, `icon` | — | `bn tag type create` |
| `tag_type_remove` | `name` | — | `bn tag type remove` |

Optional fields include `kind` for symbol rename, `overwrite_existing` or `type_name` for struct fields, `allow_overlap` for `function_create`, and `source_path` for declarations.
