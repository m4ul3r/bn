# bn reference — reading

Core read commands and JSON shapes for the `bn` skill. Specialist reads live beside this file: `evidence.md` (ABI call evidence, tables, hidden code surface), `dataflow.md` (`dataflow defuse/callgraph/values`), `classes.md` (C++ classes, vtables, RTTI) and `decompile_warnings.md` (what each `warning[<code>]` on a decompile means). See `../SKILL.md` for the map.

**Contents:** Commands (synopsis, forms, notes per command) · Data-symbol pagination cost · JSON reads and coverage (row shapes, hex addresses, when absence is proven) · Caller-static mapping

## Commands

<!-- synopsis:begin -->
```bash
# Every command also takes -i/--instance ID, --format {text,json,ndjson} and --out FILE; a command that reads a target takes -t/--target SELECTOR.
# A +label is shorthand, not an argument: +paged = [--limit N] [--offset N]; +range = [--min-address ADDR] [--max-address ADDR]; +est = [--estimate-output] (instead of --out, never with it); +all = [--all-instances] [--all-targets]
bn target info [--verbose] +est +all  # Show one target
bn target list  # List open BinaryView targets
bn function list [--count] [--sort {address,size,name}] [--reverse] [--mangled] [--min-size N] [--named | --unnamed] +paged +range +est +all  # List functions
bn function search [--query QUERY_FLAG] [--count] [--sort {address,size,name}] [--reverse] [--mangled] [--min-size N] [--regex | --exact | --word] [query] +paged +range +est +all  # Search functions by substring or regex
bn function info [--verbose] [--mangled] [--blocks] IDENTIFIER [IDENTIFIER ...] +est  # Show function prototype and variables
bn function cfg [--view {asm,mlil,hlil}] identifier +est  # Basic-block CFG of a function: blocks with rendered lines and outgoing edges
bn function structured-il [--view {hlil,mlil}] [--no-ssa] [--lines START:END] identifier +est  # Per-instruction structured IL (op, vars_read/written) for data-flow tooling
bn decompile [--addresses] [--lines START:END] [--force-analysis] [--include-annotations] [--explain] IDENTIFIER [IDENTIFIER ...] +est  # Render Binary Ninja Pseudo C for a function
bn il [--view {hlil,mlil,llil}] [--ssa] [--lines START:END] identifier +est  # Dump IL for a function
bn disasm [--mode {arm,thumb}] [--snap-to-instruction] [--lines START:END | --count N | --linear [N]] identifier +est  # Disassemble a function (slice with --lines or --count)
bn xrefs [--field FIELD_SPEC] [--any SYMBOL [SYMBOL ...]] [--fn-pointer-scan] [--mangled] [identifier] +paged +est  # List xrefs to an address or function; use --field for struct field xrefs
bn callsites [--context CONTEXT] [--caller-static] [--mangled] [--within WITHIN | --within-file WITHIN_FILE] callee +paged +est  # Find direct native callsites and exact caller_static addresses (all callers by default)
bn go functions [--count | --summary] +paged +est +all  # Recover Go function names from .gopclntab (Go 1.18/1.20+) — names the wall of sub_*
bn proto get [--mangled] identifier +est  # Show the current prototype
bn local list [--frame] function +est  # List locals with stable IDs
bn data vars [--end ADDR|NAME] [--limit N] (--at ADDR|NAME | --start ADDR|NAME) +est  # Typed data variables in the half-open address window [start, end), or the one variable at --at
bn data symbols [--query QUERY] +paged +est  # List named data symbols (address + name), including internal ones the exports list omits. Every page rescans the full population; use --out FILE without --limit for one whole-set request
bn read [--address ADDRESS_FLAG] [--length LENGTH] [--encoding {hex,escaped,bytes}] [address] [length] +est  # Read raw bytes at an address
bn types [--query QUERY] [--count] +paged +all  # List or search types
bn types show type_name +est  # Show one type
bn struct show struct_name +est  # Show one struct layout
bn strings [--query QUERY] [--mangled] [--regex] [--min-length MIN_LENGTH] [--max-length MAX_LENGTH] [--section SECTION] [--no-crt] [--probable-format-strings] [--count] [--with-xrefs] [--include-noise] +paged +est +all  # List or search strings
bn imports [--summary] [--count] [--query QUERY] [--regex] [--include-got] [--with-callers] +paged +est +all  # List imports
bn exports [--count] [--mangled] +paged +all  # List global/weak definitions from any symbol table, not loader-visible exports
bn sections [--query QUERY] [--count] +paged +est +all  # List binary sections with address ranges and permissions
bn tag list [--function FUNCTION] [--address ADDRESS] [--type TYPE] [--data] [--query QUERY] +paged +est  # List tags (all scopes, filterable)
bn tag get [--address ADDRESS_FLAG] [--function FUNCTION] [address] +est  # Get tags at an address or on a function
bn tag types +est  # List tag types (name, icon, built-in)
bn comment list [--query QUERY] [--scope {all,address,function}] [--mangled] +paged +est  # List comments
bn comment get [--address ADDRESS_FLAG] [--function FUNCTION] [address] +est  # Get a comment
bn bundle function [--include-annotations] identifier +est  # Export a function bundle
```
<!-- synopsis:end -->

Forms the usage line does not spell out:

```bash
bn function list --sort size --reverse --min-size 64     # largest functions first
bn function search --regex 'attach|detach|follow'
bn decompile handle parse_file main --lines 40:80        # several functions, one round trip
bn disasm 0x401234 --linear 16                           # physical instructions at an address outside any function
bn xrefs --field Record.length
bn callsites parse_record --within process_message
bn local list --frame handle                             # stack frame map: one row per stack offset, canary and saved-register markers
bn data vars --start 0x404000 --end 0x404100
bn tag list --type Bookmarks --function handle
bn comment get --function handle                         # the function's documentation comment, not an address comment
```

Notes:

- `function search` is a case-insensitive substring search over the demangled display name. Use `--exact` for a known API, `--word` for an identifier token, or an anchored `--regex` for a family. A regex-shaped zero-hit literal query may be retried as a regex; `regex_fallback` discloses that choice. Confirm a source or sink against the import and actual call target, not its name alone.
- **Names in text are demangled** (`demo::Widget::handle`): the spelling `decompile` and `class show` use, and one that resolves as an identifier. JSON keeps the raw `name` (mangled for C++) beside `display_name`, or a `*_display_name` key on rows that name a function indirectly (`function_display_name`, `callee_display_name`, `origin_callee_display_name`, `signature.rendered_display`). `--mangled` prints raw names instead; on `function search` it also matches raw names, and a default search whose query only a mangled name contains reports `mangled_only_matches`. Free-text caveats and notes keep raw names.
- `function list --count` counts all functions; `function search <query> --count` counts matches. `--sort size --reverse --min-size N` is useful for large functions. `--sort name` orders by the name the text shows: the demangled display name, or the raw name under `--mangled`. `--named` / `--unnamed` separate meaningful names from auto `sub_*` names.
- `target list` rows carry `selector`: that is the value `-t` takes. `function info` and `decompile` take several identifiers in one round trip; a miss becomes a failed row. `function info --blocks` adds basic-block ranges and edges. `il --level` is an accepted alias for `--view`.
- With no `--sort`, `function search` lists exact name matches first; any explicit `--sort` is plain order. `--exact` is case-insensitive. Import thunks are in neither `--named` nor `--unnamed`.
- `tag list` unfiltered walks every function (function tags and address tags); narrow it with `--function <fn>`, or `--data` for data tags alone. Bookmarks are `--type Bookmarks`. `comment list --scope all` (the default) includes function documentation comments.
- `struct show` on a struct BN records bases for (from debug info, say) shows `: Base` and inherited fields tagged `[from Base]` (JSON `bases`, `inherited_members`); `types declare` records no bases.
- `go functions` recovers Go names from `.gopclntab`; apply them with the `go rename` mutation. `bundle function` is an export and does not change the database.
- `exports` lists global/weak function and data definitions from any symbol table in BN's combined symbols; `exports list` is an alias, and `--count` counts that same population. It does **not** establish dynamic-loader visibility: on ELF a global definition may exist only in `.symtab`, not `.dynsym`. Use `readelf --dyn-syms` or `nm -D --defined-only` for the dynamic table.
- **Duplicate function start addresses are disclosed (#757).** Binary Ninja can hold more than one Function record for one start address. Where an answer holds such an address it publishes `duplicate_starts_collapsed` / `duplicate_starts_unresolved`, and every text face that answer reaches discloses it too. This entry states no more than that on purpose: every summary of what the collapse does to a given answer has been false on some shape of it, so the answer carries that truth and this page does not restate it.
- `evidence orient` reports `existing_annotations` at the top level. A restored `.bndb` can carry earlier names and comments. `decompile` omits stored annotation bodies by default; `--include-annotations` opts in. Redaction covers matching standalone or inline `//` annotation lines, not arbitrary block comments or differently rendered text. Use `--addresses` when mapping a rendered line back to code.
  - A comment this bridge wrote and verified (`bn comment set`, `--function`, or `batch apply`) is not redacted: it renders as `// [this session] <body>`. Its location and body must both match; a body also stored somewhere else stays redacted. `py exec` writes do not count. Text mode ends with `note: N stored comment line(s) hidden as <annotation redacted>`, and JSON `annotation_summary` carries `hidden` and `session_shown`.
  - `comment list` and `comment get` rows carry the same judgment as `written_this_session` (`comment get --function` also has `function_doc_written_this_session`), and text marks those rows `[this session]` (the single-comment `comment get <addr>` text stays the bare body). `false` means unknown, not "someone else wrote it": a `py exec` write, a GUI edit, a comment written before a `session restart`, or one from a database all read `false`.
- `strings` orders a dump by section tier: `.rodata`-like first, `.data`-like next, then code bytes that decode as text and linker metadata (`noise_strings` / `noise_sections`), in address order within a tier. A raw image or a section-header-stripped ELF has no tiers and lists in plain address order. `data_sections` names the data sections the listing drew on, and `--section` pins one section. `evidence orient` samples only the first two tiers (`sample_sections`), with `sample_fallback` when a view has no strings there.
- `bn decompile handle parse_file main` uses one bridge call and preserves the requested order. A missing identifier keeps its row and makes the command exit 2. One identifier retains the single-function `.text` shape; several return `{"kind": "decompile_batch", "requested": 3, "resolved": 2, "functions": [...]}`. Each `functions[]` row is `{"identifier", "ok": true, "decompiled": {"function": {"name", "address"}, "text", "warnings", "warning_rows", ...}}` -- the single-function result under `decompiled` -- or `{"identifier", "ok": false, "error"}`. The name and address are at `.functions[].decompiled.function.name` / `.address` (the row itself has neither; `.identifier` is what you asked for), and the body at `.functions[].decompiled.text`, not `.items[]`. An `analysis_skipped` stub is not a body; `--force-analysis` analyzes that function and can be slow.
- `proto get` prints the display name (`--mangled` for the raw symbol); JSON `function` carries `name`, `raw_name` and `display_name`. The printed prototype is not itself a valid `proto set` string: spell `::` names in backticks and rename a `this` parameter, which BN's parser rejects (use `self`, or the exact spelling a refusal suggests): ``void* method(struct `ns::Cls`* self, void* arg2)``.
- `proto get` adds three observations, none of them a verdict:
  - `implicit_object_note`: the first parameter's current name and type, beside the fact that BN's demangled signature describes a leading object parameter. It does not say who set them or verify an ABI.
  - `first_argument_entry_value` (`{direct_call_sites, checked, entry_value, registers, truncated}`): at how many direct call sites, of at most 32 inspected, the first argument is a register the caller never set (`entry_rdi`). Itanium mangling does not mark a member static, so this is evidence a `Class::method` may be static; a member forwarding its own `this` also counts.
  - `undefined_types[]` with `undefined_type_note`: named types the prototype references that the view does not define. `proto set` refuses such a prototype (`Reference to unknown type`) until the type is declared; the note prints the command, e.g. ``bn types declare 'struct `ns::Cls`;'``.
- `decompile` JSON keeps `warnings` as a list of sentences, the same shape `il`, `bundle` and `evidence` use, and adds `warning_rows`: the same warnings in the same order as `{code, summary, detail, address}` plus structured facts (`calls`, `addresses`, `types`, ...). `address` is the first reported site for a grouped warning, or the function entry for a function-wide warning; grouped site lists remain complete. Each `detail` is the matching `warnings` sentence. Text prints one `warning[<code>]: <summary>` line each; `--explain` adds the detail (what it means, what to do) under each. Filter on the code, not on `^warning`: dropping every warning also drops the dropped-argument findings. Codes: `arity`, `jump`, `branch`, `offset`, `select`, `layout`, `split`, `callee_split`, `fragment`, `string`, `stub`, `thunk`, `forced_data`. A `/* bn: ... */` comment on a Pseudo-C line (after the code, before any `//` comment) is bn's note, not Binary Ninja's; a `❓` line is control flow Binary Ninja could not resolve.
  - What each code means and what to do about it is in `decompile_warnings.md`.
- `disasm --lines START:END` and `--count N` count rendered function rows, not bytes. `disasm <addr> --linear N` walks physical instructions and undecodable `.byte` units outside recovered blocks. For width, branch, or bounds claims, inspect the instruction operands. On Thumb, include the preceding `IT` instruction and every covered instruction. A call or branch whose destination (from BN's instruction info) the view names prints that name after it, `bl 0x400880 <socket>`, `b 0x400b60 <fold_value>`, here and in `callsites` context; a local branch target, an `adrp` page and any other immediate stay bare.
- `function cfg` contains block edges. In asm view, edge `to` values are addresses; in MLIL/HLIL they are IL instruction indexes. `data vars` takes `--at` (the one variable starting there) or a `--start`/`--end` window; `data symbols` lists internal DataSymbols that exports omits. These read under the shared read lock, unlike arbitrary `py exec`.
- Address operands of `read`, `data vars`, `data retype` and `xrefs` take a symbol name: data symbols first, then function symbols; two addresses under one name are refused, not picked. A rendered `data_<hex>`/`sub_<hex>` name resolves to the address it spells only when no symbol has that name and the address is mapped (a function start for `sub_`); `j_sub_<hex>` thunk names do not, since they spell the jump target. The same rule lets `symbol rename` and `batch apply` rename a `data_<hex>` global the decompile printed. The result carries `resolved_symbol` and text prints `note: resolved '<name>' … @ 0x…`.
- `bn read <addr> [N]` (or `--length N`) reads mapped bytes, with a hard ceiling of 100000 bytes per request. A short mapped read sets `short_read`; a request above the ceiling sets `capped`. Either is partial, with `requested_length` and a note. `--encoding escaped` prints the bytes as a quoted C-escaped string (`\0`, `\n`, `\xHH`, one escape per byte), so the NULs between adjacent short strings stay visible. Under `--encoding bytes`, the note is visible on stderr while stdout carries the raw bytes; NULs are invisible on a terminal, so use it for redirection or `--out`. An unmapped start errors.
- `strings --min-length/--max-length` count decoded characters, not storage bytes; a row's `length` is bytes and `chars` is characters. Every row carries `section` (null when no section claims the address). Text clips a value at 200 characters and names the rest (`… (+N chars; full value: --format json or bn read <addr> <len> --encoding escaped)`); JSON keeps it whole.
- `strings --query` drops matches in code bytes and linker metadata (`.dynstr` import names, `.symtab`, `.text`) unless `--section` pins a section or `--include-noise` is given; `noise_dropped` / `noise_dropped_sections` count them. `--with-xrefs` adds, per listed string, the functions that reference it (`xref_functions`, first 8, plus `xref_function_count`, `code_ref_count`, `data_ref_count`); a count that could not be read is `null` with a `code_ref_note` / `data_ref_note`, never `0`. On a binary with `.gcc_except_table` the result carries `unreferenced_note`, as does an `xrefs` answer with no reference: catch blocks are entered through landing pads BN does not analyse, so 0 references does not show an address is unused.
- `imports --with-callers` adds, per listed import, the functions that call it (`callers`, first 8, plus `caller_count` and `code_ref_count`) from BN's recorded code refs; a row whose refs could not be read has `null` counts and a `callers_note`. The text counts the listed rows with no recorded refs, where `bn xrefs <import>` also scans function LLIL for calls.
- `xrefs --any` marks each probed string address with `[string]` in text (`target_kind: "string"` in JSON), distinct from function/symbol rows. Use `strings --query <text> --with-xrefs` to name its referencing functions rather than only counting them.
- `target info` states `needed_libraries` (DT_NEEDED), `soname`, `rpath` and `runpath`. An `imports` row's `library` comes from the symbol's version requirement (`library_source: "symbol-version"`) or BN's per-library namespace (`"namespace"`). `library: null` with `library_note` means bn could not attribute the import that way, not that the symbol is unversioned: the loader picks the library at run time from DT_NEEDED, which the listing names in `unattributed_note`. bn reads no file other than the target. A dynamic-section value out of range for the file is skipped and named in `dynamic_section_notes`.

Before an unfamiliar large read, use `--estimate-output` to measure its output without emitting the body; then slice with `--limit`, `--lines`, or `--out`.

## Data-symbol pagination cost

`data symbols` pages 100 rows, but **every page rescans the full named-symbol population** under the shared read lock; only row building is limited to the page. For an index that needs every symbol, make one request:

```bash
bn data symbols --offset 0 --out /tmp/bn-data-symbols.json   # omit --limit: uncapped, one request
bn data symbols --offset 0 --limit 50000 --format json     # one large page; whole set only if total <= 50000
```

`--out` removes the default page limit, but an explicit `--limit` still wins and a nonzero `--offset` still skips rows. Check `has_more` before treating a numeric-limit result as complete. Programmatic callers send op `data_symbols` with `{"offset": 0, "limit": "all"}` for the whole set (the response echoes `limit: null`); omitting `limit` or sending `null` requests the default 100-row page, and CLI `--limit` accepts a positive integer, not `all`.

## JSON reads and coverage

Most collections use `{kind, items, total, offset, limit, returned, has_more}`. Inspect `kind` before selecting a container. Common leaves:

| Read | Rows or payload |
|---|---|
| `strings` | `.items[].value` |
| `function list` / `function search`, `imports`, `exports` | `.items[].name`, `.items[].address`; function rows also carry `.size` in bytes, which is `0` with `.size_known: false` when unknown |
| `sections` | `.items[].name`, `.start`, `.end`, `.length`, `.semantics` |
| `types` | `.items[].decl`, `.layout`, and aggregate `.members[]` |
| `local list` → `.items[]` | same list retained under `.locals`; rows carry `.local_id`; stack rows carry `.distance_to_next_slot` (slot pitch, not object size; the top negative slot measures to entry-SP offset 0 even when no slot is recovered there) |
| `local list --frame` → `.items[]` | one row per distinct stack offset: `.storage`, `.kind` (`local`/`saved_register`/`canary`/`return_address`/`caller_frame`), `.names`, `.distance_to_next_slot`, `.to_canary`, `.variables[].local_id`; top level `.canary_storage`. Canary evidence requires a full-ABI-word guard load and copy; TLS identity comes from architectural registers, not mutable local names. |
| `xrefs` | `.items[]`, with `.kind` and `.caller_function` per reference |
| `callsites` | `.items[].caller_static`, `.callee`, `.containing_function` |
| `comment list` | `.items[].comment`, `.scope` (`address` or `function_doc`) and `.written_this_session` |
| `tag list` | `.items[]`; `tag get` instead uses `.tags[]`; `tag types` uses `.tag_types[]` |
| `evidence function` | `.calls[]`, plus pagination metadata |

Addresses in JSON are hex STRING values such as `"0x401000"`; convert before arithmetic. `row_fields`, when present, lists the keys EVERY row carries; `row_fields_optional` maps the keys only some rows carry to the condition that sets them (`code_ref_count: "--with-xrefs or --probable-format-strings"`), so read those with `.get()`. A zero-hit read may have no schema for a kind without a declared schema.

**Absence requires a complete read.** Check `has_more`, caps, and scan notes. When the default page of 100 cut a listing short (no `--limit`, no `--out`), stderr carries `note: the default --limit 100 cut this page short (N of TOTAL); …` in every format, so a pipe or a JSON read still sees it. In particular, an import xref scan may return `items: []` with `truncated: true` and `scan_note`; text prints `note: the caller scan was TRUNCATED`. That means unknown, not zero callers. For high-fan-in `callsites`, `total: null` is a lower bound: inspect `total_lower_bound`, `scan_truncated`, `caller_scan_truncated`, and `caller_scan_note`. Either truncation flag prevents a complete-caller claim. A determined integer total must remain stable across pages.

`Client.collect` and both `bn-kernel` backends report callsite coverage from the final request's cumulative scan, not the first page or a sum of page counts. The scan starts at row zero and includes lookahead, so `callers_scanned` and `total_lower_bound` need not equal the number of returned rows, especially with finite limits, nonzero offsets, or zero-row probes. An exact `total` replaces the lower bound; `total_lower_bound` is then omitted. A terminal `has_more: false` can still accompany `caller_scan_truncated: true` and `total: null`: all discovered rows were exhausted, but caller enumeration remains incomplete.

## Caller-static mapping

`bn callsites` returns native `call_addr` and post-call `caller_static` (the return address). Prefer it over hand-written `py exec` for exact caller mapping:

```bash
bn callsites parse_record --within process_message --caller-static
bn callsites parse_record --within-file /tmp/callers.txt --format json
```

`--within-file` accepts one function identifier per non-empty line, with `#` comments. Each text label (`call_addr`, `caller_static`, `containing_function:`, `callee:`, `hlil_statement:`, `pre_branch_condition:`, `arity:`, `call_index:`, the `context:` block's `call_instruction`) is the JSON key that carries the value. A tail call (`b callee`) has the HLIL statement BN renders for it (`return callee(a, b) __tailcall`) and the condition it sits under. `arity` is the finding `decompile` marks on that call: the argument registers the statement does not render with each value when known (`+1 arg not rendered: x1 = 0x4008e0 (on_packet)`), or that a no-parameter prototype's rendered arguments are BN's guess; a row without it had no such finding, which does not prove every argument is shown. A variadic callee's `callee_variadic` note prints `bn evidence function <caller address>` and `bn disasm <caller address>` for that row's caller, with this invocation's `-i`/`-t`. A null `hlil_statement` means BN could not localize a safe statement; JSON may include a bounded `decompile_excerpt` for context. The excerpt is built for the requested page, so use `--limit` to bound its cost. Caller enumeration can stop at its budget; a short list with `caller_scan_truncated: true` is not proof that other callers do not exist.
