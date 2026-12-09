# bn reference — dataflow and taint

`trace`, `dataflow` and `taint`: where a value comes from and where it goes. Core reads are in `reading.md`.

**Contents:** Commands · Picking one · trace, defuse, values, callgraph · Taint: what you may claim · Backward frontier leaves · Forward frontier leaves and caveats · Model overlays (`--models FILE`)

## Commands

<!-- synopsis:begin -->
```bash
# Every command also takes -i/--instance ID, --format {text,json,ndjson} and --out FILE; a command that reads a target takes -t/--target SELECTOR.
# A +label is shorthand, not an argument: +est = [--estimate-output] (instead of --out, never with it)
bn trace [--arg ARG] [--view {mlil,hlil}] [--max-depth MAX_DEPTH] [--interprocedural] [--ip-depth IP_DEPTH] [--mangled] identifier address +est  # Backward slice: trace a call argument through SSA use-def chains to its origin
bn dataflow defuse --var VAR identifier +est  # Show the SSA definition site and use sites of a variable (argument set-up for a call whose under-recovered callee dropped its stack-passed args is disclosed as a call-model truncation)
bn dataflow callgraph [--direction {callees,callers,both}] [--no-resolve-indirect] [--per-site] [--mangled] identifier +est  # Resolved callees/callers (indirect targets via value-set)
bn dataflow values --at AT identifier +est  # Instruction/source value-set and separate call-destination value-set
bn taint forward --function FUNCTION --source LOCATOR [--max-depth MAX_DEPTH] [--max-iters MAX_ITERS] [--resolve-map FILE] [--unknown-call {conservative,stop}] [--sink-class CLASS] [--models FILE] [--verbose] [--mangled] +est  # Forward taint: trace untrusted data from sources to sinks
bn taint backward --function FUNCTION --sink LOCATOR [--max-depth MAX_DEPTH] [--resolve-map FILE] [--models FILE] [--verbose] [--mangled] +est  # Backward taint: slice a sink's arguments back to their origin
bn taint models [--role {source,sink,propagator}] [--class CLASS] [--present] [--callsites] [--all-sites] [--callsite-limit N] [--mangled] [--models FILE] +est  # List the taint model catalog (sources/sinks/propagators); with a target, which are present
```
<!-- synopsis:end -->

Locators (indices are 0-based):

```bash
bn taint forward -f handle_packet --source param:0             # a recovered named formal
bn taint forward -f handle_packet --source call:recv           # every output recv's model declares: return AND buffers
bn taint forward -f handle_packet --source arg:recv:1          # one argument of one callee
bn taint forward -f handle_packet --source var:buf --source ret:getenv
bn taint backward -f handle_packet --sink arg:memcpy:2         # slice memcpy's length back to its origin
bn dataflow defuse handle_packet --var 'len#2'                 # name, local_id, or name#ssa_version
bn trace handle_packet 0x401234 --arg 1                        # where argument 1 of the call at 0x401234 originates
```

## Picking one

| Question | Command |
|---|---|
| Where does this one call argument come from, inside this function? | `trace` |
| Does untrusted input reach a dangerous call, across calls? | `taint forward` |
| What feeds this sink argument, and is it bounded? | `taint backward` |
| Where is one variable defined and used? | `dataflow defuse` |
| What can this register/variable hold here? Where does this indirect call go? | `dataflow values` |
| Who calls / is called by this function, indirect targets included? | `dataflow callgraph` |

## trace, defuse, values, callgraph

- `trace` follows MLIL SSA backward inside the caller. `--interprocedural` also follows return values into internal callees. It never maps callee parameters up into callers and never follows writes through an output pointer: that boundary is the leaf `out_param_not_followed` (`interprocedural_out_param_not_followed` with the flag). Climb callers yourself with `xrefs` and another `trace`.
- A `trace` step whose value is the address of a local (`x1 = &var_68`) ends at an `address_of_local` frontier: stores into that local are not followed. When the traced argument is that address, the hint prints the `bn taint backward` command that slices those stores and a `bn taint forward` for an output pointer; run those.
- `dataflow defuse`: a use that only sets up an argument for a call whose recovered model dropped its stack-passed arguments is reported as `hint: call ... call-model truncation`. Nearby stack stores are candidates, not proven call arguments.
- `dataflow values`: `possible_values` is the instruction's or assignment source's value set, and `value_basis` says which expression supplied it. For a call or tail call, `call_destination` carries the destination's own `expression` and `possible_values` separately. Destination addresses are not return values, and an unknown destination stays unknown.
- `dataflow callgraph` text prints one row per distinct callee/caller with a count and first sites; `--per-site` prints one row per call. Indirect targets come from the value set, one row per site. JSON is always per site and carries `display_name`.
- `taint models`: `--present` needs a target. `--callsites` lists real calls from application callers; stub and inlined rows are counted and shown only with `--all-sites`. Text prints 10 rows per model and counts the rest; `--callsite-limit 0` prints all.

## Taint: what you may claim

Everything taint reports is relative to Binary Ninja's lifted MLIL and to the models in use.

| To claim | Require | Even then |
|---|---|---|
| No modeled flow reached an enabled sink class in this run (forward) | `diagnostics.safe_to_report_all_clear: true` | It is not absence of bugs. Report every entry of `diagnostics.all_clear_caveats` with it. `file_write`, `net_write` and `recv_overflow` sinks are off unless enabled with `--sink-class`, so name the classes the run covered |
| This slice is the whole origin set (backward) | `diagnostics.safe_to_report_complete_slice: true` | False whenever a frontier leaf remains, the run was truncated, or a slice `origin.kind` is `unresolved` |
| The sink argument is bounded | `bounded: true` on that sink in `sink_status[]` | A fact about that argument's value, not about bytes a pointer argument reads |
| A specific access has this width or address | The instruction in `bn disasm <fn>` or `bn il <fn> --view llil` agrees with the MLIL | A lift that erases machine semantics (an x86-64 `0x67` address-size store lifted as a full-width one) is inherited by every claim; bn does not repair the lift |

JSON shapes: forward flows are `reached_sinks[]`, each with `.sink` and `.path`. Backward results are `slices[]`; top-level `sinks` only repeats the query, and `sink_status[]` says whether each sink was seeded or proven `bounded`. With several `--source` flags each source is also run alone: a flow names a source only when exactly that one reaches the sink alone, `source_candidates` lists every source that does, and otherwise the source is `multiple`.

Rules that hold on every run:

1. **A sink that reads through a pointer is never a complete slice.** No call and no store certifies a buffer's bytes, so a slice through a local buffer's contents is always incomplete. Value sinks (a `malloc` size, a `memcpy` length) can be complete.
2. **The sink model decides pointer or value, not BN's type.** Command, path, format and string classes, a `format_arg`, and a `*arg:N` the model reads are pointers. `alloc_size`, `overflow_len` and `fortified_overflow` arguments are values. A mixed sink (`write`, `send`, `fwrite`) names its buffer in `sink.pointer_args`. The role also holds for an argument recovered only from its ABI register (`recovered_from_register: true`) and for an indirect call pinned by `--resolve-map`.
3. **An argument no model gives a role is treated as a pointer** and blocks with `sink_role_unknown`. Declare it a value with a `--models` overlay to get a completable slice.
4. **No call proves a byte was written**, not `snprintf`, `strcpy`, `memcpy`, `read`, `fgets` or an `_chk` variant: a requested length is not a delivered length. The call is still walked as a writer, so its inputs stay in the slice as candidate origins.
5. **Stores are reported as facts, never as proof**, and covered bytes do not establish a NUL terminator.
6. **Read-only data is not trusted as the file's bytes**: the loader may have relocated it. A load from a fixed address nothing in the function wrote is a frontier, even in `.rodata`.
7. **No class is lowered from a register read**, so a forward result can overstate a flow but does not hide one.
8. **A multi-sink query is complete only when every selected sink is.**

## Backward frontier leaves

A leaf is why the slice is incomplete and what to check by hand. Where a leaf prints a `next_action`, run it as printed.

| Leaf | Meaning | Check |
|---|---|---|
| `pointer_demand_not_certified` | On every pointer-consuming sink, including a literal or fixed address with no backward seed (`popen("ls")` is an incomplete answer, not a refusal). `objects[]` lists each object the pointer may read: `kind` (`local`, `global`, `got_or_extern` with `slot`, `literal` / `constant_address` with `address` and `segment_writable`, `loaded_pointer`, `parameter`, `returned` with `may_point_into`, `unknown`) and `offset` (where the pointer lands in it; `null` when not constant) | Read each listed object; the description never decides completeness |
| `region_store_proof_not_certified` | Visible stores cover every consumed byte: `stores_cover` (`[start, end)`), `region`, `unproven` | `bn il <fn> --view mlil`: confirm the consumer reads only those bytes and the local is the whole object |
| `address_of_local_unresolved` | The walk could not account for a local buffer's bytes: a call filled it (`region`, `unproven`, `calls`), an unmodeled call received its address, a path leaves a consumed byte unwritten, a store goes through a pointer the walk cannot resolve, or the memory chain passed its budget (`stats.truncated`, cause `memory_chain`) | `bn callsites <callee> --within <fn>`: confirm destination and length cover the consumed bytes on every path |
| `object_extent_unknown` | The demand lies before or past the object (`cause: outside_object`) or its offset is not one constant on every path (`offset_unknown`) | Resolve the pointer arithmetic in `bn il` |
| `pointer_object_unresolved` | The pointer has no local behind it: a heap allocation, a pointer parameter, a GOT-loaded global, a loaded pointer. Its writers in the function are walked, but its extent and prior contents are unknown | Follow the pointer to its allocation or caller |
| `global` (origin `global`) | A writable global buffer or struct member, or an element at a variable offset such as `g_hosts[i]` | `bn xrefs <global>` for its other writers |
| `field_load_unresolved` | A loaded value whose bytes cannot be fully attributed; `detail` names the cause: a call on the path, another memory definition, function entry, a read-only table at a variable index, an inexact address | Find the writers of that field outside this function |
| `sink_role_unknown` | No model gives this argument a role (`callee`, `arg_index`). `declare_value_role.entry` is a template overlay entry: replace `VALUE_CLASS` and `OTHER_ROLES` | Add the entry with `--models FILE` and re-run the same command |
| `sink_unseeded` | A selected sink had no backward seed | Confirm the call is in that function: `bn callsites <callee> --within <fn>` |

How the walk reads a buffer, for interpreting those leaves:

- A consumer reads its *consumed region*: from the offset its own pointer lands at to the end of the object, including bytes after a member (an unterminated member runs into the next). A load or a by-name field read consumes exactly its own bytes.
- A slice that reaches `p = &local_buf` continues through every writer of the buffer: modeled fills (to their operands), plain stores, stores through a loop cursor, literal fills and the length of a bounded fill. A parameter or source copied in by an older writer outranks a later literal append as the origin.
- A pointer a call returned (`p = fgets(c, 64, f)`) reads whatever object the call was handed to write. A modeled source's own returned buffer (`getenv`) stays its origin.
- Two addresses are the same slot only when both are built from the same root by copies and constant offsets. A narrowed, converted or loop-carried address is only a may-alias: writes through it are disclosed and cover nothing.
- Once `&buf` is stored somewhere or handed to a call, it has escaped: every later reload may alias the buffer, and every call may have written it. Two pointer values are never assumed distinct; distinct stack locals and non-overlapping constant ranges are.
- A `{}`-modeled callee handed `&buf` is named in `assumptions`: the slice trusts it writes nothing tainted.
- A constant table read at a variable index walks the index. A read-only table leaves `field_load_unresolved`, a writable one a `global` leaf; an index that walks to a parameter keeps the parameter as the representative origin, and the slice is still incomplete. So `malloc(readonly_sizes[i & 3])` is incomplete by design.

## Forward frontier leaves and caveats

| Signal | Meaning | Check |
|---|---|---|
| `indirect_call_unchecked` | The source is a buffer its model fills (`call:recv`, `arg:read:1`) and an unresolved indirect call in the *source function* can run after it. It withholds the all-clear even when the call is unrelated | Pin the target with `--resolve-map` (the walk then descends into it, which still does not show it receives the buffer), or seed the buffer with a `var:` source |
| `diagnostics.all_clear_caveats` (text `not covered:`) | For those same buffer seeds, what the callback gate does not cover: other copies of the pointer, indirect calls inside callees, pinned or value-set targets, computed jumps. Empty for `param:`, `var:`, `ret:` and scalar `arg:` seeds | Check those gaps by hand |
| `return_value_unrecovered` | BN's IL lost a return value: the callee's returns carry no value while the result is used, or a descended internal call with tainted arguments has no MLIL result. A void function taking tainted arguments also trips it | `bn disasm` after the call: is the return register used? |
| `source_seed_misanchored` | A scanf-family `call:` source seeds the model's whole destination range, and BN recovered a stale extra argument. No destination is dropped | Compare the call's real arguments in `bn disasm` |
| `format_destination_unrecovered` | A constant format writes more destinations than BN recovered arguments; names the missing count. Its absence does not prove every destination was recovered: only the format's start is checked for read-only storage, and a positional format (`%2$s`) is not checked at all | Seed those pointers by hand |
| `varargs_not_followed` | A correctly variadic callee received `...` arguments the walk does not track. Not evidence that the prototype is wrong | Model the callee with `--models` |
| `prototype_status_unknown` | BN could not determine whether the callee is variadic | `bn proto get <callee>` before diagnosing |
| `signature_under_recovered` | Confirmed extra arguments disagree with a nonvariadic prototype | Repair with `bn proto set`, re-run |
| `sink.arity_mismatch` | The model declares an argument BN's prototype dropped. Present **with or without** `sink.via == "abi_register"`, so key on `arity_mismatch`. Fields: `recovered`, `dropped`, `register`, `callee_ref`, `callee_variadic`, `recovery_advice`, `class_from` | `bn proto get <callee_ref>`; repair only a demonstrated discrepancy with `bn proto set`, re-run |
| `class_from: "model"` | The tainted argument itself was dropped and read from its ABI register: the class is the model's own and **unproven** | Recover the argument first |
| `class_from: "recovered_args"` | The class was decided without the dropped arguments and may differ under a complete prototype | Same |
| caveat `in-binary X was not analysed` | BN skipped the callee (too large, failed lift); listed in `stats.analysis_incomplete_functions` | `bn decompile <addr> --force-analysis`, re-run |
| caveat `in-binary X is a thunk` | Taint does not follow the thunk; it names each tail-call target that resolves | `bn decompile <target>`, else `bn disasm` |

Text marks arity-affected classes as `path_injection[1 via ABI register]` or `bounded_len[1 arity mismatch]`, and the flow row says `(arg 1 via x1, arity mismatch)`.

Also true of forward runs:

- A tail call is treated as a return, so a tainted callee return reaches the caller's return. Tainted arguments alone do not taint a callee whose return is clean.
- `param:N` selects recovered named formals, not a variadic tail. An unavailable formal is not evidence that the signature needs repair, and repeating a correct variadic declaration does not restore missing arguments.
- A correct prototype is not a taint model: for an opaque buffer writer, model its writes with `--models`.
- Advice bn cannot complete is printed as a `template` with UPPER-CASE blanks to fill in.

Commands printed in hints, notes and warnings already carry this run's `-i`/`-t` and shell-quoted locators: run them as printed. Caveat prose uses display names, or raw symbols under `--mangled`; command locators stay raw. A taint `sink.callee` is the model key, which drops a symbol's leading underscores (`strcpy_chk`); `sink.callee_symbol` is the real symbol (`__strcpy_chk`).

## Model overlays (`--models FILE`)

Keys are current symbol names (`sub_*` included on stripped targets), never addresses. Entries nest `sink` or `sources`:

```json
{"app_recv": {"sink": {"class": "overflow_len", "len_arg": 1, "buf_arg": 2}}}
{"app_recv": {"sources": [{"to": "*arg:2"}, {"to": "ret"}]}}
{"app_send": {"sink": {"class": "net_write", "tainted_args": [1, 2], "pointer_args": [1]}}}
{"read": {"return_bound": {"max_from_arg": 2}}}
```

- In `sources`, `*arg:N` is the pointed-to buffer, `arg:N` its value and `ret` the return.
- `pointer_args` names the buffer of a mixed buffer-and-length sink; backward slicing reads the other tainted arguments as values.
- An entry with **any flow role** (`sources`, `sink`, `propagates`, `writes`, `varargs`, `continuation`) **replaces the whole model**; omitted roles are not inherited. Start from the current model in `bn taint models --format json`.
- An **annotation-only** entry (`return_bound`, `arity_capped`, `destinations_unmodeled`) merges into an existing flow-bearing model and keeps its roles: the last example keeps the builtin `read` source and sink roles. Adding `"sources": [{"to": "ret"}]` to it would instead replace `read` and drop its buffer source and sink.
- A benign `{}` builtin such as `puts` cannot be annotated; supply a flow role, or `{}` to replace it with a benign marker.
- Refused, with the expected shape named: sink fields (`class`, `tainted_args`, `len_arg`, `buf_arg`) beside the symbol with no `sink` under them, an entry with no recognized role, and an empty role (`"sources": []`).
- The same rules apply to `taint models --models`. Its `models:` header counts entries that carry a role and reports `{}` or `_comment`-only entries as `benign`; a `writes` role (`bzero`) lists under propagators as `literal->*arg:N`.
