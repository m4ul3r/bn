# bn reference — dataflow

`dataflow`: one variable's definition and uses, the values an instruction can hold, and resolved call edges, per function. Core reads are in `reading.md`.

## Commands

<!-- synopsis:begin -->
```bash
# Every command also takes -i/--instance ID, --format {text,json,ndjson} and --out FILE; a command that reads a target takes -t/--target SELECTOR.
# A +label is shorthand, not an argument: +est = [--estimate-output] (instead of --out, never with it)
bn dataflow defuse --var VAR identifier +est  # Show the SSA definition site and use sites of a variable
bn dataflow callgraph [--direction {callees,callers,both}] [--no-resolve-indirect] [--per-site] [--mangled] identifier +est  # Resolved callees/callers (indirect targets via value-set)
bn dataflow values --at AT identifier +est  # Instruction/source value-set and separate call-destination value-set
```
<!-- synopsis:end -->

```bash
bn dataflow defuse handle_packet --var 'len#2'                 # name, local_id, or name#ssa_version
```

## Picking one

| Question | Command |
|---|---|
| Where is one variable defined and used? | `dataflow defuse` |
| What can this register/variable hold here? Where does this indirect call go? | `dataflow values` |
| Who calls / is called by this function, indirect targets included? | `dataflow callgraph` |

## values, callgraph

- `dataflow values`: `possible_values` is the instruction's or assignment source's value set, and `value_basis` says which expression supplied it. For a call or tail call, `call_destination` carries the destination's own `expression` and `possible_values` separately. Destination addresses are not return values, and an unknown destination stays unknown.
- `dataflow callgraph` text prints one row per distinct callee/caller with a count and first sites; `--per-site` prints one row per call. Indirect targets come from the value set, one row per site. JSON is always per site and carries `display_name`.
