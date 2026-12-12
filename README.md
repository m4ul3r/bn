# bn

`bn` is a coding agent-first CLI for Binary Ninja. It gives a shell session or tool-calling agent stable commands, structured output, and access to the same live Binary Ninja database you already have open in the GUI.

## Headline Features

- Query live Binary Ninja state from the shell: targets, functions, callsites, decompile text, IL, disassembly, xrefs, types, strings, and imports.
- Execute Python inside the Binary Ninja process instead of maintaining a separate headless workflow.
- Apply mutations with `--preview`, capture decompile diffs, and verify the live post-state before reporting success.
- Emit structured `json` or `ndjson` output and return token counts so agents can budget context intelligently, with opt-in spilling of oversized results to files (`BN_SPILL_TOKENS`).

## Install

Recommended setup: install the CLI, the Binary Ninja companion plugin, and the bundled agent skills.

`bn` is **POSIX-only** (#824): its transport is built on `fcntl` file locks and `AF_UNIX`
sockets, and the bridge registry lives under POSIX cache paths. Linux is the primary
target; macOS uses the same code paths. There is no Windows build — importing `bn.cli`
there raises a named `RuntimeError` saying so, instead of a bare `ModuleNotFoundError`
for `fcntl`.

Install the CLI on your PATH:

```bash
uv tool install -e .
```

Install the Binary Ninja companion plugin:

```bash
bn plugin install
```

That links [`src/bn_agent_bridge`](src/bn_agent_bridge) into your Binary Ninja plugins directory.

Install the bundled Claude Code/Codex skills:

```bash
bn skill install
```

That symlinks the ordinary skill (`bn`) into `~/.claude/skills/` by default. If `~/.codex/` exists, it also installs them into `~/.codex/skills/`. Use `--mode copy` if you want standalone copies instead. Restart your agent to pick up a new or renamed skill.

Project workflows are separate and opt-in, even with a Commercial/Ultimate license. The default install excludes `bn-projects`; installation adds optional guidance, not a license check or new Binary Ninja capabilities. Install only that skill explicitly with:

```bash
bn skill install projects
```

Re-running either install is safe: an existing link (or byte-identical copy, under `--mode copy`) of the same source, or a skills root linked to the source itself, is reported as already installed. A different destination is not reported as installed: `skill install` lists it and exits `1`, and `plugin install` refuses it. Both installers default to text; use `--format json` for structured output.

To remove what the installers wrote:

```bash
bn plugin uninstall
bn skill uninstall            # every skill this checkout ships, bn-projects included, from every known skills root
bn skill uninstall projects   # only bn-projects
```

Uninstall applies the same ownership rules as `--force`: it removes a link (without following it, whatever it points to), an empty directory, or a marked copy — **discarding local edits and added files** in that copy — and refuses anything else, including an entry it cannot inspect (an unsearchable skills root). Every entry, its contents and its parent's write permission are checked before anything is removed, so a refusal at that stage changes nothing and exits `2`. Each entry is checked again immediately before its own removal and confirmed gone afterwards; if it changed in between or the filesystem fails, the run stops with exit `2`, and entries removed before that point stay removed (the error lists them). A skills root linked to the checkout's own `skills/` is left in place. Skill names come from the running checkout, so a skill it no longer ships is not found and must be removed by hand: `unlink` a link it left (never delete through a skills root that is itself a link into a checkout), and back up, then delete, a copy it left. A `--mode copy` install whose shipped files changed, including files a newer version removed, no longer matches its source; refresh it with `bn skill install --mode copy --force`, which replaces the marked copy and discards its local edits. `--dest` limits either command to one destination.

`--mode copy` writes `.bn-copy-install.json` at each artifact's destination, with exactly `{"format":"bn-copy-install-v1","artifact":"<source directory name>"}`. This small ownership marker survives source updates. `--force` accepts a non-empty directory only when its marker is a regular, non-symlink file containing that identity; source-like names or matching bytes are not proof. It replaces the entire marked copy, **losing local edits and added files**, so back them up first. A pre-marker copy is refused without claiming it is unrelated: move that destination to a backup by hand, then re-run the same install command without `--force`. Do not add markers by hand to bypass ownership checks.

Copies are prepared with their marker **before** copied directory permissions are finalized, so a readable, read-only source directory is supported and its final mode is preserved. A failed marker write removes the prepared copy and leaves any previous destination in place. The marker is installation metadata, excluded from the engine-code fingerprint.

`--force` can also replace a destination link (without following it) or an empty directory, including an empty read-only directory. It refuses unproved ownership, files, directories it cannot list or empty, and unwritable parents. An unreadable file inside a marked copy does not prevent removal when its directory can be emptied. A skills root linked into an unmarked checkout is refused, preserving that checkout's edits.

If a refusal identifies the **skills root itself as a link**, do not move directories inside its target checkout. Run the printed `Recovery command` to unlink only that skills-root link and create a new directory at the same path, then re-run the same install command. The target checkout and its edits remain untouched. Ancestor links, such as a `~/.claude` link holding settings and other files, are never automatic recovery targets: leave them in place and choose a new `--dest` outside the linked tree or inspect the configuration manually. This is distinct from moving an ordinary, unlinked legacy-copy destination aside.

The per-destination `--force` verdict is a dry run of the forced install's own preflight, not a separate prediction. Normal skill-install output includes every destination even when all are current; JSON always carries the whole-run verdict (`force_plan` and `force_ready`), while text prints its `--force preflight:` line only for a run `--force` would change (a destination left not updated, or a forced rerun that would be refused), never after a clean install. Each plan row carries a normalized `destination_id` identifying the installation entry independently of its requested/display spelling. Text joins an installation row with a verdict only when both entry identity and advice agree; roots with different advice retain separate rows, even if they reach the same entry. An explicit `--dest` refusal also publishes the full plan, exits `2`, and writes no destination or `--out` artifact; its JSON carries `ok: false` and an `error`. With `BN_SPILL_TOKENS` enabled, a cache artifact may hold the full refusal/plan, but this install command's stdout envelope still carries `ok: false` and the error. That is an install-only refusal policy: ordinary artifact envelopes retain their file-write-success meaning, including mutation `--out` envelopes. Path-blocked rows have `state: "blocked"`. A successful install recomputes the verdict against the new on-disk state. A forced run lists **every** preflight refusal and changes no destination if any is refused. The dry run performs no writes; filesystem races or write-time errors can still fail a run after preflight and leave earlier destinations installed.

The installation entry is the requested name under its filesystem-resolved parent (`store/missing/..` is `store`; `store/link/..` is the parent of the link's target), and the state check, plan and `destination_id` all judge it. An unforced run that leaves destinations behind with a ready forced preflight prints the refused arguments plus `--force` as a `bn …` template (`force_args` in JSON), with the instruction to rerun with the same bn invocation you just used: the executable decides which checkout's skills are installed, and bn does not claim to know which one ran. A forced run does not restate its preflight. A refused `plugin install` whose forced preflight accepts the destination prints the same template (`bn plugin install … --force`); one `--force` would not fix prints none.

If the plugin code changes, reload Binary Ninja Python plugins or restart Binary Ninja.

## How It Works

- `bn` has two parts:
  - a normal Python CLI that you can run from your shell or agent tool harness
  - a Binary Ninja bridge that owns all Binary Ninja API access
- The bridge runs either as a GUI plugin or as a standalone headless process.
- The GUI plugin uses a single fixed bridge socket and registry file. Headless bridges each get their own socket and registry under `~/.cache/bn/instances/`, so you can run multiple in parallel.
- The CLI discovers a bridge, connects to it, and forwards commands. With multiple bridges open, pick one with `-i/--instance <id>` or pin it with `bn instance use` (single shell only — parallel agents must pass `-i` every time).
- In GUI mode, the bridge runs as a plugin and works with a personal license.
- In headless mode, the bridge runs standalone and requires the `binaryninja` Python package on `sys.path` (commercial headless license or the headless API).

## Quick Start (GUI)

Open a binary or `.bndb` in Binary Ninja, then run:

```bash
bn doctor
bn target list
bn refresh
bn function list
bn decompile sub_401000
```

## Quick Start (Headless)

Start a managed headless session and optionally preload binaries:

```bash
bn session start /path/to/binary.bndb
bn function list
bn session list
bn session stop <instance>
```

`bn session start` spawns a `bn-agent` process, registers it under `~/.cache/bn/instances/<id>.{json,sock}`, and associates the canonical project root in that private registry. No routing files are written to the checkout. Use `bn session list` to see what's running and `bn session stop <id>` to shut one down. You can also start a bridge directly with `python -m bn_agent_bridge /path/to/binary.bndb` if you want to manage the process yourself.

Without a running bridge, `bn target list` and other commands that need one return an error instead of starting an empty process. `bn load`, `bn project open`, `bn project init` and `bn py exec --no-target` can start a bridge when needed. `bn project load` requires an already open project.

`bn session start --detach` queues loads. `bn target list` shows pending jobs separately from open views (`pending_loads` alongside `items` in JSON). Use the printed `bn -i <id> session status <job> --wait` to wait for a job before selecting its target.

`bn instance gc` cleans up dead instances' leftover files. Use `-i <id>` to limit it to that headless instance. `BN_INSTANCE` and `bn instance use` also scope cleanup; without a selector it sweeps the whole instance cache.

You can run several sessions in parallel. When exactly one live session is associated with the current project, bare commands select it. With multiple sessions for one project, selection fails closed: pass **`-i/--instance <id>`** per call (prefer the short form) or pin one for a single shell with:

```bash
bn -i <id> decompile main          # explicit per call (required for parallel agents)
bn instance use <id>               # sticky pin — single shell only; not for multi-agent
bn instance clear
```

Spawn naming is separate from routing: `bn session start /path/to/bin --instance-id myid` names the new bridge; subsequent commands use `bn -i myid …` to talk to it.

Starts sharing a registry take turns spawning bridges. After two seconds in the queue, `bn` prints a notice on stderr. `BN_SPAWN_TIMEOUT` (default 60 seconds) gives `session start` and `session restart` that long to acquire the spawn lock and then that long again for startup and registration. A bridge started automatically during a request is still subject to the request's overall deadline.

With multiple bridges running, `bn load` requires explicit instance routing and lists the running IDs when it refuses. A sticky `bn instance use` pin does not choose where a load lands. Use `session start` to preload several paths into a new bridge.

The registry's `started_at` (shown by `session list` and `doctor`) is fixed for the bridge's lifetime; loads, closes and project-association updates do not reset it.

After an acknowledged headless shutdown, `session stop` and `session restart` allow up to 30 seconds for process teardown before considering escalation. Signals still require a verified pidfd; platforms without that primitive get a plain timeout, never a `/proc` or bare-PID fallback. If `session stop` cannot confirm teardown, it exits 1 and default text reports the timeout and warns that the bridge process may still be running, rather than claiming it stopped. The same warning appears when cleanup after an entirely failed `session start` cannot confirm teardown.

When a request times out, the error reports whether a cancel request was sent. Cancellation is cooperative: an operation can continue until it checks for cancellation. Once transmission has been attempted, even a timeout during `sendall` leaves delivery uncertain: the bridge may accept complete JSON at EOF without its final newline. The client attempts cancellation and retains the warning that the operation may keep running. Only a timeout before any transmission attempt says the request was not sent. A timeout does not establish that analysis is the cause.

`BN_CACHE_DIR` moves more than the database cache: the instance registry (`instances/`) and the sticky `instance use` / `target use` pins live under it too. A bridge started with it set is only visible to bn commands run with the same value, so set it on every command (in a harness where each shell call is fresh, export it per call or wrap `bn`). When an id is missing from the searched registry but registered under another root, the error names that root and the `export BN_CACHE_DIR=…` that reaches it. With exactly one bridge running and no `-i`, commands use it from any directory; `target list` / `target info` name the answering instance, and stderr notes when that bridge is not associated with the current project.

`bn load` and `bn close` are available for dynamic binary management (useful in headless, but also work with the GUI bridge). All commands work identically in GUI and headless mode.

If exactly one BinaryView is open, target-specific commands can omit `--target` entirely. If multiple targets are open, pass `--target <selector>` from `bn target list`, or pin one with `bn target use <selector>` (and `bn target clear` to undo).

`unsaved` tracks edits recorded by the bridge. `engine_modified` reports Binary Ninja's own modified flag; it can be true immediately after restoring a database, even when `unsaved` is false.

## Quick Load

`bn load --quick` (alias `--no-analysis`) and `bn session start --quick` skip Binary Ninja's full analysis pass (`update_analysis_and_wait`), so a binary is ready in ~1s instead of after the whole function set has been recovered. The trade-off is a **capability boundary**: a quick-loaded view has its container parsed but its code not yet analyzed, so some commands refuse outright and others return a partial result until you refresh.

Ready immediately after `--quick`:

- `bn sections`
- `bn imports`
- the symbol table
- `bn target list` / `bn target info` (the view is flagged `[not analyzed]`)

Need `bn refresh` first — these depend on the analysis pass:

- `bn strings` **errors** until you refresh — it refuses with "Strings are not available: this target was loaded with --quick (no analysis). Run bn refresh …" rather than return an empty list that looks like "this binary has no strings".
  While a `bn refresh` is already analysing that target, the refusal reports the elapsed time and, when available, BN's current `count` and `total`, then says to retry when it finishes rather than start another refresh. Those counters may reset or change during one analysis: they are not overall completion or a time-remaining estimate.
- `bn function list` / `bn function search` return a **partial** set — only entry-point and symbol functions exist before analysis; the count grows once the analysis pass recovers the rest.
- `bn xrefs`, `bn callsites` and `bn function info` refuse until you refresh.
- `bn decompile` / `bn il` / `bn disasm` can return partial results. Functions BN hasn't discovered yet aren't there to read.
- Every mutation **refuses** with `invalid_request` (exit 3) until you refresh: mutations reanalyze under the write lock.

Run `bn refresh` once to promote a quick view to full analysis:

```bash
bn load /path/to/firmware.bin --quick   # fast: container ready, code not analyzed yet
bn sections                             # works now
bn strings                              # errors: "Strings are not available … Run bn refresh"
bn refresh                              # runs update_analysis_and_wait()
bn strings                              # now returns the full string set
```

A second `bn refresh` on a current bridge refuses immediately while the first is running, with its age and available counters; it does not queue another full analysis behind the first. This includes bare `bn refresh` without `-t` when the selected bridge advertises `capabilities.refresh_target_gate: true` in its registry: target resolution happens inside the reserved write gate, not through a preliminary target-list request that could block behind another writer. A bare first refresh still requires exactly one open target and refuses a broken empty ambient target default. For older bridges without that capability, the CLI retains its target-list preflight: multiple open targets are refused before refresh, and a sole target is pinned by its stable `target_id` on the same selected bridge. That legacy preflight can wait behind an exclusive writer; update the GUI bridge to get prompt bare duplicate refusal. The current bridge's duplicate refusal also applies across different targets and a GUI bridge restart, since the writer gate is shared. If the first refresh is still waiting for the write gate or resolving its target, the refusal says it is pending rather than analysing.

`bn decompile <fn> --force-analysis` only overrides a function that Binary Ninja **skipped** (for example, because of its size). It is not a substitute for `bn refresh`. If the function wasn't skipped, `warning[force_not_applied]` explains why no reanalysis ran.

Loading a `.bndb` ignores `--quick`: a database already carries its saved analysis, so the flag is a no-op there. That includes an adjacent `<binary>.bndb`, which `bn load <binary>` prefers (pass `--no-bndb` for the raw bytes). A database `bn save` wrote to the cache (`<cache>/bndb/`, used when the binary's own directory is read-only) is different: the cache is shared by every bn instance using the same `BN_CACHE_DIR` (by default, every one on the machine). Each save records its writer beside the entry (`<entry>.writer.json`: the instance and its project roots), and a plain load restores the entry only for that instance or a caller in one of those projects; `--quick` never restores it. Otherwise the raw bytes load and the note names the skipped entry, its writer and the `bn -i <id> load <entry>` that restores it. On a read-only mount, a target that did not load an existing cache entry (`--quick`, `--no-bndb`, another project's entry) cannot `bn save` over it: the save is refused and points at `bn save <path>`.

Loading an adjacent `<binary>.bndb` reports inherited comments, function documentation and analyst symbols when any of those counts is nonzero; a restored cache entry always reports them, zeros included.

`bn target info` shows current counts. `user-symbols` counts symbols Binary Ninja marks non-automatic. `placeholders` includes generated names, debug names and aliases of automatic symbols. `analyst-symbols` is the remainder, not proof of authorship. On a fresh raw load these names come from Binary Ninja or the binary, not prior edits.

For databases, `bn target info` shows up to eight inherited entries per category (20 in JSON). `possibly inherited` means only current samples were available. Comment and function documentation samples show the first 160 characters; longer entries end in `…` in text and carry `comment_truncated: true` in JSON.

For ELF views, load and `bn target info` warn when the file's machine and the selected architecture are a known mismatch (`arch_mismatch` in target info JSON). Check the architecture before trusting code analysis, even with `analysis_state: full`. `elf_load_notes` also flags relocation data in unusual layouts, such as an executable or shared object without `PT_DYNAMIC`. Pointer slots may still be zero or hold link-time values. These checks do not verify which relocations Binary Ninja applied; no warning is not proof of a correct load.

### Detecting a quick view programmatically

`bn target list` / `bn target info --format json` carry an `analysis_state` field (and the matching `analyzed` boolean), so automation can branch on it instead of inferring the state from a `strings` error or a short function list:

```json
{
  "target_id": "firmware.bin@0",
  "selector": "firmware.bin",
  "basename": "firmware.bin",
  "analyzed": false,
  "analysis_state": "quick"
}
```

`analysis_state` is `"quick"` before analysis and `"full"` after `bn refresh`. A consumer that sees `"quick"` should `bn refresh` before relying on `strings` or the full function set.

## Target Selection

Use `bn target list` to see available targets:

```bash
bn target list
```

Targets can be selected with:

- the `selector` field from `bn target list`
- the full `target_id`
- the BinaryView basename
- the full filename
- `active` when you explicitly want the GUI-selected target

`view_id` is process-local metadata, **not a selector**. A restart or a new
session with the same instance name can reuse the number for another file.
Run `bn target list` again after restarting. Bare positive decimal numbers
like `2` are refused even for a file named `2`; use its listed selector
(for example `samples/2`) or full `target_id`. Replace an old numeric pin
with `bn target use <selector>` or remove it with `bn target clear`.

In normal use, prefer the `selector` field. For a single open database, this is usually just the `.bndb` basename:

```bash
bn decompile update_player_movement_flags --target SnailMail_unwrapped.exe.bndb
```

Omitting `--target` only works when exactly one target is open. If multiple targets are open, the CLI rejects the command instead of silently falling back to `active`.

For top-level refusals, `close` and `target close`, and batched decompile
**text** errors, target rows are complete, shell-safe commands retaining the
invoked command's operands and options. Paste the whole command; trailing
metadata is a shell comment. A selector containing terminal control characters
is replaced in the listing command by its exact `target_id`.

**Remaining limitation (split into a follow-up):** fan-out per-instance errors
and structured JSON/ndjson batch error messages still carry raw `-t` fragment
rows, as on base. They are **not runnable commands**; do not paste them as such.
Their filename metadata is now shell-quoted by the shared row renderer, but
this does not reconstruct those deferred error paths into commands.

The bridge prefers a raw view over its `.bndb`-stripped database alias only
when this bridge recorded their save pairing and the database still has the
recorded file identity and verified-source status permits pairing. Replacing
the database invalidates that pairing; an ambiguity refusal explains the
observed file-identity change rather than assuming the database's contents.
An unrelated raw view opened with `load --no-bndb` has no such recorded save
pairing. If no filename or path suffix uniquely identifies it, the load note
explains why its selector is the full `target_id`; target rows expose the same
explanation as `selector_reason`.

Pairing uses filesystem identity (device, inode, size and modification time),
not a database-content comparison. A same-size in-place overwrite that preserves
that identity can leave the pairing intact; do not treat pairing as proof of
unchanged database contents.

Close requests that pin a listed `target_id` require a bridge supporting
`pinned_target`. Older bridges silently ignore that flag and therefore do not
provide its identity-only protection against a view being replaced between
listing and closing. Restart or update the bridge before relying on pinned
close behavior. Current bridges reject a pinned `active` selector even when
only one target is open.

Restart/export hints are offered only after checking the registry's live
socket peer identity and receiving a bridge response. Process command-line
spelling alone is not evidence that the registered socket belongs to that
bridge; unverifiable endpoints receive no export hint. If a registry probe
times out or finds a stopped bridge, the instance may be busy or stopped:
wait and retry (or resume an intentionally stopped bridge) rather than starting
a duplicate. Neither outcome establishes that the instance is absent.
Complete-command reconstruction is limited to the top-level, close/target-close
and batched-decompile text paths described above.
### Projects (.bnpr)

Binary Ninja projects (`.bnpr`) let several agents share and analyze the same project's databases. Each agent routes through a single bridge instance that owns the project (opened with `bn project open`). Inside the project, select files to load with `bn project load <selector>`, view with `bn project files`, and manage with the project command group below. After loading a file, use `bn save` to create its first database; subsequent saves snapshot it. Export with `bn project export` or import new files with `bn project import`. Two bridges must never open the same `.bndb`; your Binary Ninja build/license must support native project APIs.

After opting in with `bn skill install projects`, agents use the `bn-projects` skill to automatically create or open a project when entering a supported firmware root filesystem. `bn project init` chooses the preferred `<parent>/<root-name>.bnpr`, using a root-hash project under the cache projects directory if the parent is unwritable, and syncs libraries found in startup `LD_LIBRARY_PATH` assignments, `ld.so.conf`, default Linux directories, or Android library directories; it does not import executables. Binary-only `RPATH`/`RUNPATH` directories are not inventoried—linking uses them only to rank matches in the existing inventory. Explicitly import the program before loading it. Linux and Android lookup support is best-effort, not full dynamic-loader emulation. Use `bn project libs` to inspect or sync libraries, and `bn project link --preview` to inspect a link plan before applying it; inspect persisted assignments with `bn project link -t <selector> --preview --format json` and its `locations[]`, not `bn imports`. Ordinary installed skills do not enable this automation.

```bash
bn project init [ROOT] [--name N] [--no-libs] [--dry-run] [--instance-id ID]
bn project import /path/to/rootfs/usr/bin/app --folder usr/bin
bn project load usr/bin/app
bn project libs [--sync] [--root R] [--dry-run]
bn project link [-t T] [--preview] [--relink]
```


## Output Behavior

Every command supports:

- `--format json`
- `--format text`
- `--format ndjson`
- `--out <path>`

Reads default to `text`. Mutations such as `symbol rename` print a compact text status by default; use `--format json --summary` for a structured status or `--format json` for the full result.
Add `--format json` when you need stable fields for automation or piping into structured tooling.

`bn capabilities --format json` lists each command's `default_format` and `output` controls: `formats`, `out`, `estimate_output`, `paged` (both `--limit` and `--offset`), and `slice_flags` such as `--lines`. These describe the command, not every combination of flags. For example, `strings --count` returns a single answer and refuses paging, while `disasm --count N` selects a window.

Where supported, `--estimate-output` runs the read and reports its size instead of printing or saving the result. It cannot be combined with `--out`. The estimate includes a `rerun` hint when applicable; counts and aggregate summaries need no smaller page.

Examples:

```bash
bn function list --format ndjson
bn function list --min-address 0x401000 --max-address 0x40ffff
bn function search --regex 'attach|detach'
bn decompile sample_track_floor_height_at_position --out /tmp/floor.json
```

`--out` creates missing parent directories and prints a compact envelope in the selected format. A `.json` or `.ndjson` path selects that format unless you specify `--format`. The envelope gives the path, size, token estimate, hash, summary, and known target and instance. `written: true` and the historical `ok: true` confirm delivery. **Check `result_ok` and the exit code** for the operation's outcome. For example, an unsuccessful auto-link (exit 3) or an unmeasured mutation (exit 4) gives `result_ok: false` even if the file was written successfully. If writing the file fails after a mutation, `bn` exits 2 and reports the mutation status on stderr and in the machine error's `observed` object. Check whether the change committed before retrying.

If `project load` finishes but `--out` fails, the same exit-2 error identifies the loaded or already-open target and reports the auto-link outcome. The target stays open even if linking failed. Check it before retrying.

`bn read ADDR LEN --encoding bytes` streams binary data without a trailing newline. A configured spill limit also applies here: above it, stdout gets an envelope pointing to a private `.bin` file. Use `--out FILE` to always write raw bytes to that file. With `--encoding bytes`, `--format json` and `--format ndjson` format the `--out` or `--estimate-output` envelope only; use `--encoding hex` for inline structured output.

A relative `--out` path is resolved against the cwd of the shell that invoked `bn`, never against the long-lived bridge process's cwd, and the envelope's `artifact_path` is always absolute so it stays usable from any directory. Absolute paths are passed through untouched — including process-local destinations like `--out /dev/stdout` or `--out /proc/self/fd/<n>`, which are always written by the `bn` process itself.

Example text artifact envelope:

```text
ok: true
written: true
spilled: false
path: /tmp/floor.txt
format: text
bytes: 1234
tokens: 412
tokenizer: estimate
sha256: deadbeef...
summary: kind=string chars=1233
```

`bn function list` and `bn function search` return the full matching set for the selected target or address range, and by default that full set goes to stdout — `bn` writes nothing to disk unless you ask it to. Spilling is opt-in: set `BN_SPILL_TOKENS=<positive N>` to divert any result over N estimated tokens to an artifact, in which case stdout carries the compact envelope above (with `spilled: true`) and stderr a short warning naming the path. Any other value — unset, empty, `0`, negative, non-numeric — means no spill, so a typo cannot silently re-arm disk output; `--out <path>` writes the body wherever you name regardless. With spilling off, a payload over 10 000 estimated tokens still draws one stderr `note:` naming that command's own slicing flag (`--limit`/`--offset` for lists, `--lines` for `decompile`/`il`/`disasm`), because what truncates a long payload then is the consuming agent's harness rather than `bn`.

The note is skipped when stdout is redirected to a regular file (`> out.json`) or `/dev/null`: nothing there lands in an agent's context. A pipe keeps it, because an agent harness captures stdout through a pipe too and `bn` cannot tell that pipe from `| jq`.

## Function References

`bn function info` reports `code_ref_count` and `data_ref_count` separately, replacing the code-only `xref_count`. These are the same site counts as `bn xrefs` without `--fn-pointer-scan`. When an export has a unique local definition, both commands include code references through its same-name PLT stubs and list the contributing stub addresses in `stub_callers_via`. `bn proto get` includes direct calls to those stubs in its first-argument observations; call arity notes use the local definition's prototype.

In position-independent code, a constructor may load a vtable through the global offset table (GOT) and then add an offset. If `bn xrefs` finds no code references to the vtable's address point, check the vtable symbol's base for a GOT slot, then run `bn xrefs <slot-address>` to find code that reads the slot.

## Extraction Commands

In JSON, `function list`, `function search`, `function info` and `proto get` distinguish `size` (summed basic-block bytes; check `size_known`) from `address_span` (`{start, end}` in hex, end exclusive, or `null` without readable blocks). The span includes gaps and can start before the entry point. `--min-size` and `--sort size` use byte count, not span.

`function info` and `proto get` report one `type_source` for the prototype and return type: `user` means Binary Ninja's user-type flag is set (including some debug imports), `auto` can include inference or library types. This does not identify the author. `return_type_confidence` is Binary Ninja's 0–255 value; `prototype_confidence` is the lowest available confidence across the function type, return type, parameter list and calling convention. Unknown values are `null`; even 255 does not prove a signature is correct.

When `disasm` or `decompile` clears a Thumb pointer tag, `thumb_tag_normalized` records `{from, to}` in hex. Function reads measure `resolved_from.offset` from the function entry to the normalized address. For `disasm --linear`, normalization precedes any `--snap-to-instruction` adjustment (`snapped_from`).

Common read-only commands:

```bash
bn target list
bn target info

bn function list
bn function list --min-address 0x401000 --max-address 0x40ffff
bn function search attachment
bn function search --regex 'attach|detach|follow'
bn function info end_track_attachment_follow_state
bn callsites crt_rand --within bonus_pick_random_type
bn callsites crt_rand --within-file /tmp/rng-functions.txt --format ndjson
bn proto get end_track_attachment_follow_state
bn local list end_track_attachment_follow_state
bn refresh

bn decompile end_track_attachment_follow_state
bn il end_track_attachment_follow_state
bn disasm end_track_attachment_follow_state
bn xrefs end_track_attachment_follow_state
bn xrefs field TrackRowCell.tile_type
bn comment get --address 0x401000

bn types --query Player
bn types show Player
bn struct show Player
bn types declare --file /path/to/win32_min.h --preview
bn strings --query follow
bn imports
```

`bn decompile --addresses` shows Binary Ninja's address for each statement. Several calls can be folded into one statement; use `bn disasm` for exact instruction addresses. In `bn function structured-il --format json`, `operands_summary` contains display strings, including `name#version` for SSA variables and bracketed lists for call arguments.

`bn disasm <fn> [<fn> ...]` lists functions on one target in input order, including duplicates. For both single and batch reads, a name or entry address shows the whole function. An interior address starts the listing at the instruction containing that address.

With 2–8 identifiers, the 200-line cap applies to each listing from its starting instruction, not to the size of the containing function. A missing function or a listing over the cap produces an error for that entry, not a truncated listing. The command keeps successful results and exits 2. A target error fails the whole request.

Use a single identifier for `--linear`, `--mode`, `--snap-to-instruction`, `--count`, `--limit` or `--lines`. For a long function, try `bn disasm <fn> --lines 1:200` or `bn disasm <address> --count 20`. More than eight identifiers or a batch with any of these options is rejected before dispatch.

`bn proto get` shows object-parameter and first-argument notes in text when Binary Ninja's demangler describes a leading object. JSON retains the caller observations even without that evidence.

`bn function search` stays case-insensitive substring matching by default. Add `--regex` when you need regular expressions. `bn function list` and `bn function search` both accept `--min-address` and `--max-address` to filter by function start address.

`bn callsites` reports the native `call_addr` and, for ordinary calls, the post-call `caller_static = call_addr + instruction_length`. A tail jump (`call_kind: tailcall`) creates no return site, so `caller_static` is `null`. Use `--compact` for one text line per site: `caller_static | containing function @ address | HLIL statement`. A tail call shows its jump address beside `null`. JSON and NDJSON retain full detail.

Scope the search with `--within <function>` or `--within-file <path>`; the file format is one function identifier per non-empty line, with `#` comments ignored. If code references a function without calling it directly, use `bn xrefs <function>` to inspect those references.

Each callsite row also includes:

- `call_index`: zero-based ordinal for matching callsites in the containing function, ordered by `call_addr`
- `within_query`: the scope token from `--within` or `--within-file`, as given; with no `--within`, the containing function's raw (mangled for C++) name, unique across overloads so it can be passed back as `--within`. Text prints it only when `--within`/`--within-file` was given
- `hlil_statement`: the smallest recoverable HLIL expression or statement containing the call, or `null` when Binary Ninja only exposes a coarse enclosing region
- `pre_branch_condition`: the nearest enclosing pre-call HLIL condition when it can be recovered confidently, otherwise `null`

`hlil_statement` is intentionally local-or-null. If the best available HLIL mapping expands to a broad whole-function or multi-statement blob, `bn callsites` suppresses it instead of returning noisy context.

When one data definition and one non-callable import slot share a raw symbol name, `bn read`, `bn data vars` and data-symbol `bn xrefs` prefer the definition and report the slot address (`import_address`). Pass that address to inspect the slot instead. For `bn data retype`, choose an address explicitly when the name is ambiguous.

## Project Commands

Manage and load files from Binary Ninja projects:

```bash
bn project open /path/to/project.bnpr
bn project attach /path/to/project.bnpr   # from another checkout: pin to the bridge that already owns it
bn project info
bn project files
bn project load app.bndb
bn project import /path/to/binary [--folder fw] [--name app]
bn project export app.bndb /tmp/app.bndb
bn project delete app.bndb
bn project close
```

`bn project open` pins this checkout (the pin is per git root, like `bn instance use`) to the bridge instance that owns the project, attaching to an existing owner when one is running; another checkout joins with `bn project attach`. Inside a project, select a file with `bn project load <selector>`, which accepts the file's path-in-project, id (or an 8+ character id prefix), or unique name; once loaded it is an ordinary target, selected with `-t <path-in-project>` (leading `/` optional), its id, or its file name. `bn save -t <selector>` writes the first database as `<name>.bndb` beside the raw file inside the project; later saves snapshot it; `bn save` takes no output path for a project target. Use `bn project export` to copy files out, `bn project import` to add new files, and `bn project delete` to remove them. `bn project close` closes the project's targets and the project when none has unsaved changes (`--force` discards them).

### Shared project findings

`bn project finding` keeps typed, evidence-backed claims and their review history inside the project. Install the optional guidance with `bn skill install projects`; the [project skill](skills/bn-projects/SKILL.md#shared-findings-retrieve-record-independently-review) documents the JSON schemas and agent workflow.

```bash
bn project finding types
bn project finding context --file usr/bin/app
bn project finding list --type vulnerability --type dataflow
bn project finding add claim.json --author analyst-a
bn project finding show <finding-id>
bn project finding check <finding-id>
bn project finding review <finding-id> review.json --expected-revision 1 --reviewer reviewer-b
bn project finding update <finding-id> corrected.json --expected-revision 2 --author analyst-a
bn project finding history <finding-id>
```

Use the owning bridge's explicit `-i` when working concurrently. Claim documents require `type`, `kind`, `claim`, `scope`, and `evidence`; `type` identifies the domain/action, while `kind` distinguishes observations, hypotheses, and conclusions. Standard types and recorded `custom:<slug>` types are discoverable; repeated `--type` filters select any listed type. Documents may come from stdin with `-`.

Updates and reviews require the exact latest revision and append immutable snapshots rather than overwrite another agent's work. Independent acceptance requires current machine-checkable evidence; rejection/dispute records counterevidence, and conflicting reviews remain disputed. An update resets acceptance. Review states and freshness are separate: an accepted finding can become stale when scoped file content, semantic evidence, or an exact dependency revision changes. A missing/dirty analysis view is unknown, never silently current. `check` reports evidence currency, not claim truth; its successful exit does not accept the finding.

Declarative checks cover persisted file hashes/ranges, saved loaded function analysis, and project-library bindings. Large traces/logs can be imported as project-file attachments. Scope files are automatically fingerprinted; semantic checks additionally bind database/tool versions and require a loaded clean database. Findings and attachments never execute code. Discovery separates current accepted knowledge from proposals, disputed/rejected/superseded claims, and material needing review. Records survive project close/reopen under the reserved `/.bn-findings/` namespace, with integrity checks and no separately authoritative index. Agent identities are declared, not authenticated.

## Python

Start with native commands for common reads. For example, `bn decompile` shows how a function uses a value; `bn struct show` shows the declared layout. When the answer needs repeated reads or a calculation across objects, use `bn py exec` to compute it inside the live Binary Ninja process and return just the result.

Use `--code` for a one-liner, or `--stdin` with a quoted heredoc (or `--script`) for multiline Python:

```bash
bn py exec --code "print(hex(bv.entry_point))"

bn py exec --stdin <<'PY'
# Count functions by number of basic blocks without transferring each function.
from collections import Counter
result = dict(Counter(len(f.basic_blocks) for f in bv.functions))
PY
```

For iterators such as `f.hlil.instructions`, count with `sum(1 for _ in ...)` rather than assuming sequence semantics. Use native commands to check the facts behind a result, apply verified edits and save the database.

The `py exec` environment includes:

- `bn`
- `binaryninja`
- `bv`
- `result`

Stdout and `result` are both returned. If `result` is not JSON-serializable, `bn` returns `repr(result)` and includes a warning instead of silently stringifying the whole response.

## Verify a type layout

`bn struct verify NAME` checks the live layout without saving or reanalyzing. Use the exact registered name, including case and namespace (for example, `game::Player`). `Player` won't match `PLAYER`. A registered typedef is followed to its underlying aggregate. Supply exactly one of `--expect` (inline JSON) or `--file` (a path to the same JSON object):

```bash
bn struct verify Player --expect '{"members":{"hp":{"offset":0,"width":4,"signed":true}}}'
bn struct verify Player --file player.json --format json
```

For example, `player.json` could check both an integer and an embedded type:

```json
{
  "kind": "struct",
  "alignment": 4,
  "members": {
    "hp": {"offset": 0, "width": 4, "signed": true},
    "position": {"offset": 4, "embedded": "Point"}
  }
}
```

Only requested facts are checked. Extra members are fine. Use a nonempty subset of these fields; omit facts you don't need rather than supplying `null`. Unknown or duplicate keys are rejected.

- `size` and `alignment` are integer byte counts (`size` ≥ 0, `alignment` ≥ 1). `kind` is `struct`, `union` or `class`.
- `members` maps one or more member names to nonempty objects. Each can specify `offset` and `width` (nonnegative integer byte counts), `signed` (boolean, integers only) and `kind` (`integer`, `struct`, `union`, `class`, `pointer`, `array` or `other`). Bitfield width is unknown.
- For an aggregate member, `anonymous` (boolean) describes the type, not the field name. Use `embedded` (registered name) or `type_id` (registration ID) to check the member's own by-value reference. Both are nonempty strings and require a matching live registration. A matching display name, pointer or inline lookalike isn't enough.
- `embedded: "game::Point"` means `Point` in namespace `game`, not a single name containing a literal `::`. If the spelling is ambiguous or the registration uses a literal `::`, check `type_id` instead of `embedded`.

Missing or ambiguous members and unknown (`null`) observations never satisfy a check. Text is the default. `--format json` returns `kind: "struct_verification"`, `name`, `ok`, a `checks` count and `mismatches` with `field`, `expected`, `observed` and `reason`. Exit `0` means a match; `2` means a mismatch, invalid input or a read failure, including a bridge without layout verification support.

A live match doesn't prove persistence. In a headless session named `work` with one target, check before saving, then reopen the database and repeat the same check. Use the path reported by `save` (here `./prog.bndb`):

```bash
bn -i work struct verify Player --file player.json &&
bn -i work save &&
bn session stop work &&
bn session start ./prog.bndb --instance-id work &&
bn -i work struct verify Player --file player.json
```

## Mutation Commands

Mutations follow the same target-selection rules as other target-specific commands.

Examples:

```bash
bn symbol rename sub_401000 player_update --preview
bn comment set --address 0x401000 "interesting branch" --preview
bn comment get --address 0x401000
bn proto get sub_401000
bn proto set sub_401000 "int __cdecl player_update(Player* self)" --preview
bn local list sub_401000
bn local rename sub_401000 0x401000:local:StackVariableSourceType:-20:2:12345 speed --preview
bn local retype sub_401000 0x401000:local:StackVariableSourceType:-20:2:12345 float --preview
bn types declare "typedef struct Player { int hp; } Player;" --preview
bn struct field set Player 0x308 movement_flag_selector uint32_t --preview
```

Supported preview mode applies the change, refreshes analysis, captures affected decompile diffs, and then reverts the mutation. `function delete` is deliberately not previewable: `--preview` refuses before writes, without changes.

Non-preview writes only report success after reading the live BN session back and verifying that the requested post-state actually landed. If verification fails, the CLI returns a nonzero exit code and attempts to revert reversible mutations. Function deletion has no clean undo and cannot promise restoration.

After any live type or prototype mutation, do an explicit readback:

```bash
bn proto get sub_401000
bn struct show Player
bn types show Player
bn decompile sub_401000
```

For declaration and struct mutations, preview results also include `affected_types` with before/after layouts and a unified diff. If a field edit is already identical, the result is marked with `changed: false` and a `No effective change detected` message.

For the first few changed functions, `affected_functions` also includes short `before_excerpt` and `after_excerpt` snippets around the first changed HLIL lines.

Mutation results now distinguish:

- `verified`
- `noop`
- `unsupported`
- `verification_failed`
- `invalid_request`
- `rollback_failed`
- `internal_error`

When verification fails, JSON output also includes `requested` and `observed` state for the failed op.

For a failed reversible edit, `--verbose` distinguishes an apply failure from a verification failure and warns if the rollback itself failed. When the bridge identifies the failed phase, detailed JSON reports `failure_phase` (`apply` or `verification`).

Any status above other than `verified`/`noop` puts a mutation at exit code `3`. Exit `4` is the separate "unverifiable" case: the call did not fail, but its compact summary reports `measured: false` because the counts could not be derived — the result carried no `results[]` rows to derive them from *and* the command registered no summary of its own to count with, or a field they are derived from arrived in a shape no value reads out of and was refused, and disclosed by name, rather than read as a zero. The summary then also sets a fail-safe `dirty_after: true` and a `first_error` explaining that the counts are unknown. `4` is distinct from `3` (a failure, which still wins when both apply) and from `0`, so a script that only checks `$?` cannot read an unconfirmed write as a clean success. The rule is keyed on `measured: false` rather than on the kind of call, so a `--preview` that comes back unmeasured is `4` as well — nothing was applied there, and what could not be confirmed is what *would* have landed. A command that reports through its own counters instead of `results[]` — `bn project link`, for example — registers a compact summary that counts them and is measured exactly when they read, so it exits `0` on success like any other. One whose counter arrives in a shape no count reads out of is refused and disclosed by name rather than read as a zero, which leaves that run `measured: false` and exit `4` like any other unmeasured one: counting from its own source is a different measurement source, not a guarantee of measurement. A measured all-`noop` is `0` too.

`bn types declare` now uses Binary Ninja's source parser when available. When you pass `--file`, the CLI also forwards the source path so relative includes resolve the same way they would during header import in the GUI.

If a declaration parses no named types to persist (including function/extern-variable-only source), `types declare` refuses it as `invalid_request` with exit `3`; the parser-outcome reason appears in `first_error` and the default status output. A genuine idempotent named declaration remains `noop` only when its named types resolve in the live database.

Name each data member: `struct Card { int; };` is refused rather than replacing `Card` with an empty type. An intentional `struct Card {};` remains valid.

For namespaced C++ types, quote the qualified name inside the declaration: ``bn types declare 'struct `ns::Widget` { int value; };'``. This binds the layout to the demangled name. When the view and a type library share a qualified name, define any missing dependencies first: bn avoids importing a second copy to parse a prototype or declaration. `--verbose` reports library imports, including any retained after rollback.

`bn local list` and `bn function info` return stable `local_id` values for parameters and locals. Prefer those IDs for `bn local rename` and `bn local retype`; legacy name-based targeting still works for compatibility.
`bn local list` pages variables, or distinct stack slots with `--frame`. Use `--limit` and `--offset` to page beyond the first 100 rows, or `--out locals.json` for all rows. Slot distances and frame totals always describe the full frame.

### Function-entry repair (Refs #966)

Use `bn function delete <address>` to remove an erroneous function entry, for example `bn function delete 0x402000` for a shared-tail entry at `0x402000` named by a split-body warning. Inspect the head and tail disassembly first. The command uses `remove_user_function`, journals the mutation, and waits for reanalysis, but has **no clean undo**; recreating the entry cannot restore all prior analysis or annotations. `--preview` refuses without changes. Save a durable baseline before applying if recovery is needed.

The mutation result's `observed` fields are `function_removed`, `function_at_entry`, `bodies_containing_deleted_entry` (rows of `{address, name}`), `reanalysis_completed`, and `clean_undo_available: false`. Verification requires the entry to be absent and reanalysis complete. A containing body is only an observed containment outcome, not proof that deletion merged the entire tail. Decompile and inspect the reported bodies afterward. A `can_return` mutation API is deferred because its user-override, preview, and rollback contract remains unsettled; effective-value readback alone cannot restore prior override provenance.

## Security / Trust Boundary

`bn` is built for a **same-user, single-host** trust model: the local agent running as your uid is trusted, and the bridge is **not** a multi-tenant API. Defense in depth is enforced so that boundary is defended, not just assumed:

- **Peer-credential enforcement (Linux).** Every connection to the bridge socket is authenticated with `SO_PEERCRED` before any operation is dispatched; a peer whose uid does not match the bridge's own uid is rejected with an `ok: false` error and never reaches an op. The check is Linux-only (documented platform guarantee), fails closed if peer credentials can't be read, and is on by default. The single documented opt-out is `BN_SOCKET_ALLOW_ANY_UID=1` — set it only when you deliberately accept connections from other uids.
- **Directory and socket mode enforcement.** The cache tree (`instances/`, `sessions/`, `spills/` under `BN_CACHE_DIR` / `~/.cache/bn`) is created `0o700`, and an already-existing directory is tightened to `0o700`. The bound Unix socket is `chmod`'d to `0o600`, and registry / session-pin / spill artifact files are written `0o600` regardless of your umask, so decompiled output and bridge metadata are never born group/world-readable. Directory- and socket-mode tightening is enforced-with-warning: on a filesystem or ACL that permits creation but rejects a mode change, the process keeps running but logs a warning naming the path rather than silently leaving it group/world-accessible. **`BN_CACHE_DIR` must point at a private, non-shared directory** — do not place it on a multi-user or networked filesystem.
- **`py_exec`.** `bn py exec` runs arbitrary Python inside the Binary Ninja process with a live `bv` — that is full compromise of the bridge user. It runs **unconditionally**: whoever can reach the owner-only socket (peercred + `0o600` socket / `0o700` dir) is trusted to run arbitrary code as your uid, so the socket trust boundary above is the only gate. Do not expose the bridge socket beyond that boundary, and do not attempt to sandbox `py_exec` as a substitute (the BN API surface makes in-process sandboxing a false guarantee).

## Troubleshooting

Check bridge state:

```bash
bn doctor
```

`doctor` prints the running CLI's package path and build ID. If you're in a
different bn checkout, use `uv run bn doctor` to run that checkout's CLI.
If the project's pinned instance is missing or unreachable, `doctor` reports
it without hiding other bridges.
Use `bn session list` and pass `-i <instance>` to select one without changing
shared pins. `bn -i <instance> doctor` or `BN_INSTANCE` scopes the report.

`doctor` compares GUI bridge code with the plugin source that the bridge reports,
including private `BN_USER_DIRECTORY` installs, rather than assuming the default
plugin directory. Reload Binary Ninja plugins or restart Binary Ninja to update
a stale GUI bridge; `bn session restart` is for headless sessions. For older
headless bridges that do not report their source, doctor discloses that restarting
from this CLI moves the session onto this CLI's checkout.


If `bn target list` is empty:

- make sure Binary Ninja is open
- make sure a binary or `.bndb` is open
- make sure the plugin is installed with `bn plugin install`
- reload Binary Ninja plugins or restart Binary Ninja after plugin changes

If multiple targets are open, omitted `--target` is rejected. Pass `--target <selector>` from `bn target list`, or use `--target active` only when you intentionally want the GUI-selected target.

If decompile text still looks stale after a type change, run:

```bash
bn refresh
```

That forces an analysis refresh, but it still may not fully eliminate Binary Ninja's stale `__offset(...)` presentation in every case.

## Development

Run tests with:

```bash
uv run pytest
```

Run the CLI from the repo without installing it globally:

```bash
uv run bn --help
```

## License

`bn` is released under the [MIT License](LICENSE).

It is a fork of [`banteg/bn`](https://github.com/banteg/bn); the original
copyright and permission notice are retained in `LICENSE` alongside this
fork's, as required by the MIT terms.
