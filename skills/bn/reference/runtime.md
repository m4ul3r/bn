# bn reference — runtime

Use this reference for target routing, headless sessions, databases, quick loads, output, and the Python escape hatch.

**Contents:** Commands · Target and instance selection · Sessions (unsaved work, restart settings, GUI bridges, shutdown) · Databases, saves and provenance (which file a load opens, the shared cache, saving, inherited annotations) · Quick loads and waiting · Output and artifacts · Discovery and troubleshooting · Python escape hatch

## Commands

<!-- synopsis:begin -->
```bash
# Every command also takes -i/--instance ID, --format {text,json,ndjson} and --out FILE; a command that reads a target takes -t/--target SELECTOR.
bn capabilities  # Index of every command, what it's for, and when to pick it over a neighbor (JSON for agents; no target needed)
bn load [--instance-id INSTANCE] [--no-bndb] [--quick] path  # Load a binary into headless bridge
bn save [--path PATH_FLAG] [path]  # Save the current analysis database (.bndb)
bn close [--all] [path]  # Close an open target (bn-loaded or a GUI tab)
bn refresh  # Run full analysis on the selected target (e.g. after a --quick load). On a large target this can take minutes; reads stay responsive meanwhile, so poll `bn target info` on another connection to watch analysis_progress. Writes wait for it: py exec, mutations, save, close and decompile --force-analysis queue until the refresh finishes (a notice on stderr says so); set BN_NO_WAIT=1 to make them fail fast with `busy:` instead.
bn session start [--instance-id INSTANCE_ID] [--no-bndb] [--quick] [--detach] [binaries ...]  # Start a new headless bridge session. BN_CACHE_DIR also scopes the instance registry and sticky session: a bridge started with it set is only visible to bn commands run with the same value
bn session list  # List running bridge sessions (from $BN_CACHE_DIR/instances when BN_CACHE_DIR is set: BN_CACHE_DIR also scopes the instance registry and sticky session)
bn session stop [--instance-id INSTANCE_ID_FLAG] [--discard-unsaved] [instance]  # Stop a running bridge session
bn session restart [--instance-id INSTANCE_ID_FLAG] [--discard-unsaved] [instance]  # Stop a bridge session and respawn it (same id), reloading its targets
bn session status [--wait] [--timeout WAIT_TIMEOUT] [job_id]  # Poll detached binary load jobs
bn instance list [--mine]  # List running bridge instances (alias for `session list`)
bn instance find query  # Find which running instance has a binary open (by path or name)
bn instance gc  # Reap dead instances' leftover logs/sockets from ~/.cache/bn
bn target close selector  # Close one open target by selector
bn doctor  # Validate bridge discovery and installation
bn help [family]  # Show command families or one family's commands
bn plugin install [--dest DEST] [--mode {symlink,copy}] [--force]  # Install the GUI plugin
bn plugin uninstall [--dest DEST]  # Remove the installed GUI plugin
bn skill install [--dest DEST] [--mode {symlink,copy}] [--force] [{projects}]  # Install the bundled agent skills
bn skill uninstall [--dest DEST] [{projects}]  # Remove installed bn agent skills
bn spill gc [--dry-run] [--older-than DAYS] [--max-bytes N]  # Reclaim spill-cache day directories (inspect with --dry-run; bound by age and/or size)
bn py exec [--no-target] [--script SCRIPT | --code CODE | --stdin] [CODE]  # Execute a Python snippet
```
<!-- synopsis:end -->

## Target and instance selection

How a command finds its bridge and its target, first match wins:

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Instance | `-i <id>` | `BN_INSTANCE` | project sticky pin | the sole live instance, or the one associated with this project; several with no unique match are refused (pass `-i`); none auto-spawns where the command allows it |
| Target | `-t <selector>` | `BN_TARGET` | project sticky pin | the single open target |

- Selectors come from `bn target list`: the listed `selector`, a target id, or an unambiguous filename or path. Flags go before or after the command.
- **A selector that matches two views is refused**, with both listed. Opening a view never moves a selector onto it, so list again after opening or closing views. A live full `target_id` beats any filename alias.
- `BN_TARGET` is an ambient default, not an explicit selection. A bare `bn close` ignores it: it closes the sole open view or refuses with a target list. Use `-t`, a path, or `--all` deliberately. A valid ambient target does steer a bare `bn save`, so pass `-t` for the database you intend to write. An empty `BN_TARGET` or empty sticky target is refused when a command would use it.
- For `batch apply`, a manifest `"target"` wins over ambient defaults and loses to an explicit `-t`.
- A bare `bn close <name>` (no `/`, no such file in the cwd) closes only the target whose file name is exactly `<name>`; use `-t` for any other selector. `bn close -t foo` and `bn target close foo` refuse when `foo` names `foo.bndb` only through its `.bndb`-stripped name, and print the command with the listed selector.
- After `bn save` on a raw view and `bn load` of that `.bndb`, the raw view's own name still means the raw view and the database answers to its `.bndb` name. That holds only while the `.bndb` is still the file this bridge wrote and was not loaded as unverified; otherwise the name is ambiguous again, so list targets.
- Every listing row in a refusal is a complete command you can run. A value starting with `-` is attached (`--target=<sel>`). `Open targets:` rows mark the active target with `(active)`.
- With several bridges running, a bare command routes to the one associated with this project root and says so on stderr. `bn instance list --mine` lists only those.
- When a request gets an empty or cut-off reply, bn reports what it observed (whether the bridge process is running, whether its registry entry is present) and names no cause.

```bash
bn instance use <id>
bn target use <selector>
bn instance clear
bn target clear
```

Sticky pins are shared by every agent working under one project root. In concurrent work pass `-i` and `-t` explicitly and do not change shared pins. An agent with a private process environment can use its own `BN_INSTANCE` and `BN_TARGET`. `bn session start --instance-id` *names a new bridge*; the global `-i` routes to an existing one.

## Sessions

```bash
bn session start /path/to/sample.bin --instance-id analysis-1
bn session start /path/to/large.bndb --instance-id analysis-1 --detach
bn session status <job-id> -i analysis-1 --wait --timeout 900
bn session restart analysis-1
bn session stop analysis-1
```

- A headless start owns its instance: stop it when work ends. Set a positive `BN_IDLE_TIMEOUT` (`3600` is one hour) as a crash fallback; unset means no idle reaper.
- The start reports the loaded target's selector. A foreground start prints `bn: still loading <path> (<N>s)` on stderr every 30 seconds.
- **Long loads:** `--detach` returns a load-job id with its `poll:` and `wait:` commands. `session status <job-id> --wait` blocks until the job finishes: exit 0 when it loaded, 1 when it failed or `--timeout <seconds>` passed first (`wait: timed out`). To poll instead, `terminal: false` means keep waiting; once terminal, read `succeeded`. A no-id `session status` lists jobs.
- On a loaded host raise `BN_SPAWN_TIMEOUT` (for example `180`) for registration; it is separate from `BN_IDLE_TIMEOUT`.
- Stop the exact instance you own even if its target close fails. Leave a pre-existing instance alone when start returns the duplicate-ID error.

**Unsaved work.** `session stop` and `session restart` refuse (exit 2) while any target of that instance has unsaved mutations, listing each target's `-t` selector and the `bn -i <id> -t <selector> save` to run. `--discard-unsaved` proceeds and reports `discarded_unsaved` (text `[unsaved changes discarded]`). An unreachable bridge is stopped as before. A live bridge that does not answer also refuses (exit 2, "cannot verify"), and `--discard-unsaved` is the only way past it.

**Restart keeps the bridge's settings.** `session restart` respawns with the `BN_*` settings the old bridge ran under, so a restart from another shell does not drop them.

- A `BN_*` key exported in the restarting shell, including one exported empty, overrides the recorded value. `BN_CACHE_DIR` is always the caller's.
- A recorded key stays recorded across restarts; the only way back to unset is `session stop` and a fresh `session start`.
- CLI-only keys (`BN_INSTANCE`, `BN_TARGET`, `BN_REQUEST_TIMEOUT`, `BN_NO_WAIT`, `BN_SPAWN_TIMEOUT`, `BN_SPILL_*`, `BN_BATCH_APPLY_MAX_*`, `BN_PLUGIN_DIR`) are neither recorded nor replayed.
- **A credential's value is never recorded**: `BN_LICENSE`, and any key whose name contains `TOKEN`, `SECRET`, `PASSWORD` or `CREDENTIAL` (`BN_LICENSE_FILE` is a path and is recorded). A restart from a shell that does not export it prints `not recorded: <KEY> (re-export it)` and the new bridge runs without it.
- The result prints one `env:` line naming what was replayed, overridden, added or not recorded (JSON `env.replayed/overridden/added/not_recorded`).
- The id may be positional, `-i` or `--instance-id`; two different ids on one command line are refused.

**GUI bridges.** `session stop` and `session restart` are headless-only: they refuse a GUI-owned bridge, `--discard-unsaved` included, and send it no signal. Use Binary Ninja's **Restart Bridge** menu command, or close Binary Ninja. Restart Bridge keeps each open tab's target id, unsaved marker, database path and the `[this session]` comment ledger. It does not free a stuck write: the new bridge queues behind it, and only closing Binary Ninja ends it.

**Shutdown.** A stopping bridge refuses new work and drains requests it already received (a two-second shared deadline) before removing its discovery files; it does not cancel or roll back unfinished work. `session stop` then waits up to 30 seconds for the process to disappear. It signals only a process whose identity it has pinned; without that it reports a timeout, and `session restart` spawns no replacement while the old instance remains.

## Databases, saves and provenance

**Which file a load opens.**

- A saved `.bndb` is preferred over the adjacent raw file only when it describes those bytes: the bridge records the raw file's sha256 and checks it at load. On a mismatch (re-extracted firmware, another binary copied over the name) **the raw bytes load** and `notes[]` says `NOT restoring <db>`, with the `--no-bndb` and explicit `bn load <db>` escape hatches.
- A database saved before that record existed is checked against the original bytes it stores, or loads with a `database provenance unverified (saved before content validation)` note.
- A database named explicitly (`bn load <db>`, or a restart reopening `database_path`) is never refused; when it was saved for other bytes, `notes[]` says so and points at `bn load <raw> --no-bndb`.
- The verdict stays on the target as `source_verified` (`true`/`false`/`null`) in `target info` and `target list`; text prints `source-verified=`.
- Use `--no-bndb` when the task needs raw-byte analysis without prior names and comments.

**The shared cache.** On a read-only source mount, `bn save` writes to `BN_CACHE_DIR` (default `~/.cache/bn`) as `<basename>.<first 16 hex of the raw sha256>.bndb`, with a writer record beside it. Every agent and project using that `BN_CACHE_DIR` shares the cache.

- A plain `bn load` or `session start` restores a cache entry only when its record still matches and it was written by this very bridge process or lists the caller's project root.
- Any other entry (another project's, one with no record, one rewritten since) is **not restored**: the raw bytes load, and the note names the entry, its writer and the exact `bn -i <id> load <entry>` that restores it.
- On a read-only mount, a default `bn save` from a target that did not load the existing cache entry (`--quick`, `--no-bndb`, another project's entry) is refused (exit 2, `invalid_request`) rather than overwriting it. Save to an explicit path, or `bn load` the entry to continue from it.

**Saving.**

- A save normally keeps the target's selector. If the response reports `rehomed: true`, get the new selector from `bn target list`. For commands after a save prefer the view's `target_id`. After a restart or reload, list targets again: a raw view beside its `.bndb` can make a bare basename ambiguous.
- **`bn save <path>` anywhere other than the target's own database is an export.** It never moves where the target saves or restarts from. Text says `note: an export, not this target's own database`; JSON carries `export: true`, `default_save_path`, `default_cache_fallback`, `default_cache_fallback_refused` and `restart_path`. `target info` keeps `database_path` (text `database:`) apart from `exports` (text `exported to:`).
- An export marks the target saved (`unsaved: no`) even though its own database does not hold that work. Check `database:` before stopping a session whose only copy is an export.
- A committed mutation that leaves the target dirty ends its status with the `bn [-i <id>] [-t <target>] save` to run. If that save is refused, its output says why and what to do.

**Inherited annotations.** `existing_annotations` (in `target info` and `evidence orient`) carries `opened_from_database` and `restored_from_cache` (text `opened-from-database=`, `restored-from-cache=`). Its `provenance_hint` flags inherited work only: a target opened from raw bytes gets no hint however much you annotate, and one opened from a database is judged by what it held when opened (`present_at_open`). `written_by_this_bridge` says who wrote the FILE, not who wrote its annotations. The counts are always current. The load note for an adjacent `<binary>.bndb` is omitted when it inherited nothing.

## Quick loads and waiting

```bash
bn session start /path/to/sample.bin --instance-id triage-1 --quick
bn -i triage-1 target info
bn -i triage-1 refresh
```

- `--quick` skips the full analysis pass. Sections and imports are usable at once; function listings are partial, strings can refuse, and xrefs, callsites and taint need analysis. **All mutations refuse a quick-loaded target until `bn refresh`.** Check `analysis_state` before a complete survey.
- `decompile --force-analysis` analyzes one existing function; it does not replace `bn refresh`.
- `--quick` never restores a cached database; the note names the skipped entry and the `bn load <entry>` that restores it.
- **While `bn refresh` runs, reads answer at once and writes queue**: `py exec`, every mutation, `save`, `close` and `decompile --force-analysis` wait until it finishes. After about two seconds the CLI prints `bn: <op> is waiting for the running refresh (started Ns ago) to finish` on stderr. A second `bn refresh` refuses immediately.
- **`BN_NO_WAIT=1` makes a queued request fail fast** with `busy: ...` (exit 2) instead of waiting.
- An analysis-gated read on a view that is being refreshed reports the elapsed time and BN's counters. Those are not a completion estimate. Retry after the refresh instead of starting another.
- A read waits only while a write holds the open views exclusively or is queued to. Those writes are `bn load` and `session start` during their open, a detached load (`load_binary_async`), `py exec`, `save`, `close`, `batch apply`, `decompile --force-analysis`, every mutation while it applies, `go rename` per chunk, and `refresh` only at its end. So `BN_NO_WAIT=1 bn target list` fails, rather than waits, while another client's `bn load` is opening a file.

## Output and artifacts

Read commands default to text. Mutations default to a compact **text status line**; use `--format json --summary` for parseable status, `--verbose` for detailed diffs, and `--out FILE` to write full detail away from stdout. Setup and export commands may default to JSON. Parse the format you requested, not a command's historical default.

```bash
bn decompile parse_record --lines 20:45
bn function list --limit 100 --format json
bn strings --out /tmp/bn-strings.json
bn xrefs memcpy --estimate-output
bn spill gc --dry-run
```

- **Spill and pipes.** `BN_SPILL_TOKENS` opt-in spills an oversized read to an artifact and puts an envelope on stdout, so a downstream `jq`/`rg`/`grep` may see only the envelope. Without spill a pipe receives full output, although a capturing wrapper may truncate it. Bound the read with `--limit`, `--lines` or `--out`, and read stderr for slicing and spill notes.
- `--estimate-output` runs the read without emitting its body. Its envelope has `ok`, `estimated`, `format`, `bytes`, `tokens`, `tokenizer`, `summary` and a command-specific `rerun` hint; `spill_token_limit` is present when a spill threshold is armed.
- `--out` writes an artifact and prints a small envelope: `artifact_path`, `format`, `bytes`, `sha256` and the source `target`/`instance`. Check provenance before consuming a shared file. `--out` artifacts are caller-owned; `bn spill gc` reclaims only cached spill days.
- `--lines START:END` is 1-indexed, inclusive, and text-only on decompile, IL, disasm and structured IL. An out-of-range window errors rather than returning an empty answer.
- A text `xrefs` view may cap displayed caller groups; use `--format json`, `--limit` or `--out` for counts.
- For paged reads, `--out` removes the default 100-row limit only when `--limit` is omitted; an explicit limit still wins and `--offset` still applies. `bn data symbols --offset 0 --out FILE` requests the whole set in one call; see [Data-symbol pagination cost](reading.md#data-symbol-pagination-cost).

## Discovery and troubleshooting

```bash
bn help evidence
bn capabilities --format json
bn skill install projects
```

- `bn capabilities` is the registry-derived command catalog.
- Use `bn doctor` when discovery, installation or bridge connectivity is wrong. Stale plugin code requires restarting the bridge or the GUI.
- `bn plugin install` and `bn skill install` install local bridge and skill links. After moving to a new checkout an old link is reported as not updated (`skill install` exits 1, `plugin install` refuses). Refusals, `--force`, copy-mode markers and what uninstall removes are in `install.md`.
- `skill install` and `bn doctor` print `bn-kernel skill_dir: <dir>` for each root that holds this build of the bn-kernel skill (`bn_kernel_skill_dirs` in JSON): the value its bootstrap needs after a kernel reset.
- `bn instance gc` removes dead registry residue, not live bridges.

## Python escape hatch

```bash
bn py exec --stdin <<'PY'
print(bv.arch.name)
PY
```

Use `py exec` when a built-in read or verified mutation cannot express the task. It runs with an **exclusive write lock** and unsandboxed Binary Ninja/Python access, so even a read snippet blocks other clients and can mutate the view. Prefer `bn read`, `data vars` and `data symbols` for common raw and data reads. Keep scripts bounded, verify any changes, and save intentionally.

`py exec --no-target` runs the snippet with `bv = None` and resolves no target, so it works with nothing open; `mark_dirty()` refuses there, and an explicit `-t` with it is an error. Its use is a GUI bridge before any load, for example closing a first-run dialog that a fresh `BN_USER_DIRECTORY` shows:

```bash
bn py exec --no-target 'from PySide6.QtWidgets import QApplication; w = QApplication.activeModalWidget(); w and w.close()'
```
