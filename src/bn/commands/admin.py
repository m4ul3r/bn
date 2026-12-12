"""Administrative commands: doctor, installs, sessions, and sticky pins.

Shared infrastructure (transport, paths, session state) is accessed through
the ``bn.cli`` module at call time -- ``cli.send_request(...)`` rather than a
``from ..cli import send_request`` -- so tests and scripts can monkeypatch
``bn.cli`` as the single well-known location.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import json
import os
import shlex
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

from .. import cli
from ..cli import arg, command
from ..formatters import (
    _force_rerun_line,
    _render_capabilities_text,
    _render_doctor_text,
    _render_instance_find_text,
    _render_instance_gc_text,
    _render_instance_use_text,
    _render_pin_clear_text,
    _render_plugin_install_text,
    _render_plugin_uninstall_text,
    _render_session_list_text,
    _render_session_start_text,
    _render_session_status_text,
    _render_session_stop_text,
    _render_skill_install_text,
    _render_skill_uninstall_text,
    _render_target_list_text,
    _render_target_use_text,
)
from ..mutation_statuses import project_auto_link_failed
from ..paths import project_root
from ..row_fields import annotate_row_fields
from ..target_hint import instance_option, target_option
from ..transport import BridgeError, BridgeUnreachableError, _resolve_timeout, unwrap_result

# An ACK starts teardown, not process exit: BN still releases views and native
# workers. Give that work room on a loaded host before considering pinned signals.
_SHUTDOWN_TEARDOWN_TIMEOUT = 30.0
_SIGNAL_TEARDOWN_TIMEOUT = 5.0
# #1036 item 6: a foreground `session start` of a large binary can block for
# minutes; one stderr line this often says it is still working. #1058 item 6:
# `session status --wait` reports on the same cadence.
_START_PROGRESS_INTERVAL = 30.0
# How often `session status <job> --wait` polls the bridge.
_STATUS_WAIT_INTERVAL = 2.0
_START_DETACH_HINT = "`session start --detach` returns at once instead"


def _still_loading_line(path: str, elapsed: float, hint: str) -> str:
    """The one spelling of the progress line both long waits print."""
    return f"bn: still loading {path} ({int(elapsed)}s); {hint}"


@contextlib.contextmanager
def _still_loading_notice(path: str, interval: float):
    """Print ``bn: still loading <path> (<N>s)`` on stderr every *interval*
    seconds while the body runs, so a long foreground load is visibly alive
    (#1036 item 6). Stderr only: stdout stays the command's result."""
    done = threading.Event()
    started = time.monotonic()

    def tick() -> None:
        while not done.wait(interval):
            print(_still_loading_line(path, time.monotonic() - started, _START_DETACH_HINT),
                  file=sys.stderr, flush=True)

    thread = threading.Thread(target=tick, name="bn-start-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def _output_capabilities(parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Report the flags actually installed, including on dual-role group nodes."""
    options = parser._option_string_actions
    return {
        "formats": list(options["--format"].choices),
        "out": "--out" in options,
        "estimate_output": "--estimate-output" in options,
        "paged": "--limit" in options and "--offset" in options,
        # Use the rerun vocabulary, excluding the file destination and mode
        # switches such as `strings --count` (unlike `disasm --count N`).
        "slice_flags": sorted(
            flag for flag, _ in parser.get_default("_slice_flags")
            if flag != "--out" and options[flag].nargs != 0
        ),
    }


@command("capabilities",
         help="Index of every command, what it's for, and when to pick it over a neighbor "
              "(JSON includes output controls; no target needed)")
def _capabilities(args: argparse.Namespace) -> int:
    # Derived entirely from the @command registry -- no hand-maintained second
    # list -- so the index can't drift from the actual command surface (#276).
    items = [
        {
            "command": " ".join(spec["path"]),
            "group": spec["path"][0],
            "help": spec.get("help", ""),
            "requires_target": bool(spec.get("target", False)),
            "default_format": spec.get("fmt", "text"),
            "output": _output_capabilities(args._command_parsers[spec["path"]]),
            "prefer_when": spec.get("prefer_when", ""),
            "see_also": list(spec.get("see_also", ())),
        }
        for spec in sorted(cli._COMMANDS, key=lambda spec: spec["path"])
    ]
    result = {"kind": "capabilities", "items": items, "count": len(items)}
    cli._emit_result(args, result, text_renderer=_render_capabilities_text, stem="capabilities")
    return 0


def _render_help_index_text(value: Any) -> str:
    items = value.get("items", []) if isinstance(value, dict) else []
    if isinstance(value, dict) and value.get("family"):
        lines = [
            f"{item.get('command')}: {item.get('help', '')}"
            for item in items
            if isinstance(item, dict)
        ]
        return "\n".join(lines) or "no commands in that family"
    groups = ", ".join(value.get("groups", [])) if isinstance(value, dict) else ""
    return (
        f"command families: {groups}\n"
        "use `bn <family> --help` for concise grammar\n"
        "machine-readable catalog: `bn capabilities --format json`"
    )


@command(
    "help",
    help="Show command families or one family's commands",
    args=[arg("family", nargs="?", help="Optional command family")],
)
def _help_index(args: argparse.Namespace) -> int:
    family = getattr(args, "family", None)
    specs = sorted(cli._COMMANDS, key=lambda spec: spec["path"])
    if family:
        specs = [spec for spec in specs if spec["path"][0] == family]
        if not specs:
            raise BridgeError(
                f"unknown command family {family!r}; run `bn help` to list families"
            )
    items = [
        {
            "command": " ".join(spec["path"]),
            "help": spec.get("help", ""),
        }
        for spec in specs
    ]
    result = {
        "kind": "help",
        "family": family,
        "groups": sorted({spec["path"][0] for spec in cli._COMMANDS}),
        "items": items,
        "count": len(items),
        "capabilities_command": "bn capabilities --format json",
    }
    cli._emit_result(
        args,
        result,
        text_renderer=_render_help_index_text,
        stem="help",
    )
    return 0


def _same_dir(left: str, right: str | Path) -> bool:
    """Whether two directory spellings name one directory (symlinks resolved)."""
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:
        return str(left) == str(right)


def _instance_source_dir(instance: Any) -> str | None:
    """The checkout a bridge's code came from, as its registry records it (#992)."""
    meta = getattr(instance, "meta", None)
    value = meta.get("source_dir") if isinstance(meta, dict) else None
    return value if isinstance(value, str) and value else None


def _cwd_bn_checkout() -> Path | None:
    """Recognize a bn worktree without mistaking an arbitrary git root for one."""
    import tomllib

    root = project_root()
    manifest = root / "pyproject.toml"
    if not (root / "src" / "bn").is_dir() or not manifest.is_file():
        return None
    try:
        with manifest.open("rb") as stream:
            project = tomllib.load(stream).get("project")
    except (OSError, ValueError):
        return None
    return root if isinstance(project, dict) and project.get("name") == "bn" else None


@command("doctor", help="Validate bridge discovery and installation")
def _doctor(args: argparse.Namespace) -> int:
    install_dir = cli.plugin_install_dir()
    source_dir = cli.plugin_source_dir()
    install_bridge = install_dir / "bridge.py"
    source_bridge = source_dir / "bridge.py"
    install_build_id = cli.build_id_for_file(install_bridge)
    source_build_id = cli.build_id_for_file(source_bridge)
    # Whole-package fingerprint (all *.py + *.json), so an edited engine module
    # (e.g. mutation_engine.py) is flagged even though bridge.py is unchanged (#161).
    install_engine_id = cli.build_id_for_package(install_dir)
    source_engine_id = cli.build_id_for_package(source_dir)
    requested = getattr(args, "instance", None)
    # A proven live owner whose socket vanished is unhealthy, not missing.
    # Transport refuses these handles before connecting, even for a probe.
    candidates = cli.list_instances(include_unreachable=True)
    # A shared pin is something to diagnose, not a filter that can hide all
    # other bridges or prevent doctor from running when the pin is stale.
    sticky = requested if getattr(args, "_sticky_instance", False) else None
    sticky_status = "missing" if sticky else None
    if requested and not sticky:
        # Honor --instance: scope the report to the one bridge instead of dumping
        # every running instance (a wall of text on a busy host).
        candidates = [
            inst for inst in candidates
            if cli.instance_selector(inst) == requested
        ]
        if not candidates:
            raise BridgeError(
                cli.instance_not_found_message(
                    requested, "See `bn session list` for running instances.")
            )
    instances = []
    for instance in candidates:
        ping: dict[str, Any]
        try:
            response = cli._send_request_to_instance(
                instance,
                "doctor",
                params={},
                target=None,
                # #756: a diagnostic status ping, issued by whichever agent ran
                # `bn doctor` -- never evidence that this bridge's own owner is
                # still alive, so it must not restart the idle window.
                idle_probe=True,
            )
            ping = unwrap_result(response, "doctor")
        except Exception as exc:
            ping = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        loaded_version = ping.get("plugin_version") if isinstance(ping, dict) else None
        loaded_build_id = ping.get("plugin_build_id") if isinstance(ping, dict) else None
        loaded_engine_id = ping.get("engine_build_id") if isinstance(ping, dict) else None
        # Engine (Binary Ninja) identity of the process behind this instance --
        # the only place the tool ever names the BN version it is driving.
        bn_version = ping.get("bn_version") if isinstance(ping, dict) else None
        bn_build_id = ping.get("bn_build_id") if isinstance(ping, dict) else None
        # Health signal in the JSON itself, matching what the text renderer
        # prints (status=ok/error). Without these a scripted JSON health check
        # could not tell a reachable instance from an unreachable one -- it had
        # to re-derive reachability from the absence of `doctor.error`. (L16)
        reachable = isinstance(ping, dict) and not ping.get("error")
        if sticky and cli.instance_selector(instance) == sticky:
            sticky_status = "ok" if reachable else "unreachable"
        meta = getattr(instance, "meta", None)
        meta = meta if isinstance(meta, dict) else {}
        # #992: which checkout this bridge's code came from, as it reports it
        # (doctor ping, else its registry). None from an older bridge.
        bridge_source = (ping.get("source_dir") if isinstance(ping, dict) else None) \
            or meta.get("source_dir")
        bridge_source = bridge_source if isinstance(bridge_source, str) and bridge_source else None
        # The GUI's reported source is the package it actually loaded, including
        # private BN_USER_DIRECTORY installs and resolved plugin symlinks.
        # Older GUI bridges have no source metadata: retain the install fallback.
        # Headless bridges are compared with this CLI's checkout (#992).
        is_gui = bool(meta.get("gui")) or getattr(instance, "instance_id", None) is None
        reference_dir = Path(bridge_source) if is_gui and bridge_source else (
            install_dir if is_gui else source_dir
        )
        reference_build_id = (
            cli.build_id_for_file(reference_dir / "bridge.py") if is_gui and bridge_source
            else install_build_id if is_gui else source_build_id
        )
        reference_engine_id = (
            cli.build_id_for_package(reference_dir) if is_gui and bridge_source
            else install_engine_id if is_gui else source_engine_id
        )
        other_checkout = (
            not is_gui
            and bridge_source is not None
            and not _same_dir(bridge_source, source_dir)
        )
        instances.append(
            {
                "instance_id": getattr(instance, "instance_id", None),
                "pid": instance.pid,
                "reachable": reachable,
                "status": "ok" if reachable else "error",
                "socket_path": str(instance.socket_path),
                "plugin_version": instance.plugin_version,
                "plugin_build_id": loaded_build_id,
                "bn_version": bn_version,
                "bn_build_id": bn_build_id,
                "gui": is_gui,
                "bridge_source_dir": bridge_source,
                "bridge_source_unknown": bridge_source is None,
                "reference_plugin_dir": str(reference_dir),
                "reference_plugin_build_id": reference_build_id,
                "reference_engine_build_id": reference_engine_id,
                # A headless bridge started from another checkout than this
                # CLI's: restarting it from here would not change its code
                # unless this CLI's interpreter spawns it (#992).
                "other_checkout": other_checkout,
                "installed_plugin_build_id": install_build_id,
                "source_plugin_build_id": source_build_id,
                "stale_plugin_version": (
                    bool(loaded_version)
                    and str(loaded_version) != cli.VERSION
                ),
                # GUI: its reported package on disk (install fallback for old
                # bridges). Headless: this CLI's checkout, except known others.
                "stale_plugin_code": (
                    not other_checkout
                    and bool(loaded_build_id)
                    and reference_build_id is not None
                    and loaded_build_id != reference_build_id
                ),
                "engine_build_id": loaded_engine_id,
                "installed_engine_build_id": install_engine_id,
                # The loaded engine package diverges from its reference on disk.
                "stale_engine": (
                    not other_checkout
                    and bool(loaded_engine_id)
                    and reference_engine_id is not None
                    and loaded_engine_id != reference_engine_id
                ),
                "started_at": instance.started_at,
                "doctor": ping,
            }
        )

    # Use the imported CLI itself, not the (possibly separate) plugin source.
    # In a wheel there is no checkout root to report.
    package = Path(cli.__file__).resolve().parent
    cli_source = package.parent.parent if package.parent.name == "src" else package
    checkout = _cwd_bn_checkout()
    result = {
        "cli_version": cli.VERSION,
        "cli_source_dir": str(cli_source),
        "cli_package_dir": str(package),
        "cli_build_id": cli.build_id_for_package(package, recursive=True),
        "cwd_checkout": str(checkout) if checkout else None,
        "cwd_checkout_differs": checkout is not None and not _same_dir(str(cli_source), checkout),
        "sticky_instance": sticky,
        "sticky_instance_status": sticky_status,
        "plugin_source_dir": str(source_dir),
        "plugin_install_dir": str(install_dir),
        "plugin_source_build_id": source_build_id,
        "plugin_install_build_id": install_build_id,
        "engine_source_build_id": source_engine_id,
        "engine_install_build_id": install_engine_id,
        "instances": instances,
    }
    cli._emit_result(args, result, text_renderer=_render_doctor_text, stem="doctor")
    # #620(c): a doctor report that never fails exit code hides unreachable
    # instances from scripted/CI callers who only check the exit status.
    # Deliberately reachable-only (not staleness): stale_plugin_version /
    # stale_plugin_code / stale_engine stay informational (see
    # _render_doctor_text) and never gate the exit code -- a reachable bridge
    # that happens to be running slightly stale code is not a CI failure, and
    # gating on it would false-positive the common case of a live session that
    # simply hasn't been restarted since the last `git pull` (#161). Zero
    # instances registered is not a probe failure either: any([]) is False, so
    # doctor still exits 0 when nothing is running (#620 C.3).
    unhealthy = any(not inst["reachable"] for inst in instances)
    return 1 if unhealthy else 0


@command("plugin", "install", help="Install the GUI plugin", fmt="text",
         args=[
             arg("--dest", type=Path, help="Custom install destination"),
             arg("--mode", choices=("symlink", "copy"), default="symlink"),
             arg("--force", action="store_true",
                 help="Replace a link, an empty directory, or a marked copy "
                      "(discarding local edits in that copy)"),
         ])
def _plugin_install(args: argparse.Namespace) -> int:
    source = cli.plugin_source_dir()
    dest = args.dest or cli.plugin_install_dir()
    state = (
        _existing_install_state(source, dest, mode=args.mode)
        if source.exists() and (not args.force or _is_install_source(source, dest))
        else None
    )
    # An install of this source in the requested mode is not an error (#1002);
    # anything else at the destination is refused by `_plan_install`, which
    # names what is there.
    up_to_date = state is not None and state[0] == "up_to_date"
    if not up_to_date:
        try:
            _install_tree(source, dest, mode=args.mode, force=args.force)
        except ExistingDestinationRefused as exc:
            # #1058 item 10: the same rerun template a refused `skill install`
            # prints, and only when the forced preflight said it would help.
            if not exc.force_ready:
                raise
            raise BridgeError(
                f"{exc}\n"
                + _force_rerun_line(_forced_install_args(args, "plugin", "install"), what="it")
            ) from None

    result: dict[str, Any] = {
        "installed": not up_to_date,
        "mode": args.mode,
        "source": str(source),
        "destination": str(dest),
    }
    if up_to_date:
        result["note"] = f"already installed: {state[1]}"
    cli._emit_result(
        args, result, text_renderer=_render_plugin_install_text, stem="plugin-install"
    )
    return 0


@command("plugin", "uninstall", help="Remove the installed GUI plugin", fmt="text",
         args=[arg("--dest", type=Path, help="Custom install destination to remove")])
def _plugin_uninstall(args: argparse.Namespace) -> int:
    source = cli.plugin_source_dir()
    dest = args.dest or cli.plugin_install_dir()
    try:
        planned = _plan_uninstall(source, dest)
    except BridgeError as exc:
        raise BridgeError(f"Plugin uninstall refused; nothing changed:\n- {exc}") from None
    if planned.action == "remove":
        try:
            _remove_planned(source, dest, planned)
        except BridgeError as exc:
            raise BridgeError(f"Plugin uninstall stopped: {exc}") from None
    result: dict[str, Any] = {
        "removed": planned.action == "remove",
        "install_source": planned.action == "source",
        "source": str(source),
        "destination": str(planned.path),
    }
    cli._emit_result(
        args, result, text_renderer=_render_plugin_uninstall_text, stem="plugin-uninstall"
    )
    return 0


# Bytecode an install never writes, but that importing the installed plugin or
# skill in place leaves behind. `copytree` refuses to copy it, and `--force`
# tolerates it in a destination it is replacing -- but it is never evidence of
# ownership: a directory holding only bytecode is refused, because nothing in
# it proves an install of this artifact wrote it.
_INSTALL_BYTECODE_PATTERNS = ("__pycache__", "*.pyc", "*.pyo")
_COPY_INSTALL_MARKER = ".bn-copy-install.json"
_IGNORED_INSTALL_ENTRIES = shutil.ignore_patterns(
    *_INSTALL_BYTECODE_PATTERNS, _COPY_INSTALL_MARKER
)


def _is_install_bytecode(name: str) -> bool:
    """Whether `name` is a bytecode cache an install never copies or writes."""
    return any(fnmatch.fnmatch(name, pattern) for pattern in _INSTALL_BYTECODE_PATTERNS)


def _copy_install_identity(source: Path) -> dict[str, str]:
    return {"format": "bn-copy-install-v1", "artifact": source.name}


def _foreign_install_entry(dest: Path, source: Path, *, root: bool = True) -> str | None:
    """The first entry under `dest` a copy-mode install of `source` would not
    have produced, as a slash-joined path relative to `dest`, or None when
    every entry mirrors the source tree -- directories included, so a user file
    added inside a directory the source also has is not mistaken for ours.
    """
    for entry in sorted(dest.iterdir()):
        if root and entry.name == _COPY_INSTALL_MARKER:
            continue
        if _is_install_bytecode(entry.name):
            continue
        counterpart = source / entry.name
        if entry.is_symlink() or not counterpart.exists():
            return entry.name
        if entry.is_dir() != counterpart.is_dir():
            return entry.name
        if entry.is_dir():
            nested = _foreign_install_entry(entry, counterpart, root=False)
            if nested is not None:
                return f"{entry.name}/{nested}"
    return None


def _unsafe_replace_reason(dest: Path, source: Path) -> str | None:
    """Accept empty directories or explicitly marked copies, never lookalikes.

    The marker identifies the artifact, not a checkout or its current bytes:
    upgrading a single-file skill and removing old source files must both work.
    It grants replacement of the whole copy, including local edits. Unmarked
    legacy copies cannot be distinguished from user directories.
    """
    if not any(dest.iterdir()):
        return None
    marker = dest / _COPY_INSTALL_MARKER
    if not marker.is_symlink() and marker.is_file():
        try:
            identity = json.loads(marker.read_text())
        except (OSError, ValueError):
            identity = None
        if identity == _copy_install_identity(source):
            return None
    return (
        f"ownership cannot be proved: it has no valid {_COPY_INSTALL_MARKER} "
        f"marker for {source.name!r}. This may be an unmarked older copy or an "
        "unrelated directory"
    )


def _copy_matches_source(dest: Path, source: Path, *, root: bool = True) -> bool:
    """Whether directory `dest` is exactly what a copy-mode install of `source`
    writes: the same entries, every file byte-identical. Bytecode is ignored on
    both sides, as the copy omits it and importing in place regenerates it.
    An unreadable entry raises `OSError`; the caller reports it."""
    if _foreign_install_entry(dest, source, root=root) is not None:
        return False
    for entry in source.iterdir():
        if _is_install_bytecode(entry.name) or entry.name == _COPY_INSTALL_MARKER:
            continue
        counterpart = dest / entry.name
        if entry.is_dir():
            if not counterpart.is_dir() or not _copy_matches_source(counterpart, entry, root=False):
                return False
        elif not counterpart.is_file() or counterpart.read_bytes() != entry.read_bytes():
            return False
    return True


def _existing_install_state(source: Path, dest: Path, *, mode: str) -> tuple[str, str] | None:
    """How whatever sits at `dest` relates to a `mode` install of `source`.

    None when nothing is there. Otherwise `(state, detail)`, where `state` is
    `up_to_date` (a symlink to `source` under symlink mode, or a matching copy
    under copy mode), `other_mode` (this source, installed in the other mode),
    `stale` (a symlink to anything else, dangling included: the usual leftover
    of a reinstall onto a new checkout) or `existing` (any other directory or
    file, including one that cannot be read). Only `up_to_date` is an install
    that needs nothing; reporting the others as "already installed" left every
    link pointing at the previous tree with exit 0 (#1002). Judged on
    `_install_path(dest)`, the entry an install would write, so the state check
    and the plan never inspect two different locations (#1035 item 4).
    """
    dest = _install_path(dest)
    if _is_install_source(source, dest):
        return "up_to_date", f"is the install source {source} itself"
    if dest.is_symlink():
        link = Path(os.readlink(dest))
        target = link if link.is_absolute() else dest.parent / link
        if not target.exists():
            return "stale", f"dangling symlink to {link}"
        if target.resolve() != source.resolve():
            return "stale", f"symlink to {target.resolve()}, not {source}"
        if mode == "symlink":
            return "up_to_date", f"symlink to {source}"
        return "other_mode", f"symlink to {source}, not the requested copy"
    if not dest.exists():
        return None
    if not dest.is_dir():
        return "existing", "not a directory"
    try:
        if not any(dest.iterdir()):
            return "existing", "empty directory"
        matches = _copy_matches_source(dest, source)
    except OSError as exc:
        return "existing", f"directory that could not be read ({exc})"
    if not matches:
        return "existing", f"directory that does not match {source}"
    if mode == "copy":
        return "up_to_date", f"copy matching {source}"
    return "other_mode", f"copy of {source}, not the requested symlink"


def _is_install_source(source: Path, dest: Path) -> bool:
    """Whether `dest` is the install source itself, reached through a symlinked
    ancestor -- a skills root linked to the checkout's own `skills/`. Nothing
    can be installed there and nothing needs to be, `--force` included."""
    dest = _install_path(dest)
    return not dest.is_symlink() and dest.exists() and dest.resolve() == source.resolve()


def _removal_blocker(dest: Path) -> str | None:
    """Why `shutil.rmtree(dest)` would fail on permissions, or None. rmtree
    lists every directory (read and search) and unlinks the entries of a
    non-empty one (write); removing `dest` itself needs only its writable
    parent, so a read-only EMPTY directory is replaceable, as on base. A
    read-only previous copy used to crash `--force` in rmtree."""
    pending = [dest]
    while pending:
        directory = pending.pop()
        entries = list(directory.iterdir())
        missing = [
            name for flag, name in ((os.R_OK, "read"), (os.X_OK, "search"))
            if (flag == os.R_OK or entries) and not os.access(directory, flag)
        ]
        if missing:
            return (f"{directory} lacks {' and '.join(missing)} permission, so its "
                    "contents cannot be removed")
        if entries and not os.access(directory, os.W_OK):
            return f"{directory} lacks write permission, so its contents cannot be removed"
        for entry in entries:
            if entry.is_dir() and not entry.is_symlink():
                pending.append(entry)
    return None


def _force_refusal_reason(dest: Path, source: Path) -> str | None:
    """Why `--force` must not replace what sits at `dest` (already
    `_install_path`'d) because it may not be this install's own, or None."""
    if dest.is_symlink() or not dest.exists():
        return None
    if not dest.is_dir():
        return "it is not a directory"
    try:
        return _unsafe_replace_reason(dest, source)
    except OSError as exc:
        return f"it could not be read ({exc})"


# Ownership is explicit for copies; old unmarked copies require manual removal.
FORCE_NOTE = ("--force replaces only what it can remove and proves is this "
              "install's own (a link, an empty directory, or a marked copy, "
              "losing any local edits in that copy); it refuses anything else "
              "and then changes no destination.")


class ExistingDestinationRefused(BridgeError):
    """An unforced install refused because something is already at the
    destination. `force_ready` says whether the forced preflight accepted it,
    so the caller can print the rerun template only when `--force` would
    actually change the outcome (#1058 item 10) -- and never by matching the
    message text."""

    def __init__(self, message: str, *, force_ready: bool):
        super().__init__(message)
        self.force_ready = force_ready


def _install_path(dest: Path) -> Path:
    """The path an install at `dest` works on, decided before anything is written.

    The parent is resolved with filesystem semantics -- so `store/missing/..`
    is `store`, and `store/link/..` is the parent of the link's TARGET, exactly
    where the kernel would land -- and the final entry is appended unresolved:
    a symlink AT `dest` stays the link it is, unlinked and never followed, so
    its own location is what gets replaced and what the path rules must judge.
    Asking `dest.is_symlink()` of the raw spelling instead missed a link that a
    canceled nonexistent component hides from `lstat` (`store/missing/../x`
    fails with ENOENT while `store/x` is a link), and resolving the whole path
    then followed that link to its target (#1035 item 4). A final `..` names a
    directory, never an entry, so that spelling resolves whole. Planning and
    acting on this one path is what keeps a spelling from naming two different
    directories either side of a `mkdir`.
    """
    if dest.name in ("", ".."):
        return dest.resolve()
    return dest.parent.resolve() / dest.name


def _never_an_install_destination(dest: Path, source: Path) -> str | None:
    """Why `dest` can never be an install destination, or None when it can.

    Pure path rules, judged on the path the install would work on (`dest` as
    `_install_path` returned it, so a symlink is its own location and not its
    target): they hold whether or not `dest` exists yet, because creating an
    install there is as wrong as replacing one. A filesystem root, the home
    directory, or a destination containing the bn cache/skill roots -- the
    instance registry, sticky pins and every installed skill live under them --
    is not a destination, and neither is the source tree being copied, in
    either direction: inside it, a copy-mode install walks the copy it is
    writing, and a destination containing it would bury the artifact.
    """
    if dest == dest.parent:
        return "it is a filesystem root"
    if dest == Path.home().resolve():
        return "it is your home directory"
    for root in (
        cli.cache_home(),
        cli.claude_skills_dir(),
        cli.codex_skills_dir(),
        cli.omp_skills_dir(),
    ):
        if root.resolve().is_relative_to(dest):
            return f"it contains the bn installation root {root}"
    source_resolved = source.resolve()
    if dest == source_resolved or dest.is_relative_to(source_resolved):
        return f"it is the install source {source} itself or inside it"
    if source_resolved.is_relative_to(dest):
        return f"it contains the install source {source}"
    return None


def _unusable_parent_reason(dest: Path) -> str | None:
    """Why `dest`'s parent chain cannot be written to, or None when it can.

    `mkdir(parents=True)` fails on a component that is not a directory, or when
    the deepest component that already exists is not writable. Deciding that in
    the plan keeps the failure out of the install loop, where it would arrive
    after the destinations reached first had already been written.
    `os.access` is a hint, not a guarantee -- the install still maps any
    remaining OS error (a race, a filesystem that fills) to a BridgeError, with
    the destinations already written left in place.
    """
    for parent in reversed(dest.parents):
        if (parent.exists() or parent.is_symlink()) and not parent.is_dir():
            return f"{parent} is not a directory"
    existing = dest.parent
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    if not os.access(existing, os.W_OK | os.X_OK):
        return f"{existing} is not writable"
    return None


def _remove_install_destination(dest: Path, *, verb: str) -> None:
    try:
        if dest.is_symlink():
            dest.unlink()
        elif dest.is_dir():
            shutil.rmtree(dest)
    except OSError as exc:
        raise BridgeError(f"Cannot {verb} {dest}: {exc}") from exc


def _install_tree(source: Path, dest: Path, *, mode: str, force: bool) -> None:
    dest = _plan_install(source, dest, mode=mode, force=force)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BridgeError(
            f"Cannot create the parent directory of {dest}: {exc}"
        ) from exc


    try:
        if mode == "copy":
            # Write ownership before copytree finalizes directory metadata.
            # Prepare the complete copy before removing a previous install,
            # so marker/copy failures leave no unmarked destination behind.
            with tempfile.TemporaryDirectory(prefix=f".{dest.name}-", dir=dest.parent) as temporary:
                prepared = Path(temporary)
                (prepared / _COPY_INSTALL_MARKER).write_text(
                    json.dumps(_copy_install_identity(source), separators=(",", ":")) + "\n"
                )
                shutil.copytree(
                    source, prepared, dirs_exist_ok=True, ignore=_IGNORED_INSTALL_ENTRIES
                )
                _remove_install_destination(dest, verb="replace")
                prepared.replace(dest)
        else:
            _remove_install_destination(dest, verb="replace")
            os.symlink(source, dest, target_is_directory=True)
    except OSError as exc:
        raise BridgeError(f"Cannot install into {dest}: {exc}") from exc


def _install_recovery_advice(
    linked_root: Path | None, *, linked_ancestor: bool = False
) -> str:
    if linked_root is None:
        if linked_ancestor:
            return (
                "An ancestor of this destination is a symlink, not the skills root link. "
                "Leave that ancestor and its unrelated configuration files in place. "
                "Choose a new install destination outside the linked tree with --dest, "
                "or inspect and update the skills configuration manually."
            )
        return (
            "Move this destination aside by hand, then re-run the "
            "same install command without --force to create a fresh install."
        )
    root = shlex.quote(str(linked_root.absolute()))
    return (
        f"The destination is reached through root link {linked_root}. "
        "Do not move or replace directories inside its target. Replace only "
        "the root link with a new directory:\n"
        f"Recovery command: unlink -- {root} && mkdir -- {root}\n"
        "Then re-run the same install command."
    )


def _refuse_replacement(dest: Path, reason: str, *, recovery: str) -> NoReturn:
    raise BridgeError(
        f"Refusing to replace {dest} with --force: {reason}. "
        "--force replaces only what it can prove is an install of this "
        "artifact (a link, an empty directory, or a marked copy), never an "
        f"unrelated path. {recovery}"
    )


def _plan_install(
    source: Path, dest: Path, *, mode: str, force: bool, skill_root: Path | None = None
) -> Path:
    """The path this install will write to, or a refusal raised.

    Both `plugin install` and the `skill install` pre-pass call this, on the
    same untouched disk, so the pre-pass cannot approve a destination the
    install then refuses: that disagreement used to leave a refused
    multi-destination `skill install` with the destinations it reached first
    already replaced (#766).

    The pure path rules come first and hold for a destination that does not
    exist yet (`_never_an_install_destination`). Without `--force` any existing
    destination is an error, naming what is there. With it, only a symlink
    (removed as a link, never recursed into), an empty directory, or a previous
    install of `source` that rmtree can empty may be replaced; a regular file
    under `--dest` is somebody else's and is refused instead of unlinked.
    """
    if not source.exists():
        raise BridgeError(f"Source directory is missing: {source}")
    requested_dest = dest
    # Only the skill installer supplies its exact root. An arbitrary ancestor
    # may hold settings or other data and is never an automatic recovery target.
    linked_root = skill_root if skill_root is not None and skill_root.is_symlink() else None
    linked_ancestor = any(parent.is_symlink() for parent in dest.parents)
    recovery = _install_recovery_advice(linked_root, linked_ancestor=linked_ancestor)
    dest = _install_path(dest)
    forbidden = _never_an_install_destination(dest, source)
    if forbidden is not None:
        raise BridgeError(
            f"Refusing to install into {dest}: {forbidden}. Choose a "
            "destination outside the bn installation and outside the tree "
            "being copied."
        )
    unusable = _unusable_parent_reason(dest)
    if unusable is not None:
        advice = f" {recovery}" if linked_ancestor else ""
        raise BridgeError(f"Cannot install into {dest}: {unusable}.{advice}")
    if not force:
        state = _existing_install_state(source, dest, mode=mode)
        if state is not None:
            try:
                _plan_install(
                    source, requested_dest, mode=mode, force=True, skill_root=skill_root
                )
            except BridgeError as exc:
                force_ready = False
                force_detail = f"--force preflight refuses: {exc}"
            else:
                force_ready = True
                force_detail = "--force preflight accepts this destination"
            raise ExistingDestinationRefused(
                f"Destination already exists: {dest} ({state[1]}).\n"
                f"{force_detail}\n{FORCE_NOTE}",
                force_ready=force_ready,
            )
        return dest
    reason = _force_refusal_reason(dest, source)
    if reason is not None:
        _refuse_replacement(dest, reason, recovery=recovery)
    if dest.is_dir() and not dest.is_symlink():
        try:
            blocker = _removal_blocker(dest)
        except OSError as exc:
            blocker = f"it could not be read ({exc})"
        if blocker is not None:
            raise BridgeError(
                f"Cannot replace {dest} with --force: {blocker}. "
                + (recovery if linked_ancestor else
                   "Fix the permissions, or move it aside by hand, and re-run.")
            )
    return dest


class _UninstallPlan(NamedTuple):
    """What an uninstall does at `path` (already `_install_path`'d): `remove`
    it, nothing because it is `absent`, or nothing because it is the install
    `source` itself. `identity` names the directory entry planned for removal
    -- `(parent st_dev, parent st_ino, name, entry st_dev, entry st_ino)` --
    so the removal can prove it still acts on the entry judged, and two
    spellings of one entry (a bind mount `_install_path` cannot see through)
    are one removal, while hard links in different directories stay two."""

    path: Path
    action: str
    identity: tuple[int, int, str, int, int] | None = None


def _plan_uninstall(source: Path, dest: Path) -> _UninstallPlan:
    """What an uninstall of `source` at `dest` does, or a refusal raised.

    The same ownership rules as a forced install: any symlink (this checkout's,
    an older one's, or dangling) is unlinked, never followed; an empty
    directory or a copy carrying this artifact's marker is removed; anything
    else may be somebody else's and is refused. Only `source.name` is
    consulted for the marker, so a source missing from this checkout is fine.
    The source's own location (reached through a linked root, or named
    directly) is never removed: left in place when it exists, as install
    reports it already installed, and absent when the checkout no longer ships
    it. Removal feasibility is part of the plan -- the entry's contents AND
    its parent -- so a refused run never starts removing. An entry that cannot
    be inspected (an unsearchable root) is refused, never taken as absent.
    """
    path = _install_path(dest)
    if _is_install_source(source, path):
        return _UninstallPlan(path, "source")
    if path == source.resolve():
        return _UninstallPlan(path, "absent")
    forbidden = _never_an_install_destination(path, source)
    if forbidden is not None:
        raise BridgeError(f"{path}: {forbidden}; never an install destination.")
    try:
        entry = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return _UninstallPlan(path, "absent")
    except OSError as exc:
        raise BridgeError(f"{path}: it could not be inspected ({exc}).") from None
    if not stat.S_ISLNK(entry.st_mode):
        reason = _force_refusal_reason(path, source)
        if reason is not None:
            raise BridgeError(
                f"{path}: {reason}. Only a link, an empty directory, or a "
                "marked copy is removed; move it aside by hand."
            )
        try:
            blocker = _removal_blocker(path)
        except OSError as exc:
            blocker = f"it could not be read ({exc})"
        if blocker is not None:
            raise BridgeError(f"{path}: {blocker}.")
    unusable = _unusable_parent_reason(path)
    if unusable is not None:
        raise BridgeError(f"{path}: {unusable}.")
    try:
        parent = path.parent.stat()
    except OSError as exc:
        raise BridgeError(f"{path}: its parent could not be inspected ({exc}).") from None
    return _UninstallPlan(
        path, "remove",
        (parent.st_dev, parent.st_ino, path.name, entry.st_dev, entry.st_ino),
    )


def _remove_planned(source: Path, dest: Path, planned: _UninstallPlan) -> None:
    """Remove `planned.path` only if a fresh plan still agrees: the same entry
    (same parent directory, name and inode) still proves ownership, and
    confirm it is gone afterwards. Narrows, but cannot close, the window
    between check and act."""
    if planned.action != "remove":
        raise ValueError(f"not a planned removal: {planned!r}")
    current = _plan_uninstall(source, dest)
    if current != planned:
        raise BridgeError(
            f"{planned.path}: it changed after it was checked; re-run the command."
        )
    _remove_install_destination(planned.path, verb="remove")
    if planned.path.exists() or planned.path.is_symlink():
        raise BridgeError(
            f"{planned.path}: something is still there after removal (it is no "
            "longer a link or a directory); re-run the command."
        )


def _plan_forced_installs(
    installs: list[tuple[Path, Path]], *, mode: str
) -> tuple[list[tuple[Path, Path]], list[dict[str, Any]]]:
    """The forced run's preflight, also used as a no-write dry run.

    Include every destination, even one a normal install skips as current:
    a forced run replaces current copies too, and may refuse their permissions.
    Filesystem races and errors during writing remain possible after preflight.
    """
    pending: list[tuple[Path, Path]] = []
    verdicts: list[dict[str, Any]] = []
    for source, dest in installs:
        planned: Path | None = None
        row: dict[str, Any] = {"destination": str(dest)}
        if _is_install_source(source, dest):
            row.update(allowed=True, detail="install source itself; no replacement needed")
        else:
            try:
                planned = _plan_install(
                    source, dest, mode=mode, force=True, skill_root=dest.parent
                )
            except BridgeError as exc:
                row.update(allowed=False, detail=str(exc))
            else:
                row.update(allowed=True, detail="passes --force preflight")
                if not any(queued == planned for _, queued in pending):
                    pending.append((source, planned))
        row["destination_id"] = str(planned if planned is not None else _install_path(dest))
        verdicts.append(row)
    return pending, verdicts


@command("skill", "install", help="Install the bundled agent skills", fmt="text",
         args=[
             arg("selection", nargs="?", choices=["projects"],
                 help="Install only the optional projects skill (Commercial/Ultimate)"),
             arg("--dest", type=Path, help="Custom install destination"),
             arg("--mode", choices=("symlink", "copy"), default="symlink"),
             arg("--force", action="store_true",
                 help="Replace links, empty directories, or marked copies "
                      "(discarding local edits in those copies)"),
         ])
def _skill_install(args: argparse.Namespace) -> int:
    skills_root = cli.skills_source_dir()
    if args.selection == "projects":
        source = skills_root / "bn-projects"
        if not source.is_dir() or not (source / "SKILL.md").is_file():
            raise BridgeError(
                f"Optional projects skill source is missing or invalid: {source} "
                "(expected SKILL.md)."
            )
        sources = [source]
    else:
        sources = [
            source for source in sorted(skills_root.iterdir())
            if source.name != "bn-projects"
        ]
    explicit_dest = args.dest is not None
    target_roots = [args.dest] if explicit_dest else _default_skill_install_roots()
    install_plan = []
    results = []
    for source in sources:
        if not source.is_dir() or not (source / "SKILL.md").exists():
            continue
        destinations = []
        for target_root in target_roots:
            dest = target_root / source.name
            install_plan.append((source, dest))
            destinations.append(str(dest))
        results.append(
            {
                "skill": source.name,
                "source": str(source),
                "destination": destinations[0],
                "destinations": destinations,
            }
        )

    forced_pending, force_plan = _plan_forced_installs(install_plan, mode=args.mode)
    pending_installs = []
    skipped_destinations = []
    not_updated_destinations = []
    if args.force:
        refusals = [row["detail"] for row in force_plan if not row["allowed"]]
        if refusals:
            raise BridgeError(
                "Forced install refused; no destinations changed:\n"
                + "\n".join(f"- {reason}" for reason in refusals)
            )
        pending_installs = forced_pending
        skipped_destinations = [
            str(dest) for source, dest in install_plan if _is_install_source(source, dest)
        ]
    else:
        for source, dest in install_plan:
            state = _existing_install_state(source, dest, mode=args.mode)
            if state is not None and state[0] == "up_to_date":
                skipped_destinations.append(str(dest))
                continue
            if state is not None:
                skipped_destinations.append(str(dest))
                not_updated_destinations.append(
                    {"destination": str(dest), "state": state[0], "detail": state[1]}
                )
                continue
            try:
                planned = _plan_install(
                    source, dest, mode=args.mode, force=False, skill_root=dest.parent
                )
            except BridgeError as exc:
                if not explicit_dest:
                    raise
                skipped_destinations.append(str(dest))
                not_updated_destinations.append(
                    {"destination": str(dest), "state": "blocked", "detail": str(exc)}
                )
                continue
            if not any(queued == planned for _, queued in pending_installs):
                pending_installs.append((source, planned))

    # An explicit destination collision is a refusal, not a partial install.
    # Gather every row first, then publish the complete dry run without writes.
    explicit_refusal = explicit_dest and bool(not_updated_destinations) and not args.force
    if explicit_refusal:
        pending_installs = []

    for source, dest in pending_installs:
        _install_tree(source, dest, mode=args.mode, force=args.force)
    if pending_installs:
        # Report a future forced run against the disk as it now stands, not
        # against destinations that this normal run just replaced/created.
        _, force_plan = _plan_forced_installs(install_plan, mode=args.mode)

    result = {
        # #620(b): report installed=false when every destination was skipped,
        # rather than always claiming success. skipped_destinations already
        # explains why.
        "installed": bool(pending_installs),
        "mode": args.mode,
        "installed_destinations": [str(dest) for _, dest in pending_installs],
        # Every destination left as it was; the ones that are not a current
        # install of this source are also in not_updated_destinations.
        "skipped_destinations": skipped_destinations,
        "not_updated_destinations": not_updated_destinations,
        "skills": results,
        "force_note": FORCE_NOTE,
        "force_plan": force_plan,
        "force_ready": all(row["allowed"] for row in force_plan),
        # A forced run has already acted on its preflight; the renderer must not
        # restate it as a pending dry run (#1035 install comment 1).
        "forced": bool(args.force),
        # #1035 install comment 2, narrowed under the split rule (#1043 review
        # 3): the refused run's arguments plus `--force`, never a claim about
        # which executable to run them with.
        "force_args": (
            _forced_install_args(args, "skill", "install")
            if not args.force and not_updated_destinations
            and all(row["allowed"] for row in force_plan)
            else None
        ),
    }
    if explicit_refusal:
        result.update(ok=False, error="Skill install refused; no destinations changed.")
        if args.format != "text":
            # Only an install refusal carries operation failure on its spill
            # envelope. Shared output envelopes describe file-write success.
            emission = cli.write_output_result(
                result, fmt=args.format, out_path=None, stem="skill-install"
            )
            if emission.spilled and emission.artifact is not None:
                emission.artifact.update(ok=False, error=result["error"])
                sys.stdout.write(cli.render_envelope(emission.artifact, args.format))
            else:
                sys.stdout.write(emission.rendered)
        print(_render_skill_install_text(result), file=sys.stderr, end="")
        return 2
    cli._emit_result(args, result, text_renderer=_render_skill_install_text, stem="skill-install")
    return 1 if not_updated_destinations else 0


@command("skill", "uninstall", help="Remove installed bn agent skills", fmt="text",
         args=[
             arg("selection", nargs="?", choices=["projects"],
                 help="Remove only the optional projects skill"),
             arg("--dest", type=Path, help="Custom install destination to remove from"),
         ])
def _skill_uninstall(args: argparse.Namespace) -> int:
    skills_root = cli.skills_source_dir()
    if args.selection == "projects":
        sources = [skills_root / "bn-projects"]
    else:
        sources = [
            source for source in sorted(skills_root.iterdir())
            if source.is_dir() and (source / "SKILL.md").exists()
        ]
    # Every known root, not only those whose agent home still exists: a home
    # removed after install must not hide a leftover link.
    roots = (
        [args.dest] if args.dest is not None
        else [cli.claude_skills_dir(), cli.codex_skills_dir(), cli.omp_skills_dir()]
    )
    refusals: list[str] = []
    removals: list[tuple[Path, Path, _UninstallPlan]] = []
    absent: list[str] = []
    install_sources: list[str] = []
    for source in sources:
        for root in roots:
            dest = root / source.name
            try:
                planned = _plan_uninstall(source, dest)
            except BridgeError as exc:
                refusals.append(str(exc))
                continue
            if planned.action == "remove":
                if not any(queued.identity == planned.identity for _, _, queued in removals):
                    removals.append((source, dest, planned))
                continue
            listed = install_sources if planned.action == "source" else absent
            if str(planned.path) not in listed:
                listed.append(str(planned.path))
    if refusals:
        raise BridgeError(
            "Skill uninstall refused; no destinations changed:\n"
            + "\n".join(f"- {reason}" for reason in refusals)
        )
    removed: list[str] = []
    for source, dest, planned in removals:
        try:
            _remove_planned(source, dest, planned)
        except BridgeError as exc:
            already = "".join(f"\n- {path}" for path in removed) or " none"
            raise BridgeError(
                f"Skill uninstall stopped: {exc}\nAlready removed:{already}"
            ) from None
        removed.append(str(planned.path))
    result = {
        "removed": bool(removed),
        "removed_destinations": removed,
        "absent_destinations": absent,
        "install_source_destinations": install_sources,
        "skills": [source.name for source in sources],
    }
    cli._emit_result(
        args, result, text_renderer=_render_skill_uninstall_text, stem="skill-uninstall"
    )
    return 0


def _forced_install_args(args: argparse.Namespace, *command: str) -> list[str]:
    """The refused run's own arguments plus `--force`, after the program name,
    for `skill install` or `plugin install` (#1058 item 10 shares it).

    Rebuilt from the parsed arguments: `--dest` keeps the caller's spelling (a
    relative path reruns from the same directory; normalising it could change
    which entry a `..` names), a value starting with `-` takes the `=` form so
    it cannot parse as an option, and `--out` keeps the requested receipt,
    already absolute. Deliberately NO program name: the executable decides
    which checkout's skills get installed, and which one ran (a PATH `bn`, a
    console script, `python -m bn`, a wrapper setting PYTHONPATH) is not
    something this process can prove -- three review rounds of provenance
    checks each printed a command that installed another checkout (#1043).
    The caller reruns its own invocation with these arguments."""
    argv = list(command)
    if getattr(args, "selection", None) is not None:
        argv.append(args.selection)
    if args.dest is not None:
        dest = str(args.dest)
        argv.extend([f"--dest={dest}"] if dest.startswith("-") else ["--dest", dest])
    if args.mode != "symlink":
        argv.extend(["--mode", args.mode])
    if args.format != "text":
        argv.extend(["--format", args.format])
    if getattr(args, "out", None) is not None:
        argv.extend(["--out", str(args.out)])
    argv.append("--force")
    return argv


def _default_skill_install_roots() -> list[Path]:
    roots = [cli.claude_skills_dir()]
    if cli.codex_home().is_dir():
        roots.append(cli.codex_skills_dir())
    if cli.omp_config_root().exists() or cli.omp_agent_dir().exists():
        roots.append(cli.omp_skills_dir())
    return roots


@command("session", "start",
         help="Start a new headless bridge session. BN_CACHE_DIR also scopes the "
              "instance registry and sticky session: a bridge started with it set is "
              "only visible to bn commands run with the same value",
         routes_instance=False,
         args=[
             arg("binaries", nargs="*", help="Binary file paths to preload"),
             arg("--instance-id", help="Use a specific instance ID (default: random)"),
             arg("--no-bndb", action="store_true",
                 help="Open the raw bytes: skip both an adjacent <binary>.bndb and a "
                      "database saved to the cache"),
             arg("--quick", "--no-analysis", action="store_true",
                 help="Preload without full analysis (fast); run `bn refresh` for full analysis. "
                      "Never restores a cached database; an adjacent <binary>.bndb is still "
                      "preferred unless --no-bndb"),
             arg("--detach", action="store_true", default=False,
                 help="Queue BNDB loading in the bridge and return immediately; "
                      "poll with `bn -i ID session status`"),
         ])
def _session_start(args: argparse.Namespace) -> int:
    if getattr(args, "_explicit_instance", False):
        selected = getattr(args, "instance", None)
        suffix = f" {selected}" if selected else " NAME"
        raise cli.BridgeError(
            "global -i/--instance selects an existing bridge and does not name "
            "a new `session start` instance. Use "
            f"`bn session start <binary> --instance-id{suffix}`."
        )
    binaries = getattr(args, "binaries", None) or []
    detached = bool(getattr(args, "detach", False))
    if detached and not binaries:
        raise BridgeError("session start --detach requires at least one binary path")
    instance_id = getattr(args, "instance_id", None)
    _resolve_timeout(None)
    instance = cli.spawn_instance(instance_id)
    project_roots, association_error = _associate_project_roots(
        instance.instance_id, [os.getcwd()]
    )

    prefer_bndb = not args.no_bndb
    quick = bool(getattr(args, "quick", False))
    # Each successful load also records this root, including detached completion.
    workdir = os.getcwd()
    loaded = []
    for binary in binaries:
        resolved = str(Path(binary).expanduser().resolve())
        try:
            notice = (
                contextlib.nullcontext() if detached
                else _still_loading_notice(resolved, _START_PROGRESS_INTERVAL)
            )
            with notice:
                resp = cli.send_request(
                    "load_binary_async" if detached else "load_binary",
                    params={
                        "path": resolved,
                        "prefer_bndb": prefer_bndb,
                        "quick": quick,
                        "workdir": workdir,
                    },
                    instance_id=instance.instance_id,
                )
            item = unwrap_result(
                resp, "load_binary_async" if detached else "load_binary")
            valid = (
                isinstance(item, dict)
                and (
                    (
                        detached
                        and isinstance(item.get("job_id"), str)
                        and item.get("state") in {"queued", "running"}
                    )
                    or (
                        not detached
                        and item.get("loaded") is True
                        and isinstance(item.get("targets"), list)
                        and bool(item["targets"])
                    )
                )
            )
            if not valid:
                loaded.append(
                    {
                        "path": resolved,
                        "error": (
                            "detached load was not queued"
                            if detached
                            else "load returned success without an open target"
                        ),
                    }
                )
            else:
                loaded.append(item)
        except BridgeError as exc:
            loaded.append({"path": resolved, "error": str(exc)})

    failures = [item for item in loaded if isinstance(item, dict) and item.get("error")]
    successes = [item for item in loaded if isinstance(item, dict) and not item.get("error")]

    result: dict[str, Any] = {
        "instance_id": instance.instance_id,
        "pid": instance.pid,
        "socket_path": str(instance.socket_path),
        "detached": detached,
    }
    source_dir = _instance_source_dir(instance)
    if source_dir is not None:
        result["source_dir"] = source_dir
    if loaded:
        result["loaded"] = loaded
    if project_roots:
        result["project_roots"] = project_roots
    if association_error is not None:
        result["project_association_error"] = association_error

    # If the caller asked to preload binaries but none loaded, the freshly spawned
    # bridge is an empty zombie the caller would have to hunt down and stop. Shut
    # it down here and report the outcome under `stopped` / `cleanup_errors`.
    if binaries and not successes:
        cleanup_errors: list[str] = []
        # One verified process pin for the whole TERM -> wait -> KILL escalation
        # (#694): the pid is pinned and its identity proven once, and both signals
        # go through that same pin, so cleanup can never terminate an unrelated
        # process that recycled this pid.
        with cli.BridgeProcessSignal(instance) as signaller:
            acknowledged = False
            try:
                cli.send_request("shutdown", instance_id=instance.instance_id)
                acknowledged = True
            except BridgeError as exc:
                cleanup_errors.append(f"shutdown request failed: {exc}")
                reason = signaller.send(signal.SIGTERM)
                if reason is not None:
                    cleanup_errors.append(f"SIGTERM not sent: {reason}")
            stopped = cli.wait_for_teardown(
                instance,
                timeout=(
                    _SHUTDOWN_TEARDOWN_TIMEOUT
                    if acknowledged else _SIGNAL_TEARDOWN_TIMEOUT
                ),
            )
            if not stopped and (not acknowledged or signaller.refusal is None):
                reason = signaller.send(signal.SIGKILL)
                if reason is not None:
                    cleanup_errors.append(f"SIGKILL not sent: {reason}")
                stopped = cli.wait_for_teardown(instance, timeout=2.0)
        result["stopped"] = stopped
        # #1096 A2: `spawn_instance` hands back the instance, not the `Popen`
        # it created, so once that handle is garbage collected nothing ever
        # calls waitpid on this bridge again -- if it exits HERE (the crash
        # this whole cleanup path exists for, or the shutdown/signal just
        # sent), it is a zombie for as long as this CLI process keeps
        # running. Best-effort and never blocking: a live bridge (a detached
        # one, or a signal this escalation could not deliver) answers
        # WNOHANG with nothing to reap and is left exactly as it was.
        cli.reap_if_exited(instance.pid)
        if cleanup_errors:
            result["cleanup_errors"] = cleanup_errors
        if not stopped:
            result["cleanup_error"] = (
                f"bridge instance {instance.instance_id} (pid {instance.pid}) "
                "timed out waiting for teardown; no clean stop was confirmed"
            )

    cli._emit_result(args, result, text_renderer=_render_session_start_text, stem="session-start")
    return 1 if failures or association_error else 0


def _positive_seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {text!r}") from None
    if not (value > 0 and value != float("inf")):
        raise argparse.ArgumentTypeError(f"must be a positive number of seconds: {text!r}")
    return value


@command(
    "session",
    "status",
    help="Poll detached binary load jobs",
    args=[
        arg("job_id", nargs="?", help="Optional detached load job ID"),
        arg("--wait", action="store_true",
            help="Block until the named job finishes; exit 0 when it loaded, 1 when it "
                 "failed or --timeout passed first"),
        arg("--timeout", dest="wait_timeout", type=_positive_seconds, default=None,
            help="With --wait: give up after this many seconds (default: no limit)"),
    ],
)
def _session_status(args: argparse.Namespace) -> int:
    instance_id = getattr(args, "instance", None)
    if not instance_id:
        raise BridgeError(
            "session status requires -i/--instance <id> from session start"
        )
    job_id = getattr(args, "job_id", None)
    wait = bool(getattr(args, "wait", False))
    timeout = getattr(args, "wait_timeout", None)
    if timeout is not None and not wait:
        raise BridgeError("session status: --timeout applies only with --wait")
    if wait and not job_id:
        raise BridgeError(
            "session status --wait needs a job id: the one `session start --detach` "
            "printed, or one listed by `session status` without --wait"
        )
    started = time.monotonic()
    intervals_reported = 0
    while True:
        response = cli.send_request(
            "load_status",
            params={"job_id": job_id},
            instance_id=instance_id,
        )
        result = unwrap_result(response, "load_status")
        if not isinstance(result, dict):
            raise BridgeError("malformed load_status response")
        # #1036 item 6: the bridge's own `terminal` verdict decides, never a
        # state string re-derived here.
        if not wait or result.get("terminal") is True:
            break
        elapsed = time.monotonic() - started
        if timeout is not None and elapsed >= timeout:
            result["waited"] = {"seconds": round(elapsed, 1), "timed_out": True}
            break
        # #1058 item 6: the same stderr line a foreground start prints, on the
        # same cadence -- a 54 s wait used to print nothing. Driven by elapsed
        # time, not by poll count, so a slow poll does not skew the cadence,
        # and nothing is printed when the wait ends inside the first interval.
        due = int(elapsed // _START_PROGRESS_INTERVAL)
        if due > intervals_reported:
            intervals_reported = due
            job = result.get("job")
            path = job.get("path") if isinstance(job, dict) else None
            # A printed command runs as printed: `session status` needs `-i`,
            # so the hint is the bridge's own `status_command` (the `poll:`
            # line), or the same command spelled with this call's instance.
            poll = result.get("status_command")
            if not isinstance(poll, str) or not poll:
                poll = (f"bn {cli.instance_option(instance_id)} session status "
                        f"{shlex.quote(str(job_id))}")
            print(_still_loading_line(
                path if isinstance(path, str) and path else f"job {job_id}", elapsed,
                f"`{poll}` (without --wait) returns at once"),
                file=sys.stderr, flush=True)
        pause = _STATUS_WAIT_INTERVAL
        if timeout is not None:
            pause = min(pause, max(timeout - elapsed, 0.0))
        time.sleep(pause)
    if wait and "waited" not in result:
        result["waited"] = {"seconds": round(time.monotonic() - started, 1),
                            "timed_out": False}
    cli._emit_result(
        args,
        result,
        text_renderer=_render_session_status_text,
        stem="session-status",
        instance=cli._answering_instance(response, instance_id),
    )
    if wait:
        return 0 if result.get("succeeded") is True else 1
    return 0


def _lifecycle_instance_id(verb: str, args: argparse.Namespace) -> str:
    """The instance a lifecycle command (`session stop`/`restart`) acts on.

    #456: accept the id positionally OR via -i/--instance (every other command
    is driven with -i/--instance, so `session stop -i <id>` is the natural
    cleanup shape). The positional wins when both are given. Presence, not
    truthiness (#690 r4): `bn session stop "$ID"` with $ID unset must error, not
    fall through to the sticky-pin-filled -i and shut down the PINNED bridge.

    #588: the final fallback must NOT pick up a sticky-pinned -i -- only a
    non-sticky args.instance (an explicit -i/--instance OR the BN_INSTANCE env
    default; see _instance_option/_apply_sticky_defaults in cli.py) may supply
    the target for a bare command. Otherwise target_id stays unset and the
    "requires an instance id" branch fires instead of silently acting on
    whatever instance the project happens to be pinned to.

    Every lifecycle verb refuses two DIFFERENT explicit ids (#1076, extended to
    `stop` by #1096 A1): `bn -i a session stop b` used to stop `b` without a
    word, silently preferring the positional over a different `-i` -- exactly
    the conflict `restart` already refused. Every pair of ids typed on the
    command line is compared; `BN_INSTANCE` is ambient, so the positional wins
    over it as it always has.
    """
    positional = getattr(args, "instance_id", None)
    alias = getattr(args, "instance_id_flag", None)
    flag = (
        getattr(args, "instance", None)
        if not getattr(args, "_sticky_instance", False)
        else None
    )
    target_id = (
        positional
        if positional is not None
        else alias
        if alias is not None
        else flag
    )
    if target_id is not None and not str(target_id).strip():
        raise BridgeError(
            f"session {verb}: instance id is empty; pass an id from `bn session list`"
        )
    if not target_id:
        raise BridgeError(
            f"session {verb} requires an instance id: `bn session {verb} <id>` "
            f"(or `bn session {verb} -i/--instance <id>`). See `bn session list`."
        )
    # What THIS invocation typed: the positional, `--instance-id`, and
    # `-i/--instance` only when it was on the command line (`main` records
    # that; a value that merely equals BN_INSTANCE is still explicit, and
    # BN_INSTANCE itself never is).
    explicit = [
        str(value) for value in (
            positional, alias,
            flag if getattr(args, "_explicit_instance", False) else None,
        ) if value is not None
    ]
    different = sorted(set(explicit))
    if len(different) > 1:
        raise BridgeError(
            f"session {verb}: two different instance ids were given, "
            f"{different[0]!r} and {different[1]!r}; pass one. See `bn session list`."
        )
    return str(target_id)


@command(
    "session",
    "stop",
    help="Stop a running bridge session",
    args=[
        arg(
            "instance_id",
            nargs="?",
            metavar="instance",
            help="Instance ID to stop (positional, or pass -i/--instance <id>)",
        ),
        arg(
            "--instance-id",
            dest="instance_id_flag",
            default=None,
            help="Instance ID to stop (alias for the positional or -i/--instance)",
        ),
        arg(
            "--discard-unsaved",
            action="store_true",
            help="Stop even when a target has committed-but-unsaved mutations (or the "
                 "bridge cannot say whether one has), discarding them",
        ),
    ],
)
def _session_stop(args: argparse.Namespace) -> int:
    target_id = _lifecycle_instance_id("stop", args)
    # Resolve the instance up front so we can confirm teardown by pid + files
    # after the shutdown, and SIGTERM it if the socket request fails.
    # Lifecycle lookup, not normal discovery: a bridge whose socket file is gone
    # is hidden from `session list` because nothing can be dispatched to it, but
    # that unreachable process is exactly the one this command must be able to
    # stop (#694).
    inst = cli.find_lifecycle_instance(target_id)
    _require_headless_lifecycle(inst)
    # Refuse to discard committed-but-unsaved work (M-01): `bn close` discloses
    # a discard, so a stop that silently threw the same edits away was the one
    # path that lost them without a word. A bridge that cannot be REACHED is
    # stopped as before -- that process is exactly what #694 is for -- but a
    # live bridge that does not ANSWER refuses without --discard-unsaved: the
    # probe takes the read lock a write op holds while `shutdown` takes none,
    # so "no answer" is the busy bridge, not the dead one.
    discard = bool(getattr(args, "discard_unsaved", False))
    discarded: list[dict[str, Any]] = []
    if inst is not None:
        rows, listing_failure = _lifecycle_target_listing(
            "stop", target_id, inst, discard=discard
        )
        if listing_failure is not None and discard:
            print(
                f"warning: could not verify whether instance {target_id} has "
                f"unsaved changes ({listing_failure}); stopping anyway "
                "(--discard-unsaved)",
                file=sys.stderr,
            )
        discarded = _unsaved_targets_or_refuse("stop", target_id, rows, discard=discard)
    # One verified pin for the whole escalation, opened BEFORE the graceful
    # shutdown so the process this command may later signal is pinned throughout
    # (#694): the pid cannot be recycled while pinned, and both SIGTERM and
    # SIGKILL address that same proven process.
    signaller = cli.BridgeProcessSignal(inst) if inst is not None else None
    try:
        try:
            cli.send_request("shutdown", instance_id=target_id)
            method = "shutdown"
        except BridgeError:
            # Fallback: signal the pinned process directly.
            if inst is None or signaller is None:
                raise BridgeError(cli.instance_not_found_message(
                    target_id, "See `bn session list`.")) from None
            reason = signaller.send(signal.SIGTERM)
            if reason is not None:
                print(f"error: {reason}", file=sys.stderr)
                return 1
            method = "sigterm"

        result: dict[str, Any] = {"instance_id": target_id, "stopped": True}
        if method == "sigterm":
            result["method"] = method

        # Block until the socket/registry are gone and the process has exited, so a
        # follow-on `bn session start --instance-id <same>` can't race the dying
        # instance and fail as a duplicate (#92 Problem B). Escalate to SIGKILL if
        # graceful teardown stalls, and report failure if it never converges.
        if inst is not None and signaller is not None:
            teardown_timeout = (
                _SHUTDOWN_TEARDOWN_TIMEOUT
                if method == "shutdown" else _SIGNAL_TEARDOWN_TIMEOUT
            )
            if not cli.wait_for_teardown(inst, timeout=teardown_timeout):
                # An acknowledged shutdown without a verified pin is just a
                # timeout, not a reason to attempt an unsafe signal.
                reason = None
                converged = False
                if signaller.refusal is None:
                    reason = signaller.send(signal.SIGKILL)
                    if reason is None:
                        converged = cli.wait_for_teardown(inst, timeout=2.0)
                if not converged:
                    result["stopped"] = False
                    detail = f" {reason}." if reason is not None else ""
                    result["error"] = (
                        f"timed out waiting for bridge instance {target_id} "
                        f"(pid {inst.pid}) to fully tear down; "
                        f"registry/socket may be stale.{detail}"
                    )
                    cli._emit_result(args, result, text_renderer=_render_session_stop_text, stem="session-stop")
                    return 1
                result["method"] = "sigkill"

        # Attached here, not with the `stopped: true` default above: the
        # non-converged branch reports a process that is still alive, and a
        # `[unsaved changes discarded]` row under it would claim a discard the
        # stop did not complete (#925 review).
        if discarded:
            result["discarded_unsaved"] = discarded
        cli._emit_result(args, result, text_renderer=_render_session_stop_text, stem="session-stop")
        return 0
    finally:
        if signaller is not None:
            signaller.close()


def _require_distinct_reload_paths(
    instance_id: str, reload_targets: list[tuple[dict[str, Any], str]]
) -> None:
    """The bridge reuses an open view by resolved path, even for explicit loads."""
    if len(reload_targets) < 2:
        return
    by_path: dict[Path, list[dict[str, Any]]] = {}
    for row, path in reload_targets:
        by_path.setdefault(Path(path).expanduser().resolve(), []).append(row)

    conflicts = []
    for resolved, targets in by_path.items():
        if len(targets) < 2:
            continue
        conflicts.append(f"  {shlex.quote(str(resolved))}:")
        for row in targets:
            selector = row.get("selector") or row.get("target_id") or row["filename"]
            conflicts.append(f"    {target_option(selector)}  {shlex.quote(row['filename'])}")
    if conflicts:
        raise BridgeError("\n".join([
            f"session restart: instance {instance_id} has targets that would reload "
            "as one view of the same file; no shutdown was sent.",
            *conflicts,
            "Preserve any edits separately, then close all but one target per file and retry.",
        ]))


@command("session", "restart", help="Stop a bridge session and respawn it (same id), reloading its targets",
         args=[
             arg(
                 "instance_id",
                 nargs="?",
                 metavar="instance",
                 help="Instance ID to restart (positional, or pass -i/--instance <id>)",
             ),
             arg(
                 "--instance-id",
                 dest="instance_id_flag",
                 default=None,
                 help="Instance ID to restart (alias for the positional or -i/--instance)",
             ),
             arg(
                 "--discard-unsaved",
                 action="store_true",
                 help="Restart even when a target has committed-but-unsaved mutations (or "
                      "the bridge cannot say whether one has), discarding them (the "
                      "reload starts from the file on disk)",
             ),
         ])
def _session_restart(args: argparse.Namespace) -> int:
    """Cleanly reload a live session running stale code (#161): capture its open
    targets, stop the process, respawn under the same instance id, and reload the
    same binaries -- so the new bridge serves current code without the caller
    hunting for the right paths."""
    target_id = _lifecycle_instance_id("restart", args)
    # Lifecycle lookup (#694): a socket-less bridge is hidden from normal
    # discovery, but restarting it is a legitimate way to recover it.
    inst = cli.find_lifecycle_instance(target_id)
    _require_headless_lifecycle(inst)
    if inst is None:
        raise BridgeError(
            cli.instance_not_found_message(target_id, "See `bn session list`.")
        )
    resolved_id = inst.instance_id

    # Capture loaded targets (+ their analysis state) BEFORE tearing down. One
    # listing serves two readers: the reload below and the unsaved guard. The
    # guard is a SAFETY count, so like `session list`'s probe it asks for a
    # strict walk rather than trusting a snapshot the bridge knows is lossy --
    # and a strict walk the bridge REFUSES is honoured as a refusal here: a
    # live bridge that cannot enumerate its tabs may hold unsaved work in the
    # tab it could not walk, so without --discard-unsaved the restart does not
    # proceed (#925 review). An unreachable bridge still restarts, with nothing
    # to reload -- recovering it is what #694 is for, not a loss.
    discard = bool(getattr(args, "discard_unsaved", False))
    rows, reload_capture_error = _lifecycle_target_listing(
        "restart", target_id, inst, discard=discard
    )
    reload_capture_failed = reload_capture_error is not None
    if reload_capture_failed:
        # #620(a): don't silently drop the target-enumeration failure -- the
        # restart still proceeds (with no targets to reload), but the caller
        # needs to know why nothing came back. Recorded in the structured
        # result (not just stderr) so `loaded == []` at rc 0 means only "list
        # succeeded with zero rows", matching _associate_project_roots's
        # project_association_error pattern below.
        print(
            f"warning: could not list open targets before restarting {target_id}: "
            f"{reload_capture_error}",
            file=sys.stderr,
        )
    # Project targets replay by (project path, file id), never by filename. A
    # project target's `filename` is an opaque blob inside the `.bnpr`; loading
    # it by path reopens it WITHOUT project linkage (bv.project_file is None),
    # so those rows are excluded from the plain reload list below.
    project_meta = inst.meta.get("project") if isinstance(inst.meta, dict) else None
    project_path = (
        project_meta.get("path") if isinstance(project_meta, dict) else None
    )
    project_rows: list[dict[str, Any]] = []
    if isinstance(project_path, str) and project_path:
        raw_rows = inst.meta.get("project_targets")
        project_rows = [
            r for r in (raw_rows if isinstance(raw_rows, list) else [])
            if isinstance(r, dict) and r.get("project_file_id")
        ]
    project_target_ids = {r.get("target_id") for r in project_rows}
    quick_by_target_id = {
        t.get("target_id"): t.get("analysis_state") == "quick" for t in rows
    }
    project_reloads: list[dict[str, Any]] = [
        {
            "project_file_id": str(r["project_file_id"]),
            "project_path": r.get("project_path") or "",
            "quick": quick_by_target_id.get(r.get("target_id"), False),
        }
        for r in project_rows
    ]
    # A save restores the raw filename but leaves the analysis in the recorded
    # database (#753). Check the exact paths we will send, not the filenames:
    # that database may itself be open as a separate view (#1155).
    reload_targets = [
        (t, t.get("database_path") or t["filename"])
        for t in rows
        if t.get("filename")
        and not t.get("project_file_id")
        and t.get("target_id") not in project_target_ids
    ]

    # Refuse to discard committed-but-unsaved work (M-01) BEFORE the old
    # process is stopped: the reload below reopens each target from disk, so
    # anything not saved is gone.
    discarded = _unsaved_targets_or_refuse("restart", target_id, rows, discard=discard)
    _require_distinct_reload_paths(target_id, reload_targets)

    # Preserve private project associations across the same-id restart. Reloads
    # below deliberately carry no caller cwd, so restarting elsewhere cannot
    # associate an unrelated project.
    # #1076: the new bridge starts with the BN_* settings the OLD one ran under
    # (its registry records what it saw), and the caller's own BN_* exports win
    # over them. Without this a restart from another shell or agent silently
    # dropped BN_ROOTFS_MAX_WORK and friends and the refusal they fixed came
    # back. Decided HERE, before anything is stopped: the record comes from a
    # file, and whatever is wrong with it must surface while the old bridge is
    # still running, never between its teardown and the spawn. A malformed
    # record is no record (`validated_record`).
    meta = inst.meta if isinstance(inst.meta, dict) else {}
    env, env_report = cli.restart_environment(
        cli.validated_record(meta.get("env")), os.environ, meta.get("env_withheld") or (),
    )

    inherited_roots: list[str] = []
    if isinstance(inst.meta, dict):
        roots = inst.meta.get("project_roots")
        if isinstance(roots, list):
            inherited_roots = [root for root in roots if isinstance(root, str)]

    # Stop the old process: graceful shutdown, then SIGTERM/SIGKILL escalation,
    # blocking until the socket/registry are gone so the respawn can reuse the id.
    # Both signals are gated on durable process identity: a restart must never
    # terminate an unrelated process that recycled the recorded pid (#694).
    with cli.BridgeProcessSignal(inst) as signaller:
        acknowledged = False
        try:
            cli.send_request("shutdown", instance_id=resolved_id)
            acknowledged = True
        except BridgeError:
            _require_signal_delivered(signaller.send(signal.SIGTERM), target_id)
        teardown_timeout = (
            _SHUTDOWN_TEARDOWN_TIMEOUT
            if acknowledged else _SIGNAL_TEARDOWN_TIMEOUT
        )
        if not cli.wait_for_teardown(inst, timeout=teardown_timeout):
            converged = False
            if signaller.refusal is None:
                _require_signal_delivered(signaller.send(signal.SIGKILL), target_id)
                converged = cli.wait_for_teardown(inst, timeout=2.0)
            if not converged:
                raise BridgeError(
                    f"timed out waiting for bridge instance {target_id} "
                    f"(pid {inst.pid}) to tear down; cannot restart cleanly. "
                    "Stop it manually and re-spawn."
                )

    instance = cli.spawn_instance(resolved_id, env=env)
    # Never re-apply the sidecar preference: it would also substitute a
    # sibling for a deliberately raw, never-saved view (#753).
    reloaded: list[Any] = []
    for t, attempted in reload_targets:
        try:
            r = cli.send_request(
                "load_binary",
                params={
                    "path": attempted,
                    "prefer_bndb": False,
                    "quick": t.get("analysis_state") == "quick",
                },
                instance_id=instance.instance_id,
            )
            reloaded.append(unwrap_result(r, "load_binary"))
        except BridgeError as exc:
            # Name the path actually attempted, not the target's filename: when a
            # saved target's database is what failed to reopen, "could not load
            # <raw file>" points at a file that was never tried and hides the
            # missing database (#857 review round 2).
            entry = {"path": t["filename"], "error": str(exc)}
            if attempted != t["filename"]:
                entry["attempted_path"] = attempted
            reloaded.append(entry)

    # Restore project ownership even when every project tab was closed, then
    # reopen project targets by exact file id. `prefer_bndb` stays off because
    # the id already names the file. A failed project reopen is a partial
    # restart (rc 1) even when there are no target reloads to report.
    project_result: dict[str, Any] | None = None
    if isinstance(project_path, str) and project_path:
        project_result = {"path": project_path, "opened": False}
        try:
            r = cli.send_request(
                "project_open",
                params={"path": project_path},
                instance_id=instance.instance_id,
            )
            unwrap_result(r, "project_open")
            project_result["opened"] = True
        except BridgeError as exc:
            project_result["error"] = str(exc)
            for t in project_reloads:
                reloaded.append({
                    "path": t["project_path"] or t["project_file_id"],
                    "project_file_id": t["project_file_id"],
                    "error": f"project not reopened: {exc}",
                })
            project_reloads = []
    for t in project_reloads:
        try:
            r = cli.send_request(
                "project_load",
                params={
                    "selector": t["project_file_id"],
                    "prefer_bndb": False,
                    "quick": t["quick"],
                },
                instance_id=instance.instance_id,
            )
            loaded = unwrap_result(r, "project_load")
            # The target is open even if its import bindings could not be restored.
            if _project_load_link_failed(loaded):
                loaded["auto_link_failed"] = True
            reloaded.append(loaded)
        except BridgeError as exc:
            reloaded.append({
                "path": t["project_path"] or t["project_file_id"],
                "project_file_id": t["project_file_id"],
                "error": str(exc),
            })

    project_roots, association_error = _associate_project_roots(
        instance.instance_id, inherited_roots
    )

    reload_failed = any(
        isinstance(x, dict) and (x.get("error") or x.get("auto_link_failed"))
        for x in reloaded
    )
    result: dict[str, Any] = {
        "instance_id": instance.instance_id,
        "pid": instance.pid,
        "socket_path": str(instance.socket_path),
        "restarted": True,
        # Rendered by the session-start text renderer under "loaded".
        "loaded": reloaded,
    }
    if project_result is not None:
        result["project"] = project_result
    if project_roots:
        result["project_roots"] = project_roots
    if association_error is not None:
        result["project_association_error"] = association_error
    if reload_capture_failed:
        result["reload_capture_failed"] = True
        result["reload_capture_error"] = reload_capture_error
    if discarded:
        result["discarded_unsaved"] = discarded
    result["env"] = env_report
    cli._emit_result(args, result, text_renderer=_render_session_start_text, stem="session-restart")
    project_reopen_failed = project_result is not None and not project_result["opened"]
    return 1 if reload_failed or project_reopen_failed or association_error or reload_capture_failed else 0


def _project_load_link_failed(result: Any) -> bool:
    if not isinstance(result, dict):
        raise BridgeError("malformed project_load result: expected an object")
    link = result.get("link")
    if link is None:
        return False
    if not isinstance(link, dict):
        raise BridgeError("malformed project_load result: expected an object for link")
    status, success = link.get("status"), link.get("success")
    if project_auto_link_failed(status, success):
        return True
    if status is not None and not isinstance(status, str):
        raise BridgeError("malformed project_load result: expected a string for link.status")
    if success is not None and not (isinstance(success, int) and success in (0, 1)):
        raise BridgeError("malformed project_load result: expected a boolean for link.success")
    return False


def _require_headless_lifecycle(inst: Any) -> None:
    # The legacy default registry has no instance ID. New registries also
    # declare GUI ownership explicitly, including named embedded bridges.
    if inst is not None and (
        inst.instance_id is None
        or (isinstance(inst.meta, dict) and inst.meta.get("gui") is True)
    ):
        raise BridgeError(
            "session stop/restart is only supported for headless sessions; "
            "use the GUI Restart Bridge command or close Binary Ninja. "
            "No shutdown request or process signal was sent."
        )


def _require_signal_delivered(reason: str | None, target_id: str) -> None:
    """Raise when a teardown signal was not delivered to the verified process.

    The registry pid is not an identity on its own: a crashed bridge's pid can be
    recycled, and SIGTERM/SIGKILL would then kill an unrelated process. The
    signaller pins and verifies the process, so *reason* being set means nothing
    was sent -- abort the restart loudly rather than respawn over a live bridge
    (#694).
    """
    if reason is not None:
        raise BridgeError(
            f"{reason}. Bridge instance {target_id} was left as it is; stop it "
            "manually, then run `bn session start`."
        )


def _lifecycle_target_listing(
    verb: str, instance_id: str, inst: Any, *, discard: bool
) -> tuple[list[dict[str, Any]], str | None]:
    """Strict `list_targets` of *inst* for `session stop`/`restart`.

    Returns `(rows, failure)`: the bridge's rows and `None` when it answered,
    else `[]` and why there is no listing. "Could not reach" and "reached but
    could not answer" are kept apart, because a safety check must treat them
    oppositely (#925 review):

    - A `BridgeUnreachableError` -- stopped, gone, resolved for lifecycle
      commands only, nothing accepting at its socket -- holds nothing this
      guard could ask about, and stopping THAT process is exactly what #694
      is for. The caller proceeds, with the reason.
    - Anything else from a LIVE process -- the probe timing out behind the
      bridge's write lock (`list_targets` takes the read lock; `shutdown`
      takes none, so the stop itself would still have gone through), a GUI
      walk the bridge refused as lossy, a malformed or ledger-less listing --
      is "cannot verify", never "nothing to lose". Without `--discard-unsaved`
      the command refuses and sends no shutdown; with it the caller proceeds,
      with the reason, which is the consent the flag spells out.

    The probe has its own budget (`_UNSAVED_PROBE_TIMEOUT`, applied
    `resolved=True` exactly like `session list`'s sweep): inheriting
    `BN_REQUEST_TIMEOUT` made `session stop` wait out a ten-minute default --
    or forever under `off` -- behind whatever the bridge was doing before it
    could refuse, where the pre-guard stop answered in two seconds.
    """
    try:
        rows = unwrap_result(
            cli._send_request_to_instance(
                inst,
                "list_targets",
                params={"strict": True},
                target=None,
                timeout=_UNSAVED_PROBE_TIMEOUT,
                resolved=True,
                idle_probe=True,
            ),
            "list_targets",
        )
    except BridgeUnreachableError as exc:
        return [], (str(exc).splitlines() or [type(exc).__name__])[0]
    except (BridgeError, OSError) as exc:
        failure = (str(exc).splitlines() or [""])[0] or type(exc).__name__
        _refuse_unverified_unsaved_state(verb, instance_id, failure, discard=discard)
        return [], failure
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        failure = "the bridge returned a malformed target listing"
        _refuse_unverified_unsaved_state(verb, instance_id, failure, discard=discard)
        return [], failure
    if any("unsaved" not in row for row in rows):
        failure = "this bridge does not report per-target unsaved state"
        _refuse_unverified_unsaved_state(verb, instance_id, failure, discard=discard)
        return [], failure
    return rows, None


def _refuse_unverified_unsaved_state(
    verb: str, instance_id: str, failure: str, *, discard: bool
) -> None:
    """Refuse a lifecycle verb whose unsaved probe a live bridge did not answer,
    unless `--discard-unsaved` consented to the loss that may follow."""
    if discard:
        return
    raise BridgeError(
        f"session {verb}: cannot verify whether instance {instance_id} has "
        f"unsaved changes ({failure}); no shutdown was sent.\n"
        f"Retry once `bn {instance_option(str(instance_id))} target list` answers, "
        f"or pass --discard-unsaved to {verb} anyway and discard any unsaved changes."
    )


def _unsaved_targets_or_refuse(
    verb: str, instance_id: str, rows: list[Any], *, discard: bool
) -> list[dict[str, Any]]:
    """The `discarded_unsaved` entries for *rows*, or a refusal (M-01).

    `list_targets` rows carry the bridge's committed-but-unsaved ledger as
    `unsaved`. A `session stop`/`restart` that proceeded past it threw those
    edits away without a word, while `bn close` of the same target prints
    `[unsaved changes discarded]`. Without `--discard-unsaved` the command now
    refuses and names each target by its copy-paste `-t` selector plus the
    exact `save` that persists it; with the flag it proceeds and the caller
    gets the same disclosure `close` prints.

    Each entry carries `selector` and `path`, not `target_id`: the entries
    describe targets the command then tears down, so the `pid:view:session` id
    would name a dead target -- after a restart, one whose reloaded successor
    has a new id -- and a reader pasting it gets "no such target".
    """
    unsaved = [
        {"selector": row.get("selector"), "path": row.get("filename")}
        for row in rows
        if isinstance(row, dict) and row.get("unsaved") is True
    ]
    if not unsaved or discard:
        return unsaved
    noun = "target" if len(unsaved) == 1 else "targets"
    lines = [
        f"session {verb}: instance {instance_id} has {len(unsaved)} {noun} with "
        f"unsaved changes; a {verb} would discard them."
    ]
    lines.extend(
        f"  {target_option(str(entry['selector'] or ''))}  {shlex.quote(str(entry['path'] or ''))}"
        for entry in unsaved
    )
    lines.append("Save first:")
    # `--target=`/`--instance=` for a value starting with `-`, which a bare
    # `-t`/`-i` would read as the next option (#1033 item 5).
    lines.extend(
        f"  bn {instance_option(str(instance_id))} "
        f"{target_option(str(entry['selector'] or ''))} save"
        for entry in unsaved
    )
    lines.append(f"Or pass --discard-unsaved to {verb} anyway and discard them.")
    raise BridgeError("\n".join(lines))


def _associate_project_roots(
    instance_id: str | None,
    roots: list[str],
) -> tuple[list[str], str | None]:
    """Associate project roots on a bridge instance.

    Shared by `session start` (associating the caller's cwd on a fresh
    bridge) and `session restart` (restoring roots inherited from the old
    process). Returns ``(associated_roots, error)``: `associated_roots` is
    always a list (possibly empty), and `error` is set only when the
    association request itself failed or the bridge replied with something
    malformed. Skipped roots and request errors are warned to stderr so the
    reason stays visible even when stdout is redirected or the caller only
    checks the exit code.
    """
    if not roots:
        return [], None
    try:
        response = cli.send_request(
            "associate_project_roots",
            params={"roots": roots},
            instance_id=instance_id,
        )
        result = unwrap_result(response, "associate_project_roots")
    except BridgeError as exc:
        error = str(exc)
        print(f"warning: project association failed: {error}", file=sys.stderr)
        return [], error
    if not isinstance(result, dict):
        error = "bridge returned a malformed project association reply"
        print(f"warning: {error}", file=sys.stderr)
        return [], error
    for entry in result.get("skipped") or []:
        if isinstance(entry, dict):
            print(
                f"warning: project association {entry.get('path')} was skipped "
                f"({entry.get('reason')})",
                file=sys.stderr,
            )
    associated = result.get("associated")
    return (associated if isinstance(associated, list) else []), None


def _rss_mb(pid: int) -> float | None:
    """Read resident set size in MB from /proc/<pid>/status."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


def _running_instances_result(selector_filter: str | None = None) -> dict[str, Any]:
    """Snapshot running bridge instances, optionally selecting one."""
    instances = cli.list_instances()
    sticky_id = cli.session_state.read().get("instance_id")
    entries = []
    total_rss = 0.0
    for inst in instances:
        rss = _rss_mb(inst.pid)
        selector = cli.instance_selector(inst)
        if selector_filter and selector_filter not in {
            inst.instance_id,
            selector,
        }:
            continue
        entry: dict[str, Any] = {
            "selector": selector,
            "instance_id": inst.instance_id,
            "pid": inst.pid,
            "socket_path": str(inst.socket_path),
            "started_at": inst.started_at,
            "rss_mb": round(rss, 1) if rss is not None else None,
        }
        # #80: the registry now records each instance's open binaries, so list them
        # here without an N-instance `target list` round-trip. Absent (older bridge
        # or nothing open) -> omit, so the entry stays clean.
        binaries = inst.meta.get("binaries") if isinstance(inst.meta, dict) else None
        if binaries:
            entry["binaries"] = list(binaries)
        project_roots = (
            inst.meta.get("project_roots") if isinstance(inst.meta, dict) else None
        )
        if (
            isinstance(project_roots, list)
            and project_roots
            and all(isinstance(root, str) for root in project_roots)
        ):
            entry["project_roots"] = list(project_roots)
        # The project this bridge owns, when its registry publishes one.
        project = inst.meta.get("project") if isinstance(inst.meta, dict) else None
        if isinstance(project, dict) and project.get("path"):
            entry["project"] = dict(project)
        if sticky_id and (inst.instance_id == sticky_id or selector == sticky_id):
            entry["sticky"] = True
        source_dir = _instance_source_dir(inst)
        if source_dir is not None:
            entry["source_dir"] = source_dir
        entries.append(entry)
        if rss is not None:
            total_rss += rss
    # {kind, items} envelope for cross-command consistency with the rest of the
    # CLI's collection reads (#358); total_rss_mb stays as an extra field.
    return {"kind": "instances", "items": entries, "total_rss_mb": round(total_rss, 1)}


#: Budget for the `session list` unsaved-target probe, ONE deadline for the
#: whole command rather than one per instance. Short on purpose: a fleet triage
#: must not block on a wedged bridge, and an unanswered instance is reported as
#: unknown rather than as zero unsaved work.
#:
#: Applied with `resolved=True` so `BN_REQUEST_TIMEOUT` cannot widen it -- that
#: variable exists to give a long LOAD more room (and `none`/`off`/`0` disables
#: the deadline entirely), and a triage read that inherits it is exactly the
#: command a hung bridge takes hostage.
#:
#: Shared, not per instance and not per WAVE: the probes fan out `_PROBE_FAN`
#: at a time, so a per-probe budget made the listing cost
#: `ceil(n / _PROBE_FAN)` budgets -- 10s for the fourteen-bridge fleet in #733
#: and 125s for 200 -- and a Ctrl-C waited out the whole of it, because the
#: pool joins on exit. Each worker gets the REMAINING slice; a bridge the
#: deadline never reached is disclosed as unknown by name. Healthy bridges
#: answer in milliseconds, so this costs a real fleet nothing.
_UNSAVED_PROBE_TIMEOUT = 5.0

#: Concurrency cap for the probe, matching the survey planner's `min(8, n)`.
_PROBE_FAN = 8


def _probe_one_instance(entry: dict[str, Any], deadline: float) -> None:
    """Annotate ONE session row with its unsaved-target count, or with why not.

    `strict=True`, because this is a SAFETY count. `list_targets` runs the
    bridge's `TargetManager.refresh()`, whose non-strict view walk silently
    omits a tab when a UI query raises -- and a count read off that snapshot is
    a definitive "nothing would be discarded" about work the reader cannot see.
    Strict makes the bridge refuse the lossy snapshot instead, which arrives
    here as a transport error and is disclosed as unknown (#733 F1 review). The
    bridge no longer prunes its unsaved ledger off an incomplete walk either,
    so the state survives the failure rather than being erased by this read.

    The refresh itself is id minting plus the #713 prune of markers for views
    that are no longer open -- idempotent bookkeeping over the current open
    set, but a WRITE to it, newly reached by a triage command, so it is stated
    here.
    """
    # The legacy GUI pair registers no instance id, and its selector
    # (`default`) is what `choose_instance` matches on
    # (`instance_selector(inst) == instance_id`), so keying on `instance_id`
    # alone reported every GUI bridge as unknown without even asking it.
    selector = entry.get("instance_id") or entry.get("selector")
    if not isinstance(selector, str) or not selector:
        entry["unsaved_targets_unavailable"] = "the registry names no instance id"
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        # Disclosed by name, never counted as zero: the point of this field is
        # that "0 unsaved" means "nothing would be discarded".
        entry["unsaved_targets_unavailable"] = (
            "the probe budget expired before this bridge was reached"
        )
        return
    try:
        rows = unwrap_result(
            cli.send_request(
                "list_targets",
                params={"strict": True},
                instance_id=selector,
                timeout=remaining,
                resolved=True,
                # #756: `session list`'s safety probe runs against every live
                # instance on the host, so stamping it let one agent's listing
                # keep another agent's orphaned bridge alive past its interval.
                idle_probe=True,
            ),
            "list_targets",
        )
    except (BridgeError, OSError) as exc:
        # `BridgeError` is the declared surface -- `validate_instance_id`
        # translates the id-grammar `ValueError` into one and the socket
        # layer raises it for every transport failure -- and `OSError` is
        # belt: a listing must degrade to "unknown" rather than turn into a
        # traceback. First line, capped: a transport error can be a
        # multi-line "Multiple instances..." listing or a long "Start one
        # with: ..." hint, and this goes into a one-line-per-instance view.
        #
        # `or` twice, because an exception CAN have an empty message: a bare
        # `TimeoutError()` made `splitlines()[0]` an IndexError that escaped
        # the caught set and turned the whole listing into a traceback, and an
        # empty reason string renders as neither a count nor an `unknown`.
        reason = (str(exc).splitlines() or [""])[0][:120]
        entry["unsaved_targets_unavailable"] = reason or type(exc).__name__
        return
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        entry["unsaved_targets_unavailable"] = (
            "the bridge returned a malformed target listing"
        )
        return
    if any("unsaved" not in row for row in rows):
        entry["unsaved_targets_unavailable"] = (
            "this bridge does not report per-target unsaved state"
        )
        return
    entry["unsaved_targets"] = sum(1 for row in rows if row.get("unsaved") is True)


def _probe_unsaved_targets(snapshot: dict[str, Any]) -> None:
    """Annotate each session row with a LIVE count of unsaved targets (#733 F1).

    Registry meta is written on load/close only, so it cannot answer this; the
    ledger lives in the bridge. Each row gets `unsaved_targets` (an int) or
    `unsaved_targets_unavailable` (why not) -- never a fabricated 0, which reads
    as "nothing would be discarded" and is the decision this probe exists for.

    Concurrent, under ONE deadline for the whole sweep (`_UNSAVED_PROBE_TIMEOUT`),
    so the listing's worst case is that budget rather than one per bridge or one
    per wave of `_PROBE_FAN`. Each worker writes only into its own row dict, so
    the snapshot's order is the registry's regardless of completion order.
    """
    entries = [entry for entry in (snapshot.get("items") or [])
               if isinstance(entry, dict)]
    if not entries:
        return
    deadline = time.monotonic() + _UNSAVED_PROBE_TIMEOUT
    if len(entries) == 1:
        _probe_one_instance(entries[0], deadline)
        return
    with ThreadPoolExecutor(max_workers=min(_PROBE_FAN, len(entries))) as pool:
        list(pool.map(lambda entry: _probe_one_instance(entry, deadline), entries))


@command("session", "list",
         help="List running bridge sessions (from $BN_CACHE_DIR/instances when "
              "BN_CACHE_DIR is set: BN_CACHE_DIR also scopes the instance registry "
              "and sticky session)")
def _session_list(args: argparse.Namespace) -> int:
    # An explicit `-i ''` is an empty SELECTOR, not "no selector": the filter in
    # _running_instances_result is truthiness-based, so an empty string silently
    # disabled it and listed every session -- the opposite of what an explicit
    # selector asks for, and the same trap `bn session stop ""` already refuses
    # (#694). Rejected here through the shared guard so the message matches every
    # other command's.
    cli._require_nonempty_instance(args)
    selector_filter = (
        getattr(args, "instance", None)
        if getattr(args, "_explicit_instance", False)
        else None
    )
    result: Any = _running_instances_result(selector_filter)
    # #996: an explicit -i that matches nothing is the "lost BN_CACHE_DIR"
    # case -- say where the id IS registered rather than "(no sessions)".
    if selector_filter and not result.get("items"):
        raise BridgeError(cli.instance_not_found_message(
            selector_filter, "Run `bn session list` without -i to see every running instance."))
    # #733 F1: "is it safe to stop these bridges?" answered on the read path.
    # A live probe, not registry meta: `_write_registry` runs on load/close
    # only, so a registry-sourced count would report "0 unsaved" for a bridge
    # holding unsaved renames -- the one wrong answer this field prevents.
    _probe_unsaved_targets(result)
    cli._emit_result(args, result, text_renderer=_render_session_list_text, stem="session-list")
    return 0


@command("instance", "list", help="List running bridge instances (alias for `session list`)",
         args=[arg("--mine", action="store_true", default=False,
                   help="Only instances associated with this project root (the ones "
                        "a bare command can route to) and the project's sticky pin")])
def _instance_list(args: argparse.Namespace) -> int:
    # `instance list` ignores the selector entirely, but an explicit empty one is
    # still a caller mistake and is refused everywhere else in the CLI (#694).
    cli._require_nonempty_instance(args)
    # No unsaved probe here, unlike its `session list` alias: `instance list`
    # answers "which instance has libfoo.so?" from the registry alone, and #80
    # made round-trip-freedom that command's design contract.
    result: Any = _running_instances_result()
    if args.mine:
        # #1036 item 7: on a shared host the full list is every agent's bridge.
        # Same association test the router uses, read from the same registry.
        root = str(project_root())
        result["items"] = [entry for entry in result["items"]
                           if entry.get("sticky") or root in entry.get("project_roots", ())]
        result["project_root"] = root
        result["total_rss_mb"] = round(sum(entry["rss_mb"] or 0 for entry in result["items"]), 1)
    cli._emit_result(args, result, text_renderer=_render_session_list_text, stem="instance-list")
    return 0


def _binary_query_matches(binary: str, query: str) -> bool:
    """Whether *binary* (an open binary's path) satisfies a `find` *query*: the
    exact path, the exact basename, or a substring of the basename (so `libfoo`
    finds `libfoo.so.1.2.11`). A path-form query (with a separator) also matches as
    a path-component-aligned suffix, and -- only for an ABSOLUTE query -- by
    resolved-path equality (a relative query would resolve against the CLI's cwd,
    not the bridge's, so resolving it would be misleading) (#80)."""
    if not binary or not query:
        return False
    if binary == query:
        return True
    if "/" in query:
        if Path(query).is_absolute():
            try:
                if Path(binary).resolve() == Path(query).resolve():
                    return True
            except Exception:
                pass
        # Anchor the suffix at a separator so `bar/libfoo.so` does NOT match
        # `/foobar/libfoo.so` (a mid-component byte suffix is a wrong answer).
        return binary.endswith("/" + query)
    base = Path(binary).name
    return base == query or query in base


@command("instance", "find", help="Find which running instance has a binary open (by path or name)",
         args=[arg("query", help="Binary path or (sub)name to locate among open binaries")])
def _instance_find(args: argparse.Namespace) -> int:
    snapshot = _running_instances_result()
    query = args.query
    items = []
    for entry in snapshot.get("items", []):
        for binary in entry.get("binaries") or []:
            if _binary_query_matches(str(binary), query):
                items.append({
                    "instance_id": entry.get("instance_id"),
                    "selector": entry.get("selector"),
                    "socket_path": entry.get("socket_path"),
                    "binary": binary,
                })
    result: Any = {"kind": "instance_matches", "query": query, "items": items, "count": len(items)}
    cli._emit_result(args, result, text_renderer=_render_instance_find_text, stem="instance-find")
    return 0


@command("instance", "use", help="Pin a bridge instance for subsequent calls", fmt="text",
         args=[arg("instance_id", help="Instance ID to pin (see `bn session list`)")])
def _instance_use(args: argparse.Namespace) -> int:
    instance_id = args.instance_id
    instances = cli.list_instances()
    matches = [
        inst for inst in instances
        if inst.instance_id == instance_id or cli.instance_selector(inst) == instance_id
    ]
    if not matches:
        raise BridgeError(f"No running bridge instance with id: {instance_id}")
    # The fixed GUI bridge has no raw id; its selector is "default" (#93).
    resolved = cli.instance_selector(matches[0])
    cleared = cli.session_state.pin_instance(resolved)
    result: Any = {"instance_id": resolved, "set": True}
    if cleared:
        result["cleared_target_pin"] = cleared
    cli._emit_result(args, result, text_renderer=_render_instance_use_text, stem="instance-use")
    return 0


@command("instance", "clear", help="Clear the pinned bridge instance", fmt="text")
def _instance_clear(args: argparse.Namespace) -> int:
    cli.session_state.update(instance_id=None)
    result: Any = {"instance_id": None, "set": False}
    cli._emit_result(args, result, text_renderer=_render_pin_clear_text, stem="instance-clear")
    return 0


@command("instance", "gc",
         help="Reap dead instances' cache files (preview with --dry-run; limit to one with -i ID)",
         fmt="text",
         args=[arg("--dry-run", action="store_true",
                   help="List the cache files that would be removed without deleting anything")])
def _instance_gc(args: argparse.Namespace) -> int:
    # CLI-side maintenance: purge cache litter left by crashed/long-gone bridges
    # (the lazy liveness sweep keeps .log breadcrumbs forever) without touching
    # any live instance or the shared spawn lock (#80).
    result = cli.gc_instances(args.instance, dry_run=args.dry_run)
    cli._emit_result(
        args, result, text_renderer=_render_instance_gc_text, stem="instance-gc",
        allow_spill=not args.dry_run,
    )
    return 0


# Empty target lists have no rows to infer these from. Keep in sync with
# TargetManager.refresh; only the CLI adds the pin marker.
_TARGET_ROW_FIELDS = (
    "target_id", "view_id", "session_id", "filename", "basename", "selector",
    "selector_reason", "view_name", "active", "analyzed", "analysis_state",
    "unsaved", "engine_modified", "database_path", "exports", "source_verified",
    "project_file_id", "project_path", "project_name", "sticky",
)


@command("target", "list", help="List open BinaryView targets")
def _target_list(args: argparse.Namespace) -> int:
    response = cli.send_request(
        "list_targets",
        params={},
        instance_id=getattr(args, "instance", None),
    )
    rows = unwrap_result(response, "list_targets")
    if not isinstance(rows, list):
        raise BridgeError("malformed list_targets result: expected a list")
    sticky = cli.session_state.read().get("target")
    if sticky:
        for item in rows:
            if isinstance(item, dict) and _target_matches(item, sticky):
                item["sticky"] = True
    # The bridge returns all open targets in one unpaged list (#358, #1124).
    envelope: dict[str, Any] = {
        "kind": "targets", "items": rows, "total": len(rows), "offset": 0,
        "returned": len(rows), "has_more": False,
    }
    annotate_row_fields(envelope, _TARGET_ROW_FIELDS, {"sticky": "target pinned by `bn target use`"})
    # #996: name the bridge that answered -- a lone instance is used from any cwd.
    if isinstance(response, dict) and isinstance(response.get("instance"), str):
        envelope["instance"] = response["instance"]
    if "pending_loads" in response:
        envelope["pending_loads"] = response["pending_loads"]
    cli._emit_result(args, envelope, text_renderer=_render_target_list_text, stem="targets",
                     instance=cli._answering_instance(response, getattr(args, "instance", None)))
    return 0


def _target_matches(item: dict[str, Any], selector: str) -> bool:
    """True when *selector* names this target via any of its identifiers."""
    if cli.is_bare_view_id(selector):
        return False
    if selector == item.get("selector"):
        return True
    if selector == str(item.get("target_id", "")):
        return True
    filename = item.get("filename")
    if isinstance(filename, str):
        if selector == filename:
            return True
        if selector == os.path.basename(filename):
            return True
    return False


@command("target", "use", help="Pin a target selector for subsequent calls", fmt="text",
         args=[arg("selector", help="Target selector to pin (see `bn target list`)")])
def _target_use(args: argparse.Namespace) -> int:
    # Validate the selector against the open targets BEFORE persisting, so a typo
    # doesn't silently poison the sticky project pin and brick every subsequent
    # selectorless target-required command (the consuming paths already reject an
    # unknown selector with exit 2) (#55).
    if cli.is_bare_view_id(args.selector):
        raise BridgeError(
            f"Unknown target selector: {args.selector}. {cli.VIEW_ID_NOTE} The pin was left unchanged."
        )
    response = cli.send_request(
        "list_targets", params={}, instance_id=getattr(args, "instance", None)
    )
    targets = unwrap_result(response, "list_targets") or []
    matched = isinstance(targets, list) and any(
        isinstance(item, dict) and _target_matches(item, args.selector) for item in targets
    )
    if not matched:
        from ..target_hint import pending_load_hint

        open_sel = ", ".join(
            str(item.get("selector")) for item in targets if isinstance(item, dict)
        ) or "<none open>"
        raise BridgeError(
            f"Unknown target selector: {args.selector}. Open targets: {open_sel}. "
            f"Run `bn target list` to see them. The pin was left unchanged."
            + pending_load_hint(response.get("pending_loads"))
        )
    cli.session_state.update(target=args.selector)
    result: Any = {"target": args.selector, "set": True}
    cli._emit_result(args, result, text_renderer=_render_target_use_text, stem="target-use")
    return 0


@command("target", "clear", help="Clear the pinned target", fmt="text")
def _target_clear(args: argparse.Namespace) -> int:
    cli.session_state.update(target=None)
    result: Any = {"target": None, "set": False}
    cli._emit_result(args, result, text_renderer=_render_pin_clear_text, stem="target-clear")
    return 0
