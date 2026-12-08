from __future__ import annotations

import atexit
import contextlib
import errno
import hashlib
import json
import math
import os
import shlex
import socket
import socketserver
import struct
import sys
import tempfile
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import binaryninja as bn
from binaryninja.plugin import PluginCommand

from . import create_comments
from . import il_format
from . import mutation_engine
from . import project_findings
from . import project_ops
from . import project_rootfs
from . import read_decompile
from . import read_class
from . import read_evidence
from . import read_go
from . import read_listing
from . import read_misc
from . import read_tags
from . import read_taint_slice
from . import read_types
from . import read_xrefs
from . import vars as vars_mod
from .bridge_env import recorded_environment, withheld_keys
from ._shared import (
    IMPORT_SYMBOL_TYPE_NAMES,
    OperationFailure,
    _annotate_row_fields,
    _artifact_summary,
    _json_response,
    _normalize_prototype,
    _parse_address,
    _residue_error_disclosure,
    _run_on_main_thread,
    _serialize_error,
    _validate_bool,
    _validate_count,
    _write_json_artifact,
    is_auto_function_name,
    is_imported_function,
    is_main_thread,
)
from .op_registry import REGISTRY, op
from .paths import (
    PLUGIN_NAME, bridge_registry_path, bridge_socket_path, cache_home, ensure_private_dir,
    instances_dir, project_root,
)
from .proc_identity import identity_payload
from .seam import BridgeContext
from .socket_evidence import bound_socket_listing_available, path_has_bound_socket
from .target_hint import (
    LISTED_SELECTOR_LEAD, format_multi_target_hint, instance_option, open_target_lines,
    target_option, target_row,
)
from .version import VERSION, build_id_for_file, build_id_for_package

try:
    import binaryninjaui as ui
except Exception:  # ImportError or UIPluginInHeadlessError
    ui = None


PLUGIN_BUILD_ID = build_id_for_file(Path(__file__).resolve())
# Whole-package fingerprint captured at import time: the code this live process
# is actually running. `doctor` compares it to the on-disk package so an edited
# engine module (e.g. taint_engine.py) is flagged stale, not just bridge.py (#161).
ENGINE_BUILD_ID = build_id_for_package(Path(__file__).resolve().parent)
# The checkout this process's code came from (symlinks resolved, so a GUI
# plugin symlinked into BN's plugins dir names its source tree). Published in
# the registry and the doctor ping so `doctor`/`session list` can say which
# checkout a bridge runs (#992).
SOURCE_DIR = str(Path(__file__).resolve().parent)

# Upper bound on a single newline-terminated JSON request. Anything larger is
# rejected with a clean error instead of being buffered without limit.
# Defined in `wire_limits` (symlinked from `bn/`, like `paths`/`version`) so
# the `batch apply` preflight that warns BEFORE sending and the handler that
# refuses on arrival read ONE number rather than two copies of it (#769): a
# client guessing low would refuse requests the bridge would have accepted.
from .wire_limits import MAX_REQUEST_BYTES  # noqa: F401 - re-exported

# Idle reaper: cap the watcher poll interval so a long BN_IDLE_TIMEOUT doesn't
# leave a stale process lingering far past its deadline, while a short timeout
# still reaps promptly (poll = min(timeout, this)).
_IDLE_REAPER_MAX_POLL_SECONDS = 30.0

# Detached-load job states that will never change again, mapped to their success
# verdict. The single source of truth for the `terminal`/`succeeded` fields of a
# job-specific `session status`, so a poller never has to re-derive terminality
# from the state string.
_TERMINAL_LOAD_STATES: dict[str, bool] = {"complete": True, "failed": False}


def _parse_idle_timeout(raw: str | None) -> float | None:
    """Parse BN_IDLE_TIMEOUT into a positive seconds float, or None when disabled.

    Mirrors BN_REQUEST_TIMEOUT's grammar (transport._resolve_timeout): unset,
    empty/whitespace, ``none``/``off``, and ``0`` all DISABLE the reaper (None =
    today's behavior: never self-shut-down). A positive number arms it. Anything
    else -- a typo, a negative, inf/nan, or a positive magnitude that underflowed
    to 0 -- raises, so a mistake fails loud instead of silently disabling.
    """
    if raw is None:
        return None
    text = raw.strip().lower()

    def _reject() -> RuntimeError:
        return RuntimeError(
            f"BN_IDLE_TIMEOUT={raw!r} is not a valid idle timeout: expected a "
            f"positive number of seconds, or one of 0/none/off/empty to disable it."
        )

    if text in ("", "none", "off"):
        return None
    try:
        value = float(text)
    except ValueError:
        raise _reject() from None
    if not math.isfinite(value):  # inf / nan parse as floats but aren't timeouts
        raise _reject()
    if value < 0 or math.copysign(1.0, value) < 0:  # negatives, incl. -0.0
        raise _reject()
    if value == 0.0:
        # A literal 0 disables; a positive magnitude that underflowed to 0.0
        # (e.g. 1e-325) is not a disable request -- reject it.
        if any(d in text for d in "123456789"):
            raise _reject()
        return None
    return value

# Same-path load dedupe for the window where a BinaryView is open or analyzing
# but not published in _headless_views yet (#400).
_load_in_progress_lock = threading.Lock()
_load_in_progress: dict[str, threading.Event] = {}

# Set by BridgeHandler while a request is executing. Long operations can poll it
# to stop work after the CLI sends a cancellation request instead of wedging a
# bridge instance with abandoned work (#365).
_request_cancel_checker = threading.local()


@contextlib.contextmanager
def _request_cancel_context(checker):
    old = getattr(_request_cancel_checker, "checker", None)
    _request_cancel_checker.checker = checker
    try:
        yield
    finally:
        if old is None:
            with contextlib.suppress(AttributeError):
                delattr(_request_cancel_checker, "checker")
        else:
            _request_cancel_checker.checker = old


def _request_cancelled() -> bool:
    checker = getattr(_request_cancel_checker, "checker", None)
    if checker is None:
        return False
    try:
        return bool(checker())
    except Exception:
        return False


# Opt-out escape hatch for the Linux peer-uid check. The check is ON by default
# (no env var needed for it to fire); this is only for the rare case where a
# same-user check is genuinely in the way (documented in the README trust-model
# section). It does NOT weaken py_exec, which has its own independent gate.
SOCKET_ALLOW_ANY_UID_ENV = "BN_SOCKET_ALLOW_ANY_UID"


def _check_peer_credentials(connection) -> str | None:
    """Reject a Unix-socket peer whose uid differs from the bridge's own (#612).

    Returns ``None`` when the connection is allowed to proceed to dispatch, or a
    human-readable error string (which the caller surfaces as an ``ok: false``
    JSON response) when it must be rejected before any op runs.

    Only enforced on Linux, where ``SO_PEERCRED`` yields the peer's ``(pid, uid,
    gid)``. On other platforms peercred has a different/absent API, so the check
    is skipped (documented Linux-first guarantee). Fails closed: if ``SO_PEERCRED``
    is unavailable or unparseable on Linux, the connection is rejected rather than
    waved through. The explicit ``BN_SOCKET_ALLOW_ANY_UID=1`` opt-out disables it.
    """
    if sys.platform != "linux":
        return None
    if os.environ.get(SOCKET_ALLOW_ANY_UID_ENV) == "1":
        return None
    try:
        raw = connection.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII")
        )
        _pid, uid, _gid = struct.unpack("iII", raw)
    except (OSError, struct.error, AttributeError):
        return "peer credential check failed: SO_PEERCRED unavailable; rejecting connection"
    if uid != os.getuid():
        return (
            f"peer uid mismatch: connection uid {uid} != bridge uid {os.getuid()}; "
            "rejecting (same-user local access only; set BN_SOCKET_ALLOW_ANY_UID=1 to override)"
        )
    return None


GO_RENAME_CHUNK_SIZE = 256


def _format_unknown_target_error(selector: Any, targets: list[dict[str, Any]]) -> str:
    lines = [f"Unknown target selector: {selector}"]
    if not targets:
        lines.append("No BinaryView targets are open.")
        return "\n".join(lines)
    lines.extend(open_target_lines(targets))
    return "\n".join(lines)


def _format_no_active_target_error(targets: list[dict[str, Any]]) -> str:
    # #663: several targets open, none active (headless has no focused tab),
    # and the request carried no selector.
    return format_multi_target_hint(
        "No active BinaryView is selected and multiple targets are open.",
        targets,
    )


# REQUIRED_FIELDS / REQUIRED_ONE_OF moved to mutation_engine.py with the
# mutation cluster they validate (issue #33 Stage 4).


class _ReadWriteLock:
    """Writer-priority reader/writer lock over the open views.

    Like `_WriteGate`, it records WHO holds it exclusively and which request ids
    are reading-queued behind that holder, so a read stuck behind an exclusive
    phase is observable through `write_gate_status` and refusable with
    `no_wait` instead of waiting silently (#976, #992). A GUI "Restart Bridge"
    hands the lock to the successor, so the holder can be a write the RETIRED
    bridge is still running -- which the new bridge's reads would otherwise wait
    on with nothing able to say why. A writer that is only QUEUED blocks new
    reads too (writer priority), so it is named when nothing holds the lock.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._readers = 0
        self._writer = False
        self._holder: dict[str, Any] | None = None
        # One entry per writer waiting for the lock, oldest first; its length
        # is the writer-priority count new readers wait on.
        self._queued_writers: list[dict[str, Any]] = []
        self._read_waiters: set[str] = set()

    @contextlib.contextmanager
    def read(self, *, may_refuse: bool = True):
        """Shared access. *may_refuse* False for a read a request takes after it
        has already done its work (refresh's reply): `no_wait` is a promise to
        refuse BEFORE doing anything, so such a read waits instead (#992)."""
        with self._condition:
            # Also wait while writers are queued, otherwise a steady stream of
            # readers starves a waiting writer forever.
            if self._writer or self._queued_writers:
                if may_refuse and getattr(_gate_request, "no_wait", False):
                    raise RuntimeError(_busy_message(
                        self._blocking_holder(), getattr(_gate_request, "op", None),
                        "needs to read the open views"))
                request_id = getattr(_gate_request, "request_id", None)
                if request_id:
                    self._read_waiters.add(request_id)
                try:
                    while self._writer or self._queued_writers:
                        self._condition.wait()
                finally:
                    if request_id:
                        self._read_waiters.discard(request_id)
            self._readers += 1
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                if self._readers == 0:
                    self._condition.notify_all()

    @contextlib.contextmanager
    def write(self):
        entry = {"op": getattr(_gate_request, "op", None), "since": time.monotonic()}
        with self._condition:
            self._queued_writers.append(entry)
            try:
                while self._writer or self._readers:
                    self._condition.wait()
            finally:
                self._queued_writers.remove(entry)
            self._writer = True
            self._holder = {"op": entry["op"], "since": time.monotonic()}
        try:
            yield
        finally:
            with self._condition:
                self._writer = False
                self._holder = None
                self._condition.notify_all()

    def _blocking_holder(self) -> dict[str, Any] | None:
        """What a new read waits on: the holder, else the oldest queued writer.
        Caller holds `_condition`."""
        if self._holder is not None:
            return _holder_view(self._holder)
        if self._queued_writers:
            return {**_holder_view(self._queued_writers[0]), "queued": True}
        return None

    def read_status(self, request_id: str) -> dict[str, Any]:
        """Whether *request_id* is a read queued here, and what it waits on."""
        with self._condition:
            return {
                "waiting": request_id in self._read_waiters,
                "holder": self._blocking_holder(),
            }


def _holder_view(holder: dict[str, Any] | None) -> dict[str, Any] | None:
    """A lock holder as `write_gate_status` reports it: op and elapsed seconds."""
    if holder is None:
        return None
    return {
        "op": holder["op"],
        "elapsed_seconds": round(time.monotonic() - holder["since"], 1),
    }


def _busy_message(holder: dict[str, Any] | None, op: str | None, need: str) -> str:
    """The `no_wait` refusal: what holds the lock, and what this request needed."""
    if holder is None:
        what = "another write in progress"
    elif holder.get("queued"):
        what = (f"{holder['op'] or 'another write'} queued for the open views "
                f"(waiting {holder['elapsed_seconds']:g}s)")
    else:
        what = (f"{holder['op'] or 'another write'} in progress "
                f"(started {holder['elapsed_seconds']:g}s ago)")
    return (
        f"busy: {what}; {op or 'this request'} {need} and "
        "BN_NO_WAIT is set, so it was refused instead of queued. Retry when "
        "that operation finishes, or unset BN_NO_WAIT to wait for it."
    )


# The request the current thread is serving, as far as the write gate is
# concerned: set by `dispatch` for the whole request, read when that request
# reaches the gate -- directly (lock="write" ops) or from inside a self-locking
# handler (refresh, mutations, function create, go rename).
_gate_request = threading.local()


class _WriteGate:
    """The writer gate, plus WHO holds it and WHO is queued behind it (#976).

    A write-gated request used to block silently for as long as the holder ran:
    `py exec` behind a two-minute `refresh` answered nothing for two minutes,
    while reads in the same window returned at once, so an agent could not tell
    a queue from a hang. Recording the holder and the waiting request ids lets a
    side-channel `write_gate_status` answer "request X is waiting for refresh,
    started N s ago", and lets a request that declared `no_wait` refuse with
    that same answer instead of queueing.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = threading.Lock()
        self._holder: dict[str, Any] | None = None
        self._waiters: set[str] = set()
        self._refresh: dict[str, Any] | None = None

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self) -> None:
        op = getattr(_gate_request, "op", None)
        request_id = getattr(_gate_request, "request_id", None)
        if not self._lock.acquire(blocking=False):
            if getattr(_gate_request, "no_wait", False):
                raise RuntimeError(_busy_message(self.holder(), op, "needs the write gate"))
            if request_id:
                with self._state:
                    self._waiters.add(request_id)
            try:
                self._lock.acquire()
            finally:
                if request_id:
                    with self._state:
                        self._waiters.discard(request_id)
        with self._state:
            self._holder = {"op": op, "since": time.monotonic()}

    def __exit__(self, *exc_info: object) -> None:
        with self._state:
            self._holder = None
        self._lock.release()

    def holder(self) -> dict[str, Any] | None:
        with self._state:
            return _holder_view(self._holder)

    @contextlib.contextmanager
    def refresh(self):
        """Reserve one refresh before it can queue on the writer gate.

        The reservation lives on the gate, which a GUI successor shares with
        its predecessor, so restarting the bridge cannot start a duplicate.
        """
        with self._state:
            previous = dict(self._refresh) if self._refresh is not None else None
            if previous is None:
                self._refresh = {"since": time.monotonic(), "view": None}
        if previous is not None:
            elapsed = max(0, int(time.monotonic() - previous["since"]))
            bv = previous["view"]
            if bv is None:
                detail = f"already pending (requested {elapsed}s ago)"
            else:
                detail = (f"already running{_progress_fragment(bv)}, "
                          f"started {elapsed}s ago")
            raise RuntimeError(
                f"A refresh is {detail}; retry when it finishes -- "
                "do not start another refresh.")
        try:
            yield
        finally:
            with self._state:
                self._refresh = None

    def status(self, request_id: str) -> dict[str, Any]:
        with self._state:
            waiting = request_id in self._waiters
        return {
            "kind": "write_gate_status",
            "request_id": request_id,
            "waiting": waiting,
            "holder": self.holder(),
        }


@contextlib.contextmanager
def _gate_request_context(op: Any, request_id: Any, no_wait: bool):
    previous = dict(vars(_gate_request))
    _gate_request.op = op if isinstance(op, str) else None
    _gate_request.request_id = request_id if isinstance(request_id, str) and request_id else None
    _gate_request.no_wait = no_wait
    try:
        yield
    finally:
        vars(_gate_request).clear()
        vars(_gate_request).update(previous)


class PinnedTarget(str):
    """A target identity the BRIDGE pinned, not a selector a client sent.

    `_matches_record` resolves one of these by exact ``target_id`` and by none
    of the human-selector fallbacks, so a view that replaced the pinned one
    cannot inherit the request. It is a TYPE rather than a reserved string
    prefix because a prefix is forgeable from both directions: a request could
    send it, and `_compute_selectors` could legitimately advertise a filename
    that starts with it, which made another target's published selector
    resolve to the pinned one (#736 review round 3). Nothing off the wire can
    construct this class -- it is created in `dispatch` and consumed by the
    handler in the same process -- and it still behaves as the `str` every
    selector path (validation, logging, JSON echo) expects.
    """

    __slots__ = ()


def _same_view(left: Any, right: Any) -> bool:
    """Whether two wrappers stand for the same core BinaryView.

    NOT ``is``: BN interns a Python wrapper only for the scripting console's
    current view, so a non-focused tab hands back a brand new object on every
    walk for the same handle (#586) -- while BN's own ``__eq__``/``__hash__``
    are handle-based. An identity test therefore reported the FOCUSED tab as
    inactive whenever the focused-view lookup and the open-view walk returned
    two wrappers, which made every snapshot row inactive and refused a bare
    selector on a GUI bridge that plainly had a focused tab (#736 review, P2).
    Identity first because it is cheap and total; ``==`` behind a guard
    because a BN object's comparison can raise on a dead handle.
    """
    if left is None or right is None:
        return False
    if left is right:
        return True
    try:
        return bool(left == right)
    except Exception:
        return False


def _active_binary_view():
    if ui is not None:
        def resolve():
            try:
                context = ui.UIContext.activeContext()
                if context is not None:
                    frame = context.getCurrentViewFrame()
                    view = frame.getCurrentBinaryView() if frame is not None else None
                    if view is not None:
                        return view

                contexts = list(ui.UIContext.allContexts())
                if len(contexts) == 1:
                    frame = contexts[0].getCurrentViewFrame()
                    return frame.getCurrentBinaryView() if frame is not None else None
            except Exception:
                return None
            return None

        return _run_on_main_thread(resolve)

    with _headless_views_lock:
        if len(_headless_views) == 1:
            return _headless_views[0]
    return None


class _OpenViewEnumerationError(RuntimeError):
    """Raised by ``_collect_open_views(strict=True)`` when a per-tab/context UI
    query failed mid-walk, making the returned view count unreliable.

    ``_collect_open_views()`` swallows per-tab exceptions so a single flaky
    tab never breaks ``target list``. But a destructive decision gated on
    "how many views are open" (the bare-close sole-target ``== 1`` gate,
    ``close --all``/path close) must not silently treat a lossy undercount as
    ground truth -- a transient enumeration failure could hide a second open
    tab and let a bare close destroy the one tab it could see (#613 hardening,
    carried from #691)."""


def _collect_open_views_state(*, strict: bool = False) -> tuple[list[Any], bool]:
    """``(views, complete)`` -- the open-view snapshot and whether it is WHOLE.

    The walk already knew when a UI query cost it a tab, but only
    ``strict=True`` used that, to refuse a destructive close; every other
    caller threw the fact away. One of them prunes state keyed on the
    snapshot: `refresh()` dropped the unsaved-ledger marker of a view that was
    merely INVISIBLE, so a UI hiccup during a `session list` erased the record
    of unsaved work on a still-open tab and the probe then reported a confident
    zero (#733 review). Completeness is therefore RETURNED, not only
    enforced, so a non-strict reader can decline to act on a lossy snapshot.

    A headless bridge has no UI to fail: its snapshot is always complete.
    """
    if ui is None:
        with _headless_views_lock:
            return list(_headless_views), True

    def collect():
        found: list[Any] = []
        incomplete = False

        def note_incomplete():
            nonlocal incomplete
            incomplete = True

        try:
            contexts = list(ui.UIContext.allContexts())
        except Exception:
            contexts = []
            # NOT repaired by the activeContext() fallback below. That fallback
            # recovers *a* context -- the active main window -- never a proof
            # that it is the ONLY one. BN can hold several UIContexts (one per
            # main window), which is precisely why allContexts() exists, so
            # once it raises the number of open tabs is unknowable: a second
            # window's tabs would be silently absent from the snapshot. A
            # destructive decision gated on that count must refuse
            # (_OpenViewEnumerationError); the fallback still runs so
            # non-strict reads (`target list`) keep working off whatever the
            # active window can still report.
            note_incomplete()
        if not contexts:
            try:
                active_context = ui.UIContext.activeContext()
            except Exception:
                # Both enumeration routes failed. Mark the snapshot lossy and
                # let the walk fall through to the _headless_views merge --
                # this used to propagate a raw UI exception straight out of
                # `target list`, which has no business failing because one UI
                # query hiccuped.
                active_context = None
                note_incomplete()
            if active_context is not None:
                contexts = [active_context]

        def collect_binary_view(view):
            if view is not None:
                found.append(view)

        def collect_from_frame(frame):
            if frame is None:
                return
            collect_binary_view(frame.getCurrentBinaryView())

        def collect_from_tab(context, tab):
            try:
                collect_from_frame(context.getViewFrameForTab(tab))
            except Exception:
                note_incomplete()
            try:
                view = context.getViewForTab(tab)
                collect_binary_view(view.getData() if view is not None else None)
            except Exception:
                note_incomplete()

        for context in contexts:
            try:
                collect_from_frame(context.getCurrentViewFrame())
            except Exception:
                note_incomplete()
            try:
                tabs = list(context.getTabs())
            except Exception:
                tabs = []
                note_incomplete()
            for tab in tabs:
                collect_from_tab(context, tab)

        # Dedup by BN's handle-based equality, not id(bv) (#714). BN interns a
        # wrapper only for the scripting console's current view, so one core
        # view reaches this walk as several DISTINCT wrapper objects -- one per
        # accessor (getCurrentViewFrame / getViewFrameForTab / getViewForTab) --
        # and an id()-keyed dedup lets every duplicate through. Every consumer
        # then pays for it: refresh() builds a full TargetRecord (session_id,
        # filename, view name -- three core reads) per duplicate before
        # discarding the extras.
        return list(dict.fromkeys(found)), incomplete

    views, incomplete = _run_on_main_thread(collect)
    if incomplete and strict:
        raise _OpenViewEnumerationError(
            "Unable to enumerate every open BinaryView tab: a UI query raised "
            "mid-walk, so the open-view count cannot be trusted for a "
            "destructive close. Retry, or close one explicit target selector "
            "at a time (`close -t <selector>` resolves by name and never "
            "depends on the open-view count). A path or --all close reads the "
            "same lossy snapshot and refuses too."
        )
    # `bn load` against a GUI bridge appends to _headless_views, but the UI
    # enumeration above only walks UI tabs/contexts -- so a headless-loaded view
    # would be invisible to `target list` and unselectable despite a successful
    # load (#86 Problem A). Merge in any tracked headless views the UI walk
    # missed so every loaded target is visible and resolvable.
    with _headless_views_lock:
        # Handle equality again (#714): a `bn load`-tracked wrapper for a view
        # the UI walk already reported IS the same core view, however many
        # Python objects stand in for it.
        seen = set(views)
        for bv in _headless_views:
            if bv not in seen:
                seen.add(bv)
                views.append(bv)
    return views, not incomplete


def _collect_open_views(*, strict: bool = False) -> list[Any]:
    """The open-view snapshot alone, for the callers that do not judge on it."""
    return _collect_open_views_state(strict=strict)[0]


class _PinnedViewContext:
    """A ``BridgeContext`` whose ``_resolve_view`` answers with a view the caller
    ALREADY resolved (#775).

    A handler that has resolved its view and then calls a read helper taking a
    *selector* makes that helper resolve again -- and `resolve()` rebuilds the
    target snapshot, so the second answer is a fresh sample of GUI state. With a
    concurrent load/close the helper can then read a DIFFERENT view than the one
    its caller is describing: `target info` reporting view A's identity beside
    view B's import count. Pinning the view makes the composed read part of the
    caller's single sample. Everything else delegates, so the helper sees a
    normal context.
    """

    __slots__ = ("_ctx", "_bv")

    def __init__(self, ctx: Any, bv: Any):
        self._ctx = ctx
        self._bv = bv

    def _resolve_view(self, selector: str | None):
        return self._bv

    def __getattr__(self, name: str):
        return getattr(self._ctx, name)


def _path_components(path: str) -> tuple[str, ...]:
    if not path:
        return ()
    return tuple(p for p in path.split(os.sep) if p)


def _project_components(path: str) -> tuple[str, ...]:
    """Components of a path IN a project (`/fw/app.bndb`), which BN joins with
    `/` on every platform -- unlike a filename, which splits on os.sep."""
    return tuple(p for p in (path or "").split("/") if p)


def _project_file_of(bv) -> Any | None:
    """*bv*'s `ProjectFile` when it was loaded through a project, else None.

    Judged by the real BN class, never by attribute presence: a fake view in a
    test (or a wrapper with a permissive __getattr__) must not look
    project-backed, because that diverts its save into the project API."""
    try:
        import binaryninja
    except Exception:  # noqa: BLE001
        return None
    cls = getattr(binaryninja, "ProjectFile", None)
    if not isinstance(cls, type):
        return None
    try:
        pf = getattr(bv, "project_file", None)
    except Exception:  # noqa: BLE001
        return None
    return pf if isinstance(pf, cls) else None


@dataclass(slots=True)
class TargetRecord:
    view_id: str
    view: Any
    session_id: str
    filename: str
    basename: str
    view_name: str
    # Set only for a view loaded through a project. Its filename is an opaque
    # extensionless blob path, so these are what a
    # human selector names.
    project_file_id: str = ""
    project_path: str = ""    # path IN the project, `/fw/app.bndb`
    project_name: str = ""    # the project file's name, `app.bndb`

    def target_id(self) -> str:
        return f"{os.getpid()}:{self.view_id}:{self.session_id}"


class TargetManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._records: dict[str, TargetRecord] = {}
        # bv -> stable view_id, keyed by the view OBJECT itself rather than
        # id(bv) or a weakref to it (#586). BN only interns a BinaryView
        # wrapper for the scripting console's *current* view (the sole
        # _cache_insert call site); every other open tab's
        # frame.getCurrentBinaryView() can return a brand-new Python wrapper
        # object on every walk. Two such wrappers for the same core handle
        # still compare equal and hash equal (BN's __eq__/__hash__ are
        # handle-address based), so dict lookup finds the existing view_id
        # regardless of which wrapper instance asks -- and the dict itself
        # holds a strong reference to whichever wrapper became the key, so a
        # transient collecting call's local list going out of scope can no
        # longer make resolve() see a dead reference.
        self._ids_by_object: dict[Any, str] = {}
        self._next_id = 1
        # Stable view_ids of views with a committed-but-unsaved mutation. BN's
        # bv.file.modified does NOT flip True after our verified rename/comment/
        # retype writes, so `close` could not tell an agent it was about to
        # discard annotations. We track dirtiness ourselves: set on a committed
        # change, cleared on save, surfaced by close. (L15)
        self._dirty_view_ids: set[str] = set()
        # view_id -> (project file id, path in project) of the DATABASE project
        # file this bridge created for a raw project view. BN keeps reporting
        # RAW file as `bv.project_file` after that first save, so the record
        # must carry the truth itself; pruned to the live
        # set on a complete refresh like `_database_paths`.
        self._project_bindings: dict[str, tuple[str, str]] = {}
        # Stable view_id -> the .bndb that actually BACKS this view's analysis.
        #
        # Needed because `filename` cannot answer it: `_save_database` restores
        # `bv.file.filename` to the original path after every save on purpose (a
        # save is persistence, not an identity move -- #256/#285), so a target
        # loaded raw and then saved reports the RAW file while its analysis and
        # annotations live in the sibling/cache database. `session restart` read
        # that filename and reopened the raw bytes, silently discarding the saved
        # work at exit 0 with no note (#753 review).
        #
        # Written on a successful save only, which is the one divergence: a
        # load-time sidecar/cache substitution OPENS the database, so `filename`
        # already names it.
        self._database_paths: dict[str, str] = {}
        # Stable view_id -> (st_dev, st_ino, st_size, st_mtime_ns) of the file at
        # `_database_paths[vid]` right after this bridge last wrote it. Pairs a
        # database view with its raw view for selector resolution only while
        # that file is still the one written (#996 review).
        self._database_identities: dict[str, tuple[int, int, int, int] | None] = {}
        # Stable view_id -> {export path: file identity right after the write}.
        # An explicit `bn save <path>` that is not the target's own database is
        # an EXPORT: it must never move the restart identity above (#857 r4),
        # but it is still a file THIS bridge wrote from this view, so loading
        # it back pairs with the raw view for selector resolution exactly like
        # a default save does (#1036 item 4). Kept apart from `_database_paths`
        # so nothing that reads the restart identity can see an export.
        self._exports: dict[str, dict[str, tuple[int, int, int, int] | None]] = {}
        # Written path -> what this bridge wrote there: the file identity right
        # after the write, the view it came from, and when (#1036 item 5).
        # Keyed by FILE, not by view, so it outlives closing the source view
        # and covers a database saved in place. Provenance of the FILE only:
        # it never says who wrote an annotation inside it.
        self._written_files: dict[str, dict[str, Any]] = {}
        # Stable view_id -> the comments THIS bridge wrote and verified, keyed
        # (scope, address) -> body, scope "address" (a global address comment)
        # or "function_doc" (fn.comment, keyed at the function start). Decompile
        # redacts stored comment bodies so a planted or stale database note is
        # not read as fact (#740); a body the analyst wrote through this bridge
        # is neither, so the redaction exempts it and marks it instead (#977).
        # Keyed by location as well as body, so an inherited note that merely
        # shares a location or a spelling with one is never credited to this
        # session.
        self._session_annotations: dict[str, dict[tuple[str, int], str]] = {}
        # The manager that took this one's ledger over in a GUI bridge restart
        # (`succeed`). A request the old bridge admitted can still commit -- or
        # save, or close -- after the handover; its ledger change is forwarded
        # so the successor does not lose it (#953).
        self._successor: TargetManager | None = None

    def succeed(self, predecessor: TargetManager) -> None:
        """Take over *predecessor*'s per-view ledger before serving anything.

        A GUI "Restart Bridge" replaces the bridge -- and with it the
        TargetManager -- inside the same BN process, while every tab stays
        open. A fresh manager started with no view ids and an empty dirty set,
        so a tab holding a committed-but-unsaved mutation was listed
        `unsaved=false` the moment the new bridge answered, with nothing saved
        (#953). Carrying the handle-keyed id map over (not a filename or a
        selector, which another view can share) keeps each RETAINED view's
        stable id, and with it its unsaved marker, backing-database path and
        session-comment ledger (#992). A view that closed meanwhile is pruned
        by the first complete `refresh()` exactly as it would have been in the
        old manager: the carried map holds strong references, so no other view
        can arrive under its handle.
        """
        with predecessor._lock, self._lock:
            self._ids_by_object = dict(predecessor._ids_by_object)
            self._next_id = max(self._next_id, predecessor._next_id)
            self._dirty_view_ids = set(predecessor._dirty_view_ids)
            self._database_paths = dict(predecessor._database_paths)
            self._database_identities = dict(predecessor._database_identities)
            self._exports = {
                vid: dict(paths) for vid, paths in predecessor._exports.items()
            }
            self._written_files = {
                path: dict(record) for path, record in predecessor._written_files.items()
            }
            self._session_annotations = {
                vid: dict(ledger)
                for vid, ledger in predecessor._session_annotations.items()
            }
            self._project_bindings = dict(predecessor._project_bindings)
            predecessor._successor = self

    def _stable_view_id(self, bv) -> str | None:
        return self._ids_by_object.get(bv)

    def mark_dirty(self, bv) -> None:
        """Record that *bv* has a committed mutation not yet written to a .bndb."""
        with self._lock:
            vid = self._stable_view_id(bv)
            if vid is not None:
                self._dirty_view_ids.add(vid)
            successor = self._successor
        if successor is not None:
            successor.mark_dirty(bv)

    def clear_dirty(self, bv) -> None:
        with self._lock:
            vid = self._stable_view_id(bv)
            if vid is not None:
                self._dirty_view_ids.discard(vid)
            successor = self._successor
        if successor is not None:
            successor.clear_dirty(bv)

    def note_session_annotations(self, bv, results) -> None:
        """Record the comments a committed mutation verified on *bv* (#977).

        Only ``verified`` rows count: a ``noop`` set means the body was already
        stored, which is exactly the inherited case the redaction exists for.
        A verified delete forgets the location."""
        entries: list[tuple[tuple[str, int], str | None]] = []
        for row in results or []:
            if not isinstance(row, dict) or row.get("status") != "verified":
                continue
            op_name = row.get("op")
            if op_name not in ("set_comment", "delete_comment"):
                continue
            try:
                address = int(str(row.get("address")), 16)
            except (TypeError, ValueError):
                continue
            scope = "function_doc" if row.get("scope") == "function_doc" else "address"
            body = None
            if op_name == "set_comment":
                body = str((row.get("requested") or {}).get("comment") or "")
            entries.append(((scope, address), body or None))
        if not entries:
            return
        with self._lock:
            vid = self._stable_view_id(bv)
            if vid is not None:
                ledger = self._session_annotations.setdefault(vid, {})
                for key, body in entries:
                    if body is None:
                        ledger.pop(key, None)
                    else:
                        ledger[key] = body
            successor = self._successor
        if successor is not None:
            successor.note_session_annotations(bv, results)

    def session_annotations(self, bv) -> dict[tuple[str, int], str]:
        """The comments this bridge wrote on *bv*, keyed by (scope, address)."""
        with self._lock:
            vid = self._stable_view_id(bv)
            return dict(self._session_annotations.get(vid, {})) if vid is not None else {}

    def note_database(self, bv, path: str) -> None:
        """Record that *path* is the database backing *bv*'s analysis.

        Called after a successful save to the target's OWN database (its
        sibling, its cache entry, or the database view saved in place), whose
        written path is the one thing `bv.file.filename` will not tell a later
        reader (see ``_database_paths``).
        """
        self._note_written(bv, path, export=False)

    def note_export(self, bv, path: str) -> None:
        """Record that this bridge exported *bv* to *path* (``_exports``):
        an explicit save anywhere other than the target's own database. Never
        touches the restart identity."""
        self._note_written(bv, path, export=True)

    # How many written files `_written_files` remembers; the oldest go first.
    _WRITTEN_FILES_LIMIT = 256

    def _note_written(self, bv, path: str, *, export: bool) -> None:
        if not path:
            return
        identity = _file_identity(path)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        # Only when it DIVERGES from the live filename. A target loaded from a
        # `.bndb` and saved in place has `saved == filename`, and recording that
        # contradicted this field's own contract ("the database when it is not the
        # file `filename` names") and the runtime reference built on it -- a
        # consumer could not tell the interesting case from the ordinary one
        # (#857 review round 2). Checked here rather than at each call site so a
        # third one cannot forget it.
        try:
            live = str(getattr(getattr(bv, "file", None), "filename", "") or "")
        except Exception:  # noqa: BLE001 - an odd view must not break a save
            live = ""
        in_place = bool(live) and _same_file(live, path)
        with self._lock:
            vid = self._stable_view_id(bv)
            # A save rewrote *path*. A record pointing at that file still pairs
            # with what was written when the writer is that record's own raw
            # view, or the database view itself saved in place (its own file).
            # Any other view's write replaced the analysis the record vouched
            # for, so that record pairs with nothing from now on.
            for other, recorded in self._database_paths.items():
                if _same_file(recorded, path):
                    self._database_identities[other] = (
                        identity if (other == vid or in_place) else None)
            for other, paths in self._exports.items():
                for recorded in list(paths):
                    if _same_file(recorded, path):
                        paths[recorded] = identity if (other == vid or in_place) else None
            if vid is not None and not in_place:
                if export:
                    self._exports.setdefault(vid, {})[str(path)] = identity
                else:
                    self._database_paths[vid] = str(path)
                    self._database_identities[vid] = identity
            # The file ledger: every save, in place included, replaces what
            # this bridge knew about that file.
            for recorded in [p for p in self._written_files if _same_file(p, path)]:
                del self._written_files[recorded]
            record = self._records.get(vid) if vid is not None else None
            self._written_files[str(path)] = {
                "identity": identity,
                "kind": "export" if export else "database",
                "filename": record.filename if record is not None else (live or None),
                "target_id": record.target_id() if record is not None else None,
                "saved_at": stamp,
            }
            while len(self._written_files) > self._WRITTEN_FILES_LIMIT:
                del self._written_files[next(iter(self._written_files))]
            successor = self._successor
        if successor is not None:
            successor._note_written(bv, path, export=export)

    def recorded_database(self, bv) -> str | None:
        """The database `note_database` recorded for *bv*, or None."""
        with self._lock:
            vid = self._stable_view_id(bv)
            return self._database_paths.get(vid) if vid is not None else None

    def recorded_exports(self, bv) -> list[str]:
        """The paths this bridge exported *bv* to, oldest first."""
        with self._lock:
            vid = self._stable_view_id(bv)
            return list(self._exports.get(vid, {})) if vid is not None else []

    def written_by_this_bridge(self, path: str | Path) -> dict[str, Any] | None:
        """What this bridge wrote at *path*, judged by the file itself: *path*
        must still be the file written -- same device, inode, size and mtime
        as recorded right after the save -- so a database replaced or
        rewritten by anyone else since is not claimed. Independent of whether
        the view it was saved from is still open. None otherwise.

        ``{kind, filename, target_id, saved_at}``: who wrote the FILE, never
        who wrote an annotation inside it."""
        current = _file_identity(str(path))
        if current is None:
            return None
        with self._lock:
            for recorded, written in self._written_files.items():
                if written["identity"] == current and _same_file(recorded, str(path)):
                    return {key: value for key, value in written.items()
                            if key != "identity"}
        return None

    def open_target_for_path(self, path: str, *, exclude) -> dict[str, Any] | None:
        """The open target whose file IS *path*, other than *exclude*, or None.

        A save that lands on a file another target already has open makes the two
        targets one database from that moment: BN dedups views by file, so a
        later restart reloads one file for both rows and the instance comes back
        with fewer targets. That is not fixable by choosing a different path --
        they genuinely ARE the same database once the save lands -- so what must
        not happen is it being SILENT (#857 round 4).
        """
        if not path:
            return None
        with self._lock:
            own = self._stable_view_id(exclude)
        for row in self.refresh():
            if row.get("view_id") == own:
                continue
            # #869: identity, not spelling. A raw `==` missed a save landing
            # on a file another target has open under a symlinked directory,
            # while the reference states the disclosure unconditionally.
            if _same_file(row.get("filename"), path) or \
                    _same_file(row.get("database_path"), path):
                return {
                    "target_id": row.get("target_id"),
                    "selector": row.get("selector"),
                    "filename": row.get("filename"),
                }
        return None

    def is_dirty(self, bv) -> bool:
        with self._lock:
            vid = self._stable_view_id(bv)
            return vid is not None and vid in self._dirty_view_ids

    def note_project_database(self, bv, file_id: str, project_path: str) -> None:
        """Record the database backing *bv*; BN still reports its raw project file."""
        with self._lock:
            vid = self._stable_view_id(bv)
            if vid is not None:
                self._project_bindings[vid] = (file_id, project_path)
            successor = self._successor
        if successor is not None:
            successor.note_project_database(bv, file_id, project_path)

    def project_binding(self, bv) -> tuple[str, str] | None:
        """``(project file id, path in project)`` of the database this bridge
        created for *bv*, or None when *bv* was never saved that way."""
        with self._lock:
            vid = self._stable_view_id(bv)
            return self._project_bindings.get(vid) if vid is not None else None

    def view_for_project_file(self, file_id: str, *, blob_path: str | None = None):
        """Find an open project view, optionally requiring its backing blob.

        A first save leaves BN's native project_file pointing at the raw file;
        the recorded or live database filename identifies the saved backing.
        """
        expected = os.path.realpath(blob_path) if blob_path is not None else None
        with self._lock:
            for record in self._records.values():
                if record.project_file_id != file_id:
                    continue
                if expected is not None:
                    backing = self.recorded_database(record.view)
                    if backing is None:
                        metadata = getattr(record.view, "file", None)
                        if bool(getattr(metadata, "has_database", False)):
                            backing = str(getattr(metadata, "filename", "") or "")
                    if not backing:
                        pf = getattr(record.view, "project_file", None)
                        backing = str(getattr(pf, "path_on_disk", "") or "")
                    if not backing or os.path.realpath(backing) != expected:
                        continue
                return record.view
        return None

    def forget(self, bv) -> None:
        """Release *bv*'s record, id mapping, and dirty-tracking entry when
        the view is closed.

        A committed-but-unsaved mutation marks a view dirty (`mark_dirty`); if
        the view is closed WITHOUT saving, `clear_dirty` (save-only) never
        fires, so the stable view_id would stay in `_dirty_view_ids` forever.
        `_ids_by_object`/`_records` now hold STRONG refs to a closed view
        (#586), so without this eager pop a view the bridge itself closes
        would otherwise stay pinned in memory -- whole BinaryView, analysis
        state and all -- until some later `refresh()` prunes it; nothing
        schedules one on a timer or a BN notification.

        Release timing, stated exactly: this is wired ONLY into the `bn close`
        path (`_close_binary`). A tab the USER closes in the GUI never reaches
        it, but it does not have to: the next `refresh()` prunes every
        structure here back to the current open-view set -- `_records` and
        `_ids_by_object` (and with them the strong view ref), and
        `_dirty_view_ids` against those same live record ids (#713), so a
        closed view's stable view_id does not leak for the process lifetime
        (#659). `refresh()` bounds every structure that pins a BinaryView
        (#586, #613 review) or a stable view_id (#713).
        """
        with self._lock:
            vid = self._stable_view_id(bv)
            if vid is not None:
                self._dirty_view_ids.discard(vid)
                self._database_paths.pop(vid, None)
                self._database_identities.pop(vid, None)
                self._exports.pop(vid, None)
                self._session_annotations.pop(vid, None)
                self._project_bindings.pop(vid, None)
                self._records.pop(vid, None)
                self._ids_by_object.pop(bv, None)
            successor = self._successor
        if successor is not None:
            successor.forget(bv)

    def _view_name(self, bv) -> str:
        for attr in ("view_type", "name"):
            try:
                value = getattr(bv, attr, None)
                if value:
                    return str(getattr(value, "name", value))
            except Exception:
                continue
        return type(bv).__name__

    def _compute_selectors(self, records: dict[str, TargetRecord]) -> dict[str, str]:
        """The shortest path suffix that RESOLVES to each view, else its target_id.

        A candidate counts when `_matching_records` would return this view
        alone for it -- the same relation, including exact-selector precedence
        (`_exact_over_stripped`, #1077) and the saved-database pair rule
        (`_drop_saved_databases`), so every advertised selector resolves and
        the raw `hello` stays `hello` once the `hello.bndb` it saved is open
        (#996). The resolver's aliases and component suffixes are indexed once
        per snapshot; candidate lookup must not re-split every other view's path.
        """
        exact: dict[str, dict[str, str]] = {}
        tails: dict[tuple[str, ...], dict[str, str]] = {}
        paths = {}
        identities = {}

        def _index(table: dict, key, vid: str, kind: str) -> None:
            kinds = table.setdefault(key, {})
            if self._RANK[kind] > self._RANK.get(kinds.get(vid), -1):
                kinds[vid] = kind

        for vid, record in records.items():
            identities[record.target_id()] = vid
            parts = paths[vid] = _path_components(record.filename)
            for alias, kind in self._aliases(record):
                _index(exact, alias, vid, kind)
            for variant, kind in self._tail_variants(parts):
                for depth in range(1, len(variant) + 1):
                    _index(tails, variant[-depth:], vid, kind)
            # A project target is also named by its path IN the project
            # rather than its opaque blob; index those components like a filename's.
            for variant, kind in self._tail_variants(_project_components(record.project_path)):
                for depth in range(1, len(variant) + 1):
                    _index(tails, variant[-depth:], vid, kind)
        saved_pairs = self._saved_pairs(records)

        selectors: dict[str, str] = {}
        for vid, record in records.items():
            parts = paths[vid]
            chosen = record.target_id()
            # A project target advertises its path in the project (shortest
            # unique suffix, `app.bndb` before `fw/app.bndb`), else its FULL
            # file id -- never a suffix of its opaque blob filename, which is
            # that id minus the `data/<xx>/` directory it lives in (#1077).
            project_parts = _project_components(record.project_path)
            if record.project_file_id:
                candidates = [
                    "/".join(project_parts[-depth:])
                    for depth in range(1, len(project_parts) + 1)
                ] + [record.project_file_id]
            else:
                candidates = [os.sep.join(parts[-depth:]) for depth in range(1, len(parts) + 1)]
            for candidate in candidates:
                normalized = candidate.strip()
                if normalized in ("", "active"):
                    continue
                if normalized in identities:
                    matches = {identities[normalized]}
                else:
                    kinds: dict[str, str] = {}
                    for source in (exact.get(normalized, {}),
                                   tails.get(_path_components(normalized), {})):
                        for other, kind in source.items():
                            if self._RANK[kind] > self._RANK.get(kinds.get(other), -1):
                                kinds[other] = kind
                    matches = set(self._drop_saved_databases(
                        self._exact_over_stripped(kinds), saved_pairs))
                if matches == {vid}:
                    chosen = candidate
                    break
            selectors[vid] = chosen
        return selectors

    # How a human selector names a record. Every alias counts equally -- view
    # id, basename, path tail and the `.bndb`-stripped forms -- so a selector
    # matching two views is refused as ambiguous, whichever view opened first.
    # A ranking between aliases was tried and rejected: opening a view could
    # then silently MOVE a selector that used to be refused onto the new view
    # (`close 5` closing the view whose id became 5, #996 review). The kind is
    # kept for two narrow exceptions: `_drop_saved_databases`, and
    # `_exact_over_stripped` (#1077) -- a spelling that names ONE file by
    # construction (a project target's full file id or exact path in the
    # project, a standalone view's own full filename) outranks another view's
    # `.bndb`-stripped alias of it, which is the raw file against its own
    # database and nothing more. It outranks nothing else: an exact match and
    # a STRONG match of another view (a basename, a path tail) stay ambiguous,
    # as do two exact matches, so loading a file never retargets a selector
    # that was resolving to a different open view.
    _EXACT = "exact"          # project file id / exact path in project; own filename
    _STRONG = "strong"        # view id, basename, path tail, a project view's blob path
    _STRIPPED = "stripped"    # only through a `.bndb`-stripped alias
    _RANK = {_STRIPPED: 0, _STRONG: 1, _EXACT: 2}

    def _exact_over_stripped(self, kinds: dict[str, str]) -> dict[str, str]:
        """*kinds* without the stripped-only matches when an exact one exists
        (#1077). Strong matches are kept: they are not outranked."""
        if any(kind == self._EXACT for kind in kinds.values()):
            return {vid: kind for vid, kind in kinds.items() if kind != self._STRIPPED}
        return kinds

    def _aliases(self, record: TargetRecord) -> list[tuple[str, str]]:
        """Every exact-string alias of *record* with its kind."""
        aliases = [
            (record.view_id, self._STRONG),
            # A standalone view's full filename names exactly that view. A
            # project view's filename is an opaque blob path, an ordinary alias.
            (record.filename, self._STRONG if record.project_file_id else self._EXACT),
            (record.basename, self._STRONG),
        ]
        # A .bndb corpus loads <binary>.bndb, but the obvious selector is
        # <binary>; `-t foo` resolves `foo.bndb` (#312).
        if record.basename.endswith(".bndb"):
            core = record.basename[: -len(".bndb")]
            aliases.append((core, self._STRIPPED))
            # Read-only-mount targets restore the GLOBAL cache DB, named
            # `<stem>.<16-hex content digest>.bndb` by `_cache_bndb_path`; strip
            # a trailing `.<16 hex>` so the cache name resolves by stem.
            stem, dot, digest = core.rpartition(".")
            if dot and len(digest) == 16 and all(
                c in "0123456789abcdef" for c in digest
            ):
                aliases.append((stem, self._STRIPPED))
        if record.project_file_id:
            # A project target answers to its path in the project (leading
            # slash optional) and its file id EXACTLY -- each names one file
            # by construction (#1077) -- and to its file name like a basename.
            aliases.append((record.project_path, self._EXACT))
            aliases.append((record.project_path.lstrip("/"), self._EXACT))
            aliases.append((record.project_file_id, self._EXACT))
            aliases.append((record.project_name, self._STRONG))
            if record.project_name.endswith(".bndb"):
                aliases.append((record.project_name[: -len(".bndb")], self._STRIPPED))
        return [(alias, kind) for alias, kind in aliases if alias]

    def _tail_variants(self, parts: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
        """The component sequences whose suffixes a path-tail selector matches."""
        variants = [(parts, self._STRONG)] if parts else []
        if parts and parts[-1].endswith(".bndb"):
            variants.append(
                (parts[:-1] + (parts[-1][: -len(".bndb")],), self._STRIPPED))
        return variants

    def _match_kind(self, record: TargetRecord, selector: str | None) -> str | None:
        """How *selector* names *record* (exact over strong over stripped), or None."""
        if selector is None:
            return None
        if isinstance(selector, PinnedTarget):
            # An identity the BRIDGE pinned (the destructive gate) resolves by
            # exact target_id and by nothing else. Every fallback below is a
            # convenience for a HUMAN selector -- basename, a .bndb-stripped
            # core, a path tail -- and a pin that kept them could match a
            # DIFFERENT view whose filename happened to spell the pinned id,
            # which is exactly the wrong-target write the pin prevents (#736
            # review rounds 2 and 3).
            return self._STRONG if str(selector) == record.target_id() else None
        candidate = str(selector).strip()
        if candidate in ("", "active"):
            return None
        if candidate == record.target_id():
            return self._STRONG
        found: str | None = None

        def _better(kind: str) -> str | None:
            return kind if self._RANK[kind] > self._RANK.get(found, -1) else found

        for alias, kind in self._aliases(record):
            if candidate == alias:
                found = _better(kind)
        if found == self._EXACT:
            return found
        suffix = _path_components(candidate)
        if suffix:
            sources = [_path_components(record.filename)]
            if record.project_path:
                sources.append(_project_components(record.project_path))
            for parts in sources:
                for variant, kind in self._tail_variants(parts):
                    if len(variant) >= len(suffix) and variant[-len(suffix):] == suffix:
                        found = _better(kind)
        return found

    def _matches_record(self, record: TargetRecord, selector: str | None) -> bool:
        return self._match_kind(record, selector) is not None

    def _ledger_entries(self) -> list[tuple[str, str, tuple[int, int, int, int] | None]]:
        """``(raw view id, written path, identity at write)`` for every file
        this bridge saved: the target's own database AND its exports (#1036
        item 4). Caller holds ``self._lock``."""
        return [
            (vid, path, self._database_identities.get(vid))
            for vid, path in self._database_paths.items()
        ] + [
            (vid, path, identity)
            for vid, paths in self._exports.items()
            for path, identity in paths.items()
        ]

    def _saved_pairs(self, records: dict[str, TargetRecord]) -> dict[str, str]:
        """database view id -> the raw view id THIS bridge saved it from.

        From the save ledger, never from filename spelling: two unrelated `foo`
        and `foo.bndb` views form no pair. The path alone is not enough either
        (#996 review): the database view must still be the file this bridge
        wrote -- same device, inode, size and mtime as recorded right after the
        save -- and must not have loaded as unverified against its raw bytes.
        A database replaced since, or one that failed that check, pairs with
        nothing, so `-t foo` is ambiguous again exactly as without a save.
        A default save and an explicit `bn save <path>` export pair alike
        (#1036 item 4); only the default one is the restart identity.
        """
        pairs: dict[str, str] = {}
        for raw_vid, path, identity in self._ledger_entries():
            if raw_vid not in records or identity is None:
                continue
            for vid, record in records.items():
                if (
                    vid != raw_vid
                    and _same_file(record.filename, path)
                    and _file_identity(record.filename) == identity
                    and _source_verified.get(record.session_id) is not False
                ):
                    pairs[vid] = raw_vid
        return pairs

    def _pairing_notes(self, records: dict[str, TargetRecord]) -> list[str]:
        """Explain rejected save pairs from the ledger and current file state."""
        notes = []
        for raw_vid, path, identity in self._ledger_entries():
            if raw_vid not in records:
                continue
            for vid, record in records.items():
                if vid == raw_vid or not _same_file(record.filename, path):
                    continue
                if identity is None:
                    notes.append(
                        f"The saved database {path!r} was rewritten by another "
                        "target's save (or its identity could not be read at "
                        "save); its save pairing with the raw view is not used."
                    )
                elif _file_identity(path) != identity:
                    notes.append(
                        f"The saved database {path!r} no longer has the file "
                        "identity recorded at save; its save pairing with the "
                        "raw view is no longer valid."
                    )
                elif _source_verified.get(record.session_id) is False:
                    notes.append(
                        f"The database {path!r} was loaded without verified "
                        "raw-source content, so its save pairing is not used."
                    )
        return notes

    def stripped_only_match(self, selector: str | None, bv) -> tuple[str, str] | None:
        """``(filename, listed selector)`` of *bv* when *selector* names it ONLY
        through a `.bndb`-stripped alias (`hello` for `hello.bndb`), else None.
        A destructive close refuses that convenience (#996 review). The listed
        selector is the one `target list` advertises, which resolves to exactly
        this view -- unlike its basename, which another open view may share."""
        if selector is None or isinstance(selector, PinnedTarget):
            return None
        with self._lock:
            vid = self._stable_view_id(bv)
            record = self._records.get(vid) if vid is not None else None
            if record is None or self._match_kind(record, selector) != self._STRIPPED:
                return None
        row = next((r for r in self.refresh() if r.get("view_id") == vid), None)
        listed = str(row.get("selector") or "") if row else ""
        return record.filename, listed or record.target_id()

    def _drop_saved_databases(
        self, kinds: dict[str, str], saved_pairs: dict[str, str]
    ) -> list[str]:
        """The matched view ids, minus a database its own raw view outranks.

        The one exception to "every alias counts equally" (#996): `bn save` on
        the raw `hello` then `bn load hello.bndb` -- the round trip the skills
        recommend -- must not break the `hello` selector `session start`
        printed. A database view is dropped only when it matched solely through
        a `.bndb`-stripped alias AND the raw view this bridge saved it from
        matched strongly. Stable whichever order they opened in, so no
        selector moves onto a newly opened view; anything else that matches
        twice stays ambiguous.
        """
        return [
            vid for vid, kind in kinds.items()
            if not (
                kind == self._STRIPPED
                and saved_pairs.get(vid) is not None
                and self._RANK.get(kinds.get(saved_pairs[vid]), -1) >= self._RANK[self._STRONG]
            )
        ]

    def _matching_records(
        self, records: dict[str, TargetRecord], selector: str | None
    ) -> list[TargetRecord]:
        """The matching relation shared by listings and resolution.

        A live full target_id outranks filename aliases, so the last-resort
        selector remains usable even with a file named after another view's ID.
        Every other alias counts equally (see `_STRONG`), less a `.bndb`-
        stripped alias that an exact spelling of another view also matched
        (`_exact_over_stripped`, #1077), and less a database whose own
        saved-from raw view also matched (`_drop_saved_databases`).
        PinnedTarget retains its stricter
        identity-only semantics, including when its view has disappeared.
        """
        candidate = str(selector).strip() if selector is not None else None
        if not isinstance(selector, PinnedTarget):
            for record in records.values():
                if candidate == record.target_id():
                    return [record]
        kinds = {
            vid: kind for vid, record in records.items()
            if (kind := self._match_kind(record, selector)) is not None
        }
        if len(kinds) > 1:
            kinds = self._exact_over_stripped(kinds)
            return [records[vid] for vid in
                    self._drop_saved_databases(kinds, self._saved_pairs(records))]
        return [records[vid] for vid in kinds]

    def matches_target(self, target_id: str, selector: str | None) -> bool:
        """Whether ``selector`` names the record with ``target_id``. Locked."""
        with self._lock:
            return any(
                record.target_id() == target_id
                for record in self._matching_records(self._records, selector)
            )

    def _default_view(self, targets: list[dict[str, Any]]):
        """The view a bare / empty / ``"active"`` selector means, decided from
        the SAME ``refresh()`` snapshot the caller's listing came from (#688).

        ``refresh()`` already resolves this: it marks the focused tab active,
        and falls back to the sole record when nothing is focused (headless has
        no focused tab). Re-sampling ``_active_binary_view()`` afterwards
        opened a window where the listing shown to the user and the view the
        request landed on came from two different samples of GUI state.
        Returns None when the snapshot names no active target, or when that
        target went away between the snapshot and the record lookup.
        """
        row = next((item for item in targets if item.get("active")), None)
        if row is None:
            return None
        with self._lock:
            record = self._records.get(row["view_id"])
        return record.view if record is not None else None

    def refresh(self, *, strict: bool = False) -> list[dict[str, Any]]:
        views, complete = _collect_open_views_state(strict=strict)
        focused = _active_binary_view()

        with self._lock:
            # Prune entries for views that are no longer open -- by BN's own
            # handle-based equality, not id() -- so a closed/stale handle
            # cannot pin a stable view_id (or the wrapper object it is keyed
            # on) forever across many load/close cycles (#586).
            #
            # Guarded on a COMPLETE snapshot for the same reason the dirty
            # prune below is: dropping the stable id of a view that is merely
            # invisible makes it reborn under a NEW id when the UI recovers,
            # and the ledger marker keyed on the old id then answers about
            # nothing -- which erased the unsaved state just as surely as
            # pruning the marker itself did (#733 review). Retention lasts
            # until the next complete refresh, so a view that really closed
            # during a lossy walk is still released promptly.
            current = set(views)
            if complete:
                self._ids_by_object = {
                    key: vid for key, vid in self._ids_by_object.items()
                    if key in current
                }
            alive: dict[str, TargetRecord] = {}
            for bv in views:
                view_id = self._ids_by_object.get(bv)
                if view_id is None:
                    view_id = str(self._next_id)
                    self._next_id += 1
                    self._ids_by_object[bv] = view_id

                session_id = view_session_key(bv)
                try:
                    filename = str(getattr(bv.file, "filename", "")) if bv.file else ""
                except Exception:
                    filename = ""

                project_file_id = project_path = project_name = ""
                pf = _project_file_of(bv)
                if pf is not None:
                    try:
                        project_file_id = str(pf.id)
                        project_name = str(pf.name)
                        project_path = project_ops.ProjectManager.path_in_project(pf)
                    except Exception:  # noqa: BLE001 - a view BN cannot describe is not a project target
                        project_file_id = project_path = project_name = ""
                # After a first save BN still names the RAW project file;
                # the database file this bridge created wins.
                binding = self._project_bindings.get(view_id)
                if binding is not None:
                    project_file_id, project_path = binding
                    project_name = project_path.rsplit("/", 1)[-1]

                alive[view_id] = TargetRecord(
                    view_id=view_id,
                    view=bv,
                    session_id=session_id,
                    filename=filename,
                    basename=os.path.basename(filename) if filename else "",
                    view_name=self._view_name(bv),
                    project_file_id=project_file_id,
                    project_path=project_path,
                    project_name=project_name,
                )

            self._records = alive
            # Prune dirty markers for views that left the open set WITHOUT
            # going through forget() -- a GUI tab the user closed never reaches
            # the `bn close` path, so without this its stable view_id (and its
            # "unsaved" answer) would leak for the process lifetime (#713).
            # `alive` is the current open set, rebuilt from handle-keyed strong
            # refs (#586), so a view that is STILL open and still unsaved keeps
            # its marker across any number of refreshes (#606).
            #
            # ONLY on a complete snapshot. A UI query that raises mid-walk
            # makes a still-open tab invisible, and pruning off that snapshot
            # DESTROYED the record of unsaved work on a view nobody closed --
            # permanently, since nothing re-marks it, so the answer stayed a
            # confident `unsaved: false` after the UI recovered (#733
            # review). Retaining a marker for a tab that really did close costs
            # one stale `unsaved: true` until the next complete refresh, which
            # is the recoverable direction: the same rule the socket sweep
            # follows (#618).
            if complete:
                self._dirty_view_ids &= set(alive)
                # Same rule, same reason: bounded by the live record ids, and
                # ONLY on a complete snapshot -- pruning off a lossy walk would
                # drop the backing-database path of a view nobody closed, and
                # restart would then reopen its raw bytes (#753 review).
                self._database_paths = {
                    vid: path for vid, path in self._database_paths.items()
                    if vid in alive
                }
                self._database_identities = {
                    vid: ident for vid, ident in self._database_identities.items()
                    if vid in alive
                }
                self._exports = {
                    vid: paths for vid, paths in self._exports.items() if vid in alive
                }
                self._session_annotations = {
                    vid: ledger for vid, ledger in self._session_annotations.items()
                    if vid in alive
                }
                self._project_bindings = {
                    vid: binding for vid, binding in self._project_bindings.items()
                    if vid in alive
                }
                # The provenance verdicts and open-time annotation records,
                # keyed on the file session id so a GUI tab's transient wrapper
                # cannot lose one; pruned here (same complete-snapshot rule)
                # since nothing else drops a closed view's entry.
                open_sessions = {record.session_id for record in alive.values()}
                for verdicts in (_source_verified, _opened_annotations):
                    for key in [k for k in verdicts if k not in open_sessions]:
                        del verdicts[key]
            active = focused
            if active is None and len(self._records) == 1:
                active = next(iter(self._records.values())).view
            selectors = self._compute_selectors(self._records)

            result = []
            for view_id in sorted(self._records, key=lambda item: int(item)):
                record = self._records[view_id]
                view = record.view
                result.append(
                    {
                        "target_id": record.target_id(),
                        "view_id": record.view_id,
                        "session_id": record.session_id,
                        "filename": record.filename,
                        "basename": record.basename,
                        "selector": selectors[view_id],
                        "selector_reason": (
                            "No filename or path suffix uniquely selects this "
                            "view among the open targets; use its full target_id."
                            if selectors[view_id] == record.target_id() else None
                        ),
                        "view_name": record.view_name,
                        "active": _same_view(view, active),
                        # Per-target analysis state so `target list` can flag a
                        # --quick or restore-failed (#458) unanalyzed view without a
                        # per-target lookup.
                        "analyzed": (
                            view not in _quick_loaded_views
                            and view not in _unanalyzed_views
                        ),
                        "analysis_state": (
                            "quick" if view in _quick_loaded_views
                            else "unanalyzed" if view in _unanalyzed_views
                            else "full"
                        ),
                        # #733: the committed-but-unsaved ledger, published on
                        # the READ path. It was reachable only by `close` (the
                        # destructive op) or `py exec`, so "is it safe to close
                        # this bridge?" had no read-only answer. `unsaved` is this
                        # bridge's ledger; `engine_modified` is BN's generic bit,
                        # which does NOT flip for our verified writes and also
                        # covers analysis churn, so the two stay separate.
                        "unsaved": view_id in self._dirty_view_ids,
                        "engine_modified": _view_engine_modified(view),
                        # #753: the database that BACKS this view's analysis when
                        # it is not the file `filename` names -- i.e. after a save
                        # that re-homed and then restored the live filename. null
                        # when this view's analysis is not backed by a separate
                        # database, so a consumer can tell "no database" from
                        # "database unknown" without inspecting paths.
                        "database_path": self._database_paths.get(view_id),
                        # #1036 item 5: the files this bridge EXPORTED this view
                        # to (`bn save <path>` anywhere but its own database).
                        # Never the restart identity -- that is
                        # `database_path` above -- so a reader can tell where
                        # later saves go from where copies were written.
                        "exports": list(self._exports.get(view_id, {})),
                        # Whether the database this view was restored from (a
                        # sidecar/cache preferred over the raw path, or an
                        # explicitly named .bndb judged against its sibling raw
                        # file) was verified against the raw file's content at
                        # load: true/false, or null for a view no database was
                        # judged for (a raw load, a database with no record or
                        # no sibling). The load note is one-shot; this is not.
                        "source_verified": _source_verified.get(record.session_id),
                        # Empty for a view not loaded through
                        # a project.
                        "project_file_id": record.project_file_id,
                        "project_path": record.project_path,
                        "project_name": record.project_name,
                    }
                )
            return result

    def resolve(self, selector: str | None):
        return self.resolve_with_snapshot(selector)[0]

    def resolve_with_snapshot(self, selector: str | None):
        """``(view, targets)`` from ONE ``refresh()``.

        #775: a caller that needs both the resolved view AND the target listing
        used to call `resolve()` (which refreshes internally) and then
        `refresh()` again, taking TWO snapshots of GUI state. That is not a
        perf wart -- a load or close landing between them makes the two
        disagree, so `target info` could resolve against one set of open
        targets and then describe a different one, reporting a record for a
        target the final listing no longer contains. Both answers now come from
        the same sample. `resolve()` is the one-value shim so no existing caller
        changes, and the matching logic has exactly one implementation.
        """
        targets = self.refresh()
        if not targets:
            raise RuntimeError("No BinaryView targets are open")

        if selector in (None, "", "active"):
            active = self._default_view(targets)
            if active is None:
                raise RuntimeError(_format_no_active_target_error(targets))
            return active, targets

        with self._lock:
            matches = self._matching_records(self._records, selector)

        if not matches:
            raise RuntimeError(_format_unknown_target_error(selector, targets))
        if len(matches) > 1:
            selectors_by_view = {t["view_id"]: t["selector"] for t in targets}
            candidates = ", ".join(
                selectors_by_view.get(record.view_id, record.target_id())
                for record in matches
            )
            # #996 re-dogfood: the candidates as the shared `-t` rows too, so
            # the refusal hands over selectors that each resolve to ONE target
            # (a CLI command with a positional selector re-spells them).
            matched = {record.view_id for record in matches}
            rows = [target_row(t) for t in targets if t.get("view_id") in matched]
            raise RuntimeError("\n".join([
                f"Ambiguous target selector: {selector!r} matches {len(matches)} targets ({candidates})",
                *self._pairing_notes({
                    record.view_id: record for record in matches
                }),
                "Filename aliases (including `.bndb`-stripped names) match "
                "more than one open view; only a valid recorded save pairing "
                "can prefer its original raw view.",
                "Matching targets:",
                *rows,
            ]))
        return matches[0].view, targets

    def pin_destructive_target(self, op_name: str, selector: Any) -> str | None:
        """Gate a destructive op that named no target, and pin what it may act on.

        ``resolve()`` keeps a focused-tab convenience for None / "" / "active"
        (a GUI user's `bn save` should not have to spell out the tab they are
        looking at). For an op that overwrites or destroys state that
        convenience is a footgun for every raw protocol client -- a bare
        ``save_database`` / ``batch_apply`` / ``py_exec`` on a multi-tab GUI
        bridge silently acted on whichever tab had focus, and the wire value
        ``""`` meant 'the focused tab' here while meaning 'error' on close
        (#688). Hosted once, driven by ``destructive=True`` in the op registry.

        Returns the pinned selector the caller must forward instead of the
        volatile one, or None when the request already names a concrete
        target. Counting is not enough on its own: the handler resolves the
        selector AGAIN, later, and for a ``lock="none"`` op outside the gate's
        lock entirely -- so a close/load between the two landed the operation
        on a different binary with the count check green (#736 review, P1).
        The pin is a ``PinnedTarget``, which ``_matches_record`` resolves by
        exact ``target_id`` and by nothing else, so a replaced view
        fails as an unknown selector instead of being substituted -- the same
        trade the CLI's ``_implicit_target`` makes (#690 R3) and the same
        snapshot discipline ``_resolve_sole_target_for_close`` follows.

        Nothing implicit is ever forwarded unbound (#736 review round 2): an
        explicit-but-empty selector is refused here rather than left to each
        handler (``py_exec`` and ``go_rename`` have no such check, so theirs
        fell through to the focused tab), and an empty snapshot is refused
        here rather than trusted to raise later (a concurrent load between the
        count and the handler's resolve made that assumption false).

        ``strict=True`` for the same reason the close gate uses it: a per-tab
        UI exception makes ``refresh()`` silently lossy, and a count that hid
        the second open tab would wave the request through.
        """
        if isinstance(selector, str) and not selector.strip():
            raise RuntimeError(
                f"{op_name}: empty target selector; pass a selector from "
                "list_targets or omit the target entirely. An unset shell "
                "variable must not resolve to whichever view happens to be "
                "focused."
            )
        if selector not in (None, "active"):
            return None
        targets = self.refresh(strict=True)
        if not targets:
            raise RuntimeError("No BinaryView targets are open")
        if len(targets) == 1:
            return PinnedTarget(targets[0]["target_id"])
        raise RuntimeError(
            format_multi_target_hint(
                f"{op_name} needs an explicit target when multiple targets "
                f"are open ({len(targets)}): it overwrites or destroys state, "
                "so the focused-tab default is not honored for it.",
                targets,
            )
        )


class BridgeHandler(socketserver.StreamRequestHandler):
    def _write_response(
        self,
        encoded: bytes,
        *,
        op: str | None = None,
        request_id: str | None = None,
    ) -> None:
        try:
            self.wfile.write(encoded)
        except OSError as exc:
            if exc.errno not in {errno.EPIPE, errno.ECONNRESET}:
                raise
            details = []
            if op:
                details.append(f"op={op}")
            if request_id:
                details.append(f"id={request_id}")
            suffix = f" ({', '.join(details)})" if details else ""
            bn.log_warn(f"BN Agent Bridge client disconnected before response could be delivered{suffix}")

    def _encode_response(
        self,
        response: dict[str, Any],
        *,
        op: str | None = None,
        request_id: str | None = None,
    ) -> bytes:
        """Serialize a response, never letting a failure escape and silently kill
        the handler thread (#250).

        Serialization runs outside the dispatch lock and outside dispatch's
        try/except, so a response that aliases a live BN/shared mapping mutated by
        a concurrent read can raise ``RuntimeError: dictionary changed size during
        iteration`` mid-encode (``sort_keys=True`` iterates every nested dict).
        That race is transient, so retry once -- the racing mutation has usually
        completed by then -- and only if it still fails, degrade to a clean
        ``{ok: false}`` error instead of dropping the connection with no response.
        """
        identity = getattr(
            getattr(getattr(self, "server", None), "bridge", None),
            "bridge_identity",
            None,
        )
        if identity is not None:
            response = {**response, "bridge_identity": dict(identity)}
        # #825 item 2: echo the request's `id` (forward-compat). It was already
        # threaded to this method for cancel tracking and disconnect logging but
        # never emitted, so a client could not correlate a response with the
        # request that produced it from the body alone. The current transport is
        # one request per connection, so nothing NEEDS it today -- which is
        # exactly why it is cheap to add now and expensive to retrofit once a
        # multiplexing client exists. Emitted only when the request supplied
        # one, so a request without an `id` keeps its byte-identical response.
        if request_id is not None:
            response = {**response, "id": request_id}
        for attempt in (1, 2):
            try:
                return json.dumps(response, sort_keys=True, default=str).encode("utf-8")
            except Exception as exc:  # noqa: BLE001 - any encode failure must not kill the thread
                if attempt == 1:
                    continue
                # The fallback path must itself be exception-proof: if computing the
                # detail or logging it raised, the thread would die silently -- the
                # exact failure mode this method exists to prevent (#250).
                try:
                    detail = _serialize_error(exc)
                except Exception:  # noqa: BLE001
                    detail = "unserializable error"
                try:
                    ident = ", ".join(
                        p for p in (f"op={op}" if op else "", f"id={request_id}" if request_id else "") if p
                    )
                    bn.log_error(
                        f"BN Agent Bridge could not serialize a response ({ident}): {detail}"
                    )
                except Exception:  # noqa: BLE001
                    pass
                fallback = _json_response(
                    ok=False, error=f"response serialization failed: {detail}"
                )
                if identity is not None:
                    fallback["bridge_identity"] = dict(identity)
                return json.dumps(
                    fallback,
                    sort_keys=True,
                    default=str,
                ).encode("utf-8")
        # Unreachable (the loop returns on both attempts); a static last resort.
        return b'{"error": "response serialization failed", "ok": false}'

    def handle(self):  # pragma: no cover - exercised from CLI
        # #612: authenticate the peer BEFORE reading or dispatching anything. A
        # uid mismatch (another local user connecting to our socket) is refused
        # with a clean JSON error and dispatch is never reached.
        peer_error = _check_peer_credentials(self.connection)
        if peer_error is not None:
            with contextlib.suppress(Exception):
                bn.log_warn(f"BN Agent Bridge rejected connection: {peer_error}")
            encoded = self._encode_response(_json_response(ok=False, error=peer_error))
            self._write_response(encoded)
            return
        raw = self.rfile.readline(MAX_REQUEST_BYTES)
        if not raw:
            return
        op = None
        request_id = None
        # Default: a request whose envelope never parsed stamps the idle clock,
        # so an unreadable request can never be treated as a free probe (#756).
        idle_probe = False
        # Idle-reaper and stop-drain accounting: count EVERY non-empty request
        # through the response write (leave_request runs in the finally, after
        # the write), so the bridge is never deemed idle mid-response -- including
        # for malformed requests, which get an error response but no dispatch. The
        # getattr fallbacks keep the SimpleNamespace test fakes (and a GUI server
        # without these methods) working: no bridge -> no accounting.
        bridge = getattr(getattr(self, "server", None), "bridge", None)
        enter_request = getattr(bridge, "_enter_request", None)
        leave_request = getattr(bridge, "_leave_request", None)
        counted = enter_request is not None
        admitted = enter_request(self.server) if counted else True
        try:
            if len(raw) == MAX_REQUEST_BYTES and not raw.endswith(b"\n"):
                response = _json_response(ok=False, error="request too large")
            else:
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # Invalid UTF-8 bytes raise UnicodeDecodeError, NOT JSONDecodeError;
                    # without catching it the worker thread died with no response and
                    # the client saw a misleading "empty response" (shared upstream bug).
                    response = _json_response(ok=False, error="Invalid JSON request")
                else:
                    if not isinstance(payload, dict):
                        response = _json_response(
                            ok=False, error="Invalid request: expected a JSON object"
                        )
                    else:
                        op = payload.get("op")
                        request_id = payload.get("id")
                        # #756: a caller-declared liveness probe still counts as
                        # in-flight, but must not restart the idle window. Read
                        # here (not in dispatch) because a refused/erroring probe
                        # must be exempt too, and default to stamping for any
                        # request whose envelope never parsed.
                        idle_probe = payload.get("idle_probe") is True
                        expected_identity = getattr(bridge, "bridge_identity", None)
                        actual_identity = payload.get("_bridge_identity")
                        # #992: a cancel stamped with a retired predecessor's
                        # identity is dispatched to THAT predecessor, the only
                        # bridge whose requests it may mark.
                        dispatcher = bridge
                        if (
                            expected_identity is not None
                            and actual_identity != expected_identity
                        ):
                            route = getattr(bridge, "_predecessor_for_cancel", None)
                            dispatcher = (
                                route(op, actual_identity) if route is not None else None
                            )
                        if not admitted:
                            response = _json_response(
                                ok=False, error="bridge is shutting down")
                        elif dispatcher is None:
                            response = _json_response(
                                ok=False,
                                error=(
                                    "bridge identity mismatch: "
                                    f"expected {expected_identity!r}, "
                                    f"received {actual_identity!r}; "
                                    "request was not dispatched"
                                ),
                            )
                        else:
                            begin_request = getattr(
                                bridge, "_begin_request", lambda _request_id: None
                            )
                            end_request = getattr(
                                bridge, "_end_request", lambda _request_id: None
                            )
                            is_cancelled = getattr(
                                bridge,
                                "_is_request_cancelled",
                                lambda _request_id: False,
                            )
                            begin_request(request_id)
                            try:
                                with _request_cancel_context(
                                    lambda: is_cancelled(request_id)
                                ):
                                    response = dispatcher.dispatch(payload)
                            finally:
                                end_request(request_id)
            encoded = self._encode_response(response, op=op, request_id=request_id)
            self._write_response(encoded, op=op, request_id=request_id)
        finally:
            if counted and leave_request is not None:
                leave_request(stamp_activity=not idle_probe)


class ThreadedUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(
        self, socket_path: str, handler, bridge, *, bind_and_activate: bool = True
    ):
        self.bridge = bridge
        super().__init__(socket_path, handler, bind_and_activate=bind_and_activate)


# _STRING_TYPE_NAMES moved to read_misc.py with the strings op (#33).
# _VAR_DRIFT_OPS moved to mutation_engine.py with the mutation cluster (#33).


# Both predicates now live in _shared so `target info` and `function list
# --named/--unnamed` cannot drift apart (#653.4). Kept as module-local aliases
# because the bridge and its tests reference these names.
_is_auto_function_name = is_auto_function_name


def _is_go_rename_auto_name(name: str, address: int) -> bool:
    """Whether a Go recovered name may replace the current BN name."""
    return name == f"sub_{address:x}" or name.startswith("nullsub_")


def _disclose_go_rename_skips(
    result: dict[str, Any],
    *,
    skipped_already_named: int = 0,
    skipped_interior_pc: int = 0,
) -> dict[str, Any]:
    """Attach the two #818-review skip buckets `go rename` used to drop silently.

    `skipped_user_named` (a function at the pcln address the user named) was the
    only skip reason this op ever disclosed, so the two other ways a DEFINED row
    can fail to become a candidate left the envelope asserting `defined_count: N`
    beside `go_renamed_candidates: 0` with nothing accounting for N:

    * ``skipped_interior_pc`` -- no BN function STARTS at the pcln address; it
      resolves only by CONTAINMENT (#818), and the recovered name belongs to the
      start the view does not have, so it is never applied;
    * ``skipped_already_named`` -- the function at that start already carries the
      recovered name (the idempotent re-run, which used to be invisible).

    Present only when non-zero, the listing envelope's own convention, so the
    common envelope keeps the key set every consumer already parses.
    """
    if skipped_already_named:
        result["skipped_already_named"] = skipped_already_named
    if skipped_interior_pc:
        result["skipped_interior_pc"] = skipped_interior_pc
    return result


_IMPORT_SYMBOL_TYPE_NAMES = IMPORT_SYMBOL_TYPE_NAMES
_is_imported_function = is_imported_function


def _segment_entries(bv) -> list[dict[str, Any]]:
    """Segment map (r/w/x ranges) for `target info --verbose` (F21)."""
    entries = []
    for seg in getattr(bv, "segments", None) or []:
        start = int(getattr(seg, "start", 0))
        end = int(getattr(seg, "end", 0))
        entries.append({
            "start": hex(start),
            "end": hex(end),
            "length": end - start,
            "readable": bool(getattr(seg, "readable", False)),
            "writable": bool(getattr(seg, "writable", False)),
            "executable": bool(getattr(seg, "executable", False)),
        })
    return entries


def _function_name_summary(bv) -> dict[str, int]:
    """Function-count breakdown for `target info` (#122): own functions split
    into named vs auto-named (sub_<hex>), with import/extern stubs (whose names
    come from relocations) in a separate bucket so they don't inflate "named".
    Reflects whatever functions analysis has discovered so far."""
    functions = list(getattr(bv, "functions", []) or [])
    # #757/#793 review: BN can hold two records for one start address, and one
    # address is one function -- `function list` collapses them. Counting the RAW
    # records here made `target info` (and the `target` block inside `evidence
    # orient`) state a different total from `function list --count` for the same
    # view, so the same collapse runs here and the count it dropped is disclosed.
    #
    # BOTH counts, not just the collapse: `duplicate_starts_unresolved` is the
    # second half of the same disclosure (an address whose records could not be
    # ranked by extent, so both were kept) and dropping it here published the
    # reason on one surface while suppressing it on the other, with the two
    # agreeing on every number -- the shape where a reader concludes the larger
    # count is a phantom rather than an unresolved conflict (#757 review).
    # This summary counts EVERY retained record (it has no row filter of its
    # own), so the counts are taken against the whole kept population.
    functions, collapse = read_listing._collapse_duplicate_starts(functions)
    collapsed_starts, unresolved_starts = collapse.counts(functions)
    total = len(functions)
    named = imported = 0
    imported_obj_names: set[str] = set()
    for fn in functions:
        if _is_imported_function(fn):
            imported += 1
            sym = getattr(fn, "symbol", None)
            raw = str(getattr(sym, "raw_name", "") or "")
            if raw:
                imported_obj_names.add(raw)
            continue
        name = str(getattr(fn, "name", "") or "")
        if name and not _is_auto_function_name(name):
            named += 1
    # #478: callable GOT slots (JUMP_SLOT-relocated) that BN never turned into a
    # PLT-stub function object still count as imported functions -- otherwise a
    # target whose PLT recovery failed reports zero imports and reads as
    # stripped/static, wrongly steering vulnerability triage away from import-first sink
    # enumeration. Union by name so a well-analyzed binary (slot + its function
    # object both present) is not double-counted. The bv.functions partition
    # (named/unnamed) is unchanged -- those slots have no function object.
    extra_callable = read_misc._callable_import_slot_names(bv) - imported_obj_names
    summary = {
        "function_count": total,
        "named_function_count": named,
        "unnamed_function_count": total - named - imported,
        "imported_function_count": imported + len(extra_callable),
    }
    if collapsed_starts:
        # Present only when a collapse happened, the listing envelope's own
        # convention, so a consumer that sees fewer functions than BN records can
        # tell why and that the retained row carries the LARGER extent.
        summary["duplicate_starts_collapsed"] = collapsed_starts
    if unresolved_starts:
        # The other half, on the same block: `function list` discloses this and
        # `target info` did not, so an agent comparing the two read an unresolved
        # conflict as a plain duplicate -- "the larger extent won" -- when the
        # extents ranked nothing (one unreadable, or two the same) and both
        # records are still live.
        summary["duplicate_starts_unresolved"] = unresolved_starts
    return summary


class BinaryNinjaBridge:
    def __init__(self, instance_id: str | None = None):
        self.instance_id = instance_id
        self.instance_token = str(uuid.uuid4())
        self._started_at = datetime.now(timezone.utc).isoformat()
        # #1076: the BN_* settings this bridge runs under, taken once here so the
        # registry publishes what the process actually started with rather than
        # whatever a plugin later wrote into os.environ. `session restart`
        # replays them, because the restart's caller is often another shell or
        # agent whose environment never had them. CLI-only keys are left out
        # by the shared rule (bridge_env).
        self._bn_environment: dict[str, str] = recorded_environment(os.environ)
        # Credential keys that were set: names only, never values.
        self._bn_env_withheld: list[str] = withheld_keys(os.environ)
        self._project_roots: set[str] = set()
        self._load_jobs_lock = threading.Lock()
        self._load_jobs: dict[str, dict[str, Any]] = {}
        # Detached load workers, so stop() can join what it is able to (#694).
        self._load_job_threads: dict[str, threading.Thread] = {}
        # Teardown latch (#694). A detached load worker started by
        # load_binary_async can outlive stop(); every registry publication takes
        # this lock and honours the latch, so it either lands before teardown and
        # is removed by it, or is skipped. NEVER acquired while holding
        # _load_jobs_lock -- stop() latches, then refuses queued jobs.
        self._teardown_lock = threading.Lock()
        self._stopped: bool = False
        self.targets = TargetManager()
        self.ctx = BridgeContext(self.targets)
        self.socket_path = bridge_socket_path(instance_id)
        self.registry_path = bridge_registry_path(instance_id)
        self._server: ThreadedUnixServer | None = None
        self._thread: threading.Thread | None = None
        # Whether stop() has already removed this bridge's socket/registry/log.
        # The one-shot arm that keeps a second stop() from deleting a successor's
        # files (#799).
        self._instance_state_released: bool = False
        self._target_lock = _ReadWriteLock()
        # Serializes write operations. Long chunked writers can hold this gate
        # while releasing _target_lock between chunks so reads stay responsive.
        # It records its holder and waiters so a queued writer is observable
        # (`write_gate_status`) and refusable (`no_wait`) rather than silent (#976).
        self._write_gate = _WriteGate()
        # At most one open project per bridge; the manager owns
        # the BN handle and the file-selector grammar.
        self.projects = project_ops.ProjectManager()
        self._request_state_lock = threading.Lock()
        self._requests_drained = threading.Condition(self._request_state_lock)
        self._request_threads: dict[threading.Thread, int] = {}
        self._active_requests: set[str] = set()
        self._cancelled_requests: set[str] = set()
        self._shutdown_event = threading.Event()
        # Idle reaper (headless only, opt-in via BN_IDLE_TIMEOUT). `_inflight` is a
        # server-generated counter of requests being served -- raised at admission
        # and lowered only after the response is written, independent of the client
        # request id -- so idle is never miscounted mid-response or for id-less
        # requests. `_last_activity` (monotonic) is stamped when a request finishes.
        # `_shutting_down` latches on explicit stop as well as idle expiry;
        # admission and either shutdown decision share _request_state_lock.
        self._inflight: int = 0
        self._shutting_down: bool = False
        self._last_activity: float = time.monotonic()
        # Retired GUI bridges this one succeeded (`succeed`), held weakly: a
        # request one of them admitted may still be running, and a cancel for it
        # now arrives HERE, on the socket path it used to own (#992). Weak, so a
        # retired bridge -- and the views its manager pins -- is released once
        # its last request has finished.
        self._predecessors: list[weakref.ref[BinaryNinjaBridge]] = []

    def succeed(self, predecessor: BinaryNinjaBridge) -> None:
        """Take over a retired GUI bridge's per-view state before serving.

        The tabs outlive a "Restart Bridge", and so can the old bridge's
        requests: `stop()`'s drain is bounded, so a write it admitted can still
        be running -- and commit -- after this bridge answers. The ledger moves
        with `TargetManager.succeed`. The write gate and the target lock move as
        the SAME objects, because what they serialize is access to those views,
        not to a bridge: two bridges each holding their own let a late write
        from the old one run alongside a write -- or a read -- on the new one
        against the same view (#992). A write still holding them delays this
        bridge's writes and reads exactly as it would have delayed the old
        bridge's; `write_gate_status` and BN_NO_WAIT name it as the holder, and
        a cancel for it reaches it through this bridge's socket
        (`_predecessor_for_cancel`).
        """
        self.targets.succeed(predecessor.targets)
        self._write_gate = predecessor._write_gate
        self._target_lock = predecessor._target_lock
        self.projects = predecessor.projects
        self._predecessors = [weakref.ref(predecessor)] + [
            ref for ref in predecessor._predecessors if ref() is not None
        ]

    def _predecessor_for_cancel(self, op: Any, identity: Any) -> BinaryNinjaBridge | None:
        """The live predecessor a `cancel_request` stamped with *identity* is for.

        A client whose request outlived a GUI "Restart Bridge" cancels it with
        the identity it sent the request under, to the socket path the
        successor now listens on (#992). The cancel is dispatched to that
        predecessor alone, so it can mark only the requests that bridge
        admitted -- never a same-id request on this bridge or another
        predecessor. Any other op under a predecessor's identity is refused.
        """
        if op != "cancel_request":
            return None
        for ref in self._predecessors:
            bridge = ref()
            if bridge is not None and identity == bridge.bridge_identity:
                return bridge
        return None

    @property
    def bridge_identity(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "pid": os.getpid(),
            "token": self.instance_token,
        }

    def _socket_is_live(self) -> bool:
        """Whether something is currently accepting connections on our socket path."""
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.2)
        try:
            probe.connect(str(self.socket_path))
        except OSError:
            return False
        finally:
            with contextlib.suppress(OSError):
                probe.close()
        return True

    def start(self):  # pragma: no cover - requires GUI runtime
        ensure_private_dir(self.socket_path.parent)
        if self.socket_path.exists():
            # A stale socket file from a crashed bridge is safe to clear, but a
            # live one belongs to another bridge instance; unlinking it would
            # silently orphan that bridge on an unlinked inode.
            #
            # The two evidences are ASYMMETRIC, and each covers the other's
            # wrong answer:
            #
            # * A FAILED connect() is not proof of absence -- a socket bound
            #   but not yet past `listen` refuses exactly like a leftover file,
            #   and every bridge passes through that state coming up -- so the
            #   kernel's own list of bound paths decides that direction
            #   (#618/#726).
            # * A SUCCESSFUL connect() IS proof of presence, and it outranks a
            #   negative listing answer, because the listing records the name
            #   `bind` was GIVEN: a listener renamed onto this path is
            #   reachable here and appears in the listing under its original
            #   basename, where the lookup filters it out and answers False.
            #   Base refused that case on the connect alone; dropping the
            #   connect would have unlinked a reachable endpoint and left its
            #   owner serving with no pathname.
            #
            # So: refuse on either positive, and unlink only when BOTH say
            # nothing is there.
            bound = path_has_bound_socket(self.socket_path)
            live = self._socket_is_live()
            # `None` means unknowable. Where the listing EXISTS that is a fact
            # about this path and the file is kept. Where it does not exist at
            # all (Darwin/BSD) every path answers None, and the strong rule
            # would make this bridge permanently unstartable on its OWN fixed
            # socket path after one unclean shutdown, with no in-tool recovery
            # (`instance gc` retains on an unprovable answer too). A sweep can
            # skip a file forever at no cost; the process that must BIND that
            # exact path cannot -- so there the connect() above is the whole
            # answer, exactly as it was at base.
            unprovable = bound is None and bound_socket_listing_available()
            if live or bound or unprovable:
                if live:
                    detail = "another bridge is already serving there"
                elif bound:
                    detail = ("something is bound there but is not accepting yet "
                              "(a bridge starting up, or one whose backlog is full)")
                else:
                    detail = ("nothing could be proved about it: the kernel's bound-socket "
                              "listing could not represent this path")
                raise RuntimeError(
                    f"Refusing to displace the socket at {self.socket_path}: {detail}. "
                    "Remove the file by hand only after verifying no bridge owns it."
                )
            self.socket_path.unlink()

        # Everything after the bind can fail -- the bind and the listen below are
        # taken as two explicit steps so that a failure between them lands here,
        # the thread can refuse to start, and _write_registry() touches the disk.
        # start() used to leave the bound socket and its serve_forever daemon
        # thread behind on any such failure, and no handle could reap them:
        # start_headless publishes the module global only after start() returns
        # and _stop_bridge() early-returns on None (#800). Roll the half-started
        # bridge back and report the ORIGINAL failure, never a teardown error.
        #
        # The rollback deliberately does NOT go through stop(). stop() assumes a
        # bridge that served: its BaseServer.shutdown() waits on an event only
        # serve_forever() ever sets, so routing a failure that happened before
        # the serve loop existed there would hang start() forever instead of
        # raising -- a worse outcome than the leak it replaced. And the registry
        # and the log are the SPAWN's, not start()'s: _write_registry() publishes
        # atomically (temp file + replace) and so has either not touched the
        # registry at all when it raises, or already succeeded, and the log is
        # the one `bn` is holding open to diagnose this very failure. Unlinking
        # either would destroy a previous incarnation's crash trail, or the
        # diagnostic for the failure being reported, for no gain. What start()
        # actually created is the bound socket file and -- maybe -- a serve loop.
        server = None
        holds_bind = False
        serving = False
        try:
            # The bind and the listen are taken in two explicit steps. The
            # constructor would do the pair itself and, when the second one
            # fails, call server_close() ITSELF -- giving the bind up inside the
            # constructor, before the rollback below can unlink, so a successor
            # that took the freed path in between would have its socket deleted
            # (#799). Held apart, the bind is still ours when that unlink runs;
            # and `holds_bind` is set only once bind() has succeeded, so a bind
            # that never happened leaves the path alone.
            server = ThreadedUnixServer(
                str(self.socket_path), BridgeHandler, self, bind_and_activate=False
            )
            server.server_bind()
            holds_bind = True
            server.server_activate()
            self._server = server
            # A fresh bind owns the discovery files again, so re-arm the one-shot
            # (#799): the stop() that ends THIS bind must still remove them. Re-arming
            # is safe because only start() does it, and start() binds only while no
            # socket file is in the way -- so from here to the stop() that releases
            # this bind, no successor can have taken the paths (a successor's start()
            # refuses to displace ours, see above).
            #
            # The rollback below clears `_server` again when start() fails, so a
            # stop() that reaches an instance whose start() never returned takes
            # #799's `_server is None` early return: what this bind owns is the
            # socket file the rollback already removed, and the registry and the log
            # belong to the spawn.
            self._instance_state_released = False
            with self._request_state_lock:
                self._shutting_down = False
            # #612: tighten the freshly-bound socket to owner-only. Even with the
            # peercred check this is defense-in-depth (a wrong-uid peer can't even
            # connect() to a 0o600 socket owned by us). Best-effort-with-warning: a
            # platform that ignores Unix modes just keeps whatever bind() produced,
            # but a chmod that actively FAILS is not swallowed -- on non-Linux, where
            # the SO_PEERCRED peer check is skipped, this socket mode is the primary
            # cross-user boundary, so a failure to restrict it must be surfaced (#612
            # follow-up) rather than silently serving a world-accessible socket.
            try:
                os.chmod(self.socket_path, 0o600)
            except OSError as exc:
                bn.log_warn(
                    f"BN Agent Bridge: could not restrict socket {self.socket_path} "
                    f"to owner-only 0o600 ({exc}); on a platform without the "
                    "SO_PEERCRED peer check this socket may be reachable by other users"
                )
            self._thread = threading.Thread(target=server.serve_forever, daemon=True)
            self._thread.start()
            serving = True
            self._write_registry()
        except BaseException:
            if serving:
                # serve_forever() reads the shutdown request before it polls, so
                # this also covers a thread still between start() and its first
                # poll: it exits without ever accepting a connection.
                with contextlib.suppress(Exception):
                    server.shutdown()
            # Unlink the socket path BEFORE server_close() gives the bind up, in
            # the #799 order stop() documents: a successor can only take these
            # paths once they are free, and nothing after this line unlinks
            # anything, so the file removed here is provably the one this bind
            # made rather than a successor's. shutdown() above stops the loop
            # without releasing the bind -- server_close() is what does that, so
            # the path is still ours while this runs. `holds_bind` gates it: a
            # path this start() never bound is not ours to remove. start()
            # cleared whatever sat at this path before binding it (only after
            # proving nothing owned it), so a file at it is ours; the registry
            # and the log above are the spawn's and are left alone.
            if holds_bind:
                with contextlib.suppress(OSError):
                    self.socket_path.unlink()
            if server is not None:
                with contextlib.suppress(Exception):
                    server.server_close()
            # Clear the handle as well. The listener is closed by now, and a
            # stop() on this instance would otherwise take #799's release path
            # (unlinking the spawn's registry and log, which start() never owned)
            # and then block forever in BaseServer.shutdown(), waiting on a serve
            # loop that never ran.
            self._server = None
            raise
        bn.log_info(f"BN Agent Bridge listening on {self.socket_path}")

    def stop(
        self, *, load_join_timeout: float = 2.0, request_drain_timeout: float = 2.0
    ) -> dict[str, Any]:
        """Stop admission, drain received requests, then release this bind.

        The request budget is shared by all handlers and includes response writes.
        Zero skips the drain for emergency teardown; zero both timeouts to skip
        load-worker joins too. A request calling stop cannot wait for itself:
        it remains explicitly unfinished in the returned verdict.
        """
        main_thread_stop = ui is not None and is_main_thread()
        if main_thread_stop:
            # GUI handlers and load workers can be waiting for this very thread.
            # Never wait for them here; report the skipped drain, not a timeout.
            request_drain_timeout = 0
            load_join_timeout = 0
        deadline = time.monotonic() + max(0.0, request_drain_timeout)
        with self._requests_drained:
            self._shutting_down = True
        # Lock order remains teardown -> load-jobs (#694). Do not hold either
        # lock while draining: an admitted handler may need them to finish.
        with self._teardown_lock:
            self._stopped = True
            self._refuse_queued_load_jobs_locked()
            server = self._server
        # Stop accepting connections, but retain the bind and discovery files
        # throughout the drain. Already accepted readers will refuse new work.
        if server is not None:
            with contextlib.suppress(Exception):
                server.shutdown()
        with self._requests_drained:
            own_requests = self._request_threads.get(threading.current_thread(), 0)
            while self._inflight > own_requests:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._requests_drained.wait(remaining)
            verdict = {
                "requests_drained": self._inflight == 0,
                "unfinished_requests": self._inflight,
                "request_drain_timed_out": (
                    self._inflight > own_requests and not main_thread_stop
                ),
                "caller_inflight": own_requests > 0,
            }
            if main_thread_stop:
                verdict["request_drain_skipped"] = "gui_main_thread"
        if not verdict["requests_drained"]:
            with contextlib.suppress(Exception):
                bn.log_warn(
                    "BN Agent Bridge stopping with unfinished requests: "
                    f"{json.dumps(verdict, sort_keys=True)}"
                )
        with self._teardown_lock:
            # A concurrent zero-budget stop may already have released this bind.
            # Never let a late drainer touch a successor's files (#799).
            if self._server is server:
                self._release_own_instance_state_locked()
                self._server = None
            else:
                server = None
        # Unlink BEFORE releasing the bind. Nothing below unlinks any path.
        if server is not None:
            with contextlib.suppress(Exception):
                server.server_close()
        # Loads already inside analysis cannot be interrupted. The latch, not
        # these joins, prevents a late worker from republishing discovery files.
        for thread in self._load_worker_threads():
            with contextlib.suppress(RuntimeError):
                thread.join(timeout=load_join_timeout)
        return verdict

    def _release_own_instance_state_locked(self):
        """Remove this bridge's discovery files. Caller MUST hold _teardown_lock.

        ONCE, and only while we still hold the bind -- both halves are load
        bearing (#799):

        * A successor reaches the same paths by (a) finding no socket file at
          the path, (b) binding it, then (c) writing its registry. So if the
          unlinks happen while our listener is still bound, (a) cannot come true
          until the socket unlink below has already run, which makes every
          successor's registry write strictly LATER than our registry unlink --
          the paths are ours to destroy for the whole window. Releasing the bind
          first (the pre-#799 order: shutdown + close, join, then unlink) opened
          a window in which a successor bound and registered, and the resuming
          teardown deleted it. The filesystem cannot supply a substitute proof:
          a successor that unlinks and immediately re-binds the same path gets
          the same (dev, ino) back, and ext4/tmpfs timestamps are coarse enough
          that st_ctime_ns matches too -- so identity is not a discriminator.
        * ONCE, because a second stop() on this object must not unlink whatever
          now lives at those paths. The flag below is what makes stop()
          idempotent; `_server` is additionally cleared by stop() so a repeat
          call cannot even reach a live server. "Once" is once per BIND, not
          once per object: start() re-arms the flag when it binds again, so the
          stop() that ends a later bind still removes that bind's files.
        """
        if self._instance_state_released:
            return
        self._instance_state_released = True
        if self._server is None:
            # Never bound: these paths may belong to another live instance that
            # happens to share the id (#585).
            return
        # Log first, then registry, then socket. The log is opened by whoever
        # SPAWNS a bridge (the CLI), not by the bridge process, so its creation
        # is not ordered by the bind and cannot be reasoned about like the other
        # two -- deleting it first keeps the window in which a spawner could
        # truncate it after us as an ordinary "spawner wins" race rather than a
        # deletion of a file we can see. On a clean shutdown there's no crash to
        # diagnose, so dropping the log avoids leaving clutter in the instances
        # dir; a crash skips stop() entirely (SIGKILL/segfault), so crash logs
        # are preserved for `bn`'s empty-response diagnostic to point at.
        for path in (
            self.registry_path.with_suffix(".log"),
            self.registry_path,
            self.socket_path,
        ):
            if path.exists():
                with contextlib.suppress(OSError):
                    path.unlink()

    def _load_worker_threads(self) -> list[threading.Thread]:
        with self._load_jobs_lock:
            return [
                thread
                for thread in self._load_job_threads.values()
                if thread.is_alive()
            ]

    def _refuse_queued_load_jobs_locked(self) -> None:
        """Fail every not-yet-started load job. Caller MUST hold _teardown_lock.

        A queued worker that started after stop() would open a view into a dying
        process and publish nothing usable, so its job gets a terminal, pollable
        verdict instead of sitting at ``queued`` forever (#694).
        """
        finished_at = datetime.now(timezone.utc).isoformat()
        with self._load_jobs_lock:
            for job in self._load_jobs.values():
                if job.get("state") == "queued":
                    job["state"] = "failed"
                    job["error"] = "bridge stopped before the load started"
                    job["finished_at"] = finished_at

    def _record_project_root(self, workdir: str | None) -> str | None:
        """Associate this live instance with the caller's canonical project root."""
        canonical = _caller_project(workdir)
        if canonical is None:
            return None
        with self._teardown_lock:
            if self._stopped:
                return None
            self._project_roots.add(canonical)
        return canonical

    def _associate_project_roots(self, roots: Any) -> dict[str, Any]:
        """Add private registry associations for ``session start`` and restart."""
        if not isinstance(roots, list) or not all(isinstance(item, str) for item in roots):
            raise RuntimeError("associate_project_roots: roots must be a list of strings")

        associated: list[str] = []
        skipped: list[dict[str, str]] = []
        for raw in dict.fromkeys(roots):
            try:
                candidate = Path(raw).expanduser()
                if not candidate.is_dir():
                    skipped.append({"path": raw, "reason": "project directory does not exist"})
                    continue
                canonical = str(project_root(candidate))
            except (OSError, RuntimeError) as exc:
                skipped.append({"path": raw, "reason": str(exc)})
                continue
            with self._teardown_lock:
                if self._stopped:
                    skipped.append({"path": raw, "reason": "bridge is shutting down"})
                    continue
                self._project_roots.add(canonical)
            associated.append(canonical)

        if associated:
            self._write_registry()
        return {
            "instance_id": self.instance_id,
            "associated": list(dict.fromkeys(associated)),
            "skipped": skipped,
        }

    def _write_registry(self):
        payload = {
            "pid": os.getpid(),
            "socket_path": str(self.socket_path),
            "plugin_name": PLUGIN_NAME,
            "plugin_version": VERSION,
            "plugin_build_id": PLUGIN_BUILD_ID,
            "source_dir": SOURCE_DIR,
            "started_at": self._started_at,
            "gui": ui is not None,
            "capabilities": {"refresh_target_gate": True},
            # BN_* keys only (#1076): the record `session restart` replays. The
            # bridge writes it, not the spawning CLI, so it is what this process
            # SAW -- which covers a GUI-plugin bridge nothing spawned.
            "env": dict(self._bn_environment),
            "env_withheld": list(self._bn_env_withheld),
        }
        # Durable process identity (#694): a pid alone cannot distinguish this
        # bridge from an unrelated process that recycles its number after a crash,
        # and (pid, start ticks) is unique only within one boot while registries
        # live in a persistent cache dir. `identity_payload()` records boot id +
        # start ticks together (or nothing at all, which stays unprovable), and
        # the CLI verifies both before it signals this pid or trusts a
        # socket-less registry.
        payload.update(identity_payload())
        if self.instance_id is not None:
            payload["instance_id"] = self.instance_id
        payload["instance_token"] = self.instance_token
        # #80: record the open binaries so `bn instance list` can show what each
        # instance holds without an N-instance `target list` round-trip -- the
        # biggest usability win for the many-bridges case. Best-effort: a registry
        # write must never fail because target enumeration hiccuped.
        binaries: list[str] = []
        project_targets: list[dict[str, Any]] = []
        try:
            seen: set[str] = set()
            for rec in self.targets.refresh():
                fn = rec.get("filename") if isinstance(rec, dict) else None
                if fn and fn not in seen:
                    seen.add(fn)
                    binaries.append(str(fn))
                if isinstance(rec, dict) and rec.get("project_file_id"):
                    project_targets.append({
                        "target_id": rec.get("target_id"),
                        "view_id": rec.get("view_id"),
                        "project_file_id": rec.get("project_file_id"),
                        "project_path": rec.get("project_path"),
                    })
            binaries.sort()
        except Exception:
            binaries = []
            project_targets = []
        payload["binaries"] = binaries
        # Publish the owned project and its targets for ownership checks and
        # session restart. Replay by (project path, file id): loading a blob by
        # plain filename loses its project linkage.
        project_state = self.projects.current
        payload["project"] = (
            {"path": project_state.path, "id": project_state.project_id,
             "name": project_state.name}
            if project_state is not None else None
        )
        payload["project_targets"] = project_targets
        # Write atomically (temp file + rename) so a concurrent reader never
        # sees a half-written registry and concludes no instance exists. Under the
        # teardown latch (#694): a detached load worker that finishes after stop()
        # must not recreate a registry that advertises a bridge which is gone.
        with self._teardown_lock:
            if self._stopped:
                return
            # Snapshot project associations under the same latch that guards
            # publication so an older concurrent registry write cannot overwrite
            # a root restored during session restart.
            payload["project_roots"] = sorted(self._project_roots)
            ensure_private_dir(self.registry_path.parent)
            # tempfile.mkstemp opens at mode 0o600 (umask only clears bits, never
            # adds), so the registry lands owner-only regardless of umask;
            # os.replace preserves that mode (#612).
            fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=self.registry_path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, indent=2))
                os.replace(tmp, self.registry_path)
            except Exception:
                Path(tmp).unlink(missing_ok=True)
                raise

    def dispatch(self, payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - GUI runtime
        op = payload.get("op")
        params = payload.get("params")
        target = payload.get("target")
        try:
            # `params` is the one wire field EVERY binder indexes into
            # (params[...] / params.get(...)), and the lock-escalation probes
            # read it before any binder runs, yet only the payload's own
            # object-ness was ever validated (#91 shipped the boolean half
            # only). A raw client's non-object `params` reached a binder as-is
            # and came back as an AttributeError-shaped `internal error`,
            # while a falsy one (0, "", [], false) silently coerced to {} and
            # ran the op against no parameters. Refuse a present non-object
            # before the registry/lock/handler path, with the same clean
            # invalid_request the param helpers raise. An absent `params` --
            # JSON null included, the optional-params case the helpers already
            # spell with ``None`` -- stays {}.
            if params is None:
                params = {}
            elif not isinstance(params, dict):
                raise OperationFailure(
                    "invalid_request",
                    f"params must be a JSON object, got {type(params).__name__}",
                )
            spec = REGISTRY.spec(op)
            lock = contextlib.nullcontext()
            if spec is not None:
                lock_class = spec.lock
                # --force-analysis reanalyzes the function, mutating the view, so
                # it needs the exclusive lock even though decompile is a read op.
                if spec.lock_escalation is not None and spec.lock_escalation(params):
                    lock_class = "write"
                if lock_class == "write":
                    lock = self._write_operation_lock()
                elif lock_class == "read":
                    lock = self._target_lock.read()
            # The gate reads which request reached it from this context, so a
            # self-locking handler (refresh, mutations) reports and honours
            # `no_wait` exactly like a lock="write" op does (#976).
            with _gate_request_context(op, payload.get("id"), payload.get("no_wait") is True), lock:
                if spec is not None and spec.destructive:
                    # The selector the HANDLER will resolve, which is not
                    # always the request's top-level one (batch_apply prefers
                    # its manifest's). Judging a different selector both
                    # refused a legal manifest-only target and let a request
                    # pass on its top-level selector then act on the
                    # manifest's "active" (#736 review, P1).
                    selector = (
                        spec.selector(params, target) if spec.selector is not None
                        else target
                    )
                    pinned = self.targets.pin_destructive_target(str(op), selector)
                    if pinned is not None:
                        # Forward the stable id the count was taken on, in BOTH
                        # places the handler may read it from, so the later
                        # (and for lock="none", unlocked) resolve cannot land
                        # on a view that replaced the one this gate allowed.
                        target = pinned
                        if spec.selector is not None:
                            params = {**params, "target": pinned}
                result = self._dispatch_on_main(op, params, target)
            return _json_response(ok=True, result=result)
        except Exception as exc:
            # When the failure carries an unclearable has_user_type residue, the
            # caller-visible payload must DISCLOSE it (success:false /
            # rolled_back:false / prototype_user_type_residue:true + explanation),
            # not just str(exc) -- an unattended control loop reads the response
            # and must see the view is left modified (#630 round 3).
            status = getattr(exc, "status", None) if isinstance(exc, OperationFailure) else None
            requested = getattr(exc, "requested", None) if isinstance(exc, OperationFailure) else None
            observed = getattr(exc, "observed", None) if isinstance(exc, OperationFailure) else None
            return _json_response(
                ok=False,
                error=_serialize_error(exc),
                result=_residue_error_disclosure(exc),
                status=status,
                requested=requested,
                observed=observed,
            )

    @contextlib.contextmanager
    def _write_operation_lock(self):
        with self._write_gate:
            with self._target_lock.write():
                yield

    def _begin_request(self, request_id: Any) -> None:
        if not isinstance(request_id, str) or not request_id:
            return
        with self._request_state_lock:
            self._active_requests.add(request_id)

    def _end_request(self, request_id: Any) -> None:
        if not isinstance(request_id, str) or not request_id:
            return
        with self._request_state_lock:
            self._active_requests.discard(request_id)
            self._cancelled_requests.discard(request_id)

    def _enter_request(self, server: ThreadedUnixServer | None = None) -> bool:
        """Count a received request for idle reaping and bounded stop draining.

        ALWAYS increments, including malformed/refused requests, until the
        response write completes. False means shutdown has latched or the request
        belongs to a retired listener: write the refusal, then balance accounting.
        """
        with self._request_state_lock:
            self._inflight += 1
            thread = threading.current_thread()
            self._request_threads[thread] = self._request_threads.get(thread, 0) + 1
            return (not self._shutting_down
                    and (server is None or server is self._server))

    def _leave_request(self, *, stamp_activity: bool = True) -> None:
        """Balance a prior _enter_request and stamp the idle clock. Called only after
        the response has been written, so encoding/transmit time counts as activity
        and a bridge is never deemed idle mid-response.

        #756: `stamp_activity=False` for a request that DECLARED itself a liveness
        probe (`idle_probe: true` in the envelope). `bn session list` and
        `bn doctor` issue a real per-instance request purely to answer "is this
        bridge alive / would closing it discard work", and that traffic comes from
        whichever agent happened to run the command -- never from this bridge's
        owner. Stamping it let routine discovery on a busy host postpone an
        orphaned bridge's crash fallback indefinitely, which is the mechanism
        behind bridges outliving their interval and retaining memory.

        The probe is still COUNTED as in-flight by _enter_request, so it can never
        be reaped mid-response; it just does not restart the idle window. The
        caller declares the intent because the op cannot: `list_targets` serves the
        peer probe, the owner's own `bn target list`, and implicit target
        resolution, so exempting the op would have exempted real work too."""
        with self._request_state_lock:
            if self._inflight > 0:
                self._inflight -= 1
            thread = threading.current_thread()
            count = self._request_threads.get(thread, 0)
            if count <= 1:
                self._request_threads.pop(thread, None)
            else:
                self._request_threads[thread] = count - 1
            self._requests_drained.notify_all()
            if stamp_activity:
                self._last_activity = time.monotonic()

    def _try_idle_shutdown(self, now: float, timeout: float) -> bool:
        """Atomically decide whether to self-shutdown. Returns True (and latches
        _shutting_down so _enter_request refuses new work) only when nothing is in
        flight, no detached load job is still queued/running, AND the bridge has
        been idle >= timeout. A non-zero _inflight covers every operation that runs
        inside a request's own dispatch (including update_analysis_and_wait there),
        but a detached load job (started via load_binary_async) runs on its own
        worker thread outside any request's dispatch, so _load_jobs must be
        checked too or the reaper could shut down mid-load (#694)."""
        with self._request_state_lock:
            if self._inflight > 0:
                return False
            with self._load_jobs_lock:
                load_active = any(
                    job.get("state") not in _TERMINAL_LOAD_STATES
                    for job in self._load_jobs.values()
                )
            if load_active:
                self._last_activity = now
                return False
            if (now - self._last_activity) < timeout:
                return False
            self._shutting_down = True
            return True

    def _start_idle_reaper(self, timeout: float | None, *, poll_interval: float | None = None):
        """Start the idle-watcher thread (headless only). Returns the Thread, or
        None when ``timeout`` is None (disabled). The thread triggers a clean
        shutdown via _shutdown_event -- the existing stop path unlinks the
        registry/socket/log -- and exits promptly on any external shutdown."""
        if timeout is None:
            return None
        interval = poll_interval if poll_interval is not None else min(timeout, _IDLE_REAPER_MAX_POLL_SECONDS)
        # Reset the clock at arm time so a slow headless preload (which runs before
        # the reaper starts) doesn't count against the first idle window.
        with self._request_state_lock:
            self._last_activity = time.monotonic()

        def _loop() -> None:
            while not self._shutdown_event.is_set():
                # wait() doubles as the sleep and as prompt wake-up on external
                # shutdown: it returns True the moment _shutdown_event is set.
                if self._shutdown_event.wait(interval):
                    return
                if self._try_idle_shutdown(time.monotonic(), timeout):
                    bn.log_info(
                        f"BN Agent Bridge idle for >= {timeout}s (BN_IDLE_TIMEOUT); "
                        "self-shutting down to reclaim memory"
                    )
                    self._shutdown_event.set()
                    return

        thread = threading.Thread(target=_loop, name="bn-idle-reaper", daemon=True)
        thread.start()
        return thread

    def _maybe_start_idle_reaper(self):
        """Arm the idle reaper from BN_IDLE_TIMEOUT if set. Default (unset) is a
        no-op: the bridge keeps living until an explicit shutdown."""
        timeout = _parse_idle_timeout(os.environ.get("BN_IDLE_TIMEOUT"))
        if timeout is None:
            return None
        bn.log_info(f"BN Agent Bridge idle reaper armed: self-shutdown after {timeout}s idle")
        return self._start_idle_reaper(timeout)

    def _is_request_cancelled(self, request_id: Any) -> bool:
        if not isinstance(request_id, str) or not request_id:
            return False
        with self._request_state_lock:
            return request_id in self._cancelled_requests

    def _cancel_request(self, request_id: Any) -> dict[str, Any]:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("cancel_request requires params.request_id")
        # Only this bridge's own requests: a cancel for a retired predecessor's
        # is dispatched to that predecessor by `handle` (#992).
        with self._request_state_lock:
            active = request_id in self._active_requests
            if active:
                self._cancelled_requests.add(request_id)
        return {"kind": "cancel_request", "request_id": request_id, "cancelled": active}

    def _dispatch_on_main(self, op: str, params: dict[str, Any], target: str | None):
        spec = REGISTRY.spec(op)
        if spec is None:
            raise ValueError(f"Unknown operation: {op}")
        # One choke point for the in-band row-field hint: every collection read,
        # over either backend, gains `row_fields` without its handler (or the CLI
        # and kernel downstream) re-declaring anything.
        return _annotate_row_fields(spec.binder(self, params, target))

    def _doctor(self):
        return {
            "plugin_name": PLUGIN_NAME,
            "plugin_version": VERSION,
            "plugin_build_id": PLUGIN_BUILD_ID,
            # Whole-package fingerprint of the code this process loaded (#161).
            "engine_build_id": ENGINE_BUILD_ID,
            "source_dir": SOURCE_DIR,
            # Which Binary Ninja this process is actually driving. Nothing else
            # in the tool's output names it: a major-version jump (5.x -> 6.x)
            # changes analysis and IL semantics, so "the same command behaved
            # differently" is unanswerable from `bn doctor` without this. Read
            # live from the loaded module, not from the install directory, so it
            # describes the running engine rather than whatever is on disk now.
            "bn_version": bn.core_version(),
            "bn_build_id": str(bn.core_build_id()),
            "pid": os.getpid(),
            "socket_path": str(self.socket_path),
            "targets": self.targets.refresh(),
        }

    def _find_open_view_for_path(self, load_path: Path):
        """Return an already-open BinaryView whose backing file resolves to
        *load_path*, or None. Keeps ``load`` idempotent: re-loading an open path
        would otherwise create a second view and make the basename/filename
        selectors ambiguous (#355). Includes GUI-open views as well as bridge-
        loaded headless views so a GUI bridge does not duplicate an already-open
        tab (#400)."""
        try:
            target = load_path.resolve()
        except Exception:
            target = load_path
        for bv in _collect_open_views():
            fname = getattr(getattr(bv, "file", None), "filename", None)
            if not fname:
                continue
            try:
                if Path(fname).resolve() == target:
                    return bv
            except Exception:
                continue
        return None

    def _loaded_target_row(self, targets: list[dict[str, Any]], bv) -> dict[str, Any] | None:
        """The row of *targets* that IS *bv*: the target this load opened.

        `targets` lists every open view, so a reader that wants "the selector of
        what I just loaded" -- `session start` printing one `target:` line per
        binary -- needs it named rather than guessed from the list (#996).
        """
        with self.targets._lock:
            view_id = self.targets._stable_view_id(bv)
        if view_id is None:
            return None
        return next((row for row in targets if row.get("view_id") == view_id), None)

    def _load_existing_result(
        self,
        load_path: Path,
        resolved: Path,
        notes: list[str],
        existing,
        workdir: str | None,
    ):
        with self._target_lock.write():
            targets = self.targets.refresh()
        analyzed = existing not in _quick_loaded_views and existing not in _unanalyzed_views
        analysis_state = (
            "quick" if existing in _quick_loaded_views
            else "unanalyzed" if existing in _unanalyzed_views
            else "full"
        )
        notes.append(
            f"{load_path} is already open; returned the existing target "
            "instead of opening a duplicate (use `bn close` first to reload)"
        )
        self._record_project_root(workdir)
        self._write_registry()
        return {
            "loaded": True,
            "path": str(load_path),
            "requested_path": str(resolved),
            "analyzed": analyzed,
            "analysis_state": analysis_state,
            "already_open": True,
            "notes": notes,
            "targets": targets,
            "target": self._loaded_target_row(targets, existing),
        }

    def _load_binary_async(
        self,
        path: str,
        *,
        prefer_bndb: bool = True,
        quick: bool = False,
        workdir: str | None = None,
    ) -> dict[str, Any]:
        resolved = Path(path).expanduser().resolve()
        if not resolved.exists():
            raise RuntimeError(f"File not found: {resolved}")
        job_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        job = {
            "job_id": job_id,
            "state": "queued",
            "path": str(resolved),
            "created_at": created_at,
            "started_at": None,
            "finished_at": None,
            "error": None,
            "result": None,
        }
        with self._load_jobs_lock:
            self._load_jobs[job_id] = job

        def worker() -> None:
            now = datetime.now(timezone.utc).isoformat()
            # Latch check AND the queued->running transition under ONE hold of
            # _teardown_lock, in the same teardown -> load-jobs order stop() uses
            # (#694). Reading the latch and then reaching for the jobs lock
            # separately let stop() latch in between, after which this worker could
            # still take the jobs lock first and start a load into a process whose
            # teardown had already begun.
            with self._teardown_lock:
                with self._load_jobs_lock:
                    if self._stopped or job["state"] != "queued":
                        # Either stop() already refused this job, or teardown
                        # latched before the worker got scheduled. Never start a
                        # load into a process that is exiting -- publish a terminal
                        # verdict so a poller sees an answer instead of a job stuck
                        # at `queued`.
                        job["state"] = "failed"
                        job["error"] = job.get("error") or (
                            "bridge stopped before the load started"
                        )
                        job["finished_at"] = job.get("finished_at") or now
                        return
                    job["state"] = "running"
                    job["started_at"] = now
            try:
                # Not a request thread, so name it for the locks it takes: a
                # read it blocks then reports `load_binary_async`, not an
                # anonymous write (#992).
                with _gate_request_context("load_binary_async", None, False):
                    result = self._load_binary(
                        str(resolved),
                        prefer_bndb=prefer_bndb,
                        quick=quick,
                        workdir=workdir,
                    )
            except BaseException as exc:
                with self._load_jobs_lock:
                    job["state"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["finished_at"] = datetime.now(timezone.utc).isoformat()
            else:
                with self._load_jobs_lock:
                    job["state"] = "complete"
                    job["result"] = result
                    job["finished_at"] = datetime.now(timezone.utc).isoformat()

        thread = threading.Thread(
            target=worker,
            name=f"bn-load-{job_id[:8]}",
            daemon=True,
        )
        with self._load_jobs_lock:
            # Keep only live workers: stop() joins whatever is still running, and
            # finished threads are not worth retaining (#694).
            for key, previous in list(self._load_job_threads.items()):
                if not previous.is_alive():
                    del self._load_job_threads[key]
            self._load_job_threads[job_id] = thread
        thread.start()
        return {
            "job_id": job_id,
            "state": "queued",
            "path": str(resolved),
            "status_command": self._load_status_command(job_id),
        }

    def _load_status(self, job_id: str | None = None) -> dict[str, Any]:
        """Poll detached load jobs.

        Naming a job returns the single-job contract: the top-level
        ``state``/``terminal``/``succeeded`` verdict a polling agent needs plus
        the canonical record under ``job``. Omitting the id keeps the population
        collection, where a single terminal/succeeded verdict would be a lie.
        """
        with self._load_jobs_lock:
            if job_id is not None:
                job = self._load_jobs.get(str(job_id))
                if job is None:
                    raise RuntimeError(f"Unknown load job: {job_id}")
                record = dict(job)
            else:
                return {
                    "kind": "load_jobs",
                    "items": [
                        dict(job)
                        for _key, job in sorted(self._load_jobs.items())
                    ],
                    "count": len(self._load_jobs),
                }
        state = record.get("state")
        terminal = state in _TERMINAL_LOAD_STATES
        return {
            "kind": "load_job",
            "job_id": record.get("job_id"),
            "state": state,
            "terminal": terminal,
            # None while the load is still in flight: a False here would read as
            # "the load failed" and make a poll loop tear down a healthy bridge.
            "succeeded": _TERMINAL_LOAD_STATES.get(state) if terminal else None,
            "job": record,
            "status_command": self._load_status_command(record.get("job_id")),
            # `items` stays the universal data container (#275) so the envelope
            # doctrine and every existing items[0] reader keep working.
            "items": [record],
            "count": 1,
        }

    def _load_status_command(self, job_id: Any) -> str | None:
        # A GUI-loaded bridge has no instance id, and therefore no
        # unambiguous CLI-addressable selector -- there is no `bn session
        # status` invocation that can reliably name it back.
        if not self.instance_id:
            return None
        return f"bn {instance_option(self.instance_id)} session status {job_id}"


    def _open_view(self, load_path: Path):
        """`binaryninja.load` without auto-analysis, under the exclusive lock
        (the open touches global open-file state), with BN's bare failures
        framed as user-facing errors."""
        import binaryninja

        try:
            with self._target_lock.write():
                bv = binaryninja.load(str(load_path), update_analysis=False)
        except Exception as exc:  # noqa: BLE001 - surface BN open failures cleanly
            # BN raises a bare Exception ("Unable to create new BinaryView") on a
            # corrupt/truncated .bndb; without this it reached the caller as
            # "internal error: Exception: ...". Frame it as a user-facing error.
            raise RuntimeError(
                f"Unable to open {load_path}: {exc}. The file may be corrupt, "
                "truncated, or an unsupported format."
            ) from exc
        if bv is None:
            raise RuntimeError(f"Failed to open binary: {load_path}")
        return bv

    def _load_binary(self, path: str, *, prefer_bndb: bool = True, quick: bool = False,
                     workdir: str | None = None):
        # Project blobs must be opened through their leased Project handle,
        # never through the standalone loader (including symlink aliases and
        # owners using a different cache directory).
        project_ops.refuse_raw_project_path(path)
        resolved = Path(path).expanduser().resolve()
        if not resolved.exists():
            raise RuntimeError(f"File not found: {resolved}")

        load_path = resolved
        notes: list[str] = []
        # Hashed once, BEFORE the open, and stamped on the raw view it opens:
        # a save then certifies the bytes the view loaded, whatever sits at
        # the path by then. The same identity judges a preferred database.
        identity = _load_identity(resolved)
        substitute, sidecar_note = _choose_sidecar(
            resolved, prefer_bndb, quick, identity,
            instance_id=self.instance_id, project=_caller_project(workdir))
        if substitute is not None:
            load_path = substitute.path
            project_ops.refuse_raw_project_path(load_path)
        if sidecar_note:
            notes.append(sidecar_note)
        # A preferred database `_database_provenance` refused: its note's first
        # sentence, awaiting the tail that says what happened instead.
        refused: str | None = None
        refused_path: Path | None = None
        # The verdict on the database this load returns, for the target row
        # (`source_verified`): a preferred database's, or an explicitly named
        # database's against its sibling raw file. None when nothing was judged.
        verified: bool | None = None

        # #355/#400: if a view for this (post-substitution) path is already
        # open, return its target instead of opening a duplicate. Concurrent
        # same-path loads need an in-flight marker too: full analysis runs
        # outside the target write lock, so a second loader could otherwise miss
        # the unpublished first view and open a duplicate.
        # The in-flight marker covers BOTH the database and the raw path: a
        # database the provenance check refuses below falls back to opening the
        # raw bytes, and a concurrent `--no-bndb` load of that same raw path
        # must not slip past the marker while that happens.
        load_keys = sorted({str(load_path), str(resolved)})
        while True:
            existing = self._find_open_view_for_path(load_path)
            if existing is not None:
                if substitute is not None:
                    # The open view IS the database this load would prefer by
                    # path -- an earlier explicit `bn load <db>`, or a restore
                    # from before the file changed. Returning it unjudged let a
                    # stale database through the one door the fresh-open check
                    # does not cover (review P1), so it is judged exactly like
                    # a database this load opens itself; under the write lock,
                    # since a legacy record may be stamped onto a live view.
                    with self._target_lock.write():
                        verdict, provenance_note = _database_provenance(
                            existing, load_path, resolved, identity)
                    if verdict == "mismatch":
                        # Keep the explicitly opened database open; this load
                        # wants the raw bytes, deduped like any other load.
                        refused, refused_path = provenance_note, load_path
                        load_path, substitute = resolved, None
                        continue
                    verified = verdict == "verified"
                    _source_verified[view_session_key(existing)] = verified
                    if provenance_note:
                        notes.append(provenance_note)
                elif load_path.suffix == ".bndb":
                    # An explicitly named database that is already open: judged
                    # like a fresh explicit open, informationally.
                    with self._target_lock.write():
                        verified, explicit_note = _explicit_database_verdict(
                            existing, load_path)
                    if verified is not None:
                        _source_verified[view_session_key(existing)] = verified
                    if explicit_note:
                        notes.append(explicit_note)
                elif refused is not None:
                    notes = [f"{refused} {_refusal_tail(refused_path, resolved, loaded=False)}"]
                return self._load_existing_result(
                    load_path, resolved, notes, existing, workdir
                )
            with _load_in_progress_lock:
                busy = next((_load_in_progress[k] for k in load_keys if k in _load_in_progress), None)
                if busy is None:
                    waiter = threading.Event()
                    for key in load_keys:
                        _load_in_progress[key] = waiter
                    break
            busy.wait()

        # Always open without auto-analysis, then analyze explicitly unless
        # --quick. Quick load skips update_analysis_and_wait() entirely -- the
        # expensive, occasionally-crashing/OOMing phase -- so sections, symbols,
        # imports and strings are usable in ~1s while the function set stays
        # minimal until `bn refresh` promotes it to full analysis. A .bndb
        # already carries its saved analysis, so --quick is a no-op there.
        #
        # load_binary is NOT in WRITE_LOCKED_OPS (#99): hold the exclusive lock
        # only around the BN open (which touches global open-file state), then
        # run the multi-minute analysis UNLOCKED so doctor/target reads keep
        # responding. The view is published (and only then visible to reads)
        # under the lock at the end, so no reader ever sees a half-analyzed
        # target.
        # #609: track the view opened below so a failure between open and publish
        # can close it. Initialized to None so an open-time failure (bv never
        # assigned) doesn't trip the cleanup path with a NameError. `published`
        # is a one-way latch set at the append point: once the view is handed to
        # _headless_views it is owned there (closed via `bn close`), so a later
        # failure must never close it -- inferring ownership from *current*
        # membership would double-close a view a concurrent `bn close` already
        # removed and freed (#637 review).
        bv = None
        published = False
        try:
            bv = self._open_view(load_path)

            # #458: a directly-named .bndb must restore its analyzed view. BN's
            # load() can default to the raw container view (0 functions) even when
            # the database holds a saved analyzed view -- recover it (under the lock,
            # since get_view_of_type touches BN state) or surface a hard restore
            # diagnostic, so an agent never silently continues on a no-symbol target.
            bndb_unanalyzed = False
            if load_path.suffix == ".bndb":
                with self._target_lock.write():
                    bv, bndb_note, bndb_unanalyzed = _restore_bndb_analyzed_view(bv, load_path)
                if bndb_note:
                    notes.append(bndb_note)

            if substitute is not None:
                # The database was chosen by PATH; now that it is open, ask it
                # what bytes it was saved for. A mismatch means the raw file was
                # replaced since the save (re-extracted firmware, a different
                # binary copied over the same name): drop the database and open
                # the bytes that are actually on disk, loudly.
                verdict, provenance_note = _database_provenance(
                    bv, load_path, resolved, identity)
                if verdict == "mismatch":
                    refused, refused_path = provenance_note, load_path
                    stale = bv
                    bv = None
                    with self._target_lock.write():
                        _run_on_main_thread(lambda: stale.file.close())
                    load_path = resolved
                    substitute = None
                    bndb_unanalyzed = False
                    existing = self._find_open_view_for_path(resolved)
                    if existing is not None:
                        notes = [f"{refused} {_refusal_tail(refused_path, resolved, loaded=False)}"]
                        return self._load_existing_result(
                            load_path, resolved, notes, existing, workdir
                        )
                    bv = self._open_view(load_path)
                else:
                    verified = verdict == "verified"
                    if provenance_note:
                        notes.append(provenance_note)
            if refused is not None:
                # Every note so far described the database being discarded.
                notes = [f"{refused} {_refusal_tail(refused_path, resolved, loaded=True)}"]
            elif substitute is None and load_path.suffix == ".bndb":
                # Requested by name (`bn load <db>`, or `session restart`
                # reopening a target through its `database_path`): kept whatever
                # its record says, but a record that names other bytes than
                # the sibling raw file now holds is reported, not swallowed
                # (review round 3 P2) -- this was the one door a stale database
                # still walked through silently.
                verified, explicit_note = _explicit_database_verdict(bv, load_path)
                if explicit_note:
                    notes.append(explicit_note)
            if load_path.suffix != ".bndb":
                stamp_note = _stamp_opened_view(bv, identity)
                if stamp_note:
                    notes.append(stamp_note)

            # #369 (part 1): BN's format detection failed and fell back to a raw
            # 'Raw'/'Mapped' view -- an empty/garbage/text file opened this way has
            # no functions or symbols. Warn so an agent doesn't proceed against a
            # 0-function phantom target thinking it loaded a real binary. The .bndb
            # case is handled above with a stronger, restore-specific diagnostic.
            view_type_name = str(getattr(bv, "view_type", "") or "")
            if view_type_name in ("Raw", "Mapped") and load_path.suffix != ".bndb":
                notes.append(
                    f"{resolved.name} was opened as a raw '{view_type_name}' view -- "
                    "its format was not recognized, so it has no functions/symbols to "
                    "analyze. Confirm this is the binary you intended (or pass the "
                    "correct file)."
                )

            quick_effective = quick and load_path.suffix != ".bndb"
            if quick and not quick_effective:
                # --quick was requested but the loaded artifact is a .bndb, whose
                # saved analysis is already full -- so --quick can't apply. Say so
                # instead of silently dropping it (#316). Distinguish a sidecar
                # substitution (the surprising case: the user named the raw binary,
                # adjacent OR cache) from a directly-named .bndb.
                if substitute is not None:
                    notes.append(
                        f"--quick ignored: opened the analyzed database {load_path.name} "
                        f"(already fully analyzed) instead of {resolved.name}; pass "
                        "--no-bndb to load the raw bytes with --quick"
                    )
                else:
                    notes.append(
                        f"--quick ignored: {load_path.name} is an analyzed database, not "
                        "raw bytes; its saved analysis is already loaded"
                    )
            if quick_effective:
                notes.append(
                    "loaded without analysis (--quick): sections/imports/symbols are ready; "
                    "strings and the full function set need `bn refresh` (or "
                    "`bn decompile <fn> --force-analysis` for a single function)"
                )
                _quick_loaded_views.add(bv)
            else:
                # Slow phase, deliberately OUTSIDE the lock. bv is still unpublished
                # (not in _headless_views), so concurrent reads can't touch it.
                bv.update_analysis_and_wait()
                _quick_loaded_views.discard(bv)

            # #458: a .bndb that restored a raw container with no analyzed product
            # view is genuinely unanalyzed -- record it so target list/info report
            # analysis_state="unanalyzed" (not "full"), matching the WARNING note.
            if bndb_unanalyzed:
                _unanalyzed_views.add(bv)
            # #973: what the view carried BEFORE this session could touch it
            # (it is still unpublished), so the provenance hint never counts
            # the session's own annotations -- or a save's re-home -- as
            # inherited. Measured outside the lock; recorded inside it below.
            #
            # #1036 item 5: a database THIS bridge saved or exported, and still
            # the very file it wrote, is disclosed as such -- a fact about the
            # FILE only; its annotations stay "may predate this run".
            database = load_path if load_path.suffix == ".bndb" else None
            written = (self.targets.written_by_this_bridge(load_path)
                       if database is not None else None)
            opened_known, opened_record = _opened_annotation_record(
                bv, database, written)
            if substitute is not None and opened_record is not None:
                annotation_note = _opened_annotation_note(
                    opened_record, restored=substitute.source == "cache")
                if annotation_note is not None:
                    notes.append(annotation_note)
            # The load note is one-shot; the target row keeps the verdict so a
            # later `target info` can still answer whether the restored
            # database was verified against the raw file.
            #
            # Publish under the exclusive lock so a concurrent target read sees a
            # consistent set. Append under _headless_views_lock, then refresh
            # (which re-acquires that non-reentrant lock itself). The verdict
            # lands inside the same lock, after the append: `refresh()` prunes
            # verdicts to the open set, so one recorded before the view is
            # published would be swept by a concurrent `target list`.
            with self._target_lock.write():
                with _headless_views_lock:
                    _headless_views.append(bv)
                    published = True  # latched: view now owned by _headless_views
                if verified is not None:
                    _source_verified[view_session_key(bv)] = verified
                if opened_known:
                    _opened_annotations[view_session_key(bv)] = opened_record
                targets = self.targets.refresh()
                loaded_target = self._loaded_target_row(targets, bv)
                if loaded_target and loaded_target.get("selector_reason"):
                    notes.append(
                        f"Target selector: pass {target_option(loaded_target['selector'])} "
                        f"({loaded_target['selector_reason']})"
                    )

            self._record_project_root(workdir)
            # Persist both the open-binary and project-root inventories.
            self._write_registry()
            return {
                "loaded": True,
                "path": str(load_path),
                "requested_path": str(resolved),
                "analyzed": (not quick_effective) and not bndb_unanalyzed,
                "analysis_state": (
                    "quick" if quick_effective
                    else "unanalyzed" if bndb_unanalyzed
                    else "full"
                ),
                "notes": notes,
                "targets": targets,
                "target": self._loaded_target_row(targets, bv),
            }
        except BaseException:
            # #609: a view opened by binaryninja.load() above but not yet published
            # (the unlocked update_analysis_and_wait() raised/OOM'd, a .bndb restore
            # failed, or the load was cancelled) is otherwise left open, invisible to
            # `bn target list`, and uncloseable via `bn close` -- a leaked ~1.7 GB
            # view. Close it and drop it from the bookkeeping sets, then re-raise.
            # Once `published` latches True the view is owned by _headless_views and
            # closed via `bn close`, so never close it here (double-close). BaseException
            # so a cancel/KeyboardInterrupt mid-analysis reclaims the view too.
            if bv is not None and not published:
                with contextlib.suppress(Exception):
                    _run_on_main_thread(lambda: bv.file.close())
                _quick_loaded_views.discard(bv)
                _unanalyzed_views.discard(bv)
                _source_verified.pop(view_session_key(bv), None)
                _opened_annotations.pop(view_session_key(bv), None)
            raise
        finally:
            with _load_in_progress_lock:
                for key in load_keys:
                    if _load_in_progress.get(key) is waiter:
                        _load_in_progress.pop(key, None)
                waiter.set()

    def _project_load(self, selector: Any, *, prefer_bndb: bool = True, quick: bool = False,
                      workdir: str | None = None, link: bool = True):
        """`bn project load`: open a project file as a target.

        The lean sibling of `_load_binary`, with the same lock discipline
        (exclusive only around the BN open and the publish; analysis unlocked),
        the same #609 leak cleanup, and dedup by identity -- here the project
        file id, since a project view's filename is an opaque blob path.
        Sidecar/cache substitution does not apply; the project analogue is the
        `<name>.bndb` sibling project file, preferred unless *prefer_bndb* is
        false. A database-backed file carries its analysis, so `quick` is a
        no-op there, as for a `.bndb` load.
        """
        manager = self.projects
        with self._write_operation_lock():
            state = manager.require()
            pf = manager.resolve_file(selector)
            project_ops._refuse_finding_path(manager.path_in_project(pf))
            notes: list[str] = []
            substituted_from: str | None = None
            if prefer_bndb:
                sibling = manager.sibling_database(pf)
                if sibling is not None:
                    notes.append(
                        f"Loaded the project database {manager.path_in_project(sibling)} "
                        f"instead of the raw file {manager.path_in_project(pf)} "
                        "(pass --no-bndb to open the raw bytes)"
                    )
                    substituted_from = str(pf.id)
                    pf = sibling
            file_id = str(pf.id)
            project_path = manager.path_in_project(pf)

        # One in-flight open per project file, like `_load_binary`'s per-path
        # waiter: a second `project load` of the same file waits, then dedups.
        load_key = f"project:{state.path}:{file_id}"
        while True:
            with self._write_operation_lock():
                if manager.current is not state:
                    raise RuntimeError("Project changed while loading; retry against the open project")
                targets = self.targets.refresh()
                existing = self.targets.view_for_project_file(
                    file_id, blob_path=str(pf.path_on_disk))
                if existing is not None:
                    return {
                        "loaded": False,
                        "already_open": True,
                        "path": str(getattr(pf, "path_on_disk", "") or ""),
                        "project_file_id": file_id,
                        "project_path": project_path,
                        "substituted_from": substituted_from,
                        "notes": notes,
                        "targets": targets,
                        "target": self._loaded_target_row(targets, existing),
                    }
                with _load_in_progress_lock:
                    busy = _load_in_progress.get(load_key)
                    if busy is None:
                        waiter = threading.Event()
                        _load_in_progress[load_key] = waiter
                        break
            busy.wait()

        import binaryninja

        bv = None
        published = False
        try:
            try:
                with self._write_operation_lock():
                    if manager.current is not state:
                        raise RuntimeError("Project changed while loading; retry against the open project")
                    bv = binaryninja.load(pf, update_analysis=False)
            except Exception as exc:  # noqa: BLE001 - surface BN open failures cleanly
                raise RuntimeError(
                    f"Unable to open project file {project_path}: {exc}. The file may "
                    "be corrupt, truncated, or an unsupported format."
                ) from exc
            if bv is None:
                raise RuntimeError(f"Failed to open project file: {project_path}")

            has_database = bool(getattr(bv.file, "has_database", False))
            quick_effective = bool(quick) and not has_database
            if quick_effective:
                notes.append(
                    "Quick load: sections/imports/symbols are ready; strings and the "
                    "full function set need `bn refresh`."
                )
                _quick_loaded_views.add(bv)
            elif not has_database:
                # Slow phase, deliberately OUTSIDE the lock. bv is still
                # unpublished, so concurrent reads cannot touch it.
                bv.update_analysis_and_wait()
                _quick_loaded_views.discard(bv)

            with self._write_operation_lock():
                if manager.current is not state:
                    raise RuntimeError("Project changed while loading; retry against the open project")
                with _headless_views_lock:
                    _headless_views.append(bv)
                    published = True  # latched: view now owned by _headless_views
                # Register before dirty tracking, but publish no response/registry
                # snapshot until linking has completed under the writer gate.
                self.targets.refresh()
                link_result = None
                if link:
                    try:
                        rootfs = manager.get_rootfs()
                        if rootfs and rootfs.get("libs"):
                            link_result = project_rootfs.link_view(
                                self, bv, dry_run=False, relink=False, from_load=True)
                            if not link_result["success"]:
                                notes.append(
                                    "import linking verification failed"
                                    if link_result["status"] == "verification_failed"
                                    else "import linking failed")
                                notes.extend(link_result.get("notes") or [])
                    except Exception as exc:  # noqa: BLE001 - retain the loaded target
                        message = f"import linking failed: {_serialize_error(exc)}"
                        link_result = {
                            "success": False,
                            "status": exc.status if isinstance(exc, OperationFailure) else "internal_error",
                            "error": _serialize_error(exc),
                            "notes": [message],
                        }
                        if isinstance(exc, OperationFailure):
                            link_result["requested"] = exc.requested
                            link_result["observed"] = exc.observed
                        notes.append(message)
                targets = self.targets.refresh()
                loaded_target = self._loaded_target_row(targets, bv)
                loaded_path = str(getattr(bv.file, "filename", "") or "")
                if loaded_target and loaded_target.get("selector_reason"):
                    notes.append(
                        f"Target selector: pass {target_option(loaded_target['selector'])} "
                        f"({loaded_target['selector_reason']})"
                    )
                self._record_project_root(workdir)
                self._write_registry()
            return {
                "loaded": True,
                "path": loaded_path,
                "project_file_id": file_id,
                "project_path": project_path,
                "substituted_from": substituted_from,
                "analyzed": not quick_effective,
                "analysis_state": "quick" if quick_effective else "full",
                "link": link_result,
                "notes": notes,
                "targets": targets,
                "target": loaded_target,
            }
        except BaseException:
            # #609 parity: a view opened but never published is otherwise leaked
            # -- invisible to `target list`, uncloseable via `bn close`.
            if bv is not None and not published:
                with contextlib.suppress(Exception):
                    _run_on_main_thread(lambda: bv.file.close())
                _quick_loaded_views.discard(bv)
            raise
        finally:
            with _load_in_progress_lock:
                if _load_in_progress.get(load_key) is waiter:
                    _load_in_progress.pop(load_key, None)
            waiter.set()

    def _project_close(self, *, force: bool = False):
        """`bn project close`: close every target loaded
        from the project, then release the project. Refuses while any of them
        holds a committed-but-unsaved mutation unless *force*. Targets close
        through `_close_binary` by PINNED identity, so no selector convenience
        can land the close on another view."""
        state = self.projects.require()
        rows = [row for row in self.targets.refresh() if row.get("project_file_id")]
        dirty = [row for row in rows if row.get("unsaved")]
        if dirty and not force:
            names = ", ".join(str(row.get("selector") or row.get("target_id")) for row in dirty)
            raise RuntimeError(
                f"project {state.name} has unsaved targets: {names}. Save them "
                "(`bn save -t <selector>`) or pass --force to discard the changes."
            )
        closed: list[dict[str, Any]] = []
        for row in rows:
            result = self._close_binary(target=PinnedTarget(str(row["target_id"])))
            closed.extend(result.get("closed", []))
        self.projects.close()
        self._write_registry()
        return {"closed": True, "path": state.path, "targets_closed": closed}

    def _close_binary(self, path: str | None = None, target: str | None = None, all_: bool = False):
        def _snapshot(bv) -> dict[str, Any]:
            # Binary Ninja's generic modified bit also covers analysis/cache
            # churn on a read-only session. `unsaved` is specifically the
            # bridge's committed mutation ledger; preserve the raw engine bit
            # separately for diagnostics without falsely warning about discarded
            # user mutations.
            return {
                "path": str(getattr(bv.file, "filename", "")),
                "unsaved": self.targets.is_dirty(bv),
                "engine_modified": _view_engine_modified(bv),
            }

        # The three ways to name what to close -- a target selector, a path,
        # all=true -- are mutually exclusive. The CLI rejects every pair, but a
        # raw socket client can send any combination; without these guards one
        # silently wins (all over path closed everything despite a named file,
        # #85; target over path/all silently ignored the other operand). A
        # destructive op must not guess which operand the caller meant.
        #
        # Only an ABSENT target is bare. A non-None empty/whitespace selector
        # is an error (below), never folded into bare -- otherwise a raw
        # {"target": ""} closed the single open target exactly like the
        # `-t ""` the CLI rejects. The volatile literal "active" is a GIVEN
        # selector too: it conflicts with path/all like any other, and on its
        # own it goes through the sole-target gate (never the focused tab).
        bare_target = target is None
        # Raw clients can send any JSON type. A non-string target must not
        # reach resolve() (resolve(1) matches view_id "1" -- a destructive
        # close via coercion); a non-string path must not reach Path().
        if target is not None and not isinstance(target, str):
            raise RuntimeError(
                "close_binary: target must be a string selector from "
                "list_targets"
            )
        if path is not None and not isinstance(path, str):
            raise RuntimeError("close_binary: path must be a string")
        if all_ and path is not None:
            raise RuntimeError(
                "Pass either a path or all=true, not both: a named path closes "
                "only that target; all=true closes every open target, "
                "including GUI tabs bn did not load."
            )
        if not bare_target and path is not None:
            raise RuntimeError(
                "Pass either a target or a path, not both: a target selector "
                "closes that target; a path closes the open target at that "
                "path, whether bn loaded it or a GUI tab did."
            )
        if not bare_target and all_:
            raise RuntimeError(
                "Pass either a target or all=true, not both: a target selector "
                "closes only that target; all=true closes every open target, "
                "including GUI tabs bn did not load."
            )
        # A raw {"path": ""} is neither a real path nor a bare request: it must
        # not slip past the bare-close refusal below (path is not None) into the
        # by-path branch and resolve to cwd. Reject it outright.
        if path is not None and not str(path).strip():
            raise RuntimeError(
                "close_binary: empty path; pass a real path, an explicit target "
                "selector, or all=true."
            )
        # Likewise a raw {"target": ""} (or whitespace) is neither a selector
        # nor a bare request; it must not resolve to the single open target.
        if not bare_target and not str(target).strip():
            raise RuntimeError(
                "close_binary: empty target selector; pass a selector from "
                "list_targets, a path, or all=true (omit the target entirely to "
                "close the single open target)."
            )

        # Resolve a target selector *before* taking _headless_views_lock:
        # resolve() -> refresh() -> _collect_open_views() re-acquires that lock,
        # which is non-reentrant, so resolving while holding it deadlocks.
        #
        # #664: a request with NO explicit path and NO all=true is a close of
        # "the selected target". A bare request used to fall through to the
        # close-everything branch below, so a CLI (or raw socket client) that
        # omitted the target under multiple open targets tore down all of them
        # while the equivalent `save` refused. Only an explicit path or all=true
        # opts out of resolution; an explicit non-bare selector always resolves.
        #
        # Round 2: a BARE request (no target) and the volatile "active" literal
        # deliberately do NOT go through targets.resolve()'s convenience branch.
        # That branch returns the FOCUSED GUI tab with no count check (save's
        # focused-tab convenience), so on a multi-tab GUI bridge a bare close
        # would tear down whichever tab happened to have focus. A destructive
        # close refuses unless exactly ONE target is open, focus notwithstanding,
        # and closes that one by its target_id so the same resolver path serves
        # both. (The CLI never forwards "active" for close; this covers raw
        # clients.)
        if path is not None or all_:
            target_bv = None
        elif bare_target or target == "active":
            # EXACT literal only (#690 r3): a padded " active " was a safe
            # unknown-selector error before round 2 and must stay one -- the
            # strip() collapse made a rejected spelling destructive.
            target_bv = self._resolve_sole_target_for_close()
        else:
            target_bv = self.targets.resolve(target)
            # #996 review: a destructive close does not take the `.bndb`-strip
            # convenience (#312). Once the raw `hello` is closed, `-t hello`
            # names `hello.bndb` only through that alias -- say so, rather than
            # tear down the database the caller may not have meant.
            stripped = self.targets.stripped_only_match(target, target_bv)
            if stripped is not None:
                filename, listed = stripped
                raise RuntimeError(
                    f"close_binary: {str(target)!r} names {filename} only through "
                    f"its `.bndb`-stripped name; {LISTED_SELECTOR_LEAD}"
                    f"{shlex.quote(listed)}"
                )

        # Target-based close takes priority and must succeed even when
        # _headless_views is empty: GUI-opened views resolve fine but are not
        # tracked in _headless_views, so the old "no binaries loaded" guard ran
        # before this branch and made every target-based close fail on a GUI
        # bridge (#86 Problem B). Close on the main thread (a no-op marshal when
        # already there) so closing a GUI view is safe, and only prune
        # _headless_views when the view is actually tracked there.
        if target_bv is not None:
            closed = [_snapshot(target_bv)]
            _run_on_main_thread(lambda: target_bv.file.close())
            self.targets.forget(target_bv)
            with _headless_views_lock:
                _headless_views[:] = [v for v in _headless_views if v is not target_bv]
            # Refresh the registry's open-binaries list after a close (#80).
            # Outside _headless_views_lock: _write_registry -> refresh re-acquires
            # that non-reentrant lock, so writing inside it would deadlock.
            self._write_registry()
            return {"closed": closed}

        # #613: path/--all close over the FULL open-view set (GUI tabs plus
        # any _headless_views), not _headless_views alone. GUI-opened tabs are
        # visible to `target list` and closeable via `close -t`, but a pure-GUI
        # session left `_headless_views` empty, so the old guard below fired
        # before any path/all-close ever saw a GUI tab. Snapshot OUTSIDE
        # _headless_views_lock: _collect_open_views() itself takes that lock to
        # merge in tracked headless views, and it is non-reentrant (#80/#86);
        # strict=True refuses instead of silently closing off a lossy tab
        # count if a per-tab UI query raised mid-walk (#613 hardening,
        # carried from #691).
        views = list(_collect_open_views(strict=True))
        if not views:
            raise RuntimeError("No binaries are currently loaded")

        if all_:
            to_close = views
        else:
            resolved = str(Path(path).expanduser().resolve())
            to_close = []
            for bv in views:
                filename = str(getattr(bv.file, "filename", ""))
                if filename == resolved or str(Path(filename).resolve()) == resolved:
                    to_close.append(bv)

            if not to_close:
                raise RuntimeError(
                    f"No loaded binary matches path: {path}. To close by selector "
                    f"(as `bn target list` shows it), use `bn close -t <selector>`."
                )

        # Dedup by BN's handle-based equality, not id(). _collect_open_views()
        # already collapses wrappers per core view (#714), but this is the
        # destructive path: it stays defensive about the list it is handed
        # rather than trusting the walk. Closing/reporting one core view once
        # per wrapper would run N blocking main-thread round trips for one tab
        # (the exact contention #658 was about) and return N identical `closed`
        # rows to the caller.
        to_close = list(dict.fromkeys(to_close))

        # Close on the main thread OUTSIDE any lock (#658): a blocking
        # cross-thread round trip -- like the _headless_views_lock-held one
        # this replaces -- must never run while that lock is held, or a
        # same-thread re-acquire (via _collect_open_views()/_write_registry())
        # deadlocks (#80/#86).
        closed = []
        succeeded: list[Any] = []
        close_failed = False
        try:
            for bv in to_close:
                closed.append(_snapshot(bv))
                _run_on_main_thread(lambda v=bv: v.file.close())
                self.targets.forget(bv)
                succeeded.append(bv)
        except BaseException:
            close_failed = True
            raise
        finally:
            # Prune out of _headless_views only the views THIS call actually
            # closed (#613 review): if v.file.close() raises partway through
            # `to_close`, the not-yet-attempted (or currently failing) views
            # are still open and must stay tracked -- pruning the whole
            # attempted set here would falsely mark them closed. The snapshot
            # above can hold headless-tracked views, GUI-only views, or a mix
            # of both -- never assume all-close means only headless views
            # existed. By handle equality, not id(): a _headless_views entry
            # whose UI-walk twin won the dict.fromkeys() dedup above must
            # still be pruned. Runs in `finally` so a close raising partway
            # through the loop still reconciles every view closed before the
            # failure.
            #
            # Lock scope (#658/#80/#86): the set build and the list filter are
            # pure computation (BN's handle-address __eq__/__hash__), so the
            # only thing done under _headless_views_lock is the rebind. The
            # registry write below is NOT cheap -- _write_registry() ->
            # refresh() -> _collect_open_views() is a blocking main-thread
            # round trip that re-acquires this very non-reentrant lock -- so
            # it stays strictly outside the `with`.
            closed_views = set(succeeded)
            with _headless_views_lock:
                _headless_views[:] = [v for v in _headless_views if v not in closed_views]

            # Always refresh the registry (#80), even on a mid-loop failure,
            # so already-closed views stop being advertised as open on disk
            # instead of only doing so when the whole loop succeeds.
            try:
                self._write_registry()
            except Exception as registry_exc:
                # A `finally` that raises REPLACES the in-flight exception. The
                # close failure is the caller's primary diagnosis and must not
                # be swapped out for a secondary registry-write error (which
                # can raise on its own: mkstemp/os.replace/ensure_private_dir).
                # Log and let the original propagate. With no close failure in
                # flight there is nothing to mask, so the registry error is the
                # real result and still surfaces.
                if not close_failed:
                    raise
                bn.log_error(
                    "bn close: registry refresh failed after a partial close "
                    f"({registry_exc}); the close error below is the primary "
                    "failure"
                )
        return {"closed": closed}

    def _resolve_sole_target_for_close(self) -> Any:
        """Resolve a bare close to the single open target, else refuse.

        Serves both an absent target and the volatile ``active`` literal. Unlike
        ``targets.resolve(None)`` this never consults the focused GUI tab: with
        more than one target open the request is ambiguous and a destructive
        close must not pick one. With exactly one open, the view is taken
        straight from the same ``refresh()`` snapshot the ==1 decision used
        (a record lookup by ``view_id``, not a second resolver pass).

        ``strict=True`` (#613 hardening, carried from #691): ``refresh()`` /
        ``_collect_open_views()`` swallow per-tab UI exceptions so a single
        flaky tab never breaks `target list`, but that means the count this
        ==1 gate decides on can be silently lossy -- a transient enumeration
        failure could hide a second open tab and let a bare close destroy the
        one tab it could see. Refuse loudly instead of trusting that count."""
        targets = self.targets.refresh(strict=True)
        if not targets:
            raise RuntimeError("No BinaryView targets are open")
        if len(targets) > 1:
            raise RuntimeError(
                format_multi_target_hint(
                    "close_binary needs a concrete target when multiple "
                    f"targets are open ({len(targets)}): pass a target "
                    "selector, a path, or all=true to close every open "
                    "target, including GUI tabs bn did not load. The volatile "
                    '"active" selector is not honored for close.',
                    targets,
                )
            )
        # Look the view up from the snapshot the ==1 decision was made on --
        # a second resolve() would re-refresh, so the count gate and the
        # actual close could examine different target sets.
        row = targets[0]
        manager = self.targets
        with manager._lock:
            record = manager._records.get(row["view_id"])
            view = record.view if record is not None else None
        if view is None:
            # The sole view died between the snapshot and the lookup (GUI tab
            # closed / GC). Say so -- an unknown-selector error listing that
            # same target as open would contradict itself.
            raise RuntimeError(
                "close_binary: the open target closed while resolving; "
                "nothing was closed -- rerun to see the current state"
            )
        return view

    def _save_database(self, target: str | None, path: str | None = None):
        # Same raw-client guards as close (#690 r4): save is the sibling WRITE
        # op, so a coerced non-string target (resolve(1) matches view_id "1")
        # or an explicit-but-empty operand must error, not write the wrong (or
        # a whitespace-named) .bndb to disk.
        if target is not None:
            if not isinstance(target, str):
                raise RuntimeError(
                    "save_database: target must be a string selector from "
                    "list_targets"
                )
            if not target.strip():
                raise RuntimeError(
                    "save_database: empty target selector; pass a selector "
                    "from list_targets or omit the target entirely"
                )
        if path is not None:
            if not isinstance(path, str):
                raise RuntimeError("save_database: path must be a string")
            if not path.strip():
                raise RuntimeError(
                    "save_database: empty path; pass a real output path or "
                    "omit it to save to the default <filename>.bndb"
                )
        bv = self.targets.resolve(target)
        # A project-backed view is persisted through tracked project files and
        # database snapshots, never by filename suffix -- the standalone path
        # below would write an untracked stray blob inside the .bnpr.
        if _project_file_of(bv) is not None:
            return project_ops.save_project_database(self, bv, path)
        filename = getattr(bv.file, "filename", "")
        explicit = path is not None
        if path:
            out = str(Path(path).expanduser().resolve())
        elif filename.endswith(".bndb"):
            out = filename
        else:
            out = filename + ".bndb"

        # #1072: the load side refuses a blob inside a `.bnpr` as a standalone
        # binary; the save side must refuse the mirror image, or a standalone
        # target writes an unregistered `.bndb` into another project's
        # `data/` -- a stray file project.bnpm knows nothing about. Judged on
        # the spelling given and its resolved form (file and directory
        # symlinks included), before anything is written. A project-backed
        # view never reaches here: it saved through the project API above.
        try:
            project_ops.refuse_raw_project_path(path if path else out, "save")
        except RuntimeError as exc:
            raise OperationFailure(
                "invalid_request",
                str(exc),
                requested={"path": out},
                observed={"request_sent": True, "written": False},
            ) from None

        # #867: REFUSE before the write, rather than disclosing after it.
        #
        # A save landing on a file another target already has open makes the
        # two targets one database from that moment -- BN dedups views by
        # file -- so a later `session restart` returns one target for both and
        # the instance comes back with fewer targets than it had (measured
        # 2 -> 1, rc 0). #857 made that DISCLOSED; the collapse itself
        # survived, and disclosure after an irreversible write is the weaker
        # half of the pair.
        #
        # Refusing costs nothing the caller cannot recover: nothing is
        # written, so no annotation is lost and the two ways out are one
        # command away. The alternative considered and rejected was to keep
        # the save and have restart reopen the re-homed target from its own
        # binary -- that preserves the COUNT by bringing the target back as
        # raw bytes with its analysis gone, which is the silent-data-loss
        # shape #753 exists to stop.
        #
        # Best-effort in the same direction as the post-write disclosure: a
        # probe that cannot answer must not block a legitimate save, so only
        # a POSITIVE match refuses. The post-write disclosure stays as the
        # backstop for the window between this check and the write.
        try:
            collision = self.targets.open_target_for_path(out, exclude=bv)
        except Exception:  # noqa: BLE001 - an unanswerable probe refuses nothing
            collision = None
        if collision:
            raise OperationFailure(
                "invalid_request",
                f"save refused: {out} is already open as target "
                f"{collision.get('selector')!r} ({collision.get('target_id')}). "
                "Saving here would make the two targets one database, so a "
                "later `session restart` would return one target for both. "
                "Save elsewhere with --path, or close the other target first.",
                requested={"path": out},
                observed={"collides_with_open_target": collision,
                          "request_sent": True, "written": False},
            )

        # #889c finding 1: decide OWNERSHIP BEFORE THE WRITE.
        #
        # `_is_own_database_destination` asks "is this destination the
        # target's own database", and #869 made it answer by file identity so
        # a hard-linked spelling of the sibling is recognised. But it was
        # evaluated AFTER `create_database`, and that write REPLACES the
        # destination's inode (measured: sibling 2 links -> destination 1 new
        # link) -- so by the time the gate ran, the hard link no longer shared
        # an inode with anything and the gate answered False. `database_path`
        # went unrecorded and the next `session restart` reopened the STALE
        # database: the #753 silent-drop shape, reached through a spelling and
        # surviving the identity fix because the identity was gone by then.
        #
        # The pre-write moment is the only one where the question is
        # answerable, so the answer is captured here and consumed after. Both
        # candidate destinations are decided now: the primary, and the cache
        # path the read-only fallback may write instead.
        # The bytes this view describes are whatever it RECORDED when the bridge
        # opened it (`_stamp_opened_view`), or whatever the database it was
        # restored from recorded. Never the file on disk now: hashing at save
        # time certified a file replaced between load and save as this
        # database's source, and the stale database then matched forever
        # (review P1). `create_database` serialises the record as it stands,
        # so a save and an export both carry it. The cache fallback is keyed
        # on the same hash. A raw-homed view with no record (a GUI tab the
        # bridge did not open, a stamp that failed at load) saves unstamped;
        # a later load verifies that database from the bytes it stores.
        identity = _recorded_source_identity(bv)
        try:
            cache_path = str(_cache_bndb_path(
                filename or out, identity.sha256 if identity else None))
        except Exception:  # noqa: BLE001 - no cache path is not ownership
            cache_path = None
        own_primary = _is_own_database_destination(out, filename, cache_path)
        # A database view saved over its own file (the default for a target
        # opened from a `.bndb`): neither an export nor a re-home. Decided now
        # for the same reason as above -- the write replaces the inode.
        in_place = bool(filename) and _same_file(out, filename)
        own_cache = (
            cache_path is not None
            and _is_own_database_destination(cache_path, filename, cache_path)
        )

        def _attempt(dest: str, *, make_parent: bool = False) -> str:
            dp = Path(dest)
            if make_parent:
                # User-chosen --out destination for a saved .bndb, NOT our cache
                # tree: honor the caller's permissions, don't force 0o700.
                dp.parent.mkdir(parents=True, exist_ok=True)
            if not dp.parent.exists():
                raise RuntimeError(
                    f"Cannot save database to {dest}: directory does not exist: {dp.parent}"
                )
            # create_database returns a bool: False means Binary Ninja could not
            # write the file (e.g. an unwritable directory). A falsy result -- or
            # a path that simply isn't there afterward -- is a hard failure so
            # callers never get a false "saved".
            try:
                created = bv.create_database(dest)
            except Exception as exc:  # noqa: BLE001 - surface BN I/O errors cleanly
                raise RuntimeError(f"Failed to save database to {dest}: {exc}") from exc
            if created is False or not dp.exists():
                raise RuntimeError(
                    f"Failed to save database to {dest}: Binary Ninja reported no file was "
                    "written (check that the directory exists and is writable)"
                )
            return dest

        def _restore_filename() -> bool:
            """Undo create_database's re-home of the live view back to the original
            file. BN rebinds bv.file.filename to whatever .bndb it just wrote, and
            the target selector is derived live from that filename -- so without
            this restore a save (explicit --path #256, default <binary>.bndb, OR
            the RO->cache fallback #285) silently rekeys the -t <basename> selector
            a caller is already using. Every save is persistence, not an identity
            move, so the live target keeps its original filename. Returns True if
            the view's filename is (or already was) the original; False if the
            restore could not be applied -- the caller then surfaces a degraded
            result instead of claiming a clean save."""
            if not filename:
                return True
            try:
                bv.file.filename = filename
            except Exception:  # noqa: BLE001 - report degraded, never crash the save
                return False
            return str(getattr(bv.file, "filename", "")) == filename

        try:
            saved = _attempt(out)
        except RuntimeError as exc:
            # The common VR case is a binary on a read-only mount (firmware
            # image): the default <binary>.bndb write fails. Rather than lose the
            # annotations, retry into a writable cache dir and report where it
            # landed (#214). An EXPLICIT --path failure stays a hard error -- the
            # user chose that location, so a silent relocation would be wrong.
            if explicit:
                # create_database may have re-homed bv.file.filename to the failed
                # copy path before raising; restore the original identity so a
                # failed --path save never strands the live selector (#256 review).
                _restore_filename()
                raise
            # Shared with the load path (`_resolve_bndb_sidecar`) so a later load
            # of the same binary finds this copy and restores the annotations (#318).
            if cache_path is None:
                raise exc
            # The cache is shared by every instance using this BN_CACHE_DIR, and
            # a view opened from the raw bytes (`--no-bndb`, or `--quick`, which
            # never restores a cache entry, #956) did not load the entry that
            # may already sit at this name. Overwriting it silently replaced
            # another run's saved analysis with this one. Write it only when it
            # is new, or is this view's own: opened from it, or written by an
            # earlier save of this view.
            if self._cache_holds_other_work(bv, cache_path, filename):
                _restore_filename()
                raise OperationFailure(
                    "invalid_request",
                    f"save refused: {out} is not writable, and the cache fallback "
                    f"{cache_path} already holds a database this target was not "
                    "loaded from (another run's saved analysis of these bytes); "
                    "overwriting it would discard that work. Save elsewhere with "
                    "`bn save <path>`, or close this target and `bn load "
                    f"{shlex.quote(cache_path)}` to continue from that database.",
                    requested={"path": out},
                    observed={"cache_entry_exists": cache_path,
                              "request_sent": True, "written": False},
                )
            try:
                saved = _attempt(cache_path, make_parent=True)
            except Exception:
                # ANY fallback failure (incl. an OSError from the cache-dir mkdir
                # if it too is unwritable) re-raises the ORIGINAL default-path
                # error -- that's the actionable message, not the fallback's.
                raise exc
            self.targets.clear_dirty(bv)
            result = {"ok": True, "saved": True, "path": saved, "fallback": True, "requested_path": out}
            # The cache write re-homed the live view to the copy; the RO original
            # is intact, so restore the original filename -- otherwise the
            # -t <basename> selector silently rekeys to <basename>.<hash>.bndb (#285).
            if not _restore_filename():
                result["rehomed"] = True
                result["note"] = (
                    f"Saved to {saved}, but could not restore the live target's "
                    f"original filename ({filename!r}); the in-memory view is now "
                    f"homed at {str(getattr(bv.file, 'filename', ''))!r}. The saved "
                    f"annotations are in the cache at {saved} -- load that to resume "
                    "(the original mount is read-only, so it has no adjacent .bndb)."
                )
            # AFTER the restore, not before. This is the CACHE branch, which a
            # read-only mount makes the only home for the analysis -- but
            # `create_database` has re-homed the live filename to the copy, so
            # calling this first meant `note_database`'s own "only when it
            # DIVERGES" guard saw filename == saved and recorded NOTHING. The
            # row then reported `database_path: null` and restart reopened the
            # raw bytes: the round-2 fix defeated by its companion guard, both
            # added in one commit, and invisible because the test's fake did not
            # re-home the way BN does (#857 review round 3).
            # The CACHE branch: consume the decision taken before the write
            # (#889c finding 1), because the write replaced the inode.
            if own_cache:
                self.targets.note_database(bv, saved)
            self._stamp_cache_writer(saved, result)
            _disclose_open_target_collision(self.targets, bv, saved, result)
            return result

        # `bv.create_database` re-homes the live view to whatever .bndb it wrote,
        # so the ORIGINAL selector (and `bn close <name>`) would stop resolving --
        # for an explicit --path copy (#256) AND for a default <binary>.bndb save,
        # which equally rekeys -t <basename> to <basename>.bndb (#285). A save is
        # persistence, not an identity move, so restore the original filename in
        # both cases. (When the target was loaded from a .bndb already, out == the
        # same file and the restore is a no-op.)
        if not _restore_filename():
            # The save landed on disk, but the live view is still re-homed to the
            # copy and we could not undo it. Surface a degraded success (rehomed)
            # rather than a clean one so callers know the original identity moved and
            # `bn close <selector>` may no longer resolve it (#256 review).
            self.targets.clear_dirty(bv)  # the bytes are persisted regardless
            # No record needed here, and this is not an omission: the restore
            # FAILED, so the live view is still homed at `saved` and a restart
            # reloads `filename` -- which IS that database. `note_database`'s
            # divergence guard would skip it for exactly this reason, so calling
            # it was dead code that read as if it were doing something (#857 r5).
            degraded = {
                "ok": True,
                "saved": True,
                "path": saved,
                "rehomed": True,
                "note": (
                    f"Saved to {saved}, but could not restore the live target's "
                    f"original filename ({filename!r}); the in-memory view is now "
                    f"homed at {str(getattr(bv.file, 'filename', ''))!r}. Re-open the "
                    "original path to restore its selector."
                ),
            }
            # The collision disclosure is unconditional in the docs, so it must
            # be unconditional here too -- this degraded path wrote a real file
            # and can land on another open target exactly like the clean one.
            _disclose_open_target_collision(self.targets, bv, saved, degraded)
            self._stamp_cache_writer(saved, degraded)
            return degraded
        self.targets.clear_dirty(bv)  # mutations are now persisted (L15)
        # #753: the live filename was just restored to the ORIGINAL path, so from
        # here on nothing in the view says where its analysis actually lives.
        # Record it, or `session restart` reopens the raw bytes and discards this
        # save silently.
        #
        # DEFAULT saves only. An explicit `--path` save is a copy -- an EXPORT,
        # not the target's new home -- so recording it re-pointed the target's
        # restart identity at the copy: restart reopened the export instead of
        # the database the target IS, and a since-deleted scratch export made
        # that target fail to reload and vanish. That is the identity move
        # `_restore_filename` exists to prevent, deferred one step to restart
        # (#857 round-4 regression, introduced by this change).
        result = {"ok": True, "saved": True, "path": saved}
        if own_primary or in_place:
            self.targets.note_database(bv, saved)
        else:
            # An EXPORT (#1036 items 4-5): recorded in its own ledger so a
            # reload of the copy pairs with this view, and SAID to be an
            # export, with where the target itself still saves and restarts
            # from.
            self.targets.note_export(bv, saved)
            result["export"] = True
            default_path = (
                filename if filename.endswith(".bndb") else f"{filename}.bndb"
            ) if filename else None
            result["default_save_path"] = default_path
            # Where a plain save goes when the default is not writable, and --
            # judged by the same predicate the save itself applies -- whether
            # that fallback is refused today because the cache entry holds
            # work this target did not load (review round 1, finding 6). The
            # current state of the cache, not a prediction of writability.
            if default_path and default_path != filename and cache_path:
                result["default_cache_fallback"] = cache_path
                result["default_cache_fallback_refused"] = self._cache_holds_other_work(
                    bv, cache_path, filename)
            result["restart_path"] = self.targets.recorded_database(bv) or filename or None
            result["restart_path_is_database"] = bool(
                self.targets.recorded_database(bv) or filename.endswith(".bndb"))
        self._stamp_cache_writer(saved, result)
        _disclose_open_target_collision(self.targets, bv, saved, result)
        return result

    def _cache_holds_other_work(self, bv, cache_path: str, filename: str) -> bool:
        """Does the cache entry at *cache_path* exist and hold a database this
        target was neither opened from nor wrote with an earlier save? Then a
        default save that falls back to it is refused rather than overwrite
        another run's analysis."""
        return Path(cache_path).exists() and not (
            _same_file(cache_path, filename)
            or _same_file(self.targets.recorded_database(bv), cache_path)
        )

    def _stamp_cache_writer(self, saved: str, result: dict[str, Any]) -> None:
        """After a save that wrote a SHARED cache entry, record who wrote it
        beside the entry (#1036 item 1): a later load restores that entry by
        default only for this instance or one of these project roots. Never
        fails the save, which already reached disk; a record that could not be
        written leaves the entry unclaimed, so every load reports it instead of
        restoring it, and the result says so."""
        if not read_listing.is_cache_database(saved):
            return
        with self._teardown_lock:
            roots = sorted(self._project_roots)
        process = _this_process_identity()
        writer = {"instance_id": self.instance_id,
                  "pid": process["pid"] if process else None,
                  "project_roots": roots}
        error = _record_cache_writer(Path(saved), self.instance_id, roots)
        if error is not None:
            writer["error"] = error
        result["cache_writer"] = writer

    def _target_info(self, selector: str | None, *, verbose: bool = False):
        # #775: ONE snapshot for both halves. This used to resolve (which
        # refreshes) and then refresh again, so a load/close landing between the
        # two calls let the resolved view and the record describing it come from
        # different samples of GUI state -- an inconsistent answer, not just a
        # redundant rebuild.
        bv, targets = self.targets.resolve_with_snapshot(selector)
        record = None
        for item in targets:
            if item["active"] and selector in (None, "", "active"):
                record = item
                break
            if selector and self.targets.matches_target(item["target_id"], selector):
                record = item
                break
        quick = bv in _quick_loaded_views
        unanalyzed = bv in _unanalyzed_views
        filename = str(getattr(getattr(bv, "file", None), "filename", "") or "")
        try:
            import_symbol_count = int(
                read_misc._imports(
                    # #775: the view this call already resolved, not a fresh
                    # resolve -- otherwise the count is read from a second
                    # snapshot and can describe a different target than the rest
                    # of this answer.
                    _PinnedViewContext(self.ctx, bv),
                    selector,
                    count_only=True,
                ).get("count", 0)
            )
        except Exception:
            import_symbol_count = None
        info = {
            **(record or {}),
            "path": filename,
            "filename": filename,
            "basename": Path(filename).name if filename else None,
            "arch": str(getattr(bv, "arch", "")),
            "platform": str(getattr(bv, "platform", "")),
            # The two facts needed to decode a raw word out of this target, which
            # `arch` alone does not give: the name is a *label*, and a consumer that
            # maps it to a width/byte order is guessing for every architecture it
            # did not enumerate (SPARC, anything custom, a future BN arch). Both are
            # already computed here for the evidence readers -- `_pointer_size`
            # prefers `bv.address_size` and `_byteorder` reads `bv.endianness` --
            # so publishing them costs nothing and removes the guess.
            #
            # Load-bearing for anything that symbolizes a pointer table out of a
            # hex dump: a word decoded at the wrong width does not merely fail to
            # match a symbol, it can collide with a real address and print a
            # confident wrong name.
            "address_size": self.ctx._pointer_size(bv),
            "endianness": self.ctx._byteorder(bv),
            # Preferred/image base BN loaded the view at (#564). For a PIE ELF this
            # is BN's chosen preferred base (commonly 0x400000 on x86_64), NOT ELF
            # VA 0 -- dynamic tools need it to rebase a BN address to runtime
            # (runtime = module_base + (bn_addr - image_base)). bv.start is the
            # authoritative source; agents previously fell back to
            # `py exec "result['value']=hex(bv.start)"` or guessed 0x400000.
            "image_base": hex(getattr(bv, "start", 0)),
            "entry_point": hex(getattr(bv, "entry_point", 0)),
            # Machine-readable analysis state so callers can tell a --quick view
            # (strings/full function set pending `bn refresh`) or a restore-failed
            # raw .bndb (#458) from a real one.
            "analyzed": not quick and not unanalyzed,
            "analysis_state": (
                "quick" if quick else "unanalyzed" if unanalyzed else "full"
            ),
            # #733: set explicitly rather than inherited from the row above,
            # because `record` can be absent (no matching row) and the whole
            # point of the field is that it is never silently missing on the
            # read path. `TargetManager._lock` is an RLock, so asking the
            # ledger here is safe.
            "unsaved": self.targets.is_dirty(bv),
            "engine_modified": _view_engine_modified(bv),
            # Pollable analysis phase/progress (#321): while a `bn refresh` runs on
            # another connection, this advances (refresh no longer holds the
            # read-blocking lock) so an agent can watch a large-target analysis
            # instead of guessing whether the bridge is wedged.
            "analysis_progress": _analysis_progress(bv),
            # Function-count summary every agent reaches for (#122).
            **_function_name_summary(bv),
            "import_symbol_count": import_symbol_count,
            "import_count_definition": {
                "import_symbol_count": "rows returned by imports",
                "imported_function_count": "callable imported function targets",
            },
            # #969: the dependency answer an agent asks `target info` for first
            # (DT_NEEDED, plus DT_SONAME / DT_RPATH / DT_RUNPATH), which used
            # to live only in `imports --summary`.
            **read_misc._dynamic_link_info(bv),
            # #793: the SAME annotation block `evidence orient` publishes, from
            # the same builder, so the two surfaces cannot disagree about whether
            # this view already carries inherited state. Orient answered this
            # while `target info` -- the command every agent reaches for first --
            # had no annotation key at all, so a cached .bndb read as a pristine
            # view until a separate `bn comment list` pass contradicted it.
            "existing_annotations": read_listing._existing_annotations(
                self.ctx, bv, filename=filename,
                source_verified=_source_verdict(bv),
            ),
        }
        # --verbose surfaces the segment map (r/w/x ranges) so reaching for it on
        # target info -- the natural reflex, since function info accepts it -- is
        # rewarded with real detail instead of an "unrecognized arguments". (F21)
        if verbose:
            info["segments"] = _segment_entries(bv)
        return info

    def _refresh(self, selector: str | None):
        # #321: hold only the write GATE (which serializes other writers) around the
        # possibly-multi-minute analysis -- NOT the exclusive target lock. BN allows
        # concurrent reads while update_analysis_and_wait() runs (verified), so
        # `target info` / `function list` / analysis-progress polls stay responsive
        # on other connections and an agent can watch progress instead of guessing
        # whether the bridge is wedged. The brief exclusive window at the end only
        # flips the per-view analysis-state flags. (refresh is @op lock="none" so it
        # self-manages locking, mirroring load_binary's unlocked analysis phase.)
        #
        # #522: resolve the target INSIDE the gate, not before it. Because refresh
        # is lock="none", a concurrent close_binary/save_database (lock="write")
        # that ran between an earlier out-of-gate resolve and the gate acquisition
        # could invalidate/close the view, leaving update_analysis_and_wait() to
        # run on a dead view (TOCTOU). Acquiring the gate first serializes refresh
        # against those writers before we ever touch the view.
        with self._write_gate.refresh(), self._write_gate:
            # Bare CLI requests deliberately skip list_targets so a duplicate
            # reaches the reservation before any target read can block. Reuse
            # the sole-target gate here, then carry its identity-only pin into
            # both analysis and the reply rather than following GUI focus.
            if selector is None:
                selector = self.targets.pin_destructive_target("refresh", selector)
            bv = self._resolve_view(selector)
            started = time.monotonic()
            with self._write_gate._state:
                self._write_gate._refresh = {"since": started, "view": bv}
            # #996: gated reads on other connections see the refresh running and
            # say "retry", instead of telling the agent to start another one.
            _refreshing_views[bv] = started
            try:
                bv.update_analysis_and_wait()
                with self._target_lock.write():
                    _quick_loaded_views.discard(bv)
                    # Only clear the #458 unanalyzed flag if analysis actually produced
                    # functions -- a refresh on a raw-only container (no product view)
                    # is a no-op and must stay "unanalyzed", not be mislabeled "full".
                    if _view_function_count(bv) > 0:
                        _unanalyzed_views.discard(bv)
            finally:
                _refreshing_views.pop(bv, None)
        # Build the response under the READ lock: the tail read touches live view
        # state (bv.functions / arch / analysis_progress), and the instant we drop
        # the write gate a queued mutation can begin writing the same view -- so
        # serialize this read against writers like every other read op does.
        # It waits even under `no_wait`: the analysis already ran, so answering
        # "refused instead of queued" now would be false (#992).
        with self._target_lock.read(may_refuse=False):
            target = self._target_info(selector)
        return {"refreshed": True, "target": target}

    # ---- BridgeContext seam shims (bodies live in seam.py) --------------
    # Resolution / ABI / address-context helpers were relocated into the
    # BridgeContext seam (self.ctx). These thin delegating shims keep every
    # internal caller and the direct test call sites working unchanged.

    def _resolve_view(self, *a, **k):
        return self.ctx._resolve_view(*a, **k)

    def _find_function(self, *a, **k):
        return self.ctx._find_function(*a, **k)

    def _find_functions_by_name(self, *a, **k):
        return self.ctx._find_functions_by_name(*a, **k)

    def _resolve_scope_functions(self, *a, **k):
        return self.ctx._resolve_scope_functions(*a, **k)

    def _find_symbols_by_name(self, *a, **k):
        return self.ctx._find_symbols_by_name(*a, **k)

    def _resolve_rename_target(self, *a, **k):
        return self.ctx._resolve_rename_target(*a, **k)

    def _resolve_address_operand(self, *a, **k):
        return self.ctx._resolve_address_operand(*a, **k)

    def _functions_containing(self, *a, **k):
        return self.ctx._functions_containing(*a, **k)

    def _sections_at(self, *a, **k):
        return self.ctx._sections_at(*a, **k)

    def _segment_at(self, *a, **k):
        return self.ctx._segment_at(*a, **k)

    def _symbol_at(self, *a, **k):
        return self.ctx._symbol_at(*a, **k)

    def _function_entry_for_address(self, *a, **k):
        return self.ctx._function_entry_for_address(*a, **k)

    def _raw_sections_at(self, *a, **k):
        return self.ctx._raw_sections_at(*a, **k)

    def _section_semantics_name(self, *a, **k):
        return self.ctx._section_semantics_name(*a, **k)

    def _address_is_code(self, *a, **k):
        return self.ctx._address_is_code(*a, **k)

    def _resolve_data_string(self, *a, **k):
        return self.ctx._resolve_data_string(*a, **k)

    def _address_context(self, *a, **k):
        return self.ctx._address_context(*a, **k)

    def _function_object_at(self, *a, **k):
        return self.ctx._function_object_at(*a, **k)

    def _safe_disassembly(self, *a, **k):
        return self.ctx._safe_disassembly(*a, **k)

    def _pointer_size(self, *a, **k):
        return self.ctx._pointer_size(*a, **k)

    def _byteorder(self, *a, **k):
        return self.ctx._byteorder(*a, **k)

    def _supports_thumb_pointer_tags(self, *a, **k):
        return self.ctx._supports_thumb_pointer_tags(*a, **k)

    def _read_pointer_value(self, *a, **k):
        return self.ctx._read_pointer_value(*a, **k)

    def _normalize_code_pointer(self, *a, **k):
        return self.ctx._normalize_code_pointer(*a, **k)

    def _find_variable_by_storage(self, *a, **k):
        return vars_mod._find_variable_by_storage(*a, **k)

    def _variable_source_name(self, *a, **k):
        return vars_mod._variable_source_name(*a, **k)

    def _variable_identifier(self, *a, **k):
        return vars_mod._variable_identifier(*a, **k)

    def _local_id(self, *a, **k):
        return vars_mod._local_id(*a, **k)

    def _variable_entry(self, *a, **k):
        return vars_mod._variable_entry(*a, **k)

    def _variable_marker(self, *a, **k):
        return vars_mod._variable_marker(*a, **k)

    def _iter_canonical_variables(self, *a, **k):
        return vars_mod._iter_canonical_variables(*a, **k)

    def _iter_hlil_variables(self, *a, **k):
        return vars_mod._iter_hlil_variables(*a, **k)

    def _format_hlil_tree(self, *a, **k):
        return il_format._format_hlil_tree(*a, **k)

    def _function_text(self, *a, **k):
        return il_format._function_text(*a, **k)

    def _instruction_length(self, *a, **k):
        return il_format._instruction_length(*a, **k)

    def _disasm_entry(self, *a, **k):
        return il_format._disasm_entry(*a, **k)

    def _structured_disasm_entries(self, *a, **k):
        return il_format._structured_disasm_entries(*a, **k)

    def _disasm_text(self, *a, **k):
        return il_format._disasm_text(*a, **k)

    def _sort_variable_entries(self, *a, **k):
        return vars_mod._sort_variable_entries(*a, **k)

    def _list_locals(self, *a, **k):
        return vars_mod._list_locals(*a, **k)

    def _find_variables_by_name(self, *a, **k):
        return vars_mod._find_variables_by_name(*a, **k)

    def _find_variable_selector(self, *a, **k):
        return vars_mod._find_variable_selector(*a, **k)

    def _function_size(self, *a, **k):
        return il_format._function_size(*a, **k)

    def _function_metadata(self, *a, **k):
        return il_format._function_metadata(*a, **k)

    def _comment_map(self, *a, **k):
        return il_format._comment_map(*a, **k)

    def _il_op_name(self, *a, **k):
        return il_format._il_op_name(*a, **k)

    def _llil_constant_value(self, *a, **k):
        return il_format._llil_constant_value(*a, **k)

    def _coerce_il_list(self, *a, **k):
        return il_format._coerce_il_list(*a, **k)

    def _iter_llil_instructions(self, *a, **k):
        return il_format._iter_llil_instructions(*a, **k)

    def _hlil_candidates_for_llil(self, *a, **k):
        return il_format._hlil_candidates_for_llil(*a, **k)

    def _il_parent(self, *a, **k):
        return il_format._il_parent(*a, **k)

    def _hlil_marker(self, *a, **k):
        return il_format._hlil_marker(*a, **k)

    def _hlil_type_name(self, *a, **k):
        return il_format._hlil_type_name(*a, **k)

    def _hlil_text_is_local(self, *a, **k):
        return il_format._hlil_text_is_local(*a, **k)

    def _hlil_condition_is_meaningful(self, *a, **k):
        return il_format._hlil_condition_is_meaningful(*a, **k)

    def _is_hlil_assignment_like(self, *a, **k):
        return il_format._is_hlil_assignment_like(*a, **k)

    def _is_hlil_control_flow(self, *a, **k):
        return il_format._is_hlil_control_flow(*a, **k)

    def _is_hlil_hard_boundary(self, *a, **k):
        return il_format._is_hlil_hard_boundary(*a, **k)

    def _is_hlil_trivial_wrapper(self, *a, **k):
        return il_format._is_hlil_trivial_wrapper(*a, **k)

    def _hlil_call_roots(self, *a, **k):
        return il_format._hlil_call_roots(*a, **k)

    def _select_local_hlil_node(self, *a, **k):
        return il_format._select_local_hlil_node(*a, **k)

    def _hlil_statement_text(self, *a, **k):
        return il_format._hlil_statement_text(*a, **k)

    def _hlil_pre_branch_condition(self, *a, **k):
        return il_format._hlil_pre_branch_condition(*a, **k)

    def _callsites_within_function(self, *a, **k):
        return read_listing._callsites_within_function(self.ctx, *a, **k)

    def _callsites(self, *a, **k):
        return read_listing._callsites(self.ctx, *a, **k)

    def _xrefs_to_address(self, *a, **k):
        return read_xrefs._xrefs_to_address(self.ctx, *a, **k)

    def _parse_function_address_bounds(self, *a, **k):
        return read_listing._parse_function_address_bounds(self.ctx, *a, **k)

    def _filtered_functions(self, *a, **k):
        return read_listing._filtered_functions(self.ctx, *a, **k)

    def _list_functions(self, *a, **k):
        return read_listing._list_functions(self.ctx, *a, **k)

    def _paged_function_result(self, *a, **k):
        return read_listing._paged_function_result(self.ctx, *a, **k)

    def _search_functions(self, *a, **k):
        return read_listing._search_functions(self.ctx, *a, **k)

    def _function_signature(self, *a, **k):
        return il_format._function_signature(*a, **k)

    def _pseudo_c_text(self, *a, **k):
        return il_format._pseudo_c_text(*a, **k)

    def _decompile_text(self, *a, **k):
        return il_format._decompile_text(*a, **k)

    def _analysis_stub_warning(self, *a, **k):
        return il_format._analysis_stub_warning(*a, **k)

    def _force_function_analysis(self, *a, **k):
        return read_decompile._force_function_analysis(self.ctx, *a, **k)

    def _decompile(self, *a, **k):
        return read_decompile._decompile(self.ctx, *a, **k)

    def _decompile_batch(self, *a, **k):
        return read_decompile._decompile_batch(self.ctx, *a, **k)

    def _function_info(self, *a, **k):
        return read_decompile._function_info(self.ctx, *a, **k)

    def _function_info_batch(self, *a, **k):
        return read_decompile._function_info_batch(self.ctx, *a, **k)

    def _get_prototype(self, *a, **k):
        return read_decompile._get_prototype(self.ctx, *a, **k)

    def _list_locals_for_function(self, *a, **k):
        return read_decompile._list_locals_for_function(self.ctx, *a, **k)

    def _list_frame_for_function(self, *a, **k):
        return read_decompile._list_frame_for_function(self.ctx, *a, **k)

    def _il(self, *a, **k):
        return read_decompile._il(self.ctx, *a, **k)

    def _disasm(self, *a, **k):
        return read_decompile._disasm(self.ctx, *a, **k)

    def _cfg(self, *a, **k):
        return read_decompile._cfg(self.ctx, *a, **k)

    # ------------------------------------------------------------------
    # Structured data-flow primitives (def-use / value-set / call graph)
    # ------------------------------------------------------------------

    def _il_function_for(self, *a, **k):
        return il_format._il_function_for(*a, **k)

    def _ssa_var_entry(self, *a, **k):
        return il_format._ssa_var_entry(*a, **k)

    def _collect_ssa_vars(self, *a, **k):
        return il_format._collect_ssa_vars(*a, **k)

    def _resolve_ssa_variable(self, *a, **k):
        return il_format._resolve_ssa_variable(*a, **k)

    def _structured_il(self, *a, **k):
        return read_decompile._structured_il(self.ctx, *a, **k)

    def _defuse(self, *a, **k):
        return read_decompile._defuse(self.ctx, *a, **k)

    def _serialize_pvs(self, *a, **k):
        return il_format._serialize_pvs(*a, **k)

    def _pvs_targets(self, *a, **k):
        return read_decompile._pvs_targets(self.ctx, *a, **k)

    def _resolved_calls(self, *a, **k):
        return read_decompile._resolved_calls(self.ctx, *a, **k)

    def _possible_values(self, *a, **k):
        return read_decompile._possible_values(self.ctx, *a, **k)

    def _pvs_determined(self, *a, **k):
        return il_format._pvs_determined(*a, **k)

    def _taint(self, *a, **k):
        return read_taint_slice._taint_op(self.ctx, *a, **k)

    def _taint_models(self, *a, **k):
        return read_taint_slice._taint_models_op(self.ctx, *a, **k)

    def _call_destination_value(self, *a, **k):
        return read_evidence._call_destination_value(self.ctx, *a, **k)

    def _target_entry_for_call(self, *a, **k):
        return read_evidence._target_entry_for_call(self.ctx, *a, **k)

    def _il_argument_texts(self, *a, **k):
        return read_evidence._il_argument_texts(self.ctx, *a, **k)

    @staticmethod
    def _safe_int(*a, **k):
        return read_evidence._safe_int(*a, **k)

    def _resolve_argument_value(self, *a, **k):
        return read_evidence._resolve_argument_value(self.ctx, *a, **k)

    def _call_arguments(self, *a, **k):
        return read_evidence._call_arguments(self.ctx, *a, **k)

    def _function_call_evidence(self, *a, **k):
        return read_evidence._function_call_evidence(self.ctx, *a, **k)

    def _function_thunk_summary(self, *a, **k):
        return read_evidence._function_thunk_summary(self.ctx, *a, **k)

    def _function_evidence(self, *a, **k):
        return read_evidence._function_evidence(self.ctx, *a, **k)

    def _pointer_table_for_view(self, *a, **k):
        return read_evidence._pointer_table_for_view(self.ctx, *a, **k)

    def _pointer_table(self, *a, **k):
        return read_evidence._pointer_table(self.ctx, *a, **k)

    def _call_descriptor_evidence(self, *a, **k):
        return read_evidence._call_descriptor_evidence(self.ctx, *a, **k)

    def _resolve_virtual_call(self, *a, **k):
        return read_evidence._resolve_virtual_call(self.ctx, *a, **k)

    def _hidden_surface(self, *a, **k):
        return read_evidence._hidden_surface(self.ctx, *a, **k)

    def _message_lens(self, *a, **k):
        return read_evidence._message_lens(self.ctx, *a, **k)

    def _class_list(self, *a, **k):
        return read_class._class_list(self.ctx, *a, **k)

    def _class_show(self, *a, **k):
        return read_class._class_show(self.ctx, *a, **k)

    def _iter_il_instructions(self, *a, **k):
        return il_format._iter_il_instructions(*a, **k)

    @staticmethod
    def _ssa_vars_from(*a, **k):
        return read_taint_slice._ssa_vars_from(*a, **k)

    def _build_backward_trace(self, *a, **k):
        return read_taint_slice._build_backward_trace(self.ctx, *a, **k)

    def _is_parameter_ssa_var(self, *a, **k):
        return read_taint_slice._is_parameter_ssa_var(self.ctx, *a, **k)

    def _resolve_callee(self, *a, **k):
        return read_taint_slice._resolve_callee(self.ctx, *a, **k)

    def _resolve_thunk(self, *a, **k):
        return read_taint_slice._resolve_thunk(self.ctx, *a, **k)

    @staticmethod
    def _extract_dest_address(*a, **k):
        return read_taint_slice._extract_dest_address(*a, **k)

    def _find_return_vars(self, *a, **k):
        return read_taint_slice._find_return_vars(self.ctx, *a, **k)

    def _backward_slice(self, *a, **k):
        return read_taint_slice._backward_slice(self.ctx, *a, **k)

    def _xrefs(self, *a, **k):
        return read_xrefs._xrefs(self.ctx, *a, **k)

    def _xrefs_any(self, *a, **k):
        return read_xrefs._xrefs_any(self.ctx, *a, **k)

    def _import_symbol_name(self, *a, **k):
        return read_xrefs._import_symbol_name(*a, **k)

    def _find_import_symbol(self, *a, **k):
        return read_xrefs._find_import_symbol(self.ctx, *a, **k)

    def _xrefs_import_symbol(self, *a, **k):
        return read_xrefs._xrefs_import_symbol(self.ctx, *a, **k)

    def _scan_for_calls_to(self, *a, **k):
        return read_xrefs._scan_for_calls_to(self.ctx, *a, **k)

    def _resolve_type_field(self, *a, **k):
        return read_xrefs._resolve_type_field(self.ctx, *a, **k)

    def _field_xrefs(self, *a, **k):
        return read_xrefs._field_xrefs(self.ctx, *a, **k)

    def _types(self, *a, **k):
        return read_types._types(self.ctx, *a, **k)

    def _find_type(self, *a, **k):
        # Relocated to the BridgeContext seam to break the import cycle.
        return self.ctx._find_type(*a, **k)

    def _type_entry(self, *a, **k):
        # Relocated to the BridgeContext seam (joins find_type/render_type_layout
        # so read_types + the mutation engine depend only on the seam).
        return self.ctx._type_entry(*a, **k)

    def _current_type_entry(self, *a, **k):
        # Relocated to the BridgeContext seam (see _type_entry).
        return self.ctx._current_type_entry(*a, **k)

    def _type_info(self, *a, **k):
        return read_types._type_info(self.ctx, *a, **k)

    def _strings(self, *a, **k):
        return read_misc._strings(self.ctx, *a, **k)

    def _init_arrays(self, *a, **k):
        return read_evidence._init_arrays(self.ctx, *a, **k)

    def _needed_libraries(self, *a, **k):
        return read_misc._needed_libraries(*a, **k)

    def _imports(self, *a, **k):
        return read_misc._imports(self.ctx, *a, **k)

    def _exports(self, *a, **k):
        return read_misc._exports(self.ctx, *a, **k)

    def _imports_build_summary(self, *a, **k):
        return read_misc._imports_build_summary(*a, **k)

    def _sections(self, *a, **k):
        return read_misc._sections(self.ctx, *a, **k)

    def _go_functions(self, *a, **k):
        return read_go._go_functions(self.ctx, *a, **k)

    def _go_rename(self, selector, *, preview: bool = False):
        """Apply recovered Go function names from `.gopclntab` (#217). Composes the
        go_functions recovery with the batch-rename pipeline, renaming ONLY
        auto-named (``sub_``/``nullsub_``) functions BN already has at the
        pcln-derived address -- so a user's manual names are never clobbered and a
        PIE/rebase mismatch (no BN function at the address) is skipped, not
        mis-renamed.

        This intentionally bypasses the generic mutation engine for the
        homogeneous Go auto-name case. The generic path snapshots, diffs, and
        verifies thousands of one-function mutations under one exclusive lock,
        then `_go_rename` discards most of that heavy output. Direct chunked
        renaming keeps the exact auto-name guard, verifies by readback, rolls
        back preview/failure/cancel paths, and releases the target write lock
        between chunks so same-instance reads can answer (#365).

        The anti-wedge benefit is strongest at low read concurrency: a single
        concurrent reader interleaves in the gap between chunks (~one chunk of
        write latency, not the whole rename). Under heavy read fan-out the
        writer-priority lock still convoys -- each chunk re-drains the readers
        and re-blocks the next wave -- so a busy instance serializes rather than
        truly parallelizing. It never wedges or corrupts: rename, reads, and a
        client-timeout cancellation (full rollback) all complete.
        """
        with self._write_gate, mutation_engine._import_outcome(
            self.ctx, selector, preview, exclusive=self._target_lock.write, direct=True
        ) as finish:
            with self._target_lock.read():
                bv = self._resolve_view(selector)
                # #952: this op bypasses the generic engine, so it must apply the
                # engine's quick-view policy itself -- before the walk and before
                # any write. A quick view defines a sliver of the pcln entries, and
                # renaming that sliver reported a measured zero-candidate success
                # over a target whose functions were simply never discovered.
                mutation_engine.refuse_quick_view(
                    bv,
                    requested={"op": "go_rename", "preview": preview},
                    why=("Go rename only renames functions analysis has defined, so "
                         "it would skip almost every recovered pcln entry."),
                )
                recovered = read_go._go_functions(self.ctx, selector)
                items = recovered.get("items") or []
                candidates: list[dict[str, Any]] = []
                skipped_user_named = 0
                # #818 review: the DEFECT this closes was an envelope stating two
                # different totals for one question. `go functions` counts `defined`
                # by CONTAINMENT (#818), so on a view whose pcln addresses are
                # interior PCs of some body it reports `defined_count: 1848` -- and
                # this loop re-resolved with START-only `get_function_at`, matched
                # nothing, and returned `go_renamed_candidates: 0` with no bucket
                # accounting for the 1848. Every defined row now lands in exactly
                # one of the four buckets below (candidate / user-named / already
                # carries the Go name / no BN function STARTS there), so
                # `defined_count` reconciles with the sum on the rename side.
                #
                # A containment-only row is DISCLOSED, never renamed: the recovered
                # name belongs to the function that starts at the pcln entryoff, and
                # the containing function starts somewhere else, so applying it
                # would mislabel a body under a name that is not its own. That is
                # also why the auto-name guard cannot rescue it -- the guard compares
                # the current name against `sub_<addr>` for THIS address.
                skipped_already_named = 0
                skipped_interior_pc = 0
                for it in items:
                    if not it.get("defined"):
                        continue
                    try:
                        addr = int(it["address"], 16)
                    except (KeyError, ValueError, TypeError):
                        continue
                    # The walk guarantees a non-empty name for every item it emits
                    # (an unnamed entry is counted as `skipped` there), which is
                    # what keeps the four buckets a partition of `defined_count`.
                    new_name = str(it.get("name") or "")
                    if not new_name:
                        continue
                    fn, start_matched = read_go.resolve_pcln_function(bv, addr)
                    if fn is None or not start_matched:
                        skipped_interior_pc += 1
                        continue
                    current = str(getattr(fn, "name", "") or "")
                    if current == new_name:
                        skipped_already_named += 1
                        continue
                    if not _is_go_rename_auto_name(current, addr):
                        skipped_user_named += 1
                        continue
                    candidates.append({
                        "address": addr,
                        "before_name": current,
                        "new_name": new_name,
                    })

            if not candidates:
                result = {"kind": "go_rename", "success": True, "committed": False,
                          "preview": preview, "results": [],
                          "go_renamed_candidates": 0, "skipped_user_named": skipped_user_named,
                          "go_verified_count": 0, "go_committed_count": 0,
                          "go_failed_count": 0,
                          "defined_count": recovered.get("defined_count", 0)}
                return finish(_disclose_go_rename_skips(
                    result,
                    skipped_already_named=skipped_already_named,
                    skipped_interior_pc=skipped_interior_pc,
                ))

            return finish(self._apply_go_renames_chunked(
                bv,
                candidates,
                preview=preview,
                skipped_user_named=skipped_user_named,
                skipped_already_named=skipped_already_named,
                skipped_interior_pc=skipped_interior_pc,
                defined_count=recovered.get("defined_count", 0),
            ))

    def _go_rename_failure_row(
        self,
        candidate: dict[str, Any],
        status: str,
        message: str,
    ) -> dict[str, Any]:
        return {
            "op": "rename_symbol",
            "address": hex(int(candidate["address"])),
            "new_name": candidate.get("new_name"),
            "status": status,
            "message": message,
        }

    def _rollback_go_renames(self, bv, applied: list[dict[str, Any]]) -> bool:
        ok = True
        get_fn = getattr(bv, "get_function_at", None)
        if not callable(get_fn):
            return False
        for start in range(len(applied), 0, -GO_RENAME_CHUNK_SIZE):
            chunk = applied[max(0, start - GO_RENAME_CHUNK_SIZE):start]
            with self._target_lock.write():
                for candidate in reversed(chunk):
                    addr = int(candidate["address"])
                    fn = get_fn(addr)
                    if fn is None:
                        ok = False
                        continue
                    current = str(getattr(fn, "name", "") or "")
                    if current != candidate["before_name"]:
                        fn.name = candidate["before_name"]
                        current = str(getattr(fn, "name", "") or "")
                    if current != candidate["before_name"]:
                        ok = False
        return ok

    def _go_rename_cancelled(self, bv, applied: list[dict[str, Any]]) -> None:
        rolled_back = self._rollback_go_renames(bv, applied)
        if applied and not rolled_back:
            self.targets.mark_dirty(bv)
        suffix = "" if rolled_back else " (rollback failed; the view may be partially renamed)"
        raise RuntimeError(f"request cancelled during go rename{suffix}")

    def _apply_go_renames_chunked(
        self,
        bv,
        candidates: list[dict[str, Any]],
        *,
        preview: bool,
        skipped_user_named: int,
        defined_count: int,
        skipped_already_named: int = 0,
        skipped_interior_pc: int = 0,
    ) -> dict[str, Any]:
        get_fn = getattr(bv, "get_function_at", None)
        if not callable(get_fn):
            return _disclose_go_rename_skips(
                {"kind": "go_rename", "success": False, "committed": False,
                 "preview": preview, "rolled_back": True,
                 "results": [{"op": "rename_symbol", "status": "unsupported",
                              "message": "BinaryView does not support get_function_at"}],
                 "go_renamed_candidates": len(candidates),
                 "go_verified_count": 0, "go_failed_count": 1,
                 "go_committed_count": 0,
                 "skipped_user_named": skipped_user_named,
                 "defined_count": defined_count},
                skipped_already_named=skipped_already_named,
                skipped_interior_pc=skipped_interior_pc,
            )

        applied: list[dict[str, Any]] = []
        failed_rows: list[dict[str, Any]] = []
        verified_count = 0
        skipped_during_apply = 0

        for start in range(0, len(candidates), GO_RENAME_CHUNK_SIZE):
            if _request_cancelled():
                self._go_rename_cancelled(bv, applied)
            chunk = candidates[start:start + GO_RENAME_CHUNK_SIZE]
            with self._target_lock.write():
                for candidate in chunk:
                    addr = int(candidate["address"])
                    fn = get_fn(addr)
                    if fn is None:
                        failed_rows.append(self._go_rename_failure_row(
                            candidate, "verification_failed", "Function missing before rename",
                        ))
                        break
                    current = str(getattr(fn, "name", "") or "")
                    if current == candidate["new_name"]:
                        continue
                    if current != candidate["before_name"]:
                        if _is_go_rename_auto_name(current, addr):
                            candidate = dict(candidate)
                            candidate["before_name"] = current
                        else:
                            skipped_during_apply += 1
                            continue
                    applied.append(candidate)
                    try:
                        fn.name = candidate["new_name"]
                    except Exception as exc:  # noqa: BLE001 - preserve all-or-nothing rename
                        failed_rows.append(self._go_rename_failure_row(
                            candidate, "verification_failed",
                            f"Live rename failed: {_serialize_error(exc)}",
                        ))
                        break
                    observed = str(getattr(fn, "name", "") or "")
                    if observed != candidate["new_name"]:
                        failed_rows.append(self._go_rename_failure_row(
                            candidate, "verification_failed", "Live rename readback disagreed",
                        ))
                        break
                    verified_count += 1
            if failed_rows:
                break

        rolled_back = True
        if preview or failed_rows:
            rolled_back = self._rollback_go_renames(bv, applied)
        committed = bool((not preview) and not failed_rows)
        success = bool(not failed_rows and (not preview or rolled_back))
        if (committed and verified_count) or (applied and not rolled_back):
            self.targets.mark_dirty(bv)

        skipped_total = skipped_user_named + skipped_during_apply
        result = {
            "kind": "go_rename",
            "success": success,
            "committed": committed,
            "preview": preview,
            "results": failed_rows,
            "go_renamed_candidates": len(candidates),
            "go_verified_count": verified_count,
            "go_failed_count": len(failed_rows),
            "go_committed_count": verified_count if committed else 0,
            "skipped_user_named": skipped_total,
            "defined_count": defined_count,
            "chunk_size": GO_RENAME_CHUNK_SIZE,
        }
        if preview or failed_rows:
            result["rolled_back"] = rolled_back
        if skipped_during_apply:
            result["skipped_changed_during_apply"] = skipped_during_apply
        if failed_rows and not rolled_back:
            result["message"] = "Rollback failed; the view may be partially renamed"
        elif preview and not rolled_back:
            result["message"] = "Preview rollback failed; the view may be partially renamed"
        return _disclose_go_rename_skips(
            result,
            skipped_already_named=skipped_already_named,
            skipped_interior_pc=skipped_interior_pc,
        )

    def _ascii_render(self, *a, **k):
        return read_misc._ascii_render(*a, **k)

    def _data_vars(self, *a, **k):
        return read_misc._data_vars(self.ctx, *a, **k)

    def _data_symbols(self, *a, **k):
        return read_misc._data_symbols(self.ctx, *a, **k)

    def _read(self, *a, **k):
        return read_misc._read(self.ctx, *a, **k)

    def _is_executable_address(self, *a, **k):
        return read_misc._is_executable_address(self.ctx, *a, **k)

    def _function_create(self, selector, address, preview: bool, *, allow_overlap: bool = False):
        # #628: same self-managed lock split as _mutation -- the op is
        # @op lock="none", so the write gate here serializes writers for the whole
        # call while create_comments._function_create holds the exclusive target
        # lock only around the create/readback/revert phases, NOT around the
        # post-create update_analysis_and_wait(). See _mutation.
        with self._write_gate, mutation_engine._import_outcome(
            self.ctx, selector, preview, exclusive=self._target_lock.write, direct=True
        ) as finish:
            return finish(create_comments._function_create(
                self.ctx, selector, address, preview, allow_overlap=allow_overlap,
                exclusive=self._target_lock.write,
            ))

    def _get_comment(self, *a, **k):
        return create_comments._get_comment(self.ctx, *a, **k)

    def _list_comments(self, *a, **k):
        return create_comments._list_comments(self.ctx, *a, **k)

    def _list_tag_types(self, *a, **k):
        return read_tags._list_tag_types(self.ctx, *a, **k)

    def _get_tags(self, *a, **k):
        return read_tags._get_tags(self.ctx, *a, **k)

    def _list_tags(self, *a, **k):
        return read_tags._list_tags(self.ctx, *a, **k)

    def _bundle_function(self, selector: str | None, identifier, out_path: str | None,
                         *, include_annotations: bool = False):
        bv = self._resolve_view(selector)
        func = self._find_function(bv, identifier)
        comments = self._comment_map(bv, func)
        decompile = self._decompile_text(bv, func)
        if not include_annotations:
            # #752: the bundle renders its own text, so it must apply the same
            # #740 redaction the `decompile` op applies by default -- otherwise
            # this artifact ships annotation bodies in full while the
            # identically-rendered `decompile` output strips them, and a reader
            # who checked `decompile` would conclude the artifact is clean.
            #
            # The `comments` map below is deliberately NOT gated: a labelled
            # annotation section is the bundle's documented payload, unlike
            # bodies silently inlined into the code a reader is about to read.
            # For the same reason the op's `annotation_summary` is not copied
            # here -- `redacted: true` beside a populated `comments` map would
            # be a false claim about the artifact.
            decompile, _summary = read_decompile._redact_function_annotations(
                self.ctx, bv, func, comments, decompile
            )
        bundle_warnings = self._render_warnings(decompile)
        stub = self._analysis_stub_warning(func, decompile)
        if stub:
            bundle_warnings.append(stub)
        bundle = {
            "target": self._target_info(selector),
            "function": {
                "name": func.name,
                "address": hex(func.start),
                "raw_name": getattr(func, "raw_name", func.name),
                "type": str(func.type),
            },
            "decompile": decompile,
            "warnings": bundle_warnings,
            "il": {
                "hlil": self._function_text(bv, func, view="hlil"),
                "mlil": self._function_text(bv, func, view="mlil"),
            },
            "disassembly": self._disasm_text(bv, func),
            "locals": self._list_locals(func),
            "comments": dict(sorted(comments.items())),
            "xrefs": self._xrefs_to_address(bv, func.start),
        }
        artifact = _write_json_artifact(out_path, bundle)
        return artifact or bundle

    def _disclose_sample_sections(self, selector: str | None, sample) -> None:
        """Tag an orient strings sample with the sections it was drawn from (#646),
        in the order the sample lists them (preferred tier first, M-12), so a
        useless sample is at least attributable. Names come from the SAME
        section table the ranking used (`read_misc._string_tier_at`), so where
        sections overlap this cannot name one the ranking did not; a row no
        section claims (every row of a raw image) is left unnamed. Best-effort."""
        if not isinstance(sample, dict):
            return
        try:
            bv = self._resolve_view(selector)
            ranges = read_misc._string_section_ranges(bv)
            names: dict[str, None] = {}
            for item in sample.get("items") or []:
                addr = item.get("address")
                if not isinstance(addr, str):
                    continue
                _tier, name = read_misc._string_tier_at(ranges, int(addr, 16))
                if name != read_misc._STRING_NO_SECTION:
                    names.setdefault(name, None)
            sample["sample_sections"] = list(names)
        except Exception:
            return

    def _orient_digest(self, selector: str | None, *, strings_limit: int = 20):
        """One internally-consistent orientation/triage digest (#169 Layer 2):
        target + analysis state, imports summary, a bounded strings sample,
        function count, and sections -- composed under a single read lock so no
        writer interleaves between the sub-reads (the guarantee a shell loop of
        the same commands can't give). Surfaces ``analyzed`` up front and degrades
        the strings sample honestly on a --quick view rather than erroring the
        whole digest."""
        target = self._target_info(selector)
        analyzed = bool(target.get("analyzed", True))
        imports_summary = read_misc._imports(self.ctx, selector, summary=True)
        # Orient samples higher-signal strings (min-length 6) than `bn strings`
        # (BN default ~4), so its `total` is smaller; surfaced as
        # `strings_min_length` so the discrepancy is disclosed, not a mystery (#357).
        strings_min_length = 6
        if analyzed:
            try:
                # #646/M-12: an unfiltered `offset=0, limit=N` over an address-ordered
                # scan is the HEAD of the address space, and on an ELF the lowest
                # string addresses are the ELF header, `.interp` / `.dynsym` /
                # `.dynstr` and then `.text` -- so the digest's highest-signal field
                # deterministically carried the loader path, `__gmon_start__`, and on
                # every AArch64 ELF twenty rows of instruction bytes that decode as
                # printable ASCII. min_length=6 cannot help. Restrict the sample to
                # sections that can hold DOMAIN literals, ranked `.rodata`-like first
                # -- the `bn strings --section .rodata` follow-up every agent paid
                # for by hand.
                strings_sample = read_misc._strings(
                    self.ctx, selector, query=None, offset=0,
                    limit=strings_limit, min_length=strings_min_length,
                    domain_sections_only=True,
                )
                if not (strings_sample.get("items") if isinstance(strings_sample, dict) else None):
                    # Degrade, don't error: a view whose only strings ARE metadata
                    # still gets a sample rather than a misleading empty one -- and
                    # says so, so the reader does not take code bytes for literals.
                    strings_sample = read_misc._strings(
                        self.ctx, selector, query=None, offset=0,
                        limit=strings_limit, min_length=strings_min_length,
                    )
                    if isinstance(strings_sample, dict):
                        strings_sample["sample_fallback"] = (
                            "no strings in data sections; sampled every section")
                self._disclose_sample_sections(selector, strings_sample)
            except RuntimeError as exc:
                strings_sample = {"unavailable": str(exc)}
        else:
            strings_sample = {
                "unavailable": "target loaded with --quick (no analysis); run "
                               "`bn refresh` for strings"
            }
        func_count = read_listing._list_functions(self.ctx, selector, count_only=True)
        sections = read_misc._sections(self.ctx, selector)
        # #561: disclose annotations ALREADY present in the view. On a cached/shared
        # BNDB, inherited comments/names bias analysis and let an agent over-credit
        # itself; surface bounded counts + a provenance hint so the inherited baseline
        # is visible up front instead of requiring a separate `bn comment list` pass.
        # #793: the block is built by `read_listing._existing_annotations` -- the ONE
        # builder, shared with `target info`, which is why the two surfaces can no
        # longer disagree. `_target_info` (called at the top of this digest) has
        # already built it, so reuse that rather than pay the function/symbol
        # walk a second time; the fallback keeps the field a dict for a double that
        # answers `_target_info` without the key.
        #
        # #883 item 2: reuse it by TAKING it, not by leaving a second copy in
        # place. `_target_info` publishes the block at its own top level and the
        # digest republished the byte-identical dict again under `target` --
        # 2629 + 2629 of an 11399-byte payload (46%) on the view this was
        # measured on, and the same shape at 63% on a denser one. Built once
        # (#793) and now emitted once: at the digest's top level, which is where
        # trunk carried it, where `_render_orient_text` reads it, and where the
        # bn-kernel `assert_unannotated` contract looks for it. Nothing reads the
        # nested path; `target info` still publishes it, because there the block
        # is that op's own answer rather than this digest's.
        filename = str(target.get("filename", "") or "")
        existing_annotations = target.pop("existing_annotations", None)
        if not isinstance(existing_annotations, dict):
            # A `_target_info` answered without the block (a double, or a bridge
            # predating #793): build it here through the same builder, resolving
            # the view through this bridge's own shim -- the path the digest has
            # always used, and the one the unit doubles patch -- then degrade to
            # the marker exactly as before if even that fails.
            try:
                bv = self._resolve_view(selector)
                existing_annotations = read_listing._existing_annotations(
                    self.ctx, bv, filename=filename,
                    source_verified=_source_verdict(bv),
                )
            except Exception as exc:
                existing_annotations = read_listing._annotations_unavailable(
                    exc, filename=filename
                )
        digest = {
            "kind": "orient_digest",
            "target": target,
            "analyzed": analyzed,
            "analysis_state": target.get("analysis_state"),
            "imports_summary": imports_summary,
            "strings_sample": strings_sample,
            "strings_min_length": strings_min_length,
            "function_count": func_count.get("total", func_count.get("count")),
            "sections": sections,
            "existing_annotations": existing_annotations,
        }
        # #757: `function_count` above is the LISTING's post-collapse total, so
        # the two keys that explain it have to travel with it. Taking the number
        # and leaving them behind is what made this card show a silently reduced
        # count -- the same JSON-only shape the disclosure exists to remove, on
        # the other command an agent runs on first contact. Copied at the digest's
        # own level (the nested `target` block carries its own pair for the view,
        # which this count is not taken from), and only when published.
        return read_listing._disclose_collapsed_starts(
            digest,
            func_count.get("duplicate_starts_collapsed", 0),
            func_count.get("duplicate_starts_unresolved", 0),
        )

    def _normalize_py_result(self, *a, **k):
        return create_comments._normalize_py_result(self.ctx, *a, **k)

    def _py_exec(self, *a, **k):
        return create_comments._py_exec(self.ctx, *a, **k)

    def _render_warnings(self, *a, **k):
        return il_format._render_warnings(*a, **k)

    def _render_type_layout(self, *a, **k) -> str:
        # Relocated to the BridgeContext seam to break the import cycle.
        return self.ctx._render_type_layout(*a, **k)

    # ---- mutation engine: delegating shims ----
    # Every method body moved to mutation_engine.py as a free function taking
    # the BridgeContext (self.ctx). These thin shims keep the bridge method
    # names alive so the op binders and the test suite (which call many of
    # these directly) keep working -- the existing _taint -> taint_engine
    # pattern.
    def _guess_type_affected_functions(self, *a, **k):
        return mutation_engine._guess_type_affected_functions(self.ctx, *a, **k)

    def _parse_declaration_source(self, *a, **k):
        return mutation_engine._parse_declaration_source(self.ctx, *a, **k)

    def _operation_type_names(self, *a, **k):
        return mutation_engine._operation_type_names(self.ctx, *a, **k)

    def _guess_affected_functions(self, *a, **k):
        return mutation_engine._guess_affected_functions(self.ctx, *a, **k)

    def _affected_type_names(self, *a, **k):
        return mutation_engine._affected_type_names(self.ctx, *a, **k)

    def _capture_type_snapshots(self, *a, **k):
        return mutation_engine._capture_type_snapshots(self.ctx, *a, **k)

    def _diff_type_snapshots(self, *a, **k):
        return mutation_engine._diff_type_snapshots(self.ctx, *a, **k)

    def _annotate_operation_results(self, *a, **k):
        return mutation_engine._annotate_operation_results(self.ctx, *a, **k)

    def _capture_function_snapshots(self, *a, **k):
        return mutation_engine._capture_function_snapshots(self.ctx, *a, **k)

    def _snippet_for_change(self, *a, **k):
        return mutation_engine._snippet_for_change(self.ctx, *a, **k)

    def _diff_snapshots(self, *a, **k):
        return mutation_engine._diff_snapshots(self.ctx, *a, **k)

    def _operation_requested(self, *a, **k):
        return mutation_engine._operation_requested(self.ctx, *a, **k)

    def _operation_failure_result(self, *a, **k):
        return mutation_engine._operation_failure_result(self.ctx, *a, **k)

    def _mark_unverified_results(self, *a, **k):
        return mutation_engine._mark_unverified_results(self.ctx, *a, **k)

    def _has_failed_results(self, *a, **k):
        return mutation_engine._has_failed_results(self.ctx, *a, **k)

    def _first_overlapping_member(self, *a, **k):
        return mutation_engine._first_overlapping_member(self.ctx, *a, **k)

    def _find_member(self, *a, **k):
        return mutation_engine._find_member(self.ctx, *a, **k)

    def _verify_operation(self, *a, **k):
        return mutation_engine._verify_operation(self.ctx, *a, **k)

    def _verify_rename_symbol(self, *a, **k):
        return mutation_engine._verify_rename_symbol(self.ctx, *a, **k)

    def _verify_set_comment(self, *a, **k):
        return mutation_engine._verify_set_comment(self.ctx, *a, **k)

    def _verify_delete_comment(self, *a, **k):
        return mutation_engine._verify_delete_comment(self.ctx, *a, **k)

    def _verify_set_prototype(self, *a, **k):
        return mutation_engine._verify_set_prototype(self.ctx, *a, **k)

    def _verify_local_rename(self, *a, **k):
        return mutation_engine._verify_local_rename(self.ctx, *a, **k)

    def _verify_local_retype(self, *a, **k):
        return mutation_engine._verify_local_retype(self.ctx, *a, **k)

    def _verify_struct_field_set(self, *a, **k):
        return mutation_engine._verify_struct_field_set(self.ctx, *a, **k)

    def _verify_struct_field_rename(self, *a, **k):
        return mutation_engine._verify_struct_field_rename(self.ctx, *a, **k)

    def _verify_struct_field_delete(self, *a, **k):
        return mutation_engine._verify_struct_field_delete(self.ctx, *a, **k)

    def _verify_declared_types(self, *a, **k):
        return mutation_engine._verify_declared_types(self.ctx, *a, **k)

    def _verify_tag_add(self, *a, **k):
        return mutation_engine._verify_tag_add(self.ctx, *a, **k)

    def _verify_tag_remove(self, *a, **k):
        return mutation_engine._verify_tag_remove(self.ctx, *a, **k)

    def _verify_tag_type_create(self, *a, **k):
        return mutation_engine._verify_tag_type_create(self.ctx, *a, **k)

    def _verify_tag_type_remove(self, *a, **k):
        return mutation_engine._verify_tag_type_remove(self.ctx, *a, **k)

    def _apply_operation(self, *a, **k):
        return mutation_engine._apply_operation(self.ctx, *a, **k)

    def _revert_undo_safely(self, *a, **k):
        return mutation_engine._revert_undo_safely(self.ctx, *a, **k)

    def _find_var_for_restore(self, *a, **k):
        return mutation_engine._find_var_for_restore(self.ctx, *a, **k)

    def _capture_local_var_snapshots(self, *a, **k):
        return mutation_engine._capture_local_var_snapshots(self.ctx, *a, **k)

    def _restore_local_var_drift(self, *a, **k):
        return mutation_engine._restore_local_var_drift(self.ctx, *a, **k)

    def _run_local_restores(self, *a, **k):
        return mutation_engine._run_local_restores(self.ctx, *a, **k)

    def _mutation(self, *a, gate_held: bool = False, **k):
        # #628: mutation ops are @op lock="none" -- they reanalyze inside their
        # own body, so holding the exclusive target lock for the whole op starved
        # every concurrent read for the length of update_analysis_and_wait(). Lock
        # split instead (mirroring load_binary #99 / refresh #321 / go_rename
        # #365):
        #   * this write GATE serializes writers for the WHOLE call, so no second
        #     writer (mutation, py_exec, close, save, refresh, go_rename) can
        #     interleave with this one;
        #   * the exclusive TARGET lock is threaded into the engine, which holds it
        #     only around the phases that mutate or snapshot BN state (resolve,
        #     gates, snapshots, apply, and the post-analysis verify/commit) and
        #     NOT around the post-apply reanalysis, which runs under the gate
        #     alone so concurrent reads stay live.
        # Revert/settle stays exclusive on purpose: a reader must never observe a
        # half-reverted view. The #479 quick-load refusal is unchanged.
        # `gate_held`: the caller already holds the write gate (which is not
        # reentrant) because it planned the batch under it -- `class apply-types`
        # reads the class card and applies the ops it built as one writer.
        with contextlib.nullcontext() if gate_held else self._write_gate:
            try:
                result = mutation_engine._mutation(
                    self.ctx, *a, exclusive=self._target_lock.write, **k
                )
            except Exception as exc:
                # #630 round 2: a post-apply exception path restores the prototype
                # VALUE but cannot clear the has_user_type override an applied
                # set_prototype pinned. That residue leaves the view modified even
                # though _mutation raised (returns no result), so mark the view dirty
                # here -- otherwise `close` reads bv.file.modified == false and reports
                # no unsaved state. The original exception still propagates intact.
                # #927 round 4: the same path raises a structured `rollback_failed`
                # when its revert left the view off its baseline (a split host still
                # renamed); that view is modified too, and the residue attribute
                # alone missed it.
                rollback_failed = (
                    isinstance(exc, OperationFailure) and exc.status == "rollback_failed"
                )
                if rollback_failed or getattr(exc, "prototype_user_type_residue", False):
                    try:
                        selector = a[0] if a else k.get("selector")
                        self.targets.mark_dirty(self.targets.resolve(selector))
                    except Exception:
                        pass
                raise
            # A committed (non-preview) write that actually changed state leaves the
            # view dirty until saved -- mark it so `close` can warn. A pure no-op
            # (every op already in the requested state) changes nothing, so it does
            # not dirty the view. (L15)
            committed_change = (
                isinstance(result, dict)
                and result.get("committed")
                and not result.get("preview")
                and any(
                    isinstance(r, dict) and r.get("status") == "verified"
                    for r in (result.get("results") or [])
                )
            )
            # A FAILED rollback (preview or live) can leave partial state live in the
            # view while committed is False, so the committed check above never fires.
            # bv.file.modified does not flip for these writes, so mark dirty here or
            # `bn close` computes unsaved=false and silently discards the leftover
            # renames/types/locals (#606). Identity check, not falsy: a clean result
            # with no rolled_back key (rolled_back is None) must be unchanged, and a
            # clean rollback (rolled_back True) leaves the view as before.
            #
            # #772: scoped to the NOT-committed case this was written for. A
            # COMMITTED batch also reports `rolled_back: False` -- correctly, since
            # nothing was rolled back -- so an all-noop commit tripped this clause
            # and dirtied a view where every op was already in the requested state,
            # making `bn close` warn about unsaved changes that do not exist. A
            # committed batch's real changes are already covered by
            # `committed_change` above, so nothing is lost by excluding it here.
            # Deliberately NOT narrowed by "some op is verified": the ops a failed
            # rollback leaves live are stamped `rollback_failed`/`reverted`, never
            # `verified`, so keying on that would silently reopen #606.
            rollback_left_state = (
                isinstance(result, dict)
                and not result.get("committed")
                and result.get("rolled_back") is False
            )
            # An unclearable has_user_type override (a proto set on an AUTO function
            # that had to be reverted) leaves the view modified even though the
            # prototype value round-tripped. It now also flips rolled_back to False,
            # but key on the residue field explicitly too so `bn close` never silently
            # discards it (#630).
            residue_left_state = isinstance(result, dict) and bool(
                result.get("prototype_user_type_residue")
            )
            if committed_change or rollback_left_state or residue_left_state:
                try:
                    selector = a[0] if a else k.get("selector")
                    view = self.targets.resolve(selector)
                    self.targets.mark_dirty(view)
                    # #977: only a COMMITTED write is the analyst's annotation; a
                    # failed rollback's leftovers are stamped `rollback_failed`,
                    # never `verified`, so they cannot enter the ledger here.
                    if committed_change:
                        self.targets.note_session_annotations(view, result.get("results"))
                except Exception:
                    pass
            return result

    def _class_apply_types(self, selector, name: str, *, preview: bool = False):
        """#993 item 3: plan the class's typing ops (read_class's card, under the
        read lock) and apply them as ONE mutation, holding the write gate across
        both so no other writer can change the class between plan and apply."""
        with self._write_gate, mutation_engine._import_outcome(
            self.ctx, selector, preview, exclusive=self._target_lock.write, direct=True
        ) as finish:
            with self._target_lock.read():
                operations, plan = mutation_engine._class_apply_types_plan(self.ctx, selector, name)
            if not operations:
                return finish(mutation_engine._class_apply_types_noop(plan, preview=preview))
            result = self._mutation(selector, preview, operations, gate_held=True)
            return mutation_engine._with_class_apply_types_plan(finish(result), plan)

    def _op_rename_symbol(self, *a, **k):
        return mutation_engine._op_rename_symbol(self.ctx, *a, **k)

    def _op_set_comment(self, *a, **k):
        return mutation_engine._op_set_comment(self.ctx, *a, **k)

    def _op_delete_comment(self, *a, **k):
        return mutation_engine._op_delete_comment(self.ctx, *a, **k)

    def _op_set_prototype(self, *a, **k):
        return mutation_engine._op_set_prototype(self.ctx, *a, **k)

    def _register_prototype_restore(self, *a, **k):
        return mutation_engine._register_prototype_restore(self.ctx, *a, **k)

    def _register_local_restore(self, *a, **k):
        return mutation_engine._register_local_restore(self.ctx, *a, **k)

    def _op_local_rename(self, *a, **k):
        return mutation_engine._op_local_rename(self.ctx, *a, **k)

    def _op_local_retype(self, *a, **k):
        return mutation_engine._op_local_retype(self.ctx, *a, **k)

    def _struct_builder(self, *a, **k):
        return mutation_engine._struct_builder(self.ctx, *a, **k)

    def _commit_struct_builder(self, *a, **k):
        return mutation_engine._commit_struct_builder(self.ctx, *a, **k)

    def _op_struct_field_set(self, *a, **k):
        return mutation_engine._op_struct_field_set(self.ctx, *a, **k)

    def _resolve_struct_field(self, *a, **k):
        return mutation_engine._resolve_struct_field(self.ctx, *a, **k)

    def _op_struct_field_rename(self, *a, **k):
        return mutation_engine._op_struct_field_rename(self.ctx, *a, **k)

    def _op_struct_field_delete(self, *a, **k):
        return mutation_engine._op_struct_field_delete(self.ctx, *a, **k)

    def _op_types_declare(self, *a, **k):
        return mutation_engine._op_types_declare(self.ctx, *a, **k)

    def _op_tag_add(self, *a, **k):
        return mutation_engine._op_tag_add(self.ctx, *a, **k)

    def _op_tag_remove(self, *a, **k):
        return mutation_engine._op_tag_remove(self.ctx, *a, **k)

    def _op_tag_type_create(self, *a, **k):
        return mutation_engine._op_tag_type_create(self.ctx, *a, **k)

    def _op_tag_type_remove(self, *a, **k):
        return mutation_engine._op_tag_type_remove(self.ctx, *a, **k)

_bridge: BinaryNinjaBridge | None = None
# Mutable view-tracking globals now live in bridge_state.py so read-op modules
# can read them without importing bridge. Re-imported here as the SAME objects
# (tests and handlers mutate bridge._headless_views / _quick_loaded_views in
# place, so every importer must share one object).
from .bridge_state import (  # noqa: E402
    _headless_views,
    _headless_views_lock,
    _quick_loaded_views,
    _opened_annotations,
    _progress_fragment,
    _refreshing_views,
    _source_verified,
    _unanalyzed_views,
    view_session_key,
)


# ---- op binders: each reproduces one former _dispatch_on_main if-arm verbatim
# (self -> bridge). dispatch() and _dispatch_on_main route through this registry
# (REGISTRY.spec(op)); READ_LOCKED_OPS/WRITE_LOCKED_OPS are derived from it. ----
# Clear first so re-executing this module (the test harness's _load_bridge re-runs
# the whole file via exec_module against this same global registry) re-registers
# the identical op set instead of tripping the duplicate-registration guard.
REGISTRY.clear()


@op("doctor", lock="read")
def _bind_doctor(bridge, params, target):
    return bridge._doctor()


@op("list_targets", lock="read")
def _bind_list_targets(bridge, params, target):
    # `strict` is opt-in. `target list` wants whatever the UI can still report
    # -- a listing has no business failing because one UI query hiccuped -- but
    # a SAFETY count read off that listing must refuse a lossy snapshot instead
    # of answering a definitive zero from it, which is what `session list`'s
    # unsaved probe asks for (#733 review).
    return bridge.targets.refresh(strict=bool(params.get("strict", False)))


@op("target_info", lock="read")
def _bind_target_info(bridge, params, target):
    return bridge._target_info(params.get("selector") or target, verbose=_validate_bool(params.get("verbose"), label="verbose", default=False))


@op("refresh", lock="none")  # #321: self-manages locking -- analysis runs holding
def _bind_refresh(bridge, params, target):  # only the write gate so reads stay live
    return bridge._refresh(target)


@op("shutdown", lock="none")
def _bind_shutdown(bridge, params, target):
    if ui is not None:
        raise RuntimeError(
            "GUI bridges cannot shut down the Binary Ninja process via RPC; "
            "use the GUI Restart Bridge command or close Binary Ninja"
        )
    with bridge._request_state_lock:
        bridge._shutting_down = True
    bridge._shutdown_event.set()
    return {"shutting_down": True}


# lock="read": project association updates only the private registry payload,
# which enumerates open targets -- a read of BN state, never a mutation of it.
@op("associate_project_roots", lock="read")
def _bind_associate_project_roots(bridge, params, target):
    return bridge._associate_project_roots(params.get("roots"))


@op("cancel_request", lock="none")
def _bind_cancel_request(bridge, params, target):
    return bridge._cancel_request(params.get("request_id"))


@op("write_gate_status", lock="none")
def _bind_write_gate_status(bridge, params, target):
    # lock="none": it must answer while the gate it describes is held (#976).
    request_id = params.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("write_gate_status requires params.request_id")
    status = bridge._write_gate.status(request_id)
    if not status["waiting"]:
        # A read queues on the target lock, not the gate; the same question has
        # the same answer for it, naming the exclusive holder (#992).
        read = bridge._target_lock.read_status(request_id)
        if read["waiting"]:
            status = {**status, "waiting": True, "holder": read["holder"]}
    return status


@op("load_binary", lock="none")
def _bind_load_binary(bridge, params, target):
    return bridge._load_binary(
        str(params["path"]),
        prefer_bndb=_validate_bool(params.get("prefer_bndb"), label="prefer_bndb", default=True),
        quick=_validate_bool(params.get("quick"), label="quick", default=False),
        workdir=params.get("workdir"),
    )


@op("load_binary_async", lock="none")
def _bind_load_binary_async(bridge, params, target):
    return bridge._load_binary_async(
        str(params["path"]),
        prefer_bndb=_validate_bool(
            params.get("prefer_bndb"),
            label="prefer_bndb",
            default=True,
        ),
        quick=_validate_bool(params.get("quick"), label="quick", default=False),
        workdir=params.get("workdir"),
    )


@op("load_status", lock="none")
def _bind_load_status(bridge, params, target):
    return bridge._load_status(params.get("job_id"))


# `close_binary` is deliberately not `destructive=True`: it guards locally in
# `_resolve_sole_target_for_close`, which refuses the ambiguous case with a
# message naming its own escape hatch (`all=true`) and resolves the sole
# target from the same snapshot it counted. The registry gate would answer
# first and less usefully.
@op("close_binary", lock="write")
def _bind_close_binary(bridge, params, target):
    # The selector rides the TOP-LEVEL request key. path/all DO live in
    # params, so a params-nested "target" is a plausible client mistake --
    # silently dropping it would execute a BARE close (#690 r4).
    if "target" in params:
        raise ValueError(
            "close_binary: pass \"target\" at the top level of the request, "
            "not inside params"
        )
    # #996 review: `pinned_target` makes the selector an identity -- resolved
    # by exact target_id and nothing else (`PinnedTarget`) -- for a CLI that
    # read the id from a listing. Without it a target closed in between could
    # hand the close to a file NAMED like that id. A flag, not a selector
    # spelling, so no filename can ever carry pin semantics.
    pinned = _validate_bool(params.get("pinned_target"), label="pinned_target",
                            default=False)
    if pinned and not (
        isinstance(target, str) and target.strip()
        and target.strip() != "active"
    ):
        raise ValueError("close_binary: pinned_target needs a target_id selector")
    return bridge._close_binary(
        params.get("path"),
        PinnedTarget(target) if pinned else target,
        _validate_bool(params.get("all"), label="all", default=False),
    )


@op("save_database", lock="write", destructive=True)
def _bind_save_database(bridge, params, target):
    return bridge._save_database(target, params.get("path"))


# -- Binary Ninja projects. Lock classes are part of the
# contract: metadata mutations and open/close are exclusive; listings are
# reads; `project_load` self-manages like `load_binary` so a multi-minute
# analysis never holds the dispatcher lock.

@op("project_open", lock="write")
def _bind_project_open(bridge, params, target):
    return project_ops.project_open(bridge, params.get("path"))


@op("project_close", lock="write")
def _bind_project_close(bridge, params, target):
    return bridge._project_close(
        force=_validate_bool(params.get("force"), label="force", default=False))


@op("project_info", lock="read")
def _bind_project_info(bridge, params, target):
    return project_ops.project_info(bridge)


@op("project_files", lock="read")
def _bind_project_files(bridge, params, target):
    return project_ops.project_files(
        bridge, params.get("folder"),
        recursive=_validate_bool(params.get("recursive"), label="recursive", default=True),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None)


@op("project_load", lock="none")
def _bind_project_load(bridge, params, target):
    return bridge._project_load(
        params.get("selector"),
        prefer_bndb=_validate_bool(params.get("prefer_bndb"), label="prefer_bndb", default=True),
        quick=_validate_bool(params.get("quick"), label="quick", default=False),
        workdir=params.get("workdir"),
        link=_validate_bool(params.get("link"), label="link", default=True),
    )


@op("project_import", lock="write")
def _bind_project_import(bridge, params, target):
    return project_ops.project_import(
        bridge, params.get("path"), folder=params.get("folder"),
        name=params.get("name"), description=params.get("description"))


@op("project_export", lock="write")
def _bind_project_export(bridge, params, target):
    return project_ops.project_export(bridge, params.get("selector"), params.get("dest"))


@op("project_delete", lock="write")
def _bind_project_delete(bridge, params, target):
    return project_ops.project_delete(
        bridge, params.get("selector"),
        _validate_bool(params.get("force"), label="force", default=False))


# Findings live in the project, not a selected BinaryView. The write gate is
# also their optimistic-revision compare-and-append serialization boundary.
@op("project_finding_add", lock="write")
def _bind_project_finding_add(bridge, params, target):
    return project_findings.project_finding_add(
        bridge, document=params.get("document"), author=params.get("author"))


@op("project_finding_update", lock="write")
def _bind_project_finding_update(bridge, params, target):
    return project_findings.project_finding_update(
        bridge, id=params.get("id"), document=params.get("document"),
        expected_revision=params.get("expected_revision"), author=params.get("author"))


@op("project_finding_review", lock="write")
def _bind_project_finding_review(bridge, params, target):
    return project_findings.project_finding_review(
        bridge, id=params.get("id"), document=params.get("document"),
        expected_revision=params.get("expected_revision"), reviewer=params.get("reviewer"))


@op("project_finding_show", lock="read")
def _bind_project_finding_show(bridge, params, target):
    return project_findings.project_finding_show(
        bridge, id=params.get("id"), revision=params.get("revision"))


@op("project_finding_check", lock="read")
def _bind_project_finding_check(bridge, params, target):
    return project_findings.project_finding_check(
        bridge, id=params.get("id"), revision=params.get("revision"))


@op("project_finding_history", lock="read")
def _bind_project_finding_history(bridge, params, target):
    return project_findings.project_finding_history(
        bridge, id=params.get("id"), offset=params.get("offset", 0),
        limit=params.get("limit", 50))


@op("project_finding_list", lock="read")
def _bind_project_finding_list(bridge, params, target):
    return project_findings.project_finding_list(
        bridge, file=params.get("file"), function=params.get("function"),
        query=params.get("query"), type=params.get("type"), status=params.get("status"),
        freshness=params.get("freshness"), offset=params.get("offset", 0),
        limit=params.get("limit", 50))


@op("project_finding_context", lock="read")
def _bind_project_finding_context(bridge, params, target):
    return project_findings.project_finding_context(
        bridge, file=params.get("file"), function=params.get("function"),
        query=params.get("query"), type=params.get("type"), status=params.get("status"),
        freshness=params.get("freshness"), offset=params.get("offset", 0),
        limit=params.get("limit", 50))


@op("project_finding_types", lock="read")
def _bind_project_finding_types(bridge, params, target):
    return project_findings.project_finding_types(bridge)


# Firmware rootfs projects: creation and library import mutate the project
# like `project_import`; `project_link` writes external library/location
# bindings on a view (short writes, verified by readback); the inventory
# listing is a read of project metadata.

@op("project_create", lock="write")
def _bind_project_create(bridge, params, target):
    return project_rootfs.project_create(
        bridge, params.get("path"), name=params.get("name"), rootfs=params.get("rootfs"))


@op("project_sync_libs", lock="none")
def _bind_project_sync_libs(bridge, params, target):
    return project_rootfs.project_sync_libs(
        bridge, root=params.get("root"), platform=params.get("platform"),
        dry_run=_validate_bool(params.get("dry_run"), label="dry_run", default=False),
        cancelled=_request_cancelled)


@op("project_libs", lock="read")
def _bind_project_libs(bridge, params, target):
    return project_rootfs.project_libs(bridge)


@op("project_link", lock="write", destructive=True)
def _bind_project_link(bridge, params, target):
    return project_rootfs.project_link(
        bridge, target,
        dry_run=_validate_bool(params.get("dry_run"), label="dry_run", default=False),
        relink=_validate_bool(params.get("relink"), label="relink", default=False))


@op("list_functions", lock="read")
def _bind_list_functions(bridge, params, target):
    return bridge._list_functions(
        target,
        min_address=params.get("min_address"),
        max_address=params.get("max_address"),
        min_size=params.get("min_size"),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
        sort=str(params.get("sort", "address")),
        reverse=_validate_bool(params.get("reverse"), label="reverse", default=False),
        # #653.4: None = both partitions (the default); True/False = named/auto-named
        # only, matching `target info`'s buckets.
        named=(_validate_bool(params.get("named"), label="named", default=False)
               if params.get("named") is not None else None),
        # #978: `--sort name` orders by the raw name instead of the display name.
        mangled=_validate_bool(params.get("mangled"), label="mangled", default=False),
    )


@op("search_functions", lock="read")
def _bind_search_functions(bridge, params, target):
    return bridge._search_functions(
        target,
        str(params.get("query", "")),
        regex=_validate_bool(params.get("regex"), label="regex", default=False),
        exact=_validate_bool(params.get("exact"), label="exact", default=False),
        word=_validate_bool(params.get("word"), label="word", default=False),
        min_address=params.get("min_address"),
        max_address=params.get("max_address"),
        min_size=params.get("min_size"),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
        # None = the caller asked for no order: exact matches first (#1037.9).
        sort=None if params.get("sort") is None else str(params["sort"]),
        reverse=_validate_bool(params.get("reverse"), label="reverse", default=False),
        # #978: match raw (mangled) spellings instead of the demangled display name.
        mangled=_validate_bool(params.get("mangled"), label="mangled", default=False),
    )


@op("callsites", lock="read")
def _bind_callsites(bridge, params, target):
    return bridge._callsites(
        target,
        str(params["callee"]),
        within_identifiers=list(params.get("within_identifiers") or []),
        context=int(params.get("context", 3)),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
    )


@op("function_info", lock="read")
def _bind_function_info(bridge, params, target):
    return bridge._function_info(
        target, params["identifier"],
        blocks=_validate_bool(params.get("blocks"), label="blocks", default=False),
    )


@op("function_info_batch", lock="read")
def _bind_function_info_batch(bridge, params, target):
    identifiers = params.get("identifiers")
    if not isinstance(identifiers, list) or not identifiers:
        raise OperationFailure("invalid_request",
                               "function_info_batch requires a non-empty `identifiers` list")
    return bridge._function_info_batch(
        target, identifiers,
        blocks=_validate_bool(params.get("blocks"), label="blocks", default=False),
    )


@op("get_prototype", lock="read")
def _bind_get_prototype(bridge, params, target):
    return bridge._get_prototype(target, params["identifier"])


@op("list_locals", lock="read")
def _bind_list_locals(bridge, params, target):
    return bridge._list_locals_for_function(target, params["identifier"])


@op("list_frame", lock="read")
def _bind_list_frame(bridge, params, target):
    return bridge._list_frame_for_function(target, params["identifier"])


@op("decompile", lock="read",
    escalation=lambda p: _validate_bool(p.get("force_analysis"), label="force_analysis", default=False))
def _bind_decompile(bridge, params, target):
    return bridge._decompile(
        target,
        params["identifier"],
        addresses=_validate_bool(params.get("addresses"), label="addresses", default=False),
        force_analysis=_validate_bool(params.get("force_analysis"), label="force_analysis", default=False),
        include_annotations=_validate_bool(
            params.get("include_annotations"),
            label="include_annotations",
            default=False,
        ),
    )


@op("decompile_batch", lock="read",
    escalation=lambda p: _validate_bool(p.get("force_analysis"), label="force_analysis", default=False))
def _bind_decompile_batch(bridge, params, target):
    identifiers = params.get("identifiers")
    if not isinstance(identifiers, list) or not identifiers:
        raise OperationFailure("invalid_request",
                               "decompile_batch requires a non-empty `identifiers` list")
    return bridge._decompile_batch(
        target,
        identifiers,
        addresses=_validate_bool(params.get("addresses"), label="addresses", default=False),
        force_analysis=_validate_bool(params.get("force_analysis"), label="force_analysis", default=False),
        include_annotations=_validate_bool(
            params.get("include_annotations"),
            label="include_annotations",
            default=False,
        ),
    )


@op("il", lock="read")
def _bind_il(bridge, params, target):
    return bridge._il(target, params["identifier"], str(params.get("view", "hlil")), _validate_bool(params.get("ssa"), label="ssa", default=False))


@op("structured_il", lock="read")
def _bind_structured_il(bridge, params, target):
    return bridge._structured_il(
        target,
        params["identifier"],
        view=str(params.get("view", "mlil")),
        ssa=_validate_bool(params.get("ssa"), label="ssa", default=True),
    )


@op("class_list", lock="read")
def _bind_class_list(bridge, params, target):
    prefixes = params.get("vendor_prefixes") or []
    if not isinstance(prefixes, list) or not all(isinstance(p, str) for p in prefixes):
        raise ValueError("class_list: vendor_prefixes must be a list of namespace names")
    budget = params.get("vtable_budget")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float))):
        raise ValueError("class_list: vtable_budget must be a number of seconds")
    return bridge._class_list(
        target,
        query=params.get("query"),
        include_all=_validate_bool(params.get("include_all"), label="include_all", default=False),
        no_stl=_validate_bool(params.get("no_stl"), label="no_stl", default=False),
        no_vendor=_validate_bool(params.get("no_vendor"), label="no_vendor", default=False),
        vendor_prefixes=prefixes,
        local_only=_validate_bool(params.get("local_only"), label="local_only", default=False),
        vtable_budget=budget,
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
    )


@op("class_show", lock="read")
def _bind_class_show(bridge, params, target):
    return bridge._class_show(target, str(params["name"]))


# lock="none": it takes the write gate itself and the read lock only while it
# plans, then applies through the ordinary mutation engine (#993 item 3).
@op("class_apply_types", lock="none")
def _bind_class_apply_types(bridge, params, target):
    return bridge._class_apply_types(
        target, str(params["name"]),
        preview=_validate_bool(params.get("preview"), label="preview", default=False),
    )


@op("defuse", lock="read")
def _bind_defuse(bridge, params, target):
    return bridge._defuse(target, params["identifier"], str(params["var"]))


@op("resolved_calls", lock="read")
def _bind_resolved_calls(bridge, params, target):
    return bridge._resolved_calls(
        target,
        params["identifier"],
        direction=str(params.get("direction", "both")),
        resolve_indirect=_validate_bool(params.get("resolve_indirect"), label="resolve_indirect", default=True),
    )


@op("possible_values", lock="read")
def _bind_possible_values(bridge, params, target):
    return bridge._possible_values(target, params["identifier"], params["at"])


@op("taint", lock="read")
def _bind_taint(bridge, params, target):
    return bridge._taint(target, params)


@op("taint_models", lock="read")
def _bind_taint_models(bridge, params, target):
    return bridge._taint_models(target, params)


@op("cfg", lock="read")
def _bind_cfg(bridge, params, target):
    return bridge._cfg(target, params["identifier"], view=str(params.get("view", "asm")))


@op("data_vars", lock="read")
def _bind_data_vars(bridge, params, target):
    return bridge._data_vars(
        target,
        start=params.get("start"),
        end=params.get("end"),
        at=params.get("at"),
        limit=params.get("limit"),
    )


@op("data_symbols", lock="read")
def _bind_data_symbols(bridge, params, target):
    return bridge._data_symbols(
        target,
        offset=int(params.get("offset") or 0),
        limit=params.get("limit"),
        query=params.get("query"),
    )


@op("disasm", lock="read")
def _bind_disasm(bridge, params, target):
    return bridge._disasm(
        target,
        params["identifier"],
        linear=params.get("linear"),
        mode=params.get("mode"),
        snap_to_instruction=params.get("snap_to_instruction", False),
        line_start=params.get("line_start"),
        line_end=params.get("line_end"),
        strict_range=params.get("strict_range", False),
    )


@op("function_evidence", lock="read")
def _bind_function_evidence(bridge, params, target):
    aw = params.get("address_window")
    window = None
    if aw is not None:
        # "A:B" -> (int, int); accept hex or decimal, half-open [A, B).
        parts = str(aw).split(":", 1)
        if len(parts) != 2:
            raise OperationFailure("invalid_request",
                                   f"--address-window must be A:B, got {aw!r}")
        window = (_parse_address(parts[0]), _parse_address(parts[1]))
        if window[1] <= window[0]:
            raise OperationFailure("invalid_request",
                                   f"--address-window end must exceed start: {aw!r}")
    callees = _validate_callee_selectors(params.get("callee"), label="callee")
    exclude_callees = _validate_callee_selectors(params.get("exclude_callee"),
                                                 label="exclude_callee")
    return bridge._function_evidence(
        target,
        params["identifier"],
        context=int(params.get("context", 2)),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        address_window=window,
        callees=callees,
        exclude_callees=exclude_callees,
    )


def _validate_callee_selectors(value, *, label: str) -> list[str] | None:
    """#1037: `evidence function --callee/--exclude-callee`: absent or null means
    no filter; otherwise a list of non-empty selector strings."""
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise OperationFailure(
            "invalid_request",
            f"{label} must be a list of non-empty function names or addresses, got {value!r}",
        )
    return list(value)


@op("xrefs", lock="read")
def _bind_xrefs(bridge, params, target):
    return bridge._xrefs(
        target,
        params["identifier"],
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        fn_pointer_scan=_validate_bool(
            params.get("fn_pointer_scan"), label="fn_pointer_scan", default=False
        ),
    )


@op("xrefs_any", lock="read")
def _bind_xrefs_any(bridge, params, target):
    return bridge._xrefs_any(target, list(params.get("symbols") or []))


@op("field_xrefs", lock="read")
def _bind_field_xrefs(bridge, params, target):
    return bridge._field_xrefs(
        target,
        str(params["field"]),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
    )


@op("pointer_table", lock="read")
def _bind_pointer_table(bridge, params, target):
    return bridge._pointer_table(
        target,
        params["address"],
        entries=int(params.get("entries", 16)),
        stride=params.get("stride"),
        width=params.get("width"),
        decode=params.get("decode", "absolute"),
        base=params.get("base"),
        record_size=params.get("record_size"),
        ptr_fields=params.get("ptr_fields"),
        fields=params.get("fields"),
    )


@op("call_descriptors", lock="read")
def _bind_call_descriptors(bridge, params, target):
    return bridge._call_descriptor_evidence(
        target,
        params["identifier"],
        arg_index=int(params.get("arg_index", 0)),
        field_specs=params.get("fields"),
    )


@op("resolve_virtual_call", lock="read")
def _bind_resolve_virtual_call(bridge, params, target):
    return bridge._resolve_virtual_call(
        target,
        params["at"],
        providers=params.get("providers"),
    )


@op("hidden_surface", lock="read")
def _bind_hidden_surface(bridge, params, target):
    return bridge._hidden_surface(
        target,
        table_min_run=int(params.get("table_min_run", 3)),
        max_tables=int(params.get("max_tables", 64)),
        max_candidates=int(params.get("max_candidates", 128)),
        max_scan_bytes=int(params.get("max_scan_bytes", 16_000_000)),
        hide_vtables=_validate_bool(params.get("hide_vtables"), label="hide_vtables",
                                    default=False),
    )


@op("message_lens", lock="read")
def _bind_message_lens(bridge, params, target):
    return bridge._message_lens(
        target,
        str(params["query"]),
        limit=int(params.get("limit", 20)),
        table_entries=int(params.get("table_entries", 6)),
    )


@op("init_arrays", lock="read")
def _bind_init_arrays(bridge, params, target):
    return bridge._init_arrays(
        target,
        limit=int(params.get("limit", 64)),
    )


@op("backward_slice", lock="read")
def _bind_backward_slice(bridge, params, target):
    return bridge._backward_slice(
        target,
        str(params["identifier"]),
        str(params["address"]),
        arg_index=int(params.get("arg_index", 0)),
        view=str(params.get("view", "mlil")),
        max_depth=int(params.get("max_depth", 50)),
        interprocedural=_validate_bool(params.get("interprocedural"), label="interprocedural", default=False),
        ip_depth=int(params.get("ip_depth", 2)),
        mangled=_validate_bool(params.get("mangled"), label="mangled", default=False),
    )


@op("types", lock="read")
def _bind_types(bridge, params, target):
    return bridge._types(
        target,
        query=params.get("query"),
        offset=int(params.get("offset", 0)),
        # limit absent -> None ("no limit"), matching strings/imports/sections so
        # `types --out` exports the full body instead of capping at 100 (#165).
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
    )


@op("type_info", lock="read")
def _bind_type_info(bridge, params, target):
    return bridge._type_info(
        target,
        str(params["type_name"]),
        require_struct=_validate_bool(params.get("require_struct"), label="require_struct", default=False),
    )


@op("strings", lock="read")
def _bind_strings(bridge, params, target):
    return bridge._strings(
        target,
        query=params.get("query"),
        offset=int(params.get("offset", 0)),
        # limit=None means "no limit" -- match the imports/sections binders so a
        # raw-socket / py exec caller that omits limit gets every string (#122).
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        min_length=int(params["min_length"]) if params.get("min_length") is not None else None,
        max_length=int(params["max_length"]) if params.get("max_length") is not None else None,
        section=params.get("section"),
        no_crt=_validate_bool(params.get("no_crt"), label="no_crt", default=False),
        regex=_validate_bool(params.get("regex"), label="regex", default=False),
        probable_format_strings=_validate_bool(
            params.get("probable_format_strings"), label="probable_format_strings", default=False
        ),
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
        with_xrefs=_validate_bool(params.get("with_xrefs"), label="with_xrefs", default=False),
        include_noise=_validate_bool(params.get("include_noise"), label="include_noise",
                                     default=False),
    )


@op("imports", lock="read")
def _bind_imports(bridge, params, target):
    return bridge._imports(
        target,
        summary=_validate_bool(params.get("summary"), label="summary", default=False),
        query=params.get("query"),
        regex=_validate_bool(params.get("regex"), label="regex", default=False),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
        include_got=_validate_bool(params.get("include_got"), label="include_got", default=False),
        with_callers=_validate_bool(params.get("with_callers"), label="with_callers", default=False),
    )


@op("list_exports", lock="read")
def _bind_exports(bridge, params, target):
    return bridge._exports(
        target,
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
    )


@op("sections", lock="read")
def _bind_sections(bridge, params, target):
    return bridge._sections(
        target,
        query=params.get("query"),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
    )


@op("go_functions", lock="read")
def _bind_go_functions(bridge, params, target):
    return bridge._go_functions(
        target,
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        count_only=_validate_bool(params.get("count_only"), label="count_only", default=False),
        summary=_validate_bool(params.get("summary"), label="summary", default=False),
    )


@op("go_rename", lock="none", destructive=True)
def _bind_go_rename(bridge, params, target):
    return bridge._go_rename(
        target,
        preview=_validate_bool(params.get("preview"), label="preview", default=False),
    )


@op("read", lock="read")
def _bind_read(bridge, params, target):
    return bridge._read(target, params["address"], int(params["length"]))


# #628: function_create and every single-mutation binder below (rename/proto/
# comment/local/struct/type/tag, plus batch_apply) reanalyze inside their own
# body -- bridge._function_create / bridge._mutation call
# bv.update_analysis_and_wait() -- so they are lock="none" and self-manage
# locking (see BinaryNinjaBridge._mutation): the write gate serializes writers
# for the WHOLE op, while the exclusive target lock covers only the
# BN-mutating/snapshotting phases. Holding the exclusive lock through that
# reanalysis starved every concurrent read (doctor / target info / function
# list) for minutes on a large target -- the same residual pattern #99 (load),
# #321 (refresh) and #365 (go_rename) already fixed. The true short writers
# (py_exec, close_binary, save_database) stay lock="write".
@op("function_create", lock="none")
def _bind_function_create(bridge, params, target):
    return bridge._function_create(
        target, params["address"],
        _validate_bool(params.get("preview"), label="preview", default=False),
        allow_overlap=_validate_bool(params.get("allow_overlap"), label="allow_overlap",
                                     default=False),
    )


@op("function_delete", lock="none", destructive=True)
def _bind_function_delete(bridge, params, target):
    return bridge._mutation(
        target, _validate_bool(params.get("preview"), label="preview", default=False),
        [{"op": "function_delete", "address": params["address"]}],
    )


@op("bundle_function", lock="read")
def _bind_bundle_function(bridge, params, target):
    return bridge._bundle_function(
        target,
        params["identifier"],
        params.get("out_path"),
        include_annotations=_validate_bool(
            params.get("include_annotations"),
            label="include_annotations",
            default=False,
        ),
    )


@op("orient_digest", lock="read")
def _bind_orient_digest(bridge, params, target):
    return bridge._orient_digest(
        target,
        strings_limit=int(params["strings_limit"]) if params.get("strings_limit") is not None else 20,
    )


@op("py_exec", lock="write", destructive=True)
def _bind_py_exec(bridge, params, target):
    return bridge._py_exec(target, str(params["script"]))


# #1035 item 2: `py exec --no-target`. Its own op rather than a flag on
# `py_exec`, so the destructive gate above keeps judging every targeted run
# exactly as before, while this one -- which acts on no target -- has nothing
# for that gate to count. It refuses a selector rather than ignore one.
@op("py_exec_untargeted", lock="write")
def _bind_py_exec_untargeted(bridge, params, target):
    if target is not None:
        raise OperationFailure(
            "invalid_request",
            "py_exec_untargeted runs with bv=None and takes no target; send py_exec "
            "to run against a target",
        )
    return bridge._py_exec(None, str(params["script"]), untargeted=True)


# #525: every single-mutation binder below builds its manifest as
# `{**params, "op": "<the_op>"}` -- the literal op is spread LAST so a
# caller-supplied `params["op"]` can never override the endpoint's own
# operation (e.g. a `set_comment` request with `params={"op":"delete_comment"}`
# must still run set_comment). Only `batch_apply` legitimately trusts
# manifest-supplied ops; these fixed-op endpoints must not.
@op("rename_symbol", lock="none")
def _bind_rename_symbol(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "rename_symbol"}])


@op("get_comment", lock="read")
def _bind_get_comment(bridge, params, target):
    return bridge._get_comment(target, params.get("address"), params.get("function"))


@op("list_comments", lock="read")
def _bind_list_comments(bridge, params, target):
    return bridge._list_comments(
        target,
        query=params.get("query"),
        offset=int(params.get("offset", 0)),
        # limit=None means "no limit" for raw-socket / --out callers (allow_none);
        # guard on the VALUE not key presence -- "limit" in params would do
        # int(None) and crash. The CLI itself now sends 100 for a bare
        # `comment list` (via _effective_limit, #599); this binder still
        # tolerates None because raw clients and --out exports need it.
        limit=int(params["limit"]) if params.get("limit") is not None else None,
        scope=params.get("scope") or "all",
    )


@op("list_tag_types", lock="read")
def _bind_list_tag_types(bridge, params, target):
    return bridge._list_tag_types(target)


@op("get_tags", lock="read")
def _bind_get_tags(bridge, params, target):
    return bridge._get_tags(target, params.get("address"), params.get("function"))


@op("list_tags", lock="read")
def _bind_list_tags(bridge, params, target):
    return bridge._list_tags(
        target,
        function=params.get("function"),
        address=params.get("address"),
        type=params.get("type"),
        data_only=bool(params.get("data_only")),
        query=params.get("query"),
        offset=int(params.get("offset", 0)),
        limit=int(params["limit"]) if params.get("limit") is not None else None,
    )


@op("tag_add", lock="none")
def _bind_tag_add(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "tag_add"}])


@op("tag_remove", lock="none")
def _bind_tag_remove(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "tag_remove"}])


@op("tag_type_create", lock="none")
def _bind_tag_type_create(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "tag_type_create"}])


@op("tag_type_remove", lock="none")
def _bind_tag_type_remove(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "tag_type_remove"}])


@op("set_comment", lock="none")
def _bind_set_comment(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "set_comment"}])


@op("delete_comment", lock="none")
def _bind_delete_comment(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "delete_comment"}])


@op("set_prototype", lock="none")
def _bind_set_prototype(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "set_prototype"}])


@op("local_rename", lock="none")
def _bind_local_rename(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "local_rename"}])


@op("local_retype", lock="none")
def _bind_local_retype(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "local_retype"}])


@op("data_retype", lock="none")
def _bind_data_retype(bridge, params, target):
    # #649: typing a recovered data variable had no verified mutation path at all
    # (py exec only -- no --preview, no readback, no batch atomicity).
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "data_retype"}])


@op("struct_field_set", lock="none")
def _bind_struct_field_set(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "struct_field_set"}])


@op("struct_field_rename", lock="none")
def _bind_struct_field_rename(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "struct_field_rename"}])


@op("struct_field_delete", lock="none")
def _bind_struct_field_delete(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "struct_field_delete"}])


@op("types_declare", lock="none")
def _bind_types_declare(bridge, params, target):
    return bridge._mutation(target, _validate_bool(params.get("preview"), label="preview", default=False), [{**params, "op": "types_declare"}])


def _batch_apply_selector(params: dict[str, Any], target: str | None) -> Any:
    """The selector `batch_apply` resolves: the manifest's, else the request's.

    Keep None as None so the single-open-target default still applies;
    str(None) would become the bogus selector "None". Presence, not
    truthiness (#690 r4): an explicit-but-empty manifest target must error,
    never collapse into the focused-tab convenience. Read by the binder AND
    by the destructive gate in dispatch(), which is the point -- two readers
    of this precedence disagreed (#736 review, P1).
    """
    manifest_target = params.get("target")
    return manifest_target if manifest_target is not None else target


@op("batch_apply", lock="none", destructive=True, selector=_batch_apply_selector)
def _bind_batch_apply(bridge, params, target):
    manifest = dict(params)
    preview = _validate_bool(manifest.get("preview"), label="preview", default=False)
    chosen = _batch_apply_selector(manifest, target)
    if chosen is not None:
        if not isinstance(chosen, str):
            raise ValueError("batch_apply: target must be a string selector")
        if not chosen.strip():
            raise ValueError(
                "batch_apply: target is empty; set a selector from "
                "list_targets or drop the key to use the single open target"
            )
    target = chosen
    operations = list(manifest.get("ops") or [])
    return bridge._mutation(target, preview, operations)


# Derived from the op registry -- single source of truth, replacing the former
# hand-maintained literal sets. Kept as module-level names because callers/tests
# reference bridge.READ_LOCKED_OPS / bridge.WRITE_LOCKED_OPS. Must run AFTER the
# binder block above so every op is registered before the sets are derived.
#
# Read-locked ops read live BinaryViews (targets.refresh() dereferences each
# view's file/session), so they must exclude write-locked close_binary and the
# brief exclusive sections of load_binary (its open + publish; the slow analysis
# runs unlocked, and the loading view isn't published until after, so reads
# never observe a half-analyzed target -- #99). "shutdown" stays unlocked on
# purpose (lock="none"): it only sets an event and must work even while a write
# op is wedged. load_binary is intentionally not write-locked (lock="none"): it
# does its OWN fine-grained locking (exclusive only around the BN open and the
# publish, NOT around the multi-minute update_analysis_and_wait), so doctor/
# target reads stay responsive during a large load (#99). See _load_binary.
# The #628 mutation ops are unlocked for the same reason: they hold the write
# gate for the whole op but the exclusive lock only around the BN-mutating and
# snapshotting phases, never around the post-apply reanalysis.
READ_LOCKED_OPS = frozenset(REGISTRY.read_locked_ops())
WRITE_LOCKED_OPS = frozenset(REGISTRY.write_locked_ops())



def _file_identity(path: str | None) -> tuple[int, int, int, int] | None:
    """(device, inode, size, mtime_ns) of *path*, or None when it cannot be read."""
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _same_file(a: str | None, b: str | None) -> bool:
    """Do *a* and *b* name the same FILE, rather than the same spelling?

    Two decisions in this module used to be made on a path's spelling while
    the question was about the file (#869), and each missed a different
    aliasing form: the collision probe compared raw strings, so a symlinked
    spelling of an already-open database was not disclosed; the own-database
    gate resolved symlinks but not HARD links, so an explicit save through a
    hard link of the target's own sibling recorded no `database_path` and the
    next `session restart` reopened the raw bytes -- the silent-data-loss
    shape #753 exists to stop, reached by a different spelling.

    Identity first (`os.path.samefile`, which is inode+device and therefore
    sees both forms), and the string compare kept ONLY as a fast path that
    can add an answer and never remove one: a destination that does not exist
    yet -- the normal case for a save -- has no inode to compare, and
    `samefile` raises there rather than answering False. Degrading to the
    spelling is the same "answer only what the evidence supports" rule
    `socket_evidence` applies when `/proc` cannot see a socket.
    """
    if not a or not b:
        return False
    if a == b:
        return True
    try:
        if Path(a).expanduser().resolve() == Path(b).expanduser().resolve():
            return True
    except Exception:  # noqa: BLE001 - an unresolvable path is not a match
        pass
    try:
        return os.path.samefile(a, b)
    except Exception:  # noqa: BLE001 - absent/unstattable: no identity evidence
        return False


def _is_own_database_destination(saved: str, filename: str,
                                 cache_path: str | None = None) -> bool:
    """Is *saved* this target's OWN database, rather than an export elsewhere?

    The record has to key on the DESTINATION, not on how the save was spelled.
    Gating on "was `--path` given" made an explicit `bn save <target>.bndb` --
    aimed at exactly the file a default save would have chosen -- record nothing,
    so restart reopened the raw bytes and discarded the analysis even though the
    sibling existed on disk (#857 round-5 regression). The two destinations that
    ARE the target's own database:

    * its adjacent sibling, ``<filename>.bndb`` -- what a default save writes;
    * its cache copy, *cache_path* (`_cache_bndb_path`, keyed on the raw
      file's content, so the caller that hashed the file supplies it) -- what
      a default save falls back to when the adjacent path is not writable.

    Anything else is a copy the caller asked for, and recording it would move
    the target's restart identity onto an export (the other half of the same
    round-4/round-5 pair).
    """
    if not saved or not filename:
        return False
    # #869: identity, not spelling. `.resolve()` alone sees a symlink and not
    # a HARD link, so a save through a hard link of the sibling looked like
    # an export and recorded nothing.
    if _same_file(saved, filename + ".bndb"):
        return True
    return bool(cache_path) and _same_file(saved, cache_path)


def _append_note(result: dict, note: str | None) -> None:
    """Append *note* to the result's rendered ``note`` (no-op for None)."""
    if note:
        result["note"] = f"{result['note']} {note}" if result.get("note") else note


def _disclose_open_target_collision(targets, bv, saved: str, result: dict) -> None:
    """Annotate *result* when the save landed on a file another target has open.

    Best-effort and non-fatal: a save that reached disk must never fail because
    the collision probe did. Both a structured key and a rendered note, because
    the harm is that a later `session restart` silently returns fewer targets
    than it had, and an agent needs to see that at save time (#857 round 4).

    WHY THIS SURVIVED #867, which refuses a colliding destination outright:
    the pre-write refusal tests the REQUESTED path, and the read-only cache
    fallback writes somewhere else -- a destination chosen only after the
    primary write has already failed. Extending the refusal there was
    considered and deliberately rejected: the fallback exists so annotations
    are NOT lost on a read-only mount, so refusing at that point could
    destroy the work it was invented to save. Verified live (#867 pass,
    detail 3) -- the disclosure fires, the save lands, and the `--path`
    export still carries the annotations.

    So this is the BACKSTOP, not a leftover: it covers the fallback
    destination and the window between the pre-write check and the write.
    A future reader seeing "the refusal did not fire here" should not
    reach for the obvious fix without reading the paragraph above.
    """
    try:
        other = targets.open_target_for_path(saved, exclude=bv)
    except Exception:  # noqa: BLE001 - never fail a completed save
        return
    if not other:
        return
    result["collides_with_open_target"] = other
    note = (
        f"this database is also open as target {other.get('selector')!r} "
        f"({other.get('target_id')}); the two targets are now one database, so a "
        "`session restart` will return one target for both -- close one first if "
        "you need them separate"
    )
    _append_note(result, note)


@dataclass(frozen=True, slots=True)
class _SourceIdentity:
    """What a raw binary IS, independent of where it sits: its sha256 and size."""

    sha256: str
    size: int


def _hash_file(path: str | Path) -> _SourceIdentity:
    """sha256 + size of the file at *path*, streamed in 1 MiB chunks. Raises OSError."""
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return _SourceIdentity(digest.hexdigest(), size)


def _load_identity(resolved: Path) -> _SourceIdentity | None:
    """The identity of the raw file a load is about to OPEN, hashed once per
    load (a 27 MB firmware blob is ~50 ms; 512 MiB about a second, against an
    analysis that takes minutes). None for a database request, or when the
    file cannot be read (the raw open reports that itself).

    Taken BEFORE the open: it chooses the content-keyed cache database and
    judges a preferred one. The stamp on the opened view (`_stamp_opened_view`)
    prefers the bytes the view holds and falls back to this, so a save
    certifies the bytes the view LOADED. Hashing the file at save time
    certified whatever sat at the path by then -- a re-extracted firmware
    replaced between load and save was stamped as this database's source, and
    the stale database then matched forever (review P1).
    """
    if resolved.suffix == ".bndb":
        return None
    try:
        return _hash_file(resolved)
    except OSError:
        return None


# The metadata key under which a view records the raw bytes it describes.
# Stamped when the bridge OPENS a raw file; `bv.store_metadata` is in-memory
# until `create_database` serialises it into the .bndb, so the load side can
# ask the database itself what it was saved for.
_PROVENANCE_METADATA_KEY = "bn_agent_bridge"


def _record_source_identity(bv, identity: _SourceIdentity) -> None:
    """Stamp *identity* into *bv*'s persistent metadata (merged with anything
    else already stored under the bridge's key). In memory until the next
    `create_database`, which is what serialises the metadata into the file."""
    try:
        existing = bv.query_metadata(_PROVENANCE_METADATA_KEY)
    except Exception:  # noqa: BLE001 - KeyError on a fresh view; any other shape is replaced
        existing = None
    record = dict(existing) if isinstance(existing, dict) else {}
    record["source_sha256"] = identity.sha256
    record["source_size"] = identity.size
    bv.store_metadata(_PROVENANCE_METADATA_KEY, record)


def _stamp_opened_view(bv, identity: _SourceIdentity | None) -> str | None:
    """Record the identity of the raw file *bv* was just opened from, so every
    later save and export certifies THOSE bytes. The bytes the view actually
    HOLDS (`bv.file.raw`) are preferred over *identity*, the disk hash taken
    before the open: a file replaced in the window between the two would
    otherwise be certified by a view that loaded its predecessor. *identity*
    is the fallback when the raw view cannot be read. Returns a note when the
    stamp could not be written (the load still succeeds; a database saved from
    this view will be verified from its stored bytes instead, see
    `_database_provenance`)."""
    loaded = _stored_bytes_identity(bv) or identity
    if loaded is None:
        return None
    try:
        _record_source_identity(bv, loaded)
    except Exception as exc:  # noqa: BLE001 - never lose a load over the stamp
        return (
            f"could not record the source file's sha256 on the view ({exc}); a "
            "database saved from it will carry no source record"
        )
    return None


def _recorded_source_identity(bv) -> _SourceIdentity | None:
    """The identity a view recorded (at open, or in the database it was
    restored from), or None if it predates content validation (or the record
    is unreadable)."""
    try:
        record = bv.query_metadata(_PROVENANCE_METADATA_KEY)
    except Exception:  # noqa: BLE001 - KeyError when absent; unreadable == absent
        return None
    if not isinstance(record, dict):
        return None
    sha = record.get("source_sha256")
    if not isinstance(sha, str) or not sha:
        return None
    size = record.get("source_size")
    return _SourceIdentity(sha, int(size) if isinstance(size, int) else -1)


def _stored_bytes_identity(bv) -> _SourceIdentity | None:
    """The identity of the ORIGINAL bytes a database stores (`bv.file.raw`):
    BN keeps the source file's contents in the .bndb, and for an unpatched
    database they hash equal to the file it was saved from. None when the
    raw view is unavailable."""
    try:
        raw = bv.file.raw
        length = int(raw.length)
        digest = hashlib.sha256()
        offset = 0
        while offset < length:
            chunk = raw.read(offset, min(1 << 20, length - offset))
            if not chunk:
                return None
            digest.update(chunk)
            offset += len(chunk)
        return _SourceIdentity(digest.hexdigest(), length)
    except Exception:  # noqa: BLE001 - no raw view, or one that cannot be read
        return None


def _recorded_raw_path(bv, database: Path) -> Path | None:
    """The raw file an explicitly opened *database* describes, when one is
    on disk: its sibling ``<database minus .bndb>``, else the path Binary
    Ninja recorded as the database's original file
    (``bv.file.original_filename``). A working-folder copy or an export has
    no sibling, but still names the binary it was saved from (#1036 item 5).
    None when neither is a readable file other than the database itself."""
    sibling = database.with_suffix("")
    if sibling.is_file():
        return sibling
    try:
        original = str(getattr(getattr(bv, "file", None), "original_filename", "") or "")
    except Exception:  # noqa: BLE001 - an odd view records nothing usable
        return None
    if not original or original.endswith(".bndb"):
        return None
    candidate = Path(original)
    if not candidate.is_file() or _same_file(str(candidate), str(database)):
        return None
    return candidate


def _explicit_database_verdict(bv, database: Path) -> tuple[bool | None, str | None]:
    """Does the explicitly requested database *bv* still describe its raw
    file (`_recorded_raw_path`)? Informational only -- the caller asked for
    THIS database, so it is kept whatever the answer (`session restart`
    reopens a target through this door too, via the row's `database_path`).

    ``(verdict, note)``: ``(None, None)`` when there is nothing to judge (no
    record, no raw file on disk, or one that cannot be read); ``(True,
    None)`` when the record matches the raw file's bytes; ``(False, note)``
    when it names other bytes -- the note says the database was kept because
    it was requested explicitly and how to get the current bytes analyzed
    instead.
    """
    recorded = _recorded_source_identity(bv)
    if recorded is None:
        return None, None
    raw = _recorded_raw_path(bv, database)
    if raw is None:
        return None, None
    try:
        current = _hash_file(raw)
    except OSError:
        return None, None
    if recorded.sha256 == current.sha256:
        return True, None
    return False, (
        f"{database} was saved for different bytes than {raw} now holds "
        f"(database: sha256 {recorded.sha256[:12]}, {recorded.size} bytes; file: "
        f"sha256 {current.sha256[:12]}, {current.size} bytes); it was kept because "
        "the database was requested explicitly, so its analysis may describe "
        f"bytes no longer on disk. To analyze the current file: `bn load "
        f"{shlex.quote(str(raw))} --no-bndb` (`bn load` of the raw path prefers "
        "an adjacent database only when it matches)."
    )


def _database_provenance(bv, database: Path, resolved: Path,
                         current: _SourceIdentity) -> tuple[str, str | None]:
    """Does the opened database *bv* describe the bytes now at *resolved*?

    Returns ``(verdict, note)`` with verdict one of:

    * ``"verified"`` -- the database's record matches the file's content (no
      note), or it has no record and the bytes it STORES match (a note says
      so: the record is stamped in memory and lands on the next save, which
      is how a database saved before content validation acquires one);
    * ``"unverified"`` -- no record, and the stored bytes could not vouch for
      it: unreadable, or different from the file at the same size (a patched
      database legitimately differs, so this is a note, not a refusal);
    * ``"mismatch"`` -- the record names other bytes, or there is no record
      and the stored bytes differ in SIZE from the file: a patch (`bv.write`)
      cannot change the length, so that database was saved for another file.
      The note is the refusal's first sentence; the caller appends what it
      did instead (`_refusal_tail`).

    A sidecar or cache database used to be preferred by PATH alone: re-extract
    the firmware, or copy a different binary over the same name, and the OLD
    database loaded with every read -- `bn read` included -- describing bytes
    that were no longer on disk, with no staleness hint.
    """
    recorded = _recorded_source_identity(bv)
    if recorded is None:
        stored = _stored_bytes_identity(bv)
        if stored is not None and stored.sha256 == current.sha256:
            try:
                _record_source_identity(bv, current)
                landing = "the record is written on the next save"
            except Exception as exc:  # noqa: BLE001 - verified regardless; say the stamp failed
                landing = f"could not record it on the view ({exc})"
            return "verified", (
                f"database provenance verified from the bytes stored in {database} "
                f"(saved before content validation); {landing}"
            )
        if stored is not None and stored.size != current.size:
            return "mismatch", (
                f"NOT restoring {database}: it records no source hash and the "
                f"bytes it stores are a different size than {resolved} now holds "
                f"(database: sha256 {stored.sha256[:12]}, {stored.size} bytes; "
                f"file: sha256 {current.sha256[:12]}, {current.size} bytes), so it "
                "was saved for another file."
            )
        detail = (
            f"and the bytes it stores differ from the file (database: sha256 "
            f"{stored.sha256[:12]}, {stored.size} bytes; file: sha256 "
            f"{current.sha256[:12]}, {current.size} bytes) -- patched, or saved "
            "for other bytes"
            if stored is not None else
            "and its stored bytes could not be read"
        )
        return "unverified", (
            "database provenance unverified (saved before content validation): "
            f"{database} records no source hash {detail}, so it may describe "
            f"different bytes than {resolved} now holds; pass --no-bndb to "
            "analyze the raw file"
        )
    if recorded.sha256 == current.sha256:
        return "verified", None
    return "mismatch", (
        f"NOT restoring {database}: it was saved for different bytes than "
        f"{resolved} now holds (database: sha256 {recorded.sha256[:12]}, "
        f"{recorded.size} bytes; file: sha256 {current.sha256[:12]}, "
        f"{current.size} bytes)."
    )


def _refusal_tail(database: Path, resolved: Path, *, loaded: bool) -> str:
    """What a load did after refusing *database* (`_database_provenance`
    mismatch): opened the raw bytes, or returned the raw view that was
    already open -- which may itself predate the bytes now on disk."""
    if loaded:
        return (
            "Loaded the raw file instead, so the saved annotations are NOT "
            "present. To use the stale database anyway, load it explicitly: "
            f"`bn load {database}`; --no-bndb always loads the raw bytes."
        )
    return (
        f"{resolved} is already open, so that existing target was returned "
        "without reloading; it may itself predate the bytes now on disk "
        "(`bn close` it and load again to analyze the current file). To use "
        f"the stale database anyway: `bn load {database}`."
    )


def _cache_bndb_path(binary_path: str, content_sha256: str | None = None) -> Path:
    """The writable-cache .bndb location for *binary_path*.

    The single source of truth for the cache fallback: `_save_database` writes
    here when a binary's own mount is read-only (no adjacent .bndb possible), and
    `_resolve_bndb_sidecar` reads here so a later load of the same binary restores
    those annotations instead of re-analyzing blank (#214 save / #318 load).

    Named ``<basename>.<first 16 hex of the content sha256>.bndb``, so two
    binaries with the same basename don't collide, two firmware versions at
    the same path get separate databases, different bytes at the same path
    never inherit a stale analysis -- and ``sha256sum <file> | cut -c1-16``
    finds the entry. Without a content hash (a view the bridge did not open
    itself, so it carries no record) it falls back to the pre-validation PATH
    digest -- which is also the legacy name `_resolve_bndb_sidecar` still
    reads so caches saved before content keying keep restoring.
    """
    stem = Path(binary_path).name or "target"
    digest = (
        content_sha256[:16] if content_sha256
        else hashlib.sha256(binary_path.encode("utf-8")).hexdigest()[:16]
    )
    return cache_home() / "bndb" / f"{stem}.{digest}.bndb"


# Beside every shared cache entry: who wrote it (#1036 item 1). The cache is one
# directory for every bn instance using a BN_CACHE_DIR, so an entry found by
# content hash may hold another agent's renames; a load restores it by default
# only for the instance or project that wrote it.
_CACHE_WRITER_SUFFIX = ".writer.json"


def _cache_writer_path(entry: Path) -> Path:
    return entry.with_name(entry.name + _CACHE_WRITER_SUFFIX)


def _record_cache_writer(entry: Path, instance_id: str | None,
                         project_roots: list[str]) -> str | None:
    """Write the writer record for the cache *entry* just saved. The record
    carries the entry's own file identity, so a later write by anything that
    does not update the record (an older bn, a copy by hand) leaves a record
    that no longer describes the entry, and the entry is not restored on its
    word. Returns an error string, or None once the record is in place."""
    identity = _file_identity(str(entry))
    if identity is None:
        return f"the entry {entry} could not be read back to record its writer"
    record = {
        "instance_id": instance_id,
        # The durable identity of the writing PROCESS (pid + boot id + start
        # ticks): an instance NAME is reusable by any later process, so it
        # alone is no proof that the loader is the writer (#1036 review).
        "writer_process": _this_process_identity(),
        "project_roots": list(project_roots),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "entry_identity": list(identity),
    }
    target = _cache_writer_path(entry)
    try:
        fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".writer.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(record, fh)
            os.replace(tmp, target)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
    except OSError as exc:
        return f"could not write the writer record {target}: {exc}"
    return None


def _this_process_identity() -> dict[str, Any] | None:
    """``{pid, boot_id, pid_start_ticks}`` of this process, or None when the
    platform cannot supply a complete identity (then no record can prove the
    writer is this process, and only a project root can claim an entry)."""
    payload = identity_payload()
    return {"pid": os.getpid(), **payload} if payload else None


def _cache_writer_verdict(entry: Path, instance_id: str | None,
                          project: str | None) -> tuple[bool, str]:
    """``(restore by default?, who wrote it)`` for the cache *entry*.

    True only when the writer record beside it still describes the entry
    (same device, inode, size and mtime as right after the save) and either
    was written by THIS process (its durable pid/boot/start-ticks identity,
    not just a reusable instance name) or lists the loading *project* root.
    No record, an unreadable or malformed one, or one the entry has outlived
    is never ownership -- and never stops the raw bytes from loading."""
    try:
        raw = json.loads(_cache_writer_path(entry).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False, "no writer record: saved by an older bn or copied in by hand"
    except (OSError, ValueError):
        return False, "its writer record is unreadable"
    if not isinstance(raw, dict):
        return False, "its writer record is malformed (not an object), so the writer is unknown"
    recorded = raw.get("entry_identity")
    writer = raw.get("instance_id")
    roots = raw.get("project_roots")
    process = raw.get("writer_process")
    if not (isinstance(recorded, list) and len(recorded) == 4
            and all(isinstance(v, int) and not isinstance(v, bool) for v in recorded)):
        return False, "its writer record is malformed (entry_identity), so the writer is unknown"
    if writer is not None and not isinstance(writer, str):
        return False, "its writer record is malformed (instance_id), so the writer is unknown"
    if not (isinstance(roots, list) and all(isinstance(root, str) for root in roots)):
        return False, "its writer record is malformed (project_roots), so the writer is unknown"
    if process is not None and not _valid_process_identity(process):
        # `None` is the platform-without-/proc case the writer itself records;
        # anything else that is not a complete, well-typed identity is
        # malformed, and malformed is unknown ownership by EITHER route
        # (review round 2).
        return False, "its writer record is malformed (writer_process), so the writer is unknown"
    current = _file_identity(str(entry))
    if current is None or tuple(recorded) != current:
        return False, "rewritten since its writer record was made, so the writer is unknown"
    who = (f"written by instance {writer}" if writer else "written by a GUI bridge")
    who += f" for project {', '.join(roots)}" if roots else " with no project association"
    me = _this_process_identity()
    same_process = (me is not None and process == me
                    and bool(instance_id) and writer == instance_id)
    own = same_process or (project is not None and project in roots)
    return own, who


def _valid_process_identity(process: Any) -> bool:
    """Is *process* exactly what `_this_process_identity` writes: a positive
    int ``pid``, a non-empty str ``boot_id`` and a non-negative int
    ``pid_start_ticks``, and nothing else?"""
    if not isinstance(process, dict) or set(process) != {"pid", "boot_id", "pid_start_ticks"}:
        return False
    pid, boot, ticks = process["pid"], process["boot_id"], process["pid_start_ticks"]
    return (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
            and isinstance(boot, str) and bool(boot.strip())
            and isinstance(ticks, int) and not isinstance(ticks, bool) and ticks >= 0)


def _instance_option(instance_id: str | None) -> str:
    """The `-i` argument a printed command needs to reach this bridge, shell-
    quoted; attached (`--instance=<id>`) when the id starts with `-`. Empty for
    a bridge with no instance id (the GUI plugin)."""
    if not instance_id:
        return ""
    if instance_id.startswith("-"):
        return f"{shlex.quote('--instance=' + instance_id)} "
    return f"-i {shlex.quote(instance_id)} "


def _restore_command(entry: Path, instance_id: str | None) -> str:
    return f"bn {_instance_option(instance_id)}load {shlex.quote(str(entry))}"


def _caller_project(workdir: str | None) -> str | None:
    """The canonical project root of the caller's *workdir* (`project_root`:
    its git root, else the directory itself), or None when there is none."""
    if not workdir:
        return None
    try:
        root = project_root(Path(workdir).expanduser())
    except (OSError, RuntimeError):
        return None
    return str(root) if root.is_dir() else None


@dataclass(frozen=True, slots=True)
class _SidecarChoice:
    """A saved database to load instead of the requested raw file."""

    path: Path
    source: str  # "adjacent" | "cache"
    # For a cache entry: found under the name keyed on the content sha256 of
    # the bytes being loaded (True), or under the legacy PATH-keyed name a
    # save wrote before content keying (False). Always False for "adjacent".
    content_keyed: bool = False


def _resolve_bndb_sidecar(resolved: Path, prefer_bndb: bool,
                          identity: _SourceIdentity | None) -> _SidecarChoice | None:
    """The saved database to load instead of ``resolved``, or None to load the
    path as given.

    Shared by the runtime ``bn load`` path (`_load_binary`) and the headless
    preload path (`_preload_binary`), through `_choose_sidecar`, so both honor a
    saved database -- otherwise `bn-agent foo` silently re-analyzes from scratch
    and drops the saved work that `bn load foo` would have picked up (#178).
    Prefers an adjacent ``<path>.bndb``; if none (e.g. the binary is on a
    read-only mount), falls back to the writable-cache copy `_save_database`
    wrote there (#318): the content-keyed name first, then the legacy path-keyed
    name. A request that already points at a ``.bndb`` (or prefer_bndb=False,
    or a raw file whose *identity* could not be taken) resolves to None.

    The choice is by path; whether the database actually describes the bytes
    now at ``resolved`` is decided AFTER it is opened (`_database_provenance`),
    against the same *identity* `_load_identity` took for the open.
    """
    if not prefer_bndb or resolved.suffix == ".bndb" or identity is None:
        return None
    sibling = Path(str(resolved) + ".bndb")
    if sibling.exists():
        return _SidecarChoice(sibling, "adjacent")
    for cached, content_keyed in ((_cache_bndb_path(str(resolved), identity.sha256), True),
                                  (_cache_bndb_path(str(resolved)), False)):
        if cached.exists():
            return _SidecarChoice(cached, "cache", content_keyed)
    return None


def _choose_sidecar(resolved: Path, prefer_bndb: bool, quick: bool,
                    identity: _SourceIdentity | None, *,
                    instance_id: str | None = None,
                    project: str | None = None) -> tuple[_SidecarChoice | None, str | None]:
    """`_resolve_bndb_sidecar` plus the load's own policy on it, for both load
    paths: ``(database to open instead, note)``, either may be None.

    A CACHE entry is restored by default only when the instance doing this
    load (*instance_id*) or the caller's project root (*project*) wrote it,
    as the writer record beside the entry says (#1036 item 1). The cache is
    one directory for every bn instance sharing a BN_CACHE_DIR, so an entry
    found by content hash may hold another agent's renames: restoring it
    under a fresh start cost four of seven dogfood runs a reload or a
    discard. Any other entry -- someone else's, a legacy one with no record,
    one rewritten since its record -- loads the raw bytes, and the note names
    the entry, its writer and the exact command that restores it.

    ``--quick`` never restores a CACHE entry (#956), even this instance's own:
    restoring replaced the ~1s raw load the flag promises with a full
    database load (54s measured on a firmware binary). An adjacent
    ``<binary>.bndb`` is still preferred: it sits beside the file, where
    someone put it on purpose, and the "--quick ignored" note says so.
    """
    choice = _resolve_bndb_sidecar(resolved, prefer_bndb, identity)
    if choice is None:
        return None, None
    if choice.source != "cache":
        return choice, _sidecar_note(choice, resolved)
    restore = _restore_command(choice.path, instance_id)
    own, who = _cache_writer_verdict(choice.path, instance_id, project)
    if quick:
        return None, (
            f"--quick: did not restore the cached database {choice.path} "
            f"({_cache_entry_description(choice, resolved)}; {who}); loaded the raw "
            f"bytes without analysis. To restore that analysis instead: `{restore}`"
        )
    if not own:
        return None, (
            f"did not restore the cached database {choice.path} "
            f"({_cache_entry_description(choice, resolved)}; {who}); loaded the raw "
            "bytes. A cache entry is restored by default only for the instance or "
            f"project that saved it, because {choice.path.parent} is shared by every "
            "bn instance using that BN_CACHE_DIR. To restore that analysis instead: "
            f"`{restore}`"
        )
    return choice, _sidecar_note(choice, resolved, who)


def _cache_entry_description(choice: _SidecarChoice, resolved: Path) -> str:
    """Why a cache entry was picked for *resolved*, and when it was written --
    the two facts an agent needs to judge whose analysis it is about to get."""
    why = (
        f"its name matches the content hash of {resolved.name}"
        if choice.content_keyed else
        f"legacy entry named for the path {resolved}, saved before content keying"
    )
    try:
        mtime = choice.path.stat().st_mtime
    except OSError:
        return f"{why}; save time unknown"
    saved = datetime.fromtimestamp(mtime, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"{why}; saved {saved}, {_age_text(time.time() - mtime)} ago"


def _age_text(seconds: float) -> str:
    """A coarse human age: ``45s``, ``12m``, ``5h``, ``3d``."""
    seconds = max(0, int(seconds))
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def _sidecar_note(choice: _SidecarChoice, resolved: Path, who: str | None = None) -> str:
    """The one substitution message both load paths emit (notes[] / headless log)."""
    if choice.source == "cache":
        # The binary's own mount had no writable adjacent .bndb (a read-only
        # firmware image), so the annotations were saved to the writable cache.
        # Restore them instead of silently re-analyzing blank, which looked
        # like total annotation loss (#318) -- and say which entry and whose:
        # the cache is shared by every bn instance using that cache dir (#956),
        # so only this instance's or project's own entry gets here (#1036).
        return (
            f"restored cached database {choice.path} "
            f"({_cache_entry_description(choice, resolved)}; {who}); "
            "pass --no-bndb to load the raw bytes"
        )
    return f"loaded {choice.path} instead of {resolved} (use --no-bndb to skip)"


def _opened_annotation_record(bv, database: Path | None,
                              written: dict[str, Any] | None = None
                              ) -> tuple[bool, dict[str, Any] | None]:
    """What *bv* carried as the bridge opened it, for `_opened_annotations`
    (#973): ``(known, record)``. A raw open inherits nothing -- ``(True,
    None)``; a database open records its counts and path; ``(False, None)``
    when those counts cannot be read, so the hint falls back to the current
    counts rather than claim a clean inheritance it never measured.

    *written* (`written_by_this_bridge` for *database*) is recorded as the
    FILE fact it is: who wrote the file, never who wrote its annotations
    (#1036 item 5)."""
    if database is None:
        return True, None
    try:
        summary = read_listing._annotation_summary(None, bv)
    except Exception:  # noqa: BLE001 - unmeasured is "unknown", never zero
        return False, None
    record: dict[str, Any] = {
        "path": str(database),
        **{key: summary[key] for key in read_listing.OPENED_ANNOTATION_COUNTS},
    }
    if written is not None:
        record["written_by_this_bridge"] = {
            key: written.get(key) for key in ("kind", "filename", "target_id", "saved_at")}
    return True, record


def _opened_annotation_note(record: dict[str, Any], *, restored: bool = False) -> str | None:
    """Disclose the analyst work a substituted database carried when opened.

    A measured all-zero record is omitted for an adjacent `<binary>.bndb`
    (#1020 item 9), but never for a RESTORED cache entry: there, "it held
    nothing" is the answer the agent would otherwise spend a `target info`
    on (#1036 item 3)."""
    if not restored and all(
            record[key] == 0 for key in ("comments", "function_comments", "analyst_symbols")):
        return None
    return (
        f"{Path(record['path']).name} already held {record['comments']} comment(s), "
        f"{record['function_comments']} function doc(s) and "
        f"{record['analyst_symbols']} analyst symbol(s) when opened -- saved before "
        "this load (`bn target info` keeps reporting them as existing_annotations)"
    )


def _view_function_count(bv) -> int:
    """Cheap "does this view carry analysis" probe: the count of recovered
    functions, or 0 if the attribute is missing/raises (a raw container view)."""
    try:
        return len(bv.functions)
    except Exception:  # noqa: BLE001 - a raw/uninitialised view may not expose functions
        return 0


def _view_engine_modified(bv) -> bool:
    """BN's generic modified bit, or False when the view cannot be asked.

    The ONE accessor behind `target info`, `target list` and `close`, so the
    three surfaces cannot disagree about the same view (#733). Guarded
    because ``bv.file`` itself can raise on a stale/odd view, which is exactly
    where the inline form propagated while the read paths reported False.
    """
    try:
        return bool(getattr(getattr(bv, "file", None), "modified", False))
    except Exception:  # noqa: BLE001 - a stale view's `.file` access may raise
        return False


def _source_verdict(bv) -> bool | None:
    """The load-time provenance verdict on *bv* (`_source_verified`), or None
    for a view no database was judged for."""
    return _source_verified.get(view_session_key(bv))


def _analysis_progress(bv):
    """Pollable analysis progress for `target info` (#321): the current phase plus
    item counts, so an agent watching a long `bn refresh` sees movement (and, on
    another connection, can poll it while refresh runs -- refresh no longer holds
    the read-blocking lock) instead of guessing whether the bridge is wedged.
    Returns ``{"state","count","total"}`` or None if BN does not expose it."""
    try:
        ap = bv.analysis_progress
    except Exception:  # noqa: BLE001 - not all view types expose progress
        return None
    if ap is None:
        return None
    state = getattr(ap, "state", None)
    name = getattr(state, "name", None) or (str(state) if state is not None else None)
    return {
        "state": name,
        "count": int(getattr(ap, "count", 0) or 0),
        "total": int(getattr(ap, "total", 0) or 0),
    }


# View types that are the raw byte container, never the analyzed product view.
_RAW_CONTAINER_VIEW_TYPES = frozenset({"Raw", "Hex", ""})


def _restore_bndb_analyzed_view(bv, load_path: Path):
    """For a directly-named ``.bndb``, ensure the *analyzed* view is returned (#458).

    BN's ``load()`` can default to the raw byte-container view (``Raw``/``Hex``) even
    when the database holds a saved analyzed product view -- an agent that continues
    against it sees no functions/symbols and mistakes a restore failure for an empty or
    different binary. When the loaded view is a raw container, recover the analyzed
    product view from the shared ``FileMetadata`` (``existing_views`` +
    ``get_view_of_type``); if the database has no product view at all, return a hard
    diagnostic instead of a silent no-symbol target.

    The discriminator is the *view type*, not function count alone: a product view
    (ELF/Mach-O/PE/Mapped/...) with 0 functions is a legitimately-analyzed codeless or
    data region -- firmware data blobs analyze to a 0-function ``Mapped`` view -- so it
    is accepted as-is and never warned about. Only a raw *container* view signals that
    ``load()`` failed to select the saved analyzed view.

    Returns ``(bv, note_or_None, unanalyzed)`` where ``bv`` may be the recovered view
    and ``unanalyzed`` is True only when the target is a raw container with no
    recoverable analyzed view (so callers can report ``analyzed=False`` honestly).
    """
    current_type = str(getattr(bv, "view_type", "") or "")
    # A real product view (even with 0 functions) is the analyzed view -- accept it.
    if current_type not in _RAW_CONTAINER_VIEW_TYPES or _view_function_count(bv) > 0:
        return bv, None, False

    # Loaded view is a raw container: look for a saved product view to recover.
    fm = getattr(bv, "file", None)
    existing = list(getattr(fm, "existing_views", None) or [])
    best = None  # (name, view, function_count); a product view, preferring one with code
    for name in existing:
        if name in _RAW_CONTAINER_VIEW_TYPES or name == current_type:
            continue
        try:
            candidate = fm.get_view_of_type(name)
        except Exception:  # noqa: BLE001 - a view type present on disk may still fail to open
            candidate = None
        if candidate is None:
            continue
        count = _view_function_count(candidate)
        if count > 0:
            best = (name, candidate, count)
            break  # a product view WITH functions is the clear winner
        if best is None:
            best = (name, candidate, 0)  # remember the first codeless product view

    if best is not None:
        name, candidate, count = best
        if count > 0:
            note = (
                f"restored analyzed view '{name}' ({count} functions) from "
                f"{load_path.name}; load() had defaulted to the raw "
                f"'{current_type or 'Raw'}' container view"
            )
        else:
            note = (
                f"restored analyzed view '{name}' from {load_path.name} (load() had "
                f"defaulted to the raw '{current_type or 'Raw'}' container view); it has "
                "0 functions -- an analyzed but code-free/data region"
            )
        return candidate, note, False

    return bv, (
        f"WARNING: {load_path.name} restored a raw '{current_type or 'Raw'}' view with "
        "no saved analyzed view -- the database has no product view (it may have been "
        "saved before analysis, is a raw-only image, or is corrupt). Function/symbol/"
        "xref queries will be empty; this is NOT an analyzed target. Re-create the "
        "database from the original binary, or load the raw binary and run `bn refresh`."
    ), True


def _preload_binary(path: str, quick: bool, prefer_bndb: bool = True,
                    instance_id: str | None = None):
    """Open one headless preload binary and register it.

    Mirrors _load_binary's sidecar + --quick bookkeeping so the preload path and
    the runtime `bn load` path agree: an adjacent <binary>.bndb is loaded
    instead of re-analyzing the raw binary (the substitution is logged so it is
    visible in the headless log), a .bndb already carries its analysis (so
    --quick is a no-op there), and a genuinely quick preload is recorded in
    _quick_loaded_views so target_info/strings stay honest ("run bn refresh")
    instead of reporting full analysis or a misleading empty string list
    (#90, #178). Returns the opened BinaryView, or None if the open failed.
    """
    import binaryninja

    resolved = Path(path).expanduser().resolve()
    identity = _load_identity(resolved)
    # The preload runs in the bridge process, started from the caller's cwd,
    # so that is the project a cache entry must belong to (#1036 item 1).
    substitute, sidecar_note = _choose_sidecar(
        resolved, prefer_bndb, quick, identity,
        instance_id=instance_id, project=_caller_project(os.getcwd()))
    load_path = substitute.path if substitute is not None else resolved
    if sidecar_note:
        bn.log_info(sidecar_note)
    bv = binaryninja.load(str(load_path), update_analysis=False)
    if bv is None:
        bn.log_warn(f"Failed to open binary: {load_path}")
        return None
    verified: bool | None = None
    published = False
    try:
        # #458 parity with _load_binary: a directly-named .bndb whose load() defaults
        # to the raw container view must recover its analyzed view (or log a hard
        # restore diagnostic), so `bn-agent <file>.bndb` doesn't silently preload a
        # no-symbol target.
        bndb_unanalyzed = False
        if load_path.suffix == ".bndb":
            bv, bndb_note, bndb_unanalyzed = _restore_bndb_analyzed_view(bv, load_path)
            if bndb_note:
                (bn.log_warn if bndb_note.startswith("WARNING:") else bn.log_info)(bndb_note)
        if substitute is not None:
            # Parity with _load_binary: a database chosen by path must describe
            # the bytes now on disk, or the raw file is preloaded instead.
            verdict, provenance_note = _database_provenance(
                bv, load_path, resolved, identity)
            if verdict == "mismatch":
                bn.log_warn(f"{provenance_note} {_refusal_tail(load_path, resolved, loaded=True)}")
                stale = bv
                _run_on_main_thread(lambda: stale.file.close())
                load_path = resolved
                bndb_unanalyzed = False
                bv = binaryninja.load(str(load_path), update_analysis=False)
                if bv is None:
                    bn.log_warn(f"Failed to open binary: {load_path}")
                    return None
            else:
                verified = verdict == "verified"
                if provenance_note:
                    bn.log_info(provenance_note)
        elif load_path.suffix == ".bndb":
            verified, explicit_note = _explicit_database_verdict(bv, load_path)
            if explicit_note:
                bn.log_warn(explicit_note)
        if load_path.suffix != ".bndb":
            stamp_note = _stamp_opened_view(bv, identity)
            if stamp_note:
                bn.log_warn(stamp_note)
        quick_effective = quick and load_path.suffix != ".bndb"
        if quick_effective:
            _quick_loaded_views.add(bv)
        else:
            bv.update_analysis_and_wait()
            _quick_loaded_views.discard(bv)
        if bndb_unanalyzed:
            _unanalyzed_views.add(bv)
        opened_known, opened_record = _opened_annotation_record(
            bv, load_path if load_path.suffix == ".bndb" else None)
        if substitute is not None and opened_record is not None:
            annotation_note = _opened_annotation_note(
                opened_record, restored=substitute.source == "cache")
            if annotation_note is not None:
                bn.log_info(annotation_note)
        if verified is not None:
            _source_verified[view_session_key(bv)] = verified
        if opened_known:
            _opened_annotations[view_session_key(bv)] = opened_record
        with _headless_views_lock:
            _headless_views.append(bv)
            published = True  # latched: view now owned by _headless_views
    except BaseException:
        # #609 parity with _load_binary: a view opened above but never registered
        # (analysis raised/OOM'd, .bndb restore failed) is otherwise abandoned open.
        # Close it and drop it from the bookkeeping sets, then re-raise. Once
        # `published` latches True the view is owned by _headless_views, so never
        # close it here (double-close, #637 review). `bv` may have been rebound to
        # the restored analyzed view above; close whichever view is current.
        if not published:
            with contextlib.suppress(Exception):
                _run_on_main_thread(lambda: bv.file.close())
            _quick_loaded_views.discard(bv)
            _unanalyzed_views.discard(bv)
            _source_verified.pop(view_session_key(bv), None)
            _opened_annotations.pop(view_session_key(bv), None)
        raise
    bn.log_info(f"Loaded {load_path}{' (no analysis)' if quick_effective else ''}")
    return bv


def start_bridge(predecessor: BinaryNinjaBridge | None = None):  # pragma: no cover - GUI runtime
    global _bridge
    if ui is None:
        return
    if _bridge is not None:
        return
    bridge = BinaryNinjaBridge()
    if predecessor is not None:
        # Before start(): the first request the new bridge answers must already
        # see the retained tabs' unsaved state (#953) and session comments, and
        # queue behind a write the old bridge is still running (#992).
        bridge.succeed(predecessor)
    bridge.start()
    _bridge = bridge


def start_headless(
    binaries: list[str] | None = None,
    instance_id: str | None = None,
    quick: bool = False,
    prefer_bndb: bool = True,
):
    """Start the bridge in headless mode (no GUI required).

    Opens any binary file paths provided, starts the socket server,
    and blocks the calling thread until shutdown is requested. With ``quick``,
    preloaded binaries skip ``update_analysis_and_wait()`` (see ``--quick``).
    With ``prefer_bndb`` (the default), a binary with an adjacent
    ``<binary>.bndb`` loads the sidecar instead of re-analyzing -- matching
    ``bn load``; pass ``--no-bndb`` (prefer_bndb=False) to open the raw binary.
    """
    global _bridge
    if _bridge is not None:
        return

    if instance_id is None:
        import secrets
        instance_id = secrets.token_hex(4)

    ensure_private_dir(instances_dir())

    bridge = BinaryNinjaBridge(instance_id=instance_id)
    bridge.start()
    _bridge = bridge
    bn.log_info(f"BN Agent Bridge running in headless mode (instance {instance_id})")

    # Open any preloaded binaries *after* the socket is live and the registry
    # is written, so the instance is immediately discoverable (`bn session
    # list`, `bn target list`, etc.) while the potentially multi-minute
    # update_analysis_and_wait() runs. Each view is appended only once its
    # analysis finishes, so clients never observe a half-analyzed target -- it
    # simply appears in the target list when ready. Crucially, if analysis
    # crashes here the instance has already registered, so it surfaces as a
    # dead instance instead of an invisible orphan process.
    if binaries:
        for path in binaries:
            if _preload_binary(path, quick, prefer_bndb, instance_id) is not None:
                # The preload judged cache ownership by this cwd's project, so
                # the bridge is associated with it exactly as a runtime load
                # records its caller's root -- a later save then names that
                # project as the entry's writer (#1036 review).
                _bridge._record_project_root(os.getcwd())
        # #524: _preload_binary appends to _headless_views but (unlike the
        # runtime `bn load` path, which calls _write_registry) never rewrites the
        # registry, so the on-disk registry still lists zero binaries while the
        # instance holds live targets. Rewrite it once after the preload loop so
        # `bn instance list` / discovery see the loaded binaries.
        _bridge._write_registry()

    try:
        # Arm the idle reaper (opt-in via BN_IDLE_TIMEOUT) AFTER preload so a slow
        # analysis doesn't count against the first idle window. Headless only -- the
        # GUI plugin's start_bridge() never arms it (the GUI bridge is a thread inside
        # BN's UI process and must not self-terminate). No-op when the env is unset.
        # Inside the try so an invalid BN_IDLE_TIMEOUT fails loud but still runs
        # _stop_bridge() cleanup rather than orphaning the started server (#637 review).
        _bridge._maybe_start_idle_reaper()
        _bridge._shutdown_event.wait()
    except KeyboardInterrupt:
        pass
    finally:
        _stop_bridge()


def _stop_bridge():  # pragma: no cover - GUI runtime
    global _bridge
    if _bridge is not None:
        _bridge.stop()
        _bridge = None


atexit.register(_stop_bridge)


def _restart_bridge_command(_):  # pragma: no cover - GUI runtime
    restart_bridge()


# The GUI bridge that Restart Bridge stopped and no successor has replaced yet:
# its per-view ledger (unsaved markers, backing databases, session comments)
# belongs to tabs that are still open (#953), and its write gate and target
# lock may still be held by a write it admitted (#992).
_retired_bridge: BinaryNinjaBridge | None = None


def restart_bridge():  # pragma: no cover - GUI runtime
    """Stop-then-start the bridge, unlike start_bridge()'s start-once no-op.

    start_bridge() early-returns whenever `_bridge` is already set, so the
    "Restart Bridge" menu command wired to it was a no-op once the bridge was
    running (#585). This tears the live bridge down first so a fresh instance
    always gets constructed and started.
    """
    global _bridge, _retired_bridge
    if ui is None:
        return
    if _bridge is not None:
        # Kept until a successor actually starts, so a failed start followed by
        # another Restart still carries the retained tabs' state (#953).
        _retired_bridge = _bridge
        _stop_bridge()
    try:
        start_bridge(_retired_bridge)
    except Exception as exc:
        bn.log_error(f"BN Agent Bridge restart failed: {exc}")
        return
    if _bridge is not None:
        _retired_bridge = None
        bn.log_info("BN Agent Bridge restarted")
    else:
        bn.log_error("BN Agent Bridge restart failed: bridge did not start")


PluginCommand.register(
    "BN Agent Bridge\\Restart Bridge",
    "Restart the bn CLI socket bridge",
    _restart_bridge_command,
)
