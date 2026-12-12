from __future__ import annotations

import contextlib
import errno
try:
    import fcntl
except ImportError as exc:  # pragma: no cover - non-POSIX platforms only
    # #824 entry gate. Without this the first symptom on Windows was
    # `ModuleNotFoundError: No module named 'fcntl'` from `import bn.cli` --
    # true, but it names a module the caller never asked for instead of the
    # actual constraint. The lock and AF_UNIX transport below are POSIX-only;
    # pyproject declares the classifiers and README states it.
    raise RuntimeError(
        "bn is POSIX-only: its transport is built on fcntl file locks and "
        "AF_UNIX sockets, and there is no Windows implementation. Run it under "
        "Linux or macOS."
    ) from exc
import json
import math
import os
import secrets
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from . import target_hint
from .paths import (
    bridge_registry_path, bridge_socket_path, cache_home, default_cache_home,
    ensure_private_dir, instances_dir, project_root, _socket_path_too_long,
    validate_instance_id as _paths_validate_instance_id,
)
from .proc_identity import PinUnavailable, identity_verdict, pin_process
from .socket_evidence import path_has_bound_socket
from .target_hint import instance_id_option, instance_option, pending_load_hint, positional_selector


class BridgeError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status: str | None = None,
        requested: dict[str, Any] | None = None,
        observed: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.requested = requested
        self.observed = observed


class MultiTargetError(BridgeError):
    """Refusal because several targets are open and no usable selector was given."""


class BridgeUnreachableError(BridgeError):
    """A request that never REACHED the bridge: the process is stopped, gone,
    resolved for lifecycle commands only (#694), recorded without an identity
    token, or nothing accepted the connection at its socket.

    Distinct from every error a live bridge produces -- a timeout, a reset
    mid-reply, an empty or malformed reply, an `ok: false` envelope -- because
    the two call for opposite handling by a safety check: a bridge that could
    not be reached holds nothing a `session stop` could ask about, while a
    bridge that was reached but did not answer may well hold unsaved work, and
    "no answer" must never be read as "nothing to lose" (#925 review).
    """


TRANSIENT_SOCKET_ERRNOS = {
    errno.ECONNREFUSED,
    errno.ENOENT,
}

# Normal CLI requests retain the public 600-second ceiling.
# BN_REQUEST_TIMEOUT overrides it; 0/none/off/empty disables it.
DEFAULT_REQUEST_TIMEOUT = 600.0
# Full analysis operations keep a larger default; BN_REQUEST_TIMEOUT still wins.
REFRESH_REQUEST_TIMEOUT = 3600.0
SPAWN_LOCK_TIMEOUT = 30.0
DEFAULT_SPAWN_TIMEOUT = 60.0
CANCEL_REQUEST_TIMEOUT = 0.25
# How long a request may go unanswered before the CLI asks the bridge whether it
# is queued behind another writer, and the budget for that one question (#976).
WRITE_GATE_NOTICE_AFTER = 2.0
WRITE_GATE_STATUS_TIMEOUT = 1.0
# Set to 1/true/yes to make a request fail fast with `busy: ...` instead of
# queueing behind the write that holds the gate (#976) or the views (#992).
NO_WAIT_ENV = "BN_NO_WAIT"


def _no_wait_requested() -> bool:
    return os.environ.get(NO_WAIT_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _report_write_gate_wait(instance: BridgeInstance, request_id: str, op: str) -> None:
    """Tell the user on stderr when *request_id* is queued behind another writer.

    A write-gated request (py exec, a mutation, decompile --force-analysis)
    waits silently for whatever holds the bridge's write gate -- a refresh can
    hold it for minutes -- while reads in the same window answer at once, so a
    queue looked exactly like a hang (#976). One side-channel question, asked
    only after the request has already gone unanswered for a while; a bridge
    that predates `write_gate_status`, or any failure to ask, prints nothing. A
    read queued behind a write that holds the views exclusively is reported the
    same way (#992).
    """
    try:
        response = _send_request_to_instance(
            instance,
            "write_gate_status",
            params={"request_id": request_id},
            timeout=WRITE_GATE_STATUS_TIMEOUT,
            resolved=True,
            connect_retries=1,
            idle_probe=True,
        )
    except BridgeError:
        return
    status = response.get("result")
    if not isinstance(status, dict) or status.get("waiting") is not True:
        return
    holder = status.get("holder")
    if isinstance(holder, dict) and isinstance(holder.get("op"), str):
        # A read can wait on a writer that is only queued (writer priority).
        queued = holder.get("queued") is True
        what = f"the {'queued' if queued else 'running'} {holder['op']}"
        elapsed = holder.get("elapsed_seconds")
        if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
            what += f" ({'queued' if queued else 'started'} {elapsed:g}s ago)"
    else:
        what = "another write operation"
    print(
        f"bn: {op} is waiting for {what} to finish; it will run after that. "
        f"Set {NO_WAIT_ENV}=1 to fail fast instead of waiting.",
        file=sys.stderr,
        flush=True,
    )


def _resolve_timeout(
    timeout: float | None,
    *,
    default: float | None = DEFAULT_REQUEST_TIMEOUT,
) -> float | None:
    raw = os.environ.get("BN_REQUEST_TIMEOUT")
    if raw is None:
        return timeout if timeout is not None else default
    text = raw.strip().lower()

    def _reject() -> BridgeError:
        return BridgeError(
            f"BN_REQUEST_TIMEOUT={raw!r} is not a valid timeout: expected a "
            "positive number of seconds, or one of 0/none/off/empty to disable it."
        )

    # Validate and apply the environment override even when a caller supplied a
    # timeout. This keeps every caller consistent and prevents
    # a malformed global setting from being hidden by an explicit default.
    if text in ("", "none", "off"):
        return None
    try:
        value = float(text)
    except ValueError:
        raise _reject() from None
    if not math.isfinite(value):
        raise _reject()
    if value < 0 or math.copysign(1.0, value) < 0:
        raise _reject()
    if value == 0.0:
        if any(digit in text for digit in "123456789"):
            raise _reject()
        return None
    return value


@dataclass(slots=True)
class BridgeInstance:
    pid: int
    socket_path: Path
    registry_path: Path
    plugin_name: str
    plugin_version: str
    started_at: str | None
    meta: dict[str, Any]
    instance_id: str | None = None
    instance_token: str | None = None
    # True when the registry resolved but its socket file is gone: the bridge
    # process may still be alive, yet nothing can be dispatched to it. Normal
    # discovery hides these; lifecycle and diagnostic lookups include them (#694).
    unreachable: bool = False


def instance_selector(instance: BridgeInstance) -> str:
    return instance.instance_id or "default"


def validate_instance_id(instance_id: str) -> str:
    """CLI-facing wrapper over the canonical instance-id grammar in ``.paths``.

    The grammar and its message live in ``paths.validate_instance_id``, the one
    chokepoint both the CLI and the bridge route through (#608); this function
    only translates its ``ValueError`` into the ``BridgeError`` the CLI and
    ``cli.py``'s re-export expect. Raises before any filesystem activity.
    """
    try:
        validated = _paths_validate_instance_id(instance_id)
    except ValueError as exc:
        raise BridgeError(str(exc)) from exc
    # An id whose socket path cannot fit in sockaddr_un.sun_path must fail HERE,
    # in the CLI and before anything is spawned, rather than as a bare
    # `OSError: AF_UNIX path too long` from bind() inside the bridge -- by which
    # point the caller has already committed to the id and the real cause (a
    # byte count) is nowhere in the message.
    try:
        bridge_socket_path(validated)
    except ValueError as exc:
        raise BridgeError(str(exc)) from exc
    return validated


def _format_instance_choices(instances: list[BridgeInstance]) -> str:
    lines = []
    for inst in instances:
        selector = instance_selector(inst)
        details = [f"pid={inst.pid}", f"socket={inst.socket_path}"]
        if inst.started_at:
            details.append(f"started={inst.started_at}")
        lines.append(f"- {selector} ({', '.join(details)})")
    return "\n".join(lines)


# The widest value the kernel's pid_t (a C `int`) can carry. Beyond it
# ``os.kill`` raises OverflowError -- not an OSError -- before any syscall
# happens, so `_process_alive` cannot absorb it. Registry content is checked
# against this before it is ever probed; see `_load_instance`.
_PID_MAX = 2**31 - 1


def _process_alive(pid: int) -> bool:
    """Best-effort check that ``pid`` still names a running process."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


# A process that has exited but not yet been reaped keeps its pid, so
# `kill(pid, 0)` still succeeds -- `_process_alive` answers True for a zombie by
# design (the pid is not yet reusable, which is what its callers ask about).
# A *diagnosis* asks a different question: did this bridge die during my
# request? An auto-spawned bridge is our own child, so a mid-request crash lands
# in exactly that state and the pid-existence answer inverts the verdict --
# reporting a crashed bridge as a live one sending malformed replies. The
# pre-request zombie check cannot cover it; the transition happens after.
_EXITED_STATES = frozenset({"Z", "X", "x"})


def _process_running(pid: int) -> bool:
    """Whether *pid* names a process that has not yet exited.

    Stricter than ``_process_alive``: an exited-but-unreaped child answers
    False. A state this host cannot report answers None from
    ``_process_state``, which is unknowable and therefore NOT evidence of
    death (#618) -- it falls through to the pid-existence answer.
    """
    if not _process_alive(pid):
        return False
    return _process_state(pid) not in _EXITED_STATES


def _process_state(pid: int) -> str | None:
    """Return Linux /proc state, or None when unavailable.

    Parsed on BYTES. ``comm`` is embedded in this file exactly as the kernel
    holds it, so a neighbouring process whose executable basename carries a
    non-UTF-8 byte made ``read_text(encoding="utf-8")`` raise -- and with only
    ``OSError`` caught, a ``UnicodeDecodeError`` escaped into
    ``list_instances()`` and ``gc_instances()``. One unrelated process on the
    host then took down every discovery-backed command. The state character
    sits after the closing parenthesis of ``comm``, so that field is skipped
    without ever being decoded, and anything this parser cannot read answers
    ``None`` -- unknowable, which no arm treats as evidence (#618).
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    close = stat.rfind(b")")
    if close < 0:
        return None
    fields = stat[close + 1 :].strip().split()
    if not fields:
        return None
    try:
        return fields[0].decode("ascii")
    except UnicodeDecodeError:
        return None


def bridge_process_alive(instance: BridgeInstance) -> bool:
    """Whether the bridge process *instance* registered is still running.

    A recycled pid is NOT the bridge: the check runs against a pinned process
    where possible, so the answer cannot be about a pid that was reused between
    the liveness probe and the identity read (#694).

    An exited-but-unreaped process is NOT running (#1058 item 7). `session
    start` is the bridge's parent and never waits on it after hand-back, so
    when that same CLI shuts the bridge down (a preload that failed) the child
    becomes a zombie whose pid, pidfd and start ticks all still resolve. Identity
    alone then reads it as alive and `wait_for_teardown` burns its whole budget
    reporting a teardown timeout the registry contradicts. Discovery and the
    exit diagnosis already ask `_process_running`; convergence asks it too.
    """
    try:
        pin = pin_process(instance.pid)
    except PinUnavailable:
        # No pin: either the pid is already gone, or this platform has no pidfd.
        # Nothing is signalled from here, so a best-effort probe is acceptable --
        # it only affects how long teardown polls.
        if not _process_running(instance.pid):
            return False
        return identity_verdict(instance.meta, instance.pid) != "mismatch"
    with pin:
        # The pin holds the pid still, so the state read is about this process.
        return pin.verdict(instance.meta) != "mismatch" and _process_running(instance.pid)


class BridgeProcessSignal:
    """A verified pin on a bridge process, held across a whole teardown.

    `bn session start` cleanup, `session stop` and `session restart` all fall back
    to SIGTERM, wait, then SIGKILL when the shutdown request fails. A pid read
    from a registry file is only safe to signal while it is provably still the
    bridge, so the pid is PINNED once (``os.pidfd_open``), its identity verified
    through that pin, and EVERY signal of the escalation sent through the same
    pin: the process cannot exit and have its pid recycled between the check and
    either kill, and both signals provably address one identical process (#694).

    Never raises. ``refusal`` is None only when the pin is verified; ``send()``
    returns None when the signal was delivered and a complete, user-facing
    sentence otherwise.
    """

    __slots__ = ("_instance", "_pin", "refusal")

    def __init__(self, instance: BridgeInstance) -> None:
        self._instance = instance
        self._pin = None
        selector = instance_selector(instance)
        try:
            pin = pin_process(instance.pid)
        except PinUnavailable as exc:
            self.refusal: str | None = (
                f"refusing to signal pid {instance.pid} for bridge instance "
                f"{selector!r}: {exc}"
            )
            return
        verdict = pin.verdict(instance.meta)
        if verdict == "proven":
            self._pin = pin
            self.refusal = None
            return
        pin.close()
        if verdict == "mismatch":
            self.refusal = (
                f"refusing to signal pid {instance.pid} for bridge instance "
                f"{selector!r}: the identity recorded at startup (boot id plus "
                "process start time) does not match the pinned process, so the "
                "bridge exited and its pid was reused"
            )
        else:
            self.refusal = (
                f"refusing to signal pid {instance.pid} for bridge instance "
                f"{selector!r}: it recorded no verifiable process identity (an "
                "older bridge wrote the registry, or this platform exposes no "
                "boot id / process start time), so it cannot be confirmed to "
                f"still be the bridge; confirm with `ps -p {instance.pid}` and "
                "stop it manually"
            )

    def __enter__(self) -> BridgeProcessSignal:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if self._pin is not None:
            self._pin.close()
            self._pin = None

    def send(self, sig: int) -> str | None:
        """Deliver *sig* through the verified pin, or return why it was not sent.

        Identity is verified once, at pin time: the pin itself guarantees every
        later signal reaches that same process, so a second signal never re-reads
        ``/proc`` (where a post-SIGTERM reap would look like "no identity").
        """
        if self.refusal is not None:
            return self.refusal
        if self._pin is None:
            return (
                f"refusing to signal pid {self._instance.pid}: the verified "
                "process pin was already released"
            )
        selector = instance_selector(self._instance)
        try:
            self._pin.send(sig)
        except ProcessLookupError:
            return f"pid {self._instance.pid} exited before the signal was delivered"
        except OSError as exc:
            return (
                f"failed to signal pid {self._instance.pid} for bridge instance "
                f"{selector!r}: {exc}"
            )
        return None


def _bridge_running(instance: BridgeInstance) -> bool:
    """Whether *instance*'s own process is still running: not exited, and the
    pid still carries the identity the registry recorded -- a reused pid is
    not the bridge (#1035 review)."""
    return (_process_running(instance.pid)
            and identity_verdict(instance.meta, instance.pid) != "mismatch")


def _exit_evidence(instance: BridgeInstance, *, running: bool) -> str:
    """What was observed, and nothing more (#1035 item 1).

    Neither the process state nor the registry entry says why a connection
    closed: a stop, a crash and a kill can each leave either state, so no
    cause is named."""
    state = ("The process is still running" if running
            else "The process is no longer running")
    try:
        os.lstat(instance.registry_path)
        entry = "is present"
    except (FileNotFoundError, NotADirectoryError):
        entry = "is absent"
    except (OSError, ValueError) as exc:
        # A failed lookup is not absence (#1035 review round 4).
        entry = f"could not be read ({type(exc).__name__}: {exc})"
    return (f"{state}; its registry entry {instance.registry_path} {entry}. "
            "The reason it closed the connection is unknown.")


def _empty_response_error(instance: BridgeInstance, op: str | None) -> BridgeError:
    """Explain a connection that accepted the request but replied with nothing.

    The dispatch layer catches every Python exception, so an empty reply means
    the process went away or is going away. Why is not observable from here,
    so only liveness and the registry entry are reported (#1035 item 1).
    Surface the pid, liveness, and log path instead of a bare one-liner.
    """
    op_label = f"op '{op}'" if op else "the request"
    parts = [
        f"Binary Ninja bridge returned an empty response for {op_label} "
        f"(instance {instance_selector(instance)}, pid {instance.pid}).",
        _exit_evidence(instance, running=_bridge_running(instance)),
    ]
    parts.extend(_bridge_recovery_advice(instance))
    return BridgeError(" ".join(parts))


def _bridge_recovery_advice(instance: BridgeInstance) -> list[str]:
    """The log pointer and restart line shared by every dead-bridge diagnosis."""
    log_path = instance.registry_path.with_suffix(".log")
    parts = []
    if log_path.exists():
        parts.append(f"Its log is {log_path}.")
    parts.append("Reload the target with `bn load`, or start a fresh bridge with `bn session start`.")
    return parts


def _unparseable_response_error(
    instance: BridgeInstance, op: str | None, received: int, exc: Exception
) -> BridgeError:
    """Explain a reply the JSON decoder could not read.

    A bridge that dies while writing yields a CLEAN EOF: ``recv`` returns b""
    and raises nothing, so the loop exits by its ordinary path and
    ``last_error`` stays None -- the mid-response guard above cannot fire.
    ``json.loads`` then fails on the truncated bytes, and reporting that as
    "returned invalid JSON" sends the reader hunting a protocol bug when the
    bridge simply died mid-write (#595).

    The decoder cannot tell a truncated document from a corrupt one, and
    neither liveness nor the registry entry tells why the connection closed,
    so both are reported as observed and no cause is named -- neither a crash
    nor a version mismatch, which nothing here measured (#1035 review round 4).
    """
    op_label = f"op '{op}'" if op else "the request"
    parts = [
        f"Binary Ninja bridge sent a reply for {op_label} that could not be parsed "
        f"(instance {instance_selector(instance)}, pid {instance.pid}): "
        f"the connection closed after {received} bytes ({type(exc).__name__}: {exc}).",
        _exit_evidence(instance, running=_bridge_running(instance)),
    ]
    parts.extend(_bridge_recovery_advice(instance))
    return BridgeError(" ".join(parts))


def _unlink_if_unchanged(path: Path, expected: bytes | None, *, dry_run: bool = False) -> bool:
    """Unlink (or preview) *path* only while it still holds the document *expected*.

    Every destructive decision in ``_load_instance`` is taken on evidence read
    BEFORE the unlink: the registry's bytes, a pid's liveness, an errno from a
    ``connect()`` that may take the whole probe timeout. ``unlink`` acts on a
    NAME, and discovery holds no lock -- ``gc_instances`` takes ``_spawn_lock()``
    for this exact hazard, while a discovery-backed command cannot without
    blocking every spawn that calls it. So a legitimate re-spawn under that id
    replaces the registry inside that window (the bridge writes it through
    ``os.replace``), and the unlink then destroys a LIVE bridge's only handle on
    evidence about a document that is already gone (#618).

    The record is therefore re-read as late as possible and destroyed only if
    it is still the document that was judged. Comparing the BYTES rather than
    ``stat`` metadata is deliberate: inode numbers are recycled immediately on
    the filesystems the cache lives on, and a tmpfs timestamp is coarse enough
    that a replacement within the same tick can present the same
    ``(st_dev, st_ino, st_mtime_ns, st_size)`` as the file it replaced -- a
    false match measured while developing this check. A caller with no document
    to compare judged no file, and nothing is removed.
    """
    if expected is None:
        return False
    try:
        with path.open("rb") as stream:
            if stream.read() != expected:
                return False
        if not dry_run:
            path.unlink()
    except (OSError, ValueError):
        # Not every path here comes from the directory scan -- the legacy fixed
        # registry is constructed by ``bridge_registry_path()`` and reaches this
        # unlink too -- and ValueError belongs here regardless: a path the
        # syscall layer cannot name (an embedded NUL, an unpaired HIGH
        # surrogate) must not take a discovery-backed command down, and
        # refusing to destroy is the safe answer for it.
        return False
    return True


def _purge_stale_registry(
    registry_path: Path,
    socket_path: Path | None = None,
    *,
    expected_record: bytes | None = None,
    socket_timeout: float = 0.2,
) -> None:
    """Drop a registry whose owning process is gone, plus its orphaned socket.

    A SIGKILL or native crash leaves the unix socket file on disk (only a clean
    ``stop()`` unlinks it), so the registry is removed *and* the dead socket is
    swept here. The sibling ``.log`` is intentionally left behind: an instance
    is only purged after its socket goes dead -- frequently a crash -- and the
    log is the one breadcrumb worth keeping for the empty-response diagnostic.

    Both halves destroy only what they can still see for themselves, because
    the caller's evidence is older than this call: the registry must still hold
    ``expected_record`` (see ``_unlink_if_unchanged``), and the socket must
    still be one nothing is bound to when asked HERE -- the last moment before
    the unlink, rather than upstream where a re-spawn could bind over it
    afterwards. A socket nothing proves unbound, and a record no caller
    identified, are kept.
    """
    _unlink_if_unchanged(registry_path, expected_record)
    if socket_path is not None and _socket_probe(socket_path, timeout=socket_timeout).nothing_bound:
        with contextlib.suppress(OSError):
            socket_path.unlink()


def _socket_is_live(socket_path: Path, timeout: float = 0.2) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(socket_path))
        return True
    except OSError:
        return False


class _SocketFacts(NamedTuple):
    """What a probe of a socket path actually established, kept apart.

    One probe was answering two questions for two different destructions, and
    the record paid for the socket's stricter evidence: on a platform with no
    ``/proc/net/unix`` a crashed bridge's record was retained forever because
    its SOCKET could not be proved unbound. These are facts about different
    objects and they need different strength, so they are returned separately
    (#618).

    ``nothing_accepting``
        Nobody can be served at this name, and that is proof rather than an
        absence: a bound and serving bridge answers ``EAGAIN`` once its accept
        backlog fills, and a timeout says nothing at all, while a refused
        connection or a missing path says nobody is accepting. This is what
        makes a RECORD litter -- with its owner gone too, it can never serve
        again, whatever is or is not at that path.
    ``nothing_bound``
        No socket holds the name at all, so the FILE is not an endpoint and may
        be unlinked. ``ECONNREFUSED`` does not establish that: a socket bound
        but not yet past ``listen`` refuses exactly like a crashed bridge's
        leftover file, and every bridge passes through that state coming up. So
        it takes the kernel's own list of bound paths, or a name that does not
        exist -- a bound AF_UNIX socket always has a directory entry, which is
        why that half needs no ``/proc``.
    """

    nothing_accepting: bool
    nothing_bound: bool


def _socket_probe(socket_path: Path, timeout: float = 0.2) -> _SocketFacts:
    """Probe *socket_path* once and report both facts a failure establishes.

    ``_socket_is_live`` answers "can this be talked to right now", which is the
    right question for routing and the wrong one for deleting. Measured on this
    kernel: a listening socket with a full backlog gives ``EAGAIN``, a missing
    path gives ``ENOENT``, and ``ECONNREFUSED`` covers THREE states -- a
    crashed bridge's leftover file, a plain file that never was a socket, and a
    socket bound but not yet listening. The first two are litter; the third is
    a bridge coming up, which is why that errno can condemn the record but
    never the socket.
    """
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(socket_path))
    except FileNotFoundError:
        return _SocketFacts(nothing_accepting=True, nothing_bound=True)
    except ConnectionRefusedError:
        return _SocketFacts(
            nothing_accepting=True,
            nothing_bound=path_has_bound_socket(socket_path) is False,
        )
    except OSError:
        return _SocketFacts(nothing_accepting=False, nothing_bound=False)
    return _SocketFacts(nothing_accepting=False, nothing_bound=False)


def _socket_path_is_confined(socket_path: Path) -> bool:
    """Whether a registry's ``socket_path`` lives under this user's bn cache.

    A registry is data, not a path we constructed: a corrupted or hand-edited
    entry can name any file on the host, and the loader would otherwise connect
    to it -- and, when it probes dead, unlink it through the stale sweep (#618).
    ``bridge_socket_path`` bounds what we WRITE; this bounds what we INGEST.

    Two different paths have to be inside the cache, because connect() and
    unlink() do not act on the same one. ``connect`` follows the final symlink,
    so the fully resolved target is what we would talk to. ``unlink`` never
    follows it: it removes the directory ENTRY at ``<resolved parent>/<name>``.
    Checking only the resolved target would accept an out-of-cache symlink
    whose target happens to be in-cache, and then delete that out-of-cache link.
    Any resolution failure is treated as unconfined.

    The boundary is the cache AS THE USER LAID IT OUT: both of the directories
    this code itself writes into, each measured after resolution. ``resolve()``
    follows symlinks, so measuring against ``cache_home()`` alone puts every
    socket under a symlinked ``instances/`` -- a tmpfs, a bigger disk, a
    per-project directory -- outside the cache, and the arm that refuses such a
    record used to delete it: a listening bridge lost its registry, and with it
    the only handle ``session stop`` has. An actor who can retarget those
    directories can already plant registries in them, so admitting them grants
    nothing, while refusing them costs a live bridge.
    """
    try:
        roots = (cache_home().resolve(), instances_dir().resolve())
        target = socket_path.resolve()
        entry = socket_path.parent.resolve() / socket_path.name
        return all(any(candidate.is_relative_to(root) for root in roots)
                   for candidate in (target, entry))
    except (OSError, TypeError, ValueError):
        # OSError: the path cannot be stat'd. ValueError: it cannot even be
        # interpreted as a path (an embedded NUL). TypeError: an empty final
        # component. All mean "not proven confined", and a corrupt payload must
        # not abort discovery.
        return False


def _registry_fields_are_well_formed(
    raw_socket_path: object, raw_pid: object, raw_instance_id: object
) -> bool:
    """Every payload field the adopt-vs-drop decision reads, checked in one place.

    A registry is DATA. Successive reviews found the same defect shape over and
    over -- a check that passed for the WRONG reason, so a record naming no
    live bridge was adopted as one -- because each field was guarded by a list
    of known-bad values instead of by its declared type and domain. This is the
    single admission point for those fields, and it is deliberately
    type-STRICT, mirroring ``proc_identity.recorded_start_ticks``: the only
    writer emits ``os.getpid()``, ``str(bridge_socket_path(...))`` and a
    grammar-validated id, so anything else is corruption and is DROPPED rather
    than coerced into something plausible.

    - ``socket_path`` must be a path string. An absolute one names the same
      file for everybody and is taken verbatim. A relative one names nothing
      on its own: it needs a base, and the caller's CWD is not the writer's --
      that is how a bogus record came to be believed or disbelieved depending
      on where the CLI happened to run, and, once absoluteness was demanded
      instead, how ONE cache root spelled two ways (relative when the bridge
      wrote its registry, absolute when a later CLI read it) silently dropped
      a running bridge. So a relative value decides nothing at all:
      ``_load_instance`` substitutes the socket the record is entitled to by
      construction. Judging the value further could only ever cost a live
      bridge whose own socket is listening, which is the same over-rejection
      again. Confinement still bounds the result.
    - ``pid`` must be a real ``int`` in the range ``os.kill`` accepts. ``int()``
      is lossy in exactly the direction that hurts: ``True``, ``"1"``, ``" 1 "``
      and ``1.9`` all become 1, and pid 1 always exists and answers EPERM. Zero
      and negatives address a process GROUP, so ``os.kill(0, 0)`` succeeds
      against our own group; anything wider than a C int makes ``os.kill``
      raise ``OverflowError``, which is not an ``OSError``.
    - ``instance_id`` must be absent or a valid id. The filename check below
      only covers registries under ``instances_dir()``; the legacy fixed pair
      lives in the cache root and had nothing to check its id against, so any
      value reached ``instance_selector`` and came back out as a selector.

    The identity fields (``boot_id``, ``pid_start_ticks``) are validated by
    ``proc_identity``, which already refuses a wrong type there.
    """
    if not isinstance(raw_socket_path, str):
        return False
    if isinstance(raw_pid, bool) or not isinstance(raw_pid, int):
        return False
    if not 0 < raw_pid <= _PID_MAX:
        return False
    if raw_instance_id is None:
        return True
    try:
        _paths_validate_instance_id(raw_instance_id)
    except ValueError:
        return False
    return True


def _registry_own_id(registry_path: Path) -> str:
    """The instance id a registry FILENAME names, derived one way for everyone.

    ``Path.stem`` reads a leading dot run as part of the name, so ``....json``
    -- the registry of the legal id ``...`` -- stems to the whole name. Read
    that way the record looks foreign and gets deleted while its bridge is
    still listening, and its leftovers reverse-map to no id and can never be
    reaped. Two readers need this id -- the loader and the orphan sweep -- and
    a second spelling of the derivation is a second answer waiting to disagree
    with the first.
    """
    return registry_path.name.removesuffix(".json")


def _record_socket_path(registry_path: Path, raw_socket_path: str) -> Path:
    """The socket a record can be reached through, derived one way for everyone.

    A relative ``socket_path`` decides nothing about where the socket is, so it
    names the socket this record owns by construction, in the directory
    discovery actually found the record in: `<name>.json` -> `<name>.sock`
    under ``instances_dir()``, and the legacy fixed pair's `<plugin>.json` ->
    `<plugin>.sock` in the cache root. Both are exactly what
    ``bridge_socket_path`` emits for that record, and unlike the CWD the reader
    and the writer cannot spell it differently.
    """
    socket_path = Path(raw_socket_path)
    if socket_path.is_absolute():
        return socket_path
    return registry_path.with_name(f"{_registry_own_id(registry_path)}.sock")


def _load_instance(
    path: Path,
    *,
    socket_timeout: float = 0.2,
    include_unreachable: bool = False,
    on_stale: Callable[[Path, bytes, Path | None], None] | None = None,
    preview_uncertain: list[str] | None = None,
) -> BridgeInstance | None:
    try:
        # The exact bytes THIS decision is taken on: every destructive arm
        # below re-reads the record immediately before unlinking and destroys
        # it only if it still holds this document, so a record replaced in the
        # window is never deleted on its predecessor's evidence (#618).
        record_document = path.read_bytes()
        payload = json.loads(record_document.decode("utf-8"))
        raw_socket_path = payload["socket_path"]
        raw_pid = payload["pid"]
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        # TypeError belongs here with the rest: subscripting a JSON document
        # that is not an object is the same class of corruption as unparseable
        # JSON or a missing key, and discovery skips a corrupt record rather
        # than taking every discovery-backed command down with a raw traceback.
        return None

    instance_id = payload.get("instance_id")
    if not _registry_fields_are_well_formed(raw_socket_path, raw_pid, instance_id):
        return None
    own_id = _registry_own_id(path)
    socket_path = _record_socket_path(path, raw_socket_path)
    pid = raw_pid

    owner_alive = _process_running(pid)
    # Liveness alone cannot tell a running bridge from an unrelated process that
    # recycled its pid, so discovery consults the durable identity too (#694).
    verdict = identity_verdict(payload, pid)
    # One rule for every arm below: REFUSING a record costs a lookup, DELETING
    # it can cost a live bridge its only handle, so nothing here unlinks without
    # positive evidence that the record is litter -- the owner is gone, or its
    # recorded identity MISMATCHES, which is proof the bridge exited and its pid
    # was reused. "unrecorded" is the ABSENCE of evidence: it is what a pre-#694
    # bridge reports, and what every bridge reports on a platform with no
    # ``/proc`` (Darwin, which ``cache_home`` branches for), including one that
    # is serving right now. Four separate members of this defect class were
    # deletions taken on that absence (#618).
    record_is_litter = not owner_alive or verdict == "mismatch"

    def purge(socket: Path | None = None) -> None:
        # GC owns both reporting and removal, including during discovery.
        if on_stale is not None:
            on_stale(path, record_document, socket)
        else:
            _purge_stale_registry(
                path, socket, expected_record=record_document, socket_timeout=socket_timeout,
            )

    if path.parent == instances_dir() and instance_id != own_id:
        # The registry filename is the caller's explicit selector. Never trust a
        # payload that claims a different identity, and never unlink the socket
        # named by that foreign payload. The DISAGREEMENT, though, can be an
        # artifact of our own reading rather than of the record: on a
        # case-insensitive filesystem `Foo.json` and `foo.json` are one file, so
        # a caller's spelling alone made a live bridge's own record read as
        # foreign -- and this arm then deleted it. Refuse always; delete only on
        # the evidence above.
        if record_is_litter:
            purge()
        return None

    unreachable = False
    if not _socket_path_is_confined(socket_path):
        # The payload points at a socket this code cannot place inside the
        # cache: never connect to it, and never let the stale sweep unlink it.
        # Whether to delete the RECORD is a separate question, and this arm
        # cannot tell "the payload is bogus" from "our reading of the layout is
        # wrong" -- the symlinked-cache purge proved the second happens -- so it
        # destroys only on the shared evidence above.
        #
        # A PROVEN live owner also RESOLVES for the lifecycle lookup, exactly as
        # the missing-socket arm does (#694): keeping the file without returning
        # it made it a handle for nothing -- `session stop` could not name the
        # process and spawn collision detection could not see the id, so a
        # re-spawn truncated that live bridge's log where refusing the id
        # outright had left it intact. A handle is not a connection:
        # `unreachable` is what stops dispatch (`_send_request_to_instance`
        # refuses it), and normal discovery keeps hiding it. An alive owner that
        # proves nothing gets neither the handle nor the purge: refused, and
        # left alone.
        if record_is_litter:
            purge()
            return None
        if not include_unreachable or verdict != "proven":
            return None
        unreachable = True
    elif not socket_path.exists():
        # start() binds the socket BEFORE writing the registry, so "registry with
        # no socket" is never a legitimate startup window: it is a bridge that
        # died hard, or a phantom kept listed only by whatever owns its pid now.
        # ROUTING and DESTROYING part company here, and keeping them together
        # cost a defect in each direction. `Path.exists()` reads an unreadable
        # directory exactly like a missing name, which is the right answer for
        # routing -- a socket this process cannot even stat is one it certainly
        # cannot serve a request through, and hiding it is what base did -- and
        # the wrong answer for deleting, because the arm below sweeps without
        # probing the socket at all. Routing keeps the broad reading; the purge
        # takes the narrow one. Making BOTH narrow adopted a record nothing can
        # reach as a healthy instance, which broke `choose_instance` on a host
        # whose other bridge was fine.
        # That absence is evidence about SERVICE, not about the handle: a bridge
        # nothing can reach is exactly the process `bn session stop` must still
        # be able to name, so normal discovery and `bn session list` hide it
        # while lifecycle and diagnostic lookups resolve it, and the
        # next discovery after that process is gone purges the record (#694).
        # Deleting it demands the same positive evidence as everywhere else:
        # purging on "unrecorded" took the only handle to a LIVE process away
        # from every pre-#694 bridge, and -- since `identity_verdict` needs
        # `/proc` for both halves of its proof -- from every bridge on a platform
        # that has none.
        if record_is_litter and _path_is_absent(socket_path):
            # No socket to sweep: this arm was reached BECAUSE nothing was at
            # that path, and `_path_is_absent` is what ESTABLISHES that rather
            # than inferring it from a probe that could not be taken. Anything
            # bound to it now arrived after the check, and unlinking it would
            # destroy an endpoint never judged here.
            purge()
            return None
        if not include_unreachable or verdict != "proven":
            return None
        unreachable = True
    elif on_stale is not None and preview_uncertain is not None:
        # A preview may not connect even to check a stale PID: a different
        # listener could be serving at this name. With no kernel evidence,
        # keep the registry and its siblings and disclose the incomplete plan.
        if record_is_litter:
            # An unbound *name* cannot predict a refused connect if the
            # name is too long to dial or aliases a different endpoint.
            bound = (None if _socket_path_too_long(socket_path) or socket_path.is_symlink()
                     else path_has_bound_socket(socket_path))
            # Linux checks write access before refusing a connection to a
            # stale socket. EACCES, unlike ECONNREFUSED, retains the record.
            if bound is None or (
                not bound and sys.platform == "linux"
                and not os.access(socket_path, os.W_OK, effective_ids=True)
            ):
                preview_uncertain.append(str(path))
                return None
            if not bound:
                purge(socket_path)
                return None
    elif on_stale is not None and (not record_is_litter or path_has_bound_socket(socket_path) is True):
        # GC need not connect to a live owner. Even a stale PID may point
        # at a bound endpoint: leave it alone rather than fill its accept
        # queue with probes. A refused connection alone can't justify
        # removing that socket anyway.
        pass
    elif not _socket_is_live(socket_path, timeout=socket_timeout):
        # A stopped or overloaded live bridge may not accept before the probe
        # timeout (its accept backlog can be full). Never convert temporary
        # unresponsiveness into destructive discovery cleanup: request dispatch
        # will report bridge_stopped or the real socket failure. A recorded
        # identity that MISMATCHES is not unresponsiveness -- it is proof the
        # bridge exited and its pid was reused -- so that entry is refused.
        #
        # This is the only arm that can unlink a socket that something may
        # still be BOUND to, and the probe that brought us here is the weakest
        # evidence in the file: a full accept backlog fails it on a bridge that
        # is serving. So the record is refused on the shared evidence, and
        # anything destroyed needs a probe that PROVES something -- both halves
        # of `record_is_litter` are inferences that can be wrong at once (a busy
        # socket plus a pid this process cannot address), and that combination
        # unlinked a live, listening socket (#618).
        # The record and the socket need different proof: nobody accepting
        # here, and nothing bound when the socket is actually swept (#618).
        if record_is_litter:
            if _socket_probe(socket_path, timeout=socket_timeout).nothing_accepting:
                purge(socket_path)
            return None

    return BridgeInstance(
        pid=pid,
        socket_path=socket_path,
        registry_path=path,
        plugin_name=str(payload.get("plugin_name", "bn_agent_bridge")),
        plugin_version=str(payload.get("plugin_version", "0")),
        started_at=payload.get("started_at"),
        meta=payload,
        instance_id=instance_id,
        instance_token=payload.get("instance_token"),
        unreachable=unreachable,
    )


def list_instances(
    *,
    timeout: float | None = None,
    include_unreachable: bool = False,
) -> list[BridgeInstance]:
    """Every resolvable bridge instance.

    ``include_unreachable`` adds registries whose socket file is gone but whose
    process is provably alive. Request routing must NEVER set it (nothing can be
    dispatched to such a bridge). Doctor needs to report the failed endpoint,
    stop/restart need the process handle, and spawn collision detection must
    see the hidden record before reusing its instance id (#694).
    """
    instances: list[BridgeInstance] = []
    deadline = time.monotonic() + timeout if timeout is not None else None

    def load(path: Path) -> BridgeInstance | None:
        if deadline is None:
            socket_timeout = 0.2
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BridgeError(
                    "Timed out selecting a bridge instance while scanning registries"
                )
            socket_timeout = min(0.2, remaining)
        return _load_instance(
            path,
            socket_timeout=socket_timeout,
            include_unreachable=include_unreachable,
        )

    # Legacy fixed registry (GUI mode or old headless)
    fixed_registry = bridge_registry_path()
    if fixed_registry.exists():
        instance = load(fixed_registry)
        if instance is not None:
            instances.append(instance)

    # Per-instance registries
    inst_dir = instances_dir()
    if inst_dir.is_dir():
        for reg_file in sorted(inst_dir.glob("*.json")):
            instance = load(reg_file)
            if instance is not None:
                instances.append(instance)

    return instances


def find_lifecycle_instance(
    selector: str,
    *,
    timeout: float | None = None,
) -> BridgeInstance | None:
    """Resolve *selector* for a lifecycle command, unreachable bridges included.

    `bn session stop` / `session restart` must be able to name a bridge whose
    socket is gone -- that unreachable process is exactly the one a user needs to
    kill -- while normal discovery keeps hiding it (#694).
    """
    for inst in list_instances(timeout=timeout, include_unreachable=True):
        if inst.instance_id == selector or instance_selector(inst) == selector:
            return inst
    return None


def _path_is_absent(path: Path) -> bool:
    """Whether *path* PROVABLY names nothing, rather than merely not answering.

    The loader arm that sweeps a dead owner's registry reads "there is no
    socket file" as evidence, and it took that reading from ``Path.exists()``,
    which answers ``False`` for ``EACCES``, ``EIO``, ``ELOOP`` and ``ESTALE``
    exactly as it does for ``ENOENT`` -- so one unreadable directory turned a
    probe that could not be TAKEN into positive evidence, and a live owner's
    record and log went with it. The question is about the NAME this record
    carries, so what settles it is ``ENOENT``, ``ENOTDIR``, ``ENAMETOOLONG``
    -- nothing is reachable THROUGH that name, whatever the same inode may be
    reachable as under a shorter one -- and a name the syscall layer cannot
    express at all, which raises ``ValueError`` rather than ``OSError``: an
    embedded NUL, or a surrogate outside the ``surrogateescape`` range. (A
    ``\\udc80``-``\\udcff`` surrogate is NOT one of those: it is how a raw byte
    survives a decode, and ``os.fsencode`` turns it straight back into that
    byte, so such a path names a real file and is stat'ed normally.) Every
    other error is the READER's problem, not the path's, and answers
    ``False``, which costs a record that is kept (#618).
    """
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError as exc:
        return exc.errno == errno.ENAMETOOLONG
    except ValueError:
        return True
    return False


def gc_instances(instance_id: str | None = None, *, dry_run: bool = False) -> dict[str, Any]:
    """Reap dead instances' leftovers from ``instances_dir()``.

    ``list_instances()`` purges a dead registry + its orphaned socket lazily,
    but deliberately keeps the ``.log`` breadcrumb (the empty-response
    diagnostic). A host that spawns many short-lived bridges therefore
    accumulates hundreds of zero-byte logs for instances that are long gone
    (#80). This sweeps those logs -- plus the ``.last_used`` sidecar written
    beside them and any registry-less orphan sockets -- for every instance
    that no longer has a live registry, leaving live instances and the shared
    spawn lock untouched.
    A named sweep must scope discovery itself: loading a registry can purge
    it, and a stale record can name a socket belonging to a different id.

    What it deliberately does NOT do is remove a registry discovery chose to
    keep. Every destructive arm in this module demands positive evidence that
    the thing it destroys is litter, and a record whose owner pid is alive but
    cannot be proven to BE this bridge -- a pre-#694 bridge, any bridge on a
    platform with no ``/proc``, or a recycled pid -- is refused on every path
    and judged litter on none. This call has no evidence the loader lacks, and
    every version that manufactured some destroyed a live bridge's handle in
    one narrowing or another. So such a record, and the ``.log`` its surviving
    registry shields here, are RETAINED; the residual that costs is measured
    and disclosed in the PR body, and pinned by
    ``test_gc_retains_the_record_discovery_cannot_judge``. Retention is
    recoverable, a destroyed handle is not (#618).

    ``removed`` and the per-kind removal counts report only successful
    unlinks. A dry run lists ``candidates`` instead, treating their registries
    as absent for the sibling sweep without actually purging them.
    """
    if instance_id is not None:
        validate_instance_id(instance_id)
        if instance_id == "default":
            raise BridgeError("instance gc only cleans named headless instances, not the GUI bridge")
    inst_dir = instances_dir()
    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "live_instances": 0,
        "registries_purged": 0,
        "logs_removed": 0,
        "sockets_removed": 0,
        "last_used_removed": 0,
        "removed": [],
    }
    if instance_id is not None:
        summary["instance_id"] = instance_id

    candidates: list[Path] = []

    def account(path: Path, counter: str) -> None:
        if dry_run:
            candidates.append(path)
        else:
            summary["removed"].append(str(path))
            summary[counter] += 1

    def reap_file(path: Path, counter: str) -> None:
        if dry_run:
            if path.is_dir(follow_symlinks=False):
                return  # unlink cannot remove a directory named e.g. old.log
        else:
            try:
                path.unlink()
            except OSError:
                return
        account(path, counter)

    fixed = bridge_registry_path()

    def reap_stale(path: Path, document: bytes, socket_path: Path | None) -> None:
        if not _unlink_if_unchanged(path, document, dry_run=dry_run):
            return
        account(path, "registries_purged")
        # Named sockets belong to the filename-scoped sweep below. Only
        # the legacy fixed pair lives outside instances_dir(). The bridge
        # and GC may use different names for the same cache directory, but
        # a symlink *entry* pointing to our socket is not ours to remove.
        if path != fixed or socket_path is None:
            return
        fixed_socket = fixed.with_suffix(".sock")
        if socket_path.name != fixed_socket.name:
            return
        try:
            if not socket_path.parent.samefile(fixed_socket.parent):
                return
        except OSError:
            return
        # The preview already established that nothing is bound. Only
        # actual unlink needs a fresh, active probe at the last moment.
        if dry_run or _socket_probe(fixed_socket).nothing_bound:
            reap_file(fixed_socket, "sockets_removed")

    uncertain: list[str] | None = [] if dry_run else None

    def inspect(path: Path) -> None:
        if _load_instance(path, on_stale=reap_stale, preview_uncertain=uncertain) is not None:
            summary["live_instances"] += 1

    def registries() -> set[Path]:
        return {
            path for path in inst_dir.glob("*.json")
            if instance_id is None or _registry_own_id(path) == instance_id
        }

    # Serialize against spawns. A spawn creates ``<id>.log`` + ``<id>.sock``
    # BEFORE it writes ``<id>.json`` (the registry), so without the spawn lock gc
    # could see an in-flight spawn's live socket/log as a registry-less orphan
    # and unlink it mid-spawn -- a live file deleted (#80 review). The lock window
    # is exactly the spawn-and-register interval, so holding it makes the
    # glob/iterdir snapshot unable to straddle a registration. A preview can
    # wait on an existing lock but must not create the directory or lock.
    with _spawn_lock(read_only=dry_run):
        if instance_id is None and fixed.exists():
            inspect(fixed)
        for path in sorted(registries()):
            inspect(path)
        registries_after = registries()
        if dry_run:
            registries_after.difference_update(candidates)
        # Same derivation the loader uses, for the same reason: ``Path.stem``
        # and ``Path.suffix`` read a leading dot run as part of the name, so a
        # legal all-dot id (``...`` -> ``....json`` / ``....sock``) reverse-maps
        # to nothing and its leftovers could never be reaped. One id per
        # filename, derived one way, on both sides of this sweep.
        live_ids = {_registry_own_id(p) for p in registries_after}
        entries = sorted(inst_dir.iterdir()) if inst_dir.is_dir() else ()
        for entry in entries:
            # Never touch the shared spawn lock or any surviving (live) registry.
            if entry.name == ".spawn.lock" or entry.name.endswith(".json"):
                continue
            # A .log/.sock whose registry is gone belongs to a dead/long-gone
            # instance -- the registry was purged (now or earlier) or never
            # existed (and, under the lock, is not a spawn in flight).
            # A ``.last_used`` sidecar is reaped on the same evidence as the
            # ``.log`` beside it: nothing in this tree writes one, but a host
            # running a build that does accumulates them and `gc` is their
            # only reaper (#733 F6).
            suffix = next((s for s in (".log", ".sock", ".last_used")
                           if entry.name.endswith(s)), None)
            if suffix is None:
                continue
            owner = entry.name.removesuffix(suffix)
            if owner in live_ids or (instance_id is not None and owner != instance_id):
                continue
            # A registry-less ``.sock`` is also what an in-flight registration
            # looks like from here: a bridge binds before it writes its registry
            # and one the GUI plugin starts takes no spawn lock, so the lock
            # above cannot order it. Unlinking that name leaves the bridge
            # serving on an unlinked inode, reachable by nobody. So this unlink
            # takes the same evidence as every other one in this module --
            # positive proof that nothing is bound -- and an unknowable answer
            # keeps the file. The earlier form refused only on a positive
            # ``True``, which meant that wherever the kernel cannot be asked it
            # reaped a bridge's own socket, and it also let a WRONG ``False``
            # (a path the listing cannot represent) do the same (#618).
            if suffix == ".sock" and path_has_bound_socket(entry) is not False:
                continue
            reap_file(entry, {".log": "logs_removed",
                              ".sock": "sockets_removed",
                              ".last_used": "last_used_removed"}[suffix])
    if dry_run:
        summary["candidates"] = [str(path) for path in candidates]
        summary["candidate_count"] = len(candidates)
        summary["uncertain_registries"] = uncertain
    return summary


def _resolve_from_project_roots(
    instances: list[BridgeInstance],
) -> BridgeInstance | None:
    """Resolve a unique live bridge associated with the caller's project.

    Associations live in each already-validated instance registry. The registry
    remains authoritative: absent or malformed metadata contributes no match,
    and multiple matches fail closed instead of choosing by ordering or age.
    """
    try:
        current_root = str(project_root())
    except OSError:
        return None

    matches: list[BridgeInstance] = []
    for instance in instances:
        roots = instance.meta.get("project_roots") if isinstance(instance.meta, dict) else None
        if not isinstance(roots, list) or not all(isinstance(root, str) for root in roots):
            continue
        if current_root in roots:
            matches.append(instance)

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise BridgeError(
            f"Multiple Binary Ninja bridge instances are associated with "
            f"{current_root}; pass -i/--instance <id> or set BN_INSTANCE.\n"
            f"Instances:\n{_format_instance_choices(matches)}"
        )
    return None


def _multiple_instances_error(instances: list[BridgeInstance]) -> BridgeError:
    return BridgeError(
        "Multiple Binary Ninja bridge instances are running; pass -i/--instance <id> "
        "or set BN_INSTANCE (single-agent only).\n"
        f"Instances:\n{_format_instance_choices(instances)}"
    )


# Where process facts are read from; a module constant so tests can point it
# at a synthetic tree.
_PROC_ROOT = Path("/proc")


def _agent_cache_dirs_for(instance_id: str, proc: Path | None = None) -> list[Path]:
    """Candidate cache roots from readable same-user process environments.

    Launch argv is neither necessary nor sufficient evidence of a bridge:
    hand-launched scripts need not name ``bn-agent``, and unrelated processes
    can put that name anywhere in their argv. These roots are only candidates
    for *instance_id*; ``_registry_names_live_bridge`` verifies the actual socket.
    """
    found: list[Path] = []
    proc = _PROC_ROOT if proc is None else proc
    try:
        entries = list(proc.iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            environ = entry.joinpath("environ").read_bytes().split(b"\0")
        except OSError:
            continue
        cache_dir: Path = default_cache_home()
        for var in environ:
            if var.startswith(b"BN_CACHE_DIR=") and len(var) > len(b"BN_CACHE_DIR="):
                cache_dir = Path(os.fsdecode(var[len(b"BN_CACHE_DIR="):])).expanduser()
                if not cache_dir.is_absolute():
                    # A relative value is relative to the BRIDGE's cwd, not
                    # ours; unreadable -> no answer rather than a wrong one.
                    try:
                        cache_dir = Path(os.readlink(entry / "cwd")) / cache_dir
                    except OSError:
                        cache_dir = None  # type: ignore[assignment]
                break
        if cache_dir is not None and cache_dir not in found:
            found.append(cache_dir)
    return found


def _registry_names_live_bridge(registry_path: Path, instance_id: str) -> bool | None:
    """Whether the registry's socket serves the live bridge with this identity.

    A live pid or convincing argv cannot prove who bound a socket. Require the
    kernel's peer pid and an identity-checked protocol reply instead. This is a
    bounded, idle probe that takes no target/write lock, so discovery neither
    queues behind analysis nor keeps an otherwise idle bridge alive. A timeout
    or stopped process is unknown (None), not evidence that another bridge
    should be started. Invalid evidence retains ordinary start advice; this
    lookup never deletes files.
    """
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    pid = payload.get("pid")
    raw_socket_path = payload.get("socket_path")
    if not _registry_fields_are_well_formed(
        raw_socket_path, pid, payload.get("instance_id")
    ) or payload.get("instance_id") != instance_id:
        return False
    if not _process_running(pid) or identity_verdict(payload, pid) == "mismatch":
        return False
    instance = BridgeInstance(
        pid=pid,
        socket_path=_record_socket_path(registry_path, raw_socket_path),
        registry_path=registry_path,
        plugin_name=str(payload.get("plugin_name", "bn_agent_bridge")),
        plugin_version=str(payload.get("plugin_version", "0")),
        started_at=payload.get("started_at"),
        meta=payload,
        instance_id=instance_id,
        instance_token=payload.get("instance_token"),
    )
    try:
        _send_request_to_instance(
            instance, "write_gate_status",
            params={"request_id": str(uuid.uuid4())},
            timeout=0.2, connect_retries=1, resolved=True, idle_probe=True,
            require_peer_pid=True,
        )
    except (BridgeError, OSError, ValueError) as exc:
        if isinstance(exc, BridgeUnreachableError) and str(exc).startswith("bridge_stopped:"):
            return None
        if isinstance(exc, TimeoutError) or isinstance(exc.__cause__, TimeoutError):
            return None
        return False
    return True


class _BusyRegistry(NamedTuple):
    cache_root: Path


def _instance_registered_elsewhere(instance_id: str) -> Path | _BusyRegistry | None:
    """The cache root, other than the current one, where *instance_id* is registered.

    BN_CACHE_DIR moves the instance registry along with the database cache, so
    a shell that lost (or never had) the variable cannot see a bridge started
    under it, and the reverse (#996). Candidates are the platform default root
    when BN_CACHE_DIR is set, plus roots read from same-user process environments.
    A candidate counts only when its ``instances/<id>.json`` leads to the live
    bridge's identity-checked socket, regardless of how that bridge was launched.
    A timed-out or stopped candidate is retained as busy/unknown unless a later
    candidate supplies a verified reply.
    """
    try:
        current = cache_home().resolve()
    except OSError:
        return None
    candidates: list[Path] = []
    if os.environ.get("BN_CACHE_DIR"):
        candidates.append(default_cache_home())
    candidates.extend(_agent_cache_dirs_for(instance_id))
    busy = None
    for candidate in candidates:
        try:
            if candidate.resolve() == current:
                continue
            verdict = _registry_names_live_bridge(
                candidate / "instances" / f"{instance_id}.json", instance_id
            )
            if verdict is True:
                return candidate
            if verdict is None:
                busy = _BusyRegistry(candidate)
        except OSError:
            continue
    return busy


def instance_not_found_message(instance_id: str, advice: str) -> str:
    """The "no such instance" refusal, naming the registry that was searched.

    When the id IS registered under another cache root the advice is replaced by
    the one export that reaches it -- never "start one", which would spawn a
    duplicate bridge under the same name (#996).
    """
    searched = instances_dir()
    head = f"No bridge instance found with id: {instance_id} (searched {searched})."
    elsewhere = _instance_registered_elsewhere(instance_id)
    if isinstance(elsewhere, _BusyRegistry):
        return (
            f"{head} Instance {instance_id} may be busy or stopped under {elsewhere.cache_root}: "
            "the registry probe could not verify its identity. "
            "Wait and retry, or resume the bridge if stopped; do not start a duplicate bridge."
        )
    if elsewhere is not None:
        return (
            f"{head} Instance {instance_id} is registered under {elsewhere}: "
            f"export BN_CACHE_DIR={shlex.quote(str(elsewhere))} (BN_CACHE_DIR also moves the "
            "instance registry and sticky session pins)."
        )
    scope = (
        "BN_CACHE_DIR is set, and it scopes the instance registry"
        if os.environ.get("BN_CACHE_DIR")
        else "BN_CACHE_DIR moves the instance registry"
    )
    return (
        f"{head} {advice} ({scope}: a bridge started under a different "
        "BN_CACHE_DIR is only visible with that same value exported.)"
    )


@contextlib.contextmanager
def _spawn_lock(timeout: float | None = SPAWN_LOCK_TIMEOUT, *, read_only: bool = False):
    """Serialize spawns in this registry and yield seconds spent waiting."""
    inst_dir = instances_dir()
    if not read_only:
        ensure_private_dir(inst_dir)
    lock_path = inst_dir / ".spawn.lock"
    try:
        lock_file = open(lock_path, "r" if read_only else "w")
    except FileNotFoundError:
        if not read_only:
            raise
        yield 0.0
        return
    with lock_file:
        if timeout is not None and timeout < 0:
            raise ValueError("spawn lock timeout must be non-negative")
        started = time.monotonic()
        notified = False
        while True:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                waited = time.monotonic() - started
                if not notified and waited >= 2.0:
                    print(
                        f"bn: waiting for another bridge spawn to finish ({waited:.0f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
                    notified = True
                if timeout is None or waited < timeout:
                    time.sleep(0.05 if timeout is None else min(0.05, timeout - waited))
                    # A descheduled contender can wake after the deadline to a
                    # free lock. Only the initial nonblocking attempt is unconditional.
                    waited = time.monotonic() - started
                if timeout is not None and waited >= timeout:
                    raise BridgeError(
                        f"Timed out waiting for the bridge spawn lock after "
                        f"{timeout:g}s; another operation held the lock. "
                        "Retry with an explicit existing -i/--instance."
                    ) from None
        try:
            yield time.monotonic() - started
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _remaining_deadline(deadline: float | None, context: str) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BridgeError(f"Timed out {context}")
    return remaining


def _resolve_spawn_timeout() -> float:
    """Resolve BN_SPAWN_TIMEOUT into a positive number of seconds.

    Starting a bridge is its OWN budget, deliberately separate from the request
    budget. Handing instance selection the resolved request timeout let a child
    that never registers hold an ordinary request for 600s -- or a load/refresh
    for 3600s -- and made BN_SPAWN_TIMEOUT=1 do nothing at all (#694).
    """
    raw_timeout = os.environ.get("BN_SPAWN_TIMEOUT")
    if raw_timeout is None:
        return DEFAULT_SPAWN_TIMEOUT
    try:
        timeout = float(raw_timeout)
    except ValueError:
        raise BridgeError(
            f"BN_SPAWN_TIMEOUT={raw_timeout!r} is not a valid positive "
            "number of seconds"
        ) from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise BridgeError(
            f"BN_SPAWN_TIMEOUT={raw_timeout!r} is not a valid positive "
            "number of seconds"
        )
    return timeout


def _spawn_timeout_within(timeout: float, request_deadline: float | None) -> float:
    """Cap each spawn phase by the same end-to-end request deadline (#694)."""
    remaining = _remaining_deadline(request_deadline, "starting a bridge instance")
    return timeout if remaining is None else min(timeout, remaining)


def _auto_spawn_locked(
    timeout: float = SPAWN_LOCK_TIMEOUT, *, request_deadline: float | None = None
) -> BridgeInstance:
    """Serialize auto-spawn; recheck discovery under the registration budget."""
    lock_timeout = _spawn_timeout_within(min(SPAWN_LOCK_TIMEOUT, timeout), request_deadline)
    with _spawn_lock(timeout=lock_timeout) as lock_wait:
        remaining = _spawn_timeout_within(timeout, request_deadline)
        deadline = time.monotonic() + remaining
        instances = list_instances(timeout=remaining)
        if len(instances) == 1:
            if instances[0].instance_id and _resolve_from_project_roots(instances) is None:
                _note_unassociated_instance(instances[0])
            return instances[0]
        if instances:
            associated = _resolve_from_project_roots(instances)
            if associated is not None:
                # The same selection choose_instance discloses (#1036 item 7).
                _note_associated_instance(associated, len(instances) - 1)
                return associated
            raise _multiple_instances_error(instances)
        return _spawn_instance_unlocked(
            timeout=_spawn_timeout_within(timeout, deadline),
            configured_timeout=timeout,
            lock_wait=lock_wait,
        )


def choose_instance(
    instance_id: str | None = None,
    *,
    auto_start: bool = True,
    spawn_missing_named: bool = False,
    timeout: float | None = None,
) -> BridgeInstance:
    """Pick the bridge a request goes to.

    A lone running instance is used when nothing names one, from any cwd. When
    its registry does not list the caller's project root that is exactly the
    case where a command silently answers from somebody else's bridge, so it
    is disclosed on stderr (#996).
    """
    if instance_id is not None:
        validate_instance_id(instance_id)
    deadline = time.monotonic() + timeout if timeout is not None else None
    instances = list_instances(
        timeout=_remaining_deadline(deadline, "selecting a bridge instance")
    )
    if instance_id is not None:
        for inst in instances:
            if inst.instance_id == instance_id or instance_selector(inst) == instance_id:
                return inst
        if spawn_missing_named:
            return spawn_instance(instance_id, request_deadline=deadline)
        raise BridgeError(instance_not_found_message(
            instance_id,
            f"Start one with: bn session start /path/to/binary {instance_id_option(instance_id)}",
        ))
    if len(instances) == 1:
        if instances[0].instance_id and _resolve_from_project_roots(instances) is None:
            _note_unassociated_instance(instances[0])
        return instances[0]
    if instances:
        associated = _resolve_from_project_roots(instances)
        if associated is not None:
            _note_associated_instance(associated, len(instances) - 1)
            return associated
        raise _multiple_instances_error(instances)
    if auto_start:
        return _auto_spawn_locked(_resolve_spawn_timeout(), request_deadline=deadline)
    raise BridgeError("No running Binary Ninja bridge instances found")




def _instance_identity(instance: BridgeInstance) -> dict[str, Any]:
    token = instance.instance_token
    if not isinstance(token, str) or not token:
        # Refused before any socket is opened: nothing can be dispatched to a
        # record without a token, so it is "never reached" to the lifecycle
        # guard, exactly like the `unreachable` handle.
        raise BridgeUnreachableError(
            f"Bridge instance {instance_selector(instance)!r} has no identity token; "
            "the bridge is stale -- restart it and retry"
        )
    return {
        "instance_id": instance.instance_id,
        "pid": instance.pid,
        "token": token,
    }


def _verify_socket_peer_pid(
    sock: socket.socket, instance: BridgeInstance, *, required: bool = False,
) -> None:
    getter = getattr(sock, "getsockopt", None)
    if not hasattr(socket, "SO_PEERCRED") or not callable(getter):
        if required:
            raise BridgeError("Cannot establish the bridge socket's peer pid")
        return
    try:
        raw = getter(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        peer_pid, _uid, _gid = struct.unpack("3i", raw)
    except (OSError, ValueError, struct.error) as exc:
        if required:
            raise BridgeError("Cannot establish the bridge socket's peer pid") from exc
        return
    if peer_pid != instance.pid:
        raise BridgeError(
            f"Bridge socket peer pid mismatch for instance {instance_selector(instance)!r}: "
            f"registry pid {instance.pid}, socket peer pid {peer_pid}; refusing to send the request"
        )


def _verify_response_identity(
    response: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    actual = response.get("bridge_identity")
    if actual != expected:
        raise BridgeError(
            "Binary Ninja bridge identity mismatch: "
            f"expected {expected!r}, received {actual!r}; "
            "refusing data from a different or stale bridge"
        )


def _set_socket_deadline(sock: socket.socket, deadline: float | None) -> None:
    """Socket timeouts apply per call, not across a whole exchange."""
    if deadline is None:
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("end-to-end request deadline expired")
    sock.settimeout(remaining)


def _send_cancel_request(instance: BridgeInstance, request_id: str) -> bool:
    """Return whether the cancellation request was sent, not whether it took effect."""
    payload = {
        "id": str(uuid.uuid4()),
        "op": "cancel_request",
        "params": {"request_id": request_id},
        "_bridge_identity": _instance_identity(instance),
    }
    encoded = (json.dumps(payload) + "\n").encode("utf-8")
    # Cancellation happens *after* the request deadline. Give the whole
    # best-effort exchange its own short budget, including draining the reply.
    deadline = time.monotonic() + CANCEL_REQUEST_TIMEOUT
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            _set_socket_deadline(sock, deadline)
            sock.connect(str(instance.socket_path))
            _verify_socket_peer_pid(sock, instance)
            _set_socket_deadline(sock, deadline)
            sock.sendall(encoded)
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_WR)
            with contextlib.suppress(OSError):
                while True:
                    _set_socket_deadline(sock, deadline)
                    if not sock.recv(65536):
                        break
        return True
    except (OSError, BridgeError):
        return False


def _send_request_to_instance(
    instance: BridgeInstance,
    op: str,
    *,
    params: dict[str, Any] | None = None,
    target: str | None = None,
    timeout: float | None = None,
    deadline: float | None = None,
    default_timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
    connect_retries: int = 4,
    resolved: bool = False,
    idle_probe: bool = False,
    require_peer_pid: bool = False,
) -> dict[str, Any]:
    # send_request supplies the deadline from before selection, and retains
    # the original timeout for diagnostics. Direct callers start here.
    if not resolved:
        timeout = _resolve_timeout(timeout, default=default_timeout)
    if deadline is None and timeout is not None:
        deadline = time.monotonic() + timeout

    process_state = _process_state(instance.pid)
    if process_state in {"T", "t"}:
        raise BridgeUnreachableError(
            f"bridge_stopped: Binary Ninja bridge instance "
            f"{instance_selector(instance)!r} (pid {instance.pid}) is stopped; "
            f"resume it with `kill -CONT {instance.pid}` or restart the instance"
        )
    if process_state in {"Z", "X", "x"}:
        raise BridgeUnreachableError(
            f"bridge_not_running: Binary Ninja bridge instance "
            f"{instance_selector(instance)!r} (pid {instance.pid}) is in "
            f"process state {process_state}; restart the instance"
        )
    if instance.unreachable:
        # `unreachable` is a promise: this record resolved for lifecycle or
        # diagnostics ONLY (#694) and nothing may be dispatched to it. Enforced here
        # instead of left to connect() failing, because the confinement arm
        # resolves records whose recorded path may well have something listening
        # on it -- a socket outside this user's cache, which is exactly the file
        # discovery refused to trust (#618) -- and `session restart` dispatches
        # `list_targets` to the handle it resolves. The refusal belongs at the
        # one chokepoint every dispatch goes through.
        raise BridgeUnreachableError(
            f"bridge_unreachable: Binary Ninja bridge instance "
            f"{instance_selector(instance)!r} (pid {instance.pid}) resolved for "
            f"diagnostics and lifecycle commands only: its recorded socket is "
            f"either gone or not one this cache can vouch for, so nothing may be dispatched to it "
            f"-- stop it with `bn session stop {positional_selector(instance_selector(instance))}`"
        )
    expected_identity = _instance_identity(instance)
    # #853: `or {}` defaults an ABSENT params (None) and nothing else. A present
    # non-dict used to be silently corrected to {}, so a caller that sent `[]` or
    # `"x"` had its request quietly rewritten instead of refused -- the client
    # half of the contract the bridge now enforces with `invalid_request` (#773).
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        raise BridgeError(
            f"invalid_request: params must be a JSON object, got "
            f"{type(params).__name__}"
        )
    payload: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "op": op,
        "params": params,
        "_bridge_identity": expected_identity,
    }
    if target is not None:
        payload["target"] = target
    # #756: declare a pure liveness/status probe so the bridge counts it as
    # in-flight but does not restart its idle window. Only set when true, so
    # every ordinary request's envelope is byte-for-byte unchanged.
    if idle_probe:
        payload["idle_probe"] = True
    elif _no_wait_requested():
        # #976: refuse instead of queueing behind another writer. Same
        # only-when-true rule as idle_probe; a probe never takes the write gate.
        payload["no_wait"] = True

    encoded = (json.dumps(payload) + "\n").encode("utf-8")

    chunks: list[bytes] = []
    last_error: OSError | None = None
    # Whether any attempt got past connect(): a failure before that point never
    # reached the bridge; one after it is the bridge's own (see
    # BridgeUnreachableError).
    reached = False
    cancel_sent = False
    send_attempted = False
    for attempt in range(connect_retries):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                _set_socket_deadline(sock, deadline)
                sock.connect(str(instance.socket_path))
                reached = True
                if require_peer_pid:
                    _verify_socket_peer_pid(sock, instance, required=True)
                else:
                    _verify_socket_peer_pid(sock, instance)
                _set_socket_deadline(sock, deadline)
                # sendall can transmit a complete JSON value and then time out
                # before its newline. The bridge also accepts JSON at EOF, so
                # delivery is uncertain from the first transmission attempt.
                send_attempted = True
                sock.sendall(encoded)
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_WR)
                # #976: after WRITE_GATE_NOTICE_AFTER of silence, ask once on a
                # side connection whether this request is queued behind another
                # writer and say so on stderr, so a queue is distinguishable
                # from a hang. A timer, not a recv timeout, so this request's
                # own deadline is untouched. A probe (the status question
                # itself included) never asks.
                notice = None
                if not idle_probe:
                    notice = threading.Timer(
                        WRITE_GATE_NOTICE_AFTER,
                        _report_write_gate_wait,
                        args=(instance, str(payload["id"]), op),
                    )
                    notice.daemon = True
                    notice.start()
                try:
                    while True:
                        _set_socket_deadline(sock, deadline)
                        chunk = sock.recv(65536)
                        if not chunk:
                            break
                        chunks.append(chunk)
                finally:
                    if notice is not None:
                        notice.cancel()
            last_error = None
            break
        except OSError as exc:
            last_error = exc
            if isinstance(exc, TimeoutError) and send_attempted:
                cancel_sent = _send_cancel_request(instance, str(payload["id"]))
            if (
                send_attempted
                or exc.errno not in TRANSIENT_SOCKET_ERRNOS
                or attempt == connect_retries - 1
            ):
                break
            delay = 0.05 * (attempt + 1)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    last_error = TimeoutError("end-to-end request deadline expired")
                    break
                if delay >= remaining:
                    time.sleep(remaining)
                    last_error = TimeoutError("end-to-end request deadline expired")
                    break
            time.sleep(delay)

    cancellation = (
        "A cancel request was sent; the operation may keep running until "
        "it checks for cancellation. "
        if cancel_sent else
        "A cancel request could not be sent; the operation may still be running. "
        if send_attempted else
        "The request was not sent. "
    )
    if last_error is not None and chunks:
        # Bytes arrived and then the connection failed: a timeout or reset
        # mid-response. Don't fall through to json.loads on the truncated
        # payload -- that misreports the failure as "invalid JSON".
        raise BridgeError(
            f"Connection to Binary Ninja bridge pid {instance.pid} failed mid-response for op '{op}' "
            f"after {sum(map(len, chunks))} bytes ({type(last_error).__name__}: {last_error})"
            + (f". {cancellation}" if isinstance(last_error, TimeoutError) else "")
        ) from last_error
    if last_error is not None:
        if isinstance(last_error, TimeoutError):
            # `:g` keeps the real value for a sub-second timeout (0.01 -> "0.01s")
            # instead of rounding to "0.0s" (#370.3), while a whole-second value
            # still reads cleanly (30.0 -> "30s").
            timeout_suffix = f" after {timeout:g}s" if timeout is not None else ""
            raise BridgeError(
                f"Timed out waiting for Binary Ninja bridge pid {instance.pid} at {instance.socket_path}"
                f"{timeout_suffix} (op '{op}'). {cancellation}"
                "Raise or disable the limit with "
                "BN_REQUEST_TIMEOUT=<seconds|0> if the operation is intentionally long."
            ) from last_error
        # A failure before connect() ever succeeded (socket gone, nothing
        # accepting) never reached the bridge; one after it -- a reset while
        # sending, a peer that accepted and dropped -- is the bridge's own.
        contact_error = BridgeError if reached else BridgeUnreachableError
        raise contact_error(
            f"Failed to contact Binary Ninja bridge pid {instance.pid} at {instance.socket_path}: {last_error}"
        ) from last_error

    if not chunks:
        raise _empty_response_error(instance, op)
    raw = b"".join(chunks)
    try:
        response = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise BridgeError(
            f"Binary Ninja bridge returned a non-UTF-8 response for op '{op}' "
            f"(instance {instance_selector(instance)}, pid {instance.pid})"
        ) from exc
    except json.JSONDecodeError as exc:
        raise _unparseable_response_error(instance, op, len(raw), exc) from exc

    if not isinstance(response, dict):
        raise BridgeError(
            f"Binary Ninja bridge returned a malformed response for op '{op}' "
            f"(instance {instance_selector(instance)}, pid {instance.pid})"
        )

    _verify_response_identity(response, expected_identity)
    if response.get("ok"):
        if "result" not in response:
            raise BridgeError(
                f"Binary Ninja bridge replied ok without a result field for op '{op}' "
                f"(instance {instance_selector(instance)}, pid {instance.pid}); "
                "the bridge may be stale -- restart it"
            )
        return response

    error = response.get("error") or "Unknown Binary Ninja bridge error"
    raise BridgeError(
        str(error),
        status=response.get("status"),
        requested=response.get("requested"),
        observed=response.get("observed"),
    )


def _normalize_target(row: Any) -> None:
    # An older bridge can advertise `2` for a file named `2`. The new CLI
    # rejects that spelling even while the old bridge is still running. Use
    # the bridge's own qualified fallback, never another filename guess.
    if isinstance(row, dict) and row.get("target_id") and target_hint.is_bare_view_id(row.get("selector")):
        row["selector"] = row["target_id"]


def _normalize_target_list(rows: Any) -> None:
    if isinstance(rows, list):
        for row in rows:
            _normalize_target(row)


def _normalize_load_targets(result: Any) -> None:
    if isinstance(result, dict):
        _normalize_target(result.get("target"))
        _normalize_target_list(result.get("targets"))


def unwrap_result(response: Any, op: str) -> Any:
    """The `result` an ok reply must carry.

    A reply of `{"ok": true}` with no `result` key is the same version-skew class
    as a malformed result, and `response["result"]` raised a bare `KeyError` out
    of `main()`, which catches only :class:`BridgeError`, for exit 1 and a
    traceback on every output format. The documented code for a response this
    CLI cannot read is 2.

    Stated precisely, because the earlier wording implied more than it should:
    the production transport already refuses this shape (`_send_request_to_instance`
    above raises :class:`BridgeError` for an ok reply with no `result`), so
    through that path the `KeyError` was unreachable. This is the caller-side
    half of the same guarantee, and it is not redundant -- it is what makes the
    guarantee a property of this package rather than of one caller's transport,
    which is why it lives HERE, beside that check, rather than in `cli.py`: ten
    shipped sites in `commands/admin.py` and `commands/misc.py` sat outside the rule while it
    was CLI-private -- one of them, `target list`, raising the documented
    `KeyError` and another diagnosing a valid selector as unknown off a missing
    envelope. Every place that reads a `result` off a reply goes through here:
    `cli.py`, `commands/admin.py` and `commands/misc.py` are swept
    by `test_no_bridge_reply_is_indexed_for_its_result_outside_the_unwrap_helper`.
    """
    if not isinstance(response, dict) or "result" not in response:
        raise BridgeError(
            f"the bridge reply to {op!r} carries no `result` -- the response was "
            f"malformed or newer than this CLI, so the outcome could not be "
            f"determined. Compare the bridge and CLI builds with `bn doctor`."
        )
    result = response["result"]
    if op == "list_exports":
        # Older bridges count symbol records. Neither a page nor a scalar
        # count lets the CLI reconstruct the number of unique definitions.
        collapsed = result.get("duplicates_collapsed") if isinstance(result, dict) else None
        if type(collapsed) is not int or collapsed < 0:
            raise BridgeError(
                "Cannot verify unique exports: the bridge returned no valid "
                "`duplicates_collapsed` count. Restart the bridge with "
                "`bn session restart <instance>` or restart Binary Ninja for the GUI."
            )
    # Normalize only known target slots, before rendering text, JSON or
    # recovery commands (#1115). Never rewrite arbitrary data from py exec.
    if op == "list_targets":
        _normalize_target_list(result)
    elif op == "target_info":
        _normalize_target(result)
    elif op in {"load_binary", "project_load", "refresh", "doctor"}:
        _normalize_load_targets(result)
    elif op in {"project_info", "project_open"} and isinstance(result, dict):
        _normalize_target_list(result.get("open_targets"))
    elif op == "load_status" and isinstance(result, dict):
        job = result.get("job")
        if isinstance(job, dict):
            _normalize_load_targets(job.get("result"))
        items = result.get("items")
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    _normalize_load_targets(item.get("result"))
    return result


def implicit_target_selector(response: Any, *, headline: str | None = None) -> str:
    """Pin the sole listed view; never substitute the volatile GUI focus."""
    # Imported here because formatters itself uses BridgeError.
    from .formatters import _render_target_choices
    from .target_hint import SELECT_HINT_LINE

    targets = unwrap_result(response, "list_targets")
    if not isinstance(targets, list):
        raise BridgeError(
            "malformed bridge reply to list_targets (no target list); the "
            "bridge may be stale -- restart it or pass an explicit --target"
        )
    if not targets:
        raise BridgeError(
            "No BinaryView targets are open" + pending_load_hint(response.get("pending_loads"))
        )
    if len(targets) > 1:
        raise MultiTargetError(
            "\n".join([
                headline or "This command requires --target when multiple targets are open.",
                SELECT_HINT_LINE,
                _render_target_choices(targets),
            ])
        )
    row = targets[0]
    target_id = row.get("target_id") if isinstance(row, dict) else None
    if not target_id:
        raise BridgeError(
            "bridge listed the open target without a target_id; pass an "
            "explicit --target"
        )
    return str(target_id)


def _find_bn_agent() -> list[str]:
    """Return the command to invoke bn-agent."""
    # Prefer the bn-agent script in the same directory as sys.executable
    exe_dir = Path(sys.executable).parent
    bn_agent = exe_dir / "bn-agent"
    if bn_agent.exists():
        return [str(bn_agent)]
    return [sys.executable, "-m", "bn.headless"]


def _log_tail(log_path: Path, lines: int = 20, *, start: int = 0) -> str:
    """Return the last *lines* of the spawn log, formatted for an error message.

    *start* is a byte offset: when the log was APPENDED to rather than
    truncated (see ``_spawn_instance_unlocked``), only the bytes this spawn
    produced may be quoted, or the error attributes the previous bridge's
    output to the child that just failed.
    """
    try:
        with log_path.open("rb") as stream:
            if start:
                stream.seek(start)
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    tail = [line for line in text.splitlines() if line.strip()][-lines:]
    if not tail:
        return ""
    return f"\nLast output from {log_path}:\n" + "\n".join(f"  {line}" for line in tail)


def _spawn_log_hint(log_path: Path, start: int, message: str, *, tail: bool = False) -> str:
    """Point only at new child output. Leave a breadcrumb for a silent child."""
    try:
        if log_path.stat().st_size > start:
            if tail and (output := _log_tail(log_path, start=start)):
                return output
            return f" Check {log_path}."
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"\n[bn-cli] {message}\n")
    except OSError:
        pass
    return ""


def _reap_child(proc: subprocess.Popen) -> None:
    """Terminate a spawned child that won't be used, escalating to SIGKILL."""
    proc.terminate()
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)


def reap_if_exited(pid: int) -> bool:
    """Best-effort, NEVER-BLOCKING reap of *pid* if it has already exited (#1096
    A2).

    `spawn_instance` hands back a `BridgeInstance`, not the `Popen` it created:
    once that `Popen` object is garbage collected, nothing in this process ever
    calls `wait()`/`waitpid()` on the child again. A bridge that then exits
    (a crash, or this process's own cleanup-path shutdown) stays a zombie for
    as long as the CLI keeps running -- it is reparented to init and reaped
    only once the CLI itself exits. `os.waitpid(pid, os.WNOHANG)` is correct
    here without the `Popen` object: a child's PPID is unaffected by
    `start_new_session=True` (that only detaches the controlling terminal and
    makes it its own session leader), so this process is still its real
    parent and the only one allowed to reap it.

    `WNOHANG` never blocks: a still-running bridge returns `(0, 0)` and is
    left exactly as it was (no signal, no wait) -- the live, possibly
    detached, case this must never disturb. Returns whether *pid* was reaped;
    `False` covers both "still running" and "not our child" (already reaped,
    or never spawned by this process), the latter via `ChildProcessError`,
    which every platform this ships on raises instead of blocking or hanging.
    """
    try:
        reaped_pid, _status = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False
    return reaped_pid == pid


def spawn_instance(
    instance_id: str | None = None,
    *,
    timeout: float | None = None,
    poll_interval: float = 0.2,
    env: Mapping[str, str] | None = None,
    request_deadline: float | None = None,
) -> BridgeInstance:
    """Give the lock and registration separate budgets within any request deadline.

    *env* is the child's complete environment; ``None`` means this process's
    own, which is what every spawn but `session restart` wants (#1076).
    """
    if timeout is None:
        timeout = _resolve_spawn_timeout()
    if instance_id is not None and instance_id != "default":
        validate_instance_id(instance_id)
    with _spawn_lock(timeout=_spawn_timeout_within(timeout, request_deadline)) as lock_wait:
        return _spawn_instance_unlocked(
            instance_id,
            timeout=_spawn_timeout_within(timeout, request_deadline),
            configured_timeout=timeout,
            lock_wait=lock_wait,
            poll_interval=poll_interval,
            env=env,
        )


class _SpawnWaitSignalled(SystemExit):
    """SIGTERM/SIGHUP that arrived while a spawned child was awaiting registration.

    A SystemExit, so no `except Exception` on the way out swallows it, carrying
    the shell's 128+N status should re-delivering the signal not end the process.
    """

    def __init__(self, signum: int):
        super().__init__(128 + signum)
        self.signum = signum


class _SignalUnwind:
    """Turn SIGTERM/SIGHUP into an exception for the registration wait (#916).

    Python's default action for both signals ends the process without running a
    single `finally`, so a harness timeout or a closed terminal arriving while
    the CLI waited for its child to register skipped the reap and left that
    child running in its own session. For the length of the wait the signal
    raises instead, the owner reaps the child, and `restore()` puts the default
    disposition back and re-delivers the signal so the CLI still dies of it.

    Signals still at SIG_DFL are taken over, and so is a leftover of an earlier
    spawn's own handler (below); a host that installed its own handler (or a
    `nohup` SIG_IGN) keeps it. Off the main thread nothing is taken over, since
    Python lets only the main thread install a handler. The handlers go
    in before the child is started and only RECORD a signal until `arm()`, the
    first statement after Popen inside the owner's try (it raises at once for a
    signal recorded meanwhile); from `defer()`, where the reap begins, they
    record again, so a signal cannot cut the reap short. The first one caught
    is the one re-delivered.

    A handler that fires once its owner's frame is no longer running -- left
    installed because a KeyboardInterrupt unwound the owner before `restore()`
    ran, which a host that catches it (a REPL) survives --
    restores the dispositions and re-delivers, so such a host still dies of its
    SIGTERM/SIGHUP instead of silently ignoring it. The next spawn in that host
    ADOPTS such a leftover rather than reading it as the host's own handler:
    left in place it would re-deliver a signal from that spawn's wait at once,
    killing the host before the new child is reaped (#992). A leftover that had
    already recorded a signal it never re-delivered is not adopted but
    restored, which delivers that signal before anything is spawned: the host
    dies of it, as the leftover would have made it on the next signal.
    """

    _SIGNALS = (signal.SIGTERM, signal.SIGHUP)

    def __init__(self) -> None:
        self._owner: Any = sys._getframe(1)
        self._previous: dict[int, Any] = {}
        self._caught: int | None = None
        # Installed RECORDING: until `arm()` there is no owned child for an
        # exception to be unwound to, so a signal is only noted.
        self._deferred = True
        if threading.current_thread() is not threading.main_thread():
            return
        for signum in self._SIGNALS:
            try:
                current = signal.getsignal(signum)
                stale = self._stale_unwind(current)
                if stale is not None and stale._caught is not None:
                    # Ends the process under the SIG_DFL it puts back; if the
                    # signal is blocked, the disposition is now SIG_DFL anyway.
                    stale.restore()
                    current = signal.getsignal(signum)
                    stale = None
                if stale is not None:
                    # The leftover only ever replaced SIG_DFL, which is the
                    # disposition to restore; dropping its entry keeps it from
                    # undoing this install should it ever run `restore()`.
                    signal.signal(signum, self._handle)
                    self._previous[signum] = stale._previous.pop(signum, signal.SIG_DFL)
                elif current is signal.SIG_DFL:
                    self._previous[signum] = signal.signal(signum, self._handle)
            except (ValueError, OSError):
                continue

    def _stale_unwind(self, handler: Any) -> _SignalUnwind | None:
        """The `_SignalUnwind` whose `_handle` *handler* is, if its owner is gone."""
        unwind = getattr(handler, "__self__", None)
        if not isinstance(unwind, _SignalUnwind) or unwind is self:
            return None
        if getattr(handler, "__func__", None) is not _SignalUnwind._handle:
            return None
        return None if unwind._owner_running(self._owner) else unwind

    def _owner_running(self, frame: Any) -> bool:
        while frame is not None:
            if frame is self._owner:
                return True
            frame = frame.f_back
        return False

    def _handle(self, signum: int, frame: Any) -> None:
        first = self._caught is None
        if first:
            self._caught = signum
        if not self._owner_running(frame):
            self.restore()
        elif first and not self._deferred:
            raise _SpawnWaitSignalled(signum)

    def arm(self) -> None:
        """Raise from here on; first, for a signal recorded before arming."""
        self._deferred = False
        if self._caught is not None:
            raise _SpawnWaitSignalled(self._caught)

    def defer(self) -> None:
        self._deferred = True

    def restore(self) -> None:
        for signum, previous in self._previous.items():
            signal.signal(signum, previous)
        self._previous.clear()
        self._owner = None
        if self._caught is not None:
            os.kill(os.getpid(), self._caught)


def _spawn_instance_unlocked(
    instance_id: str | None = None,
    *,
    timeout: float = DEFAULT_SPAWN_TIMEOUT,
    configured_timeout: float | None = None,
    lock_wait: float = 0.0,
    poll_interval: float = 0.2,
    env: Mapping[str, str] | None = None,
) -> BridgeInstance:
    """Spawn-and-register core. MUST run under _spawn_lock()."""
    deadline = time.monotonic() + timeout
    # Collision detection MUST see unreachable records too (#694): a socket-less
    # registry is hidden from normal discovery, but its process can still be
    # alive -- spawning a second bridge under that same id would bind its socket
    # path, overwrite its registry, and orphan the live process with no record
    # left to stop it.
    existing = list_instances(
        timeout=_remaining_deadline(deadline, "checking existing bridge instances"),
        include_unreachable=True,
    )
    if instance_id is None:
        existing_selectors = {instance_selector(inst) for inst in existing}
        while True:
            candidate = secrets.token_hex(4)
            if candidate not in existing_selectors:
                instance_id = candidate
                break
    elif instance_id == "default":
        raise BridgeError("Instance id 'default' is reserved for the fixed GUI bridge")
    elif any(inst.instance_id == instance_id or instance_selector(inst) == instance_id for inst in existing):
        raise BridgeError(f"Bridge instance already exists with id: {instance_id}")

    inst_dir = ensure_private_dir(instances_dir())

    log_path = inst_dir / f"{instance_id}.log"
    reg_path = bridge_registry_path(instance_id)
    # A registry file still on disk after the collision pass above is one
    # discovery refused without being able to prove it litter: an unparseable
    # document, a field whose type rules it out, or a record this loader keeps
    # on purpose because deleting it could cost a live bridge its only handle.
    # Every one of those is also invisible to that pass, and the bridge that
    # wrote it may be listening right now (the child then refuses to displace
    # its socket and exits). So truncating `<id>.log` here would destroy that
    # process's only recorded output on evidence that says nothing about whether
    # the id is free: append instead, and bound the diagnostic tail to what THIS
    # child wrote so the error never quotes the previous bridge's lines as its
    # own (#618).
    keep_log = reg_path.exists()
    log_start = 0
    # Nothing in this code removes a record it refuses, so the append above can
    # otherwise repeat with no statement of why the spawn keeps failing. Say what
    # is actually known -- a registry file under this id that discovery did not
    # resolve to a running bridge -- and NOT why, because this arm cannot tell an
    # uninterpretable document from a record deliberately refused and kept
    # (an unconfined socket with an alive owner that proves no identity parses
    # perfectly). "Remove it" is not the advice either: in this state the record
    # is hidden from `session list`, so the operator cannot check it through the
    # CLI, and removing a LIVE bridge's record leaves `instance gc` free to
    # unlink that bridge's socket.
    leftover_note = (
        f" A registry file for {instance_id!r} is already on disk at {reg_path} "
        f"and discovery did not resolve it to a running bridge, so this log was "
        f"appended to rather than replaced. It is kept deliberately: it may "
        f"belong to a bridge that is still running under this id. Inspect that "
        f"file (and the pid and socket it names) before removing it -- removing "
        f"it while that bridge is alive lets `bn instance gc` unlink its socket."
        if keep_log
        else ""
    )
    if keep_log:
        with contextlib.suppress(OSError):
            log_start = log_path.stat().st_size
    log_file = open(log_path, "a" if keep_log else "w")  # noqa: SIM115

    # Attached, never `--instance-id <id>`: an id starting with `-` would be
    # read by bn-agent's parser as the next option (#1033 item 4).
    cmd = _find_bn_agent() + [f"--instance-id={instance_id}"]
    # From the Popen below this call OWNS the child until it hands back the
    # instance that child registered. Every other exit -- a refused registry, an
    # early exit, the registration timeout, but ALSO an exception escaping the
    # poll loop (a failing registry read, a KeyboardInterrupt, or SIGTERM/SIGHUP
    # raised by `_SignalUnwind`) -- must reap it. The child runs in its own session, so
    # nothing else will: an exit that bypassed the reap left a live bridge that
    # never registered and that no `instance list/find/gc` or `session stop`
    # could see (#916). The child we hold is the thing reaped, never a pid read
    # from a registry, and no discovery file is unlinked here.
    #
    # The signal handlers go in BEFORE Popen, recording only, and the owner's
    # try starts before Popen too, so every exit from Popen on -- a signal while
    # the child starts, a KeyboardInterrupt at the log close -- reaps whatever
    # child exists and restores the dispositions. What still escapes: SIGKILL,
    # which runs no code at all; SIGTERM/SIGHUP when this runs off the main
    # thread or the process already had its own disposition for them, since
    # those are left exactly as they were; and a KeyboardInterrupt raised inside
    # the cleanup below before `_reap_child` runs, which leaves the child
    # running. Handlers that any KeyboardInterrupt leaves installed (there, or
    # mid-install) hand the next SIGTERM/SIGHUP to the default action rather
    # than swallowing it, and the next spawn takes them over as its own -- or,
    # when one had recorded a signal, delivers that signal first (#992); see
    # `_SignalUnwind`.
    unwind = _SignalUnwind()
    proc: subprocess.Popen | None = None
    owned = True
    try:
        try:
            proc = subprocess.Popen(
                cmd,
                start_new_session=True,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env={**(os.environ if env is None else env), "PYTHONDONTWRITEBYTECODE": "1"},
            )
        finally:
            # The child inherits the fd across a successful Popen; close the
            # parent's copy either way. Without this the write handle on a failed
            # spawn lives exactly as long as the traceback that holds the frame
            # owning it: the measured window is the exception propagating out of
            # here, but anything that keeps that traceback alive -- a stored
            # exception, a debugger, a caller that formats it later -- keeps the
            # fd alive with it (#618).
            log_file.close()
        # A signal held since before Popen raises here, inside the try.
        unwind.arm()
        while time.monotonic() < deadline:
            if reg_path.exists():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                # include_unreachable so a registry that exists under this id is SEEN
                # (and reported as an ownership collision below) rather than silently
                # skipped until the spawn deadline expires (#694).
                inst = _load_instance(
                    reg_path,
                    socket_timeout=min(0.2, remaining),
                    include_unreachable=True,
                )
                if inst is not None:
                    # Verify the registered process is the child WE spawned. A
                    # different live pid means a stale registry slipped past the
                    # liveness purge or another process raced us under this id;
                    # reap our orphan rather than return someone else's bridge (#92).
                    if inst.pid != proc.pid:
                        raise BridgeError(
                            f"Bridge instance id {instance_id!r} is already owned by "
                            f"another process (pid {inst.pid}); refusing to return a "
                            "bridge this call did not start."
                        )
                    owned = False
                    return inst
            exit_code = proc.poll()
            if exit_code is not None:
                message = (
                    f"Auto-started bn-agent (pid {proc.pid}, instance {instance_id}) "
                    f"exited with code {exit_code} before registering."
                )
                hint = _spawn_log_hint(log_path, log_start, message, tail=True)
                raise BridgeError(f"{message}{leftover_note}{hint}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_interval, remaining))
    finally:
        # No signal may cut the reap short: from here one is only recorded.
        # Python runs a pending handler on entry to defer() itself, before the
        # flag is set, so that one can still raise here; it is already
        # recorded, and restore() re-delivers it once the child is reaped.
        try:
            unwind.defer()
        except _SpawnWaitSignalled:
            pass
        # An exited child was already collected by poll(); only a live one needs
        # the terminate/kill escalation. The original failure keeps propagating.
        try:
            if owned and proc is not None and proc.poll() is None:
                _reap_child(proc)
        finally:
            # Re-delivers a caught SIGTERM/SIGHUP, now that the child is reaped.
            unwind.restore()

    # Only a registration timeout falls through. Read the log AFTER the reap:
    # a child may flush its only diagnostic while handling SIGTERM.
    budget = timeout if configured_timeout is None else configured_timeout
    message = (
        f"Auto-started bn-agent (pid {proc.pid}, instance {instance_id}) "
        f"did not register within {timeout:g}s (BN_SPAWN_TIMEOUT={budget:g}s; "
        f"waited {lock_wait:.2f}s for the bridge spawn lock) and was terminated. "
        "Retry the same command; set BN_SPAWN_TIMEOUT=<seconds> for more startup time."
    )
    if timeout < budget:
        message += (
            " Discovery and the end-to-end request deadline also limit registration "
            "time; if the request expires first, increase BN_REQUEST_TIMEOUT instead."
        )
    hint = _spawn_log_hint(log_path, log_start, message)
    raise BridgeError(f"{message}{hint}{leftover_note}")


def wait_for_teardown(
    instance: BridgeInstance,
    *,
    timeout: float = 5.0,
    poll_interval: float = 0.05,
) -> bool:
    """Block until *instance* has fully torn down, or *timeout* elapses.

    `bn session stop` used to return as soon as the shutdown ACK (or a SIGTERM)
    was delivered, before the socket/registry were unlinked and the process
    exited -- so `stop X && start X` could race the dying instance and fail as a
    duplicate (#92 Problem B). Convergence here means the bridge process is gone
    AND the registry no longer resolves (`_load_instance` returns None, which
    also sweeps a stale registry+socket left by a hard kill). A pid that outlives
    the bridge because an unrelated process reused it counts as gone: identity,
    not the bare number, decides (#694). Returns True on convergence.
    """
    deadline = time.monotonic() + timeout
    while True:
        gone = (
            not bridge_process_alive(instance)
            # include_unreachable: convergence means the registry FILE is gone,
            # not merely hidden from normal discovery (#694).
            and _load_instance(instance.registry_path, include_unreachable=True)
            is None
        )
        if gone:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_interval)


def send_request(
    op: str,
    *,
    params: dict[str, Any] | None = None,
    target: str | None = None,
    timeout: float | None = None,
    default_timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
    connect_retries: int = 4,
    instance_id: str | None = None,
    spawn_missing_named: bool = False,
    resolved: bool = False,
    idle_probe: bool = False,
) -> dict[str, Any]:
    # Validate/resolve the timeout BEFORE choosing an instance: choose_instance()
    # auto-spawns a headless bridge when none is running, so a bad
    # BN_REQUEST_TIMEOUT must fail here -- not after a stray random instance has
    # already been spawned into the cache (#255 review).
    # default_timeout lets a long one-time op (load/refresh) raise the no-env
    # default without overriding an explicit BN_REQUEST_TIMEOUT (#321).
    #
    # `resolved=True` means the caller already applied BN_REQUEST_TIMEOUT once and
    # `timeout` is the *remaining* slice of that single end-to-end budget.
    # Re-resolving it -- here, in choose_instance's share, or in
    # _send_request_to_instance -- would hand every call a fresh copy of the full
    # env value, so the request could run for a multiple of its declared budget
    # and the child bridge's cancellation would be scheduled off the wrong number.
    if not resolved:
        timeout = _resolve_timeout(timeout, default=default_timeout)
    deadline = time.monotonic() + timeout if timeout is not None else None
    instance = choose_instance(
        instance_id,
        # Load and project open/init opt into creating a bridge. Untargeted
        # Python also works on an empty bridge, but must not create a missing
        # named instance: a typo could run the script in the wrong process.
        auto_start=spawn_missing_named or op == "py_exec_untargeted",
        spawn_missing_named=spawn_missing_named,
        timeout=timeout,
    )
    if deadline is not None and time.monotonic() >= deadline:
        raise BridgeError(
            f"Timed out selecting a bridge instance for op {op!r}; "
            "the end-to-end request deadline expired before connecting"
        )
    # Only positive feature evidence permits a bare refresh to skip the legacy
    # CLI count refusal. Use the selected registry, not a separate probe or
    # second choose_instance call: both preflight and act must name this bridge.
    capabilities = (
        instance.meta.get("capabilities") if op == "refresh" and target is None else None
    )
    if op == "refresh" and target is None and not (
        isinstance(capabilities, dict)
        and capabilities.get("refresh_target_gate") is True
    ):
        listed = _send_request_to_instance(
            instance,
            "list_targets",
            params={},
            target=None,
            timeout=timeout,
            deadline=deadline,
            default_timeout=default_timeout,
            connect_retries=connect_retries,
            resolved=True,
            idle_probe=idle_probe,
        )
        target = implicit_target_selector(listed)
        if deadline is not None and time.monotonic() >= deadline:
            raise BridgeError(
                "Timed out resolving a legacy bridge target for refresh; "
                "the end-to-end request deadline expired before refresh"
            )
    response = _send_request_to_instance(
        instance,
        op,
        params=params,
        target=target,
        timeout=timeout,
        deadline=deadline,
        default_timeout=default_timeout,
        connect_retries=connect_retries,
        resolved=True,
        idle_probe=idle_probe,
    )
    # Which bridge answered, for the caller to disclose (#996): a lone running
    # instance is picked from any cwd, and nothing in a bridge's own result
    # names the instance it is.
    if isinstance(response, dict):
        response.setdefault("instance", instance_selector(instance))
    return response


_unassociated_noted: set[str] = set()


def _note_unassociated_instance(instance: BridgeInstance) -> None:
    """Say on stderr, once per process, that a lone bridge was used implicitly.

    Nothing named it and its registry does not list the caller's project root,
    so it may be another agent's bridge (#996).
    """
    selector = instance_selector(instance)
    if selector in _unassociated_noted:
        return
    _unassociated_noted.add(selector)
    try:
        root = str(project_root())
    except OSError:
        root = "this directory"
    print(
        f"note: using the only running instance {selector} (not associated with "
        f"{root}); pass {instance_option(selector)} to make that explicit",
        file=sys.stderr,
    )


def _note_associated_instance(instance: BridgeInstance, others: int) -> None:
    """Say on stderr, once per process, that the project association picked a
    bridge while others run (#1036 item 7): a shell that lost its
    `BN_INSTANCE` otherwise routes silently, and nothing in a result names
    which of several bridges answered."""
    selector = instance_selector(instance)
    if selector in _associated_noted:
        return
    _associated_noted.add(selector)
    try:
        root = str(project_root())
    except OSError:
        root = "this directory"
    noun = "instance is" if others == 1 else "instances are"
    print(
        f"note: using instance {selector}, associated with {root}; {others} other "
        f"{noun} running. Pass {instance_option(selector)} to make that explicit",
        file=sys.stderr,
    )


_associated_noted: set[str] = set()
