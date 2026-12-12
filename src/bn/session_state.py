from __future__ import annotations

try:
    import fcntl
except ImportError as exc:  # pragma: no cover - non-POSIX platforms only
    # #824 entry gate: the sticky-pin write serializes on an flock, so this
    # module cannot import on a platform without fcntl. Name the real constraint
    # instead of leaking `No module named 'fcntl'` out of `import bn.cli`.
    raise RuntimeError(
        "bn is POSIX-only: the sticky-pin store serializes on fcntl file locks "
        "and there is no Windows implementation. Run it under Linux or macOS."
    ) from exc
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .paths import ensure_private_dir, project_root, session_state_path, sessions_dir

KEYS = ("instance_id", "target")
STICKY_INSTANCE_ADVICE = (
    "Pass -i <instance> (see `bn session list`), or, if no one else uses this "
    "project root, clear it with `bn instance clear`."
)


def read() -> dict[str, Any]:
    """Return the current session state, or empty dict on missing/malformed."""
    path = session_state_path()
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


@contextmanager
def _locked_state() -> Iterator[dict[str, Any]]:
    """Read, edit and atomically publish the project pins under one lock."""
    ensure_private_dir(sessions_dir())
    lock_path = session_state_path().with_suffix(".lock")
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        state = read()
        yield state
        state["project_root"] = str(project_root())
        _atomic_write(state)


def pin_instance(selector: str) -> str | None:
    """Pin a bridge and return the target pin discarded by a switch, if any."""
    with _locked_state() as state:
        previous = state.get("instance_id")
        state["instance_id"] = selector
        # A selector on another bridge may name an unrelated target. A first
        # instance pin or a re-pin of the same bridge is not a switch.
        if previous is not None and previous != selector:
            return state.pop("target", None)
    return None


def update(**fields: Any) -> dict[str, Any]:
    """Merge fields into the project pins. ``None`` removes a key."""
    with _locked_state() as state:
        for key, value in fields.items():
            if value is None:
                state.pop(key, None)
            else:
                state[key] = value
    return state


def _atomic_write(state: dict[str, Any]) -> None:
    path = session_state_path()
    ensure_private_dir(sessions_dir())
    # tempfile.mkstemp opens with mode 0o600 (never widened by umask, which can
    # only clear bits), so the sticky-pin file lands owner-only regardless of the
    # ambient umask; the atomic replace preserves that mode (#612).
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(state, fh)
            # close() flushes to the OS, not to the disk: a crash between the
            # rename and writeback can leave the pin pointing at a truncated or
            # empty file -- and the pin is the one piece of state a fresh process
            # trusts without re-deriving it, so a torn write is a wrong target
            # rather than a missing one (#824).
            fh.flush()
            os.fsync(fh.fileno())
        Path(tmp).replace(path)
        _fsync_dir(path.parent)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise


def _fsync_dir(path: Path) -> None:
    """Best-effort fsync of *path* so the rename above survives a crash.

    A directory cannot be opened on every platform, and the rename is already
    atomic within the filesystem: an ``OSError`` here is ignored rather than
    turned into a failed pin write.
    """
    try:
        dir_fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)
