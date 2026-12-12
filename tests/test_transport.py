from __future__ import annotations

import contextlib
import errno
import json
import os
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import refuse_silent_skip

from bn.paths import bridge_registry_path, instances_dir
from bn.transport import (
    BridgeError,
    choose_instance,
    gc_instances,
    list_instances,
    send_request,
    spawn_instance,
    validate_instance_id,
    wait_for_teardown,
)


def test_choose_instance_multiple_with_no_selector_errors_before_target(monkeypatch):
    # #368 facet 2: with several live instances and NO selector or project
    # association, resolution must surface workspace ambiguity before target
    # resolution runs.
    import types
    import bn.transport as t
    insts = [types.SimpleNamespace(instance_id="aa11", pid=11, socket_path="/s/aa11", started_at=None),
             types.SimpleNamespace(instance_id="bb22", pid=22, socket_path="/s/bb22", started_at=None)]
    monkeypatch.setattr(t, "list_instances", lambda **kwargs: insts)
    monkeypatch.setattr(t, "_resolve_from_project_roots", lambda instances: None)
    with pytest.raises(BridgeError) as exc:
        choose_instance(auto_start=False)
    assert "Multiple" in str(exc.value) and "instance" in str(exc.value).lower()


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        raw = self.rfile.readline()
        if not raw:
            return
        payload = json.loads(raw.decode("utf-8"))
        self.server.requests.append(payload)
        response = {
            "ok": True,
            "result": {
                "op": payload["op"],
                "target": payload.get("target"),
                "params": payload.get("params"),
            },
            "bridge_identity": getattr(
                self.server, "bridge_identity", payload.get("_bridge_identity")
            ),
        }
        self.wfile.write(json.dumps(response).encode("utf-8"))


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    def __init__(self, *args, **kwargs):
        self.requests = []
        self.bridge_identity = None
        super().__init__(*args, **kwargs)

    def server_close(self):
        # Closing an AF_UNIX socket does not remove its filesystem pathname;
        # unlink it so tests never leave stale *.sock files behind (#563).
        super().server_close()
        Path(self.server_address).unlink(missing_ok=True)


# `BaseServer.serve_forever` sleeps in a `selectors` poll of this length, and
# `shutdown()` blocks until the loop next wakes. The stdlib default of 0.5s put
# a hard 0.5s floor under each of the 26 server-backed tests in this module
# (measured: 14.2s module wall time at the default). 10ms is far below the work
# each test does, so it costs nothing measurable and shutdown is prompt.
_SERVE_POLL_SECONDS = 0.01

# `path_has_bound_socket` answers None when ANOTHER row in `/proc/net/unix`
# shares the basename it was asked about and that row's own recorded path has
# since vanished -- its documented "that row might BE the one you asked about"
# rule. Parallel pytest workers binding one literal name are exactly that
# shape, so the evidence probes below bind under a name unique to this process.
# What they pin is the DIRECTORY component (a space, a symlink, a newline);
# the basename is incidental to every one of them.
#
# Kept SHORTER than the literal it replaced: these paths carry a deliberately
# awkward directory (a space, an embedded newline) under an xdist worker's
# already-long tmp root, and `sockaddr_un` has 108 bytes for the lot.
_PROBE_SOCK = f"s{os.getpid():x}.sock"


def test_send_request_uses_registry_and_socket(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    pid = os.getpid()
    socket_path = tmp_path / "bn-test.sock"
    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    server = _Server(str(socket_path), _Handler)
    token = "test-instance-token"
    server.bridge_identity = {
        "instance_id": None,
        "pid": pid,
        "token": token,
    }
    thread = threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True)
    thread.start()

    registry_path.write_text(
        json.dumps(
            {
                "pid": pid,
                "socket_path": str(socket_path),
                "plugin_name": "bn_agent_bridge",
                "plugin_version": "0.1.0",
                "instance_token": token,
            }
        ),
        encoding="utf-8",
    )

    try:
        instances = list_instances()
        assert len(instances) == 1
        instance = choose_instance()
        assert instance.pid == pid

        response = send_request("ping", params={"hello": "world"}, target=f"{pid}:1:999")
        assert response["result"]["op"] == "ping"
        assert response["result"]["params"] == {"hello": "world"}
    finally:
        server.shutdown()
        server.server_close()


def test_send_request_rejects_foreign_response_identity(tmp_path, monkeypatch):
    import bn.transport as transport

    socket_path = tmp_path / "foreign.sock"
    server = _Server(str(socket_path), _Handler)
    server.bridge_identity = {
        "instance_id": "foreign",
        "pid": os.getpid(),
        "token": "foreign-token",
    }
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    instance = transport.BridgeInstance(
        pid=os.getpid(),
        socket_path=socket_path,
        registry_path=tmp_path / "expected.json",
        plugin_name="bn_agent_bridge",
        plugin_version="1",
        started_at=None,
        meta={},
        instance_id="expected",
        instance_token="expected-token",
    )
    monkeypatch.setattr(transport, "choose_instance", lambda *args, **kwargs: instance)

    try:
        with pytest.raises(BridgeError, match="bridge identity mismatch"):
            send_request("target_info", instance_id="expected")
    finally:
        server.shutdown()
        server.server_close()


def test_send_request_rejects_tokenless_registry_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    socket_path = tmp_path / "legacy.sock"
    server = _Server(str(socket_path), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    registry = bridge_registry_path("legacy")
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "socket_path": str(socket_path),
                "instance_id": "legacy",
            }
        ),
        encoding="utf-8",
    )

    try:
        with pytest.raises(BridgeError, match="identity token"):
            send_request("target_info", instance_id="legacy")
        assert server.requests == []
    finally:
        server.shutdown()
        server.server_close()


def test_send_request_rejects_foreign_socket_pid_before_dispatch(tmp_path, monkeypatch):
    import bn.transport as transport

    socket_path = tmp_path / "foreign-pid.sock"
    server = _Server(str(socket_path), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    instance = transport.BridgeInstance(
        pid=os.getpid() + 100000,
        socket_path=socket_path,
        registry_path=tmp_path / "expected.json",
        plugin_name="bn_agent_bridge",
        plugin_version="1",
        started_at=None,
        meta={},
        instance_id="expected",
        instance_token="expected-token",
    )
    monkeypatch.setattr(transport, "choose_instance", lambda *args, **kwargs: instance)

    try:
        with pytest.raises(BridgeError, match="socket peer pid"):
            send_request("load_binary", instance_id="expected")
        assert server.requests == []
    finally:
        server.shutdown()
        server.server_close()


def test_list_instances_rejects_registry_filename_identity_mismatch(tmp_path, monkeypatch):
    # A payload claiming an identity its filename disagrees with is never
    # adopted, and its socket is never unlinked. DELETING the record is a
    # separate decision that now needs positive evidence the record is litter --
    # the disagreement itself can be an artifact of the caller's spelling on a
    # case-insensitive filesystem, where it cost a live bridge its record. The
    # destructive half, and that live-record case, are pinned by
    # test_a_filename_mismatch_does_not_delete_a_live_bridges_record.
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    socket_path = tmp_path / "foreign.sock"
    server = _Server(str(socket_path), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    registry = instances_dir() / "expected.json"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "socket_path": str(socket_path),
                "instance_id": "foreign",
                "instance_token": "foreign-token",
            }
        ),
        encoding="utf-8",
    )

    try:
        assert list_instances() == []
        assert list_instances(include_unreachable=True) == []
        assert socket_path.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_list_instances_prunes_stale_registry_and_socket(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    stale_socket_path = tmp_path / "bn-stale.sock"
    stale_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale_server.bind(str(stale_socket_path))
    stale_server.listen(1)
    stale_server.close()

    registry_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "socket_path": str(stale_socket_path),
                "plugin_name": "bn_agent_bridge",
                "plugin_version": "0.1.0",
            }
        ),
        encoding="utf-8",
    )

    try:
        assert stale_socket_path.exists()

        instances = list_instances()

        assert instances == []
        assert not registry_path.exists()
        # The dead socket file is swept too (a SIGKILL/crash leaves it behind).
        assert not stale_socket_path.exists()
    finally:
        # list_instances() is expected to sweep the stale socket; if the test
        # fails before that, don't leave the pathname behind.
        stale_socket_path.unlink(missing_ok=True)


def test_list_instances_preserves_live_stopped_bridge_when_probe_fails(
    tmp_path, monkeypatch
):
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    socket_path = tmp_path / "stopped.sock"
    socket_path.touch()
    registry_path.write_text(
        json.dumps(
            {
                "pid": 4242,
                "socket_path": str(socket_path),
                "plugin_name": "bn_agent_bridge",
                "plugin_version": "0.1.0",
                "instance_token": "stopped-token",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(transport, "_socket_is_live", lambda *args, **kwargs: False)
    monkeypatch.setattr(transport, "_process_alive", lambda pid: True)
    monkeypatch.setattr(transport, "_process_state", lambda pid: "T")

    instances = list_instances()

    assert len(instances) == 1
    assert instances[0].pid == 4242
    assert registry_path.exists()
    assert socket_path.exists()


def test_send_request_wraps_socket_errors(tmp_path, monkeypatch):
    from bn.transport import BridgeError, BridgeInstance

    instance = BridgeInstance(
        pid=999,
        socket_path=tmp_path / "missing.sock",
        registry_path=tmp_path / "missing.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
    )
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)

    with pytest.raises(BridgeError, match="Failed to contact Binary Ninja bridge pid 999"):
        send_request("doctor")


def test_purge_keeps_log_sibling_for_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    registry_path = inst_dir / "ghost.json"
    socket_path = inst_dir / "ghost.sock"
    log_path = inst_dir / "ghost.log"

    # Bind+close leaves the socket file on disk but refuses connections,
    # mimicking a process that died without unlinking it.
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(socket_path))
    dead.listen(1)
    dead.close()

    log_path.write_text("native crash output\n", encoding="utf-8")
    registry_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "socket_path": str(socket_path),
                "instance_id": "ghost",
                "plugin_name": "bn_agent_bridge",
                "plugin_version": "0.1.0",
            }
        ),
        encoding="utf-8",
    )

    instances = list_instances()

    assert instances == []
    assert not registry_path.exists()
    assert not socket_path.exists()  # orphan socket swept
    assert log_path.exists()  # log preserved for diagnosis
    assert log_path.read_text(encoding="utf-8") == "native crash output\n"


def test_gc_instances_removes_dead_logs_and_orphans_keeps_live(tmp_path, monkeypatch):
    # #80 cache hygiene: the lazy purge keeps dead instances' .log breadcrumbs
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    # forever (147 zero-byte logs measured on a real host). `gc_instances()`
    # reaps logs + orphan sockets of dead/gone instances while leaving a live
    # instance and the spawn lock untouched.
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    # Dead instance: registry+socket present but the socket refuses connections.
    dead_reg = inst_dir / "dead.json"
    dead_sock = inst_dir / "dead.sock"
    dead_log = inst_dir / "dead.log"
    dead = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    dead.bind(str(dead_sock)); dead.listen(1); dead.close()
    dead_log.write_text("crash output\n", encoding="utf-8")
    dead_last_used = inst_dir / "dead.last_used"
    dead_last_used.write_text("1700000000.0", encoding="utf-8")
    dead_reg.write_text(json.dumps({
        "pid": os.getpid(), "socket_path": str(dead_sock), "instance_id": "dead",
        "plugin_name": "bn_agent_bridge", "plugin_version": "0",
    }), encoding="utf-8")

    # Orphans with no registry at all (the long-dead zero-byte log + stale sock).
    orphan_log = inst_dir / "longgone.log"
    orphan_log.write_text("", encoding="utf-8")
    orphan_sock = inst_dir / "longgone.sock"
    orphan_sock.write_text("", encoding="utf-8")

    # Live instance: a real listening socket kept open across the gc call.
    live_reg = inst_dir / "live.json"
    live_sock = inst_dir / "live.sock"
    live_log = inst_dir / "live.log"
    live_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    live_server.bind(str(live_sock)); live_server.listen(1)
    live_log.write_text("serving\n", encoding="utf-8")
    live_last_used = inst_dir / "live.last_used"
    live_last_used.write_text("1700000001.0", encoding="utf-8")
    live_reg.write_text(json.dumps({
        "pid": os.getpid(), "socket_path": str(live_sock), "instance_id": "live",
        "plugin_name": "bn_agent_bridge", "plugin_version": "0",
    }), encoding="utf-8")
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: path == live_sock)

    # The active spawn lock must never be reaped.
    spawn_lock = inst_dir / ".spawn.lock"
    spawn_lock.write_text("do not truncate", encoding="utf-8")

    try:
        def snapshot():
            return {p: (st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns)
                    for p in inst_dir.iterdir() for st in (p.lstat(),)}

        before = snapshot()
        preview = gc_instances(dry_run=True)
        assert preview["dry_run"] is True
        assert preview["live_instances"] == 1
        assert preview["removed"] == []
        assert all(preview[key] == 0 for key in (
            "registries_purged", "logs_removed", "sockets_removed", "last_used_removed",
        ))
        assert preview["candidate_count"] == 6
        assert set(preview["candidates"]) == {
            str(p) for p in (dead_reg, dead_log, dead_sock, dead_last_used, orphan_log, orphan_sock)
        }
        assert snapshot() == before
        live_server.setblocking(False)
        with pytest.raises(BlockingIOError):
            live_server.accept()
        assert spawn_lock.read_text() == "do not truncate"
        result = gc_instances()
        assert result["removed"] == preview["candidates"]
    finally:
        live_server.close()

    # Live instance fully preserved.
    assert live_reg.exists() and live_sock.exists() and live_log.exists()
    assert live_log.read_text(encoding="utf-8") == "serving\n"
    # #733 F6: a live instance's `.last_used` sidecar is retained like its log.
    assert live_last_used.exists()
    # Dead instance fully reaped (registry+socket by the liveness sweep, log by gc).
    assert not dead_reg.exists() and not dead_sock.exists() and not dead_log.exists()
    assert not dead_last_used.exists()
    # Registry-less orphans reaped.
    assert not orphan_log.exists() and not orphan_sock.exists()
    # Spawn lock preserved.
    assert spawn_lock.exists()
    # Honest report.
    assert result["live_instances"] == 1
    assert result["registries_purged"] == 1          # dead.json
    assert result["logs_removed"] == 2               # dead.log + longgone.log
    assert result["sockets_removed"] == 2            # dead.sock + longgone.sock
    assert result["last_used_removed"] == 1           # dead.last_used


def test_gc_instances_on_empty_or_missing_dir_is_noop(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "fresh"))
    preview = gc_instances(dry_run=True)
    assert preview["candidates"] == [] and preview["removed"] == []
    assert not (tmp_path / "fresh").exists()
    result = gc_instances()
    assert result == {
        "dry_run": False, "live_instances": 0, "registries_purged": 0, "logs_removed": 0,
        "sockets_removed": 0, "last_used_removed": 0, "removed": [],
    }


def test_gc_instances_keeps_siblings_of_unparseable_registry(tmp_path, monkeypatch):
    # A registry that fails to parse is NOT purged by the liveness sweep, so its
    # stem stays "live"; gc must keep its .log/.sock (err toward keeping rather
    # than reaping an instance we simply couldn't read).
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    bad_reg = inst_dir / "weird.json"
    bad_reg.write_text("{ not valid json", encoding="utf-8")
    bad_log = inst_dir / "weird.log"
    bad_log.write_text("x", encoding="utf-8")
    bad_sock = inst_dir / "weird.sock"
    bad_sock.write_text("", encoding="utf-8")
    bad_last_used = inst_dir / "weird.last_used"
    bad_last_used.write_text("1700000000.0", encoding="utf-8")

    assert gc_instances(dry_run=True)["candidates"] == []
    assert not (inst_dir / ".spawn.lock").exists()
    result = gc_instances()

    assert bad_reg.exists() and bad_log.exists() and bad_sock.exists()
    assert bad_last_used.exists()
    assert result["logs_removed"] == 0 and result["sockets_removed"] == 0
    assert result["last_used_removed"] == 0


def test_gc_dry_run_unknown_binding_does_not_connect_to_another_listener(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: None)
    directory = instances_dir()
    directory.mkdir()
    registry = directory / "old.json"
    log = directory / "old.log"
    log.write_text("keep")
    sock = directory / "other.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(sock))
        listener.listen(1)
        listener.setblocking(False)
        registry.write_text(json.dumps({
            "pid": 123, "instance_id": "old", "socket_path": str(sock),
        }))
        preview = gc_instances("old", dry_run=True)
        assert preview["uncertain_registries"] == [str(registry)]
        assert preview["live_instances"] == 0
        assert preview["candidates"] == [] and preview["removed"] == []
        assert registry.exists() and log.read_text() == "keep"
        with pytest.raises(BlockingIOError):
            listener.accept()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux requires write access to connect")
def test_gc_dry_run_unwritable_stale_socket_keeps_siblings(tmp_path, monkeypatch):
    if os.geteuid() == 0:
        refuse_silent_skip("root bypasses socket permissions; run as a non-root user")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BN_CACHE_DIR", "c")
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    # A missing or inconclusive kernel listing would mask the permission check.
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: False)
    directory = instances_dir()
    directory.mkdir(parents=True)
    registry = directory / "old.json"
    sock = directory / "old.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(sock))
    sock.chmod(0o400)
    registry.write_text(json.dumps({
        "pid": 123, "instance_id": "old", "socket_path": str(sock),
    }))
    log = directory / "old.log"
    log.write_text("keep")
    last_used = directory / "old.last_used"
    last_used.write_text("1700000000.0")

    with monkeypatch.context() as passive:
        passive.setattr(socket.socket, "connect", lambda *_: pytest.fail("preview connected"))
        preview = gc_instances("old", dry_run=True)
    assert preview["uncertain_registries"] == [str(registry)]
    assert preview["candidates"] == [] and preview["removed"] == []
    assert gc_instances("old")["removed"] == preview["candidates"]
    assert registry.exists() and sock.is_socket()
    assert log.read_text() == "keep" and last_used.read_text() == "1700000000.0"


def test_gc_dry_run_long_alias_cannot_predict_connection_refusal(tmp_path, monkeypatch):
    from bn.paths import socket_path_budget

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: False)
    directory = Path("c/instances")
    directory.mkdir(parents=True)
    sock = directory / "old.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(sock))
    (directory / "old.log").write_text("diagnostic")
    (directory / "old.json").write_text(json.dumps({
        "pid": 123, "instance_id": "old", "socket_path": str(sock),
    }))
    # The bridge used a short relative spelling. GC sees a spelling too
    # long to connect to, so no refused connection can establish staleness.
    alias = tmp_path / ("a" * socket_path_budget())
    alias.symlink_to(tmp_path / "c", target_is_directory=True)
    monkeypatch.setenv("BN_CACHE_DIR", str(alias))
    preview = gc_instances(dry_run=True)
    assert preview["uncertain_registries"] == [str(bridge_registry_path("old"))]
    assert preview["candidates"] == []
    assert gc_instances()["removed"] == []
    assert {p.name for p in directory.glob("old.*")} == {"old.json", "old.log", "old.sock"}


def test_gc_dry_run_unbound_symlink_may_reach_a_listener(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BN_CACHE_DIR", "c")
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    directory = instances_dir()
    directory.mkdir(parents=True)
    registry = bridge_registry_path("old")
    endpoint = directory / "other.sock"
    alias = directory / "old.sock"
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: path == endpoint)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(endpoint))
        listener.listen(1)
        listener.setblocking(False)
        alias.symlink_to(endpoint.name)
        registry.write_text(json.dumps({
            "pid": 123, "instance_id": "old", "socket_path": str(alias),
        }))
        preview = gc_instances("old", dry_run=True)
        assert preview["uncertain_registries"] == [str(registry)]
        assert preview["candidates"] == []
        with pytest.raises(BlockingIOError):
            listener.accept()
        assert gc_instances("old")["removed"] == []
        assert registry.exists() and alias.is_symlink()


def test_gc_dry_run_no_kernel_listing_keeps_fixed_pair_uncertain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BN_CACHE_DIR", "c")
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    monkeypatch.setattr("bn.socket_evidence._LISTING", tmp_path / "unavailable")
    registry = bridge_registry_path()
    registry.parent.mkdir()
    sock = registry.with_suffix(".sock")
    sock.touch()
    registry.write_text(json.dumps({"pid": 123, "socket_path": str(sock)}))
    preview = gc_instances(dry_run=True)
    assert preview["uncertain_registries"] == [str(registry)]
    assert preview["candidates"] == []
    assert registry.exists() and sock.exists()


@pytest.mark.parametrize("alias", ["relative", "symlink"])
def test_gc_recognizes_fixed_socket_under_cache_alias(tmp_path, monkeypatch, alias):
    cache = tmp_path / "c"
    cache.mkdir()
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: False)
    registry = bridge_registry_path()
    sock = registry.with_suffix(".sock")
    sock.touch()
    registry.write_text(json.dumps({"pid": 123, "socket_path": str(sock)}))
    monkeypatch.chdir(tmp_path)
    if alias == "symlink":
        link = tmp_path / "alias"
        link.symlink_to(cache, target_is_directory=True)
        monkeypatch.setenv("BN_CACHE_DIR", str(link))
    else:
        monkeypatch.setenv("BN_CACHE_DIR", cache.name)

    preview = gc_instances(dry_run=True)
    assert {Path(p).resolve() for p in preview["candidates"]} == {registry, sock}
    assert registry.exists() and sock.exists()
    assert gc_instances()["removed"] == preview["candidates"]
    assert not registry.exists() and not sock.exists()


@pytest.mark.parametrize("other_parent", [False, True])
def test_gc_does_not_adopt_symlink_to_fixed_socket(tmp_path, monkeypatch, other_parent):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: False)
    registry = bridge_registry_path()
    sock = registry.with_suffix(".sock")
    sock.touch()
    foreign = tmp_path / "other" / sock.name if other_parent else tmp_path / "other.sock"
    foreign.parent.mkdir(exist_ok=True)
    foreign.symlink_to(sock)
    registry.write_text(json.dumps({"pid": 123, "socket_path": str(foreign)}))

    preview = gc_instances(dry_run=True)
    assert preview["uncertain_registries"] == [str(registry)]
    assert preview["candidates"] == []
    assert gc_instances()["removed"] == [str(registry)]
    assert sock.exists() and foreign.is_symlink()


def test_gc_dry_run_includes_stale_fixed_pair_without_lazy_purge(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: False)
    registry = bridge_registry_path()
    sock = registry.with_suffix(".sock")
    sock.touch()
    document = json.dumps({"pid": 123, "socket_path": str(sock)})
    registry.write_text(document)

    preview = gc_instances(dry_run=True)
    assert preview["candidates"] == [str(registry), str(sock)]
    assert registry.read_text() == document and sock.exists()
    assert not instances_dir().exists()
    report = gc_instances()
    assert report["removed"] == preview["candidates"]
    assert report["registries_purged"] == report["sockets_removed"] == 1
    assert not registry.exists() and not sock.exists()


def test_gc_holds_spawn_lock_so_it_cannot_reap_an_in_flight_spawn(tmp_path, monkeypatch):
    # #80 review: a spawn creates <id>.log + <id>.sock BEFORE it writes the
    # registry. gc must hold _spawn_lock so it can't reap those live files
    # mid-spawn. Hold the lock (simulating an in-flight spawn) and assert gc
    # blocks and leaves the in-flight files untouched while the lock is held.
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    from bn.transport import _spawn_lock

    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    spawning_log = inst_dir / "spawning.log"
    spawning_log.write_text("", encoding="utf-8")
    spawning_sock = inst_dir / "spawning.sock"
    spawning_sock.write_text("", encoding="utf-8")

    box: dict = {}

    def run_gc():
        box["result"] = gc_instances()

    worker = threading.Thread(target=run_gc)
    with _spawn_lock():
        worker.start()
        worker.join(timeout=0.5)
        # gc is blocked on the spawn lock -> the in-flight files survive.
        assert worker.is_alive()
        assert spawning_log.exists() and spawning_sock.exists()
    # Lock released: gc proceeds and completes (now safely reaping the orphans,
    # since no spawn is in flight once the lock is free).
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert "result" in box


def test_spawn_lock_timeout_is_bounded_and_actionable(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    from bn.transport import _spawn_lock

    errors = []

    def contend():
        try:
            with _spawn_lock(timeout=0.05):
                raise AssertionError("contender unexpectedly acquired lock")
        except BaseException as exc:
            errors.append(exc)

    with _spawn_lock():
        worker = threading.Thread(target=contend)
        worker.start()
        worker.join(timeout=1)

    assert not worker.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], BridgeError)
    assert "spawn lock" in str(errors[0]).lower()
    assert "0.05s" in str(errors[0])


def test_spawn_does_not_start_when_lock_frees_after_deadline(tmp_path, monkeypatch):
    import bn.transport as transport

    now = 0.0
    attempts = []

    def flock(fd, operation):
        if operation != transport.fcntl.LOCK_UN:
            attempts.append(now)
            if now == 0:
                raise BlockingIOError

    def oversleep(seconds):
        nonlocal now
        now += seconds + 1.0

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(transport.time, "monotonic", lambda: now)
    monkeypatch.setattr(transport.time, "sleep", oversleep)
    monkeypatch.setattr(transport.fcntl, "flock", flock)
    monkeypatch.setattr(
        transport, "_spawn_instance_unlocked",
        lambda *a, **kw: pytest.fail("started a child after the lock timeout"),
    )

    with pytest.raises(BridgeError, match="spawn lock after 1s"):
        spawn_instance("queued", timeout=1.0)
    assert now > 1.0
    assert attempts == [0.0]


def test_send_request_budget_covers_spawn_lock_contention(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    from bn.transport import _spawn_lock

    started = time.monotonic()
    with _spawn_lock():
        with pytest.raises(BridgeError, match="Timed out"):
            send_request("load_binary", timeout=0.01, spawn_missing_named=True)

    assert time.monotonic() - started < 0.1


def _empty_reply_socket():
    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            pass

        def sendall(self, payload):
            pass

        def shutdown(self, how):
            pass

        def recv(self, size):
            return b""

    return _FakeSocket()


def test_send_request_empty_response_reports_dead_process(tmp_path, monkeypatch):
    from bn.transport import BridgeInstance

    log_path = tmp_path / "ghost.log"
    log_path.write_text("segfault\n", encoding="utf-8")
    instance = BridgeInstance(
        pid=4242,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "ghost.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
        instance_id="ghost",
    )
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    monkeypatch.setattr("bn.transport.socket.socket", lambda *a, **k: _empty_reply_socket())

    with pytest.raises(BridgeError) as excinfo:
        send_request("decompile")

    msg = str(excinfo.value)
    assert "empty response" in msg
    assert "op 'decompile'" in msg
    assert "pid 4242" in msg
    assert "ghost" in msg
    assert "no longer running" in msg
    assert str(log_path) in msg


def test_send_request_empty_response_reports_live_process(tmp_path, monkeypatch):
    from bn.transport import BridgeInstance

    instance = BridgeInstance(
        pid=4242,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "ghost.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
        instance_id="ghost",
    )
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: True)
    monkeypatch.setattr("bn.transport.socket.socket", lambda *a, **k: _empty_reply_socket())

    with pytest.raises(BridgeError) as excinfo:
        send_request("decompile")

    msg = str(excinfo.value)
    assert "still running" in msg
    assert "pid 4242" in msg


def test_send_request_retries_transient_connect_failures(tmp_path, monkeypatch):
    from bn.transport import BridgeInstance

    instance = BridgeInstance(
        pid=999,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "bridge.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
    )
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)

    class _FakeSocket:
        attempts = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, path):
            type(self).attempts += 1
            if type(self).attempts == 1:
                raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            self.how = how

        def recv(self, size):
            if not hasattr(self, "_sent"):
                self._sent = True
                request = json.loads(self.payload.decode("utf-8"))
                return json.dumps(
                    {
                        "ok": True,
                        "result": {"pong": True},
                        "bridge_identity": request["_bridge_identity"],
                    }
                ).encode("utf-8")
            return b""

    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: _FakeSocket())

    response = send_request("ping")

    assert response["result"]["pong"] is True
    assert _FakeSocket.attempts == 2


@pytest.mark.parametrize("failure", ["refused", "missing", "connect_timeout", "deadline"])
def test_transient_connect_retries_obey_end_to_end_deadline(
    tmp_path, monkeypatch, failure
):
    import bn.transport as transport
    from bn.transport import BridgeInstance

    instance = BridgeInstance(
        pid=999,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "bridge.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
    )
    clock = [0.0]
    def monotonic():
        now = clock[0]
        if failure == "deadline":
            clock[0] += 1.0
        return now
    monkeypatch.setattr(transport.time, "monotonic", monotonic)
    monkeypatch.setattr(transport.time, "sleep", lambda duration: clock.__setitem__(0, clock[0] + duration))
    monkeypatch.setattr(transport, "_send_cancel_request",
                        lambda *args: pytest.fail("cancelling a request that was never sent"))

    class RefusingSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, path):
            if failure == "connect_timeout":
                raise TimeoutError("connect timed out")
            if failure == "missing":
                raise FileNotFoundError(errno.ENOENT, "Socket missing")
            raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")

        def sendall(self, payload):
            pytest.fail("request must not be sent after a failed connect")

    monkeypatch.setattr(
        "bn.transport.socket.socket", lambda *args, **kwargs: RefusingSocket()
    )

    with pytest.raises(BridgeError, match="Timed out") as caught:
        transport._send_request_to_instance(instance, "ping", timeout=0.01)

    assert "The request was not sent." in str(caught.value)
    assert "may still be running" not in str(caught.value)
    assert "may keep running" not in str(caught.value)


@pytest.fixture
def request_clock(monkeypatch):
    now = 100.0

    def advance(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(time, "sleep", advance)
    monkeypatch.setattr("bn.transport._process_state", lambda pid: "S")
    return advance


def _make_timeout_probe_socket():
    class _FakeSocket:
        timeouts: list[float] = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            type(self).timeouts.append(timeout)
            self.timeout = timeout

        def connect(self, path):
            self.path = path

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            self.how = how

        def recv(self, size):
            if not hasattr(self, "_sent"):
                self._sent = True
                request = json.loads(self.payload.decode("utf-8"))
                return json.dumps(
                    {
                        "ok": True,
                        "result": {"pong": True},
                        "bridge_identity": request["_bridge_identity"],
                    }
                ).encode("utf-8")
            return b""

    return _FakeSocket


def _make_instance(tmp_path):
    from bn.transport import BridgeInstance

    return BridgeInstance(
        pid=999,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "bridge.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
    )


def test_send_request_applies_default_timeout(tmp_path, monkeypatch, request_clock):
    from bn.transport import DEFAULT_REQUEST_TIMEOUT

    monkeypatch.delenv("BN_REQUEST_TIMEOUT", raising=False)
    instance = _make_instance(tmp_path)
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)
    fake_socket = _make_timeout_probe_socket()
    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: fake_socket())

    response = send_request("ping")

    assert response["result"]["pong"] is True
    assert set(fake_socket.timeouts) == {DEFAULT_REQUEST_TIMEOUT}


def test_request_shares_deadline_across_selection_retry_send_and_reply(
    tmp_path, monkeypatch, request_clock
):
    import bn.transport as transport

    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "10")
    instance = _make_instance(tmp_path)
    attempts = []

    def choose(*args, **kwargs):
        request_clock(1)
        return instance

    class SlowSocket(_make_timeout_probe_socket()):
        def connect(self, path):
            attempts.append(self.timeout)
            request_clock(1)
            if len(attempts) == 1:
                raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")

        def sendall(self, payload):
            request_clock(2)
            super().sendall(payload)

        def recv(self, size):
            request_clock(1)
            return super().recv(size)

    monkeypatch.setattr(transport, "choose_instance", choose)
    monkeypatch.setattr(transport.socket, "socket", lambda *args: SlowSocket())

    assert send_request("ping")["result"]["pong"]
    # Selection, a refused connection and its 50ms backoff, then the
    # successful connection, send, first read and EOF all share ten seconds.
    assert attempts == pytest.approx([9, 7.95])
    assert SlowSocket.timeouts == pytest.approx([9, 7.95, 6.95, 4.95, 3.95])


@pytest.mark.parametrize("expires_after", ["connect", "send", "second_chunk"])
def test_expiry_between_socket_calls_cancels_only_after_send_attempt(
    tmp_path, monkeypatch, request_clock, expires_after
):
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    sent, cancelled = [], []

    class SlowSocket(_make_timeout_probe_socket()):
        def connect(self, path):
            request_clock(5 if expires_after == "connect" else 1)

        def sendall(self, payload):
            sent.append(json.loads(payload)["id"])
            request_clock(4 if expires_after == "send" else 1)

        def recv(self, size):
            assert expires_after == "second_chunk"
            if not hasattr(self, "_sent"):
                self._sent = True
                request_clock(1)
                return b'{"ok":'
            assert not hasattr(self, "_second_chunk"), "read again after deadline"
            self._second_chunk = True
            assert self.timeout == 2
            request_clock(2)
            return b'true,'

    def cancel(inst, request_id):
        assert inst is instance
        cancelled.append(request_id)
        return True

    monkeypatch.setattr(transport, "_send_cancel_request", cancel)
    monkeypatch.setattr(transport.socket, "socket", lambda *args: SlowSocket())
    with pytest.raises(BridgeError) as caught:
        transport._send_request_to_instance(instance, "ping", timeout=5, resolved=True)

    assert isinstance(caught.value.__cause__, TimeoutError)
    assert cancelled == sent
    if expires_after == "connect":
        assert not sent
        assert "The request was not sent." in str(caught.value)
    else:
        assert len(sent) == 1
        assert "A cancel request was sent" in str(caught.value)
    if expires_after == "second_chunk":
        assert "failed mid-response for op 'ping' after 11 bytes" in str(caught.value)
        assert SlowSocket.timeouts == [5, 4, 3, 2]


def test_cancel_drain_cannot_extend_its_own_deadline(tmp_path, monkeypatch, request_clock):
    import bn.transport as transport

    budget = transport.CANCEL_REQUEST_TIMEOUT
    sent = []

    class SlowCancelSocket(_make_timeout_probe_socket()):
        def connect(self, path):
            request_clock(budget / 4)

        def sendall(self, payload):
            sent.append(json.loads(payload))
            request_clock(budget / 4)

        def recv(self, size):
            assert not hasattr(self, "_sent"), "drained past the cancellation deadline"
            self._sent = True
            request_clock(budget / 2)
            return b'{"ok":'

    monkeypatch.setattr(transport.socket, "socket", lambda *args: SlowCancelSocket())
    assert transport._send_cancel_request(_make_instance(tmp_path), "request-id")
    assert sent[0]["params"]["request_id"] == "request-id"
    assert SlowCancelSocket.timeouts == [budget, budget * 0.75, budget / 2]


def test_send_request_timeout_can_expire_during_instance_selection(
    monkeypatch,
):
    import bn.transport as transport

    def choose(*args, **kwargs):
        time.sleep(0.02)
        return object()

    monkeypatch.setattr(transport, "choose_instance", choose)
    monkeypatch.setattr(
        transport,
        "_send_request_to_instance",
        lambda *args, **kwargs: pytest.fail("request sent after deadline"),
    )

    with pytest.raises(BridgeError, match="selecting a bridge instance"):
        transport.send_request("ping", timeout=0.001)


def test_send_request_timeout_env_override(tmp_path, monkeypatch, request_clock):
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "42.5")
    instance = _make_instance(tmp_path)
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)
    fake_socket = _make_timeout_probe_socket()
    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: fake_socket())

    send_request("ping")

    assert set(fake_socket.timeouts) == {42.5}


def test_send_request_timeout_env_zero_disables(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "0")
    instance = _make_instance(tmp_path)
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)
    fake_socket = _make_timeout_probe_socket()
    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: fake_socket())

    send_request("ping")

    assert fake_socket.timeouts == []


def test_resolve_timeout_rejects_non_numeric(monkeypatch):
    """A typo'd BN_REQUEST_TIMEOUT must fail loud, not silently fall back to the
    600s default (the user believes they set a short timeout but didn't) (#255)."""
    from bn.transport import _resolve_timeout, BridgeError

    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "abc")
    with pytest.raises(BridgeError) as exc:
        _resolve_timeout(None)
    assert "BN_REQUEST_TIMEOUT" in str(exc.value)


def test_resolve_timeout_rejects_negative(monkeypatch):
    """A negative value is not a valid socket timeout -- reject it instead of
    passing -1.0 through unvalidated (#255)."""
    from bn.transport import _resolve_timeout, BridgeError

    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "-1")
    with pytest.raises(BridgeError) as exc:
        _resolve_timeout(None)
    assert "BN_REQUEST_TIMEOUT" in str(exc.value)


def test_resolve_timeout_rejects_non_finite(monkeypatch):
    """inf/nan parse as floats but aren't valid socket timeouts -- reject them
    like negatives rather than passing them to settimeout (#255)."""
    from bn.transport import _resolve_timeout, BridgeError

    for val in ("inf", "-inf", "nan"):
        monkeypatch.setenv("BN_REQUEST_TIMEOUT", val)
        with pytest.raises(BridgeError):
            _resolve_timeout(None)


def test_resolve_timeout_zero_and_sentinels_disable(monkeypatch):
    """0 / 0.0 / none / off / empty all disable the timeout (return None)."""
    from bn.transport import _resolve_timeout

    for val in ("0", "0.0", "none", "off", "", "  Off  "):
        monkeypatch.setenv("BN_REQUEST_TIMEOUT", val)
        assert _resolve_timeout(None) is None, val


def test_resolve_timeout_rejects_float_underflow(monkeypatch):
    """A tiny magnitude that underflows to +/-0.0 (e.g. 1e-325, -1e-325) is NOT a
    real 0/disable request: a positive value the user set shouldn't silently turn
    the timeout off, and a negative one must be rejected like any other negative.
    `value < 0` misses -0.0, and `value or None` collapses +0.0 to disable, so
    both slipped through before (#255 review)."""
    from bn.transport import _resolve_timeout, BridgeError

    for val in ("1e-325", "-1e-325", "-0.0"):
        monkeypatch.setenv("BN_REQUEST_TIMEOUT", val)
        with pytest.raises(BridgeError):
            _resolve_timeout(None)


def test_resolve_timeout_environment_is_validated_and_overrides_explicit(monkeypatch):
    from bn.transport import _resolve_timeout, DEFAULT_REQUEST_TIMEOUT

    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "42.5")
    assert _resolve_timeout(None) == 42.5
    assert _resolve_timeout(12.0) == 42.5
    monkeypatch.delenv("BN_REQUEST_TIMEOUT", raising=False)
    assert _resolve_timeout(None) == DEFAULT_REQUEST_TIMEOUT
    assert _resolve_timeout(12.0) == 12.0
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "abc")
    with pytest.raises(BridgeError, match="BN_REQUEST_TIMEOUT"):
        _resolve_timeout(12.0)


def test_invalid_timeout_is_rejected_before_choosing_an_instance(monkeypatch, tmp_path):
    # #265 review: an invalid BN_REQUEST_TIMEOUT must be rejected BEFORE
    # send_request() calls choose_instance() -- which auto-spawns a headless
    # bridge for a load. Otherwise `BN_REQUEST_TIMEOUT=abc bn load app` errors out but
    # leaves a stray random instance behind in a fresh cache.
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "abc")

    def _must_not_spawn(*a, **k):
        raise AssertionError("choose_instance reached before timeout validation")

    monkeypatch.setattr("bn.transport.choose_instance", _must_not_spawn)

    with pytest.raises(BridgeError, match="BN_REQUEST_TIMEOUT"):
        send_request("load_binary", spawn_missing_named=True)
    # Fresh cache stays empty: nothing was spawned.
    assert list_instances() == []


def test_stopped_bridge_fails_before_opening_socket(monkeypatch, tmp_path):
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    monkeypatch.setattr(transport, "_process_state", lambda pid: "T")
    monkeypatch.setattr(
        transport.socket,
        "socket",
        lambda *args, **kwargs: pytest.fail("socket opened for stopped bridge"),
    )

    with pytest.raises(BridgeError, match="bridge_stopped.*kill -CONT"):
        transport._send_request_to_instance(instance, "target_info", timeout=30)


def test_send_request_partial_response_reports_real_error(tmp_path, monkeypatch):
    from bn.transport import BridgeError

    instance = _make_instance(tmp_path)
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, path):
            self.path = path

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            self.how = how

        def recv(self, size):
            if not hasattr(self, "_sent"):
                self._sent = True
                return b'{"ok": true, "resu'
            raise socket.timeout("timed out")

    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: _FakeSocket())

    with pytest.raises(BridgeError, match="failed mid-response for op 'ping' after 18 bytes"):
        send_request("ping", timeout=5.0)


def _fake_socket_returning(payload_bytes):
    """A fake connected socket whose first recv() returns *payload_bytes*."""

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            pass

        def sendall(self, payload):
            pass

        def shutdown(self, how):
            pass

        def recv(self, size):
            if not hasattr(self, "_sent"):
                self._sent = True
                return payload_bytes
            return b""

    return _FakeSocket


def test_send_request_ok_without_result_raises_bridge_error(tmp_path, monkeypatch):
    # #617: an "ok": true reply with no "result" key used to reach _run_one's
    # bare response["result"] index, raising KeyError instead of BridgeError
    # and crashing a whole fan-out survey. The transport layer must reject it.
    import bn.transport as transport

    instance = _make_instance(tmp_path)

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            pass

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            pass

        def recv(self, size):
            if not hasattr(self, "_sent"):
                self._sent = True
                request = json.loads(self.payload.decode("utf-8"))
                return json.dumps(
                    {"ok": True, "bridge_identity": request["_bridge_identity"]}
                ).encode("utf-8")
            return b""

    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: _FakeSocket())

    with pytest.raises(BridgeError, match="without a result field"):
        transport._send_request_to_instance(instance, "ping", timeout=5.0)


def test_send_request_malformed_non_dict_reply_raises_bridge_error(tmp_path, monkeypatch):
    # #617/F4: the only guard against a non-dict reply (e.g. a bridge that
    # writes a bare JSON array) lives at the transport boundary now that the
    # duplicate checks in cli.py's _call and Client._request were removed as
    # dead code. This is the sole remaining coverage of that contract.
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    fake_socket = _fake_socket_returning(b"[]")
    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: fake_socket())

    with pytest.raises(BridgeError, match="malformed response"):
        transport._send_request_to_instance(instance, "ping", timeout=5.0)


def test_send_request_empty_dict_reply_raises_bridge_error(tmp_path, monkeypatch):
    # #617 review follow-up 3: `{}` is dict-shaped so it passes the non-dict
    # guard, but it carries no bridge_identity -- it must still surface as a
    # BridgeError (an identity mismatch, in practice), not propagate to a
    # caller as a raw KeyError/AttributeError. Closes the last untested shape
    # from the deleted client-layer parametrisation (None, [], {}, {"other": 1}).
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    fake_socket = _fake_socket_returning(b"{}")
    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: fake_socket())

    with pytest.raises(BridgeError):
        transport._send_request_to_instance(instance, "ping", timeout=5.0)


def test_send_request_non_utf8_reply_raises_bridge_error(tmp_path, monkeypatch):
    # #601: a non-UTF-8 byte stream used to raise a bare UnicodeDecodeError,
    # an exception type no caller handles. It must surface as BridgeError.
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    fake_socket = _fake_socket_returning(b"\xff\xfe\x00not valid utf-8")
    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: fake_socket())

    with pytest.raises(BridgeError, match="non-UTF-8"):
        transport._send_request_to_instance(instance, "ping", timeout=5.0)


def test_send_request_unparseable_reply_is_attributed_to_json_not_encoding(tmp_path, monkeypatch):
    # #601: invalid JSON that IS valid UTF-8 must be attributed to the JSON
    # decoder, not the encoding -- proves the split except clauses attribute
    # the failure to the right cause.
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    monkeypatch.setattr(transport, "_process_running", lambda pid: True)
    fake_socket = _fake_socket_returning(b"{not valid json")
    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: fake_socket())

    with pytest.raises(BridgeError, match="could not be parsed") as excinfo:
        transport._send_request_to_instance(instance, "ping", timeout=5.0)
    assert "non-UTF-8" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, json.JSONDecodeError)


def test_send_request_truncated_reply_from_a_dead_bridge_names_the_dead_process(tmp_path, monkeypatch):
    # #595: a bridge that dies mid-write closes cleanly -- recv() returns b""
    # and raises nothing -- so the mid-response OSError guard cannot fire and
    # the truncated bytes reach json.loads. The old message said "returned
    # invalid JSON", sending the reader after a protocol bug. It must name the
    # dead process instead -- as observed, with no cause (#1035 round 4).
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    monkeypatch.setattr(transport, "_process_running", lambda pid: False)
    truncated = b'{"ok": true, "result": {"functions": ['
    fake_socket = _fake_socket_returning(truncated)
    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: fake_socket())

    with pytest.raises(BridgeError) as excinfo:
        transport._send_request_to_instance(instance, "ping", timeout=5.0)
    message = str(excinfo.value)
    assert "no longer running" in message
    assert "reason it closed the connection is unknown" in message
    assert f"after {len(truncated)} bytes" in message
    assert "invalid JSON" not in message
    assert "still running" not in message
    assert "crash" not in message


def test_send_request_unparseable_reply_from_a_live_bridge_guesses_no_cause(tmp_path, monkeypatch):
    # #595 negative control: a live process is not called dead. #1035 round 4:
    # nor is a version mismatch guessed -- nothing measured one.
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    monkeypatch.setattr(transport, "_process_running", lambda pid: True)
    fake_socket = _fake_socket_returning(b'{"ok": true, "result": <object>}')
    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: fake_socket())

    with pytest.raises(BridgeError) as excinfo:
        transport._send_request_to_instance(instance, "ping", timeout=5.0)
    message = str(excinfo.value)
    assert "still running" in message
    assert "reason it closed the connection is unknown" in message
    for guess in ("crash", "malformed", "older or newer", "bn doctor"):
        assert guess not in message


def _state_transitions_to_zombie(monkeypatch, transport):
    """`_process_state` answering "S" once, then "Z" forever after.

    The pre-request guard at the top of `_send_request_to_instance` already
    refuses a bridge that is ALREADY a zombie, so a fake that answers "Z" from
    the start never reaches the diagnosis under test. The reachable case is a
    bridge that is running when the request is dispatched and has exited by the
    time the reply is diagnosed -- which is exactly why the pre-request check
    cannot cover this.
    """
    states = iter(["S"])
    monkeypatch.setattr(transport, "_process_alive", lambda pid: True)
    monkeypatch.setattr(transport, "_process_state",
                        lambda pid: next(states, "Z"))


def test_a_bridge_that_crashed_mid_reply_is_not_called_still_running_595(tmp_path, monkeypatch):
    """An auto-spawned bridge is our own child, so a mid-request crash leaves it
    exited-but-unreaped. `kill(pid, 0)` still succeeds for that state, so a
    pid-existence check inverts the verdict and blames version skew for a
    crash."""
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    _state_transitions_to_zombie(monkeypatch, transport)
    fake_socket = _fake_socket_returning(b'{"ok": true, "result": {"items": [')
    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: fake_socket())

    with pytest.raises(BridgeError) as excinfo:
        transport._send_request_to_instance(instance, "ping", timeout=5.0)
    message = str(excinfo.value)
    assert "no longer running" in message
    assert "reason it closed the connection is unknown" in message
    assert "still running" not in message
    assert "bn doctor" not in message


def test_an_empty_reply_from_a_crashed_child_is_not_called_still_running_595(tmp_path, monkeypatch):
    """The sibling arm carried the same misdiagnosis: a crashed child bridge
    that wrote nothing at all was reported as a live process whose worker
    thread faulted."""
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    _state_transitions_to_zombie(monkeypatch, transport)
    monkeypatch.setattr(transport.socket, "socket",
                        lambda *a, **k: _fake_socket_returning(b"")())

    with pytest.raises(BridgeError) as excinfo:
        transport._send_request_to_instance(instance, "ping", timeout=5.0)
    message = str(excinfo.value)
    assert "no longer running" in message
    assert "still running" not in message


def test_an_unreportable_process_state_is_not_evidence_of_death_595(tmp_path, monkeypatch):
    """#618: a host that cannot report a state answers None, which is
    unknowable. It must fall through to pid existence, not be read as a crash."""
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    monkeypatch.setattr(transport, "_process_alive", lambda pid: True)
    monkeypatch.setattr(transport, "_process_state", lambda pid: None)

    assert transport._process_running(instance.pid) is True


def test_send_request_multi_chunk_utf8_reply_reassembles(tmp_path, monkeypatch):
    # #601: a well-formed reply split across multiple recv() calls must still
    # decode and parse correctly -- the encoding/parse split (#601 fix) must
    # not break chunk reassembly for the success path.
    import bn.transport as transport

    instance = _make_instance(tmp_path)

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            pass

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            pass

        def recv(self, size):
            if not hasattr(self, "_body"):
                request = json.loads(self.payload.decode("utf-8"))
                self._body = json.dumps(
                    {"ok": True, "bridge_identity": request["_bridge_identity"],
                     "result": {"pong": True}}
                ).encode("utf-8")
                self._sent = 0
            if self._sent >= len(self._body):
                return b""
            half = len(self._body) // 2 or 1
            chunk = self._body[self._sent:self._sent + half]
            self._sent += len(chunk)
            return chunk

    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: _FakeSocket())

    response = transport._send_request_to_instance(instance, "ping", timeout=5.0)
    assert response["result"]["pong"] is True


def test_send_request_reports_timeout_waiting_for_response(tmp_path, monkeypatch):
    from bn.transport import BridgeError, BridgeInstance

    instance = BridgeInstance(
        pid=999,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "bridge.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
    )
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, path):
            self.path = path

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            self.how = how

        def recv(self, size):
            raise socket.timeout("timed out")

    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: _FakeSocket())

    with pytest.raises(BridgeError, match="Timed out waiting for Binary Ninja bridge pid 999"):
        send_request("ping", timeout=12.5)


def test_only_a_failure_before_connect_is_unreachable(tmp_path, monkeypatch):
    """`BridgeUnreachableError` is "never reached", nothing broader (#925).

    `session stop`'s unsaved guard skips the probe for a bridge it could not
    reach and REFUSES for one that was reached but did not answer, so the
    class must cover exactly the pre-connect failures: the process-state
    refusals, the lifecycle-only handle, and a connect() nobody accepted. A
    deadline, a reset after connect, an empty reply are the live bridge's own.
    """
    import bn.transport as transport
    from bn.transport import BridgeError, BridgeUnreachableError

    instance = _make_instance(tmp_path)

    class _FakeSocket:
        fail_connect: BaseException | None = None
        fail_after_connect: BaseException | None = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            if self.fail_connect is not None:
                raise self.fail_connect

        def sendall(self, payload):
            if self.fail_after_connect is not None:
                raise self.fail_after_connect

        def shutdown(self, how):
            pass

        def recv(self, size):
            return b""

    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: _FakeSocket())
    monkeypatch.setattr(transport, "_verify_socket_peer_pid", lambda sock, inst: None)

    def raised(**shape):
        _FakeSocket.fail_connect = shape.get("fail_connect")
        _FakeSocket.fail_after_connect = shape.get("fail_after_connect")
        # Wide enough for the four ECONNREFUSED retries (0.3s of backoff): a
        # budget they exhaust is reported as a deadline, which is NOT this class.
        with pytest.raises(BridgeError) as info:
            transport._send_request_to_instance(instance, "list_targets", timeout=5.0)
        return info.value

    # Never reached: nothing accepted the connection (ENOENT/ECONNREFUSED are
    # retried, then reported as "Failed to contact").
    refused = raised(fail_connect=ConnectionRefusedError(111, "Connection refused"))
    assert isinstance(refused, BridgeUnreachableError)
    assert "Failed to contact Binary Ninja bridge pid 999" in str(refused)

    # Reached: the deadline expired while waiting for the reply.
    timed_out = raised(fail_after_connect=socket.timeout("timed out"))
    assert not isinstance(timed_out, BridgeUnreachableError)
    assert "Timed out waiting for Binary Ninja bridge pid 999" in str(timed_out)

    # Reached: the peer accepted and then reset the connection.
    reset = raised(fail_after_connect=ConnectionResetError(104, "Connection reset by peer"))
    assert not isinstance(reset, BridgeUnreachableError)
    assert "Failed to contact Binary Ninja bridge pid 999" in str(reset)

    # Reached: an empty reply from a process that accepted the request.
    monkeypatch.setattr(transport, "_process_running", lambda pid: True)
    empty = raised()
    assert not isinstance(empty, BridgeUnreachableError)
    assert "returned an empty response" in str(empty)

    # Never reached: the process-state refusals and the lifecycle-only handle.
    monkeypatch.setattr(transport, "_process_state", lambda pid: "T")
    assert isinstance(raised(), BridgeUnreachableError)
    monkeypatch.setattr(transport, "_process_state", lambda pid: "Z")
    assert isinstance(raised(), BridgeUnreachableError)
    monkeypatch.setattr(transport, "_process_state", lambda pid: "S")
    instance.unreachable = True
    assert isinstance(raised(), BridgeUnreachableError)


@pytest.mark.parametrize("cancel_connect_fails", [False, True])
def test_send_request_timeout_sends_cancel_request(tmp_path, monkeypatch, cancel_connect_fails):
    from bn.transport import BridgeError, BridgeInstance

    instance = BridgeInstance(
        pid=999,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "bridge.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
    )
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)
    sent_payloads = []

    class _FakeSocket:
        def __init__(self):
            self.index = len(sent_payloads)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, path):
            if self.index == 1 and cancel_connect_fails:
                raise ConnectionRefusedError("cancel connection refused")
            self.path = path

        def sendall(self, payload):
            sent_payloads.append(json.loads(payload.decode("utf-8")))

        def shutdown(self, how):
            self.how = how

        def recv(self, size):
            if self.index == 0:
                raise socket.timeout("timed out")
            if not hasattr(self, "_sent"):
                self._sent = True
                return b'{"ok": true, "result": {"cancelled": true}}'
            return b""

    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: _FakeSocket())

    with pytest.raises(BridgeError, match="Timed out waiting for Binary Ninja bridge pid 999") as caught:
        send_request("ping", timeout=12.5)

    message = str(caught.value)
    assert "busy with analysis" not in message
    if cancel_connect_fails:
        assert [payload["op"] for payload in sent_payloads] == ["ping"]
        assert "cancel request could not be sent" in message
    else:
        assert [payload["op"] for payload in sent_payloads] == ["ping", "cancel_request"]
        assert sent_payloads[1]["params"]["request_id"] == sent_payloads[0]["id"]
        assert "cancel request was sent" in message
        assert "until it checks for cancellation" in message


@pytest.mark.parametrize("cancel_sent", [False, True])
@pytest.mark.parametrize("transmit_json", [False, True])
def test_sendall_timeout_preserves_delivery_uncertainty(
    tmp_path, monkeypatch, cancel_sent, transmit_json
):
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    # A native socketpair establishes the EOF boundary without filling a
    # machine-dependent send buffer or racing a receiver against a deadline.
    # Inject only the sendall timeout, after optionally transmitting the entire
    # JSON value except its newline; the receiver waits until the sender closes.
    writer, reader = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    attempted = []
    cancellations = []

    class SendTimeoutSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            writer.close()
            return False

        def settimeout(self, timeout):
            writer.settimeout(timeout)

        def connect(self, path):
            assert path == str(instance.socket_path)

        def sendall(self, payload):
            attempted.append(json.loads(payload))
            assert payload.endswith(b"\n")
            if transmit_json:
                writer.sendall(payload[:-1])
            raise TimeoutError("timed out during sendall")

    def cancel(inst, request_id):
        assert inst is instance
        cancellations.append(request_id)
        return cancel_sent

    monkeypatch.setattr(transport.socket, "socket", lambda *a, **kw: SendTimeoutSocket())
    monkeypatch.setattr(transport, "_verify_socket_peer_pid", lambda *a: None)
    monkeypatch.setattr(transport, "_send_cancel_request", cancel)

    with writer, reader:
        with pytest.raises(BridgeError, match="Timed out") as caught:
            transport._send_request_to_instance(instance, "ping", timeout=5.0)
        # Like the production reader, readline accepts a valid JSON value at
        # EOF even when the framing newline never arrived.
        reader.settimeout(5.0)
        with reader.makefile("rb") as received:
            raw = received.readline()
        if transmit_json:
            assert not raw.endswith(b"\n")
            assert json.loads(raw) == attempted[0]
        else:
            assert raw == b""

    assert len(attempted) == 1
    assert cancellations == [attempted[0]["id"]]
    message = str(caught.value)
    assert "The request was not sent." not in message
    if cancel_sent:
        assert "A cancel request was sent" in message
        assert "operation may keep running until it checks for cancellation" in message
    else:
        assert "A cancel request could not be sent" in message
        assert "operation may still be running" in message


def test_timeout_message_shows_subsecond_value(tmp_path, monkeypatch):
    """A sub-second BN_REQUEST_TIMEOUT must render its real value, not round to
    'after 0.0s' (#370.3)."""
    from bn.transport import BridgeError, BridgeInstance, send_request

    instance = BridgeInstance(
        pid=999,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "bridge.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
    )
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            self.timeout = timeout

        def connect(self, path):
            self.path = path

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            self.how = how

        def recv(self, size):
            raise socket.timeout("timed out")

    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: _FakeSocket())

    with pytest.raises(BridgeError, match=r"after 0\.01s"):
        send_request("ping", timeout=0.01)


def _gate_test_instance(tmp_path):
    from bn.transport import BridgeInstance

    return BridgeInstance(
        pid=999,
        socket_path=tmp_path / "bridge.sock",
        registry_path=tmp_path / "bridge.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_token="test-token",
    )


def _scripted_bridge_sockets(monkeypatch, instance, answer):
    """Fake sockets, one per connection, whose replies come from *answer*."""
    import bn.transport as transport

    identity = transport._instance_identity(instance)
    sent: list[dict] = []

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            pass

        def sendall(self, data):
            self.request = json.loads(data.decode("utf-8"))
            sent.append(self.request)
            self.reply = None

        def shutdown(self, how):
            pass

        def recv(self, size):
            if self.reply is None:
                result = answer(self.request)
                self.reply = json.dumps(
                    {"ok": True, "result": result, "bridge_identity": identity}
                ).encode("utf-8")
                return self.reply
            return b""

    monkeypatch.setattr(transport, "_verify_socket_peer_pid", lambda sock, inst: None)
    monkeypatch.setattr(transport.socket, "socket", lambda *a, **k: _FakeSocket())
    return sent


@pytest.mark.parametrize("holder, expected", [
    ({"op": "refresh", "elapsed_seconds": 12.0},
     "py_exec is waiting for the running refresh (started 12s ago) to finish"),
    # #992: a read can wait on a writer that is only queued (writer priority).
    ({"op": "close_binary", "elapsed_seconds": 3.0, "queued": True},
     "py_exec is waiting for the queued close_binary (queued 3s ago) to finish"),
])
def test_request_queued_on_write_gate_prints_waiting_notice(
        tmp_path, monkeypatch, capsys, holder, expected):
    """#976: a write that sits behind a refresh said nothing for minutes. After a
    quiet interval the CLI asks the bridge, on a side connection, whether THIS
    request is queued on the write gate, and says so on stderr -- while the
    request itself keeps waiting and still returns its own result."""
    import bn.transport as transport

    instance = _gate_test_instance(tmp_path)
    monkeypatch.setattr(transport, "choose_instance", lambda instance_id=None, **kw: instance)
    monkeypatch.setattr(transport, "WRITE_GATE_NOTICE_AFTER", 0.05)
    status_answered = threading.Event()

    def answer(request):
        if request["op"] == "write_gate_status":
            result = {"kind": "write_gate_status", "request_id": request["params"]["request_id"],
                      "waiting": True, "holder": holder}
            status_answered.set()
            return result
        # The queued write: answers only after the notice went out.
        assert status_answered.wait(timeout=5.0), "no write_gate_status question was asked"
        time.sleep(0.05)
        return {"stdout": "1\n"}

    sent = _scripted_bridge_sockets(monkeypatch, instance, answer)

    response = send_request("py_exec", params={"code": "print(1)"}, timeout=30)

    assert response["result"] == {"stdout": "1\n"}
    assert [p["op"] for p in sent] == ["py_exec", "write_gate_status"]
    assert sent[1]["params"] == {"request_id": sent[0]["id"]}
    assert sent[1].get("idle_probe") is True  # the question never asks itself
    err = capsys.readouterr().err
    assert expected in err
    assert "BN_NO_WAIT=1" in err


def test_quick_answer_or_unqueued_request_prints_no_notice(tmp_path, monkeypatch, capsys):
    import bn.transport as transport

    instance = _gate_test_instance(tmp_path)
    monkeypatch.setattr(transport, "choose_instance", lambda instance_id=None, **kw: instance)
    monkeypatch.setattr(transport, "WRITE_GATE_NOTICE_AFTER", 0.05)

    def answer(request):
        if request["op"] == "write_gate_status":
            # A slow READ is not queued on the gate: nothing to report.
            return {"kind": "write_gate_status", "request_id": request["params"]["request_id"],
                    "waiting": False, "holder": {"op": "refresh", "elapsed_seconds": 3.0}}
        time.sleep(0.2)
        return {"text": "ok"}

    sent = _scripted_bridge_sockets(monkeypatch, instance, answer)
    send_request("decompile", params={"identifier": "main"}, timeout=30)

    assert [p["op"] for p in sent] == ["decompile", "write_gate_status"]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("value, expected", [("1", True), ("yes", True), ("0", False), ("", False)])
def test_bn_no_wait_marks_the_envelope(tmp_path, monkeypatch, value, expected):
    """#976: BN_NO_WAIT=1 asks the bridge to refuse a write with `busy:` rather
    than queue it; unset, the envelope carries no `no_wait` key at all."""
    import bn.transport as transport

    instance = _gate_test_instance(tmp_path)
    monkeypatch.setattr(transport, "choose_instance", lambda instance_id=None, **kw: instance)
    monkeypatch.setenv("BN_NO_WAIT", value)
    sent = _scripted_bridge_sockets(monkeypatch, instance, lambda request: {})

    send_request("py_exec", params={"code": "1"}, timeout=30)

    assert ("no_wait" in sent[0]) is expected
    if expected:
        assert sent[0]["no_wait"] is True


def test_list_instances_trusts_live_socket_even_with_stale_pid(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    socket_path = tmp_path / "bn-live.sock"
    server = _Server(str(socket_path), _Handler)
    thread = threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True)
    thread.start()

    registry_path.write_text(
        json.dumps(
            {
                "pid": 111,
                "socket_path": str(socket_path),
                "plugin_name": "bn_agent_bridge",
                "plugin_version": "0.1.0",
            }
        ),
        encoding="utf-8",
    )

    try:
        instances = list_instances()

        assert len(instances) == 1
        assert instances[0].pid == 111
        assert registry_path.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_list_instances_reads_fixed_registry_path(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    pid = os.getpid()
    socket_path = tmp_path / "bn-fixed.sock"
    server = _Server(str(socket_path), _Handler)
    thread = threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True)
    thread.start()

    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            {
                "pid": pid,
                "socket_path": str(socket_path),
                "plugin_name": "bn_agent_bridge",
                "plugin_version": "0.1.0",
            }
        ),
        encoding="utf-8",
    )

    try:
        instances = list_instances()

        assert len(instances) == 1
        assert instances[0].pid == pid
        assert instances[0].registry_path == registry_path
    finally:
        server.shutdown()
        server.server_close()


def _create_live_instance(tmp_path, instance_id, *, subdir="instances"):
    """Helper: start a mock server and write a registry file, return server.

    The socket lives at tmp_path root (NOT under instances_dir()) so gc's
    orphan sweep can't touch it; server_close() unlinks it on teardown.
    """
    inst_dir = tmp_path / subdir
    inst_dir.mkdir(parents=True, exist_ok=True)
    socket_path = tmp_path / f"bn-inst-{instance_id}.sock"
    server = _Server(str(socket_path), _Handler)
    thread = threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True)
    thread.start()
    registry_path = inst_dir / f"{instance_id}.json"
    registry_path.write_text(
        json.dumps({
            "pid": os.getpid(),
            "socket_path": str(socket_path),
            "plugin_name": "bn_agent_bridge",
            "plugin_version": "0.1.0",
            "instance_id": instance_id,
        }),
        encoding="utf-8",
    )
    return server


def test_list_instances_discovers_instance_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    srv_a = _create_live_instance(tmp_path, "aaaa1111")
    srv_b = _create_live_instance(tmp_path, "bbbb2222")
    try:
        instances = list_instances()
        ids = {inst.instance_id for inst in instances}
        assert "aaaa1111" in ids
        assert "bbbb2222" in ids
        assert len(instances) >= 2
    finally:
        srv_a.shutdown()
        srv_a.server_close()
        srv_b.shutdown()
        srv_b.server_close()


def test_choose_instance_by_id(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    srv_a = _create_live_instance(tmp_path, "aaaa1111")
    srv_b = _create_live_instance(tmp_path, "bbbb2222")
    try:
        inst = choose_instance("bbbb2222", auto_start=False)
        assert inst.instance_id == "bbbb2222"

        inst = choose_instance("aaaa1111", auto_start=False)
        assert inst.instance_id == "aaaa1111"
    finally:
        srv_a.shutdown()
        srv_a.server_close()
        srv_b.shutdown()
        srv_b.server_close()


def test_choose_instance_by_default_selects_fixed_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    pid = os.getpid()
    socket_path = tmp_path / "bn-default.sock"
    server = _Server(str(socket_path), _Handler)
    thread = threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True)
    thread.start()

    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            {
                "pid": pid,
                "socket_path": str(socket_path),
                "plugin_name": "bn_agent_bridge",
                "plugin_version": "0.1.0",
            }
        ),
        encoding="utf-8",
    )

    srv = _create_live_instance(tmp_path, "aaaa1111")
    try:
        inst = choose_instance("default", auto_start=False)
        assert inst.instance_id is None
        assert inst.registry_path == registry_path
    finally:
        server.shutdown()
        server.server_close()
        srv.shutdown()
        srv.server_close()


def test_choose_instance_requires_id_when_multiple_instances_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    srv_a = _create_live_instance(tmp_path, "aaaa1111")
    srv_b = _create_live_instance(tmp_path, "bbbb2222")
    try:
        with pytest.raises(BridgeError, match="Multiple Binary Ninja bridge instances are running") as exc:
            choose_instance(auto_start=False)
        message = str(exc.value)
        assert "-i/--instance <id>" in message
        assert "aaaa1111" in message
        assert "bbbb2222" in message
    finally:
        srv_a.shutdown()
        srv_a.server_close()
        srv_b.shutdown()
        srv_b.server_close()


def test_choose_instance_no_match_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    srv = _create_live_instance(tmp_path, "aaaa1111")
    try:
        with pytest.raises(BridgeError, match="No bridge instance found with id: missing"):
            choose_instance("missing", auto_start=False)
    finally:
        srv.shutdown()
        srv.server_close()


def test_list_instances_prunes_stale_in_instances_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    stale_socket = inst_dir / "bn-stale-inst.sock"
    stale_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale_server.bind(str(stale_socket))
    stale_server.listen(1)
    stale_server.close()

    registry_path = inst_dir / "deadbeef.json"
    registry_path.write_text(
        json.dumps({
            "pid": os.getpid(),
            "socket_path": str(stale_socket),
            "plugin_name": "bn_agent_bridge",
            "plugin_version": "0.1.0",
            "instance_id": "deadbeef",
        }),
        encoding="utf-8",
    )

    try:
        instances = list_instances()
        assert not any(inst.instance_id == "deadbeef" for inst in instances)
        assert not registry_path.exists()
        # The dead socket is swept alongside its registry.
        assert not stale_socket.exists()
    finally:
        stale_socket.unlink(missing_ok=True)


def test_choose_instance_no_auto_start_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    with pytest.raises(BridgeError, match="No running Binary Ninja bridge instances found"):
        choose_instance(auto_start=False)


def test_spawn_instance_rejects_duplicate_id(monkeypatch, tmp_path):
    from bn.transport import BridgeInstance

    existing = BridgeInstance(
        pid=123,
        socket_path=tmp_path / "existing.sock",
        registry_path=tmp_path / "existing.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_id="aaaa1111",
    )
    monkeypatch.setattr("bn.transport.list_instances", lambda **kwargs: [existing])

    with pytest.raises(BridgeError, match="Bridge instance already exists with id: aaaa1111"):
        spawn_instance("aaaa1111")


def test_spawn_instance_starts_new_instance_when_other_instances_exist(monkeypatch, tmp_path):
    from bn.transport import BridgeInstance

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    existing = BridgeInstance(
        pid=123,
        socket_path=tmp_path / "existing.sock",
        registry_path=tmp_path / "existing.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_id="aaaa1111",
    )
    created = BridgeInstance(
        pid=456,
        socket_path=tmp_path / "new.sock",
        registry_path=bridge_registry_path("newid"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_id="newid",
    )
    bridge_registry_path("newid").parent.mkdir(parents=True, exist_ok=True)
    bridge_registry_path("newid").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("bn.transport.list_instances", lambda **kwargs: [existing])
    monkeypatch.setattr("bn.transport._find_bn_agent", lambda: ["bn-agent"])
    monkeypatch.setattr("bn.transport._load_instance", lambda path, **kwargs: created)

    popen_calls = []

    class _FakePopen:
        pid = 456

        def __init__(self, cmd, **kwargs):
            popen_calls.append({"cmd": cmd, **kwargs})

    monkeypatch.setattr("bn.transport.subprocess.Popen", _FakePopen)

    inst = spawn_instance("newid")

    assert inst.instance_id == "newid"
    assert popen_calls[0]["cmd"] == ["bn-agent", "--instance-id=newid"]


def test_spawn_instance_reports_exit_code_and_log_when_child_dies(monkeypatch, tmp_path):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport.list_instances", lambda **kwargs: [])
    monkeypatch.setattr("bn.transport._find_bn_agent", lambda: ["bn-agent"])

    class _FakePopen:
        pid = 456

        def __init__(self, cmd, **kwargs):
            # Write to the log file handle just like a crashing child would.
            kwargs["stdout"].write(
                "Traceback (most recent call last):\nImportError: no module named binaryninja\n"
            )

        def poll(self):
            return 3

    monkeypatch.setattr("bn.transport.subprocess.Popen", _FakePopen)

    with pytest.raises(BridgeError) as excinfo:
        spawn_instance("deadkid")

    msg = str(excinfo.value)
    assert "exited with code 3" in msg
    assert "ImportError: no module named binaryninja" in msg
    log = instances_dir() / "deadkid.log"
    assert str(log) in msg
    assert "[bn-cli]" not in msg
    assert "[bn-cli]" not in log.read_text()


@pytest.mark.parametrize("child_output", ["", "startup error\n"])
@pytest.mark.parametrize("kept", [False, True])
def test_spawn_instance_terminates_child_on_registration_timeout(
    monkeypatch, tmp_path, kept, child_output,
):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport.list_instances", lambda **kwargs: [])
    monkeypatch.setattr("bn.transport._find_bn_agent", lambda: ["bn-agent"])
    instances_dir().mkdir(parents=True, exist_ok=True)
    log = instances_dir() / "slowkid.log"
    previous = "earlier bridge\n"
    log.write_text(previous)
    if kept:
        bridge_registry_path("slowkid").write_text("{not json")
        monkeypatch.setattr("bn.transport._load_instance", lambda *a, **kw: None)

    lifecycle: list[str] = []

    class _FakePopen:
        pid = 456

        def __init__(self, cmd, **kwargs):
            pass

        def poll(self):
            return None

        def terminate(self):
            lifecycle.append("terminate")
            # The child can flush its first message on termination.
            if child_output:
                with log.open("a") as stream:
                    stream.write(child_output)

        def wait(self, timeout=None):
            lifecycle.append("wait")
            return 0

        def kill(self):  # pragma: no cover - only reached if wait() raised
            lifecycle.append("kill")

    monkeypatch.setattr("bn.transport.subprocess.Popen", _FakePopen)

    with pytest.raises(BridgeError, match="did not register within .* and was terminated") as exc:
        spawn_instance("slowkid", timeout=0.05, poll_interval=0.01)

    assert lifecycle[:2] == ["terminate", "wait"]
    message = str(exc.value)
    assert "BN_SPAWN_TIMEOUT=0.05s" in message
    assert "earlier bridge" not in message
    prefix = previous if kept else ""
    if child_output:
        assert f"Check {log}" in message
        assert log.read_text() == prefix + child_output
    else:
        assert str(log) not in message
        text = log.read_text()
        assert text.startswith(f"{prefix}\n[bn-cli] Auto-started bn-agent")
        assert text.count("did not register within 0.05s") == 1
        assert "A registry file" not in text


@pytest.mark.parametrize("failure", ["deadline", "observer", "interrupt"])
def test_spawn_instance_reaps_child_when_registration_wait_raises(monkeypatch, tmp_path, failure):
    # #916: every exception escaping the registration wait used to bypass the
    # reap, leaving a real child that never registered alive in its own session,
    # invisible to `instance list/find/gc` and `session stop`. Spawn a REAL
    # child so "reaped" is the kernel's answer, not a fake's bookkeeping.
    import subprocess as real_subprocess

    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(transport, "list_instances", lambda **kwargs: [])
    monkeypatch.setattr(
        transport,
        "_find_bn_agent",
        lambda: [sys.executable, "-c", "import time; time.sleep(60)"],
    )
    spawned: list[real_subprocess.Popen] = []
    real_popen = real_subprocess.Popen

    def recording_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(transport.subprocess, "Popen", recording_popen)
    # A registry file under the id makes the wait consult the observer.
    instances_dir().mkdir(parents=True, exist_ok=True)
    bridge_registry_path("sample-1").write_text("{}", encoding="utf-8")

    def observer(*args, **kwargs):
        if failure == "deadline":
            time.sleep(0.3)  # outlive the deadline; the NEXT check raises
            return
        if failure == "observer":
            raise OSError("registry read failed")
        raise KeyboardInterrupt

    monkeypatch.setattr(transport, "_load_instance", observer)
    expected = {
        "deadline": (BridgeError, r"did not register within 0.2s .*BN_SPAWN_TIMEOUT=0.2s"),
        "observer": (OSError, "registry read failed"),
        "interrupt": (KeyboardInterrupt, None),
    }[failure]

    try:
        with pytest.raises(expected[0], match=expected[1]):
            spawn_instance("sample-1", timeout=0.2, poll_interval=0.01)
        assert len(spawned) == 1
        # Reaped by the spawner itself: poll() answers without us waiting.
        assert spawned[0].poll() is not None
    finally:
        for proc in spawned:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


_SPAWN_WAIT_DRIVER = """
import inspect, os, signal, sys, time
import bn.transport as transport

pidfile, mode, signum = sys.argv[1], sys.argv[2], int(sys.argv[3])
before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP))
transport.list_instances = lambda **kwargs: []
transport._find_bn_agent = lambda: [sys.executable, "-c", "import time; time.sleep(60)"]
real_popen = transport.subprocess.Popen

def recording_popen(*args, **kwargs):
    proc = real_popen(*args, **kwargs)
    with open(pidfile, "w") as stream:
        stream.write(str(proc.pid))
    if mode == "popen":
        # The child is running and Popen has not returned: the CLI's owner
        # has not been entered yet.
        os.kill(os.getpid(), signum)
    return proc

transport.subprocess.Popen = recording_popen

# Act exactly on one statement of `_spawn_instance_unlocked`: deliver the
# signal, or raise the KeyboardInterrupt a REAL SIGINT would raise there.
triggers = {
    "defer": ("unwind.defer()", "signal"),
    "close-ki": ("log_file.close()", "interrupt"),
    "restore-ki": ("unwind.restore()", "interrupt"),
}
if mode in triggers:
    statement, action = triggers[mode]
    code = transport._spawn_instance_unlocked.__code__
    lines, first = inspect.getsourcelines(transport._spawn_instance_unlocked)
    target = first + max(i for i, text in enumerate(lines) if text.strip() == statement)

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == target:
            if action == "interrupt":
                raise KeyboardInterrupt
            os.kill(os.getpid(), signum)
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code is code else None

    sys.settrace(tracer)

timeout = 1.0 if mode in ("defer", "restore-ki") else 60
try:
    transport.spawn_instance("sample-1", timeout=timeout, poll_interval=0.05)
except transport.BridgeError as exc:
    print("spawn failed:", exc)
except KeyboardInterrupt:
    # A host that survives the interrupt (a REPL, a Client user) must still
    # die of its own SIGTERM afterwards.
    after = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP))
    print("restored:", after == before, flush=True)
    os.kill(os.getpid(), signum)
    time.sleep(5)
    print("survived its own signal", flush=True)
"""


@pytest.mark.parametrize("mode, signum", [
    ("external", signal.SIGTERM),  # during the registration wait
    ("external", signal.SIGHUP),
    ("popen", signal.SIGTERM),     # child started, owner not yet entered
    ("defer", signal.SIGTERM),     # at the top of the reaping finally
    ("close-ki", signal.SIGTERM),  # KeyboardInterrupt at the log close after Popen
    ("restore-ki", signal.SIGTERM),  # KeyboardInterrupt before restore() runs
])
def test_signal_during_spawn_reaps_child_and_still_kills_cli(tmp_path, mode, signum):
    # #916 review: Python's default SIGTERM/SIGHUP action runs no `finally`, so
    # a harness timeout or a closed terminal while the CLI waited for its child
    # to register left that never-registering child alive in its own session.
    # The same orphan followed from a signal in either edge of the owner: while
    # Popen was returning, or on entry to the finally's `unwind.defer()`, which
    # let the exception skip the reap. In every window the CLI must reap the
    # child and then still die OF the signal, as it would have without the fix.
    # A KeyboardInterrupt in a host that catches it must not leave the host
    # deaf to its own SIGTERM: at the log close the dispositions are restored,
    # and handlers left behind by one that skips restore() hand the signal on.
    pidfile = tmp_path / "child.pid"
    env = {**os.environ, "BN_CACHE_DIR": str(tmp_path / "cache")}
    cli = subprocess.Popen(
        [sys.executable, "-c", _SPAWN_WAIT_DRIVER, str(pidfile), mode, str(int(signum))],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    child_pid = None
    try:
        deadline = time.monotonic() + 30
        while not (pidfile.exists() and pidfile.read_text()):
            assert time.monotonic() < deadline, "the driver never spawned its child"
            time.sleep(0.02)
        child_pid = int(pidfile.read_text())
        if mode == "external":
            time.sleep(0.3)  # well inside the registration wait
            cli.send_signal(signum)
        cli.wait(timeout=15)

        output = cli.stdout.read().decode(errors="replace")
        assert cli.returncode == -signum, output
        if mode == "close-ki":
            assert "restored: True" in output, output
        if mode == "restore-ki":
            # restore() never ran, so the host died through the leftover
            # handler handing its SIGTERM to the default action.
            assert "restored: False" in output, output
        # The CLI waited on its own child before re-raising the signal, so the
        # pid is gone rather than a zombie or a reparented orphan.
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        child_pid = None
    finally:
        if cli.poll() is None:
            cli.kill()
            cli.wait(timeout=5)
        if child_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)


_LEAKED_HANDLER_DRIVER = """
import inspect, os, signal, sys, time
import bn.transport as transport

pidfile, mode = sys.argv[1], sys.argv[2]
transport.list_instances = lambda **kwargs: []
transport._find_bn_agent = lambda: [sys.executable, "-c", "import time; time.sleep(60)"]
real_popen = transport.subprocess.Popen

def recording_popen(*args, **kwargs):
    proc = real_popen(*args, **kwargs)
    with open(pidfile, "a") as stream:
        stream.write(f"{proc.pid}\\n")
    return proc

transport.subprocess.Popen = recording_popen

# First spawn: a KeyboardInterrupt at `unwind.restore()` leaves its handlers
# installed, and the host catches it. In "recorded" mode a SIGTERM reaches the
# reaping cleanup first, where it is only recorded, never re-delivered.
code = transport._spawn_instance_unlocked.__code__
lines, first = inspect.getsourcelines(transport._spawn_instance_unlocked)

def line_of(statement):
    return first + max(i for i, text in enumerate(lines) if text.strip() == statement)

interrupt_at = line_of("unwind.restore()")
signal_at = line_of("if owned and proc is not None and proc.poll() is None:")

def local(frame, event, arg):
    if event == "line" and frame.f_lineno == signal_at and mode == "recorded":
        os.kill(os.getpid(), signal.SIGTERM)
    if event == "line" and frame.f_lineno == interrupt_at:
        sys.settrace(None)
        raise KeyboardInterrupt
    return local

sys.settrace(lambda frame, event, arg: local if frame.f_code is code else None)
try:
    transport.spawn_instance("sample-1", timeout=0.5, poll_interval=0.05)
except (transport.BridgeError, KeyboardInterrupt) as exc:
    print("first spawn ended:", type(exc).__name__, flush=True)
sys.settrace(None)

# Second spawn in the same host. "signal": the test SIGTERMs it during the
# wait. "complete": it times out, and the host reports its dispositions.
timeout = {"signal": 60, "complete": 0.5, "recorded": 3}[mode]
try:
    transport.spawn_instance("sample-2", timeout=timeout, poll_interval=0.05)
except transport.BridgeError as exc:
    print("second spawn failed:", type(exc).__name__, flush=True)
print("dispositions after second spawn: SIG_DFL",
      signal.getsignal(signal.SIGTERM) is signal.SIG_DFL,
      signal.getsignal(signal.SIGHUP) is signal.SIG_DFL, flush=True)
"""


@pytest.mark.parametrize("mode", ["signal", "complete", "recorded"])
def test_spawn_after_a_leaked_handler_still_reaps_its_child(tmp_path, mode):
    # #992 item 4: a KeyboardInterrupt that skips `restore()` leaves the first
    # spawn's handler installed. The next spawn in that host saw a non-default
    # disposition, took it for the host's own and installed nothing, so a
    # SIGTERM in its registration wait reached the stale handler, which
    # re-delivered at once: the host died with the second child still running.
    # Adopting the leftover must also hand back SIG_DFL once the second spawn
    # is done ("complete"), and must not drop a signal the leftover recorded
    # and never re-delivered: the host dies of it, as the leftover would have
    # made it on the next signal ("recorded").
    pidfile = tmp_path / "children.pid"
    env = {**os.environ, "BN_CACHE_DIR": str(tmp_path / "cache")}
    cli = subprocess.Popen(
        [sys.executable, "-c", _LEAKED_HANDLER_DRIVER, str(pidfile), mode],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )

    def recorded_pids() -> list[int]:
        return [int(line) for line in pidfile.read_text().split()] if pidfile.exists() else []

    try:
        if mode == "signal":
            deadline = time.monotonic() + 30
            while len(recorded_pids()) < 2:
                assert cli.poll() is None, cli.stdout.read().decode(errors="replace")
                assert time.monotonic() < deadline, "the driver never started its second child"
                time.sleep(0.02)
            time.sleep(0.3)  # well inside the second registration wait
            cli.send_signal(signal.SIGTERM)
        cli.wait(timeout=15)

        output = cli.stdout.read().decode(errors="replace")
        assert "first spawn ended: KeyboardInterrupt" in output, output
        if mode == "complete":
            assert cli.returncode == 0, output
            assert "dispositions after second spawn: SIG_DFL True True" in output, output
        else:
            assert cli.returncode == -signal.SIGTERM, output
        if mode == "recorded":
            # Delivered before a second child was started for nothing.
            assert len(recorded_pids()) == 1, output
        for pid in recorded_pids():
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        if cli.poll() is None:
            cli.kill()
            cli.wait(timeout=5)
        for pid in recorded_pids():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def test_named_spawn_refuses_live_owner_missed_by_initial_discovery(monkeypatch, tmp_path):
    # #916: `bn -i sample-1 load` first looks with NORMAL discovery, which hides
    # a live bridge whose socket is not reachable yet. The spawn path must look
    # again with include_unreachable under the spawn lock and refuse the id,
    # never start a second bridge under it.
    from bn.transport import BridgeInstance

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    live_owner = BridgeInstance(
        pid=os.getpid(),
        socket_path=tmp_path / "sample-1.sock",
        registry_path=tmp_path / "sample-1.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0",
        started_at=None,
        meta={},
        instance_id="sample-1",
        unreachable=True,
    )
    monkeypatch.setattr(
        "bn.transport.list_instances",
        lambda **kwargs: [live_owner] if kwargs.get("include_unreachable") else [],
    )

    def no_spawn(*args, **kwargs):  # pragma: no cover - reached only on regression
        raise AssertionError("spawned a second bridge under an occupied id")

    monkeypatch.setattr("bn.transport.subprocess.Popen", no_spawn)

    with pytest.raises(BridgeError, match="already exists with id: sample-1"):
        choose_instance("sample-1", spawn_missing_named=True)


def test_choose_instance_spawn_missing_named_spawns_new(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    spawned = {}
    sentinel = object()

    def fake_spawn(instance_id, **kwargs):
        spawned["id"] = instance_id
        return sentinel

    monkeypatch.setattr("bn.transport.spawn_instance", fake_spawn)

    # opt-in (the `bn load` path): a missing named id is spawned, not an error.
    result = choose_instance("brandnew", spawn_missing_named=True)
    assert result is sentinel
    assert spawned["id"] == "brandnew"

    # default: a missing named id still fails fast, and the error points the way.
    with pytest.raises(
        BridgeError,
        match="session start /path/to/binary --instance-id brandnew",
    ) as exc:
        choose_instance("brandnew")
    assert "No bridge instance found with id: brandnew" in str(exc.value)


@contextlib.contextmanager
def _registered_hint_bridge(cache_root, socket_path):
    """A real socket with an independently supplied bridge identity."""
    registry = cache_root / "instances" / "demo.json"
    registry.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": os.getpid(), "instance_id": "demo",
        "socket_path": str(socket_path), "instance_token": "hint-token",
    }
    registry.write_text(json.dumps(payload), encoding="utf-8")
    server = _Server(str(socket_path), _Handler)
    server.bridge_identity = {
        "instance_id": "demo", "pid": os.getpid(), "token": "hint-token",
    }
    threading.Thread(
        target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True,
    ).start()
    try:
        yield server, registry, payload
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Requires kernel peer pid")
def test_missing_instance_points_at_the_registry_that_holds_it_996(tmp_path, monkeypatch):
    """The export is backed by a live socket, not a file or process argv."""
    import shlex
    from bn import transport

    default_root = tmp_path / "default root"  # export must quote the space
    private = tmp_path / "private"
    monkeypatch.setattr(transport, "default_cache_home", lambda: default_root)
    monkeypatch.setattr(transport, "_agent_cache_dirs_for", lambda instance_id: [])
    monkeypatch.setenv("BN_CACHE_DIR", str(private))

    with _registered_hint_bridge(default_root, tmp_path / _PROBE_SOCK) as (
        server, registry, payload,
    ):
        with pytest.raises(BridgeError) as exc:
            choose_instance("demo")
        message = str(exc.value)
        assert message.startswith("No bridge instance found with id: demo")
        assert f"searched {private / 'instances'}" in message
        assert f"export BN_CACHE_DIR={shlex.quote(str(default_root))} " in message
        assert "Start one with" not in message
        assert len(server.requests) == 1
        probe = server.requests[0]
        assert probe["op"] == "write_gate_status"
        assert probe["idle_probe"] is True
        assert "target" not in probe

        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        for stale in (
            json.dumps({**payload, "pid": dead.pid}), "{}", "not json",
            json.dumps({**payload, "instance_id": "other"}),
            json.dumps({**payload, "pid": True}),
            json.dumps({**payload, "pid": 2**80}),
            json.dumps({**payload, "socket_path": None}),
            json.dumps({**payload, "socket_path": str(tmp_path / "absent.sock")}),
            json.dumps({**payload, "instance_token": None}),
            json.dumps({**payload, "instance_token": "retired-token"}),
            json.dumps({**payload, **_identity(ticks_delta=1)}),
        ):
            registry.write_text(stale, encoding="utf-8")
            with pytest.raises(BridgeError) as exc:
                choose_instance("demo")
            assert "export BN_CACHE_DIR" not in str(exc.value), stale
            assert "Start one with" in str(exc.value), stale
            assert registry.read_text(encoding="utf-8") == stale
            assert server.socket.fileno() != -1

        with pytest.raises(BridgeError) as exc:
            choose_instance("other")
        assert "Start one with" in str(exc.value)
        assert "BN_CACHE_DIR is set, and it scopes the instance registry" in str(exc.value)


@pytest.mark.parametrize("failure", ["timeout", "wrapped", "mid-response"])
def test_missing_instance_probe_timeout_never_advises_duplicate_start(
    tmp_path, monkeypatch, failure
):
    from bn import transport

    default_root = tmp_path / "default"
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "private"))
    monkeypatch.setattr(transport, "default_cache_home", lambda: default_root)
    monkeypatch.setattr(transport, "_agent_cache_dirs_for", lambda instance_id: [])
    registry = default_root / "instances" / "demo.json"
    registry.parent.mkdir(parents=True)
    document = json.dumps({
        "pid": os.getpid(), "instance_id": "demo",
        "socket_path": str(tmp_path / "busy.sock"),
        "instance_token": "hint-token",
    })
    registry.write_text(document, encoding="utf-8")

    def timeout(*args, **kwargs):
        assert kwargs["timeout"] == 0.2
        assert kwargs["require_peer_pid"] is True
        assert kwargs["idle_probe"] is True
        if failure == "timeout":
            raise TimeoutError("busy")
        try:
            raise TimeoutError("busy")
        except TimeoutError as exc:
            message = (
                "failed mid-response after 10 bytes"
                if failure == "mid-response" else "Timed out waiting for bridge"
            )
            raise BridgeError(message) from exc

    monkeypatch.setattr(transport, "_send_request_to_instance", timeout)
    with pytest.raises(BridgeError) as exc:
        choose_instance("demo")
    message = str(exc.value)
    assert "may be busy" in message
    assert str(default_root) in message
    assert "Wait and retry" in message
    assert "Start one with" not in message
    assert "session start" not in message
    assert "export BN_CACHE_DIR" not in message
    assert registry.read_text(encoding="utf-8") == document


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux process-state inspection")
def test_missing_instance_stopped_bridge_never_advises_duplicate_start(
    tmp_path, monkeypatch,
):
    from bn import transport

    default_root = tmp_path / "default"
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "private"))
    monkeypatch.setattr(transport, "default_cache_home", lambda: default_root)
    monkeypatch.setattr(transport, "_agent_cache_dirs_for", lambda instance_id: [])
    registry = default_root / "instances" / "demo.json"
    registry.parent.mkdir(parents=True)
    socket_path = tmp_path / _PROBE_SOCK
    bridge = subprocess.Popen(
        [
            sys.executable, "-c",
            "import os, signal, socket, sys, time; "
            "sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); "
            "sock.bind(sys.argv[1]); sock.listen(); "
            "print('ready', flush=True); os.kill(os.getpid(), signal.SIGSTOP); "
            "time.sleep(60)",
            str(socket_path),
        ],
        stdout=subprocess.PIPE,
    )
    try:
        assert bridge.stdout.readline() == b"ready\n"
        waited_pid, status = os.waitpid(bridge.pid, os.WUNTRACED)
        assert waited_pid == bridge.pid and os.WIFSTOPPED(status)
        document = json.dumps({
            "pid": bridge.pid, "instance_id": "demo",
            "socket_path": str(socket_path), "instance_token": "hint-token",
        })
        registry.write_text(document, encoding="utf-8")

        assert transport._registry_names_live_bridge(registry, "demo") is None
        with pytest.raises(BridgeError) as exc:
            choose_instance("demo")
        message = str(exc.value)
        assert "may be busy or stopped" in message
        assert str(default_root) in message
        assert "resume the bridge if stopped" in message
        assert "timed out" not in message
        assert "Start one with" not in message
        assert "session start" not in message
        assert "export BN_CACHE_DIR" not in message
        assert registry.read_text(encoding="utf-8") == document
        assert socket_path.exists()
        assert transport._process_state(bridge.pid) in {"T", "t"}
    finally:
        if bridge.poll() is None:
            bridge.send_signal(signal.SIGCONT)
            bridge.terminate()
        bridge.wait(timeout=5)
        bridge.stdout.close()
        socket_path.unlink(missing_ok=True)


def test_verified_registry_hint_takes_precedence_over_busy_candidate(tmp_path, monkeypatch):
    from bn import transport

    busy_root = tmp_path / "busy"
    verified_root = tmp_path / "verified"
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "private"))
    monkeypatch.setattr(transport, "default_cache_home", lambda: busy_root)
    monkeypatch.setattr(
        transport, "_agent_cache_dirs_for", lambda instance_id: [verified_root]
    )
    monkeypatch.setattr(
        transport, "_registry_names_live_bridge",
        lambda registry, instance_id: None if registry.parent.parent == busy_root else True,
    )

    message = transport.instance_not_found_message("demo", "Start one with: bn session start")
    assert f"export BN_CACHE_DIR={verified_root}" in message
    assert "may be busy" not in message
    assert "Start one with" not in message


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Requires kernel peer pid")
@pytest.mark.parametrize("argv", [
    b"/venv/bin/bn-agent\0--instance-id\0demo\0",
    b"/venv/bin/bn-agent\0--instance-id=demo\0",
    b"/usr/bin/python3\0/public/headless.py\0--instance-id=demo\0",
])
@pytest.mark.parametrize("relative", [False, True])
def test_missing_instance_found_through_a_running_bridges_environment_996(
    tmp_path, monkeypatch, argv, relative,
):
    """Hand-launched bridges work too; a relative cache uses the process cwd."""
    from bn import transport

    default_root = tmp_path / "default"
    bridge_cwd = tmp_path / "bridge-cwd"
    elsewhere = bridge_cwd / "rel" if relative else tmp_path / "elsewhere"
    bridge_cwd.mkdir()
    proc = tmp_path / "proc"
    entry = proc / str(os.getpid())
    entry.mkdir(parents=True)
    entry.joinpath("cmdline").write_bytes(argv)
    cache_value = b"rel" if relative else os.fsencode(elsewhere)
    entry.joinpath("environ").write_bytes(b"HOME=/h\0BN_CACHE_DIR=" + cache_value + b"\0")
    entry.joinpath("cwd").symlink_to(bridge_cwd)
    # An unrelated process can locate a candidate root; it cannot prove a bridge.
    decoy = proc / "4343"
    decoy.mkdir()
    decoy.joinpath("environ").write_bytes(b"BN_CACHE_DIR=/nowhere\0")
    monkeypatch.setattr(transport, "_PROC_ROOT", proc)
    monkeypatch.setattr(transport, "default_cache_home", lambda: default_root)
    monkeypatch.delenv("BN_CACHE_DIR", raising=False)
    monkeypatch.setattr(transport, "cache_home", lambda: default_root)
    monkeypatch.setattr(transport, "instances_dir", lambda: default_root / "instances")

    with _registered_hint_bridge(elsewhere, tmp_path / _PROBE_SOCK):
        assert set(transport._agent_cache_dirs_for("demo")) == {elsewhere, Path("/nowhere")}
        message = transport.instance_not_found_message("demo", "Start one.")
        assert f"export BN_CACHE_DIR={elsewhere}" in message
        assert "Start one." not in message
        # Cmdline is not evidence, nor is it needed to locate the registry.
        entry.joinpath("cmdline").unlink()
        assert f"export BN_CACHE_DIR={elsewhere}" in transport.instance_not_found_message(
            "demo", "Start one.",
        )


@pytest.mark.parametrize("endpoint", ["absent", "bound", "unresponsive", "foreign"])
def test_registry_export_rejects_decoy_argv_1020(tmp_path, monkeypatch, endpoint):
    """Even real decoy argv cannot vouch for an absent, inert or foreign socket."""
    from bn import transport

    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "private"))
    monkeypatch.setattr(transport, "default_cache_home", lambda: elsewhere)
    monkeypatch.setattr(transport, "_agent_cache_dirs_for", lambda instance_id: [])
    registry = elsewhere / "instances" / "demo.json"
    registry.parent.mkdir(parents=True)
    socket_path = tmp_path / _PROBE_SOCK
    decoy = subprocess.Popen([
        sys.executable, "-c", "import time; time.sleep(60)",
        "bn-agent", "--instance-id", "demo",
    ])
    payload = {
        "pid": decoy.pid, "instance_id": "demo",
        "socket_path": str(socket_path), "instance_token": "hint-token",
    }
    registry.write_text(json.dumps(payload), encoding="utf-8")
    try:
        with contextlib.ExitStack() as stack:
            if endpoint == "foreign":
                server, registry, _ = stack.enter_context(
                    _registered_hint_bridge(elsewhere, socket_path),
                )
                registry.write_text(json.dumps(payload), encoding="utf-8")
            elif endpoint != "absent":
                listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
                listener.bind(str(socket_path))
                if endpoint == "unresponsive":
                    listener.listen()
                    # The right pid without a protocol reply is also insufficient.
                    payload["pid"] = os.getpid()
                    registry.write_text(json.dumps(payload), encoding="utf-8")
            message = transport.instance_not_found_message("demo", "Start one.")
            assert "export BN_CACHE_DIR" not in message
            if endpoint == "unresponsive":
                assert "Start one." not in message
            else:
                assert "Start one." in message
            assert json.loads(registry.read_text(encoding="utf-8")) == payload
            if endpoint == "foreign":
                assert server.requests == []  # kernel peer mismatch: no request sent
    finally:
        decoy.terminate()
        decoy.wait(timeout=5)
        socket_path.unlink(missing_ok=True)


@pytest.mark.parametrize("evidence", ["unavailable", "unreadable", "malformed", "wrong_identity"])
def test_registry_export_requires_peer_and_response_identity_1020(
    tmp_path, monkeypatch, evidence,
):
    from bn import transport

    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "private"))
    monkeypatch.setattr(transport, "default_cache_home", lambda: elsewhere)
    monkeypatch.setattr(transport, "_agent_cache_dirs_for", lambda instance_id: [])
    with _registered_hint_bridge(elsewhere, tmp_path / _PROBE_SOCK) as (server, _, _):
        if evidence == "unavailable":
            monkeypatch.delattr(socket, "SO_PEERCRED", raising=False)
        elif evidence in {"unreadable", "malformed"}:
            real_verify = transport._verify_socket_peer_pid

            class UnreadablePeer:
                def getsockopt(self, *args):
                    if evidence == "unreadable":
                        raise OSError("Synthetic peer credentials unavailable")
                    return b"short"

            monkeypatch.setattr(
                transport, "_verify_socket_peer_pid",
                lambda sock, instance, **kwargs: real_verify(UnreadablePeer(), instance, **kwargs),
            )
        else:
            server.bridge_identity = {**server.bridge_identity, "instance_id": "other"}
        message = transport.instance_not_found_message("demo", "Start one.")
        assert "export BN_CACHE_DIR" not in message
        assert "Start one." in message
        if evidence != "wrong_identity":
            assert server.requests == []


def test_lone_unassociated_instance_is_named_on_stderr_996(tmp_path, monkeypatch, capsys):
    """#996: a lone instance answers from any cwd. When its registry does not
    list the caller's project root that is disclosed once on stderr; an
    associated instance, or an explicitly named one, says nothing."""
    from bn import transport

    monkeypatch.chdir(tmp_path)
    root = str(transport.project_root())
    instance = transport.BridgeInstance(
        pid=1, socket_path=tmp_path / "demo.sock", registry_path=tmp_path / "demo.json",
        plugin_name="bn_agent_bridge", plugin_version="0", started_at=None,
        instance_id="demo", meta={"project_roots": ["/some/other/project"]},
    )
    monkeypatch.setattr(transport, "list_instances", lambda **kw: [instance])
    monkeypatch.setattr(transport, "_unassociated_noted", set())

    assert choose_instance() is instance
    assert choose_instance() is instance
    err = capsys.readouterr().err
    assert err.count("note: using the only running instance demo") == 1
    assert f"not associated with {root}" in err

    assert choose_instance("demo") is instance
    instance.meta = {"project_roots": [root]}
    monkeypatch.setattr(transport, "_unassociated_noted", set())
    assert choose_instance() is instance
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------------------
# #84 — instance-id validation (path traversal)
# ---------------------------------------------------------------------------


def test_validate_instance_id_accepts_safe_basenames():
    for good in ("abc123", "goal-v1", "my_inst.2", "A.B-C_9", "default"):
        assert validate_instance_id(good) == good


@pytest.mark.parametrize(
    "bad",
    [
        "../evil",
        "../../tmp/evil",
        "/abs/path",
        "a/b",
        "a\\b",
        ".",
        "..",
        "",
        "has space",
        "weird;id",
    ],
)
def test_validate_instance_id_rejects_traversal_and_separators(bad):
    with pytest.raises(BridgeError, match="Invalid instance id|non-empty"):
        validate_instance_id(bad)


# --- #608: one owner for the instance-id grammar ----------------------------
# The grammar lives only in bn.paths; transport.validate_instance_id is a
# ValueError -> BridgeError wrapper that also keeps the socket-length budget
# check. These guards fail if the wrapper drifts in what it accepts, in the
# exception type it raises, or in the message it reports.

_INSTANCE_ID_GRAMMAR = [
    ("abc123", True),
    ("goal-v1", True),
    ("my_inst.2", True),
    ("A.B-C_9", True),
    ("default", True),
    ("../evil", False),
    ("../../tmp/evil", False),
    ("/abs/path", False),
    ("a/b", False),
    ("a\\b", False),
    (".", False),
    ("..", False),
    ("", False),
    ("has space", False),
    ("weird;id", False),
]


@pytest.mark.parametrize("instance_id, accepted", _INSTANCE_ID_GRAMMAR)
def test_instance_id_grammar_agrees_between_paths_and_transport(instance_id, accepted, tmp_path, monkeypatch):
    from bn.paths import validate_instance_id as paths_validate

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    if accepted:
        assert paths_validate(instance_id) == instance_id
        assert validate_instance_id(instance_id) == instance_id
        return
    # Value side: ValueError. CLI side: BridgeError (a RuntimeError, so these
    # two `pytest.raises` cannot both be satisfied by one type).
    with pytest.raises(ValueError, match="Invalid instance id|non-empty") as paths_exc:
        paths_validate(instance_id)
    with pytest.raises(BridgeError) as transport_exc:
        validate_instance_id(instance_id)
    # Wrapper fidelity: the CLI-facing message is the canonical one, verbatim.
    assert str(transport_exc.value) == str(paths_exc.value)


def test_spawn_instance_rejects_traversal_id_before_any_fs(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    # Must raise before spawning anything; no files outside instances_dir().
    popen_called = {"n": 0}
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: popen_called.__setitem__("n", popen_called["n"] + 1))
    with pytest.raises(BridgeError, match="Invalid instance id"):
        spawn_instance("../../tmp/evil")
    assert popen_called["n"] == 0
    # No escaped registry/socket/log created anywhere under tmp_path's parent.
    assert not (tmp_path.parent / "tmp" / "evil.json").exists()


def test_choose_instance_rejects_traversal_id(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    with pytest.raises(BridgeError, match="Invalid instance id"):
        choose_instance("../escape")


# --- #523: bridge path boundary validates instance ids too ------------------
# The CLI validates ids before spawning, but a bridge started directly
# (bn-agent --instance-id) reaches bridge_socket_path/bridge_registry_path with
# a raw id. Those helpers must reject a traversal/absolute/empty id before it is
# joined into a filesystem path, so no bridge files land outside instances_dir().


@pytest.mark.parametrize("bad", ["../evil", "../../tmp/evil", "/abs/id", "a/b", "a\\b", ".", "..", "", "safe\n", "\nsafe"])
def test_bridge_path_helpers_reject_unsafe_instance_id(bad, tmp_path, monkeypatch):
    from bn.paths import bridge_registry_path as reg, bridge_socket_path as sock

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="Invalid instance id|non-empty"):
        reg(bad)
    with pytest.raises(ValueError, match="Invalid instance id|non-empty"):
        sock(bad)


def test_bridge_path_helpers_accept_generated_and_legacy_ids(tmp_path, monkeypatch):
    import secrets

    from bn.paths import (
        bridge_registry_path as reg,
        bridge_socket_path as sock,
        cache_home,
        instances_dir,
    )

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    # A normal generated id (secrets.token_hex) must pass and stay inside instances_dir().
    gen = secrets.token_hex(4)
    assert reg(gen) == instances_dir() / f"{gen}.json"
    assert sock(gen) == instances_dir() / f"{gen}.sock"
    # The legacy GUI fixed pair (instance_id=None) is exempt from validation.
    assert reg(None) == cache_home() / "bn_agent_bridge.json"
    assert sock(None) == cache_home() / "bn_agent_bridge.sock"


# ---------------------------------------------------------------------------
# #92 — spawn pid verification + stop-teardown convergence
# ---------------------------------------------------------------------------


class _FakeProc:
    def __init__(self, pid, *, on_start=None):
        self.pid = pid
        self._terminated = False
        if on_start is not None:
            on_start()

    def poll(self):
        return None

    def terminate(self):
        self._terminated = True

    def kill(self):
        self._terminated = True

    def wait(self, timeout=None):
        return 0


def test_spawn_rejects_registry_owned_by_other_pid(tmp_path, monkeypatch):
    # The registry that appears is owned by a DIFFERENT pid than our child:
    # spawn must reap our child and refuse, not return a stranger's bridge (#92).
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr("bn.transport._find_bn_agent", lambda: ["/bin/true"])

    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    socket_path = tmp_path / "bn-pidtest.sock"
    server = _Server(str(socket_path), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()

    other_pid = os.getpid()  # a live pid that is NOT our spawned child's pid
    our_child_pid = 2_000_000_000  # implausible, definitely != other_pid

    def write_registry():
        (inst_dir / "racer.json").write_text(
            json.dumps({
                "pid": other_pid,
                "socket_path": str(socket_path),
                "plugin_name": "bn_agent_bridge",
                "instance_id": "racer",
            }),
            encoding="utf-8",
        )

    # Construct the fake child LAZILY (when Popen is called inside spawn), so the
    # racer registry is written DURING the spawn wait, not at test-setup time.
    holder = {}

    def fake_popen(*a, **k):
        holder["proc"] = _FakeProc(our_child_pid, on_start=write_registry)
        return holder["proc"]

    monkeypatch.setattr("subprocess.Popen", fake_popen)

    try:
        with pytest.raises(BridgeError, match="already owned by another process"):
            spawn_instance("racer")
        assert holder["proc"]._terminated  # our orphan child was reaped
    finally:
        server.shutdown()
        server.server_close()


def test_wait_for_teardown_converges_when_process_and_registry_gone(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    from bn.transport import BridgeInstance

    inst = BridgeInstance(
        pid=2_000_000_001,  # not a live pid
        socket_path=tmp_path / "gone.sock",
        registry_path=tmp_path / "gone.json",  # never created -> _load_instance None
        plugin_name="bn_agent_bridge",
        plugin_version="0",
        started_at=None,
        meta={},
        instance_id="gone",
    )
    assert wait_for_teardown(inst, timeout=1.0) is True


def test_wait_for_teardown_times_out_while_live(tmp_path, monkeypatch):
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    from bn.transport import BridgeInstance

    socket_path = tmp_path / "bn-live.sock"
    server = _Server(str(socket_path), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    reg = tmp_path / "live.json"
    reg.write_text(
        json.dumps({"pid": os.getpid(), "socket_path": str(socket_path), "instance_id": "live"}),
        encoding="utf-8",
    )
    inst = BridgeInstance(
        pid=os.getpid(),  # this test process is alive
        socket_path=socket_path,
        registry_path=reg,
        plugin_name="bn_agent_bridge",
        plugin_version="0",
        started_at=None,
        meta={},
        instance_id="live",
    )
    try:
        assert wait_for_teardown(inst, timeout=0.3) is False
    finally:
        server.shutdown()
        server.server_close()


def test_resolve_timeout_per_op_default_applies_only_without_env(monkeypatch):
    """#321: load/refresh raise their no-env default client timeout so a long
    one-time analysis isn't abandoned at the 600s read-op default -- but an
    explicit BN_REQUEST_TIMEOUT still wins, and the disable sentinels still
    disable."""
    from bn.transport import _resolve_timeout, REFRESH_REQUEST_TIMEOUT, DEFAULT_REQUEST_TIMEOUT

    # no env -> the per-op default applies (the larger refresh value), not 600s
    monkeypatch.delenv("BN_REQUEST_TIMEOUT", raising=False)
    assert _resolve_timeout(None, default=REFRESH_REQUEST_TIMEOUT) == REFRESH_REQUEST_TIMEOUT
    assert _resolve_timeout(None) == DEFAULT_REQUEST_TIMEOUT          # unchanged for normal ops
    # explicit env wins over the per-op default
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "42.5")
    assert _resolve_timeout(None, default=REFRESH_REQUEST_TIMEOUT) == 42.5
    # disable sentinel still disables, regardless of the per-op default
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "0")
    assert _resolve_timeout(None, default=REFRESH_REQUEST_TIMEOUT) is None
    # an explicit per-call timeout overrides everything
    monkeypatch.delenv("BN_REQUEST_TIMEOUT", raising=False)
    assert _resolve_timeout(5.0, default=REFRESH_REQUEST_TIMEOUT) == 5.0


def test_send_request_load_refresh_use_larger_default(tmp_path, monkeypatch, request_clock):
    """#321: send_request with a larger default_timeout (the load/refresh path)
    applies it to the socket when BN_REQUEST_TIMEOUT is unset."""
    from bn.transport import REFRESH_REQUEST_TIMEOUT

    monkeypatch.delenv("BN_REQUEST_TIMEOUT", raising=False)
    instance = _make_instance(tmp_path)
    instance.meta["capabilities"] = {"refresh_target_gate": True}
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)
    fake_socket = _make_timeout_probe_socket()
    monkeypatch.setattr("bn.transport.socket.socket", lambda *args, **kwargs: fake_socket())

    send_request("refresh", default_timeout=REFRESH_REQUEST_TIMEOUT)
    assert set(fake_socket.timeouts) == {REFRESH_REQUEST_TIMEOUT}


# -- private project associations -----------------------------------------
import bn.transport as _t
from pathlib import Path as _Path


def _mk_inst(iid, *, roots=None, meta=None):
    payload = dict(meta or {})
    if roots is not None:
        payload["project_roots"] = roots
    return _t.BridgeInstance(
        pid=1,
        socket_path=_Path("/x.sock"),
        registry_path=_Path("/x.json"),
        plugin_name="p",
        plugin_version="v",
        started_at=None,
        meta=payload,
        instance_id=iid,
    )


def test_resolve_from_project_roots_picks_unique_live_instance(monkeypatch, tmp_path):
    root = tmp_path / "project"
    (root / ".git").mkdir(parents=True)
    monkeypatch.chdir(root)
    live = _mk_inst("abcd", roots=[str(root)])

    assert _t._resolve_from_project_roots([_mk_inst("ef01"), live]) is live


def test_resolve_from_project_roots_ignores_missing_or_malformed_metadata(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)

    assert _t._resolve_from_project_roots([
        _mk_inst("none1"),
        _mk_inst("bad1", meta={"project_roots": "not-a-list"}),
        _mk_inst("bad2", roots=[str(tmp_path), 7]),
    ]) is None


def test_resolve_from_project_roots_fails_closed_on_multiple_matches(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    first = _mk_inst("aaaa", roots=[str(tmp_path)])
    second = _mk_inst("bbbb", roots=[str(tmp_path)])

    with pytest.raises(_t.BridgeError, match="Multiple.*associated"):
        _t._resolve_from_project_roots([first, second])


def test_resolve_from_project_roots_keeps_nested_repositories_isolated(
    monkeypatch, tmp_path
):
    outer = tmp_path / "outer"
    inner = outer / "vendor" / "inner"
    (outer / ".git").mkdir(parents=True)
    (inner / ".git").mkdir(parents=True)
    monkeypatch.chdir(inner)

    assert _t._resolve_from_project_roots([
        _mk_inst("outer1", roots=[str(outer)]),
        _mk_inst("inner1", roots=[str(inner)]),
    ]).instance_id == "inner1"


def test_send_request_still_lets_the_env_override_win_for_a_single_request(
    monkeypatch, tmp_path
):
    import bn.transport as transport

    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "5")
    instance = _make_instance(tmp_path)
    seen: list[float | None] = []
    monkeypatch.setattr(transport, "choose_instance", lambda *a, **k: instance)
    monkeypatch.setattr(
        transport,
        "_send_request_to_instance",
        lambda inst, op, **kwargs: seen.append(kwargs["timeout"])
        or {"ok": True, "result": {}},
    )

    send_request("target_info", timeout=0.5)

    assert seen and 4.0 < seen[0] <= 5.0


def test_send_request_forwards_a_preresolved_budget_without_re_expanding_it(
    monkeypatch, tmp_path
):
    """A paginating caller resolves BN_REQUEST_TIMEOUT once, then hands down the
    shrinking remainder. Re-resolving here restores the full env value and lets a
    multi-page collection overrun its own declared end-to-end budget."""
    import bn.transport as transport

    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "5")
    instance = _make_instance(tmp_path)
    seen: list[float | None] = []
    selection: list[float | None] = []

    def choose(instance_id=None, **kwargs):
        selection.append(kwargs.get("timeout"))
        return instance

    monkeypatch.setattr(transport, "choose_instance", choose)
    monkeypatch.setattr(
        transport,
        "_send_request_to_instance",
        lambda inst, op, **kwargs: seen.append(kwargs["timeout"])
        or {"ok": True, "result": {}},
    )

    send_request("target_info", timeout=0.5, resolved=True)

    assert seen and 0 < seen[0] <= 0.5
    assert selection and 0 < selection[0] <= 0.5


def test_send_request_to_instance_does_not_re_resolve_a_preresolved_budget(
    monkeypatch, tmp_path, request_clock
):
    import bn.transport as transport

    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "600")
    instance = _make_instance(tmp_path)
    fake_socket = _make_timeout_probe_socket()
    monkeypatch.setattr(
        transport.socket, "socket", lambda *args, **kwargs: fake_socket()
    )

    transport._send_request_to_instance(
        instance, "ping", timeout=0.25, resolved=True, connect_retries=1
    )

    assert set(fake_socket.timeouts) == {0.25}


def test_send_request_to_instance_refuses_non_dict_params_853(tmp_path, monkeypatch):
    # #853: a non-None, non-dict `params` must be refused at the client side
    # rather than silently coerced to {}, mirroring the bridge-side guard added
    # in #773. No shipped caller passes a non-dict today, but the refusal must
    # fire so the contract is enforced rather than silently corrected.
    import bn.transport as transport

    instance = _make_instance(tmp_path)
    monkeypatch.setattr(transport, "_process_state", lambda pid: "S")

    for bad_params in ([], "x", 42, True):
        with pytest.raises(BridgeError, match="params must be a JSON object"):
            transport._send_request_to_instance(
                instance, "ping", params=bad_params, connect_retries=1
            )


# --------------------------------------------------------------------------
# #694: the spawn budget is separate from the request budget
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("route", "request_timeout", "registration"), [
    ("session", None, 4.0),
    ("auto", 600.0, 4.0),
    ("named", 3600.0, 4.0),
    ("auto", 3.5, 0.5),
    ("named", 3.5, 0.5),
])
def test_spawn_wait_has_its_own_budget_but_respects_request_deadline(
    tmp_path, monkeypatch, capsys, route, request_timeout, registration,
):
    # #1108: a queued start spends all but one second of its budget
    # waiting. The child still gets four seconds unless #694's end-to-end
    # request deadline is tighter. No real sleeps or competing processes.
    import bn.transport as transport

    class Clock:
        now = 0.0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.now = round(self.now + seconds, 6)

    clock = Clock()

    def contend(fd, operation):
        if operation != transport.fcntl.LOCK_UN and clock.now < 3:
            raise BlockingIOError

    class NeverRegisters:
        pid = 456

        def __init__(self, *args, **kwargs):
            assert clock.now == 3.0

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout):
            return 0

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("BN_SPAWN_TIMEOUT", "4")
    monkeypatch.setattr(transport, "time", clock)
    monkeypatch.setattr(transport.fcntl, "flock", contend)
    monkeypatch.setattr(transport, "list_instances", lambda **kwargs: [])
    monkeypatch.setattr(transport, "_find_bn_agent", lambda: ["bn-agent"])
    monkeypatch.setattr(transport.subprocess, "Popen", NeverRegisters)

    with pytest.raises(BridgeError) as exc:
        if route == "session":
            spawn_instance("wanted")
        else:
            choose_instance(
                "wanted" if route == "named" else None,
                spawn_missing_named=True, timeout=request_timeout,
            )

    assert clock.now == 3.0 + registration
    message = str(exc.value)
    assert f"did not register within {registration:g}s" in message
    assert "BN_SPAWN_TIMEOUT=4s" in message
    assert "waited 3.00s for the bridge spawn lock" in message
    if registration < 4.0:
        assert "BN_REQUEST_TIMEOUT" in message
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "bn: waiting for another bridge spawn to finish (2s)\n"


def test_malformed_spawn_timeout_is_rejected_before_spawning(monkeypatch):
    import bn.transport as transport

    monkeypatch.setenv("BN_SPAWN_TIMEOUT", "soon")
    monkeypatch.setattr(transport, "list_instances", lambda **kwargs: [])
    monkeypatch.setattr(
        transport,
        "_auto_spawn_locked",
        lambda *a, **kw: pytest.fail("must not spawn on a malformed budget"),
    )

    with pytest.raises(BridgeError, match="BN_SPAWN_TIMEOUT"):
        choose_instance(timeout=600.0)


def test_spawn_lock_gets_resolved_timeout_without_charging_registration(monkeypatch):
    import bn.transport as transport

    monkeypatch.setenv("BN_SPAWN_TIMEOUT", "3.25")
    now = 0.0
    seen = []

    @contextlib.contextmanager
    def queued(timeout):
        nonlocal now
        seen.append(timeout)
        now += timeout - 1
        yield now

    monkeypatch.setattr(transport.time, "monotonic", lambda: now)
    monkeypatch.setattr(transport, "_spawn_lock", queued)
    monkeypatch.setattr(
        transport, "_spawn_instance_unlocked",
        lambda instance_id, *, timeout, **kw: seen.append(timeout) or "spawned",
    )

    assert spawn_instance("named1") == "spawned"
    assert seen == [3.25, 3.25]


# --------------------------------------------------------------------------
# #694: durable identity + ATOMIC signalling
#
# A registry pid is not an identity, and a /proc check followed by os.kill is not
# atomic: the verified process can exit and its pid be recycled in between. The
# bridge records (boot id, pid, start ticks) -- boot id because start ticks are
# unique only within one boot while registries live in a persistent cache -- and
# the CLI pins the pid with a pidfd, verifies identity THROUGH the pin, and sends
# every signal of a teardown through that same pin.
# --------------------------------------------------------------------------


def _pidfd_available() -> bool:
    from bn.proc_identity import PIDFD_AVAILABLE

    return PIDFD_AVAILABLE


def _identity(*, ticks_delta=0, boot=None, omit_boot=False, omit_ticks=False):
    """A recorded identity for THIS process, optionally tampered with."""
    from bn.proc_identity import boot_id, process_start_ticks

    payload = {}
    if not omit_ticks:
        payload["pid_start_ticks"] = process_start_ticks(os.getpid()) + ticks_delta
    if not omit_boot:
        payload["boot_id"] = boot if boot is not None else boot_id()
    return payload


def _registry_payload(socket_path, *, pid, identity=None, instance_id=None):
    payload = {
        "pid": pid,
        "socket_path": str(socket_path),
        "plugin_name": "bn_agent_bridge",
        "plugin_version": "0.1.0",
        "instance_token": "identity-token",
    }
    payload.update(identity or {})
    if instance_id is not None:
        payload["instance_id"] = instance_id
    return payload


def _sleeper(*, ignore_sigterm=False):
    """A real child process to pin and signal."""
    program = "import time; time.sleep(30)"
    if ignore_sigterm:
        program = (
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(30)\n"
        )
    return subprocess.Popen(
        [sys.executable, "-c", program],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_identity_payload_records_boot_id_and_start_ticks():
    from bn.proc_identity import boot_id, identity_payload, process_start_ticks

    assert identity_payload() == {
        "pid_start_ticks": process_start_ticks(os.getpid()),
        "boot_id": boot_id(),
    }


def test_identity_verdict_requires_both_boot_id_and_start_ticks():
    from bn.proc_identity import identity_verdict

    live = os.getpid()

    assert identity_verdict(_identity(), live) == "proven"
    assert identity_verdict(_identity(ticks_delta=1), live) == "mismatch"
    # A registry that predates this boot is positively stale: start ticks count
    # from boot, so an old (pid, ticks) pair can collide with a fresh process --
    # and registries live in a persistent cache dir across reboots.
    assert (
        identity_verdict(_identity(boot="00000000-0000-4000-8000-000000000000"), live)
        == "mismatch"
    )
    # Half an identity proves nothing, so older registries stay unproven.
    assert identity_verdict(_identity(omit_boot=True), live) == "unrecorded"
    assert identity_verdict(_identity(omit_ticks=True), live) == "unrecorded"
    assert identity_verdict({}, live) == "unrecorded"
    for bad_ticks in (True, "12345", -1, None):
        assert (
            identity_verdict({"pid_start_ticks": bad_ticks, "boot_id": "b"}, live)
            == "unrecorded"
        )
    for bad_boot in (True, 7, "", "   ", None):
        assert (
            identity_verdict({"pid_start_ticks": 1, "boot_id": bad_boot}, live)
            == "unrecorded"
        )


class _FakePin:
    """Stand-in for a pidfd pin, so the signalling policy is testable anywhere.

    The pidfd wrappers are a property of the interpreter build (the
    python-build-standalone runtime uv installs has none), and the safety policy
    -- verify once, send every escalation signal through THAT pin, send nothing
    when unproven -- must be exercised regardless. One native integration test
    below covers the real syscall path where it exists.
    """

    def __init__(self, pid, verdict="proven", error=None):
        self.pid = pid
        self.fd = 4242
        self._verdict = verdict
        self._error = error
        self.sent: list[int] = []
        self.closed = False

    def verdict(self, payload):
        assert not self.closed, "verdict() after close(): the pin must stay open"
        return self._verdict

    def send(self, sig):
        assert not self.closed, "send() after close(): the pin must stay open"
        if self._error is not None:
            raise self._error
        self.sent.append(sig)

    def close(self):
        self.closed = True


def _fake_pin(monkeypatch, **kwargs):
    """Install a fake pin factory; returns (pins_created, call_pids)."""
    import bn.transport as transport

    pins: list[_FakePin] = []
    pids: list[int] = []

    def factory(pid):
        pids.append(pid)
        pin = _FakePin(pid, **kwargs)
        pins.append(pin)
        return pin

    monkeypatch.setattr(transport, "pin_process", factory)
    return pins, pids


def _instance(tmp_path, *, pid=4321, meta=None):
    from bn.transport import BridgeInstance

    return BridgeInstance(
        pid=pid,
        socket_path=tmp_path / "child.sock",
        registry_path=tmp_path / "child.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta=_identity() if meta is None else meta,
        instance_id="child1",
        instance_token="t",
    )


def test_bridge_signal_sends_term_then_kill_through_one_verified_pin(
    tmp_path, monkeypatch
):
    # The escalation must hold ONE pin: reopening between SIGTERM and SIGKILL is a
    # second check-then-act window, and after SIGTERM the process can be a zombie
    # whose identity re-read would look unprovable.
    pins, pids = _fake_pin(monkeypatch)

    with transport_module().BridgeProcessSignal(_instance(tmp_path)) as signaller:
        assert signaller.refusal is None
        assert signaller.send(signal.SIGTERM) is None
        assert signaller.send(signal.SIGKILL) is None

    assert pids == [4321]                     # pinned exactly once
    assert len(pins) == 1
    assert pins[0].sent == [signal.SIGTERM, signal.SIGKILL]
    assert pins[0].closed is True             # released with the context manager


@pytest.mark.parametrize(
    "verdict, expected",
    [
        ("mismatch", "does not match the pinned process"),
        ("unrecorded", "no verifiable process identity"),
    ],
)
def test_bridge_signal_refuses_and_sends_nothing_when_unproven(
    tmp_path, monkeypatch, verdict, expected
):
    pins, _ = _fake_pin(monkeypatch, verdict=verdict)

    with transport_module().BridgeProcessSignal(_instance(tmp_path)) as signaller:
        assert signaller.refusal is not None and expected in signaller.refusal
        assert expected in (signaller.send(signal.SIGTERM) or "")
        assert expected in (signaller.send(signal.SIGKILL) or "")

    assert pins[0].sent == []                 # nothing was signalled at all
    assert pins[0].closed is True             # and the fd was not leaked


def test_bridge_signal_refuses_when_the_pid_cannot_be_pinned(tmp_path, monkeypatch):
    # Covers both "pid is gone" and "no pidfd on this interpreter": with no atomic
    # pin, falling back to os.kill would reintroduce the reuse race, so nothing is
    # signalled.
    import bn.transport as transport
    from bn.proc_identity import PinUnavailable

    def refuse(pid):
        raise PinUnavailable(f"pid {pid} is not running, so there is nothing to signal")

    monkeypatch.setattr(transport, "pin_process", refuse)

    with transport.BridgeProcessSignal(_instance(tmp_path)) as signaller:
        assert signaller.refusal is not None
        assert "refusing to signal pid 4321" in signaller.refusal
        assert "not running" in signaller.refusal
        assert signaller.send(signal.SIGKILL) == signaller.refusal


def test_bridge_signal_refuses_without_an_atomic_primitive(tmp_path, monkeypatch):
    import bn.proc_identity as proc_identity
    import bn.transport as transport

    monkeypatch.setattr(proc_identity, "PIDFD_AVAILABLE", False)
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("no unpinned signal"))
    monkeypatch.setattr(
        transport, "identity_verdict",
        lambda *a: pytest.fail("no check-then-signal identity fallback"),
    )

    with transport.BridgeProcessSignal(_instance(tmp_path)) as signaller:
        assert signaller.refusal is not None
        assert "provides no pidfd" in signaller.refusal
        assert signaller.send(signal.SIGTERM) is not None
        assert signaller.send(signal.SIGKILL) is not None


def test_bridge_signal_reports_a_process_that_exited_before_delivery(
    tmp_path, monkeypatch
):
    _fake_pin(monkeypatch, error=ProcessLookupError())

    with transport_module().BridgeProcessSignal(_instance(tmp_path)) as signaller:
        assert signaller.refusal is None
        reason = signaller.send(signal.SIGTERM)

    assert reason is not None and "exited before the signal was delivered" in reason


def test_bridge_signal_reports_a_permission_failure(tmp_path, monkeypatch):
    _fake_pin(monkeypatch, error=PermissionError(1, "Operation not permitted"))

    with transport_module().BridgeProcessSignal(_instance(tmp_path)) as signaller:
        reason = signaller.send(signal.SIGKILL)

    assert reason is not None and "failed to signal pid 4321" in reason


def test_bridge_signal_refuses_after_its_pin_is_released(tmp_path, monkeypatch):
    pins, _ = _fake_pin(monkeypatch)
    signaller = transport_module().BridgeProcessSignal(_instance(tmp_path))
    signaller.close()

    reason = signaller.send(signal.SIGTERM)

    assert reason is not None and "already released" in reason
    assert pins[0].sent == []


def transport_module():
    import bn.transport as transport

    return transport


@pytest.mark.skipif(
    not _pidfd_available(),
    reason="this interpreter exposes no pidfd wrappers (os.pidfd_open)",
)
def test_bridge_signal_native_pidfd_delivers_and_reuses_the_same_fd(tmp_path):
    # The one integration test over the real syscalls: everything above proves the
    # policy, this proves the primitive is wired correctly where it exists.
    from bn.proc_identity import boot_id, process_start_ticks
    from bn.transport import BridgeProcessSignal

    proc = _sleeper(ignore_sigterm=True)
    try:
        instance = _instance(
            tmp_path,
            pid=proc.pid,
            meta={
                "pid_start_ticks": process_start_ticks(proc.pid),
                "boot_id": boot_id(),
            },
        )
        with BridgeProcessSignal(instance) as signaller:
            assert signaller.refusal is None
            pinned_fd = signaller._pin._fd
            assert signaller.send(signal.SIGTERM) is None
            time.sleep(0.2)
            assert proc.poll() is None            # SIGTERM ignored on purpose
            assert signaller.send(signal.SIGKILL) is None
            assert signaller._pin._fd == pinned_fd
        assert proc.wait(timeout=5) == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_wait_for_teardown_treats_a_reused_pid_as_gone(tmp_path, monkeypatch):
    # `session stop` escalates when teardown does not converge. With bare
    # liveness a recycled pid never converges, so the escalation fired against a
    # stranger; identity makes the recycled pid read as gone.
    import bn.transport as transport
    from bn.transport import BridgeInstance

    instance = BridgeInstance(
        pid=os.getpid(),
        socket_path=tmp_path / "t.sock",
        registry_path=tmp_path / "t.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta=_identity(ticks_delta=11),
        instance_id="tear1",
        instance_token="t",
    )
    monkeypatch.setattr(transport, "_load_instance", lambda *a, **k: None)

    assert wait_for_teardown(instance, timeout=0.05) is True


class _ContextPin(_FakePin):
    """`_FakePin` as the context manager `bridge_process_alive` holds."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.mark.parametrize("branch", ["unpinned", "pinned"])
def test_wait_for_teardown_treats_an_exited_unreaped_child_as_gone(tmp_path, monkeypatch, branch):
    """#1058 item 7: `session start` spawns the bridge and is its PARENT; after
    hand-back nothing in the CLI waits on it, so when that same CLI shuts the
    bridge down (a preload that failed) the exited child is a zombie. Its pid,
    pidfd and start ticks all still resolve, so a liveness check that stops at
    identity reads it as running and `wait_for_teardown` burns its whole budget
    while the registry has been gone for milliseconds -- the `cleanup error:
    ... timed out waiting for teardown` that `session stop` then contradicts.

    Both branches of `bridge_process_alive` changed, and which one the real
    `pin_process` takes is a property of the interpreter build (pidfd or not),
    so each is forced here: `unpinned` makes the pin unavailable, `pinned`
    hands back a pin whose identity verdict is `proven`. A RUNNING child must
    stay alive on both, or "gone" would be free."""
    import subprocess

    import bn.transport as transport
    from bn.proc_identity import PinUnavailable, boot_id, process_start_ticks
    from bn.transport import BridgeInstance

    def unavailable(pid):
        raise PinUnavailable("no pidfd in this test")

    monkeypatch.setattr(
        transport, "pin_process",
        unavailable if branch == "unpinned" else (lambda pid: _ContextPin(pid, verdict="proven")))

    def instance_for(proc):
        return BridgeInstance(
            pid=proc.pid,
            socket_path=tmp_path / "z.sock",
            registry_path=tmp_path / "z.json",   # never written: registry already gone
            plugin_name="bn_agent_bridge",
            plugin_version="0.1.0",
            started_at=None,
            meta={"pid_start_ticks": process_start_ticks(proc.pid), "boot_id": boot_id()},
            instance_id="zombie1",
            instance_token="t",
        )

    running = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                               start_new_session=True)
    try:
        assert transport.bridge_process_alive(instance_for(running)) is True
    finally:
        running.kill()
        running.wait()

    child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    try:
        instance = instance_for(child)
        deadline = time.monotonic() + 10
        while transport._process_state(child.pid) not in transport._EXITED_STATES:
            assert time.monotonic() < deadline, "child did not exit"
            time.sleep(0.01)
        # Exited, deliberately NOT waited on (poll() would reap it): the pid is
        # still ours, exactly as the CLI leaves its bridge after hand-back.
        assert transport.bridge_process_alive(instance) is False
        assert wait_for_teardown(instance, timeout=0.5) is True
    finally:
        child.wait()


# --------------------------------------------------------------------------
# #694 finding 10: a socket-less registry never reaches normal discovery
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "identity",
    [
        _identity,
        lambda: _identity(ticks_delta=5),
        lambda: _identity(omit_boot=True),
        dict,
    ],
    ids=["proven", "reused-pid", "no-boot-id", "no-identity"],
)
def test_socketless_registry_is_never_listed(tmp_path, monkeypatch, identity):
    # start() binds the socket BEFORE writing the registry, so "registry, no
    # socket" is never a startup window -- such a bridge is irrecoverably
    # unreachable and must not be advertised, whatever its identity says.
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                tmp_path / "gone.sock", pid=os.getpid(), identity=identity()
            )
        ),
        encoding="utf-8",
    )

    assert list_instances() == []


@pytest.mark.parametrize(
    "identity,owner_alive",
    [
        (lambda: _identity(ticks_delta=5), True),
        (lambda: _identity(omit_boot=True), False),
        (dict, False),
    ],
    ids=["reused-pid", "dead-owner-no-boot-id", "dead-owner-no-identity"],
)
def test_socketless_registry_self_heals_on_positive_evidence(
    tmp_path, monkeypatch, identity, owner_alive
):
    # A socket-less record is swept when something PROVES it is litter: the
    # owner is gone, or its recorded identity mismatches (the pid was reused).
    # The two unprovable-but-ALIVE cases this used to sweep are now kept -- that
    # record is the only handle on a live process, and "unrecorded" is what
    # every bridge reports on a platform without /proc -- and they are pinned by
    # test_a_socketless_registry_is_kept_when_its_owner_proves_nothing.
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    if not owner_alive:
        monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                tmp_path / "gone.sock", pid=os.getpid(), identity=identity()
            )
        ),
        encoding="utf-8",
    )

    assert list_instances() == []
    assert not registry_path.exists()


def test_unresponsive_socket_with_identity_mismatch_is_swept(tmp_path, monkeypatch):
    # A crash leaves the socket FILE behind (only a clean stop unlinks it). A
    # failing probe alone stays non-destructive -- a busy bridge may not accept in
    # time -- but a recorded identity that no longer matches is proof the bridge
    # exited and its pid was reused, so the entry goes.
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    socket_path = tmp_path / "stale.sock"
    socket_path.touch()
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                socket_path, pid=os.getpid(), identity=_identity(ticks_delta=7)
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(transport, "_socket_is_live", lambda *a, **k: False)

    assert list_instances() == []
    assert not registry_path.exists()
    assert not socket_path.exists()


def test_unresponsive_socket_of_a_proven_bridge_is_preserved(tmp_path, monkeypatch):
    # The other half of that rule: a live, proven bridge whose accept backlog is
    # full must never be swept by discovery.
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    registry_path = bridge_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    socket_path = tmp_path / "busy.sock"
    socket_path.touch()
    registry_path.write_text(
        json.dumps(
            _registry_payload(socket_path, pid=os.getpid(), identity=_identity())
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(transport, "_socket_is_live", lambda *a, **k: False)

    instances = list_instances()

    assert [inst.pid for inst in instances] == [os.getpid()]
    assert instances[0].unreachable is False
    assert registry_path.exists() and socket_path.exists()


def test_socketless_registry_with_proven_owner_is_lifecycle_only(tmp_path, monkeypatch):
    # Hidden from every routing path, but `bn session stop` must still be able to
    # name the live process that is holding memory -- so the record survives for
    # the lifecycle lookup and is marked unreachable.
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    registry_path = instances_dir() / "hidden1.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                tmp_path / "gone.sock",
                pid=os.getpid(),
                identity=_identity(),
                instance_id="hidden1",
            )
        ),
        encoding="utf-8",
    )

    assert list_instances() == []
    assert registry_path.exists()               # not purged while its owner lives

    admin = list_instances(include_unreachable=True)
    assert [inst.instance_id for inst in admin] == ["hidden1"]
    assert admin[0].unreachable is True

    found = transport.find_lifecycle_instance("hidden1")
    assert found is not None and found.unreachable is True
    assert transport.find_lifecycle_instance("nope") is None


def test_socketless_registry_is_purged_once_its_owner_exits(tmp_path, monkeypatch):
    from bn.proc_identity import boot_id, process_start_ticks

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    proc = _sleeper()
    registry_path = instances_dir() / "gone1.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                tmp_path / "gone.sock",
                pid=proc.pid,
                identity={
                    "pid_start_ticks": process_start_ticks(proc.pid),
                    "boot_id": boot_id(),
                },
                instance_id="gone1",
            )
        ),
        encoding="utf-8",
    )
    assert list_instances(include_unreachable=True)[0].instance_id == "gone1"

    proc.kill()
    proc.wait(timeout=5)

    assert list_instances(include_unreachable=True) == []
    assert not registry_path.exists()


def test_spawn_refuses_to_reuse_a_hidden_unreachable_instance_id(tmp_path, monkeypatch):
    # The dangerous interaction of hiding unreachable records: a spawn that cannot
    # see one would bind its socket path, overwrite its registry, and orphan the
    # live process with no record left to stop it.
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    registry_path = instances_dir() / "busy1.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                tmp_path / "gone.sock",
                pid=os.getpid(),
                identity=_identity(),
                instance_id="busy1",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        transport.subprocess,
        "Popen",
        lambda *a, **k: pytest.fail("a duplicate id must be refused before spawning"),
    )

    with pytest.raises(BridgeError, match="already exists with id: busy1"):
        transport._spawn_instance_unlocked("busy1", timeout=5.0)

    assert registry_path.exists()


def test_auto_spawn_never_picks_a_hidden_instance_id(tmp_path, monkeypatch):
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    registry_path = instances_dir() / "aaaa1111.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                tmp_path / "gone.sock",
                pid=os.getpid(),
                identity=_identity(),
                instance_id="aaaa1111",
            )
        ),
        encoding="utf-8",
    )
    # Force the random id generator to collide first, then yield a free one.
    candidates = iter(["aaaa1111", "bbbb2222"])
    monkeypatch.setattr(transport.secrets, "token_hex", lambda n: next(candidates))
    spawned: list[str] = []

    def fake_popen(cmd, **kwargs):
        spawned.append(cmd[-1].removeprefix("--instance-id="))
        raise AssertionError("stop here: the chosen id is what matters")

    monkeypatch.setattr(transport.subprocess, "Popen", fake_popen)

    with pytest.raises(AssertionError, match="stop here"):
        transport._spawn_instance_unlocked(None, timeout=5.0)

    assert spawned == ["bbbb2222"]


def test_send_request_ok_false_with_status_carries_structured_fields(tmp_path, monkeypatch):
    instance = _make_instance(tmp_path)
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            pass

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            pass

        def recv(self, size):
            if not hasattr(self, "_sent"):
                self._sent = True
                request = json.loads(self.payload.decode("utf-8"))
                return json.dumps({
                    "ok": False,
                    "error": "rename did not stick",
                    "status": "verification_failed",
                    "requested": {"new_name": "foo"},
                    "observed": {"new_name": "sub_401000"},
                    "bridge_identity": request["_bridge_identity"],
                }).encode("utf-8")
            return b""

    monkeypatch.setattr("bn.transport.socket.socket", lambda *a, **k: _FakeSocket())

    with pytest.raises(BridgeError) as exc_info:
        send_request("symbol_rename", timeout=5.0)

    assert exc_info.value.status == "verification_failed"
    assert exc_info.value.requested == {"new_name": "foo"}
    assert exc_info.value.observed == {"new_name": "sub_401000"}


def test_send_request_ok_false_without_status_leaves_attrs_none(tmp_path, monkeypatch):
    instance = _make_instance(tmp_path)
    monkeypatch.setattr("bn.transport.choose_instance", lambda instance_id=None, **kw: instance)

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def settimeout(self, timeout):
            pass

        def connect(self, path):
            pass

        def sendall(self, payload):
            self.payload = payload

        def shutdown(self, how):
            pass

        def recv(self, size):
            if not hasattr(self, "_sent"):
                self._sent = True
                request = json.loads(self.payload.decode("utf-8"))
                return json.dumps({
                    "ok": False,
                    "error": "Unknown operation: bogus",
                    "bridge_identity": request["_bridge_identity"],
                }).encode("utf-8")
            return b""

    monkeypatch.setattr("bn.transport.socket.socket", lambda *a, **k: _FakeSocket())

    with pytest.raises(BridgeError) as exc_info:
        send_request("bogus", timeout=5.0)

    assert exc_info.value.status is None
    assert exc_info.value.requested is None
    assert exc_info.value.observed is None

# ---------------------------------------------------------------------------
# #618 — registry socket confinement + spawn log-fd hygiene
# ---------------------------------------------------------------------------
#
# INVENTORY — what in this section's subject is NOT held by anything here.
#
# Everything below pins a rule. This block names what does NOT, so the two
# can be told apart without re-deriving it, and so a guard that can regress
# silently is at least written down somewhere a maintainer will look. Both
# lists were produced by mutating the guard and running the three fenced test
# files (tests/test_transport.py, tests/test_paths.py, tests/test_cli_misc.py);
# GREEN below means nothing in them would notice that guard breaking.
#
# UNPINNED GUARDS — four, and they do NOT carry the same risk:
#
#  1. `_load_instance`'s `expected_record=record_document` at all FOUR
#     `_purge_stale_registry` callsites (the foreign-id, unconfined,
#     missing-socket and dead-socket arms), which makes each arm destroy the
#     document it JUDGED. Mutation: a callsite `path.read_bytes()`, green at
#     each of the four individually and at all four together. DESTRUCTIVE
#     direction: a legitimate re-spawn inside the loader's decision window
#     loses its brand-new registry while its socket keeps serving. Detail
#     block above
#     `test_a_respawn_inside_the_decision_window_keeps_its_registry_and_socket`.
#
#  2. `_process_state`'s `rfind(b")")` comm-skip. Mutation: `find`, green.
#     DESTRUCTIVE direction, and the constructible class is narrower than
#     "any `)` in the name": the token after the FIRST `)` must be exactly
#     `Z`, `X` or `x`, so a basename like `x) Z (y` reads as a zombie while
#     `a)b` parses to `b)` and still reads ALIVE. Where it does fire, a
#     running bridge's record and log become litter on the strength of what
#     an unrelated neighbour happens to be called. Detail block above
#     `test_a_neighbour_the_kernel_names_in_non_utf8_bytes_is_not_an_outage`.
#
#  3. `owner_alive`'s zombie half, `process_state not in {"Z", "X", "x"}`.
#     Mutation: drop it (`owner_alive = _process_alive(pid)`) -- the three
#     fenced files stay GREEN. This one fails SAFE, and that is the whole
#     reason it is listed third rather than first: an unreaped zombie's owner
#     then reads as ALIVE, so its record is RETAINED, not destroyed -- litter
#     rather than data loss. Same category as 1 and 2, opposite risk; a
#     reader who lumps the four together will misjudge which to pin first.
#     The OTHER half of that same predicate -- reading an unknowable state as
#     dead -- is pinned, and destructively, by
#     `test_a_live_owner_whose_state_cannot_be_read_is_not_litter`.
#
#  4. `_socket_path_is_confined`'s failure-direction answer, the
#     `except (OSError, TypeError, ValueError): return False`. Mutation:
#     `return True` -- a resolution failure read as CONFINED -- the three
#     fenced files stay GREEN. INERT here rather than safe by design: the only
#     two inputs that reach the arm on this platform are an embedded NUL
#     (`ValueError`) and an UNPAIRED HIGH surrogate, `\ud800`-`\udbff`
#     (`UnicodeEncodeError`). A LOW surrogate is NOT one of them -- `\udc80`-
#     `\udcff` is how `surrogateescape` carries a raw byte of a name that
#     really exists on disk, it encodes fine, and `9d40491` in this branch
#     turns on exactly that distinction. Such a record is routed to the same
#     fate by the missing-socket arm downstream, so no destruction is
#     constructible from the mutation. It is listed because an inventory that
#     omits a green guard is worth less than no inventory: if some future
#     input makes that arm reachable with a real path, nothing here notices.
#
# For 1 and 2 a pin was written, did not discriminate, and was deleted rather
# than shipped with a docstring claiming a guard it does not hold; both are
# ruled disclosed coverage gaps on the condition that they are named here. 3
# and 4 were each measured by a review lens and are recorded on the same
# terms.
#
# There was a FIFTH, and it is now PINNED rather than listed: `_load_instance`'s
# `TypeError` in `except (OSError, TypeError, ValueError, KeyError,
# json.JSONDecodeError)`. Dropping it left the whole suite green, and unlike 3
# and 4 its direction is DESTRUCTIVE and trivially reachable -- a registry
# document that parses but is not an object (`[1, 2]`, `"hello"`, `123`,
# `true`) raises out of `payload["socket_path"]`, so one such file hid every
# healthy sibling instance behind a raw traceback. A round-32 lens found it in
# this very block's omission; the pin it needed was available and
# discriminating, so it was written instead of disclosed:
# `test_a_registry_that_is_not_a_json_object_does_not_hide_its_siblings`. That
# is the order of preference this block exists to serve -- pin what can be
# pinned, disclose only what cannot.
#
# SAFE OR INERT GREEN GUARDS, named because completeness is the point: a
# mutation of each leaves the fenced files green, and each fails in a
# direction that keeps rather than destroys, so none is a coverage risk in the
# sense 1 and 2 are -- `path_has_bound_socket`'s exact-byte fast path (can
# only weaken a `True` to a `None`, and only `False` authorises an unlink),
# `_socket_probe`'s `nothing_bound=True` on `ENOENT` (there is nothing left to
# unlink), `gc`'s `entry.name.endswith(".json")` skip (the suffix selector
# already answers `None` for a `.json`, so the condition is redundant rather
# than load-bearing), and `src/bn/commands/misc.py::_resolved_out_format`'s
# `if out is None` short circuit.
#
# UNREACHABLE DEFENSIVE CODE — one category, rather than notes scattered
# across two files. No mutation can redden these because no input on this
# platform reaches them; they stay as statements of the contract, and a green
# mutation here is NOT evidence that the line is dead weight:
#   - `_unlink_if_unchanged`'s `if expected is None: return False` -- the byte
#     comparison below it also answers `False` for `None`.
#   - `_unlink_if_unchanged`'s `ValueError` in `except (OSError, ValueError)`
#     -- unreachable, but NOT for the reason an earlier form of this note
#     gave: it is not true that every `registry_path` reaching it comes from
#     a directory scan, because the legacy fixed registry is CONSTRUCTED by
#     `bridge_registry_path()` and does reach this unlink. It is unreachable
#     because neither source can carry an embedded NUL -- a scanned name
#     cannot, and a constructed one derives from the environment, which
#     cannot either. A true conclusion does not get to keep a false reason.
#   - `_socket_path_is_confined`'s `TypeError` in
#     `except (OSError, TypeError, ValueError)`, documented there as "an empty
#     final component" -- on this Python `Path("/").parent.resolve() / ""`
#     answers `/` instead of raising (measured on 3.14.2).
#   - `_process_state`'s `if close < 0: return None`, `if not fields: return
#     None` and `except UnicodeDecodeError: return None` -- each green under
#     mutation and each genuinely unreachable, because everything after the
#     last `)` in `/proc/<pid>/stat` is kernel-written ASCII: the `)` is
#     always there, the fields are always there, and the state character
#     always decodes.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("socket_is_live", [True, False])
def test_load_instance_rejects_socket_outside_cache(tmp_path, monkeypatch, socket_is_live):
    """A registry is DATA: its socket_path must stay under this user's cache.

    Ids are basename-validated when paths are constructed; the payload is not.
    Whatever an out-of-tree registry claims, we must never adopt its socket and
    never let the stale sweep unlink it -- only the registry file under the
    cache is dropped. Both facets matter: a live foreign socket must not be
    connected to, and a dead foreign file must survive our cleanup.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    foreign_socket = tmp_path.parent / f"{tmp_path.name}-outside.sock"
    server = None
    if socket_is_live:
        server = _Server(str(foreign_socket), _Handler)
        threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    else:
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(foreign_socket))
        stale.listen(1)
        stale.close()

    registry_path = inst_dir / "outsider.json"
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                foreign_socket,
                pid=os.getpid(),
                identity=_identity(ticks_delta=1),
                instance_id="outsider",
            )
        ),
        encoding="utf-8",
    )

    try:
        assert not any(inst.instance_id == "outsider" for inst in list_instances())
        assert foreign_socket.exists()      # never unlinked
        assert not registry_path.exists()   # the cache-side record is dropped
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        else:
            foreign_socket.unlink(missing_ok=True)


def test_registry_socket_under_cache_still_loads_and_purges(tmp_path, monkeypatch):
    """#618 control: in-cache sockets are untouched by the confinement check.

    The legacy fixed pair (cache_home()/bn_agent_bridge.json ->
    cache_home()/bn-fixed.sock) must keep resolving, and a dead in-cache socket
    must still be swept together with its registry.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    fixed_socket = tmp_path / "bn-fixed.sock"
    server = _Server(str(fixed_socket), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    fixed_registry = bridge_registry_path()
    fixed_registry.write_text(
        json.dumps(
            _registry_payload(
                fixed_socket, pid=os.getpid(), identity=_identity(), instance_id=None
            )
        ),
        encoding="utf-8",
    )

    stale_socket = inst_dir / "stale1.sock"
    stale_binder = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale_binder.bind(str(stale_socket))
    stale_binder.listen(1)
    stale_binder.close()
    stale_registry = inst_dir / "stale1.json"
    stale_registry.write_text(
        json.dumps(
            _registry_payload(
                stale_socket,
                pid=os.getpid(),
                identity=_identity(ticks_delta=1),
                instance_id="stale1",
            )
        ),
        encoding="utf-8",
    )

    try:
        instances = list_instances()
        assert any(inst.registry_path == fixed_registry for inst in instances)
        assert not any(inst.instance_id == "stale1" for inst in instances)
        assert not stale_registry.exists()
        assert not stale_socket.exists()
    finally:
        server.shutdown()
        server.server_close()
        stale_socket.unlink(missing_ok=True)


def test_load_instance_ignores_a_registry_socket_path_that_cannot_be_resolved(
    tmp_path, monkeypatch
):
    """An unresolvable socket_path is corruption to skip, never a CLI abort.

    ``Path.resolve()`` raises ValueError -- not OSError -- on an embedded NUL, so
    the confinement check must treat it as unconfined instead of letting it
    escape ``_load_instance``/``list_instances``. The owner here is live and its
    identity PROVEN: that is the payload the tolerant loader used to ignore, so
    discovery must still return without raising and must not adopt the record.
    Its FILE stays, because a proven live owner's record is the only handle its
    process has and this arm cannot tell a bogus payload from a layout it read
    wrongly; the dead-owner half is swept, and is pinned separately.
    """
    cache = tmp_path / "cache"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    bystander = outside / "x.sock"
    bystander.write_text("", encoding="utf-8")
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    registry_path = instances_dir() / "nulpath.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                Path(f"{outside}/x\x00y.sock"),
                pid=os.getpid(),
                identity=_identity(),
                instance_id="nulpath",
            )
        ),
        encoding="utf-8",
    )

    assert not any(inst.instance_id == "nulpath" for inst in list_instances())
    assert registry_path.exists()            # refused, not destroyed
    # The other half of the contract: rejecting the payload must not sweep
    # anything the cache does not own.
    assert bystander.exists()
    assert sorted(p.name for p in outside.iterdir()) == ["x.sock"]


def _fds_open_on(path: Path) -> list[str]:
    """Every fd in THIS process that names *path*, read from the fd table."""
    target = str(path)
    found = []
    for entry in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{entry}") == target:
                found.append(entry)
        except OSError:                    # the listing's own fd, already gone
            continue
    return found


@pytest.mark.skipif(not Path("/proc/self/fd").exists(),
                    reason="reads this process's fd table")
def test_spawn_closes_log_on_popen_failure(tmp_path, monkeypatch):
    """A failed Popen must not leak the parent's spawn-log write handle.

    Measured where a leak actually shows -- this process's fd table, inside
    the ``except`` block, while the traceback still holds the frame that owns
    the handle, which is exactly how long an unclosed handle survives.
    """
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(transport, "list_instances", lambda **kwargs: [])
    monkeypatch.setattr(transport, "_find_bn_agent", lambda: ["bn-agent"])

    def raising_popen(*args, **kwargs):
        raise FileNotFoundError("bn-agent: not found")

    monkeypatch.setattr(transport.subprocess, "Popen", raising_popen)

    log_path = instances_dir() / "leaky1.log"
    try:
        transport._spawn_instance_unlocked("leaky1", timeout=5.0)
    except FileNotFoundError:
        leaked = _fds_open_on(log_path)
    else:                                   # pragma: no cover - guard
        pytest.fail("the spawn was supposed to fail")

    assert log_path.exists()                # the log was really opened
    assert leaked == []


@pytest.mark.parametrize("target_exists", [True, False])
def test_load_instance_never_unlinks_a_foreign_symlink_resolving_into_the_cache(
    tmp_path, monkeypatch, target_exists
):
    """Confinement must bound what we UNLINK, not only what we connect to.

    ``unlink`` never follows the final symlink: it deletes the directory entry
    at ``<resolved parent>/<name>``. A registry naming an out-of-cache symlink
    whose TARGET is in-cache therefore resolves "inside" while the stale sweep
    deletes a path outside the cache -- exactly what #618 forbids ("never cause
    unlink of the foreign path"). Both variants matter: a link to a dead
    in-cache socket, and a dangling link.
    """
    cache = tmp_path / "cache"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    in_cache_target = inst_dir / "linked.sock"
    if target_exists:
        binder = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        binder.bind(str(in_cache_target))
        binder.listen(1)
        binder.close()
    foreign_link = outside / "keep-me.sock"
    foreign_link.symlink_to(in_cache_target)

    registry_path = inst_dir / "linked.json"
    registry_path.write_text(
        json.dumps(
            _registry_payload(
                foreign_link,
                pid=os.getpid(),
                # A mismatched identity is what drives discovery into the
                # destructive stale sweep; without it nothing would unlink.
                identity=_identity(ticks_delta=1),
                instance_id="linked",
            )
        ),
        encoding="utf-8",
    )

    assert not any(inst.instance_id == "linked" for inst in list_instances())
    # The whole point: the out-of-cache entry survives the sweep.
    assert foreign_link.is_symlink()
    assert not registry_path.exists()


@pytest.mark.parametrize("bad_socket_path", [
    pytest.param(123, id="int"),
    pytest.param(None, id="null"),
    pytest.param(["/tmp/x.sock"], id="list"),
    pytest.param({"path": "/tmp/x.sock"}, id="object"),
])
def test_load_instance_drops_a_registry_whose_socket_path_is_not_a_string(
    tmp_path, monkeypatch, bad_socket_path
):
    """A wrong-typed payload field is corruption to skip, never a CLI abort.

    ``Path(123)`` raises ``TypeError``, which is not a ``ValueError``, so a
    single hand-edited or truncated registry under the cache used to take down
    every discovery-backed command with a raw traceback. Discovery tolerates a
    malformed registry everywhere else; the TYPE of the malformation must not
    decide whether the CLI survives it.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    (inst_dir / "badtype.json").write_text(
        json.dumps({
            "pid": os.getpid(),
            "socket_path": bad_socket_path,
            "instance_id": "badtype",
            "plugin_name": "bn_agent_bridge",
        }),
        encoding="utf-8",
    )

    # A second, well-formed instance proves the bad record is SKIPPED rather
    # than aborting the sweep before the rest of the directory is read.
    good_socket = inst_dir / "good.sock"
    server = _Server(str(good_socket), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    (inst_dir / "good.json").write_text(
        json.dumps(
            _registry_payload(
                good_socket, pid=os.getpid(), identity=_identity(), instance_id="good"
            )
        ),
        encoding="utf-8",
    )

    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()

    assert [inst.instance_id for inst in instances] == ["good"]


def test_instance_id_grammar_change_moves_both_sides(tmp_path, monkeypatch):
    """#608: one owner means widening the grammar widens BOTH entry points.

    Narrowing cannot tell the copies apart -- the CLI wrapper reaches the paths
    grammar again through ``bridge_socket_path`` and rejects either way.
    Widening can: a second, private regex in the CLI wrapper would keep
    rejecting an id the single owner now accepts.
    """
    import re as _re

    import bn.paths as paths

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "_INSTANCE_ID_RE", _re.compile(r"^[A-Za-z0-9_.+-]+$"))

    assert paths.validate_instance_id("plus+id") == "plus+id"
    assert validate_instance_id("plus+id") == "plus+id"


@pytest.mark.parametrize("hostile", [
    pytest.param("overlong", id="longer-than-PATH_MAX"),
    pytest.param("escaping-symlink", id="symlink-escaping-the-registry-dir"),
    pytest.param("surrogate", id="non-utf8-byte-sequence"),
    pytest.param("empty", id="empty-string"),
    pytest.param("relative", id="relative-path"),
])
def test_hostile_registry_socket_paths_reject_rather_than_crash(
    tmp_path, monkeypatch, hostile
):
    """Confinement must REJECT a hostile socket_path, never abort discovery.

    The property is "rejects cleanly", not "does not adopt": the tolerant
    loader ignored these payloads before the confinement check existed, so
    anything that now raises out of ``list_instances`` has converted a skipped
    record into a dead CLI. Every input the check newly sees is exercised here,
    and each must leave everything outside the cache alone.
    """
    cache = tmp_path / "cache"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    bystander = outside / "bystander.sock"
    bystander.write_text("", encoding="utf-8")
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    if hostile == "overlong":
        socket_path = f"{inst_dir}/{'L' * 9000}.sock"
    elif hostile == "escaping-symlink":
        link = inst_dir / "escape.sock"
        link.symlink_to(bystander)
        socket_path = str(link)
    elif hostile == "surrogate":
        # A lone surrogate is what a non-UTF-8 byte sequence becomes once JSON
        # has decoded it; it survives into a Path and only fails at the syscall.
        socket_path = f"{outside}/\udce9bad.sock"
    elif hostile == "empty":
        socket_path = ""
    else:
        socket_path = "relative.sock"

    registry_path = inst_dir / "hostile.json"
    registry_path.write_text(
        json.dumps({
            "pid": os.getpid(),
            "socket_path": socket_path,
            "instance_id": "hostile",
            "plugin_name": "bn_agent_bridge",
        }),
        encoding="utf-8",
    )

    instances = list_instances()      # must not raise

    assert not any(inst.instance_id == "hostile" for inst in instances)
    assert bystander.exists()
    assert sorted(p.name for p in outside.iterdir()) == ["bystander.sock"]


@pytest.mark.parametrize("raw_pid", [
    pytest.param("10000000000000000000000000000000000000000", id="wider-than-a-C-int"),
    pytest.param("Infinity", id="infinity"),
    pytest.param("-Infinity", id="negative-infinity"),
    pytest.param("0", id="zero-is-our-own-process-group"),
    pytest.param("-1", id="negative-is-a-process-group"),
    pytest.param("true", id="a-json-boolean-is-not-pid-1"),
])
def test_load_instance_drops_a_registry_whose_pid_is_not_a_process_id(
    tmp_path, monkeypatch, raw_pid
):
    """An untrusted pid must never reach a syscall unchecked.

    ``os.kill`` takes a C ``int``: anything wider raises ``OverflowError``,
    which is neither an ``OSError`` nor a ``ValueError``, so one corrupt
    registry took every discovery-backed command down with a traceback.

    The values that do NOT crash are the more dangerous half, because they make
    a record that should have been discarded look ALIVE. Zero and negatives
    address a process GROUP, so ``os.kill(0, 0)`` reports our own group as the
    bridge's owner; and a JSON ``true`` is an ``int`` in Python, so it becomes
    pid 1, which always exists and answers ``EPERM``. All are rejected before
    the probe.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    hostile_socket = inst_dir / "badpid.sock"
    hostile_socket.write_text("", encoding="utf-8")
    (inst_dir / "badpid.json").write_text(
        '{"pid": ' + raw_pid + ', "socket_path": "' + str(hostile_socket) + '",'
        ' "instance_id": "badpid", "plugin_name": "bn_agent_bridge"}',
        encoding="utf-8",
    )

    # A well-formed sibling proves the bad record is SKIPPED, not fatal.
    good_socket = inst_dir / "good.sock"
    server = _Server(str(good_socket), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    (inst_dir / "good.json").write_text(
        json.dumps(
            _registry_payload(
                good_socket, pid=os.getpid(), identity=_identity(), instance_id="good"
            )
        ),
        encoding="utf-8",
    )

    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()

    assert [inst.instance_id for inst in instances] == ["good"]


def _plant_registry(inst_dir, name, **fields):
    """Write a raw registry document, bypassing the well-formed helper."""
    (inst_dir / f"{name}.json").write_text(json.dumps(fields), encoding="utf-8")


def _healthy_sibling(inst_dir):
    """A genuinely live instance, so a dropped record is distinguishable from
    a discovery sweep that died before it got to the rest of the directory."""
    sock = inst_dir / "good.sock"
    server = _Server(str(sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    (inst_dir / "good.json").write_text(
        json.dumps(
            _registry_payload(sock, pid=os.getpid(), identity=_identity(),
                              instance_id="good")
        ),
        encoding="utf-8",
    )
    return server


@pytest.mark.parametrize("raw_socket_path", [
    pytest.param("", id="empty-string"),
    pytest.param(".", id="dot"),
    pytest.param("plain.sock", id="bare-relative-name"),
    pytest.param("./nested/plain.sock", id="explicitly-relative"),
])
def test_a_relative_socket_path_never_resolves_against_the_callers_cwd(
    tmp_path, monkeypatch, raw_socket_path
):
    """The answer must not depend on the directory the CLI was run from.

    Confinement asks whether the path is under the cache, and ``Path("")`` is
    ``Path(".")`` -- so a relative value used to inherit whatever directory
    the CLI happened to be in. Run from inside the cache it passed confinement
    and the record was ADOPTED as a live bridge pointing at a directory. Each
    of these values exists relative to the CWD here, so only the CWD could
    make them resolve; the record's own socket (``relpath.sock``) does not
    exist, and that is the only thing a relative value can now mean.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    (inst_dir / "nested").mkdir()
    # Every row must fail for the RIGHT reason, so each relative value names
    # something that actually exists once resolved against the CWD; otherwise
    # the record would drop on the missing-socket arm and prove nothing.
    (inst_dir / "plain.sock").write_text("", encoding="utf-8")
    (inst_dir / "nested" / "plain.sock").write_text("", encoding="utf-8")
    monkeypatch.chdir(inst_dir)

    _plant_registry(inst_dir, "relpath", pid=os.getpid(),
                    socket_path=raw_socket_path, instance_id="relpath",
                    plugin_name="bn_agent_bridge")
    server = _healthy_sibling(inst_dir)
    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()

    assert [inst.instance_id for inst in instances] == ["good"]


@pytest.mark.parametrize("raw_pid", [
    pytest.param("1", id="numeric-string"),
    pytest.param(" 1 ", id="padded-numeric-string"),
    pytest.param("1_0", id="underscored-numeric-string"),
    pytest.param("\u0661", id="unicode-digit-string"),
    pytest.param(1.9, id="float-truncating-to-a-live-pid"),
])
def test_load_instance_does_not_coerce_a_registry_pid(tmp_path, monkeypatch, raw_pid):
    """The pid is read, never converted.

    ``int()`` is lossy in exactly the direction that hurts: every one of these
    becomes a small pid that exists, so the record is ADOPTED as a live bridge.
    Guarding the known-bad VALUES is a list; requiring the declared TYPE is the
    property. The bridge writes ``os.getpid()``, so an int is the only shape a
    real registry ever carries.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    hostile_socket = inst_dir / "coerced.sock"
    hostile_socket.write_text("", encoding="utf-8")

    _plant_registry(inst_dir, "coerced", pid=raw_pid,
                    socket_path=str(hostile_socket), instance_id="coerced",
                    plugin_name="bn_agent_bridge")
    server = _healthy_sibling(inst_dir)
    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()

    assert [inst.instance_id for inst in instances] == ["good"]


@pytest.mark.parametrize("hostile_id", [
    pytest.param("../evil", id="traversal"),
    pytest.param("/abs/evil", id="absolute"),
    pytest.param(17, id="not-a-string"),
])
def test_legacy_fixed_registry_validates_its_instance_id(
    tmp_path, monkeypatch, hostile_id
):
    """The legacy fixed registry is the one path with no filename to check against.

    ``instance_id != path.stem`` only runs for registries under the instances
    directory, so the fixed pair in the cache root let any value through into
    ``BridgeInstance.instance_id`` and out of ``instance_selector`` -- a
    selector the caller then passes back to path helpers.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    instances_dir().mkdir(parents=True, exist_ok=True)
    fixed_socket = tmp_path / "bn_agent_bridge.sock"
    server = _Server(str(fixed_socket), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    bridge_registry_path().write_text(
        json.dumps({
            "pid": os.getpid(),
            "socket_path": str(fixed_socket),
            "instance_id": hostile_id,
            "plugin_name": "bn_agent_bridge",
        }),
        encoding="utf-8",
    )
    sibling = _healthy_sibling(instances_dir())
    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()
        sibling.shutdown()
        sibling.server_close()

    assert [inst.instance_id for inst in instances] == ["good"]


def test_relative_cache_root_still_discovers_its_own_bridge(tmp_path, monkeypatch):
    """The over-rejection half: a relative cache root is a supported setup.

    ``cache_home()`` does not force its env override absolute, so a relative
    BN_CACHE_DIR is an input the CLI accepts and the AF_UNIX 107-byte limit
    gives users a reason to shorten the root. The authoritative writer then
    emits a relative ``str(bridge_socket_path(id))`` -- so requiring an
    absolute socket_path silently drops a LIVE bridge, leaving `session list`
    empty and `session stop` with no handle on a running process.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BN_CACHE_DIR", "c")
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    assert not inst_dir.is_absolute()          # the configuration under test

    from bn.paths import bridge_socket_path

    sock = bridge_socket_path("rel1")
    server = _Server(str(sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    bridge_registry_path("rel1").write_text(
        json.dumps(
            _registry_payload(sock, pid=os.getpid(), identity=_identity(),
                              instance_id="rel1")
        ),
        encoding="utf-8",
    )
    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()

    assert [inst.instance_id for inst in instances] == ["rel1"]


def test_a_cwd_local_socket_is_not_honoured_under_an_absolute_cache_root(
    tmp_path, monkeypatch
):
    """The under-rejection half: the same value must NOT be honoured when the
    cache root is absolute, because then it could only mean "resolve against
    whatever directory the caller happens to be in".
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    assert inst_dir.is_absolute()
    # The value is relative, and made to exist relative to the CWD so the
    # record would be adopted rather than dropped on the missing-socket arm.
    monkeypatch.chdir(inst_dir)
    (inst_dir / "cwd.sock").write_text("", encoding="utf-8")
    _plant_registry(inst_dir, "cwdrel", pid=os.getpid(), socket_path="cwd.sock",
                    instance_id="cwdrel", plugin_name="bn_agent_bridge")
    sibling = _healthy_sibling(inst_dir)
    try:
        instances = list_instances()
    finally:
        sibling.shutdown()
        sibling.server_close()

    assert [inst.instance_id for inst in instances] == ["good"]


def test_one_cache_root_spelled_two_ways_still_finds_its_bridge(tmp_path, monkeypatch):
    """Two spellings of ONE cache root must not disagree about a live bridge.

    The writer ran with a relative cache root and emitted the relative
    ``str(bridge_socket_path(id))`` it always emits there; a later CLI names
    the SAME directory absolutely. Nothing about the instance changed -- only
    how the reader spells its own root -- yet asking whether the VALUE is
    absolute dropped the record ahead of the ``include_unreachable`` arm, so
    `session list` was empty, `session stop` had no handle, and nothing swept
    the record either: a running bridge orphaned by a spelling. Base kept the
    lifecycle handle here, so this is a regression against base, and the
    reader's CWD must not enter into it.
    """
    from bn.paths import bridge_socket_path
    from bn.transport import find_lifecycle_instance

    writer_cwd = tmp_path / "w"
    (writer_cwd / "other").mkdir(parents=True)
    monkeypatch.chdir(writer_cwd)
    monkeypatch.setenv("BN_CACHE_DIR", "c")          # the WRITER's spelling
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    sock = bridge_socket_path("mix1")
    assert not sock.is_absolute()                    # what the writer emits here
    server = _Server(str(sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    bridge_registry_path("mix1").write_text(
        json.dumps(
            _registry_payload(sock, pid=os.getpid(), identity=_identity(),
                              instance_id="mix1")
        ),
        encoding="utf-8",
    )

    # The reader: same directory, absolute spelling, and a DIFFERENT CWD, so
    # nothing it concludes may depend on where it happens to be run from.
    monkeypatch.setenv("BN_CACHE_DIR", str(writer_cwd / "c"))
    monkeypatch.chdir(writer_cwd / "other")
    assert instances_dir().is_absolute()
    try:
        instances = list_instances()
        lifecycle = find_lifecycle_instance("mix1")
    finally:
        server.shutdown()
        server.server_close()

    assert [inst.instance_id for inst in instances] == ["mix1"]
    assert lifecycle is not None and lifecycle.instance_id == "mix1"
    assert bridge_registry_path("mix1").exists()     # and it was not swept


def test_a_relative_socket_path_cannot_name_a_siblings_socket(tmp_path, monkeypatch):
    """Under a relative root, confinement was the only thing left standing.

    Every relative value passed straight through to confinement there, so a
    record could name a SIBLING's live socket and be adopted as a live bridge
    of its own -- the same false-affirmative class this validator exists to
    close, reached through the arm that admits the writer's own relative
    output. A relative value now names one thing only: the socket this record
    owns by construction.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BN_CACHE_DIR", "c")
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    sibling = _healthy_sibling(inst_dir)             # a real listening good.sock
    stolen = str(inst_dir / "good.sock")
    assert not Path(stolen).is_absolute()            # relative, in-cache, live
    _plant_registry(inst_dir, "thief", pid=os.getpid(), socket_path=stolen,
                    instance_id="thief", plugin_name="bn_agent_bridge")
    try:
        instances = list_instances()
    finally:
        sibling.shutdown()
        sibling.server_close()

    assert [inst.instance_id for inst in instances] == ["good"]


def test_a_misdescribing_relative_path_does_not_cost_a_live_bridge(tmp_path, monkeypatch):
    """An uninterpretable value must not be allowed to condemn the record.

    Anchoring already makes a relative ``socket_path`` inert -- the record's
    own socket is used instead -- so the only thing a further rule about that
    value could still decide is the fate of a record whose own socket IS
    listening. Refusing it there is the over-rejection shape this field has
    now produced twice: a running bridge invisible to `session list` and to
    `session stop` because of how its own registry spells a path nobody can
    interpret anyway.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BN_CACHE_DIR", "c")
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    sibling = _healthy_sibling(inst_dir)
    sock = inst_dir / "live1.sock"                   # the bridge really is up
    server = _Server(str(sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    _plant_registry(inst_dir, "live1", pid=os.getpid(),
                    socket_path="somewhere/else.sock", instance_id="live1",
                    plugin_name="bn_agent_bridge")
    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()
        sibling.shutdown()
        sibling.server_close()

    assert sorted(inst.instance_id for inst in instances) == ["good", "live1"]
    live = next(inst for inst in instances if inst.instance_id == "live1")
    assert Path(live.socket_path) == sock            # its own socket, not the claim


def test_a_dead_record_is_swept_whatever_its_relative_path_claims(tmp_path, monkeypatch):
    """Refusing a record ahead of the liveness sweep leaves it on disk forever.

    ``_load_instance`` returns before the purge, so every rule that rejects a
    record outright also exempts it from cleanup: a dead instance whose
    registry happens to name an odd relative path would survive every
    `session list` and every `instance gc`, where base swept it.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BN_CACHE_DIR", "c")
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    _plant_registry(inst_dir, "gone", pid=os.getpid(),
                    socket_path="somewhere/else.sock", instance_id="gone",
                    plugin_name="bn_agent_bridge")

    instances = list_instances()

    assert instances == []
    assert not (inst_dir / "gone.json").exists()


def test_a_symlinked_instances_dir_does_not_cost_a_live_bridge(tmp_path, monkeypatch):
    """Confinement must measure the cache the user actually laid out.

    ``resolve()`` follows symlinks, so a cache whose ``instances/`` is a link
    -- a tmpfs, a bigger disk, a per-project directory -- put every socket the
    bridge writes "outside the cache". That arm does not merely skip the
    record, it PURGES the registry: the bridge keeps listening while
    `session list` shows nothing and `session stop` has lost its only handle
    on the process. Base listed it and kept the record.

    The widened boundary must not become a hole, so the same cache also holds
    a record naming a socket outside BOTH roots: that one is still refused,
    and the file it names is still not touched.
    """
    from bn.paths import bridge_socket_path

    cache = tmp_path / "cache"
    linked = tmp_path / "elsewhere"
    outside = tmp_path / "outside"
    linked.mkdir(parents=True)
    outside.mkdir(parents=True)
    cache.mkdir(parents=True)
    (cache / "instances").symlink_to(linked)     # the user's own layout
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    bystander = outside / "bystander.sock"
    bystander.write_text("", encoding="utf-8")

    sock = bridge_socket_path("sym1")
    server = _Server(str(sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    bridge_registry_path("sym1").write_text(
        json.dumps(
            _registry_payload(sock, pid=os.getpid(), identity=_identity(),
                              instance_id="sym1")
        ),
        encoding="utf-8",
    )
    _plant_registry(instances_dir(), "foreign", pid=os.getpid(),
                    socket_path=str(bystander), instance_id="foreign",
                    plugin_name="bn_agent_bridge")
    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()

    assert [inst.instance_id for inst in instances] == ["sym1"]
    assert bridge_registry_path("sym1").exists()          # and not purged
    assert bystander.exists()                             # nothing outside touched
    assert sorted(p.name for p in outside.iterdir()) == ["bystander.sock"]


def test_an_all_dot_instance_id_keeps_its_live_registry(tmp_path, monkeypatch):
    """``Path.stem`` does not round-trip every id the grammar accepts.

    ``validate_instance_id`` accepts ``...``; its registry is ``....json``,
    and ``Path("....json").stem`` is the WHOLE name, because pathlib reads a
    leading dot run as part of the name rather than as a suffix separator. The
    filename check therefore derived a different identity than the writer
    wrote and deleted a LIVE bridge's record as foreign -- the destructive
    form of the same wrong-reason check this PR keeps finding. Both sides now
    derive the id the one way that round-trips: strip the exact ``.json``.
    """
    from bn.paths import bridge_socket_path

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    assert Path(str(bridge_registry_path("..."))).stem != "..."   # the trap

    sock = bridge_socket_path("...")
    server = _Server(str(sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    bridge_registry_path("...").write_text(
        json.dumps(
            _registry_payload(sock, pid=os.getpid(), identity=_identity(),
                              instance_id="...")
        ),
        encoding="utf-8",
    )
    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()

    assert [inst.instance_id for inst in instances] == ["..."]
    assert bridge_registry_path("...").exists()


def test_the_cache_root_pair_reaches_a_symlinked_instances_dir(tmp_path, monkeypatch):
    """The trusted region is the cache's own layout, not one record's parent.

    A record that lives in the cache ROOT -- the legacy fixed pair -- gets no
    help from a boundary built out of the directory the record was found in:
    that directory IS the cache root, so a socket inside a symlinked
    ``instances/`` still measured as outside, and the purge arm deleted the
    record of a bridge that was listening. Both of this user's cache
    directories are the boundary.
    """
    cache = tmp_path / "cache"
    linked = tmp_path / "elsewhere"
    linked.mkdir(parents=True)
    cache.mkdir(parents=True)
    (cache / "instances").symlink_to(linked)
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    sock = instances_dir() / "legacy.sock"
    server = _Server(str(sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    legacy = bridge_registry_path()                  # cache root, no instance id
    legacy.write_text(
        json.dumps(_registry_payload(sock, pid=os.getpid(), identity=_identity())),
        encoding="utf-8",
    )
    try:
        instances = list_instances()
    finally:
        server.shutdown()
        server.server_close()

    assert len(instances) == 1
    assert legacy.exists()                           # and it was not purged


def _unconfined_record(inst_dir, name, target):
    """A record naming a socket outside the cache, with a proven identity."""
    path = inst_dir / f"{name}.json"
    path.write_text(
        json.dumps(
            _registry_payload(target, pid=os.getpid(), identity=_identity(),
                              instance_id=name)
        ),
        encoding="utf-8",
    )
    return path


def test_an_unconfined_socket_keeps_a_proven_live_records_handle(tmp_path, monkeypatch):
    """Refusing a payload is a judgement; destroying the record is destruction.

    This arm cannot tell "the payload is bogus" from "our reading of the
    layout is wrong" -- the symlinked-cache purge proved the second happens --
    so when the owner is alive and its identity PROVEN the record stays. File
    existence is not the property, though: a kept file no consumer can resolve
    is a handle for nothing. What #694 actually promises is pinned here -- the
    lifecycle lookup resolves it as unreachable, spawn collision detection
    sees the id, and the live bridge's own log survives the re-spawn attempt
    that the collision now refuses. Normal discovery still hides it, the
    payload is still refused, and nothing outside the cache is touched.
    """
    import bn.transport as transport

    cache = tmp_path / "cache"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    cache.mkdir(parents=True)
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    monkeypatch.setattr(transport, "_find_bn_agent", lambda: ["/bin/true"])
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    bystander = outside / "bystander.sock"
    bystander.write_text("", encoding="utf-8")
    record = _unconfined_record(inst_dir, "alive", bystander)
    log = inst_dir / "alive.log"
    breadcrumb = "BN Agent Bridge listening on alive.sock\n" * 6
    log.write_text(breadcrumb, encoding="utf-8")

    assert list_instances() == []            # never advertised, never connected to

    admin = list_instances(include_unreachable=True)
    assert [inst.instance_id for inst in admin] == ["alive"]
    assert admin[0].unreachable is True
    found = transport.find_lifecycle_instance("alive")
    assert found is not None and found.unreachable is True

    with pytest.raises(BridgeError) as excinfo:
        transport._spawn_instance_unlocked("alive", timeout=1.0, poll_interval=0.01)
    assert "already exists with id: alive" in str(excinfo.value)

    assert record.exists()                   # proven-live owner: never deleted
    assert log.read_text(encoding="utf-8") == breadcrumb   # and never truncated
    assert bystander.exists()
    assert sorted(p.name for p in outside.iterdir()) == ["bystander.sock"]


def test_an_unreachable_instance_is_a_handle_not_a_connection(tmp_path, monkeypatch):
    """``unreachable`` promises nothing can be dispatched to it -- enforce it.

    The lifecycle lookup hands `session stop`/`session restart` a handle on a
    bridge normal discovery hides, and `session restart` dispatches
    `list_targets` to whatever handle it resolves before tearing it down. For
    the confinement arm that handle names a socket OUTSIDE this user's cache --
    the file the loader refused to trust -- and something may well be listening
    on it, so the refusal cannot rest on connect() failing the way it does for
    a socket-less bridge. It lives at the one chokepoint every dispatch takes.
    """
    import bn.transport as transport
    from bn.transport import BridgeInstance

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    foreign = tmp_path / "foreign.sock"
    server = _Server(str(foreign), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    instance = BridgeInstance(
        pid=os.getpid(),
        socket_path=foreign,
        registry_path=instances_dir() / "unreach.json",
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={"instance_token": "identity-token"},
        instance_id="unreach",
        instance_token="identity-token",
        unreachable=True,
    )
    try:
        with pytest.raises(BridgeError, match="bridge_unreachable"):
            transport._send_request_to_instance(instance, "list_targets", timeout=1.0)
    finally:
        server.shutdown()
        server.server_close()

    assert server.requests == []         # never connected, let alone dispatched


def test_a_record_discovery_cannot_read_keeps_its_bridges_spawn_log(tmp_path, monkeypatch):
    """Truncating ``<id>.log`` is destruction; "no resolvable record" is no evidence.

    A record whose document is unparseable, or whose fields are the wrong
    type, is deliberately NOT purged -- which also makes it invisible to spawn
    collision detection, while the bridge that wrote it may be listening right
    now (its socket then refuses to be displaced and the child exits). So the
    one destructive step left in that path -- opening ``<id>.log`` with ``w``
    and wiping the only recorded output of that process -- is taken on
    evidence that says nothing about whether the id is free. The log is kept,
    and the spawn error still quotes only what THIS child wrote.
    """
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(transport, "_find_bn_agent", lambda: ["bn-agent"])
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    (inst_dir / "corrupt.json").write_text("{not json", encoding="utf-8")
    log = inst_dir / "corrupt.log"
    breadcrumb = "BN Agent Bridge listening on corrupt.sock\n" * 6
    log.write_text(breadcrumb, encoding="utf-8")

    class _FakePopen:
        pid = 456

        def __init__(self, cmd, **kwargs):
            kwargs["stdout"].write("ImportError: no module named binaryninja\n")

        def poll(self):
            return 3

    monkeypatch.setattr(transport.subprocess, "Popen", _FakePopen)

    with pytest.raises(BridgeError) as excinfo:
        transport._spawn_instance_unlocked("corrupt", timeout=1.0, poll_interval=0.01)

    assert (inst_dir / "corrupt.json").exists()          # still not purged
    text = log.read_text(encoding="utf-8")
    assert text.startswith(breadcrumb)                   # kept, not truncated
    assert "no module named binaryninja" in text
    message = str(excinfo.value)
    assert "no module named binaryninja" in message
    assert "listening on" not in message   # the tail is this child's output only
    # What is known, named where the operator sees it -- and no instruction to
    # delete a record that may be a live bridge's.
    assert str(inst_dir / "corrupt.json") in message
    assert "did not resolve it to a running bridge" in message
    assert "before removing it" in message
    assert "could not interpret" not in message


@pytest.mark.parametrize("document", ["[1, 2]", '"hello"', "123", "true"])
def test_a_registry_that_is_not_a_json_object_does_not_hide_its_siblings(
    tmp_path, monkeypatch, document
):
    """One record's SHAPE must not take every discovery-backed command down.

    ``json.loads`` answers whatever the document says, so a registry holding
    an array, a string, a number or a bare ``true`` parses perfectly and then
    raises ``TypeError`` out of ``payload["socket_path"]`` -- list indices
    must be integers, string indices must be integers, and the scalars are
    not subscriptable at all. That is not a parse failure, so it escapes
    everything ``json.JSONDecodeError`` covers: ONE such file makes every
    healthy sibling invisible and turns ``session list`` into a raw traceback
    for an instance that has nothing to do with it. ``TypeError`` sits in the
    loader's except tuple for exactly this, and NOTHING pinned it -- dropping
    it from the tuple left the whole suite green, which is how an availability
    guard regresses silently (#618).
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    healthy_sock = inst_dir / "healthy.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(healthy_sock))
    server.listen(1)
    (inst_dir / "healthy.json").write_text(
        json.dumps(_registry_payload(healthy_sock, pid=os.getpid(),
                                     identity=_identity(),
                                     instance_id="healthy")),
        encoding="utf-8",
    )
    # Sorted before "healthy.json", so the bad shape is read FIRST: a raised
    # TypeError takes the sibling down with it rather than merely trailing it.
    bad = inst_dir / "aaa-bad-shape.json"
    bad.write_text(document, encoding="utf-8")

    try:
        assert [inst.instance_id for inst in list_instances()] == ["healthy"]
        summary = gc_instances()
        assert summary["live_instances"] == 1
        assert bad.exists()          # uninterpretable is refused, not destroyed
    finally:
        with contextlib.suppress(OSError):
            server.close()
        healthy_sock.unlink(missing_ok=True)


def test_a_spawn_with_no_leftover_record_still_starts_a_fresh_log(tmp_path, monkeypatch):
    """The other half of the append rule: with no record to protect, truncate.

    Keeping a log that may belong to a live bridge must not turn into never
    replacing one. When no registry file survived the collision pass there is
    nothing under that id to protect, and `<id>.log` is a spawn's own output:
    an unbounded concatenation of every previous run's log would make the
    breadcrumb useless for the case it exists for.
    """
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(transport, "_find_bn_agent", lambda: ["bn-agent"])
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    log = inst_dir / "fresh.log"
    log.write_text("output from a run that is long gone\n" * 6, encoding="utf-8")
    assert not (inst_dir / "fresh.json").exists()

    class _FakePopen:
        pid = 456

        def __init__(self, cmd, **kwargs):
            kwargs["stdout"].write("ImportError: no module named binaryninja\n")

        def poll(self):
            return 3

    monkeypatch.setattr(transport.subprocess, "Popen", _FakePopen)

    with pytest.raises(BridgeError) as excinfo:
        transport._spawn_instance_unlocked("fresh", timeout=1.0, poll_interval=0.01)

    text = log.read_text(encoding="utf-8")
    assert "long gone" not in text          # truncated: nothing was at risk
    assert text.startswith("ImportError: no module named binaryninja")
    assert "already on disk" not in str(excinfo.value)


def test_the_leftover_note_does_not_call_a_refused_record_corrupt(tmp_path, monkeypatch):
    """The note fires for every kept record, so it must not guess WHY.

    ``keep_log`` asks only whether a registry file survived discovery, and the
    set that survives is wider than "uninterpretable": an unconfined socket
    with a live owner that proves no identity parses perfectly, validates every
    field, and is kept on purpose. Telling the operator that record is corrupt
    is false, and telling them to remove it is worse -- in this state it is
    hidden from `session list`, so they cannot check it through the CLI, and
    removing a live bridge's record leaves `instance gc` free to unlink that
    bridge's socket.
    """
    import bn.transport as transport

    cache = tmp_path / "cache"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    cache.mkdir(parents=True)
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    monkeypatch.setattr(transport, "_find_bn_agent", lambda: ["bn-agent"])
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    bystander = outside / "bystander.sock"
    bystander.write_text("", encoding="utf-8")
    record = inst_dir / "refused.json"
    record.write_text(
        json.dumps(_registry_payload(bystander, pid=os.getpid(), instance_id="refused")),
        encoding="utf-8",
    )
    assert json.loads(record.read_text(encoding="utf-8"))["pid"] == os.getpid()

    class _FakePopen:
        pid = 456

        def __init__(self, cmd, **kwargs):
            kwargs["stdout"].write("RuntimeError: Another bridge is already serving\n")

        def poll(self):
            return 1

    monkeypatch.setattr(transport.subprocess, "Popen", _FakePopen)

    with pytest.raises(BridgeError) as excinfo:
        transport._spawn_instance_unlocked("refused", timeout=1.0, poll_interval=0.01)

    message = str(excinfo.value)
    assert "could not interpret" not in message          # it parsed; it was refused
    assert "may belong to a bridge that is still running" in message
    assert "before removing it" in message
    assert record.exists()


def test_a_socketless_registry_is_kept_when_its_owner_proves_nothing(tmp_path, monkeypatch):
    """The missing-socket arm destroys on evidence too, or not at all.

    An absent socket is evidence about SERVICE -- `start()` binds before it
    writes the registry -- and says nothing about whether the record is the
    only handle on a live process. Purging it on ``"unrecorded"`` therefore
    took that handle away from every pre-#694 bridge, and, because
    ``identity_verdict`` needs ``/proc`` for both halves of its proof, from
    every bridge on a platform that has none. Positive evidence still sweeps:
    a dead owner, or a MISMATCH proving the pid was reused.
    """
    import bn.transport as transport
    from bn.proc_identity import identity_verdict

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    unprovable = inst_dir / "noproof.json"
    unprovable.write_text(
        json.dumps(
            _registry_payload(inst_dir / "noproof.sock", pid=os.getpid(),
                              identity=_identity(omit_boot=True), instance_id="noproof")
        ),
        encoding="utf-8",
    )
    reused = inst_dir / "reused.json"
    reused.write_text(
        json.dumps(
            _registry_payload(inst_dir / "reused.sock", pid=os.getpid(),
                              identity=_identity(ticks_delta=5), instance_id="reused")
        ),
        encoding="utf-8",
    )
    assert identity_verdict(json.loads(unprovable.read_text()), os.getpid()) == "unrecorded"
    assert identity_verdict(json.loads(reused.read_text()), os.getpid()) == "mismatch"

    assert list_instances() == []                       # neither is ever advertised
    assert list_instances(include_unreachable=True) == []   # and neither is proven
    assert transport.find_lifecycle_instance("noproof") is None
    assert unprovable.exists()      # no evidence: refused, not destroyed
    assert not reused.exists()      # pid reuse proven: swept


def test_a_filename_mismatch_does_not_delete_a_live_bridges_record(tmp_path, monkeypatch):
    """The DISAGREEMENT can be an artifact of our reading, not of the record.

    On a case-insensitive filesystem ``Foo.json`` and ``foo.json`` are one
    file, so the caller's spelling alone made a live bridge's own record read
    as foreign -- and this arm deleted it, after which `instance gc` reaped the
    live socket. The record is still refused (a payload claiming another
    identity is never adopted, and its socket is never unlinked), but deleting
    it needs the same positive evidence as every other arm.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    sock = inst_dir / "live.sock"
    server = _Server(str(sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    record = inst_dir / "Live.json"          # the caller's spelling
    record.write_text(
        json.dumps(
            _registry_payload(sock, pid=os.getpid(), identity=_identity(),
                              instance_id="live")
        ),
        encoding="utf-8",
    )
    try:
        assert list_instances() == []        # still refused: identities disagree
        assert record.exists()               # and no longer deleted
        assert sock.exists()                 # its socket was never ours to unlink

        # Positive evidence still sweeps the same record.
        monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
        assert list_instances() == []
        assert not record.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_an_unconfined_socket_keeps_an_unprovable_live_owners_record(tmp_path, monkeypatch):
    """Destruction needs positive evidence, and "unrecorded" is not evidence.

    ``identity_verdict`` returns ``"unrecorded"`` for a bridge that recorded no
    identity AND for every bridge on a platform with no ``/proc`` -- including
    one that is serving right now. Deleting this record on that verdict would
    make the whole proven-live protection unreachable exactly where it is
    needed most, so the purge demands what the not-live-socket arm demands: a
    dead owner, or a MISMATCH that proves the pid was reused. An owner that
    proves nothing gets neither the purge nor the lifecycle handle -- the
    payload is refused, and the file is left alone.
    """
    import bn.transport as transport

    cache = tmp_path / "cache"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    cache.mkdir(parents=True)
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    bystander = outside / "bystander.sock"
    bystander.write_text("", encoding="utf-8")
    record = inst_dir / "noproof.json"
    record.write_text(
        json.dumps(_registry_payload(bystander, pid=os.getpid(), instance_id="noproof")),
        encoding="utf-8",
    )
    from bn.proc_identity import identity_verdict

    assert identity_verdict(json.loads(record.read_text()), os.getpid()) == "unrecorded"

    assert list_instances() == []
    assert list_instances(include_unreachable=True) == []      # no handle either
    assert transport.find_lifecycle_instance("noproof") is None
    assert record.exists()                   # refused, never destroyed
    assert bystander.exists()
    assert sorted(p.name for p in outside.iterdir()) == ["bystander.sock"]


def test_a_backlogged_live_socket_is_never_unlinked(tmp_path, monkeypatch):
    """The weakest evidence in the file guarded the most destructive act.

    This is the only arm that can unlink a socket something may still be BOUND
    to, and the probe that reaches it fails on a bridge that is serving as soon
    as its accept backlog is full -- which is exactly why the arm refuses to
    purge on the probe alone. Both halves of the shared litter predicate are
    inferences, though, and they can be wrong AT ONCE: a busy socket plus a pid
    this process cannot address (another pid namespace, or a recycled number)
    unlinked a live, listening socket and orphaned its bridge on an unlinked
    inode. The record is still refused; the unlink now needs the probe to be
    conclusive -- a refused connection, or a path already gone.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    sock_path = inst_dir / "busy.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(sock_path))
    listener.listen(1)
    # Fill the accept backlog so a probe of this LISTENING socket fails.
    held = []
    for _ in range(8):
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(0.2)
        try:
            client.connect(str(sock_path))
            held.append(client)
        except OSError:
            client.close()
            break
    record = inst_dir / "busy.json"
    record.write_text(
        json.dumps(
            _registry_payload(sock_path, pid=os.getpid(), identity=_identity(),
                              instance_id="busy")
        ),
        encoding="utf-8",
    )
    # The pid reads as gone -- the inference this arm cannot verify.
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    try:
        from bn.transport import _socket_is_live

        assert not _socket_is_live(sock_path, timeout=0.2)   # the probe DOES fail

        assert list_instances() == []            # refused, as before
        assert sock_path.exists()                # but the live socket survives
        assert record.exists()

        # Conclusive evidence still sweeps both: nothing bound to the path.
        for client in held:
            client.close()
        listener.close()
        sock_path.unlink()
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(sock_path))
        stale.listen(1)
        stale.close()
        assert list_instances() == []
        assert not record.exists()
        assert not sock_path.exists()
    finally:
        for client in held:
            with contextlib.suppress(OSError):
                client.close()
        with contextlib.suppress(OSError):
            listener.close()
        sock_path.unlink(missing_ok=True)


def test_an_unconfined_socket_still_sweeps_a_dead_owners_record(tmp_path, monkeypatch):
    """The other half: an unusable record whose owner is gone is litter.

    Keeping a proven-live bridge's handle must not turn into keeping every
    hostile payload forever, and the sweep must still stop at the cache: the
    file the payload names is not ours to remove.
    """
    cache = tmp_path / "cache"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    cache.mkdir(parents=True)
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    bystander = outside / "bystander.sock"
    bystander.write_text("", encoding="utf-8")
    record = _unconfined_record(inst_dir, "dead", bystander)

    instances = list_instances()

    assert instances == []
    assert not record.exists()               # dead owner: still swept
    assert bystander.exists()
    assert sorted(p.name for p in outside.iterdir()) == ["bystander.sock"]


def test_gc_reaps_an_all_dot_instances_leftovers_but_not_a_live_one(tmp_path, monkeypatch):
    """``instance gc`` reverse-maps sockets to registries, so it needs the id.

    Reading it with ``Path.stem``/``Path.suffix`` misses the same all-dot ids
    the loader used to miss, and the two halves of that mistake point opposite
    ways: leftovers that can never be reaped, and -- if the mapping were fixed
    on only one side -- a LIVE instance's socket unlinked out from under it,
    which is the failure ``bridge_socket_path`` refuses to risk. Both
    directions are pinned here.
    """
    from bn.paths import bridge_socket_path

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    live_sock = bridge_socket_path("...")
    server = _Server(str(live_sock), _Handler)
    threading.Thread(target=server.serve_forever, args=(_SERVE_POLL_SECONDS,), daemon=True).start()
    bridge_registry_path("...").write_text(
        json.dumps(
            _registry_payload(live_sock, pid=os.getpid(), identity=_identity(),
                              instance_id="...")
        ),
        encoding="utf-8",
    )
    live_log = inst_dir / "....log"               # the live instance's OWN log
    live_log.write_text("bridge output\n", encoding="utf-8")
    orphan_sock = inst_dir / ".....sock"          # id '....', no registry
    orphan_log = inst_dir / ".....log"
    orphan_sock.write_text("", encoding="utf-8")
    orphan_log.write_text("", encoding="utf-8")

    try:
        summary = gc_instances()
        # `_Server.server_close()` unlinks the pathname, so the live socket has
        # to be measured before the harness tears it down.
        live_socket_survived = live_sock.exists()
    finally:
        server.shutdown()
        server.server_close()

    assert summary["live_instances"] == 1
    assert live_socket_survived                   # never reaped out from under
    assert str(live_sock) not in summary["removed"]
    assert bridge_registry_path("...").exists()
    # The live instance's LOG is the half of the reverse map with no second
    # guard behind it: the socket is additionally spared by the kernel-proof
    # check in the sweep, so a wrong id derivation costs the log first and
    # silently. Reverting `_registry_own_id` to `Path.stem` leaves every other
    # assertion here green while this one goes red (#618).
    assert live_log.exists()
    assert live_log.read_text(encoding="utf-8") == "bridge output\n"
    assert str(live_log) not in summary["removed"]
    assert not orphan_sock.exists()
    assert not orphan_log.exists()


# ---------------------------------------------------------------------------
# UNPINNED GUARD, DISCLOSED — the `expected_record=record_document` WIRING.
#
# Read this before editing the two tests below, and before touching
# `_load_instance`'s FOUR `_purge_stale_registry(..., expected_record=...)`
# callsites in src/bn/transport.py. It is a coverage gap, not coverage.
#
# What IS pinned: the SWEEP's own rule. `_purge_stale_registry` refuses to
# unlink a record whose bytes are no longer the document it was handed
# (`test_the_stale_sweep_removes_only_what_it_can_still_see_itself`), and the
# inner boundary of the window is exercised below.
#
# What is NOT pinned: that the LOADER hands down the document it JUDGED.
# Replacing `expected_record=record_document` with a callsite
# `path.read_bytes()` -- a plausible refactor, since the comment at that read
# says the record is re-read as late as possible -- leaves all three fenced
# test files GREEN at every one of the four: the foreign-id arm, the
# unconfined arm, the missing-socket arm and the dead-socket arm, each
# measured individually as well as together. The test below survives that
# mutation because it stages its respawn INSIDE a monkeypatched
# `_purge_stale_registry`, i.e. after the mutated read has already happened,
# so only the innermost boundary is held -- not the loader's whole decision
# window, which opens at the `path.read_bytes()` on entry.
#
# What a regression looks like in BEHAVIOUR: a legitimate `bn session start`
# replaces the registry under an id between the loader gathering its evidence
# and the sweep acting on it; the sweep then compares fresh bytes against
# themselves and deletes them. Measured with the mutation applied and the
# respawn injected one step earlier (after the conclusive `_socket_probe`
# answers, before the sweep is called -- still inside the window HEAD
# closes): `respawned_registry_survived false` under the mutation vs `true`
# at HEAD. The socket survives, so the symptom is a bridge that is up and
# serving but has no registry: `bn session list` reports nothing while the
# process answers requests.
#
# Why no pin ships: one was written for exactly that outer window and it did
# not discriminate -- it stayed green with the mutation in place -- so it was
# deleted rather than shipped with a docstring claiming a guard it does not
# hold. Reaching the loader's real window means interposing between two
# private calls without monkeypatching the function under test. Operator
# ruling waives the gap on the condition that it is named here: an
# overclaiming test is worse than an acknowledged gap. The wiring is correct
# at HEAD and measured so; it can regress silently, and nothing in this
# module will say so (#618).
# ---------------------------------------------------------------------------


def test_a_respawn_inside_the_decision_window_keeps_its_registry_and_socket(
    tmp_path, monkeypatch
):
    """Destruction must remove the FILE that was judged, not the NAME it had.

    Every arm decides before it destroys: the registry's bytes, a pid's
    liveness, an errno from a ``connect()`` that may take the whole probe
    timeout. ``unlink`` acts on a name, and discovery holds no spawn lock --
    ``gc_instances`` takes one for this exact hazard, while a discovery-backed
    command cannot without blocking the spawns that call it. So a legitimate
    re-spawn under that id can bind a new socket and replace the registry
    inside the window, and the sweep then destroys a LIVE bridge's only handle
    and the endpoint it is serving on, on evidence about a file already gone.
    """
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    sock_path = inst_dir / "respawn.sock"
    record = inst_dir / "respawn.json"
    # The state discovery judges: a crashed bridge's leftover socket file
    # (a plain file answers the probe conclusively) and a dead owner.
    sock_path.write_text("", encoding="utf-8")
    record.write_text(
        json.dumps(_registry_payload(sock_path, pid=os.getpid(), identity=_identity(),
                                     instance_id="respawn")),
        encoding="utf-8",
    )
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)

    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    real_purge = transport._purge_stale_registry
    # What a new bridge writes: its own token, so the document differs from the
    # one discovery judged.
    fresh_payload = _registry_payload(sock_path, pid=os.getpid(), identity=_identity(),
                                      instance_id="respawn")
    fresh_payload["instance_token"] = "respawned-token"
    fresh_document = json.dumps(fresh_payload).encode("utf-8")

    def respawn_then_purge(*args, **kwargs):
        # The window: every piece of the caller's evidence is already gathered,
        # and a bridge now starts under this id -- binding its own socket over
        # the leftover name and replacing the registry through `os.replace`,
        # exactly as `bn session start` does while holding the spawn lock that
        # discovery cannot take.
        sock_path.unlink()
        listener.bind(str(sock_path))
        listener.listen(1)
        staged = inst_dir / ".tmp-respawn.json"
        staged.write_bytes(fresh_document)
        os.replace(staged, record)
        return real_purge(*args, **kwargs)

    monkeypatch.setattr("bn.transport._purge_stale_registry", respawn_then_purge)

    try:
        assert list_instances() == []              # the record it read is refused
        assert record.read_bytes() == fresh_document   # the NEW record survives
        assert sock_path.exists()                  # and so does the live endpoint
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(0.5)
        try:
            client.connect(str(sock_path))         # still reachable by name
        finally:
            client.close()
        # The new bridge is a usable handle on the next scan, not a survivor
        # of a race that left it unlisted.
        monkeypatch.setattr("bn.transport._process_alive", lambda pid: True)
        monkeypatch.setattr("bn.transport._purge_stale_registry", real_purge)
        assert [inst.instance_id for inst in list_instances()] == ["respawn"]
    finally:
        with contextlib.suppress(OSError):
            listener.close()
        sock_path.unlink(missing_ok=True)


def test_the_stale_sweep_removes_only_what_it_can_still_see_itself(tmp_path):
    """The chokepoint's evidence is the document, and a probe taken HERE.

    Both callers gather their evidence upstream of the unlink, so the sweep
    re-establishes it: the record must still hold the document that was
    judged, and the socket must answer a conclusive probe at this moment. A
    name that now holds a different document, or has something listening on
    it, is kept -- deleting it would be destruction on evidence about
    something else.
    """
    import bn.transport as transport

    registry = tmp_path / "judged.json"
    sock = tmp_path / "judged.sock"
    judged_document = b'{"pid": 1}'
    registry.write_bytes(judged_document)
    sock.write_text("", encoding="utf-8")

    # A re-spawn in the window: the same names, a new record and a live socket.
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b'{"pid": 2}')
    os.replace(replacement, registry)
    sock.unlink()
    live = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    live.bind(str(sock))
    live.listen(1)
    try:
        transport._purge_stale_registry(registry, sock, expected_record=judged_document)
        assert registry.exists()          # a different document: not ours to delete
        assert sock.exists()              # something is listening: not litter

        # No document to compare is not a licence to destroy either.
        transport._purge_stale_registry(registry, sock)
        assert registry.exists()
        assert sock.exists()

        # What the sweep can still see for itself is still swept.
        live.close()
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(tmp_path / "other.sock"))    # nothing bound to `sock` now
        stale.close()
        transport._purge_stale_registry(
            registry, sock, expected_record=registry.read_bytes()
        )
        assert not registry.exists()
        assert not sock.exists()
    finally:
        with contextlib.suppress(OSError):
            live.close()
        sock.unlink(missing_ok=True)


def test_the_leftover_note_never_enters_the_log_it_protects(tmp_path, monkeypatch):
    """The note is ABOUT the log, so writing it there grows what it preserves.

    This arm exists because truncating ``<id>.log`` would destroy the only
    recorded output of a bridge that may still be running, so it appends
    instead -- and the note explaining that has to reach the operator, not the
    file. Sent to the log it was paid once per failed attempt, which is the
    largest single contributor to the growth this arm is criticised for.
    """
    import bn.transport as transport

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(transport, "_find_bn_agent", lambda: ["bn-agent"])
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    (inst_dir / "kept.json").write_text("{not json", encoding="utf-8")
    log = inst_dir / "kept.log"
    log.write_text("BN Agent Bridge listening on kept.sock\n", encoding="utf-8")
    child_line = "ImportError: no module named binaryninja\n"

    class _FakePopen:
        pid = 456

        def __init__(self, cmd, **kwargs):
            kwargs["stdout"].write(child_line)

        def poll(self):
            return 3

    monkeypatch.setattr(transport.subprocess, "Popen", _FakePopen)

    sizes = [log.stat().st_size]
    notes = []
    for _ in range(3):
        with pytest.raises(BridgeError) as excinfo:
            transport._spawn_instance_unlocked("kept", timeout=1.0, poll_interval=0.01)
        message = str(excinfo.value)
        # The operator is still told, on every attempt.
        notes.append(message[message.index(" A registry file for"):])
        assert "before removing it" in notes[-1]
        sizes.append(log.stat().st_size)

    growth = [sizes[i + 1] - sizes[i] for i in range(3)]
    text = log.read_text(encoding="utf-8")
    assert "already on disk at" not in text     # never in the file it is about
    assert "[bn-cli]" not in text
    assert growth == [len(child_line)] * 3


def test_a_bound_but_not_yet_listening_socket_is_never_unlinked(tmp_path, monkeypatch):
    """`ECONNREFUSED` covers a bridge coming up, not just a bridge long gone.

    A socket that is bound but has not reached ``listen`` refuses connections
    exactly like a crashed bridge's leftover file, and every bridge passes
    through that state on its way up. So the errno alone cannot authorise
    unlinking the SOCKET: taken as proof that nothing is bound, it destroys a
    STARTING bridge's own endpoint and leaves it serving on an unlinked inode
    -- the failure this arm exists to prevent. The kernel's own account of
    which paths hold a socket is what makes that answer conclusive.

    The record is a different object with a different question. A refused
    connection does prove nothing is ACCEPTING here, and a record whose owner
    is also gone can never serve again, so it goes -- the bridge coming up
    writes its own. What must survive is the endpoint, because that is the
    part nothing can recreate.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    sock_path = inst_dir / "starting.sock"
    starting = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    starting.bind(str(sock_path))          # bound, and deliberately NOT listening
    record = inst_dir / "starting.json"
    record.write_text(
        json.dumps(_registry_payload(sock_path, pid=os.getpid(), identity=_identity(),
                                     instance_id="starting")),
        encoding="utf-8",
    )
    # The owner reads as gone, so the shared predicate says litter: the only
    # thing standing between this socket and the unlink is the probe.
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    try:
        from bn.transport import _socket_is_live

        assert not _socket_is_live(sock_path, timeout=0.2)    # refuses, as a leftover does

        assert list_instances() == []          # refused, exactly as before
        assert sock_path.exists()              # and the ENDPOINT survives
        assert not record.exists()             # the dead owner's record does not
        starting.listen(1)                     # the bridge finishes coming up
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(0.5)
        try:
            client.connect(str(sock_path))     # and it is reachable by name
        finally:
            client.close()

        # A leftover nothing is bound to loses its socket too: same errno, the
        # other fact. The record is re-written because the arm above already
        # reclaimed it.
        starting.close()
        sock_path.unlink()
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(sock_path))
        stale.close()
        record.write_text(
            json.dumps(_registry_payload(sock_path, pid=os.getpid(), identity=_identity(),
                                         instance_id="starting")),
            encoding="utf-8",
        )
        assert list_instances() == []
        assert not record.exists()
        assert not sock_path.exists()
    finally:
        with contextlib.suppress(OSError):
            starting.close()
        sock_path.unlink(missing_ok=True)


def test_gc_never_unlinks_an_orphan_socket_the_kernel_says_is_bound(tmp_path, monkeypatch):
    """A registry-less socket is not evidence of a dead instance.

    A bridge binds its socket BEFORE it writes the registry, and a bridge the
    GUI plugin starts takes no spawn lock, so "no registry for this ``.sock``"
    is also what an in-flight registration looks like from here. Unlinking it
    leaves that bridge serving on an unlinked inode, unreachable by name. The
    leftover file of an instance that really is gone has nothing bound to it,
    and that is the difference the kernel can state.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    coming_up = inst_dir / "coming-up.sock"
    bound = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    bound.bind(str(coming_up))
    leftover = inst_dir / "crashed.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(leftover))
    stale.close()                              # a socket FILE nothing is bound to
    try:
        summary = gc_instances()

        assert coming_up.exists()              # the endpoint of a bridge coming up
        assert not leftover.exists()           # the leftover of one long gone
        assert summary["sockets_removed"] == 1
    finally:
        with contextlib.suppress(OSError):
            bound.close()
        coming_up.unlink(missing_ok=True)


def test_gc_keeps_the_unreachable_handle_a_lifecycle_lookup_resolves(tmp_path, monkeypatch):
    """The residual's visibility, and the handle gc must never take.

    A record whose socket is gone but whose owner is PROVEN is the one thing
    ``bn session stop`` must still be able to name -- that unreachable process
    is exactly the one a user needs to kill (#694). From the outside it is
    also indistinguishable from litter: nothing is bound to its socket and
    nothing ever will be. So ``gc_instances`` retains it, and it stays
    nameable afterwards, which is what makes this corner of the disclosed
    retention recoverable rather than invisible.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    record = inst_dir / "orphaned.json"
    record.write_text(
        json.dumps(_registry_payload(inst_dir / "orphaned.sock", pid=os.getpid(),
                                     identity=_identity(), instance_id="orphaned")),
        encoding="utf-8",
    )
    log = inst_dir / "orphaned.log"
    log.write_text("bridge started\n", encoding="utf-8")

    assert list_instances() == []                       # hidden from normal discovery
    assert [i.instance_id for i in list_instances(include_unreachable=True)] == ["orphaned"]

    summary = gc_instances()

    assert record.exists()
    assert log.exists()
    assert summary["registries_purged"] == 0 and summary["logs_removed"] == 0
    # And it is still nameable afterwards, which is the capability being kept.
    from bn.transport import find_lifecycle_instance

    assert find_lifecycle_instance("orphaned") is not None


def test_a_dead_owners_record_goes_where_no_kernel_can_prove_its_socket_dead(tmp_path, monkeypatch):
    """One probe was answering two questions, and the record paid for it.

    A refused connection proves nothing is ACCEPTING at that name -- a serving
    bridge answers ``EAGAIN`` when its backlog fills, never ``ECONNREFUSED`` --
    and a record whose owner is also gone can therefore never serve again.
    Whether the SOCKET may be unlinked is a different question about a
    different object, and it needs the kernel. Gating both on the stronger fact
    meant that on a platform with no ``/proc/net/unix`` a crashed bridge's
    record, socket and log were retained permanently and invisibly, where base
    reclaimed all three (#618).
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    sock_path = inst_dir / "crashed.sock"
    leftover = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    leftover.bind(str(sock_path))
    leftover.close()                       # a SIGKILLed bridge's leftover socket file
    record = inst_dir / "crashed.json"
    record.write_text(
        json.dumps(_registry_payload(sock_path, pid=os.getpid(), identity=_identity(),
                                     instance_id="crashed")),
        encoding="utf-8",
    )
    log = inst_dir / "crashed.log"
    log.write_text("bridge died\n", encoding="utf-8")
    monkeypatch.setattr("bn.transport._process_alive", lambda pid: False)
    # No /proc/net/unix to read: the platform this PR has already shipped two
    # defects to. The kernel cannot be asked, so the answer is UNKNOWABLE.
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: None)

    assert list_instances() == []
    assert not record.exists()             # the record goes on its own evidence
    assert sock_path.exists()              # the socket keeps the benefit of the doubt

    summary = gc_instances()               # explicit, lock-holding, operator-invoked

    assert summary["logs_removed"] == 1
    # The SOCKET stays, and that is the disclosed residual rather than an
    # oversight: every unlink in this module needs positive proof, and where
    # the kernel cannot be asked there is none. Reaping it here would unlink
    # the endpoint of any bridge that has bound this name and not yet
    # registered -- a live file, for a leftover inode.
    assert summary["sockets_removed"] == 0
    assert sock_path.exists()
    assert [p.name for p in sorted(inst_dir.iterdir())] == [".spawn.lock", "crashed.sock"]


def test_gc_retains_the_record_discovery_cannot_judge(tmp_path, monkeypatch):
    """The disclosed residual, pinned as retention rather than as a deletion.

    A record whose owner pid is alive but cannot be proven to BE this bridge
    -- a pre-#694 bridge, any bridge on a platform with no ``/proc``, or a
    recycled pid -- is refused by every discovery path and judged litter by
    none. ``gc_instances`` is no exception to that rule: the evidence it would
    need to delete such a record is exactly the evidence nobody here has, and
    every version that manufactured some destroyed a live bridge's handle in
    one narrowing or another. The record stays, and the ``.log`` its surviving
    registry shields stays with it -- a measured, disclosed residual instead
    of a deletion taken on an inference (#618).

    Both shapes that reach this state are pinned: a ``socket_path`` outside
    the cache, which this code never connects to and must never unlink, and a
    confined socket that is simply gone.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "cache"))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    foreign = outside / "foreign.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(foreign))
    stale.close()                          # a socket FILE nothing is bound to
    expected = {".spawn.lock"}
    for index in range(3):
        sid = f"unconfined{index}"
        (inst_dir / f"{sid}.json").write_text(
            json.dumps(_registry_payload(foreign, pid=os.getpid(), instance_id=sid)),
            encoding="utf-8",
        )
        (inst_dir / f"{sid}.log").write_text("x\n", encoding="utf-8")
        expected |= {f"{sid}.json", f"{sid}.log"}
    # The other shape: confined, and the socket file is gone.
    (inst_dir / "nosocket.json").write_text(
        json.dumps(_registry_payload(inst_dir / "nosocket.sock", pid=os.getpid(),
                                     instance_id="nosocket")),
        encoding="utf-8",
    )
    (inst_dir / "nosocket.log").write_text("x\n", encoding="utf-8")
    expected |= {"nosocket.json", "nosocket.log"}

    # Unresolvable on every path: normal discovery and the lifecycle lookup
    # both refuse a record whose owner proves nothing.
    assert list_instances() == []
    assert list_instances(include_unreachable=True) == []

    summary = gc_instances()

    assert summary["registries_purged"] == 0
    assert summary["logs_removed"] == 0
    assert summary["sockets_removed"] == 0
    assert summary["removed"] == []
    assert {p.name for p in inst_dir.iterdir()} == expected
    assert foreign.exists()                # the foreign path is never unlinked


def test_gc_names_every_path_it_removed_including_the_registries(tmp_path, monkeypatch):
    """A destructive action has to be visible in its own report.

    ``removed`` is documented as the list of removed paths and is the only
    per-path account the operator gets, so a registry the liveness sweep took
    during this very call has to be named there rather than merely counted in
    ``registries_purged``.
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()                            # a pid that is provably not alive
    record = inst_dir / "gone.json"
    record.write_text(
        json.dumps(_registry_payload(inst_dir / "gone.sock", pid=gone.pid,
                                     instance_id="gone")),
        encoding="utf-8",
    )
    log = inst_dir / "gone.log"
    log.write_text("x\n", encoding="utf-8")

    summary = gc_instances()

    assert summary["registries_purged"] == 1
    assert str(record) in summary["removed"]
    assert str(log) in summary["removed"]
    assert len(summary["removed"]) == summary["registries_purged"] + summary["logs_removed"] \
        + summary["sockets_removed"]


def test_a_cache_path_the_kernel_listing_cannot_represent_is_unknowable(tmp_path, monkeypatch):
    """A wrong ``False`` here unlinks a serving bridge's own endpoint.

    ``/proc/net/unix`` is the sole corroboration behind every socket unlink in
    this module, and it is a LINE-oriented text file holding raw path bytes. A
    cache path containing a newline cannot appear in it at all, and one holding
    a non-UTF-8 byte survived decoding only as U+FFFD, so the comparison failed
    and the answer came back as the positive fact "nothing is bound" -- about a
    socket that was bound AND listening. The answer for a path the listing
    cannot represent is ``None``, and for a path it can represent only as bytes
    the comparison is done on bytes (#618).
    """
    from bn.paths import socket_path_budget
    from bn.transport import path_has_bound_socket

    cases = ((b"newline", b"root\nwith-newline"), (b"non-utf8", b"root-\xff-byte"))
    # `sun_path` is a fixed array, so an oversized probe makes `bind()` raise
    # instead of testing anything. `tmp_path` already spends ~60 bytes and
    # pytest-xdist adds a `popen-gwN/` segment per worker, which is what pushed
    # this over the limit under `-n 8` (OSError: AF_UNIX path too long).
    fixed = len(os.fsencode(tmp_path)) + 1 + len(b"/instances/serving.sock")
    longest = fixed + max(len(raw) for _, raw in cases)
    if longest > socket_path_budget():
        pytest.skip(f"tmp_path {tmp_path} too long to build a {longest}-byte probe")

    for label, raw in cases:
        root = tmp_path / os.fsdecode(raw)
        root.mkdir()
        monkeypatch.setenv("BN_CACHE_DIR", str(root))
        inst_dir = instances_dir()
        inst_dir.mkdir(parents=True, exist_ok=True)
        sock_path = inst_dir / "serving.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(sock_path))
        server.listen(1)                   # bound AND listening: a serving bridge
        try:
            # Never the positive "nothing is bound" about a socket that is bound:
            # a newline is unrepresentable (None), a raw byte is answered exactly.
            answer = path_has_bound_socket(sock_path)
            assert answer is not False, label

            summary = gc_instances()       # the registry-less sweep, with no record

            assert summary["sockets_removed"] == 0, label
            assert sock_path.exists(), label
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.settimeout(0.5)
            try:
                client.connect(str(sock_path))     # still reachable by name
            finally:
                client.close()
        finally:
            with contextlib.suppress(OSError):
                server.close()
            sock_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# UNPINNED GUARD, DISCLOSED — `_process_state`'s `rfind(b")")` comm-skip.
#
# Read this before editing the test below or the parse in
# `src/bn/transport.py::_process_state`. It is a coverage gap, not coverage.
#
# What IS pinned: that a non-UTF-8 `comm` does not raise (below). What is NOT
# pinned: WHERE the parse starts looking for the state character.
# `stat.rfind(b")")` -> `stat.find(b")")` leaves all three fenced test files
# GREEN.
#
# What a regression looks like in BEHAVIOUR: `comm` is the raw basename of
# the exec'd file and may itself contain `)`. Measured -- an executable named
# `x) Z (y` run on this host gives `/proc/<pid>/stat` = `<pid> (x) Z (y) S
# ...`; the HEAD parse answers `S`, the `find` parse answers `Z`. `Z` is in
# `_load_instance`'s dead-owner set, so `owner_alive` goes false for a LIVE
# process and every arm downstream treats that record as litter: a running
# bridge loses its registry and its log, at the whim of what some unrelated
# neighbour happens to be called.
#
# Why no pin ships: the attempted pin did not discriminate -- it stayed green
# with `find` in place -- and was deleted rather than shipped overclaiming.
# Operator ruling waives the gap on the condition that it is named here
# (#618).
# ---------------------------------------------------------------------------


def test_a_neighbour_the_kernel_names_in_non_utf8_bytes_is_not_an_outage(tmp_path, monkeypatch):
    """One unrelated process must not take every discovery-backed command down.

    ``/proc/<pid>/stat`` embeds the process's ``comm`` verbatim, and ``comm``
    is BYTES -- a neighbour whose executable basename holds a byte that is not
    UTF-8 puts that byte in the file. ``_process_state`` read it with
    ``read_text(encoding="utf-8")`` and caught only ``OSError``, so a
    ``UnicodeDecodeError`` escaped and ``list_instances()`` AND
    ``gc_instances()`` both died with a raw traceback because of a process
    that has nothing to do with this cache. Its sibling reader,
    ``proc_identity.process_start_ticks``, already catches ``ValueError``.

    Same root cause as the socket blocker of the previous round: a failing or
    lossy DECODE of bytes the kernel wrote. The state character lives AFTER
    the comm field, so the parse is done on bytes and the comm is never
    decoded at all; anything unparseable answers ``None`` -- unknowable, which
    no arm treats as evidence (#618).
    """
    if not Path("/proc/self/stat").exists():
        pytest.skip("Linux /proc only")
    from bn.transport import _process_state

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)

    # comm is the basename of the file that was exec'd, copied in raw.
    odd_name = tmp_path / os.fsdecode(b"py\xffx")
    os.symlink(sys.executable, odd_name)
    proc = subprocess.Popen([str(odd_name), "-c", "import time; time.sleep(30)"])
    sock_path = inst_dir / "oddcomm.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)                       # a live, serving neighbour
    record = inst_dir / "oddcomm.json"
    record.write_text(
        json.dumps({"pid": proc.pid, "socket_path": str(sock_path),
                    "instance_id": "oddcomm"}),
        encoding="utf-8",
    )
    log = inst_dir / "oddcomm.log"
    log.write_text("crash breadcrumb\n", encoding="utf-8")
    try:
        stat_path = Path(f"/proc/{proc.pid}/stat")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and b"\xff" not in stat_path.read_bytes():
            time.sleep(0.05)
        assert b"\xff" in stat_path.read_bytes(), "kernel did not keep the raw comm byte"

        assert _process_state(proc.pid) in {"R", "S", "D", "t", "T"}   # answered, not raised

        assert [inst.instance_id for inst in list_instances()] == ["oddcomm"]

        summary = gc_instances()

        assert summary["registries_purged"] == 0
        assert summary["logs_removed"] == 0
        assert summary["sockets_removed"] == 0
        assert record.exists() and log.exists() and sock_path.exists()
    finally:
        with contextlib.suppress(OSError):
            server.close()
        sock_path.unlink(missing_ok=True)
        proc.kill()
        proc.wait()


def test_a_bound_socket_whose_path_contains_a_space_is_still_found(tmp_path):
    """The space-preserving split, pinned in BOTH directions.

    ``/proc/net/unix`` is whitespace-separated and the bound path is its LAST
    field, so it is split on the first seven runs. A plain ``split()`` would
    truncate a cache path at its first space, no line would match, and the
    answer would come back as the positive fact "nothing is bound" about a
    socket that is bound and listening -- the sole corroboration behind every
    socket unlink in this module (#618). Nothing pinned that, and a guard
    proven only to EXIST says nothing about what it does when it fires.
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    root = tmp_path / "cache dir"          # a space, exactly where the listing puts it
    root.mkdir()
    sock_path = root / _PROBE_SOCK
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)
    try:
        assert path_has_bound_socket(sock_path) is True
        # The other direction: a space is not licence to match by prefix either.
        assert path_has_bound_socket(root / "never bound.sock") is False
    finally:
        with contextlib.suppress(OSError):
            server.close()
        sock_path.unlink(missing_ok=True)


def test_a_bound_socket_named_through_a_symlinked_dir_is_still_found(tmp_path):
    """The basename+realpath fallback, pinned in BOTH directions.

    The kernel lists the string ``bind`` was given. A record may spell the same
    endpoint differently -- a symlinked ``instances/`` -- and a literal byte
    comparison then fails on a socket that is bound and listening, which reads
    as the positive "nothing is bound" and unlinks a serving bridge's own
    endpoint. The fallback resolves both names; the basename filter is only a
    cheap pre-filter, so a DIFFERENT socket that happens to share a basename
    must still answer ``False``. A RELATIVE row is NOT covered here and is not
    resolvable at all -- see the relative-bound-path test, which is the case
    this fallback used to get wrong (#618).
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    real = tmp_path / "real"
    real.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    link = tmp_path / "link"
    os.symlink(real, link)
    sock_path = real / _PROBE_SOCK         # the kernel records THIS spelling
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)
    try:
        assert path_has_bound_socket(link / _PROBE_SOCK) is True
        assert path_has_bound_socket(other / _PROBE_SOCK) is False
    finally:
        with contextlib.suppress(OSError):
            server.close()
        sock_path.unlink(missing_ok=True)


def test_path_has_bound_socket_answers_the_same_for_str_and_path(tmp_path):
    """The argument is accepted as either spelling, and both agree.

    #733 F4: the function was str-tolerant on its first line and Path-only on
    its next, so a caller reading a registry path out of JSON got an
    AttributeError that read as a bridge defect. Both directions are pinned --
    a bound socket answers ``True`` for either spelling, and an unbound
    sibling answers ``False`` for either -- so the fix cannot be a blanket
    "accept anything and return None".
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    sock_path = tmp_path / _PROBE_SOCK
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)
    try:
        assert path_has_bound_socket(str(sock_path)) is True
        assert path_has_bound_socket(sock_path) is True

        absent = tmp_path / "never-bound.sock"
        assert path_has_bound_socket(str(absent)) is False
        assert path_has_bound_socket(absent) is False

        # A redundant separator is the shape where the two spellings used to
        # be able to diverge: `Path` normalizes it, a raw string does not.
        assert path_has_bound_socket(f"{tmp_path}//{_PROBE_SOCK}") is True
    finally:
        with contextlib.suppress(OSError):
            server.close()
        sock_path.unlink(missing_ok=True)


def test_a_symlink_target_holding_a_newline_is_unknowable_not_unbound(tmp_path):
    """The SECOND newline guard, which only a symlink target can reach.

    The first guard rejects a newline in the name the caller asked about. A
    name with no newline can still RESOLVE through one -- a symlinked cache
    root whose target holds a newline -- and the resolved form is what the
    fallback compares, so the line-oriented listing can never represent it.
    Without this guard the answer is ``False``, the fabricated positive that
    unlinks a bound and LISTENING socket. A source that cannot REPRESENT the
    question must answer ``None`` (#618).

    Both directions: a target WITHOUT a newline is resolved and answered
    truthfully, so the guard is not blanket over-refusal.
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    for label, target_name in (("newline", "target\nnewline"), ("plain", "target-plain")):
        target = tmp_path / target_name
        target.mkdir()
        link = tmp_path / f"link-{label}"      # the LINK's own name is newline-free
        os.symlink(target, link)
        sock_path = target / _PROBE_SOCK
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(sock_path))
        server.listen(1)                       # bound AND listening
        try:
            answer = path_has_bound_socket(link / _PROBE_SOCK)
            assert answer is (None if label == "newline" else True), label
        finally:
            with contextlib.suppress(OSError):
                server.close()
            sock_path.unlink(missing_ok=True)


def test_unlink_if_unchanged_destroys_nothing_for_a_caller_with_no_document(tmp_path):
    """"No document to compare" means no file was judged -- pinned both ways.

    Every destructive decision in this module is taken on evidence read before
    the unlink, and this is the re-check that makes the unlink act on the
    document that was judged rather than on the NAME. A caller that judged no
    document has nothing to re-check, so the answer is "keep": treating
    ``None`` as "matches whatever is there" would make the re-check a no-op
    and hand the name back to the unconditional unlink this exists to replace
    (#618). The live direction is pinned beside it so the guard cannot be
    widened into blanket retention.
    """
    from bn.transport import _unlink_if_unchanged

    path = tmp_path / "record.json"
    document = b'{"pid": 4321}'
    path.write_bytes(document)

    assert _unlink_if_unchanged(path, None) is False
    assert path.exists()
    assert _unlink_if_unchanged(path, b'{"pid": 1}') is False    # a different document
    assert path.exists()
    assert _unlink_if_unchanged(path, document) is True          # the one that was judged
    assert not path.exists()


def test_a_relative_bound_path_is_unknowable_not_unbound(tmp_path, monkeypatch):
    """The listing cannot represent the BINDER's cwd, so it cannot be resolved.

    ``/proc/net/unix`` holds the string ``bind()`` was given, verbatim. A
    relative cache root is a supported configuration -- the documented answer
    to the AF_UNIX path-length limit -- and the bridge then binds a RELATIVE
    string, which the kernel records as-is. ``os.path.realpath`` on that row
    resolves it against the READER's cwd, which is not the binder's and is
    nowhere in the file, so no row matched and the loop fell through to the
    positive claim "nothing is bound" about a socket that was bound AND
    listening: ``gc`` then unlinked a serving bridge's own endpoint and left
    it serving on an inode reachable by nobody.

    Same shape as the newline and the U+FFFD: a comparison through a
    transformation that LOSES information, answering ``False`` where the
    source cannot represent the question. It answers ``None`` instead.

    The other direction is pinned beside it, because "unknowable" that is too
    broad is its own defect: an unrelated relative row must not make every
    other path unknowable, so one with a different basename is skipped and
    that path still answers ``False`` (#618).
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    root = tmp_path / "cache"
    inst_dir = root / "instances"
    inst_dir.mkdir(parents=True)
    # The bridge binds the relative string a relative cache root produces.
    binder = subprocess.Popen(
        [sys.executable, "-c",
         "import socket, time, sys\n"
         "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
         "s.bind('instances/rel.sock')\n"
         "s.listen(1)\n"
         "print('bound', flush=True)\n"
         "time.sleep(30)\n"],
        cwd=str(root), stdout=subprocess.PIPE, text=True,
    )
    sock_path = inst_dir / "rel.sock"
    try:
        assert binder.stdout.readline().strip() == "bound"
        monkeypatch.chdir(tmp_path)        # a CLI run from anywhere but the binder's cwd
        monkeypatch.setenv("BN_CACHE_DIR", str(root))

        assert path_has_bound_socket(sock_path) is None
        # Narrow: the unresolvable row speaks only for its own basename.
        assert path_has_bound_socket(inst_dir / "unrelated.sock") is False

        summary = gc_instances()           # the registry-less orphan sweep

        assert summary["sockets_removed"] == 0
        assert sock_path.exists()
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(0.5)
        try:
            client.connect(str(sock_path))         # still reachable by name
        finally:
            client.close()
    finally:
        binder.kill()
        binder.wait()
        binder.stdout.close()
        sock_path.unlink(missing_ok=True)


def test_a_renamed_directory_makes_a_live_socket_unknowable_not_unbound(tmp_path, monkeypatch):
    """The listing holds the name ``bind`` was given, not the name it has now.

    Rename the directory of a socket that is still bound and LISTENING -- an
    ordinary operator action, no attacker and no unsupported configuration --
    and the kernel goes on listing the path the bridge bound. ``realpath`` then
    compares against a name that no longer resolves to anything, the row is
    passed over, and the loop falls through to the positive "nothing is bound"
    about a socket that is serving: ``gc`` reclaims the now registry-less file
    and leaves the bridge on an unlinked inode reachable by nobody.

    The fourth shape this listing cannot represent, after the newline, the
    non-UTF-8 byte and the relative row -- and the same rule answers all four:
    a name that cannot be compared is not evidence that nothing is bound, so
    the answer is ``None``.

    Narrow, in the other direction: only a row whose basename could be this
    path is unanswerable. A different basename is still ``False``, so one
    unlinked-but-bound socket elsewhere on the host cannot stop the sweep
    reaping anything (#618).
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.paths import socket_path_budget
    from bn.transport import path_has_bound_socket

    # Both names are deliberately SHORT, and the guard below is why. `sun_path`
    # holds 108 bytes including the NUL, and the RENAMED name is the longer of
    # the two -- so `bind` can succeed on the original path while `connect`
    # overflows on the moved one, which is a confusing half-failure. Under
    # pytest-xdist `tmp_path` gains a `popen-gw<N>/` component, and with the
    # previous `cache` / `cache-moved` spelling that pushed the moved path to
    # exactly 108 bytes: the suite was green serially and red under `-n`,
    # contradicting the xdist-clean claim in CLAUDE.md.
    root = tmp_path / "c"
    inst_dir = root / "instances"
    inst_dir.mkdir(parents=True)
    sock_path = inst_dir / "live.sock"
    moved = tmp_path / "moved"
    # Count BYTES, not characters: `sun_path` is a fixed byte array, so a
    # non-ASCII `tmp_path` spends more of the budget than its character count
    # shows and `len(str(...))` would wave through a path `connect` then
    # rejects -- reintroducing the raw OSError this guard exists to replace.
    # `socket_path_budget()` is the same limit the production code applies.
    budget = socket_path_budget()
    moved_len = len(os.fsencode(moved / "instances" / "live.sock"))
    if moved_len > budget:
        refuse_silent_skip(
            f"tmp_path makes the renamed socket path {moved_len} bytes, over the "
            f"{budget}-byte AF_UNIX limit; re-run with a shorter --basetemp "
            f"(pytest --basetemp=/tmp/bn)"
        )
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)                       # bound AND listening, and stays that way
    try:
        os.rename(root, moved)             # the operator moves the cache
        moved_sock = moved / "instances" / "live.sock"
        monkeypatch.setenv("BN_CACHE_DIR", str(moved))

        assert path_has_bound_socket(moved_sock) is None
        # Only same-basename rows are unanswerable.
        assert path_has_bound_socket(moved / "instances" / "other.sock") is False

        summary = gc_instances()           # the registry-less orphan sweep

        assert summary["sockets_removed"] == 0
        assert moved_sock.exists()
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(0.5)
        try:
            client.connect(str(moved_sock))        # still serving, still reachable
        finally:
            client.close()
    finally:
        with contextlib.suppress(OSError):
            server.close()
        (moved / "instances" / "live.sock").unlink(missing_ok=True)


def test_an_at_prefixed_row_is_unknowable_because_the_listing_conflates_two_things(tmp_path):
    """The listing prints an abstract socket and a path the same way.

    The kernel renders an abstract-namespace socket as ``@`` followed by its
    name, and that name may contain slashes -- so such a row can present a real
    cache socket's basename while naming no file at all. The tempting reading
    is that ``@`` therefore means "no file, answer ``False``". It does not: a
    PATHNAME socket's path is printed verbatim too, so a relative cache root
    whose first component begins with ``@`` produces a byte-identical row for a
    file that very much exists. Skipping every ``@`` row destroyed exactly that
    bridge's endpoint -- measured, one round after the relative-row fix that
    was supposed to close this shape.

    The listing cannot tell the two apart, so this reader cannot either, and
    the rule is the same as for the other four shapes: answer ``None``. The
    cost is retention -- an abstract socket whose name ends in an orphan's
    name keeps that orphan file from being reaped -- and that cost is real but
    it is not destruction, it is bounded by basename, and the same retention is
    reachable anyway by binding an absolute path and unlinking it (#618).
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    orphan = tmp_path / "orphan.sock"
    orphan.touch()                         # a leftover file, nothing bound to it
    pinner = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    pinner.bind("\0" + str(orphan))        # abstract, and ends in the same name
    pinner.listen(1)

    root = tmp_path / "@cache"             # a relative root starting with `@`
    inst_dir = root / "instances"
    inst_dir.mkdir(parents=True)
    binder = subprocess.Popen(
        [sys.executable, "-c",
         "import socket, time\n"
         "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
         "s.bind('@cache/instances/live.sock')\n"
         "s.listen(1)\n"
         "print('bound', flush=True)\n"
         "time.sleep(30)\n"],
        cwd=str(tmp_path), stdout=subprocess.PIPE, text=True,
    )
    live = inst_dir / "live.sock"
    try:
        assert binder.stdout.readline().strip() == "bound"
        # Indistinguishable rows, so neither may produce the destructive False.
        assert path_has_bound_socket(live) is not False
        assert path_has_bound_socket(orphan) is None
    finally:
        with contextlib.suppress(OSError):
            pinner.close()
        binder.kill()
        binder.wait()
        binder.stdout.close()
        live.unlink(missing_ok=True)


def test_discovery_keeps_a_record_whose_socket_could_not_be_probed(tmp_path, monkeypatch):
    """The same conflation, one screen away, in the loader's own arm.

    ``_load_instance`` routes on "registry with no socket", which it read with
    ``Path.exists()`` -- so an unreadable directory sent a record down the arm
    reserved for a bridge that died hard, and with its owner gone that arm
    purges without probing the socket at all. The probe the record would
    otherwise have faced is INCONCLUSIVE for that errno (``connect`` gives
    ``EACCES``, which establishes neither fact), so the file survived a real
    probe and was destroyed by an unreadable one. Absence has to be
    ESTABLISHED before it can route a destruction (#618).

    Both directions: a socket path that is genuinely gone still routes to that
    arm and a dead owner's record is still swept, which is the behaviour
    `#694` put there.
    """
    if os.geteuid() == 0:
        refuse_silent_skip("root ignores the directory mode this test relies on; "
                           "run the suite as a non-root user")
    from bn.transport import _process_alive

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    assert not _process_alive(gone.pid)          # an owner that is provably gone

    unreadable = inst_dir / "unreadable"
    unreadable.mkdir()
    blocked = unreadable / "blocked.sock"
    blocked.touch()
    # An ancestor that is a regular file: ENOTDIR, and no file can live there.
    wall = inst_dir / "wall"
    wall.write_text("not a directory\n", encoding="utf-8")
    for sid, sock_path in (("blocked", blocked),
                           ("absent", inst_dir / "absent.sock"),
                           ("notdir", wall / "notdir.sock")):
        (inst_dir / f"{sid}.json").write_text(
            json.dumps({"pid": gone.pid, "socket_path": str(sock_path),
                        "instance_id": sid}),
            encoding="utf-8",
        )
    unreadable.chmod(0o000)
    try:
        assert list_instances(include_unreachable=True) == []

        # Unreadable is not absent: the record stays.
        assert (inst_dir / "blocked.json").exists()
        # Genuinely absent, owner gone: swept exactly as before.
        assert not (inst_dir / "absent.json").exists()
        # ENOTDIR is as conclusive as ENOENT: no file can carry that name.
        assert not (inst_dir / "notdir.json").exists()
    finally:
        unreadable.chmod(0o700)


def test_an_unprobeable_record_is_hidden_rather_than_offered_as_a_bridge(tmp_path, monkeypatch):
    """Routing and destroying need different readings of the same absence.

    Narrowing what counts as "no socket" was right for the PURGE and wrong for
    the ROUTE: a record whose socket cannot even be stat'ed stopped being
    hidden and became a fully reachable instance, so a host with one healthy
    bridge suddenly had two and ``choose_instance`` failed with ambiguity --
    every discovery-backed command down, on a record nothing can reach. A
    socket this process cannot stat is one it certainly cannot serve through,
    which is what base did with it; the narrow reading belongs only on the arm
    that DELETES (#618).

    Both directions in one measurement: the healthy bridge beside it is still
    listed and still selected, and the unprobeable record is still on disk.
    """
    if os.geteuid() == 0:
        refuse_silent_skip("root ignores the directory mode this test relies on; "
                           "run the suite as a non-root user")
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    good_sock = inst_dir / "good.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(good_sock))
    server.listen(1)
    unreadable = inst_dir / "unreadable"
    unreadable.mkdir()
    for sid, sock_path in (("good", good_sock), ("blocked", unreadable / "blocked.sock")):
        (inst_dir / f"{sid}.json").write_text(
            json.dumps({"pid": owner.pid, "socket_path": str(sock_path),
                        "instance_id": sid}),
            encoding="utf-8",
        )
    unreadable.chmod(0o000)
    try:
        assert [inst.instance_id for inst in list_instances()] == ["good"]
        assert choose_instance(auto_start=False).instance_id == "good"
        assert (inst_dir / "blocked.json").exists()      # hidden, never destroyed
    finally:
        unreadable.chmod(0o700)
        with contextlib.suppress(OSError):
            server.close()
        good_sock.unlink(missing_ok=True)
        owner.kill()
        owner.wait()


def test_a_relative_row_is_unknowable_even_where_the_readers_cwd_resolves_it(tmp_path, monkeypatch):
    """The cwd-relative refusal, pinned on the input that isolates it.

    A relative row is normally rescued by the later "this name no longer
    resolves" arm, which is why deleting the relative refusal alone left the
    whole suite green. The input that separates them is a reader whose OWN cwd
    makes the row resolve -- to a different file with the same basename -- and
    there the fallback returns the destructive ``False`` about a socket that is
    bound and listening somewhere else entirely. The listing cannot carry the
    binder's cwd, so the row is unanswerable however well it resolves here
    (#618).
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    binder_root = tmp_path / "binder"
    (binder_root / "instances").mkdir(parents=True)
    reader_root = tmp_path / "reader"
    (reader_root / "instances").mkdir(parents=True)
    decoy = reader_root / "instances" / "rel.sock"
    decoy.touch()                          # the reader's cwd DOES resolve the row
    binder = subprocess.Popen(
        [sys.executable, "-c",
         "import socket, time\n"
         "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
         "s.bind('instances/rel.sock')\n"
         "s.listen(1)\n"
         "print('bound', flush=True)\n"
         "time.sleep(30)\n"],
        cwd=str(binder_root), stdout=subprocess.PIPE, text=True,
    )
    live = binder_root / "instances" / "rel.sock"
    try:
        assert binder.stdout.readline().strip() == "bound"
        monkeypatch.chdir(reader_root)

        assert path_has_bound_socket(live) is None
    finally:
        binder.kill()
        binder.wait()
        binder.stdout.close()
        live.unlink(missing_ok=True)


def test_a_bound_socket_whose_basename_holds_a_raw_byte_is_found(tmp_path):
    """The bytes comparison, pinned where only bytes can answer.

    Decoding the listing with ``errors="replace"`` was the round-18 blocker,
    and until this test the guard against it was pinned only where the odd byte
    sat in the cache ROOT -- there the mangled row stops resolving and the
    "name no longer exists" arm answers ``None`` anyway, so restoring the lossy
    decode left the suite green. With the byte in the BASENAME the mangled row
    still resolves to an existing directory and the basename filter simply
    fails, which falls through to the destructive ``False`` about a socket that
    is bound AND listening (#618).
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    sock_path = tmp_path / os.fsdecode(b"od\xffd.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)
    try:
        assert path_has_bound_socket(sock_path) is True
        assert path_has_bound_socket(tmp_path / os.fsdecode(b"ot\xffr.sock")) is False
    finally:
        with contextlib.suppress(OSError):
            server.close()
        sock_path.unlink(missing_ok=True)


def test_a_socket_path_the_syscall_layer_cannot_express_does_not_crash_gc(tmp_path, monkeypatch):
    """An unnameable path is a refusal, never a traceback.

    A registry may carry a ``socket_path`` no syscall can take -- an embedded
    NUL survives JSON, a Path and every comparison in this module, and only
    ``stat`` rejects it, with ``ValueError`` rather than ``OSError``. Uncaught,
    that took ``gc_instances()`` down for every other instance on the host,
    which is the availability class this PR exists to close. Such a name
    resolves to nothing, and it is conclusively absent rather than merely
    unanswered. What each record's OWNER is doing then decides its fate, by
    the two routes this module keeps apart: a DEAD owner's record is litter
    and the next discovery sweeps it, while a LIVE owner's record is refused
    by every caller and destroyed by nobody -- the disclosed retention, whose
    log gc leaves alone with it. Both routes are asserted here, because an
    earlier version of this docstring claimed an outcome neither pinned (#618).
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    for sid, pid in (("alive", owner.pid), ("gone", gone.pid)):
        (inst_dir / f"{sid}.json").write_text(
            json.dumps({"pid": pid, "socket_path": f"{inst_dir}/n\x00ul.sock",
                        "instance_id": sid}),
            encoding="utf-8",
        )
        (inst_dir / f"{sid}.log").write_text("x\n", encoding="utf-8")
    try:
        assert list_instances(include_unreachable=True) == []   # must not raise

        # The dead owner's record is litter: that discovery already swept it.
        assert not (inst_dir / "gone.json").exists()
        # The live owner's is kept by discovery, and gc keeps it too.
        assert (inst_dir / "alive.json").exists()

        summary = gc_instances()                                # must not raise

        assert summary["live_instances"] == 0
        assert summary["registries_purged"] == 0
        # ``gone.log`` outlived its registry and goes; the retained record's
        # log is shielded by the registry gc refuses to delete.
        assert summary["logs_removed"] == 1
        assert sorted(p.name for p in inst_dir.iterdir()
                      if p.name != ".spawn.lock") == ["alive.json", "alive.log"]
    finally:
        owner.kill()
        owner.wait()


def test_a_socket_bound_under_a_newline_name_is_unknowable_not_unbound(tmp_path):
    """The FIRST newline refusal, pinned on the only input that isolates it.

    Two guards refuse a newline: one on the name as asked, one on what it
    resolves to. Where both hold the newline either one covers the case, which
    is why deleting the first alone left the suite green. Separate them with a
    SYMLINK whose own name carries the newline and whose target does not: the
    bridge binds through the link, so the kernel's row holds the newline and is
    torn across two lines -- neither of which parses as a row -- while the
    resolved name is newline-free and the second guard never fires. The reader
    then sees no match and would answer the destructive ``False`` about a
    socket that is bound AND listening (#618).
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    plain = tmp_path / "plain"
    plain.mkdir()
    link = tmp_path / "link\nnewline"      # the NAME holds it; the target does not
    os.symlink(plain, link)
    sock_path = link / "live.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))            # the kernel records the newline spelling
    server.listen(1)
    try:
        assert path_has_bound_socket(sock_path) is None
    finally:
        with contextlib.suppress(OSError):
            server.close()
        (plain / "live.sock").unlink(missing_ok=True)


def test_an_unreadable_kernel_listing_is_unknowable_not_unbound(tmp_path, monkeypatch):
    """The source being ABSENT is the off-Linux case, and it was unpinned.

    Every socket unlink in this module rests on this reader's ``False``, and
    the one input that makes the source unavailable -- the listing cannot be
    read at all, which is every platform without ``/proc`` -- had no test that
    exercised the real arm: the two "no /proc" tests monkeypatch
    ``path_has_bound_socket`` itself, so they ASSUME the answer under test.
    Mutating that arm to ``False`` left the whole file green while ``gc``
    unlinked a bound-and-listening socket. The failure of a SOURCE is not
    evidence about the question it was asked (#618).

    The other direction is pinned beside it: with the listing readable again,
    the same sweep still reaps a genuine leftover, so "unknowable" has not
    become blanket retention.
    """
    if not Path("/proc/net/unix").exists():
        pytest.skip("Linux /proc/net/unix only")
    from bn.transport import path_has_bound_socket

    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    sock_path = inst_dir / "live.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)                       # bound AND listening, no registry
    leftover = inst_dir / "leftover.sock"
    leftover.touch()                       # a real orphan, nothing bound to it
    real_read_bytes = Path.read_bytes
    source_unreadable = [True]

    def maybe_unreadable(self, *args, **kwargs):
        if source_unreadable[0] and str(self) == "/proc/net/unix":
            raise OSError(errno.ENOENT, "no such file")
        return real_read_bytes(self, *args, **kwargs)

    try:
        monkeypatch.setattr(Path, "read_bytes", maybe_unreadable)

        assert path_has_bound_socket(sock_path) is None
        assert gc_instances()["sockets_removed"] == 0
        assert sock_path.exists() and leftover.exists()

        source_unreadable[0] = False       # the source is readable again

        summary = gc_instances()

        assert summary["sockets_removed"] == 1          # the orphan, and only it
        assert not leftover.exists()
        assert sock_path.exists()
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(0.5)
        try:
            client.connect(str(sock_path))
        finally:
            client.close()
    finally:
        with contextlib.suppress(OSError):
            server.close()
        sock_path.unlink(missing_ok=True)


def test_a_name_no_file_can_carry_is_conclusively_absent(tmp_path):
    """``_path_is_absent``'s conclusive set, asserted rather than described.

    The docstring names four conclusive failures and one that is not. Only
    ``ENOENT`` and ``ENOTDIR`` were pinned, so the ``ENAMETOOLONG`` arm this
    round's text newly asserts could be flipped with the file green. A wrong
    answer here only retains a record, which is the safe direction -- but an
    unasserted claim in a docstring about destruction evidence is exactly what
    the last five rounds kept finding (#618).
    """
    from bn.transport import _path_is_absent

    present = tmp_path / "present.sock"
    present.touch()

    assert _path_is_absent(present) is False
    assert _path_is_absent(tmp_path / "missing.sock") is True
    assert _path_is_absent(tmp_path / ("L" * 9000)) is True      # ENAMETOOLONG
    assert _path_is_absent(Path(f"{tmp_path}/n\x00ul.sock")) is True
    # A raw byte is NOT unnameable: it is how a real name survives a decode.
    raw = tmp_path / os.fsdecode(b"ra\xffw.sock")
    raw.touch()
    assert _path_is_absent(raw) is False


def test_a_live_owner_whose_state_cannot_be_read_is_not_litter(tmp_path, monkeypatch):
    """An unreadable process STATE is not a dead owner -- pinned destructively.

    ``owner_alive`` is ``_process_alive(pid) and process_state not in
    {"Z","X","x"}``, and the second half is a BLACKLIST on purpose:
    ``_process_state`` answers ``None`` wherever ``/proc`` is absent, which is
    every record on a platform this PR names repeatedly. Two plausible wrong
    forms -- requiring the state to be readable, or whitelisting the states
    that count as running -- turn ``None`` into "the owner is gone", and the
    shared predicate then makes every record on that host litter. Nothing
    pinned that direction: both mutations left all three fenced test files
    green while a live bridge lost its registry AND its log, with the socket
    spared only by the unrelated kernel-proof gate in the sweep (#618).
    """
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    inst_dir = instances_dir()
    inst_dir.mkdir(parents=True, exist_ok=True)
    # The platform with no /proc: the state is unknowable, not dead.
    monkeypatch.setattr("bn.transport._process_state", lambda pid: None)
    record = inst_dir / "socketless.json"
    record.write_text(
        json.dumps(_registry_payload(inst_dir / "socketless.sock", pid=os.getpid(),
                                     instance_id="socketless")),
        encoding="utf-8",
    )
    log = inst_dir / "socketless.log"
    log.write_text("bridge output\n", encoding="utf-8")

    assert list_instances() == []                 # hidden, as it is at base
    assert record.exists() and log.exists()       # and not destroyed

    summary = gc_instances()

    assert summary["registries_purged"] == 0
    assert summary["logs_removed"] == 0
    assert record.exists()
    assert log.read_text(encoding="utf-8") == "bridge output\n"
