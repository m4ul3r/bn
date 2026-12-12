from __future__ import annotations

import enum
import importlib
import importlib.util
import io
import json
import os
import shlex
import socket
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from _bridge_fakes import *  # noqa: F401,F403


def _same_uid_conn():
    """Fake accepted-socket whose SO_PEERCRED reports THIS process's uid, so the
    #612 peer-credential gate in ``handle()`` lets the request through -- the
    same-process/same-user case every handler test here models. Harmless on the
    ``_write_response``-only tests that never read it."""
    import os as _os
    import struct as _struct

    class _Conn:
        def getsockopt(self, level, optname, buflen):
            packed = _struct.pack("3i", _os.getpid(), _os.getuid(), _os.getgid())
            return packed[:buflen]

    return _Conn()


def test_resolve_rename_target_rejects_ambiguous_function_identifier(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        functions=[
            _FakeFunction(0x401000, "duplicate_name"),
            _FakeFunction(0x402000, "duplicate_name"),
        ]
    )

    with pytest.raises(bridge.OperationFailure, match="Ambiguous function identifier"):
        instance._resolve_rename_target(bv, "duplicate_name", "function")


def test_find_function_auto_resolves_impl_over_import_stub(monkeypatch):
    """A name shared by a PLT/import stub and the real implementation resolves
    to the IMPLEMENTATION instead of erroring -- the stub is distinguishable by
    symbol.type, so the common collision Just Works with no new CLI surface
    (#122)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    stub = _FakeFunction(0x401030, "send")        # PLT/import trampoline
    stub.symbol = _FakeSymbol("ImportedFunctionSymbol")
    impl = _FakeFunction(0x401500, "send")        # real body
    impl.symbol = _FakeSymbol("FunctionSymbol")
    bv = _FakeBV(functions=[stub, impl])

    fn = instance._find_function(bv, "send")
    assert int(fn.start) == 0x401500

    # the rename resolver shares the same chokepoint -> same auto-resolution
    target = instance._resolve_rename_target(bv, "send", "function")
    assert target["address"] == 0x401500


def test_refresh_updates_analysis_and_returns_target_info(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()

    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {"selector": "SnailMail_unwrapped.exe.bndb"})

    result = instance._refresh("active")

    assert result["refreshed"] is True
    assert result["target"]["selector"] == "SnailMail_unwrapped.exe.bndb"
    assert "refresh" in bv.events


def test_refresh_does_not_hold_target_lock_during_analysis(monkeypatch):
    """#321: refresh must run the (long) analysis holding only the write gate, NOT
    the exclusive target lock, so concurrent reads stay responsive and an agent can
    poll progress. Verify a reader can take the read lock while
    update_analysis_and_wait() runs -- if refresh held the write lock this would
    block."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    reader_got_lock = {"v": False}

    class _AnalysisBV(_FakeMutationBV):
        def update_analysis_and_wait(self):
            super().update_analysis_and_wait()

            def reader():
                with instance._target_lock.read():
                    reader_got_lock["v"] = True

            t = threading.Thread(target=reader)
            t.start()
            t.join(timeout=2.0)  # bounded so a regression fails instead of hanging

    bv = _AnalysisBV()
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {})

    instance._refresh("active")

    assert reader_got_lock["v"] is True  # read lock was grantable mid-analysis


def test_refresh_tail_read_runs_under_read_lock(monkeypatch):
    """#321 audit P1: the response-building read at the END of _refresh (after the
    analysis, after the write gate is released) must run under the read lock, so a
    queued writer can't mutate the same view concurrently with the read."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    result_holder = {}

    def fake_target_info(selector):
        # A writer must be excluded while this tail read runs.
        acquired = {"v": None}

        def writer():
            with instance._target_lock.write():
                acquired["v"] = True

        t = threading.Thread(target=writer, daemon=True)
        t.start()
        t.join(timeout=1.0)
        result_holder["writer_blocked"] = acquired["v"] is None
        return {}

    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", fake_target_info)

    instance._refresh("active")

    assert result_holder["writer_blocked"] is True  # write lock unavailable during tail read


def test_refresh_keeps_unanalyzed_flag_when_analysis_yields_no_functions(monkeypatch):
    """#321 audit P3: refreshing a #458 raw-restore-failed .bndb (no product view,
    still 0 functions after analysis) must stay analysis_state=unanalyzed rather than
    being mislabeled 'full' just because refresh ran."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()  # exposes no functions -> _view_function_count == 0
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {})
    bridge._unanalyzed_views.add(bv)

    instance._refresh("active")

    assert bv in bridge._unanalyzed_views  # 0 functions -> stays flagged unanalyzed
    bridge._unanalyzed_views.discard(bv)


def test_refresh_resolves_target_under_write_gate(monkeypatch):
    """#522 (TOCTOU): refresh is @op lock="none", so dispatch takes no lock. It must
    acquire the write gate BEFORE resolving the view -- otherwise a concurrent
    close_binary/save_database (lock="write") could invalidate the view between the
    resolve and the gate acquisition, and update_analysis_and_wait() would run on a
    dead view. Assert the gate is already held at the moment _resolve_view runs."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    gate_held_at_resolve = {"v": None}

    def recording_resolve(selector):
        # threading.Lock.locked() is True while the `with self._write_gate:` block holds it.
        gate_held_at_resolve["v"] = instance._write_gate.locked()
        return bv

    monkeypatch.setattr(instance, "_resolve_view", recording_resolve)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {})

    instance._refresh("active")

    assert gate_held_at_resolve["v"] is True  # gate acquired before the target was resolved


@pytest.mark.parametrize("selector,no_wait,shared_gate", [
    ("active", False, False),
    ("another-target", False, False),
    ("active", True, False),
    ("active", False, True),
])
def test_second_refresh_refuses_before_first_finishes(
        monkeypatch, selector, no_wait, shared_gate):
    """#1020: duplicate refreshes never queue, even through a GUI successor."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    requester = bridge.BinaryNinjaBridge() if shared_gate else instance
    if shared_gate:
        requester._write_gate = instance._write_gate
    bv = _FakeMutationBV()
    analyzing, release = threading.Event(), threading.Event()
    analyzed = []
    first_result = {}
    second_result = {}
    second_done = threading.Event()

    def analyze():
        analyzed.append(True)
        analyzing.set()
        assert release.wait(10), "refresh was never released"

    bv.update_analysis_and_wait = analyze
    bv.analysis_progress = types.SimpleNamespace(count=1879, total=2117)
    monkeypatch.setattr(instance, "_resolve_view", lambda target: bv)
    monkeypatch.setattr(instance, "_target_info", lambda target: {})
    first = threading.Thread(target=lambda: first_result.update(instance.dispatch(
        {"op": "refresh", "target": "active", "id": "first"})), daemon=True)

    def request_again():
        second_result.update(requester.dispatch(
            {"op": "refresh", "target": selector, "id": "second", "no_wait": no_wait}))
        second_done.set()

    second = threading.Thread(target=request_again, daemon=True)
    try:
        first.start()
        assert analyzing.wait(5)
        with instance._write_gate._state:
            instance._write_gate._refresh["since"] = time.monotonic() - 12
        second.start()
        assert second_done.wait(2), "duplicate refresh waited on the running analysis"
        assert first.is_alive() and not release.is_set()
        assert analyzed == [True]
        assert second_result["ok"] is False
        message = second_result["error"]
        assert "refresh is already running" in message
        assert "count=1879, total=2117" in message
        assert "not overall completion or time remaining" in message
        assert int(message.split("started ")[1].split("s ago")[0]) >= 12
        assert "do not start another refresh" in message
        assert instance._write_gate.status("second")["waiting"] is False
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert first_result["ok"] is True
    assert instance._write_gate._refresh is None
    assert not instance._write_gate.locked()


def test_second_refresh_refuses_while_first_is_queued_on_another_writer(monkeypatch):
    """Reserve before waiting: two refreshes queued behind a write are duplicates."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {})
    release, writer = _exclusive_write_parked(bridge, instance)
    first_result, second_result = {}, {}
    second_done = threading.Event()
    first = threading.Thread(target=lambda: first_result.update(instance.dispatch(
        {"op": "refresh", "target": "active", "id": "first"})), daemon=True)

    def request_again():
        second_result.update(instance.dispatch(
            {"op": "refresh", "target": "active", "id": "second"}))
        second_done.set()

    second = threading.Thread(target=request_again, daemon=True)
    try:
        first.start()
        deadline = time.monotonic() + 5
        while not instance._write_gate.status("first")["waiting"]:
            assert time.monotonic() < deadline, "first refresh never queued"
            time.sleep(0.01)
        second.start()
        assert second_done.wait(2), "duplicate queued instead of refusing"
        assert "refresh is already pending" in second_result["error"]
        assert "requested " in second_result["error"]
        assert "do not start another refresh" in second_result["error"]
        assert "refresh" not in bv.events
    finally:
        release.set()
        writer.join(5)
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert first_result["ok"] is True
    assert bv.events.count("refresh") == 1
    assert instance._write_gate._refresh is None


@pytest.mark.parametrize("first_queued", [False, True])
def test_bare_cli_second_refresh_refuses_without_target_preflight(
        monkeypatch, capsys, first_queued):
    """The CLI must reach the reservation even behind an exclusive writer."""
    import bn.cli
    import bn.transport

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    selected = types.SimpleNamespace(
        instance_id="modern", meta={"capabilities": {"refresh_target_gate": True}})
    bv = _FakeMutationBV()
    analyzing, release_analysis = threading.Event(), threading.Event()
    first_result, second_result = {}, {}
    second_done = threading.Event()
    calls = []

    def analyze():
        bv.events.append("refresh")
        # Simulate an exclusive target phase while analysis is running: even
        # a read-only capability/target probe would block before the reservation.
        with instance._target_lock.write():
            analyzing.set()
            assert release_analysis.wait(10), "analysis was never released"

    def send(selected_instance, op, *, params=None, target=None, **kwargs):
        assert selected_instance is selected
        calls.append(op)
        response = instance.dispatch({
            "op": op, "params": params, "target": target, "id": "bare-cli"})
        if not response["ok"]:
            raise bn.cli.BridgeError(response["error"])
        return response

    def request_again():
        try:
            second_result["rc"] = bn.cli.main(["refresh"])
        finally:
            second_done.set()

    bv.update_analysis_and_wait = analyze
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {})
    monkeypatch.setattr(bn.transport, "choose_instance", lambda *a, **k: selected)
    monkeypatch.setattr(bn.transport, "_send_request_to_instance", send)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    release_writer, writer = (
        _exclusive_write_parked(bridge, instance) if first_queued else (None, None))
    first = threading.Thread(target=lambda: first_result.update(instance.dispatch(
        {"op": "refresh", "target": "active", "id": "first"})), daemon=True)
    second = threading.Thread(target=request_again, daemon=True)
    try:
        first.start()
        if first_queued:
            deadline = time.monotonic() + 5
            while not instance._write_gate.status("first")["waiting"]:
                assert time.monotonic() < deadline, "first refresh never queued"
                time.sleep(0.01)
        else:
            assert analyzing.wait(5)
        second.start()
        assert second_done.wait(2), "bare refresh blocked before duplicate refusal"
        assert calls == ["refresh"], "bare refresh must not send list_targets"
        assert second_result["rc"] == 2
        error = capsys.readouterr().err
        assert ("refresh is already pending" if first_queued
                else "refresh is already running") in error
        assert "do not start another refresh" in error
        assert first.is_alive()
    finally:
        release_analysis.set()
        if release_writer is not None:
            release_writer.set()
            writer.join(5)
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert first_result["ok"] is True
    assert bv.events.count("refresh") == 1
    assert instance._write_gate._refresh is None


@pytest.mark.parametrize("target_count,selector", [
    (0, None), (1, None), (2, None), (2, "active"),
])
def test_cli_refresh_resolves_bare_target_under_gate_but_preserves_explicit_active(
        monkeypatch, capsys, target_count, selector):
    import bn.cli
    import bn.transport

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    selected = types.SimpleNamespace(
        instance_id="modern", meta={"capabilities": {"refresh_target_gate": True}})
    views = [_FakeMutationBV() for _ in range(target_count)]
    for index, view in enumerate(views):
        view.file = types.SimpleNamespace(
            filename=f"/tmp/target-{index}", session_id=str(index + 1))
    calls, snapshots, reply_selectors = [], [], []

    def collect(*, strict=False):
        snapshots.append((strict, instance._write_gate.locked()))
        return views, True

    def send(selected_instance, op, *, params=None, target=None, **kwargs):
        assert selected_instance is selected
        calls.append(op)
        response = instance.dispatch({"op": op, "params": params, "target": target})
        if not response["ok"]:
            raise bn.cli.BridgeError(response["error"])
        return response

    monkeypatch.setattr(bridge, "_collect_open_views_state", collect)
    monkeypatch.setattr(bridge, "_active_binary_view", lambda: views[-1] if views else None)
    monkeypatch.setattr(instance, "_target_info",
                        lambda selector: reply_selectors.append(selector) or {})
    monkeypatch.setattr(bn.transport, "choose_instance", lambda *a, **k: selected)
    monkeypatch.setattr(bn.transport, "_send_request_to_instance", send)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    argv = ["refresh"] + (["-t", selector] if selector is not None else [])
    succeeds = target_count == 1 or selector == "active"
    assert bn.cli.main(argv) == (0 if succeeds else 2)
    assert calls == ["refresh"]
    assert snapshots[0] == (selector is None, True)
    if succeeds:
        assert views[-1].events.count("refresh") == 1
        assert len(reply_selectors) == 1
        if selector is None:
            assert isinstance(reply_selectors[0], bridge.PinnedTarget)
        else:
            assert reply_selectors == ["active"]
    else:
        assert all("refresh" not in view.events for view in views)
        assert reply_selectors == []
        error = capsys.readouterr().err
        assert ("No BinaryView targets are open" if target_count == 0
                else "explicit target when multiple targets are open") in error
    assert instance._write_gate._refresh is None


@pytest.mark.parametrize("failure_at", ["resolve", "analysis", "no_wait"])
def test_failed_refresh_releases_its_reservation(monkeypatch, failure_at):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {})

    def fail(*args):
        raise RuntimeError("synthetic refresh failure")

    with monkeypatch.context() as failure_patch:
        if failure_at == "resolve":
            failure_patch.setattr(instance, "_resolve_view", fail)
        elif failure_at == "analysis":
            failure_patch.setattr(bv, "update_analysis_and_wait", fail)
        if failure_at == "no_wait":
            with instance._write_gate:
                response = instance.dispatch(
                    {"op": "refresh", "target": "active", "no_wait": True})
        else:
            response = instance.dispatch({"op": "refresh", "target": "active"})
        assert response["ok"] is False
    assert instance._write_gate._refresh is None
    assert bv not in bridge._refreshing_views
    assert instance.dispatch({"op": "refresh", "target": "active"})["ok"] is True


def _refresh_parked_on_gate(monkeypatch, bridge, instance):
    """Start a dispatched refresh whose analysis blocks until released."""
    bv = _FakeMutationBV()
    analyzing = threading.Event()
    release = threading.Event()

    def analyze():
        analyzing.set()
        assert release.wait(timeout=5.0), "test driver never released the refresh"

    bv.update_analysis_and_wait = analyze
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {})
    thread = threading.Thread(
        target=instance.dispatch,
        args=({"op": "refresh", "params": {}, "target": "active", "id": "refresh-1"},),
        daemon=True,
    )
    thread.start()
    assert analyzing.wait(timeout=5.0)
    return release, thread


def test_write_queued_behind_refresh_is_reported_by_write_gate_status(monkeypatch):
    """#976: a write-gated request behind a running refresh used to wait with
    nothing able to say so. `write_gate_status` must answer -- while the gate is
    held -- that this request id is queued, and behind which op."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    release, refresh = _refresh_parked_on_gate(monkeypatch, bridge, instance)

    def status(request_id):
        response = instance.dispatch(
            {"op": "write_gate_status", "params": {"request_id": request_id}})
        assert response["ok"] is True, response
        return response["result"]

    writer = threading.Thread(
        target=instance.dispatch,
        args=({"op": "py_exec", "params": {"script": "1"}, "target": "active", "id": "write-1"},),
        daemon=True,
    )
    try:
        assert status("write-1")["waiting"] is False  # not sent yet
        writer.start()
        deadline = time.monotonic() + 5.0
        while not status("write-1")["waiting"]:
            assert time.monotonic() < deadline, "queued write never reported as waiting"
            time.sleep(0.01)
        observed = status("write-1")
        assert observed["holder"]["op"] == "refresh"
        assert observed["holder"]["elapsed_seconds"] >= 0
        assert status("some-other-request")["waiting"] is False
    finally:
        release.set()
        refresh.join(timeout=5.0)
        writer.join(timeout=5.0)

    assert not writer.is_alive()
    after = status("write-1")
    assert after == {"kind": "write_gate_status", "request_id": "write-1",
                     "waiting": False, "holder": None}


@pytest.mark.parametrize("payload", [
    {"op": "py_exec", "params": {"script": "1"}},                     # lock="write"
    {"op": "set_comment", "params": {"comment": "x", "address": "0x1000"}},  # self-locking
])
def test_no_wait_write_refuses_busy_instead_of_queueing_behind_refresh(monkeypatch, payload):
    """#976: `no_wait` turns the silent queue into an immediate `busy:` refusal
    that names what holds the gate -- for a lock="write" op and for a mutation
    that takes the gate inside its own body alike."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    release, refresh = _refresh_parked_on_gate(monkeypatch, bridge, instance)
    try:
        started = time.monotonic()
        response = instance.dispatch(
            {**payload, "target": "active", "id": "write-1", "no_wait": True})
        assert time.monotonic() - started < 1.0
    finally:
        release.set()
        refresh.join(timeout=5.0)

    assert response["ok"] is False
    assert response["error"].startswith("busy: refresh in progress (started ")
    assert "BN_NO_WAIT" in response["error"]
    assert instance._write_gate.locked() is False


def _exclusive_write_parked(bridge, instance, op="set_comment"):
    """Hold the write gate AND the exclusive target lock as request *op* would."""
    holding = threading.Event()
    release = threading.Event()

    def write():
        with bridge._gate_request_context(op, "write-1", False), \
                instance._write_operation_lock():
            holding.set()
            release.wait(10)

    thread = threading.Thread(target=write, daemon=True)
    thread.start()
    assert holding.wait(5)
    return release, thread


def test_read_queued_behind_an_exclusive_write_is_reported_and_refusable(monkeypatch):
    """#992 review: a read waiting on the exclusive target lock got no notice
    and ignored BN_NO_WAIT, which only the write gate honoured. After Restart
    Bridge the holder can be a write the OLD bridge is still running, so the
    read would wait with nothing able to say why. `no_wait` must refuse it
    naming the holder, and `write_gate_status` must report a queued read."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    release, writer = _exclusive_write_parked(bridge, instance)

    def status(request_id):
        response = instance.dispatch(
            {"op": "write_gate_status", "params": {"request_id": request_id}})
        assert response["ok"] is True, response
        return response["result"]

    reads: dict = {}
    reader = threading.Thread(
        target=lambda: reads.update(r=instance.dispatch(
            {"op": "list_targets", "params": {}, "id": "read-1"})),
        daemon=True,
    )
    try:
        started = time.monotonic()
        refused = instance.dispatch(
            {"op": "list_targets", "params": {}, "id": "read-0", "no_wait": True})
        assert time.monotonic() - started < 1.0
        assert refused["ok"] is False
        assert refused["error"].startswith("busy: set_comment in progress (started ")
        assert "list_targets needs to read the open views" in refused["error"]

        reader.start()
        deadline = time.monotonic() + 5.0
        while not status("read-1")["waiting"]:
            assert time.monotonic() < deadline, "queued read never reported as waiting"
            time.sleep(0.01)
        assert status("read-1")["holder"]["op"] == "set_comment"
        assert "r" not in reads
    finally:
        release.set()
        writer.join(timeout=5.0)
        if reader.ident is not None:
            reader.join(timeout=5.0)

    assert reads["r"]["ok"] is True, reads
    assert status("read-1")["waiting"] is False


def test_no_wait_read_still_answers_during_a_gate_only_refresh(monkeypatch):
    """#992 review: reads answer while `refresh` analyses under the write gate
    alone (#321); `no_wait` refuses a read only when it would actually wait."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    release, refresh = _refresh_parked_on_gate(monkeypatch, bridge, instance)
    try:
        response = instance.dispatch(
            {"op": "list_targets", "params": {}, "id": "read-0", "no_wait": True})
    finally:
        release.set()
        refresh.join(timeout=5.0)
    assert response["ok"] is True, response


def test_no_wait_refresh_that_ran_is_not_refused_at_its_reply(monkeypatch):
    """#992 review round 2: refresh builds its reply under a read lock AFTER its
    analysis. With a writer queued for the views at that moment, a `no_wait`
    refresh answered `busy: ... refused instead of queued` although the
    analysis had run and its flags were cleared. A request that already did
    its work waits for the reply read instead."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    analyzed: list[bool] = []
    bv.update_analysis_and_wait = lambda: analyzed.append(True)
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance, "_target_info", lambda selector: {"selector": "sample"})
    writer_done = threading.Event()

    def queued_load():
        with bridge._gate_request_context("load_binary", "load-1", False), \
                instance._target_lock.write():
            time.sleep(0.05)
        writer_done.set()

    def count_inside_exclusive_phase(view):
        # Runs while refresh holds the views exclusively: queue a writer so it
        # is waiting the moment refresh moves on to its reply read.
        threading.Thread(target=queued_load, daemon=True).start()
        deadline = time.monotonic() + 5.0
        while not instance._target_lock._queued_writers:
            assert time.monotonic() < deadline, "the load never queued"
            time.sleep(0.005)
        return 1

    monkeypatch.setattr(bridge, "_view_function_count", count_inside_exclusive_phase)

    response = instance.dispatch(
        {"op": "refresh", "params": {}, "target": "active", "id": "refresh-1", "no_wait": True})

    assert response["ok"] is True, response
    assert response["result"] == {"refreshed": True, "target": {"selector": "sample"}}
    assert analyzed == [True]
    assert writer_done.wait(5.0)


def test_no_wait_read_names_a_writer_that_is_only_queued(monkeypatch):
    """#992 review round 2: writer priority makes a new read wait while a
    writer is merely QUEUED behind other readers; the refusal and the status
    named nothing (`another write in progress`, holder None)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    lock = instance._target_lock
    release_read = threading.Event()
    reading = threading.Event()

    def long_read():
        with lock.read():
            reading.set()
            release_read.wait(10)

    def queued_close():
        with bridge._gate_request_context("close_binary", "close-1", False), lock.write():
            pass

    reader = threading.Thread(target=long_read, daemon=True)
    writer = threading.Thread(target=queued_close, daemon=True)
    try:
        reader.start()
        assert reading.wait(5.0)
        writer.start()
        deadline = time.monotonic() + 5.0
        while not lock._queued_writers:
            assert time.monotonic() < deadline, "the close never queued"
            time.sleep(0.005)

        refused = instance.dispatch(
            {"op": "list_targets", "params": {}, "id": "read-0", "no_wait": True})
        assert refused["ok"] is False
        assert refused["error"].startswith("busy: close_binary queued for the open views (waiting ")
        holder = lock.read_status("read-0")["holder"]
        assert holder["op"] == "close_binary" and holder["queued"] is True
    finally:
        release_read.set()
        reader.join(5.0)
        writer.join(5.0)


def test_exclusive_holder_is_cleared_on_release(monkeypatch):
    """#992 review round 2: a holder left behind after release would name a
    finished write in every later refusal and waiting notice."""
    bridge = _load_bridge(monkeypatch)
    lock = bridge.BinaryNinjaBridge()._target_lock
    with bridge._gate_request_context("set_comment", "w-1", False), lock.write():
        assert lock.read_status("r-1")["holder"]["op"] == "set_comment"
    assert lock.read_status("r-1") == {"waiting": False, "holder": None}


def test_detached_load_names_itself_as_the_holder(monkeypatch, tmp_path):
    """#992 review round 2: the detached `load_binary_async` worker runs outside
    any request, so a read refused behind its exclusive load said only
    `another write in progress`."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    sample = tmp_path / "sample"
    sample.write_bytes(b"\x7fELF")
    loading = threading.Event()
    release = threading.Event()

    def load(path, **kwargs):
        with instance._target_lock.write():
            loading.set()
            release.wait(10)
        return {"targets": []}

    monkeypatch.setattr(instance, "_load_binary", load)
    try:
        instance._load_binary_async(str(sample))
        assert loading.wait(5.0)
        refused = instance.dispatch(
            {"op": "list_targets", "params": {}, "id": "read-0", "no_wait": True})
    finally:
        release.set()
        for thread in list(instance._load_job_threads.values()):
            thread.join(5.0)
    assert refused["ok"] is False
    assert refused["error"].startswith("busy: load_binary_async in progress (started ")


def test_mutation_reanalysis_runs_under_gate_not_exclusive_lock(monkeypatch):
    """#628: a mutation op is @op lock="none" and self-manages locking -- the write
    gate serializes writers for the WHOLE op, while the exclusive target lock covers
    only the phases that mutate or snapshot BN state. The post-apply
    update_analysis_and_wait() runs under the gate ONLY, so concurrent reads stay
    live instead of starving for the whole reanalysis (parity with #99/#321/#365)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    lock = instance._target_lock
    states: dict = {}

    def apply(bv_, op, restores=None, **kwargs):
        states["apply_writer"] = lock._writer
        states["apply_gate"] = instance._write_gate.locked()
        return {"op": "rename_symbol", "requested": {}}

    _mutation_with_stubs(
        monkeypatch, bridge, instance, bv,
        apply=apply,
        verify=lambda bv_, result: {**result, "status": "verified"},
    )
    original = bv.update_analysis_and_wait

    def analyze():
        states["reanalysis_writer"] = lock._writer
        states["reanalysis_gate"] = instance._write_gate.locked()
        original()

    bv.update_analysis_and_wait = analyze

    response = instance.dispatch(
        {"op": "rename_symbol", "params": {"identifier": "f", "new_name": "g"}, "target": "active"}
    )

    assert response["ok"] is True
    assert states["apply_writer"] is True        # apply phase holds the exclusive lock
    assert states["apply_gate"] is True          # ...and is serialized as a writer
    assert states["reanalysis_writer"] is False  # reanalysis is NOT exclusive
    assert states["reanalysis_gate"] is True     # ...but the write gate is still held
    assert lock._writer is False                 # both released at the end
    assert instance._write_gate.locked() is False


def test_mutation_reanalysis_leaves_concurrent_reads_live(monkeypatch):
    """#628 (the issue's actual complaint): while a mutation's post-apply
    reanalysis is still running, a read op must be able to take the target read
    lock and FINISH. With the exclusive lock held through the reanalysis that read
    blocks until the mutation is completely done -- doctor / target info /
    function list starving on a large target."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    reanalyzing = threading.Event()
    release = threading.Event()
    read_finished = threading.Event()
    outcome: dict = {}

    _mutation_with_stubs(
        monkeypatch, bridge, instance, bv,
        apply=lambda bv_, op, restores=None, **kwargs: {"op": "rename_symbol", "requested": {}},
        verify=lambda bv_, result: {**result, "status": "verified"},
    )
    original = bv.update_analysis_and_wait

    def analyze():
        reanalyzing.set()
        assert release.wait(timeout=5.0), "test driver never released the reanalysis"
        original()

    bv.update_analysis_and_wait = analyze

    def run_mutation():
        outcome["response"] = instance.dispatch(
            {"op": "rename_symbol", "params": {"identifier": "f", "new_name": "g"}, "target": "active"}
        )

    writer = threading.Thread(target=run_mutation, daemon=True)
    writer.start()
    try:
        assert reanalyzing.wait(timeout=5.0)  # the mutation is parked in reanalysis

        def reader():
            with instance._target_lock.read():
                read_finished.set()

        reader_thread = threading.Thread(target=reader, daemon=True)
        reader_thread.start()

        # The read completes while the reanalysis is STILL running (only released
        # below); were the exclusive lock still held it would block instead.
        assert read_finished.wait(timeout=5.0) is True
        assert release.is_set() is False
        assert instance._write_gate.locked() is True  # writers still serialized
    finally:
        release.set()
        writer.join(timeout=5.0)

    assert outcome["response"]["ok"] is True
    assert instance._target_lock._writer is False
    assert instance._write_gate.locked() is False


def test_mutation_write_gate_serializes_a_second_writer_during_reanalysis(monkeypatch):
    """#628: relaxing the exclusive lock must NOT allow two writers on one view.
    The write gate is held for the whole op -- including the relaxed reanalysis --
    so a second mutation cannot reach its apply phase until the first finishes."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    reanalyzing = threading.Event()
    release = threading.Event()
    entered_second = threading.Event()
    calls = {"n": 0}

    def apply(bv_, op, restores=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            entered_second.set()
        return {"op": str(op.get("op") or "rename_symbol"), "requested": {}}

    _mutation_with_stubs(
        monkeypatch, bridge, instance, bv,
        apply=apply,
        verify=lambda bv_, result: {**result, "status": "verified"},
    )
    original = bv.update_analysis_and_wait
    waits = {"n": 0}

    def analyze():
        waits["n"] += 1
        if waits["n"] == 1:
            reanalyzing.set()
            assert release.wait(timeout=5.0), "test driver never released the reanalysis"
        original()

    bv.update_analysis_and_wait = analyze

    def run(op, params):
        return instance.dispatch({"op": op, "params": params, "target": "active"})

    first = threading.Thread(
        target=run, args=("rename_symbol", {"identifier": "f", "new_name": "g"}), daemon=True
    )
    second = threading.Thread(
        target=run, args=("set_comment", {"comment": "x", "address": "0x1000"}), daemon=True
    )
    first.start()
    assert reanalyzing.wait(timeout=5.0)
    try:
        second.start()
        assert entered_second.wait(timeout=0.3) is False  # no second writer enters
        assert calls["n"] == 1
        assert instance._write_gate.locked() is True
    finally:
        release.set()
        first.join(timeout=5.0)

    second.join(timeout=5.0)
    assert entered_second.is_set() is True  # it runs as soon as the gate is released
    assert calls["n"] == 2


def test_mutation_rollback_settle_still_runs_under_exclusive_lock(monkeypatch):
    """#628: the revert/settle paths are deliberately CARVED OUT of the relaxation --
    a reader must never observe a half-reverted view. On a preview/rollback the
    post-apply reanalysis is relaxed, but the drift-restore settle that follows is
    still exclusive."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    lock = instance._target_lock
    seen: list = []

    _mutation_with_stubs(
        monkeypatch, bridge, instance, bv,
        apply=lambda bv_, op, restores=None, **kwargs: {"op": "local_rename", "requested": {}},
        verify=lambda bv_, result: {**result, "status": "verified"},
    )
    # A non-empty var snapshot makes the pre-drift settle reanalyze on the
    # preview/rollback path.
    monkeypatch.setattr(
        bridge.mutation_engine, "_capture_local_var_snapshots",
        lambda ctx, bv_, fns: {0x1000: {}},
    )
    original = bv.update_analysis_and_wait

    def analyze():
        seen.append(lock._writer)
        original()

    bv.update_analysis_and_wait = analyze

    result = instance._mutation("active", True, [{"op": "local_rename"}])

    assert result["preview"] is True
    assert len(seen) == 2
    assert seen[0] is False  # post-apply reanalysis: relaxed (gate only)
    assert seen[1] is True   # drift-restore settle: exclusive, carved out


def test_target_info_reads_one_target_snapshot_775(monkeypatch):
    """#775: `target info` resolved the view (which refreshes) and then refreshed
    AGAIN, taking two samples of GUI state. That is not a redundant rebuild --
    a load or close landing between them lets the resolved view and the record
    describing it come from different samples, so the command can report a
    record for a target the listing it returns no longer contains. One call, one
    snapshot, both halves from the same sample."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    bv.file = types.SimpleNamespace(filename="/tmp/sample.bndb")
    calls: list[str] = []

    def _counting_refresh(*a, **k):
        calls.append("refresh")
        return [{"active": True, "target_id": "t1", "view_id": "v1", "selector": "sample"}]

    # Deliberately NOT stubbing resolve_with_snapshot: the point is to count how
    # many snapshots the real code path takes.
    monkeypatch.setattr(instance.targets, "refresh", _counting_refresh)
    monkeypatch.setattr(instance.targets, "_default_view", lambda targets: bv)

    instance._target_info("active")

    assert calls == ["refresh"], f"expected exactly one snapshot, got {len(calls)}"


def test_target_info_surfaces_analysis_progress(monkeypatch):
    """#321: target info exposes pollable analysis phase/counts so a large-target
    analysis can be watched instead of guessing whether the bridge is wedged."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    bv.analysis_progress = types.SimpleNamespace(
        state=types.SimpleNamespace(name="AnalyzeState"), count=1112, total=1939
    )
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: bv)
    # #775: `target_info` now takes ONE snapshot -- the view and the target
    # listing come from the same `refresh()` -- so stub that seam too.
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot",
                        lambda selector: (bv, []))
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])

    info = instance._target_info("active")

    assert info["analysis_progress"] == {"state": "AnalyzeState", "count": 1112, "total": 1939}


def test_target_info_reports_the_same_unsaved_state_as_close(monkeypatch, tmp_path):
    """#733 F1 criterion 1: the read path agrees with what `close` reports.

    An agent deciding whether to stop a bridge must be able to ask without
    running the destructive op, and the two answers must be the same answer --
    which is why both surfaces read one ledger through one accessor.
    """
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv = _ClosableBV("/proj/netsvcd.bndb", session_id="11")
    _register_views(bridge, bv)
    instance.targets.refresh()          # mint the stable view_id mark_dirty keys on

    assert instance._target_info(None)["unsaved"] is False
    assert instance._target_info(None)["engine_modified"] is False

    instance.targets.mark_dirty(bv)
    info = instance._target_info(None)
    assert info["unsaved"] is True

    closed = _close_on_watchdog(instance, target="netsvcd.bndb")["closed"]
    assert closed[0]["unsaved"] == info["unsaved"]
    bridge._headless_views.clear()


def test_target_info_reconciles_import_symbol_and_function_counts(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    imported_function = fake_bn.Symbol(
        fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "receive_record"
    )
    imported_data = fake_bn.Symbol(
        fake_bn.SymbolType.ImportedDataSymbol, 0x2000, "global_state"
    )
    bv = _FakeBV(symbols=[imported_function, imported_data])
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: bv)
    # #775: `target_info` now takes ONE snapshot -- the view and the target
    # listing come from the same `refresh()` -- so stub that seam too.
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot",
                        lambda selector: (bv, []))
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])

    info = instance._target_info("active")

    assert info["import_symbol_count"] == 2
    assert info["imported_function_count"] == 0
    assert info["import_count_definition"] == {
        "import_symbol_count": "rows returned by imports",
        "imported_function_count": "callable imported function targets",
    }


def test_target_info_annotation_counts_degrade_but_stay_present_793(monkeypatch):
    """The other half of #793's contract: the key is never silently ABSENT. A view
    whose annotation counts cannot be read publishes the `unavailable` marker (the
    shape `bn_kernel.assert_unannotated` refuses), so an unreadable summary can
    never pass as a pristine target."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    bv.file = types.SimpleNamespace(filename="/proj/shared.bndb")
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: bv)
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot",
                        lambda selector: (bv, []))
    monkeypatch.setattr(bridge.read_listing, "_annotation_summary",
                        lambda ctx, view: (_ for _ in ()).throw(RuntimeError("view is dead")))

    annotations = instance._target_info("active")["existing_annotations"]

    assert "view is dead" in annotations["unavailable"]
    assert annotations["opened_from_database"] is True


@pytest.mark.parametrize("base,expected", [(None, "0x400000"), (0, "0x0"), (0x300000, "0x300000")])
def test_target_info_surfaces_image_base(monkeypatch, base, expected):
    """The preferred base and the first mapped address can differ."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    bv.file = types.SimpleNamespace(filename="/tmp/sample.bndb")
    bv.start = 0x400000
    if base is not None:
        bv.image_base = base
    bv.entry_point = 0x40B180
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: bv)
    # #775: `target_info` now takes ONE snapshot -- the view and the target
    # listing come from the same `refresh()` -- so stub that seam too.
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot",
                        lambda selector: (bv, []))
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])

    info = instance._target_info("active")

    assert info["image_base"] == expected
    assert info["entry_point"] == "0x40b180"
    assert info["path"] == str(bv.file.filename)


def test_target_info_surfaces_dynamic_link_info_969(monkeypatch):
    """#969: DT_NEEDED / DT_SONAME / DT_RPATH / DT_RUNPATH on `target info`,
    the command an agent asks "which libraries does this need?" first."""
    from test_elf_dynamic import _build_elf

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    image = _build_elf(needed=("libz.so.1", "libc.so.6"), soname="libwidget.so.2",
                       runpath="$ORIGIN/../lib", symbols=(("printf", "libc.so.6"),))
    bv = _FakeBV()
    bv.file = types.SimpleNamespace(filename="/tmp/libwidget.so.2")
    bv.libraries = ["libz.so.1", "libc.so.6"]
    bv.parent_view = types.SimpleNamespace(start=0, length=len(image),
                                           read=lambda off, size: image[off:off + size])
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot", lambda selector: (bv, []))
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])

    info = instance._target_info("active")

    assert info["needed_libraries"] == ["libc.so.6", "libz.so.1"]
    assert info["soname"] == "libwidget.so.2"
    assert info["rpath"] is None
    assert info["runpath"] == "$ORIGIN/../lib"
    assert info["dynamic_section_notes"] == []

    # A view with no raw ELF parent still states every key.
    bare = _FakeBV()
    bare.file = types.SimpleNamespace(filename="/tmp/firmware.bin")
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot", lambda selector: (bare, []))
    info = instance._target_info("active")
    assert (info["needed_libraries"], info["soname"], info["rpath"], info["runpath"],
            info["dynamic_section_notes"]) == ([], None, None, None, [])


def test_target_info_survives_a_hostile_dt_syment_987(monkeypatch):
    """#987 review blocker: a DT_SYMENT of 1 << 56 (the loader ignores it, so
    the file still runs) became a read size, and BN's `read()` segfaulted the
    bridge. The fake raw view REFUSES any out-of-file window the way the test
    must: by failing, not by returning short."""
    from test_elf_dynamic import _build_elf, _set_dynamic_tag

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    image = _set_dynamic_tag(
        _build_elf(needed=("libc.so.6",), symbols=(("printf", "libc.so.6"),)), 11, 1 << 56)

    def read(offset, size):
        assert offset + size <= len(image), f"read of {size} bytes at {offset}"
        return image[offset:offset + size]

    bv = _FakeBV()
    bv.file = types.SimpleNamespace(filename="/tmp/widgetd")
    bv.libraries = ["libc.so.6"]
    bv.parent_view = types.SimpleNamespace(start=0, length=len(image), read=read)
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot", lambda selector: (bv, []))
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])

    info = instance._target_info("active")

    assert info["needed_libraries"] == ["libc.so.6"]
    assert any("DT_SYMENT" in note for note in info["dynamic_section_notes"]), info


def test_target_info_surfaces_a_parser_failure_instead_of_hiding_it_987(monkeypatch):
    """#987 review nit: a parser bug must not read as "no dynamic section"."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    read_misc = sys.modules[bridge.read_misc.__name__]

    def broken(read, size):
        raise IndexError("synthetic parser bug")

    monkeypatch.setattr(read_misc, "parse_elf_dynamic", broken)
    bv = _FakeBV()
    bv.file = types.SimpleNamespace(filename="/tmp/widgetd")
    bv.parent_view = types.SimpleNamespace(start=0, length=64, read=lambda off, size: b"")
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot", lambda selector: (bv, []))
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])

    notes = instance._target_info("active")["dynamic_section_notes"]

    assert notes == ["the ELF dynamic section could not be parsed: "
                     "IndexError: synthetic parser bug"]


class _Endianness(enum.IntEnum):
    """BN's ``Endianness`` verbatim: an ``IntEnum`` with these two members.

    The shape matters. Under Python 3.11+ ``str()`` on an IntEnum member is
    ``int.__str__`` -- ``str(_Endianness.BigEndian) == "1"``, NOT
    ``"Endianness.BigEndian"`` -- so classifying byte order by substring-matching
    the stringified value reports *little* for every big-endian view. A stub whose
    ``__str__`` spells the member name out hides exactly that bug.
    """

    LittleEndian = 0
    BigEndian = 1


def test_byteorder_classifies_bns_intenum_not_its_str(monkeypatch):
    """A big-endian view must read as big-endian through BN's real enum type."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx

    assert str(_Endianness.BigEndian) == "1"  # the trap this test exists for

    be = _FakeBV()
    be.endianness = _Endianness.BigEndian
    assert ctx._byteorder(be) == "big"

    le = _FakeBV()
    le.endianness = _Endianness.LittleEndian
    assert ctx._byteorder(le) == "little"

    # The view's own value wins over the arch's, and a plain-string caller still
    # classifies; a view reporting nothing falls back to little.
    mixed = _FakeBV(arch=_FakeArch(name="ppc64", address_size=8))
    mixed.arch.endianness = _Endianness.LittleEndian
    mixed.endianness = _Endianness.BigEndian
    assert ctx._byteorder(mixed) == "big"
    assert ctx._byteorder(_FakeBV()) == "little"

    text = _FakeBV()
    text.endianness = "big"
    assert ctx._byteorder(text) == "big"


def test_target_info_surfaces_the_pointer_format(monkeypatch):
    """target info exposes address_size + endianness, the two facts needed to
    decode a raw word out of the view. `arch` is a label: a consumer that maps the
    name to a width/byte order is guessing for every architecture it hasn't
    enumerated, and a word decoded at the wrong width can collide with a real
    address and print a confident wrong name."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()  # default fake arch: 4-byte, no endianness attribute
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: bv)
    # #775: `target_info` now takes ONE snapshot -- the view and the target
    # listing come from the same `refresh()` -- so stub that seam too.
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot",
                        lambda selector: (bv, []))
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])

    info = instance._target_info("active")

    # Taken from the seam (which prefers bv.address_size, then arch's), not
    # inferred from the arch name.
    assert info["address_size"] == 4
    assert info["endianness"] == "little"

    be = _FakeBV(arch=_FakeArch(name="ppc64", address_size=8))
    be.endianness = _Endianness.BigEndian
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: be)
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot",
                        lambda selector: (be, []))

    info = instance._target_info("active")

    assert info["address_size"] == 8
    assert info["endianness"] == "big"


def test_validate_count_enforces_minimum(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    # count flags require >= 1
    with pytest.raises(bridge.OperationFailure) as e:
        bridge._validate_count(0, label="limit", minimum=1)
    assert e.value.status == "invalid_request"
    with pytest.raises(bridge.OperationFailure):
        bridge._validate_count(-3, label="limit", minimum=1)
    # index flags allow 0 but reject negatives
    assert bridge._validate_count(0, label="offset", minimum=0) == 0
    with pytest.raises(bridge.OperationFailure):
        bridge._validate_count(-1, label="offset", minimum=0)
    # None handling and non-integer coercion
    assert bridge._validate_count(None, label="limit", minimum=1, allow_none=True) is None
    with pytest.raises(bridge.OperationFailure):
        bridge._validate_count(None, label="limit", minimum=1)  # allow_none=False
    with pytest.raises(bridge.OperationFailure):
        bridge._validate_count("abc", label="limit", minimum=1)


def test_bridge_handler_swallows_broken_pipe(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    warnings = []

    class _BrokenWriter:
        def write(self, data):
            raise BrokenPipeError(32, "Broken pipe")

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.wfile = _BrokenWriter()
    monkeypatch.setattr(bridge.bn, "log_warn", lambda message: warnings.append(message))

    handler._write_response(b"{}", op="xrefs", request_id="req-123")

    assert warnings == [
        "BN Agent Bridge client disconnected before response could be delivered (op=xrefs, id=req-123)"
    ]


def test_bridge_handler_reraises_unrelated_write_errors(monkeypatch):
    bridge = _load_bridge(monkeypatch)

    class _FailingWriter:
        def write(self, data):
            raise OSError(5, "Input/output error")

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.wfile = _FailingWriter()

    with pytest.raises(OSError, match="Input/output error"):
        handler._write_response(b"{}", op="xrefs")


def test_cancel_request_marks_only_active_requests(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    inactive = instance._cancel_request("missing")
    assert inactive == {"kind": "cancel_request", "request_id": "missing", "cancelled": False}
    assert instance._is_request_cancelled("missing") is False

    instance._begin_request("req-1")
    active = instance._cancel_request("req-1")
    assert active == {"kind": "cancel_request", "request_id": "req-1", "cancelled": True}
    assert instance._is_request_cancelled("req-1") is True

    instance._end_request("req-1")
    assert instance._is_request_cancelled("req-1") is False


def _cancel_through_handler(bridge, inst, request_id, identity, op="cancel_request"):
    line = json.dumps({
        "id": "cancel-1", "op": op, "params": {"request_id": request_id},
        "_bridge_identity": identity,
    }).encode() + b"\n"
    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.connection = _same_uid_conn()
    handler.rfile = io.BytesIO(line)
    handler.server = types.SimpleNamespace(bridge=inst)
    inst._server = handler.server
    handler.wfile = _RecordingWriter()
    handler.handle()
    return json.loads(handler.wfile.data.decode("utf-8"))


def test_cancel_reaches_a_request_the_retired_gui_bridge_admitted(monkeypatch):
    """#992 review: after Restart Bridge a request the old bridge admitted keeps
    running -- holding the write locks the successor now shares -- but a timed-
    out client's cancel lands on the successor, stamped with the OLD identity,
    and was refused, so a cancellable op (go rename) could not be stopped. The
    successor must accept that cancel and mark the request on the bridge whose
    handler polls for it; any other op under the old identity stays refused."""
    import gc
    import weakref

    bridge = _load_bridge(monkeypatch)
    old = bridge.BinaryNinjaBridge()
    new = bridge.BinaryNinjaBridge()
    new.succeed(old)
    old._begin_request("req-old")

    response = _cancel_through_handler(bridge, new, "req-old", old.bridge_identity)
    assert response["ok"] is True, response
    assert response["result"]["cancelled"] is True
    assert old._is_request_cancelled("req-old") is True
    assert _cancel_through_handler(
        bridge, new, "req-unknown", old.bridge_identity)["result"]["cancelled"] is False

    foreign = _cancel_through_handler(
        bridge, new, "req-old", old.bridge_identity, op="write_gate_status")
    assert foreign["ok"] is False
    assert "bridge identity mismatch" in foreign["error"]

    # Routed by the identity it arrived with (round 2): a request id active on
    # BOTH bridges is marked only on the one that identity names, and the
    # successor's own identity no longer reaches a predecessor's request.
    old._begin_request("req-shared")
    new._begin_request("req-shared")
    assert _cancel_through_handler(
        bridge, new, "req-shared", old.bridge_identity)["result"]["cancelled"] is True
    assert old._is_request_cancelled("req-shared") is True
    assert new._is_request_cancelled("req-shared") is False
    old._begin_request("req-old-2")
    assert _cancel_through_handler(
        bridge, new, "req-old-2", new.bridge_identity)["result"]["cancelled"] is False
    assert old._is_request_cancelled("req-old-2") is False
    for request_id in ("req-shared", "req-old-2"):
        old._end_request(request_id)
    new._end_request("req-shared")

    # The successor does not keep its predecessor alive once nothing it
    # admitted is running: a retired manager pins its views (#586).
    old._end_request("req-old")
    old_identity = old.bridge_identity
    retired = weakref.ref(old)
    del old
    gc.collect()
    assert retired() is None
    stale = _cancel_through_handler(bridge, new, "req-old", old_identity)
    assert "bridge identity mismatch" in stale["error"]


def test_py_exec_non_serializable_result_falls_back_to_repr(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._py_exec("active", "result = object()")

    assert isinstance(result["result"], str)
    assert result["warnings"]


def test_py_exec_marks_view_dirty_when_script_changes_modified_bit(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = types.SimpleNamespace(file=types.SimpleNamespace(modified=False))
    marked = []
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance.ctx.targets, "mark_dirty", lambda view: marked.append(view))

    result = instance._py_exec("active", "bv.file.modified = True; result = 1")

    assert marked == [bv]
    assert result["dirty"] is True


def test_py_exec_read_only_script_stays_clean(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = types.SimpleNamespace(file=types.SimpleNamespace(modified=False))
    marked = []
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance.ctx.targets, "mark_dirty", lambda view: marked.append(view))

    result = instance._py_exec("active", "result = 1 + 1")

    assert marked == []
    assert result["dirty"] is False


def test_py_exec_explicit_mark_dirty_handles_preexisting_modified_bit(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = types.SimpleNamespace(file=types.SimpleNamespace(modified=True))
    marked = []
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance.ctx.targets, "mark_dirty", lambda view: marked.append(view))

    result = instance._py_exec("active", "mark_dirty(); result = 3")

    assert marked == [bv]
    assert result["dirty"] is True


def test_py_exec_untargeted_runs_with_no_target_open_1035(monkeypatch):
    """#1035 item 2: the documented snippet that closes a GUI first-run modal
    was refused with `No BinaryView targets are open` -- the only state that
    modal appears in. `py_exec_untargeted` resolves nothing, runs with
    bv=None, is outside the destructive gate (no target to count), refuses a
    selector rather than ignore one, and refuses `mark_dirty()`."""
    bridge = _load_bridge(monkeypatch)
    bridge._headless_views.clear()
    instance = bridge.BinaryNinjaBridge()

    targeted = instance.dispatch({"op": "py_exec", "params": {"script": "result = 1"}})
    assert targeted["ok"] is False

    ok = instance.dispatch({"op": "py_exec_untargeted",
                            "params": {"script": "print('closing'); result = bv is None"}})
    assert ok["ok"] is True, ok
    assert ok["result"]["result"] is True and ok["result"]["stdout"] == "closing\n"
    assert ok["result"]["dirty"] is False

    refused = instance.dispatch({"op": "py_exec_untargeted", "target": "demod",
                                 "params": {"script": "result = 1"}})
    assert refused["ok"] is False and "takes no target" in refused["error"]

    dirty = instance.dispatch({"op": "py_exec_untargeted", "params": {"script": "mark_dirty()"}})
    assert dirty["ok"] is False and "mark_dirty() needs a target" in dirty["error"]


def test_read_write_lock_blocks_reader_until_writer_releases(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    lock = bridge._ReadWriteLock()
    writer_ready = threading.Event()
    writer_release = threading.Event()
    reader_entered = threading.Event()

    def writer():
        with lock.write():
            writer_ready.set()
            writer_release.wait(1)

    def reader():
        writer_ready.wait(1)
        with lock.read():
            reader_entered.set()

    writer_thread = threading.Thread(target=writer)
    reader_thread = threading.Thread(target=reader)
    writer_thread.start()
    reader_thread.start()

    assert writer_ready.wait(1)
    time.sleep(0.05)
    assert not reader_entered.is_set()

    writer_release.set()
    reader_thread.join(1)
    writer_thread.join(1)

    assert reader_entered.is_set()


def test_read_write_lock_allows_parallel_readers(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    lock = bridge._ReadWriteLock()
    entered: list[str] = []
    both_entered = threading.Event()
    release = threading.Event()

    def reader(name: str):
        with lock.read():
            entered.append(name)
            if len(entered) == 2:
                both_entered.set()
            release.wait(1)

    first = threading.Thread(target=reader, args=("first",))
    second = threading.Thread(target=reader, args=("second",))
    first.start()
    second.start()

    assert both_entered.wait(1)

    release.set()
    first.join(1)
    second.join(1)

    assert sorted(entered) == ["first", "second"]


def test_read_write_lock_waiting_writer_blocks_new_readers(monkeypatch):
    """A reader arriving while a writer is queued must not jump the queue,
    otherwise a steady reader stream starves the writer forever."""
    bridge = _load_bridge(monkeypatch)
    lock = bridge._ReadWriteLock()
    order: list[str] = []
    first_reader_in = threading.Event()
    first_reader_release = threading.Event()
    writer_done = threading.Event()
    second_reader_done = threading.Event()

    def first_reader():
        with lock.read():
            first_reader_in.set()
            first_reader_release.wait(2)

    def writer():
        with lock.write():
            order.append("writer")
        writer_done.set()

    def second_reader():
        with lock.read():
            order.append("reader")
        second_reader_done.set()

    t_first = threading.Thread(target=first_reader)
    t_first.start()
    assert first_reader_in.wait(1)

    t_writer = threading.Thread(target=writer)
    t_writer.start()
    # Wait until the writer is actually queued behind the active reader.
    deadline = time.monotonic() + 2
    while not lock._queued_writers and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(lock._queued_writers) == 1

    t_second = threading.Thread(target=second_reader)
    t_second.start()
    # The second reader must not enter while the writer is waiting.
    time.sleep(0.05)
    assert order == []

    first_reader_release.set()
    assert writer_done.wait(2)
    assert second_reader_done.wait(2)
    t_first.join(1)
    t_writer.join(1)
    t_second.join(1)

    assert order == ["writer", "reader"]


def test_collect_open_views_uses_tabs_api(monkeypatch):
    bridge = _load_bridge(monkeypatch)

    class _View:
        def __init__(self, data):
            self._data = data

        def getData(self):
            return self._data

    class _Frame:
        def __init__(self, data):
            self._data = data

        def getCurrentBinaryView(self):
            return self._data

        def getCurrentView(self):
            return _View(self._data)

    view_a = object()
    view_b = object()
    view_c = object()

    class _Context:
        def getCurrentViewFrame(self):
            return _Frame(view_c)

        def getTabs(self):
            return ["tab-a", "tab-b", "tab-c"]

        def getViewFrameForTab(self, tab):
            mapping = {
                "tab-a": _Frame(view_a),
                "tab-b": _Frame(view_b),
                "tab-c": _Frame(view_c),
            }
            return mapping[tab]

        def getViewForTab(self, tab):
            mapping = {
                "tab-a": _View(view_a),
                "tab-b": _View(view_b),
                "tab-c": _View(view_c),
            }
            return mapping[tab]

    fake_ui = types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=lambda: [_Context()],
            activeContext=lambda: None,
        )
    )
    monkeypatch.setattr(bridge, "ui", fake_ui)

    views = bridge._collect_open_views()

    assert len(views) == 3
    assert set(id(view) for view in views) == {id(view_a), id(view_b), id(view_c)}


def test_load_binary_prefers_sibling_bndb(monkeypatch, tmp_path):
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    bndb = tmp_path / "foo.so.bndb"
    bndb.write_bytes(b"")

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(bndb)]
    assert result["path"] == str(bndb)
    assert result["requested_path"] == str(raw)
    assert result["notes"]
    assert "foo.so.bndb" in result["notes"][0]
    assert "--no-bndb" in result["notes"][0]
    bridge._headless_views.clear()


def test_load_binary_no_bndb_opt_out(monkeypatch, tmp_path):
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    bndb = tmp_path / "foo.so.bndb"
    bndb.write_bytes(b"")

    result = instance._load_binary(str(raw), prefer_bndb=False)

    assert loaded_paths == [str(raw)]
    assert result["path"] == str(raw)
    assert result["notes"] == []
    bridge._headless_views.clear()


def test_load_no_bndb_explains_target_id_selector(monkeypatch, tmp_path):
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    monkeypatch.setattr(
        instance.targets, "refresh",
        types.MethodType(bridge.TargetManager.refresh, instance.targets),
    )
    raw = tmp_path / "hello"
    raw.write_bytes(b"raw")
    db = _FakeFileBV(str(raw) + ".bndb", session_id="database")
    _register_views(bridge, db)
    try:
        result = instance._load_binary(str(raw), prefer_bndb=False)
        target = result["target"]
        assert loaded_paths == [str(raw)]
        assert target["selector"] == target["target_id"]
        assert "No filename or path suffix uniquely selects" in target["selector_reason"]
        assert any(target["target_id"] in note and "full target_id" in note
                   for note in result["notes"])
    finally:
        bridge._headless_views.clear()


@pytest.mark.parametrize("target", ["active", " active ", "", None])
def test_pinned_close_refuses_non_identity_without_closing(monkeypatch, target):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    sole = _FakeFileBV("/samples/hello", session_id="1")
    _register_views(bridge, sole)
    calls = []
    monkeypatch.setattr(instance, "_close_binary", lambda *args: calls.append(args))
    try:
        result = instance.dispatch({
            "op": "close_binary", "params": {"pinned_target": True},
            "target": target,
        })
        assert result["ok"] is False
        assert "pinned_target needs a target_id selector" in result["error"]
        assert calls == []
        assert bridge._headless_views == [sole]
    finally:
        bridge._headless_views.clear()


def test_load_binary_no_sibling(monkeypatch, tmp_path):
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(raw)]
    assert result["path"] == str(raw)
    assert result["notes"] == []
    bridge._headless_views.clear()


def test_detached_load_job_exposes_pollable_progress(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge(instance_id="worker")
    binary = tmp_path / "sample.bndb"
    binary.write_bytes(b"")
    started = threading.Event()
    release = threading.Event()

    def slow_load(path, **kwargs):
        started.set()
        assert release.wait(2)
        return {
            "loaded": True,
            "path": path,
            "targets": [{"selector": "sample.bndb"}],
        }

    monkeypatch.setattr(instance, "_load_binary", slow_load)

    queued = instance._load_binary_async(str(binary))
    assert started.wait(1)
    running = instance._load_status(queued["job_id"])["items"][0]
    assert running["state"] == "running"
    assert running["result"] is None

    listing = instance.dispatch({"op": "list_targets"})
    assert listing["result"] == []
    assert listing["pending_loads"] == [{**queued, "state": "running"}]
    for request in (
        {"op": "target_info", "target": "sample.bndb"},
        {"op": "save_database"},
        {"op": "close_binary", "params": {"all": True}},
    ):
        refusal = instance.dispatch(request)
        assert not refusal["ok"]
        assert f"{queued['status_command']} --wait" in refusal["error"]

    release.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        completed = instance._load_status(queued["job_id"])["items"][0]
        if completed["state"] == "complete":
            break
        time.sleep(0.01)

    assert completed["state"] == "complete"
    assert completed["result"]["targets"] == [{"selector": "sample.bndb"}]
    assert "session status" in queued["status_command"]
    assert "pending_loads" not in instance.dispatch({"op": "list_targets"})
    assert listing["pending_loads"][0]["state"] == "running"


def test_target_listing_keeps_open_views_separate_from_pending_jobs(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge(instance_id="-worker")
    rows = [{"selector": "ready", "target_id": "9:1:2"}]
    monkeypatch.setattr(instance.targets, "refresh", lambda **kwargs: rows)
    instance._load_jobs.update({
        "next": {"state": "queued", "path": "/sample/pending"},
        "old": {"state": "failed", "error": "failed"},
    })
    listing = instance.dispatch({"op": "list_targets", "params": {"strict": True}})
    assert listing["result"] == rows
    assert listing["pending_loads"] == [{
        "state": "queued", "job_id": "next", "path": "/sample/pending",
        "status_command": "bn --instance=-worker session status next",
    }]


def test_job_specific_load_status_exposes_top_level_machine_fields(monkeypatch, tmp_path):
    # A single-job poll is the hot loop of every detached load: the agent asks
    # "is it done, and did it work?". Before this contract it had to index
    # items[0] and re-derive terminality from the state string by hand, which is
    # exactly the inference that produced wasted poll loops in the VIBE24 run.
    # The job-specific query must answer both questions at the TOP level.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge(instance_id="worker")
    binary = tmp_path / "sample.bndb"
    binary.write_bytes(b"")
    release = threading.Event()
    started = threading.Event()

    def slow_load(path, **kwargs):
        started.set()
        assert release.wait(2)
        return {"loaded": True, "path": path, "targets": [{"selector": "sample.bndb"}]}

    monkeypatch.setattr(instance, "_load_binary", slow_load)
    queued = instance._load_binary_async(str(binary))
    job_id = queued["job_id"]
    assert started.wait(1)

    running = instance._load_status(job_id)
    assert running["kind"] == "load_job"
    assert running["job_id"] == job_id
    assert running["state"] == "running"
    assert running["terminal"] is False
    # Non-terminal success is UNKNOWN, not False -- a False here would read as
    # "the load failed" and make a polling agent tear down a healthy bridge.
    assert running["succeeded"] is None
    # The canonical record stays addressable, and the collection container is
    # retained so the #275 `items` envelope doctrine still holds.
    assert running["job"]["state"] == "running"
    assert running["items"] == [running["job"]]
    assert running["count"] == 1
    # The text renderer needs the poll command from the payload, not guesswork.
    assert running["status_command"] == f"bn -i worker session status {job_id}"

    release.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        done = instance._load_status(job_id)
        if done["terminal"]:
            break
        time.sleep(0.01)

    assert done["state"] == "complete"
    assert done["terminal"] is True
    assert done["succeeded"] is True
    assert done["job"]["result"]["targets"] == [{"selector": "sample.bndb"}]


def test_gui_bridge_status_command_is_none_in_envelopes(monkeypatch, tmp_path):
    # A GUI-loaded bridge has no instance id, so there is no unambiguous
    # CLI-addressable selector for it -- a `bn session status <job>` command
    # would name a bridge that can't be reliably picked out again. Both the
    # helper and every envelope that embeds it must say so honestly with
    # `None`, not a command that cannot actually be run.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge(instance_id=None)
    assert instance._load_status_command("job123") is None

    binary = tmp_path / "sample.bndb"
    binary.write_bytes(b"")
    started = threading.Event()
    release = threading.Event()

    def slow_load(path, **kwargs):
        started.set()
        assert release.wait(2)
        return {"loaded": True, "path": path, "targets": [{"selector": "sample.bndb"}]}

    monkeypatch.setattr(instance, "_load_binary", slow_load)

    queued = instance._load_binary_async(str(binary))
    assert started.wait(1)
    assert queued["status_command"] is None

    job_id = queued["job_id"]
    running = instance._load_status(job_id)
    assert running["status_command"] is None

    release.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        done = instance._load_status(job_id)
        if done["terminal"]:
            break
        time.sleep(0.01)

    assert done["state"] == "complete"
    assert done["status_command"] is None


def test_job_specific_load_status_reports_failure_without_ambiguity(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge(instance_id="worker")
    binary = tmp_path / "sample.bndb"
    binary.write_bytes(b"")

    def failing_load(path, **kwargs):
        raise RuntimeError("analysis blew up")

    monkeypatch.setattr(instance, "_load_binary", failing_load)
    job_id = instance._load_binary_async(str(binary))["job_id"]

    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        failed = instance._load_status(job_id)
        if failed["terminal"]:
            break
        time.sleep(0.01)

    assert failed["state"] == "failed"
    assert failed["terminal"] is True
    assert failed["succeeded"] is False
    assert "analysis blew up" in failed["job"]["error"]


def test_load_status_collection_keeps_its_envelope_and_unknown_job_fails_loudly(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge(instance_id="worker")
    binary = tmp_path / "sample.bndb"
    binary.write_bytes(b"")
    monkeypatch.setattr(
        instance,
        "_load_binary",
        lambda path, **kwargs: {"loaded": True, "path": path, "targets": []},
    )
    instance._load_binary_async(str(binary))

    listing = instance._load_status()
    assert listing["kind"] == "load_jobs"
    assert listing["count"] == 1
    # Listing all jobs answers about a POPULATION: a single terminal/succeeded
    # verdict would be a lie, so those fields must stay off the collection.
    assert "terminal" not in listing and "succeeded" not in listing

    # A typo'd job id must not look like "no jobs yet" (which a poll loop would
    # retry forever).
    with pytest.raises(RuntimeError, match="Unknown load job: nope"):
        instance._load_status("nope")


def test_load_binary_idempotent_returns_existing_view(monkeypatch, tmp_path):
    """Re-loading an already-open path must return the existing target, not open a
    second BinaryView that makes the basename/filename selectors ambiguous (#355)."""
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "app.bin"
    raw.write_bytes(b"")
    project = tmp_path / "project"
    project.mkdir()

    instance._load_binary(str(raw), prefer_bndb=False)
    assert loaded_paths == [str(raw)]
    assert len(bridge._headless_views) == 1

    # second load of the SAME path: no duplicate view, no second binaryninja.load
    result = instance._load_binary(
        str(raw), prefer_bndb=False, workdir=str(project)
    )
    assert loaded_paths == [str(raw)]               # load NOT called again
    assert len(bridge._headless_views) == 1         # no duplicate view
    assert result.get("already_open") is True
    assert any("already open" in n.lower() for n in result["notes"])
    registry = json.loads(instance.registry_path.read_text(encoding="utf-8"))
    assert registry["project_roots"] == [str(project)]
    bridge._headless_views.clear()


def test_load_binary_idempotent_preserves_quick_analysis_state(monkeypatch, tmp_path):
    """Re-loading a quick-open target must not claim the existing view is fully
    analyzed just because the duplicate open was skipped (#405)."""
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "quick.bin"
    raw.write_bytes(b"")

    first = instance._load_binary(str(raw), prefer_bndb=False, quick=True)
    second = instance._load_binary(str(raw), prefer_bndb=False)

    assert loaded_paths == [str(raw)]
    assert first["analyzed"] is False
    assert second["already_open"] is True
    assert second["analyzed"] is False
    assert second["analysis_state"] == "quick"
    assert any("already open" in n.lower() for n in second["notes"])
    bridge._headless_views.clear()
    bridge._quick_loaded_views.clear()


def test_load_binary_closes_unpublished_view_when_analysis_fails(monkeypatch, tmp_path):
    """#609: if update_analysis_and_wait() raises after a successful load(), the
    opened BinaryView must be closed -- not left open, unpublished (absent from
    _headless_views), and uncloseable via `bn close`."""
    bridge, instance, _ = _setup_load_test(monkeypatch)
    raw = tmp_path / "app.bin"
    raw.write_bytes(b"")

    closed: list[bool] = []

    class _FailingBV:
        def __init__(self, path):
            self.functions = [object()]
            self.view_type = "ELF"
            self.file = types.SimpleNamespace(
                filename=path,
                close=lambda: closed.append(True),
            )

        def update_analysis_and_wait(self):
            raise RuntimeError("analysis OOM")

    binaryninja = sys.modules["binaryninja"]
    binaryninja.load = lambda path, update_analysis=True: _FailingBV(path)

    with pytest.raises(RuntimeError, match="analysis OOM"):
        instance._load_binary(str(raw), prefer_bndb=False)

    assert closed == [True], "unpublished view was not closed on analysis failure"
    assert bridge._headless_views == [], "a failed load must not publish the view"
    # The same-path in-flight waiter must still be cleared so a concurrent second
    # loader is not left waiting on a load that already failed.
    assert bridge._load_in_progress == {}


def test_load_binary_does_not_double_close_after_publish_failure(monkeypatch, tmp_path):
    """#637 review (codex F4): once a view is published, a later failure (e.g.
    _write_registry raising during the post-publish registry/marker writes) must
    NOT close it -- even if a concurrent `bn close` has already removed it from
    _headless_views. Inferring "was published" from *current* membership would
    double-close a view BN already freed."""
    bridge, instance, _ = _setup_load_test(monkeypatch)
    raw = tmp_path / "app.bin"
    raw.write_bytes(b"")

    closed: list[bool] = []

    class _BV:
        def __init__(self, path):
            self.functions = [object()]
            self.view_type = "ELF"
            self.analysis_updated = False
            self.file = types.SimpleNamespace(
                filename=path,
                close=lambda: closed.append(True),
            )

        def update_analysis_and_wait(self):
            self.analysis_updated = True

    binaryninja = sys.modules["binaryninja"]
    binaryninja.load = lambda path, update_analysis=True: _BV(path)

    # Post-publish failure racing a concurrent close: the registry write raises,
    # and by then a concurrent `bn close` has already removed+closed the view.
    def failing_write_registry():
        bridge._headless_views.clear()  # concurrent close removed it
        raise OSError("disk full")

    monkeypatch.setattr(instance, "_write_registry", failing_write_registry)

    with pytest.raises(OSError, match="disk full"):
        instance._load_binary(str(raw), prefer_bndb=False)

    assert closed == [], "a published view was double-closed after a post-publish failure"


def test_load_binary_does_not_close_published_view_on_success(monkeypatch, tmp_path):
    """The close-on-failure guard (#609) must never fire on the success path: a
    published view is owned by _headless_views and closed via `bn close`, so
    _load_binary must not close it."""
    bridge, instance, _ = _setup_load_test(monkeypatch)
    raw = tmp_path / "ok.bin"
    raw.write_bytes(b"")

    closed: list[bool] = []

    class _OkBV:
        def __init__(self, path):
            self.functions = [object()]
            self.view_type = "ELF"
            self.analysis_updated = False
            self.file = types.SimpleNamespace(
                filename=path,
                close=lambda: closed.append(True),
            )

        def update_analysis_and_wait(self):
            self.analysis_updated = True

    binaryninja = sys.modules["binaryninja"]
    binaryninja.load = lambda path, update_analysis=True: _OkBV(path)

    result = instance._load_binary(str(raw), prefer_bndb=False)

    assert result["loaded"] is True
    assert closed == [], "success path must not close the published view"
    assert len(bridge._headless_views) == 1
    bridge._headless_views.clear()


def test_load_bndb_recovers_analyzed_view_from_raw_default(monkeypatch, tmp_path):
    """#458: naming a .bndb whose load() defaults to the raw container view (0
    functions) must recover the analyzed view saved in the same database, not
    silently leave the agent on a no-symbol raw target."""
    bridge, instance, _ = _setup_load_test(monkeypatch)
    bndb = tmp_path / "router_image.bndb"
    bndb.write_bytes(b"")

    analyzed = _LoadBV(filename=str(bndb), view_type="ELF",
                       functions=[object(), object(), object()])
    raw = _LoadBV(filename=str(bndb), view_type="Raw", functions=[],
                  existing_views=["ELF", "Raw"], db_views={"ELF": analyzed})
    sys.modules["binaryninja"].load = lambda path, update_analysis=True: raw

    result = instance._load_binary(str(bndb))

    # The published/returned view is the analyzed one, not the raw container.
    assert bridge._headless_views == [analyzed]
    assert any("restored analyzed view 'ELF'" in n for n in result["notes"])
    assert any("3 functions" in n for n in result["notes"])
    bridge._headless_views.clear()


def test_load_bndb_recovery_keeps_the_shared_file_open_for_the_product_view(monkeypatch, tmp_path):
    """#776: recovering the product view from a raw-default .bndb publishes it
    WITHOUT closing the raw container. That is the ownership model, not a leak:
    both views hang off ONE FileMetadata, and `FileMetadata.close()` closes the
    file -- the product view included. Measured on BN 6.1 (three cycles): the
    replaced raw wrapper is released without a close, the product view stays
    readable, and the one close of the published target's file frees raw view,
    product view and file exactly once. The per-view fakes elsewhere give each
    view its own file, which is why a missing close looked like a leak there."""
    bridge, instance, _ = _setup_load_test(monkeypatch)
    bndb = tmp_path / "router_image.bndb"
    bndb.write_bytes(b"")
    analyzed = _LoadBV(filename=str(bndb), view_type="ELF", functions=[object(), object()])
    raw = _LoadBV(filename=str(bndb), view_type="Raw", functions=[],
                  existing_views=["ELF", "Raw"], db_views={"ELF": analyzed})
    closes: list[str] = []
    raw.file.close = lambda: closes.append(raw.file.filename)
    analyzed.file = raw.file                       # one FileMetadata, two views
    sys.modules["binaryninja"].load = lambda path, update_analysis=True: raw

    instance._load_binary(str(bndb))

    assert bridge._headless_views == [analyzed]
    assert closes == []                            # closing raw would close the target
    assert bridge._headless_views[0].file is raw.file
    bridge._headless_views.clear()


def test_load_bndb_raw_no_analysis_warns_hard(monkeypatch, tmp_path):
    """#458: a .bndb that restores a raw container with no saved product view must
    emit a hard restore-failure diagnostic (not the soft 'confirm this is the
    binary' note) AND report analysis_state=unanalyzed so JSON consumers aren't
    told a 0-function raw view is fully analyzed."""
    bridge, instance, _ = _setup_load_test(monkeypatch)
    bndb = tmp_path / "broken.bndb"
    bndb.write_bytes(b"")

    raw = _LoadBV(filename=str(bndb), view_type="Raw", functions=[],
                  existing_views=["Raw"], db_views={})
    sys.modules["binaryninja"].load = lambda path, update_analysis=True: raw

    result = instance._load_binary(str(bndb))

    assert bridge._headless_views == [raw]
    assert any(n.startswith("WARNING:") and "no saved analyzed view" in n
               for n in result["notes"])
    # Structured fields must match the WARNING, not claim full analysis (#458 P2).
    assert result["analyzed"] is False
    assert result["analysis_state"] == "unanalyzed"
    # Not the generic unrecognized-format note.
    assert not any("Confirm this is the binary you intended" in n for n in result["notes"])
    bridge._headless_views.clear()
    bridge._unanalyzed_views.clear()


def test_load_bndb_analyzed_view_no_spurious_warning(monkeypatch, tmp_path):
    """#458: the common case -- a .bndb whose load() already returns the analyzed
    view (functions present) -- must not emit any restore warning."""
    bridge, instance, _ = _setup_load_test(monkeypatch)
    bndb = tmp_path / "good.bndb"
    bndb.write_bytes(b"")

    analyzed = _LoadBV(filename=str(bndb), view_type="Mapped",
                       functions=[object(), object()])  # firmware Mapped-with-funcs is legit
    sys.modules["binaryninja"].load = lambda path, update_analysis=True: analyzed

    result = instance._load_binary(str(bndb))

    assert bridge._headless_views == [analyzed]
    assert result["analyzed"] is True and result["analysis_state"] == "full"
    assert not any("WARNING" in n or "restored analyzed view" in n for n in result["notes"])
    assert not any("was opened as a raw" in n for n in result["notes"])
    bridge._headless_views.clear()


def test_load_bndb_codeless_product_view_not_warned(monkeypatch, tmp_path):
    """#458 (Defect A): a legitimately-analyzed codeless/data database reloads as a
    product view (e.g. Mapped) with 0 functions. That is analyzed-but-code-free, not
    a restore failure -- it must NOT be warned about or reported unanalyzed. The
    discriminator is view type (raw container), not function count alone."""
    bridge, instance, _ = _setup_load_test(monkeypatch)
    bndb = tmp_path / "datablob.bndb"
    bndb.write_bytes(b"")

    # A saved Mapped product view with 0 functions (data-only region).
    codeless = _LoadBV(filename=str(bndb), view_type="Mapped", functions=[],
                       existing_views=["Mapped", "Raw"], db_views={})
    sys.modules["binaryninja"].load = lambda path, update_analysis=True: codeless

    result = instance._load_binary(str(bndb))

    assert bridge._headless_views == [codeless]      # accepted as-is, no swap
    assert result["analyzed"] is True                # analyzed, just code-free
    assert result["analysis_state"] == "full"
    assert not any("WARNING" in n or "restored analyzed view" in n for n in result["notes"])
    bridge._headless_views.clear()


def test_load_binary_concurrent_same_path_dedupes_inflight(monkeypatch, tmp_path):
    """Two concurrent loads for the same path should converge on one BinaryView
    even while the first full analysis has not published the view yet (#400)."""
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "race.bin"
    raw.write_bytes(b"")

    analysis_started = threading.Event()
    release_analysis = threading.Event()

    class BlockingBV(_LoadBV):
        def update_analysis_and_wait(self):
            analysis_started.set()
            assert release_analysis.wait(2)
            super().update_analysis_and_wait()

    binaryninja = sys.modules["binaryninja"]

    def fake_load(path, update_analysis=True):
        loaded_paths.append(path)
        return BlockingBV(filename=path)

    binaryninja.load = fake_load
    results: dict[str, dict] = {}
    errors: dict[str, BaseException] = {}

    def run(label: str):
        try:
            results[label] = instance._load_binary(str(raw), prefer_bndb=False)
        except BaseException as exc:  # noqa: BLE001 - expose thread failures
            errors[label] = exc

    leader = threading.Thread(target=run, args=("leader",))
    follower = threading.Thread(target=run, args=("follower",))
    leader.start()
    assert analysis_started.wait(2)
    follower.start()
    time.sleep(0.05)
    assert loaded_paths == [str(raw)]

    release_analysis.set()
    leader.join(2)
    follower.join(2)

    assert not leader.is_alive()
    assert not follower.is_alive()
    assert errors == {}
    assert loaded_paths == [str(raw)]
    assert len(bridge._headless_views) == 1
    assert results["leader"].get("already_open") is not True
    assert results["follower"].get("already_open") is True
    bridge._headless_views.clear()
    bridge._load_in_progress.clear()


def test_load_binary_dedupes_gui_open_view(monkeypatch, tmp_path):
    """A GUI-open view for the same path should be reused instead of adding a
    duplicate headless-loaded view (#400)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bridge._headless_views.clear()
    bridge._load_in_progress.clear()
    loaded_paths: list[str] = []
    raw = tmp_path / "gui.bin"
    raw.write_bytes(b"")
    gui_bv = _LoadBV(filename=str(raw))

    class FakeFrame:
        def getCurrentBinaryView(self):
            return gui_bv

    class FakeContext:
        def getCurrentViewFrame(self):
            return FakeFrame()

        def getTabs(self):
            return []

    fake_context = FakeContext()
    fake_ui = types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=lambda: [fake_context],
            activeContext=lambda: fake_context,
        )
    )
    monkeypatch.setattr(bridge, "ui", fake_ui)
    binaryninja = sys.modules["binaryninja"]
    binaryninja.load = lambda path, update_analysis=True: (
        loaded_paths.append(path) or _LoadBV(filename=path)
    )

    result = instance._load_binary(str(raw), prefer_bndb=False)

    assert loaded_paths == []
    assert result["already_open"] is True
    assert result["analyzed"] is True
    assert result["analysis_state"] == "full"
    assert bridge._headless_views == []
    monkeypatch.setattr(bridge, "ui", None)


@pytest.mark.parametrize("view_type", ["Mapped", "Raw"])
def test_load_binary_raw_mapped_view_warns(monkeypatch, tmp_path, view_type):
    """Warn about an unrecognized format without claiming an empty view."""
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch, view_type=view_type)
    raw = tmp_path / "sample.bin"
    raw.write_bytes(b"not a recognized binary")

    result = instance._load_binary(str(raw), prefer_bndb=False)

    assert any(
        "not recognized" in n.lower() and "raw" in n.lower()
        for n in result["notes"]
    ), result["notes"]
    assert bridge._headless_views[-1].functions
    assert not any("no functions" in n.lower() for n in result["notes"])
    bridge._headless_views.clear()


def test_load_binary_recognized_view_does_not_warn(monkeypatch, tmp_path):
    """A normally-recognized view (ELF/PE/Mach-O) must NOT get the raw-mapped
    warning -- only the unrecognized-format fallback does (#369 part 1)."""
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch, view_type="ELF")
    raw = tmp_path / "real.elf"
    raw.write_bytes(b"\x7fELF")

    result = instance._load_binary(str(raw), prefer_bndb=False)

    assert not any(
        "not recognized" in n.lower() and "raw" in n.lower()
        for n in result["notes"]
    ), result["notes"]
    bridge._headless_views.clear()


@pytest.mark.parametrize("machine,arch", [(164, "x86"), (164, "mips32"), (183, "aarch64")])
def test_elf_machine_disclosure_on_load_and_target_info(monkeypatch, tmp_path, machine, arch):
    import struct
    from test_elf_dynamic import _build_elf
    from bn.formatters import _render_target_info_text, _render_session_start_text

    bridge, instance, _ = _setup_load_test(monkeypatch)
    is64 = machine == 183
    image = bytearray(_build_elf(is64=is64, endian=">"))
    struct.pack_into(">H", image, 18, machine)
    struct.pack_into(">H", image, 56 if is64 else 44, 0)  # no program headers
    raw = tmp_path / "widget"
    raw.write_bytes(image)
    bv = _LoadBV(filename=str(raw), functions=[], raw_bytes=bytes(image))
    bv.arch = types.SimpleNamespace(name=arch)
    monkeypatch.setattr(bridge.bn, "load", lambda *a, **kw: bv)
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot", lambda selector: (bv, []))

    result = instance._load_binary(str(raw), prefer_bndb=False)
    info = instance._target_info("active")
    assert result["analysis_state"] == info["analysis_state"] == "full"
    if machine == 164:
        warning = f"arch mismatch: ELF machine {machine}, view arch {arch}"
        assert info["arch_mismatch"] == {"e_machine": machine, "elf_class": 32, "view_arch": arch}
        assert f"! {warning}" in _render_target_info_text(info)
        assert warning in _render_session_start_text({"loaded": [result]})
        again = instance._load_binary(str(raw), prefer_bndb=False)
        assert again["already_open"] and any(warning in n for n in again["notes"])
    else:
        assert "arch_mismatch" not in info and "elf_load_notes" not in info
        assert not result["notes"]
    bridge._headless_views.clear()


def test_quick_elf_relocation_notes_use_the_view_and_reach_preload(monkeypatch, tmp_path):
    from test_elf_dynamic import _rela_image
    from bn.formatters import _render_target_info_text, _render_session_status_text

    bridge, instance, _ = _setup_load_test(monkeypatch)
    raw = tmp_path / "widget"
    raw.write_bytes(b"not the bytes the view holds")
    image = _rela_image()
    bv = _LoadBV(filename=str(raw), functions=[])
    bv.arch = types.SimpleNamespace(name="aarch64")
    bv.parent_view = types.SimpleNamespace(
        start=256, length=len(image), read=lambda a, n: image[a - 256:a - 256 + n])
    monkeypatch.setattr(bridge.bn, "load", lambda *a, **kw: bv)
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot", lambda selector: (bv, []))
    result = instance._load_binary(str(raw), quick=True)
    info = instance._target_info("active")
    warning, = info["elf_load_notes"]
    assert "possible R_AARCH64_RELATIVE" in warning
    assert warning in _render_target_info_text(info)
    assert warning in _render_session_status_text({"items": [{"result": result}]})
    bridge._headless_views.clear()
    warnings = []
    monkeypatch.setattr(bridge.bn, "log_warn", warnings.append)
    bridge._preload_binary(str(raw), quick=True)
    assert any(warning in text for text in warnings)
    bridge._headless_views.clear()


def test_load_binary_quick_with_sibling_bndb_notes_quick_ignored(monkeypatch, tmp_path):
    # #316: `load <raw> --quick` when an adjacent .bndb is substituted opened the
    # already-analyzed database and silently dropped --quick. Say so explicitly.
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    bndb = tmp_path / "foo.so.bndb"
    bndb.write_bytes(b"")

    result = instance._load_binary(str(raw), quick=True)

    assert loaded_paths == [str(bndb)]              # opened the .bndb
    assert result["analyzed"] is True              # --quick did NOT apply
    notes = " ".join(result["notes"])
    assert "--quick ignored" in notes
    assert "--no-bndb" in notes                    # the actionable escape hatch
    assert "foo.so.bndb" in notes
    bridge._headless_views.clear()


def test_load_binary_quick_with_no_bndb_honors_quick(monkeypatch, tmp_path):
    # The contrast: --no-bndb loads the raw bytes, so --quick is honored and there
    # is no "--quick ignored" note.
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    bndb = tmp_path / "foo.so.bndb"
    bndb.write_bytes(b"")

    result = instance._load_binary(str(raw), prefer_bndb=False, quick=True)

    assert loaded_paths == [str(raw)]
    assert result["analyzed"] is False             # --quick honored
    notes = " ".join(result["notes"])
    assert "--quick ignored" not in notes
    bridge._headless_views.clear()


def test_load_binary_quick_on_named_bndb_notes_ignored(monkeypatch, tmp_path):
    # Directly naming a .bndb with --quick: distinct, clearer message (no sidecar
    # substitution happened).
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    bndb = tmp_path / "foo.bndb"
    bndb.write_bytes(b"")

    result = instance._load_binary(str(bndb), quick=True)

    assert loaded_paths == [str(bndb)]
    assert result["analyzed"] is True
    notes = " ".join(result["notes"])
    assert "--quick ignored" in notes
    assert "analyzed database" in notes
    bridge._headless_views.clear()


def test_load_binary_restores_cache_bndb_when_no_adjacent(monkeypatch, tmp_path):
    # #318: a binary on a read-only mount has no adjacent .bndb, but `save` wrote
    # the annotations to the writable cache. A later load must restore THAT,
    # instead of silently re-analyzing blank ("total annotation loss").
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(bridge, "cache_home", lambda: cache_root)
    raw = tmp_path / "ro" / "foo.so"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"")  # no adjacent foo.so.bndb
    cache_bndb = bridge._cache_bndb_path(str(raw.resolve()))
    cache_bndb.parent.mkdir(parents=True, exist_ok=True)
    cache_bndb.write_bytes(b"")
    _claim_cache_entry(bridge, instance, cache_bndb)

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(cache_bndb)]            # restored the cache copy
    notes = " ".join(result["notes"])
    assert "restored cached database" in notes
    assert "--no-bndb" in notes
    bridge._headless_views.clear()


def test_load_binary_no_bndb_skips_cache(monkeypatch, tmp_path):
    # --no-bndb must load the raw bytes even when a cache copy exists.
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(bridge, "cache_home", lambda: cache_root)
    raw = tmp_path / "ro" / "foo.so"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"")
    cache_bndb = bridge._cache_bndb_path(str(raw.resolve()))
    cache_bndb.parent.mkdir(parents=True, exist_ok=True)
    cache_bndb.write_bytes(b"")

    result = instance._load_binary(str(raw), prefer_bndb=False)

    assert loaded_paths == [str(raw)]
    assert result["notes"] == []
    bridge._headless_views.clear()


def test_load_binary_quick_never_restores_a_cached_database(monkeypatch, tmp_path):
    # #956: the cache is one directory for every bn instance sharing it, so
    # `--quick` restoring the entry another run saved turned a ~1s raw look into
    # a full database load carrying that run's renames. A quick load opens the
    # raw bytes and names the entry it left alone, with the command to use it.
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    raw = tmp_path / "ro" / "widgetd"
    raw.parent.mkdir()
    raw.write_bytes(data)
    cache_bndb = bridge._cache_bndb_path(str(raw.resolve()), bridge._hash_file(raw).sha256)
    cache_bndb.parent.mkdir(parents=True)
    cache_bndb.write_bytes(b"BNDB")

    result = instance._load_binary(str(raw), quick=True)

    assert loaded_paths == [str(raw)]
    assert result["analysis_state"] == "quick"
    skipped = [n for n in result["notes"]
               if n.startswith(f"--quick: did not restore the cached database {cache_bndb} ")]
    assert len(skipped) == 1, result["notes"]
    assert "matches the content hash of widgetd" in skipped[0]
    assert skipped[0].endswith(f"`bn load {cache_bndb}`")
    assert "no writer record" in skipped[0]
    assert "--quick ignored" not in " ".join(result["notes"])
    bridge._headless_views.clear()


def test_preload_binary_quick_never_restores_a_cached_database(monkeypatch, tmp_path):
    # #956 parity: `bn-agent --quick <raw>` takes the same rule as `bn load --quick`.
    bridge = _load_bridge(monkeypatch)
    bridge._headless_views.clear()
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    loaded_paths: list[str] = []
    sys.modules["binaryninja"].load = lambda path, update_analysis=True: (
        loaded_paths.append(path) or _LoadBV(filename=path)
    )
    raw = tmp_path / "ro" / "widgetd"
    raw.parent.mkdir()
    raw.write_bytes(b"\x7fELF v1")
    cache_bndb = bridge._cache_bndb_path(str(raw.resolve()), bridge._hash_file(raw).sha256)
    cache_bndb.parent.mkdir(parents=True)
    cache_bndb.write_bytes(b"BNDB")

    bv = bridge._preload_binary(str(raw), quick=True)

    assert loaded_paths == [str(raw)]
    assert bv in bridge._quick_loaded_views
    bridge._headless_views.clear()


def test_load_binary_adjacent_bndb_preferred_over_cache(monkeypatch, tmp_path):
    # When BOTH an adjacent .bndb and a cache copy exist, the adjacent one wins
    # (it's next to the binary, the canonical location).
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(bridge, "cache_home", lambda: cache_root)
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    adjacent = tmp_path / "foo.so.bndb"
    adjacent.write_bytes(b"")
    cache_bndb = bridge._cache_bndb_path(str(raw.resolve()))
    cache_bndb.parent.mkdir(parents=True, exist_ok=True)
    cache_bndb.write_bytes(b"")

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(adjacent)]
    assert "instead of" in " ".join(result["notes"])
    assert "restored cached" not in " ".join(result["notes"])
    bridge._headless_views.clear()


def _claim_cache_entry(bridge, instance, entry, *, instance_id="own-1", roots=()):
    """Write the #1036 writer record a save leaves beside a cache entry,
    naming *instance_id*, and make *instance* that instance."""
    instance.instance_id = instance_id
    assert bridge._record_cache_writer(Path(entry), instance_id, list(roots)) is None


def _cache_entry_for(bridge, monkeypatch, tmp_path, data=b"\x7fELF v1"):
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "cache"))
    raw = tmp_path / "ro" / "demod"
    raw.parent.mkdir()
    raw.write_bytes(data)
    entry = bridge._cache_bndb_path(str(raw.resolve()), bridge._hash_file(raw).sha256)
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"BNDB")
    return raw, entry


def _restore_argv(note: str) -> list[str]:
    """The command a skipped-entry note prints, split as a shell would."""
    return shlex.split(note.rsplit("`", 2)[1])


@pytest.mark.parametrize("writer", ["other-instance", "other-project", "none", "rewritten"])
def test_a_cache_entry_this_instance_or_project_did_not_write_is_not_restored_1036(
        monkeypatch, tmp_path, writer):
    """#1036 item 1 (decision D1): the cache is shared by every bn instance using
    one BN_CACHE_DIR, and restoring whatever entry matched the bytes put
    another agent's renames under four of seven fresh starts. An entry is
    restored by default only when its writer record still matches it and names
    this instance or the caller's project; otherwise the raw bytes load and the
    note prints the command that restores it -- which runs as printed."""
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, _views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    raw, entry = _cache_entry_for(bridge, monkeypatch, tmp_path, data)
    project = tmp_path / "proj-b"
    project.mkdir()
    instance.instance_id = "agent-b"
    if writer == "other-instance":
        bridge._record_cache_writer(entry, "agent-a", [])
        who = "written by instance agent-a with no project association"
    elif writer == "other-project":
        bridge._record_cache_writer(entry, None, [str(tmp_path / "proj-a")])
        who = f"written by a GUI bridge for project {tmp_path / 'proj-a'}"
    elif writer == "none":
        who = "no writer record"
    else:
        # The record names THIS instance, but the entry was rewritten after it
        # (an older bn, a copy by hand): the record no longer vouches for it.
        bridge._record_cache_writer(entry, "agent-b", [str(project)])
        entry.write_bytes(b"BNDB rewritten by someone else")
        who = "rewritten since its writer record was made"

    result = instance._load_binary(str(raw), workdir=str(project))

    assert loaded_paths == [str(raw)], loaded_paths
    [note] = [n for n in result["notes"] if n.startswith("did not restore the cached database")]
    assert who in note, note
    argv = _restore_argv(note)
    assert argv == ["bn", "-i", "agent-b", "load", str(entry)], argv
    from bn import cli as bn_cli

    parsed = bn_cli.build_parser().parse_args(argv[1:])
    assert parsed.instance == "agent-b" and parsed.path == str(entry)
    bridge._headless_views.clear()


@pytest.mark.parametrize("owner", ["instance", "project"])
def test_a_cache_entry_this_instance_or_project_wrote_is_restored_with_its_counts_1036(
        monkeypatch, tmp_path, owner):
    """The other half of D1, and #1036 item 3: an own entry restores, the note
    says whose it is, and the counts it held print even when all are zero --
    "it held nothing" is the answer the agent would otherwise spend a
    `target info` on."""
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, _views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    raw, entry = _cache_entry_for(bridge, monkeypatch, tmp_path, data)
    project = tmp_path / "proj"
    project.mkdir()
    instance.instance_id = "agent-b"
    if owner == "instance":
        bridge._record_cache_writer(entry, "agent-b", [])
    else:
        bridge._record_cache_writer(entry, "agent-gone", [str(project)])
    monkeypatch.setattr(bridge.read_listing, "_annotation_summary", lambda ctx, bv, **kw: {
        "comments": 0, "function_comments": 0, "analyst_symbols": 0,
        "user_symbols": 0, "placeholder_symbols": 3})

    result = instance._load_binary(str(raw), workdir=str(project))

    assert loaded_paths == [str(entry)]
    notes = result["notes"]
    assert any(n.startswith(f"restored cached database {entry}") for n in notes), notes
    assert any("already held 0 comment(s), 0 function doc(s) and 0 analyst symbol(s)" in n
               for n in notes), notes
    bridge._headless_views.clear()


def test_a_cache_save_records_who_wrote_the_entry_1036(monkeypatch, tmp_path):
    """The record a restore is judged by is written by the save that wrote the
    entry, with the saver's instance and project roots and the entry's own file
    identity, and the save result says who it will restore for."""
    bridge = _load_bridge(monkeypatch)
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    instance = bridge.BinaryNinjaBridge(instance_id="agent-a")
    instance._project_roots.add(str(tmp_path / "proj-a"))
    entry = tmp_path / "cache" / "bndb" / "demod.0011223344556677.bndb"
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"BNDB")
    result: dict = {}

    instance._stamp_cache_writer(str(entry), result)

    assert result["cache_writer"] == {
        "instance_id": "agent-a", "pid": os.getpid(),
        "project_roots": [str(tmp_path / "proj-a")]}
    assert bridge._cache_writer_verdict(entry, "agent-a", None)[0] is True
    assert bridge._cache_writer_verdict(entry, "agent-b", str(tmp_path / "proj-a"))[0] is True
    assert bridge._cache_writer_verdict(entry, "agent-b", str(tmp_path / "proj-b"))[0] is False
    # A save anywhere else is not a cache entry and records nothing.
    elsewhere: dict = {}
    instance._stamp_cache_writer(str(tmp_path / "out.bndb"), elsewhere)
    assert elsewhere == {}


def test_a_reused_instance_name_does_not_claim_another_processs_entry_1036(
        monkeypatch, tmp_path):
    """Review round 1, finding 2: instance `review-writer` saved project A's
    entry and stopped; a new process given the same name in project B restored
    it. The record names the writing PROCESS (pid, boot id, start ticks); a
    name match alone is not ownership. The project-root claim is unchanged."""
    bridge = _load_bridge(monkeypatch)
    entry = tmp_path / "demod.0011223344556677.bndb"
    entry.write_bytes(b"BNDB")
    assert bridge._record_cache_writer(entry, "review-writer", ["/proj/a"]) is None
    assert bridge._cache_writer_verdict(entry, "review-writer", "/proj/b")[0] is True

    record_path = bridge._cache_writer_path(entry)
    record = json.loads(record_path.read_text())
    record["writer_process"] = {**record["writer_process"], "pid": os.getpid() + 1,
                                "pid_start_ticks": 1}
    record_path.write_text(json.dumps(record))
    own, who = bridge._cache_writer_verdict(entry, "review-writer", "/proj/b")
    assert own is False and "written by instance review-writer for project /proj/a" in who
    assert bridge._cache_writer_verdict(entry, "review-writer", "/proj/a")[0] is True


@pytest.mark.parametrize("field,value", [
    ("project_roots", 3), ("project_roots", [1]), ("instance_id", ["x"]),
    ("entry_identity", "abc"), ("entry_identity", [1, 2]), ("writer_process", "me"),
    # Review round 2, finding 2: malformed INSIDE the process identity, with a
    # matching project root that used to restore the entry anyway.
    ("writer_process", {"pid": "not-a-pid", "boot_id": [], "pid_start_ticks": {}}),
    ("writer_process", {"pid": 1, "boot_id": "b"}),
    ("writer_process", {"pid": True, "boot_id": "b", "pid_start_ticks": 1}),
    ("writer_process", {"pid": 1, "boot_id": " ", "pid_start_ticks": -1}),
])
def test_a_malformed_writer_record_loads_the_raw_bytes_and_says_why_1036(
        monkeypatch, tmp_path, field, value):
    """Review round 1, finding 5: `project_roots: 3` made a plain load fail
    with `TypeError: 'int' object is not iterable`. A malformed record is
    unknown ownership: the raw bytes load and the note says why."""
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, _views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    raw, entry = _cache_entry_for(bridge, monkeypatch, tmp_path, data)
    instance.instance_id = "agent-b"
    bridge._record_cache_writer(entry, "agent-b", [str(tmp_path)])
    record_path = bridge._cache_writer_path(entry)
    record = json.loads(record_path.read_text())
    record[field] = value
    record_path.write_text(json.dumps(record))

    result = instance._load_binary(str(raw), workdir=str(tmp_path))

    assert loaded_paths == [str(raw)]
    [note] = [n for n in result["notes"] if n.startswith("did not restore")]
    assert f"malformed ({field})" in note, note
    bridge._headless_views.clear()


def test_the_export_note_says_a_plain_save_would_be_refused_1036(monkeypatch, tmp_path):
    """Review round 1, finding 6: after an export the note promised a plain
    save "still writes <sibling> (or the cache)", and that save was refused at
    once because the cache entry held another writer's database. The result
    now reports the fallback and whether the save's own refusal rule applies
    today, and the text says so."""
    from bn.formatters import _render_save_text

    bridge = _load_bridge(monkeypatch)
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    raw = tmp_path / "ro" / "demod"
    raw.parent.mkdir()
    raw.write_bytes(b"\x7fELF")
    instance = bridge.BinaryNinjaBridge()
    bv = _RehomingSaveBV(str(raw))
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)
    export = tmp_path / "out" / "demod.bndb"
    export.parent.mkdir()

    free = instance._save_database(None, str(export))
    assert free["default_cache_fallback_refused"] is False
    assert "then the cache" in _render_save_text(free)

    entry = Path(free["default_cache_fallback"])
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_bytes(b"another writer's database")
    taken = instance._save_database(None, str(export))
    assert taken["default_cache_fallback_refused"] is True
    text = _render_save_text(taken)
    assert "if that is not writable it is refused" in text, text
    assert "still writes" not in text


def test_cache_bndb_path_is_deterministic_and_content_keyed(monkeypatch, tmp_path):
    # The save and load sides must agree on the cache location for the same
    # bytes; two binaries with the same basename but different content must
    # not collide; and the same bytes at two paths share one database.
    bridge = _load_bridge(monkeypatch)
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path)
    a1 = bridge._cache_bndb_path("/ro/dirA/foo", "a" * 64)
    a2 = bridge._cache_bndb_path("/ro/dirA/foo", "a" * 64)
    b = bridge._cache_bndb_path("/ro/dirA/foo", "b" * 64)
    moved = bridge._cache_bndb_path("/ro/dirB/foo", "a" * 64)
    assert a1 == a2                       # deterministic (save==load)
    assert a1 != b                        # same path, different bytes -> distinct
    assert moved == a1                    # same bytes, different path -> shared
    assert a1.name.startswith("foo.") and a1.suffix == ".bndb"
    # The digest IS the content sha256's first 16 hex (review P3): what
    # `sha256sum <file> | cut -c1-16` prints finds the entry.
    assert a1.name == "foo." + "a" * 16 + ".bndb"
    # Without a content hash (legacy caches, a view with no record) the name
    # keys on the path, which is what pre-validation saves wrote.
    assert bridge._cache_bndb_path("/ro/dirA/foo") != bridge._cache_bndb_path("/ro/dirB/foo")


def _provenance(data: bytes) -> dict:
    """The metadata record the bridge stamps on a view opened from a raw file
    holding *data* (and that `create_database` then carries into the .bndb)."""
    import hashlib
    return {"bn_agent_bridge": {"source_sha256": hashlib.sha256(data).hexdigest(),
                                "source_size": len(data)}}


def _setup_provenance_load_test(monkeypatch, *, db_metadata: dict | None,
                                db_raw_bytes: bytes | None = None):
    """`_setup_load_test`, but a `.bndb` open carries *db_metadata* (None = a
    database saved before content validation) and, when given, stores
    *db_raw_bytes* as its original bytes (`bv.file.raw`); every opened view is
    kept so a test can see which one was closed."""
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    views: list[_LoadBV] = []

    def fake_load(path, update_analysis=True):
        loaded_paths.append(path)
        is_db = path.endswith(".bndb")
        view = _LoadBV(filename=path,
                       metadata=db_metadata if is_db else None,
                       raw_bytes=db_raw_bytes if is_db else None)
        views.append(view)
        return view

    sys.modules["binaryninja"].load = fake_load
    return bridge, instance, loaded_paths, views


def test_load_binary_refuses_sidecar_saved_for_different_bytes(monkeypatch, tmp_path):
    """A sidecar used to be preferred by PATH alone: re-extract the firmware (or
    copy another binary over the same name) and the OLD database loaded, with
    every read describing bytes no longer on disk and no staleness hint. The
    database records its source's sha256 at save; a mismatch must load the raw
    bytes instead and say so."""
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(b"\x7fELF v1"))
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF v2 -- different bytes, same path")
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(bndb), str(raw)]      # database opened, then refused
    assert result["path"] == str(raw)
    assert views[0].closed is True                      # the stale database view is not leaked
    assert bridge._headless_views == [views[1]]         # ...and only the raw view was published
    assert result["analyzed"] is True and views[1].analysis_updated
    assert len(result["notes"]) == 1, result["notes"]   # the substitution note is gone too
    note = result["notes"][0]
    assert note.startswith("NOT restoring ")
    assert str(bndb) in note and str(raw) in note
    assert "Loaded the raw file instead" in note
    assert "--no-bndb" in note and f"bn load {bndb}" in note
    # The raw view the fallback opened is stamped with the bytes it LOADED, so
    # a save from it describes v2 -- and the stale v1 record went with the
    # closed view.
    assert views[1].metadata == _provenance(b"\x7fELF v2 -- different bytes, same path")
    assert bridge._load_in_progress == {}
    bridge._headless_views.clear()


def test_load_binary_prefers_sidecar_whose_recorded_bytes_match(monkeypatch, tmp_path):
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    raw = tmp_path / "parse_record"
    raw.write_bytes(data)
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(bndb)]
    assert result["path"] == str(bndb)
    assert views[0].closed is False
    notes = " ".join(result["notes"])
    assert "instead of" in notes
    assert "NOT restoring" not in notes and "unverified" not in notes
    bridge._headless_views.clear()


def test_load_binary_flags_sidecar_saved_before_content_validation(monkeypatch, tmp_path):
    # A database with no record cannot be checked: it loads as before, but the
    # agent is told its provenance is unverified rather than nothing at all.
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=None)
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF v1")
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(bndb)]
    assert result["path"] == str(bndb)
    assert any(
        n.startswith("database provenance unverified (saved before content validation)")
        and str(bndb) in n and "stored bytes could not be read" in n and "--no-bndb" in n
        for n in result["notes"]), result["notes"]
    assert bridge._source_verdict(views[0]) is False
    bridge._headless_views.clear()


def test_load_binary_verifies_a_legacy_database_from_the_bytes_it_stores(monkeypatch, tmp_path):
    """Review P2: a database saved before content validation has no record,
    but BN stores the ORIGINAL bytes in the .bndb (`bv.file.raw`). When those
    hash equal to the file on disk the database vouches for itself: verified,
    and the record is stamped in memory so the next save persists it --
    instead of `unverified` forever."""
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=None, db_raw_bytes=data)
    raw = tmp_path / "parse_record"
    raw.write_bytes(data)
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(bndb)] and result["path"] == str(bndb)
    notes = " ".join(result["notes"])
    assert "unverified" not in notes and "NOT restoring" not in notes
    assert any(
        n.startswith("database provenance verified from the bytes stored in")
        and "next save" in n for n in result["notes"]), result["notes"]
    assert views[0].metadata == _provenance(data)       # stamped; create_database will carry it
    assert bridge._source_verdict(views[0]) is True
    bridge._headless_views.clear()


def test_load_binary_keeps_a_legacy_database_unverified_when_its_stored_bytes_differ(
        monkeypatch, tmp_path):
    # No record, and the stored bytes are not the file's: a patched database
    # legitimately differs, so this stays a note -- but it says WHY, and it
    # does not stamp the current bytes onto a database they may not describe.
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=None, db_raw_bytes=b"\x7fELF firmware 1.0")
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF firmware 1.1")
    (tmp_path / "parse_record.bndb").write_bytes(b"BNDB")

    result = instance._load_binary(str(raw))

    assert result["path"] == str(tmp_path / "parse_record.bndb")
    assert any(
        n.startswith("database provenance unverified (saved before content validation)")
        and "the bytes it stores differ from the file" in n
        for n in result["notes"]), result["notes"]
    assert views[0].metadata == {}
    assert bridge._source_verdict(views[0]) is False
    bridge._headless_views.clear()


def test_load_binary_restores_content_keyed_cache(monkeypatch, tmp_path):
    # The cache is keyed on the bytes: the entry a save wrote for these bytes
    # is found, and its record (which a content-keyed save always carries)
    # matches, so no provenance note.
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    raw = tmp_path / "ro" / "parse_record"
    raw.parent.mkdir()
    raw.write_bytes(data)
    cache_bndb = bridge._cache_bndb_path(str(raw.resolve()), bridge._hash_file(raw).sha256)
    cache_bndb.parent.mkdir(parents=True)
    cache_bndb.write_bytes(b"BNDB")
    _claim_cache_entry(bridge, instance, cache_bndb)

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(cache_bndb)]
    notes = " ".join(result["notes"])
    # The note names the entry, why it matched, and the cache dir it lives in.
    assert f"restored cached database {cache_bndb}" in notes
    assert "content hash of parse_record" in notes
    assert "written by instance own-1 with no project association" in notes
    assert "unverified" not in notes
    bridge._headless_views.clear()


def test_load_binary_still_finds_legacy_path_keyed_cache(monkeypatch, tmp_path):
    # Caches written before content keying are named by the PATH digest; they
    # must still restore (with the unverified note, since they carry no record).
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=None)
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    raw = tmp_path / "ro" / "parse_record"
    raw.parent.mkdir()
    raw.write_bytes(b"\x7fELF v1")
    legacy = bridge._cache_bndb_path(str(raw.resolve()))
    assert legacy != bridge._cache_bndb_path(str(raw.resolve()), bridge._hash_file(raw).sha256)
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"BNDB")
    _claim_cache_entry(bridge, instance, legacy)

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(legacy)]
    notes = " ".join(result["notes"])
    assert f"restored cached database {legacy}" in notes
    assert f"legacy entry named for the path {raw.resolve()}" in notes
    assert "database provenance unverified (saved before content validation)" in notes
    bridge._headless_views.clear()


def test_load_binary_refuses_legacy_cache_saved_for_different_bytes(monkeypatch, tmp_path):
    # M-31 shape: a shared host's cache entry for this PATH was saved from other
    # bytes (a different firmware version). Its record disagrees -> raw load.
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(b"\x7fELF firmware 1.0"))
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    raw = tmp_path / "ro" / "parse_record"
    raw.parent.mkdir()
    raw.write_bytes(b"\x7fELF firmware 1.1")
    legacy = bridge._cache_bndb_path(str(raw.resolve()))
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"BNDB")
    _claim_cache_entry(bridge, instance, legacy)

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(legacy), str(raw)]
    assert result["path"] == str(raw)
    assert views[0].closed is True
    assert result["notes"] == [n for n in result["notes"] if n.startswith("NOT restoring ")]
    assert "restored cached database" not in " ".join(result["notes"])
    bridge._headless_views.clear()


def test_load_binary_refused_sidecar_returns_an_already_open_raw_view(monkeypatch, tmp_path):
    # The raw path may already be open (an earlier --no-bndb load); the fallback
    # must dedupe against it like any other load (#355), not open a second view
    # -- and the note must say THAT, not "loaded the raw file instead" when
    # nothing was loaded (review P3).
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(b"\x7fELF v1"))
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF v2")
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")
    first = instance._load_binary(str(raw), prefer_bndb=False)
    assert first.get("already_open") is None
    assert views[0].metadata == _provenance(b"\x7fELF v2")   # --no-bndb loads are stamped too

    second = instance._load_binary(str(raw))

    assert second["already_open"] is True
    assert loaded_paths == [str(raw), str(bndb)]
    assert views[1].closed is True
    assert len(bridge._headless_views) == 1
    refusal = [n for n in second["notes"] if n.startswith("NOT restoring ")]
    assert len(refusal) == 1, second["notes"]
    assert "Loaded the raw file instead" not in refusal[0]
    assert f"{raw} is already open" in refusal[0] and "may itself predate" in refusal[0]
    assert f"bn load {bndb}" in refusal[0]
    bridge._headless_views.clear()


def test_load_binary_validates_an_already_open_database_before_returning_it(
        monkeypatch, tmp_path):
    """Review P1 (Astra): with the stale database ALREADY open -- an explicit
    `bn load <db>` -- a later load of the raw path found it by path and
    returned it as `already_open`, with only substitution/dedupe notes: the
    one door the fresh-open check did not cover. The open candidate is judged
    like any other; on mismatch the explicitly opened database stays open and
    the raw bytes are loaded (and deduped) instead."""
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(b"\x7fELF v1"))
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF v2")
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")
    explicit = instance._load_binary(str(bndb))
    assert explicit["path"] == str(bndb) and not any(
        "NOT restoring" in n for n in explicit["notes"])   # an explicit database is never refused

    result = instance._load_binary(str(raw))

    assert result.get("already_open") is None
    assert result["path"] == str(raw)
    assert loaded_paths == [str(bndb), str(raw)]
    assert views[0].closed is False                     # the explicit database stays open
    assert bridge._headless_views == [views[0], views[1]]
    assert [n for n in result["notes"] if n.startswith("NOT restoring ")], result["notes"]
    assert "Loaded the raw file instead" in result["notes"][0]

    again = instance._load_binary(str(raw))             # ...and dedupes against the raw view now
    assert again["already_open"] is True and again["path"] == str(raw)
    assert loaded_paths == [str(bndb), str(raw)]
    assert any(f"{raw} is already open" in n for n in again["notes"]), again["notes"]
    bridge._headless_views.clear()


def test_load_binary_returns_an_already_open_database_whose_record_matches(
        monkeypatch, tmp_path):
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    raw = tmp_path / "parse_record"
    raw.write_bytes(data)
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")
    instance._load_binary(str(bndb))

    result = instance._load_binary(str(raw))

    assert result["already_open"] is True and result["path"] == str(bndb)
    assert loaded_paths == [str(bndb)]
    notes = " ".join(result["notes"])
    assert "NOT restoring" not in notes and "unverified" not in notes
    assert bridge._source_verdict(views[0]) is True
    bridge._headless_views.clear()


def test_load_binary_repeated_loads_of_a_legacy_database_keep_the_unverified_note(
        monkeypatch, tmp_path):
    # A legacy database that cannot vouch for itself stays unverified on every
    # load that prefers it -- the already-open path included -- never silently.
    # Same length as the file: a different size is a refusal (another file),
    # not an unverified note.
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=None, db_raw_bytes=b"\x7fELF v1-patched")
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF v1-release")
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")
    instance._load_binary(str(bndb))

    for _ in range(2):
        result = instance._load_binary(str(raw))
        assert result["already_open"] is True and result["path"] == str(bndb)
        assert any(n.startswith("database provenance unverified") for n in result["notes"]), (
            result["notes"])
    assert loaded_paths == [str(bndb)]
    assert bridge._source_verdict(views[0]) is False
    bridge._headless_views.clear()


def test_load_binary_stamps_the_raw_view_and_survives_a_stamp_failure(monkeypatch, tmp_path):
    # The stamp lands at OPEN (review P1); a stamp that cannot be written never
    # costs the load -- the result says the saved database will carry no record.
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF v1")

    result = instance._load_binary(str(raw))

    view = bridge._headless_views[0]
    assert view.metadata == _provenance(b"\x7fELF v1")
    assert not any("could not record" in n for n in result["notes"])
    bridge._headless_views.clear()

    def _refuse(key, value, isAuto=False):
        raise RuntimeError("metadata store unavailable")

    def refusing_load(path, update_analysis=True):
        view = _LoadBV(filename=path)
        view.store_metadata = _refuse
        return view

    sys.modules["binaryninja"].load = refusing_load
    result = instance._load_binary(str(raw))

    assert result["loaded"] is True and len(bridge._headless_views) == 1
    assert any("could not record the source file's sha256" in n
               and "metadata store unavailable" in n for n in result["notes"]), result["notes"]
    bridge._headless_views.clear()


def test_load_binary_stamps_the_bytes_the_view_holds_not_the_disk_hash(monkeypatch, tmp_path):
    # Review round 3 P3: the file can be replaced between the pre-open hash and
    # BN's open (a ms window). The stamp is taken from the bytes the view
    # actually HOLDS (`bv.file.raw`); the pre-open hash is the fallback only
    # when the raw view cannot be read.
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF on disk at hash time")
    held = b"\x7fELF what BN opened"

    sys.modules["binaryninja"].load = lambda path, update_analysis=True: _LoadBV(
        filename=path, raw_bytes=held)
    instance._load_binary(str(raw))

    assert bridge._headless_views[0].metadata == _provenance(held)
    bridge._headless_views.clear()


def test_load_binary_refuses_a_legacy_database_whose_stored_bytes_differ_in_size(
        monkeypatch, tmp_path):
    # Review round 3 P3: a `bv.write` patch cannot change the length, so a
    # record-less database whose stored bytes are a different SIZE than the
    # file was saved for another file -- a mismatch, not "patched".
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=None, db_raw_bytes=b"\x7fELF firmware 1.0 (longer)")
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF firmware 1.1")
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")

    result = instance._load_binary(str(raw))

    assert loaded_paths == [str(bndb), str(raw)] and result["path"] == str(raw)
    assert views[0].closed is True and views[0].metadata == {}
    assert result["notes"][0].startswith("NOT restoring ") and "different size" in result["notes"][0], (
        result["notes"])
    assert "patched" not in " ".join(result["notes"])
    bridge._headless_views.clear()


def test_load_binary_reports_an_explicit_database_saved_for_other_bytes_but_keeps_it(
        monkeypatch, tmp_path):
    """Review round 3 P2: an explicitly named `.bndb` -- `bn load <db>`, or the
    path `session restart` reloads through a row's `database_path` -- was the
    one load that never judged its database: a stale one came back with
    `notes: []` and `source_verified: null`. It is still never refused (the
    caller asked for THIS database), but a record naming other bytes than the
    sibling raw file now holds is said, and the row carries the verdict."""
    stale = b"\x7fELF firmware 1.0"
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(stale))
    raw = tmp_path / "parse_record"
    raw.write_bytes(b"\x7fELF firmware 1.1")
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")

    result = instance._load_binary(str(bndb), prefer_bndb=False)

    assert loaded_paths == [str(bndb)] and result["path"] == str(bndb)
    assert views[0].closed is False and result.get("already_open") is None
    assert not any(n.startswith("NOT restoring") for n in result["notes"])
    note = next(n for n in result["notes"] if "requested explicitly" in n)
    assert note.startswith(f"{bndb} was saved for different bytes than {raw} now holds")
    assert f"`bn load {raw} --no-bndb`" in note
    assert bridge._source_verdict(views[0]) is False

    # The already-open door for an explicit database is judged the same way.
    again = instance._load_binary(str(bndb), prefer_bndb=False)
    assert again["already_open"] is True and loaded_paths == [str(bndb)]
    assert any("requested explicitly" in n for n in again["notes"]), again["notes"]
    assert bridge._source_verdict(views[0]) is False
    bridge._headless_views.clear()


def test_load_binary_verifies_an_explicit_database_against_its_sibling(monkeypatch, tmp_path):
    data = b"\x7fELF firmware 1.0"
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    raw = tmp_path / "parse_record"
    raw.write_bytes(data)
    bndb = tmp_path / "parse_record.bndb"
    bndb.write_bytes(b"BNDB")

    result = instance._load_binary(str(bndb), prefer_bndb=False)

    assert result["path"] == str(bndb) and result["notes"] == []
    assert bridge._source_verdict(views[0]) is True
    bridge._headless_views.clear()

    # Nothing to judge against -- no sibling, or no record -- stays null.
    raw.unlink()
    orphan = instance._load_binary(str(bndb), prefer_bndb=False)
    assert orphan["notes"] == [] and bridge._source_verdict(views[1]) is None
    bridge._headless_views.clear()


def test_source_verdict_is_keyed_on_the_file_session_not_the_wrapper(monkeypatch, tmp_path):
    """Review round 3 P3 (GUI): a tab reaches the already-open judge as a
    fresh, handle-equal wrapper that dies when `_load_binary` returns, so a
    verdict keyed on that wrapper was gone by the next `target list`. The
    verdict is keyed on `bv.file.session_id` -- any wrapper of the open file
    answers -- and `refresh()` prunes it once the file is closed."""
    data = b"\x7fELF v1"
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(data))
    monkeypatch.delattr(instance.targets, "refresh")          # the real row builder
    raw = tmp_path / "parse_record"
    raw.write_bytes(data)
    (tmp_path / "parse_record.bndb").write_bytes(b"BNDB")
    original_load = sys.modules["binaryninja"].load

    def load_with_session(path, update_analysis=True):
        view = original_load(path, update_analysis)
        view.file.session_id = 42
        return view

    sys.modules["binaryninja"].load = load_with_session
    instance._load_binary(str(raw))

    transient = types.SimpleNamespace(file=types.SimpleNamespace(session_id=42))
    assert bridge._source_verdict(transient) is True
    assert bridge._source_verdict(views[0]) is True
    assert bridge._headless_views == [views[0]]
    bridge._headless_views.clear()
    instance.targets.refresh()
    assert bridge._source_verdict(views[0]) is None
    assert bridge._source_verified == {}


def test_save_certifies_the_bytes_the_view_loaded_not_the_file_on_disk(monkeypatch, tmp_path):
    """Review P1 (both reviewers): `bn save` hashed the file ON DISK at save
    time. Load raw -> replace the file -> save, and the database describing
    the OLD bytes was stamped with the NEW bytes' hash, so the stale database
    matched forever with no note -- worse than before the check existed. The
    identity is taken when the raw view is OPENED and every save (a second one
    included) certifies THAT; a reload after the replacement then refuses."""
    import hashlib
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    databases: dict[str, dict] = {}   # what `create_database` wrote: path -> metadata

    class _SavingLoadBV(_LoadBV):
        def create_database(self, dest: str) -> bool:
            Path(dest).write_bytes(b"BNDB")
            databases[dest] = {k: dict(v) for k, v in self.metadata.items()}
            return True

    def fake_load(path, update_analysis=True):
        loaded_paths.append(path)
        return _SavingLoadBV(filename=path, metadata=databases.get(path))

    sys.modules["binaryninja"].load = fake_load
    raw = tmp_path / "parse_record"
    v1, v2 = b"\x7fELF v1", b"\x7fELF v2 -- re-extracted while the session was live"
    raw.write_bytes(v1)

    instance._load_binary(str(raw))
    view = bridge._headless_views[0]
    monkeypatch.setattr(instance.targets, "resolve", lambda target: view)
    first = instance._save_database(None)
    assert first["saved"] is True and "note" not in first
    raw.write_bytes(v2)                                   # the file changes under the open view

    def _no_disk_hash(path):
        raise AssertionError(f"save must not hash the disk: {path}")

    with monkeypatch.context() as m:
        m.setattr(bridge, "_hash_file", _no_disk_hash)
        second = instance._save_database(None)
    assert second["saved"] is True and "note" not in second

    sidecar = str(tmp_path / "parse_record.bndb")
    assert databases[sidecar]["bn_agent_bridge"] == {
        "source_sha256": hashlib.sha256(v1).hexdigest(), "source_size": len(v1)}
    bridge._headless_views.clear()
    loaded_paths.clear()

    reloaded = instance._load_binary(str(raw))

    assert loaded_paths == [sidecar, str(raw)] and reloaded["path"] == str(raw)
    assert reloaded["notes"][0].startswith("NOT restoring "), reloaded["notes"]
    bridge._headless_views.clear()


def test_target_rows_keep_the_load_time_provenance_verdict(monkeypatch, tmp_path):
    """Review P3: the verdict was a one-shot load note, so a later command (or
    a later agent on the same instance) could not ask whether the restored
    database was verified. The target row carries it as `source_verified`
    (true/false; null when no database was preferred), and the #793
    annotation block spells it out in its provenance hint."""
    bridge, instance, loaded_paths, views = _setup_provenance_load_test(
        monkeypatch, db_metadata=_provenance(b"\x7fELF v1"))
    monkeypatch.delattr(instance.targets, "refresh")          # the real row builder
    verified_raw = tmp_path / "parse_record"
    verified_raw.write_bytes(b"\x7fELF v1")
    (tmp_path / "parse_record.bndb").write_bytes(b"BNDB")
    plain_raw = tmp_path / "send_record"
    plain_raw.write_bytes(b"\x7fELF other")

    restored = instance._load_binary(str(verified_raw))
    plain = instance._load_binary(str(plain_raw))

    by_file = {row["filename"]: row for row in plain["targets"]}
    assert by_file[str(tmp_path / "parse_record.bndb")]["source_verified"] is True
    assert by_file[str(plain_raw)]["source_verified"] is None
    assert restored["targets"][0]["source_verified"] is True
    assert bridge._source_verdict(views[0]) is True and bridge._source_verdict(views[1]) is None

    # The annotation block the two provenance surfaces share (#793) carries the
    # verdict beside the database flags, and the hint says which it is.
    monkeypatch.setattr(bridge.read_listing, "_annotation_summary", lambda ctx, bv, **kw: {
        "comments": 1, "function_comments": 0, "analyst_symbols": 0,
        "user_symbols": 0, "placeholder_symbols": 0})
    for verdict, phrase in ((True, "verified against the raw file's content"),
                            (False, "provenance is UNVERIFIED"),
                            (None, "(database opened)")):
        block = bridge.read_listing._existing_annotations(
            instance.ctx, views[0], filename=str(tmp_path / "parse_record.bndb"),
            source_verified=verdict)
        assert block["source_verified"] is verdict
        assert block["opened_from_database"] is True
        assert block["restored_from_cache"] is False
        assert phrase in block["provenance_hint"], block["provenance_hint"]
    bridge._headless_views.clear()


class _SymbolLoadBV(_LoadBV):
    """A loaded view whose symbol table a test can grow after the load."""

    def __init__(self, *args, symbols=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.symbol_table = list(symbols)

    def get_symbols(self, start=None, length=None):
        if start is None:
            return list(self.symbol_table)
        return [s for s in self.symbol_table if start <= s.address < start + (length or 1)]


def test_provenance_hint_counts_only_what_the_view_held_at_open(monkeypatch, tmp_path):
    """#973: the hint fired for the session's OWN work -- after a rename on a
    raw load, and after `save` re-homed the view to a .bndb -- so agents learned
    to ignore it. A raw open inherits nothing; a database open is judged by
    what it held when opened. The counts stay current: the gate reads them."""
    from types import SimpleNamespace

    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    views: dict[str, _SymbolLoadBV] = {}

    def fake_load(path, update_analysis=True):
        loaded_paths.append(path)
        inherited = ([SimpleNamespace(auto=False, name="parse_header", address=0x401000)]
                     if path.endswith(".bndb") else [])
        views[path] = _SymbolLoadBV(filename=path, symbols=inherited)
        return views[path]

    sys.modules["binaryninja"].load = fake_load
    raw = tmp_path / "widgetd"
    raw.write_bytes(b"\x7fELF")
    database = tmp_path / "prior.bndb"
    database.write_bytes(b"BNDB")

    instance._load_binary(str(raw), prefer_bndb=False)
    instance._load_binary(str(database))
    # This session renames a function in each view; the raw one is then saved
    # and re-homed to its .bndb, the shape that flipped the database flag.
    for view in views.values():
        view.symbol_table.append(SimpleNamespace(auto=False, name="my_handler", address=0x402000))
    raw_view = views[str(raw)]
    raw_view.file.filename = str(raw) + ".bndb"

    raw_block = bridge.read_listing._existing_annotations(
        instance.ctx, raw_view, filename=raw_view.file.filename)
    db_block = bridge.read_listing._existing_annotations(
        instance.ctx, views[str(database)], filename=str(database))

    assert raw_block["analyst_symbols"] == 1
    assert raw_block["opened_from_database"] is False
    assert raw_block["provenance_hint"] is None
    assert "present_at_open" not in raw_block
    assert db_block["analyst_symbols"] == 2
    assert db_block["opened_from_database"] is True
    assert db_block["present_at_open"] == {
        "comments": 0, "function_comments": 0, "analyst_symbols": 1, "placeholder_symbols": 0}
    assert ("0 comment(s), 0 function doc(s), 1 analyst symbol(s) present when the "
            "database was opened") in db_block["provenance_hint"]
    bridge._headless_views.clear()


def test_load_binary_full_runs_analysis(monkeypatch, tmp_path):
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")

    result = instance._load_binary(str(raw))

    assert result["analyzed"] is True
    assert bridge._headless_views[-1].analysis_updated is True
    bridge._headless_views.clear()


def test_load_binary_runs_analysis_outside_write_lock(monkeypatch, tmp_path):
    # #99: load_binary must hold the exclusive lock around the BN open and the
    # publish, but NOT around the multi-minute update_analysis_and_wait -- else
    # doctor/target reads block for the whole load.
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    lock = instance._target_lock
    states: dict[str, bool] = {}
    binaryninja = sys.modules["binaryninja"]

    def fake_load(path, update_analysis=True):
        states["open_writer_held"] = lock._writer  # open is under the write lock
        bv = _LoadBV()
        original = bv.update_analysis_and_wait

        def analyze():
            states["analyze_writer_held"] = lock._writer  # analysis is unlocked
            original()

        bv.update_analysis_and_wait = analyze
        return bv

    binaryninja.load = fake_load
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")

    result = instance._load_binary(str(raw))

    assert states["open_writer_held"] is True       # BN open held the lock
    assert states["analyze_writer_held"] is False   # analysis ran unlocked
    assert result["analyzed"] is True
    assert lock._writer is False                     # lock released at the end
    bridge._headless_views.clear()


def test_load_binary_not_in_write_locked_ops(monkeypatch):
    # The dispatcher must NOT take the exclusive lock for the whole load (#99);
    # load_binary does its own fine-grained locking instead.
    bridge = _load_bridge(monkeypatch)
    assert "load_binary" not in bridge.WRITE_LOCKED_OPS
    assert "load_binary" not in bridge.READ_LOCKED_OPS


def test_committed_mutation_marks_view_dirty_until_saved(monkeypatch):
    """A committed (non-preview) mutation that actually changed state marks the
    view dirty so `close` can warn -- BN's bv.file.modified never flips True for
    our writes. A preview or a pure no-op must NOT dirty the view, and
    clear_dirty (called on save) resets it. (L15)"""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeFileBV("/proj/svc", session_id="1")
    bridge._headless_views.clear()
    bridge._headless_views.extend([bv])
    instance.targets.refresh()  # assign the stable view_id
    tm = instance.targets

    assert tm._stable_view_id(bv) is not None
    assert tm.is_dirty(bv) is False

    # low-level mark/clear round-trips
    tm.mark_dirty(bv)
    assert tm.is_dirty(bv) is True
    tm.clear_dirty(bv)            # this is what _save_database calls
    assert tm.is_dirty(bv) is False

    me = bridge.mutation_engine
    verified = {"committed": True, "preview": False, "results": [{"status": "verified"}]}
    noop = {"committed": True, "preview": False, "results": [{"status": "noop"}]}
    previewed = {"committed": False, "preview": True, "results": [{"status": "verified"}]}

    # the facade marks dirty only on a committed write that actually changed state
    def mutate(ctx, selector, *a, **k):
        ctx._resolve_view(selector)
        return outcome

    monkeypatch.setattr(me, "_mutation", mutate)
    outcome = verified
    instance._mutation("active", False, [{"op": "rename_symbol"}])
    assert tm.is_dirty(bv) is True

    tm.clear_dirty(bv)
    outcome = previewed
    instance._mutation("active", True, [{"op": "rename_symbol"}])
    assert tm.is_dirty(bv) is False  # preview never dirties

    outcome = noop
    instance._mutation("active", False, [{"op": "rename_symbol"}])
    assert tm.is_dirty(bv) is False  # a pure no-op changed nothing

    bridge._headless_views.clear()


def test_selector_uses_basename_when_unique(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    bv_a = _FakeFileBV("/proj/alpha.bndb", session_id="11")
    bv_b = _FakeFileBV("/proj/beta.bndb", session_id="22")
    _register_views(bridge, bv_a, bv_b)

    targets = bridge.TargetManager().refresh()
    selectors = {t["filename"]: t["selector"] for t in targets}

    assert selectors["/proj/alpha.bndb"] == "alpha.bndb"
    assert selectors["/proj/beta.bndb"] == "beta.bndb"
    bridge._headless_views.clear()


def test_selector_disambiguates_with_parent_dir(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/work/01_arithmetic_lock/target.bndb", session_id="1")
    bv2 = _FakeFileBV("/work/02_bytecode_vm/target.bndb", session_id="2")
    bv3 = _FakeFileBV("/work/03_layered_seal/target.bndb", session_id="3")
    _register_views(bridge, bv1, bv2, bv3)

    targets = bridge.TargetManager().refresh()
    selectors = {t["filename"]: t["selector"] for t in targets}

    assert selectors["/work/01_arithmetic_lock/target.bndb"] == "01_arithmetic_lock/target.bndb"
    assert selectors["/work/02_bytecode_vm/target.bndb"] == "02_bytecode_vm/target.bndb"
    assert selectors["/work/03_layered_seal/target.bndb"] == "03_layered_seal/target.bndb"
    bridge._headless_views.clear()


def test_selector_falls_back_to_target_id_for_identical_paths(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/work/dup/target.bndb", session_id="1")
    bv2 = _FakeFileBV("/work/dup/target.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)

    targets = bridge.TargetManager().refresh()

    assert targets[0]["selector"] == targets[0]["target_id"]
    assert targets[1]["selector"] == targets[1]["target_id"]
    assert targets[0]["selector"] != targets[1]["selector"]
    assert all("No filename or path suffix uniquely selects" in row["selector_reason"]
               for row in targets)
    bridge._headless_views.clear()


@pytest.mark.parametrize("paths", [
    ["/samples/runtime/demo", "/samples/runtime/demo.bndb", "/samples/copy/demo"],
    ["/samples/left/demo.bndb", "/samples/right/demo.bndb"],
    ["/samples/demo", "/cache/demo.0123456789abcdef.bndb"],
    ["/samples/demo.bndb", "/samples/demo.bndb"],
    ["/samples/active", "/samples/other"],
    ["active", "   ", ""],
    ["/samples/other", "/samples/1"],
    ["/samples/demo ", "/samples/demo"],
])
def test_listed_selectors_round_trip_through_resolution(monkeypatch, paths):
    """#919: every advertised selector must survive the resolver's aliases."""
    bridge = _load_bridge(monkeypatch)
    views = [_FakeFileBV(path, session_id=str(i)) for i, path in enumerate(paths)]
    _register_views(bridge, *views)
    manager = bridge.TargetManager()
    try:
        rows = manager.refresh()
        for row, view in zip(rows, views, strict=True):
            assert manager.resolve(row["selector"]) is view
            assert manager.resolve(row["target_id"]) is view
    finally:
        bridge._headless_views.clear()


@pytest.mark.parametrize("suffix", ["", ".bndb", ".0123456789abcdef.bndb"])
def test_target_id_fallback_outranks_id_like_filename_aliases(monkeypatch, suffix):
    bridge = _load_bridge(monkeypatch)
    alpha = _FakeFileBV("/samples/demo", session_id="1")
    database = _FakeFileBV("/samples/demo.bndb", session_id="2")
    _register_views(bridge, alpha, database)
    manager = bridge.TargetManager()
    alpha_id = manager.refresh()[0]["target_id"]
    named_like_id = _FakeFileBV(f"/samples/{alpha_id}{suffix}", session_id="3")
    _register_views(bridge, alpha, database, named_like_id)
    try:
        rows = manager.refresh()
        assert rows[0]["selector"] == alpha_id  # raw path collides at every depth
        for row, view in zip(rows, [alpha, database, named_like_id], strict=True):
            assert manager.resolve(row["selector"]) is view
            assert manager.resolve(row["target_id"]) is view
        assert manager.matches_target(alpha_id, alpha_id)
        assert not manager.matches_target(rows[2]["target_id"], alpha_id)
        assert manager.resolve(bridge.PinnedTarget(alpha_id)) is alpha

        # An internal pin must not acquire human alias semantics after close.
        _register_views(bridge, named_like_id)
        with pytest.raises(RuntimeError, match="Unknown target selector"):
            manager.resolve(bridge.PinnedTarget(alpha_id))
    finally:
        bridge._headless_views.clear()


def test_selector_index_splits_paths_linearly_and_matches_the_resolver(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    manager = bridge.TargetManager()
    records = {}
    for i in range(80):
        path = "/samples/" + "/".join(["shared"] * 12) + f"/copy-{i}/demo"
        for suffix in ("", ".bndb", ".0123456789abcdef.bndb"):
            vid = str(len(records) + 1)
            records[vid] = bridge.TargetRecord(
                vid, object(), vid, path + suffix, "demo" + suffix, "Raw"
            )
    original = bridge._path_components
    splits = []

    def count_splits(path):
        splits.append(path)
        return original(path)

    monkeypatch.setattr(bridge, "_path_components", count_splits)
    selectors = manager._compute_selectors(records)
    # One split per record plus at most one per candidate, not per other view.
    assert len(splits) <= sum(1 + len(original(r.filename)) for r in records.values())
    monkeypatch.setattr(bridge, "_path_components", original)
    for vid, selector in selectors.items():
        assert manager._matching_records(records, selector) == [records[vid]]


def test_refresh_rows_carry_analysis_state(monkeypatch):
    # target list rows must expose per-target analysis state so an agent can tell
    # a --quick view from a full one without a separate target info per target.
    bridge = _load_bridge(monkeypatch)
    bv_quick = _FakeFileBV("/proj/q.bndb", session_id="1")
    bv_full = _FakeFileBV("/proj/f.bndb", session_id="2")
    _register_views(bridge, bv_quick, bv_full)
    bridge._quick_loaded_views.add(bv_quick)

    rows = {t["filename"]: t for t in bridge.TargetManager().refresh()}
    assert rows["/proj/q.bndb"]["analysis_state"] == "quick"
    assert rows["/proj/q.bndb"]["analyzed"] is False
    assert rows["/proj/f.bndb"]["analysis_state"] == "full"
    assert rows["/proj/f.bndb"]["analyzed"] is True

    bridge._quick_loaded_views.discard(bv_quick)
    bridge._headless_views.clear()


def test_refresh_rows_carry_the_unsaved_ledger(monkeypatch):
    """#733 F1: `target list` rows publish the committed-but-unsaved ledger.

    It used to be reachable only through `close` (the destructive op) or
    `py exec`, so "will stopping this bridge discard work?" had no read-only
    answer. Both directions plus the unaskable view are pinned, because a row
    that always says `False` is the dangerous failure.
    """
    bridge = _load_bridge(monkeypatch)
    bv = _FakeFileBV("/proj/netsvcd.bndb", session_id="1")
    _register_views(bridge, bv)
    manager = bridge.TargetManager()

    rows = {t["filename"]: t for t in manager.refresh()}
    assert rows["/proj/netsvcd.bndb"]["unsaved"] is False
    assert rows["/proj/netsvcd.bndb"]["engine_modified"] is False

    manager.mark_dirty(bv)
    assert manager.refresh()[0]["unsaved"] is True

    manager.clear_dirty(bv)
    assert manager.refresh()[0]["unsaved"] is False

    # A view whose `.file` raises must report False, not blow up the listing.
    class _Exploding:
        @property
        def file(self):
            raise RuntimeError("stale handle")

    bv.file.modified = True
    assert manager.refresh()[0]["engine_modified"] is True
    assert bridge._view_engine_modified(_Exploding()) is False

    bridge._headless_views.clear()


def test_resolve_accepts_path_suffix_selector(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/work/01_arithmetic_lock/target.bndb", session_id="1")
    bv2 = _FakeFileBV("/work/02_bytecode_vm/target.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)

    manager = bridge.TargetManager()
    resolved = manager.resolve("02_bytecode_vm/target.bndb")

    assert resolved is bv2
    bridge._headless_views.clear()


def test_resolve_strips_bndb_extension_from_selector(monkeypatch):
    # #312: a .bndb corpus loads <binary>.bndb; the obvious selector is <binary>.
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/corpus/agrep.bndb", session_id="1")
    bv2 = _FakeFileBV("/corpus/cpio.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)
    manager = bridge.TargetManager()
    assert manager.resolve("agrep") is bv1        # strips .bndb, disambiguates
    assert manager.resolve("cpio.bndb") is bv2    # exact basename still works
    bridge._headless_views.clear()


def test_resolve_strips_bndb_in_path_suffix_selector(monkeypatch):
    # The same tolerance with a disambiguating parent-dir path suffix.
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/work/a/target.bndb", session_id="1")
    bv2 = _FakeFileBV("/work/b/target.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)
    manager = bridge.TargetManager()
    assert manager.resolve("b/target") is bv2     # .bndb stripped on the tail
    assert manager.resolve("b/target.bndb") is bv2
    bridge._headless_views.clear()


def test_resolve_bndb_strip_does_not_silently_pick_on_ambiguity(monkeypatch):
    # The high-risk case for the .bndb strip: a raw `foo` AND a `foo.bndb` both
    # open, with no save tying them -> `-t foo` matches both. resolve() must
    # raise ambiguous, never silently pick one -- in either open order, and for
    # an unrelated `/x/foo.bndb` + `/y/foo` alike (#996 review).
    bridge = _load_bridge(monkeypatch)
    for first, second in (("/x/foo", "/x/foo.bndb"), ("/x/foo.bndb", "/x/foo"),
                          ("/x/foo.bndb", "/y/foo")):
        _register_views(bridge, _FakeFileBV(first, session_id="1"))
        manager = bridge.TargetManager()
        manager.refresh()
        _register_views(bridge, _FakeFileBV(first, session_id="1"),
                        _FakeFileBV(second, session_id="2"))
        with pytest.raises(Exception) as exc:
            manager.resolve("foo")
        assert "mbiguous" in str(exc.value), (first, second)
    bridge._headless_views.clear()


def test_a_views_full_filename_outranks_only_a_stripped_alias_1077(monkeypatch):
    # #1077 review: a view's own full filename is exact, and exact outranks
    # exactly one thing -- another view's `.bndb`-stripped alias. `/x/foo` is
    # the raw file even with `/x/foo.bndb` open; every weaker spelling the two
    # share stays ambiguous, and so does a spelling two views match strongly.
    bridge = _load_bridge(monkeypatch)
    raw = _FakeFileBV("/x/foo", session_id="1")
    db = _FakeFileBV("/x/foo.bndb", session_id="2")
    other = _FakeFileBV("/y/x/foo", session_id="3")
    _register_views(bridge, raw, db)
    manager = bridge.TargetManager()
    manager.refresh()
    try:
        assert manager.resolve("/x/foo") is raw
        assert manager.resolve("/x/foo.bndb") is db
        for weak in ("foo", "x/foo"):
            with pytest.raises(Exception, match="mbiguous"):
                manager.resolve(weak)
        # A third view matching the same spelling by its path tail: strong
        # against exact is not ranked.
        _register_views(bridge, raw, db, other)
        manager.refresh()
        with pytest.raises(Exception, match="mbiguous"):
            manager.resolve("/x/foo")
    finally:
        bridge._headless_views.clear()


def test_restart_reusing_a_view_id_cannot_select_or_close_a_different_binary(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    first = _ClosableBV("/work/main", session_id="11")
    old = _ClosableBV("/work/worker", session_id="22")
    _register_views(bridge, first, old)
    stale = bridge.TargetManager().refresh()[1]["view_id"]

    # Fresh bridge, same counter, but a different set of open files.
    restarted = bridge.BinaryNinjaBridge()
    _hermetic_registry(restarted, tmp_path)
    replacement = _ClosableBV("/work/helper", session_id="33")
    _register_views(bridge, first, replacement)
    try:
        current = restarted.targets.refresh()[1]
        assert current["view_id"] == stale
        for op in ("target_info", "close_binary"):
            response = restarted.dispatch({"op": op, "params": {}, "target": stale})
            assert response["ok"] is False
            assert "Unknown target selector" in response["error"]
            assert "view_id is process-local" in response["error"]
            assert "-t helper" in response["error"]
        assert not replacement.closed
        assert restarted.targets.resolve(current["target_id"]) is replacement
    finally:
        bridge._headless_views.clear()


@pytest.mark.parametrize("suffix", ["", ".bndb", ".0123456789abcdef.bndb"])
def test_legacy_view_id_does_not_fall_through_to_a_filename(monkeypatch, suffix):
    bridge = _load_bridge(monkeypatch)
    named = _FakeFileBV(f"/samples/23{suffix}", session_id="11")
    padded = _FakeFileBV("/samples/023", session_id="22")
    _register_views(bridge, named, padded)
    manager = bridge.TargetManager()
    try:
        row = manager.refresh()[0]
        with pytest.raises(RuntimeError, match="Unknown target selector"):
            manager.resolve(" 23 ")
        assert manager.resolve(row["selector"]) is named
        assert manager.resolve("023") is padded
    finally:
        bridge._headless_views.clear()


def test_opening_a_view_never_moves_an_advertised_selector_onto_it_996(monkeypatch):
    # #996 review (blocker): `target list` advertised `2` for the file `/public/2`;
    # a second view then opened and got view id 2. The ranked resolver let the
    # view id outrank the basename, so `-t 2` -- and `bn close 2` -- silently
    # moved to the NEW view. It must stay the old view or be refused.
    bridge = _load_bridge(monkeypatch)
    named_two = _FakeFileBV("/public/2", session_id="1")
    _register_views(bridge, named_two)
    manager = bridge.TargetManager()
    [row] = manager.refresh()
    assert row["selector"] == "public/2"
    fetch = _FakeFileBV("/public/fetch", session_id="2")
    _register_views(bridge, named_two, fetch)
    rows = {r["filename"]: r for r in manager.refresh()}
    assert rows["/public/fetch"]["view_id"] == "2"
    assert manager.resolve(row["selector"]) is named_two
    with pytest.raises(RuntimeError, match="Unknown target selector"):
        manager.resolve("2")
    for r in rows.values():                 # every listed selector still resolves
        assert manager.resolve(r["selector"]) is (
            named_two if r["filename"] == "/public/2" else fetch)
    bridge._headless_views.clear()


def test_saved_database_keeps_the_raw_views_selector_996(monkeypatch, tmp_path):
    # #996: the one exception to "every alias counts equally". `bn save` of the
    # raw `foo` then `bn load foo.bndb`: the raw view's own name and path still
    # mean the raw view, the database answers to `foo.bndb`, and the listing
    # advertises exactly those -- only because THIS bridge recorded the save,
    # and only while the `.bndb` is still the file it wrote (#996 review N2).
    bridge = _load_bridge(monkeypatch)
    raw_path, db_path = tmp_path / "foo", tmp_path / "foo.bndb"
    raw_path.write_bytes(b"raw")
    raw = _FakeFileBV(str(raw_path), session_id="1")
    _register_views(bridge, raw)
    manager = bridge.TargetManager()
    manager.refresh()
    db_path.write_bytes(b"database written by this bridge")
    manager.note_database(raw, str(db_path))
    db = _FakeFileBV(str(db_path), session_id="2")
    _register_views(bridge, raw, db)
    try:
        selectors = {row["filename"]: row["selector"] for row in manager.refresh()}
        assert selectors == {str(raw_path): "foo", str(db_path): "foo.bndb"}
        assert manager.resolve("foo") is raw
        assert manager.resolve(str(raw_path)) is raw
        assert manager.resolve(f"{tmp_path.name}/foo") is raw
        assert manager.resolve("foo.bndb") is db
        assert manager.resolve(str(db_path)) is db

        # The database view loaded as UNVERIFIED against its raw bytes: no pair.
        bridge._source_verified["2"] = False
        with pytest.raises(RuntimeError, match="without verified raw-source content"):
            manager.resolve("foo")
        bridge._source_verified.pop("2")
        assert manager.resolve("foo") is raw

        # The file at that path was replaced since the save: no pair either.
        replacement = tmp_path / "other.bndb"
        replacement.write_bytes(b"another binary's database")
        os.replace(replacement, db_path)
        with pytest.raises(RuntimeError, match="identity recorded at save") as exc:
            manager.resolve("foo")
        assert "save pairing" in str(exc.value)
        assert manager.refresh()[0]["selector"] != "foo"

        # A later save through this bridge re-pairs with what it wrote.
        manager.note_database(raw, str(db_path))
        assert manager.resolve("foo") is raw

        # A third, unrelated `foo` is a real ambiguity again.
        _register_views(bridge, raw, db, _FakeFileBV("/y/foo", session_id="3"))
        with pytest.raises(Exception, match="mbiguous"):
            manager.resolve("foo")
    finally:
        bridge._headless_views.clear()


def test_an_exported_database_keeps_the_raw_views_selector_1036(monkeypatch, tmp_path):
    """#1036 item 4: the #996 round-trip exception held only for a DEFAULT save.
    On a read-only mount an explicit `bn save <path>` is the only private
    choice, and loading that copy back made `-t demod` ambiguous. The export is
    now recorded in its own ledger -- pairing exactly like a default save while
    the file is the one written -- and never becomes the restart identity."""
    bridge = _load_bridge(monkeypatch)
    raw_path = tmp_path / "ro" / "demod"
    raw_path.parent.mkdir()
    raw_path.write_bytes(b"raw")
    export = tmp_path / "out" / "demod.bndb"
    export.parent.mkdir()
    raw = _FakeFileBV(str(raw_path), session_id="1")
    _register_views(bridge, raw)
    manager = bridge.TargetManager()
    manager.refresh()
    export.write_bytes(b"database exported by this bridge")
    manager.note_export(raw, str(export))
    db = _FakeFileBV(str(export), session_id="2")
    _register_views(bridge, raw, db)
    try:
        rows = {row["filename"]: row for row in manager.refresh()}
        assert rows[str(raw_path)]["selector"] == "demod"
        assert rows[str(raw_path)]["database_path"] is None     # not the restart identity
        assert rows[str(raw_path)]["exports"] == [str(export)]
        assert manager.resolve("demod") is raw
        assert manager.resolve("demod.bndb") is db
        own = manager.written_by_this_bridge(export)
        assert own["kind"] == "export" and own["filename"] == str(raw_path)

        # The copy rewritten by anything else since: no pair, no ownership.
        replacement = tmp_path / "other.bndb"
        replacement.write_bytes(b"someone else's database, longer")
        os.replace(replacement, export)
        with pytest.raises(RuntimeError, match="identity recorded at save"):
            manager.resolve("demod")
        assert manager.written_by_this_bridge(export) is None

        # A save of the database view over its own file is its own write: the
        # pairing follows what was written.
        manager.note_database(db, str(export))
        assert manager.resolve("demod") is raw

        # A DIFFERENT open view saving over the file leaves the pair void.
        other = _FakeFileBV(str(tmp_path / "x" / "other"), session_id="3")
        _register_views(bridge, raw, db, other)
        manager.refresh()
        export.write_bytes(b"other's analysis now")
        manager.note_export(other, str(export))
        with pytest.raises(RuntimeError, match="rewritten by another target's save"):
            manager.resolve("demod")
    finally:
        bridge._headless_views.clear()


class _AnnotatedDatabaseView:
    """A view opened from a database, shaped for the real `_annotation_summary`:
    global comments, functions (doc + local comments) and user symbols."""

    def __init__(self, filename, *, comments=None, docs=None, symbols=None,
                 session_id="db-1"):
        self.file = types.SimpleNamespace(filename=filename, session_id=session_id)
        self.address_comments = dict(comments or {})
        self.functions = [
            types.SimpleNamespace(name=f"sub_{start:x}", start=start, comment=doc, comments={})
            for start, doc in (docs or [])
        ]
        self._symbols = [
            types.SimpleNamespace(name=name, raw_name=name, address=address, auto=False)
            for address, name in (symbols or {}).items()
        ]

    def get_symbols(self, start=None, length=None):
        if start is None:
            return list(self._symbols)
        return [s for s in self._symbols if s.address == start]


def _opened_record(bridge, manager, path, db):
    """Load-time record of *db* (opened from *path*), as `_load_binary` makes it."""
    written = manager.written_by_this_bridge(path)
    known, record = bridge._opened_annotation_record(db, Path(path), written)
    assert known is True
    return record


def _existing_block(bridge, db, opened_record, filename):
    bridge._opened_annotations[db.file.session_id] = opened_record
    try:
        return bridge.read_listing._existing_annotations(
            None, db, filename=filename, source_verified=True)
    finally:
        bridge._opened_annotations.pop(db.file.session_id, None)


def test_inherited_annotation_samples_survive_edits_with_unchanged_counts(monkeypatch, tmp_path):
    from bn.commands.binary import _render_target_info_text_with_annotations

    bridge = _load_bridge(monkeypatch)
    path = tmp_path / "prior.bndb"
    db = _AnnotatedDatabaseView(str(path), comments={0x401004: "before"},
                                docs=[(0x401000, "original doc")],
                                symbols={0x401000: "parse_header"})
    known, record = bridge._opened_annotation_record(db, path)
    assert known
    db.address_comments[0x401004] = "after"
    db.functions[0].comment = "new doc"
    db._symbols[0].raw_name = "parse_record"
    block = _existing_block(bridge, db, record, str(path))

    assert block["analyst_symbol_locations"][0]["name"] == "parse_record"
    assert block["comment_locations"][0]["comment"] == "after"
    assert block["function_comment_locations"][0]["comment"] == "new doc"
    text = _render_target_info_text_with_annotations({"existing_annotations": block})
    assert "inherited names: 0x401000 parse_header" in text
    assert "inherited function docs: 0x401000 sub_401000: original doc" in text
    assert "inherited comments: 0x401004: before" in text
    assert "parse_record" not in text and "new doc" not in text and "after" not in text


@pytest.mark.parametrize("body", ["é" * 160, "é" * 161, "    " + "x" * 160, "note  "])
def test_inherited_comments_mark_only_clipped_bodies(monkeypatch, tmp_path, body):
    from bn.commands.binary import _render_target_info_text_with_annotations

    bridge = _load_bridge(monkeypatch)
    path = tmp_path / "prior.bndb"
    db = _AnnotatedDatabaseView(str(path), comments={0x401004: body},
                                docs=[(0x401000, body), (0x401010, " \t\n")])
    db.functions[0].comments[0x401008] = body
    known, record = bridge._opened_annotation_record(db, path)
    assert known
    block = _existing_block(bridge, db, record, str(path))
    assert block["function_comments"] == 1
    for samples in (block, block["locations_at_open"]):
        rows = samples["comment_locations"] + samples["function_comment_locations"]
        assert [row["comment"] for row in rows] == [body[:160]] * 3
        assert all(row.get("comment_truncated", False) is (len(body) > 160) for row in rows)

    lines = _render_target_info_text_with_annotations({"existing_annotations": block}).splitlines()
    shown = body[:160] + ("…" if len(body) > 160 else "")
    assert f"\tinherited function docs: 0x401000 sub_401000: {shown}" in lines
    assert f"\tinherited comments: 0x401004: {shown}, 0x401008 sub_401000: {shown}" in lines


def _exporting_manager(bridge, tmp_path, *, verified_rows=()):
    """A bridge that committed *verified_rows* on a raw view, then exported it
    to `out/demod.bndb` and closed the source."""
    raw_path = tmp_path / "ro" / "demod"
    raw_path.parent.mkdir()
    raw_path.write_bytes(b"raw")
    export = tmp_path / "out" / "demod.bndb"
    export.parent.mkdir()
    raw = _FakeFileBV(str(raw_path), session_id="1")
    _register_views(bridge, raw)
    manager = bridge.TargetManager()
    manager.refresh()
    manager.note_session_annotations(raw, list(verified_rows))
    export.write_bytes(b"database exported by this bridge")
    manager.note_export(raw, str(export))
    manager.forget(raw)                                  # the source view closed
    bridge._headless_views.clear()
    return manager, raw_path, export


@pytest.mark.parametrize("held", ["own_rename_only", "inherited_and_own", "undone_own_rename"])
def test_a_database_this_bridge_wrote_still_warns_about_its_annotations_1036(
        monkeypatch, tmp_path, held):
    """#1036 item 5 after three review rounds (narrowed): who wrote a FILE is
    not who wrote the annotations in it. Per-annotation attribution was forged
    each round -- an exported inherited comment (round 1), an own write the
    counts exclude offsetting an inherited one (round 2), and a stale ledger
    entry matching a prior process's different symbol after `bv.undo()`
    (round 3). So a reloaded database this bridge wrote is disclosed as
    `written_by_this_bridge` and its annotations stay "may predate this run",
    with no own/unmatched split -- even when every one of them is this
    bridge's own verified rename."""
    from bn.commands.binary import _render_target_info_text_with_annotations

    bridge = _load_bridge(monkeypatch)
    manager, raw_path, export = _exporting_manager(bridge, tmp_path, verified_rows=[{
        "op": "rename_symbol", "status": "verified", "address": "0x401000",
        "new_name": "fold_value_v2"}])
    written = manager.written_by_this_bridge(export)
    assert written == {"kind": "export", "filename": str(raw_path),
                       "target_id": written["target_id"], "saved_at": written["saved_at"]}
    db = {
        "own_rename_only": _AnnotatedDatabaseView(
            str(export), symbols={0x401000: "fold_value_v2"}),
        "inherited_and_own": _AnnotatedDatabaseView(
            str(export), comments={0x401100: "planted by an earlier run"},
            symbols={0x401000: "fold_value_v2"}),
        # Round 3's counterexample: the own rename was undone, and the symbol
        # left at the address is a prior process's, under the same name.
        "undone_own_rename": _AnnotatedDatabaseView(
            str(export), symbols={0x401000: "fold_value_v2"}),
    }[held]

    record = _opened_record(bridge, manager, export, db)
    assert "own_at_open" not in record and "unmatched_at_open" not in record
    block = _existing_block(bridge, db, record, str(export))

    assert "own_at_open" not in block and "unmatched_at_open" not in block
    assert block["written_by_this_bridge"]["kind"] == "export"
    assert block["provenance_hint"] is not None
    assert "may predate this run" in block["provenance_hint"]
    text = _render_target_info_text_with_annotations(
        {"selector": "demod.bndb", "existing_annotations": block})
    assert f"opened from a file this bridge exported from {raw_path}" in text, text
    assert "that says who wrote the file, not who wrote its annotations" in text
    assert "positively matched" not in text


def test_an_in_place_save_is_remembered_as_this_bridges_file_1036(monkeypatch, tmp_path):
    """Review round 1, finding 4: a database view saved over its own file
    recorded nothing, so closing and reopening it lost the evidence. The
    in-place save is recorded as this bridge's file -- a file fact only."""
    bridge = _load_bridge(monkeypatch)
    database = tmp_path / "demod.bndb"
    database.write_bytes(b"BNDB v1")
    view = _FakeFileBV(str(database), session_id="1")
    _register_views(bridge, view)
    manager = bridge.TargetManager()
    manager.refresh()
    database.write_bytes(b"BNDB v2, saved in place")
    manager.note_database(view, str(database))
    manager.forget(view)
    bridge._headless_views.clear()

    written = manager.written_by_this_bridge(database)
    assert written is not None and written["kind"] == "database"
    assert written["filename"] == str(database)
    assert manager.recorded_database(view) is None       # not a restart identity
    database.write_bytes(b"rewritten by someone else since")
    assert manager.written_by_this_bridge(database) is None


def test_an_explicit_database_is_judged_against_the_raw_file_bn_recorded_1036(
        monkeypatch, tmp_path):
    """#1036 item 5: `source-verified` was judged only against a sibling
    `<db minus .bndb>`, which an export in a working folder never has. Binary
    Ninja records the database's original file; that is the raw file now."""
    bridge = _load_bridge(monkeypatch)
    raw = tmp_path / "ro" / "demod"
    raw.parent.mkdir()
    raw.write_bytes(b"\x7fELF v1")
    export = tmp_path / "out" / "demod copy.bndb"
    export.parent.mkdir()
    export.write_bytes(b"BNDB")
    bv = types.SimpleNamespace(
        file=types.SimpleNamespace(filename=str(export), original_filename=str(raw)),
        query_metadata=lambda key: _provenance(b"\x7fELF v1")[key])

    assert bridge._explicit_database_verdict(bv, export) == (True, None)

    raw.write_bytes(b"\x7fELF v2, rebuilt")
    verdict, note = bridge._explicit_database_verdict(bv, export)
    assert verdict is False
    command = note.split("`")[1]
    assert shlex.split(command) == ["bn", "load", str(raw), "--no-bndb"]

    # No recorded raw file on disk: nothing to judge, never a guess.
    raw.unlink()
    assert bridge._explicit_database_verdict(bv, export) == (None, None)


def test_resolve_stays_ambiguous_for_two_views_sharing_a_basename(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    left = _FakeFileBV("/a/foo", session_id="1")
    right = _FakeFileBV("/b/foo", session_id="2")
    _register_views(bridge, left, right)
    manager = bridge.TargetManager()
    with pytest.raises(Exception) as exc:
        manager.resolve("foo")
    assert "mbiguous" in str(exc.value)
    bridge._headless_views.clear()


def test_resolve_bndb_strip_is_exact_not_prefix(monkeypatch):
    # `-t foo` must NOT over-match `foobar.bndb` (strip is exact-equality).
    bridge = _load_bridge(monkeypatch)
    bv = _FakeFileBV("/x/foobar.bndb", session_id="1")
    other = _FakeFileBV("/x/baz.bndb", session_id="2")
    _register_views(bridge, bv, other)
    manager = bridge.TargetManager()
    with pytest.raises(Exception) as exc:
        manager.resolve("foo")
    assert "nknown target selector" in str(exc.value)  # no over-match
    bridge._headless_views.clear()


def test_resolve_matches_global_cache_bndb_stem(monkeypatch):
    # A read-only-mount target restores the GLOBAL cache DB named
    # `<stem>.<16-hex path digest>.bndb` (see _cache_bndb_path); the obvious
    # `-t <stem>` (e.g. `-t myprog`) must resolve it, not just the full name.
    bridge = _load_bridge(monkeypatch)
    cache_name = str(bridge._cache_bndb_path("/ro/usr/bin/myprog"))
    base = Path(cache_name).name  # myprog.<16 hex>.bndb
    bv = _FakeFileBV(cache_name, session_id="1")
    other = _FakeFileBV("/corpus/other.bndb", session_id="2")
    _register_views(bridge, bv, other)
    manager = bridge.TargetManager()
    assert manager.resolve("myprog") is bv                     # stem shortcut
    assert manager.resolve(base) is bv                         # exact cache basename
    assert manager.resolve(base[: -len(".bndb")]) is bv        # <stem>.<hash> core (#312)
    bridge._headless_views.clear()


def test_resolve_cache_stem_requires_16_hex_digest(monkeypatch):
    # The stem shortcut is specific to the cache scheme (a trailing `.<16 hex>`).
    # A `<name>.<not-16-hex>.bndb` must NOT resolve by `-t <name>` (no over-match).
    bridge = _load_bridge(monkeypatch)
    short = _FakeFileBV("/x/report.2024.bndb", session_id="1")            # tail not 16 chars
    nonhex = _FakeFileBV("/x/notes.deadbeefdeadbeXX.bndb", session_id="2")  # 16 chars, non-hex
    _register_views(bridge, short, nonhex)
    manager = bridge.TargetManager()
    with pytest.raises(Exception) as exc:
        manager.resolve("report")
    assert "nknown target selector" in str(exc.value)
    with pytest.raises(Exception):
        manager.resolve("notes")
    bridge._headless_views.clear()


@pytest.mark.parametrize("selector", [None, "", "active"])
def test_resolve_no_active_multi_target_raises_target_hint(monkeypatch, selector):
    # #663: headless with several targets open and no active view, resolve()
    # must raise the actionable -t hint + open-target list -- for every
    # no-selector spelling it collapses (None, "", "active") -- not the bare
    # "No active BinaryView is selected" error. Raising it here (not in the
    # CLI) fixes every client from the same refresh() snapshot.
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/corpus/libparse.so.bndb", session_id="1")
    bv2 = _FakeFileBV("/corpus/svcmain.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)
    manager = bridge.TargetManager()

    with pytest.raises(RuntimeError) as exc:
        manager.resolve(selector)

    message = str(exc.value)
    assert "No active BinaryView is selected and multiple targets are open" in message
    assert "-t <selector>" in message
    assert "Open targets:" in message
    # Entries render the -t form so copy-pasting a line is a correct retry --
    # save's positional is an OUTPUT PATH, so a bare selector is a footgun.
    assert "-t libparse.so.bndb" in message
    assert "-t svcmain.bndb" in message
    assert "view_id=" in message
    assert "target_id=" in message
    assert "view_id / target_id are stable across `bn save`" in message
    bridge._headless_views.clear()


def test_resolve_no_active_hint_shell_quotes_awkward_selectors(monkeypatch):
    # The -t entries are a copy-paste contract: a selector with a space must
    # come out shell-quoted, or pasting the line splits it and the tail lands
    # in save's positional OUTPUT PATH -- the very wrong-file write the -t
    # form exists to prevent. Safe selectors stay unquoted.
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/corpus/app v2/svcmain.bndb", session_id="1")
    bv2 = _FakeFileBV("/corpus/app v1/svcmain.bndb", session_id="2")
    bv3 = _FakeFileBV("/corpus/libparse.so.bndb", session_id="3")
    _register_views(bridge, bv1, bv2, bv3)
    manager = bridge.TargetManager()

    with pytest.raises(RuntimeError) as exc:
        manager.resolve(None)

    message = str(exc.value)
    assert "-t 'app v2/svcmain.bndb'" in message
    assert "-t 'app v1/svcmain.bndb'" in message
    assert "-t libparse.so.bndb" in message
    bridge._headless_views.clear()


def test_unknown_selector_hint_renders_paste_safe_t_rows(monkeypatch):
    # Same paste-safety contract on the sibling unknown-selector listing: a
    # typoed `bn save -t <typo>` shows entries a user will copy, so they must
    # carry the -t prefix (and quoting) too, not bare selectors.
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/corpus/libparse.so.bndb", session_id="1")
    # Colliding basenames force the parent-dir path suffix -- with a space --
    # as the selector, so the quoting contract is exercised here too.
    bv2 = _FakeFileBV("/corpus/app v2/svcmain.bndb", session_id="2")
    bv3 = _FakeFileBV("/corpus/app v1/svcmain.bndb", session_id="3")
    _register_views(bridge, bv1, bv2, bv3)
    manager = bridge.TargetManager()

    with pytest.raises(RuntimeError) as exc:
        manager.resolve("libprase")

    message = str(exc.value)
    assert message.startswith("Unknown target selector: libprase")
    assert "-t libparse.so.bndb" in message
    assert "-t 'app v2/svcmain.bndb'" in message
    bridge._headless_views.clear()


def test_dispatch_envelope_carries_multiline_target_hint(monkeypatch):
    # #663: the hint is only useful if the full multi-line message survives
    # dispatch()'s {ok:false, error} serialization. The real-BN lane pins this
    # end-to-end but skips without a BN install (and there is no CI), so pin
    # it in the mocked lane: a real op through dispatch(), no monkeypatched
    # internals. A READ op, so what is exercised is the resolver's own
    # no-active refusal rather than the destructive gate (#688) that answers
    # first for `save_database`.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv1 = _FakeFileBV("/corpus/libparse.so.bndb", session_id="1")
    bv2 = _FakeFileBV("/corpus/svcmain.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)

    resp = instance.dispatch({"op": "target_info", "params": {}, "target": None})

    assert resp["ok"] is False
    error = resp["error"]
    assert "No active BinaryView is selected and multiple targets are open" in error
    assert "Pass -t <selector> (--target) to choose one." in error
    assert "\nOpen targets:\n" in error
    assert "-t libparse.so.bndb" in error
    assert "-t svcmain.bndb" in error
    bridge._headless_views.clear()


@pytest.mark.parametrize("selector", [None, "active"])
def test_destructive_op_refuses_a_bare_target_while_several_are_open(monkeypatch, selector):
    """#688: `resolve()` keeps a count-free focused-tab convenience for
    None/""/"active", so a raw bare-target save/py_exec acted on
    whichever tab had focus. The gate is declared in the op registry and
    enforced in dispatch, so every destructive op inherits it."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv1 = _FakeFileBV("/corpus/libparse.so.bndb", session_id="1")
    bv2 = _FakeFileBV("/corpus/svcmain.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)
    # Focus one tab: the convenience this gate removes would have picked it.
    monkeypatch.setattr(bridge, "_active_binary_view", lambda: bv1)

    for op_name, params in (
        ("save_database", {}),
        ("py_exec", {"script": "1"}),
        ("function_delete", {"address": "0x401000"}),
    ):
        resp = instance.dispatch({"op": op_name, "params": params, "target": selector})
        assert resp["ok"] is False, (op_name, resp)
        error = resp["error"]
        assert f"{op_name} needs an explicit target when multiple targets are open (2)" in error
        assert "Pass -t <selector> (--target) to choose one." in error
        assert "-t libparse.so.bndb" in error
        assert "-t svcmain.bndb" in error
    # Nothing was written: the refusal happens before the handler runs.
    assert not getattr(bv1, "saved_paths", [])
    bridge._headless_views.clear()


def test_destructive_op_still_resolves_the_sole_open_target(monkeypatch):
    # The gate is a multi-target rule only: bare `bn save` on one open target
    # (the overwhelmingly common shape) must keep working.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeFileBV("/corpus/svcmain.bndb", session_id="1")
    _register_views(bridge, bv)

    resp = instance.dispatch({"op": "target_info", "params": {}, "target": None})
    assert resp["ok"] is True
    bridge._headless_views.clear()


@pytest.mark.parametrize("op_name,params", [
    ("save_database", {}),
    ("py_exec", {"script": "1"}),
    ("function_delete", {"address": "0x401000"}),
])
@pytest.mark.parametrize("empty", ["", "   "])
def test_destructive_op_refuses_an_explicitly_empty_selector(monkeypatch, op_name, params, empty):
    """An unset shell variable must never resolve to the focused view. The
    refusal is the gate's, not each handler's: `py_exec` has no empty-selector
    check of its own, so it fell through to the
    focused-tab convenience (#736 review round 2). One open target, so this
    cannot pass on the count check."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeFileBV("/corpus/svcmain.bndb", session_id="1")
    _register_views(bridge, bv)
    monkeypatch.setattr(bridge, "_active_binary_view", lambda: bv)

    resp = instance.dispatch({"op": op_name, "params": params, "target": empty})
    assert resp["ok"] is False, resp
    assert f"{op_name}: empty target selector" in resp["error"]
    bridge._headless_views.clear()


def test_a_destructive_op_refuses_when_the_snapshot_has_no_targets(monkeypatch):
    # The gate used to return None here and trust the handler to raise, which
    # a concurrent load between the count and the handler's resolve made false
    # (#736 review round 2). Refuse on the snapshot that was actually counted.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    with pytest.raises(RuntimeError, match="No BinaryView targets are open"):
        instance.targets.pin_destructive_target("save_database", None)


def test_a_bare_destructive_request_is_pinned_to_the_sole_target_id(monkeypatch):
    """Counting alone left the hole open (#736 review): the handler resolves
    the volatile selector AGAIN, later, and for a `lock="none"` op outside the
    gate's lock entirely -- so a close/load in between landed the write on a
    different binary with the count check green. The gate now forwards the
    identity it counted, and that identity resolves by exact target_id ONLY --
    a pin that kept the human-selector fallbacks could still be satisfied by a
    different view whose filename spelled the id (round 2)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeFileBV("/corpus/svcmain.bndb", session_id="1")
    _register_views(bridge, bv)
    target_id = instance.targets.refresh()[0]["target_id"]

    seen = []

    def _capture(target, preview, operations):
        seen.append(target)
        return {"results": []}

    monkeypatch.setattr(instance, "_mutation", _capture)
    resp = instance.dispatch({"op": "function_delete", "params": {"address": "0x401000"},
                              "target": None})
    assert resp["ok"] is True, resp
    # Not None and not "active": the handler can no longer re-decide which
    # view a bare request meant.
    pinned = bridge.PinnedTarget(target_id)
    assert seen == [pinned]
    assert instance.targets.resolve(pinned) is bv

    # The pin is what makes the race safe: once that view is gone, the
    # forwarded identity resolves to nothing -- including when the view that
    # replaced it is NAMED after the pinned id, which every basename/.bndb
    # fallback in `_matches_record` would otherwise match.
    bridge._headless_views.clear()
    _register_views(bridge, _FakeFileBV(f"/corpus/{target_id}.bndb", session_id="2"))
    with pytest.raises(RuntimeError, match="Unknown target selector"):
        instance.targets.resolve(pinned)
    bridge._headless_views.clear()


def test_a_pin_is_not_forgeable_and_shadows_no_advertised_selector(monkeypatch):
    """Round 3 of the review: the pin was a reserved string PREFIX, which is
    forgeable from both directions. `_compute_selectors` advertises a
    filename-derived selector, and a target legitimately named
    `target_id:<other-id>` therefore published a selector that resolved to the
    OTHER view -- the published, documented way to name B silently addressed
    A. The pin is now a type `dispatch` constructs in-process, so no wire
    value can carry pin semantics and no advertised selector can collide with
    one."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    alpha = _FakeFileBV("/corpus/alpha.bndb", session_id="1")
    _register_views(bridge, alpha)
    alpha_id = instance.targets.refresh()[0]["target_id"]

    # A legal POSIX filename that spells alpha's identity, prefix included.
    beta = _FakeFileBV(f"/corpus/target_id:{alpha_id}", session_id="2")
    _register_views(bridge, alpha, beta)
    rows = {row["filename"]: row for row in instance.targets.refresh()}
    beta_selector = rows[beta.file.filename]["selector"]

    # Beta's own published selector resolves to beta...
    assert instance.targets.resolve(beta_selector) is beta
    # ...the pin resolves only to the view it was taken on...
    assert instance.targets.resolve(bridge.PinnedTarget(alpha_id)) is alpha
    # ...and those same characters arriving as an ordinary wire selector get
    # ordinary selector semantics, never identity-only matching.
    assert isinstance(beta_selector, str)
    assert not isinstance(beta_selector, bridge.PinnedTarget)
    bridge._headless_views.clear()


def test_a_focused_tab_stays_active_across_fresh_wrapper_instances(monkeypatch):
    """#736 review: `refresh()` marked the active row with `view is active`,
    but BN interns a wrapper only for the console's current view (#586) -- so
    the focused-view lookup and the open-view walk hand back two objects for
    one core view, every row read inactive, and a bare/`"active"` selector was
    refused on a GUI bridge that plainly had a focused tab. BN's own equality
    is handle-based; the snapshot must use it."""
    bridge = _load_bridge(monkeypatch)
    manager = bridge.TargetManager()
    focused_handle, other_handle = object(), object()

    def fresh_collect(*, strict: bool = False):
        return [
            _NonInterningBV(focused_handle, "/proj/alpha.bndb", session_id="11"),
            _NonInterningBV(other_handle, "/proj/beta.bndb", session_id="22"),
        ], True

    # A FRESH wrapper per lookup, equal but never identical to the walked one.
    monkeypatch.setattr(bridge, "_collect_open_views_state", fresh_collect)
    monkeypatch.setattr(
        bridge, "_active_binary_view",
        lambda: _NonInterningBV(focused_handle, "/proj/alpha.bndb", session_id="11"),
    )

    targets = manager.refresh()
    assert [row["active"] for row in targets] == [True, False]
    assert manager.resolve(None).file.filename == "/proj/alpha.bndb"
    assert manager.resolve("active").file.filename == "/proj/alpha.bndb"


def test_resolve_no_selector_single_target_still_returns_view(monkeypatch):
    # The enriched multi-target error must not disturb the single-target
    # implicit resolution bare `bn save` relies on.
    bridge = _load_bridge(monkeypatch)
    bv = _FakeFileBV("/corpus/svcmain.bndb", session_id="1")
    _register_views(bridge, bv)
    manager = bridge.TargetManager()
    assert manager.resolve(None) is bv
    bridge._headless_views.clear()


def _close_on_watchdog(instance, *, timeout: float = 5.0, **kwargs):
    """Run _close_binary on a watchdog thread so a deadlock regression (e.g. a
    _write_registry()/resolve() call re-acquiring the non-reentrant
    _headless_views_lock) fails the test instead of hanging the suite."""
    import threading

    out: dict = {}

    def go():
        try:
            out["result"] = instance._close_binary(**kwargs)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            out["exc"] = exc

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(timeout=timeout)
    assert not t.is_alive(), f"_close_binary({kwargs}) deadlocked (lock re-acquired under views lock?)"
    # Re-raise on the caller's thread so `pytest.raises(...)` around this helper
    # sees the bridge's refusal, not a KeyError on the missing result.
    if "exc" in out:
        raise out["exc"]
    return out["result"]


def _hermetic_registry(instance, tmp_path):
    """Point an instance's registry/socket at a tmp dir so _write_registry (now
    called on load/close, #80) never scribbles the real ~/.cache/bn registry."""
    instance.registry_path = tmp_path / "reg.json"
    instance.socket_path = tmp_path / "reg.sock"


def test_close_binary_by_target_selector_does_not_deadlock(monkeypatch, tmp_path):
    # Regression: _close_binary used to resolve() the selector *while holding*
    # the non-reentrant _headless_views_lock, and resolve() re-acquires it ->
    # permanent deadlock. Run it on a watchdog thread so a regression fails the
    # test instead of hanging the suite.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so", session_id="11")
    bv_b = _ClosableBV("/proj/beta.so", session_id="22")
    _register_views(bridge, bv_a, bv_b)

    _close_on_watchdog(instance, target="alpha.so")

    assert bv_a.closed and not bv_b.closed
    assert bv_a not in bridge._headless_views and bv_b in bridge._headless_views
    bridge._headless_views.clear()


def test_close_read_only_view_does_not_report_unsaved_mutations(
    monkeypatch, tmp_path
):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv = _ClosableBV("/proj/read-only.bndb", session_id="11")
    bv.file.modified = True  # Binary Ninja analysis/cache churn, not a bn mutation.
    _register_views(bridge, bv)

    result = _close_on_watchdog(instance, target="read-only.bndb")

    assert result["closed"] == [
        {
            "path": "/proj/read-only.bndb",
            "unsaved": False,
            "engine_modified": True,
        }
    ]
    assert bv.closed
    bridge._headless_views.clear()


def test_close_unsaved_target_still_warns_although_the_close_prunes_dirty_ids(
    monkeypatch, tmp_path
):
    """#713 AC3: `bn close` on an unsaved target must still warn -- and #713 put a
    `_dirty_view_ids` prune INSIDE that very close path (_close_binary ->
    _write_registry() -> targets.refresh()). The warning survives only because the
    close snapshots `unsaved` BEFORE it forgets the view and refreshes. Nothing
    pinned that ordering, so a later reshuffle of _close_binary would silently
    turn a committed-but-unsaved mutation into `unsaved: false` and discard it
    without a word."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv = _ClosableBV("/proj/alpha.bndb", session_id="11")
    _register_views(bridge, bv)
    instance.targets.refresh()          # mint the stable view_id mark_dirty keys on
    instance.targets.mark_dirty(bv)
    assert instance.targets.is_dirty(bv)

    manager_cls = type(instance.targets)
    real_is_dirty, real_refresh = manager_cls.is_dirty, manager_cls.refresh
    order: list[str] = []
    monkeypatch.setattr(
        manager_cls, "is_dirty",
        lambda self, view: (order.append("read-unsaved"), real_is_dirty(self, view))[1],
    )
    monkeypatch.setattr(
        manager_cls, "refresh",
        lambda self, *, strict=False: (
            order.append("refresh-prune"), real_refresh(self, strict=strict))[1],
    )

    result = _close_on_watchdog(instance, target="alpha.bndb")

    assert result["closed"] == [
        {"path": "/proj/alpha.bndb", "unsaved": True, "engine_modified": False}
    ]
    assert bv.closed
    read_at = order.index("read-unsaved")
    # A prune already ran while the view was still open (the selector resolve
    # refreshes): the marker must survive it, which is what makes the
    # `unsaved: True` above true rather than accidental.
    assert "refresh-prune" in order[:read_at]
    # The close's OWN prune runs only AFTER the snapshot. Swap the two and the
    # warning silently becomes `unsaved: false`.
    assert order[read_at + 1:] == ["refresh-prune"]
    assert instance.targets._dirty_view_ids == set()
    bridge._headless_views.clear()


def test_close_binary_all_flag_closes_everything(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so")
    bv_b = _ClosableBV("/proj/beta.so")
    _register_views(bridge, bv_a, bv_b)

    # Watchdog: the post-#80 close path writes the registry; a regression that did
    # so under _headless_views_lock would deadlock the all-branch.
    result = _close_on_watchdog(instance, all_=True)

    assert len(result["closed"]) == 2
    assert bv_a.closed and bv_b.closed
    assert bridge._headless_views == []


def test_close_binary_by_path_still_matches(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so")
    bv_b = _ClosableBV("/proj/beta.so")
    _register_views(bridge, bv_a, bv_b)

    result = _close_on_watchdog(instance, path="/proj/beta.so")

    assert [c["path"] for c in result["closed"]] == ["/proj/beta.so"]
    assert bv_b.closed and not bv_a.closed
    assert bv_b not in bridge._headless_views and bv_a in bridge._headless_views
    bridge._headless_views.clear()


@pytest.mark.parametrize("target", [None, "active"])
def test_close_binary_bare_request_under_multiple_targets_refuses(monkeypatch, tmp_path, target):
    # #664: a close_binary request with no path, no all=true and no explicit
    # selector (absent / null / the volatile "active" literal) used to fall
    # through to the close-ALL branch while the equivalent save_database
    # refused. Under multiple open targets it now refuses with the open-target
    # list and closes NOTHING -- for raw socket clients, not just the CLI. (An
    # empty "" selector is rejected outright as empty; see
    # test_close_binary_rejects_empty_target_with_single_target.)
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so", session_id="11")
    bv_b = _ClosableBV("/proj/beta.so", session_id="22")
    _register_views(bridge, bv_a, bv_b)

    out: dict = {}

    def go():
        try:
            instance._close_binary(target=target)
        except Exception as exc:  # noqa: BLE001 - assert on it below
            out["exc"] = exc

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "bare _close_binary deadlocked"

    assert "exc" in out, f"bare close_binary(target={target!r}) did not refuse"
    assert "multiple targets are open" in str(out["exc"])
    assert not bv_a.closed and not bv_b.closed
    assert bridge._headless_views == [bv_a, bv_b]
    bridge._headless_views.clear()


def test_close_binary_bare_request_under_multiple_targets_refuses_via_dispatch(monkeypatch, tmp_path):
    # Same guarantee through the real dispatch() path a socket client hits: a
    # request with NO target key at all must not close everything (#664).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so", session_id="11")
    bv_b = _ClosableBV("/proj/beta.so", session_id="22")
    _register_views(bridge, bv_a, bv_b)

    response = instance.dispatch({"op": "close_binary", "params": {}, "id": "req-1"})

    assert response["ok"] is False
    assert "multiple targets are open" in response["error"]
    assert not bv_a.closed and not bv_b.closed
    assert bridge._headless_views == [bv_a, bv_b]
    bridge._headless_views.clear()


@pytest.mark.parametrize("target", [None, "active"])
def test_close_binary_bare_request_single_target_closes_it(monkeypatch, tmp_path, target):
    # #664 counterpart: with exactly one open target, an absent selector and
    # the "active" literal still resolve to it and close it (the single-target
    # convenience is unchanged). An empty "" selector is NOT a bare spelling:
    # it errors (test_close_binary_rejects_empty_target_with_single_target).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv = _ClosableBV("/proj/alpha.so", session_id="11")
    _register_views(bridge, bv)

    result = _close_on_watchdog(instance, target=target)

    assert [c["path"] for c in result["closed"]] == ["/proj/alpha.so"]
    assert bv.closed
    assert bridge._headless_views == []


def test_close_binary_bare_request_with_no_targets_reports_none_open(monkeypatch, tmp_path):
    # The old "No binaries are currently loaded" guard is preserved in spirit:
    # a bare close with nothing open is a clean error, not a crash.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    _register_views(bridge)

    with pytest.raises(Exception) as exc:
        instance._close_binary()
    assert "No BinaryView targets are open" in str(exc.value)


def test_close_binary_rejects_path_and_all_together(monkeypatch):
    # A named path + all=true is contradictory; the all-branch used to silently
    # win and close everything. The bridge now rejects the combination so raw
    # socket clients are protected too (#85).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv_a = _ClosableBV("/proj/alpha.so")
    bv_b = _ClosableBV("/proj/beta.so")
    _register_views(bridge, bv_a, bv_b)

    with pytest.raises(RuntimeError, match="not both"):
        instance._close_binary(path="/proj/alpha.so", all_=True)
    assert not bv_a.closed and not bv_b.closed  # nothing destroyed
    bridge._headless_views.clear()


def test_close_binary_by_target_works_when_headless_views_empty(monkeypatch):
    # A GUI-opened view resolves fine but is NOT tracked in _headless_views. The
    # old "no binaries loaded" guard ran before the target branch, so every
    # target-based close failed on a GUI bridge. Target close must succeed even
    # with an empty _headless_views (#86 Problem B).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bridge._headless_views.clear()
    gui_view = _ClosableBV("/proj/gui-opened.bndb")
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: gui_view)

    result = instance._close_binary(target="gui-opened.bndb")

    assert gui_view.closed
    assert [c["path"] for c in result["closed"]] == ["/proj/gui-opened.bndb"]


def test_collect_open_views_merges_headless_views_in_gui_mode(monkeypatch):
    # `bn load` against a GUI bridge appends to _headless_views, but the UI walk
    # only enumerates tabs/contexts -- so a headless-loaded view would be
    # invisible to target list. _collect_open_views must merge them (#86 Problem A).
    bridge = _load_bridge(monkeypatch)

    ui_view = object()
    headless_view = object()

    class _Frame:
        def getCurrentBinaryView(self):
            return ui_view

    class _Context:
        def getCurrentViewFrame(self):
            return _Frame()

        def getTabs(self):
            return []

    fake_ui = types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=lambda: [_Context()],
            activeContext=lambda: None,
        )
    )
    monkeypatch.setattr(bridge, "ui", fake_ui)
    bridge._headless_views.clear()
    bridge._headless_views.append(headless_view)

    views = bridge._collect_open_views()

    ids = {id(v) for v in views}
    assert id(ui_view) in ids and id(headless_view) in ids  # both visible
    # No duplicate if a view is in both the UI walk and _headless_views.
    bridge._headless_views.append(ui_view)
    views2 = bridge._collect_open_views()
    assert sum(1 for v in views2 if v is ui_view) == 1
    bridge._headless_views.clear()


def test_preload_binary_prefers_sibling_bndb(monkeypatch, tmp_path):
    # Headless preload must mirror `bn load`: an adjacent <binary>.bndb carries
    # saved work (renames/comments/types) and must be loaded instead of
    # re-analyzing the raw binary from scratch (#178).
    bridge = _load_bridge(monkeypatch)
    bridge._headless_views.clear()
    binaryninja = sys.modules["binaryninja"]
    loaded_paths: list[str] = []
    binaryninja.load = lambda path, update_analysis=True: (
        loaded_paths.append(path) or _LoadBV()
    )

    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    bndb = tmp_path / "foo.so.bndb"
    bndb.write_bytes(b"")

    bridge._preload_binary(str(raw), quick=False)

    assert loaded_paths == [str(bndb)]
    bridge._headless_views.clear()


def test_preload_binary_no_bndb_opt_out(monkeypatch, tmp_path):
    # `bn-agent foo --no-bndb` (prefer_bndb=False) must open the raw binary even
    # when a sidecar exists, matching `bn load --no-bndb` (#178).
    bridge = _load_bridge(monkeypatch)
    bridge._headless_views.clear()
    binaryninja = sys.modules["binaryninja"]
    loaded_paths: list[str] = []
    binaryninja.load = lambda path, update_analysis=True: (
        loaded_paths.append(path) or _LoadBV()
    )

    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    bndb = tmp_path / "foo.so.bndb"
    bndb.write_bytes(b"")

    bridge._preload_binary(str(raw), quick=False, prefer_bndb=False)

    assert loaded_paths == [str(raw)]
    bridge._headless_views.clear()


def test_start_headless_rewrites_registry_after_preload(monkeypatch, tmp_path):
    """#524: _preload_binary appends to _headless_views but never rewrites the
    registry (unlike the runtime `bn load` path). start_headless must call
    _write_registry once AFTER the preload loop, so a `bn-agent <binary>`
    instance's on-disk registry lists its live targets instead of zero binaries."""
    bridge = _load_bridge(monkeypatch)
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    bridge._headless_views.clear()

    # Neuter the socket server / GUI-only start() -- and make it release the
    # shutdown wait so start_headless returns synchronously. Crucially, start()
    # normally writes the registry itself; stubbing it means the ONLY registry
    # write under test is the post-preload one the #524 fix adds.
    def fake_start(self):
        self._shutdown_event.set()

    monkeypatch.setattr(bridge.BinaryNinjaBridge, "start", fake_start)
    monkeypatch.setattr(bridge, "_stop_bridge", lambda: None)

    # The registry's binaries list comes from targets.refresh(); model one loaded
    # target so a correctly-timed post-preload write records it.
    monkeypatch.setattr(bridge.TargetManager, "refresh",
                        lambda self: [{"filename": "/proj/foo.so"}])

    loaded: list[str] = []

    def fake_preload(path, quick, prefer_bndb=True, instance_id=None):
        loaded.append(path)
        bridge._headless_views.append(object())
        return object()

    monkeypatch.setattr(bridge, "_preload_binary", fake_preload)

    bridge.start_headless(binaries=["/proj/foo.so"], instance_id="testinst")

    assert loaded == ["/proj/foo.so"]
    registry = tmp_path / "instances" / "testinst.json"
    assert registry.exists(), "registry not written after preload (#524)"
    payload = json.loads(registry.read_text())
    assert payload["binaries"] == ["/proj/foo.so"]
    bridge._headless_views.clear()


@pytest.mark.parametrize("opened", [True, False])
def test_a_preload_associates_its_project_root_1036(monkeypatch, tmp_path, opened):
    """Review round 1, finding 3: a `bn-agent <binary>` preload judged cache
    ownership by its cwd's project but never associated that project with the
    bridge, so its next save wrote `project_roots: []` and the same project's
    next start no longer restored the entry. A successful preload now records
    the root as a runtime load does; a failed one records nothing."""
    bridge = _load_bridge(monkeypatch)
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "cache"))
    bridge._headless_views.clear()
    project = tmp_path / "proj"
    (project / ".git").mkdir(parents=True)
    monkeypatch.chdir(project)
    monkeypatch.setattr(bridge.BinaryNinjaBridge, "start",
                        lambda self: self._shutdown_event.set())
    monkeypatch.setattr(bridge, "_stop_bridge", lambda: None)
    monkeypatch.setattr(bridge.TargetManager, "refresh", lambda self: [])
    monkeypatch.setattr(bridge, "_preload_binary",
                        lambda path, quick, prefer_bndb=True, instance_id=None:
                        object() if opened else None)

    bridge.start_headless(binaries=[str(project / "demod")], instance_id="preload1")

    payload = json.loads((tmp_path / "cache" / "instances" / "preload1.json").read_text())
    assert payload.get("project_roots", []) == ([str(project)] if opened else [])
    assert bridge._bridge._project_roots == ({str(project)} if opened else set())


@pytest.mark.parametrize(
    "endpoint",
    [
        "rename_symbol",
        "set_comment",
        "delete_comment",
        "set_prototype",
        "local_rename",
        "local_retype",
        "struct_field_set",
        "struct_field_rename",
        "struct_field_delete",
        "types_declare",
    ],
)
def test_single_mutation_binder_ignores_injected_op(endpoint, monkeypatch):
    """#525: a single-mutation endpoint builds its manifest with the literal op
    spread LAST (`{**params, "op": endpoint}`), so a caller-supplied
    `params["op"]` can never redirect the operation (e.g. a set_comment request
    carrying `params={"op":"delete_comment"}` must still run set_comment)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    captured: dict = {}

    def fake_mutation(target, preview, operations):
        captured["operations"] = operations
        return {"ok": True}

    monkeypatch.setattr(instance, "_mutation", fake_mutation)

    # Inject a hostile op distinct from the endpoint's own op.
    injected = "delete_comment" if endpoint != "delete_comment" else "set_comment"
    instance._dispatch_on_main(endpoint, {"op": injected, "address": "0x1000"}, None)

    assert captured["operations"][0]["op"] == endpoint  # endpoint op wins, not the injected one


def test_dispatch_rejects_non_boolean_all(monkeypatch):
    # Raw JSON params must be real booleans: "all": "false" is truthy under
    # bool() and used to close every target. Reject it as invalid_request (#91).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv_a = _ClosableBV("/proj/alpha.so")
    _register_views(bridge, bv_a)

    with pytest.raises(bridge.OperationFailure) as exc:
        instance._dispatch_on_main("close_binary", {"all": "false"}, None)
    assert exc.value.status == "invalid_request"
    assert not bv_a.closed  # nothing closed
    bridge._headless_views.clear()


def test_dispatch_rejects_non_boolean_fn_pointer_scan(monkeypatch):
    # Raw JSON params must not coerce strings into enabling the expensive xrefs
    # function-pointer scan (#407).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    for bad in ("false", "true", 0, 1, "", "yes"):
        with pytest.raises(bridge.OperationFailure) as exc:
            instance._dispatch_on_main(
                "xrefs",
                {"identifier": "0x401000", "fn_pointer_scan": bad},
                None,
            )
        assert exc.value.status == "invalid_request"


def test_dispatch_passes_boolean_fn_pointer_scan_unchanged(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    seen: list[bool] = []

    def fake_xrefs(target, identifier, *, offset=0, limit=None, fn_pointer_scan=False):
        seen.append(fn_pointer_scan)
        return {"target": target, "identifier": identifier, "items": []}

    monkeypatch.setattr(instance, "_xrefs", fake_xrefs)

    instance._dispatch_on_main("xrefs", {"identifier": "0x401000"}, None)
    instance._dispatch_on_main(
        "xrefs",
        {"identifier": "0x401000", "fn_pointer_scan": False},
        None,
    )
    instance._dispatch_on_main(
        "xrefs",
        {"identifier": "0x401000", "fn_pointer_scan": True},
        None,
    )

    assert seen == [False, False, True]


def test_dispatch_forwards_strings_max_length_and_probable_format(monkeypatch):
    # #554: the strings op binder must forward the max_length filter and the
    # probable_format_strings mode to _strings. Before the binder was updated it
    # hard-enumerated the kwargs and silently dropped both, making the CLI flags a
    # no-op through the real RPC path. Drive them through the dispatch seam.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    seen: list[tuple[object, bool, bool]] = []

    def fake_strings(
        target,
        *,
        query=None,
        offset=0,
        limit=None,
        min_length=None,
        max_length=None,
        section=None,
        no_crt=False,
        regex=False,
        probable_format_strings=False,
        count_only=False,
        with_xrefs=False,
        include_noise=False,
    ):
        seen.append((max_length, probable_format_strings, with_xrefs, include_noise))
        return {"target": target, "items": []}

    monkeypatch.setattr(instance, "_strings", fake_strings)

    instance._dispatch_on_main("strings", {}, None)
    instance._dispatch_on_main(
        "strings", {"max_length": 12, "probable_format_strings": True}, None
    )
    # #968: --with-xrefs reaches `_strings` through the same seam.
    instance._dispatch_on_main("strings", {"with_xrefs": True}, None)
    # #1037 item 2: so does --include-noise.
    instance._dispatch_on_main("strings", {"include_noise": True}, None)

    assert seen == [(None, False, False, False), (12, True, False, False),
                    (None, False, True, False), (None, False, False, True)]


def test_dispatch_rejects_non_boolean_probable_format_strings(monkeypatch):
    # #554: probable_format_strings must be a real boolean, mirroring no_crt/regex.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    for bad in ("false", "true", 0, 1, "", "yes"):
        with pytest.raises(bridge.OperationFailure) as exc:
            instance._dispatch_on_main(
                "strings", {"probable_format_strings": bad}, None
            )
        assert exc.value.status == "invalid_request"


def test_validate_bool_accepts_real_booleans_and_default(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    assert bridge._validate_bool(None, label="quick", default=True) is True
    assert bridge._validate_bool(None, label="quick", default=False) is False
    assert bridge._validate_bool(True, label="quick", default=False) is True
    assert bridge._validate_bool(False, label="all", default=True) is False
    for bad in ("false", "true", 0, 1, "", "yes"):
        with pytest.raises(bridge.OperationFailure):
            bridge._validate_bool(bad, label="all", default=False)


def test_resolve_raises_on_ambiguous_basename(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/work/01_arithmetic_lock/target.bndb", session_id="1")
    bv2 = _FakeFileBV("/work/02_bytecode_vm/target.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)

    manager = bridge.TargetManager()
    with pytest.raises(RuntimeError, match="Ambiguous target selector"):
        manager.resolve("target.bndb")
    bridge._headless_views.clear()


def test_resolve_unknown_selector_lists_open_targets(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    bv1 = _FakeFileBV("/work/01_arithmetic_lock/target.bndb", session_id="1")
    bv2 = _FakeFileBV("/work/02_bytecode_vm/target.bndb", session_id="2")
    _register_views(bridge, bv1, bv2)

    manager = bridge.TargetManager()
    with pytest.raises(RuntimeError) as exc_info:
        manager.resolve("does_not_exist")

    message = str(exc_info.value)
    assert message.startswith("Unknown target selector: does_not_exist")
    assert "Open targets:" in message
    assert "01_arithmetic_lock/target.bndb" in message
    assert "02_bytecode_vm/target.bndb" in message
    assert "view_id=" in message
    assert "target_id=" in message
    assert "view_id / target_id are stable across `bn save`" in message
    bridge._headless_views.clear()


def test_serialize_error_keeps_user_facing_messages_clean(monkeypatch):
    bridge = _load_bridge(monkeypatch)

    runtime = RuntimeError("Function not found: foo")
    assert bridge._serialize_error(runtime) == "Function not found: foo"

    failure = bridge.OperationFailure("unsupported", "Symbol not found: bar")
    assert bridge._serialize_error(failure) == "Symbol not found: bar"

    value_error = ValueError("Unknown operation: bogus")
    assert bridge._serialize_error(value_error) == "Unknown operation: bogus"


def _raise_from_a_library_file(exc):
    """Raise *exc* from a module written OUTSIDE the project tree, so the
    deepest traceback frame belongs to a 'library' for attribution purposes.
    Built as a real importable file because that is the only way to get a
    genuine foreign code object -- a lambda defined here is project code."""
    import importlib.util
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "pretend_library.py")
        with open(path, "w") as fh:
            fh.write("def boom(exc):\n    raise exc\n")
        spec = importlib.util.spec_from_file_location("pretend_library", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.boom(exc)


def test_serialize_error_triages_a_library_runtime_error_825(monkeypatch):
    # #825 item 1: RuntimeError/ValueError are on the user-facing whitelist
    # because the bridge raises them DELIBERATELY (77 and 16 sites), so a
    # LIBRARY RuntimeError inherited the same trust and was relayed verbatim
    # -- reading exactly like a message the bridge composed for the user.
    # Membership is necessary but not sufficient; origin decides.
    bridge = _load_bridge(monkeypatch)

    for exc in (RuntimeError("dictionary changed size during iteration"),
                ValueError("invalid literal for int()")):
        try:
            _raise_from_a_library_file(exc)
        except Exception as raised:  # noqa: BLE001
            rendered = bridge._serialize_error(raised)
        assert rendered.startswith("internal error: "), rendered
        assert type(exc).__name__ in rendered


def test_serialize_error_keeps_a_bridge_raised_runtime_error_clean_825(monkeypatch):
    # THE must-not-fire twin, and the one that matters: 93 deliberate raise
    # sites report bad input and missing targets this way. Prefixing those
    # would stamp `internal error:` on every "Function not found".
    bridge = _load_bridge(monkeypatch)
    from bn_agent_bridge import _shared

    try:
        _shared._parse_address("not-an-address")   # raises inside the package
    except Exception as raised:  # noqa: BLE001
        rendered = bridge._serialize_error(raised)
    assert not rendered.startswith("internal error"), rendered
    assert "not a valid address" in rendered


def test_serialize_error_never_triages_an_operation_failure_825(monkeypatch):
    # OperationFailure is exempt from the origin test: the bridge is the only
    # thing that constructs one, so its origin is never in doubt even when it
    # is re-raised through library code.
    bridge = _load_bridge(monkeypatch)
    failure = bridge.OperationFailure("unsupported", "Symbol not found: bar")
    try:
        _raise_from_a_library_file(failure)
    except Exception as raised:  # noqa: BLE001
        rendered = bridge._serialize_error(raised)
    assert rendered == "Symbol not found: bar"


def test_dispatch_error_discloses_prototype_user_type_residue(monkeypatch):
    """#630 round 3, FINDING 2: when a mutation raises AFTER pinning an unclearable
    has_user_type override, the serialized error RESPONSE must DISCLOSE the residue
    (prototype_user_type_residue / success:false / rolled_back:false + an
    explanation) -- not just str(exc). An unattended control loop reads the raw
    response and must SEE the view is left modified, rather than infer it from a
    later close. The original error message is preserved."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    exc = RuntimeError("post-apply reanalysis exploded")
    exc.prototype_user_type_residue = True

    def _boom(op, params, target):
        raise exc

    monkeypatch.setattr(instance, "_dispatch_on_main", _boom)

    resp = instance.dispatch({"op": "__residue_probe__", "params": {}, "target": "active"})

    assert resp["ok"] is False
    # Original error message/info preserved.
    assert "post-apply reanalysis exploded" in resp["error"]
    # Structured disclosure in the serialized result, readable by a raw JSON client.
    result = resp["result"]
    assert result is not None
    assert result["prototype_user_type_residue"] is True
    assert result["success"] is False
    assert result["rolled_back"] is False
    assert "has_user_type" in result["message"]


def test_dispatch_error_without_residue_has_no_disclosure(monkeypatch):
    """A plain error carries no residue disclosure -- the result stays None so the
    residue field is never a false positive."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    # #825 item 1: the double must raise the way a REAL handler does -- from
    # inside the package -- or its RuntimeError is (correctly) attributed to
    # a library and triaged with an `internal error:` prefix. A bare `raise`
    # in this file cannot express "the bridge composed this message", so it
    # would be pinning the wrong classification. Delegating to a genuine
    # bridge raise is also simply a better double: this is what every real
    # handler does when it rejects input.
    from bn_agent_bridge import _shared
    user_facing = "'nope' is not a valid address; expected a decimal or 0x-prefixed hex value"

    def _boom(op, params, target):
        _shared._parse_address("nope")

    monkeypatch.setattr(instance, "_dispatch_on_main", _boom)

    resp = instance.dispatch({"op": "__probe__", "params": {}, "target": "active"})
    assert resp["ok"] is False
    assert resp["error"] == user_facing
    assert resp["result"] is None


def test_dispatch_error_carries_operation_failure_metadata(monkeypatch):
    """#625: an OperationFailure's status/requested/observed must survive
    dispatch()'s ok:false serialization, not just its message -- a CLI client
    needs `status` to distinguish e.g. verification_failed from unsupported."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    def _boom(op, params, target):
        raise bridge.OperationFailure(
            "verification_failed",
            "rename did not stick",
            requested={"new_name": "foo"},
            observed={"new_name": "sub_401000"},
        )

    monkeypatch.setattr(instance, "_dispatch_on_main", _boom)

    resp = instance.dispatch({"op": "__probe__", "params": {}, "target": "active"})

    assert resp["ok"] is False
    assert resp["status"] == "verification_failed"
    assert resp["requested"] == {"new_name": "foo"}
    assert resp["observed"] == {"new_name": "sub_401000"}


def test_dispatch_error_without_operation_failure_has_no_metadata(monkeypatch):
    """A plain (non-OperationFailure) error must not carry the status/
    requested/observed keys at all -- absent, not null, so a client can key
    off `"status" in resp`."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    def _boom(op, params, target):
        raise RuntimeError("Function not found: foo")

    monkeypatch.setattr(instance, "_dispatch_on_main", _boom)

    resp = instance.dispatch({"op": "__probe__", "params": {}, "target": "active"})
    assert resp["ok"] is False
    assert "status" not in resp
    assert "requested" not in resp
    assert "observed" not in resp


@pytest.mark.parametrize("op", ["target_info", "rename_symbol"])
@pytest.mark.parametrize("params", ["not-a-dict", 0])
def test_dispatch_refuses_non_object_params_before_any_handler(monkeypatch, op, params):
    """#773 (the residual half of #91): ``params`` is the one wire field EVERY
    binder indexes into (``params[...]`` / ``params.get(...)``) and the
    lock-escalation probes read just before that, yet only the PAYLOAD's own
    object-ness was validated. So a raw client's non-object ``params`` reached
    the handler as-is and came back as an AttributeError-shaped
    ``internal error``, while a falsy one (``0``/``""``/``[]``/``false``)
    silently coerced to ``{}`` and ran the op against no parameters at all.
    Both must be the same clean ``invalid_request`` the param helpers
    (``_validate_bool``/``_validate_count``) raise, naming the field and the
    type received, and refused BEFORE any op handler runs -- pinned over a read
    op and over a mutation-shaped one, whose refusal the CLI classifies through
    the envelope's ``status``."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    reached = []

    def _handler(op_name, params, target):
        reached.append((op_name, params, target))
        return {"kind": "probe"}

    monkeypatch.setattr(instance, "_dispatch_on_main", _handler)

    resp = instance.dispatch({"op": op, "params": params, "target": "active"})

    assert resp["ok"] is False
    assert resp["status"] == "invalid_request"
    assert resp["error"] == f"params must be a JSON object, got {type(params).__name__}"
    # A clean refusal, not the leaked Python traceback this used to be.
    assert "internal error" not in resp["error"]
    assert reached == []


@pytest.mark.parametrize("op", ["target_info", "rename_symbol"])
def test_dispatch_keeps_absent_and_empty_params_working(monkeypatch, op):
    """The guard refuses only a params that is PRESENT and not an object: the
    optional-params protocol case is untouched. An absent key, an explicit
    ``{}`` and a JSON ``null`` (how an optional field is spelled on the wire,
    and how ``_validate_bool``/``_validate_count`` already read a missing
    param) all still reach the handler as ``{}``."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    reached = []

    def _handler(op_name, params, target):
        reached.append(params)
        return {"kind": "probe"}

    monkeypatch.setattr(instance, "_dispatch_on_main", _handler)

    for request in (
        {"op": op, "target": "active"},
        {"op": op, "params": {}, "target": "active"},
        {"op": op, "params": None, "target": "active"},
    ):
        resp = instance.dispatch(request)
        assert resp["ok"] is True, (request, resp)

    assert reached == [{}, {}, {}]


def test_serialize_error_prefixes_unexpected_exceptions(monkeypatch):
    bridge = _load_bridge(monkeypatch)

    assert bridge._serialize_error(KeyError("offset")) == "internal error: KeyError: 'offset'"
    assert (
        bridge._serialize_error(AttributeError("'NoneType' has no attribute 'name'"))
        == "internal error: AttributeError: 'NoneType' has no attribute 'name'"
    )


def test_load_binary_already_bndb_skips_lookup(monkeypatch, tmp_path):
    bridge, instance, loaded_paths = _setup_load_test(monkeypatch)
    bndb = tmp_path / "foo.so.bndb"
    bndb.write_bytes(b"")

    result = instance._load_binary(str(bndb))

    assert loaded_paths == [str(bndb)]
    assert result["path"] == str(bndb)
    assert result["notes"] == []
    bridge._headless_views.clear()


def test_bridge_handler_rejects_oversized_request(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    monkeypatch.setattr(bridge, "MAX_REQUEST_BYTES", 16)

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.connection = _same_uid_conn()
    handler.rfile = io.BytesIO(b"x" * 64)  # no newline within the cap
    writer = _RecordingWriter()
    handler.wfile = writer

    handler.handle()

    response = json.loads(writer.data.decode("utf-8"))
    assert response["ok"] is False
    assert response["error"] == "request too large"


def test_bridge_handler_allows_request_exactly_at_cap_with_newline(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    line = b'{"op": "noop"      }\n'
    monkeypatch.setattr(bridge, "MAX_REQUEST_BYTES", len(line))

    dispatched = []
    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.connection = _same_uid_conn()
    handler.rfile = io.BytesIO(line)
    handler.server = types.SimpleNamespace(
        bridge=types.SimpleNamespace(
            dispatch=lambda payload: dispatched.append(payload) or {"ok": True, "result": None, "error": None}
        )
    )
    writer = _RecordingWriter()
    handler.wfile = writer

    handler.handle()

    assert dispatched == [{"op": "noop"}]
    assert json.loads(writer.data.decode("utf-8"))["ok"] is True


@pytest.mark.parametrize(
    ("operation", "params"),
    [
        ("load_binary", {"path": "/tmp/foreign.bin"}),
        ("save_database", {"path": "/tmp/foreign.bndb"}),
    ],
)
def test_bridge_handler_rejects_foreign_identity_before_dispatch(
    monkeypatch, operation, params
):
    bridge = _load_bridge(monkeypatch)
    dispatched = []
    expected_identity = {
        "instance_id": "expected",
        "pid": 1234,
        "token": "expected-token",
    }
    line = json.dumps(
        {
            "id": "mutating-request",
            "op": operation,
            "params": params,
            "_bridge_identity": {
                "instance_id": "foreign",
                "pid": 5678,
                "token": "foreign-token",
            },
        }
    ).encode() + b"\n"
    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.connection = _same_uid_conn()
    handler.rfile = io.BytesIO(line)
    handler.server = types.SimpleNamespace(
        bridge=types.SimpleNamespace(
            bridge_identity=expected_identity,
            dispatch=lambda payload: dispatched.append(payload),
        )
    )
    writer = _RecordingWriter()
    handler.wfile = writer

    handler.handle()

    response = json.loads(writer.data.decode("utf-8"))
    assert response["ok"] is False
    assert "bridge identity mismatch" in response["error"]
    assert response["bridge_identity"] == expected_identity
    assert dispatched == []


def test_bridge_handler_rejects_non_dict_json(monkeypatch):
    bridge = _load_bridge(monkeypatch)

    dispatched = []
    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.connection = _same_uid_conn()
    handler.rfile = io.BytesIO(b"[1, 2, 3]\n")
    handler.server = types.SimpleNamespace(
        bridge=types.SimpleNamespace(dispatch=lambda payload: dispatched.append(payload))
    )
    writer = _RecordingWriter()
    handler.wfile = writer

    handler.handle()

    response = json.loads(writer.data.decode("utf-8"))
    assert response["ok"] is False
    assert "JSON object" in response["error"]
    assert dispatched == []


# ---------------------------------------------------------------------------
# TargetManager: _ids_by_object pruning and stable ids across fresh wrappers
# ---------------------------------------------------------------------------


def test_target_manager_does_not_alias_stale_entries_across_refresh(monkeypatch):
    """A stale/unrelated `_ids_by_object` entry must never be aliased onto a
    brand-new view that happens to land in the same dict slot -- each
    newly-seen view still gets its own fresh id, and the unrelated entry is
    pruned since it names no currently open view."""
    bridge = _load_bridge(monkeypatch)
    bv_a = _FakeFileBV("/proj/alpha.bndb", session_id="11")
    _register_views(bridge, bv_a)
    manager = bridge.TargetManager()
    manager.refresh()

    bv_b = _FakeFileBV("/proj/beta.bndb", session_id="22")
    stale = _FakeFileBV("/proj/stale.bndb", session_id="99")
    manager._ids_by_object[stale] = "999"
    _register_views(bridge, bv_a, bv_b)

    targets = manager.refresh()
    by_file = {t["filename"]: t["view_id"] for t in targets}

    # The new view must get a fresh id, not inherit the stale "999".
    assert by_file["/proj/beta.bndb"] != "999"
    assert by_file["/proj/alpha.bndb"] != by_file["/proj/beta.bndb"]
    assert stale not in manager._ids_by_object
    bridge._headless_views.clear()


def test_target_manager_prunes_stale_id_entries_on_refresh(monkeypatch):
    """A view no longer present in the open-view set (closed, or never really
    open) must not keep pinning its stable id -- or the strong reference
    `_ids_by_object` now holds instead of a weakref -- forever (#586)."""
    bridge = _load_bridge(monkeypatch)
    bv_a = _FakeFileBV("/proj/alpha.bndb", session_id="11")
    _register_views(bridge, bv_a)
    manager = bridge.TargetManager()

    stale = _FakeFileBV("/proj/closed.bndb", session_id="77")
    manager._ids_by_object[stale] = "777"

    manager.refresh()  # only bv_a is open; `stale` was never in _headless_views

    assert all(vid != "777" for vid in manager._ids_by_object.values())
    assert len(manager._ids_by_object) == 1
    bridge._headless_views.clear()


# ---------------------------------------------------------------------------
# TargetManager: strong refs survive BN's non-interned GUI wrappers (#586)
# ---------------------------------------------------------------------------


class _NonInterningBV:
    """Models BN's real BinaryView wrapper behavior: ``__eq__``/``__hash__``
    are handle-address based, so two distinct Python objects standing in for
    the same core view compare and hash equal -- but BN does NOT intern a
    wrapper for every open tab, only the scripting console's *current* view
    goes through ``_cache_insert``. A non-focused tab's
    ``getCurrentBinaryView()`` can therefore hand back a BRAND NEW wrapper
    instance on every walk for the very same underlying handle (#586)."""

    def __init__(self, handle: object, filename: str, session_id: str = "0"):
        self.handle = handle
        self.file = types.SimpleNamespace(
            session_id=session_id, filename=filename, modified=False)
        self.view_type = types.SimpleNamespace(name="ELF")

    def __eq__(self, other):
        return isinstance(other, _NonInterningBV) and other.handle is self.handle

    def __hash__(self):
        return hash(self.handle)


def test_target_manager_resolves_view_across_fresh_wrapper_instances(monkeypatch):
    """#586: a TargetManager that stored only a weakref to the transient
    wrapper `_collect_open_views()` handed back saw it die the instant the
    collecting call returned -- `resolve()` then saw None for every GUI tab BN
    was not currently interning, and `view_id` churned on every refresh().
    Model BN's real non-interning behavior by returning a FRESH wrapper object
    per `_collect_open_views()` call for the SAME underlying handle, drop
    every local reference to it, and prove the selector still resolves and the
    view_id stays stable across refreshes."""
    bridge = _load_bridge(monkeypatch)
    manager = bridge.TargetManager()
    handle = object()  # stand-in for the shared core view handle

    def fresh_collect(*, strict: bool = False):
        # The stub answers the COMPLETENESS seam too (#733 F1 review): the
        # dirty-marker prune now runs only on a whole snapshot, so a stub that
        # claimed nothing would leave the prune untested.
        return [_NonInterningBV(handle, "/proj/b.bin", session_id="22")], True

    monkeypatch.setattr(bridge, "_collect_open_views_state", fresh_collect)

    first_targets = manager.refresh()
    assert len(first_targets) == 1
    view_id_1 = first_targets[0]["view_id"]
    # No local reference to the wrapper fresh_collect() returned survives past
    # this point -- exactly the window that killed a weakref-based record.

    view = manager.resolve("b.bin")
    assert view is not None
    assert view.file.filename == "/proj/b.bin"

    second_targets = manager.refresh()
    assert len(second_targets) == 1
    assert second_targets[0]["view_id"] == view_id_1  # stable across refresh()


# ---------------------------------------------------------------------------
# TargetManager.refresh(): prune _dirty_view_ids (#713)
# ---------------------------------------------------------------------------


def test_target_manager_refresh_prunes_dirty_id_of_a_view_the_user_closed(monkeypatch):
    """#713: a GUI tab the USER closes never reaches `forget()` -- that is wired
    only into `bn close` -- so `refresh()` must prune `_dirty_view_ids` against
    the live records or the closed view's stable view_id (and its "unsaved"
    answer) leaks for the process lifetime. The view is handed back as a FRESH
    wrapper per walk, like BN does for any tab the scripting console is not
    interning (#586), so nothing here can pass on object identity."""
    bridge = _load_bridge(monkeypatch)
    manager = bridge.TargetManager()
    handle = object()  # stand-in for the shared core view handle
    open_files = ["/proj/alpha.bndb"]

    def fresh_collect(*, strict: bool = False):
        return [
            _NonInterningBV(handle, filename, session_id="11")
            for filename in open_files
        ], True

    monkeypatch.setattr(bridge, "_collect_open_views_state", fresh_collect)

    view_id = manager.refresh()[0]["view_id"]
    manager.mark_dirty(_NonInterningBV(handle, "/proj/alpha.bndb", session_id="11"))
    assert manager._dirty_view_ids == {view_id}

    # The user closes the tab: it leaves the open set WITHOUT `_close_binary`,
    # so `forget()` never fires for it.
    open_files.clear()

    assert manager.refresh() == []
    assert manager._dirty_view_ids == set()


def test_target_manager_refresh_keeps_dirty_marker_for_a_still_open_view(monkeypatch):
    """The #606 contract the prune must not break: a view that is STILL open and
    still unsaved keeps its dirty marker across any number of `refresh()` calls
    (#713), and `is_dirty` keeps answering True for every fresh wrapper of that
    core view."""
    bridge = _load_bridge(monkeypatch)
    manager = bridge.TargetManager()
    handle = object()

    def fresh_collect(*, strict: bool = False):
        return [_NonInterningBV(handle, "/proj/alpha.bndb", session_id="11")], True

    monkeypatch.setattr(bridge, "_collect_open_views_state", fresh_collect)

    view_id = manager.refresh()[0]["view_id"]
    manager.mark_dirty(_NonInterningBV(handle, "/proj/alpha.bndb", session_id="11"))

    for _ in range(3):
        targets = manager.refresh()
        assert targets[0]["view_id"] == view_id
        assert manager._dirty_view_ids == {view_id}
        assert (
            manager.is_dirty(_NonInterningBV(handle, "/proj/alpha.bndb", session_id="11"))
            is True
        )


def test_a_lossy_enumeration_does_not_erase_the_unsaved_ledger(monkeypatch):
    """A READ must not destroy the state it reports on (#733 F1 review).

    The view walk swallows a per-tab UI failure and reports whatever it could
    see, and the #713 prune intersected the dirty ledger with THAT snapshot --
    so a UI hiccup during a `session list` dropped the marker of a tab nobody
    closed, permanently: nothing re-marks it, so the answer stayed a confident
    `unsaved: false` after the UI recovered. Pruning now requires a complete
    snapshot; retaining a marker one refresh too long is the recoverable
    direction.
    """
    bridge = _load_bridge(monkeypatch)
    manager = bridge.TargetManager()
    handle = object()
    state = {"visible": True, "complete": True}

    def fresh_collect(*, strict: bool = False):
        views = ([_NonInterningBV(handle, "/proj/alpha.bndb", session_id="11")]
                 if state["visible"] else [])
        return views, state["complete"]

    monkeypatch.setattr(bridge, "_collect_open_views_state", fresh_collect)

    view_id = manager.refresh()[0]["view_id"]
    manager.mark_dirty(_NonInterningBV(handle, "/proj/alpha.bndb", session_id="11"))
    assert manager.refresh()[0]["unsaved"] is True

    # The UI query raises: the still-open tab is invisible and the snapshot
    # says so. No rows to report -- and no prune.
    state.update(visible=False, complete=False)
    assert manager.refresh() == []
    assert manager._dirty_view_ids == {view_id}

    # Recovered: the same view is visible again and still reports unsaved.
    state.update(visible=True, complete=True)
    recovered = manager.refresh()
    assert recovered[0]["view_id"] == view_id
    assert recovered[0]["unsaved"] is True

    # And the prune still works on a COMPLETE snapshot: the tab really closes.
    state.update(visible=False, complete=True)
    assert manager.refresh() == []
    assert manager._dirty_view_ids == set()


def test_target_manager_refresh_does_not_let_a_stale_dirty_id_mark_a_later_view(monkeypatch):
    """#713: the marker must not outlive its view. If a later view is assigned
    the stable id the user-closed tab leaked, that view must not be born dirty.
    The id counter is monotonic today, so the reuse the issue names is forced
    here rather than waited for -- the guarantee under test is that no path may
    resurrect a dead view's marker, whatever hands the id out."""
    bridge = _load_bridge(monkeypatch)
    manager = bridge.TargetManager()
    handle = object()
    open_files = ["/proj/alpha.bndb"]

    def fresh_collect(*, strict: bool = False):
        return [
            _NonInterningBV(handle, filename, session_id="11")
            for filename in open_files
        ], True

    monkeypatch.setattr(bridge, "_collect_open_views_state", fresh_collect)

    leaked = manager.refresh()[0]["view_id"]
    manager.mark_dirty(_NonInterningBV(handle, "/proj/alpha.bndb", session_id="11"))

    open_files.clear()  # user closes the tab; forget() never fires
    manager.refresh()

    manager._next_id = int(leaked)  # hand the leaked id to a different view
    open_files.append("/proj/beta.bndb")

    targets = manager.refresh()

    assert targets[0]["view_id"] == leaked
    assert (
        manager.is_dirty(_NonInterningBV(handle, "/proj/beta.bndb", session_id="11"))
        is False
    )
    assert manager._dirty_view_ids == set()


# ---------------------------------------------------------------------------
# Registry write atomicity
# ---------------------------------------------------------------------------


def test_write_registry_is_atomic_and_leaves_no_temp_files(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    instance.registry_path = tmp_path / "registry.json"

    instance._write_registry()

    data = json.loads(instance.registry_path.read_text(encoding="utf-8"))
    assert data["socket_path"] == str(instance.socket_path)
    assert data["plugin_name"]
    assert data["capabilities"]["refresh_target_gate"] is True
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".tmp-")]
    assert leftovers == []


# ---------------------------------------------------------------------------
# start(): never displace a live socket
# ---------------------------------------------------------------------------


def test_start_refuses_to_displace_live_socket(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    sock_path = tmp_path / "bridge.sock"

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)
    instance.socket_path = sock_path
    try:
        with pytest.raises(RuntimeError, match="Refusing to displace") as raised:
            instance.start()
        # The refusal names WHICH evidence refused: this one is bound AND
        # accepting, which is distinct from bound-but-not-yet-listening and from
        # an unprovable answer, and each keeps the file for a different reason.
        assert "already serving" in str(raised.value), raised.value
        # The live socket file must still be there for its owner.
        assert sock_path.exists()
    finally:
        server.close()


def test_socket_is_live_false_for_stale_socket_file(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    sock_path = tmp_path / "stale.sock"

    # Bind then close: the filesystem entry remains but nothing is listening.
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.close()
    instance.socket_path = sock_path

    assert sock_path.exists()
    assert instance._socket_is_live() is False


def test_save_database_succeeds_when_file_is_written(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _SaveBV(str(tmp_path / "x.bin"), result=True, write=True)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)

    out = tmp_path / "x.bndb"
    result = instance._save_database(None, str(out))

    assert result["ok"] is True and result["saved"] is True  # #364: top-level ok
    assert result["path"] == str(out.resolve())
    assert out.exists()
    assert bv.created_with == str(out.resolve())


def test_save_database_fails_when_create_database_returns_false(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    # Unwritable-dir style failure: BN returns False and writes nothing.
    bv = _SaveBV(str(tmp_path / "x.bin"), result=False, write=False)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)

    out = tmp_path / "x.bndb"
    with pytest.raises(RuntimeError, match="no file was written"):
        instance._save_database(None, str(out))
    assert not out.exists()


def test_save_database_fails_when_file_missing_despite_truthy_return(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    # BN claims success but no file lands on disk -> still a hard failure.
    bv = _SaveBV(str(tmp_path / "x.bin"), result=True, write=False)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)

    out = tmp_path / "x.bndb"
    with pytest.raises(RuntimeError, match="no file was written"):
        instance._save_database(None, str(out))


def test_save_database_errors_before_calling_bn_when_parent_dir_missing(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _SaveBV(str(tmp_path / "x.bin"))
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)

    missing = tmp_path / "nope" / "x.bndb"
    with pytest.raises(RuntimeError, match="directory does not exist"):
        instance._save_database(None, str(missing))
    # Fails fast: create_database is never attempted.
    assert bv.created_with is None


def test_list_ops_return_paged_envelope_with_true_total(monkeypatch):
    # #122: strings/imports/sections return the same {items, total, offset,
    # limit, returned, has_more} envelope as function list, so a truncating
    # limit still reports the honest total + remainder instead of a bare slice.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    strings = [_FakeStringRef(0x1000 + i * 0x10, 8, f"tok_{i:03d}") for i in range(5)]
    secs = {f".s{i}": _FakeSection(f".s{i}", 0x2000 + i * 0x100, 0x2080 + i * 0x100)
            for i in range(5)}
    syms = []
    for i in range(5):
        s = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x4000 + i, f"imp{i}")
        s.short_name = f"imp{i}"
        s.namespace = "lib"
        syms.append(s)
    bv = _FakeBV(strings=strings, sections=secs, symbols=syms)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    # #275: the canonical envelope now carries a `kind` discriminator too.
    envelope_keys = {"kind", "items", "total", "offset", "limit", "returned", "has_more"}
    # #795: `strings` carries keys beyond the shared envelope -- `filtered`,
    # the count of candidates the active filter chain dropped, so the denominator
    # is readable without a second unfiltered invocation, and (M-12) the
    # `noise_strings` / `noise_sections` disclosure of the code / linker-metadata
    # tier the ranking lists last plus the `data_sections` it drew on. They ride
    # the strings envelope alone (imports reports its exclusions under its own
    # key), so they are added to the expected set HERE rather than to the shared
    # one above.
    strings_envelope_keys = envelope_keys | {"filtered", "noise_strings", "noise_sections",
                                             "data_sections"}

    # A limit that truncates: 2 of 5 come back, but the total stays honest.
    strings_page = instance._strings(None, query=None, offset=0, limit=2)
    assert set(strings_page) == strings_envelope_keys
    assert strings_page["filtered"] == 0          # nothing filtered this run
    assert strings_page["kind"] == "strings"
    assert strings_page["total"] == 5
    assert strings_page["returned"] == 2
    assert len(strings_page["items"]) == 2
    assert strings_page["has_more"] is True

    imports_page = instance._imports(None, offset=0, limit=2)
    assert set(imports_page) == envelope_keys
    assert imports_page["kind"] == "imports"
    assert imports_page["total"] == 5 and imports_page["returned"] == 2
    assert imports_page["has_more"] is True

    sections_page = instance._sections(None, offset=0, limit=2)
    # sections carries the standard envelope PLUS its always-present W+X verdict
    # (#461) and, when segment perms exist, the W+X count/items (#453).
    assert envelope_keys <= set(sections_page)
    assert set(sections_page) - envelope_keys <= {
        "wx_verdict", "writable_executable_count", "writable_executable_items"}
    assert sections_page["wx_verdict"] in (
        "unknown_insufficient_metadata", "no_wx_sections_observed", "wx_sections_present")
    assert sections_page["kind"] == "sections"
    assert sections_page["total"] == 5 and sections_page["returned"] == 2
    assert sections_page["has_more"] is True

    # The last page (offset past the truncation point) reports no remainder.
    tail = instance._strings(None, query=None, offset=4, limit=2)
    assert tail["total"] == 5 and tail["returned"] == 1 and tail["has_more"] is False

    # limit=None means "no limit": every item, has_more False.
    everything = instance._strings(None, query=None, offset=0, limit=None)
    assert everything["returned"] == 5 and everything["has_more"] is False


def test_py_exec_reports_script_error_with_type_prefix(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    # A NameError used to be tagged "internal error: NameError:" while a raised
    # ValueError surfaced as a bare message. Both now read "TypeName: message".
    with pytest.raises(RuntimeError, match=r"^NameError: name 'missing' is not defined$"):
        instance._py_exec("active", "missing")
    with pytest.raises(RuntimeError, match=r"^ValueError: boom$"):
        instance._py_exec("active", "raise ValueError('boom')")


def test_py_exec_systemexit_reported_not_worker_fault(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    # SystemExit / sys.exit() are BaseException, not Exception, so they used to
    # slip the `except Exception` guard and unwind the worker thread -- the
    # client then saw a misleading "empty response / worker faulted" instead of
    # the real cause. They must be caught and reported as a clean, named error
    # that the instance survives. See issue #387.
    with pytest.raises(RuntimeError, match=r"SystemExit.*0"):
        instance._py_exec("active", "raise SystemExit(0)")
    with pytest.raises(RuntimeError, match=r"SystemExit.*3"):
        instance._py_exec("active", "import sys; sys.exit(3)")

    # The instance is still usable afterwards (the worker was protected).
    ok = instance._py_exec("active", "result = 1 + 1")
    assert ok["result"] == 2


def test_load_binary_corrupt_file_raises_clean_error(monkeypatch, tmp_path):
    bridge, instance, _ = _setup_load_test(monkeypatch)
    raw = tmp_path / "broken.bndb"
    raw.write_bytes(b"not a real database")

    def boom(path, update_analysis=True):
        raise Exception("Unable to create new BinaryView")

    sys.modules["binaryninja"].load = boom

    # A corrupt/truncated file used to escape as "internal error: Exception: ...".
    with pytest.raises(RuntimeError, match="may be corrupt"):
        instance._load_binary(str(raw))
    bridge._headless_views.clear()


def test_save_database_falls_back_to_writable_cache(monkeypatch, tmp_path):
    """A default-path save whose directory is unwritable (read-only firmware
    mount) falls back to a writable cache dir instead of losing annotations;
    an EXPLICIT --path failure stays a hard error (#214)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")

    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    ro_file = str(ro_dir / "firmware.bin")
    ro_bndb = ro_file + ".bndb"
    created: list[str] = []

    class _SaveBV:
        class file:
            filename = ro_file

        def create_database(self, dest):
            if str(dest) == ro_bndb:
                return False                       # simulate an unwritable default dir
            from pathlib import Path as _P
            _P(dest).parent.mkdir(parents=True, exist_ok=True)
            _P(dest).write_bytes(b"BNDB")
            created.append(str(dest))
            return True

    bv = _SaveBV()
    monkeypatch.setattr(instance.targets, "resolve", lambda sel: bv)
    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)

    result = instance._save_database(None)
    assert result["saved"] is True
    assert result["fallback"] is True
    assert result["requested_path"] == ro_bndb
    assert "cache" in result["path"] and result["path"].endswith(".bndb")
    assert created == [result["path"]]

    # explicit --path failure must NOT silently relocate
    with pytest.raises(RuntimeError, match="no file was written"):
        instance._save_database(None, path=ro_bndb)


def test_save_fallback_never_overwrites_a_cache_entry_this_target_did_not_load(
        monkeypatch, tmp_path):
    """#956 review: a raw-opened target (`--quick` skips the cache entry,
    `--no-bndb` ignores it) on a read-only mount fell back to the very cache
    file another run had saved for these bytes and replaced it silently. The
    fallback now refuses a foreign entry, while the target's own repeat saves
    into an entry it wrote keep working."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    ro_file = str(ro_dir / "widgetd")

    class _SaveBV:
        def __init__(self):
            self.file = types.SimpleNamespace(filename=ro_file)
            self.writes: list[str] = []

        def create_database(self, dest):
            if str(dest) == ro_file + ".bndb":
                return False                       # the read-only mount
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(b"this run")
            self.writes.append(str(dest))
            return True

    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)
    cache_entry = bridge._cache_bndb_path(ro_file)

    # Another run's saved analysis already sits at the fallback name.
    cache_entry.parent.mkdir(parents=True)
    cache_entry.write_bytes(b"another run")
    foreign = _SaveBV()
    monkeypatch.setattr(instance.targets, "resolve", lambda sel: foreign)
    with pytest.raises(bridge.OperationFailure) as refused:
        instance._save_database(None)
    assert refused.value.status == "invalid_request"
    assert refused.value.observed["written"] is False
    assert str(cache_entry) in str(refused.value)
    assert cache_entry.read_bytes() == b"another run"
    assert foreign.writes == []

    # A target whose first save CREATED the entry may keep saving into it.
    cache_entry.unlink()
    own = _SaveBV()
    instance.targets._ids_by_object[own] = "1"    # a published, tracked target
    monkeypatch.setattr(instance.targets, "refresh", lambda: [])  # keep it tracked
    monkeypatch.setattr(instance.targets, "resolve", lambda sel: own)
    first = instance._save_database(None)
    second = instance._save_database(None)
    assert first["path"] == second["path"] == str(cache_entry)
    assert own.writes == [str(cache_entry)] * 2


def test_bridge_handler_serialization_failure_returns_clean_error(monkeypatch):
    """A response that fails to serialize -- the 'dictionary changed size during
    iteration' race when a response aliases a live mapping mutated by a concurrent
    read (serialization runs OUTSIDE the dispatch lock and its try/except) -- must
    return a clean {ok: false} error to the client, NOT escape handle() and
    silently kill the handler thread with no response at all (#250)."""
    bridge = _load_bridge(monkeypatch)
    errors = []
    monkeypatch.setattr(bridge.bn, "log_error", lambda message: errors.append(message))

    class _Unserializable:
        # default=str is json's fallback for non-native types; a __str__ that
        # always raises deterministically reproduces a mid-encode failure.
        def __str__(self):
            raise RuntimeError("dictionary changed size during iteration")

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.connection = _same_uid_conn()
    handler.rfile = io.BytesIO(b'{"op": "decompile", "id": "req-9"}\n')
    handler.server = types.SimpleNamespace(
        bridge=types.SimpleNamespace(
            dispatch=lambda payload: {"ok": True, "result": _Unserializable(), "error": None}))
    writer = _RecordingWriter()
    handler.wfile = writer

    handler.handle()  # must NOT raise

    response = json.loads(writer.data.decode("utf-8"))
    assert response["ok"] is False
    assert "serializ" in response["error"].lower()
    assert errors, "the serialization failure should be logged for operators"


def test_bridge_handler_retries_transient_serialization_race(monkeypatch):
    """The dict-size race is transient: by the time a retry runs, the concurrent
    mutation has usually completed. A single re-encode preserves the REAL response
    instead of degrading every racy read to an error (#250)."""
    bridge = _load_bridge(monkeypatch)

    class _FlakyValue:
        calls = 0

        def __str__(self):
            type(self).calls += 1
            if type(self).calls == 1:
                raise RuntimeError("dictionary changed size during iteration")
            return "recovered"

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.connection = _same_uid_conn()
    handler.rfile = io.BytesIO(b'{"op": "decompile", "id": "req-9"}\n')
    handler.server = types.SimpleNamespace(
        bridge=types.SimpleNamespace(
            dispatch=lambda payload: {"ok": True, "result": _FlakyValue(), "error": None}))
    writer = _RecordingWriter()
    handler.wfile = writer

    handler.handle()

    response = json.loads(writer.data.decode("utf-8"))
    assert response["ok"] is True
    assert response["result"] == "recovered"


def test_bridge_handler_serialization_fallback_survives_logging_failure(monkeypatch):
    """Even if logging the serialization failure itself raises, handle() must still
    write a clean error and never let the handler thread die silently -- the
    fallback path must not reintroduce the exact silent-death it eliminates (#250)."""
    bridge = _load_bridge(monkeypatch)

    def _boom(*a, **k):
        raise RuntimeError("log sink down")

    monkeypatch.setattr(bridge.bn, "log_error", _boom)

    class _Unserializable:
        def __str__(self):
            raise RuntimeError("dictionary changed size during iteration")

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.connection = _same_uid_conn()
    handler.rfile = io.BytesIO(b'{"op": "decompile", "id": "req-9"}\n')
    handler.server = types.SimpleNamespace(
        bridge=types.SimpleNamespace(
            dispatch=lambda payload: {"ok": True, "result": _Unserializable(), "error": None}))
    writer = _RecordingWriter()
    handler.wfile = writer

    handler.handle()  # must NOT raise even though log_error raises

    response = json.loads(writer.data.decode("utf-8"))
    assert response["ok"] is False
    assert "serializ" in response["error"].lower()


class _InflightProbeWriter:
    """Records the bridge's _inflight count at the moment the response is written,
    so a test can prove the request is still counted DURING transmit."""

    def __init__(self, inst):
        self._inst = inst
        self.inflight_at_write = None
        self.data = b""

    def write(self, data):
        if self.inflight_at_write is None:
            self.inflight_at_write = self._inst._inflight
        self.data += data

    def flush(self):
        pass


def test_bridge_handler_invalid_request_is_counted_during_its_write(monkeypatch):
    """#637 re-review: a malformed request (no valid dict payload, so no dispatch)
    must STILL be counted in-flight through its error-response write and reset the
    idle clock -- otherwise the reaper can latch shutdown mid-error-response, and a
    client streaming invalid requests looks idle. Proven by reading _inflight from
    inside the write."""
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge()
    inst._last_activity = 0.0

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.rfile = io.BytesIO(b"not json at all\n")  # never becomes a dict -> no dispatch
    handler.server = types.SimpleNamespace(bridge=inst)
    inst._server = handler.server
    handler.wfile = _InflightProbeWriter(inst)
    handler.connection = _same_uid_conn()  # satisfy #612 peercred gate

    handler.handle()

    assert handler.wfile.inflight_at_write == 1, "invalid request not counted during its write"
    assert inst._inflight == 0                      # balanced afterward
    assert inst._last_activity > 0.0                # invalid traffic still counts as activity
    resp = json.loads(handler.wfile.data.decode("utf-8"))
    assert resp["ok"] is False


def test_bridge_handler_counts_request_inflight_until_response_written(monkeypatch):
    """#637 review (F2): the idle reaper's in-flight counter must stay raised across
    dispatch AND response encode/write, and the idle clock is stamped only after the
    write -- so a bridge is never counted idle while a response is still going out."""
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge()
    seen: dict[str, int] = {}

    def fake_dispatch(payload):
        seen["inflight_during"] = inst._inflight
        return {"ok": True, "result": None, "error": None}

    inst.dispatch = fake_dispatch
    inst._last_activity = 0.0

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.rfile = io.BytesIO(
        json.dumps(
            {"op": "noop", "id": "r1", "_bridge_identity": inst.bridge_identity}
        ).encode("utf-8")
        + b"\n"
    )
    handler.server = types.SimpleNamespace(bridge=inst)
    inst._server = handler.server
    handler.wfile = _RecordingWriter()
    handler.connection = _same_uid_conn()  # satisfy #612 peercred gate

    handler.handle()

    assert seen["inflight_during"] == 1       # counted during dispatch
    assert inst._inflight == 0                 # released after the response
    assert inst._last_activity > 0.0           # stamped only after the write
    assert json.loads(handler.wfile.data.decode("utf-8"))["ok"] is True


def test_bridge_response_echoes_the_request_id(monkeypatch):
    """#825 item 2: the request's `id` was threaded to `_encode_response` for
    cancel tracking but never emitted, so a client could not correlate a
    response with its request from the body alone."""
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge()
    inst.dispatch = lambda payload: {"ok": True, "result": None, "error": None}

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.rfile = io.BytesIO(
        json.dumps(
            {"op": "noop", "id": "req-7f3a", "_bridge_identity": inst.bridge_identity}
        ).encode("utf-8")
        + b"\n"
    )
    handler.server = types.SimpleNamespace(bridge=inst)
    inst._server = handler.server
    handler.wfile = _RecordingWriter()
    handler.connection = _same_uid_conn()  # satisfy #612 peercred gate

    handler.handle()

    assert json.loads(handler.wfile.data.decode("utf-8"))["id"] == "req-7f3a"


def test_bridge_response_omits_id_when_the_request_had_none(monkeypatch):
    """Must-not-fire twin for #825 item 2: the echo is additive. A request with
    no `id` must not grow a null one -- a client checking `"id" in response`
    would otherwise see it on every reply."""
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge()
    inst.dispatch = lambda payload: {"ok": True, "result": None, "error": None}

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.rfile = io.BytesIO(
        json.dumps({"op": "noop", "_bridge_identity": inst.bridge_identity}).encode(
            "utf-8"
        )
        + b"\n"
    )  # NO id
    handler.server = types.SimpleNamespace(bridge=inst)
    inst._server = handler.server
    handler.wfile = _RecordingWriter()
    handler.connection = _same_uid_conn()  # satisfy #612 peercred gate

    handler.handle()

    assert "id" not in json.loads(handler.wfile.data.decode("utf-8"))


def test_bridge_handler_counts_inflight_for_idless_request(monkeypatch):
    """#637 review (F3): a request without an `id` is still tracked -- the reaper's
    counter is server-generated, independent of the client's (cancellation) id -- so
    a raw client's id-less load can't be reaped mid-analysis."""
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge()
    seen: dict[str, int] = {}

    def fake_dispatch(payload):
        seen["inflight_during"] = inst._inflight
        return {"ok": True, "result": None, "error": None}

    inst.dispatch = fake_dispatch

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.rfile = io.BytesIO(
        json.dumps({"op": "noop", "_bridge_identity": inst.bridge_identity}).encode(
            "utf-8"
        )
        + b"\n"
    )  # NO id
    handler.server = types.SimpleNamespace(bridge=inst)
    inst._server = handler.server
    handler.wfile = _RecordingWriter()
    handler.connection = _same_uid_conn()  # satisfy #612 peercred gate

    handler.handle()

    assert seen["inflight_during"] == 1
    assert inst._inflight == 0


def test_bridge_handler_refuses_request_when_shutting_down(monkeypatch):
    """#637 review (F1): once the idle reaper has latched shutdown, a request that
    arrives in the gap is refused admission rather than dispatched into a dying
    process -- and the client gets a clean error, not a dropped connection."""
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge()
    inst._shutting_down = True
    called: list = []

    inst.dispatch = lambda payload: called.append(payload) or {"ok": True, "result": None, "error": None}

    handler = bridge.BridgeHandler.__new__(bridge.BridgeHandler)
    handler.rfile = io.BytesIO(b'{"op": "noop", "id": "r1"}\n')
    handler.server = types.SimpleNamespace(bridge=inst)
    inst._server = handler.server
    handler.wfile = _RecordingWriter()
    handler.connection = _same_uid_conn()  # satisfy #612 peercred gate

    handler.handle()

    assert called == []            # dispatch was NOT run
    assert inst._inflight == 0     # nothing admitted
    resp = json.loads(handler.wfile.data.decode("utf-8"))
    assert resp["ok"] is False
    assert "shutting down" in resp["error"].lower()


def test_save_path_failure_restores_target_identity(monkeypatch, tmp_path):
    """#256 review: if create_database re-homes the live view and THEN the
    explicit --path save fails, the original filename must still be restored --
    otherwise a failed save silently strands the selector at a path that was
    never written."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    orig = str(tmp_path / "origbin")
    bv = _RehomingFailSaveBV(orig)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)

    out = tmp_path / "copy.bndb"
    with pytest.raises(RuntimeError, match="no file was written"):
        instance._save_database("origbin", str(out))
    assert bv.file.filename == orig  # identity restored despite the failure

def test_save_path_preserves_target_identity(monkeypatch, tmp_path):
    """An explicit `save --path` writes a COPY; it must NOT re-home the live target.
    BN's create_database rebinds bv.file.filename to the new .bndb -- the basis for
    selector resolution -- so the original selector (and `bn close <name>`) would
    stop resolving. The fix restores the original filename after an explicit --path
    save, so the copy is written but the live target keeps its identity (#256)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    orig = str(tmp_path / "origbin")
    bv = _RehomingSaveBV(orig)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)

    out = tmp_path / "copy.bndb"
    result = instance._save_database("origbin", str(out))

    # #364: top-level ok; #1036 item 5: and it says it is an export, and where
    # the target itself still saves and restarts from.
    assert result == {"ok": True, "saved": True, "path": str(out.resolve()),
                      "export": True, "default_save_path": orig + ".bndb",
                      "default_cache_fallback": str(bridge._cache_bndb_path(orig)),
                      "default_cache_fallback_refused": False,
                      "restart_path": orig, "restart_path_is_database": False,
                      "backing_database": None, "unsaved": False}
    assert out.exists()
    assert bv.created_with == str(out.resolve())   # the copy WAS written
    assert bv.file.filename == orig                # ...but identity is preserved

def test_save_path_restore_failure_reports_degraded_not_clean_success(monkeypatch, tmp_path):
    """#256 review: if the post-save restore of the original filename FAILS, the
    save did land on disk but the live view is still re-homed to the copy. That
    must surface as a degraded result (rehomed=True), not a clean success that
    hides the lost identity."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    orig = str(tmp_path / "origbin")
    bv = _RestoreFailSaveBV(orig)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)

    out = tmp_path / "copy.bndb"
    result = instance._save_database("origbin", str(out))

    assert result["saved"] is True
    assert result.get("rehomed") is True
    assert out.exists()
    assert bv.file.filename == str(out.resolve())  # still re-homed (restore failed)


def test_save_default_preserves_target_identity(monkeypatch, tmp_path):
    """#285: a DEFAULT save writes <binary>.bndb, but BN's create_database re-homes
    the live view to it -- which rekeys the -t <basename> selector (derived live
    from bv.file.filename). A save must not change the selector a caller is using,
    so the original filename is restored afterward (same shape as #256's --path)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    orig = str(tmp_path / "libfoo.so")
    Path(orig).write_text("elf")
    bv = _RehomingSaveBV(orig)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)

    result = instance._save_database(None)               # default save (no --path)

    assert result == {"ok": True, "saved": True, "path": orig + ".bndb"}  # #364: top-level ok
    assert bv.created_with == orig + ".bndb"             # the .bndb WAS written
    assert bv.file.filename == orig                       # ...selector identity preserved


def test_save_ro_fallback_preserves_target_identity(monkeypatch, tmp_path):
    """#285: the RO->cache fallback re-homes the live view to the cache copy, which
    rekeys the -t <basename> selector to <basename>.<hash>.bndb. The fallback is a
    copy (the RO original is intact), so the original filename is restored after the
    cache write -- the basename selector keeps resolving."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(bridge, "cache_home", lambda: tmp_path / "cache")
    orig = str(tmp_path / "ro" / "libfoo.so")
    Path(orig).parent.mkdir()
    Path(orig).write_text("elf")
    ro_bndb = orig + ".bndb"

    class _RoFallbackRehomeBV:
        def __init__(self):
            self.file = types.SimpleNamespace(filename=orig)
            self.created_with = None

        def create_database(self, out):
            if str(out) == ro_bndb:
                return False                              # RO default dir: write fails
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text("bndb")
            self.file.filename = str(out)                # cache write re-homes the view
            self.created_with = str(out)
            return True

    bv = _RoFallbackRehomeBV()
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)

    result = instance._save_database(None)

    assert result["saved"] is True
    assert result["fallback"] is True
    assert "cache" in result["path"] and result["path"].endswith(".bndb")
    assert bv.file.filename == orig                       # identity preserved across the rehome


def test_save_default_restore_failure_reports_degraded(monkeypatch, tmp_path):
    """If the post-default-save restore of the original filename fails, surface a
    degraded (rehomed) result rather than a clean success that hides the rekey."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    orig = str(tmp_path / "libfoo.so")
    Path(orig).write_text("elf")
    bv = _RestoreFailSaveBV(orig)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(instance.targets, "clear_dirty", lambda b: None)

    result = instance._save_database(None)

    assert result["saved"] is True
    assert result.get("rehomed") is True


def test_write_registry_records_open_binaries(monkeypatch, tmp_path):
    # #80: the registry carries the instance's open binaries (sorted, deduped,
    # blanks dropped) so listing them needs no target-list round-trip.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    instance.registry_path = tmp_path / "inst.json"
    instance.socket_path = tmp_path / "inst.sock"
    instance.instance_id = "abc123"
    monkeypatch.setattr(instance.targets, "refresh", lambda: [
        {"filename": "/fw/lib64/libfoo.so"},
        {"filename": "/fw/bin/daemon"},
        {"filename": "/fw/lib64/libfoo.so"},   # dup
        {"filename": ""},                        # blank -> dropped
    ])
    instance._write_registry()
    payload = json.loads((tmp_path / "inst.json").read_text())
    assert payload["binaries"] == ["/fw/bin/daemon", "/fw/lib64/libfoo.so"]


def test_write_registry_binaries_best_effort_on_refresh_error(monkeypatch, tmp_path):
    # A registry write must never fail because target enumeration raised.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    instance.registry_path = tmp_path / "inst.json"
    instance.socket_path = tmp_path / "inst.sock"
    instance.instance_id = "abc123"
    def boom():
        raise RuntimeError("enumeration failed")
    monkeypatch.setattr(instance.targets, "refresh", boom)
    instance._write_registry()   # must not raise
    payload = json.loads((tmp_path / "inst.json").read_text())
    assert payload["binaries"] == []   # degrades to empty, registry still written


def test_project_association_is_private_canonical_and_deduplicated(
    monkeypatch, tmp_path
):
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge(instance_id="zz99")
    inst.registry_path = tmp_path / "cache" / "zz99.json"
    inst.socket_path = tmp_path / "cache" / "zz99.sock"

    project = tmp_path / "project"
    subdir = project / "src" / "deep"
    (project / ".git").mkdir(parents=True)
    subdir.mkdir(parents=True)

    result = inst._associate_project_roots([str(subdir), str(project)])

    assert result["associated"] == [str(project)]
    payload = json.loads(inst.registry_path.read_text(encoding="utf-8"))
    assert payload["project_roots"] == [str(project)]
    assert not list(project.glob(".bn-*"))
    assert not (project / ".git" / "info" / "exclude").exists()


def test_project_association_skips_missing_directory(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge(instance_id="gone1")
    inst.registry_path = tmp_path / "cache" / "gone1.json"
    inst.socket_path = tmp_path / "cache" / "gone1.sock"
    missing = tmp_path / "missing"

    result = inst._associate_project_roots([str(missing)])

    assert result["associated"] == []
    assert result["skipped"] == [
        {"path": str(missing), "reason": "project directory does not exist"}
    ]
    assert not inst.registry_path.exists()


def test_project_association_rejects_malformed_roots(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    inst = bridge.BinaryNinjaBridge(instance_id="bad1")

    with pytest.raises(RuntimeError, match="list of strings"):
        inst._associate_project_roots("not-a-list")


def test_lens_read_ops_are_read_locked_and_py_exec_stays_write_locked(monkeypatch):
    # The three py_exec programs bn-lens ran (CFG, data window, data symbols)
    # are promoted to first-class READ ops precisely so they stop taking the
    # exclusive writer lock; py_exec itself must remain write-locked because
    # arbitrary python can mutate the view.
    bridge = _load_bridge(monkeypatch)
    for op_name in ("cfg", "data_vars", "data_symbols"):
        assert op_name in bridge.READ_LOCKED_OPS
        assert op_name not in bridge.WRITE_LOCKED_OPS
    assert "py_exec" in bridge.WRITE_LOCKED_OPS


def test_dispatch_routes_lens_read_ops(monkeypatch):
    # End-to-end binder wiring: each promoted op is reachable through dispatch,
    # not just as an instance method.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fn = _FakeFunction(0x401000, "handle_request", "int32_t handle_request()")
    fn.basic_blocks = [_FakeCFGBlock(0x401000, lines=[_FakeCFGLine(0x401000, "ret")])]
    fake_bn = sys.modules["binaryninja"]
    bv = _FakeBV(
        functions=[fn],
        data_vars={0x2000: _FakeDataVariable(0x2000, _FakeType("int32_t", width=4))},
        symbols=[fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2000, "g_counter")],
        memory={0x2000: b"\x07\x00\x00\x00"},
        arch=_FakeArch(name="x86", address_size=4),
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    cfg = instance._dispatch_on_main("cfg", {"identifier": "handle_request", "view": "asm"}, None)
    assert cfg["blocks"][0]["start"] == "0x401000"

    window = instance._dispatch_on_main("data_vars", {"start": "0x2000", "end": "0x2100"}, None)
    assert [r["address"] for r in window["items"]] == ["0x2000"]

    syms = instance._dispatch_on_main("data_symbols", {}, None)
    assert syms["items"] == [{"a": "0x2000", "n": "g_counter"}]


def _gui_with_focused_tab(monkeypatch, bridge, focused, *others):
    """Install a fake binaryninjaui that reports *focused* as the active tab's
    view and every view as an open tab. Mirrors a multi-tab GUI bridge: the
    resolver's focused-tab convenience (`_default_view`) returns *focused* even
    though several targets are open. The views are deliberately NOT placed in
    _headless_views so only the GUI walk sees them, exactly as GUI-opened tabs."""

    class _Frame:
        def __init__(self, view):
            self._view = view

        def getCurrentBinaryView(self):
            return self._view

    views = [focused, *others]

    class _Context:
        def getCurrentViewFrame(self):
            return _Frame(focused)

        def getTabs(self):
            return [f"tab-{i}" for i in range(len(views))]

        def getViewFrameForTab(self, tab):
            return _Frame(views[int(tab.split("-")[1])])

        def getViewForTab(self, tab):
            return None

    context = _Context()
    fake_ui = types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=lambda: [context],
            activeContext=lambda: context,
        )
    )
    monkeypatch.setattr(bridge, "ui", fake_ui)
    bridge._headless_views.clear()
    return fake_ui


@pytest.mark.parametrize("target", [None, "active", "", "  "])
def test_close_binary_bare_request_refuses_under_multiple_gui_tabs_despite_focus(monkeypatch, tmp_path, target):
    # #664 round 2 (B1): on a MULTI-TAB GUI bridge the generic resolver's
    # None/""/"active" branch returns the FOCUSED tab with no count check (the
    # `bn save` focused-tab convenience). A destructive close must not inherit
    # that: a bare/ambiguous close_binary under >1 open targets REFUSES, focus
    # notwithstanding. This runs WITH binaryninjaui present (the GUI path is
    # exactly where the hole shipped), not with it deleted. An absent target
    # and the volatile "active" literal refuse with the open-target list; an
    # empty/whitespace selector refuses as an empty selector (it is never
    # folded into bare). Either way nothing closes.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    focused = _ClosableBV("/proj/focused.so", session_id="11")
    other = _ClosableBV("/proj/other.so", session_id="22")
    _gui_with_focused_tab(monkeypatch, bridge, focused, other)
    # Sanity: the GUI walk sees both tabs and the convenience resolver WOULD
    # pick the focused one -- that is the hole this test pins shut for close.
    assert len(bridge._collect_open_views()) == 2
    manager = bridge.TargetManager()
    assert manager._default_view(manager.refresh()) is focused

    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target=target)

    if target is None or target.strip():
        assert "multiple targets are open" in str(exc.value)
        assert "focused.so" in str(exc.value) and "other.so" in str(exc.value)
    else:
        assert "empty target" in str(exc.value).lower()
    assert not focused.closed and not other.closed


def test_close_binary_bare_request_refuses_under_multiple_gui_tabs_via_dispatch(monkeypatch, tmp_path):
    # Same guarantee through dispatch(): a raw socket client sending
    # {"op": "close_binary", "params": {}} with no target key on a multi-tab
    # GUI bridge must not close the focused tab.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    focused = _ClosableBV("/proj/focused.so", session_id="11")
    other = _ClosableBV("/proj/other.so", session_id="22")
    _gui_with_focused_tab(monkeypatch, bridge, focused, other)

    response = instance.dispatch({"op": "close_binary", "params": {}, "id": "req-1"})

    assert response["ok"] is False
    assert "multiple targets are open" in response["error"]
    assert not focused.closed and not other.closed


def test_save_database_bare_request_still_uses_focused_gui_tab(monkeypatch, tmp_path):
    # The focused-tab convenience is save's to keep: with the same multi-tab
    # GUI fixture a bare save_database still resolves to the focused tab, so
    # the close refusal is close-specific, not a resolver-wide regression.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    focused = _SaveBV(str(tmp_path / "focused.bndb"))
    other = _SaveBV(str(tmp_path / "other.bndb"))
    focused.file.session_id = "11"
    other.file.session_id = "22"
    _gui_with_focused_tab(monkeypatch, bridge, focused, other)

    result = instance._save_database(None)

    assert result["path"] == str(tmp_path / "focused.bndb")


def test_close_binary_bare_request_single_gui_tab_closes_it(monkeypatch, tmp_path):
    # Counterpart: one GUI tab open -> the bare close still closes it (the
    # single-target convenience survives on the GUI bridge too).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    only = _ClosableBV("/proj/only.so", session_id="11")
    _gui_with_focused_tab(monkeypatch, bridge, only)

    result = _close_on_watchdog(instance)

    assert [c["path"] for c in result["closed"]] == ["/proj/only.so"]
    assert only.closed


def test_close_binary_explicit_target_under_multiple_gui_tabs_closes_only_it(monkeypatch, tmp_path):
    # An explicit selector keeps working under multiple GUI tabs, and closes
    # exactly that one -- not the focused tab.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    focused = _ClosableBV("/proj/focused.so", session_id="11")
    other = _ClosableBV("/proj/other.so", session_id="22")
    _gui_with_focused_tab(monkeypatch, bridge, focused, other)

    result = _close_on_watchdog(instance, target="other.so")

    assert [c["path"] for c in result["closed"]] == ["/proj/other.so"]
    assert other.closed and not focused.closed


def test_close_binary_pinned_target_id_errors_when_view_was_replaced(monkeypatch, tmp_path):
    # #664 round 2 (B2, TOCTOU): the CLI pins the target_id it observed in its
    # list_targets peek. If the view is closed and another loaded between the
    # peek and the close, the pinned id matches NOTHING (view ids are never
    # reused) -> a safe unknown-selector error instead of closing the newcomer.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    first = _ClosableBV("/proj/first.so", session_id="11")
    _register_views(bridge, first)
    pinned = instance.targets.refresh()[0]["target_id"]

    # Interleaving: someone closes `first` and loads a different binary.
    _close_on_watchdog(instance, target=pinned)
    assert first.closed
    newcomer = _ClosableBV("/proj/newcomer.so", session_id="33")
    _register_views(bridge, newcomer)

    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target=pinned)
    assert "Unknown target selector" in str(exc.value)
    assert not newcomer.closed
    bridge._headless_views.clear()


def test_close_binary_pinned_target_flag_never_falls_back_to_a_file_named_like_the_id(
    monkeypatch, tmp_path
):
    # #996 review N1: the CLI read the id from a listing. If that target closes
    # first and another open file is literally NAMED that id, a plain selector
    # falls back to the basename and closes the other file. `pinned_target`
    # resolves the id and nothing else.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    first = _ClosableBV("/proj/first.so", session_id="11")
    _register_views(bridge, first)
    pinned = instance.targets.refresh()[0]["target_id"]
    _close_on_watchdog(instance, target=pinned)
    namesake = _ClosableBV(f"/proj/{pinned}", session_id="33")
    _register_views(bridge, namesake)

    response = instance.dispatch({"op": "close_binary", "target": pinned,
                                  "params": {"pinned_target": True}, "id": "r1"})
    assert response["ok"] is False
    assert "Unknown target selector" in response["error"]
    assert not namesake.closed

    # Without the flag the same request is a human selector, which is the hazard.
    response = instance.dispatch({"op": "close_binary", "target": pinned,
                                  "params": {}, "id": "r2"})
    assert response["ok"] is True and namesake.closed
    bridge._headless_views.clear()


def test_close_binary_refuses_a_target_named_only_by_its_bndb_stripped_alias(
    monkeypatch, tmp_path
):
    # #996 review nit: once the raw `hello` is closed, `close -t hello` reached
    # `hello.bndb` through the #312 strip. A destructive close names it.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    db = _ClosableBV("/proj/hello.bndb", session_id="11")
    _register_views(bridge, db)
    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target="hello")
    assert str(exc.value).endswith("close it by its listed selector instead: hello.bndb")
    assert not db.closed
    _close_on_watchdog(instance, target="hello.bndb")
    assert db.closed
    bridge._headless_views.clear()


def test_close_binary_stripped_refusal_suggests_a_selector_that_resolves(
    monkeypatch, tmp_path
):
    # #996 round-3 nit: with `a/hello.bndb` and `b/hello.bndb` open, the hint
    # for `close -t a/hello` named the basename `hello.bndb`, itself ambiguous.
    # It names the LISTED selector, which resolves to exactly that target.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    left = _ClosableBV("/proj/a/hello.bndb", session_id="11")
    right = _ClosableBV("/proj/b/hello.bndb", session_id="22")
    _register_views(bridge, left, right)
    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target="a/hello")
    suggested = str(exc.value).rsplit("listed selector instead: ", 1)[1]
    assert suggested == "a/hello.bndb"
    assert instance.targets.resolve(suggested) is left
    assert not left.closed and not right.closed
    bridge._headless_views.clear()


def test_close_binary_rejects_empty_path(monkeypatch, tmp_path):
    # A raw {"path": ""} is neither a real path nor a bare request; it must not
    # slip past the bare-close refusal (path is not None) into the by-path
    # branch, nor resolve cwd. Reject it outright; nothing closes.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so", session_id="11")
    bv_b = _ClosableBV("/proj/beta.so", session_id="22")
    _register_views(bridge, bv_a, bv_b)

    for empty in ("", "   "):
        with pytest.raises(RuntimeError) as exc:
            _close_on_watchdog(instance, path=empty)
        assert "empty path" in str(exc.value).lower()
        assert not bv_a.closed and not bv_b.closed

    response = instance.dispatch({"op": "close_binary", "params": {"path": ""}, "id": "r"})
    assert response["ok"] is False
    assert "empty path" in response["error"].lower()
    assert bridge._headless_views == [bv_a, bv_b]
    bridge._headless_views.clear()


def test_close_binary_rejects_target_with_path(monkeypatch, tmp_path):
    # target + path: the target used to win and the path was silently ignored.
    # Mirror the path+all guard: contradictory -> error, nothing closes.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so", session_id="11")
    bv_b = _ClosableBV("/proj/beta.so", session_id="22")
    _register_views(bridge, bv_a, bv_b)

    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, path="/proj/beta.so", target="alpha.so")
    assert "not both" in str(exc.value)
    assert not bv_a.closed and not bv_b.closed
    bridge._headless_views.clear()


def test_close_binary_rejects_target_with_all(monkeypatch, tmp_path):
    # target + all=true: the target used to win and all=true was silently
    # discarded. Contradictory -> error, nothing closes.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so", session_id="11")
    bv_b = _ClosableBV("/proj/beta.so", session_id="22")
    _register_views(bridge, bv_a, bv_b)

    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target="alpha.so", all_=True)
    assert "not both" in str(exc.value)
    assert not bv_a.closed and not bv_b.closed

    response = instance.dispatch(
        {"op": "close_binary", "params": {"all": True}, "target": "alpha.so", "id": "r"}
    )
    assert response["ok"] is False
    assert "not both" in response["error"]
    assert bridge._headless_views == [bv_a, bv_b]
    bridge._headless_views.clear()


@pytest.mark.parametrize("empty", ["", "   ", "\t"])
def test_close_binary_rejects_empty_target_with_single_target(monkeypatch, tmp_path, empty):
    # A raw {"target": ""} (or whitespace) is neither a selector nor a bare
    # request. It used to be folded into "bare" and, with exactly ONE target
    # open, closed it -- the bridge-side twin of the `-t ""` the CLI rejects.
    # Mirror the {"path": ""} guard: error, nothing closes. Exercised with a
    # single open target, where the bare path WOULD have succeeded, so the
    # refusal is discriminating.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    only = _ClosableBV("/proj/only.so", session_id="11")
    _register_views(bridge, only)
    assert len(instance.targets.refresh()) == 1

    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target=empty)
    assert "empty target" in str(exc.value).lower()
    assert not only.closed

    response = instance.dispatch(
        {"op": "close_binary", "params": {}, "target": empty, "id": "r"}
    )
    assert response["ok"] is False
    assert "empty target" in response["error"].lower()
    assert not only.closed
    assert bridge._headless_views == [only]

    # Control: the genuinely bare request (no target key at all) still closes
    # the single open target, so the refusal is about the empty selector.
    result = _close_on_watchdog(instance)
    assert [c["path"] for c in result["closed"]] == ["/proj/only.so"]
    assert only.closed
    bridge._headless_views.clear()


def test_close_binary_rejects_empty_target_on_single_gui_tab(monkeypatch, tmp_path):
    # Same guard on a GUI bridge with one focused tab: {"target": ""} must not
    # reach the focused-tab convenience resolver (its ""-branch returns the
    # focused view) and close it.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    only = _ClosableBV("/proj/only.so", session_id="11")
    _gui_with_focused_tab(monkeypatch, bridge, only)
    manager = bridge.TargetManager()
    assert manager._default_view(manager.refresh()) is only

    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target="")
    assert "empty target" in str(exc.value).lower()
    assert not only.closed


@pytest.mark.parametrize("selector", ["", "   ", "active"])
def test_close_binary_given_selector_conflicts_with_path_and_all(monkeypatch, tmp_path, selector):
    # {"target": ""|"active"} together with path / all=true used to be folded
    # into "bare", so the selector was silently discarded and the path / all
    # operand won -- while the CLI errors on the same pairs. Any GIVEN
    # selector, volatile or empty, conflicts with path and all: error, nothing
    # closes.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv_a = _ClosableBV("/proj/alpha.so", session_id="11")
    bv_b = _ClosableBV("/proj/beta.so", session_id="22")
    _register_views(bridge, bv_a, bv_b)

    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target=selector, path="/proj/beta.so")
    assert "not both" in str(exc.value)
    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target=selector, all_=True)
    assert "not both" in str(exc.value)
    assert not bv_a.closed and not bv_b.closed

    for params in ({"path": "/proj/beta.so"}, {"all": True}):
        response = instance.dispatch(
            {"op": "close_binary", "params": params, "target": selector, "id": "r"}
        )
        assert response["ok"] is False, (selector, params)
        assert "not both" in response["error"], (selector, params)
    assert bridge._headless_views == [bv_a, bv_b]
    bridge._headless_views.clear()


def test_close_binary_active_literal_single_target_closes_by_target_id(monkeypatch, tmp_path):
    # Raw {"target": "active"} with exactly one target open still closes it:
    # it goes through the sole-target gate (refuses under several, see the
    # multi-tab GUI test), not the focused-tab resolver.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    only = _ClosableBV("/proj/only.so", session_id="11")
    _register_views(bridge, only)

    result = _close_on_watchdog(instance, target="active")

    assert [c["path"] for c in result["closed"]] == ["/proj/only.so"]
    assert only.closed
    bridge._headless_views.clear()


def test_close_binary_padded_active_is_unknown_selector(monkeypatch, tmp_path):
    # #690 r3 (R2): only the EXACT "active" literal enters the sole-target
    # gate. Padded spellings were a safe unknown-selector error pre-round-2;
    # the strip() collapse made them destructive. They must refuse and close
    # nothing -- at any target count.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv = _ClosableBV("/proj/alpha.so", session_id="11")
    _register_views(bridge, bv)

    with pytest.raises(RuntimeError) as exc:
        _close_on_watchdog(instance, target=" active ")
    assert "nknown target selector" in str(exc.value)
    assert not bv.closed
    assert bridge._headless_views == [bv]
    bridge._headless_views.clear()


def test_close_binary_all_closes_gui_only_views(monkeypatch, tmp_path):
    # #613: on a pure-GUI session (nothing loaded via `bn load`) _headless_views
    # stays empty. `--all` must walk the same open-view set target resolution
    # and `close -t` already use, not `_headless_views` alone, or it silently
    # closes nothing.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    view_a = _ClosableBV("/proj/firmware.elf", session_id="11")
    view_b = _ClosableBV("/proj/loader.bndb", session_id="22")
    _gui_with_focused_tab(monkeypatch, bridge, view_a, view_b)

    result = _close_on_watchdog(instance, all_=True)

    assert len(result["closed"]) == 2
    assert view_a.closed and view_b.closed
    assert bridge._headless_views == []


def test_close_binary_by_path_matches_gui_view(monkeypatch, tmp_path):
    # #613: a path close must match a GUI-opened tab's filename, not only a
    # headless-loaded one.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    view_a = _ClosableBV("/proj/firmware.elf", session_id="11")
    view_b = _ClosableBV("/proj/loader.bndb", session_id="22")
    _gui_with_focused_tab(monkeypatch, bridge, view_a, view_b)

    result = _close_on_watchdog(instance, path="/proj/loader.bndb")

    assert [c["path"] for c in result["closed"]] == ["/proj/loader.bndb"]
    assert view_b.closed and not view_a.closed


def test_close_binary_all_closes_mixed_gui_and_headless(monkeypatch, tmp_path):
    # #613: one view tracked only in _headless_views, one visible only via the
    # GUI open-view walk. --all must close both and leave _headless_views
    # empty -- neither "GUI tabs win" nor "only headless gets closed".
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    headless_view = _ClosableBV("/proj/alpha.so", session_id="11")
    gui_view = _ClosableBV("/proj/beta.so", session_id="22")
    _gui_with_focused_tab(monkeypatch, bridge, gui_view)  # clears _headless_views
    bridge._headless_views.append(headless_view)

    result = _close_on_watchdog(instance, all_=True)

    assert len(result["closed"]) == 2
    assert headless_view.closed and gui_view.closed
    assert bridge._headless_views == []


def test_close_binary_by_path_prefers_match_across_sets(monkeypatch, tmp_path):
    # #613: headless holds alpha.so, the GUI-only open set holds beta.so. A
    # path close of beta.so must succeed and must not touch alpha, which stays
    # open AND stays tracked in _headless_views.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    alpha = _ClosableBV("/proj/alpha.so", session_id="11")
    beta = _ClosableBV("/proj/beta.so", session_id="22")
    _gui_with_focused_tab(monkeypatch, bridge, beta)  # clears _headless_views
    bridge._headless_views.append(alpha)

    result = _close_on_watchdog(instance, path="/proj/beta.so")

    assert [c["path"] for c in result["closed"]] == ["/proj/beta.so"]
    assert beta.closed and not alpha.closed
    assert bridge._headless_views == [alpha]


def test_close_binary_all_dedups_multiple_wrappers_of_same_core_view(monkeypatch, tmp_path):
    # #613 review (major): BN interns no wrapper for a non-console view, so the
    # UI walk's several accessors (getCurrentViewFrame / getViewFrameForTab /
    # getViewForTab) hand back DISTINCT Python wrapper objects for the SAME core
    # view. Before the fix, --all fed that raw list straight into the close loop
    # and closed/reported the one core view once per wrapper (demonstrated
    # executably on the patched bridge: 3 wrappers -> 3 v.file.close() round
    # trips and 3 identical `closed` rows). #714 since made
    # _collect_open_views() itself dedup on BN's handle-based equality, so the
    # walk no longer emits the duplicates -- this test pins the --all path's OWN
    # defensive dedup, which stays because it is the destructive path and must
    # not trust the list it is handed. Model the duplication directly: three
    # distinct _ClosableBV instances sharing one handle -- BN's real
    # handle-address __eq__/__hash__ -- standing in for the same core view.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)

    handle = types.SimpleNamespace(closed=False)
    close_call_count = [0]
    wrappers = []
    for _ in range(3):
        w = _ClosableBV("/proj/parse_header.elf", session_id="11", handle=handle)

        def _close(handle=handle):
            close_call_count[0] += 1
            handle.closed = True

        w.file.close = _close
        wrappers.append(w)

    monkeypatch.setattr(bridge, "_collect_open_views_state",
                        lambda strict=False: (list(wrappers), True))
    bridge._headless_views.clear()

    result = _close_on_watchdog(instance, all_=True)

    assert len(result["closed"]) == 1
    assert close_call_count[0] == 1
    assert all(w.closed for w in wrappers)  # shared handle: closing any closes all


def test_close_binary_all_dedups_wrappers_minted_by_the_real_gui_walk(monkeypatch, tmp_path):
    # Companion to the test above, which monkeypatches _collect_open_views()
    # outright and so proves only that the close loop dedups a list it is
    # handed. This one drives the REAL walk: a fake UIContext whose three
    # accessors (getCurrentViewFrame / getViewFrameForTab / getViewForTab) each
    # mint a BRAND NEW wrapper for the same core handle, which is what BN does
    # for any view the scripting console is not currently interning (#586).
    # _collect_open_views() dedups by BN handle equality (#714), so the three
    # wrappers collapse to the one core view before the close path ever sees
    # them -- and the close path keeps its own defensive dedup behind that.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)

    handle = types.SimpleNamespace(closed=False)
    close_call_count = [0]

    def mint():
        """A fresh Python wrapper for the one shared core handle, every call."""
        w = _ClosableBV("/proj/parse_header.elf", session_id="11", handle=handle)

        def _close():
            close_call_count[0] += 1
            handle.closed = True

        w.file.close = _close
        return w

    class _Frame:
        def getCurrentBinaryView(self):
            return mint()

    class _TabView:
        def getData(self):
            return mint()

    class _Context:
        def getCurrentViewFrame(self):
            return _Frame()

        def getTabs(self):
            return ["tab-0"]

        def getViewFrameForTab(self, tab):
            return _Frame()

        def getViewForTab(self, tab):
            return _TabView()

    context = _Context()
    monkeypatch.setattr(bridge, "ui", types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=lambda: [context],
            activeContext=lambda: context,
        )
    ))
    bridge._headless_views.clear()

    # #714: the walk itself now collapses them by BN handle equality, so the
    # duplication never reaches the close path -- one entry per core view.
    raw = bridge._collect_open_views()
    assert len(raw) == 1
    assert len(set(raw)) == 1               # one core view by handle equality

    # `target list` builds one record per core view...
    assert len(instance.targets.refresh()) == 1
    # ...and so must the destructive close: one round trip, one reported row.
    result = _close_on_watchdog(instance, all_=True)
    assert len(result["closed"]) == 1
    assert close_call_count[0] == 1
    assert handle.closed


def test_collect_open_views_and_refresh_read_each_core_view_once(monkeypatch):
    """#714: BN interns no wrapper for a non-console tab, so one core view
    arrives from the UI walk under several distinct wrappers. Deduping by
    handle equality at the source means the walk returns one entry per core
    view -- and `refresh()` therefore performs ONE set of core reads
    (session_id / filename / view name) per core view instead of building a
    full TargetRecord per duplicate and throwing the extras away. The read
    count is the assertion: the row count alone collapses either way."""
    bridge = _load_bridge(monkeypatch)
    handle = object()  # one shared core handle; must be hashable like BN's
    reads = {"session_id": 0, "filename": 0, "view_name": 0}

    class _CountingFile:
        @property
        def session_id(self):
            reads["session_id"] += 1
            return "11"

        @property
        def filename(self):
            reads["filename"] += 1
            return "/proj/parse_header.elf"

    class _CountingView:
        """A fresh wrapper per accessor (BN interns nothing here) for one shared
        core handle, counting every core read the bridge performs."""

        def __init__(self):
            self.handle = handle
            self.file = _CountingFile()

        @property
        def view_type(self):
            reads["view_name"] += 1
            return types.SimpleNamespace(name="ELF")

        def __eq__(self, other):
            return isinstance(other, _CountingView) and other.handle is self.handle

        def __hash__(self):
            return hash(self.handle)

    class _Frame:
        def getCurrentBinaryView(self):
            return _CountingView()

    class _TabView:
        def getData(self):
            return _CountingView()

    class _Context:
        def getCurrentViewFrame(self):
            return _Frame()

        def getTabs(self):
            return ["tab-0"]

        def getViewFrameForTab(self, tab):
            return _Frame()

        def getViewForTab(self, tab):
            return _TabView()

    monkeypatch.setattr(bridge, "ui", types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=lambda: [_Context()],
            activeContext=lambda: None,
        )
    ))
    bridge._headless_views.clear()

    views = bridge._collect_open_views()

    reads.update(session_id=0, filename=0, view_name=0)
    targets = bridge.TargetManager().refresh()

    # The measured quantity: ONE set of core reads for the one core view. The
    # row count alone collapses either way, so it cannot show the duplicate
    # TargetRecords the old walk made refresh() build.
    assert reads == {"session_id": 1, "filename": 1, "view_name": 1}
    assert len(views) == 1
    assert len(set(views)) == 1
    assert len(targets) == 1


def test_collect_open_views_merges_headless_views_by_handle_equality(monkeypatch):
    """#714: the headless merge dedups by handle equality too, so a GUI tab and
    a `bn load`-tracked wrapper for the same core view are reported once. Two
    genuinely different core views must still both survive (#86 Problem A)."""
    bridge = _load_bridge(monkeypatch)
    gui_handle = types.SimpleNamespace(closed=False)
    headless_handle = types.SimpleNamespace(closed=False)

    class _Frame:
        def getCurrentBinaryView(self):
            return _ClosableBV("/proj/gui.so", session_id="11", handle=gui_handle)

    class _Context:
        def getCurrentViewFrame(self):
            return _Frame()

        def getTabs(self):
            return []

    monkeypatch.setattr(bridge, "ui", types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=lambda: [_Context()],
            activeContext=lambda: None,
        )
    ))
    bridge._headless_views.clear()
    # A DISTINCT wrapper for the identical core view the walk just reported,
    # plus a genuinely different core view only `bn load` knows about.
    bridge._headless_views.extend([
        _ClosableBV("/proj/gui.so", session_id="11", handle=gui_handle),
        _ClosableBV("/proj/loaded.bndb", session_id="22", handle=headless_handle),
    ])

    views = bridge._collect_open_views()

    assert len(views) == 2
    assert len(set(views)) == 2
    assert {v.file.filename for v in views} == {"/proj/gui.so", "/proj/loaded.bndb"}
    bridge._headless_views.clear()


def test_close_binary_registry_failure_does_not_mask_the_close_failure(monkeypatch, tmp_path):
    # The reconciliation above runs in `finally`, and a `finally` that raises
    # REPLACES the in-flight exception. _write_registry() can raise on its own
    # (mkstemp / os.replace / ensure_private_dir), so a disk problem would swap
    # the caller's "your close failed" diagnosis for an unrelated I/O error and
    # hide the fact that a destructive op only half-ran.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    good = _ClosableBV("/proj/alpha.so", session_id="11")
    bad = _ClosableBV("/proj/beta.so", session_id="22")

    def _boom():
        raise RuntimeError("simulated main-thread close failure")

    bad.file.close = _boom
    _register_views(bridge, good, bad)
    monkeypatch.setattr(
        instance, "_write_registry",
        lambda: (_ for _ in ()).throw(OSError("simulated registry write failure")),
    )

    with pytest.raises(RuntimeError, match="simulated main-thread close failure"):
        _close_on_watchdog(instance, all_=True)

    # The prune still happened before the registry attempt.
    assert good.closed and not bad.closed
    assert bridge._headless_views == [bad]
    bridge._headless_views.clear()


def test_close_binary_surfaces_registry_failure_when_the_close_succeeded(monkeypatch, tmp_path):
    # The converse of the test above: with no close failure in flight there is
    # nothing to mask, so a registry write failure is the real result and must
    # still reach the caller rather than being swallowed.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    only = _ClosableBV("/proj/alpha.so", session_id="11")
    _register_views(bridge, only)
    monkeypatch.setattr(
        instance, "_write_registry",
        lambda: (_ for _ in ()).throw(OSError("simulated registry write failure")),
    )

    with pytest.raises(OSError, match="simulated registry write failure"):
        _close_on_watchdog(instance, all_=True)

    assert only.closed
    assert bridge._headless_views == []


def test_close_binary_all_reconciles_headless_views_and_registry_on_mid_loop_failure(monkeypatch, tmp_path):
    # #613 review (minor): the _headless_views prune and _write_registry()
    # used to run strictly AFTER the close loop finished. If v.file.close()
    # raised partway through --all, the views already closed before the
    # failure stayed listed in _headless_views and the on-disk registry kept
    # advertising them as open. The loop must be wrapped in try/finally so a
    # mid-loop failure still reconciles whatever it actually closed -- and
    # must NOT also drop the other view it never got to (still genuinely
    # open).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    good = _ClosableBV("/proj/alpha.so", session_id="11")
    bad = _ClosableBV("/proj/beta.so", session_id="22")

    def _boom():
        raise RuntimeError("simulated main-thread close failure")

    bad.file.close = _boom
    _register_views(bridge, good, bad)

    with pytest.raises(RuntimeError, match="simulated main-thread close failure"):
        _close_on_watchdog(instance, all_=True)

    assert good.closed
    assert not bad.closed
    # `good` was actually closed before `bad` raised -- it must be pruned;
    # `bad` never actually closed -- it must stay tracked as open.
    assert bridge._headless_views == [bad]
    registry = json.loads(instance.registry_path.read_text())
    assert registry["binaries"] == ["/proj/beta.so"]


def test_target_manager_forget_releases_record_without_waiting_for_refresh(monkeypatch):
    # #613 review (minor): forget() used to only clear_dirty(), leaving a
    # closed view's TargetRecord and _ids_by_object entry -- both STRONG refs
    # since #586 -- pinned in memory (whole BinaryView, analysis state and
    # all) until some later refresh() that nothing schedules for a view
    # closed outside `bn close` (e.g. a GUI tab). forget() must drop both
    # itself so the bridge's own close path never depends on a follow-up
    # refresh().
    bridge = _load_bridge(monkeypatch)
    manager = bridge.TargetManager()
    bv = _ClosableBV("/proj/parse_header.elf", session_id="11")

    monkeypatch.setattr(bridge, "_collect_open_views_state",
                        lambda strict=False: ([bv], True))
    targets = manager.refresh()
    assert len(targets) == 1
    vid = targets[0]["view_id"]
    assert vid in manager._records
    assert bv in manager._ids_by_object

    manager.forget(bv)

    assert vid not in manager._records
    assert bv not in manager._ids_by_object


def test_close_binary_all_refuses_when_allcontexts_fails_even_if_activecontext_recovers(monkeypatch, tmp_path):
    # #613 review round 2: the follow-up commit cleared `incomplete` whenever
    # the activeContext() fallback produced a context, on the theory that the
    # fallback "fully recovers" a single-window session. It does not: the
    # fallback recovers *a* context -- the active main window -- and can never
    # prove it is the ONLY one. BN holds one UIContext per main window, which
    # is exactly why allContexts() exists. Once allContexts() raises, a second
    # window's tabs are invisible, so `--all` would close one window's tabs and
    # report "closed everything", and the bare-close ==1 gate would destroy the
    # single tab it could see while several were open. A destructive close must
    # refuse on a count it cannot trust.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    view_a = _ClosableBV("/proj/alpha.so", session_id="11")

    class _Frame:
        def __init__(self, view):
            self._view = view

        def getCurrentBinaryView(self):
            return self._view

    class _Context:
        def getCurrentViewFrame(self):
            return _Frame(view_a)

        def getTabs(self):
            return ["tab-0"]

        def getViewFrameForTab(self, tab):
            return _Frame(view_a)

        def getViewForTab(self, tab):
            return None

    context = _Context()

    def _broken_all_contexts():
        raise RuntimeError("transient allContexts() failure")

    fake_ui = types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=_broken_all_contexts,
            activeContext=lambda: context,
        )
    )
    monkeypatch.setattr(bridge, "ui", fake_ui)
    bridge._headless_views.clear()

    with pytest.raises(bridge._OpenViewEnumerationError):
        _close_on_watchdog(instance, all_=True)
    with pytest.raises(bridge._OpenViewEnumerationError):
        _close_on_watchdog(instance, target=None)
    with pytest.raises(bridge._OpenViewEnumerationError):
        _close_on_watchdog(instance, path="/proj/alpha.so")
    assert not view_a.closed

    # The escape hatch the refusal names must actually work: `close -t` resolves
    # by name through the NON-strict walk, so it is unaffected by the lossy
    # count. A refusal that leaves no way to close anything would be worse than
    # the over-closing it prevents.
    result = _close_on_watchdog(instance, target="alpha.so")
    assert [c["path"] for c in result["closed"]] == ["/proj/alpha.so"]
    assert view_a.closed


def test_cli_close_requires_complete_gui_listing_before_pinning(monkeypatch, tmp_path, capsys):
    """#1145: the active window alone cannot prove a view or basename is unique."""
    import bn.cli

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    visible = _ClosableBV("/proj/alpha.so", session_id="11")
    ui = _gui_with_focused_tab(monkeypatch, bridge, visible)

    def broken_contexts():
        raise RuntimeError("transient allContexts() failure")

    def send(op, *, params=None, target=None, **kwargs):
        response = instance.dispatch({"op": op, "params": params, "target": target})
        if not response["ok"]:
            raise bn.cli.BridgeError(response["error"])
        return response

    monkeypatch.setattr(ui.UIContext, "allContexts", broken_contexts)
    monkeypatch.setattr(bn.cli, "send_request", send)
    assert bn.cli.main(["target", "list", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)["items"]
    assert [row["filename"] for row in rows] == ["/proj/alpha.so"]

    for argv in (["close"], ["close", "-t", "active"], ["target", "close", "active"],
                 ["close", "alpha.so"]):
        assert bn.cli.main(argv) == 2, argv
        assert "Unable to enumerate every open BinaryView tab" in capsys.readouterr().err
        assert not visible.closed

    # A concrete selector does not depend on the count.
    assert bn.cli.main(["close", "-t", rows[0]["target_id"]]) == 0
    assert visible.closed


def test_collect_open_views_survives_activecontext_raising(monkeypatch):
    # The activeContext() fallback used to run unguarded, so a UI query that
    # raised there propagated a raw exception out of every read that walks the
    # open views (`target list`, `-t` resolution, load dedup). Reads must
    # degrade to the tracked headless views instead; only a STRICT (destructive)
    # caller may refuse.
    bridge = _load_bridge(monkeypatch)
    tracked = _FakeFileBV("/proj/alpha.bndb", session_id="11")
    _register_views(bridge, tracked)

    def _boom():
        raise RuntimeError("transient UI failure")

    fake_ui = types.SimpleNamespace(
        UIContext=types.SimpleNamespace(allContexts=lambda: [], activeContext=_boom)
    )
    monkeypatch.setattr(bridge, "ui", fake_ui)

    assert bridge._collect_open_views() == [tracked]
    with pytest.raises(bridge._OpenViewEnumerationError):
        bridge._collect_open_views(strict=True)
    bridge._headless_views.clear()


def test_close_binary_bare_close_refuses_on_incomplete_view_enumeration(monkeypatch, tmp_path):
    # #613 hardening (carried from #691): _collect_open_views() swallows
    # per-tab UI exceptions so a single flaky tab never breaks `target list`.
    # But the bare-close sole-target ==1 gate derives its count from that same
    # walk -- if one context's tab enumeration throws, the apparent count can
    # collapse to "1" even though more tabs are really open, and a bare close
    # would destroy the one tab it could see. It must refuse instead.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    view_a = _ClosableBV("/proj/alpha.so", session_id="11")

    class _Frame:
        def __init__(self, view):
            self._view = view

        def getCurrentBinaryView(self):
            return self._view

    class _WorkingContext:
        def getCurrentViewFrame(self):
            return _Frame(view_a)

        def getTabs(self):
            return ["tab-0"]

        def getViewFrameForTab(self, tab):
            return _Frame(view_a)

        def getViewForTab(self, tab):
            return None

    class _BrokenContext:
        def getCurrentViewFrame(self):
            return None

        def getTabs(self):
            raise RuntimeError("transient UI enumeration failure")

    fake_ui = types.SimpleNamespace(
        UIContext=types.SimpleNamespace(
            allContexts=lambda: [_WorkingContext(), _BrokenContext()],
            activeContext=lambda: None,
        )
    )
    monkeypatch.setattr(bridge, "ui", fake_ui)
    bridge._headless_views.clear()

    with pytest.raises(bridge._OpenViewEnumerationError):
        _close_on_watchdog(instance, target=None)

    assert not view_a.closed


def test_close_binary_rejects_non_string_target_and_path(monkeypatch, tmp_path):
    # #690 r3: raw clients can send any JSON type. A non-string target must be
    # a clean refusal, not a destructive close via view_id coercion
    # (resolve(1) matched view_id "1"); a non-string path must be a clean
    # refusal, not a TypeError from Path().
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv = _ClosableBV("/proj/alpha.so", session_id="1")
    _register_views(bridge, bv)

    with pytest.raises(RuntimeError) as exc:
        instance._close_binary(target=1)
    assert "must be a string" in str(exc.value)
    assert not bv.closed

    with pytest.raises(RuntimeError) as exc:
        instance._close_binary(path=123)
    assert "must be a string" in str(exc.value)
    assert not bv.closed
    bridge._headless_views.clear()


def test_close_binary_binder_rejects_params_nested_target(monkeypatch, tmp_path):
    # #690 r4: path and all DO live in params, so a raw client plausibly nests
    # target there too. Silently dropping it turned a close-by-selector into a
    # BARE close (sole-target gate) -- a wrong-target close. Reject the
    # misplaced key instead.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv = _ClosableBV("/proj/alpha.so", session_id="11")
    _register_views(bridge, bv)

    response = instance.dispatch(
        {"op": "close_binary", "params": {"target": "beta.so"}, "id": "r1"})

    assert response["ok"] is False
    assert "top level" in response["error"]
    assert not bv.closed
    bridge._headless_views.clear()


def test_save_database_rejects_non_string_and_empty_operands(monkeypatch, tmp_path):
    # #690 r4: the sibling WRITE op gets the same raw-client guards as close --
    # resolve(1) would str-coerce onto view_id "1" (wrong-target .bndb write),
    # and an empty path mixed presence/truthiness (suppressing the #214 cache
    # fallback while saving to the default path).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    bv = _FakeFileBV("/proj/alpha.so", session_id="1")
    _register_views(bridge, bv)

    for kwargs in ({"target": 1}, {"target": ""}, {"target": "  "},
                   {"target": None, "path": 123}, {"target": None, "path": ""}):
        with pytest.raises(RuntimeError) as exc:
            instance._save_database(**kwargs)
        assert "save_database" in str(exc.value), kwargs
    bridge._headless_views.clear()


# --- in-band row-field discovery -----------------------------------------
#
# Collection rows have deliberately different schemas (functions: address/size,
# sections: start/end/length, callsites: nested callee/containing_function), and
# agents had no way to learn them except a failed read or the source. The hint
# rides the envelope every collection already returns, attached once at the
# dispatch boundary: no second command catalog, and nothing for the CLI or the
# kernel to re-declare.

ROW_FIELD_OPS = [
    ("list_functions", {}, ("address", "name", "size", "size_known")),
    ("strings", {}, ("address", "value", "length", "type")),
    ("imports", {}, ("address", "name", "kind")),
    ("sections", {}, ("name", "start", "end", "length", "semantics")),
    ("xrefs", {"identifier": "0x401000"}, ("address", "function", "kind")),
    ("callsites", {"callee": "memcpy"}, ("callee", "containing_function", "call_addr", "caller_static")),
    ("list_locals", {"identifier": "parse_packet"},
     ("name", "storage", "type", "is_parameter", "index", "identifier", "source_type", "local_id")),
    ("list_frame", {"identifier": "parse_packet"},
     ("storage", "kind", "names", "types", "distance_to_next_slot", "to_canary", "variables")),
]


def _row_field_bv():
    fake_bn = sys.modules["binaryninja"]
    fn = _FakeFunction(0x401000, "parse_packet")
    fn.basic_blocks = [_FakeBasicBlock(0x401000, 0x401040)]
    fn.stack_layout = [_FakeVariable(name="length", storage=-4, var_type="int", identifier=1)]
    callee = _FakeFunction(0x402000, "memcpy")
    imp = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x403000, "printf")
    imp.short_name = "printf"
    imp.namespace = "libc"
    return _FakeBV(
        functions=[fn, callee],
        strings=[_FakeStringRef(0x500000, 5, "alpha")],
        sections={".text": _FakeSection(".text", 0x401000, 0x402000, 1)},
        symbols=[imp],
        code_refs={0x401000: [_FakeCodeRef(0x401020, fn)]},
    )


@pytest.mark.parametrize("op,params,expected", ROW_FIELD_OPS, ids=[o[0] for o in ROW_FIELD_OPS])
def test_collection_payloads_declare_their_row_fields(monkeypatch, op, params, expected):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: _row_field_bv())

    result = instance._dispatch_on_main(op, dict(params), "active")

    row_fields = result["row_fields"]
    assert isinstance(row_fields, list)
    missing = [key for key in expected if key not in row_fields]
    assert not missing, f"{op} row_fields missing {missing}: {row_fields}"
    # Every key a row carries is advertised, and every key `row_fields` names
    # is on EVERY row (#1037 item 3): the rest are in `row_fields_optional`.
    optional = result.get("row_fields_optional", {})
    for row in result["items"]:
        advertised = set(row_fields) | set(optional)
        assert set(row) <= advertised, f"{op} row key not advertised: {set(row) - advertised}"
        assert set(row_fields) <= set(row), f"{op} row lacks {set(row_fields) - set(row)}"


@pytest.mark.parametrize("op,params,expected", ROW_FIELD_OPS, ids=[o[0] for o in ROW_FIELD_OPS])
def test_empty_collections_still_declare_their_row_fields(monkeypatch, op, params, expected):
    # The case that actually bites: a zero-hit read is exactly when an agent
    # needs to know what a row WOULD look like, and there is no runtime row to
    # infer it from.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    # Reads naming a function still need that function to exist.
    def empty_view(selector):
        if op == "callsites":
            return _FakeBV(functions=[_FakeFunction(0x402000, "memcpy")])
        if op in ("list_locals", "list_frame"):
            return _FakeBV(functions=[_FakeFunction(0x401000, "parse_packet")])
        if op == "xrefs":
            # The queried address must be MAPPED: an empty page is only a real
            # answer for an address that exists, and the #374 gate now rejects an
            # unmapped one by default (#783).
            return _FakeBV(memory={int(params["identifier"], 16): b"\x90"})
        return _FakeBV()

    monkeypatch.setattr(instance.ctx, "_resolve_view", empty_view)

    result = instance._dispatch_on_main(op, dict(params), "active")

    assert result["items"] == []
    missing = [key for key in expected if key not in result["row_fields"]]
    assert not missing, f"{op} empty-page row_fields missing {missing}"


def test_local_span_fields_stay_optional_on_empty_and_stack_only_pages(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _row_field_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    spans = {"distance_to_next_slot", "span_to_next"}
    for identifier in ("parse_packet", "memcpy"):
        page = instance._dispatch_on_main("list_locals", {"identifier": identifier}, "active")
        assert bool(page["items"]) == (identifier == "parse_packet")
        assert spans.isdisjoint(page["row_fields"])
        assert set(page["row_fields_optional"]) == spans
        for row in page["items"]:
            assert spans <= row.keys()


def test_row_fields_is_not_attached_to_non_collection_results(monkeypatch):
    # `decompile` returns text, not rows; a row hint there would be a lie.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fn = _FakeFunction(0x401000, "parse_packet")
    fn.basic_blocks = [_FakeBasicBlock(0x401000, 0x401040)]
    monkeypatch.setattr(
        instance.ctx, "_resolve_view", lambda selector: _FakeBV(functions=[fn])
    )

    result = instance._dispatch_on_main("decompile", {"identifier": "parse_packet"}, "active")

    assert "row_fields" not in result


def test_declared_row_fields_match_the_rows_the_bridge_builds(monkeypatch):
    # Drift guard: the declared fallback (used for empty pages) must equal what a
    # populated page actually returns, so an added/renamed row key cannot leave a
    # stale declaration shipping to agents.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: _row_field_bv())

    declared = sys.modules["bn_test_bridge._shared"]._DECLARED_ROW_FIELDS
    checked = 0
    for op, params, _expected in ROW_FIELD_OPS:
        result = instance._dispatch_on_main(op, dict(params), "active")
        kind = result["kind"]
        if kind not in declared or not result["items"]:
            continue
        observed = {key for row in result["items"] for key in row}
        undeclared = observed - set(declared[kind])
        assert not undeclared, f"{kind}: row keys not declared: {sorted(undeclared)}"
        checked += 1
    assert checked >= 4, "drift guard did not exercise enough populated collections"


def test_declared_row_fields_cover_conditional_producer_keys(monkeypatch):
    # #694 item 9: several row keys are only set on SOME rows of a kind (a
    # relocation-recovered import's `provenance`, a segment-backed section's
    # permission fields, a fn-pointer-scan hit's `function_pointer`/
    # `thumb_pointer`, a callsite's `call_index`/`within_query`/
    # `callee_variadic`). `test_declared_row_fields_match_the_rows_the_bridge_builds`
    # only exercises the UNCONDITIONAL keys (its shared fixture never triggers
    # any of these paths), so it cannot catch a declaration that omits one of
    # them. Drive each conditional path directly and hold it to the same
    # undeclared-key bar.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    declared = sys.modules["bn_test_bridge._shared"]._DECLARED_ROW_FIELDS
    fake_bn = sys.modules["binaryninja"]

    # imports: a relocation-only external symbol recovered with no PLT/GOT
    # symbol entry at all -- the only path that sets `provenance`.
    jump_slot = fake_bn.RelocationType.ELFJumpSlotRelocationType
    reloc_symbol = fake_bn.Symbol(fake_bn.SymbolType.ExternalSymbol, 0, "dispatch_record")
    relocation = _FakeReloc(jump_slot, reloc_symbol)
    relocation.address = 0x3000
    imports_bv = _FakeBV()
    imports_bv.relocations = [relocation]
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: imports_bv)
    imports_result = instance._imports(None)
    imports_observed = {key for row in imports_result["items"] for key in row}
    assert "provenance" in imports_observed
    assert not imports_observed - set(declared["imports"]), (
        f"imports: row keys not declared: {sorted(imports_observed - set(declared['imports']))}"
    )

    # sections: a segment-backed section carries the permission projection.
    sections_bv = _FakeBV(
        sections={".text": _FakeSection(".text", 0x401000, 0x402000, 1)},
        segments={0x401000: _FakeSegment(readable=True, writable=True, executable=True)},
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: sections_bv)
    sections_result = instance._sections(None)
    sections_observed = {key for row in sections_result["items"] for key in row}
    assert {"readable", "writable", "executable", "writable_executable", "permission_source"} <= sections_observed
    assert not sections_observed - set(declared["sections"]), (
        f"sections: row keys not declared: {sorted(sections_observed - set(declared['sections']))}"
    )

    # xrefs: a fn-pointer-scan hit stored as a thumb-tagged (addr|1) pointer.
    func_addr = 0x401000
    target = _FakeFunction(func_addr, "callback_only")
    target.basic_blocks = [_FakeBasicBlock(func_addr, func_addr + 0x10)]
    blob = bytearray(0x100)
    blob[0x40:0x44] = (func_addr | 1).to_bytes(4, "little")
    xrefs_bv = _FakeBV(
        functions=[target],
        arch=_FakeArch(name="armv7", address_size=4),
        code_refs={func_addr: []},
        data_refs={func_addr: []},
        sections={".data.rel.ro": _FakeSection(".data.rel.ro", 0x420000, 0x420100)},
        segments={0x420040: _FakeSegment(readable=True)},
        memory={0x420000: bytes(blob)},
    )
    xrefs_result = instance._xrefs_to_address(xrefs_bv, func_addr, fn_pointer_scan=True)
    xrefs_observed = {key for row in xrefs_result["data_refs"] for key in row}
    assert {"function_pointer", "thumb_pointer"} <= xrefs_observed
    assert not xrefs_observed - set(declared["xrefs"]), (
        f"xrefs: row keys not declared: {sorted(xrefs_observed - set(declared['xrefs']))}"
    )

    # callsites: a variadic callee (`callee_variadic`) called from >=1 in-scope
    # caller, which also always carries `call_index`/`within_query`.
    callee = _FakeFunction(0x461746, "printf")
    caller = _FakeFunction(0x412470, "format_and_send")
    caller.basic_blocks = [_FakeBasicBlock(0x41249C, 0x4124D8)]
    caller.low_level_il = [[_FakeLLILInstruction(0x4124A0, _FakeConstPtr(0x461746))]]
    callsites_bv = _FakeBV(
        functions=[callee, caller],
        instruction_lengths={0x4124A0: 5},
        disassembly={0x4124A0: "call printf"},
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: callsites_bv)
    callsites_result = instance._callsites(None, "printf", within_identifiers=["format_and_send"])
    callsites_observed = {key for row in callsites_result["items"] for key in row}
    assert {"call_index", "within_query", "callee_variadic"} <= callsites_observed
    assert not callsites_observed - set(declared["callsites"]), (
        f"callsites: row keys not declared: {sorted(callsites_observed - set(declared['callsites']))}"
    )


_PREVIOUSLY_MISSING_ROW_FIELDS: dict[str, tuple[str, ...]] = {
    "callsites": ("call_index", "within_query"),
    "imports": ("provenance",),
    "sections": ("readable", "writable", "executable", "writable_executable", "permission_source"),
    "xrefs": ("function_pointer", "thumb_pointer"),
}


@pytest.mark.parametrize("kind", sorted(_PREVIOUSLY_MISSING_ROW_FIELDS))
def test_empty_page_row_fields_include_previously_missing_optional_keys(monkeypatch, kind):
    # #694 item 9: a zero-hit page is exactly when there is no row to infer the
    # schema from, so the hint falls back to `_DECLARED_ROW_FIELDS` alone
    # (`_annotate_row_fields`). It must still advertise every optional key a
    # POPULATED page of this kind could carry -- omitting them here is the bug.
    # Since #1037 item 3 they are advertised in `row_fields_optional`, with the
    # condition that sets them, and never promised in `row_fields`.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    op = "list_functions" if kind == "functions" else kind
    op_params = {"callee": "memcpy"} if kind == "callsites" else (
        {"identifier": "0x401000"} if kind == "xrefs" else {}
    )

    def empty_view(selector):
        if kind == "callsites":
            return _FakeBV(functions=[_FakeFunction(0x402000, "memcpy")])
        if kind == "xrefs":
            # Mapped but ref-less: the #374 gate rejects an unmapped address by
            # default now (#783), and a zero-hit page is only a real answer for
            # an address the view actually holds.
            return _FakeBV(memory={int(op_params["identifier"], 16): b"\x90"})
        return _FakeBV()

    monkeypatch.setattr(instance.ctx, "_resolve_view", empty_view)

    result = instance._dispatch_on_main(op, dict(op_params), "active")

    assert result["items"] == []
    optional = result.get("row_fields_optional", {})
    advertised = set(result["row_fields"]) | set(optional)
    missing = [key for key in _PREVIOUSLY_MISSING_ROW_FIELDS[kind] if key not in advertised]
    assert not missing, f"{kind}: empty-page row_fields missing {missing}"
    # A key the producer sets only conditionally is never promised on every
    # row; one it sets on every row (callsites' `call_index`, #1037 review
    # finding 9) is promised, not described with a false condition.
    conditional = sys.modules["bn_test_bridge._shared"]._OPTIONAL_ROW_FIELDS.get(kind, {})
    promised = [key for key in conditional if key in result["row_fields"]]
    assert not promised, f"{kind}: conditional keys promised on every row: {promised}"
    if kind == "callsites":
        assert {"call_index", "within_query", "also_in"} <= set(result["row_fields"])


def test_row_fields_promise_only_keys_every_row_carries_1037():
    """#1037 item 3: `row_fields` named `code_refs`/`format_directives` on a
    plain `strings` pull and `provenance` on imports, so agents read `None`
    everywhere or hit `KeyError`. Now it names only keys every row carries;
    a declared conditional key stays optional even when the one probed row
    happens to carry it, and an undeclared key on some rows is optional too."""
    from bn_agent_bridge._shared import _annotate_row_fields

    base = {"address": "0x1", "name": "f", "raw_name": "f", "kind": "function",
            "library": None, "namespace": ""}
    probe = _annotate_row_fields({"kind": "imports", "items": [
        dict(base, provenance="relocation")]})
    assert "provenance" not in probe["row_fields"]
    reason = probe["row_fields_optional"]["provenance"]
    assert "relocation for imports recovered only from relocations" in reason
    assert "project_link for project-linked libraries" in reason

    linked = _annotate_row_fields({"kind": "imports", "items": [
        dict(base, library="libwidget.so", library_source="project_link",
             provenance="project_link")]})
    assert "provenance" not in linked["row_fields"]
    assert linked["row_fields_optional"]["provenance"] == reason
    assert "library_source" not in linked["row_fields"]
    sources = linked["row_fields_optional"]["library_source"]
    assert "project_link" in sources and "external-location" in sources

    page = _annotate_row_fields({"kind": "imports", "items": [
        dict(base, extra=1), dict(base)]})
    assert page["row_fields"] == ["address", "name", "raw_name", "kind", "library", "namespace"]
    assert page["row_fields_optional"]["extra"] == "present on some rows of this page only"

    plain = _annotate_row_fields({"kind": "strings", "items": [
        {"address": "0x1", "value": "a", "chars": 1, "length": 1, "type": "ascii",
         "section": ".rodata"}]})
    assert "code_ref_count" not in plain["row_fields"]
    assert plain["row_fields_optional"]["code_ref_count"] == (
        "--with-xrefs or --probable-format-strings")


def test_save_records_the_backing_database_for_restart_857(monkeypatch, tmp_path):
    """#857 review: after a save the live view's filename is restored to the
    ORIGINAL path on purpose (#256/#285), so nothing in the view says where its
    analysis now lives -- and `session restart` reopened the raw bytes, silently
    discarding the save. The bridge records the written database against the
    view and publishes it, which is the only thing that can tell a saved
    raw-loaded target from one deliberately opened raw."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    raw = tmp_path / "svc_a"
    raw.write_bytes(b"\x7fELF")
    # RE-HOMING fake: against one that never rebinds the filename, the
    # "filename went back to the raw file" assertion below proves nothing, and
    # an ordering bug between the re-home, the restore and the record is
    # invisible (#857 review round 3).
    bv = _RehomingSaveBV(str(raw))
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    # Register the view so it has a stable id to key the record on.
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    rows_before = instance.targets.refresh()
    assert rows_before[0]["database_path"] is None, (
        "a view with no saved database must report null, not a guessed path")

    # DEFAULT save (no --path): the narrative is "load raw, annotate, bn save",
    # which writes the adjacent sibling. An explicit --path here would be an
    # EXPORT and is deliberately not recorded.
    out = tmp_path / "svc_a.bndb"
    result = instance._save_database(None, None)

    assert result["saved"] is True
    # The live filename is back to the RAW file -- which is exactly why the row
    # needs the separate field.
    assert str(bv.file.filename) == str(raw)
    rows_after = instance.targets.refresh()
    assert rows_after[0]["filename"] == str(raw)
    assert rows_after[0]["database_path"] == str(out.resolve())


def test_closing_a_view_drops_its_recorded_database_857(monkeypatch, tmp_path):
    """The record is per-view state and must not outlive the view: a stale entry
    would send a restart at a database belonging to a target nobody has open."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    raw = tmp_path / "svc_b"
    raw.write_bytes(b"\x7fELF")
    bv = _SaveBV(str(raw), result=True, write=True)
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    instance.targets.refresh()
    instance._save_database(None, None)          # default save -> the sibling
    assert instance.targets.refresh()[0]["database_path"] is not None

    # A SECOND view stays open so the row list is non-empty, and what this half
    # asserts is the OBSERVABLE property: no stale database leaks onto a
    # surviving row.
    #
    # It does NOT cover the `_database_paths.pop` in `forget()`, and the round-5
    # comment claiming it did was false -- replacing that pop with `pass` leaves
    # this and every neighbouring module green. That is not a weak assertion, it
    # is an unobservable one: stable view ids are monotonic, so an entry left
    # behind can never be reissued to a future row, and the next complete
    # `refresh()` prunes it anyway. The pop is memory hygiene, and hygiene is
    # asserted as hygiene in `test_the_database_map_does_not_grow...` below
    # rather than pretended to be behaviour here (#857 r6).
    other = _SaveBV(str(tmp_path / "other"), result=True, write=True)
    instance.targets.forget(bv)
    monkeypatch.setattr(
        bridge, "_collect_open_views_state", lambda strict=False: ([other], True))

    rows = instance.targets.refresh()
    assert [r["filename"] for r in rows] == [str(tmp_path / "other")]
    assert all(r["database_path"] is None for r in rows), (
        "the closed view's recorded database must not survive onto anyone else")


def test_save_records_the_CACHE_database_for_restart_857(monkeypatch, tmp_path):
    """#857 review round 2 BLOCKER: the cache-fallback branch returned WITHOUT
    recording the database, so a read-only-mount save reported
    `database_path: null` and restart reopened the raw bytes -- discarding the
    only copy of that analysis, since an RO mount can never grow an adjacent
    `.bndb`. Round 1 named both save shapes and fixed only the sibling one.

    The adjacent write is failed at the BN seam rather than by chmod, so the test
    means the same thing when the suite runs as root."""
    raw = tmp_path / "ro" / "svc"
    raw.parent.mkdir()
    raw.write_bytes(b"\x7fELF")
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("BN_CACHE_DIR", str(cache_root))
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    class _ROSaveBV(_RehomingSaveBV):
        """Adjacent `<binary>.bndb` is unwritable; the cache copy succeeds.

        Derived from the RE-HOMING fake, not `_SaveBV`: real `create_database`
        rebinds the live view's filename to the file it wrote, and a fake that
        skips that cannot see an ordering bug between the re-home, the restore
        and the database record -- which is exactly the bug this test failed to
        catch in round 2 (#593's "the fake is more forgiving than real BN")."""

        def create_database(self, out: str):
            self.created_with = out
            if out == str(raw) + ".bndb":
                return False          # BN's "wrote nothing" answer
            Path(out).write_text("bndb")
            self.file.filename = out  # real BN rebinds the live view
            return True

    bv = _ROSaveBV(str(raw))
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    instance.targets.refresh()

    result = instance._save_database(None, None)

    assert result["fallback"] is True, result
    cache_db = result["path"]
    assert str(cache_root) in cache_db, cache_db
    assert not (tmp_path / "ro" / "svc.bndb").exists()
    # The live filename is back on the RO original, so the row is the only place
    # the cache database is named -- which is what restart reads.
    row = instance.targets.refresh()[0]
    assert row["filename"] == str(raw)
    assert row["database_path"] == cache_db


def test_save_in_place_records_no_separate_database_857(monkeypatch, tmp_path):
    """#857 review round 2 minor: `database_path` was set even when it WAS the
    file `filename` names -- a target loaded from a `.bndb` and saved in place --
    which contradicts the field's own contract and the runtime reference built on
    it. Uses the RE-HOMING fake, because a fake that never re-homes makes the
    filename assertions here vacuous (the other round-2 minor)."""
    db = tmp_path / "svc.bndb"
    db.write_text("bndb")
    bv = _RehomingSaveBV(str(db))
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    instance.targets.refresh()

    instance._save_database(None, None)

    row = instance.targets.refresh()[0]
    # The re-home really happened and was really undone -- which is what makes
    # the filename assertion mean something.
    assert bv.created_with == str(db)
    assert row["filename"] == str(db)
    assert row["database_path"] is None, (
        "saving in place adds no SEPARATE backing database, so the field that "
        "exists to name a divergence must stay null")


def test_save_onto_an_open_target_is_disclosed_at_save_time_857(monkeypatch, tmp_path):
    """#857 round-4 MAJOR. If a raw target's default save lands on a file that is
    ITSELF open as a second target, the two targets are one database from that
    moment: BN dedups views by file, so a later `session restart` reloads one
    file for both rows and the instance comes back with fewer targets.

    That is NOT fixable by choosing a different path, so the fix is that it stops
    being silent. Round 4's version of this test asserted only the pre-existing
    row state and pinned field existence, not a disclosure -- it was named for a
    disclosure the bridge did not emit. It now asserts the real one: a structured
    key naming the other target, and a rendered line."""
    from bn import formatters

    raw = tmp_path / "svc"
    raw.write_bytes(b"\x7fELF")
    sidecar = tmp_path / "svc.bndb"
    sidecar.write_text("bndb")
    raw_view = _RehomingSaveBV(str(raw))
    sidecar_view = _SaveBV(str(sidecar), result=True, write=True)
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance.targets, "resolve", lambda target: raw_view)
    monkeypatch.setattr(
        bridge, "_collect_open_views_state",
        lambda strict=False: ([raw_view, sidecar_view], True))
    instance.targets.refresh()

    # #867 SUPERSEDES the disclosure this test was written for. Disclosing an
    # irreversible write is the weaker half of the pair: the save had already
    # landed, and `session restart` then returned one target for both rows
    # (measured 2 -> 1, rc 0). The destination is now REFUSED before the
    # write, so nothing is lost and the caller is one command from safety.
    with pytest.raises(bridge.OperationFailure) as excinfo:
        instance._save_database(None, None)

    assert excinfo.value.status == "invalid_request"
    assert "already open as target" in excinfo.value.message
    assert "session restart" in excinfo.value.message
    assert str(sidecar) in excinfo.value.message
    # Nothing was written: the sidecar still holds what it held.
    assert sidecar.read_text() == "bndb"
    assert raw_view.created_with is None

    # THE payoff of #867, and the assertion worth keeping: the row state that
    # made the collapse reachable is never created. Under the old behaviour
    # the raw row's `database_path` was recorded as the sidecar -- the two
    # rows naming one database, which is what made `session restart` return
    # one target for both. Refusing before the write means neither row moved.
    rows = {r["filename"]: r for r in instance.targets.refresh()}
    assert rows[str(raw)]["database_path"] is None
    assert rows[str(sidecar)]["database_path"] is None


def test_a_save_with_no_other_target_on_that_file_discloses_nothing_857(monkeypatch, tmp_path):
    """The control: the collision key must not appear on an ordinary save, or the
    disclosure becomes noise an operator learns to skip."""
    from bn import formatters

    raw = tmp_path / "solo"
    raw.write_bytes(b"\x7fELF")
    bv = _RehomingSaveBV(str(raw))
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    instance.targets.refresh()

    result = instance._save_database(None, None)

    assert "collides_with_open_target" not in result
    assert "note" not in result
    assert "also open as target" not in formatters._render_save_text(result)


@pytest.mark.parametrize("home", ["raw", "sibling", "database"])
def test_exports_preserve_unsaved_changes_until_a_backing_save_1058(monkeypatch, tmp_path, home):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    filename = tmp_path / ("svc.bndb" if home == "database" else "svc")
    filename.write_bytes(b"original")
    bv = _RehomingSaveBV(str(filename))
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    instance.targets.refresh()
    if home == "sibling":
        instance._save_database(None)
    backing = None if home == "raw" else str(tmp_path / "svc.bndb")
    instance.targets.mark_dirty(bv)
    for copy in ("first.bndb", "svc.bndb.bndb"):
        result = instance._save_database(None, str(tmp_path / copy))
        assert result["export"] and result["unsaved"]
        assert result["backing_database"] == backing
        assert result["restart_path"] == (backing or str(filename))
        row = instance.targets.refresh()[0]
        assert row["unsaved"] is True
        assert (row["database_path"] or row["filename"]) == result["restart_path"]

    instance._save_database(None, backing)
    assert instance.targets.refresh()[0]["unsaved"] is False


def test_rehomed_target_does_not_restart_from_an_older_database_1058(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _RestoreFailSaveBV(str(tmp_path / "svc"))
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    instance.targets.refresh()
    instance.targets.note_database(bv, str(tmp_path / "svc.bndb"))
    instance.targets.mark_dirty(bv)
    copy = tmp_path / "other.bndb"
    result = instance._save_database(None, str(copy))
    assert result["rehomed"] and copy.exists()
    row = instance.targets.refresh()[0]
    assert not row["unsaved"]
    assert (row["database_path"] or row["filename"]) == str(copy)


def test_an_explicit_path_save_is_an_export_not_a_new_home_857(monkeypatch, tmp_path):
    """#857 round-4 REGRESSION introduced by this PR. `bn save --path <export>`
    is a copy-save: an export, not the target's new home. Recording it as the
    backing database re-pointed the target's restart identity at the copy, so a
    following `session restart` reopened the export instead of the database the
    target IS -- and if the export was a scratch file since deleted, that target
    failed to reload and was dropped.

    That is precisely the identity move `_restore_filename` exists to prevent
    (#256/#285), deferred one step to restart. At base the same restart reopened
    the target's own database.

    Uses the RE-HOMING fake, because `create_database` rebinds the live filename
    to the export and the restore is what puts it back -- the interaction this
    test is about."""
    own_db = tmp_path / "svc.bndb"
    own_db.write_text("bndb")
    export = tmp_path / "exports" / "svc-copy.bndb"
    export.parent.mkdir()
    bv = _RehomingSaveBV(str(own_db))
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    instance.targets.refresh()

    result = instance._save_database(None, str(export))

    assert result["saved"] is True
    assert bv.created_with == str(export.resolve())
    # Identity did not move: the live view is still its own database...
    assert str(bv.file.filename) == str(own_db)
    row = instance.targets.refresh()[0]
    assert row["filename"] == str(own_db)
    # ...and nothing points restart at the export.
    assert row["database_path"] is None, (
        "an explicit --path save is an export; recording it would make restart "
        "reopen the copy instead of the target's own database")


def test_an_explicit_save_to_its_OWN_sibling_is_still_recorded_857(monkeypatch, tmp_path):
    """#857 round-5 BLOCKER: the record was gated on the save's SPELLING, not its
    DESTINATION. `bn save <target>.bndb` -- an explicit path aimed at exactly the
    file a DEFAULT save would have chosen -- recorded nothing, so the row read
    `database_path: null`, restart reopened the raw bytes, and the saved analysis
    was discarded at rc 0 with no note, even though the sibling existed on disk.
    A regression against both the round-4 head and base (whose sidecar
    preference resolved the sibling).

    Same destination, two spellings, one outcome: that is the property."""
    raw = tmp_path / "svc"
    raw.write_bytes(b"\x7fELF")
    sibling = str(raw) + ".bndb"
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    def row_after(save_arg):
        bv = _RehomingSaveBV(str(raw))
        monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
        monkeypatch.setattr(
            bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
        instance.targets.refresh()
        instance._save_database(None, save_arg)
        row = instance.targets.refresh()[0]
        instance.targets.forget(bv)
        return row

    explicit = row_after(sibling)     # `bn save <target>.bndb`
    default = row_after(None)         # `bn save`

    assert explicit["database_path"] == sibling, (
        "an explicit path aimed at the target's own sibling is not an export")
    assert default["database_path"] == sibling
    assert explicit["database_path"] == default["database_path"], (
        "the same destination must record the same way whichever spelling asked "
        "for it -- the round-5 regression was exactly this asymmetry")


def test_an_explicit_save_to_the_cache_path_is_also_its_own_database_857(monkeypatch, tmp_path):
    """The other own-database destination: a caller naming the cache copy
    explicitly is still naming this target's database, not an export."""
    raw = tmp_path / "ro" / "svc"
    raw.parent.mkdir()
    raw.write_bytes(b"\x7fELF")
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "cache"))
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    cache_db = bridge._cache_bndb_path(str(raw), bridge._hash_file(raw).sha256)
    cache_db.parent.mkdir(parents=True, exist_ok=True)
    bv = _RehomingSaveBV(str(raw))
    bridge._stamp_opened_view(bv, bridge._load_identity(raw))   # as `bn load` does
    monkeypatch.setattr(instance.targets, "resolve", lambda target: bv)
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([bv], True))
    instance.targets.refresh()

    instance._save_database(None, str(cache_db))

    assert instance.targets.refresh()[0]["database_path"] == str(cache_db)


def test_the_database_map_does_not_grow_across_open_close_cycles_857(monkeypatch, tmp_path):
    """The hygiene invariant `forget()`'s pop actually provides, asserted as
    hygiene rather than disguised as behaviour.

    It reads the private map deliberately: stable view ids are monotonic, so a
    leaked entry can never be reissued to a row, which means the PUBLIC surface
    cannot distinguish a bridge that cleans up from one that accumulates an entry
    per save for its whole lifetime. A long-lived bridge doing many open/save/
    close cycles is exactly the shape that matters, and it is the one case where
    the private state IS the contract."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    for i in range(5):
        raw = tmp_path / f"svc{i}"
        raw.write_bytes(b"\x7fELF")
        bv = _RehomingSaveBV(str(raw))
        monkeypatch.setattr(instance.targets, "resolve", lambda target, _b=bv: _b)
        monkeypatch.setattr(
            bridge, "_collect_open_views_state", lambda strict=False, _b=bv: ([_b], True))
        instance.targets.refresh()
        instance._save_database(None, None)
        assert instance.targets._database_paths, "the save must have recorded one"
        instance.targets.forget(bv)

    assert instance.targets._database_paths == {}, (
        "every closed view's entry must be released: monotonic view ids mean a "
        "leak is invisible on the read path and simply accumulates"
    )


def test_a_reload_failure_names_the_database_it_tried_857(capsys):
    """#857 r6 minor: the `(tried <path>)` rendering had no test -- replacing the
    line with a no-op left 374 passing. A restart reloads a saved target from its
    backing database, so naming only the target's filename points the reader at a
    file that was never opened and hides the missing database."""
    from bn import formatters

    rendered = formatters._render_session_start_text({
        "instance_id": "core1", "pid": 4242, "socket_path": "/tmp/core1.sock",
        "restarted": True,
        "loaded": [
            {"path": "/fw/svc_a", "attempted_path": "/fw/svc_a.bndb",
             "error": "no such file or directory"},
            # No divergence: nothing extra to say, and no bare "(tried ...)".
            {"path": "/fw/svc_b", "attempted_path": "/fw/svc_b",
             "error": "permission denied"},
        ],
    })

    assert "/fw/svc_a (tried /fw/svc_a.bndb) [error: no such file or directory]" in rendered
    assert "/fw/svc_b [error: permission denied]" in rendered
    assert "svc_b (tried" not in rendered


def test_the_degraded_rehomed_save_also_discloses_a_collision_857(monkeypatch, tmp_path):
    """#857 r6 minor: the degraded `rehomed` return got its collision probe in the
    round-5 pass but was pinned only by a throwaway probe. It writes a real file
    and can land on another open target exactly like the clean path, and the
    disclosure is unconditional, so it is asserted here.

    `_RestoreFailSaveBV` is the repo's fake for this shape: `create_database`
    succeeds and re-homes, and the restore afterwards raises."""
    from bn import formatters

    raw = tmp_path / "svc"
    raw.write_bytes(b"\x7fELF")
    sidecar = tmp_path / "svc.bndb"
    sidecar.write_text("bndb")
    raw_view = _RestoreFailSaveBV(str(raw))
    sidecar_view = _SaveBV(str(sidecar), result=True, write=True)
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance.targets, "resolve", lambda target: raw_view)
    monkeypatch.setattr(
        bridge, "_collect_open_views_state",
        lambda strict=False: ([raw_view, sidecar_view], True))
    instance.targets.refresh()

    # #867: the destination collision is decided BEFORE the write, so it wins
    # over the degradation this test was named for -- the save never reaches
    # the re-home path, because it never reaches the write at all. That
    # ordering is the point: a degraded save that still collapses two targets
    # is not a better outcome than a refusal.
    with pytest.raises(bridge.OperationFailure) as excinfo:
        instance._save_database(None, None)

    assert excinfo.value.status == "invalid_request"
    assert "already open as target" in excinfo.value.message
    assert sidecar.read_text() == "bndb"          # nothing written


# --- #996 re-dogfood: every printed close suggestion runs as printed ---------


def _shell_argv(line: str, tmp_path: Path, shell: str = "sh") -> list[str]:
    """Run *line* through a real shell with a recording stub `bn` on PATH and
    return the argv `bn` received. The cwd holds an executable named `aaa` and
    `.` is on PATH, so an unquoted glob (`*`) or a `;` in a pasted line would
    run something else and the stub would not see the command it should."""
    import subprocess

    stub_dir = tmp_path / "stub"
    glob_dir = tmp_path / "globtrap"
    record = tmp_path / "argv.bin"
    if not stub_dir.exists():
        stub_dir.mkdir()
        glob_dir.mkdir()
        (stub_dir / "bn").write_text(f'#!/bin/sh\nprintf "%s\\0" "$@" > {record}\n')
        (stub_dir / "bn").chmod(0o755)
        (glob_dir / "aaa").write_text("#!/bin/sh\nexit 0\n")
        (glob_dir / "aaa").chmod(0o755)
    record.unlink(missing_ok=True)
    env = dict(os.environ, PATH=f"{stub_dir}:.:{os.environ.get('PATH', '')}")
    done = subprocess.run([shell, "-c", line], cwd=glob_dir, env=env,
                          capture_output=True, text=True, timeout=10)
    assert done.returncode == 0 and record.exists(), (line, done.stderr)
    return [part for part in record.read_bytes().decode().split("\0")][:-1]


def _close_suggestions(err: str) -> list[tuple[str, str | None]]:
    """Whole shell commands and the filename each row says it closes."""
    import re

    found: list[tuple[str, str | None]] = []
    lines = err.split("\n")
    for line in lines:
        command = re.match(r"^  (bn .*?)  # (?:active  )?view_id=\S*  target_id=\S*  (.*)$", line)
        if command:
            found.append((line, command.group(2)))
            continue
        hint = re.search(r"close it with `([^`]*)`", line)
        if hint:
            found.append((hint.group(1), None))
    return found


_SCENARIOS = {
    "several": ["/p/hello.bndb", "/p/hello2", "/p/a/x", "/p/b/x", "/p/-x.bndb"],
    "single": ["/p/-x.bndb"],
}


@pytest.mark.parametrize("scenario, argv, closes", [
    ("several", ["close", "-t", "nosuch"], None),                # unknown selector
    ("several", ["target", "close", "nosuch"], None),
    ("several", ["-i", "demo", "target", "close", "nosuch"], None),
    ("several", ["close", "-t", "x"], None),                     # ambiguous selector
    ("several", ["target", "close", "x"], None),
    ("several", ["close", "-t", "hello"], "/p/hello.bndb"),      # strip-only alias
    ("several", ["target", "close", "hello"], "/p/hello.bndb"),
    ("several", ["-i", "demo", "target", "close", "hello"], "/p/hello.bndb"),
    ("several", ["close", "--target=-x"], "/p/-x.bndb"),         # leading `-`
    ("several", ["target", "close", "--", "-x"], "/p/-x.bndb"),
    ("several", ["close"], None),                                # several open, no selector
    ("several", ["close", "-t", "active"], None),
    ("several", ["target", "close", "active"], None),
    ("several", ["close", "nosuch"], None),                      # bare name, no match
    ("several", ["close", "x"], None),                           # bare name, two matches
    ("single", ["target", "close", "nosuch"], None),                  # the ACTIVE row
    ("single", ["-i", "demo", "close", "-t", "nosuch"], None),
])
def test_every_close_refusal_suggestion_runs_as_printed_996(
    monkeypatch, tmp_path, capsys, scenario, argv, closes
):
    """#996 re-dogfood and re-check: each refusal of `bn close` / `bn target
    close` is run, then EVERY suggestion it printed is run as printed through
    a real `sh -c` -- the whole line for a `target close` row -- against a
    fresh copy of the same views. Each must succeed, close exactly the target
    it names, and stay routed to the instance the refusal was run with."""
    import bn.cli

    bridge = _load_bridge(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    paths = _SCENARIOS[scenario]
    routed = "demo" if "-i" in argv else None
    seen_instances: list[str | None] = []
    sent_ops: list[str] = []

    def fresh():
        instance = bridge.BinaryNinjaBridge()
        _hermetic_registry(instance, tmp_path)
        views = [_ClosableBV(p, session_id=str(i)) for i, p in enumerate(paths, 1)]
        _register_views(bridge, *views)
        instance.targets.refresh()

        def send(op, *, params=None, target=None, instance_id=None, **_kwargs):
            sent_ops.append(op)
            seen_instances.append(instance_id)
            request = {"op": op, "params": params or {}, "id": "r"}
            if target is not None:
                request["target"] = target
            response = instance.dispatch(request)
            if not response.get("ok"):
                raise bn.cli.BridgeError(response["error"])
            return response

        monkeypatch.setattr(bn.cli, "send_request", send)
        return views

    try:
        views = fresh()
        assert bn.cli.main(argv) == 2
        err = capsys.readouterr().err
        assert not any(v.closed for v in views)
        if argv == ["close"] or argv[-1] == "active":
            assert sent_ops == ["list_targets"], sent_ops
        suggestions = _close_suggestions(err)
        assert suggestions, err
        if "target" in argv:
            assert "  -t " not in err and "  * " not in err, err
        for line, filename in suggestions:
            suggested = _shell_argv(line, tmp_path)
            assert suggested[:1] != ["aaa"], line
            views = fresh()
            seen_instances.clear()
            rc = bn.cli.main(suggested)
            out = capsys.readouterr()
            assert rc == 0, (argv, line, out.err)
            assert set(seen_instances) == {routed}, (line, seen_instances)
            closed = [v.file.filename for v in views if v.closed]
            assert closed == [filename or closes], (line, closed)
    finally:
        bridge._headless_views.clear()


@pytest.mark.parametrize("argv", [
    ["save", "analysis output.bndb"],
    ["decompile", "entry"],
    ["strings", "--limit", "7"],
    ["symbol", "rename", "entry", "updated_entry"],
    ["close"],
])
@pytest.mark.parametrize("instance_argument", ["--instance=-demo", "-i-demo", "-i=-demo"])
def test_option_refusal_rows_replay_whole_shell_commands_1020(
    monkeypatch, tmp_path, capsys, argv, instance_argument
):
    import bn.cli
    from bn.target_hint import format_multi_target_hint

    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rows = [
        {"selector": "-odd'; *", "target_id": "9:1:1", "view_id": "1"},
        {"selector": "line\rbreak", "target_id": "9:2:2", "view_id": "2"},
    ]
    calls = []
    sent_ops = []

    def send(op, *, target=None, params=None, **kwargs):
        sent_ops.append(op)
        if op == "list_targets":
            return {"ok": True, "result": rows}
        if target not in ("-odd'; *", "9:2:2"):
            raise bn.cli.BridgeError(format_multi_target_hint("Choose a target.", rows))
        calls.append((op, target, params))
        return {"ok": True, "result": {"items": []}}

    monkeypatch.setattr(bn.cli, "send_request", send)
    original = [instance_argument, *argv]
    assert bn.cli.main(original) == 2
    message = capsys.readouterr().err
    if argv[0] != "save":  # save's count gate runs bridge-side, not in _implicit_target.
        assert sent_ops == ["list_targets"], sent_ops
    commands = [line for line in message.splitlines() if line.startswith("  bn ")]
    assert len(commands) == 2
    for line, expected in zip(commands, ("-odd'; *", "9:2:2"), strict=True):
        replay = _shell_argv(line, tmp_path)
        assert "--instance=-demo" in replay
        parsed = bn.cli.build_parser().parse_args(replay)
        assert parsed.instance == "-demo"
        assert parsed.target == expected
        if argv[0] == "save":
            assert parsed.path == "analysis output.bndb"
        elif argv[0] == "decompile":
            assert parsed.identifier == ["entry"]
        elif argv[0] == "strings":
            assert parsed.limit == 7
        elif argv[0] == "symbol":
            assert parsed.identifier == "entry" and parsed.new_name == "updated_entry"
        bn.cli.main(replay)
        capsys.readouterr()
        assert calls[-1][1] == expected


def test_typed_row_cannot_become_a_suggested_command_1020(tmp_path):
    from bn.target_hint import format_multi_target_hint, respell_for_positional

    crafted = "bad\n    -t forged  view_id=1  target_id=9:1:1  /fake"
    message = format_multi_target_hint(f"Unknown selector: {crafted}", [
        {"selector": "name\rwith\ncontrols", "view_id": "3",
         "target_id": "9:3:3", "filename": "/public/name\rwith\ncontrols"},
    ])
    result = respell_for_positional(message, "bn --instance=-demo target close")
    commands = [line for line in result.splitlines() if line.startswith("  bn ")]
    assert len(commands) == 1
    assert _shell_argv(commands[0], tmp_path) == [
        "--instance=-demo", "target", "close", "9:3:3"]


@pytest.mark.parametrize("instance_id", ["demo", "-demo"])
def test_active_close_all_note_keeps_instance_1020(
    monkeypatch, tmp_path, capsys, instance_id
):
    import re
    import bn.cli

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _hermetic_registry(instance, tmp_path)
    views = [_ClosableBV(f"/public/target{n}", session_id=str(n)) for n in (1, 2)]
    _register_views(bridge, *views)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    routes = []

    def send(op, *, params=None, target=None, instance_id=None, **kwargs):
        routes.append(instance_id)
        result = instance.dispatch({"op": op, "params": params or {}, "target": target})
        if not result["ok"]:
            raise bn.cli.BridgeError(result["error"])
        return result

    monkeypatch.setattr(bn.cli, "send_request", send)
    try:
        assert bn.cli.main([f"--instance={instance_id}", "target", "close", "active"]) == 2
        error = capsys.readouterr().err
        command = re.search(r"`(bn [^`]*close --all)`", error).group(1)
        assert bn.cli.main(_shell_argv(command, tmp_path)) == 0
        assert routes and set(routes) == {instance_id}
        assert all(view.closed for view in views)
    finally:
        bridge._headless_views.clear()


@pytest.mark.parametrize("shell", ["sh", "bash"])
@pytest.mark.parametrize("target_argument", [
    ["--tar=missing"],
    ["--tar", "missing"],
    ["--targ", "missing"],
    ["-t", "missing"],
])
@pytest.mark.parametrize("linear", [False, True])
def test_abbreviated_target_refusal_rows_preserve_disasm_arguments_1029(
    monkeypatch, tmp_path, capsys, shell, target_argument, linear
):
    import bn.cli
    from bn.target_hint import format_multi_target_hint

    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rows = [
        {"selector": "-odd'; *", "target_id": "9:1:1", "view_id": "1"},
        {"selector": "line\rbreak", "target_id": "9:2:2", "view_id": "2"},
    ]
    calls = []

    def send(op, *, target=None, params=None, instance_id=None, **kwargs):
        calls.append((op, target, params, instance_id))
        if target == "missing":
            raise bn.cli.BridgeError(format_multi_target_hint("Unknown target.", rows))
        assert target in ("-odd'; *", "9:2:2")
        return {"ok": True, "result": {"text": "0x401000  nop"}}

    monkeypatch.setattr(bn.cli, "send_request", send)
    original = ["--instance=-demo", "disasm", "0x401000"]
    if linear:
        original.append("--linear")
    original.extend(target_argument)
    assert bn.cli.main(original) == 2
    message = capsys.readouterr().err
    assert len(calls) == 1 and calls[0][1] == "missing"
    expected_params = calls[0][2]
    assert expected_params["identifier"] == "0x401000"
    assert expected_params.get("linear") == (32 if linear else None)
    commands = [line for line in message.splitlines() if line.startswith("  bn ")]
    assert len(commands) == 2, message
    for line, target in zip(commands, ("-odd'; *", "9:2:2"), strict=True):
        replay = _shell_argv(line, tmp_path, shell)
        parsed = bn.cli.build_parser().parse_args(replay)
        assert parsed.target == target
        assert parsed.instance == "-demo"
        assert parsed.identifier == "0x401000"
        assert parsed.linear == (32 if linear else None)
        calls.clear()
        assert bn.cli.main(replay) == 0
        capsys.readouterr()
        assert calls == [("disasm", target, expected_params, "-demo")]


@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_close_refusal_replay_preserves_json_output_artifact_1029(
    monkeypatch, tmp_path, capsys, shell
):
    import bn.cli

    bridge = _load_bridge(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    artifact = tmp_path / "close result.artifact"
    paths = ["/p/first.bndb", "/p/second.bndb"]
    calls = []

    def fresh():
        instance = bridge.BinaryNinjaBridge()
        _hermetic_registry(instance, tmp_path)
        views = [_ClosableBV(path, session_id=str(i))
                 for i, path in enumerate(paths, 1)]
        _register_views(bridge, *views)
        instance.targets.refresh()

        def send(op, *, params=None, target=None, instance_id=None, **kwargs):
            calls.append((op, instance_id))
            response = instance.dispatch({"op": op, "params": params or {}, "target": target})
            if not response["ok"]:
                raise bn.cli.BridgeError(response["error"])
            return response

        monkeypatch.setattr(bn.cli, "send_request", send)
        return views

    try:
        views = fresh()
        artifact.write_text("existing output")
        assert bn.cli.main([
            "--instance=-demo", "close", "--format", "json",
            "--out", artifact.name,
        ]) == 2
        error = capsys.readouterr().err
        assert calls == [("list_targets", "-demo")], calls
        assert not any(view.closed for view in views)
        assert artifact.read_text() == "existing output"
        suggestions = _close_suggestions(error)
        assert len(suggestions) == 2, error
        for line, filename in suggestions:
            replay = _shell_argv(line, tmp_path, shell)
            parsed = bn.cli.build_parser().parse_args(replay)
            assert parsed.format == "json"
            assert parsed.out == artifact
            assert parsed.instance == "-demo"
            views = fresh()
            calls.clear()
            artifact.write_text("existing output")
            assert bn.cli.main(replay) == 0
            capsys.readouterr()
            assert [view.file.filename for view in views if view.closed] == [filename]
            assert calls == [("close_binary", "-demo")]
            payload = json.loads(artifact.read_text())
            assert [item["path"] for item in payload["closed"]] == [filename]
    finally:
        bridge._headless_views.clear()


@pytest.mark.parametrize("shell", ["sh", "bash"])
@pytest.mark.parametrize("active", [False, True])
def test_raw_target_row_filename_cannot_execute_shell_metadata(tmp_path, shell, active):
    import subprocess
    from bn.target_hint import target_row

    row = target_row({
        "selector": "sample;touch SELECTOR_MARKER",
        "filename": "/public/sample;touch FILENAME_MARKER; $(touch SUBSTITUTION_MARKER)",
        "target_id": "9:1:1", "view_id": "1", "active": active,
    })
    subprocess.run([shell, "-c", row], cwd=tmp_path, capture_output=True, timeout=10)
    assert not any((tmp_path / name).exists() for name in (
        "SELECTOR_MARKER", "FILENAME_MARKER", "SUBSTITUTION_MARKER",
    ))
