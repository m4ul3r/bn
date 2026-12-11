"""`project_ops.ProjectManager` and its free functions against a fake project.

Everything here is behaviour a `bn project ...` caller can observe: selector
grammar, file rows, the first-save recipe, the ownership guard. The fake
`Project`/`ProjectFile`/`ProjectFolder` model measured BN behaviour (opaque
extensionless blobs under `data/`,
`create_file(b"")` writing nothing, `get_files_in_folder`).
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path

import pytest

from _bridge_fakes import _load_bridge
from _project_fakes import (
    SQLITE_MAGIC, FakeProject, FakeProjectException, FakeProjectFile,
)


@pytest.fixture
def po(monkeypatch):
    """The project_ops module loaded against the shared fake `binaryninja`."""
    _load_bridge(monkeypatch)
    module = sys.modules["bn_test_bridge.project_ops"]
    fake_bn = sys.modules["binaryninja"]
    fake_bn.ProjectFile = FakeProjectFile
    fake_bn.ProjectException = FakeProjectException
    return module


@pytest.fixture
def bnpr(tmp_path):
    root = tmp_path / "demo.bnpr"
    root.mkdir()
    (root / "project.bnpm").write_bytes(SQLITE_MAGIC)
    return root


@pytest.fixture
def opened(po, bnpr, monkeypatch):
    """`(manager, project)` with the fake project already open in the manager."""
    project = FakeProject(bnpr)
    fake_bn = sys.modules["binaryninja"]
    fake_bn.Project = types.SimpleNamespace(open_project=lambda path: project)
    manager = po.ProjectManager()
    monkeypatch.setattr(po, "find_other_owner", lambda path, *, self_pid: None)
    manager.open(str(bnpr), self_pid=os.getpid())
    yield manager, project
    manager.close()


class FakeTargets:
    """What `save_project_database` tells the bridge's TargetManager."""

    def __init__(self, binding=None):
        self.binding = binding
        self.cleared: list = []
        self.databases: list = []
        self.project_databases: list = []

    def project_binding(self, bv):
        return self.binding

    def refresh(self):
        return []

    def clear_dirty(self, bv):
        self.cleared.append(bv)

    def note_database(self, bv, path):
        self.databases.append((bv, path))

    def note_project_database(self, bv, file_id, path):
        self.project_databases.append((bv, file_id, path))


def _bridge(manager, targets=None):
    bridge = types.SimpleNamespace(projects=manager, targets=targets or FakeTargets())
    bridge._loaded_target_row = lambda rows, bv: None
    bridge.registry_writes = 0

    def _write():
        bridge.registry_writes += 1

    bridge._write_registry = _write
    return bridge


class SaveBV:
    """A project-backed view: `create_database` writes a SQLite-looking blob."""

    def __init__(self, pf, *, has_database=False, snapshot_ok=True, create_result=True):
        self.project_file = pf
        self.file = types.SimpleNamespace(
            filename=pf.path_on_disk, has_database=has_database,
            save_auto_snapshot=lambda: snapshot_ok)
        self._create_result = create_result
        self.created_with: str | None = None
        self.parent_existed: bool | None = None

    def create_database(self, dest: str) -> bool:
        self.created_with = dest
        self.parent_existed = Path(dest).parent.is_dir()
        if self._create_result:
            Path(dest).write_bytes(SQLITE_MAGIC + b"\x00" * 16)
        return self._create_result


# --- canonical path ---------------------------------------------------------


def test_canonical_project_path_accepts_dir_and_bnpm(po, bnpr):
    assert po.canonical_project_path(str(bnpr)) == bnpr.resolve()
    assert po.canonical_project_path(str(bnpr / "project.bnpm")) == bnpr.resolve()


# --- open -------------------------------------------------------------------


def test_open_refuses_a_directory_without_project_bnpm(po, tmp_path, monkeypatch):
    plain = tmp_path / "not_a_project"
    plain.mkdir()
    manager = po.ProjectManager()
    with pytest.raises(RuntimeError, match="Not a Binary Ninja project"):
        manager.open(str(plain), self_pid=os.getpid())
    assert manager.current is None


def test_open_twice_same_path_reports_opened_false(opened, bnpr):
    manager, project = opened
    state, again = manager.open(str(bnpr / "project.bnpm"), self_pid=os.getpid())
    assert again is False
    assert state.project is project
    assert state.path == str(bnpr.resolve())


def test_open_a_different_project_while_one_is_open_is_refused(opened, tmp_path):
    manager, _ = opened
    other = tmp_path / "other.bnpr"
    other.mkdir()
    (other / "project.bnpm").write_bytes(SQLITE_MAGIC)
    with pytest.raises(RuntimeError, match="different project is already open"):
        manager.open(str(other), self_pid=os.getpid())


def test_open_wraps_project_exception_with_the_licence_hint(po, bnpr, monkeypatch):
    def boom(path):
        raise FakeProjectException("Failed to open project")

    sys.modules["binaryninja"].Project = types.SimpleNamespace(open_project=boom)
    monkeypatch.setattr(po, "find_other_owner", lambda path, *, self_pid: None)
    manager = po.ProjectManager()
    with pytest.raises(RuntimeError) as refused:
        manager.open(str(bnpr), self_pid=os.getpid())
    text = str(refused.value)
    assert "could not open project" in text and "Failed to open project" in text
    assert "Commercial or Ultimate" in text
    assert manager.current is None
    replacement = FakeProject(bnpr)
    sys.modules["binaryninja"].Project = types.SimpleNamespace(open_project=lambda path: replacement)
    manager.open(str(bnpr), self_pid=os.getpid())
    manager.close()


def test_close_releases_the_handle_and_the_state(opened):
    manager, project = opened
    state = manager.close()
    assert state is not None and project.closed is True
    assert manager.current is None
    with pytest.raises(RuntimeError, match="No project is open"):
        manager.require()


def _subprocess_open(po, bnpr, tmp_path, *, readonly_parent=False, umask=None, group_peer=False):
    """An unrelated interpreter, registry and fake native handle."""
    script = """
import importlib, json, os, sys, types
package = types.ModuleType("lease_test_bridge")
package.__path__ = [sys.argv[1]]
sys.modules[package.__name__] = package
po = importlib.import_module("lease_test_bridge.project_ops")
calls = []
def native_open(path):
    calls.append(path)
    return types.SimpleNamespace(id="fake", name="fake", close=lambda: None)
sys.modules["binaryninja"] = types.SimpleNamespace(
    Project=types.SimpleNamespace(open_project=native_open))
if sys.argv[4]:
    os.umask(int(sys.argv[4]))
if sys.argv[5] == "group":
    assert os.geteuid() == 0
    os.setgroups([])
    os.setuid(65534)  # distinct user, retaining the project owner's primary group
if sys.argv[3] == "readonly":
    # Import while privileged, then drop privilege before exercising filesystem
    # access. Root must not make the read-only-parent regression vacuous.
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    assert not os.access(os.path.dirname(sys.argv[2]), os.W_OK)
manager = po.ProjectManager()
try:
    manager.open(sys.argv[2], self_pid=os.getpid())
except RuntimeError as exc:
    result = {"opened": False, "error": str(exc), "native_calls": len(calls)}
else:
    result = {"opened": True, "native_calls": len(calls)}
    manager.close()
print(json.dumps(result))
"""
    completed = subprocess.run(
        [
            sys.executable, "-c", script, str(Path(po.__file__).parent), str(bnpr),
            "readonly" if readonly_parent else "",
            str(umask) if umask is not None else "",
            "group" if group_peer else "",
        ],
        env={**os.environ, "BN_CACHE_DIR": str(tmp_path / "independent-cache")},
        text=True, capture_output=True, timeout=15, check=True,
    )
    return json.loads(completed.stdout)


def test_lifetime_lease_blocks_independent_process_and_reopens(opened, po, bnpr, tmp_path):
    manager, _ = opened
    lock = bnpr / po._LEASE_FILENAME
    inode = lock.stat().st_ino
    refused = _subprocess_open(po, bnpr, tmp_path)
    assert refused["opened"] is False
    assert refused["native_calls"] == 0
    assert "exclusive project lease is held" in refused["error"]
    manager.close()
    assert lock.stat().st_ino == inode
    assert _subprocess_open(po, bnpr, tmp_path) == {"opened": True, "native_calls": 1}
    manager.open(str(bnpr), self_pid=os.getpid())
    assert lock.stat().st_ino == inode
    assert _subprocess_open(po, bnpr, tmp_path)["opened"] is False


def test_lease_is_acquired_before_native_open(po, bnpr, monkeypatch, tmp_path):
    monkeypatch.setattr(po, "find_other_owner", lambda path, *, self_pid: None)
    project = FakeProject(bnpr)

    def native_open(path):
        refused = _subprocess_open(po, bnpr, tmp_path)
        assert refused["opened"] is False
        assert refused["native_calls"] == 0
        return project

    sys.modules["binaryninja"].Project = types.SimpleNamespace(open_project=native_open)
    manager = po.ProjectManager()
    try:
        manager.open(str(bnpr), self_pid=os.getpid())
    finally:
        manager.close()


@pytest.mark.parametrize("failure", ["exception", "none", "interrupt"])
def test_failed_open_releases_lease_and_descriptor(po, bnpr, monkeypatch, tmp_path, failure):
    monkeypatch.setattr(po, "find_other_owner", lambda path, *, self_pid: None)
    descriptors = []
    flock = fcntl.flock

    def record_flock(fd, operation):
        descriptors.append(fd)
        return flock(fd, operation)

    monkeypatch.setattr(po.fcntl, "flock", record_flock)

    def native_open(path):
        if failure == "exception":
            raise FakeProjectException("open failed")
        if failure == "interrupt":
            raise KeyboardInterrupt()
        return None

    sys.modules["binaryninja"].Project = types.SimpleNamespace(open_project=native_open)
    manager = po.ProjectManager()
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else RuntimeError):
        manager.open(str(bnpr), self_pid=os.getpid())
    assert manager.current is None
    assert manager._lease_fd is None
    assert manager._gate_fd is None
    assert len(descriptors) == 2
    for fd in descriptors:
        with pytest.raises(OSError) as closed:
            os.fstat(fd)
        assert closed.value.errno == errno.EBADF
    assert _subprocess_open(po, bnpr, tmp_path)["opened"] is True


def test_contended_open_closes_unused_descriptor(opened, po, bnpr, monkeypatch):
    descriptors = []
    flock = fcntl.flock

    def record_flock(fd, operation):
        descriptors.append(fd)
        return flock(fd, operation)

    monkeypatch.setattr(po.fcntl, "flock", record_flock)
    competitor = po.ProjectManager()
    with pytest.raises(RuntimeError, match="exclusive project lease"):
        competitor.open(str(bnpr), self_pid=os.getpid())
    assert competitor.current is None
    assert competitor._lease_fd is None
    assert competitor._gate_fd is None
    assert len(descriptors) == 2
    for fd in descriptors:
        with pytest.raises(OSError) as closed:
            os.fstat(fd)
        assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize("failure", ["exception", "false"])
def test_failed_close_preserves_state_cache_and_lease(opened, po, bnpr, tmp_path, failure):
    manager, project = opened
    state = manager.current
    manager.export_cache[("file", 1, 2)] = object()
    original_close = project.close

    def fail_close():
        if failure == "false":
            return False
        raise FakeProjectException("close failed")

    project.close = fail_close
    try:
        with pytest.raises(RuntimeError, match="could not close project"):
            manager.close()
        assert manager.current is state
        assert manager.export_cache
        assert _subprocess_open(po, bnpr, tmp_path)["opened"] is False
    finally:
        project.close = original_close
    manager.close()
    assert not manager.export_cache
    assert _subprocess_open(po, bnpr, tmp_path)["opened"] is True


def test_inherited_manager_cannot_unlock_parent_lease(opened, po, bnpr, tmp_path):
    manager, _ = opened
    lease_fd = manager._lease_fd
    pid = os.fork()
    if pid == 0:
        try:
            try:
                manager.close()
            except RuntimeError as exc:
                assert "after fork" in str(exc)
            else:
                raise AssertionError("inherited manager was usable")
            assert not po._LEASE_OWNERS
            try:
                os.fstat(lease_fd)
            except OSError as exc:
                assert exc.errno == errno.EBADF
            else:
                raise AssertionError("child retained the parent's lease descriptor")
        except BaseException:
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert _subprocess_open(po, bnpr, tmp_path)["opened"] is False
    manager.close()
    assert _subprocess_open(po, bnpr, tmp_path)["opened"] is True


def test_lifetime_owner_retains_handle_when_bridge_reference_is_dropped(
    po, bnpr, tmp_path, monkeypatch,
):
    project = FakeProject(bnpr)
    sys.modules["binaryninja"].Project = types.SimpleNamespace(open_project=lambda path: project)
    monkeypatch.setattr(po, "find_other_owner", lambda path, *, self_pid: None)
    manager = po.ProjectManager()
    manager.open(str(bnpr), self_pid=os.getpid())
    retained = weakref.ref(manager)
    del manager
    try:
        assert retained() is not None
        assert retained().current.project is project
        assert _subprocess_open(po, bnpr, tmp_path)["opened"] is False
    finally:
        retained().close()
    assert retained() is None
    assert _subprocess_open(po, bnpr, tmp_path)["opened"] is True


def test_set_rootfs_checks_native_result_and_readback(po, opened):
    manager, project = opened
    metadata = {}

    def store(key, value):
        metadata[key] = value
        return True

    project.store_metadata = store
    project.query_metadata = metadata.__getitem__
    value = {"version": po.ROOTFS_METADATA_VERSION, "root": "/firmware", "libs": {}}
    manager.set_rootfs(value)
    assert manager.get_rootfs() == value
    project.store_metadata = lambda key, value: False
    with pytest.raises(RuntimeError, match="returned False"):
        manager.set_rootfs(value)
    project.store_metadata = lambda key, value: True
    with pytest.raises(RuntimeError, match="did not match"):
        manager.set_rootfs({**value, "root": "/different"})


def test_create_handoff_excludes_process_and_adopts_without_reopening(po, tmp_path):
    root = tmp_path / "created.bnpr"
    created = FakeProject(root)

    def native_create(path, name):
        assert path == str(root)
        assert name == "created"
        root.mkdir()
        (root / "project.bnpm").write_bytes(SQLITE_MAGIC)
        refused = _subprocess_open(po, root, tmp_path)
        assert refused["opened"] is False
        assert refused["native_calls"] == 0
        assert "open/create is in progress" in refused["error"]
        return created

    # There deliberately is no open_project method: creation must not reopen.
    sys.modules["binaryninja"].Project = types.SimpleNamespace(create_project=native_create)
    manager = po.ProjectManager()
    try:
        state = manager.create(str(root), "created")
        assert state.project is created
        assert not created.closed
        assert manager._gate_fd is None
        assert manager._lease_fd is not None
        assert _subprocess_open(po, root, tmp_path)["opened"] is False
    finally:
        manager.close()
    assert created.closed
    assert _subprocess_open(po, root, tmp_path)["opened"] is True


@pytest.mark.parametrize("failure", ["exception", "none"])
def test_failed_create_releases_parent_gate(po, bnpr, tmp_path, failure):
    def native_create(path, name):
        if failure == "exception":
            raise FakeProjectException("creation failed")
        return None

    sys.modules["binaryninja"].Project = types.SimpleNamespace(create_project=native_create)
    manager = po.ProjectManager()
    with pytest.raises(RuntimeError, match="could not create project"):
        manager.create(str(tmp_path / "failed.bnpr"), "failed")
    assert manager.current is None
    assert manager._gate_fd is None
    assert manager._lease_fd is None
    assert _subprocess_open(po, bnpr, tmp_path)["opened"] is True


def test_failed_creation_handoff_and_close_keeps_parent_gate(po, tmp_path, monkeypatch):
    root = tmp_path / "created.bnpr"
    created = FakeProject(root)
    original_close = created.close

    def native_create(path, name):
        root.mkdir()
        (root / "project.bnpm").write_bytes(SQLITE_MAGIC)
        return created

    def lease_failure(canonical):
        raise OSError("could not create lease file")

    def close_failure():
        raise FakeProjectException("close failed")

    created.close = close_failure
    sys.modules["binaryninja"].Project = types.SimpleNamespace(create_project=native_create)
    manager = po.ProjectManager()
    monkeypatch.setattr(manager, "_acquire_lease", lease_failure)
    try:
        with pytest.raises(RuntimeError, match="could not close project"):
            manager.create(str(root), "created")
        assert manager.current.project is created
        assert manager._gate_fd is not None
        assert manager._lease_fd is None
        refused = _subprocess_open(po, root, tmp_path)
        assert refused["opened"] is False
        assert "open/create is in progress" in refused["error"]
    finally:
        created.close = original_close
        manager.close()
    assert manager._gate_fd is None
    assert _subprocess_open(po, root, tmp_path)["opened"] is True


@pytest.mark.parametrize("close_fails", [False, True])
def test_native_property_failure_keeps_handle_protected_until_closed(
    po, bnpr, tmp_path, monkeypatch, close_fails,
):
    class BrokenProperties:
        closed = False

        @property
        def id(self):
            raise FakeProjectException("property failed")

        def close(self):
            if close_fails and not self.closed:
                raise FakeProjectException("close failed")
            self.closed = True

    project = BrokenProperties()
    sys.modules["binaryninja"].Project = types.SimpleNamespace(open_project=lambda path: project)
    monkeypatch.setattr(po, "find_other_owner", lambda path, *, self_pid: None)
    manager = po.ProjectManager()
    try:
        with pytest.raises(RuntimeError if close_fails else FakeProjectException):
            manager.open(str(bnpr), self_pid=os.getpid())
        assert (manager.current is not None) is close_fails
        assert _subprocess_open(po, bnpr, tmp_path)["opened"] is not close_fails
    finally:
        project.closed = True
        manager.close()


# --- ownership guard ---------------------------------------------------------


def _registry_tree(po, monkeypatch, tmp_path, payloads: dict[str, dict]):
    instances = tmp_path / "instances"
    instances.mkdir()
    for name, payload in payloads.items():
        (instances / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(po, "instances_dir", lambda: instances)
    monkeypatch.setattr(po, "bridge_registry_path", lambda: instances / "default.json")


@pytest.mark.parametrize(
    "verdict, alive, refused",
    [
        ("proven", True, True),
        ("mismatch", True, False),
        ("unrecorded", False, False),
        ("unrecorded", True, True),
    ],
)
def test_open_ownership_guard(po, bnpr, tmp_path, monkeypatch, verdict, alive, refused):
    canonical = str(bnpr.resolve())
    _registry_tree(po, monkeypatch, tmp_path, {
        "other-bridge": {"instance_id": "other-bridge", "pid": 4242,
                         "project": {"path": canonical, "id": "p", "name": "demo"}},
    })
    monkeypatch.setattr(po, "identity_verdict", lambda payload, pid: verdict)

    def fake_kill(pid, sig):
        assert sig == 0
        if not alive:
            raise ProcessLookupError(pid)

    monkeypatch.setattr(po.os, "kill", fake_kill)
    project = FakeProject(bnpr)
    sys.modules["binaryninja"].Project = types.SimpleNamespace(open_project=lambda p: project)
    manager = po.ProjectManager()
    if refused:
        with pytest.raises(RuntimeError) as exc:
            manager.open(str(bnpr), self_pid=os.getpid())
        text = str(exc.value)
        assert "already open in bridge instance other-bridge (pid 4242)" in text
        assert f"bn project attach {canonical}" in text and "-i other-bridge" in text
        assert manager.current is None
    else:
        _, opened = manager.open(str(bnpr), self_pid=os.getpid())
        assert opened is True
        manager.close()


def test_ownership_guard_skips_own_pid_and_other_projects(po, bnpr, tmp_path, monkeypatch):
    canonical = str(bnpr.resolve())
    _registry_tree(po, monkeypatch, tmp_path, {
        "me": {"instance_id": "me", "pid": os.getpid(),
               "project": {"path": canonical, "id": "p", "name": "demo"}},
        "elsewhere": {"instance_id": "elsewhere", "pid": 4343,
                      "project": {"path": "/elsewhere/x.bnpr", "id": "q", "name": "x"}},
        "noproject": {"instance_id": "noproject", "pid": 4444, "project": None},
    })
    monkeypatch.setattr(po, "identity_verdict", lambda payload, pid: "proven")
    assert po.find_other_owner(canonical, self_pid=os.getpid()) is None


# --- selectors ---------------------------------------------------------------


@pytest.fixture
def populated(opened):
    manager, project = opened
    fw = project.add_folder("fw")
    app = project.add_file("app", fw, file_id="11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
    app_db = project.add_file("app.bndb", fw, data=SQLITE_MAGIC + b"\x00" * 8,
                              file_id="22222222-bbbb-4bbb-8bbb-bbbbbbbbbbbb")
    loose = project.add_file("loader", None, file_id="33333333-cccc-4ccc-8ccc-cccccccccccc")
    return manager, project, types.SimpleNamespace(fw=fw, app=app, app_db=app_db, loose=loose)


def test_resolve_file_by_full_id(populated):
    manager, _, f = populated
    assert manager.resolve_file(f.app.id) is f.app


def test_resolve_file_by_path_with_and_without_leading_slash(populated):
    manager, _, f = populated
    assert manager.resolve_file("/fw/app.bndb") is f.app_db
    assert manager.resolve_file("fw/app.bndb") is f.app_db
    assert manager.resolve_file("loader") is f.loose


def test_resolve_file_by_unique_bare_name(populated):
    manager, _, f = populated
    assert manager.resolve_file("app") is f.app


def test_resolve_file_ambiguous_path_lists_both_ids(populated):
    manager, project, f = populated
    twin = project.add_file("app", f.fw, file_id="44444444-dddd-4ddd-8ddd-dddddddddddd")
    with pytest.raises(RuntimeError) as exc:
        manager.resolve_file("fw/app")
    text = str(exc.value)
    assert text.startswith("Ambiguous project file selector: 'fw/app' matches 2 files")
    assert f"  {f.app.id}  /fw/app" in text and f"  {twin.id}  /fw/app" in text


def test_resolve_file_id_prefix_needs_eight_characters(populated):
    manager, _, f = populated
    assert manager.resolve_file("11111111") is f.app
    assert manager.resolve_file("22222222-bb") is f.app_db
    with pytest.raises(RuntimeError, match="No project file matches '1111111'"):
        manager.resolve_file("1111111")


def test_resolve_file_miss_suggests_nearest_names_and_hides_the_ledger_1077(po, populated):
    # #1077: a miss used to dump up to 50 rows in storage order, findings
    # ledger records included. It now suggests the files whose names are
    # nearest the selector's basename -- at most five, in a fixed order --
    # and never a `/.bn-findings/` record.
    manager, project, f = populated
    ledger = project.add_folder(po.FINDINGS_FOLDER)
    finding = project.add_folder("F-0001", ledger)
    project.add_file("1.json", finding, data=b"{}")
    project.add_file("appp.json", finding, data=b"{}")
    for i in range(8):
        project.add_file(f"app-{i}", f.fw)

    with pytest.raises(RuntimeError) as exc:
        manager.resolve_file("fw/appp")
    lines = str(exc.value).splitlines()
    assert lines[0] == "No project file matches 'fw/appp'. Nearest by file name:"
    assert lines[-1] == "Full listing: `bn project files`."
    rows = lines[1:-1]
    assert rows[:2] == [f"  {f.app.id}  /fw/app", f"  {f.app_db.id}  /fw/app.bndb"]
    assert len(rows) == 5
    assert rows[2:] == sorted(rows[2:], key=lambda r: r.rsplit("  ", 1)[-1])
    assert not any(".bn-findings" in line or ".json" in line for line in lines)

    with pytest.raises(RuntimeError) as exc:
        manager.resolve_file("nope")
    assert str(exc.value) == (
        "No project file matches 'nope'; no project file has a similar name. "
        "Full listing: `bn project files`."
    )


def test_resolve_file_rejects_non_string(populated):
    manager, _, _ = populated
    with pytest.raises(RuntimeError, match="non-empty string"):
        manager.resolve_file(None)


# --- sibling database -------------------------------------------------------


def test_sibling_database_found_for_raw_file(populated):
    manager, _, f = populated
    assert manager.sibling_database(f.app) is f.app_db


def test_sibling_database_is_none_for_a_bndb_itself(populated):
    manager, _, f = populated
    assert manager.sibling_database(f.app_db) is None


def test_sibling_database_ambiguity_is_distinct_from_absence(populated):
    manager, project, f = populated
    duplicate = project.add_file("app.bndb", f.fw)
    with pytest.raises(RuntimeError, match="Ambiguous") as error:
        manager.sibling_database(f.app)
    assert f.app_db.id in str(error.value) and duplicate.id in str(error.value)
    assert manager.file_row(f.app)["sibling_database_id"] is None
    assert manager.sibling_database(f.loose) is None


def test_sibling_database_ignores_a_same_named_file_in_another_folder(populated):
    manager, project, f = populated
    project.add_file("loader.bndb", f.fw)
    assert manager.sibling_database(f.loose) is None


# --- file rows ---------------------------------------------------------------


def test_file_row_reports_kind_size_open_target_and_sibling(populated):
    manager, _, f = populated
    raw = manager.file_row(f.app, {f.app.id: "17"})
    assert raw["is_database"] is False
    assert raw["size"] == 4 and raw["exists_on_disk"] is True
    assert raw["open_target_id"] == "17"
    assert raw["sibling_database_id"] == f.app_db.id
    assert raw["path"] == "/fw/app" and raw["folder"] == "/fw" and raw["name"] == "app"

    db = manager.file_row(f.app_db)
    assert db["is_database"] is True
    assert db["size"] == len(SQLITE_MAGIC) + 8
    assert db["open_target_id"] is None and db["sibling_database_id"] is None


def test_file_row_for_a_file_with_no_blob(populated):
    manager, project, _ = populated
    ghost = project.add_file("ghost", None, data=None)
    row = manager.file_row(ghost)
    assert row["exists_on_disk"] is False
    assert row["size"] is None and row["is_database"] is False
    assert row["folder"] == ""


# --- folders -----------------------------------------------------------------


def test_ensure_folder_creates_nested_folders_once_and_reuses_them(populated):
    manager, project, f = populated
    before = len(project.folders)
    leaf = manager.ensure_folder("fw/boot/stage2")
    assert manager.folder_path(leaf) == "/fw/boot/stage2"
    assert leaf.parent.parent is f.fw
    assert len(project.folders) == before + 2
    assert manager.ensure_folder("/fw/boot/stage2/") is leaf
    assert len(project.folders) == before + 2
    assert manager.ensure_folder(None) is None and manager.ensure_folder("/") is None


# --- save (project branch) ---------------------------------------------------


def test_save_project_database_refuses_an_explicit_path(po, populated):
    manager, _, f = populated
    bridge = _bridge(manager)
    with pytest.raises(RuntimeError, match="bn save takes no output path"):
        po.save_project_database(bridge, SaveBV(f.app), "/tmp/out.bndb")


def test_save_project_database_snapshots_a_database_backed_view(po, populated):
    manager, _, f = populated
    targets = FakeTargets()
    bridge = _bridge(manager, targets)
    bv = SaveBV(f.app_db, has_database=True)
    result = po.save_project_database(bridge, bv, None)
    assert result == {
        "ok": True, "saved": True, "path": f.app_db.path_on_disk,
        "project_file_id": f.app_db.id, "project_path": "/fw/app.bndb",
        "mode": "snapshot",
    }
    assert targets.cleared == [bv] and targets.project_databases == []


def test_save_project_database_snapshot_false_is_an_error(po, populated):
    manager, _, f = populated
    bridge = _bridge(manager)
    with pytest.raises(RuntimeError, match="could not write the project database snapshot"):
        po.save_project_database(bridge, SaveBV(f.app_db, has_database=True, snapshot_ok=False), None)


def test_save_project_database_snapshot_uses_the_recorded_binding(po, populated):
    # BN keeps naming the RAW file; the bridge's binding names the database.
    manager, _, f = populated
    targets = FakeTargets(binding=(f.app_db.id, "/fw/app.bndb"))
    bridge = _bridge(manager, targets)
    bv = SaveBV(f.app, has_database=True)
    result = po.save_project_database(bridge, bv, None)
    assert result["project_file_id"] == f.app_db.id
    assert result["project_path"] == "/fw/app.bndb"


def test_save_project_database_refuses_when_a_sibling_database_exists(po, populated):
    manager, project, f = populated
    bridge = _bridge(manager)
    with pytest.raises(RuntimeError) as exc:
        po.save_project_database(bridge, SaveBV(f.app), None)
    text = str(exc.value)
    assert "/fw/app.bndb" in text and f.app_db.id in text
    assert "load that file instead" in text
    assert len(project.files) == 3


def test_save_project_database_creates_the_tracked_database(po, populated):
    manager, project, f = populated
    targets = FakeTargets()
    bridge = _bridge(manager, targets)
    bv = SaveBV(f.loose)
    result = po.save_project_database(bridge, bv, None)

    new = manager.resolve_file("/loader.bndb")
    assert new.folder is None and new is not f.loose
    assert bv.created_with == new.path_on_disk
    assert bv.parent_existed is True, "the blob's parent dir exists before create_database"
    assert Path(new.path_on_disk).exists()
    assert result == {
        "ok": True, "saved": True, "path": new.path_on_disk,
        "project_file_id": new.id, "project_path": "/loader.bndb", "mode": "created",
    }
    assert targets.cleared == [bv]
    assert targets.databases == [(bv, new.path_on_disk)]
    assert targets.project_databases == [(bv, new.id, "/loader.bndb")]
    assert bridge.registry_writes == 1
    assert manager.sibling_database(f.loose) is new


def test_save_project_database_create_false_deletes_the_new_file_and_errors(po, populated):
    manager, project, f = populated
    bridge = _bridge(manager)
    bv = SaveBV(f.loose, create_result=False)
    with pytest.raises(RuntimeError, match="Failed to save project database"):
        po.save_project_database(bridge, bv, None)
    assert [pf.name for pf in project.deleted] == ["loader.bndb"]
    assert [pf.name for pf in project.files] == ["app", "app.bndb", "loader"]
    assert bridge.registry_writes == 0


def test_save_with_ambiguous_databases_never_creates_a_third(po, populated):
    manager, project, f = populated
    duplicate = project.add_file("app.bndb", f.fw)
    before = list(project.files)
    bv = SaveBV(f.app)
    with pytest.raises(RuntimeError) as error:
        po.save_project_database(_bridge(manager), bv, None)
    text = str(error.value)
    # #1073 item 2: the user passed no selector, so the refusal names the
    # OPERATION and keeps the id listing.
    assert text.startswith("save refused: 2 database files are named '/fw/app.bndb' in this "
                           "project; load one of them explicitly or delete the duplicate:")
    assert "selector" not in text
    assert f"  {duplicate.id}  /fw/app.bndb" in text and f"  {f.app_db.id}  /fw/app.bndb" in text
    assert project.files == before
    assert bv.created_with is None


def test_rolled_back_first_save_removes_only_the_directory_it_created_1073(po, populated):
    """#1073 item 1: `create_database` needs the blob's parent, so the save made
    it; a failed save discarded the row and blob but left an empty `data/<xx>/`
    behind on every attempt."""
    manager, project, f = populated
    fresh = project.root / "data" / "zz" / ("0" * 34)
    project._blob_path = lambda: fresh
    bv = SaveBV(f.loose, create_result=False)
    with pytest.raises(RuntimeError, match="Failed to save project database"):
        po.save_project_database(_bridge(manager), bv, None)
    assert bv.created_with == str(fresh) and bv.parent_existed is True
    assert not fresh.parent.exists(), "the directory this save created is gone"
    assert (project.root / "data").is_dir()

    # A parent that existed before the save is not this save's to remove, even
    # when it is EMPTY (so `rmdir` itself would not refuse it).
    empty = project.root / "data" / "zx"
    empty.mkdir(parents=True)
    project._blob_path = lambda: empty / ("2" * 34)
    with pytest.raises(RuntimeError, match="Failed to save project database"):
        po.save_project_database(_bridge(manager), SaveBV(f.loose, create_result=False), None)
    assert empty.is_dir(), "a directory the save did not create was removed"

    # A parent that already held another blob is not this save's to remove.
    shared = Path(f.app.path_on_disk).parent
    project._blob_path = lambda: shared / ("1" * 34)
    with pytest.raises(RuntimeError, match="Failed to save project database"):
        po.save_project_database(_bridge(manager), SaveBV(f.loose, create_result=False), None)
    assert shared.is_dir() and Path(f.app.path_on_disk).read_bytes() == b"\x7fELF"
    assert [pf.name for pf in project.files] == ["app", "app.bndb", "loader"]


def test_rolled_back_first_save_keeps_a_directory_that_is_not_empty_1073(po, populated):
    """A directory this save created but something else filled meanwhile is
    not removed: only an empty one is, and only ever by `rmdir`."""
    manager, project, f = populated
    fresh = project.root / "data" / "zy" / ("0" * 34)
    project._blob_path = lambda: fresh
    bv = SaveBV(f.loose)

    def filled_save(dest):
        (Path(dest).parent / "other-blob").write_bytes(b"\x7fELF-other")
        return False

    bv.create_database = filled_save
    with pytest.raises(RuntimeError, match="Failed to save project database"):
        po.save_project_database(_bridge(manager), bv, None)
    assert (fresh.parent / "other-blob").read_bytes() == b"\x7fELF-other"


@pytest.mark.parametrize("cleanup", ["false", "raises", "row_only", "blob_only", "no_op"])
def test_first_save_reports_verified_cleanup_residue(po, populated, cleanup):
    manager, project, f = populated
    bridge = _bridge(manager)
    bv = SaveBV(f.loose)

    def broken_save(dest):
        Path(dest).write_bytes(b"partial database")
        raise OSError("primary write failure")

    def broken_cleanup(pf):
        if cleanup == "raises":
            raise OSError("cleanup failure")
        if cleanup == "row_only":
            project.files.remove(pf)
        if cleanup == "blob_only":
            Path(pf.path_on_disk).unlink()
        return cleanup != "false"

    bv.create_database = broken_save
    project.delete_file = broken_cleanup
    with pytest.raises(RuntimeError) as error:
        po.save_project_database(bridge, bv, None)
    failure = error.value
    assert failure.status == "rollback_failed"
    residue = failure.observed
    assert "primary write failure" in residue["primary_error"]
    assert residue["row_remains"] is (cleanup != "row_only")
    assert residue["blob_remains"] is (cleanup != "blob_only")
    assert residue["path"] in str(failure)
    assert residue["project_file_id"] in str(failure)
    assert bridge.registry_writes == 0 and bridge.targets.cleared == []
    # #1073 review: a FAILED rollback leaves the directory alone (the residue
    # it reports lives there); only a clean rollback removes what it created.
    assert Path(residue["path"]).parent.is_dir()


def test_first_save_verifies_complete_cleanup_after_partial_blob(po, populated):
    manager, project, f = populated
    bv = SaveBV(f.loose)
    written = []
    original_delete = project.delete_file

    def broken_save(dest):
        written.append(Path(dest))
        Path(dest).write_bytes(b"partial database")
        return False

    def complete_cleanup(pf):
        Path(pf.path_on_disk).unlink()
        return original_delete(pf)

    bv.create_database = broken_save
    project.delete_file = complete_cleanup
    before = list(project.files)
    with pytest.raises(RuntimeError, match="no file was written") as error:
        po.save_project_database(_bridge(manager), bv, None)
    assert not hasattr(error.value, "status")
    assert project.files == before and not written[0].exists()


# --- delete / export / import / files ----------------------------------------


def _bridge_with_rows(manager, rows):
    bridge = _bridge(manager)
    bridge.targets.refresh = lambda: rows
    return bridge


def test_project_delete_refuses_an_open_target(po, populated):
    manager, project, f = populated
    bridge = _bridge_with_rows(manager, [
        {"target_id": "t-9", "selector": "fw/app.bndb", "project_file_id": f.app_db.id},
    ])
    with pytest.raises(RuntimeError, match=r"/fw/app.bndb is open as target fw/app.bndb; close it first"):
        po.project_delete(bridge, "fw/app.bndb")
    assert f.app_db in project.files


def test_project_delete_removes_a_closed_file(po, populated):
    manager, project, f = populated
    bridge = _bridge_with_rows(manager, [])
    result = po.project_delete(bridge, "fw/app")
    assert result == {"deleted": True, "project_file_id": f.app.id, "project_path": "/fw/app"}
    assert f.app not in project.files and bridge.registry_writes == 1


def test_project_delete_refuses_a_provider_of_a_saved_database_unless_forced_1078(po, populated):
    # #1078: the link record names a saved database (not open now) bound to
    # the file; deleting the provider refuses without --force and names it,
    # and the forced delete reports the same list.
    manager, project, f = populated
    metadata = {}
    project.store_metadata = lambda key, value: metadata.__setitem__(key, value) or True
    project.query_metadata = metadata.__getitem__
    manager.set_links({"version": 1, "targets": {
        f.app_db.id: {"project_path": "/fw/app.bndb",
                      "providers": {"libloader.so": f.loose.id, "libother.so": "zzzz"}},
    }})
    bridge = _bridge_with_rows(manager, [])

    with pytest.raises(RuntimeError) as exc:
        po.project_delete(bridge, "loader")
    text = str(exc.value)
    assert text.startswith(f"project file /loader ({f.loose.id}) is the linked provider of 1 target(s): "
                           "/fw/app.bndb (saved database; libloader.so)")
    assert "--force" in text
    assert f.loose in project.files and bridge.registry_writes == 0

    result = po.project_delete(bridge, "loader", force=True)
    assert f.loose not in project.files
    assert result["dependents"] == [{
        "project_file_id": f.app_db.id, "project_path": "/fw/app.bndb",
        "libraries": ["libloader.so"], "open": False, "selector": None,
    }]
    # A provider nothing references deletes as before, and a deleted target's
    # own stale record goes with it.
    manager.set_links({"version": 1, "targets": {f.app.id: {"project_path": "/fw/app", "providers": {}}}})
    assert po.project_delete(bridge, "fw/app") == {
        "deleted": True, "project_file_id": f.app.id, "project_path": "/fw/app"}
    assert manager.get_links()["targets"] == {}


@pytest.mark.parametrize("folder", [
    ".bn-findings", "/.bn-findings/F-example", "//.bn-findings//",
    # #1074 item 2: `.` and empty components carry no meaning in a
    # path-in-project, so these spell the same reserved first component and
    # must not create a literal `/./.bn-findings/...` folder instead.
    "./.bn-findings/lookalike", "././.bn-findings", ".//.bn-findings/",
])
def test_project_import_cannot_inject_finding_history(po, populated, tmp_path, folder):
    manager, project, _ = populated
    source = tmp_path / "record.json"
    source.write_bytes(b'{"claim":"forged"}')
    before = list(project.files)
    before_folders = list(project.folders)
    with pytest.raises(RuntimeError, match=r"reserved findings history `/\.bn-findings`"):
        po.project_import(_bridge_with_rows(manager, []), str(source), folder=folder)
    assert project.files == before
    assert project.folders == before_folders


def test_project_import_allows_the_reserved_name_below_the_root(po, populated, tmp_path):
    """Only the FIRST normalised component is the ledger namespace."""
    manager, _, _ = populated
    src = tmp_path / "blob.bin"
    src.write_bytes(b"\x7fELF")
    row = po.project_import(_bridge_with_rows(manager, []), str(src), folder="usr/.bn-findings")
    assert row["folder"] == "/usr/.bn-findings" and row["path"] == "/usr/.bn-findings/blob.bin"


def _truncate_at_nul_like_the_native_api(monkeypatch, project):
    """Binary Ninja's project API takes C strings: a folder or file name is cut
    at its first NUL. The shared fake keeps the NUL, so no mocked test could
    see a check that looked at the requested string and a create that landed
    somewhere else (#1074 review)."""
    create_folder, create_file = project.create_folder, project.create_file_from_path
    monkeypatch.setattr(project, "create_folder",
                        lambda parent, name: create_folder(parent, name.split("\0")[0]))
    monkeypatch.setattr(
        project, "create_file_from_path",
        lambda path, folder, name, description="": create_file(
            path, folder, name.split("\0")[0], description))


@pytest.mark.parametrize("folder,name", [
    (".bn-findings\0", "note"),                                   # lands in the ledger
    (".bn-findings\0x/F-abababababababababababababababab", "000001.json"),   # forged record
    ("usr/\0.bn-findings", "note"),
    ("fw\0x", None),                                              # second /fw folder
    ("fw", "app\0x"),                                             # second /fw/app
    (None, ".bn-findings\0"),
])
def test_project_import_refuses_a_nul_in_folder_or_name(
        po, populated, tmp_path, monkeypatch, folder, name):
    """#1074 review: the native API cuts a name at the first NUL, so
    `--folder '.bn-findings\\0'` passed the reserved-namespace check as a
    different string and was then created AS `.bn-findings`. Only the raw
    protocol can carry a NUL (argv cannot); it is refused before any path
    check."""
    manager, project, _ = populated
    _truncate_at_nul_like_the_native_api(monkeypatch, project)
    source = tmp_path / "record.json"
    source.write_bytes(b'{"claim":"forged"}')
    files, folders = list(project.files), list(project.folders)
    label = "name" if name is not None and "\0" in name else "folder"
    with pytest.raises(RuntimeError, match=f"project_import: {label} must not contain a NUL byte"):
        po.project_import(_bridge_with_rows(manager, []), str(source), folder=folder, name=name)
    assert project.files == files and project.folders == folders


@pytest.mark.parametrize("name", [
    "./.bn-findings/x",                  # the `/./.bn-findings` lookalike through --name
    "./.bn-findings/F-abababababababababababababababab/000003.json",
    "sub/tool", "/tool", "tool/",
])
def test_project_import_refuses_a_slash_in_the_name(po, populated, tmp_path, name):
    """#1074 review: a name is ONE path component (`--folder` names folders).
    A `/` in it produced a path-in-project the folder normalisation never saw,
    so `--name ./.bn-findings/x` was stored as `/./.bn-findings/x`."""
    manager, project, _ = populated
    source = tmp_path / "record.json"
    source.write_bytes(b"x")
    files, folders = list(project.files), list(project.folders)
    with pytest.raises(RuntimeError, match="name must be a single path component.*--folder"):
        po.project_import(_bridge_with_rows(manager, []), str(source), name=name)
    assert project.files == files and project.folders == folders


@pytest.mark.parametrize("folder", ["./usr//bin/", "usr/./bin", "/usr/bin/", "usr/bin"])
def test_project_import_normalises_the_folder_spelling(po, populated, tmp_path, folder):
    """#1074 item 2: `./`, `//`, a leading and a trailing `/` are spellings of
    one path-in-project, not distinct native folders."""
    manager, project, _ = populated
    src = tmp_path / "blob.bin"
    src.write_bytes(b"\x7fELF")
    row = po.project_import(_bridge_with_rows(manager, []), str(src), folder=folder)
    assert row["folder"] == "/usr/bin" and row["path"] == "/usr/bin/blob.bin"
    assert [f.name for f in project.folders if f.name in {".", ""}] == []
    assert manager.folder_path(manager.ensure_folder("./usr/bin/")) == "/usr/bin"
    assert len([f for f in project.folders if f.name == "bin"]) == 1


def test_project_import_duplicate_check_sees_through_the_folder_spelling(po, populated, tmp_path):
    """Wave 1 recheck (#1074/#1079/#1080 composition): the duplicate
    path-in-project refusal must compare the SAME normalised folder
    `folder_components` builds the destination from, not the raw string, or
    an existing `/usr/bin/<name>` could be duplicated by importing again
    under a lookalike spelling (`./usr//bin/`, `usr/./bin`, a leading/trailing
    `/`) of the identical folder."""
    manager, project, _ = populated
    first_src = tmp_path / "blob.bin"
    first_src.write_bytes(b"\x7fELF")
    first = po.project_import(_bridge_with_rows(manager, []), str(first_src), folder="usr/bin")
    assert first["path"] == "/usr/bin/blob.bin"
    second_src = tmp_path / "other.bin"
    second_src.write_bytes(b"\x7fELF-2")
    for folder in ("./usr//bin/", "usr/./bin", "/usr/bin/", "//usr/bin"):
        with pytest.raises(RuntimeError, match=f"/usr/bin/blob.bin already exists in the "
                                               f"project \\(file {first['id']}\\)"):
            po.project_import(_bridge_with_rows(manager, []), str(second_src), folder=folder,
                              name="blob.bin")
    assert [f for f in project.files if manager.path_in_project(f) == "/usr/bin/blob.bin"] == \
        [f for f in project.files if f.id == first["id"]]


def test_project_files_normalises_the_folder_filter(po, populated):
    manager, _, _ = populated
    bridge = _bridge_with_rows(manager, [])
    plain = po.project_files(bridge, folder="fw")
    for spelling in ("./fw//", "/fw/", "fw/./"):
        assert po.project_files(bridge, folder=spelling) == plain, spelling
    # #1080 landed: the paged listing's file rows are `items`, not `files`.
    assert [r["path"] for r in plain["items"]]


def test_project_files_can_still_list_a_legacy_dot_folder_unfiltered(po, populated):
    """A literal `.` folder written before #1074 is no longer addressable with
    `--folder ./…` (that spelling now means the root); the unfiltered listing
    still shows its files, and delete works on the stored path."""
    manager, project, _ = populated
    dot = project.add_folder(".bn-findings", project.add_folder("."))
    old = project.add_file("old.bin", dot)
    bridge = _bridge_with_rows(manager, [])
    listing = po.project_files(bridge)
    assert "/./.bn-findings/old.bin" in [r["path"] for r in listing["items"]]
    assert po.project_delete(bridge, "/./.bn-findings/old.bin")["deleted"] is True
    assert old not in project.files


def test_project_delete_cannot_erase_finding_history(po, populated):
    manager, project, _ = populated
    folder = manager.ensure_folder(".bn-findings/F-example")
    record = project.add_file("000001.json", folder, data=b'{"claim":"retained"}')
    with pytest.raises(RuntimeError, match="reserved findings history"):
        po.project_delete(_bridge_with_rows(manager, []), str(record.id))
    assert manager.resolve_file(str(record.id)) is record
    assert Path(record.path_on_disk).read_bytes() == b'{"claim":"retained"}'

def test_project_export_refuses_an_existing_destination(po, populated, tmp_path):
    manager, _, f = populated
    bridge = _bridge(manager)
    dest = tmp_path / "already_here"
    dest.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="already exists"):
        po.project_export(bridge, "fw/app", str(dest))
    assert dest.read_bytes() == b"x"


def test_project_export_writes_the_blob(po, populated, tmp_path):
    manager, _, f = populated
    bridge = _bridge(manager)
    dest = tmp_path / "out" / "app.bin"
    dest.parent.mkdir()
    result = po.project_export(bridge, "fw/app", str(dest))
    assert result == {"exported": True, "dest": str(dest.resolve()),
                      "project_file_id": f.app.id, "project_path": "/fw/app"}
    assert dest.read_bytes() == b"\x7fELF"


def test_project_import_creates_the_folder_and_returns_a_row(po, populated, tmp_path):
    manager, project, _ = populated
    src = tmp_path / "blob.bin"
    src.write_bytes(b"\x7fELF-imported")
    bridge = _bridge_with_rows(manager, [])
    row = po.project_import(bridge, str(src), folder="fw/new", description="d")
    assert row["path"] == "/fw/new/blob.bin" and row["folder"] == "/fw/new"
    assert row["size"] == len(b"\x7fELF-imported") and row["description"] == "d"
    assert manager.resolve_file("/fw/new/blob.bin").id == row["id"]
    assert bridge.registry_writes == 1


def _applet_pair(tmp_path):
    """A busybox-style applet: `usr/bin/record -> play` beside the real `play`."""
    usr_bin = tmp_path / "image/usr/bin"
    usr_bin.mkdir(parents=True)
    play = usr_bin / "play"
    play.write_bytes(b"\x7fELF-player")
    (usr_bin / "record").symlink_to("play")
    return usr_bin / "record", play


def test_project_import_of_a_symlink_keeps_the_requested_name_1079(po, populated, tmp_path):
    """#1079: the default name was the RESOLVED basename, so importing the
    applet link `record -> play` stored a second `play`."""
    manager, project, _ = populated
    record, play = _applet_pair(tmp_path)
    bridge = _bridge_with_rows(manager, [])

    row = po.project_import(bridge, str(record), folder="usr/bin")

    assert row["name"] == "record" and row["path"] == "/usr/bin/record"
    assert row["source_symlink"] == f"{record} -> {play}"
    assert Path(manager.resolve_file("/usr/bin/record").path_on_disk).read_bytes() == play.read_bytes()


@pytest.mark.parametrize("alias", [False, True])
def test_project_import_rebases_absolute_links_under_the_recorded_root_1096(
    po, populated, tmp_path, alias,
):
    manager, project, _ = populated
    root = tmp_path / "image"
    (root / "bin").mkdir(parents=True)
    host = tmp_path / "host" / "player"
    host.parent.mkdir()
    host.write_bytes(b"host")
    firmware = root / host.relative_to("/")
    firmware.parent.mkdir(parents=True)
    firmware.write_bytes(b"firmware")
    (root / "bin/record").symlink_to(host)
    (root / "sbin").symlink_to("/bin")
    project.query_metadata = lambda key: {"version": 1, "root": str(root), "libs": {}}
    source = root
    if alias:
        source = tmp_path / "alias"
        source.symlink_to(root)
    requested = source / "sbin/record"
    row = po.project_import(_bridge_with_rows(manager, []), str(requested))
    assert row["path"] == "/record" and row["source_symlink"] == f"{requested} -> {firmware}"
    assert Path(manager.resolve_file("/record").path_on_disk).read_bytes() == b"firmware"


@pytest.mark.parametrize("leaf_alias", [False, True])
def test_project_import_switches_roots_during_host_link_expansion_1096(
    po, populated, tmp_path, leaf_alias,
):
    manager, project, _ = populated
    root = tmp_path / "image"
    host = tmp_path / "host"
    host.mkdir()
    (host / "player").write_bytes(b"host")
    firmware = root / host.relative_to("/") / "player"
    firmware.parent.mkdir(parents=True)
    firmware.write_bytes(b"firmware")
    (root / "sbin").symlink_to(host)
    project.query_metadata = lambda key: {"version": 1, "root": str(root), "libs": {}}
    # Expanding either host alias reaches image before sbin. Resolving the
    # alias wholesale would follow sbin's absolute link on the host.
    tools = tmp_path / "tools"
    if leaf_alias:
        tools.symlink_to("image/sbin/player")
        source = tools
    else:
        tools.symlink_to(root / "sbin")
        source = tools / "player"
    row = po.project_import(_bridge_with_rows(manager, []), str(source))
    assert ("source_symlink" in row) is leaf_alias
    assert Path(manager.resolve_file(row["id"]).path_on_disk).read_bytes() == b"firmware"


def test_project_import_shares_link_limit_across_root_boundary_1096(po, populated, tmp_path):
    manager, project, _ = populated
    root = tmp_path / "image"
    root.mkdir()
    project.query_metadata = lambda key: {"version": 1, "root": str(root), "libs": {}}
    bridge = _bridge_with_rows(manager, [])
    (root / "player").write_bytes(b"firmware")
    (tmp_path / "tools").symlink_to(root / "link0")
    for i in range(39):
        (root / f"link{i}").symlink_to(f"link{i + 1}" if i < 38 else "player")
    row = po.project_import(bridge, str(tmp_path / "tools"))
    assert Path(manager.resolve_file(row["id"]).path_on_disk).read_bytes() == b"firmware"
    (tmp_path / "extra").symlink_to("tools")
    with pytest.raises(RuntimeError, match="too many .*symlinks"):
        po.project_import(bridge, str(tmp_path / "extra"))


@pytest.mark.parametrize("target", ["absolute", "escape", "loop", "project"])
def test_project_import_never_falls_back_to_host_bytes_1096(po, populated, tmp_path, target):
    manager, project, _ = populated
    root = tmp_path / "image"
    root.mkdir()
    project.query_metadata = lambda key: {"version": 1, "root": str(root), "libs": {}}
    host = tmp_path / "outside"
    host.write_bytes(b"host")
    (root / "other.bnpr").mkdir()
    (root / "other.bnpr/project.bnpm").touch()
    (root / "other.bnpr/blob").write_bytes(b"project")
    source = root / "record"
    source.symlink_to({"absolute": host, "escape": "../outside", "loop": "record",
                       "project": "/other.bnpr/blob"}[target])
    before = list(project.files)
    message = "Cannot import project storage" if target == "project" else "inside rootfs"
    with pytest.raises(RuntimeError, match=message):
        po.project_import(_bridge_with_rows(manager, []), str(source))
    assert project.files == before


def test_project_import_refuses_retargeted_root_and_raw_project_alias_1096(po, populated, tmp_path):
    manager, project, _ = populated
    root = tmp_path / "image"
    root.mkdir()
    (root / "tool").write_bytes(b"firmware")
    # The final file is ordinary, but a link inside project storage was
    # used to spell the path to it.
    storage = root / "other.bnpr"
    storage.mkdir()
    (storage / "project.bnpm").touch()
    (storage / "outside").symlink_to("/")
    project.query_metadata = lambda key: {"version": 1, "root": str(root), "libs": {}}
    bridge = _bridge_with_rows(manager, [])
    alias = project.root / "alias"
    alias.symlink_to(root)
    with pytest.raises(RuntimeError, match="Cannot import project storage"):
        po.project_import(bridge, str(storage / "outside/tool"))
    with pytest.raises(RuntimeError, match="Cannot import project storage"):
        po.project_import(bridge, str(alias / "tool"))
    root.rename(tmp_path / "other")
    root.symlink_to(tmp_path / "other")
    with pytest.raises(RuntimeError, match="now resolves elsewhere"):
        po.project_import(bridge, str(root / "tool"))


def test_project_import_of_a_regular_file_reports_no_symlink_1079(po, populated, tmp_path):
    manager, _, _ = populated
    _record, play = _applet_pair(tmp_path)
    row = po.project_import(_bridge_with_rows(manager, []), str(play), folder="usr/bin")
    assert row["name"] == "play" and "source_symlink" not in row


@pytest.mark.parametrize("explicit_name", [False, True])
def test_project_import_refuses_an_existing_path_in_project_1079(
    po, populated, tmp_path, explicit_name,
):
    manager, project, _ = populated
    record, play = _applet_pair(tmp_path)
    bridge = _bridge_with_rows(manager, [])
    first = po.project_import(bridge, str(play), folder="usr/bin")
    before = list(project.files)
    # The same path-in-project again: through the link with the colliding
    # explicit `--name`, or the file itself a second time.
    path, kwargs = (record, {"name": "play"}) if explicit_name else (play, {})

    with pytest.raises(RuntimeError) as raised:
        po.project_import(bridge, str(path), folder="usr/bin", **kwargs)

    message = str(raised.value)
    assert message.startswith("project_import: /usr/bin/play already exists in the project "
                              f"(file {first['id']})")
    assert "--name <other>" in message and f"bn project delete {first['id']}" in message
    assert project.files == before
    # One entry at the path, asked of the project itself (the `project files`
    # envelope is another PR's subject).
    assert [pf.id for pf in project.files
            if manager.path_in_project(pf) == "/usr/bin/play"] == [first["id"]]


def test_project_import_duplicate_check_is_scoped_to_the_folder_1079(po, populated, tmp_path):
    manager, _, f = populated
    source = tmp_path / "app"
    source.write_bytes(b"\x7fELF-other-app")
    # `/fw/app` exists; `/other/app` and the root `/app` do not collide with it.
    bridge = _bridge_with_rows(manager, [])
    assert po.project_import(bridge, str(source), folder="other")["path"] == "/other/app"
    assert po.project_import(bridge, str(source))["path"] == "/app"
    with pytest.raises(RuntimeError, match="already exists"):
        po.project_import(bridge, str(source), folder="fw")


@pytest.mark.parametrize("field", ["name", "folder"])
def test_project_import_refuses_a_nul_that_would_hide_a_duplicate_1079(
    po, populated, tmp_path, field,
):
    """#1079 review: Binary Ninja cuts a project name at the first NUL, so the
    duplicate check compared `tool\0x` (no such path) while the file landed on
    `/fw/tool` beside the existing one. Raw clients only: argv cannot carry a
    NUL. The fake truncates like the native API so the harm is observable."""
    manager, project, _ = populated
    source = tmp_path / "tool"
    source.write_bytes(b"\x7fELF-tool")
    bridge = _bridge_with_rows(manager, [])
    native_file, native_folder = project.create_file_from_path, project.create_folder
    project.create_file_from_path = lambda path, folder, name, description="": native_file(
        path, folder, name.split("\0", 1)[0], description)
    project.create_folder = lambda parent, name: native_folder(parent, name.split("\0", 1)[0])
    first = po.project_import(bridge, str(source), folder="fw")
    assert first["path"] == "/fw/tool"
    before = list(project.files), list(project.folders)
    kwargs = {"folder": "fw", "name": "tool\0x"} if field == "name" else {"folder": "fw\0x"}

    with pytest.raises(RuntimeError, match=f"project_import: {field} must not contain a NUL byte"):
        po.project_import(bridge, str(source), **kwargs)

    assert (list(project.files), list(project.folders)) == before
    assert [manager.path_in_project(pf) for pf in project.files].count("/fw/tool") == 1


def test_project_import_refuses_a_missing_source(po, populated, tmp_path):
    manager, _, _ = populated
    with pytest.raises(RuntimeError, match="not a file"):
        po.project_import(_bridge(manager), str(tmp_path / "missing"))


def test_project_files_filters_by_folder_and_recursion(po, populated):
    manager, project, f = populated
    deep = project.add_folder("boot", f.fw)
    project.add_file("stage2", deep)
    bridge = _bridge_with_rows(manager, [
        {"target_id": "t-1", "project_file_id": f.app.id, "selector": "fw/app"},
    ])
    everything = po.project_files(bridge)
    assert [r["path"] for r in everything["items"]] == [
        "/fw/app", "/fw/app.bndb", "/fw/boot/stage2", "/loader"]
    assert [r["path"] for r in everything["folders"]] == ["/fw", "/fw/boot"]
    assert next(r for r in everything["items"] if r["path"] == "/fw/app")["open_target_id"] == "t-1"

    shallow = po.project_files(bridge, "fw", recursive=False)
    assert [r["path"] for r in shallow["items"]] == ["/fw/app", "/fw/app.bndb"]
    root_only = po.project_files(bridge, None, recursive=False)
    assert [r["path"] for r in root_only["items"]] == ["/loader"]


def _firmware_tree(project):
    """`/usr/bin` (3 files), `/usr/lib` (1), `/usr` (1 of its own), `/opt` (0)."""
    usr = project.add_folder("usr")
    usr_bin = project.add_folder("bin", usr)
    usr_lib = project.add_folder("lib", usr)
    project.add_folder("opt")
    for name in ("play", "record", "sh"):
        project.add_file(name, usr_bin)
    project.add_file("libc.so", usr_lib)
    project.add_file("README", usr)


def test_project_files_folders_follow_the_folder_filter_1080(po, opened):
    """#1080: `folders[]` was every folder in the project whatever `--folder`
    and `--flat` said, so one requested row came with ~20 unrelated folders."""
    manager, project = opened
    _firmware_tree(project)
    bridge = _bridge_with_rows(manager, [])

    flat = po.project_files(bridge, "usr/bin", recursive=False)
    assert [r["path"] for r in flat["items"]] == ["/usr/bin/play", "/usr/bin/record", "/usr/bin/sh"]
    assert [r["path"] for r in flat["folders"]] == ["/usr/bin"]

    subtree = po.project_files(bridge, "usr")
    assert [r["path"] for r in subtree["folders"]] == ["/usr", "/usr/bin", "/usr/lib"]
    assert [r["path"] for r in subtree["items"]] == [
        "/usr/README", "/usr/bin/play", "/usr/bin/record", "/usr/bin/sh", "/usr/lib/libc.so"]

    # The flat root lists only top-level folders, including empty ones.
    assert [r["path"] for r in po.project_files(bridge)["folders"]] == [
        "/opt", "/usr", "/usr/bin", "/usr/lib"]
    assert [(r["path"], r["files"]) for r in po.project_files(
        bridge, None, recursive=False)["folders"]] == [("/opt", 0), ("/usr", 1)]


def test_project_files_folder_rows_carry_direct_and_recursive_counts_1080(po, opened):
    manager, project = opened
    _firmware_tree(project)
    bridge = _bridge_with_rows(manager, [])

    counts = {row["path"]: (row["files"], row["files_recursive"])
              for row in po.project_files(bridge)["folders"]}
    assert counts == {"/opt": (0, 0), "/usr": (1, 5), "/usr/bin": (3, 3), "/usr/lib": (1, 1)}

    [usr_bin] = po.project_files(bridge, "usr/bin", recursive=False)["folders"]
    assert usr_bin["files"] == 3 and "files_recursive" not in usr_bin


def test_project_files_pages_the_files_not_the_folders_1080(po, opened):
    manager, project = opened
    _firmware_tree(project)
    bridge = _bridge_with_rows(manager, [])

    page = po.project_files(bridge, "usr", limit=2)
    assert [r["path"] for r in page["items"]] == ["/usr/README", "/usr/bin/play"]
    assert (page["total"], page["offset"], page["limit"], page["returned"], page["has_more"]) == (
        5, 0, 2, 2, True)
    assert page["kind"] == "project_files"
    assert [r["path"] for r in page["folders"]] == ["/usr", "/usr/bin", "/usr/lib"]

    last = po.project_files(bridge, "usr", offset=4, limit=2)
    assert [r["path"] for r in last["items"]] == ["/usr/lib/libc.so"]
    assert (last["total"], last["offset"], last["returned"], last["has_more"]) == (5, 4, 1, False)

    everything = po.project_files(bridge, "usr")
    assert everything["limit"] is None and everything["returned"] == 5
    assert everything["has_more"] is False


def test_project_files_refuses_a_folder_that_is_not_in_the_project_1080(po, opened):
    """#1080 review: a `--folder` naming no folder (a typo, a file's path)
    answered `items: [], folders: []` at exit 0 -- byte-identical to an empty
    project. It is refused, naming it and the top-level folders."""
    manager, project = opened
    _firmware_tree(project)
    bridge = _bridge_with_rows(manager, [])

    with pytest.raises(RuntimeError) as typo:
        po.project_files(bridge, "usr/bni")
    assert str(typo.value) == (
        "No project folder matches '/usr/bni'. Top-level folders: /opt, /usr")
    with pytest.raises(RuntimeError) as a_file:
        po.project_files(bridge, "usr/bin/play", recursive=False)
    assert str(a_file.value) == (
        "No project folder matches '/usr/bin/play' (that path is a file). "
        "Top-level folders: /opt, /usr")
    # An existing but EMPTY folder is a real, empty scope.
    empty = po.project_files(bridge, "opt")
    assert empty["items"] == [] and [r["path"] for r in empty["folders"]] == ["/opt"]


def test_project_files_flat_scope_states_what_lies_below_1080(po, opened):
    """#1080 review: the flat root of a project whose files all live in
    folders is not an empty project; the envelope says what was not listed."""
    manager, project = opened
    _firmware_tree(project)
    bridge = _bridge_with_rows(manager, [])

    root = po.project_files(bridge, None, recursive=False)
    assert (root["items"], root["total"]) == ([], 0)
    assert root["below"] == {"files": 5, "folders": 2}
    usr = po.project_files(bridge, "usr", recursive=False)
    assert usr["total"] == 1 and usr["below"] == {"files": 4, "folders": 0}
    assert [(r["path"], r["files"]) for r in usr["folders"]] == [
        ("/usr", 1), ("/usr/bin", 3), ("/usr/lib", 1)]
    assert "below" not in po.project_files(bridge, "usr")


def test_project_files_scope_stops_at_the_folder_boundary_1080(po, opened):
    # `/lib` must not swallow its sibling `/lib64` (a string-prefix match would).
    manager, project = opened
    lib, lib64 = project.add_folder("lib"), project.add_folder("lib64")
    project.add_folder("ld", lib)
    project.add_file("libc.so", lib)
    project.add_file("ld-linux.so", lib64)
    bridge = _bridge_with_rows(manager, [])

    scoped = po.project_files(bridge, "lib")
    assert [r["path"] for r in scoped["items"]] == ["/lib/libc.so"]
    assert [(r["path"], r["files"], r["files_recursive"]) for r in scoped["folders"]] == [
        ("/lib", 1, 1), ("/lib/ld", 0, 0)]


@pytest.mark.parametrize("kwargs", [
    {"offset": -1}, {"offset": True}, {"offset": 1.5},
    {"limit": 0}, {"limit": -1}, {"limit": False}, {"limit": 0.5},
])
def test_project_files_refuses_paging_values_no_page_can_have_1080(po, opened, kwargs):
    manager, project = opened
    _firmware_tree(project)
    name = next(iter(kwargs))
    with pytest.raises(RuntimeError, match=f"project_files: {name} must be"):
        po.project_files(_bridge_with_rows(manager, []), "usr", **kwargs)


def test_project_info_and_open_handler(po, bnpr, monkeypatch):
    project = FakeProject(bnpr, name="demo")
    project.add_folder("fw")
    project.add_file("app")
    sys.modules["binaryninja"].Project = types.SimpleNamespace(open_project=lambda p: project)
    monkeypatch.setattr(po, "find_other_owner", lambda path, *, self_pid: None)
    bridge = _bridge_with_rows(po.ProjectManager(), [])
    with pytest.raises(RuntimeError, match="No project is open in this bridge"):
        po.project_info(bridge)

    info = po.project_open(bridge, str(bnpr))
    assert info["opened"] is True and bridge.registry_writes == 1
    assert info["path"] == str(bnpr.resolve()) and info["id"] == project.id
    assert info["name"] == "demo" and info["file_count"] == 1 and info["folder_count"] == 1
    assert info["open_targets"] == []
    assert po.project_open(bridge, str(bnpr / "project.bnpm"))["opened"] is False
    with pytest.raises(RuntimeError, match="path must be the .bnpr directory"):
        po.project_open(bridge, "")


def test_open_writable_project_under_readonly_parent(po):
    import tempfile

    # /tmp stays traversable after a root-run child drops privilege, unlike
    # pytest's private root-owned ancestor directories.
    with tempfile.TemporaryDirectory(prefix="bn-readonly-", dir="/tmp") as temporary:
        sandbox = Path(temporary)
        sandbox.chmod(0o755)
        parent = sandbox / "readonly"
        parent.mkdir()
        root = parent / "project.bnpr"
        root.mkdir()
        root.chmod(0o777)
        (root / "project.bnpm").write_bytes(SQLITE_MAGIC)
        parent.chmod(0o555)
        try:
            assert _subprocess_open(
                po, root, sandbox, readonly_parent=True,
            ) == {"opened": True, "native_calls": 1}
        finally:
            parent.chmod(0o755)


@pytest.mark.parametrize("mask,expected", [(0o002, 0o660), (0o077, 0o600)])
def test_new_lease_permissions_respect_group_policy_and_umask(po, bnpr, tmp_path, mask, expected):
    assert _subprocess_open(po, bnpr, tmp_path, umask=mask)["opened"] is True
    lease = bnpr / po._LEASE_FILENAME
    assert lease.stat().st_mode & 0o777 == expected
    lease.chmod(0o600)
    assert _subprocess_open(po, bnpr, tmp_path, umask=0o002)["opened"] is True
    assert lease.stat().st_mode & 0o777 == 0o600


def test_lease_permission_refusal_names_path_without_changing_permissions(po):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="bn-lease-denied-", dir="/tmp") as temporary:
        sandbox = Path(temporary)
        sandbox.chmod(0o755)
        parent = sandbox / "readonly"
        parent.mkdir()
        root = parent / "project.bnpr"
        root.mkdir()
        root.chmod(0o777)
        (root / "project.bnpm").write_bytes(SQLITE_MAGIC)
        lease = root / po._LEASE_FILENAME
        lease.touch()
        lease.chmod(0o400)
        parent.chmod(0o555)
        try:
            refused = _subprocess_open(po, root, sandbox, readonly_parent=True)
            assert not refused["opened"] and refused["native_calls"] == 0
            assert str(lease) in refused["error"]
            assert "read/write permissions" in refused["error"]
            assert "do not delete" in refused["error"]
            assert lease.stat().st_mode & 0o777 == 0o400
        finally:
            parent.chmod(0o755)
            lease.chmod(0o600)


def test_group_peer_can_reopen_released_group_writable_project(po):
    import tempfile

    if os.geteuid() != 0:
        pytest.skip("changing to a distinct group-sharing user requires root")
    with tempfile.TemporaryDirectory(prefix="bn-group-project-", dir="/tmp") as temporary:
        sandbox = Path(temporary)
        sandbox.chmod(0o755)
        root = sandbox / "shared.bnpr"
        root.mkdir()
        os.chown(root, -1, os.getgid())
        root.chmod(0o770)
        (root / "project.bnpm").write_bytes(SQLITE_MAGIC)
        assert _subprocess_open(po, root, sandbox, umask=0o002)["opened"] is True
        assert _subprocess_open(po, root, sandbox, group_peer=True)["opened"] is True
