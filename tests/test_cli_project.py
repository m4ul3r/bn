"""`bn project` CLI tests: op/params wiring, the open/attach routing rule,
the rootfs `init`/`libs`/`link` commands and the documented text renderer lines."""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import bn.cli
import pytest

from _cli_helpers import _fake_bridge_instance  # noqa: F401
from bn.mutation_statuses import FAILED_MUTATION_STATUSES
from bn.transport import BridgeError
import test_project_rootfs
# The real project handlers' fixtures, for CLI tests that drive them (#1079/#1080).
from test_project_ops import bnpr, opened, po, populated  # noqa: F401


FILE_ID_A = "4f0c2a1e-7b3d-4e8f-9a21-0c5d6e7f8a9b"
FILE_ID_B = "9b8a7f6e-5d4c-4b3a-8291-f0e1d2c3b4a5"


def _instance(instance_id, pid, project=None, **meta):
    inst = _fake_bridge_instance(instance_id, pid=pid)
    inst.meta = dict(meta)
    if project is not None:
        inst.meta["project"] = project
    return inst


def _one_instance(monkeypatch, instance_id="bridge-a", project=None):
    inst = _instance(instance_id, 111, project=project)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    return inst


def _project_info(path, **extra):
    row = {
        "path": path, "id": "p-1", "name": "fw.bnpr", "description": "",
        "file_count": 2, "folder_count": 1,
        "open_targets": [{"target_id": "123:4:1", "view_id": "4",
                          "project_file_id": FILE_ID_A, "project_path": "/fw/app.bndb"}],
    }
    row.update(extra)
    return row


# --- project open / attach ---------------------------------------------------


def test_project_open_attaches_to_the_owner_without_sending(
    fake_transport, monkeypatch, tmp_path, capsys
):
    proj = tmp_path / "fw.bnpr"
    proj.mkdir()
    canonical = str(proj.resolve())
    owner = _instance("owner", 11, project={"path": canonical, "id": "p-1", "name": "fw.bnpr"})
    other = _instance("other", 22)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [other, owner])
    bn.cli.session_state.update(instance_id="other", target="app")
    calls = fake_transport()

    # The project.bnpm spelling normalises to its parent .bnpr directory.
    rc = bn.cli.main(["project", "open", str(proj / "project.bnpm")])

    assert rc == 0
    assert calls == []
    state = bn.cli.session_state.read()
    assert state["instance_id"] == "owner"
    assert "target" not in state
    out = capsys.readouterr().out
    assert "attached to instance owner" in out


def test_project_open_sends_and_pins_the_answering_instance(
    fake_transport, monkeypatch, tmp_path, capsys
):
    proj = tmp_path / "fw.bnpr"
    proj.mkdir()
    canonical = str(proj.resolve())
    _one_instance(monkeypatch)
    bn.cli.session_state.update(target="app")
    calls = fake_transport({
        "project_open": {"ok": True, "result": _project_info(canonical, opened=True),
                         "instance": "bridge-a"},
        "associate_project_roots": {"ok": True, "result": {"associated": [os.getcwd()]}},
    })

    rc = bn.cli.main(["project", "open", str(proj)])

    assert rc == 0
    assert [c["op"] for c in calls] == ["project_open", "associate_project_roots"]
    assert calls[0]["params"] == {"path": canonical}
    assert calls[0]["spawn_missing_named"] is True
    assert calls[0]["target"] is None
    assert calls[1]["params"] == {"roots": [os.getcwd()]}
    assert calls[1]["instance_id"] == "bridge-a"
    state = bn.cli.session_state.read()
    assert state["instance_id"] == "bridge-a"
    assert state["target"] == "app"
    out = capsys.readouterr().out
    assert "project: fw.bnpr" in out
    assert f"path: {canonical}" in out
    assert "/fw/app.bndb" in out


def test_project_open_instance_id_spawns_named_bridge(fake_transport, monkeypatch, tmp_path):
    proj = tmp_path / "fw.bnpr"
    proj.mkdir()
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [
        _instance("one", 11), _instance("two", 22),
    ])
    bn.cli.session_state.update(instance_id="one", target="app")
    calls = fake_transport({
        "project_open": {"ok": True, "result": _project_info(str(proj.resolve()))},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
    })

    rc = bn.cli.main(["project", "open", str(proj), "--instance-id", "fresh"])

    assert rc == 0
    assert calls[0]["op"] == "project_open"
    assert calls[0]["instance_id"] == "fresh"
    assert calls[0]["spawn_missing_named"] is True
    state = bn.cli.session_state.read()
    assert state["instance_id"] == "fresh"
    assert "target" not in state


def test_project_open_refuses_ambient_routing_with_multiple_instances(
    fake_transport, monkeypatch, tmp_path, capsys
):
    proj = tmp_path / "fw.bnpr"
    proj.mkdir()
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [
        types.SimpleNamespace(instance_id="one", pid=11, socket_path="/tmp/one.sock",
                              started_at=None, meta={}),
        types.SimpleNamespace(instance_id="two", pid=22, socket_path="/tmp/two.sock",
                              started_at=None, meta={}),
    ])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport()

    rc = bn.cli.main(["project", "open", str(proj)])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "explicit -i/--instance" in err
    assert "- one (pid=11" in err


def test_project_open_json_is_the_raw_bridge_result(fake_transport, monkeypatch, tmp_path, capsys):
    proj = tmp_path / "fw.bnpr"
    proj.mkdir()
    _one_instance(monkeypatch)
    info = _project_info(str(proj.resolve()), opened=True)
    fake_transport({
        "project_open": {"ok": True, "result": dict(info)},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
    })

    rc = bn.cli.main(["project", "open", str(proj), "--format", "json"])

    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["opened"] is True
    assert data["open_targets"] == info["open_targets"]


@pytest.mark.parametrize("previous", [None, "owner"])
def test_project_attach_keeps_target_without_a_switch(
    fake_transport, monkeypatch, tmp_path, capsys, previous
):
    proj = tmp_path / "fw.bnpr"
    proj.mkdir()
    canonical = str(proj.resolve())
    _one_instance(monkeypatch, "owner",
                  project={"path": canonical, "id": "p-1", "name": "fw.bnpr"})
    bn.cli.session_state.update(instance_id=previous, target="app")
    calls = fake_transport()

    rc = bn.cli.main(["project", "attach", str(proj)])

    assert rc == 0
    assert calls == []
    state = bn.cli.session_state.read()
    assert state["instance_id"] == "owner"
    assert state["target"] == "app"
    assert "attached to instance owner" in capsys.readouterr().out


def test_project_attach_cannot_redirect_a_bare_save_to_a_namesake(
    monkeypatch, tmp_path, capsys
):
    from _bridge_fakes import _FakeFileBV, _load_bridge, _register_views

    proj = tmp_path / "fw.bnpr"
    proj.mkdir()
    owner = _instance("owner", 11, project={"path": str(proj.resolve())})
    other = _instance("other", 22)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [other, owner])
    bn.cli.session_state.update(instance_id="other", target="app")

    # Bare save delegates target selection to the answering bridge.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _register_views(bridge, _FakeFileBV(str(tmp_path / "app"), session_id="1"),
                    _FakeFileBV(str(tmp_path / "lib.so"), session_id="2"))

    def send(op, *, params, target, instance_id, **kwargs):
        assert instance_id == "owner"
        reply = instance.dispatch({"op": op, "params": params, "target": target})
        if not reply["ok"]:
            raise BridgeError(reply["error"])
        return reply

    monkeypatch.setattr(bn.cli, "send_request", send)

    assert bn.cli.main(["project", "attach", str(proj)]) == 0
    assert bn.cli.main(["save"]) == 2
    err = capsys.readouterr().err
    assert "save_database needs an explicit target when multiple targets are open (2)" in err
    assert "-t app" in err and "-t lib.so" in err


def test_project_attach_errors_when_nobody_owns_it(fake_transport, monkeypatch, tmp_path, capsys):
    proj = tmp_path / "fw.bnpr"
    proj.mkdir()
    _one_instance(monkeypatch)
    before = bn.cli.session_state.update(instance_id="bridge-a", target="app")
    fake_transport()

    rc = bn.cli.main(["project", "attach", str(proj)])

    assert rc == 2
    assert bn.cli.session_state.read() == before
    err = capsys.readouterr().err
    assert "no running bridge owns" in err
    assert "bn project open" in err


# --- op/params wiring -----------------------------------------------------------


def test_project_info_sends_op(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    calls = fake_transport({"project_info": {"ok": True, "result": _project_info("/p/fw.bnpr")}})

    rc = bn.cli.main(["project", "info"])

    assert rc == 0
    assert [(c["op"], c["params"], c["target"]) for c in calls] == [("project_info", {}, None)]
    out = capsys.readouterr().out
    assert "project: fw.bnpr" in out
    assert "files: 2" in out
    assert "123:4:1" in out


def test_project_files_params_default_and_flat(fake_transport, monkeypatch):
    _one_instance(monkeypatch)
    calls = fake_transport({"project_files": {"ok": True, "result": _page([], folders=[])}})

    assert bn.cli.main(["project", "files"]) == 0
    assert bn.cli.main(["project", "files", "--folder", "fw", "--flat",
                        "--limit", "5", "--offset", "10"]) == 0

    # #1080: files page like every other list (default page 100, like
    # `function list`); folders are a side list the bridge never pages.
    assert calls[0]["params"] == {"folder": None, "recursive": True, "offset": 0, "limit": 100}
    assert calls[1]["params"] == {"folder": "fw", "recursive": False, "offset": 10, "limit": 5}


def test_project_files_folder_filter_and_flat_reach_the_text_1080(
    po, opened, monkeypatch, capsys
):
    """The real handler behind the CLI (#1080): `--folder usr/bin --flat` prints
    no unrelated folder, each folder carries its count, and a summary closes."""
    from test_project_ops import _bridge_with_rows, _firmware_tree
    manager, project = opened
    _firmware_tree(project)
    bridge = _bridge_with_rows(manager, [])
    _one_instance(monkeypatch)

    def send(op, *, params=None, target=None, timeout=None, default_timeout=None,
             connect_retries=4, instance_id=None, spawn_missing_named=False,
             resolved=False, idle_probe=False):
        assert op == "project_files"
        return {"ok": True, "result": po.project_files(bridge, **params)}

    monkeypatch.setattr(bn.cli, "send_request", send)

    assert bn.cli.main(["project", "files", "--folder", "usr/bin", "--flat"]) == 0
    out = capsys.readouterr().out
    assert "/opt" not in out and "/usr/lib" not in out
    assert "- /usr/bin  (3 files)" in out
    assert out.rstrip().endswith("3 files, 1 folder")

    assert bn.cli.main(["project", "files", "--folder", "usr", "--limit", "2"]) == 0
    out = capsys.readouterr()
    lines = out.out.rstrip().splitlines()
    assert "- /usr  (1 file, 5 recursive)" in lines
    assert "- /usr/bin  (3 files)" in lines
    assert lines[-2] == "5 files, 3 folders"
    assert lines[-1] == "// showing 2 of 5 (3 more); rerun with --offset 2 or a larger --limit"


def test_project_files_unknown_folder_is_exit_2_and_help_says_folders_are_unpaged_1080(
    po, opened, monkeypatch, capsys
):
    from test_project_ops import _bridge_with_rows, _firmware_tree
    manager, project = opened
    _firmware_tree(project)
    bridge = _bridge_with_rows(manager, [])
    _one_instance(monkeypatch)

    def send(op, *, params=None, target=None, timeout=None, default_timeout=None,
             connect_retries=4, instance_id=None, spawn_missing_named=False,
             resolved=False, idle_probe=False):
        try:
            return {"ok": True, "result": po.project_files(bridge, **params)}
        except RuntimeError as exc:  # the dispatcher's `ok: false` envelope
            raise BridgeError(str(exc)) from exc

    monkeypatch.setattr(bn.cli, "send_request", send)

    assert bn.cli.main(["project", "files", "--folder", "usr/bni", "--flat"]) == 2
    captured = capsys.readouterr()
    assert "No project folder matches '/usr/bni'. Top-level folders: /opt, /usr" in captured.err
    assert "(no project files)" not in captured.out

    assert bn.cli.main(["project", "files", "--flat"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert "- /opt  (0 files)" in out and "- /usr  (1 file)" in out
    assert out[-1] == "0 files, 2 folders; 5 files, 2 folders below (not listed: --flat)"

    with pytest.raises(SystemExit):
        bn.cli.main(["project", "files", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "folders[] is returned whole on every page" in help_text


def test_project_load_params(fake_transport, monkeypatch):
    from bn.transport import REFRESH_REQUEST_TIMEOUT
    _one_instance(monkeypatch)
    loaded = {"ok": True, "result": {"loaded": True, "path": "/p/fw.bnpr/data/ab/cd",
                                     "targets": [], "project_file_id": FILE_ID_A,
                                     "project_path": "/fw/app", "substituted_from": None}}
    calls = fake_transport({"project_load": loaded})

    assert bn.cli.main(["project", "load", "fw/app"]) == 0
    assert bn.cli.main(["project", "load", FILE_ID_A[:8], "--no-bndb", "--quick"]) == 0

    assert calls[0]["params"] == {"selector": "fw/app", "prefer_bndb": True, "quick": False,
                                  "link": True, "workdir": os.getcwd()}
    assert calls[0]["default_timeout"] == REFRESH_REQUEST_TIMEOUT
    assert calls[1]["params"] == {"selector": FILE_ID_A[:8], "prefer_bndb": False,
                                  "quick": True, "link": True, "workdir": os.getcwd()}


def test_project_import_params(fake_transport, monkeypatch, tmp_path, capsys):
    _one_instance(monkeypatch)
    src = tmp_path / "blob.bin"
    src.write_bytes(b"\x7fELF")
    row = {"id": FILE_ID_A, "name": "blob.bin", "path": "/fw/blob.bin", "folder": "/fw",
           "description": "", "size": 4, "exists_on_disk": True, "is_database": False,
           "open_target_id": None, "sibling_database_id": None}
    calls = fake_transport({"project_import": {"ok": True, "result": row}})

    assert bn.cli.main(["project", "import", str(src)]) == 0
    assert bn.cli.main(["project", "import", str(src), "--folder", "fw", "--name", "blob.bin",
                        "--description", "d"]) == 0

    assert calls[0]["params"] == {"path": os.path.abspath(src)}
    assert calls[1]["params"] == {"path": os.path.abspath(src), "folder": "fw",
                                  "name": "blob.bin", "description": "d"}
    out = capsys.readouterr().out
    assert "imported:" in out and "/fw/blob.bin" in out


def test_project_import_sends_the_requested_path_and_shows_the_followed_link_1079(
    fake_transport, monkeypatch, tmp_path, capsys
):
    """#1079: the CLI resolved the path before sending, so the bridge never saw
    the applet link's own name."""
    _one_instance(monkeypatch)
    play = tmp_path / "play"
    play.write_bytes(b"\x7fELF")
    record = tmp_path / "record"
    record.symlink_to("play")
    row = {"id": FILE_ID_A, "name": "record", "path": "/usr/bin/record", "folder": "/usr/bin",
           "description": "", "size": 4, "exists_on_disk": True, "is_database": False,
           "open_target_id": None, "sibling_database_id": None,
           "source_symlink": f"{record} -> {play}"}
    calls = fake_transport({"project_import": {"ok": True, "result": row}})
    monkeypatch.chdir(tmp_path)

    assert bn.cli.main(["project", "import", "record", "--folder", "usr/bin"]) == 0

    assert calls[0]["params"] == {"path": str(record), "folder": "usr/bin"}
    out = capsys.readouterr().out
    assert "/usr/bin/record" in out
    assert f"  (symlink: {record} -> {play})" in out


def test_project_import_through_a_directory_symlink_and_dotdot_reads_the_named_file_1079(
    po, populated, monkeypatch, tmp_path, capsys
):
    """#1079 review: the CLI made the path absolute with `os.path.abspath`,
    which deletes `vbin/..` from the STRING, so `vbin/../tool` (the kernel
    follows the directory link first: `opt/vendor/tool`) imported `./tool`.
    The path is now sent un-normalised and the bridge resolves it."""
    from test_project_ops import _bridge_with_rows
    manager, project, _ = populated
    bridge = _bridge_with_rows(manager, [])
    _one_instance(monkeypatch)
    image = tmp_path / "image"
    (image / "opt/vendor/bin").mkdir(parents=True)
    (image / "opt/vendor/tool").write_bytes(b"VENDOR")
    (image / "tool").write_bytes(b"ROOT")
    (image / "vbin").symlink_to("opt/vendor/bin")
    sent = []

    def send(op, *, params=None, target=None, timeout=None, default_timeout=None,
             connect_retries=4, instance_id=None, spawn_missing_named=False,
             resolved=False, idle_probe=False):
        sent.append(params["path"])
        return {"ok": True, "result": po.project_import(bridge, **params)}

    monkeypatch.setattr(bn.cli, "send_request", send)
    monkeypatch.chdir(image)

    assert bn.cli.main(["project", "import", "vbin/../tool", "--folder", "opt/vendor",
                        "--format", "json"]) == 0

    row = json.loads(capsys.readouterr().out)
    assert os.path.isabs(sent[0]) and sent[0].endswith("/image/vbin/../tool")
    assert row["path"] == "/opt/vendor/tool" and "source_symlink" not in row
    stored = manager.resolve_file("/opt/vendor/tool")
    assert open(stored.path_on_disk, "rb").read() == b"VENDOR"


def test_project_import_onto_an_existing_path_is_exit_2_with_the_refusal_1079(
    po, populated, monkeypatch, tmp_path, capsys
):
    """The real `project_import` handler behind the CLI: the bridge's refusal
    travels as the `ok: false` error, which is exit 2, and nothing is created."""
    from test_project_ops import _bridge_with_rows
    manager, project, _ = populated
    bridge = _bridge_with_rows(manager, [])
    _one_instance(monkeypatch)
    src = tmp_path / "play"
    src.write_bytes(b"\x7fELF")

    def send(op, *, params=None, target=None, timeout=None, default_timeout=None,
             connect_retries=4, instance_id=None, spawn_missing_named=False,
             resolved=False, idle_probe=False):
        assert op == "project_import"
        try:
            return {"ok": True, "result": po.project_import(bridge, **params)}
        except RuntimeError as exc:  # the dispatcher's `ok: false` envelope
            raise BridgeError(str(exc)) from exc

    monkeypatch.setattr(bn.cli, "send_request", send)
    assert bn.cli.main(["project", "import", str(src), "--folder", "usr/bin"]) == 0
    capsys.readouterr()
    [existing] = [pf for pf in project.files if manager.path_in_project(pf) == "/usr/bin/play"]
    before = list(project.files)

    assert bn.cli.main(["project", "import", str(src), "--folder", "usr/bin"]) == 2

    captured = capsys.readouterr()
    assert (f"project_import: /usr/bin/play already exists in the project (file {existing.id}); "
            "import it under another name with --name <other>, or remove the existing file "
            f"first with `bn project delete {existing.id}`") in captured.err
    assert "imported:" not in captured.out
    assert project.files == before


def test_project_export_params(fake_transport, monkeypatch, tmp_path, capsys):
    _one_instance(monkeypatch)
    dest = tmp_path / "out.bin"
    calls = fake_transport({"project_export": {
        "ok": True, "result": {"exported": True, "dest": str(dest), "project_file_id": FILE_ID_A}}})

    assert bn.cli.main(["project", "export", "fw/app", str(dest)]) == 0

    assert calls[0]["params"] == {"selector": "fw/app", "dest": str(dest.resolve())}
    assert f"exported: {dest}" in capsys.readouterr().out


def test_project_delete_params(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    calls = fake_transport({"project_delete": {
        "ok": True, "result": {"deleted": True, "project_file_id": FILE_ID_A}}})

    assert bn.cli.main(["project", "delete", "fw/app"]) == 0

    assert calls[0]["params"] == {"selector": "fw/app"}
    assert FILE_ID_A in capsys.readouterr().out


def test_project_delete_force_forwards_and_warns_about_dependents_1078(fake_transport, monkeypatch, capsys):
    # #1078: `--force` is the only way past the linked-provider refusal; the
    # forced delete names what it orphaned, in text and JSON.
    _one_instance(monkeypatch)
    dependents = [
        {"project_file_id": "db-1", "project_path": "/usr/bin/player.bndb",
         "libraries": ["libcodec.so.1.2"], "open": False, "selector": None},
        {"project_file_id": "raw-2", "project_path": "/usr/bin/viewer",
         "libraries": ["libcodec.so.1.2"], "open": True, "selector": "viewer"},
    ]
    calls = fake_transport({"project_delete": {
        "ok": True,
        "result": {"deleted": True, "project_file_id": FILE_ID_A,
                   "project_path": "/opt/vendor/lib/libcodec.so.1.2", "dependents": dependents}}})

    assert bn.cli.main(["project", "delete", "opt/vendor/lib/libcodec.so.1.2", "--force"]) == 0
    assert calls[0]["params"] == {"selector": "opt/vendor/lib/libcodec.so.1.2", "force": True}
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"deleted: {FILE_ID_A}"
    assert out[1].startswith("warning: this file was the linked provider of 2 target(s)")
    assert out[2] == "  /usr/bin/player.bndb  (saved database; libcodec.so.1.2)"
    assert out[3] == "  /usr/bin/viewer  (open as viewer; libcodec.so.1.2)"

    assert bn.cli.main(["project", "delete", FILE_ID_A, "--force", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["dependents"] == dependents


def test_project_delete_text_explains_sibling_and_unreadable_record_1078(fake_transport, monkeypatch, capsys):
    # A dependent bound through the library's database, and a forced delete
    # past a link record nobody could read: both are said in text mode.
    _one_instance(monkeypatch)
    fake_transport({"project_delete": {"ok": True, "result": {
        "deleted": True, "project_file_id": FILE_ID_A,
        "project_path": "/opt/vendor/lib/libcodec.so.1.2",
        "dependents": [{"project_file_id": "db-1", "project_path": "/usr/bin/player.bndb",
                        "libraries": ["libcodec.so.1.2"], "open": False, "selector": None,
                        "provider_path": "/opt/vendor/lib/libcodec.so.1.2.bndb"}],
        "link_record_error": "the project's link record cannot be read: it is version 999",
    }}})

    assert bn.cli.main(["project", "delete", FILE_ID_A, "--force"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[2] == ("  /usr/bin/player.bndb  (saved database; libcodec.so.1.2 "
                      "through /opt/vendor/lib/libcodec.so.1.2.bndb)")
    assert out[3] == ("warning: could not tell which targets were linked to this file: "
                      "the project's link record cannot be read: it is version 999")


def test_project_close_params_and_text(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    calls = fake_transport({"project_close": {"ok": True, "result": {
        "closed": True, "path": "/p/fw.bnpr",
        "targets_closed": [
            {"path": "/p/fw.bnpr/data/ab/cd", "unsaved": True, "engine_modified": True},
            {"path": "/p/fw.bnpr/data/ef/01", "unsaved": False, "engine_modified": False},
        ]}}})

    assert bn.cli.main(["project", "close"]) == 0
    assert bn.cli.main(["project", "close", "--force"]) == 0

    assert calls[0]["params"] == {"force": False}
    assert calls[1]["params"] == {"force": True}
    out = capsys.readouterr().out
    assert "closed project: /p/fw.bnpr" in out
    assert "- /p/fw.bnpr/data/ab/cd  [unsaved changes discarded]" in out
    assert "- /p/fw.bnpr/data/ef/01\n" in out


def test_project_refusal_is_exit_2(monkeypatch, capsys):
    from bn.transport import BridgeError
    _one_instance(monkeypatch)

    def refuse(op, **kwargs):
        raise BridgeError("No project is open in this bridge")

    monkeypatch.setattr(bn.cli, "send_request", refuse)

    rc = bn.cli.main(["project", "info"])

    assert rc == 2
    assert "No project is open in this bridge" in capsys.readouterr().err


# --- renderers ------------------------------------------------------------------


def _page(items, *, folders, total=None, offset=0, limit=None):
    """The `project_files` envelope: a paged `items` list plus the unpaged
    `folders` side list (#1080)."""
    total = len(items) if total is None else total
    return {"kind": "project_files", "items": items, "total": total, "offset": offset,
            "limit": limit, "returned": len(items), "has_more": offset + len(items) < total,
            "folders": folders}


def _files_result():
    return _page([
        {"id": FILE_ID_A, "name": "app", "path": "/fw/app", "folder": "/fw",
         "description": "", "size": 4096, "exists_on_disk": True, "is_database": False,
         "open_target_id": None, "sibling_database_id": FILE_ID_B},
        {"id": FILE_ID_B, "name": "app.bndb", "path": "/fw/app.bndb", "folder": "/fw",
         "description": "", "size": 123456, "exists_on_disk": True, "is_database": True,
         "open_target_id": "123:4:1", "sibling_database_id": None},
    ], folders=[{"id": "f-1", "path": "/fw", "files": 2, "files_recursive": 2}])


def test_project_files_text_rows(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"project_files": {"ok": True, "result": _files_result()}})

    assert bn.cli.main(["project", "files"]) == 0

    out = capsys.readouterr().out
    raw_line = next(line for line in out.splitlines() if "/fw/app" in line and "bndb" not in line.split()[1:2])
    db_line = next(line for line in out.splitlines() if "/fw/app.bndb" in line)
    assert raw_line.startswith(FILE_ID_A[:8])
    assert raw_line.split()[1] == "raw"
    assert "4096" in raw_line
    assert f"sibling db: {FILE_ID_B[:8]}" in raw_line
    assert "[open as" not in raw_line
    assert db_line.startswith(FILE_ID_B[:8])
    assert db_line.split()[1] == "bndb"
    assert "123456" in db_line
    assert "[open as -t fw/app.bndb]" in db_line
    assert out.index("folders:") > out.index("/fw/app.bndb")
    assert "- /fw  (2 files)" in out
    assert out.rstrip().endswith("2 files, 1 folder")


@pytest.mark.parametrize("path,selector", [
    ("/2", "123:4:1"), ("/active", "123:4:1"), ("/fw/2", "fw/2"), ("/002", "002"),
])
def test_project_files_open_selector_avoids_reserved_names(
        fake_transport, monkeypatch, capsys, path, selector):
    _one_instance(monkeypatch)
    page = _page([{"id": FILE_ID_A, "path": path, "open_target_id": "123:4:1"}], folders=[])
    fake_transport({"project_files": {"ok": True, "result": page}})
    assert bn.cli.main(["project", "files"]) == 0
    assert f"{path}  [open as -t {selector}]" in capsys.readouterr().out


def test_project_files_json_is_raw(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"project_files": {"ok": True, "result": _files_result()}})

    assert bn.cli.main(["project", "files", "--format", "json"]) == 0

    assert json.loads(capsys.readouterr().out) == _files_result()


def test_project_load_text_has_project_file_line(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    # The substitution is explained by the bridge's own note (`notes`); the
    # CLI prints that note once and adds no second line.
    note = f"Loaded the project database /fw/app.bndb instead of the raw file /fw/app ({FILE_ID_A})"
    fake_transport({"project_load": {"ok": True, "result": {
        "loaded": True, "path": "/p/fw.bnpr/data/ab/cd", "targets": [{"selector": "fw/app.bndb"}],
        "notes": [note], "project_file_id": FILE_ID_B, "project_path": "/fw/app.bndb",
        "substituted_from": FILE_ID_A}}})

    assert bn.cli.main(["project", "load", "fw/app"]) == 0

    out = capsys.readouterr().out
    assert "loaded: /p/fw.bnpr/data/ab/cd" in out
    assert f"Project file: /fw/app.bndb ({FILE_ID_B})" in out
    assert out.count(FILE_ID_A) == 1
    assert "- fw/app.bndb" in out


def test_save_text_project_file_line(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"save_database": {"ok": True, "result": {
        "ok": True, "saved": True, "path": "/p/fw.bnpr/data/ab/cd",
        "project_file_id": FILE_ID_B, "project_path": "/fw/app.bndb", "mode": "created"}}})

    assert bn.cli.main(["save", "-t", "fw/app"]) == 0

    out = capsys.readouterr().out
    assert "saved: /p/fw.bnpr/data/ab/cd" in out
    assert "project file: /fw/app.bndb (created)" in out


def test_save_text_without_project_has_no_project_line(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"save_database": {"ok": True, "result": {
        "ok": True, "saved": True, "path": "/tmp/app.bndb"}}})

    assert bn.cli.main(["save", "-t", "app"]) == 0

    assert "project file:" not in capsys.readouterr().out


def test_target_list_text_project_column_only_when_present(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    rows = [
        {"selector": "fw/app.bndb", "target_id": "123:4:1", "view_id": "4", "view_name": "ELF",
         "filename": "/p/fw.bnpr/data/ab/cd", "project_file_id": FILE_ID_B,
         "project_path": "/fw/app.bndb", "project_name": "app.bndb"},
        {"selector": "plain.so", "target_id": "123:5:2", "view_id": "5", "view_name": "ELF",
         "filename": "/tmp/plain.so", "project_file_id": "", "project_path": "",
         "project_name": ""},
    ]
    fake_transport({"list_targets": {"ok": True, "result": rows}})
    assert bn.cli.main(["target", "list"]) == 0
    out = capsys.readouterr().out
    assert "project: /fw/app.bndb" in out
    assert out.count("project:") == 1

    fake_transport({"list_targets": {"ok": True, "result": [rows[1]]}})
    assert bn.cli.main(["target", "list"]) == 0
    assert "project:" not in capsys.readouterr().out


def test_instance_list_text_shows_project(monkeypatch, capsys):
    owner = _instance("owner", 11, project={"path": "/p/fw.bnpr", "id": "p-1", "name": "fw.bnpr"})
    plain = _instance("plain", 22)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [owner, plain])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    assert bn.cli.main(["instance", "list"]) == 0
    out = capsys.readouterr().out
    owner_line = next(line for line in out.splitlines() if line.startswith("owner"))
    plain_line = next(line for line in out.splitlines() if line.startswith("plain"))
    assert "project=fw.bnpr" in owner_line
    assert "project=" not in plain_line

    assert bn.cli.main(["instance", "list", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    by_id = {item["instance_id"]: item for item in data["items"]}
    assert by_id["owner"]["project"] == {"path": "/p/fw.bnpr", "id": "p-1", "name": "fw.bnpr"}
    assert "project" not in by_id["plain"]


# --- project init (rootfs) ---------------------------------------------------


def _rootfs(tmp_path, name="rootfs"):
    """A fake rootfs tree; detection itself is monkeypatched, so only the
    directory and its project locations matter here."""
    root = tmp_path / name
    root.mkdir()
    return str(root.resolve())


def _patch_layout(monkeypatch, root, *, platform="linux", lookup=None, candidates=2,
                  detect=None):
    """Fake `bn.rootfs_layout` for the CLI: detection returns *root* (or None),
    lookup paths and the candidate scan are canned."""
    from bn import rootfs_layout

    seen = {}
    info = None if detect is False else rootfs_layout.RootfsInfo(
        root, platform, ["bin", "lib", "etc/ld.so.conf"])
    paths = lookup if lookup is not None else [
        rootfs_layout.LookupPath("/opt/vendor/lib", "ld_so_conf:/etc/ld.so.conf.d/vendor.conf"),
        rootfs_layout.LookupPath("/lib", "default"),
    ]

    def detect_root(start, *, explicit=False):
        seen["detect"] = (start, explicit)
        return info

    def scan_libraries(scanned_root, scanned_paths):
        seen["scan"] = (scanned_root, list(scanned_paths))
        return [object()] * candidates, ["note: /lib/escape.so resolves outside the root"]

    monkeypatch.setattr(bn.commands.project.rootfs_layout, "detect_root", detect_root)
    monkeypatch.setattr(bn.commands.project.rootfs_layout, "lookup_paths",
                        lambda r, p: list(paths) if p != "unknown" else [])
    monkeypatch.setattr(bn.commands.project.rootfs_layout, "scan_libraries", scan_libraries)
    return seen


def _patch_projects_dir(monkeypatch, tmp_path):
    cache = tmp_path / "cache" / "projects"
    monkeypatch.setattr(bn.commands.project.paths, "projects_dir", lambda: cache)
    return cache


def _sync_result(root, imported=2, skipped=0, changed=()):
    return {
        "root": root, "platform": "linux",
        "lookup_paths": [{"path": "/opt/vendor/lib", "source": "ld_so_conf:/etc/ld.so.conf.d/vendor.conf"},
                         {"path": "/lib", "source": "default"}],
        "imported": [{"id": FILE_ID_A, "name": "libc.so", "path": "/lib/libc.so", "folder": "/lib",
                      "description": "rootfs library; names: libc.so, ld-musl-aarch64.so.1",
                      "size": 1234, "exists_on_disk": True, "is_database": False,
                      "open_target_id": None, "sibling_database_id": None}][:imported],
        "skipped_existing": skipped,
        "changed": list(changed),
        "skipped_not_elf": 1,
        "notes": [],
    }


def _sync_result_many(root, count):
    """*count* distinct imported rows, for the display-cap tests (#1096 A5):
    `_sync_result` reuses one canned row sliced down, not up."""
    imported = [
        {"id": f"{i:08x}-0000-4000-8000-{i:012x}", "name": f"lib{i}.so",
         "path": f"/lib/lib{i}.so", "folder": "/lib", "description": "rootfs library",
         "size": 100 + i, "exists_on_disk": True, "is_database": False,
         "open_target_id": None, "sibling_database_id": None}
        for i in range(count)
    ]
    return {
        "root": root, "platform": "linux",
        "lookup_paths": [{"path": "/lib", "source": "default"}],
        "imported": imported, "skipped_existing": 0, "changed": [],
        "skipped_not_elf": 0, "notes": [],
    }


def test_project_help_lists_rootfs_commands(capsys):
    with pytest.raises(SystemExit):
        bn.cli.main(["project", "--help"])
    out = capsys.readouterr().out
    assert "init" in out and "libs" in out and "link" in out


def test_project_init_dry_run_needs_no_bridge(monkeypatch, tmp_path, capsys):
    import bn.commands.project
    root = _rootfs(tmp_path)
    seen = _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda *a, **k: pytest.fail("dry-run must not send"))
    monkeypatch.setattr(bn.cli, "list_instances",
                        lambda: pytest.fail("dry-run must not consult the registry"))
    monkeypatch.chdir(root)

    rc = bn.cli.main(["project", "init", "--dry-run"])

    assert rc == 0
    assert seen["detect"] == (os.getcwd(), False)
    assert seen["scan"][0] == root and len(seen["scan"][1]) == 2
    out = capsys.readouterr().out
    assert f"rootfs: {root}" in out
    assert "platform: linux" in out
    assert "markers: bin, lib, etc/ld.so.conf" in out
    assert f"project: {root}.bnpr  [new]" in out
    assert "/opt/vendor/lib  (ld_so_conf:/etc/ld.so.conf.d/vendor.conf)" in out
    assert "/lib  (default)" in out
    assert "candidate libraries: 2" in out
    assert "note: /lib/escape.so resolves outside the root" in out
    assert "dry-run: nothing was created" in out
    assert not os.path.exists(root + ".bnpr")


def test_project_init_dry_run_json_and_explicit_root(monkeypatch, tmp_path, capsys):
    import bn.commands.project
    root = _rootfs(tmp_path)
    seen = _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)

    rc = bn.cli.main(["project", "init", root, "--dry-run", "--format", "json"])

    assert rc == 0
    assert seen["detect"] == (root, True)
    data = json.loads(capsys.readouterr().out)
    assert data["dry_run"] is True
    assert data["root"] == root and data["platform"] == "linux"
    assert data["project_path"] == root + ".bnpr" and data["project_exists"] is False
    assert data["name"] == "rootfs"
    assert data["lookup_paths"][0] == {"path": "/opt/vendor/lib",
                                       "source": "ld_so_conf:/etc/ld.so.conf.d/vendor.conf"}
    assert data["candidate_libraries"] == 2


def test_project_init_outside_a_rootfs_is_exit_2(monkeypatch, tmp_path, capsys, fake_transport):
    import bn.commands.project
    _patch_layout(monkeypatch, str(tmp_path), detect=False)
    monkeypatch.chdir(tmp_path)
    calls = fake_transport()
    monkeypatch.setattr(
        bn.commands.project.rootfs_layout, "lookup_paths",
        lambda *_: pytest.fail("refused implicit root must not scan host lookup paths"))

    rc = bn.cli.main(["project", "init"])

    assert rc == 2
    err = capsys.readouterr().err
    assert "not inside a firmware root filesystem" in err
    assert f"looked from {os.getcwd()} up to /" in err
    assert "pass an explicit firmware root: bn project init ROOT" in err
    assert calls == []


@pytest.mark.parametrize("verb", ["open", "init"])
def test_fresh_project_starts_a_bridge_and_load_reuses_it(verb, tmp_path, monkeypatch, capsys):
    import bn.commands.project
    import bn.transport as transport

    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    path = root + ".bnpr"
    if verb == "open":
        os.mkdir(path)
    instances = []

    def spawn(*args, **kwargs):
        assert not instances
        instances.append(_instance("owner", 11, project={"path": path}))
        return instances[0]

    def request(instance, op, **kwargs):
        assert instance is instances[0]
        if op == "associate_project_roots":
            return {"ok": True, "result": {"associated": [os.getcwd()]}}
        if op == "project_load":
            return {"ok": True, "result": {
                "loaded": True, "path": "/p/app", "project_path": "/app",
                "targets": [{"selector": "app"}],
            }}
        assert op == ("project_open" if verb == "open" else "project_create")
        return {"ok": True, "result": _project_info(path, created=verb == "init")}

    monkeypatch.setattr(transport, "_auto_spawn_locked", spawn)
    monkeypatch.setattr(transport, "_send_request_to_instance", request)
    monkeypatch.setattr(transport, "list_instances", lambda **kwargs: instances)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: instances)
    args = [path] if verb == "open" else [root, "--no-libs"]
    assert bn.cli.main(["project", verb, *args]) == 0
    assert bn.cli.session_state.read()["instance_id"] == "owner"
    capsys.readouterr()
    assert bn.cli.main(["project", "load", "app", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["project_path"] == "/app"


def test_project_init_creates_syncs_and_pins(fake_transport, monkeypatch, tmp_path, capsys):
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    cache = _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    project_path = root + ".bnpr"
    calls = fake_transport({
        "project_create": {"ok": True, "result": _project_info(project_path, created=True,
                                                               name="rootfs"),
                           "instance": "bridge-a"},
        "associate_project_roots": {"ok": True, "result": {"associated": [os.getcwd()]}},
        "project_sync_libs": {"ok": True, "result": _sync_result(root)},
    })

    rc = bn.cli.main(["project", "init", root])

    assert rc == 0
    assert [c["op"] for c in calls] == ["project_create", "associate_project_roots",
                                        "project_sync_libs"]
    assert calls[0]["params"] == {"path": project_path, "name": "rootfs",
                                  "rootfs": {"root": root, "platform": "linux"}}
    assert calls[0]["spawn_missing_named"] is True
    assert calls[2]["params"] == {"root": root, "platform": "linux", "dry_run": False}
    assert calls[2]["instance_id"] == "bridge-a"
    assert bn.cli.session_state.read()["instance_id"] == "bridge-a"
    out = capsys.readouterr().out
    assert f"project: {project_path}  [created]  instance: bridge-a" in out
    assert "platform: linux" in out
    assert "/opt/vendor/lib  (ld_so_conf:" in out
    assert "libraries: imported 1 / skipped 0 / changed 0" in out
    assert "/lib/libc.so" in out
    assert "skipped (not ELF): 1" in out
    assert "next: `bn project files`" in out and "bn project load <path-in-project>" in out
    # #1075 review: the cache `projects` directory is the FALLBACK's parent; a
    # project created at the preferred location must not leave one behind.
    assert not cache.exists() and not cache.parent.exists()


def test_project_init_name_override(fake_transport, monkeypatch, tmp_path):
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    calls = fake_transport({
        "project_create": {"ok": True, "result": _project_info(root + ".bnpr", created=True)},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
    })

    assert bn.cli.main(["project", "init", root, "--name", "camera-fw", "--no-libs"]) == 0

    assert calls[0]["params"]["name"] == "camera-fw"


def test_project_init_opens_existing_preferred_project(fake_transport, monkeypatch, tmp_path, capsys):
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    project_path = root + ".bnpr"
    os.mkdir(project_path)
    _one_instance(monkeypatch)
    calls = fake_transport({
        "project_open": {"ok": True, "result": _project_info(project_path, opened=True),
                         "instance": "bridge-a"},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
        "project_sync_libs": {"ok": True, "result": _sync_result(root, imported=0, skipped=2)},
    })

    rc = bn.cli.main(["project", "init", root])

    assert rc == 0
    assert [c["op"] for c in calls] == ["project_open", "associate_project_roots",
                                        "project_sync_libs"]
    assert calls[0]["params"] == {"path": project_path}
    out = capsys.readouterr().out
    assert f"project: {project_path}  [opened]" in out
    assert "libraries: imported 0 / skipped 2 / changed 0" in out


def test_project_init_prefers_existing_fallback_over_new_preferred(
    fake_transport, monkeypatch, tmp_path
):
    import bn.commands.project
    from bn import rootfs_layout
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    cache = _patch_projects_dir(monkeypatch, tmp_path)
    _preferred, fallback = rootfs_layout.project_location(root, str(cache))
    os.makedirs(fallback)
    _one_instance(monkeypatch)
    calls = fake_transport({
        "project_open": {"ok": True, "result": _project_info(fallback, opened=True)},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
    })

    assert bn.cli.main(["project", "init", root, "--no-libs"]) == 0

    assert calls[0]["op"] == "project_open"
    assert calls[0]["params"] == {"path": fallback}


def _readonly_parent_rootfs(monkeypatch, tmp_path):
    """A rootfs whose PARENT is not writable (and only that directory: the
    cache location keeps the real answer), as `os.access` reports it."""
    import bn.commands.project
    parent = tmp_path / "srv"
    parent.mkdir()
    root = _rootfs(parent)
    real_access = os.access
    monkeypatch.setattr(
        bn.commands.project.os, "access",
        lambda p, mode: False if os.fspath(p) == str(parent.resolve()) else real_access(p, mode))
    return root


def test_project_init_falls_back_to_cache_when_parent_unwritable(
    fake_transport, monkeypatch, tmp_path
):
    import bn.commands.project
    from bn import rootfs_layout
    root = _readonly_parent_rootfs(monkeypatch, tmp_path)
    _patch_layout(monkeypatch, root)
    cache = _patch_projects_dir(monkeypatch, tmp_path)
    _preferred, fallback = rootfs_layout.project_location(root, str(cache))
    _one_instance(monkeypatch)
    calls = fake_transport({
        "project_create": {"ok": True, "result": _project_info(fallback, created=True)},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
    })

    assert bn.cli.main(["project", "init", root, "--no-libs"]) == 0

    assert calls[0]["op"] == "project_create"
    assert calls[0]["params"]["path"] == fallback


def test_project_init_creates_the_cache_projects_dir_before_the_bridge_creates_1075(
    monkeypatch, tmp_path, capsys
):
    """#1075 item 1: the fallback parent `<cache>/projects` did not exist on a
    fresh machine, so the bridge's `os.open(parent)` died with FileNotFoundError."""
    import stat
    import bn.commands.project
    from bn import rootfs_layout
    root = _readonly_parent_rootfs(monkeypatch, tmp_path)
    _patch_layout(monkeypatch, root)
    cache = _patch_projects_dir(monkeypatch, tmp_path)
    preferred, fallback = rootfs_layout.project_location(root, str(cache))
    _one_instance(monkeypatch)
    assert not cache.exists()
    seen = []

    def send(op, *, params=None, target=None, timeout=None, default_timeout=None,
             connect_retries=4, instance_id=None, spawn_missing_named=False,
             resolved=False, idle_probe=False):
        if op == "project_create":
            # The bridge opens the parent BEFORE it creates the project.
            seen.append((os.path.isdir(os.path.dirname(params["path"])),
                         stat.S_IMODE(os.stat(cache).st_mode)))
            return {"ok": True, "result": _project_info(fallback, created=True)}
        return {"ok": True, "result": {"associated": []}}

    monkeypatch.setattr(bn.cli, "send_request", send)

    assert bn.cli.main(["project", "init", root, "--no-libs"]) == 0

    assert seen == [(True, 0o700)]
    out = capsys.readouterr().out
    assert (f"fallback: parent {os.path.dirname(preferred)} is not writable by this user "
            f"\u2192 cache fallback {fallback}") in out


def test_project_init_dry_run_explains_the_cache_fallback_and_creates_nothing_1075(
    monkeypatch, tmp_path, capsys
):
    import bn.commands.project
    from bn import rootfs_layout
    root = _readonly_parent_rootfs(monkeypatch, tmp_path)
    _patch_layout(monkeypatch, root)
    cache = _patch_projects_dir(monkeypatch, tmp_path)
    preferred, fallback = rootfs_layout.project_location(root, str(cache))
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda *a, **k: pytest.fail("dry-run must not send"))

    assert bn.cli.main(["project", "init", root, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert f"project: {fallback}  [new]" in out
    assert (f"fallback: parent {os.path.dirname(preferred)} is not writable by this user "
            f"\u2192 cache fallback {fallback}") in out
    assert not cache.exists(), "--dry-run must not create the cache projects dir"

    assert bn.cli.main(["project", "init", root, "--dry-run", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["project_path"] == fallback
    assert data["fallback_from"] == os.path.dirname(preferred)
    # A permission denial (plain `os.access` failure, no read-only mount),
    # named distinctly from a read-only filesystem (#1096 A6b).
    assert data["fallback_reason"] == "permission"

    # A writable parent is the preferred location: no fallback, no note.
    monkeypatch.setattr(bn.commands.project.os, "access", lambda p, mode: True)
    assert bn.cli.main(["project", "init", root, "--dry-run", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["project_path"] == preferred and data["fallback_from"] is None
    assert data["fallback_reason"] is None


def test_project_init_dry_run_fallback_note_distinguishes_a_read_only_mount_1096(
    monkeypatch, tmp_path, capsys,
):
    """#1096 A6b: "is not writable" read the same for a read-only mount and a
    permission denial, though the fix differs (remount, versus chown/chmod/run
    as the owning user). The note, and `fallback_reason` in JSON, now say
    which."""
    import bn.commands.project
    from bn import rootfs_layout
    root = _readonly_parent_rootfs(monkeypatch, tmp_path)
    _patch_layout(monkeypatch, root)
    cache = _patch_projects_dir(monkeypatch, tmp_path)
    preferred, fallback = rootfs_layout.project_location(root, str(cache))
    real_statvfs = os.statvfs
    unwritable = os.path.dirname(preferred)
    monkeypatch.setattr(
        bn.commands.project.os, "statvfs",
        lambda p: types.SimpleNamespace(f_flag=os.ST_RDONLY) if p == unwritable
        else real_statvfs(p))

    assert bn.cli.main(["project", "init", root, "--dry-run", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["fallback_reason"] == "read_only"

    assert bn.cli.main(["project", "init", root, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert (f"fallback: parent {unwritable} is on a read-only filesystem "
            f"\u2192 cache fallback {fallback}") in out


@pytest.mark.parametrize("obstacle", ["cache_root_is_a_file", "projects_is_a_file",
                                      "projects_is_a_dangling_symlink", "cache_root_unwritable"])
@pytest.mark.parametrize("dry_run", [True, False])
def test_project_init_with_an_unusable_cache_fallback_is_a_handled_refusal_1075(
    monkeypatch, tmp_path, capsys, obstacle, dry_run
):
    """#1075 review: when the cache fallback cannot be created the real run
    died with a traceback (`PermissionError` / `FileExistsError`, exit 1) while
    `--dry-run` had just promised `[new]` at exit 0. Both now refuse at exit 2
    naming the directory and the reason, before anything is sent."""
    import bn.commands.project
    root = _readonly_parent_rootfs(monkeypatch, tmp_path)
    _patch_layout(monkeypatch, root)
    cache = _patch_projects_dir(monkeypatch, tmp_path)
    blocker = cache.parent
    if obstacle == "cache_root_is_a_file":
        cache.parent.write_text("not a directory")
    elif obstacle == "projects_is_a_file":
        cache.parent.mkdir()
        cache.write_text("not a directory")
        blocker = cache
    elif obstacle == "projects_is_a_dangling_symlink":
        cache.parent.mkdir()
        cache.symlink_to(tmp_path / "nowhere")
        blocker = cache
    else:
        cache.parent.mkdir()
        patched = bn.commands.project.os.access
        monkeypatch.setattr(
            bn.commands.project.os, "access",
            lambda p, mode: False if os.fspath(p) == str(cache.parent) else patched(p, mode))
    _one_instance(monkeypatch)
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda *a, **k: pytest.fail("nothing may be sent"))

    argv = ["project", "init", root] + (["--dry-run"] if dry_run else [])
    assert bn.cli.main(argv) == 2

    captured = capsys.readouterr()
    assert f"cannot create the cache projects directory {cache}" in captured.err
    assert str(blocker) in captured.err
    assert "BN_CACHE_DIR" in captured.err and "Traceback" not in captured.err
    assert "[new]" not in captured.out
    assert not cache.is_dir()


def test_project_init_attaches_to_the_owner_then_syncs(
    fake_transport, monkeypatch, tmp_path, capsys
):
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    project_path = root + ".bnpr"
    os.mkdir(project_path)
    owner = _instance("owner", 11, project={"path": project_path, "id": "p-1", "name": "rootfs"})
    other = _instance("other", 22)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [other, owner])
    bn.cli.session_state.update(instance_id="other", target="app")
    calls = fake_transport({"project_sync_libs": {"ok": True, "result": _sync_result(root)}})

    rc = bn.cli.main(["project", "init", root])

    assert rc == 0
    # No project_open/create: the owner is pinned and only the sync is sent to it.
    assert [c["op"] for c in calls] == ["project_sync_libs"]
    assert calls[0]["instance_id"] == "owner"
    state = bn.cli.session_state.read()
    assert state["instance_id"] == "owner"
    assert "target" not in state
    out = capsys.readouterr().out
    assert f"project: {project_path}  [attached]  instance: owner" in out


def test_project_init_no_libs_skips_sync(fake_transport, monkeypatch, tmp_path, capsys):
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    calls = fake_transport({
        "project_create": {"ok": True, "result": _project_info(root + ".bnpr", created=True),
                           "instance": "bridge-a"},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
    })

    rc = bn.cli.main(["project", "init", root, "--no-libs"])

    assert rc == 0
    assert [c["op"] for c in calls] == ["project_create", "associate_project_roots"]
    out = capsys.readouterr().out
    assert "libraries: not synced (--no-libs)" in out
    assert "/opt/vendor/lib  (ld_so_conf:" in out


def test_project_init_unknown_platform_skips_sync(fake_transport, monkeypatch, tmp_path, capsys):
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root, platform="unknown", candidates=0)
    _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    calls = fake_transport({
        "project_create": {"ok": True, "result": _project_info(root + ".bnpr", created=True),
                           "instance": "bridge-a"},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
    })

    rc = bn.cli.main(["project", "init", root])

    assert rc == 0
    assert [c["op"] for c in calls] == ["project_create", "associate_project_roots"]
    assert calls[0]["params"]["rootfs"] == {"root": root, "platform": "unknown"}
    assert "libraries: not synced (platform unknown" in capsys.readouterr().out


def _real_discovery_rootfs(monkeypatch, tmp_path, *, config_bytes=b"/lib\n"):
    """Patch only `detect_root`; `lookup_paths`/`scan_libraries` run for real
    against a genuine tree on disk, so a `BN_ROOTFS_*` limit set too low
    actually refuses from inside them (#1096 A4 needs a real refusal, not a
    mocked one)."""
    import bn.commands.project
    from bn import rootfs_layout
    root = tmp_path / "rootfs"
    (root / "lib").mkdir(parents=True)
    (root / "lib" / "libgood.so").write_bytes(b"\x7fELF" + b"\x00" * 60)
    (root / "etc").mkdir()
    (root / "etc" / "ld.so.conf").write_bytes(config_bytes)
    resolved = str(root.resolve())
    info = rootfs_layout.RootfsInfo(resolved, "linux", ["lib", "etc/ld.so.conf"])
    monkeypatch.setattr(bn.commands.project.rootfs_layout, "detect_root",
                        lambda start, *, explicit=False: info)
    return resolved


@pytest.mark.parametrize("dry_run", [True, False])
def test_project_init_planner_config_limit_refusal_is_exit_2_not_a_traceback_1096(
    monkeypatch, tmp_path, capsys, dry_run,
):
    """#1096 A4: `_init_plan` runs `lookup_paths`/`scan_libraries` in the CLI
    process itself -- a real `BN_ROOTFS_*` refusal there used to surface as an
    unhandled `RuntimeError` (exit 1, traceback). It must be a `BridgeError`
    (exit 2) that says this is the planning step, in the CLI's own process."""
    root = _real_discovery_rootfs(
        monkeypatch, tmp_path, config_bytes=b"# padding line\n" * 8 + b"/opt/late\n")
    _patch_projects_dir(monkeypatch, tmp_path)
    monkeypatch.setenv("BN_ROOTFS_MAX_CONFIG_BYTES", "4")
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda *a, **k: pytest.fail("a refused plan must not send"))

    argv = ["project", "init", root] + (["--dry-run"] if dry_run else [])
    rc = bn.cli.main(argv)

    assert rc == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "loader config" in err and "exceeds the text limit" in err
    # #1098 review: the generic sentence's own `` `BN_ROOTFS_*` `` substring
    # satisfied a bare "BN_ROOTFS_" check without ever naming the variable
    # that actually bound; pin the SPECIFIC one.
    assert "BN_ROOTFS_MAX_CONFIG_BYTES=4" in err
    assert "planning step" in err and "the CLI process" in err
    assert "session restart" not in err


@pytest.mark.parametrize("dry_run", [True, False])
def test_project_init_planner_work_limit_refusal_is_exit_2_not_a_traceback_1096(
    monkeypatch, tmp_path, capsys, dry_run,
):
    root = _real_discovery_rootfs(monkeypatch, tmp_path)
    _patch_projects_dir(monkeypatch, tmp_path)
    monkeypatch.setenv("BN_ROOTFS_MAX_WORK", "1")
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda *a, **k: pytest.fail("a refused plan must not send"))

    argv = ["project", "init", root] + (["--dry-run"] if dry_run else [])
    rc = bn.cli.main(argv)

    assert rc == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "work limit exceeded" in err and "BN_ROOTFS_MAX_WORK=1" in err
    assert "planning step" in err and "the CLI process" in err
    assert "session restart" not in err


@pytest.mark.parametrize("dry_run", [True, False])
def test_project_init_planner_work_limit_refusal_during_detection_is_exit_2_1096(
    monkeypatch, tmp_path, capsys, dry_run,
):
    """#1096 A4 (review gap): `detect_root` is itself `@_bounded` -- globbing
    for loader markers charges work -- and runs BEFORE the lookup/scan block,
    in its OWN standalone budget. A refusal there needs the identical
    conversion, not just the later one; this uses the real (unmocked)
    `detect_root` to prove it, rather than the patched-detection helper the
    other two tests use."""
    import bn.commands.project
    root = tmp_path / "rootfs"
    for d in ("bin", "sbin", "etc", "lib"):
        (root / d).mkdir(parents=True)
    (root / "lib" / "libgood.so").write_bytes(b"\x7fELF" + b"\x00" * 60)
    (root / "etc" / "ld.so.conf").write_bytes(b"/lib\n")
    _patch_projects_dir(monkeypatch, tmp_path)
    monkeypatch.setenv("BN_ROOTFS_MAX_WORK", "1")
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda *a, **k: pytest.fail("a refused plan must not send"))

    argv = ["project", "init", str(root)] + (["--dry-run"] if dry_run else [])
    rc = bn.cli.main(argv)

    assert rc == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "work limit exceeded" in err and "BN_ROOTFS_MAX_WORK=1" in err
    assert "planning step" in err and "the CLI process" in err
    assert "session restart" not in err


@pytest.mark.parametrize("dry_run", [True, False])
def test_project_init_planner_deadline_refusal_is_exit_2_not_a_traceback_1096(
    monkeypatch, tmp_path, capsys, dry_run,
):
    """#1096 A4: the issue text calls out the deadline explicitly (#1092 made
    it, like the work limit, reachable from the planner); same conversion,
    same real unmocked discovery."""
    import bn.commands.project
    root = tmp_path / "rootfs"
    for d in ("bin", "sbin", "etc", "lib"):
        (root / d).mkdir(parents=True)
    (root / "lib" / "libgood.so").write_bytes(b"\x7fELF" + b"\x00" * 60)
    (root / "etc" / "ld.so.conf").write_bytes(b"/lib\n")
    _patch_projects_dir(monkeypatch, tmp_path)
    monkeypatch.setenv("BN_ROOTFS_TIMEOUT", "0.00001")
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda *a, **k: pytest.fail("a refused plan must not send"))

    argv = ["project", "init", str(root)] + (["--dry-run"] if dry_run else [])
    rc = bn.cli.main(argv)

    assert rc == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "discovery deadline exceeded" in err and "BN_ROOTFS_TIMEOUT" in err
    assert "planning step" in err and "the CLI process" in err
    assert "session restart" not in err


def test_project_init_sync_failure_after_open_is_exit_1(
    fake_transport, monkeypatch, tmp_path, capsys
):
    from bn.transport import BridgeError
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    project_path = root + ".bnpr"
    calls = []

    def send(op, *, params=None, target=None, timeout=None, default_timeout=None,
             connect_retries=4, instance_id=None, spawn_missing_named=False,
             resolved=False, idle_probe=False):
        calls.append(op)
        if op == "project_create":
            return {"ok": True, "result": _project_info(project_path, created=True),
                    "instance": "bridge-a"}
        if op == "associate_project_roots":
            return {"ok": True, "result": {"associated": []}}
        raise BridgeError("Binary Ninja could not import /lib/libc.so: disk full")

    monkeypatch.setattr(bn.cli, "send_request", send)

    rc = bn.cli.main(["project", "init", root])

    assert rc == 1
    assert calls == ["project_create", "associate_project_roots", "project_sync_libs"]
    # The project is open and pinned; only the import step failed.
    assert bn.cli.session_state.read()["instance_id"] == "bridge-a"
    captured = capsys.readouterr()
    assert "error: project_sync_libs: Binary Ninja could not import" in captured.err
    assert f"project: {project_path}  [created]" in captured.out
    assert "libraries: sync FAILED -- Binary Ninja could not import" in captured.out
    # #1075 item 3: the project exists but is empty, so `next: bn project
    # files` would point at nothing; the retry is the sync itself.
    assert "next:" not in captured.out
    assert "`bn project libs --sync`" in captured.out


def test_project_init_artifact_uses_the_bridge_that_answered_sync(
    fake_transport, monkeypatch, tmp_path, capsys
):
    import bn.commands.project

    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    fake_transport({
        "project_create": {"ok": True, "result": _project_info(root + ".bnpr", created=True)},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
        "project_sync_libs": {"ok": True, "result": _sync_result(root), "instance": "lab-full"},
    })
    out = tmp_path / "init.json"
    assert bn.cli.main(["-i", "lab", "project", "init", root, "--format", "json",
                        "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["instance"] == "lab-full"
    assert json.loads(out.read_text())["instance"] == "lab"


def test_project_init_json_summary(fake_transport, monkeypatch, tmp_path, capsys):
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    fake_transport({
        "project_create": {"ok": True, "result": _project_info(root + ".bnpr", created=True),
                           "instance": "bridge-a"},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
        "project_sync_libs": {"ok": True, "result": _sync_result(root)},
    })

    assert bn.cli.main(["project", "init", root, "--format", "json"]) == 0

    data = json.loads(capsys.readouterr().out)
    assert data["created"] is True and data["attached"] is False
    assert data["instance"] == "bridge-a"
    assert data["project"]["path"] == root + ".bnpr"
    assert data["sync"]["skipped_existing"] == 0
    assert data["sync_error"] is None


# --- project libs ---------------------------------------------------------------


def _libs_result():
    return {
        "root": "/fw/rootfs", "platform": "linux", "synced_at": "2026-11-08T10:00:00Z",
        "libs": [
            {"project_file_id": FILE_ID_A, "project_path": "/lib/libc.so",
             "rel_realpath": "/lib/libc.so", "soname": "libc.so",
             "names": ["libc.so", "ld-musl-aarch64.so.1"], "e_machine": 183, "elf_class": 64,
             "sibling_database_id": None},
            {"project_file_id": FILE_ID_B, "project_path": "/opt/vendor/lib/libgreet.so.1.0",
             "rel_realpath": "/opt/vendor/lib/libgreet.so.1.0", "soname": "libgreet.so.1",
             "names": ["libgreet.so.1.0", "libgreet.so.1"], "e_machine": 183, "elf_class": 64,
             "sibling_database_id": "db-1"},
        ],
    }


def test_project_libs_table(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    calls = fake_transport({"project_libs": {"ok": True, "result": _libs_result()}})

    assert bn.cli.main(["project", "libs"]) == 0

    assert [(c["op"], c["params"], c["target"]) for c in calls] == [("project_libs", {}, None)]
    out = capsys.readouterr().out
    assert "rootfs: /fw/rootfs  (linux)  synced: 2026-11-08T10:00:00Z" in out
    assert FILE_ID_A[:8] in out and "64/183" in out and "libc.so" in out
    assert "/opt/vendor/lib/libgreet.so.1.0  libgreet.so.1.0, libgreet.so.1" in out
    assert "[db db-1]" in out


def test_project_libs_empty_hints_sync(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"project_libs": {"ok": True, "result": {
        "root": "/fw/rootfs", "platform": "linux", "synced_at": None, "libs": []}}})

    assert bn.cli.main(["project", "libs"]) == 0

    out = capsys.readouterr().out
    assert "(no rootfs libraries)" in out and "bn project libs --sync" in out


def test_project_libs_sync_params_and_text(fake_transport, monkeypatch, tmp_path, capsys):
    _one_instance(monkeypatch)
    root = _rootfs(tmp_path)
    calls = fake_transport({"project_sync_libs": {"ok": True, "result": _sync_result(
        root, changed=[{"rel_realpath": "/lib/libc.so", "project_file_id": FILE_ID_A}])}})

    assert bn.cli.main(["project", "libs", "--sync"]) == 0
    assert bn.cli.main(["project", "libs", "--sync", "--root", root, "--dry-run"]) == 0

    assert calls[0]["op"] == "project_sync_libs"
    assert calls[0]["params"] == {"dry_run": False}
    assert calls[1]["params"] == {"dry_run": True, "root": root}
    out = capsys.readouterr().out
    assert f"rootfs: {root}  (linux)" in out
    assert "imported 1 / skipped 0 / changed 1" in out
    assert f"/lib/libc.so  ({FILE_ID_A[:8]})" in out


def test_project_libs_sync_text_caps_the_imported_listing_1096(
    fake_transport, monkeypatch, tmp_path, capsys,
):
    """#1096 A5: a real root can import hundreds of libraries; the text
    listing used to print one line per row regardless. Capped at 20, with a
    `+M more` tail; `--format json` stays complete."""
    _one_instance(monkeypatch)
    root = _rootfs(tmp_path)
    fake_transport({"project_sync_libs": {"ok": True, "result": _sync_result_many(root, 25)}})

    assert bn.cli.main(["project", "libs", "--sync"]) == 0
    out = capsys.readouterr().out
    for i in range(20):
        assert f"lib{i}.so" in out
    for i in range(20, 25):
        assert f"lib{i}.so" not in out
    assert "+5 more; `bn project libs` lists them" in out
    assert "imported 25 / skipped 0 / changed 0" in out

    assert bn.cli.main(["project", "libs", "--sync", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["imported"]) == 25
    assert {row["name"] for row in data["imported"]} == {f"lib{i}.so" for i in range(25)}


def test_project_libs_sync_text_no_tail_at_exactly_the_cap_1096(
    fake_transport, monkeypatch, tmp_path, capsys,
):
    _one_instance(monkeypatch)
    root = _rootfs(tmp_path)
    fake_transport({"project_sync_libs": {"ok": True, "result": _sync_result_many(root, 20)}})

    assert bn.cli.main(["project", "libs", "--sync"]) == 0
    out = capsys.readouterr().out
    assert "lib19.so" in out
    assert "more;" not in out


def test_project_init_text_also_caps_the_imported_listing_1096(
    fake_transport, monkeypatch, tmp_path, capsys,
):
    """`project init` shares `_sync_detail_lines` with `project libs --sync`
    (#1096 A5); the cap applies there too without separate wiring."""
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    fake_transport({
        "project_create": {"ok": True, "result": _project_info(root + ".bnpr", created=True),
                           "instance": "bridge-a"},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
        "project_sync_libs": {"ok": True, "result": _sync_result_many(root, 25)},
    })

    assert bn.cli.main(["project", "init", root]) == 0

    out = capsys.readouterr().out
    assert "+5 more; `bn project libs` lists them" in out
    assert "lib24.so" not in out


def test_project_libs_root_without_sync_is_refused(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    calls = fake_transport()

    assert bn.cli.main(["project", "libs", "--root", "/fw"]) == 2

    assert calls == []
    assert "--root and --dry-run only apply with --sync" in capsys.readouterr().err


# --- project link ---------------------------------------------------------------


def _link_result(status="verified", *, dry_run=False, linked=3, relinked=0, rebound=0, **extra):
    failed = status in bn.cli.FAILED_MUTATION_STATUSES
    result = {
        "status": status,
        "success": not failed,
        "preview": dry_run,
        "dry_run": dry_run,
        "committed": (not dry_run) and not failed,
        "libraries": [
            {"name": "libgreet.so.1", "resolved": True, "project_file_id": FILE_ID_B,
             "project_path": "/opt/vendor/lib/libgreet.so.1.0", "backing": "raw"},
            {"name": "libc.so", "resolved": True, "project_file_id": FILE_ID_A,
             "project_path": "/lib/libc.so", "backing": "database"},
            {"name": "libmissing.so", "resolved": False, "project_file_id": None,
             "project_path": None, "backing": None},
        ],
        "scope": ["libgreet.so.1", "libc.so"],
        "linked": linked, "already_linked": 1, "relinked": relinked, "rebound": rebound,
        "unresolved": [{"symbol": "_ITM_registerTMCloneTable",
                        "reason": "not exported by any linked library"},
                       {"symbol": "vendor_hash", "reason": "library libmissing.so not in project"}],
        "ambiguous_libraries": [],
        "measured": not failed,
    }
    result.update(extra)
    return result


def test_project_link_params_and_compact_text(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    calls = fake_transport({"project_link": {"ok": True, "result": _link_result()}})

    rc = bn.cli.main(["project", "link", "-t", "usr/bin/app"])

    assert rc == 0
    assert calls[0]["op"] == "project_link"
    assert calls[0]["params"] == {"dry_run": False, "relink": False}
    assert calls[0]["target"] == "usr/bin/app"
    out = capsys.readouterr().out
    assert "mutation: committed  changed=3  verified=3  noop=1  failed=0  dirty_after=True" in out
    assert "libgreet.so.1            -> /opt/vendor/lib/libgreet.so.1.0  (raw)" in out
    assert "libc.so                  -> /lib/libc.so  (database)" in out
    assert "libmissing.so            -> (not in project)" in out
    assert "linked 3  relinked 0  rebound 0  unresolved 2" in out
    assert "_ITM_registerTMCloneTable  not exported by any linked library" in out
    assert "vendor_hash  library libmissing.so not in project" in out
    assert "next: `bn -t usr/bin/app save`" in out


def test_project_link_preview_sends_dry_run_and_relink(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    calls = fake_transport({"project_link": {"ok": True, "result": _link_result(dry_run=True)}})

    rc = bn.cli.main(["project", "link", "-t", "usr/bin/app", "--preview", "--relink"])

    assert rc == 0
    assert calls[0]["params"] == {"dry_run": True, "relink": True}
    out = capsys.readouterr().out
    assert "mutation: preview" in out
    assert "dirty_after=False" in out


def test_project_link_noop_is_exit_0_and_clean(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"project_link": {"ok": True, "result": _link_result("noop", linked=0)}})

    assert bn.cli.main(["project", "link", "-t", "usr/bin/app"]) == 0

    out = capsys.readouterr().out
    assert "changed=0" in out and "dirty_after=False" in out
    assert "linked 0  relinked 0  rebound 0  unresolved 2" in out


def test_project_link_verification_failed_is_exit_3(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"project_link": {"ok": True, "result": _link_result(
        "verification_failed", notes=["libc.so did not read back on printf"])}})

    rc = bn.cli.main(["project", "link", "-t", "usr/bin/app"])

    assert rc == 3
    out = capsys.readouterr().out
    assert "mutation: FAILED" in out
    assert "first_error: libc.so did not read back on printf" in out


def test_project_link_unreadable_counter_is_exit_4(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"project_link": {"ok": True, "result": _link_result(linked="three")}})

    rc = bn.cli.main(["project", "link", "-t", "usr/bin/app"])

    assert rc == 4
    out = capsys.readouterr().out
    assert "warning: unmeasured" in out
    assert "this op's own counters or flags could not be read" in out
    assert "linked ?" in out


@pytest.mark.parametrize("fmt", ["text", "json", "ndjson"])
def test_project_link_artifact_does_not_confirm_unmeasured_detail(
    fake_transport, monkeypatch, capsys, tmp_path, fmt
):
    _one_instance(monkeypatch)
    fake_transport({"project_link": {"ok": True, "result": _link_result(linked="three")}})
    path = tmp_path / "link"
    assert bn.cli.main(["project", "link", "-t", "usr/bin/app",
                        "--format", fmt, "--out", str(path)]) == 4
    stdout = capsys.readouterr().out
    if fmt == "text":
        assert "result_ok: false" in stdout.splitlines()
        assert "linked ?" in path.read_text()
    else:
        envelope = json.loads(stdout)
        assert envelope["written"] is True and envelope["result_ok"] is False
        assert json.loads(path.read_text())["linked"] == "three"


def test_project_link_json_summary_and_verbose_detail(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    fake_transport({"project_link": {"ok": True, "result": _link_result(target_id="123:2:7")}})

    assert bn.cli.main(["project", "link", "-t", "usr/bin/app", "--summary",
                        "--format", "json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["kind"] == "mutation_summary"
    assert summary["target_id"] == "123:2:7"
    assert summary["ok"] is True and summary["measured"] is True
    assert summary["changed_count"] == 3 and summary["noop_count"] == 1
    assert summary["op_count"] == 4  # Three writes and one noop; unresolved imports are findings.
    assert summary["project_link"]["linked"] == 3
    assert [u["symbol"] for u in summary["project_link"]["unresolved"]] == [
        "_ITM_registerTMCloneTable", "vendor_hash"]
    assert summary["project_link"]["libraries"][0]["name"] == "libgreet.so.1"

    assert bn.cli.main(["project", "link", "-t", "usr/bin/app", "--verbose"]) == 0
    out = capsys.readouterr().out
    assert "123:2:7" not in out
    assert "project link: verified" in out
    assert "scope: libgreet.so.1, libc.so" in out
    assert "linked 3  relinked 0  rebound 0  unresolved 2" in out


# --- project load --no-link ------------------------------------------------------


def test_project_load_no_link_and_linked_line(fake_transport, monkeypatch, capsys):
    _one_instance(monkeypatch)
    base = {"loaded": True, "path": "/p/fw.bnpr/data/ab/cd", "targets": [],
            "project_file_id": FILE_ID_A, "project_path": "/usr/bin/app",
            "substituted_from": None}
    calls = fake_transport({"project_load": {"ok": True, "result": {
        **base, "link": {"status": "verified", "linked": 7, "relinked": 0,
                         "unresolved": [{"symbol": "_ITM_registerTMCloneTable",
                                         "reason": "not exported by any linked library"}]}}}})

    assert bn.cli.main(["project", "load", "usr/bin/app"]) == 0
    assert "linked: 7 (1 unresolved)" in capsys.readouterr().out

    no_link_calls = fake_transport({
        "project_load": {"ok": True, "result": {**base, "link": None}}})
    assert bn.cli.main(["project", "load", "usr/bin/app", "--no-link"]) == 0
    assert "linked:" not in capsys.readouterr().out

    assert calls[0]["params"]["link"] is True
    assert no_link_calls[0]["params"]["link"] is False


@pytest.mark.parametrize("fmt", ["text", "json", "ndjson"])
@pytest.mark.parametrize("spill", [False, True])
def test_project_load_artifact_discloses_auto_link_failure(
    fake_transport, monkeypatch, capsys, tmp_path, fmt, spill
):
    _one_instance(monkeypatch)
    result = {
        "loaded": True, "path": "/p/fw.bnpr/data/ab/cd", "targets": [],
        "project_file_id": FILE_ID_A, "project_path": "/usr/bin/app",
        "link": {"status": "verification_failed"},
    }
    fake_transport({"project_load": {"ok": True, "result": result}})
    monkeypatch.setenv("BN_SPILL_TOKENS", "1")
    argv = ["project", "load", "usr/bin/app", "--format", fmt]
    if not spill:
        argv.extend(["--out", str(tmp_path / "load")])
    assert bn.cli.main(argv) == 3
    stdout = capsys.readouterr().out
    if fmt == "text":
        fields = dict(line.split(": ", 1) for line in stdout.splitlines() if ": " in line)
        assert fields["result_ok"] == "false" and fields["spilled"] == str(spill).lower()
        assert "auto-link FAILED: verification_failed" in Path(fields["path"]).read_text()
    else:
        envelope = json.loads(stdout)
        assert envelope["result_ok"] is False and envelope["spilled"] is spill
        assert json.loads(Path(envelope["artifact_path"]).read_text()) == result


@pytest.mark.parametrize("fmt", ["text", "json", "ndjson"])
@pytest.mark.parametrize("link,expected,result_ok", [
    ({"status": "verified", "success": True}, "auto-link: verified", True),
    ({"status": "verification_failed"}, "auto-link FAILED: verification_failed", False),
    ({"success": False}, "auto-link FAILED: <unknown>", False),
])
def test_project_load_unwritable_out_keeps_target_and_link_outcome(
    fake_transport, monkeypatch, capsys, tmp_path, fmt, link, expected, result_ok
):
    _one_instance(monkeypatch)
    result = {
        "loaded": True, "project_file_id": FILE_ID_A, "project_path": "/usr/bin/app.bndb",
        "target": {"selector": "app.bndb", "target_id": "loaded-target"},
        "targets": [{"selector": "unrelated-target"}],
        "link": {**link, "unresolved": [{"symbol": "unrelated-import"}]},
    }
    calls = fake_transport({"project_load": {"ok": True, "result": result, "instance": "lab-full"}})
    assert bn.cli.main(["project", "load", "usr/bin/app", "--out", str(tmp_path),
                        "--format", fmt]) == 2
    assert [call["op"] for call in calls] == ["project_load"]
    captured = capsys.readouterr()
    assert "Failed to write --out file" in captured.err
    assert "target loaded: app.bndb" in captured.err and expected in captured.err
    assert "unrelated-" not in captured.out + captured.err
    if fmt == "text":
        assert not captured.out
    else:
        error = json.loads(captured.out)
        assert error["ok"] is False
        observed = error["observed"]
        assert observed["request_sent"] is True and observed["written"] is False
        assert observed["loaded"] is True and observed["result_ok"] is result_ok
        assert observed["target"] == "app.bndb" and observed["target_id"] == "loaded-target"
        assert observed["instance"] == "lab-full" and observed["link"] == link


def test_project_load_unwritable_out_does_not_claim_reload_or_link(
    fake_transport, monkeypatch, capsys, tmp_path
):
    _one_instance(monkeypatch)
    fake_transport({"project_load": {"ok": True, "result": {
        "loaded": False, "already_open": True, "project_path": "/usr/bin/app",
    }}})
    assert bn.cli.main(["project", "load", "app", "--out", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "target already open: /usr/bin/app" in err and "auto-link: not reported" in err


@pytest.mark.parametrize("status", sorted(FAILED_MUTATION_STATUSES))
@pytest.mark.parametrize("output_format", ["text", "json", "ndjson"])
@pytest.mark.parametrize("declare_success", [False, True])
def test_project_load_auto_link_failure_keeps_target_and_exits_three(
        fake_transport, monkeypatch, capsys, status, output_format, declare_success):
    _one_instance(monkeypatch)
    target = {"selector": "usr/bin/app", "target_id": "loaded-target"}
    result = {
        "loaded": True, "path": "/p/fw.bnpr/data/ab/cd", "targets": [target],
        "target": target, "project_file_id": FILE_ID_A,
        "project_path": "/usr/bin/app", "substituted_from": None,
        "link": {"status": status,
                 "notes": ["synthetic provider binding failed"]},
        "notes": ["import linking failed"],
    }
    if declare_success:
        result["link"]["success"] = False
    calls = fake_transport({"project_load": {"ok": True, "result": result}})
    assert bn.cli.main([
        "project", "load", "usr/bin/app", "--format", output_format,
    ]) == 3
    captured = capsys.readouterr()
    assert len(calls) == 1 and calls[0]["params"]["link"] is True
    if output_format == "text":
        assert "loaded" in captured.out
        assert "usr/bin/app" in captured.out
        assert f"auto-link FAILED: {status}" in captured.out
        assert "synthetic provider binding failed" in captured.out
        # #1073 item 3: a failed link carries no counters; `?` would claim an
        # unreadable count where there is no count to read.
        assert "linked: ?" not in captured.out
        assert "linked: n/a (link failed)" in captured.out
    else:
        assert json.loads(captured.out) == result


@pytest.mark.parametrize("link", [
    {"success": False},                                   # no status at all
    {"success": 0},                                       # numeric wire flag
    {"success": False, "status": "verified"},             # a non-failing status
])
def test_project_load_success_false_alone_is_a_failed_link_1073(
        fake_transport, monkeypatch, capsys, link):
    _one_instance(monkeypatch)
    fake_transport({"project_load": {"ok": True, "result": {
        "loaded": True, "path": "/p/fw.bnpr/data/ab/cd", "targets": [],
        "project_file_id": FILE_ID_A, "project_path": "/usr/bin/app", "link": link}}})

    assert bn.cli.main(["project", "load", "usr/bin/app"]) == 3
    out = capsys.readouterr().out
    assert "linked: n/a (link failed)" in out and "auto-link FAILED" in out


def test_project_load_failed_link_with_counters_keeps_them_1073(
        fake_transport, monkeypatch, capsys):
    """#1073 review: the linker's own failure return (a readback mismatch)
    DOES carry counters, and its note talks about them; only a failure with
    no counters at all has nothing to state."""
    _one_instance(monkeypatch)
    fake_transport({"project_load": {"ok": True, "result": {
        "loaded": True, "path": "/p/fw.bnpr/data/ab/cd", "targets": [],
        "project_file_id": FILE_ID_A, "project_path": "/usr/bin/app",
        "link": {"status": "verification_failed", "success": False, "linked": 12,
                 "unresolved": [{"symbol": "a", "reason": "r"}],
                 "notes": ["link counters describe the planned changes, not verified "
                           "completed writes"]}}}})

    assert bn.cli.main(["project", "load", "usr/bin/app"]) == 3
    out = capsys.readouterr().out
    assert "linked: 12 (1 unresolved)" in out and "linked: n/a" not in out
    assert "auto-link FAILED: verification_failed" in out
    assert "link counters describe the planned changes" in out


def test_project_init_text_keeps_the_planner_note_when_no_sync_is_rendered_1073(
        fake_transport, monkeypatch, tmp_path, capsys):
    """#1073 review: the plan carried the NUL note but the text renderer read
    `notes` only on a dry run, so `init --no-libs` (and a failed sync) dropped
    it while `--format json` showed it."""
    import bn.commands.project
    from test_rootfs_layout import _linux_rootfs, _touch
    root = _linux_rootfs(tmp_path)
    _touch(root, "etc/ld.so.conf", b"/lib\0evil\n/usr/lib\n")
    _patch_projects_dir(monkeypatch, tmp_path)
    _one_instance(monkeypatch)
    project_path = str(root.resolve()) + ".bnpr"
    fake_transport({
        "project_create": {"ok": True, "result": _project_info(project_path, created=True),
                           "instance": "bridge-a"},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
        "project_sync_libs": {"ok": False, "error": "unused"},
    })

    assert bn.cli.main(["project", "init", str(root), "--no-libs"]) == 0
    out = capsys.readouterr().out
    assert "libraries: not synced (--no-libs)" in out
    assert "note: skipped loader path containing NUL" in out

    from bn.formatters import _render_project_init_text
    failed = _render_project_init_text({
        "root": "/fw", "platform": "linux", "markers": [], "project_path": "/fw.bnpr",
        "dry_run": False, "created": True, "sync": None,
        "sync_error": "disk full", "notes": ["skipped loader path containing NUL"],
        "lookup_paths": []})
    assert "libraries: sync FAILED -- disk full" in failed
    assert "note: skipped loader path containing NUL" in failed


def test_project_load_successful_link_without_counters_still_says_unknown_1073(
        fake_transport, monkeypatch, capsys):
    """The `?` stays for a SUCCESSFUL link that genuinely lacks counters: that
    is an unreadable count, which the renderer discloses rather than fabricates."""
    _one_instance(monkeypatch)
    fake_transport({"project_load": {"ok": True, "result": {
        "loaded": True, "path": "/p/fw.bnpr/data/ab/cd", "targets": [],
        "project_file_id": FILE_ID_A, "project_path": "/usr/bin/app",
        "link": {"status": "verified", "success": True, "linked": "many"}}}})

    assert bn.cli.main(["project", "load", "usr/bin/app"]) == 0
    out = capsys.readouterr().out
    assert "linked: ? (? unresolved)" in out and "auto-link FAILED" not in out
    assert "! malformed linked field" in out


def test_project_init_dry_run_surfaces_nul_loader_diagnostics_like_sync_1073(
        monkeypatch, tmp_path, capsys):
    """#1073 item 4: the init planner ran discovery without a budget context,
    so `_invalid_path`'s `skipped loader path containing NUL` note had nowhere
    to go and the dry run reported `notes: []` for a root the sync flags."""
    import bn.commands.project
    from bn import rootfs_layout as rl
    from test_rootfs_layout import _linux_rootfs, _touch
    root = _linux_rootfs(tmp_path)
    _touch(root, "etc/ld.so.conf", b"/lib\0evil\n/usr/lib\n")
    _patch_projects_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda *a, **k: pytest.fail("dry-run must not send"))

    assert bn.cli.main(["project", "init", str(root), "--dry-run", "--format", "json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["notes"].count("skipped loader path containing NUL") == 1
    assert plan["candidate_libraries"] == 1  # the valid entries (and defaults) are still scanned

    # The sync's own discovery (a shared budget) reports the same note, once.
    with rl.discovery_budget(rl.DiscoveryBudget()) as budget:
        rl.scan_libraries(str(root), rl.lookup_paths(str(root), "linux"))
    assert budget.notes == ["skipped loader path containing NUL"]


@pytest.mark.parametrize("link,no_link", [
    (None, False),
    (None, True),
    ({"status": "noop", "success": True}, False),
    ({"status": "verified", "success": True}, False),
])
def test_project_load_no_link_skipped_and_successful_link_exit_zero(
        fake_transport, monkeypatch, capsys, link, no_link):
    _one_instance(monkeypatch)
    result = {
        "loaded": True, "path": "/p/fw.bnpr/data/ab/cd",
        "project_file_id": FILE_ID_A, "project_path": "/usr/bin/app",
        "targets": [{"selector": "usr/bin/app"}], "link": link,
    }
    calls = fake_transport({"project_load": {"ok": True, "result": result}})
    argv = ["project", "load", "usr/bin/app", "--format", "json"]
    if no_link:
        argv.append("--no-link")
    assert bn.cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert calls[0]["params"]["link"] is not no_link


@pytest.mark.parametrize("result", [
    [], {"loaded": True, "link": []},
    {"link": {"status": []}}, {"link": {"status": {}}},
    {"link": {"success": "false"}},
])
@pytest.mark.parametrize("output_format", ["text", "json"])
def test_project_load_malformed_reply_exits_two(
        fake_transport, monkeypatch, capsys, result, output_format):
    _one_instance(monkeypatch)
    fake_transport({"project_load": {"ok": True, "result": result}})
    assert bn.cli.main(["project", "load", "usr/bin/app", "--format", output_format]) == 2
    captured = capsys.readouterr()
    assert "malformed project_load result" in captured.err
    if output_format == "json":
        assert "malformed project_load result" in json.loads(captured.out)["error"]


@pytest.mark.parametrize("status", [None, "invalid_request", "internal_error"])
def test_project_load_refusal_still_exits_two(monkeypatch, capsys, status):
    _one_instance(monkeypatch)

    def refuse(op, **kwargs):
        assert op == "project_load"
        raise BridgeError("synthetic project file unavailable", status=status)

    monkeypatch.setattr(bn.cli, "send_request", refuse)
    assert bn.cli.main(["project", "load", "missing", "--format", "json"]) == 2
    captured = capsys.readouterr()
    assert "synthetic project file unavailable" in captured.err
    assert json.loads(captured.out)["error"] == "synthetic project file unavailable"


@pytest.mark.parametrize("explicit", [False, True])
def test_project_init_multiple_bridges_need_explicit_instance(
    fake_transport, monkeypatch, tmp_path, capsys, explicit
):
    import bn.commands.project
    root = _rootfs(tmp_path)
    _patch_layout(monkeypatch, root)
    _patch_projects_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [
        _instance("one", 11), _instance("two", 22)])
    before = bn.cli.session_state.update(instance_id="one", target="app")
    calls = fake_transport({
        "project_create": {"ok": True, "result": _project_info(root + ".bnpr", created=True),
                           "instance": "fresh"},
        "associate_project_roots": {"ok": True, "result": {"associated": []}},
    })
    argv = ["project", "init", root, "--no-libs"]
    if explicit:
        argv.extend(["--instance-id", "fresh"])

    assert bn.cli.main(argv) == (0 if explicit else 2)

    if explicit:
        assert calls[0]["instance_id"] == "fresh"
        assert calls[0]["spawn_missing_named"] is True
        state = bn.cli.session_state.read()
        assert state["instance_id"] == "fresh"
        assert "target" not in state
    else:
        assert calls == []
        assert bn.cli.session_state.read() == before
        assert "bn project init refuses ambient instance routing" in capsys.readouterr().err


@pytest.mark.parametrize("options", [[], ["--verbose"], ["--format", "json"]])
@pytest.mark.parametrize("counter", ["linked", "relinked", "rebound", "already_linked", "unresolved"])
def test_project_link_unreadable_counts_fail_safe_in_every_output_mode(
    fake_transport, monkeypatch, capsys, options, counter
):
    _one_instance(monkeypatch)
    result = _link_result()
    result[counter] = {"unreadable": True}
    fake_transport({"project_link": {"ok": True, "result": result}})

    assert bn.cli.main(["project", "link", "-t", "usr/bin/app", *options]) == 4


@pytest.mark.parametrize("options", [[], ["--verbose"], ["--summary", "--format", "json"]])
def test_project_link_rebind_only_reports_dirty_changes(fake_transport, monkeypatch, capsys, options):
    _one_instance(monkeypatch)
    fake_transport({"project_link": {"ok": True, "result": _link_result(
        linked=0, rebound=1, already_linked=0, unresolved=[])}})
    assert bn.cli.main(["project", "link", "-t", "usr/bin/app", *options]) == 0
    out = capsys.readouterr().out
    if "--format" in options:
        summary = json.loads(out)
        assert summary["changed_count"] == summary["op_count"] == 1
        assert summary["dirty_after"] is True
        assert summary["project_link"]["rebound"] == 1
    else:
        assert "rebound 1" in out
        if "--verbose" not in options:
            assert "changed=1" in out and "dirty_after=True" in out


@pytest.mark.parametrize("options", [[], ["--verbose"], ["--summary", "--format", "json"]])
def test_project_link_internal_error_preserves_bridge_notes(fake_transport, monkeypatch, capsys, options):
    _one_instance(monkeypatch)
    fake_transport({"project_link": {"ok": True, "result": _link_result(
        "internal_error", notes=["provider assignment raised before readback"])}})
    assert bn.cli.main(["project", "link", "-t", "usr/bin/app", *options]) == 3
    out = capsys.readouterr().out
    assert "provider assignment raised before readback" in out
    assert "unknown status" not in out


# The real handlers behind the CLI, for refusals that must reach the terminal as
# the bridge's own text and not as an `internal error:` (#1071).
world = test_project_rootfs.world


@pytest.mark.parametrize("document,expected", [
    ({"version": 1, "platform": "linux", "libs": ["bad"]},
     "rootfs metadata key 'libs' must be an object, got list"),
    ({"version": 999, "platform": "linux", "libs": {}},
     "this project's rootfs metadata is version 999; this bn understands version 1"),
])
def test_project_libs_on_bad_metadata_is_exit_2_without_internal_error_1071(
    world, monkeypatch, capsys, document, expected,
):
    """#1071: `{"libs": ["bad"]}` surfaced as `internal error: AttributeError`
    (exit 2) and `version: 999` as a clean exit 0 over an empty inventory."""
    w = world
    w.project.metadata["bn.rootfs"] = json.dumps(document)
    _one_instance(monkeypatch)
    bridge_shared = sys.modules[w.ops.__package__ + "._shared"]

    def send(op, *, params=None, target=None, timeout=None, default_timeout=None,
             connect_retries=4, instance_id=None, spawn_missing_named=False,
             resolved=False, idle_probe=False):
        assert op == "project_libs"
        try:
            return {"ok": True, "result": w.ops.project_libs(w.instance)}
        except Exception as exc:  # the dispatcher's `ok: false` envelope
            raise BridgeError(bridge_shared._serialize_error(exc)) from exc

    monkeypatch.setattr(bn.cli, "send_request", send)

    assert bn.cli.main(["project", "libs", "--format", "json"]) == 2

    captured = capsys.readouterr()
    assert expected in captured.err
    assert "internal error" not in captured.err and "AttributeError" not in captured.err
    # `--format json` also carries the refusal as the `ok: false` envelope.
    envelope = json.loads(captured.out)
    assert envelope["ok"] is False and expected in envelope["error"]
    assert "internal error" not in envelope["error"]
