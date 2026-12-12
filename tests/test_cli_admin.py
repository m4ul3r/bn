from __future__ import annotations

import inspect
import json
import os
import types

import bn.cli
import pytest

from _cli_helpers import *  # noqa: F401,F403


def _install_disk_snapshot(root):
    """Capture content and metadata without following destination symlinks."""
    snapshot = {}

    def visit(path):
        stat = path.lstat()
        state = (stat.st_mode, stat.st_ino, stat.st_mtime_ns)
        if path.is_symlink():
            state += (os.readlink(path),)
        elif path.is_dir():
            try:
                children = list(path.iterdir())
            except OSError as exc:
                state += (type(exc).__name__,)
            else:
                for child in children:
                    visit(child)
        else:
            try:
                state += (path.read_bytes(),)
            except OSError as exc:
                state += (type(exc).__name__,)
        snapshot[str(path.relative_to(root))] = state

    visit(root)
    return snapshot


@pytest.fixture(autouse=True)
def _isolate_omp_skill_destination(monkeypatch, tmp_path):
    # A throwaway HOME, with the variables that override it cleared, so no
    # install test can reach the real skill or plugin roots through a default
    # that was not monkeypatched (#1004 review).
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for var in ("CLAUDE_HOME", "CODEX_HOME", "BN_PLUGIN_DIR", "PI_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    config_root = tmp_path / "absent-omp-config"
    agent_dir = config_root / "agent"
    monkeypatch.setattr(bn.cli, "omp_config_root", lambda: config_root, raising=False)
    monkeypatch.setattr(bn.cli, "omp_agent_dir", lambda: agent_dir, raising=False)
    monkeypatch.setattr(
        bn.cli, "omp_skills_dir", lambda: agent_dir / "skills", raising=False
    )
    original_main = bn.cli.main

    def checked_main(argv=None):
        install = argv is not None and any(
            argv[i:i + 2] in (
                ["plugin", "install"], ["skill", "install"],
                ["plugin", "uninstall"], ["skill", "uninstall"],
            )
            for i in range(len(argv) - 1)
        )
        before = _install_disk_snapshot(tmp_path) if install else None
        rc = original_main(argv)
        if install and rc == 2:
            assert _install_disk_snapshot(tmp_path) == before, "refusal changed the disk"
        return rc

    monkeypatch.setattr(bn.cli, "main", checked_main)


def test_skills_source_dir_prefers_repo_then_falls_back_to_prefix(monkeypatch, tmp_path):
    # #83: editable checkout uses repo skills/; a wheel install (no repo skills/)
    # falls back to the install prefix where the data files land.
    import sys as _sys

    import bn.paths as paths

    (tmp_path / "skills").mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    assert paths.skills_source_dir() == tmp_path / "skills"

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: empty)  # no skills/ here
    assert paths.skills_source_dir() == paths.Path(_sys.prefix)


def test_plugin_source_dir_prefers_repo_then_falls_back_to_installed_module(monkeypatch, tmp_path):
    # #83/#406: editable checkout uses repo src/<name>; a wheel install resolves
    # the bridge packaged into site-packages via find_spec.
    import bn.paths as paths

    repo_plugin = tmp_path / "src" / paths.PLUGIN_NAME
    repo_plugin.mkdir(parents=True)
    monkeypatch.setattr(paths, "repo_root", lambda: tmp_path)
    assert paths.plugin_source_dir() == repo_plugin

    empty = tmp_path / "empty"
    empty.mkdir()
    installed = tmp_path / "site" / paths.PLUGIN_NAME
    installed.mkdir(parents=True)
    fake_spec = types.SimpleNamespace(origin=str(installed / "__init__.py"))
    monkeypatch.setattr(paths, "repo_root", lambda: empty)
    monkeypatch.setattr(paths.importlib.util, "find_spec", lambda name: fake_spec)
    assert paths.plugin_source_dir() == installed


def test_plugin_install_copy_mode(tmp_path):
    destination = tmp_path / "plugin-copy"
    rc = bn.cli.main(
        [
            "plugin",
            "install",
            "--mode",
            "copy",
            "--dest",
            str(destination),
        ]
    )
    assert rc == 0
    assert (destination / "bridge.py").exists()


def test_plugin_install_accepts_its_own_install_and_names_a_stale_one(tmp_path, capsys):
    # #1002: a link already pointing at this source is not an error; a link
    # into another tree is refused with what it points at and --force named.
    destination = tmp_path / "bn_agent_bridge"
    destination.symlink_to(bn.cli.plugin_source_dir())

    assert bn.cli.main(
        ["plugin", "install", "--dest", str(destination), "--format", "json"]
    ) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["installed"] is False
    assert result["note"].startswith("already installed: symlink to ")

    destination.unlink()
    destination.symlink_to(tmp_path / "old-checkout")
    assert bn.cli.main(["plugin", "install", "--dest", str(destination)]) == 2
    err = capsys.readouterr().err
    assert f"dangling symlink to {tmp_path / 'old-checkout'}" in err
    assert "--force" in err
    assert os.readlink(destination) == str(tmp_path / "old-checkout")


def test_plugin_install_refusal_prints_the_force_rerun_template_1058(tmp_path, capsys):
    """#1058 item 10: a refused `plugin install` that `--force` would accept
    prints the same rerun template a refused `skill install` prints, through
    the same helper: the refused arguments plus `--force`, no program name."""
    destination = tmp_path / "bn_agent_bridge"
    destination.symlink_to(tmp_path / "old-checkout")

    assert bn.cli.main(["plugin", "install", "--mode", "copy", "--dest", str(destination)]) == 2
    err = capsys.readouterr().err
    assert "--force preflight accepts this destination" in err
    assert ("rerun with the same bn invocation you just used, adding --force: "
            f"bn plugin install --dest {destination} --mode copy --force") in err
    assert os.readlink(destination) == str(tmp_path / "old-checkout")

    # A refusal --force would NOT change prints no template to a dead end.
    destination.unlink()
    destination.write_text("not a directory")
    assert bn.cli.main(["plugin", "install", "--dest", str(destination)]) == 2
    err = capsys.readouterr().err
    assert "--force preflight refuses" in err
    assert "rerun with the same bn invocation" not in err


def test_unforced_successful_skill_install_prints_no_force_preflight_1058(tmp_path, capsys):
    """#1058 item 10: a successful unforced install ended with `--force
    preflight: ready. Checked without writes` -- a dry-run verdict about a run
    that had just written. That line belongs only to a run `--force` would
    change."""
    destination = tmp_path / "skills"
    assert bn.cli.main(["skill", "install", "--dest", str(destination)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Installed skills (symlink):")
    assert "--force preflight:" not in out
    assert "rerun with the same bn invocation" not in out

    # The same destination again is a no-op, and still no preflight talk.
    assert bn.cli.main(["skill", "install", "--dest", str(destination)]) == 0
    out = capsys.readouterr().out
    assert "Already up to date:" in out and "--force preflight:" not in out

    # A refusal --force WOULD fix (a link into another checkout) keeps the
    # `ready` verdict and prints the rerun template.
    (destination / "bn").unlink()
    (destination / "bn").symlink_to(tmp_path / "old-checkout" / "bn")
    assert bn.cli.main(["skill", "install", "--dest", str(destination)]) == 2
    err = capsys.readouterr().err
    assert "--force preflight: ready." in err
    assert ("rerun with the same bn invocation you just used, adding --force: "
            f"bn skill install --dest {destination} --force") in err

    # A refusal --force would NOT fix (an unmarked directory with local edits)
    # says so, and prints no template to a dead end.
    (destination / "bn").unlink()
    (destination / "bn").mkdir()
    (destination / "bn" / "SKILL.md").write_text("local edits")
    assert bn.cli.main(["skill", "install", "--dest", str(destination)]) == 2
    err = capsys.readouterr().err
    assert "--force preflight: refused; fix every blocker first." in err
    assert "rerun with the same bn invocation" not in err


def test_skill_install_copy_mode(tmp_path):
    destination = tmp_path / "skill-copy"
    rc = bn.cli.main(
        [
            "skill",
            "install",
            "--mode",
            "copy",
            "--dest",
            str(destination),
        ]
    )
    assert rc == 0
    assert (destination / "bn" / "SKILL.md").exists()
    assert (destination / "bn" / "agents" / "openai.yaml").exists()
    assert not (destination / "bn-re").exists() and not (destination / "bn-re").is_symlink()
    assert not (destination / "bn-vr").exists() and not (destination / "bn-vr").is_symlink()
    assert (destination / "bn" / "SKILL.md").exists()
    assert not (destination / "bn-projects").exists()


@pytest.fixture
def bundled_project_skills(tmp_path, monkeypatch):
    root = tmp_path / "bundled-skills"
    for name in ("bn", "bn-re", "bn-vr", "bn-projects"):
        source = root / name
        source.mkdir(parents=True)
        (source / "SKILL.md").write_text(f"---\nname: {name}\n---\n")
    monkeypatch.setattr(bn.cli, "skills_source_dir", lambda: root)
    return root


@pytest.mark.parametrize("mode", ["symlink", "copy"])
@pytest.mark.parametrize("selection", [None, "projects"])
@pytest.mark.parametrize("explicit_dest", [False, True])
def test_skill_install_projects_are_explicitly_selected(
    tmp_path, monkeypatch, capsys, bundled_project_skills, mode, selection, explicit_dest
):
    destination = tmp_path / "installed"
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: destination)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: tmp_path / "absent-codex")
    argv = ["skill", "install"]
    if selection is not None:
        argv.append(selection)
    argv.extend(["--mode", mode, "--format", "json"])
    if explicit_dest:
        argv.extend(["--dest", str(destination)])

    assert bn.cli.main(argv) == 0

    result = json.loads(capsys.readouterr().out)
    expected = {"bn-projects"} if selection else {"bn", "bn-re", "bn-vr"}
    assert {entry.name for entry in destination.iterdir()} == expected
    assert {row["skill"] for row in result["skills"]} == expected
    assert result["installed"] is True
    assert result["mode"] == mode
    assert set(result["installed_destinations"]) == {
        str(destination / name) for name in expected
    }
    assert {row["destination"] for row in result["force_plan"]} == {
        str(destination / name) for name in expected
    }
    for name in expected:
        entry = destination / name
        assert entry.is_symlink() == (mode == "symlink")
        assert (entry / "SKILL.md").read_bytes() == (
            bundled_project_skills / name / "SKILL.md"
        ).read_bytes()


def test_skill_install_rejects_an_unknown_selection(tmp_path, capsys):
    destination = tmp_path / "installed"

    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["skill", "install", "unknown", "--dest", str(destination)])

    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert not destination.exists()


_ALL_BUNDLED = ("bn", "bn-re", "bn-vr", "bn-projects")


def test_skill_uninstall_removes_every_bn_skill(tmp_path, capsys, bundled_project_skills):
    destination = tmp_path / "installed"
    assert bn.cli.main(["skill", "install", "--dest", str(destination)]) == 0
    assert bn.cli.main(["skill", "install", "projects", "--dest", str(destination)]) == 0
    capsys.readouterr()

    assert bn.cli.main(["skill", "uninstall", "--dest", str(destination)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Removed skills:\n")
    assert all(not (destination / name).exists() and not (destination / name).is_symlink()
               for name in _ALL_BUNDLED)
    # The checkout's sources were unlinked, never followed.
    assert all((bundled_project_skills / name / "SKILL.md").is_file() for name in _ALL_BUNDLED)

    assert bn.cli.main(["skill", "uninstall", "--dest", str(destination)]) == 0
    assert capsys.readouterr().out == "No installed bn skills found.\n"


def test_skill_uninstall_removes_marked_copies(tmp_path, capsys, bundled_project_skills):
    destination = tmp_path / "installed"
    assert bn.cli.main(
        ["skill", "install", "--mode", "copy", "--dest", str(destination)]
    ) == 0
    (destination / "bn" / "notes.md").write_text("local edit")
    capsys.readouterr()

    assert bn.cli.main(
        ["skill", "uninstall", "--dest", str(destination), "--format", "json"]
    ) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["removed"] is True
    assert set(result["removed_destinations"]) == {
        str(destination / name) for name in ("bn", "bn-re", "bn-vr")
    }
    assert result["absent_destinations"] == [str(destination / "bn-projects")]
    assert list(destination.iterdir()) == []


def test_skill_uninstall_refuses_an_unmarked_directory_and_changes_nothing(
    tmp_path, capsys, bundled_project_skills
):
    destination = tmp_path / "installed"
    assert bn.cli.main(["skill", "install", "--dest", str(destination)]) == 0
    (destination / "bn").unlink()
    (destination / "bn").mkdir()
    (destination / "bn" / "SKILL.md").write_text("somebody else's")
    capsys.readouterr()

    assert bn.cli.main(["skill", "uninstall", "--dest", str(destination)]) == 2
    err = capsys.readouterr().err
    assert "Skill uninstall refused; no destinations changed" in err
    assert str(destination / "bn") in err
    assert (destination / "bn" / "SKILL.md").read_text() == "somebody else's"
    assert (destination / "bn-re").is_symlink()


def test_skill_uninstall_removes_a_dangling_link(tmp_path, capsys, bundled_project_skills):
    destination = tmp_path / "installed"
    destination.mkdir()
    (destination / "bn").symlink_to(tmp_path / "old-checkout" / "bn")

    assert bn.cli.main(["skill", "uninstall", "--dest", str(destination)]) == 0
    assert capsys.readouterr().out == f"Removed skills:\n- {destination / 'bn'}\n"
    assert not (destination / "bn").is_symlink()


def test_skill_uninstall_projects_removes_only_projects(tmp_path, bundled_project_skills):
    destination = tmp_path / "installed"
    assert bn.cli.main(["skill", "install", "--dest", str(destination)]) == 0
    assert bn.cli.main(["skill", "install", "projects", "--dest", str(destination)]) == 0

    assert bn.cli.main(["skill", "uninstall", "projects", "--dest", str(destination)]) == 0
    assert {entry.name for entry in destination.iterdir()} == {
        "bn", "bn-re", "bn-vr"
    }


def test_skill_uninstall_checks_every_known_root(
    tmp_path, monkeypatch, capsys, bundled_project_skills
):
    # A root whose agent home is gone still has its leftover links removed.
    roots = [tmp_path / name for name in ("claude", "codex", "omp")]
    for root in roots:
        root.mkdir()
        (root / "bn").symlink_to(bundled_project_skills / "bn")
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: roots[0])
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: roots[1])
    monkeypatch.setattr(bn.cli, "omp_skills_dir", lambda: roots[2])
    monkeypatch.setattr(bn.cli, "codex_home", lambda: tmp_path / "absent-codex")

    assert bn.cli.main(["skill", "uninstall"]) == 0
    out = capsys.readouterr().out
    for root in roots:
        assert f"- {root / 'bn'}\n" in out
        assert list(root.iterdir()) == []


def test_plugin_uninstall(tmp_path, capsys):
    destination = tmp_path / "bn_agent_bridge"
    assert bn.cli.main(["plugin", "install", "--dest", str(destination)]) == 0
    capsys.readouterr()

    assert bn.cli.main(["plugin", "uninstall", "--dest", str(destination)]) == 0
    assert capsys.readouterr().out == f"Removed plugin: {destination}\n"
    assert not destination.is_symlink()
    assert (bn.cli.plugin_source_dir() / "bridge.py").is_file()

    assert bn.cli.main(["plugin", "uninstall", "--dest", str(destination)]) == 0
    assert capsys.readouterr().out == f"Plugin not installed: {destination}\n"

    destination.mkdir()
    (destination / "bridge.py").write_text("not ours")
    assert bn.cli.main(["plugin", "uninstall", "--dest", str(destination)]) == 2
    assert "Plugin uninstall refused" in capsys.readouterr().err
    assert (destination / "bridge.py").read_text() == "not ours"


def _refuse_as_root():
    if os.geteuid() == 0:
        from conftest import refuse_silent_skip
        refuse_silent_skip("root bypasses the read-only parent this case needs; run as a user")


def test_skill_uninstall_refuses_an_unremovable_root_before_removing_anything(
    tmp_path, monkeypatch, capsys, bundled_project_skills
):
    # Review of #1113: the parent of a planned removal was never checked, so a
    # read-only root failed mid-run after the writable root was already emptied.
    _refuse_as_root()
    writable, locked = tmp_path / "writable", tmp_path / "locked"
    for root in (writable, locked):
        root.mkdir()
        (root / "bn").symlink_to(bundled_project_skills / "bn")
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: writable)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: locked)
    locked.chmod(0o555)
    try:
        # The autouse guard asserts the whole disk is unchanged on exit 2.
        assert bn.cli.main(["skill", "uninstall"]) == 2
    finally:
        locked.chmod(0o755)
    err = capsys.readouterr().err
    assert "Skill uninstall refused; no destinations changed" in err
    assert f"- {locked / 'bn'}: {locked} is not writable" in err
    assert (writable / "bn").is_symlink()


def test_plugin_uninstall_refuses_a_copy_under_a_read_only_parent(tmp_path, capsys):
    # Review of #1113: rmtree emptied the marked copy, then failed to remove
    # the directory itself, leaving an empty plugin directory behind.
    _refuse_as_root()
    parent = tmp_path / "plugins"
    destination = parent / "bn_agent_bridge"
    assert bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination)]
    ) == 0
    capsys.readouterr()
    parent.chmod(0o555)
    try:
        assert bn.cli.main(["plugin", "uninstall", "--dest", str(destination)]) == 2
    finally:
        parent.chmod(0o755)
    err = capsys.readouterr().err
    assert "Plugin uninstall refused; nothing changed" in err
    assert (destination / "bridge.py").is_file()


@pytest.mark.parametrize("swap", ["gains_a_file", "replaced_by_another_directory", "vanishes"])
def test_skill_uninstall_revalidates_each_entry_before_removing_it(
    tmp_path, monkeypatch, bundled_project_skills, swap
):
    # Review of #1113: ownership was proved once, then the entry was removed
    # by path, so an approved empty directory that gained a user's file, or was
    # swapped for another directory, was rmtree'd anyway. Called directly: the
    # autouse disk guard would otherwise see this test's own mutation.
    from bn.commands import admin
    from bn.transport import BridgeError

    destination = tmp_path / "installed"
    destination.mkdir()
    (destination / "bn").symlink_to(bundled_project_skills / "bn")
    (destination / "bn-re").mkdir()
    original = admin._remove_planned

    def mutate_then_remove(source, dest, planned):
        if source.name == "bn-re":
            if swap == "replaced_by_another_directory":
                # Another empty directory: still removable by the ownership
                # rules, but not the entry that was judged (new inode).
                (destination / "bn-re-new").mkdir()
                (destination / "bn-re").rmdir()
                (destination / "bn-re-new").rename(destination / "bn-re")
            elif swap == "vanishes":
                (destination / "bn-re").rmdir()
            else:
                (destination / "bn-re" / "notes.md").write_text("user data")
        return original(source, dest, planned)

    monkeypatch.setattr(admin, "_remove_planned", mutate_then_remove)
    args = bn.cli.build_parser().parse_args(["skill", "uninstall", "--dest", str(destination)])
    with pytest.raises(BridgeError) as exc:
        admin._skill_uninstall(args)

    message = str(exc.value)
    assert message.startswith("Skill uninstall stopped: ")
    assert str(destination / "bn-re") in message
    assert message.endswith(f"Already removed:\n- {destination / 'bn'}")
    if swap == "gains_a_file":
        assert (destination / "bn-re" / "notes.md").read_text() == "user data"
    else:
        assert "it changed after it was checked" in message
    if swap != "vanishes":
        assert (destination / "bn-re").is_dir()


def test_skill_uninstall_never_reports_an_entry_it_could_not_remove(
    tmp_path, monkeypatch, bundled_project_skills
):
    # Re-review of #1113: a link swapped for a regular file after the final
    # check was silently skipped by the remover and reported as removed.
    from bn.commands import admin
    from bn.transport import BridgeError

    destination = tmp_path / "installed"
    destination.mkdir()
    (destination / "bn").symlink_to(bundled_project_skills / "bn")
    original = admin._remove_install_destination

    def swap_then_remove(path, *, verb):
        path.unlink()
        path.write_text("user file")
        return original(path, verb=verb)

    monkeypatch.setattr(admin, "_remove_install_destination", swap_then_remove)
    args = bn.cli.build_parser().parse_args(["skill", "uninstall", "--dest", str(destination)])
    with pytest.raises(BridgeError) as exc:
        admin._skill_uninstall(args)

    assert "something is still there after removal" in str(exc.value)
    assert str(exc.value).endswith("Already removed: none")
    assert (destination / "bn").read_text() == "user file"


def test_skill_uninstall_refuses_a_root_it_cannot_search(
    tmp_path, capsys, bundled_project_skills
):
    # Re-review of #1113: Path.exists() masks EACCES, so an unsearchable root
    # read as "nothing installed" and its links were reported absent.
    _refuse_as_root()
    destination = tmp_path / "installed"
    destination.mkdir()
    (destination / "bn").symlink_to(bundled_project_skills / "bn")
    destination.chmod(0)
    try:
        assert bn.cli.main(["skill", "uninstall", "--dest", str(destination)]) == 2
    finally:
        destination.chmod(0o755)
    assert f"- {destination / 'bn'}: it could not be inspected" in capsys.readouterr().err
    assert (destination / "bn").is_symlink()


def test_skill_uninstall_dedups_by_entry_identity(
    tmp_path, monkeypatch, capsys, bundled_project_skills
):
    # Re-review of #1113: two spellings of one entry that `_install_path`
    # cannot unify (a bind mount; simulated by not resolving the parent) were
    # planned twice, and the second removal stopped as "changed". Hard links
    # to one symlink in two directories are two entries and both go.
    from bn.commands import admin

    real, alias, other = tmp_path / "real", tmp_path / "alias", tmp_path / "other"
    real.mkdir()
    other.mkdir()
    alias.symlink_to(real)
    (real / "bn").symlink_to(bundled_project_skills / "bn")
    (real / "bn-re").symlink_to(bundled_project_skills / "bn-re")
    os.link(real / "bn-re", other / "bn-re", follow_symlinks=False)
    monkeypatch.setattr(admin, "_install_path", lambda dest: dest)
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: real)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: alias)
    monkeypatch.setattr(bn.cli, "omp_skills_dir", lambda: other)

    assert bn.cli.main(["skill", "uninstall", "--format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert sorted(result["removed_destinations"]) == sorted(
        [str(real / "bn"), str(real / "bn-re"), str(other / "bn-re")]
    )
    assert list(real.iterdir()) == [] and list(other.iterdir()) == []


def test_skill_uninstall_projects_with_a_linked_root_and_no_projects_source(
    tmp_path, monkeypatch, capsys, bundled_project_skills
):
    # Re-review of #1113: with the checkout no longer shipping bn-projects, a
    # root linked to the checkout named the source's own location, which the
    # path rules refused -- blocking cleanup of a stale link in another root.
    import shutil

    shutil.rmtree(bundled_project_skills / "bn-projects")
    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(bundled_project_skills)
    other = tmp_path / "other"
    other.mkdir()
    (other / "bn-projects").symlink_to(tmp_path / "old-checkout" / "bn-projects")
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: linked_root)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: other)

    assert bn.cli.main(["skill", "uninstall", "projects"]) == 0
    assert capsys.readouterr().out == f"Removed skills:\n- {other / 'bn-projects'}\n"
    assert not (other / "bn-projects").is_symlink()
    assert linked_root.is_symlink()


def test_skill_uninstall_leaves_a_root_linked_to_the_source_in_place(
    tmp_path, monkeypatch, capsys, bundled_project_skills
):
    # Review of #1113: install reports a skills root linked to the checkout's
    # own skills/ as already installed; uninstall refused the whole run on it,
    # blocking cleanup of the other roots. It is nothing to remove.
    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(bundled_project_skills)
    other = tmp_path / "other"
    other.mkdir()
    (other / "bn").symlink_to(bundled_project_skills / "bn")
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: linked_root)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: other)

    assert bn.cli.main(["skill", "uninstall"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"Removed skills:\n- {other / 'bn'}\n")
    assert "Left in place (the install source itself):\n" in out
    # The entry is judged through the resolved parent: the source's own path.
    assert f"- {bundled_project_skills / 'bn'}\n" in out
    assert not (other / "bn").is_symlink()
    assert all((bundled_project_skills / name / "SKILL.md").is_file() for name in _ALL_BUNDLED)
    assert linked_root.is_symlink()

    # Only the source-linked root left: nothing removed, and said so plainly.
    assert bn.cli.main(["skill", "uninstall"]) == 0
    assert capsys.readouterr().out.startswith(
        "Nothing removed.\nLeft in place (the install source itself):\n"
    )

    source = bn.cli.plugin_source_dir()
    assert bn.cli.main(["plugin", "uninstall", "--dest", str(source)]) == 0
    assert capsys.readouterr().out == (
        f"Plugin left in place: {source} is the install source itself.\n"
    )
    assert bn.cli.main(["plugin", "uninstall", "--dest", str(source), "--format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["removed"] is False and result["install_source"] is True
    assert (source / "bridge.py").is_file()


@pytest.mark.parametrize(
    "missing", ["root", "directory", "manifest", "manifest_is_directory"]
)
def test_skill_install_projects_requires_its_own_source(
    tmp_path, monkeypatch, capsys, missing
):
    root = tmp_path / "bundled-skills"
    if missing != "root":
        regular = root / "bn"
        regular.mkdir(parents=True)
        (regular / "SKILL.md").write_text("---\nname: bn\n---\n")
    project = root / "bn-projects"
    if missing in ("manifest", "manifest_is_directory"):
        project.mkdir()
    if missing == "manifest_is_directory":
        (project / "SKILL.md").mkdir()
    monkeypatch.setattr(bn.cli, "skills_source_dir", lambda: root)
    destination = tmp_path / "installed"

    assert bn.cli.main([
        "skill", "install", "projects", "--dest", str(destination),
    ]) == 2

    err = capsys.readouterr().err
    assert "Optional projects skill source is missing or invalid" in err
    assert str(project) in err
    assert "Traceback" not in err
    assert not destination.exists()


@pytest.mark.parametrize("fmt", ["text", "json"])
@pytest.mark.parametrize("explicit_dest", [False, True])
def test_skill_install_projects_force_rerun_preserves_selection(
    tmp_path, monkeypatch, capsys, bundled_project_skills, fmt, explicit_dest
):
    destination = tmp_path / "installed"
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: destination)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: tmp_path / "absent-codex")
    argv = ["skill", "install", "projects"]
    if explicit_dest:
        argv.extend(["--dest", str(destination)])
    assert bn.cli.main(argv) == 0
    capsys.readouterr()
    argv.extend(["--mode", "copy"])
    if fmt != "text":
        argv.extend(["--format", fmt])

    assert bn.cli.main(argv) == (2 if explicit_dest else 1)

    captured = capsys.readouterr()
    if fmt == "json":
        result = json.loads(captured.out)
        force_args = result["force_args"]
        assert result["installed"] is False
        assert [row["skill"] for row in result["skills"]] == ["bn-projects"]
    else:
        force_args = _printed_rerun(captured.err if explicit_dest else captured.out)[1:]
    assert force_args == argv + ["--force"]
    assert bn.cli.main(force_args) == 0
    assert {entry.name for entry in destination.iterdir()} == {"bn-projects"}
    installed = destination / "bn-projects"
    assert not installed.is_symlink()
    assert (installed / "SKILL.md").read_bytes() == (
        bundled_project_skills / "bn-projects" / "SKILL.md"
    ).read_bytes()


def test_skill_install_copy_omits_python_bytecode(tmp_path, monkeypatch):
    source_root = tmp_path / "bundled-skills"
    skill = source_root / "sample"
    cache = skill / "__pycache__"
    cache.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sample\n---\n")
    (skill / "adapter.py").write_text("VALUE = 1\n")
    (cache / "adapter.cpython-314.pyc").write_bytes(b"stale bytecode")
    (skill / "adapter.pyo").write_bytes(b"stale bytecode")
    destination = tmp_path / "installed"
    monkeypatch.setattr(bn.cli, "skills_source_dir", lambda: source_root)

    rc = bn.cli.main(
        ["skill", "install", "--mode", "copy", "--dest", str(destination)]
    )

    assert rc == 0
    assert (destination / "sample" / "adapter.py").exists()
    assert not (destination / "sample" / "__pycache__").exists()
    assert not (destination / "sample" / "adapter.pyo").exists()


def test_skill_install_defaults_to_claude_only_without_codex_home(tmp_path, monkeypatch):
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    codex_root = codex_home / "skills"
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: codex_root)

    rc = bn.cli.main(["skill", "install", "--mode", "copy"])

    assert rc == 0
    assert (claude_root / "bn" / "SKILL.md").exists()
    assert not codex_root.exists()


def test_skill_install_defaults_to_claude_and_codex_when_codex_home_exists(tmp_path, monkeypatch):
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    codex_root = codex_home / "skills"
    codex_home.mkdir()
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: codex_root)

    rc = bn.cli.main(["skill", "install", "--mode", "copy"])

    assert rc == 0
    assert (claude_root / "bn" / "SKILL.md").exists()
    assert (codex_root / "bn" / "SKILL.md").exists()


def test_skill_install_defaults_skip_up_to_date_destinations(tmp_path, monkeypatch):
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    codex_root = codex_home / "skills"
    codex_home.mkdir()
    claude_root.mkdir(parents=True)
    for name in ("bn",):
        (claude_root / name).symlink_to(bn.cli.skills_source_dir() / name)
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: codex_root)

    rc = bn.cli.main(["skill", "install"])  # symlink mode, as the seeded links

    assert rc == 0
    assert (codex_root / "bn" / "SKILL.md").exists()
    assert (claude_root / "bn").is_symlink()  # left as it was


def _one_skill_source(tmp_path, monkeypatch):
    source_root = tmp_path / "bundled-skills"
    skill = source_root / "sample"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sample\n---\n")
    monkeypatch.setattr(bn.cli, "skills_source_dir", lambda: source_root)
    claude_root = tmp_path / "claude" / "skills"
    claude_root.mkdir(parents=True)
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: tmp_path / "codex")
    return skill, claude_root / "sample"


def _seed_leftover(leftover, skill, dest, tmp_path):
    """Put a non-current install of `skill` at `dest`; return the old link target."""
    old_tree = tmp_path / "old-checkout" / "sample"
    if leftover in ("other_tree", "dangling", "unwritable_parent"):
        old_tree.mkdir(parents=True)
        dest.symlink_to(old_tree)
        if leftover != "other_tree":
            old_tree.rmdir()
        if leftover == "unwritable_parent":
            dest.parent.chmod(0o555)
        return old_tree
    if leftover == "foreign_dir":
        dest.mkdir()
        (dest / "notes.txt").write_text("mine")
    elif leftover == "empty_dir":
        dest.mkdir()
    elif leftover == "other_mode":
        dest.symlink_to(skill)  # a link, where copy mode is requested below
    elif leftover == "old_copy_with_removed_file":
        # An old copy install, then an upgrade removed `old.md` from the source.
        dest.mkdir()
        (dest / "SKILL.md").write_text((skill / "SKILL.md").read_text())
        (dest / "old.md").write_text("gone upstream")
    elif leftover == "read_only_old_copy":
        # A marked copy, out of date because the source gained a file.
        bn.cli.main(["skill", "install", "--mode", "copy"])
        (skill / "extra.md").write_text("new upstream")
        dest.chmod(0o555)
    elif leftover == "read_only_empty_dir":
        # Removing an empty directory needs only a writable parent: base
        # replaced it under --force, and so must this.
        dest.mkdir()
        dest.chmod(0o555)
    return None


_LEFTOVERS = {
    # leftover: (state, words in detail, exit code of the --force run after it)
    "other_tree": ("stale", "symlink to", 0),
    "dangling": ("stale", "dangling symlink", 0),
    "foreign_dir": ("existing", "does not match", 2),
    "empty_dir": ("existing", "empty directory", 0),
    "other_mode": ("other_mode", "not the requested copy", 0),
    "old_copy_with_removed_file": ("existing", "does not match", 2),
    "unwritable_parent": ("stale", "dangling symlink", 2),
    "read_only_old_copy": ("existing", "does not match", 2),
    "read_only_empty_dir": ("existing", "empty directory", 0),
}
_PERMISSION_LEFTOVERS = {"unwritable_parent", "read_only_old_copy", "read_only_empty_dir"}


@pytest.mark.parametrize("leftover", sorted(_LEFTOVERS))
def test_skill_install_reports_a_non_current_destination_and_fails(
    tmp_path, monkeypatch, capsys, leftover
):
    # #1002: a default destination holding anything but this install -- most
    # often a link into a previous checkout -- used to print "Skills already
    # installed." with exit 0 while nothing was updated. It is listed with
    # what it is, under one plain --force note, and the run exits 1. The
    # forced run that follows answers with exit 0 or a refusal, never a
    # traceback (read-only copy: rmtree used to crash).
    if leftover in _PERMISSION_LEFTOVERS and os.geteuid() == 0:
        from conftest import refuse_silent_skip
        refuse_silent_skip("root bypasses the permission this case denies; run as a user")
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    old_tree = _seed_leftover(leftover, skill, dest, tmp_path)
    state, detail_words, forced_rc = _LEFTOVERS[leftover]
    capsys.readouterr()
    try:
        rc = bn.cli.main(["skill", "install", "--mode", "copy", "--format", "json"])

        assert rc == 1
        result = json.loads(capsys.readouterr().out)
        [row] = result["not_updated_destinations"]
        assert row == {"destination": str(dest), "state": state, "detail": row["detail"]}
        assert result["force_ready"] is (forced_rc == 0)
        assert result["force_plan"][0]["allowed"] is (forced_rc == 0)
        assert detail_words in row["detail"]
        if old_tree is not None:
            assert os.readlink(dest) == str(old_tree)  # untouched without --force

        assert bn.cli.main(["skill", "install", "--mode", "copy"]) == 1
        text = capsys.readouterr().out
        assert "already installed" not in text
        assert str(dest) in text

        forced = bn.cli.main(["skill", "install", "--mode", "copy", "--force"])
        captured = capsys.readouterr()
        assert forced == forced_rc, captured
        assert "Traceback" not in captured.err
        if forced_rc == 0:
            assert (dest / "SKILL.md").read_text() == (skill / "SKILL.md").read_text()
        if leftover == "read_only_old_copy":
            assert "lacks write permission" in captured.err
            assert "never an unrelated path" not in captured.err
    finally:
        dest.parent.chmod(0o755)
        if dest.is_dir() and not dest.is_symlink():
            dest.chmod(0o755)


def test_a_refused_forced_skill_install_leaves_every_destination_alone(
    tmp_path, monkeypatch, capsys
):
    # A forced run is all-or-nothing: a foreign directory in one root refuses
    # the run before the stale link in the other is touched.
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    codex_home = tmp_path / "codex"
    (codex_home / "skills" / "sample").mkdir(parents=True)
    (codex_home / "skills" / "sample" / "notes.txt").write_text("mine")
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: codex_home / "skills")
    dest.symlink_to(tmp_path / "gone")

    assert bn.cli.main(["skill", "install", "--force"]) == 2
    assert os.readlink(dest) == str(tmp_path / "gone")
    assert (codex_home / "skills" / "sample" / "notes.txt").read_text() == "mine"


def test_install_maps_a_failing_rmtree_to_a_structured_error(tmp_path, monkeypatch, capsys):
    # A race or a filesystem error during the replace is a BridgeError (exit 2,
    # JSON refusal), not a traceback.
    destination = tmp_path / "bn_agent_bridge"
    assert bn.cli.main(["plugin", "install", "--mode", "copy", "--dest", str(destination)]) == 0
    capsys.readouterr()

    def failing_rmtree(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(bn.commands.admin.shutil, "rmtree", failing_rmtree)
    rc = bn.cli.main(
        ["plugin", "install", "--dest", str(destination), "--force", "--format", "json"]
    )

    assert rc == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"].startswith(f"Cannot replace {destination}:")
    assert "Traceback" not in captured.err


def test_install_with_dest_equal_to_the_source_is_a_no_op(tmp_path, monkeypatch, capsys):
    # Installing a source onto itself has nothing to do: it is reported as
    # already installed, with or without --force, and nothing is written.
    skill, _ = _one_skill_source(tmp_path, monkeypatch)
    plugin = tmp_path / "plugin-src"
    plugin.mkdir()
    (plugin / "bridge.py").write_text("print('bridge')\n")
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: plugin)
    skills = skill.parent

    for argv in (["skill", "install", "--dest", str(skills), "--mode", "copy", "--force"],
                 ["skill", "install", "--dest", str(skills)]):
        assert bn.cli.main(argv) == 0, argv
        assert capsys.readouterr().out.startswith("Skills already installed.\n")
    for extra in ([], ["--mode", "copy", "--force"]):
        assert bn.cli.main(
            ["plugin", "install", "--dest", str(plugin), "--format", "json", *extra]
        ) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["installed"] is False
        assert "is the install source" in result["note"]
    assert sorted(p.name for p in skills.iterdir()) == ["sample"]
    assert sorted(p.name for p in skill.iterdir()) == ["SKILL.md"]
    assert sorted(p.name for p in plugin.iterdir()) == ["bridge.py"]


def test_skill_install_into_its_own_source_is_already_installed(tmp_path, monkeypatch, capsys):
    # A skills root symlinked to the checkout's own skills/ holds the source
    # itself: base said "already installed" (exit 0), and so does this, with
    # or without --force.
    skill, _ = _one_skill_source(tmp_path, monkeypatch)
    root_link = tmp_path / "linked-root"
    root_link.symlink_to(skill.parent)
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: root_link)

    for argv in (["skill", "install"], ["skill", "install", "--mode", "copy"],
                 ["skill", "install", "--force"]):
        assert bn.cli.main(argv) == 0, argv
        out = capsys.readouterr().out
        assert out.startswith("Skills already installed.\n"), argv
    assert (skill / "SKILL.md").is_file()


def test_skill_install_dest_in_the_other_mode_names_a_force_that_converts(tmp_path, capsys):
    destination = tmp_path / "store"
    destination.mkdir()
    (destination / "bn").symlink_to(bn.cli.skills_source_dir() / "bn")

    rc = bn.cli.main(["skill", "install", "--mode", "copy", "--dest", str(destination)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "not the requested copy" in err
    assert bn.cli.main(
        ["skill", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    ) == 0
    assert not (destination / "bn").is_symlink()
    assert (destination / "bn" / "SKILL.md").is_file()


def test_plugin_install_symlink_over_a_copy_names_a_force_that_converts(tmp_path, capsys):
    destination = tmp_path / "bn_agent_bridge"
    assert bn.cli.main(["plugin", "install", "--mode", "copy", "--dest", str(destination)]) == 0
    capsys.readouterr()

    rc = bn.cli.main(["plugin", "install", "--dest", str(destination)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "not the requested symlink" in err
    assert bn.cli.main(["plugin", "install", "--dest", str(destination), "--force"]) == 0
    assert destination.is_symlink()


@pytest.mark.parametrize("mode", ["symlink", "copy"])
def test_skill_install_treats_a_current_install_as_up_to_date(
    tmp_path, monkeypatch, capsys, mode
):
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    assert bn.cli.main(["skill", "install", "--mode", mode]) == 0
    capsys.readouterr()

    rc = bn.cli.main(["skill", "install", "--mode", mode])

    assert rc == 0
    out = capsys.readouterr().out
    assert out.startswith("Skills already installed.\n")
    assert "- " + str(dest) in out
    if mode == "copy":
        # A copy that no longer matches the source is not current.
        (skill / "SKILL.md").write_text("---\nname: sample\nversion: 2\n---\n")
        assert bn.cli.main(["skill", "install", "--mode", mode]) == 1
        assert "does not match" in capsys.readouterr().out


@pytest.mark.parametrize("unreadable", ["a_first.py", "z_last.py"])
def test_install_reports_an_unreadable_copy_as_structured_output(
    tmp_path, monkeypatch, capsys, unreadable
):
    # Review of #1004: comparing a copy read every file, and a PermissionError
    # escaped `main` as a traceback with no JSON. It is a destination state.
    # Parametrized over which file is unreadable: whether --force replaces the
    # copy must not depend on where that file sorts (the ownership proof used
    # to raise on, or stop before, the unreadable file).
    if os.geteuid() == 0:
        from conftest import refuse_silent_skip
        refuse_silent_skip("root bypasses the mode-000 read this test needs; run as a user")
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    plugin = tmp_path / "plugin-src"
    plugin.mkdir()
    for name in ("a_first.py", "z_last.py"):
        (plugin / name).write_text(f"# {name}\n")
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: plugin)
    assert bn.cli.main(["skill", "install", "--mode", "copy"]) == 0
    (dest / "SKILL.md").chmod(0)
    plugin_dest = tmp_path / "plugin-copy"
    assert bn.cli.main(["plugin", "install", "--mode", "copy", "--dest", str(plugin_dest)]) == 0
    (plugin_dest / unreadable).chmod(0)
    capsys.readouterr()
    try:
        rc = bn.cli.main(["skill", "install", "--mode", "copy", "--format", "json"])
        assert rc == 1
        [row] = json.loads(capsys.readouterr().out)["not_updated_destinations"]
        assert "could not be read" in row["detail"]
        # Ownership comes from the marker, not the unreadable file.
        assert bn.cli.main(["skill", "install", "--mode", "copy", "--force"]) == 0
        assert (dest / "SKILL.md").read_text() == (skill / "SKILL.md").read_text()
        capsys.readouterr()

        rc = bn.cli.main(
            ["plugin", "install", "--mode", "copy", "--dest", str(plugin_dest),
             "--format", "json"]
        )
        assert rc == 2
        captured = capsys.readouterr()
        error = json.loads(captured.out)["error"]
        assert "could not be read" in error
        assert "Traceback" not in captured.err
        # A marked copy is replaceable regardless of which file is unreadable.
        assert bn.cli.main(
            ["plugin", "install", "--mode", "copy", "--dest", str(plugin_dest), "--force"]
        ) == 0
        assert (plugin_dest / unreadable).read_text() == f"# {unreadable}\n"
    finally:
        (dest / "SKILL.md").chmod(0o644)
        if (plugin_dest / unreadable).exists():
            (plugin_dest / unreadable).chmod(0o644)


def test_plugin_install_up_to_date_check_respects_the_requested_mode(tmp_path, capsys):
    # Review of #1004: `--mode copy` over a link to the source returned exit 0
    # with "mode":"copy" and copied nothing.
    destination = tmp_path / "bn_agent_bridge"
    destination.symlink_to(bn.cli.plugin_source_dir())

    rc = bn.cli.main(["plugin", "install", "--mode", "copy", "--dest", str(destination)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "not the requested copy" in err
    assert bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    ) == 0
    assert not destination.is_symlink() and (destination / "bridge.py").is_file()


def test_skill_install_default_output_is_text(tmp_path, monkeypatch, capsys):
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)

    rc = bn.cli.main(["skill", "install", "--mode", "copy"])

    assert rc == 0
    output = capsys.readouterr().out
    assert output.startswith("Installed skills (copy):\n")
    assert "- " + str(claude_root / "bn") in output
    assert '"installed"' not in output


def test_skill_install_json_output_remains_available(tmp_path, monkeypatch, capsys):
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)

    rc = bn.cli.main(["skill", "install", "--mode", "copy", "--format", "json"])

    assert rc == 0
    output = capsys.readouterr().out
    assert '"installed":true' in output          # compact json (#215)
    assert '"installed_destinations"' in output


def test_skill_install_all_skipped_reports_installed_false(tmp_path, monkeypatch, capsys):
    # #620(b): when every destination is already installed and is skipped,
    # nothing was actually installed -- the result must say so instead of
    # always claiming success.
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    dest.symlink_to(skill)

    rc = bn.cli.main(["skill", "install", "--format", "json"])

    assert rc == 0
    output = capsys.readouterr().out
    assert '"installed":false' in output
    assert '"installed_destinations":[]' in output
    assert str(dest) in output  # skipped_destinations explains why


def test_skill_install_custom_dest_still_fails_when_destination_exists(tmp_path):
    destination = tmp_path / "skill-copy"
    (destination / "bn").mkdir(parents=True)

    rc = bn.cli.main(["skill", "install", "--mode", "copy", "--dest", str(destination)])

    assert rc == 2


def test_plugin_install_force_refuses_an_unrelated_destination(tmp_path, capsys):
    # #766: `--dest` is caller-supplied, so --force used to shutil.rmtree
    # whatever was there. It may only replace a destination this install
    # provably owns, and must refuse with the deliberate alternative named.
    destination = tmp_path / "user-data"
    (destination / "sub").mkdir(parents=True)
    (destination / "keepme.txt").write_text("irreplaceable")
    (destination / "sub" / "notes.txt").write_text("also irreplaceable")

    rc = bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    )

    assert rc == 2
    assert (destination / "keepme.txt").read_text() == "irreplaceable"
    assert (destination / "sub" / "notes.txt").read_text() == "also irreplaceable"
    assert not (destination / "bridge.py").exists()
    assert "Refusing to replace" in capsys.readouterr().err


def test_skill_install_force_refuses_an_unrelated_destination(tmp_path):
    # Same guard, reached through the other `_install_tree` caller.
    destination = tmp_path / "skill-store"
    (destination / "bn").mkdir(parents=True)
    (destination / "bn" / "keepme.txt").write_text("irreplaceable")

    rc = bn.cli.main(
        ["skill", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    )

    assert rc == 2
    assert (destination / "bn" / "keepme.txt").read_text() == "irreplaceable"
    assert not (destination / "bn" / "SKILL.md").exists()


def test_force_refuses_a_destination_that_contains_the_cache_root(tmp_path, monkeypatch):
    # Empty, so only the confinement check can refuse it: wiping the cache
    # root's parent takes the instance registry and the sticky pins with it.
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / ".cache" / "bn"))
    destination = tmp_path / ".cache"
    destination.mkdir(parents=True)

    rc = bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    )

    assert rc == 2
    assert destination.is_dir()
    assert not (destination / "bridge.py").exists()


def test_force_refuses_the_home_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    # Park every other guarded root outside the home directory, so the home
    # rule itself -- not the root-containment rule -- is what refuses here.
    elsewhere = tmp_path.parent / "guarded-roots"
    monkeypatch.setattr(bn.cli, "cache_home", lambda: elsewhere / "cache", raising=False)
    monkeypatch.setattr(
        bn.cli, "claude_skills_dir", lambda: elsewhere / "claude", raising=False
    )
    monkeypatch.setattr(
        bn.cli, "codex_skills_dir", lambda: elsewhere / "codex", raising=False
    )

    rc = bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(tmp_path), "--force"]
    )

    assert rc == 2
    assert tmp_path.is_dir()
    assert not (tmp_path / "bridge.py").exists()
    assert "it is your home directory" in capsys.readouterr().err


def test_force_reinstalls_over_this_install_s_own_previous_copy(tmp_path):
    destination = tmp_path / "store" / "bn_agent_bridge"

    assert bn.cli.main(["plugin", "install", "--mode", "copy", "--dest", str(destination)]) == 0
    # Importing the installed plugin in place leaves a bytecode cache the copy
    # never wrote; the destination is still this install's own.
    (destination / "__pycache__").mkdir()
    (destination / "bridge.py").write_text("# PRIOR-INSTALL-MARKER\n")

    assert bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    ) == 0
    assert "PRIOR-INSTALL-MARKER" not in (destination / "bridge.py").read_text()


def test_force_installs_into_an_empty_destination(tmp_path):
    destination = tmp_path / "empty-destination"
    destination.mkdir()

    assert bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    ) == 0
    assert (destination / "bridge.py").exists()


def test_force_unlinks_a_symlink_destination_without_following_it(tmp_path):
    real = tmp_path / "real-directory"
    real.mkdir()
    (real / "keepme.txt").write_text("irreplaceable")
    destination = tmp_path / "linked-destination"
    destination.symlink_to(real, target_is_directory=True)

    assert bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    ) == 0
    assert (real / "keepme.txt").read_text() == "irreplaceable"
    assert not destination.is_symlink()


def test_force_refuses_a_destination_whose_entry_names_only_collide(tmp_path):
    # Matching entry NAMES is not ownership: a user's own file sitting under a
    # name the source also uses does not make the directory this install's.
    source = bn.cli.plugin_source_dir()
    colliding = next(entry.name for entry in sorted(source.iterdir()) if entry.is_file())
    destination = tmp_path / "user-data"
    destination.mkdir()
    (destination / colliding).write_text("the user's own file\n")

    rc = bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    )

    assert rc == 2
    assert (destination / colliding).read_text() == "the user's own file\n"


def test_force_refuses_a_destination_holding_only_bytecode(tmp_path):
    # Bytecode is tolerated inside a verified install, never evidence of one: a
    # directory whose entries are all bytecode caches is refused, not wiped.
    destination = tmp_path / "bytecode-only"
    (destination / "__pycache__").mkdir(parents=True)
    (destination / "__pycache__" / "stale.pyc").write_bytes(b"user bytecode")
    (destination / "loose.pyc").write_bytes(b"user bytecode")

    rc = bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(destination), "--force"]
    )

    assert rc == 2
    assert (destination / "loose.pyc").read_bytes() == b"user bytecode"


def test_force_refuses_a_file_destination(tmp_path, capsys):
    # A regular file where a directory install belongs is the user's file, not
    # a previous install: --force used to unlink it and copy over the grave.
    victim = tmp_path / "notes.txt"
    victim.write_text("irreplaceable")

    rc = bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(victim), "--force"]
    )

    assert rc == 2
    assert victim.read_text() == "irreplaceable"
    assert "Refusing to replace" in capsys.readouterr().err


def _two_bundled_skills(tmp_path, monkeypatch):
    """Two ordinary bundled skills, so one unsafe destination has a sibling the
    refusal must not have written first."""
    root = tmp_path / "bundled-skills"
    for name in ("bn", "bn-extra"):
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(f"---\nname: {name}\n---\n")
    monkeypatch.setattr(bn.cli, "skills_source_dir", lambda: root)
    return sorted(root.iterdir())


def test_a_refused_skill_install_replaces_no_other_destination(tmp_path, monkeypatch):
    # The refusal is decided before anything is written, so one unsafe
    # destination cannot leave the other destinations half-installed.
    skills = _two_bundled_skills(tmp_path, monkeypatch)
    unsafe = skills[-1]
    destination_root = tmp_path / "skill-store"
    (destination_root / unsafe.name).mkdir(parents=True)
    (destination_root / unsafe.name / "keepme.txt").write_text("irreplaceable")

    rc = bn.cli.main(
        ["skill", "install", "--mode", "copy", "--dest", str(destination_root), "--force"]
    )

    assert rc == 2
    assert (destination_root / unsafe.name / "keepme.txt").read_text() == "irreplaceable"
    assert not (destination_root / skills[0].name).exists()


def test_a_refused_skill_install_writes_nothing_for_a_spelled_destination(tmp_path, monkeypatch):
    # A destination spelled through a missing intermediate names the same
    # directory the validated one does, and deciding that must not create the
    # intermediate: the pre-pass used to approve "store/missing/.." (nothing
    # there yet) and the per-destination install then replaced the skills it
    # reached before refusing the unsafe one.
    skills = _two_bundled_skills(tmp_path, monkeypatch)
    unsafe = skills[-1]
    store = tmp_path / "store"
    (store / unsafe.name).mkdir(parents=True)
    (store / unsafe.name / "keepme.txt").write_text("irreplaceable")

    rc = bn.cli.main(
        [
            "skill",
            "install",
            "--mode",
            "copy",
            "--dest",
            str(store / "missing" / ".."),
            "--force",
        ]
    )

    assert rc == 2
    assert (store / unsafe.name / "keepme.txt").read_text() == "irreplaceable"
    assert not (store / skills[0].name).exists()
    assert not (store / "missing").exists()


def test_install_refuses_a_destination_inside_the_install_source(tmp_path, monkeypatch):
    # Copying the artifact into its own source tree walks the copy being
    # written, so a destination under the source is refused even though there
    # is nothing there to remove yet.
    source = tmp_path / "source"
    (source / "sub").mkdir(parents=True)
    (source / "bridge.py").write_text("PLUGIN = 1\n")
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source)

    rc = bn.cli.main(
        ["plugin", "install", "--mode", "copy", "--dest", str(source / "nested"), "--force"]
    )

    assert rc == 2
    assert sorted(entry.name for entry in source.iterdir()) == ["bridge.py", "sub"]


def test_install_refuses_a_destination_whose_parent_is_a_file(tmp_path, capsys):
    # A regular file where a parent directory belongs cannot be a destination
    # path; the refusal is a clean exit 2, not a traceback out of main().
    blocker = tmp_path / "a-file"
    blocker.write_text("not a directory\n")

    rc = bn.cli.main(
        [
            "plugin",
            "install",
            "--mode",
            "copy",
            "--dest",
            str(blocker / "sub"),
            "--force",
        ]
    )

    assert rc == 2
    assert blocker.read_text() == "not a directory\n"
    assert "is not a directory" in capsys.readouterr().err


def test_force_replaces_a_symlink_install_that_points_at_the_source(tmp_path):
    # The default `--mode symlink` install leaves a link at the destination that
    # points at the install source. Replacing it removes the link, never the
    # source: the link's target must not be read as the thing being replaced,
    # or every re-install of a symlinked install refuses for good.
    destination = tmp_path / "store" / "bn_agent_bridge"

    assert bn.cli.main(["plugin", "install", "--dest", str(destination)]) == 0
    assert destination.is_symlink()

    assert bn.cli.main(
        ["plugin", "install", "--dest", str(destination), "--force"]
    ) == 0
    assert bn.cli.main(
        ["plugin", "install", "--dest", str(destination), "--mode", "copy", "--force"]
    ) == 0
    assert (bn.cli.plugin_source_dir() / "bridge.py").is_file()
    assert not destination.is_symlink()


def test_skill_install_force_replaces_its_own_symlink_installs(tmp_path, monkeypatch):
    claude_root = tmp_path / "claude" / "skills"
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: tmp_path / "codex")

    assert bn.cli.main(["skill", "install"]) == 0
    assert (claude_root / "bn").is_symlink()

    assert bn.cli.main(["skill", "install", "--force"]) == 0
    assert bn.cli.main(["skill", "install", "--mode", "copy", "--force"]) == 0
    assert (claude_root / "bn" / "SKILL.md").is_file()
    assert not (claude_root / "bn").is_symlink()


def test_skill_install_installs_a_shared_default_root_once(tmp_path, monkeypatch):
    # Two default roots can name one directory -- a symlinked skills root, or an
    # equal CLAUDE_HOME and CODEX_HOME. Each skill is installed there once: the
    # second entry used to install nothing, exit 2, and leave the first root
    # populated with only the skills it reached first.
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    codex_home.mkdir()
    (codex_home / "skills").symlink_to(claude_root)
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: codex_home / "skills")

    assert bn.cli.main(["skill", "install"]) == 0
    assert (claude_root / "bn" / "SKILL.md").is_file()
    assert bn.cli.main(["skill", "install", "--force"]) == 0


def test_skill_install_is_all_or_nothing_with_an_unwritable_root(tmp_path, monkeypatch):
    # A default root under a directory the caller cannot write is refused in
    # the plan, so the other root is not populated first. A caller who can
    # write there (root) installs normally; either way the first root is never
    # left half-populated.
    claude_root = tmp_path / "claude" / "skills"
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: locked)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: locked / "skills")

    rc = bn.cli.main(["skill", "install", "--mode", "copy"])

    assert rc in (0, 2)
    if rc == 2:
        assert not claude_root.exists()
    else:
        assert (claude_root / "bn" / "SKILL.md").is_file()


def test_a_refused_skill_install_with_an_unusable_root_writes_nothing(tmp_path, monkeypatch):
    # A default root that cannot be created -- a file where the root belongs --
    # has to be refused in the plan: refusing it in the install loop instead
    # leaves the other root already populated with the skills it reached.
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    codex_home.mkdir()
    (codex_home / "skills").write_text("not a directory\n")
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: codex_home / "skills")

    rc = bn.cli.main(["skill", "install"])

    assert rc == 2
    assert not claude_root.exists()
    assert (codex_home / "skills").read_text() == "not a directory\n"


def test_omp_path_resolution_follows_profiles_and_agent_override(monkeypatch, tmp_path):
    import bn.paths as paths

    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (
        "PI_CONFIG_DIR",
        "OMP_PROFILE",
        "PI_PROFILE",
        "PI_CODING_AGENT_DIR",
    ):
        monkeypatch.delenv(name, raising=False)

    assert paths.omp_config_root() == tmp_path / ".omp"
    assert paths.omp_agent_dir() == tmp_path / ".omp" / "agent"
    assert paths.omp_skills_dir() == tmp_path / ".omp" / "agent" / "skills"

    monkeypatch.setenv("PI_CONFIG_DIR", ".custom-omp")
    monkeypatch.setenv("PI_PROFILE", "fallback")
    monkeypatch.setenv("OMP_PROFILE", "  preferred  ")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", "~/ignored-agent")
    assert paths.omp_config_root() == tmp_path / ".custom-omp"
    assert paths.omp_agent_dir() == (
        tmp_path / ".custom-omp" / "profiles" / "preferred" / "agent"
    )

    monkeypatch.setenv("OMP_PROFILE", "  ")
    assert paths.omp_agent_dir() == tmp_path / "ignored-agent"

    monkeypatch.setenv("OMP_PROFILE", "default")
    assert paths.omp_agent_dir() == tmp_path / "ignored-agent"


def test_skill_install_adds_default_omp_profile_when_root_exists(
    tmp_path, monkeypatch
):
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    omp_config = tmp_path / ".omp"
    omp_agent = omp_config / "agent"
    omp_root = omp_agent / "skills"
    omp_config.mkdir()
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)
    monkeypatch.setattr(bn.cli, "omp_config_root", lambda: omp_config)
    monkeypatch.setattr(bn.cli, "omp_agent_dir", lambda: omp_agent)
    monkeypatch.setattr(bn.cli, "omp_skills_dir", lambda: omp_root)

    rc = bn.cli.main(["skill", "install", "--mode", "copy"])

    assert rc == 0
    assert (omp_root / "bn" / "SKILL.md").exists()


def test_skill_install_adds_omp_when_only_agent_directory_exists(
    tmp_path, monkeypatch
):
    claude_root = tmp_path / "claude" / "skills"
    codex_home = tmp_path / "codex"
    omp_config = tmp_path / "missing-config"
    omp_agent = tmp_path / "custom-agent"
    omp_root = omp_agent / "skills"
    omp_agent.mkdir()
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_root)
    monkeypatch.setattr(bn.cli, "codex_home", lambda: codex_home)
    monkeypatch.setattr(bn.cli, "omp_config_root", lambda: omp_config)
    monkeypatch.setattr(bn.cli, "omp_agent_dir", lambda: omp_agent)
    monkeypatch.setattr(bn.cli, "omp_skills_dir", lambda: omp_root)

    assert bn.cli.main(["skill", "install", "--mode", "copy"]) == 0
    assert (omp_root / "bn" / "SKILL.md").exists()


def test_skill_install_explicit_destination_never_writes_omp(
    tmp_path, monkeypatch
):
    explicit = tmp_path / "explicit"
    omp_config = tmp_path / ".omp"
    omp_agent = omp_config / "agent"
    omp_root = omp_agent / "skills"
    omp_config.mkdir()
    monkeypatch.setattr(bn.cli, "omp_config_root", lambda: omp_config)
    monkeypatch.setattr(bn.cli, "omp_agent_dir", lambda: omp_agent)
    monkeypatch.setattr(bn.cli, "omp_skills_dir", lambda: omp_root)

    rc = bn.cli.main(
        ["skill", "install", "--mode", "copy", "--dest", str(explicit)]
    )

    assert rc == 0
    assert (explicit / "bn" / "SKILL.md").exists()
    assert not omp_root.exists()

def test_version_flag_prints_version(capsys):
    # `bn --version` is a real affordance, not "unrecognized arguments" (#49).
    from bn.version import VERSION
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["--version"])
    assert exc.value.code == 0
    out, _ = capsys.readouterr()
    assert out.strip() == f"bn {VERSION}"


def test_version_is_single_sourced_from_pyproject():
    # The version literal lives only in pyproject.toml; version.py derives it,
    # so CLI/bridge never drift and a bump touches one file (#82).
    import tomllib
    from pathlib import Path

    import bn.version

    repo_root = Path(bn.version.__file__).resolve().parents[2]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    canonical = pyproject["project"]["version"]

    assert canonical == "0.20.0"  # the reset target
    assert bn.version.VERSION == canonical
    # No stray literal: the old number must be gone from the version module.
    assert "0.12.2" not in Path(bn.version.__file__).read_text(encoding="utf-8")


def test_resolve_version_falls_back_to_dist_metadata(monkeypatch):
    # When pyproject is unreachable (installed wheel), VERSION resolves from the
    # installed distribution metadata rather than crashing (#82).
    import tomllib

    import bn.version

    monkeypatch.setattr(
        tomllib, "loads",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no pyproject here")),
    )
    # Editable install metadata reports the same canonical version.
    assert bn.version._resolve_version() == bn.version.VERSION


def test_bridge_plugin_json_carries_no_version_literal():
    # plugin.json is BN-manager metadata that cannot import Python; it must not
    # duplicate the version (single-source invariant, #82).
    import json
    from pathlib import Path

    import bn.version

    repo_root = Path(bn.version.__file__).resolve().parents[2]
    manifest = json.loads(
        (repo_root / "src" / "bn_agent_bridge" / "plugin.json").read_text(encoding="utf-8")
    )
    assert "version" not in manifest


@pytest.mark.parametrize("wheel", [False, True])
def test_doctor_identifies_cli_in_another_checkout(monkeypatch, tmp_path, capsys, wheel):
    checkout = tmp_path / "worktree"
    nested = checkout / "src" / "bn"
    nested.mkdir(parents=True)
    (checkout / ".git").touch()  # worktree file rather than a .git directory
    (checkout / "pyproject.toml").write_text('[project]\nname = "bn"\n')
    monkeypatch.chdir(nested)
    package = tmp_path / "installed" / ("site-packages" if wheel else "src") / "bn"
    (package / "commands").mkdir(parents=True)
    (package / "cli.py").write_text("VERSION = 1\n")
    handler = package / "commands" / "admin.py"
    handler.write_text("X = 1\n")
    monkeypatch.setattr(bn.cli, "__file__", str(package / "cli.py"))
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [])

    assert bn.cli.main(["doctor", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    source = package if wheel else tmp_path / "installed"
    assert report["cli_source_dir"] == str(source)
    assert report["cli_package_dir"] == str(package)
    assert report["cli_build_id"]
    assert report["cwd_checkout"] == str(checkout)
    assert report["cwd_checkout_differs"] is True
    assert bn.cli.main(["doctor"]) == 0
    text = capsys.readouterr().out
    assert f"cli source: {package} (build {report['cli_build_id']})" in text
    assert f"this bn runs {source}" in text
    assert f"checkout {checkout}" in text and "uv run bn" in text

    handler.write_text("X = 2\n")
    assert bn.cli.main(["doctor", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["cli_build_id"] != report["cli_build_id"]


def test_doctor_recognizes_own_checkout_through_symlink(monkeypatch, tmp_path, capsys):
    root = bn.cli.repo_root()
    link = tmp_path / "alias"
    link.symlink_to(root, target_is_directory=True)
    monkeypatch.chdir(link)
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [])
    assert bn.cli.main(["doctor", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cwd_checkout"] == report["cli_source_dir"] == str(root)
    assert report["cwd_checkout_differs"] is False
    assert bn.cli.main(["doctor"]) == 0
    assert "uv run bn" not in capsys.readouterr().out


@pytest.mark.parametrize("manifest", ['[project]\nname = "other"', "[invalid", "project = 1"])
def test_doctor_ignores_non_bn_project(monkeypatch, tmp_path, capsys, manifest):
    (tmp_path / "src" / "bn").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(manifest)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [])
    assert bn.cli.main(["doctor", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cwd_checkout"] is None
    assert report["cwd_checkout_differs"] is False


@pytest.mark.parametrize("status", ["missing", "unreachable", "ok"])
def test_doctor_diagnoses_pin_without_scoping_probes(tmp_session, monkeypatch, capsys, status):
    bn.session_state.update(instance_id="pinned")
    instances = [_fake_bridge_instance("other")]
    if status != "missing":
        instances.append(_fake_bridge_instance("pinned", pid=222))
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: instances)

    def probe(instance, op, **kwargs):
        if instance.instance_id == "pinned" and status == "unreachable":
            raise OSError("connection refused")
        return {"ok": True, "result": {"plugin_version": bn.cli.VERSION}}

    monkeypatch.setattr(bn.cli, "_send_request_to_instance", probe)
    expected = 1 if status == "unreachable" else 0
    assert bn.cli.main(["doctor", "--format", "json"]) == expected
    report = json.loads(capsys.readouterr().out)
    assert report["sticky_instance"] == "pinned"
    assert report["sticky_instance_status"] == status
    assert [row["instance_id"] for row in report["instances"]] == [
        instance.instance_id for instance in instances
    ]
    assert report["instances"][0]["reachable"] is True
    assert bn.cli.main(["doctor"]) == expected
    text = capsys.readouterr().out
    if status == "ok":
        assert "bn instance clear" not in text
    else:
        assert f"sticky pin 'pinned' is {status}" in text
        assert "Pass -i <instance>" in text and "if no one else uses" in text
    assert bn.session_state.read()["instance_id"] == "pinned"


@pytest.mark.parametrize("explicit", [False, True])
def test_doctor_reports_socketless_live_pin_as_unreachable(tmp_session, monkeypatch, capsys, explicit):
    from bn import paths, proc_identity

    # Exercise real discovery and dispatch refusal, including on hosts without /proc.
    monkeypatch.setattr(proc_identity, "boot_id", lambda: "test-boot")
    monkeypatch.setattr(proc_identity, "process_start_ticks", lambda pid: 123)
    registry = paths.bridge_registry_path("pinned")
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps({
        "instance_id": "pinned", "pid": os.getpid(),
        "socket_path": str(registry.with_suffix(".sock")),
        **proc_identity.identity_payload(),
    }))
    bn.session_state.update(instance_id="pinned")
    assert bn.cli.list_instances() == []  # Still excluded from request routing.

    flags = ["-i", "pinned"] if explicit else []
    assert bn.cli.main([*flags, "doctor", "--format", "json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["sticky_instance_status"] == (None if explicit else "unreachable")
    row, = report["instances"]
    assert row["instance_id"] == "pinned" and row["reachable"] is False
    assert "bridge_unreachable" in row["doctor"]["error"]
    assert registry.exists()


def test_doctor_missing_pin_with_no_instances(tmp_session, monkeypatch, capsys):
    bn.session_state.update(instance_id="gone")
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [])
    assert bn.cli.main(["doctor"]) == 0
    text = capsys.readouterr().out
    assert "sticky pin 'gone' is missing" in text and "instances:\n- none" in text


@pytest.mark.parametrize("use_env", [False, True])
def test_doctor_explicit_routing_stays_strict(tmp_session, monkeypatch, capsys, use_env):
    bn.session_state.update(instance_id="gone")
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [
        _fake_bridge_instance("one"), _fake_bridge_instance("two", pid=222)])
    monkeypatch.setattr(bn.cli, "_send_request_to_instance",
                        lambda *a, **kw: {"ok": True, "result": {}})

    def run(selector):
        if use_env:
            monkeypatch.setenv("BN_INSTANCE", selector)
        flags = [] if use_env else ["-i", selector]
        return bn.cli.main([*flags, "doctor", "--format", "json"])

    assert run("one") == 0
    report = json.loads(capsys.readouterr().out)
    assert [row["instance_id"] for row in report["instances"]] == ["one"]
    assert report["sticky_instance"] is None
    assert run("gone") == 2
    error = capsys.readouterr().err
    assert "gone" in error and "sticky pin" not in error


def test_doctor_reports_stale_loaded_plugin(monkeypatch, tmp_path, capsys):
    install_dir = tmp_path / "install"
    source_dir = tmp_path / "source"
    install_dir.mkdir()
    source_dir.mkdir()
    (install_dir / "bridge.py").write_text("print('new build')\n", encoding="utf-8")
    (source_dir / "bridge.py").write_text("print('new build')\n", encoding="utf-8")

    fake_instance = type(
        "FakeInstance",
        (),
        {
            "pid": 123,
            "socket_path": tmp_path / "bridge.sock",
            "plugin_version": "0.4.0",
            "started_at": "2026-03-09T00:00:00+00:00",
        },
    )()

    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [fake_instance])
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: install_dir)
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source_dir)
    monkeypatch.setattr(
        bn.cli,
        "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **_kwargs: {
            "ok": True,
            "result": {
                "plugin_name": "bn_agent_bridge",
                "plugin_version": "0.4.0",
                "plugin_build_id": "oldbuild123456",
                "pid": 123,
                "socket_path": str(tmp_path / "bridge.sock"),
                "targets": [],
            },
        },
    )

    rc = bn.cli.main(["doctor", "--format", "json"])

    # #620(c): staleness is informational and does not affect exit code -- the
    # instance is reachable, so doctor still exits 0.
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cli_version"] == bn.cli.VERSION
    assert payload["plugin_install_build_id"]
    assert payload["instances"][0]["stale_plugin_version"] is True
    assert payload["instances"][0]["stale_plugin_code"] is True


def test_doctor_flags_stale_engine(monkeypatch, tmp_path, capsys):
    # #161: doctor reports a per-instance engine fingerprint and flags
    # stale_engine when the loaded engine package diverges from on-disk.
    install_dir = tmp_path / "install"
    source_dir = tmp_path / "source"
    install_dir.mkdir()
    source_dir.mkdir()
    for d in (install_dir, source_dir):
        (d / "bridge.py").write_text("print('bridge')\n", encoding="utf-8")
        (d / "engine.py").write_text("X = 1\n", encoding="utf-8")

    fake_instance = type("FakeInstance", (), {
        "instance_id": "abc123", "pid": 123, "socket_path": tmp_path / "bridge.sock",
        "plugin_version": bn.cli.VERSION, "started_at": "2026-03-09T00:00:00+00:00",
    })()
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [fake_instance])
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: install_dir)
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source_dir)
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **_kwargs: {"ok": True, "result": {
            "plugin_name": "bn_agent_bridge", "plugin_version": bn.cli.VERSION,
            "plugin_build_id": bn.cli.build_id_for_file(install_dir / "bridge.py"),
            # Loaded engine fingerprint differs from on-disk -> stale_engine.
            "engine_build_id": "staleengine00",
            "pid": 123, "socket_path": str(tmp_path / "bridge.sock"), "targets": [],
        }},
    )

    rc = bn.cli.main(["doctor", "--format", "json"])
    # #620(c): staleness is informational and does not affect exit code -- the
    # instance is reachable, so doctor still exits 0.
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    inst = payload["instances"][0]
    assert inst["stale_engine"] is True
    assert inst["stale_plugin_code"] is False  # bridge.py matches; only the engine is stale
    assert payload["engine_install_build_id"]


def test_doctor_judges_headless_bridges_against_this_cli_checkout_992(
    monkeypatch, tmp_path, capsys
):
    """#992: a headless bridge runs the package of the interpreter that spawned
    it. One from THIS checkout whose code matches this CLI's source is current
    even when the installed GUI plugin differs; one from another checkout is
    named as such -- not called stale with a restart line, and not clean."""
    install_dir = tmp_path / "install"
    source_dir = tmp_path / "worktree" / "src" / "bn_agent_bridge"
    other_dir = tmp_path / "main" / "src" / "bn_agent_bridge"
    for d, body in ((install_dir, "old"), (source_dir, "new"), (other_dir, "old")):
        d.mkdir(parents=True)
        (d / "bridge.py").write_text(f"print('{body}')\n", encoding="utf-8")

    def fake_instance(iid, source):
        return type("FakeInstance", (), {
            "instance_id": iid, "pid": 1, "socket_path": tmp_path / f"{iid}.sock",
            "plugin_version": bn.cli.VERSION, "started_at": None,
            "meta": {"gui": False, "source_dir": str(source)},
        })()

    instances = [fake_instance("wt", source_dir), fake_instance("other", other_dir)]
    builds = {
        "wt": (bn.cli.build_id_for_file(source_dir / "bridge.py"),
               bn.cli.build_id_for_package(source_dir)),
        "other": (bn.cli.build_id_for_file(other_dir / "bridge.py"),
                  bn.cli.build_id_for_package(other_dir)),
    }
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: instances)
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: install_dir)
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source_dir)
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **_kwargs: {"ok": True, "result": {
            "plugin_version": bn.cli.VERSION,
            "plugin_build_id": builds[instance.instance_id][0],
            "engine_build_id": builds[instance.instance_id][1],
            "source_dir": instance.meta["source_dir"],
        }},
    )

    assert bn.cli.main(["doctor", "--format", "json"]) == 0
    rows = {row["instance_id"]: row for row in json.loads(capsys.readouterr().out)["instances"]}
    assert rows["wt"]["other_checkout"] is False
    assert rows["wt"]["stale_plugin_code"] is False
    assert rows["wt"]["stale_engine"] is False
    assert rows["other"]["other_checkout"] is True
    assert rows["other"]["bridge_source_dir"] == str(other_dir)
    assert rows["other"]["stale_plugin_code"] is False

    assert bn.cli.main(["doctor"]) == 0
    text = capsys.readouterr().out
    assert f"bridge built from another checkout: {other_dir}" in text
    assert "stale" not in text
    assert f"source: {source_dir}" in text


@pytest.mark.parametrize("source_report", ["ping", "registry"])
@pytest.mark.parametrize("changed_on_disk", [False, True])
def test_doctor_gui_uses_reported_plugin_source_1020(
    monkeypatch, tmp_path, capsys, source_report, changed_on_disk
):
    install_dir = tmp_path / "default-plugins" / "bn_agent_bridge"
    source_dir = tmp_path / "cli" / "bn_agent_bridge"
    user_dir = tmp_path / "private-bn"
    actual_dir = user_dir / "plugins" / "bn_agent_bridge"
    for directory, body in (
        (install_dir, "default"), (source_dir, "cli"), (actual_dir, "gui")
    ):
        directory.mkdir(parents=True)
        (directory / "bridge.py").write_text(f"BUILD = '{body}'\n")
    monkeypatch.setenv("BN_USER_DIRECTORY", str(user_dir))
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "cache"))
    instance = types.SimpleNamespace(
        instance_id="gui-test", pid=123, socket_path=tmp_path / "gui.sock",
        plugin_version=bn.cli.VERSION, started_at=None, meta={"gui": True},
    )
    ping = {
        "plugin_version": bn.cli.VERSION,
        "plugin_build_id": bn.cli.build_id_for_file(actual_dir / "bridge.py"),
        "engine_build_id": bn.cli.build_id_for_package(actual_dir),
    }
    if source_report == "ping":
        # The live report wins over an outdated registry.
        ping["source_dir"] = str(actual_dir)
        instance.meta["source_dir"] = str(install_dir)
    else:
        instance.meta["source_dir"] = str(actual_dir)
    if changed_on_disk:
        (actual_dir / "bridge.py").write_text("BUILD = 'updated-gui'\n")
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [instance])
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: install_dir)
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source_dir)
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda *args, **kwargs: {"ok": True, "result": ping},
    )

    assert bn.cli.main(["doctor", "--format", "json"]) == 0
    row = json.loads(capsys.readouterr().out)["instances"][0]
    assert row["gui"] is True
    assert row["bridge_source_dir"] == str(actual_dir)
    assert row["reference_plugin_dir"] == str(actual_dir)
    assert row["reference_plugin_build_id"] == bn.cli.build_id_for_file(actual_dir / "bridge.py")
    assert row["reference_engine_build_id"] == bn.cli.build_id_for_package(actual_dir)
    assert row["other_checkout"] is False
    assert row["stale_plugin_code"] is changed_on_disk
    assert row["stale_engine"] is changed_on_disk

    assert bn.cli.main(["doctor"]) == 0
    text = capsys.readouterr().out
    assert f"source: {actual_dir}" in text
    assert "bn session restart" not in text
    if changed_on_disk:
        assert "does not match reported plugin source on disk" in text
        assert "reload Binary Ninja plugins or restart Binary Ninja" in text
    else:
        assert "stale:" not in text


@pytest.mark.parametrize("stale", [False, True])
def test_doctor_legacy_headless_discloses_restart_checkout_1020(
    monkeypatch, tmp_path, capsys, stale
):
    source_dir = tmp_path / "cli" / "bn_agent_bridge"
    source_dir.mkdir(parents=True)
    (source_dir / "bridge.py").write_text("BUILD = 'cli'\n")
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "cache"))
    instance = types.SimpleNamespace(
        instance_id="legacy", pid=123, socket_path=tmp_path / "legacy.sock",
        plugin_version=bn.cli.VERSION, started_at=None, meta={"gui": False},
    )
    ping = {
        "plugin_version": bn.cli.VERSION,
        "plugin_build_id": "old-build" if stale else bn.cli.build_id_for_file(source_dir / "bridge.py"),
        "engine_build_id": "old-engine" if stale else bn.cli.build_id_for_package(source_dir),
    }
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [instance])
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: tmp_path / "not-installed")
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source_dir)
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda *args, **kwargs: {"ok": True, "result": ping},
    )

    assert bn.cli.main(["doctor", "--format", "json"]) == 0
    row = json.loads(capsys.readouterr().out)["instances"][0]
    assert row["bridge_source_dir"] is None
    assert row["bridge_source_unknown"] is True
    assert row["other_checkout"] is False
    assert row["stale_plugin_code"] is stale
    assert row["stale_engine"] is stale
    assert bn.cli.main(["doctor"]) == 0
    text = capsys.readouterr().out
    assert "bridge source is unknown (not reported by this bridge)" in text
    assert (
        "`bn session restart legacy` from this CLI would respawn it on this CLI's checkout: "
        + str(source_dir)
    ) in text


def test_session_list_and_stop_name_the_registry_for_a_missing_id_996(
    monkeypatch, tmp_path, capsys
):
    """#996 review: an instance whose BN_CACHE_DIR was lost "cannot be listed
    or stopped". `session list -i X` printed `(no sessions)` at exit 0 and
    `session stop X` a bare not-found; both now name the searched registry and,
    when the id lives under another root, the export that reaches it."""
    from bn import transport

    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setattr(transport, "_instance_registered_elsewhere",
                        lambda instance_id: elsewhere if instance_id == "ghost" else None)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda *a, **k: None)

    def refuse(op, **kwargs):
        raise bn.cli.BridgeError("No bridge instance found with id: ghost")

    monkeypatch.setattr(bn.cli, "send_request", refuse)

    for argv in (["-i", "ghost", "session", "list"], ["session", "stop", "ghost"]):
        assert bn.cli.main(argv) == 2, argv
        err = capsys.readouterr().err
        assert "No bridge instance found with id: ghost (searched" in err, argv
        assert f"export BN_CACHE_DIR={elsewhere}" in err, argv

    # An explicit selector that is simply not running still says so, not "(no sessions)".
    assert bn.cli.main(["-i", "nobody", "session", "list"]) == 2
    assert "No bridge instance found with id: nobody" in capsys.readouterr().err


def test_session_restart_respawns_and_reloads_targets(monkeypatch, capsys):
    from bn.transport import BridgeInstance
    old = type("FakeInstance", (), {
        "instance_id": "keep-me", "pid": 500,
        "socket_path": __import__("pathlib").Path("/tmp/old.sock"),
        # Restart reads the registry payload to recover private project
        # associations; this instance owned none.
        "meta": {},
    })()
    new = BridgeInstance(
        pid=999, socket_path=__import__("pathlib").Path("/tmp/new.sock"),
        registry_path=__import__("pathlib").Path("/tmp/new.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="keep-me",
    )
    calls = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        calls.append((op, instance_id, params))
        return {"ok": True, "result": {"path": (params or {}).get("path")}}

    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [old])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(bn.cli, "instance_selector", lambda i: getattr(i, "instance_id", ""))
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **kw: {"ok": True, "result": [
            {"filename": "/fw/svc_a", "analysis_state": "full", "unsaved": False},
        ]},
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: True)
    spawned = {}
    def fake_spawn(instance_id=None, **kw):
        spawned["id"] = instance_id
        return new
    monkeypatch.setattr(bn.cli, "spawn_instance", fake_spawn)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["restarted"] is True
    assert payload["instance_id"] == "keep-me"
    assert spawned["id"] == "keep-me"             # respawned under the same id
    ops = [c[0] for c in calls]
    assert "shutdown" in ops and "load_binary" in ops   # stopped, then reloaded the target
    assert any(c[0] == "load_binary" and (c[2] or {}).get("path") == "/fw/svc_a" for c in calls)


def test_session_restart_reloads_each_target_as_the_file_it_is_753(monkeypatch, capsys):
    """#753: restart hardcoded `prefer_bndb: True`, so a target opened from a raw
    file that has a `.bndb` sidecar came back as the SIDECAR -- silently changing
    which file the target IS. When that sidecar was itself open as a second
    target, both reloads resolved to the same file and the instance came back
    with fewer targets than it had (measured live: 2 -> 1, the raw selector no
    longer resolvable, every read then about a different database).

    `filename` is BN's own answer for the file each view already is, so restart
    must reopen exactly that and never re-apply the sidecar preference."""
    from bn.transport import BridgeInstance
    old = type("FakeInstance", (), {
        "instance_id": "keep-me", "pid": 500,
        "socket_path": __import__("pathlib").Path("/tmp/old.sock"),
        "meta": {},
    })()
    new = BridgeInstance(
        pid=999, socket_path=__import__("pathlib").Path("/tmp/new.sock"),
        registry_path=__import__("pathlib").Path("/tmp/new.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="keep-me",
    )
    calls = []

    # The fake MODELS the bridge instead of echoing: with the sidecar preference
    # on, a raw path resolves to its existing sibling `.bndb`, and a path already
    # open comes back as the SAME target rather than a duplicate. Without that,
    # both the path list and `loaded == 2` hold on base too (the echo answers
    # whatever it is handed), so nothing but the pinned flag distinguished the two
    # worlds and the collapse symptom went untested (#857 review).
    sidecars = {"/fw/svc_a": "/fw/svc_a.bndb"}
    opened: dict[str, str] = {}

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        calls.append((op, instance_id, params))
        if op != "load_binary":
            return {"ok": True, "result": {}}
        path = (params or {}).get("path")
        if (params or {}).get("prefer_bndb") and path in sidecars:
            path = sidecars[path]
        target_id = opened.setdefault(path, f"999:{len(opened) + 1}:7")
        return {"ok": True, "result": {"path": path, "target_id": target_id}}

    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [old])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(bn.cli, "instance_selector", lambda i: getattr(i, "instance_id", ""))
    # The reported shape: a raw target AND its own sidecar, both open.
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **kw: {"ok": True, "result": [
            {"filename": "/fw/svc_a", "analysis_state": "full", "unsaved": False},
            {"filename": "/fw/svc_a.bndb", "analysis_state": "full", "unsaved": False},
        ]},
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: True)
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: new)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == 0
    loads = [params for op, _, params in calls if op == "load_binary"]
    # Both targets are reloaded, each as its own file: no substitution, so the
    # two cannot collapse onto one view.
    assert [p["path"] for p in loads] == ["/fw/svc_a", "/fw/svc_a.bndb"]
    assert [p["prefer_bndb"] for p in loads] == [False, False]
    assert len(json.loads(capsys.readouterr().out)["loaded"]) == 2
    # The symptom, not just the flag: two DISTINCT views. On base the raw row
    # resolves to the sidecar and both rows land on one target_id -- 7 targets
    # came back as 6 in the live repro.
    assert len(set(opened.values())) == 2
    assert set(opened) == {"/fw/svc_a", "/fw/svc_a.bndb"}


@pytest.mark.parametrize("alias", [False, True])
def test_session_restart_refuses_saved_raw_and_open_database_before_shutdown_1155(
    monkeypatch, tmp_path, capsys, alias,
):
    database = tmp_path / "parser.bndb"
    database.touch()
    saved_path = database
    if alias:
        saved_path = tmp_path / "alias.bndb"
        saved_path.symlink_to(database)
    raw = {"filename": "/work/parser", "selector": "parser", "target_id": "t1",
           "database_path": str(saved_path), "unsaved": False}
    db = {"filename": str(database), "selector": "parser.bndb", "target_id": "t2",
          "unsaved": False}
    other = {"filename": "/work/helper", "selector": "helper", "unsaved": False}
    rows = [db, other, raw] if alias else [raw, other, db]
    calls = _unsaved_guard_fixture(monkeypatch, rows)

    # Discarding unsaved changes does not consent to losing a view.
    flags = ["--discard-unsaved"] if alias else []
    assert bn.cli.main(["session", "restart", "fix-1", *flags]) == 2
    assert [op for op, _ in calls] == ["list_targets"]
    assert not _FakeSignaller.instances
    err = capsys.readouterr().err
    assert "-t parser " in err and "-t parser.bndb " in err
    assert "/work/parser" in err and str(database) in err
    assert "helper" not in err


@pytest.mark.parametrize("available", [True, False])
def test_session_restart_saved_raw_alone_restores_its_database_1155(
    monkeypatch, capsys, available,
):
    raw = "/work/parser"
    database = "/cache/parser.bndb"
    _unsaved_guard_fixture(monkeypatch, [
        {"filename": raw, "selector": "parser", "unsaved": False, "database_path": database},
    ])
    send = bn.cli.send_request

    def reload(op, **kwargs):
        if op != "load_binary":
            return send(op, **kwargs)
        if kwargs["params"]["path"] == database:
            if not available:
                raise bn.cli.BridgeError("database missing")
            return {"ok": True, "result": {"path": database, "analysis_state": "full"}}
        return {"ok": True, "result": {"path": raw, "analysis_state": "quick"}}

    monkeypatch.setattr(bn.cli, "send_request", reload)
    rc = bn.cli.main(["session", "restart", "fix-1", "--format", "json"])
    loaded, = json.loads(capsys.readouterr().out)["loaded"]
    if available:
        assert rc == 0
        assert loaded["path"] == database
    else:
        assert rc == 1
        assert loaded == {"path": raw, "attempted_path": database, "error": "database missing"}


def _restart_project_fixture(monkeypatch, *, meta, rows):
    """Fake registry + bridge for `session restart` with a project payload
    (project + project_targets registry keys). Returns the ordered `(op, params)` call log."""
    from bn.transport import BridgeInstance
    old = type("FakeInstance", (), {
        "instance_id": "keep-me", "pid": 500,
        "socket_path": __import__("pathlib").Path("/tmp/old.sock"),
        "meta": meta,
    })()
    new = BridgeInstance(
        pid=999, socket_path=__import__("pathlib").Path("/tmp/new.sock"),
        registry_path=__import__("pathlib").Path("/tmp/new.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="keep-me",
    )
    calls: list[tuple[str, dict]] = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        calls.append((op, dict(params or {})))
        if op == "project_open":
            return {"ok": True, "result": {"path": params["path"], "name": "fw", "opened": True}}
        if op == "project_load":
            return {"ok": True, "result": {
                "path": f"/proj/fw.bnpr/data/ab/{params['selector']}",
                "project_file_id": params["selector"],
                "project_path": "/fw/svc_a",
            }}
        return {"ok": True, "result": {"path": (params or {}).get("path")}}

    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [old])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(bn.cli, "instance_selector", lambda i: getattr(i, "instance_id", ""))
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **kw: {"ok": True, "result": rows},
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: True)
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: new)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    return calls


_PROJECT_FILE_ID = "0f3c2a1e-9b7d-4c6a-8e5f-1234567890ab"
_PROJECT_BLOB = "/proj/fw.bnpr/data/0f/3c2a1e9b7d4c6a8e5f1234567890abcdef"
_PROJECT_META = {
    "project": {"path": "/proj/fw.bnpr", "id": "proj-1", "name": "fw"},
    "project_targets": [
        {"target_id": "500:2:7", "view_id": 2, "project_file_id": _PROJECT_FILE_ID,
         "project_path": "/fw/svc_a"},
    ],
}
_PROJECT_ROWS = [
    {"target_id": "500:1:7", "filename": "/fw/svc_b", "analysis_state": "full",
     "unsaved": False, "project_file_id": "", "project_path": ""},
    {"target_id": "500:2:7", "filename": _PROJECT_BLOB, "analysis_state": "quick",
     "unsaved": False, "project_file_id": _PROJECT_FILE_ID, "project_path": "/fw/svc_a"},
]


def test_session_restart_replays_project_targets_by_file_id(monkeypatch, capsys):
    """A project target's `filename` is a blob inside the
    `.bnpr`; reloading it by path would come back WITHOUT project linkage. The
    restart reopens the project once and then loads each project target by its
    exact file id, and never replays the blob as a plain binary."""
    calls = _restart_project_fixture(monkeypatch, meta=_PROJECT_META, rows=_PROJECT_ROWS)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == 0
    ops = [op for op, _ in calls]
    assert ops.count("project_open") == 1
    assert ops.index("shutdown") < ops.index("project_open") < ops.index("project_load")
    assert [p for op, p in calls if op == "project_open"] == [{"path": "/proj/fw.bnpr"}]
    assert [p for op, p in calls if op == "project_load"] == [
        {"selector": _PROJECT_FILE_ID, "prefer_bndb": False, "quick": True},
    ]
    # The plain binary replays as before; the blob does not.
    assert [p["path"] for op, p in calls if op == "load_binary"] == ["/fw/svc_b"]
    payload = json.loads(capsys.readouterr().out)
    assert payload["project"] == {"path": "/proj/fw.bnpr", "opened": True}
    assert len(payload["loaded"]) == 2
    assert [x.get("project_file_id") for x in payload["loaded"]] == [None, _PROJECT_FILE_ID]


@pytest.mark.parametrize("link, expected_rc", [
    ({"success": False, "error": "provider unavailable"}, 1),
    ({"success": 0, "error": "provider unavailable"}, 1),
    ({"status": "verification_failed", "notes": ["binding mismatch"]}, 1),
    (None, 0),
    ({"success": True, "status": "verified"}, 0),
    ({"success": 1}, 0),
])
def test_session_restart_project_auto_link_outcome(monkeypatch, capsys, link, expected_rc):
    _restart_project_fixture(monkeypatch, meta=_PROJECT_META, rows=_PROJECT_ROWS)
    inner = bn.cli.send_request

    def with_link(op, **kwargs):
        response = inner(op, **kwargs)
        if op == "project_load":
            response["result"].update(loaded=True, link=link, analyzed=False)
        return response

    monkeypatch.setattr(bn.cli, "send_request", with_link)
    args = ["session", "restart", "keep-me"]
    assert bn.cli.main(args) == expected_rc
    out = capsys.readouterr().out
    assert f"{_PROJECT_FILE_ID}  [not analyzed]" in out
    if expected_rc:
        assert f"auto-link FAILED: {link.get('status', '<unknown>')}" in out
        assert (link.get("error") or link["notes"][0]) in out
    else:
        assert "auto-link FAILED" not in out

    assert bn.cli.main([*args, "--format", "json"]) == expected_rc
    payload = json.loads(capsys.readouterr().out)
    assert payload["restarted"] and payload["project"]["opened"]
    replay = next(x for x in payload["loaded"] if x.get("project_file_id") == _PROJECT_FILE_ID)
    assert replay["loaded"] and "error" not in replay
    assert replay["link"] == link
    assert replay.get("auto_link_failed", False) is bool(expected_rc)


@pytest.mark.parametrize("result", [
    [], {"loaded": True, "link": []},
    {"link": {"status": []}}, {"link": {"status": {}}},
    {"link": {"success": "false"}},
])
def test_session_restart_malformed_project_load_is_partial(monkeypatch, capsys, result):
    _restart_project_fixture(monkeypatch, meta=_PROJECT_META, rows=_PROJECT_ROWS)
    inner = bn.cli.send_request

    def malformed(op, **kwargs):
        if op == "project_load":
            return {"ok": True, "result": result}
        return inner(op, **kwargs)

    monkeypatch.setattr(bn.cli, "send_request", malformed)
    args = ["session", "restart", "keep-me"]
    assert bn.cli.main(args) == 1
    assert "/fw/svc_a [error: malformed project_load result" in capsys.readouterr().out

    assert bn.cli.main([*args, "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["restarted"] and payload["project"]["opened"]
    plain, replay = payload["loaded"]
    assert plain["path"] == "/fw/svc_b" and "error" not in plain
    assert replay["project_file_id"] == _PROJECT_FILE_ID
    assert "malformed project_load result" in replay["error"]


def test_session_restart_lists_each_rebind_of_a_replayed_project_target_1078(monkeypatch, capsys):
    """#1078: the replay's auto-link could move an import onto a different
    provider and the restart said nothing (a `rebound` count buried in the
    JSON). Each provider CHANGE is a line; a first binding is not a change."""
    _restart_project_fixture(monkeypatch, meta=_PROJECT_META, rows=_PROJECT_ROWS)
    inner = bn.cli.send_request

    def with_link(op, **kwargs):
        response = inner(op, **kwargs)
        if op == "project_load":
            response["result"]["link"] = {
                "status": "verified", "success": True, "linked": 0, "rebound": 2,
                "rebinds": [
                    {"name": "libcodec.so.1.2", "from_id": "old-provider-id",
                     "from_path": None, "to_id": "new-provider-id",
                     "to_path": "/opt/vendor/lib/libcodec.so"},
                    {"name": "libfresh.so", "from_id": None, "from_path": None,
                     "to_id": "fresh-id", "to_path": "/lib/libfresh.so"},
                ],
                "libraries": [
                    {"name": "libaudio.so.2", "resolved": False, "project_file_id": None,
                     "project_path": None, "backing": None,
                     "reason": "libaudio.so.2: previous provider gone-id is gone; alias-only "
                               "candidate /opt/vendor/lib/libaudio.so has different content"},
                    {"name": "libc.so.6", "resolved": False, "project_file_id": None,
                     "project_path": None, "backing": None},
                ],
                "unresolved": [], "notes": [],
            }
        return response

    monkeypatch.setattr(bn.cli, "send_request", with_link)

    assert bn.cli.main(["session", "restart", "keep-me"]) == 0
    out = capsys.readouterr().out
    assert "  rebound: libcodec.so.1.2 old-provider-id -> new-provider-id (/opt/vendor/lib/libcodec.so)" in out
    assert "libfresh.so" not in out                      # first binding: not a change
    assert "  unresolved: libaudio.so.2  libaudio.so.2: previous provider gone-id is gone" in out
    assert "libc.so.6" not in out                        # plainly absent: not a refusal

    assert bn.cli.main(["session", "restart", "keep-me", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    replayed = next(x for x in payload["loaded"] if x.get("project_file_id") == _PROJECT_FILE_ID)
    assert [r["name"] for r in replayed["link"]["rebinds"]] == ["libcodec.so.1.2", "libfresh.so"]


@pytest.mark.parametrize("project_targets", [None, []])
@pytest.mark.parametrize("reopen_fails", [False, True])
def test_session_restart_preserves_project_without_open_targets(
    monkeypatch, capsys, project_targets, reopen_fails
):
    """Project ownership survives restart even when all project tabs are closed."""
    from bn.transport import BridgeError

    meta = {"project": {"path": "/proj/fw.bnpr"}}
    if project_targets is not None:
        meta["project_targets"] = project_targets
    calls = _restart_project_fixture(monkeypatch, meta=meta, rows=[])
    inner = bn.cli.send_request

    def send(op, **kwargs):
        if reopen_fails and op == "project_open":
            calls.append((op, dict(kwargs.get("params") or {})))
            raise BridgeError("project is unavailable")
        return inner(op, **kwargs)

    monkeypatch.setattr(bn.cli, "send_request", send)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == (1 if reopen_fails else 0)
    assert [params for op, params in calls if op == "project_open"] == [
        {"path": "/proj/fw.bnpr"}
    ]
    assert not any(op in {"project_load", "load_binary"} for op, _ in calls)
    payload = json.loads(capsys.readouterr().out)
    assert payload["restarted"] is True
    assert payload["loaded"] == []
    assert payload["project"]["path"] == "/proj/fw.bnpr"
    assert payload["project"]["opened"] is not reopen_fails
    if reopen_fails:
        assert payload["project"]["error"] == "project is unavailable"
    else:
        assert "error" not in payload["project"]


def test_session_restart_replays_project_targets_when_capture_failed(monkeypatch, capsys):
    # The registry alone carries enough to replay the project: an unreachable
    # bridge's targets are still reopened by id, with full analysis.
    from bn.transport import BridgeUnreachableError
    calls = _restart_project_fixture(monkeypatch, meta=_PROJECT_META, rows=[])

    def unreachable(instance, op, params=None, target=None, **kw):
        raise BridgeUnreachableError("socket gone")
    monkeypatch.setattr(bn.cli, "_send_request_to_instance", unreachable)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == 1   # capture failure is still reported (#620)
    assert [p for op, p in calls if op == "project_load"] == [
        {"selector": _PROJECT_FILE_ID, "prefer_bndb": False, "quick": False},
    ]
    assert "load_binary" not in [op for op, _ in calls]


def test_session_restart_project_open_failure_marks_each_project_target(monkeypatch, capsys):
    from bn.transport import BridgeError
    calls = _restart_project_fixture(monkeypatch, meta=_PROJECT_META, rows=_PROJECT_ROWS)
    inner = bn.cli.send_request

    def failing(op, **kw):
        if op == "project_open":
            calls.append((op, dict(kw.get("params") or {})))
            raise BridgeError("Binary Ninja could not open project /proj/fw.bnpr: boom")
        return inner(op, **kw)
    monkeypatch.setattr(bn.cli, "send_request", failing)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == 1
    assert "project_load" not in [op for op, _ in calls]
    payload = json.loads(capsys.readouterr().out)
    assert payload["project"]["opened"] is False
    assert "could not open project" in payload["project"]["error"]
    errors = [x for x in payload["loaded"] if x.get("error")]
    assert len(errors) == 1
    assert errors[0]["path"] == "/fw/svc_a"
    assert errors[0]["project_file_id"] == _PROJECT_FILE_ID
    assert "project not reopened" in errors[0]["error"]


def test_session_restart_without_project_is_unchanged(monkeypatch, capsys):
    meta = {"project": None, "project_targets": []}
    rows = [{"target_id": "500:1:7", "filename": "/fw/svc_b", "analysis_state": "full",
             "unsaved": False, "project_file_id": "", "project_path": ""}]
    calls = _restart_project_fixture(monkeypatch, meta=meta, rows=rows)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == 0
    ops = [op for op, _ in calls]
    assert "project_open" not in ops and "project_load" not in ops
    assert [p["path"] for op, p in calls if op == "load_binary"] == ["/fw/svc_b"]
    assert "project" not in json.loads(capsys.readouterr().out)


def test_session_restart_records_capture_failure_but_still_restarts(monkeypatch, capsys):
    # #620(a): a `list_targets` failure while capturing the pre-restart state
    # must not be silently swallowed. Round 2: raising BridgeError here would
    # break the documented unreachable-bridge recovery path (#694), whose
    # list_targets can never succeed -- so the restart still proceeds, but the
    # failure is now reported honestly: a stderr warning AND structured
    # reload_capture_failed/reload_capture_error result fields AND a nonzero
    # exit code, matching the project_association_error pattern.
    # #925: only a bridge that could not be REACHED takes this path; a live
    # bridge that does not answer refuses instead (see the M-01 tests below).
    from bn.transport import BridgeInstance, BridgeUnreachableError
    old = type("FakeInstance", (), {
        "instance_id": "keep-me", "pid": 500,
        "socket_path": __import__("pathlib").Path("/tmp/old.sock"),
        "meta": {},
    })()
    new = BridgeInstance(
        pid=999, socket_path=__import__("pathlib").Path("/tmp/new.sock"),
        registry_path=__import__("pathlib").Path("/tmp/new.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="keep-me",
    )

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        return {"ok": True, "result": {}}

    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [old])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(bn.cli, "instance_selector", lambda i: getattr(i, "instance_id", ""))

    def failing_send_to_instance(instance, op, params=None, target=None, **kw):
        raise BridgeUnreachableError(
            "bridge_unreachable: Binary Ninja bridge instance 'keep-me' (pid 500) "
            "resolved for lifecycle commands only"
        )

    monkeypatch.setattr(bn.cli, "_send_request_to_instance", failing_send_to_instance)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: True)
    spawned = {}
    def fake_spawn(instance_id=None, **kw):
        spawned["id"] = instance_id
        return new
    monkeypatch.setattr(bn.cli, "spawn_instance", fake_spawn)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == 1
    assert spawned["id"] == "keep-me"   # restart still happened (recovery path preserved)
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["restarted"] is True
    assert payload["loaded"] == []      # nothing captured to reload
    assert payload["reload_capture_failed"] is True
    assert payload["reload_capture_error"] == (
        "bridge_unreachable: Binary Ninja bridge instance 'keep-me' (pid 500) "
        "resolved for lifecycle commands only"
    )
    assert "could not list open targets before restarting keep-me" in captured.err


def test_session_restart_with_zero_open_targets_still_restarts(monkeypatch, capsys):
    # The only legitimate way to reach `loaded == []` at rc 0: list_targets
    # succeeded and simply returned no rows.
    from bn.transport import BridgeInstance
    old = type("FakeInstance", (), {
        "instance_id": "keep-me", "pid": 500,
        "socket_path": __import__("pathlib").Path("/tmp/old.sock"),
        "meta": {},
    })()
    new = BridgeInstance(
        pid=999, socket_path=__import__("pathlib").Path("/tmp/new.sock"),
        registry_path=__import__("pathlib").Path("/tmp/new.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="keep-me",
    )

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        return {"ok": True, "result": {}}

    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [old])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(bn.cli, "instance_selector", lambda i: getattr(i, "instance_id", ""))
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **kw: {"ok": True, "result": []},
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: True)
    spawned = {}
    def fake_spawn(instance_id=None, **kw):
        spawned["id"] = instance_id
        return new
    monkeypatch.setattr(bn.cli, "spawn_instance", fake_spawn)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == 0
    assert spawned["id"] == "keep-me"
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["restarted"] is True
    assert payload["loaded"] == []
    assert "reload_capture_failed" not in payload
    assert captured.err == ""


def test_doctor_text_marks_healthy_instance_ok(monkeypatch, tmp_path, capsys):
    install_dir = tmp_path / "install"
    source_dir = tmp_path / "source"
    install_dir.mkdir()
    source_dir.mkdir()
    (install_dir / "bridge.py").write_text("print('new build')\n", encoding="utf-8")
    (source_dir / "bridge.py").write_text("print('new build')\n", encoding="utf-8")

    fake_instance = type(
        "FakeInstance",
        (),
        {
            "pid": 123,
            "socket_path": tmp_path / "bridge.sock",
            "plugin_version": bn.cli.VERSION,
            "started_at": "2026-03-09T00:00:00+00:00",
        },
    )()

    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [fake_instance])
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: install_dir)
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source_dir)
    # Genuinely healthy: the loaded plugin_build_id matches what's on disk. The
    # doctor exit code is reachable-only (staleness is informational), but a
    # stale build id would still be a lie in a fixture meant to model a clean
    # install, so keep it matching regardless.
    matching_build_id = bn.cli.build_id_for_file(install_dir / "bridge.py")
    monkeypatch.setattr(
        bn.cli,
        "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **_kwargs: {
            "ok": True,
            "result": {
                "plugin_name": "bn_agent_bridge",
                "plugin_version": bn.cli.VERSION,
                "plugin_build_id": matching_build_id,
                "pid": 123,
                "socket_path": str(tmp_path / "bridge.sock"),
                "targets": [],
            },
        },
    )

    rc = bn.cli.main(["doctor"])

    assert rc == 0
    output = capsys.readouterr().out
    assert f"pid=123 plugin={bn.cli.VERSION} status=ok" in output
    assert "status=error" not in output


def test_doctor_names_engine_version(monkeypatch, tmp_path, capsys):
    """`bn doctor` must name the Binary Ninja build the bridge is driving, in both
    text and JSON. Nothing else in the tool's output does, so after a BN major
    upgrade there is no way to tell which engine produced a given result -- the
    same command can decode/analyze differently across majors."""
    install_dir = tmp_path / "install"
    source_dir = tmp_path / "source"
    install_dir.mkdir()
    source_dir.mkdir()
    (install_dir / "bridge.py").write_text("print('b')\n", encoding="utf-8")
    (source_dir / "bridge.py").write_text("print('b')\n", encoding="utf-8")

    fake_instance = type("FakeInstance", (), {
        "pid": 7, "socket_path": tmp_path / "bridge.sock",
        "plugin_version": bn.cli.VERSION, "started_at": "2026-03-09T00:00:00+00:00",
        "instance_id": "engine",
    })()
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [fake_instance])
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: install_dir)
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source_dir)
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **_kwargs: {
            "ok": True,
            "result": {
                "plugin_version": bn.cli.VERSION, "plugin_build_id": "b",
                "bn_version": "6.1.10638-dev", "bn_build_id": "256112377",
                "targets": [],
            },
        },
    )

    assert bn.cli.main(["doctor"]) == 0
    assert "binary ninja: 6.1.10638-dev (build 256112377)" in capsys.readouterr().out

    assert bn.cli.main(["doctor", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["instances"][0]["bn_version"] == "6.1.10638-dev"
    assert data["instances"][0]["bn_build_id"] == "256112377"


def test_doctor_json_carries_reachable_and_status(monkeypatch, tmp_path, capsys):
    """doctor --format json must carry the same health signal the text mode shows
    (reachable / status), so a scripted JSON health check can read it directly
    instead of re-deriving reachability from the absence of doctor.error. (L16)"""
    install_dir = tmp_path / "install"
    source_dir = tmp_path / "source"
    install_dir.mkdir()
    source_dir.mkdir()
    (install_dir / "bridge.py").write_text("print('b')\n", encoding="utf-8")
    (source_dir / "bridge.py").write_text("print('b')\n", encoding="utf-8")

    def _inst(pid, name):
        return type("FakeInstance", (), {
            "pid": pid, "socket_path": tmp_path / f"{name}.sock",
            "plugin_version": bn.cli.VERSION, "started_at": "2026-03-09T00:00:00+00:00",
            "instance_id": name,
        })()

    ok_inst, bad_inst = _inst(1, "ok"), _inst(2, "bad")
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [ok_inst, bad_inst])
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: install_dir)
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source_dir)

    def fake_send(instance, op, params=None, target=None, **_kwargs):
        if instance is ok_inst:
            return {"ok": True, "result": {
                "plugin_version": bn.cli.VERSION, "plugin_build_id": "b", "targets": []}}
        raise OSError("connection refused")

    monkeypatch.setattr(bn.cli, "_send_request_to_instance", fake_send)

    rc = bn.cli.main(["doctor", "--format", "json"])
    # #620(c): an unreachable instance makes the overall doctor exit nonzero,
    # so a scripted health check can trust the exit code alone.
    assert rc == 1
    data = json.loads(capsys.readouterr().out)
    by_pid = {i["pid"]: i for i in data["instances"]}
    assert by_pid[1]["reachable"] is True and by_pid[1]["status"] == "ok"
    assert by_pid[2]["reachable"] is False and by_pid[2]["status"] == "error"


def test_instance_flag_passed_to_send_request(monkeypatch, capsys):
    captured_instance_ids = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured_instance_ids.append(instance_id)
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "test.bndb"}]}
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    bn.cli.main(["--instance", "abc123", "function", "list"])

    assert "abc123" in captured_instance_ids


def test_instance_flag_on_subcommand(monkeypatch, capsys):
    captured_instance_ids = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured_instance_ids.append(instance_id)
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "test.bndb"}]}
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    bn.cli.main(["function", "list", "--instance", "abc123"])

    assert "abc123" in captured_instance_ids


def test_instance_flag_from_env(monkeypatch, capsys):
    captured_instance_ids = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured_instance_ids.append(instance_id)
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "test.bndb"}]}
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setenv("BN_INSTANCE", "env_inst")

    bn.cli.main(["function", "list"])

    assert "env_inst" in captured_instance_ids


def test_session_list_shows_instances(monkeypatch, capsys):
    from bn.transport import BridgeInstance

    fake_instances = [
        BridgeInstance(
            pid=111,
            socket_path=__import__("pathlib").Path("/tmp/a.sock"),
            registry_path=__import__("pathlib").Path("/tmp/a.json"),
            plugin_name="bn_agent_bridge",
            plugin_version="0.1.0",
            started_at="2026-01-01T00:00:00Z",
            meta={"project_roots": ["/workspace/project-a"]},
            instance_id="aaaa1111",
        ),
        BridgeInstance(
            pid=222,
            socket_path=__import__("pathlib").Path("/tmp/b.sock"),
            registry_path=__import__("pathlib").Path("/tmp/b.json"),
            plugin_name="bn_agent_bridge",
            plugin_version="0.1.0",
            started_at="2026-01-01T00:01:00Z",
            meta={},
            instance_id="bbbb2222",
        ),
    ]
    monkeypatch.setattr(bn.cli, "list_instances", lambda: fake_instances)

    rc = bn.cli.main(["session", "list", "--format", "json"])

    assert rc == 0
    stdout = capsys.readouterr().out
    parsed = json.loads(stdout)
    # #358: session/instance list now uses the {kind, items} envelope (with
    # total_rss_mb kept as an extra field).
    assert parsed["kind"] == "instances"
    assert len(parsed["items"]) == 2
    assert parsed["items"][0]["selector"] == "aaaa1111"
    assert parsed["items"][0]["instance_id"] == "aaaa1111"
    assert parsed["items"][0]["project_roots"] == ["/workspace/project-a"]
    assert parsed["items"][1]["instance_id"] == "bbbb2222"
    assert "rss_mb" in parsed["items"][0]
    assert "total_rss_mb" in parsed

    rc = bn.cli.main(
        ["session", "list", "-i", "bbbb2222", "--format", "json"]
    )
    assert rc == 0
    filtered = json.loads(capsys.readouterr().out)
    assert [item["instance_id"] for item in filtered["items"]] == ["bbbb2222"]


def test_session_status_polls_detached_load_job(monkeypatch, capsys):
    calls = []

    def fake_send_request(op, **kwargs):
        calls.append((op, kwargs))
        return {
            "ok": True,
            "result": {
                "kind": "load_jobs",
                "items": [
                    {
                        "job_id": "job123",
                        "state": "running",
                        "path": "/tmp/sample.bndb",
                    }
                ],
                "count": 1,
            },
        }

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(
        [
            "session",
            "status",
            "job123",
            "-i",
            "worker",
            "--format",
            "json",
        ]
    )

    assert rc == 0
    assert calls[0][0] == "load_status"
    assert calls[0][1]["params"] == {"job_id": "job123"}
    payload = json.loads(capsys.readouterr().out)
    assert payload["items"][0]["state"] == "running"


def test_detached_status_on_legacy_numeric_filename_uses_qualified_selector(fake_transport, capsys):
    row = {"filename": "/samples/2", "selector": "2", "view_id": "1", "target_id": "500:1:11"}
    job = {"state": "complete", "job_id": "job1", "path": row["filename"],
           "result": {"target": row, "targets": [row.copy()]}}
    fake_transport({"load_status": {"ok": True, "result": {"items": [job], "terminal": True}}})
    assert bn.cli.main(["session", "status", "job1", "-i", "lab"]) == 0
    assert "pass -t 500:1:11" in capsys.readouterr().out


def test_session_status_job_passes_through_machine_fields(monkeypatch, capsys):
    # The CLI must not re-derive or flatten the bridge's job verdict; whatever
    # top-level state/terminal/succeeded contract the bridge publishes is what
    # `--format json` hands the polling agent.
    def fake_send_request(op, **kwargs):
        return {
            "ok": True,
            "result": {
                "kind": "load_job",
                "job_id": "job123",
                "state": "complete",
                "terminal": True,
                "succeeded": True,
                "job": {"job_id": "job123", "state": "complete", "path": "/tmp/s.bndb"},
                "items": [{"job_id": "job123", "state": "complete", "path": "/tmp/s.bndb"}],
                "count": 1,
                "status_command": "bn -i worker session status job123",
            },
        }

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(
        ["session", "status", "job123", "-i", "worker", "--format", "json"]
    )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["job_id"] == "job123"
    assert payload["state"] == "complete"
    assert payload["terminal"] is True
    assert payload["succeeded"] is True
    assert payload["job"]["path"] == "/tmp/s.bndb"


def test_session_status_unknown_job_fails_loudly(monkeypatch, capsys):
    # A bad job id is an error, not an empty poll result: silently returning
    # "no jobs" would make a status loop spin until its own deadline.
    def fake_send_request(op, **kwargs):
        raise bn.transport.BridgeError("Unknown load job: nope")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "status", "nope", "-i", "worker"])

    assert rc != 0
    assert "Unknown load job: nope" in capsys.readouterr().err


def _job_status(state: str, *, succeeded=None) -> dict:
    terminal = state in ("complete", "failed")
    job = {"job_id": "job123", "state": state, "path": "/tmp/s.bndb",
           "error": "RuntimeError: Unable to open" if state == "failed" else None}
    return {"ok": True, "result": {
        "kind": "load_job", "job_id": "job123", "state": state, "terminal": terminal,
        "succeeded": succeeded if terminal else None, "job": job, "items": [job],
        "count": 1, "status_command": "bn -i worker session status job123"}}


@pytest.mark.parametrize("final,succeeded,rc_expected", [
    ("complete", True, 0), ("failed", False, 1)])
def test_session_status_wait_blocks_until_the_job_is_terminal_1036(
        monkeypatch, capsys, final, succeeded, rc_expected):
    """#1036 item 6: every agent wrote its own poll loop, and one grepped for a
    spelling that never matched and ran 8.5 minutes for a job done in two.
    `--wait` polls on the bridge's own `terminal` verdict and exits 0 when the
    job loaded, 1 when it failed."""
    import bn.commands.admin as admin

    replies = [_job_status("queued"), _job_status("running"),
               _job_status(final, succeeded=succeeded)]
    calls = []

    def fake_send_request(op, **kwargs):
        calls.append(op)
        return replies[min(len(calls), len(replies)) - 1]

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(admin, "_STATUS_WAIT_INTERVAL", 0.0)

    rc = bn.cli.main(["session", "status", "job123", "-i", "worker", "--wait",
                      "--format", "json"])

    assert rc == rc_expected
    assert calls == ["load_status"] * 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == final and payload["waited"]["timed_out"] is False


def test_session_status_wait_gives_up_at_its_timeout_1036(monkeypatch, capsys):
    import bn.commands.admin as admin

    monkeypatch.setattr(bn.cli, "send_request", lambda op, **kw: _job_status("running"))
    monkeypatch.setattr(admin, "_STATUS_WAIT_INTERVAL", 0.01)

    rc = bn.cli.main(["session", "status", "job123", "-i", "worker", "--wait",
                      "--timeout", "0.05"])

    assert rc == 1
    out = capsys.readouterr().out
    assert "job123  running  /tmp/s.bndb" in out
    assert "wait: timed out after" in out


@pytest.mark.parametrize("argv,message", [
    (["session", "status", "-i", "worker", "--wait"], "--wait needs a job id"),
    (["session", "status", "job123", "-i", "worker", "--timeout", "5"],
     "--timeout applies only with --wait"),
])
def test_session_status_wait_refuses_what_it_cannot_wait_for(monkeypatch, capsys, argv, message):
    monkeypatch.setattr(bn.cli, "send_request",
                        lambda op, **kw: pytest.fail("no request expected"))
    assert bn.cli.main(argv) == 2
    assert message in capsys.readouterr().err


class _FakeClock:
    """A `time` stand-in for `admin.time`: `sleep` advances `monotonic`."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.mark.parametrize("polls_before_done,expected_lines,status_command", [
    # 2 s polls, 30 s notice cadence: 40 polls span two intervals, 5 span none.
    (40, 2, "bn -i worker session status job123"), (5, 0, "bn -i worker session status job123"),
    # A bridge that cannot name itself sends no command; the CLI spells it
    # with the instance this call was routed to.
    (40, 2, None),
])
def test_session_status_wait_reports_progress_on_stderr_1058(
        monkeypatch, capsys, polls_before_done, expected_lines, status_command):
    """#1058 item 6: a 54-second `--wait` left stderr empty. It now prints the
    same `bn: still loading …` line a foreground start prints, on the same
    cadence, and nothing at all when the wait ends inside the first interval.
    The hint in it is a command that runs as printed: `session status` needs
    `-i`, so a bare `session status <job>` exited 2 when pasted."""
    import re
    import shlex

    import bn.commands.admin as admin

    clock = _FakeClock()
    monkeypatch.setattr(admin, "time", clock)
    polls = []

    def fake_send_request(op, **kwargs):
        polls.append(clock.now)
        done = len(polls) > polls_before_done
        reply = _job_status("complete" if done else "running", succeeded=True if done else None)
        reply["result"]["status_command"] = status_command
        return reply

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "status", "job123", "-i", "worker", "--wait"])

    captured = capsys.readouterr()
    assert rc == 0
    lines = [line for line in captured.err.splitlines() if line.startswith("bn: still loading")]
    assert len(lines) == expected_lines, captured.err
    for line in lines:
        assert line.startswith("bn: still loading /tmp/s.bndb (")
        [command] = re.findall(r"`(bn [^`]+)`", line)
        parsed = bn.cli.build_parser().parse_args(shlex.split(command)[1:])
        assert (parsed.instance, parsed.job_id, parsed.wait) == ("worker", "job123", False)
    assert "still loading" not in captured.out
    if lines:
        # Elapsed stamps are the real cadence, not a count of polls.
        stamps = [int(line.split("(")[1].split("s")[0]) for line in lines]
        assert stamps[0] >= 30 and stamps[1] >= 60 and stamps[1] - stamps[0] >= 30


def test_foreground_session_start_reports_a_long_load_on_stderr_1036(monkeypatch, capsys):
    """#1036 item 6: a foreground start of a large binary printed nothing for
    four minutes. A stderr line every interval says it is still working;
    stdout stays the command's result."""
    import threading

    import bn.commands.admin as admin

    release = threading.Event()
    instance = types.SimpleNamespace(
        instance_id="w1", pid=1, socket_path="/tmp/w1.sock", meta={})

    def fake_send_request(op, **kwargs):
        if op == "load_binary":
            release.wait(0.3)
            return {"ok": True, "result": {
                "loaded": True, "path": kwargs["params"]["path"],
                "targets": [{"selector": "big", "target_id": "1:1:1"}],
                "target": {"selector": "big", "target_id": "1:1:1"}, "notes": []}}
        return {"ok": True, "result": {"associated": [], "skipped": []}}

    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id: instance)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(admin, "_START_PROGRESS_INTERVAL", 0.05)
    monkeypatch.setattr(admin, "_instance_source_dir", lambda inst: None)

    rc = bn.cli.main(["session", "start", "/tmp/big", "--instance-id", "w1"])

    captured = capsys.readouterr()
    assert rc == 0
    assert "bn: still loading /tmp/big (" in captured.err
    assert "still loading" not in captured.out
    assert "target: big   (pass -t big; id 1:1:1)" in captured.out


@pytest.mark.parametrize("flag", ["--instance", "--instance-id"])
def test_session_stop_accepts_instance_flag(monkeypatch, capsys, flag):
    # #456: after threading --instance through every command, cleanup naturally
    # tries `session stop --instance <id>`; accept it as an alias for the positional.
    seen = {}

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False):
        seen["op"] = op
        seen["instance_id"] = instance_id
        return {"ok": True, "result": {}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [])

    rc = bn.cli.main(["session", "stop", flag, "abc123", "--format", "json"])
    assert rc == 0
    assert seen["op"] == "shutdown" and seen["instance_id"] == "abc123"


def test_session_stop_requires_an_instance_id(monkeypatch, capsys):
    # Neither positional nor --instance -> a clean error, not a crash.
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [])
    rc = bn.cli.main(["session", "stop"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "instance id" in err.lower()


def test_session_stop_sends_shutdown(monkeypatch, capsys):
    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        assert op == "shutdown"
        assert instance_id == "abc123"
        return {"ok": True, "result": {"shutting_down": True}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "stop", "abc123", "--format", "json"])

    assert rc == 0
    stdout = capsys.readouterr().out
    parsed = json.loads(stdout)
    assert parsed["stopped"] is True
    assert parsed["instance_id"] == "abc123"


@pytest.mark.parametrize("argv", [
    ["-i", "named", "session", "start"],
    ["session", "start", "--instance", "named"],
])
def test_session_start_rejects_global_instance_selector(monkeypatch, capsys, argv):
    monkeypatch.setattr(
        bn.cli,
        "spawn_instance",
        lambda *args, **kwargs: pytest.fail("session start spawned random instance"),
    )

    rc = bn.cli.main([*argv, "/bin/ls"])

    assert rc == 2
    error = capsys.readouterr().err
    assert "--instance-id named" in error
    assert "does not name" in error


def test_session_start_spawns_instance(monkeypatch, capsys):
    from bn.transport import BridgeInstance

    fake_inst = BridgeInstance(
        pid=999,
        socket_path=__import__("pathlib").Path("/tmp/test.sock"),
        registry_path=__import__("pathlib").Path("/tmp/test.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={},
        instance_id="test1234",
    )
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None: fake_inst)
    monkeypatch.setattr(
        bn.cli,
        "send_request",
        lambda op, **kwargs: {
            "ok": True,
            "result": {
                "instance_id": "test1234",
                "associated": [os.getcwd()],
                "skipped": [],
            },
        },
    )

    rc = bn.cli.main(["session", "start", "--format", "json"])

    assert rc == 0
    stdout = capsys.readouterr().out
    parsed = json.loads(stdout)
    assert parsed["instance_id"] == "test1234"
    assert parsed["pid"] == 999


def _fake_instance(instance_id):
    from bn.transport import BridgeInstance
    import pathlib
    return BridgeInstance(
        pid=999,
        socket_path=pathlib.Path("/tmp/test.sock"),
        registry_path=pathlib.Path("/tmp/test.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={},
        instance_id=instance_id,
    )


def test_session_start_associates_project_and_forwards_workdir(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(
        bn.cli, "spawn_instance", lambda instance_id=None: _fake_instance("m1")
    )
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False):
        calls.append((op, params))
        if op == "associate_project_roots":
            return {
                "ok": True,
                "result": {
                    "instance_id": "m1",
                    "associated": [str(tmp_path)],
                    "skipped": [],
                },
            }
        return {
            "ok": True,
            "result": {
                "path": params.get("path"),
                "loaded": True,
                "targets": [{"selector": "x.bndb"}],
            },
        }

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main([
        "session", "start", str(tmp_path / "x.bndb"), "--format", "json"
    ])

    assert rc == 0
    assert calls[0] == ("associate_project_roots", {"roots": [str(tmp_path)]})
    load = next(params for op, params in calls if op == "load_binary")
    assert load["workdir"] == str(tmp_path)
    assert "no_marker" not in load
    assert json.loads(capsys.readouterr().out)["project_roots"] == [str(tmp_path)]


def test_session_start_text_mode_shows_associated_projects(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(
        bn.cli, "spawn_instance", lambda instance_id=None: _fake_instance("m1")
    )
    monkeypatch.chdir(tmp_path)

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False):
        if op == "associate_project_roots":
            return {
                "ok": True,
                "result": {
                    "instance_id": "m1",
                    "associated": [str(tmp_path)],
                    "skipped": [],
                },
            }
        return {
            "ok": True,
            "result": {
                "path": params.get("path"),
                "loaded": True,
                "targets": [{"selector": "x.bndb"}],
            },
        }

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "start", str(tmp_path / "x.bndb")])

    assert rc == 0
    assert f"projects: {tmp_path}" in capsys.readouterr().out


def test_session_start_text_mode_shows_association_error(monkeypatch, capsys):
    monkeypatch.setattr(
        bn.cli, "spawn_instance", lambda instance_id=None: _fake_instance("m2")
    )

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False):
        if op == "associate_project_roots":
            raise bn.cli.BridgeError("bridge is shutting down")
        raise AssertionError(f"unexpected op {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "start"])

    assert rc == 1
    out = capsys.readouterr().out
    assert "project association error: bridge is shutting down" in out
    assert "pass -i m2" in out


def test_session_start_partial_failure_keeps_bridge_but_exits_nonzero(monkeypatch, capsys):
    from bn.transport import BridgeInstance

    fake_inst = BridgeInstance(
        pid=999,
        socket_path=__import__("pathlib").Path("/tmp/test.sock"),
        registry_path=__import__("pathlib").Path("/tmp/test.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={},
        instance_id="half",
    )
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None: fake_inst)

    ops = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        ops.append(op)
        if op == "associate_project_roots":
            return {
                "ok": True,
                "result": {"instance_id": "half", "associated": [], "skipped": []},
            }
        if op == "load_binary":
            if "good" in params["path"]:
                return {"ok": True, "result": {"path": params["path"], "loaded": True, "targets": [{"selector": "good.so"}]}}
            # Malformed success (no open target) -- NOT a transport-level
            # BridgeError -- this is the branch whose error text used to
            # predict teardown the bridge never actually performs.
            return {"ok": True, "result": {"path": params["path"], "loaded": True, "targets": []}}
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "start", "/tmp/good.so", "/tmp/bad.so", "--format", "json"])

    # One binary loaded, so the bridge stays up, but the failure still surfaces.
    assert rc == 1
    assert "shutdown" not in ops
    parsed = json.loads(capsys.readouterr().out)
    assert "stopped" not in parsed
    bad_error = next(
        item["error"] for item in parsed["loaded"] if item["path"].endswith("bad.so")
    )
    # The bridge survives partial success -- the per-binary error text must
    # not predict a teardown that never happens.
    assert "will be stopped" not in bad_error
    assert "stopped" not in bad_error


def test_close_ignores_sticky_target_pin(fake_transport, monkeypatch, capsys):
    # A sticky pin must NOT pick which target a bare `close` tears down, and a
    # stale pin must not make cleanup fail. The pin is dropped and the bare
    # selector then resolves like any target-required command: with a single
    # open target it closes that one (#664 -- it no longer means close-all).
    calls = fake_transport({
        "list_targets": {
            "ok": True,
            "result": [{"target_id": "123:1:7", "selector": "foo.bndb"}],
        },
        "close_binary": {"ok": True, "result": {"closed": []}},
    })
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"target": "stale_pin"})

    rc = bn.cli.main(["close", "--format", "text"])

    assert rc == 0
    assert [c["op"] for c in calls] == ["list_targets", "close_binary"]
    assert calls[-1]["target"] == "123:1:7"  # pin dropped, single target pinned by id
    assert "all" not in (calls[-1]["params"] or {})


def test_close_with_sticky_pin_under_multiple_targets_refuses(fake_transport, monkeypatch, capsys):
    # #664: the sticky pin is still dropped for `close`, but under multiple open
    # targets that bare selector now REFUSES with the --target hint instead of
    # falling through to a close-all. Nothing is closed.
    calls = fake_transport({
        "list_targets": {
            "ok": True,
            "result": [
                {"target_id": "123:1:7", "selector": "alpha.so", "view_id": "1"},
                {"target_id": "123:2:9", "selector": "beta.so", "view_id": "2"},
            ],
        },
        "close_binary": {"ok": True, "result": {"closed": []}},
    })
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"target": "alpha.so"})

    rc = bn.cli.main(["close", "--format", "text"])

    assert rc == 2
    assert [c["op"] for c in calls] == ["list_targets"]
    err = capsys.readouterr().err
    assert "requires --target when multiple targets are open" in err
    assert "alpha.so" in err and "beta.so" in err


def test_instance_use_writes_state(tmp_session, monkeypatch, capsys):
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [_fake_bridge_instance("abc123")])

    rc = bn.cli.main(["instance", "use", "abc123"])

    assert rc == 0
    state = bn.session_state.read()
    assert state["instance_id"] == "abc123"
    assert capsys.readouterr().out.strip() == "instance: abc123"


def test_instance_use_clears_stale_target_pin_on_switch(tmp_session, monkeypatch, capsys):
    # #368 facet 3: switching to a DIFFERENT instance clears the target pin (it
    # belonged to the old instance) so a coincidentally matching selector in the
    # new instance can't silently resolve a bare command to a different target.
    bn.session_state.update(instance_id="old", target="recv_daemon")
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [_fake_bridge_instance("new1")])

    rc = bn.cli.main(["instance", "use", "new1"])

    assert rc == 0
    state = bn.session_state.read()
    assert state["instance_id"] == "new1"
    assert state.get("target") is None          # stale pin cleared
    assert "cleared stale target pin" in capsys.readouterr().out


def test_instance_use_preserves_a_new_target_pinned_while_waiting_for_the_lock(
    tmp_session, monkeypatch, capsys
):
    bn.session_state.update(instance_id="old", target="app")
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [_fake_bridge_instance("new1")])
    flock = bn.session_state.fcntl.flock

    def competing_switch(fd, op):
        # Another writer gets the lock first and sets both pins. Our switch
        # is now a re-pin, even though the CLI started on the old instance.
        monkeypatch.setattr(bn.session_state.fcntl, "flock", flock)
        bn.session_state.update(instance_id="new1", target="chosen")
        return flock(fd, op)

    monkeypatch.setattr(bn.session_state.fcntl, "flock", competing_switch)
    assert bn.cli.main(["instance", "use", "new1"]) == 0
    assert bn.session_state.read()["target"] == "chosen"
    assert "cleared stale target pin" not in capsys.readouterr().out


def test_instance_use_keeps_target_pin_on_same_instance(tmp_session, monkeypatch, capsys):
    # Re-pinning the SAME instance keeps the target pin (not a switch).
    bn.session_state.update(instance_id="same1", target="recv_daemon")
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [_fake_bridge_instance("same1")])

    rc = bn.cli.main(["instance", "use", "same1"])

    assert rc == 0
    assert bn.session_state.read().get("target") == "recv_daemon"


def test_instance_use_keeps_target_pin_when_no_prior_instance(tmp_session, monkeypatch, capsys):
    # #368 review (MED): with a target pin but NO prior instance pin (prev_instance
    # is None), pinning an instance must NOT clear the target pin -- that is a first
    # pin, not a switch FROM a different instance. (None != resolved would wrongly
    # trip the stale-pin clear.)
    bn.session_state.update(target="recv_daemon")          # target pin, no instance pin
    assert bn.session_state.read().get("instance_id") is None
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [_fake_bridge_instance("first1")])

    rc = bn.cli.main(["instance", "use", "first1"])

    assert rc == 0
    state = bn.session_state.read()
    assert state["instance_id"] == "first1"
    assert state.get("target") == "recv_daemon"            # pin kept (not a switch)
    assert "cleared stale target pin" not in capsys.readouterr().out


def test_instance_use_default_pins_gui_bridge(tmp_session, monkeypatch, capsys):
    # The fixed GUI bridge has instance_id=None and selector "default". Storing
    # the raw None made session_state.update() DELETE the pin, so the pin
    # silently vanished. `bn instance use default` must persist "default" so
    # later bare commands resolve to the GUI bridge (#93).
    gui = _fake_bridge_instance("gui")
    object.__setattr__(gui, "instance_id", None)  # GUI bridge: id is None
    named = _fake_bridge_instance("headless1")
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [gui, named])

    rc = bn.cli.main(["instance", "use", "default"])

    assert rc == 0
    state = bn.session_state.read()
    assert state.get("instance_id") == "default"  # pin persisted, not deleted
    assert capsys.readouterr().out.strip() == "instance: default"


def test_instance_use_rejects_unknown_id(tmp_session, monkeypatch, capsys):
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [_fake_bridge_instance("abc123")])

    rc = bn.cli.main(["instance", "use", "not-running"])

    assert rc == 2
    assert "No running bridge instance" in capsys.readouterr().err
    assert bn.session_state.read() == {}


def test_instance_clear_removes_state(tmp_session, monkeypatch, capsys):
    bn.session_state.update(instance_id="abc123")
    assert bn.session_state.read()["instance_id"] == "abc123"

    rc = bn.cli.main(["instance", "clear"])

    assert rc == 0
    assert "instance_id" not in bn.session_state.read()
    assert capsys.readouterr().out.strip() == "cleared"


def test_sticky_instance_fills_when_flag_absent(tmp_session, monkeypatch):
    bn.session_state.update(instance_id="sticky_inst")

    captured = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured.append(instance_id)
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1", "selector": "x"}]}
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    bn.cli.main(["function", "list"])

    assert "sticky_inst" in captured


def test_cli_instance_flag_overrides_sticky(tmp_session, monkeypatch):
    bn.session_state.update(instance_id="sticky_inst")

    captured = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured.append(instance_id)
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1", "selector": "x"}]}
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    bn.cli.main(["--instance", "explicit", "function", "list"])

    assert "explicit" in captured
    assert "sticky_inst" not in captured


def test_env_var_overrides_sticky_instance(tmp_session, monkeypatch):
    bn.session_state.update(instance_id="sticky_inst")
    monkeypatch.setenv("BN_INSTANCE", "env_inst")

    captured = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured.append(instance_id)
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1", "selector": "x"}]}
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    bn.cli.main(["function", "list"])

    assert "env_inst" in captured
    assert "sticky_inst" not in captured


def test_sticky_target_fills_when_flag_absent(tmp_session, monkeypatch):
    bn.session_state.update(target="pam_qnx.so.2")

    captured = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured.append(target)
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    bn.cli.main(["function", "list"])

    assert "pam_qnx.so.2" in captured


def test_cli_target_flag_overrides_sticky(tmp_session, monkeypatch):
    bn.session_state.update(target="sticky_tgt")

    captured = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured.append(target)
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    bn.cli.main(["function", "list", "-t", "explicit_tgt"])

    assert "explicit_tgt" in captured
    assert "sticky_tgt" not in captured


def test_session_state_survives_subdir_navigation(tmp_session, monkeypatch):
    # Mark tmp_session as a project root via .git, then descend into subdirs.
    (tmp_session / ".git").mkdir()
    bn.session_state.update(target="pam_qnx.so.2")

    sub = tmp_session / "src" / "deep"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)

    assert bn.session_state.read()["target"] == "pam_qnx.so.2"


def test_malformed_session_state_treated_as_empty(tmp_session):
    from bn.paths import session_state_path, sessions_dir

    sessions_dir().mkdir(parents=True, exist_ok=True)
    session_state_path().write_text("{not json")

    assert bn.session_state.read() == {}


def test_session_list_marks_sticky(tmp_session, monkeypatch, capsys):
    monkeypatch.setattr(
        bn.cli, "list_instances",
        lambda: [_fake_bridge_instance("aaaa1111"), _fake_bridge_instance("bbbb2222", pid=222)],
    )
    bn.session_state.update(instance_id="aaaa1111")

    rc = bn.cli.main(["session", "list", "--format", "json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    by_id = {entry["instance_id"]: entry for entry in parsed["items"]}
    assert by_id["aaaa1111"].get("sticky") is True
    assert "sticky" not in by_id["bbbb2222"]


@pytest.mark.parametrize("result", [None, {"items": [{"selector": "demo"}]}])
@pytest.mark.parametrize("fmt", ["text", "json"])
def test_target_list_rejects_non_list_result(fake_transport, capsys, result, fmt):
    fake_transport({"list_targets": {"ok": True, "result": result}})
    assert bn.cli.main(["target", "list", "--format", fmt]) == 2
    captured = capsys.readouterr()
    assert "malformed list_targets result" in captured.err
    if fmt == "json":
        error = json.loads(captured.out)
        assert error["error"] == captured.err.strip()
        assert "items" not in error and "total" not in error
    else:
        assert not captured.out


def test_target_list_marks_sticky(tmp_session, fake_transport, capsys):
    fake_transport({
        "list_targets": {
            "ok": True,
            "result": [
                {"target_id": "1", "selector": "foo.so", "filename": "/p/foo.so"},
                {"target_id": "2", "selector": "bar.so", "filename": "/p/bar.so"},
            ],
        }
    })
    bn.session_state.update(target="foo.so")

    rc = bn.cli.main(["target", "list", "--format", "json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    # #358: target list now uses the {kind, items} envelope.
    assert parsed["kind"] == "targets"
    assert parsed["total"] == parsed["returned"] == 2
    assert parsed["offset"] == 0 and parsed["has_more"] is False
    assert set(parsed["row_fields"]) == {"target_id", "selector", "filename"}
    assert set(parsed["row_fields_optional"]) == {"sticky"}
    by_sel = {entry["selector"]: entry for entry in parsed["items"]}
    assert by_sel["foo.so"].get("sticky") is True
    assert "sticky" not in by_sel["bar.so"]


def test_target_list_empty_schema_matches_bridge_rows_even_with_one_pin(
    tmp_session, fake_transport, capsys, monkeypatch,
):
    from _bridge_fakes import _FakeFileBV, _load_bridge

    bridge = _load_bridge(monkeypatch)
    view = _FakeFileBV("/proj/sample.bndb")
    monkeypatch.setattr(bridge, "_collect_open_views_state", lambda strict=False: ([view], True))
    rows = bridge.TargetManager().refresh()
    expected = set(rows[0])
    bn.session_state.update(target="sample.bndb")

    for items in ([], rows):
        fake_transport({"list_targets": {"ok": True, "result": items}})
        assert bn.cli.main(["target", "list", "--format", "json"]) == 0
        page = json.loads(capsys.readouterr().out)
        assert page["total"] == page["returned"] == len(items)
        assert page["offset"] == 0 and page["has_more"] is False
        assert set(page["row_fields"]) == expected
        assert set(page["row_fields_optional"]) == {"sticky"}
        if items:
            assert page["items"][0]["sticky"] is True


def test_stale_sticky_instance_emits_hint(tmp_session, monkeypatch, capsys):
    bn.session_state.update(instance_id="dead_inst")

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        from bn.transport import BridgeError as _BE
        raise _BE(f"No bridge instance found with id: {instance_id}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["function", "list", "--format", "json"])
    captured = capsys.readouterr()
    err = captured.err

    assert rc == 2
    assert "No bridge instance found with id: dead_inst" in err
    assert "this project's sticky pin" in err
    assert "Pass -i <instance>" in err and "bn session list" in err
    assert "if no one else uses this project root, clear it with `bn instance clear`" in err
    assert json.loads(captured.out)["error"] == err.strip()


def test_sticky_hint_on_failed_contact(tmp_session, monkeypatch, capsys):
    """Bridge stopped mid-flight surfaces a transport error, not a registry miss."""
    bn.session_state.update(instance_id="dying_inst")

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        from bn.transport import BridgeError as _BE
        raise _BE(
            "Failed to contact Binary Ninja bridge pid 17881 at /tmp/x.sock: "
            "[Errno 104] Connection reset by peer"
        )

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["target", "list"])
    err = capsys.readouterr().err

    assert rc == 2
    assert "Failed to contact" in err
    assert "bn instance clear" in err


def test_sticky_hint_on_bridge_timeout(tmp_session, monkeypatch, capsys):
    bn.session_state.update(instance_id="slow_inst")

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        from bn.transport import BridgeError as _BE
        raise _BE(
            "Timed out waiting for Binary Ninja bridge pid 9999 at /tmp/x.sock after 30.0s"
        )

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["target", "list"])
    err = capsys.readouterr().err

    assert rc == 2
    assert "Timed out" in err
    assert "bn instance clear" in err


def test_sticky_hint_skipped_for_unrelated_errors(tmp_session, monkeypatch, capsys):
    """Bridge-side analysis errors must not get the sticky-clear hint."""
    bn.session_state.update(instance_id="alive_inst")

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        from bn.transport import BridgeError as _BE
        raise _BE("Function not found: nonexistent_symbol")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["function", "info", "nonexistent_symbol"])
    err = capsys.readouterr().err

    assert rc == 2
    assert "Function not found" in err
    assert "bn instance clear" not in err


def test_session_start_no_bndb_propagates_to_each_load(monkeypatch, tmp_path):
    from bn.transport import BridgeInstance
    import pathlib

    a = tmp_path / "a"
    a.write_bytes(b"")
    b = tmp_path / "b"
    b.write_bytes(b"")

    fake_inst = BridgeInstance(
        pid=999,
        socket_path=pathlib.Path("/tmp/test.sock"),
        registry_path=pathlib.Path("/tmp/test.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={},
        instance_id="test1234",
    )
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None: fake_inst)

    captured = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False):
        if op == "associate_project_roots":
            return {
                "ok": True,
                "result": {
                    "instance_id": "test1234",
                    "associated": [str(tmp_path)],
                    "skipped": [],
                },
            }
        captured.append(dict(params or {}))
        return {
            "ok": True,
            "result": {
                "loaded": True,
                "path": params["path"],
                "notes": [],
                "targets": [{"selector": pathlib.Path(params["path"]).name}],
            },
        }

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    rc = bn.cli.main(["session", "start", "--no-bndb", str(a), str(b)])

    assert rc == 0
    assert len(captured) == 2
    assert all(item["prefer_bndb"] is False for item in captured)
    assert {item["path"] for item in captured} == {str(a), str(b)}


def test_admin_text_renderer_failure_becomes_clean_error(monkeypatch, capsys):
    # Admin commands build their result locally and render it WITHOUT going
    # through _call, so they must apply the SAME malformed-result guard _call has
    # (#101): a text renderer that raises must surface a clean BridgeError
    # (exit 2) pointing at --format json, never a raw traceback.
    import bn.commands.admin as admin

    monkeypatch.setattr(bn.cli, "list_instances", lambda: [])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    def _boom(_value):
        raise ValueError("simulated malformed bridge result")

    monkeypatch.setattr(admin, "_render_session_list_text", _boom)

    rc = bn.cli.main(["session", "list"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--format json" in err


@pytest.mark.parametrize("source", ["flag", "env", "pin"])
def test_instance_gc_never_sweeps_another_instances_files(tmp_session, monkeypatch, capsys, source):
    import bn.transport as transport

    directory = transport.instances_dir()
    directory.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(transport, "_process_running", lambda pid: False)
    monkeypatch.setattr(transport, "path_has_bound_socket", lambda path: False)
    other_socket = directory / "second.sock"
    other_socket.touch()
    for name in ("first", "second"):
        (directory / f"{name}.log").write_text("crash output")
        (directory / f"{name}.last_used").write_text("123")
        # Even the stale first registry points to the *other* socket.
        (directory / f"{name}.json").write_text(json.dumps({
            "instance_id": name, "pid": 123, "socket_path": str(other_socket),
        }))
    argv = ["instance", "gc", "--format", "json"]
    if source == "flag":
        argv[:0] = ["-i", "first"]
    elif source == "env":
        monkeypatch.setenv("BN_INSTANCE", "first")
    else:
        bn.session_state.update(instance_id="first")
    before = _install_disk_snapshot(directory)
    assert bn.cli.main([*argv, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] is True
    assert preview["instance_id"] == "first"
    assert preview["candidate_count"] == 3
    assert preview["removed"] == []
    assert _install_disk_snapshot(directory) == before

    assert bn.cli.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["instance_id"] == "first"
    assert report["dry_run"] is False
    assert report["removed"] == preview["candidates"]
    assert set(report["removed"]) == {
        str(directory / f"first.{ext}") for ext in ("json", "log", "last_used")
    }
    assert not list(directory.glob("first.*"))
    assert {p.name for p in directory.glob("second.*")} == {
        "second.json", "second.sock", "second.log", "second.last_used",
    }


def test_instance_gc_dry_run_text_names_candidates_without_reaping(tmp_session, capsys):
    directory = tmp_session / "instances"
    directory.mkdir(exist_ok=True)
    log = directory / "worker.log"
    log.write_text("diagnostic")
    assert bn.cli.main(["-i", "worker", "instance", "gc", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "gc (worker): dry run, would remove 1 file" in out
    assert str(log) in out and "reaped" not in out
    assert log.read_text() == "diagnostic"


@pytest.mark.parametrize("fmt", ["text", "json"])
@pytest.mark.parametrize("explicit_out", [False, True])
def test_instance_gc_dry_run_never_spills_or_prunes(
    tmp_session, monkeypatch, capsys, fmt, explicit_out,
):
    monkeypatch.setenv("BN_SPILL_TOKENS", "1")
    monkeypatch.setenv("BN_SPILL_RETENTION_DAYS", "1")
    monkeypatch.setattr("bn.output._spill_pruned", False)
    spills = tmp_session / "spills"
    expired = spills / "20000101" / "report.txt"
    expired.parent.mkdir(parents=True)
    expired.write_text("previous report")
    before = _install_disk_snapshot(spills)
    log = tmp_session / "instances" / "worker.log"
    log.parent.mkdir(exist_ok=True)
    log.write_text("diagnostic")
    argv = ["-i", "worker", "instance", "gc", "--dry-run", "--format", fmt]
    destination = tmp_session / "preview"
    if explicit_out:
        argv.extend(["--out", str(destination)])

    assert bn.cli.main(argv) == 0
    assert _install_disk_snapshot(spills) == before
    stdout = capsys.readouterr().out
    if explicit_out:
        assert str(destination) in stdout
    report = destination.read_text() if explicit_out else stdout
    if fmt == "json":
        assert json.loads(report)["candidates"] == [str(log)]
    else:
        assert "dry run" in report and str(log) in report


def test_instance_gc_dry_run_reports_unknown_socket_binding(tmp_session, monkeypatch, capsys):
    directory = tmp_session / "instances"
    directory.mkdir(exist_ok=True)
    registry = directory / "worker.json"
    sock = directory / "worker.sock"
    sock.touch()
    registry.write_text(json.dumps({
        "pid": 123, "instance_id": "worker", "socket_path": str(sock),
    }))
    monkeypatch.setattr("bn.transport._process_running", lambda pid: False)
    monkeypatch.setattr("bn.transport.path_has_bound_socket", lambda path: None)
    assert bn.cli.main(["instance", "gc", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "incomplete preview" in out and "socket binding unknown" in out
    assert str(registry) in out and registry.exists() and sock.exists()


def test_instance_gc_empty_selector_does_not_widen_cleanup(tmp_session, capsys):
    directory = tmp_session / "instances"
    directory.mkdir(exist_ok=True)
    log = directory / "worker.log"
    log.write_text("diagnostic")
    assert bn.cli.main(["-i", "", "instance", "gc"]) == 2
    assert "non-empty" in capsys.readouterr().err
    assert log.read_text() == "diagnostic"


def test_instance_gc_json_carries_counts(monkeypatch, capsys):
    summary = {
        "live_instances": 0, "registries_purged": 0,
        "logs_removed": 0, "sockets_removed": 0, "last_used_removed": 0,
        "removed": [],
    }
    monkeypatch.setattr(bn.cli, "gc_instances", lambda instance_id, *, dry_run: summary)

    rc = bn.cli.main(["instance", "gc", "--format", "json"])

    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["logs_removed"] == 0
    assert data["live_instances"] == 0


def test_instance_gc_reports_summary_text(monkeypatch, capsys):
    # #80: `bn instance gc` reaps dead-instance cache litter and reports counts.
    monkeypatch.setattr(bn.cli, "gc_instances", lambda instance_id, *, dry_run: {
        "live_instances": 2, "registries_purged": 1,
        "logs_removed": 147, "sockets_removed": 3, "last_used_removed": 2,
        "removed": ["x"],
    })

    rc = bn.cli.main(["instance", "gc"])

    assert rc == 0
    out = capsys.readouterr().out
    # The WHOLE line, so a malformed fragment (a missing comma between the new
    # sidecar count and the registry count) cannot pass on a substring (#733 F6).
    assert out.strip() == (
        "gc: reaped 147 logs, 3 orphan sockets, 2 last-used sidecars, "
        "1 dead registry (2 live instances kept)"
    )
    assert "Traceback" not in out


# --- #276 Option 2: machine-readable capability index -----------------------

def test_capabilities_json_index_is_registry_derived(capsys):
    # A structured, registry-derived command->purpose->prefer-when index an
    # agent reads once to route. Local command -- no bridge/target required.
    rc = bn.cli.main(["capabilities", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)

    assert data["kind"] == "capabilities"
    items = data["items"]
    assert items and data["count"] == len(items)
    for it in items:
        assert {"command", "group", "help", "requires_target",
                "default_format", "prefer_when", "see_also"} <= set(it.keys())

    by_cmd = {it["command"]: it for it in items}
    # the overlaps the issue calls out are present and cross-linked
    assert "exact" in by_cmd["callsites"]["prefer_when"].lower()
    assert "xrefs" in by_cmd["callsites"]["see_also"]
    assert "callsites" in by_cmd["xrefs"]["see_also"]
    assert "function search" in by_cmd["function list"]["see_also"]
    assert "function list" in by_cmd["function search"]["see_also"]


def test_capabilities_advertise_each_commands_output_surface(capsys):
    """#1125: plan a bounded read without trying flags against a live target."""
    assert bn.cli.main(["capabilities", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)["items"]
    output = {row["command"]: row["output"] for row in rows}

    assert output["sections"] == {
        "formats": ["json", "text", "ndjson"], "out": True,
        "estimate_output": True, "paged": True, "slice_flags": ["--limit", "--offset"],
    }
    # The exports group cannot accept an estimate before the leaf command.
    assert not output["exports"]["estimate_output"]
    assert output["exports list"]["estimate_output"]
    assert not output["types declare"]["estimate_output"]
    assert output["decompile"]["slice_flags"] == ["--lines"]
    assert "--count" in output["disasm"]["slice_flags"]
    assert not output["disasm"]["paged"]  # --limit is an alias, not paging
    assert "--count" not in output["strings"]["slice_flags"]
    assert "--summary" not in output["imports"]["slice_flags"]

    parser = bn.cli.build_parser()
    for command, controls in output.items():
        sub = bn.cli._selected_parser_for_argv(parser, command.split())
        accepts = bn.cli._known_option_strings(sub)
        assert controls["estimate_output"] == ("--estimate-output" in accepts), command
        assert controls["out"] == ("--out" in accepts), command
        assert controls["paged"] == ({"--limit", "--offset"} <= accepts), command
        assert set(controls["slice_flags"]) <= accepts, command


def test_capabilities_mutation_formats_match_unflagged_results(fake_transport, capsys):
    """#1159: agents use the catalog to choose a parser for committed results."""
    assert bn.cli.main(["capabilities", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)["items"]
    formats = {row["command"]: row["default_format"] for row in rows}
    for command, operands, op in [
        ("comment set", ["0x1234", "note"], "set_comment"),
        ("comment delete", ["0x1234"], "delete_comment"),
        ("symbol rename", ["old", "new"], "rename_symbol"),
        ("rename", ["old", "new"], "rename_symbol"),
        ("proto set", ["run", "void run(void)"], "set_prototype"),
        ("local rename", ["run", "tmp", "count"], "local_rename"),
        ("local retype", ["run", "count", "int"], "local_retype"),
        ("function create", ["0x1234"], "function_create"),
        ("function delete", ["0x1234"], "function_delete"),
        ("types declare", ["typedef int Count;"], "types_declare"),
        ("data retype", ["0x1234", "Count"], "data_retype"),
        ("struct field set", ["S", "0", "n", "int"], "struct_field_set"),
        ("struct field rename", ["S", "n", "count"], "struct_field_rename"),
        ("struct field delete", ["S", "count"], "struct_field_delete"),
        ("project link", [], "project_link"),
    ]:
        result = {"success": True, "committed": True, "preview": False}
        if op == "project_link":
            result.update(status="verified", linked=1, relinked=0, rebound=0,
                          already_linked=0, unresolved=[])
        else:
            result["results"] = [{"op": op, "status": "verified"}]
        fake_transport({op: {"ok": True, "result": result}})
        assert bn.cli.main([*command.split(), "-t", "active", *operands]) == 0, command
        out = capsys.readouterr().out
        assert out.startswith("mutation: committed") and "verified=1" in out, command
        assert formats[command] == "text", command


def test_capabilities_see_also_references_are_valid_commands(capsys):
    # Integrity: every see_also points at a real registered command (the index
    # is registry-derived, so a stale/typo'd cross-link must fail loudly).
    rc = bn.cli.main(["capabilities", "--format", "json"])
    assert rc == 0
    items = json.loads(capsys.readouterr().out)["items"]
    commands = {it["command"] for it in items}
    for it in items:
        for ref in it["see_also"]:
            assert ref in commands, f"{it['command']} see_also -> unknown command {ref!r}"


def test_capabilities_text_groups_commands_with_routing_hints(capsys):
    rc = bn.cli.main(["capabilities"])  # text is the default
    assert rc == 0
    out = capsys.readouterr().out
    assert "callsites" in out and "xrefs" in out
    assert "prefer when:" in out
    assert "see also:" in out


def test_help_command_advertises_machine_catalog(capsys):
    rc = bn.cli.main(["help", "--format", "json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "help"
    assert "function" in payload["groups"]
    assert payload["capabilities_command"] == "bn capabilities --format json"


def test_help_command_filters_one_family(capsys):
    rc = bn.cli.main(["help", "function"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "function list:" in output
    assert "function search:" in output
    assert "machine-readable catalog" not in output


def _inst_with_binaries(binaries):
    from pathlib import Path as _P
    from bn.transport import BridgeInstance
    return BridgeInstance(
        pid=111, socket_path=_P("/tmp/x.sock"), registry_path=_P("/tmp/x.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={"binaries": list(binaries)}, instance_id="abc123")


def test_instance_list_shows_open_binaries(monkeypatch, capsys):
    # #80: `bn instance list` surfaces each instance's open binaries from the
    # registry, so "which instance has libfoo.so?" needs no per-instance round-trip.
    inst = _inst_with_binaries(["/fw/lib64/libfoo.so", "/fw/bin/daemon"])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "libfoo.so" in out and "daemon" in out


def test_instance_list_json_includes_binaries(monkeypatch, capsys):
    inst = _inst_with_binaries(["/fw/lib64/libfoo.so"])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "list", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["items"][0]["binaries"] == ["/fw/lib64/libfoo.so"]


def _one_instance(monkeypatch):
    """One registry row, stubbed like every other `session list` cell: the
    `fake_transport` fixture patches only `cli.send_request`, so without this
    the listing is empty and an `items[0]` assertion raises IndexError."""
    from pathlib import Path as _P
    from bn.transport import BridgeInstance

    inst = BridgeInstance(
        pid=111, socket_path=_P("/tmp/x.sock"), registry_path=_P("/tmp/x.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="aaaa1111")
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})


def test_session_list_probes_a_gui_bridge_by_its_selector(monkeypatch, capsys):
    """The legacy GUI pair registers no instance id, and `default` is the
    selector `choose_instance` matches on -- so keying the probe on
    `instance_id` alone reported every GUI bridge as unknown without asking it
    (#733 F1)."""
    from pathlib import Path as _P
    from bn.transport import BridgeInstance

    gui = BridgeInstance(
        pid=222, socket_path=_P("/tmp/g.sock"), registry_path=_P("/tmp/g.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id=None)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [gui])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    asked = []

    def fake_send_request(op, *, params=None, instance_id=None, **kwargs):
        asked.append(instance_id)
        return {"ok": True, "result": [{"selector": "netsvcd", "unsaved": True}]}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "list", "--format", "json"])
    assert rc == 0
    assert asked == ["default"]
    assert json.loads(capsys.readouterr().out)["items"][0]["unsaved_targets"] == 1


def test_the_two_peer_probes_declare_themselves_as_probes_756(monkeypatch, capsys, tmp_path):
    """#859 review: deleting either `idle_probe=True` declaration left the suite
    green, so the CLI half of the contract was untested. This records the FULL
    kwarg set at both declaring sites -- the #787 direction -- and pins it.

    `session list` and `doctor` are the two commands that issue a real
    per-instance request purely to answer "is this bridge alive / would closing
    it discard work". That traffic belongs to whoever ran the command, never to
    the bridge's owner, so both must declare `idle_probe=True`. An ordinary
    command must NOT: `bn target list` issues the same `list_targets` op as the
    peer probe, and it is real work that keeps the bridge alive."""
    from pathlib import Path as _P
    from bn.transport import BridgeInstance

    inst = BridgeInstance(
        pid=222, socket_path=_P("/tmp/p.sock"), registry_path=_P("/tmp/p.json"),
        plugin_name="bn_agent_bridge", plugin_version=bn.cli.VERSION,
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="probe-me")
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    monkeypatch.setattr(bn.cli, "plugin_install_dir", lambda: tmp_path)
    monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: tmp_path)
    sent: list[dict] = []

    def record_send_request(op, **kwargs):
        sent.append({"op": op, **kwargs})
        return {"ok": True, "result": [{"selector": "netsvcd", "unsaved": True}]}

    def record_to_instance(instance, op, **kwargs):
        sent.append({"op": op, **kwargs})
        return {"ok": True, "result": {
            "plugin_version": bn.cli.VERSION, "plugin_build_id": "b", "targets": []}}

    monkeypatch.setattr(bn.cli, "send_request", record_send_request)
    monkeypatch.setattr(bn.cli, "_send_request_to_instance", record_to_instance)

    assert bn.cli.main(["session", "list", "--format", "json"]) == 0
    bn.cli.main(["doctor", "--format", "json"])
    bn.cli.main(["target", "list", "--format", "json", "-i", "probe-me"])
    capsys.readouterr()

    by_op: dict[str, list[dict]] = {}
    for call in sent:
        by_op.setdefault(call["op"], []).append(call)

    # The two peer probes: declared, explicitly True (not merely truthy).
    probes = [c for c in by_op["list_targets"] if c.get("strict") or c.get("params") == {"strict": True}]
    assert probes, f"session list issued no strict list_targets probe: {sent}"
    assert all(c.get("idle_probe") is True for c in probes), probes
    assert all(c.get("idle_probe") is True for c in by_op["doctor"]), by_op["doctor"]

    # Ordinary work: `bn target list` is the SAME op and must not be exempt.
    ordinary = [c for c in by_op["list_targets"] if c not in probes]
    assert ordinary, f"target list issued no plain list_targets: {sent}"
    assert all(c.get("idle_probe") in (False, None) for c in ordinary), ordinary


def test_session_list_probes_instances_concurrently(monkeypatch, capsys):
    """A fleet triage must not pay one probe budget per bridge: a serial sweep
    of a wedged fleet is exactly the "one wedged bridge blocks the survey" the
    budget exists to prevent (#733 F1).

    Proven with a BARRIER rather than a stopwatch: every probe must be inside
    the stub at the same moment, which a serial sweep can never satisfy. A
    wall-clock threshold would answer the same question less exactly and could
    flake on a loaded box running this suite under `-n 8`.
    """
    import threading
    from pathlib import Path as _P
    from bn.transport import BridgeInstance

    insts = [
        BridgeInstance(
            pid=300 + n, socket_path=_P(f"/tmp/{n}.sock"),
            registry_path=_P(f"/tmp/{n}.json"), plugin_name="bn_agent_bridge",
            plugin_version="0.1.0", started_at="2026-01-01T00:00:00Z",
            meta={}, instance_id=f"bbbb{n}{n}{n}{n}")
        for n in range(4)
    ]
    monkeypatch.setattr(bn.cli, "list_instances", lambda: insts)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    all_inside = threading.Barrier(len(insts))
    observed = {"concurrent": False}

    def wedged(op, *, params=None, instance_id=None, **kwargs):
        try:
            all_inside.wait(timeout=10)
            observed["concurrent"] = True
        except threading.BrokenBarrierError:
            pass          # serial: the others never arrived
        raise bn.cli.BridgeError("bridge did not answer")

    monkeypatch.setattr(bn.cli, "send_request", wedged)

    rc = bn.cli.main(["session", "list", "--format", "json"])

    assert rc == 0
    assert observed["concurrent"], "the probes never ran at the same time"
    items = json.loads(capsys.readouterr().out)["items"]
    # Order is the registry's, not completion order.
    assert [item["instance_id"] for item in items] == [i.instance_id for i in insts]
    assert all(item["unsaved_targets_unavailable"] == "bridge did not answer"
               for item in items)


def _wedged_fleet(monkeypatch, count):
    from pathlib import Path as _P
    from bn.transport import BridgeInstance

    insts = [
        BridgeInstance(
            pid=400 + n, socket_path=_P(f"/tmp/w{n}.sock"),
            registry_path=_P(f"/tmp/w{n}.json"), plugin_name="bn_agent_bridge",
            plugin_version="0.1.0", started_at="2026-01-01T00:00:00Z",
            meta={}, instance_id=f"cccc{n:04d}")
        for n in range(count)
    ]
    monkeypatch.setattr(bn.cli, "list_instances", lambda: insts)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    return insts


def test_session_list_bounds_the_whole_probe_not_each_wave(monkeypatch, capsys):
    """The budget is ONE deadline for the command, not one per wave.

    The probes fan out `_PROBE_FAN` at a time, so a per-probe budget made a
    fleet larger than the fan cost `ceil(n / _PROBE_FAN)` budgets -- 10s for
    the fourteen-bridge fleet in #733, 125s for 200 -- and a Ctrl-C waited out
    all of it. A bridge the deadline never reached is disclosed by name, never
    counted as zero unsaved work (#733 F1 review).

    The distinguishing signal is the DISCLOSURE, not the stopwatch: under a
    per-probe budget the second wave gets a fresh one and reports "bridge did
    not answer"; under one shared deadline it reports that the budget expired
    before it was reached. That is exact and cannot flake under `-n 8`.
    """
    import threading
    import time
    import bn.commands.admin as admin

    fan = admin._PROBE_FAN
    insts = _wedged_fleet(monkeypatch, fan * 2)
    monkeypatch.setattr(admin, "_UNSAVED_PROBE_TIMEOUT", 0.3)

    first_wave = threading.Barrier(fan)

    def wedged(op, *, params=None, instance_id=None, **kwargs):
        try:
            # Only the first `fan` probes meet here; they then burn the whole
            # shared budget between them.
            first_wave.wait(timeout=10)
            time.sleep(0.4)
        except threading.BrokenBarrierError:
            pass
        raise bn.cli.BridgeError("bridge did not answer")

    monkeypatch.setattr(bn.cli, "send_request", wedged)

    rc = bn.cli.main(["session", "list", "--format", "json"])

    assert rc == 0
    items = json.loads(capsys.readouterr().out)["items"]
    assert [item["instance_id"] for item in items] == [i.instance_id for i in insts]
    expired = [item for item in items if item.get("unsaved_targets_unavailable")
               == "the probe budget expired before this bridge was reached"]
    assert len(expired) == fan, (
        "the second wave was given its own budget instead of the remainder: "
        f"{[item.get('unsaved_targets_unavailable') for item in items]}")
    # And no row is ever left claiming zero unsaved work.
    assert all("unsaved_targets" not in item for item in items)


def test_session_list_survives_an_exception_with_no_message(monkeypatch, capsys):
    """A listing degrades to `unknown`; it never becomes a traceback.

    A bare `TimeoutError()` has an empty `str()`, so the first-line slice was
    an `IndexError` -- not in the caught set, re-raised out of the thread pool,
    and the whole command died where the belt was supposed to absorb it. An
    empty reason is also useless, so the exception TYPE is named instead
    (#733 F1 review).
    """
    _one_instance(monkeypatch)

    def silent(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(bn.cli, "send_request", silent)

    rc = bn.cli.main(["session", "list", "--format", "json"])

    assert rc == 0
    items = json.loads(capsys.readouterr().out)["items"]
    assert items[0]["unsaved_targets_unavailable"] == "TimeoutError"
    assert "unsaved_targets" not in items[0]


def test_session_list_asks_strictly_and_reports_a_lossy_snapshot_as_unknown(
    monkeypatch, capsys
):
    """The probe is a SAFETY count, so it must not read one off a lossy walk.

    `list_targets` is non-strict by default -- a listing has no business
    failing because one UI query hiccuped -- but a count of unsaved targets
    derived from a snapshot that silently omits tabs is a definitive "nothing
    would be discarded" about work the reader cannot see. The probe therefore
    sends `strict: true` and discloses the bridge's refusal as unknown
    (#733 F1 review).
    """
    _one_instance(monkeypatch)
    sent = []

    def enumeration_failed(op, *, params=None, instance_id=None, **kwargs):
        sent.append((op, params))
        raise bn.cli.BridgeError(
            "Unable to enumerate every open BinaryView tab: a UI query raised "
            "mid-walk, so the open-view count cannot be trusted")

    monkeypatch.setattr(bn.cli, "send_request", enumeration_failed)

    rc = bn.cli.main(["session", "list", "--format", "json"])

    assert rc == 0
    assert sent == [("list_targets", {"strict": True})]
    items = json.loads(capsys.readouterr().out)["items"]
    assert "unsaved_targets" not in items[0]
    assert items[0]["unsaved_targets_unavailable"].startswith(
        "Unable to enumerate every open BinaryView tab")


def test_session_list_counts_unsaved_targets_per_instance(
    monkeypatch, fake_transport, capsys
):
    """#733 F1: "is it safe to stop these bridges?" answered without closing.

    The count is LIVE, not registry meta: the registry's `binaries` list is
    written on load/close only, so a registry-sourced count would report zero
    unsaved work for a bridge holding unsaved renames.
    """
    _one_instance(monkeypatch)
    fake_transport({
        "list_targets": {
            "ok": True,
            "result": [
                {"selector": "netsvcd", "unsaved": True},
                {"selector": "dnsproxy", "unsaved": False},
            ],
        }
    })

    rc = bn.cli.main(["session", "list", "--format", "json"])
    assert rc == 0
    items = json.loads(capsys.readouterr().out)["items"]
    assert items[0]["unsaved_targets"] == 1

    rc = bn.cli.main(["session", "list"])
    assert rc == 0
    assert "unsaved targets: 1" in capsys.readouterr().out


def test_session_list_reports_an_unreachable_bridge_as_unknown(
    monkeypatch, capsys
):
    """A bridge that cannot answer is UNKNOWN, never zero: a fabricated 0 reads
    as "nothing would be discarded", the one wrong answer here (#733 F1)."""
    _one_instance(monkeypatch)

    def boom(*args, **kwargs):
        raise bn.cli.BridgeError("boom")

    monkeypatch.setattr(bn.cli, "send_request", boom)

    rc = bn.cli.main(["session", "list", "--format", "json"])
    assert rc == 0
    items = json.loads(capsys.readouterr().out)["items"]
    assert "unsaved_targets" not in items[0]
    assert items[0]["unsaved_targets_unavailable"] == "boom"

    rc = bn.cli.main(["session", "list"])
    assert rc == 0
    assert "unsaved targets: unknown — boom" in capsys.readouterr().out


def test_session_list_reports_a_bridge_without_the_field_as_unknown(
    monkeypatch, fake_transport, capsys
):
    """An older bridge whose rows carry no `unsaved` key is disclosed by name,
    not counted as zero (#733 F1)."""
    _one_instance(monkeypatch)
    fake_transport({
        "list_targets": {"ok": True, "result": [{"selector": "netsvcd"}]}
    })

    rc = bn.cli.main(["session", "list", "--format", "json"])
    assert rc == 0
    items = json.loads(capsys.readouterr().out)["items"]
    assert "unsaved_targets" not in items[0]
    assert items[0]["unsaved_targets_unavailable"] == (
        "this bridge does not report per-target unsaved state"
    )


def test_instance_list_stays_round_trip_free(monkeypatch, capsys):
    """#80 made `instance list` answerable from the registry alone; #733 F1's
    probe is deliberately `session list`-only. A `send_request` that explodes
    proves no round trip happens here."""
    _one_instance(monkeypatch)

    def boom(*args, **kwargs):
        raise AssertionError("instance list must not contact a bridge")

    monkeypatch.setattr(bn.cli, "send_request", boom)

    rc = bn.cli.main(["instance", "list", "--format", "json"])
    assert rc == 0
    items = json.loads(capsys.readouterr().out)["items"]
    assert "unsaved_targets" not in items[0]
    assert "unsaved_targets_unavailable" not in items[0]


def test_instance_list_no_binaries_key_when_empty(monkeypatch, capsys):
    # An instance with nothing open (or an older registry without the field) renders
    # cleanly without a binaries line.
    inst = _inst_with_binaries([])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "binaries" not in out


def test_instance_find_locates_binary_by_basename(monkeypatch, capsys):
    # #80: `bn instance find <name>` answers "which instance has this binary?"
    # from the registry (no per-instance round-trip), matching by basename.
    inst = _inst_with_binaries(["/fw/lib64/libfoo.so", "/fw/bin/daemon"])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "find", "libfoo.so"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "abc123" in out and "libfoo.so" in out


def test_instance_find_by_exact_path(monkeypatch, capsys):
    inst = _inst_with_binaries(["/fw/lib64/libfoo.so"])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "find", "/fw/lib64/libfoo.so", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["count"] == 1
    assert data["items"][0]["instance_id"] == "abc123"
    assert data["items"][0]["binary"] == "/fw/lib64/libfoo.so"


def test_instance_find_no_match(monkeypatch, capsys):
    inst = _inst_with_binaries(["/fw/lib64/libfoo.so"])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "find", "nope.so"])
    assert rc == 0
    assert "no instance" in capsys.readouterr().out.lower()


def test_instance_find_substring_of_basename(monkeypatch, capsys):
    # a bare query is a basename substring, so "libfoo" finds "libfoo.so.1.2.11"
    inst = _inst_with_binaries(["/fw/lib64/libfoo.so.1.2.11"])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "find", "libfoo"])
    assert rc == 0
    assert "abc123" in capsys.readouterr().out


def test_instance_find_path_suffix_is_component_aligned(monkeypatch, capsys):
    # A path-form query matches as a component-aligned suffix: `lib64/libfoo.so`
    # matches `/fw/lib64/libfoo.so` but a mid-component byte suffix must NOT
    # (`bar/libfoo.so` must not match `/foobar/libfoo.so`) (#80 review M1).
    inst = _inst_with_binaries(["/fw/lib64/libfoo.so", "/foobar/libqux.so"])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "find", "lib64/libfoo.so", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert [i["binary"] for i in data["items"]] == ["/fw/lib64/libfoo.so"]
    # mid-component suffix does not match
    rc = bn.cli.main(["instance", "find", "bar/libqux.so", "--format", "json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0


def test_instance_find_empty_query_matches_nothing(monkeypatch, capsys):
    inst = _inst_with_binaries(["/fw/lib64/libfoo.so"])
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [inst])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "find", "", "--format", "json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0


def test_instance_find_across_multiple_instances_and_old_bridge(monkeypatch, capsys):
    # A query matching binaries in TWO instances lists both; an older bridge whose
    # registry has no `binaries` key is skipped without error.
    a = _inst_with_binaries(["/fw/lib64/libfoo.so"]); a.instance_id = "inst_a"
    b = _inst_with_binaries(["/other/libfoo.so"]); b.instance_id = "inst_b"
    old = _inst_with_binaries([]); old.instance_id = "old"; old.meta.pop("binaries", None)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [a, b, old])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["instance", "find", "libfoo.so", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert {i["instance_id"] for i in data["items"]} == {"inst_a", "inst_b"}
    assert data["count"] == 2


def test_explicit_empty_instance_is_rejected_not_pin_filled(fake_transport, monkeypatch, capsys):
    # #690 r3: `-i "$INST"` with $INST unset must not silently route the
    # command to the pinned instance (the same unset-shell-var doctrine the
    # r2 close guards follow for -t and the path).
    calls = fake_transport({})
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"instance_id": "pinned-inst"})

    rc = bn.cli.main(["function", "list", "-i", ""])

    assert rc == 2
    assert calls == []
    assert "--instance is empty" in capsys.readouterr().err


def test_session_stop_rejects_explicit_empty_positional(fake_transport, monkeypatch, capsys):
    # #690 r4: `bn session stop "$ID"` with $ID unset must NOT fall through to
    # the sticky-pin-filled -i and shut down the PINNED bridge.
    calls = fake_transport({})
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"instance_id": "pinned-inst"})

    rc = bn.cli.main(["session", "stop", ""])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "instance id is empty" in err


def test_session_stop_bare_does_not_stop_sticky_pinned_instance(fake_transport, monkeypatch, capsys):
    # #588: a bare `session stop` (no positional, no -i/--instance at all) must
    # NOT fall through to a sticky-pinned instance and stop it -- only a
    # genuinely explicit -i on THIS invocation may supply the target.
    calls = fake_transport({})
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"instance_id": "pinned-inst"})

    rc = bn.cli.main(["session", "stop"])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "instance id" in err.lower()


def test_session_stop_explicit_instance_flag_still_resolves_sticky_slot(monkeypatch, capsys):
    # #588: an EXPLICIT -i/--instance on the `session stop` invocation itself
    # (as opposed to a silently-injected sticky pin) must still work, and must
    # target the FLAG's id, not whatever happens to be pinned.
    calls = []
    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                           instance_id=None, spawn_missing_named=False, **kwargs):
        calls.append({"op": op, "instance_id": instance_id})
        return {"ok": True, "result": {}}
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"instance_id": "pinned-inst"})

    rc = bn.cli.main(["session", "stop", "-i", "other-inst", "--format", "json"])

    assert rc == 0
    assert calls == [{"op": "shutdown", "instance_id": "other-inst"}]


def test_session_stop_bn_instance_env_overrides_sticky_pin(monkeypatch, capsys):
    # #588 finding 2: BN_INSTANCE has the "same effect as always passing -i"
    # and must still resolve a bare `session
    # stop` even though a DIFFERENT instance is sticky-pinned.
    calls = []
    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                           instance_id=None, spawn_missing_named=False, **kwargs):
        calls.append({"op": op, "instance_id": instance_id})
        return {"ok": True, "result": {}}
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"instance_id": "pinned-inst"})
    monkeypatch.setenv("BN_INSTANCE", "env-inst")

    rc = bn.cli.main(["session", "stop", "--format", "json"])

    assert rc == 0
    assert calls == [{"op": "shutdown", "instance_id": "env-inst"}]


def test_close_empty_instance_gets_the_actionable_message(fake_transport, monkeypatch, capsys):
    # #690 r4: close peeks list_targets BEFORE _call, so the empty-instance
    # rejection must fire on the peek path too -- with the same actionable
    # message every other command gets, not transport's generic one.
    calls = fake_transport({})
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["close", "-i", ""])

    assert rc == 2
    assert calls == []
    assert "--instance is empty" in capsys.readouterr().err


# --------------------------------------------------------------------------
# #694: stop/restart must prove the pid is still the bridge before signalling
# --------------------------------------------------------------------------


class _FakeSignaller:
    """Stand-in for transport.BridgeProcessSignal: records every send.

    Signalling is atomic now (pin the pid, verify identity through the pin, send
    through the same pin), so the CLI's remaining job is routing refusals and
    escalations. That routing is what these tests pin down; the pin itself is
    covered in tests/test_transport.py.
    """

    instances: list["_FakeSignaller"] = []

    def __init__(self, instance, refusal=None):
        self.instance = instance
        self.refusal = refusal
        self.sent: list[int] = []
        self.closed = False
        _FakeSignaller.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        self.closed = True

    def send(self, sig):
        if self.refusal is not None:
            return self.refusal
        self.sent.append(sig)
        return None


def _fake_signaller(monkeypatch, refusal=None):
    """Install the fake signaller; returns the list of created signallers."""
    _FakeSignaller.instances = []
    monkeypatch.setattr(
        bn.cli,
        "BridgeProcessSignal",
        lambda instance: _FakeSignaller(instance, refusal=refusal),
    )
    return _FakeSignaller.instances


def _unreachable_fake_instance(instance_id="abc123", pid=111):
    inst = _fake_bridge_instance(instance_id, pid=pid)  # noqa: F405
    inst.unreachable = True
    return inst


def test_session_stop_sigterm_fallback_sends_through_the_verified_pin(monkeypatch, capsys):
    import signal as signal_mod

    from bn.transport import BridgeError

    def fail_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, **kwargs):
        raise BridgeError("bridge unreachable")

    monkeypatch.setattr(bn.cli, "send_request", fail_send_request)
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance", lambda target: _fake_bridge_instance("abc123")  # noqa: F405
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: True)
    signallers = _fake_signaller(monkeypatch)
    monkeypatch.setattr("os.kill", lambda pid, sig: pytest.fail("raw os.kill is banned"))

    rc = bn.cli.main(["session", "stop", "abc123", "--format", "json"])

    assert rc == 0
    assert len(signallers) == 1                      # one pin for the whole stop
    assert signallers[0].sent == [signal_mod.SIGTERM]
    assert signallers[0].closed is True
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["stopped"] is True and parsed["method"] == "sigterm"


# --- #1096 A2: the CLI reaps a bridge it spawned, in the failed-start cleanup --


def test_failed_session_start_reaps_the_bridge_it_spawned_1096(monkeypatch, capsys, tmp_path):
    """A bridge that crashes/exits during a failed `session start` used to
    stay a zombie for the CLI's whole remaining lifetime: `spawn_instance`
    hands back the instance, not the `Popen` that created it, so nothing in
    this process ever calls `waitpid` on it again. This drives a REAL child
    process through the cleanup path that already signals/shuts it down, so
    `instance.pid` names a process this CLI is the genuine parent of."""
    import subprocess
    import sys as sys_mod
    import time as time_mod

    import bn.transport as transport
    from bn.transport import BridgeError

    binary = tmp_path / "app.bin"
    binary.write_bytes(b"\x7fELF")
    child = subprocess.Popen([sys_mod.executable, "-c", "pass"], start_new_session=True)
    deadline = time_mod.monotonic() + 10
    # NOT child.poll(): Popen's own bookkeeping calls waitpid(WNOHANG) and
    # would reap the child itself the moment it notices the exit, defeating
    # the whole test. /proc is read directly instead, exactly as the
    # existing zombie tests in test_transport.py do.
    while transport._process_state(child.pid) not in transport._EXITED_STATES:
        assert time_mod.monotonic() < deadline, "child did not exit"
        time_mod.sleep(0.01)
    # Exited, deliberately not reaped by the test: exactly the zombie a real
    # spawn leaves once its Popen handle is dropped.

    instance = _fake_bridge_instance("start1", pid=child.pid)  # noqa: F405

    def fake_send_request(op, **kwargs):
        if op == "associate_project_roots":
            return {"ok": True, "result": {"associated": []}}
        if op == "shutdown":
            return {"ok": True, "result": {"shutting_down": True}}
        raise BridgeError("load failed")

    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: instance)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: True)
    _fake_signaller(monkeypatch)

    rc = bn.cli.main(["session", "start", str(binary), "--format", "json"])

    assert rc == 1
    assert json.loads(capsys.readouterr().out)["stopped"] is True
    with pytest.raises(ChildProcessError):
        os.waitpid(child.pid, os.WNOHANG)   # already reaped by the cleanup path


def test_a_live_detached_bridge_is_not_waited_on_1096(monkeypatch, capsys, tmp_path):
    """The cleanup/reap path fires only when every preload failed; a
    successful `--detach` must leave the (still running) bridge untouched."""
    import subprocess
    import sys as sys_mod

    binary = tmp_path / "app.bin"
    binary.write_bytes(b"\x7fELF")
    child = subprocess.Popen([sys_mod.executable, "-c", "import time; time.sleep(5)"],
                             start_new_session=True)
    instance = _fake_bridge_instance("start1", pid=child.pid)  # noqa: F405

    def fake_send_request(op, **kwargs):
        if op == "associate_project_roots":
            return {"ok": True, "result": {"associated": []}}
        assert op == "load_binary_async"
        return {"ok": True, "result": {"job_id": "job1", "state": "queued"}}

    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: instance)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    try:
        rc = bn.cli.main(["session", "start", str(binary), "--detach", "--format", "json"])
        assert rc == 0
        assert "stopped" not in json.loads(capsys.readouterr().out)
        # Still running and still OURS to reap later: proves nothing waited on it.
        assert os.waitpid(child.pid, os.WNOHANG) == (0, 0)
    finally:
        child.kill()
        child.wait()


def test_session_stop_escalates_sigkill_through_the_same_pin(monkeypatch, capsys):
    import signal as signal_mod

    monkeypatch.setattr(
        bn.cli,
        "send_request",
        lambda op, **kwargs: {"ok": True, "result": {"shutting_down": True}},
    )
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance", lambda target: _fake_bridge_instance("abc123")  # noqa: F405
    )
    converged = iter([False, True])
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: next(converged))
    signallers = _fake_signaller(monkeypatch)

    rc = bn.cli.main(["session", "stop", "abc123", "--format", "json"])

    assert rc == 0
    assert len(signallers) == 1                      # SAME pin, never reopened
    assert signallers[0].sent == [signal_mod.SIGKILL]
    assert json.loads(capsys.readouterr().out)["method"] == "sigkill"


def test_session_stop_reports_a_refused_sigterm_and_signals_nothing(monkeypatch, capsys):
    from bn.transport import BridgeError

    def fail_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, **kwargs):
        raise BridgeError("bridge unreachable")

    monkeypatch.setattr(bn.cli, "send_request", fail_send_request)
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance", lambda target: _fake_bridge_instance("abc123")  # noqa: F405
    )
    signallers = _fake_signaller(
        monkeypatch,
        refusal=(
            "refusing to signal pid 111 for bridge instance 'abc123': the identity "
            "recorded at startup (boot id plus process start time) does not match "
            "the pinned process, so the bridge exited and its pid was reused"
        ),
    )

    rc = bn.cli.main(["session", "stop", "abc123"])

    assert rc == 1
    assert signallers[0].sent == []
    err = capsys.readouterr().err
    assert "refusing to signal pid 111" in err
    assert "reused" in err


def test_session_stop_reports_a_plain_timeout_without_a_verified_pin(monkeypatch, capsys):
    monkeypatch.setattr(
        bn.cli,
        "send_request",
        lambda op, **kwargs: {"ok": True, "result": {"shutting_down": True}},
    )
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance", lambda target: _fake_bridge_instance("abc123")  # noqa: F405
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: False)
    signallers = _fake_signaller(
        monkeypatch, refusal="refusing to signal pid 111: no verifiable process identity"
    )

    rc = bn.cli.main(["session", "stop", "abc123", "--format", "json"])

    assert rc == 1
    assert signallers[0].sent == []
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["stopped"] is False
    assert "timed out waiting for bridge instance abc123" in parsed["error"]
    assert "refusing to signal" not in parsed["error"]


@pytest.mark.parametrize("verified_pin", [False, True])
def test_session_stop_default_text_reports_unconfirmed_teardown(
    monkeypatch, capsys, verified_pin
):
    monkeypatch.setattr(
        bn.cli, "send_request",
        lambda op, **kwargs: {"ok": True, "result": {"shutting_down": True}},
    )
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance", lambda target: _fake_bridge_instance("abc123")  # noqa: F405
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: False)
    _fake_signaller(
        monkeypatch,
        refusal=None if verified_pin else "no verifiable process identity",
    )

    rc = bn.cli.main(["session", "stop", "abc123"])

    assert rc == 1
    out = capsys.readouterr().out
    assert "stop failed: abc123" in out
    assert "timed out waiting for bridge instance abc123" in out
    assert "process may still be running" in out
    assert "stopped:" not in out
    assert "[unsaved changes discarded]" not in out


def test_session_stop_resolves_an_unreachable_bridge(monkeypatch, capsys):
    # A socket-less bridge is hidden from `session list` (nothing can be
    # dispatched to it), but stopping the live process it names is exactly what a
    # user needs -- so stop resolves it through the lifecycle lookup (#694).
    import signal as signal_mod

    from bn.transport import BridgeError

    lookups: list[str] = []

    def fail_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, **kwargs):
        raise BridgeError("No bridge instance found with id: abc123")

    monkeypatch.setattr(bn.cli, "send_request", fail_send_request)
    monkeypatch.setattr(
        bn.cli, "list_instances", lambda **kw: pytest.fail("must use the lifecycle lookup")
    )
    monkeypatch.setattr(
        bn.cli,
        "find_lifecycle_instance",
        lambda target: lookups.append(target) or _unreachable_fake_instance("abc123"),
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: True)
    signallers = _fake_signaller(monkeypatch)

    rc = bn.cli.main(["session", "stop", "abc123", "--format", "json"])

    assert rc == 0
    assert lookups == ["abc123"]
    assert signallers[0].sent == [signal_mod.SIGTERM]
    assert json.loads(capsys.readouterr().out)["method"] == "sigterm"


def test_session_restart_refuses_when_the_signal_is_not_delivered(monkeypatch, capsys):
    from bn.transport import BridgeError

    def fail_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, **kwargs):
        raise BridgeError("bridge unreachable")

    monkeypatch.setattr(bn.cli, "send_request", fail_send_request)
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance", lambda target: _fake_bridge_instance("res1")  # noqa: F405
    )
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance", lambda *a, **k: {"ok": True, "result": []}
    )
    monkeypatch.setattr(
        bn.cli,
        "spawn_instance",
        lambda instance_id=None: pytest.fail("must not respawn after refusing"),
    )
    signallers = _fake_signaller(
        monkeypatch,
        refusal="refusing to signal pid 111 for bridge instance 'res1': its pid was reused",
    )

    rc = bn.cli.main(["session", "restart", "res1"])

    assert rc == 2
    assert signallers[0].sent == []
    err = capsys.readouterr().err
    assert "refusing to signal pid 111" in err
    assert "left as it is" in err


def test_session_restart_escalates_through_one_pin(monkeypatch, capsys):
    import pathlib
    import signal as signal_mod

    from bn.transport import BridgeError, BridgeInstance

    def send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, **kwargs):
        if op == "shutdown":
            raise BridgeError("bridge unreachable")
        return {"ok": True, "result": {"loaded": True, "path": "/tmp/app.bin", "targets": []}}

    new_instance = BridgeInstance(
        pid=5151,
        socket_path=pathlib.Path("/tmp/res1.sock"),
        registry_path=pathlib.Path("/tmp/res1.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_id="res1",
    )
    monkeypatch.setattr(bn.cli, "send_request", send_request)
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance", lambda target: _fake_bridge_instance("res1")  # noqa: F405
    )
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance", lambda *a, **k: {"ok": True, "result": []}
    )
    converged = iter([False, True])
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: next(converged))
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: new_instance)
    signallers = _fake_signaller(monkeypatch)

    assert bn.cli.main(["session", "restart", "res1", "--format", "json"]) == 0
    assert len(signallers) == 1
    assert signallers[0].sent == [signal_mod.SIGTERM, signal_mod.SIGKILL]
    assert signallers[0].closed is True


def _failing_start_instance():
    import pathlib

    from bn.transport import BridgeInstance

    return BridgeInstance(
        pid=7777,
        socket_path=pathlib.Path("/tmp/start1.sock"),
        registry_path=pathlib.Path("/tmp/start1.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at=None,
        meta={},
        instance_id="start1",
    )


def _failing_start_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, **kwargs):
    from bn.transport import BridgeError

    raise BridgeError("load failed" if op.startswith("load_binary") else "shutdown refused")


def test_session_start_cleanup_signals_through_the_verified_pin(monkeypatch, capsys, tmp_path):
    # The all-preloads-failed cleanup is a fallback signalling path too: it used
    # raw os.kill and could terminate a recycled pid (#694).
    import signal as signal_mod

    binary = tmp_path / "app.bin"
    binary.write_bytes(b"\x7fELF")
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: _failing_start_instance())
    monkeypatch.setattr(bn.cli, "send_request", _failing_start_send_request)
    converged = iter([False, True])
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: next(converged))
    signallers = _fake_signaller(monkeypatch)
    monkeypatch.setattr("os.kill", lambda pid, sig: pytest.fail("raw os.kill is banned"))

    rc = bn.cli.main(["session", "start", str(binary), "--format", "json"])

    assert rc == 1
    assert len(signallers) == 1                      # one pin for TERM + KILL
    assert signallers[0].sent == [signal_mod.SIGTERM, signal_mod.SIGKILL]
    assert signallers[0].closed is True
    assert json.loads(capsys.readouterr().out)["stopped"] is True


def test_session_start_cleanup_reports_a_refused_signal(monkeypatch, capsys, tmp_path):
    binary = tmp_path / "app.bin"
    binary.write_bytes(b"\x7fELF")
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: _failing_start_instance())
    monkeypatch.setattr(bn.cli, "send_request", _failing_start_send_request)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: False)
    signallers = _fake_signaller(
        monkeypatch, refusal="refusing to signal pid 7777: no verifiable process identity"
    )

    rc = bn.cli.main(["session", "start", str(binary), "--format", "json"])

    assert rc == 1
    assert signallers[0].sent == []
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["stopped"] is False
    errors = " ".join(parsed["cleanup_errors"])
    assert "SIGTERM not sent" in errors and "SIGKILL not sent" in errors
    assert "no verifiable process identity" in errors


def test_session_start_default_text_discloses_cleanup_timeout(
    monkeypatch, capsys, tmp_path
):
    from bn.transport import BridgeError

    monkeypatch.setattr(
        bn.cli, "spawn_instance", lambda instance_id=None, **kw: _failing_start_instance()
    )

    def send_request(op, **kwargs):
        if op == "associate_project_roots":
            return {"ok": True, "result": {"associated": [str(tmp_path)]}}
        if op == "shutdown":
            return {"ok": True, "result": {"shutting_down": True}}
        raise BridgeError("load failed")

    monkeypatch.setattr(bn.cli, "send_request", send_request)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: False)
    _fake_signaller(monkeypatch)

    rc = bn.cli.main(["session", "start", str(tmp_path / "app.bin")])

    assert rc == 1
    out = capsys.readouterr().out
    assert "load failed" in out
    assert "cleanup error:" in out
    assert "timed out waiting for teardown" in out
    assert "process may still be running" in out
    assert "session stopped:" not in out


def test_detached_start_of_a_missing_path_reports_one_error_and_no_cleanup_error_1058(
    monkeypatch, capsys, tmp_path
):
    """#1058 item 7: the CLI is the bridge's parent and never waits on it, so
    after the bridge honours `shutdown` it is an exited-but-unreaped child.
    `wait_for_teardown` used to read that zombie as alive and time out, so a
    detached start of a missing path printed the load error AND a bogus
    `cleanup error: … timed out waiting for teardown` -- while the registry
    was already gone, which is why the next `session stop` exited 2.

    Real `wait_for_teardown`, real exited child; only the wire is faked."""
    import subprocess
    import sys
    import time

    import bn.commands.admin as admin
    import bn.transport as transport
    from bn.proc_identity import boot_id, process_start_ticks
    from bn.transport import BridgeError, BridgeInstance

    child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    try:
        meta = {"pid_start_ticks": process_start_ticks(child.pid), "boot_id": boot_id()}
        deadline = time.monotonic() + 10
        while transport._process_state(child.pid) not in transport._EXITED_STATES:
            assert time.monotonic() < deadline, "child did not exit"
            time.sleep(0.01)
        instance = BridgeInstance(
            pid=child.pid, socket_path=tmp_path / "w.sock", registry_path=tmp_path / "w.json",
            plugin_name="bn_agent_bridge", plugin_version="0.1.0", started_at=None,
            meta=meta, instance_id="w1058a", instance_token="t")
        monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None: instance)

        def send_request(op, **kwargs):
            if op == "associate_project_roots":
                return {"ok": True, "result": {"associated": [str(tmp_path)]}}
            if op == "shutdown":
                return {"ok": True, "result": {"shutting_down": True}}
            raise BridgeError("File not found: /nonexistent")

        monkeypatch.setattr(bn.cli, "send_request", send_request)
        monkeypatch.setattr(bn.cli, "wait_for_teardown", transport.wait_for_teardown)
        monkeypatch.setattr(admin, "_SHUTDOWN_TEARDOWN_TIMEOUT", 0.5)
        _fake_signaller(monkeypatch)

        rc = bn.cli.main(["session", "start", "/nonexistent", "--detach",
                          "--instance-id", "w1058a"])
    finally:
        child.wait()

    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out.count("error") == 1, captured.out
    assert "File not found: /nonexistent" in captured.out
    assert "cleanup error:" not in captured.out
    assert "session stopped:" in captured.out


# --------------------------------------------------------------------------
# #694: restart preserves private project associations
# --------------------------------------------------------------------------


def _restart_bridge_stubs(
    monkeypatch, project_roots, *, restore_result=None, restore_error=None
):
    import pathlib

    from bn.transport import BridgeError, BridgeInstance

    old = _fake_bridge_instance("keep1", pid=4242)  # noqa: F405
    old.meta["project_roots"] = [str(path) for path in project_roots]
    new = BridgeInstance(
        pid=5151,
        socket_path=pathlib.Path("/tmp/keep1.sock"),
        registry_path=pathlib.Path("/tmp/keep1.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={},
        instance_id="keep1",
    )
    calls: list[tuple[str, dict]] = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, **kwargs):
        calls.append((op, dict(params or {})))
        if op == "shutdown":
            return {"ok": True, "result": {"shutting_down": True}}
        if op == "load_binary":
            return {
                "ok": True,
                "result": {
                    "loaded": True,
                    "path": params["path"],
                    "notes": [],
                    "targets": [],
                },
            }
        if op == "associate_project_roots":
            if restore_error is not None:
                raise BridgeError(restore_error)
            return {
                "ok": True,
                "result": restore_result
                if restore_result is not None
                else {
                    "instance_id": "keep1",
                    "associated": list(params["roots"]),
                    "skipped": [],
                },
            }
        raise AssertionError(f"unexpected op {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [old])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(
        bn.cli,
        "_send_request_to_instance",
        lambda inst, op, **kwargs: {
            "ok": True,
            "result": [{"filename": "/tmp/app.bin", "analysis_state": "full", "unsaved": False}],
        },
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: True)
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: new)
    return calls


@pytest.mark.parametrize("verb", ["stop", "restart"])
@pytest.mark.parametrize("no_pidfd", [False, True])
def test_acknowledged_slow_shutdown_waits_without_signalling(
    monkeypatch, capsys, verb, no_pidfd,
):
    import bn.transport as transport
    from bn.proc_identity import PinUnavailable

    calls = _restart_bridge_stubs(monkeypatch, [])
    clock = [0.0]
    monkeypatch.setattr(transport, "time", types.SimpleNamespace(
        monotonic=lambda: clock[0],
        sleep=lambda delay: clock.__setitem__(0, clock[0] + delay),
    ))
    # Exercise the real convergence loop, with BN teardown completing after the
    # old five-second grace period, without depending on wall-clock scheduling.
    monkeypatch.setattr(transport, "bridge_process_alive", lambda inst: clock[0] < 8.0)
    monkeypatch.setattr(transport, "_load_instance", lambda *a, **kw: None)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", transport.wait_for_teardown)
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("no unpinned signal"))
    pins = []
    if no_pidfd:
        def unavailable(pid):
            pins.append(pid)
            raise PinUnavailable("this platform provides no pidfd")

        monkeypatch.setattr(transport, "pin_process", unavailable)
        monkeypatch.setattr(
            transport, "identity_verdict",
            lambda *a: pytest.fail("no identity fallback for signalling"),
        )
        monkeypatch.setattr(bn.cli, "BridgeProcessSignal", transport.BridgeProcessSignal)
    else:
        signallers = _fake_signaller(monkeypatch)

    rc = bn.cli.main(["session", verb, "keep1", "--format", "json"])

    assert rc == 0
    assert 8.0 <= clock[0] < 9.0
    result = json.loads(capsys.readouterr().out)
    assert result["stopped" if verb == "stop" else "restarted"] is True
    assert [op for op, _ in calls].count("shutdown") == 1
    if no_pidfd:
        assert pins == [4242]
    else:
        assert signallers[0].sent == []
        assert signallers[0].closed is True


@pytest.mark.parametrize("verb", ["stop", "restart"])
def test_acknowledged_shutdown_timeout_without_pidfd_never_respawns_or_signals(
    monkeypatch, capsys, verb,
):
    import bn.transport as transport
    from bn.commands.admin import _SHUTDOWN_TEARDOWN_TIMEOUT
    from bn.proc_identity import PinUnavailable

    _restart_bridge_stubs(monkeypatch, [])
    budgets = []
    monkeypatch.setattr(
        bn.cli, "wait_for_teardown",
        lambda inst, **kw: budgets.append(kw["timeout"]) or False,
    )
    monkeypatch.setattr(
        bn.cli, "spawn_instance", lambda *a, **kw: pytest.fail("old process still alive"),
    )
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("no unpinned signal"))

    def unavailable(pid):
        raise PinUnavailable("this platform provides no pidfd")

    monkeypatch.setattr(transport, "pin_process", unavailable)
    monkeypatch.setattr(bn.cli, "BridgeProcessSignal", transport.BridgeProcessSignal)
    monkeypatch.setattr(
        transport.BridgeProcessSignal, "send",
        lambda *a: pytest.fail("unavailable pin must not be used for escalation"),
    )

    rc = bn.cli.main(["session", verb, "keep1", "--format", "json"])

    assert rc == (1 if verb == "stop" else 2)
    assert budgets == [_SHUTDOWN_TEARDOWN_TIMEOUT]
    captured = capsys.readouterr()
    assert "timed out waiting for bridge instance keep1" in captured.out
    assert "refusing to signal" not in captured.out + captured.err


@pytest.mark.parametrize("converges", [False, True])
def test_failed_start_cleanup_gives_acknowledged_shutdown_its_grace_period(
    monkeypatch, capsys, tmp_path, converges,
):
    from bn.commands.admin import _SHUTDOWN_TEARDOWN_TIMEOUT
    from bn.transport import BridgeError

    binary = tmp_path / "app.bin"
    binary.write_bytes(b"\x7fELF")
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: _failing_start_instance())

    def request(op, **kwargs):
        if op == "shutdown":
            return {"ok": True, "result": {"shutting_down": True}}
        raise BridgeError("load failed")

    monkeypatch.setattr(bn.cli, "send_request", request)
    budgets = []
    monkeypatch.setattr(
        bn.cli, "wait_for_teardown",
        lambda inst, **kw: budgets.append(kw["timeout"]) or converges,
    )
    signallers = _fake_signaller(
        monkeypatch, refusal="refusing to signal pid 7777: this platform provides no pidfd",
    )

    assert bn.cli.main(["session", "start", str(binary), "--format", "json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["stopped"] is converges
    assert budgets == [_SHUTDOWN_TEARDOWN_TIMEOUT]
    assert signallers[0].sent == []
    assert signallers[0].closed is True
    assert "cleanup_errors" not in result
    if not converges:
        assert "timed out waiting for teardown" in result["cleanup_error"]


def test_session_restart_restores_original_project_roots(
    monkeypatch, capsys, tmp_path
):
    project = tmp_path / "project"
    project.mkdir()
    calls = _restart_bridge_stubs(monkeypatch, [project])

    rc = bn.cli.main(["session", "restart", "keep1", "--format", "json"])

    assert rc == 0
    restore = [params for op, params in calls if op == "associate_project_roots"]
    assert restore == [{"roots": [str(project)]}]
    load = next(params for op, params in calls if op == "load_binary")
    assert "workdir" not in load
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["project_roots"] == [str(project)]
    assert "project_association_error" not in parsed
    assert [op for op, _ in calls].index("associate_project_roots") > [
        op for op, _ in calls
    ].index("load_binary")


def test_session_restart_reports_failed_association_restore_and_fails(
    monkeypatch, capsys, tmp_path
):
    project = tmp_path / "project"
    project.mkdir()
    _restart_bridge_stubs(
        monkeypatch, [project], restore_error="associate operation unavailable"
    )

    rc = bn.cli.main(["session", "restart", "keep1", "--format", "json"])

    captured = capsys.readouterr()
    assert rc == 1
    assert "project association failed" in captured.err
    parsed = json.loads(captured.out)
    assert parsed["project_association_error"] == "associate operation unavailable"
    assert "project_roots" not in parsed


def test_session_restart_reports_failed_association_restore_in_text_mode(
    monkeypatch, capsys, tmp_path
):
    project = tmp_path / "project"
    project.mkdir()
    _restart_bridge_stubs(
        monkeypatch, [project], restore_error="associate operation unavailable"
    )

    rc = bn.cli.main(["session", "restart", "keep1"])

    captured = capsys.readouterr()
    assert rc == 1
    assert "project association error: associate operation unavailable" in captured.out
    assert "pass -i keep1" in captured.out


def test_session_restart_warns_about_each_skipped_association(
    monkeypatch, capsys, tmp_path
):
    project = tmp_path / "project"
    project.mkdir()
    _restart_bridge_stubs(
        monkeypatch,
        [project],
        restore_result={
            "instance_id": "keep1",
            "associated": [],
            "skipped": [
                {"path": str(project), "reason": "project directory does not exist"}
            ],
        },
    )

    assert bn.cli.main(["session", "restart", "keep1", "--format", "json"]) == 0
    assert "project directory does not exist" in capsys.readouterr().err


# --------------------------------------------------------------------------
# #694: an explicit empty instance selector is an error, never "list them all"
# --------------------------------------------------------------------------


def test_session_list_rejects_an_explicit_empty_instance(monkeypatch, capsys):
    # The selector filter is truthiness-based, so `-i ''` silently disabled it and
    # listed EVERY session -- the opposite of what an explicit selector asks for.
    listed = []
    monkeypatch.setattr(
        bn.cli,
        "list_instances",
        lambda: listed.append(True) or [_fake_bridge_instance("abc123")],  # noqa: F405
    )
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["session", "list", "-i", ""])

    assert rc == 2
    assert listed == []
    assert "--instance is empty" in capsys.readouterr().err


def test_instance_list_rejects_an_explicit_empty_instance(monkeypatch, capsys):
    monkeypatch.setattr(
        bn.cli, "list_instances", lambda: pytest.fail("must not enumerate instances")
    )
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    assert bn.cli.main(["instance", "list", "-i", ""]) == 2
    assert "--instance is empty" in capsys.readouterr().err


def test_session_list_with_an_explicit_selector_still_filters(monkeypatch, capsys):
    monkeypatch.setattr(
        bn.cli,
        "list_instances",
        lambda: [_fake_bridge_instance("abc123"), _fake_bridge_instance("zz9999")],  # noqa: F405
    )
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    assert bn.cli.main(["session", "list", "-i", "zz9999", "--format", "json"]) == 0

    items = json.loads(capsys.readouterr().out)["items"]
    assert [item["instance_id"] for item in items] == ["zz9999"]


def test_session_restart_reopens_the_saved_database_not_the_raw_file_857(monkeypatch, capsys):
    """#857 review blocker -- silent data loss. Turning the sidecar preference
    off is right for a target deliberately opened raw, but it also stopped
    restoring the SAVED DATABASE of a target whose analysis lives there: load
    raw, annotate, `bn save` (sibling, or the cache copy on a read-only mount),
    restart -> the raw bytes came back re-analysed and un-annotated, at exit 0
    with no note.

    The captured filename cannot be the discriminator: `_save_database` restores
    `bv.file.filename` to the original path after every save on purpose (a save
    is persistence, not an identity move, #256/#285), so a saved raw-loaded
    target reports the RAW file. The bridge now reports `database_path` for it
    and restart reopens THAT -- named exactly, with the sidecar preference still
    off, so nothing is guessed."""
    from bn.transport import BridgeInstance
    old = type("FakeInstance", (), {
        "instance_id": "keep-me", "pid": 500,
        "socket_path": __import__("pathlib").Path("/tmp/old.sock"), "meta": {},
    })()
    new = BridgeInstance(
        pid=999, socket_path=__import__("pathlib").Path("/tmp/new.sock"),
        registry_path=__import__("pathlib").Path("/tmp/new.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="keep-me")
    calls = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        calls.append((op, params))
        return {"ok": True, "result": {"path": (params or {}).get("path")}}

    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [old])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(bn.cli, "instance_selector", lambda i: getattr(i, "instance_id", ""))
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **kw: {"ok": True, "result": [
            # Saved: filename is the raw file, the analysis is in the sibling DB.
            {"filename": "/fw/svc_a", "analysis_state": "full",
             "database_path": "/fw/svc_a.bndb", "unsaved": False},
            # Saved on a read-only mount: the DB is the global cache copy. This
            # row was a FICTION in round 1 -- the bridge's cache branch did not
            # record the database, so no real payload ever looked like this and
            # the blocker stayed invisible here. It is truthful now, and
            # `test_save_records_the_CACHE_database_for_restart_857` in
            # test_bridge_dispatch.py is what proves the bridge emits it.
            {"filename": "/ro/svc_b", "analysis_state": "full",
             "database_path": "/home/u/.cache/bn/bndb/svc_b.deadbeefdeadbeef.bndb",
             "unsaved": False},
            # Deliberately raw and never saved: no database backs it, so it must
            # come back raw -- the #753 fix this must not undo.
            {"filename": "/fw/svc_c", "analysis_state": "quick",
             "database_path": None, "unsaved": False},
        ]},
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: True)
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: new)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["session", "restart", "keep-me", "--format", "json"])

    assert rc == 0
    loads = [params for op, params in calls if op == "load_binary"]
    assert [p["path"] for p in loads] == [
        "/fw/svc_a.bndb",
        "/home/u/.cache/bn/bndb/svc_b.deadbeefdeadbeef.bndb",
        "/fw/svc_c",
    ]
    # Never re-enabled: the database is NAMED, not guessed at.
    assert [p["prefer_bndb"] for p in loads] == [False, False, False]
    assert [p["quick"] for p in loads] == [False, False, True]
    assert len(json.loads(capsys.readouterr().out)["loaded"]) == 3


def test_the_probe_flag_reaches_the_WIRE_envelope_756(monkeypatch, tmp_path, capsys):
    """#859 review round 2: the transport half was the one link nothing
    exercised. Deleting the emission (`payload["idle_probe"] = True`) or the
    forwarding (`idle_probe=idle_probe` into `_send_request_to_instance`) left
    711 tests green while a real wire probe showed the field never reaching the
    envelope -- so the declaration could be honoured nowhere and nothing failed.

    This drives the real transport against a real Unix socket and asserts the
    bytes: `session list`'s probe carries `idle_probe: true` in the ENVELOPE,
    and an ordinary command over the same path does not. Both mutations die
    here, because both sit on the path from the declaring site to the wire."""
    import socketserver
    import threading
    from pathlib import Path as _P
    from bn.transport import BridgeInstance

    received: list[dict] = []

    class _H(socketserver.StreamRequestHandler):
        def handle(self):
            raw = self.rfile.readline()
            if not raw:
                return
            payload = json.loads(raw.decode("utf-8"))
            received.append(payload)
            self.wfile.write(json.dumps({
                "ok": True,
                "result": [{"selector": "netsvcd", "unsaved": True}],
                "bridge_identity": payload.get("_bridge_identity"),
            }).encode("utf-8"))

    class _S(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    sock_path = tmp_path / "wire.sock"
    server = _S(str(sock_path), _H)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01},
                              daemon=True)
    thread.start()
    try:
        # pid is THIS process so the SO_PEERCRED peer-pid check passes: the
        # server above really is the peer on the other end of the socket.
        inst = BridgeInstance(
            pid=os.getpid(), socket_path=_P(str(sock_path)),
            registry_path=tmp_path / "wire.json", plugin_name="bn_agent_bridge",
            plugin_version=bn.cli.VERSION, started_at="2026-01-01T00:00:00Z",
            meta={}, instance_id="wire-probe",
            # Without a token `_instance_identity` refuses before the socket is
            # touched -- and `session list` swallows that into
            # `unsaved_targets_unavailable` at rc 0, so the test would have
            # asserted nothing while looking green.
            instance_token="wire-probe-token")
        # Both namespaces: `session list` reads `cli.list_instances`, while
        # `choose_instance` (which `-i` resolution goes through) reads the one in
        # `bn.transport`'s own module globals.
        import bn.transport as _t
        monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [inst])
        monkeypatch.setattr(_t, "list_instances", lambda **kw: [inst])
        monkeypatch.setattr(bn.cli, "session_state", types.SimpleNamespace(
            read=lambda: {}, write=lambda **kw: None))

        assert bn.cli.main(["session", "list", "--format", "json"]) == 0
        assert bn.cli.main(["target", "list", "--format", "json", "-i", "wire-probe"]) == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    capsys.readouterr()

    probes = [p for p in received if (p.get("params") or {}).get("strict")]
    ordinary = [p for p in received if p not in probes]
    assert probes, f"session list sent no strict probe: {received}"
    assert all(p.get("idle_probe") is True for p in probes), probes
    assert ordinary, f"target list sent nothing: {received}"
    # Absent, not false: the envelope is byte-identical to before for real work.
    assert all("idle_probe" not in p for p in ordinary), ordinary


# ---------------------------------------------------------------------------
# #676 item 11: BN_TARGET, the per-shell target story `-i` already had
# ---------------------------------------------------------------------------


def _capture_target(monkeypatch, argv, env=None):
    """Run *argv* through `main` and return the target each request carried."""
    import bn.cli

    seen: list = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False):
        seen.append(target)
        if op == "list_targets":
            return {"ok": True, "result": [
                {"target_id": "1:1:1", "selector": "alpha.bin"},
                {"target_id": "1:1:2", "selector": "beta.bin"},
            ]}
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    bn.cli.main(argv)
    return [t for t in seen if t is not None]


def test_bn_target_supplies_the_selector_when_no_flag_is_passed(monkeypatch):
    """The whole point: fan-out stops costing `-t` on every single command.

    The sticky pin cannot do this job -- it lives in ~/.cache and is shared by
    every shell on the machine, so two agents in one project clobber each
    other, which is why the skill tells them not to use it. An environment
    variable is per-process-tree, so each agent's selector is invisible to the
    other by construction.
    """
    assert "beta.bin" in _capture_target(
        monkeypatch, ["function", "list"], {"BN_TARGET": "beta.bin"}
    )


def test_an_explicit_target_flag_beats_the_environment(monkeypatch):
    """`-t` is the override, not a duplicate of the export.

    An agent that exports a working target and then reaches for ONE other
    binary must not have to unset its shell to do it.
    """
    assert "alpha.bin" in _capture_target(
        monkeypatch, ["-t", "alpha.bin", "function", "list"], {"BN_TARGET": "beta.bin"}
    )


def test_an_empty_bn_target_is_refused_rather_than_resolved(monkeypatch, capsys):
    """An UNSET shell variable exports as the empty string, and the bridge
    collapses an empty selector to the focused GUI view with no count check.

    So the dangerous shape is not a wrong name, it is `export BN_TARGET=$SEL`
    where SEL was never assigned: the command would then act on whichever tab
    happened to have focus while LOOKING like it had been told a target. The
    existing empty-selector refusal covers it, and this pins that the env path
    reaches that refusal rather than bypassing it.

    Round 1 blocker: the first cut asserted only `main(...) == 2`, and a 2 is
    what this argv produces at base too -- from the no-targets-open error on
    the implicit-target path, which the env default does not even reach. The
    exit code alone cannot tell the two apart, so the assertions are now the
    two things only the refusal produces: its own words, and the fact that
    NOTHING was sent. The base path sends `list_targets` before it fails, so
    the silence is what separates "refused the selector" from "asked the
    bridge and got an unrelated error".

    Round 4 review: those words now name the SOURCE rather than the `--target`
    flag nobody passed, so the assertion follows them there -- and it is a
    stronger discriminator, because only the env path can produce them.
    """
    import bn.cli

    sent: list[str] = []

    def fake_send_request(op, **kwargs):
        sent.append(op)
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setenv("BN_TARGET", "   ")

    assert bn.cli.main(["function", "list"]) == 2

    assert "BN_TARGET is exported but empty" in capsys.readouterr().err
    assert sent == [], (
        "the empty selector must be refused BEFORE anything reaches the "
        f"bridge; these ops were sent instead: {sent}")


def _close_run(monkeypatch, argv, env=None, selectors=("alpha.bin", "beta.bin")):
    """Run *argv* through `main`, returning `(rc, [(op, target), ...])`.

    Pins a nonexistent instance so no probe can reach a live bridge even if a
    future change moved one of these paths onto the transport.
    """
    import bn.cli

    sent: list[tuple[str, object]] = []

    def fake_send_request(op, *, params=None, target=None, **kwargs):
        sent.append((op, target))
        if op == "list_targets":
            return {"ok": True, "result": [
                {"target_id": f"1:1:{i}", "selector": sel}
                for i, sel in enumerate(selectors, start=1)]}
        return {"ok": True, "result": {"closed": [{"selector": target}], "count": 1}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setenv("BN_INSTANCE", "prfleet-nonexistent-889")
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    return bn.cli.main(argv), sent


def test_a_bare_destructive_close_never_takes_the_environment_default(monkeypatch):
    """A destructive op must not be steered by an AMBIENT selector.

    `close`'s handler already nulls a sticky-injected target for exactly this
    reason: a bare `bn close` must not silently tear down whichever target
    some earlier `bn target use` happened to pin. An exported selector is the
    same ambient value from a different source, so honouring it there
    reintroduces the hazard through the other door -- the one thing #676 item
    11 must not do.

    Round 2 blocker: the guarantee was implemented as "a `required=True`
    target option never takes the env default", and NO command in the tree
    sets `required=True` -- every `--target` comes from `@command(target=True)`
    with `required=False`. So the protection covered zero commands and a bare
    `close` closed the exported selector at rc 0. This test drives the real
    command, so it cannot pass while that is true.

    Two open targets, so a bare close has to refuse rather than fall through
    to the legitimate single-open case.
    """
    rc, sent = _close_run(monkeypatch, ["close"], {"BN_TARGET": "beta.bin"})

    assert [op for op, _ in sent] == ["list_targets"], (
        "a bare destructive close must not act on the exported selector; "
        f"it sent {sent}")
    assert rc == 2


def test_the_sticky_pin_and_the_environment_default_are_refused_alike(monkeypatch):
    """The two ambient sources must behave identically at the destructive op,
    or the safer-looking one is the one that surprises you.

    Pinned as a PAIR: asserting only the env half would stay green if the
    sticky guard were deleted, and the whole argument for the env default is
    that it is the sticky pin's equal minus the cross-agent clobber.
    """
    from bn import session_state

    monkeypatch.setattr(session_state, "read", lambda: {"target": "beta.bin"})
    sticky_rc, sticky_sent = _close_run(monkeypatch, ["close"])

    monkeypatch.setattr(session_state, "read", lambda: {})
    env_rc, env_sent = _close_run(monkeypatch, ["close"], {"BN_TARGET": "beta.bin"})

    assert (sticky_rc, [op for op, _ in sticky_sent]) == (2, ["list_targets"])
    assert (env_rc, [op for op, _ in env_sent]) == (sticky_rc,
                                                    [op for op, _ in sticky_sent])


def test_an_explicit_target_still_closes_that_target(monkeypatch):
    """Must-not-fire twin: the refusal is about AMBIENCE, not about `close`.

    An explicit `-t` is the caller naming the target, and it must still work
    -- otherwise the fix above would have made `close` unusable rather than
    safe.
    """
    rc, sent = _close_run(monkeypatch, ["-t", "beta.bin", "close"],
                          {"BN_TARGET": "alpha.bin"})

    assert ("close_binary", "beta.bin") in sent, sent
    assert rc == 0


def test_an_empty_export_is_refused_by_close_rather_than_discarded(monkeypatch):
    """The two guarantees must not cancel each other out.

    Round 3 made an exported selector AMBIENT so a bare destructive `close`
    cannot be steered by it. An EMPTY export is not a selector, and marking
    it ambient too made `close` -- which DISCARDS an ambient target -- throw
    it away: with one target open the bare close then fell through to the
    single-open auto-pick and tore that target down at exit 0, where it had
    refused with nothing sent.

    That is worse than the hazard the round-3 fix removed: the empty export
    is the shape the whole refusal exists for (`export BN_TARGET=$SEL` where
    SEL was never assigned), and the destructive command is where it matters
    most. ONE target open, because that is the configuration where a
    discarded selector silently succeeds instead of hitting the multi-target
    refusal.
    """
    rc, sent = _close_run(monkeypatch, ["close"], {"BN_TARGET": "   "},
                          selectors=("only.bin",))

    assert sent == [], (
        "an empty export must reach the empty-selector refusal, not be "
        f"discarded as ambient; these ops were sent: {sent}")
    assert rc == 2


def test_an_empty_pin_is_refused_by_close_exactly_like_an_empty_export(monkeypatch):
    """Round 4 fixed the empty EXPORT. The pin is the other half of the pair.

    The pin reaches the same state by the same accident: `bn target use
    "$SEL"` with SEL unset writes an empty pin and exits 0 (measured --
    `_target_matches` answers True for "", so the pre-write validation lets it
    through and `session_state.update(target="")` runs). Reading that back as
    "no pin" made a bare destructive close fall through to the single-open
    auto-pick and tear that target down at rc 0 -- the exact behaviour round 4
    removed on the export path, still shipping on the other one, while
    the empty-value guarantee rests on BOTH sources being ambient.

    Both spellings, because they failed differently: "" was never filled (so
    the command looked unpinned) and whitespace WAS filled and then marked
    ambient, which `close` discards. ONE target open -- the configuration
    where a discarded selector succeeds silently instead of hitting the
    multi-target refusal.
    """
    from bn import session_state

    monkeypatch.setattr(session_state, "read", lambda: {"target": ""})
    empty = _close_run(monkeypatch, ["close"], selectors=("only.bin",))

    monkeypatch.setattr(session_state, "read", lambda: {"target": "   "})
    blank = _close_run(monkeypatch, ["close"], selectors=("only.bin",))

    assert empty == (2, []), (
        "an empty pin must reach the empty-selector refusal, not read as no "
        f"pin at all and let a bare close take the sole target: {empty}")
    assert blank == (2, []), (
        "a whitespace pin is not a selector either, so `close` must not "
        f"discard it as ambient and auto-pick instead: {blank}")


def test_an_empty_ambient_selector_says_which_source_it_came_from(
        monkeypatch, capsys):
    """"…or omit --target" is advice the caller has already followed.

    Nobody passed a flag: the empty value arrived from the environment or
    from the pin, and the two are cleared in completely different ways. A
    refusal that blames `--target` sends the reader looking for an argument
    they never wrote, and one that names neither source leaves them
    re-running the same command -- with the pin, re-reading a file they have
    to know exists. `main` already discloses provenance this way for a sticky
    INSTANCE on a dead bridge; this is the same disclosure for the target.
    """
    from bn import session_state

    _close_run(monkeypatch, ["close"], {"BN_TARGET": "   "},
               selectors=("only.bin",))
    env_err = capsys.readouterr().err

    # The export wins over the pin, so it has to go before the pin is asked.
    monkeypatch.delenv("BN_TARGET")
    monkeypatch.setattr(session_state, "read", lambda: {"target": ""})
    _close_run(monkeypatch, ["close"], selectors=("only.bin",))
    pin_err = capsys.readouterr().err

    assert "BN_TARGET" in env_err and "--target" not in env_err, env_err
    assert "bn target clear" in pin_err and "--target" not in pin_err, pin_err


def test_a_broken_ambient_default_does_not_break_the_cleanup_verb(monkeypatch):
    """An unneeded default must not fail the command that needs no default.

    Refusing an empty ambient selector protects the resolution it corrupts.
    `bn close --all` and `bn close <path>` resolve nothing -- the caller said
    what to close -- so the broken default is never consulted, and failing
    them turns a stale shell variable into "the cleanup verb no longer runs".
    Worse, the refusal they produced came from close's operand-conflict guard
    ("Pass --target or --all, not both"), naming a flag the caller never
    typed, because the empty value had been filled into `args.target` where
    that guard counts it as a GIVEN operand.

    Both spellings and both ambient sources, because the guard that produced
    the wrong refusal is per-operand and the two sources fill the same field.
    """
    from bn import session_state

    all_env = _close_run(monkeypatch, ["close", "--all"], {"BN_TARGET": "   "},
                         selectors=("only.bin",))
    path_env = _close_run(monkeypatch, ["close", "/tmp/bn-not-a-real-target"],
                          {"BN_TARGET": "   "}, selectors=("only.bin",))

    monkeypatch.delenv("BN_TARGET")
    monkeypatch.setattr(session_state, "read", lambda: {"target": ""})
    all_pin = _close_run(monkeypatch, ["close", "--all"], selectors=("only.bin",))
    path_pin = _close_run(monkeypatch, ["close", "/tmp/bn-not-a-real-target"],
                          selectors=("only.bin",))

    for label, (rc, sent) in (("--all under an empty export", all_env),
                              ("a path under an empty export", path_env),
                              ("--all under an empty pin", all_pin),
                              ("a path under an empty pin", path_pin)):
        assert rc == 0 and [op for op, _ in sent] == ["close_binary"], (
            f"close with {label} names what to close and consults no default, "
            f"so it must still run; got rc={rc} sent={sent}")


def _fanout_pairs(monkeypatch, capsys, argv, env=None, sticky=None):
    """Run a fan-out read; return its (instance, target) pairs and auto-expansion.

    Two instances, one of them holding TWO targets: that is the only shape
    where "apply the selector to every instance" and "survey every target"
    produce different answers, so it is the shape this question has to be
    asked in.
    """
    import json as _json
    import types

    import bn.cli

    insts = [types.SimpleNamespace(instance_id="solo"),
             types.SimpleNamespace(instance_id="multi")]
    monkeypatch.setattr(bn.cli, "list_instances", lambda: insts)
    monkeypatch.setattr(bn.cli, "instance_selector", lambda i: i.instance_id)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: dict(sticky or {}))

    def fake_send_request(op, *, params=None, target=None, instance_id=None,
                          **kwargs):
        if op == "list_targets":
            rows = ([{"target_id": "m-t1"}, {"target_id": "m-t2"}]
                    if instance_id == "multi" else [{"target_id": "solo-t1"}])
            return {"ok": True, "result": rows}
        return {"ok": True, "result": {"kind": "sections", "items": [], "total": 0}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    # Each sub-case starts from NO export. `monkeypatch.setenv` lives for the
    # whole test, and the export BEATS the pin, so an earlier exported
    # sub-case would otherwise still be in the environment for a later pinned
    # one -- the pin would never be read and `pinned == exported` would be
    # comparing the export to itself.
    monkeypatch.delenv("BN_TARGET", raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)

    assert bn.cli.main(argv) == 0
    payload = _json.loads(capsys.readouterr().out)
    return (sorted((row["instance"], row.get("target"))
                   for row in payload["instances"]),
            payload.get("auto_expanded_instances"))


def test_an_ambient_selector_does_not_narrow_an_all_instances_survey(
        monkeypatch, capsys):
    """The OTHER consumer of the ambient marker, and the one nothing pinned.

    `--all-instances` asks two different questions of a `-t`: an explicit one
    is a choice, applied to every instance, while an AMBIENT one is not -- it
    must not suppress the multi-target auto-survey (#368 facet 1, already
    pinned for the sticky pin in test_cli_core.py). Making `BN_TARGET` ambient
    in round 3 moved the export from the first answer to the second, which is
    a real change to a read surface and was pinned by nothing: the export half
    of this test passes at the round-2 head and at this one, for OPPOSITE
    reasons, if you only assert an exit code.

    So the three cases are asserted together, and the export is asserted to
    equal the SURVEY, not merely "not an error": a bare read under
    `--all-instances` still surveys every target rather than treating the
    export as a chosen one (`-t` is how to name one exact target), and the pin
    is carried along because the two ambient sources must not drift apart.
    """
    survey = ([("multi", "m-t1"), ("multi", "m-t2"), ("solo", "solo-t1")],
              ["multi"])

    argv = ["sections", "--all-instances", "--format", "json"]
    exported = _fanout_pairs(monkeypatch, capsys, argv,
                             env={"BN_TARGET": "beta.bin"})
    pinned = _fanout_pairs(monkeypatch, capsys, argv,
                           sticky={"target": "beta.bin"})
    explicit = _fanout_pairs(monkeypatch, capsys,
                             ["-t", "beta.bin", *argv],
                             env={"BN_TARGET": "alpha.bin"})

    assert exported == survey, (
        "an exported BN_TARGET is ambient: --all-instances must still survey "
        f"every target rather than apply it per instance; got {exported}")
    assert pinned == exported, (
        "the sticky pin and the export are the same ambient value from two "
        f"sources and must fan out alike; pin={pinned} export={exported}")
    assert explicit == ([("multi", "beta.bin"), ("solo", "beta.bin")], None), (
        "an explicit -t IS a choice: it must apply to every instance and "
        f"suppress the survey, even with a different value exported; got {explicit}")


def test_a_broken_ambient_default_does_not_break_a_fan_out_survey(
        monkeypatch, capsys):
    """A survey consults no selector, so a broken one cannot corrupt it.

    `--all-targets` reads every open target by definition, and under
    `--all-instances` an ambient value is already not the explicit choice
    that would narrow the run. Neither resolves anything from the default,
    so refusing them because a shell variable is empty is not a safety
    guarantee -- it is a straight regression: at base an empty pin was never
    filled at all and the same survey returned its rows.

    Asserted as EQUALITY with the no-ambient run rather than "rc 0", because
    the failure this guards against is the survey silently narrowing, not
    only erroring, and both spellings of both sources are carried because
    the refusal they hit was one shared check.
    """
    for argv in (["sections", "--all-instances", "--format", "json"],
                 ["sections", "--all-targets", "--format", "json"]):
        clean = _fanout_pairs(monkeypatch, capsys, argv)
        for label, kwargs in (
                ("an empty export", {"env": {"BN_TARGET": ""}}),
                ("a whitespace export", {"env": {"BN_TARGET": "   "}}),
                ("an empty pin", {"sticky": {"target": ""}}),
                ("a whitespace pin", {"sticky": {"target": "   "}})):
            got = _fanout_pairs(monkeypatch, capsys, argv, **kwargs)
            assert got == clean, (
                f"{argv[1]} under {label} consults no selector, so it must "
                f"read exactly what it reads with none: got {got}, "
                f"expected {clean}")


def _ambient_run(monkeypatch, argv, *, env=None, sticky=None,
                 selectors=("only.bin",)):
    """Run *argv* through `main` under one ambient-target state.

    Returns `(rc, [(op, target, params), ...])` -- the exit code plus every
    request that reached the transport, the selector it carried in the
    ENVELOPE and the params it carried in the PAYLOAD. Both halves, because
    a blank selector leaked through the payload once while the envelope was
    clean: `batch apply` writes the selector into the manifest it sends, so
    a probe that reads only `target=` cannot see it. The op list is also
    what separates "refused before anything was sent" from "asked the bridge
    and got an unrelated error".

    Pins a nonexistent instance so no probe can reach a live bridge, and
    stubs `list_instances` empty so `load`'s ambient-routing guard sees a
    single-bridge machine.
    """
    import bn.cli
    from bn.transport import send_request as real_send_request

    sent: list[tuple[str, object, dict]] = []

    def fake_send_request(op, *, params=None, target=None, timeout=None,
                          default_timeout=None, connect_retries=4,
                          instance_id=None, spawn_missing_named=False,
                          resolved=False, idle_probe=False):
        sent.append((op, target, dict(params or {})))
        if op == "list_targets":
            return {"ok": True, "result": [
                {"target_id": f"1:1:{i}", "selector": sel}
                for i, sel in enumerate(selectors, start=1)]}
        if op == "close_binary":
            return {"ok": True, "result": {"closed": [{"selector": target}],
                                           "count": 1}}
        if op == "load_binary":
            return {"ok": True, "result": {"target_id": "1:1:9",
                                           "selector": "loaded.bin"}}
        if op == "save_database":
            return {"ok": True, "result": {"path": "/tmp/bn-not-a-real.bndb"}}
        if op == "batch_apply":
            return {"ok": True, "result": {"results": [{"status": "ok"}],
                                           "success": True}}
        return {"ok": True, "result": []}

    # The stub must be no more forgiving than the transport it stands in for:
    # a `**kwargs` fake swallows a mis-named keyword that would be a
    # production TypeError, so the signature is asserted against the real one
    # rather than re-typed and hoped for.
    assert (inspect.signature(fake_send_request).parameters.keys()
            == inspect.signature(real_send_request).parameters.keys()), (
        "the ambient stub has drifted from bn.transport.send_request")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: dict(sticky or {}))
    monkeypatch.setenv("BN_INSTANCE", "prfleet-nonexistent-889")
    # Each cell starts from NO export: `setenv` lives for the whole test and
    # the export BEATS the pin, so a leftover export would make a "pin" cell
    # measure the export again.
    monkeypatch.delenv("BN_TARGET", raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    return bn.cli.main(argv), sent


# The four ways an ambient source can supply a value that is not a selector:
# two sources x two spellings. They are carried together everywhere below
# because each round of this fix has repaired one and left the other.
_BROKEN_AMBIENT = (
    ("an empty export", {"env": {"BN_TARGET": ""}}),
    ("a whitespace export", {"env": {"BN_TARGET": "   "}}),
    ("an empty pin", {"sticky": {"target": ""}}),
    ("a whitespace pin", {"sticky": {"target": "   "}}),
)


def test_a_broken_ambient_default_does_not_refuse_the_verb_that_creates_a_target(
        monkeypatch, tmp_path):
    """`bn load <path>` cannot need a resolved target: it MAKES one.

    `_apply_sticky_defaults` fills `args.target` on EVERY namespace, including
    the stems that have no `-t` of their own, so an unassigned export (or an
    empty pin) put an empty string on `load`'s namespace too -- and the
    pre-dispatch refusal then failed the one command whose entire job is to
    open the target everything else resolves. rc 2 with nothing sent, where
    three of the four cells run at the merge base.

    Asserted against the no-ambient run's shape rather than "not 2": the
    failure to guard against is `load` quietly not sending, and an exit code
    alone cannot tell a refused selector from a bridge that declined.
    """
    binary = tmp_path / "prog.bin"
    binary.write_bytes(b"\x7fELF\x00")

    clean = _ambient_run(monkeypatch, ["load", str(binary)])
    assert (clean[0], [op for op, _t, _p in clean[1]]) == (0, ["load_binary"]), clean

    for label, kwargs in _BROKEN_AMBIENT:
        rc, sent = _ambient_run(monkeypatch, ["load", str(binary)], **kwargs)
        assert (rc, [op for op, _t, _p in sent]) == (0, ["load_binary"]), (
            f"`bn load <path>` under {label} names what to act on and resolves "
            f"no target, so a broken ambient default has nothing to corrupt; "
            f"got rc={rc} sent={sent}")
        assert [t for _op, t, _p in sent] == [None], (
            f"`load` must not forward the ambient value at all under {label}; "
            f"got {sent}")


def test_a_broken_ambient_default_is_judged_where_it_would_be_used(monkeypatch,
                                                                   tmp_path):
    """The refusal belongs at the consumption site, not on an exempt-verb list.

    Three consecutive review rounds each found one more verb the pre-dispatch
    gate should never have touched (`close --all`/`close <path>`, then the
    `--all-instances`/`--all-targets` surveys, then `bn load`), because the
    question it asked was "is the ambient default broken, and is this command
    exempt?" -- which can only ever be answered by naming commands, and the
    list is only ever as complete as the last review.

    Asked at the point the value is actually reached for, the same question
    needs no list: an empty ambient value is the ABSENCE of a selector, so a
    command that must resolve one hits the refusal and a command that says
    what to act on some other way is untouched. This test states that as the
    contract -- refusal IFF the invocation resolves its target from the
    default -- over both classes at once, so adding a fourth exemption cannot
    satisfy it and neither can deleting the refusal.

    The unaffected half compares the WHOLE request, envelope and payload, not
    just the exit code: an equality assertion over (op, target, params) sees a
    blank value filled into a payload; "rc 0" does not.
    """
    binary = tmp_path / "prog.bin"
    binary.write_bytes(b"\x7fELF\x00")

    # Resolves its target FROM the ambient default (an explicit `-t` is absent,
    # so the single-open auto-pick would stand in for the broken value).
    resolving = (["function", "list"], ["close"])
    # Says what to act on some other way: a path to open, `--all`, the
    # bridge-side single-open resolution, every open target by construction.
    naming_its_own = (["load", str(binary)],
                      ["close", "--all"],
                      ["save"],
                      ["sections", "--all-targets", "--format", "json"])

    for argv in resolving:
        for label, kwargs in _BROKEN_AMBIENT:
            rc, sent = _ambient_run(monkeypatch, argv, **kwargs)
            assert (rc, sent) == (2, []), (
                f"`bn {' '.join(argv)}` resolves its target from the ambient "
                f"default, so {label} is the resolution it corrupts and must "
                f"be refused before anything is sent; got rc={rc} sent={sent}")

    for argv in naming_its_own:
        clean = _ambient_run(monkeypatch, argv)
        for label, kwargs in _BROKEN_AMBIENT:
            got = _ambient_run(monkeypatch, argv, **kwargs)
            assert got == clean, (
                f"`bn {' '.join(argv)}` resolves nothing from the ambient "
                f"default, so under {label} it must send exactly what it "
                f"sends with the variable unset -- envelope AND payload; got "
                f"{got}, expected {clean}")


def test_an_empty_ambient_value_never_reaches_the_bridge_as_a_selector(
        monkeypatch, tmp_path):
    """The hazard is the empty STRING, and dropping it must not forward it.

    The bridge collapses an empty selector to the focused GUI view with no
    count check, which is why an empty ambient value may never be sent. The
    inversion answers "not a selector" with the ABSENCE of one -- `None` --
    and the difference matters: `None` goes to the bridge's own single-open
    resolution and its #688 destructive gate, where `""` goes to whichever
    tab has focus.

    Two places can carry a selector -- the envelope and the params -- so the
    sweep reads both halves of every request.
    """
    binary = tmp_path / "prog.bin"
    binary.write_bytes(b"\x7fELF\x00")

    for argv in (["function", "list"], ["close"], ["close", "--all"],
                 ["save"], ["load", str(binary)],
                 ["sections", "--all-targets", "--format", "json"]):
        for label, kwargs in _BROKEN_AMBIENT:
            _rc, sent = _ambient_run(monkeypatch, argv, **kwargs)
            blank = [(op, where, value)
                     for op, target, params in sent
                     for where, value in (("envelope", target),
                                          ("params.target",
                                           params.get("target")))
                     if value is not None and not str(value).strip()]
            assert blank == [], (
                f"`bn {' '.join(argv)}` under {label} forwarded a blank "
                f"selector; the bridge would resolve it to the focused view: "
                f"{blank}")


def test_a_typed_empty_target_is_still_refused_on_a_fan_out_survey(monkeypatch):
    """Dropping the AMBIENT half at the survey must not drop the TYPED half.

    The survey never reaches the shared resolver, so the "a `-t \"\"` the
    caller typed is a broken argument" rule is stated a second time on that
    path -- and a rule stated twice can drift. Neutralising the survey copy
    left this module entirely green, which means the coverage for it lived
    somewhere this PR does not touch. Pin it here, beside the ambient cases
    it has to stay distinguishable from.
    """
    for flag in ("--all-instances", "--all-targets"):
        rc, sent = _ambient_run(
            monkeypatch, ["-t", "", "sections", flag, "--format", "json"])
        assert (rc, sent) == (2, []), (
            f"an explicit `-t ''` with {flag} is a broken argument, not a "
            f"broken default, so the survey must refuse it with nothing "
            f"sent; got rc={rc} sent={sent}")


def test_a_valid_ambient_selector_still_steers_the_verbs_that_forward_it(
        monkeypatch, tmp_path):
    """"Unaffected by a BROKEN default" is not "ignores the ambient value".

    Those are two different statements about the same list, and the docs
    conflated them: `bn save` and `bn load` are unaffected by an EMPTY
    ambient value, but they consume a VALID one and forward it as the
    request target -- so an exported selector really does decide which
    analysis database a bare `bn save` overwrites. That is the one
    destructive verb in the list an ambient value steers, and the reference
    now says so; this pins the behaviour it describes, so the sentence
    cannot quietly become false.

    The bare destructive `close` is carried as the contrast: it is the verb
    that ignores a valid ambient value outright, and asserting only the
    forwarding half would stay green if that guarantee were deleted.
    """
    binary = tmp_path / "prog.bin"
    binary.write_bytes(b"\x7fELF\x00")

    for source, kwargs in (("an exported selector", {"env": {"BN_TARGET": "only.bin"}}),
                           ("a pinned selector", {"sticky": {"target": "only.bin"}})):
        for argv, op in ((["save"], "save_database"),
                         (["load", str(binary)], "load_binary")):
            rc, sent = _ambient_run(monkeypatch, argv, **kwargs)
            assert (rc, [(o, t) for o, t, _p in sent]) == (0, [(op, "only.bin")]), (
                f"`bn {' '.join(argv)}` forwards {source} as its request "
                f"target; got rc={rc} sent={sent}")

        rc, sent = _ambient_run(monkeypatch, ["close"], **kwargs)
        assert [(o, t) for o, t, _p in sent] == [("list_targets", None),
                                                 ("close_binary", "1:1:1")], (
            f"a bare destructive `close` must IGNORE {source} and resolve the "
            f"single open target itself; got {sent}")


def test_bn_target_is_scrubbed_from_the_test_environment():
    """An ambient BN_TARGET would redirect every test that passes no selector.

    The multi-target refusals exist precisely to fire when nothing was given;
    an exported value stops them firing and the suite goes green for the wrong
    reason. Same argument that put BN_INSTANCE on this list.
    """
    from conftest import SCRUBBED_ENV_VARS

    assert "BN_TARGET" in SCRUBBED_ENV_VARS


# --- M-01: session stop/restart must not silently discard unsaved mutations ---


def _unsaved_guard_fixture(monkeypatch, rows, *, instance_id="fix-1", listing=None):
    """Wire a live instance whose `list_targets` answers *rows*; record ops.

    *listing*, when given, REPLACES the answer: a callable the probe runs
    instead (raise a `BridgeError` for a bridge that was reached but did not
    answer, a `BridgeUnreachableError` for one that was not reached, or return
    an envelope). `calls` records `(op, params)`; the probe's keyword
    arguments are kept in `calls.probe_kwargs`.
    """
    import pathlib

    from bn.transport import BridgeInstance

    old = _fake_bridge_instance(instance_id, pid=500)  # noqa: F405
    new = BridgeInstance(
        pid=999, socket_path=pathlib.Path("/tmp/new.sock"),
        registry_path=pathlib.Path("/tmp/new.json"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id=instance_id,
    )

    class _Calls(list):
        probe_kwargs: dict = {}

    calls = _Calls()

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, **kw):
        calls.append((op, params))
        return {"ok": True, "result": {"path": (params or {}).get("path")}}

    def fake_to_instance(instance, op, *, params=None, target=None, **kw):
        calls.append((op, params))
        calls.probe_kwargs = dict(kw)
        if listing is not None:
            return listing()
        return {"ok": True, "result": rows}

    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(bn.cli, "_send_request_to_instance", fake_to_instance)
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: True)
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None, **kw: new)
    _fake_signaller(monkeypatch)
    return calls


_UNSAVED_ROWS = [
    {"filename": "/work/parser", "selector": "parser", "target_id": "t1",
     "analysis_state": "full", "unsaved": True},
    {"filename": "/work/helper", "selector": "helper", "target_id": "t2",
     "analysis_state": "full", "unsaved": False},
]


@pytest.mark.parametrize("verb", ["restart", "stop"])
def test_session_lifecycle_refuses_to_discard_unsaved_targets(monkeypatch, capsys, verb):
    calls = _unsaved_guard_fixture(monkeypatch, _UNSAVED_ROWS)

    rc = bn.cli.main(["session", verb, "fix-1"])

    assert rc == 2
    err = capsys.readouterr().err
    assert "unsaved changes" in err
    assert "-t parser" in err and "-t helper" not in err
    assert "bn -i fix-1 -t parser save" in err
    assert "--discard-unsaved" in err
    # Nothing was torn down: the listing is the only request made.
    assert [op for op, _ in calls] == ["list_targets"]
    assert not _FakeSignaller.instances or not _FakeSignaller.instances[0].sent


def test_restart_unsaved_on_legacy_numeric_filename_suggests_a_usable_save(monkeypatch, capsys):
    calls = _unsaved_guard_fixture(monkeypatch, [
        {"filename": "/samples/2", "selector": "2", "view_id": "1",
         "target_id": "500:1:11", "unsaved": True},
    ])
    assert bn.cli.main(["session", "restart", "fix-1"]) == 2
    message = capsys.readouterr().err
    assert "bn -i fix-1 -t 500:1:11 save" in message
    assert "-t 2" not in message
    assert [op for op, _ in calls] == ["list_targets"]


def test_session_restart_discard_unsaved_proceeds_and_discloses(monkeypatch, capsys):
    calls = _unsaved_guard_fixture(monkeypatch, _UNSAVED_ROWS)

    rc = bn.cli.main(["session", "restart", "fix-1", "--discard-unsaved", "--format", "json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["restarted"] is True
    # `selector` + `path` only: the pre-restart target id names a target the
    # restart tore down, and its reloaded successor has a new one.
    assert payload["discarded_unsaved"] == [{"selector": "parser", "path": "/work/parser"}]
    ops = [op for op, _ in calls]
    assert "shutdown" in ops
    assert sorted(p["path"] for op, p in calls if op == "load_binary") == ["/work/helper", "/work/parser"]


def test_session_restart_discard_unsaved_text_discloses_like_close(monkeypatch, capsys):
    _unsaved_guard_fixture(monkeypatch, _UNSAVED_ROWS)

    rc = bn.cli.main(["session", "restart", "fix-1", "--discard-unsaved"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "- /work/parser  [unsaved changes discarded]" in out
    assert "/work/helper  [unsaved" not in out
    assert "warning: unsaved mutations were discarded" in out


def test_session_stop_discard_unsaved_proceeds_and_discloses(monkeypatch, capsys):
    calls = _unsaved_guard_fixture(monkeypatch, _UNSAVED_ROWS)

    rc = bn.cli.main(["session", "stop", "fix-1", "--discard-unsaved", "--format", "json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stopped"] is True
    assert payload["discarded_unsaved"] == [{"selector": "parser", "path": "/work/parser"}]
    assert [op for op, _ in calls] == ["list_targets", "shutdown"]


def test_session_stop_discard_unsaved_text_discloses_like_close(monkeypatch, capsys):
    _unsaved_guard_fixture(monkeypatch, _UNSAVED_ROWS)

    rc = bn.cli.main(["session", "stop", "fix-1", "--discard-unsaved"])

    assert rc == 0
    out = capsys.readouterr().out
    assert out.startswith("stopped: fix-1\n")
    assert "- /work/parser  [unsaved changes discarded]" in out
    assert "warning: unsaved mutations were discarded" in out


def test_session_stop_that_does_not_converge_claims_no_discard(monkeypatch, capsys):
    # #925 review P3: `discarded_unsaved` is a statement about a stop that
    # COMPLETED. The non-converged branch reports a process still alive (rc 1,
    # `stopped: false`), so a `[unsaved changes discarded]` row under it would
    # claim a discard the command did not perform.
    _unsaved_guard_fixture(monkeypatch, _UNSAVED_ROWS)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: False)

    rc = bn.cli.main(["session", "stop", "fix-1", "--discard-unsaved", "--format", "json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["stopped"] is False
    assert "discarded_unsaved" not in payload

    rc = bn.cli.main(["session", "stop", "fix-1", "--discard-unsaved"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "[unsaved changes discarded]" not in out
    assert "warning: unsaved mutations were discarded" not in out


@pytest.mark.parametrize("verb", ["restart", "stop"])
def test_session_lifecycle_without_unsaved_targets_is_unchanged(monkeypatch, capsys, verb):
    clean = [dict(row, unsaved=False) for row in _UNSAVED_ROWS]
    calls = _unsaved_guard_fixture(monkeypatch, clean)

    rc = bn.cli.main(["session", verb, "fix-1", "--format", "json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "discarded_unsaved" not in payload
    assert "shutdown" in [op for op, _ in calls]


# --- #925 review P1/P2: "could not reach" vs "reached but could not answer" ---


_PROBE_TIMEOUT_ERROR = (
    "Timed out waiting for Binary Ninja bridge pid 500 at /tmp/fix-1.sock after 5s "
    "(op 'list_targets'). The bridge may be busy with analysis; inspect progress "
    "with `bn -i fix-1 target info`, then raise or disable the limit with "
    "BN_REQUEST_TIMEOUT=<seconds|0> if the operation is intentionally long."
)


def _raising(exc):
    def listing():
        raise exc
    return listing


def _unanswered_listings():
    """Every way a LIVE bridge fails to answer the unsaved probe."""
    from bn.transport import BridgeError

    return [
        pytest.param(_raising(BridgeError(_PROBE_TIMEOUT_ERROR)), id="probe-timeout"),
        pytest.param(
            _raising(BridgeError(
                "Unable to enumerate every open BinaryView tab: a UI query raised mid-walk"
            )),
            id="strict-walk-refused",
        ),
        pytest.param(
            lambda: {"ok": False, "error": "Unable to enumerate every open BinaryView tab"},
            id="ok-false-envelope",
        ),
        pytest.param(
            lambda: {"ok": True, "result": [{"filename": "/work/parser", "selector": "parser"}]},
            id="rows-without-unsaved-ledger",
        ),
        pytest.param(lambda: {"ok": True, "result": "parser"}, id="malformed-listing"),
    ]


@pytest.mark.parametrize("verb", ["restart", "stop"])
@pytest.mark.parametrize("listing", _unanswered_listings())
def test_session_lifecycle_refuses_when_a_live_bridge_does_not_answer(
    monkeypatch, capsys, verb, listing
):
    # #925 review P1 (both reviewers): `list_targets` takes the bridge's read
    # lock, which a `py exec` under the write lock holds, while `shutdown`
    # takes none -- so the probe timed out, was read as "no targets", and the
    # stop went through with the unsaved rename lost. "Reached but did not
    # answer" is "cannot verify", never "nothing to lose": refuse, send nothing.
    calls = _unsaved_guard_fixture(monkeypatch, _UNSAVED_ROWS, listing=listing)
    monkeypatch.setattr(
        bn.cli, "spawn_instance",
        lambda instance_id=None: pytest.fail("must not respawn after refusing"),
    )

    rc = bn.cli.main(["session", verb, "fix-1", "--format", "json"])

    assert rc == 2
    err = capsys.readouterr().err
    assert f"session {verb}: cannot verify whether instance fix-1 has unsaved changes" in err
    assert "no shutdown was sent" in err
    assert "--discard-unsaved" in err
    assert [op for op, _ in calls] == ["list_targets"]
    assert not _FakeSignaller.instances or not _FakeSignaller.instances[0].sent


@pytest.mark.parametrize("verb", ["restart", "stop"])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("discard", [False, True])
def test_gui_lifecycle_never_escalates_to_process_signals(
    monkeypatch, capsys, verb, legacy, discard
):
    calls = _unsaved_guard_fixture(
        monkeypatch, _UNSAVED_ROWS, instance_id=None if legacy else "owned-gui"
    )
    inst = bn.cli.find_lifecycle_instance("default" if legacy else "owned-gui")
    if not legacy:
        inst.meta["gui"] = True
    argv = ["session", verb, "default" if legacy else "owned-gui", "--format", "json"]
    if discard:
        argv.append("--discard-unsaved")
    assert bn.cli.main(argv) == 2
    assert "only supported for headless sessions" in capsys.readouterr().err
    assert calls == []
    assert not _FakeSignaller.instances


def test_session_stop_discard_unsaved_proceeds_past_an_unanswered_probe(monkeypatch, capsys):
    # `--discard-unsaved` is the consent: the stop proceeds, says on stderr
    # that it could not verify, and claims no discard it cannot name.
    from bn.transport import BridgeError

    calls = _unsaved_guard_fixture(
        monkeypatch, _UNSAVED_ROWS, listing=_raising(BridgeError(_PROBE_TIMEOUT_ERROR))
    )

    rc = bn.cli.main(["session", "stop", "fix-1", "--discard-unsaved", "--format", "json"])

    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["stopped"] is True
    assert "discarded_unsaved" not in payload
    assert "could not verify whether instance fix-1 has unsaved changes" in captured.err
    assert "stopping anyway" in captured.err
    assert [op for op, _ in calls] == ["list_targets", "shutdown"]


def test_session_restart_discard_unsaved_proceeds_past_an_unanswered_probe(monkeypatch, capsys):
    # With the flag, a refused strict walk is what it was before #925: the
    # restart happens, reloads nothing, and says so (#620 fields, rc 1).
    from bn.transport import BridgeError

    calls = _unsaved_guard_fixture(
        monkeypatch, _UNSAVED_ROWS, listing=_raising(BridgeError(
            "Unable to enumerate every open BinaryView tab: a UI query raised mid-walk"
        )),
    )

    rc = bn.cli.main(["session", "restart", "fix-1", "--discard-unsaved", "--format", "json"])

    assert rc == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["restarted"] is True
    assert payload["loaded"] == []
    assert payload["reload_capture_failed"] is True
    assert payload["reload_capture_error"].startswith("Unable to enumerate every open BinaryView tab")
    assert "discarded_unsaved" not in payload
    assert "could not list open targets before restarting fix-1" in captured.err
    assert "shutdown" in [op for op, _ in calls]


@pytest.mark.parametrize("verb", ["restart", "stop"])
def test_session_lifecycle_probe_has_its_own_short_budget(monkeypatch, verb):
    # The probe waits behind the bridge's read lock, so inheriting
    # BN_REQUEST_TIMEOUT (600s by default, unbounded under `off`) made a stop
    # that used to answer in two seconds wait out whatever the bridge was
    # doing. Applied `resolved=True`, exactly like `session list`'s sweep, so
    # the environment cannot widen it.
    from bn.commands.admin import _UNSAVED_PROBE_TIMEOUT

    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "off")
    calls = _unsaved_guard_fixture(monkeypatch, [dict(row, unsaved=False) for row in _UNSAVED_ROWS])

    assert bn.cli.main(["session", verb, "fix-1", "--format", "json"]) == 0
    assert calls.probe_kwargs["timeout"] == _UNSAVED_PROBE_TIMEOUT
    assert calls.probe_kwargs["resolved"] is True
    assert calls.probe_kwargs["idle_probe"] is True
    assert calls[0] == ("list_targets", {"strict": True})


def test_session_stop_dead_bridge_skips_the_unsaved_guard(monkeypatch, capsys):
    # A bridge that cannot be REACHED holds nothing the guard could ask about,
    # and is exactly the one `session stop` must still be able to stop (#694).
    # `BridgeUnreachableError` is what the transport raises for that case and
    # nothing else (tests/test_transport.py pins which failures are which).
    import signal as signal_mod

    from bn.transport import BridgeError, BridgeUnreachableError

    def fail(*a, **kw):
        raise BridgeUnreachableError("bridge_not_running: gone")

    def no_shutdown(*a, **kw):
        raise BridgeError("Failed to contact Binary Ninja bridge")

    monkeypatch.setattr(bn.cli, "send_request", no_shutdown)
    monkeypatch.setattr(bn.cli, "_send_request_to_instance", fail)
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance", lambda target: _unreachable_fake_instance("fix-1")
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kw: True)
    signallers = _fake_signaller(monkeypatch)

    rc = bn.cli.main(["session", "stop", "fix-1", "--format", "json"])

    assert rc == 0
    assert signallers[0].sent == [signal_mod.SIGTERM]
    assert json.loads(capsys.readouterr().out)["method"] == "sigterm"


def test_marked_single_file_skill_upgrades_and_discards_local_edits(
    tmp_path, monkeypatch, capsys
):
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    assert bn.cli.main(["skill", "install", "--mode", "copy"]) == 0
    (dest / "SKILL.md").write_text("local edit")
    (dest / "removed-upstream.md").write_text("old copy content")
    (skill / "SKILL.md").write_text("new version")
    capsys.readouterr()

    before = _install_disk_snapshot(tmp_path)
    assert bn.cli.main(["skill", "install", "--mode", "copy", "--format", "json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["force_ready"] is True
    assert result["force_plan"][0]["allowed"] is True
    assert _install_disk_snapshot(tmp_path) == before
    assert bn.cli.main(["skill", "install", "--mode", "copy", "--force"]) == 0
    assert (dest / "SKILL.md").read_text() == "new version"
    assert not (dest / "removed-upstream.md").exists()


@pytest.mark.parametrize("marker", ["missing", "invalid_json", "wrong_artifact", "symlink", "directory"])
def test_force_refuses_unproved_copy_even_when_all_source_bytes_match(
    tmp_path, monkeypatch, capsys, marker
):
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    dest.mkdir()
    (dest / "SKILL.md").write_bytes((skill / "SKILL.md").read_bytes())
    marker_path = dest / ".bn-copy-install.json"
    if marker == "invalid_json":
        marker_path.write_text("{")
    elif marker in ("wrong_artifact", "symlink"):
        identity = {"format": "bn-copy-install-v1", "artifact": "other"}
        if marker == "symlink":
            identity["artifact"] = skill.name
            outside = tmp_path / "identity.json"
            outside.write_text(json.dumps(identity))
            marker_path.symlink_to(outside)
        else:
            marker_path.write_text(json.dumps(identity))
    elif marker == "directory":
        marker_path.mkdir()

    assert bn.cli.main(["skill", "install", "--mode", "copy", "--force"]) == 2
    err = capsys.readouterr().err
    assert "ownership cannot be proved" in err
    assert "unmarked older copy" in err
    assert "Move this destination aside by hand" in err
    assert "not a previous install" not in err


def test_forced_skill_install_lists_every_blocker_and_preserves_linked_checkout(
    tmp_path, monkeypatch, capsys
):
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    source_root = skill.parent
    for name in ("another", "third"):
        sibling = source_root / name
        sibling.mkdir()
        (sibling / "SKILL.md").write_text(name)
    old = tmp_path / "older-checkout" / "skills"
    old.mkdir(parents=True)
    for source in source_root.iterdir():
        copy = old / source.name
        copy.mkdir()
        (copy / "SKILL.md").write_bytes((source / "SKILL.md").read_bytes())
    (old / "sample" / "SKILL.md").write_text("local edits in another checkout")
    dest.parent.rmdir()
    dest.parent.symlink_to(old)
    before = _install_disk_snapshot(tmp_path)

    assert bn.cli.main(["skill", "install", "--format", "json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["force_ready"] is False
    assert len(result["force_plan"]) == 3
    assert all(not row["allowed"] for row in result["force_plan"])
    assert _install_disk_snapshot(tmp_path) == before
    assert bn.cli.main(["skill", "install", "--force"]) == 2
    err = capsys.readouterr().err
    for source in source_root.iterdir():
        assert str(old / source.name) in err
    assert (old / "sample" / "SKILL.md").read_text() == "local edits in another checkout"


@pytest.mark.parametrize("mode", [0o444, 0o400, 0o500, 0o555])
def test_force_replaces_read_only_empty_directory_without_search(
    tmp_path, monkeypatch, capsys, mode
):
    if os.geteuid() == 0:
        from conftest import refuse_silent_skip
        refuse_silent_skip("root bypasses the permissions this case denies")
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    dest.mkdir()
    dest.chmod(mode)
    try:
        before = _install_disk_snapshot(tmp_path)
        assert bn.cli.main(["skill", "install", "--mode", "copy", "--format", "json"]) == 1
        assert json.loads(capsys.readouterr().out)["force_ready"] is True
        assert _install_disk_snapshot(tmp_path) == before
        assert bn.cli.main(["skill", "install", "--mode", "copy", "--force"]) == 0
        assert (dest / "SKILL.md").read_bytes() == (skill / "SKILL.md").read_bytes()
    finally:
        if dest.is_dir():
            dest.chmod(0o755)


def test_force_dry_run_includes_current_destinations_that_block_the_whole_run(
    tmp_path, monkeypatch, capsys
):
    if os.geteuid() == 0:
        from conftest import refuse_silent_skip
        refuse_silent_skip("root bypasses the permissions this case denies")
    skill, dest = _one_skill_source(tmp_path, monkeypatch)
    assert bn.cli.main(["skill", "install", "--mode", "copy"]) == 0
    codex_root = tmp_path / "codex" / "skills"
    codex_root.mkdir(parents=True)
    other = codex_root / skill.name
    other.symlink_to(tmp_path / "gone")
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: codex_root)
    dest.chmod(0o555)
    capsys.readouterr()
    try:
        before = _install_disk_snapshot(tmp_path)
        assert bn.cli.main(["skill", "install", "--mode", "copy", "--format", "json"]) == 1
        result = json.loads(capsys.readouterr().out)
        assert result["force_ready"] is False
        verdicts = {row["destination"]: row for row in result["force_plan"]}
        assert verdicts[str(dest)]["allowed"] is False
        assert verdicts[str(other)]["allowed"] is True
        assert _install_disk_snapshot(tmp_path) == before
        assert bn.cli.main(["skill", "install", "--mode", "copy", "--force"]) == 2
        assert os.readlink(other) == str(tmp_path / "gone")
    finally:
        dest.chmod(0o755)


def test_plugin_default_refusal_is_one_text_diagnostic_and_json_is_explicit(
    tmp_path, capsys
):
    dest = tmp_path / "foreign"
    dest.mkdir()
    (dest / "notes.txt").write_text("keep")
    argv = ["plugin", "install", "--dest", str(dest), "--force"]
    assert bn.cli.main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("Refusing to replace") == 1
    assert bn.cli.main(argv + ["--format", "json"]) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["ok"] is False


@pytest.mark.parametrize("installer", ["plugin", "skill"])
@pytest.mark.parametrize("upgrade", [False, True])
def test_copy_install_preserves_read_only_source_mode_and_writes_marker(
    tmp_path, monkeypatch, capsys, installer, upgrade
):
    if os.geteuid() == 0:
        from conftest import refuse_silent_skip
        refuse_silent_skip("root bypasses source directory write permissions")
    source, skill_dest = _one_skill_source(tmp_path, monkeypatch)
    if installer == "plugin":
        dest = tmp_path / "plugin-copy"
        monkeypatch.setattr(bn.cli, "plugin_source_dir", lambda: source)
        argv = ["plugin", "install", "--mode", "copy", "--dest", str(dest)]
    else:
        dest = skill_dest
        argv = ["skill", "install", "--mode", "copy"]
    if upgrade:
        assert bn.cli.main(argv) == 0
        (source / "SKILL.md").write_text("upgraded contents")
    source.chmod(0o555)
    capsys.readouterr()
    before = _install_disk_snapshot(source)
    try:
        if upgrade and installer == "skill":
            assert bn.cli.main(argv + ["--format", "json"]) == 1
            assert json.loads(capsys.readouterr().out)["force_ready"] is True
        assert bn.cli.main(argv + (["--force"] if upgrade else [])) == 0
        capsys.readouterr()
        assert _install_disk_snapshot(source) == before
        assert dest.stat().st_mode & 0o777 == 0o555
        assert (dest / "SKILL.md").read_bytes() == (source / "SKILL.md").read_bytes()
        identity = json.loads((dest / ".bn-copy-install.json").read_text())
        assert identity == {"format": "bn-copy-install-v1", "artifact": source.name}
        assert bn.cli.main(argv + ["--format", "json"]) == 0
        current = json.loads(capsys.readouterr().out)
        assert current["installed"] is False
        if installer == "skill":
            # The freshly installed source mode now blocks the next force run.
            assert current["force_ready"] is False
    finally:
        source.chmod(0o755)
        if dest.exists():
            dest.chmod(0o755)


@pytest.mark.parametrize("upgrade", [False, True])
def test_failed_marker_write_removes_prepared_copy_and_preserves_previous_install(
    tmp_path, monkeypatch, capsys, upgrade
):
    from pathlib import Path
    from bn.commands.admin import _install_tree

    source, dest = _one_skill_source(tmp_path, monkeypatch)
    if upgrade:
        assert bn.cli.main(["skill", "install", "--mode", "copy"]) == 0
        (source / "SKILL.md").write_text("next version")
    before = _install_disk_snapshot(dest) if upgrade else None
    siblings = set(dest.parent.iterdir())
    original_write = Path.write_text

    def fail_marker(path, data, *args, **kwargs):
        if path.name == ".bn-copy-install.json":
            original_write(path, "partial marker")
            raise PermissionError("injected marker write failure")
        return original_write(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_marker)
    # This is a write-time failure, not a preflight refusal: preparing and
    # cleaning a temporary copy can change parent mtimes. Check cleanup and
    # preservation of the live destination, including all of its metadata.
    with pytest.raises(bn.cli.BridgeError, match="injected marker write failure"):
        _install_tree(source, dest, mode="copy", force=upgrade)
    assert set(dest.parent.iterdir()) == siblings
    if upgrade:
        assert _install_disk_snapshot(dest) == before
    else:
        assert not dest.exists()


def test_all_current_skills_publish_every_force_blocker(tmp_path, monkeypatch, capsys):
    if os.geteuid() == 0:
        from conftest import refuse_silent_skip
        refuse_silent_skip("root bypasses read-only copy permissions")
    source, dest = _one_skill_source(tmp_path, monkeypatch)
    for name in ("second", "third"):
        skill = source.parent / name
        skill.mkdir()
        (skill / "SKILL.md").write_text(name)
    assert bn.cli.main(["skill", "install", "--mode", "copy"]) == 0
    destinations = [dest.parent / skill.name for skill in source.parent.iterdir()]
    for copy in destinations:
        copy.chmod(0o555)
    capsys.readouterr()
    try:
        before = _install_disk_snapshot(tmp_path)
        assert bn.cli.main(["skill", "install", "--mode", "copy", "--format", "json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["installed"] is False
        assert result["force_ready"] is False
        assert {row["destination"] for row in result["force_plan"]} == {
            str(copy) for copy in destinations
        }
        assert all(not row["allowed"] for row in result["force_plan"])
        assert _install_disk_snapshot(tmp_path) == before
        assert bn.cli.main(["skill", "install", "--mode", "copy"]) == 0
        text = capsys.readouterr().out
        for copy in destinations:
            assert str(copy) in text
        assert bn.cli.main(["skill", "install", "--mode", "copy", "--force"]) == 2
        err = capsys.readouterr().err
        for copy in destinations:
            assert str(copy) in err
    finally:
        for copy in destinations:
            copy.chmod(0o755)


@pytest.mark.parametrize("parent_file", [False, True])
def test_explicit_skill_refusal_publishes_whole_force_plan_without_installing(
    tmp_path, monkeypatch, capsys, parent_file
):
    sources = tmp_path / "sources"
    store = tmp_path / "store"
    for name in ("bn", "bn-re", "bn-vr"):
        source = sources / name
        source.mkdir(parents=True)
        (source / "SKILL.md").write_text(name)
    if parent_file:
        store.write_text("preserve parent file")
    else:
        (store / "bn").mkdir(parents=True)
        (store / "bn-re").mkdir()
        (store / "bn-re" / "mine.txt").write_text("preserve")
    monkeypatch.setattr(bn.cli, "skills_source_dir", lambda: sources)
    argv = ["skill", "install", "--dest", str(store)]
    before = _install_disk_snapshot(tmp_path)
    assert bn.cli.main(argv + ["--format", "json", "--out", str(tmp_path / "refusal.json")]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] is False
    assert result["force_ready"] is False
    assert result["installed_destinations"] == []
    verdicts = {row["destination"]: row["allowed"] for row in result["force_plan"]}
    assert verdicts == {
        str(store / "bn"): not parent_file,
        str(store / "bn-re"): False,
        str(store / "bn-vr"): not parent_file,
    }
    assert _install_disk_snapshot(tmp_path) == before
    assert bn.cli.main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    for name in ("bn", "bn-re", "bn-vr"):
        assert str(store / name) in captured.err
    assert bn.cli.main(argv + ["--force"]) == 2
    assert _install_disk_snapshot(tmp_path) == before


@pytest.mark.parametrize("explicit", [False, True])
def test_printed_root_link_recovery_preserves_checkout_and_reinstalls_outside_it(
    tmp_path, monkeypatch, capsys, explicit
):
    import shutil
    import subprocess

    source, _ = _one_skill_source(tmp_path, monkeypatch)
    old = tmp_path / "old checkout" / "skills"
    shutil.copytree(source.parent, old)
    (old / source.name / "SKILL.md").write_text("local edits in old checkout")
    root = tmp_path / "linked root's skills"
    root.symlink_to(old)
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: root)
    argv = ["skill", "install", "--mode", "copy", "--force"]
    if explicit:
        argv += ["--dest", str(root)]
    before = _install_disk_snapshot(old)
    assert bn.cli.main(argv) == 2
    refusal = capsys.readouterr().err
    commands = {
        line.removeprefix("Recovery command: ")
        for line in refusal.splitlines() if line.startswith("Recovery command: ")
    }
    [command] = commands
    subprocess.run(command, shell=True, check=True, env=os.environ.copy())
    # The printed advice says to rerun the same install command; execute its
    # original argv through the real CLI, not a mock or rewritten destination.
    assert bn.cli.main(argv) == 0
    assert not root.is_symlink()
    assert (root / source.name / "SKILL.md").read_bytes() == (source / "SKILL.md").read_bytes()
    assert _install_disk_snapshot(old) == before


@pytest.mark.parametrize("explicit", [False, True])
def test_skill_recovery_never_unlinks_a_configuration_ancestor(
    tmp_path, monkeypatch, capsys, explicit
):
    from pathlib import Path

    source, _ = _one_skill_source(tmp_path, monkeypatch)
    dotfiles = tmp_path / "dotfiles"
    legacy = dotfiles / "skills" / source.name
    legacy.mkdir(parents=True)
    (legacy / "SKILL.md").write_text("legacy copy with local edits")
    settings = dotfiles / "settings.json"
    settings.write_text('{"theme":"preserve"}')
    config_link = Path(os.environ["HOME"]) / ".claude"
    config_link.symlink_to(dotfiles)
    skills_root = config_link / "skills"
    monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: skills_root)
    argv = ["skill", "install", "--force"]
    if explicit:
        argv += ["--dest", str(skills_root)]
    assert bn.cli.main(argv) == 2
    refusal = capsys.readouterr().err
    assert "Recovery command:" not in refusal
    assert "unlink --" not in refusal
    assert "--dest" in refusal
    assert config_link.is_symlink()
    assert (config_link / "settings.json").read_bytes() == settings.read_bytes()
    assert (skills_root / source.name / "SKILL.md").read_text() == "legacy copy with local edits"


@pytest.mark.parametrize("fmt", ["json", "ndjson"])
def test_spilled_explicit_skill_refusal_preserves_error_status(
    tmp_path, tmp_path_factory, monkeypatch, capsys, fmt
):
    from pathlib import Path

    source, _ = _one_skill_source(tmp_path, monkeypatch)
    for name in ("second", "third"):
        skill = source.parent / name
        skill.mkdir()
        (skill / "SKILL.md").write_text(name)
    store = tmp_path / "store"
    (store / "sample").mkdir(parents=True)
    (store / "second").mkdir()
    (store / "second" / "mine.txt").write_text("preserve")
    requested = tmp_path / "requested.json"
    # The caller opted into a cache artifact, not changes to any install or
    # --out path. Keep that authorized output outside the refusal snapshot.
    cache = tmp_path_factory.mktemp("install-refusal-spill")
    monkeypatch.setenv("BN_CACHE_DIR", str(cache))
    monkeypatch.setenv("BN_SPILL_TOKENS", "100")
    assert bn.cli.main([
        "skill", "install", "--dest", str(store), "--format", fmt,
        "--out", str(requested),
    ]) == 2
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["spilled"] is True
    assert envelope["ok"] is False
    assert envelope["error"]
    artifact = json.loads(Path(envelope["artifact_path"]).read_text())
    assert artifact["ok"] is False
    assert envelope["error"] == artifact["error"]
    assert artifact["force_ready"] is False
    assert {row["destination"]: row["allowed"] for row in artifact["force_plan"]} == {
        str(store / "sample"): True, str(store / "second"): False,
        str(store / "third"): True,
    }
    assert not requested.exists()
    assert not (store / "third").exists()


@pytest.mark.parametrize("mode", ["copy", "symlink"])
@pytest.mark.parametrize("root_kind", ["relative", "linked"])
def test_skill_install_text_joins_destination_spellings_once(
    tmp_path, monkeypatch, capsys, mode, root_kind
):
    source, _ = _one_skill_source(tmp_path, monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    if root_kind == "linked":
        actual_root = tmp_path / "physical-skills"
        actual_root.mkdir()
        (work / "store").symlink_to(actual_root)
    else:
        actual_root = work / "store"
    monkeypatch.chdir(work)
    argv = ["skill", "install", "--dest", "store", "--mode", mode]
    assert bn.cli.main(argv) == 0
    text = capsys.readouterr().out
    rows = [line for line in text.splitlines() if line.startswith("- ")]
    assert len(rows) == 1
    assert str(actual_root / source.name) in rows[0]
    assert "; --force:" in rows[0]
    assert bn.cli.main(argv) == 0
    current = capsys.readouterr().out
    rows = [line for line in current.splitlines() if line.startswith("- ")]
    assert len(rows) == 1
    assert f"store/{source.name}" in rows[0]
    assert "; --force:" in rows[0]


@pytest.mark.parametrize("state", ["edited", "read_only"])
@pytest.mark.parametrize("relative", [False, True])
def test_aliased_skill_roots_keep_their_own_recovery_advice(
    tmp_path, monkeypatch, capsys, state, relative
):
    from pathlib import Path
    import subprocess

    if state == "read_only" and os.geteuid() == 0:
        from conftest import refuse_silent_skip
        refuse_silent_skip("root bypasses the permission this case denies")
    source, destination = _one_skill_source(tmp_path, monkeypatch)
    claude_root = destination.parent
    codex_home = tmp_path / "codex"
    codex_home.mkdir()
    codex_root = codex_home / "skills"
    codex_root.symlink_to(claude_root)
    monkeypatch.setattr(bn.cli, "codex_skills_dir", lambda: codex_root)
    claude_display = claude_root
    if relative:
        monkeypatch.chdir(tmp_path)
        claude_display = Path("claude/skills")
        monkeypatch.setattr(bn.cli, "claude_skills_dir", lambda: claude_display)
    if state == "edited":
        destination.mkdir()
        (destination / "SKILL.md").write_text("local edits in ordinary root")
    else:
        source.chmod(0o555)
    try:
        argv = ["skill", "install", "--mode", "copy"]
        expected_rc = 1 if state == "edited" else 0
        assert bn.cli.main(argv) == expected_rc
        text = capsys.readouterr().out
        assert bn.cli.main(argv + ["--format", "json"]) == expected_rc
        plan = json.loads(capsys.readouterr().out)["force_plan"]
        first, second = plan
        assert first["destination_id"] == second["destination_id"]
        assert first["detail"] != second["detail"]
        expected = {row["destination"]: row["detail"] for row in plan}
        assert str(claude_display / source.name) in expected
        assert str(codex_root / source.name) in expected
        assert len([line for line in text.splitlines() if line.startswith("- ")]) == 2
        positions = sorted((text.index(f"- {dest}"), dest) for dest in expected)
        blocks = {}
        for index, (start, dest) in enumerate(positions):
            end = positions[index + 1][0] if index + 1 < len(positions) else len(text)
            blocks[dest] = text[start:end]
            assert expected[dest] in blocks[dest]
        ordinary = blocks[str(claude_display / source.name)]
        linked = blocks[str(codex_root / source.name)]
        assert "Recovery command:" not in ordinary
        [command] = [
            line.removeprefix("Recovery command: ")
            for line in linked.splitlines() if line.startswith("Recovery command: ")
        ]
        before = _install_disk_snapshot(claude_root)
        subprocess.run(command, shell=True, check=True, env=os.environ.copy())
        assert not codex_root.is_symlink()
        assert _install_disk_snapshot(claude_root) == before
    finally:
        source.chmod(0o755)
        if destination.exists():
            destination.chmod(0o755)


@pytest.mark.parametrize("mode", ["symlink", "copy"])
def test_skill_install_through_symlink_parent_is_repeatable(
    tmp_path, monkeypatch, capsys, mode
):
    source, _ = _one_skill_source(tmp_path, monkeypatch)
    store = tmp_path / "store"
    store.mkdir()
    physical_parent = tmp_path / "else"
    linked_directory = physical_parent / "dir"
    linked_directory.mkdir(parents=True)
    (store / "link").symlink_to(linked_directory)
    monkeypatch.chdir(tmp_path)
    argv = [
        "skill", "install", "--dest", "store/link/..", "--mode", mode, "--format", "json",
    ]
    assert bn.cli.main(argv) == 0
    first = json.loads(capsys.readouterr().out)
    destination = physical_parent / source.name
    assert first["installed_destinations"] == [str(destination)]
    assert (destination / "SKILL.md").read_bytes() == (source / "SKILL.md").read_bytes()
    assert destination.is_symlink() is (mode == "symlink")
    assert not (store / source.name).exists()
    before = _install_disk_snapshot(tmp_path)
    assert bn.cli.main(argv) == 0
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["installed"] is False
    assert repeated["installed_destinations"] == []
    assert _install_disk_snapshot(tmp_path) == before


@pytest.mark.parametrize("mode", ["symlink", "copy"])
def test_skill_install_through_a_canceled_missing_component_judges_the_entry(
    tmp_path, monkeypatch, capsys, mode
):
    """`store/missing/..` is `store`: the state check, the plan and the published
    `destination_id` all name the installed entry `store/sample`, never the
    source a symlink entry points at (#1035 item 4). The #1028 counterpart --
    an existing ancestor link before `..` -- is the test above."""
    source, _ = _one_skill_source(tmp_path, monkeypatch)
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.chdir(tmp_path)
    assert bn.cli.main(["skill", "install", "--dest", "store", "--mode", mode]) == 0
    capsys.readouterr()
    entry = store / source.name
    before = _install_disk_snapshot(tmp_path)

    argv = ["skill", "install", "--dest", "store/missing/..", "--mode", mode,
            "--format", "json"]
    assert bn.cli.main(argv) == 0
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["installed"] is False
    assert repeated["not_updated_destinations"] == []
    assert [row["destination_id"] for row in repeated["force_plan"]] == [str(entry)]
    assert _install_disk_snapshot(tmp_path) == before

    # The other mode is refused, and the refusal names the entry it would
    # replace -- not "the install source itself" after following the link.
    other = "copy" if mode == "symlink" else "symlink"
    argv[argv.index(mode)] = other
    assert bn.cli.main(argv) == 2
    refused = json.loads(capsys.readouterr().out)
    assert [row["destination_id"] for row in refused["force_plan"]] == [str(entry)]
    assert refused["force_plan"][0]["allowed"] is True
    assert refused["not_updated_destinations"][0]["state"] == "other_mode"
    assert _install_disk_snapshot(tmp_path) == before


_RERUN_LEAD = ("To replace them, rerun with the same bn invocation you just used, "
               "adding --force: ")


def _printed_rerun(err):
    """The `bn …` template from a refusal's text, split into words."""
    import shlex

    [template] = [line[len(_RERUN_LEAD):] for line in err.splitlines()
                  if line.startswith(_RERUN_LEAD)]
    words = shlex.split(template)
    assert words[0] == "bn"
    return words


def test_skill_install_refusal_prints_a_rerun_that_works_as_printed(
    tmp_path, monkeypatch, capsys
):
    """#1035 install comments: the unforced refusal prints the refused
    arguments plus `--force` with the instruction to reuse the caller's own
    invocation, and the forced run that follows does not end on a dry-run line.
    Following it here means this process's own entry, `bn.cli.main`."""
    source, _ = _one_skill_source(tmp_path, monkeypatch)
    store = tmp_path / "my store"
    store.mkdir()
    monkeypatch.chdir(tmp_path)
    assert bn.cli.main(["skill", "install", "--dest", "my store"]) == 0
    capsys.readouterr()

    assert bn.cli.main(["skill", "install", "--dest", "my store", "--mode", "copy"]) == 2
    words = _printed_rerun(capsys.readouterr().err)
    assert words[1:] == ["skill", "install", "--dest", "my store", "--mode", "copy",
                         "--force"]
    assert bn.cli.main(words[1:]) == 0
    out = capsys.readouterr().out
    entry = store / source.name
    assert not entry.is_symlink()
    assert (entry / "SKILL.md").read_bytes() == (source / "SKILL.md").read_bytes()
    assert out.startswith("Installed skills (copy):\n")
    assert "preflight" not in out
    assert "--force" not in out

    # A forced run does not advertise itself again, and a ready plan with
    # nothing left behind needs no rerun.
    assert bn.cli.main(["skill", "install", "--dest", "my store", "--mode", "copy",
                        "--format", "json"]) == 0
    current = json.loads(capsys.readouterr().out)
    assert current["force_args"] is None
    assert current["forced"] is False


def test_skill_install_rerun_keeps_a_dash_leading_dest_an_option_value(
    tmp_path, monkeypatch, capsys
):
    source, _ = _one_skill_source(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "-store").mkdir()
    assert bn.cli.main(["skill", "install", "--dest=-store", "--mode", "copy"]) == 0
    capsys.readouterr()
    assert bn.cli.main(["skill", "install", "--dest=-store", "--format", "json"]) == 2
    force_args = json.loads(capsys.readouterr().out)["force_args"]
    assert force_args == [
        "skill", "install", "--dest=-store", "--format", "json", "--force",
    ]
    assert bn.cli.main(force_args) == 0
    assert (tmp_path / "-store" / source.name).is_symlink()


@pytest.mark.parametrize("launch", ["absolute_console_script", "module", "path_bn"])
def test_skill_install_rerun_never_claims_which_bn_to_run(
    tmp_path, monkeypatch, capsys, launch
):
    """#1043 review 3 (split rule): which executable ran -- and so which
    checkout a rerun installs -- cannot be proven, so no launch gets a command
    naming an entry point. Every launch gets the same `bn …` template under the
    same-invocation instruction, and JSON has `force_args`, no `force_command`."""
    import sys

    _one_skill_source(tmp_path, monkeypatch)
    launcher = tmp_path / "venv" / "bin" / "bn"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(f"#!{sys.executable}\n")
    launcher.chmod(0o755)
    argv0 = {"absolute_console_script": launcher, "module": tmp_path / "__main__.py",
             "path_bn": launcher}[launch]
    monkeypatch.setattr("sys.argv", [str(argv0)])
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("PATH", str(launcher.parent if launch == "path_bn" else tmp_path))
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.chdir(tmp_path)
    assert bn.cli.main(["skill", "install", "--dest", "store"]) == 0
    capsys.readouterr()

    assert bn.cli.main(["skill", "install", "--dest", "store", "--mode", "copy"]) == 2
    err = capsys.readouterr().err
    assert _printed_rerun(err)[1:] == [
        "skill", "install", "--dest", "store", "--mode", "copy", "--force",
    ]
    assert str(launcher) not in err and "-m bn" not in err
    assert bn.cli.main(["skill", "install", "--dest", "store", "--mode", "copy",
                        "--format", "json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert "force_command" not in result
    assert result["force_args"][-1] == "--force"


def test_skill_install_rerun_keeps_the_requested_out_receipt(
    tmp_path, monkeypatch, capsys
):
    """#1043 review finding 4: the original request plus `--force` includes its
    `--out`, so the forced run writes the receipt the caller asked for."""
    source, _ = _one_skill_source(tmp_path, monkeypatch)
    store = tmp_path / "my store"
    store.mkdir()
    monkeypatch.chdir(tmp_path)
    assert bn.cli.main(["skill", "install", "--dest", "my store"]) == 0
    capsys.readouterr()

    receipt = tmp_path / "receipt dir" / "install.json"
    receipt.parent.mkdir()
    assert bn.cli.main(["skill", "install", "--dest", "my store", "--mode", "copy",
                        "--out", "receipt dir/install.json"]) == 2
    words = _printed_rerun(capsys.readouterr().err)
    assert not receipt.exists()
    assert words[words.index("--out") + 1] == str(receipt)
    assert bn.cli.main(words[1:]) == 0
    assert json.loads(receipt.read_text())["installed"] is True
    assert not (store / source.name).is_symlink()


# --------------------------------------------------------------------------
# #1076: `session restart` replays the bridge's recorded BN_* environment
# --------------------------------------------------------------------------


def _restart_env_fixture(monkeypatch, tmp_path, meta):
    """A restart that drives the REAL spawn path up to `subprocess.Popen`, so the
    `env=` the new bridge would start with is what is asserted -- not a stub's
    argument. Returns the list of Popen keyword arguments."""
    import pathlib
    from bn.transport import BridgeInstance, bridge_registry_path

    # The caller's BN_* set is exactly what each test exports below; the
    # registry location is the fixture's own.
    for key in [k for k in os.environ if k.startswith("BN_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path / "cache"))
    old = type("FakeInstance", (), {
        "instance_id": "env-1", "pid": 500,
        "socket_path": pathlib.Path("/tmp/old.sock"),
        "meta": meta,
    })()
    new = BridgeInstance(
        pid=999, socket_path=tmp_path / "new.sock",
        registry_path=bridge_registry_path("env-1"),
        plugin_name="bn_agent_bridge", plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z", meta={}, instance_id="env-1",
    )
    bridge_registry_path("env-1").parent.mkdir(parents=True, exist_ok=True)
    bridge_registry_path("env-1").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: old)
    monkeypatch.setattr(bn.cli, "instance_selector", lambda i: getattr(i, "instance_id", ""))
    monkeypatch.setattr(
        bn.cli, "_send_request_to_instance",
        lambda instance, op, params=None, target=None, **kw: {"ok": True, "result": []},
    )
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, timeout=5.0: True)
    monkeypatch.setattr(
        bn.cli, "send_request",
        lambda op, *, params=None, target=None, timeout=30.0, instance_id=None, **kw:
            {"ok": True, "result": {}},
    )
    monkeypatch.setattr("bn.transport.list_instances", lambda **kwargs: [])
    monkeypatch.setattr("bn.transport._find_bn_agent", lambda: ["bn-agent"])
    monkeypatch.setattr("bn.transport._load_instance", lambda path, **kwargs: new)

    popen_calls = []

    class _FakePopen:
        pid = 999

        def __init__(self, cmd, **kwargs):
            popen_calls.append({"cmd": cmd, **kwargs})

        def poll(self):
            return None

    monkeypatch.setattr("bn.transport.subprocess.Popen", _FakePopen)
    return popen_calls


def test_session_restart_replays_the_recorded_bn_env_1076(monkeypatch, tmp_path, capsys):
    """#1076: the bridge was started with BN_ROOTFS_MAX_WORK; a restart from a
    shell that does not have it must spawn the new bridge WITH it, and say so."""
    popen_calls = _restart_env_fixture(
        monkeypatch, tmp_path, {"env": {"BN_ROOTFS_MAX_WORK": "2000000"}}
    )
    monkeypatch.delenv("BN_ROOTFS_MAX_WORK", raising=False)

    rc = bn.cli.main(["session", "restart", "env-1"])
    assert rc == 0
    assert popen_calls[0]["env"]["BN_ROOTFS_MAX_WORK"] == "2000000"
    out = capsys.readouterr().out
    assert "env: replayed BN_ROOTFS_MAX_WORK" in out


@pytest.mark.parametrize("override", ["5", ""])
def test_session_restart_caller_bn_env_overrides_the_record_1076(
    monkeypatch, tmp_path, capsys, override
):
    # A key the caller sets explicitly -- even to empty -- wins over the record.
    popen_calls = _restart_env_fixture(
        monkeypatch, tmp_path,
        {"env": {"BN_ROOTFS_MAX_WORK": "2000000", "BN_ROOTFS_TIMEOUT": "90"}},
    )
    monkeypatch.setenv("BN_ROOTFS_MAX_WORK", override)
    monkeypatch.delenv("BN_ROOTFS_TIMEOUT", raising=False)
    monkeypatch.setenv("BN_IDLE_TIMEOUT", "600")

    rc = bn.cli.main(["session", "restart", "env-1", "--format", "json"])
    assert rc == 0
    env = popen_calls[0]["env"]
    assert env["BN_ROOTFS_MAX_WORK"] == override
    assert env["BN_ROOTFS_TIMEOUT"] == "90"
    assert env["BN_IDLE_TIMEOUT"] == "600"
    payload = json.loads(capsys.readouterr().out)
    assert payload["env"] == {
        "recorded": True,
        "replayed": ["BN_ROOTFS_TIMEOUT"],
        "overridden": ["BN_ROOTFS_MAX_WORK"],
        "added": ["BN_IDLE_TIMEOUT"],
        "not_recorded": [],
    }


def test_session_restart_env_line_names_every_kind_of_change_1076(monkeypatch, tmp_path, capsys):
    popen_calls = _restart_env_fixture(
        monkeypatch, tmp_path,
        {"env": {"BN_ROOTFS_MAX_WORK": "2000000", "BN_ROOTFS_TIMEOUT": "90",
                 "BN_DISABLE_USER_PLUGINS": "1"}},
    )
    monkeypatch.setenv("BN_ROOTFS_MAX_WORK", "5")
    monkeypatch.delenv("BN_ROOTFS_TIMEOUT", raising=False)
    monkeypatch.setenv("BN_DISABLE_USER_PLUGINS", "1")      # unchanged: not mentioned
    monkeypatch.setenv("BN_IDLE_TIMEOUT", "600")

    assert bn.cli.main(["session", "restart", "env-1"]) == 0
    assert popen_calls[0]["env"]["BN_DISABLE_USER_PLUGINS"] == "1"
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == (
        "env: replayed BN_ROOTFS_TIMEOUT; overridden BN_ROOTFS_MAX_WORK; "
        "added BN_IDLE_TIMEOUT"
    )


def test_session_restart_env_line_is_silent_when_nothing_differs_1076(monkeypatch, tmp_path, capsys):
    _restart_env_fixture(monkeypatch, tmp_path, {"env": {"BN_ROOTFS_MAX_WORK": "2000000"}})
    monkeypatch.setenv("BN_ROOTFS_MAX_WORK", "2000000")

    assert bn.cli.main(["session", "restart", "env-1"]) == 0
    assert "env:" not in capsys.readouterr().out


def test_session_restart_never_replays_the_registry_location_1076(monkeypatch, tmp_path, capsys):
    # BN_CACHE_DIR names the registry the SPAWNING cli waits on; a recorded value
    # from another shell would send the new bridge's registration elsewhere and
    # time the spawn out. The caller's value is the only one that can be right.
    popen_calls = _restart_env_fixture(
        monkeypatch, tmp_path, {"env": {"BN_CACHE_DIR": "/elsewhere/cache"}}
    )

    assert bn.cli.main(["session", "restart", "env-1"]) == 0
    assert popen_calls[0]["env"]["BN_CACHE_DIR"] == str(tmp_path / "cache")
    assert "env:" not in capsys.readouterr().out


def test_session_restart_neither_replays_nor_reports_cli_only_keys_1076(monkeypatch, tmp_path, capsys):
    # BN_INSTANCE, BN_TARGET, the request/spawn budgets, the spill knobs and the
    # local batch limits are read by the CLI process only. Even when a record
    # carries them, replaying them says nothing about the bridge, and the
    # caller's own copies are not "added" to it either: the env: line names
    # bridge settings and nothing else.
    popen_calls = _restart_env_fixture(
        monkeypatch, tmp_path,
        {"env": {"BN_INSTANCE": "old-shell", "BN_TARGET": "old-bin",
                 "BN_REQUEST_TIMEOUT": "9", "BN_SPILL_TOKENS": "5000",
                 "BN_ROOTFS_MAX_WORK": "2000000"}},
    )
    monkeypatch.setenv("BN_INSTANCE", "env-1")
    monkeypatch.setenv("BN_NO_WAIT", "1")

    assert bn.cli.main(["session", "restart", "env-1"]) == 0
    env = popen_calls[0]["env"]
    assert env["BN_INSTANCE"] == "env-1"              # the caller's, untouched
    assert env["BN_NO_WAIT"] == "1"
    assert "BN_TARGET" not in env and "BN_REQUEST_TIMEOUT" not in env
    assert "BN_SPILL_TOKENS" not in env
    assert env["BN_ROOTFS_MAX_WORK"] == "2000000"
    assert capsys.readouterr().out.splitlines()[-1] == "env: replayed BN_ROOTFS_MAX_WORK"


def test_session_restart_without_a_recorded_env_uses_the_caller_env_1076(monkeypatch, tmp_path, capsys):
    # A registry written before #1076 has no `env`: restart exactly as before,
    # and say that nothing could be replayed.
    popen_calls = _restart_env_fixture(monkeypatch, tmp_path, {})
    monkeypatch.setenv("BN_ROOTFS_MAX_WORK", "7")

    assert bn.cli.main(["session", "restart", "env-1"]) == 0
    assert popen_calls[0]["env"] == {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    out = capsys.readouterr().out
    assert "env: no recorded environment" in out


def test_session_restart_accepts_the_instance_flag_1076(monkeypatch, tmp_path, capsys):
    # The related nit: every other command is driven with -i, and restart
    # refused it because the id was positional-only.
    popen_calls = _restart_env_fixture(monkeypatch, tmp_path, {"env": {}})
    seen = {}
    monkeypatch.setattr(
        bn.cli, "find_lifecycle_instance",
        lambda target: seen.setdefault("target", target) and None,
    )
    rc = bn.cli.main(["-i", "env-1", "session", "restart"])
    assert seen["target"] == "env-1"
    assert rc == 2                       # the stub returned None: not found
    assert not popen_calls


def test_session_restart_flag_and_positional_must_agree_1076(monkeypatch, tmp_path, capsys):
    popen_calls = _restart_env_fixture(monkeypatch, tmp_path, {"env": {}})
    rc = bn.cli.main(["-i", "env-1", "session", "restart", "other-2"])
    assert rc == 2
    assert "env-1" in capsys.readouterr().err
    assert not popen_calls
    # The same id both ways is not a conflict.
    assert bn.cli.main(["-i", "env-1", "session", "restart", "env-1"]) == 0
    assert len(popen_calls) == 1


def test_session_restart_requires_an_instance_id_1076(monkeypatch, tmp_path, capsys):
    popen_calls = _restart_env_fixture(monkeypatch, tmp_path, {"env": {}})
    monkeypatch.delenv("BN_INSTANCE", raising=False)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"instance_id": "pinned"})
    rc = bn.cli.main(["session", "restart"])
    assert rc == 2
    assert "instance id" in capsys.readouterr().err.lower()
    assert not popen_calls                 # the sticky pin never names the victim


# --- review round: malformed records, credentials, explicit-id conflicts -------


@pytest.mark.parametrize("record", [
    {"BN_ROOTFS_TIMEOUT": 5},                       # a value Popen cannot take
    {"BN_ROOTFS_TIMEOUT": None},
    {"BN_ROOTFS_TIMEOUT": "9", "NOT_OURS": "1"},    # a key outside the BN_ namespace
    {"BN_ROOTFS\x00TIMEOUT": "9"},
    {"BN_ROOTFS_TIMEOUT": "9\x00"},
    {5: "9"},
])
def test_session_restart_treats_a_malformed_recorded_env_as_missing_1076(
    monkeypatch, tmp_path, capsys, record
):
    # The registry is a file anyone with the cache can edit. A value that is not
    # a string used to reach Popen(env=...) AFTER the old bridge was stopped:
    # a TypeError, and no bridge at all. A record that is not `str -> str` over
    # BN_* names is no record: the caller's environment, and the note.
    popen_calls = _restart_env_fixture(monkeypatch, tmp_path, {"env": record})

    assert bn.cli.main(["session", "restart", "env-1"]) == 0
    assert popen_calls[0]["env"] == {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    assert all(isinstance(k, str) and isinstance(v, str)
               for k, v in popen_calls[0]["env"].items())
    assert "env: no recorded environment" in capsys.readouterr().out


def test_session_restart_decides_the_environment_before_stopping_anything_1076(
    monkeypatch, tmp_path, capsys
):
    # Whatever can go wrong with the record must go wrong while the old bridge
    # is still running.
    from bn.transport import BridgeError

    popen_calls = _restart_env_fixture(
        monkeypatch, tmp_path, {"env": {"BN_ROOTFS_MAX_WORK": "2000000"}})
    sent = []
    monkeypatch.setattr(
        bn.cli, "send_request",
        lambda op, **kw: sent.append(op) or {"ok": True, "result": {}})

    def refuse(*args, **kwargs):
        raise BridgeError("the record cannot be used")

    monkeypatch.setattr(bn.cli, "restart_environment", refuse)

    assert bn.cli.main(["session", "restart", "env-1"]) == 2
    assert "shutdown" not in sent and not popen_calls


def test_session_restart_names_a_withheld_credential_it_could_not_carry_1076(
    monkeypatch, tmp_path, capsys
):
    # The bridge never records a credential's VALUE, only that the key was set.
    # A restart from a shell without it says so; one that exports it passes it
    # through like any other caller key, silently.
    meta = {"env": {"BN_ROOTFS_MAX_WORK": "2000000"},
            "env_withheld": ["BN_LICENSE", "BN_UPDATE_TOKEN"]}
    popen_calls = _restart_env_fixture(monkeypatch, tmp_path, meta)
    monkeypatch.setenv("BN_UPDATE_TOKEN", "caller-value")

    assert bn.cli.main(["session", "restart", "env-1"]) == 0
    env = popen_calls[0]["env"]
    assert "BN_LICENSE" not in env and env["BN_UPDATE_TOKEN"] == "caller-value"
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == (
        "env: replayed BN_ROOTFS_MAX_WORK; not recorded: BN_LICENSE (re-export it)")
    assert "caller-value" not in out and "BN_UPDATE_TOKEN" not in out

    assert bn.cli.main(["session", "restart", "env-1", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["env"] == {
        "recorded": True, "replayed": ["BN_ROOTFS_MAX_WORK"], "overridden": [],
        "added": [], "not_recorded": ["BN_LICENSE"],
    }


@pytest.mark.parametrize("argv, ambient", [
    (["-i", "other-2", "session", "restart", "env-1"], "other-2"),      # -i equals BN_INSTANCE
    (["-i", "other-2", "session", "restart", "--instance-id", "env-1"], None),
    (["session", "restart", "env-1", "--instance-id", "other-2"], None),
])
def test_session_restart_refuses_every_pair_of_different_explicit_ids_1076(
    monkeypatch, tmp_path, capsys, argv, ambient
):
    popen_calls = _restart_env_fixture(monkeypatch, tmp_path, {"env": {}})
    if ambient is not None:
        monkeypatch.setenv("BN_INSTANCE", ambient)
    assert bn.cli.main(argv) == 2
    err = capsys.readouterr().err
    assert "two different instance ids" in err and "env-1" in err and "other-2" in err
    assert not popen_calls


def test_session_restart_ambient_instance_does_not_conflict_with_the_positional_1076(
    monkeypatch, tmp_path, capsys
):
    # BN_INSTANCE is ambient, not something this invocation typed.
    popen_calls = _restart_env_fixture(monkeypatch, tmp_path, {"env": {}})
    monkeypatch.setenv("BN_INSTANCE", "other-2")
    assert bn.cli.main(["session", "restart", "env-1"]) == 0
    assert len(popen_calls) == 1


# --- #1096 A1: `session stop` refuses two different explicit ids, like restart --


def _stop_fixture(monkeypatch):
    calls = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False, **kwargs):
        calls.append({"op": op, "instance_id": instance_id})
        return {"ok": True, "result": {}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli, "list_instances", lambda **kw: [])
    monkeypatch.setattr(bn.cli, "find_lifecycle_instance", lambda target: None)
    return calls


def test_session_stop_refuses_a_different_explicit_i_than_the_positional_1096(
    monkeypatch, capsys
):
    # #1096 A1: `bn -i a session stop b` used to stop `b` without a word --
    # the conflict `session restart` already refused since #1076.
    calls = _stop_fixture(monkeypatch)

    rc = bn.cli.main(["-i", "a", "session", "stop", "b"])

    assert rc == 2
    err = capsys.readouterr().err
    assert "two different instance ids" in err and "'a'" in err and "'b'" in err
    assert not calls


@pytest.mark.parametrize("argv", [
    ["-i", "a", "session", "stop", "a"],      # same id both ways: no conflict
    ["-i", "a", "session", "stop"],            # no positional: -i alone names it
])
def test_session_stop_still_stops_when_ids_agree_or_only_one_is_given_1096(
    monkeypatch, capsys, argv
):
    calls = _stop_fixture(monkeypatch)

    rc = bn.cli.main(argv)

    assert rc == 0
    assert calls == [{"op": "shutdown", "instance_id": "a"}]


def test_restart_env_line_escapes_key_names_1076():
    from bn.formatters import _render_session_start_text

    text = _render_session_start_text({
        "instance_id": "env-1", "pid": 1, "socket_path": "/tmp/s", "restarted": True,
        "loaded": [],
        "env": {"recorded": True, "replayed": ["BN_OK", "BN_X\x1b[31mRED\nforged: line"],
                "overridden": [], "added": [], "not_recorded": ["BN_T\x1bK"]},
    })
    assert "\x1b" not in text
    assert text.splitlines()[-1].startswith("env: replayed BN_OK, BN_X")
    assert not any(line.startswith("forged:") for line in text.splitlines())
