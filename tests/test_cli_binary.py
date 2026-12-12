from __future__ import annotations

import inspect
import json
import os
import types

import bn.cli
import pytest

from _cli_helpers import *  # noqa: F401,F403


def test_target_flag_accepted_before_subcommand():
    parser = bn.cli.build_parser()

    # Names with dots, names that collide with subcommand strings, and
    # interleaving with --instance must all parse with -t before the subcommand.
    cases = [
        (["-t", "pam_qnx.so.2", "function", "list"], "pam_qnx.so.2", None),
        (["--target", "pam_qnx.so.2", "function", "list"], "pam_qnx.so.2", None),
        (["-t", "session", "function", "list"], "session", None),
        (["-t", "function", "function", "list"], "function", None),
        (["--instance", "X", "-t", "pam_qnx.so.2", "function", "list"], "pam_qnx.so.2", "X"),
        (["-t", "pam_qnx.so.2", "--instance", "X", "function", "list"], "pam_qnx.so.2", "X"),
    ]
    for argv, expected_target, expected_instance in cases:
        args = parser.parse_args(argv)
        assert args.target == expected_target, argv
        assert args.instance == expected_instance, argv


def test_instance_provenance_stops_at_option_terminator():
    assert bn.cli._explicit_instance_options(
        ["load", "--", "--instance-id"]
    ) == (False, False)
    assert bn.cli._explicit_instance_options(
        ["session", "start", "--", "-i-not-an-option"]
    ) == (False, False)


def test_instance_short_flag_accepted():
    parser = bn.cli.build_parser()

    # -i is the short alias for --instance, symmetric with -t/--target. It must
    # parse to args.instance before and after the subcommand, at root and leaf,
    # interleaved with -t, and the long --instance must keep working.
    cases = [
        (["-i", "abc123", "function", "list"], "abc123"),
        (["function", "list", "-i", "abc123"], "abc123"),
        (["--instance", "abc123", "function", "list"], "abc123"),
        (["-t", "libfoo.so", "-i", "abc123", "function", "list"], "abc123"),
        (["-i", "abc123", "-t", "libfoo.so", "function", "list"], "abc123"),
    ]
    for argv, expected_instance in cases:
        args = parser.parse_args(argv)
        assert args.instance == expected_instance, argv


def test_instance_short_flag_does_not_collide_with_instance_id():
    parser = bn.cli.build_parser()

    # `session start --instance-id` (auto-spawn naming) and the `instance use`
    # positional both bind to args.instance_id and must be unaffected by -i.
    start = parser.parse_args(["session", "start", "/bin/ls", "--instance-id", "named"])
    assert start.instance_id == "named"

    use = parser.parse_args(["instance", "use", "pinme"])
    assert use.instance_id == "pinme"

    # -i still binds only to the global selector (args.instance), distinct from
    # --instance-id; argparse short-flag matching is exact, no abbreviation clash.
    both = parser.parse_args(["session", "start", "/bin/ls", "-i", "sel", "--instance-id", "named"])
    assert both.instance == "sel"
    assert both.instance_id == "named"


def test_instance_short_flag_shown_in_help(capsys):
    parser = bn.cli.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["function", "list", "--help"])
    out = capsys.readouterr().out
    # argparse formats this as either "-i, --instance …" or
    # "-i INSTANCE, --instance INSTANCE" depending on Python version.
    assert "-i" in out and "--instance" in out
    assert "BN_INSTANCE" in out


@pytest.mark.parametrize("flag", ["--help", "--help-full"])
def test_session_start_help_only_advertises_new_instance_naming(capsys, flag):
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["session", "start", flag])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--instance-id" in help_text
    assert "--instance " not in help_text and "[-i " not in help_text
    assert "BN_INSTANCE" not in help_text


def test_target_flag_after_subcommand_still_works():
    parser = bn.cli.build_parser()

    # The pre-existing form (target after subcommand) must keep working.
    args = parser.parse_args(["function", "list", "-t", "pam_qnx.so.2"])
    assert args.target == "pam_qnx.so.2"


def test_target_flag_root_does_not_clobber_subparser_value():
    parser = bn.cli.build_parser()

    # Root-level -t followed by a subparser-level -t: the later one wins
    # (argparse default), and neither None nor SUPPRESS leaks through.
    args = parser.parse_args(["-t", "first", "function", "list", "-t", "second"])
    assert args.target == "second"


@pytest.mark.parametrize("argv", [
    ["target", "list"], ["target", "info"], ["-t", "app", "target", "info"],
    ["refresh"], ["project", "info"], ["project", "load", "app"], ["close", "--all"],
    ["py", "exec", "result = bv is None"],
])
def test_commands_needing_an_existing_bridge_never_spawn_one(argv, tmp_session, monkeypatch, capsys):
    import bn.transport as transport

    monkeypatch.setattr(transport, "_auto_spawn_locked", lambda *a, **kw: pytest.fail("empty bridge"))
    assert bn.cli.main(argv) == 2
    err = capsys.readouterr().err
    remedy = "bn project open" if argv[0] == "project" else "bn session start"
    assert "No running Binary Ninja bridge" in err and remedy in err


def test_session_status_still_requires_a_named_instance(tmp_session, capsys):
    assert bn.cli.main(["session", "status"]) == 2
    assert "requires -i/--instance" in capsys.readouterr().err


def test_load_still_starts_an_unnamed_bridge(tmp_session, monkeypatch, capsys):
    import bn.transport as transport

    binary = tmp_session / "app"
    binary.write_bytes(b"sample")
    instance = _fake_bridge_instance()
    monkeypatch.setattr(transport, "_auto_spawn_locked", lambda *a, **kw: instance)
    monkeypatch.setattr(transport, "_send_request_to_instance", lambda inst, op, **kw: {
        "ok": True, "result": {"loaded": True, "path": kw["params"]["path"]},
    })
    assert bn.cli.main(["load", str(binary)]) == 0
    assert str(binary) in capsys.readouterr().out


def test_pending_load_is_visible_without_becoming_a_target(fake_transport, capsys):
    pending = [{
        "job_id": "j1", "state": "running", "path": "/sample/a\nb",
        "status_command": "bn -i worker session status j1",
    }]
    fake_transport({"list_targets": {
        "ok": True, "result": [], "instance": "worker", "pending_loads": pending,
    }})
    assert bn.cli.main(["target", "list", "--format", "json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["items"] == [] and result["pending_loads"] == pending
    assert bn.cli.main(["target", "list"]) == 0
    text = capsys.readouterr().out
    assert "Detached load running" in text and r"/sample/a\x0ab" in text
    wait = "bn -i worker session status j1 --wait"
    assert wait in text
    for argv in (["target", "info"], ["close", "pending"], ["target", "use", "pending"]):
        assert bn.cli.main(argv) == 2
        assert wait in capsys.readouterr().err
    assert bn.cli.main(["imports", "--all-targets", "--format", "json"]) == 2
    assert wait in json.loads(capsys.readouterr().out)["instances"][0]["error"]


@pytest.mark.parametrize("pending", [{}, 0, False, "", "unreadable", [None, {
    "state": "queued", "path": "/sample/app", "job_id": "j2",
    "status_command": "bn -i worker session status j2",
}]])
def test_target_list_discloses_unreadable_pending_loads(fake_transport, capsys, pending):
    fake_transport({"list_targets": {"ok": True, "result": [], "pending_loads": pending}})
    assert bn.cli.main(["target", "list"]) == 0
    text = capsys.readouterr().out
    assert "malformed pending_loads field" in text
    if isinstance(pending, list):
        assert "bn -i worker session status j2 --wait" in text
    assert bn.cli.main(["target", "list", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["pending_loads"] == pending


def test_target_list_text_format_renders_summary(fake_transport, capsys):
    fake_transport({
        "list_targets": {
            "ok": True,
            "result": [
                {
                    "selector": "SnailMail_unwrapped.exe.bndb",
                    "target_id": "123:1:7",
                    "view_id": "1",
                    "view_name": "PE",
                    "filename": "/tmp/SnailMail_unwrapped.exe.bndb",
                    "active": True,
                }
            ],
        }
    })

    rc = bn.cli.main(["target", "list", "--format", "text"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "SnailMail_unwrapped.exe.bndb [active]" in output
    assert "target: 123:1:7" in output
    assert '"selector"' not in output


def test_legacy_numeric_filename_advertises_a_usable_target_in_text(fake_transport, capsys):
    fake_transport({"list_targets": {"ok": True, "result": [
        {"selector": "2", "target_id": "500:1:11", "view_id": "1", "filename": "/samples/2"},
    ]}})
    assert bn.cli.main(["target", "list"]) == 0
    assert "[1] 500:1:11" in capsys.readouterr().out


def test_refresh_defers_implicit_target_resolution_until_bridge_reservation(monkeypatch, capsys):
    import bn.transport

    selected = _fake_bridge_instance()
    selected.meta["capabilities"] = {"refresh_target_gate": True}
    calls = []

    def send(instance, op, *, target=None, **kwargs):
        assert instance is selected
        assert op == "refresh"
        calls.append({"op": op, "target": target})
        return {
            "ok": True,
            "result": {
                "refreshed": True,
                "target": {
                    "selector": "SnailMail_unwrapped.exe.bndb",
                    "target_id": "123:1:7",
                    "view_id": "1",
                    "view_name": "PE",
                    "filename": "/tmp/SnailMail_unwrapped.exe.bndb",
                    "active": True,
                },
            },
        }

    monkeypatch.setattr(bn.transport, "choose_instance", lambda *a, **k: selected)
    monkeypatch.setattr(bn.transport, "_send_request_to_instance", send)
    rc = bn.cli.main(["refresh", "--format", "text"])

    assert rc == 0
    assert [call["op"] for call in calls] == ["refresh"]
    assert calls[0]["target"] is None  # resolved safely inside the reserved bridge gate
    output = capsys.readouterr().out
    assert "refreshed: true" in output
    assert "SnailMail_unwrapped.exe.bndb" in output


@pytest.mark.parametrize("selector", [None, "demo.bin"])
def test_refresh_artifact_names_the_target_resolved_by_the_bridge(
    fake_transport, tmp_path, capsys, selector
):
    result = {"refreshed": True, "target": {"selector": "demo.bin", "target_id": "1:2:3"}}
    calls = fake_transport({"refresh": {"ok": True, "instance": "lab-full", "result": result}})
    out = tmp_path / "result.json"
    route = ["-t", selector] if selector else []
    assert bn.cli.main(["refresh", *route, "--format", "json", "--out", str(out)]) == 0
    assert [(call["op"], call["target"]) for call in calls] == [("refresh", selector)]
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["instance"] == "lab-full"
    assert envelope["target"] == (selector or "1:2:3")
    assert json.loads(out.read_text()) == result


@pytest.mark.parametrize("capabilities", [
    None,
    {"refresh_target_gate": False},
    {"refresh_target_gate": 1},
    {"refresh_target_gate": "true"},
    ["refresh_target_gate"],
])
@pytest.mark.parametrize("target_count", [1, 2])
@pytest.mark.parametrize("routed", [False, True])
def test_legacy_refresh_counts_and_pins_on_the_selected_bridge(
        monkeypatch, capsys, capabilities, target_count, routed):
    import bn.transport

    selected = _fake_bridge_instance("legacy")
    if capabilities is not None:
        selected.meta["capabilities"] = capabilities
    choices, calls = [], []
    targets = [
        {"target_id": f"legacy:{index}", "selector": f"tab-{index}", "active": index == 1}
        for index in range(target_count)
    ]

    def choose(instance_id, **kwargs):
        choices.append(instance_id)
        assert len(choices) == 1, "preflight must not choose or spawn another bridge"
        assert kwargs["spawn_missing_named"] is False
        return selected

    def send(instance, op, *, target=None, **kwargs):
        assert instance is selected
        calls.append((op, target))
        if op == "list_targets":
            return {"ok": True, "result": targets}
        assert op == "refresh" and target == "legacy:0"
        return {"ok": True, "result": {"refreshed": True, "target": {}}}

    monkeypatch.setattr(bn.transport, "choose_instance", choose)
    monkeypatch.setattr(bn.transport, "_send_request_to_instance", send)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    argv = ["refresh"] + (["-i", "legacy"] if routed else [])
    assert bn.cli.main(argv) == (0 if target_count == 1 else 2)
    assert choices == ["legacy" if routed else None]
    if target_count == 1:
        assert calls == [("list_targets", None), ("refresh", "legacy:0")]
    else:
        assert calls == [("list_targets", None)]
        error = capsys.readouterr().err
        assert "requires --target when multiple targets are open" in error
        assert "-t tab-0" in error and "-t tab-1" in error


@pytest.mark.parametrize("selector", ["active", "legacy:0"])
def test_legacy_refresh_preserves_explicit_target_without_preflight(
        monkeypatch, capsys, selector):
    import bn.transport

    selected = _fake_bridge_instance("legacy")
    calls = []

    def send(instance, op, *, target=None, **kwargs):
        assert instance is selected
        calls.append((op, target))
        return {"ok": True, "result": {"refreshed": True, "target": {}}}

    monkeypatch.setattr(bn.transport, "choose_instance", lambda *a, **k: selected)
    monkeypatch.setattr(bn.transport, "_send_request_to_instance", send)
    assert bn.cli.main(["refresh", "-i", "legacy", "-t", selector]) == 0
    assert calls == [("refresh", selector)]


@pytest.mark.parametrize("preflight_elapsed", [3.0, 9.0])
def test_legacy_refresh_preflight_shares_the_request_deadline(
        monkeypatch, capsys, preflight_elapsed):
    import bn.transport

    selected = _fake_bridge_instance("legacy")
    clock, calls = [100.0], []
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "10")
    monkeypatch.setattr(bn.transport.time, "monotonic", lambda: clock[0])

    def choose(*args, **kwargs):
        clock[0] += 2.0
        return selected

    def send(instance, op, *, deadline, resolved=False, **kwargs):
        assert instance is selected and resolved is True
        calls.append((op, deadline - clock[0]))
        if op == "list_targets":
            clock[0] += preflight_elapsed
            return {"ok": True, "result": [{"target_id": "legacy:0"}]}
        return {"ok": True, "result": {"refreshed": True, "target": {}}}

    monkeypatch.setattr(bn.transport, "choose_instance", choose)
    monkeypatch.setattr(bn.transport, "_send_request_to_instance", send)
    assert bn.cli.main(["refresh", "-i", "legacy"]) == (
        0 if preflight_elapsed == 3.0 else 2)
    assert calls[0] == ("list_targets", 8.0)
    if preflight_elapsed == 3.0:
        assert calls[1] == ("refresh", 5.0)
    else:
        assert len(calls) == 1
        assert "deadline expired before refresh" in capsys.readouterr().err


@pytest.mark.parametrize("source", ["environment", "sticky"])
@pytest.mark.parametrize("value", ["", "   "])
def test_refresh_refuses_broken_ambient_target_without_sending(
        monkeypatch, fake_transport, capsys, source, value):
    calls = fake_transport({})
    monkeypatch.setattr(
        bn.cli.session_state, "read",
        lambda: {"target": value} if source == "sticky" else {})
    if source == "environment":
        monkeypatch.setenv("BN_TARGET", value)

    assert bn.cli.main(["refresh"]) == 2
    assert calls == []
    error = capsys.readouterr().err
    assert ("BN_TARGET is exported but empty" if source == "environment"
            else "the sticky target pin is set but empty") in error


@pytest.mark.parametrize("value", ["", "   "])
def test_refresh_refuses_explicit_empty_target_without_sending(
        fake_transport, capsys, value):
    calls = fake_transport({})

    assert bn.cli.main(["refresh", "-t", value]) == 2
    assert calls == []
    assert "--target is empty" in capsys.readouterr().err


def test_target_summary_text_marks_quick_view():
    """A --quick (unanalyzed) target must be flagged in text output, not just JSON."""
    from bn import formatters
    quick = formatters._render_target_summary({
        "selector": "active", "view_id": 1, "analyzed": False, "analysis_state": "quick",
    })
    assert "[not analyzed]" in quick
    full = formatters._render_target_summary({
        "selector": "active", "view_id": 1, "analyzed": True, "analysis_state": "full",
    })
    assert "[not analyzed]" not in full


def test_target_summary_flags_and_states_unsaved():
    """#733 F1: text says what the JSON says, in both directions.

    The headline flag answers "will closing this discard work?" where a reader
    is already looking; the detail rows print a real `False` (so "no" is an
    answer, not an omission) and drop out entirely for a bridge that does not
    report the fields.
    """
    from bn.formatters import _render_target_summary

    dirty = _render_target_summary({
        "selector": "netsvcd", "view_id": 1, "analyzed": True,
        "analysis_state": "full", "unsaved": True, "engine_modified": False,
    })
    assert "[unsaved]" in dirty
    assert "unsaved: yes" in dirty
    assert "engine modified: no" in dirty

    clean = _render_target_summary({
        "selector": "netsvcd", "view_id": 1, "analyzed": True,
        "analysis_state": "full", "unsaved": False, "engine_modified": True,
    })
    assert "[unsaved]" not in clean
    assert "unsaved: no" in clean
    assert "engine modified: yes" in clean

    silent = _render_target_summary({
        "selector": "netsvcd", "view_id": 1, "analyzed": True,
        "analysis_state": "full",
    })
    assert "unsaved" not in silent
    assert "engine modified" not in silent


def test_target_summary_text_shows_analysis_state():
    """target info text surfaces analysis_state (full/quick) -- the field
    agents gate their survey on, previously visible only in JSON (#378)."""
    from bn import formatters
    full = formatters._render_target_summary({
        "selector": "active", "view_id": 1, "analyzed": True, "analysis_state": "full",
    })
    assert "analysis: full" in full
    quick = formatters._render_target_summary({
        "selector": "active", "view_id": 1, "analyzed": False, "analysis_state": "quick",
    })
    assert "analysis: quick" in quick


def test_target_summary_text_shows_analysis_progress_when_active():
    """#321: a long `bn refresh` surfaces a live `analysis progress:` line in text so
    the analysis reads as movement, not a wedge -- but only when actively progressing
    (total > 0); an idle view omits it."""
    from bn import formatters
    active = formatters._render_target_summary({
        "selector": "active", "view_id": 1, "analysis_state": "quick",
        "analysis_progress": {"state": "AnalyzeState", "count": 1112, "total": 1939},
    })
    assert "analysis progress: AnalyzeState 1112/1939" in active
    idle = formatters._render_target_summary({
        "selector": "active", "view_id": 1, "analysis_state": "full",
        "analysis_progress": {"state": "IdleState", "count": 0, "total": 0},
    })
    assert "analysis progress:" not in idle
    # An active phase that legitimately reports 0/0 (Discovery/ExtendedAnalyze) still
    # shows the line -- just without counts -- so it doesn't flicker away mid-analysis.
    discovery = formatters._render_target_summary({
        "selector": "active", "view_id": 1, "analysis_state": "quick",
        "analysis_progress": {"state": "DiscoveryState", "count": 0, "total": 0},
    })
    assert "analysis progress: DiscoveryState" in discovery
    assert "DiscoveryState 0/0" not in discovery  # no counts when total is 0
    # Not-yet-started phase is hidden like idle.
    initial = formatters._render_target_summary({
        "selector": "active", "view_id": 1, "analysis_state": "quick",
        "analysis_progress": {"state": "InitialState", "count": 0, "total": 0},
    })
    assert "analysis progress:" not in initial


@pytest.mark.parametrize("survey,source,pin", [
    ("--all-targets", "env", "2"),
    ("--all-targets", "pin", "alpha"),
    ("--all-instances", "pin", "2"),
    ("--all-instances", "env", "alpha"),
    ("--all-instances", "env", "missing"),
])
def test_target_info_survey_reads_each_listed_view(
        tmp_session, monkeypatch, capsys, survey, source, pin):
    """Check what the bridge actually read, not just the CLI's row labels."""
    from _bridge_fakes import _FakeFileBV, _load_bridge, _register_views

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    _register_views(bridge, *(_FakeFileBV(f"/samples/{name}", session_id=str(i))
                              for i, name in enumerate(("alpha", "beta", "gamma"), 1)))
    instances = [_fake_bridge_instance("lab"), _fake_bridge_instance("other", pid=222)]
    monkeypatch.setattr(bn.cli, "list_instances", lambda: instances)
    if source == "env":
        monkeypatch.setenv("BN_TARGET", pin)
    else:
        bn.session_state.update(target=pin)

    def send(op, *, params, target=None, instance_id=None, **kwargs):
        reply = instance.dispatch({"op": op, "params": params, "target": target})
        if not reply["ok"]:
            raise bn.cli.BridgeError(reply["error"])
        if op == "list_targets":
            # Even duplicate or missing display selectors cannot override IDs.
            first, second, third = reply["result"]
            second["selector"] = first["selector"]
            third.pop("selector")
            if instance_id == "lab":
                reply["result"] = [first, second]
            elif instance_id == "other":
                reply["result"] = [third]
        return reply

    monkeypatch.setattr(bn.cli, "send_request", send)
    argv = ["target", "info", "--verbose", "--format", "json"]
    assert bn.cli.main([*argv, survey]) == 0
    rows = json.loads(capsys.readouterr().out)["instances"]
    assert sorted(row["result"]["basename"] for row in rows) == ["alpha", "beta", "gamma"]
    assert all(row["target"] == row["result"]["target_id"] for row in rows)
    if survey == "--all-instances":
        assert [row["instance"] for row in rows] == ["lab", "lab", "other"]

    # Outside a survey, a chosen selector must still reach the same binder.
    assert bn.cli.main(["-t", "beta", *argv]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["basename"] == "beta" and "segments" in info


def test_target_info_survey_never_replays_a_bare_view_number(fake_transport, capsys):
    calls = fake_transport({"list_targets": {"ok": True, "result": [{"selector": "2"}]}})
    argv = ["target", "info", "--all-targets"]
    assert bn.cli.main([*argv, "-t", "2"]) == 2
    assert "view_id is process-local" in capsys.readouterr().err
    assert calls == []
    assert bn.cli.main(argv) == 2
    assert "view_id is process-local" in capsys.readouterr().out
    assert [call["op"] for call in calls] == ["list_targets"]


def test_target_info_command_text_carries_the_annotation_block(fake_transport, capsys):
    """#793 through the COMMAND, not the renderer.

    `_render_target_info_text_with_annotations` composes the #793 block onto
    the shared summary, and the test below pins that composition -- but every
    reference to it in the suite called it directly, so the one line that puts
    it in front of a user (`text_renderer=` on the `target info` handler) was
    unpinned: pointing it back at `_render_target_info_text` left the whole
    CLI suite green while the block silently vanished from the command
    (#793 review round 9). This drives `bn target info` end to end.
    """
    fake_transport({
        "list_targets": {"ok": True,
                         "result": [{"target_id": "123:1:7", "selector": "svc"}]},
        "target_info": {
            "ok": True,
            "result": {
                "selector": "svc", "arch": "x86_64", "function_count": 4,
                "existing_annotations": {
                    "comments": 2, "function_comments": 1, "user_symbols": 3,
                    "analyst_symbols": 0, "placeholder_symbols": 0,
                    "opened_from_database": True, "restored_from_cache": False,
                    "provenance_hint": "a prior session wrote these",
                },
            },
        },
    })

    rc = bn.cli.main(["target", "info", "--format", "text"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "existing annotations" in output, output
    assert "comments=2" in output and "user-symbols=3" in output, output
    assert "a prior session wrote these" in output, output


def test_target_info_text_renders_existing_annotations():
    """#793: `target info` text carries the annotation counts + provenance hint
    the JSON always had, composed onto the shared target summary (never into
    `_render_target_summary`, which `target list` renders per row). ABSENT stays
    distinguishable: a payload with no block renders no line, so an older
    bridge's output is byte-identical to the pre-#793 one."""
    from bn.commands.binary import _render_target_info_text_with_annotations

    annotated = _render_target_info_text_with_annotations({
        "selector": "shared.bndb", "arch": "x86_64", "analysis_state": "full",
        "existing_annotations": {
            "comments": 8, "function_comments": 3, "user_symbols": 12,
            "analyst_symbols": 5, "placeholder_symbols": 7,
            "opened_from_database": True, "restored_from_cache": True,
            "provenance_hint": "existing BNDB annotations may predate this run",
        },
    })
    assert "existing annotations: comments=8, function-docs=3, user-symbols=12" in annotated
    assert "analyst-symbols=5, placeholders=7" in annotated
    assert "opened-from-database=True, restored-from-cache=True" in annotated
    assert "predate this run" in annotated

    # An unreadable count keeps the line and says so, rather than rendering a
    # confident "0 comments" for a view whose annotations nobody could read
    # (#619/#733 F2).
    unreadable = _render_target_info_text_with_annotations({
        "selector": "shared.bndb", "existing_annotations": {
            "comments": "many", "function_comments": 3, "user_symbols": 12,
            "opened_from_database": True,
        },
    })
    assert "comments=?, function-docs=3, user-symbols=12" in unreadable

    # An unavailable block prints its own marker, not counts.
    unavailable = _render_target_info_text_with_annotations({
        "selector": "shared.bndb", "existing_annotations": {
            "unavailable": "annotation counts unavailable: view is dead",
            "opened_from_database": True,
        },
    })
    assert "existing annotations: unavailable" in unavailable
    assert "view is dead" in unavailable

    plain = _render_target_info_text_with_annotations({"selector": "svc", "arch": "x86_64"})
    assert "existing annotations" not in plain


def test_target_info_limits_inherited_samples_and_reports_json_shortfall():
    from bn.commands.binary import _render_target_info_text_with_annotations

    rows = [{"address": hex(0x4000 + i), "name": f"worker_{i}"} for i in range(20)]
    annotations = {
        "opened_from_database": True,
        "present_at_open": {"analyst_symbols": 23, "function_comments": 9, "comments": 1},
        "locations_at_open": {
            "analyst_symbol_locations": rows,
            "function_comment_locations": [dict(row, comment="line\nnext") for row in rows[:9]],
            "comment_locations": [{"address": "0x5000", "comment": "check\tflag"}],
        },
    }
    text = _render_target_info_text_with_annotations({"existing_annotations": annotations})
    assert "inherited names: 0x4000 worker_0" in text
    assert "0x4007 worker_7 (+15; --format json lists 20 of 23)" in text
    assert r"0x4007 worker_7: line\nnext (+1; --format json lists all)" in text
    assert "worker_8" not in text
    assert r"inherited comments: 0x5000: check\tflag" in text


def test_target_info_only_shows_live_samples_as_possible_inheritance_for_database_views():
    from bn.commands.binary import _render_target_info_text_with_annotations

    annotations = {
        "analyst_symbols": 1, "comments": 0, "function_comments": 0,
        "analyst_symbol_locations": [{"address": "0x4100", "name": "task\nname"}],
    }
    for opened in (False, "false", None, True):
        annotations["opened_from_database"] = opened
        text = _render_target_info_text_with_annotations({"existing_annotations": annotations})
        if opened is True:
            assert r"possibly inherited names: 0x4100 task\nname" in text
        else:
            assert "task" not in text

    # A clean database cannot inherit a later rename, even with just
    # the counts-only snapshot from an older bridge.
    annotations["present_at_open"] = {"analyst_symbols": 0}
    text = _render_target_info_text_with_annotations({"existing_annotations": annotations})
    assert "task" not in text
    annotations["locations_at_open"] = {}
    text = _render_target_info_text_with_annotations({"existing_annotations": annotations})
    assert "task" not in text


def test_text_faces_print_the_source_verified_verdict():
    """Review round 3 P3: the JSON `source_verified` verdict was absent from
    the text face (only the hint sentence carried it). The existing-
    annotations line of `target info` prints
    `source-verified=true|false|unknown` (unknown = the bridge's explicit null);
    an older bridge that never sent the key prints the line unchanged."""
    from bn.commands.binary import _render_target_info_text_with_annotations

    def block(**extra):
        return {"comments": 1, "function_comments": 0, "user_symbols": 2,
                "opened_from_database": True, "restored_from_cache": False, **extra}

    for verdict, printed in ((True, "true"), (False, "false"), (None, "unknown")):
        info = _render_target_info_text_with_annotations({
            "selector": "shared.bndb", "existing_annotations": block(source_verified=verdict)})
        assert ("opened-from-database=True, restored-from-cache=False, "
                f"source-verified={printed}") in info, info

    legacy = _render_target_info_text_with_annotations({
        "selector": "shared.bndb", "existing_annotations": block()})
    assert "source-verified" not in legacy, legacy


def test_target_info_verbose_renders_segments():
    """target info --verbose text appends the segment map with r/w/x perms; the
    block is absent when no segments are present (target list rows). (F21)"""
    from bn.formatters import _render_target_summary

    out = _render_target_summary({
        "selector": "svc", "arch": "aarch64",
        "segments": [
            {"start": "0x1000", "end": "0x2000", "length": 0x1000,
             "readable": True, "writable": False, "executable": True},
        ],
    })
    assert "segments:" in out
    assert "0x1000-0x2000 r-x (4096 bytes)" in out

    out2 = _render_target_summary({"selector": "svc", "arch": "aarch64"})
    assert "segments:" not in out2


def test_target_info_renders_image_base():
    """#564: target info text surfaces the preferred/image base (bv.start) so a
    debugger handoff can rebase BN addresses; absent when not reported."""
    from bn.formatters import _render_target_summary

    out = _render_target_summary({
        "selector": "svc", "arch": "x86_64",
        "image_base": "0x400000", "entry_point": "0x40b180",
    })
    assert "image base: 0x400000" in out

    out2 = _render_target_summary({"selector": "svc", "arch": "x86_64"})
    assert "image base" not in out2


def test_target_info_renders_the_pointer_format():
    """target info text surfaces pointer width + byte order so a reader decoding a
    raw dump doesn't infer them from the arch name; absent when a bridge predating
    the fields doesn't report them, and never rendered from a bogus width."""
    from bn.formatters import _render_target_summary

    out = _render_target_summary({
        "selector": "svc", "arch": "ppc64",
        "address_size": 8, "endianness": "big",
    })
    assert "pointer size: 8 bytes" in out
    assert "endianness: big" in out

    # Singular, because "1 bytes" reads as a formatting bug.
    assert "pointer size: 1 byte\n" in _render_target_summary({
        "selector": "svc", "address_size": 1, "endianness": "little",
    })

    # An older bridge reports neither field: the lines are simply omitted.
    out2 = _render_target_summary({"selector": "svc", "arch": "ppc64"})
    assert "pointer size" not in out2
    assert "endianness" not in out2

    # A width outside 1..8 is a payload surprise, not a target fact -- it must not
    # render as a confident "0 bytes".
    for bogus in (0, 9, -4, "8", True, None):
        rendered = _render_target_summary({"selector": "svc", "address_size": bogus})
        assert "pointer size" not in rendered, f"address_size={bogus!r}"


def test_save_accepts_path_flag(monkeypatch, tmp_path):
    captured_params = {}

    captured = {}

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False, **kwargs):
        assert op == "save_database"
        captured_params.update(params or {})
        captured["target"] = target
        return {"ok": True, "result": {"path": params.get("path"), "saved": True}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    out = tmp_path / "out.bndb"
    rc = bn.cli.main(["save", "--target", "active", "--path", str(out)])

    assert rc == 0
    assert captured_params["path"] == str(out.expanduser().resolve())
    assert captured["target"] == "active"  # -t passes straight through (#663)


def test_save_multi_target_surfaces_bridge_error_without_recovery(monkeypatch, capsys):
    # #663: the bridge itself raises the actionable -t hint + open-target list
    # (test_bridge_dispatch pins that message; asserting a copy of it here
    # would only validate this test's own fixture). What the CLI owes the
    # bridge error is surfacing it verbatim with exit 2 and making NO recovery
    # round-trip -- a second list_targets could stall behind the
    # writer-priority lock, race the target set, or auto-spawn a fresh bridge
    # from an error path.
    calls = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False, **kwargs):
        calls.append(op)
        assert target is None
        raise bn.cli.BridgeError("multi-line bridge error\nsecond line sentinel")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["save"])

    assert rc == 2
    assert calls == ["save_database"]
    err = capsys.readouterr().err
    assert "multi-line bridge error\nsecond line sentinel" in err


@pytest.mark.parametrize("status,expected_exit", [
    ("rollback_failed", 3),
    ("invalid_request", 2),
])
@pytest.mark.parametrize("output_format", ["text", "json"])
def test_save_distinguishes_failed_rollback_from_file_refusal(
    monkeypatch, capsys, status, expected_exit, output_format,
):
    def fail_save(*args, **kwargs):
        raise bn.cli.BridgeError(
            "project save cleanup failed" if status == "rollback_failed" else "cache entry exists",
            status=status,
            observed={"rolled_back": False, "project_file_id": "orphan-db"},
        )

    monkeypatch.setattr(bn.cli, "send_request", fail_save)
    assert bn.cli.main(["save", "--format", output_format]) == expected_exit
    output = capsys.readouterr()
    if output_format == "json":
        assert json.loads(output.out)["observed"]["rolled_back"] is False


@pytest.mark.parametrize("output_format", ["text", "json"])
def test_save_into_project_storage_is_refused_with_nothing_written_1072(
    monkeypatch, capsys, tmp_path, output_format,
):
    """#1072: `bn save <dest inside a .bnpr>` from a standalone target. Driven
    through the REAL bridge dispatch (fake binaryninja) so the exit code and
    payload are the refusal's own. Exit 2, not 3: save is a file write, and
    an ordinary pre-write save refusal is exit 2 (`invalid_request` +
    `written: false`), the same class as the cache-entry refusal."""
    import bn.transport
    from _bridge_fakes import _SaveBV, _load_bridge, _register_views

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    raw = tmp_path / "samples" / "httpd"
    raw.parent.mkdir()
    raw.write_bytes(b"\x7fELF")
    bv = _SaveBV(str(raw))
    bv.file.session_id = "1"
    _register_views(bridge, bv)
    project = tmp_path / "firmware-demo.bnpr"
    (project / "data" / "6e").mkdir(parents=True)
    (project / "project.bnpm").write_bytes(b"SQLite format 3\x00")
    dest = project / "data" / "6e" / "stray.bndb"

    selected = types.SimpleNamespace(instance_id="one", meta={})

    def send(selected_instance, op, *, params=None, target=None, **kwargs):
        response = instance.dispatch({"op": op, "params": params, "target": target})
        if response.get("ok"):
            return response
        raise bn.cli.BridgeError(
            str(response.get("error")), status=response.get("status"),
            requested=response.get("requested"), observed=response.get("observed"),
        )

    monkeypatch.setattr(bn.transport, "choose_instance", lambda *a, **k: selected)
    monkeypatch.setattr(bn.transport, "_send_request_to_instance", send)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["save", str(dest), "--format", output_format])

    assert rc == 2
    assert bv.created_with is None and not dest.exists()
    out, err = capsys.readouterr()
    if output_format == "json":
        payload = json.loads(out)
        assert payload["ok"] is False and payload["status"] == "invalid_request"
        assert payload["observed"]["written"] is False
        assert payload["requested"] == {"path": str(dest)}
        assert "Cannot save into project storage" in payload["error"]
    else:
        assert "Cannot save into project storage" in err
        assert str(project) in err and "bn project import" in err


_TWO_TARGETS = {
    "ok": True,
    "result": [
        {"target_id": "123:1:7", "selector": "alpha.so", "view_id": "1"},
        {"target_id": "123:2:9", "selector": "beta.so", "view_id": "2"},
    ],
}


def test_close_warns_on_unsaved_changes(fake_transport, capsys):
    fake_transport({
        "list_targets": {
            "ok": True,
            "result": [{"target_id": "123:1:7", "selector": "foo.bndb"}],
        },
        "close_binary": {
            "ok": True,
            "result": {
                "closed": [{"path": "/tmp/foo.bndb", "unsaved": True}],
            },
        }
    })

    rc = bn.cli.main(["close", "--format", "text"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "closed: /tmp/foo.bndb" in output
    assert "unsaved" in output.lower()
    assert "bn save" in output


def test_close_silent_when_clean(fake_transport, capsys):
    fake_transport({
        "list_targets": {
            "ok": True,
            "result": [{"target_id": "123:1:7", "selector": "foo.bndb"}],
        },
        "close_binary": {
            "ok": True,
            "result": {
                "closed": [{"path": "/tmp/foo.bndb", "unsaved": False}],
            },
        }
    })

    rc = bn.cli.main(["close", "--format", "text"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "closed: /tmp/foo.bndb" in output
    assert "warning" not in output.lower()
    assert "unsaved" not in output.lower()


def test_close_forwards_explicit_target_selector(fake_transport, monkeypatch, capsys):
    calls = fake_transport({
        "close_binary": {"ok": True, "result": {"closed": [{"path": "/tmp/foo", "unsaved": False}]}}
    })
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["close", "-t", "foo", "--format", "text"])

    assert rc == 0
    assert calls[-1]["target"] == "foo"


def test_close_all_flag_sets_param(fake_transport, monkeypatch, capsys):
    calls = fake_transport({"close_binary": {"ok": True, "result": {"closed": []}}})
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["close", "--all", "--format", "text"])

    assert rc == 0
    assert calls[-1]["params"].get("all") is True


def test_close_bare_single_target_pins_peeked_target_id(fake_transport, monkeypatch, capsys):
    # #664 round 2 (B2): with ONE target open, bare `bn close` (and `-t active`,
    # the same volatile literal spelled explicitly) peeks list_targets and then
    # sends the target_id it OBSERVED -- never the literal "active", which the
    # bridge would re-resolve at close time. If the open target changes between
    # the peek and the close (concurrent close/load), the pinned id matches
    # nothing and the bridge returns a safe unknown-selector error instead of
    # closing a different binary.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    for argv in (["close"], ["close", "-t", "active"]):
        calls = fake_transport({
            "list_targets": {
                "ok": True,
                "result": [{"target_id": "123:1:7", "selector": "foo.bndb", "view_id": "1"}],
            },
            "close_binary": {"ok": True, "result": {"closed": [{"path": "/tmp/foo", "unsaved": False}]}},
        })

        rc = bn.cli.main([*argv, "--format", "text"])

        assert rc == 0, argv
        assert [c["op"] for c in calls] == ["list_targets", "close_binary"], argv
        assert calls[-1]["target"] == "123:1:7", argv
        # ...and sends it with `pinned_target`, so the bridge resolves that id
        # by identity only, never a file whose name spells it (#996 review N1).
        assert calls[-1]["params"] == {"pinned_target": True}, argv
        assert "closed: /tmp/foo" in capsys.readouterr().out


def test_close_empty_selector_errors_without_closing(fake_transport, monkeypatch, capsys):
    # `bn close -t ""` is neither an explicit selector nor a bare close; it must
    # ERROR -- with one target open as much as with several -- and never send
    # close_binary. (It used to resolve like a bare close and tear the single
    # target down.)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    one = {"ok": True, "result": [{"target_id": "123:1:7", "selector": "foo.bndb", "view_id": "1"}]}
    for listing in (one, _TWO_TARGETS):
        for selector in ("", "   "):
            calls = fake_transport({
                "list_targets": listing,
                "close_binary": {"ok": True, "result": {"closed": []}},
            })

            rc = bn.cli.main(["close", "-t", selector, "--format", "text"])

            assert rc == 2, (selector, listing)
            assert "close_binary" not in [c["op"] for c in calls], (selector, listing)
            err = capsys.readouterr().err
            assert "empty" in err and "--target" in err, (selector, listing)


def test_close_empty_selector_errors_even_with_sticky_pin(fake_transport, monkeypatch, capsys):
    # A sticky target pin must not paper over an explicit `-t ""`: the empty
    # selector is still an error (and the pin is not used either).
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"target": "foo.bndb"})
    calls = fake_transport({
        "list_targets": {
            "ok": True,
            "result": [{"target_id": "123:1:7", "selector": "foo.bndb", "view_id": "1"}],
        },
        "close_binary": {"ok": True, "result": {"closed": []}},
    })

    rc = bn.cli.main(["close", "-t", "", "--format", "text"])

    assert rc == 2
    assert "close_binary" not in [c["op"] for c in calls]
    assert "empty" in capsys.readouterr().err


def test_close_rejects_target_with_path(fake_transport, monkeypatch, capsys):
    # `bn close -t alpha.so /proj/beta.so`: the bridge gives the target priority
    # and the path was silently ignored. Contradictory -> error before any
    # request, mirroring the path+--all guard.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({
        "list_targets": _TWO_TARGETS,
        "close_binary": {"ok": True, "result": {"closed": []}},
    })

    rc = bn.cli.main(["close", "-t", "alpha.so", "/proj/beta.so", "--format", "text"])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "not both" in err and "--target" in err


def test_close_rejects_target_with_all(fake_transport, monkeypatch, capsys):
    # `bn close -t alpha.so --all`: the target won and --all was silently
    # discarded. Contradictory -> error before any request.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({
        "list_targets": _TWO_TARGETS,
        "close_binary": {"ok": True, "result": {"closed": []}},
    })

    rc = bn.cli.main(["close", "-t", "alpha.so", "--all", "--format", "text"])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "not both" in err and "--all" in err


def test_close_sticky_pin_with_path_or_all_is_not_a_conflict(fake_transport, monkeypatch, capsys):
    # Only an EXPLICIT -t conflicts with a path / --all. A sticky pin is dropped
    # for close (it must never pick what gets torn down), so `bn close <path>`
    # and `bn close --all` keep working under a pin.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"target": "alpha.so"})
    for argv, expect_params in (
        (["close", "/tmp/one-binary"], {"path": str(__import__("pathlib").Path("/tmp/one-binary").resolve())}),
        (["close", "--all"], {"all": True}),
    ):
        calls = fake_transport({
            "list_targets": _TWO_TARGETS,
            "close_binary": {"ok": True, "result": {"closed": []}},
        })

        rc = bn.cli.main([*argv, "--format", "text"])

        assert rc == 0, argv
        assert [c["op"] for c in calls] == ["close_binary"], argv
        assert calls[-1]["target"] is None, argv
        assert calls[-1]["params"] == expect_params, argv


def test_close_bare_multiple_targets_requires_target(fake_transport, monkeypatch, capsys):
    # #664: bare `bn close` under multiple open targets used to close ALL of
    # them (the bridge treated "no target" as close-all) while `bn save`
    # refused. It now refuses with the same actionable hint + open-target list
    # as every other target-required command, and never sends close_binary.
    # `-t active` is the same volatile literal spelled explicitly and must
    # behave the same (it is never forwarded for the bridge to re-resolve).
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    for argv in (["close"], ["close", "-t", "active"]):
        calls = fake_transport({
            "list_targets": _TWO_TARGETS,
            "close_binary": {"ok": True, "result": {"closed": []}},
        })

        rc = bn.cli.main([*argv, "--format", "text"])

        assert rc == 2, argv
        assert [c["op"] for c in calls] == ["list_targets"], argv
        err = capsys.readouterr().err
        assert "multiple targets are open" in err, argv
        assert ("requires --target" in err) == (argv == ["close"]), argv
        assert "alpha.so" in err and "beta.so" in err, argv


def test_close_never_forwards_the_active_literal(fake_transport, monkeypatch, capsys):
    # #664 round 2 (B2): `active` is volatile -- the bridge re-resolves it at
    # close time, so a concurrent close/load could land the close on a
    # different binary. The CLI must never send it for close: it is resolved
    # client-side to the observed target_id (single target) or refused
    # (multiple), exactly like a bare close. Nothing else reaches the bridge.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({
        "list_targets": _TWO_TARGETS,
        "close_binary": {"ok": True, "result": {"closed": []}},
    })

    rc = bn.cli.main(["close", "-t", "active", "--format", "text"])

    assert rc == 2
    assert [c["op"] for c in calls] == ["list_targets"]
    assert not any(c["target"] == "active" for c in calls)
    assert "multiple targets are open" in capsys.readouterr().err


def test_close_explicit_target_multiple_targets_skips_implicit_resolution(fake_transport, monkeypatch, capsys):
    # `bn close -t <target>` keeps working under multiple targets: an explicit
    # selector is forwarded as-is with no list_targets round-trip.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({
        "list_targets": _TWO_TARGETS,
        "close_binary": {"ok": True, "result": {"closed": [{"path": "/proj/beta.so", "unsaved": False}]}},
    })

    rc = bn.cli.main(["close", "-t", "beta.so", "--format", "text"])

    assert rc == 0
    assert [c["op"] for c in calls] == ["close_binary"]
    assert calls[-1]["target"] == "beta.so"


def test_close_path_and_all_skip_target_resolution(fake_transport, monkeypatch, capsys):
    # `bn close <path>` and `bn close --all` keep their explicit semantics under
    # multiple targets: neither consults list_targets nor requires -t.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    for argv, expect_params in (
        (["close", "/tmp/one-binary"], {"path": str(__import__("pathlib").Path("/tmp/one-binary").resolve())}),
        (["close", "--all"], {"all": True}),
    ):
        calls = fake_transport({
            "list_targets": _TWO_TARGETS,
            "close_binary": {"ok": True, "result": {"closed": []}},
        })

        rc = bn.cli.main([*argv, "--format", "text"])

        assert rc == 0, argv
        assert [c["op"] for c in calls] == ["close_binary"], argv
        assert calls[-1]["target"] is None, argv
        assert calls[-1]["params"] == expect_params, argv


def test_close_rejects_path_and_all_together(monkeypatch, capsys):
    # `bn close <path> --all` is contradictory; the bridge would let --all win
    # and close everything despite naming one file. The CLI rejects it before
    # any request is sent (#85).
    sent = {"called": False}

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False, **kwargs):
        sent["called"] = True
        return {"ok": True, "result": {"closed": []}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["close", "/tmp/one-binary", "--all", "--format", "text"])

    assert rc == 2  # BridgeError -> exit 2
    assert sent["called"] is False  # never reached the bridge
    err = capsys.readouterr().err
    assert "not both" in err


def test_target_use_validates_and_writes_state(tmp_session, monkeypatch, capsys):
    # target use validates the selector against the open targets before pinning,
    # so a known selector is persisted (#55).
    targets = [{"selector": "pam_qnx.so.2", "filename": "/x/pam_qnx.so.2"}]
    monkeypatch.setattr(bn.cli, "send_request", lambda *_a, **_kw: {"result": targets})

    rc = bn.cli.main(["target", "use", "pam_qnx.so.2"])

    assert rc == 0
    assert bn.session_state.read()["target"] == "pam_qnx.so.2"
    assert "target: pam_qnx.so.2" in capsys.readouterr().out


def test_target_use_rejects_unknown_selector_without_pinning(tmp_session, monkeypatch, capsys):
    # A typo must NOT be persisted: an unknown selector is rejected with exit 2
    # and the pin is left unchanged, instead of poisoning every later command (#55).
    targets = [{"selector": "pam_qnx.so.2", "filename": "/x/pam_qnx.so.2"}]
    monkeypatch.setattr(bn.cli, "send_request", lambda *_a, **_kw: {"result": targets})

    rc = bn.cli.main(["target", "use", "TOTALLY-BOGUS-XYZ"])

    assert rc == 2
    assert "Unknown target selector" in capsys.readouterr().err
    assert bn.session_state.read() == {}   # pin NOT written


def test_target_use_does_not_overwrite_existing_pin_on_reject(tmp_session, monkeypatch, capsys):
    # A failed `target use` must leave a previously-valid pin intact.
    bn.session_state.update(target="pam_qnx.so.2")
    targets = [{"selector": "pam_qnx.so.2", "filename": "/x/pam_qnx.so.2"}]
    monkeypatch.setattr(bn.cli, "send_request", lambda *_a, **_kw: {"result": targets})

    rc = bn.cli.main(["target", "use", "bogus"])

    assert rc == 2
    assert bn.session_state.read()["target"] == "pam_qnx.so.2"   # unchanged


@pytest.mark.parametrize("argv,original", [
    (["-t", "2", "target", "info"], "main"),
    (["target", "close", "2"], "main"),
    (["target", "use", "2"], "main"),
    (["save"], "2"),
])
def test_view_numbers_never_route_to_a_legacy_bridge_or_replace_a_pin(
        tmp_session, fake_transport, capsys, argv, original):
    calls = fake_transport({})
    bn.session_state.update(target=original)
    assert bn.cli.main(argv) == 2
    error = capsys.readouterr().err
    assert "view_id is process-local" in error
    assert "bn target list" in error
    if original == "2":
        assert "bn target clear" in error
    assert calls == []
    assert bn.session_state.read()["target"] == original


def test_numeric_environment_does_not_steer_a_write_or_block_loading(
        monkeypatch, fake_transport, capsys, tmp_path):
    raw = tmp_path / "helper"
    raw.write_bytes(b"sample")
    calls = fake_transport({
        "load_binary": {"ok": True, "result": {"loaded": True, "path": str(raw), "targets": []}}
    })
    monkeypatch.setenv("BN_TARGET", " 2 ")
    assert bn.cli.main(["refresh"]) == 2
    assert "unset BN_TARGET" in capsys.readouterr().err
    assert calls == []
    assert bn.cli.main(["-i", "lab", "load", str(raw)]) == 0
    assert calls[-1]["target"] is None


@pytest.mark.parametrize("listed", ["samples/2", "2"])
def test_legacy_numeric_pin_does_not_mark_an_unrelated_target(tmp_session, fake_transport, capsys, listed):
    bn.session_state.update(target="2")
    fake_transport({"list_targets": {"ok": True, "result": [
        {"target_id": "99:1:11", "selector": listed, "filename": "/samples/2", "view_id": "1"},
        {"target_id": "99:2:22", "selector": "helper", "filename": "/samples/helper", "view_id": "2"},
    ]}})
    assert bn.cli.main(["target", "list", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)["items"]
    assert not any(row.get("sticky") for row in rows)
    # Even if a legacy bridge advertised the reserved number, the qualified
    # target ID remains usable to replace that stale pin.
    replacement = "99:1:11" if listed == "2" else listed
    assert rows[0]["selector"] == replacement
    assert bn.cli.main(["target", "use", replacement]) == 0
    assert bn.session_state.read()["target"] == replacement


def test_target_clear_removes_state(tmp_session, capsys):
    bn.session_state.update(target="pam_qnx.so.2")

    rc = bn.cli.main(["target", "clear"])

    assert rc == 0
    assert "target" not in bn.session_state.read()
    assert capsys.readouterr().out.strip() == "cleared"


# --- bn load --no-bndb plumbing ---


def test_load_defaults_to_prefer_bndb(fake_transport, tmp_path):
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    calls = fake_transport({
        "load_binary": {"ok": True, "result": {"loaded": True, "path": str(raw), "notes": [], "targets": []}}
    })
    rc = bn.cli.main(["load", str(raw)])

    assert rc == 0
    assert calls[-1]["params"]["prefer_bndb"] is True


def test_load_no_bndb_flag_disables_prefer_bndb(fake_transport, tmp_path):
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    calls = fake_transport({
        "load_binary": {"ok": True, "result": {"loaded": True, "path": str(raw), "notes": [], "targets": []}}
    })
    rc = bn.cli.main(["load", "--no-bndb", str(raw)])

    assert rc == 0
    assert calls[-1]["params"]["prefer_bndb"] is False


def test_load_refuses_ambient_routing_with_multiple_instances(
    fake_transport, monkeypatch, tmp_path, capsys
):
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    calls = fake_transport()
    monkeypatch.setattr(
        bn.cli,
        "list_instances",
        lambda: [
            types.SimpleNamespace(instance_id="one", pid=11, socket_path="/tmp/one.sock", started_at=None),
            types.SimpleNamespace(instance_id="two", pid=22, socket_path="/tmp/two.sock", started_at=None),
        ],
    )

    rc = bn.cli.main(["load", str(raw)])

    assert rc == 2
    assert calls == []
    message = capsys.readouterr().err
    assert "explicit -i/--instance" in message
    assert "- one (pid=11" in message
    assert "- two (pid=22" in message


def test_load_routes_on_bn_instance_with_multiple_instances_992(
    fake_transport, monkeypatch, tmp_path
):
    """#992: BN_INSTANCE names an instance for `load` exactly as for every other
    command; only the sticky `bn instance use` pin stays ambient and refused."""
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [
        types.SimpleNamespace(instance_id="one", pid=11, socket_path="/tmp/one.sock", started_at=None),
        types.SimpleNamespace(instance_id="two", pid=22, socket_path="/tmp/two.sock", started_at=None),
    ])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    loaded = {"ok": True, "result": {"loaded": True, "path": str(raw), "targets": []}}

    monkeypatch.setenv("BN_INSTANCE", "one")
    calls = fake_transport({"load_binary": loaded})
    assert bn.cli.main(["load", str(raw)]) == 0
    assert [(c["op"], c["instance_id"]) for c in calls] == [("load_binary", "one")]

    monkeypatch.delenv("BN_INSTANCE")
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"instance_id": "one"})
    calls = fake_transport({"load_binary": loaded})
    assert bn.cli.main(["load", str(raw)]) == 2
    assert calls == []


_NAMED_TARGETS = {
    "ok": True,
    "result": [
        # A view whose FILE is named `5`, beside one that holds view id 5, and
        # a raw `hello` beside a `hello.bndb`.
        {"target_id": "123:4:1", "selector": "5", "view_id": "4",
         "basename": "5", "filename": "/pub/5"},
        {"target_id": "123:5:2", "selector": "fetch", "view_id": "5",
         "basename": "fetch", "filename": "/pub/fetch"},
        {"target_id": "123:6:3", "selector": "hello.bndb", "view_id": "6",
         "basename": "hello.bndb", "filename": "/pub/hello.bndb"},
    ],
}


def test_close_takes_a_bare_name_as_its_exact_file_name_996(
    fake_transport, monkeypatch, tmp_path, capsys
):
    """#996: `bn close hello` from an unrelated cwd resolved it as
    `<cwd>/hello` and failed. A bare name that is no file here closes the ONE
    open target with exactly that file name, pinned by target_id -- never a
    view id, never a `.bndb`-stripped alias, never the volatile `active` (#996
    review). An existing file stays a path."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    closed = {"ok": True, "result": {"closed": ["/pub/5"]}}

    calls = fake_transport({"list_targets": _NAMED_TARGETS, "close_binary": closed})
    assert bn.cli.main(["close", "5"]) == 0
    assert [c["op"] for c in calls] == ["list_targets", "close_binary"]
    assert calls[-1]["target"] == "123:4:1"          # the file `5`, not view id 5
    # Sent as a PIN: the bridge resolves exactly that id, never a file named
    # like it (#996 review N1).
    assert calls[-1]["params"] == {"pinned_target": True}

    # `hello` is only a `.bndb`-stripped alias of `hello.bndb`: nothing closes.
    calls = fake_transport({"list_targets": _NAMED_TARGETS, "close_binary": closed})
    assert bn.cli.main(["close", "hello"]) == 2
    assert [c["op"] for c in calls] == ["list_targets"]
    err = capsys.readouterr().err
    assert "No open target is named 'hello'" in err
    assert "-t hello.bndb" in err

    # `active` is not a name: it stays a path, as on base.
    calls = fake_transport({"close_binary": closed})
    assert bn.cli.main(["close", "active"]) == 0
    assert calls[-1]["target"] is None
    assert calls[-1]["params"] == {"path": str(tmp_path / "active")}

    (tmp_path / "fetch").write_bytes(b"")
    calls = fake_transport({"close_binary": closed})
    assert bn.cli.main(["close", "fetch"]) == 0
    assert calls[-1]["target"] is None
    assert calls[-1]["params"] == {"path": str(tmp_path / "fetch")}


def test_close_by_name_refuses_two_targets_with_that_file_name_996(
    fake_transport, monkeypatch, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    twins = {"ok": True, "result": [
        {"target_id": "1:1:1", "selector": "a/foo", "view_id": "1", "basename": "foo"},
        {"target_id": "1:2:2", "selector": "b/foo", "view_id": "2", "basename": "foo"},
    ]}
    calls = fake_transport({"list_targets": twins})
    assert bn.cli.main(["close", "foo"]) == 2
    assert [c["op"] for c in calls] == ["list_targets"]
    err = capsys.readouterr().err
    assert "2 open targets are named 'foo'" in err
    assert "-t a/foo" in err and "-t b/foo" in err

    # Nothing open at all: say so, without an empty "Open targets:" listing.
    calls = fake_transport({"list_targets": {"ok": True, "result": []}})
    assert bn.cli.main(["close", "foo"]) == 2
    err = capsys.readouterr().err
    assert "No targets are open" in err
    assert "Open targets:" not in err


def test_stripped_close_refusal_is_spelled_as_the_command_that_was_run_996(
    monkeypatch, capsys
):
    """#996 round-3 nit: the bridge names the listed selector; `bn close` gets
    `bn close -t <sel>` and `bn target close` (positional) `bn target close <sel>`
    -- never a `-t` the second command rejects."""
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    refusal = (
        "close_binary: 'a/hello' names /p/a/hello.bndb only through its "
        "`.bndb`-stripped name; close it by its listed selector instead: "
        "'a/hello db.bndb'")

    def refuse(op, **kwargs):
        assert op == "close_binary"
        raise bn.cli.BridgeError(refusal)  # what send_request raises for ok:false

    for argv, expected in (
        (["close", "-t", "a/hello"], "`bn close -t 'a/hello db.bndb'`"),
        (["close", "-t", "a/hello", "--format", "text"],
         "`bn close --format=text -t 'a/hello db.bndb'`"),
        (["target", "close", "a/hello"], "`bn target close 'a/hello db.bndb'`"),
        (["-i", "demo", "target", "close", "a/hello"],
         "`bn -i demo target close 'a/hello db.bndb'`"),
    ):
        monkeypatch.setattr(bn.cli, "send_request", refuse)
        assert bn.cli.main(argv) == 2, argv
        err = capsys.readouterr().err
        assert f"close it with {expected}." in err, (argv, err)
        assert "listed selector instead" not in err


def test_target_list_and_info_name_the_answering_instance_996(fake_transport, capsys):
    """#996: a lone instance answers from any cwd, so the output names it."""
    row = {"target_id": "123:1:7", "selector": "hello", "view_id": "1"}
    fake_transport({
        "list_targets": {"ok": True, "result": [row], "instance": "demo"},
        "target_info": {"ok": True, "result": dict(row), "instance": "demo"},
    })
    assert bn.cli.main(["target", "list"]) == 0
    assert capsys.readouterr().out.startswith("instance: demo\n")
    assert bn.cli.main(["target", "list", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["instance"] == "demo"
    assert bn.cli.main(["-t", "hello", "target", "info"]) == 0
    assert "\tinstance: demo" in capsys.readouterr().out
    assert bn.cli.main(["-t", "hello", "target", "info", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["instance"] == "demo"

    # An empty listing still says which bridge has nothing open.
    fake_transport({"list_targets": {"ok": True, "result": [], "instance": "demo"}})
    assert bn.cli.main(["target", "list"]) == 0
    assert capsys.readouterr().out.startswith("instance: demo\n")


def test_load_quick_flag_sets_quick_param(monkeypatch, tmp_path):
    raw = tmp_path / "foo.so"; raw.write_bytes(b"")
    captured = _load_capture(monkeypatch, raw, analyzed=False)
    assert bn.cli.main(["load", "--quick", str(raw)]) == 0
    assert captured["quick"] is True


def test_load_no_analysis_alias_sets_quick_param(monkeypatch, tmp_path):
    raw = tmp_path / "foo.so"; raw.write_bytes(b"")
    captured = _load_capture(monkeypatch, raw, analyzed=False)
    assert bn.cli.main(["load", "--no-analysis", str(raw)]) == 0
    assert captured["quick"] is True


def test_load_default_is_not_quick(monkeypatch, tmp_path):
    raw = tmp_path / "foo.so"; raw.write_bytes(b"")
    captured = _load_capture(monkeypatch, raw, analyzed=True)
    assert bn.cli.main(["load", str(raw)]) == 0
    assert captured["quick"] is False


def test_load_quick_output_marks_not_analyzed(monkeypatch, tmp_path, capsys):
    raw = tmp_path / "foo.so"; raw.write_bytes(b"")
    _load_capture(monkeypatch, raw, analyzed=False)
    assert bn.cli.main(["load", "--quick", str(raw)]) == 0
    out = capsys.readouterr().out
    assert "[not analyzed]" in out
    assert "bn refresh" in out


def test_load_text_renders_notes(fake_transport, tmp_path, capsys):
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    bndb = tmp_path / "foo.so.bndb"

    fake_transport({
        "load_binary": {
            "ok": True,
            "result": {
                "loaded": True,
                "path": str(bndb),
                "requested_path": str(raw),
                "notes": [f"loaded {bndb} instead of {raw} (use --no-bndb to skip)"],
                "targets": [],
            },
        }
    })
    rc = bn.cli.main(["load", str(raw)])

    assert rc == 0
    stdout = capsys.readouterr().out
    assert f"loaded: {bndb}" in stdout
    assert "note: loaded" in stdout
    assert "--no-bndb" in stdout


def test_fake_transport_is_no_more_forgiving_than_the_real_send_request(fake_transport):
    """#787: the recorder must bind EXACTLY like the `send_request` it replaces.

    The real function declares no `**kwargs`, so a call carrying a keyword it
    does not name -- a misspelling, or one a refactor removed -- is a TypeError
    against a live bridge. A recorder with a catch-all swallows that call and
    the mocked suite stays green, which is the blindness #787 set out to remove
    one level down: the fake itself would be the reason a broken call shape
    ships. Pinned as parameter-for-parameter equality, so a routing kwarg added
    to the real signature must also reach the recorder, and the recorder can
    never accept a shape the real call rejects.
    """
    # Captured BEFORE install(), while `bn.cli.send_request` is still the real
    # function the fixture is about to shadow.
    real = inspect.signature(bn.cli.send_request)
    fake_transport({"sections": {"ok": True, "result": []}})
    fake = inspect.signature(bn.cli.send_request)

    def shape(sig):
        return [(p.name, p.kind, p.default) for p in sig.parameters.values()]

    assert shape(fake) == shape(real)

    with pytest.raises(TypeError, match="timeuot"):
        real.bind("sections", timeuot=5)
    with pytest.raises(TypeError, match="timeuot"):
        bn.cli.send_request("sections", timeuot=5)


def test_load_opts_into_spawn_missing_named(fake_transport, tmp_path):
    # `bn load --instance <new-id>` should auto-spawn that named bridge, so the
    # load handler is the one command that opts into spawn_missing_named. Read
    # off the SHARED recorder (#787): the routing kwarg is part of the recorded
    # request, so a regression that dropped it fails here instead of passing.
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    calls = fake_transport({"load_binary": {"ok": True, "result": {
        "loaded": True, "path": str(raw), "notes": [], "targets": []}}})
    rc = bn.cli.main(["load", str(raw), "--instance", "brandnew"])

    assert rc == 0
    assert calls[-1]["op"] == "load_binary"
    assert calls[-1]["instance_id"] == "brandnew"
    assert calls[-1]["spawn_missing_named"] is True


def test_non_load_command_does_not_spawn_missing_named(fake_transport):
    # Read commands must not silently spawn a process for a typo'd --instance.
    calls = fake_transport({"sections": {"ok": True, "result": []}})
    rc = bn.cli.main(["sections", "--target", "active"])

    assert rc == 0
    assert calls[-1]["op"] == "sections"
    assert calls[-1]["spawn_missing_named"] is False


def test_load_accepts_instance_id_alias_for_spawn_name(fake_transport, tmp_path):
    # #258: `bn load --instance-id <new-id>` is an alias for `--instance <new-id>`,
    # so the spawn-name flag is consistent with `bn session start --instance-id`.
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    calls = fake_transport({"load_binary": {"ok": True, "result": {
        "loaded": True, "path": str(raw), "notes": [], "targets": []}}})
    rc = bn.cli.main(["load", str(raw), "--instance-id", "brandnew"])

    assert rc == 0
    assert calls[-1]["op"] == "load_binary"
    assert calls[-1]["instance_id"] == "brandnew"
    assert calls[-1]["spawn_missing_named"] is True

def test_load_instance_id_does_not_clobber_env_instance(fake_transport, tmp_path):
    # The --instance-id alias defaults to SUPPRESS, so when it is NOT passed it
    # must not overwrite a root-level --instance / BN_INSTANCE selection.
    raw = tmp_path / "foo.so"
    raw.write_bytes(b"")
    calls = fake_transport({"load_binary": {"ok": True, "result": {
        "loaded": True, "path": str(raw), "notes": [], "targets": []}}})
    rc = bn.cli.main(["--instance", "fromroot", "load", str(raw)])

    assert rc == 0
    assert calls[-1]["instance_id"] == "fromroot"


def test_load_forwards_workdir_for_private_project_association(
    monkeypatch, tmp_path
):
    captured = {}

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None,
                          spawn_missing_named=False, **kwargs):
        assert op == "load_binary"
        captured.update(params or {})
        return {"ok": True, "result": {"loaded": True, "targets": []}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    binpath = tmp_path / "prog"
    binpath.write_bytes(b"\x7fELF")

    rc = bn.cli.main(["load", str(binpath)])

    assert rc == 0
    assert captured["workdir"] == os.getcwd()
    assert "no_marker" not in captured


def test_close_empty_path_errors_without_closing(fake_transport, monkeypatch, capsys):
    # `bn close ""` -- an unset shell variable expanding to an empty positional
    # -- used to be truthiness-tested, so it silently became a BARE close and
    # tore down the sole open target. Same hazard class as `-t ""`: the empty
    # operand is an error, with one target open as with several, and nothing
    # is sent.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    one = {"ok": True, "result": [{"target_id": "123:1:7", "selector": "foo.bndb", "view_id": "1"}]}
    for listing in (one, _TWO_TARGETS):
        for path in ("", "   "):
            calls = fake_transport({
                "list_targets": listing,
                "close_binary": {"ok": True, "result": {"closed": [{"path": "/tmp/foo", "unsaved": False}]}},
            })

            rc = bn.cli.main(["close", path, "--format", "text"])

            assert rc == 2, (path, listing)
            assert calls == [], (path, listing)
            err = capsys.readouterr().err
            assert "path is empty" in err, (path, listing)


def test_close_empty_path_with_all_is_rejected_as_conflict(fake_transport, monkeypatch, capsys):
    # `bn close "" --all` used to bypass the path+--all guard (empty path is
    # falsy) and close EVERYTHING. The empty positional is still a given
    # operand: it conflicts with --all exactly like a real path would.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({
        "list_targets": _TWO_TARGETS,
        "close_binary": {"ok": True, "result": {"closed": []}},
    })

    rc = bn.cli.main(["close", "", "--all", "--format", "text"])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "not both" in err and "--all" in err


def test_close_target_with_empty_path_is_rejected_as_conflict(fake_transport, monkeypatch, capsys):
    # `bn close -t alpha.so ""` used to drop the (falsy) path silently and
    # close alpha.so. The empty positional conflicts with --target like a real
    # path would; nothing is sent.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({
        "list_targets": _TWO_TARGETS,
        "close_binary": {"ok": True, "result": {"closed": []}},
    })

    rc = bn.cli.main(["close", "-t", "alpha.so", "", "--format", "text"])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "not both" in err and "--target" in err


def test_save_rejects_explicit_empty_target(fake_transport, monkeypatch, capsys):
    # #690 r3 (R1): the sticky is-None doctrine means an explicit-but-empty
    # selector is never pin-filled -- so it must be REJECTED centrally, not
    # forwarded. Pre-r3, `bn save -t ""` sent target="" and the bridge's
    # resolve("") returned the focused GUI tab with no count check: a silent
    # wrong-target disk write from an unset shell variable.
    for sticky in ({}, {"target": "beta.so"}):
        calls = fake_transport({})
        monkeypatch.setattr(bn.cli.session_state, "read", lambda s=sticky: s)

        rc = bn.cli.main(["save", "-t", ""])

        assert rc == 2, sticky
        assert calls == [], sticky  # nothing reaches the bridge
        err = capsys.readouterr().err
        assert "--target is empty" in err, sticky


@pytest.mark.parametrize("argv", [["-t", "", "decompile", "main"], ["close", "-t", " "]])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_empty_target_advice_uses_only_the_selected_bridge(monkeypatch, capsys, argv, count):
    selected = _fake_bridge_instance("work")
    calls = []

    def choose(instance_id, **kwargs):
        assert instance_id == "work" and not kwargs["auto_start"]
        return selected

    def send(instance, op, **kwargs):
        assert instance is selected
        calls.append((op, kwargs["target"]))
        assert kwargs["params"]["strict"]
        return {"ok": True, "result": _TWO_TARGETS["result"][:count]}

    monkeypatch.setattr(bn.cli, "choose_instance", choose)
    monkeypatch.setattr(bn.cli, "_send_request_to_instance", send)
    _assert_no_bridge_call(monkeypatch)
    assert bn.cli.main(["-i", "work", *argv]) == 2
    assert calls == [("list_targets", None)]
    err = capsys.readouterr().err
    assert "--target is empty" in err
    assert ("omit --target" in err) == (count == 1)
    if count > 1:
        assert "bn -t alpha.so -i work" in err and "bn -t beta.so -i work" in err


def test_empty_target_does_not_spawn_or_assume_a_target(monkeypatch, capsys):
    import bn.transport

    monkeypatch.setattr(bn.transport, "list_instances", lambda **kwargs: [])
    monkeypatch.setattr(bn.transport, "_auto_spawn_locked",
                        lambda **kwargs: pytest.fail("empty selector started a bridge"))
    assert bn.cli.main(["function", "list", "--target="]) == 2
    err = capsys.readouterr().err
    assert "--target is empty" in err and "omit --target" not in err


def test_function_list_rejects_whitespace_target(fake_transport, monkeypatch, capsys):
    # The central rejection covers every command and the whitespace spelling.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({})

    rc = bn.cli.main(["function", "list", "-t", "   "])

    assert rc == 2
    assert calls == []
    assert "--target is empty" in capsys.readouterr().err


def test_save_rejects_explicit_empty_path(fake_transport, monkeypatch, capsys):
    # Same unset-shell-var doctrine for save's positional: `bn save "$OUT"`
    # with $OUT unset must not silently save to the default path.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({})

    rc = bn.cli.main(["save", ""])

    assert rc == 2
    assert calls == []
    assert "path is empty" in capsys.readouterr().err


def test_close_padded_active_is_forwarded_not_collapsed(fake_transport, monkeypatch, capsys):
    # #690 r3 (R2): only the EXACT literal "active" is intercepted for close.
    # A padded " active " was a safe unknown-selector error pre-round-2; the
    # strip() collapse turned it into a destructive sole-target close. It must
    # be forwarded verbatim so the bridge rejects it as unknown.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False, **kwargs):
        calls.append({"op": op, "target": target})
        raise bn.cli.BridgeError("Unknown target selector:  active ")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["close", "-t", " active ", "--format", "text"])

    assert rc == 2
    assert [c["op"] for c in calls] == ["close_binary"]
    assert calls[0]["target"] == " active "
    assert "Unknown target selector" in capsys.readouterr().err


@pytest.mark.parametrize("argv, spelling", [
    (["close", "-t", "active"], "`-t active`"),
    (["target", "close", "active"], "`active`"),
])
def test_close_explicit_active_refusal_explains_active(fake_transport, monkeypatch, capsys,
                                                       argv, spelling):
    # #690 r3: when the user DID pass `-t active` and close refuses under
    # multiple targets, the generic "requires --target" hint alone is
    # misleading (they passed --target). The refusal must say the volatile
    # `active` spelling is not honored for close.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({
        "list_targets": _TWO_TARGETS,
        "close_binary": {"ok": True, "result": {"closed": []}},
    })

    rc = bn.cli.main([*argv, "--format", "text"])

    assert rc == 2
    assert [c["op"] for c in calls] == ["list_targets"]
    err = capsys.readouterr().err
    assert err.startswith(f"{spelling} is not honored for close")
    assert "requires --target" not in err
    assert "alpha.so" in err and "beta.so" in err and "--all" in err


def test_bare_close_survives_malformed_list_targets_reply(monkeypatch, capsys):
    # #690 r3/r4: the target_id peek must fail as a clean BridgeError (exit
    # 2) on a stale bridge's odd list_targets shapes -- never a raw traceback
    # on the cleanup path. The list_targets OP has always returned a bare
    # array (the {kind, items} envelope exists only in CLI output), so a dict
    # result is malformed like any other non-list.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    shapes = [
        ({"ok": True}, 2, None),                                   # no result key
        ({"ok": True, "result": None}, 2, None),                   # null result
        ({"ok": True, "result": {"kind": "targets", "items": [
            {"target_id": "123:1:7", "selector": "foo.bndb"}]}},
         2, None),                                    # dict result = malformed
        ({"ok": True, "result": [{"selector": "foo.bndb"}]}, 2, None),  # no target_id
    ]
    for reply, want_rc, want_target in shapes:
        calls = []

        def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                              instance_id=None, spawn_missing_named=False,
                              _reply=reply, **kwargs):
            calls.append({"op": op, "target": target})
            if op == "list_targets":
                return _reply
            assert op == "close_binary"
            return {"ok": True, "result": {"closed": [{"path": "/tmp/foo", "unsaved": False}]}}

        monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

        rc = bn.cli.main(["close", "--format", "text"])
        capsys.readouterr()

        assert rc == want_rc, reply
        if want_target is not None:
            assert calls[-1]["target"] == want_target, reply


# --- `bn target close SELECTOR` -------------------------------------------
#
# Dogfood agents reached for `bn target close` first (it is where `target
# list`/`use`/`info` live) and got an argparse error, then guessed their way to
# `bn close -t`. The explicit subcommand exists so the discovery path that
# agents actually take leads somewhere, and it must delegate to the canonical
# close so unsaved-safety and selector validation cannot drift.

def test_target_close_forwards_the_selector_to_canonical_close(fake_transport, monkeypatch, capsys):
    calls = fake_transport({
        "close_binary": {"ok": True, "result": {"closed": [{"path": "/tmp/foo.bndb", "unsaved": False}]}}
    })
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["target", "close", "foo.bndb", "--format", "text"])

    assert rc == 0
    assert calls[-1]["op"] == "close_binary"
    assert calls[-1]["target"] == "foo.bndb"
    # One concrete target, never a fan-out.
    assert "all" not in calls[-1]["params"]
    assert "path" not in calls[-1]["params"]
    assert "closed: /tmp/foo.bndb" in capsys.readouterr().out


def test_target_close_preserves_unsaved_warning(fake_transport, monkeypatch, capsys):
    # The whole reason close is not a one-liner: it warns when the view it tore
    # down had unsaved analysis. The alias must not lose that.
    fake_transport({
        "close_binary": {"ok": True, "result": {"closed": [{"path": "/tmp/foo.bndb", "unsaved": True}]}}
    })
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["target", "close", "foo.bndb", "--format", "text"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "unsaved" in out.lower()
    assert "bn save" in out


def test_target_close_rejects_an_empty_selector_without_closing(fake_transport, monkeypatch, capsys):
    # `bn target close "$SEL"` with SEL unset must error, never fall through to
    # a bare close that tears down whatever single target happens to be open.
    calls = fake_transport({"close_binary": {"ok": True, "result": {"closed": []}}})
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["target", "close", ""])

    assert rc != 0
    assert not [call for call in calls if call["op"] == "close_binary"]
    err = capsys.readouterr().err
    assert "selector is empty" in err
    # The recovery must be phrased in THIS command's vocabulary: `--target` is
    # not an option here, so pointing at it would be dead advice.
    assert "--target" not in err
    assert "bn target list" in err


def test_target_close_requires_a_selector(fake_transport, capsys):
    # No ambient selector: omitting the argument is an argparse error, not an
    # implicit "close whatever is pinned/open".
    fake_transport({})
    with pytest.raises(SystemExit):
        bn.cli.main(["target", "close"])
    assert "selector" in capsys.readouterr().err.lower()


def test_target_close_ignores_a_sticky_pin(fake_transport, monkeypatch, capsys):
    # A sticky `target use` pin must never decide what a destructive close tears
    # down; the named selector is the only input.
    calls = fake_transport({
        "close_binary": {"ok": True, "result": {"closed": [{"path": "/tmp/beta", "unsaved": False}]}}
    })
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {"target": "alpha.bndb"})

    rc = bn.cli.main(["target", "close", "beta.bndb", "--format", "text"])

    assert rc == 0
    assert calls[-1]["target"] == "beta.bndb"


def test_target_close_is_advertised_by_help_and_capabilities(fake_transport, capsys):
    fake_transport({})

    assert bn.cli.main(["help", "target"]) == 0
    assert "target close" in capsys.readouterr().out

    assert bn.cli.main(["capabilities", "--format", "json"]) == 0
    catalog = json.loads(capsys.readouterr().out)
    entry = next(
        item for item in catalog["items"] if item["command"] == "target close"
    )
    assert entry["group"] == "target"
    assert "close" in entry["help"].lower()
    assert "close" in entry["see_also"]
