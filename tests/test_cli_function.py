from __future__ import annotations

import json
import re
import types

import bn.cli
import pytest

from _cli_helpers import *  # noqa: F401,F403
from _bridge_fakes import _FakeBasicBlock, _FakeBV, _FakeFunction, _load_bridge


def test_function_list_uses_implicit_target_when_single_target_is_open(fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {
            "ok": True,
            "result": [{"target_id": "123:1:7", "selector": "SnailMail_unwrapped.exe.bndb"}],
        },
        "list_functions": {"ok": True, "result": {"functions": [{"name": "sub_401000", "address": "0x401000"}],
                                                  "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False}},
    })

    rc = bn.cli.main(["function", "list"])
    assert rc == 0
    assert [call["op"] for call in calls] == ["list_targets", "list_functions"]
    assert calls[1]["params"] == {"limit": 100, "offset": 0}  # #824: offset sent even at 0
    assert calls[1]["target"] == "123:1:7"  # implicit resolution pins the target_id (#690 R3)
    output = capsys.readouterr().out
    assert output == "0x401000  sub_401000\n"
    assert '"name"' not in output


def test_function_list_returns_full_result_set(fake_transport, capsys):
    calls = fake_transport({"list_functions": {
        "ok": True,
        "result": {"kind": "functions",
                   "items": [{"name": f"sub_{index:06x}", "address": hex(index)} for index in range(150)],
                   "total": 150, "offset": 0, "limit": 200, "returned": 150, "has_more": False},
    }})

    rc = bn.cli.main(["function", "list", "--target", "active", "--format", "json", "--limit", "200"])

    assert rc == 0
    assert calls[-1]["op"] == "list_functions"
    assert calls[-1]["params"] == {"limit": 200, "offset": 0}  # #824: offset sent even at 0
    stdout, stderr = capsys.readouterr()
    payload = json.loads(stdout)
    assert len(payload["items"]) == 150
    assert payload["total"] == 150 and payload["has_more"] is False
    assert stderr == ""


def test_function_list_warns_when_output_auto_spills(fake_transport, monkeypatch, capsys):
    captured = {}

    fake_transport({"list_functions": {
        "ok": True,
        "result": {"functions": [
            {"name": "sub_401000", "address": "0x401000"},
            {"name": "sub_402000", "address": "0x402000"},
        ], "total": 2, "offset": 0, "limit": 100, "returned": 2, "has_more": False},
    }})

    def fake_write_output_result(value, *, fmt, out_path, stem, **kwargs):
        captured["value"] = value
        captured["fmt"] = fmt
        captured["out_path"] = out_path
        captured["stem"] = stem
        return types.SimpleNamespace(
            rendered=(
                "ok: true\n"
                "spilled: true\n"
                "path: /tmp/functions.txt\n"
                "format: text\n"
                "bytes: 1234\n"
                "tokens: 23456\n"
                "tokenizer: estimate\n"
                "sha256: deadbeef\n"
                "summary: kind=string chars=42\n"
            ),
            spilled=True,
            artifact={
                "artifact_path": "/tmp/functions.txt",
                "bytes": 1234,
                "format": "text",
                "sha256": "deadbeef",
                "spilled": True,
                "summary": {"kind": "string", "chars": 42},
                "tokenizer": "estimate",
                "tokens": 23456,
            },
        )

    monkeypatch.setattr(bn.cli, "write_output_result", fake_write_output_result)

    rc = bn.cli.main(["function", "list", "--target", "active"])

    assert rc == 0
    stdout, stderr = capsys.readouterr()
    assert stdout.startswith("ok: true\nspilled: true\npath: /tmp/functions.txt\n")
    assert captured["value"] == "0x401000  sub_401000\n0x402000  sub_402000"
    assert stderr == (
        "warning: function list output spilled to /tmp/functions.txt; "
        "rerun with --limit/--offset to page through the results\n"
    )


def test_decompile_spill_warning_suggests_line_slicing(fake_transport, monkeypatch, capsys):
    fake_transport({"decompile": {"ok": True, "result": {"text": "long decompiled text"}}})

    def fake_write_output_result(value, *, fmt, out_path, stem, **kwargs):
        assert stem == "decompile"
        return _spill_artifact_namespace("/tmp/decompile.txt")

    monkeypatch.setattr(bn.cli, "write_output_result", fake_write_output_result)

    rc = bn.cli.main(["decompile", "sub_401000", "--target", "active"])

    assert rc == 0
    _, stderr = capsys.readouterr()
    assert stderr == (
        "warning: decompile output spilled to /tmp/decompile.txt; "
        "rerun with --lines START:END to fetch a slice instead\n"
    )


def test_decompile_json_spill_warning_does_not_suggest_lines(fake_transport, monkeypatch, capsys):
    # --lines is a text-only flag; when decompile --format json spills, the hint
    # must NOT tell JSON consumers to rerun with --lines (a dead end) -- it
    # should point at --out / the artifact instead (#120).
    fake_transport({"decompile": {"ok": True, "result": {"text": "long decompiled text"}}})

    def fake_write_output_result(value, *, fmt, out_path, stem, **kwargs):
        assert stem == "decompile"
        return _spill_artifact_namespace("/tmp/decompile.json")

    monkeypatch.setattr(bn.cli, "write_output_result", fake_write_output_result)

    rc = bn.cli.main(["decompile", "sub_401000", "--target", "active", "--format", "json"])

    assert rc == 0
    _, stderr = capsys.readouterr()
    assert "--lines" not in stderr
    assert "--out" in stderr


def test_decompile_text_notes_mid_function_resolution(fake_transport, capsys):
    # #193 Part 4: a mid-function address resolves to its container. Text output
    # must say so -- otherwise it looks like decompile silently answered for a
    # different function than the address the agent named.
    fake_transport({"decompile": {"ok": True, "result": {
        "text": "int parse_packet(void* arg1)\n{\n    ...\n}",
        "function": {"name": "parse_packet", "address": "0x401000"},
        "resolved_from": {"requested_address": "0x401010", "offset": "+0x10"},
    }}})

    rc = bn.cli.main(["decompile", "0x401010", "--target", "active"])

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "0x401010 is inside parse_packet @ 0x401000 (+0x10)" in out
    assert "int parse_packet(void* arg1)" in out  # body still rendered below the note


def test_decompile_text_notes_decimal_mid_function_resolution_end_to_end(monkeypatch, capsys):
    # #626 review round 2 (Finding 1): the bridge-side bug was that a DECIMAL
    # interior address resolved to its container but DROPPED resolved_from. This
    # drives the CLI end-to-end through the REAL bridge dispatch (not a stubbed
    # transport), so the decimal request genuinely exercises _containment_meta:
    # text mode must show the resolution note for `decompile 4198416` -- and,
    # since the payload also records `input_format: decimal`, name that spelling
    # instead of leaving text and JSON disagreeing about what was requested.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fn = _FakeFunction(0x401000, "parse_packet")
    fn.basic_blocks = [_FakeBasicBlock(0x401000, 0x401040)]
    bv = _FakeBV(functions=[fn])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False, **kwargs):
        result = instance._dispatch_on_main(op, params or {}, target)
        return {"ok": True, "result": result}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    assert 4198416 == 0x401010
    rc = bn.cli.main(["decompile", "4198416", "--target", "active"])

    assert rc == 0
    out, _ = capsys.readouterr()
    # requested_address is normalized to hex in the disclosure even though the
    # user typed the decimal spelling, and the decimal spelling itself is named.
    assert "is inside parse_packet @ 0x401000 (+0x10)" in out
    assert "0x401010 (decimal input)" in out


def test_decompile_text_has_no_note_for_exact_start(fake_transport, capsys):
    fake_transport({"decompile": {"ok": True, "result": {
        "text": "int parse_packet(void* arg1)\n{\n    ...\n}",
        "function": {"name": "parse_packet", "address": "0x401000"},
    }}})

    rc = bn.cli.main(["decompile", "0x401000", "--target", "active"])

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "is inside" not in out


def test_function_info_text_notes_mid_function_resolution(fake_transport, capsys):
    fake_transport({"function_info": {"ok": True, "result": {
        "function": {"name": "parse_packet", "address": "0x401000"},
        "prototype": "int parse_packet(void* arg1)",
        "resolved_from": {"requested_address": "0x401010", "offset": "+0x10"},
    }}})

    rc = bn.cli.main(["function", "info", "0x401010", "--target", "active"])

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "0x401010 is inside parse_packet @ 0x401000 (+0x10)" in out
    assert "parse_packet @ 0x401000" in out  # the normal info header still renders


def test_proto_get_text_notes_mid_function_resolution(fake_transport, capsys):
    # proto get is a strict subset of function info, so it tolerates an interior
    # address too -- and text mode flags the resolution like the other reads.
    fake_transport({"get_prototype": {"ok": True, "result": {
        "function": {"name": "parse_packet", "address": "0x401000"},
        "prototype": "int64_t (void* arg1)",
        "resolved_from": {"requested_address": "0x401010", "offset": "+0x10"},
    }}})

    rc = bn.cli.main(["proto", "get", "0x401010", "--target", "active"])

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "0x401010 is inside parse_packet @ 0x401000 (+0x10)" in out
    assert "parse_packet(void* arg1)" in out  # name spliced into the anonymous proto


def test_local_list_text_notes_mid_function_resolution(fake_transport, capsys):
    fake_transport({"list_locals": {"ok": True, "result": {
        "function": {"name": "parse_packet", "address": "0x401000"},
        "locals": [],
        "resolved_from": {"requested_address": "0x401010", "offset": "+0x10"},
    }}})

    rc = bn.cli.main(["local", "list", "0x401010", "--target", "active"])

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "0x401010 is inside parse_packet @ 0x401000 (+0x10)" in out


@pytest.mark.parametrize("flags,op", [(["Sc"], "list_locals"), (["--frame", "--query", "Sc"], "list_frame")])
def test_local_list_query_exports_matching_rows(fake_transport, tmp_path, flags, op):
    row = {"name": "score", "names": ["score"], "storage": -8}
    calls = fake_transport({op: {"ok": True, "result": {
        "items": [row], "query": "Sc", "total": 1, "offset": 0, "limit": None,
        "returned": 1, "has_more": False, "slot_count": 4, "variable_count": 5,
    }}})
    output = tmp_path / "matches.json"
    assert bn.cli.main(["local", "list", "update", *flags, "-t", "active",
                        "--format", "json", "--out", str(output)]) == 0
    assert calls[-1]["params"] == {"identifier": "update", "query": "Sc", "offset": 0, "limit": None}
    assert "score" in output.read_text()


def test_local_list_query_refuses_unfiltered_bridge_page(fake_transport, capsys):
    fake_transport({"list_locals": {"ok": True, "result": {
        "items": [{"name": "unrelated"}], "total": 1, "offset": 0, "limit": 100,
        "returned": 1, "has_more": False,
    }}})
    assert bn.cli.main(["local", "list", "update", "--query", "score", "-t", "active"]) == 2
    out, err = capsys.readouterr()
    assert "unrelated" not in out and "restart the bridge" in err


def test_local_list_frame_renders_one_row_per_slot_with_markers(fake_transport, capsys):
    def slot(storage, kind, names, type_, nxt, to_canary):
        return {"storage": storage, "kind": kind, "names": names, "types": [type_],
                "distance_to_next_slot": nxt, "to_canary": to_canary, "variables": []}

    calls = fake_transport({"list_frame": {"ok": True, "result": {
        "function": {"name": "format_report", "address": "0x40c3a0"},
        "kind": "frame",
        "items": [
            slot(-160, "local", ["var_a0", "var_a0_1"], "uint16_t", 8, 120),
            slot(-112, "saved_register", ["__saved_fp"], "int64_t", 24, 72),
            slot(-88, "local", ["var_58"], "int64_t", 8, 48),
            slot(-40, "canary", ["var_28"], "int64_t", 40, None),
        ],
        "slot_count": 4,
        "variable_count": 5,
        "canary_storage": -40,
    }}})

    rc = bn.cli.main(["local", "list", "--frame", "format_report", "--target", "active"])

    assert rc == 0
    assert [call["op"] for call in calls] == ["list_frame"]
    out, _ = capsys.readouterr()
    assert "(4 stack slots, 5 variables; canary at -40 (-0x28))" in out
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.startswith("  -")}
    assert rows["-160"][-2:] == ["var_a0,", "var_a0_1"]
    assert rows["-88"][2:4] == ["8", "48"]
    assert "saved_register" in rows["-112"] and "canary" in rows["-40"]
    assert rows["-40"][3] == "-"


def test_disasm_mid_function_address_notes_where_the_listing_starts(fake_transport, capsys):
    # #371.3: an agent inspecting a call site passes the xref address; the
    # listing starts at that instruction and the note says so.
    fake_transport({"disasm": {"ok": True, "result": {
        "function": {"name": "parse_packet", "address": "0x401000"},
        "text": "0x401010  call sub_callee",
        "resolved_from": {"requested_address": "0x401010", "offset": "+0x10"},
        "from_address": "0x401010",
        "line_range": {"start": 5, "end": 5},
        "total_lines": 9,
    }}})

    rc = bn.cli.main(["disasm", "0x401010", "--target", "active", "--count", "1"])

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "0x401010 is inside parse_packet @ 0x401000 (+0x10); listing from 0x401010" in out
    assert "--linear" not in out
    assert "call sub_callee" in out


def test_disasm_mid_function_address_without_slice_no_linear_steer(fake_transport, capsys):
    # Without a slice the whole function renders; the prologue-vs-address trap
    # does not apply, so do not nag about --linear.
    fake_transport({"disasm": {"ok": True, "result": {
        "function": {"name": "parse_packet", "address": "0x401000"},
        "text": "0x401000  push rbp\n0x401010  call sub_callee",
        "resolved_from": {"requested_address": "0x401010", "offset": "+0x10"},
    }}})

    rc = bn.cli.main(["disasm", "0x401010", "--target", "active"])

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "is inside parse_packet" in out
    assert "--linear" not in out


def test_disasm_count_exact_start_no_linear_steer(fake_transport, capsys):
    # An exact function-start address has no resolved_from, so a sliced disasm
    # there is exactly what was asked for -- no steering note.
    fake_transport({"disasm": {"ok": True, "result": {
        "function": {"name": "parse_packet", "address": "0x401000"},
        "text": "0x401000  push rbp\n0x401001  mov rbp, rsp",
    }}})

    rc = bn.cli.main(["disasm", "0x401000", "--target", "active", "--count", "1"])

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "--linear" not in out


def _disasm_row(identifier: str, text: str = "0x401000  ret", **metadata) -> dict:
    return {"identifier": identifier, "ok": True, "disassembly": {"text": text, **metadata}}


def _disasm_batch(*rows: dict) -> dict:
    return {"kind": "disasm_batch", "target_id": "1:1:1", "functions": list(rows),
            "requested": len(rows), "resolved": sum(row["ok"] for row in rows)}


def test_disasm_batch_preserves_order_duplicates_notes_and_failures(fake_transport, capsys):
    inside = _disasm_row(
        "0x401010", "0x401010  nop",
        function={"name": "parse", "address": "0x401000"},
        resolved_from={"requested_address": "0x401010", "offset": "+0x10"},
        from_address="0x401010", line_range={"start": 5, "end": 5}, total_lines=5,
        continues_into={"from": "0x401010", "note": "falls through into finish"},
    )
    result = _disasm_batch(
        inside, {"identifier": "missing", "ok": False, "error": "Function not found: missing"},
        {"identifier": "long", "ok": False,
         "error": "Over 200 lines; use `bn disasm long --lines 1:200`"}, inside,
    )
    calls = fake_transport({"disasm_batch": {"ok": True, "result": result}})
    ids = ["0x401010", "missing", "long", "0x401010"]
    assert bn.cli.main(["-i", "demo", "-t", "app", "disasm", *ids]) == 2
    assert [call["op"] for call in calls] == ["disasm_batch"]
    assert calls[0]["target"] == "app" and calls[0]["instance_id"] == "demo"
    assert calls[0]["params"] == {"identifiers": ids}
    out = capsys.readouterr().out
    assert out.count("0x401010 is inside parse @ 0x401000 (+0x10); listing from 0x401010") == 2
    assert out.count("// lines 5-5 of 5\n0x401010  nop\n// falls through into finish") == 2
    assert out.index("0x401010  nop") < out.index("error: Function not found: missing") \
        < out.index("`bn -i demo -t app disasm long --lines 1:200`") < out.rindex("0x401010  nop")
    assert out.rstrip().endswith("2 of 4 resolved")


@pytest.mark.parametrize("size", [1, 2, 8])
def test_disasm_json_keeps_single_shape_and_accepts_batch_bounds(fake_transport, capsys, size):
    ids = [f"fn{i}" for i in range(size)]
    rows = [_disasm_row(name, f"{hex(0x401000 + i)}  ret") for i, name in enumerate(ids)]
    if size == 1:
        op, params, result = "disasm", {"identifier": ids[0]}, rows[0]["disassembly"]
    else:
        op, params, result = "disasm_batch", {"identifiers": ids}, _disasm_batch(*rows)
    calls = fake_transport({op: {"ok": True, "result": result}})
    assert bn.cli.main(["disasm", *ids, "-t", "app", "--format", "json"]) == 0
    assert [call["params"] for call in calls] == [params]
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize("extra", [
    ["--linear"], ["--linear", "4"], ["--mode", "arm"], ["--snap-to-instruction"],
    ["--count", "2"], ["--limit", "2"], ["--lines", "1:2", "--lines", "5"],
])
def test_disasm_batch_refuses_single_only_options_before_target_lookup(fake_transport, capsys, extra):
    calls = fake_transport()
    assert bn.cli.main(["disasm", "parse", "finish", *extra]) == 2
    assert not calls
    assert extra[0] in capsys.readouterr().err


def test_disasm_batch_counts_duplicate_ids_toward_limit(fake_transport, capsys):
    calls = fake_transport()
    assert bn.cli.main(["disasm", *(["parse"] * 9), "--format", "json"]) == 2
    assert not calls
    assert "at most 8" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("change", [
    {"functions": None}, {"functions": []}, {"functions": [_disasm_row("a")]},
    {"functions": [_disasm_row("b"), _disasm_row("a")]},
    {"functions": [_disasm_row("a"), {**_disasm_row("b"), "ok": "false"}]},
    {"functions": [_disasm_row("a"), {"identifier": "b", "ok": True}]},
    {"functions": [_disasm_row("a"), _disasm_row("b", text=None)]},
    {"requested": 1}, {"resolved": 1},
])
def test_disasm_batch_rejects_incomplete_or_malformed_reply(fake_transport, capsys, change):
    result = {**_disasm_batch(_disasm_row("a"), _disasm_row("b")), **change}
    fake_transport({"disasm_batch": {"ok": True, "result": result}})
    assert bn.cli.main(["disasm", "a", "b", "-t", "app", "--format", "json"]) == 2
    error = json.loads(capsys.readouterr().out)
    assert error["ok"] is False and "Malformed disasm_batch" in error["error"]


def test_disasm_batch_target_refusal_replays_all_identifiers(monkeypatch, capsys):
    from bn.target_hint import format_multi_target_hint
    from shlex import split

    targets = [{"selector": "app", "target_id": "1:1:1", "view_id": "1"},
               {"selector": "lib", "target_id": "1:2:2", "view_id": "2"}]
    calls = []

    def refuse(op, *, target, **kwargs):
        calls.append((op, target))
        raise bn.cli.BridgeError(format_multi_target_hint("Unknown target.", targets))

    monkeypatch.setattr(bn.cli, "send_request", refuse)
    ids = ["entry one", "-other"]
    assert bn.cli.main(["disasm", "-t", "missing", "--", *ids]) == 2
    out, err = capsys.readouterr()
    assert not out and calls == [("disasm_batch", "missing")]
    commands = [split(line, comments=True) for line in err.splitlines() if line.startswith("  bn ")]
    assert len(commands) == 2
    for command, target in zip(commands, ("app", "lib"), strict=True):
        parsed = bn.cli.build_parser().parse_args(command[1:])
        assert parsed.target == target and parsed.identifier == ids


@pytest.mark.parametrize("destination", ["stdout", "out", "spill"])
def test_disasm_batch_ndjson_keeps_mixed_rows_and_status(
        fake_transport, tmp_session, monkeypatch, capsys, destination):
    result = _disasm_batch(_disasm_row("a"), {"identifier": "b", "ok": False, "error": "missing"})
    fake_transport({"disasm_batch": {"ok": True, "result": result}})
    argv = ["disasm", "a", "b", "-t", "app", "--format", "ndjson"]
    if destination == "out":
        argv.extend(["--out", str(tmp_session / "listings.ndjson")])
    elif destination == "spill":
        monkeypatch.setenv("BN_SPILL_TOKENS", "1")
    assert bn.cli.main(argv) == 2
    out, err = capsys.readouterr()
    if destination != "stdout":
        envelope = json.loads(out)
        assert envelope["result_ok"] is False
        if destination == "spill":
            assert "--out" in envelope["rerun"] and "--count" not in err
        out = (tmp_session / envelope["artifact_path"]).read_text()
    assert [json.loads(line) for line in out.splitlines()] == [
        *result["functions"], {"_meta": True, "kind": "disasm_batch", "target_id": "1:1:1",
                               "requested": 2, "resolved": 1}]


def test_disasm_batch_estimate_measures_the_batch_not_a_single_window(fake_transport, capsys):
    result = _disasm_batch(_disasm_row("a"), _disasm_row("b"))
    fake_transport({"disasm_batch": {"ok": True, "result": result}})
    argv = ["disasm", "a", "b", "-t", "app", "--format", "json"]
    assert bn.cli.main(argv) == 0
    size = len(capsys.readouterr().out.encode())
    assert bn.cli.main([*argv, "--estimate-output"]) == 0
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["estimated"] is True and estimate["bytes"] == size
    assert "--out" in estimate["rerun"] and "functions" not in estimate


# #626 review (Finding 2): the function-scoped reads that gained
# mid-function-address tolerance (structured-il, dataflow defuse/callgraph/values)
# must surface `resolved_from` in TEXT mode exactly like the
# original six reads (decompile/il/...). Otherwise an agent that named a sink
# address mid-callee silently gets a listing for a function whose start differs
# from what it asked, which reads like the wrong answer.
_MIDFN_TEXT_OPS = [
    (
        "structured_il",
        ["function", "structured-il", "0x401010", "--target", "active"],
        {
            "function": {"name": "parse_packet", "address": "0x401000"},
            "view": "mlil", "ssa": True,
            "instructions": [
                {"il_index": 0, "address": "0x401010", "op": "MLIL_SET_VAR", "text": "x = 1"},
            ],
        },
    ),
    (
        "defuse",
        ["dataflow", "defuse", "0x401010", "--var", "x", "--target", "active"],
        {
            "function": {"name": "parse_packet", "address": "0x401000"},
            "variable": {"name": "x", "type": "int32_t"},
            "uses": [],
        },
    ),
    (
        "resolved_calls",
        ["dataflow", "callgraph", "0x401010", "--target", "active"],
        {
            "function": {"name": "parse_packet", "address": "0x401000"},
            "callees": [], "callers": [],
        },
    ),
    (
        "possible_values",
        ["dataflow", "values", "0x401010", "--at", "0x401010", "--target", "active"],
        {
            "function": {"name": "parse_packet", "address": "0x401000"},
            "at": "0x401010", "expression": "x",
            "possible_values": {"type": "ConstantValue", "value": 1, "raw": "<const 0x1>"},
        },
    ),
]


@pytest.mark.parametrize("op,argv,result", _MIDFN_TEXT_OPS,
                         ids=[o[0] for o in _MIDFN_TEXT_OPS])
def test_midfn_read_text_notes_resolution(fake_transport, capsys, op, argv, result):
    payload = dict(result)
    payload["resolved_from"] = {"requested_address": "0x401010", "offset": "+0x10"}
    fake_transport({op: {"ok": True, "result": payload}})

    rc = bn.cli.main(argv)

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "0x401010 is inside parse_packet @ 0x401000 (+0x10)" in out


@pytest.mark.parametrize("op,argv,result", _MIDFN_TEXT_OPS,
                         ids=[o[0] for o in _MIDFN_TEXT_OPS])
def test_midfn_read_text_no_note_for_exact_start(fake_transport, capsys, op, argv, result):
    # No resolved_from (exact start / name) -> no note.
    fake_transport({op: {"ok": True, "result": dict(result)}})

    rc = bn.cli.main(argv)

    assert rc == 0
    out, _ = capsys.readouterr()
    assert "is inside" not in out


def test_function_list_forwards_address_filters(fake_transport, capsys):
    calls = fake_transport({"list_functions": {"ok": True, "result": []}})

    rc = bn.cli.main(
        [
            "function",
            "list",
            "--target",
            "active",
            "--min-address",
            "0x401000",
            "--max-address",
            "0x402000",
        ]
    )

    assert rc == 0
    assert calls[-1]["op"] == "list_functions"
    assert calls[-1]["params"]["min_address"] == "0x401000"
    assert calls[-1]["params"]["max_address"] == "0x402000"
    assert capsys.readouterr().out == "(none)\n"  # #824: one empty-result vocabulary


def test_function_search_can_request_regex_matching(fake_transport, capsys):
    calls = fake_transport({"search_functions": {"ok": True, "result": {"functions": [{"name": "load_attachment", "address": "0x401000"}],
                                                                        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False}}})

    rc = bn.cli.main(["function", "search", "--target", "active", "--regex", "attach|detach"])

    assert rc == 0
    assert calls[-1]["op"] == "search_functions"
    assert calls[-1]["params"]["query"] == "attach|detach"
    assert calls[-1]["params"]["regex"] is True
    assert calls[-1]["params"]["offset"] == 0  # #824: was omitted entirely at 0
    assert calls[-1]["params"]["limit"] == 100
    assert capsys.readouterr().out == "0x401000  load_attachment\n"


def test_function_search_accepts_query_flag_alias(fake_transport, capsys):
    # #410: --query is an alias for the positional query (strings/types muscle memory).
    calls = fake_transport({"search_functions": {"ok": True, "result": {
        "functions": [{"name": "parse_hdr", "address": "0x401000"}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False}}})
    rc = bn.cli.main(["function", "search", "--target", "active", "--query", "parse"])
    assert rc == 0
    assert calls[-1]["params"]["query"] == "parse"


def test_function_search_rejects_conflicting_query(capsys):
    # both positional and --query, different values -> a clear error, not a silent pick.
    rc = bn.cli.main(["function", "search", "--target", "active", "foo", "--query", "bar"])
    assert rc == 2
    assert "given twice" in capsys.readouterr().err


def test_xrefs_any_splits_comma_separated_symbols(fake_transport):
    # #410: `--any a,b,c` probes three symbols, not one bogus "a,b,c".
    calls = fake_transport({"xrefs_any": {"ok": True, "result": {"kind": "xrefs_any", "items": []}}})
    rc = bn.cli.main(["xrefs", "--target", "active", "--any", "read, recv", "memcpy"])
    assert rc == 0
    assert calls[-1]["params"]["symbols"] == ["read", "recv", "memcpy"]


def test_function_commands_accept_paging_flags():
    parser = bn.cli.build_parser()

    args = parser.parse_args(["function", "list", "--limit", "10"])
    assert args.limit == 10
    assert args.offset == 0

    args = parser.parse_args(["function", "search", "--offset", "10", "--limit", "50", "attach"])
    assert args.offset == 10
    assert args.limit == 50
    assert args.query == "attach"


def test_callsites_both_scope_flags_still_rejected():
    parser = bn.cli.build_parser()

    # Passing both scope flags is still a mutex violation handled by argparse.
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "callsites",
                "crt_rand",
                "--within",
                "bonus_pick_random_type",
                "--within-file",
                "functions.txt",
            ]
        )


def test_callsites_missing_scope_routes_all_callers(fake_transport):
    calls = fake_transport(
        {
            "callsites": {
                "ok": True,
                "result": {
                    "kind": "callsites",
                    "items": [],
                    "total": 0,
                    "offset": 0,
                    "limit": None,
                    "returned": 0,
                    "has_more": False,
                },
            }
        }
    )

    rc = bn.cli.main(["callsites", "crt_rand", "--target", "active"])

    assert rc == 0
    assert calls[-1]["params"]["within_identifiers"] == []


def test_function_info_uses_active_target_and_text_renderer(fake_transport, capsys):
    calls = fake_transport({"function_info": {
        "ok": True,
        "result": {
            "function": {"name": "sub_401000", "address": "0x401000"},
            "prototype": "int32_t sub_401000(int32_t arg1)",
            "return_type": "int32_t",
            "calling_convention": "__cdecl",
            "size": 24,
            "code_ref_count": 1, "data_ref_count": 2,
            "stub_callers_via": ["0x400900"],
            "parameters": [{"name": "arg1", "type": "int32_t", "storage": 0, "is_parameter": True, "local_id": "0x401000:param:stack:0:0:1"}],
            "locals": [{"name": "var_4", "type": "int32_t", "storage": -4, "is_parameter": False, "local_id": "0x401000:local:stack:-4:1:2"}],
        },
    }})

    rc = bn.cli.main(["function", "info", "--format", "text", "--target", "active", "sub_401000"])

    assert rc == 0
    assert calls[-1]["op"] == "function_info"
    assert calls[-1]["target"] == "active"
    output = capsys.readouterr().out
    assert "sub_401000 @ 0x401000" in output
    assert "calling convention: __cdecl" in output
    assert "size: 24" in output
    assert "xrefs: 1 code, 2 data (via PLT stub 0x400900)" in output
    assert "locals: 1 variables" in output
    # compact mode should NOT show full parameter/local details
    assert "id=0x401000:param:stack:0:0:1" not in output


def test_xrefs_field_routes_to_field_xrefs(fake_transport, capsys):
    calls = fake_transport({"field_xrefs": {
        "ok": True,
        "result": {
            "field": {
                "type_name": "TrackRowCell",
                "field_name": "tile_type",
                "offset": 8,
                "field_type": "uint32_t",
            },
            "code_refs": [{"address": "0x401000", "function": "sub_401000", "incoming_type": "TrackRowCell*", "disasm": "mov eax, [ecx+8]"}],
            "data_refs": [],
        },
    }})

    rc = bn.cli.main(["xrefs", "--field", "TrackRowCell.tile_type", "--format", "text", "--target", "active"])

    assert rc == 0
    assert calls[-1]["op"] == "field_xrefs"
    assert calls[-1]["params"]["field"] == "TrackRowCell.tile_type"
    assert calls[-1]["target"] == "active"
    output = capsys.readouterr().out
    assert "TrackRowCell.tile_type" in output
    assert "code refs:" in output


def test_function_list_text_warns_when_quick_loaded(fake_transport, capsys):
    # #437: a quick-loaded (partial) function listing/count is prefixed with a
    # warning in text mode so the number isn't trusted as the whole binary.
    fake_transport({"list_functions": {"ok": True, "result": {
        "kind": "functions",
        "items": [{"name": "sub_401000", "address": "0x401000"}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
        "analysis_state": "quick", "partial": True,
    }}})
    rc = bn.cli.main(["function", "list", "--target", "active"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "WARNING: target is quick-loaded" in out
    assert "bn refresh" in out


def test_function_count_text_warns_when_quick_loaded(fake_transport, capsys):
    fake_transport({"list_functions": {"ok": True, "result": {
        "kind": "functions", "count": 5, "total": 5,
        "analysis_state": "quick", "partial": True,
    }}})
    rc = bn.cli.main(["function", "list", "--count", "--target", "active"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.startswith("WARNING: target is quick-loaded")
    assert "Total functions: 5" in out


def test_raw_only_database_reads_stay_partial_after_refresh(monkeypatch, tmp_path, capsys):
    """#1150: a zero from a failed restore isn't evidence the binary has no code."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    database = tmp_path / "sample.bndb"
    database.touch()
    raw = _FakeBV()
    raw.view_type = "Raw"
    raw.file = types.SimpleNamespace(filename=str(database), session_id="1", existing_views=["Raw"])
    bridge.bn.load = lambda path, update_analysis=False: raw

    def send(op, *, params=None, target=None, **kwargs):
        return {"ok": True, "result": instance._dispatch_on_main(op, params or {}, target)}

    monkeypatch.setattr(bn.cli, "send_request", send)
    loaded = instance._load_binary(str(database), quick=True)
    assert loaded["analysis_state"] == loaded["target"]["analysis_state"] == "unanalyzed"
    assert not any("analyzed database" in note for note in loaded["notes"])
    assert instance._list_functions("active", count_only=True)["partial"] is True
    assert instance._refresh("active")["target"]["analysis_state"] == "unanalyzed"

    for command, label in (
        (["function", "list"], "Total functions"),
        (["function", "search", "parse"], "Matching functions"),
        (["types"], "Total types"),
    ):
        for count in ([], ["--count"]):
            args = [*command, *count, "--target", "active"]
            assert bn.cli.main([*args, "--format", "json"]) == 0
            result = json.loads(capsys.readouterr().out)
            assert result["analysis_state"] == "unanalyzed"
            assert result["partial"] is True and result["total"] == 0
            if count:
                assert result["count"] == 0
            else:
                assert result["items"] == []

            assert bn.cli.main(args) == 0
            text = capsys.readouterr().out
            assert text.startswith("WARNING: target is unanalyzed")
            assert "partial" in text and "raw container" in text
            assert "quick" not in text and "bn refresh" not in text
            if count:
                assert f"{label}: 0" in text

    # An individual function can be present before a refresh clears the marker.
    raw.functions.append(_FakeFunction(0x401000, "parse"))
    assert bn.cli.main(["decompile", "parse", "--target", "active"]) == 0
    assert "target is unanalyzed; decompile is partial" in capsys.readouterr().out
    assert instance._refresh("active")["target"]["analysis_state"] == "full"
    recovered = instance._list_functions("active", count_only=True)
    assert recovered["count"] == 1 and recovered["partial"] is False


def test_function_list_text_no_warning_when_full(fake_transport, capsys):
    fake_transport({"list_functions": {"ok": True, "result": {
        "kind": "functions",
        "items": [{"name": "sub_401000", "address": "0x401000"}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
        "analysis_state": "full", "partial": False,
    }}})
    rc = bn.cli.main(["function", "list", "--target", "active"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "WARNING" not in out


def test_xrefs_text_pipe_truncation_note(fake_transport, monkeypatch, capsys):
    # #439: a high-ref symbol truncates the text body to the default 100-group
    # display cap, producing output too small to spill -- so no pipe note fired and
    # a piped grep/wc/jq silently undercounts. When stdout is a pipe and the body is
    # display-truncated, an explicit stderr note must fire.
    items = [
        {"address": hex(0x500000 + i * 4), "function": f"sub_{i:04x}", "kind": "code",
         "caller_function": {"address": hex(0x400000 + i * 0x100), "name": f"sub_{i:04x}"}}
        for i in range(150)
    ]
    fake_transport({"xrefs": {"ok": True, "result": {
        "address": "0x401000",
        "code_ref_count": 150, "data_ref_count": 0,
        "items": items,
        "total": 150, "offset": 0, "limit": None, "returned": 150, "has_more": False,
    }}})
    monkeypatch.setattr(bn.cli, "_stdout_is_pipe", lambda: True)

    rc = bn.cli.main(["xrefs", "--format", "text", "--target", "active", "log_printf"])

    assert rc == 0
    stdout, stderr = capsys.readouterr()
    # Header total stays honest and first; body is display-capped at 100 groups.
    assert stdout.splitlines()[0] == "xrefs to 0x401000 (150 code, 0 data)"
    assert "... 50 more functions" in stdout
    # The fix: explicit truncation note on stderr naming the pipe + the true totals.
    assert "note:" in stderr and "pipe" in stderr
    assert "truncat" in stderr.lower()
    assert "150" in stderr  # true total refs disclosed
    assert "--out" in stderr


def test_xrefs_text_no_truncation_note_when_under_cap(fake_transport, monkeypatch, capsys):
    # A small result must NOT emit the truncation note even when piped.
    items = [
        {"address": hex(0x500000 + i * 4), "function": f"sub_{i:04x}", "kind": "code",
         "caller_function": {"address": hex(0x400000 + i * 0x100), "name": f"sub_{i:04x}"}}
        for i in range(5)
    ]
    fake_transport({"xrefs": {"ok": True, "result": {
        "address": "0x401000", "code_ref_count": 5, "data_ref_count": 0,
        "items": items, "total": 5, "offset": 0, "limit": None, "returned": 5, "has_more": False,
    }}})
    monkeypatch.setattr(bn.cli, "_stdout_is_pipe", lambda: True)

    rc = bn.cli.main(["xrefs", "--format", "text", "--target", "active", "f"])
    assert rc == 0
    _, stderr = capsys.readouterr()
    assert "truncat" not in stderr.lower()


def test_xrefs_text_pipe_note_states_an_unreadable_bucket_instead_of_zero_hidden(
        fake_transport, monkeypatch, capsys):
    """The pipe note and the body renderer consume the SAME raw payload, and the
    note had no disclosure boundary on the stack: `_record_skew` is a documented
    no-op without one, so a skewed ref bucket coerced to `[]`, counted zero
    caller groups, and the note reported "nothing was truncated" at the same
    moment stdout carried `! malformed code_refs, data_refs fields`. One output,
    two answers -- and the silent half is the one a piped grep/wc/jq reads."""
    fake_transport({"xrefs": {"ok": True, "result": {
        "address": "0x401000", "code_ref_count": 150, "data_ref_count": 3,
        "code_refs": "bad", "data_refs": "bad",
    }}})
    monkeypatch.setattr(bn.cli, "_stdout_is_pipe", lambda: True)

    rc = bn.cli.main(["xrefs", "--format", "text", "--target", "active", "log_printf"])

    assert rc == 0
    stdout, stderr = capsys.readouterr()
    # The body half already disclosed it ...
    assert "malformed code_refs, data_refs fields" in stdout, stdout
    # ... and the stderr half now states the same third answer.
    assert "unreadable" in stderr, stderr
    assert "code_refs" in stderr and "data_refs" in stderr, stderr


def test_xrefs_text_format_renders_summary(fake_transport, capsys):
    fake_transport({"xrefs": {
        "ok": True,
        "result": {
            "address": "0x401000",
            "code_refs": [
                {
                    "address": "0x402000",
                    "function": "sub_402000",
                    "caller_function": {"address": "0x401f00", "name": "sub_402000"},
                }
            ],
            "data_refs": [
                {
                    "address": "0x403000",
                    "function": "sub_403000",
                    "caller_function": {"address": "0x402f00", "name": "sub_403000"},
                }
            ],
        },
    }})

    rc = bn.cli.main(["xrefs", "--format", "text", "--target", "active", "sub_401000"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "xrefs to 0x401000" in output
    assert "code refs: 1 site across 1 function" in output
    assert "0x401f00  sub_402000  (1 site: 0x402000)" in output
    assert "data refs: 1 site across 1 function" in output
    assert "0x402f00  sub_403000  (1 site: 0x403000)" in output


def test_render_xrefs_text_from_items_when_arrays_dropped():
    # #184: the xrefs op no longer ships the full code_refs/data_refs arrays, so
    # the text renderer reconstructs the grouped view from `items` (split by kind)
    # and the full-set summary counts. Output must match the dual-array rendering.
    from bn import formatters
    value = {
        "address": "0x401000",
        "code_ref_count": 1,
        "data_ref_count": 1,
        "caller_function_count": 1,
        "items": [
            {"address": "0x402000", "function": "sub_402000", "kind": "code",
             "caller_function": {"address": "0x401f00", "name": "sub_402000"}},
            {"address": "0x403000", "function": "sub_403000", "kind": "data",
             "caller_function": {"address": "0x402f00", "name": "sub_403000"}},
        ],
        "total": 2, "offset": 0, "limit": None, "returned": 2, "has_more": False,
    }
    out = formatters._render_xrefs_text(value)
    assert "xrefs to 0x401000 (1 code, 1 data)" in out
    assert "code refs: 1 site across 1 function" in out
    assert "0x401f00  sub_402000  (1 site: 0x402000)" in out
    assert "data refs: 1 site across 1 function" in out
    assert "0x402f00  sub_403000  (1 site: 0x403000)" in out


def test_render_callsites_text_footer_when_paged():
    # #454: a truncated high-fan-in survey states the true total + remainder.
    from bn import formatters
    row = {
        "callee": {"name": "memcpy", "address": "0x1000"},
        "containing_function": {"name": "parse", "address": "0x2000"},
        "call_addr": "0x2010", "caller_static": "0x2014",
    }
    env = {"kind": "callsites", "items": [row], "total": 47,
           "offset": 0, "limit": 1, "returned": 1, "has_more": True}
    out = formatters._render_callsites_text(env)
    assert "... showing 1 of 47 callsites" in out
    assert "--offset/--limit" in out
    # No footer when everything fits.
    env_full = {**env, "total": 1, "has_more": False}
    assert "showing" not in formatters._render_callsites_text(env_full)
    bounded = {
        **env,
        "total": None,
        "total_lower_bound": 2,
        "scan_truncated": True,
        "callers_scanned": 2,
        "caller_total": 47,
    }
    bounded_text = formatters._render_callsites_text(bounded)
    assert "at least 2 callsites" in bounded_text
    assert "scanned 2 of 47 callers" in bounded_text
    assert "exact total not computed" in bounded_text


def test_callsites_routes_within_scope_and_renders_text(fake_transport, capsys):
    row = {
        "callee": {"name": "crt_rand", "address": "0x461746"},
        "containing_function": {
            "name": "bonus_pick_random_type",
            # A display name distinct from the raw one, so a renderer that
            # rewrote a raw-valued field into it would show (#979 review).
            "display_name": "bonus::pick_random_type",
            "address": "0x412470",
        },
        "within_query": "bonus_pick_random_type",
        "call_index": 0,
        "call_addr": "0x4124a0",
        "instruction_length": 5,
        "caller_static": "0x4124a5",
        "call_instruction": {"address": "0x4124a0", "text": "call crt_rand"},
        "previous_instructions": [
            {"address": "0x41249c", "text": "mov eax, 0"},
        ],
        "next_instructions": [
            {"address": "0x4124a5", "text": "cmp eax, 0xd"},
        ],
        "hlil_statement": "edx_1:eax_1 = sx.q(crt_rand())",
        "pre_branch_condition": "result == 2",
    }
    calls = fake_transport({"callsites": {"ok": True, "result": [row]}})

    rc = bn.cli.main(
        [
            "callsites",
            "--format",
            "text",
            "--target",
            "active",
            "--within",
            "bonus_pick_random_type",
            "--caller-static",
            "crt_rand",
        ]
    )

    assert rc == 0
    assert calls[-1]["op"] == "callsites"
    assert calls[-1]["target"] == "active"
    assert calls[-1]["params"]["callee"] == "crt_rand"
    assert calls[-1]["params"]["within_identifiers"] == ["bonus_pick_random_type"]
    assert calls[-1]["params"]["context"] == 3
    assert calls[-1]["params"]["caller_static"] is True
    output = capsys.readouterr().out
    assert output.startswith("caller_static 0x4124a5 | call_addr 0x4124a0")
    assert "containing_function: bonus::pick_random_type @ 0x412470" in output
    assert "call_index: 0" in output
    assert "within_query: bonus_pick_random_type" in output
    assert "hlil_statement: edx_1:eax_1 = sx.q(crt_rand())" in output
    assert "pre_branch_condition: result == 2" in output
    assert "> 0x4124a0  call crt_rand" in output
    # #979: a jq filter written from the text must find the field AND the
    # value, so every label the text prints is a JSON key of the row and every
    # labelled scalar is printed exactly as JSON carries it.
    lines = output.splitlines()
    labelled = dict(line.split(": ", 1) for line in lines if re.match(r"^[a-z_]+: ", line))
    primary = lines[0].replace("|", " ").split()
    labelled.update(zip(primary[0::2], primary[1::2]))
    context = labelled.pop("context")
    keys = set(labelled) | set(context.replace(">", "").replace(",", " ").split())
    assert keys <= set(row)
    for key, value in labelled.items():
        if isinstance(row[key], dict):
            # an object prints as `<name> @ <address>`, the name being one of its
            # two JSON spellings
            name, address = value.rsplit(" @ ", 1)
            assert address == row[key]["address"], key
            assert name in (row[key]["name"], row[key].get("display_name")), key
        else:
            assert value == str(row[key]), key


def test_callsites_compact_is_one_line_per_site_without_changing_json(fake_transport, capsys):
    caller = {"name": "_Z4showv", "display_name": "show()", "address": "0x2200"}
    rows = [
        {"containing_function": caller, "call_addr": "0x2204", "caller_static": "0x2208",
         "hlil_statement": "paint(\nlabel)", "previous_instructions": [{"text": "setup"}]},
        {"containing_function": caller, "call_addr": "0x2210", "caller_static": None,
         "call_kind": "tailcall", "hlil_statement": None, "hlil_statement_reason": "no_hlil_mapping",
         "decompile_excerpt": {"lines": ["0x2210  return paint(label);"]}},
    ]
    calls = fake_transport({"callsites": {"ok": True, "result": {
        "items": rows, "total": 3, "offset": 1, "has_more": False}}})
    argv = ["callsites", "paint", "--compact", "--offset", "1", "-t", "active"]
    assert bn.cli.main(argv) == 0
    assert calls[-1]["params"]["context"] == 0
    assert calls[-1]["params"]["include_excerpts"] is False
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [
        r"0x2208 | show() @ 0x2200 | paint(\nlabel)",
        "null [tailcall @ 0x2210] | show() @ 0x2200 | null (no_hlil_mapping)",
    ]
    assert "showing 2 of 3 callsites" in lines[-1]
    assert bn.cli.main([*argv, "--mangled"]) == 0
    assert "_Z4showv @ 0x2200" in capsys.readouterr().out
    for fmt in ("json", "ndjson"):
        assert bn.cli.main([*argv, "--context", "2", "--format", fmt]) == 0
        assert calls[-1]["params"]["context"] == 2
        assert calls[-1]["params"].get("include_excerpts", True) is True
        output = capsys.readouterr().out
        if fmt == "json":
            assert json.loads(output)["items"] == rows
        else:
            records = map(json.loads, output.splitlines())
            assert [record for record in records if not record.get("_meta")] == rows


@pytest.mark.parametrize("fmt", ["text", "json", "ndjson"])
def test_callsites_legacy_tail_returns(fake_transport, capsys, tmp_path, fmt):
    rows = [
        {"call_addr": "0x2204", "call_kind": "call", "caller_static": "0x2208"},
        {"call_addr": "0x2210", "call_kind": "tailcall", "caller_static": "0x2214"},
        {"call_addr": "0x2220", "call_kind": "tailcall", "caller_static": 0x2224},
    ]
    fake_transport({"callsites": {"ok": True, "result": {"items": rows, "total": 3}}})
    argv = ["callsites", "paint", "-t", "active", "--format", fmt]
    path = tmp_path / "sites.ndjson"
    if fmt == "ndjson":
        argv.extend(["--out", str(path)])
    assert bn.cli.main(argv) == 0
    output = capsys.readouterr().out
    if fmt == "text":
        assert "call_addr 0x2204 | caller_static 0x2208" in output
        assert "call_addr 0x2210 | caller_static null  [tailcall]" in output
        assert "call_addr 0x2220 | caller_static null  [tailcall]" in output
    else:
        if fmt == "json":
            page = json.loads(output)
            sites = page["items"]
            assert page["total"] == 3
        else:
            records = map(json.loads, path.read_text().splitlines())
            sites = [record for record in records if not record.get("_meta")]
        assert [(site["call_addr"], site["caller_static"]) for site in sites] == [
            ("0x2204", "0x2208"), ("0x2210", None), ("0x2220", None),
        ]


def test_callsites_routes_empty_code_reference_hint(fake_transport, capsys):
    fake_transport({"callsites": {"ok": True, "result": {
        "items": [], "total": 0, "note": "Inspect `bn xrefs 0x2200`."}}})
    assert bn.cli.main(["-i", "demo", "-t", "demo.so", "callsites", "show", "--compact"]) == 0
    output = capsys.readouterr().out
    assert "(no callsites)" in output
    assert "`bn -i demo -t demo.so xrefs 0x2200`" in output


_WIDGET = {"name": "_ZN4demo6Widget6handleEi", "display_name": "demo::Widget::handle",
           "address": "0x402a4c"}


@pytest.mark.parametrize("argv, op, result", [
    (["function", "search", "Widget"], "search_functions",
     {"kind": "functions", "items": [dict(_WIDGET, raw_name=_WIDGET["name"])], "total": 1}),
    (["function", "list"], "list_functions",
     {"kind": "functions", "items": [dict(_WIDGET, raw_name=_WIDGET["name"])], "total": 1}),
    (["exports"], "list_exports",
     {"kind": "exports", "items": [dict(_WIDGET, raw_name=_WIDGET["name"])],
      "total": 1, "duplicates_collapsed": 0}),
    (["function", "info", "0x402a4c"], "function_info", {"function": _WIDGET}),
    (["xrefs", "copy_tail"], "xrefs",
     {"address": "0x402b00", "items": [
         {"kind": "code", "address": "0x402a60", "function": _WIDGET["name"],
          "caller_function": _WIDGET}], "total": 1}),
    (["callsites", "memcpy"], "callsites",
     {"items": [{"callee": {"name": "memcpy", "display_name": "memcpy", "address": "0x400100"},
                 # No --within: the bridge echoes the raw caller name, which
                 # the text leaves out instead of printing a mangled name.
                 "containing_function": _WIDGET, "within_query": _WIDGET["name"],
                 "call_addr": "0x402a60",
                 "caller_static": "0x402a64", "previous_instructions": [],
                 "next_instructions": []}], "total": 1}),
    (["comment", "list"], "list_comments",
     {"kind": "comments", "items": [
         {"address": "0x402a60", "function": _WIDGET["name"],
          "function_display_name": _WIDGET["display_name"], "comment": "len check",
          "scope": "address"}], "total": 1}),
])
def test_text_names_are_demangled_unless_mangled_978(fake_transport, capsys, argv, op, result):
    """#978: every text surface that prints a function name prints the demangled
    display name `decompile`/`class show` use; `--mangled` restores the raw one."""
    fake_transport({op: {"ok": True, "result": result}})
    assert bn.cli.main([*argv, "--format", "text", "--target", "active"]) == 0
    shown = capsys.readouterr().out
    assert "demo::Widget::handle" in shown
    # A raw spelling may only appear as the `(raw: ...)` column, never as the name.
    assert re.search(r"(?<!raw: )_ZN4demo6Widget6handleEi", shown) is None

    assert bn.cli.main([*argv, "--format", "text", "--target", "active", "--mangled"]) == 0
    raw = capsys.readouterr().out
    assert "_ZN4demo6Widget6handleEi" in raw
    assert "demo::Widget::handle" not in raw


def test_function_search_sends_mangled_and_points_at_it_978(fake_transport, capsys):
    calls = fake_transport({"search_functions": {"ok": True, "result": {
        "kind": "functions", "items": [], "total": 0, "mangled_only_matches": 2}}})
    assert bn.cli.main(["function", "search", "6Widget", "--target", "active"]) == 0
    assert calls[0]["params"]["mangled"] is False
    out = capsys.readouterr().out
    assert "2 more functions match only by mangled name; pass --mangled" in out

    assert bn.cli.main(["function", "search", "6Widget", "--mangled", "--target", "active"]) == 0
    assert calls[-1]["params"]["mangled"] is True


@pytest.mark.parametrize("argv, op, result", [
    (["function", "search", "Widget"], "search_functions",
     {"kind": "functions", "items": [dict(_WIDGET, raw_name=_WIDGET["name"])], "total": 1}),
    (["function", "list"], "list_functions",
     {"kind": "functions", "items": [dict(_WIDGET, raw_name=_WIDGET["name"])], "total": 1}),
    (["function", "info", "0x402a4c"], "function_info", {"function": _WIDGET}),
])
def test_retired_demangle_flag_is_accepted_hidden_and_changes_nothing_978(
        fake_transport, capsys, argv, op, result):
    """Scripts written for #196's opt-in `--demangle` must keep running: the flag
    is accepted, hidden from help, and output equals the (demangled) default."""
    calls = fake_transport({op: {"ok": True, "result": result}})
    base = [*argv, "--format", "text", "--target", "active"]
    assert bn.cli.main(base) == 0
    default = capsys.readouterr().out
    assert bn.cli.main([*base, "--demangle"]) == 0
    assert capsys.readouterr().out == default
    assert calls[0]["params"] == calls[1]["params"]
    with pytest.raises(SystemExit):
        bn.cli.main([*argv[:2], "--help"])
    assert "--demangle" not in capsys.readouterr().out


def test_callsites_text_omits_null_hlil_and_pre_branch(fake_transport, capsys):
    fake_transport({"callsites": {
        "ok": True,
        "result": [
            {
                "callee": {"name": "crt_rand", "address": "0x461746"},
                "containing_function": {"name": "fx_queue_add_random", "address": "0x427700"},
                "within_query": "fx_queue_add_random",
                "call_index": 3,
                "call_addr": "0x427806",
                "instruction_length": 5,
                "caller_static": "0x42780b",
                "call_instruction": {"address": "0x427806", "text": "call crt_rand"},
                "previous_instructions": [],
                "next_instructions": [],
                "hlil_statement": None,
                "pre_branch_condition": None,
            }
        ],
    }})

    rc = bn.cli.main(["callsites", "--format", "text", "--target", "active", "--within", "fx_queue_add_random", "crt_rand"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "call_index: 3" in output
    assert "hlil_statement:" not in output
    assert "pre_branch_condition:" not in output


def test_target_summary_text_shows_function_counts():
    # target info should surface the function-count + named-vs-auto summary that
    # every agent immediately reaches for (#122).
    from bn import formatters
    out = formatters._render_target_summary({
        "selector": "active",
        "arch": "x86_64",
        "function_count": 412,
        "named_function_count": 87,
        "unnamed_function_count": 313,
        "imported_function_count": 12,
        "import_symbol_count": 19,
    })
    assert "412 functions" in out
    assert "87 named" in out
    assert "313 auto-named" in out
    assert "12 imported" in out
    assert "19 symbols, 12 callable function targets" in out


def test_function_search_auto_retries_regex_then_discloses_when_still_empty(monkeypatch, capsys):
    """A non-regex search whose query has regex metacharacters and matches
    nothing is auto-retried as a regex; even when the retry also finds nothing,
    the switch is disclosed so the result isn't a silent literal 'none' (#291.3,
    supersedes the #122 'add --regex' hint)."""
    monkeypatch.setattr(bn.cli, "send_request", _zero_function_search)
    rc = bn.cli.main(["function", "search", "init|fini", "--target", "active"])
    assert rc == 0
    _, err = capsys.readouterr()
    assert "regex" in err.lower()
    assert "init|fini" in err


def test_xrefs_no_offset_hint_for_real_address(monkeypatch, capsys):
    """A plausible code/data address (>= 0x10000) with 0 xrefs is a normal
    'nothing references this' result -- no struct-field hint."""
    monkeypatch.setattr(bn.cli, "send_request", _empty_xrefs)
    rc = bn.cli.main(["xrefs", "0x401000", "--target", "active"])
    assert rc == 0
    _, err = capsys.readouterr()
    assert "--field" not in err


def test_function_search_no_regex_hint_when_regex_flag_set(monkeypatch, capsys):
    """--regex already set: the query IS a pattern, so no hint even at 0 matches."""
    monkeypatch.setattr(bn.cli, "send_request", _zero_function_search)
    rc = bn.cli.main(["function", "search", "init|fini", "--regex", "--target", "active"])
    assert rc == 0
    _, err = capsys.readouterr()
    assert "add --regex" not in err


def test_function_search_no_regex_hint_for_plain_query(monkeypatch, capsys):
    """A plain query with no metacharacters and 0 matches gets no regex hint."""
    monkeypatch.setattr(bn.cli, "send_request", _zero_function_search)
    rc = bn.cli.main(["function", "search", "plainname", "--target", "active"])
    assert rc == 0
    _, err = capsys.readouterr()
    assert "add --regex" not in err


def test_decompile_text_format_unwraps_text_field(fake_transport, capsys):
    fake_transport({"decompile": {
        "ok": True,
        "result": {
            "function": {"name": "sub_401000", "address": "0x401000"},
            "text": "return 7;",
        },
    }})

    rc = bn.cli.main(["decompile", "--format", "text", "--target", "active", "sub_401000"])

    assert rc == 0
    assert capsys.readouterr().out == "return 7;\n"


def test_callsites_empty_result_shows_descriptive_message(fake_transport, capsys):
    fake_transport({"callsites": {"ok": True, "result": []}})

    rc = bn.cli.main(["callsites", "--format", "text", "--target", "active", "--within", "main", "sub_401000"])

    assert rc == 0
    assert capsys.readouterr().out == "(no callsites)\n"  # #824: one empty-result vocabulary


def test_function_list_pagination_states_true_total(fake_transport, capsys):
    # #59: the bridge returns the page WITH the true total; the footer states it
    # (showing N of TOTAL (REMAINING more)) on stdout. The CLI sends the real
    # limit (not limit+1).
    calls = fake_transport({"list_functions": {
        "ok": True,
        "result": {
            "functions": [{"name": f"sub_{i:06x}", "address": hex(i)} for i in range(20)],
            "total": 6350, "offset": 0, "limit": 20, "returned": 20, "has_more": True,
        },
    }})

    rc = bn.cli.main(["function", "list", "--target", "active", "--limit", "20"])

    assert rc == 0
    assert calls[-1]["params"]["limit"] == 20            # real limit, not +1
    stdout, _ = capsys.readouterr()
    assert "// showing 20 of 6350 (6330 more)" in stdout   # true total + remainder
    assert "--offset 20" in stdout


def test_function_list_json_carries_paging_metadata(fake_transport, capsys):
    # #59: machine consumers get total/has_more in JSON, not only a stderr note.
    fake_transport({"list_functions": {"ok": True, "result": {
        "functions": [{"name": "sub_0", "address": "0x0"}],
        "total": 6350, "offset": 0, "limit": 1, "returned": 1, "has_more": True,
    }}})
    rc = bn.cli.main(["function", "list", "--target", "active", "--limit", "1", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 6350 and payload["has_more"] is True and payload["returned"] == 1


def test_function_search_pagination_forwards_offset(fake_transport, capsys):
    calls = fake_transport({"search_functions": {"ok": True, "result": [{"name": "sub_401000", "address": "0x401000"}]}})

    rc = bn.cli.main(["function", "search", "--target", "active", "--offset", "50", "--limit", "25", "sub"])

    assert rc == 0
    assert calls[-1]["params"]["offset"] == 50
    assert calls[-1]["params"]["limit"] == 25


def test_session_start_all_loads_fail_stops_bridge_and_exits_nonzero(monkeypatch, capsys):
    from bn.transport import BridgeError, BridgeInstance

    fake_inst = BridgeInstance(
        pid=999,
        socket_path=__import__("pathlib").Path("/tmp/test.sock"),
        registry_path=__import__("pathlib").Path("/tmp/test.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={},
        instance_id="ghost9",
    )
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None: fake_inst)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda *args, **kwargs: True)

    ops = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        ops.append(op)
        if op == "associate_project_roots":
            return {
                "ok": True,
                "result": {
                    "instance_id": "ghost9",
                    "associated": [],
                    "skipped": [],
                },
            }
        if op == "load_binary":
            raise BridgeError(f"File not found: {params['path']}")
        if op == "shutdown":
            return {"ok": True, "result": {"shutting_down": True}}
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kwargs: True)

    rc = bn.cli.main(["session", "start", "/tmp/nonexistent.so", "--format", "json"])

    # Non-zero exit, and the empty zombie bridge is shut down rather than leaked.
    assert rc == 1
    assert "shutdown" in ops
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["stopped"] is True


def test_session_start_rejects_load_success_without_open_target(
    monkeypatch, capsys
):
    from bn.transport import BridgeInstance
    from pathlib import Path

    fake_inst = BridgeInstance(
        pid=999,
        socket_path=Path("/tmp/test-empty.sock"),
        registry_path=Path("/tmp/test-empty.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={},
        instance_id="empty9",
    )
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None: fake_inst)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda *args, **kwargs: True)
    ops = []

    def fake_send_request(op, **kwargs):
        ops.append(op)
        if op == "associate_project_roots":
            return {
                "ok": True,
                "result": {
                    "instance_id": "empty9",
                    "associated": [],
                    "skipped": [],
                },
            }
        if op == "load_binary":
            return {
                "ok": True,
                "result": {"loaded": True, "targets": []},
            }
        if op == "shutdown":
            return {"ok": True, "result": {"shutting_down": True}}
        raise AssertionError(op)

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli, "wait_for_teardown", lambda inst, **kwargs: True)

    rc = bn.cli.main(
        ["session", "start", "/tmp/sample.bin", "--format", "json"]
    )

    assert rc == 1
    assert ops == ["associate_project_roots", "load_binary", "shutdown"]
    result = json.loads(capsys.readouterr().out)
    assert result["stopped"] is True
    assert "without an open target" in result["loaded"][0]["error"]


def test_session_start_detach_queues_load_and_returns_poll_command(
    monkeypatch, capsys
):
    from pathlib import Path
    from bn.transport import BridgeInstance

    instance = BridgeInstance(
        pid=999,
        socket_path=Path("/tmp/detached.sock"),
        registry_path=Path("/tmp/detached.json"),
        plugin_name="bn_agent_bridge",
        plugin_version="0.1.0",
        started_at="2026-01-01T00:00:00Z",
        meta={},
        instance_id="detached9",
    )
    monkeypatch.setattr(bn.cli, "spawn_instance", lambda instance_id=None: instance)
    seen = []

    def fake_send_request(op, **kwargs):
        seen.append(op)
        if op == "associate_project_roots":
            return {
                "ok": True,
                "result": {
                    "instance_id": "detached9",
                    "associated": [],
                    "skipped": [],
                },
            }
        assert op == "load_binary_async"
        return {
            "ok": True,
            "result": {
                "job_id": "job123",
                "state": "queued",
                "path": kwargs["params"]["path"],
                "status_command": "bn -i detached9 session status job123",
            },
        }

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(
        [
            "session",
            "start",
            "/tmp/sample.bndb",
            "--instance-id",
            "detached9",
            "--detach",
            "--format",
            "json",
        ]
    )

    assert rc == 0
    assert seen == ["associate_project_roots", "load_binary_async"]
    result = json.loads(capsys.readouterr().out)
    assert result["detached"] is True
    assert result["loaded"][0]["job_id"] == "job123"
    assert result.get("stopped") is None


def test_session_start_rejects_invalid_timeout_before_spawn(monkeypatch, capsys):
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", "not-a-timeout")
    monkeypatch.setattr(
        bn.cli,
        "spawn_instance",
        lambda *args, **kwargs: pytest.fail("spawned before environment validation"),
    )

    rc = bn.cli.main(["session", "start", "--instance-id", "worker"])

    assert rc == 2
    assert "BN_REQUEST_TIMEOUT" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["decompile", "il"])
def test_lines_disjoint_union_in_listing_order(command, fake_transport, capsys):
    calls = fake_transport({command: {"ok": True, "result": {"text": "a\nb\nc\nd\ne\nf\ng"}}})
    rc = bn.cli.main([command, "main", "-t", "active", "--lines", "0x7-99,2",
                      "--lines", "2:3,4:4,2:3"])
    assert rc == 0
    assert len(calls) == 1
    assert capsys.readouterr().out.splitlines() == [
        "// lines 1-4 of 7", "a", "b", "c", "d",
        "// ... lines 5-6 omitted ...", "// lines 7-7 of 7", "g",
    ]


@pytest.mark.parametrize("bad", ["1:2,", ",3", "1,,2", "1:2,0", "1:2,4:3", "1,2:x"])
def test_lines_disjoint_invalid_member_refused_before_request(bad, fake_transport):
    calls = fake_transport({})
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["il", "main", "-t", "active", "--lines", bad])
    assert exc.value.code == 2
    assert not calls


def test_lines_disjoint_invalid_start_not_hidden_by_union(fake_transport, capsys):
    fake_transport({"il": {"ok": True, "result": {"text": "a\nb\nc"}}})
    assert bn.cli.main(["il", "main", "-t", "active", "--lines", "1:99,4:5"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "--lines start 4 is beyond the last line" in captured.err


@pytest.mark.parametrize(("command", "flag", "template"), [
    ("il", "--lines", "{}"), ("il", "--lines", "1:{}"),
    ("il", "--lines", "1:2,{}:3"), ("il", "--lines", "1:2,4-{}"),
    ("disasm", "--count", "{}"), ("disasm", "--limit", "{}"),
])
def test_lines_disjoint_rejects_unprintable_hex(command, flag, template, fake_transport, capsys):
    import sys

    limit = sys.get_int_max_str_digits()
    if not limit:
        pytest.skip("decimal conversion limit disabled")
    calls = fake_transport({})
    value = template.format("0x" + "f" * limit)
    with pytest.raises(SystemExit) as exc:
        bn.cli.main([command, "main", "-t", "active", flag, value])
    assert exc.value.code == 2
    assert "line number too large" in capsys.readouterr().err
    assert not calls


@pytest.mark.parametrize("result", [
    "a\nb\nc", ["a", "b", "c"],
    {"line_range": {"start": 1, "end": 3}, "total_lines": 3},
    {"line_range": {"start": 1, "end": 3}, "total_lines": 3, "text": ["a", "b", "c"]},
])
def test_disasm_lines_disjoint_requires_listing_text(fake_transport, capsys, result):
    fake_transport({"disasm": {"ok": True, "result": result}})
    assert bn.cli.main(["disasm", "main", "-t", "active", "--lines", "1:1,3:3"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "did not return listing text" in captured.err


@pytest.mark.parametrize(("start", "end", "total", "text"), [
    (1, 3, 3, "a\nb\nc\n"),
    (1, 3, 3, "a\nb\nc\nd"),
    (1, 4, 4, "a\nb\nc"),
    (1, 4, 3, "a\nb\nc\nd"),
    (0, 3, 3, "a\nb\nc\nd"),
    (1, 3, 5, "a\nb\nc"),
    (None, 4, 4, "a\nb\nc\nd"),
    (1, None, 4, "a\nb\nc\nd"),
])
def test_disasm_lines_disjoint_no_phantom_rows(fake_transport, capsys, start, end, total, text):
    fake_transport({"disasm": {"ok": True, "result": {
        "text": text, "total_lines": total, "line_range": {"start": start, "end": end},
    }}})
    assert bn.cli.main(["disasm", "main", "-t", "active", "--lines", "1:1,4:4"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "line range" in captured.err or "--lines start 4" in captured.err


@pytest.mark.parametrize("anchor", ["0x1010", "0x1014"])
@pytest.mark.parametrize("ranges", [["--lines", "4:8,2:2"], ["--lines", "4:8", "--lines", "2:2"]])
def test_disasm_lines_disjoint_interior_window(fake_transport, capsys, anchor, ranges):
    calls = fake_transport({"disasm": {"ok": True, "result": {
        "text": "0x1010 nop\n0x1014 nop\n0x1018 ret", "total_lines": 7,
        "line_range": {"start": 5, "end": 7},
        "continues_into": {"from": anchor, "note": "continuation"},
    }}})
    rc = bn.cli.main(["disasm", "0x100c", "-t", "active", *ranges])
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["params"]["line_start"] == 2
    assert calls[0]["params"]["line_end"] == 8
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "// lines 5-5 of 7", "0x1010 nop",
        *(["// continuation"] if anchor == "0x1010" else []),
        "// ... lines 6-6 omitted ...", "// lines 7-7 of 7", "0x1018 ret",
    ]


def test_il_lines_slices_output_with_header(fake_transport, capsys):
    fake_transport({"il": {"ok": True, "result": {"text": "line1\nline2\nline3\nline4\nline5"}}})

    rc = bn.cli.main(["il", "main", "--target", "active", "--lines", "2:4"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "// lines 2-4 of 5" in out
    assert "line2" in out and "line3" in out and "line4" in out
    assert "line1" not in out
    assert "line5" not in out


def test_disasm_lines_slices_output_with_header(fake_transport, capsys):
    fake_transport({"disasm": {"ok": True, "result": {"text": "aaa\nbbb", "total_lines": 4, "line_range": {"start": 1, "end": 2}}}})

    rc = bn.cli.main(["disasm", "0x1000", "--target", "active", "--lines", "1:2"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "// lines 1-2 of 4" in out
    assert "aaa" in out and "bbb" in out
    assert "ccc" not in out and "ddd" not in out


_LISTING = ("0x55e7e0  cmp     w0, #0\n"
            "0x55e7e4  bl      0x401000\n"
            "0x55e7e8  ret")


@pytest.mark.parametrize("text,expected", [
    # The note follows the instruction that runs into the other function, even
    # mid-listing -- not the last line, which here is a `ret`.
    (_LISTING, ("0x55e7e0  cmp     w0, #0\n0x55e7e4  bl      0x401000\n"
                "// falls through into sub_55e7f0 @ 0x55e7f0\n0x55e7e8  ret")),
    # A slice that does not show that instruction gets no note.
    ("0x55e7e8  ret", "0x55e7e8  ret"),
])
def test_disasm_notes_where_execution_continues_966(fake_transport, capsys, text, expected):
    fake_transport({"disasm": {"ok": True, "result": {
        "text": text, "total_lines": 3, "line_range": None,
        "continues_into": {"name": "sub_55e7f0", "address": "0x55e7f0", "from": "0x55e7e4",
                           "note": "falls through into sub_55e7f0 @ 0x55e7f0"},
    }}})

    rc = bn.cli.main(["disasm", "0x55e700", "--target", "active"])

    assert rc == 0
    assert capsys.readouterr().out.rstrip("\n") == expected


@pytest.mark.parametrize("hidden,expected", [
    (1, ("note: 1 stored comment line hidden as <annotation redacted>; "
         "--include-annotations to show them")),
    (0, None),
])
def test_decompile_text_footer_counts_hidden_annotations_977(fake_transport, capsys,
                                                            hidden, expected):
    fake_transport({"decompile": {"ok": True, "result": {
        "function": {"name": "sub_401200", "address": "0x401200"},
        "text": "void sub_401200()\n{\n    return;  // <annotation redacted>\n}",
        "warnings": [],
        "annotation_summary": {"comment_count": 1, "redacted": True,
                               "hidden": hidden, "session_shown": 0},
    }}})

    rc = bn.cli.main(["decompile", "sub_401200", "--target", "active"])

    assert rc == 0
    out = capsys.readouterr().out
    if expected is None:
        assert "include-annotations" not in out
    else:
        assert out.rstrip().endswith(expected)


def test_function_list_count_prints_total(monkeypatch, capsys):
    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "x"}]}
        if op == "list_functions":
            assert params.get("count_only") is True
            return {"ok": True, "result": {"count": 4242}}
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["function", "list", "--count"])

    assert rc == 0
    assert "Total functions: 4242" in capsys.readouterr().out


# --- function search --exact CLI routing + mutual exclusion ---


def test_function_search_exact_routes(fake_transport, capsys):
    calls = fake_transport({"search_functions": {"ok": True, "result": [{"name": "system", "address": "0x401000"}]}})

    rc = bn.cli.main(["function", "search", "--target", "active", "--exact", "system"])

    assert rc == 0
    assert calls[-1]["op"] == "search_functions"
    assert calls[-1]["params"]["query"] == "system"
    assert calls[-1]["params"]["exact"] is True
    assert calls[-1]["params"]["regex"] is False


def test_function_search_regex_and_exact_are_mutually_exclusive(monkeypatch):
    # argparse must reject both flags together (exit code 2), before any request.
    def fail_send_request(*a, **k):
        raise AssertionError("send_request should not be called when args are invalid")

    monkeypatch.setattr(bn.cli, "send_request", fail_send_request)

    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["function", "search", "--target", "active", "--regex", "--exact", "system"])
    assert exc.value.code == 2


def test_xrefs_json_limit_pages_instead_of_erroring(monkeypatch, capsys):
    # #164: xrefs --format json --limit N now pages (forwards offset/limit to the
    # bridge) instead of rejecting the flag.
    captured = _capture_xrefs_call(monkeypatch)
    rc = bn.cli.main(["xrefs", "sub_401000", "--target", "active", "--format", "json", "--limit", "3"])
    assert rc == 0
    assert captured["op"] == "xrefs"
    assert captured["params"].get("limit") == 3


@pytest.mark.parametrize(("suffix", "offset"), [("json", 0), ("ndjson", 2)])
def test_xrefs_inferred_format_pages_the_artifact(fake_transport, tmp_path, capsys, suffix, offset):
    out = tmp_path / f"refs.{suffix}"
    item = {"kind": "code", "address": "0x401020", "function": "caller"}
    page = {"kind": "xrefs", "offset": offset, "limit": 1, "returned": 1,
            "total": 4, "has_more": True}
    calls = fake_transport({"xrefs": {"ok": True, "result": {**page, "items": [item]}}})
    argv = ["xrefs", "main", "-t", "active", "--limit", "1", "--out", str(out)]
    if offset:
        argv.extend(["--offset", str(offset)])

    assert bn.cli.main(argv) == 0
    assert calls[-1]["params"] == {"identifier": "main", "offset": offset, "limit": 1}
    assert capsys.readouterr().err.count(f"inferring --format {suffix}") == 1
    if suffix == "json":
        assert json.loads(out.read_text()) == {**page, "items": [item]}
    else:
        assert [json.loads(line) for line in out.read_text().splitlines()] == [
            item, {**page, "_meta": True}]


def test_xrefs_function_pointer_scan_routes_to_bridge(monkeypatch, capsys):
    captured = _capture_xrefs_call(monkeypatch)

    rc = bn.cli.main(
        [
            "xrefs",
            "sub_401000",
            "--target",
            "active",
            "--format",
            "json",
            "--fn-pointer-scan",
        ]
    )

    assert rc == 0
    assert captured["op"] == "xrefs"
    assert captured["params"]["fn_pointer_scan"] is True


def test_xrefs_text_does_not_page_the_op(monkeypatch, capsys):
    # #184: text mode groups the FULL set, so the CLI must not forward --limit/
    # --offset to the op (that would page `items` and group only a slice). --limit
    # stays a renderer-side caller-group display cap.
    captured = _capture_xrefs_call(monkeypatch)
    rc = bn.cli.main(
        ["xrefs", "sub_401000", "--target", "active", "--format", "text", "--limit", "5"]
    )
    assert rc == 0
    assert captured["op"] == "xrefs"
    assert "limit" not in captured["params"]
    assert "offset" not in captured["params"]


def test_xrefs_offset_hint_uses_total_not_dropped_arrays(fake_transport, capsys):
    # #184: with code_refs/data_refs dropped from the op response, the struct-field
    # offset hint must key off the full-set `total`, not the (now-absent) arrays --
    # otherwise a small bare offset WITH refs would wrongly trigger the "0 xrefs"
    # nudge.
    fake_transport({"xrefs": {"ok": True, "result": {
        "address": "0x308", "target_context": {},
        "code_ref_count": 2, "data_ref_count": 0, "caller_function_count": 1,
        "items": [{"address": "0x401000", "function": "f", "kind": "code"}],
        "total": 2, "offset": 0, "limit": None, "returned": 1, "has_more": True,
    }}})
    rc = bn.cli.main(["xrefs", "0x308", "--target", "active"])
    assert rc == 0
    err = capsys.readouterr().err
    assert "struct field offset" not in err  # refs exist -> no nudge


def test_function_list_out_exports_full_body(monkeypatch, capsys, tmp_path):
    # #165: `function list --out` must not silently cap at the default 100-item
    # page -- it sends no limit so the bridge returns the full body.
    captured = {}

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured["params"] = params or {}
        return {"ok": True, "result": {"functions": [], "items": [], "total": 0,
                                       "offset": 0, "limit": None, "returned": 0, "has_more": False}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    out = tmp_path / "fns.json"
    rc = bn.cli.main(["function", "list", "--out", str(out), "--format", "json", "--target", "active"])
    assert rc == 0
    assert "limit" not in captured["params"]  # uncapped full-body export


def test_xrefs_identifier_and_field_are_mutually_exclusive(monkeypatch, capsys):
    _assert_no_bridge_call(monkeypatch)

    rc = bn.cli.main(["xrefs", "some_func", "--field", "T.x", "--target", "active"])

    assert rc == 2
    err = capsys.readouterr().err
    assert "not both" in err
    assert "some_func" in err
    assert "T.x" in err


def test_xrefs_text_mode_refuses_offset_instead_of_discarding_it_738(monkeypatch, capsys):
    # #738: text mode groups the FULL set by caller and uses --limit only as
    # a display cap on groups, so --offset never reached the op. Every offset
    # returned byte-identical output at exit 0 -- an agent paging a hot symbol
    # re-read page 1 forever and believed it had advanced. Worse, the derived
    # slicing hint advertises --offset for this stem because the PARSER
    # accepts it: right about acceptance, wrong about effect.
    _assert_no_bridge_call(monkeypatch)

    rc = bn.cli.main(["xrefs", "malloc", "--limit", "5", "--offset", "300",
                      "--target", "active"])

    assert rc == 2                       # refused before the bridge, like --lines
    err = capsys.readouterr().err
    assert "--offset only applies to --format json" in err
    assert "xrefs" in err
    # The message must say what to do, not only what is wrong.
    assert "--format json" in err and "--limit" in err


def test_xrefs_json_mode_still_pages_with_offset_738(fake_transport, capsys):
    # Must-not-fire twin: JSON honours --offset correctly today and the
    # refusal must not touch it -- that is the mode the message redirects to,
    # so breaking it would make the advice a dead end.
    calls = fake_transport({"xrefs": {
        "ok": True, "result": {"kind": "xrefs", "items": [], "total": 1405,
                               "offset": 300, "limit": 5, "returned": 0,
                               "has_more": True}}})

    rc = bn.cli.main(["xrefs", "malloc", "--limit", "5", "--offset", "300",
                      "--target", "active", "--format", "json"])

    assert rc == 0
    assert calls[-1]["params"]["offset"] == 300
    assert calls[-1]["params"]["limit"] == 5


def test_xrefs_text_mode_without_offset_is_unaffected_738(fake_transport, capsys):
    # Must-not-fire twin: the refusal is conditional on --offset, so ordinary
    # text use -- including --limit as the documented group display cap --
    # keeps working and still does not forward paging to the op.
    calls = fake_transport({"xrefs": {
        "ok": True, "result": {"kind": "xrefs", "items": [], "total": 0,
                               "offset": 0, "limit": None, "returned": 0,
                               "has_more": False}}})

    rc = bn.cli.main(["xrefs", "malloc", "--limit", "5", "--target", "active"])

    assert rc == 0
    assert "offset" not in calls[-1]["params"]
    assert "limit" not in calls[-1]["params"]


def test_the_slicing_hint_stops_advising_an_offset_that_text_mode_refuses_889c():
    # #889c finding 3: the hint is derived from the flags a parser ACCEPTS,
    # and `--offset` is still accepted on these stems -- merely refused at
    # runtime. So after #738 the hint advised the one thing that now exits 2,
    # and before #738 it advised the thing that silently returned page 1.
    # Right about acceptance, wrong about effect, in both directions.
    from bn.cli import _slice_hint_for_command

    for path in (("xrefs",),):
        text = _slice_hint_for_command(path, True)
        assert "--offset" not in text, path
        # It must still advise the flag that DOES bound a text read.
        assert "--limit" in text, path
        # JSON pages correctly, so the advice is unchanged there -- this is
        # the mode the refusal redirects to, and breaking it would make the
        # refusal's own remedy a dead end.
        assert "--offset" in _slice_hint_for_command(path, False), path


def test_the_slicing_hint_is_unchanged_where_offset_works_889c():
    # Must-not-fire twin, using #738's own control: `callsites` honours
    # `--offset` in text mode, so its hint must keep naming it. A filter that
    # dropped the flag everywhere would remove correct advice.
    from bn.cli import _slice_hint_for_command

    for path in (("callsites",), ("function", "list")):
        assert "--offset" in _slice_hint_for_command(path, True), path
        assert "--offset" in _slice_hint_for_command(path, False), path


def test_xrefs_distinct_functionless_refs_are_not_merged_under_one_label():
    # Two function-less data refs with DIFFERENT symbols must render as two
    # distinct, correctly-labeled lines -- not collapse into one group stamped
    # with the first ref's symbol (which mislabeled the second site) (#24).
    from bn import formatters
    value = {
        "address": "0x18d58", "code_refs": [],
        "data_refs": [
            {"address": "0xaaaa", "caller_function": None, "function": None,
             "context": {"sections": [{"name": ".got"}], "symbol": {"name": "sym_a"}}},
            {"address": "0xbbbb", "caller_function": None, "function": None,
             "context": {"sections": [{"name": ".data"}], "symbol": {"name": "sym_b"}}},
        ],
    }
    out = formatters._render_xrefs_text(value)
    # function-less refs are "locations", not "functions" (#49)
    assert "data refs: 2 sites across 2 locations" in out
    # each site is labeled with its OWN symbol, on a line with its OWN address
    assert any("0xaaaa" in ln and "sym_a" in ln and "sym_b" not in ln for ln in out.splitlines())
    assert any("0xbbbb" in ln and "sym_b" in ln and "sym_a" not in ln for ln in out.splitlines())


def test_xrefs_same_label_functionless_refs_still_coalesce():
    # Refs sharing a resolved label are still grouped (two sites, one line).
    from bn import formatters
    value = {
        "address": "0x18d58", "code_refs": [],
        "data_refs": [
            {"address": "0xaaaa", "caller_function": None, "function": None,
             "context": {"symbol": {"name": "sym_a"}}},
            {"address": "0xbbbb", "caller_function": None, "function": None,
             "context": {"symbol": {"name": "sym_a"}}},
        ],
    }
    out = formatters._render_xrefs_text(value)
    assert "data refs: 2 sites across 1 location" in out   # function-less -> location (#49)
    assert any("0xaaaa" in ln and "0xbbbb" in ln for ln in out.splitlines())


def test_function_list_reverse_threads_to_op(monkeypatch):
    """--reverse threads a reverse param so the bridge flips the sort order (#221)."""
    captured = {}

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured["params"] = params
        return {"ok": True, "result": {"items": [], "total": 0, "offset": 0,
                                       "limit": None, "returned": 0, "has_more": False}}
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    rc = bn.cli.main(["function", "list", "--target", "active", "--sort", "size", "--reverse"])
    assert rc == 0
    assert captured["params"].get("reverse") is True
    assert captured["params"].get("sort") == "size"


def test_xrefs_any_batch_probes_symbols(monkeypatch, capsys):
    """`xrefs --any` probes several symbols in one call; absent ones are reported,
    not errors, and the command exits 0 (#218)."""
    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        assert op == "xrefs_any"
        assert params["symbols"] == ["memcpy", "strcpy", "system"]
        return {"ok": True, "result": {
            "kind": "symbol_presence", "count": 3, "present": 2,
            "items": [
                {"symbol": "memcpy", "present": True, "code_ref_count": 12,
                 "caller_function_count": 4, "address": "0x1000"},
                {"symbol": "strcpy", "present": False, "note": "Function not found: strcpy"},
                {"symbol": "system", "present": True, "code_ref_count": 1,
                 "caller_function_count": 1, "address": "0x2000"},
            ]}}
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    rc = bn.cli.main(["xrefs", "--target", "active", "--any", "memcpy", "strcpy", "system"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "memcpy: 12 code refs across 4 fn(s)" in out
    assert "strcpy: absent" in out
    assert "--with-xrefs" not in out  # no string probed, no tip


def test_xrefs_any_distinguishes_unknown_partial_and_zero_counts(fake_transport, capsys):
    items = [
        {"symbol": "dup", "present": True, "ambiguous": True, "note": "Ambiguous function: dup"},
        {"symbol": "early", "present": True, "code_ref_count": 0, "caller_function_count": 0,
         "truncated": True, "scan_note": "function budget reached"},
        {"symbol": "late", "present": True, "code_ref_count": 3, "caller_function_count": 2,
         "truncated": True, "scan_note": "instruction budget reached"},
        {"symbol": "unused", "present": True, "code_ref_count": 0, "caller_function_count": 0},
        {"symbol": "missing", "present": False},
        {"symbol": "shared", "present": True, "code_ref_count": 2, "caller_function_count": 1,
         "address": "0x401000", "ambiguous_symbol": {"note": "reporting only the thunk"}},
    ]
    fake_transport({"xrefs_any": {"ok": True, "result": {
        "kind": "symbol_presence", "present": 5, "count": 6, "items": items,
    }}})
    assert bn.cli.main(["xrefs", "--target", "active", "--any", *(s["symbol"] for s in items)]) == 0
    rows = {line.split(":")[0].strip(): line for line in capsys.readouterr().out.splitlines()}
    assert "ambiguous" in rows["dup"] and "unknown" in rows["dup"] and "Ambiguous function" in rows["dup"]
    assert "TRUNCATED" in rows["early"] and "function budget" in rows["early"]
    assert "unknown" in rows["early"] and "0 code refs" not in rows["early"]
    assert "partial" in rows["late"] and "instruction budget" in rows["late"]
    assert "3 code refs across 2 fn(s)" in rows["late"]
    assert "unused: 0 code refs across 0 fn(s)" in rows["unused"]
    assert "missing: absent" in rows["missing"]
    assert "2 code refs" in rows["shared"] and "reporting only the thunk" in rows["shared"]


def test_xrefs_any_points_string_addresses_at_strings_with_xrefs(monkeypatch, capsys):
    """#1002: `--any` rows count the functions referencing a string but do not
    name them, so an agent mapping strings to functions looped `xrefs` per
    address. A probed string address gets a tip naming the one-call path."""
    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        return {"ok": True, "result": {
            "kind": "symbol_presence", "count": 3, "present": 3,
            "items": [
                {"symbol": "0x403011", "present": True, "code_ref_count": 1,
                 "caller_function_count": 1, "address": "0x403011", "target_kind": "string"},
                {"symbol": "0x40301c", "present": True, "code_ref_count": 2,
                 "caller_function_count": 2, "address": "0x40301c", "target_kind": "string"},
                {"symbol": "log_print", "present": True, "code_ref_count": 9,
                 "caller_function_count": 9, "address": "0x401200"},
            ]}}
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["xrefs", "--target", "active", "--any", "0x403011", "0x40301c", "log_print"])

    assert rc == 0
    out = capsys.readouterr().out
    rows = {line.split(":")[0].strip(): line for line in out.splitlines() if line.startswith("  ")}
    assert "[string]" in rows["0x403011"]
    assert "[string]" in rows["0x40301c"]
    assert "[string]" not in rows["log_print"]
    assert "tip: 2 probed address(es) point into strings" in out
    assert "bn strings --query <text> --with-xrefs" in out


def test_function_search_count_auto_retries_regex_on_zero_matches(monkeypatch, capsys):
    """#252 review + #291.3: --count is the 'is my query matching anything?' path,
    so a 0-match metacharacter query is auto-retried as a regex (and the switch is
    disclosed) rather than left as a confident literal zero. The retry keys off
    total==0, which the count envelope carries."""
    monkeypatch.setattr(bn.cli, "send_request", _zero_function_search_count)
    rc = bn.cli.main(["function", "search", "init|fini", "--count", "--target", "active"])
    assert rc == 0
    _, err = capsys.readouterr()
    assert "regex" in err.lower()
    assert "init|fini" in err

def test_function_search_count_prints_total(monkeypatch, capsys):
    # #252: `function search --count` mirrors `list --count` -- forwards
    # count_only to search_functions and renders the match total only.
    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "x"}]}
        if op == "search_functions":
            assert params.get("count_only") is True
            assert params.get("query") == "parse"
            return {"ok": True, "result": {"count": 17, "total": 17}}
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["function", "search", "parse", "--count"])

    assert rc == 0
    out = capsys.readouterr().out
    # #653.1: the search form says MATCHES. It used to reuse `function list
    # --count`'s "Total functions:" label, so "Total functions: 17" beside
    # "Total functions: 175" read as a contradiction rather than matches-vs-total.
    assert "Matching functions: 17" in out
    assert "Total functions" not in out


# --- Sticky instance/target ---

def test_structured_il_lines_slices_output_with_header(monkeypatch, capsys):
    # #253: structured-il gains --lines, mirroring decompile/il/disasm.
    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        if op == "structured_il":
            return {"ok": True, "result": {
                "function": {"name": "main", "address": "0x1000"},
                "view": "mlil", "ssa": True,
                "instructions": [
                    {"il_index": 0, "address": "0x1000", "op": "MLIL_SET_VAR", "text": "a = 1"},
                    {"il_index": 1, "address": "0x1004", "op": "MLIL_SET_VAR", "text": "b = 2"},
                    {"il_index": 2, "address": "0x1008", "op": "MLIL_RET", "text": "return"},
                ],
            }}
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["function", "structured-il", "main", "--target", "active", "--lines", "2:3"])

    assert rc == 0
    out = capsys.readouterr().out
    # 4 rendered lines: header + 3 instruction rows. Slice keeps rows 2-3.
    assert "// lines 2-3 of 4" in out
    assert "a = 1" in out and "b = 2" in out
    assert "return" not in out  # row 4 excluded
    assert "main @ 0x1000" not in out  # header row (1) excluded

    rc = bn.cli.main(["function", "structured-il", "main", "-t", "active", "--lines", "2:2,4:4"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "// lines 2-2 of 4" in out and "// lines 4-4 of 4" in out
    assert "a = 1" in out and "return" in out and "b = 2" not in out


# --- #291.2: disasm --count N (first N instructions) ---


def test_disasm_count_shows_first_n_instructions(fake_transport, capsys):
    # disasm text is one instruction per line, so `--count 2` is the first two.
    fake_transport({"disasm": {"ok": True, "result": {"text": "aaa\nbbb", "total_lines": 4, "line_range": {"start": 1, "end": 2}}}})
    rc = bn.cli.main(["disasm", "0x1000", "--target", "active", "--count", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "// lines 1-2 of 4" in out
    assert "aaa" in out and "bbb" in out
    assert "ccc" not in out and "ddd" not in out


def test_disasm_count_caps_at_total(fake_transport, capsys):
    fake_transport({"disasm": {"ok": True, "result": {"text": "aaa\nbbb", "total_lines": 2, "line_range": {"start": 1, "end": 2}}}})
    rc = bn.cli.main(["disasm", "0x1000", "--target", "active", "--count", "9"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "// lines 1-2 of 2" in out
    assert "aaa" in out and "bbb" in out


def test_disasm_count_and_lines_mutually_exclusive(capsys):
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["disasm", "0x1000", "--target", "active", "--count", "2", "--lines", "1:3"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_disasm_count_rejects_non_positive(capsys):
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["disasm", "0x1000", "--target", "active", "--count", "0"])
    assert exc.value.code == 2


# --- #314: disasm --linear (arbitrary mapped address) ---


def test_disasm_linear_passes_count_to_bridge_and_renders_note(fake_transport, capsys):
    calls = fake_transport({"disasm": {"ok": True, "result": {
        "linear": True, "function": None, "address": "0x402020",
        "note": "linear disassembly of 2 instructions from 0x402020 (not function-bounded)",
        "text": "00402020  48 89 e5         mov rbp, rsp\n00402023  c3               ret",
    }}})
    rc = bn.cli.main(["disasm", "0x402020", "--target", "active", "--linear", "2"])
    assert rc == 0
    # the count reaches the bridge (linear walk happens bridge-side)
    assert calls[-1]["params"] == {"identifier": "0x402020", "linear": 2}
    out = capsys.readouterr().out
    assert "// bn: linear disassembly of 2 instructions" in out
    assert "mov rbp, rsp" in out and "ret" in out


def test_disasm_linear_defaults_count_when_flag_given_alone(fake_transport):
    calls = fake_transport({"disasm": {"ok": True, "result": {
        "linear": True, "function": None, "address": "0x402020", "note": "n", "text": "t"}}})
    rc = bn.cli.main(["disasm", "0x402020", "--target", "active", "--linear"])
    assert rc == 0
    assert calls[-1]["params"] == {"identifier": "0x402020", "linear": 32}


def test_disasm_linear_works_in_json_format(fake_transport, capsys):
    # unlike --count/--lines (text-only client slicing), --linear is a bridge mode
    # and must work in JSON.
    fake_transport({"disasm": {"ok": True, "result": {
        "linear": True, "function": None, "address": "0x402020", "note": "n",
        "text": "t", "instructions": [{"address": "0x402020", "text": "ret"}]}}})
    rc = bn.cli.main(["disasm", "0x402020", "--target", "active", "--linear", "2", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    result = payload.get("result", payload)
    assert result["linear"] is True
    assert result["instructions"][0]["text"] == "ret"


def test_disasm_linear_snap_flag_reaches_bridge(fake_transport):
    # #550: --snap-to-instruction threads through to the bridge as a param.
    calls = fake_transport({"disasm": {"ok": True, "result": {
        "linear": True, "function": None, "address": "0x402020", "note": "n", "text": "t"}}})
    rc = bn.cli.main(["disasm", "0x402020", "--target", "active", "--linear", "2",
                      "--snap-to-instruction"])
    assert rc == 0
    assert calls[-1]["params"] == {"identifier": "0x402020", "linear": 2,
                                   "snap_to_instruction": True}


def test_disasm_snap_requires_linear(capsys):
    # #550: --snap-to-instruction only makes sense with --linear.
    rc = bn.cli.main(["disasm", "sub_401000", "--target", "active", "--snap-to-instruction"])
    assert rc == 2
    assert "--snap-to-instruction applies only to --linear" in capsys.readouterr().err


def test_disasm_linear_and_count_mutually_exclusive(capsys):
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["disasm", "0x1000", "--target", "active", "--linear", "4", "--count", "2"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_disasm_linear_rejects_non_positive(capsys):
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["disasm", "0x1000", "--target", "active", "--linear", "0"])
    assert exc.value.code == 2


def test_disasm_limit_is_alias_for_count(fake_transport, capsys):
    # #312: disasm accepts --limit as an alias for --count (first N instructions),
    # matching xrefs/strings/function list.
    fake_transport({"disasm": {"ok": True, "result": {"text": "aaa\nbbb", "total_lines": 4, "line_range": {"start": 1, "end": 2}}}})
    rc = bn.cli.main(["disasm", "0x1000", "--target", "active", "--limit", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "// lines 1-2 of 4" in out
    assert "aaa" in out and "bbb" in out
    assert "ccc" not in out and "ddd" not in out


def test_disasm_limit_and_lines_are_mutually_exclusive(capsys):
    # --limit aliases --count, which is mutually exclusive with --lines. Assert
    # the mutex message names --count/--limit -- proves --limit actually joined
    # the group (a bare "exit 2" would also pass if --limit were unrecognized).
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["disasm", "0x1000", "--target", "active", "--limit", "2", "--lines", "1:3"])
    assert exc.value.code == 2
    assert "not allowed with argument --count/--limit" in capsys.readouterr().err


# --- #291.3: function search auto-retries a metacharacter query as regex ---


def _literal_zero_regex_match(op, *, params=None, target=None, timeout=30.0,
                              instance_id=None, spawn_missing_named=False, resolved=False, **kwargs):
    """A fake search backend: a literal (regex=False) search of an alternation
    matches nothing; the same query as a regex matches three functions."""
    if op == "list_targets":
        return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "a.bndb"}]}
    if op == "search_functions":
        if params.get("regex"):
            fns = [{"name": n, "address": a} for n, a in
                   (("Parse", "0x1000"), ("Process", "0x2000"), ("Decode", "0x3000"))]
            return {"ok": True, "result": {"kind": "functions", "items": fns,
                                           "total": 3, "offset": 0, "limit": 100,
                                           "returned": 3, "has_more": False}}
        return {"ok": True, "result": {"kind": "functions", "items": [], "total": 0,
                                       "offset": 0, "limit": 100, "returned": 0,
                                       "has_more": False}}
    raise AssertionError(f"unexpected op: {op}")


def test_function_search_auto_retries_as_regex_when_literal_empty(monkeypatch, capsys):
    monkeypatch.setattr(bn.cli, "send_request", _literal_zero_regex_match)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["function", "search", "Parse|Process|Decode"])
    assert rc == 0
    out, err = capsys.readouterr()
    # the regex matches are shown...
    assert "Parse" in out and "Process" in out and "Decode" in out
    # ...and the auto-retry is disclosed on stderr so it isn't a silent switch.
    assert "Parse|Process|Decode" in err
    assert "regex" in err.lower()


@pytest.mark.parametrize("survey", ["--all-targets", "--all-instances"])
@pytest.mark.parametrize("mode", [[], ["--count"], ["--word"], ["--exact"], ["--regex"]])
def test_function_search_survey_matches_single_read(monkeypatch, capsys, survey, mode):
    """#1151: a survey of one view must answer the same question as -t."""
    monkeypatch.setattr(bn.cli, "list_instances", lambda: [types.SimpleNamespace(instance_id="demo")])
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    searches = []

    def send(op, *, params, instance_id=None, target=None, **kwargs):
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "view"}]}
        assert op == "search_functions" and target == "view" and instance_id == "demo"
        searches.append(params)
        matches = params["regex"] and params["query"] == "Parse|Render"
        if params.get("count_only"):
            return {"ok": True, "result": {"count": int(matches), "total": int(matches)}}
        items = [{"name": "Render", "address": "0x1000"}] if matches else []
        return {"ok": True, "result": {"kind": "functions", "items": items, "total": len(items)}}

    monkeypatch.setattr(bn.cli, "send_request", send)
    query = "Missing|Absent" if "--regex" in mode else "Parse|Render"
    cmd = ["function", "search", query, "--format", "json", *mode]
    assert bn.cli.main([*cmd, "-i", "demo", "-t", "view"]) == 0
    single, single_err = capsys.readouterr()
    ordinary = searches.copy()
    searches.clear()
    route = ["-i", "demo"] if survey == "--all-targets" else []
    assert bn.cli.main([*cmd, survey, *route]) == 0
    out, err = capsys.readouterr()
    row, = json.loads(out)["instances"]
    assert row["result"] == json.loads(single)
    assert searches == ordinary
    retried = not mode or mode == ["--count"]
    assert row["result"]["regex_fallback"] is retried
    assert row["result"]["total"] == int(retried)
    assert len(searches) == (2 if retried else 1)
    if "--count" in mode:
        assert row["result"]["count"] == 1
    assert err == single_err.replace("note: ", "note: instance demo, target view: ")
    assert ("retried as a regex" if retried else "no regex fallback was attempted") in err


def test_function_search_survey_mixes_literal_retry_and_failure(monkeypatch, capsys):
    targets = ["hit", "retry", "failed", "empty"]

    def send(op, *, params, target=None, **kwargs):
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": t} for t in targets]}
        if target == "hit":
            assert not params["regex"]
            return {"ok": True, "result": {"count": 1, "total": 1}}
        if not params["regex"]:
            return {"ok": True, "result": {"count": 0, "total": 0}}
        if target == "failed":
            raise bn.cli.BridgeError("search unavailable")
        count = 3 if target == "retry" else 0
        return {"ok": True, "result": {"count": count, "total": count}}

    monkeypatch.setattr(bn.cli, "send_request", send)
    assert bn.cli.main(["function", "search", "Parse|Render", "--all-targets",
                        "--count", "--format", "json"]) == 0
    out, err = capsys.readouterr()
    survey = json.loads(out)
    assert survey["ok_count"] == 3
    assert [r["target"] for r in survey["instances"]] == targets
    hit, retry, failed, empty = survey["instances"]
    assert hit["result"] == {"count": 1, "total": 1}
    assert retry["result"] == {"count": 3, "total": 3, "regex_fallback": True}
    assert not failed["ok"] and "search unavailable" in failed["error"]
    assert empty["result"] == {"count": 0, "total": 0, "regex_fallback": True}
    assert [line.split(": ")[1] for line in err.splitlines()] == ["target retry", "target empty"]


@pytest.mark.parametrize("query", [
    "Name[",
    "Parse{4294967296}",
    pytest.param("Parse{" + "9" * 5000 + "}", id="long-repeat"),
    pytest.param("(" * 1000 + "Parse" + ")" * 1000, id="nested-groups"),
])
def test_function_search_invalid_pattern_only_fails_literal_misses(monkeypatch, capsys, query):
    instances = [types.SimpleNamespace(instance_id=i) for i in ("literal", "miss")]
    monkeypatch.setattr(bn.cli, "list_instances", lambda: instances)

    def send(op, *, params, instance_id, target, **kwargs):
        assert not params["regex"]
        count = int(instance_id == "literal")
        return {"ok": True, "result": {"count": count, "total": count}}

    monkeypatch.setattr(bn.cli, "send_request", send)
    cmd = ["function", "search", query, "-t", "view", "--count"]
    assert bn.cli.main([*cmd, "-i", "miss"]) == 2
    single_err = capsys.readouterr().err
    assert "invalid regex-like" in single_err and "--exact" in single_err

    assert bn.cli.main([*cmd, "--all-instances", "--format", "json"]) == 0
    out, err = capsys.readouterr()
    hit, miss = json.loads(out)["instances"]
    assert hit["result"]["count"] == 1 and hit["instance"] == "literal"
    assert miss["target"] == "view" and miss["instance"] == "miss"
    assert not miss["ok"] and "invalid regex-like" in miss["error"]
    assert "retried" not in err


@pytest.mark.parametrize("timeout,remaining", [("5", 2.0), ("3", 0.0), ("off", None)])
def test_function_search_survey_retry_spends_only_remaining_budget(
        monkeypatch, capsys, timeout, remaining):
    now = 100.0
    monkeypatch.setenv("BN_REQUEST_TIMEOUT", timeout)
    monkeypatch.setattr(bn.cli, "time", types.SimpleNamespace(monotonic=lambda: now))
    retries = []

    def send(op, *, params, **kwargs):
        nonlocal now
        if op == "search_functions":
            if params["regex"]:
                retries.append((kwargs["resolved"], kwargs["timeout"]))
            else:
                now += 3.0
        return _literal_zero_regex_match(op, params=params, **kwargs)

    monkeypatch.setattr(bn.cli, "send_request", send)
    rc = bn.cli.main(["function", "search", "Parse|Process|Decode", "--all-targets"])
    out, err = capsys.readouterr()
    if remaining == 0:
        assert rc == 2 and not retries
        assert "BN_REQUEST_TIMEOUT" in out
    else:
        assert rc == 0 and retries == [(True, remaining)]
        assert "Process" in out
        assert 'target 1:1:1: "Parse|Process|Decode"' in err


def test_function_search_no_retry_when_literal_matches(monkeypatch, capsys):
    """A metachar query that DOES match literally must not be re-run as regex."""
    seen = []

    def fake(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "a.bndb"}]}
        if op == "search_functions":
            seen.append(bool(params.get("regex")))
            return {"ok": True, "result": {"kind": "functions",
                                           "items": [{"name": "a(b)", "address": "0x10"}],
                                           "total": 1, "offset": 0, "limit": 100,
                                           "returned": 1, "has_more": False}}
        raise AssertionError(op)

    monkeypatch.setattr(bn.cli, "send_request", fake)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["function", "search", "a(b)"])
    assert rc == 0
    assert seen == [False]  # literal only; no regex retry
    _, err = capsys.readouterr()
    assert "retried" not in err.lower()


def test_function_search_word_mode_does_not_retry_as_regex(monkeypatch, capsys):
    """#694 item 7: --word is an explicit match mode (an escaped, boundary-
    anchored literal match -- see read_listing._search_functions), not a
    request for pattern matching. A zero-hit `--word 'foo.bar'` must not
    silently retry as the raw regex `foo.bar` (which could then match
    `fooXbar`). The same metachar query WITHOUT --word still auto-retries."""
    seen = []

    def fake(op, *, params=None, target=None, timeout=30.0, instance_id=None,
             spawn_missing_named=False, resolved=False, **kwargs):
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "a.bndb"}]}
        if op == "search_functions":
            seen.append(dict(params))
            return {"ok": True, "result": {"kind": "functions", "items": [], "total": 0,
                                           "offset": 0, "limit": 100, "returned": 0,
                                           "has_more": False}}
        raise AssertionError(op)

    monkeypatch.setattr(bn.cli, "send_request", fake)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["function", "search", "foo.bar", "--word", "--format", "json"])

    assert rc == 0
    # Only one request was ever sent (no regex-fallback retry).
    assert len(seen) == 1
    assert seen[0]["word"] is True
    assert seen[0]["regex"] is False
    out, err = capsys.readouterr()
    data = json.loads(out)
    # `regex_fallback: False` (the "no retry was attempted" marker, distinct
    # from a retry that happened) and no second request in `seen`.
    assert data.get("regex_fallback") is False
    assert "no regex fallback was attempted" in err
    assert "retried as" not in err

    # The same query WITHOUT --word still auto-retries as regex (contrast).
    monkeypatch.setattr(bn.cli, "send_request", _literal_zero_regex_match)
    rc = bn.cli.main(["function", "search", "Parse|Process|Decode", "--format", "json"])
    assert rc == 0
    _, err2 = capsys.readouterr()
    assert "regex" in err2.lower()


def test_function_search_rejects_invalid_regex_like_literal(monkeypatch, capsys):
    seen = []

    def fake(op, *, params=None, target=None, timeout=30.0, instance_id=None,
             spawn_missing_named=False):
        if op == "list_targets":
            return {
                "ok": True,
                "result": [{"target_id": "1:1:1", "selector": "a.bndb"}],
            }
        if op == "search_functions":
            seen.append(bool(params.get("regex")))
            return {
                "ok": True,
                "result": {
                    "kind": "functions",
                    "items": [],
                    "total": 0,
                    "offset": 0,
                    "limit": 100,
                    "returned": 0,
                    "has_more": False,
                },
            }
        raise AssertionError(op)

    monkeypatch.setattr(bn.cli, "send_request", fake)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["function", "search", "func[("])

    assert rc == 2
    assert seen == [False]
    assert "invalid regex-like" in capsys.readouterr().err


# --- #291.3 review (M1): JSON consumers get an in-band regex-fallback marker ---


@pytest.mark.parametrize("query", ["Parse|Process|Decode", "Parse.Process"])
def test_function_search_json_marks_regex_fallback(monkeypatch, capsys, query):
    """An agent reading --format json on stdout (and not stderr) must be able to
    tell the result set came from a regex fallback, not a literal match -- so the
    retry adds an in-band `regex_fallback` marker (#291.3 review M1)."""
    monkeypatch.setattr(bn.cli, "send_request", _literal_zero_regex_match)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["function", "search", query, "--format", "json"])
    assert rc == 0
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert data.get("regex_fallback") is True
    assert data.get("total") == 3


def test_search_artifact_identifies_the_regex_retry_not_the_literal_request(
    monkeypatch, tmp_path, capsys
):
    def search(op, **kwargs):
        response = _literal_zero_regex_match(op, **kwargs)
        response["instance"] = "retry" if kwargs["params"].get("regex") else "initial"
        return response

    monkeypatch.setattr(bn.cli, "send_request", search)
    out = tmp_path / "matches.json"
    assert bn.cli.main(["function", "search", "Parse|Decode", "-t", "demo.bin",
                        "--out", str(out), "--format", "json"]) == 0
    assert json.loads(out.read_text())["regex_fallback"] is True
    assert json.loads(capsys.readouterr().out)["instance"] == "retry"


def test_function_search_dot_retries_after_nonzero_literal_subset(
    monkeypatch, capsys
):
    seen = []

    def fake(op, *, params=None, target=None, timeout=30.0, instance_id=None,
             spawn_missing_named=False, resolved=False, **kwargs):
        if op == "list_targets":
            return {
                "ok": True,
                "result": [{"target_id": "1:1:1", "selector": "a.bndb"}],
            }
        if op == "search_functions":
            is_regex = bool(params.get("regex"))
            seen.append(is_regex)
            names = ["first", "second"] if is_regex else ["literal.dot"]
            items = [
                {"name": name, "address": hex(index + 0x1000)}
                for index, name in enumerate(names)
            ]
            return {
                "ok": True,
                "result": {
                    "kind": "functions",
                    "items": items,
                    "total": len(items),
                    "offset": 0,
                    "limit": 100,
                    "returned": len(items),
                    "has_more": False,
                },
            }
        raise AssertionError(op)

    monkeypatch.setattr(bn.cli, "send_request", fake)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(["function", "search", ".", "--format", "json"])

    assert rc == 0
    assert seen == [False, True]
    payload = json.loads(capsys.readouterr().out)
    assert payload["regex_fallback"] is True
    assert payload["total"] == 2


def test_function_search_plain_zero_marks_no_fallback(monkeypatch, capsys):
    def fake(op, *, params=None, target=None, timeout=30.0, instance_id=None,
             spawn_missing_named=False):
        if op == "list_targets":
            return {
                "ok": True,
                "result": [{"target_id": "1:1:1", "selector": "a.bndb"}],
            }
        if op == "search_functions":
            return {
                "ok": True,
                "result": {
                    "kind": "functions",
                    "items": [],
                    "total": 0,
                    "offset": 0,
                    "limit": 100,
                    "returned": 0,
                    "has_more": False,
                },
            }
        raise AssertionError(op)

    monkeypatch.setattr(bn.cli, "send_request", fake)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})

    rc = bn.cli.main(
        ["function", "search", "NoSuchLiteral", "--format", "json"]
    )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["regex_fallback"] is False


def test_function_search_json_no_marker_when_literal_matches(monkeypatch, capsys):
    """No retry -> no marker; a normal literal search stays a clean envelope."""
    def fake(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "a.bndb"}]}
        if op == "search_functions":
            return {"ok": True, "result": {"kind": "functions",
                                           "items": [{"name": "plain", "address": "0x10"}],
                                           "total": 1, "offset": 0, "limit": 100,
                                           "returned": 1, "has_more": False}}
        raise AssertionError(op)

    monkeypatch.setattr(bn.cli, "send_request", fake)
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    rc = bn.cli.main(["function", "search", "plain", "--format", "json"])
    assert rc == 0
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert "regex_fallback" not in data


# --- #291.2 review (m2): --count error names --count, not --lines ---


def test_disasm_count_on_empty_disasm_reports_one_indexed_range(monkeypatch, capsys):
    from bn.transport import BridgeError

    def fail(*args, **kwargs):
        raise BridgeError(
            "disasm line range 1:5 is outside the 1:0 listing; "
            "these are 1-indexed line numbers, not addresses"
        )

    monkeypatch.setattr(bn.cli, "send_request", fail)
    rc = bn.cli.main(["disasm", "0x1000", "--target", "active", "--count", "5"])
    assert rc == 2
    _, err = capsys.readouterr()
    assert "1-indexed line numbers, not addresses" in err


# --- #653 dogfood papercuts -------------------------------------------------

def test_il_accepts_level_as_view_alias_653(fake_transport, capsys):
    """#653.2: `--view {hlil,mlil,llil}` collides with "view" as BinaryView /
    `view id` -- how `target list` and every -t help string use the word -- so
    `--level` is the natural first guess and used to hard-error."""
    calls = fake_transport({"il": {"ok": True, "result": {"text": "1 @ 0x401000  nop"}}})
    assert bn.cli.main(["il", "sub_401000", "--level", "mlil", "--target", "active"]) == 0
    assert calls[-1]["params"]["view"] == "mlil"
    assert bn.cli.main(["il", "sub_401000", "--view", "llil", "--target", "active"]) == 0
    assert calls[-1]["params"]["view"] == "llil"


def test_function_list_named_unnamed_filters_653(fake_transport):
    """#653.4: "how much of this binary is still sub_*?" is THE sizing question on a
    stripped target, and `function search --regex '^sub_' --count` cannot negate --
    three agents dumped the full list and post-processed it with jq/python."""
    calls = fake_transport({"list_functions": {"ok": True, "result": {
        "items": [], "total": 0, "offset": 0, "limit": 100, "returned": 0,
        "has_more": False}}})
    assert bn.cli.main(["function", "list", "--unnamed", "--target", "active"]) == 0
    assert calls[-1]["params"]["named"] is False
    assert bn.cli.main(["function", "list", "--named", "--target", "active"]) == 0
    assert calls[-1]["params"]["named"] is True
    # Neither flag: the param is absent, so both partitions are listed.
    assert bn.cli.main(["function", "list", "--target", "active"]) == 0
    assert "named" not in calls[-1]["params"]


def test_function_list_named_and_unnamed_are_mutually_exclusive_653():
    parser = bn.cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["function", "list", "--named", "--unnamed"])


def test_function_info_blocks_lists_ranges_653(fake_transport, capsys):
    """#653.10: `--lines` slices a decompile blindly because the line numbers are
    unknowable until AFTER the full decompile -- so a 565-block / 6324-line
    dispatcher forced every downstream question into grep/sed over a local file."""
    calls = fake_transport({"function_info": {"ok": True, "result": {
        "function": {"name": "dispatch", "address": "0x401000"},
        "prototype": "void dispatch(uint32_t cmd)",
        "size": 0x5c00, "xref_count": 3,
        "blocks": [
            {"index": 0, "start": "0x401000", "end": "0x401020", "length": 0x20,
             "outgoing": ["0x401020", "0x401100"], "incoming": []},
            {"index": 1, "start": "0x401020", "end": "0x401040", "length": 0x20,
             "outgoing": [], "incoming": ["0x401000"]},
        ]}}})
    rc = bn.cli.main(["function", "info", "dispatch", "--blocks", "--format", "text",
                      "--target", "active"])
    assert rc == 0
    assert calls[-1]["params"] == {"identifier": "dispatch", "blocks": True}
    out = capsys.readouterr().out
    assert "basic blocks: 2" in out
    assert "0x401000..0x401020" in out
    assert "0x401100" in out          # the edge, so the next region is targetable
    # rows are address-ordered; `blk N` is BN's CFG block index, labelled so the
    # out-of-order numbering doesn't read as a sort bug.
    assert "blk0" in out


def test_function_info_omits_blocks_by_default_653(fake_transport, capsys):
    calls = fake_transport({"function_info": {"ok": True, "result": {
        "function": {"name": "dispatch", "address": "0x401000"},
        "prototype": "void dispatch()", "size": 16, "xref_count": 0}}})
    assert bn.cli.main(["function", "info", "dispatch", "--target", "active"]) == 0
    assert calls[-1]["params"]["blocks"] is False
    assert "basic blocks" not in capsys.readouterr().out
# --- function cfg -------------------------------------------------------------


_CFG_RESULT = {
    "ok": True,
    "result": {
        "kind": "cfg",
        "function": {"name": "process_packet", "address": "0x401000"},
        "view": "asm",
        "blocks": [
            {"start": "0x401000",
             "insns": [{"address": "0x401000", "text": "cmp eax, 0x0"},
                       {"address": "0x401004", "text": "je 0x401010"}],
             "edges": [{"to": "0x401010", "branch_type": "TrueBranch"},
                       {"to": "0x401008", "branch_type": "FalseBranch"}]},
            {"start": "0x401010",
             "insns": [{"address": "0x401010", "text": "ret"}],
             "edges": []},
        ],
        "warnings": [],
    },
}


def test_function_cfg_slices_by_block_and_names_the_flag(fake_transport, capsys):
    # the graph is sliced bridge-side, the text says which slice it is,
    # and `--estimate-output` names the flag that bounds it -- not `--out`.
    page = {"ok": True, "result": {
        "kind": "cfg", "function": {"name": "dispatch", "address": "0x401000"},
        "view": "asm", "warnings": [],
        "blocks": [{"start": "0x401010", "insns": [{"address": "0x401010", "text": "nop"}],
                    "edges": []}],
        "total_blocks": 9, "matched_blocks": 4, "offset": 1, "limit": 1,
        "address_window": ["0x401000", "0x402000"],
        "returned": 1, "has_more": True}}
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "cfg": page,
    })

    assert bn.cli.main(["function", "cfg", "dispatch", "--offset", "1", "--limit", "1",
                        "--address-window", "0x401000:0x402000"]) == 0
    assert calls[-1]["params"] == {"identifier": "dispatch", "view": "asm", "offset": 1,
                                   "limit": 1, "address_window": "0x401000:0x402000"}
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("// showing 1 block(s) from offset 1 of 4 in window "
                           "0x401000:0x402000 (function has 9)")
    assert "--offset 2" in last

    assert bn.cli.main(["function", "cfg", "dispatch", "--estimate-output"]) == 0
    [rerun] = [line for line in capsys.readouterr().out.splitlines()
               if line.startswith("rerun: ")]
    assert "--limit" in rerun and "--address-window" in rerun


@pytest.mark.parametrize("bounds", [
    ["--offset", "0"], ["--offset", "1"], ["--limit", "1"],
    ["--address-window", "0x401000:0x401008"],
])
def test_function_cfg_refuses_unsliced_old_bridge_response(fake_transport, capsys, tmp_path, bounds):
    fake_transport({"cfg": _CFG_RESULT})
    output = tmp_path / "page.json"
    rc = bn.cli.main(["function", "cfg", "process_packet", "--target", "active",
                      "--format", "json", "--out", str(output), *bounds])
    captured = capsys.readouterr()
    assert rc == 2 and "restart the bridge" in captured.err + captured.out
    assert not output.exists() and "TrueBranch" not in captured.out


def test_function_cfg_builds_request_and_renders_blocks(fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "cfg": _CFG_RESULT,
    })

    rc = bn.cli.main(["function", "cfg", "process_packet"])

    assert rc == 0
    assert [call["op"] for call in calls] == ["list_targets", "cfg"]
    assert calls[1]["params"] == {"identifier": "process_packet", "view": "asm"}
    out = capsys.readouterr().out
    assert "process_packet @ 0x401000" in out
    assert "block 0x401000" in out
    assert "0x401004  je 0x401010" in out
    assert "-> 0x401010 [TrueBranch]" in out
    assert "block 0x401010" in out


def test_function_cfg_forwards_view_and_renders_warnings(fake_transport, capsys):
    empty = {
        "ok": True,
        "result": {"kind": "cfg", "function": {"name": "stub", "address": "0x401000"},
                   "view": "mlil", "blocks": [],
                   "warnings": ["mlil is not available for this function"]},
    }
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "cfg": empty,
    })

    rc = bn.cli.main(["function", "cfg", "stub", "--view", "mlil"])

    assert rc == 0
    assert calls[1]["params"] == {"identifier": "stub", "view": "mlil"}
    out = capsys.readouterr().out
    assert "mlil is not available" in out


def test_function_cfg_rejects_unknown_view(fake_transport, capsys):
    fake_transport({})
    with pytest.raises(SystemExit):
        bn.cli.main(["function", "cfg", "main", "--view", "llil"])
    err = capsys.readouterr().err
    assert "llil" in err and "invalid choice" in err


# --- decimal disclosure: text and JSON must say the same thing ------------

def _real_bridge_cli(monkeypatch):
    """Route `bn.cli.send_request` through the REAL bridge dispatch over a
    parse_packet @ 0x401000..0x401040 view, so a decimal request genuinely
    exercises `_containment_meta` instead of a canned transport payload."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fn = _FakeFunction(0x401000, "parse_packet")
    fn.basic_blocks = [_FakeBasicBlock(0x401000, 0x401040)]
    bv = _FakeBV(functions=[fn])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False, **kwargs):
        return {"ok": True, "result": instance._dispatch_on_main(op, params or {}, target)}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)


DECIMAL_SURFACE_ARGV = [
    pytest.param(["decompile", "{ident}"], id="decompile"),
    pytest.param(["function", "info", "{ident}"], id="function_info"),
    pytest.param(["proto", "get", "{ident}"], id="proto_get"),
    pytest.param(["local", "list", "{ident}"], id="local_list"),
    pytest.param(["il", "{ident}"], id="il"),
    pytest.param(["disasm", "{ident}"], id="disasm"),
]


@pytest.mark.parametrize("argv", DECIMAL_SURFACE_ARGV)
def test_decimal_interior_json_and_text_agree(monkeypatch, capsys, argv):
    # JSON carries the documented three-key envelope...
    _real_bridge_cli(monkeypatch)
    base = [part.format(ident="4198416") for part in argv]
    assert bn.cli.main([*base, "--target", "active", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["resolved_from"] == {
        "requested_address": "0x401010",
        "offset": "+0x10",
        "input_format": "decimal",
    }

    # ...and text mode discloses BOTH facts it encodes: the containment hit and
    # that a digit-only token was read as an address. Text used to drop the
    # decimal half entirely, so an agent in the default mode never saw the
    # disclosure the skill promises.
    assert bn.cli.main([*base, "--target", "active"]) == 0
    out = capsys.readouterr().out
    assert "0x401010" in out and "is inside parse_packet @ 0x401000 (+0x10)" in out
    assert "decimal" in out


@pytest.mark.parametrize("argv", DECIMAL_SURFACE_ARGV)
def test_decimal_exact_start_json_and_text_agree(monkeypatch, capsys, argv):
    _real_bridge_cli(monkeypatch)
    base = [part.format(ident="4198400") for part in argv]
    assert bn.cli.main([*base, "--target", "active", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["resolved_from"] == {
        "requested_address": "0x401000",
        "offset": "+0x0",
        "input_format": "decimal",
    }

    assert bn.cli.main([*base, "--target", "active"]) == 0
    out = capsys.readouterr().out
    # offset +0x0 means the request named the exact start; text must not claim a
    # containment redirect it did not perform.
    assert "is inside" not in out
    assert "showing the containing function" not in out
    assert "decimal input resolved to 0x401000" in out


@pytest.mark.parametrize("identifier", ["0x401000", "parse_packet"])
@pytest.mark.parametrize("argv", DECIMAL_SURFACE_ARGV)
def test_exact_hex_and_name_stay_unannotated_end_to_end(monkeypatch, capsys, argv, identifier):
    _real_bridge_cli(monkeypatch)
    base = [part.format(ident=identifier) for part in argv]
    assert bn.cli.main([*base, "--target", "active", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "resolved_from" not in payload

    assert bn.cli.main([*base, "--target", "active"]) == 0
    out = capsys.readouterr().out
    assert "is inside" not in out and "decimal" not in out


def test_disasm_count_at_a_decimal_address_counts_from_that_address(monkeypatch, capsys):
    # At the exact start (decimal spelling) `--count` lists from the start; at
    # an interior address it lists from the instruction containing it.
    _real_bridge_cli(monkeypatch)
    assert bn.cli.main(
        ["disasm", "4198400", "--target", "active", "--count", "1"]
    ) == 0
    out = capsys.readouterr().out
    assert "listing from" not in out
    # The decimal spelling is still disclosed.
    assert "decimal input resolved to 0x401000" in out

    assert bn.cli.main(
        ["disasm", "4198416", "--target", "active", "--count", "1"]
    ) == 0
    interior = capsys.readouterr().out
    rows = [line for line in interior.splitlines() if line.startswith("0x")]
    assert len(rows) == 1
    assert 0x401000 < int(rows[0].split()[0], 16) <= 0x401010
    assert f"listing from {rows[0].split()[0]}" in interior


def test_decompile_text_warns_when_quick_loaded(fake_transport, capsys):
    # #820: a --quick decompile is unresolved-name Pseudo-C with `warnings: []`,
    # so text mode used to state nothing was degraded. The view-level state now
    # leads the body -- `analysis_skipped` is per-function and False here.
    fake_transport({"decompile": {"ok": True, "result": {
        "function": {"name": "sub_401000", "address": "0x401000"},
        "text": "int32_t sub_401000()\n{\n    return sub_401100();\n}",
        "warnings": [], "analysis_skipped": False,
        "analysis_state": "quick", "partial": True,
    }}})
    rc = bn.cli.main(["decompile", "sub_401000", "--target", "active"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "WARNING: target is quick-loaded; decompile is partial." in out
    assert "bn refresh" in out
    assert out.index("WARNING") < out.index("int32_t sub_401000()")

    # A fully-analyzed view says nothing extra: no spurious warning, and the body
    # is still first.
    fake_transport({"decompile": {"ok": True, "result": {
        "function": {"name": "sub_401000", "address": "0x401000"},
        "text": "int32_t sub_401000()\n{\n    return sub_401100();\n}",
        "warnings": [], "analysis_skipped": False,
        "analysis_state": "full", "partial": False,
    }}})
    rc = bn.cli.main(["decompile", "sub_401000", "--target", "active"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "WARNING" not in out
    assert out.startswith("int32_t sub_401000()")


_ARITY_ROW = {
    "code": "arity",
    "summary": "1 call(s) render the wrong argument count, marked inline: "
               "demo::Archive::open 1/3 @ 0x401598",
    "detail": "call arity: 1 call(s) render a different argument count than the call "
              "site passes: demo::Archive::open @ 0x401160 (call at 0x401598) renders 1 "
              "of 3 arguments. Read the real arguments with `bn callsites 0x401160 "
              "--within 0x401420 --context 4`; fix the callee with `bn proto set`.",
    "calls": [{"address": "0x401598", "rendered": 1, "expected": 3}],
}


def _decompile_with_warnings(fake_transport, warnings, rows=None):
    result = {
        "function": {"name": "save_record", "address": "0x401420"},
        "text": "void save_record()\n{\n    open(&f);  /* bn: +2 args not rendered: x1, x2 */\n}",
        "warnings": warnings, "analysis_skipped": False,
        "analysis_state": "full", "partial": False,
    }
    if rows is not None:
        result["warning_rows"] = rows
    fake_transport({"decompile": {"ok": True, "result": result}})


def test_decompile_text_prints_one_short_line_per_warning_1000(fake_transport, capsys):
    # #1000 item 1: text printed each warning's whole paragraph, so agents
    # filtered `^warning` and lost the dropped-argument findings with the
    # boilerplate. One tagged summary line each; the detail waits for --explain.
    _decompile_with_warnings(fake_transport, [_ARITY_ROW["detail"]], [_ARITY_ROW])
    assert bn.cli.main(["decompile", "save_record", "--target", "active"]) == 0
    out = capsys.readouterr().out
    assert f"warning[arity]: {_ARITY_ROW['summary']}" in out
    assert "bn callsites" not in out
    assert "(--explain: what each warning means and what to do)" in out

    assert bn.cli.main(["decompile", "save_record", "--target", "active", "--explain"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    head = lines.index(f"warning[arity]: {_ARITY_ROW['summary']}")
    # The detail follows, wrapped into short indented lines (agent harnesses
    # cut a long line at 768 bytes, before its advice), with the backticked
    # command kept whole on one line.
    detail_lines = []
    for line in lines[head + 1:]:
        if not line.startswith("  "):
            break
        detail_lines.append(line)
    assert len(detail_lines) > 1 and all(len(line) <= 122 for line in detail_lines)
    # The command carries this call's `--target` (#1045 review).
    routed = _ARITY_ROW["detail"].replace("`bn callsites", "`bn -t active callsites")
    assert " ".join(line.strip() for line in detail_lines) == routed
    assert any("`bn -t active callsites 0x401160 --within 0x401420 --context 4`" in line
               for line in detail_lines)
    assert "--explain:" not in out


def test_decompile_text_keeps_a_bare_string_warning_from_an_older_bridge_1000(
        fake_transport, capsys):
    _decompile_with_warnings(fake_transport, ["call arity: 1 call(s) render ..."])
    assert bn.cli.main(["decompile", "save_record", "--target", "active"]) == 0
    out = capsys.readouterr().out
    assert "warning: call arity: 1 call(s) render ..." in out
    # Nothing to explain: the line already is the whole warning.
    assert "--explain" not in out


# --- #768: --count refuses the ordering/paging flags it would ignore --------


@pytest.mark.parametrize("command, extra", [
    ("list", ["--sort", "size"]),
    ("list", ["--reverse"]),
    ("list", ["--limit", "5"]),
    ("list", ["--offset", "3"]),
    ("search", ["--sort", "size"]),
    ("search", ["--reverse"]),
    ("search", ["--limit", "2"]),
    ("search", ["--offset", "1"]),
])
def test_function_count_refuses_flags_it_would_ignore(fake_transport, capsys, command, extra):
    """#768: the --count branch returned before offset/limit/sort/reverse were
    read, so `--count --sort size --reverse --limit 5 --offset 3` was
    byte-identical to a bare `--count`."""
    calls = fake_transport()

    argv = ["function", command, "--target", "active", "--count", *extra]
    if command == "search":
        argv.append("main")
    rc = bn.cli.main(argv)

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "--count" in err
    assert extra[0] in err


def test_function_list_count_alone_still_counts(fake_transport):
    calls = fake_transport({"list_functions": {"ok": True, "result": {"kind": "functions", "count": 12, "total": 12}}})

    rc = bn.cli.main(["function", "list", "--target", "active", "--count", "--format", "json"])

    assert rc == 0
    assert calls[-1]["params"]["count_only"] is True


# --- #824: paged reads send offset even when it is 0 ------------------------


@pytest.mark.parametrize("argv, op", [
    (["function", "list"], "list_functions"),
    (["function", "search", "sub"], "search_functions"),
    (["callsites", "strcpy"], "callsites"),
])
def test_paged_reads_send_offset_zero(fake_transport, argv, op):
    """#824: function.py guarded `if args.offset:` while every sibling paged
    handler (strings, tag list, types) always sent it, so the two families
    disagreed about the wire shape for the same value."""
    calls = fake_transport({op: {"ok": True, "result": {"items": [], "total": 0}}})

    rc = bn.cli.main([*argv, "--target", "active", "--offset", "0", "--format", "json"])

    assert rc == 0
    assert calls[-1]["params"]["offset"] == 0

# --- #675 item 9: a data symbol is a KIND miss, not a name miss -----------


def _kind_probe_bridge(monkeypatch, sym_type="DataSymbol"):
    from _bridge_fakes import _FakeBV, _load_bridge
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(functions=[])

    sym = types.SimpleNamespace(
        address=0x404010, name="g_state",
        type=types.SimpleNamespace(name=sym_type))
    bv.get_symbol_by_raw_name = lambda text: sym if text == "g_state" else None
    bv.get_function_at = lambda addr: None
    return bridge, instance, bv


def test_function_info_on_a_data_symbol_names_the_kind_675(monkeypatch):
    """#675 item 9: the name RESOLVES -- there is a symbol -- it is just not
    a function. "Function not found" is true and useless: it reads as "no
    such name", so a caller asking about a data global was told to check the
    spelling of a name that exists.
    """
    bridge, instance, bv = _kind_probe_bridge(monkeypatch)

    with pytest.raises(RuntimeError) as excinfo:
        instance.ctx._find_function(bv, "g_state")

    msg = str(excinfo.value)
    assert "not a function" in msg
    assert "DataSymbol" in msg                 # the KIND, not a generic miss
    assert "0x404010" in msg                   # where it actually is
    # And the read that DOES answer, or the message is only a refusal.
    assert "data vars" in msg or "data symbols" in msg


def test_a_genuinely_absent_name_still_gets_the_spelling_hint_675(monkeypatch):
    """Must-not-fire twin: the kind-aware branch must not swallow the
    ordinary miss. A name with no symbol at all keeps the close-match hint,
    which is the more useful answer for a typo."""
    bridge, instance, bv = _kind_probe_bridge(monkeypatch)

    with pytest.raises(RuntimeError) as excinfo:
        instance.ctx._find_function(bv, "nosuchthing")

    msg = str(excinfo.value)
    assert "Function not found" in msg
    assert "not a function" not in msg


def test_a_symbol_whose_address_holds_a_function_still_resolves_675(monkeypatch):
    """The other twin, and the one that matters for regression: a symbol
    that DOES have a function at its address must still return the function
    rather than being reported as a kind miss."""
    bridge, instance, bv = _kind_probe_bridge(monkeypatch, sym_type="FunctionSymbol")
    marker = object()
    bv.get_function_at = lambda addr: marker if addr == 0x404010 else None

    assert instance.ctx._find_function(bv, "g_state") is marker


def test_the_lines_help_names_its_text_only_restriction_exactly_where_it_applies_675():
    """#675 item 3: `--lines` is refused under `--format json`, and the help
    said only "Show only lines START through END" -- the restriction was
    undocumented, so a caller met it as a runtime error.

    The assertion is a CORRESPONDENCE, not a string: every command whose
    handler calls `_require_text_format(args, "--lines")` must say so in the
    flag's help, and every command that does NOT must not -- `disasm
    --lines` works fine under json (it returns a `line_range` in the
    payload), so documenting a restriction there would be the
    wrong-explanation error, which is worse than the silence it replaces.
    """
    import inspect
    from bn.commands import function as fc

    source = inspect.getsource(fc)
    restricted = source.count('_require_text_format(args, "--lines")')
    documented = source.count("TEXT MODE ONLY")
    assert restricted >= 1
    assert documented == restricted, (
        f"{documented} help strings claim the text-only restriction but "
        f"{restricted} handlers enforce it -- the two must correspond, or the "
        f"help documents a rule some command does not have")


def test_disasm_lines_is_not_claimed_to_be_text_only_675(fake_transport):
    """The must-not-fire half, as behaviour rather than as source: `disasm
    --lines` under json must still reach the bridge, because that is the
    command whose help deliberately makes no such claim."""
    calls = fake_transport({"disasm": {"ok": True, "result": {
        "kind": "disasm", "function": {"name": "f", "address": "0x1000"},
        "lines": [], "line_range": {"start": 1, "end": 3}}}})

    rc = bn.cli.main(["disasm", "f", "--lines", "1:3", "--format", "json",
                      "--target", "active"])

    assert rc == 0
    assert calls[-1]["op"] == "disasm"


# ---------------------------------------------------------------------------
# #676 item 5: `bn decompile f1 f2 f3` -- several functions, one round trip
# ---------------------------------------------------------------------------


def _decompile_run(monkeypatch, argv, rows=None, requested=None, resolved=None):
    """Run *argv*, returning (exit_code, ops_sent, params_sent)."""
    import bn.cli

    ops: list[str] = []
    params: list[dict] = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0,
                          instance_id=None, spawn_missing_named=False, **kw):
        ops.append(op)
        params.append(dict(params or {})) if False else None
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "t.bin"}]}
        if op == "decompile_batch":
            body = rows if rows is not None else [
                {"identifier": "a", "ok": True, "decompiled": {"text": "int a(void){}"}},
            ]
            return {"ok": True, "result": {
                "kind": "decompile_batch",
                "requested": requested if requested is not None else len(body),
                "resolved": resolved if resolved is not None else sum(1 for r in body if r["ok"]),
                "functions": body,
            }}
        return {"ok": True, "result": {"text": "int a(void){}"}}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    code = bn.cli.main(argv)
    return code, ops


def test_several_identifiers_cost_exactly_one_bridge_request(monkeypatch):
    """The point of the feature, and the thing a bash for-loop cannot do.

    Three functions through a shell loop is three process spawns, three
    connects and three lock acquisitions. If this sent one request per
    identifier it would be a nicer-looking loop with the same cost, so the
    request COUNT is the acceptance, not the output shape.
    """
    code, ops = _decompile_run(
        monkeypatch, ["decompile", "a", "b", "c"],
        rows=[{"identifier": n, "ok": True, "decompiled": {"text": f"int {n}(void)"}}
              for n in ("a", "b", "c")],
    )
    assert code == 0
    assert ops.count("decompile_batch") == 1
    assert "decompile" not in ops


def test_one_identifier_keeps_the_singular_op_and_shape(monkeypatch):
    """`n=1` is NOT the batch with one row.

    Every existing caller, renderer and test reads `text` off the top level of
    a decompile reply. Routing the common case through the batch envelope to
    make the shape uniform would break all of them for a tidiness nobody asked
    for, so the singular path must stay singular.
    """
    code, ops = _decompile_run(monkeypatch, ["decompile", "a"])
    assert code == 0
    assert "decompile" in ops
    assert "decompile_batch" not in ops


def test_a_miss_keeps_its_slot_and_the_siblings_that_resolved(monkeypatch, capsys):
    """A typo in the third name must not discard the two that worked.

    That is the entire reason to batch rather than loop: the caller already
    paid the analysis cost for the functions that resolved, and a shell loop
    with `set -e` throws them away. The failed row renders IN PLACE, in the
    order asked for -- a miss that only appeared in a trailing tally would
    read as if that function had been skipped rather than attempted.
    """
    code, _ = _decompile_run(
        monkeypatch, ["decompile", "a", "b", "nope"],
        rows=[
            {"identifier": "a", "ok": True, "decompiled": {"text": "int a(void)"}},
            {"identifier": "b", "ok": True, "decompiled": {"text": "int b(void)"}},
            {"identifier": "nope", "ok": False, "error": "Function not found: nope"},
        ],
    )
    out = capsys.readouterr().out
    assert "int a(void)" in out and "int b(void)" in out
    assert "Function not found: nope" in out
    assert out.index("int b(void)") < out.index("Function not found: nope")
    assert "2 of 3 resolved" in out


def test_a_named_identifier_that_misses_fails_the_run(monkeypatch):
    """Exit 2, deliberately UNLIKE the `--all-*` fan-out's any-success rule.

    Fan-out surveys a population where a target legitimately lacks the thing
    asked for. Here every identifier was NAMED by the caller, so one that does
    not resolve is a mistake in the request -- and a zero exit would hide a
    typo behind the functions that happened to work.
    """
    code, _ = _decompile_run(
        monkeypatch, ["decompile", "a", "nope"],
        rows=[
            {"identifier": "a", "ok": True, "decompiled": {"text": "int a(void)"}},
            {"identifier": "nope", "ok": False, "error": "Function not found: nope"},
        ],
    )
    assert code == 2


def test_an_unreadable_tally_states_itself_rather_than_inventing_a_number(monkeypatch, capsys):
    """`resolved` in a shape no count reads out of must print `?`, not a
    plausible total derived from the rows this renderer can see.

    "2 of 2 resolved" computed locally would read byte-identically to a
    genuine full success while the bridge's own counter was unreadable, which
    is the #683 fabricated-zero harm wearing a different number.
    """
    _decompile_run(
        monkeypatch, ["decompile", "a", "b"],
        rows=[{"identifier": n, "ok": True, "decompiled": {"text": f"int {n}(void)"}}
              for n in ("a", "b")],
        resolved={"unreadable": True},
    )
    assert "? of 2 resolved" in capsys.readouterr().out


@pytest.mark.parametrize("flags", [[], ["--format", "json", "--summary"]])
def test_function_delete_compact_output_retains_observed_outcome(fake_transport, capsys, flags):
    message = ("Function is absent at the entry. Entry is now inside: host. "
               "No clean undo: BN retains a user override suppressing function creation here.")
    observed = {"function_removed": True, "function_at_entry": None,
                "bodies_containing_deleted_entry": [{"address": "0x1000", "name": "host"}],
                "reanalysis_completed": True, "clean_undo_available": False}
    calls = fake_transport({"function_delete": {"ok": True, "result": {
        "success": True, "committed": True, "preview": False, "rolled_back": False,
        "message": message, "affected_functions": [], "affected_types": [],
        "results": [{"op": "function_delete", "address": "0x1010", "status": "verified",
                     "message": message, "observed": observed}],
    }}})
    assert bn.cli.main(["function", "delete", "0x1010", "--target", "active", *flags]) == 0
    stdout, stderr = capsys.readouterr()
    assert calls[-1]["op"] == "function_delete"
    assert calls[-1]["params"] == {"address": "0x1010", "preview": False}
    assert stderr == ""
    if flags:
        assert json.loads(stdout)["function_deletions"] == [
            {"address": "0x1010", "message": message, "observed": observed}]
    else:
        assert message in stdout
        assert "function delete 0x1010" in stdout


@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_batch_decompile_refusal_rows_replay_all_operands(monkeypatch, tmp_path, capsys, shell):
    from bn.target_hint import format_multi_target_hint
    from test_bridge_dispatch import _shell_argv

    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    targets = [
        {"selector": "-odd'; *", "target_id": "9:1:1", "view_id": "1"},
        {"selector": "line\rbreak", "target_id": "9:2:2", "view_id": "2"},
    ]
    selectors = ("-odd'; *", "9:2:2")
    identifiers = ["entry one'; *", "-entry-two"]
    calls = []

    def send(op, *, target=None, params=None, instance_id=None, **kwargs):
        assert op == "decompile_batch"
        calls.append((target, params, instance_id))
        resolved = target in selectors
        functions = [
            {"identifier": identifier, "ok": resolved,
             **({"decompiled": {"text": f"int f{index}(void) {{}}"}}
                if resolved else
                {"error": format_multi_target_hint("Choose a target.", targets)})}
            for index, identifier in enumerate(params["identifiers"])
        ]
        return {"ok": True, "result": {
            "kind": "decompile_batch", "functions": functions,
            "requested": 2, "resolved": 2 if resolved else 0,
        }}

    monkeypatch.setattr(bn.cli, "send_request", send)
    assert bn.cli.main([
        "--instance=-demo", "decompile", "--targ=missing", "--addresses",
        "--", *identifiers,
    ]) == 2
    output = capsys.readouterr()
    assert output.err == ""
    commands = [line for line in output.out.splitlines() if line.startswith("  bn ")]
    assert len(commands) == 4  # Every target row, in both failed item listings.
    for line, expected in zip(commands, selectors * 2, strict=True):
        replay = _shell_argv(line, tmp_path, shell)
        parsed = bn.cli.build_parser().parse_args(replay)
        assert parsed.identifier == identifiers
        assert parsed.target == expected
        assert parsed.instance == "-demo"
        assert parsed.addresses is True
        assert bn.cli.main(replay) == 0
        replay_output = capsys.readouterr()
        assert replay_output.err == ""
        assert "2 of 2 resolved" in replay_output.out
        assert calls[-1][0] == expected
        assert calls[-1][1]["identifiers"] == identifiers
        assert calls[-1][2] == "-demo"


def test_decompile_routes_the_commands_its_warnings_print_1045(fake_transport, capsys):
    # #1045 review: `bn proto get 0x400750` from a decompile run with two
    # targets open exits 2 ("requires --target"). The warning prose -- text
    # summary, --explain detail and JSON `warnings` -- carries this call's
    # -i/-t, as callsites hints do.
    detail = ("call arity: ... Read a call's real arguments in its disassembly with "
              "`bn callsites 0x400750 --within 0x400900 --context 4`. "
              "`bn proto get 0x400750` shows the prototype BN has.")
    row = {"code": "string", "summary": "1 raw address ...; define with "
                                        "`bn data retype 0x400c98 'char[2]'`",
           "detail": detail}
    _decompile_with_warnings(fake_transport, [detail], [row])
    argv = ["-i", "inst1", "decompile", "start_listener", "-t", "regd"]
    assert bn.cli.main([*argv, "--explain"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "`bn -i inst1 -t regd data retype 0x400c98 'char[2]'`" in out
    assert "`bn -i inst1 -t regd proto get 0x400750`" in out
    assert "`bn -i inst1 -t regd callsites 0x400750 --within 0x400900 --context 4`" in out
    assert bn.cli.main([*argv, "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "`bn -i inst1 -t regd proto get 0x400750`" in payload["warnings"][0]


# ---------------------------------------------------------------------------
# #1042 item 3: `bn function info a b c` -- the decompile batch shape
# ---------------------------------------------------------------------------


def _info_row(name: str, address: str) -> dict:
    return {"identifier": name, "ok": True, "info": {
        "function": {"name": name, "address": address, "raw_name": name,
                     "display_name": name},
        "prototype": f"int32_t {name}()", "parameters": [], "locals": [],
        "xref_count": 1}}


def test_function_info_several_identifiers_is_one_request_with_rows_in_place_1042(
        fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo"}]},
        "function_info_batch": {"ok": True, "result": {
            "kind": "function_info_batch", "requested": 3, "resolved": 2, "functions": [
                _info_row("pick_mode", "0x400ae0"),
                {"identifier": "nosuch", "ok": False, "error": "Function not found: nosuch"},
                _info_row("fold_value", "0x400b60"),
            ]}},
    })

    code = bn.cli.main(["function", "info", "pick_mode", "nosuch", "fold_value", "--blocks"])

    assert code == 2, "a NAMED identifier that missed fails the run"
    assert [c["op"] for c in calls] == ["list_targets", "function_info_batch"]
    assert calls[1]["params"] == {"identifiers": ["pick_mode", "nosuch", "fold_value"],
                                  "blocks": True}
    out = capsys.readouterr().out
    assert out.index("pick_mode @ 0x400ae0") < out.index("error: Function not found: nosuch") \
        < out.index("fold_value @ 0x400b60")
    assert out.rstrip().endswith("2 of 3 resolved")


def test_function_info_one_identifier_keeps_the_singular_op_1042(fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo"}]},
        "function_info": {"ok": True, "result": _info_row("main", "0x4008c0")["info"]},
    })

    assert bn.cli.main(["function", "info", "main"]) == 0
    assert [c["op"] for c in calls] == ["list_targets", "function_info"]
    assert calls[1]["params"] == {"identifier": "main", "blocks": False}


# ---------------------------------------------------------------------------
# #1037 item 9: filtered counts are labelled as filtered
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flags, label", [
    ([], "Total functions: 28"),
    (["--named"], "Named functions: 16"),
    (["--unnamed"], "Unnamed (sub_*) functions: 16"),
    (["--min-size", "64"], "Matching functions: 16"),
])
def test_function_list_count_label_names_the_filter_1037(fake_transport, capsys, flags, label):
    total = 28 if not flags else 16
    fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo"}]},
        "list_functions": {"ok": True, "result": {"kind": "functions", "count": total,
                                                  "total": total}},
    })

    assert bn.cli.main(["function", "list", "--count", *flags]) == 0
    assert capsys.readouterr().out.strip() == label


def test_function_search_text_says_exact_matches_lead_1037(fake_transport, capsys):
    fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo"}]},
        "search_functions": {"ok": True, "result": {
            "kind": "functions", "total": 2, "offset": 0, "limit": 100, "returned": 2,
            "has_more": False, "exact_matches_first": 1, "items": [
                {"name": "main", "address": "0x4008c0"},
                {"name": "__libc_start_main", "address": "0x4007f0"}]}},
    })
    assert bn.cli.main(["function", "search", "main"]) == 0
    out = capsys.readouterr().out
    assert out.index("main") < out.index("__libc_start_main")
    assert "// 1 exact name match is listed first, then the other matches by address" in out


@pytest.mark.parametrize("flags, sent", [([], None), (["--sort", "address"], "address")])
def test_function_search_forwards_an_explicit_sort_even_when_it_is_address_1048(
        fake_transport, flags, sent):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo"}]},
        "search_functions": {"ok": True, "result": {
            "kind": "functions", "total": 0, "offset": 0, "limit": 100, "returned": 0,
            "has_more": False, "items": []}},
    })
    bn.cli.main(["function", "search", "main", *flags])
    assert calls[1]["params"].get("sort") == sent


def test_function_search_count_still_accepts_an_explicit_address_sort_1048(fake_transport):
    fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo"}]},
        "search_functions": {"ok": True, "result": {"kind": "functions", "count": 1,
                                                    "total": 1}},
    })
    assert bn.cli.main(["function", "search", "main", "--count", "--sort", "address"]) == 0

