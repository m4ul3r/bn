"""Tier-1 tests for the dataflow CLI handlers and text formatters.

No Binary Ninja required: the transport is monkeypatched, so these assert the
forwarded op/params and the text rendering of representative bridge results.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import bn.cli
import pytest

from bn.formatters import (
    _render_callgraph_text,
    _render_structured_il_text,
    _render_values_text,
)


def _fake(op_results):
    calls = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        calls.append({"op": op, "params": params, "target": target})
        if op == "list_targets":
            return {"ok": True, "result": [{"target_id": "1:1:1", "selector": "sample"}]}
        if op in op_results:
            return {"ok": True, "result": op_results[op]}
        raise AssertionError(f"unexpected op: {op}")

    return fake_send_request, calls


# --------------------------------------------------------------------------
# forwarding: each subcommand sends the right op + params
# --------------------------------------------------------------------------

def test_dataflow_defuse_forwards(monkeypatch, capsys):
    fake, calls = _fake({"defuse": {"function": {"name": "f", "address": "0x1"},
                                     "variable": {"ssa": "len#2", "name": "len", "type": "int"},
                                     "definition": {"address": "0x10", "op": "MLIL_SET_VAR_SSA", "text": "len#2 = len#1 + 4"},
                                     "uses": [], "is_phi": False, "phi_sources": [], "other_versions": []}})
    monkeypatch.setattr(bn.cli, "send_request", fake)
    rc = bn.cli.main(["dataflow", "defuse", "f", "--var", "len#2", "--target", "active"])
    assert rc == 0
    call = [c for c in calls if c["op"] == "defuse"][0]
    assert call["params"] == {"identifier": "f", "var": "len#2"}
    assert "len#2 = len#1 + 4" in capsys.readouterr().out


def test_dataflow_callgraph_forwards_flags(monkeypatch, capsys):
    fake, calls = _fake({"resolved_calls": {"function": {"name": "f", "address": "0x1"}, "callees": []}})
    monkeypatch.setattr(bn.cli, "send_request", fake)
    rc = bn.cli.main(["dataflow", "callgraph", "f", "--direction", "callees",
                      "--no-resolve-indirect", "--target", "active"])
    assert rc == 0
    call = [c for c in calls if c["op"] == "resolved_calls"][0]
    assert call["params"] == {"identifier": "f", "direction": "callees", "resolve_indirect": False}


def test_dataflow_values_forwards(monkeypatch, capsys):
    fake, calls = _fake({"possible_values": {"function": {"name": "f", "address": "0x1"},
                                             "at": "0x10", "expression": "x", "possible_values": None}})
    monkeypatch.setattr(bn.cli, "send_request", fake)
    rc = bn.cli.main(["dataflow", "values", "f", "--at", "0x10", "--target", "active"])
    assert rc == 0
    call = [c for c in calls if c["op"] == "possible_values"][0]
    assert call["params"] == {"identifier": "f", "at": "0x10"}


def test_structured_il_forwards_defaults(monkeypatch, capsys):
    fake, calls = _fake({"structured_il": {"function": {"name": "f", "address": "0x1"},
                                           "view": "mlil", "ssa": True, "instructions": []}})
    monkeypatch.setattr(bn.cli, "send_request", fake)
    rc = bn.cli.main(["function", "structured-il", "f", "--target", "active"])
    assert rc == 0
    call = [c for c in calls if c["op"] == "structured_il"][0]
    assert call["params"] == {"identifier": "f", "view": "mlil", "ssa": True}


# --------------------------------------------------------------------------
# formatter rendering
# --------------------------------------------------------------------------

def test_render_callgraph_unresolved_or_import():
    value = {
        "function": {"name": "dispatch", "address": "0x401200"},
        "callees": [{"call_addr": "0x40121a", "kind": "indirect", "dest_expr": "rdx#1",
                     "resolved": [], "resolution": "unresolved", "resolution_detail": "UndeterminedValue"}],
    }
    text = _render_callgraph_text(value)
    assert "indirect [rdx#1]" in text
    assert "UNRESOLVED (UndeterminedValue)" in text
    value["callees"][0]["resolved"] = [
        {"kind": "import", "address": "0x405020", "name": "_Z5readyv", "display_name": "ready"}]
    assert "resolved: ready (import) @0x405020" in _render_callgraph_text(value)
    assert "resolved: _Z5readyv (import)" in _render_callgraph_text(value, mangled=True)


def test_callgraph_indirect_import_preserves_linker_name(monkeypatch, capsys):
    from bn_agent_bridge.read_decompile import _pvs_targets

    symbol = SimpleNamespace(type=SimpleNamespace(name="ImportAddressSymbol"),
                             raw_name="_Z5readyv", name="ready", short_name="ready")
    bv = SimpleNamespace(get_symbol_at=lambda addr: symbol if addr == 0x405020 else None)
    pvs = SimpleNamespace(type=SimpleNamespace(name="ImportedAddressValue"), value=0x405020)
    result = {
        "kind": "callgraph",
        "function": {"name": "dispatch", "address": "0x401000"},
        "callees": [{"call_addr": "0x401020", "kind": "indirect", "dest_expr": "rdx#1",
                     "resolved": _pvs_targets(None, bv, pvs)}],
    }
    fake, _ = _fake({"resolved_calls": result})
    monkeypatch.setattr(bn.cli, "send_request", fake)
    args = ["dataflow", "callgraph", "dispatch", "--target", "active"]
    assert bn.cli.main(args) == 0
    assert "resolved: ready (import)" in capsys.readouterr().out
    assert bn.cli.main([*args, "--mangled"]) == 0
    assert "resolved: _Z5readyv (import)" in capsys.readouterr().out
    assert bn.cli.main([*args, "--format", "json"]) == 0
    target = json.loads(capsys.readouterr().out)["callees"][0]["resolved"][0]
    assert target["name"] == "_Z5readyv"
    assert target["display_name"] == "ready"


def test_render_callgraph_groups_direct_callees_and_callers_by_target_1037():
    # #1037 item 8: a constructor's 55 rows were 12 of one `operator delete`.
    # Text gives each distinct callee one row with its count and first sites,
    # in its demangled name; --per-site keeps every site; indirect calls stay
    # one row per site (each has its own expression and resolution).
    delete = {"address": "0x400700", "name": "_ZdlPv", "display_name": "operator delete"}
    sites = [f"0x4010{n:02x}" for n in range(0, 0x50, 0x10)]
    value = {
        "function": {"name": "_ZN4demo6WidgetC2Ev", "display_name": "demo::Widget::Widget",
                     "address": "0x401000"},
        "callees": [{"call_addr": s, "kind": "direct", "target": delete} for s in sites]
        + [{"call_addr": "0x401060", "kind": "indirect", "dest_expr": "x8", "resolved": [],
            "resolution_detail": "UndeterminedValue"}],
        "callers": [{"call_addr": "0x402010", "caller": {"name": "main", "address": "0x402000"}},
                    {"call_addr": "0x402030", "caller": {"name": "main", "address": "0x402000"}}],
    }
    text = _render_callgraph_text(value)
    assert text.splitlines()[0] == "demo::Widget::Widget @ 0x401000"
    assert "callees (6 sites, 1 distinct direct; --per-site lists each site):" in text
    assert ("  direct -> operator delete @ 0x400700  x5  at 0x401000, 0x401010, 0x401020, "
            "+2 more") in text
    assert "  0x401060  indirect [x8]  UNRESOLVED (UndeterminedValue)" in text
    assert "  main @ 0x402000  x2  at 0x402010, 0x402030" in text
    per_site = _render_callgraph_text(value, per_site=True)
    assert per_site.count("direct -> operator delete @ 0x400700") == 5
    assert "_ZdlPv" in _render_callgraph_text(value, mangled=True)


def test_render_structured_il_text():
    value = {"function": {"name": "f", "address": "0x1"}, "view": "mlil", "ssa": True,
             "instructions": [{"il_index": 0, "address": "0x1", "op": "MLIL_SET_VAR_SSA",
                               "text": "a#1 = b#0", "vars_read": [{"ssa": "b#0"}], "vars_written": [{"ssa": "a#1"}]}]}
    text = _render_structured_il_text(value)
    assert "mlil ssa" in text
    assert "a#1 = b#0" in text
    assert "r:[b#0]  w:[a#1]" in text


def test_render_values_text_constant():
    value = {"function": {"name": "f", "address": "0x1"}, "at": "0x10", "expression": "x",
             "possible_values": {"type": "ConstantValue", "value": 0x40, "raw": "<const 0x40>"}}
    text = _render_values_text(value)
    assert "ConstantValue" in text
    assert "0x40" in text


@pytest.mark.parametrize("fmt", ["text", "json"])
def test_dataflow_values_exposes_separate_call_destination(monkeypatch, capsys, fmt):
    result = {
        "function": {"name": "dispatch_request", "address": "0x401000"},
        "at": "0x401120", "expression": "handler#2(request#0)",
        "value_basis": "instruction", "source_expression": None,
        "possible_values": {"type": "UndeterminedValue", "raw": "<undetermined>"},
        "call_destination": {
            "expression": "handler#2", "value_basis": "destination_expression",
            "possible_values": {"type": "InSetOfValues", "values": [0x402000, 0x403000],
                                "raw": "<in set: 0x402000, 0x403000>"},
        },
    }
    fake, calls = _fake({"possible_values": result})
    monkeypatch.setattr(bn.cli, "send_request", fake)
    rc = bn.cli.main(["dataflow", "values", "dispatch_request", "--at", "0x401120",
                      "--target", "active", "--format", fmt])
    assert rc == 0
    assert [c for c in calls if c["op"] == "possible_values"][0]["params"] == {
        "identifier": "dispatch_request", "at": "0x401120"}
    out = capsys.readouterr().out
    if fmt == "json":
        payload = json.loads(out)
        assert payload["possible_values"]["type"] == "UndeterminedValue"
        assert payload["value_basis"] == "instruction"
        assert payload["call_destination"]["value_basis"] == "destination_expression"
        assert payload["call_destination"]["possible_values"]["values"] == [0x402000, 0x403000]
    else:
        assert "possible values: UndeterminedValue\n" in out
        assert "of instruction" in out
        assert "call destination: handler#2" in out
        assert "call destination possible values: InSetOfValues" in out
        assert "of destination expression: handler#2" in out


@pytest.mark.parametrize("instruction_type", ["ConstantValue", "UndeterminedValue"])
def test_render_values_text_unknown_destination_does_not_impersonate_result(instruction_type):
    value = {
        "function": {"name": "dispatch_request", "address": "0x401000"},
        "at": "0x401120", "expression": "handler#2(request#0)", "value_basis": "instruction",
        "possible_values": {"type": instruction_type, "raw": "<instruction>"},
        "call_destination": {
            "expression": "handler#2", "value_basis": "destination_expression",
            "possible_values": {"type": "UndeterminedValue", "raw": "<undetermined>"},
        },
    }
    text = _render_values_text(value)
    assert f"possible values: {instruction_type}\n" in text
    assert "call destination possible values: UndeterminedValue\n" in text
    assert "of destination expression: handler#2" in text
    assert "values=[" not in text


@pytest.mark.parametrize("instruction_pvs", [None, "bad"])
def test_render_values_text_unavailable_instruction_still_shows_destination(instruction_pvs):
    value = {
        "function": {"name": "dispatch_request", "address": "0x401000"},
        "possible_values": instruction_pvs,
        "call_destination": {
            "expression": "handler#2", "value_basis": "destination_expression",
            "possible_values": {"type": "ConstantPointerValue", "value": 0x402000},
        },
    }
    text = _render_values_text(value)
    assert ("possible values: <unavailable>" if instruction_pvs is None
            else "possible values: <malformed: 'bad'>") in text
    assert "call destination possible values: ConstantPointerValue  value=0x402000" in text


@pytest.mark.parametrize("destination_pvs", [None, "bad"])
def test_render_values_text_unavailable_destination_stays_separate(destination_pvs):
    value = {
        "function": {"name": "dispatch_request", "address": "0x401000"},
        "possible_values": {"type": "UndeterminedValue"},
        "call_destination": {
            "expression": "handler#2", "value_basis": "destination_expression",
            "possible_values": destination_pvs,
        },
    }
    text = _render_values_text(value)
    assert "possible values: UndeterminedValue\n" in text
    assert ("call destination possible values: <unavailable>" if destination_pvs is None
            else "call destination possible values: <malformed: 'bad'>") in text
    assert "values=[" not in text


def test_render_values_text_malformed_destination_is_disclosed():
    text = _render_values_text({
        "function": {"name": "dispatch_request", "address": "0x401000"},
        "possible_values": {"type": "UndeterminedValue"}, "call_destination": "bad",
    })
    assert "possible values: UndeterminedValue\n" in text
    assert "malformed call_destination field" in text


def test_render_values_text_assignment_source_provenance_is_preserved():
    value = {
        "function": {"name": "f", "address": "0x401000"},
        "at": "0x401120", "expression": "size#1 = 7", "value_basis": "source_expression",
        "source_expression": "7", "possible_values": {"type": "ConstantValue", "value": 7},
    }
    text = _render_values_text(value)
    assert "possible values: ConstantValue  value=0x7" in text
    assert "of source expression: 7" in text
    assert "call destination" not in text


def test_dataflow_values_help_distinguishes_destinations_from_return_values(capsys):
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["dataflow", "values", "--help"])
    assert exc.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "call-destination value-set" in out
    assert "not as return values" in out

