from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bn.cli
import pytest

from bn_agent_bridge._shared import OperationFailure, _serialize_error
from bn.output import render_value
from _cli_helpers import *  # noqa: F401,F403
# The #864 FIFO readers are split across two test modules; the stall guard is
# imported from the one holding the larger group rather than copied, because
# two copies of a hang guard drift and the stale one is the copy nobody is
# looking at when the reader regresses.
from test_cli_types import _must_not_hang


NOTE = ("no library attributed: bn could not match a namespace, symbol-version "
        "requirement or unambiguous BN link; DT_NEEDED lists dependencies, not confirmed runtime providers")


def test_py_exec_accepts_inline_code(fake_transport):
    calls = fake_transport({"py_exec": {"ok": True, "result": {"stdout": "", "result": None}}})

    rc = bn.cli.main(["py", "exec", "--target", "active", "--code", "print('hi')"])

    assert rc == 0
    assert calls[-1]["op"] == "py_exec"
    assert calls[-1]["target"] == "active"
    assert calls[-1]["params"]["script"] == "print('hi')"
    assert "out_path" not in calls[-1]["params"]


def test_py_exec_no_target_sends_the_untargeted_op_without_a_target_1035(
        monkeypatch, fake_transport, capsys):
    """#1035 item 2: `--no-target` resolves no target -- an ambient pin or
    BN_TARGET is not used -- and an explicit `-t` beside it is an error."""
    calls = fake_transport({"py_exec_untargeted": {
        "ok": True, "result": {"stdout": "", "result": True}}})
    monkeypatch.setenv("BN_TARGET", "demod")

    rc = bn.cli.main(["py", "exec", "--no-target", "result = bv is None"])

    assert rc == 0
    assert calls[-1]["op"] == "py_exec_untargeted"
    assert calls[-1]["target"] is None
    assert calls[-1]["params"] == {"script": "result = bv is None"}

    before = len(calls)
    rc = bn.cli.main(["py", "exec", "--no-target", "-t", "demod", "result = 1"])
    assert rc == 2
    assert "pass -t/--target or --no-target, not both" in capsys.readouterr().err
    assert len(calls) == before


def test_py_exec_no_target_can_start_an_unnamed_but_not_a_missing_named_bridge(
        tmp_session, monkeypatch, capsys):
    import bn.transport as transport

    monkeypatch.setattr(transport, "_auto_spawn_locked", lambda *a, **kw: _fake_bridge_instance())
    monkeypatch.setattr(transport, "spawn_instance", lambda *a, **kw: pytest.fail("named spawn"))

    def execute(instance, op, **kwargs):
        assert op == "py_exec_untargeted" and kwargs["target"] is None
        return {"ok": True, "result": {"stdout": "", "result": True}}

    monkeypatch.setattr(transport, "_send_request_to_instance", execute)
    argv = ["py", "exec", "--no-target", "result = bv is None", "--format", "json"]
    assert bn.cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["result"] is True
    assert bn.cli.main(["-i", "missing", *argv]) == 2
    assert "missing" in json.loads(capsys.readouterr().out)["error"]


def test_py_exec_dash_reads_stdin(monkeypatch, fake_transport):
    # #312: standardize the stdin idiom with `batch apply -`: a positional "-"
    # reads the script from stdin (alongside the explicit --stdin flag).
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO("print('from stdin')"))
    calls = fake_transport({"py_exec": {"ok": True, "result": {"stdout": "", "result": None}}})
    rc = bn.cli.main(["py", "exec", "-", "--target", "active"])
    assert rc == 0
    assert calls[-1]["params"]["script"] == "print('from stdin')"


def test_py_exec_stdin_flag_still_works(monkeypatch, fake_transport):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO("print('via flag')"))
    calls = fake_transport({"py_exec": {"ok": True, "result": {"stdout": "", "result": None}}})
    rc = bn.cli.main(["py", "exec", "--stdin", "--target", "active"])
    assert rc == 0
    assert calls[-1]["params"]["script"] == "print('via flag')"


def test_py_exec_missing_script_mentions_code(capsys):
    rc = bn.cli.main(["py", "exec", "--target", "active", "--script", "missing.py"])

    assert rc == 2
    assert "Use --code for inline Python" in capsys.readouterr().err


def test_strings_text_format_renders_rows(fake_transport, capsys):
    calls = fake_transport({
        "strings": {
            "ok": True,
            "result": {
                "items": [
                    {
                        "address": "0x500000",
                        "length": 6,
                        "type": "AsciiString",
                        "value": "follow",
                    }
                ],
                "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
            },
        },
    })

    rc = bn.cli.main(["strings", "--format", "text", "--target", "active", "--query", "follow"])

    assert rc == 0
    output = capsys.readouterr().out
    assert '0x500000  len=6  AsciiString  "follow"' in output
    assert '"value"' not in output


def test_py_exec_text_format_renders_stdout_and_result(fake_transport, capsys):
    fake_transport({
        "py_exec": {
            "ok": True,
            "result": {
                "stdout": "hi\n",
                "result": {"functions": 7},
                "warnings": ["warning one"],
            },
        },
    })

    rc = bn.cli.main(["py", "exec", "--format", "text", "--target", "active", "--code", "print('hi')"])

    assert rc == 0
    output = capsys.readouterr().out
    assert output.startswith("hi\n\nresult:\n")
    assert '"functions": 7' in output
    assert "warnings:" in output


def test_strings_hints_regex_on_zero_matches_with_metachars(fake_transport, capsys):
    """strings with a metacharacter query and 0 matches suggests --regex (#122);
    the empty canonical envelope (total 0) drives the nudge (#275)."""
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "items": [], "total": 0, "offset": 0,
        "limit": None, "returned": 0, "has_more": False}}})
    rc = bn.cli.main(["strings", "--query", "foo(bar", "--target", "active"])
    assert rc == 0
    _, err = capsys.readouterr()
    assert "--regex" in err


def test_strings_takes_the_query_positionally_like_function_search(monkeypatch, capsys):
    queries = []

    def fake_send_request(op, *, params=None, **kwargs):
        queries.append(params["query"])
        return {"ok": True, "result": []}

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    assert bn.cli.main(["strings", "usage", "--target", "active"]) == 0
    assert bn.cli.main(["strings", "--query", "usage", "--target", "active"]) == 0
    assert queries == ["usage", "usage"]
    assert bn.cli.main(["strings", "usage", "--query", "other", "--target", "active"]) == 2
    assert "given twice" in capsys.readouterr().err


def test_serialize_error_distinguishes_user_and_internal_failures(tmp_path):
    # Acceptance criterion 4 of #719: a genuine bridge-internal failure must keep
    # reporting as an internal error, not be laundered into a user-facing one.
    user = OperationFailure("output_write_failed", "Failed to write --out file /x: nope")
    assert _serialize_error(user) == "Failed to write --out file /x: nope"
    assert _serialize_error(TypeError("boom")) == "internal error: TypeError: boom"
    # ...and the CLI-side writer must not swallow a genuinely unserializable
    # payload into a user-facing failure. A non-str mapping KEY is the case no
    # `default=` hook can rescue -- json.dumps never consults it for keys -- so
    # it stays internal.
    with pytest.raises(TypeError):
        render_value({(1, 2): "tuple key"}, "json")


def test_strings_json_carries_paging_envelope(fake_transport, capsys):
    # #122: strings now returns the {items, total, ...} envelope, so machine
    # consumers see the true total + remainder, not a bare truncated list. The
    # CLI forwards the REAL --limit (no client-side limit+1 probe).
    calls = fake_transport({"strings": {"ok": True, "result": {
        "items": [{"address": "0x1000", "length": 5, "chars": 5,
                   "type": "ascii", "value": "alpha"}],
        "total": 4096, "offset": 0, "limit": 1, "returned": 1, "has_more": True,
    }}})
    rc = bn.cli.main(["strings", "--target", "active", "--query", "alpha",
                      "--limit", "1", "--format", "json"])
    assert rc == 0
    assert calls[-1]["params"]["limit"] == 1   # real limit, not limit+1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 4096
    assert payload["has_more"] is True and payload["returned"] == 1
    assert payload["items"][0]["value"] == "alpha"


def test_strings_text_footer_states_true_total(fake_transport, capsys):
    # Text mode renders the rows AND a "showing N of TOTAL (R more)" footer that
    # mirrors function list, so a truncated dump still admits the remainder (#122).
    fake_transport({"strings": {"ok": True, "result": {
        "items": [{"address": hex(0x1000 + i), "length": 5, "chars": 5,
                   "type": "ascii", "value": f"str{i}"} for i in range(3)],
        "total": 50, "offset": 0, "limit": 3, "returned": 3, "has_more": True,
    }}})
    rc = bn.cli.main(["strings", "--target", "active", "--query", "str",
                      "--limit", "3", "--format", "text"])
    assert rc == 0
    stdout, _ = capsys.readouterr()
    assert '"str0"' in stdout                                # rows are rendered
    assert "// showing 3 of 50 (47 more)" in stdout          # honest total + remainder
    assert "--offset 3" in stdout


def test_imports_json_carries_paging_envelope(fake_transport, capsys):
    # The non-summary imports list also returns the envelope, and the CLI
    # forwards the REAL --limit (no client-side limit+1 probe) (#122).
    calls = fake_transport({"imports": {"ok": True, "result": {
        "items": [{"name": "printf", "address": "0x1000", "library": "libc",
                   "raw_name": "printf", "kind": "function"}],
        "total": 512, "offset": 0, "limit": 1, "returned": 1, "has_more": True,
    }}})
    rc = bn.cli.main(["imports", "--target", "active", "--limit", "1", "--format", "json"])
    assert rc == 0
    assert calls[-1]["params"]["limit"] == 1   # real limit, not limit+1
    assert calls[-1]["params"].get("summary") is False
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 512 and payload["has_more"] is True
    assert payload["items"][0]["name"] == "printf"


def test_exports_text_states_the_collapsed_duplicate_records(fake_transport, capsys):
    # the listing and the count line say how many duplicate symbol
    # records were folded into the rows they show.
    fake_transport({"list_exports": {"ok": True, "result": {
        "kind": "exports", "items": [{"name": "on_packet", "display_name": "on_packet",
                                      "address": "0x1000", "kind": "function"}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
        "duplicates_collapsed": 3}}})
    assert bn.cli.main(["exports", "--target", "active"]) == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith(
        "// 3 duplicate symbol record(s) collapsed")

    fake_transport({"list_exports": {"ok": True, "result": {
        "kind": "exports", "count": 1, "total": 1, "duplicates_collapsed": 3}}})
    assert bn.cli.main(["exports", "--count", "--target", "active"]) == 0
    assert capsys.readouterr().out.strip() == (
        "Total exports: 1 (3 duplicate symbol record(s) collapsed)")


@pytest.mark.parametrize("mode", [["--count"], ["list", "--limit", "1"]])
@pytest.mark.parametrize("fmt", ["text", "json"])
def test_exports_refuses_legacy_totals(fake_transport, capsys, mode, fmt):
    # Two copies of the same definition can straddle a page boundary.
    payload = {"count": 2} if "--count" in mode else {
        "items": [{"name": "on_packet", "raw_name": "on_packet",
                   "address": "0x1000", "kind": "function"}],
        "offset": 0, "limit": 1, "returned": 1, "has_more": True,
    }
    fake_transport({"list_exports": {"ok": True, "result": {
        "kind": "exports", "total": 2, **payload}}})

    assert bn.cli.main(["exports", *mode, "-t", "sample", "--format", fmt]) == 2
    captured = capsys.readouterr()
    if fmt == "json":
        envelope = json.loads(captured.out)
        assert not {"count", "total", "items"} & envelope.keys()
        error = envelope["error"]
    else:
        assert not captured.out
        error = captured.err
    assert "unique exports" in error and "session restart" in error


def test_exports_fanout_rejects_only_legacy_counts(monkeypatch, capsys):
    def reply(op, *, target=None, **kwargs):
        if op == "list_targets":
            return {"result": [{"target_id": "old"}, {"target_id": "current"}]}
        assert op == "list_exports"
        result = {"kind": "exports", "count": 2, "total": 2}
        if target == "current":
            result["duplicates_collapsed"] = 0
        return {"ok": True, "result": result}

    monkeypatch.setattr(bn.cli, "send_request", reply)
    assert bn.cli.main(["exports", "--count", "--all-targets", "--format", "json"]) == 0
    survey = json.loads(capsys.readouterr().out)
    assert survey["ok_count"] == 1
    old, current = survey["instances"]
    assert not old["ok"] and "result" not in old and "session restart" in old["error"]
    assert current["ok"] and current["result"]["count"] == 2


def test_exports_list_alias_routes_to_export_enumerator(fake_transport, capsys):
    calls = fake_transport(
        {
            "list_exports": {
                "ok": True,
                "result": {
                    "items": [],
                    "duplicates_collapsed": 0,
                    "offset": 0,
                    "returned": 0,
                    "total": 0,
                    "has_more": False,
                },
            }
        }
    )

    rc = bn.cli.main(
        ["exports", "list", "--target", "active", "--format", "json"]
    )

    assert rc == 0
    assert calls[-1]["op"] == "list_exports"


@pytest.mark.parametrize("mode", ["directory", "undecodable"])
@pytest.mark.parametrize("command", ["py-exec"])
def test_file_argument_failures_never_traceback_754(
    fake_transport, capsys, tmp_path, command, mode
):
    """#754 consistency: `types declare --file` was not the only unguarded
    `exists()`-then-`read_text` in this family. `py exec --script` tracebacked at
    exit 1 on BOTH a directory and a non-UTF-8 file.

    The property the issue names is that every --file failure mode returns a JSON
    ENVELOPE, so that is what this asserts. Checking only rc/stderr does not
    discriminate it: a refusal rewritten as `print(msg, file=sys.stderr); return 2`
    satisfies rc == 2, leaves no traceback and names the path, while stdout is
    empty and a JSON consumer gets nothing (review of #855).

    `py exec` renders text by default and is asked for JSON explicitly."""
    if mode == "directory":
        path = tmp_path
    else:
        path = tmp_path / "payload"
        path.write_bytes(b"{}\xff\xfe")
    calls = fake_transport()

    argv = ["py", "exec", "--target", "active", "--script", str(path),
            "--format", "json"]
    rc = bn.cli.main(argv)

    assert rc == 2
    assert calls == []
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err and "Traceback" not in captured.out
    # The envelope, parsed -- not a substring match, so a truncated or
    # double-encoded payload cannot pass.
    envelope = json.loads(captured.out)
    assert envelope["ok"] is False
    assert str(path) in envelope["error"]


@pytest.mark.parametrize("argv, expected", [
    pytest.param(["--min-length", "5"], {"min_length": 5}, id="min-length"),
    pytest.param(["--max-length", "80"], {"max_length": 80}, id="max-length"),
    pytest.param(["--section", ".rodata", "--no-crt"], {"section": ".rodata", "no_crt": True}, id="section-no-crt"),
    pytest.param(["--query", "foo|bar", "--regex"], {"query": "foo|bar", "regex": True}, id="regex"),
    pytest.param(["--probable-format-strings"], {"probable_format_strings": True}, id="probable-format"),
])
def test_strings_passes_args_to_bridge(fake_transport, argv, expected):
    # The CLI's job is argv -> bridge request; assert the params it forwarded.
    calls = fake_transport({"strings": {"ok": True, "result": []}})
    rc = bn.cli.main(["strings", "--target", "active", *argv])
    assert rc == 0
    params = calls[-1]["params"]
    for key, val in expected.items():
        assert params[key] == val


def test_strings_probable_format_text_shows_directives_and_refs(fake_transport, capsys):
    # --probable-format-strings enrichment renders in text mode: the recovered
    # directives and the code-xref count appear on the row.
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings",
        "items": [{
            "address": "0x1000", "length": 7, "chars": 7, "type": "ascii",
            "value": "%s: %d\n", "format_directives": ["%s", "%d"],
            "directive_count": 2, "code_ref_count": 3,
        }],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
    }}})
    rc = bn.cli.main(["strings", "--target", "active", "--probable-format-strings",
                      "--format", "text"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "fmt: %s %d" in out
    assert "code_refs=3" in out


def test_strings_text_clips_long_values_and_the_printed_read_parses_1037(fake_transport, capsys):
    """#1037 item 1: a 16000-character value flooded one turn. Text clips it at
    200 characters and names the rest with a `bn read` that the CLI accepts
    as printed (address, byte length, escaped encoding); JSON keeps it whole."""
    value = "key=value;" * 1600
    result = {"kind": "strings", "items": [{
        "address": "0x402020", "length": 16000, "chars": 16000, "type": "ascii",
        "value": value, "section": ".rodata"}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False}
    calls = fake_transport({"strings": {"ok": True, "result": result},
                            "read": {"ok": True, "result": {"address": "0x402020"}}})
    # #1037 review finding 4: with several targets open, the command printed
    # without the invocation's routing exited 2. It carries -i/-t now.
    assert bn.cli.main(["-i", "inst-a", "strings", "-t", "demod", "--format", "text"]) == 0
    row = capsys.readouterr().out.splitlines()[0]
    assert json.dumps(value[:200]) in row and value[:201] not in row
    tail = row.split(" … (+15800 chars; full value: --format json or `", 1)[1]
    printed = shlex.split(tail.rstrip("`)"))
    assert printed == ["bn", "-i", "inst-a", "-t", "demod", "read", "0x402020", "16000",
                       "--encoding", "escaped"]
    # Run as printed: it reaches the same instance and target.
    assert bn.cli.main(printed[1:]) == 0
    sent = calls[-1]
    assert (sent["op"], sent["instance_id"], sent["target"]) == ("read", "inst-a", "demod")
    assert (sent["params"]["address"], sent["params"]["length"]) == ("0x402020", 16000)
    capsys.readouterr()

    fake_transport({"strings": {"ok": True, "result": result}})
    assert bn.cli.main(["strings", "--target", "active", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"][0]["value"] == value


def test_strings_query_text_counts_dropped_metadata_noise_1037(fake_transport, capsys):
    calls = fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings",
        "items": [{"address": "0x405ea1", "length": 9, "chars": 9, "type": "ascii",
                   "value": "demo.sock", "section": ".rodata"}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
        "filtered": 3, "noise_dropped": 1, "noise_dropped_sections": [".dynstr"],
        "noise_strings": 0, "noise_sections": [], "data_sections": [".rodata"],
    }}})
    assert bn.cli.main(["strings", "--target", "active", "--query", "sock",
                        "--format", "text"]) == 0
    out = capsys.readouterr().out
    assert ("// 1 of them matched in code bytes or linker metadata (in .dynstr) and were "
            "dropped; add --include-noise to list them") in out
    assert calls[-1]["params"]["include_noise"] is False
    bn.cli.main(["strings", "--target", "active", "--query", "sock", "--include-noise"])
    assert calls[-1]["params"]["include_noise"] is True


def test_strings_query_value_can_look_like_flag(monkeypatch, capsys):
    captured_queries = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        if op == "strings":
            captured_queries.append(params["query"])
            return {"ok": True, "result": []}
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["strings", "--target", "active", "--query", "-h"])
    assert rc == 0

    rc = bn.cli.main(["strings", "--target", "active", "--query", "--"])

    assert rc == 0
    assert captured_queries == ["-h", "--"]


def test_strings_query_value_rejects_known_sibling_flag(monkeypatch, capsys):
    """#694 item 14: a KNOWN sibling flag right after --query is a usage error,
    not a silent literal search for the flag text -- a `--query --regex` typo
    used to return a confident, wrong "no matches for '--regex'" instead of
    telling the caller they forgot to reorder their flags."""
    def fake_send_request(op, **kwargs):
        raise AssertionError(f"send_request must not be called: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["strings", "--target", "active", "--query", "--regex"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "argument --query: expected a value but found the known flag '--regex'" in err
    assert "--query=--regex" in err


def test_strings_query_explicit_equals_still_searches_literal_flag_text(monkeypatch, capsys):
    """The explicit `--query=<value>` spelling is the documented escape hatch:
    it must still search for the literal flag text even when that text
    collides with a known sibling option (unaffected by the new sibling-flag
    rejection, which only applies to the SPACE-separated form)."""
    captured_queries = []

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None,
                          spawn_missing_named=False):
        if op == "strings":
            captured_queries.append(params["query"])
            return {"ok": True, "result": []}
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["strings", "--target", "active", "--query=--format"])

    assert rc == 0
    assert captured_queries == ["--format"]


def test_py_exec_code_value_rejects_known_sibling_flag(monkeypatch, capsys):
    """--code (`bn py exec`) is protected the same way --query is (#694 item 14):
    a known sibling flag right after it is a usage error, not a literal-value
    guess."""
    def fake_send_request(op, **kwargs):
        raise AssertionError(f"send_request must not be called: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["py", "exec", "--target", "active", "--code", "--format"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "argument --code: expected a value but found the known flag '--format'" in err


# --- I5: sections CLI ---


def test_sections_text_format_renders_rows(fake_transport, capsys):
    fake_transport({
        "sections": {
            "ok": True,
            "result": {
                "items": [
                    {
                        "name": ".text",
                        "start": "0x1000",
                        "end": "0x5000",
                        "length": 16384,
                        "semantics": "ReadOnlyCode",
                        "readable": True,
                        "writable": False,
                        "executable": True,
                    }
                ],
                "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
            },
        },
    })

    rc = bn.cli.main(["sections", "--format", "text", "--target", "active"])

    assert rc == 0
    output = capsys.readouterr().out
    assert ".text" in output
    assert "0x1000" in output
    assert "r-x" in output


def test_sections_passes_query_to_bridge(fake_transport, capsys):
    calls = fake_transport({"sections": {"ok": True, "result": []}})

    rc = bn.cli.main(["sections", "--target", "active", "--query", "data"])

    assert rc == 0
    assert calls[-1]["params"]["query"] == "data"


# --- I8: enhanced imports CLI ---


def test_imports_text_shows_kind_for_non_function(fake_transport, capsys):
    fake_transport({
        "imports": {
            "ok": True,
            "result": {
                "items": [
                    {"name": "printf", "address": "0x1000", "library": "libc", "raw_name": "printf", "kind": "function"},
                    {"name": "__stdout", "address": "0x2000", "library": "libc", "raw_name": "__stdout", "kind": "data"},
                ],
                "total": 2, "offset": 0, "limit": 100, "returned": 2, "has_more": False,
            },
        },
    })

    rc = bn.cli.main(["imports", "--format", "text", "--target", "active"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "printf" in output
    assert "(data)" in output
    assert "(function)" not in output  # function kind is not shown


# --- read: raw bytes at an address ---


def test_read_text_renders_hexdump(fake_transport, capsys):
    calls = fake_transport({
        "read": {
            "ok": True,
            "result": {
                "address": "0x1000",
                "length": 8,
                "hex": "48656c6c6f0090ff",
                "ascii": "Hello...",
            },
        },
    })

    rc = bn.cli.main(["read", "--target", "active", "--address", "0x1000", "--length", "8"])

    assert rc == 0
    assert calls[-1]["params"] == {"address": "0x1000", "length": 8}
    output = capsys.readouterr().out
    assert "00001000: 48 65 6c 6c 6f 00 90 ff" in output
    assert "Hello..." in output


def test_read_json_returns_structured_payload(fake_transport, capsys):
    fake_transport({
        "read": {
            "ok": True,
            "result": {
                "address": "0x1000",
                "length": 4,
                "hex": "41424344",
                "ascii": "ABCD",
            },
        },
    })

    rc = bn.cli.main(
        ["read", "--format", "json", "--target", "active", "--address", "0x1000", "--length", "4"]
    )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "address": "0x1000",
        "length": 4,
        "hex": "41424344",
        "ascii": "ABCD",
    }


def test_read_unmapped_address_surfaces_bridge_error(monkeypatch, capsys):
    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        if op == "read":
            raise bn.cli.BridgeError("Address 0xdead is not mapped (no bytes available)")
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)

    rc = bn.cli.main(["read", "--target", "active", "--address", "0xdead", "--length", "16"])

    assert rc == 2
    err = capsys.readouterr().err
    assert "0xdead" in err
    assert "not mapped" in err


def test_read_short_read_text_includes_note(fake_transport, capsys):
    fake_transport({
        "read": {
            "ok": True,
            "result": {
                "address": "0x1000",
                "length": 4,
                "hex": "01020304",
                "ascii": "....",
                "requested_length": 16,
                "short_read": True,
                "note": "short read: requested 16 bytes, only 4 mapped from 0x1000",
            },
        },
    })

    rc = bn.cli.main(["read", "--target", "active", "--address", "0x1000", "--length", "16"])

    assert rc == 0
    output = capsys.readouterr().out
    assert "00001000: 01 02 03 04" in output
    assert "note: short read: requested 16 bytes, only 4 mapped from 0x1000" in output


def test_read_bytes_encoding_writes_raw_bytes(fake_transport, capsys):
    fake_transport({
        "read": {
            "ok": True,
            "result": {
                "address": "0x1000",
                "length": 4,
                "hex": "41424344",
                "ascii": "ABCD",
            },
        },
    })

    rc = bn.cli.main(
        ["read", "--target", "active", "--address", "0x1000", "--length", "4", "--encoding", "bytes"]
    )

    assert rc == 0
    assert capsys.readouterr().out == "ABCD"


@pytest.mark.parametrize("fmt", ["json", "ndjson"])
def test_read_bytes_refuses_raw_machine_stdout_before_request(fake_transport, capsys, fmt):
    calls = fake_transport({})
    assert bn.cli.main(["read", "0x1000", "--encoding", "bytes", "--format", fmt]) == 2
    assert not calls
    error = json.loads(capsys.readouterr().out)
    assert error["ok"] is False
    assert "--encoding hex" in error["error"] and "--out" in error["error"]


def test_read_bytes_spills_only_above_raw_threshold(fake_transport, capsysbinary, monkeypatch):
    data = b"\x00\xff\n\x80"
    fake_transport({"read": {"ok": True, "instance": "lab-full", "result": {
        "address": "0x1000", "hex": data.hex(), "short_read": True, "requested_length": 8,
    }}})
    argv = ["-i", "lab", "-t", "demo.bin", "read", "0x1000", "8", "--encoding", "bytes"]
    monkeypatch.setenv("BN_SPILL_TOKENS", "2")
    assert bn.cli.main(argv) == 0
    assert capsysbinary.readouterr().out == data

    monkeypatch.setenv("BN_SPILL_TOKENS", "1")
    monkeypatch.setattr(bn.cli, "_stdout_is_pipe", lambda: True)
    assert bn.cli.main(argv) == 0
    captured = capsysbinary.readouterr()
    marker, *lines = captured.out.decode().splitlines()
    envelope = dict(line.split(": ", 1) for line in lines)
    path = Path(envelope["path"])
    assert marker == f"__BN_SPILLED__ {path}"
    assert path.suffix == ".bin" and path.read_bytes() == data
    assert path.stat().st_mode & 0o077 == 0
    assert envelope["spilled"] == "true" and envelope["format"] == "bytes"
    assert envelope["instance"] == "lab-full" and envelope["target"] == "demo.bin"
    assert envelope["sha256"] == hashlib.sha256(data).hexdigest()
    assert envelope["tokens"] == "2" and envelope["spill_token_limit"] == "1"
    assert "short_read=True" in envelope["summary"] and "requested_length=8" in envelope["summary"]
    assert "--length" in envelope["rerun"]
    assert b"output spilled" in captured.err and b"partial read" in captured.err


def test_read_bytes_failed_spill_keeps_binary_stream(fake_transport, capsysbinary, monkeypatch):
    def fail_write(path, data):
        raise OSError("disk full")

    data = b"\x00\xff\n\x80"
    fake_transport({"read": {"ok": True, "result": {"hex": data.hex()}}})
    monkeypatch.setenv("BN_SPILL_TOKENS", "1")
    monkeypatch.setattr("bn.output._write_private_bytes", fail_write)
    assert bn.cli.main(["-t", "demo.bin", "read", "0x1000", "4", "--encoding", "bytes"]) == 0
    captured = capsysbinary.readouterr()
    assert captured.out == data
    assert b"failed to write spill artifact" in captured.err


def test_read_accepts_positional_address(fake_transport):
    calls = fake_transport({
        "read": {"ok": True, "result": {"address": "0x1000", "length": 8, "hex": "00" * 8, "ascii": "." * 8}},
    })

    # Positional address matches the convention used by decompile/disasm/il/xrefs.
    rc = bn.cli.main(["read", "--target", "active", "0x1000", "--length", "8"])

    assert rc == 0
    assert calls[-1]["params"] == {"address": "0x1000", "length": 8}


def test_read_accepts_size_alias_for_length(fake_transport):
    # #410: --size is an alias for --length.
    calls = fake_transport({
        "read": {"ok": True, "result": {"address": "0x1000", "length": 32, "hex": "", "ascii": ""}},
    })
    rc = bn.cli.main(["read", "--target", "active", "0x1000", "--size", "32"])
    assert rc == 0
    assert calls[-1]["params"]["length"] == 32


def test_read_length_accepts_hex(fake_transport):
    calls = fake_transport({
        "read": {"ok": True, "result": {"address": "0x1000", "length": 194, "hex": "", "ascii": ""}},
    })

    rc = bn.cli.main(["read", "--target", "active", "0x1000", "--length", "0xc2"])

    assert rc == 0
    assert calls[-1]["params"]["length"] == 194


def test_read_defaults_length_when_omitted(fake_transport):
    # #312: a bare `bn read <addr>` reads a small default window instead of
    # erroring "the following arguments are required: --length".
    calls = fake_transport({
        "read": {"ok": True, "result": {"address": "0x1000", "length": 16, "hex": "00" * 16, "ascii": "." * 16}},
    })
    rc = bn.cli.main(["read", "--target", "active", "0x1000"])
    assert rc == 0
    assert calls[-1]["params"] == {"address": "0x1000", "length": 16}


def test_read_conflicting_address_errors(fake_transport, capsys):
    fake_transport()

    rc = bn.cli.main(["read", "--target", "active", "0x1000", "--address", "0x2000", "--length", "8"])

    assert rc == 2
    assert "given twice with different values" in capsys.readouterr().err


@pytest.mark.parametrize("argv, length", [
    (["0x1000", "0x10"], 16),
    (["0x1000", "24"], 24),
    (["0x1000", "0x10", "--length", "16"], 16),  # both, agreeing
])
def test_read_accepts_positional_length_972(fake_transport, argv, length):
    # #972: `bn read ADDR LEN` is the xxd/dd/debugger form agents try first.
    calls = fake_transport({
        "read": {"ok": True, "result": {"address": "0x1000", "length": length,
                                        "hex": "00" * length, "ascii": "." * length}},
    })
    rc = bn.cli.main(["read", "--target", "active", *argv])
    assert rc == 0
    assert calls[-1]["params"] == {"address": "0x1000", "length": length}


def test_read_positional_length_conflicting_with_flag_errors_972(fake_transport, capsys):
    fake_transport()
    rc = bn.cli.main(["read", "--target", "active", "0x1000", "0x10", "--length", "8"])
    assert rc == 2
    assert "read length given twice with different values" in capsys.readouterr().err


def test_read_escaped_encoding_keeps_nuls_visible_971(fake_transport, capsys):
    # #971: adjacent short strings separated by NUL padding. Raw bytes lose the
    # NULs on a terminal; the escaped form shows each one, one escape per byte.
    data = b"cat \x00\x00\x00\x00 -n\x00\x00\x00\x00\x00[demo] w\t\"\\\x7f\xff"
    fake_transport({"read": {"ok": True, "result": {
        "address": "0x402ad8", "length": len(data), "hex": data.hex(), "ascii": ""}}})
    rc = bn.cli.main(["read", "--target", "active", "0x402ad8", str(len(data)),
                      "--encoding", "escaped"])
    assert rc == 0
    assert capsys.readouterr().out == (
        '00402ad8: "cat \\0\\0\\0\\0 -n\\0\\0\\0\\0\\0[demo] w\\t\\"\\\\\\x7f\\xff"\n')


def test_read_escaped_encoding_wraps_long_reads_and_keeps_note_971(fake_transport, capsys):
    data = bytes(range(0x41, 0x41 + 26)) * 3  # 78 bytes: two lines
    fake_transport({"read": {"ok": True, "result": {
        "address": "0x1000", "length": len(data), "hex": data.hex(), "ascii": "",
        "short_read": True, "requested_length": 100,
        "note": "short read: requested 100 bytes, only 78 mapped from 0x1000"}}})
    rc = bn.cli.main(["read", "--target", "active", "0x1000", "100", "--encoding", "escaped"])
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f'00001000: "{data[:64].decode()}"'
    assert lines[1] == f'00001040: "{data[64:].decode()}"'
    assert lines[-1].startswith("note: short read")


def test_strings_with_xrefs_forwards_flag_and_renders_functions_968(fake_transport, capsys):
    calls = fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "total": 2, "offset": 0, "limit": 100, "returned": 2,
        "has_more": False, "filtered": 0,
        "items": [
            {"address": "0x2000", "length": 12, "chars": 12, "type": "ascii",
             "value": "parse_config", "code_ref_count": 12, "data_ref_count": 0,
             "xref_function_count": 10,
             "xref_functions": [{"address": hex(0x1000 + i * 0x40), "name": f"sub_{0x1000 + i * 0x40:x}"}
                                for i in range(8)]},
            {"address": "0x2010", "length": 9, "chars": 9, "type": "ascii",
             "value": "vtable_ns", "code_ref_count": 0, "data_ref_count": 1,
             "xref_function_count": 0, "xref_functions": []},
        ]}}})
    rc = bn.cli.main(["strings", "--target", "active", "--query", "_", "--with-xrefs"])
    assert rc == 0
    assert calls[-1]["params"]["with_xrefs"] is True
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith("[xrefs: sub_1000, sub_1040, sub_1080, sub_10c0, sub_1100, "
                           "sub_1140, sub_1180, sub_11c0 (+2 more)]")
    assert out[1].endswith("[xrefs: 0 functions; 1 data ref(s)]")


@pytest.mark.parametrize("query", [None, "tag"])   # unfiltered and narrowed faces
def test_strings_with_xrefs_disambiguates_overloads_and_honours_mangled_978(
        fake_transport, capsys, query):
    # #986 re-check: two `ns::tag` overloads share one string. Demangled names
    # collide, so each repeated name carries its address (copying `ns::tag`
    # back would be ambiguous); a unique name stays bare. `--mangled` names
    # them by their raw, unique symbols, like every other command in #978.
    calls = fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "total": 1, "offset": 0, "limit": 100, "returned": 1,
        "has_more": False, "filtered": 0,
        "items": [{
            "address": "0x2000", "length": 4, "chars": 4, "type": "ascii", "value": "tag:",
            "code_ref_count": 3, "data_ref_count": 0, "xref_function_count": 3,
            "xref_functions": [
                {"address": "0x400a68", "name": "_ZN2ns3tagEPci", "display_name": "ns::tag"},
                {"address": "0x400aa0", "name": "_ZN2ns3tagEPcl", "display_name": "ns::tag"},
                {"address": "0x400b00", "name": "main", "display_name": "main"},
            ]}]}}})
    argv = ["strings", "--target", "active", "--with-xrefs"]
    if query:
        argv += ["--query", query]
    assert bn.cli.main(argv) == 0
    assert capsys.readouterr().out.splitlines()[0].endswith(
        "[xrefs: ns::tag @ 0x400a68, ns::tag @ 0x400aa0, main]")

    assert bn.cli.main([*argv, "--mangled"]) == 0
    assert capsys.readouterr().out.splitlines()[0].endswith(
        "[xrefs: _ZN2ns3tagEPci, _ZN2ns3tagEPcl, main]")
    # The flag shapes text only; the request is the same.
    assert calls[0]["params"] == calls[1]["params"]


def test_strings_with_xrefs_refused_beside_count_968(fake_transport, capsys):
    calls = fake_transport()
    rc = bn.cli.main(["strings", "--target", "active", "--count", "--with-xrefs"])
    assert rc == 2
    assert "--with-xrefs would be silently ignored" in capsys.readouterr().err
    assert not [c for c in calls if c["op"] == "strings"]


def test_read_missing_address_errors(monkeypatch, capsys):
    monkeypatch.setattr(bn.cli, "send_request", lambda *a, **k: None)

    rc = bn.cli.main(["read", "--target", "active", "--length", "8"])

    assert rc == 2
    assert "read address is required" in capsys.readouterr().err


# --- imports --summary CLI routing/rendering ---


def test_imports_summary_routes_and_renders_text(fake_transport, capsys):
    calls = fake_transport({
        "imports": {
            "ok": True,
            "result": {
                "total_symbols": 4,
                "namespaces": {"libc": 3, "libfoo": 1},
                "by_kind": {"function": 3, "data": 1},
            },
        },
    })

    rc = bn.cli.main(["imports", "--summary", "--format", "text", "--target", "active"])

    assert rc == 0
    assert calls[-1]["op"] == "imports"
    assert calls[-1]["params"]["summary"] is True
    output = capsys.readouterr().out
    assert "total symbols: 4" in output  # label matches the JSON key total_symbols
    assert "by namespace:" in output
    assert "libc" in output
    assert "by kind:" in output


def test_imports_summary_text_omits_empty_breakdown_sections():
    """A 0-import target must not print dangling 'by namespace:'/'by kind:'
    headers with nothing under them, and the label matches the JSON key."""
    from bn import formatters
    out = formatters._render_imports_summary_text(
        {"total_symbols": 0, "needed_libraries": [], "namespaces": {}, "by_kind": {}}
    )
    assert "total symbols: 0" in out
    assert "by namespace:" not in out
    assert "by kind:" not in out


def test_imports_summary_and_count_text_surface_self_defined_excluded():
    """The PIC self-export exclusion count (#202) must show in the summary AND
    count text renderers, not just the default list footer -- the reviewer noted
    those two paths silently omitted it (#209 follow-up)."""
    from bn import formatters
    from bn.commands.misc import _imports_count_text
    summary = formatters._render_imports_summary_text(
        {"total_symbols": 3, "needed_libraries": [], "namespaces": {}, "by_kind": {},
         "self_defined_excluded": 9}
    )
    assert "self-defined excluded: 9" in summary
    # absent when zero / missing
    assert "self-defined" not in formatters._render_imports_summary_text(
        {"total_symbols": 3, "needed_libraries": [], "namespaces": {}, "by_kind": {}}
    )
    assert _imports_count_text({"count": 3, "self_defined_excluded": 9}) == (
        "Total imports: 3 (9 self-defined excluded)"
    )
    assert _imports_count_text({"count": 3}) == "Total imports: 3"


def test_imports_without_summary_routes_false(fake_transport, capsys):
    calls = fake_transport({"imports": {"ok": True, "result": []}})

    rc = bn.cli.main(["imports", "--target", "active"])

    assert rc == 0
    assert calls[-1]["params"]["summary"] is False


def test_read_bytes_malformed_response_clean_error(fake_transport, capsys):
    fake_transport({"read": {"ok": True, "result": {"length": 4}}})  # no "hex" payload

    rc = bn.cli.main(
        ["read", "0x1000", "--length", "4", "--encoding", "bytes", "--target", "active"]
    )

    assert rc == 2
    err = capsys.readouterr().err
    assert "malformed read response" in err
    assert "Traceback" not in err


_NOISY_STRINGS_PAGE = {
    "kind": "strings", "items": [{"address": "0x4550b0", "length": 11, "chars": 11,
                                  "type": "ascii", "value": "default.cfg"}],
    "total": 1206, "offset": 0, "limit": 100, "returned": 1, "has_more": True,
    "filtered": 0, "noise_strings": 1205, "noise_sections": [".text", "(no section)"],
    "data_sections": [".rdata", ".data"],
}


def test_strings_tip_names_the_sections_that_contributed_noise(fake_transport, capsys):
    """M-12: the tip names the sections the bridge saw noise in -- it used to
    blame `.dynsym/.hash/.symtab` on every unfiltered dump, including a static
    file that has none of them -- and the `--section` it recommends is the
    view's own top data section (`.rdata` here, as on a PE), not an assumed
    `.rodata`."""
    fake_transport({"strings": {"ok": True, "result": _NOISY_STRINGS_PAGE}})
    assert bn.cli.main(["strings", "--target", "active"]) == 0

    out, stderr = capsys.readouterr()
    assert "tip: 1205 string(s) from .text, (no section)" in out
    assert "--section .rdata" in out and ".rodata" not in out
    assert ".dynsym" not in out and "tip:" not in stderr


def test_strings_tip_without_a_data_section_recommends_no_section_flag(fake_transport, capsys):
    """A view whose listing drew on no data section at all (every string was
    noise) cannot be narrowed by `--section`: the tip must not invent one."""
    fake_transport({"strings": {"ok": True, "result": {
        **_NOISY_STRINGS_PAGE, "data_sections": []}}})
    assert bn.cli.main(["strings", "--target", "active"]) == 0

    out, _ = capsys.readouterr()
    assert "tip: 1205 string(s) from .text, (no section)" in out
    assert "--section" not in out and "--query / --min-length" in out


def test_strings_tip_absent_when_nothing_was_noise(fake_transport, capsys):
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "items": [{"address": "0x401a40", "length": 5, "chars": 5,
                                      "type": "ascii", "value": "hello"}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
        "filtered": 0, "noise_strings": 0, "noise_sections": [], "data_sections": [".rodata"]}}})
    assert bn.cli.main(["strings", "--target", "active"]) == 0

    out, stderr = capsys.readouterr()
    assert "hello" in out
    assert "tip:" not in out and "tip:" not in stderr


@pytest.mark.parametrize("flags", [
    ["--query", "4aR4"], ["--min-length", "6"], ["--max-length", "40"], ["--no-crt"],
    ["--probable-format-strings"],
], ids=lambda f: f[0])
def test_strings_under_a_filter_states_noise_without_recommending_the_flag_in_use(
        fake_transport, capsys, flags):
    """Under a filter the caller chose, the tip's "narrow with --section /
    --query / --min-length" advice recommended the flag already in use. The
    bridge still reports the noise (a `--query` hit in `.text` is worth
    knowing), so the text states where the matches sit and recommends nothing."""
    fake_transport({"strings": {"ok": True, "result": _NOISY_STRINGS_PAGE}})
    assert bn.cli.main(["strings", *flags, "--target", "active"]) == 0

    out, stderr = capsys.readouterr()
    assert "note: 1205 of the listed string(s) from .text, (no section) are code bytes" in out
    assert "tip:" not in out and "narrow with" not in out
    assert "--section" not in out and "--query" not in out and "--min-length" not in out
    assert "tip:" not in stderr


def test_strings_section_pin_renders_no_tip(fake_transport, capsys):
    """A pinned section reports no noise (the bridge leaves the counters empty:
    that population is what the caller asked for), so there is nothing to
    render."""
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "items": [], "total": 0, "offset": 0, "limit": 100,
        "returned": 0, "has_more": False, "filtered": 0,
        "noise_strings": 0, "noise_sections": [], "data_sections": []}}})
    assert bn.cli.main(["strings", "--section", ".rodata", "--target", "active"]) == 0

    out, stderr = capsys.readouterr()
    assert "tip:" not in out and "note:" not in out and "tip:" not in stderr


def test_strings_section_hint_suppressed_when_request_fails(monkeypatch, capsys):
    """The unfiltered-dump tip must not precede/bury a failure (e.g. a --quick
    refusal). It belongs after a successful dump, not before the request."""
    def boom(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        raise bn.cli.BridgeError(
            "Strings are not available: this target was loaded with --quick (no analysis)."
        )

    monkeypatch.setattr(bn.cli, "send_request", boom)
    rc = bn.cli.main(["strings", "--target", "active"])
    assert rc == 2
    _, stderr = capsys.readouterr()
    assert "tip:" not in stderr          # the noise tip must not lead
    assert "--quick" in stderr           # the real reason is what surfaces


@pytest.mark.parametrize("fmt", ["text", "json", "ndjson"])
@pytest.mark.parametrize("destination", ["out", "spill", "bytes"])
@pytest.mark.parametrize("explicit", [False, True])
def test_read_artifact_names_the_answering_bridge_without_changing_bytes(
    fake_transport, monkeypatch, tmp_path, capsys, fmt, destination, explicit
):
    data = b"abcd\x00"
    payload = {"address": "0x1000", "hex": data.hex(), "length": len(data)}
    expected = render_value(payload, fmt).encode()
    calls = fake_transport({
        "list_targets": {"ok": True, "instance": "peek", "result": [{"target_id": "1:2:3"}]},
        "read": {"ok": True, "instance": "lab-full", "result": payload},
    })
    route = ["-i", "lab", "-t", "demo.bin"] if explicit else []
    encoding = "bytes" if destination == "bytes" else "escaped"
    argv = [*route, "read", "0x1000", "5", "--encoding", encoding, "--format", fmt]
    out = tmp_path / "dump"
    if destination == "spill":
        monkeypatch.setenv("BN_SPILL_TOKENS", "1")
    else:
        argv.extend(["--out", str(out)])

    assert bn.cli.main(argv) == 0
    stdout = capsys.readouterr().out
    assert [call["op"] for call in calls] == (["read"] if explicit else ["list_targets", "read"])
    if fmt == "text":
        envelope = dict(line.split(": ", 1) for line in stdout.splitlines() if ": " in line)
        path = Path(envelope["path"])
    else:
        envelope = json.loads(stdout)
        path = Path(envelope["artifact_path"])
    assert envelope["instance"] == "lab-full"
    assert envelope["target"] == ("demo.bin" if explicit else "1:2:3")
    if destination != "spill":
        assert path == out
    if encoding == "bytes":
        expected = data
    elif fmt == "text":
        expected = b'00001000: "abcd\\0"\n'
    assert len(expected) == int(envelope["bytes"])
    assert path.read_bytes() == expected
    assert envelope["sha256"] == hashlib.sha256(expected).hexdigest()


@pytest.mark.parametrize("encoding", ["hex", "bytes"])
@pytest.mark.parametrize("route", [[], ["-i", "lab"]])
def test_read_artifact_without_a_transport_stamp_keeps_only_known_selectors(
    fake_transport, tmp_path, capsys, encoding, route
):
    fake_transport({"read": {"ok": True, "result": {"hex": "00"}}})
    assert bn.cli.main([*route, "read", "-t", "demo.bin", "0x1000", "1", "--encoding",
                        encoding, "--out", str(tmp_path / "dump"), "--format", "json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["target"] == "demo.bin"
    if route:
        assert envelope["instance"] == "lab"
    else:
        assert "instance" not in envelope


@pytest.mark.parametrize("suffix", [".json", ".ndjson"])
def test_read_bytes_infers_envelope_not_file_encoding(
    fake_transport, capsys, monkeypatch, tmp_path, suffix
):
    data = b"\x00\xff\x00\xff"
    fake_transport({"read": {"ok": True, "result": {"hex": data.hex()}}})
    monkeypatch.setenv("BN_SPILL_TOKENS", "1")
    path = tmp_path / "nested" / f"read{suffix}"
    assert bn.cli.main(["-t", "demo.bin", "read", "0x1000", "4", "--encoding", "bytes",
                        "--out", str(path)]) == 0
    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope["format"] == "bytes" and envelope["spilled"] is False
    assert envelope["artifact_path"] == str(path) and path.read_bytes() == data
    assert captured.err.count("inferring --format") == 1


def test_read_bytes_out_writes_envelope_and_creates_parents(fake_transport, capsys, tmp_path):
    # #96: the bytes --out path must mkdir parents and emit an artifact envelope.
    fake_transport({"read": {"ok": True, "result": {"hex": "deadbeef"}}})
    out = tmp_path / "nested" / "dir" / "out.bin"  # parent does not exist yet
    rc = bn.cli.main(["read", "0x1000", "--length", "4", "--encoding", "bytes",
                      "--target", "active", "--out", str(out), "--format", "json"])
    assert rc == 0
    assert out.read_bytes() == bytes.fromhex("deadbeef")  # parents created, data written
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["written"] is True and envelope["spilled"] is False
    assert envelope["format"] == "bytes"
    assert envelope["bytes"] == 4
    assert envelope["artifact_path"] == str(out)
    assert "sha256" in envelope


def test_read_bytes_out_bad_dir_is_clean_error(fake_transport, capsys, tmp_path):
    # A write failure must be a clean BridgeError, not a raw traceback.
    fake_transport({"read": {"ok": True, "result": {"hex": "00"}}})
    # A path whose parent is an existing FILE can't be mkdir'd.
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    out = blocker / "sub" / "out.bin"
    rc = bn.cli.main(["read", "0x1000", "--length", "1", "--encoding", "bytes",
                      "--target", "active", "--out", str(out)])
    assert rc == 2  # OutputWriteError is a BridgeError -> exit 2
    assert "Failed to write --out file" in capsys.readouterr().err


def test_py_exec_accepts_positional_code(monkeypatch):
    """`bn py exec '<code>'` positional works, matching the skill examples (#197)."""
    captured = {}

    def fake_send_request(op, *, params=None, target=None, timeout=30.0, instance_id=None, spawn_missing_named=False):
        captured["params"] = params
        return {"ok": True, "result": {"stdout": "", "result": None}}
    monkeypatch.setattr(bn.cli, "send_request", fake_send_request)
    rc = bn.cli.main(["py", "exec", "--target", "active", "print('hi')"])
    assert rc == 0
    assert captured["params"]["script"] == "print('hi')"


def test_bare_py_arg_hints_at_exec_subcommand(capsys):
    # `bn py '<code>'` is the natural (wrong) shape; argparse rejects the code as
    # an invalid subcommand choice. A single-subcommand group must point at the
    # real form (`bn py exec ...`) instead of echoing the code as a bad choice.
    with pytest.raises(SystemExit) as exc:
        bn.cli.main(["py", "print(1+1)", "--target", "active"])
    assert exc.value.code == 2
    _, err = capsys.readouterr()
    assert "bn py exec" in err  # actionable hint, not just "invalid choice"


def test_valid_py_exec_still_parses(capsys):
    # The hint must not disturb the correct form: `bn py exec '<code>'` still
    # reaches the handler (fails only at transport, exit 2, not an arg error).
    parser = bn.cli.build_parser()
    ns = parser.parse_args(["py", "exec", "1+1", "--target", "active"])
    assert getattr(ns, "code_pos", None) == "1+1"


# --- data vars / data symbols -------------------------------------------------


def test_data_vars_builds_request_and_renders_rows(fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_vars": {
            "ok": True,
            "result": {"kind": "data_vars", "has_more": False, "items": [
                {"address": "0x2000", "name": "", "type": "int32_t", "width": 4,
                 "value": 42, "section": ".data"},
                {"address": "0x2004", "name": "g_handler", "type": "char*", "width": 4,
                 "pointer": "0x5000", "pointer_symbol": "on_message", "section": ".data"},
                {"address": "0x2008", "name": "", "type": "char*", "width": 4,
                 "pointer": "0x6000", "pointer_string": "hello", "section": ".data"},
            ]},
        },
    })

    rc = bn.cli.main(["data", "vars", "--start", "0x2000", "--end", "0x3000"])

    assert rc == 0
    assert [call["op"] for call in calls] == ["list_targets", "data_vars"]
    assert calls[1]["params"] == {"start": "0x2000", "end": "0x3000", "limit": None}
    out = capsys.readouterr().out
    assert "0x2000" in out and "= 42" in out
    assert "g_handler" in out and "-> 0x5000 on_message" in out
    assert '-> 0x6000 "hello"' in out


def test_data_vars_forwards_limit_and_notes_truncation(fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_vars": {
            "ok": True,
            "result": {"kind": "data_vars", "has_more": True, "items": [
                {"address": "0x2000", "name": "", "type": "int32_t", "width": 4,
                 "value": 1},
            ]},
        },
    })

    rc = bn.cli.main(["data", "vars", "--start", "0x2000", "--end", "0x3000", "--limit", "1"])

    assert rc == 0
    assert calls[1]["params"] == {"start": "0x2000", "end": "0x3000", "limit": 1}
    out = capsys.readouterr().out
    assert "more data vars remain" in out
    assert "0x2001" in out  # resume hint: last address + 1


def test_data_symbols_lists_address_name_pairs(fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_symbols": {
            "ok": True,
            "result": {"kind": "data_symbols", "total": 2, "offset": 0, "limit": None,
                       "returned": 2, "has_more": False, "items": [
                           {"a": "0x2000", "n": "g_state"},
                           {"a": "0x2010", "n": "g_table"},
                       ]},
        },
    })

    rc = bn.cli.main(["data", "symbols"])

    assert rc == 0
    assert [call["op"] for call in calls] == ["list_targets", "data_symbols"]
    # #682 item 1: PAGED like every sibling list read. This command used to
    # hand-roll --limit/--offset with default=None, i.e. build and serialize
    # every data symbol in the view by default; the page is the default now.
    assert calls[1]["params"] == {"offset": 0, "limit": 100}
    out = capsys.readouterr().out
    assert "0x2000  g_state" in out
    assert "0x2010  g_table" in out
    assert "showing" not in out  # the whole population fit the page


def test_data_symbols_text_says_a_default_page_is_a_page(fake_transport, capsys):
    # The default page must not read like the complete set: a 1284-symbol view
    # whose first 100 came back has to show the total and a way to the rest.
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_symbols": {
            "ok": True,
            "result": {"kind": "data_symbols", "total": 1284, "offset": 0, "limit": 100,
                       "returned": 2, "has_more": True, "items": [
                           {"a": "0x2000", "n": "g_state"},
                           {"a": "0x2010", "n": "g_table"},
                       ]},
        },
    })

    rc = bn.cli.main(["data", "symbols"])

    assert rc == 0
    assert calls[1]["params"] == {"offset": 0, "limit": 100}
    out = capsys.readouterr().out
    assert "showing 2 of 1284" in out
    assert "--offset 2" in out


def test_data_symbols_explicit_large_limit_asks_for_the_whole_set(fake_transport, capsys):
    # "Let a caller who wants the full set ask for it": a limit past the total
    # is forwarded verbatim -- not clamped, not an error -- and the whole
    # population renders with no page footer.
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_symbols": {
            "ok": True,
            "result": {"kind": "data_symbols", "total": 3, "offset": 0, "limit": 1000000,
                       "returned": 3, "has_more": False, "items": [
                           {"a": "0x2000", "n": "g_state"},
                           {"a": "0x2010", "n": "g_table"},
                           {"a": "0x2020", "n": "g_pool"},
                       ]},
        },
    })

    rc = bn.cli.main(["data", "symbols", "--limit", "1000000"])

    assert rc == 0
    assert calls[1]["params"] == {"offset": 0, "limit": 1000000}
    out = capsys.readouterr().out
    assert "g_state" in out and "g_table" in out and "g_pool" in out
    assert "showing" not in out


def test_data_symbols_out_uncaps_the_page(fake_transport, capsys, tmp_path, monkeypatch):
    # The other explicit full-set path, and the one #165 exists for: --out
    # writes the COMPLETE body, so _effective_limit must not cap it at 100.
    # Omitting `limit` no longer expresses that: the OP defaults to a 100-row
    # page now (#682 item 1, so the lens pays a page rather than the whole
    # build under the read lock), so the uncap has to be asked for --
    # `limit: "all"` is that request. Deliberately not `limit: 0`, which
    # already means "the schema, not the rows" across this repo's helpers.
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_symbols": {
            "ok": True,
            "result": {"kind": "data_symbols", "total": 1, "offset": 0, "limit": None,
                       "returned": 1, "has_more": False,
                       "items": [{"a": "0x2000", "n": "g_state"}]},
        },
    })
    out_path = tmp_path / "syms.json"

    rc = bn.cli.main(["data", "symbols", "--out", str(out_path), "--format", "json"])

    assert rc == 0
    assert calls[1]["params"] == {"offset": 0, "limit": "all"}
    assert json.loads(out_path.read_text())["total"] == 1


def test_data_symbols_offset_past_the_end_still_discloses_the_total(fake_transport, capsys):
    # #682 item 4, which must KEEP working through the new default page: an
    # over-shot offset is an empty page, not an empty view, and the total has
    # to survive so the reader can re-page.
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_symbols": {
            "ok": True,
            "result": {"kind": "data_symbols", "total": 1284, "offset": 2000, "limit": 100,
                       "returned": 0, "has_more": False, "items": []},
        },
    })

    rc = bn.cli.main(["data", "symbols", "--offset", "2000"])

    assert rc == 0
    assert calls[1]["params"] == {"offset": 2000, "limit": 100}
    out = capsys.readouterr().out
    assert "1284" in out and "2000" in out and "past the end" in out


def test_data_symbols_pages_and_prints_a_resume_footer(fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_symbols": {
            "ok": True,
            "result": {"kind": "data_symbols", "total": 900, "offset": 0, "limit": 2,
                       "returned": 2, "has_more": True, "items": [
                           {"a": "0x2000", "n": "g_state"},
                           {"a": "0x2010", "n": "g_table"},
                       ]},
        },
    })

    rc = bn.cli.main(["data", "symbols", "--limit", "2"])

    assert rc == 0
    assert calls[1]["params"] == {"offset": 0, "limit": 2}
    out = capsys.readouterr().out
    assert "showing 2 of 900" in out
    assert "--offset 2" in out


def test_fanout_all_instances_rejects_explicit_empty_target(fake_transport, monkeypatch, capsys):
    # #690 r4: the --all-instances fan-out branch returns before
    # _resolve_target, so it needs the same explicit-empty rejection -- the
    # empty selector must not be silently discarded into an auto-survey.
    monkeypatch.setattr(bn.cli.session_state, "read", lambda: {})
    calls = fake_transport({})

    rc = bn.cli.main(["function", "list", "--all-instances", "-t", ""])

    assert rc == 2
    assert calls == []
    assert "--target is empty" in capsys.readouterr().err


# --- #767: --count refuses the flags it would otherwise ignore --------------


@pytest.mark.parametrize("extra", [["--summary"], ["--limit", "5"], ["--offset", "1"]])
def test_imports_count_refuses_flags_it_would_ignore(fake_transport, capsys, extra):
    """#767: the --count branch returned before --summary and the paging flags
    were read, so a run that passed them silently answered a different question
    than the one asked (`go functions` already refused the same combination)."""
    calls = fake_transport()

    rc = bn.cli.main(["-i", "fake", "-t", "t.bndb", "imports", "--count", *extra, "--format", "json"])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "--count" in err
    assert extra[0] in err


# --- #872: the SIBLING aggregates #767/#768 did not name ---------------------


# One table, so the next audit reads the covered set instead of re-deriving
# it -- #767/#768 fixed only the handlers their own issues named, which is
# exactly how five siblings kept the defect for another release.
# Keyed on (command, MODE), not on command. #899's review found the flaw in
# the first version: it was keyed on commands, so `go functions --summary` --
# a second aggregate on a command already listed for `--count` -- was
# STRUCTURALLY INVISIBLE to it. A table that cannot express the thing it is
# meant to cover will report full coverage of a set it silently narrowed.
_COUNT_SIBLINGS = [
    (["exports", "--count"], "exports --count", "list_exports"),
    (["sections", "--count"], "sections --count", "sections"),
    (["strings", "--count"], "strings --count", "strings"),
    (["types", "--count"], "types --count", "types"),
    (["imports", "--summary"], "imports --summary", "imports"),
]


@pytest.mark.parametrize("argv,label,op", _COUNT_SIBLINGS,
                         ids=[lbl for _, lbl, _op in _COUNT_SIBLINGS])
@pytest.mark.parametrize("extra", [["--limit", "5"], ["--offset", "1"]])
def test_count_siblings_refuse_the_paging_flags_they_would_ignore_872(
        fake_transport, capsys, argv, label, op, extra):
    # #872: each of these returned the whole-target count and dropped the
    # paging flags on the floor -- `class list` was worse, FORWARDING a limit
    # the bridge cannot apply to a scalar. Same refusal as imports (#767).
    calls = fake_transport()

    rc = bn.cli.main(["-i", "fake", "-t", "t.bndb", *argv, *extra])

    assert rc == 2, label
    assert calls == [], f"{label} sent a request it should have refused"
    err = capsys.readouterr().err
    mode = label.rsplit(" ", 1)[-1]          # "--count" or "--summary"
    assert mode in err and extra[0] in err, label


@pytest.mark.parametrize("argv,label,op", _COUNT_SIBLINGS,
                         ids=[lbl for _, lbl, _op in _COUNT_SIBLINGS])
def test_count_siblings_alone_still_count_872(fake_transport, argv, label, op):
    # Must-not-fire twin for the whole family: the refusal is conditional on
    # a slice flag, so a bare --count must still reach the bridge with
    # count_only set. A guard that broke the feature it protects is worse
    # than the silent drop it replaced.
    result = {"count": 3, "total": 3}
    if op == "list_exports":
        result["duplicates_collapsed"] = 0
    calls = fake_transport({op: {"ok": True, "result": result}})

    bn.cli.main(["-i", "fake", "-t", "t.bndb", *argv])

    mode = label.rsplit(" ", 1)[-1]
    key = "count_only" if mode == "--count" else "summary"
    assert calls, f"{label} sent nothing"
    assert calls[-1]["params"].get(key) is True, label
    assert "limit" not in calls[-1]["params"], label
    assert "offset" not in calls[-1]["params"], label


@pytest.mark.parametrize("extra", [["--limit", "5"], ["--offset", "1"]])
def test_imports_summary_refuses_paging_it_would_ignore_872(
        fake_transport, capsys, extra):
    # The second aggregate MODE, not just the second command: `--summary`
    # returns one object, so the paging flags were forwarded to a bridge that
    # cannot apply them and vanished there. The handler's own comment said
    # "ignores paging entirely" while the params dict forwarded `offset`.
    calls = fake_transport()

    rc = bn.cli.main(["-i", "fake", "-t", "t.bndb", "imports", "--summary", *extra])

    assert rc == 2
    assert calls == []
    err = capsys.readouterr().err
    assert "--summary" in err and extra[0] in err
    # `--summary` is the MODE here, so it must not be listed as its own offender.
    assert err.count("--summary") == 2      # "imports --summary" + "Drop --summary"


def test_the_refusal_names_the_mode_the_caller_actually_used_899():
    # #899 review: the tail was hard-coded to "for the count", so a
    # `--summary` refusal told the caller to drop flags "for the count" -- a
    # mode they did not ask for. The noun follows the mode, derived from the
    # flag so a future aggregate inherits it rather than adding a third
    # spelling of the same sentence.
    import argparse
    from bn.cli import _refuse_count_only_slices
    from bn.transport import BridgeError

    seen = {}
    for mode in ("--count", "--summary"):
        ns = argparse.Namespace(limit=5, offset=0, sort="address",
                                reverse=False, summary=False)
        try:
            _refuse_count_only_slices(ns, command="imports", mode=mode)
        except BridgeError as exc:
            seen[mode] = str(exc)

    assert "for the count." in seen["--count"]
    assert "for the summary." in seen["--summary"]
    # And neither message may name the OTHER mode's noun.
    assert "summary" not in seen["--count"]
    assert "for the count" not in seen["--summary"]


def test_imports_summary_alone_still_summarises_872(fake_transport):
    calls = fake_transport({"imports": {"ok": True, "result": {
        "kind": "imports", "summary": {"total": 3}}}})

    bn.cli.main(["-i", "fake", "-t", "t.bndb", "imports", "--summary"])

    assert calls and calls[-1]["params"]["summary"] is True
    assert "offset" not in calls[-1]["params"]


def test_imports_count_alone_still_counts(fake_transport):
    calls = fake_transport({"imports": {"ok": True, "result": {"kind": "imports", "count": 7, "total": 7}}})

    rc = bn.cli.main(["-i", "fake", "-t", "t.bndb", "imports", "--count", "--format", "json"])

    assert rc == 0
    assert calls[-1]["params"]["count_only"] is True


# --- #864: a FIFO input is refused instead of hanging the command -----------


@pytest.mark.parametrize("argv_tail", [
    ["py", "exec", "--target", "active", "--script", "{fifo}"],
])
def test_fifo_file_input_is_refused_not_hung(fake_transport, capsys, tmp_path, argv_tail):
    """#864: a FIFO with no writer blocked `read_text` forever -- zero bytes of
    output, no envelope, no timeout. The refusal names the path and its kind.

    Under the guard, because without it a regression here does not turn this
    test red -- it wedges the run at "still running" and takes the rest of the
    suite with it, which is how the defect stayed invisible in the first place.
    """
    fifo = tmp_path / "input.fifo"
    os.mkfifo(fifo)
    calls = fake_transport()
    argv = [a.format(fifo=fifo) for a in argv_tail]

    with _must_not_hang():
        rc = bn.cli.main([*argv, "--format", "json"])

    assert rc == 2
    assert calls == []
    captured = capsys.readouterr()
    assert "FIFO" in captured.err
    assert str(fifo) in captured.err
    assert "Traceback" not in captured.err


def test_read_bytes_encoding_discloses_a_capped_read_827(fake_transport, capsys, tmp_path):
    """#827 item 4 review: the bridge caps an over-long read and says so in the
    payload, but the raw-bytes path consumed only `hex` -- so `--encoding bytes`
    handed back a short dump with no marker on the one path documented for
    piping a blob into another tool. The hex renderer printed the note; this
    path did not."""
    fake_transport({
        "read": {"ok": True, "result": {
            "address": "0x1000", "length": 4, "hex": "41424344", "ascii": "ABCD",
            "capped": True, "requested_length": 200000,
            "note": "capped at 100000 bytes (requested 200000)",
        }},
    })

    rc = bn.cli.main(["read", "--target", "active", "--address", "0x1000",
                      "--length", "200000", "--encoding", "bytes"])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == "ABCD"
    assert "capped at 100000 bytes (requested 200000)" in captured.err

    # The --out envelope carries the same two fields, so a saved blob is not
    # indistinguishable from a complete dump either.
    rc = bn.cli.main(["read", "--target", "active", "--address", "0x1000",
                      "--length", "200000", "--encoding", "bytes",
                      "--out", str(tmp_path / "dump.bin"), "--format", "json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["capped"] is True
    assert payload["summary"]["requested_length"] == 200000


def test_read_bytes_encoding_discloses_a_short_read_too_827(fake_transport, capsys, tmp_path):
    """The cap's disclosure rule, applied to the other partial read.

    `--encoding bytes` writes the payload to stdout, so a dump quietly shorter
    than the window the caller asked for reads as the whole window -- the
    failure the note exists to prevent, and the stated reason the capped read
    discloses itself on stderr here. A SHORT read is the same dump with the same
    consequence (the documented use is piping the blob into another tool), and
    it was disclosed on the hex face only. Both partial cases carry the bridge's
    own `note`, so both are reported.
    """
    fake_transport({
        "read": {"ok": True, "result": {
            "address": "0x1000", "length": 4, "hex": "41424344", "ascii": "ABCD",
            "short_read": True, "requested_length": 16,
            "note": "short read: requested 16 bytes, only 4 mapped from 0x1000",
        }},
    })

    rc = bn.cli.main(["read", "--target", "active", "--address", "0x1000",
                      "--length", "16", "--encoding", "bytes"])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == "ABCD"                      # stdout is still only the payload
    assert "short read: requested 16 bytes, only 4 mapped" in captured.err

    # ...and the --out summary says it too, so a saved blob is not
    # indistinguishable from a complete dump either.
    rc = bn.cli.main(["read", "--target", "active", "--address", "0x1000",
                      "--length", "16", "--encoding", "bytes",
                      "--out", str(tmp_path / "dump.bin"), "--format", "json"])

    assert rc == 0
    summary = json.loads(capsys.readouterr().out)["summary"]
    assert summary["short_read"] is True
    assert summary["requested_length"] == 16
    assert "capped" not in summary                     # the other marker is not invented

    # A bridge that marks the read partial but sends no `requested_length`
    # leaves the key OUT rather than writing a literal null: the summary states
    # what the caller asked for, and a null there is a length claim nobody made
    # (and the documented pairing of the marker with `requested_length` would
    # read as satisfied by it).
    fake_transport({
        "read": {"ok": True, "result": {
            "address": "0x1000", "hex": "41424344", "short_read": True,
            "note": "short read: only 4 mapped from 0x1000",
        }},
    })
    rc = bn.cli.main(["read", "--target", "active", "--address", "0x1000",
                      "--length", "16", "--encoding", "bytes",
                      "--out", str(tmp_path / "partial.bin"), "--format", "json"])
    assert rc == 0
    thin = json.loads(capsys.readouterr().out)["summary"]
    assert thin["short_read"] is True
    assert "requested_length" not in thin, thin


# --- #823: `bn spill gc` ---------------------------------------------------


def _spill_day_dir(root: Path, day: str, *, payload: bytes = b"artifact") -> Path:
    directory = root / day
    directory.mkdir(parents=True)
    (directory / "decompile-120000-1-ab.txt").write_bytes(payload)
    return directory


def test_spill_gc_dry_run_reports_the_structured_summary_823(tmp_path, monkeypatch, capsys):
    """`bn spill gc --dry-run --format json` is the inspect surface the issue
    asked for: the spill family exists at all, and the summary -- candidates vs
    removed, bytes reclaimed, kept counts, the dry run flag -- is machine
    readable instead of a sentence. On an empty cache it is a clean all-zero
    report, not an error."""
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))

    rc = bn.cli.main(["spill", "gc", "--dry-run", "--format", "json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "spill_gc"
    assert payload["dry_run"] is True
    assert payload["root"] == str(tmp_path / "spills")
    assert payload["candidate_count"] == 0 and payload["removed_count"] == 0
    assert payload["reclaimed_bytes"] == 0 and payload["kept_count"] == 0
    assert payload["candidates"] == [] and payload["removed"] == []


def test_spill_gc_text_reports_candidates_and_left_alone_entries_823(tmp_path, monkeypatch, capsys):
    """End to end through the CLI: a stale day goes, and the two entries this
    must never touch -- a symlink named as an old day and a plain file with a
    day's name -- stay put and are NAMED on the report rather than skipped in
    silence. The symlink's target is the real assertion: it is outside the spill
    root and holds data this command has no business deleting."""
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))
    today = datetime.now(timezone.utc).date()
    spill_root = tmp_path / "spills"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("someone else's data")
    old_day = _spill_day_dir(spill_root, (today - timedelta(days=30)).strftime("%Y%m%d"))
    link = spill_root / (today - timedelta(days=40)).strftime("%Y%m%d")
    link.symlink_to(outside, target_is_directory=True)
    loose = spill_root / (today - timedelta(days=45)).strftime("%Y%m%d")
    loose.write_text("someone else's file")

    rc = bn.cli.main(["spill", "gc"])

    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("spill gc: reclaimed 1 of 1 candidate day(s)")
    assert f"left alone: {link} (symlink)" in out
    assert f"left alone: {loose} (not a directory)" in out
    assert not old_day.exists()
    assert link.is_symlink() and loose.read_text() == "someone else's file"
    assert (outside / "keep.txt").read_text() == "someone else's data"


def test_spill_gc_help_lists_the_three_flags_and_refuses_a_degenerate_window_823(
    tmp_path, monkeypatch, capsys
):
    """The flags are the interface an agent learns, so `--help` must name all
    three -- and the two parse-layer refusals must be argparse errors (exit 2,
    nothing touched) rather than a gc that quietly reads `--older-than 0` as
    "keep everything" the way the env var does, or a negative byte cap as an
    even smaller cap."""
    monkeypatch.setenv("BN_CACHE_DIR", str(tmp_path))

    with pytest.raises(SystemExit) as excinfo:
        bn.cli.main(["spill", "gc", "--help"])
    help_text = capsys.readouterr().out
    assert excinfo.value.code == 0
    for flag in ("--dry-run", "--older-than", "--max-bytes"):
        assert flag in help_text

    for argv in (["spill", "gc", "--older-than", "0"],
                 ["spill", "gc", "--older-than", "soon"],
                 ["spill", "gc", "--max-bytes", "-1"]):
        with pytest.raises(SystemExit) as bad:
            bn.cli.main(argv)
        assert bad.value.code == 2
        assert "spill gc: error:" in capsys.readouterr().err

    # The accepted spellings of both numeric forms reach the handler: a `d`
    # suffix on the window, and a hex byte cap through the shared size parser.
    args = bn.cli.build_parser().parse_args(
        ["spill", "gc", "--older-than", "30d", "--max-bytes", "0x40000000"])
    assert args.older_than == 30 and args.max_bytes == 1024 ** 3

def test_strings_discloses_the_dropped_count_795(fake_transport, capsys):
    """#795: the filter's denominator cost a SECOND invocation.

    `strings --count --format json` reported 1359 and the same command with
    `--probable-format-strings` reported 30, and NOTHING in either answer said
    what happened to the 1329 in between -- so an agent had to spend a second
    unfiltered call to learn the filter's denominator. The bridge now reports the
    dropped count on both the count result and the list envelope, and text mode
    states it next to the page (the same shape `imports` uses for the exports its
    own filter excludes, #202).
    """
    envelope = {"items": [{"address": "0x401000", "length": 6, "chars": 6,
                           "type": "ascii", "value": "%s%s"}],
                "total": 30, "offset": 0, "limit": 1, "returned": 1,
                "has_more": True, "filtered": 1329}
    calls = fake_transport({"strings": {"ok": True, "result": envelope}})

    rc = bn.cli.main(["strings", "--target", "active", "--probable-format-strings",
                      "--limit", "1", "--format", "text"])
    assert rc == 0
    stdout, _ = capsys.readouterr()
    assert "%s%s" in stdout
    assert "// showing 1 of 30 (29 more)" in stdout
    assert "// 1329 string(s) filtered out by the active filters" in stdout

    rc = bn.cli.main(["strings", "--target", "active", "--probable-format-strings",
                      "--count", "--format", "json"])
    assert rc == 0
    assert calls[-1]["params"]["count_only"] is True
    capsys.readouterr()          # the list envelope this fake still answers with
    # The count result carries the same denominator (`filtered`), so the JSON
    # consumer reads 30 and 1329 from ONE invocation.
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "count": 30, "total": 30, "filtered": 1329}}})
    rc = bn.cli.main(["strings", "--target", "active", "--probable-format-strings",
                      "--count", "--format", "json"])
    assert rc == 0
    counted = json.loads(capsys.readouterr().out)
    assert counted["count"] == 30 and counted["filtered"] == 1329


def test_strings_count_text_states_the_dropped_count_795(fake_transport, capsys):
    """The `--count` line is the one an agent stops on, so it carries the
    denominator itself: `Total strings: 30 (1329 filtered out ...)`. An
    unfiltered dump is unchanged (nothing was dropped, nothing to disclose)."""
    calls = fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "count": 30, "total": 30, "filtered": 1329}}})
    rc = bn.cli.main(["strings", "--target", "active", "--probable-format-strings",
                      "--count", "--format", "text"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == (
        "Total strings: 30 (1329 filtered out by the active filters)")

    calls = fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "count": 1359, "total": 1359, "filtered": 0}}})
    rc = bn.cli.main(["strings", "--target", "active", "--count", "--format", "text"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "Total strings: 1359"


def test_strings_count_line_reads_the_denominator_through_the_choke_point_795(
        fake_transport, capsys):
    """One count contract, on BOTH surfaces that state this number (#619/#795).

    The listing renderer reads `filtered` through `_count_field`; the `--count`
    line tested it with `isinstance(int)` -- a SECOND decider over a question
    this codebase already decided, and it answers differently in both
    directions. A producer that spells counts as text (`"1329"`) dropped the
    disclosure entirely, which is the second unfiltered invocation #795 exists
    to remove; and `bool` IS an `int` in Python, so `filtered: true` rendered
    "(True filtered out by the active filters)" -- a flag printed as a quantity,
    with nothing saying the number was unreadable.
    """
    # (a) A numeric-string count states the same denominator an int one does.
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "count": "30", "total": "30", "filtered": "1329"}}})
    assert bn.cli.main(["strings", "--target", "active", "--count",
                        "--probable-format-strings", "--format", "text"]) == 0
    assert capsys.readouterr().out.strip() == (
        "Total strings: 30 (1329 filtered out by the active filters)")

    # (b) A bool is not a count. It is disclosed as unreadable -- the same
    # reading the listing renderer already gives it -- never rendered as one.
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "count": 30, "total": 30, "filtered": True}}})
    assert bn.cli.main(["strings", "--target", "active", "--count",
                        "--format", "text"]) == 0
    flagged = capsys.readouterr().out
    assert "True filtered out" not in flagged
    assert flagged.startswith("Total strings: 30")
    assert "filtered-string count is not a number that can be read" in flagged

    # (c) An unreadable HEADLINE count is `?`, not a fabricated 0: "Total
    # strings: 0" from a container reads byte-identically to a real empty
    # binary, which is the #683 harm the choke point's stated sibling exists for.
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings", "count": {"n": 30}, "total": 30}}})
    assert bn.cli.main(["strings", "--target", "active", "--count",
                        "--format", "text"]) == 0
    unreadable = capsys.readouterr().out
    assert unreadable.startswith("Total strings: ?")
    assert "Total strings: 0" not in unreadable

    # (d) The filter cannot have dropped a NEGATIVE number of strings, and
    # both surfaces that state this number say so rather than restating the
    # impossible quantity. `-2 filtered out by the active filters` is the
    # confident-wrong-number harm the choke point exists to end, and it
    # survived the imports repair because the cardinality rule was wired to
    # the excluded key only (#795 round-5 review).
    from bn import formatters
    from bn.commands.misc import _strings_count_text

    for dropped in (-2, "-02"):
        line = _strings_count_text({"count": 30, "filtered": dropped})
        listing = formatters._render_strings_text(
            {"items": [], "total": 0, "count": 30, "filtered": dropped})
        for rendered in (line, listing):
            assert "-2" not in rendered, (dropped, rendered)
            assert "malformed filtered field" in rendered, (dropped, rendered)
        # ...and neither renders byte-identically to the unfiltered dump, which
        # is the reading a silent drop would have given it.
        quiet_line = _strings_count_text({"count": 30})
        quiet_listing = formatters._render_strings_text(
            {"items": [], "total": 0, "count": 30})
        assert line.split("\n! malformed")[0] != quiet_line, (dropped, line)
        assert listing.split("\n! malformed")[0] != quiet_listing, (dropped, listing)


# Every `text_renderer=` this module installs, and what this guard pins about
# each. An ENUMERATED inventory, deliberately: eight rounds went into a
# DERIVED guard claiming "no renderer this module installs reads a count raw",
# through three derivations -- a name suffix, a source scan, an observational
# probe harness -- and each was walked past by one more renderer shape. That
# is no defect in any round's work: the claim is universal over a registry
# assembled at import time out of arbitrary callables and no derivation is
# total over that, so it is narrowed to what can be proven. The inventory IS
# the claim, and stays load-bearing because a renderer installed WITHOUT a
# classification is a FAILURE here, not a silent pass. Two classifications:
#   * a tuple of payload key PATHS -- this renderer STATES a count read off
#     each of them, and each is driven over the shapes a raw read gets wrong.
#   * `_COVERED_IN_FORMATTERS` -- this renderer IS `bn.formatters.<label>`,
#     checked by identity, its counts covered by that module's own sweeps.
_COVERED_IN_FORMATTERS = "covered by tests/test_cli_formatters.py"

_MISC_TEXT_RENDERERS: dict[str, tuple[tuple[str, ...], ...] | str] = {
    "_exports_count_text": (("count",),),
    "_imports_count_text": (("count",), ("self_defined_excluded",)),
    "_sections_count_text": (("count",),),
    "_strings_count_text": (("count",), ("filtered",)),
    "_render_data_symbols_text": _COVERED_IN_FORMATTERS,
    "_render_data_vars_text": _COVERED_IN_FORMATTERS,
    "_render_imports_summary_text": _COVERED_IN_FORMATTERS,
    "_render_mangled_name_address_list_text": _COVERED_IN_FORMATTERS,
    "_render_name_address_list_text": _COVERED_IN_FORMATTERS,
    "_render_py_exec_text": _COVERED_IN_FORMATTERS,
    "_render_read_escaped_text": _COVERED_IN_FORMATTERS,
    "_render_read_text": _COVERED_IN_FORMATTERS,
    "_render_sections_text": _COVERED_IN_FORMATTERS,
    "_render_strings_mangled_text": _COVERED_IN_FORMATTERS,
    "_render_strings_narrowed_mangled_text": _COVERED_IN_FORMATTERS,
    "_render_strings_narrowed_text": _COVERED_IN_FORMATTERS,
    "_render_strings_text": _COVERED_IN_FORMATTERS,
}


def _payload_at(path, value):
    """`value` placed at `path` in an otherwise empty payload."""
    placed = value
    for key in reversed(path):
        placed = {key: placed}
    return placed


def _installed_text_renderers(module):
    """Every `text_renderer=` a module installs, as `{label: callable or None}`.

    The registry is assembled at import time, so the population is read out of
    the module's AST: a `text_renderer=` keyword anywhere in the file, resolved
    to the object it names. `A if flag else B` installs both. A lambda is not
    unprobeable, only unNAMEable -- compiling its expression in the module's
    own namespace yields the same callable the registry installs. Anything
    else (a call, a `functools.partial`, an attribute chain) resolves to
    `None` under its source text as the label, which is enough for the
    inventory to demand a classification for it.

    A name resolves against the MODULE only when the enclosing function does
    not BIND it. Resolving unconditionally was a lie the guard told about
    itself: a command installing `text_renderer=_x_count_text` while binding
    its own `_x_count_text` runs the LOCAL one while `getattr(module, ...)`
    handed the probe the module-level twin -- so the guard probed a renderer
    that was not installed, called the label covered, and a raw-count local
    shipped GREEN. A bound name has no static value, so it resolves to `None`
    and the inventory refuses it both ways."""
    import ast
    import inspect
    import pathlib

    tree = ast.parse(pathlib.Path(inspect.getfile(module)).read_text(encoding="utf-8"))

    def bound_names(fn):
        """Every name `fn` binds, over-approximated (a name bound in a NESTED
        function counts): erring toward "unresolvable" fails closed."""
        args = fn.args
        names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
        names |= {spec.arg for spec in (args.vararg, args.kwarg) if spec}
        for sub in ast.walk(fn):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(sub.name)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                names.add(sub.id)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                names.update((a.asname or a.name).split(".")[0] for a in sub.names)
        return names - {fn.name}

    def resolve(node, bound):
        if isinstance(node, ast.Name):
            if node.id in bound:               # a LOCAL of that name is installed
                return [(node.id, None)]
            return [(node.id, getattr(module, node.id, None))]
        if isinstance(node, ast.IfExp):        # `A if flag else B` installs both
            return resolve(node.body, bound) + resolve(node.orelse, bound)
        if isinstance(node, ast.Lambda):
            params = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
            if {n.id for n in ast.walk(node)
                if isinstance(n, ast.Name)} & (bound - params):
                return [(ast.unparse(node), None)]   # reads a call-site local
            expression = ast.Expression(body=node)
            ast.fix_missing_locations(expression)
            try:
                fn = eval(compile(expression, "<text_renderer>", "eval"),
                          vars(module))
            except Exception:                  # closes over a local
                fn = None
            return [(ast.unparse(node), fn)]
        return [(ast.unparse(node), None)]

    installed = {}

    def visit(node, bound):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound = bound | bound_names(node)
        if isinstance(node, ast.keyword) and node.arg == "text_renderer":
            installed.update(resolve(node.value, bound))
        for child in ast.iter_child_nodes(node):
            visit(child, bound)

    visit(tree, frozenset())
    return installed


def _states_a_count(renderer, path):
    """Does this renderer's rendering CHANGE with the number at `path`?

    Decided by driving the renderer, so a number formatted, truncated or mapped
    through a lookup before printing still answers yes: the rendering merely
    has to move with the value."""
    try:
        stated, nudged = (renderer(_payload_at(path, 4242)),
                          renderer(_payload_at(path, 4243)))
    except Exception:
        return False
    return isinstance(stated, str) and ("4242" in stated or stated != nudged)


def test_every_count_line_this_module_installs_reads_through_the_choke_point_795():
    """One count contract, on every `--count` line this module renders (#619).

    `bn.formatters` keeps the reading honest for the renderers that live
    there, and the probe population in `tests/test_cli_formatters.py` is
    derived from that module -- so a `text_renderer=` DEFINED in a command
    module is reached by no differential, no mirror and no raise sweep. This
    module's count lines were all written that way.

    What this PROVES -- the enumerated inventory above, not a universal claim
    over the registry:

    * every renderer this module installs is classified, and the two sets
      agree EXACTLY -- one added to the registry unclassified fails here, and
      so does one removed or renamed;
    * every renderer classified as stating a count still states it, off the
      key the inventory names -- a count line deleted, or re-pointed at a
      different payload key, fails here;
    * every such count line refuses the four shapes a raw read gets wrong: a
      flag rendered as a quantity, a numeric string silently dropped, a float
      truncated into a count, a container interpolated as a Python repr --
      judged on the LINE, with the `@_discloses` note cut off, so fabricating
      the count and footnoting it is no way past any of the four;
    * every renderer classified as living in `bn.formatters` IS that module's
      object by identity, and no `text_renderer=<name>` whose name the
      enclosing function BINDS resolves against the module at all -- neither
      classification can excuse a locally-defined renderer from being probed.

    What it does NOT cover, stated rather than implied:

    * the keys are DECLARED, not derived. A listed renderer that states a
      SECOND count off a key its entry does not name is not probed.
    * a count stated only in the presence of a SIBLING key. Each probe payload
      holds the probed key alone, so such a line renders its count-free branch;
      this guard reports the declared key as no longer stated rather than
      probing that count.
    * a renderer classified `_COVERED_IN_FORMATTERS` is TRUSTED to be covered
      there. This checks the object's identity, not that the other module's
      sweeps reach its counts.
    * only counter-shaped count lines are in the inventory today. One stating
      `len(<rows>)` would fail the "still states a count" assertion rather than
      being probed in a shape of its own.
    * the POPULATION is the `text_renderer=` keyword arguments in this
      module's AST, so "an unclassified renderer fails" reaches exactly the
      renderers installed that way. One reaching the registry by another route
      -- a `**kwargs` spread, a runtime options dict, an attribute assigned
      after construction -- is outside it. MEASURED, not assumed: installing a
      raw-count renderer as `_call(args, op, {}, **OPTS)` leaves this test
      GREEN. Named rather than chased, because widening the scan for it is the
      same "one more shape" move the enumerated claim replaced, and no
      renderer here is installed that way.
    * nothing is inferred from a renderer's `__module__`. Round 8's guard
      claimed to fail CLOSED on a callable whose home module could not be told
      and did not -- `functools.partial(...).__module__` is `'functools'`,
      never `None`, so the fallback behind that claim was dead code. Deleted
      rather than repaired into a third mechanism: a partial, like any
      expression that is not a name, a conditional or a lambda, resolves to
      its source text with no callable, which the inventory can classify
      neither way.
    """
    from bn import formatters
    from bn.commands import misc

    installed = _installed_text_renderers(misc)
    assert set(installed) == set(_MISC_TEXT_RENDERERS), (
        "the `text_renderer=` registry and this inventory disagree, which is "
        "the failure this guard exists for -- an unclassified renderer is not "
        "a silent pass. Classify it: the payload key paths whose counts it "
        f"states, or {_COVERED_IN_FORMATTERS!r}.\n"
        f"  installed, unclassified: {sorted(set(installed) - set(_MISC_TEXT_RENDERERS))}\n"
        f"  classified, not installed: {sorted(set(_MISC_TEXT_RENDERERS) - set(installed))}")

    for label, classification in sorted(_MISC_TEXT_RENDERERS.items()):
        renderer = installed[label]
        if classification == _COVERED_IN_FORMATTERS:
            assert renderer is getattr(formatters, label, None), (
                f"{label} is classified as covered by bn.formatters, but that "
                "is not the object this module installs")
            continue
        assert callable(renderer), (
            f"{label} is classified as stating a count, but no callable could "
            "be resolved for it, so nothing here can probe what it renders")

        for path in classification:
            where = (label, ".".join(path))
            assert _states_a_count(renderer, path), where + (
                "is classified as stating a count read off this key, but its "
                "rendering does not move with the number there: the count line "
                "was removed, or re-pointed at another payload key",)

            def render(value, _r=renderer, _p=path):
                return _r(_payload_at(_p, value))

            def stated(value):
                """The LINE a caller reads, with the boundary note cut off.

                Every shape below compares this, not the whole render:
                `@_discloses` appends `! malformed <field>`, so a renderer
                that FABRICATES the count and footnotes it differs from the
                well-formed rendering by the note ALONE and a whole-string
                comparison passes it. Measured escape -- swapping the stating
                reader for the coercing one rendered "Total exports: 0" for
                an unreadable counter and left this module green."""
                return render(value).split("\n! malformed")[0]

            zero = stated(0)

            # (a) A bool is not a count. `bool` IS an `int`, so a raw read
            # prints the flag as a quantity -- and a read that coerces with
            # `int()` prints it as the quantity `1`, which is why this asks
            # whether the flag renders like a NUMBER rather than whether the
            # word "True" appears.
            flagged = stated(True)
            assert "True" not in flagged, where + (flagged,)
            assert flagged != stated(1), where + (flagged,)
            assert stated(False) != zero, where + (stated(False),)

            # (b) A numeric string IS a count, and states the same line the
            # integer spelling does. A raw `isinstance(int)` silently drops
            # the whole qualifier for a producer that spells counts as text.
            assert render("7") == render(7), where

            # (c) A non-integral number is not a count, and must not be
            # quietly truncated into one.
            assert stated(1.5) != stated(1), where + (stated(1.5),)

            # (d) A container is disclosed, never interpolated into the line
            # as a raw Python repr -- and never rendered as the real zero it
            # is not. Compared against the well-formed zero rather than
            # pattern-matched on `": 0"`, which a renderer with a different
            # separator walks past.
            unreadable = stated({"n": 1})
            assert "{" not in unreadable and "}" not in unreadable, where + (unreadable,)
            assert unreadable != zero, where + (unreadable,)


def test_the_three_imports_surfaces_agree_about_the_excluded_count_795():
    """One payload, one answer -- across all three surfaces that state it.

    Making only the `--count` line strict was a regression dressed as a fix:
    the paged listing and the `--summary` card still tested the same key with
    `isinstance(int)`, so a bridge reporting it as text got the denominator
    from one surface and silence from the other two, and a bool got
    "(True self-defined excluded)", "// True self-defined export(s) excluded"
    and "self-defined excluded: True" -- three descriptions of one payload,
    which is worse than the single wrong answer they agreed on before.

    Round-4 review found the repair had left the DECISION duplicated three
    times and the copies disagreeing on the one shape this matrix did not
    probe: a NEGATIVE count was stated by the `--count` line and dropped
    silently by the other two, where base had agreed. It also found the
    listing's unreadable branch measured by nothing -- every assertion here
    was satisfied by the trailing `@_discloses` boundary note, which the
    renderer gets whether or not it states the row itself. So the property is
    now asserted per surface on the renderer's OWN body, with the boundary
    note cut off.
    """
    from bn import formatters
    from bn.commands.misc import _imports_count_text

    def surfaces(excluded):
        return (_imports_count_text({"count": 9, "self_defined_excluded": excluded}),
                formatters._render_name_address_list_text(
                    {"items": [], "total": 0, "self_defined_excluded": excluded}),
                formatters._render_imports_summary_text(
                    {"total_symbols": 9, "self_defined_excluded": excluded}))

    def bodies(rendered):
        """Each surface's own text, with the shared boundary note removed.

        `@_discloses` appends `! malformed <key> field: ...` to EVERY renderer
        that recorded a skew, so an assertion over the whole string is
        satisfied by the boundary even when the renderer states nothing --
        which is how the listing's `elif _field_skewed` branch shipped
        unmeasured. Cutting the note is what makes each surface answer for
        itself."""
        return tuple(r.split("\n! malformed")[0] for r in rendered)

    silent = bodies((_imports_count_text({"count": 9}),
                     formatters._render_name_address_list_text({"items": [], "total": 0}),
                     formatters._render_imports_summary_text({"total_symbols": 9})))

    # A text-spelled count IS a count, and every surface states it exactly as
    # it states the integer spelling.
    assert surfaces("3") == surfaces(3)
    for rendered in surfaces("3"):
        assert "3" in rendered and "excluded" in rendered, rendered

    # Every shape no count reads out of is stated AS unreadable, by each
    # surface in its own words -- so the three agree, and none of them renders
    # byte-identically to the page where the key claimed nothing.
    #
    # A NEGATIVE count is in this set on purpose: `_count_field` reads `-02`
    # back as -2 by the #866 contract, but a survey cannot exclude a negative
    # number of symbols, so it is not a count either. Base agreed (all three
    # silent); the round-3 repair made the `--count` line state `(-2
    # self-defined excluded)` while the other two stayed silent.
    for excluded in (True, {"n": 3}, [1, 2, 3], "lots", 1.5, -2, "-02"):
        rendered = surfaces(excluded)
        for one in rendered:
            assert f"{excluded}" not in one, (excluded, one)
            assert "malformed self_defined_excluded field" in one, (excluded, one)
        for surface, body, quiet in zip(("count", "listing", "summary"),
                                        bodies(rendered), silent):
            assert body != quiet, (
                f"the imports {surface} surface renders an unreadable "
                f"{excluded!r} byte-identically to a payload that claimed "
                "nothing, so the whole disclosure is the shared boundary "
                "note -- state it on the surface itself")

    # ...and an ABSENT key claimed nothing, so every surface stays silent.
    for rendered in (_imports_count_text({"count": 9}),
                     formatters._render_name_address_list_text({"items": [], "total": 0}),
                     formatters._render_imports_summary_text({"total_symbols": 9})):
        assert "excluded" not in rendered and "malformed" not in rendered, rendered


def test_estimate_output_preflights_the_raw_bytes_read_796(fake_transport, capsys):
    """#796: `read --encoding bytes` is a SECOND emit path, and it must preflight
    like the first one.

    `read` is marked estimable, but its `--encoding bytes` branch returns before
    `_call` and wrote the payload straight to `sys.stdout.buffer` -- so
    `--estimate-output` was accepted and ignored at rc 0, dumping the very bytes
    the flag's own help promises it prints INSTEAD of ("the read still runs;
    nothing is written"). The same command with `--encoding hex` printed the
    estimate, so one command's two halves disagreed about what the flag means.
    """
    payload = "41" * 64                      # 64 bytes of 'A'
    fake_transport({"read": {"ok": True, "result": {
        "kind": "bytes", "address": "0x401000", "length": 64, "hex": payload}}})

    assert bn.cli.main(["read", "0x401000", "--length", "64", "--encoding", "bytes",
                        "--estimate-output", "--target", "active"]) == 0
    text = capsys.readouterr().out
    assert "estimated: true" in text
    assert "tokens: " in text and "tokenizer: estimate" in text
    assert "bytes: 64" in text                   # the raw payload's real size
    assert "--length" in text                    # this command's own slicing knob
    assert "AAAA" not in text                    # ...and NOT the payload itself

    # Machine-readable under --format json, and it measures the RAW byte payload
    # (64 bytes), not a hex rendering of it.
    assert bn.cli.main(["read", "0x401000", "--length", "64", "--encoding", "bytes",
                        "--estimate-output", "--format", "json",
                        "--target", "active"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["estimated"] is True and envelope["format"] == "bytes"
    assert envelope["bytes"] == 64 and envelope["tokens"] > 0
    assert envelope["summary"] == {"kind": "bytes", "address": "0x401000", "length": 64}
    assert "hex" not in envelope

    # Without the flag the raw bytes still reach stdout unchanged: the preflight
    # is opt-in and replaces nothing when it is not asked for.
    assert bn.cli.main(["read", "0x401000", "--length", "64", "--encoding", "bytes",
                        "--target", "active"]) == 0
    assert capsys.readouterr().out == "A" * 64


def test_estimate_output_keeps_partial_raw_read_disclosure_796_827(fake_transport, capsys):
    # A capped read uses the raw-byte emit path. Its preflight must keep the
    # bridge's partial-read facts while replacing the bytes with an estimate.
    fake_transport({"read": {"ok": True, "result": {
        "address": "0x401000", "length": 4, "hex": "41424344",
        "capped": True, "requested_length": 200000,
        "note": "capped at 100000 bytes (requested 200000)",
    }}})

    assert bn.cli.main([
        "read", "0x401000", "--length", "200000", "--encoding", "bytes",
        "--estimate-output", "--format", "json", "--target", "active",
    ]) == 0
    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope["estimated"] is True and envelope["bytes"] == 4
    assert envelope["summary"]["capped"] is True
    assert envelope["summary"]["requested_length"] == 200000
    assert "ABCD" not in captured.out
    assert "capped at 100000 bytes (requested 200000)" in captured.err


def test_estimate_output_preflights_a_large_read_796(fake_transport, capsys):
    """#796: `--estimate-output` on the reads whose cost you want to know FIRST.

    The issue's own repro was `bn function list --limit 5 --estimate-output` ->
    `error: unrecognized arguments` (rc 2), with no way to learn a read's size
    before paying for it in context. The flag is accepted by every command that
    renders a payload; under text it prints the size and this command's own
    slicing knob, and it does NOT print the rows.
    """
    calls = fake_transport({"list_functions": {"ok": True, "result": {
        "kind": "functions",
        "items": [{"name": f"sub_{i:06d}", "address": hex(0x401000 + i * 0x10)}
                  for i in range(200)],
        "total": 200, "offset": 0, "limit": 5, "returned": 200, "has_more": True}}})

    rc = bn.cli.main(["function", "list", "--limit", "5", "--estimate-output",
                      "--target", "active"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "estimated: true" in out
    assert "tokens: " in out and "tokenizer: estimate" in out
    assert "--limit" in out                      # the slicing knob this command takes
    assert "sub_000000" not in out               # ...and NOT the payload itself
    assert calls[-1]["op"] == "list_functions"

    # Under --format json the same run is machine-readable, so a caller can branch
    # on the cost without parsing prose.
    rc = bn.cli.main(["function", "list", "--limit", "5", "--estimate-output",
                      "--format", "json", "--target", "active"])
    assert rc == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["estimated"] is True and envelope["tokens"] > 0
    assert envelope["summary"]["total"] == 200
    assert "items" not in envelope


@pytest.mark.parametrize(("argv", "op"), [
    (["strings", "--count"], "strings"),
    (["sections", "--count"], "sections"),
    (["function", "list", "--count"], "list_functions"),
    (["function", "search", "parse", "--count"], "search_functions"),
    (["exports", "list", "--count"], "list_exports"),
    (["imports", "--count"], "imports"),
    (["imports", "--summary"], "imports"),
])
def test_aggregate_estimate_omits_slice_advice(argv, op, fake_transport, capsys):
    """#1125: an aggregate refuses paging and has no smaller window."""
    result = {"count": 3, "total": 3}
    if op == "list_exports":
        result["duplicates_collapsed"] = 0
    fake_transport({op: {"ok": True, "result": result}})
    assert bn.cli.main([*argv, "--estimate-output", "--format", "json",
                        "--target", "active"]) == 0
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["estimated"] is True
    assert "rerun" not in estimate


def test_spilled_aggregate_offers_only_file_advice(fake_transport, monkeypatch, capsys):
    monkeypatch.setenv("BN_SPILL_TOKENS", "1")
    fake_transport({"imports": {"ok": True, "result": {"summary": {"total": 3}}}})
    assert bn.cli.main(["imports", "--summary", "--format", "json",
                        "--target", "active"]) == 0
    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope["spilled"] is True
    assert set(re.findall(r"--[a-z-]+", envelope["rerun"])) == {"--out"}
    assert "--limit" not in captured.err and "--offset" not in captured.err


def test_numeric_count_estimate_keeps_window_advice(fake_transport, capsys):
    fake_transport({"disasm": {"ok": True, "result": {"instructions": []}}})
    assert bn.cli.main(["disasm", "parse", "--count", "5", "--estimate-output",
                        "--format", "json", "--target", "active"]) == 0
    assert "--count" in json.loads(capsys.readouterr().out)["rerun"]


def test_estimate_output_covers_per_function_reads_796(fake_transport, capsys):
    """The same preflight for the large PER-FUNCTION reads (`decompile`, `il`,
    `strings`), whose cost is the one an agent most often misjudges: the flag
    reports the size of the rendering the caller would have received, and names
    that command's own slicing flag (`decompile`/`il` slice with --lines)."""
    fake_transport({
        "decompile": {"ok": True, "result": {"text": "int parse_hdr(char *p)\n{\n" + "  *p++;\n" * 500 + "}\n"}},
        "strings": {"ok": True, "result": {
            "items": [{"address": hex(0x402000 + i), "length": 5, "chars": 5,
                       "type": "ascii", "value": f"str{i}"} for i in range(50)],
            "total": 50, "offset": 0, "limit": 50, "returned": 50, "has_more": False,
            "filtered": 0}},
    })

    assert bn.cli.main(["decompile", "parse_hdr", "--estimate-output",
                        "--target", "active"]) == 0
    decompile_out = capsys.readouterr().out
    assert "estimated: true" in decompile_out
    assert "--lines START:END" in decompile_out
    assert "*p++" not in decompile_out            # the decompilation is NOT printed
    assert "tokens: " in decompile_out

    assert bn.cli.main(["strings", "--estimate-output", "--target", "active"]) == 0
    strings_out = capsys.readouterr().out
    assert "estimated: true" in strings_out
    assert "--limit" in strings_out
    assert '"str0"' not in strings_out            # the rows are NOT printed


# Argument values that make a read command's parser accept an invocation, keyed
# by the registry's OWN argument name (positionals) or the parser's `dest`
# (required options). One vocabulary, not a per-command argv list: a command
# that grows a required argument this table cannot fill fails the sweep loudly
# instead of silently dropping out of the coverage claim.
_ESTIMATE_ARG_VALUES = {
    "identifier": "main", "callee": "main", "function": "main",
    "name": "Widget", "query": "a", "address": "0x401000",
    "type_name": "int32_t", "struct_name": "hdr",
    "at": "0x401000", "var": "x#1", "start": "0x401000", "end": "0x402000",
    "arg_index": "1",
    "length_pos": "4",
}
# One permissive reply for every op. The sweep is about which EMIT PATH a
# handler takes, not about any single op's payload shape.
_ESTIMATE_STUB = {"ok": True, "result": {
    "kind": "probe", "items": [], "total": 0, "offset": 0, "limit": bn.cli._DEFAULT_PAGE_LIMIT,
    "query": _ESTIMATE_ARG_VALUES["query"],
    "returned": 0, "has_more": False, "count": 0, "hex": "41414141",
    "duplicates_collapsed": 0,
    "text": "probe\n", "name": "probe", "address": "0x401000",
}}


def _estimate_emit_modes(leaf_parser):
    """Every alternate emit mode a command's OWN parser offers, derived from it.

    A handler is free to branch on its own flags and take a different way out --
    `read --encoding bytes` returns before `_call` and writes to
    `sys.stdout.buffer` -- so sweeping the boolean flags and every value of
    every choice flag is what reaches the second path. Deriving the modes from
    the parser (rather than listing them) is what makes the sweep grow with the
    surface instead of going stale the next time a handler grows a branch.
    """
    import argparse

    modes = [[]]
    for action in leaf_parser._actions:
        if not action.option_strings:
            continue
        flag = action.option_strings[0]
        # --out is mutually exclusive with the flag under test (argparse rc 2),
        # --stdin would block on a tty, and --help exits before dispatch.
        if flag in ("--estimate-output", "--out", "--help", "--stdin"):
            continue
        if isinstance(action, argparse._StoreTrueAction):
            modes.append([flag])
        elif action.choices:
            modes.extend([flag, str(choice)] for choice in action.choices)
    return modes


def _estimate_required_flags(leaf_parser):
    """The command's own REQUIRED options, filled from the shared vocabulary.

    Derived from the parser rather than listed per command: `dataflow defuse`
    needs `--var`, `evidence virtual-call` needs `--at`, and a command that
    grows a new required option must either be fillable or say so. A REQUIRED
    mutually exclusive group (`data vars --at | --start`) needs one member: the
    first fillable one is used."""
    argv, unfillable = [], []
    for action in leaf_parser._actions:
        if not action.option_strings or not action.required:
            continue
        if action.dest not in _ESTIMATE_ARG_VALUES:
            unfillable.append(action.dest)
            continue
        argv += [action.option_strings[0], _ESTIMATE_ARG_VALUES[action.dest]]
    for group in leaf_parser._mutually_exclusive_groups:
        if not group.required:
            continue
        member = next((a for a in group._group_actions if a.dest in _ESTIMATE_ARG_VALUES), None)
        if member is None:
            unfillable.append("|".join(a.dest for a in group._group_actions))
            continue
        argv += [member.option_strings[0], _ESTIMATE_ARG_VALUES[member.dest]]
    return argv, unfillable


def _is_error_envelope(out: str) -> bool:
    """A refusal reported as a machine-readable envelope is not a payload."""
    try:
        return json.loads(out).get("ok") is False
    except (ValueError, AttributeError):
        return False


def _is_estimate_envelope(out: str) -> bool:
    """Did this invocation print the preflight instead of the payload?"""
    try:
        return json.loads(out).get("estimated") is True
    except (ValueError, AttributeError):
        return any(line.strip() == "estimated: true" for line in out.splitlines())


# Public read paths that promise estimator support, independent of registry
# flags. Keep the contract explicit so removing an estimable flag cannot also
# remove that command from the behavioral sweep. Dual-role group nodes (`types`
# and `exports`) deliberately do not advertise the flag; use their leaf reads.
_ESTIMATE_SUPPORTED_READ_PATHS = {
    ("target", "info"),
    ("dataflow", "defuse"),
    ("dataflow", "callgraph"),
    ("dataflow", "values"),
    ("function", "list"),
    ("function", "search"),
    ("function", "info"),
    ("decompile",),
    ("il",),
    ("function", "structured-il"),
    ("disasm",),
    ("function", "cfg"),
    ("xrefs",),
    ("callsites",),
    ("strings",),
    ("imports",),
    ("exports", "list"),
    ("sections",),
    ("data", "vars"),
    ("data", "symbols"),
    ("read",),
    ("comment", "list"),
    ("comment", "get"),
    ("proto", "get"),
    ("local", "list"),
    ("types", "show"),
    ("struct", "show"),
}


def test_estimate_output_is_advertised_only_where_it_is_implemented_796(
        fake_transport, capsys, monkeypatch):
    """#796 review: the flag lives on the code path that implements it, not on
    every command that happens to share an output-option group.

    The wide placement advertised `--estimate-output` on all 90 leaf parsers while
    only the `_call` -> `_render_result` path honors it, so `bn close`, `bn save`,
    `bn load`, `bn refresh` and `bn py exec` executed their side effect and then
    printed a byte count over the outcome (`save` wrote a BNDB while the flag's own
    help promised nothing was written), and 18 `_emit_result` commands ignored it
    outright -- `bn capabilities --estimate-output` printed the very payload the
    flag exists to avoid.

    The rule is the `fanout=True` precedent (#169 L1 review): an EXPLICIT
    allow-list on the registry. What proves the allow-list is a coverage claim
    rather than a wish is the independent supported-read contract and the sweep
    below, which RUNS every supported command in every emit mode its parser offers.

    That is deliberately not a source-text derivation. The previous version of
    this test derived the set by grepping each handler for `_call(` with no
    `_mutate`/`_emit_result` beside it, and `read` satisfies that grep while its
    `--encoding bytes` branch returns above the `_call` and writes the payload
    straight to `sys.stdout.buffer` -- a second emit path no reading of the
    source's call names can see, which shipped the flag accepted-and-ignored at
    rc 0 on exactly the read whose size a caller most wants to preflight.
    """
    import argparse

    parser = bn.cli.build_parser()
    # `main()` rebuilds the whole argparse tree per call (~110 ms x 285 probes),
    # and it only ever PARSES with it -- nothing below mutates parser state --
    # so the sweep hands it the one tree it already built.
    monkeypatch.setattr(bn.cli, "build_parser", lambda: parser)

    def leaf(path):
        current = parser
        for name in path:
            action = next(a for a in current._actions
                          if isinstance(a, argparse._SubParsersAction))
            current = action.choices[name]
        return current

    advertised = {tuple(spec["path"]) for spec in bn.cli._COMMANDS
                  if "--estimate-output" in bn.cli._known_option_strings(leaf(spec["path"]))}
    marked = {tuple(spec["path"]) for spec in bn.cli._COMMANDS if spec.get("estimable")}

    # A DUAL-ROLE node (`types`, `exports`) is a leaf AND a group: argparse builds
    # ONE parser for both roles, so a flag attached there is accepted BEFORE the
    # subcommand is dispatched -- `bn types --estimate-output declare ...` ran the
    # declaration and printed a byte count over it, and `bn types --estimate-output
    # show X` had the flag clobbered back to False by the leaf default (#251's
    # hazard, on the one node class where an "intermediate" parser and a leaf are
    # the same object). The builder therefore declines to advertise it on any
    # group node, derived from the registry rather than a second hand-kept list --
    # and that derivation is what the assertions below check in both
    # directions, so neither a new command nor a new subcommand can reopen it.
    groups = {tuple(spec["path"])[:i] for spec in bn.cli._COMMANDS
              for i in range(1, len(tuple(spec["path"])))}
    assert groups, "no group paths at all -- the derivation is broken"
    assert all("--estimate-output" not in bn.cli._known_option_strings(leaf(path))
               for path in groups), (
        "a GROUP parser carries --estimate-output, so it is accepted before the "
        "subcommand is dispatched: a mutation behind it runs while its outcome is "
        f"replaced by a size ({sorted(p for p in groups if '--estimate-output' in bn.cli._known_option_strings(leaf(p)))})")

    assert advertised == marked - groups, (
        f"advertised {sorted(advertised - (marked - groups))} without being marked, "
        f"or marked-and-advertisable but not advertised "
        f"{sorted((marked - groups) - advertised)}")
    assert advertised == _ESTIMATE_SUPPORTED_READ_PATHS, (
        "estimator support differs from the explicit supported-read contract: "
        f"missing {sorted(_ESTIMATE_SUPPORTED_READ_PATHS - advertised)}, "
        f"unexpected {sorted(advertised - _ESTIMATE_SUPPORTED_READ_PATHS)}")

    # THE COVERAGE CLAIM, observed. One invariant over every supported read in
    # every emit mode its parser offers: whatever lands on stdout is the
    # ESTIMATE ENVELOPE or a machine-readable refusal -- never a payload -- and
    # a run that exits 0 produced the envelope. A handler that reaches an emit
    # path the flag does not gate lands in `leaked` with the argv that got there.
    positionals = {tuple(spec["path"]): [a[0][0] for a in spec["args"]
                                         if not a[0][0].startswith("-")]
                   for spec in bn.cli._COMMANDS}
    leaked, emitted, covered = [], 0, set()
    for path in sorted(_ESTIMATE_SUPPORTED_READ_PATHS):
        required, unfillable = _estimate_required_flags(leaf(path))
        unfillable += [p for p in positionals[path]
                       if p not in _ESTIMATE_ARG_VALUES]
        assert not unfillable, (
            f"{' '.join(path)} takes arguments this sweep cannot synthesize "
            f"({unfillable}); add them to _ESTIMATE_ARG_VALUES rather than "
            "letting the command drop out of the coverage claim")
        # A NONEXISTENT instance id on every probe, never a bare `--target
        # active`. The transport is stubbed here so nothing can leave the
        # process either way, but `active` resolves to whatever target some
        # other session has focused, and a sweep this wide is exactly the shape
        # that must not depend on a fixture to stay harmless: if a change ever
        # re-routes one of these invocations past the stub, it must find
        # nothing on the other end rather than a live view.
        base = (list(path)
                + [_ESTIMATE_ARG_VALUES[p] for p in positionals[path]]
                + required
                + ["--instance", "prfleet-nonexistent-879", "--target", "active"])
        for mode in _estimate_emit_modes(leaf(path)):
            argv = base + mode + ["--estimate-output"]
            fake_transport(default=_ESTIMATE_STUB)
            try:
                rc = bn.cli.main(argv)
            except SystemExit as exc:                 # argparse refusals
                rc = exc.code
            out = capsys.readouterr().out
            estimated = _is_estimate_envelope(out)
            if rc == 0:
                emitted += 1
                covered.add(path)
            if estimated:
                continue
            if rc == 0 or (out.strip() and not _is_error_envelope(out)):
                leaked.append((" ".join(argv), out[:160]))
    assert not leaked, (
        "these invocations of --estimate-output put something other than the "
        f"estimate envelope on stdout: {leaked[:6]}")
    # ...and the sweep cannot quietly degrade into "every probe errored out":
    # every supported read reached an emitting path at least once.
    assert covered == _ESTIMATE_SUPPORTED_READ_PATHS, (
        "never reached an emitting path: "
        f"{sorted(_ESTIMATE_SUPPORTED_READ_PATHS - covered)}")
    assert emitted, "no probe reached an emit path at all"


def test_estimate_output_is_not_advertised_on_mutations_or_side_effecting_commands_796(
        fake_transport, capsys):
    """The other half of the scoping: the commands that must never take it.

    A mutation prints a status line because that line IS the answer (#645), and a
    side-effecting `_call` command (`save`/`close`/`load`/`refresh`/`py exec`)
    performs its work and then reports it -- for both, `--estimate-output` would
    replace an outcome with a byte count. Neither advertises the flag, so both
    refuse it the way argparse refuses any unknown option (rc 2), before any
    request is sent.
    """
    import argparse

    a_mutation = bn.cli._selected_parser_for_argv(
        bn.cli.build_parser(), ["comment", "set", "0x401000", "note"])
    assert "--estimate-output" not in bn.cli._known_option_strings(a_mutation)

    parser = bn.cli.build_parser()
    calls = fake_transport()

    # An argparse refusal exits 2 the same way a usage error always does (the
    # text-format path raises SystemExit; see `test_argparse_error_text_format_
    # keeps_stdout_empty`), so the flag is refused by the PARSER, not by a gate
    # somebody has to remember to write.
    with pytest.raises(SystemExit) as refused:
        bn.cli.main(["comment", "set", "0x401000", "note", "--estimate-output",
                     "--target", "active"])
    assert refused.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert not calls                       # refused by the parser, before the request

    # THE DUAL-ROLE NODES, behaviourally. The flag must not be accepted BEFORE the
    # subcommand, because that occurrence belongs to the group parser: the
    # mutation behind it (`types declare`) executed and reported a size in R2 of
    # this review, and the read behind it (`types show`) ran with the flag
    # silently dropped by the leaf default. Both refuse now, before any request.
    for argv in (["types", "--estimate-output", "declare",
                  "struct DF879Leak { int a; int b; };"],
                 ["types", "--estimate-output", "show", "DF879Leak"],
                 ["exports", "--estimate-output", "list"]):
        calls = fake_transport()
        with pytest.raises(SystemExit) as hijacked:
            bn.cli.main(argv + ["--target", "active"])
        assert hijacked.value.code == 2, argv
        captured = capsys.readouterr()
        assert "unrecognized arguments: --estimate-output" in captured.err, argv
        assert captured.out == "", argv        # NO payload
        assert not calls, argv                 # and NO side effect

    for path in (["save"], ["close"], ["target", "close"], ["load"], ["refresh"],
                 ["py", "exec"]):
        current = parser
        for name in path:
            action = next(a for a in current._actions
                          if isinstance(a, argparse._SubParsersAction))
            current = action.choices[name]
        assert "--estimate-output" not in bn.cli._known_option_strings(current), path

    # Where it IS advertised, the two answers to "where does this go" are refused
    # by argparse's own mutually exclusive group rather than one silently winning:
    # a caller who asked for a size AND a file asked for two different things.
    calls = fake_transport({"list_functions": {"ok": True, "result": {
        "items": [], "total": 0, "offset": 0, "limit": 5, "returned": 0,
        "has_more": False}}})
    with pytest.raises(SystemExit) as conflicting:
        bn.cli.main(["function", "list", "--estimate-output", "--out", "/tmp/bn-est.json",
                     "--target", "active"])
    assert conflicting.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    assert not calls


def test_imports_text_names_callers_and_discloses_unversioned_imports_1037(fake_transport, capsys):
    """#1037 items 5 and 6: `--with-callers` prints each import's capped callers
    with the full count; an unreadable ref list is unknown, never 0; and a
    null library says why and names DT_NEEDED as the only source of the list."""
    calls = fake_transport({"imports": {"ok": True, "result": {
        "kind": "imports",
        "items": [
            {"name": "Registry::get", "raw_name": "_ZN8Registry3getEv", "address": "0x401140",
             "kind": "function", "library": None, "namespace": "",
             "library_note": NOTE,
             "code_ref_count": 9, "caller_count": 9,
             "callers": [{"address": hex(0x401200 + i * 0x10), "name": f"start_{i}",
                          "display_name": f"start_{i}"} for i in range(8)]},
            {"name": "puts", "raw_name": "puts", "address": "0x401150", "kind": "function",
             "library": "libc.so.6", "library_source": "symbol-version", "namespace": "",
             "code_ref_count": 0, "caller_count": 0, "callers": []},
            {"name": "dup", "raw_name": "dup", "address": "0x401160", "kind": "function",
             "library": "libc.so.6", "library_source": "namespace", "namespace": "libc.so.6",
             "code_ref_count": None, "caller_count": None, "callers": [],
             "callers_note": "code refs could not be read: RuntimeError: gone"},
        ],
        "total": 3, "offset": 0, "limit": 100, "returned": 3, "has_more": False,
        "library_unattributed": 1, "needed_libraries": ["libreg.so", "libc.so.6"],
        "unattributed_note": NOTE,
        "callers_cap": 8,
    }}})
    assert bn.cli.main(["imports", "--target", "active", "--with-callers"]) == 0
    out = capsys.readouterr().out
    assert ("0x401140  Registry::get (raw: _ZN8Registry3getEv)  "
            "[callers: start_0, start_1, start_2, start_3, start_4, start_5, start_6, "
            "start_7 (+1 more)]") in out
    assert "0x401150  puts [libc.so.6] (version requirement)  [callers: 0 functions]" in out
    assert ("0x401160  dup [libc.so.6] (BN namespace)  "
            "[callers unknown: code refs could not be read: RuntimeError: gone]") in out
    assert (f"// 1 import(s) carry no library ({NOTE}); this binary needs (DT_NEEDED): "
            "libreg.so, libc.so.6") in out
    # Counted off the rows: only `puts` is a measured zero.
    assert "// 1 import(s) show no recorded code refs" in out
    assert calls[-1]["params"]["with_callers"] is True
    assert "sysroot" not in calls[-1]["params"]


def test_strings_text_states_the_landing_pad_note_1037(fake_transport, capsys):
    """#1037 item 11: a 0-reference row on a binary with `.gcc_except_table`
    says why 0 may not mean unused; the xrefs card says the same."""
    note = ("this binary has .gcc_except_table: C++ catch blocks are entered through "
            "landing pads that only that table points at, and BN does not analyse a "
            "landing pad no function contains, so references from such code are not "
            "counted; 0 references does not show the address is unused")
    fake_transport({"strings": {"ok": True, "result": {
        "kind": "strings",
        "items": [{"address": "0x402015", "length": 12, "chars": 12, "type": "ascii",
                   "value": "catch failed", "section": ".rodata", "code_ref_count": 0,
                   "data_ref_count": 0, "xref_function_count": 0, "xref_functions": []}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
        "unreferenced_strings": 1, "unreferenced_note": note,
    }}})
    assert bn.cli.main(["strings", "--target", "active", "--with-xrefs"]) == 0
    assert f"// 1 listed string(s) show no references: {note}" in capsys.readouterr().out

    fake_transport({"xrefs": {"ok": True, "result": {
        "kind": "xrefs", "address": "0x402015", "items": [], "total": 0, "offset": 0,
        "limit": 100, "returned": 0, "has_more": False, "code_ref_count": 0,
        "data_ref_count": 0, "caller_function_count": 0, "unreferenced_note": note}}})
    assert bn.cli.main(["xrefs", "--target", "active", "0x402015"]) == 0
    assert f"note: {note}" in capsys.readouterr().out


def test_imports_summary_text_states_why_imports_are_unattributed_1037(fake_transport, capsys):
    """#1037 review: the summary must say why imports carry no library even when
    none is attributed, and name DT_NEEDED as the source of the needed list."""
    fake_transport({"imports": {"ok": True, "result": {
        "kind": "imports_summary", "total_symbols": 1,
        "needed_libraries": ["libA.so", "libc.so.6"],
        "by_library": {"(unattributed)": 1},
        "unattributed_note": NOTE,
        "namespaces": {"(none)": 1}, "by_kind": {"function": 1},
    }}})
    assert bn.cli.main(["imports", "--target", "active", "--summary"]) == 0
    out = capsys.readouterr().out
    assert "needed libraries (DT_NEEDED):\n  libA.so\n  libc.so.6" in out
    assert f"unattributed: {NOTE}" in out


def test_strings_all_targets_routes_each_rows_printed_read_to_its_target_1037(
        fake_transport, capsys):
    """#1037 review finding 4, fan-out face: each target's clipped row prints a
    `bn read` bound to THAT target."""
    value = "x" * 300
    fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "tgt-a"}, {"target_id": "tgt-b"}]},
        "strings": {"ok": True, "result": {"kind": "strings", "items": [{
            "address": "0x5000", "length": 300, "chars": 300, "type": "ascii",
            "value": value, "section": ".rodata"}],
            "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False}},
    })
    assert bn.cli.main(["strings", "--all-targets"]) == 0
    out = capsys.readouterr().out
    assert "`bn -t tgt-a read 0x5000 300 --encoding escaped`" in out
    assert "`bn -t tgt-b read 0x5000 300 --encoding escaped`" in out


def test_routing_never_rewrites_target_strings_1037(fake_transport, capsys):
    """#1037 review round 2, finding 5: the routing pass scanned rendered text,
    so a target literal `bn read 0x1234 4` was shown rewritten (chars unchanged),
    and a stray target backtick paired with the generated command's delimiter
    and left that command unrouted. Only bn's own command carries routing now."""
    literal = "literal `bn read 0x1234 4` end"
    stray = "`bn read 0x1000 5 " + "y" * 300
    fake_transport({"strings": {"ok": True, "result": {"kind": "strings", "items": [
        {"address": "0x6000", "length": 30, "chars": 30, "type": "ascii",
         "value": literal, "section": ".rodata"},
        {"address": "0x7000", "length": len(stray), "chars": len(stray), "type": "ascii",
         "value": stray, "section": ".rodata"}],
        "total": 2, "offset": 0, "limit": 100, "returned": 2, "has_more": False}}})
    assert bn.cli.main(["-i", "inst-a", "strings", "-t", "demod"]) == 0
    first, second = capsys.readouterr().out.splitlines()[:2]
    assert json.dumps(literal) in first and "-t demod" not in first
    assert second.startswith('0x7000  chars=318  ascii  "`bn read 0x1000 5 yyy')
    assert second.endswith(
        "full value: --format json or `bn -i inst-a -t demod read 0x7000 318 --encoding escaped`)")


def test_imports_footer_states_the_bridges_reason_not_a_fixed_claim_1037(fake_transport, capsys):
    """#1037 review round 3: the footer said "unversioned import" whatever the
    bridge knew; it now states the bridge's reason."""
    note = f"{NOTE}; symbol versions were not read: DT_SYMENT 32 is not the ABI symbol size 24"
    fake_transport({"imports": {"ok": True, "result": {
        "kind": "imports",
        "items": [{"name": "puts", "raw_name": "puts", "address": "0x401030",
                   "kind": "function", "library": None, "namespace": "",
                   "library_note": note}],
        "total": 1, "offset": 0, "limit": 100, "returned": 1, "has_more": False,
        "library_unattributed": 1, "needed_libraries": ["libc.so.6"],
        "unattributed_note": note,
    }}})
    assert bn.cli.main(["imports", "--target", "active"]) == 0
    out = capsys.readouterr().out
    assert f"// 1 import(s) carry no library ({note}); this binary needs (DT_NEEDED): libc.so.6" in out
    assert "unversioned" not in out


# --- #1042 item 2: names for address operands ----------------------------------


def test_data_vars_at_a_name_sends_at_and_prints_the_resolution_1042(fake_transport, capsys):
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_vars": {"ok": True, "result": {
            "kind": "data_vars", "has_more": False, "at": "0x420018",
            "resolved_symbols": [{"name": "sock_path", "kind": "data", "address": "0x420018"}],
            "items": [{"address": "0x420018", "name": "sock_path", "type": "char const*",
                       "width": 8, "pointer": "0x400cc8", "pointer_string": "demo.sock",
                       "section": ".data"}]}},
    })

    assert bn.cli.main(["data", "vars", "--at", "sock_path"]) == 0

    assert calls[1]["params"] == {"at": "sock_path", "limit": None}
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "note: resolved 'sock_path' as a data symbol @ 0x420018"
    assert '-> 0x400cc8 "demo.sock"' in lines[2]


def test_read_by_name_identifies_the_alternative_import_slot(fake_transport, capsys):
    fake_transport({"read": {"ok": True, "result": {
        "address": "0x2018", "length": 2, "hex": "0042", "ascii": ".B",
        "resolved_symbol": {"name": "labels", "kind": "data", "address": "0x2018",
                            "import_address": "0x2014"}}}})
    assert bn.cli.main(["read", "labels", "2", "-t", "active"]) == 0
    note = capsys.readouterr().out.splitlines()[0]
    assert "as a data symbol @ 0x2018" in note and "not the import slot @ 0x2014" in note


@pytest.mark.parametrize("argv, message", [
    (["data", "vars", "--start", "0x2000"], "--start needs --end"),
    (["data", "vars", "--at", "g_x", "--end", "0x10"], "--at takes no --end"),
])
def test_data_vars_refuses_a_half_window_before_sending_1042(fake_transport, capsys, argv, message):
    calls = fake_transport({})
    assert bn.cli.main(argv) == 2
    assert message in capsys.readouterr().err
    assert calls == []


def test_data_vars_at_with_no_variable_names_the_address_1042(fake_transport, capsys):
    fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_vars": {"ok": True, "result": {"kind": "data_vars", "has_more": False,
                                             "at": "0x420019", "items": []}},
    })
    assert bn.cli.main(["data", "vars", "--at", "0x420019"]) == 0
    assert capsys.readouterr().out.strip() == "none: no typed data variable starts at 0x420019"


def test_read_by_placeholder_name_prints_how_it_resolved_1042(fake_transport, capsys):
    fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "read": {"ok": True, "result": {
            "address": "0x420010", "length": 4, "hex": "01000000", "ascii": "....",
            "resolved_symbol": {"name": "data_420010", "kind": "placeholder",
                                "address": "0x420010"}}},
    })
    assert bn.cli.main(["read", "data_420010", "4"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("note: resolved 'data_420010' as the address its name spells "
                          "(no symbol has that name) @ 0x420010\n")
    assert "00420010: 01 00 00 00" in out


def test_raw_byte_read_puts_the_resolution_on_stderr_not_in_the_payload_1042(
        fake_transport, capsysbinary):
    fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "read": {"ok": True, "result": {
            "address": "0x420018", "length": 2, "hex": "c80c", "ascii": "..",
            "resolved_symbol": {"name": "sock_path", "kind": "data", "address": "0x420018"}}},
    })
    assert bn.cli.main(["read", "sock_path", "2", "--encoding", "bytes"]) == 0
    captured = capsysbinary.readouterr()
    assert captured.out == b"\xc8\x0c"
    assert b"resolved 'sock_path' as a data symbol @ 0x420018" in captured.err


def test_data_symbols_forwards_query_only_when_given_1042(fake_transport, capsys):
    envelope = {"ok": True, "result": {"kind": "data_symbols", "total": 1, "offset": 0,
                                       "limit": 100, "returned": 1, "has_more": False,
                                       "query": "sock", "items": [{"a": "0x420018", "n": "sock_path"}]}}
    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_symbols": envelope,
    })
    assert bn.cli.main(["data", "symbols", "--query", "sock"]) == 0
    assert calls[1]["params"] == {"offset": 0, "limit": 100, "query": "sock"}
    assert "0x420018  sock_path" in capsys.readouterr().out

    assert bn.cli.main(["data", "symbols"]) == 0
    assert "query" not in calls[-1]["params"]


def test_the_resolver_miss_prints_a_data_symbols_command_that_runs_1042(
        monkeypatch, fake_transport, capsys):
    """The miss names `bn data symbols --query <name>`; run it exactly as
    printed, with a name that needs shell quoting."""
    import shlex

    from _bridge_fakes import _FakeBV, _load_bridge

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    with pytest.raises(RuntimeError) as exc:
        instance.ctx._resolve_address_operand(_FakeBV(), "g it's")
    printed = str(exc.value).split("`")[1]
    argv = shlex.split(printed)
    assert argv[:3] == ["bn", "data", "symbols"]

    calls = fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "data_symbols": {"ok": True, "result": {"kind": "data_symbols", "total": 0, "offset": 0,
                                                "limit": 100, "returned": 0, "has_more": False,
                                                "items": []}},
    })
    assert bn.cli.main(argv[1:]) == 0
    assert calls[-1]["op"] == "data_symbols" and calls[-1]["params"]["query"] == "g it's"


def test_raw_byte_out_summary_states_the_resolved_address_not_the_name_1048(
        fake_transport, capsys, tmp_path):
    fake_transport({
        "list_targets": {"ok": True, "result": [{"target_id": "1:1:1", "selector": "demo_app.bndb"}]},
        "read": {"ok": True, "result": {
            "address": "0x420018", "length": 2, "hex": "c80c", "ascii": "..",
            "resolved_symbol": {"name": "sock_path", "kind": "data", "address": "0x420018"}}},
    })
    out = tmp_path / "ptr.bin"
    assert bn.cli.main(["read", "sock_path", "2", "--encoding", "bytes",
                        "--out", str(out), "--format", "json"]) == 0
    summary = json.loads(capsys.readouterr().out)["summary"]
    assert summary["address"] == "0x420018"
    assert summary["resolved_symbol"]["name"] == "sock_path"
    assert out.read_bytes() == b"\xc8\x0c"


# Every searchable list command takes its query positionally or as --query:
# agents write both (`bn imports strcpy` used to be an argparse error while
# `bn strings strcpy` worked).
_QUERY_COMMANDS = [
    (["imports"], "imports"),
    (["sections"], "sections"),
    (["data", "symbols"], "data_symbols"),
    (["comment", "list"], "list_comments"),
    (["strings"], "strings"),
]


@pytest.mark.parametrize("command,op", _QUERY_COMMANDS, ids=lambda v: " ".join(v) if isinstance(v, list) else v)
@pytest.mark.parametrize("spelling", [["memcpy"], ["--query", "memcpy"], ["memcpy", "--query", "memcpy"]],
                         ids=["positional", "flag", "both-equal"])
def test_a_list_query_is_accepted_positionally_or_as_a_flag(fake_transport, capsys, command, op, spelling):
    calls = fake_transport({op: {"ok": True, "result": {
        "items": [], "total": 0, "offset": 0, "limit": 100, "returned": 0, "has_more": False}}})
    assert bn.cli.main(["-t", "t.bin", *command, *spelling, "--format", "json"]) == 0
    assert calls[-1]["op"] == op
    assert calls[-1]["params"]["query"] == "memcpy"


@pytest.mark.parametrize("command,op", _QUERY_COMMANDS, ids=lambda v: " ".join(v) if isinstance(v, list) else v)
def test_two_different_list_queries_are_refused_before_sending(fake_transport, capsys, command, op):
    calls = fake_transport({op: {"ok": True, "result": {}}})
    assert bn.cli.main(["-t", "t.bin", *command, "memcpy", "--query", "strcpy"]) == 2
    assert "given twice with different values" in capsys.readouterr().err
    assert not calls
