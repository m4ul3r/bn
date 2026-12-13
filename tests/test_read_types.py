from __future__ import annotations

import importlib
import importlib.util
import io
import json
import socket
import sys
import threading
import time
import types
import weakref
from pathlib import Path

import pytest

from _bridge_fakes import *  # noqa: F401,F403


def _source_result(**groups: dict[str, object]) -> tuple[types.SimpleNamespace, list[str]]:
    """Platform type containers return named entries and diagnostic messages."""
    return types.SimpleNamespace(**{
        key: [types.SimpleNamespace(name=name, type=obj) for name, obj in groups.get(key, {}).items()]
        for key in ("types", "variables", "functions")
    }), []


def test_parse_declaration_source_uses_platform_parser_with_source_path(monkeypatch, tmp_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    recorded = {}

    class _Container:
        def parse_types_from_source(self, source, filename, **kwargs):
            recorded["filename"] = filename
            recorded["source"] = source
            recorded["kwargs"] = kwargs
            return _source_result(types={"Player": "struct Player"})

    class _SourceBV(_FakeBV):
        def __init__(self):
            super().__init__()
            self.platform = types.SimpleNamespace(type_container=_Container())

        def parse_types_from_string(self, declaration, **_):
            raise AssertionError("string parser should not be used when source parsing succeeds")

    header_path = tmp_path / "win32_min.h"
    header_path.write_text("typedef struct Player { int hp; } Player;", encoding="utf-8")
    bv = _SourceBV()

    parsed = instance._parse_declaration_source(bv, header_path.read_text(encoding="utf-8"), source_path=str(header_path))

    assert [name for name, _ in parsed["types"]] == ["Player"]
    assert recorded["filename"] == str(header_path)
    assert recorded["kwargs"]["include_dirs"] == [str(header_path.parent.resolve())]


@pytest.mark.parametrize("view_error", [
    SyntaxError("error: input:1:27 expected ';' at end of declaration"),
    RuntimeError("view parser could not import the requested library dependency"),
    SyntaxError("error: input:1:21 unknown type name 'missing_type'"),
])
def test_declaration_fallback_keeps_the_actual_view_error_1012(monkeypatch, view_error):
    """A platform-only unknown-type failure cannot replace the view's answer."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    class _Container:
        def parse_types_from_source(self, source, filename, **kwargs):
            return None, ["error: source.hpp:1:21 unknown type name 'pid_t'"]

    class _LibraryBV(_FakeBV):
        platform = types.SimpleNamespace(type_container=_Container())

        def parse_types_from_string(self, declaration, **_):
            raise view_error

    with pytest.raises(bridge.OperationFailure) as mutation_exc:
        instance._apply_operation(_LibraryBV(), {
            "op": "types_declare", "declaration": "struct Process { pid_t pid };",
        })
    assert mutation_exc.value.status == "invalid_request"
    assert str(view_error) in mutation_exc.value.message
    assert "unknown type name 'pid_t'" not in mutation_exc.value.message


def test_types_declare_discloses_the_include_root_it_actually_searched_825(
        monkeypatch, tmp_path):
    # #825 item 3: the header's parent directory becomes an implicit include
    # root, and the result never said so. The assertion that matters is not
    # that a key exists but that the DISCLOSED root is the SEARCHED one --
    # a disclosure computed independently could drift from the parse and
    # confidently name a directory that was never on the path.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    recorded = {}

    class _Container:
        def parse_types_from_source(self, source, filename, **kwargs):
            recorded["kwargs"] = kwargs
            return _source_result(types={"Player": "struct Player"})

    class _SourceBV(_FakeBV):
        def __init__(self):
            super().__init__()
            self.platform = types.SimpleNamespace(type_container=_Container())

    nested = tmp_path / "inc"
    nested.mkdir()
    header_path = nested / "outer.h"
    header_path.write_text("typedef struct Player { int hp; } Player;", encoding="utf-8")
    bv = _SourceBV()

    result = instance._op_types_declare(bv, {
        "op": "types_declare",
        "declaration": header_path.read_text(encoding="utf-8"),
        "source_path": str(header_path),
    })

    assert result["include_root"] == recorded["kwargs"]["include_dirs"][0]
    assert result["include_root"] == str(nested.resolve())


def test_types_declare_inline_declaration_discloses_no_include_root_825(monkeypatch):
    # Must-not-fire twin: an inline declaration has no file, so there is no
    # implicit root and the result must not grow the key at all. A reader
    # checking `"include_root" in result` must not see it on every declare.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    class _SourceBV(_FakeBV):
        def parse_types_from_string(self, declaration, **_):
            return _ParseResult(types={"Player": "struct Player"})

    result = instance._op_types_declare(_SourceBV(), {
        "op": "types_declare",
        "declaration": "typedef struct Player { int hp; } Player;",
    })

    assert "include_root" not in result


def test_types_declare_refuses_source_without_named_types(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    class _Container:
        def parse_types_from_source(self, source, filename, **kwargs):
            return _source_result(
                functions={"DirectInput8Create": "int32_t(void)"},
                variables={"GUID_SysKeyboard": "GUID"},
            )

    class _SourceOnlyBV(_FakeBV):
        def __init__(self):
            super().__init__()
            self.platform = types.SimpleNamespace(type_container=_Container())
            self.defined: list[tuple[str, str]] = []

        def parse_types_from_string(self, declaration, **_):
            raise AssertionError("string parser should not be used when source parsing succeeds")

        def get_type_by_name(self, name):
            return None

        def define_user_type(self, name, type_obj):
            self.defined.append((name, type_obj))

    bv = _SourceOnlyBV()

    with pytest.raises(bridge.OperationFailure) as exc:
        instance._op_types_declare(
            bv,
            {
                "op": "types_declare",
                "declaration": "extern const GUID GUID_SysKeyboard;",
                "source_path": "/tmp/win32_min.h",
            },
        )
    assert exc.value.status == "invalid_request"
    assert "no named types" in exc.value.message
    assert exc.value.observed["defined_types"] == {}
    assert exc.value.observed["parsed_functions"] == ["DirectInput8Create"]
    assert exc.value.observed["parsed_variables"] == ["GUID_SysKeyboard"]
    assert bv.defined == []


@pytest.mark.parametrize("from_file", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_types_declare_refuses_missing_member_before_overwriting_layout(
        monkeypatch, tmp_path, from_file, legacy):
    """BN normally accepts `int;` and returns an empty structure on both parsers."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    original = _FakeType("struct Card", width=4, members=[_FakeMember(0, "value", "int")])
    empty = _FakeType("struct Card", width=1, members=[])

    class _Container:
        def parse_types_from_source(self, source, filename, *, options, **kwargs):
            if "int;" in source and "-Werror=missing-declarations" in options:
                return None, ["declaration does not declare anything"]
            return _source_result(types={"Card": empty})

    class _View(_FakeBV):
        platform = types.SimpleNamespace(
            parse_types_from_source=lambda *a, **kw: _ParseResult(types={"Card": empty}),
        )
        if not legacy:
            platform.type_container = _Container()

        def parse_types_from_string(self, source, *, options=(), **kwargs):
            if from_file:
                assert kwargs["include_dirs"] == [str(tmp_path.resolve())]
                assert source.startswith(f'#line 1 {json.dumps(str(tmp_path / "cards.h"))}\n')
            if "int;" in source and "-Werror=missing-declarations" in options:
                raise SyntaxError("declaration does not declare anything")
            return _ParseResult(types={"Card": empty})

        def define_user_type(self, name, type_obj):
            self.types[str(name)] = type_obj

    bv = _View(types_={"Card": original})
    op = {"op": "types_declare", "declaration": "struct Card { int; };"}
    if from_file:
        op["source_path"] = str(tmp_path / "cards.h")
    with pytest.raises(bridge.OperationFailure) as exc:
        instance._op_types_declare(bv, op)
    assert exc.value.status == "invalid_request"
    assert "declaration does not declare anything" in exc.value.message
    assert bv.get_type_by_name("Card") is original

    # Explicit empty definitions, including ones with comments, remain legal.
    instance._op_types_declare(bv, {**op, "declaration": "struct Card { /* empty */ };"})
    assert bv.get_type_by_name("Card").members == []


def test_types_declare_refuses_a_partially_dropped_declaration_760(monkeypatch):
    """#760: the platform parser discards a declaration whose name collides with a
    built-in type WITHOUT raising, so a multi-declaration string defined one type,
    dropped another, and still reported `verified`. The drop is now a refusal --
    nothing is applied, so the caller cannot read a partial declaration as success.
    """
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    class _Container:
        def parse_types_from_source(self, source, filename, **kwargs):
            names = [name for name in ("widget_cfg_t",) if name in source]
            return _source_result(types={name: f"struct {name}" for name in names})

    class _PartialBV(_FakeBV):
        def __init__(self):
            super().__init__()
            self.platform = types.SimpleNamespace(type_container=_Container())
            self.defined: list[tuple[str, object]] = []

        def get_type_by_name(self, name):
            return None

        def define_user_type(self, name, type_obj):
            self.defined.append((name, type_obj))

    bv = _PartialBV()

    with pytest.raises(bridge.OperationFailure) as exc:
        instance._op_types_declare(
            bv,
            {
                "op": "types_declare",
                "declaration": (
                    "struct uint32_t { int shadow_x; }; "
                    "struct widget_cfg_t { int y; };"
                ),
            },
        )

    assert exc.value.status == "invalid_request"
    assert "define no named type" in exc.value.message
    assert exc.value.observed["dropped_declarations"] == [
        "struct uint32_t { int shadow_x; };"
    ]
    assert exc.value.observed["defined_types"] == ["widget_cfg_t"]
    assert bv.defined == []          # refused before anything is applied


def _declare_probe_bv(monkeypatch, *, good=("widget_a_t", "widget_b_t"),
                      variables=("widget_inst",), functions=(), raise_when=None):
    """A view whose platform parser behaves the way the real one does for #760.

    `good` are the names it materializes; anything else in an inspected fragment is
    dropped with no named type and no exception -- exactly how a declaration whose
    name collides with a built-in type disappears. `variables` come back through the
    `variables` slot, so a variable declaration with a brace initializer parses to
    zero types WITHOUT raising (the shape that broke an earlier cut of the guard).
    `functions` does the same for the prototype slot, the third bucket BN's parser
    returns and the one #778 is about. `raise_when` models a fragment that cannot
    parse on its own.
    """

    class _Container:
        def parse_types_from_source(self, source, filename, **kwargs):
            if raise_when is not None and raise_when(source):
                raise SyntaxError(f"cannot parse {source!r} alone")
            return _source_result(
                types={name: _FakeType(name, width=4, members=[])
                       for name in good if name in source},
                variables={name: "int" for name in variables if name in source},
                functions={name: "int ()" for name in functions if name in source},
            )

    class _DeclareBV(_FakeBV):
        def __init__(self):
            super().__init__()
            self.platform = types.SimpleNamespace(type_container=_Container())
            self.defined: list[str] = []
            self.types_defined: dict[str, object] = {}

        def get_type_by_name(self, name):
            return self.types_defined.get(str(name))

        def define_user_type(self, name, type_obj):
            self.types_defined[str(name)] = _FakeType(str(name), width=4, members=[])
            self.defined.append(str(name))

    return _DeclareBV()


def _declare(instance, bv, declaration):
    return instance._op_types_declare(
        bv, {"op": "types_declare", "declaration": declaration}
    )


def test_types_declare_refuses_a_drop_after_tricky_syntax_760(monkeypatch):
    """#760: the drop is caught even when earlier fragments carry the syntax that
    makes splitting hard -- a `;` inside a struct body and inside a comment."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(monkeypatch)

    with pytest.raises(bridge.OperationFailure) as exc:
        _declare(instance, bv, (
            "struct widget_a_t { char *s; }; "        # a `;` inside a body
            "/* ; */ struct uint32_t { int x; };"     # a `;` inside a comment
        ))

    assert exc.value.status == "invalid_request"
    assert any("uint32_t" in item for item in exc.value.observed["dropped_declarations"])
    assert bv.defined == []


def test_types_declare_refuses_a_drop_after_a_digit_separator_760(monkeypatch):
    """#760 review item 4: an odd `'` (a C++14 digit separator, which the parser
    accepts) used to open a quote, merge every later fragment into one and switch the
    guard off for the rest of the string."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(monkeypatch)

    with pytest.raises(bridge.OperationFailure) as exc:
        _declare(instance, bv, (
            "struct widget_a_t { int a; }; "
            "static const int widget_k = 1'000; "
            "struct uint32_t { int x; };"
        ))

    assert exc.value.status == "invalid_request"
    assert any("uint32_t" in item for item in exc.value.observed["dropped_declarations"])


def test_types_declare_refuses_a_drop_behind_a_nested_attribute_prefix_760(monkeypatch):
    """#760 review follow-up: `__attribute__((aligned(8)))` nests its parens, so a
    `[^)]*` prefix match stopped at the inner `)` and the drop stayed silent behind a
    prefix the docs claimed was covered."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(monkeypatch)

    with pytest.raises(bridge.OperationFailure) as exc:
        _declare(instance, bv, (
            "__attribute__((aligned(8))) struct uint32_t { int x; }; "
            "struct widget_a_t { int a; };"
        ))

    assert exc.value.status == "invalid_request"
    assert any("uint32_t" in item for item in exc.value.observed["dropped_declarations"])
    assert bv.defined == []


def test_types_declare_refuses_a_drop_after_a_wide_char_literal_760(monkeypatch):
    """#760 review follow-up: the digit-separator rule must key on a DIGIT, not any
    alphanumeric -- `L';'` is a character literal, and treating its opening quote as a
    separator left the literal's closing quote to swallow the rest of the string."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(monkeypatch)

    with pytest.raises(bridge.OperationFailure) as exc:
        _declare(instance, bv, (
            "struct widget_a_t { int a; }; "
            "wchar_t widget_w = L';'; "
            "struct uint32_t { int x; };"
        ))

    assert exc.value.status == "invalid_request"
    assert any("uint32_t" in item for item in exc.value.observed["dropped_declarations"])


def test_types_declare_allows_a_variable_declaration_with_a_brace_initializer_760(monkeypatch):
    """#760 review item 1: a variable declaration with a brace initializer is a USAGE,
    not a definition. An earlier cut of the classifier saw `{`, treated it as a body
    and refused the request -- breaking working input and diagnosing a variable as a
    dropped type declaration."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(monkeypatch, variables=("widget_inst",))

    result = _declare(instance, bv, (
        "struct widget_a_t { int a; }; "
        "struct widget_known_t widget_inst = {};"
    ))

    assert set(result["defined_types"]) == {"widget_a_t"}
    assert result["count"] == 1
    assert bv.defined == ["widget_a_t"]          # nothing refused, nothing extra applied


def test_types_declare_discloses_prototypes_it_cannot_apply_778(monkeypatch):
    """#778: a declaration carrying function/variable prototypes alongside its
    types applied only the types and still reported success, with nothing saying
    the rest had been left alone -- the caller had to infer it from a bare
    `parsed_function_count`. The types still land (refusing would reject the
    normal shape of a header, and #760 already settled that a variable
    declaration must not break the request); what changes is that the result now
    SAYS what it did not apply, and names the verbs that can."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(monkeypatch, functions=("widget_update",),
                           variables=("widget_inst",))

    result = _declare(instance, bv, (
        "struct widget_a_t { int a; }; "
        "int widget_update(struct widget_a_t *w); "
        "struct widget_known_t widget_inst = {};"
    ))

    # The type still lands -- this is a disclosure, not a refusal.
    assert set(result["defined_types"]) == {"widget_a_t"}
    assert bv.defined == ["widget_a_t"]
    unapplied = result["unapplied_prototypes"]
    assert unapplied["functions"] == ["widget_update"]
    assert unapplied["variables"] == ["widget_inst"]
    note = result["unapplied_note"]
    assert "NOT applied" in note
    # The note must point at the address-aware verbs, since the reason these
    # cannot be applied here is that a bare prototype carries no address.
    assert "proto set" in note and "data retype" in note


def test_types_declare_types_only_grows_no_disclosure_keys_778(monkeypatch):
    """The must-not-fire twin: an ordinary types-only declaration must read
    exactly as it did before, or every clean request pays for the disclosure."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(monkeypatch)

    result = _declare(instance, bv, "struct widget_a_t { int a; };")

    assert set(result["defined_types"]) == {"widget_a_t"}
    assert "unapplied_prototypes" not in result
    assert "unapplied_note" not in result


def test_types_declare_allows_a_multi_declaration_that_all_land_760(monkeypatch):
    """#760 negative control: ordinary multi-type input is untouched."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(monkeypatch)

    result = _declare(instance, bv, (
        "struct widget_a_t { int a; }; struct widget_b_t { int b; };"
    ))

    assert set(result["defined_types"]) == {"widget_a_t", "widget_b_t"}
    assert result["count"] == 2


def test_types_declare_allows_a_fragment_that_depends_on_an_earlier_one_760(monkeypatch):
    """#760: a fragment that only fails to parse alone because it uses a type an
    earlier fragment defines is skipped, not refused -- refusing it would turn a
    working declaration into an error."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _declare_probe_bv(
        monkeypatch,
        good=("widget_inner_t", "widget_outer_t"),
        raise_when=lambda source: (
            "widget_outer_t" in source and "widget_inner_t {" not in source
        ),
    )

    result = _declare(instance, bv, (
        "struct widget_inner_t { int a; }; "
        "struct widget_outer_t { struct widget_inner_t inner; };"
    ))

    assert set(result["defined_types"]) == {"widget_inner_t", "widget_outer_t"}


@pytest.mark.parametrize("source_path", [None, "/tmp/example.h"])
def test_live_fragment_probe_does_not_import_a_library_namesake_1058(monkeypatch, source_path):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    declaration = "typedef int sigset_t; struct Local { sigset_t s; };"
    imports = []

    def parse(source, *, import_dependencies=True, **kwargs):
        if declaration in source:
            return _ParseResult(types={"sigset_t": "int32_t", "Local": "struct Local"})
        if "struct Local" in source:
            if not import_dependencies:
                raise SyntaxError("cannot resolve sigset_t in isolation")
            imports.append("__sigset_t")
        return _ParseResult(types={"sigset_t": "int32_t"})

    bv.parse_types_from_string = parse
    result = instance._op_types_declare(
        bv, {"op": "types_declare", "declaration": declaration, "source_path": source_path})
    assert set(result["defined_types"]) == {"Local", "sigset_t"}
    assert not imports


def test_declared_types_verifier_rejects_an_empty_apply_result(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    verified = instance._verify_operation(_FakeBV(), {
        "op": "types_declare", "defined_types": {},
        "requested": {"declaration": "struct Example { int value; };"},
    })
    assert verified["status"] == "verification_failed"
    assert verified["observed"]["defined_types"] == {}


def test_op_types_declare_uses_canonical_defined_type_text(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    raw_type = _FakeType(
        "struct",
        width=0x2C,
        members=[
            _FakeMember(0x0, "state", "uint32_t"),
            _FakeMember(0x10, "transition_progress", "float"),
        ],
    )

    class _Container:
        def parse_types_from_source(self, source, filename, **kwargs):
            return _source_result(types={"DamageGaugeController": raw_type})

    class _CanonicalizingBV(_FakeBV):
        def __init__(self):
            super().__init__()
            self.platform = types.SimpleNamespace(type_container=_Container())

        def parse_types_from_string(self, declaration, **_):
            raise AssertionError("string parser should not be used when source parsing succeeds")

        def define_user_type(self, name, type_obj):
            canonical = _FakeType(
                f"struct {name}",
                width=type_obj.width,
                members=getattr(type_obj, "members", None),
            )
            super().define_user_type(name, canonical)

    bv = _CanonicalizingBV()

    result = instance._op_types_declare(
        bv,
        {
            "op": "types_declare",
            "declaration": "struct DamageGaugeController { int state; };",
            "source_path": "/tmp/controller.h",
        },
    )

    assert result["defined_types"] == {"DamageGaugeController": "struct DamageGaugeController"}
    verified = instance._verify_operation(bv, result)
    assert verified["status"] == "verified"
    assert verified["observed"]["defined_types"]["DamageGaugeController"] == "struct DamageGaugeController"

    # A real idempotent declaration still resolves and is a successful noop.
    repeated = instance._op_types_declare(
        bv, {"op": "types_declare", "declaration": "struct DamageGaugeController { int state; };"}
    )
    assert instance._verify_operation(bv, repeated)["status"] == "noop"
    assert bv.get_type_by_name("DamageGaugeController") is not None

    # Matching before-state cannot turn a missing live type into a noop.
    monkeypatch.setattr(bv, "get_type_by_name", lambda name: None)
    missing = instance._verify_operation(bv, repeated)
    assert missing["status"] == "verification_failed"
    assert missing["observed"]["defined_types"]["DamageGaugeController"] is None


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("output", [[], ["--format", "json"], ["--format", "json", "--summary"]])
def test_empty_type_parse_rolls_back_and_reports_reason(
        monkeypatch, capsys, preview, output):
    import bn.cli

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeCommentMutationBV(
        comments={0x1000: "original"}, memory={0x1000: b"\x00"}
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(bv, "parse_types_from_string", lambda declaration, **_: _ParseResult(), raising=False)
    result = instance._mutation("active", preview, [
        {"op": "set_comment", "address": "0x1000", "comment": "temporary"},
        {"op": "types_declare", "declaration": "struct Example { int value; };"},
    ])
    assert result["success"] is False
    assert result["committed"] is False
    assert result["rolled_back"] is True
    assert bv.get_comment_at(0x1000) == "original"
    assert result["results"][-1]["status"] == "invalid_request"

    monkeypatch.setattr(bn.cli, "send_request", lambda *a, **k: {"ok": True, "result": result})
    argv = ["types", "declare", "--target", "active", "struct Example { int value; };"]
    assert bn.cli.main(argv + (["--preview"] if preview else []) + output) == 3
    stdout = capsys.readouterr().out
    if "--summary" in output:
        summary = json.loads(stdout)
        assert summary["ok"] is False
        assert summary["failed_count"] == 1
        assert summary["noop_count"] == 0
        assert "no named types" in summary["first_error"]
    elif output:
        payload = json.loads(stdout)
        assert payload["ok"] is False
        assert payload["results"][-1]["status"] == "invalid_request"
    else:
        assert "mutation: committed" not in stdout
        assert "first_error:" in stdout
        assert "no named types" in stdout


def test_types_declare_malformed_declaration_is_clean_invalid_request(monkeypatch):
    """A malformed C declaration (the top `types declare` user mistake) raises a
    built-in SyntaxError from BN's parser -- which is NOT a RuntimeError/
    ValueError. It must surface as a clean invalid_request, not a leaked
    'SyntaxError:' class name or 'internal_error' (#122)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    class _BadDeclBV(_FakeBV):
        def parse_types_from_string(self, declaration, **_):
            raise SyntaxError("error: input:1:1 expected unqualified-id")

    bv = _BadDeclBV()
    with pytest.raises(bridge.OperationFailure) as excinfo:
        instance._apply_operation(bv, {"op": "types_declare", "declaration": "this is not valid C"})

    assert excinfo.value.status == "invalid_request"
    assert "could not parse declaration" in excinfo.value.message
    assert "SyntaxError" not in excinfo.value.message


def test_mutation_malformed_types_declare_reports_clean_failure_not_escape(monkeypatch):
    """End-to-end: a malformed types_declare must flow through the mutation
    machinery as a clean, reverted invalid_request -- it must NOT escape the
    pre-apply snapshot pass as a raw SyntaxError out of _mutation (#122)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    class _BadDeclMutationBV(_FakeMutationBV):
        def parse_types_from_string(self, declaration, **_):
            raise SyntaxError("error: input:1:1 expected unqualified-id")

    bv = _BadDeclMutationBV()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(bridge.mutation_engine, "_capture_function_snapshots", lambda ctx, bv_, fns: {})

    result = instance._mutation("active", False, [{"op": "types_declare", "declaration": "garbage @#$"}])

    assert result["success"] is False
    statuses = [r.get("status") for r in result["results"]]
    assert "invalid_request" in statuses
    joined = " ".join(r.get("message", "") for r in result["results"])
    assert "SyntaxError" not in joined


def test_parse_type_or_hint_shared_by_all_type_ops(monkeypatch):
    """set_prototype, local_retype, and struct_field_set all route their
    bv.parse_type_string through this helper, so an undefined-type reference
    yields a clean invalid_request + correct 'bn types declare' hint instead of
    a leaked exception class or BN's multi-line parser text (#122)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    me = bridge.mutation_engine

    class _BadParseBV(_FakeBV):
        def parse_type_string(self, decl, **_):
            raise SyntaxError("error: <unknown>: Reference to unknown type Foo\n1 error generated.")

    with pytest.raises(bridge.OperationFailure) as excinfo:
        me._parse_type_or_hint(instance.ctx, _BadParseBV(), {"op": "local_retype"}, "struct Foo*", label="type")

    msg = excinfo.value.message
    assert excinfo.value.status == "invalid_request"
    assert "bn types declare" in msg        # correct command spelling (not `type`)
    assert "declare it first" in msg
    assert "syntaxerror" not in msg.lower()  # no raw Python exception class
    assert "\n" not in msg                   # BN's multi-line parser text collapsed


def test_split_qualified_name_is_bracket_depth_aware(monkeypatch):
    """The ::-split for namespaced lookups must split only at bracket depth 0, so
    template arguments are not torn apart (#200)."""
    me = _load_bridge(monkeypatch).mutation_engine
    assert me._split_qualified_name("ns::demo::Foo") == ["ns", "demo", "Foo"]
    assert me._split_qualified_name("Foo") == ["Foo"]
    # '::' inside template args must NOT split
    assert me._split_qualified_name("__alloc_traits<std::allocator<char> >::pointer") == [
        "__alloc_traits<std::allocator<char> >",
        "pointer",
    ]
    # the leading 'std::' IS a top-level separator; only the '::' INSIDE the
    # template args must be preserved.
    assert me._split_qualified_name("std::vector<std::pair<int, long> >::iterator") == [
        "std",
        "vector<std::pair<int, long> >",
        "iterator",
    ]


def test_parse_type_or_hint_resolves_namespaced_user_type(monkeypatch):
    """BN's C type-string parser rejects a ::-qualified user type even when it is
    defined. local retype / field type should fall back to resolving it via a
    multi-component QualifiedName lookup (BN does NOT match the raw "::"-string,
    so a naive get_type_by_name(string) misses it) and build a name-preserving
    pointer, so a C++ class type applies without a flat-name alias (#200)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    me = bridge.mutation_engine

    class _NsBV(_FakeBV):
        def parse_type_string(self, decl, **_):
            # BN rejects the namespaced name outright.
            raise SyntaxError(
                "error: <unknown>:1:1 use of undeclared identifier 'ns'\n1 error generated."
            )

    # Registered the way BN registers a recovered namespaced type: under the
    # component tuple, NOT the raw "::"-joined string. A raw-string lookup misses
    # it (that is the bug the fix must survive); only the QualifiedName path hits.
    bv = _NsBV(
        functions=[],
        qualified_types_={("ns", "demo", "Foo"): _FakeType("struct ns::demo::Foo")},
    )
    # guard: a raw-string get_type_by_name MUST miss (mirrors real BN)
    assert bv.get_type_by_name("ns::demo::Foo") is None

    # pointer to a ::-qualified type resolves via the QualifiedName fallback. The
    # named type keeps its `struct` tag (matching BN's readback, so verify passes).
    t, name = me._parse_type_or_hint(
        instance.ctx, bv, {"op": "local_retype"}, "ns::demo::Foo*", label="type"
    )
    assert str(t) == "struct ns::demo::Foo*"
    assert name is None

    # the bare ::-qualified type (no pointer) resolves too
    t2, _ = me._parse_type_or_hint(
        instance.ctx, bv, {"op": "local_retype"}, "ns::demo::Foo", label="type"
    )
    assert str(t2) == "struct ns::demo::Foo"

    # double-pointer too
    t3, _ = me._parse_type_or_hint(
        instance.ctx, bv, {"op": "local_retype"}, "ns::demo::Foo **", label="type"
    )
    assert str(t3) == "struct ns::demo::Foo**"

    # a name that is NOT a known type still raises the actionable declare hint
    with pytest.raises(bridge.OperationFailure) as excinfo:
        me._parse_type_or_hint(
            instance.ctx, bv, {"op": "local_retype"}, "ns::demo::Unknown*", label="type"
        )
    assert excinfo.value.status == "invalid_request"
    assert "declare it first" in excinfo.value.message


def test_parse_type_or_hint_resolves_const_qualified_namespaced_pointer(monkeypatch):
    """A const/volatile-qualified ::-qualified named pointer (common verbatim from
    the decompiler) must resolve the same as its unqualified form. BN's C parser
    rejects the ::-name, and the #200 fallback stripped only the trailing '*', so a
    leading/trailing const made the base-name lookup miss and the whole parse
    failed-closed with 'could not parse' (#389). A cv-qualifier is layout- and
    indirection-preserving, so resolving the unqualified type is safe."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    me = bridge.mutation_engine

    class _NsBV(_FakeBV):
        def parse_type_string(self, decl, **_):
            raise SyntaxError(
                "error: <unknown>:1:1 use of undeclared identifier 'ns'\n1 error generated."
            )

    bv = _NsBV(
        functions=[],
        qualified_types_={("ns", "demo", "Foo"): _FakeType("struct ns::demo::Foo")},
    )

    # every cv-qualified pointer form resolves to the same pointer the
    # unqualified form would (the const-ness is dropped, not the type).
    for decl in (
        "ns::demo::Foo const*",
        "const ns::demo::Foo*",
        "ns::demo::Foo const *",
        "volatile ns::demo::Foo*",
        "const ns::demo::Foo const*",
    ):
        t, name = me._parse_type_or_hint(
            instance.ctx, bv, {"op": "local_retype"}, decl, label="type"
        )
        assert str(t) == "struct ns::demo::Foo*", decl
        assert name is None, decl

    # a bare cv-qualified value (no pointer) resolves too
    t2, _ = me._parse_type_or_hint(
        instance.ctx, bv, {"op": "local_retype"}, "ns::demo::Foo const", label="type"
    )
    assert str(t2) == "struct ns::demo::Foo"

    # an interior space in a template name must NOT be mangled by qualifier stripping
    # (only leading/trailing const/volatile and trailing '*' are stripped)
    bv2 = _NsBV(
        functions=[],
        qualified_types_={
            ("std", "vector<std::pair<int, long> >", "iterator"): _FakeType(
                "struct std::vector<std::pair<int, long> >::iterator"
            )
        },
    )
    t3, _ = me._parse_type_or_hint(
        instance.ctx, bv2, {"op": "local_retype"},
        "const std::vector<std::pair<int, long> >::iterator*", label="type",
    )
    assert str(t3) == "struct std::vector<std::pair<int, long> >::iterator*"


def test_parse_type_or_hint_accepts_tag_keyword_and_backticks_on_namespaced_type(monkeypatch):
    """#962: BN spells a recovered C++ type `struct ns::demo::Foo`, and its
    declaration grammar quotes it as struct `ns::demo::Foo`. The #200 fallback
    stripped `*` and cv-qualifiers but not a leading tag keyword or backticks,
    so both spellings an agent copies from BN failed to parse. A tag keyword
    that disagrees with the type's kind must still fail closed."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    me = bridge.mutation_engine

    foo = _FakeType("struct ns::demo::Foo")

    class _NsBV(_FakeBV):
        def parse_type_string(self, decl, **_):
            raise SyntaxError("error: <unknown>:1:8 use of undeclared identifier 'ns'\n1 error generated.")

        def get_type_by_name(self, name):
            # As on real BN: a raw "ns::demo::Foo" string misses the type
            # registered under its component tuple...
            return None if isinstance(name, str) else super().get_type_by_name(name)

    bv = _NsBV(functions=[], qualified_types_={("ns", "demo", "Foo"): foo})
    # ...while `bv.types` lists it under its joined name.
    bv.types["ns::demo::Foo"] = foo
    for decl in ("struct ns::demo::Foo*", "struct `ns::demo::Foo`*", "`ns::demo::Foo`*",
                 "class ns::demo::Foo *", "const struct ns::demo::Foo*"):
        t, _ = me._parse_type_or_hint(instance.ctx, bv, {"op": "struct_field_set"}, decl, label="field type")
        assert str(t) == "struct ns::demo::Foo*", decl

    with pytest.raises(bridge.OperationFailure) as excinfo:
        me._parse_type_or_hint(instance.ctx, bv, {"op": "struct_field_set"}, "union ns::demo::Foo*",
                               label="field type")
    assert excinfo.value.status == "invalid_request"
    # ...and the refusal names the spelling that does resolve.
    assert "struct `ns::demo::Foo`" in excinfo.value.message


def test_demangler_only_library_collision_refuses_before_import_or_override_1102(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fn = _FakeFunction(0x401000, "check")
    bv = _FakeBV(functions=[fn])
    bv.get_type_id = lambda key: 'demangle:["std","string"]' if str(key) == "std::string" else ""
    bv.type_libraries = [types.SimpleNamespace(
        get_named_type=lambda key: _FakeType("class std::string") if str(key) == "std::string" else None)]
    imports = []

    def importing_parser(text, **kwargs):
        imports.append("std::string_1")
        return "int32_t(class std::string_1* path)", None

    bv.parse_type_string = importing_parser
    with pytest.raises(bridge.OperationFailure) as exc:
        instance._op_set_prototype(bv, {"op": "set_prototype", "identifier": "check",
                                        "prototype": "int check(class `std::string`* path)"})
    assert exc.value.status == "invalid_request"
    assert "refusing a duplicate library import" in exc.value.message
    assert not imports and not fn.has_user_type


def test_type_parse_failure_names_the_existing_spelling(monkeypatch):
    """#962: `unknown type name 'mtx_t'` on a view whose `mtx_t` is a UNION tag
    (C does not make a tag a type name) and `undeclared identifier 'ns'` for a
    qualified name both left the agent guessing the spelling. The error names
    the existing type as a type string must spell it."""
    bridge = _load_bridge(monkeypatch)
    me = bridge.mutation_engine
    union = _FakeType("union mtx_t")
    union.type = "UnionStructureType"
    bv = _FakeBV(functions=[], types_={
        "mtx_t": union,
        "ns::Widget::VTable": _FakeType("struct ns::Widget::VTable"),
        "count_t": _FakeType("int32_t", type_class="IntegerTypeClass"),
    })
    detail = ("error: input:1:13 unknown type name 'mtx_t' error: input:1:22 use of "
              "undeclared identifier 'ns' 2 errors generated")
    hint = me._type_spelling_hint(bv, "struct P { mtx_t m; ns::Widget::VTable* v; };", detail)
    assert "union mtx_t" in hint
    assert "struct `ns::Widget::VTable`" in hint
    assert "count_t" not in hint
    # A diagnostic that names no type yields no hint (the generic advice stays).
    assert me._type_spelling_hint(bv, "struct P { int x }", "error: expected ';'") == ""


def test_flat_namesake_cannot_verify_a_scoped_definition_1102(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    name = "ns::Widget"
    widget = _FakeType("struct Widget", width=4, members=[_FakeMember(0, "a", "int")])
    bv.parse_types_from_string = lambda *a, **kw: _ParseResult(types={name: widget})
    row = instance._op_types_declare(
        bv, {"op": "types_declare", "declaration": f"struct `{name}` {{ int a; }};"})
    bv.get_type_by_name = lambda key: widget if key == name else None
    assert instance._verify_operation(bv, row)["status"] == "verification_failed"


def test_scoped_library_reference_is_not_defined_as_a_stub_1102(monkeypatch):
    import ctypes

    me = _load_bridge(monkeypatch).mutation_engine
    bv = _FakeBV()
    name = "ns::Box<other::Tag>"
    parts = ["ns", "Box<other::Tag>"]
    ty = _FakeType("class Box", width=16)
    lib = types.SimpleNamespace(get_named_type=lambda key: ty if getattr(key, "name", None) == parts else None)
    bv.type_libraries = [lib]
    bv.get_type_id = lambda key: ""
    ref = _FakeType(name, type_class="NamedTypeReferenceClass")
    ref.name = me.bn.QualifiedName(name)
    ref.named_type_class = "class"
    ref.ntr_handle = ctypes.pointer(ctypes.c_int())
    holder = _FakeType("struct Holder", width=16, members=[
        _FakeMember(0, "first", ref), _FakeMember(8, "second", ref)])
    decl = f"struct Holder {{ class `{name}` *first, *second; }};"
    kept, referenced, created = me._drop_references_to_existing_types(
        None, bv, decl, [("Holder", holder), (name, _FakeType("class", members=[]))])
    assert kept == [("Holder", holder)] and referenced == [name] and not created
    assert me._import_referenced_library_types(bv, kept, apply=False) == [name]
    assert not bv._qualified_types

    def import_type(key, library):
        assert library is lib
        bv.define_user_type(key, library.get_named_type(key))

    bv.import_library_type = import_type
    me._import_referenced_library_types(bv, kept)
    assert bv.get_type_by_name(me.bn.QualifiedName(parts)) is ty
    assert bv.get_type_by_name(name) is None
    assert not me._import_referenced_library_types(bv, kept)

    replacements = []

    def replace(old, key):
        replacements.append(key.name)
        return holder

    monkeypatch.setattr(me.bn, "Type", types.SimpleNamespace(
        named_type_reference=lambda kind, key, type_id: key), raising=False)
    holder.with_replaced_named_type_reference = replace
    me._scope_type_references(bv, holder)
    assert replacements == [parts]


def test_rollback_clears_only_new_dangling_components_1102(monkeypatch):
    me = _load_bridge(monkeypatch).mutation_engine
    bv = _FakeBV()
    scoped = me.bn.QualifiedName(["ns", "Ghost"])
    flat = me.bn.QualifiedName(["ns::Ghost"])
    bv.type_names = {scoped}
    baseline = me._TypeBaseline(me._view_type_names(bv), {"old"})
    bv.type_names.add(flat)
    ids = {scoped: "old", flat: "new"}
    bv.get_type_id = ids.get
    bv.get_type_by_id = lambda ident: None
    monkeypatch.setattr(me.bn, "Type", types.SimpleNamespace(void=object), raising=False)
    bv.define_type = lambda ident, key, ty: bv.define_user_type(key, ty)
    bv.undefine_type = lambda ident: bv.type_names.remove(next(k for k in ids if ids[k] == ident))
    me._clear_dangling_type_names(bv, baseline)
    assert bv.type_names == {scoped}


def test_declare_registers_template_components_and_counts_binding_only_changes_1100(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    me = bridge.mutation_engine
    name = "ns::Box<other::Tag>"
    bv = _FakeBV()
    box = _FakeType(f"struct {name}", width=4, members=[_FakeMember(0, "value", "int32_t")])
    bv.parse_types_from_string = lambda *a, **kw: _ParseResult(types={name: box})
    result = instance._op_types_declare(
        bv, {"op": "types_declare", "declaration": f"struct `{name}` {{ int value; }};"})
    assert bv.get_type_by_name(me.bn.QualifiedName(["ns", "Box<other::Tag>"])) is box
    assert bv.get_type_by_name(name) is None
    assert instance._verify_operation(bv, result)["status"] == "verified"
    ref = _FakeType(f"struct {name}", type_class="NamedTypeReferenceClass")
    ref.name = me.bn.QualifiedName(["ns", "Box<other::Tag>"])
    ref.type_id = "old"
    member = _FakeMember(0, "value", ref)
    bv.types["Record"] = _FakeType("struct Record", width=4, members=[member])
    ops = [{"op": "struct_field_set", "struct_name": "Record"}]
    before = me._capture_type_snapshots(instance.ctx, bv, ops)
    ref.type_id = "new"
    after = me._capture_type_snapshots(instance.ctx, bv, ops)
    diffs = me._diff_type_snapshots(instance.ctx, before, after)
    row = {"op": "types_declare", "status": "noop", "defined_types": {"Record": "struct Record"}}
    assert me._annotate_operation_results(instance.ctx, [row], diffs)[0]["status"] == "verified"


def test_declaration_references_to_existing_types_are_not_redefined(monkeypatch):
    """#963: BN's parser hands back a type the declaration only REFERENCES
    (`struct ns::W::VTable* vtable;`) as an empty named struct, and defining it
    replaced the view's real type with a 0-byte stub. Only a type the
    declaration gives a body may be (re)defined; a new forward name still is."""
    me = _load_bridge(monkeypatch).mutation_engine
    vtable = _FakeType("struct ns::W::VTable", width=0x20, members=[_FakeMember(0, "f", "void*")])
    alpha = _FakeType("struct Alpha", width=8, members=[_FakeMember(0, "a", "long")])
    bv = _FakeBV(functions=[], types_={"ns::W::VTable": vtable, "Alpha": alpha})

    class _Library:
        def get_named_type(self, name):
            return _FakeType("struct timespec", width=16) if name == "timespec" else None

    bv.type_libraries = [_Library()]

    def stub(name):
        return _FakeType(f"struct {name}", width=0, members=[])

    holder = _FakeType("struct ns::W", width=8, members=[_FakeMember(0, "vtable", "void*")])
    declaration = ("struct `ns::W` { struct `ns::W::VTable`* vtable; struct timespec* ts; "
                   "struct `ns::W::VTabl`* typo; }; struct Fresh; struct Alpha { long a; long b; };")
    parsed = [("ns::W", holder), ("ns::W::VTable", stub("ns::W::VTable")), ("timespec", stub("timespec")),
              ("ns::W::VTabl", stub("ns::W::VTabl")), ("Fresh", stub("Fresh")), ("Alpha", stub("Alpha"))]
    kept, referenced, by_mention = me._drop_references_to_existing_types(None, bv, declaration, parsed)
    # The view's VTable and the type library's `timespec` are only referenced.
    assert referenced == ["ns::W::VTable", "timespec"]
    # `Fresh` is new (an intentional forward declaration); `Alpha` has a body
    # here; the misspelled `ns::W::VTabl` is created but disclosed.
    assert [name for name, _ in kept] == ["ns::W", "ns::W::VTabl", "Fresh", "Alpha"]
    assert by_mention == ["ns::W::VTabl"]


def test_function_pointer_parameter_tags_are_references_not_void_types(monkeypatch):
    """#993 item 1: a tag mentioned only in a function-pointer parameter list
    comes back from BN's parser as a named `void`. Defining it redefined an
    existing `struct Node` as `void` (rolled back as verification_failed); for
    a new name it defined a `void` typedef where the forward declaration's
    empty struct belongs."""
    me = _load_bridge(monkeypatch).mutation_engine
    node = _FakeType("struct Node", width=0x10, members=[_FakeMember(0, "next", "struct Node*")])
    bv = _FakeBV(functions=[], types_={"Node": node})
    forward_stub = _FakeType("struct", width=0, members=[])
    parses = []

    def parse_types_from_string(text, **kwargs):
        parses.append(text)
        return types.SimpleNamespace(types={"Leaf": forward_stub}, variables={}, functions={})

    bv.parse_types_from_string = parse_types_from_string
    cb = _FakeType("void (*)(Node*, Leaf*)", width=8, type_class="PointerTypeClass")
    void = _FakeType("void", type_class="VoidTypeClass")
    declaration = "typedef void (*visit_cb)(struct Node* n, struct Leaf* l);"
    parsed = [("visit_cb", cb), ("Node", void), ("Leaf", void)]
    kept, referenced, by_mention = me._drop_references_to_existing_types(None, bv, declaration, parsed)
    assert referenced == ["Node"]
    assert kept == [("visit_cb", cb), ("Leaf", forward_stub)]
    assert parses == ["struct Leaf;"]
    assert by_mention == ["Leaf"]
    # A `void` the declaration never spells as a tag is a real typedef and stays.
    plain = [("Node", void)]
    assert me._drop_references_to_existing_types(None, bv, "typedef void Node;", plain)[0] == plain
    # Nor does a tag spelled only inside a string literal or an attribute
    # argument: that is not code (#993 review).
    for text in ('typedef void Marker; const char* tag = "struct Marker";',
                 'typedef void Marker __attribute__((annotate("struct Marker")));'):
        typedef = [("Marker", void)]
        assert me._drop_references_to_existing_types(None, bv, text, typedef)[0] == typedef, text


def test_every_base_clause_is_reported_never_dropped(monkeypatch):
    """#965 split out of #989: bn records no C++ base, so it must name every
    base clause it sees -- whatever sits around the name -- and fail loudly on
    one it cannot read rather than drop it."""
    bridge = _load_bridge(monkeypatch)
    me = bridge.mutation_engine
    found = me._unrecorded_base_clauses(
        "struct A { int a; }; struct alignas(32) D1 : A { char e; };\n"
        "struct __attribute__((packed)) D2 : public A, private B { char e; };\n"
        "struct [[gnu::packed]] D3 final : virtual A {};\n"
        "class `ns::D4` : ns::Base<int, char> { int x; };\n"
        "struct Outer { struct Inner : A { int i; } in; struct A* p; };\n"
        "enum class E : int { X }; struct Fwd; int f(struct A* a, struct B b);")
    assert set(found) == {"D1", "D2", "D3", "ns::D4", "Inner"}
    assert "A, B" in found["D2"] and "see #965" in found["D1"]
    assert "ns::Base<int, char>" in found["ns::D4"]
    assert me._unrecorded_base_clauses("struct P { int a; }; struct Q { struct P p; };") == {}
    with pytest.raises(bridge.OperationFailure) as excinfo:
        me._unrecorded_base_clauses("struct D : { int x; };")
    assert excinfo.value.status == "invalid_request"
    assert "#965" in excinfo.value.message


def test_type_not_found_explains_class_vtable_types(monkeypatch):
    """#963: `struct show <Class>` on a class BN only made vtable types for."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    bv = _FakeBV(functions=[], types_={"app::Base::app::Widget::VTable": _FakeType("struct x"),
                                       "app::Widget::app::Sub::VTable": _FakeType("struct y")})
    with pytest.raises(RuntimeError) as own:
        ctx._find_type(bv, "app::Widget")
    assert "No struct named app::Widget is defined" in str(own.value)
    assert "struct `app::Base::app::Widget::VTable`* vtable" in str(own.value)
    # #999 item 2: `this` cannot be named in a `proto set`, so the hint types it
    # through the command that can.
    assert ("bn local retype <function> this 'struct `app::Widget`*'"
            in str(own.value))
    with pytest.raises(RuntimeError) as unrelated:
        ctx._find_type(bv, "app::Other")
    assert "No struct named" not in str(unrelated.value)


def test_resolve_type_field_accepts_offset_and_suggests_near_match(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        types_={
            "Player": _FakeType(
                "struct Player",
                width=0x5000,
                members=[
                    _FakeMember(0x380, "player_slot", "uint32_t"),
                    _FakeMember(0x4340, "visible_life_stock", "uint32_t"),
                ],
            )
        }
    )

    _, by_offset = instance._resolve_type_field(bv, "Player.0x4340")
    assert by_offset["field_name"] == "visible_life_stock"
    assert by_offset["offset"] == 0x4340

    _, by_case = instance._resolve_type_field(bv, "Player.Visible_Life_Stock")
    assert by_case["field_name"] == "visible_life_stock"

    with pytest.raises(RuntimeError, match=r"Did you mean: visible_life_stock"):
        instance._resolve_type_field(bv, "Player.visible_life_stok")


def test_find_type_suggests_close_match_when_not_found(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        types_={
            "Player": _FakeType("struct Player"),
            "Enemy": _FakeType("struct Enemy"),
        }
    )

    with pytest.raises(RuntimeError) as exc_info:
        instance._find_type(bv, "Playr")

    message = str(exc_info.value)
    assert message.startswith("Type not found: Playr")
    assert "Did you mean: Player" in message


def test_find_type_not_found_without_close_match(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(types_={"Player": _FakeType("struct Player")})

    with pytest.raises(RuntimeError) as exc_info:
        instance._find_type(bv, "zzzzzzzz")

    message = str(exc_info.value)
    assert message.startswith("Type not found: zzzzzzzz")
    # No close match -> point the user at the substring search command (#174).
    assert "Did you mean" not in message
    assert "bn types --query zzzzzzzz" in message


def test_find_type_missing_primitive_typedef_hints_query_root(monkeypatch):
    """The common dead-end is a missing primitive typedef (e.g. `uint32_t` on a
    target that defines `unsigned int`). With no close match, the hint suggests
    a substring search on the typedef root (`_t` dropped) so the user can find
    the underlying type they actually have (#174)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(types_={"unsigned int": _FakeType("unsigned int")})

    with pytest.raises(RuntimeError) as exc_info:
        instance._find_type(bv, "uint32_t")

    message = str(exc_info.value)
    assert message.startswith("Type not found: uint32_t")
    assert "bn types --query uint32" in message
    assert "bn types --query uint32_t" not in message


def test_find_type_primitive_typedef_hints_query_even_with_close_matches(monkeypatch):
    """On a real target, difflib returns UNRELATED `_t` typedefs as "close" to a
    missing primitive (`uint32_t` -> wint_t, off64_t, uint64_t), so a hint gated
    on get_close_matches() being empty never fires for exactly the case #174 is
    meant to help. The search hint must accompany the suggestions, not replace
    or hide behind them (PR #189 dogfood)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(types_={
        "wint_t": _FakeType("typedef int wint_t"),
        "off64_t": _FakeType("typedef long off64_t"),
        "uint64_t": _FakeType("typedef unsigned long uint64_t"),
    })

    with pytest.raises(RuntimeError) as exc_info:
        instance._find_type(bv, "uint32_t")

    message = str(exc_info.value)
    assert message.startswith("Type not found: uint32_t")
    assert "Did you mean:" in message               # difflib suggestions kept
    assert "bn types --query uint32" in message       # AND the search hint fires
    assert "bn types --query uint32_t" not in message  # `_t` root dropped


def test_annotate_types_declare_verified_when_layout_changed(monkeypatch):
    # A redeclaration of an existing type NAME with a real layout change must be
    # 'verified', not 'noop' -- the authoritative signal is the layout diff, not
    # the decl-string compare that renders the same `struct QA` either way (#57).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    results = [{"op": "types_declare", "status": "noop", "defined_types": {"QA": "struct QA"}}]
    type_diffs = [{"type_name": "QA", "changed": True, "message": "layout changed"}]
    out = instance._annotate_operation_results(results, type_diffs)
    assert out[0]["status"] == "verified"
    assert out[0]["changed_types"] == {"QA": True}


def test_annotate_types_declare_noop_when_unchanged(monkeypatch):
    # A genuinely-identical redeclaration stays 'noop'.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    results = [{"op": "types_declare", "status": "verified", "defined_types": {"QA": "struct QA"}}]
    type_diffs = [{"type_name": "QA", "changed": False, "message": "no change"}]
    out = instance._annotate_operation_results(results, type_diffs)
    assert out[0]["status"] == "noop"


def test_render_type_layout_enum_shows_values(monkeypatch):
    # Enum members carry .value but no .offset/.type; the layout must show the
    # value, not collapse to "0x0000: <unknown> NAME" (#54).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    enum = types.SimpleNamespace(
        width=4,
        type_class=types.SimpleNamespace(name="EnumerationTypeClass"),
        members=[
            types.SimpleNamespace(name="ET_NONE", value=0),
            types.SimpleNamespace(name="ET_REL", value=1),
            types.SimpleNamespace(name="FLAG_HI", value=0x100),
        ],
    )
    out = instance._render_type_layout(enum)
    assert "ET_NONE = 0 (0x0)" in out
    assert "ET_REL = 1 (0x1)" in out
    assert "FLAG_HI = 256 (0x100)" in out
    assert "<unknown>" not in out


def test_render_type_layout_struct_unchanged(monkeypatch):
    # The struct rendering path is unaffected (offset: type name).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    struct = types.SimpleNamespace(
        width=8,
        type_class=types.SimpleNamespace(name="StructureTypeClass"),
        members=[
            types.SimpleNamespace(name="a", offset=0, type="int32_t"),
            types.SimpleNamespace(name="b", offset=4, type="char"),
        ],
    )
    out = instance._render_type_layout(struct)
    assert "0x0000: int32_t a" in out
    assert "0x0004: char b" in out


def test_types_declare_missing_declaration_is_invalid_request(monkeypatch):
    # types_declare missing 'declaration' must report invalid_request naming the
    # field, not crash with a raw KeyError from the pre-apply snapshot pass (#30).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeMutationBV()
    with pytest.raises(bridge.OperationFailure) as e:
        instance._apply_operation(bv, {"op": "types_declare"})
    assert e.value.status == "invalid_request"
    assert "declaration" in str(e.value)


def test_affected_type_names_tolerates_malformed_types_declare(monkeypatch):
    # The pre-apply snapshot pass must not raise on a types_declare op missing
    # 'declaration'; it skips it so _apply_operation can reject it cleanly.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    assert instance._affected_type_names(None, [{"op": "types_declare"}]) == []


def test_struct_snapshot_uses_find_type_resolved_name(monkeypatch):
    """Struct ops resolve names case-insensitively via _find_type and commit
    under the resolved name; the snapshot pipeline must snapshot under that
    same name or affected_types silently loses the layout diff (#95)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    struct_type = _FakeType(
        "struct MyStruct", width=8,
        members=[_FakeMember(0, "field_0", "int64_t")],
    )
    bv = _FakeBV(types_={"MyStruct": struct_type})
    ops = [{"op": "struct_field_set", "struct_name": "mystruct"}]

    assert instance._affected_type_names(bv, ops) == ["MyStruct"]
    snapshots = instance._capture_type_snapshots(bv, ops)
    assert "MyStruct" in snapshots
    assert snapshots["MyStruct"]["layout"]


def test_struct_snapshot_tolerates_unresolvable_name(monkeypatch):
    # _find_type raises on unknown names; the pre-apply snapshot pass must fall
    # back to the raw name (and skip the snapshot) so _apply_operation can
    # surface the precise error instead.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(types_={})
    ops = [{"op": "struct_field_set", "struct_name": "NoSuchStruct"}]

    assert instance._affected_type_names(bv, ops) == ["NoSuchStruct"]
    assert instance._capture_type_snapshots(bv, ops) == {}


def test_slim_type_result_drops_redundant_layouts(monkeypatch):
    """A verified types_declare result echoes the layout under defined_type_layouts
    AND observed.defined_type_layouts, duplicating affected_types[].after_layout.
    The output slim drops both heavy copies but keeps the short decl strings."""
    bridge = _load_bridge(monkeypatch)
    me = bridge.mutation_engine
    layout = "struct Widget // size=0x4\n0x0000: int32_t x"
    result = {
        "op": "types_declare",
        "defined_types": {"Widget": "struct Widget"},
        "defined_type_layouts": {"Widget": layout},
        "observed": {"defined_types": {"Widget": "struct Widget"}, "defined_type_layouts": {"Widget": layout}},
    }
    slim = me._slim_type_result_for_output(result)
    assert "defined_type_layouts" not in slim
    assert "defined_type_layouts" not in slim["observed"]
    assert slim["defined_types"] == {"Widget": "struct Widget"}  # short decl kept
    assert slim["observed"]["defined_types"] == {"Widget": "struct Widget"}
    assert "defined_type_layouts" in result  # original untouched (copy, not mutate)

    other = {"op": "set_prototype", "observed": {"prototype": "void()"}}
    assert me._slim_type_result_for_output(other) is other  # non-type op passes through


def test_diff_type_snapshots_populates_name(monkeypatch):
    """affected_types entries carry `name` (= the qualified type name), not just
    `type_name`, so an agent keying off .name doesn't read a real type change as
    anonymous/failed (#211)."""
    bridge = _load_bridge(monkeypatch)
    me = bridge.mutation_engine
    before: dict = {}
    after = {"Config": {"decl": "struct Config", "layout": "struct Config {\n  int a;\n}"}}
    diffs = me._diff_type_snapshots(None, before, after)
    assert len(diffs) == 1
    assert diffs[0]["name"] == "Config"
    assert diffs[0]["type_name"] == "Config"   # back-compat alias retained
    assert diffs[0]["changed"] is True


# ---------------------------------------------------------------------------
# Batch 5: bridge-side validation (#94 comment guard, #100 count validation)
# ---------------------------------------------------------------------------


def test_render_type_layout_expands_anonymous_aggregate(monkeypatch):
    """An anonymous nested union/struct member rendered a bare `0x0004: union `
    line, hiding the inner members from the CLI (#370.2). They must be expanded
    (indented) in the text layout and present in the JSON `members[]`."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx

    inner = _FakeType("union ", width=4, members=[
        _FakeMember(0x0, "iv", "int32_t"),
        _FakeMember(0x0, "fv", "float"),
    ], type_class="StructureTypeClass")
    outer = _FakeType("struct Outer", width=0x8, members=[
        _FakeMember(0x0, "tag", "int32_t"),
        _FakeMember(0x4, "u", inner),       # anonymous-aggregate-typed member
    ])

    # text: inner members are visible (indented), not just "0x0004: union u"
    text = ctx._render_type_layout(outer)
    assert "iv" in text and "fv" in text, text

    # JSON: a structured members[] with the inner aggregate nested
    entry = ctx._type_entry("Outer", outer)
    assert isinstance(entry.get("members"), list)
    by_name = {m.get("name"): m for m in entry["members"]}
    assert "tag" in by_name and "u" in by_name
    inner_members = by_name["u"].get("members")
    assert isinstance(inner_members, list)
    assert {m.get("name") for m in inner_members} == {"iv", "fv"}


# ---------------------------------------------------------------------------
# typedef aliases and nesting depth (#674)
# ---------------------------------------------------------------------------


class _TypedefRef(_FakeType):
    """Native-shaped reference; ``target(bv)`` recursively follows the chain."""

    def __init__(self, name, *, type_id=""):
        super().__init__(name, type_class="NamedTypeReferenceClass")
        self.name = name
        self.type_id = type_id

    def target(self, bv):
        target = (bv.get_type_by_id(self.type_id) if self.type_id
                  else bv.get_type_by_name(self.name))
        return target.target(bv) if isinstance(target, _TypedefRef) else target


def _registered(type_obj, name):
    type_obj.registered_name = types.SimpleNamespace(name=name)
    return type_obj


def test_struct_show_follows_typedef_to_underlying_struct(monkeypatch):
    """`struct show <typedef>` reported "Type is not a struct-like type: <alias>"
    because the alias itself has no members, while the underlying registered
    struct does. It must follow the typedef and render that body (layout and
    JSON members[]), while `types show` keeps reporting the alias (#674)."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    body = _registered(
        _FakeType("struct", width=0x10, members=[_FakeMember(0x0, "data", "uint8_t[16]")]),
        "_AnonymousBody",
    )
    body.registered_name.type_id = "body-id"
    alias = _TypedefRef("_AnonymousBody")
    bv = _FakeBV(types_={"AliasName": alias, "_AnonymousBody": body})
    bv.get_type_id = {"AliasName": "alias-id", "_AnonymousBody": "body-id"}.get
    monkeypatch.setattr(ctx, "_resolve_view", lambda selector: bv)

    entry = bridge.read_types._type_info(ctx, None, "AliasName", require_struct=True)
    assert entry["name"] == "_AnonymousBody"
    assert entry["type_id"] == "body-id" and entry["size"] == 16
    assert "0x0000: uint8_t[16] data" in entry["layout"]
    assert [m.get("name") for m in entry["members"]] == ["data"]

    # `types show` is unrestricted and still reports the alias entry unchanged.
    plain = bridge.read_types._type_info(ctx, None, "AliasName")
    assert plain["name"] == "AliasName"
    assert "members" not in plain
    assert "aggregate_kind" not in plain


def test_struct_show_follows_a_typedef_chain(monkeypatch):
    """A typedef of a typedef resolves one registered reference at a time."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    body = _registered(
        _FakeType("struct", width=0x4, members=[_FakeMember(0x0, "hp", "int32_t")]),
        "_Body",
    )
    mid = _TypedefRef("_Body")
    outer = _TypedefRef("MidAlias")
    bv = _FakeBV(types_={"OuterAlias": outer, "MidAlias": mid, "_Body": body})
    monkeypatch.setattr(ctx, "_resolve_view", lambda selector: bv)

    entry = bridge.read_types._type_info(ctx, None, "OuterAlias", require_struct=True)
    assert entry["name"] == "_Body"
    assert "0x0000: int32_t hp" in entry["layout"]


def test_struct_show_distinguishes_scalar_from_an_unfollowable_alias(monkeypatch):
    """Two different failures must not share one misleading message: an alias
    that WAS followed to a scalar is genuinely not struct-like, while an alias
    whose chain cannot be followed at all (self-referential here, and the same
    path covers a raised lookup) must say so and name the reason (#674 review:
    the previous assertion pinned both to 'not a struct-like type')."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    scalar = _FakeType("int32_t", type_class="IntegerTypeClass")
    broken = _TypedefRef("MissingBody", type_id="broken-id")

    def _raise(type_id):
        raise RuntimeError("symbol resolution failed")

    loop = _TypedefRef("SelfAlias")
    bv = _FakeBV(types_={"TileCount": scalar, "SelfAlias": loop, "RaisingAlias": broken})
    bv.get_type_by_id = _raise
    monkeypatch.setattr(ctx, "_resolve_view", lambda selector: bv)

    # (i) a followed scalar keeps the original, accurate message.
    with pytest.raises(RuntimeError, match=r"not a struct-like type: TileCount"):
        bridge.read_types._type_info(ctx, None, "TileCount", require_struct=True)

    # (ii) an unresolvable chain reports the alias AND why, distinctly.
    with pytest.raises(RuntimeError) as cycle:
        bridge.read_types._type_info(ctx, None, "SelfAlias", require_struct=True)
    assert "SelfAlias" in str(cycle.value)
    assert "not a struct-like type" not in str(cycle.value)
    assert "cyclic" in str(cycle.value)

    with pytest.raises(RuntimeError) as raised:
        bridge.read_types._type_info(ctx, None, "RaisingAlias", require_struct=True)
    assert "RaisingAlias" in str(raised.value)
    assert "not a struct-like type" not in str(raised.value)
    assert "resolve" in str(raised.value).lower()


@pytest.mark.parametrize("lookup_kind", ["id", "name"])
@pytest.mark.parametrize("hops, cyclic", [(16, False), (17, False), (2, True)],
                         ids=["at-budget", "over-budget", "short-cycle"])
def test_struct_show_typedef_budget_counts_real_lookups(monkeypatch, lookup_kind, hops, cyclic):
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    body = _registered(
        _FakeType("struct", width=4, members=[_FakeMember(0, "value", "int32_t")]),
        "_Body",
    )

    def reference(index):
        # IDs, not display names, distinguish native references. Name-only
        # references instead use the referenced name as their stable identity.
        return (_TypedefRef("same_display_name", type_id=f"id-{index}")
                if lookup_kind == "id" else _TypedefRef(f"ref-{index}"))

    lookups = []

    def lookup(key):
        lookups.append(key)
        # Keep a regressed recursive target() bounded without relying on Python's
        # recursion limit. The assertions below enforce the actual 16/2 bounds.
        if len(lookups) > 32:
            raise RuntimeError("synthetic lookup safety limit exceeded")
        index = int(key.rsplit("-", 1)[1])
        if index + 1 == hops:
            return reference(0) if cyclic else body
        return reference(index + 1)  # a fresh wrapper on EVERY visit, like BN

    bv = _FakeBV(types_={"Alias": reference(0)})
    if lookup_kind == "id":
        bv.get_type_by_id = lookup
    else:
        bv.get_type_by_name = lambda name: bv.types["Alias"] if name == "Alias" else lookup(name)
    monkeypatch.setattr(ctx, "_resolve_view", lambda selector: bv)

    if hops == 16:
        entry = bridge.read_types._type_info(ctx, None, "Alias", require_struct=True)
        assert entry["name"] == "_Body"
        assert [member["name"] for member in entry["members"]] == ["value"]
    else:
        with pytest.raises(RuntimeError, match="cyclic" if cyclic else "longer than"):
            bridge.read_types._type_info(ctx, None, "Alias", require_struct=True)
    assert len(lookups) == (2 if cyclic else 16)


def test_struct_show_does_not_resolve_a_missing_id_by_display_name(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    # A same-named body does not satisfy a reference to a different/missing ID.
    alias = _TypedefRef("Body", type_id="missing-id")
    body = _FakeType("struct", width=4, members=[_FakeMember(0, "value", "int32_t")])
    bv = _FakeBV(types_={"Alias": alias, "Body": body})
    bv.get_type_by_id = lambda type_id: None
    monkeypatch.setattr(ctx, "_resolve_view", lambda selector: bv)

    with pytest.raises(RuntimeError, match="Could not resolve typedef"):
        bridge.read_types._type_info(ctx, None, "Alias", require_struct=True)


@pytest.mark.parametrize("flat, scoped, expected", [
    (True, False, "flat-id"),
    (False, True, "scoped-id"),
    (True, True, "flat-id"),  # show's longstanding literal-first lookup
])
def test_type_info_reports_the_registration_actually_selected(monkeypatch, flat, scoped, expected):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    name = "ui::Point<math::Unit>"
    parts = ("ui", "Point<math::Unit>")
    ids = {(name,): "flat-id", parts: "scoped-id"}

    def point(key):
        body = _FakeType(f"struct {name}", width=4, members=[_FakeMember(0, "x", "int")])
        body.registered_name = types.SimpleNamespace(
            name=bridge.bn.QualifiedName(key), type_id=ids[key])
        return body

    bv = _FakeBV(types_={name: point((name,))} if flat else {},
                 qualified_types_={parts: point(parts)} if scoped else {})
    bv.get_type_id = lambda key: ids.get(tuple(key.name))
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    params = {"type_name": name}
    result = instance._dispatch_on_main("type_info", params, None)
    assert (result["name"], result["type_id"]) == (name, expected)
    if flat:
        folded = instance._dispatch_on_main("type_info", {"type_name": name.lower()}, None)
        assert (folded["name"], folded["type_id"]) == (name, "flat-id")
    ids[(name,) if flat else parts] = "replacement-id"
    assert instance._dispatch_on_main("type_info", params, None)["type_id"] is None


@pytest.mark.parametrize("require_struct", [True, False], ids=["struct", "types"])
@pytest.mark.parametrize("registered_copy", [False, True], ids=["anonymous", "registered-copy"])
def test_type_info_layout_checks_native_scoped_identity_not_shape(monkeypatch, require_struct, registered_copy):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    parts = ["ui", "Point<math::Unit>"]
    name = "::".join(parts)
    point = _FakeType("struct " + name, width=8, members=[])
    point.type = types.SimpleNamespace(name="StructStructureType")
    ref = _TypedefRef(name, type_id="point-id")
    ref.name = bridge.bn.QualifiedName(parts)
    ref.width = 8
    stale = _TypedefRef(name, type_id="old-id")
    stale.name = ref.name
    inline = _FakeType("struct " + name, width=8, members=[])
    inline.type = point.type
    inline.registered_name = ref if registered_copy else None
    pointer = _FakeType("struct " + name + " *", width=8, type_class="PointerTypeClass")
    pointer.target = ref
    body = _FakeType("class ui::Shape", width=32, members=[
        _FakeMember(0, "point", ref), _FakeMember(8, "copy", inline),
        _FakeMember(16, "ptr", pointer), _FakeMember(24, "old", stale),
    ])
    body.type = types.SimpleNamespace(name="ClassStructureType")
    body.alignment = 8
    body.registered_name = types.SimpleNamespace(
        name=bridge.bn.QualifiedName(["ui", "Shape"]), type_id="shape-id")
    body.base_structures = [types.SimpleNamespace(
        type=types.SimpleNamespace(name="Base"), offset=0, width=8)]
    bv = _FakeBV(qualified_types_={("ui", "Shape"): body})
    bv.get_type_by_id = lambda ident: point if ident in {"point-id", "old-id"} else None
    ids = {tuple(parts): "point-id", ("ui", "Shape"): "shape-id"}
    bv.get_type_id = lambda key: ids.get(tuple(key.name))
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    params = {"type_name": "ui::Shape", "require_struct": require_struct}
    result = instance._dispatch_on_main("type_info", params, None)
    assert (result["kind"], result["decl"]) == ("StructureTypeClass", "class ui::Shape")
    assert (result["aggregate_kind"], result["size"], result["alignment"]) == ("class", 32, 8)
    assert result["type_id"] == "shape-id"
    assert result["bases"] == [{"name": "Base", "offset": "0x0", "width": "0x8"}]
    assert "class ui::Shape : Base" in result["layout"]
    member, copy, ptr, old = result["members"]
    assert member == {
        "name": "point", "type": name, "offset": "0x0", "width": 8, "signed": None, "kind": "struct",
        "embedded": name, "type_id": "point-id", "anonymous": False, "named_reference": True,
    }
    assert copy["kind"] == "struct" and copy["anonymous"] is (not registered_copy)
    assert copy["named_reference"] is False
    assert old["named_reference"] is True  # a stale reference, not a concrete copy
    assert ptr["kind"] == "pointer" and ptr["offset"] == "0x10" and ptr["width"] == 8
    for row in (copy, ptr, old):
        assert row["embedded"] is None and row["type_id"] is None


@pytest.mark.parametrize("parts, ref_id, expected", [
    (["ui::Point"], "flat-id", (None, "flat-id")),
    (["ui", "Point"], "scoped-id", ("ui::Point", "scoped-id")),
    (["ui::Point"], "scoped-id", (None, None)),
    (["ui", "Point"], "flat-id", (None, None)),
])
def test_type_info_layout_distinguishes_identically_printed_registrations(
        monkeypatch, parts, ref_id, expected):
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    point = _FakeType("struct ui::Point", width=8, members=[])
    point.type = types.SimpleNamespace(name="StructStructureType")
    ref = _TypedefRef("ui::Point", type_id=ref_id)
    ref.name = bridge.bn.QualifiedName(parts)
    body = _FakeType("struct Shape", width=8, members=[_FakeMember(0, "point", ref)])
    body.type = point.type
    bv = _FakeBV(types_={"Shape": body})
    # Both IDs still resolve to the same shape, even for a stale reference
    # whose ID now belongs to the other registration.
    bv.get_type_by_id = {"flat-id": point, "scoped-id": point}.get
    ids_by_name = {("ui::Point",): "flat-id", ("ui", "Point"): "scoped-id"}
    bv.get_type_id = lambda key: ids_by_name.get(tuple(key.name))
    monkeypatch.setattr(ctx, "_resolve_view", lambda selector: bv)

    result = bridge.read_types._type_info(ctx, None, "Shape")
    member, = result["members"]
    assert member["kind"] == "struct"
    assert (member["embedded"], member["type_id"]) == expected


def test_type_info_layout_follows_scalar_aliases_and_preserves_unknowns(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    delta = _TypedefRef("Delta")
    delta.width = 2
    integer = _FakeType("short", width=2, type_class="IntegerTypeClass",
                        signed=types.SimpleNamespace(value=True, confidence=255))
    count = _FakeType("unsigned", width=4, type_class="IntegerTypeClass", signed=False)
    unknown = _FakeType("int", width=4, type_class="IntegerTypeClass",
                        signed=types.SimpleNamespace(value=False, confidence=0))
    body = _FakeType("union Value", width=4, members=[
        _FakeMember(0, "delta", delta), _FakeMember(0, "count", count),
        _FakeMember(0, "unknown", unknown), _FakeMember(0, "cycle", _TypedefRef("Loop")),
        _FakeMember(None, "missing", None), _FakeMember(0, "count", count),
    ])
    body.type = types.SimpleNamespace(name="UnionStructureType")
    bv = _FakeBV(types_={"Value": body, "Delta": _TypedefRef("Short"), "Short": integer,
                         "Loop": _TypedefRef("Loop")})
    monkeypatch.setattr(ctx, "_resolve_view", lambda selector: bv)
    layout = bridge.read_types._type_info(ctx, None, "Value", require_struct=True)
    assert layout["aggregate_kind"] == "union" and layout["alignment"] is None
    assert layout["type_id"] is None
    signed, unsigned, unknown, cycle, missing, duplicate = layout["members"]
    assert signed["kind"] == "integer" and signed["signed"] is True and signed["width"] == 2
    assert unsigned["signed"] is False and duplicate == unsigned
    assert unknown["signed"] is None
    assert cycle["kind"] is None and cycle["signed"] is None
    assert missing["name"] == "missing"
    assert all(value is None for key, value in missing.items() if key != "name")


def test_type_info_preserves_nested_members_and_bitfield_storage(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    flags = _FakeMember(0, "flags", _FakeType(
        "unsigned", width=4, type_class="IntegerTypeClass", signed=False))
    flags.bit_width = 3
    array = _FakeType("char[4]", type_class="ArrayTypeClass", width=4)
    nested = _FakeType("union", width=4, members=[flags, _FakeMember(0, "bytes", array)])
    nested.type = types.SimpleNamespace(name="UnionStructureType")
    nested.registered_name = None
    body = _FakeType("struct Outer", width=8, members=[
        _FakeMember(0, "value", _FakeType("float", width=4, type_class="FloatTypeClass")),
        _FakeMember(4, "payload", nested),
    ])
    bv = _FakeBV(types_={"Outer": body})
    monkeypatch.setattr(ctx, "_resolve_view", lambda selector: bv)

    result = bridge.read_types._type_info(ctx, None, "Outer")
    value, payload = result["members"]
    assert value["kind"] == "other" and value["signed"] is None
    assert (payload["offset"], payload["kind"], payload["anonymous"]) == ("0x4", "union", True)
    bits, raw = payload["members"]
    assert (bits["offset"], bits["kind"], bits["signed"]) == ("0x0", "integer", False)
    assert bits["width"] is None  # the storage unit is not the bitfield's byte width
    assert (raw["kind"], raw["width"]) == ("array", 4)

    # The same entry builder serves lists and declaration readback, neither
    # of which should recursively resolve or publish these extra facts.
    listing = bridge.read_types._types(ctx, None, query=None, offset=0, limit=None)
    for entry in (listing["items"][0], ctx._current_type_entry(bv, "Outer")):
        assert "aggregate_kind" not in entry
        assert "width" not in entry["members"][1]["members"][0]


def _nested_anonymous_aggregate(levels: int):
    """An anonymous struct nested *levels* deep: the outermost type holds member
    `nested1`, whose own type holds `nested2`, ... down to a scalar `leaf` at the
    innermost depth."""
    current = _FakeType("struct", width=1, members=[_FakeMember(0x0, "leaf", "uint8_t")])
    for level in range(levels, 0, -1):
        current = _FakeType("struct", width=1, members=[_FakeMember(0x0, f"nested{level}", current)])
    return current


def _flagged_json_depth(entry):
    """Depth (0 = top-level member) of the first JSON member entry flagged
    `truncated: true` on the single-child path, or None when nothing is cut."""
    depth = 0
    nodes = entry.get("members")
    while nodes:
        node = nodes[0]
        if node.get("truncated"):
            return depth
        nodes = node.get("members")
        depth += 1
    return None


def test_deeply_nested_layout_renders_past_level_five(monkeypatch):
    """A 10-level anonymous aggregate used to stop expanding after level 5 with
    no marker, so the inner structs read as empty. Both renderers must reach the
    innermost members (#674)."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    deep = _nested_anonymous_aggregate(10)

    text = ctx._render_type_layout(deep)
    assert "nested1" in text and "nested10" in text
    assert "0x0000: uint8_t leaf" in text

    entry = ctx._type_entry("Deep", deep)
    assert _flagged_json_depth(entry) is None
    node = entry
    for level in range(1, 11):
        children = {m.get("name"): m for m in node["members"]}
        assert f"nested{level}" in children, (level, children)
        node = children[f"nested{level}"]
    assert [m.get("name") for m in node["members"]] == ["leaf"]


def test_nested_layout_truncation_is_disclosed(monkeypatch):
    """Past the nesting cap the cut must be disclosed, not silent: a text marker
    line and a `truncated: true` JSON flag on the entry whose children were cut,
    both agreeing on the depth (#674)."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    deep = _nested_anonymous_aggregate(40)

    text = ctx._render_type_layout(deep)
    marker = [line for line in text.splitlines() if "truncated at depth" in line]
    assert marker, text
    assert "leaf" not in text                      # the cut is real
    assert "nested1" in text                       # ...but the outer levels stay

    entry = ctx._type_entry("Deep", deep)
    flagged = _flagged_json_depth(entry)
    assert flagged is not None
    declared = int(marker[0].split("truncated at depth", 1)[1].split(":", 1)[0].strip())
    assert declared == flagged + 1


def test_self_referential_anonymous_aggregate_still_terminates(monkeypatch):
    """The cap must also bound a pathological aggregate that nests into itself:
    rendering terminates and discloses the cut instead of recursing forever."""
    bridge = _load_bridge(monkeypatch)
    ctx = bridge.BinaryNinjaBridge().ctx
    cycle = _FakeType("struct", width=8, members=[], type_class="StructureTypeClass")
    cycle.members.append(_FakeMember(0x0, "self", cycle))

    text = ctx._render_type_layout(cycle)
    assert "truncated at depth" in text
    assert _flagged_json_depth(ctx._type_entry("Cycle", cycle)) is not None


def test_types_listing_discloses_quick_analysis_state():
    """#820: `types` answers on a --quick view, so both envelopes carry the
    view-level analysis state -- what the loader parsed is not the whole type set
    analysis would produce."""
    bridge_state = importlib.import_module("bn_agent_bridge.bridge_state")
    read_types = importlib.import_module("bn_agent_bridge.read_types")
    bv = _FakeBV(types_={"Widget": _FakeType("struct Widget")})

    class _Ctx:
        def _resolve_view(self, sel):
            return bv

        def _type_entry(self, name, type_obj):
            return {"name": name, "kind": "struct", "decl": "struct Widget"}

    full = read_types._types(_Ctx(), None, query=None, offset=0, limit=None)
    assert full["kind"] == "types"
    assert full["analysis_state"] == "full"
    assert full["partial"] is False
    full_count = read_types._types(_Ctx(), None, query=None, offset=0, limit=None,
                                   count_only=True)
    assert full_count["analysis_state"] == "full"
    assert full_count["partial"] is False

    bridge_state._quick_loaded_views.add(bv)
    try:
        quick = read_types._types(_Ctx(), None, query=None, offset=0, limit=None)
        quick_count = read_types._types(_Ctx(), None, query=None, offset=0, limit=None,
                                        count_only=True)
    finally:
        bridge_state._quick_loaded_views.discard(bv)

    assert quick["analysis_state"] == "quick"
    assert quick["partial"] is True
    assert quick_count["analysis_state"] == "quick"
    assert quick_count["partial"] is True


def test_render_type_list_text_warns_when_quick_loaded():
    """#820: the type listing states its own partiality in text -- once, on the
    envelope (the per-row recursion is handed a bare list and must not repeat it)."""
    from bn.formatters import _render_type_list_text
    value = {
        "kind": "types",
        "items": [{"name": "Widget", "kind": "struct", "decl": "struct Widget"}],
        "total": 1, "offset": 0, "limit": None, "returned": 1, "has_more": False,
        "analysis_state": "quick", "partial": True,
    }
    out = _render_type_list_text(value)
    assert out.startswith("WARNING: target is quick-loaded; type list is partial.")
    assert "bn refresh" in out
    assert "Widget | struct" in out
    assert out.count("WARNING") == 1

    full = _render_type_list_text({**value, "analysis_state": "full", "partial": False})
    assert "WARNING" not in full


# --- #675 item 1: a reserved keyword tag is refused, not silently created ---


def test_a_reserved_keyword_tag_is_refused_675():
    """#675 item 1, restated. The issue says `struct _Bool {...}` SHADOWS the
    builtin; measured, there is no builtin to shadow -- on a clean view
    `_Bool` does not parse at all (`unknown type name '_Bool'`). The
    declaration CREATES the name, and a later bare `_Bool` field then means
    this struct: three of them lay out as 0xC where C says 3 bytes, at
    `verified`.

    This completes `_declarations_without_named_types` (#760) rather than
    adding a second instrument beside it. A tag colliding with a builtin the
    parser DOES implement is already refused; this is the same refusal for
    the reserved names it does not. The asymmetry was the defect.
    """
    from bn_agent_bridge import mutation_engine as me
    with pytest.raises(me.OperationFailure) as excinfo:
        me._refuse_reserved_keyword_tags(None, {"op": "types_declare"},
                                         [("_Bool", object())])
    assert excinfo.value.status == "invalid_request"
    msg = excinfo.value.message
    assert "_Bool" in msg
    # It must name the CONSEQUENCE, like the bitfield guard beside it, not
    # merely the syntax -- the harm is generated by a LATER command.
    assert "0xC" in msg or "verified" in msg


def test_a_struct_tag_spelling_is_normalised_before_the_check_675():
    """A `struct X` declaration may report its name as `struct X` rather than
    `X`, so a textual equality on the reported name would miss it."""
    from bn_agent_bridge import mutation_engine as me
    with pytest.raises(me.OperationFailure):
        me._refuse_reserved_keyword_tags(None, {"op": "types_declare"},
                                         [("struct _Complex", object())])


def test_ordinary_and_underscored_tags_still_declare_675():
    """Must-not-fire twin, and the one that bounds the set: the guard covers
    RESERVED keywords, not every underscore-prefixed identifier. Widening it
    to `_`-names would break legitimate modelling of `_mystate`-style tags,
    which is a bigger harm than the one being fixed."""
    from bn_agent_bridge import mutation_engine as me
    for tag in ("cfg", "struct cfg_t", "_mystate", "_Boolean", "bool_t"):
        me._refuse_reserved_keyword_tags(None, {"op": "types_declare"},
                                         [(tag, object())])   # must not raise


def test_the_guard_reads_parsed_names_not_the_source_text_675():
    """Checked over the names BN would DEFINE, so a `_Bool` in a comment or
    used as a FIELD name cannot trip it -- the ground truth is the parse
    result, not the string the user typed."""
    from bn_agent_bridge import mutation_engine as me
    # A declaration mentioning _Bool only in a field position parses to a
    # differently-named type, so the guard sees no offending tag.
    me._refuse_reserved_keyword_tags(None, {"op": "types_declare"},
                                     [("holder", object())])


def test_named_type_references_finds_every_member_reference(monkeypatch):
    """#993 review round 2: BN hands out a fresh, temporary wrapper for every
    member and pointer target, so a walk that remembered visited wrappers by
    `id()` saw reused ids and skipped all but the first of several pointer
    members -- importing only the first of twelve library types reached."""
    me = _load_bridge(monkeypatch).mutation_engine
    names = [f"lib_type_{i}" for i in range(12)]

    class _Ref:
        type_class = "NamedTypeReferenceClass"

        def __init__(self, name):
            self.name = name

    class _Pointer:
        type_class = "PointerTypeClass"

        def __init__(self, name):
            self._name = name

        @property
        def target(self):
            return _Ref(self._name)          # a new wrapper on every read

    class _Struct:
        type_class = "StructureTypeClass"

        @property
        def members(self):                   # new member objects on every read
            return [types.SimpleNamespace(name=f"f{i}", type=_Pointer(n)) for i, n in enumerate(names)]

    assert me._named_type_references(_Struct()) == names


def test_preview_parse_imports_nothing_and_names_what_bn_refused_1012(monkeypatch):
    """#1012 item 1: a preview parse passes BN's `import_dependencies=False`
    (a live parse keeps BN's default), and BN's resulting refusal becomes a
    `not previewed` failure naming, by a lookup that imports nothing, the
    names in the text that the view lacks and a type library defines -- a
    tag, an untagged name, a backticked one, never one in a comment or string
    literal, never one the view already has."""
    me = _load_bridge(monkeypatch).mutation_engine
    bv = _FakeBV(functions=[], types_={"timeval": _FakeType("struct timeval", width=16)})
    bv.platform = None

    class _Library:
        name = "libc_x86_64.so.6"

        def get_named_type(self, name):
            known = {"timespec", "pid_t", "timeval", "ns::Lib", "FILE"}
            return _FakeType(f"struct {name}", width=16) if name in known else None

    bv.type_libraries = [_Library()]
    calls = []

    def parse_types_from_string(text, *, options=None, include_dirs=None, **kwargs):
        calls.append(kwargs)
        if kwargs.get("import_dependencies") is False:
            raise SyntaxError("warning: <unknown>: Parse succeeded, but parsed types reference "
                              "Library or Archive types that were not imported.\n1 warning generated.")
        return types.SimpleNamespace(types={}, variables={}, functions={})

    bv.parse_types_from_string = parse_types_from_string
    declaration = ('struct S { struct timespec ts; pid_t p; struct timeval tv; struct `ns::Lib`* q; '
                   'int FILE_count; /* FILE */ const char* m; }; const char* s = "FILE";')
    me._parse_declaration_source(None, bv, declaration)
    assert calls == [{}]
    token = me._PREVIEW_PARSE.set(True)
    try:
        with pytest.raises(me.OperationFailure) as refused:
            me._parse_declaration_source(None, bv, declaration)
    finally:
        me._PREVIEW_PARSE.reset(token)
    assert calls[-1] == {"import_dependencies": False}
    failure = refused.value
    assert failure.status == "unsupported"
    assert failure.message.startswith(
        "not previewed: Binary Ninja refused to parse this without importing")
    assert "timespec, pid_t, ns::Lib (libc_x86_64.so.6) -- a by-name match" in failure.message
    assert "Nothing was imported" in failure.message
    assert failure.observed["library_name_matches"] == ["timespec", "pid_t", "ns::Lib"]
    assert failure.observed["imported"] is False


def test_preview_import_refusal_only_converts_bns_import_refusal_1012(monkeypatch):
    """Any other parse error, and the same diagnostic outside a preview, keep
    their own error; a refusal no name lookup explains says so instead of
    naming a guess."""
    me = _load_bridge(monkeypatch).mutation_engine
    bv = _FakeBV(functions=[], types_={})
    bv.type_libraries = []
    refusal = SyntaxError("Parse succeeded, but parsed types reference Library or Archive types "
                          "that were not imported.")
    assert me._preview_import_refusal(bv, "struct S { mystery_t m; };", refusal) is None
    token = me._PREVIEW_PARSE.set(True)
    try:
        assert me._preview_import_refusal(
            bv, "struct S { nosuch_t m; };", SyntaxError("unknown type name 'nosuch_t'")) is None
        failure = me._preview_import_refusal(bv, "struct S { mystery_t m; };", refusal)
    finally:
        me._PREVIEW_PARSE.reset(token)
    assert "No name in the text matched a loaded type library by lookup" in failure.message
    assert failure.observed["library_name_matches"] == []


def test_live_imports_are_recognized_and_named_by_type_id_guid_1012(monkeypatch):
    """#1012 item 2: the live classifier knew only attached libraries and BN's
    lookup record, so a type from the platform's unattached library was not
    reported. A new id `<guid>:<name>` is an import when BN resolves the guid
    -- attached, platform, or BN's registry for the architecture -- and its
    library is named; a user type's plain id, or a guid nothing resolves, is
    not an import."""
    me = _load_bridge(monkeypatch).mutation_engine
    libc = types.SimpleNamespace(name="libc_x86_64.so.6", guid="1111")
    syscalls = types.SimpleNamespace(name="SYSCALLS", guid="2222")
    registered = types.SimpleNamespace(name="libm_x86_64.so.6", guid="3333")
    monkeypatch.setattr(me.bn, "TypeLibrary", types.SimpleNamespace(
        from_guid=lambda arch, guid: registered if guid == "3333" else None), raising=False)
    names = {"1111:[\"timespec\"]": "timespec", "2222:[\"ipc_perm\"]": "ipc_perm",
             "3333:[\"float_t\"]": "float_t", "9999:[\"ghost\"]": "ghost",
             "5b1c7a2e-0000": "UserType", "old": "Existing"}

    class _View:
        type_libraries = [libc]
        platform = types.SimpleNamespace(type_libraries=[libc, syscalls])
        arch = object()
        type_container = types.SimpleNamespace(type_ids=list(names))

        def get_type_name_by_id(self, type_id):
            return names[type_id]

        def lookup_imported_type_library(self, name):
            return None

        def is_type_auto_defined(self, name):
            return True

    bv = _View()
    baseline = me._TypeBaseline({"Existing"}, {"old"})
    imported = me._new_library_imports(bv, baseline)
    assert sorted(imported) == ["float_t", "ipc_perm", "timespec"]
    assert {name: me._import_library_name(bv, name, type_id) for name, type_id in imported.items()} == {
        "timespec": "libc_x86_64.so.6", "ipc_perm": "SYSCALLS", "float_t": "libm_x86_64.so.6"}
