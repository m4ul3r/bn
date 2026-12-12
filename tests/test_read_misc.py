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
from _project_fakes import FakeProjectFile


# --- I2: strings filtering ---


_NO_LIBRARY = ("no library attributed: bn could not match a namespace, symbol-version "
               "requirement or unambiguous BN link; ")
NOTE = _NO_LIBRARY + "DT_NEEDED lists dependencies, not confirmed runtime providers"
NO_NEEDED_NOTE = _NO_LIBRARY + "this target lists no DT_NEEDED libraries"


def test_list_envelopes_carry_kind(monkeypatch):
    # #275: every generic-list read carries a `kind` discriminator (strings shown
    # here; the registry-driven conformance test covers the rest).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[_FakeStringRef(0x1000, 5, "hello")])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    listed = instance._strings(None, query=None, offset=0, limit=100, min_length=4)
    assert listed["kind"] == "strings" and isinstance(listed["items"], list)

    counted = instance._strings(None, query=None, offset=0, limit=100, count_only=True)
    assert counted["kind"] == "strings" and "count" in counted


def test_strings_min_length_excludes_short_strings(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[
        _FakeStringRef(0x1000, 2, "ab"),
        _FakeStringRef(0x2000, 5, "hello"),
        _FakeStringRef(0x3000, 10, "helloworld"),
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100, min_length=4)

    items = result["items"]
    assert len(items) == 2
    assert result["total"] == 2
    assert items[0]["value"] == "hello"
    assert items[1]["value"] == "helloworld"


def test_strings_section_filter_keeps_only_matching_section(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        strings=[
            _FakeStringRef(0x1000, 4, "code"),
            _FakeStringRef(0x5000, 6, "rodata"),
        ],
        sections={
            ".text": _FakeSection(".text", 0x1000, 0x2000),
            ".rodata": _FakeSection(".rodata", 0x5000, 0x6000),
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100, section=".rodata")

    items = result["items"]
    assert len(items) == 1
    assert items[0]["value"] == "rodata"


def test_strings_no_crt_excludes_locale_and_text_section(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        strings=[
            _FakeStringRef(0x1000, 2, "en"),           # locale code
            _FakeStringRef(0x2000, 5, "en-US"),         # locale code
            _FakeStringRef(0x3000, 3, "Mon"),           # day abbreviation
            _FakeStringRef(0x4000, 5, "UTF-8"),         # encoding name
            _FakeStringRef(0x5000, 6, "player"),        # real string
            _FakeStringRef(0x6000, 4, "data"),          # in .text section
        ],
        sections={
            ".text": _FakeSection(".text", 0x6000, 0x7000),
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100, no_crt=True)

    items = result["items"]
    assert len(items) == 1
    assert items[0]["value"] == "player"


def test_strings_filters_combine(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        strings=[
            _FakeStringRef(0x5000, 2, "ab"),            # too short
            _FakeStringRef(0x5001, 6, "player"),        # passes all
            _FakeStringRef(0x1000, 6, "system"),        # wrong section
            _FakeStringRef(0x5002, 5, "en-US"),         # CRT locale
        ],
        sections={
            ".text": _FakeSection(".text", 0x1000, 0x2000),
            ".rodata": _FakeSection(".rodata", 0x5000, 0x6000),
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100,
                               min_length=4, section=".rodata", no_crt=True)

    items = result["items"]
    assert len(items) == 1
    assert items[0]["value"] == "player"


def test_strings_regex_search_matches_or_patterns(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        strings=[
            _FakeStringRef(0x5000, 7, "Vehicle"),
            _FakeStringRef(0x5010, 12, "HeadUnitInfo"),
            _FakeStringRef(0x5020, 4, "skip"),
        ]
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query="vehicle|headunit", offset=0, limit=100, regex=True)

    assert [item["value"] for item in result["items"]] == ["Vehicle", "HeadUnitInfo"]


def test_strings_invalid_regex_is_actionable(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: _FakeBV())

    with pytest.raises(bridge.OperationFailure, match="Invalid string regex"):
        instance._strings(None, query="(", offset=0, limit=100, regex=True)


def test_strings_max_length_excludes_long_strings(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[
        _FakeStringRef(0x1000, 4, "abcd"),
        _FakeStringRef(0x2000, 12, "a long blobby"),
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100, max_length=8)

    assert [item["value"] for item in result["items"]] == ["abcd"]


def _wide_strings_bv():
    # #946: storage bytes and decoded characters disagree for wide strings.
    return _FakeBV(strings=[
        _FakeStringRef(0x1000, 16, "abcd", string_type=2),       # UTF-32: 4 chars
        _FakeStringRef(0x2000, 12, "abcdef", string_type=1),     # UTF-16: 6 chars
        _FakeStringRef(0x3000, 9, "abcdefghi"),                  # ASCII: 9 chars
        _FakeStringRef(0x4000, 10, "abcde", string_type=1),      # UTF-16 at min 5
        _FakeStringRef(0x5000, 32, "abcdefgh", string_type=2),   # UTF-32 at max 8
    ])


@pytest.mark.parametrize("bounds, expected", [
    ({"min_length": 5}, ["abcdef", "abcdefghi", "abcde", "abcdefgh"]),
    ({"max_length": 8}, ["abcd", "abcdef", "abcde", "abcdefgh"]),
    ({"min_length": 5, "max_length": 8}, ["abcdef", "abcde", "abcdefgh"]),
])
def test_strings_length_filters_count_decoded_characters_946(monkeypatch, bounds, expected):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _wide_strings_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    listed = instance._strings(None, query=None, offset=0, limit=100, **bounds)
    counted = instance._strings(None, query=None, offset=0, limit=100, count_only=True, **bounds)
    paged = instance._strings(None, query=None, offset=1, limit=1, **bounds)

    assert [item["value"] for item in listed["items"]] == expected
    assert listed["total"] == counted["count"] == len(expected)
    assert paged["total"] == len(expected) and paged["items"][0]["value"] == expected[1]
    # The byte span stays the row's `length`, distinct from `chars`.
    by_value = {item["value"]: item for item in listed["items"]}
    if "abcdefgh" in by_value:
        assert (by_value["abcdefgh"]["length"], by_value["abcdefgh"]["chars"]) == (32, 8)


def test_strings_with_xrefs_names_referencing_functions_968(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    log_fn = _FakeFunction(0x1100, "sub_1100")
    init_fn = _FakeFunction(0x1000, "_ZN6widget4initEv")
    # #978: a C++ referencer carries its demangled display name beside the raw one.
    init_fn.symbol = types.SimpleNamespace(short_name="widget::init")
    many = [_FakeFunction(0x3000 + i * 0x40, f"sub_{0x3000 + i * 0x40:x}") for i in range(10)]
    bv = _FakeBV(
        strings=[
            _FakeStringRef(0x2000, 12, "parse_config"),
            _FakeStringRef(0x2010, 6, "common"),
            _FakeStringRef(0x2020, 6, "tabled"),
        ],
        code_refs={
            # Two refs from one function count once in the function list.
            0x2000: [_FakeCodeRef(0x1120, log_fn), _FakeCodeRef(0x1104, log_fn),
                     _FakeCodeRef(0x1010, init_fn)],
            0x2010: [_FakeCodeRef(fn.start + 4, fn) for fn in many],
        },
        data_refs={0x2020: [0x5000]},
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    rows = instance._strings(None, query=None, offset=0, limit=100, with_xrefs=True)["items"]
    by_value = {row["value"]: row for row in rows}

    assert by_value["parse_config"]["xref_functions"] == [
        {"address": "0x1000", "name": "_ZN6widget4initEv", "display_name": "widget::init"},
        {"address": "0x1100", "name": "sub_1100", "display_name": "sub_1100"},
    ]
    assert by_value["parse_config"]["code_ref_count"] == 3
    assert by_value["parse_config"]["xref_function_count"] == 2
    common = by_value["common"]
    assert common["xref_function_count"] == 10
    assert [fn["name"] for fn in common["xref_functions"]] == [fn.name for fn in many[:8]]
    assert by_value["tabled"]["xref_functions"] == []
    assert by_value["tabled"]["data_ref_count"] == 1
    # Without the flag a row carries none of it.
    plain = instance._strings(None, query=None, offset=0, limit=100)["items"][0]
    assert "xref_functions" not in plain


def test_strings_with_xrefs_reports_unreadable_data_refs_as_unknown_987(monkeypatch):
    # #987 review: an unreadable data-ref list is unmeasured, not a zero.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fn = _FakeFunction(0x1000, "main")
    bv = _FakeBV(strings=[_FakeStringRef(0x2000, 5, "hello")],
                 code_refs={0x2000: [_FakeCodeRef(0x1004, fn)]})

    def broken(address):
        raise RuntimeError("data refs unavailable")

    bv.get_data_refs = broken
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    row = instance._strings(None, query=None, offset=0, limit=10, with_xrefs=True)["items"][0]

    assert row["data_ref_count"] is None
    assert row["data_ref_note"] == "data refs could not be read: RuntimeError: data refs unavailable"
    # The code-ref half was measured and is still reported.
    assert row["xref_functions"] == [{"address": "0x1000", "name": "main", "display_name": "main"}]


def test_strings_probable_format_rejects_blob_noise_keeps_real_format(monkeypatch):
    # The whole point (#554): a raw `%s|%d` regex matches accidental
    # percent-substrings in resource/font/blob data. The directive-grammar mode
    # keeps only strings whose EVERY '%' is a valid directive (or %%), rejecting
    # stray percents -- and rejects prose like "100% done" and bare "%%".
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[
        _FakeStringRef(0x1000, 7, "%s: %d\n"),      # real format string
        _FakeStringRef(0x1010, 8, "hp=%d/%d"),       # real format string
        _FakeStringRef(0x1020, 9, "100% done"),      # prose, NOT a directive
        _FakeStringRef(0x1030, 6, "50%% off"),       # only escaped %% -> no arg
        _FakeStringRef(0x1040, 7, "x%zzq%1"),        # blob noise: malformed %
        _FakeStringRef(0x1050, 5, "plain"),          # no percents at all
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100,
                               probable_format_strings=True)

    assert [item["value"] for item in result["items"]] == ["%s: %d\n", "hp=%d/%d"]


def test_strings_probable_format_annotates_directives_and_code_refs(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        strings=[_FakeStringRef(0x1000, 12, "user %s: %d%%")],
        code_refs={0x1000: [_FakeCodeRef(0x400100), _FakeCodeRef(0x400200)]},
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100,
                               probable_format_strings=True)

    items = result["items"]
    assert len(items) == 1
    entry = items[0]
    # %% is an escaped literal, not an argument-consuming directive, so it is
    # excluded from the directive list.
    assert entry["format_directives"] == ["%s", "%d"]
    assert entry["directive_count"] == 2
    assert entry["code_ref_count"] == 2


def test_strings_probable_format_recovers_flags_width_precision_length(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[
        _FakeStringRef(0x1000, 20, "%-10s %08x %5.2f %ld %p %n"),
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100,
                               probable_format_strings=True)

    entry = result["items"][0]
    assert entry["format_directives"] == ["%-10s", "%08x", "%5.2f", "%ld", "%p", "%n"]


def test_strings_probable_format_keeps_indirect_zero_xref_candidate(monkeypatch):
    # code_refs is enrichment, NOT a hard filter: a format string reached
    # indirectly can have zero direct xrefs. Dropping it would be a false
    # negative, so it is kept and annotated code_refs=0.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[_FakeStringRef(0x2000, 6, "err %d")])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=100,
                               probable_format_strings=True)

    entry = result["items"][0]
    assert entry["format_directives"] == ["%d"]
    assert entry["code_ref_count"] == 0


# --- #814: strings paging builds rows for the returned page only ---


class _CountingStringRef(_FakeStringRef):
    """A string ref that counts reads of `type`.

    `type` is read exactly once per materialized `strings` row (the row's `type`
    field, decoded from BN's numeric StringType) and never by the query /
    length / section / domain / no-crt / format-directive FILTERS, so the count
    IS the number of rows this read built. `_FakeStringRef` exposes `type` as a
    plain attribute, so it cannot measure this.
    """

    def __init__(self, start: int, length: int, value: str, string_type: int = 0):
        self.type_reads = 0
        super().__init__(start, length, value, string_type)

    @property
    def type(self):
        self.type_reads += 1
        return self._type

    @type.setter
    def type(self, value):
        self._type = value


def _count_code_ref_calls(monkeypatch, bridge):
    """Wrap `read_xrefs._code_ref_count` -- the per-survivor xref enrichment --
    with a call counter, without changing its result."""
    real = bridge.read_xrefs._code_ref_count
    calls: list[int] = []

    def counting(bv, address):
        calls.append(address)
        return real(bv, address)

    monkeypatch.setattr(bridge.read_xrefs, "_code_ref_count", counting)
    return calls


def test_strings_builds_rows_for_the_page_only(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    strings = [_CountingStringRef(0x100000 + i * 0x20, 12, f"frame {i}") for i in range(3000)]
    bv = _FakeBV(strings=strings)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=25)

    # Observable contract first: a 25-row page out of 3000, exactly as before.
    assert result["total"] == 3000
    assert result["returned"] == 25
    assert result["has_more"] is True
    assert result["items"][0]["address"] == hex(0x100000)
    built = sum(s.type_reads for s in strings)
    assert built <= 26, f"{built} row(s) materialized for a 25-row page of 3000 strings"


def test_strings_probable_format_counts_code_refs_for_the_page_only(monkeypatch):
    # --probable-format-strings is the expensive mode: it used to run the xref
    # helper for EVERY survivor of the scan, not just for the returned page.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    strings = [_FakeStringRef(0x200000 + i * 0x20, 16, f"slot %d of %d #{i}") for i in range(2000)]
    bv = _FakeBV(
        strings=strings,
        code_refs={s.start: [_FakeCodeRef(0x400000 + i)] for i, s in enumerate(strings)},
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    calls = _count_code_ref_calls(monkeypatch, bridge)

    result = instance._strings(None, query=None, offset=0, limit=15, probable_format_strings=True)

    assert result["total"] == 2000
    assert result["returned"] == 15 and result["has_more"] is True
    # ...the page still carries its enrichment (directives + code_refs)...
    assert [item["format_directives"] for item in result["items"]] == [["%d", "%d"]] * 15
    assert [item["code_ref_count"] for item in result["items"]] == [1] * 15
    # ...and the xref helper ran for the page only.
    assert len(calls) <= 16, (
        f"_code_ref_count ran {len(calls)}x for a 15-row page of 2000 survivors"
    )


def test_strings_query_filter_pages_without_building_the_rest(monkeypatch):
    # A filter must still see every string (the honest `total` is the filtered
    # population), but the rows are built for the page.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    strings = [
        _CountingStringRef(0x300000 + i * 0x20, 12, f"err {i}" if i % 2 else f"ok {i}")
        for i in range(1000)
    ]
    bv = _FakeBV(strings=strings)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query="err", offset=0, limit=10)

    assert result["total"] == 500 and result["returned"] == 10 and result["has_more"] is True
    assert all("err" in item["value"] for item in result["items"])
    built = sum(s.type_reads for s in strings)
    assert built <= 11, f"{built} row(s) materialized for a 10-row filtered page"

    counted = instance._strings(None, query="err", offset=0, limit=10, count_only=True)
    # #795: the count envelope also states how many candidates the filter dropped
    # (1000 scanned - 500 kept), so the denominator needs no second invocation.
    assert counted == {"kind": "strings", "count": 500, "total": 500, "filtered": 500,
                       "noise_dropped": 0}
    # ...and the LIST envelope carries the same disclosed number.
    assert result["filtered"] == 500


@pytest.mark.parametrize("offset,limit,expected", [
    (0, 2, ["first", "second"]),
    (1, 2, ["second", "third"]),
    (3, 2, ["wide"]),
    (4, 2, []),
    (0, None, ["first", "second", "third", "wide"]),
])
def test_strings_page_contents_total_and_has_more_unchanged(monkeypatch, offset, limit, expected):
    # Scan order is deliberately NOT address order: the page is address-ordered
    # (address, value) and total/has_more describe the whole filtered set.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    strings = [
        _FakeStringRef(0x3000, 5, "third"),
        _FakeStringRef(0x1000, 5, "first"),
        _FakeStringRef(0x2000, 6, "second"),
        _FakeStringRef(0x4000, 4, "wide", 1),
    ]
    bv = _FakeBV(strings=strings)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=offset, limit=limit)

    assert [item["value"] for item in result["items"]] == expected
    assert result["total"] == 4
    assert result["offset"] == offset and result["limit"] == limit
    assert result["returned"] == len(expected)
    assert result["has_more"] is (offset + len(expected) < 4)


def test_strings_page_rows_keep_their_parsed_fields(monkeypatch):
    # The retained survivor tuple must carry everything a row needs: the type
    # decode (utf16 here), the reported length and the char count.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[
        _FakeStringRef(0x1000, 12, "hi", 1),
        _FakeStringRef(0x2000, 7, "plain"),
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._strings(None, query=None, offset=0, limit=1)

    assert result["items"] == [{"address": hex(0x1000), "length": 12, "chars": 2,
                               "type": "utf16", "value": "hi", "section": None}]
    assert [i["type"] for i in instance._strings(None, query=None, offset=0, limit=10)["items"]] == \
        ["utf16", "ascii"]


# --- I5: sections ---


def test_sections_returns_all_sections_with_permissions(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        sections={
            ".text": _FakeSection(".text", 0x1000, 0x5000, semantics=1),
            ".data": _FakeSection(".data", 0x5000, 0x6000, semantics=3),
            ".rodata": _FakeSection(".rodata", 0x6000, 0x7000, semantics=2),
        },
        segments={
            0x1000: _FakeSegment(readable=True, writable=False, executable=True),
            0x5000: _FakeSegment(readable=True, writable=True, executable=False),
            0x6000: _FakeSegment(readable=True, writable=False, executable=False),
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._sections(None)

    items = result["items"]
    assert len(items) == 3
    assert result["total"] == 3
    text_sec = items[0]
    assert text_sec["name"] == ".text"
    assert text_sec["start"] == "0x1000"
    assert text_sec["end"] == "0x5000"
    assert text_sec["length"] == 0x4000
    assert text_sec["semantics"] == "ReadOnlyCode"
    assert text_sec["readable"] is True
    assert text_sec["writable"] is False
    assert text_sec["executable"] is True

    data_sec = items[1]
    assert data_sec["name"] == ".data"
    assert data_sec["semantics"] == "ReadWriteData"
    assert data_sec["writable"] is True

    rodata_sec = items[2]
    assert rodata_sec["name"] == ".rodata"
    assert rodata_sec["semantics"] == "ReadOnlyData"
    assert rodata_sec["executable"] is False


def test_sections_writable_executable_verdict(monkeypatch):
    # #453: `executable` is segment-derived, so r-x-mapped .rodata reads
    # executable=true. Give a direct W+X verdict (writable AND executable) so data
    # in an r-x segment is NOT reported as executable attack surface.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        sections={
            ".text": _FakeSection(".text", 0x1000, 0x2000, semantics=1),
            ".rodata": _FakeSection(".rodata", 0x2000, 0x3000, semantics=2),
            ".jit": _FakeSection(".jit", 0x3000, 0x4000, semantics=3),
        },
        segments={
            0x1000: _FakeSegment(readable=True, writable=False, executable=True),
            # .rodata mapped into an r-x load segment: executable=true, not writable.
            0x2000: _FakeSegment(readable=True, writable=False, executable=True),
            # genuinely writable + executable.
            0x3000: _FakeSegment(readable=True, writable=True, executable=True),
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    result = instance._sections(None)
    by = {it["name"]: it for it in result["items"]}
    # The acceptance case: executable from the segment, but not W+X (not writable).
    assert by[".rodata"]["executable"] is True
    assert by[".rodata"]["writable_executable"] is False
    assert by[".rodata"]["permission_source"] == "segment"
    assert by[".text"]["writable_executable"] is False
    assert by[".jit"]["writable_executable"] is True
    # Top-level verdict counts only the genuinely W+X section.
    assert result["writable_executable_count"] == 1
    assert result["writable_executable_items"] == [".jit"]
    assert result["wx_verdict"] == "wx_sections_present"       # #461

    # Text verdict line.
    from bn.formatters import _render_sections_text
    assert _render_sections_text(result).splitlines()[0] == "w+x: 1 section(s): .jit"
    clean = {**result, "wx_verdict": "no_wx_sections_observed",
             "writable_executable_count": 0, "writable_executable_items": []}
    assert _render_sections_text(clean).splitlines()[0] == "w+x: none observed"


def test_sections_wx_verdict_unknown_on_mapped_view_without_perms_461(monkeypatch):
    # #461: a mapped/raw embedded view whose sections carry only synthetic/external
    # metadata (no segment perms) must report an explicit "unknown" verdict, NOT a
    # silent empty W+X set that reads as an all-clear.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        sections={
            # ExternalSection (semantics=4), mapped with all-false perms -- the exact
            # shape from the ticket: readable/writable/executable all false.
            ".synthetic_builtins": _FakeSection(".synthetic_builtins", 0x500000, 0x500018, semantics=4),
        },
        segments={
            0x500000: _FakeSegment(readable=False, writable=False, executable=False),
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    result = instance._sections(None)

    assert result["wx_verdict"] == "unknown_insufficient_metadata"
    assert "writable_executable_count" not in result       # nothing to count on
    from bn.formatters import _render_sections_text
    first = _render_sections_text(result).splitlines()[0]
    assert first.startswith("w+x: unknown") and "NOT an all-clear" in first


def test_sections_query_filters_by_name(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        sections={
            ".text": _FakeSection(".text", 0x1000, 0x5000),
            ".rodata": _FakeSection(".rodata", 0x5000, 0x6000),
            ".data": _FakeSection(".data", 0x6000, 0x7000),
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._sections(None, query="data")

    items = result["items"]
    assert len(items) == 2
    names = [s["name"] for s in items]
    assert ".rodata" in names
    assert ".data" in names


def test_sections_null_segment_omits_rwx(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        sections={".bss": _FakeSection(".bss", 0x9000, 0xa000)},
        segments={0x1000: _FakeSegment(readable=True, writable=False, executable=True)},
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._sections(None)

    items = result["items"]
    assert len(items) == 1
    assert "readable" not in items[0]


def test_sections_without_segments_omits_rwx(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()

    class _BareView:
        def __init__(self):
            self.sections = {".text": _FakeSection(".text", 0x1000, 0x2000)}

    bv = _BareView()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._sections(None)

    items = result["items"]
    assert len(items) == 1
    assert "readable" not in items[0]
    assert "writable" not in items[0]
    assert "executable" not in items[0]


# --- I8: enhanced imports ---


def test_imports_includes_function_data_and_address_symbols(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    func_sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "printf")
    func_sym.short_name = "printf"
    func_sym.namespace = "libc"

    data_sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedDataSymbol, 0x2000, "__stdout")
    data_sym.short_name = "__stdout"
    data_sym.namespace = "libc"

    addr_sym = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x3000, "iat_entry")
    addr_sym.short_name = "iat_entry"
    addr_sym.namespace = ""

    bv = _FakeBV(symbols=[func_sym, data_sym, addr_sym])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)

    items = result["items"]
    assert len(items) == 3
    assert result["total"] == 3
    kinds = {item["name"]: item["kind"] for item in items}
    assert kinds["printf"] == "function"
    assert kinds["__stdout"] == "data"
    assert kinds["iat_entry"] == "address"


def test_imports_callable_jump_slot_reclassified_as_function_478(monkeypatch):
    """#478: on a target where BN failed to recover PLT-stub ImportedFunctionSymbols,
    callable sinks survive only as ImportAddressSymbol GOT slots. A slot carrying a
    JUMP_SLOT (.rela.plt) relocation is a callable function import -- reclassify it as
    function-kind so a sink-rich target isn't misread as stripped/static. A GLOB_DAT
    data slot stays address-kind."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    JS = fake_bn.RelocationType.ELFJumpSlotRelocationType
    GD = fake_bn.RelocationType.ELFGlobalRelocationType

    memcpy = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x3000, "memcpy")
    strcpy = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x3008, "strcpy")
    stdout = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x3010, "stdout")
    bv = _FakeBV(symbols=[memcpy, strcpy, stdout], relocations={
        0x3000: [_FakeReloc(JS, memcpy)],
        0x3008: [_FakeReloc(JS, strcpy)],
        0x3010: [_FakeReloc(GD, stdout)],
    })
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    kinds = {it["name"]: it["kind"] for it in instance._imports(None)["items"]}
    assert kinds["memcpy"] == "function"
    assert kinds["strcpy"] == "function"
    assert kinds["stdout"] == "address"
    assert instance._imports(None, count_only=True)["count"] == 3


def test_imports_healthy_jump_slot_not_reclassified_478(monkeypatch):
    """#478 safety: when BN DID recover the PLT-stub ImportedFunctionSymbol, the
    matching JUMP_SLOT GOT slot must NOT be reclassified/double-counted. By default
    it collapses against the function entry; under --include-got it stays kind=address
    (a GOT view of an already-listed function), never a second function row."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    JS = fake_bn.RelocationType.ELFJumpSlotRelocationType

    plt = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "memcpy")
    got = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x3000, "memcpy")
    bv = _FakeBV(symbols=[plt, got], relocations={0x3000: [_FakeReloc(JS, got)]})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    default = instance._imports(None)
    assert [(it["name"], it["kind"]) for it in default["items"]] == [("memcpy", "function")]
    assert default["got_collapsed"] == 1
    got_kinds = sorted(it["kind"] for it in instance._imports(None, include_got=True)["items"])
    assert got_kinds == ["address", "function"]


def test_imports_recovers_relocation_only_external_symbol(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    jump_slot = fake_bn.RelocationType.ELFJumpSlotRelocationType
    symbol = fake_bn.Symbol(
        fake_bn.SymbolType.ExternalSymbol, 0, "dispatch_record"
    )
    relocation = _FakeReloc(jump_slot, symbol)
    relocation.address = 0x3000
    bv = _FakeBV()
    bv.relocations = [relocation]
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)

    assert result["items"] == [
        {
            "name": "dispatch_record",
            "address": "0x3000",
            "library": None,
            "namespace": "",
            "raw_name": "dispatch_record",
            "kind": "function",
            "provenance": "relocation",
            # #1037 item 6: every null-library row says why.
            "library_note": NO_NEEDED_NOTE,
        }
    ]
    assert result["relocation_recovered"] == 1


def test_imports_query_and_regex_filter(monkeypatch):
    # #450: filter the import survey so a sink sweep doesn't need full paging + jq.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    def imp(addr, name):
        s = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, addr, name)
        s.short_name = name
        s.namespace = "libc"
        return s

    bv = _FakeBV(symbols=[imp(0x1000, "system"), imp(0x2000, "execve"),
                          imp(0x3000, "recv"), imp(0x4000, "memcpy")])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    def names(res):
        return sorted(it["name"] for it in res["items"])

    assert names(instance._imports(None, query="system")) == ["system"]
    assert names(instance._imports(None, query="system|execve|popen", regex=True)) == \
        ["execve", "system"]
    assert instance._imports(None, query="recv", count_only=True)["count"] == 1
    # No match -> a clean empty result (total 0), not an error.
    assert instance._imports(None, query="nosuchimport")["items"] == []
    assert instance._imports(None, query="nosuchimport")["total"] == 0


def test_imports_excludes_pic_self_defined_exports(monkeypatch):
    """On a PIC .so BN models the lib's own defined+exported functions as import
    veneers (ImportedFunctionSymbol) plus their GOT slots (ImportAddressSymbol),
    even though they're defined in the same module. These self-references must be
    excluded from the imports survey (and counted, not silently dropped), leaving
    only genuine external dependencies (#202)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    NAME = "_ZN5boost6system15system_categoryEv"
    # the real, DEFINED export (function body in this module)
    defined = fake_bn.Symbol(fake_bn.SymbolType.FunctionSymbol, 0x401c90, NAME)
    defined.short_name = NAME
    # BN's PIC self-references: an import veneer + a GOT slot, both library:null
    veneer = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x401980, NAME)
    veneer.short_name = NAME
    veneer.namespace = "BNINTERNALNAMESPACE"
    got = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x413f58, NAME)
    got.short_name = NAME
    got.namespace = "BNINTERNALNAMESPACE"
    # a genuine external import (no in-module definition)
    ext = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x401000, "memcpy")
    ext.short_name = "memcpy"
    ext.namespace = ""

    bv = _FakeBV(symbols=[defined, veneer, got, ext])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)
    names = [it["name"] for it in result["items"]]
    assert names == ["memcpy"]                    # only the genuine import remains
    assert result["total"] == 1
    assert result["self_defined_excluded"] == 2   # veneer + GOT slot, visibly dropped

    # the summary path excludes them too, and surfaces the count
    summary = instance._imports(None, summary=True)
    assert summary["total_symbols"] == 1
    assert summary["self_defined_excluded"] == 2


def test_imports_keeps_import_when_thunk_shares_its_address(monkeypatch):
    """#379: on PE64 BN co-names the IAT jump-thunk (a FunctionSymbol) with the
    ImportedFunctionSymbol at the SAME address. That thunk is an import veneer, not
    a real local definition, so it must NOT suppress the genuine import -- otherwise
    the #202 self-export filter empties a PE's whole import list."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    imp = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x140007a48, "CreateFileA")
    imp.short_name = "CreateFileA"; imp.namespace = ""
    thunk = fake_bn.Symbol(fake_bn.SymbolType.FunctionSymbol, 0x140007a48, "CreateFileA")  # same addr -> thunk
    thunk.short_name = "CreateFileA"
    # codex review: BN also models a PE DATA import (ImportedDataSymbol) and
    # co-names a DataSymbol at its very IAT address -- that DataSymbol is a data
    # veneer, not a real def, so it must NOT suppress the genuine data import.
    data_imp = fake_bn.Symbol(fake_bn.SymbolType.ImportedDataSymbol, 0x140008100, "__imp___C_specific_handler")
    data_imp.short_name = "__imp___C_specific_handler"; data_imp.namespace = ""
    data_veneer = fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x140008100, "__imp___C_specific_handler")  # same addr
    data_veneer.short_name = "__imp___C_specific_handler"
    # a REAL local definition still suppresses its self-export veneer (#202): the
    # def sits at its own .text address, distinct from the veneer.
    defined = fake_bn.Symbol(fake_bn.SymbolType.FunctionSymbol, 0x401c90, "local_helper")
    defined.short_name = "local_helper"
    veneer = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x401980, "local_helper")
    veneer.short_name = "local_helper"; veneer.namespace = "BNINTERNALNAMESPACE"

    bv = _FakeBV(symbols=[imp, thunk, data_imp, data_veneer, defined, veneer])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)
    names = [it["name"] for it in result["items"]]
    assert "CreateFileA" in names              # genuine function import kept (#379)
    assert "__imp___C_specific_handler" in names  # genuine data import kept (codex review)
    assert "local_helper" not in names         # self-export veneer still dropped (#202)
    assert result.get("self_defined_excluded", 0) == 1   # only the real-def veneer


def test_imports_sorts_function_kind_first_then_library_name(monkeypatch):
    # Imports order by kind usefulness (function -> data -> address) first, then
    # library/name (#07). The data symbol here has the alphabetically-EARLIER
    # library, yet the function still sorts first -- kind dominates library.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    sym_b = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x2000, "zebra")
    sym_b.short_name = "zebra"
    sym_b.namespace = "libz"

    sym_a = fake_bn.Symbol(fake_bn.SymbolType.ImportedDataSymbol, 0x1000, "alpha")
    sym_a.short_name = "alpha"
    sym_a.namespace = "liba"

    bv = _FakeBV(symbols=[sym_b, sym_a])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)

    items = result["items"]
    assert items[0]["name"] == "zebra" and items[0]["kind"] == "function"
    assert items[0]["library"] == "libz"
    assert items[1]["name"] == "alpha" and items[1]["kind"] == "data"
    assert items[1]["library"] == "liba"


def test_imports_bn_sentinel_namespace_is_not_surfaced_as_library(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "memcpy")
    sym.short_name = "memcpy"
    sym.namespace = "BNINTERNALNAMESPACE"

    bv = _FakeBV(symbols=[sym])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)

    item = result["items"][0]
    # The meaningless sentinel must not masquerade as a real library...
    assert item["library"] is None
    # ...but stays available under an honestly-named field.
    assert item["namespace"] == "BNINTERNALNAMESPACE"


def test_imports_summary_includes_needed_libraries(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "memcpy")
    sym.short_name = "memcpy"
    sym.namespace = "BNEXTERNALNAMESPACE"

    bv = _FakeBV(symbols=[sym])
    bv.libraries = ["libssl.so.1.1", "libc.so.6"]
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None, summary=True)

    # DT_NEEDED is the real dependency signal, sorted and de-duped.
    assert result["needed_libraries"] == ["libc.so.6", "libssl.so.1.1"]
    # namespace grouping still reflects the raw BN namespace.
    assert result["namespaces"] == {"BNEXTERNALNAMESPACE": 1}


def _versioned_import_bv(fake_bn, *, image):
    syms = []
    for address, name in ((0x1000, "printf"), (0x1010, "_ZNSo3putEc"), (0x1020, "__gmon_start__")):
        sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, address, name)
        sym.short_name = name
        sym.namespace = "BNINTERNALNAMESPACE"
        syms.append(sym)
    bv = _FakeBV(symbols=syms)
    bv.libraries = ["libc.so.6", "libstdc++.so.6"]
    bv.parent_view = types.SimpleNamespace(
        start=0, length=len(image), read=lambda offset, size: image[offset:offset + size])
    return bv


def test_imports_attribute_library_from_symbol_versions_969(monkeypatch):
    from test_elf_dynamic import _build_elf

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    image = _build_elf(needed=("libc.so.6", "libstdc++.so.6"), symbols=(
        ("printf", "libc.so.6"), ("_ZNSo3putEc", "libstdc++.so.6"), ("__gmon_start__", None)))
    bv = _versioned_import_bv(fake_bn, image=image)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    listed = instance._imports(None)
    libraries = {item["name"]: item["library"] for item in listed["items"]}
    assert libraries == {"printf": "libc.so.6", "_ZNSo3putEc": "libstdc++.so.6",
                         "__gmon_start__": None}
    # The unattributed row is disclosed with the DT_NEEDED list beside it.
    assert listed["library_unattributed"] == 1
    assert listed["needed_libraries"] == ["libc.so.6", "libstdc++.so.6"]
    # A library name is a query field like any other.
    assert [i["name"] for i in instance._imports(None, query="libstdc")["items"]] == ["_ZNSo3putEc"]

    summary = instance._imports(None, summary=True)
    assert summary["by_library"] == {"(unattributed)": 1, "libc.so.6": 1, "libstdc++.so.6": 1}


@pytest.mark.parametrize(("index", "version"), [(1, 1), (2, 0), (2, 9)])
def test_imports_do_not_transfer_a_version_requirement_to_a_same_name_import_1058(
        monkeypatch, index, version):
    from test_elf_dynamic import _build_elf

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    image = _build_elf(needed=("libc.so.6", "libstdc++.so.6"), symbols=(
        ("printf", "libc.so.6"), ("printf", "libc.so.6"), ("printf", "libc.so.6"),
        ("_ZNSo3putEc", "libstdc++.so.6")))
    bv = _versioned_import_bv(sys.modules["binaryninja"], image=_patch_versym(image, index, version))
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    rows = {row["raw_name"]: row for row in instance._imports(None)["items"]}
    assert rows["printf"]["library"] is None and "library_source" not in rows["printf"]
    assert rows["_ZNSo3putEc"]["library"] == "libstdc++.so.6"
    assert instance._imports(None, query="libc.so.6", count_only=True)["count"] == 0
    assert instance._imports(None, summary=True)["by_library"] == {
        "(unattributed)": 2, "libstdc++.so.6": 1}


def test_imports_do_not_strip_a_raw_suffix_to_infer_a_requirement_1058(monkeypatch):
    from test_elf_dynamic import _build_elf

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    image = _build_elf(needed=("liba.so",), symbols=(("run", "liba.so"), ("run@other", None)))
    sym = bn.Symbol(bn.SymbolType.ImportedFunctionSymbol, 0x1000, "run@other")
    bv = _FakeBV(symbols=[sym])
    bv.parent_view = types.SimpleNamespace(
        length=len(image), read=lambda offset, size: image[offset:offset + size])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    row = instance._imports(None)["items"][0]
    assert row["library"] is None and row["library_note"] == NOTE
    bv.get_external_locations = lambda: [
        types.SimpleNamespace(source_symbol=sym, library=types.SimpleNamespace(name="libb.so"))]
    row = instance._imports(None)["items"][0]
    assert (row["library"], row["library_source"]) == ("libb.so", "external-location")


def test_imports_fall_back_to_live_project_links_1058(monkeypatch):
    from bn.formatters import _render_imports_summary_text, _render_name_address_list_text
    from test_elf_dynamic import _build_elf

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    image = _build_elf(needed=("libc.so.6", "libstdc++.so.6"), symbols=(
        ("printf", "libc.so.6"), ("_ZNSo3putEc", None), ("__gmon_start__", None)))
    bv = _versioned_import_bv(sys.modules["binaryninja"], image=image)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    sys.modules["binaryninja"].ProjectFile = FakeProjectFile
    bv.project_file = FakeProjectFile("app", None, "/project/data/app")
    ns = types.SimpleNamespace
    # BN links the external, not necessarily the displayed PLT entry.
    linked = ns(source_symbol=ns(raw_name="_ZNSo3putEc", name="put", address=0x5000),
                library=ns(name="libstdc++.so.6"))
    bv.get_external_locations = lambda: [
        linked, ns(source_symbol=ns(raw_name="printf"), library=ns(name="libother.so"))]
    listing = instance._imports(None)
    rows = {item["raw_name"]: item for item in listing["items"]}
    row = rows["_ZNSo3putEc"]
    assert row["library"] == "libstdc++.so.6"
    assert row["library_source"] == row["provenance"] == "project_link"
    assert "library_note" not in row
    assert rows["printf"]["library"] == "libc.so.6"
    assert rows["__gmon_start__"]["library"] is None
    assert listing["library_unattributed"] == 1
    assert instance._imports(None, query="libstdc", count_only=True)["count"] == 1
    summary = instance._imports(None, summary=True)
    assert summary["by_library_source"] == {"project_link": 1, "symbol-version": 1}
    assert "[libstdc++.so.6] (BN link)" in _render_name_address_list_text(listing)
    assert "BN link" in _render_imports_summary_text(summary)


@pytest.mark.parametrize("other", ["libsecond.so", None, "BNINTERNALNAMESPACE"])
def test_imports_do_not_guess_from_conflicting_or_partial_links_1058(monkeypatch, other):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    bv = _FakeBV(symbols=[bn.Symbol(bn.SymbolType.ImportedFunctionSymbol, 0x1000, "run")])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    ns = types.SimpleNamespace
    loc = ns(source_symbol=ns(raw_name="run"), library=ns(name="libfirst.so"))
    conflict = ns(source_symbol=ns(raw_name="run"), library=ns(name=other) if other else None)
    bv.get_external_locations = lambda: [loc, conflict, loc]
    row = instance._imports(None)["items"][0]
    assert row["library"] is None and "library_note" in row


@pytest.mark.parametrize("missing", ["location", "import", "relocation"])
def test_imports_never_bind_a_display_name_to_an_unrelated_raw_name_1058(monkeypatch, missing):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    sym = bn.Symbol(bn.SymbolType.ImportedFunctionSymbol, 0x1000, "put")
    source = bn.Symbol(bn.SymbolType.ExternalSymbol, 0x2000, "put")
    # A demangled C++ display name collides with a literal C import.
    if missing == "location":
        del source.raw_name
    else:
        del sym.raw_name
    if missing == "relocation":
        bv = _FakeBV()
        bv.relocations = [_FakeReloc(bn.RelocationType.ELFJumpSlotRelocationType, sym)]
    else:
        bv = _FakeBV(symbols=[sym])
    bv.get_external_locations = lambda: [types.SimpleNamespace(
        source_symbol=source, library=types.SimpleNamespace(name="libother.so"))]
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    row = instance._imports(None)["items"][0]
    assert row["name"] == "put" and row["library"] is None
    assert "library_note" in row and "library_source" not in row


def test_imports_do_not_credit_a_standalone_wrappers_link_to_a_project_1058(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    bn.ProjectFile = FakeProjectFile

    class Standalone(_FakeBV):
        def __getattr__(self, name):
            if name == "project_file":
                return types.SimpleNamespace(id="unrelated")
            raise AttributeError(name)

    sym = bn.Symbol(bn.SymbolType.ImportedFunctionSymbol, 0x1000, "put")
    bv = Standalone(symbols=[sym])
    bv.get_external_locations = lambda: [types.SimpleNamespace(
        source_symbol=sym, library=types.SimpleNamespace(name="librecord.so"))]
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    row = instance._imports(None)["items"][0]
    assert row["library"] == "librecord.so" and row["library_source"] == "external-location"
    assert "provenance" not in row


def test_imports_never_transfer_a_link_across_versions_or_a_partial_walk_1058(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    bv = _FakeBV(symbols=[bn.Symbol(bn.SymbolType.ImportedFunctionSymbol, 0x1000, "run")])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    ns = types.SimpleNamespace
    link = ns(source_symbol=ns(raw_name="run@V2", name="run"), target_symbol="run",
              library=ns(name="libsecond.so"))
    bv.get_external_locations = lambda: [link]
    assert instance._imports(None)["items"][0]["library"] is None

    def incomplete():
        yield ns(source_symbol=ns(raw_name="run"), library=ns(name="libfirst.so"))
        raise RuntimeError("external locations unavailable")

    bv.get_external_locations = incomplete
    assert instance._imports(None)["items"][0]["library"] is None


def test_imports_keep_relocation_origin_and_never_guess_a_project_1058(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    symbol = bn.Symbol(bn.SymbolType.ExternalSymbol, 0, "run")
    bv = _FakeBV()
    bv.relocations = [_FakeReloc(bn.RelocationType.ELFJumpSlotRelocationType, symbol)]
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    ns = types.SimpleNamespace
    link = ns(source_symbol=symbol, library=ns(name="librecord.so"))
    bv.get_external_locations = lambda: [link]
    row = instance._imports(None)["items"][0]
    assert row["library"] == "librecord.so" and row["library_source"] == "external-location"
    assert row["provenance"] == "relocation"
    bn.ProjectFile = FakeProjectFile
    bv.project_file = FakeProjectFile("app", None, "/project/data/app")
    row = instance._imports(None)["items"][0]
    assert row["library_source"] == "project_link" and row["provenance"] == "relocation"


def test_imports_without_raw_parent_keep_null_library_969(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "memcpy")
    sym.short_name = "memcpy"
    sym.namespace = "BNINTERNALNAMESPACE"
    bv = _FakeBV(symbols=[sym])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    listed = instance._imports(None)
    assert listed["items"][0]["library"] is None
    # No DT_NEEDED to point at: the row is still disclosed, and the note says
    # the list is empty rather than pointing at it (#1037 review round 5).
    assert listed["library_unattributed"] == 1
    assert listed["unattributed_note"].endswith("this target lists no DT_NEEDED libraries")


def test_imports_unversioned_rows_disclose_why_library_is_null_1037(monkeypatch, tmp_path):
    """#1037 item 6, disclosure only: an unversioned import keeps `library:
    null` with the reason, and bn reads no file but the target -- even with a
    needed library that exports the name sitting beside the binary. Two review
    rounds showed a lookup in the needed libraries names the wrong file."""
    import builtins

    from test_elf_dynamic import _build_elf

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    image = _build_elf(needed=("libc.so.6", "libstdc++.so.6"), symbols=(
        ("printf", "libc.so.6"), ("_ZNSo3putEc", None), ("__gmon_start__", None)))
    binary = tmp_path / "regd"
    binary.write_bytes(image)
    (tmp_path / "libstdc++.so.6").write_bytes(image)
    bv = _versioned_import_bv(fake_bn, image=image)
    bv.file = types.SimpleNamespace(original_filename=str(binary), filename=str(binary))
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    real_open = builtins.open
    opened: list[str] = []

    def tracking_open(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tracking_open)
    listed = instance._imports(None)
    summary = instance._imports(None, summary=True)
    monkeypatch.setattr(builtins, "open", real_open)

    assert not [path for path in opened if path.startswith(str(tmp_path))]
    rows = {i["name"]: i for i in listed["items"]}
    assert (rows["printf"]["library"], rows["printf"]["library_source"]) == (
        "libc.so.6", "symbol-version")
    assert "library_note" not in rows["printf"]
    for name in ("_ZNSo3putEc", "__gmon_start__"):
        assert rows[name]["library"] is None and "library_source" not in rows[name]
        assert rows[name]["library_note"] == NOTE
    assert listed["needed_libraries"] == ["libc.so.6", "libstdc++.so.6"]
    assert not {"needed_library_files", "library_unattributed_reasons"} & set(listed)
    assert summary["unattributed_note"] == rows["__gmon_start__"]["library_note"]


def test_imports_do_not_call_a_symbol_unversioned_when_versions_were_not_read_1037(
        monkeypatch):
    """#1037 review round 3: patching only DT_SYMENT (24 -> 32) leaves a file
    that runs and whose imports ALL carry versions (`printf@GLIBC_2.17`), but bn
    refuses the table. The rows then said "unversioned import" beside a
    dynamic-section note that version attribution was skipped. The note must
    say the versions were not read, in the listing and in `--summary`."""
    from test_elf_dynamic import _build_elf, _set_dynamic_tag

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    image = _set_dynamic_tag(_build_elf(needed=("libc.so.6", "libstdc++.so.6"), symbols=(
        ("printf", "libc.so.6"), ("_ZNSo3putEc", "libstdc++.so.6"),
        ("__gmon_start__", None))), 11, 32)
    bv = _versioned_import_bv(fake_bn, image=image)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    listed = instance._imports(None)
    expected = (f"{NOTE}; symbol versions were not read: DT_SYMENT 32 is not the ABI "
                "symbol size 24")
    assert {row["library_note"] for row in listed["items"]} == {expected}
    assert listed["unattributed_note"] == expected
    assert any("DT_SYMENT 32" in note for note in listed["dynamic_section_notes"])
    assert instance._imports(None, summary=True)["unattributed_note"] == expected
    assert "unversioned" not in json.dumps(listed)


def test_imports_with_callers_names_capped_calling_functions_1037(monkeypatch):
    """#1037 item 5: one call maps every listed import to its callers, capped
    per row with the full count beside it, like `strings --with-xrefs`."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    syms = []
    for address, name in ((0x1000, "recv"), (0x1010, "accept")):
        sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, address, name)
        sym.short_name = name
        sym.namespace = ""
        syms.append(sym)
    callers = [_FakeFunction(0x3000 + i * 0x40, f"handler_{i}") for i in range(10)]
    bv = _FakeBV(symbols=syms, code_refs={
        0x1000: [_FakeCodeRef(fn.start + 4, fn) for fn in callers]
        + [_FakeCodeRef(callers[0].start + 8, callers[0])],
    })
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    listed = instance._imports(None, with_callers=True)
    rows = {i["name"]: i for i in listed["items"]}
    assert rows["recv"]["code_ref_count"] == 11
    assert rows["recv"]["caller_count"] == 10
    assert [fn["name"] for fn in rows["recv"]["callers"]] == [fn.name for fn in callers[:8]]
    assert (rows["accept"]["caller_count"], rows["accept"]["callers"]) == (0, [])
    # No per-page tally: a collected listing would copy page one's (#1037 review).
    assert "callers_unrecorded" not in listed
    assert "callers" not in instance._imports(None)["items"][0]


def test_imports_with_callers_reports_an_unreadable_ref_list_as_unknown_1037(monkeypatch):
    """#1037 review finding 5: a failed code-ref enumeration read as 0 callers."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "recv")
    sym.short_name = "recv"
    sym.namespace = ""
    bv = _FakeBV(symbols=[sym])

    def broken(address):
        raise RuntimeError("code refs unavailable")

    bv.get_code_refs = broken
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    row = instance._imports(None, with_callers=True)["items"][0]
    assert (row["code_ref_count"], row["caller_count"], row["callers"]) == (None, None, [])
    assert row["callers_note"] == "code refs could not be read: RuntimeError: code refs unavailable"

    bv.strings = [_FakeStringRef(0x2000, 5, "hello")]
    srow = instance._strings(None, query=None, offset=0, limit=10, with_xrefs=True)["items"][0]
    assert (srow["code_ref_count"], srow["xref_function_count"]) == (None, None)
    assert srow["code_ref_note"].startswith("code refs could not be read")


# --- read: raw bytes at an address ---


def test_read_returns_hex_and_ascii_for_mapped_address(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(memory={0x1000: b"\x48\x65\x6c\x6c\x6f\x00\x90\xff"})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._read(None, "0x1000", 8)

    assert result["address"] == "0x1000"
    assert result["length"] == 8
    assert result["hex"] == "48656c6c6f0090ff"
    assert result["ascii"] == "Hello..."
    assert "short_read" not in result
    assert "note" not in result


def test_read_accepts_decimal_address(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(memory={0x1000: b"\x41\x42\x43\x44"})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._read(None, "4096", 4)

    assert result["address"] == "0x1000"
    assert result["hex"] == "41424344"
    assert result["ascii"] == "ABCD"


@pytest.mark.parametrize("op,params", [
    ("read", {"address": "-16", "length": 8}),
    ("read", {"address": -16, "length": 8}),
    ("read", {"address": "-0x10", "length": 8}),
    ("decompile", {"identifier": "-4096"}),
    ("decompile", {"identifier": "-0X10"}),
    ("disasm", {"identifier": "-16", "linear": 4}),
    ("xrefs", {"identifier": "-16"}),
])
def test_negative_address_is_not_a_symbol_or_a_view_lookup(monkeypatch, op, params):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(functions=[_FakeFunction(0x1000, "-16")])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(bv, "read", lambda *a: pytest.fail("negative address reached read"))
    monkeypatch.setattr(bv, "get_function_at",
                        lambda *a: pytest.fail("negative address reached function lookup"))

    response = instance.dispatch({"op": op, "params": params, "target": "active", "id": "neg"})

    assert response["ok"] is False
    assert response["status"] == "invalid_request"
    assert response["error"].startswith("address must be non-negative")
    assert repr(params.get("address", params.get("identifier"))) in response["error"]


def test_read_unmapped_address_raises_naming_the_address(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(memory={0x1000: b"\x41\x42\x43\x44"})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    with pytest.raises(RuntimeError, match="0xdead.*not mapped"):
        instance._read(None, "0xdead", 16)


def test_read_short_read_returns_mapped_bytes_with_note(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(memory={0x1000: b"\x01\x02\x03\x04"})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._read(None, "0x1000", 16)

    assert result["length"] == 4
    assert result["hex"] == "01020304"
    assert result["short_read"] is True
    assert result["requested_length"] == 16
    assert "short read" in result["note"]
    assert "0x1000" in result["note"]


def test_read_caps_a_pathological_length_and_says_so_827(monkeypatch):
    # #827 item 4: the only gate on a raw read was `length < 0`, so a raw-socket
    # client (or `py exec`) could ask for the whole address space and have the
    # bridge allocate it with nothing to stop it -- while the linear-disassembly
    # sibling caps at `_LINEAR_DISASM_MAX`. The cap must be REPORTED: a bounded
    # dump that renders like the whole window is the failure mode the note
    # exists to prevent.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    # `raising=False` on purpose: pre-fix there is no `_READ_MAX`, and the red
    # this test must produce is the CAP MISSING FROM THE ANSWER, not a missing
    # attribute in its own setup. Renaming the constant still fails later (the
    # request below would then not be capped at all).
    monkeypatch.setattr(bridge.read_misc, "_READ_MAX", 8, raising=False)
    bv = _FakeBV(memory={0x1000: b"\x41" * 64})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._read(None, "0x1000", 1000)

    assert result["capped"] is True
    assert result["length"] == 8                    # clamped to the cap
    assert result["requested_length"] == 1000       # the caller's own number
    assert "capped at 8 bytes (requested 1000)" in result["note"]

    # At the ceiling exactly, nothing fires: the guard does not change the answer
    # to an ordinary read.
    at_cap = instance._read(None, "0x1000", 8)
    assert "capped" not in at_cap and "note" not in at_cap
    assert at_cap["length"] == 8


def test_read_cap_composes_with_a_short_read_827(monkeypatch):
    # A capped request that ALSO runs off the mapping reports both facts on one
    # note, and `requested_length` stays the caller's original number rather than
    # collapsing to whichever bound fired first.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(bridge.read_misc, "_READ_MAX", 8, raising=False)
    bv = _FakeBV(memory={0x1000: b"\x42" * 4})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._read(None, "0x1000", 9)

    assert result["capped"] is True and result["short_read"] is True
    assert result["length"] == 4
    assert result["requested_length"] == 9
    assert "capped at 8 bytes (requested 9)" in result["note"]
    assert "short read" in result["note"]


# --- imports --summary ---


def test_imports_summary_aggregates_counts(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    sym_a = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "printf")
    sym_a.short_name = "printf"
    sym_a.namespace = "libc"

    sym_b = fake_bn.Symbol(fake_bn.SymbolType.ImportedDataSymbol, 0x2000, "__stdout")
    sym_b.short_name = "__stdout"
    sym_b.namespace = "libc"

    sym_c = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x3000, "read")
    sym_c.short_name = "read"
    sym_c.namespace = "libc"

    sym_d = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x4000, "foobar")
    sym_d.short_name = "foobar"
    sym_d.namespace = "libfoo"

    bv = _FakeBV(symbols=[sym_a, sym_b, sym_c, sym_d])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None, summary=True)

    assert result["total_symbols"] == 4
    assert result["namespaces"] == {"libc": 3, "libfoo": 1}
    assert result["by_kind"] == {"function": 3, "data": 1}


def test_imports_summary_empty(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None, summary=True)

    assert result["total_symbols"] == 0
    assert result["namespaces"] == {}
    assert result["by_kind"] == {}


def test_imports_default_sort_surfaces_function_imports_first(monkeypatch):
    # #07: address-kind internals must not bury function/libc imports in the
    # default listing -- a `head`/page read should show the function imports.
    # The address symbol is named to sort FIRST alphabetically, so only a
    # kind-priority sort (not a name sort) can surface the function import.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    addr_sym = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x1000, "aaa_internal")
    addr_sym.short_name = "aaa_internal"
    fn_sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x2000, "memcpy")
    fn_sym.short_name = "memcpy"
    bv = _FakeBV(symbols=[addr_sym, fn_sym])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    items = instance._imports(None)["items"]
    assert items[0]["kind"] == "function" and items[0]["name"] == "memcpy"
    kinds = [it["kind"] for it in items]
    assert kinds.index("function") < kinds.index("address")


# --- papercuts: pagination, clean errors, force-analysis echo -----------------


def test_imports_pagination_slices_offset_and_limit(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    syms = []
    for i in range(5):
        s = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000 + i, f"fn{i}")
        s.short_name = f"fn{i}"
        s.namespace = "lib"
        syms.append(s)
    bv = _FakeBV(symbols=syms)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    full = instance._imports(None)
    full_items = full["items"]
    assert [item["name"] for item in full_items] == ["fn0", "fn1", "fn2", "fn3", "fn4"]
    assert full["total"] == 5 and full["has_more"] is False
    page = instance._imports(None, offset=1, limit=2)
    # The page carries the slice AND the honest total/remainder metadata.
    assert page["items"] == full_items[1:3]
    assert page["total"] == 5
    assert page["offset"] == 1 and page["limit"] == 2 and page["returned"] == 2
    assert page["has_more"] is True   # offset 1 + 2 returned < 5 total
    # summary aggregates the whole set regardless of offset/limit.
    summary = instance._imports(None, summary=True, offset=1, limit=2)
    assert summary["total_symbols"] == 5


def test_imports_rejects_negative_offset_and_limit(monkeypatch):
    # Non-CLI callers (raw socket / py exec) must hit the same paging guard the
    # sibling list ops enforce, not a silent negative-index slice (#68).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(symbols=[])
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    with pytest.raises(bridge.OperationFailure) as e1:
        instance._imports(None, offset=-1)
    assert e1.value.status == "invalid_request"
    with pytest.raises(bridge.OperationFailure) as e2:
        instance._imports(None, limit=-5)
    assert e2.value.status == "invalid_request"
    with pytest.raises(bridge.OperationFailure) as e3:
        instance._imports(None, limit=0)   # zero limit is degenerate too
    assert e3.value.status == "invalid_request"


def test_sections_pagination_slices_offset_and_limit(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    secs = {
        ".a": _FakeSection(".a", 0x1000, 0x1100),
        ".b": _FakeSection(".b", 0x2000, 0x2100),
        ".c": _FakeSection(".c", 0x3000, 0x3100),
    }
    bv = _FakeBV(sections=secs)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    full = instance._sections(None)
    assert [s["name"] for s in full["items"]] == [".a", ".b", ".c"]
    assert full["total"] == 3 and full["has_more"] is False
    page = instance._sections(None, offset=1, limit=1)
    assert [s["name"] for s in page["items"]] == [".b"]
    # The truncated page still reports the true total + remainder.
    assert page["total"] == 3 and page["returned"] == 1 and page["has_more"] is True


# --- --quick honesty: don't return a misleading empty result on an unanalyzed view


def test_strings_requires_refresh_when_quick_loaded(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    # Quick-loaded: strings analysis hasn't run, so refuse rather than return [].
    bridge._quick_loaded_views.add(bv)
    with pytest.raises(RuntimeError, match="loaded with --quick"):
        instance._strings(None, query=None, offset=0, limit=100)

    # Once analysis lands, strings answers normally (here: genuinely empty).
    bridge._quick_loaded_views.discard(bv)
    result = instance._strings(None, query=None, offset=0, limit=100)
    assert result["items"] == [] and result["total"] == 0


def test_function_list_envelope_discloses_quick_analysis_state(monkeypatch):
    # #437: a --quick-loaded target's function count is PARTIAL, but the
    # `functions` envelope looked complete ({count, total} with no state). Thread
    # the analysis_state the bridge already derives into list/search (count + full).
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    bridge._quick_loaded_views.add(bv)
    for env in (
        instance._list_functions("active"),
        instance._list_functions("active", count_only=True),
        instance._search_functions("active", ""),
        instance._search_functions("active", "", count_only=True),
    ):
        assert env["analysis_state"] == "quick", env
        assert env["partial"] is True, env

    bridge._quick_loaded_views.discard(bv)
    for env in (
        instance._list_functions("active"),
        instance._list_functions("active", count_only=True),
        instance._search_functions("active", ""),
        instance._search_functions("active", "", count_only=True),
    ):
        assert env["analysis_state"] == "full", env
        assert env["partial"] is False, env


def test_function_list_search_min_size_drops_thunk_veneers(monkeypatch):
    # #446: --min-size drops the tiny PLT/GOT thunk veneers (typically <= 16 bytes)
    # that otherwise list/search under the same name as the real body.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(functions=[
        _FakeFunction(0x1000, "RFCOMM_Recv", total_bytes=16),    # veneer
        _FakeFunction(0x2000, "RFCOMM_Recv", total_bytes=880),   # real body
        _FakeFunction(0x3000, "helper", total_bytes=40),
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    full = instance._list_functions("active")
    assert full["total"] == 3
    filtered = instance._list_functions("active", min_size=100)
    assert [it["address"] for it in filtered["items"]] == ["0x2000"]
    assert filtered["total"] == 1
    assert instance._list_functions("active", min_size=100, count_only=True)["count"] == 1

    hits = instance._search_functions("active", "RFCOMM", min_size=100)
    assert [it["address"] for it in hits["items"]] == ["0x2000"]
    assert instance._search_functions("active", "RFCOMM", min_size=100, count_only=True)["count"] == 1


def test_function_search_word_boundary_excludes_substring_fps(monkeypatch):
    # #457: plain (substring) `function search popen` matches unrelated symbols like
    # zipOpenArchive (which contains "popen") -- a sink-survey false positive.
    # --word matches the query only as a whole identifier token; --exact is stricter.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(functions=[
        _FakeFunction(0x1000, "popen"),
        _FakeFunction(0x2000, "popen@plt"),
        _FakeFunction(0x3000, "zipOpenArchive"),   # contains "popen" as a substring
        _FakeFunction(0x4000, "my_popen_wrapper"),
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    def names(res):
        return sorted(it["name"] for it in res["items"])

    # Plain substring: all four match (the trap).
    assert names(instance._search_functions("active", "popen")) == \
        ["my_popen_wrapper", "popen", "popen@plt", "zipOpenArchive"]
    # --word: only the whole-token matches; the substring FPs are excluded.
    assert names(instance._search_functions("active", "popen", word=True)) == \
        ["popen", "popen@plt"]
    # --exact: only the exact name.
    assert names(instance._search_functions("active", "popen", exact=True)) == ["popen"]
    assert instance._search_functions("active", "popen", word=True, count_only=True)["count"] == 2


def test_refresh_clears_quick_state_and_enables_strings(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(strings=[])
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: bv)
    # #775: `target_info` takes ONE snapshot now (view + listing from the
    # same refresh), so the composed seam needs stubbing too.
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot",
                        lambda selector: (bv, []), raising=False)
    monkeypatch.setattr(instance.targets, "refresh",
                        lambda strict=False: [{"target_id": "sole-target"}])

    bridge._quick_loaded_views.add(bv)
    instance._refresh(None)  # runs analysis and clears the quick flag

    assert bv not in bridge._quick_loaded_views
    assert getattr(bv, "analysis_updated", False) is True
    result = instance._strings(None, query=None, offset=0, limit=100)
    assert result["items"] == [] and result["total"] == 0


def test_gated_reads_say_retry_while_a_refresh_is_running_996(monkeypatch):
    """#996: while `bn refresh` analyses a --quick view, a gated read must not
    tell the agent to run `bn refresh` -- that starts a second analysis. It says
    one is in progress (with progress) and to retry; afterwards the reads work,
    and a quick view nobody is refreshing keeps the original directive."""
    bridge = _load_bridge(monkeypatch)
    # The bridge_state THIS loaded bridge shares (the loader may load a fresh
    # package copy), reached through the globals of a name it imports from there.
    bridge_state = types.SimpleNamespace(**bridge.view_session_key.__globals__)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "decode")
    bv = _FakeBV(strings=[], symbols=[sym])
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: bv)
    monkeypatch.setattr(instance.targets, "resolve", lambda selector: bv)
    monkeypatch.setattr(instance.targets, "resolve_with_snapshot",
                        lambda selector: (bv, []), raising=False)
    monkeypatch.setattr(instance.targets, "refresh",
                        lambda strict=False: [{"target_id": "sole-target"}])
    bridge._quick_loaded_views.add(bv)

    # #1149: imports are available immediately; caller counts and field
    # references need analysis, even when the final answer really is zero.
    gated_reads = (
        lambda: instance._callsites(None, "decode", within_identifiers=[]),
        lambda: instance._strings(None, query=None, offset=0, limit=10),
        lambda: instance._imports(None, with_callers=True),
        lambda: instance._field_xrefs(None, "Record.length"),
    )
    assert [row["name"] for row in instance._imports(None)["items"]] == ["decode"]
    for call in gated_reads:
        with pytest.raises(RuntimeError, match=r"Run `bn refresh`"):
            call()

    seen: list[tuple[str, int, int]] = []

    def analyse():
        # BN can grow the total and reset the count during one refresh (#1020).
        for count, total in ((1879, 2117), (238, 2607), (20440, 20471)):
            bv.analysis_progress = types.SimpleNamespace(count=count, total=total)
            assert [row["name"] for row in instance._imports(None)["items"]] == ["decode"]
            for call in gated_reads:
                with pytest.raises(RuntimeError) as exc:
                    call()
                seen.append((str(exc.value), count, total))
        bv.types["Record"] = _FakeType("struct Record", members=[_FakeMember(0, "length", "int")])
        bv.get_code_refs_for_type_field = lambda name, offset: []
        bv.get_data_refs_for_type_field = lambda name, offset: []

    bv.update_analysis_and_wait = analyse
    instance._refresh(None)

    for message, count, total in seen:
        assert "full analysis is in progress" in message
        assert f"BN reports count={count}, total={total}" in message
        assert "both may reset or change" in message
        assert "not overall completion or time remaining" in message
        assert "started " in message and "s ago" in message
        assert "do not start another refresh" in message
        assert "loaded with --quick" in message
        assert "Run `bn refresh`" not in message
    assert any(message.startswith("Callsites are not available yet") for message, _, _ in seen)
    assert bv not in bridge._quick_loaded_views
    assert bv not in bridge_state._refreshing_views
    bridge_state.require_analysis(bv, "Callsites", plural=True)  # analysed: no refusal
    row = instance._imports(None, with_callers=True)["items"][0]
    assert (row["code_ref_count"], row["caller_count"], row["callers"]) == (0, 0, [])
    refs = instance._field_xrefs(None, "Record.length")
    assert refs["total"] == 0 and refs["items"] == []


@pytest.mark.parametrize("progress", [
    None,
    types.SimpleNamespace(count=0, total=0),
    types.SimpleNamespace(count="unavailable", total=1),
])
def test_gated_read_uses_elapsed_time_when_progress_is_unavailable(monkeypatch, progress):
    bridge = _load_bridge(monkeypatch)
    bridge_state = types.SimpleNamespace(**bridge.view_session_key.__globals__)
    bv = _FakeBV()
    bv.analysis_progress = progress
    bridge._quick_loaded_views.add(bv)
    bridge._refreshing_views[bv] = time.monotonic() - 12
    try:
        with pytest.raises(RuntimeError) as exc:
            bridge_state.require_analysis(bv, "Callsites", plural=True)
        message = str(exc.value)
        assert "full analysis is in progress, started " in message
        assert int(message.split("started ")[1].split("s ago")[0]) >= 12
        assert "count=" not in message and "total=" not in message
        assert "do not start another refresh" in message
    finally:
        bridge._refreshing_views.pop(bv, None)
        bridge._quick_loaded_views.discard(bv)


def test_sections_rejects_negative_count(monkeypatch):
    # #100: _sections re-enforces the count contract for raw callers.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    monkeypatch.setattr(instance, "_resolve_view", lambda selector: _FakeBV(sections={}))
    with pytest.raises(bridge.OperationFailure) as exc:
        instance._sections("active", offset=-1)
    assert exc.value.status == "invalid_request"


def test_imports_collapses_got_slot_duplicates(monkeypatch):
    """Each import appears as a function/data PLT entry AND an (address) GOT slot
    of the same name -- ~half the list is dups. Collapse the GOT slots by default;
    --include-got shows them (#212)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    fn = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "memcpy")
    fn.short_name = "memcpy"; fn.namespace = ""
    got = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x2000, "memcpy")  # GOT slot dup
    got.short_name = "memcpy"; got.namespace = ""
    uniq = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x3000, "__gmon_start__")
    uniq.short_name = "__gmon_start__"; uniq.namespace = ""
    bv = _FakeBV(symbols=[fn, got, uniq])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)
    names = [(it["name"], it["kind"]) for it in result["items"]]
    assert ("memcpy", "function") in names
    assert ("memcpy", "address") not in names         # GOT dup collapsed
    assert ("__gmon_start__", "address") in names     # genuinely-unique address kept
    assert result["got_collapsed"] == 1

    full = instance._imports(None, include_got=True)
    assert ("memcpy", "address") in [(it["name"], it["kind"]) for it in full["items"]]
    assert "got_collapsed" not in full


def test_imports_surfaces_et_rel_external_symbols(monkeypatch):
    """An ET_REL .ko has no Imported* symbols; its kernel-API refs are
    ExternalSymbols (.extern). `bn imports` must surface them (#213)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    printk = fake_bn.Symbol(fake_bn.SymbolType.ExternalSymbol, 0x0, "printk")
    printk.short_name = "printk"; printk.namespace = ""
    kmalloc = fake_bn.Symbol(fake_bn.SymbolType.ExternalSymbol, 0x8, "__kmalloc")
    kmalloc.short_name = "__kmalloc"; kmalloc.namespace = ""
    bv = _FakeBV(symbols=[printk, kmalloc])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)
    names = {it["name"]: it["kind"] for it in result["items"]}
    assert names == {"printk": "external", "__kmalloc": "external"}


def test_imports_external_dedups_against_got_only_imports(monkeypatch):
    """On a standard ELF most imports are GOT-only (ImportAddressSymbol, no PLT
    function entry) and the SAME names reappear as ExternalSymbol. The external
    dedup must skip them so they aren't double-listed (address + external) --
    reintroducing #212. The dedup is against ALL emitted names, not just
    function/data (#213 review)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    # memcpy: GOT-only import (address kind, no function twin) + an external dup
    got = fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x1000, "memcpy")
    got.short_name = "memcpy"; got.namespace = ""
    ext = fake_bn.Symbol(fake_bn.SymbolType.ExternalSymbol, 0x0, "memcpy")
    ext.short_name = "memcpy"; ext.namespace = ""
    # a genuinely .ko-style external with no import twin -> must still appear
    only_ext = fake_bn.Symbol(fake_bn.SymbolType.ExternalSymbol, 0x8, "printk")
    only_ext.short_name = "printk"; only_ext.namespace = ""
    bv = _FakeBV(symbols=[got, ext, only_ext])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._imports(None)
    rows = [(it["name"], it["kind"]) for it in result["items"]]
    assert ("memcpy", "address") in rows
    assert ("memcpy", "external") not in rows         # deduped against the address entry
    assert ("printk", "external") in rows             # unique external still listed
    assert result["total"] == 2                        # not 3 (no double-list)


def test_exports_collapse_a_definition_listed_twice_and_count_it(monkeypatch):
    """Namespace duplicates collapse, but aliases and other kinds remain."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    def handler():
        return fake_bn.Symbol(fake_bn.SymbolType.FunctionSymbol, 0x1000, "on_packet",
                              binding=fake_bn.SymbolBinding.GlobalBinding)

    data = fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x1000, "on_packet",
                          binding=fake_bn.SymbolBinding.GlobalBinding)
    alias = handler()
    alias.raw_name = "on_packet_v2"
    bv = _FakeBV(symbols=[handler(), handler(), alias, data])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._exports(None)
    assert [(it["raw_name"], it["kind"]) for it in result["items"]] == [
        ("on_packet", "function"), ("on_packet_v2", "function"), ("on_packet", "data")]
    assert (result["total"], result["duplicates_collapsed"]) == (3, 1)
    page = instance._exports(None, offset=1, limit=2)
    assert page["items"] == result["items"][1:] and not page["has_more"]
    counted = instance._exports(None, count_only=True)
    assert (counted["count"], counted["total"], counted["duplicates_collapsed"]) == (3, 3, 1)


def test_exports_lists_global_weak_definitions_only(monkeypatch):
    """`bn exports` lists global/weak definitions from any symbol table;
    local definitions are excluded, without proving loader visibility (#921)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]

    pub = fake_bn.Symbol(fake_bn.SymbolType.FunctionSymbol, 0x1000, "_ZN3foo3bar4recvEi",
                         binding=fake_bn.SymbolBinding.GlobalBinding)
    pub.short_name = "foo::bar::recv"
    weak = fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2000, "g_table",
                          binding=fake_bn.SymbolBinding.WeakBinding)
    weak.short_name = "g_table"
    local = fake_bn.Symbol(fake_bn.SymbolType.FunctionSymbol, 0x3000, "helper",
                           binding=fake_bn.SymbolBinding.LocalBinding)
    local.short_name = "helper"
    bv = _FakeBV(symbols=[pub, weak, local])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._exports(None)
    names = {it["name"]: it for it in result["items"]}
    assert set(names) == {"_ZN3foo3bar4recvEi", "g_table"}       # local excluded
    assert names["_ZN3foo3bar4recvEi"]["display_name"] == "foo::bar::recv"  # demangled
    assert names["_ZN3foo3bar4recvEi"]["kind"] == "function"
    assert names["g_table"]["kind"] == "data"
    assert instance._exports(None, count_only=True)["count"] == 2


def test_sections_query_count_only_reflects_semantics_match(monkeypatch):
    # The count_only path must reflect the broader name-or-semantics match, not
    # the old name-only filter.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(sections={
        ".text": _FakeSection(".text", 0x1000, 0x5000, semantics=1),     # ReadOnlyCode
        ".rodata": _FakeSection(".rodata", 0x5000, 0x6000, semantics=2),  # ReadOnlyData
    })
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._sections(None, query="code", count_only=True)

    assert result["count"] == 1 and result["total"] == 1

def test_sections_query_matches_semantics_not_just_name(monkeypatch):
    # #257: --query should match the semantics label too, so `--query code`
    # finds executable sections (.text = ReadOnlyCode) even though "code" is
    # not in the section name. Match is case-insensitive.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        sections={
            ".text": _FakeSection(".text", 0x1000, 0x5000, semantics=1),     # ReadOnlyCode
            ".rodata": _FakeSection(".rodata", 0x5000, 0x6000, semantics=2),  # ReadOnlyData
            ".data": _FakeSection(".data", 0x6000, 0x7000, semantics=3),      # ReadWriteData
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._sections(None, query="code")

    names = [s["name"] for s in result["items"]]
    assert names == [".text"]

def test_sections_query_semantics_broadens_beyond_name(monkeypatch):
    # Intentional #257 behavior change (pinned so it isn't read as a no-side-
    # effect bugfix): `--query data` now matches any section whose SEMANTICS is
    # ReadOnlyData/ReadWriteData even when "data" is absent from the name.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(sections={
        ".text": _FakeSection(".text", 0x1000, 0x5000, semantics=1),    # ReadOnlyCode
        ".roseg": _FakeSection(".roseg", 0x5000, 0x6000, semantics=2),  # ReadOnlyData, no "data" in name
        ".rwseg": _FakeSection(".rwseg", 0x6000, 0x7000, semantics=3),  # ReadWriteData, no "data" in name
    })
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._sections(None, query="data")

    assert sorted(s["name"] for s in result["items"]) == [".roseg", ".rwseg"]

def test_sections_query_semantics_match_is_case_insensitive(monkeypatch):
    # An uppercase query still matches the (CamelCase) semantics label.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(sections={".text": _FakeSection(".text", 0x1000, 0x5000, semantics=1)})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._sections(None, query="CODE")

    assert [s["name"] for s in result["items"]] == [".text"]


def test_sections_wx_verdict_is_query_independent_461(monkeypatch):
    """#461 audit P1: the W+X verdict is computed over the FULL section set, so
    scoping `sections --query` to unrelated sections cannot flip it to a false
    'no W+X' all-clear (or a spurious 'unknown') on a genuinely W+X image."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        sections={
            ".text": _FakeSection(".text", 0x1000, 0x2000, semantics=1),
            ".jitcode": _FakeSection(".jitcode", 0x2000, 0x3000, semantics=3),   # W+X
            ".rodata": _FakeSection(".rodata", 0x3000, 0x4000, semantics=2),
        },
        segments={
            0x1000: _FakeSegment(readable=True, writable=False, executable=True),
            0x2000: _FakeSegment(readable=True, writable=True, executable=True),  # W+X
            0x3000: _FakeSegment(readable=True, writable=False, executable=False),
        },
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    assert instance._sections(None)["wx_verdict"] == "wx_sections_present"

    # Query excludes the W+X section: the PAGE is filtered, but the verdict still
    # reflects the whole binary (and still lists the full-set W+X section).
    filtered = instance._sections(None, query="rodata")
    assert [it["name"] for it in filtered["items"]] == [".rodata"]
    assert filtered["wx_verdict"] == "wx_sections_present"
    assert filtered["writable_executable_items"] == [".jitcode"]

    # A no-match query on a fully-permissioned binary is NOT spuriously "unknown".
    nomatch = instance._sections(None, query="zzznomatch")
    assert nomatch["items"] == []
    assert nomatch["wx_verdict"] == "wx_sections_present"


# --- data_vars: windowed typed-data read op (promoted out of py_exec) --------


def _data_window_bv():
    ptr_t = _FakeType("char*", width=4, type_class="PointerTypeClass")
    # A pointer ARRAY: its rendered text carries a '*' and (for the 1-element
    # case) its width equals one pointer, so only the type_class distinguishes
    # it from a real pointer.
    arr_t = _FakeType("void* [4]", width=16, type_class="ArrayTypeClass")
    arr1_t = _FakeType("void* [1]", width=4, type_class="ArrayTypeClass")
    int_t = _FakeType("int32_t", width=4, type_class="IntegerTypeClass", signed=True)
    big_t = _FakeType("struct config", width=64)  # too wide for a scalar value
    bv = _FakeBV(
        arch=_FakeArch(name="x86", address_size=4),
        data_vars={
            0x1000: _FakeDataVariable(0x1000, int_t),     # before window
            0x2000: _FakeDataVariable(0x2000, int_t),     # == lo: included
            0x2004: _FakeDataVariable(0x2004, ptr_t),     # -> named symbol
            0x2008: _FakeDataVariable(0x2008, ptr_t),     # -> ascii string
            0x2010: _FakeDataVariable(0x2010, arr_t),
            0x2018: _FakeDataVariable(0x2018, arr1_t),
            0x2020: _FakeDataVariable(0x2020, big_t),
            0x3000: _FakeDataVariable(0x3000, int_t),     # == hi: excluded
        },
        symbols=[
            types.SimpleNamespace(address=0x2004, name="g_handler"),
            types.SimpleNamespace(address=0x5000, name="on_message"),
        ],
        sections={".data": _FakeSection(".data", 0x2000, 0x2800)},
        memory={
            0x2000: (b"\x2a\x00\x00\x00"          # 0x2000: value 42
                     b"\x00\x50\x00\x00"          # 0x2004: -> 0x5000 (on_message)
                     b"\x00\x60\x00\x00"),        # 0x2008: -> 0x6000 ("hello")
            # Readable on purpose: if the 1-element pointer array were treated
            # as a pointer it WOULD decode to 0x5000/on_message, so the row
            # staying undecorated is real evidence, not an unmapped-read artifact.
            0x2018: b"\x00\x50\x00\x00",
            0x6000: b"hello\x00",
        },
    )
    return bv


def test_data_vars_window_rows_carry_typed_fields(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _data_window_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._data_vars(None, start="0x2000", end="0x3000")

    assert result["kind"] == "data_vars"
    assert result["has_more"] is False
    rows = {row["address"]: row for row in result["items"]}
    # Half-open window: 0x1000 (before) and 0x3000 (== end) excluded, lo included.
    assert sorted(rows) == ["0x2000", "0x2004", "0x2008", "0x2010", "0x2018", "0x2020"]

    scalar = rows["0x2000"]
    assert scalar["type"] == "int32_t" and scalar["width"] == 4 and scalar["value"] == 42
    assert scalar["section"] == ".data"

    to_sym = rows["0x2004"]
    assert to_sym["name"] == "g_handler"
    assert to_sym["pointer"] == "0x5000" and to_sym["pointer_symbol"] == "on_message"

    to_str = rows["0x2008"]
    assert to_str["pointer"] == "0x6000" and to_str["pointer_string"] == "hello"
    assert "pointer_symbol" not in to_str

    # A pointer ARRAY contains '*' but is not a pointer: it must keep all
    # elements visible (no pointer/pointer_symbol/value collapse to the first slot).
    arr = rows["0x2010"]
    assert arr["width"] == 16 and "pointer" not in arr and "value" not in arr

    # The sharp case: a ONE-element pointer array is pointer-WIDE and its text
    # carries a '*', so a width+text heuristic collapses it to its first
    # element and silently hides that it is an array. Only type_class separates
    # them. Its slot is mapped and would decode to 0x5000/on_message if the
    # decode were still text-driven.
    arr1 = rows["0x2018"]
    assert (arr1["width"] == 4 and "pointer" not in arr1
            and "pointer_symbol" not in arr1 and "value" not in arr1)

    wide = rows["0x2020"]
    assert "value" not in wide


def test_data_vars_row_survives_a_throwing_symbol_or_section_accessor(monkeypatch):
    # #682 item 4: `get_symbol_at` / `get_sections_at` decorate a row; they do
    # not define it. They used to sit OUTSIDE the decode try/except, so one
    # throwing accessor killed the entire windowed read -- contradicting the
    # function's own guarantee that "the row still lists the var, just
    # undecorated". Red-first: without the guard this raises out of _data_vars.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _data_window_bv()

    def _boom(addr):
        raise RuntimeError("symbol server unavailable")

    monkeypatch.setattr(bv, "get_symbol_at", _boom)
    monkeypatch.setattr(bv, "get_sections_at", _boom)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._data_vars(None, start="0x2000", end="0x3000")

    rows = {row["address"]: row for row in result["items"]}
    # Every var is still listed, and still typed -- only the decoration is gone.
    assert sorted(rows) == ["0x2000", "0x2004", "0x2008", "0x2010", "0x2018", "0x2020"]
    assert rows["0x2000"]["type"] == "int32_t" and rows["0x2000"]["width"] == 4
    assert rows["0x2000"]["name"] == "" and "section" not in rows["0x2000"]


def test_data_vars_seeks_window_instead_of_scanning_all_vars(monkeypatch):
    # The py_exec predecessor iterated sorted(bv.data_vars) across the WHOLE
    # view; the op must seek via get_next_data_var_after and never visit
    # addresses at/after the window end.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _data_window_bv()
    visited = []
    original = bv.get_next_data_var_after

    def _tracked(address):
        visited.append(int(address))
        return original(address)

    monkeypatch.setattr(bv, "get_next_data_var_after", _tracked)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    instance._data_vars(None, start="0x2000", end="0x3000")

    assert visited, "op did not use the seek API at all"
    assert min(visited) >= 0x2000 - 1, "seek started before the window"
    assert max(visited) < 0x3000, "seek walked past the window end"


def test_data_vars_has_more_is_honest_at_the_cap(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _data_window_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    capped = instance._data_vars(None, start="0x2000", end="0x3000", limit=2)
    assert [r["address"] for r in capped["items"]] == ["0x2000", "0x2004"]
    assert capped["has_more"] is True

    # Exactly limit rows left in the window: nothing was truncated.
    exact = instance._data_vars(None, start="0x2000", end="0x3000", limit=6)
    assert len(exact["items"]) == 6
    assert exact["has_more"] is False


def test_data_vars_rejects_empty_window_and_bad_limit(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _data_window_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    with pytest.raises(bridge.OperationFailure):
        instance._data_vars(None, start="0x3000", end="0x2000")
    with pytest.raises(bridge.OperationFailure):
        instance._data_vars(None, start="0x2000", end="0x3000", limit=0)


def test_data_vars_unreadable_pointer_row_survives(monkeypatch):
    # A pointer var whose slot bytes are unmapped must still produce a row
    # (address/type/width), just without the pointer/pointer_symbol/pointer_string decoration.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    ptr_t = _FakeType("char*", width=4, type_class="PointerTypeClass")
    bv = _FakeBV(arch=_FakeArch(name="x86", address_size=4),
                 data_vars={0x2000: _FakeDataVariable(0x2000, ptr_t)},
                 memory={0x9000: b"\x00"})  # 0x2000 unmapped
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._data_vars(None, start="0x2000", end="0x2100")

    assert [r["address"] for r in result["items"]] == ["0x2000"]
    assert "pointer" not in result["items"][0]


def test_data_vars_scalar_signedness_follows_the_declared_type(monkeypatch):
    # bv.read_int defaults to sign=True, so an unsigned global whose top bit is
    # set was rendered as a negative number (`uint32_t` 0xf0000000 -> the value
    # -268435456). The decoded `v` must follow the TYPE's signedness, not
    # read_int's default.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(
        arch=_FakeArch(name="x86", address_size=4),
        data_vars={
            0x2000: _FakeDataVariable(0x2000, _FakeType("uint32_t", width=4,
                                                type_class="IntegerTypeClass", signed=False)),
            0x2004: _FakeDataVariable(0x2004, _FakeType("int32_t", width=4,
                                                type_class="IntegerTypeClass", signed=True)),
            # An integer the core left without a signedness flag: unsigned is
            # the honest reading of the raw bytes.
            0x2008: _FakeDataVariable(0x2008, _FakeType("flags_t", width=4,
                                                type_class="IntegerTypeClass")),
        },
        memory={0x2000: b"\x00\x00\x00\xf0" b"\xff\xff\xff\xff" b"\x00\x00\x00\xf0"},
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    rows = {row["address"]: row for row in instance._data_vars(None, start="0x2000", end="0x2100")["items"]}

    assert rows["0x2000"]["value"] == 0xF0000000   # NOT -268435456
    assert rows["0x2004"]["value"] == -1          # genuinely signed: -1, not 0xffffffff
    assert rows["0x2008"]["value"] == 0xF0000000


# --- data_symbols: named DataSymbol listing (promoted out of py_exec) --------


def test_data_symbols_lists_named_data_symbols_only(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    bv = _FakeBV(symbols=[
        fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2000, "g_state"),
        fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2010, "g_table"),
        fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2020, ""),          # unnamed
        fake_bn.Symbol(fake_bn.SymbolType.FunctionSymbol, 0x4000, "main"),  # not data
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._data_symbols(None)

    assert result["kind"] == "data_symbols"
    assert result["items"] == [
        {"a": "0x2000", "n": "g_state"},
        {"a": "0x2010", "n": "g_table"},
    ]
    # #682 item 1: the DEFAULT is a bounded page AT THE OP, not only on the
    # CLI. The issue's lock half is about the caller it names -- the
    # out-of-tree lens, which calls this op with no params at all -- so a
    # default of "the whole set" left exactly that consumer building and
    # serializing every row under the read lock. A caller that genuinely
    # wants the whole set now asks for it explicitly with `limit="all"`.
    assert result["limit"] == 100
    assert result["total"] == 2 and result["returned"] == 2
    assert result["has_more"] is False


class _CountingDataSym:
    """A DataSymbol whose `address` AND `name` reads are counted.

    `_data_symbols` reads `address` exactly once per materialized row (to render
    it) and never in the named-symbol filter, so that count IS the number of rows
    this read built -- the measurement `_FakeStringRef.type_reads` makes for
    `strings` (#814).

    `name` is the other half of the in-lock cost, and the one the op's docstring
    makes a claim about: the population must be SCANNED for the honest `total`
    (BN has no count-only API), so `name` is read once per symbol to filter, plus
    once more per row actually built. Counting it is what keeps "the remaining
    in-lock cost on the page path is that scan" a measured statement rather than
    an assertion -- a second pass over the population would double it while every
    row-count assertion stayed green."""

    def __init__(self, address: int, name: str):
        self._address = address
        self._name = name
        self.type = sys.modules["binaryninja"].SymbolType.DataSymbol
        self.address_reads = 0
        self.name_reads = 0

    @property
    def name(self):
        self.name_reads += 1
        return self._name

    @property
    def address(self):
        self.address_reads += 1
        return self._address


def test_data_symbols_builds_rows_for_the_page_only_682(monkeypatch):
    # #682 item 1, the lock half. This op used to construct a row (address ->
    # hex, plus name) for EVERY data symbol before slicing the page, so the
    # default read held the read lock for the whole build. A page must now build
    # the window only. The scan of the population for the honest `total` stays --
    # BN hands back the symbol list in one call and there is no count-only API,
    # so `name` is still read per symbol -- but no row is built outside it.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    syms = [_CountingDataSym(0x2000 + i * 8, f"g_{i}") for i in range(3000)]
    bv = _FakeBV(symbols=syms)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    page = instance._data_symbols(None, limit=25)

    assert page["total"] == 3000
    assert page["returned"] == 25 and page["has_more"] is True
    assert page["items"][0] == {"a": "0x2000", "n": "g_0"}
    built = sum(s.address_reads for s in syms)
    assert built <= 26, f"{built} row(s) materialized for a 25-row page of 3000 data symbols"


def test_data_symbols_default_read_builds_the_page_only_682(monkeypatch):
    # #682 item 1's lock half AT THE CALLER THE ISSUE NAMES. The issue's
    # complaint is that this op "holds the read lock for the full build on a
    # large target -- a mild inversion of the thesis the op was added under (it
    # exists so lens reads *stop* blocking other clients)", and its remedy is
    # "paged=True, and let the lens ask for the full set explicitly". The lens
    # passes NO limit, so bounding only the CLI leaves that caller paying the
    # whole build under the lock. The PARAMLESS read must build the page only.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    syms = [_CountingDataSym(0x2000 + i * 8, f"g_{i}") for i in range(3000)]
    bv = _FakeBV(symbols=syms)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    page = instance._data_symbols(None)

    assert page["total"] == 3000
    assert page["limit"] == 100 and page["returned"] == 100
    assert page["has_more"] is True
    built = sum(s.address_reads for s in syms)
    assert built <= 101, (
        f"{built} row(s) materialized for a default read of 3000 data symbols; "
        f"the caller #682 names pays that build under the read lock")


def test_data_symbols_default_bound_holds_on_every_page_682(monkeypatch):
    # A CHARACTERIZATION test: the op already behaved this way when this test
    # was written, so it closes a coverage gap rather than pinning new
    # behaviour. It earns its place on the mutations it kills, quoted in the
    # PR: a bound scoped to `offset == 0`, a window taken over the raw symbol
    # list, an unfiltered `total`, and a second pass over the population.
    #
    # The default is a property of the READ, not of the first page. A caller
    # paging its index sends `offset` and keeps letting the op choose the page
    # size, so a bound scoped to `offset == 0` would hand that caller the whole
    # unbounded tail from page two on -- the same lock inversion #682 names,
    # one call later.
    #
    # The population also carries UNNAMED symbols, interleaved: the window is
    # taken over the NAMED population (the one `total` counts), so a window
    # computed over the raw symbol list would short the page while `has_more`
    # still promised a remainder.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    named = [_CountingDataSym(0x2000 + i * 16, f"g_{i}") for i in range(3000)]
    unnamed = [_CountingDataSym(0x2008 + i * 16, "") for i in range(3000)]
    population = [s for pair in zip(named, unnamed) for s in pair]
    bv = _FakeBV(symbols=population)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    page = instance._data_symbols(None, offset=500)

    assert page["total"] == 3000                      # named only
    assert page["limit"] == 100 and page["returned"] == 100
    assert page["offset"] == 500 and page["has_more"] is True
    assert page["items"][0] == {"a": hex(0x2000 + 500 * 16), "n": "g_500"}
    assert page["items"][-1] == {"a": hex(0x2000 + 599 * 16), "n": "g_599"}
    built = sum(s.address_reads for s in population)
    assert built <= 101, (
        f"{built} row(s) materialized for a default read at offset 500 of 3000 "
        f"data symbols; the default bounds the first page only")
    # The scan is the remaining in-lock cost the op's docstring claims, so its
    # SIZE is pinned too: one `name` read per symbol to filter, plus one per
    # row actually built. A second pass over the population doubles this while
    # every row count above stays green.
    scanned = sum(s.name_reads for s in population)
    assert scanned <= len(population) + 100, (
        f"{scanned} name read(s) over a {len(population)}-symbol population; "
        f"the page path must scan it once, not repeatedly")


def test_data_symbols_explicit_whole_set_request_682(monkeypatch):
    # The escape hatch the issue asks for: "let the lens ask for the full set
    # explicitly". `limit="all"` is that request over the wire, and the
    # envelope echoes it as the established no-cap `limit: null` rather than
    # as a page of some size.
    #
    # NOT `limit=0`: this repo already gives a caller-visible zero the
    # OPPOSITE meaning -- "asks for the schema, not the rows"
    # (skills/bn-kernel/SKILL.md), which the client layers turn into a
    # one-row wire probe precisely because every op refuses a zero limit.
    # One wire value meaning "the cheapest possible read" everywhere else and
    # "the most expensive possible read" here is the trap this op's whole
    # default exists to remove. A token cannot be reached by int() coercion
    # either, so no malformed limit can fall into it.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    syms = [_CountingDataSym(0x2000 + i * 8, f"g_{i}") for i in range(250)]
    bv = _FakeBV(symbols=syms)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    whole = instance._data_symbols(None, limit="all")

    assert whole["returned"] == 250 and whole["total"] == 250
    assert whole["limit"] is None and whole["has_more"] is False
    assert whole["items"][-1] == {"a": hex(0x2000 + 249 * 8), "n": "g_249"}


def test_data_symbols_zero_and_near_miss_limits_stay_refused_682(monkeypatch):
    # The uncap is one exact token. Every numeric limit keeps the contract the
    # rest of the bridge documents (`limit >= 1`), so a zero stays the refusal
    # the schema-probe convention relies on, and a near-miss token is refused
    # by NAME rather than by a generic "must be an integer" that hides which
    # word was meant.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    bv = _FakeBV(symbols=[
        fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2000 + i * 8, f"g_{i}")
        for i in range(5)
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    for spelling in (0, "0", 0.4, 0.0, False, -1, [], "abc"):
        with pytest.raises(bridge.OperationFailure):
            instance._data_symbols(None, limit=spelling)

    with pytest.raises(bridge.OperationFailure, match='"all"'):
        instance._data_symbols(None, limit="ALL")

    # ...and an ordinary coercible page size still pages.
    assert instance._data_symbols(None, limit="2")["returned"] == 2


def test_data_symbols_limit_past_the_total_is_not_an_error_682(monkeypatch):
    # "Let a caller who wants the full set ask for it": a limit larger than the
    # population clamps to the population instead of erroring or padding, and it
    # is echoed back so the envelope stays honest about what was asked.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    bv = _FakeBV(symbols=[
        fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2000 + i * 8, f"g_{i}")
        for i in range(5)
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    whole = instance._data_symbols(None, limit=1000000)

    assert whole["limit"] == 1000000 and whole["returned"] == 5
    assert whole["total"] == 5 and whole["has_more"] is False
    assert [s["n"] for s in whole["items"]] == [f"g_{i}" for i in range(5)]


def test_data_symbols_offset_past_the_end_discloses_the_total_682(monkeypatch):
    # #682 item 4, which must keep working now that the CLI defaults to a page:
    # an over-shot offset is an EMPTY PAGE, not an empty view, and the true
    # total has to survive so the reader can re-page (the text renderer turns
    # this into "none (offset N is past the end; M total)").
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    bv = _FakeBV(symbols=[
        fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2000 + i * 8, f"g_{i}")
        for i in range(4)
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    over = instance._data_symbols(None, offset=2000, limit=100)

    assert over["items"] == [] and over["returned"] == 0
    assert over["total"] == 4 and over["offset"] == 2000
    assert over["has_more"] is False


def test_data_symbols_pages_on_demand_with_an_honest_total(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    bv = _FakeBV(symbols=[
        fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2000 + i * 8, f"g_{i}")
        for i in range(5)
    ])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    page = instance._data_symbols(None, offset=1, limit=2)

    assert [s["n"] for s in page["items"]] == ["g_1", "g_2"]
    assert page["total"] == 5          # the true total, not the page size
    assert page["offset"] == 1 and page["limit"] == 2 and page["returned"] == 2
    assert page["has_more"] is True

    tail = instance._data_symbols(None, offset=3, limit=2)
    assert [s["n"] for s in tail["items"]] == ["g_3", "g_4"]
    assert tail["has_more"] is False

    # A NEGATIVE limit and a negative offset stay refused rather than
    # silently dropping the tail via slice math. A ZERO limit is refused
    # too -- the whole-set escape hatch is the token `limit="all"`, not a
    # zero (#682 item 1); that half is pinned by
    # test_data_symbols_zero_and_near_miss_limits_stay_refused_682.
    with pytest.raises(bridge.OperationFailure):
        instance._data_symbols(None, limit=-1)
    with pytest.raises(bridge.OperationFailure):
        instance._data_symbols(None, offset=-1)


def test_data_symbols_surfaces_a_lookup_failure_instead_of_reporting_none(monkeypatch):
    # A blanket `except Exception: symbols = []` made a real BN failure
    # indistinguishable from "this binary has no data symbols" -- the caller
    # would drop every data hotspot and never learn why.
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _FakeBV(symbols=[])

    def _boom(sym_type, *a, **k):
        raise RuntimeError("core symbol table unavailable")

    monkeypatch.setattr(bv, "get_symbols_of_type", _boom)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    with pytest.raises(RuntimeError, match="core symbol table unavailable"):
        instance._data_symbols(None)


def _patch_versym(image, index, value):
    """Set `.gnu.version` entry *index* of a `_build_elf` image to *value*."""
    import struct

    from test_elf_dynamic import _BASE, _dynamic_entries_at

    rows, _fmt = _dynamic_entries_at(image)
    versym = next(value_ for _at, tag, value_ in rows if tag == 0x6FFFFFF0) - _BASE
    out = bytearray(image)
    struct.pack_into("<H", out, versym + 2 * index, value)
    return bytes(out)


@pytest.mark.parametrize("shape", ["unknown_index", "two_versions", "versym_without_verneed"])
def test_unattributed_imports_get_the_neutral_note_never_unversioned_1037(monkeypatch, shape):
    """#1037 review round 4: three valid or edge-case shapes left an import
    unattributed and bn called it "unversioned": a version index naming no
    requirement entry, one name required at two versions from two libraries,
    and a DT_VERSYM with no DT_VERNEED. The note now states what bn does."""
    from test_elf_dynamic import _build_elf

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    needed = ("libc.so.6", "libstdc++.so.6")
    if shape == "unknown_index":
        image = _patch_versym(_build_elf(needed=needed, symbols=(
            ("printf", "libc.so.6"), ("_ZNSo3putEc", "libstdc++.so.6"),
            ("__gmon_start__", None))), 2, 9)   # `_ZNSo3putEc` -> no such index
    elif shape == "two_versions":
        image = _build_elf(needed=needed, symbols=(
            ("printf", "libc.so.6"), ("printf", "libstdc++.so.6"),
            ("_ZNSo3putEc", "libstdc++.so.6"), ("__gmon_start__", None)))
    else:
        image = _build_elf(needed=needed, symbols=(
            ("printf", None), ("_ZNSo3putEc", None), ("__gmon_start__", None)))
    bv = _versioned_import_bv(fake_bn, image=image)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    listed = instance._imports(None)
    nulls = [row for row in listed["items"] if row["library"] is None]
    expected_null = {"unknown_index": "_ZNSo3putEc", "two_versions": "printf",
                     "versym_without_verneed": "printf"}[shape]
    assert expected_null in {row["name"] for row in nulls}
    assert {row["library_note"] for row in nulls} == {NOTE}
    assert listed["unattributed_note"] == NOTE
    assert instance._imports(None, summary=True)["unattributed_note"] == NOTE
    assert "unversioned" not in json.dumps(listed)


def test_unattributed_imports_on_a_target_with_no_dt_needed_say_so_1037(monkeypatch):
    """#1037 review round 5: a shared object built without default libraries
    that calls one unresolved function has no DT_NEEDED entry. Its null row
    still gets the note, which must not point at an empty DT_NEEDED list."""
    from test_elf_dynamic import _build_elf

    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    image = _build_elf(needed=(), symbols=(("ext_call", None),))
    sym = fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1000, "ext_call")
    sym.short_name, sym.namespace = "ext_call", "BNINTERNALNAMESPACE"
    bv = _FakeBV(symbols=[sym])
    bv.parent_view = types.SimpleNamespace(
        start=0, length=len(image), read=lambda offset, size: image[offset:offset + size])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    expected = NO_NEEDED_NOTE
    listed = instance._imports(None)
    assert listed["items"][0]["library"] is None
    assert listed["items"][0]["library_note"] == expected
    assert (listed["library_unattributed"], listed["needed_libraries"],
            listed["unattributed_note"]) == (1, [], expected)
    assert instance._imports(None, summary=True)["unattributed_note"] == expected

    from bn.formatters import _render_name_address_list_text
    text = _render_name_address_list_text(listed)
    assert f"// 1 import(s) carry no library ({expected})" in text
    assert "DT_NEEDED):" not in text


# --- #1042 item 2: one name-to-address resolver for every address operand ----


def _named_data_bv(*extra_symbols, relocations=None):
    """`sock_path` (a pointer-typed data symbol) at 0x2018 and an unnamed int at
    0x2010, the shape a stripped decompile prints as `data_2010`."""
    fake_bn = sys.modules["binaryninja"]
    ptr_t = _FakeType("char const*", width=4, type_class="PointerTypeClass")
    int_t = _FakeType("int32_t", width=4, type_class="IntegerTypeClass", signed=True)
    return _FakeBV(
        arch=_FakeArch(name="x86", address_size=4),
        relocations=relocations,
        data_vars={0x2010: _FakeDataVariable(0x2010, int_t),
                   0x2018: _FakeDataVariable(0x2018, ptr_t)},
        symbols=[fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2018, "sock_path"),
                 *extra_symbols],
        sections={".data": _FakeSection(".data", 0x2000, 0x2100)},
        memory={0x2010: b"\x01\x00\x00\x00\x00\x00\x00\x00\x00\x60\x00\x00",
                0x6000: b"demo.sock\x00"},
    )


def test_read_resolves_a_data_symbol_name_and_says_how_1042(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _named_data_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._read(None, "sock_path", 4)

    assert result["address"] == "0x2018" and result["hex"] == "00600000"
    assert result["resolved_symbol"] == {"name": "sock_path", "kind": "data",
                                         "address": "0x2018"}
    # A number is still just an address, with nothing to disclose.
    assert "resolved_symbol" not in instance._read(None, "0x2018", 4)


def test_rendered_data_placeholder_resolves_only_when_no_symbol_has_the_name_1042(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    bv = _named_data_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    spelled = instance._read(None, "data_2010", 4)
    assert spelled["address"] == "0x2010" and spelled["hex"] == "01000000"
    assert spelled["resolved_symbol"]["kind"] == "placeholder"

    # The counterexample: a user NAMED something `data_2010`. The name means
    # that symbol, wherever it is -- never the address the spelling encodes.
    named = _named_data_bv(fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2018, "data_2010"))
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: named)
    owned = instance._read(None, "data_2010", 4)
    assert owned["address"] == "0x2018"
    assert owned["resolved_symbol"]["kind"] == "data"


def test_unmapped_placeholder_and_unknown_name_miss_under_the_resolver_prefix_1042(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _named_data_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    with pytest.raises(RuntimeError) as unmapped:
        instance._read(None, "data_dead0", 4)
    assert str(unmapped.value).startswith("Symbol not found: data_dead0.")
    assert "nothing is mapped at the address it spells (0xdead0)" in str(unmapped.value)

    # `sub_` claims a FUNCTION START, not merely mapped bytes.
    with pytest.raises(RuntimeError, match="no function starts at the address it spells"):
        instance._read(None, "sub_2010", 4)

    # A malformed 0x token is a bad address, not a symbol miss.
    with pytest.raises(ValueError, match="not a valid address"):
        instance._read(None, "0xZZ", 4)

    with pytest.raises(RuntimeError) as missing:
        instance._read(None, "no_such_global", 4)
    assert str(missing.value).startswith("Symbol not found: no_such_global.")


def test_address_operand_prefers_the_data_slot_and_refuses_two_data_addresses_1042(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    # An import is a data slot (GOT) and a stub under one spelling: a read of
    # the name is a read of data, so the data symbol wins over the function.
    bv = _named_data_bv(
        fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x2014, "recv"),
        fake_bn.Symbol(fake_bn.SymbolType.ImportedFunctionSymbol, 0x1100, "recv"),
    )
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)
    assert instance.ctx._resolve_address_operand(bv, "recv") == (
        0x2014, {"name": "recv", "kind": "data", "address": "0x2014"})

    # Two DATA addresses under one name is a choice the resolver will not make.
    twice = _named_data_bv(fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2010, "sock_path"))
    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: sock_path"):
        instance.ctx._resolve_address_operand(twice, "sock_path")


def test_pic_data_name_reads_the_definition_and_discloses_the_import_slot(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    slot = bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x2014, "sock_path")
    bv = _named_data_bv(slot)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    read = instance._read(None, "sock_path", 4)
    assert read["hex"] == "00600000"
    assert read["resolved_symbol"]["import_address"] == "0x2014"
    variables = instance._data_vars(None, at="sock_path")
    assert variables["items"][0]["pointer_string"] == "demo.sock"
    assert variables["resolved_symbols"] == [read["resolved_symbol"]]
    refs = instance._xrefs(None, "sock_path")
    assert refs["address"] == "0x2018" and refs["resolved_symbol"] == read["resolved_symbol"]
    # No implicit choice on a write, or with additional definitions or slots.
    with pytest.raises(RuntimeError, match="Ambiguous symbol"):
        instance.ctx._resolve_address_operand(bv, "sock_path")
    for kind in (bn.SymbolType.DataSymbol, bn.SymbolType.ImportAddressSymbol):
        bv = _named_data_bv(slot, bn.Symbol(kind, 0x2010, "sock_path"))
        with pytest.raises(RuntimeError, match="Ambiguous symbol"):
            instance._read(None, "sock_path", 4)


def test_pic_data_preference_refuses_a_display_name_collision(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    local = bn.Symbol(bn.SymbolType.DataSymbol, 0x2018, "labels")
    local.raw_name = "_ZN4demo6labelsE"
    slot = bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x2014, "labels")
    bv = _named_data_bv(local, slot)
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: labels"):
        instance._read(None, "labels", 4)
    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: labels"):
        instance._data_vars(None, at="labels")
    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: labels"):
        instance._xrefs(None, "labels")


def test_callable_global_slot_is_not_a_pic_data_alias(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    slot = bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x2014, "sock_path")
    stub = bn.Symbol(bn.SymbolType.ImportedFunctionSymbol, 0x1100, "sock_path")
    reloc = _FakeReloc(bn.RelocationType.ELFGlobalRelocationType, slot)
    bv = _named_data_bv(slot, stub, relocations={slot.address: [reloc]})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: sock_path"):
        instance._read(None, "sock_path", 4)
    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: sock_path"):
        instance._data_vars(None, at="sock_path")
    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: sock_path"):
        instance.ctx._resolve_address_operand(bv, "sock_path", purpose="write")
    refs = instance._xrefs(None, "sock_path")
    assert refs["import_resolved"] and refs["address"] == "0x1100"

    # An unrelated callable with the same display name cannot veto a data alias.
    stub.raw_name = "_Z9sock_pathv"
    assert instance._read(None, "sock_path", 4)["hex"] == "00600000"


def test_jump_slot_without_a_stub_is_not_a_pic_data_alias(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bn = sys.modules["binaryninja"]
    local = bn.Symbol(bn.SymbolType.DataSymbol, 0x2018, "show")
    slot = bn.Symbol(bn.SymbolType.ImportAddressSymbol, 0x2014, "show")
    caller = _FakeFunction(0x1000, "draw")
    bv = _FakeBV(symbols=[local, slot], functions=[caller],
                 relocations={0x2014: [_FakeReloc(bn.RelocationType.ELFJumpSlotRelocationType, slot)]},
                 code_refs={0x2014: [_FakeCodeRef(0x1004, caller)]})
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    refs = instance._xrefs(None, "show")
    assert refs["import_resolved"] and refs["address"] == "0x2014"
    assert [row["address"] for row in refs["items"]] == ["0x1004"]
    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: show"):
        instance._read(None, "show", 4)
    with pytest.raises(RuntimeError, match="Ambiguous symbol identifier: show"):
        instance._data_vars(None, at="show")


def test_data_vars_at_a_name_answers_the_one_variable_1042(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    bv = _named_data_bv()
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    result = instance._data_vars(None, at="sock_path")

    assert [row["address"] for row in result["items"]] == ["0x2018"]
    assert result["items"][0]["pointer"] == "0x6000"
    assert result["items"][0]["pointer_string"] == "demo.sock"
    assert result["at"] == "0x2018"
    assert result["resolved_symbols"] == [{"name": "sock_path", "kind": "data",
                                           "address": "0x2018"}]
    # An interior address is not a variable start: the answer is empty, and
    # names the address it looked at instead of reading as "no data here".
    interior = instance._data_vars(None, at="0x2019")
    assert interior["items"] == [] and interior["at"] == "0x2019"

    window = instance._data_vars(None, start="data_2010", end="0x2100")
    assert [row["address"] for row in window["items"]] == ["0x2010", "0x2018"]
    assert [entry["kind"] for entry in window["resolved_symbols"]] == ["placeholder"]

    for bad in ({}, {"at": "0x2018", "start": "0x2000", "end": "0x2100"},
                {"start": "0x2000"}):
        with pytest.raises(bridge.OperationFailure, match="either `at` or both"):
            instance._data_vars(None, **bad)


def test_data_symbols_query_filters_before_paging_1042(monkeypatch):
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    bv = _FakeBV(symbols=[
        fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x2000 + 8 * i, f"g_slot_{i}")
        for i in range(150)
    ] + [fake_bn.Symbol(fake_bn.SymbolType.DataSymbol, 0x3000, "Sock_Path")])
    monkeypatch.setattr(instance.ctx, "_resolve_view", lambda selector: bv)

    hit = instance._data_symbols(None, query="sock")
    assert hit["items"] == [{"a": "0x3000", "n": "Sock_Path"}]
    assert hit["total"] == 1 and hit["query"] == "sock"

    # The filter runs over the WHOLE population, not the first page of it.
    late = instance._data_symbols(None, query="g_slot_14", limit=5)
    assert [row["n"] for row in late["items"]] == [
        "g_slot_14", "g_slot_140", "g_slot_141", "g_slot_142", "g_slot_143"]
    assert late["total"] == 11 and late["has_more"] is True


def test_an_import_name_reads_its_got_slot_not_the_extern_placeholder_1048(monkeypatch):
    """#1048 review: `read puts 8` refused as ambiguous between the GOT slot
    (ImportAddressSymbol) and BN's `.extern` placeholder (ExternalSymbol)."""
    bridge = _load_bridge(monkeypatch)
    instance = bridge.BinaryNinjaBridge()
    fake_bn = sys.modules["binaryninja"]
    bv = _named_data_bv(
        fake_bn.Symbol(fake_bn.SymbolType.ImportAddressSymbol, 0x2014, "puts"),
        fake_bn.Symbol(fake_bn.SymbolType.ExternalSymbol, 0x2080, "puts"),
    )
    assert instance.ctx._resolve_address_operand(bv, "puts") == (
        0x2014, {"name": "puts", "kind": "data", "address": "0x2014"})
    # With no slot at all, the placeholder is still a reachable answer.
    only_extern = _named_data_bv(
        fake_bn.Symbol(fake_bn.SymbolType.ExternalSymbol, 0x2080, "puts"))
    assert instance.ctx._resolve_address_operand(only_extern, "puts")[0] == 0x2080
