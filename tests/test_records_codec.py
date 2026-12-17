"""Unit tests for binary codecs, named-record AST round-trips, container checks, and units."""

from __future__ import annotations

import math
import struct

import pytest

from cprlib import (
    CprCorruptFileError,
    CprNotFoundError,
    CprRecord,
    CprUnsupportedVersionError,
    CprValidationError,
    db_to_linear_gain,
    db_to_raw_volume,
    linear_gain_to_db,
    pan_to_panner_blob,
    panner_blob_to_pan,
    raw_volume_to_db,
    seconds_to_ticks,
    ticks_to_seconds,
)
from cprlib.constants import (
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_INSTANCE,
    REC_SUBTYPE_INSTANCE_ARRAY,
    REC_SUBTYPE_INT64_ARRAY,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_SUBTYPE_STRING_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
)
from cprlib.lowlevel import (
    encode_ascii_name,
    encode_bom_string,
    parse_cpr_container,
    parse_record,
    parse_record_sequence,
    rebuild_rif2_container,
    record_to_dict,
    section_for_offset,
    serialize_record,
    serialize_record_sequence,
)


def test_named_record_round_trips_all_types_and_subtypes_byte_exactly() -> None:
    inst = CprRecord(
        name="Plugin",
        type_code=REC_TYPE_CONTAINER,
        subtype_code=REC_SUBTYPE_INSTANCE,
        class_name="VST3Plugin",
        class_flags=0x00010002,
        uid=42,
        value=(CprRecord("Bypass", REC_TYPE_INT64, 0),),
    )
    records = (
        CprRecord("Enable", REC_TYPE_INT64, -7),
        CprRecord("Gain", REC_TYPE_FLOAT64, -3.5),
        CprRecord("String", REC_TYPE_STRING, "Lead Vox — Haupt"),
        CprRecord("Blob", REC_TYPE_CONTAINER, b"\x01\x02\x03\x04", REC_SUBTYPE_BLOB),
        CprRecord("Ids", REC_TYPE_CONTAINER, (10, -20, 30), REC_SUBTYPE_INT64_ARRAY),
        CprRecord("Tags", REC_TYPE_CONTAINER, ("Drums", "Mix"), REC_SUBTYPE_STRING_ARRAY),
        CprRecord(
            "Band",
            REC_TYPE_CONTAINER,
            (
                (CprRecord("Enable", REC_TYPE_INT64, 1), CprRecord("Freq", REC_TYPE_FLOAT64, 120.0)),
                (CprRecord("Enable", REC_TYPE_INT64, 0), CprRecord("Freq", REC_TYPE_FLOAT64, 4000.0)),
            ),
            REC_SUBTYPE_RECORD_ARRAY,
        ),
        CprRecord(
            "Wrap",
            REC_TYPE_CONTAINER,
            (CprRecord("Child", REC_TYPE_STRING, "Nested"),),
            REC_SUBTYPE_OBJECT,
        ),
        inst,
        CprRecord(
            "Slots",
            REC_TYPE_CONTAINER,
            (
                CprRecord(
                    name="",
                    type_code=REC_TYPE_CONTAINER,
                    subtype_code=REC_SUBTYPE_INSTANCE,
                    class_name="InsertSlot",
                    class_flags=1,
                    uid=99,
                    value=(CprRecord("On", REC_TYPE_INT64, 1),),
                ),
                None,
            ),
            REC_SUBTYPE_INSTANCE_ARRAY,
        ),
    )
    raw = serialize_record_sequence(records)
    parsed, stop, err = parse_record_sequence(raw)
    assert err is None and stop == len(raw) and len(parsed) == len(records)
    assert serialize_record_sequence(parsed) == raw
    assert serialize_record(parsed[8]) == serialize_record(inst)
    assert record_to_dict(parsed[2]) == "Lead Vox — Haupt"
    assert record_to_dict(parsed[3]) == "<blob 4 bytes>"
    assert record_to_dict(parsed[6])[0]["Freq"] == 120.0
    assert record_to_dict(parsed[8]) == {"_class": "VST3Plugin", "_uid": 42, "Bypass": 0}
    assert record_to_dict(parsed[9])[1] is None


def test_record_parser_rejects_truncated_and_unknown_subtypes() -> None:
    with pytest.raises(CprCorruptFileError):
        parse_record(b"\x00\x00\x00\x04Bad\x00\x00\x01\x00\x00")
    with pytest.raises(CprCorruptFileError):
        parse_record(b"\x00\x00\x00\x04Bad\x00\x00\x02\x99\x99")
    with pytest.raises(CprCorruptFileError):
        parse_record(b"\x00\x00\x00\x04Bad\x00\x00\x7f")


def test_container_parser_handles_rif2_sections_and_rejects_legacy_versions() -> None:
    root_payload = struct.pack(">I", 7) + b"Version" + struct.pack(">I", 11) + b"PAppVersion"
    ver_body = b"PAppVersion\x00" + encode_bom_string("Cubase 14.0.10")
    rif2 = rebuild_rif2_container([("ROOT", root_payload), ("ARCH", ver_body)])

    header = parse_cpr_container(rif2)
    assert header.magic == "RIF2" and header.is_64bit is True and header.form_tag == "NUND"
    assert header.app_version == "Cubase 14.0.10"
    assert [s.tag for s in header.sections] == ["ROOT", "ARCH"]
    assert header.sections[0].root_name == "Version" and header.sections[1].root_class == "PAppVersion"

    legacy_payload = b"PAppVersion\x00" + encode_bom_string("Cubase SX 2.0.2")
    legacy = b"RIFF" + struct.pack(">I", len(legacy_payload) + 12) + b"NUND"
    legacy += b"ROOT" + struct.pack(">I", len(legacy_payload)) + legacy_payload
    with pytest.raises(CprUnsupportedVersionError):
        parse_cpr_container(legacy)
    assert parse_cpr_container(legacy, allow_legacy=True).app_version == "Cubase SX 2.0.2"

    with pytest.raises(CprCorruptFileError):
        parse_cpr_container(b"NOT_A_CPR_FILE_AT_ALL")


def test_units_ticks_volume_gain_and_panner_conversions() -> None:
    assert math.isclose(ticks_to_seconds(480.0, 120.0), 0.5, rel_tol=1e-9)
    assert math.isclose(seconds_to_ticks(0.5, 120.0), 480.0, rel_tol=1e-9)
    raw_db = raw_volume_to_db(25856.0)
    assert raw_db is not None and math.isclose(raw_db, 0.0, abs_tol=1e-9)
    assert math.isclose(db_to_raw_volume(0.0), 25856.0, rel_tol=1e-9)
    lin_db = linear_gain_to_db(db_to_linear_gain(-6.0))
    assert lin_db is not None and math.isclose(lin_db, -6.0, abs_tol=1e-9)
    assert linear_gain_to_db(0.0) is None
    assert raw_volume_to_db(0.0) is None

    blob = pan_to_panner_blob(-0.5, template_blob=b"\x00" * 16 + b"TAIL")
    assert blob.endswith(b"TAIL")
    decoded = panner_blob_to_pan(blob)
    assert decoded is not None and math.isclose(decoded[0], -0.5, abs_tol=1e-4)
    assert panner_blob_to_pan(b"\x00\x00") is None

    assert db_to_linear_gain(-math.inf) == 0.0
    assert db_to_raw_volume(-math.inf) == 0.0
    for bad_db in (math.nan, math.inf, 10_000.0):
        with pytest.raises(ValueError):
            db_to_linear_gain(bad_db)
        with pytest.raises(ValueError):
            db_to_raw_volume(bad_db)
    assert str(CprNotFoundError("Track not found: Kick")) == "Track not found: Kick"


def test_trailing_bom_string_array_round_trips_byte_exactly_and_validates_inputs() -> None:
    # Steinberg 0x0004 string array where UTF-8 BOM trails outside u32 length
    raw_trailing = (
        encode_ascii_name("Tags")
        + struct.pack(">HHI", REC_TYPE_CONTAINER, REC_SUBTYPE_STRING_ARRAY, 2)
        + struct.pack(">I", 3)
        + b"Hi\x00\xef\xbb\xbf"
        + encode_bom_string("Inline")
    )
    parsed = parse_record(raw_trailing)
    assert parsed.value == ("Hi", "Inline")
    assert parsed.trailing_bom_flags == (True, False)
    assert serialize_record(parsed) == raw_trailing

    # Empty arrays & strict serializer type/bounds validation
    empty_obj = CprRecord("Empty", REC_TYPE_CONTAINER, (), REC_SUBTYPE_OBJECT)
    assert parse_record(serialize_record(empty_obj)).value == ()
    for bad in (
        CprRecord("B", REC_TYPE_CONTAINER, 5, REC_SUBTYPE_BLOB),
        CprRecord("S", REC_TYPE_STRING, None),
        CprRecord("I", REC_TYPE_INT64, 2**80),
        CprRecord("X", -1, 0),
        CprRecord("NönAscii", REC_TYPE_INT64, 0),
    ):
        with pytest.raises(CprValidationError):
            serialize_record(bad)

    # O(1) rejection of huge u32 count on small buffer and depth limit enforcement
    huge_arr = encode_ascii_name("Bad") + struct.pack(">HHI", REC_TYPE_CONTAINER, REC_SUBTYPE_INT64_ARRAY, 0xFFFFFFFF)
    with pytest.raises(CprCorruptFileError):
        parse_record(huge_arr)
    deep = CprRecord("Leaf", REC_TYPE_INT64, 1)
    for _ in range(70):
        deep = CprRecord("N", REC_TYPE_CONTAINER, (deep,), REC_SUBTYPE_OBJECT)
    with pytest.raises(CprValidationError):
        serialize_record(deep)


def test_container_handles_macos_version_decoy_arch_first_and_truncated_sections() -> None:
    # macOSX must NOT trigger legacy SX detection; decoy "1.0" before Cubase string must be skipped
    root_payload = b"PAppVersion\x00" + encode_bom_string("1.0") + encode_bom_string("Cubase 14.0.10 macOSX")
    arch_payload = b"PArrangement\x00\x00\x00\x00"
    body = b"ARCH" + struct.pack(">I", len(arch_payload)) + arch_payload
    body += b"ROOT" + struct.pack(">I", len(root_payload)) + root_payload
    riff32 = b"RIFF" + struct.pack(">I", len(body) + 4) + b"CPR " + body
    hdr = parse_cpr_container(riff32)
    assert hdr.app_version == "Cubase 14.0.10 macOSX"
    assert [s.tag for s in hdr.sections] == ["ARCH", "ROOT"]
    assert section_for_offset(hdr, 11) == ("HEADER", 11)
    assert section_for_offset(hdr, 12) == ("ARCH[0]", 0)

    truncated = b"RIF2" + struct.pack(">Q", 100) + b"NUND" + b"ROOT" + struct.pack(">Q", 9999) + b"short"
    with pytest.raises(CprCorruptFileError):
        parse_cpr_container(truncated)


def test_string_record_three_wire_variants_round_trip_and_reject_invalid_inputs() -> None:
    recs = (
        CprRecord("BomStr", REC_TYPE_STRING, "Prj", string_encoding="bom"),
        CprRecord("BomEmpty", REC_TYPE_STRING, "", string_encoding="bom"),
        CprRecord("PlainStr", REC_TYPE_STRING, "AudioSampleRate", string_encoding="plain_nul"),
        CprRecord("PlainEmpty", REC_TYPE_STRING, "", string_encoding="plain_nul"),
        CprRecord("ZeroEmpty", REC_TYPE_STRING, "", string_encoding="empty"),
    )
    raw = serialize_record_sequence(recs)
    parsed, stop, err = parse_record_sequence(raw)
    assert err is None and stop == len(raw)
    assert [r.string_encoding for r in parsed] == ["bom", "bom", "plain_nul", "plain_nul", "empty"]
    assert serialize_record_sequence(parsed) == raw

    with pytest.raises(CprValidationError):
        encode_bom_string("nonempty", encoding_kind="empty")
    with pytest.raises(CprValidationError):
        encode_bom_string("ok", encoding_kind="bogus")
    with pytest.raises(CprValidationError):
        encode_bom_string("\ud800", encoding_kind="bom")
