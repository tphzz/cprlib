"""Tests for Cubase 12+ RIF2 container framing, PAppVersion, PArrangeSetup, Metadata, and settings patcher."""

from __future__ import annotations

import struct

import pytest

from cprlib import (
    CprCorruptFileError,
    CprRecord,
    CprSession,
    CprUnsupportedVersionError,
    CprValidationError,
    patch_session_settings,
    verify_cpr_container,
)
from cprlib.constants import (
    PAN_LAW_LABELS,
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_INSTANCE,
    REC_SUBTYPE_INSTANCE_ARRAY,
    REC_SUBTYPE_OBJECT,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
)
from cprlib.lowlevel import (
    encode_bom_string,
    rebuild_rif2_container,
    replace_section_payload,
    serialize_record,
)


def _len_ascii(text: str, *, nul: bool = True) -> bytes:
    raw = text.encode("ascii") + (b"\x00" if nul else b"")
    return struct.pack(">I", len(raw)) + raw


def _build_version_arch(version_str: str = "Version 16.0.5") -> bytes:
    fields = (
        _len_ascii("Cubase")
        + _len_ascii(version_str)
        + _len_ascii("Oct 26 2026")
        + struct.pack(">I", 400)
        + _len_ascii("WIN64")
        + struct.pack(">I", 0)
        + _len_ascii("UTF-8")
        + _len_ascii("us")
    )
    return _len_ascii("PAppVersion") + struct.pack(">HQ", 2, len(fields)) + fields


def _build_arrangement_arch(
    *,
    setup_version: int = 9,
    fourcc: bytes = b"WAVE",
    fmt_tag: bytes = b"int24\x00\x00\x00",
    tempo_events: int = 1,
) -> bytes:
    pa_pay = bytearray(120)
    struct.pack_into(">d", pa_pay, 0, 0.0)
    struct.pack_into(">d", pa_pay, 20, 600.0)
    struct.pack_into(">I", pa_pay, 40, 5)
    struct.pack_into(">f", pa_pay, 48, 48000.0)
    struct.pack_into(">I", pa_pay, 76, 6)
    pa_pay[116:120] = fourcc
    pa_full = (
        bytes(pa_pay) + encode_bom_string("wav") + encode_bom_string("wav") + encode_bom_string("Wave File") + fmt_tag
    )
    dev_ev = b"\xff\xff\xff\xff" + _len_ascii("MDeviceTrackEvent") + b"\x00" * 20 + struct.pack(">d", 576000.0)
    mrk_ev = b"\xff\xff\xff\xff" + _len_ascii("MMarkerTrackEvent") + b"\x00" * 20 + struct.pack(">d", 576000.0)
    if tempo_events > 0:
        entries = b"".join(
            struct.pack(">fddH", 0.5 if i == 0 else (60.0 / 140.0), float(i) * 4.0, float(i) * 3840.0, 0)
            for i in range(tempo_events)
        )
        t_body = struct.pack(">I", tempo_events) + entries + struct.pack(">f", 120.0)
        tmp_ev = (
            struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)
            + _len_ascii("MTempoTrackEvent")
            + struct.pack(">HQ", 3, len(t_body))
            + t_body
        )
    else:
        tmp_ev = b""
    return (
        dev_ev
        + tmp_ev
        + mrk_ev
        + _len_ascii("PArrangeSetup")
        + struct.pack(">HQ", setup_version, len(pa_full))
        + pa_full
    )


def _build_devices_arch() -> bytes:
    main_pan = struct.pack("<ffIII", 0.5, 0.5, 4, 2, 0)
    send_pan = struct.pack("<ffIII", 0.5, 0.5, 1, 2, 0)
    return (
        serialize_record(
            CprRecord(
                "Name", REC_TYPE_CONTAINER, (CprRecord("String", REC_TYPE_STRING, "Stereo Out"),), REC_SUBTYPE_OBJECT
            )
        )
        + serialize_record(
            CprRecord(
                "Panner",
                REC_TYPE_CONTAINER,
                (CprRecord("audioComponent", REC_TYPE_CONTAINER, main_pan, REC_SUBTYPE_BLOB),),
                REC_SUBTYPE_OBJECT,
            )
        )
        + serialize_record(
            CprRecord(
                "SendPanner",
                REC_TYPE_CONTAINER,
                (CprRecord("audioComponent", REC_TYPE_CONTAINER, send_pan, REC_SUBTYPE_BLOB),),
                REC_SUBTYPE_OBJECT,
            )
        )
    )


def _build_metadata_arch(*, trailing: bytes = b"") -> bytes:
    def _attr(attr_id: str, val_name: str, val_type: int, val: object, enc: str = "bom") -> CprRecord:
        val_rec = (
            CprRecord(val_name, val_type, val, string_encoding=enc)
            if val_type == REC_TYPE_STRING
            else CprRecord(val_name, val_type, val)
        )  # type: ignore[arg-type]
        return CprRecord(
            "",
            REC_TYPE_CONTAINER,
            (CprRecord("ID", REC_TYPE_STRING, attr_id, string_encoding="plain_nul"), val_rec),
            REC_SUBTYPE_INSTANCE,
            class_name="StMedia::PStringIDMediaAttribute",
            uid=1,
        )

    sig = CprRecord(
        "Object",
        REC_TYPE_CONTAINER,
        (CprRecord("Numerator", REC_TYPE_INT64, 4), CprRecord("Denominator", REC_TYPE_INT64, 4)),
        REC_SUBTYPE_INSTANCE,
        class_name="CmRational",
        uid=2,
    )
    pattr = CprRecord(
        "PAttr",
        REC_TYPE_CONTAINER,
        (
            _attr("AudioSampleRate", "Float", REC_TYPE_FLOAT64, 48000.0),
            _attr("AudioSampleSize", "Long", REC_TYPE_INT64, 24),
            _attr("MediaAuthor", "String", REC_TYPE_STRING, "", "empty"),
            _attr("MediaType", "String", REC_TYPE_STRING, "Prj", "bom"),
            _attr("MusicalTempo", "Float", REC_TYPE_FLOAT64, 120.0),
            CprRecord(
                "",
                REC_TYPE_CONTAINER,
                (CprRecord("ID", REC_TYPE_STRING, "MusicalSignature", string_encoding="plain_nul"), sig),
                REC_SUBTYPE_INSTANCE,
                class_name="StMedia::PStringIDMediaAttribute",
                uid=3,
            ),
        ),
        REC_SUBTYPE_INSTANCE_ARRAY,
    )
    meta_body = struct.pack(">I", 1) + serialize_record(pattr)
    return _len_ascii("StMedia::PAttributes") + struct.pack(">HQ", 0, len(meta_body)) + meta_body + trailing


def _build_synthetic_cubase16_cpr(
    *,
    version_str: str = "Version 16.0.5",
    setup_version: int = 9,
    fourcc: bytes = b"WAVE",
    fmt_tag: bytes = b"int24\x00\x00\x00",
    tempo_events: int = 1,
    meta_trailing: bytes = b"",
) -> bytes:
    return rebuild_rif2_container(
        [
            ("ROOT", _len_ascii("Version", nul=False) + _len_ascii("PAppVersion", nul=False)),
            ("ARCH", _build_version_arch(version_str)),
            ("ROOT", _len_ascii("Arrangement1", nul=False) + _len_ascii("PArrangement", nul=False)),
            (
                "ARCH",
                _build_arrangement_arch(
                    setup_version=setup_version, fourcc=fourcc, fmt_tag=fmt_tag, tempo_events=tempo_events
                ),
            ),
            ("ROOT", _len_ascii("Devices", nul=False) + _len_ascii("FAttributes", nul=False)),
            ("ARCH", _build_devices_arch()),
            ("ROOT", _len_ascii("Metadata", nul=False) + _len_ascii("StMedia::PAttributes", nul=False)),
            ("ARCH", _build_metadata_arch(trailing=meta_trailing)),
        ]
    )


def test_cubase16_container_version_settings_and_patcher_round_trip() -> None:
    raw = _build_synthetic_cubase16_cpr(meta_trailing=b"TAIL")
    chk = verify_cpr_container(raw)
    assert chk.ok is True and chk.section_count == 8 and chk.actual_payload_size == chk.declared_size

    sess = CprSession.from_bytes(raw)
    assert sess.info.app_version == "Cubase 16.0.5"
    assert sess.header.app_version_info is not None and sess.header.app_version_info.build_number == 400
    assert sess.info.sample_rate == 48000 and sess.info.bit_depth == 24
    assert sess.info.pan_law == "Equal Power" and sess.info.frame_rate == "30 fps"
    assert sess.info.time_signature == (4, 4) and sess.info.bpm == 120.0

    patched = patch_session_settings(
        raw,
        sample_rate=44100.0,
        bit_depth=32,
        pan_law_code=1,
        frame_rate_code=3,
        project_start_sec=3600.0,
        tempo_bpm=132.5,
    )
    assert len(patched) == len(raw) and patched.endswith(b"TAIL") and verify_cpr_container(patched).ok is True
    sess2 = CprSession.from_bytes(patched)
    assert sess2.info.sample_rate == 44100 and sess2.info.bit_depth == 32 and sess2.settings.sample_format == "int32"
    assert sess2.info.pan_law == "-6 dB" and sess2.info.frame_rate == "25 fps"
    assert sess2.info.project_start_sec == 3600.0 and sess2.info.bpm == 132.5
    # Verify both MDeviceTrackEvent and MMarkerTrackEvent ticks updated
    for tag in (b"MDeviceTrackEvent\x00", b"MMarkerTrackEvent\x00"):
        off = patched.find(tag) + 38
        assert struct.unpack_from(">d", patched, off)[0] == pytest.approx(635999.991, abs=1e-3)
    # Main Panner updated to 0 (-6 dB); SendPanner untouched (1)
    ac_main = patched.find(b"audioComponent\x00\x00\x02\x00\x07\x00\x00\x00\x14")
    ac_send = patched.find(b"audioComponent\x00\x00\x02\x00\x07\x00\x00\x00\x14", ac_main + 1)
    assert struct.unpack_from("<I", patched, ac_main + 31)[0] == 0
    assert struct.unpack_from("<I", patched, ac_send + 31)[0] == 1

    grown = replace_section_payload(
        raw, 1, raw[sess.header.sections[1].payload_offset : sess.header.sections[1].end_offset] + b"\x00\x00\x00\x00"
    )
    assert len(grown) == len(raw) + 4 and verify_cpr_container(grown).ok is True


def test_patcher_and_container_reject_truncation_bad_formats_bools_and_legacy() -> None:
    raw = _build_synthetic_cubase16_cpr()
    # Trailing unknown chunk must NEVER be silently dropped by replace_section_payload or patch_session_settings
    with_trailing = raw + b"XXXX" + struct.pack(">Q", 4) + b"1234"
    with pytest.raises(CprCorruptFileError):
        replace_section_payload(with_trailing, 1, b"abc")
    with pytest.raises(CprCorruptFileError):
        patch_session_settings(with_trailing, sample_rate=44100.0)

    # Non-5-byte format tag (float32), non-WAVE 4CC, wrong PArrangeSetup version, and multi-event tempo map
    with pytest.raises(CprValidationError):
        patch_session_settings(_build_synthetic_cubase16_cpr(fmt_tag=b"float32\x00"), bit_depth=24)
    with pytest.raises(CprValidationError):
        patch_session_settings(_build_synthetic_cubase16_cpr(fourcc=b"AIFF"), bit_depth=24)
    with pytest.raises(CprUnsupportedVersionError):
        patch_session_settings(_build_synthetic_cubase16_cpr(setup_version=8), sample_rate=44100.0)
    with pytest.raises(CprValidationError):
        patch_session_settings(_build_synthetic_cubase16_cpr(tempo_events=2), tempo_bpm=130.0)
    with pytest.raises(CprCorruptFileError):
        patch_session_settings(_build_synthetic_cubase16_cpr(tempo_events=0), tempo_bpm=130.0)
    with pytest.raises(CprUnsupportedVersionError):
        patch_session_settings(_build_synthetic_cubase16_cpr(version_str="Version 10.5.0"), sample_rate=44100.0)

    # Reject bools, overflows, and read-only constant mutation
    for bad_kwargs in (
        {"pan_law_code": True},
        {"frame_rate_code": True},
        {"frame_rate_code": 2**40},
        {"sample_rate": 1e300},
        {"tempo_bpm": 1e40},
        {"tempo_bpm": 1e-40},
    ):
        with pytest.raises(CprValidationError):
            patch_session_settings(raw, **bad_kwargs)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PAN_LAW_LABELS[99] = "bad"  # type: ignore[index]
    with pytest.raises(CprValidationError):
        rebuild_rif2_container([], form_tag="NÜND")
    # 32-bit RIFF bad declared_size fails verify_cpr_container
    riff_bad = b"RIFF" + struct.pack(">I", 999) + b"NUND" + b"ROOT" + struct.pack(">I", 4) + b"abcd"
    assert verify_cpr_container(riff_bad).ok is False
