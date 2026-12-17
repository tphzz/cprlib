"""Unit tests for VST3 insert slot parsing, state decoders, Slot A Trim inspection, and patchers."""

from __future__ import annotations

import json
import math
import struct
import zlib

import pytest

from cprlib import (
    CprCorruptFileError,
    CprInsert,
    CprNotFoundError,
    CprRecord,
    CprSession,
    CprUnsupportedVersionError,
    CprValidationError,
    decode_insert_state,
    diff_cpr_records,
    diff_cpr_sessions,
    insert_state_hash,
    patch_insert_active,
    patch_insert_folder_bypass,
    patch_insert_param,
    register_plugin_decoder,
    unregister_plugin_decoder,
    verify_cpr_container,
)
from cprlib.constants import (
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
    VST3_UID_MIX6TO2,
    VST3_UID_STUDIO_EQ,
    VST3_UID_TRACKCONTROL,
)
from cprlib.lowlevel import (
    classify_vst3_state_blob,
    decode_steinberg_param_table,
    decode_trackcontrol_vst3_state,
    decode_vstw_bank_header,
    encode_trackcontrol_vst3_state,
    inspect_slot_a_trim_from_blob,
    patch_steinberg_param_table_bytes,
    rebuild_rif2_container,
    serialize_record_sequence,
    trackcontrol_db_to_norm,
    trackcontrol_norm_to_db,
)


def _root_payload(name: str, cls_name: str) -> bytes:
    nb = name.encode("ascii")
    cb = cls_name.encode("ascii")
    return struct.pack(">I", len(nb)) + nb + struct.pack(">I", len(cb)) + cb


def _make_studio_eq_blob(
    *,
    output_db: float = 0.0,
    bypass: bool = False,
    band2_gain_db: float = 0.0,
) -> bytes:
    entries = [
        ("on1l", 0, 1.0),
        ("gainlfl", 2, 0.0),
        ("on2l", 4, 1.0),
        ("gainp1l", 6, band2_gain_db),
        ("on3l", 8, 1.0),
        ("gainp2l", 10, 0.0),
        ("on4l", 12, 1.0),
        ("gainhfl", 14, 0.0),
        ("outputl", 16, output_db),
        ("bypass", 41, 1.0 if bypass else 0.0),
    ]
    out = bytearray(struct.pack("<I", 0x00000F30))
    for name, pid, val in entries:
        out.extend(name.encode("ascii").ljust(128, b"\x00"))
        out.extend(struct.pack("<Id", pid, val))
    return bytes(out)


def _make_vstw_fxck_blob(fx_id: bytes, params: tuple[float, ...]) -> bytes:
    fxp_body = (
        struct.pack(">4sI4sII", b"FxCk", 1, fx_id, 1, len(params))
        + (b"\x00" * 28)
        + struct.pack(f">{len(params)}f", *params)
    )
    fxp = b"CcnK" + struct.pack(">I", len(fxp_body)) + fxp_body
    fxb_body = struct.pack(">4sI4sII", b"FxBk", 2, fx_id, 1, 1) + (b"\x00" * 128) + fxp
    fxb = b"CcnK" + struct.pack(">I", len(fxb_body)) + fxb_body
    return b"VstW" + struct.pack(">III", 8, 1, 0) + fxb


def _make_plugin_slot(
    *,
    plugin_name: str,
    plugin_uid: str,
    audio_component: bytes,
    active: bool = True,
    bypass_tag: int = 4201,
    edit_controller: bytes = b"",
) -> tuple[CprRecord, ...]:
    plugin_kids = (
        CprRecord(
            "Plugin UID", REC_TYPE_CONTAINER, (CprRecord("GUID", REC_TYPE_STRING, plugin_uid),), REC_SUBTYPE_OBJECT
        ),
        CprRecord("Plugin Name", REC_TYPE_STRING, plugin_name),
        CprRecord("Audio Input Count", REC_TYPE_INT64, 1),
        CprRecord("Audio Output Count", REC_TYPE_INT64, 1),
        CprRecord("audioComponent", REC_TYPE_CONTAINER, audio_component, REC_SUBTYPE_BLOB),
        CprRecord("editController", REC_TYPE_CONTAINER, edit_controller, REC_SUBTYPE_BLOB),
        CprRecord("Active", REC_TYPE_INT64, 1 if active else 0),
        CprRecord("IDString", REC_TYPE_STRING, f"{plugin_uid}-0"),
        CprRecord("Bay Program", REC_TYPE_STRING, ""),
        CprRecord("BypassTag", REC_TYPE_INT64, bypass_tag),
    )
    return (
        CprRecord("RuntimeID", REC_TYPE_INT64, 100),
        CprRecord("Plugin isA", REC_TYPE_STRING, "VstCtrlInternalEffect"),
        CprRecord("Plugin", REC_TYPE_CONTAINER, plugin_kids, REC_SUBTYPE_OBJECT),
        CprRecord("State", REC_TYPE_INT64, 1),
    )


def _make_channel_with_inserts(
    name: str,
    ch_type: int,
    slots: dict[int, tuple[CprRecord, ...]],
    *,
    folder_bypass: bool = False,
    sep_pos: int = 14,
    total_slots: int = 16,
) -> bytes:
    slot_groups: list[tuple[CprRecord, ...]] = []
    for idx in range(total_slots):
        if idx in slots:
            slot_groups.append(slots[idx])
        else:
            slot_groups.append((CprRecord("RuntimeID", REC_TYPE_INT64, idx + 1), CprRecord("State", REC_TYPE_INT64, 0)))
    recs = (
        CprRecord("Name", REC_TYPE_CONTAINER, (CprRecord("String", REC_TYPE_STRING, name),), REC_SUBTYPE_OBJECT),
        CprRecord("Type", REC_TYPE_INT64, ch_type),
        CprRecord(
            "InsertFolder",
            REC_TYPE_CONTAINER,
            (
                CprRecord("Bypass", REC_TYPE_INT64, 1 if folder_bypass else 0),
                CprRecord("SeparationPosition", REC_TYPE_INT64, sep_pos),
                CprRecord("Slot", REC_TYPE_CONTAINER, tuple(slot_groups), REC_SUBTYPE_RECORD_ARRAY),
            ),
            REC_SUBTYPE_OBJECT,
        ),
    )
    return serialize_record_sequence(recs)


def _build_project(channel_blobs: list[bytes]) -> bytes:
    arr = b"\x00\x00" + b"\x00\x00".join(channel_blobs)
    return rebuild_rif2_container([("ROOT", _root_payload("Arrangement1", "PArrangement")), ("ARCH", arr)])


def test_vst3_insert_parsing_bypass_power_pre_post_and_state_decoders() -> None:
    """Verify VST3 insert parsing, pre/post divider, Bypass/Active, Slot A Trim, and custom decoders."""
    eq_blob = _make_studio_eq_blob(output_db=-6.0, bypass=False)
    mix_blob = _make_vstw_fxck_blob(b"Mi62", (1.0, 0.5, 0.0, 1.0))
    tc_clean = encode_trackcontrol_vst3_state(-6.0)
    tc_dirty_js = {
        "presets": [
            {"parameters": {"kOpGain": trackcontrol_db_to_norm(-3.0), "kHPFOn": 1.0, "kBypass": 1.0}, "name": "-"}
        ]
    }
    tc_dirty = b"ZIP " + zlib.compress(json.dumps(tc_dirty_js).encode("utf-8") + b"\x00")
    eq_dirty = _make_studio_eq_blob(output_db=-2.0, band2_gain_db=3.5)

    data = _build_project(
        [
            _make_channel_with_inserts(
                "GRP_DRMS",
                2,
                {
                    0: _make_plugin_slot(
                        plugin_name="StudioEQ", plugin_uid=VST3_UID_STUDIO_EQ, audio_component=eq_blob
                    ),
                    14: _make_plugin_slot(plugin_name="Mix6To2", plugin_uid=VST3_UID_MIX6TO2, audio_component=mix_blob),
                },
            ),
            _make_channel_with_inserts(
                "TRK_CLEAN",
                1,
                {
                    0: _make_plugin_slot(
                        plugin_name="TrackControl", plugin_uid=VST3_UID_TRACKCONTROL, audio_component=tc_clean
                    )
                },
            ),
            _make_channel_with_inserts(
                "TRK_DIRTY_TC",
                1,
                {
                    0: _make_plugin_slot(
                        plugin_name="TrackControl", plugin_uid=VST3_UID_TRACKCONTROL, audio_component=tc_dirty
                    )
                },
            ),
            _make_channel_with_inserts(
                "TRK_DIRTY_EQ",
                1,
                {0: _make_plugin_slot(plugin_name="StudioEQ", plugin_uid=VST3_UID_STUDIO_EQ, audio_component=eq_dirty)},
                folder_bypass=True,
            ),
        ]
    )
    session = CprSession.from_bytes(data)

    grp = session.channel("GRP_DRMS")
    assert len(grp.inserts) == 2
    assert grp.inserts[0].slot_index == 0 and grp.inserts[0].post_fader is False
    assert grp.inserts[0].state_format == "steinberg_param_table"
    assert grp.inserts[0].state_sha256 == insert_state_hash(eq_blob)
    assert grp.inserts[1].slot_index == 14 and grp.inserts[1].post_fader is True
    assert grp.inserts[1].state_format == "vstw_bank"

    t_grp = session.inspect_slot_a_trim("GRP_DRMS")
    assert t_grp is not None and t_grp.plugin_id == "studioeq" and t_grp.gain_db == -6.0 and t_grp.is_clean_trim is True
    t_clean = session.inspect_slot_a_trim("TRK_CLEAN")
    assert (
        t_clean is not None
        and t_clean.plugin_id == "trackcontrol"
        and t_clean.gain_db == -6.0
        and t_clean.is_clean_trim is True
    )
    t_dirty_tc = session.inspect_slot_a_trim("TRK_DIRTY_TC")
    assert (
        t_dirty_tc is not None
        and t_dirty_tc.gain_db == -3.0
        and t_dirty_tc.bypassed is True
        and t_dirty_tc.is_clean_trim is False
    )
    t_dirty_eq = session.inspect_slot_a_trim("TRK_DIRTY_EQ")
    assert t_dirty_eq is not None and t_dirty_eq.bypassed is True and t_dirty_eq.is_clean_trim is False

    dec_mix = decode_insert_state(grp.inserts[1], session.insert_state_blob("GRP_DRMS", 14))
    assert dec_mix["fx_id"] == "Mi62" and dec_mix["num_params"] == 4 and dec_mix["params"] == (1.0, 0.5, 0.0, 1.0)

    register_plugin_decoder(VST3_UID_MIX6TO2, lambda _ins, b: {"custom": len(b)})
    try:
        assert decode_insert_state(grp.inserts[1], mix_blob) == {"custom": len(mix_blob)}
    finally:
        unregister_plugin_decoder(VST3_UID_MIX6TO2)


def test_in_place_insert_patchers_and_trackcontrol_codec_round_trip() -> None:
    """Verify in-place Active, InsertFolder/Bypass, Steinberg param patching, and TrackControl encoding."""
    orig = _build_project(
        [
            _make_channel_with_inserts(
                "GRP_DRMS",
                2,
                {
                    0: _make_plugin_slot(
                        plugin_name="StudioEQ", plugin_uid=VST3_UID_STUDIO_EQ, audio_component=_make_studio_eq_blob()
                    )
                },
            )
        ]
    )
    p1 = patch_insert_active(orig, "GRP_DRMS", 0, False)
    p2 = patch_insert_folder_bypass(p1, "GRP_DRMS", True)
    p3 = patch_insert_param(p2, "GRP_DRMS", 0, "outputl", -3.5)
    p4 = patch_insert_param(p3, "GRP_DRMS", 0, "bypass", 1.0)

    assert len(p4) == len(orig)
    assert verify_cpr_container(p4, allow_legacy=False).ok
    s_orig = CprSession.from_bytes(orig)
    s_new = CprSession.from_bytes(p4)
    ins = s_new.channel("GRP_DRMS").inserts[0]
    assert ins.active is False and ins.bypassed is True
    assert s_new.channel("GRP_DRMS").inserts_bypassed is True
    trim = s_new.inspect_slot_a_trim("GRP_DRMS")
    assert trim is not None and trim.gain_db == -3.5 and trim.bypassed is True

    sdiff = diff_cpr_sessions(s_orig, s_new, include_records=True)
    assert "inserts" in sdiff.channel_changes["GRP_DRMS"]
    assert "inserts_bypassed" in sdiff.channel_changes["GRP_DRMS"]
    paths = {d.path for d in diff_cpr_records(orig, p4)}
    assert "InsertFolder/Bypass" in paths
    assert "InsertFolder/Slot[0]/Plugin/Active" in paths
    assert "InsertFolder/Slot[0]/Plugin/audioComponent" in paths

    # TrackControl codec round-trips cleanly without mutating base_state
    base_state = {"presets": [{"parameters": "default", "name": "-"}], "ab": [{"parameters": "default"}], "v102": True}
    for db in (0.0, -6.0, -12.5, -200.0, 18.0):
        enc = encode_trackcontrol_vst3_state(db, base_state=base_state)
        dec = decode_trackcontrol_vst3_state(enc)
        assert dec is not None and dec["gain_db"] == db and dec["is_clean_trim"] is True
    assert base_state["presets"][0]["parameters"] == "default"
    assert trackcontrol_norm_to_db(trackcontrol_db_to_norm(-6.0)) == -6.0


def test_vst3_insert_patchers_and_decoders_validation_and_safety() -> None:
    """Reject bad inputs, empty/missing slots, non-140B tables, corrupt zlib/JSON, and legacy containers."""
    mix_blob = _make_vstw_fxck_blob(b"Mi62", (1.0,))
    proj = _build_project(
        [
            _make_channel_with_inserts(
                "GRP_DRMS",
                2,
                {0: _make_plugin_slot(plugin_name="Mix6To2", plugin_uid=VST3_UID_MIX6TO2, audio_component=mix_blob)},
            )
        ]
    )
    sess = CprSession.from_bytes(proj)
    assert sess.inspect_slot_a_trim("GRP_DRMS") is None
    with pytest.raises(CprValidationError, match="component"):
        sess.insert_state_blob("GRP_DRMS", 0, component="invalid")
    with pytest.raises(CprNotFoundError):
        sess.insert_state_blob("GRP_DRMS", 1)

    with pytest.raises(CprValidationError, match="bool"):
        patch_insert_active(proj, "GRP_DRMS", 0, 1)  # type: ignore[arg-type]
    with pytest.raises(CprValidationError, match="slot_index"):
        patch_insert_active(proj, "GRP_DRMS", True, False)  # type: ignore[arg-type]
    with pytest.raises(CprNotFoundError, match="empty"):
        patch_insert_active(proj, "GRP_DRMS", 1, False)
    with pytest.raises(CprNotFoundError, match="out of range"):
        patch_insert_active(proj, "GRP_DRMS", 99, False)
    with pytest.raises(CprValidationError, match="bool"):
        patch_insert_folder_bypass(proj, "GRP_DRMS", 0)  # type: ignore[arg-type]
    with pytest.raises(CprCorruptFileError, match="Unsupported or corrupt Steinberg"):
        patch_insert_param(proj, "GRP_DRMS", 0, "outputl", -6.0)
    with pytest.raises(CprCorruptFileError, match="does not contain"):
        patch_steinberg_param_table_bytes(_make_studio_eq_blob(), "missing_param", 1.0)
    with pytest.raises(CprValidationError, match="within"):
        encode_trackcontrol_vst3_state(25.0)
    with pytest.raises(CprValidationError, match="finite"):
        encode_trackcontrol_vst3_state(math.nan)
    with pytest.raises(ValueError, match="non-empty"):
        register_plugin_decoder("   ", lambda _i, _b: None)

    assert classify_vst3_state_blob(b"") == "empty"
    assert decode_steinberg_param_table(b"\x00" * 10) is None
    assert decode_trackcontrol_vst3_state(b"ZIP " + b"not-zlib") is None
    assert decode_trackcontrol_vst3_state(b"ZIP " + zlib.compress(b"{}") + b"GARBAGE") is None
    assert decode_vstw_bank_header(b"VstW" + b"\x00" * 20) is None
    assert decode_insert_state(CprInsert(0, "Unknown"), b"\x01\x02\x03") == {"format": "unknown", "size": 3}

    legacy = b"RIFF" + struct.pack(">I", 4) + b"NUND"
    with pytest.raises(CprUnsupportedVersionError):
        patch_insert_active(legacy, "GRP_DRMS", 0, False)


def test_vst3_security_recursion_json_constants_vstw_and_studio_eq_filters() -> None:
    """Guard against JSON recursion DoS, NaN/Inf, out-of-range kOpGain, FBCh decoys, and StudioEQ cuts."""
    # Deep JSON recursion must return None cleanly instead of raising RecursionError
    deep_json = b"ZIP " + zlib.compress((b"[" * 5000) + (b"]" * 5000))
    assert decode_trackcontrol_vst3_state(deep_json) is None
    assert classify_vst3_state_blob(deep_json) == "unknown"

    # Non-RFC-8259 constants and out-of-range kOpGain must be rejected
    inf_json = b"ZIP " + zlib.compress(b'{"presets":[{"parameters":{"kOpGain":0.5,"kBypass":Infinity}}]}\x00')
    assert decode_trackcontrol_vst3_state(inf_json) is None
    oob_json = b"ZIP " + zlib.compress(b'{"presets":[{"parameters":{"kOpGain":5.0}}]}\x00')
    assert decode_trackcontrol_vst3_state(oob_json) is None

    # encode_trackcontrol_vst3_state rejects non-dict base_state and NaN inside base_state
    with pytest.raises(CprValidationError, match="dict"):
        encode_trackcontrol_vst3_state(0.0, base_state=["bad"])  # type: ignore[arg-type]
    with pytest.raises(CprValidationError, match="JSON"):
        encode_trackcontrol_vst3_state(0.0, base_state={"bad": math.nan})

    # StudioEQ Low Cut / High Cut / AutoGain must mark is_clean_trim=False
    from cprlib import CprChannel

    ch = CprChannel(0, "GRP_DRMS")
    ins = CprInsert(0, "StudioEQ", plugin_uid=VST3_UID_STUDIO_EQ.lower())
    for extra_name, extra_val in (("lftype", 1.0), ("hftype", 1.0), ("autogain", 1.0)):
        blob = (
            _make_studio_eq_blob(output_db=-6.0)
            + extra_name.encode("ascii").ljust(128, b"\x00")
            + struct.pack("<Id", 99, extra_val)
        )
        info = inspect_slot_a_trim_from_blob(ch, ins, blob)
        assert info is not None and info.gain_db == -6.0 and info.is_clean_trim is False

    # VstW FBCh with embedded decoy 'CcnK' must NOT misparse FxCk params; NaN FxCk rejected
    fbch_body = struct.pack(">4sI4sII", b"FBCh", 2, b"vee3", 1, 1) + (b"\x00" * 128) + b"CcnK" + b"\x00" * 60
    fbch = b"VstW" + struct.pack(">III", 8, 1, 0) + b"CcnK" + struct.pack(">I", len(fbch_body)) + fbch_body
    dec_fbch = decode_vstw_bank_header(fbch)
    assert dec_fbch is not None and dec_fbch["bank_type"] == "FBCh" and "program_type" not in dec_fbch
    assert decode_vstw_bank_header(_make_vstw_fxck_blob(b"Mi62", (math.nan,))) is None

    # Duplicate Steinberg parameter names rejected; control chars/NUL in param_name -> CprValidationError
    dup_entry = b"outputl".ljust(128, b"\x00") + struct.pack("<Id", 16, 0.0)
    dup_tbl = struct.pack("<I", 0x00000F30) + dup_entry + dup_entry
    assert decode_steinberg_param_table(dup_tbl) is None
    with pytest.raises(CprCorruptFileError):
        patch_steinberg_param_table_bytes(dup_tbl, "outputl", -6.0)
    with pytest.raises(CprValidationError):
        patch_steinberg_param_table_bytes(_make_studio_eq_blob(), "outputl\x00", -6.0)


def test_insert_inspection_and_patching_duplicate_channel_ambiguity() -> None:
    """Reject ambiguous duplicate channel names across insert_state_blob, inspect_slot_a_trim, and patchers."""
    tc_a = encode_trackcontrol_vst3_state(-3.0)
    tc_b = encode_trackcontrol_vst3_state(-9.0)
    dup_proj = _build_project(
        [
            _make_channel_with_inserts(
                "DUP",
                1,
                {
                    0: _make_plugin_slot(
                        plugin_name="TrackControl", plugin_uid=VST3_UID_TRACKCONTROL, audio_component=tc_a
                    )
                },
            ),
            _make_channel_with_inserts(
                "DUP",
                1,
                {
                    0: _make_plugin_slot(
                        plugin_name="TrackControl", plugin_uid=VST3_UID_TRACKCONTROL, audio_component=tc_b
                    )
                },
            ),
        ]
    )
    sess = CprSession.from_bytes(dup_proj)
    with pytest.raises(CprValidationError, match="Ambiguous"):
        sess.inspect_slot_a_trim("DUP")
    with pytest.raises(CprValidationError, match="Ambiguous"):
        sess.insert_state_blob("DUP", 0)
    with pytest.raises(CprValidationError, match="Ambiguous"):
        patch_insert_active(dup_proj, "DUP", 0, False)
    with pytest.raises(CprValidationError, match="non-empty"):
        sess.inspect_slot_a_trim("   ")
    with pytest.raises(CprValidationError, match="non-empty"):
        sess.inspect_slot_a_trim(123, channel_index=0)  # type: ignore[arg-type]

    t0 = sess.inspect_slot_a_trim(" DUP ", channel_index=0)
    t1 = sess.inspect_slot_a_trim("DUP", channel_index=1)
    assert t0 is not None and t0.gain_db == -3.0
    assert t1 is not None and t1.gain_db == -9.0
    assert sess.insert_state_blob("DUP", 0, channel_index=1) == tc_b
    patched = patch_insert_active(dup_proj, "DUP", 0, False, channel_index=1)
    s_new = CprSession.from_bytes(patched)
    assert s_new.channels[0].inserts[0].active is True
    assert s_new.channels[1].inserts[0].active is False
