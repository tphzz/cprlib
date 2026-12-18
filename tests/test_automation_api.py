"""Comprehensive unit tests for the ``cprlib`` Track Automation API."""

from __future__ import annotations

import json
import math

import pytest

from cprlib import (
    CprAutomationLane,
    CprAutomationLaneSpec,
    CprAutomationPoint,
    CprAutomationTarget,
    CprCurveBezier,
    CprNotFoundError,
    CprRecord,
    CprSession,
    CprSessionBuilder,
    CprSessionSpec,
    CprValidationError,
    CprVolumeCurveBezier,
    clear_automation_lane,
    decode_automation_value,
    diff_cpr_sessions,
    encode_automation_value,
    find_automation_lane,
    patch_automation,
    patch_automation_state,
    patch_project_paths,
    verify_cpr_container,
)
from cprlib.constants import (
    AUTO_FLAG_BIPOLAR,
    AUTO_FLAG_VISIBLE,
    AUTO_TAG_CHANNEL_EQ_BAND4_GAIN,
    AUTO_TAG_CHANNEL_EQ_BAND4_ON,
    AUTO_TAG_STUDIO_EQ_BYPASS,
    AUTO_TAG_STUDIO_EQ_OUTPUT,
    CHANNEL_ANCHOR,
    CPR_AUTOMATION_VOLUME_MAX_DB,
    CPR_PRE_GAIN_AUTO_MAX_DB,
    REC_SUBTYPE_INT64_ARRAY,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
    VST3_UID_CHANNEL_EQ,
    VST3_UID_STUDIO_EQ,
)
from cprlib.lowlevel import (
    ArchRelocationOp,
    collect_all_archive_refs,
    collect_archive_objects,
    encode_arch_inline_chain,
    find_arch_section,
    locate_track_id_map,
    parse_cpr_container,
    parse_record,
    replace_section_payload,
    serialize_record,
    splice_arrangement_bytes,
    write_placeholder_wav,
)
import cprlib.patches as cpr_patches


def _make_base_session_bytes() -> bytes:
    b = CprSessionBuilder(sample_rate=48000.0, bpm=120.0)
    b.add_group_channel("GRP_01")
    b.add_fx_channel("FX_VERB")
    b.add_fx_channel("FX_DLY")
    b.add_vca_fader("VCA_01")
    trk = b.add_audio_track("TRK_01", channels=2, output_bus="GRP_01")
    trk.add_insert("StudioEQ", VST3_UID_STUDIO_EQ, slot_index=0)
    trk.add_send("FX_VERB", level_db=-6.0, slot_index=0)
    trk.add_send("FX_DLY", level_db=-12.0, slot_index=1)
    b.add_audio_track("TRK_02", channels=2)
    return b.build_bytes()


def test_automation_target_equality_hashing_and_validation() -> None:
    """Verify canonical CprAutomationTarget equality, hashing, raw normalization, and validation guards."""
    assert CprCurveBezier is CprVolumeCurveBezier
    assert cpr_patches.CprAutomationTarget is CprAutomationTarget
    assert cpr_patches.CprCurveBezier is CprCurveBezier
    assert cpr_patches.CprAutomationLaneSpec is CprAutomationLaneSpec

    vol = CprAutomationTarget.volume()
    assert vol == CprAutomationTarget("volume") and hash(vol) == hash(CprAutomationTarget("volume"))
    assert CprAutomationTarget.raw(0x04010000, device_path=None) == CprAutomationTarget.raw(0x04010000, device_path="")  # type: ignore[arg-type]
    assert CprAutomationTarget.raw(0x04010000).device_path == ""
    assert CprAutomationTarget.send_level(0) != CprAutomationTarget.send_level(1)
    assert CprAutomationTarget.insert_param(0, 4217).param_tag == 4217
    assert CprAutomationTarget.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_GAIN).param_tag == 4235

    with pytest.raises(CprValidationError):
        CprAutomationTarget("volume", param_id=0x04010000)
    with pytest.raises(CprValidationError):
        CprAutomationTarget("volume", device_path="Panner")
    with pytest.raises(CprValidationError):
        CprAutomationTarget.send_level(-1)
    with pytest.raises(CprValidationError):
        CprAutomationTarget.send_level(16)
    with pytest.raises(CprValidationError):
        CprAutomationTarget.send_on(True)  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        CprAutomationTarget.insert_param(0, 0x10000)
    with pytest.raises(CprValidationError):
        CprAutomationTarget.channel_eq_param(True)  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        CprAutomationTarget.raw(0x04010000, device_path="bad\x00path")
    with pytest.raises(CprValidationError):
        CprAutomationTarget.raw(0x04010000, device_path="non_ascii_\u00e9")
    with pytest.raises(CprValidationError):
        CprAutomationTarget.raw(0x100000000)


def test_automation_value_codec_round_trips_and_bounds() -> None:
    """Verify exact inverse encoding/decoding across volume, pan, pre-gain, boolean, value_range, and bounds."""
    vol_t = CprAutomationTarget.volume()
    assert encode_automation_value(vol_t, -math.inf) == 0.0
    assert decode_automation_value(vol_t, 0.0) == -math.inf
    for db in (-48.0, -18.0, -12.0, -6.0, -3.0, 0.0, 3.0, 6.0, CPR_AUTOMATION_VOLUME_MAX_DB):
        norm = encode_automation_value(vol_t, db)
        assert 0.0 <= norm <= 1.0
        dec = decode_automation_value(vol_t, norm)
        assert isinstance(dec, float) and abs(dec - db) < 0.005
    # Defensive decode for +12 dB fader ceiling projects (norm > 1.0)
    dec_12 = decode_automation_value(vol_t, 1.5)
    assert isinstance(dec_12, float) and dec_12 > 6.02

    pan_t = CprAutomationTarget.pan()
    for p in (-1.0, -0.5, 0.0, 0.25, 1.0):
        assert abs(float(decode_automation_value(pan_t, encode_automation_value(pan_t, p))) - p) < 1e-6

    pg_t = CprAutomationTarget.pre_gain()
    for db in (-CPR_PRE_GAIN_AUTO_MAX_DB, -6.0, 0.0, 6.0, CPR_PRE_GAIN_AUTO_MAX_DB):
        assert abs(float(decode_automation_value(pg_t, encode_automation_value(pg_t, db))) - db) < 1e-4

    mute_t = CprAutomationTarget.mute()
    assert encode_automation_value(mute_t, False) == 0.0 and decode_automation_value(mute_t, 0.0) is False
    assert encode_automation_value(mute_t, True) == 1.0 and decode_automation_value(mute_t, 1.0) is True

    eq_t = CprAutomationTarget.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_GAIN)
    eq_norm = encode_automation_value(eq_t, 6.0, value_range=(-24.0, 24.0))
    assert abs(eq_norm - 0.625) < 1e-6
    assert abs(float(decode_automation_value(eq_t, eq_norm, value_range=(-24.0, 24.0))) - 6.0) < 1e-6
    assert encode_automation_value(eq_t, True, discrete=True) == 1.0
    assert decode_automation_value(eq_t, 0.8, discrete=True) is True

    # Validation rejections
    with pytest.raises(CprValidationError):
        encode_automation_value(vol_t, 6.1)
    with pytest.raises(CprValidationError):
        encode_automation_value(vol_t, True)
    with pytest.raises(CprValidationError):
        encode_automation_value(mute_t, 1.0)
    with pytest.raises(CprValidationError):
        encode_automation_value(pan_t, 1.2)
    with pytest.raises(CprValidationError):
        encode_automation_value(pg_t, 50.0)
    with pytest.raises(CprValidationError):
        encode_automation_value(vol_t, 0.0, value_range=(-12.0, 12.0))
    with pytest.raises(CprValidationError):
        encode_automation_value(eq_t, 0.0, value_range=(10.0, 10.0))
    with pytest.raises(CprValidationError):
        encode_automation_value(eq_t, True, value_range=(-12.0, 12.0), discrete=True)


def test_automation_lane_spec_factories_validation_and_from_lane() -> None:
    """Verify CprAutomationLaneSpec constructors, edge-case guards, and from_lane state preservation."""
    bez = CprCurveBezier(0.5, 0.25, 1.0)
    # Negative pre-roll ticks and immediate 1-tick ramps (e.g. 1.4.4.119 -> 2.1.1.0) are permitted
    spec = CprAutomationLaneSpec.volume([(-48.0, -12.0), (1919.0, -6.0, bez), (1920.0, 0.0)])
    assert len(spec.points) == 3 and spec.points[0].position_ticks == -48.0 and spec.points[1].bezier == bez

    # Generic insert param with bipolar flag
    ip_spec = CprAutomationLaneSpec.insert_param(0, AUTO_TAG_STUDIO_EQ_OUTPUT, [(0, 0.5)], bipolar=True)
    assert ip_spec.bipolar is True and ip_spec.target == CprAutomationTarget.insert_param(0, AUTO_TAG_STUDIO_EQ_OUTPUT)

    # Validation failures (including duplicate same-timestamp conflicts)
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(1920.0, -6.0), (1920.0, 0.0)])
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.mute([(960.0, False), (960.0, True)])
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(1920.0, 0.0), (960.0, -6.0)])
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.mute([(0.0, True, bez)])  # type: ignore[list-item]
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0, CprCurveBezier(0.5, 0.5, 0.0))])
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0)], visible=False, height_px=90)
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec(CprAutomationTarget.pan(), (), bipolar=False)

    # from_lane visibility/height/target-override preservation rules
    vis_lane = CprAutomationLane(
        track_name="T",
        param_id=0x04010000,
        param_name="Volume",
        read_enabled=True,
        points=(CprAutomationPoint(0.0, 0.5, bez),),
        write_enabled=False,
        device_path="",
        target=CprAutomationTarget.volume(),
        visible=True,
        discrete=False,
        bipolar=False,
        height_px=120,
        flags=AUTO_FLAG_VISIBLE,
    )
    copied = CprAutomationLaneSpec.from_lane(vis_lane)
    assert copied.visible is True and copied.height_px == 120 and copied.read_enabled is True
    hidden = CprAutomationLaneSpec.from_lane(vis_lane, visible=False)
    assert hidden.visible is False and hidden.height_px is None
    # Copying continuous lane onto a discrete target strips incompatible bezier cleanly
    as_mute = CprAutomationLaneSpec.from_lane(vis_lane, target=CprAutomationTarget.mute())
    assert as_mute.target == CprAutomationTarget.mute() and as_mute.points[0].bezier is None

    dormant = CprAutomationLane(
        track_name="T",
        param_id=0x04010000,
        param_name="Volume",
        read_enabled=False,
        points=(),
        target=CprAutomationTarget.volume(),
        visible=False,
        height_px=0,
    )
    assert dormant.is_active is False
    re_shown = CprAutomationLaneSpec.from_lane(dormant, visible=True)
    assert re_shown.visible is True and re_shown.height_px is None


def test_patch_automation_zero_donor_multi_lane_curves_and_class_promotion() -> None:
    """Verify single-pass multi-lane patching across all sub-devices, curves, class promotion, and merging."""
    base = _make_base_session_bytes()
    bez = CprCurveBezier(0.5, 0.2, 1.0)
    lanes = [
        CprAutomationLaneSpec.volume([(0, -12.0, bez), (1920, 0.0), (3840, -6.0)]),
        CprAutomationLaneSpec.mute([(0, False), (3840, True)]),
        CprAutomationLaneSpec.pan([(0, -0.5), (1920, 0.5)]),
        CprAutomationLaneSpec.pre_gain([(0, -6.0), (1920, 6.0)]),
        CprAutomationLaneSpec.pre_low_cut_on([(0, False), (1920, True)]),
        CprAutomationLaneSpec.send_level(0, [(0, -math.inf), (1920, -6.0)]),
        CprAutomationLaneSpec.send_on(0, [(0, True), (3840, False)]),
        CprAutomationLaneSpec.send_level(1, [(0, -12.0), (1920, 0.0)]),
        CprAutomationLaneSpec.insert_bypass(0, [(0, False), (1920, True)]),
        CprAutomationLaneSpec.insert_param(0, AUTO_TAG_STUDIO_EQ_OUTPUT, [(0, 0.25), (1920, 0.75)]),
    ]
    patched = patch_automation(base, "TRK_01", lanes, expanded=True)
    assert verify_cpr_container(patched).ok

    sess = CprSession.from_bytes(patched, bpm=120.0, sample_rate=48000)
    trk = sess.track("TRK_01")
    assert trk.automation_expanded is True and trk.automation_read is True and trk.automation_write is False
    assert len(trk.automation_lanes) == len(lanes)

    vol = find_automation_lane(trk, CprAutomationTarget.volume())
    assert vol is not None and vol.is_active and vol.read_enabled is True and vol.visible is True
    assert vol.points[0].bezier == bez
    assert abs(float(decode_automation_value(vol.target or CprAutomationTarget.volume(), vol.points[0].value)) - (-12.0)) < 0.01

    pan = find_automation_lane(trk, CprAutomationTarget.pan())
    assert pan is not None and pan.bipolar is True and pan.discrete is False and pan.flags & AUTO_FLAG_BIPOLAR

    pg = find_automation_lane(trk, CprAutomationTarget.pre_gain())
    assert pg is not None and pg.bipolar is False and pg.device_path == "InputFilter"
    assert abs(float(decode_automation_value(CprAutomationTarget.pre_gain(), pg.points[1].value)) - 6.0) < 0.01

    s1_lvl = find_automation_lane(trk, CprAutomationTarget.send_level(0))
    s1_on = find_automation_lane(trk, CprAutomationTarget.send_on(0))
    s2_lvl = find_automation_lane(trk, CprAutomationTarget.send_level(1))
    assert s1_lvl is not None and s1_lvl.device_path == "Sends\\Slot"
    assert s1_on is not None and s1_on.device_path == "Sends\\Slot" and s1_on.discrete is True
    assert s2_lvl is not None and s2_lvl.device_path == "Sends\\Slot 2"

    ins_bp = find_automation_lane(trk, CprAutomationTarget.insert_bypass(0))
    ins_out = find_automation_lane(trk, CprAutomationTarget.insert_param(0, AUTO_TAG_STUDIO_EQ_OUTPUT))
    assert ins_bp is not None and ins_bp.discrete is True and ins_bp.param_id == (AUTO_TAG_STUDIO_EQ_BYPASS << 16)
    assert ins_out is not None and ins_out.device_path == ins_bp.device_path

    # Second pass updates only Pan without clobbering the other 9 lanes; also patch TRK_02 with only Pan -> root Read mirrored
    patched2 = patch_automation(patched, "TRK_01", CprAutomationLaneSpec.pan([(0, 0.0), (960, 1.0)]))
    patched3 = patch_automation(patched2, "TRK_02", CprAutomationLaneSpec.pan([(0, -1.0), (1920, 1.0)]), expanded=True)
    assert verify_cpr_container(patched3).ok
    sess3 = CprSession.from_bytes(patched3, bpm=120.0, sample_rate=48000)
    assert len(sess3.track("TRK_01").automation_lanes) == len(lanes)
    assert abs(float(decode_automation_value(CprAutomationTarget.pan(), find_automation_lane(sess3.track("TRK_01"), CprAutomationTarget.pan()).points[1].value)) - 1.0) < 1e-5  # type: ignore[union-attr]
    trk2 = sess3.track("TRK_02")
    assert trk2.automation_read is True and find_automation_lane(trk2, CprAutomationTarget.pan()) is not None


def test_patch_automation_group_fx_vca_master_and_duplicate_track_isolation() -> None:
    """Verify Group, FX, VCA, Stereo Out automation, VCA target guard, duplicate track names, and conflict checks."""
    b = CprSessionBuilder(sample_rate=48000.0, bpm=120.0)
    b.add_group_channel("GRP_01")
    b.add_fx_channel("FX_01")
    b.add_vca_fader("VCA_01")
    b.add_audio_track("Dup", channels=2).add_insert("StudioEQ", VST3_UID_STUDIO_EQ, slot_index=0)
    b.add_audio_track("Dup", channels=2)
    raw = b.build_bytes()

    raw = patch_automation(raw, "GRP_01", CprAutomationLaneSpec.volume([(0, -3.0), (1920, 0.0)]), expanded=True)
    raw = patch_automation(raw, "FX_01", CprAutomationLaneSpec.pan([(0, -0.5), (1920, 0.5)]))
    raw = patch_automation(
        raw,
        "VCA_01",
        [CprAutomationLaneSpec.volume([(0, 0.0), (1920, -6.0)]), CprAutomationLaneSpec.mute([(0, False), (1920, True)])],
    )
    raw = patch_automation(raw, "Stereo Out", CprAutomationLaneSpec.volume([(0, 0.0), (3840, -12.0)]))
    # Duplicate track disambiguation by track_index (first Dup has StudioEQ, second does not)
    sess0 = CprSession.from_bytes(raw)
    dup_indices = [i for i, t in enumerate(sess0.tracks) if t.name == "Dup"]
    assert len(dup_indices) == 2
    raw = patch_automation(
        raw, "Dup", CprAutomationLaneSpec.insert_bypass(0, [(0, False), (960, True)]), track_index=dup_indices[0]
    )
    raw = patch_automation(raw, "Dup", CprAutomationLaneSpec.pan([(0, 0.25)]), track_index=dup_indices[1])
    assert verify_cpr_container(raw).ok

    sess = CprSession.from_bytes(raw)
    assert find_automation_lane(sess.track("GRP_01"), CprAutomationTarget.volume()) is not None
    assert find_automation_lane(sess.track("FX_01"), CprAutomationTarget.pan()) is not None
    assert find_automation_lane(sess.track("VCA_01"), CprAutomationTarget.volume()) is not None
    assert find_automation_lane(sess.track("Stereo Out"), CprAutomationTarget.volume()) is not None
    assert find_automation_lane(sess.tracks[dup_indices[0]], CprAutomationTarget.insert_bypass(0)) is not None
    assert find_automation_lane(sess.tracks[dup_indices[1]], CprAutomationTarget.pan()) is not None

    # Validation guards
    with pytest.raises(CprValidationError):
        patch_automation(raw, "VCA_01", CprAutomationLaneSpec.pan([(0, 0.0)]))
    with pytest.raises(CprValidationError):
        patch_automation(raw, "Dup", CprAutomationLaneSpec.insert_bypass(0, [(0, True)]), track_index=dup_indices[1])
    with pytest.raises(CprValidationError):
        patch_automation(raw, "GRP_01", [], expanded=True)
    with pytest.raises(CprValidationError):
        patch_automation(
            raw,
            "GRP_01",
            [
                CprAutomationLaneSpec.volume([(0, 0.0)], read_enabled=True),
                CprAutomationLaneSpec.mute([(0, False)], read_enabled=False),
            ],
        )


def test_clear_automation_lane_idempotency_class_promotion_and_layout_prune() -> None:
    """Verify clear_automation_lane clears points, promotes shared inline classes safely, and stays idempotent."""
    base = _make_base_session_bytes()
    bez = CprCurveBezier(0.4, 0.6, 1.0)
    # TRK_01 owns the FIRST inline MParamEvent and MParamEventCurveRationalBezier in Arrangement1; TRK_02 uses classrefs
    data = patch_automation(base, "TRK_01", CprAutomationLaneSpec.volume([(0, -6.0, bez), (1920, 0.0)]), expanded=True)
    data = patch_automation(data, "TRK_02", CprAutomationLaneSpec.volume([(0, -3.0, bez), (1920, 0.0)]), expanded=True)

    # Clear TRK_01's volume lane: must promote MParamEvent & Bezier inline definitions onto TRK_02!
    cleared = clear_automation_lane(data, "TRK_01", CprAutomationTarget.volume())
    assert verify_cpr_container(cleared).ok
    sess = CprSession.from_bytes(cleared)
    t1_vol = find_automation_lane(sess.track("TRK_01"), CprAutomationTarget.volume())
    t2_vol = find_automation_lane(sess.track("TRK_02"), CprAutomationTarget.volume())
    assert t1_vol is not None and t1_vol.points == () and t1_vol.visible is False and t1_vol.is_active is False
    assert t2_vol is not None and len(t2_vol.points) == 2 and t2_vol.points[0].bezier == bez

    # Idempotent on already-cleared lane and absent lane; missing track raises CprNotFoundError
    assert clear_automation_lane(cleared, "TRK_01", CprAutomationTarget.volume()) == cleared
    assert clear_automation_lane(cleared, "TRK_01", CprAutomationTarget.pan()) == cleared
    with pytest.raises(CprNotFoundError):
        clear_automation_lane(cleared, "NO_SUCH_TRACK", CprAutomationTarget.volume())


def test_patch_automation_state_in_place_updates_and_validation() -> None:
    """Verify in-place byte-length-preserving R/W, expanded, visible, and height_px toggles plus guards."""
    base = _make_base_session_bytes()
    data = patch_automation(
        base,
        "TRK_01",
        [CprAutomationLaneSpec.volume([(0, -6.0)]), CprAutomationLaneSpec.pan([(0, 0.25)])],
        expanded=True,
    )

    # Track-wide R/W and expanded toggle (in-place -> identical byte length)
    s1 = patch_automation_state(data, "TRK_01", read_enabled=False, write_enabled=True, expanded=False)
    assert len(s1) == len(data) and verify_cpr_container(s1).ok
    t1 = CprSession.from_bytes(s1).track("TRK_01")
    assert t1.automation_expanded is False and t1.automation_read is False and t1.automation_write is True
    assert all((not ln.read_enabled and ln.write_enabled) for ln in t1.automation_lanes)

    # Single-lane visibility, height_px, and per-device Read override
    s2 = patch_automation_state(
        s1, "TRK_01", target=CprAutomationTarget.pan(), read_enabled=True, visible=False, height_px=0, expanded=True
    )
    assert len(s2) == len(s1) and verify_cpr_container(s2).ok
    t2 = CprSession.from_bytes(s2).track("TRK_01")
    pan_lane = find_automation_lane(t2, CprAutomationTarget.pan())
    vol_lane = find_automation_lane(t2, CprAutomationTarget.volume())
    assert pan_lane is not None and pan_lane.read_enabled is True and pan_lane.visible is False and pan_lane.height_px == 0
    assert vol_lane is not None and vol_lane.read_enabled is False
    assert t2.automation_expanded is True

    # Validation rejections
    with pytest.raises(CprValidationError):
        patch_automation_state(s2, "TRK_01")
    with pytest.raises(CprValidationError):
        patch_automation_state(s2, "TRK_01", visible=False)
    with pytest.raises(CprValidationError):
        patch_automation_state(s2, "TRK_01", target=CprAutomationTarget.pan(), visible=False, height_px=80)
    with pytest.raises(CprNotFoundError):
        patch_automation_state(s2, "TRK_01", target=CprAutomationTarget.pre_gain(), visible=False)


def test_editor_automation_fluent_chaining_and_rollback() -> None:
    """Verify CprSessionEditor automation methods, verbatim lane copy, and rollback on invalid op."""
    base = _make_base_session_bytes()
    sess = CprSession.from_bytes(base)
    edited_bytes = (
        sess.edit()
        .set_automation("TRK_01", [CprAutomationLaneSpec.volume([(0, -3.0), (1920, 0.0)]), CprAutomationLaneSpec.pan([(0, -0.5)])], expanded=True)
        .set_automation_state("TRK_01", target=CprAutomationTarget.pan(), visible=False)
        .clear_automation_lane("TRK_01", CprAutomationTarget.pan())
        .to_bytes()
    )
    edited = CprSession.from_bytes(edited_bytes)
    vol_src = find_automation_lane(edited.track("TRK_01"), CprAutomationTarget.volume())
    assert vol_src is not None and vol_src.is_active
    pan_src = find_automation_lane(edited.track("TRK_01"), CprAutomationTarget.pan())
    assert pan_src is not None and not pan_src.is_active

    # Verbatim lane copy to TRK_02
    copied_bytes = edited.edit().set_automation("TRK_02", CprAutomationLaneSpec.from_lane(vol_src)).to_bytes()
    copied = CprSession.from_bytes(copied_bytes)
    vol_dst = find_automation_lane(copied.track("TRK_02"), CprAutomationTarget.volume())
    assert vol_dst is not None and vol_dst.points == vol_src.points

    # Transactional rollback on error via context manager
    with pytest.raises(CprNotFoundError):
        with edited.edit() as ed:
            ed.set_automation("TRK_02", CprAutomationLaneSpec.volume([(0, -6.0)]))
            ed.clear_automation_lane("MISSING", CprAutomationTarget.volume())
    assert ed.to_bytes() == edited.raw_bytes and verify_cpr_container(ed.to_bytes()).ok


def test_builder_and_spec_json_automation_round_trip_and_synthesis() -> None:
    """Verify CprSessionBuilder synthesis, bit-exact JSON spec round-trip, value_norm, and session diffing."""
    bez = CprCurveBezier(0.5, 0.3, 1.0)
    b = CprSessionBuilder(sample_rate=48000.0, bpm=120.0)
    b.configure_master(
        volume_db=0.0,
        automation_lanes=[CprAutomationLaneSpec.volume([(0, 0.0), (3840, -6.0)])],
        automation_expanded=True,
    )
    grp = b.add_group_channel("GRP_01")
    grp.add_automation(CprAutomationLaneSpec.volume([(0, -3.0), (1920, 0.0)])).set_automation_expanded(True)
    vca = b.add_vca_fader("VCA_01")
    vca.add_automation(CprAutomationLaneSpec.volume([(0, 0.0), (1920, -6.0)]))
    fx = b.add_fx_channel("FX_01")
    fx.add_automation(CprAutomationLaneSpec.pan([(0, -0.5), (1920, 0.5)]))

    trk = b.add_audio_track("TRK_01", channels=2, output_bus="GRP_01")
    trk.add_insert("StudioEQ", VST3_UID_STUDIO_EQ, slot_index=0, bypass_tag=AUTO_TAG_STUDIO_EQ_BYPASS)
    trk.add_send("FX_01", level_db=-6.0, slot_index=0)
    trk.add_automation(CprAutomationLaneSpec.volume([(0, -math.inf), (1920, -6.0, bez), (3840, 0.0)]))
    trk.add_automation(CprAutomationLaneSpec.mute([(0, False), (3840, True)]))
    trk.add_automation(CprAutomationLaneSpec.insert_bypass(0, [(0, False), (1920, True)]))
    trk.add_automation(
        CprAutomationLaneSpec.insert_param(0, AUTO_TAG_STUDIO_EQ_OUTPUT, [(0, -6.0), (1920, 6.0)], value_range=(-24.0, 24.0))
    )
    # Raw float64 point exercises automatic value_norm fallback to keep exact bit equality
    trk.add_automation(
        CprAutomationLaneSpec(
            target=CprAutomationTarget.raw(0x12340000, device_path="CustomDev"),
            points=(CprAutomationPoint(0.0, 0.1234567890123456),),
        )
    )
    trk.set_automation_expanded(True)

    spec = b.to_spec()
    text = spec.to_json()
    assert '"-inf"' in text and '"value_range"' in text and '"value_norm"' in text
    assert CprSessionSpec.from_json(text) == spec

    # Explicit value_norm input & mutual-exclusion validation errors
    doc = json.loads(text)
    doc["tracks"][0]["automation_lanes"][0]["points"][0] = {"position_ticks": 0.0, "value_norm": 0.5}
    assert CprSessionSpec.from_dict(doc).tracks[0].automation_lanes[0].points[0].value == 0.5
    doc["tracks"][0]["automation_lanes"][0]["points"][0] = {"position_ticks": 0.0, "value": 0.0, "value_norm": 0.5}
    with pytest.raises(CprValidationError):
        CprSessionSpec.from_dict(doc)
    doc["tracks"][0]["automation_lanes"][0]["points"][0] = {"position_ticks": 0.0}
    with pytest.raises(CprValidationError):
        CprSessionSpec.from_dict(doc)

    # Full zero-donor synthesis + reload + diff_cpr_sessions check
    cpr_bytes = b.build_bytes()
    assert verify_cpr_container(cpr_bytes).ok
    sess = CprSession.from_bytes(cpr_bytes)
    assert sess.track("TRK_01").automation_expanded is True
    assert sess.track("Stereo Out").automation_expanded is True
    assert find_automation_lane(sess.track("TRK_01"), CprAutomationTarget.volume()).points[1].bezier == bez  # type: ignore[union-attr]
    assert find_automation_lane(sess.track("GRP_01"), CprAutomationTarget.volume()) is not None
    assert find_automation_lane(sess.track("VCA_01"), CprAutomationTarget.volume()) is not None
    assert find_automation_lane(sess.track("FX_01"), CprAutomationTarget.pan()) is not None

    collapsed = patch_automation_state(cpr_bytes, "TRK_01", expanded=False, read_enabled=False)
    diff = diff_cpr_sessions(sess, CprSession.from_bytes(collapsed), include_records=False)
    assert "automation_expanded" in diff.track_changes["TRK_01"]
    assert "automation_read" in diff.track_changes["TRK_01"]


def test_channel_eq_strip_resolution_and_find_automation_lane_fallbacks() -> None:
    """Verify StripFolder Channel EQ id_string extraction, channel_eq_param patching, and query fallbacks."""
    base = _make_base_session_bytes()
    # Zero-donor tracks lack a StripFolder Channel EQ -> channel_eq_param fails cleanly
    with pytest.raises(CprNotFoundError):
        patch_automation(
            base, "TRK_01", CprAutomationLaneSpec.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_ON, [(0, True)], discrete=True)
        )

    # Splice a synthetic StripFolder/Slot/Plugin with VST3_UID_CHANNEL_EQ into TRK_01's channel record
    eq_id = "StripEQ_TestID"
    uid_rec = CprRecord(
        "Plugin UID",
        REC_TYPE_CONTAINER,
        (CprRecord("GUID", REC_TYPE_STRING, VST3_UID_CHANNEL_EQ),),
        subtype_code=REC_SUBTYPE_OBJECT,
    )
    plugin_rec = CprRecord(
        "Plugin",
        REC_TYPE_CONTAINER,
        (uid_rec, CprRecord("IDString", REC_TYPE_STRING, eq_id)),
        subtype_code=REC_SUBTYPE_OBJECT,
    )
    slot_rec = CprRecord("Slot", REC_TYPE_CONTAINER, ((plugin_rec,),), subtype_code=REC_SUBTYPE_RECORD_ARRAY)
    strip_rec = CprRecord("StripFolder", REC_TYPE_CONTAINER, (slot_rec,), subtype_code=REC_SUBTYPE_OBJECT)

    hdr = parse_cpr_container(base)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    arr_idx = hdr.sections.index(arr_sec)
    arr = base[arr_sec.payload_offset : arr_sec.end_offset]
    anchor = arr.find(b"TRK_01")
    node_pos = arr.find(CHANNEL_ANCHOR, anchor)
    assert node_pos > 0
    node_end = parse_record(arr, node_pos).end_offset
    relocated = splice_arrangement_bytes(arr, ArchRelocationOp(node_end, node_end, serialize_record(strip_rec)))
    with_strip = replace_section_payload(base, arr_idx, relocated)
    assert verify_cpr_container(with_strip).ok

    sess_strip = CprSession.from_bytes(with_strip)
    ch = sess_strip.channels[sess_strip.track("TRK_01").channel_index]  # type: ignore[index]
    assert ch.eq is not None and ch.eq.id_string == eq_id

    # Patch Channel EQ Band 4 On + Band 4 Gain + StudioEQ Bypass in a single pass
    patched = patch_automation(
        with_strip,
        "TRK_01",
        [
            CprAutomationLaneSpec.insert_bypass(0, [(0, False), (1920, True)]),
            CprAutomationLaneSpec.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_ON, [(0, False), (1920, True)], discrete=True),
            CprAutomationLaneSpec.channel_eq_param(
                AUTO_TAG_CHANNEL_EQ_BAND4_GAIN, [(0, 0.0), (1920, 6.0)], value_range=(-24.0, 24.0)
            ),
        ],
        expanded=True,
    )
    assert verify_cpr_container(patched).ok
    trk = CprSession.from_bytes(patched).track("TRK_01")
    assert find_automation_lane(trk, CprAutomationTarget.insert_param(0, AUTO_TAG_STUDIO_EQ_BYPASS)) is not None
    eq_on = find_automation_lane(trk, CprAutomationTarget.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_ON))
    eq_gain = find_automation_lane(trk, CprAutomationTarget.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_GAIN))
    assert eq_on is not None and eq_on.device_path == f"Strips\\Slot 3\\{eq_id}" and eq_on.discrete is True
    assert eq_gain is not None and abs(float(decode_automation_value(eq_gain.target or CprAutomationTarget.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_GAIN), eq_gain.points[1].value, value_range=(-24.0, 24.0))) - 6.0) < 1e-4
    assert find_automation_lane(
        trk, CprAutomationTarget.raw(AUTO_TAG_CHANNEL_EQ_BAND4_ON << 16, device_path=f"Strips\\Slot 3\\{eq_id}")
    ) is eq_on


def test_automation_boundary_validation_and_idempotent_clear_missing_devices() -> None:
    """Verify float32 Bezier, value_range span, height_px uint32, from_lane target, and idempotent clear guards."""
    eq_t = CprAutomationTarget.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_GAIN)
    with pytest.raises(CprValidationError):
        encode_automation_value(eq_t, 0.0, value_range=(-1e308, 1e308))
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0, CprCurveBezier(1e300, 0.5, 1.0))])
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0, CprCurveBezier(0.5, 0.5, 1e-50))])
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0)], height_px=1 << 32)

    base = _make_base_session_bytes()
    with pytest.raises(CprValidationError):
        patch_automation_state(base, "TRK_01", target=CprAutomationTarget.volume(), height_px=1 << 32)
    # Invalid target override on from_lane raises CprValidationError (not AttributeError)
    dummy_lane = CprAutomationLane("T", 0x04010000, "Volume", True, (), target=CprAutomationTarget.volume())
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.from_lane(dummy_lane, target="volume")  # type: ignore[arg-type]

    # Idempotent clear when track has no insert in slot or no StripFolder Channel EQ
    assert clear_automation_lane(base, "TRK_02", CprAutomationTarget.insert_param(0, AUTO_TAG_STUDIO_EQ_OUTPUT)) == base
    assert clear_automation_lane(base, "TRK_02", CprAutomationTarget.insert_bypass(0)) == base
    assert clear_automation_lane(base, "TRK_02", CprAutomationTarget.channel_eq_param(AUTO_TAG_CHANNEL_EQ_BAND4_ON)) == base
    # VCA unsupported target still raises CprValidationError even in clear_automation_lane
    with pytest.raises(CprValidationError):
        clear_automation_lane(base, "VCA_01", CprAutomationTarget.pan())

    # Tiny positive float32 weight (< 5e-7) must not round down to 0.0 on parse
    tiny_bez = CprCurveBezier(0.5, 0.5, 1e-7)
    p = patch_automation(base, "TRK_01", CprAutomationLaneSpec.volume([(0, -6.0, tiny_bez), (1920, 0.0)]))
    parsed_vol = find_automation_lane(CprSession.from_bytes(p).track("TRK_01"), CprAutomationTarget.volume())
    assert parsed_vol is not None and parsed_vol.points[0].bezier is not None and parsed_vol.points[0].bezier.weight > 0.0
    assert CprAutomationLaneSpec.from_lane(parsed_vol).points[0].bezier is not None


def test_dormant_lane_activation_shared_subdevice_rw_and_expanded_false() -> None:
    """Verify dormant lane Read activation, per-subdevice R/W propagation, and automation_expanded=False."""
    base = _make_base_session_bytes()
    # 1. Populate -> clear (creates dormant empty Volume stub) -> re-populate activates Read=True
    p1 = patch_automation(base, "TRK_01", CprAutomationLaneSpec.volume([(0, -6.0), (1920, 0.0)]))
    p2 = patch_automation_state(clear_automation_lane(p1, "TRK_01", CprAutomationTarget.volume()), "TRK_01", read_enabled=False)
    assert CprSession.from_bytes(p2).track("TRK_01").automation_read is False
    p3 = patch_automation(p2, "TRK_01", CprAutomationLaneSpec.volume([(0, -3.0), (1920, 0.0)]))
    t3 = CprSession.from_bytes(p3).track("TRK_01")
    assert t3.automation_read is True and find_automation_lane(t3, CprAutomationTarget.volume()).read_enabled is True  # type: ignore[union-attr]

    # 2. Single-batch [empty, populated] on shared sub-device activates Read on BOTH lanes
    p_batch = patch_automation(
        base, "TRK_01", [CprAutomationLaneSpec.send_on(0, []), CprAutomationLaneSpec.send_level(0, [(0, -6.0), (1920, 0.0)])]
    )
    t_b = CprSession.from_bytes(p_batch).track("TRK_01")
    assert find_automation_lane(t_b, CprAutomationTarget.send_on(0)).read_enabled is True  # type: ignore[union-attr]
    assert find_automation_lane(t_b, CprAutomationTarget.send_level(0)).read_enabled is True  # type: ignore[union-attr]

    # 3. Incremental merge onto an R=False sibling updates shared sub-device MAutomationTrack to R=True
    p_inc1 = patch_automation(base, "TRK_01", CprAutomationLaneSpec.send_level(0, [(0, -6.0)], read_enabled=False))
    p_inc2 = patch_automation(p_inc1, "TRK_01", CprAutomationLaneSpec.send_on(0, [(0, True), (1920, False)]))
    t_inc = CprSession.from_bytes(p_inc2).track("TRK_01")
    assert find_automation_lane(t_inc, CprAutomationTarget.send_level(0)).read_enabled is True  # type: ignore[union-attr]
    assert find_automation_lane(t_inc, CprAutomationTarget.send_on(0)).read_enabled is True  # type: ignore[union-attr]

    # 4. Builder honors automation_expanded=False (including master even with a same-named user track) & shared subdev R/W
    b = CprSessionBuilder(sample_rate=48000.0, bpm=120.0)
    b.configure_master(automation_lanes=[CprAutomationLaneSpec.volume([(0, 0.0), (1920, -6.0)])], automation_expanded=False)
    b.add_fx_channel("FX_VERB")
    vca = b.add_vca_fader("VCA_01")
    vca.add_automation(CprAutomationLaneSpec.volume([(0, 0.0), (1920, -3.0)])).set_automation_expanded(False)
    trk = b.add_audio_track("Stereo Out", channels=2)
    trk.add_send("FX_VERB", slot_index=0)
    trk.add_automation(CprAutomationLaneSpec.send_on(0, []))
    trk.add_automation(CprAutomationLaneSpec.send_level(0, [(0, -6.0), (1920, 0.0)]))
    trk.set_automation_expanded(False)
    sess = CprSession.from_bytes(b.build_bytes())
    assert sess.tracks[0].name == "Stereo Out" and sess.tracks[0].automation_expanded is False
    assert sess.track("VCA_01").automation_expanded is False
    user_trk = next(t for t in sess.tracks[1:] if t.name == "Stereo Out")
    assert user_trk.automation_expanded is False
    assert find_automation_lane(user_trk, CprAutomationTarget.send_level(0)).read_enabled is True  # type: ignore[union-attr]


def test_mparamevent_classref_collision_and_multi_folder_demotion_clip_relocation(tmp_path) -> None:
    """Verify MParamEvent scalar skip prevents phantom classrefs, and batch demotion relocates PPool clips."""
    # Part A: >110 KB session with MParamEvent bytes matching 0x80000000_00000000 (GDocument classref)
    b = CprSessionBuilder(sample_rate=48000.0, bpm=120.0)
    for i in range(70):
        b.add_audio_track(f"T{i:02d}", channels=2)
    big = b.build_bytes()
    bez = CprCurveBezier(0.5, 0.25, 1.0)
    # Put colliding scalar bytes on T01 (classref MParamEvent + classref Bezier: payload_size=0x18000=98304 <= len(arr))
    big = patch_automation(big, "T00", CprAutomationLaneSpec.volume([(0.0, -6.0, bez), (1920.0, 0.0)]))
    big = patch_automation(big, "T01", CprAutomationLaneSpec.volume([(1920.00048828125, -math.inf, bez), (3840.0, 0.0)]))
    big = patch_automation(big, "Stereo Out", CprAutomationLaneSpec.volume([(0.0, 0.0), (1920.0, -6.0)]))
    big = clear_automation_lane(big, "T00", CprAutomationTarget.volume())
    assert verify_cpr_container(big).ok
    big_hdr = parse_cpr_container(big)
    big_arr_sec = find_arch_section(big_hdr, "Arrangement1")
    assert big_arr_sec is not None
    _big_ct, big_objs = collect_archive_objects(big[big_arr_sec.payload_offset : big_arr_sec.end_offset])
    assert not any(sp.class_name == "GDocument" for sp in big_objs.values())
    t01_vol = find_automation_lane(CprSession.from_bytes(big).track("T01"), CprAutomationTarget.volume())
    assert t01_vol is not None and t01_vol.points[0].bezier == bez

    # Part B: Multi-folder template injection demoting an existing inline automated track relocates later PPool clip refs
    tb = CprSessionBuilder(sample_rate=48000.0, bpm=120.0)
    tb.add_folder("FolderA")
    mid = tb.add_audio_track("TrackMid", channels=2)
    mid.add_automation(CprAutomationLaneSpec.volume([(0.0, -6.0, bez), (1920.0, 0.0)]))
    tb.add_folder("FolderB")
    tmpl = tb.build_bytes()

    wav = tmp_path / "kick.wav"
    write_placeholder_wav(wav, sample_rate=48000, channels=2, duration_sec=1.0)
    b2 = CprSessionBuilder(template_bytes=tmpl)
    b2.add_audio_track("TrackB", folder="FolderB", channels=2).add_event(wav, start_ticks=0.0)
    b2.add_audio_track("TrackA", folder="FolderA", channels=2).add_automation(
        CprAutomationLaneSpec.volume([(0.0, -3.0, bez), (1920.0, 0.0)])
    )
    out = b2.build_bytes()
    assert verify_cpr_container(out).ok
    hdr = parse_cpr_container(out)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    arr = out[arr_sec.payload_offset : arr_sec.end_offset]
    ct, objs = collect_archive_objects(arr)
    refs = collect_all_archive_refs(arr, ct, objs)
    assert all(tgt in objs for _off, tgt in refs.backref_sites)
    assert all(tgt in ct for _off, tgt in refs.classref_sites)
    re_sess = CprSession.from_bytes(out)
    assert len(re_sess.track("TrackB").events) == 1 and len(re_sess.pool_clips) >= 1


def _make_layout_section_with_tids(tids: list[int]) -> bytes:
    import struct

    uid_rec = CprRecord("UID", REC_TYPE_CONTAINER, tuple(tids), subtype_code=REC_SUBTYPE_INT64_ARRAY)
    entry_groups = tuple(
        (
            CprRecord("Height", REC_TYPE_INT64, 56, subtype_code=0),
            CprRecord("TrackViewHeight", REC_TYPE_INT64, 48, subtype_code=0),
            CprRecord("EditorHeight", REC_TYPE_INT64, 0, subtype_code=0),
            CprRecord("EditState", REC_TYPE_INT64, 0, subtype_code=0),
        )
        for _ in tids
    )
    entry_rec = CprRecord("TrackListEntry", REC_TYPE_CONTAINER, entry_groups, subtype_code=REC_SUBTYPE_RECORD_ARRAY)
    tl_rec = CprRecord("TrackLists", REC_TYPE_CONTAINER, ((uid_rec, entry_rec),), subtype_code=REC_SUBTYPE_RECORD_ARRAY)
    rec_bytes = serialize_record(CprRecord("Name", REC_TYPE_STRING, "Workspace", subtype_code=0)) + serialize_record(tl_rec)
    return encode_arch_inline_chain([("FAttributes", 1)], struct.pack(">I", 2) + rec_bytes)


def test_mtrackidmap_ref_remaps_and_window_layouts_track_id_pruning() -> None:
    """Verify MTrackIdMap ref_remaps on patch_automation and exact -114 B layout TID pruning on hide/collapse/clear."""
    base = _make_base_session_bytes()
    with_vol = patch_automation(base, "TRK_01", CprAutomationLaneSpec.volume([(0.0, -6.0), (1920.0, 0.0)]), expanded=True)
    hdr = parse_cpr_container(with_vol)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    arr_idx = hdr.sections.index(arr_sec)
    arr = with_vol[arr_sec.payload_offset : arr_sec.end_offset]
    _ct, objs = collect_archive_objects(arr)
    lane_span = next(sp for sp in objs.values() if sp.class_name == "MAutomationTrackEvent")
    # Register lane_span.obj_ref in MTrackIdMap under tid=999
    tid = 999
    reloc_arr = splice_arrangement_bytes(arr, ArchRelocationOp(0, 0, b"", extra_track_map_entries=((tid, lane_span.obj_ref),)))
    mod = replace_section_payload(with_vol, arr_idx, reloc_arr)

    # Inject matching TrackLists rows ([1, 999]) into BOTH WindowLayouts and ProjectLayouts
    layout_payload = _make_layout_section_with_tids([1, tid])
    for sec_name in ("WindowLayouts", "ProjectLayouts"):
        hdr_cur = parse_cpr_container(mod)
        sec = next(s for s in hdr_cur.sections if s.tag == "ARCH" and s.root_name == sec_name)
        mod = replace_section_payload(mod, hdr_cur.sections.index(sec), layout_payload)
    assert verify_cpr_container(mod).ok

    # 1. patch_automation adding sibling Pan remaps tid=999 in MTrackIdMap to the relocated Volume lane!
    p_sib = patch_automation(mod, "TRK_01", CprAutomationLaneSpec.pan([(0.0, -0.5), (1920.0, 0.5)]), expanded=True)
    assert verify_cpr_container(p_sib).ok
    hdr3 = parse_cpr_container(p_sib)
    arr3_sec = find_arch_section(hdr3, "Arrangement1")
    assert arr3_sec is not None
    arr3 = p_sib[arr3_sec.payload_offset : arr3_sec.end_offset]
    ct3, objs3 = collect_archive_objects(arr3)
    _, _, entries3 = locate_track_id_map(arr3, ct3)
    mapped_ref = dict(entries3).get(tid)
    assert mapped_ref is not None and mapped_ref in objs3 and objs3[mapped_ref].class_name == "MAutomationTrackEvent"

    wl_before = next(s for s in hdr3.sections if s.tag == "ARCH" and s.root_name == "WindowLayouts").payload_size
    pl_before = next(s for s in hdr3.sections if s.tag == "ARCH" and s.root_name == "ProjectLayouts").payload_size

    # 2. patch_automation_state(visible=False), expanded=False, and clear_automation_lane prune tid=999 by exact -114 B!
    for label, mutated in (
        ("hide", patch_automation_state(p_sib, "TRK_01", target=CprAutomationTarget.volume(), visible=False)),
        ("collapse", patch_automation_state(p_sib, "TRK_01", expanded=False)),
        ("clear", clear_automation_lane(p_sib, "TRK_01", CprAutomationTarget.volume())),
    ):
        assert verify_cpr_container(mutated).ok, label
        secs = parse_cpr_container(mutated).sections
        wl_after = next(s for s in secs if s.tag == "ARCH" and s.root_name == "WindowLayouts").payload_size
        pl_after = next(s for s in secs if s.tag == "ARCH" and s.root_name == "ProjectLayouts").payload_size
        assert wl_before - wl_after == 114, label
        assert pl_before - pl_after == 114, label


def test_patch_project_paths_template_writer_and_editor_save(tmp_path) -> None:
    """Verify patch_project_paths, template save, and CprSessionEditor.save update both FNPath records cleanly."""
    dir_a = tmp_path / "folder_alpha"
    dir_b = tmp_path / "folder_beta"
    dir_c = tmp_path / "folder_gamma"
    dir_a.mkdir()
    dir_b.mkdir()
    dir_c.mkdir()

    src_cpr = dir_a / "origin.cpr"
    b = CprSessionBuilder(sample_rate=48000.0, bpm=120.0)
    b.add_audio_track("TRK_01", channels=2)
    b.save(src_cpr)

    def _fnpath_payloads(raw: bytes) -> list[bytes]:
        hdr = parse_cpr_container(raw)
        arr_sec = find_arch_section(hdr, "Arrangement1")
        assert arr_sec is not None
        arr = raw[arr_sec.payload_offset : arr_sec.end_offset]
        ct, objs = collect_archive_objects(arr)
        refs = collect_all_archive_refs(arr, ct, objs)
        assert all(tgt in objs for _o, tgt in refs.backref_sites)
        assert all(tgt in ct for _o, tgt in refs.classref_sites)
        return [arr[sp.payload_offset : sp.end_offset] for sp in sorted(objs.values(), key=lambda s: s.header_offset) if sp.class_name == "FNPath"]

    # 1. Direct patch_project_paths updates both dir and cpr FNPath and is idempotent
    patched = patch_project_paths(src_cpr.read_bytes(), project_dir=str(dir_b), project_name="moved.cpr")
    assert verify_cpr_container(patched).ok
    fns = _fnpath_payloads(patched)
    assert len(fns) == 2 and b"folder_beta" in fns[0] and b"moved.cpr" in fns[1] and b"folder_beta" in fns[1]
    assert patch_project_paths(patched, project_dir=str(dir_b), project_name="moved.cpr") == patched
    # Omitting project_name preserves existing .cpr filename while moving folder
    moved_dir_only = patch_project_paths(patched, project_dir=str(dir_c))
    fns_dir_only = _fnpath_payloads(moved_dir_only)
    assert b"folder_gamma" in fns_dir_only[0] and b"moved.cpr" in fns_dir_only[1] and b"folder_gamma" in fns_dir_only[1]

    # 2. Template-backed builder save updates both FNPath records to destination directory
    from_tpl = dir_b / "from_template.cpr"
    tb = CprSessionBuilder(template_path=src_cpr)
    tb.add_audio_track("TRK_02", channels=2).add_automation(CprAutomationLaneSpec.volume([(0.0, -6.0), (1919.0, -6.0), (1920.0, 0.0)]))
    tb.save(from_tpl)
    fns_tpl = _fnpath_payloads(from_tpl.read_bytes())
    assert b"folder_beta" in fns_tpl[0] and b"from_template.cpr" in fns_tpl[1] and b"folder_alpha" not in fns_tpl[0]

    # 3. CprSessionEditor.save updates both FNPath records by default, and skips when update_project_path=False
    ed_out = dir_c / "edited_move.cpr"
    ed = CprSession.open(src_cpr).edit().set_automation("TRK_01", CprAutomationLaneSpec.pan([(0.0, -0.5), (1920.0, 0.5)]))
    ed.save(ed_out)
    fns_ed = _fnpath_payloads(ed_out.read_bytes())
    assert b"folder_gamma" in fns_ed[0] and b"edited_move.cpr" in fns_ed[1] and b"folder_alpha" not in fns_ed[0]

    raw_keep = dir_c / "keep_old_path.cpr"
    ed.save(raw_keep, update_project_path=False)
    assert raw_keep.read_bytes() == ed.to_bytes()
