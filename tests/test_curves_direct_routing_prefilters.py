"""Unit tests for Event Volume Curves, Direct Routing, and Pre Section Filters."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import struct

import pytest

from cprlib import (
    CprChannel,
    CprDirectRouting,
    CprDirectRoutingSlot,
    CprNotFoundError,
    CprRecord,
    CprSession,
    CprSessionBuilder,
    CprSessionEditor,
    CprSessionSpec,
    CprTrack,
    CprValidationError,
    CprVolumeCurveBezier,
    CprVolumeCurvePoint,
    OfflineAudioEventSpec,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineVolumeCurvePoint,
    build_offline_cpr_bytes,
    build_routing_graph,
    db_to_linear_gain,
    diff_cpr_sessions,
    export_routing_json,
    export_routing_mermaid,
    is_track_audible,
    patch_channel_direct_routing,
    patch_channel_pre_filter,
    patch_event_volume_curve,
    verify_cpr_container,
    write_placeholder_wav,
)
from cprlib.constants import (
    PRE_FILTER_DB_TO_SLOPE,
    PRE_FILTER_SLOPE_TO_DB,
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
)
from cprlib.lowlevel import (
    build_archive_class_table,
    collect_archive_objects,
    find_arch_section,
    parse_cpr_container,
    rebuild_rif2_container,
    serialize_record_sequence,
)


def _make_input_filter_blob(
    *,
    gain_db: float = 0.0,
    phase_invert: bool = False,
    low_cut_on: bool = False,
    low_cut_hz: float = 20.0,
    low_cut_slope_code: int = 1,
    high_cut_on: bool = False,
    high_cut_hz: float = 20000.0,
    high_cut_slope_code: int = 1,
    bypass: bool = False,
) -> bytes:
    params = [
        ("input", 0, gain_db),
        ("phaseinvert", 1, 1.0 if phase_invert else 0.0),
        ("lowcuton", 2, 1.0 if low_cut_on else 0.0),
        ("lowcutfreq", 3, low_cut_hz),
        ("highcuton", 4, 1.0 if high_cut_on else 0.0),
        ("highcutfreq", 5, high_cut_hz),
        ("bypass", 6, 1.0 if bypass else 0.0),
        ("active", 7, 1.0 if (low_cut_on or high_cut_on) else 0.0),
        ("lowcutslope", 9, float(low_cut_slope_code)),
        ("highcutslope", 10, float(high_cut_slope_code)),
        ("fastparamchange", 8, 0.0),
    ]
    out = bytearray(struct.pack("<I", 0x00000630))
    for name, pid, val in params:
        out.extend(name.encode("ascii").ljust(128, b"\x00"))
        out.extend(struct.pack("<Id", pid, val))
    return bytes(out)


def _make_direct_routing_folder(
    *,
    summing_mode: bool = False,
    bypassed: bool = False,
    slots: tuple[tuple[int, bool], ...] = ((0, False),) * 7,
) -> CprRecord:
    slot_groups: list[tuple[CprRecord, ...]] = []
    for dest_uid, is_on in slots:
        items: list[CprRecord] = [
            CprRecord(
                "Output",
                REC_TYPE_CONTAINER,
                (CprRecord("Value", REC_TYPE_INT64, dest_uid),),
                REC_SUBTYPE_OBJECT,
            ),
            CprRecord("OldOn", REC_TYPE_INT64, 0),
        ]
        if is_on:
            items.append(CprRecord("On", REC_TYPE_INT64, 1))
        slot_groups.append(tuple(items))
    return CprRecord(
        "directRoutingFolder",
        REC_TYPE_CONTAINER,
        (
            CprRecord("Bypass", REC_TYPE_INT64, 1 if bypassed else 0),
            CprRecord("SummingMode", REC_TYPE_INT64, 1 if summing_mode else 0),
            CprRecord("Slot", REC_TYPE_CONTAINER, tuple(slot_groups), REC_SUBTYPE_RECORD_ARRAY),
        ),
        REC_SUBTYPE_OBJECT,
    )


def _make_channel_bytes(
    name: str,
    ch_type: int,
    *,
    bus_uid: int,
    out_uid: int | None = None,
    output_bus_enabled: bool = True,
    input_filter_blob: bytes | None = None,
    direct_routing: CprRecord | None = None,
) -> bytes:
    recs: list[CprRecord] = [
        CprRecord("Name", REC_TYPE_CONTAINER, (CprRecord("String", REC_TYPE_STRING, name),), REC_SUBTYPE_OBJECT),
        CprRecord("Type", REC_TYPE_INT64, ch_type),
        CprRecord(
            "Volume",
            REC_TYPE_CONTAINER,
            (CprRecord("Value", REC_TYPE_FLOAT64, 25856.0), CprRecord("AnchorValue", REC_TYPE_FLOAT64, 0.0)),
            REC_SUBTYPE_OBJECT,
        ),
        CprRecord(
            "OwnInputBus",
            REC_TYPE_CONTAINER,
            (CprRecord("Bus UID", REC_TYPE_INT64, bus_uid), CprRecord("Name", REC_TYPE_STRING, name)),
            REC_SUBTYPE_OBJECT,
        ),
        CprRecord(
            "outputBusEnable",
            REC_TYPE_CONTAINER,
            (CprRecord("Value", REC_TYPE_INT64, 1 if output_bus_enabled else 0),),
            REC_SUBTYPE_OBJECT,
        ),
    ]
    if out_uid is not None:
        recs.append(
            CprRecord(
                "OutputBusValue", REC_TYPE_CONTAINER, (CprRecord("Value", REC_TYPE_INT64, out_uid),), REC_SUBTYPE_OBJECT
            )
        )
    if input_filter_blob is not None:
        recs.append(
            CprRecord(
                "InputFilter",
                REC_TYPE_CONTAINER,
                (CprRecord("audioComponent", REC_TYPE_CONTAINER, input_filter_blob, REC_SUBTYPE_BLOB),),
                REC_SUBTYPE_OBJECT,
            )
        )
    if direct_routing is not None:
        recs.append(direct_routing)
    return serialize_record_sequence(recs)


def _root_payload(name: str, cls_name: str) -> bytes:
    nb, cb = name.encode("ascii"), cls_name.encode("ascii")
    return struct.pack(">I", len(nb)) + nb + struct.pack(">I", len(cb)) + cb


def _make_mixer_project(channel_blobs: list[bytes]) -> bytes:
    arr = b"\x00\x00" + b"\x00\x00".join(channel_blobs)
    return rebuild_rif2_container(
        [("ROOT", _root_payload("Arrangement1", "PArrangement")), ("ARCH", arr)]
    )


def _inline_class_counts(raw: bytes) -> Counter[str]:
    hdr = parse_cpr_container(raw, allow_legacy=False)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    ct = build_archive_class_table(raw[arr_sec.payload_offset : arr_sec.end_offset])
    return Counter(name for name, _ver in ct.values())


def test_event_volume_curve_synthesis_parsing_and_json_spec_round_trip(tmp_path: Path) -> None:
    """Zero-donor synthesis, JSON spec round-trip, and parsing handle linear, Bézier, boost, cut, and -inf curve points."""
    wav_path = write_placeholder_wav(tmp_path / "vocal.wav", duration_sec=5.0, sample_rate=48000, channels=1, bit_depth=24)
    bezier = CprVolumeCurveBezier(ctrl_x=0.438254, ctrl_y=1.0, weight=1.770034)
    curve_spec = (
        OfflineVolumeCurvePoint(position_sec=1.25, gain_db=-6.0),
        OfflineVolumeCurvePoint(position_samples=120000.0, gain_db=6.0, bezier=bezier),
        OfflineVolumeCurvePoint(position_sec=3.75, gain_db=0.0),
        OfflineVolumeCurvePoint(position_samples=240000.0, gain_db=-math.inf),
    )

    builder = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    (
        builder.add_audio_track("LeadVox", volume_db=-2.0)
        .set_output_bus_enabled(False)
        .add_event(wav_path, start_sec=0.0, gain_db=-3.0, volume_curve=curve_spec)
    )

    spec = builder.to_spec()
    json_text = spec.to_json()
    assert "-Infinity" not in json_text and '"-inf"' in json_text
    spec_file = tmp_path / "curve_spec.json"
    spec_file.write_text(json_text, encoding="utf-8")
    loaded_spec = CprSessionSpec.from_file(spec_file)
    assert loaded_spec == spec

    raw = CprSessionBuilder.from_spec(loaded_spec).build_bytes()
    assert verify_cpr_container(raw, allow_legacy=False).ok
    sess = CprSession.from_bytes(raw)

    vox_ch = next(ch for ch in sess.channels if ch.name == "LeadVox")
    assert vox_ch.output_bus_enabled is False
    graph = build_routing_graph(sess.channels)
    id_to_name = {n.node_id: n.name for n in graph.nodes}
    main_edges = [e for e in graph.edges if id_to_name[e.source_id] == "LeadVox" and e.kind == "main"]
    assert len(main_edges) == 1 and main_edges[0].enabled is False

    vox_trk = next(t for t in sess.tracks if t.name == "LeadVox")
    assert len(vox_trk.events) == 1
    ev = vox_trk.events[0]
    assert ev.gain_db == pytest.approx(-3.0, abs=1e-4)
    assert len(ev.volume_curve) == 4
    assert ev.volume_curve[0].position_samples == pytest.approx(60000.0, abs=1e-6)
    assert ev.volume_curve[0].gain_db == pytest.approx(-6.0, abs=1e-5)
    assert ev.volume_curve[0].bezier is None
    assert ev.volume_curve[1].position_samples == pytest.approx(120000.0, abs=1e-6)
    assert ev.volume_curve[1].gain_db == pytest.approx(6.0, abs=1e-5)
    assert ev.volume_curve[1].bezier is not None
    assert ev.volume_curve[1].bezier.ctrl_x == pytest.approx(0.438254, abs=1e-5)
    assert ev.volume_curve[1].bezier.ctrl_y == pytest.approx(1.0, abs=1e-5)
    assert ev.volume_curve[1].bezier.weight == pytest.approx(1.770034, abs=1e-5)
    assert ev.volume_curve[2].position_samples == pytest.approx(180000.0, abs=1e-6)
    assert ev.volume_curve[2].gain_linear == pytest.approx(1.0, abs=1e-6)
    assert ev.volume_curve[3].position_samples == pytest.approx(240000.0, abs=1e-6)
    assert ev.volume_curve[3].position_sec == pytest.approx(5.0, abs=1e-6)
    assert ev.volume_curve[3].gain_linear == 0.0
    assert ev.volume_curve[3].gain_db is None


def test_event_volume_curve_patcher_add_update_clear_and_classref_promotion(tmp_path: Path) -> None:
    """patch_event_volume_curve handles empty->populated, remap updates, partial/full promotion, and clearing without duplicate classes."""
    wav_path = write_placeholder_wav(tmp_path / "stem.wav", duration_sec=4.0, sample_rate=48000, channels=1, bit_depth=24)
    builder = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    (
        builder.add_audio_track("TrackA")
        .add_event(wav_path, start_sec=0.0, length_sec=1.5, offset_sec=0.0, gain_db=-1.5)
        .add_event(wav_path, start_sec=2.0, length_sec=1.5, offset_sec=2.0, gain_db=1.0)
    )
    raw0 = builder.build_bytes()

    bez_a = CprVolumeCurveBezier(0.25, 0.75, 1.5)
    bez_b = CprVolumeCurveBezier(0.6, 0.2, 0.8)
    pts_a1 = (
        CprVolumeCurvePoint(position_samples=12000.0, gain_linear=db_to_linear_gain(-6.0), bezier=bez_a),
        CprVolumeCurvePoint(position_samples=48000.0, gain_linear=1.0),
    )
    pts_b = (
        CprVolumeCurvePoint(position_samples=24000.0, gain_linear=db_to_linear_gain(3.0), bezier=bez_b),
        CprVolumeCurvePoint(position_samples=60000.0, gain_linear=db_to_linear_gain(-12.0)),
    )

    # 1. Populate Event 0, then Event 1 (Event 1 uses classrefs into Event 0)
    raw1 = patch_event_volume_curve(raw0, "TrackA", 0, pts_a1)
    raw2 = patch_event_volume_curve(raw1, "TrackA", 1, pts_b)
    counts2 = _inline_class_counts(raw2)
    assert counts2["VolumeCurveEvent"] == 1
    assert counts2["MParamEventCurveRationalBezier"] == 1

    # 2. Update Event 0 keeping both linear and Bézier -> remaps in place, zero duplicate inline classes
    pts_a2 = (
        CprVolumeCurvePoint(position_samples=6000.0, gain_linear=0.5),
        CprVolumeCurvePoint(position_samples=36000.0, gain_linear=1.25, bezier=CprVolumeCurveBezier(0.5, 0.9, 2.0)),
    )
    raw3 = patch_event_volume_curve(raw2, "TrackA", 0, pts_a2)
    counts3 = _inline_class_counts(raw3)
    assert counts3["VolumeCurveEvent"] == 1
    assert counts3["MParamEventCurveRationalBezier"] == 1

    # 3. Replace Event 0 with linear-only curve -> remaps VolumeCurveEvent, promotes Bézier to Event 1
    pts_a_lin = (CprVolumeCurvePoint(position_samples=10000.0, gain_linear=0.25),)
    raw4 = patch_event_volume_curve(raw3, "TrackA", 0, pts_a_lin)
    counts4 = _inline_class_counts(raw4)
    assert counts4["VolumeCurveEvent"] == 1
    assert counts4["MParamEventCurveRationalBezier"] == 1
    sess4 = CprSession.from_bytes(raw4)
    ev0, ev1 = next(t for t in sess4.tracks if t.name == "TrackA").events
    assert len(ev0.volume_curve) == 1 and ev0.volume_curve[0].bezier is None
    assert len(ev1.volume_curve) == 2 and ev1.volume_curve[0].bezier is not None
    assert ev1.volume_curve[0].bezier.ctrl_x == pytest.approx(0.6, abs=1e-5)
    assert ev1.volume_curve[0].bezier.weight == pytest.approx(0.8, abs=1e-5)

    # 4. Clear Event 0 completely -> promotes VolumeCurveEvent to Event 1, preserves Event 1 intact
    raw5 = patch_event_volume_curve(raw4, "TrackA", 0, ())
    assert verify_cpr_container(raw5, allow_legacy=False).ok
    counts5 = _inline_class_counts(raw5)
    assert counts5["VolumeCurveEvent"] == 1
    assert counts5["MParamEventCurveRationalBezier"] == 1
    sess5 = CprSession.from_bytes(raw5)
    ev0_f, ev1_f = next(t for t in sess5.tracks if t.name == "TrackA").events
    assert ev0_f.volume_curve == ()
    assert ev0_f.gain_db == pytest.approx(-1.5, abs=1e-4)
    assert len(ev1_f.volume_curve) == 2
    assert ev1_f.volume_curve[0].position_samples == pytest.approx(24000.0, abs=1e-6)
    assert ev1_f.volume_curve[0].gain_db == pytest.approx(3.0, abs=1e-5)
    assert ev1_f.volume_curve[0].bezier is not None
    assert ev1_f.volume_curve[0].bezier.ctrl_y == pytest.approx(0.2, abs=1e-5)
    assert ev1_f.volume_curve[1].gain_db == pytest.approx(-12.0, abs=1e-5)


def test_event_volume_curve_relocation_safety_and_validation(tmp_path: Path) -> None:
    """Volume curve floats survive ARCH relocation intact; malformed points raise CprValidationError."""
    wav_a = write_placeholder_wav(tmp_path / "a.wav", duration_sec=2.0, sample_rate=48000, channels=1, bit_depth=24)
    wav_b = write_placeholder_wav(tmp_path / "b.wav", duration_sec=2.0, sample_rate=48000, channels=2, bit_depth=24)

    curve = (
        OfflineVolumeCurvePoint(position_samples=24000.0, gain_db=-4.5, bezier=CprVolumeCurveBezier(0.3, 0.85, 1.4)),
        OfflineVolumeCurvePoint(position_samples=72000.0, gain_db=2.25),
    )
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    b.add_audio_track("Existing", volume_db=-1.0).add_event(wav_a, start_sec=0.0, volume_curve=curve)
    base_bytes = b.build_bytes()
    # Inject a second track via offline writer (triggers full ARCH relocation + PPool insertion)
    mutated, _res = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=base_bytes,
            tracks=(OfflineAudioTrackRequest(name="Added", events=(OfflineAudioEventSpec(wav_path=wav_b),)),),
        )
    )
    assert verify_cpr_container(mutated, allow_legacy=False).ok
    sess = CprSession.from_bytes(mutated)
    existing = next(t for t in sess.tracks if t.name == "Existing")
    assert len(existing.events[0].volume_curve) == 2
    assert existing.events[0].volume_curve[0].gain_db == pytest.approx(-4.5, abs=1e-5)
    assert existing.events[0].volume_curve[0].bezier is not None
    assert existing.events[0].volume_curve[0].bezier.weight == pytest.approx(1.4, abs=1e-5)
    assert existing.events[0].volume_curve[1].gain_db == pytest.approx(2.25, abs=1e-5)

    # Validation guards on OfflineVolumeCurvePoint
    bad_offline_pts = [
        OfflineVolumeCurvePoint(),  # neither position_samples nor position_sec
        OfflineVolumeCurvePoint(position_samples=100.0, position_sec=1.0),  # both set
        OfflineVolumeCurvePoint(position_sec=-0.1, gain_db=0.0),
        OfflineVolumeCurvePoint(position_samples=0.0, gain_db=math.nan),
        OfflineVolumeCurvePoint(position_samples=0.0, gain_db=math.inf),
        OfflineVolumeCurvePoint(position_samples=True, gain_db=0.0),  # type: ignore[arg-type]
    ]
    for bad_pt in bad_offline_pts:
        with pytest.raises(CprValidationError):
            build_offline_cpr_bytes(
                OfflineCprWriteRequest(
                    tracks=(
                        OfflineAudioTrackRequest(
                            name="Bad",
                            events=(OfflineAudioEventSpec(wav_path=wav_a, volume_curve=(bad_pt,)),),
                        ),
                    )
                )
            )

    # Validation guards on patch_event_volume_curve
    with pytest.raises(CprValidationError):
        patch_event_volume_curve(base_bytes, "Existing", 0, "not-a-sequence")  # type: ignore[arg-type]
    bad_patch_pts = [
        CprVolumeCurvePoint(position_samples=-1.0, gain_linear=1.0),
        CprVolumeCurvePoint(position_samples=math.nan, gain_linear=1.0),
        CprVolumeCurvePoint(position_samples=10.0, gain_linear=-0.5),
        CprVolumeCurvePoint(position_samples=10.0, gain_linear=math.inf),
        CprVolumeCurvePoint(position_samples=10.0, gain_linear=1.0, bezier=CprVolumeCurveBezier(0.5, 0.5, 0.0)),
        CprVolumeCurvePoint(position_samples=10.0, gain_linear=1.0, bezier=CprVolumeCurveBezier(math.nan, 0.5, 1.0)),
        CprVolumeCurvePoint(position_samples=10.0, gain_linear=1.0, bezier=CprVolumeCurveBezier(1e100, 0.5, 1.0)),
    ]
    for bad_pt in bad_patch_pts:
        with pytest.raises(CprValidationError):
            patch_event_volume_curve(base_bytes, "Existing", 0, (bad_pt,))


def test_direct_routing_parsing_graph_mermaid_and_patching() -> None:
    """Direct Routing slots, SummingMode, Bypass, and outputBusEnable parse, graph-export, and patch in-place."""
    slots = ((200, True), (201, False), (0, False), (0, False), (0, False), (0, False), (0, False))
    raw = _make_mixer_project(
        [
            _make_channel_bytes("Stereo Out", 8, bus_uid=154),
            _make_channel_bytes("GRP_DRUMS", 2, bus_uid=200, out_uid=154),
            _make_channel_bytes("GRP_PARALLEL", 2, bus_uid=201, out_uid=154),
            _make_channel_bytes(
                "Vocal",
                1,
                bus_uid=300,
                out_uid=154,
                output_bus_enabled=False,
                direct_routing=_make_direct_routing_folder(summing_mode=True, bypassed=False, slots=slots),
            ),
            _make_channel_bytes("NoDR", 1, bus_uid=301, out_uid=154),
        ]
    )
    sess = CprSession.from_bytes(raw)
    vocal = next(ch for ch in sess.channels if ch.name == "Vocal")
    assert vocal.output_bus_enabled is False
    assert vocal.direct_routing is not None
    assert vocal.direct_routing.summing_mode is True
    assert vocal.direct_routing.bypassed is False
    assert len(vocal.direct_routing.slots) == 3
    assert vocal.direct_routing.slots[0].slot_index == 0
    assert vocal.direct_routing.slots[0].destination_uid == 154
    assert vocal.direct_routing.slots[0].destination_name == "Stereo Out"
    assert vocal.direct_routing.slots[0].enabled is False
    assert vocal.direct_routing.slots[1].slot_index == 1
    assert vocal.direct_routing.slots[1].destination_uid == 200
    assert vocal.direct_routing.slots[1].destination_name == "GRP_DRUMS"
    assert vocal.direct_routing.slots[1].enabled is True
    assert vocal.direct_routing.slots[2].slot_index == 2
    assert vocal.direct_routing.slots[2].destination_uid == 201
    assert vocal.direct_routing.slots[2].destination_name == "GRP_PARALLEL"
    assert vocal.direct_routing.slots[2].enabled is False

    graph = build_routing_graph(sess.channels)
    id_to_name = {n.node_id: n.name for n in graph.nodes}
    vocal_edges = [e for e in graph.edges if id_to_name[e.source_id] == "Vocal"]
    assert {(id_to_name[e.target_id], e.kind, e.enabled) for e in vocal_edges} == {
        ("Stereo Out", "main", False),
        ("GRP_DRUMS", "direct", True),
        ("GRP_PARALLEL", "direct", False),
    }
    mmd = export_routing_mermaid(graph)
    assert '-.->|"main (off)"|' in mmd
    assert '-->|"direct"|' in mmd
    assert '-.->|"direct (off)"|' in mmd
    jdata = json.loads(export_routing_json(graph))
    assert any(e["kind"] == "direct" and id_to_name[e["target_id"]] == "GRP_DRUMS" for e in jdata["edges"])

    patched = patch_channel_direct_routing(
        raw,
        "Vocal",
        output_bus_enabled=True,
        summing_mode=False,
        bypassed=True,
        slot_outputs={1: 201, 2: 0},
    )
    assert len(patched) == len(raw)
    sess_p = CprSession.from_bytes(patched)
    vocal_p = next(ch for ch in sess_p.channels if ch.name == "Vocal")
    assert vocal_p.output_bus_enabled is True
    assert vocal_p.direct_routing is not None
    assert vocal_p.direct_routing.summing_mode is False
    assert vocal_p.direct_routing.bypassed is True
    assert len(vocal_p.direct_routing.slots) == 2
    assert vocal_p.direct_routing.slots[0].slot_index == 0
    assert vocal_p.direct_routing.slots[0].enabled is True
    assert vocal_p.direct_routing.slots[1].slot_index == 1
    assert vocal_p.direct_routing.slots[1].destination_uid == 201
    assert vocal_p.direct_routing.slots[1].destination_name == "GRP_PARALLEL"

    # Clearing an active (On=1) Direct Routing slot zeroes On in-place (no dangling enabled=True, destination_uid=None)
    cleared_active = patch_channel_direct_routing(raw, "Vocal", slot_outputs={1: 0})
    assert len(cleared_active) == len(raw)
    vocal_ca = next(ch for ch in CprSession.from_bytes(cleared_active).channels if ch.name == "Vocal")
    assert vocal_ca.direct_routing is not None
    assert all(sl.slot_index != 1 for sl in vocal_ca.direct_routing.slots)

    # Validation and not-found guards
    with pytest.raises(CprValidationError):
        patch_channel_direct_routing(raw, "Vocal")
    with pytest.raises(CprValidationError):
        patch_channel_direct_routing(raw, "Vocal", summing_mode=1)  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        patch_channel_direct_routing(raw, "Vocal", slot_outputs={0: 200})
    with pytest.raises(CprValidationError):
        patch_channel_direct_routing(raw, "Vocal", slot_outputs={8: 200})
    with pytest.raises(CprValidationError):
        patch_channel_direct_routing(raw, "Vocal", slot_outputs={1: -5})
    with pytest.raises(CprNotFoundError):
        patch_channel_direct_routing(raw, "NoDR", summing_mode=True)


def test_pre_filter_parsing_all_slopes_patching_and_validation() -> None:
    """Pre section Low-Cut/High-Cut filters parse and patch in-place across all 5 Cubase slopes without disturbing Pre-Gain."""
    blob = _make_input_filter_blob(
        gain_db=-3.5,
        phase_invert=True,
        low_cut_on=True,
        low_cut_hz=80.0,
        low_cut_slope_code=2,
        high_cut_on=True,
        high_cut_hz=12000.0,
        high_cut_slope_code=4,
        bypass=False,
    )
    raw = _make_mixer_project(
        [
            _make_channel_bytes("Stereo Out", 8, bus_uid=154),
            _make_channel_bytes("Kick", 1, bus_uid=200, out_uid=154, input_filter_blob=blob),
            _make_channel_bytes("NoPre", 1, bus_uid=201, out_uid=154),
        ]
    )
    sess = CprSession.from_bytes(raw)
    kick = next(ch for ch in sess.channels if ch.name == "Kick")
    assert kick.pre_filter is not None
    assert kick.pre_filter.low_cut_enabled is True
    assert kick.pre_filter.low_cut_freq_hz == pytest.approx(80.0)
    assert kick.pre_filter.low_cut_slope_db == 24
    assert kick.pre_filter.high_cut_enabled is True
    assert kick.pre_filter.high_cut_freq_hz == pytest.approx(12000.0)
    assert kick.pre_filter.high_cut_slope_db == 48
    assert kick.pre_filter.bypassed is False

    cur = raw
    for slope_db in (6, 12, 24, 36, 48):
        cur = patch_channel_pre_filter(
            cur,
            "Kick",
            low_cut_enabled=True,
            low_cut_freq_hz=110.5,
            low_cut_slope_db=slope_db,
            high_cut_enabled=False,
            high_cut_freq_hz=8500.0,
            high_cut_slope_db=slope_db,
            bypassed=(slope_db == 36),
        )
        assert len(cur) == len(raw)
        ch_p = next(ch for ch in CprSession.from_bytes(cur).channels if ch.name == "Kick")
        assert ch_p.pre_filter is not None
        assert ch_p.pre_filter.low_cut_slope_db == slope_db
        assert ch_p.pre_filter.high_cut_slope_db == slope_db
        assert ch_p.pre_filter.low_cut_freq_hz == pytest.approx(110.5)
        assert ch_p.pre_filter.high_cut_enabled is False
        assert ch_p.pre_filter.high_cut_freq_hz == pytest.approx(8500.0)
        assert ch_p.pre_filter.bypassed is (slope_db == 36)

    # Validation and not-found guards
    with pytest.raises(CprValidationError):
        patch_channel_pre_filter(raw, "Kick")
    with pytest.raises(CprValidationError):
        patch_channel_pre_filter(raw, "Kick", low_cut_freq_hz=10.0)
    with pytest.raises(CprValidationError):
        patch_channel_pre_filter(raw, "Kick", high_cut_freq_hz=40.0)
    with pytest.raises(CprValidationError):
        patch_channel_pre_filter(raw, "Kick", low_cut_freq_hz=25000.0)
    with pytest.raises(CprValidationError):
        patch_channel_pre_filter(raw, "Kick", low_cut_slope_db=18)
    with pytest.raises(CprValidationError):
        patch_channel_pre_filter(raw, "Kick", low_cut_enabled=1)  # type: ignore[arg-type]
    with pytest.raises(CprNotFoundError):
        patch_channel_pre_filter(raw, "NoPre", low_cut_enabled=True)


def test_editor_curves_direct_routing_and_prefilter_chaining_and_rollback(tmp_path: Path) -> None:
    """CprSessionEditor chains curve, Direct Routing, and Pre-filter methods with atomic rollback on error."""
    wav_path = write_placeholder_wav(tmp_path / "vox.wav", duration_sec=2.0, sample_rate=48000, channels=1, bit_depth=24)
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    b.add_audio_track("Vox").add_event(wav_path, start_sec=0.0)
    raw = b.build_bytes()
    editor = CprSessionEditor.from_bytes(raw)
    pts = (CprVolumeCurvePoint(position_samples=24000.0, gain_linear=0.5, bezier=CprVolumeCurveBezier(0.4, 0.8, 1.2)),)
    editor.set_event_volume_curve("Vox", 0, pts)
    vox_t = next(t for t in CprSession.from_bytes(editor.to_bytes()).tracks if t.name == "Vox")
    assert len(vox_t.events[0].volume_curve) == 1

    # Rollback on failure inside transactional with-block
    with pytest.raises(CprValidationError):
        with editor:
            editor.set_event_volume_curve("Vox", 0, ())
            editor.set_event_volume_curve("Vox", 0, (CprVolumeCurvePoint(position_samples=-5.0, gain_linear=1.0),))
    vox_t2 = next(t for t in CprSession.from_bytes(editor.to_bytes()).tracks if t.name == "Vox")
    assert len(vox_t2.events[0].volume_curve) == 1

    # Fluent pre-filter + direct-routing chaining on mixer project
    mix_raw = _make_mixer_project(
        [
            _make_channel_bytes("Stereo Out", 8, bus_uid=154),
            _make_channel_bytes("BusA", 2, bus_uid=200, out_uid=154),
            _make_channel_bytes(
                "Lead",
                1,
                bus_uid=300,
                out_uid=154,
                input_filter_blob=_make_input_filter_blob(),
                direct_routing=_make_direct_routing_folder(),
            ),
        ]
    )
    mix_ed = (
        CprSessionEditor.from_bytes(mix_raw)
        .set_channel_pre_filter("Lead", low_cut_enabled=True, low_cut_freq_hz=90.0, low_cut_slope_db=24)
        .set_channel_direct_routing("Lead", output_bus_enabled=False, summing_mode=True, slot_outputs={1: 200})
    )
    lead = next(ch for ch in CprSession.from_bytes(mix_ed.to_bytes()).channels if ch.name == "Lead")
    assert lead.pre_filter is not None and lead.pre_filter.low_cut_freq_hz == pytest.approx(90.0)
    assert lead.output_bus_enabled is False
    assert lead.direct_routing is not None and lead.direct_routing.slots[1].destination_name == "BusA"


def test_event_volume_curve_multi_event_promotion_and_demotion(tmp_path: Path) -> None:
    """Promoting VolumeCurveEvent around nested inline Béziers and demoting later inline classes keep 1 def per class."""
    wav_path = write_placeholder_wav(tmp_path / "multi.wav", duration_sec=6.0, sample_rate=48000, channels=1, bit_depth=24)
    b1 = CprVolumeCurveBezier(0.25, 0.75, 1.4)
    b2 = CprVolumeCurveBezier(0.6, 0.3, 0.9)
    b3 = CprVolumeCurveBezier(0.5, 0.85, 1.8)

    # Case A: Linear-only Ev0 + 2-Bézier Ev1 -> clearing Ev0 promotes Ev1 VCE without breaking Ev1's nested Bézier classref
    builder_a = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    (
        builder_a.add_audio_track("T")
        .add_event(wav_path, start_sec=0.0, length_sec=1.5, volume_curve=(OfflineVolumeCurvePoint(position_sec=0.5, gain_db=-3.0),))
        .add_event(
            wav_path,
            start_sec=2.0,
            length_sec=1.5,
            volume_curve=(
                OfflineVolumeCurvePoint(position_sec=0.2, gain_db=-6.0, bezier=b1),
                OfflineVolumeCurvePoint(position_sec=0.8, gain_db=3.0, bezier=b2),
            ),
        )
    )
    cleared_a = patch_event_volume_curve(builder_a.build_bytes(), "T", 0, ())
    assert verify_cpr_container(cleared_a, allow_legacy=False).ok
    counts_a = _inline_class_counts(cleared_a)
    assert counts_a["VolumeCurveEvent"] == 1 and counts_a["MParamEventCurveRationalBezier"] == 1
    ev0_a, ev1_a = next(t for t in CprSession.from_bytes(cleared_a).tracks if t.name == "T").events
    assert ev0_a.volume_curve == () and len(ev1_a.volume_curve) == 2
    assert ev1_a.volume_curve[1].bezier is not None and ev1_a.volume_curve[1].bezier.ctrl_x == pytest.approx(0.6, abs=1e-5)

    # Case B: 3 events (VCE+Bez on Ev0, 2×Bez on Ev1, 1×Bez on Ev2) -> 2-step strip Bez then clear Ev0
    builder_b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    (
        builder_b.add_audio_track("T")
        .add_event(wav_path, start_sec=0.0, length_sec=1.0, volume_curve=(OfflineVolumeCurvePoint(position_sec=0.3, gain_db=-2.0, bezier=b3),))
        .add_event(
            wav_path,
            start_sec=1.5,
            length_sec=1.0,
            volume_curve=(
                OfflineVolumeCurvePoint(position_sec=0.2, gain_db=-4.0, bezier=b1),
                OfflineVolumeCurvePoint(position_sec=0.6, gain_db=2.0, bezier=b2),
            ),
        )
        .add_event(wav_path, start_sec=3.0, length_sec=1.0, volume_curve=(OfflineVolumeCurvePoint(position_sec=0.4, gain_db=1.0, bezier=b3),))
    )
    raw_b = builder_b.build_bytes()
    step1 = patch_event_volume_curve(raw_b, "T", 0, (CprVolumeCurvePoint(position_samples=12000.0, gain_linear=0.5),))
    step2 = patch_event_volume_curve(step1, "T", 0, ())
    assert verify_cpr_container(step2, allow_legacy=False).ok
    counts_b = _inline_class_counts(step2)
    assert counts_b["VolumeCurveEvent"] == 1 and counts_b["MParamEventCurveRationalBezier"] == 1
    evs_b = next(t for t in CprSession.from_bytes(step2).tracks if t.name == "T").events
    assert evs_b[0].volume_curve == () and len(evs_b[1].volume_curve) == 2 and len(evs_b[2].volume_curve) == 1
    assert evs_b[2].volume_curve[0].bezier is not None and evs_b[2].volume_curve[0].bezier.weight == pytest.approx(1.8, abs=1e-5)

    # Case C (Scenario c): Empty Ev0 before curved Ev1 -> populating Ev0 demotes Ev1 inline headers cleanly (zero duplicates)
    repopulated = patch_event_volume_curve(
        step2,
        "T",
        0,
        (
            CprVolumeCurvePoint(position_samples=6000.0, gain_linear=0.75, bezier=b1),
            CprVolumeCurvePoint(position_samples=18000.0, gain_linear=1.25),
        ),
    )
    assert verify_cpr_container(repopulated, allow_legacy=False).ok
    counts_c = _inline_class_counts(repopulated)
    assert counts_c["VolumeCurveEvent"] == 1
    assert counts_c["MParamEventCurveBase"] == 1
    assert counts_c["MParamEventCurveRationalBezier"] == 1
    evs_c = next(t for t in CprSession.from_bytes(repopulated).tracks if t.name == "T").events
    assert len(evs_c[0].volume_curve) == 2 and len(evs_c[1].volume_curve) == 2 and len(evs_c[2].volume_curve) == 1


def test_event_volume_curve_precision_negative_zero_ordering_and_rfc8259_json(tmp_path: Path) -> None:
    """Verify lossless float64 gain_linear, -0.0 normalization, ordering/Bezier bounds, and strict RFC 8259 JSON."""
    wav_path = write_placeholder_wav(tmp_path / "prec.wav", duration_sec=2.0, sample_rate=48000, channels=1, bit_depth=24)
    # 1. Quiet -130 dB point survives parse -> patch -> parse without rounding to 0.0
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    (
        b.add_audio_track("Quiet", volume_db=-math.inf)
        .add_event(
            wav_path,
            start_sec=0.0,
            volume_curve=(
                OfflineVolumeCurvePoint(position_samples=1000.0, gain_db=-130.0),
                OfflineVolumeCurvePoint(position_samples=1000.0, gain_db=-6.0),  # identical pos = valid step jump
            ),
        )
    )
    # RFC 8259 JSON round-trip with -inf on track volume_db and curve gain_db
    spec = b.to_spec()
    spec_json = spec.to_json()
    assert "Infinity" not in spec_json and "NaN" not in spec_json
    assert CprSessionSpec.from_json(spec_json) == spec
    with pytest.raises(CprValidationError):
        CprSessionSpec.from_json('{"sample_rate": NaN}')
    with pytest.raises(CprValidationError):
        CprSessionSpec.from_json('{"tracks": [{"name": "A", "volume_db": -Infinity}]}')

    raw = b.build_bytes()
    ev = next(t for t in CprSession.from_bytes(raw).tracks if t.name == "Quiet").events[0]
    assert len(ev.volume_curve) == 2
    assert ev.volume_curve[0].gain_linear > 0.0 and ev.volume_curve[0].gain_db == pytest.approx(-130.0, abs=1e-2)
    rep = patch_event_volume_curve(raw, "Quiet", 0, ev.volume_curve)
    ev_rt = next(t for t in CprSession.from_bytes(rep).tracks if t.name == "Quiet").events[0]
    assert ev_rt.volume_curve[0].gain_linear == pytest.approx(db_to_linear_gain(-130.0), rel=1e-9)
    assert ev_rt.volume_curve[0].gain_db == pytest.approx(-130.0, abs=1e-2)

    # 2. -0.0 normalization produces zero phantom GDocument ARCH spans
    neg_zero_raw = patch_event_volume_curve(
        raw,
        "Quiet",
        0,
        (CprVolumeCurvePoint(position_samples=-0.0, gain_linear=-0.0, bezier=CprVolumeCurveBezier(-0.0, -0.0, 1.0)),),
    )
    hdr = parse_cpr_container(neg_zero_raw, allow_legacy=False)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    _ct, objs = collect_archive_objects(neg_zero_raw[arr_sec.payload_offset : arr_sec.end_offset])
    assert sum(1 for sp in objs.values() if sp.class_name == "GDocument") == 0

    # 3. Unsorted positions and out-of-range Bézier ctrl_x / ctrl_y rejected
    with pytest.raises(CprValidationError, match="non-decreasing"):
        patch_event_volume_curve(
            raw,
            "Quiet",
            0,
            (CprVolumeCurvePoint(48000.0, 1.0), CprVolumeCurvePoint(12000.0, 0.5)),
        )
    for bad_bez in (CprVolumeCurveBezier(-0.1, 0.5, 1.0), CprVolumeCurveBezier(1.1, 0.5, 1.0), CprVolumeCurveBezier(0.5, 1.5, 1.0)):
        with pytest.raises(CprValidationError):
            patch_event_volume_curve(raw, "Quiet", 0, (CprVolumeCurvePoint(1000.0, 1.0, bezier=bad_bez),))


def test_curves_direct_routing_prefilter_diff_audibility_and_immutable_constants(tmp_path: Path) -> None:
    """diff_cpr_sessions reports curve, Direct Routing, and Pre-filter diffs; constants stay immutable."""
    # Immutable constants check
    with pytest.raises(TypeError):
        PRE_FILTER_SLOPE_TO_DB[99] = 99  # type: ignore[index]
    with pytest.raises(TypeError):
        PRE_FILTER_DB_TO_SLOPE[99] = 99  # type: ignore[index]

    # Semantic diff check (include_records=False) for output_bus_enabled, direct_routing, pre_filter
    raw_mix = _make_mixer_project(
        [
            _make_channel_bytes("Stereo Out", 8, bus_uid=154),
            _make_channel_bytes("BusA", 2, bus_uid=200, out_uid=154),
            _make_channel_bytes(
                "Lead",
                1,
                bus_uid=300,
                out_uid=154,
                input_filter_blob=_make_input_filter_blob(),
                direct_routing=_make_direct_routing_folder(),
            ),
        ]
    )
    mut_mix = (
        CprSessionEditor.from_bytes(raw_mix)
        .set_channel_pre_filter("Lead", low_cut_enabled=True, low_cut_freq_hz=100.0)
        .set_channel_direct_routing("Lead", output_bus_enabled=False, summing_mode=True, slot_outputs={1: 200})
        .to_bytes()
    )
    diff_mix = diff_cpr_sessions(CprSession.from_bytes(raw_mix), CprSession.from_bytes(mut_mix), include_records=False)
    assert diff_mix.has_changes is True
    assert {"output_bus_enabled", "direct_routing", "pre_filter"} <= set(diff_mix.channel_changes["Lead"].keys())

    # Semantic diff check for volume_curve via track_changes
    wav_path = write_placeholder_wav(tmp_path / "d.wav", duration_sec=1.0, sample_rate=48000, channels=1, bit_depth=24)
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    b.add_audio_track("Vox").add_event(wav_path, start_sec=0.0)
    raw_v = b.build_bytes()
    mut_v = patch_event_volume_curve(raw_v, "Vox", 0, (CprVolumeCurvePoint(12000.0, 0.5),))
    diff_v = diff_cpr_sessions(CprSession.from_bytes(raw_v), CprSession.from_bytes(mut_v), include_records=False)
    assert diff_v.has_changes is True and "events" in diff_v.track_changes["Vox"]

    # Audibility & solo propagation with output_bus_enabled=False and Direct Routing Slots 2..8
    ch_out = CprChannel(0, "Stereo Out", channel_type="output", bus_uid=154)
    ch_grp_muted = CprChannel(1, "MutedGrp", channel_type="group", bus_uid=200, output_bus_uid=154, muted=True)
    ch_grp_live = CprChannel(2, "LiveGrp", channel_type="group", bus_uid=201, output_bus_uid=154)
    ch_off = CprChannel(3, "Disconnected", channel_type="audio", bus_uid=300, output_bus_uid=154, output_bus_enabled=False)
    ch_dr_on = CprChannel(
        4,
        "ViaDirect",
        channel_type="audio",
        bus_uid=301,
        output_bus_uid=200,
        output_bus_enabled=False,
        soloed=True,
        direct_routing=CprDirectRouting(
            summing_mode=True,
            bypassed=False,
            slots=(CprDirectRoutingSlot(1, enabled=True, destination_uid=201),),
        ),
    )
    ch_dr_byp = CprChannel(
        5,
        "BypassedDR",
        channel_type="audio",
        bus_uid=302,
        output_bus_uid=200,
        direct_routing=CprDirectRouting(
            summing_mode=True,
            bypassed=True,
            slots=(CprDirectRoutingSlot(1, enabled=True, destination_uid=201),),
        ),
    )
    chs = (ch_out, ch_grp_muted, ch_grp_live, ch_off, ch_dr_on, ch_dr_byp)
    trks = tuple(CprTrack(c.index, c.name, 0, channel_index=c.index) for c in chs)
    assert is_track_audible(trks[4], trks, chs) is True  # Soloed audio -> active Direct Routing -> LiveGrp -> Out
    assert is_track_audible(trks[2], trks, chs) is True  # LiveGrp downstream of solo via Direct Routing
    assert is_track_audible(trks[0], trks, chs) is True  # Stereo Out downstream of solo via LiveGrp
    assert is_track_audible(trks[3], trks, (ch_out, ch_off)) is False  # output_bus_enabled=False with no direct slots
    assert is_track_audible(trks[5], trks, (ch_out, ch_grp_muted, ch_grp_live, ch_dr_byp)) is False  # Main muted & DR bypassed

    # Parallel Direct Routing diamond reconverging onto a shared bus whose downstream output is muted -> False
    d_out = CprChannel(0, "Out", channel_type="output", bus_uid=154, muted=True)
    d_stem = CprChannel(1, "StemBus", channel_type="group", bus_uid=210, output_bus_uid=154)
    d_a = CprChannel(2, "GrpA", channel_type="group", bus_uid=211, output_bus_uid=210)
    d_b = CprChannel(3, "GrpB", channel_type="group", bus_uid=212, output_bus_uid=210)
    d_vox = CprChannel(
        4,
        "ParallelVox",
        channel_type="audio",
        bus_uid=310,
        output_bus_uid=211,
        direct_routing=CprDirectRouting(
            summing_mode=True,
            bypassed=False,
            slots=(CprDirectRoutingSlot(1, enabled=True, destination_uid=212),),
        ),
    )
    d_chs = (d_out, d_stem, d_a, d_b, d_vox)
    d_trks = tuple(CprTrack(c.index, c.name, 0, channel_index=c.index) for c in d_chs)
    assert is_track_audible(d_trks[4], d_trks, d_chs) is False
