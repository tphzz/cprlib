"""Unit tests for mixer Pre-Gain, Mute/Solo, Sends, Link Groups, routing graphs, and in-place patchers."""

from __future__ import annotations

import json
import math
import struct

import pytest

from cprlib import (
    CprChannel,
    CprCorruptFileError,
    CprNotFoundError,
    CprRecord,
    CprSend,
    CprSession,
    CprTrack,
    CprUnsupportedVersionError,
    CprValidationError,
    build_routing_graph,
    db_to_pre_gain_raw,
    diff_cpr_records,
    diff_cpr_sessions,
    export_routing_json,
    export_routing_mermaid,
    is_track_audible,
    pan_to_panner_blob,
    panner_blob_to_pan,
    patch_channel_pan,
    patch_channel_phase,
    patch_channel_pre_gain,
    patch_channel_routing,
    pre_gain_raw_to_db,
    verify_cpr_container,
)
from cprlib.constants import (
    CPR_PRE_GAIN_CENTER_RAW,
    CPR_PRE_GAIN_MAX_DB,
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_INT64_ARRAY,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_SUBTYPE_STRING_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
)
from cprlib.lowlevel import rebuild_rif2_container, serialize_record, serialize_record_sequence


def _make_input_filter_blob(gain_db: float = 0.0, phase_invert: bool = False) -> bytes:
    """Build a synthetic 11-entry ``InputFilter/audioComponent`` blob (1544 bytes)."""
    params = [
        ("input", 0, gain_db),
        ("phaseinvert", 1, 1.0 if phase_invert else 0.0),
        ("lowcuton", 2, 0.0),
        ("lowcutfreq", 3, 20.0),
        ("highcuton", 4, 0.0),
        ("highcutfreq", 5, 20000.0),
        ("bypass", 6, 0.0),
        ("active", 7, 0.0),
        ("lowcutslope", 9, 1.0),
        ("highcutslope", 10, 1.0),
        ("fastparamchange", 8, 0.0),
    ]
    out = bytearray(struct.pack("<I", 0x00000630))
    for name, pid, val in params:
        raw_name = name.encode("ascii").ljust(128, b"\x00")
        out.extend(raw_name)
        out.extend(struct.pack("<Id", pid, val))
    return bytes(out)


def _make_send_slot(
    *,
    enabled: bool,
    pre_fader: bool,
    level_db: float,
    dest_uid: int,
) -> tuple[CprRecord, ...]:
    items: list[CprRecord] = []
    if enabled:
        items.append(CprRecord("On", REC_TYPE_INT64, 1))
    if pre_fader:
        items.append(CprRecord("Pre", REC_TYPE_INT64, 1))
    items.append(
        CprRecord(
            "Volume",
            REC_TYPE_CONTAINER,
            (
                CprRecord("Value", REC_TYPE_FLOAT64, 13245.7890625),
                CprRecord("AnchorValue", REC_TYPE_FLOAT64, level_db),
            ),
            REC_SUBTYPE_OBJECT,
        )
    )
    items.append(
        CprRecord(
            "Output",
            REC_TYPE_CONTAINER,
            (CprRecord("Value", REC_TYPE_INT64, dest_uid),),
            REC_SUBTYPE_OBJECT,
        )
    )
    items.append(CprRecord("OldOn", REC_TYPE_INT64, 0))
    return tuple(items)


def _make_channel_bytes(
    name: str,
    ch_type: int,
    *,
    bus_uid: int | None = None,
    in_uid: int | None = None,
    out_uid: int | None = None,
    pre_gain_db: float = 0.0,
    phase_invert: bool = False,
    muted: bool = False,
    soloed: bool = False,
    pan: float = 0.0,
    vca_group: str | None = None,
    vca_ctrl: str | None = None,
    sends: tuple[tuple[CprRecord, ...], ...] = (),
    include_panner: bool = True,
    panner_blob: bytes | None = None,
    include_phase: bool = True,
) -> bytes:
    recs: list[CprRecord] = [
        CprRecord(
            "Name",
            REC_TYPE_CONTAINER,
            (CprRecord("String", REC_TYPE_STRING, name),),
            REC_SUBTYPE_OBJECT,
        ),
        CprRecord("Type", REC_TYPE_INT64, ch_type),
        CprRecord(
            "Volume",
            REC_TYPE_CONTAINER,
            (
                CprRecord("Value", REC_TYPE_FLOAT64, 25856.0),
                CprRecord("AnchorValue", REC_TYPE_FLOAT64, 0.0),
            ),
            REC_SUBTYPE_OBJECT,
        ),
        CprRecord(
            "InputGain",
            REC_TYPE_CONTAINER,
            (CprRecord("Value", REC_TYPE_FLOAT64, db_to_pre_gain_raw(pre_gain_db)),),
            REC_SUBTYPE_OBJECT,
        ),
        CprRecord(
            "InputFilter",
            REC_TYPE_CONTAINER,
            (
                CprRecord(
                    "audioComponent",
                    REC_TYPE_CONTAINER,
                    _make_input_filter_blob(pre_gain_db, phase_invert),
                    REC_SUBTYPE_BLOB,
                ),
            ),
            REC_SUBTYPE_OBJECT,
        ),
    ]
    if include_phase:
        recs.append(CprRecord("InputPhase", REC_TYPE_INT64, 1 if phase_invert else 0))
    if muted:
        recs.append(CprRecord("SoloFlag", REC_TYPE_INT64, 1))
    if soloed:
        recs.append(CprRecord("Solo", REC_TYPE_INT64, 1))
    if include_panner:
        tpl = (
            panner_blob
            if panner_blob is not None
            else pan_to_panner_blob(pan, template_blob=struct.pack("<ffIII", 0.5, 0.5, 4, 2, 0))
        )
        recs.append(
            CprRecord(
                "Panner",
                REC_TYPE_CONTAINER,
                (CprRecord("audioComponent", REC_TYPE_CONTAINER, tpl, REC_SUBTYPE_BLOB),),
                REC_SUBTYPE_OBJECT,
            )
        )
    if bus_uid is not None:
        recs.append(
            CprRecord(
                "OwnInputBus",
                REC_TYPE_CONTAINER,
                (
                    CprRecord("Bus UID", REC_TYPE_INT64, bus_uid),
                    CprRecord("Name", REC_TYPE_STRING, name),
                    CprRecord(
                        "Input Arrangement",
                        REC_TYPE_CONTAINER,
                        (CprRecord("Type", REC_TYPE_CONTAINER, (1, 2), REC_SUBTYPE_INT64_ARRAY),),
                        REC_SUBTYPE_OBJECT,
                    ),
                ),
                REC_SUBTYPE_OBJECT,
            )
        )
    if in_uid is not None:
        recs.append(
            CprRecord(
                "InputBusValue", REC_TYPE_CONTAINER, (CprRecord("Value", REC_TYPE_INT64, in_uid),), REC_SUBTYPE_OBJECT
            )
        )
    if out_uid is not None:
        recs.append(
            CprRecord(
                "OutputBusValue", REC_TYPE_CONTAINER, (CprRecord("Value", REC_TYPE_INT64, out_uid),), REC_SUBTYPE_OBJECT
            )
        )
    if vca_group is not None:
        recs.append(CprRecord("GroupName", REC_TYPE_STRING, vca_group))
    if vca_ctrl is not None:
        recs.append(CprRecord("GroupToControl", REC_TYPE_STRING, vca_ctrl))
    if sends:
        recs.append(
            CprRecord(
                "SendFolder",
                REC_TYPE_CONTAINER,
                (CprRecord("Slot", REC_TYPE_CONTAINER, sends, REC_SUBTYPE_RECORD_ARRAY),),
                REC_SUBTYPE_OBJECT,
            )
        )
    return serialize_record_sequence(recs)


def _make_channel_link_bytes() -> bytes:
    rec = CprRecord(
        "ChannelLink",
        REC_TYPE_CONTAINER,
        (
            CprRecord(
                "groups",
                REC_TYPE_CONTAINER,
                (
                    (
                        CprRecord("id", REC_TYPE_STRING, "Group 1"),
                        CprRecord("incVersion", REC_TYPE_INT64, 2),
                        CprRecord("includes", REC_TYPE_CONTAINER, ("routing", "inserts"), REC_SUBTYPE_STRING_ARRAY),
                        CprRecord("name", REC_TYPE_STRING, "LINK_DRUMS"),
                    ),
                ),
                REC_SUBTYPE_RECORD_ARRAY,
            ),
        ),
        REC_SUBTYPE_OBJECT,
    )
    return b"\x00\x00" + serialize_record(rec) + b"\x00\x00"


def _root_payload(name: str, cls_name: str) -> bytes:
    nb = name.encode("ascii")
    cb = cls_name.encode("ascii")
    return struct.pack(">I", len(nb)) + nb + struct.pack(">I", len(cb)) + cb


def _build_mixer_project(
    channels_blobs: list[bytes],
    *,
    include_links: bool = True,
) -> bytes:
    arr = b"\x00\x00" + b"\x00\x00".join(channels_blobs)
    dev = _make_channel_link_bytes() if include_links else b"\x00" * 16
    sections = [
        ("ROOT", _root_payload("Arrangement1", "PArrangement")),
        ("ARCH", arr),
        ("ROOT", _root_payload("Devices", "FAttributes")),
        ("ARCH", dev),
    ]
    return rebuild_rif2_container(sections)


def test_pre_gain_and_panner_unit_conversions_and_validation() -> None:
    """Verify exact Pre-Gain dB/raw math and balance-panner 20-byte blob preservation."""
    assert pre_gain_raw_to_db(CPR_PRE_GAIN_CENTER_RAW) == 0.0
    assert db_to_pre_gain_raw(0.0) == CPR_PRE_GAIN_CENTER_RAW
    raw_45 = db_to_pre_gain_raw(4.5)
    assert raw_45 == 17914.197265625
    decoded_45 = pre_gain_raw_to_db(raw_45)
    assert decoded_45 is not None and round(decoded_45, 3) == 4.5
    assert pre_gain_raw_to_db(math.nan) is None
    assert pre_gain_raw_to_db(True) is None  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        db_to_pre_gain_raw(math.inf)
    with pytest.raises(ValueError, match="finite"):
        db_to_pre_gain_raw(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        pan_to_panner_blob(False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="8 bytes"):
        pan_to_panner_blob(0.0, template_blob=b"\x00\x00")
    assert panner_blob_to_pan(b"\x00" * 16) is None
    assert panner_blob_to_pan(struct.pack("<ff", 2.5, 0.5)) is None

    tpl = struct.pack("<ffIII", 0.5, 0.5, 4, 2, 0)
    l50 = pan_to_panner_blob(-0.5, template_blob=tpl)
    assert len(l50) == 20
    assert struct.unpack("<ffIII", l50) == (0.25, 0.5, 4, 2, 0)
    assert panner_blob_to_pan(l50) == (-0.5, 0.25, 0.5)
    for target in (-1.0, -0.5, 0.0, 0.5, 1.0):
        res = panner_blob_to_pan(pan_to_panner_blob(target, template_blob=tpl))
        assert res is not None and res[0] == target


def test_mixer_sends_mute_solo_link_groups_audibility_and_routing_graph() -> None:
    """Verify sends (post/pre/bypassed), Mute/Solo, Link Groups, audibility, and routing graph export."""
    sends = (
        _make_send_slot(enabled=True, pre_fader=False, level_db=-12.0, dest_uid=46),
        _make_send_slot(enabled=False, pre_fader=True, level_db=-6.0, dest_uid=46),
        _make_send_slot(enabled=False, pre_fader=False, level_db=0.0, dest_uid=0),
    )
    data = _build_mixer_project(
        [
            _make_channel_bytes(
                "Kick",
                1,
                bus_uid=30,
                in_uid=10,
                out_uid=41,
                pre_gain_db=4.5,
                muted=True,
                vca_group="Group 1",
                sends=sends,
            ),
            _make_channel_bytes(
                "Snare", 1, bus_uid=31, in_uid=10, out_uid=41, phase_invert=True, soloed=True, vca_group="Group 1"
            ),
            _make_channel_bytes("Drums Bus", 2, bus_uid=41, out_uid=50),
            _make_channel_bytes("FX Verb", 6, bus_uid=46, out_uid=50),
            _make_channel_bytes("Drums VCA", 19, vca_ctrl="Group 1"),
            _make_channel_bytes("Stereo Out", 8, bus_uid=50, soloed=True),
        ]
    )
    session = CprSession.from_bytes(data)

    kick = session.channel("Kick")
    snare = session.channel("Snare")
    assert kick.pre_gain_db == 4.5 and kick.muted is True and kick.soloed is False
    assert snare.phase_invert is True and snare.muted is False and snare.soloed is True
    assert len(kick.sends) == 2
    assert kick.sends[0].enabled is True and kick.sends[0].pre_fader is False
    assert kick.sends[0].level_db == -12.0 and kick.sends[0].destination_name == "FX Verb"
    assert kick.sends[1].enabled is False and kick.sends[1].pre_fader is True
    assert kick.sends[1].level_db == -6.0 and kick.sends[1].destination_name == "FX Verb"

    assert len(session.link_groups) == 1
    lg = session.link_groups[0]
    assert lg.group_id == "Group 1" and lg.name == "LINK_DRUMS"
    assert lg.includes == ("routing", "inserts")
    assert lg.member_channel_indices == (0, 1) and lg.vca_channel_indices == (4,)

    t_kick = CprTrack(0, "Kick", 0, channel_index=0)
    t_snare = CprTrack(1, "Snare", 0, channel_index=1)
    t_bus = CprTrack(2, "Drums Bus", 0, channel_index=2)
    t_fx = CprTrack(3, "FX Verb", 0, channel_index=3)
    t_vca = CprTrack(4, "Drums VCA", 0, channel_index=4)
    all_t = (t_kick, t_snare, t_bus, t_fx, t_vca)
    assert is_track_audible(t_kick, all_t, session.channels) is False
    assert is_track_audible(t_snare, all_t, session.channels) is True
    assert is_track_audible(t_bus, all_t, session.channels) is True
    assert is_track_audible(t_fx, all_t, session.channels) is False
    assert is_track_audible(t_vca, all_t, session.channels) is False

    graph = build_routing_graph(session.channels)
    assert len(graph.nodes) == 5  # VCA excluded
    assert any(e.kind == "main" and e.source_id == "ch_0" and e.target_id == "ch_2" for e in graph.edges)
    assert any(e.kind == "send" and e.source_id == "ch_0" and e.target_id == "ch_3" and e.enabled for e in graph.edges)
    mermaid = export_routing_mermaid(graph)
    assert mermaid.startswith("flowchart LR\n")
    assert "send post, -12.0 dB" in mermaid
    assert "send pre, -6.0 dB, off" in mermaid
    parsed_json = json.loads(export_routing_json(graph))
    assert len(parsed_json["nodes"]) == 5 and len(parsed_json["edges"]) == 6
    assert json.loads(session.to_json())["link_groups"][0]["name"] == "LINK_DRUMS"


def test_in_place_mixer_patchers_round_trip_and_blob_diffing() -> None:
    """Verify routing, Pre-Gain, Phase, and Pan in-place patchers preserve file size and sync DSP blobs."""
    original = _build_mixer_project(
        [
            _make_channel_bytes(
                "Kick", 1, bus_uid=30, in_uid=10, out_uid=50, pre_gain_db=0.0, phase_invert=False, pan=0.0
            ),
            _make_channel_bytes("Drums Bus", 2, bus_uid=41, out_uid=50),
            _make_channel_bytes("Stereo Out", 8, bus_uid=50),
        ]
    )
    patched = patch_channel_routing(original, "Kick", output_bus_uid=41, input_bus_uid=0)
    patched = patch_channel_pre_gain(patched, "Kick", 4.5)
    patched = patch_channel_phase(patched, "Kick", True)
    patched = patch_channel_pan(patched, "Kick", -0.5)

    assert len(patched) == len(original)
    assert verify_cpr_container(patched, allow_legacy=False).ok

    s_orig = CprSession.from_bytes(original)
    s_new = CprSession.from_bytes(patched)
    ch = s_new.channel("Kick")
    assert ch.output_bus_uid == 41 and ch.output_bus_name == "Drums Bus"
    assert ch.input_bus_uid is None
    assert ch.pre_gain_db == 4.5
    assert ch.phase_invert is True
    assert ch.pan == -0.5 and ch.pan_left == 0.25 and ch.pan_right == 0.5

    rec_diffs = diff_cpr_records(original, patched)
    paths = {d.path for d in rec_diffs}
    assert "OutputBusValue/Value" in paths
    assert "InputBusValue/Value" in paths
    assert "InputGain/Value" in paths
    assert "InputPhase" in paths
    assert "InputFilter/audioComponent" in paths
    assert "Panner/audioComponent" in paths

    sdiff = diff_cpr_sessions(s_orig, s_new, include_records=True)
    assert "pre_gain_db" in sdiff.channel_changes["Kick"]
    assert "phase_invert" in sdiff.channel_changes["Kick"]
    assert "pan" in sdiff.channel_changes["Kick"]
    assert "input_bus_uid" in sdiff.channel_changes["Kick"]
    assert "output_bus_uid" in sdiff.channel_changes["Kick"]


def test_in_place_mixer_patchers_validation_ambiguity_and_error_paths() -> None:
    """Reject ambiguous names, invalid types/ranges, missing records, short blobs, and legacy containers."""
    dup = _build_mixer_project(
        [
            _make_channel_bytes("Guitar", 1, bus_uid=30, out_uid=50),
            _make_channel_bytes(
                "Guitar", 1, bus_uid=31, out_uid=50, include_phase=False, panner_blob=b"\x00\x00\x00\x00"
            ),
            _make_channel_bytes("Stereo Out", 8, bus_uid=50),
        ]
    )
    with pytest.raises(CprValidationError, match="Ambiguous"):
        patch_channel_routing(dup, "Guitar", output_bus_uid=0)
    ok_disambig = patch_channel_routing(dup, "Guitar", output_bus_uid=0, channel_index=0)
    assert CprSession.from_bytes(ok_disambig).channels[0].output_bus_uid is None

    with pytest.raises(CprValidationError, match="expected"):
        patch_channel_routing(dup, "Stereo Out", output_bus_uid=0, channel_index=0)
    with pytest.raises(CprNotFoundError, match="not found"):
        patch_channel_routing(dup, "Missing", output_bus_uid=0)
    with pytest.raises(CprValidationError, match="At least one"):
        patch_channel_routing(dup, "Stereo Out")
    with pytest.raises(CprValidationError, match="non-negative"):
        patch_channel_routing(dup, "Stereo Out", output_bus_uid=True)
    with pytest.raises(CprValidationError, match="within"):
        patch_channel_pre_gain(dup, "Guitar", CPR_PRE_GAIN_MAX_DB + 1.0, channel_index=0)
    with pytest.raises(CprValidationError, match="real number"):
        patch_channel_pre_gain(dup, "Guitar", True, channel_index=0)
    with pytest.raises(CprValidationError, match="bool"):
        patch_channel_phase(dup, "Guitar", 1, channel_index=0)  # type: ignore[arg-type]
    with pytest.raises(CprNotFoundError, match="InputPhase"):
        patch_channel_phase(dup, "Guitar", True, channel_index=1)
    with pytest.raises(CprValidationError, match="within"):
        patch_channel_pan(dup, "Guitar", 1.5, channel_index=0)
    with pytest.raises(CprValidationError, match="not a supported 20-byte"):
        patch_channel_pan(dup, "Guitar", 0.0, channel_index=1)

    surround = _build_mixer_project(
        [_make_channel_bytes("Surround", 1, bus_uid=30, out_uid=50, panner_blob=b"\x00" * 64)]
    )
    with pytest.raises(CprValidationError, match="not a supported 20-byte"):
        patch_channel_pan(surround, "Surround", 0.0)

    bad_if_recs = serialize_record_sequence(
        [
            CprRecord("Name", REC_TYPE_CONTAINER, (CprRecord("String", REC_TYPE_STRING, "BadIF"),), REC_SUBTYPE_OBJECT),
            CprRecord("Type", REC_TYPE_INT64, 1),
            CprRecord(
                "InputGain", REC_TYPE_CONTAINER, (CprRecord("Value", REC_TYPE_FLOAT64, 16383.5),), REC_SUBTYPE_OBJECT
            ),
            CprRecord("InputPhase", REC_TYPE_INT64, 0),
            CprRecord(
                "InputFilter",
                REC_TYPE_CONTAINER,
                (CprRecord("audioComponent", REC_TYPE_CONTAINER, b"\x00" * 12, REC_SUBTYPE_BLOB),),
                REC_SUBTYPE_OBJECT,
            ),
        ]
    )
    bad_if_proj = _build_mixer_project([bad_if_recs])
    with pytest.raises(CprCorruptFileError, match="Unsupported InputFilter"):
        patch_channel_pre_gain(bad_if_proj, "BadIF", 3.0)
    with pytest.raises(CprCorruptFileError, match="Unsupported InputFilter"):
        patch_channel_phase(bad_if_proj, "BadIF", True)

    empty_proj = _build_mixer_project([], include_links=False)
    with pytest.raises(CprNotFoundError, match="no mixer channels"):
        patch_channel_routing(empty_proj, "Any", output_bus_uid=0, channel_index=0)

    legacy = b"RIFF" + struct.pack(">I", 4) + b"NUND"
    with pytest.raises(CprUnsupportedVersionError):
        patch_channel_pan(legacy, "Guitar", 0.0)


def test_audibility_transitive_solo_muted_chains_cycles_and_self_uid() -> None:
    """Verify BFS solo propagation, muted intermediate busses, cycles, and output_bus_self_uid."""
    ch_snare = CprChannel(0, "Snare", channel_type="audio", bus_uid=10, output_bus_uid=20, soloed=True)
    ch_drums = CprChannel(
        1,
        "Drums",
        channel_type="group",
        output_bus_self_uid=20,
        output_bus_uid=50,
        sends=(CprSend(0, enabled=True, pre_fader=False, level_db=-6.0, destination_id=30),),
    )
    ch_fx = CprChannel(2, "FX", channel_type="fx", bus_uid=30, output_bus_uid=40)
    ch_fx_sub = CprChannel(3, "FX Sub", channel_type="group", bus_uid=40, output_bus_uid=50)
    ch_out = CprChannel(4, "Out", channel_type="output", bus_uid=50)
    chs = (ch_snare, ch_drums, ch_fx, ch_fx_sub, ch_out)
    tracks = tuple(CprTrack(c.index, c.name, 0, channel_index=c.index) for c in chs)
    for t in tracks:
        assert is_track_audible(t, tracks, chs) is True

    # Muting intermediate Drums bus silences Snare and cuts transitive solo reachability to FX / FX Sub
    muted_chs = (
        ch_snare,
        CprChannel(
            1,
            "Drums",
            channel_type="group",
            output_bus_self_uid=20,
            output_bus_uid=50,
            muted=True,
            sends=ch_drums.sends,
        ),
        ch_fx,
        ch_fx_sub,
        ch_out,
    )
    assert is_track_audible(tracks[0], tracks, muted_chs) is False
    assert is_track_audible(tracks[2], tracks, muted_chs) is False
    assert is_track_audible(tracks[3], tracks, muted_chs) is False

    # Cycle protection (Bus A -> Bus B -> Bus A) must terminate cleanly
    cyc_a = CprChannel(0, "Bus A", channel_type="group", bus_uid=100, output_bus_uid=101)
    cyc_b = CprChannel(1, "Bus B", channel_type="group", bus_uid=101, output_bus_uid=100)
    cyc_tracks = (CprTrack(0, "Bus A", 0, channel_index=0), CprTrack(1, "Bus B", 0, channel_index=1))
    assert is_track_audible(cyc_tracks[0], cyc_tracks, (cyc_a, cyc_b)) is True


def test_link_group_decoys_diffing_and_routing_graph_escaping() -> None:
    """Verify decoy ChannelLink resilience, link_group_changes diff, and Mermaid escaping/dedup."""
    empty_link = serialize_record(
        CprRecord(
            "ChannelLink",
            REC_TYPE_CONTAINER,
            (CprRecord("groups", REC_TYPE_CONTAINER, (), REC_SUBTYPE_RECORD_ARRAY),),
            REC_SUBTYPE_OBJECT,
        )
    )
    arr = b"\x00\x00" + _make_channel_bytes(
        'Synth <Lead> & "FX"',
        1,
        bus_uid=30,
        out_uid=99,
        sends=(_make_send_slot(enabled=True, pre_fader=True, level_db=-3.0, dest_uid=99),),
    )
    dev_with_decoy = b"\x00\x00" + empty_link + b"\x00\x00" + _make_channel_link_bytes()
    with_links = rebuild_rif2_container(
        [
            ("ROOT", _root_payload("Arrangement1", "PArrangement")),
            ("ARCH", arr),
            ("ROOT", _root_payload("Devices", "FAttributes")),
            ("ARCH", dev_with_decoy),
        ]
    )
    without_dev = rebuild_rif2_container([("ROOT", _root_payload("Arrangement1", "PArrangement")), ("ARCH", arr)])
    empty_dev = rebuild_rif2_container(
        [
            ("ROOT", _root_payload("Arrangement1", "PArrangement")),
            ("ARCH", arr),
            ("ROOT", _root_payload("Devices", "FAttributes")),
            ("ARCH", b"\x00\x00" + empty_link),
        ]
    )

    s_links = CprSession.from_bytes(with_links)
    s_no_dev = CprSession.from_bytes(without_dev)
    s_empty_dev = CprSession.from_bytes(empty_dev)
    assert len(s_links.link_groups) == 1 and s_links.link_groups[0].name == "LINK_DRUMS"
    assert s_no_dev.link_groups == ()
    sdiff = diff_cpr_sessions(s_empty_dev, s_links, include_records=False)
    assert not sdiff.info_changes and not sdiff.channel_changes
    assert "Group 1" in sdiff.link_group_changes
    assert sdiff.has_changes is True

    graph = s_links.routing_graph()
    assert sum(1 for n in graph.nodes if n.node_id == "bus_99") == 1
    mermaid = export_routing_mermaid(graph)
    assert "&lt;Lead&gt; &amp; #quot;FX#quot;" in mermaid
    assert '-.->|"send pre, -3.0 dB"|' in mermaid
