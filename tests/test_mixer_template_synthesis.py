"""Synthetic tests for Group/FX/VCA channels, Sends, VST3 Inserts, Master, Palette, and Ordering."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cprlib import (
    CprNotFoundError,
    CprSession,
    CprSessionBuilder,
    CprSessionEditor,
    CprSessionSpec,
    CprValidationError,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineFolderRequest,
    OfflineFxChannelRequest,
    OfflineGroupChannelRequest,
    OfflineInsertSpec,
    OfflineLinkGroupRequest,
    OfflineMasterChannelSpec,
    OfflineSendSpec,
    OfflineVcaFaderRequest,
    build_offline_cpr_bytes,
    decode_insert_state,
    verify_cpr_container,
)
from cprlib.lowlevel import (
    collect_archive_objects,
    encode_trackcontrol_vst3_state,
    find_arch_section,
    locate_track_id_map,
    normalize_vst3_uid,
    parse_cpr_container,
    scan_arrangement_structure,
)


def test_zero_donor_group_fx_vca_and_tggf_folder_link_round_trip() -> None:
    """Group (with tGgF folder link), FX, and nested VCA Faders synthesize and round-trip cleanly."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=32, is_float=True, bpm=125.5, author="Test")
    b.add_link_group("Group 1", "ALL-VCA")
    b.add_link_group("Group 2", "DRM-VCA")
    b.add_link_group("Group 3", "KIK-VCA")
    b.add_vca_fader("ALL-VCA", controls_group="Group 1")
    b.add_vca_fader("DRM-VCA", controls_group="Group 2", vca_group="Group 1")

    kik_fld = b.add_folder("KIK", color_index=2, expanded=True)
    b.add_group_channel(
        "KIK",
        channels=2,
        folder=kik_fld,
        link_to_folder=True,
        output_bus="cKIK",
        volume_db=-1.5,
        pre_gain_db=2.0,
        pan=-0.25,
        phase_invert=True,
        color_index=2,
        vca_group="Group 3",
    )
    b.add_vca_fader("KIK-VCA", controls_group="Group 3", folder=kik_fld, volume_db=-2.0, vca_group="Group 2")
    b.add_audio_track("Kick_In", channels=1, folder=kik_fld, output_bus="KIK", muted=True, vca_group="Group 3")

    b.add_group_channel("cKIK", channels=2, output_bus="Stereo Out", muted=True)
    fx_fld = b.add_folder("FXRV", color_index=5)
    b.add_fx_channel("RV-PLT", channels=2, folder=fx_fld, output_bus="Stereo Out", volume_db=-6.0, color_index=5)

    raw = b.build_bytes()
    check = verify_cpr_container(raw, allow_legacy=False)
    assert check.ok, check.errors

    sess = CprSession.from_bytes(raw)
    tree = sess.folder_tree()
    assert [f.name for f in tree] == ["KIK", "FXRV"]
    kik_node = next(n for n in tree if n.name == "KIK")
    fx_node = next(n for n in tree if n.name == "FXRV")
    assert kik_node.has_group_channel is True
    assert kik_node.group_track_index == sess.track("KIK").index
    assert kik_node.group_channel_index == sess.channel("KIK").index
    assert fx_node.has_group_channel is False
    assert fx_node.group_track_index is None
    assert fx_node.group_channel_index is None

    ch_by_name = {c.name: c for c in sess.channels}
    assert ch_by_name["KIK"].channel_type == "group"
    assert ch_by_name["KIK"].channel_width == 2
    assert ch_by_name["KIK"].volume_db == pytest.approx(-1.5, abs=0.02)
    assert ch_by_name["KIK"].pre_gain_db == pytest.approx(2.0, abs=0.02)
    assert ch_by_name["KIK"].pan == pytest.approx(-0.25, abs=0.02)
    assert ch_by_name["KIK"].phase_invert is True
    assert ch_by_name["KIK"].vca_group == "Group 3"
    assert ch_by_name["KIK"].output_bus_name == "cKIK"

    assert ch_by_name["cKIK"].channel_type == "group"
    assert ch_by_name["cKIK"].muted is True
    assert ch_by_name["Kick_In"].muted is True
    assert ch_by_name["Kick_In"].output_bus_name == "KIK"

    assert ch_by_name["RV-PLT"].channel_type == "fx"
    assert ch_by_name["RV-PLT"].volume_db == pytest.approx(-6.0, abs=0.02)

    assert ch_by_name["ALL-VCA"].channel_type == "vca"
    assert ch_by_name["ALL-VCA"].vca_controls_group == "Group 1"
    assert ch_by_name["DRM-VCA"].vca_group == "Group 1"
    assert ch_by_name["KIK-VCA"].vca_controls_group == "Group 3"
    assert ch_by_name["KIK-VCA"].vca_group == "Group 2"
    assert ch_by_name["KIK-VCA"].volume_db == pytest.approx(-2.0, abs=0.02)

    assert {lg.group_id: lg.name for lg in sess.link_groups} == {
        "Group 1": "ALL-VCA",
        "Group 2": "DRM-VCA",
        "Group 3": "KIK-VCA",
    }
    assert [v.name for v in sess.vcas_for_track(sess.track("KIK"))] == ["KIK-VCA"]


def test_tggf_folder_link_resolves_differently_named_group_channel() -> None:
    """tGgF folder-to-group links expose exact group_track_index and group_channel_index even when names differ."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    drums_fld = b.add_folder("DRUMS")
    b.add_group_channel("DRUMS_BUS", channels=2, folder=drums_fld, link_to_folder=True, output_bus="Stereo Out")
    kick_fld = b.add_folder("KICK", parent=drums_fld)
    b.add_group_channel("KICK_SUB", channels=2, folder=kick_fld, link_to_folder=True, output_bus="DRUMS_BUS")
    b.add_audio_track("Kick_In", channels=1, folder=kick_fld, output_bus="KICK_SUB")
    b.add_folder("PLAIN_FOLDER")

    raw = b.build_bytes()
    assert verify_cpr_container(raw, allow_legacy=False).ok
    sess = CprSession.from_bytes(raw)
    tree = sess.folder_tree()
    assert [f.name for f in tree] == ["DRUMS", "PLAIN_FOLDER"]

    drums_node = tree[0]
    drums_trk = sess.track("DRUMS_BUS")
    drums_ch = sess.channel("DRUMS_BUS")
    assert drums_node.has_group_channel is True
    assert drums_node.group_track_index == drums_trk.index
    assert drums_node.group_channel_index == drums_ch.index

    assert len(drums_node.children) == 1
    kick_node = drums_node.children[0]
    kick_trk = sess.track("KICK_SUB")
    kick_ch = sess.channel("KICK_SUB")
    assert kick_node.has_group_channel is True
    assert kick_node.group_track_index == kick_trk.index
    assert kick_node.group_channel_index == kick_ch.index

    plain_node = tree[1]
    assert plain_node.has_group_channel is False
    assert plain_node.group_track_index is None
    assert plain_node.group_channel_index is None

    arr_sec = find_arch_section(sess.header, "Arrangement1")
    assert arr_sec is not None
    _t_spans, f_spans = scan_arrangement_structure(raw[arr_sec.payload_offset : arr_sec.end_offset])
    f_by_name = {fs.name: fs for fs in f_spans}
    assert f_by_name["DRUMS"].group_track_ref == drums_trk.offset - arr_sec.payload_offset - 8
    assert f_by_name["KICK"].group_track_ref == kick_trk.offset - arr_sec.payload_offset - 8
    assert f_by_name["PLAIN_FOLDER"].group_track_ref is None


def test_forward_output_bus_and_send_routing_across_arbitrary_order() -> None:
    """Output buses and sends resolve cleanly to Group/FX buses declared later in the session."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)

    vox = b.add_audio_track("Lead_Vox", channels=1, output_bus="VOX_BUS")
    vox.add_send("RV-HALL", level_db=-6.0, enabled=True, pre_fader=False, pan=0.5)
    vox.add_send("DLY-SLAP", level_db=-math.inf, enabled=False, pre_fader=True, slot_index=3)

    vox_bus = b.add_group_channel("VOX_BUS", channels=2, output_bus="MIX_BUS")
    vox_bus.add_send("RV-HALL", level_db=-12.0, enabled=True, pre_fader=True)

    b.add_group_channel("MIX_BUS", channels=2, output_bus="Stereo Out")
    b.add_fx_channel("RV-HALL", channels=2, output_bus="MIX_BUS")
    b.add_fx_channel("DLY-SLAP", channels=2, output_bus="MIX_BUS")

    raw = b.build_bytes()
    assert verify_cpr_container(raw, allow_legacy=False).ok
    sess = CprSession.from_bytes(raw)
    ch = {c.name: c for c in sess.channels}

    assert ch["Lead_Vox"].output_bus_name == "VOX_BUS"
    assert ch["VOX_BUS"].output_bus_name == "MIX_BUS"
    assert ch["MIX_BUS"].output_bus_name == "Stereo Out"
    assert ch["RV-HALL"].output_bus_name == "MIX_BUS"

    vox_sends = {s.slot_index: s for s in ch["Lead_Vox"].sends}
    assert sorted(vox_sends) == [0, 3]
    assert vox_sends[0].destination_name == "RV-HALL"
    assert vox_sends[0].enabled is True
    assert vox_sends[0].pre_fader is False
    assert vox_sends[0].level_db == pytest.approx(-6.0, abs=0.03)
    assert vox_sends[3].destination_name == "DLY-SLAP"
    assert vox_sends[3].enabled is False
    assert vox_sends[3].pre_fader is True
    assert vox_sends[3].level_raw == 0.0
    assert vox_sends[3].level_db <= -140.0

    bus_sends = ch["VOX_BUS"].sends
    assert len(bus_sends) == 1
    assert bus_sends[0].destination_name == "RV-HALL"
    assert bus_sends[0].pre_fader is True
    assert bus_sends[0].level_db == pytest.approx(-12.0, abs=0.03)

    graph = sess.routing_graph()
    node_names = {n.node_id: n.name for n in graph.nodes}
    send_targets = {node_names[e.target_id] for e in graph.edges if e.kind == "send"}
    assert "RV-HALL" in send_targets


def test_vst3_inserts_with_sidechain_arrangements_and_master_stereo_out() -> None:
    """VST3 inserts (factory default, sidechain multi-bus, and TrackControl state) round-trip on tracks & Stereo Out."""
    pro_q4_uid = "56535446-5134-6661-6266-696c74657220"
    trim_uid = "56535454-4374-726c-7472-61636b636f6e"
    assert normalize_vst3_uid(pro_q4_uid) == "56535446513466616266696C74657220"

    trim_blob = encode_trackcontrol_vst3_state(gain_db=-4.5)
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.configure_master(
        volume_db=-0.5,
        pre_gain_db=1.0,
        phase_invert=True,
        muted=False,
        inserts=(
            OfflineInsertSpec(
                plugin_name="Pro-Q 4",
                plugin_uid=pro_q4_uid,
                slot_index=0,
                active=True,
                audio_input_count=2,
                audio_output_count=1,
                input_arrangements=((1, 2), (1, 2)),
                output_arrangements=((1, 2),),
            ),
            OfflineInsertSpec(
                plugin_name="TrackControl",
                plugin_uid=trim_uid,
                slot_index=14,
                active=False,
                audio_component=trim_blob,
            ),
        ),
    )

    grp = b.add_group_channel("MIX_BUS", channels=2, output_bus="Stereo Out")
    grp.add_insert(
        "Pro-Q 4",
        pro_q4_uid,
        active=False,
        audio_input_count=2,
        audio_output_count=1,
        input_arrangements=((1, 2), (1, 2)),
        output_arrangements=((1, 2),),
    )
    grp.add_insert("TrackControl", trim_uid, active=True, audio_component=trim_blob)

    raw = b.build_bytes()
    assert verify_cpr_container(raw, allow_legacy=False).ok
    sess = CprSession.from_bytes(raw)
    ch = {c.name: c for c in sess.channels}

    mix_ins = {i.slot_index: i for i in ch["MIX_BUS"].inserts}
    assert sorted(mix_ins) == [0, 1]
    assert mix_ins[0].plugin_name == "Pro-Q 4"
    assert mix_ins[0].plugin_uid == "56535446513466616266696C74657220"
    assert mix_ins[0].active is False
    assert mix_ins[1].plugin_name == "TrackControl"
    assert mix_ins[1].active is True
    blob = sess.insert_state_blob("MIX_BUS", 1)
    decoded = decode_insert_state(mix_ins[1], blob)
    assert decoded["gain_db"] == pytest.approx(-4.5, abs=0.05)

    master = ch["Stereo Out"]
    assert master.volume_db == pytest.approx(-0.5, abs=0.02)
    assert master.pre_gain_db == pytest.approx(1.0, abs=0.02)
    assert master.phase_invert is True
    master_ins = {i.slot_index: i for i in master.inserts}
    assert sorted(master_ins) == [0, 14]
    assert master_ins[0].plugin_name == "Pro-Q 4"
    assert master_ins[0].active is True
    assert master_ins[14].plugin_name == "TrackControl"
    assert master_ins[14].active is False


def test_custom_color_palette_pan_law_frame_rate_and_interleaved_order() -> None:
    """Custom UColorSet palette, pan law, frame rate, and interleaved track order are preserved verbatim."""
    palette = (
        ("Drums", 0xFFD93838),
        ("Bass", 0xFF3A7BD5),
        ("FX", 0xFF8E44AD),
        ("Mix", 0xFF2ECC71),
    )
    b = CprSessionBuilder(
        sample_rate=48000.0,
        bit_depth=32,
        is_float=True,
        bpm=125.5,
        pan_law_code=6,
        frame_rate_code=3,
    )
    b.set_colors(palette)
    b.add_vca_fader("ALL-VCA", controls_group="Group 1", color_index=3)
    kik_fld = b.add_folder("KIK", color_index=0)
    b.add_group_channel("KIK", folder=kik_fld, link_to_folder=True, output_bus="cKIK", color_index=0)
    b.add_vca_fader("KIK-VCA", controls_group="Group 2", folder=kik_fld, color_index=0)
    b.add_group_channel("cKIK", output_bus="MIX 1", color_index=0)
    fx_fld = b.add_folder("FXRV", color_index=2)
    b.add_group_channel("FXRV", folder=fx_fld, link_to_folder=True, output_bus="MIX 1", color_index=2)
    b.add_fx_channel("RV-PLT", folder=fx_fld, output_bus="FXRV", color_index=2)
    b.add_group_channel("MIX 1", output_bus="Stereo Out", color_index=3)

    raw = b.build_bytes()
    assert verify_cpr_container(raw, allow_legacy=False).ok
    sess = CprSession.from_bytes(raw)

    assert [(c.name, c.rgb_hex) for c in sess.color_palette] == [
        ("Drums", "#d93838"),
        ("Bass", "#3a7bd5"),
        ("FX", "#8e44ad"),
        ("Mix", "#2ecc71"),
    ]
    assert sess.settings.sample_rate == pytest.approx(48000.0)
    assert sess.settings.bit_depth == 32
    assert sess.settings.sample_format == "float32"
    assert sess.settings.pan_law_code == 6
    assert sess.settings.frame_rate_code == 3
    assert sess.settings.frame_rate_label == "25 fps"
    assert sess.info.bpm == pytest.approx(125.5, abs=0.01)

    # Interleaved declaration order is preserved across root and folder children.
    user_track_names = [t.name for t in sess.tracks if t.name not in ("", "Tempo", "Signature", "Stereo Out")]
    assert user_track_names == ["ALL-VCA", "KIK", "KIK-VCA", "cKIK", "FXRV", "RV-PLT", "MIX 1"]
    assert [f.name for f in sess.folder_tree()] == ["KIK", "FXRV"]
    # Auto-synthesized ChannelLink groups for VCAs with controls_group even without explicit add_link_group!
    assert {lg.group_id: lg.name for lg in sess.link_groups} == {"Group 1": "ALL-VCA", "Group 2": "KIK-VCA"}


def test_session_spec_json_round_trip_with_full_mixer_features(tmp_path: Path) -> None:
    """CprSessionSpec preserves all mixer fields strictly in RFC 8259 JSON and rebuilds cleanly."""
    uid = "56535446513466616266696C74657220"
    b = CprSessionBuilder(
        sample_rate=48000.0,
        bit_depth=32,
        is_float=True,
        bpm=128.0,
        pan_law_code=6,
        frame_rate_code=3,
        project_name="MixTemplate",
    )
    b.set_colors((("Red", 0xFFFF0000), ("Blue", 0xFF0000FF)))
    b.add_link_group("Group 1", "ALL-VCA", includes=("Volume", "Mute"))
    b.configure_master(
        volume_db=-0.2,
        inserts=(OfflineInsertSpec("Limiter", uid, slot_index=15, active=True, audio_component=b"\x01\x02\x03\x04"),),
    )
    fld = b.add_folder("DRUMS", color_index=0)
    grp = b.add_group_channel("DRUMS", folder=fld, link_to_folder=True, output_bus="Stereo Out", vca_group="Group 1")
    grp.add_insert("Pro-Q 4", uid, active=False, audio_input_count=2, input_arrangements=((1, 2), (1, 2)))
    grp.add_send("VERB", level_db=-math.inf, enabled=False, pre_fader=True, slot_index=2)
    b.add_fx_channel("VERB", output_bus="Stereo Out", volume_db=-9.0)
    b.add_vca_fader("ALL-VCA", controls_group="Group 1", volume_db=0.0, muted=False)
    trk = b.add_audio_track("Snare", channels=1, folder=fld, output_bus="DRUMS", muted=True, vca_group="Group 1")
    trk.add_send("VERB", level_db=-8.5, enabled=True)

    spec = b.to_spec()
    text = spec.to_json()
    assert '"-inf"' in text
    json.loads(text)  # strict RFC 8259 JSON

    spec_file = tmp_path / "template_spec.json"
    spec_file.write_text(text, encoding="utf-8")
    loaded = CprSessionSpec.from_file(spec_file)
    assert loaded == spec
    assert CprSessionBuilder.from_spec(loaded).to_spec() == spec

    raw = CprSessionBuilder.from_spec(loaded).build_bytes()
    assert verify_cpr_container(raw, allow_legacy=False).ok
    sess = CprSession.from_bytes(raw)
    assert {c.name for c in sess.channels} >= {"Stereo Out", "DRUMS", "VERB", "ALL-VCA", "Snare"}


def test_session_editor_adds_group_fx_vca_channels_and_rolls_back_on_error() -> None:
    """CprSessionEditor appends Group, FX, and VCA channels onto existing .cpr and rolls back failed transactions."""
    base = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0).build_bytes()
    editor = CprSessionEditor.from_bytes(base)
    editor.add_folder("BUSES")
    editor.add_group_channel(OfflineGroupChannelRequest(name="G_BUS", folder="BUSES", output_bus="Stereo Out", volume_db=-3.0))
    editor.add_fx_channel(OfflineFxChannelRequest(name="FX_ECHO", folder="BUSES", output_bus="G_BUS"))
    editor.add_vca_fader(OfflineVcaFaderRequest(name="VCA_MAIN", controls_group="Group 1", folder="BUSES"))
    editor.add_audio_track(
        OfflineAudioTrackRequest(
            name="GTR",
            channels=2,
            folder="BUSES",
            output_bus="G_BUS",
            sends=(OfflineSendSpec(destination="FX_ECHO", level_db=-10.0),),
        )
    )
    edited = editor.to_bytes()
    assert verify_cpr_container(edited, allow_legacy=False).ok
    sess = CprSession.from_bytes(edited)
    ch = {c.name: c for c in sess.channels}
    assert ch["G_BUS"].channel_type == "group"
    assert ch["FX_ECHO"].channel_type == "fx"
    assert ch["FX_ECHO"].output_bus_name == "G_BUS"
    assert ch["VCA_MAIN"].channel_type == "vca"
    assert ch["VCA_MAIN"].vca_controls_group == "Group 1"
    assert {lg.group_id: lg.name for lg in sess.link_groups} == {"Group 1": "VCA_MAIN"}
    assert ch["GTR"].sends[0].destination_name == "FX_ECHO"

    with pytest.raises(CprNotFoundError):
        with editor:
            editor.add_group_channel(OfflineGroupChannelRequest(name="BAD_BUS", output_bus="NONEXISTENT_BUS"))
    # Rollback preserved clean pre-transaction bytes
    assert editor.to_bytes() == edited


def test_mixer_synthesis_validation_errors_rejected_cleanly() -> None:
    """Invalid slot indices, GUIDs, link_to_folder targets, template-only overrides, and bad JSON raise CprValidationError."""
    valid_uid = "56535446513466616266696C74657220"

    with pytest.raises(CprValidationError, match="32-char hex GUID"):
        b = CprSessionBuilder()
        b.add_group_channel("G1").add_insert("BadPlugin", "not-a-guid")
        b.build_bytes()

    with pytest.raises(CprValidationError, match="slot_index"):
        b = CprSessionBuilder()
        b.add_group_channel("G1").add_insert("P1", valid_uid, slot_index=16)
        b.build_bytes()

    with pytest.raises(CprValidationError, match="Duplicate insert slot"):
        b = CprSessionBuilder()
        g = b.add_group_channel("G1")
        g.add_insert("P1", valid_uid, slot_index=2)
        g.add_insert("P2", valid_uid, slot_index=2)
        b.build_bytes()

    with pytest.raises(CprValidationError, match="Duplicate send slot"):
        b = CprSessionBuilder()
        b.add_fx_channel("FX1")
        g = b.add_group_channel("G1")
        g.add_send("FX1", slot_index=1)
        g.add_send("FX1", slot_index=1)
        b.build_bytes()

    with pytest.raises(CprValidationError, match="link_to_folder"):
        b = CprSessionBuilder()
        b.add_group_channel("ORPHAN", link_to_folder=True)
        b.build_bytes()

    base = CprSessionBuilder().build_bytes()
    with pytest.raises(CprValidationError, match="zero-donor"):
        build_offline_cpr_bytes(OfflineCprWriteRequest(template_bytes=base, colors=(("Red", 0xFFFF0000),)))

    with pytest.raises(CprValidationError, match="zero-donor"):
        build_offline_cpr_bytes(OfflineCprWriteRequest(template_bytes=base, master_channel=OfflineMasterChannelSpec()))

    # Template-backed link_groups upsert cleanly into Devices -> Mixer -> ChannelLink
    patched_lg, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(template_bytes=base, link_groups=(OfflineLinkGroupRequest("Group 1", "VCA"),))
    )
    assert {lg.group_id: lg.name for lg in CprSession.from_bytes(patched_lg).link_groups} == {"Group 1": "VCA"}

    with pytest.raises(CprValidationError, match="base64"):
        CprSessionSpec.from_json(
            '{"group_channels": [{"name": "G1", "inserts": [{"plugin_name": "P", "plugin_uid": "'
            + valid_uid
            + '", "audio_component": "!!!not-base64!!!"}]}]}'
        )


def test_large_batch_track_id_map_append_relocates_cleanly() -> None:
    """Synthesizing 40+ folders, linked groups, and VCAs in one batch produces valid TrackIdMap and tGgF refs."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=32, is_float=True, bpm=125.0)
    b.add_group_channel("MIX_OUT", output_bus="Stereo Out")
    for idx in range(1, 26):
        fld = b.add_folder(f"BUS_{idx:02d}")
        b.add_group_channel(f"BUS_{idx:02d}", folder=fld, link_to_folder=True, output_bus="MIX_OUT")
        b.add_vca_fader(f"VCA_{idx:02d}", controls_group=f"Group {idx}", folder=fld)

    raw = b.build_bytes()
    assert verify_cpr_container(raw, allow_legacy=False).ok
    hdr = parse_cpr_container(raw)
    sec = find_arch_section(hdr, "Arrangement1")
    arr = raw[sec.payload_offset : sec.end_offset]
    ct, objs = collect_archive_objects(arr)
    _moff, _mend, entries = locate_track_id_map(arr, ct)
    assert len(entries) >= 76
    assert all(ref in objs for _tid, ref in entries)

    sess = CprSession.from_bytes(raw)
    assert len(sess.folder_tree()) == 25
    assert all(n.has_group_channel for n in sess.folder_tree())
    assert len(sess.link_groups) == 25

    # Verify tGgF 8-byte obj_refs directly against parsed MDeviceTrackEvent spans (not name fallback).
    import struct

    _tracks_s, folders_s = scan_arrangement_structure(arr, class_table=ct)
    user_folders = [f for f in folders_s if not f.is_system]
    assert len(user_folders) == 25
    assert all(f.has_group_link for f in user_folders)
    tggf_refs: list[int] = []
    pos = 0
    while True:
        idx = arr.find(b"tGgF\x00\x12", pos)
        if idx < 0:
            break
        ref = struct.unpack_from(">Q", arr, idx + 6)[0]
        assert ref in objs and objs[ref].class_name == "MDeviceTrackEvent"
        tggf_refs.append(ref)
        pos = idx + 14
    assert len(tggf_refs) == 25


def test_dir_fnpath_uses_six_byte_ih_flags_and_plugin_idstrings_increment() -> None:
    """Zero-donor root project-directory FNPath uses 6-byte (>IH) flags and VST3 Plugin IDStrings are unique per UID."""
    import struct

    uid = "56535446513466616266696C74657220"
    b = CprSessionBuilder(project_name="SaveCheck.cpr")
    b.configure_master(inserts=(OfflineInsertSpec(plugin_name="Pro-Q 4", plugin_uid=uid, slot_index=0),))
    bus = b.add_group_channel("BUS")
    bus.add_insert("Pro-Q 4", uid, slot_index=0)
    bus.add_insert("Pro-Q 4", uid, slot_index=1)
    raw = b.build_bytes(project_dir="C:\\Mixes\\Demo")
    assert verify_cpr_container(raw, allow_legacy=False).ok

    # Root project-directory FNPath must contain 16 zero bytes + u32(1) + u16(1) before parent dir string.
    expected_mid = b"Demo\x00\xef\xbb\xbf" + b"\x00" * 16 + struct.pack(">IH", 1, 1)
    assert expected_mid in raw

    # ROOT descriptors must use non-NUL length-prefixed ASCII (matching native Cubase RIF2).
    hdr = parse_cpr_container(raw)
    assert hdr.sections[0].tag == "ROOT"
    assert raw[hdr.sections[0].payload_offset : hdr.sections[0].end_offset] == (
        b"\x00\x00\x00\x07Version\x00\x00\x00\x0bPAppVersion"
    )
    # Default 16-color UColorSet writes active + default tables plus trailing u16(0) (652 bytes).
    uc_pos = raw.find(b"UColorSet\x00")
    assert uc_pos != -1
    assert struct.unpack_from(">Q", raw, uc_pos + 12)[0] == 652

    sess = CprSession.from_bytes(raw)
    by_name = {c.name: c for c in sess.channels}
    ids = [by_name["Stereo Out"].inserts[0].id_string, *(i.id_string for i in by_name["BUS"].inserts)]
    assert ids == [f"{uid}-0", f"{uid}-1", f"{uid}-2"]


def test_pool_gtree_folder_name_survives_relocation_across_varying_path_lengths(tmp_path: Path) -> None:
    """Relocating PPool/GTreeEntry does not corrupt 'Audio'/'Video'/'Trash' names when an object offset hits 0x0941."""
    from cprlib import write_placeholder_wav

    for extra in (18, 20, 22, 40):
        sub = tmp_path / ("a" * extra)
        sub.mkdir()
        wav = write_placeholder_wav(sub / "kick.wav", duration_sec=0.5, sample_rate=48000, channels=1, bit_depth=24)
        b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=125.0)
        fld = b.add_folder("Rhythm", color_index=4)
        b.add_audio_track("Kick", folder=fld, volume_db=-4.0).add_event(wav, start_sec=0.0)
        out = sub / "out.cpr"
        b.save(out)
        sess = CprSession.open(out)
        assert len(sess.pool_clips) == 1
        assert sess.pool_clips[0].name == "kick"


def test_multi_batch_shared_clips_do_not_double_shift_known_clip_refs(tmp_path: Path) -> None:
    """Shared WAV clips across spaced existing folders remain valid and deduplicated without double-shifting."""
    from cprlib import OfflineAudioEventSpec, write_placeholder_wav

    base_b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    base_b.add_folder("F1")
    base_b.add_folder("F2")
    base_b.add_folder("F3")
    base_bytes = base_b.build_bytes()

    wav = write_placeholder_wav(tmp_path / "kick.wav", duration_sec=0.5, sample_rate=48000, channels=1, bit_depth=24)
    ev = OfflineAudioEventSpec(wav_path=wav, start_sec=0.0)
    req = OfflineCprWriteRequest(
        template_bytes=base_bytes,
        tracks=(
            OfflineAudioTrackRequest(name="T1", folder="F1", events=(ev,)),
            OfflineAudioTrackRequest(name="T3", folder="F3", events=(ev,)),
        ),
    )
    out, _res = build_offline_cpr_bytes(req)
    assert verify_cpr_container(out, allow_legacy=False).ok
    sess = CprSession.from_bytes(out)
    by_trk = {t.name: t for t in sess.tracks}
    assert by_trk["T1"].events[0].source_file is not None
    assert by_trk["T3"].events[0].source_file is not None
    assert by_trk["T1"].events[0].clip_ref == by_trk["T3"].events[0].clip_ref
    assert len(sess.pool_clips) == 1

    # Reverse-order multi-track batch (later folder F3 first, then earlier folder F1 with spacer + shared clip)
    rev_req = OfflineCprWriteRequest(
        template_bytes=base_bytes,
        tracks=(
            OfflineAudioTrackRequest(name="T_F3", folder="F3", events=(ev,)),
            OfflineAudioTrackRequest(name="T_F1_Spacer", folder="F1"),
            OfflineAudioTrackRequest(name="T_F1_B", folder="F1", events=(ev,)),
        ),
    )
    rev_out, _ = build_offline_cpr_bytes(rev_req)
    assert verify_cpr_container(rev_out, allow_legacy=False).ok
    rev_sess = CprSession.from_bytes(rev_out)
    rev_by_trk = {t.name: t for t in rev_sess.tracks}
    assert rev_by_trk["T_F3"].events[0].source_file is not None
    assert rev_by_trk["T_F1_B"].events[0].source_file is not None
    assert len(rev_sess.pool_clips) == 2


def test_sequential_editor_additions_keep_unique_runtime_ids_and_disjoint_bus_uids() -> None:
    """Sequential CprSessionEditor additions never collide on channel/nested RuntimeIDs or OwnInput/Recorder Bus UIDs."""
    from cprlib.lowlevel import iter_channel_record_blocks

    base = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0).build_bytes()
    ed = CprSessionEditor.from_bytes(base)
    ed.add_group_channel(OfflineGroupChannelRequest(name="G1", output_bus="Stereo Out"))
    ed.add_fx_channel(OfflineFxChannelRequest(name="FX1", output_bus="G1"))
    ed.add_vca_fader(OfflineVcaFaderRequest(name="VCA1", controls_group="Group 1"))
    ed.add_audio_track(
        OfflineAudioTrackRequest(
            name="A1",
            channels=2,
            output_bus="G1",
            sends=(OfflineSendSpec(destination="FX1", level_db=-6.0),),
        )
    )
    data = ed.to_bytes()
    assert verify_cpr_container(data, allow_legacy=False).ok

    # Collect every preceding + nested RuntimeID and every Bus UID across all channels
    rids: list[int] = []
    bus_uids: list[int] = []
    import struct

    hdr_marker = b"\x00\x00\x00\x0aRuntimeID\x00\x00\x01"
    for off, _nm, recs in iter_channel_record_blocks(data):
        if off >= 24 and data[off - 24 : off - 8] == hdr_marker:
            rids.append(int(struct.unpack_from(">q", data, off - 8)[0]))
        stack = list(recs)
        while stack:
            r = stack.pop()
            if isinstance(r.value, int) and not isinstance(r.value, bool):
                if r.name == "RuntimeID":
                    rids.append(r.value)
                elif r.name == "Bus UID":
                    bus_uids.append(r.value)
            elif isinstance(r.value, tuple):
                for item in r.value:
                    if isinstance(item, tuple):
                        stack.extend(item)
                    elif hasattr(item, "name"):
                        stack.append(item)
    assert len(rids) == len(set(rids))
    assert len(bus_uids) == len(set(bus_uids))


def test_tggf_links_non_matching_group_name_and_relocates_after_prior_folder_splice() -> None:
    """tGgF link works when Group name differs from Folder name and relocates cleanly when an earlier folder grows."""
    import struct

    b = CprSessionBuilder()
    b.add_folder("EARLY")
    fld = b.add_folder("DRUM_BOX")
    b.add_group_channel("BUS_DIFFERENT_NAME", folder=fld, link_to_folder=True, output_bus="Stereo Out")
    raw = b.build_bytes()

    # Inject a new track into EARLY (before DRUM_BOX) to force tGgF pointer relocation
    out, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=raw,
            tracks=(OfflineAudioTrackRequest(name="PRE_TRK", folder="EARLY"),),
        )
    )
    assert verify_cpr_container(out, allow_legacy=False).ok
    hdr = parse_cpr_container(out)
    sec = find_arch_section(hdr, "Arrangement1")
    arr = out[sec.payload_offset : sec.end_offset]
    ct, objs = collect_archive_objects(arr)
    _t, flds = scan_arrangement_structure(arr, class_table=ct)
    drum_box = next(f for f in flds if f.name == "DRUM_BOX")
    assert drum_box.has_group_link is True
    idx = arr.find(b"tGgF\x00\x12")
    assert idx > 0
    ref = struct.unpack_from(">Q", arr, idx + 6)[0]
    assert ref in objs and objs[ref].class_name == "MDeviceTrackEvent"


def test_self_routing_unordered_folders_casefold_batches_from_spec_order_and_boundary_guards() -> None:
    """Rejects bus self-routing & bad boundary types; handles child-before-parent folders, case-variant targets, and from_spec append."""
    valid_uid = "56535446513466616266696C74657220"

    # Self-routing rejection (output_bus and send)
    with pytest.raises(CprValidationError, match="itself"):
        b = CprSessionBuilder()
        b.add_group_channel("LOOP", output_bus="LOOP")
        b.build_bytes()
    with pytest.raises(CprValidationError, match="itself"):
        b = CprSessionBuilder()
        b.add_group_channel("LOOP").add_send("LOOP")
        b.build_bytes()

    # Child-before-parent folders in declarative spec
    req = OfflineCprWriteRequest(
        folders=(
            OfflineFolderRequest(name="Child", parent_folder="Parent"),
            OfflineFolderRequest(name="Parent"),
        ),
        group_channels=(OfflineGroupChannelRequest(name="G", folder="Parent/Child"),),
    )
    raw, _ = build_offline_cpr_bytes(req)
    sess = CprSession.from_bytes(raw)
    assert [f.name for f in sess.folder_tree()] == ["Parent"]
    assert [c.name for c in sess.folder_tree()[0].children] == ["Child"]

    # Case-variant existing folder target preserves explicit order
    base = CprSessionBuilder()
    base.add_folder("Drums")
    base_raw = base.build_bytes()
    case_raw, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=base_raw,
            tracks=(
                OfflineAudioTrackRequest(name="Second", folder="Drums", order=2),
                OfflineAudioTrackRequest(name="First", folder="drums", order=1),
            ),
        )
    )
    case_names = [t.name for t in CprSession.from_bytes(case_raw).tracks if t.name in ("First", "Second")]
    assert case_names == ["First", "Second"]

    # from_spec appends new items AFTER existing un-ordered spec items
    spec = CprSessionSpec(tracks=(OfflineAudioTrackRequest(name="Existing"),))
    b2 = CprSessionBuilder.from_spec(spec)
    b2.add_audio_track("Appended")
    ord_names = [t.name for t in CprSession.from_bytes(b2.build_bytes()).tracks if t.name in ("Existing", "Appended")]
    assert ord_names == ["Existing", "Appended"]

    # Boundary type/range validation raises CprValidationError (never raw TypeError/ValueError/AttributeError)
    with pytest.raises(CprValidationError):
        CprSessionBuilder().set_colors((("BadNeg", -1),))
    with pytest.raises(CprValidationError):
        CprSessionBuilder().set_colors((("BadHi", 1 << 40),))
    with pytest.raises(CprValidationError):
        CprSessionBuilder().add_link_group("Group 1", "VCA", includes="Volume")  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        CprSessionBuilder().add_group_channel("G1").add_insert("P", valid_uid, audio_component="abc")  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        CprSessionBuilder().add_group_channel("G1").add_insert("P", valid_uid, input_arrangements=[1, 2])  # type: ignore[list-item]
    with pytest.raises(CprValidationError):
        b3 = CprSessionBuilder()
        b3.add_group_channel("G1", vca_group="   ")
        b3.build_bytes()
    with pytest.raises(CprValidationError):
        build_offline_cpr_bytes(OfflineCprWriteRequest(group_channels=(OfflineGroupChannelRequest(name="G", link_to_folder=1),)))  # type: ignore[arg-type]




