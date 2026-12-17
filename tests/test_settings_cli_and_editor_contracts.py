"""Regression tests for settings patching, CLI behavior, ChannelLink upsert, editor APIs, and boundary guards."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import pytest

from cprlib import (
    CprCorruptFileError,
    CprRecord,
    CprSession,
    CprSessionBuilder,
    CprSessionEditor,
    CprValidationError,
    OfflineCprWriteRequest,
    OfflineInsertSpec,
    build_offline_cpr_bytes,
    create_blank_cpr_bytes,
    db_to_linear_gain,
    patch_session_settings,
    seconds_to_ticks,
    ticks_to_seconds,
    verify_cpr_container,
    write_offline_cpr_session,
)
from cprlib.cli import main as cli_main
from cprlib.constants import (
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
)
from cprlib.lowlevel import (
    LinkGroupBlueprint,
    build_channel_link_records,
    child_object,
    decode_steinberg_param_table,
    encode_arch_inline_chain,
    encode_array_bom_string,
    encode_ascii_name,
    extract_arrangement,
    extract_channel_insert_blob,
    find_arch_section,
    find_child,
    iter_channel_record_blocks,
    pack_fattributes_body,
    parse_cpr_container,
    parse_record_sequence,
    patch_devices_channel_links,
    read_archive_object_header,
    replace_section_payload,
    serialize_record,
)


def _steinberg_param_blob(params: list[tuple[str, int, float]]) -> bytes:
    out = bytearray(struct.pack("<I", 0))
    for name, pid, val in params:
        raw_name = name.encode("ascii")
        out.extend(raw_name + b"\x00" * (128 - len(raw_name)))
        out.extend(struct.pack("<Id", pid, val))
    return bytes(out)


def _patch_tempo_obj_in_blank(entry_count: int) -> bytes:
    """Replace the MTempoTrackEvent v3 payload in a zero-donor .cpr with *entry_count* tempo entries."""
    raw = create_blank_cpr_bytes(bpm=120.0)
    hdr = parse_cpr_container(raw, allow_legacy=False)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    arr_idx = next(i for i, s in enumerate(hdr.sections) if s is arr_sec)
    arr = raw[arr_sec.payload_offset : arr_sec.end_offset]
    marker = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MTempoTrackEvent") + struct.pack(">H", 3)
    pos = arr.find(marker)
    assert pos >= 0
    old_len = struct.unpack_from(">Q", arr, pos + len(marker))[0]
    old_end = pos + len(marker) + 8 + old_len
    entries = b"".join(
        struct.pack(">fddH", 0.5 if i == 0 else (60.0 / 140.0), float(i) * 8.0, float(i) * 7680.0, 0)
        for i in range(entry_count)
    )
    new_body = struct.pack(">I", entry_count) + entries + struct.pack(">f", 120.0)
    new_arr = arr[: pos + len(marker)] + struct.pack(">Q", len(new_body)) + new_body + arr[old_end:]
    return replace_section_payload(raw, arr_idx, new_arr)


def test_patch_session_settings_tempo_updates_fixed_bpm_and_rejects_multi_event_map() -> None:
    """patch_session_settings(tempo_bpm=...) syncs both entry 0 SPB and fixed_tempo_bpm, rejecting multi-entry maps."""
    blank = create_blank_cpr_bytes(bpm=120.0)
    patched = patch_session_settings(blank, tempo_bpm=140.0)
    assert verify_cpr_container(patched, allow_legacy=False).ok
    sess = CprSession.from_bytes(patched)
    assert sess.info.bpm == pytest.approx(140.0, abs=1e-3)
    assert sess.timeline.tempo_events[0].bpm == pytest.approx(140.0, abs=1e-3)
    assert sess.timeline.fixed_tempo_bpm == pytest.approx(140.0, abs=1e-3)

    multi = _patch_tempo_obj_in_blank(2)
    with pytest.raises(CprValidationError, match="multi-event tempo map"):
        patch_session_settings(multi, tempo_bpm=90.0)

    empty = _patch_tempo_obj_in_blank(0)
    with pytest.raises(CprCorruptFileError, match="zero tempo entries"):
        patch_session_settings(empty, tempo_bpm=90.0)


def test_patch_session_settings_pan_law_updates_arrangement_channel_panners() -> None:
    """patch_session_settings(pan_law_code=...) updates channel panners in both Devices and Arrangement1."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, pan_law_code=6)
    b.add_group_channel("BUS_A", output_bus="Stereo Out")
    b.add_fx_channel("FX_REV", output_bus="Stereo Out")
    trk = b.add_audio_track("Lead", channels=2, output_bus="BUS_A")
    trk.add_send("FX_REV", level_db=-6.0)
    raw = b.build_bytes()

    patched = patch_session_settings(raw, pan_law_code=1)  # -6 dB -> audioComponent code 0
    assert verify_cpr_container(patched, allow_legacy=False).ok
    sess = CprSession.from_bytes(patched)
    assert sess.info.pan_law == "-6 dB"

    hdr = parse_cpr_container(patched, allow_legacy=False)
    checked_channels: list[str] = []
    for sec_name in ("Devices", "Arrangement1"):
        sec = find_arch_section(hdr, sec_name)
        assert sec is not None
        sec_bytes = patched[sec.payload_offset : sec.end_offset]
        for _off, name, recs in iter_channel_record_blocks(sec_bytes):
            panner = child_object(find_child(recs, "Panner"))
            if panner is None:
                continue
            ac = find_child(panner, "audioComponent")
            assert ac is not None and isinstance(ac.value, bytes) and len(ac.value) == 20
            assert struct.unpack_from("<I", ac.value, 8)[0] == 0
            checked_channels.append(name)
            sf = child_object(find_child(recs, "SendFolder"))
            if sf is not None:
                slot_rec = find_child(sf, "Slot")
                assert slot_rec is not None and isinstance(slot_rec.value, tuple)
                for grp in slot_rec.value:
                    sp = child_object(find_child(grp, "Panner"))
                    sac = find_child(sp, "audioComponent") if sp is not None else None
                    if sac is not None and isinstance(sac.value, bytes) and len(sac.value) == 20:
                        assert struct.unpack_from("<I", sac.value, 8)[0] == 4
    assert {"BUS_A", "FX_REV", "Lead"} <= set(checked_channels)


def test_cli_diff_text_dump_records_create_overrides_and_overwrite_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI covers diff track/timeline/view text, dump-records slices, float->int spec override, and overwrite guards."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=32, is_float=True, bpm=120.0)
    b.add_audio_track("Kick", color_index=0)
    spec_path = tmp_path / "float_spec.json"
    spec_path.write_text(b.to_spec().to_json(), encoding="utf-8")

    # --spec (float32) + --bit-depth 24 cleanly overrides to 24-bit int; --bit-depth 24 --float fails
    out_24 = tmp_path / "from_spec_24.cpr"
    assert cli_main(["create", str(out_24), "--spec", str(spec_path), "--bit-depth", "24"]) == 0
    s24 = CprSession.open(out_24)
    assert s24.info.bit_depth == 24 and s24.settings.sample_format == "int24"
    assert cli_main(["create", str(tmp_path / "bad.cpr"), "--spec", str(spec_path), "--bit-depth", "24", "--float"]) == 1

    # create --template injects cleanly into an existing .cpr
    tpl_out = tmp_path / "from_template.cpr"
    assert cli_main(["create", str(tpl_out), "--template", str(out_24)]) == 0
    assert verify_cpr_container(tpl_out.read_bytes(), allow_legacy=False).ok

    # diff text renders track_changes, timeline_changes, and window_view_changes
    edited_path = tmp_path / "edited.cpr"
    ed = CprSessionEditor.open(out_24)
    ed.set_track_color("Kick", 2).set_settings(tempo_bpm=135.0).set_window_view(view="project", vertical_scroll=120)
    ed.save(edited_path)
    capsys.readouterr()
    assert cli_main(["diff", str(out_24), str(edited_path)]) == 0
    diff_out = capsys.readouterr().out
    assert "track 'Kick'.color_index" in diff_out
    assert "timeline." in diff_out
    assert "window_view.vertical_scroll" in diff_out

    # inspect -o creates missing parent directories atomically
    nested_json = tmp_path / "nested" / "sub" / "inspect.json"
    assert cli_main(["inspect", str(out_24), "-o", str(nested_json)]) == 0
    assert json.loads(nested_json.read_text(encoding="utf-8"))["info"]["bit_depth"] == 24

    # dump-records --offset/--end parses bounded record slice
    raw_24 = out_24.read_bytes()
    hdr = parse_cpr_container(raw_24, allow_legacy=False)
    dev = find_arch_section(hdr, "Devices")
    assert dev is not None
    dev_fa = read_archive_object_header(raw_24[dev.payload_offset : dev.end_offset], 0, {})
    assert dev_fa is not None
    rec_start = dev.payload_offset + dev_fa.payload_offset + 4
    rec_end = dev.payload_offset + dev_fa.end_offset
    capsys.readouterr()
    assert cli_main(["dump-records", str(out_24), "--offset", str(rec_start), "--end", str(rec_end)]) == 0
    dumped = json.loads(capsys.readouterr().out)
    assert dumped["parsed_count"] >= 1

    # set-view refuses in-place overwrite unless --overwrite is passed
    assert cli_main(["set-view", str(out_24), str(out_24), "--view", "project", "--scroll", "64"]) == 1
    assert cli_main(["set-view", str(out_24), str(out_24), "--view", "project", "--scroll", "64", "--overwrite"]) == 0
    assert CprSession.open(out_24).window_view.vertical_scroll == 64


def test_patch_devices_channel_links_upsert_idempotency_and_header_validation() -> None:
    """patch_devices_channel_links parses leading FAttributes, upserts new groups, preserves siblings, and is idempotent."""
    existing_cl = build_channel_link_records((LinkGroupBlueprint("Group 1", "DRUMS", includes=("Volume",)),))
    cl_obj = existing_cl[1]
    assert isinstance(cl_obj.value, tuple)
    cl_with_extra = CprRecord(
        "ChannelLink",
        REC_TYPE_CONTAINER,
        (CprRecord("CustomSibling", REC_TYPE_INT64, 42), *cl_obj.value),
        REC_SUBTYPE_OBJECT,
    )
    mixer_rec = CprRecord("Mixer", REC_TYPE_CONTAINER, (existing_cl[0], cl_with_extra), REC_SUBTYPE_OBJECT)
    devices = encode_arch_inline_chain((("FAttributes", 0),), pack_fattributes_body((mixer_rec,)))

    # Duplicate ID returns identical bytes (no-op)
    assert patch_devices_channel_links(devices, (LinkGroupBlueprint("Group 1", "DRUMS"),)) == devices

    # Upsert appends Group 2 while preserving Group 1 and CustomSibling
    updated = patch_devices_channel_links(
        devices,
        (LinkGroupBlueprint("Group 1", "DRUMS"), LinkGroupBlueprint("Group 2", "VOX", includes=("Mute",))),
    )
    fa_hdr = read_archive_object_header(updated, 0, {})
    assert fa_hdr is not None and fa_hdr.class_name == "FAttributes" and fa_hdr.end_offset == len(updated)
    recs, _stop, err = parse_record_sequence(updated, fa_hdr.payload_offset + 4, fa_hdr.end_offset)
    assert err is None
    mx = child_object(find_child(recs, "Mixer"))
    assert mx is not None
    cl = child_object(find_child(mx, "ChannelLink"))
    assert cl is not None
    assert find_child(cl, "CustomSibling") is not None
    grps = find_child(cl, "groups")
    assert grps is not None and grps.subtype_code == REC_SUBTYPE_RECORD_ARRAY and len(grps.value) == 2

    # Missing leading FAttributes header fails cleanly
    with pytest.raises(CprCorruptFileError, match="FAttributes"):
        patch_devices_channel_links(b"\x00" * 64, (LinkGroupBlueprint("Group 1", "VCA"),))


def test_session_editor_open_settings_routing_deselect_and_insert_methods(tmp_path: Path) -> None:
    """CprSessionEditor supports open, set_settings, deselect_all_tracks, routing, and insert controls end-to-end."""
    uid = "946051208E29496E804F64A825C8A047"
    eq_blob = _steinberg_param_blob([("gainlfl", 1, 0.0), ("on1l", 2, 1.0)])
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0, pan_law_code=6)
    b.add_group_channel("BUS_1", output_bus="Stereo Out")
    trk = b.add_audio_track("Vox", channels=1, output_bus="Stereo Out")
    trk.add_insert("StudioEQ", uid, active=True, audio_component=eq_blob)
    src = tmp_path / "src.cpr"
    b.save(src)

    bus_uid = next(c.bus_uid for c in CprSession.open(src).channels if c.name == "BUS_1")
    assert bus_uid is not None

    ed = CprSessionEditor.open(src)
    (
        ed.set_settings(sample_rate=44100.0, pan_law_code=1, tempo_bpm=128.0)
        .deselect_all_tracks()
        .set_channel_routing("Vox", output_bus_uid=bus_uid)
        .set_insert_active("Vox", 0, False)
        .set_insert_folder_bypass("Vox", True)
        .set_insert_param("Vox", 0, "gainlfl", 3.5)
    )
    sess = CprSession.from_bytes(ed.to_bytes())
    assert sess.info.sample_rate == 44100 and sess.info.pan_law == "-6 dB"
    assert sess.info.bpm == pytest.approx(128.0, abs=1e-3)
    assert sess.timeline.fixed_tempo_bpm == pytest.approx(128.0, abs=1e-3)
    assert all(not t.selected for t in sess.tracks)
    vox = next(c for c in sess.channels if c.name == "Vox")
    assert vox.output_bus_uid == bus_uid
    assert vox.inserts_bypassed is True
    assert vox.inserts[0].active is False
    eq_raw = extract_channel_insert_blob(ed.to_bytes(), vox.index, 0)
    assert eq_raw is not None
    decoded_params = decode_steinberg_param_table(eq_raw)
    assert decoded_params is not None and decoded_params["gainlfl"][1] == pytest.approx(3.5)


def test_boundary_validation_rejects_overflows_surrogates_bools_and_inplace_overwrite(tmp_path: Path) -> None:
    """Public APIs raise CprValidationError/ValueError on overflows, surrogates, bools, empty paths, and in-place overwrites."""
    raw = create_blank_cpr_bytes()
    with pytest.raises(CprValidationError):
        serialize_record(CprRecord("Big", REC_TYPE_FLOAT64, 10**400))
    with pytest.raises(CprValidationError):
        encode_array_bom_string("\ud800", trailing_bom=True)
    with pytest.raises(CprValidationError):
        replace_section_payload(raw, True, b"X")
    with pytest.raises(CprValidationError):
        CprSession.from_bytes(raw, bpm=True)
    with pytest.raises(CprValidationError):
        CprSession.from_bytes(raw, sample_rate=True)
    with pytest.raises(CprValidationError):
        extract_arrangement(raw, sample_rate=True)
    with pytest.raises(CprValidationError):
        extract_arrangement(raw, bpm="fast")  # type: ignore[arg-type]

    for bad_call in (
        lambda: db_to_linear_gain(True),
        lambda: ticks_to_seconds(True, 120.0),
        lambda: ticks_to_seconds(480.0, True),
        lambda: seconds_to_ticks(True, 120.0),
        lambda: seconds_to_ticks(1.0, True),
    ):
        with pytest.raises(ValueError):
            bad_call()

    with pytest.raises(CprValidationError):
        build_offline_cpr_bytes(OfflineCprWriteRequest(template_path=""))
    with pytest.raises(CprValidationError):
        build_offline_cpr_bytes(OfflineCprWriteRequest(template_path=tmp_path))

    tpl = tmp_path / "template.cpr"
    tpl.write_bytes(raw)
    with pytest.raises(CprValidationError, match="overwrite_source=True"):
        write_offline_cpr_session(OfflineCprWriteRequest(template_path=tpl), tpl)
    res = write_offline_cpr_session(OfflineCprWriteRequest(template_path=tpl), tpl, overwrite_source=True)
    assert res.output_path == tpl.resolve()

    # Eager validation on CprSessionBuilder.add_* helpers
    builder = CprSessionBuilder()
    with pytest.raises(CprValidationError):
        builder.add_audio_track("")
    with pytest.raises(CprValidationError):
        builder.add_audio_track("A", volume_db=99.0)
    with pytest.raises(CprValidationError):
        builder.add_group_channel("G", pan=2.0)
    with pytest.raises(CprValidationError):
        builder.add_vca_fader("")
    # Sanity check valid insert spec import stays clean
    assert OfflineInsertSpec("EQ", "946051208E29496E804F64A825C8A047").slot_index is None
