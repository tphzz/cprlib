"""Tests for Steinberg 3-segment fader scaling, volume patching, and 64-bit ARCH relocation."""

from __future__ import annotations

import math
import struct

import pytest

from cprlib import (
    CprCorruptFileError,
    CprNotFoundError,
    CprSession,
    CprSessionBuilder,
    CprValidationError,
    OfflineAudioEventSpec,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    build_offline_cpr_bytes,
    create_blank_cpr_bytes,
    db_to_raw_volume,
    patch_channel_volume,
    raw_volume_to_db,
)
from cprlib.constants import (
    CPR_VOLUME_BOOST_SLOPE,
    CPR_VOLUME_KNEE_RAW,
    CPR_VOLUME_MAX_DB,
    CPR_VOLUME_UNITY_RAW,
)
from cprlib.lowlevel import (
    ArchRelocationOp,
    AudioClipBlueprint,
    AudioEventBlueprint,
    AudioTrackBlueprint,
    build_archive_class_table,
    build_audio_track_event,
    build_folder_track_event,
    collect_archive_objects,
    find_arch_section,
    insert_pool_clip_entries,
    locate_mtracklist_child_count_offset,
    locate_track_id_map,
    parse_cpr_container,
    read_archive_object_header,
    replace_section_payload,
    resolve_class_context_before,
    splice_arrangement_bytes,
    verify_cpr_container,
)


def _extract_arrangement(cpr_bytes: bytes) -> tuple[bytes, int]:
    hdr = parse_cpr_container(cpr_bytes, allow_legacy=False)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    arr_idx = next(i for i, s in enumerate(hdr.sections) if s is arr_sec)
    return cpr_bytes[arr_sec.payload_offset : arr_sec.end_offset], arr_idx


def test_cubase_three_segment_fader_law_round_trip_and_anchor_points() -> None:
    """Verify Steinberg's exact 3-segment fader scale across boost, mid, low, knee, unity, and -inf."""
    assert raw_volume_to_db(0.0) is None
    assert raw_volume_to_db(-1.0) is None
    assert db_to_raw_volume(float("-inf")) == 0.0
    assert db_to_raw_volume(-2000.0) == 0.0
    assert db_to_raw_volume(0.0) == pytest.approx(CPR_VOLUME_UNITY_RAW, abs=1e-6)
    assert raw_volume_to_db(CPR_VOLUME_UNITY_RAW) == pytest.approx(0.0, abs=1e-9)

    knee_db = 20.0 * math.log10(0.5)  # -6.0205999... dB
    assert db_to_raw_volume(knee_db) == pytest.approx(CPR_VOLUME_KNEE_RAW, abs=1e-6)
    assert raw_volume_to_db(CPR_VOLUME_KNEE_RAW) == pytest.approx(knee_db, abs=1e-6)

    # +6.0206 dB (linear 2.0) maps to 25856 + 6912 = 32768.0
    boost_6db = 20.0 * math.log10(2.0)
    assert db_to_raw_volume(boost_6db) == pytest.approx(CPR_VOLUME_UNITY_RAW + CPR_VOLUME_BOOST_SLOPE, abs=1e-5)

    for db in (-60.0, -24.0, -12.0, -6.38, -6.0, -3.0, -0.5, 0.0, 1.5, 3.0, 5.37, 6.02, 12.0):
        raw = db_to_raw_volume(db)
        assert raw_volume_to_db(raw) == pytest.approx(db, abs=1e-3)

    assert CPR_VOLUME_MAX_DB == 12.0
    with pytest.raises(ValueError):
        db_to_raw_volume(float("nan"))
    with pytest.raises(ValueError):
        db_to_raw_volume(float("inf"))


def test_patch_channel_volume_updates_value_and_rejects_invalid_inputs() -> None:
    """patch_channel_volume patches channel fader in-place and validates range and selector."""
    raw = create_blank_cpr_bytes(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    sess0 = CprSession.from_bytes(raw)
    assert any(ch.name == "Stereo Out" for ch in sess0.channels)

    patched = patch_channel_volume(raw, "Stereo Out", -6.0)
    assert verify_cpr_container(patched, allow_legacy=False).ok
    sess1 = CprSession.from_bytes(patched)
    assert sess1.channel("Stereo Out").volume_db == pytest.approx(-6.0, abs=1e-3)

    boosted = patch_channel_volume(patched, "Stereo Out", 3.0)
    assert CprSession.from_bytes(boosted).channel("Stereo Out").volume_db == pytest.approx(3.0, abs=1e-3)

    muted_inf = patch_channel_volume(boosted, "Stereo Out", float("-inf"))
    ch_inf = CprSession.from_bytes(muted_inf).channel("Stereo Out")
    assert ch_inf.volume_raw == 0.0
    assert ch_inf.volume_linear == 0.0
    assert ch_inf.volume_db == pytest.approx(-255.0, abs=1e-6)

    # Extremely low finite dB that underflows float32 raw to 0.0 also normalizes AnchorValue to -255.0
    underflow = patch_channel_volume(boosted, "Stereo Out", -2000.0)
    ch_uf = CprSession.from_bytes(underflow).channel("Stereo Out")
    assert ch_uf.volume_raw == 0.0
    assert ch_uf.volume_db == pytest.approx(-255.0, abs=1e-6)

    with pytest.raises(CprValidationError):
        patch_channel_volume(raw, "Stereo Out", 15.0)
    with pytest.raises(CprValidationError):
        patch_channel_volume(raw, "Stereo Out", float("nan"))
    with pytest.raises(CprNotFoundError):
        patch_channel_volume(raw, "NonExistentChannel", -3.0)


def test_splice_arrangement_relocates_track_map_ppool_and_sibling_boundaries() -> None:
    """Inserting a folder + audio track + Pool entry relocates Track-ID map and PPool cleanly."""
    blank = create_blank_cpr_bytes(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    arr, arr_idx = _extract_arrangement(blank)
    ct = build_archive_class_table(arr)
    pa = read_archive_object_header(arr, 0, ct)
    assert pa is not None
    mroot = read_archive_object_header(arr, pa.payload_offset, ct, limit=pa.end_offset)
    assert mroot is not None
    tl = read_archive_object_header(arr, mroot.payload_offset + 26, ct, limit=mroot.end_offset)
    assert tl is not None and tl.class_name == "MTrackList"

    cnt_off = locate_mtracklist_child_count_offset(arr, tl.payload_offset, tl.end_offset)
    insert_pos = tl.end_offset
    ctx = resolve_class_context_before(arr, insert_pos)

    # 1) Splice a folder at root MTrackList end (verifying sibling boundary doesn't grow previous sibling)
    fld_bytes, rel_ref = build_folder_track_event("Drums", b"", 0, ctx, color_index=2, expanded=True)
    arr1 = splice_arrangement_bytes(
        arr,
        ArchRelocationOp(
            start=insert_pos,
            end=insert_pos,
            replacement=fld_bytes,
            target_container_ref=tl.payload_offset - 8,
            child_count_offset=cnt_off,
            child_count_delta=1,
            extra_track_map_entries=((2, insert_pos + rel_ref),),
        ),
    )

    # 2) Insert an audio track with one audio clip and register clip in PPool
    ct1 = build_archive_class_table(arr1)
    pa1 = read_archive_object_header(arr1, 0, ct1)
    assert pa1 is not None
    mroot1 = read_archive_object_header(arr1, pa1.payload_offset, ct1, limit=pa1.end_offset)
    assert mroot1 is not None
    tl1 = read_archive_object_header(arr1, mroot1.payload_offset + 26, ct1, limit=mroot1.end_offset)
    assert tl1 is not None
    cnt_off1 = locate_mtracklist_child_count_offset(arr1, tl1.payload_offset, tl1.end_offset)
    pos2 = tl1.end_offset
    ctx2 = resolve_class_context_before(arr1, pos2)
    clip_bp = AudioClipBlueprint(
        clip_name="kick",
        wav_filename="kick.wav",
        wav_dir="C:/Audio",
        frames=48000,
        sample_rate=48000.0,
        bit_depth=24,
        channels=2,
        bpm=120.0,
    )
    ev_bp = AudioEventBlueprint(event_name="kick", start_ticks=0.0, length_ticks=960.0, clip=clip_bp)
    trk_bp = AudioTrackBlueprint(
        name="Kick",
        id_string="Audio 01",
        runtime_id=8800,
        bus_uid=166,
        channels=2,
        volume_db=-6.0,
        pre_gain_db=-3.0,
        output_bus_uid=154,
        color_index=1,
    )
    trk_bytes, trk_ref, new_clips, _ = build_audio_track_event(trk_bp, (ev_bp,), pos2, ctx2)
    arr2 = splice_arrangement_bytes(
        arr1,
        ArchRelocationOp(
            start=pos2,
            end=pos2,
            replacement=trk_bytes,
            target_container_ref=tl1.payload_offset - 8,
            child_count_offset=cnt_off1,
            child_count_delta=1,
            extra_track_map_entries=((3, trk_ref),),
        ),
    )
    arr3 = insert_pool_clip_entries(arr2, new_clips)

    # Verify Track-ID map has Input/Output + Drums + Kick entries, and full session parses cleanly
    _moff, _mend, map_entries = locate_track_id_map(arr3, build_archive_class_table(arr3))
    assert len(map_entries) == 3
    rebuilt = replace_section_payload(blank, arr_idx, arr3)
    assert verify_cpr_container(rebuilt, allow_legacy=False).ok
    sess = CprSession.from_bytes(rebuilt)
    assert sess.track("Kick").events[0].clip_name == "kick"
    assert sess.channel("Kick").volume_db == pytest.approx(-6.0, abs=1e-3)
    assert sess.channel("Kick").pre_gain_db == pytest.approx(-3.0, abs=1e-3)
    assert any(p.filename == "kick.wav" for p in sess.pool_clips)


def test_splice_arrangement_rejects_dangling_classref_backref_and_bad_bounds() -> None:
    """Negative deletion that removes a live class or tracked object raises CprCorruptFileError."""
    blank = create_blank_cpr_bytes()
    arr, _ = _extract_arrangement(blank)
    ct = build_archive_class_table(arr)
    # Deleting MTempoTrackEvent (which is referenced by later tracks/MRoot) must fail!
    tempo_off = next(off for off, (cname, _ver) in ct.items() if cname == "MTempoTrackEvent")
    tempo_hdr = read_archive_object_header(arr, tempo_off, ct)
    assert tempo_hdr is not None
    with pytest.raises(CprCorruptFileError):
        splice_arrangement_bytes(
            arr,
            ArchRelocationOp(start=tempo_hdr.header_offset, end=tempo_hdr.end_offset, replacement=b""),
        )

    # Deleting a referenced class definition (e.g. GTreeEntry inside PPool) must fail!
    gte_off = next(off for off, (cname, _ver) in ct.items() if cname == "GTreeEntry")
    with pytest.raises(CprCorruptFileError):
        splice_arrangement_bytes(
            arr,
            ArchRelocationOp(start=gte_off, end=gte_off + 16, replacement=b""),
        )

    # Out-of-bounds splice range or unknown container ref raises CprValidationError
    with pytest.raises(CprValidationError):
        splice_arrangement_bytes(arr, ArchRelocationOp(start=-1, end=0, replacement=b""))
    with pytest.raises(CprValidationError):
        splice_arrangement_bytes(arr, ArchRelocationOp(start=10, end=5, replacement=b""))
    with pytest.raises(CprValidationError):
        splice_arrangement_bytes(
            arr, ArchRelocationOp(start=len(arr) - 1, end=len(arr) - 1, replacement=b"", target_container_ref=0xDEADBEEF)
        )

    # Negative splice (shrinking a non-referenced zero region inside an opaque property) shifts refs backward cleanly
    mroot_off = next(off for off, (cname, _ver) in ct.items() if cname == "MRoot")
    mroot_hdr = read_archive_object_header(arr, mroot_off, ct)
    assert mroot_hdr is not None
    # Insert 16 padding bytes right after MAutoFadeSetting trailer (inside MRoot? No, use a tiny harmless splice on a folder)
    pa = read_archive_object_header(arr, 0, ct)
    assert pa is not None
    tl = read_archive_object_header(arr, mroot_hdr.payload_offset + 26, ct, limit=mroot_hdr.end_offset)
    assert tl is not None
    cnt_off = locate_mtracklist_child_count_offset(arr, tl.payload_offset, tl.end_offset)
    ctx = resolve_class_context_before(arr, tl.end_offset)
    fld_bytes, _ = build_folder_track_event("TempFolder", b"", 0, ctx)
    inserted_pos = tl.end_offset
    with_fld = splice_arrangement_bytes(
        arr,
        ArchRelocationOp(
            start=inserted_pos,
            end=inserted_pos,
            replacement=fld_bytes,
            target_container_ref=tl.payload_offset - 8,
            child_count_offset=cnt_off,
            child_count_delta=1,
        ),
    )
    # Now delete that exact unreferenced folder (negative delta!) and verify byte-exact restoration!
    ct_f = build_archive_class_table(with_fld)
    pa_f = read_archive_object_header(with_fld, 0, ct_f)
    assert pa_f is not None
    mroot_f = read_archive_object_header(with_fld, pa_f.payload_offset, ct_f, limit=pa_f.end_offset)
    assert mroot_f is not None
    tl_f = read_archive_object_header(with_fld, mroot_f.payload_offset + 26, ct_f, limit=mroot_f.end_offset)
    assert tl_f is not None
    cnt_off_f = locate_mtracklist_child_count_offset(with_fld, tl_f.payload_offset, tl_f.end_offset)
    restored = splice_arrangement_bytes(
        with_fld,
        ArchRelocationOp(
            start=inserted_pos,
            end=inserted_pos + len(fld_bytes),
            replacement=b"",
            child_count_offset=cnt_off_f,
            child_count_delta=-1,
        ),
    )
    assert restored == arr
    assert struct.unpack_from(">Q", restored, 0)[0] == struct.unpack_from(">Q", arr, 0)[0]


def test_build_archive_class_table_handles_0xff_preceding_inline_header() -> None:
    """A parent u64 payload size ending in 0xff (e.g. 255 bytes) must not mask the child inline class definition."""
    child = (
        struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)
        + struct.pack(">I", 11)
        + b"GTreeEntry\x00"
        + struct.pack(">HQ", 3, 222)
        + b"\x00" * 222
    )
    assert len(child) == 255
    parent = (
        struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)
        + struct.pack(">I", 6)
        + b"GTree\x00"
        + struct.pack(">HQ", 2, len(child))
        + child
    )
    ct = build_archive_class_table(parent)
    assert ct[0] == ("GTree", 2)
    child_off = len(parent) - len(child)
    assert ct[child_off] == ("GTreeEntry", 3)


def test_relocator_preserves_audiofile_frames_on_obj_ref_collision_and_validates_containers() -> None:
    """Relocation must not corrupt AudioFile.frames when equal to an obj_ref, and must enforce container invariants."""
    # 1) Create Early and Late folders; place LateTrk whose AudioFile.frames equals its own PAudioClip obj_ref
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_folder("Early")
    b.add_folder("Late")
    base = b.build_bytes()
    # First insert LateTrk with a probe frame count to discover its exact PAudioClip obj_ref
    probe_out, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=base,
            tracks=(
                OfflineAudioTrackRequest(
                    name="LateTrk",
                    folder="Late",
                    events=(
                        OfflineAudioEventSpec(
                            wav_path="C:/Audio/late.wav",
                            frames=48000,
                            sample_rate=48000.0,
                            bit_depth=24,
                            channels=1,
                        ),
                    ),
                ),
            ),
        )
    )
    clip_ref_target = CprSession.from_bytes(probe_out).track("LateTrk").events[0].clip_ref
    assert clip_ref_target is not None and clip_ref_target > 0

    # Now build LateTrk with frames == clip_ref_target, then insert EarlyTrk BEFORE it into Early!
    with_late, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=base,
            tracks=(
                OfflineAudioTrackRequest(
                    name="LateTrk",
                    folder="Late",
                    events=(
                        OfflineAudioEventSpec(
                            wav_path="C:/Audio/late.wav",
                            frames=clip_ref_target,
                            sample_rate=48000.0,
                            bit_depth=24,
                            channels=1,
                        ),
                    ),
                ),
            ),
        )
    )
    with_early, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=with_late,
            tracks=(
                OfflineAudioTrackRequest(
                    name="EarlyTrk",
                    folder="Early",
                    events=(
                        OfflineAudioEventSpec(
                            wav_path="C:/Audio/early.wav",
                            frames=24000,
                            sample_rate=48000.0,
                            bit_depth=24,
                            channels=1,
                        ),
                    ),
                ),
            ),
        )
    )
    sess_after = CprSession.from_bytes(with_early)
    late_clip = next(c for c in sess_after.pool_clips if c.filename == "late.wav")
    assert late_clip.length_samples == clip_ref_target

    # 2) collect_archive_objects preserves earliest inline chain start (0 for PArrangement)
    arr, _ = _extract_arrangement(base)
    ct, objs = collect_archive_objects(arr)
    pa = read_archive_object_header(arr, 0, ct)
    assert pa is not None
    assert objs[pa.payload_offset - 8].header_offset == 0

    # 3) Non-enclosing target_container_ref and out-of-bounds/overlapping child_count_offset are rejected
    tempo_off = next(off for off, (cname, _ver) in ct.items() if cname == "MTempoTrackEvent")
    tempo_hdr = read_archive_object_header(arr, tempo_off, ct)
    assert tempo_hdr is not None
    with pytest.raises(CprValidationError, match="does not enclose"):
        splice_arrangement_bytes(
            arr,
            ArchRelocationOp(
                start=len(arr) - 10,
                end=len(arr) - 10,
                replacement=b"0123456789",
                target_container_ref=tempo_hdr.payload_offset - 8,
            ),
        )
    with pytest.raises(CprValidationError, match="out of bounds"):
        splice_arrangement_bytes(arr, ArchRelocationOp(start=0, end=0, replacement=b"", child_count_offset=len(arr)))
    with pytest.raises(CprValidationError, match="overlaps deleted"):
        splice_arrangement_bytes(
            arr,
            ArchRelocationOp(start=100, end=120, replacement=b"", child_count_offset=110, child_count_delta=1),
        )
