"""Unit tests for Cubase 16 ARCH Audio Pool clips, MAudioEvent v6, fades, event patchers, relink, and WAV synth."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

import pytest

from cprlib import (
    CprCorruptFileError,
    CprNotFoundError,
    CprPoolClip,
    CprSession,
    CprUnsupportedVersionError,
    CprValidationError,
    diff_cpr_sessions,
    patch_event_gain,
    patch_event_mute,
    relink_check,
    verify_cpr_container,
    write_placeholder_wav,
)
from cprlib.lowlevel import encode_bom_string, extract_archive_pool_and_events, rebuild_rif2_container


def _len_ascii(text: str, *, nul: bool = True) -> bytes:
    raw = text.encode("ascii") + (b"\x00" if nul else b"")
    return struct.pack(">I", len(raw)) + raw


def _obj_inline(cls_name: str, payload: bytes, *, ver: int = 0) -> bytes:
    return b"\xff\xff\xff\xff\xff\xff\xff\xff" + _len_ascii(cls_name) + struct.pack(">HQ", ver, len(payload)) + payload


def _obj_chain(base_cls: str, base_ver: int, sub_cls: str, sub_ver: int, payload: bytes) -> bytes:
    return (
        b"\xff\xff\xff\xff\xff\xff\xff\xfe"
        + _len_ascii(base_cls)
        + struct.pack(">H", base_ver)
        + b"\xff\xff\xff\xff\xff\xff\xff\xff"
        + _len_ascii(sub_cls)
        + struct.pack(">HQ", sub_ver, len(payload))
        + payload
    )


def _root_payload(name: str, cls_name: str) -> bytes:
    return _len_ascii(name, nul=False) + _len_ascii(cls_name, nul=False)


def _make_fnpath_payload(filename: str, directory: str) -> bytes:
    return (
        encode_bom_string(filename)
        + b"WAVE"
        + encode_bom_string("wav")
        + encode_bom_string("wav")
        + encode_bom_string("Wave File")
        + struct.pack(">IH", 1, 0)
        + encode_bom_string(directory)
    )


def _make_paudio_clip(
    clip_name: str,
    filename: str,
    directory: str,
    orig_dir: str,
    *,
    channels: int = 2,
    bit_depth: int = 24,
    sample_rate: float = 48000.0,
    length_samples: int = 240000,
    warp_ticks: float = 3840.0,
    tempo: float = 96.0,
) -> bytes:
    fnpath = _obj_chain("FPath", 0, "FNPath", 0, _make_fnpath_payload(filename, directory))
    grid_def = _obj_inline("PGridDefinition", struct.pack(">IIIff", 4, 4, 8, tempo, tempo) + b"\x00" * 12)
    orig_fn = _obj_inline("FNPath", _make_fnpath_payload(filename, orig_dir))
    warp = _obj_chain(
        "PWarpScale",
        0,
        "PAudioWarpScale",
        2,
        struct.pack(">Idddd", 2, 0.0, 0.0, float(length_samples), warp_ticks) + b"\x00" * 48,
    )
    props = (
        struct.pack(">I", 3)
        + _len_ascii("GridDef")
        + struct.pack(">H", 0x0022)
        + grid_def
        + _len_ascii("OrigPath")
        + struct.pack(">H", 0x0022)
        + orig_fn
        + _len_ascii("Warpscale")
        + struct.pack(">H", 0x0022)
        + warp
    )
    bpf = channels * (bit_depth // 8)
    af_payload = struct.pack(">QHHHfQ", length_samples, bit_depth, bpf, channels, sample_rate, 0) + b"\x00" * 10
    af_obj = _obj_inline("AudioFile", af_payload, ver=1)
    cluster = _obj_chain("AudioStream", 0, "AudioCluster", 0, struct.pack(">QHI", 0, 2, 1) + af_obj)
    body = (
        encode_bom_string(clip_name)
        + struct.pack(">IQQI", 0, 0x1F1, 0x2FE, 0)
        + fnpath
        + b"\x00" * 18
        + props
        + cluster
    )
    return _obj_chain("PMediaDescriptor", 1, "PAudioClip", 4, body)


def _make_fade_obj(cls_name: str, fade_ticks: float, *, is_in: bool) -> bytes:
    y0, y1 = (0.0, 1.0) if is_in else (1.0, 0.0)
    interp_payload = struct.pack(">Idddddddd", 2, 0.0, y0, fade_ticks, y1, 0.0, fade_ticks, 0.0, 1.0)
    interp = _obj_chain("MInterpolator", 0, "MLinearInterpolator", 0, interp_payload)
    body = interp + struct.pack(">d", 0.5)
    return _obj_chain("MFade", 3, cls_name, 0, body)


def _make_audio_event(
    *,
    flags: int,
    pos_ticks: float,
    len_ticks: float,
    off_ticks: float,
    clip_bytes_or_ref: bytes,
    ev_name: str,
    gain_linear: float = 1.0,
    fade_in_ticks: float | None = None,
    fade_out_ticks: float | None = None,
) -> bytes:
    fi = _make_fade_obj("MFadeIn", fade_in_ticks, is_in=True) if fade_in_ticks is not None else b"\x00" * 8
    fo = _make_fade_obj("MFadeOut", fade_out_ticks, is_in=False) if fade_out_ticks is not None else b"\x00" * 8
    payload = (
        struct.pack(">Hddd", flags, pos_ticks, len_ticks, off_ticks)
        + clip_bytes_or_ref
        + struct.pack(">Q", 1)
        + fi
        + fo
        + b"\x00" * 8
        + encode_bom_string(ev_name)
        + struct.pack(">If", 0, gain_linear)
        + b"\x00" * 16
    )
    return _obj_inline("MAudioEvent", payload, ver=6)


def _make_audio_track(name: str, events: list[bytes]) -> bytes:
    mlist_body = encode_bom_string(name) + struct.pack(">IQQI", 0, 0x1F1, 0x2FE, len(events)) + b"".join(events)
    mlist = _obj_inline("MListNode", mlist_body)
    return _obj_inline("MAudioTrackEvent", b"\x00" * 26 + mlist)


def _build_archive_project(tracks_bytes: list[bytes]) -> bytes:
    tl_payload = struct.pack(">IIdHI", 0, 1, 1.0, 0, len(tracks_bytes)) + b"".join(tracks_bytes)
    top_tl = _obj_inline("MTrackList", tl_payload)
    mroot = _obj_inline("MRoot", b"\x00" * 26 + top_tl)
    arr_arch = _obj_inline("PArrangement", mroot)
    return rebuild_rif2_container([("ROOT", _root_payload("Arrangement1", "PArrangement")), ("ARCH", arr_arch)])


def test_archive_pool_events_subclips_clip_gain_fades_and_mute() -> None:
    """Verify Cubase 16 ARCH Pool clips, AudioFile metadata, subclip back-refs, fades, gain, and mute."""
    clip = _make_paudio_clip("drum_loop", "drum_loop.wav", "C:\\proj\\Audio\\", "C:\\src\\", channels=2)
    # Build once to discover exact PAudioClip header_offset inside Arrangement1 for Ev[1] back-ref
    ev0 = _make_audio_event(
        flags=0,
        pos_ticks=0.0,
        len_ticks=1920.0,
        off_ticks=0.0,
        clip_bytes_or_ref=clip,
        ev_name="drum_loop",
        gain_linear=10.0 ** (-6.0 / 20.0),
        fade_in_ticks=96.0,
        fade_out_ticks=192.0,
    )
    probe_data = _build_archive_project([_make_audio_track("Audio 1", [ev0])])
    probe_sess = CprSession.from_bytes(probe_data, bpm=120.0, sample_rate=48000)
    clip_ref = probe_sess.pool_clips[0].clip_ref
    assert clip_ref is not None

    ev1 = _make_audio_event(
        flags=0x0002,
        pos_ticks=1920.0,
        len_ticks=1920.0,
        off_ticks=1920.0,
        clip_bytes_or_ref=struct.pack(">Q", clip_ref),
        ev_name="drum_loop",
        gain_linear=10.0 ** (-6.0 / 20.0),
    )
    data = _build_archive_project([_make_audio_track("Audio 1", [ev0, ev1]), _make_audio_track("Empty Audio", [])])
    sess = CprSession.from_bytes(data, bpm=120.0, sample_rate=48000)

    assert len(sess.pool_clips) == 1
    pc = sess.pool_clips[0]
    assert pc.name == "drum_loop" and pc.filename == "drum_loop.wav" and pc.file_type == "WAVE"
    assert pc.directory == "C:\\proj\\Audio\\" and pc.orig_directory == "C:\\src\\"
    assert pc.sample_rate == 48000.0 and pc.bit_depth == 24 and pc.channels == 2 and pc.length_samples == 240000
    assert pc.follow_tempo is True and pc.tempo_a == 96.0

    assert len(sess.track("Empty Audio").events) == 0
    e0, e1 = sess.track("Audio 1").events
    assert e0.source_file == "drum_loop.wav" and e0.length_samples == 120000.0 and e0.length_sec == 2.5
    assert e0.gain_db == -6.0 and e0.muted is False
    assert e0.has_fade_in is True and e0.fade_in_ticks == 96.0 and e0.fade_in_sec == 0.1
    assert e0.has_fade_out is True and e0.fade_out_ticks == 192.0 and e0.fade_out_sec == 0.2
    assert e1.source_file == "drum_loop.wav" and e1.source_offset_samples == 120000.0 and e1.muted is True
    assert pc.clip_ref == e0.clip_ref == e1.clip_ref == clip_ref


def test_in_place_event_gain_and_mute_patchers_round_trip_and_diffing() -> None:
    """Verify patch_event_gain and patch_event_mute preserve file size, non-mute flags, and diff cleanly."""
    clip = _make_paudio_clip("vox", "vox.wav", "C:\\proj\\Audio\\", "C:\\src\\", channels=1)
    ev0 = _make_audio_event(
        flags=0x0001, pos_ticks=0.0, len_ticks=3840.0, off_ticks=0.0, clip_bytes_or_ref=clip, ev_name="vox"
    )
    orig = _build_archive_project([_make_audio_track("Lead Vox", [ev0])])

    p1 = patch_event_gain(orig, "Lead Vox", 0, -3.5)
    p2 = patch_event_mute(p1, "Lead Vox", 0, True)
    assert len(p2) == len(orig)
    assert verify_cpr_container(p2, allow_legacy=False).ok

    s_orig = CprSession.from_bytes(orig, bpm=120.0, sample_rate=48000)
    s_new = CprSession.from_bytes(p2, bpm=120.0, sample_rate=48000)
    ev = s_new.track("Lead Vox").events[0]
    assert ev.gain_db == -3.5 and ev.muted is True and ev.flags == 0x0003

    p3 = patch_event_mute(p2, "Lead Vox", 0, False)
    ev_unmuted = CprSession.from_bytes(p3, bpm=120.0, sample_rate=48000).track("Lead Vox").events[0]
    assert ev_unmuted.muted is False and ev_unmuted.flags == 0x0001

    sdiff = diff_cpr_sessions(s_orig, s_new, include_records=False)
    assert "events" in sdiff.track_changes["Lead Vox"] and sdiff.has_changes is True


def test_event_patchers_validation_ambiguity_and_error_paths() -> None:
    """Reject ambiguous track names, non-audio tracks, empty tracks, bad types/ranges, and legacy RIFF."""
    clip = _make_paudio_clip("gtr", "gtr.wav", "C:\\proj\\Audio\\", "C:\\src\\")
    ev = _make_audio_event(
        flags=0, pos_ticks=0.0, len_ticks=3840.0, off_ticks=0.0, clip_bytes_or_ref=clip, ev_name="gtr"
    )
    dev_trk = _obj_inline("MDeviceTrackEvent", b"\x00" * 26 + _obj_inline("MListNode", encode_bom_string("Bus 1")))
    dup = _build_archive_project([_make_audio_track("Guitar", [ev]), _make_audio_track("Guitar", []), dev_trk])

    with pytest.raises(CprValidationError, match="Ambiguous"):
        patch_event_gain(dup, "Guitar", 0, -6.0)
    ok = patch_event_gain(dup, "Guitar", 0, -6.0, track_index=0)
    assert CprSession.from_bytes(ok).tracks[0].events[0].gain_db == -6.0

    with pytest.raises(CprNotFoundError, match="no audio events"):
        patch_event_gain(dup, "Guitar", 0, -6.0, track_index=1)
    with pytest.raises(CprNotFoundError, match="out of range"):
        patch_event_mute(dup, "Guitar", 5, True, track_index=0)
    with pytest.raises(CprValidationError, match="not an audio track"):
        patch_event_mute(dup, "Bus 1", 0, True)
    with pytest.raises(CprValidationError, match="real number"):
        patch_event_gain(dup, "Guitar", 0, True, track_index=0)
    with pytest.raises(CprValidationError, match="within"):
        patch_event_gain(dup, "Guitar", 0, 99.0, track_index=0)
    with pytest.raises(CprValidationError, match="bool"):
        patch_event_mute(dup, "Guitar", 0, 1, track_index=0)  # type: ignore[arg-type]
    with pytest.raises(CprValidationError, match="non-negative"):
        patch_event_mute(dup, "Guitar", True, True, track_index=0)  # type: ignore[arg-type]

    legacy = b"RIFF" + struct.pack(">I", 4) + b"NUND"
    with pytest.raises(CprUnsupportedVersionError):
        patch_event_gain(legacy, "Guitar", 0, -6.0)


def test_relink_check_and_write_placeholder_wav(tmp_path: Path) -> None:
    """Verify placeholder WAV synthesis (16/24-bit, mono/stereo) and relink_check found/relocated/missing."""
    audio_dir = tmp_path / "proj" / "Audio"
    alt_dir = tmp_path / "fallback"
    p_found = write_placeholder_wav(
        audio_dir / "kick.wav", sample_rate=48000, bit_depth=24, channels=1, duration_sec=0.1, frequency_hz=440.0
    )
    p_reloc = write_placeholder_wav(
        alt_dir / "snare.wav", sample_rate=44100, bit_depth=16, channels=2, duration_sec=0.05
    )

    with wave.open(str(p_found), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()) == (1, 3, 48000, 4800)
    with wave.open(str(p_reloc), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()) == (2, 2, 44100, 2205)

    clips = (
        CprPoolClip(1, "kick", "kick.wav", directory=str(audio_dir)),
        CprPoolClip(2, "snare", "snare.wav", directory=str(tmp_path / "moved")),
        CprPoolClip(3, "missing", "gone.wav", directory=str(tmp_path / "moved")),
    )
    report = relink_check(clips, project_dir=tmp_path / "proj", search_dirs=(alt_dir,))
    assert (report.total_clips, report.found_count, report.relocated_count, report.missing_count) == (3, 1, 1, 1)
    assert [e.status for e in report.entries] == ["found", "relocated", "missing"]

    with pytest.raises(CprValidationError, match="bit_depth"):
        write_placeholder_wav(tmp_path / "bad.wav", bit_depth=32)
    with pytest.raises(CprValidationError, match="duration_sec"):
        write_placeholder_wav(tmp_path / "bad.wav", duration_sec=math.nan)

    # Full-scale amplitude=1.0 succeeds; huge duration fails BEFORE creating parent directories
    full_scale = write_placeholder_wav(
        tmp_path / "fs.wav",
        sample_rate=8000,
        bit_depth=16,
        channels=1,
        duration_sec=0.02,
        frequency_hz=440.0,
        amplitude=1.0,
    )
    assert full_scale.is_file()
    uncreated_dir = tmp_path / "never_created"
    with pytest.raises(CprValidationError, match="exceeds"):
        write_placeholder_wav(uncreated_dir / "huge.wav", sample_rate=48000, duration_sec=1e308)
    assert not uncreated_dir.exists()

    # Path traversal and absolute filenames in relink_check must never probe outside project_dir
    secret = tmp_path / "secret.wav"
    secret.write_bytes(b"RIFF")
    unsafe_clips = (
        CprPoolClip(10, "trav", "../secret.wav", directory=str(tmp_path / "proj")),
        CprPoolClip(11, "abs", str(secret), directory=str(tmp_path / "proj")),
        CprPoolClip(12, "ws", "   ", directory=str(tmp_path / "proj")),
    )
    unsafe_rep = relink_check(unsafe_clips, project_dir=tmp_path / "proj", search_dirs=(tmp_path,))
    assert unsafe_rep.found_count == 0 and unsafe_rep.relocated_count == 0 and unsafe_rep.missing_count == 3


def test_unused_pool_gtree_empty_event_name_malformed_tails_and_nan_safety() -> None:
    """Verify unused PPool GTreeEntry clips, empty event names, corrupt tails, NaN/tiny-SR safety, and dataclass diff."""
    used_clip = _make_paudio_clip("used", "used.wav", "C:\\proj\\Audio\\", "C:\\src\\", sample_rate=0.1)
    unused_clip1 = _make_paudio_clip("unused1", "unused1.wav", "C:\\proj\\Audio\\", "C:\\src\\")
    unused_clip2 = _make_paudio_clip("unused2", "unused2.wav", "C:\\proj\\Audio\\", "C:\\src\\")

    # Event 0 has empty display name (u32(0)), Event 1 has NaN pos_ticks (skipped), Event 2 has bad gain prefix
    ev_empty_name_payload = (
        struct.pack(">Hddd", 0, 0.0, 3840.0, 0.0)
        + used_clip
        + struct.pack(">Q", 1)
        + b"\x00" * 24  # fi, fo, env
        + struct.pack(">IIf", 0, 0, 0.5)  # empty ev_name + u32(0) + gain=0.5
        + b"\x00" * 16
    )
    ev_empty_name = _obj_inline("MAudioEvent", ev_empty_name_payload, ver=6)
    ev_nan = _obj_inline(
        "MAudioEvent",
        struct.pack(">Hddd", 0, math.nan, 3840.0, 0.0) + b"\x00" * 40,
        ver=6,
    )
    ev_bad_tail = _obj_inline(
        "MAudioEvent",
        struct.pack(">Hddd", 0, 0.0, 3840.0, 0.0)
        + b"\x00" * 8
        + struct.pack(">Q", 1)
        + b"\x00" * 24
        + encode_bom_string("bad")
        + struct.pack(">If", 0xDEADBEEF, 1.0),
        ver=6,
    )
    gt_unused1 = _obj_inline(
        "GTreeEntry", unused_clip1 + struct.pack(">HI", 0x0263, 0) + encode_bom_string("unused1"), ver=3
    )
    gt_unused2 = _obj_inline(
        "GTreeEntry", unused_clip2 + struct.pack(">HI", 0x0263, 0) + encode_bom_string("unused2"), ver=3
    )
    gt_audio = _obj_inline(
        "GTreeEntry",
        b"\x00" * 8 + struct.pack(">HI", 0x0242, 2) + gt_unused1 + gt_unused2 + encode_bom_string("Audio"),
        ver=3,
    )
    gt_root = _obj_inline(
        "GTreeEntry", b"\x00" * 8 + struct.pack(">HI", 0x0270, 1) + gt_audio + encode_bom_string("Media"), ver=3
    )
    ppool = _obj_inline("PPool", _obj_inline("GTree", gt_root, ver=2), ver=5)

    trk = _make_audio_track("Audio 1", [ev_empty_name, ev_nan, ev_bad_tail])
    tl_payload = struct.pack(">IIdHI", 0, 1, 1.0, 0, 1) + trk
    arr_arch = _obj_inline(
        "PArrangement", _obj_inline("MRoot", b"\x00" * 26 + _obj_inline("MTrackList", tl_payload) + ppool)
    )
    data = rebuild_rif2_container([("ROOT", _root_payload("Arrangement1", "PArrangement")), ("ARCH", arr_arch)])

    sess = CprSession.from_bytes(data, bpm=120.0, sample_rate=48000)
    assert {c.filename for c in sess.pool_clips} == {"used.wav", "unused1.wav", "unused2.wav"}
    assert sess.unused_audio_files() == ("unused1.wav", "unused2.wav")
    # NaN event skipped -> 2 valid events remain; empty-name event gain parsed & patchable; bad-prefix event unpatchable
    evs = sess.track("Audio 1").events
    assert len(evs) == 2 and evs[0].gain_linear == 0.5 and evs[1].gain_linear is None
    patched = patch_event_gain(data, "Audio 1", 0, -3.0)
    assert CprSession.from_bytes(patched, bpm=120.0, sample_rate=48000).track("Audio 1").events[0].gain_db == -3.0
    with pytest.raises(CprCorruptFileError, match="no writable linear gain"):
        patch_event_gain(data, "Audio 1", 1, -3.0)

    # bpm=inf does not crash extract_archive_pool_and_events; sample_rate<=0 rejected
    extract_archive_pool_and_events(data, sess.header, (), bpm=math.inf, sample_rate=48000)
    with pytest.raises(CprValidationError, match="sample_rate"):
        extract_archive_pool_and_events(data, sess.header, (), bpm=120.0, sample_rate=0)

    # Self-diff of parsed session with edge-case events must report zero changes
    assert diff_cpr_sessions(sess, sess).has_changes is False

    # Empty-track project whose PPool introduces inline GTree/GTreeEntry classes during walk must not mutate-during-iter
    empty_gt_root = _obj_inline(
        "GTreeEntry", b"\x00" * 8 + struct.pack(">HI", 0x0270, 0) + encode_bom_string("Media"), ver=3
    )
    empty_ppool = _obj_inline("PPool", _obj_inline("GTree", empty_gt_root, ver=2), ver=5)
    empty_arr = _obj_inline("PArrangement", _obj_inline("MRoot", b"\x00" * 26 + empty_ppool))
    empty_cpr = rebuild_rif2_container([("ROOT", _root_payload("Arrangement1", "PArrangement")), ("ARCH", empty_arr)])
    assert CprSession.from_bytes(empty_cpr, bpm=120.0, sample_rate=48000).pool_clips == ()
