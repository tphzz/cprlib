"""Tests for zero-donor synthesis, offline batch writer, builder, JSON specs, editor, and CLI."""

from __future__ import annotations

from pathlib import Path
import struct

import pytest

from cprlib import (
    CprCorruptFileError,
    CprNotFoundError,
    CprSession,
    CprSessionBuilder,
    CprSessionEditor,
    CprSessionSpec,
    CprUnsupportedVersionError,
    CprValidationError,
    OfflineAudioEventSpec,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineFolderRequest,
    build_offline_cpr_bytes,
    create_blank_cpr_bytes,
    verify_cpr_container,
    write_offline_cpr_session,
    write_placeholder_wav,
)
from cprlib.cli import main as cli_main
from cprlib.lowlevel import build_archive_class_table, find_arch_section, parse_cpr_container


def _write_ieee_float_wav(path: Path, *, sample_rate: int = 48000, channels: int = 2, frames: int = 4800) -> Path:
    """Write a tiny valid 32-bit IEEE float WAV file for testing WAV header probing."""
    block_align = channels * 4
    byte_rate = sample_rate * block_align
    data_size = frames * block_align
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, channels, sample_rate, byte_rate, block_align, 32)
    data_chunk = struct.pack("<4sI", b"data", data_size) + b"\x00" * data_size
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    path.write_bytes(riff + fmt_chunk + data_chunk)
    return path


def test_create_blank_cpr_bytes_across_rates_depths_and_time_signatures() -> None:
    """Zero-donor blank .cpr synthesis supports 44.1/48/96 kHz, 16/24/32i/32f/64f, custom BPM & time signatures."""
    cases = [
        (44100.0, 16, False, "int16", 173, 24, 100.0, (3, 4)),
        (48000.0, 24, False, "int24", 173, 24, 128.0, (4, 4)),
        (48000.0, 32, False, "int32", 173, 24, 120.0, (4, 4)),
        (96000.0, 32, True, "float32", 175, 32, 145.5, (6, 8)),
        (96000.0, 64, True, "float64", 175, 32, 110.0, (5, 4)),
    ]
    for sr, bd, is_flt, expected_fmt, expected_setup_len, expected_legacy_bits, bpm, ts in cases:
        raw = create_blank_cpr_bytes(
            sample_rate=sr,
            bit_depth=bd,
            is_float=is_flt,
            bpm=bpm,
            time_signature=ts,
            project_name="BlankCheck.cpr",
            author="UnitTest",
        )
        assert verify_cpr_container(raw, allow_legacy=False).ok
        sess = CprSession.from_bytes(raw)
        assert sess.info.is_64bit is True
        assert sess.settings.sample_rate == pytest.approx(sr, abs=1e-2)
        assert sess.settings.bit_depth == bd
        assert sess.settings.sample_format == expected_fmt
        assert sess.info.bpm == pytest.approx(bpm, abs=1e-2)
        assert sess.settings.time_signature == ts
        assert sess.window_view.active_window == "project"
        assert sess.window_view.vertical_scroll == 0
        assert sess.window_view.zoom_left == pytest.approx(0.0, abs=1e-6)
        assert any(ch.name == "Stereo Out" for ch in sess.channels)
        # Verify exact PArrangeSetup payload length and legacy sample-size field at +52
        setup_pos = raw.index(b"PArrangeSetup\x00")
        setup_len = int(struct.unpack_from(">Q", raw, setup_pos + 16)[0])
        legacy_bits = int(struct.unpack_from(">I", raw, setup_pos + 24 + 52)[0])
        assert setup_len == expected_setup_len
        assert legacy_bits == expected_legacy_bits

    # Validation guards
    with pytest.raises(CprValidationError):
        create_blank_cpr_bytes(bit_depth=24, is_float=True)
    with pytest.raises(CprValidationError):
        create_blank_cpr_bytes(bit_depth=64, is_float=False)
    with pytest.raises(CprValidationError):
        create_blank_cpr_bytes(sample_rate=100.0)
    with pytest.raises(CprValidationError):
        create_blank_cpr_bytes(bpm=0.0)
    with pytest.raises(CprValidationError):
        create_blank_cpr_bytes(time_signature=(4, 3))


def test_builder_strip_silence_dedup_float_wav_and_spec_json_round_trip(tmp_path: Path) -> None:
    """CprSessionBuilder creates nested folders, Mono/Stereo tracks, Strip Silence subclips, and JSON specs."""
    src_dir = tmp_path / "src_audio"
    src_dir.mkdir()
    kick_wav = write_placeholder_wav(src_dir / "kick.wav", duration_sec=2.0, sample_rate=48000, channels=1, bit_depth=24)
    oh_wav = _write_ieee_float_wav(src_dir / "overheads.wav", sample_rate=48000, channels=2, frames=48000)

    builder = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0, time_signature=(4, 4), author="Engineer")
    drums = builder.add_folder("Drums", color_index=2)
    shells = builder.add_folder("Shells", parent=drums, color_index=3, expanded=False)

    # Strip Silence track: 2 subclips referencing the SAME kick.wav -> 1 deduplicated Pool PAudioClip!
    (
        builder.add_audio_track("Kick", folder=shells, volume_db=-6.0, pre_gain_db=-3.0, pan=-0.25, color_index=1)
        .add_event(kick_wav, start_sec=0.5, length_sec=0.4, offset_sec=0.5, gain_db=-2.0, fade_in_ms=25.0, fade_out_ms=50.0)
        .add_event(kick_wav, start_sec=1.2, length_sec=0.5, offset_sec=1.2, gain_db=1.5, muted=True, fade_in_ms=10.0)
    )
    # Stereo float-WAV track using same builder
    (
        builder.add_audio_track("Overheads", folder=drums, volume_db=3.0, phase_invert=True, color_index=5)
        .add_event(oh_wav, start_sec=0.0, gain_db=0.0)
    )

    # JSON spec round-trip
    spec = builder.to_spec()
    spec_path = tmp_path / "session_spec.json"
    spec_path.write_text(spec.to_json(), encoding="utf-8")
    loaded_spec = CprSessionSpec.from_file(spec_path)
    assert loaded_spec == spec

    out_dir = tmp_path / "out_project"
    out_cpr = out_dir / "MixSession.cpr"
    res = CprSessionBuilder.from_spec(loaded_spec).save(out_cpr, copy_audio_files=True)
    assert res.is_zero_donor is True
    assert res.folders_added == 2
    assert res.tracks_added == 2
    assert res.events_added == 3
    assert res.clips_registered == 2  # Kick subclips deduplicated into 1 clip + Overheads = 2!
    assert len(res.copied_audio_files) == 2
    assert (out_dir / "Audio" / "kick.wav").is_file()
    assert (out_dir / "Audio" / "overheads.wav").is_file()

    sess = CprSession.open(out_cpr)
    assert sess.relink_check().missing_count == 0
    kick_trk = sess.track("Kick")
    assert kick_trk.folder_path == ("Drums", "Shells")
    assert kick_trk.channels == 1
    assert kick_trk.color_index == 1
    assert len(kick_trk.events) == 2
    assert kick_trk.events[0].clip_ref == kick_trk.events[1].clip_ref
    assert kick_trk.events[0].gain_db == pytest.approx(-2.0, abs=0.02)
    assert kick_trk.events[0].fade_in_ticks == pytest.approx(24.0, abs=0.5)
    assert kick_trk.events[0].fade_out_ticks == pytest.approx(48.0, abs=0.5)
    assert kick_trk.events[1].muted is True

    kick_ch = sess.channel("Kick")
    assert kick_ch.channel_type == "audio"
    assert kick_ch.volume_db == pytest.approx(-6.0, abs=1e-3)
    assert kick_ch.pre_gain_db == pytest.approx(-3.0, abs=1e-3)
    assert kick_ch.pan == pytest.approx(-0.25, abs=1e-3)

    oh_ch = sess.channel("Overheads")
    assert oh_ch.channel_type == "audio"
    assert oh_ch.volume_db == pytest.approx(3.0, abs=1e-3)
    assert oh_ch.phase_invert is True
    assert len(sess.pool_clips) == 2


def test_offline_writer_template_injection_preserves_existing_tracks_and_routes_buses(tmp_path: Path) -> None:
    """Injecting folders, tracks, and clips into an existing .cpr template preserves prior tracks & settings."""
    wav1 = write_placeholder_wav(tmp_path / "bass.wav", duration_sec=1.0, sample_rate=48000, channels=1, bit_depth=24)
    wav2 = write_placeholder_wav(tmp_path / "vox.wav", duration_sec=1.0, sample_rate=48000, channels=2, bit_depth=24)

    # First create a synthetic template with an existing folder and track
    tmpl_builder = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=125.0)
    rhythm = tmpl_builder.add_folder("Rhythm", color_index=4)
    tmpl_builder.add_audio_track("ExistingBass", folder=rhythm, volume_db=-4.0).add_event(wav1, start_sec=0.0)
    tmpl_path = tmp_path / "template.cpr"
    tmpl_builder.save(tmpl_path)

    # Now inject a new folder + track into the existing folder AND a track into the newly created folder
    req = OfflineCprWriteRequest(
        template_path=tmpl_path,
        folders=(OfflineFolderRequest(name="Vocals", color_index=9),),
        tracks=(
            OfflineAudioTrackRequest(
                name="BassDI",
                folder="Rhythm",
                output_bus="Stereo Out",
                volume_db=-8.0,
                pre_gain_db=2.0,
                events=(OfflineAudioEventSpec(wav_path=wav1, start_sec=0.5),),
            ),
            OfflineAudioTrackRequest(
                name="LeadVox",
                folder="Vocals",
                output_bus="Stereo Out",
                volume_db=-3.0,
                events=(OfflineAudioEventSpec(wav_path=wav2, start_sec=1.0, gain_db=-1.5),),
            ),
        ),
        initial_view="project",
        deselect_tracks=True,
    )
    out_path = tmp_path / "injected.cpr"
    res = write_offline_cpr_session(req, out_path)
    assert res.is_zero_donor is False
    assert res.folders_added == 1
    assert res.tracks_added == 2

    sess = CprSession.open(out_path)
    assert sess.info.bpm == pytest.approx(125.0, abs=1e-2)
    assert sess.track("ExistingBass").folder_path == ("Rhythm",)
    assert sess.channel("ExistingBass").volume_db == pytest.approx(-4.0, abs=1e-3)
    assert sess.track("BassDI").folder_path == ("Rhythm",)
    assert sess.channel("BassDI").volume_db == pytest.approx(-8.0, abs=1e-3)
    assert sess.channel("BassDI").pre_gain_db == pytest.approx(2.0, abs=1e-3)
    assert sess.track("LeadVox").folder_path == ("Vocals",)
    assert sess.track("LeadVox").events[0].gain_db == pytest.approx(-1.5, abs=0.02)
    assert sess.window_view.active_window == "project"

    # Unknown output bus or unknown target folder fails explicitly
    with pytest.raises(CprNotFoundError):
        build_offline_cpr_bytes(
            OfflineCprWriteRequest(
                template_path=tmpl_path,
                tracks=(OfflineAudioTrackRequest(name="BadBus", output_bus="NoSuchBus"),),
            )
        )
    with pytest.raises(CprNotFoundError):
        build_offline_cpr_bytes(
            OfflineCprWriteRequest(
                template_path=tmpl_path,
                tracks=(OfflineAudioTrackRequest(name="BadFolder", folder="NoSuchFolder"),),
            )
        )


def test_session_editor_fluent_patching_and_structural_additions(tmp_path: Path) -> None:
    """CprSession.edit() chains surgical patches and structural folder/track additions cleanly."""
    wav = write_placeholder_wav(tmp_path / "snare.wav", duration_sec=1.0, sample_rate=48000, channels=1, bit_depth=24)
    base_bytes = (
        CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
        .build_bytes()
    )
    sess0 = CprSession.from_bytes(base_bytes)
    edited_path = tmp_path / "edited.cpr"
    with sess0.edit() as ed:
        assert isinstance(ed, CprSessionEditor)
        (
            ed.add_folder("Percussion", color_index=6)
            .add_audio_track(
                OfflineAudioTrackRequest(
                    name="Snare",
                    folder="Percussion",
                    volume_db=-3.0,
                    color_index=2,
                    events=(OfflineAudioEventSpec(wav_path=wav, start_sec=0.0),),
                )
            )
            .set_channel_volume("Snare", -9.0)
            .set_channel_pre_gain("Snare", 4.5)
            .set_channel_phase("Snare", True)
            .set_channel_pan("Snare", 0.5)
            .set_track_color("Snare", 11)
            .set_event_gain("Snare", 0, -4.0)
            .set_event_mute("Snare", 0, True)
            .set_window_view("project", vertical_scroll=0, zoom_left=0.0, deselect_tracks=True)
            .save(edited_path)
        )

    sess1 = CprSession.open(edited_path)
    snare_trk = sess1.track("Snare")
    assert snare_trk.folder_path == ("Percussion",)
    assert snare_trk.color_index == 11
    assert snare_trk.events[0].gain_db == pytest.approx(-4.0, abs=0.02)
    assert snare_trk.events[0].muted is True
    snare_ch = sess1.channel("Snare")
    assert snare_ch.volume_db == pytest.approx(-9.0, abs=1e-3)
    assert snare_ch.pre_gain_db == pytest.approx(4.5, abs=1e-3)
    assert snare_ch.phase_invert is True
    assert snare_ch.pan == pytest.approx(0.5, abs=1e-3)


def test_cli_create_and_set_view_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI ``cprlib create`` (direct & from JSON spec) and ``cprlib set-view`` produce valid .cpr files."""
    blank_out = tmp_path / "cli_blank.cpr"
    rc = cli_main(["create", str(blank_out), "--sample-rate", "48000", "--bit-depth", "24", "--bpm", "132", "--time-signature", "3/4"])
    assert rc == 0
    assert "zero-donor" in capsys.readouterr().out
    sess = CprSession.open(blank_out)
    assert sess.info.bpm == pytest.approx(132.0, abs=1e-2)
    assert sess.settings.time_signature == (3, 4)

    # CLI --float defaults to 32-bit float and --bit-depth 64 implies 64-bit float
    flt32_out = tmp_path / "cli_flt32.cpr"
    assert cli_main(["create", str(flt32_out), "--float"]) == 0
    assert CprSession.open(flt32_out).settings.sample_format == "float32"
    flt64_out = tmp_path / "cli_flt64.cpr"
    assert cli_main(["create", str(flt64_out), "--bit-depth", "64"]) == 0
    assert CprSession.open(flt64_out).settings.sample_format == "float64"
    capsys.readouterr()

    # Create from JSON spec (with --float override upgrading 24-bit spec -> 32-bit float)
    wav = write_placeholder_wav(tmp_path / "pad.wav", duration_sec=0.5, sample_rate=48000, channels=2, bit_depth=24)
    spec = CprSessionSpec(
        sample_rate=48000.0,
        bit_depth=24,
        bpm=110.0,
        folders=(OfflineFolderRequest(name="Synths"),),
        tracks=(
            OfflineAudioTrackRequest(
                name="Pad",
                folder="Synths",
                volume_db=-5.0,
                events=(OfflineAudioEventSpec(wav_path=wav, start_sec=0.0),),
            ),
        ),
    )
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(spec.to_json(), encoding="utf-8")
    spec_out = tmp_path / "cli_spec.cpr"
    rc2 = cli_main(["create", str(spec_out), "--spec", str(spec_file), "--float", "--copy-audio"])
    assert rc2 == 0
    assert CprSession.open(spec_out).settings.sample_format == "float32"
    assert "1 track(s)" in capsys.readouterr().out
    assert (tmp_path / "Audio" / "pad.wav").is_file()

    # set-view subcommand
    view_out = tmp_path / "cli_view.cpr"
    rc3 = cli_main(["set-view", str(spec_out), str(view_out), "--view", "project", "--scroll", "0", "--zoom-left", "0", "--deselect"])
    assert rc3 == 0
    assert "view=project" in capsys.readouterr().out
    sess_view = CprSession.open(view_out)
    assert sess_view.window_view.active_window == "project"
    assert sess_view.window_view.vertical_scroll == 0

    # CLI flags cleanly override --spec fields
    override_out = tmp_path / "cli_override.cpr"
    rc4 = cli_main(["create", str(override_out), "--spec", str(spec_file), "--bpm", "140"])
    assert rc4 == 0
    assert CprSession.open(override_out).info.bpm == pytest.approx(140.0, abs=1e-2)


def test_wav_streaming_prober_handles_data_before_fmt_extensible_rf64_and_rejects_bad_wavs(tmp_path: Path) -> None:
    """WAV prober supports data-before-fmt, WAVE_FORMAT_EXTENSIBLE, and RF64, while rejecting compressed/truncated WAVs."""
    # 1) data-before-fmt WAV
    data_before_fmt = tmp_path / "data_first.wav"
    pcm_data = b"\x00" * (2400 * 6)  # 2400 stereo 24-bit frames
    data_chunk = struct.pack("<4sI", b"data", len(pcm_data)) + pcm_data
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 48000, 48000 * 6, 6, 24)
    data_before_fmt.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(data_chunk) + len(fmt_chunk), b"WAVE") + data_chunk + fmt_chunk)

    # 2) WAVE_FORMAT_EXTENSIBLE PCM
    ext_wav = tmp_path / "extensible.wav"
    pcm_guid = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    ext_fmt = struct.pack("<4sIHHIIHHHHI", b"fmt ", 40, 0xFFFE, 1, 48000, 48000 * 3, 3, 24, 22, 24, 4) + pcm_guid
    ext_data = struct.pack("<4sI", b"data", 1200 * 3) + b"\x00" * (1200 * 3)
    ext_wav.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(ext_fmt) + len(ext_data), b"WAVE") + ext_fmt + ext_data)

    # 3) RF64 with ds64 chunk
    rf64_wav = tmp_path / "rf64_clip.wav"
    rf_frames = 1000
    ds64_body = struct.pack("<QQQI", 0, rf_frames * 4, rf_frames, 0)
    ds64_chunk = struct.pack("<4sI", b"ds64", len(ds64_body)) + ds64_body
    rf_fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 48000, 48000 * 4, 4, 16)
    rf_data = struct.pack("<4sI", b"data", 0xFFFFFFFF) + b"\x00" * (rf_frames * 4)
    rf64_wav.write_bytes(struct.pack("<4sI4s", b"RF64", 0xFFFFFFFF, b"WAVE") + ds64_chunk + rf_fmt + rf_data)

    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_audio_track("DataFirst").add_event(data_before_fmt)
    b.add_audio_track("Ext").add_event(ext_wav)
    b.add_audio_track("Rf64").add_event(rf64_wav)
    sess = CprSession.from_bytes(b.build_bytes())
    assert next(c for c in sess.pool_clips if c.filename == "data_first.wav").length_samples == 2400
    assert next(c for c in sess.pool_clips if c.filename == "extensible.wav").length_samples == 1200
    assert next(c for c in sess.pool_clips if c.filename == "rf64_clip.wav").length_samples == rf_frames

    # 4) Reject compressed (ADPCM format tag=2) and truncated WAVs
    adpcm_wav = tmp_path / "adpcm.wav"
    bad_fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 2, 1, 48000, 48000, 2, 16)
    adpcm_wav.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(bad_fmt) + 16, b"WAVE") + bad_fmt + struct.pack("<4sI", b"data", 8) + b"\x00" * 8)
    with pytest.raises(CprValidationError, match="compressed"):
        build_offline_cpr_bytes(
            OfflineCprWriteRequest(tracks=(OfflineAudioTrackRequest(name="Bad", events=(OfflineAudioEventSpec(wav_path=adpcm_wav),)),))
        )

    trunc_wav = tmp_path / "trunc.wav"
    trunc_wav.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + 12, b"WAVE") + fmt_chunk + struct.pack("<4sI", b"data", 99999) + b"\x00" * 4)
    with pytest.raises(CprValidationError, match="Truncated"):
        build_offline_cpr_bytes(
            OfflineCprWriteRequest(tracks=(OfflineAudioTrackRequest(name="T", events=(OfflineAudioEventSpec(wav_path=trunc_wav),)),))
        )


def test_writer_atomic_copy_collision_legacy_rejection_posix_paths_and_fade_out_only(tmp_path: Path) -> None:
    """Verify basename collision rejection, no partial disk writes on failure, legacy RIFF rejection, POSIX paths, and fade-out-only MFade."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    wa = write_placeholder_wav(dir_a / "kick.wav", duration_sec=0.5, sample_rate=48000, channels=1, bit_depth=24)
    wb = write_placeholder_wav(dir_b / "kick.wav", duration_sec=0.5, sample_rate=48000, channels=1, bit_depth=24)

    out_dir = tmp_path / "should_not_create"
    req_collide = OfflineCprWriteRequest(
        copy_audio_files=True,
        tracks=(
            OfflineAudioTrackRequest(name="K1", events=(OfflineAudioEventSpec(wav_path=wa),)),
            OfflineAudioTrackRequest(name="K2", events=(OfflineAudioEventSpec(wav_path=wb),)),
        ),
    )
    with pytest.raises(CprValidationError, match="collision"):
        write_offline_cpr_session(req_collide, out_dir / "Proj.cpr")
    assert not (out_dir / "Audio").exists()

    # Validate-before-copy: invalid folder must NOT create Audio/ or copy wa
    req_bad_fld = OfflineCprWriteRequest(
        copy_audio_files=True,
        tracks=(OfflineAudioTrackRequest(name="K1", folder="MissingFolder", events=(OfflineAudioEventSpec(wav_path=wa),)),),
    )
    with pytest.raises(CprNotFoundError):
        write_offline_cpr_session(req_bad_fld, out_dir / "Proj2.cpr")
    assert not (out_dir / "Audio").exists()

    # Legacy 32-bit RIFF template rejected with CprUnsupportedVersionError
    legacy_riff = struct.pack("<4sI4s", b"RIFF", 4, b"CUB ")
    with pytest.raises(CprUnsupportedVersionError):
        build_offline_cpr_bytes(OfflineCprWriteRequest(template_bytes=legacy_riff))

    # Explicit initial_view='mixer' on zero-donor (which only has PArrangeWindow) raises CprNotFoundError
    with pytest.raises(CprNotFoundError):
        build_offline_cpr_bytes(OfflineCprWriteRequest(initial_view="mixer"))

    # POSIX FNPath separator + Unicode track/folder/clip + fade-out-only MFade base class
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0, project_name="dir/Café_Mix.cpr")
    fld = b.add_folder("Stems_Ümlaut")
    b.add_audio_track("Guitare_É", folder=fld).add_event(
        "/Users/mix/Session/Audio/guitare.wav",
        wav_dir="/Users/mix/Session/Audio",
        frames=48000,
        sample_rate=48000.0,
        bit_depth=24,
        channels=2,
        fade_out_ms=50.0,
    )
    raw_posix = b.build_bytes(project_dir="/Users/mix/Session")
    sess = CprSession.from_bytes(raw_posix)
    assert sess.track("Guitare_É").folder_path == ("Stems_Ümlaut",)
    assert sess.track("Guitare_É").events[0].fade_out_ticks == pytest.approx(48.0, abs=0.5)
    assert sess.pool_clips[0].directory == "/Users/mix/Session/Audio/"
    hdr = parse_cpr_container(raw_posix)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    ct = build_archive_class_table(raw_posix[arr_sec.payload_offset : arr_sec.end_offset])
    assert any(cname == "MFade" for cname, _v in ct.values())
    assert any(cname == "MFadeOut" for cname, _v in ct.values())


def test_validation_boundaries_malformed_specs_from_spec_and_editor_rollback() -> None:
    """Reject out-of-range/bool/NaN inputs, malformed JSON specs, system/slash folders, and roll back editor on error."""
    # Track / event boundary validations -> CprValidationError (never raw struct/ValueError/ZeroDivisionError)
    bad_tracks = [
        OfflineAudioTrackRequest(name="A", volume_db=50.0),
        OfflineAudioTrackRequest(name="A", volume_db=float("nan")),
        OfflineAudioTrackRequest(name="A", pre_gain_db=100.0),
        OfflineAudioTrackRequest(name="A", pan=2.0),
        OfflineAudioTrackRequest(name="A", channels=True),  # type: ignore[arg-type]
        OfflineAudioTrackRequest(name="A", color_index=-1),
        OfflineAudioTrackRequest(name="A", output_bus=-1),
        OfflineAudioTrackRequest(
            name="A",
            events=(OfflineAudioEventSpec(wav_path="x.wav", frames=-5, sample_rate=48000.0, bit_depth=24, channels=1),),
        ),
        OfflineAudioTrackRequest(
            name="A",
            events=(OfflineAudioEventSpec(wav_path="x.wav", frames=100, sample_rate=48000.0, bit_depth=24, channels=1, start_ticks=float("nan")),),
        ),
        OfflineAudioTrackRequest(
            name="A",
            events=(OfflineAudioEventSpec(wav_path="x.wav", frames=100, sample_rate=48000.0, bit_depth=24, channels=1, gain_db=1000.0),),
        ),
        OfflineAudioTrackRequest(
            name="A",
            events=(OfflineAudioEventSpec(wav_path="x.wav", frames=100, sample_rate=48000.0, bit_depth=24, channels=1, fade_in_ticks=-1.0),),
        ),
    ]
    for bad in bad_tracks:
        with pytest.raises(CprValidationError):
            build_offline_cpr_bytes(OfflineCprWriteRequest(tracks=(bad,)))

    # Slash / system folder names rejected
    for bad_folder in ("Kick/Snare", "VCA", "Input/Output"):
        with pytest.raises(CprValidationError):
            build_offline_cpr_bytes(OfflineCprWriteRequest(folders=(OfflineFolderRequest(name=bad_folder),)))

    # Malformed JSON specs raise CprValidationError (never KeyError/TypeError/ValueError) and null strings stay empty
    for bad_json in (
        '{"folders": [{}]}',
        '{"folders": "bad"}',
        '{"tracks": [{"name": "A", "volume_db": "bad"}]}',
        '{"time_signature": [true, 4]}',
    ):
        with pytest.raises(CprValidationError):
            CprSessionSpec.from_json(bad_json)
    null_spec = CprSessionSpec.from_json('{"project_name": null, "author": null, "initial_view": null, "deselect_tracks": false}')
    assert null_spec.project_name == "" and null_spec.author == ""
    assert CprSessionBuilder.from_spec(null_spec).to_spec() == null_spec

    # Editor rejects invalid initial bytes and rolls back state on exception inside context manager
    with pytest.raises(CprCorruptFileError):
        CprSessionEditor(b"garbage")
    raw = create_blank_cpr_bytes()
    ed = CprSessionEditor(raw)
    with pytest.raises(CprNotFoundError):
        with ed:
            ed.set_channel_volume("Stereo Out", -6.0).set_channel_volume("Missing", -3.0)
    assert CprSession.from_bytes(ed.to_bytes()).channel("Stereo Out").volume_db == pytest.approx(0.0, abs=1e-3)
