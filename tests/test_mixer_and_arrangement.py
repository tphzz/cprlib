"""End-to-end synthetic .cpr fixture tests for mixer, arrangement, pool, and CprSession."""

from __future__ import annotations

import math
import struct

import pytest

from cprlib import CprNotFoundError, CprRecord, CprSession, CprValidationError, pan_to_panner_blob
from cprlib.lowlevel import detect_bpm, encode_bom_string, rebuild_rif2_container, serialize_record_sequence
from cprlib.constants import (
    CLIP_DEF_MAGIC,
    INLINE_EVENT_DEF,
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
    TRACK_NODE_MAGIC,
)


def _make_channel_bytes(
    name: str,
    *,
    anchor_db: float | None = -3.0,
    raw_volume: float = 25856.0,
    pan: float = 0.0,
    send_dest: int | None = 7,
) -> bytes:
    vol_kids: list[CprRecord] = [CprRecord("Value", REC_TYPE_FLOAT64, raw_volume)]
    if anchor_db is not None:
        vol_kids.append(CprRecord("AnchorValue", REC_TYPE_FLOAT64, anchor_db))
    eq_band = (
        CprRecord("Enable", REC_TYPE_INT64, 1),
        CprRecord("Type", REC_TYPE_INT64, 2),
        CprRecord("Gain", REC_TYPE_FLOAT64, 1.5),
        CprRecord("Freq", REC_TYPE_FLOAT64, 1000.0),
        CprRecord("Q", REC_TYPE_FLOAT64, 0.7),
    )
    recs: list[CprRecord] = [
        CprRecord("Name", REC_TYPE_CONTAINER, (CprRecord("String", REC_TYPE_STRING, name),), REC_SUBTYPE_OBJECT),
        CprRecord("Volume", REC_TYPE_CONTAINER, tuple(vol_kids), REC_SUBTYPE_OBJECT),
        CprRecord(
            "Panner",
            REC_TYPE_CONTAINER,
            (CprRecord("audioComponent", REC_TYPE_CONTAINER, pan_to_panner_blob(pan), REC_SUBTYPE_BLOB),),
            REC_SUBTYPE_OBJECT,
        ),
        CprRecord(
            "EQ",
            REC_TYPE_CONTAINER,
            (
                CprRecord("Bypass", REC_TYPE_INT64, 0),
                CprRecord("Band", REC_TYPE_CONTAINER, (eq_band,), REC_SUBTYPE_RECORD_ARRAY),
            ),
            REC_SUBTYPE_OBJECT,
        ),
    ]
    if send_dest is not None:
        slot = (
            CprRecord("OldOn", REC_TYPE_INT64, 1),
            CprRecord(
                "Volume", REC_TYPE_CONTAINER, (CprRecord("Value", REC_TYPE_FLOAT64, 12000.0),), REC_SUBTYPE_OBJECT
            ),
            CprRecord(
                "Output", REC_TYPE_CONTAINER, (CprRecord("Value", REC_TYPE_INT64, send_dest),), REC_SUBTYPE_OBJECT
            ),
        )
        recs.append(
            CprRecord(
                "SendFolder",
                REC_TYPE_CONTAINER,
                (CprRecord("Slot", REC_TYPE_CONTAINER, (slot,), REC_SUBTYPE_RECORD_ARRAY),),
                REC_SUBTYPE_OBJECT,
            )
        )
    return serialize_record_sequence(recs)


def _make_pool_clip(clip_id: int, clip_name: str, filename: str, tempo: float = 120.0) -> bytes:
    grid = b"GridDef" + b"\x00" * 11 + struct.pack(">IIIff", 0, 0, 0, tempo, tempo)
    return (
        CLIP_DEF_MAGIC
        + struct.pack(">I", clip_id)
        + encode_bom_string(clip_name)
        + b"FNPath"
        + encode_bom_string(filename)
        + grid
    )


def build_synthetic_cpr(
    *,
    bpm: float = 120.0,
    vox_db: float = -3.0,
    vox_pan: float = -0.25,
    extra_track: bool = False,
) -> bytes:
    """Build a deterministic modern RIF2 .cpr fixture exercising parser features."""
    tempo_chunk = b"MTempoTrackEvent\x00\x00" + struct.pack(">f", 60.0 / bpm) + b"\x00" * 8
    pool_unused = _make_pool_clip(99, "UnusedTake", "UnusedTake.wav", bpm)
    classref = b"\x80\x00\x05\x2a"

    # Track 1: Lead Vox with inline MAudioEvent + 2nd classref event referencing a lying display name
    ev1_body = (
        INLINE_EVENT_DEF
        + struct.pack(">IHddd", 0x11111111, 0, 0.0, 48000.0, 0.0)
        + _make_pool_clip(1, "LeadVox_Take1", "LeadVox_TrueSource.wav", bpm)
        + encode_bom_string("Vocals 2_08")
        + struct.pack(">If", 0, 0.5)
        + b"MFadeIn"
    )
    ev2_body = (
        classref
        + struct.pack(">IHddd", 0x22222222, 0, 960.0, 24000.0, 4800.0)
        + encode_bom_string("Vocals 2_09")
        + struct.pack(">If", 0, 1.0)
        + b"MFadeOut"
    )
    trk1 = (
        encode_bom_string("Lead Vox")
        + b"\x00\x00\x00\x00"
        + TRACK_NODE_MAGIC
        + struct.pack(">I", 2)
        + ev1_body
        + ev2_body
    )

    # Optional Track 2
    trk2 = b""
    if extra_track:
        ev3 = (
            classref
            + struct.pack(">IHddd", 0x33333333, 0, 1920.0, 48000.0, 0.0)
            + encode_bom_string("LeadVox_Take1")
            + struct.pack(">If", 0, 1.0)
        )
        trk2 = encode_bom_string("Double Vox") + b"\x00\x00\x00\x00" + TRACK_NODE_MAGIC + struct.pack(">I", 1) + ev3

    mixer_blob = (
        _make_channel_bytes(" Lead Vox ", anchor_db=vox_db, pan=vox_pan, send_dest=7)
        + b"\xff\xff\xff\xff"
        + _make_channel_bytes("Mix Bus", anchor_db=None, raw_volume=25856.0, pan=0.0, send_dest=None)
    )
    root_payload = b"PAppVersion\x00" + encode_bom_string("Cubase 14.0.20")
    arch_payload = tempo_chunk + pool_unused + trk1 + trk2 + mixer_blob
    return rebuild_rif2_container([("ROOT", root_payload), ("ARCH", arch_payload)])


def test_cpr_session_parses_arrangement_pool_and_mixer_accurately() -> None:
    sess = CprSession.from_bytes(build_synthetic_cpr(bpm=120.0, vox_db=-3.0, vox_pan=-0.25), sample_rate=48000)
    assert sess.info.file_format == "RIF2"
    assert sess.info.app_version == "Cubase 14.0.20"
    assert sess.info.bpm == 120.0
    assert sess.info.track_count == 1
    assert sess.info.event_count == 2
    assert sess.info.channel_count == 2

    trk = sess.track("lead vox")
    assert trk.declared_event_count == 2 and len(trk.events) == 2
    ev1, ev2 = trk.events
    assert ev1.clip_name == "Vocals 2_08"
    assert ev1.source_file == "LeadVox_TrueSource.wav"
    assert ev1.position_sec == 0.0
    assert ev1.length_sec == 1.0 and ev1.has_fade_in is True and ev1.has_fade_out is False
    assert ev1.gain_linear == 0.5 and ev1.gain_db == pytest.approx(-6.021, abs=0.01)
    assert ev2.position_sec == 1.0 and ev2.source_offset_sec == 0.1 and ev2.has_fade_out is True
    assert ev2.source_file == "LeadVox_TrueSource.wav"

    ch = sess.channel_for_track(trk)
    assert ch is not None and ch.name == "Lead Vox"
    assert ch.volume_db == -3.0 and ch.pan == -0.25
    assert ch.eq is not None and len(ch.eq.bands) == 1 and ch.eq.bands[0].freq_hz == 1000.0
    assert len(ch.sends) == 1 and ch.sends[0].destination_id == 7

    mix_ch = sess.channel("Mix Bus")
    assert mix_ch.volume_db == 0.0 and mix_ch.pan == 0.0

    assert sess.used_audio_files() == ("LeadVox_TrueSource.wav",)
    assert sess.unused_audio_files() == ("UnusedTake.wav",)
    with pytest.raises(CprNotFoundError):
        sess.track("NonExistent")


def test_long_session_events_ascii_tempo_decoy_and_corrupt_anchor_volume() -> None:
    # ASCII bytes '?abc' near MTempoTrackEvent must not trigger bogus BPM detection
    assert detect_bpm(b"MTempoTrackEvent\x00\x00?abc\x00\x00") is None

    # Event beyond 1 hour (3,600,000.5 ticks at 120 BPM = 3750.0005 s) and contiguous channels without separator
    classref = b"\x80\x00\x05\x2a"
    long_ev = (
        classref
        + struct.pack(">IHddd", 0x44444444, 0, 3_600_000.5, 96000.0, 0.0)
        + encode_bom_string("HourTwo")
        + struct.pack(">If", 0, 1.0)
    )
    trk = encode_bom_string("Concert") + b"\x00\x00\x00\x00" + TRACK_NODE_MAGIC + struct.pack(">I", 1) + long_ev
    # Contiguous channels (no 0xffffffff gap) + corrupt overflowing/NaN AnchorValue
    ch1 = _make_channel_bytes("OverflowCh", anchor_db=10_000.0, raw_volume=25856.0, send_dest=None)
    ch2 = _make_channel_bytes("NanCh", anchor_db=math.nan, raw_volume=25856.0, send_dest=None)
    root = b"PAppVersion\x00" + encode_bom_string("Cubase 14.0.20")
    arch = trk + ch1 + ch2
    raw = rebuild_rif2_container([("ROOT", root), ("ARCH", arch)])

    sess = CprSession.from_bytes(raw, bpm=120.0, sample_rate=48000)
    assert len(sess.tracks) == 1 and len(sess.tracks[0].events) == 1
    assert sess.tracks[0].events[0].position_ticks == 3_600_000.5
    assert sess.tracks[0].events[0].position_sec == pytest.approx(3750.0005, abs=1e-3)
    assert [c.name for c in sess.channels] == ["OverflowCh", "NanCh"]
    assert sess.channel("OverflowCh").volume_db is None
    assert sess.channel("NanCh").volume_db == 0.0

    with pytest.raises(CprValidationError):
        CprSession.from_bytes(raw, bpm=-10.0)
    with pytest.raises(CprValidationError):
        CprSession.from_bytes(raw, sample_rate=0)
