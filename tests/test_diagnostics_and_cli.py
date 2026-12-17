"""Tests for CprBuffer, semantic/record/byte diffs, and the cprlib CLI."""

from __future__ import annotations

import json
from pathlib import Path

from test_mixer_and_arrangement import build_synthetic_cpr

from cprlib import CprBuffer, CprRecord, CprSession, diff_cpr_bytes, diff_cpr_records, diff_cpr_sessions
from cprlib.cli import main as cli_main
from cprlib.constants import (
    REC_SUBTYPE_INSTANCE,
    REC_SUBTYPE_INSTANCE_ARRAY,
    REC_SUBTYPE_OBJECT,
    REC_TYPE_CONTAINER,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
)
from cprlib.lowlevel import serialize_record_sequence


def test_diff_cpr_sessions_detects_channel_track_record_and_byte_changes() -> None:
    raw_a = build_synthetic_cpr(bpm=120.0, vox_db=-3.0, vox_pan=-0.25, extra_track=False)
    raw_b = build_synthetic_cpr(bpm=128.0, vox_db=-6.0, vox_pan=0.5, extra_track=True)
    sess_a = CprSession.from_bytes(raw_a, sample_rate=48000)
    sess_b = CprSession.from_bytes(raw_b, sample_rate=48000)

    diff = diff_cpr_sessions(sess_a, sess_b, include_records=True, include_bytes=True)
    assert diff.has_changes is True
    assert diff.info_changes["bpm"] == (120.0, 128.0)
    assert diff.tracks_added == ("Double Vox",)
    assert diff.channel_changes["Lead Vox"]["volume_db"] == (-3.0, -6.0)
    assert diff.channel_changes["Lead Vox"]["pan"] == (-0.25, 0.5)
    assert any("AnchorValue" in r.path for r in diff.record_diffs)
    assert len(diff.byte_diffs) > 0


def test_diff_cpr_bytes_respects_volatile_ignore_offsets() -> None:
    raw_a = build_synthetic_cpr(vox_db=-3.0)
    mutated = bytearray(raw_a)
    mutated[25] ^= 0xFF
    mutated[40] ^= 0x0F
    diffs_all = diff_cpr_bytes(raw_a, bytes(mutated))
    assert [d.offset for d in diffs_all] == [25, 40]
    diffs_filtered = diff_cpr_bytes(raw_a, bytes(mutated), ignore_offsets=frozenset({25}))
    assert [d.offset for d in diffs_filtered] == [40]


def test_cpr_buffer_and_cli_commands_work_end_to_end(tmp_path: Path, capsys) -> None:
    p1 = tmp_path / "song_v1.cpr"
    p2 = tmp_path / "song_v2.cpr"
    buf = CprBuffer.from_bytes(build_synthetic_cpr(vox_db=-3.0))
    buf.save(p1)
    CprBuffer.from_bytes(build_synthetic_cpr(vox_db=-5.0)).save(p2)
    assert CprBuffer.from_file(p1).raw_bytes == buf.to_bytes()

    assert cli_main(["info", str(p1), "--samplerate", "48000"]) == 0
    out_info = capsys.readouterr().out
    assert "Cubase 14.0.20" in out_info and "120 BPM" in out_info

    out_json = tmp_path / "inspected.json"
    assert cli_main(["inspect", str(p1), "--samplerate", "48000", "-o", str(out_json)]) == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["info"]["track_count"] == 1 and doc["channels"][0]["name"] == "Lead Vox"

    assert cli_main(["dump-records", str(p1), "--channels"]) == 0
    recs_out = json.loads(capsys.readouterr().out)
    assert len(recs_out) == 2 and recs_out[0]["name"] == "Lead Vox"

    assert cli_main(["diff", str(p1), str(p2), "--bytes", "--json"]) == 0
    diff_doc = json.loads(capsys.readouterr().out)
    assert diff_doc["channel_changes"]["Lead Vox"]["volume_db"] == [-3.0, -5.0]

    assert cli_main(["diff", str(p1), str(p2), "--bytes"]) == 0
    diff_txt = capsys.readouterr().out
    assert "byte 0x" in diff_txt and "record_diffs:" in diff_txt

    assert cli_main(["info", str(tmp_path / "missing.cpr")]) == 1
    assert "error:" in capsys.readouterr().err


def test_diff_handles_instance_arrays_with_none_raw_bytes_and_tail_length_deltas() -> None:
    def _ch_with_slots(bypass: int) -> bytes:
        slot0 = CprRecord(
            "",
            REC_TYPE_CONTAINER,
            (CprRecord("Bypass", REC_TYPE_INT64, bypass),),
            REC_SUBTYPE_INSTANCE,
            class_name="VST3Slot",
            uid=7,
        )
        recs = (
            CprRecord("Name", REC_TYPE_CONTAINER, (CprRecord("String", REC_TYPE_STRING, "Bus"),), REC_SUBTYPE_OBJECT),
            CprRecord("Inserts", REC_TYPE_CONTAINER, (slot0, None), REC_SUBTYPE_INSTANCE_ARRAY),
        )
        return serialize_record_sequence(recs)

    rd = diff_cpr_records(_ch_with_slots(0), _ch_with_slots(1))
    assert any(d.path == "Inserts[0]/Bypass" and d.before == 0 and d.after == 1 for d in rd)

    # Non-container raw slices fall back cleanly to RAW and report trailing length deltas
    raw_diffs = diff_cpr_bytes(b"0123456789ABCDEF", b"0123456789ABCDEF_EXTRA")
    assert len(raw_diffs) == 1 and raw_diffs[0].section_tag == "RAW:TAIL" and raw_diffs[0].length == 6
