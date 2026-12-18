"""Unit tests for timeline rulers (tempo, time signature, markers), MIDI parts, and automation lanes."""

from __future__ import annotations

import math
import struct

from cprlib import (
    CprSession,
    diff_cpr_sessions,
)
from cprlib.lowlevel import (
    encode_bom_string,
    extract_archive_midi_and_automation,
    extract_archive_timeline,
    rebuild_rif2_container,
)


def _root_payload(name: str, obj_type: str) -> bytes:
    nb, tb = name.encode("ascii") + b"\x00", obj_type.encode("ascii") + b"\x00"
    return struct.pack(">I", len(nb)) + nb + struct.pack(">I", len(tb)) + tb


def _obj_inline(cls: str, payload: bytes, ver: int = 0) -> bytes:
    cb = cls.encode("ascii") + b"\x00"
    return (
        b"\xff\xff\xff\xff\xff\xff\xff\xff"
        + struct.pack(">I", len(cb))
        + cb
        + struct.pack(">HQ", ver, len(payload))
        + payload
    )


def _obj_chain(base_cls: str, sub_cls: str, payload: bytes, base_ver: int = 0, sub_ver: int = 0) -> bytes:
    bb, sb = base_cls.encode("ascii") + b"\x00", sub_cls.encode("ascii") + b"\x00"
    return (
        b"\xff\xff\xff\xff\xff\xff\xff\xfe"
        + struct.pack(">I", len(bb))
        + bb
        + struct.pack(">H", base_ver)
        + b"\xff\xff\xff\xff\xff\xff\xff\xff"
        + struct.pack(">I", len(sb))
        + sb
        + struct.pack(">HQ", sub_ver, len(payload))
        + payload
    )


def _obj_ref(class_off: int, payload: bytes) -> bytes:
    return struct.pack(">QQ", 0x8000000000000000 | class_off, len(payload)) + payload


def _make_tempo_body(entries: list[tuple[float, float, float, int]], fixed_bpm: float = 120.0) -> bytes:
    body = struct.pack(">I", len(entries))
    for bpm, t_sec, ticks, flags in entries:
        spb = 60.0 / bpm if bpm > 0.0 else bpm
        body += struct.pack(">fddH", spb, t_sec, ticks, flags)
    return body + struct.pack(">fII", fixed_bpm, 0, 0)


def _make_tempo_track(entries: list[tuple[float, float, float, int]], fixed_bpm: float = 120.0) -> bytes:
    return _obj_inline("MTempoTrackEvent", _make_tempo_body(entries, fixed_bpm), ver=3)


def _make_sig_body(entries: list[tuple[int, int, int]]) -> bytes:
    body = struct.pack(">I", len(entries))
    for ticks, num, den in entries:
        body += struct.pack(">IHHQ", ticks, num, den, 0)
    return body + struct.pack(">I", 0)


def _make_sig_track(entries: list[tuple[int, int, int]]) -> bytes:
    return _obj_inline("MSignatureTrackEvent", _make_sig_body(entries), ver=3)


def _make_marker_payload(
    name: str, markers: list[tuple[int, str, float, float]], tempo_obj: bytes, sig_obj: bytes
) -> bytes:
    ev_bytes = b""
    for mid, mname, pos, end in markers:
        mpay = encode_bom_string(mname) + struct.pack(">IHddQ", mid, 0, pos, end, 0) + struct.pack(">I", 0)
        ev_bytes += _obj_inline("MMarkerEvent", mpay, ver=0)
    ln_pay = (
        encode_bom_string(name)
        + struct.pack(">I", 0)
        + tempo_obj
        + sig_obj
        + struct.pack(">I", len(markers))
        + ev_bytes
    )
    return b"\x00" * 26 + _obj_inline("MListNode", ln_pay, ver=0)


def _make_marker_track(markers: list[tuple[int, str, float, float]], tempo_obj: bytes, sig_obj: bytes) -> bytes:
    return _obj_inline("MMarkerTrackEvent", _make_marker_payload("Markers", markers, tempo_obj, sig_obj), ver=0)


def _make_midi_note_body(pos: float, length: float, pitch: int, vel: int, ch: int = 0, off_vel: int = 64) -> bytes:
    props = struct.pack(">I", 1) + b"GLFX" + struct.pack(">Hq", 0x0001, 0)
    return (
        struct.pack(">dBBBH", pos, ch, pitch, vel, 0)
        + props
        + struct.pack(">d", length)
        + b"\x00" * 16
        + bytes([off_vel])
    )


def _make_midi_cc_body(pos: float, ctrl: int, val: int, ch: int = 0) -> bytes:
    props = struct.pack(">I", 1) + b"TDRH" + struct.pack(">Hd", 0x0004, 0.5)
    return struct.pack(">dBBBH", pos, ch, ctrl, val, 0) + props


def _make_midi_track(
    name: str,
    part_name: str,
    ev_bytes: bytes,
    ev_count: int,
    *,
    flags: int = 0,
    extra_parts: bytes = b"",
    part_count: int = 1,
) -> bytes:
    protos = _obj_chain("MMidiEvent", "MMidiNote", b"", base_ver=2, sub_ver=1) + _obj_inline(
        "MMidiController", b"", ver=0
    )
    head = encode_bom_string(part_name) + struct.pack(">IQQIB", 0, 0, 0, ev_count, 2) + protos
    part_obj = _obj_chain("MPartNode", "MMidiPart", head + ev_bytes, base_ver=0, sub_ver=2)
    pe_obj = _obj_inline("MMidiPartEvent", struct.pack(">Hddd", flags, 0.0, 3840.0, 0.0) + part_obj, ver=2)
    ln_pay = encode_bom_string(name) + struct.pack(">IQQI", 0, 0, 0, part_count) + pe_obj + extra_parts
    return _obj_inline("MMidiTrackEvent", b"\x00" * 26 + _obj_inline("MListNode", ln_pay, ver=0), ver=4)


def _make_auto_track_with_audio(
    name: str,
    lanes: list[tuple[int, bool, list[tuple[float, float]]]],
    *,
    nested_tail: bytes = b"",
) -> bytes:
    ln = _obj_inline("MListNode", encode_bom_string(name) + struct.pack(">IQQI", 0, 0, 0, 0), ver=0)
    lane_objs = b""
    for param_id, read_on, pts in lanes:
        pt_bytes = b"".join(_obj_inline("MParamEvent", struct.pack(">df", t, v) + b"\x00" * 6, ver=3) for t, v in pts)
        al = _obj_inline("MAutoListNode", struct.pack(">IIQQI", 0, 0, 0, 0, len(pts)) + pt_bytes, ver=0)
        at = _obj_inline("MAutomationTrack", struct.pack(">HHHQ", 1 if read_on else 0, 0, 2, 0), ver=2)
        flags = 0x0004 if read_on else 0x0000
        lane_objs += _obj_inline(
            "MAutomationTrackEvent",
            b"\x00" * 26 + al + struct.pack(">I", 0) + at + struct.pack(">III", 90 if read_on else 0, param_id, flags),
            ver=1,
        )
    auto_node = _obj_inline(
        "MAutomationNode",
        encode_bom_string("Automation") + struct.pack(">IQQIH", 0, 0, 0, 0, len(lanes)) + lane_objs + nested_tail,
        ver=1,
    )
    return _obj_inline("MAudioTrackEvent", b"\x00" * 26 + ln + auto_node, ver=1)


def _wrap_arrangement(tracklist_items: bytes, track_count: int) -> bytes:
    tl_pay = struct.pack(">IIdHI", 0, 1, 1.0, 0, track_count) + tracklist_items
    arr_arch = _obj_inline("PArrangement", _obj_inline("MRoot", b"\x00" * 26 + _obj_inline("MTrackList", tl_pay)))
    return rebuild_rif2_container([("ROOT", _root_payload("Arrangement1", "PArrangement")), ("ARCH", arr_arch)])


def test_timeline_tempo_signature_markers_and_tracklist_backrefs() -> None:
    """Verify tempo map, time signatures, position/cycle markers, and 8-byte MTrackList instance back-references."""
    tempo_obj = _make_tempo_track(
        [(120.0, 0.0, 0.0, 0), (140.0, 8.0, 7680.0, 0), (100.0, 14.852332, 15360.0, 1)], 120.0
    )
    sig_obj = _make_sig_track([(0, 4, 4), (7680, 7, 8)])
    marker_trk = _make_marker_track(
        [(1, "Intro", 0.0, 0.0), (2, "Chorus", 7680.0, 0.0), (3, "Verse 1", 0.0, 7680.0)],
        tempo_obj,
        sig_obj,
    )
    audio_trk = _make_auto_track_with_audio("TRK_STEREO_01", [])
    # MTrackList has: [MarkerTrack, 8B instance back-ref, 8B instance back-ref, AudioTrack]
    items_a = marker_trk + struct.pack(">QQ", 0x0000000000000100, 0x0000000000000140) + audio_trk
    data_a = _wrap_arrangement(items_a, 4)

    sess_a = CprSession.from_bytes(data_a, bpm=120.0, sample_rate=48000)
    assert [(t.name, t.track_type) for t in sess_a.tracks] == [("Markers", "marker"), ("TRK_STEREO_01", "audio")]
    assert sess_a.timeline.fixed_tempo_bpm == 120.0
    assert [(e.position_ticks, e.bpm, e.is_ramp) for e in sess_a.timeline.tempo_events] == [
        (0.0, 120.0, False),
        (7680.0, 140.0, False),
        (15360.0, 100.0, True),
    ]
    assert [(s.position_ticks, s.numerator, s.denominator) for s in sess_a.timeline.time_signatures] == [
        (0, 4, 4),
        (7680, 7, 8),
    ]
    assert [(m.marker_id, m.name, m.position_ticks, m.is_cycle, m.end_ticks) for m in sess_a.timeline.markers] == [
        (1, "Intro", 0.0, False, None),
        (2, "Chorus", 7680.0, False, None),
        (3, "Verse 1", 0.0, True, 7680.0),
    ]

    tempo_b = _make_tempo_track([(120.0, 0.0, 0.0, 0)], 120.0)
    marker_b = _make_marker_track([(1, "Intro", 0.0, 0.0)], tempo_b, sig_obj)
    sess_b = CprSession.from_bytes(_wrap_arrangement(marker_b + audio_trk, 2), bpm=120.0, sample_rate=48000)
    diff = diff_cpr_sessions(sess_a, sess_b, include_records=False)
    assert diff.has_changes and "tempo_events" in diff.timeline_changes and "markers" in diff.timeline_changes


def test_midi_part_compact_and_classref_notes_cc_and_automation_lanes() -> None:
    """Verify compact + classref MIDI notes/CC, muted parts, generic skip, automation lanes, and track diffs."""
    note_c3 = b"\x90" + _make_midi_note_body(0.0, 3840.0, 60, 100)
    note_e3 = b"\x90" + _make_midi_note_body(0.0, 3840.0, 64, 100)
    prog_chg = b"\xc0" + struct.pack(">dBBBH", 0.0, 0, 5, 0, 0) + struct.pack(">I", 0)
    cc7 = b"\xb0" + _make_midi_cc_body(0.0, 7, 90)
    note_g3_body = _make_midi_note_body(0.0, 3840.0, 67, 100)
    cc11_body = _make_midi_cc_body(480.0, 11, 110)

    placeholder = b"\x00" + _obj_ref(0, note_g3_body) + prog_chg + cc7 + b"\x00" + _obj_ref(0, cc11_body)
    midi_tmp = _make_midi_track("TRK_MIDI_01", "TRK_MIDI_01", note_c3 + note_e3 + placeholder, 6, flags=0x0002)
    audio_trk = _make_auto_track_with_audio(
        "TRK_STEREO_01",
        [
            (0x04010000, True, [(0.0, 0.0), (3840.0, 0.452532), (7680.0, 0.142405)]),
            (0x04020000, False, [(1920.0, 0.5)]),
        ],
    )
    raw_tmp = _wrap_arrangement(midi_tmp + audio_trk, 2)
    arr_pos = raw_tmp.find(b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x0dPArrangement\x00")
    note_cls_rel = raw_tmp.find(b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x0aMMidiNote\x00") - arr_pos
    cc_cls_rel = raw_tmp.find(b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x10MMidiController\x00") - arr_pos
    ev_stream = (
        note_c3
        + note_e3
        + b"\x00"
        + _obj_ref(note_cls_rel, note_g3_body)
        + prog_chg
        + cc7
        + b"\x00"
        + _obj_ref(cc_cls_rel, cc11_body)
    )
    data = _wrap_arrangement(_make_midi_track("TRK_MIDI_01", "TRK_MIDI_01", ev_stream, 6, flags=0x0002) + audio_trk, 2)

    sess = CprSession.from_bytes(data, bpm=120.0, sample_rate=48000)
    m_trk = sess.track("TRK_MIDI_01")
    assert m_trk.track_type == "midi" and len(m_trk.midi_parts) == 1
    part = m_trk.midi_parts[0]
    assert part.name == "TRK_MIDI_01" and part.length_ticks == 3840.0 and part.muted is True
    assert [(n.pitch, n.velocity, n.length_ticks) for n in part.notes] == [
        (60, 100, 3840.0),
        (64, 100, 3840.0),
        (67, 100, 3840.0),
    ]
    assert [(c.controller, c.value, c.position_ticks) for c in part.controllers] == [(7, 90, 0.0), (11, 110, 480.0)]

    a_trk = sess.track("TRK_STEREO_01")
    assert len(a_trk.automation_lanes) == 2
    vol_lane, custom_lane = a_trk.automation_lanes
    assert vol_lane.param_name == "Volume" and vol_lane.read_enabled is True
    assert [(p.position_ticks, round(p.value, 6)) for p in vol_lane.points] == [
        (0.0, 0.0),
        (3840.0, 0.452532),
        (7680.0, 0.142405),
    ]
    assert custom_lane.param_name == "param_0x04020000" and custom_lane.read_enabled is False
    assert "timeline" in sess.to_dict()

    # Verify diff_cpr_sessions reports midi_parts and automation_lanes changes
    midi_b = _make_midi_track("TRK_MIDI_01", "TRK_MIDI_01", note_c3, 1)
    audio_b = _make_auto_track_with_audio("TRK_STEREO_01", [(0x04010000, False, [])])
    diff = diff_cpr_sessions(sess, CprSession.from_bytes(_wrap_arrangement(midi_b + audio_b, 2)), include_records=False)
    assert "midi_parts" in diff.track_changes["TRK_MIDI_01"]
    assert "automation_lanes" in diff.track_changes["TRK_STEREO_01"]


def test_classref_markers_decoys_shared_midi_copy_and_overlap_guard() -> None:
    """Verify classref 2nd Marker Track, decoy tempo/sig skip, shared-copy MIDI part, and nested automation guard."""
    decoy_tempo = _make_tempo_track([], 120.0)
    decoy_sig = _make_sig_track([])
    mk1 = _make_marker_track([(1, "Intro", 0.0, 0.0)], decoy_tempo, decoy_sig)
    mk2_placeholder = _obj_ref(
        0, _make_marker_payload("Markers 2", [(2, "Verse", 1920.0, 0.0)], b"\x00" * 8, b"\x00" * 8)
    )
    tempo2_ph = _obj_ref(0, _make_tempo_body([(135.0, 0.0, 0.0, 0)], 135.0))
    sig2_ph = _obj_ref(0, _make_sig_body([(0, 6, 8)]))
    note_c3 = b"\x90" + _make_midi_note_body(0.0, 960.0, 60, 95)
    shared_pe_ph = _obj_inline("MMidiPartEvent", struct.pack(">HdddQ", 0, 3840.0, 960.0, 0.0, 0), ver=2)
    midi_tmp = _make_midi_track("LeadMidi", "PartA", note_c3, 1, extra_parts=shared_pe_ph, part_count=2)
    nested_decoy = _obj_inline(
        "MAutomationNode",
        encode_bom_string("Automation")
        + struct.pack(">IQQIH", 0, 0, 0, 0, 1)
        + _obj_inline(
            "MAutomationTrackEvent",
            b"\x00" * 26
            + _obj_inline("MAutoListNode", struct.pack(">IIQQI", 0, 0, 0, 0, 0), ver=0)
            + b"\x00" * 12
            + struct.pack(">II", 0x04010000, 0x0004),
            ver=1,
        ),
        ver=1,
    )
    audio_nested = _make_auto_track_with_audio("Lead", [(0x04010000, True, [(0.0, 0.5)])], nested_tail=nested_decoy)

    tmp = _wrap_arrangement(mk1 + mk2_placeholder + tempo2_ph + sig2_ph + midi_tmp + audio_nested, 6)
    arr_pos = tmp.find(b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x0dPArrangement\x00")
    mk_cls = tmp.find(b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x12MMarkerTrackEvent\x00") - arr_pos
    tp_cls = tmp.find(b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x11MTempoTrackEvent\x00") - arr_pos
    sg_cls = tmp.find(b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x15MSignatureTrackEvent\x00") - arr_pos
    part_hdr = tmp.find(b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x0aMMidiPart\x00") - arr_pos
    part_ref = part_hdr + 8 + 4 + 10 + 2  # payload_offset - 8 (canonical Steinberg instance back-ref)

    mk2 = _obj_ref(mk_cls, _make_marker_payload("Markers 2", [(2, "Verse", 1920.0, 0.0)], b"\x00" * 8, b"\x00" * 8))
    tempo2 = _obj_ref(tp_cls, _make_tempo_body([(135.0, 0.0, 0.0, 0)], 135.0))
    sig2 = _obj_ref(sg_cls, _make_sig_body([(0, 6, 8)]))
    shared_pe = _obj_inline("MMidiPartEvent", struct.pack(">HdddQ", 0, 3840.0, 960.0, 0.0, part_ref), ver=2)
    midi_fixed = _make_midi_track("LeadMidi", "PartA", note_c3, 1, extra_parts=shared_pe, part_count=2)
    data = _wrap_arrangement(mk1 + mk2 + tempo2 + sig2 + midi_fixed + audio_nested, 6)

    sess = CprSession.from_bytes(data, bpm=135.0, sample_rate=48000)
    assert [(m.marker_id, m.name) for m in sess.timeline.markers] == [(1, "Intro"), (2, "Verse")]
    assert [(e.bpm,) for e in sess.timeline.tempo_events] == [(135.0,)]
    assert [(s.numerator, s.denominator) for s in sess.timeline.time_signatures] == [(6, 8)]
    parts = sess.track("LeadMidi").midi_parts
    assert len(parts) == 2 and parts[1].name == "PartA" and parts[1].position_ticks == 3840.0
    assert [(n.pitch, n.velocity) for n in parts[1].notes] == [(60, 95)]
    # Overlap guard prevents nested decoy MAutomationNode from duplicating lanes
    assert len(sess.track("Lead").automation_lanes) == 1


def test_timeline_midi_automation_malformed_nan_and_bounds_safety() -> None:
    """Verify non-finite scalars, unknown classrefs, truncated headers, oversized counts, and missing sections."""
    bad_tempo = _obj_inline(
        "MTempoTrackEvent",
        struct.pack(">IfddHfddHfII", 2, math.nan, 0.0, 0.0, 0, -0.5, 1.0, 480.0, 0, math.inf, 0, 0),
        ver=3,
    )
    bad_sig = _make_sig_track([(0, 0, 4), (480, 4, 0)])
    bad_marker = _make_marker_track([(1, "NaN", math.nan, 0.0)], bad_tempo, bad_sig)
    # Marker track with unknown classref (0x8000000000009999) in slot 1 -> _skip_obj_or_ref must abort cleanly
    bad_ref_mk = _obj_inline(
        "MMarkerTrackEvent",
        b"\x00" * 26
        + _obj_inline(
            "MListNode",
            encode_bom_string("BadRef")
            + struct.pack(">IQQI", 0, 0x8000000000009999, 0, 1)
            + _obj_inline("MMarkerEvent", encode_bom_string("Ghost") + struct.pack(">IHdd", 9, 0, 0.0, 0.0), ver=0),
            ver=0,
        ),
        ver=0,
    )
    bad_note = b"\x90" + _make_midi_note_body(math.nan, -10.0, 60, 100)
    bad_midi = _make_midi_track("BadMidi", "BadPart", bad_note, 999999)
    bad_auto = _make_auto_track_with_audio("BadAuto", [(0x04010000, True, [(math.nan, 0.5), (0.0, math.inf)])])
    data = _wrap_arrangement(bad_marker + bad_ref_mk + bad_midi + bad_auto, 4)

    sess = CprSession.from_bytes(data, bpm=120.0, sample_rate=48000)
    assert sess.timeline.tempo_events == () and sess.timeline.fixed_tempo_bpm is None
    assert sess.timeline.time_signatures == () and sess.timeline.markers == ()
    assert sess.track("BadMidi").midi_parts[0].notes == ()
    assert sess.track("BadAuto").automation_lanes[0].points == ()

    no_arr = rebuild_rif2_container([("ROOT", _root_payload("Other", "POther")), ("ARCH", b"\x00" * 16)])
    s_empty = CprSession.from_bytes(no_arr)
    assert extract_archive_timeline(no_arr, s_empty.header).tempo_events == ()
    assert extract_archive_midi_and_automation(no_arr, s_empty.header, ()) == ({}, {})


def test_compact_midi_channel_voice_events_preserve_stream_alignment() -> None:
    """All compact channel voice events (0xA0, 0xB0, 0xC0, 0xD0, 0xE0) share 14-byte header + prop bag."""
    ev_bytes = (
        b"\x90" + _make_midi_note_body(0.0, 480.0, 60, 100, ch=0)
        + b"\xa0" + _make_midi_cc_body(120.0, 60, 80, ch=0)  # Poly Aftertouch
        + b"\xc0" + _make_midi_cc_body(240.0, 42, 0, ch=0)   # Program Change
        + b"\xd0" + _make_midi_cc_body(360.0, 96, 0, ch=0)   # Channel Pressure
        + b"\xe0" + _make_midi_cc_body(480.0, 0, 127, ch=0)  # Pitch Bend
        + b"\xb0" + _make_midi_cc_body(600.0, 11, 110, ch=0) # Expression CC
        + b"\x90" + _make_midi_note_body(960.0, 480.0, 64, 95, ch=0)
    )
    data = _wrap_arrangement(_make_midi_track("Synth", "PartA", ev_bytes, 7), 1)
    sess = CprSession.from_bytes(data, bpm=120.0, sample_rate=48000)
    part = sess.track("Synth").midi_parts[0]
    assert [n.pitch for n in part.notes] == [60, 64]
    assert [(c.controller, c.value) for c in part.controllers] == [(11, 110)]
