"""Deterministic Steinberg 64-bit ``ARCH`` parser for timeline rulers, MIDI parts, and automation lanes (L2R).

Supported Cubase/Nuendo 12+ ``ARCH`` object layouts:
- ``MTempoTrackEvent`` v3 (22-byte tempo entries + trailing fixed BPM),
- ``MSignatureTrackEvent`` v3 (16-byte time-signature entries),
- ``MMarkerTrackEvent`` / ``MMarkerEvent`` v0 position and cycle markers,
- ``MMidiTrackEvent`` v4 / ``MMidiPartEvent`` v2 / ``MMidiPart`` v2 (compact ``0x90``/``0xB0`` and ``0x00``
  classref ``MMidiNote`` events),
- ``MAutomationNode`` v1 / ``MAutomationTrackEvent`` v1 / ``MAutoListNode`` / ``MParamEvent`` v3
  + optional ``MParamEventCurveRationalBezier``, with Read/Write/device path from ``MAutomationTrack`` v2
  and lane visibility/discrete/bipolar flags.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import struct

from .._core.archive_codec import (
    ArchiveObjectHeader,
    build_archive_class_table,
    iter_archive_class_instances as _iter_class_instances,
    read_arch_bom_str,
    read_arch_obj_or_ref,
    read_archive_object_header,
)
from .._core.automation import (
    AUTO_FLAG_BIPOLAR,
    AUTO_FLAG_DISCRETE,
    AUTO_FLAG_VISIBLE,
    classify_automation_lane,
)
from .._core.models import (
    CprAutomationLane,
    CprAutomationPoint,
    CprChannel,
    CprCurveBezier,
    CprHeaderInfo,
    CprMarker,
    CprMidiCC,
    CprMidiNote,
    CprMidiPart,
    CprTempoEvent,
    CprTimeline,
    CprTimeSignatureEvent,
)
from .._core.units import height_px_to_track_rows, ticks_to_seconds
from .archive import ArchiveTrackSpan
from .container import find_arch_section

_MAX_TIMELINE_EVENTS: int = 100_000
_MAX_MIDI_EVENTS: int = 500_000
_MAX_AUTOMATION_POINTS: int = 500_000
_EVENT_MUTE_FLAG: int = 0x0002

_AutoTrackInfo = tuple[bool, bool, str]

_MidiPartCache = dict[int, tuple[str, tuple[CprMidiNote, ...], tuple[CprMidiCC, ...]]]


def _read_bom_str(buf: bytes, pos: int, end: int) -> tuple[str, int] | None:
    text, nxt = read_arch_bom_str(buf, pos, end)
    return (text, nxt) if text is not None else None


def _skip_obj_or_ref(
    buf: bytes,
    pos: int,
    end: int,
    class_table: dict[int, tuple[str, int]],
) -> int | None:
    """Advance past an inline/classref ``ARCH`` object or validated 8-byte instance back-reference."""
    _oh, _ref, nxt = read_arch_obj_or_ref(buf, pos, class_table, end, require_backref=True)
    return nxt if nxt > pos else None


def _skip_typed_props(
    buf: bytes,
    pos: int,
    end: int,
    class_table: dict[int, tuple[str, int]],
) -> int | None:
    """Skip a Steinberg counted 4-char typed property bag (``u32 count`` + ``(4B tag, u16 type, val)``)."""
    if pos + 4 > end:
        return None
    count = int(struct.unpack_from(">I", buf, pos)[0])
    if count > 256:
        return None
    cur = pos + 4
    for _ in range(count):
        if cur + 6 > end:
            return None
        ptype = int(struct.unpack_from(">H", buf, cur + 4)[0])
        cur += 6
        if ptype in (0x0001, 0x0004):
            if cur + 8 > end:
                return None
            cur += 8
        elif ptype == 0x0012:
            nxt = _skip_obj_or_ref(buf, cur, end, class_table)
            if nxt is None:
                return None
            cur = nxt
        elif ptype == 0x0008:
            sr = _read_bom_str(buf, cur, end)
            if sr is None:
                return None
            cur = sr[1]
        elif ptype in (0x0022, 0x0092):
            oh = read_archive_object_header(buf, cur, class_table, limit=end)
            if oh is None:
                return None
            cur = oh.end_offset
        else:
            return None
    return cur


def _parse_tempo_track(
    arch_buf: bytes,
    class_table: dict[int, tuple[str, int]],
) -> tuple[tuple[CprTempoEvent, ...], float | None]:
    fallback_fixed: float | None = None
    for oh in _iter_class_instances(arch_buf, class_table, "MTempoTrackEvent"):
        if oh.payload_offset + 4 > oh.end_offset:
            continue
        count = int(struct.unpack_from(">I", arch_buf, oh.payload_offset)[0])
        if count > _MAX_TIMELINE_EVENTS or oh.payload_offset + 4 + count * 22 > oh.end_offset:
            continue
        events: list[CprTempoEvent] = []
        cur = oh.payload_offset + 4
        for _ in range(count):
            spb, time_s, pos_ticks, flags = struct.unpack_from(">fddH", arch_buf, cur)
            cur += 22
            if not (math.isfinite(spb) and spb > 0.0 and math.isfinite(time_s) and math.isfinite(pos_ticks)):
                continue
            bpm = 60.0 / spb
            if math.isfinite(bpm) and bpm > 0.0:
                events.append(
                    CprTempoEvent(
                        position_ticks=round(pos_ticks, 6),
                        time_sec=round(time_s, 6),
                        bpm=round(bpm, 4),
                        is_ramp=bool(flags & 0x0001),
                    )
                )
        fixed_bpm: float | None = None
        if cur + 4 <= oh.end_offset:
            raw_fixed = float(struct.unpack_from(">f", arch_buf, cur)[0])
            if math.isfinite(raw_fixed) and raw_fixed > 0.0:
                fixed_bpm = round(raw_fixed, 4)
        if events:
            return tuple(events), fixed_bpm
        if fixed_bpm is not None and fallback_fixed is None:
            fallback_fixed = fixed_bpm
    return (), fallback_fixed


def _parse_signature_track(
    arch_buf: bytes,
    class_table: dict[int, tuple[str, int]],
) -> tuple[CprTimeSignatureEvent, ...]:
    for oh in _iter_class_instances(arch_buf, class_table, "MSignatureTrackEvent"):
        if oh.payload_offset + 4 > oh.end_offset:
            continue
        count = int(struct.unpack_from(">I", arch_buf, oh.payload_offset)[0])
        if count > _MAX_TIMELINE_EVENTS or oh.payload_offset + 4 + count * 16 > oh.end_offset:
            continue
        sigs: list[CprTimeSignatureEvent] = []
        cur = oh.payload_offset + 4
        for _ in range(count):
            pos_ticks, num, den = struct.unpack_from(">IHH", arch_buf, cur)
            cur += 16
            if num > 0 and den > 0:
                sigs.append(
                    CprTimeSignatureEvent(position_ticks=int(pos_ticks), numerator=int(num), denominator=int(den))
                )
        if sigs:
            return tuple(sigs)
    return ()


def _parse_marker_event(
    arch_buf: bytes,
    oh: ArchiveObjectHeader,
    bpm: float | None,
) -> CprMarker | None:
    sr = _read_bom_str(arch_buf, oh.payload_offset, oh.end_offset)
    if sr is None:
        return None
    name, cur = sr
    if cur + 22 > oh.end_offset:
        return None
    marker_id, flags, pos_ticks, end_ticks = struct.unpack_from(">IHdd", arch_buf, cur)
    if not math.isfinite(pos_ticks):
        return None
    is_cycle = math.isfinite(end_ticks) and end_ticks > pos_ticks
    pos_sec = (
        round(ticks_to_seconds(pos_ticks, bpm), 6) if (bpm is not None and math.isfinite(bpm) and bpm > 0.0) else None
    )
    return CprMarker(
        marker_id=int(marker_id),
        name=name,
        position_ticks=round(pos_ticks, 6),
        position_sec=pos_sec,
        end_ticks=round(end_ticks, 6) if is_cycle else None,
        is_cycle=is_cycle,
        flags=int(flags),
    )


def _parse_marker_tracks(
    arch_buf: bytes,
    class_table: dict[int, tuple[str, int]],
    bpm: float | None,
) -> tuple[CprMarker, ...]:
    markers: list[CprMarker] = []
    for oh in _iter_class_instances(arch_buf, class_table, "MMarkerTrackEvent"):
        if oh.payload_offset + 26 > oh.end_offset:
            continue
        ln = read_archive_object_header(arch_buf, oh.payload_offset + 26, class_table, limit=oh.end_offset)
        if ln is None or ln.class_name != "MListNode":
            continue
        sr = _read_bom_str(arch_buf, ln.payload_offset, ln.end_offset)
        if sr is None or sr[1] + 4 > ln.end_offset:
            continue
        cur: int | None = sr[1] + 4
        for _ in range(2):
            cur = _skip_obj_or_ref(arch_buf, cur, ln.end_offset, class_table) if cur is not None else None
        if cur is None or cur + 4 > ln.end_offset:
            continue
        count = int(struct.unpack_from(">I", arch_buf, cur)[0])
        cur += 4
        for _ in range(min(count, _MAX_TIMELINE_EVENTS)):
            mk_oh = read_archive_object_header(arch_buf, cur, class_table, limit=ln.end_offset)
            if mk_oh is None:
                break
            if mk_oh.class_name == "MMarkerEvent":
                parsed = _parse_marker_event(arch_buf, mk_oh, bpm)
                if parsed is not None:
                    markers.append(parsed)
            cur = mk_oh.end_offset
    return tuple(markers)


def extract_archive_timeline(
    data: bytes,
    header: CprHeaderInfo,
    *,
    bpm: float | None = None,
    class_table: dict[int, tuple[str, int]] | None = None,
) -> CprTimeline:
    """Extract tempo map, time signatures, and markers from ``Arrangement1``."""
    arr = find_arch_section(header, "Arrangement1")
    if arr is None:
        return CprTimeline()
    arch_buf = data[arr.payload_offset : arr.end_offset]
    ct = dict(class_table) if class_table is not None else build_archive_class_table(arch_buf)
    tempo_events, fixed_bpm = _parse_tempo_track(arch_buf, ct)
    time_sigs = _parse_signature_track(arch_buf, ct)
    eff_bpm = bpm if (bpm is not None and math.isfinite(bpm) and bpm > 0.0) else fixed_bpm
    markers = _parse_marker_tracks(arch_buf, ct, eff_bpm)
    return CprTimeline(
        tempo_events=tempo_events,
        fixed_tempo_bpm=fixed_bpm,
        time_signatures=time_sigs,
        markers=markers,
    )


def _parse_midi_note_body(
    buf: bytes,
    pos: int,
    end: int,
    class_table: dict[int, tuple[str, int]],
) -> tuple[CprMidiNote | None, int] | None:
    if pos + 13 > end:
        return None
    pos_ticks, channel, pitch, velocity, _flags = struct.unpack_from(">dBBBH", buf, pos)
    after_props = _skip_typed_props(buf, pos + 13, end, class_table)
    if after_props is None or after_props + 25 > end:
        return None
    length_ticks = float(struct.unpack_from(">d", buf, after_props)[0])
    off_vel = int(buf[after_props + 24])
    nxt = after_props + 25
    if not (math.isfinite(pos_ticks) and math.isfinite(length_ticks) and length_ticks >= 0.0):
        return None, nxt
    note = CprMidiNote(
        position_ticks=round(pos_ticks, 6),
        length_ticks=round(length_ticks, 6),
        pitch=int(pitch),
        velocity=int(velocity),
        channel=int(channel),
        off_velocity=off_vel,
    )
    return note, nxt


def _parse_midi_cc_body(
    buf: bytes,
    pos: int,
    end: int,
    class_table: dict[int, tuple[str, int]],
) -> tuple[CprMidiCC | None, int] | None:
    if pos + 13 > end:
        return None
    pos_ticks, channel, controller, value, _flags = struct.unpack_from(">dBBBH", buf, pos)
    after_props = _skip_typed_props(buf, pos + 13, end, class_table)
    if after_props is None:
        return None
    if not math.isfinite(pos_ticks):
        return None, after_props
    cc = CprMidiCC(
        position_ticks=round(pos_ticks, 6),
        controller=int(controller),
        value=int(value),
        channel=int(channel),
    )
    return cc, after_props


def _parse_midi_part_events(
    buf: bytes,
    cur: int,
    end: int,
    ev_count: int,
    class_table: dict[int, tuple[str, int]],
) -> tuple[tuple[CprMidiNote, ...], tuple[CprMidiCC, ...]]:
    notes: list[CprMidiNote] = []
    ccs: list[CprMidiCC] = []
    for _ in range(min(ev_count, _MAX_MIDI_EVENTS)):
        if cur >= end:
            break
        tag = buf[cur]
        if tag == 0x00:
            oh = read_archive_object_header(buf, cur + 1, class_table, limit=end)
            if oh is None:
                break
            if oh.class_name == "MMidiNote":
                parsed_n = _parse_midi_note_body(buf, oh.payload_offset, oh.end_offset, class_table)
                if parsed_n is not None and parsed_n[0] is not None:
                    notes.append(parsed_n[0])
            elif oh.class_name == "MMidiController":
                parsed_c = _parse_midi_cc_body(buf, oh.payload_offset, oh.end_offset, class_table)
                if parsed_c is not None and parsed_c[0] is not None:
                    ccs.append(parsed_c[0])
            cur = oh.end_offset
        elif 0x90 <= tag <= 0x9F:
            parsed_n = _parse_midi_note_body(buf, cur + 1, end, class_table)
            if parsed_n is None:
                break
            if parsed_n[0] is not None:
                notes.append(parsed_n[0])
            cur = parsed_n[1]
        elif 0xB0 <= tag <= 0xBF:
            parsed_c = _parse_midi_cc_body(buf, cur + 1, end, class_table)
            if parsed_c is None:
                break
            if parsed_c[0] is not None:
                ccs.append(parsed_c[0])
            cur = parsed_c[1]
        elif 0xA0 <= tag <= 0xEF:
            nxt = _skip_typed_props(buf, cur + 14, end, class_table) if cur + 14 <= end else None
            if nxt is None:
                break
            cur = nxt
        else:
            break
    return tuple(notes), tuple(ccs)


def _resolve_midi_part_content(
    arch_buf: bytes,
    pos: int,
    end: int,
    class_table: dict[int, tuple[str, int]],
    part_cache: _MidiPartCache,
) -> tuple[str, tuple[CprMidiNote, ...], tuple[CprMidiCC, ...]] | None:
    part_oh = read_archive_object_header(arch_buf, pos, class_table, limit=end)
    if part_oh is None:
        if pos + 8 <= end:
            ref = int(struct.unpack_from(">Q", arch_buf, pos)[0])
            return part_cache.get(ref)
        return None
    if part_oh.class_name != "MMidiPart":
        return None
    sr = _read_bom_str(arch_buf, part_oh.payload_offset, part_oh.end_offset)
    if sr is None or sr[1] + 4 > part_oh.end_offset:
        return None
    part_name, cur_pos = sr
    cur: int | None = cur_pos + 4
    for _ in range(2):
        cur = _skip_obj_or_ref(arch_buf, cur, part_oh.end_offset, class_table) if cur is not None else None
    if cur is None or cur + 5 > part_oh.end_offset:
        return None
    ev_count = int(struct.unpack_from(">I", arch_buf, cur)[0])
    proto_count = int(arch_buf[cur + 4])
    cur += 5
    for _ in range(proto_count):
        cur = _skip_obj_or_ref(arch_buf, cur, part_oh.end_offset, class_table) if cur is not None else None
        if cur is None:
            return None
    notes, ccs = _parse_midi_part_events(arch_buf, cur, part_oh.end_offset, ev_count, class_table)
    content = (part_name, notes, ccs)
    part_cache[part_oh.payload_offset - 8] = content
    part_cache[part_oh.header_offset] = content
    return content


def _parse_midi_part_event(
    arch_buf: bytes,
    oh: ArchiveObjectHeader,
    class_table: dict[int, tuple[str, int]],
    part_cache: _MidiPartCache,
) -> CprMidiPart | None:
    if oh.payload_offset + 26 > oh.end_offset:
        return None
    flags, pos_ticks, len_ticks, src_off = struct.unpack_from(">Hddd", arch_buf, oh.payload_offset)
    if not (math.isfinite(pos_ticks) and math.isfinite(len_ticks) and len_ticks >= 0.0 and math.isfinite(src_off)):
        return None
    content = _resolve_midi_part_content(arch_buf, oh.payload_offset + 26, oh.end_offset, class_table, part_cache)
    if content is None:
        return None
    part_name, notes, ccs = content
    return CprMidiPart(
        name=part_name,
        position_ticks=round(pos_ticks, 6),
        length_ticks=round(len_ticks, 6),
        source_offset_ticks=round(src_off, 6),
        notes=notes,
        controllers=ccs,
        muted=bool(flags & _EVENT_MUTE_FLAG),
        flags=int(flags),
    )


def _walk_midi_track_parts(
    arch_buf: bytes,
    rel_start: int,
    rel_end: int,
    class_table: dict[int, tuple[str, int]],
    part_cache: _MidiPartCache,
) -> tuple[CprMidiPart, ...]:
    if rel_start + 26 > rel_end:
        return ()
    ln = read_archive_object_header(arch_buf, rel_start + 26, class_table, limit=rel_end)
    if ln is None or ln.class_name != "MListNode":
        return ()
    sr = _read_bom_str(arch_buf, ln.payload_offset, ln.end_offset)
    if sr is None or sr[1] + 4 > ln.end_offset:
        return ()
    cur: int | None = sr[1] + 4
    for _ in range(2):
        cur = _skip_obj_or_ref(arch_buf, cur, ln.end_offset, class_table) if cur is not None else None
    if cur is None or cur + 4 > ln.end_offset:
        return ()
    count = int(struct.unpack_from(">I", arch_buf, cur)[0])
    cur += 4
    parts: list[CprMidiPart] = []
    for _ in range(min(count, _MAX_TIMELINE_EVENTS)):
        ev_oh = read_archive_object_header(arch_buf, cur, class_table, limit=ln.end_offset)
        if ev_oh is None:
            break
        if ev_oh.class_name == "MMidiPartEvent":
            parsed = _parse_midi_part_event(arch_buf, ev_oh, class_table, part_cache)
            if parsed is not None:
                parts.append(parsed)
        cur = ev_oh.end_offset
    return tuple(parts)


def _decode_automation_track_obj(arch_buf: bytes, at_oh: ArchiveObjectHeader) -> _AutoTrackInfo:
    if at_oh.payload_size < 14:
        return (False, False, "")
    read_u16, write_u16, target_type = struct.unpack_from(">HHH", arch_buf, at_oh.payload_offset)
    device_path = ""
    if target_type == 7 and at_oh.payload_offset + 10 <= at_oh.end_offset:
        slen = int(struct.unpack_from(">I", arch_buf, at_oh.payload_offset + 6)[0])
        if 1 <= slen <= at_oh.end_offset - (at_oh.payload_offset + 10):
            raw = arch_buf[at_oh.payload_offset + 10 : at_oh.payload_offset + 10 + slen].rstrip(b"\x00")
            device_path = raw.decode("ascii", errors="replace")
    return (bool(read_u16), bool(write_u16), device_path)


def _parse_param_event_bezier(
    arch_buf: bytes,
    pt_oh: ArchiveObjectHeader,
    class_table: dict[int, tuple[str, int]],
) -> CprCurveBezier | None:
    if pt_oh.payload_offset + 18 >= pt_oh.end_offset:
        return None
    has_curve = struct.unpack_from(">H", arch_buf, pt_oh.payload_offset + 16)[0]
    if has_curve != 1:
        return None
    bez_oh = read_archive_object_header(arch_buf, pt_oh.payload_offset + 18, class_table, limit=pt_oh.end_offset)
    if bez_oh is None or bez_oh.class_name != "MParamEventCurveRationalBezier" or bez_oh.payload_size < 12:
        return None
    cx, cy, wt = struct.unpack_from(">fff", arch_buf, bez_oh.payload_offset)
    if math.isfinite(cx) and math.isfinite(cy) and math.isfinite(wt) and wt > 0.0:
        wt_rounded = round(float(wt), 6)
        eff_wt = wt_rounded if wt_rounded > 0.0 else float(wt)
        return CprCurveBezier(round(float(cx), 6), round(float(cy), 6), eff_wt)
    return None


def _parse_lane_tail(
    arch_buf: bytes,
    tail_start: int,
    tail_end: int,
    class_table: dict[int, tuple[str, int]],
    auto_track_cache: dict[int, _AutoTrackInfo],
) -> tuple[bool, bool, str, int, int, int]:
    if tail_end - tail_start < 8:
        return (False, False, "", 0, 0, 0)
    param_id, flags = struct.unpack_from(">II", arch_buf, tail_end - 8)
    read_en, write_en, device_path, height_px = False, False, "", 0
    if tail_start + 12 <= tail_end - 8:
        at_pos = tail_start + 4
        at_oh = read_archive_object_header(arch_buf, at_pos, class_table, limit=tail_end - 8)
        if at_oh is not None and at_oh.class_name == "MAutomationTrack":
            info = _decode_automation_track_obj(arch_buf, at_oh)
            auto_track_cache[at_oh.payload_offset - 8] = info
            read_en, write_en, device_path = info
            after_at = at_oh.end_offset
        else:
            ref = struct.unpack_from(">Q", arch_buf, at_pos)[0]
            read_en, write_en, device_path = auto_track_cache.get(ref, (False, False, ""))
            after_at = at_pos + 8
        if after_at + 4 <= tail_end - 8:
            height_px = int(struct.unpack_from(">I", arch_buf, after_at)[0])
    return (read_en, write_en, device_path, height_px, int(param_id), int(flags))


def _parse_automation_lane(
    arch_buf: bytes,
    oh: ArchiveObjectHeader,
    track_name: str,
    class_table: dict[int, tuple[str, int]],
    auto_track_cache: dict[int, _AutoTrackInfo],
    insert_bypass_tags: Mapping[int, int] | None,
) -> CprAutomationLane | None:
    if oh.payload_offset + 26 > oh.end_offset:
        return None
    al = read_archive_object_header(arch_buf, oh.payload_offset + 26, class_table, limit=oh.end_offset)
    if al is None or al.class_name != "MAutoListNode":
        return None
    sr = _read_bom_str(arch_buf, al.payload_offset, al.end_offset)
    if sr is None or sr[1] + 4 > al.end_offset:
        return None
    cur: int | None = sr[1] + 4
    for _ in range(2):
        cur = _skip_obj_or_ref(arch_buf, cur, al.end_offset, class_table) if cur is not None else None
    if cur is None or cur + 4 > al.end_offset:
        return None
    pt_count = int(struct.unpack_from(">I", arch_buf, cur)[0])
    cur += 4
    points: list[CprAutomationPoint] = []
    for _ in range(min(pt_count, _MAX_AUTOMATION_POINTS)):
        pt_oh = read_archive_object_header(arch_buf, cur, class_table, limit=al.end_offset)
        if pt_oh is None:
            break
        if pt_oh.class_name == "MParamEvent" and pt_oh.payload_offset + 12 <= pt_oh.end_offset:
            pos_ticks, val = struct.unpack_from(">df", arch_buf, pt_oh.payload_offset)
            if math.isfinite(pos_ticks) and math.isfinite(val):
                bezier = _parse_param_event_bezier(arch_buf, pt_oh, class_table)
                points.append(CprAutomationPoint(position_ticks=round(pos_ticks, 6), value=float(val), bezier=bezier))
        cur = pt_oh.end_offset
    read_en, write_en, device_path, height_px, param_id, flags = _parse_lane_tail(
        arch_buf, al.end_offset, oh.end_offset, class_table, auto_track_cache
    )
    target, param_name = classify_automation_lane(device_path, param_id, insert_bypass_tags=insert_bypass_tags)
    return CprAutomationLane(
        track_name=track_name,
        param_id=param_id,
        param_name=param_name,
        read_enabled=read_en,
        points=tuple(points),
        write_enabled=write_en,
        device_path=device_path,
        target=target,
        visible=bool(flags & AUTO_FLAG_VISIBLE),
        discrete=bool(flags & AUTO_FLAG_DISCRETE),
        bipolar=bool(flags & AUTO_FLAG_BIPOLAR),
        height_px=height_px,
        height_rows=height_px_to_track_rows(height_px),
        flags=flags,
    )


def _walk_track_automation_node(
    arch_buf: bytes,
    rel_start: int,
    rel_end: int,
    track_name: str,
    class_table: dict[int, tuple[str, int]],
    insert_bypass_tags: Mapping[int, int] | None,
) -> tuple[tuple[CprAutomationLane, ...], bool, bool, bool]:
    lanes: list[CprAutomationLane] = []
    auto_track_cache: dict[int, _AutoTrackInfo] = {}
    expanded, root_read, root_write = False, False, False
    for noh in _iter_class_instances(arch_buf, class_table, "MAutomationNode", rel_start, rel_end):
        sr = _read_bom_str(arch_buf, noh.payload_offset, noh.end_offset)
        if sr is None or sr[1] + 4 > noh.end_offset:
            continue
        cur: int | None = sr[1] + 4
        for _ in range(2):
            cur = _skip_obj_or_ref(arch_buf, cur, noh.end_offset, class_table) if cur is not None else None
        if cur is None or cur + 6 > noh.end_offset:
            continue
        lane_count = int(struct.unpack_from(">H", arch_buf, cur + 4)[0])
        cur += 6
        for _ in range(min(lane_count, 2048)):
            lane_oh = read_archive_object_header(arch_buf, cur, class_table, limit=noh.end_offset)
            if lane_oh is None:
                break
            if lane_oh.class_name == "MAutomationTrackEvent":
                lane = _parse_automation_lane(
                    arch_buf, lane_oh, track_name, class_table, auto_track_cache, insert_bypass_tags
                )
                if lane is not None:
                    lanes.append(lane)
            cur = lane_oh.end_offset
        at_tail = read_archive_object_header(arch_buf, cur, class_table, limit=noh.end_offset)
        if at_tail is not None and at_tail.class_name == "MAutomationTrack":
            rr, rw, _ = _decode_automation_track_obj(arch_buf, at_tail)
            auto_track_cache[at_tail.payload_offset - 8] = (rr, rw, "")
            root_read, root_write = root_read or rr, root_write or rw
            if at_tail.end_offset + 2 <= noh.end_offset:
                expanded = expanded or bool(struct.unpack_from(">H", arch_buf, at_tail.end_offset)[0])
        elif cur + 10 <= noh.end_offset:
            root_ref, exp_u16 = struct.unpack_from(">QH", arch_buf, cur)
            rr, rw, _ = auto_track_cache.get(root_ref, (False, False, ""))
            root_read, root_write = root_read or rr, root_write or rw
            expanded = expanded or bool(exp_u16)
    return tuple(lanes), expanded, root_read, root_write


def _bypass_tags_for_channel(ch: CprChannel | None) -> dict[int, int] | None:
    if ch is None or not ch.inserts:
        return None
    tags = {ins.slot_index: ins.bypass_tag for ins in ch.inserts if ins.bypass_tag is not None}
    return tags or None


def extract_archive_midi_and_automation_with_states(
    data: bytes,
    header: CprHeaderInfo,
    track_spans: tuple[ArchiveTrackSpan, ...],
    *,
    class_table: dict[int, tuple[str, int]] | None = None,
    channels_by_track: Mapping[int, CprChannel] | None = None,
) -> tuple[
    dict[int, tuple[CprMidiPart, ...]],
    dict[int, tuple[CprAutomationLane, ...]],
    dict[int, tuple[bool, bool, bool]],
]:
    """Extract per-track MIDI parts, automation lanes, and ``(expanded, root_read, root_write)`` in one pass."""
    arr = find_arch_section(header, "Arrangement1")
    if arr is None:
        return {}, {}, {}
    arch_buf = data[arr.payload_offset : arr.end_offset]
    ct = dict(class_table) if class_table is not None else build_archive_class_table(arch_buf)
    part_cache: _MidiPartCache = {}
    midi_by_track: dict[int, tuple[CprMidiPart, ...]] = {}
    auto_by_track: dict[int, tuple[CprAutomationLane, ...]] = {}
    states: dict[int, tuple[bool, bool, bool]] = {}
    for idx, sp in enumerate(track_spans):
        rel_start = sp.abs_payload_offset - arr.payload_offset
        rel_end = sp.abs_end_offset - arr.payload_offset
        if not (0 <= rel_start < rel_end <= len(arch_buf)):
            continue
        if sp.class_name == "MMidiTrackEvent":
            parts = _walk_midi_track_parts(arch_buf, rel_start, rel_end, ct, part_cache)
            if parts:
                midi_by_track[idx] = parts
        ch = channels_by_track.get(idx) if channels_by_track is not None else None
        lanes, expanded, root_read, root_write = _walk_track_automation_node(
            arch_buf, rel_start, rel_end, sp.name, ct, _bypass_tags_for_channel(ch)
        )
        if lanes:
            auto_by_track[idx] = lanes
        if expanded or root_read or root_write:
            states[idx] = (expanded, root_read, root_write)
    return midi_by_track, auto_by_track, states


def extract_archive_midi_and_automation(
    data: bytes,
    header: CprHeaderInfo,
    track_spans: tuple[ArchiveTrackSpan, ...],
    *,
    class_table: dict[int, tuple[str, int]] | None = None,
    channels_by_track: Mapping[int, CprChannel] | None = None,
) -> tuple[dict[int, tuple[CprMidiPart, ...]], dict[int, tuple[CprAutomationLane, ...]]]:
    """Extract per-track MIDI parts and automation lanes from ``Arrangement1``."""
    midi_by_track, auto_by_track, _ = extract_archive_midi_and_automation_with_states(
        data, header, track_spans, class_table=class_table, channels_by_track=channels_by_track
    )
    return midi_by_track, auto_by_track


def extract_archive_track_automation_states(
    data: bytes,
    header: CprHeaderInfo,
    track_spans: tuple[ArchiveTrackSpan, ...],
    *,
    class_table: dict[int, tuple[str, int]] | None = None,
) -> dict[int, tuple[bool, bool, bool]]:
    """Extract per-track ``(automation_expanded, root_read, root_write)`` states from ``Arrangement1``."""
    _, _, states = extract_archive_midi_and_automation_with_states(
        data, header, track_spans, class_table=class_table
    )
    return states
