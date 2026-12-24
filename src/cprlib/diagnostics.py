"""Semantic, structural named-record, and section-aware byte diff diagnostics for ``cprlib`` (L4)."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields, is_dataclass
import hashlib
import math
import re
import struct
from typing import Any

from ._core.codec import (
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_INSTANCE,
    REC_SUBTYPE_INSTANCE_ARRAY,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
)
from ._core.models import (
    CprByteRangeDiff,
    CprChannel,
    CprError,
    CprRecord,
    CprRecordDiff,
    CprSessionDiff,
)
from ._parsing.container import parse_cpr_container, section_for_offset
from ._parsing.mixer import iter_channel_record_blocks
from ._parsing.parser import ParsedCprSession
from ._parsing.records import record_to_dict

_ASCII_ANCHOR_RE = re.compile(rb"[A-Za-z][A-Za-z0-9_.:/-]{3,40}")


def _values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        return (math.isnan(left) and math.isnan(right)) or left == right
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(_values_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_values_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_values_equal(left[k], right[k]) for k in left)
    if (
        is_dataclass(left)
        and not isinstance(left, type)
        and is_dataclass(right)
        and not isinstance(right, type)
        and type(left) is type(right)
    ):
        return all(_values_equal(getattr(left, f.name), getattr(right, f.name)) for f in dataclass_fields(left))
    return bool(left == right)


def _decode_scalars_at(buf: bytes, off: int) -> str:
    parts: list[str] = []
    if off + 2 <= len(buf):
        be16 = struct.unpack_from(">H", buf, off)[0]
        parts.append(f"be16={be16}")
    if off + 4 <= len(buf):
        be32 = struct.unpack_from(">I", buf, off)[0]
        le_f32 = struct.unpack_from("<f", buf, off)[0]
        be_f32 = struct.unpack_from(">f", buf, off)[0]
        parts.append(f"be32=0x{be32:08x}({be32})")
        if math.isfinite(le_f32) and (le_f32 == 0.0 or 1e-5 <= abs(le_f32) <= 1e7):
            parts.append(f"lef32={le_f32:.5g}")
        if math.isfinite(be_f32) and (be_f32 == 0.0 or 1e-5 <= abs(be_f32) <= 1e7):
            parts.append(f"bef32={be_f32:.5g}")
    if off + 8 <= len(buf):
        be_f64 = struct.unpack_from(">d", buf, off)[0]
        if math.isfinite(be_f64) and (be_f64 == 0.0 or 1e-5 <= abs(be_f64) <= 1e9):
            parts.append(f"bef64={be_f64:.6g}")
    return ", ".join(parts)


def _nearest_ascii_anchor(data: bytes, offset: int, *, lookback: int = 256) -> str:
    start = max(0, offset - lookback)
    matches = list(_ASCII_ANCHOR_RE.finditer(data[start:offset]))
    if not matches:
        return ""
    last = matches[-1]
    token = last.group(0).decode("ascii", errors="replace")
    distance = offset - (start + last.start())
    return f"{token}+{distance}"


def _flatten_single_record(rec: CprRecord, path: str, flat: dict[str, tuple[Any, int]]) -> None:
    if rec.type_code != REC_TYPE_CONTAINER:
        flat[path] = (record_to_dict(rec), rec.offset)
        return
    sub = rec.subtype_code
    if sub == REC_SUBTYPE_OBJECT:
        if rec.value:
            flat.update(_flatten_records(rec.value, path))
        else:
            flat[path] = ({}, rec.offset)
        return
    if sub == REC_SUBTYPE_INSTANCE:
        flat[f"{path}/_class"] = (rec.class_name, rec.offset)
        flat[f"{path}/_uid"] = (rec.uid, rec.offset)
        flat[f"{path}/_flags"] = (rec.class_flags, rec.offset)
        if rec.value:
            flat.update(_flatten_records(rec.value, path))
        return
    if sub == REC_SUBTYPE_RECORD_ARRAY:
        for idx, group in enumerate(rec.value):
            flat.update(_flatten_records(group, f"{path}[{idx}]"))
        if not rec.value:
            flat[path] = ([], rec.offset)
        return
    if sub == REC_SUBTYPE_INSTANCE_ARRAY:
        for idx, item in enumerate(rec.value):
            slot_path = f"{path}[{idx}]"
            if item is None:
                flat[slot_path] = (None, rec.offset)
            else:
                _flatten_single_record(item, slot_path, flat)
        if not rec.value:
            flat[path] = ([], rec.offset)
        return
    if sub == REC_SUBTYPE_BLOB and isinstance(rec.value, bytes):
        blob = rec.value
        if len(blob) <= 32:
            flat[path] = (f"<blob {len(blob)}B:{blob.hex()}>", rec.offset)
        else:
            digest = hashlib.sha256(blob).hexdigest()[:16]
            flat[path] = (f"<blob {len(blob)}B:sha256={digest}>", rec.offset)
        return
    flat[path] = (record_to_dict(rec), rec.offset)


def _flatten_records(
    records: tuple[CprRecord, ...],
    prefix: str = "",
) -> dict[str, tuple[Any, int]]:
    flat: dict[str, tuple[Any, int]] = {}
    seen: dict[str, int] = {}
    for rec in records:
        count = seen.get(rec.name, 0)
        seen[rec.name] = count + 1
        key = f"{rec.name}[{count}]" if count > 0 else rec.name
        path = f"{prefix}/{key}" if prefix else key
        _flatten_single_record(rec, path, flat)
    return flat


def diff_cpr_records(before_bytes: bytes, after_bytes: bytes) -> list[CprRecordDiff]:
    """Compare named-record trees of every mixer channel between two ``.cpr`` payloads."""
    before_blocks = iter_channel_record_blocks(before_bytes)
    after_blocks = iter_channel_record_blocks(after_bytes)
    b_map = {f"{idx}:{name}": recs for idx, (_off, name, recs) in enumerate(before_blocks)}
    a_map = {f"{idx}:{name}": recs for idx, (_off, name, recs) in enumerate(after_blocks)}

    diffs: list[CprRecordDiff] = []
    for scope in sorted(set(b_map) | set(a_map)):
        fb = _flatten_records(b_map[scope]) if scope in b_map else {}
        fa = _flatten_records(a_map[scope]) if scope in a_map else {}
        for path in sorted(set(fb) | set(fa)):
            if path not in fb:
                val, off = fa[path]
                diffs.append(CprRecordDiff(scope, path, "added", None, val, None, off))
            elif path not in fa:
                val, off = fb[path]
                diffs.append(CprRecordDiff(scope, path, "removed", val, None, off, None))
            elif not _values_equal(fb[path][0], fa[path][0]):
                vb, ob = fb[path]
                va, oa = fa[path]
                diffs.append(CprRecordDiff(scope, path, "changed", vb, va, ob, oa))
    return diffs


def diff_cpr_bytes(
    before_bytes: bytes,
    after_bytes: bytes,
    *,
    max_ranges: int = 64,
    ignore_offsets: frozenset[int] = frozenset(),
    allow_legacy: bool = True,
) -> list[CprByteRangeDiff]:
    """Diff contiguous changed byte ranges annotated with section and nearest ASCII anchor."""
    header = None
    if len(after_bytes) >= 12:
        try:
            header = parse_cpr_container(after_bytes, allow_legacy=allow_legacy)
        except CprError:
            header = None
    limit = min(len(before_bytes), len(after_bytes))
    ranges: list[CprByteRangeDiff] = []
    i = 0
    while i < limit and len(ranges) < max_ranges:
        if before_bytes[i] == after_bytes[i] or i in ignore_offsets:
            i += 1
            continue
        start = i
        while i < limit and before_bytes[i] != after_bytes[i] and i not in ignore_offsets and (i - start) < 32:
            i += 1
        sec_tag, rel_off = section_for_offset(header, start) if header is not None else ("RAW", start)
        aligned = max(0, start - (start % 4))
        ranges.append(
            CprByteRangeDiff(
                offset=start,
                length=i - start,
                section_tag=sec_tag,
                section_rel_offset=rel_off,
                nearest_anchor=_nearest_ascii_anchor(after_bytes, start),
                before_hex=before_bytes[start:i].hex(" "),
                after_hex=after_bytes[start:i].hex(" "),
                before_scalars=_decode_scalars_at(before_bytes, aligned),
                after_scalars=_decode_scalars_at(after_bytes, aligned),
            )
        )
    if len(before_bytes) != len(after_bytes) and len(ranges) < max_ranges:
        tail_len = abs(len(after_bytes) - len(before_bytes))
        preview_len = min(tail_len, 32)
        sec_tag, rel_off = section_for_offset(header, limit) if header is not None else ("RAW", limit)
        before_tail = before_bytes[limit : limit + preview_len]
        after_tail = after_bytes[limit : limit + preview_len]
        ranges.append(
            CprByteRangeDiff(
                offset=limit,
                length=tail_len,
                section_tag=f"{sec_tag}:TAIL",
                section_rel_offset=rel_off,
                nearest_anchor=_nearest_ascii_anchor(after_bytes if after_tail else before_bytes, limit),
                before_hex=before_tail.hex(" "),
                after_hex=after_tail.hex(" "),
                before_scalars=f"len={len(before_bytes)}",
                after_scalars=f"len={len(after_bytes)}",
            )
        )
    return ranges


def _diff_track_pair(before: Any, after: Any) -> dict[str, tuple[Any, Any]]:
    changes: dict[str, tuple[Any, Any]] = {}
    for attr in (
        "track_type",
        "channels",
        "folder_path",
        "input_bus_name",
        "output_bus_name",
        "vca_group",
        "vca_controls_group",
        "color_index",
        "color_name",
        "selected",
        "height_px",
        "height_rows",
        "events",
        "midi_parts",
        "automation_lanes",
        "automation_expanded",
        "automation_read",
        "automation_write",
    ):
        vb, va = getattr(before, attr), getattr(after, attr)
        if not _values_equal(vb, va):
            changes[attr] = (vb, va)
    return changes


def _diff_channel_pair(before: CprChannel, after: CprChannel) -> dict[str, tuple[Any, Any]]:
    changes: dict[str, tuple[Any, Any]] = {}
    for attr in (
        "channel_type",
        "channel_width",
        "output_bus_uid",
        "output_bus_name",
        "output_bus_enabled",
        "direct_routing",
        "input_bus_uid",
        "input_bus_name",
        "vca_group",
        "vca_controls_group",
        "pre_gain_db",
        "pre_filter",
        "phase_invert",
        "muted",
        "soloed",
        "volume_db",
        "volume_raw",
        "pan",
        "pan_left",
        "pan_right",
        "eq",
        "inserts",
        "inserts_bypassed",
        "inserts_separation_position",
        "sends",
    ):
        vb, va = getattr(before, attr), getattr(after, attr)
        if not _values_equal(vb, va):
            changes[attr] = (vb, va)
    return changes


def _index_named_items(items: tuple[Any, ...]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item.name] = counts.get(item.name, 0) + 1
    seen: dict[str, int] = {}
    indexed: dict[str, Any] = {}
    for item in items:
        if counts[item.name] == 1:
            indexed[item.name] = item
        else:
            seen[item.name] = seen.get(item.name, 0) + 1
            indexed[f"{item.name}#{seen[item.name]}"] = item
    return indexed


_INFO_FIELDS: tuple[str, ...] = (
    "file_format",
    "app_version",
    "bpm",
    "sample_rate",
    "bit_depth",
    "pan_law",
    "frame_rate",
    "project_start_sec",
    "time_signature",
    "track_count",
    "channel_count",
    "pool_clip_count",
    "event_count",
    "section_count",
)


def _diff_session_info(before: ParsedCprSession, after: ParsedCprSession) -> dict[str, tuple[Any, Any]]:
    changes: dict[str, tuple[Any, Any]] = {}
    for field_name in _INFO_FIELDS:
        vb, va = getattr(before.info, field_name), getattr(after.info, field_name)
        if not _values_equal(vb, va):
            changes[field_name] = (vb, va)
    return changes


def _diff_timeline(before: ParsedCprSession, after: ParsedCprSession) -> dict[str, tuple[Any, Any]]:
    changes: dict[str, tuple[Any, Any]] = {}
    for attr in ("tempo_events", "fixed_tempo_bpm", "time_signatures", "markers"):
        vb, va = getattr(before.timeline, attr), getattr(after.timeline, attr)
        if not _values_equal(vb, va):
            changes[attr] = (vb, va)
    return changes


def _diff_window_view(before: ParsedCprSession, after: ParsedCprSession) -> dict[str, tuple[Any, Any]]:
    changes: dict[str, tuple[Any, Any]] = {}
    for attr in (
        "active_window",
        "active_factory_id",
        "open_windows",
        "vertical_scroll",
        "zoom_left",
        "zoom_right",
        "zoom_factor",
        "maximized",
        "mixer_horizontal_scroll",
        "mixer_scroll_positions",
    ):
        vb, va = getattr(before.window_view, attr), getattr(after.window_view, attr)
        if not _values_equal(vb, va):
            changes[attr] = (vb, va)
    return changes


def diff_cpr_sessions(
    before: ParsedCprSession,
    after: ParsedCprSession,
    *,
    include_records: bool = True,
    include_bytes: bool = False,
    max_byte_ranges: int = 64,
    ignore_offsets: frozenset[int] = frozenset(),
) -> CprSessionDiff:
    """Compute a semantic (and optional record/byte) diff between two parsed ``.cpr`` sessions."""
    info_changes = _diff_session_info(before, after)

    tb = _index_named_items(before.tracks)
    ta = _index_named_items(after.tracks)
    track_event_changes = {
        name: (len(tb[name].events), len(ta[name].events))
        for name in sorted(set(tb) & set(ta))
        if len(tb[name].events) != len(ta[name].events)
    }
    track_changes: dict[str, dict[str, tuple[Any, Any]]] = {}
    for name in sorted(set(tb) & set(ta)):
        delta = _diff_track_pair(tb[name], ta[name])
        if delta:
            track_changes[name] = delta

    cb = _index_named_items(before.channels)
    ca = _index_named_items(after.channels)
    channel_changes: dict[str, dict[str, tuple[Any, Any]]] = {}
    for name in sorted(set(cb) & set(ca)):
        delta = _diff_channel_pair(cb[name], ca[name])
        if delta:
            channel_changes[name] = delta

    lg_b = {g.group_id: g for g in before.link_groups}
    lg_a = {g.group_id: g for g in after.link_groups}
    link_group_changes: dict[str, tuple[Any, Any]] = {
        gid: (lg_b.get(gid), lg_a.get(gid))
        for gid in sorted(set(lg_b) | set(lg_a))
        if not _values_equal(lg_b.get(gid), lg_a.get(gid))
    }

    timeline_changes = _diff_timeline(before, after)
    window_view_changes = _diff_window_view(before, after)

    pb = {p.filename or p.name or str(p.clip_id) for p in before.pool_clips}
    pa = {p.filename or p.name or str(p.clip_id) for p in after.pool_clips}

    rec_diffs = tuple(diff_cpr_records(before.raw_bytes, after.raw_bytes)) if include_records else ()
    byte_diffs = (
        tuple(
            diff_cpr_bytes(
                before.raw_bytes,
                after.raw_bytes,
                max_ranges=max_byte_ranges,
                ignore_offsets=ignore_offsets,
            )
        )
        if include_bytes
        else ()
    )
    return CprSessionDiff(
        info_changes=info_changes,
        tracks_added=tuple(sorted(set(ta) - set(tb))),
        tracks_removed=tuple(sorted(set(tb) - set(ta))),
        track_event_changes=track_event_changes,
        track_changes=track_changes,
        channels_added=tuple(sorted(set(ca) - set(cb))),
        channels_removed=tuple(sorted(set(cb) - set(ca))),
        channel_changes=channel_changes,
        link_group_changes=link_group_changes,
        timeline_changes=timeline_changes,
        window_view_changes=window_view_changes,
        pool_clips_added=tuple(sorted(pa - pb)),
        pool_clips_removed=tuple(sorted(pb - pa)),
        record_diffs=rec_diffs,
        byte_diffs=byte_diffs,
    )
