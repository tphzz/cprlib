"""Deterministic Steinberg 64-bit ``ARCH`` parser for Audio Pool clips, ``MAudioEvent`` v6, and fades (L2R)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct

from .._core.archive_codec import (
    ArchiveObjectHeader,
    build_archive_class_table,
    read_arch_bom_str,
    read_arch_obj_or_ref,
    read_archive_object_header,
)
from .._core.codec import BinaryReader
from .._core.models import (
    CprAudioEvent,
    CprCorruptFileError,
    CprHeaderInfo,
    CprPoolClip,
    CprValidationError,
    CprVolumeCurveBezier,
    CprVolumeCurvePoint,
)
from .._core.units import linear_gain_to_db, ticks_to_seconds
from .archive import ArchiveTrackSpan
from .container import find_arch_section

_EVENT_MUTE_FLAG: int = 0x0002
_MAX_TRACK_EVENTS: int = 500_000
_MAX_GTREE_DEPTH: int = 16
_MAX_GTREE_CHILDREN: int = 100_000


@dataclass(frozen=True)
class ArchiveEventSpan:
    """Exact byte locations of one parsed ``MAudioEvent`` inside ``Arrangement1`` for in-place patching."""

    track_index: int
    event_index: int
    class_version: int
    abs_payload_offset: int
    abs_end_offset: int
    abs_gain_offset: int | None
    flags: int
    abs_volume_curve_start: int | None = None
    abs_volume_curve_end: int | None = None


@dataclass(frozen=True)
class _EventWalkContext:
    arch_buf: bytes
    arch_base_offset: int
    class_table: dict[int, tuple[str, int]]
    clip_cache: dict[int, tuple[CprPoolClip, float | None]]
    bpm: float | None
    sample_rate: int


@dataclass(frozen=True)
class _ParsedEventTail:
    ev_name: str | None = None
    has_fade_in: bool = False
    has_fade_out: bool = False
    fade_in_ticks: float | None = None
    fade_out_ticks: float | None = None
    gain_linear: float | None = None
    gain_db: float | None = None
    abs_gain_offset: int | None = None
    volume_curve: tuple[CprVolumeCurvePoint, ...] = ()
    abs_volume_curve_start: int | None = None
    abs_volume_curve_end: int | None = None


_read_bom_str = read_arch_bom_str
_skip_obj_or_ref = read_arch_obj_or_ref


def _parse_fnpath_payload(buf: bytes, start: int, end: int) -> tuple[str | None, str | None, str | None]:
    """Decode an ``FNPath`` object payload into ``(filename, file_type, directory)``."""
    filename, pos = _read_bom_str(buf, start, end)
    if filename is None or pos + 4 > end:
        return None, None, None
    ft_raw = buf[pos : pos + 4]
    file_type = ft_raw.decode("ascii", errors="replace") if all(32 <= b < 127 for b in ft_raw) else None
    pos += 4
    for _ in range(3):
        text, next_pos = _read_bom_str(buf, pos, end)
        if text is None:
            return (filename or None), file_type, None
        pos = next_pos
    if pos + 6 > end:
        return (filename or None), file_type, None
    pos += 6  # u32(1) + u16(0)
    directory, _pos = _read_bom_str(buf, pos, end)
    return (filename or None), file_type, (directory or None)


def _inspect_clip_prop_obj(
    key: str,
    arch_buf: bytes,
    oh: ArchiveObjectHeader,
    tempo_a: float | None,
    tempo_b: float | None,
    orig_dir: str | None,
    samples_per_tick: float | None,
) -> tuple[float | None, float | None, str | None, float | None]:
    if key == "GridDef" and oh.payload_size >= 20:
        ta, tb = struct.unpack_from(">ff", arch_buf, oh.payload_offset + 12)
        if math.isfinite(ta) and 1.0 <= ta <= 999.0:
            tempo_a = round(float(ta), 4)
        if math.isfinite(tb) and 1.0 <= tb <= 999.0:
            tempo_b = round(float(tb), 4)
    elif key == "OrigPath":
        _fn, _ft, directory = _parse_fnpath_payload(arch_buf, oh.payload_offset, oh.end_offset)
        if directory:
            orig_dir = directory
    elif key == "Warpscale" and oh.payload_size >= 36:
        cnt = struct.unpack_from(">I", arch_buf, oh.payload_offset)[0]
        if cnt >= 2 and oh.payload_offset + 4 + cnt * 16 <= oh.end_offset:
            s0, t0 = struct.unpack_from(">dd", arch_buf, oh.payload_offset + 4)
            s1, t1 = struct.unpack_from(">dd", arch_buf, oh.payload_offset + 4 + (cnt - 1) * 16)
            ds, dt = s1 - s0, t1 - t0
            if math.isfinite(ds) and math.isfinite(dt) and dt > 0.0 and ds > 0.0:
                ratio = ds / dt
                if math.isfinite(ratio) and ratio > 0.0:
                    samples_per_tick = ratio
    return tempo_a, tempo_b, orig_dir, samples_per_tick


def _parse_clip_property_bag(
    arch_buf: bytes,
    pos: int,
    end: int,
    class_table: dict[int, tuple[str, int]],
) -> tuple[float | None, float | None, str | None, float | None, int]:
    """Parse ``PAudioClip``'s counted property bag; returns ``(tempo_a, tempo_b, orig_dir, spt, end_pos)``."""
    tempo_a: float | None = None
    tempo_b: float | None = None
    orig_dir: str | None = None
    samples_per_tick: float | None = None
    if pos + 4 > end:
        return tempo_a, tempo_b, orig_dir, samples_per_tick, pos
    prop_count = struct.unpack_from(">I", arch_buf, pos)[0]
    pos += 4
    if prop_count > 64:
        return tempo_a, tempo_b, orig_dir, samples_per_tick, pos
    reader = BinaryReader(arch_buf, pos, end)
    for _ in range(prop_count):
        try:
            key = reader.read_ascii_name()
            tag = reader.u16()
        except CprCorruptFileError:
            break
        if tag in (0x0001, 0x0004):
            if reader.remaining < 8:
                break
            reader.read_bytes(8)
        elif tag == 0x0008:
            _txt, nxt = _read_bom_str(arch_buf, reader.pos, end)
            if nxt <= reader.pos:
                break
            reader.read_bytes(nxt - reader.pos)
        elif tag in (0x0012, 0x0022, 0x0092):
            oh, _ref, nxt = _skip_obj_or_ref(arch_buf, reader.pos, class_table, end)
            if nxt <= reader.pos:
                break
            if oh is not None:
                tempo_a, tempo_b, orig_dir, samples_per_tick = _inspect_clip_prop_obj(
                    key, arch_buf, oh, tempo_a, tempo_b, orig_dir, samples_per_tick
                )
            reader.read_bytes(nxt - reader.pos)
        else:
            break
    return tempo_a, tempo_b, orig_dir, samples_per_tick, reader.pos


def _parse_audio_file_metadata(
    arch_buf: bytes,
    cluster_oh: ArchiveObjectHeader,
    class_table: dict[int, tuple[str, int]],
) -> tuple[int | None, int | None, int | None, float | None]:
    """Extract ``(length_samples, bit_depth, channels, sample_rate)`` from ``AudioCluster -> AudioFile``."""
    if cluster_oh.class_name != "AudioCluster":
        return None, None, None, None
    _, _, pos = _skip_obj_or_ref(arch_buf, cluster_oh.payload_offset, class_table, cluster_oh.end_offset)
    if pos <= cluster_oh.payload_offset or pos + 6 > cluster_oh.end_offset:
        return None, None, None, None
    af_oh = read_archive_object_header(arch_buf, pos + 6, class_table, limit=cluster_oh.end_offset)
    if af_oh is None or af_oh.class_name != "AudioFile" or af_oh.payload_size < 18:
        return None, None, None, None
    length_samples, bit_depth, _bpf, channels, sr = struct.unpack_from(">QHHHf", arch_buf, af_oh.payload_offset)
    valid_sr = float(sr) if math.isfinite(sr) and 1.0 <= sr <= 1_000_000.0 else None
    valid_bd = int(bit_depth) if bit_depth in (8, 16, 24, 32, 64) else None
    valid_ch = int(channels) if 1 <= channels <= 64 else None
    return int(length_samples), valid_bd, valid_ch, valid_sr


def _skip_clip_preamble(
    arch_buf: bytes,
    clip_oh: ArchiveObjectHeader,
    class_table: dict[int, tuple[str, int]],
) -> tuple[str | None, int | None]:
    end = clip_oh.end_offset
    clip_name, pos = _read_bom_str(arch_buf, clip_oh.payload_offset, end)
    if clip_name is None or pos + 4 > end:
        return None, None
    pos += 4  # u32(0)
    for _ in range(2):
        _, _, nxt = _skip_obj_or_ref(arch_buf, pos, class_table, end)
        if nxt <= pos:
            return clip_name or None, None
        pos = nxt
    if pos + 4 <= end:
        hp_count = struct.unpack_from(">I", arch_buf, pos)[0]
        pos += 4
        for _ in range(min(hp_count, 100_000)):
            _, _, nxt = _skip_obj_or_ref(arch_buf, pos, class_table, end)
            if nxt <= pos:
                return clip_name or None, None
            pos = nxt
    return (clip_name or None), pos


def parse_paudio_clip(
    arch_buf: bytes,
    arch_base_offset: int,
    clip_oh: ArchiveObjectHeader,
    class_table: dict[int, tuple[str, int]],
) -> tuple[CprPoolClip, float | None]:
    """Decode one ``PAudioClip`` ``ARCH`` object into ``(CprPoolClip, samples_per_tick)``."""
    end = clip_oh.end_offset
    canonical_ref = clip_oh.payload_offset - 8 if clip_oh.payload_offset >= 8 else clip_oh.header_offset
    clip_name, pos = _skip_clip_preamble(arch_buf, clip_oh, class_table)
    filename: str | None = None
    file_type: str | None = None
    directory: str | None = None
    tempo_a: float | None = None
    tempo_b: float | None = None
    orig_dir: str | None = None
    samples_per_tick: float | None = None
    length_samples: int | None = None
    bit_depth: int | None = None
    channels: int | None = None
    sample_rate: float | None = None

    if pos is not None:
        fn_oh, _, nxt = _skip_obj_or_ref(arch_buf, pos, class_table, end)
        if nxt > pos:
            pos = nxt
            if fn_oh is not None:
                filename, file_type, directory = _parse_fnpath_payload(arch_buf, fn_oh.payload_offset, fn_oh.end_offset)
            if pos + 18 <= end:
                pos += 18
                tempo_a, tempo_b, orig_dir, samples_per_tick, pos = _parse_clip_property_bag(
                    arch_buf, pos, end, class_table
                )
                cluster_oh, _, _ = _skip_obj_or_ref(arch_buf, pos, class_table, end)
                if cluster_oh is not None:
                    length_samples, bit_depth, channels, sample_rate = _parse_audio_file_metadata(
                        arch_buf, cluster_oh, class_table
                    )

    clip = CprPoolClip(
        clip_id=canonical_ref,
        name=clip_name,
        filename=filename,
        tempo_a=tempo_a,
        tempo_b=tempo_b,
        offset=arch_base_offset + clip_oh.header_offset,
        directory=directory,
        orig_directory=orig_dir,
        file_type=file_type,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        channels=channels,
        length_samples=length_samples,
        follow_tempo=samples_per_tick is not None,
        clip_ref=canonical_ref,
    )
    return clip, samples_per_tick


def _parse_fade_ticks(
    arch_buf: bytes,
    fade_oh: ArchiveObjectHeader,
    class_table: dict[int, tuple[str, int]],
) -> float | None:
    """Extract fade length in ticks from an ``MFadeIn`` / ``MFadeOut`` ``ARCH`` object."""
    interp = read_archive_object_header(arch_buf, fade_oh.payload_offset, class_table, limit=fade_oh.end_offset)
    if interp is None or interp.payload_size < 20:
        return None
    cnt = struct.unpack_from(">I", arch_buf, interp.payload_offset)[0]
    summary_off = interp.payload_offset + 4 + cnt * 16
    if cnt > 4096 or summary_off + 16 > interp.end_offset:
        return None
    _xmin, xmax = struct.unpack_from(">dd", arch_buf, summary_off)
    return float(xmax) if math.isfinite(xmax) and xmax >= 0.0 else None


def _parse_volume_curve_node(
    arch_buf: bytes,
    vc_oh: ArchiveObjectHeader,
    class_table: dict[int, tuple[str, int]],
    *,
    eff_sr: int,
) -> tuple[CprVolumeCurvePoint, ...]:
    """Decode ``VolumeCurveDataNode v0`` -> ``VolumeCurveEvent v0`` + optional rational Bézier curves."""
    if vc_oh.class_name != "VolumeCurveDataNode" or vc_oh.payload_size < 28:
        return ()
    count = int(struct.unpack_from(">I", arch_buf, vc_oh.payload_offset + 24)[0])
    if count == 0 or count > 1_000_000:
        return ()
    points: list[CprVolumeCurvePoint] = []
    cur = vc_oh.payload_offset + 28
    end = vc_oh.end_offset
    for _ in range(count):
        ev_oh = read_archive_object_header(arch_buf, cur, class_table, limit=end)
        if ev_oh is None or ev_oh.class_name != "VolumeCurveEvent" or ev_oh.payload_size < 18:
            break
        pos_samples, gain_lin, has_curve = struct.unpack_from(">ddH", arch_buf, ev_oh.payload_offset)
        cur = ev_oh.end_offset
        if not (math.isfinite(pos_samples) and math.isfinite(gain_lin)) or pos_samples < 0.0 or gain_lin < 0.0:
            continue
        bezier: CprVolumeCurveBezier | None = None
        if has_curve == 1 and ev_oh.payload_offset + 18 < ev_oh.end_offset:
            bez_oh = read_archive_object_header(arch_buf, ev_oh.payload_offset + 18, class_table, limit=ev_oh.end_offset)
            if bez_oh is not None and bez_oh.class_name == "MParamEventCurveRationalBezier" and bez_oh.payload_size >= 12:
                cx, cy, wt = struct.unpack_from(">fff", arch_buf, bez_oh.payload_offset)
                if math.isfinite(cx) and math.isfinite(cy) and math.isfinite(wt) and wt > 0.0:
                    bezier = CprVolumeCurveBezier(round(float(cx), 6), round(float(cy), 6), round(float(wt), 6))
        gdb = linear_gain_to_db(float(gain_lin))
        norm_pos = 0.0 if pos_samples == 0.0 else float(pos_samples)
        norm_gain = 0.0 if gain_lin == 0.0 else float(gain_lin)
        points.append(
            CprVolumeCurvePoint(
                position_samples=round(norm_pos, 3),
                gain_linear=norm_gain,
                gain_db=round(gdb, 3) if gdb is not None else None,
                position_sec=round(norm_pos / float(eff_sr), 6) if eff_sr > 0 else None,
                bezier=bezier,
            )
        )
    return tuple(points)


def _parse_event_tail(
    ctx: _EventWalkContext,
    tail_pos: int,
    end: int,
    *,
    eff_sr: int,
) -> _ParsedEventTail:
    if tail_pos < 0 or tail_pos + 8 > end:
        return _ParsedEventTail()
    p = tail_pos + 8  # u64(1)
    fi_oh, fi_ref, nxt = _skip_obj_or_ref(ctx.arch_buf, p, ctx.class_table, end)
    if nxt <= p:
        return _ParsedEventTail()
    p = nxt
    fade_in_ticks = _parse_fade_ticks(ctx.arch_buf, fi_oh, ctx.class_table) if fi_oh is not None else None

    fo_oh, fo_ref, nxt = _skip_obj_or_ref(ctx.arch_buf, p, ctx.class_table, end)
    if nxt <= p:
        return _ParsedEventTail(has_fade_in=(fi_oh is not None or fi_ref is not None), fade_in_ticks=fade_in_ticks)
    p = nxt
    fade_out_ticks = _parse_fade_ticks(ctx.arch_buf, fo_oh, ctx.class_table) if fo_oh is not None else None

    _, _, nxt = _skip_obj_or_ref(ctx.arch_buf, p, ctx.class_table, end)  # envelope / xfade slot
    if nxt <= p:
        return _ParsedEventTail(
            has_fade_in=(fi_oh is not None or fi_ref is not None),
            has_fade_out=(fo_oh is not None or fo_ref is not None),
            fade_in_ticks=fade_in_ticks,
            fade_out_ticks=fade_out_ticks,
        )
    p = nxt
    ev_name, p = _read_bom_str(ctx.arch_buf, p, end)
    gain_linear: float | None = None
    gain_db: float | None = None
    abs_gain_offset: int | None = None
    volume_curve: tuple[CprVolumeCurvePoint, ...] = ()
    abs_vc_start: int | None = None
    abs_vc_end: int | None = None
    if ev_name is not None and p + 8 <= end and ctx.arch_buf[p : p + 4] == b"\x00\x00\x00\x00":
        gain_off = p + 4
        raw_g = struct.unpack_from(">f", ctx.arch_buf, gain_off)[0]
        if math.isfinite(raw_g) and raw_g >= 0.0:
            gain_linear = round(float(raw_g), 6)
            gdb = linear_gain_to_db(float(raw_g))
            gain_db = round(gdb, 3) if gdb is not None else None
            abs_gain_offset = ctx.arch_base_offset + gain_off
        vc_pos = p + 14
        if vc_pos + 16 <= end:
            vc_oh = read_archive_object_header(ctx.arch_buf, vc_pos, ctx.class_table, limit=end)
            if vc_oh is not None and vc_oh.class_name == "VolumeCurveDataNode":
                abs_vc_start = ctx.arch_base_offset + vc_oh.header_offset
                abs_vc_end = ctx.arch_base_offset + vc_oh.end_offset
                volume_curve = _parse_volume_curve_node(ctx.arch_buf, vc_oh, ctx.class_table, eff_sr=eff_sr)
    return _ParsedEventTail(
        ev_name=(ev_name or None),
        has_fade_in=(fi_oh is not None or fi_ref is not None),
        has_fade_out=(fo_oh is not None or fo_ref is not None),
        fade_in_ticks=fade_in_ticks,
        fade_out_ticks=fade_out_ticks,
        gain_linear=gain_linear,
        gain_db=gain_db,
        abs_gain_offset=abs_gain_offset,
        volume_curve=volume_curve,
        abs_volume_curve_start=abs_vc_start,
        abs_volume_curve_end=abs_vc_end,
    )


def _compute_event_timing(
    pos_ticks: float,
    len_ticks: float,
    off_ticks: float,
    spt: float | None,
    *,
    bpm: float | None,
    eff_sr: int,
) -> tuple[float | None, float, float, float, float]:
    eff_bpm = bpm if (bpm is not None and math.isfinite(bpm) and bpm > 0.0) else None
    pos_sec = round(ticks_to_seconds(pos_ticks, eff_bpm), 6) if eff_bpm is not None else None
    if spt is not None and math.isfinite(spt) and spt > 0.0:
        raw_ls = len_ticks * spt
        raw_os = off_ticks * spt
        len_samples = round(raw_ls, 3) if math.isfinite(raw_ls) else 0.0
        off_samples = round(raw_os, 3) if math.isfinite(raw_os) else 0.0
        len_sec = round(len_samples / float(eff_sr), 6)
        off_sec = round(off_samples / float(eff_sr), 6)
    elif eff_bpm is not None:
        len_sec = round(ticks_to_seconds(len_ticks, eff_bpm), 6)
        off_sec = round(ticks_to_seconds(off_ticks, eff_bpm), 6)
        len_samples = round(len_sec * float(eff_sr), 3)
        off_samples = round(off_sec * float(eff_sr), 3)
    else:
        len_samples = len_ticks
        off_samples = off_ticks
        len_sec = round(len_samples / float(eff_sr), 6)
        off_sec = round(off_samples / float(eff_sr), 6)
    return pos_sec, len_samples, len_sec, off_samples, off_sec


def _resolve_event_clip(
    ctx: _EventWalkContext,
    pos: int,
    end: int,
) -> tuple[CprPoolClip | None, float | None, int | None, int]:
    clip_oh, clip_ref, tail_pos = _skip_obj_or_ref(ctx.arch_buf, pos, ctx.class_table, end)
    if tail_pos <= pos:
        return None, None, None, pos
    if clip_oh is not None and clip_oh.class_name == "PAudioClip":
        clip, spt = parse_paudio_clip(ctx.arch_buf, ctx.arch_base_offset, clip_oh, ctx.class_table)
        if clip.clip_ref is not None:
            ctx.clip_cache[clip.clip_ref] = (clip, spt)
        ctx.clip_cache.setdefault(clip_oh.header_offset, (clip, spt))
        return clip, spt, clip.clip_ref, tail_pos
    if clip_ref is not None and clip_ref in ctx.clip_cache:
        clip, spt = ctx.clip_cache[clip_ref]
        return clip, spt, clip.clip_ref, tail_pos
    return None, None, clip_ref, tail_pos


def _parse_single_audio_event(
    ctx: _EventWalkContext,
    ev_oh: ArchiveObjectHeader,
    track_index: int,
    event_index: int,
) -> tuple[CprAudioEvent, ArchiveEventSpan] | None:
    end = ev_oh.end_offset
    flags = struct.unpack_from(">H", ctx.arch_buf, ev_oh.payload_offset)[0]
    pos_ticks, len_ticks, off_ticks = struct.unpack_from(">ddd", ctx.arch_buf, ev_oh.payload_offset + 2)
    if not (math.isfinite(pos_ticks) and math.isfinite(len_ticks) and math.isfinite(off_ticks)):
        return None
    if len_ticks < 0.0 or off_ticks < 0.0:
        return None
    clip, spt, resolved_ref, tail_pos = _resolve_event_clip(ctx, ev_oh.payload_offset + 26, end)
    clip_sr = int(round(clip.sample_rate)) if (clip is not None and clip.sample_rate and clip.sample_rate >= 1.0) else 0
    eff_sr = clip_sr if clip_sr > 0 else ctx.sample_rate
    tail = (
        _parse_event_tail(ctx, tail_pos, end, eff_sr=eff_sr)
        if tail_pos > ev_oh.payload_offset + 26
        else _ParsedEventTail()
    )
    pos_sec, len_samples, len_sec, off_samples, off_sec = _compute_event_timing(
        pos_ticks, len_ticks, off_ticks, spt, bpm=ctx.bpm, eff_sr=eff_sr
    )
    eff_bpm = ctx.bpm if (ctx.bpm is not None and math.isfinite(ctx.bpm) and ctx.bpm > 0.0) else None
    fi_sec = (
        round(ticks_to_seconds(tail.fade_in_ticks, eff_bpm), 6)
        if (tail.fade_in_ticks is not None and eff_bpm)
        else None
    )
    fo_sec = (
        round(ticks_to_seconds(tail.fade_out_ticks, eff_bpm), 6)
        if (tail.fade_out_ticks is not None and eff_bpm)
        else None
    )

    event = CprAudioEvent(
        clip_name=tail.ev_name or (clip.name if clip else None),
        source_file=clip.filename if clip else None,
        pool_clip_id=clip.clip_id if clip else resolved_ref,
        position_ticks=pos_ticks,
        position_sec=pos_sec,
        length_samples=len_samples,
        length_sec=len_sec,
        source_offset_samples=off_samples,
        source_offset_sec=off_sec,
        gain_linear=tail.gain_linear,
        gain_db=tail.gain_db,
        has_fade_in=tail.has_fade_in,
        has_fade_out=tail.has_fade_out,
        offset=ctx.arch_base_offset + ev_oh.header_offset,
        length_ticks=len_ticks,
        source_offset_ticks=off_ticks,
        muted=bool(flags & _EVENT_MUTE_FLAG),
        fade_in_ticks=round(tail.fade_in_ticks, 4) if tail.fade_in_ticks is not None else None,
        fade_in_sec=fi_sec,
        fade_out_ticks=round(tail.fade_out_ticks, 4) if tail.fade_out_ticks is not None else None,
        fade_out_sec=fo_sec,
        flags=flags,
        clip_ref=resolved_ref,
        volume_curve=tail.volume_curve,
    )
    span = ArchiveEventSpan(
        track_index=track_index,
        event_index=event_index,
        class_version=ev_oh.class_version,
        abs_payload_offset=ctx.arch_base_offset + ev_oh.payload_offset,
        abs_end_offset=ctx.arch_base_offset + ev_oh.end_offset,
        abs_gain_offset=tail.abs_gain_offset,
        flags=flags,
        abs_volume_curve_start=tail.abs_volume_curve_start,
        abs_volume_curve_end=tail.abs_volume_curve_end,
    )
    return event, span


def _walk_audio_track_events(
    ctx: _EventWalkContext,
    track_span: ArchiveTrackSpan,
    track_index: int,
) -> tuple[tuple[CprAudioEvent, ...], tuple[ArchiveEventSpan, ...]]:
    rel_start = track_span.abs_payload_offset - ctx.arch_base_offset
    rel_end = track_span.abs_end_offset - ctx.arch_base_offset
    sub0 = read_archive_object_header(ctx.arch_buf, rel_start + 26, ctx.class_table, limit=rel_end)
    if sub0 is None or sub0.class_name != "MListNode":
        return (), ()
    tname, pos = _read_bom_str(ctx.arch_buf, sub0.payload_offset, sub0.end_offset)
    if tname is None or pos + 4 > sub0.end_offset:
        return (), ()
    pos += 4  # u32(0)
    for _ in range(2):
        _, _, nxt = _skip_obj_or_ref(ctx.arch_buf, pos, ctx.class_table, sub0.end_offset)
        if nxt <= pos:
            return (), ()
        pos = nxt
    if pos + 4 > sub0.end_offset:
        return (), ()
    ev_cnt = struct.unpack_from(">I", ctx.arch_buf, pos)[0]
    if ev_cnt == 0 or ev_cnt > _MAX_TRACK_EVENTS:
        return (), ()
    pos += 4
    events: list[CprAudioEvent] = []
    spans: list[ArchiveEventSpan] = []
    for _ in range(ev_cnt):
        ev_oh = read_archive_object_header(ctx.arch_buf, pos, ctx.class_table, limit=sub0.end_offset)
        if ev_oh is None:
            break
        pos = ev_oh.end_offset
        if ev_oh.class_name != "MAudioEvent" or ev_oh.payload_size < 34:
            continue
        parsed = _parse_single_audio_event(ctx, ev_oh, track_index, len(events))
        if parsed is not None:
            events.append(parsed[0])
            spans.append(parsed[1])
    return tuple(events), tuple(spans)


def _walk_pool_gtree(ctx: _EventWalkContext, oh: ArchiveObjectHeader, depth: int) -> None:
    if depth > _MAX_GTREE_DEPTH or oh.class_name != "GTreeEntry":
        return
    item_oh, _ref, pos = _skip_obj_or_ref(ctx.arch_buf, oh.payload_offset, ctx.class_table, oh.end_offset)
    if pos <= oh.payload_offset:
        return
    if item_oh is not None and item_oh.class_name == "PAudioClip":
        clip, spt = parse_paudio_clip(ctx.arch_buf, ctx.arch_base_offset, item_oh, ctx.class_table)
        if clip.clip_ref is not None and clip.clip_ref not in ctx.clip_cache:
            ctx.clip_cache[clip.clip_ref] = (clip, spt)
            ctx.clip_cache.setdefault(item_oh.header_offset, (clip, spt))
    if pos + 6 > oh.end_offset:
        return
    _flags, child_cnt = struct.unpack_from(">HI", ctx.arch_buf, pos)
    pos += 6
    if child_cnt > _MAX_GTREE_CHILDREN:
        return
    for _ in range(child_cnt):
        ch_oh, _ch_ref, nxt = _skip_obj_or_ref(ctx.arch_buf, pos, ctx.class_table, oh.end_offset)
        if nxt <= pos:
            break
        pos = nxt
        if ch_oh is not None:
            _walk_pool_gtree(ctx, ch_oh, depth + 1)


def _walk_pool_trees(ctx: _EventWalkContext) -> None:
    """Walk every ``PPool -> GTree -> GTreeEntry`` tree in ``Arrangement1`` to register unused Pool clips."""
    ppool_offsets = tuple(off for off, (cls_name, _ver) in ctx.class_table.items() if cls_name == "PPool")
    for off in ppool_offsets:
        pp_oh = read_archive_object_header(ctx.arch_buf, off, ctx.class_table)
        if pp_oh is None:
            continue
        gt_oh = read_archive_object_header(ctx.arch_buf, pp_oh.payload_offset, ctx.class_table, limit=pp_oh.end_offset)
        if gt_oh is None or gt_oh.class_name != "GTree":
            continue
        root_entry = read_archive_object_header(
            ctx.arch_buf, gt_oh.payload_offset, ctx.class_table, limit=gt_oh.end_offset
        )
        if root_entry is not None and root_entry.class_name == "GTreeEntry":
            _walk_pool_gtree(ctx, root_entry, 0)


def extract_archive_pool_and_events(
    data: bytes,
    header: CprHeaderInfo,
    track_spans: tuple[ArchiveTrackSpan, ...],
    *,
    bpm: float | None,
    sample_rate: int,
    class_table: dict[int, tuple[str, int]] | None = None,
) -> tuple[dict[int, tuple[CprAudioEvent, ...]], dict[int, tuple[ArchiveEventSpan, ...]], tuple[CprPoolClip, ...]]:
    """Deterministically walk ``MAudioTrackEvent`` lists and ``PPool`` ``GTreeEntry`` clips in ``Arrangement1``."""
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise CprValidationError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    arr = find_arch_section(header, "Arrangement1")
    if arr is None:
        return {}, {}, ()
    arch_buf = data[arr.payload_offset : arr.end_offset]
    ctx = _EventWalkContext(
        arch_buf=arch_buf,
        arch_base_offset=arr.payload_offset,
        class_table=dict(class_table) if class_table is not None else build_archive_class_table(arch_buf),
        clip_cache={},
        bpm=bpm,
        sample_rate=sample_rate,
    )
    events_by_track: dict[int, tuple[CprAudioEvent, ...]] = {}
    spans_by_track: dict[int, tuple[ArchiveEventSpan, ...]] = {}
    for idx, sp in enumerate(track_spans):
        if sp.class_name != "MAudioTrackEvent":
            continue
        evs, sps = _walk_audio_track_events(ctx, sp, idx)
        events_by_track[idx] = evs
        spans_by_track[idx] = sps

    _walk_pool_trees(ctx)

    unique_clips: dict[int, CprPoolClip] = {}
    for clip, _spt in ctx.clip_cache.values():
        if clip.clip_ref is not None:
            unique_clips.setdefault(clip.clip_ref, clip)
    return events_by_track, spans_by_track, tuple(unique_clips.values())
