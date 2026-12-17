"""Arrangement, tempo, pool clip, and audio event extraction for ``cprlib`` (L2R)."""

from __future__ import annotations

from collections import Counter
import math
import re
import struct

from .._core.codec import (
    CLIP_DEF_MAGIC,
    INLINE_EVENT_DEF,
    NUL_UTF8_BOM,
    TRACK_NODE_MAGIC,
    decode_bom_string_before,
)
from .._core.models import CprAudioEvent, CprPoolClip, CprTrack, CprValidationError
from .._core.units import linear_gain_to_db, ticks_to_seconds

_TEMPO_MARKERS: tuple[bytes, ...] = (b"MTempoTrackEvent", b"MTempoEvent", b"MTempoTrack")
_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".aif", ".aiff", ".flac", ".bwf", ".rf64")
_CLASSREF_RE = re.compile(rb"\x80[\x00-\x0f][\x00-\xff]{2}")
_INLINE_POOL_CLIP_RE = re.compile(rb"PAudioClip\x00\x00\x04")
_MAX_EVENT_POS_TICKS: float = 1e10
_MAX_EVENT_SAMPLES: float = 1e11
_MAX_EVENT_TAIL_SCAN: int = 4096


def detect_bpm(data: bytes) -> float | None:
    """Best-effort single-tempo detection from seconds-per-beat float32 near tempo markers."""
    for marker in _TEMPO_MARKERS:
        for match in re.finditer(re.escape(marker), data):
            window = data[match.end() : match.end() + 256]
            for off in range(0, max(0, len(window) - 3)):
                spb = float(struct.unpack_from(">f", window, off)[0])
                if 0.2 < spb < 1.5 and math.isfinite(spb):
                    bpm = 60.0 / spb
                    if abs(bpm - round(bpm, 2)) < 1e-4:
                        return round(bpm, 3)
    return None


def find_track_nodes(data: bytes) -> tuple[tuple[int, str, int], ...]:
    """Return ``((offset, track_name, declared_event_count), ...)`` in file order."""
    nodes: list[tuple[int, str, int]] = []
    for match in re.finditer(re.escape(TRACK_NODE_MAGIC), data):
        zero_start = match.start() - 4
        if zero_start < 9 or match.end() + 4 > len(data):
            continue
        if data[zero_start : zero_start + 4] != b"\x00\x00\x00\x00":
            continue
        if data[zero_start - 4 : zero_start] != NUL_UTF8_BOM:
            continue
        name = decode_bom_string_before(data, zero_start - 4)
        count = int(struct.unpack_from(">I", data, match.end())[0])
        nodes.append((match.start(), (name or "?").strip(), count))
    return tuple(nodes)


def detect_event_classref(data: bytes) -> bytes | None:
    """Detect the file-local 4-byte ``0x80xxxxxx`` classref used by ``MAudioEvent``."""
    counts: Counter[bytes] = Counter()
    limit = len(data)
    for match in _CLASSREF_RE.finditer(data):
        pos = match.start()
        if pos + 34 > limit or data[pos + 8 : pos + 10] != b"\x00\x00":
            continue
        ev_pos, ev_len, ev_so = struct.unpack_from(">ddd", data, pos + 10)
        if (
            math.isfinite(ev_pos)
            and math.isfinite(ev_len)
            and math.isfinite(ev_so)
            and 0.0 <= ev_pos < _MAX_EVENT_POS_TICKS
            and 0.0 <= ev_len < _MAX_EVENT_SAMPLES
            and 0.0 <= ev_so < _MAX_EVENT_SAMPLES
        ):
            counts[data[pos : pos + 4]] += 1
    return counts.most_common(1)[0][0] if counts else None


def _scan_pool_clip(offset: int, clip_id: int | None, name: str | None, seg: bytes) -> CprPoolClip:
    filename: str | None = None
    for match in re.finditer(re.escape(NUL_UTF8_BOM), seg):
        cand = decode_bom_string_before(seg, match.start())
        if cand and cand.lower().endswith(_AUDIO_EXTENSIONS):
            filename = cand
            break
    tempo_a: float | None = None
    tempo_b: float | None = None
    gd = seg.find(b"GridDef")
    if gd >= 0:
        base = gd + 18
        if base + 20 <= len(seg):
            _, _, _, ta, tb = struct.unpack_from(">IIIff", seg, base)
            if math.isfinite(ta) and math.isfinite(tb):
                tempo_a, tempo_b = round(ta, 4), round(tb, 4)
    return CprPoolClip(
        clip_id=clip_id,
        name=name,
        filename=filename,
        tempo_a=tempo_a,
        tempo_b=tempo_b,
        offset=offset,
    )


def find_pool_clips(data: bytes) -> tuple[CprPoolClip, ...]:
    """Extract pool clip definitions (``0x80000636`` references and inline ``PAudioClip``)."""
    clips: list[CprPoolClip] = []
    total = len(data)
    for match in re.finditer(re.escape(CLIP_DEF_MAGIC), data):
        pos = match.start()
        if pos + 12 > total:
            continue
        cid, ln = struct.unpack_from(">II", data, pos + 4)
        if not (5 <= ln <= 96) or pos + 12 + ln > total:
            continue
        raw = data[pos + 12 : pos + 12 + ln]
        if not raw.endswith(NUL_UTF8_BOM):
            continue
        try:
            name = raw[:-4].decode("utf-8")
        except UnicodeDecodeError:
            continue
        seg_start = pos + 12 + ln
        seg = data[seg_start : min(total, seg_start + 60_000)]
        nxt = seg.find(CLIP_DEF_MAGIC)
        if nxt > 0:
            seg = seg[:nxt]
        clips.append(_scan_pool_clip(pos, cid, name, seg))

    for inline in _INLINE_POOL_CLIP_RE.finditer(data):
        if inline.end() + 8 > total:
            continue
        p = inline.end() + 4
        ln = int(struct.unpack_from(">I", data, p)[0])
        inline_name: str | None = None
        if 5 <= ln <= 96 and p + 4 + ln <= total:
            raw = data[p + 4 : p + 4 + ln]
            if raw.endswith(NUL_UTF8_BOM):
                inline_name = raw[:-4].decode("utf-8", errors="replace")
        seg = data[p : min(total, p + 60_000)]
        nxt = seg.find(CLIP_DEF_MAGIC)
        if nxt > 0:
            seg = seg[:nxt]
        clips.append(_scan_pool_clip(inline.start(), None, inline_name, seg))

    clips.sort(key=lambda clip: clip.offset)
    return tuple(clips)


def _extract_event_tail(seg: bytes) -> tuple[str | None, float | None]:
    for match in re.finditer(re.escape(NUL_UTF8_BOM), seg):
        cand = decode_bom_string_before(seg, match.start())
        if not cand or "\\" in cand:
            continue
        q = match.end()
        if q + 8 > len(seg):
            continue
        zero_u32, gain = struct.unpack_from(">If", seg, q)
        if zero_u32 == 0 and math.isfinite(gain) and 0.0 <= gain < 16.0:
            return cand, round(gain, 4)
    return None, None


def _resolve_event_clip(
    event_offset: int,
    limit: int,
    display_name: str | None,
    clips: tuple[CprPoolClip, ...],
    prev_clip: CprPoolClip | None,
) -> CprPoolClip | None:
    for clip in clips:
        if event_offset < clip.offset < limit:
            return clip
    if display_name:
        for clip in clips:
            if clip.name == display_name:
                return clip
    return prev_clip


def parse_track_events(
    data: bytes,
    track_start: int,
    track_end: int,
    classref: bytes | None,
    clips: tuple[CprPoolClip, ...],
    bpm: float | None,
    sample_rate: int,
) -> tuple[CprAudioEvent, ...]:
    window = data[track_start:track_end]
    raw_offsets: list[int] = [track_start + m.end() - 4 for m in re.finditer(re.escape(INLINE_EVENT_DEF), window)]
    if classref is not None:
        raw_offsets.extend(track_start + m.start() for m in re.finditer(re.escape(classref), window))

    parsed: list[tuple[int, float, float, float]] = []
    for off in sorted(set(raw_offsets)):
        if off + 34 > len(data):
            continue
        z0 = struct.unpack_from(">H", data, off + 8)[0]
        pos, ln, so = struct.unpack_from(">ddd", data, off + 10)
        if z0 != 0 or not (math.isfinite(pos) and math.isfinite(ln) and math.isfinite(so)):
            continue
        if not (
            0.0 <= pos < _MAX_EVENT_POS_TICKS and 0.0 <= ln < _MAX_EVENT_SAMPLES and 0.0 <= so < _MAX_EVENT_SAMPLES
        ):
            continue
        parsed.append((off, pos, ln, so))

    events: list[CprAudioEvent] = []
    prev_clip: CprPoolClip | None = None
    sr = float(sample_rate)
    for idx, (off, pos, ln, so) in enumerate(parsed):
        lim = parsed[idx + 1][0] if idx + 1 < len(parsed) else track_end
        tail_lim = min(lim, off + _MAX_EVENT_TAIL_SCAN)
        display, gain_lin = _extract_event_tail(data[off + 34 : tail_lim])
        clip = _resolve_event_clip(off, lim, display, clips, prev_clip)
        prev_clip = clip
        span = data[off:tail_lim]
        raw_gain_db = linear_gain_to_db(gain_lin) if gain_lin is not None else None
        gain_db = round(raw_gain_db, 3) if raw_gain_db is not None else None
        pos_sec = round(ticks_to_seconds(pos, bpm), 4) if bpm is not None and bpm > 0.0 else None
        events.append(
            CprAudioEvent(
                clip_name=display,
                source_file=clip.filename if clip is not None else None,
                pool_clip_id=clip.clip_id if clip is not None else None,
                position_ticks=pos,
                position_sec=pos_sec,
                length_samples=ln,
                length_sec=round(ln / sr, 4),
                source_offset_samples=so,
                source_offset_sec=round(so / sr, 4),
                gain_linear=gain_lin,
                gain_db=gain_db,
                has_fade_in=b"MFadeIn" in span,
                has_fade_out=b"MFadeOut" in span,
                offset=off,
            )
        )
    return tuple(events)


def extract_arrangement(
    data: bytes,
    *,
    bpm: float | None = None,
    sample_rate: int = 44100,
) -> tuple[tuple[CprTrack, ...], tuple[CprPoolClip, ...], float | None]:
    """Extract arrangement audio tracks, pool clips, and detected BPM from *data*."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise CprValidationError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    if bpm is not None and (
        isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(float(bpm)) or float(bpm) <= 0.0
    ):
        raise CprValidationError(f"bpm must be finite and positive, got {bpm!r}")
    resolved_bpm = float(bpm) if bpm is not None else detect_bpm(data)
    clips = find_pool_clips(data)
    classref = detect_event_classref(data)
    track_nodes = find_track_nodes(data)

    tracks: list[CprTrack] = []
    for idx, (offset, name, declared) in enumerate(track_nodes):
        end = track_nodes[idx + 1][0] if idx + 1 < len(track_nodes) else len(data)
        events = parse_track_events(data, offset, end, classref, clips, resolved_bpm, sample_rate)
        tracks.append(
            CprTrack(
                index=idx,
                name=name,
                declared_event_count=declared,
                events=events,
                offset=offset,
            )
        )
    return tuple(tracks), clips, resolved_bpm
