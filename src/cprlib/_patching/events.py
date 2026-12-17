"""Safe audio event patchers (Clip Gain, Event Mute, and Event Volume Curves) for ``cprlib`` (L3)."""

from __future__ import annotations

from collections.abc import Sequence
import math
import struct

from .._core.archive_codec import build_archive_class_table, read_archive_object_header
from .._core.models import (
    CprCorruptFileError,
    CprHeaderInfo,
    CprNotFoundError,
    CprUnsupportedVersionError,
    CprValidationError,
    CprVolumeCurvePoint,
)
from .._core.units import db_to_linear_gain
from .._parsing.archive import ArchiveTrackSpan
from .._parsing.archive_events import ArchiveEventSpan, extract_archive_pool_and_events
from .._parsing.container import find_arch_section, verify_cpr_container
from .._writing.archive import (
    ArchRelocationOp,
    collect_archive_objects,
    encode_arch_inline_chain,
    splice_arrangement_bytes,
)
from .._writing.blueprints import build_volume_curve_points_bytes, resolve_class_context_before
from .document import replace_section_payload
from .tracks import load_verified_structure

_EVENT_MUTE_FLAG: int = 0x0002
_MIN_EVENT_GAIN_DB: float = -144.0
_MAX_EVENT_GAIN_DB: float = 48.0
_VERIFIED_AUDIO_EVENT_VERSION: int = 6

_PROMOTABLE_CURVE_CHAINS: dict[str, tuple[tuple[str, int], ...]] = {
    "VolumeCurveEvent": (("VolumeCurveEvent", 0),),
    "MParamEventCurveRationalBezier": (("MParamEventCurveBase", 0), ("MParamEventCurveRationalBezier", 0)),
}


def _resolve_indexed_track(
    spans: tuple[ArchiveTrackSpan, ...],
    track_name: str,
    track_index: int | None,
) -> tuple[int, ArchiveTrackSpan]:
    needle = track_name.strip().casefold()
    if track_index is not None:
        if not spans:
            raise CprNotFoundError(f"Track index {track_index} out of range (project contains no tracks)")
        if track_index >= len(spans):
            raise CprNotFoundError(f"Track index {track_index} out of range (0..{len(spans) - 1})")
        target = spans[track_index]
        if target.name.casefold() != needle:
            raise CprValidationError(f"Track at index {track_index} is named {target.name!r}, expected {track_name!r}")
        return track_index, target
    matches = [(idx, sp) for idx, sp in enumerate(spans) if sp.name.casefold() == needle]
    if not matches:
        raise CprNotFoundError(f"Track not found: {track_name!r}")
    if len(matches) > 1:
        raise CprValidationError(
            f"Ambiguous track name {track_name!r} ({len(matches)} matches); pass track_index to disambiguate"
        )
    return matches[0]


def _resolve_event_span(
    data: bytes,
    track_name: str,
    event_index: int,
    track_index: int | None,
    caller: str,
) -> tuple[CprHeaderInfo, ArchiveEventSpan]:
    if not isinstance(track_name, str) or not track_name.strip():
        raise CprValidationError(f"track_name must be a non-empty string, got {track_name!r}")
    if not isinstance(event_index, int) or isinstance(event_index, bool) or event_index < 0:
        raise CprValidationError(f"event_index must be a non-negative integer, got {event_index!r}")
    if track_index is not None and (
        not isinstance(track_index, int) or isinstance(track_index, bool) or track_index < 0
    ):
        raise CprValidationError(f"track_index must be a non-negative integer, got {track_index!r}")

    header, track_spans, _folders = load_verified_structure(data, caller)
    target_idx, target = _resolve_indexed_track(track_spans, track_name, track_index)
    if target.class_name != "MAudioTrackEvent":
        raise CprValidationError(f"Track {target.name!r} is not an audio track (class {target.class_name!r})")
    _evs, ev_spans_by_track, _clips = extract_archive_pool_and_events(
        data, header, track_spans, bpm=None, sample_rate=48000
    )
    ev_spans = ev_spans_by_track.get(target_idx, ())
    if not ev_spans:
        raise CprNotFoundError(f"Audio track {target.name!r} has no audio events")
    if event_index >= len(ev_spans):
        raise CprNotFoundError(
            f"Event index {event_index} out of range on track {target.name!r} (0..{len(ev_spans) - 1})"
        )
    ev_span = ev_spans[event_index]
    if ev_span.class_version != _VERIFIED_AUDIO_EVENT_VERSION:
        raise CprUnsupportedVersionError(
            f"{caller} only supports MAudioEvent v{_VERIFIED_AUDIO_EVENT_VERSION}, got v{ev_span.class_version}"
        )
    return header, ev_span


def patch_event_gain(
    data: bytes,
    track_name: str,
    event_index: int,
    gain_db: float,
    *,
    track_index: int | None = None,
) -> bytes:
    """Update an ``MAudioEvent`` v6 static Clip Gain (``Event Volume`` in dB) in-place (zero offset shifts)."""
    if isinstance(gain_db, bool) or not isinstance(gain_db, (int, float)):
        raise CprValidationError(f"gain_db must be a real number, got {gain_db!r}")
    fval = float(gain_db)
    if not math.isfinite(fval) or not (_MIN_EVENT_GAIN_DB <= fval <= _MAX_EVENT_GAIN_DB):
        raise CprValidationError(
            f"gain_db must be finite and within [{_MIN_EVENT_GAIN_DB}, {_MAX_EVENT_GAIN_DB}] dB, got {gain_db!r}"
        )
    _hdr, ev_span = _resolve_event_span(data, track_name, event_index, track_index, "patch_event_gain")
    off = ev_span.abs_gain_offset
    if off is None or not (ev_span.abs_payload_offset + 38 <= off <= ev_span.abs_end_offset - 4):
        raise CprCorruptFileError(f"Event {event_index} on track {track_name!r} has no writable linear gain field")
    if data[off - 4 : off] != b"\x00\x00\x00\x00":
        raise CprCorruptFileError(f"Invalid MAudioEvent gain framing at offset 0x{off:x} on track {track_name!r}")
    linear = db_to_linear_gain(fval)
    buf = bytearray(data)
    struct.pack_into(">f", buf, off, linear)
    result = bytes(buf)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


def patch_event_mute(
    data: bytes,
    track_name: str,
    event_index: int,
    muted: bool,
    *,
    track_index: int | None = None,
) -> bytes:
    """Toggle bit ``0x0002`` (Event Mute) in an ``MAudioEvent`` v6 header in-place (zero offset shifts)."""
    if not isinstance(muted, bool):
        raise CprValidationError(f"muted must be a bool, got {muted!r}")
    _hdr, ev_span = _resolve_event_span(data, track_name, event_index, track_index, "patch_event_mute")
    if ev_span.abs_payload_offset + 2 > ev_span.abs_end_offset:
        raise CprCorruptFileError(f"Event {event_index} on track {track_name!r} has truncated header flags")
    new_flags = (ev_span.flags | _EVENT_MUTE_FLAG) if muted else (ev_span.flags & ~_EVENT_MUTE_FLAG)
    buf = bytearray(data)
    struct.pack_into(">H", buf, ev_span.abs_payload_offset, new_flags)
    result = bytes(buf)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


def _promote_later_curve_classrefs(arr: bytes, del_end: int, to_promote: dict[int, str]) -> bytes:
    """Structurally promote the first later classref for each curve class disappearing from ``[del_start, del_end)``."""
    # Splice ONLY the 8-byte classref header so any inline classes inside first's payload shift automatically.
    for old_off in sorted(to_promote):
        chain = _PROMOTABLE_CURVE_CHAINS[to_promote[old_off]]
        _ct, objs = collect_archive_objects(arr)
        hits = sorted(
            (
                sp
                for sp in objs.values()
                if sp.header_offset >= del_end
                and arr[sp.header_offset] == 0x80
                and (struct.unpack_from(">Q", arr, sp.header_offset)[0] & 0x7FFFFFFFFFFFFFFF) == old_off
            ),
            key=lambda s: s.header_offset,
        )
        if not hits:
            continue
        first = hits[0]
        inline_hdr = encode_arch_inline_chain(chain, b"")[:-8]
        delta = len(inline_hdr) - 8
        arr = splice_arrangement_bytes(
            arr,
            ArchRelocationOp(start=first.header_offset, end=first.header_offset + 8, replacement=inline_hdr),
        )
        new_cls_off = first.header_offset
        if len(chain) == 2:
            new_cls_off += len(encode_arch_inline_chain((chain[0],), b"")) - 8
        if len(hits) > 1:
            patched = bytearray(arr)
            for later in hits[1:]:
                struct.pack_into(">Q", patched, later.header_offset + delta, 0x8000000000000000 | new_cls_off)
            arr = bytes(patched)
    return arr


def _demote_later_inline_curve_classes(
    arr: bytes,
    after_end: int,
    introduced: Sequence[tuple[str, int]],
) -> bytes:
    """Demote any later inline curve class headers into 8-byte classrefs targeting *introduced* earlier definitions."""
    for cname, target_cls_off in introduced:
        chain = _PROMOTABLE_CURVE_CHAINS[cname]
        base_len = (len(encode_arch_inline_chain((chain[0],), b"")) - 8) if len(chain) == 2 else 0
        while True:
            ct, objs = collect_archive_objects(arr)
            hit = next(
                (
                    sp
                    for sp in sorted(objs.values(), key=lambda s: s.header_offset)
                    if sp.class_name == cname and sp.header_offset >= after_end and arr[sp.header_offset] == 0xFF
                ),
                None,
            )
            if hit is None:
                break
            hdr_start, hdr_end = hit.header_offset, hit.payload_offset - 8
            old_cls_off = hdr_start + base_len
            if old_cls_off not in ct or ct[old_cls_off][0] != cname:
                break
            arr = splice_arrangement_bytes(
                arr,
                ArchRelocationOp(
                    start=hdr_start,
                    end=hdr_end,
                    replacement=struct.pack(">Q", 0x8000000000000000 | target_cls_off),
                    class_remaps=((old_cls_off, target_cls_off),),
                ),
            )
    return arr


def patch_event_volume_curve(
    data: bytes,
    track_name: str,
    event_index: int,
    points: Sequence[CprVolumeCurvePoint],
    *,
    track_index: int | None = None,
) -> bytes:
    """Replace an ``MAudioEvent`` v6 dynamic Event Volume Curve (``VolumeCurveDataNode``) with full ``ARCH`` relocation."""
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
        raise CprValidationError(f"points must be a sequence of CprVolumeCurvePoint, got {type(points).__name__}")
    header, ev_span = _resolve_event_span(data, track_name, event_index, track_index, "patch_event_volume_curve")
    if ev_span.abs_volume_curve_start is None or ev_span.abs_volume_curve_end is None:
        raise CprNotFoundError(f"Event {event_index} on track {track_name!r} has no VolumeCurveDataNode")
    arr_sec = find_arch_section(header, "Arrangement1")
    if arr_sec is None:
        raise CprNotFoundError("Project is missing Arrangement1 section")
    arr_idx = next(i for i, s in enumerate(header.sections) if s is arr_sec)
    arr = data[arr_sec.payload_offset : arr_sec.end_offset]

    vc_start = ev_span.abs_volume_curve_start - arr_sec.payload_offset
    ct = build_archive_class_table(arr)
    vc_oh = read_archive_object_header(arr, vc_start, ct)
    if vc_oh is None or vc_oh.class_name != "VolumeCurveDataNode" or vc_oh.payload_size < 28:
        raise CprCorruptFileError(f"Invalid VolumeCurveDataNode header at 0x{vc_start:x}")

    del_start, del_end = vc_oh.payload_offset + 24, vc_oh.end_offset
    ctx = resolve_class_context_before(arr, del_start)
    pts_bytes, new_ev_cls, new_bez_cls = build_volume_curve_points_bytes(
        points,
        del_start,
        volcurve_ev_class_off=ctx.volcurve_ev_class_off,
        volcurve_bezier_class_off=ctx.volcurve_bezier_class_off,
    )
    new_cls_by_name = {"VolumeCurveEvent": new_ev_cls, "MParamEventCurveRationalBezier": new_bez_cls}
    class_remaps: list[tuple[int, int]] = []
    to_promote: dict[int, str] = {}
    for off, (cname, _v) in ct.items():
        if del_start <= off < del_end and cname in _PROMOTABLE_CURVE_CHAINS:
            replacement_cls = new_cls_by_name[cname]
            if replacement_cls is not None:
                class_remaps.append((off, replacement_cls))
            else:
                to_promote[off] = cname
    if to_promote:
        arr = _promote_later_curve_classrefs(arr, del_end, to_promote)
    relocated = splice_arrangement_bytes(
        arr,
        ArchRelocationOp(
            start=del_start,
            end=del_end,
            replacement=pts_bytes,
            target_container_ref=vc_oh.payload_offset - 8,
            class_remaps=tuple(class_remaps),
        ),
    )
    introduced: list[tuple[str, int]] = []
    if ctx.volcurve_ev_class_off is None and new_ev_cls is not None:
        introduced.append(("VolumeCurveEvent", new_ev_cls))
    if ctx.volcurve_bezier_class_off is None and new_bez_cls is not None:
        introduced.append(("MParamEventCurveRationalBezier", new_bez_cls))
    if introduced:
        relocated = _demote_later_inline_curve_classes(relocated, del_start + len(pts_bytes), introduced)
    result = replace_section_payload(data, arr_idx, relocated)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result
