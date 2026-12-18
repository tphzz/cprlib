"""Steinberg 64-bit ``ARCH`` framing primitives and offset-relocating splicer for ``cprlib`` (L2W)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
import struct

from .._core.archive_codec import build_archive_class_table, read_archive_object_header
from .._core.codec import BinaryReader, encode_ascii_name, encode_bom_string
from .._core.models import CprCorruptFileError, CprNotFoundError, CprValidationError

_CLASS_CHAIN_BASE: int = 0xFFFFFFFFFFFFFFFE
_CLASS_CHAIN_LEAF: int = 0xFFFFFFFFFFFFFFFF
_CLASSREF_BIT: int = 1 << 63
_MIN_OBJ_REF_OFFSET: int = 0x50
_CLASSREF_PREFIX: bytes = b"\x80\x00\x00\x00"
_BACKREF_PREFIX: bytes = b"\x00\x00\x00\x00"
_NONZERO_RE = re.compile(rb"[^\x00]")


@dataclass(frozen=True)
class ArchObjectSpan:
    """Span and canonical instance back-reference coordinate for one ``ARCH`` object."""

    class_name: str
    class_version: int
    header_offset: int
    payload_offset: int
    end_offset: int

    @property
    def obj_ref(self) -> int:
        """Canonical Steinberg 64-bit instance back-ref offset (``payload_offset - 8``)."""
        return self.payload_offset - 8


@dataclass(frozen=True)
class ArchRelocationOp:
    """Validated splice operation inside an ``Arrangement1`` ``ARCH`` payload."""

    start: int
    end: int
    replacement: bytes
    target_container_ref: int | None = None
    child_count_offset: int | None = None
    child_count_delta: int = 0
    extra_track_map_entries: tuple[tuple[int, int], ...] = ()
    class_remaps: tuple[tuple[int, int], ...] = ()
    ref_remaps: tuple[tuple[int, int], ...] = ()


def encode_arch_bom(text: str) -> bytes:
    """Encode a Steinberg length-prefixed UTF-8 BOM string (``u32(0)`` for empty)."""
    if not text:
        return struct.pack(">I", 0)
    return encode_bom_string(text)


def encode_arch_inline_chain(classes: Sequence[tuple[str, int]], payload: bytes) -> bytes:
    """Encode an inline ``ARCH`` class chain ``[(base, ver), ..., (leaf, ver)]`` + ``u64`` size + *payload*."""
    if not classes:
        raise CprValidationError("Inline ARCH class chain must contain at least one (class_name, version) pair")
    parts: list[bytes] = []
    last = len(classes) - 1
    for idx, (cname, ver) in enumerate(classes):
        marker = _CLASS_CHAIN_LEAF if idx == last else _CLASS_CHAIN_BASE
        parts.append(struct.pack(">Q", marker))
        parts.append(encode_ascii_name(cname))
        parts.append(struct.pack(">H", ver))
    parts.append(struct.pack(">Q", len(payload)))
    parts.append(payload)
    return b"".join(parts)


def encode_arch_classref(class_offset: int, payload: bytes) -> bytes:
    """Encode a 64-bit ``0x80...`` classref header + ``u64`` payload size + *payload*."""
    if class_offset < 0 or class_offset >= _CLASSREF_BIT:
        raise CprValidationError(f"Invalid ARCH class_offset: {class_offset!r}")
    return struct.pack(">QQ", _CLASSREF_BIT | class_offset, len(payload)) + payload


def collect_archive_objects(
    arr: bytes,
) -> tuple[dict[int, tuple[str, int]], dict[int, ArchObjectSpan]]:
    """Index all inline class definitions and ``ARCH`` objects (by canonical ``obj_ref``) in *arr*."""
    class_table = build_archive_class_table(arr)
    objs: dict[int, ArchObjectSpan] = {}
    total = len(arr)

    for off in sorted(class_table):
        oh = read_archive_object_header(arr, off, class_table)
        if oh is not None and oh.end_offset <= total and oh.payload_offset >= 8:
            span = ArchObjectSpan(oh.class_name, oh.class_version, oh.header_offset, oh.payload_offset, oh.end_offset)
            # Keep the earliest header_offset in multi-class inline chains (e.g. GDocument->CmObject->PArrangement)
            objs.setdefault(span.obj_ref, span)

    skip_inline = _collect_classref_skip_intervals(objs)
    ct_targets = set(class_table.keys())
    pos = 0
    limit = total - 16
    iv_idx = 0
    n_iv = len(skip_inline)
    lane_tail_s, lane_tail_e = total, total
    while pos <= limit:
        if lane_tail_s <= pos < lane_tail_e:
            pos = lane_tail_e
            continue
        pos, seg_limit, iv_idx = _next_unskipped_window(pos, limit, skip_inline, iv_idx, width=16)
        if pos > limit:
            break
        hit = arr.find(_CLASSREF_PREFIX, pos, seg_limit + 4)
        if hit < 0:
            if iv_idx < n_iv:
                pos = skip_inline[iv_idx][1]
                iv_idx += 1
                continue
            break
        if lane_tail_s <= hit < lane_tail_e:
            pos = lane_tail_e
            continue
        pos = hit
        target = struct.unpack_from(">Q", arr, pos)[0] & 0x7FFFFFFFFFFFFFFF
        if target in ct_targets and target < pos:
            oh = read_archive_object_header(arr, pos, class_table)
            if oh is not None and oh.end_offset <= total and oh.payload_offset >= 8:
                span = ArchObjectSpan(
                    oh.class_name, oh.class_version, oh.header_offset, oh.payload_offset, oh.end_offset
                )
                objs[span.obj_ref] = span
                if oh.class_name in _OPAQUE_RECORD_CLASSES or oh.class_name in _SCALAR_CLASSREF_SKIP_CLASSES:
                    pos = oh.end_offset
                    continue
                if oh.class_name in ("VolumeCurveEvent", "MParamEvent"):
                    pos = min(oh.payload_offset + 18, oh.end_offset)
                    continue
                if oh.class_name == "MAudioEvent":
                    pos = min(oh.payload_offset + 26, oh.end_offset)
                    continue
                if oh.class_name == "MAutomationTrackEvent":
                    if oh.end_offset - oh.payload_offset >= 56:
                        lane_tail_s, lane_tail_e = oh.end_offset - 30, oh.end_offset
                    pos = min(oh.payload_offset + 26, oh.end_offset)
                    continue
                pos += 16
                continue
        pos += 1
    return class_table, objs


def locate_tempo_and_sig_refs(arr: bytes, class_table: dict[int, tuple[str, int]]) -> tuple[int, int]:
    """Return canonical ``(tempo_obj_ref, sig_obj_ref)`` inside an ``Arrangement1`` payload."""
    tempo_ref: int | None = None
    sig_ref: int | None = None
    for off, (cname, _ver) in sorted(class_table.items()):
        if cname == "MTempoTrackEvent" and tempo_ref is None:
            oh = read_archive_object_header(arr, off, class_table)
            if oh is not None:
                tempo_ref = oh.payload_offset - 8
        elif cname == "MSignatureTrackEvent" and sig_ref is None:
            oh = read_archive_object_header(arr, off, class_table)
            if oh is not None:
                sig_ref = oh.payload_offset - 8
    if tempo_ref is None or sig_ref is None:
        raise CprNotFoundError("Arrangement1 is missing MTempoTrackEvent or MSignatureTrackEvent")
    return tempo_ref, sig_ref


def locate_mtracklist_child_count_offset(arr: bytes, tl_payload_offset: int, tl_end_offset: int) -> int:
    """Structurally locate the ``u32`` child-count field inside an ``MTrackList`` payload."""
    reader = BinaryReader(arr, tl_payload_offset, tl_end_offset)
    reader.read_bom_string()
    # MTrackList fixed header after BOM name: u32(1) + f64(1.0) + u16(0) + u32(child_count)
    count_off = reader.pos + 14
    if count_off + 4 > tl_end_offset:
        raise CprCorruptFileError(f"Truncated MTrackList header at offset 0x{tl_payload_offset:x}")
    return count_off


def locate_track_id_map(
    arr: bytes,
    class_table: dict[int, tuple[str, int]],
) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    """Locate ``MRoot``'s Track-ID-to-Offset map immediately following ``MAutoFadeSetting``."""
    af_off = next((off for off, (cname, _ver) in sorted(class_table.items()) if cname == "MAutoFadeSetting"), None)
    if af_off is None:
        raise CprNotFoundError("Arrangement1 is missing MAutoFadeSetting before Track-ID map")
    af_hdr = read_archive_object_header(arr, af_off, class_table)
    if af_hdr is None or af_hdr.end_offset + 10 > len(arr):
        raise CprCorruptFileError("Invalid MAutoFadeSetting object header")
    map_off = af_hdr.end_offset
    count = struct.unpack_from(">H", arr, map_off)[0]
    end_off = map_off + 2 + count * 10 + 8
    if end_off > len(arr):
        raise CprCorruptFileError(f"Track-ID map count {count} exceeds Arrangement1 bounds")
    entries = tuple(
        (
            int(struct.unpack_from(">H", arr, map_off + 2 + i * 10)[0]),
            int(struct.unpack_from(">Q", arr, map_off + 4 + i * 10)[0]),
        )
        for i in range(count)
    )
    return map_off, end_off, entries


def _find_enclosing_size_offsets(
    objs: dict[int, ArchObjectSpan],
    start: int,
    end: int,
    target_container_ref: int | None,
) -> list[int]:
    enclosing: list[int] = []
    target_span = objs.get(target_container_ref) if target_container_ref is not None else None
    if target_container_ref is not None:
        if target_span is None:
            raise CprValidationError(f"Unknown target_container_ref 0x{target_container_ref:x}")
        if not (target_span.payload_offset <= start <= target_span.end_offset and end <= target_span.end_offset):
            raise CprValidationError(
                f"target_container_ref 0x{target_container_ref:x} ({target_span.class_name}) "
                f"does not enclose splice range [{start}, {end}]"
            )
    for ref_off, span in objs.items():
        if start == end:
            strictly_contains = span.payload_offset <= start < span.end_offset
            is_target_or_ancestor = (
                target_span is not None
                and span.payload_offset <= target_span.header_offset
                and target_span.end_offset <= span.end_offset
            ) or (target_container_ref is not None and ref_off == target_container_ref)
            if strictly_contains or is_target_or_ancestor:
                enclosing.append(ref_off)
        elif span.payload_offset <= start and end <= span.end_offset:
            enclosing.append(ref_off)
    return enclosing


_OPAQUE_RECORD_CLASSES: frozenset[str] = frozenset(
    {
        "FAttributes",
        "MAudioTrack",
        "PMarkerAttributeSettings",
        "ChordPadsModelCubaseWrapper",
        "ElastiquePreset",
        "PTrackIconData",
        "UColorSet",
        "PArrangeSetup",
    }
)

_NON_REF_LEAF_CLASSES: frozenset[str] = frozenset(
    {
        "AudioFile",
        "AClusterSegment",
        "PGridDefinition",
        "PAudioWarpScale",
        "MHitPointEvent",
        "FNPath",
        "MLinearInterpolator",
        "MTrack",
        "MAutomationTrack",
        "MAutoFadeSetting",
        "PersistentSoundProfiles",
        "ProjectLyricsSettings",
        "MTempoTrackEvent",
        "MSignatureTrackEvent",
        "VolumeCurveDataNode",
        "VolumeCurveEvent",
        "MParamEventCurveRationalBezier",
        "GTree",
        "GTreeEntry",
        "CmString",
    }
)


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _next_unskipped_window(
    pos: int,
    limit: int,
    intervals: Sequence[tuple[int, int]],
    iv_idx: int,
    width: int = 1,
) -> tuple[int, int, int]:
    """Advance *pos* past skipped *intervals* and ensure a *width*-byte match fits before the next interval."""
    n_iv = len(intervals)
    while True:
        while iv_idx < n_iv and intervals[iv_idx][1] <= pos:
            iv_idx += 1
        if iv_idx < n_iv and intervals[iv_idx][0] <= pos:
            pos = intervals[iv_idx][1]
            iv_idx += 1
            continue
        seg_limit = min(limit, intervals[iv_idx][0] - width) if iv_idx < n_iv else limit
        if pos > seg_limit and iv_idx < n_iv:
            pos = intervals[iv_idx][1]
            iv_idx += 1
            continue
        return pos, seg_limit, iv_idx


_SCALAR_CLASSREF_SKIP_CLASSES: frozenset[str] = frozenset(
    {
        "MParamEventCurveRationalBezier",
        "MLinearInterpolator",
        "AudioFile",
        "FNPath",
    }
)


def _collect_classref_skip_intervals(objs: dict[int, ArchObjectSpan]) -> list[tuple[int, int]]:
    raw: list[tuple[int, int]] = []
    for span in objs.values():
        if span.end_offset <= span.payload_offset:
            continue
        if span.class_name in _OPAQUE_RECORD_CLASSES or span.class_name in _SCALAR_CLASSREF_SKIP_CLASSES:
            raw.append((span.payload_offset, span.end_offset))
        elif span.class_name in ("VolumeCurveEvent", "MParamEvent"):
            raw.append((span.payload_offset, min(span.payload_offset + 18, span.end_offset)))
        elif span.class_name == "MAudioEvent":
            raw.append((span.payload_offset, min(span.payload_offset + 26, span.end_offset)))
        elif span.class_name == "MAutomationTrackEvent":
            raw.append((span.payload_offset, min(span.payload_offset + 26, span.end_offset)))
            if span.end_offset - span.payload_offset >= 56:
                raw.append((span.end_offset - 30, span.end_offset))
    return _merge_intervals(raw)


def _collect_opaque_intervals(objs: dict[int, ArchObjectSpan]) -> list[tuple[int, int]]:
    raw = [
        (span.payload_offset, span.end_offset)
        for span in objs.values()
        if span.class_name in _OPAQUE_RECORD_CLASSES and span.end_offset > span.payload_offset
    ]
    return _merge_intervals(raw)


def _collect_backref_skip_intervals(
    objs: dict[int, ArchObjectSpan],
    opaque: Sequence[tuple[int, int]],
    map_range: tuple[int, int],
) -> list[tuple[int, int]]:
    raw: list[tuple[int, int]] = list(opaque)
    if map_range[0] < map_range[1]:
        raw.append(map_range)
    for span in objs.values():
        if span.header_offset < span.payload_offset:
            raw.append((span.header_offset, span.payload_offset))
        if span.end_offset <= span.payload_offset:
            continue
        if span.class_name in _NON_REF_LEAF_CLASSES:
            raw.append((span.payload_offset, span.end_offset))
        elif span.class_name == "MAudioEvent" and span.end_offset - span.payload_offset >= 26:
            raw.append((span.payload_offset, span.payload_offset + 26))
        elif span.class_name == "MParamEvent" and span.end_offset - span.payload_offset >= 18:
            raw.append((span.payload_offset, span.payload_offset + 18))
        elif span.class_name == "MAutomationTrackEvent" and span.end_offset - span.payload_offset >= 26:
            raw.append((span.payload_offset, span.payload_offset + 26))
            if span.end_offset - span.payload_offset >= 56:
                raw.append((span.end_offset - 30, span.end_offset))
    return _merge_intervals(raw)


def _bom_pair_ref_offsets(arr: bytes, span: ArchObjectSpan) -> tuple[int, ...]:
    """Return ``(tempo_ref_off, sig_ref_off)`` after a leading BOM string + 4-byte flags."""
    try:
        reader = BinaryReader(arr, span.payload_offset, span.end_offset)
        reader.read_bom_string()
    except CprCorruptFileError:
        return ()
    off = reader.pos + 4
    if off + 16 <= span.end_offset:
        return (off, off + 8)
    return ()


def _structural_ref_offsets_for_span(
    arr: bytes,
    span: ArchObjectSpan,
    class_table: dict[int, tuple[str, int]],
) -> tuple[int, ...]:
    plen = span.end_offset - span.payload_offset
    cname = span.class_name
    if cname in ("GTreeEntry", "AudioCluster", "AClusterSegment") and plen >= 8:
        return (span.payload_offset,)
    if cname == "AudioFile" and plen >= 26:
        return (span.payload_offset + 18,)
    if cname == "MAudioEvent" and plen >= 34:
        return (span.payload_offset + 26,)
    if cname == "VolumeCurveDataNode" and plen >= 24:
        return (span.payload_offset + 8, span.payload_offset + 16)
    if cname in ("MListNode", "MAutoListNode", "PAudioClip"):
        return _bom_pair_ref_offsets(arr, span)
    if cname == "MAutomationNode":
        refs = list(_bom_pair_ref_offsets(arr, span))
        if plen >= 10 and arr[span.end_offset - 10 : span.end_offset - 6] == _BACKREF_PREFIX:
            refs.append(span.end_offset - 10)
        return tuple(refs)
    if cname == "MAutomationTrackEvent" and plen >= 38:
        al = read_archive_object_header(arr, span.payload_offset + 26, class_table, limit=span.end_offset)
        if al is not None and al.class_name == "MAutoListNode" and al.end_offset + 12 <= span.end_offset:
            if arr[al.end_offset + 4 : al.end_offset + 8] == _BACKREF_PREFIX:
                return (al.end_offset + 4,)
        return ()
    if cname == "MFolderTrack" and plen >= 14:
        hits: list[int] = []
        pos = span.payload_offset
        while True:
            idx = arr.find(b"tGgF\x00\x12", pos, span.end_offset)
            if idx < 0 or idx + 14 > span.end_offset:
                break
            hits.append(idx + 6)
            pos = idx + 14
        return tuple(hits)
    return ()


def _collect_structural_backrefs(
    arr: bytes,
    class_table: dict[int, tuple[str, int]],
    objs: dict[int, ArchObjectSpan],
    start: int,
    end: int,
    ref_remaps: dict[int, int],
) -> tuple[dict[int, tuple[int, bool]], tuple[int, int]]:
    """Collect exact known back-ref positions (Track-ID map, Pool, AudioCluster/File/Segment, events, nodes)."""
    exact: dict[int, tuple[int, bool]] = {}
    obj_refs = set(objs.keys())
    map_range = (len(arr), len(arr))

    try:
        map_off, map_end, entries = locate_track_id_map(arr, class_table)
        map_range = (map_off, map_end)
        for idx, (_tid, ref) in enumerate(entries):
            pos = map_off + 4 + idx * 10
            if pos >= end and ref in obj_refs:
                if start <= ref < end:
                    if ref in ref_remaps:
                        exact[pos] = (ref_remaps[ref], True)
                    else:
                        raise CprCorruptFileError(f"Splice deletes tracked object at 0x{ref:x} referenced in Track-ID map")
                elif ref >= end:
                    exact[pos] = (ref, False)
    except CprNotFoundError:
        pass

    for span in objs.values():
        if span.end_offset <= end:
            continue
        for pos in _structural_ref_offsets_for_span(arr, span, class_table):
            if pos >= end and pos + 8 <= len(arr):
                val = struct.unpack_from(">Q", arr, pos)[0]
                if val in obj_refs and val < pos:
                    if start <= val < end:
                        if val in ref_remaps:
                            exact[pos] = (ref_remaps[val], True)
                        else:
                            raise CprCorruptFileError(
                                f"Splice deletes {objs[val].class_name!r} at 0x{val:x} referenced by {span.class_name!r}"
                            )
                    elif val >= end:
                        exact[pos] = (val, False)
    return exact, map_range


def _collect_classref_sites(
    arr: bytes,
    class_table: dict[int, tuple[str, int]],
    opaque: Sequence[tuple[int, int]],
    start: int,
    end: int,
    remap_map: dict[int, int],
) -> list[tuple[int, int, bool]]:
    ct_set = set(class_table.keys())
    sites: list[tuple[int, int, bool]] = []
    skip_iv = _merge_intervals([*opaque, (start, end)]) if start < end else list(opaque)
    n_iv = len(skip_iv)
    iv_idx = 0
    pos = 0
    limit = len(arr) - 16
    while pos <= limit:
        pos, seg_limit, iv_idx = _next_unskipped_window(pos, limit, skip_iv, iv_idx, width=16)
        if pos > limit:
            break
        hit = arr.find(_CLASSREF_PREFIX, pos, seg_limit + 4)
        if hit < 0:
            if iv_idx < n_iv:
                pos = skip_iv[iv_idx][1]
                iv_idx += 1
                continue
            break
        pos = hit
        target = struct.unpack_from(">Q", arr, pos)[0] & 0x7FFFFFFFFFFFFFFF
        if target in ct_set and target < pos:
            oh = read_archive_object_header(arr, pos, class_table)
            if oh is not None and oh.end_offset <= len(arr):
                if start <= target < end:
                    if target in remap_map:
                        sites.append((pos, remap_map[target], True))
                    else:
                        raise CprCorruptFileError(
                            f"Splice deletes class {class_table[target][0]!r} at 0x{target:x} referenced from 0x{pos:x}"
                        )
                elif target >= end:
                    sites.append((pos, target, False))
                pos += 16
                continue
        pos += 1
    return sites


def _is_shifted_zero_backref(arr: bytes, pos: int, obj_refs: set[int]) -> bool:
    """Return True when a real multi-byte ``u64`` back-ref starts 1..3 bytes ahead of *pos*."""
    arr_len = len(arr)
    for shift in (1, 2, 3):
        if pos + shift + 8 <= arr_len and arr[pos + shift : pos + shift + 4] == _BACKREF_PREFIX:
            vn = struct.unpack_from(">Q", arr, pos + shift)[0]
            if _MIN_OBJ_REF_OFFSET <= vn < pos + shift and vn in obj_refs:
                return True
    return False


def _collect_relocation_sites(
    arr: bytes,
    class_table: dict[int, tuple[str, int]],
    objs: dict[int, ArchObjectSpan],
    start: int,
    end: int,
    class_remaps: Sequence[tuple[int, int]] = (),
    ref_remaps: Sequence[tuple[int, int]] = (),
) -> tuple[list[tuple[int, int, bool]], list[tuple[int, int, bool]]]:
    opaque = _collect_opaque_intervals(objs)
    classref_skip = _collect_classref_skip_intervals(objs)
    classref_sites = _collect_classref_sites(arr, class_table, classref_skip, start, end, dict(class_remaps))
    ref_remap_map = dict(ref_remaps)
    exact_refs, map_range = _collect_structural_backrefs(arr, class_table, objs, start, end, ref_remap_map)
    skip_base = _collect_backref_skip_intervals(objs, opaque, map_range)
    skip_for_backrefs = _merge_intervals([*skip_base, *((p, p + 8) for p in exact_refs)])
    obj_refs = set(objs.keys())
    n_iv = len(skip_for_backrefs)
    iv_idx = 0
    pos = end
    limit8 = len(arr) - 8
    while pos <= limit8:
        pos, seg_limit, iv_idx = _next_unskipped_window(pos, limit8, skip_for_backrefs, iv_idx, width=8)
        if pos > limit8:
            break
        hit = arr.find(_BACKREF_PREFIX, pos, seg_limit + 4)
        if hit < 0:
            if iv_idx < n_iv:
                pos = skip_for_backrefs[iv_idx][1]
                iv_idx += 1
                continue
            break
        pos = hit
        val = struct.unpack_from(">Q", arr, pos)[0]
        if val == 0:
            m = _NONZERO_RE.search(arr, pos + 8, seg_limit + 8)
            if m is None:
                if iv_idx < n_iv:
                    pos = skip_for_backrefs[iv_idx][1]
                    iv_idx += 1
                    continue
                break
            pos = max(pos + 1, m.start() - 7)
            continue
        if _MIN_OBJ_REF_OFFSET <= val < pos and val in obj_refs and pos not in obj_refs:
            if _is_shifted_zero_backref(arr, pos, obj_refs):
                pos += 1
                continue
            if start <= val < end:
                if val in ref_remap_map:
                    exact_refs[pos] = (ref_remap_map[val], True)
                else:
                    raise CprCorruptFileError(
                        f"Splice deletes {objs[val].class_name!r} at 0x{val:x} referenced from 0x{pos:x}"
                    )
            elif val >= end:
                exact_refs[pos] = (val, False)
            pos += 8
            continue
        pos += 1
    return classref_sites, [(p, r, m) for p, (r, m) in sorted(exact_refs.items())]


def _prepare_track_map_append(
    arr: bytes,
    extra_entries: Sequence[tuple[int, int]],
) -> tuple[int, int, int, bytes]:
    for tid, ref in extra_entries:
        if isinstance(tid, bool) or not isinstance(tid, int) or not (0 <= tid <= 0xFFFF):
            raise CprValidationError(f"Track-ID map entry ID must be uint16, got {tid!r}")
        if isinstance(ref, bool) or not isinstance(ref, int) or not (0 <= ref <= 0xFFFFFFFFFFFFFFFF):
            raise CprValidationError(f"Track-ID map entry ref must be uint64, got {ref!r}")
    class_table = build_archive_class_table(arr)
    map_off, _map_end, entries = locate_track_id_map(arr, class_table)
    new_count = len(entries) + len(extra_entries)
    if new_count > 0xFFFF:
        raise CprValidationError(f"Track-ID map overflow ({new_count} entries)")
    ins_at = map_off + 2 + len(entries) * 10
    extra_bytes = b"".join(struct.pack(">HQ", tid, ref) for tid, ref in extra_entries)
    return map_off, new_count, ins_at, extra_bytes


def _validate_child_count_op(arr: bytes, op: ArchRelocationOp) -> None:
    if op.child_count_offset is None:
        return
    if isinstance(op.child_count_offset, bool) or not isinstance(op.child_count_offset, int):
        raise CprValidationError(f"child_count_offset must be an integer, got {op.child_count_offset!r}")
    if isinstance(op.child_count_delta, bool) or not isinstance(op.child_count_delta, int):
        raise CprValidationError(f"child_count_delta must be an integer, got {op.child_count_delta!r}")
    if not (0 <= op.child_count_offset <= len(arr) - 4):
        raise CprValidationError(f"child_count_offset 0x{op.child_count_offset:x} out of bounds")
    if op.start < op.child_count_offset + 4 and op.child_count_offset < op.end:
        raise CprValidationError(
            f"child_count_offset 0x{op.child_count_offset:x} overlaps deleted splice range [{op.start}, {op.end})"
        )


def splice_arrangement_bytes(arr: bytes, op: ArchRelocationOp) -> bytes:
    """Splice ``arr[op.start:op.end] = op.replacement`` and relocate all 64-bit ``ARCH`` references."""
    if op.start < 0 or op.end < op.start or op.end > len(arr):
        raise CprValidationError(f"Invalid splice range [{op.start}, {op.end}] for {len(arr)}-byte Arrangement1")
    _validate_child_count_op(arr, op)
    class_table, objs = collect_archive_objects(arr)
    pa = read_archive_object_header(arr, 0, class_table)
    if pa is None or pa.class_name != "PArrangement" or pa.end_offset != len(arr):
        raise CprCorruptFileError("Arrangement1 root PArrangement header is missing or truncated")

    delta = len(op.replacement) - (op.end - op.start)
    enclosing = _find_enclosing_size_offsets(objs, op.start, op.end, op.target_container_ref)
    classref_sites, backref_sites = _collect_relocation_sites(
        arr, class_table, objs, op.start, op.end, op.class_remaps, op.ref_remaps
    )

    out = bytearray(arr[: op.start] + op.replacement + arr[op.end :])

    def _map_pos(p: int) -> int:
        return p if p < op.start else p + delta

    for sz_off in enclosing:
        np = _map_pos(sz_off)
        old_sz = struct.unpack_from(">Q", out, np)[0]
        if old_sz + delta < 0:
            raise CprCorruptFileError(f"Negative ARCH payload size at 0x{np:x}")
        struct.pack_into(">Q", out, np, old_sz + delta)

    if op.child_count_offset is not None and op.child_count_delta != 0:
        cnt_off = _map_pos(op.child_count_offset)
        old_cnt = struct.unpack_from(">I", out, cnt_off)[0]
        new_cnt = old_cnt + op.child_count_delta
        if not (0 <= new_cnt <= 0xFFFFFFFF):
            raise CprValidationError(f"Child count out of uint32 range ({new_cnt}) at 0x{cnt_off:x}")
        struct.pack_into(">I", out, cnt_off, new_cnt)

    for old_p, old_t, is_remap in classref_sites:
        new_target = old_t if is_remap else (old_t + delta)
        struct.pack_into(">Q", out, _map_pos(old_p), _CLASSREF_BIT | new_target)
    for old_p, old_ref, is_remap in backref_sites:
        new_ref = old_ref if is_remap else (old_ref + delta)
        struct.pack_into(">Q", out, _map_pos(old_p), new_ref)

    result = bytes(out)
    if op.extra_track_map_entries:
        map_off, new_count, ins_at, extra_bytes = _prepare_track_map_append(result, op.extra_track_map_entries)
        spliced = bytearray(
            splice_arrangement_bytes(
                result,
                ArchRelocationOp(start=ins_at, end=ins_at, replacement=extra_bytes),
            )
        )
        struct.pack_into(">H", spliced, map_off, new_count)
        result = bytes(spliced)
    pa_after = read_archive_object_header(result, 0, build_archive_class_table(result))
    if pa_after is None or pa_after.end_offset != len(result):
        raise CprCorruptFileError("Relocated Arrangement1 failed root PArrangement length validation")
    return result


def locate_pool_audio_folder(
    arr: bytes,
    class_table: dict[int, tuple[str, int]],
) -> tuple[int, int, int, int, int]:
    """Locate ``PPool → GTree → Media → Audio`` insertion metadata.

    Returns ``(gte_class_off, audio_obj_ref, audio_count_off, insert_pos, media_flags_off)``.
    """
    ppool_off = next((o for o, (c, _) in sorted(class_table.items()) if c == "PPool"), None)
    if ppool_off is None:
        raise CprNotFoundError("Arrangement1 is missing PPool")
    ppool = read_archive_object_header(arr, ppool_off, class_table)
    if ppool is None:
        raise CprCorruptFileError("Invalid PPool object header")
    gtree = read_archive_object_header(arr, ppool.payload_offset, class_table, limit=ppool.end_offset)
    if gtree is None or gtree.class_name != "GTree":
        raise CprCorruptFileError("PPool is missing GTree child")
    media = read_archive_object_header(arr, gtree.payload_offset, class_table, limit=gtree.end_offset)
    if media is None or media.class_name != "GTreeEntry" or media.payload_size < 14:
        raise CprCorruptFileError("GTree is missing root Media GTreeEntry")
    gte_class_off = next(
        (o for o, (c, _) in sorted(class_table.items()) if c == "GTreeEntry" and o <= media.header_offset),
        media.header_offset,
    )
    media_flags_off = media.payload_offset + 8
    cur = media.payload_offset + 14
    media_children = struct.unpack_from(">I", arr, media.payload_offset + 10)[0]
    for _ in range(media_children):
        child = read_archive_object_header(arr, cur, class_table, limit=media.end_offset)
        if child is None or child.class_name != "GTreeEntry" or child.payload_size < 14:
            raise CprCorruptFileError(f"Invalid GTreeEntry child at 0x{cur:x}")
        cnt_off = child.payload_offset + 10
        child_cnt = struct.unpack_from(">I", arr, cnt_off)[0]
        sub_cur = child.payload_offset + 14
        for _ in range(child_cnt):
            sub = read_archive_object_header(arr, sub_cur, class_table, limit=child.end_offset)
            if sub is None:
                raise CprCorruptFileError(f"Invalid Pool item GTreeEntry at 0x{sub_cur:x}")
            sub_cur = sub.end_offset
        folder_name = BinaryReader(arr, sub_cur, child.end_offset).read_bom_string()
        if folder_name == "Audio":
            return gte_class_off, child.payload_offset - 8, cnt_off, sub_cur, media_flags_off
        cur = child.end_offset
    raise CprNotFoundError("PPool GTree does not contain an 'Audio' folder entry")


def insert_pool_clip_entries(arr: bytes, entries: Sequence[tuple[str, int]]) -> bytes:
    """Insert ``(clip_name, clip_ref)`` entries into ``PPool → GTree → Media → Audio`` with full relocation."""
    if not entries:
        return arr
    class_table = build_archive_class_table(arr)
    gte_class_off, audio_ref, count_off, insert_pos, media_flags_off = locate_pool_audio_folder(arr, class_table)
    # Build new GTreeEntry v3 items (each references clip_ref BEFORE PPool, so clip_ref < insert_pos stays unchanged!)
    encoded = b"".join(
        encode_arch_classref(
            gte_class_off,
            struct.pack(">QHI", clip_ref, 0x0263, 0) + encode_arch_bom(clip_name) + struct.pack(">I", 0),
        )
        for clip_name, clip_ref in entries
    )
    relocated = splice_arrangement_bytes(
        arr,
        ArchRelocationOp(
            start=insert_pos,
            end=insert_pos,
            replacement=encoded,
            target_container_ref=audio_ref,
            child_count_offset=count_off,
            child_count_delta=len(entries),
        ),
    )
    # Mark Media root GTreeEntry flags as non-empty (0x0270)
    out = bytearray(relocated)
    struct.pack_into(">H", out, media_flags_off, 0x0270)
    return bytes(out)


@dataclass(frozen=True)
class ArchRefIndex:
    """All surviving ``0x80...`` class-ref and ``u64`` object back-ref sites outside excluded ranges."""

    classref_sites: tuple[tuple[int, int], ...]
    backref_sites: tuple[tuple[int, int], ...]
    track_id_map: tuple[int, int, tuple[tuple[int, int], ...]] | None


def _scan_unskipped_classrefs(
    arr: bytes,
    class_table: dict[int, tuple[str, int]],
    skip_iv: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    ct_set = set(class_table.keys())
    sites: list[tuple[int, int]] = []
    n_iv = len(skip_iv)
    iv_idx = 0
    pos = 0
    limit = len(arr) - 16
    while pos <= limit:
        pos, seg_limit, iv_idx = _next_unskipped_window(pos, limit, skip_iv, iv_idx, width=16)
        if pos > limit:
            break
        hit = arr.find(_CLASSREF_PREFIX, pos, seg_limit + 4)
        if hit < 0:
            if iv_idx < n_iv:
                pos = skip_iv[iv_idx][1]
                iv_idx += 1
                continue
            break
        pos = hit
        target = struct.unpack_from(">Q", arr, pos)[0] & 0x7FFFFFFFFFFFFFFF
        if target in ct_set and target < pos:
            oh = read_archive_object_header(arr, pos, class_table)
            if oh is not None and oh.end_offset <= len(arr):
                sites.append((pos, target))
                pos += 16
                continue
        pos += 1
    return sites


def _scan_unskipped_backrefs(
    arr: bytes,
    obj_refs: set[int],
    skip_iv: Sequence[tuple[int, int]],
    exact_refs: dict[int, int],
) -> list[tuple[int, int]]:
    n_iv = len(skip_iv)
    iv_idx = 0
    pos = 0
    limit8 = len(arr) - 8
    while pos <= limit8:
        pos, seg_limit, iv_idx = _next_unskipped_window(pos, limit8, skip_iv, iv_idx, width=8)
        if pos > limit8:
            break
        hit = arr.find(_BACKREF_PREFIX, pos, seg_limit + 4)
        if hit < 0:
            if iv_idx < n_iv:
                pos = skip_iv[iv_idx][1]
                iv_idx += 1
                continue
            break
        pos = hit
        val = struct.unpack_from(">Q", arr, pos)[0]
        if val == 0:
            m = _NONZERO_RE.search(arr, pos + 8, seg_limit + 8)
            if m is None:
                if iv_idx < n_iv:
                    pos = skip_iv[iv_idx][1]
                    iv_idx += 1
                    continue
                break
            pos = max(pos + 1, m.start() - 7)
            continue
        if _MIN_OBJ_REF_OFFSET <= val < pos and val in obj_refs and pos not in obj_refs:
            if _is_shifted_zero_backref(arr, pos, obj_refs):
                pos += 1
                continue
            exact_refs[pos] = val
            pos += 8
            continue
        pos += 1
    return sorted(exact_refs.items())


def collect_all_archive_refs(
    arr: bytes,
    class_table: dict[int, tuple[str, int]],
    objs: dict[int, ArchObjectSpan],
    excluded_ranges: Sequence[tuple[int, int]] = (),
) -> ArchRefIndex:
    """Index every class-ref and object back-ref outside *excluded_ranges* (plus the Track-ID map)."""
    excl = _merge_intervals(list(excluded_ranges))
    classref_skip = _merge_intervals([*_collect_classref_skip_intervals(objs), *excl])
    classrefs = _scan_unskipped_classrefs(arr, class_table, classref_skip)

    tmap: tuple[int, int, tuple[tuple[int, int], ...]] | None = None
    map_range = (len(arr), len(arr))
    try:
        map_off, map_end, entries = locate_track_id_map(arr, class_table)
        tmap = (map_off, map_end, entries)
        map_range = (map_off, map_end)
    except CprNotFoundError:
        pass

    obj_refs = set(objs.keys())
    exact: dict[int, int] = {}
    for span in objs.values():
        if any(s <= span.header_offset and span.end_offset <= e for s, e in excl):
            continue
        for pos in _structural_ref_offsets_for_span(arr, span, class_table):
            if pos + 8 <= len(arr) and not any(s <= pos < e for s, e in excl):
                val = struct.unpack_from(">Q", arr, pos)[0]
                if val in obj_refs and val < pos:
                    exact[pos] = val

    opaque = _collect_opaque_intervals(objs)
    skip_base = _collect_backref_skip_intervals(objs, opaque, map_range)
    skip_br = _merge_intervals([*skip_base, *excl, *((p, p + 8) for p in exact)])
    backrefs = _scan_unskipped_backrefs(arr, obj_refs, skip_br, exact)
    return ArchRefIndex(classref_sites=tuple(classrefs), backref_sites=tuple(backrefs), track_id_map=tmap)
