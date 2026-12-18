"""Steinberg 64-bit ``ARCH`` object-tree walker, folder/track hierarchy, and ``UColorSet`` parser (L2R)."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
import re
import struct

from .._core.archive_codec import (
    ArchiveObjectHeader,
    build_archive_class_table,
    read_archive_object_header,
)
from .._core.codec import BinaryReader, REC_TYPE_FLOAT64, REC_TYPE_INT64, REC_TYPE_STRING
from .._core.models import (
    CprAudioEvent,
    CprChannel,
    CprColorEntry,
    CprCorruptFileError,
    CprFolderNode,
    CprHeaderInfo,
    CprPoolClip,
    CprTrack,
)
from .._core.units import height_px_to_track_rows
from .arrangement import detect_event_classref, parse_track_events
from .container import find_arch_section

SYSTEM_FOLDER_NAMES: frozenset[str] = frozenset({"Input/Output", "VCA"})
_MAX_ARCHIVE_DEPTH: int = 32
_FRAMED_COLORSET_MARKER: bytes = b"\xff\xff\xff\xff\x00\x00\x00\x0aUColorSet\x00"


@dataclass(frozen=True)
class ArchiveFolderSpan:
    """Low-level folder node recorded while walking ``Arrangement1``'s ``MTrackList`` tree.

    ``abs_*_offset`` fields are file-absolute byte offsets; ``group_track_ref`` (when present)
    is an ``Arrangement1``-relative object reference (``payload_offset - 8``).
    """

    name: str
    folder_path: tuple[str, ...]
    is_system: bool
    has_group_link: bool
    abs_folder_payload_offset: int
    abs_folder_end_offset: int
    abs_list_payload_offset: int
    abs_list_end_offset: int
    selected: bool
    group_track_ref: int | None = None
    abs_header_offset: int | None = None
    parent_count_abs_offset: int | None = None
    height_px: int = 0
    height_abs_offset: int | None = None
    expanded: bool = True
    fixed_height_px: int | None = None


@dataclass(frozen=True)
class ArchiveTrackSpan:
    """Low-level byte span for one track entry inside ``Arrangement1``'s ``MTrackList`` tree."""

    name: str
    class_name: str
    folder_path: tuple[str, ...]
    is_system: bool
    abs_payload_offset: int
    abs_end_offset: int
    selected: bool
    color_index: int | None
    braf_value_abs_offset: int | None
    abs_header_offset: int | None = None
    parent_count_abs_offset: int | None = None
    height_px: int = 0
    height_abs_offset: int | None = None


@dataclass(frozen=True)
class _ParsedPropertyBag:
    color_index: int | None = None
    braf_value_abs_offset: int | None = None
    is_system_folder: bool = False
    has_group_link: bool = False
    group_track_ref: int | None = None
    end_offset: int | None = None
    expanded: bool = True
    fixed_height_px: int | None = None


def _parse_color_palette_at(data: bytes, marker_pos: int, end: int) -> tuple[CprColorEntry, ...]:
    if marker_pos + 20 > end:
        return ()
    cs_sz = int(struct.unpack_from(">Q", data, marker_pos + 12)[0])
    body_start = marker_pos + 20
    body_end = body_start + cs_sz
    if cs_sz == 0 or body_end > end:
        return ()
    reader = BinaryReader(data, body_start, body_end)
    try:
        _set_name = reader.read_bom_string()
        count = reader.u32()
        if count == 0 or count > 4096 or count * 8 > reader.remaining:
            return ()
        entries: list[CprColorEntry] = []
        for idx in range(count):
            cname = reader.read_bom_string()
            argb = reader.read_bytes(4)
            argb_hex = f"#{argb[0]:02x}{argb[1]:02x}{argb[2]:02x}{argb[3]:02x}"
            rgb_hex = f"#{argb[1]:02x}{argb[2]:02x}{argb[3]:02x}"
            entries.append(CprColorEntry(index=idx, name=cname, argb_hex=argb_hex, rgb_hex=rgb_hex))
        return tuple(entries)
    except CprCorruptFileError:
        return ()


def extract_color_palette(data: bytes, header: CprHeaderInfo | None = None) -> tuple[CprColorEntry, ...]:
    """Parse the project's ``UColorSet`` (``Event Colors``) palette table."""
    start, end = 0, len(data)
    if header is not None:
        arr = find_arch_section(header, "Arrangement1")
        if arr is not None:
            start, end = arr.payload_offset, arr.end_offset
    for m in re.finditer(re.escape(_FRAMED_COLORSET_MARKER), data[start:end]):
        parsed = _parse_color_palette_at(data, start + m.start() + 8, end)
        if parsed:
            return parsed
    for m in re.finditer(b"UColorSet\x00", data[start:end]):
        parsed = _parse_color_palette_at(data, start + m.start(), end)
        if parsed:
            return parsed
    return ()


def _parse_property_bag(
    buf: bytes,
    pos: int,
    end: int,
    class_table: dict[int, tuple[str, int]],
    base_abs: int,
) -> _ParsedPropertyBag:
    """Structurally walk a Steinberg track/folder property bag without raw substring scanning."""
    if pos + 4 > end:
        return _ParsedPropertyBag()
    prop_count = int(struct.unpack_from(">I", buf, pos)[0])
    if prop_count == 0:
        return _ParsedPropertyBag(end_offset=pos + 4)
    if prop_count > 64:
        return _ParsedPropertyBag()
    cur = pos + 4
    color_idx: int | None = None
    braf_abs: int | None = None
    is_sys = False
    has_grp = False
    grp_ref: int | None = None
    expanded = True
    fixed_h: int | None = None
    for _ in range(prop_count):
        if cur + 6 > end:
            return _ParsedPropertyBag(color_idx, braf_abs, is_sys, has_grp, grp_ref, None, expanded, fixed_h)
        tag = buf[cur : cur + 4]
        ptype = int(struct.unpack_from(">H", buf, cur + 4)[0])
        val_pos = cur + 6
        if ptype in (REC_TYPE_INT64, REC_TYPE_FLOAT64, 0x0012):
            if val_pos + 8 > end:
                return _ParsedPropertyBag(color_idx, braf_abs, is_sys, has_grp, grp_ref, None, expanded, fixed_h)
            if tag == b"braF" and ptype == REC_TYPE_INT64:
                color_idx = int(struct.unpack_from(">q", buf, val_pos)[0])
                braf_abs = base_abs + val_pos
            elif tag == b"FveD" and ptype == REC_TYPE_INT64:
                is_sys = True
            elif tag == b"dpxE" and ptype == REC_TYPE_INT64:
                expanded = bool(struct.unpack_from(">q", buf, val_pos)[0])
            elif tag == b"HxiF" and ptype == REC_TYPE_INT64:
                fixed_h = int(struct.unpack_from(">q", buf, val_pos)[0])
            elif tag == b"tGgF" and ptype == 0x0012:
                raw_ref = int(struct.unpack_from(">Q", buf, val_pos)[0])
                if raw_ref > 0:
                    has_grp = True
                    grp_ref = raw_ref
            cur = val_pos + 8
        elif ptype == REC_TYPE_STRING:
            try:
                rdr = BinaryReader(buf, val_pos, end)
                rdr.read_bom_string()
                cur = rdr.pos
            except CprCorruptFileError:
                return _ParsedPropertyBag(color_idx, braf_abs, is_sys, has_grp, grp_ref, None, expanded, fixed_h)
        elif ptype in (0x0022, 0x0092):
            obj_hdr = read_archive_object_header(buf, val_pos, class_table, limit=end)
            if obj_hdr is None:
                return _ParsedPropertyBag(color_idx, braf_abs, is_sys, has_grp, grp_ref, None, expanded, fixed_h)
            cur = obj_hdr.end_offset
        else:
            return _ParsedPropertyBag(color_idx, braf_abs, is_sys, has_grp, grp_ref, None, expanded, fixed_h)
    return _ParsedPropertyBag(color_idx, braf_abs, is_sys, has_grp, grp_ref, cur, expanded, fixed_h)


def _read_height_after_mtrack(
    buf: bytes,
    bag_end: int | None,
    pay_end: int,
    class_table: dict[int, tuple[str, int]],
    base_abs: int,
) -> tuple[int, int | None]:
    if bag_end is None or bag_end >= pay_end:
        return 0, None
    mt_hdr = read_archive_object_header(buf, bag_end, class_table, limit=pay_end)
    if mt_hdr is None or mt_hdr.end_offset + 4 > pay_end:
        return 0, None
    h = int(struct.unpack_from(">I", buf, mt_hdr.end_offset)[0])
    return h, base_abs + mt_hdr.end_offset


def _parse_track_node_meta(
    buf: bytes,
    pay_off: int,
    pay_end: int,
    class_table: dict[int, tuple[str, int]],
    base_abs: int,
) -> tuple[str | None, bool, int | None, int | None, int, int | None]:
    """Extract ``(track_name, selected, color_index, braf_abs, height_px, height_abs)`` structurally."""
    if pay_off + 26 > pay_end:
        return None, False, None, None, 0, None
    selected = bool(struct.unpack_from(">H", buf, pay_off)[0])
    node_hdr = read_archive_object_header(buf, pay_off + 26, class_table, limit=pay_end)
    if node_hdr is None:
        return None, selected, None, None, 0, None
    try:
        name = BinaryReader(buf, node_hdr.payload_offset, node_hdr.end_offset).read_bom_string().strip()
    except CprCorruptFileError:
        return None, selected, None, None, 0, None
    bag = _parse_property_bag(buf, node_hdr.end_offset, pay_end, class_table, base_abs)
    height_px, height_abs = _read_height_after_mtrack(buf, bag.end_offset, pay_end, class_table, base_abs)
    return name, selected, bag.color_index, bag.braf_value_abs_offset, height_px, height_abs


@dataclass
class _WalkContext:
    buf: bytes
    class_table: dict[int, tuple[str, int]]
    base_abs: int
    tracks: list[ArchiveTrackSpan]
    folders: list[ArchiveFolderSpan]


def _append_track_span(
    ctx: _WalkContext,
    chdr: ArchiveObjectHeader,
    next_path: tuple[str, ...],
    is_sys: bool,
    parent_count_abs: int,
) -> None:
    tname, selected, color_idx, braf_abs, height_px, height_abs = _parse_track_node_meta(
        ctx.buf, chdr.payload_offset, chdr.end_offset, ctx.class_table, ctx.base_abs
    )
    if tname is None:
        return
    ctx.tracks.append(
        ArchiveTrackSpan(
            name=tname,
            class_name=chdr.class_name,
            folder_path=next_path,
            is_system=is_sys,
            abs_payload_offset=ctx.base_abs + chdr.payload_offset,
            abs_end_offset=ctx.base_abs + chdr.end_offset,
            selected=selected,
            color_index=color_idx,
            braf_value_abs_offset=braf_abs,
            abs_header_offset=ctx.base_abs + chdr.header_offset,
            parent_count_abs_offset=parent_count_abs,
            height_px=height_px,
            height_abs_offset=height_abs,
        )
    )


def _walk_tracklist(
    ctx: _WalkContext,
    pos: int,
    parent_end: int,
    folder_path: tuple[str, ...],
    *,
    parent_is_system: bool = False,
    folder_hdr: ArchiveObjectHeader | None = None,
    parent_count_abs: int | None = None,
    depth: int = 0,
) -> None:
    if depth > _MAX_ARCHIVE_DEPTH:
        return
    hdr = read_archive_object_header(ctx.buf, pos, ctx.class_table, limit=parent_end)
    if hdr is None or hdr.class_name != "MTrackList":
        return
    reader = BinaryReader(ctx.buf, hdr.payload_offset, hdr.end_offset)
    try:
        list_name = reader.read_bom_string().strip()
        _u1, _f1, _u2, count = reader.u32(), reader.f64(), reader.u16(), reader.u32()
    except CprCorruptFileError:
        return
    this_count_abs = ctx.base_abs + reader.pos - 4

    is_sys = parent_is_system
    has_grp = False
    if folder_hdr is not None:
        bag = _parse_property_bag(ctx.buf, hdr.end_offset, folder_hdr.end_offset, ctx.class_table, ctx.base_abs)
        f_height_px, f_height_abs = _read_height_after_mtrack(
            ctx.buf, bag.end_offset, folder_hdr.end_offset, ctx.class_table, ctx.base_abs
        )
        has_grp = bag.has_group_link
        is_sys = is_sys or bag.is_system_folder or (depth == 1 and list_name in SYSTEM_FOLDER_NAMES)
        next_path = (*folder_path, list_name)
        ctx.folders.append(
            ArchiveFolderSpan(
                name=list_name,
                folder_path=next_path,
                is_system=is_sys,
                has_group_link=has_grp,
                abs_folder_payload_offset=ctx.base_abs + folder_hdr.payload_offset,
                abs_folder_end_offset=ctx.base_abs + folder_hdr.end_offset,
                abs_list_payload_offset=ctx.base_abs + hdr.payload_offset,
                abs_list_end_offset=ctx.base_abs + hdr.end_offset,
                selected=bool(struct.unpack_from(">H", ctx.buf, folder_hdr.payload_offset)[0]),
                group_track_ref=bag.group_track_ref,
                abs_header_offset=ctx.base_abs + folder_hdr.header_offset,
                parent_count_abs_offset=parent_count_abs,
                height_px=f_height_px,
                height_abs_offset=f_height_abs,
                expanded=bag.expanded,
                fixed_height_px=bag.fixed_height_px,
            )
        )
    else:
        next_path = folder_path

    cur = reader.pos
    for _ in range(min(count, 4096)):
        chdr = read_archive_object_header(ctx.buf, cur, ctx.class_table, limit=hdr.end_offset)
        if chdr is None:
            if cur + 8 <= hdr.end_offset:
                ref_val = int(struct.unpack_from(">Q", ctx.buf, cur)[0])
                if 0 <= ref_val < cur:
                    cur += 8
                    continue
            break
        if chdr.class_name == "MFolderTrack":
            if chdr.payload_offset + 26 <= chdr.end_offset:
                _walk_tracklist(
                    ctx, chdr.payload_offset + 26, chdr.end_offset, next_path,
                    parent_is_system=is_sys, folder_hdr=chdr,
                    parent_count_abs=this_count_abs, depth=depth + 1,
                )
        else:
            _append_track_span(ctx, chdr, next_path, is_sys, this_count_abs)
        cur = chdr.end_offset


def scan_arrangement_structure(
    arr_bytes: bytes,
    *,
    base_offset: int = 0,
    class_table: dict[int, tuple[str, int]] | None = None,
) -> tuple[tuple[ArchiveTrackSpan, ...], tuple[ArchiveFolderSpan, ...]]:
    """Walk an ``Arrangement1`` payload (``PArrangement`` -> ``MRoot`` -> ``MTrackList``) for tracks and folders."""
    ct = dict(class_table) if class_table is not None else build_archive_class_table(arr_bytes)
    root_arr = read_archive_object_header(arr_bytes, 0, ct)
    if root_arr is None or root_arr.class_name != "PArrangement":
        return (), ()
    mroot = read_archive_object_header(arr_bytes, root_arr.payload_offset, ct, limit=root_arr.end_offset)
    if mroot is None or mroot.class_name != "MRoot" or mroot.payload_offset + 26 > mroot.end_offset:
        return (), ()
    ctx = _WalkContext(arr_bytes, ct, base_offset, [], [])
    _walk_tracklist(ctx, mroot.payload_offset + 26, mroot.end_offset, (), depth=0)
    return tuple(ctx.tracks), tuple(ctx.folders)


def scan_archive_structure(
    data: bytes,
    header: CprHeaderInfo,
    *,
    class_table: dict[int, tuple[str, int]] | None = None,
) -> tuple[tuple[ArchiveTrackSpan, ...], tuple[ArchiveFolderSpan, ...]]:
    """Walk ``Arrangement1`` -> ``PArrangement`` -> ``MRoot`` -> ``MTrackList`` for all tracks and folders."""
    arr = find_arch_section(header, "Arrangement1")
    if arr is None:
        return (), ()
    return scan_arrangement_structure(
        data[arr.payload_offset : arr.end_offset],
        base_offset=arr.payload_offset,
        class_table=class_table,
    )


def scan_archive_track_spans(data: bytes, header: CprHeaderInfo) -> tuple[ArchiveTrackSpan, ...]:
    """Walk ``Arrangement1`` -> ``PArrangement`` -> ``MRoot`` -> ``MTrackList`` for all track spans."""
    spans, _folders = scan_archive_structure(data, header)
    return spans


def build_archive_folder_tree(
    folder_spans: tuple[ArchiveFolderSpan, ...],
    tracks: tuple[CprTrack, ...],
    *,
    arr_base_offset: int = 0,
) -> tuple[CprFolderNode, ...]:
    """Assemble nested :class:`CprFolderNode` trees by exact byte-span containment (handles duplicate names)."""
    parent_idx: list[int | None] = [None] * len(folder_spans)
    children_map: dict[int | None, list[int]] = {}
    for idx, fs in enumerate(folder_spans):
        parent: int | None = None
        for cand in range(idx - 1, -1, -1):
            pfs = folder_spans[cand]
            if (
                pfs.abs_list_payload_offset <= fs.abs_folder_payload_offset
                and fs.abs_folder_end_offset <= pfs.abs_list_end_offset
            ):
                parent = cand
                break
        parent_idx[idx] = parent
        children_map.setdefault(parent, []).append(idx)

    direct_tracks: dict[int, list[CprTrack]] = {i: [] for i in range(len(folder_spans))}
    track_by_ref: dict[int, CprTrack] = {}
    for trk in tracks:
        if trk.offset > arr_base_offset + 8:
            track_by_ref[trk.offset - arr_base_offset - 8] = trk
        owner: int | None = None
        for idx, fs in enumerate(folder_spans):
            if fs.abs_list_payload_offset <= trk.offset < fs.abs_list_end_offset:
                owner = idx
        if owner is not None:
            direct_tracks[owner].append(trk)

    def _build(idx: int) -> CprFolderNode:
        fs = folder_spans[idx]
        direct = direct_tracks[idx]
        linked: CprTrack | None = None
        if fs.group_track_ref is not None and fs.group_track_ref > 0:
            cand = track_by_ref.get(fs.group_track_ref)
            if cand is not None and cand.track_type == "group":
                linked = cand
        if linked is None:
            linked = next((t for t in direct if t.track_type == "group" and t.name == fs.name), None)
        has_group = fs.has_group_link or (linked is not None)
        return CprFolderNode(
            name=fs.name,
            folder_path=fs.folder_path,
            is_system=fs.is_system,
            has_group_channel=has_group,
            track_indices=tuple(t.index for t in direct),
            children=tuple(_build(c) for c in children_map.get(idx, ())),
            group_track_index=linked.index if linked is not None else None,
            group_channel_index=linked.channel_index if linked is not None else None,
            height_px=fs.height_px,
            height_rows=height_px_to_track_rows(fs.height_px),
        )

    return tuple(_build(r) for r in children_map.get(None, ()))


def _match_track_channel(
    span: ArchiveTrackSpan,
    sorted_offsets: list[int],
    ch_by_offset: dict[int, CprChannel],
    device_channels: dict[str, CprChannel],
) -> CprChannel | None:
    idx = bisect_left(sorted_offsets, span.abs_payload_offset)
    if idx < len(sorted_offsets) and sorted_offsets[idx] < span.abs_end_offset:
        return ch_by_offset[sorted_offsets[idx]]
    if span.is_system:
        return device_channels.get(span.name.casefold())
    return None


# Timeline rulers (MTempoTrackEvent, MSignatureTrackEvent) are exposed via CprSession.timeline, not tracks.
_SPAN_CLASS_TYPES: dict[str, str] = {
    "MAudioTrackEvent": "audio",
    "MMidiTrackEvent": "midi",
    "MMarkerTrackEvent": "marker",
}


def _track_type_from_span(span: ArchiveTrackSpan, channel: CprChannel | None) -> str:
    if channel is not None and channel.channel_type != "unknown":
        return channel.channel_type
    return _SPAN_CLASS_TYPES.get(span.class_name, "device")


def extract_archive_tracks(
    data: bytes,
    header: CprHeaderInfo,
    channels: tuple[CprChannel, ...],
    pool_clips: tuple[CprPoolClip, ...],
    palette: tuple[CprColorEntry, ...],
    *,
    bpm: float | None,
    sample_rate: int,
    structure: tuple[tuple[ArchiveTrackSpan, ...], tuple[ArchiveFolderSpan, ...]] | None = None,
    events_by_track: Mapping[int, tuple[CprAudioEvent, ...]] | None = None,
) -> tuple[tuple[CprTrack, ...], tuple[CprFolderNode, ...]]:
    """Build enriched :class:`CprTrack` and :class:`CprFolderNode` trees from ``Arrangement1``."""
    spans, folder_spans = structure if structure is not None else scan_archive_structure(data, header)
    if not spans and not folder_spans:
        return (), ()
    classref = detect_event_classref(data) if events_by_track is None else None
    ch_by_offset = {ch.offset: ch for ch in channels}
    sorted_offsets = sorted(ch_by_offset)
    device_channels = {
        ch.name.casefold(): ch
        for ch in channels
        if ch.section_name == "Devices" or ch.channel_type in ("input", "output")
    }
    palette_by_idx = {c.index: c for c in palette}

    tracks: list[CprTrack] = []
    for idx, span in enumerate(spans):
        ch = _match_track_channel(span, sorted_offsets, ch_by_offset, device_channels)
        if events_by_track is not None:
            events = events_by_track.get(idx, ())
        else:
            events = (
                parse_track_events(
                    data, span.abs_payload_offset, span.abs_end_offset, classref, pool_clips, bpm, sample_rate
                )
                if span.class_name == "MAudioTrackEvent"
                else ()
            )
        col = palette_by_idx.get(span.color_index) if span.color_index is not None else None
        tracks.append(
            CprTrack(
                index=idx,
                name=span.name,
                declared_event_count=len(events),
                events=events,
                channel_index=ch.index if ch is not None else None,
                offset=span.abs_payload_offset,
                track_type=_track_type_from_span(span, ch),
                class_name=span.class_name,
                channels=ch.channel_width if ch is not None else 0,
                folder_path=span.folder_path,
                bus_uid=ch.bus_uid if ch is not None else None,
                input_bus_uid=ch.input_bus_uid if ch is not None else None,
                input_bus_name=ch.input_bus_name if ch is not None else None,
                output_bus_uid=ch.output_bus_uid if ch is not None else None,
                output_bus_name=ch.output_bus_name if ch is not None else None,
                vca_group=ch.vca_group if ch is not None else None,
                vca_controls_group=ch.vca_controls_group if ch is not None else None,
                color_index=span.color_index,
                color_name=col.name if col is not None else None,
                color_hex=col.rgb_hex if col is not None else None,
                selected=span.selected,
                is_system=span.is_system,
                height_px=span.height_px,
                height_rows=height_px_to_track_rows(span.height_px),
            )
        )
    track_tuple = tuple(tracks)
    arr_sec = find_arch_section(header, "Arrangement1")
    arr_base = arr_sec.payload_offset if arr_sec is not None else 0
    return track_tuple, build_archive_folder_tree(folder_spans, track_tuple, arr_base_offset=arr_base)
