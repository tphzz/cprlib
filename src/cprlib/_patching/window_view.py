"""Safe fixed-size in-place window focus & scroll patcher for ``cprlib`` (L3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import struct
from typing import Literal

from .._core.archive_codec import build_archive_class_table, read_archive_object_header
from .._core.codec import REC_SUBTYPE_INT64_ARRAY, REC_SUBTYPE_RECORD_ARRAY, REC_TYPE_CONTAINER, REC_TYPE_INT64
from .._core.models import (
    CprCorruptFileError,
    CprError,
    CprNotFoundError,
    CprRecord,
    CprUnsupportedVersionError,
    CprValidationError,
)
from .._core.units import resolve_height_px
from .._parsing.archive import ArchiveFolderSpan
from .._parsing.container import find_arch_section, parse_cpr_container, verify_cpr_container
from .._parsing.records import find_child, parse_record
from .._parsing.window_view import (
    WindowEntrySpan,
    WindowLayoutSpan,
    scan_project_layouts_workspaces,
    scan_window_layouts_section,
)
from .._writing.archive import locate_track_id_map
from .._writing.records import serialize_record
from .document import replace_section_payload
from .tracks import deselect_all_tracks, load_verified_structure, resolve_target_track_span

_VIEW_TO_FACTORY_ID: dict[str, str] = {
    "project": "PArrangeWindow",
    "mixer": "Mixer",
}
_I64_MAX: int = (1 << 63) - 1


@dataclass(frozen=True)
class _WindowZoomPatch:
    vertical_scroll: int | None
    zoom_left: float | None
    zoom_right: float | None
    zoom_factor: float | None


def _validate_opt_f64(val: float | None, label: str, *, strictly_pos: bool = False) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CprValidationError(f"{label} must be a finite number or None, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise CprValidationError(f"{label} overflows float64: {val!r}") from exc
    if not math.isfinite(fval):
        raise CprValidationError(f"{label} must be finite or None, got {val!r}")
    if strictly_pos and fval <= 0.0:
        raise CprValidationError(f"{label} must be positive, got {val!r}")
    return fval


def _validate_window_view_args(
    view: str | None,
    vertical_scroll: int | None,
    zoom_left: float | None,
    zoom_right: float | None,
    zoom_factor: float | None,
    deselect_tracks: bool,
) -> tuple[str | None, _WindowZoomPatch]:
    target_fid: str | None = None
    if view is not None:
        if not isinstance(view, str) or view not in _VIEW_TO_FACTORY_ID:
            raise CprValidationError(f"view must be 'project', 'mixer', or None, got {view!r}")
        target_fid = _VIEW_TO_FACTORY_ID[view]
    if vertical_scroll is not None and (
        not isinstance(vertical_scroll, int)
        or isinstance(vertical_scroll, bool)
        or not (0 <= vertical_scroll <= _I64_MAX)
    ):
        raise CprValidationError(
            f"vertical_scroll must be an integer in [0, {_I64_MAX}] or None, got {vertical_scroll!r}"
        )
    zl = _validate_opt_f64(zoom_left, "zoom_left")
    zr = _validate_opt_f64(zoom_right, "zoom_right")
    zf = _validate_opt_f64(zoom_factor, "zoom_factor", strictly_pos=True)
    if zl is not None and zr is not None and zr <= zl:
        raise CprValidationError(f"zoom_right ({zr}) must be greater than zoom_left ({zl})")
    if not isinstance(deselect_tracks, bool):
        raise CprValidationError(f"deselect_tracks must be a bool, got {deselect_tracks!r}")
    return target_fid, _WindowZoomPatch(vertical_scroll, zl, zr, zf)


def _validate_arrange_entry_offsets(entry: WindowEntrySpan, zoom: _WindowZoomPatch, section_name: str) -> None:
    if zoom.vertical_scroll is not None and entry.vertical_scroll_abs_offset is not None:
        off = entry.vertical_scroll_abs_offset
        if not (entry.abs_start <= off and off + 8 <= entry.abs_end):
            raise CprCorruptFileError(f"VerticalScroll offset out of bounds in {section_name}")
    for val, off_f, label in (
        (zoom.zoom_left, entry.zoom_left_abs_offset, "Zoom Left"),
        (zoom.zoom_right, entry.zoom_right_abs_offset, "Zoom Right"),
        (zoom.zoom_factor, entry.zoom_factor_abs_offset, "Zoom Factor"),
    ):
        if val is None:
            continue
        if off_f is None:
            raise CprNotFoundError(f"PArrangeWindow in {section_name} has no {label} record")
        if not (entry.abs_start <= off_f and off_f + 8 <= entry.abs_end):
            raise CprCorruptFileError(f"{label} offset out of bounds in {section_name}")
    if zoom.zoom_left is not None or zoom.zoom_right is not None:
        eff_zl = zoom.zoom_left if zoom.zoom_left is not None else entry.zoom_left
        eff_zr = zoom.zoom_right if zoom.zoom_right is not None else entry.zoom_right
        if eff_zl is not None and eff_zr is not None and eff_zr <= eff_zl:
            raise CprValidationError(
                f"Effective zoom_right ({eff_zr}) must be greater than zoom_left ({eff_zl}) in {section_name}"
            )


def _validate_span_for_patch(
    span: WindowLayoutSpan,
    data_len: int,
    target_factory_id: str | None,
    zoom: _WindowZoomPatch,
) -> list[int]:
    """Validate contiguous tiling, target presence, scalar offsets, and return new entry permutation."""
    if not span.entries or not (0 <= span.abs_list_start < span.abs_list_end <= data_len):
        raise CprCorruptFileError(f"Invalid window list span in {span.section_name}")
    cursor = span.abs_list_start
    for entry in span.entries:
        if entry.abs_start != cursor or entry.abs_end <= entry.abs_start or entry.abs_end > span.abs_list_end:
            raise CprCorruptFileError(f"Non-contiguous window entry {entry.factory_id!r} in {span.section_name}")
        if entry.factory_id == "PArrangeWindow":
            _validate_arrange_entry_offsets(entry, zoom, span.section_name)
        cursor = entry.abs_end
    if cursor != span.abs_list_end:
        raise CprCorruptFileError(f"Window list span gap in {span.section_name}")

    n = len(span.entries)
    if target_factory_id is None:
        return list(range(n))
    prior_order = (
        list(span.z_order) if (len(span.z_order) == n and sorted(span.z_order) == list(range(n))) else list(range(n))
    )
    if span.z_order_abs_offset is not None:
        if span.z_order_elem_size not in (4, 8):
            raise CprCorruptFileError(f"Invalid Z-Order element size in {span.section_name}")
        z_end = span.z_order_abs_offset + n * span.z_order_elem_size
        if not (0 <= span.z_order_abs_offset < z_end <= data_len):
            raise CprCorruptFileError(f"Z-Order table out of bounds in {span.section_name}")

    target_pos = next(
        (pos for pos, idx in enumerate(prior_order) if span.entries[idx].factory_id == target_factory_id), None
    )
    if target_pos is None:
        raise CprNotFoundError(f"No open {target_factory_id!r} window found in {span.section_name}")
    target_idx = prior_order[target_pos]
    return [target_idx, *(idx for idx in prior_order if idx != target_idx)]


def _apply_validated_span_patch(
    buf: bytearray,
    span: WindowLayoutSpan,
    new_order: list[int],
    zoom: _WindowZoomPatch,
    *,
    rewrite_z_order: bool = True,
) -> None:
    """Mutate validated scalar fields, reorder window blocks into front-to-back order, and normalize Z-Order."""
    for entry in span.entries:
        if entry.factory_id != "PArrangeWindow":
            continue
        if zoom.vertical_scroll is not None and entry.vertical_scroll_abs_offset is not None:
            struct.pack_into(">q", buf, entry.vertical_scroll_abs_offset, zoom.vertical_scroll)
        if zoom.zoom_left is not None and entry.zoom_left_abs_offset is not None:
            struct.pack_into(">d", buf, entry.zoom_left_abs_offset, zoom.zoom_left)
        if zoom.zoom_right is not None and entry.zoom_right_abs_offset is not None:
            struct.pack_into(">d", buf, entry.zoom_right_abs_offset, zoom.zoom_right)
        if zoom.zoom_factor is not None and entry.zoom_factor_abs_offset is not None:
            struct.pack_into(">d", buf, entry.zoom_factor_abs_offset, zoom.zoom_factor)
    if new_order != list(range(len(span.entries))):
        blocks = [bytes(buf[e.abs_start : e.abs_end]) for e in span.entries]
        buf[span.abs_list_start : span.abs_list_end] = b"".join(blocks[i] for i in new_order)
    if rewrite_z_order and span.z_order_abs_offset is not None:
        fmt = ">I" if span.z_order_elem_size == 4 else ">q"
        for pos in range(len(span.entries)):
            struct.pack_into(fmt, buf, span.z_order_abs_offset + pos * span.z_order_elem_size, pos)


def set_window_view(
    data: bytes,
    view: Literal["project", "mixer"] | None = "project",
    *,
    vertical_scroll: int | None = 0,
    zoom_left: float | None = None,
    zoom_right: float | None = None,
    zoom_factor: float | None = None,
    deselect_tracks: bool = False,
) -> bytes:
    """Set the active front window (``"project"``, ``"mixer"``, or ``None`` to keep) and optional scroll/zoom in-place.

    Updates both ``WindowLayouts`` and ``ProjectLayouts`` atomically (validating every span before
    mutating any byte) without changing section lengths or shifting ``Arrangement1`` offsets.
    """
    target_fid, zoom = _validate_window_view_args(view, vertical_scroll, zoom_left, zoom_right, zoom_factor, deselect_tracks)
    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError("set_window_view only supports modern 64-bit RIF2 Cubase 12+ projects")
    check = verify_cpr_container(data, allow_legacy=False)
    if not check.ok:
        raise CprCorruptFileError(f"Refusing to patch invalid .cpr container: {'; '.join(check.errors)}")

    spans: list[WindowLayoutSpan] = []
    wl_span = scan_window_layouts_section(data, header, strict=True)
    if wl_span is not None:
        spans.append(wl_span)
    spans.extend(scan_project_layouts_workspaces(data, header, strict=True))
    if not spans:
        raise CprNotFoundError("Project contains no parseable WindowLayouts or ProjectLayouts section")

    plan = [(sp, _validate_span_for_patch(sp, len(data), target_fid, zoom)) for sp in spans]
    buf = bytearray(data)
    for sp, new_order in plan:
        _apply_validated_span_patch(buf, sp, new_order, zoom, rewrite_z_order=target_fid is not None)

    result = bytes(buf)
    if deselect_tracks:
        result = deselect_all_tracks(result)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


_TRACK_LISTS_MARKER: bytes = b"\x00\x00\x00\x0bTrackLists\x00"


def _filter_tracklist_group(
    grp: tuple[CprRecord, ...],
    dead_tids: frozenset[int],
) -> tuple[tuple[CprRecord, ...], bool]:
    uid_rec = find_child(grp, "UID")
    ent_rec = find_child(grp, "TrackListEntry")
    if (
        uid_rec is None
        or ent_rec is None
        or uid_rec.subtype_code != REC_SUBTYPE_INT64_ARRAY
        or ent_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
        or not isinstance(uid_rec.value, tuple)
        or not isinstance(ent_rec.value, tuple)
        or len(uid_rec.value) != len(ent_rec.value)
    ):
        return grp, False
    keep_idx = [i for i, tid in enumerate(uid_rec.value) if tid not in dead_tids]
    if len(keep_idx) == len(uid_rec.value):
        return grp, False
    new_uids = tuple(uid_rec.value[i] for i in keep_idx)
    new_ents = tuple(ent_rec.value[i] for i in keep_idx)
    updated = tuple(
        replace(uid_rec, value=new_uids)
        if r is uid_rec
        else (replace(ent_rec, value=new_ents) if r is ent_rec else r)
        for r in grp
    )
    return updated, True


def _prune_track_lists_in_section(payload: bytes, dead_tids: frozenset[int]) -> bytes:
    """Filter *dead_tids* from parallel ``UID`` and ``TrackListEntry`` arrays inside a layout section."""
    oh = read_archive_object_header(payload, 0, {})
    if oh is None or oh.end_offset != len(payload) or oh.payload_offset < 8:
        return payload
    edits: list[tuple[int, int, bytes]] = []
    pos = 0
    while True:
        idx = payload.find(_TRACK_LISTS_MARKER, pos)
        if idx < 0:
            break
        try:
            tl = parse_record(payload, idx, len(payload))
        except CprError:
            pos = idx + len(_TRACK_LISTS_MARKER)
            continue
        if (
            tl.name != "TrackLists"
            or tl.type_code != REC_TYPE_CONTAINER
            or tl.subtype_code != REC_SUBTYPE_RECORD_ARRAY
            or not isinstance(tl.value, tuple)
        ):
            pos = idx + len(_TRACK_LISTS_MARKER)
            continue
        new_groups: list[tuple[CprRecord, ...]] = []
        changed = False
        for grp in tl.value:
            filt, hit = _filter_tracklist_group(grp, dead_tids)
            new_groups.append(filt)
            changed = changed or hit
        if changed:
            edits.append((tl.offset, tl.end_offset, serialize_record(replace(tl, value=tuple(new_groups)))))
        pos = max(idx + len(_TRACK_LISTS_MARKER), tl.end_offset)
    if not edits:
        return payload
    chunks: list[bytes] = []
    cur = 0
    total_delta = 0
    for s, e, rep in edits:
        chunks.append(payload[cur:s])
        chunks.append(rep)
        total_delta += len(rep) - (e - s)
        cur = e
    chunks.append(payload[cur:])
    out = bytearray(b"".join(chunks))
    struct.pack_into(">Q", out, oh.payload_offset - 8, oh.payload_size + total_delta)
    return bytes(out)


def prune_layout_track_ids(data: bytes, removed_tids: Sequence[int]) -> bytes:
    """Remove *removed_tids* from ``WindowLayouts`` and ``ProjectLayouts`` parallel ``TrackLists``."""
    if isinstance(removed_tids, (str, bytes, bytearray)):
        raise CprValidationError("removed_tids must be a sequence of integer Track IDs, not str/bytes")
    dead_list: list[int] = []
    for tid in removed_tids:
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
            raise CprValidationError(f"Track ID must be a non-negative int (not bool), got {tid!r}")
        dead_list.append(tid)
    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError("prune_layout_track_ids requires a 64-bit RIF2 Cubase 12+ project")
    check = verify_cpr_container(data, allow_legacy=False)
    if not check.ok:
        raise CprCorruptFileError(f"Source .cpr failed container verification: {'; '.join(check.errors)}")
    dead = frozenset(dead_list)
    if not dead:
        return data
    result = data
    for section_name in ("WindowLayouts", "ProjectLayouts"):
        hdr = parse_cpr_container(result, allow_legacy=False)
        sec = find_arch_section(hdr, section_name)
        if sec is None:
            continue
        old_pl = result[sec.payload_offset : sec.end_offset]
        new_pl = _prune_track_lists_in_section(old_pl, dead)
        if new_pl != old_pl:
            result = replace_section_payload(result, hdr.sections.index(sec), new_pl)
    return result


def _collect_group_height_edits(
    grp: tuple[CprRecord, ...],
    base_abs: int,
    sec_end: int,
    tid_heights: Mapping[int, int],
    section_name: str,
) -> list[tuple[int, int]]:
    uid_rec = find_child(grp, "UID")
    ent_rec = find_child(grp, "TrackListEntry")
    if (
        uid_rec is None
        or ent_rec is None
        or uid_rec.subtype_code != REC_SUBTYPE_INT64_ARRAY
        or ent_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
        or not isinstance(uid_rec.value, tuple)
        or not isinstance(ent_rec.value, tuple)
        or len(uid_rec.value) != len(ent_rec.value)
    ):
        return []
    edits: list[tuple[int, int]] = []
    for tid, row in zip(uid_rec.value, ent_rec.value):
        if tid not in tid_heights or not isinstance(row, tuple):
            continue
        h_rec = find_child(row, "Height")
        if h_rec is None:
            continue
        if h_rec.type_code != REC_TYPE_INT64 or h_rec.end_offset - h_rec.offset < 8:
            raise CprCorruptFileError(f"Non-INT64 TrackListEntry/Height record for TID {tid} in {section_name}")
        abs_off = base_abs + h_rec.end_offset - 8
        if not (base_abs <= abs_off and abs_off + 8 <= sec_end):
            raise CprCorruptFileError(f"TrackListEntry/Height offset out of bounds for TID {tid} in {section_name}")
        edits.append((abs_off, tid_heights[tid]))
    return edits


def _collect_height_edits_in_section(
    payload: bytes,
    base_abs: int,
    tid_heights: Mapping[int, int],
    section_name: str,
) -> list[tuple[int, int]]:
    oh = read_archive_object_header(payload, 0, {})
    if oh is None or oh.end_offset != len(payload) or oh.payload_offset < 8:
        return []
    edits: list[tuple[int, int]] = []
    sec_end = base_abs + len(payload)
    pos = 0
    while True:
        idx = payload.find(_TRACK_LISTS_MARKER, pos)
        if idx < 0:
            break
        try:
            tl = parse_record(payload, idx, len(payload))
        except CprError:
            pos = idx + len(_TRACK_LISTS_MARKER)
            continue
        if (
            tl.name == "TrackLists"
            and tl.type_code == REC_TYPE_CONTAINER
            and tl.subtype_code == REC_SUBTYPE_RECORD_ARRAY
            and isinstance(tl.value, tuple)
        ):
            for grp in tl.value:
                if isinstance(grp, tuple):
                    edits.extend(_collect_group_height_edits(grp, base_abs, sec_end, tid_heights, section_name))
        pos = max(idx + len(_TRACK_LISTS_MARKER), tl.end_offset)
    return edits


def patch_layout_track_heights(data: bytes, tid_heights: Mapping[int, int]) -> bytes:
    """Update ``TrackLists`` row ``Height`` scalars in ``WindowLayouts`` and ``ProjectLayouts`` atomically in-place."""
    if not isinstance(tid_heights, Mapping):
        raise CprValidationError(f"tid_heights must be a mapping of tid -> height_px, got {type(tid_heights).__name__}")
    clean: dict[int, int] = {}
    for tid, height in tid_heights.items():
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
            raise CprValidationError(f"Track ID must be a non-negative int, got {tid!r}")
        if isinstance(height, bool) or not isinstance(height, int) or not (1 <= height <= _I64_MAX):
            raise CprValidationError(f"Layout row height must be a positive int, got {height!r}")
        clean[tid] = height
    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError("patch_layout_track_heights requires a 64-bit RIF2 Cubase 12+ project")
    check = verify_cpr_container(data, allow_legacy=False)
    if not check.ok:
        raise CprCorruptFileError(f"Source .cpr failed container verification: {'; '.join(check.errors)}")
    if not clean:
        return data
    edits: list[tuple[int, int]] = []
    for section_name in ("WindowLayouts", "ProjectLayouts"):
        sec = find_arch_section(header, section_name)
        if sec is None:
            continue
        pl = data[sec.payload_offset : sec.end_offset]
        edits.extend(_collect_height_edits_in_section(pl, sec.payload_offset, clean, section_name))
    if not edits:
        return data
    buf = bytearray(data)
    for abs_off, new_h in edits:
        struct.pack_into(">q", buf, abs_off, new_h)
    result = bytes(buf)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


def _find_tid_for_obj_ref(arr: bytes, obj_ref: int) -> int | None:
    try:
        _off, _end, entries = locate_track_id_map(arr, build_archive_class_table(arr))
    except CprNotFoundError:
        return None
    for tid, ref in entries:
        if ref == obj_ref:
            return tid
    return None


def _resolve_required_height_px(height_rows: float | int | None, height_px: int | None) -> int:
    try:
        resolved = resolve_height_px(height_rows=height_rows, height_px=height_px, default_px=None, allow_zero=False)
    except ValueError as exc:
        raise CprValidationError(str(exc)) from exc
    if resolved is None:
        raise CprValidationError("Specify either height_rows (0.5 or whole >= 1) or height_px")
    return resolved


def patch_track_height(
    data: bytes,
    track_name: str,
    *,
    height_rows: float | int | None = None,
    height_px: int | None = None,
    track_index: int | None = None,
) -> bytes:
    """Update a track's vertical height in ``Arrangement1`` and synchronized layout ``TrackLists`` in-place."""
    if not isinstance(track_name, str) or not track_name.strip():
        raise CprValidationError(f"track_name must be a non-empty string, got {track_name!r}")
    if track_index is not None and (isinstance(track_index, bool) or not isinstance(track_index, int) or track_index < 0):
        raise CprValidationError(f"track_index must be a non-negative integer, got {track_index!r}")
    px = _resolve_required_height_px(height_rows, height_px)
    header, spans, folders = load_verified_structure(data, "patch_track_height")
    target = resolve_target_track_span(spans, track_name, track_index)
    if target.height_abs_offset is None:
        raise CprCorruptFileError(f"Track {target.name!r} has no writable vertical height field")
    arr_sec = find_arch_section(header, "Arrangement1")
    assert arr_sec is not None
    target_ref = target.abs_payload_offset - arr_sec.payload_offset - 8
    owner_fld = next((f for f in folders if f.group_track_ref == target_ref), None)
    if owner_fld is not None and owner_fld.height_abs_offset is None:
        raise CprCorruptFileError(f"Linked folder {owner_fld.name!r} has no writable vertical height field")
    buf = bytearray(data)
    struct.pack_into(">I", buf, target.height_abs_offset, px)
    if owner_fld is not None and owner_fld.height_abs_offset is not None:
        struct.pack_into(">I", buf, owner_fld.height_abs_offset, px)
    result = bytes(buf)
    arr = result[arr_sec.payload_offset : arr_sec.end_offset]
    layout_ref = (
        owner_fld.abs_folder_payload_offset - arr_sec.payload_offset - 8 if owner_fld is not None else target_ref
    )
    tid = _find_tid_for_obj_ref(arr, layout_ref)
    if tid is not None:
        result = patch_layout_track_heights(result, {tid: px})
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


def _resolve_target_folder_span(folders: tuple[ArchiveFolderSpan, ...], folder_selector: str) -> ArchiveFolderSpan:
    if not isinstance(folder_selector, str) or not folder_selector.strip():
        raise CprValidationError(f"folder_selector must be a non-empty string, got {folder_selector!r}")
    parts = tuple(p.strip().casefold() for p in folder_selector.strip().split("/") if p.strip())
    exact: list[ArchiveFolderSpan] = []
    leaf: list[ArchiveFolderSpan] = []
    for fld in folders:
        if fld.is_system:
            continue
        if tuple(p.casefold() for p in fld.folder_path) == parts:
            exact.append(fld)
        elif len(parts) == 1 and fld.name.casefold() == parts[0]:
            leaf.append(fld)
    if len(exact) > 1:
        raise CprValidationError(f"Ambiguous duplicate folder path {folder_selector!r} ({len(exact)} matches)")
    if exact:
        return exact[0]
    if len(leaf) == 1:
        return leaf[0]
    if len(leaf) > 1:
        raise CprValidationError(f"Ambiguous folder name {folder_selector!r}; pass full slash path (e.g. 'Parent/Child')")
    raise CprNotFoundError(f"Folder not found: {folder_selector!r}")


def patch_folder_height(
    data: bytes,
    folder_selector: str,
    *,
    height_rows: float | int | None = None,
    height_px: int | None = None,
) -> bytes:
    """Update a user folder track's vertical height in ``Arrangement1`` and synchronized layout ``TrackLists`` in-place."""
    px = _resolve_required_height_px(height_rows, height_px)
    header, spans, folders = load_verified_structure(data, "patch_folder_height")
    target = _resolve_target_folder_span(folders, folder_selector)
    if target.height_abs_offset is None:
        raise CprCorruptFileError(f"Folder {target.name!r} has no writable vertical height field")
    arr_sec = find_arch_section(header, "Arrangement1")
    assert arr_sec is not None
    linked_trk = (
        next((s for s in spans if s.abs_payload_offset - arr_sec.payload_offset - 8 == target.group_track_ref), None)
        if target.group_track_ref is not None
        else None
    )
    buf = bytearray(data)
    struct.pack_into(">I", buf, target.height_abs_offset, px)
    if linked_trk is not None:
        if linked_trk.height_abs_offset is None:
            raise CprCorruptFileError(f"Linked Group track {linked_trk.name!r} has no writable vertical height field")
        struct.pack_into(">I", buf, linked_trk.height_abs_offset, px)
    result = bytes(buf)
    arr = result[arr_sec.payload_offset : arr_sec.end_offset]
    tid = _find_tid_for_obj_ref(arr, target.abs_folder_payload_offset - arr_sec.payload_offset - 8)
    if tid is not None:
        result = patch_layout_track_heights(result, {tid: px})
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result
