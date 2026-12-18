"""Safe fixed-size in-place window focus & scroll patcher for ``cprlib`` (L3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math
import struct
from typing import Literal

from .._core.archive_codec import read_archive_object_header
from .._core.codec import REC_SUBTYPE_INT64_ARRAY, REC_SUBTYPE_RECORD_ARRAY, REC_TYPE_CONTAINER
from .._core.models import (
    CprCorruptFileError,
    CprError,
    CprNotFoundError,
    CprRecord,
    CprUnsupportedVersionError,
    CprValidationError,
)
from .._parsing.container import find_arch_section, parse_cpr_container, verify_cpr_container
from .._parsing.records import find_child, parse_record
from .._parsing.window_view import (
    WindowLayoutSpan,
    scan_project_layouts_workspaces,
    scan_window_layouts_section,
)
from .._writing.records import serialize_record
from .document import replace_section_payload
from .tracks import deselect_all_tracks

_VIEW_TO_FACTORY_ID: dict[str, str] = {
    "project": "PArrangeWindow",
    "mixer": "Mixer",
}
_I64_MAX: int = (1 << 63) - 1


def _validate_window_view_args(
    view: str,
    vertical_scroll: int | None,
    zoom_left: float | None,
    deselect_tracks: bool,
) -> tuple[str, float | None]:
    if not isinstance(view, str) or view not in _VIEW_TO_FACTORY_ID:
        raise CprValidationError(f"view must be 'project' or 'mixer', got {view!r}")
    if vertical_scroll is not None and (
        not isinstance(vertical_scroll, int)
        or isinstance(vertical_scroll, bool)
        or not (0 <= vertical_scroll <= _I64_MAX)
    ):
        raise CprValidationError(
            f"vertical_scroll must be an integer in [0, {_I64_MAX}] or None, got {vertical_scroll!r}"
        )
    zval: float | None = None
    if zoom_left is not None:
        if isinstance(zoom_left, bool) or not isinstance(zoom_left, (int, float)):
            raise CprValidationError(f"zoom_left must be a finite number or None, got {zoom_left!r}")
        try:
            zval = float(zoom_left)
        except OverflowError as exc:
            raise CprValidationError(f"zoom_left overflows float64: {zoom_left!r}") from exc
        if not math.isfinite(zval):
            raise CprValidationError(f"zoom_left must be finite or None, got {zoom_left!r}")
    if not isinstance(deselect_tracks, bool):
        raise CprValidationError(f"deselect_tracks must be a bool, got {deselect_tracks!r}")
    return _VIEW_TO_FACTORY_ID[view], zval


def _validate_span_for_patch(
    span: WindowLayoutSpan,
    data_len: int,
    target_factory_id: str,
    vertical_scroll: int | None,
    zoom_left: float | None,
) -> list[int]:
    """Validate contiguous tiling, target presence, scalar offsets, and return new entry permutation."""
    if not span.entries or not (0 <= span.abs_list_start < span.abs_list_end <= data_len):
        raise CprCorruptFileError(f"Invalid window list span in {span.section_name}")
    cursor = span.abs_list_start
    for entry in span.entries:
        if entry.abs_start != cursor or entry.abs_end <= entry.abs_start or entry.abs_end > span.abs_list_end:
            raise CprCorruptFileError(f"Non-contiguous window entry {entry.factory_id!r} in {span.section_name}")
        if entry.factory_id == "PArrangeWindow":
            if vertical_scroll is not None and entry.vertical_scroll_abs_offset is not None:
                off = entry.vertical_scroll_abs_offset
                if not (entry.abs_start <= off and off + 8 <= entry.abs_end):
                    raise CprCorruptFileError(f"VerticalScroll offset out of bounds in {span.section_name}")
            if zoom_left is not None:
                off_z = entry.zoom_left_abs_offset
                if off_z is None:
                    raise CprNotFoundError(f"PArrangeWindow in {span.section_name} has no Zoom Left record")
                if not (entry.abs_start <= off_z and off_z + 8 <= entry.abs_end):
                    raise CprCorruptFileError(f"Zoom Left offset out of bounds in {span.section_name}")
        cursor = entry.abs_end
    if cursor != span.abs_list_end:
        raise CprCorruptFileError(f"Window list span gap in {span.section_name}")

    n = len(span.entries)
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
    vertical_scroll: int | None,
    zoom_left: float | None,
) -> None:
    """Mutate validated scalar fields, reorder window blocks into front-to-back order, and normalize Z-Order."""
    for entry in span.entries:
        if entry.factory_id != "PArrangeWindow":
            continue
        if vertical_scroll is not None and entry.vertical_scroll_abs_offset is not None:
            struct.pack_into(">q", buf, entry.vertical_scroll_abs_offset, vertical_scroll)
        if zoom_left is not None and entry.zoom_left_abs_offset is not None:
            struct.pack_into(">d", buf, entry.zoom_left_abs_offset, zoom_left)
    if new_order != list(range(len(span.entries))):
        blocks = [bytes(buf[e.abs_start : e.abs_end]) for e in span.entries]
        buf[span.abs_list_start : span.abs_list_end] = b"".join(blocks[i] for i in new_order)
    if span.z_order_abs_offset is not None:
        fmt = ">I" if span.z_order_elem_size == 4 else ">q"
        for pos in range(len(span.entries)):
            struct.pack_into(fmt, buf, span.z_order_abs_offset + pos * span.z_order_elem_size, pos)


def set_window_view(
    data: bytes,
    view: Literal["project", "mixer"] = "project",
    *,
    vertical_scroll: int | None = 0,
    zoom_left: float | None = None,
    deselect_tracks: bool = False,
) -> bytes:
    """Set the active front window (``"project"`` or ``"mixer"``) and optional scroll/zoom in-place.

    Updates both ``WindowLayouts`` and ``ProjectLayouts`` atomically (validating every span before
    mutating any byte) without changing section lengths or shifting ``Arrangement1`` offsets.
    """
    target_fid, zval = _validate_window_view_args(view, vertical_scroll, zoom_left, deselect_tracks)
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

    # Phase 1: validate every span completely before mutating any byte
    plan = [(sp, _validate_span_for_patch(sp, len(data), target_fid, vertical_scroll, zval)) for sp in spans]

    # Phase 2: apply all validated in-place patches atomically
    buf = bytearray(data)
    for sp, new_order in plan:
        _apply_validated_span_patch(buf, sp, new_order, vertical_scroll, zval)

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
