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
    CprHeaderInfo,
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
    is_populated_arrange_entry,
    scan_mixer_scroll_spans,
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


@dataclass(frozen=True)
class _MixerScrollPatch:
    horizontal_scroll: int | None
    vertical_scroll: int | None


@dataclass(frozen=True)
class _WindowViewOptions:
    view: str | None
    vertical_scroll: int | None
    zoom_left: float | None
    zoom_right: float | None
    zoom_factor: float | None
    deselect_tracks: bool
    close_mixer: bool
    mixer_horizontal_scroll: int | None
    mixer_vertical_scroll: int | None


@dataclass(frozen=True)
class _SpanPatchPlan:
    span: WindowLayoutSpan
    kept_order: tuple[int, ...]
    new_z_order: tuple[int, ...]
    removes_entries: bool
    rewrite_z_order: bool


def _validate_nonneg_i64_opt(val: object, label: str) -> int | None:
    if val is None:
        return None
    if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= _I64_MAX):
        raise CprValidationError(f"{label} must be an integer in [0, {_I64_MAX}] or None, got {val!r}")
    return val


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
    opts: _WindowViewOptions,
) -> tuple[str | None, _WindowZoomPatch, _MixerScrollPatch]:
    target_fid: str | None = None
    if opts.view is not None:
        if not isinstance(opts.view, str) or opts.view not in _VIEW_TO_FACTORY_ID:
            raise CprValidationError(f"view must be 'project', 'mixer', or None, got {opts.view!r}")
        target_fid = _VIEW_TO_FACTORY_ID[opts.view]
    if not isinstance(opts.close_mixer, bool):
        raise CprValidationError(f"close_mixer must be a bool, got {opts.close_mixer!r}")
    if opts.close_mixer and opts.view == "mixer":
        raise CprValidationError("Cannot pass close_mixer=True together with view='mixer'")
    vscroll = _validate_nonneg_i64_opt(opts.vertical_scroll, "vertical_scroll")
    zl = _validate_opt_f64(opts.zoom_left, "zoom_left")
    zr = _validate_opt_f64(opts.zoom_right, "zoom_right")
    zf = _validate_opt_f64(opts.zoom_factor, "zoom_factor", strictly_pos=True)
    if zl is not None and zr is not None and zr <= zl:
        raise CprValidationError(f"zoom_right ({zr}) must be greater than zoom_left ({zl})")
    if not isinstance(opts.deselect_tracks, bool):
        raise CprValidationError(f"deselect_tracks must be a bool, got {opts.deselect_tracks!r}")
    mx_h = _validate_nonneg_i64_opt(opts.mixer_horizontal_scroll, "mixer_horizontal_scroll")
    mx_v = _validate_nonneg_i64_opt(opts.mixer_vertical_scroll, "mixer_vertical_scroll")
    return target_fid, _WindowZoomPatch(vscroll, zl, zr, zf), _MixerScrollPatch(mx_h, mx_v)


def _plan_mixer_scroll_edits(
    data: bytes,
    header: CprHeaderInfo,
    patch: _MixerScrollPatch,
) -> list[tuple[int, int]]:
    if patch.horizontal_scroll is None and patch.vertical_scroll is None:
        return []
    dev_sec = find_arch_section(header, "Devices")
    spans = scan_mixer_scroll_spans(data, header, strict=True)
    edits: list[tuple[int, int]] = []
    h_hits = 0
    v_hits = 0
    for sp in spans:
        if patch.horizontal_scroll is not None and sp.horizontal_scroll_abs_offset is not None:
            off = sp.horizontal_scroll_abs_offset
            if dev_sec is None or not (dev_sec.payload_offset <= off and off + 8 <= dev_sec.end_offset):
                raise CprCorruptFileError(f"MixConsole horizontalScroll offset out of bounds for {sp.unit_name!r}")
            edits.append((off, patch.horizontal_scroll))
            h_hits += 1
        if patch.vertical_scroll is not None and sp.vertical_scroll_abs_offset is not None:
            off = sp.vertical_scroll_abs_offset
            if dev_sec is None or not (dev_sec.payload_offset <= off and off + 8 <= dev_sec.end_offset):
                raise CprCorruptFileError(f"MixConsole verticalScroll offset out of bounds for {sp.unit_name!r}")
            edits.append((off, patch.vertical_scroll))
            v_hits += 1
    if patch.horizontal_scroll is not None and patch.horizontal_scroll > 0 and h_hits == 0:
        raise CprNotFoundError("Project has no persisted MixConsole horizontalScroll record in Devices -> Mixer -> unitAttr")
    if patch.vertical_scroll is not None and patch.vertical_scroll > 0 and v_hits == 0:
        raise CprNotFoundError("Project has no persisted MixConsole verticalScroll record in Devices -> Mixer -> unitAttr")
    return edits


def patch_mixer_scroll(
    data: bytes,
    *,
    horizontal_scroll: int | None = 0,
    vertical_scroll: int | None = None,
) -> bytes:
    """Patch MixConsole scroll positions across all units in ``Devices -> Mixer -> unitAttr`` in-place.

    Setting ``horizontal_scroll=0`` (or ``vertical_scroll=0``) on a project without persisted
    ``unitAttr`` records (such as a fresh blank project) is a clean no-op because Cubase defaults
    MixConsole to the leftmost/top position when opened.
    """
    h_val = _validate_nonneg_i64_opt(horizontal_scroll, "horizontal_scroll")
    v_val = _validate_nonneg_i64_opt(vertical_scroll, "vertical_scroll")
    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError("patch_mixer_scroll only supports modern 64-bit RIF2 Cubase 12+ projects")
    check = verify_cpr_container(data, allow_legacy=False)
    if not check.ok:
        raise CprCorruptFileError(f"Refusing to patch invalid .cpr container: {'; '.join(check.errors)}")
    edits = _plan_mixer_scroll_edits(data, header, _MixerScrollPatch(h_val, v_val))
    if not edits:
        return data
    buf = bytearray(data)
    for abs_off, new_val in edits:
        struct.pack_into(">q", buf, abs_off, new_val)
    result = bytes(buf)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


def _validate_arrange_entry_offsets(
    entry: WindowEntrySpan,
    zoom: _WindowZoomPatch,
    section_name: str,
) -> tuple[bool, bool, bool]:
    if zoom.vertical_scroll is not None and entry.vertical_scroll_abs_offset is not None:
        off = entry.vertical_scroll_abs_offset
        if not (entry.abs_start <= off and off + 8 <= entry.abs_end):
            raise CprCorruptFileError(f"VerticalScroll offset out of bounds in {section_name}")
    found: list[bool] = []
    for val, off_f, label in (
        (zoom.zoom_left, entry.zoom_left_abs_offset, "Zoom Left"),
        (zoom.zoom_right, entry.zoom_right_abs_offset, "Zoom Right"),
        (zoom.zoom_factor, entry.zoom_factor_abs_offset, "Zoom Factor"),
    ):
        if val is None or off_f is None:
            found.append(False)
            continue
        if not (entry.abs_start <= off_f and off_f + 8 <= entry.abs_end):
            raise CprCorruptFileError(f"{label} offset out of bounds in {section_name}")
        found.append(True)
    if (zoom.zoom_left is not None and entry.zoom_left_abs_offset is not None) or (
        zoom.zoom_right is not None and entry.zoom_right_abs_offset is not None
    ):
        eff_zl = zoom.zoom_left if (zoom.zoom_left is not None and entry.zoom_left_abs_offset is not None) else entry.zoom_left
        eff_zr = zoom.zoom_right if (zoom.zoom_right is not None and entry.zoom_right_abs_offset is not None) else entry.zoom_right
        if eff_zl is not None and eff_zr is not None and eff_zr <= eff_zl:
            raise CprValidationError(
                f"Effective zoom_right ({eff_zr}) must be greater than zoom_left ({eff_zl}) in {section_name}"
            )
    return found[0], found[1], found[2]


def _validate_removal_bounds(span: WindowLayoutSpan, data: bytes) -> None:
    n = len(span.entries)
    cnt_off = span.list_count_abs_offset
    elem = span.list_count_elem_size
    if cnt_off is None or elem not in (4, 8) or cnt_off < 0 or cnt_off + elem != span.abs_list_start:
        raise CprCorruptFileError(f"Missing or invalid window count offset in {span.section_name}")
    stored_cnt = int(struct.unpack_from(">Q" if elem == 8 else ">I", data, cnt_off)[0])
    if stored_cnt != n:
        raise CprCorruptFileError(f"Window count mismatch ({stored_cnt} != {n}) in {span.section_name}")
    if span.z_order_abs_offset is not None:
        if span.z_order_elem_size not in (4, 8) or span.z_order_abs_offset < 4:
            raise CprCorruptFileError(f"Invalid Z-Order table header in {span.section_name}")
        z_end = span.z_order_abs_offset + n * span.z_order_elem_size
        if z_end > len(data):
            raise CprCorruptFileError(f"Z-Order table out of bounds in {span.section_name}")
        z_cnt = int(struct.unpack_from(">I", data, span.z_order_abs_offset - 4)[0])
        if z_cnt != n:
            raise CprCorruptFileError(f"Z-Order count mismatch ({z_cnt} != {n}) in {span.section_name}")


def _resolve_target_entry_pos(span: WindowLayoutSpan, kept_in_z: Sequence[int], target_fid: str) -> int:
    if target_fid == "PArrangeWindow":
        populated = next(
            (pos for pos, idx in enumerate(kept_in_z) if is_populated_arrange_entry(span.entries[idx])), None
        )
        if populated is not None:
            return populated
    pos = next((pos for pos, idx in enumerate(kept_in_z) if span.entries[idx].factory_id == target_fid), None)
    if pos is None:
        raise CprNotFoundError(f"No open {target_fid!r} window found in {span.section_name}")
    return pos


def _plan_span_patch(
    span: WindowLayoutSpan,
    data: bytes,
    target_fid: str | None,
    zoom: _WindowZoomPatch,
    *,
    close_mixer: bool,
) -> _SpanPatchPlan:
    """Validate contiguous tiling, target presence, scalar/removal bounds, and return the span patch plan."""
    data_len = len(data)
    if not span.entries or not (0 <= span.abs_list_start < span.abs_list_end <= data_len):
        raise CprCorruptFileError(f"Invalid window list span in {span.section_name}")
    cursor = span.abs_list_start
    has_arrange = False
    found_zl = found_zr = found_zf = False
    for entry in span.entries:
        if entry.abs_start != cursor or entry.abs_end <= entry.abs_start or entry.abs_end > span.abs_list_end:
            raise CprCorruptFileError(f"Non-contiguous window entry {entry.factory_id!r} in {span.section_name}")
        if entry.factory_id == "PArrangeWindow":
            has_arrange = True
            f_zl, f_zr, f_zf = _validate_arrange_entry_offsets(entry, zoom, span.section_name)
            found_zl, found_zr, found_zf = found_zl or f_zl, found_zr or f_zr, found_zf or f_zf
        cursor = entry.abs_end
    if cursor != span.abs_list_end:
        raise CprCorruptFileError(f"Window list span gap in {span.section_name}")
    if has_arrange:
        for val, found, label in (
            (zoom.zoom_left, found_zl, "Zoom Left"),
            (zoom.zoom_right, found_zr, "Zoom Right"),
            (zoom.zoom_factor, found_zf, "Zoom Factor"),
        ):
            if val is not None and not found:
                raise CprNotFoundError(f"PArrangeWindow in {span.section_name} has no {label} record")

    n = len(span.entries)
    prior_order = (
        list(span.z_order) if (len(span.z_order) == n and sorted(span.z_order) == list(range(n))) else list(range(n))
    )
    kept_in_z = [idx for idx in prior_order if not (close_mixer and span.entries[idx].factory_id == "Mixer")]
    if not kept_in_z:
        raise CprValidationError(f"Cannot close Mixer window because it is the only open window in {span.section_name}")
    removes_entries = len(kept_in_z) < n
    if removes_entries:
        _validate_removal_bounds(span, data)
    elif target_fid is not None and span.z_order_abs_offset is not None:
        if span.z_order_elem_size not in (4, 8):
            raise CprCorruptFileError(f"Invalid Z-Order element size in {span.section_name}")
        z_end = span.z_order_abs_offset + n * span.z_order_elem_size
        if not (0 <= span.z_order_abs_offset < z_end <= data_len):
            raise CprCorruptFileError(f"Z-Order table out of bounds in {span.section_name}")

    if target_fid is not None:
        target_idx = kept_in_z[_resolve_target_entry_pos(span, kept_in_z, target_fid)]
        kept_order = (target_idx, *(idx for idx in kept_in_z if idx != target_idx))
        return _SpanPatchPlan(span, kept_order, tuple(range(len(kept_order))), removes_entries, rewrite_z_order=True)
    kept_orig = tuple(i for i in range(n) if not (close_mixer and span.entries[i].factory_id == "Mixer"))
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_orig)}
    return _SpanPatchPlan(span, kept_orig, tuple(old_to_new[idx] for idx in kept_in_z), removes_entries, rewrite_z_order=removes_entries)


def _apply_arrange_scalars(buf: bytearray, span: WindowLayoutSpan, zoom: _WindowZoomPatch) -> None:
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


def _apply_fixed_span_order(buf: bytearray, plan: _SpanPatchPlan) -> None:
    span = plan.span
    if list(plan.kept_order) != list(range(len(span.entries))):
        blocks = [bytes(buf[e.abs_start : e.abs_end]) for e in span.entries]
        buf[span.abs_list_start : span.abs_list_end] = b"".join(blocks[i] for i in plan.kept_order)
    if plan.rewrite_z_order and span.z_order_abs_offset is not None:
        fmt = ">I" if span.z_order_elem_size == 4 else ">q"
        for pos, val in enumerate(plan.new_z_order):
            struct.pack_into(fmt, buf, span.z_order_abs_offset + pos * span.z_order_elem_size, val)


def _rewrite_layout_section_spans(
    payload: bytes,
    base_abs: int,
    plans: Sequence[_SpanPatchPlan],
    section_name: str,
) -> bytes:
    """Splice removed window entries and updated Z-Order arrays inside one layout section payload."""
    oh = read_archive_object_header(payload, 0, {})
    if oh is None or oh.end_offset != len(payload) or oh.payload_offset < 8:
        raise CprCorruptFileError(f"Malformed root ARCH header in {section_name}")
    edits: list[tuple[int, int, bytes]] = []
    for plan in plans:
        span = plan.span
        assert span.list_count_abs_offset is not None
        rel_cnt = span.list_count_abs_offset - base_abs
        rel_end = span.abs_list_end - base_abs
        cnt_fmt = ">Q" if span.list_count_elem_size == 8 else ">I"
        kept_blocks = b"".join(
            payload[span.entries[i].abs_start - base_abs : span.entries[i].abs_end - base_abs]
            for i in plan.kept_order
        )
        edits.append((rel_cnt, rel_end, struct.pack(cnt_fmt, len(plan.kept_order)) + kept_blocks))
        if span.z_order_abs_offset is not None:
            rel_z_cnt = span.z_order_abs_offset - base_abs - 4
            rel_z_end = span.z_order_abs_offset - base_abs + len(span.entries) * span.z_order_elem_size
            z_fmt = ">I" if span.z_order_elem_size == 4 else ">q"
            z_rep = struct.pack(">I", len(plan.new_z_order)) + b"".join(
                struct.pack(z_fmt, v) for v in plan.new_z_order
            )
            edits.append((rel_z_cnt, rel_z_end, z_rep))
    edits.sort(key=lambda item: item[0])
    chunks: list[bytes] = []
    cursor = 0
    for s, e, rep in edits:
        if s < cursor or e > len(payload):
            raise CprCorruptFileError(f"Overlapping or out-of-bounds window layout edit in {section_name}")
        chunks.append(payload[cursor:s])
        chunks.append(rep)
        cursor = e
    chunks.append(payload[cursor:])
    out = bytearray(b"".join(chunks))
    struct.pack_into(">Q", out, oh.payload_offset - 8, len(out) - oh.payload_offset)
    return bytes(out)


def _apply_layout_section_removals(
    buf: bytearray,
    header: CprHeaderInfo,
    plans: Sequence[_SpanPatchPlan],
) -> bytes:
    rewritten: list[tuple[str, bytes]] = []
    for sec_name in ("WindowLayouts", "ProjectLayouts"):
        sec_plans = [p for p in plans if p.span.section_name == sec_name and p.removes_entries]
        if not sec_plans:
            continue
        sec = find_arch_section(header, sec_name)
        if sec is None:
            raise CprCorruptFileError(f"Missing {sec_name} section during window close")
        new_pl = _rewrite_layout_section_spans(
            bytes(buf[sec.payload_offset : sec.end_offset]), sec.payload_offset, sec_plans, sec_name
        )
        rewritten.append((sec_name, new_pl))
    result = bytes(buf)
    for sec_name, new_pl in rewritten:
        cur_hdr = parse_cpr_container(result, allow_legacy=False)
        sec = find_arch_section(cur_hdr, sec_name)
        if sec is not None:
            result = replace_section_payload(result, cur_hdr.sections.index(sec), new_pl)
    return result


def set_window_view(
    data: bytes,
    view: Literal["project", "mixer"] | None = "project",
    *,
    vertical_scroll: int | None = 0,
    zoom_left: float | None = None,
    zoom_right: float | None = None,
    zoom_factor: float | None = None,
    deselect_tracks: bool = False,
    close_mixer: bool = False,
    mixer_horizontal_scroll: int | None = None,
    mixer_vertical_scroll: int | None = None,
) -> bytes:
    """Set the active front window, scroll/zoom, optional MixConsole close, and MixConsole scroll positions.

    Updates ``WindowLayouts``, ``ProjectLayouts``, and (when requested) ``Devices -> Mixer -> unitAttr``
    atomically (validating every span before mutating any byte) without shifting ``Arrangement1`` offsets.
    """
    opts = _WindowViewOptions(
        view, vertical_scroll, zoom_left, zoom_right, zoom_factor,
        deselect_tracks, close_mixer, mixer_horizontal_scroll, mixer_vertical_scroll,
    )
    target_fid, zoom, mixer_patch = _validate_window_view_args(opts)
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

    mixer_edits = _plan_mixer_scroll_edits(data, header, mixer_patch)
    plans = [_plan_span_patch(sp, data, target_fid, zoom, close_mixer=close_mixer) for sp in spans]

    buf = bytearray(data)
    for abs_off, val in mixer_edits:
        struct.pack_into(">q", buf, abs_off, val)
    for plan in plans:
        _apply_arrange_scalars(buf, plan.span, zoom)
        if not plan.removes_entries:
            _apply_fixed_span_order(buf, plan)

    result = _apply_layout_section_removals(buf, header, plans)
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
