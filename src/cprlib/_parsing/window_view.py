"""Read-only parser for Cubase ``WindowLayouts`` and ``ProjectLayouts`` window focus & scroll state (L2R)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct

from .._core.codec import (
    REC_SUBTYPE_INT64_ARRAY,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
)
from .._core.models import (
    CprCorruptFileError,
    CprHeaderInfo,
    CprRecord,
    CprWindowView,
)
from .archive import read_archive_object_header
from .container import find_arch_section
from .records import child_object, find_child, parse_record

_FACTORY_ID_TO_VIEW: dict[str, str] = {
    "PArrangeWindow": "project",
    "Mixer": "mixer",
}

_MAX_WINDOWS: int = 256


@dataclass(frozen=True)
class WindowEntrySpan:
    """Exact file-relative byte span and key field offsets for one window entry inside a window layout."""

    factory_id: str
    abs_start: int
    abs_end: int
    vertical_scroll: int | None = None
    vertical_scroll_abs_offset: int | None = None
    zoom_left: float | None = None
    zoom_left_abs_offset: int | None = None
    zoom_right: float | None = None
    zoom_right_abs_offset: int | None = None
    zoom_factor: float | None = None
    zoom_factor_abs_offset: int | None = None
    maximized: bool | None = None


@dataclass(frozen=True)
class MixerScrollSpan:
    """Exact file-absolute scroll scalar offsets for one MixConsole unit in ``Devices -> Mixer -> unitAttr``."""

    unit_name: str
    horizontal_scroll: int | None = None
    horizontal_scroll_abs_offset: int | None = None
    vertical_scroll: int | None = None
    vertical_scroll_abs_offset: int | None = None


@dataclass(frozen=True)
class WindowLayoutSpan:
    """Contiguous list of window entries and optional Z-order table inside ``WindowLayouts`` or ``ProjectLayouts``."""

    section_name: str
    abs_list_start: int
    abs_list_end: int
    entries: tuple[WindowEntrySpan, ...]
    z_order: tuple[int, ...] = ()
    z_order_abs_offset: int | None = None
    z_order_elem_size: int = 0
    workspace_guid: str | None = None
    is_active_workspace: bool = True
    list_count_abs_offset: int | None = None
    list_count_elem_size: int = 0


def is_populated_arrange_entry(entry: WindowEntrySpan) -> bool:
    """Return True when *entry* is a populated ``PArrangeWindow`` carrying scroll or zoom offsets (not a stub)."""
    return entry.factory_id == "PArrangeWindow" and any(
        off is not None
        for off in (
            entry.zoom_left_abs_offset,
            entry.zoom_right_abs_offset,
            entry.zoom_factor_abs_offset,
            entry.vertical_scroll_abs_offset,
        )
    )


def _is_valid_z_order(z_order: tuple[int, ...], count: int) -> bool:
    return len(z_order) == count and sorted(z_order) == list(range(count))


def _entries_in_z_order(span: WindowLayoutSpan) -> tuple[WindowEntrySpan, ...]:
    if _is_valid_z_order(span.z_order, len(span.entries)):
        return tuple(span.entries[i] for i in span.z_order)
    return span.entries


def _extract_arrange_state_fields(
    state_rec: CprRecord | None,
    base_abs: int,
) -> tuple[
    int | None,
    int | None,
    float | None,
    int | None,
    float | None,
    int | None,
    float | None,
    int | None,
    bool | None,
]:
    children = child_object(state_rec)
    if children is None:
        return None, None, None, None, None, None, None, None, None
    vscroll: int | None = None
    vscroll_off: int | None = None
    zleft: float | None = None
    zleft_off: int | None = None
    zright: float | None = None
    zright_off: int | None = None
    zfactor: float | None = None
    zfactor_off: int | None = None
    maximized: bool | None = None

    zl_rec = find_child(children, "Zoom Left")
    if zl_rec is not None and zl_rec.type_code == REC_TYPE_FLOAT64 and isinstance(zl_rec.value, float):
        zleft_off = base_abs + zl_rec.end_offset - 8
        if math.isfinite(zl_rec.value):
            zleft = zl_rec.value
    zr_rec = find_child(children, "Zoom Right")
    if zr_rec is not None and zr_rec.type_code == REC_TYPE_FLOAT64 and isinstance(zr_rec.value, float):
        zright_off = base_abs + zr_rec.end_offset - 8
        if math.isfinite(zr_rec.value):
            zright = zr_rec.value
    zf_rec = find_child(children, "Zoom Factor")
    if zf_rec is not None and zf_rec.type_code == REC_TYPE_FLOAT64 and isinstance(zf_rec.value, float):
        zfactor_off = base_abs + zf_rec.end_offset - 8
        if math.isfinite(zf_rec.value):
            zfactor = zf_rec.value
    mx_rec = find_child(children, "Maximized")
    if mx_rec is not None and mx_rec.type_code == REC_TYPE_INT64 and isinstance(mx_rec.value, int):
        maximized = bool(mx_rec.value)

    ctrl_rec = find_child(children, "Controller")
    if (
        ctrl_rec is not None
        and ctrl_rec.type_code == REC_TYPE_CONTAINER
        and ctrl_rec.subtype_code == REC_SUBTYPE_RECORD_ARRAY
    ):
        if isinstance(ctrl_rec.value, tuple) and ctrl_rec.value:
            first_group = ctrl_rec.value[0]
            if isinstance(first_group, tuple):
                for rec in first_group:
                    if isinstance(rec, CprRecord) and rec.name == "VerticalScroll" and rec.type_code == REC_TYPE_INT64:
                        vscroll = int(rec.value)
                        vscroll_off = base_abs + rec.end_offset - 8
                        break
    return vscroll, vscroll_off, zleft, zleft_off, zright, zright_off, zfactor, zfactor_off, maximized


def _entry_from_record_group(
    recs: tuple[CprRecord, ...],
    abs_start: int,
    abs_end: int,
    base_abs: int,
) -> WindowEntrySpan | None:
    fid_rec = next((r for r in recs if r.name == "Factory ID" and r.type_code == REC_TYPE_STRING), None)
    if fid_rec is None or not isinstance(fid_rec.value, str) or not fid_rec.value:
        return None
    state_rec = next((r for r in recs if r.name == "State"), None)
    vscroll, vscroll_off, zleft, zleft_off, zright, zright_off, zfactor, zfactor_off, maximized = (
        _extract_arrange_state_fields(state_rec, base_abs)
        if fid_rec.value == "PArrangeWindow"
        else (None, None, None, None, None, None, None, None, None)
    )
    return WindowEntrySpan(
        factory_id=fid_rec.value,
        abs_start=abs_start,
        abs_end=abs_end,
        vertical_scroll=vscroll,
        vertical_scroll_abs_offset=vscroll_off,
        zoom_left=zleft,
        zoom_left_abs_offset=zleft_off,
        zoom_right=zright,
        zoom_right_abs_offset=zright_off,
        zoom_factor=zfactor,
        zoom_factor_abs_offset=zfactor_off,
        maximized=maximized,
    )


def _parse_window_layouts_z_order(
    buf: bytes,
    cur: int,
    end: int,
    base_abs: int,
    win_cnt: int,
    *,
    strict: bool = False,
) -> tuple[tuple[int, ...], int | None, int]:
    if cur >= end:
        return (), None, 0
    if cur + 4 > end:
        if strict:
            raise CprCorruptFileError("WindowLayouts has truncated trailing Z-Order header")
        return (), None, 0
    z_cnt = int(struct.unpack_from(">I", buf, cur)[0])
    if z_cnt == 0 or z_cnt > _MAX_WINDOWS or cur + 4 + z_cnt * 4 > end:
        if strict:
            raise CprCorruptFileError(f"WindowLayouts declares invalid Z-Order count: {z_cnt}")
        return (), None, 0
    z_vals = tuple(int(v) for v in struct.unpack_from(f">{z_cnt}I", buf, cur + 4))
    if not _is_valid_z_order(z_vals, win_cnt):
        if strict:
            raise CprCorruptFileError(f"WindowLayouts Z-Order {z_vals!r} is not a valid permutation of 0..{win_cnt - 1}")
        return (), None, 0
    return z_vals, base_abs + cur + 4, 4


def scan_window_layouts_section(
    data: bytes,
    header: CprHeaderInfo,
    *,
    strict: bool = False,
) -> WindowLayoutSpan | None:
    """Parse ``WindowLayouts`` ``UWindowLayout`` entries, byte spans, and trailing Z-order table."""
    sec = find_arch_section(header, "WindowLayouts")
    if sec is None:
        return None
    buf = data[sec.payload_offset : sec.end_offset]
    oh = read_archive_object_header(buf, 0, {})
    if oh is None or oh.class_name != "UWindowLayout" or oh.payload_offset + 12 > oh.end_offset:
        if strict:
            raise CprCorruptFileError("WindowLayouts section has malformed UWindowLayout header")
        return None
    _ver, win_cnt = struct.unpack_from(">IQ", buf, oh.payload_offset)
    if win_cnt == 0 or win_cnt > _MAX_WINDOWS:
        if strict:
            raise CprCorruptFileError(f"WindowLayouts declares invalid window count: {win_cnt}")
        return None
    cur = oh.payload_offset + 12
    list_start = sec.payload_offset + cur
    entries: list[WindowEntrySpan] = []
    for _ in range(int(win_cnt)):
        if cur + 4 > oh.end_offset:
            if strict:
                raise CprCorruptFileError("WindowLayouts truncated inside window entry header")
            return None
        rcnt = int(struct.unpack_from(">I", buf, cur)[0])
        if rcnt == 0 or rcnt > 64:
            if strict:
                raise CprCorruptFileError(f"WindowLayouts window entry has invalid record count: {rcnt}")
            return None
        p = cur + 4
        recs: list[CprRecord] = []
        try:
            for _ in range(rcnt):
                rec = parse_record(buf, p, oh.end_offset)
                recs.append(rec)
                p = rec.end_offset
        except CprCorruptFileError:
            if strict:
                raise
            return None
        entry = _entry_from_record_group(
            tuple(recs), sec.payload_offset + cur, sec.payload_offset + p, sec.payload_offset
        )
        if entry is None:
            if strict:
                raise CprCorruptFileError("WindowLayouts entry missing Factory ID")
            return None
        entries.append(entry)
        cur = p
    z_order, z_off, z_elem = _parse_window_layouts_z_order(
        buf, cur, oh.end_offset, sec.payload_offset, len(entries), strict=strict
    )
    return WindowLayoutSpan(
        section_name="WindowLayouts",
        abs_list_start=list_start,
        abs_list_end=sec.payload_offset + cur,
        entries=tuple(entries),
        z_order=z_order,
        z_order_abs_offset=z_off,
        z_order_elem_size=z_elem,
        list_count_abs_offset=sec.payload_offset + oh.payload_offset + 4,
        list_count_elem_size=8,
    )


def _scan_workspace_window_states(
    ws_group: tuple[CprRecord, ...],
    base_abs: int,
    *,
    is_active: bool,
    strict: bool = False,
) -> WindowLayoutSpan | None:
    ws_rec = next(
        (
            r
            for r in ws_group
            if r.name == "Window States"
            and r.type_code == REC_TYPE_CONTAINER
            and r.subtype_code == REC_SUBTYPE_RECORD_ARRAY
        ),
        None,
    )
    if ws_rec is None or not isinstance(ws_rec.value, tuple) or not ws_rec.value:
        return None
    entries: list[WindowEntrySpan] = []
    for grp in ws_rec.value:
        if not isinstance(grp, tuple) or not grp:
            return None
        first_rec, last_rec = grp[0], grp[-1]
        if not isinstance(first_rec, CprRecord) or not isinstance(last_rec, CprRecord) or first_rec.offset < 4:
            return None
        entry = _entry_from_record_group(grp, base_abs + first_rec.offset - 4, base_abs + last_rec.end_offset, base_abs)
        if entry is None:
            return None
        entries.append(entry)
    guid_rec = find_child(ws_group, "GUID")
    ws_guid = guid_rec.value if (guid_rec is not None and isinstance(guid_rec.value, str)) else None
    z_order: tuple[int, ...] = ()
    z_off: int | None = None
    z_elem = 0
    z_rec = find_child(ws_group, "Z-Order")
    if z_rec is not None:
        if (
            z_rec.type_code == REC_TYPE_CONTAINER
            and z_rec.subtype_code == REC_SUBTYPE_INT64_ARRAY
            and isinstance(z_rec.value, tuple)
        ):
            cand = tuple(int(v) for v in z_rec.value)
            if _is_valid_z_order(cand, len(entries)):
                z_order = cand
                z_off = base_abs + z_rec.end_offset - 8 * len(cand)
                z_elem = 8
            elif strict:
                raise CprCorruptFileError(
                    f"ProjectLayouts Z-Order {cand!r} is not a valid permutation of 0..{len(entries) - 1}"
                )
        elif strict:
            raise CprCorruptFileError("ProjectLayouts Z-Order record is not an INT64 array")
    return WindowLayoutSpan(
        section_name="ProjectLayouts",
        abs_list_start=entries[0].abs_start,
        abs_list_end=entries[-1].abs_end,
        entries=tuple(entries),
        z_order=z_order,
        z_order_abs_offset=z_off,
        z_order_elem_size=z_elem,
        workspace_guid=ws_guid,
        is_active_workspace=is_active,
        list_count_abs_offset=entries[0].abs_start - 4 if entries[0].abs_start >= base_abs + 4 else None,
        list_count_elem_size=4,
    )


def _extract_workspace_spans(
    ws_children: tuple[CprRecord, ...],
    base_abs: int,
    *,
    strict: bool = False,
) -> list[WindowLayoutSpan]:
    guid_rec = find_child(ws_children, "Active Workspace GUID")
    active_guid = guid_rec.value if (guid_rec is not None and isinstance(guid_rec.value, str)) else None
    idx_rec = find_child(ws_children, "Active Workspace Index")
    active_idx = int(idx_rec.value) if (idx_rec is not None and isinstance(idx_rec.value, int)) else 0
    spans: list[WindowLayoutSpan] = []
    ws_ordinal = 0
    for child in ws_children:
        if child.type_code != REC_TYPE_CONTAINER or child.subtype_code != REC_SUBTYPE_RECORD_ARRAY:
            continue
        if not isinstance(child.value, tuple):
            continue
        for ws_group in child.value:
            if not isinstance(ws_group, tuple):
                continue
            g_rec = find_child(ws_group, "GUID")
            g_val = g_rec.value if (g_rec is not None and isinstance(g_rec.value, str)) else None
            is_act = (active_guid is not None and g_val == active_guid) or (
                active_guid is None and ws_ordinal == active_idx
            )
            ws_span = _scan_workspace_window_states(ws_group, base_abs, is_active=is_act, strict=strict)
            if ws_span is not None:
                spans.append(ws_span)
            ws_ordinal += 1
    return spans


def scan_project_layouts_workspaces(
    data: bytes,
    header: CprHeaderInfo,
    *,
    strict: bool = False,
) -> tuple[WindowLayoutSpan, ...]:
    """Parse every workspace's ``Window States`` array and ``Z-Order`` inside ``ProjectLayouts``."""
    sec = find_arch_section(header, "ProjectLayouts")
    if sec is None:
        return ()
    buf = data[sec.payload_offset : sec.end_offset]
    oh = read_archive_object_header(buf, 0, {})
    if oh is None or oh.class_name != "FAttributes" or oh.payload_offset + 4 > oh.end_offset:
        if strict:
            raise CprCorruptFileError("ProjectLayouts section has malformed FAttributes header")
        return ()
    rcnt = int(struct.unpack_from(">I", buf, oh.payload_offset)[0])
    if rcnt == 0 or rcnt > 64:
        if strict:
            raise CprCorruptFileError(f"ProjectLayouts declares invalid root record count: {rcnt}")
        return ()
    p = oh.payload_offset + 4
    spans: list[WindowLayoutSpan] = []
    try:
        for _ in range(rcnt):
            rec = parse_record(buf, p, oh.end_offset)
            p = rec.end_offset
            ws_children = child_object(rec) if rec.name == "Workspaces" else None
            if ws_children is not None:
                spans.extend(_extract_workspace_spans(ws_children, sec.payload_offset, strict=strict))
    except CprCorruptFileError:
        if strict:
            raise
        return ()
    return tuple(spans)


def _extract_i64_scroll_field(
    rec: CprRecord | None,
    base_abs: int,
    label: str,
    *,
    strict: bool,
) -> tuple[int | None, int | None]:
    if rec is None:
        return None, None
    if rec.type_code != REC_TYPE_INT64 or isinstance(rec.value, bool) or not isinstance(rec.value, int) or rec.end_offset - rec.offset < 8:
        if strict:
            raise CprCorruptFileError(f"Non-INT64 {label} record in Devices -> Mixer -> unitAttr")
        return None, None
    return rec.value, base_abs + rec.end_offset - 8


def scan_mixer_scroll_spans(
    data: bytes,
    header: CprHeaderInfo,
    *,
    strict: bool = False,
) -> tuple[MixerScrollSpan, ...]:
    """Structurally parse MixConsole scroll scalar offsets inside ``Devices -> Mixer -> unitAttr``."""
    sec = find_arch_section(header, "Devices")
    if sec is None:
        return ()
    buf = data[sec.payload_offset : sec.end_offset]
    oh = read_archive_object_header(buf, 0, {})
    if oh is None or oh.class_name != "FAttributes" or oh.payload_offset + 4 > oh.end_offset:
        if strict:
            raise CprCorruptFileError("Devices section has malformed FAttributes header")
        return ()
    rcnt = int(struct.unpack_from(">I", buf, oh.payload_offset)[0])
    if rcnt > 1024:
        if strict:
            raise CprCorruptFileError(f"Devices section declares invalid root record count: {rcnt}")
        return ()
    p = oh.payload_offset + 4
    mixer_rec: CprRecord | None = None
    try:
        for _ in range(rcnt):
            rec = parse_record(buf, p, oh.end_offset)
            p = rec.end_offset
            if rec.name == "Mixer":
                mixer_rec = rec
                break
    except CprCorruptFileError:
        if strict:
            raise
        return ()
    mixer_children = child_object(mixer_rec)
    unit_attr = child_object(find_child(mixer_children, "unitAttr")) if mixer_children is not None else None
    if unit_attr is None:
        return ()
    spans: list[MixerScrollSpan] = []
    for unit_rec in unit_attr:
        unit_children = child_object(unit_rec)
        if unit_children is None:
            continue
        gcfg = child_object(find_child(unit_children, "GConfig"))
        hs_rec = find_child(gcfg, "horizontalScroll") if gcfg is not None else None
        vs_rec = find_child(unit_children, "verticalScroll")
        h_val, h_off = _extract_i64_scroll_field(hs_rec, sec.payload_offset, f"{unit_rec.name}/horizontalScroll", strict=strict)
        v_val, v_off = _extract_i64_scroll_field(vs_rec, sec.payload_offset, f"{unit_rec.name}/verticalScroll", strict=strict)
        if h_off is not None or v_off is not None:
            spans.append(MixerScrollSpan(unit_rec.name, h_val, h_off, v_val, v_off))
    return tuple(spans)


def extract_window_view(data: bytes, header: CprHeaderInfo) -> CprWindowView:
    """Extract active window focus (Z-order aware), vertical scroll, horizontal zoom, and MixConsole scroll."""
    mixer_spans = scan_mixer_scroll_spans(data, header)
    scroll_positions = tuple((s.unit_name, s.horizontal_scroll) for s in mixer_spans if s.horizontal_scroll is not None)
    primary_mx = next(
        (val for name, val in scroll_positions if name == "Mixer 1"),
        scroll_positions[0][1] if scroll_positions else None,
    )
    primary = scan_window_layouts_section(data, header)
    if primary is None:
        ws_spans = scan_project_layouts_workspaces(data, header)
        primary = next((s for s in ws_spans if s.is_active_workspace), ws_spans[0] if ws_spans else None)
    if primary is None or not primary.entries:
        return CprWindowView(mixer_horizontal_scroll=primary_mx, mixer_scroll_positions=scroll_positions)
    ordered = _entries_in_z_order(primary)
    active_fid = ordered[0].factory_id
    arrange = next(
        (e for e in ordered if is_populated_arrange_entry(e)),
        next((e for e in ordered if e.factory_id == "PArrangeWindow"), None),
    )
    return CprWindowView(
        active_window=_FACTORY_ID_TO_VIEW.get(active_fid, active_fid),
        active_factory_id=active_fid,
        open_windows=tuple(e.factory_id for e in ordered),
        vertical_scroll=arrange.vertical_scroll if arrange is not None else None,
        zoom_left=arrange.zoom_left if arrange is not None else None,
        zoom_right=arrange.zoom_right if arrange is not None else None,
        zoom_factor=arrange.zoom_factor if arrange is not None else None,
        maximized=arrange.maximized if arrange is not None else None,
        mixer_horizontal_scroll=primary_mx,
        mixer_scroll_positions=scroll_positions,
    )
