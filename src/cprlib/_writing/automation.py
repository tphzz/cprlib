"""Pure L2W binary encoders for Cubase/Nuendo ``MAutomationNode`` / ``MParamEvent`` trees."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import struct

from .._core.automation import AUTO_PARAM_VOLUME, validate_curve_bezier
from .._core.codec import encode_ascii_name
from .._core.models import CprAutomationPoint, CprValidationError
from .archive import encode_arch_bom, encode_arch_classref, encode_arch_inline_chain

_DEFAULT_TIMELINE_TICKS: float = 576000.0
_CLASS_CHAIN_BASE: int = 0xFFFFFFFFFFFFFFFE
_CLASS_CHAIN_LEAF: int = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class ResolvedAutomationLane:
    """Wire-ready automation lane for L2W binary encoding (all IDs, paths, and flags resolved)."""

    device_path: str
    param_id: int
    points: tuple[CprAutomationPoint, ...]
    read_enabled: bool
    write_enabled: bool
    height_px: int
    flags: int


@dataclass(frozen=True)
class AutomationClassOffsets:
    """Resolved ``ARCH`` class definition and tempo/signature offsets for automation serialization."""

    tempo_ref: int
    sig_ref: int
    mautonode_class_off: int | None = None
    mautotrack_ev_class_off: int | None = None
    mautolist_class_off: int | None = None
    mautotrack_class_off: int | None = None
    mparamevent_class_off: int | None = None
    bezier_class_off: int | None = None


def _arch_obj_or_ref(class_off: int | None, chain: Sequence[tuple[str, int]], payload: bytes) -> bytes:
    if class_off is not None:
        return encode_arch_classref(class_off, payload)
    return encode_arch_inline_chain(chain, payload)


def _arch_header_len(class_off: int | None, chain: Sequence[tuple[str, int]]) -> int:
    if class_off is not None:
        return 16
    return sum(8 + 4 + len(name) + 1 + 2 for name, _ver in chain) + 8


def build_automation_track_payload(read_enabled: bool, write_enabled: bool, device_path: str) -> bytes:
    """Encode an ``MAutomationTrack v2`` payload (channel root ``type=2`` or sub-device ``type=7``)."""
    r_u16 = 1 if read_enabled else 0
    w_u16 = 1 if write_enabled else 0
    if not device_path:
        return struct.pack(">HHHQ", r_u16, w_u16, 2, 0)
    if not device_path.isascii() or "\x00" in device_path:
        raise CprValidationError(f"Automation device_path must be ASCII without NUL bytes, got {device_path!r}")
    return struct.pack(">HHH", r_u16, w_u16, 7) + encode_ascii_name(device_path) + struct.pack(">I", 0)


def build_param_events_bytes(
    points: Sequence[CprAutomationPoint],
    base_offset: int,
    *,
    mparamevent_cls: int | None = None,
    bezier_cls: int | None = None,
) -> tuple[bytes, int | None, int | None]:
    """Encode ``u32(point_count) + MParamEvent v3...`` (with optional rational Bézier) at *base_offset*."""
    ev_cls = mparamevent_cls
    bez_cls = bezier_cls
    parts: list[bytes] = [struct.pack(">I", len(points))]
    cur = base_offset + 4
    for pt in points:
        if ev_cls is None:
            ehdr = struct.pack(">Q", _CLASS_CHAIN_LEAF) + encode_ascii_name("MParamEvent") + struct.pack(">H", 3)
            ev_cls = cur
        else:
            ehdr = struct.pack(">Q", 0x8000000000000000 | ev_cls)
        if pt.bezier is None:
            ebody = struct.pack(">dfIH", float(pt.position_ticks), float(pt.value), 0, 0)
        else:
            bez = validate_curve_bezier(pt.bezier)
            bez_off = cur + len(ehdr) + 8 + 18
            bpay = struct.pack(">fff", float(bez.ctrl_x), float(bez.ctrl_y), float(bez.weight))
            if bez_cls is None:
                bbase = (
                    struct.pack(">Q", _CLASS_CHAIN_BASE)
                    + encode_ascii_name("MParamEventCurveBase")
                    + struct.pack(">H", 0)
                )
                bleaf = (
                    struct.pack(">Q", _CLASS_CHAIN_LEAF)
                    + encode_ascii_name("MParamEventCurveRationalBezier")
                    + struct.pack(">H", 0)
                )
                bez_cls = bez_off + len(bbase)
                bobj = bbase + bleaf + struct.pack(">Q", len(bpay)) + bpay
            else:
                bobj = encode_arch_classref(bez_cls, bpay)
            ebody = struct.pack(">dfIH", float(pt.position_ticks), float(pt.value), 0, 1) + bobj
        eobj = ehdr + struct.pack(">Q", len(ebody)) + ebody
        parts.append(eobj)
        cur += len(eobj)
    return b"".join(parts), ev_cls, bez_cls


def _encode_single_lane(
    lane: ResolvedAutomationLane,
    lane_start: int,
    ctx: AutomationClassOffsets,
    device_refs: dict[str, int],
) -> tuple[bytes, AutomationClassOffsets]:
    ev_cls = ctx.mautotrack_ev_class_off
    al_cls = ctx.mautolist_class_off
    at_cls = ctx.mautotrack_class_off
    lane_hdr_len = _arch_header_len(ev_cls, (("MAutomationTrackEvent", 1),))
    next_ev_cls = ev_cls if ev_cls is not None else lane_start
    prefix26 = struct.pack(">Hddd", 0, 0.0, _DEFAULT_TIMELINE_TICKS, 0.0)
    al_start = lane_start + lane_hdr_len + 26
    al_hdr_len = _arch_header_len(al_cls, (("MAutoListNode", 0),))
    next_al_cls = al_cls if al_cls is not None else al_start
    al_prefix = encode_arch_bom("") + struct.pack(">IQQ", 0, ctx.tempo_ref, ctx.sig_ref)
    pts_base = al_start + al_hdr_len + len(al_prefix)
    pts_bytes, next_pe_cls, next_bez_cls = build_param_events_bytes(
        lane.points, pts_base, mparamevent_cls=ctx.mparamevent_class_off, bezier_cls=ctx.bezier_class_off
    )
    al_obj = _arch_obj_or_ref(al_cls, (("MAutoListNode", 0),), al_prefix + pts_bytes)
    at_pos = al_start + len(al_obj) + 4
    if lane.device_path in device_refs:
        at_bytes = struct.pack(">Q", device_refs[lane.device_path])
        next_at_cls = at_cls
    else:
        at_pay = build_automation_track_payload(lane.read_enabled, lane.write_enabled, lane.device_path)
        at_hdr_len = _arch_header_len(at_cls, (("MAutomationTrack", 2),))
        device_refs[lane.device_path] = at_pos + at_hdr_len - 8
        at_bytes = _arch_obj_or_ref(at_cls, (("MAutomationTrack", 2),), at_pay)
        next_at_cls = at_cls if at_cls is not None else at_pos
    tail = (
        b"\x00\x00\x00\x00"
        + at_bytes
        + struct.pack(">I", lane.height_px)
        + b"\x00" * 18
        + struct.pack(">II", lane.param_id, lane.flags)
    )
    lane_obj = _arch_obj_or_ref(ev_cls, (("MAutomationTrackEvent", 1),), prefix26 + al_obj + tail)
    updated = replace(
        ctx,
        mautotrack_ev_class_off=next_ev_cls,
        mautolist_class_off=next_al_cls,
        mautotrack_class_off=next_at_cls,
        mparamevent_class_off=next_pe_cls,
        bezier_class_off=next_bez_cls,
    )
    return lane_obj, updated


def build_automation_node_with_refs(
    lanes: Sequence[ResolvedAutomationLane],
    *,
    expanded: bool,
    root_read: bool,
    root_write: bool,
    base_offset: int,
    ctx: AutomationClassOffsets,
) -> tuple[bytes, AutomationClassOffsets, dict[tuple[str, int], int]]:
    """Encode ``MAutomationNode v1`` at *base_offset* and return ``(bytes, updated_ctx, lane_obj_refs)``."""
    node_cls = ctx.mautonode_class_off
    node_hdr_len = _arch_header_len(node_cls, (("MAutomationNode", 1),))
    next_ctx = replace(ctx, mautonode_class_off=node_cls if node_cls is not None else base_offset)
    if not lanes:
        prefix = encode_arch_bom("Automation") + struct.pack(">IQQIH", 0, ctx.tempo_ref, ctx.sig_ref, 0, 0)
        at_pos = base_offset + node_hdr_len + len(prefix)
        at_pay = build_automation_track_payload(root_read, root_write, "")
        at_obj = _arch_obj_or_ref(next_ctx.mautotrack_class_off, (("MAutomationTrack", 2),), at_pay)
        if next_ctx.mautotrack_class_off is None:
            next_ctx = replace(next_ctx, mautotrack_class_off=at_pos)
        payload = prefix + at_obj + struct.pack(">H", 1 if expanded else 0)
        return _arch_obj_or_ref(node_cls, (("MAutomationNode", 1),), payload), next_ctx, {}

    emitted = list(lanes)
    if not any(ln.device_path == "" for ln in emitted):
        emitted.insert(
            0,
            ResolvedAutomationLane(
                device_path="",
                param_id=AUTO_PARAM_VOLUME,
                points=(),
                read_enabled=root_read,
                write_enabled=root_write,
                height_px=0,
                flags=0,
            ),
        )
    prefix = encode_arch_bom("Automation") + struct.pack(">IQQIH", 0, ctx.tempo_ref, ctx.sig_ref, 0, len(emitted))
    cur = base_offset + node_hdr_len + len(prefix)
    device_refs: dict[str, int] = {}
    lane_obj_refs: dict[tuple[str, int], int] = {}
    lane_blobs: list[bytes] = []
    for ln in emitted:
        lane_hdr_len = _arch_header_len(next_ctx.mautotrack_ev_class_off, (("MAutomationTrackEvent", 1),))
        lane_obj_refs[(ln.device_path, ln.param_id)] = cur + lane_hdr_len - 8
        blob, next_ctx = _encode_single_lane(ln, cur, next_ctx, device_refs)
        lane_blobs.append(blob)
        cur += len(blob)
    node_tail = struct.pack(">QH", device_refs[""], 1 if expanded else 0)
    payload = prefix + b"".join(lane_blobs) + node_tail
    return _arch_obj_or_ref(node_cls, (("MAutomationNode", 1),), payload), next_ctx, lane_obj_refs


def build_automation_node_bytes(
    lanes: Sequence[ResolvedAutomationLane],
    *,
    expanded: bool,
    root_read: bool,
    root_write: bool,
    base_offset: int,
    ctx: AutomationClassOffsets,
) -> tuple[bytes, AutomationClassOffsets]:
    """Encode a complete ``MAutomationNode v1`` at *base_offset* with exact class/back-ref offsets."""
    data, next_ctx, _refs = build_automation_node_with_refs(
        lanes,
        expanded=expanded,
        root_read=root_read,
        root_write=root_write,
        base_offset=base_offset,
        ctx=ctx,
    )
    return data, next_ctx
