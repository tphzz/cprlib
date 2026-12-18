"""Validated track automation patchers (create/replace lanes, clear lane, toggle R/W/visibility) (L3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import struct

from .._core.archive_codec import (
    ArchiveObjectHeader,
    build_archive_class_table,
    iter_archive_class_instances,
    read_arch_bom_str,
    read_arch_obj_or_ref,
    read_archive_object_header,
)
from .._core.automation import (
    AUTO_FLAG_BIPOLAR,
    AUTO_FLAG_DISCRETE,
    AUTO_FLAG_VISIBLE,
    AUTO_PARAM_MUTE,
    AUTO_PARAM_PAN_LR,
    AUTO_PARAM_PRE_GAIN,
    AUTO_PARAM_PRE_LOW_CUT_ON,
    AUTO_PARAM_SEND_LEVEL,
    AUTO_PARAM_SEND_ON,
    AUTO_PARAM_VOLUME,
    CprAutomationLaneSpec,
    DEFAULT_AUTOMATION_LANE_HEIGHT_PX,
    default_lane_flags_for_target,
    format_slot_subpath,
)
from .._core.models import (
    CprAutomationPoint,
    CprAutomationTarget,
    CprChannel,
    CprCorruptFileError,
    CprCurveBezier,
    CprHeaderInfo,
    CprNotFoundError,
    CprValidationError,
)
from .._core.units import resolve_height_px
from .._parsing.archive import ArchiveTrackSpan
from .._parsing.container import find_arch_section, verify_cpr_container
from .._parsing.mixer import extract_channels, iter_channel_record_blocks, parse_channel_from_records
from .._writing.archive import (
    ArchRelocationOp,
    collect_archive_objects,
    encode_arch_inline_chain,
    locate_track_id_map,
    splice_arrangement_bytes,
)
from .._writing.automation import (
    AutomationClassOffsets,
    ResolvedAutomationLane,
    build_automation_node_with_refs,
)
from .._writing.blueprints import resolve_class_context_before
from .document import replace_section_payload
from .tracks import load_verified_structure
from .window_view import patch_layout_track_heights, prune_layout_track_ids

_VCA_ALLOWED_KINDS: frozenset[str] = frozenset({"volume", "mute", "raw"})
_PROMOTABLE_AUTO_CHAINS: dict[str, tuple[tuple[str, int], ...]] = {
    "MAutomationNode": (("MAutomationNode", 1),),
    "MAutomationTrackEvent": (("MAutomationTrackEvent", 1),),
    "MAutoListNode": (("MAutoListNode", 0),),
    "MAutomationTrack": (("MAutomationTrack", 2),),
    "MParamEvent": (("MParamEvent", 3),),
    "MParamEventCurveRationalBezier": (("MParamEventCurveBase", 0), ("MParamEventCurveRationalBezier", 0)),
}


@dataclass(frozen=True)
class _ParsedLaneSpan:
    lane_oh: ArchiveObjectHeader
    device_path: str
    param_id: int
    points: tuple[CprAutomationPoint, ...]
    read_enabled: bool
    write_enabled: bool
    height_px: int
    flags: int
    at_pay_off: int | None
    height_off: int | None
    flags_off: int


@dataclass(frozen=True)
class _ParsedAutoNode:
    noh: ArchiveObjectHeader
    lanes: tuple[_ParsedLaneSpan, ...]
    expanded: bool
    expanded_off: int | None
    root_read: bool
    root_write: bool
    all_at_pay_offs: tuple[int, ...]


def _resolve_target_track(
    spans: tuple[ArchiveTrackSpan, ...],
    track_name: str,
    track_index: int | None,
) -> ArchiveTrackSpan:
    if not isinstance(track_name, str) or not track_name.strip():
        raise CprValidationError(f"track_name must be a non-empty string, got {track_name!r}")
    if track_index is not None and (isinstance(track_index, bool) or not isinstance(track_index, int) or track_index < 0):
        raise CprValidationError(f"track_index must be a non-negative integer, got {track_index!r}")
    needle = track_name.strip().casefold()
    if track_index is not None:
        if track_index >= len(spans):
            raise CprNotFoundError(f"Track index {track_index} out of range (0..{max(0, len(spans) - 1)})")
        sp = spans[track_index]
        if sp.name.casefold() != needle:
            raise CprValidationError(f"Track at index {track_index} is named {sp.name!r}, expected {track_name!r}")
        return sp
    matches = [sp for sp in spans if sp.name.casefold() == needle]
    if not matches:
        raise CprNotFoundError(f"Track not found: {track_name!r}")
    if len(matches) > 1:
        raise CprValidationError(
            f"Ambiguous track name {track_name!r} ({len(matches)} matches); pass track_index to disambiguate"
        )
    return matches[0]


def _channel_for_track_span(data: bytes, header: CprHeaderInfo, sp: ArchiveTrackSpan) -> CprChannel | None:
    """Resolve the channel strip directly from *sp*'s embedded records (or ``Devices`` for Output tracks)."""
    track_slice = data[sp.abs_payload_offset : sp.abs_end_offset]
    for idx, (off, name, recs) in enumerate(iter_channel_record_blocks(track_slice)):
        ch, _ = parse_channel_from_records(idx, sp.abs_payload_offset + off, name, recs, section_name="Arrangement1")
        return ch
    if sp.class_name == "MDeviceTrackEvent":
        needle = sp.name.casefold()
        for ch in extract_channels(data, header):
            if ch.channel_type in ("output", "input") and ch.name.casefold() == needle:
                return ch
    return None


def _resolve_target_wire(
    target: CprAutomationTarget,
    ch: CprChannel | None,
    track_name: str,
) -> tuple[str, int]:
    if ch is not None and ch.channel_type == "vca" and target.kind not in _VCA_ALLOWED_KINDS:
        raise CprValidationError(
            f"Target kind {target.kind!r} is not supported on VCA track {track_name!r}; allowed: volume, mute, raw"
        )
    if target.kind == "volume":
        return "", AUTO_PARAM_VOLUME
    if target.kind == "mute":
        return "", AUTO_PARAM_MUTE
    if target.kind == "pan":
        return "Panner", AUTO_PARAM_PAN_LR
    if target.kind == "pre_gain":
        return "InputFilter", AUTO_PARAM_PRE_GAIN
    if target.kind == "pre_low_cut_on":
        return "InputFilter", AUTO_PARAM_PRE_LOW_CUT_ON
    if target.kind == "send_level":
        assert target.slot_index is not None
        return format_slot_subpath("Sends", target.slot_index), AUTO_PARAM_SEND_LEVEL
    if target.kind == "send_on":
        assert target.slot_index is not None
        return format_slot_subpath("Sends", target.slot_index), AUTO_PARAM_SEND_ON
    if target.kind in ("insert_bypass", "insert_param"):
        assert target.slot_index is not None
        ins = next((i for i in (ch.inserts if ch is not None else ()) if i.slot_index == target.slot_index), None)
        if ins is None or not ins.id_string:
            raise CprNotFoundError(f"Track {track_name!r} has no populated insert in slot {target.slot_index}")
        dpath = f"{format_slot_subpath('Inserts', target.slot_index)}\\{ins.id_string}"
        if target.kind == "insert_bypass":
            if ins.bypass_tag is None:
                raise CprNotFoundError(
                    f"Insert {ins.plugin_name!r} in slot {target.slot_index} on track {track_name!r} has no BypassTag"
                )
            if isinstance(ins.bypass_tag, bool) or not (0 <= ins.bypass_tag <= 0xFFFF):
                raise CprValidationError(
                    f"Insert BypassTag must be in 0..65535, got {ins.bypass_tag!r} "
                    "(32-bit VST3 parameter IDs use sequential 16-bit automation tags via CprAutomationTarget.insert_param)"
                )
            return dpath, ins.bypass_tag << 16
        assert target.param_tag is not None
        return dpath, target.param_tag << 16
    if target.kind == "channel_eq_param":
        eq_id = ch.eq.id_string if (ch is not None and ch.eq is not None) else None
        if not eq_id:
            raise CprNotFoundError(f"Track {track_name!r} has no built-in Channel EQ StripFolder plugin instance")
        assert target.param_tag is not None
        return f"Strips\\Slot 3\\{eq_id}", target.param_tag << 16
    assert target.param_id is not None
    return target.device_path or "", target.param_id


def _decode_at_payload(arr: bytes, at_oh: ArchiveObjectHeader) -> tuple[bool, bool, str]:
    if at_oh.payload_size < 14:
        return False, False, ""
    r_u16, w_u16, ttype = struct.unpack_from(">HHH", arr, at_oh.payload_offset)
    dpath = ""
    if ttype == 7 and at_oh.payload_offset + 10 <= at_oh.end_offset:
        slen = int(struct.unpack_from(">I", arr, at_oh.payload_offset + 6)[0])
        if 1 <= slen <= at_oh.end_offset - (at_oh.payload_offset + 10):
            dpath = arr[at_oh.payload_offset + 10 : at_oh.payload_offset + 10 + slen].rstrip(b"\x00").decode("ascii", "replace")
    return bool(r_u16), bool(w_u16), dpath


def _skip_obj_or_ref(arr: bytes, pos: int | None, limit: int, ct: dict[int, tuple[str, int]]) -> int | None:
    if pos is None:
        return None
    _oh, _ref, nxt = read_arch_obj_or_ref(arr, pos, ct, limit)
    return None if nxt == pos else nxt


def _parse_lane_points(arr: bytes, al_oh: ArchiveObjectHeader, ct: dict[int, tuple[str, int]]) -> tuple[CprAutomationPoint, ...]:
    text, after_str = read_arch_bom_str(arr, al_oh.payload_offset, al_oh.end_offset)
    if text is None or after_str + 4 > al_oh.end_offset:
        return ()
    cur: int | None = after_str + 4
    for _ in range(2):
        cur = _skip_obj_or_ref(arr, cur, al_oh.end_offset, ct)
    if cur is None or cur + 4 > al_oh.end_offset:
        return ()
    pt_count = int(struct.unpack_from(">I", arr, cur)[0])
    cur += 4
    pts: list[CprAutomationPoint] = []
    for _ in range(min(pt_count, 500_000)):
        poh = read_archive_object_header(arr, cur, ct, limit=al_oh.end_offset)
        if poh is None:
            break
        if poh.class_name == "MParamEvent" and poh.payload_offset + 12 <= poh.end_offset:
            pos, val = struct.unpack_from(">df", arr, poh.payload_offset)
            bez: CprCurveBezier | None = None
            if poh.payload_offset + 18 < poh.end_offset and struct.unpack_from(">H", arr, poh.payload_offset + 16)[0] == 1:
                boh = read_archive_object_header(arr, poh.payload_offset + 18, ct, limit=poh.end_offset)
                if boh is not None and boh.class_name == "MParamEventCurveRationalBezier" and boh.payload_size >= 12:
                    cx, cy, wt = struct.unpack_from(">fff", arr, boh.payload_offset)
                    if math.isfinite(cx) and math.isfinite(cy) and math.isfinite(wt) and wt > 0.0:
                        bez = CprCurveBezier(float(cx), float(cy), float(wt))
            if math.isfinite(pos) and math.isfinite(val):
                pts.append(CprAutomationPoint(position_ticks=float(pos), value=float(val), bezier=bez))
        cur = poh.end_offset
    return tuple(pts)


def _parse_single_lane_span(
    arr: bytes,
    loh: ArchiveObjectHeader,
    ct: dict[int, tuple[str, int]],
    at_cache: dict[int, tuple[bool, bool, str, int]],
    all_at_offs: list[int],
) -> _ParsedLaneSpan | None:
    if loh.payload_offset + 26 > loh.end_offset:
        return None
    al = read_archive_object_header(arr, loh.payload_offset + 26, ct, limit=loh.end_offset)
    if al is None or al.class_name != "MAutoListNode" or loh.end_offset - al.end_offset < 8:
        return None
    pts = _parse_lane_points(arr, al, ct)
    flags_off = loh.end_offset - 4
    param_id, flags = struct.unpack_from(">II", arr, loh.end_offset - 8)
    r_en, w_en, dpath, at_pay_off, height_px, height_off = False, False, "", None, 0, None
    if al.end_offset + 12 <= loh.end_offset - 8:
        at_pos = al.end_offset + 4
        at_oh = read_archive_object_header(arr, at_pos, ct, limit=loh.end_offset - 8)
        if at_oh is not None and at_oh.class_name == "MAutomationTrack":
            r_en, w_en, dpath = _decode_at_payload(arr, at_oh)
            if at_oh.payload_size >= 4:
                at_pay_off = at_oh.payload_offset
                at_cache[at_oh.payload_offset - 8] = (r_en, w_en, dpath, at_pay_off)
                all_at_offs.append(at_pay_off)
            after_at = at_oh.end_offset
        else:
            ref = struct.unpack_from(">Q", arr, at_pos)[0]
            if ref in at_cache:
                r_en, w_en, dpath, at_pay_off = at_cache[ref]
            after_at = at_pos + 8
        if after_at + 4 <= loh.end_offset - 8:
            height_off = after_at
            height_px = int(struct.unpack_from(">I", arr, height_off)[0])
    return _ParsedLaneSpan(
        lane_oh=loh,
        device_path=dpath,
        param_id=int(param_id),
        points=pts,
        read_enabled=r_en,
        write_enabled=w_en,
        height_px=height_px,
        flags=int(flags),
        at_pay_off=at_pay_off,
        height_off=height_off,
        flags_off=flags_off,
    )


def _locate_track_auto_node(
    arr: bytes,
    sp: ArchiveTrackSpan,
    arr_payload_off: int,
    ct: dict[int, tuple[str, int]],
) -> _ParsedAutoNode:
    rel_s = sp.abs_payload_offset - arr_payload_off
    rel_e = sp.abs_end_offset - arr_payload_off
    noh = next(iter_archive_class_instances(arr, ct, "MAutomationNode", rel_s, rel_e), None)
    if noh is None:
        raise CprValidationError(f"Track {sp.name!r} ({sp.class_name}) does not contain an MAutomationNode")
    text, after_str = read_arch_bom_str(arr, noh.payload_offset, noh.end_offset)
    if text is None or after_str + 4 > noh.end_offset:
        raise CprCorruptFileError(f"Truncated MAutomationNode header on track {sp.name!r}")
    cur: int | None = after_str + 4
    for _ in range(2):
        cur = _skip_obj_or_ref(arr, cur, noh.end_offset, ct)
    if cur is None or cur + 6 > noh.end_offset:
        raise CprCorruptFileError(f"Truncated MAutomationNode lane header on track {sp.name!r}")
    lane_count = int(struct.unpack_from(">H", arr, cur + 4)[0])
    if lane_count > 2048:
        raise CprCorruptFileError(f"Unsupported MAutomationNode lane_count {lane_count} on track {sp.name!r}")
    cur += 6
    at_cache: dict[int, tuple[bool, bool, str, int]] = {}
    all_at_offs: list[int] = []
    lanes: list[_ParsedLaneSpan] = []
    for idx in range(lane_count):
        loh = read_archive_object_header(arr, cur, ct, limit=noh.end_offset)
        if loh is None or loh.class_name != "MAutomationTrackEvent":
            raise CprCorruptFileError(f"Truncated or invalid automation lane {idx} on track {sp.name!r}")
        parsed = _parse_single_lane_span(arr, loh, ct, at_cache, all_at_offs)
        if parsed is None:
            raise CprCorruptFileError(f"Malformed MAutomationTrackEvent {idx} on track {sp.name!r}")
        lanes.append(parsed)
        cur = loh.end_offset
    expanded, expanded_off, root_read, root_write = False, None, False, False
    at_tail = read_archive_object_header(arr, cur, ct, limit=noh.end_offset)
    if at_tail is not None and at_tail.class_name == "MAutomationTrack":
        root_read, root_write, _ = _decode_at_payload(arr, at_tail)
        if at_tail.payload_size >= 4:
            all_at_offs.append(at_tail.payload_offset)
        if at_tail.end_offset + 2 <= noh.end_offset:
            expanded_off = at_tail.end_offset
            expanded = bool(struct.unpack_from(">H", arr, expanded_off)[0])
    elif cur + 10 <= noh.end_offset:
        root_ref, exp_u16 = struct.unpack_from(">QH", arr, cur)
        if root_ref in at_cache:
            root_read, root_write, _, _ = at_cache[root_ref]
        expanded_off = cur + 8
        expanded = bool(exp_u16)
    return _ParsedAutoNode(noh, tuple(lanes), expanded, expanded_off, root_read, root_write, tuple(all_at_offs))


def _promote_later_auto_classrefs(arr: bytes, del_end: int, to_promote: dict[int, str]) -> bytes:
    for old_off in sorted(to_promote):
        chain = _PROMOTABLE_AUTO_CHAINS[to_promote[old_off]]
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
            arr, ArchRelocationOp(start=first.header_offset, end=first.header_offset + 8, replacement=inline_hdr)
        )
        new_cls_off = first.header_offset + (len(encode_arch_inline_chain((chain[0],), b"")) - 8 if len(chain) == 2 else 0)
        if len(hits) > 1:
            patched = bytearray(arr)
            for later in hits[1:]:
                struct.pack_into(">Q", patched, later.header_offset + delta, 0x8000000000000000 | new_cls_off)
            arr = bytes(patched)
    return arr


def demote_later_inline_auto_classes_with_edits(
    arr: bytes,
    after_end: int,
    introduced: Sequence[tuple[str, int]],
) -> tuple[bytes, list[tuple[int, int]]]:
    """Demote later inline automation class headers and return ``(arr, [(hdr_start, neg_delta), ...])``."""
    edits: list[tuple[int, int]] = []
    for cname, target_cls_off in introduced:
        chain = _PROMOTABLE_AUTO_CHAINS[cname]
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
            edits.append((hdr_start, 8 - (hdr_end - hdr_start)))
    return arr, edits


def demote_later_inline_auto_classes(arr: bytes, after_end: int, introduced: Sequence[tuple[str, int]]) -> bytes:
    """Demote later inline automation class headers into 8-byte classrefs targeting *introduced* definitions."""
    arr, _edits = demote_later_inline_auto_classes_with_edits(arr, after_end, introduced)
    return arr


def _splice_rebuilt_auto_node(
    arr: bytes,
    node: _ParsedAutoNode,
    lanes: Sequence[ResolvedAutomationLane],
    *,
    expanded: bool,
    root_read: bool,
    root_write: bool,
) -> tuple[bytes, dict[tuple[str, int], int]]:
    del_start, del_end = node.noh.header_offset, node.noh.end_offset
    ct = build_archive_class_table(arr)
    base_ctx = resolve_class_context_before(arr, del_start)
    auto_ctx = AutomationClassOffsets(
        tempo_ref=base_ctx.tempo_ref,
        sig_ref=base_ctx.sig_ref,
        mautonode_class_off=base_ctx.mautonode_class_off,
        mautotrack_ev_class_off=base_ctx.mautotrack_ev_class_off,
        mautolist_class_off=base_ctx.mautolist_class_off,
        mautotrack_class_off=base_ctx.mautotrack_class_off,
        mparamevent_class_off=base_ctx.mparamevent_class_off,
        bezier_class_off=base_ctx.volcurve_bezier_class_off,
    )
    new_bytes, out_ctx, new_lane_refs = build_automation_node_with_refs(
        lanes, expanded=expanded, root_read=root_read, root_write=root_write, base_offset=del_start, ctx=auto_ctx
    )
    old_by_name = {
        "MAutomationNode": auto_ctx.mautonode_class_off,
        "MAutomationTrackEvent": auto_ctx.mautotrack_ev_class_off,
        "MAutoListNode": auto_ctx.mautolist_class_off,
        "MAutomationTrack": auto_ctx.mautotrack_class_off,
        "MParamEvent": auto_ctx.mparamevent_class_off,
        "MParamEventCurveRationalBezier": auto_ctx.bezier_class_off,
    }
    new_by_name = {
        "MAutomationNode": out_ctx.mautonode_class_off,
        "MAutomationTrackEvent": out_ctx.mautotrack_ev_class_off,
        "MAutoListNode": out_ctx.mautolist_class_off,
        "MAutomationTrack": out_ctx.mautotrack_class_off,
        "MParamEvent": out_ctx.mparamevent_class_off,
        "MParamEventCurveRationalBezier": out_ctx.bezier_class_off,
    }
    class_remaps: list[tuple[int, int]] = []
    to_promote: dict[int, str] = {}
    for off, (cname, _v) in ct.items():
        if del_start <= off < del_end and cname in _PROMOTABLE_AUTO_CHAINS:
            rep = new_by_name[cname]
            if rep is not None:
                class_remaps.append((off, rep))
            else:
                to_promote[off] = cname
    if to_promote:
        arr = _promote_later_auto_classrefs(arr, del_end, to_promote)
    ref_remaps: list[tuple[int, int]] = []
    for old_ln in node.lanes:
        key = (old_ln.device_path, old_ln.param_id)
        if key in new_lane_refs:
            ref_remaps.append((old_ln.lane_oh.payload_offset - 8, new_lane_refs[key]))
    relocated = splice_arrangement_bytes(
        arr,
        ArchRelocationOp(
            start=del_start,
            end=del_end,
            replacement=new_bytes,
            class_remaps=tuple(class_remaps),
            ref_remaps=tuple(ref_remaps),
        ),
    )
    introduced = [
        (cname, new_off)
        for cname, new_off in new_by_name.items()
        if old_by_name[cname] is None and new_off is not None
    ]
    if introduced:
        relocated = demote_later_inline_auto_classes(relocated, del_start + len(new_bytes), introduced)
    return relocated, new_lane_refs


def _normalize_lane_specs(
    lanes: CprAutomationLaneSpec | Sequence[CprAutomationLaneSpec],
) -> tuple[CprAutomationLaneSpec, ...]:
    if isinstance(lanes, CprAutomationLaneSpec):
        return (lanes,)
    if isinstance(lanes, (str, bytes, bytearray)) or not isinstance(lanes, Sequence):
        raise CprValidationError(f"lanes must be a CprAutomationLaneSpec or sequence thereof, got {type(lanes).__name__}")
    if not lanes:
        raise CprValidationError("lanes must not be empty; use patch_automation_state for state-only updates")
    for idx, item in enumerate(lanes):
        if not isinstance(item, CprAutomationLaneSpec):
            raise CprValidationError(f"lanes[{idx}] must be a CprAutomationLaneSpec, got {type(item).__name__}")
    return tuple(lanes)


def _validate_and_resolve_specs(
    specs: Sequence[CprAutomationLaneSpec],
    ch: CprChannel | None,
    track_name: str,
) -> tuple[list[tuple[str, int, CprAutomationLaneSpec]], dict[str, bool], dict[str, bool]]:
    resolved: list[tuple[str, int, CprAutomationLaneSpec]] = []
    seen: set[tuple[str, int]] = set()
    dev_read: dict[str, bool] = {}
    dev_write: dict[str, bool] = {}
    for spec in specs:
        dpath, pid = _resolve_target_wire(spec.target, ch, track_name)
        key = (dpath, pid)
        if key in seen:
            raise CprValidationError(f"Duplicate automation target in lanes: {spec.target!r}")
        seen.add(key)
        if spec.read_enabled is not None:
            if dpath in dev_read and dev_read[dpath] != spec.read_enabled:
                raise CprValidationError(f"Conflicting read_enabled values for shared sub-device {dpath!r}")
            dev_read[dpath] = spec.read_enabled
        if spec.write_enabled is not None:
            if dpath in dev_write and dev_write[dpath] != spec.write_enabled:
                raise CprValidationError(f"Conflicting write_enabled values for shared sub-device {dpath!r}")
            dev_write[dpath] = spec.write_enabled
        resolved.append((dpath, pid, spec))
    return resolved, dev_read, dev_write


def _merge_specs_with_existing(
    existing: _ParsedAutoNode,
    specs: Sequence[CprAutomationLaneSpec],
    ch: CprChannel | None,
    track_name: str,
) -> tuple[list[ResolvedAutomationLane], bool, bool]:
    resolved_incoming, dev_read, dev_write = _validate_and_resolve_specs(specs, ch, track_name)
    existing_by_key = {(ln.device_path, ln.param_id): ln for ln in existing.lanes}
    existing_dev_rw: dict[str, tuple[bool, bool]] = {"": (existing.root_read, existing.root_write)}
    for ln in existing.lanes:
        existing_dev_rw.setdefault(ln.device_path, (ln.read_enabled, ln.write_enabled))

    activated_devs: set[str] = {
        dp
        for dp, pid, sp in resolved_incoming
        if sp.points and ((dp, pid) not in existing_by_key or not existing_by_key[(dp, pid)].points)
    }
    all_devs = set(existing_dev_rw) | {dp for dp, _pid, _sp in resolved_incoming}
    subdev_rw: dict[str, tuple[bool, bool]] = {}
    for dp in all_devs:
        if dp == "":
            continue
        cur_r, cur_w = existing_dev_rw.get(dp, (False, False))
        eff_r = dev_read[dp] if dp in dev_read else (True if dp in activated_devs else cur_r)
        eff_w = dev_write[dp] if dp in dev_write else cur_w
        subdev_rw[dp] = (eff_r, eff_w)
    any_activated_read = any(
        dev_read.get(dp, True) for dp in activated_devs
    ) or any(val for val in dev_read.values())
    root_r = dev_read[""] if "" in dev_read else (True if any_activated_read else existing.root_read)
    root_w = dev_write[""] if "" in dev_write else existing.root_write
    subdev_rw[""] = (root_r, root_w)

    incoming_by_key = {(dp, pid): sp for dp, pid, sp in resolved_incoming}

    def _build_resolved(dp: str, pid: int, sp: CprAutomationLaneSpec) -> ResolvedAutomationLane:
        prev = existing_by_key.get((dp, pid))
        eff_r, eff_w = subdev_rw[dp]
        def_disc, def_bip = default_lane_flags_for_target(sp.target)
        disc = sp.discrete if sp.discrete is not None else (bool(prev.flags & AUTO_FLAG_DISCRETE) if prev else def_disc)
        bip = sp.bipolar if sp.bipolar is not None else (bool(prev.flags & AUTO_FLAG_BIPOLAR) if prev else def_bip)
        vis = sp.visible if sp.visible is not None else bool(sp.points)
        height = sp.height_px if sp.height_px is not None else (
            prev.height_px if (prev is not None and vis and prev.height_px > 0) else (DEFAULT_AUTOMATION_LANE_HEIGHT_PX if vis else 0)
        )
        flags = (AUTO_FLAG_DISCRETE if disc else 0) | (AUTO_FLAG_BIPOLAR if bip else 0) | (AUTO_FLAG_VISIBLE if vis else 0)
        return ResolvedAutomationLane(dp, pid, sp.points, eff_r, eff_w, height, flags)

    merged: list[ResolvedAutomationLane] = []
    for prev in existing.lanes:
        key = (prev.device_path, prev.param_id)
        if key in incoming_by_key:
            merged.append(_build_resolved(prev.device_path, prev.param_id, incoming_by_key[key]))
        else:
            r_val, w_val = subdev_rw[prev.device_path]
            merged.append(ResolvedAutomationLane(prev.device_path, prev.param_id, prev.points, r_val, w_val, prev.height_px, prev.flags))
    for dp, pid, sp in resolved_incoming:
        if (dp, pid) not in existing_by_key:
            merged.append(_build_resolved(dp, pid, sp))
    return merged, root_r, root_w


def _tids_for_lane_refs(arr: bytes, lane_refs: set[int]) -> list[int]:
    if not lane_refs:
        return []
    try:
        _off, _end, entries = locate_track_id_map(arr, build_archive_class_table(arr))
    except CprNotFoundError:
        return []
    return [tid for tid, ref in entries if ref in lane_refs]


def _verify_and_return(result: bytes) -> bytes:
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


def _sync_patched_automation_layouts(
    result: bytes,
    relocated_arr: bytes,
    merged: Sequence[ResolvedAutomationLane],
    new_lane_refs: dict[tuple[str, int], int],
    *,
    expanded: bool,
) -> bytes:
    try:
        _off, _end, entries = locate_track_id_map(relocated_arr, build_archive_class_table(relocated_arr))
    except CprNotFoundError:
        return result
    ref_to_tid = {ref: tid for tid, ref in entries}
    dead_tids: list[int] = []
    height_updates: dict[int, int] = {}
    for ln in merged:
        lref = new_lane_refs.get((ln.device_path, ln.param_id))
        tid = ref_to_tid.get(lref) if lref is not None else None
        if tid is None:
            continue
        if not expanded or not (ln.flags & AUTO_FLAG_VISIBLE):
            dead_tids.append(tid)
        elif ln.height_px > 0:
            height_updates[tid] = ln.height_px
    if dead_tids:
        result = prune_layout_track_ids(result, dead_tids)
    if height_updates:
        result = patch_layout_track_heights(result, height_updates)
    return result


def patch_automation(
    data: bytes,
    track_name: str,
    lanes: CprAutomationLaneSpec | Sequence[CprAutomationLaneSpec],
    *,
    expanded: bool | None = None,
    track_index: int | None = None,
) -> bytes:
    """Create or replace one or more track automation lanes in a single ``ARCH`` relocation pass."""
    specs = _normalize_lane_specs(lanes)
    if expanded is not None and not isinstance(expanded, bool):
        raise CprValidationError(f"expanded must be bool or None, got {expanded!r}")
    header, track_spans, _ = load_verified_structure(data, "patch_automation")
    sp = _resolve_target_track(track_spans, track_name, track_index)
    arr_sec = find_arch_section(header, "Arrangement1")
    if arr_sec is None:
        raise CprNotFoundError("Project is missing Arrangement1 section")
    arr_idx = header.sections.index(arr_sec)
    arr = data[arr_sec.payload_offset : arr_sec.end_offset]
    ct = build_archive_class_table(arr)
    node = _locate_track_auto_node(arr, sp, arr_sec.payload_offset, ct)
    ch = _channel_for_track_span(data, header, sp)
    merged, root_r, root_w = _merge_specs_with_existing(node, specs, ch, sp.name)
    eff_expanded = expanded if expanded is not None else (node.expanded or any(bool(ln.flags & AUTO_FLAG_VISIBLE) for ln in merged))
    relocated, new_lane_refs = _splice_rebuilt_auto_node(
        arr, node, merged, expanded=eff_expanded, root_read=root_r, root_write=root_w
    )
    result = replace_section_payload(data, arr_idx, relocated)
    result = _sync_patched_automation_layouts(result, relocated, merged, new_lane_refs, expanded=eff_expanded)
    return _verify_and_return(result)


def clear_automation_lane(
    data: bytes,
    track_name: str,
    target: CprAutomationTarget,
    *,
    track_index: int | None = None,
) -> bytes:
    """Clear breakpoints, hide lane (``flags=0, height=0``), and prune its layout row (Cubase Remove Parameter)."""
    if not isinstance(target, CprAutomationTarget):
        raise CprValidationError(f"target must be a CprAutomationTarget, got {type(target).__name__}")
    header, track_spans, _ = load_verified_structure(data, "clear_automation_lane")
    sp = _resolve_target_track(track_spans, track_name, track_index)
    arr_sec = find_arch_section(header, "Arrangement1")
    if arr_sec is None:
        raise CprNotFoundError("Project is missing Arrangement1 section")
    arr_idx = header.sections.index(arr_sec)
    arr = data[arr_sec.payload_offset : arr_sec.end_offset]
    ct = build_archive_class_table(arr)
    node = _locate_track_auto_node(arr, sp, arr_sec.payload_offset, ct)
    ch = _channel_for_track_span(data, header, sp)
    try:
        dpath, pid = _resolve_target_wire(target, ch, sp.name)
    except CprNotFoundError:
        return data
    match = next((ln for ln in node.lanes if ln.device_path == dpath and ln.param_id == pid), None)
    if match is None:
        return data
    dead_tids = _tids_for_lane_refs(arr, {match.lane_oh.payload_offset - 8})
    if not match.points and match.flags == 0 and match.height_px == 0 and not dead_tids:
        return data
    rebuilt: list[ResolvedAutomationLane] = []
    for ln in node.lanes:
        if ln is match:
            rebuilt.append(ResolvedAutomationLane(ln.device_path, ln.param_id, (), ln.read_enabled, ln.write_enabled, 0, 0))
        else:
            rebuilt.append(ResolvedAutomationLane(ln.device_path, ln.param_id, ln.points, ln.read_enabled, ln.write_enabled, ln.height_px, ln.flags))
    relocated, _refs = _splice_rebuilt_auto_node(
        arr, node, rebuilt, expanded=node.expanded, root_read=node.root_read, root_write=node.root_write
    )
    result = replace_section_payload(data, arr_idx, relocated)
    if dead_tids:
        result = prune_layout_track_ids(result, dead_tids)
    return _verify_and_return(result)


def _validate_state_args(
    read_enabled: bool | None,
    write_enabled: bool | None,
    expanded: bool | None,
    target: CprAutomationTarget | None,
    visible: bool | None,
    height_px: int | None,
    height_rows: float | int | None,
) -> int | None:
    if all(v is None for v in (read_enabled, write_enabled, expanded, visible, height_px, height_rows)):
        raise CprValidationError(
            "At least one of read_enabled, write_enabled, expanded, visible, height_rows, or height_px must be set"
        )
    for label, val in (("read_enabled", read_enabled), ("write_enabled", write_enabled), ("expanded", expanded), ("visible", visible)):
        if val is not None and not isinstance(val, bool):
            raise CprValidationError(f"{label} must be bool or None, got {val!r}")
    if target is not None and not isinstance(target, CprAutomationTarget):
        raise CprValidationError(f"target must be a CprAutomationTarget or None, got {type(target).__name__}")
    if target is None and (visible is not None or height_px is not None or height_rows is not None):
        raise CprValidationError("visible, height_rows, and height_px require an explicit target")
    try:
        resolved_h = resolve_height_px(height_rows=height_rows, height_px=height_px, default_px=None, allow_zero=True)
    except ValueError as exc:
        raise CprValidationError(str(exc)) from exc
    if visible is False and resolved_h is not None and resolved_h != 0:
        raise CprValidationError(f"height must be 0 or None when visible=False, got {resolved_h!r}")
    if visible is True and resolved_h == 0:
        raise CprValidationError("height_px must be > 0 when visible=True; pass visible=False to hide")
    return resolved_h


def _write_rw_at(buf: bytearray, abs_off: int, read_enabled: bool | None, write_enabled: bool | None) -> None:
    if read_enabled is not None:
        struct.pack_into(">H", buf, abs_off, 1 if read_enabled else 0)
    if write_enabled is not None:
        struct.pack_into(">H", buf, abs_off + 2, 1 if write_enabled else 0)


def _apply_targeted_lane_state(
    buf: bytearray,
    base: int,
    match: _ParsedLaneSpan,
    label: str,
    *,
    read_enabled: bool | None,
    write_enabled: bool | None,
    visible: bool | None,
    resolved_h: int | None,
) -> tuple[bool, int | None]:
    eff_vis = visible if visible is not None else bool(match.flags & AUTO_FLAG_VISIBLE)
    if eff_vis and resolved_h == 0:
        raise CprValidationError(f"height_px must be > 0 while automation lane {label} is visible; pass visible=False to hide")
    if not eff_vis and resolved_h is not None and resolved_h != 0:
        raise CprValidationError(f"height must be 0 or None while automation lane {label} is hidden; pass visible=True to show")
    if read_enabled is not None or write_enabled is not None:
        if match.at_pay_off is None:
            raise CprCorruptFileError(f"Automation lane {label} has no writable MAutomationTrack")
        _write_rw_at(buf, base + match.at_pay_off, read_enabled, write_enabled)
    hide_lane = False
    if visible is not None:
        new_flags = (match.flags | AUTO_FLAG_VISIBLE) if visible else (match.flags & ~AUTO_FLAG_VISIBLE)
        struct.pack_into(">I", buf, base + match.flags_off, new_flags)
        hide_lane = not visible
    eff_h = resolved_h if resolved_h is not None else (
        0 if visible is False else (DEFAULT_AUTOMATION_LANE_HEIGHT_PX if (visible is True and match.height_px == 0) else None)
    )
    if eff_h is not None:
        if match.height_off is None:
            if resolved_h is not None:
                raise CprCorruptFileError(f"Automation lane {label} has no writable height_px field")
        else:
            struct.pack_into(">I", buf, base + match.height_off, eff_h)
    return hide_lane, eff_h


def patch_automation_state(
    data: bytes,
    track_name: str,
    *,
    read_enabled: bool | None = None,
    write_enabled: bool | None = None,
    expanded: bool | None = None,
    target: CprAutomationTarget | None = None,
    visible: bool | None = None,
    height_rows: float | int | None = None,
    height_px: int | None = None,
    track_index: int | None = None,
) -> bytes:
    """Update automation R/W, track expansion, or per-lane visibility/height in-place (zero ``ARCH`` shifts)."""
    resolved_h = _validate_state_args(read_enabled, write_enabled, expanded, target, visible, height_px, height_rows)
    header, track_spans, _ = load_verified_structure(data, "patch_automation_state")
    sp = _resolve_target_track(track_spans, track_name, track_index)
    arr_sec = find_arch_section(header, "Arrangement1")
    if arr_sec is None:
        raise CprNotFoundError("Project is missing Arrangement1 section")
    arr = data[arr_sec.payload_offset : arr_sec.end_offset]
    node = _locate_track_auto_node(arr, sp, arr_sec.payload_offset, build_archive_class_table(arr))
    buf = bytearray(data)
    base = arr_sec.payload_offset
    dead_refs: set[int] = set()
    resized_lane: tuple[int, int] | None = None

    if target is None:
        if (read_enabled is not None or write_enabled is not None) and not node.all_at_pay_offs:
            raise CprCorruptFileError(f"MAutomationNode on track {sp.name!r} has no writable MAutomationTrack")
        for at_off in node.all_at_pay_offs:
            _write_rw_at(buf, base + at_off, read_enabled, write_enabled)
    else:
        ch = _channel_for_track_span(data, header, sp)
        dpath, pid = _resolve_target_wire(target, ch, sp.name)
        match = next((ln for ln in node.lanes if ln.device_path == dpath and ln.param_id == pid), None)
        if match is None:
            raise CprNotFoundError(f"Automation lane {target!r} not found on track {sp.name!r}")
        hide_lane, eff_h = _apply_targeted_lane_state(
            buf,
            base,
            match,
            f"{target!r} on {sp.name!r}",
            read_enabled=read_enabled,
            write_enabled=write_enabled,
            visible=visible,
            resolved_h=resolved_h,
        )
        lane_ref = match.lane_oh.payload_offset - 8
        if hide_lane:
            dead_refs.add(lane_ref)
        elif eff_h is not None and eff_h > 0:
            resized_lane = (lane_ref, eff_h)

    if expanded is not None:
        if node.expanded_off is None:
            raise CprCorruptFileError(f"MAutomationNode on track {sp.name!r} has no writable expanded flag")
        struct.pack_into(">H", buf, base + node.expanded_off, 1 if expanded else 0)
        if not expanded:
            dead_refs.update(ln.lane_oh.payload_offset - 8 for ln in node.lanes)

    result = bytes(buf)
    dead_tids = _tids_for_lane_refs(arr, dead_refs)
    if dead_tids:
        result = prune_layout_track_ids(result, dead_tids)
    elif resized_lane is not None:
        resized_tids = _tids_for_lane_refs(arr, {resized_lane[0]})
        if resized_tids:
            result = patch_layout_track_heights(result, {tid: resized_lane[1] for tid in resized_tids})
    return _verify_and_return(result)
