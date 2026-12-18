"""Mixer channel strip extraction from Cubase/Nuendo ``.cpr`` named records (L2R)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math
import re

from .._core.codec import (
    CHANNEL_ANCHOR,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_INT64,
    encode_ascii_name,
)
from .._core.format_tables import CHANNEL_TYPE_LABELS, PRE_FILTER_SLOPE_TO_DB
from .._core.models import (
    CprChannel,
    CprChannelEq,
    CprDirectRouting,
    CprDirectRoutingSlot,
    CprEqBand,
    CprError,
    CprHeaderInfo,
    CprInsert,
    CprLinkGroup,
    CprPreFilter,
    CprRecord,
    CprSend,
)
from .._core.plugin_codecs import VST3_UID_CHANNEL_EQ
from .._core.units import db_to_linear_gain, panner_blob_to_pan, pre_gain_raw_to_db, raw_volume_to_db
from .container import find_arch_section
from .plugins import (
    classify_and_detect_bypass,
    decode_steinberg_param_table,
    insert_state_hash,
)
from .records import (
    child_blob,
    child_object,
    child_string,
    find_child,
    parse_record,
    parse_record_sequence,
    record_to_dict,
)


def _finite_float(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if math.isfinite(fval):
            return fval
    return None


def _int_val(val: object) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    return None


def _parse_volume(byname: dict[str, CprRecord]) -> tuple[float | None, float | None, float | None]:
    vol = child_object(byname.get("Volume"))
    if vol is None:
        return None, None, None
    anchor_rec = find_child(vol, "AnchorValue")
    raw_rec = find_child(vol, "Value")
    raw_val = _finite_float(raw_rec.value) if raw_rec is not None else None
    vol_db: float | None = None
    anchor_val = _finite_float(anchor_rec.value) if anchor_rec is not None else None
    if anchor_val is not None:
        vol_db = round(anchor_val, 3)
    elif raw_val is not None:
        computed = raw_volume_to_db(raw_val)
        if computed is not None:
            vol_db = round(computed, 3)
    vol_lin: float | None = None
    if vol_db is not None:
        try:
            vol_lin = round(db_to_linear_gain(vol_db), 5)
        except ValueError:
            vol_db = None
            vol_lin = None
    return vol_db, vol_lin, raw_val


def _parse_pan(byname: dict[str, CprRecord]) -> tuple[float | None, float | None, float | None]:
    pan_obj = child_object(byname.get("Panner"))
    if pan_obj is None:
        return None, None, None
    blob = child_blob(find_child(pan_obj, "audioComponent"))
    if blob is None:
        return None, None, None
    return panner_blob_to_pan(blob) or (None, None, None)


def _extract_strip_eq_id_string(byname: dict[str, CprRecord]) -> str | None:
    strip_obj = child_object(byname.get("StripFolder"))
    if strip_obj is None:
        return None
    slot_rec = find_child(strip_obj, "Slot")
    if (
        slot_rec is None
        or slot_rec.type_code != REC_TYPE_CONTAINER
        or slot_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
    ):
        return None
    for group in slot_rec.value:
        plug_obj = child_object(find_child(group, "Plugin"))
        if plug_obj is None:
            continue
        if _extract_plugin_uid(plug_obj) == VST3_UID_CHANNEL_EQ:
            id_str = child_string(find_child(plug_obj, "IDString"))
            if id_str:
                return id_str
    return None


def _parse_eq(byname: dict[str, CprRecord]) -> CprChannelEq | None:
    eq_obj = child_object(byname.get("EQ"))
    eq_id_string = _extract_strip_eq_id_string(byname)
    if eq_obj is None:
        return CprChannelEq(id_string=eq_id_string) if eq_id_string is not None else None
    bypass_rec = find_child(eq_obj, "Bypass")
    bypass = bool(bypass_rec.value) if bypass_rec is not None else False
    band_rec = find_child(eq_obj, "Band")
    bands: list[CprEqBand] = []
    if (
        band_rec is not None
        and band_rec.type_code == REC_TYPE_CONTAINER
        and band_rec.subtype_code == REC_SUBTYPE_RECORD_ARRAY
    ):
        for idx, group in enumerate(band_rec.value):
            by_k = {r.name: r.value for r in group}
            bands.append(
                CprEqBand(
                    index=idx,
                    enabled=bool(by_k.get("Enable", False)),
                    type_code=_int_val(by_k.get("Type")),
                    gain_db=_finite_float(by_k.get("Gain")),
                    freq_hz=_finite_float(by_k.get("Freq")),
                    q_raw=_finite_float(by_k.get("Q")),
                )
            )
    return CprChannelEq(bypass=bypass, bands=tuple(bands), id_string=eq_id_string)


def _parse_send_level_db(vol_obj: tuple[CprRecord, ...] | None, level_raw: float | None) -> float | None:
    if vol_obj is not None:
        anchor_rec = find_child(vol_obj, "AnchorValue")
        anchor_val = _finite_float(anchor_rec.value) if anchor_rec is not None else None
        if anchor_val is not None:
            return round(anchor_val, 3)
    if level_raw is not None:
        computed = raw_volume_to_db(level_raw)
        if computed is not None:
            return round(computed, 3)
    return None


def _numeric_flag(rec: CprRecord | None) -> bool:
    if rec is None or isinstance(rec.value, bool):
        return False
    if isinstance(rec.value, int):
        return rec.value != 0
    if isinstance(rec.value, float):
        return math.isfinite(rec.value) and rec.value != 0.0
    return False


def _parse_sends(byname: dict[str, CprRecord]) -> tuple[CprSend, ...]:
    sf_obj = child_object(byname.get("SendFolder"))
    if sf_obj is None:
        return ()
    folder_bypassed = _numeric_flag(find_child(sf_obj, "Bypass"))
    slot_rec = find_child(sf_obj, "Slot")
    if (
        slot_rec is None
        or slot_rec.type_code != REC_TYPE_CONTAINER
        or slot_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
    ):
        return ()
    sends: list[CprSend] = []
    for idx, group in enumerate(slot_rec.value):
        by_k: dict[str, CprRecord] = {}
        for rec in group:
            by_k.setdefault(rec.name, rec)
        on_rec = by_k.get("On")
        old_on_rec = by_k.get("OldOn")
        # Modern Cubase uses 'On' (omitted when off); legacy format uses 'OldOn' when not folder-bypassed.
        enabled = _numeric_flag(on_rec) if on_rec is not None else (not folder_bypassed and _numeric_flag(old_on_rec))
        pre_fader = _numeric_flag(by_k.get("Pre"))
        out_obj = child_object(by_k.get("Output"))
        dst_rec = find_child(out_obj, "Value") if out_obj is not None else None
        dest_id: int | str | None = None
        if dst_rec is not None:
            if isinstance(dst_rec.value, int) and not isinstance(dst_rec.value, bool):
                dest_id = dst_rec.value if dst_rec.value > 0 else None
            elif isinstance(dst_rec.value, str) and dst_rec.value:
                dest_id = dst_rec.value
        if not enabled and dest_id is None:
            continue
        vol_obj = child_object(by_k.get("Volume"))
        lvl_rec = find_child(vol_obj, "Value") if vol_obj is not None else None
        level_raw = _finite_float(lvl_rec.value) if lvl_rec is not None else None
        level_db = _parse_send_level_db(vol_obj, level_raw)
        sends.append(
            CprSend(
                slot_index=idx,
                enabled=enabled,
                pre_fader=pre_fader,
                level_db=level_db,
                level_raw=level_raw,
                destination_id=dest_id,
            )
        )
    return tuple(sends)


def _extract_bus_value(byname: dict[str, CprRecord], key: str) -> int | None:
    obj = child_object(byname.get(key))
    if obj is None:
        return None
    val_rec = find_child(obj, "Value")
    val = _int_val(val_rec.value) if val_rec is not None else None
    return val if val is not None and val > 0 else None


def _parse_bus_descriptor(rec: CprRecord | None) -> tuple[int | None, int, dict[int, str]]:
    """Return ``(bus_uid, channel_width, child_bus_uid_to_name)`` from ``OwnInputBus``/``OutputBus``."""
    if rec is None:
        return None, 0, {}
    raw = record_to_dict(rec)
    if not isinstance(raw, dict):
        return None, 0, {}
    raw_uid = _int_val(raw.get("Bus UID"))
    bus_uid = raw_uid if raw_uid is not None and raw_uid > 0 else None
    bus_name = raw.get("Name") if isinstance(raw.get("Name"), str) else ""
    width = 0
    arr = raw.get("Input Arrangement") or raw.get("Output Arrangement")
    if isinstance(arr, dict) and isinstance(arr.get("Type"), list):
        width = len(arr["Type"])
    child_map: dict[int, str] = {}
    children = raw.get("Child Bus")
    if isinstance(children, list):
        for child in children:
            if isinstance(child, dict):
                c_uid = _int_val(child.get("Bus UID"))
                c_name = child.get("Name")
                if c_uid is not None and c_uid > 0 and isinstance(c_name, str) and c_name:
                    child_map[c_uid] = f"{bus_name} ({c_name})" if bus_name else c_name
    return bus_uid, width, child_map


def _parse_input_filter_table(byname: dict[str, CprRecord]) -> dict[str, tuple[int, float]] | None:
    if_obj = child_object(byname.get("InputFilter"))
    if if_obj is None:
        return None
    blob = child_blob(find_child(if_obj, "audioComponent"))
    if blob is None:
        return None
    return decode_steinberg_param_table(blob)


def _parse_input_filter_param(byname: dict[str, CprRecord], param_name: str) -> float | None:
    table = _parse_input_filter_table(byname)
    if table is None or param_name not in table:
        return None
    return table[param_name][1]


def _parse_pre_filter(byname: dict[str, CprRecord]) -> CprPreFilter | None:
    """Decode Pre section Low-Cut (HPF) and High-Cut (LPF) from ``InputFilter/audioComponent``."""
    table = _parse_input_filter_table(byname)
    if table is None or ("lowcuton" not in table and "highcuton" not in table):
        return None
    lc_slope_idx = int(round(table["lowcutslope"][1])) if "lowcutslope" in table else 1
    hc_slope_idx = int(round(table["highcutslope"][1])) if "highcutslope" in table else 1
    return CprPreFilter(
        low_cut_enabled=("lowcuton" in table and table["lowcuton"][1] >= 0.5),
        low_cut_freq_hz=round(table["lowcutfreq"][1], 3) if "lowcutfreq" in table else 20.0,
        low_cut_slope_db=PRE_FILTER_SLOPE_TO_DB.get(lc_slope_idx, 12),
        high_cut_enabled=("highcuton" in table and table["highcuton"][1] >= 0.5),
        high_cut_freq_hz=round(table["highcutfreq"][1], 3) if "highcutfreq" in table else 20000.0,
        high_cut_slope_db=PRE_FILTER_SLOPE_TO_DB.get(hc_slope_idx, 12),
        bypassed=("bypass" in table and table["bypass"][1] >= 0.5),
    )


def _parse_output_bus_enabled(byname: dict[str, CprRecord]) -> bool:
    obe_obj = child_object(byname.get("outputBusEnable"))
    if obe_obj is None:
        return True
    val_rec = find_child(obe_obj, "Value")
    val = _int_val(val_rec.value) if val_rec is not None else None
    return True if val is None else val != 0


def _parse_direct_routing(
    byname: dict[str, CprRecord],
    output_bus_uid: int | None,
    output_bus_enabled: bool,
) -> CprDirectRouting | None:
    """Decode ``directRoutingFolder`` (SummingMode, Bypass, Slots 1..8)."""
    dr_obj = child_object(byname.get("directRoutingFolder"))
    if dr_obj is None:
        return None
    summing = _numeric_flag(find_child(dr_obj, "SummingMode"))
    bypassed = _numeric_flag(find_child(dr_obj, "Bypass"))
    slots: list[CprDirectRoutingSlot] = []
    if output_bus_uid is not None:
        slots.append(CprDirectRoutingSlot(slot_index=0, enabled=output_bus_enabled, destination_uid=output_bus_uid))
    slot_rec = find_child(dr_obj, "Slot")
    if (
        slot_rec is not None
        and slot_rec.type_code == REC_TYPE_CONTAINER
        and slot_rec.subtype_code == REC_SUBTYPE_RECORD_ARRAY
    ):
        for idx, group in enumerate(slot_rec.value):
            out_obj = child_object(find_child(group, "Output"))
            out_val_rec = find_child(out_obj, "Value") if out_obj is not None else None
            raw_uid = _int_val(out_val_rec.value) if out_val_rec is not None else None
            dest_uid = raw_uid if raw_uid is not None and raw_uid > 0 else None
            on_flag = _numeric_flag(find_child(group, "On"))
            if dest_uid is not None or on_flag:
                slots.append(CprDirectRoutingSlot(slot_index=idx + 1, enabled=on_flag, destination_uid=dest_uid))
    return CprDirectRouting(summing_mode=summing, bypassed=bypassed, slots=tuple(slots))


def _extract_plugin_uid(plugin_obj: tuple[CprRecord, ...]) -> str | None:
    uid_obj = child_object(find_child(plugin_obj, "Plugin UID"))
    if uid_obj is None:
        return None
    guid = child_string(find_child(uid_obj, "GUID"))
    return guid.strip().upper() if guid and guid.strip() else None


def _parse_single_insert(
    slot_idx: int,
    group: tuple[CprRecord, ...],
    folder_bypass: bool,
    sep_pos: int,
) -> CprInsert | None:
    plugin_obj = child_object(find_child(group, "Plugin"))
    if plugin_obj is None:
        return None
    plugin_name = (child_string(find_child(plugin_obj, "Plugin Name")) or "").strip()
    active_rec = find_child(plugin_obj, "Active")
    active = _numeric_flag(active_rec) if active_rec is not None else True
    ac_blob = child_blob(find_child(plugin_obj, "audioComponent")) or b""
    ec_blob = child_blob(find_child(plugin_obj, "editController")) or b""
    state_format, dsp_bypass = classify_and_detect_bypass(ac_blob)
    in_cnt_rec = find_child(plugin_obj, "Audio Input Count")
    out_cnt_rec = find_child(plugin_obj, "Audio Output Count")
    btag_rec = find_child(plugin_obj, "BypassTag")
    return CprInsert(
        slot_index=slot_idx,
        plugin_name=plugin_name,
        plugin_uid=_extract_plugin_uid(plugin_obj),
        active=active,
        bypassed=folder_bypass or dsp_bypass,
        post_fader=slot_idx >= sep_pos,
        bypass_tag=_int_val(btag_rec.value) if btag_rec is not None else None,
        audio_input_count=_int_val(in_cnt_rec.value) or 0 if in_cnt_rec is not None else 0,
        audio_output_count=_int_val(out_cnt_rec.value) or 0 if out_cnt_rec is not None else 0,
        state_size=len(ac_blob),
        state_sha256=insert_state_hash(ac_blob),
        controller_state_size=len(ec_blob),
        state_format=state_format,
        id_string=child_string(find_child(plugin_obj, "IDString")),
        program_name=child_string(find_child(plugin_obj, "Bay Program")) or "",
    )


def _parse_inserts(byname: dict[str, CprRecord]) -> tuple[tuple[CprInsert, ...], bool, int]:
    ins_obj = child_object(byname.get("InsertFolder"))
    if ins_obj is None:
        return (), False, 14
    folder_bypass = _numeric_flag(find_child(ins_obj, "Bypass"))
    sep_rec = find_child(ins_obj, "SeparationPosition")
    sep_val = _int_val(sep_rec.value) if sep_rec is not None else None
    sep_pos = sep_val if sep_val is not None and sep_val >= 0 else 14
    slot_rec = find_child(ins_obj, "Slot")
    if (
        slot_rec is None
        or slot_rec.type_code != REC_TYPE_CONTAINER
        or slot_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
    ):
        return (), folder_bypass, sep_pos
    inserts: list[CprInsert] = []
    for idx, group in enumerate(slot_rec.value):
        parsed = _parse_single_insert(idx, group, folder_bypass, sep_pos)
        if parsed is not None:
            inserts.append(parsed)
    return tuple(inserts), folder_bypass, sep_pos


def _parse_pre_gain(byname: dict[str, CprRecord]) -> float | None:
    """Decode Pre-Gain dB from ``InputFilter/audioComponent`` (exact) or ``InputGain/Value``."""
    dsp_db = _parse_input_filter_param(byname, "input")
    if dsp_db is not None:
        return round(dsp_db, 3)
    ig_obj = child_object(byname.get("InputGain"))
    if ig_obj is None:
        return None
    val_rec = find_child(ig_obj, "Value")
    raw_val = _finite_float(val_rec.value) if val_rec is not None else None
    if raw_val is None:
        return None
    db_val = pre_gain_raw_to_db(raw_val)
    return round(db_val, 3) if db_val is not None else None


def _parse_int_flag(byname: dict[str, CprRecord], key: str) -> bool:
    rec = byname.get(key)
    if rec is None:
        return False
    if rec.type_code == REC_TYPE_INT64 and isinstance(rec.value, int) and not isinstance(rec.value, bool):
        return bool(rec.value)
    return False


def _parse_phase_invert(byname: dict[str, CprRecord]) -> bool:
    """Decode ``InputPhase`` (scalar ``REC_TYPE_INT64``) with ``InputFilter/audioComponent`` fallback."""
    ip_rec = byname.get("InputPhase")
    if ip_rec is not None:
        if ip_rec.type_code == REC_TYPE_INT64:
            return _numeric_flag(ip_rec)
        ip_obj = child_object(ip_rec)
        if ip_obj is not None:
            return _numeric_flag(find_child(ip_obj, "Value"))
        return False
    dsp_phase = _parse_input_filter_param(byname, "phaseinvert")
    return dsp_phase is not None and dsp_phase >= 0.5


def parse_channel_from_records(
    index: int,
    offset: int,
    name: str,
    recs: tuple[CprRecord, ...],
    *,
    section_name: str = "",
) -> tuple[CprChannel, dict[int, str]]:
    """Build a :class:`CprChannel` plus child-bus UID lookup entries from parsed records."""
    byname: dict[str, CprRecord] = {}
    for rec in recs:
        byname.setdefault(rec.name, rec)
    vol_db, vol_lin, vol_raw = _parse_volume(byname)
    pan, pan_l, pan_r = _parse_pan(byname)
    type_rec = byname.get("Type")
    type_code = _int_val(type_rec.value) if type_rec is not None else None
    type_label = CHANNEL_TYPE_LABELS.get(type_code, "unknown") if type_code is not None else "unknown"
    bus_uid, width, own_children = _parse_bus_descriptor(byname.get("OwnInputBus"))
    out_self_uid, out_width, out_children = _parse_bus_descriptor(byname.get("OutputBus"))
    child_bus_names: dict[int, str] = {**own_children, **out_children}
    inserts, inserts_bypassed, sep_pos = _parse_inserts(byname)

    out_bus_uid = _extract_bus_value(byname, "OutputBusValue")
    out_bus_enabled = _parse_output_bus_enabled(byname)
    channel = CprChannel(
        index=index,
        name=name,
        volume_db=vol_db,
        volume_linear=vol_lin,
        volume_raw=vol_raw,
        pan=pan,
        pan_left=pan_l,
        pan_right=pan_r,
        eq=_parse_eq(byname),
        inserts=inserts,
        inserts_bypassed=inserts_bypassed,
        inserts_separation_position=sep_pos,
        sends=_parse_sends(byname),
        offset=offset,
        channel_type_code=type_code,
        channel_type=type_label,
        channel_width=width or out_width,
        id_string=child_string(byname.get("IDString")),
        bus_uid=bus_uid,
        output_bus_self_uid=out_self_uid,
        input_bus_uid=_extract_bus_value(byname, "InputBusValue"),
        output_bus_uid=out_bus_uid,
        output_bus_enabled=out_bus_enabled,
        direct_routing=_parse_direct_routing(byname, out_bus_uid, out_bus_enabled),
        pre_gain_db=_parse_pre_gain(byname),
        pre_filter=_parse_pre_filter(byname),
        phase_invert=_parse_phase_invert(byname),
        muted=_parse_int_flag(byname, "SoloFlag"),
        soloed=_parse_int_flag(byname, "Solo"),
        vca_group=child_string(byname.get("GroupName")),
        vca_controls_group=child_string(byname.get("GroupToControl")),
        section_name=section_name,
    )
    return channel, child_bus_names


def iter_channel_record_blocks(data: bytes) -> list[tuple[int, str, tuple[CprRecord, ...]]]:
    """Return ``[(offset, channel_name, records), ...]`` for every anchored mixer channel."""
    starts = [match.start() for match in re.finditer(re.escape(CHANNEL_ANCHOR), data)]
    total = len(data)
    blocks: list[tuple[int, str, tuple[CprRecord, ...]]] = []
    for idx, start in enumerate(starts):
        limit = starts[idx + 1] if idx + 1 < len(starts) else total
        recs, _stop, _err = parse_record_sequence(data, start, limit)
        if not recs:
            continue
        name = (child_string(recs[0]) or "").strip()
        blocks.append((start, name, recs))
    return blocks


def resolve_channel_bus_names(
    channels: tuple[CprChannel, ...],
    child_bus_names: Mapping[int, str] | None = None,
) -> tuple[CprChannel, ...]:
    """Resolve ``input_bus_name`` and ``output_bus_name`` across all channels (primary UIDs first)."""
    uid_map: dict[int, str] = {}
    for ch in channels:
        if ch.bus_uid is not None and ch.bus_uid > 0 and ch.name:
            uid_map.setdefault(ch.bus_uid, ch.name)
        if ch.output_bus_self_uid is not None and ch.output_bus_self_uid > 0 and ch.name:
            uid_map.setdefault(ch.output_bus_self_uid, ch.name)
    for uid, cname in (child_bus_names or {}).items():
        if uid > 0 and cname:
            uid_map.setdefault(uid, cname)

    resolved: list[CprChannel] = []
    for ch in channels:
        in_name = uid_map.get(ch.input_bus_uid) if ch.input_bus_uid is not None else None
        out_name = uid_map.get(ch.output_bus_uid) if ch.output_bus_uid is not None else None
        new_sends = tuple(
            replace(s, destination_name=uid_map.get(s.destination_id))
            if isinstance(s.destination_id, int) and not isinstance(s.destination_id, bool)
            else s
            for s in ch.sends
        )
        new_dr = ch.direct_routing
        if ch.direct_routing is not None:
            new_dr_slots = tuple(
                replace(sl, destination_name=uid_map.get(sl.destination_uid))
                if sl.destination_uid is not None
                else sl
                for sl in ch.direct_routing.slots
            )
            if new_dr_slots != ch.direct_routing.slots:
                new_dr = replace(ch.direct_routing, slots=new_dr_slots)
        if in_name != ch.input_bus_name or out_name != ch.output_bus_name or new_sends != ch.sends or new_dr != ch.direct_routing:
            resolved.append(
                replace(ch, input_bus_name=in_name, output_bus_name=out_name, sends=new_sends, direct_routing=new_dr)
            )
        else:
            resolved.append(ch)
    return tuple(resolved)


def extract_link_groups(
    data: bytes,
    header: CprHeaderInfo | None,
    channels: Sequence[CprChannel],
) -> tuple[CprLinkGroup, ...]:
    """Extract MixConsole Link Groups from the ``Devices`` ``ChannelLink`` record."""
    if header is not None:
        dev = find_arch_section(header, "Devices")
        if dev is None:
            return ()
        start, end = dev.payload_offset, dev.end_offset
    else:
        start, end = 0, len(data)

    needle = encode_ascii_name("ChannelLink")
    pos = data.find(needle, start, end)
    while pos != -1:
        try:
            rec = parse_record(data, pos, end)
        except CprError:
            pos = data.find(needle, pos + 1, end)
            continue
        raw = record_to_dict(rec)
        if isinstance(raw, dict) and isinstance(raw.get("groups"), list):
            parsed = _build_link_groups(raw["groups"], channels)
            if parsed:
                return parsed
        pos = data.find(needle, pos + 1, end)
    return ()


def _build_link_groups(raw_groups: list[object], channels: Sequence[CprChannel]) -> tuple[CprLinkGroup, ...]:
    groups: list[CprLinkGroup] = []
    for item in raw_groups:
        if not isinstance(item, dict):
            continue
        gid = item.get("id")
        gname = item.get("name")
        if not isinstance(gid, str) or not gid:
            continue
        name = gname if isinstance(gname, str) and gname else gid
        raw_inc = item.get("includes")
        includes = tuple(str(x) for x in raw_inc if isinstance(x, str)) if isinstance(raw_inc, list) else ()
        members = tuple(ch.index for ch in channels if ch.vca_group == gid)
        vcas = tuple(ch.index for ch in channels if ch.vca_controls_group == gid)
        groups.append(
            CprLinkGroup(
                group_id=gid,
                name=name,
                includes=includes,
                member_channel_indices=members,
                vca_channel_indices=vcas,
            )
        )
    return tuple(groups)


def _section_name_for_offset(header: CprHeaderInfo | None, offset: int) -> str:
    if header is None:
        return ""
    for sec in header.sections:
        if sec.payload_offset <= offset < sec.end_offset:
            return sec.root_name or sec.tag
    return ""


def _insert_blob_from_channel_recs(
    recs: tuple[CprRecord, ...],
    slot_index: int,
    component: str,
) -> bytes | None:
    ins_obj = child_object(find_child(recs, "InsertFolder"))
    if ins_obj is None:
        return None
    slot_rec = find_child(ins_obj, "Slot")
    if (
        slot_rec is None
        or slot_rec.type_code != REC_TYPE_CONTAINER
        or slot_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
        or not (0 <= slot_index < len(slot_rec.value))
    ):
        return None
    plugin_obj = child_object(find_child(slot_rec.value[slot_index], "Plugin"))
    if plugin_obj is None:
        return None
    return child_blob(find_child(plugin_obj, component))


def extract_channel_insert_blob_at_offset(
    data: bytes,
    channel_offset: int,
    channel_limit: int,
    slot_index: int,
    *,
    component: str = "audioComponent",
) -> bytes | None:
    """Return the raw ``audioComponent``/``editController`` blob by parsing only one channel slice."""
    if not (0 <= channel_offset < channel_limit <= len(data)):
        return None
    recs, _stop, _err = parse_record_sequence(data, channel_offset, channel_limit)
    if not recs:
        return None
    return _insert_blob_from_channel_recs(recs, slot_index, component)


def extract_channel_insert_blob(
    data: bytes,
    channel_index: int,
    slot_index: int,
    *,
    component: str = "audioComponent",
) -> bytes | None:
    """Return the raw ``audioComponent`` (or ``editController``) state blob for a channel insert slot."""
    blocks = iter_channel_record_blocks(data)
    if not (0 <= channel_index < len(blocks)):
        return None
    return _insert_blob_from_channel_recs(blocks[channel_index][2], slot_index, component)


def extract_channels(data: bytes, header: CprHeaderInfo | None = None) -> tuple[CprChannel, ...]:
    """Extract all mixer channel strips from *data* in file order with resolved Bus UID names."""
    channels: list[CprChannel] = []
    child_bus_map: dict[int, str] = {}
    for idx, (offset, name, recs) in enumerate(iter_channel_record_blocks(data)):
        sec_name = _section_name_for_offset(header, offset)
        ch, child_names = parse_channel_from_records(idx, offset, name, recs, section_name=sec_name)
        channels.append(ch)
        for uid, cname in child_names.items():
            child_bus_map.setdefault(uid, cname)
    return resolve_channel_bus_names(tuple(channels), child_bus_map)
