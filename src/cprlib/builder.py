"""Fluent zero-donor ``.cpr`` session builder and declarative JSON spec I/O for ``cprlib`` (L4)."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Any, Literal

from ._core.automation import (
    CprAutomationLaneSpec,
    decode_automation_value,
    encode_automation_value,
    validate_value_range,
)
from ._core.models import (
    AutomationTargetKind,
    CprAutomationPoint,
    CprAutomationTarget,
    CprCurveBezier,
    CprValidationError,
)
from ._core.units import CPR_TRACK_HEIGHT_DEFAULT_PX, resolve_height_px
from ._writing.blueprint_helpers import validate_pan, validate_pre_gain_db, validate_volume_db
from .writer import (
    OfflineAudioEventSpec,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineCprWriteResult,
    OfflineFolderRequest,
    OfflineFxChannelRequest,
    OfflineGroupChannelRequest,
    OfflineInsertSpec,
    OfflineLinkGroupRequest,
    OfflineMasterChannelSpec,
    OfflineSendSpec,
    OfflineVcaFaderRequest,
    OfflineVolumeCurvePoint,
    build_offline_cpr_bytes,
    write_offline_cpr_session,
)

_UNSET: Any = object()
_ZERO_DEFAULT_EVENT_FIELDS: frozenset[str] = frozenset(
    {"start_ticks", "offset_ticks", "gain_db", "fade_in_ticks", "fade_out_ticks"}
)


def _req_str(mapping: Mapping[str, Any], key: str, *, allow_empty: bool = False) -> str:
    if key not in mapping or not isinstance(mapping[key], str):
        raise CprValidationError(f"Expected string for {key!r}, got {mapping.get(key)!r}")
    if not allow_empty and not mapping[key].strip():
        raise CprValidationError(f"Field {key!r} must be a non-empty string")
    return mapping[key]


def _opt_str(mapping: Mapping[str, Any], key: str, default: str | None = None) -> str | None:
    if key not in mapping or mapping[key] is None:
        return default
    if not isinstance(mapping[key], str):
        raise CprValidationError(f"Expected string or null for {key!r}, got {mapping[key]!r}")
    return mapping[key]


def _req_int(val: object, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CprValidationError(f"Expected integer for {label!r}, got {val!r}")
    return val


def _opt_int(mapping: Mapping[str, Any], key: str) -> int | None:
    if key not in mapping or mapping[key] is None:
        return None
    return _req_int(mapping[key], key)


def _req_float(val: object, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CprValidationError(f"Expected real number for {label!r}, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise CprValidationError(f"Field {label!r} overflows float64: {val!r}") from exc
    if not math.isfinite(fval):
        raise CprValidationError(f"Field {label!r} must be a finite real number, got {val!r}")
    return fval


def _validate_zoom_triple(
    zoom_left: float | None,
    zoom_right: float | None,
    zoom_factor: float | None,
) -> tuple[float | None, float | None, float | None]:
    zl = _req_float(zoom_left, "zoom_left") if zoom_left is not None else None
    zr = _req_float(zoom_right, "zoom_right") if zoom_right is not None else None
    zf = _req_float(zoom_factor, "zoom_factor") if zoom_factor is not None else None
    if zf is not None and zf <= 0.0:
        raise CprValidationError(f"zoom_factor must be positive, got {zoom_factor!r}")
    if zl is not None and zr is not None and zr <= zl:
        raise CprValidationError(f"zoom_right ({zr}) must be greater than zoom_left ({zl})")
    return zl, zr, zf


def _req_db_float(val: object, label: str) -> float:
    """Accept a finite real number or RFC 8259 ``'-inf'`` / ``-math.inf`` for dB fields."""
    if isinstance(val, str) and val.strip().lower() in ("-inf", "-infinity"):
        return -math.inf
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CprValidationError(f"Expected real number or '-inf' for {label!r}, got {val!r}")
    fval = float(val)
    if math.isnan(fval) or fval == math.inf:
        raise CprValidationError(f"Field {label!r} must be finite or -inf, got {val!r}")
    return fval


def _encode_db_json(val: float, label: str) -> float | str:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CprValidationError(f"Field {label!r} must be a real number, got {val!r}")
    fval = float(val)
    if fval == -math.inf:
        return "-inf"
    if not math.isfinite(fval):
        raise CprValidationError(f"Field {label!r} cannot serialize non-finite value {val!r} to JSON")
    return fval


def _reject_json_constant(token: str) -> Any:
    raise CprValidationError(f"Non-standard JSON constant {token!r} is not allowed; use '-inf' for -infinity dB")


def _opt_float(mapping: Mapping[str, Any], key: str) -> float | None:
    if key not in mapping or mapping[key] is None:
        return None
    return _req_float(mapping[key], key)


def _resolve_builder_height(
    height_rows: float | int | None,
    height_px: int | None,
    *,
    default_px: int | None = CPR_TRACK_HEIGHT_DEFAULT_PX,
    allow_zero: bool = False,
) -> int | None:
    try:
        return resolve_height_px(
            height_rows=height_rows,
            height_px=height_px,
            default_px=default_px,
            allow_zero=allow_zero,
        )
    except ValueError as exc:
        raise CprValidationError(str(exc)) from exc


def _opt_height_from_dict(
    mapping: Mapping[str, Any],
    *,
    default_px: int | None = CPR_TRACK_HEIGHT_DEFAULT_PX,
    allow_zero: bool = False,
) -> int | None:
    raw_rows = mapping.get("height_rows")
    raw_px = mapping.get("height_px")
    return _resolve_builder_height(raw_rows, raw_px, default_px=default_px, allow_zero=allow_zero)


def _req_bool(val: object, label: str) -> bool:
    if not isinstance(val, bool):
        raise CprValidationError(f"Expected boolean for {label!r}, got {val!r}")
    return val


def _opt_bool(mapping: Mapping[str, Any], key: str) -> bool | None:
    if key not in mapping or mapping[key] is None:
        return None
    return _req_bool(mapping[key], key)


def _req_seq(mapping: Mapping[str, Any], key: str) -> Sequence[Any]:
    val = mapping.get(key, ())
    if not isinstance(val, (list, tuple)):
        raise CprValidationError(f"Expected list for {key!r}, got {type(val).__name__}")
    return val


def _req_bus_ref(val: object, label: str) -> str | int:
    if isinstance(val, bool) or not isinstance(val, (str, int)):
        raise CprValidationError(f"Expected string or int for {label!r}, got {val!r}")
    return val


def _opt_bus_ref(mapping: Mapping[str, Any], key: str) -> str | int | None:
    raw = mapping.get(key)
    if raw is None:
        return None
    return _req_bus_ref(raw, key)


def _opt_b64_bytes(mapping: Mapping[str, Any], key: str) -> bytes:
    raw = mapping.get(key)
    if raw is None or raw == "":
        return b""
    if not isinstance(raw, str):
        raise CprValidationError(f"Expected base64 string for {key!r}, got {type(raw).__name__}")
    try:
        return base64.b64decode(raw.encode("ascii"), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise CprValidationError(f"Invalid base64 payload for {key!r}: {exc}") from exc


def _parse_arrangements(mapping: Mapping[str, Any], key: str) -> tuple[tuple[int, ...], ...]:
    rows = _req_seq(mapping, key)
    out: list[tuple[int, ...]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise CprValidationError(f"Expected int list for {key}[{idx}], got {type(row).__name__}")
        out.append(tuple(_req_int(v, f"{key}[{idx}]") for v in row))
    return tuple(out)


def _req_argb_int(raw: object, label: str) -> int:
    val = _req_int(raw, label)
    if not (0 <= val <= 0xFFFFFFFF):
        raise CprValidationError(f"{label} must be in 0..0xFFFFFFFF, got {raw!r}")
    return val


def _parse_colors(mapping: Mapping[str, Any]) -> tuple[tuple[str, int], ...] | None:
    if "colors" not in mapping or mapping["colors"] is None:
        return None
    rows = _req_seq(mapping, "colors")
    out: list[tuple[str, int]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise CprValidationError(f"colors[{idx}] must be a [name, argb] pair, got {row!r}")
        if not isinstance(row[0], str):
            raise CprValidationError(f"colors[{idx}][0] must be a string, got {row[0]!r}")
        out.append((row[0], _req_argb_int(row[1], f"colors[{idx}][1]")))
    return tuple(out)


def _opt_bezier_from_dict(raw_bez: object, label: str) -> CprCurveBezier | None:
    if raw_bez is None:
        return None
    if not isinstance(raw_bez, Mapping):
        raise CprValidationError(f"{label} must be an object, got {type(raw_bez).__name__}")
    return CprCurveBezier(
        ctrl_x=_req_float(raw_bez.get("ctrl_x"), f"{label}.ctrl_x"),
        ctrl_y=_req_float(raw_bez.get("ctrl_y"), f"{label}.ctrl_y"),
        weight=_req_float(raw_bez.get("weight", 1.0), f"{label}.weight"),
    )


def _as_dict_curve_point(pt: OfflineVolumeCurvePoint) -> dict[str, Any]:
    out: dict[str, Any] = {"gain_db": _encode_db_json(pt.gain_db, "gain_db")}
    if pt.position_samples is not None:
        out["position_samples"] = pt.position_samples
    if pt.position_sec is not None:
        out["position_sec"] = pt.position_sec
    if pt.bezier is not None:
        out["bezier"] = {"ctrl_x": pt.bezier.ctrl_x, "ctrl_y": pt.bezier.ctrl_y, "weight": pt.bezier.weight}
    return out


def _curve_point_from_dict(raw: object) -> OfflineVolumeCurvePoint:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Volume curve point must be an object, got {type(raw).__name__}")
    return OfflineVolumeCurvePoint(
        position_samples=_opt_float(raw, "position_samples"),
        position_sec=_opt_float(raw, "position_sec"),
        gain_db=_req_db_float(raw.get("gain_db", 0.0), "gain_db"),
        bezier=_opt_bezier_from_dict(raw.get("bezier"), "bezier"),
    )


_VALID_AUTO_KINDS: frozenset[str] = frozenset(
    {
        "volume",
        "mute",
        "pan",
        "pre_gain",
        "pre_low_cut_on",
        "send_level",
        "send_on",
        "insert_bypass",
        "insert_param",
        "channel_eq_param",
        "raw",
    }
)


def _as_dict_automation_target(target: CprAutomationTarget) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": target.kind}
    if target.slot_index is not None:
        out["slot_index"] = target.slot_index
    if target.param_tag is not None:
        out["param_tag"] = target.param_tag
    if target.param_id is not None:
        out["param_id"] = target.param_id
    if target.device_path:
        out["device_path"] = target.device_path
    return out


def _target_from_dict(raw: object) -> CprAutomationTarget:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Automation target must be an object, got {type(raw).__name__}")
    kind_str = _req_str(raw, "kind")
    if kind_str not in _VALID_AUTO_KINDS:
        raise CprValidationError(f"Unknown automation target kind {kind_str!r}")
    kind: AutomationTargetKind = kind_str  # type: ignore[assignment]
    return CprAutomationTarget(
        kind=kind,
        slot_index=_opt_int(raw, "slot_index"),
        param_tag=_opt_int(raw, "param_tag"),
        param_id=_opt_int(raw, "param_id"),
        device_path=_opt_str(raw, "device_path"),
    )


def _as_dict_automation_point(lane: CprAutomationLaneSpec, pt: CprAutomationPoint) -> dict[str, Any]:
    out: dict[str, Any] = {"position_ticks": pt.position_ticks}
    eff_disc = bool(lane.discrete)
    decoded = decode_automation_value(lane.target, pt.value, value_range=lane.value_range, discrete=eff_disc)
    try:
        reencoded = encode_automation_value(lane.target, decoded, value_range=lane.value_range, discrete=eff_disc)
    except CprValidationError:
        reencoded = math.nan
    if reencoded == pt.value:
        out["value"] = decoded if isinstance(decoded, bool) else _encode_db_json(decoded, "automation.value")
    else:
        out["value_norm"] = pt.value
    if pt.bezier is not None:
        out["bezier"] = {"ctrl_x": pt.bezier.ctrl_x, "ctrl_y": pt.bezier.ctrl_y, "weight": pt.bezier.weight}
    return out


def _automation_point_from_dict(
    raw: object,
    target: CprAutomationTarget,
    value_range: tuple[float, float] | None,
    eff_disc: bool,
) -> CprAutomationPoint:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Automation point must be an object, got {type(raw).__name__}")
    pos = _req_float(raw.get("position_ticks"), "automation.point.position_ticks")
    has_val = "value" in raw
    has_norm = "value_norm" in raw
    if has_val == has_norm:
        raise CprValidationError("Automation point must specify exactly one of 'value' or 'value_norm'")
    if has_norm:
        norm = _req_float(raw["value_norm"], "automation.point.value_norm")
    else:
        raw_val = raw["value"]
        if target.kind in ("volume", "send_level"):
            val: float | bool = _req_db_float(raw_val, "automation.point.value")
        elif isinstance(raw_val, bool):
            val = raw_val
        else:
            val = _req_float(raw_val, "automation.point.value")
        norm = encode_automation_value(target, val, value_range=value_range, discrete=eff_disc)
    return CprAutomationPoint(
        position_ticks=pos,
        value=norm,
        bezier=_opt_bezier_from_dict(raw.get("bezier"), "automation.point.bezier"),
    )


def _as_dict_automation_lane(lane: CprAutomationLaneSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "target": _as_dict_automation_target(lane.target),
        "points": [_as_dict_automation_point(lane, pt) for pt in lane.points],
    }
    for fname in ("read_enabled", "write_enabled", "visible", "discrete", "bipolar"):
        val = getattr(lane, fname)
        if val is not None:
            out[fname] = val
    if lane.height_px is not None:
        out["height_px"] = lane.height_px
    if lane.value_range is not None:
        out["value_range"] = [lane.value_range[0], lane.value_range[1]]
    return out


def _automation_lane_from_dict(raw: object) -> CprAutomationLaneSpec:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Automation lane spec must be an object, got {type(raw).__name__}")
    target = _target_from_dict(raw.get("target"))
    discrete = _opt_bool(raw, "discrete")
    raw_vr = raw.get("value_range")
    vrange: tuple[float, float] | None = None
    if raw_vr is not None:
        if not isinstance(raw_vr, (list, tuple)) or len(raw_vr) != 2:
            raise CprValidationError(f"automation.value_range must be a 2-element list, got {raw_vr!r}")
        vrange = validate_value_range((raw_vr[0], raw_vr[1]))
    eff_disc = bool(discrete) if target.kind in ("insert_param", "channel_eq_param", "raw") else False
    pts = tuple(_automation_point_from_dict(p, target, vrange, eff_disc) for p in _req_seq(raw, "points"))
    return CprAutomationLaneSpec(
        target=target,
        points=pts,
        read_enabled=_opt_bool(raw, "read_enabled"),
        write_enabled=_opt_bool(raw, "write_enabled"),
        visible=_opt_bool(raw, "visible"),
        height_px=_opt_height_from_dict(raw, default_px=None, allow_zero=True),
        discrete=discrete,
        bipolar=_opt_bool(raw, "bipolar"),
        value_range=vrange,
    )


def _validate_auto_lane_spec(lane: object) -> CprAutomationLaneSpec:
    if not isinstance(lane, CprAutomationLaneSpec):
        raise CprValidationError(f"Automation lane must be CprAutomationLaneSpec, got {type(lane).__name__}")
    return lane


def _as_dict_send(send: OfflineSendSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "destination": send.destination,
        "level_db": _encode_db_json(send.level_db, "level_db"),
        "enabled": send.enabled,
        "pre_fader": send.pre_fader,
        "pan": send.pan,
    }
    if send.slot_index is not None:
        out["slot_index"] = send.slot_index
    return out


def _send_from_dict(raw: object) -> OfflineSendSpec:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Send spec must be an object, got {type(raw).__name__}")
    return OfflineSendSpec(
        destination=_req_bus_ref(raw.get("destination"), "send.destination"),
        level_db=_req_db_float(raw.get("level_db", 0.0), "send.level_db"),
        enabled=_req_bool(raw.get("enabled", True), "send.enabled"),
        pre_fader=_req_bool(raw.get("pre_fader", False), "send.pre_fader"),
        pan=_req_float(raw.get("pan", 0.0), "send.pan"),
        slot_index=_opt_int(raw, "slot_index"),
    )


def _as_dict_insert(ins: OfflineInsertSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "plugin_name": ins.plugin_name,
        "plugin_uid": ins.plugin_uid,
        "active": ins.active,
        "audio_input_count": ins.audio_input_count,
        "audio_output_count": ins.audio_output_count,
    }
    if ins.slot_index is not None:
        out["slot_index"] = ins.slot_index
    if ins.input_arrangements:
        out["input_arrangements"] = [list(r) for r in ins.input_arrangements]
    if ins.output_arrangements:
        out["output_arrangements"] = [list(r) for r in ins.output_arrangements]
    if ins.audio_component:
        out["audio_component"] = base64.b64encode(ins.audio_component).decode("ascii")
    if ins.edit_controller:
        out["edit_controller"] = base64.b64encode(ins.edit_controller).decode("ascii")
    if ins.bypass_tag is not None:
        out["bypass_tag"] = ins.bypass_tag
    return out


def _insert_from_dict(raw: object) -> OfflineInsertSpec:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Insert spec must be an object, got {type(raw).__name__}")
    return OfflineInsertSpec(
        plugin_name=_req_str(raw, "plugin_name"),
        plugin_uid=_req_str(raw, "plugin_uid"),
        slot_index=_opt_int(raw, "slot_index"),
        active=_req_bool(raw.get("active", True), "insert.active"),
        audio_input_count=_req_int(raw.get("audio_input_count", 1), "insert.audio_input_count"),
        audio_output_count=_req_int(raw.get("audio_output_count", 1), "insert.audio_output_count"),
        input_arrangements=_parse_arrangements(raw, "input_arrangements"),
        output_arrangements=_parse_arrangements(raw, "output_arrangements"),
        audio_component=_opt_b64_bytes(raw, "audio_component"),
        edit_controller=_opt_b64_bytes(raw, "edit_controller"),
        bypass_tag=_opt_int(raw, "bypass_tag"),
    )


def _as_dict_link_group(lg: OfflineLinkGroupRequest) -> dict[str, Any]:
    out: dict[str, Any] = {"group_id": lg.group_id, "name": lg.name}
    if lg.includes:
        out["includes"] = list(lg.includes)
    return out


def _link_group_from_dict(raw: object) -> OfflineLinkGroupRequest:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Link group spec must be an object, got {type(raw).__name__}")
    raw_inc = _req_seq(raw, "includes")
    for idx, item in enumerate(raw_inc):
        if not isinstance(item, str):
            raise CprValidationError(f"link_group.includes[{idx}] must be string, got {item!r}")
    return OfflineLinkGroupRequest(
        group_id=_req_str(raw, "group_id"),
        name=_req_str(raw, "name"),
        includes=tuple(raw_inc),
    )


def _as_dict_master(mc: OfflineMasterChannelSpec) -> dict[str, Any]:
    out: dict[str, Any] = {
        "volume_db": _encode_db_json(mc.volume_db, "master_channel.volume_db"),
        "pre_gain_db": mc.pre_gain_db,
        "phase_invert": mc.phase_invert,
        "muted": mc.muted,
    }
    if mc.inserts:
        out["inserts"] = [_as_dict_insert(i) for i in mc.inserts]
    if mc.automation_lanes:
        out["automation_lanes"] = [_as_dict_automation_lane(a) for a in mc.automation_lanes]
    if mc.automation_expanded:
        out["automation_expanded"] = True
    return out


def _master_from_dict(raw: object) -> OfflineMasterChannelSpec:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Master channel spec must be an object, got {type(raw).__name__}")
    return OfflineMasterChannelSpec(
        volume_db=_req_db_float(raw.get("volume_db", 0.0), "master_channel.volume_db"),
        pre_gain_db=_req_float(raw.get("pre_gain_db", 0.0), "master_channel.pre_gain_db"),
        phase_invert=_req_bool(raw.get("phase_invert", False), "master_channel.phase_invert"),
        muted=_req_bool(raw.get("muted", False), "master_channel.muted"),
        inserts=tuple(_insert_from_dict(i) for i in _req_seq(raw, "inserts")),
        automation_lanes=tuple(_automation_lane_from_dict(a) for a in _req_seq(raw, "automation_lanes")),
        automation_expanded=_req_bool(raw.get("automation_expanded", False), "master_channel.automation_expanded"),
    )


def _as_dict_event(ev: OfflineAudioEventSpec) -> dict[str, Any]:
    out: dict[str, Any] = {"wav_path": str(ev.wav_path)}
    for field_name in (
        "clip_name",
        "event_name",
        "start_ticks",
        "start_sec",
        "length_ticks",
        "length_sec",
        "offset_ticks",
        "offset_sec",
        "gain_db",
        "muted",
        "fade_in_ticks",
        "fade_in_ms",
        "fade_out_ticks",
        "fade_out_ms",
        "frames",
        "sample_rate",
        "bit_depth",
        "channels",
        "wav_dir",
    ):
        val = getattr(ev, field_name)
        if val is None:
            continue
        if field_name == "muted" and val is False:
            continue
        if field_name in _ZERO_DEFAULT_EVENT_FIELDS and val == 0.0:
            continue
        out[field_name] = _encode_db_json(val, field_name) if field_name == "gain_db" else val
    if ev.volume_curve:
        out["volume_curve"] = [_as_dict_curve_point(pt) for pt in ev.volume_curve]
    return out


def _event_from_dict(raw: object) -> OfflineAudioEventSpec:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Event spec must be an object, got {type(raw).__name__}")
    return OfflineAudioEventSpec(
        wav_path=_req_str(raw, "wav_path"),
        clip_name=_opt_str(raw, "clip_name"),
        event_name=_opt_str(raw, "event_name"),
        start_ticks=_req_float(raw.get("start_ticks", 0.0), "start_ticks"),
        start_sec=_opt_float(raw, "start_sec"),
        length_ticks=_opt_float(raw, "length_ticks"),
        length_sec=_opt_float(raw, "length_sec"),
        offset_ticks=_req_float(raw.get("offset_ticks", 0.0), "offset_ticks"),
        offset_sec=_opt_float(raw, "offset_sec"),
        gain_db=_req_db_float(raw.get("gain_db", 0.0), "gain_db"),
        muted=_req_bool(raw.get("muted", False), "muted"),
        fade_in_ticks=_req_float(raw.get("fade_in_ticks", 0.0), "fade_in_ticks"),
        fade_in_ms=_opt_float(raw, "fade_in_ms"),
        fade_out_ticks=_req_float(raw.get("fade_out_ticks", 0.0), "fade_out_ticks"),
        fade_out_ms=_opt_float(raw, "fade_out_ms"),
        frames=_opt_int(raw, "frames"),
        sample_rate=_opt_float(raw, "sample_rate"),
        bit_depth=_opt_int(raw, "bit_depth"),
        channels=_opt_int(raw, "channels"),
        wav_dir=_opt_str(raw, "wav_dir"),
        volume_curve=tuple(_curve_point_from_dict(pt) for pt in _req_seq(raw, "volume_curve")),
    )


def _as_dict_folder(f: OfflineFolderRequest) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": f.name,
        "parent_folder": f.parent_folder,
        "color_index": f.color_index,
        "expanded": f.expanded,
    }
    if f.order is not None:
        out["order"] = f.order
    if f.height_px != CPR_TRACK_HEIGHT_DEFAULT_PX:
        out["height_px"] = f.height_px
    return out


def _folder_from_dict(raw: object) -> OfflineFolderRequest:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Folder spec must be an object, got {type(raw).__name__}")
    h_px = _opt_height_from_dict(raw)
    assert h_px is not None
    return OfflineFolderRequest(
        name=_req_str(raw, "name"),
        parent_folder=_opt_str(raw, "parent_folder"),
        color_index=_opt_int(raw, "color_index"),
        expanded=_req_bool(raw.get("expanded", True), "expanded"),
        order=_opt_int(raw, "order"),
        height_px=h_px,
    )


def _as_dict_bus_channel(req: OfflineGroupChannelRequest | OfflineFxChannelRequest) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": req.name,
        "channels": req.channels,
        "folder": req.folder,
        "output_bus": req.output_bus,
        "output_bus_enabled": req.output_bus_enabled,
        "volume_db": _encode_db_json(req.volume_db, "volume_db"),
        "pre_gain_db": req.pre_gain_db,
        "phase_invert": req.phase_invert,
        "pan": req.pan,
        "muted": req.muted,
        "color_index": req.color_index,
    }
    if isinstance(req, OfflineGroupChannelRequest) and req.link_to_folder:
        out["link_to_folder"] = True
    if req.vca_group is not None:
        out["vca_group"] = req.vca_group
    if req.inserts:
        out["inserts"] = [_as_dict_insert(i) for i in req.inserts]
    if req.sends:
        out["sends"] = [_as_dict_send(s) for s in req.sends]
    if req.automation_lanes:
        out["automation_lanes"] = [_as_dict_automation_lane(a) for a in req.automation_lanes]
    if req.automation_expanded:
        out["automation_expanded"] = True
    if req.order is not None:
        out["order"] = req.order
    if req.height_px != CPR_TRACK_HEIGHT_DEFAULT_PX:
        out["height_px"] = req.height_px
    return out


def _group_channel_from_dict(raw: object) -> OfflineGroupChannelRequest:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Group channel spec must be an object, got {type(raw).__name__}")
    h_px = _opt_height_from_dict(raw)
    assert h_px is not None
    return OfflineGroupChannelRequest(
        name=_req_str(raw, "name"),
        channels=_req_int(raw.get("channels", 2), "channels"),
        folder=_opt_str(raw, "folder"),
        link_to_folder=_req_bool(raw.get("link_to_folder", False), "link_to_folder"),
        output_bus=_opt_bus_ref(raw, "output_bus"),
        output_bus_enabled=_req_bool(raw.get("output_bus_enabled", True), "output_bus_enabled"),
        volume_db=_req_db_float(raw.get("volume_db", 0.0), "volume_db"),
        pre_gain_db=_req_float(raw.get("pre_gain_db", 0.0), "pre_gain_db"),
        phase_invert=_req_bool(raw.get("phase_invert", False), "phase_invert"),
        pan=_req_float(raw.get("pan", 0.0), "pan"),
        muted=_req_bool(raw.get("muted", False), "muted"),
        color_index=_opt_int(raw, "color_index"),
        vca_group=_opt_str(raw, "vca_group"),
        inserts=tuple(_insert_from_dict(i) for i in _req_seq(raw, "inserts")),
        sends=tuple(_send_from_dict(s) for s in _req_seq(raw, "sends")),
        automation_lanes=tuple(_automation_lane_from_dict(a) for a in _req_seq(raw, "automation_lanes")),
        automation_expanded=_req_bool(raw.get("automation_expanded", False), "automation_expanded"),
        order=_opt_int(raw, "order"),
        height_px=h_px,
    )


def _fx_channel_from_dict(raw: object) -> OfflineFxChannelRequest:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"FX channel spec must be an object, got {type(raw).__name__}")
    h_px = _opt_height_from_dict(raw)
    assert h_px is not None
    return OfflineFxChannelRequest(
        name=_req_str(raw, "name"),
        channels=_req_int(raw.get("channels", 2), "channels"),
        folder=_opt_str(raw, "folder"),
        output_bus=_opt_bus_ref(raw, "output_bus"),
        output_bus_enabled=_req_bool(raw.get("output_bus_enabled", True), "output_bus_enabled"),
        volume_db=_req_db_float(raw.get("volume_db", 0.0), "volume_db"),
        pre_gain_db=_req_float(raw.get("pre_gain_db", 0.0), "pre_gain_db"),
        phase_invert=_req_bool(raw.get("phase_invert", False), "phase_invert"),
        pan=_req_float(raw.get("pan", 0.0), "pan"),
        muted=_req_bool(raw.get("muted", False), "muted"),
        color_index=_opt_int(raw, "color_index"),
        vca_group=_opt_str(raw, "vca_group"),
        inserts=tuple(_insert_from_dict(i) for i in _req_seq(raw, "inserts")),
        sends=tuple(_send_from_dict(s) for s in _req_seq(raw, "sends")),
        automation_lanes=tuple(_automation_lane_from_dict(a) for a in _req_seq(raw, "automation_lanes")),
        automation_expanded=_req_bool(raw.get("automation_expanded", False), "automation_expanded"),
        order=_opt_int(raw, "order"),
        height_px=h_px,
    )


def _as_dict_vca(req: OfflineVcaFaderRequest) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": req.name,
        "controls_group": req.controls_group,
        "folder": req.folder,
        "volume_db": _encode_db_json(req.volume_db, "volume_db"),
        "muted": req.muted,
        "color_index": req.color_index,
    }
    if req.vca_group is not None:
        out["vca_group"] = req.vca_group
    if req.automation_lanes:
        out["automation_lanes"] = [_as_dict_automation_lane(a) for a in req.automation_lanes]
    if req.automation_expanded:
        out["automation_expanded"] = True
    if req.order is not None:
        out["order"] = req.order
    if req.height_px != CPR_TRACK_HEIGHT_DEFAULT_PX:
        out["height_px"] = req.height_px
    return out


def _vca_from_dict(raw: object) -> OfflineVcaFaderRequest:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"VCA fader spec must be an object, got {type(raw).__name__}")
    h_px = _opt_height_from_dict(raw)
    assert h_px is not None
    return OfflineVcaFaderRequest(
        name=_req_str(raw, "name"),
        controls_group=_opt_str(raw, "controls_group"),
        folder=_opt_str(raw, "folder"),
        volume_db=_req_db_float(raw.get("volume_db", 0.0), "volume_db"),
        muted=_req_bool(raw.get("muted", False), "muted"),
        color_index=_opt_int(raw, "color_index"),
        vca_group=_opt_str(raw, "vca_group"),
        automation_lanes=tuple(_automation_lane_from_dict(a) for a in _req_seq(raw, "automation_lanes")),
        automation_expanded=_req_bool(raw.get("automation_expanded", False), "automation_expanded"),
        order=_opt_int(raw, "order"),
        height_px=h_px,
    )


def _as_dict_track(t: OfflineAudioTrackRequest) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": t.name,
        "channels": t.channels,
        "folder": t.folder,
        "output_bus": t.output_bus,
        "output_bus_enabled": t.output_bus_enabled,
        "input_bus_uid": t.input_bus_uid,
        "volume_db": _encode_db_json(t.volume_db, "volume_db"),
        "pre_gain_db": t.pre_gain_db,
        "phase_invert": t.phase_invert,
        "pan": t.pan,
        "color_index": t.color_index,
        "events": [_as_dict_event(ev) for ev in t.events],
    }
    if t.muted:
        out["muted"] = True
    if t.vca_group is not None:
        out["vca_group"] = t.vca_group
    if t.inserts:
        out["inserts"] = [_as_dict_insert(i) for i in t.inserts]
    if t.sends:
        out["sends"] = [_as_dict_send(s) for s in t.sends]
    if t.automation_lanes:
        out["automation_lanes"] = [_as_dict_automation_lane(a) for a in t.automation_lanes]
    if t.automation_expanded:
        out["automation_expanded"] = True
    if t.order is not None:
        out["order"] = t.order
    if t.height_px != CPR_TRACK_HEIGHT_DEFAULT_PX:
        out["height_px"] = t.height_px
    return out


def _track_from_dict(raw: object) -> OfflineAudioTrackRequest:
    if not isinstance(raw, Mapping):
        raise CprValidationError(f"Track spec must be an object, got {type(raw).__name__}")
    h_px = _opt_height_from_dict(raw)
    assert h_px is not None
    return OfflineAudioTrackRequest(
        name=_req_str(raw, "name"),
        channels=_opt_int(raw, "channels"),
        folder=_opt_str(raw, "folder"),
        output_bus=_opt_bus_ref(raw, "output_bus"),
        output_bus_enabled=_req_bool(raw.get("output_bus_enabled", True), "output_bus_enabled"),
        input_bus_uid=_opt_int(raw, "input_bus_uid"),
        volume_db=_req_db_float(raw.get("volume_db", 0.0), "volume_db"),
        pre_gain_db=_req_float(raw.get("pre_gain_db", 0.0), "pre_gain_db"),
        phase_invert=_req_bool(raw.get("phase_invert", False), "phase_invert"),
        pan=_req_float(raw.get("pan", 0.0), "pan"),
        muted=_req_bool(raw.get("muted", False), "muted"),
        color_index=_opt_int(raw, "color_index"),
        vca_group=_opt_str(raw, "vca_group"),
        inserts=tuple(_insert_from_dict(i) for i in _req_seq(raw, "inserts")),
        sends=tuple(_send_from_dict(s) for s in _req_seq(raw, "sends")),
        events=tuple(_event_from_dict(ev) for ev in _req_seq(raw, "events")),
        automation_lanes=tuple(_automation_lane_from_dict(a) for a in _req_seq(raw, "automation_lanes")),
        automation_expanded=_req_bool(raw.get("automation_expanded", False), "automation_expanded"),
        order=_opt_int(raw, "order"),
        height_px=h_px,
    )


@dataclass(frozen=True)
class CprSessionSpec:
    """Declarative, JSON-serializable specification for synthesizing a Cubase/Nuendo ``.cpr`` session."""

    sample_rate: float = 48000.0
    bit_depth: int = 24
    is_float: bool = False
    bpm: float = 120.0
    time_signature: tuple[int, int] = (4, 4)
    pan_law_code: int | None = None
    frame_rate_code: int | None = None
    project_name: str = ""
    author: str = ""
    colors: tuple[tuple[str, int], ...] | None = None
    link_groups: tuple[OfflineLinkGroupRequest, ...] = ()
    master_channel: OfflineMasterChannelSpec | None = None
    folders: tuple[OfflineFolderRequest, ...] = ()
    group_channels: tuple[OfflineGroupChannelRequest, ...] = ()
    fx_channels: tuple[OfflineFxChannelRequest, ...] = ()
    vca_faders: tuple[OfflineVcaFaderRequest, ...] = ()
    tracks: tuple[OfflineAudioTrackRequest, ...] = ()
    initial_view: Literal["project", "mixer"] | None = "project"
    deselect_tracks: bool = True
    zoom_left: float | None = None
    zoom_right: float | None = None
    zoom_factor: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this spec to a plain JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "sample_rate": self.sample_rate,
            "bit_depth": self.bit_depth,
            "is_float": self.is_float,
            "bpm": self.bpm,
            "time_signature": list(self.time_signature),
            "project_name": self.project_name,
            "author": self.author,
            "initial_view": self.initial_view,
            "deselect_tracks": self.deselect_tracks,
            "folders": [_as_dict_folder(f) for f in self.folders],
            "tracks": [_as_dict_track(t) for t in self.tracks],
        }
        if self.pan_law_code is not None:
            out["pan_law_code"] = self.pan_law_code
        if self.frame_rate_code is not None:
            out["frame_rate_code"] = self.frame_rate_code
        if self.colors is not None:
            out["colors"] = [[name, argb] for name, argb in self.colors]
        if self.link_groups:
            out["link_groups"] = [_as_dict_link_group(lg) for lg in self.link_groups]
        if self.master_channel is not None:
            out["master_channel"] = _as_dict_master(self.master_channel)
        if self.group_channels:
            out["group_channels"] = [_as_dict_bus_channel(g) for g in self.group_channels]
        if self.fx_channels:
            out["fx_channels"] = [_as_dict_bus_channel(fx) for fx in self.fx_channels]
        if self.vca_faders:
            out["vca_faders"] = [_as_dict_vca(v) for v in self.vca_faders]
        if self.zoom_left is not None:
            out["zoom_left"] = self.zoom_left
        if self.zoom_right is not None:
            out["zoom_right"] = self.zoom_right
        if self.zoom_factor is not None:
            out["zoom_factor"] = self.zoom_factor
        return out

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize this spec to strict RFC 8259 formatted JSON (encoding ``-inf`` dB as ``"-inf"``)."""
        try:
            return json.dumps(self.to_dict(), indent=indent, allow_nan=False)
        except ValueError as exc:
            raise CprValidationError(f"CprSessionSpec contains non-JSON-compliant float value: {exc}") from exc

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CprSessionSpec:
        """Construct a validated :class:`CprSessionSpec` from a mapping."""
        if not isinstance(data, Mapping):
            raise CprValidationError(f"CprSessionSpec expects a mapping, got {type(data).__name__}")
        raw_ts = data.get("time_signature", [4, 4])
        if not isinstance(raw_ts, (list, tuple)) or len(raw_ts) != 2:
            raise CprValidationError(f"Invalid time_signature: {raw_ts!r}")
        ts = (_req_int(raw_ts[0], "time_signature[0]"), _req_int(raw_ts[1], "time_signature[1]"))
        raw_view = data.get("initial_view", "project")
        view_val: Literal["project", "mixer"] | None
        if raw_view is None:
            view_val = None
        elif raw_view in ("project", "mixer"):
            view_val = raw_view
        else:
            raise CprValidationError(f"initial_view must be 'project', 'mixer', or None, got {raw_view!r}")
        raw_mc = data.get("master_channel")
        zl, zr, zf = _validate_zoom_triple(
            _opt_float(data, "zoom_left"),
            _opt_float(data, "zoom_right"),
            _opt_float(data, "zoom_factor"),
        )
        return cls(
            sample_rate=_req_float(data.get("sample_rate", 48000.0), "sample_rate"),
            bit_depth=_req_int(data.get("bit_depth", 24), "bit_depth"),
            is_float=_req_bool(data.get("is_float", False), "is_float"),
            bpm=_req_float(data.get("bpm", 120.0), "bpm"),
            time_signature=ts,
            pan_law_code=_opt_int(data, "pan_law_code"),
            frame_rate_code=_opt_int(data, "frame_rate_code"),
            project_name=_opt_str(data, "project_name", "") or "",
            author=_opt_str(data, "author", "") or "",
            colors=_parse_colors(data),
            link_groups=tuple(_link_group_from_dict(lg) for lg in _req_seq(data, "link_groups")),
            master_channel=_master_from_dict(raw_mc) if raw_mc is not None else None,
            folders=tuple(_folder_from_dict(f) for f in _req_seq(data, "folders")),
            group_channels=tuple(_group_channel_from_dict(g) for g in _req_seq(data, "group_channels")),
            fx_channels=tuple(_fx_channel_from_dict(fx) for fx in _req_seq(data, "fx_channels")),
            vca_faders=tuple(_vca_from_dict(v) for v in _req_seq(data, "vca_faders")),
            tracks=tuple(_track_from_dict(t) for t in _req_seq(data, "tracks")),
            initial_view=view_val,
            deselect_tracks=_req_bool(data.get("deselect_tracks", True), "deselect_tracks"),
            zoom_left=zl,
            zoom_right=zr,
            zoom_factor=zf,
        )

    @classmethod
    def from_json(cls, text: str) -> CprSessionSpec:
        """Deserialize a :class:`CprSessionSpec` from a strict RFC 8259 JSON string."""
        try:
            loaded = json.loads(text, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise CprValidationError(f"Invalid CprSessionSpec JSON: {exc}") from exc
        if not isinstance(loaded, Mapping):
            raise CprValidationError("CprSessionSpec JSON root must be an object")
        return cls.from_dict(loaded)

    @classmethod
    def from_file(cls, path: Path | str) -> CprSessionSpec:
        """Read and deserialize a :class:`CprSessionSpec` from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def to_request(
        self,
        *,
        template_path: Path | str | None = None,
        template_bytes: bytes | None = None,
        project_dir: str = "",
        audio_dir: Path | str | None = None,
        copy_audio_files: bool = False,
        folder_insert_position: Literal["end", "before_vca"] = "end",
    ) -> OfflineCprWriteRequest:
        """Convert this declarative spec into an :class:`OfflineCprWriteRequest`."""
        return OfflineCprWriteRequest(
            template_path=template_path,
            template_bytes=template_bytes,
            sample_rate=self.sample_rate,
            bit_depth=self.bit_depth,
            is_float=self.is_float,
            bpm=self.bpm,
            time_signature=self.time_signature,
            pan_law_code=self.pan_law_code,
            frame_rate_code=self.frame_rate_code,
            project_name=self.project_name,
            project_dir=project_dir,
            author=self.author,
            audio_dir=audio_dir,
            copy_audio_files=copy_audio_files,
            colors=self.colors,
            link_groups=self.link_groups,
            master_channel=self.master_channel,
            folders=self.folders,
            group_channels=self.group_channels,
            fx_channels=self.fx_channels,
            vca_faders=self.vca_faders,
            tracks=self.tracks,
            initial_view=self.initial_view,
            deselect_tracks=self.deselect_tracks,
            zoom_left=self.zoom_left,
            zoom_right=self.zoom_right,
            zoom_factor=self.zoom_factor,
            folder_insert_position=folder_insert_position,
        )


def _coerce_arrangements(raw: object, label: str) -> tuple[tuple[int, ...], ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise CprValidationError(f"{label} must be a sequence of speaker-code sequences, got {raw!r}")
    rows: list[tuple[int, ...]] = []
    for idx, row in enumerate(raw):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or not row:
            raise CprValidationError(f"{label}[{idx}] must be a non-empty sequence of ints, got {row!r}")
        vals = tuple(_req_int(v, f"{label}[{idx}]") for v in row)
        if any(v < 0 for v in vals):
            raise CprValidationError(f"{label}[{idx}] speaker codes must be non-negative, got {row!r}")
        rows.append(vals)
    return tuple(rows)


def _coerce_state_bytes(raw: object, label: str) -> bytes:
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise CprValidationError(f"{label} must be bytes-like, got {type(raw).__name__}")
    return bytes(raw)


def _validate_insert_spec(spec: OfflineInsertSpec) -> OfflineInsertSpec:
    if not isinstance(spec, OfflineInsertSpec):
        raise CprValidationError(f"Insert spec must be OfflineInsertSpec, got {type(spec).__name__}")
    _req_bool(spec.active, "active")
    _req_int(spec.audio_input_count, "audio_input_count")
    _req_int(spec.audio_output_count, "audio_output_count")
    if spec.slot_index is not None:
        _req_int(spec.slot_index, "slot_index")
    _coerce_arrangements(spec.input_arrangements, "input_arrangements")
    _coerce_arrangements(spec.output_arrangements, "output_arrangements")
    _coerce_state_bytes(spec.audio_component, "audio_component")
    _coerce_state_bytes(spec.edit_controller, "edit_controller")
    if spec.bypass_tag is not None:
        tag = _req_int(spec.bypass_tag, "bypass_tag")
        if not (0 <= tag <= 0xFFFFFFFF):
            raise CprValidationError(f"bypass_tag must be in 0..0xFFFFFFFF, got {tag!r}")
    return spec


def _make_send_spec(
    destination: str | int,
    *,
    level_db: float = 0.0,
    enabled: bool = True,
    pre_fader: bool = False,
    pan: float = 0.0,
    slot_index: int | None = None,
) -> OfflineSendSpec:
    return OfflineSendSpec(
        destination=_req_bus_ref(destination, "destination"),
        level_db=_req_db_float(level_db, "level_db"),
        enabled=_req_bool(enabled, "enabled"),
        pre_fader=_req_bool(pre_fader, "pre_fader"),
        pan=_req_float(pan, "pan"),
        slot_index=None if slot_index is None else _req_int(slot_index, "slot_index"),
    )


class CprBusBuilder:
    """Fluent handle for configuring one Group Channel or FX Channel inside :class:`CprSessionBuilder`."""

    def __init__(self, req: OfflineGroupChannelRequest | OfflineFxChannelRequest) -> None:
        self._is_group: bool = isinstance(req, OfflineGroupChannelRequest)
        self._name = req.name
        self._channels = req.channels
        self._folder = req.folder
        self._link_to_folder = req.link_to_folder if isinstance(req, OfflineGroupChannelRequest) else False
        self._output_bus = req.output_bus
        self._output_bus_enabled = req.output_bus_enabled
        self._volume_db = req.volume_db
        self._pre_gain_db = req.pre_gain_db
        self._phase_invert = req.phase_invert
        self._pan = req.pan
        self._muted = req.muted
        self._color_index = req.color_index
        self._vca_group = req.vca_group
        self._inserts: list[OfflineInsertSpec] = list(req.inserts)
        self._sends: list[OfflineSendSpec] = list(req.sends)
        self._automation_lanes: list[CprAutomationLaneSpec] = list(req.automation_lanes)
        self._automation_expanded: bool = req.automation_expanded
        self._order = req.order
        self._height_px: int = req.height_px

    def set_volume(self, volume_db: float) -> CprBusBuilder:
        self._volume_db = _req_db_float(volume_db, "volume_db")
        return self

    def set_pre_gain(self, pre_gain_db: float) -> CprBusBuilder:
        self._pre_gain_db = _req_float(pre_gain_db, "pre_gain_db")
        return self

    def set_pan(self, pan: float) -> CprBusBuilder:
        self._pan = _req_float(pan, "pan")
        return self

    def set_phase(self, phase_invert: bool) -> CprBusBuilder:
        self._phase_invert = _req_bool(phase_invert, "phase_invert")
        return self

    def set_muted(self, muted: bool) -> CprBusBuilder:
        self._muted = _req_bool(muted, "muted")
        return self

    def set_color(self, color_index: int | None) -> CprBusBuilder:
        if color_index is not None:
            _req_int(color_index, "color_index")
        self._color_index = color_index
        return self

    def set_output_bus(self, output_bus: str | int | None) -> CprBusBuilder:
        if output_bus is not None:
            _req_bus_ref(output_bus, "output_bus")
        self._output_bus = output_bus
        return self

    def set_output_bus_enabled(self, enabled: bool) -> CprBusBuilder:
        self._output_bus_enabled = _req_bool(enabled, "output_bus_enabled")
        return self

    def set_vca_group(self, vca_group: str | None) -> CprBusBuilder:
        if vca_group is not None and not isinstance(vca_group, str):
            raise CprValidationError(f"vca_group must be str or None, got {vca_group!r}")
        self._vca_group = vca_group
        return self

    def add_insert(
        self,
        plugin_name: str,
        plugin_uid: str,
        *,
        slot_index: int | None = None,
        active: bool = True,
        audio_input_count: int = 1,
        audio_output_count: int = 1,
        input_arrangements: Sequence[Sequence[int]] = (),
        output_arrangements: Sequence[Sequence[int]] = (),
        audio_component: bytes = b"",
        edit_controller: bytes = b"",
        bypass_tag: int | None = None,
    ) -> CprBusBuilder:
        """Append one VST3 insert slot (0..15) to this Group or FX Channel."""
        self._inserts.append(
            _validate_insert_spec(
                OfflineInsertSpec(
                    plugin_name=plugin_name,
                    plugin_uid=plugin_uid,
                    slot_index=slot_index,
                    active=active,
                    audio_input_count=audio_input_count,
                    audio_output_count=audio_output_count,
                    input_arrangements=_coerce_arrangements(input_arrangements, "input_arrangements"),
                    output_arrangements=_coerce_arrangements(output_arrangements, "output_arrangements"),
                    audio_component=_coerce_state_bytes(audio_component, "audio_component"),
                    edit_controller=_coerce_state_bytes(edit_controller, "edit_controller"),
                    bypass_tag=bypass_tag,
                )
            )
        )
        return self

    def add_send(
        self,
        destination: str | int,
        *,
        level_db: float = 0.0,
        enabled: bool = True,
        pre_fader: bool = False,
        pan: float = 0.0,
        slot_index: int | None = None,
    ) -> CprBusBuilder:
        """Append one Send slot (0..15) routing to a Group/FX bus name or bus UID."""
        self._sends.append(
            _make_send_spec(destination, level_db=level_db, enabled=enabled, pre_fader=pre_fader, pan=pan, slot_index=slot_index)
        )
        return self

    def add_automation(self, lane: CprAutomationLaneSpec) -> CprBusBuilder:
        """Append one automation lane to this Group or FX Channel."""
        self._automation_lanes.append(_validate_auto_lane_spec(lane))
        return self

    def set_automation_expanded(self, expanded: bool) -> CprBusBuilder:
        """Set whether this Group or FX Channel opens with its automation subtracks expanded."""
        self._automation_expanded = _req_bool(expanded, "automation_expanded")
        return self

    def set_height(
        self,
        *,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> CprBusBuilder:
        """Set this Group or FX Channel's vertical row height (``0.5`` or whole ``>= 1`` rows, or pixels)."""
        h_px = _resolve_builder_height(height_rows, height_px, default_px=None)
        if h_px is None:
            raise CprValidationError("Specify either height_rows or height_px")
        self._height_px = h_px
        return self

    def to_group_request(self) -> OfflineGroupChannelRequest:
        if not self._is_group:
            raise CprValidationError("Cannot convert FX CprBusBuilder to OfflineGroupChannelRequest")
        return OfflineGroupChannelRequest(
            name=self._name,
            channels=self._channels,
            folder=self._folder,
            link_to_folder=self._link_to_folder,
            output_bus=self._output_bus,
            output_bus_enabled=self._output_bus_enabled,
            volume_db=self._volume_db,
            pre_gain_db=self._pre_gain_db,
            phase_invert=self._phase_invert,
            pan=self._pan,
            muted=self._muted,
            color_index=self._color_index,
            vca_group=self._vca_group,
            inserts=tuple(self._inserts),
            sends=tuple(self._sends),
            automation_lanes=tuple(self._automation_lanes),
            automation_expanded=self._automation_expanded,
            order=self._order,
            height_px=self._height_px,
        )

    def to_fx_request(self) -> OfflineFxChannelRequest:
        if self._is_group:
            raise CprValidationError("Cannot convert Group CprBusBuilder to OfflineFxChannelRequest")
        return OfflineFxChannelRequest(
            name=self._name,
            channels=self._channels,
            folder=self._folder,
            output_bus=self._output_bus,
            output_bus_enabled=self._output_bus_enabled,
            volume_db=self._volume_db,
            pre_gain_db=self._pre_gain_db,
            phase_invert=self._phase_invert,
            pan=self._pan,
            muted=self._muted,
            color_index=self._color_index,
            vca_group=self._vca_group,
            inserts=tuple(self._inserts),
            sends=tuple(self._sends),
            automation_lanes=tuple(self._automation_lanes),
            automation_expanded=self._automation_expanded,
            order=self._order,
            height_px=self._height_px,
        )


class CprVcaBuilder:
    """Fluent handle for configuring one VCA Fader Track inside :class:`CprSessionBuilder`."""

    def __init__(self, req: OfflineVcaFaderRequest) -> None:
        self._name = req.name
        self._controls_group = req.controls_group
        self._folder = req.folder
        self._volume_db = req.volume_db
        self._muted = req.muted
        self._color_index = req.color_index
        self._vca_group = req.vca_group
        self._automation_lanes: list[CprAutomationLaneSpec] = list(req.automation_lanes)
        self._automation_expanded: bool = req.automation_expanded
        self._order = req.order
        self._height_px: int = req.height_px

    def set_volume(self, volume_db: float) -> CprVcaBuilder:
        self._volume_db = _req_db_float(volume_db, "volume_db")
        return self

    def set_muted(self, muted: bool) -> CprVcaBuilder:
        self._muted = _req_bool(muted, "muted")
        return self

    def set_color(self, color_index: int | None) -> CprVcaBuilder:
        if color_index is not None:
            _req_int(color_index, "color_index")
        self._color_index = color_index
        return self

    def set_controls_group(self, controls_group: str | None) -> CprVcaBuilder:
        if controls_group is not None and not isinstance(controls_group, str):
            raise CprValidationError(f"controls_group must be str or None, got {controls_group!r}")
        self._controls_group = controls_group
        return self

    def set_vca_group(self, vca_group: str | None) -> CprVcaBuilder:
        if vca_group is not None and not isinstance(vca_group, str):
            raise CprValidationError(f"vca_group must be str or None, got {vca_group!r}")
        self._vca_group = vca_group
        return self

    def add_automation(self, lane: CprAutomationLaneSpec) -> CprVcaBuilder:
        """Append one automation lane to this VCA Fader Track."""
        self._automation_lanes.append(_validate_auto_lane_spec(lane))
        return self

    def set_automation_expanded(self, expanded: bool) -> CprVcaBuilder:
        """Set whether this VCA Fader Track opens with its automation subtracks expanded."""
        self._automation_expanded = _req_bool(expanded, "automation_expanded")
        return self

    def set_height(
        self,
        *,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> CprVcaBuilder:
        """Set this VCA Fader Track's vertical row height (``0.5`` or whole ``>= 1`` rows, or pixels)."""
        h_px = _resolve_builder_height(height_rows, height_px, default_px=None)
        if h_px is None:
            raise CprValidationError("Specify either height_rows or height_px")
        self._height_px = h_px
        return self

    def to_request(self) -> OfflineVcaFaderRequest:
        return OfflineVcaFaderRequest(
            name=self._name,
            controls_group=self._controls_group,
            folder=self._folder,
            volume_db=self._volume_db,
            muted=self._muted,
            color_index=self._color_index,
            vca_group=self._vca_group,
            automation_lanes=tuple(self._automation_lanes),
            automation_expanded=self._automation_expanded,
            order=self._order,
            height_px=self._height_px,
        )


class CprTrackBuilder:
    """Fluent handle for configuring one audio track inside :class:`CprSessionBuilder`."""

    def __init__(self, track_req: OfflineAudioTrackRequest) -> None:
        self._name = track_req.name
        self._channels = track_req.channels
        self._folder = track_req.folder
        self._output_bus = track_req.output_bus
        self._output_bus_enabled = track_req.output_bus_enabled
        self._input_bus_uid = track_req.input_bus_uid
        self._volume_db = track_req.volume_db
        self._pre_gain_db = track_req.pre_gain_db
        self._phase_invert = track_req.phase_invert
        self._pan = track_req.pan
        self._muted = track_req.muted
        self._color_index = track_req.color_index
        self._vca_group = track_req.vca_group
        self._inserts: list[OfflineInsertSpec] = list(track_req.inserts)
        self._sends: list[OfflineSendSpec] = list(track_req.sends)
        self._events: list[OfflineAudioEventSpec] = list(track_req.events)
        self._automation_lanes: list[CprAutomationLaneSpec] = list(track_req.automation_lanes)
        self._automation_expanded: bool = track_req.automation_expanded
        self._order = track_req.order
        self._height_px: int = track_req.height_px

    def set_volume(self, volume_db: float) -> CprTrackBuilder:
        self._volume_db = _req_db_float(volume_db, "volume_db")
        return self

    def set_pre_gain(self, pre_gain_db: float) -> CprTrackBuilder:
        self._pre_gain_db = _req_float(pre_gain_db, "pre_gain_db")
        return self

    def set_pan(self, pan: float) -> CprTrackBuilder:
        self._pan = _req_float(pan, "pan")
        return self

    def set_phase(self, phase_invert: bool) -> CprTrackBuilder:
        self._phase_invert = _req_bool(phase_invert, "phase_invert")
        return self

    def set_muted(self, muted: bool) -> CprTrackBuilder:
        self._muted = _req_bool(muted, "muted")
        return self

    def set_color(self, color_index: int | None) -> CprTrackBuilder:
        if color_index is not None:
            _req_int(color_index, "color_index")
        self._color_index = color_index
        return self

    def set_output_bus(self, output_bus: str | int | None) -> CprTrackBuilder:
        if output_bus is not None:
            _req_bus_ref(output_bus, "output_bus")
        self._output_bus = output_bus
        return self

    def set_output_bus_enabled(self, enabled: bool) -> CprTrackBuilder:
        self._output_bus_enabled = _req_bool(enabled, "output_bus_enabled")
        return self

    def set_vca_group(self, vca_group: str | None) -> CprTrackBuilder:
        if vca_group is not None and not isinstance(vca_group, str):
            raise CprValidationError(f"vca_group must be str or None, got {vca_group!r}")
        self._vca_group = vca_group
        return self

    def add_insert(
        self,
        plugin_name: str,
        plugin_uid: str,
        *,
        slot_index: int | None = None,
        active: bool = True,
        audio_input_count: int = 1,
        audio_output_count: int = 1,
        input_arrangements: Sequence[Sequence[int]] = (),
        output_arrangements: Sequence[Sequence[int]] = (),
        audio_component: bytes = b"",
        edit_controller: bytes = b"",
        bypass_tag: int | None = None,
    ) -> CprTrackBuilder:
        """Append one VST3 insert slot (0..15) to this audio track."""
        self._inserts.append(
            _validate_insert_spec(
                OfflineInsertSpec(
                    plugin_name=plugin_name,
                    plugin_uid=plugin_uid,
                    slot_index=slot_index,
                    active=active,
                    audio_input_count=audio_input_count,
                    audio_output_count=audio_output_count,
                    input_arrangements=_coerce_arrangements(input_arrangements, "input_arrangements"),
                    output_arrangements=_coerce_arrangements(output_arrangements, "output_arrangements"),
                    audio_component=_coerce_state_bytes(audio_component, "audio_component"),
                    edit_controller=_coerce_state_bytes(edit_controller, "edit_controller"),
                    bypass_tag=bypass_tag,
                )
            )
        )
        return self

    def add_send(
        self,
        destination: str | int,
        *,
        level_db: float = 0.0,
        enabled: bool = True,
        pre_fader: bool = False,
        pan: float = 0.0,
        slot_index: int | None = None,
    ) -> CprTrackBuilder:
        """Append one Send slot (0..15) routing to a Group/FX bus name or bus UID."""
        self._sends.append(
            _make_send_spec(destination, level_db=level_db, enabled=enabled, pre_fader=pre_fader, pan=pan, slot_index=slot_index)
        )
        return self

    def add_event(
        self,
        wav_path: Path | str,
        *,
        clip_name: str | None = None,
        event_name: str | None = None,
        start_ticks: float = 0.0,
        start_sec: float | None = None,
        length_ticks: float | None = None,
        length_sec: float | None = None,
        offset_ticks: float = 0.0,
        offset_sec: float | None = None,
        gain_db: float = 0.0,
        muted: bool = False,
        fade_in_ticks: float = 0.0,
        fade_in_ms: float | None = None,
        fade_out_ticks: float = 0.0,
        fade_out_ms: float | None = None,
        frames: int | None = None,
        sample_rate: float | None = None,
        bit_depth: int | None = None,
        channels: int | None = None,
        wav_dir: str | None = None,
        volume_curve: Sequence[OfflineVolumeCurvePoint] = (),
    ) -> CprTrackBuilder:
        """Append one audio event or Strip Silence subclip (with optional dynamic volume curve) to this track."""
        self._events.append(
            OfflineAudioEventSpec(
                wav_path=str(wav_path),
                clip_name=clip_name,
                event_name=event_name,
                start_ticks=start_ticks,
                start_sec=start_sec,
                length_ticks=length_ticks,
                length_sec=length_sec,
                offset_ticks=offset_ticks,
                offset_sec=offset_sec,
                gain_db=gain_db,
                muted=muted,
                fade_in_ticks=fade_in_ticks,
                fade_in_ms=fade_in_ms,
                fade_out_ticks=fade_out_ticks,
                fade_out_ms=fade_out_ms,
                frames=frames,
                sample_rate=sample_rate,
                bit_depth=bit_depth,
                channels=channels,
                wav_dir=wav_dir,
                volume_curve=tuple(volume_curve),
            )
        )
        return self

    def add_automation(self, lane: CprAutomationLaneSpec) -> CprTrackBuilder:
        """Append one automation lane to this audio track."""
        self._automation_lanes.append(_validate_auto_lane_spec(lane))
        return self

    def set_automation_expanded(self, expanded: bool) -> CprTrackBuilder:
        """Set whether this audio track opens with its automation subtracks expanded."""
        self._automation_expanded = _req_bool(expanded, "automation_expanded")
        return self

    def set_height(
        self,
        *,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> CprTrackBuilder:
        """Set this audio track's vertical row height (``0.5`` or whole ``>= 1`` rows, or pixels)."""
        h_px = _resolve_builder_height(height_rows, height_px, default_px=None)
        if h_px is None:
            raise CprValidationError("Specify either height_rows or height_px")
        self._height_px = h_px
        return self

    def to_request(self) -> OfflineAudioTrackRequest:
        return OfflineAudioTrackRequest(
            name=self._name,
            channels=self._channels,
            folder=self._folder,
            output_bus=self._output_bus,
            output_bus_enabled=self._output_bus_enabled,
            input_bus_uid=self._input_bus_uid,
            volume_db=self._volume_db,
            pre_gain_db=self._pre_gain_db,
            phase_invert=self._phase_invert,
            pan=self._pan,
            muted=self._muted,
            color_index=self._color_index,
            vca_group=self._vca_group,
            inserts=tuple(self._inserts),
            sends=tuple(self._sends),
            events=tuple(self._events),
            automation_lanes=tuple(self._automation_lanes),
            automation_expanded=self._automation_expanded,
            order=self._order,
            height_px=self._height_px,
        )


def _max_spec_order(spec: CprSessionSpec) -> int:
    orders: list[int] = []
    for coll in (spec.folders, spec.group_channels, spec.fx_channels, spec.vca_faders, spec.tracks):
        for item in coll:
            if item.order is not None:
                orders.append(item.order)
    return max(orders) + 1 if orders else 0


class CprSessionBuilder:
    """Ergonomic zero-donor (or template-backed) Cubase/Nuendo ``.cpr`` session builder."""

    def __init__(
        self,
        *,
        sample_rate: float = 48000.0,
        bit_depth: int = 24,
        is_float: bool = False,
        bpm: float = 120.0,
        time_signature: tuple[int, int] = (4, 4),
        pan_law_code: int | None = None,
        frame_rate_code: int | None = None,
        project_name: str = "",
        author: str = "",
        initial_view: Literal["project", "mixer"] | None = "project",
        deselect_tracks: bool = True,
        template_path: Path | str | None = None,
        template_bytes: bytes | None = None,
    ) -> None:
        self._sample_rate = _req_float(sample_rate, "sample_rate")
        self._bit_depth = _req_int(bit_depth, "bit_depth")
        self._is_float = _req_bool(is_float, "is_float")
        self._bpm = _req_float(bpm, "bpm")
        if not isinstance(time_signature, tuple) or len(time_signature) != 2:
            raise CprValidationError(f"time_signature must be a (numerator, denominator) tuple, got {time_signature!r}")
        self._time_signature = (_req_int(time_signature[0], "time_signature[0]"), _req_int(time_signature[1], "time_signature[1]"))
        self._pan_law_code = None if pan_law_code is None else _req_int(pan_law_code, "pan_law_code")
        self._frame_rate_code = None if frame_rate_code is None else _req_int(frame_rate_code, "frame_rate_code")
        if initial_view is not None and initial_view not in ("project", "mixer"):
            raise CprValidationError(f"initial_view must be 'project', 'mixer', or None, got {initial_view!r}")
        self._initial_view: Literal["project", "mixer"] | None = initial_view
        self._deselect_tracks = _req_bool(deselect_tracks, "deselect_tracks")
        self._project_name = project_name
        self._author = author
        self._template_path = template_path
        self._template_bytes = template_bytes
        self._colors: tuple[tuple[str, int], ...] | None = None
        self._link_groups: list[OfflineLinkGroupRequest] = []
        self._master_channel: OfflineMasterChannelSpec | None = None
        self._folders: list[OfflineFolderRequest] = []
        self._group_channels: list[CprBusBuilder] = []
        self._fx_channels: list[CprBusBuilder] = []
        self._vca_faders: list[CprVcaBuilder] = []
        self._tracks: list[CprTrackBuilder] = []
        self._next_order: int = 0
        self._zoom_left: float | None = None
        self._zoom_right: float | None = None
        self._zoom_factor: float | None = None

    def set_window_zoom(
        self,
        *,
        zoom_left: float | None = None,
        zoom_right: float | None = None,
        zoom_factor: float | None = None,
    ) -> CprSessionBuilder:
        """Set the opening Project window horizontal zoom (seconds left/right and seconds-per-pixel factor)."""
        self._zoom_left, self._zoom_right, self._zoom_factor = _validate_zoom_triple(zoom_left, zoom_right, zoom_factor)
        return self

    def _alloc_order(self, explicit: int | None) -> int:
        if explicit is not None:
            val = _req_int(explicit, "order")
            self._next_order = max(self._next_order, val + 1)
            return val
        val = self._next_order
        self._next_order += 1
        return val

    def set_colors(self, colors: Sequence[tuple[str, int]]) -> CprSessionBuilder:
        """Set a custom ``UColorSet`` project color palette (sequence of ``(name, 0xFFRRGGBB)`` pairs)."""
        if isinstance(colors, (str, bytes)) or not isinstance(colors, Sequence) or not colors:
            raise CprValidationError("colors palette must be a non-empty sequence of (name, argb) pairs")
        parsed: list[tuple[str, int]] = []
        for idx, entry in enumerate(colors):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2 or not isinstance(entry[0], str):
                raise CprValidationError(f"colors[{idx}] must be a (name, argb) pair, got {entry!r}")
            parsed.append((entry[0], _req_argb_int(entry[1], f"colors[{idx}][1]")))
        self._colors = tuple(parsed)
        return self

    def add_link_group(self, group_id: str, name: str, *, includes: Sequence[str] = ()) -> CprSessionBuilder:
        """Register one ``Devices -> Mixer -> ChannelLink/groups`` entry."""
        if not isinstance(group_id, str) or not group_id.strip():
            raise CprValidationError(f"Link group_id must be a non-empty string, got {group_id!r}")
        if not isinstance(name, str) or not name.strip():
            raise CprValidationError(f"Link group name must be a non-empty string, got {name!r}")
        if isinstance(includes, (str, bytes)) or not isinstance(includes, Sequence):
            raise CprValidationError(f"Link group includes must be a sequence of strings, got {includes!r}")
        clean_inc: list[str] = []
        for idx, item in enumerate(includes):
            if not isinstance(item, str) or not item.strip():
                raise CprValidationError(f"includes[{idx}] must be a non-empty string, got {item!r}")
            clean_inc.append(item.strip())
        self._link_groups.append(OfflineLinkGroupRequest(group_id=group_id.strip(), name=name.strip(), includes=tuple(clean_inc)))
        return self

    def configure_master(
        self,
        *,
        volume_db: float = 0.0,
        pre_gain_db: float = 0.0,
        phase_invert: bool = False,
        muted: bool = False,
        inserts: Sequence[OfflineInsertSpec] = (),
        automation_lanes: Sequence[CprAutomationLaneSpec] = (),
        automation_expanded: bool = False,
    ) -> CprSessionBuilder:
        """Configure ``Stereo Out`` master channel fader, pre-gain, mute, inserts, and automation."""
        if isinstance(inserts, (str, bytes)) or not isinstance(inserts, Sequence):
            raise CprValidationError(f"master inserts must be a sequence of OfflineInsertSpec, got {inserts!r}")
        if isinstance(automation_lanes, (str, bytes)) or not isinstance(automation_lanes, Sequence):
            raise CprValidationError(
                f"master automation_lanes must be a sequence of CprAutomationLaneSpec, got {automation_lanes!r}"
            )
        validated_ins = tuple(_validate_insert_spec(ins) for ins in inserts)
        validated_lanes = tuple(_validate_auto_lane_spec(lane) for lane in automation_lanes)
        self._master_channel = OfflineMasterChannelSpec(
            volume_db=_req_db_float(volume_db, "volume_db"),
            pre_gain_db=_req_float(pre_gain_db, "pre_gain_db"),
            phase_invert=_req_bool(phase_invert, "phase_invert"),
            muted=_req_bool(muted, "muted"),
            inserts=validated_ins,
            automation_lanes=validated_lanes,
            automation_expanded=_req_bool(automation_expanded, "automation_expanded"),
        )
        return self

    def add_folder(
        self,
        name: str,
        *,
        parent: str | None = None,
        color_index: int | None = None,
        expanded: bool = True,
        order: int | None = None,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> str:
        """Add a Folder Track and return its slash-delimited folder path for child assignment."""
        clean = name.strip() if isinstance(name, str) else ""
        if not clean:
            raise CprValidationError("Folder name must be non-empty")
        if "/" in clean:
            raise CprValidationError(f"Folder name {name!r} cannot contain '/'")
        if parent is not None and not isinstance(parent, str):
            raise CprValidationError(f"Folder parent must be a string or None, got {parent!r}")
        h_px = _resolve_builder_height(height_rows, height_px)
        assert h_px is not None
        clean_parent = parent.strip() if parent else None
        self._folders.append(
            OfflineFolderRequest(
                name=clean,
                parent_folder=clean_parent,
                color_index=color_index,
                expanded=_req_bool(expanded, "expanded"),
                order=self._alloc_order(order),
                height_px=h_px,
            )
        )
        return f"{clean_parent}/{clean}" if clean_parent else clean

    def add_group_channel(
        self,
        name: str,
        *,
        channels: int = 2,
        folder: str | None = None,
        link_to_folder: bool = False,
        output_bus: str | int | None = None,
        output_bus_enabled: bool = True,
        volume_db: float = 0.0,
        pre_gain_db: float = 0.0,
        phase_invert: bool = False,
        pan: float = 0.0,
        muted: bool = False,
        color_index: int | None = None,
        vca_group: str | None = None,
        order: int | None = None,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> CprBusBuilder:
        """Add a Mono or Stereo Group Channel (``Type=2``) and return its fluent :class:`CprBusBuilder`."""
        if not isinstance(name, str) or not name.strip():
            raise CprValidationError(f"Group channel name must be non-empty, got {name!r}")
        validate_volume_db(volume_db)
        validate_pre_gain_db(pre_gain_db)
        validate_pan(pan)
        h_px = _resolve_builder_height(height_rows, height_px)
        assert h_px is not None
        bb = CprBusBuilder(
            OfflineGroupChannelRequest(
                name=name,
                channels=channels,
                folder=folder,
                link_to_folder=_req_bool(link_to_folder, "link_to_folder"),
                output_bus=output_bus,
                output_bus_enabled=_req_bool(output_bus_enabled, "output_bus_enabled"),
                volume_db=float(volume_db),
                pre_gain_db=float(pre_gain_db),
                phase_invert=_req_bool(phase_invert, "phase_invert"),
                pan=float(pan),
                muted=_req_bool(muted, "muted"),
                color_index=color_index,
                vca_group=vca_group,
                order=self._alloc_order(order),
                height_px=h_px,
            )
        )
        self._group_channels.append(bb)
        return bb

    def add_fx_channel(
        self,
        name: str,
        *,
        channels: int = 2,
        folder: str | None = None,
        output_bus: str | int | None = None,
        output_bus_enabled: bool = True,
        volume_db: float = 0.0,
        pre_gain_db: float = 0.0,
        phase_invert: bool = False,
        pan: float = 0.0,
        muted: bool = False,
        color_index: int | None = None,
        vca_group: str | None = None,
        order: int | None = None,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> CprBusBuilder:
        """Add a Mono or Stereo FX Channel (``Type=6``) and return its fluent :class:`CprBusBuilder`."""
        if not isinstance(name, str) or not name.strip():
            raise CprValidationError(f"FX channel name must be non-empty, got {name!r}")
        validate_volume_db(volume_db)
        validate_pre_gain_db(pre_gain_db)
        validate_pan(pan)
        h_px = _resolve_builder_height(height_rows, height_px)
        assert h_px is not None
        bb = CprBusBuilder(
            OfflineFxChannelRequest(
                name=name,
                channels=channels,
                folder=folder,
                output_bus=output_bus,
                output_bus_enabled=_req_bool(output_bus_enabled, "output_bus_enabled"),
                volume_db=float(volume_db),
                pre_gain_db=float(pre_gain_db),
                phase_invert=_req_bool(phase_invert, "phase_invert"),
                pan=float(pan),
                muted=_req_bool(muted, "muted"),
                color_index=color_index,
                vca_group=vca_group,
                order=self._alloc_order(order),
                height_px=h_px,
            )
        )
        self._fx_channels.append(bb)
        return bb

    def add_vca_fader(
        self,
        name: str,
        *,
        controls_group: str | None = None,
        folder: str | None = None,
        volume_db: float = 0.0,
        muted: bool = False,
        color_index: int | None = None,
        vca_group: str | None = None,
        order: int | None = None,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> CprVcaBuilder:
        """Add a VCA Fader Track (``Type=19``) and return its fluent :class:`CprVcaBuilder`."""
        if not isinstance(name, str) or not name.strip():
            raise CprValidationError(f"VCA fader name must be non-empty, got {name!r}")
        validate_volume_db(volume_db)
        h_px = _resolve_builder_height(height_rows, height_px)
        assert h_px is not None
        vb = CprVcaBuilder(
            OfflineVcaFaderRequest(
                name=name,
                controls_group=controls_group,
                folder=folder,
                volume_db=float(volume_db),
                muted=_req_bool(muted, "muted"),
                color_index=color_index,
                vca_group=vca_group,
                order=self._alloc_order(order),
                height_px=h_px,
            )
        )
        self._vca_faders.append(vb)
        return vb

    def add_audio_track(
        self,
        name: str,
        *,
        channels: int | None = None,
        folder: str | None = None,
        output_bus: str | int | None = None,
        output_bus_enabled: bool = True,
        input_bus_uid: int | None = None,
        volume_db: float = 0.0,
        pre_gain_db: float = 0.0,
        phase_invert: bool = False,
        pan: float = 0.0,
        muted: bool = False,
        color_index: int | None = None,
        vca_group: str | None = None,
        order: int | None = None,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> CprTrackBuilder:
        """Add a Mono or Stereo Audio Track and return its fluent :class:`CprTrackBuilder`."""
        if not isinstance(name, str) or not name.strip():
            raise CprValidationError(f"Track name must be non-empty, got {name!r}")
        validate_volume_db(volume_db)
        validate_pre_gain_db(pre_gain_db)
        validate_pan(pan)
        h_px = _resolve_builder_height(height_rows, height_px)
        assert h_px is not None
        tb = CprTrackBuilder(
            OfflineAudioTrackRequest(
                name=name,
                channels=channels,
                folder=folder,
                output_bus=output_bus,
                output_bus_enabled=_req_bool(output_bus_enabled, "output_bus_enabled"),
                input_bus_uid=input_bus_uid,
                volume_db=float(volume_db),
                pre_gain_db=float(pre_gain_db),
                phase_invert=_req_bool(phase_invert, "phase_invert"),
                pan=float(pan),
                muted=_req_bool(muted, "muted"),
                color_index=color_index,
                vca_group=vca_group,
                order=self._alloc_order(order),
                height_px=h_px,
            )
        )
        self._tracks.append(tb)
        return tb

    def to_spec(
        self,
        *,
        initial_view: Literal["project", "mixer"] | None = _UNSET,
        deselect_tracks: bool = _UNSET,
    ) -> CprSessionSpec:
        """Export the builder state as an immutable, JSON-serializable :class:`CprSessionSpec`."""
        eff_view = self._initial_view if initial_view is _UNSET else initial_view
        eff_desel = self._deselect_tracks if deselect_tracks is _UNSET else _req_bool(deselect_tracks, "deselect_tracks")
        return CprSessionSpec(
            sample_rate=self._sample_rate,
            bit_depth=self._bit_depth,
            is_float=self._is_float,
            bpm=self._bpm,
            time_signature=self._time_signature,
            pan_law_code=self._pan_law_code,
            frame_rate_code=self._frame_rate_code,
            project_name=self._project_name,
            author=self._author,
            colors=self._colors,
            link_groups=tuple(self._link_groups),
            master_channel=self._master_channel,
            folders=tuple(self._folders),
            group_channels=tuple(g.to_group_request() for g in self._group_channels),
            fx_channels=tuple(fx.to_fx_request() for fx in self._fx_channels),
            vca_faders=tuple(v.to_request() for v in self._vca_faders),
            tracks=tuple(t.to_request() for t in self._tracks),
            initial_view=eff_view,
            deselect_tracks=eff_desel,
            zoom_left=self._zoom_left,
            zoom_right=self._zoom_right,
            zoom_factor=self._zoom_factor,
        )

    @classmethod
    def from_spec(
        cls,
        spec: CprSessionSpec,
        *,
        template_path: Path | str | None = None,
        template_bytes: bytes | None = None,
    ) -> CprSessionBuilder:
        """Populate a :class:`CprSessionBuilder` from a declarative :class:`CprSessionSpec`."""
        b = cls(
            sample_rate=spec.sample_rate,
            bit_depth=spec.bit_depth,
            is_float=spec.is_float,
            bpm=spec.bpm,
            time_signature=spec.time_signature,
            pan_law_code=spec.pan_law_code,
            frame_rate_code=spec.frame_rate_code,
            project_name=spec.project_name,
            author=spec.author,
            initial_view=spec.initial_view,
            deselect_tracks=spec.deselect_tracks,
            template_path=template_path,
            template_bytes=template_bytes,
        )
        b._colors = spec.colors
        b._link_groups.extend(spec.link_groups)
        b._master_channel = spec.master_channel
        next_ord = _max_spec_order(spec)

        def _with_order(item: Any) -> Any:
            nonlocal next_ord
            if item.order is not None:
                return item
            val = next_ord
            next_ord += 1
            return replace(item, order=val)

        b._folders.extend(_with_order(f) for f in spec.folders)
        b._group_channels.extend(CprBusBuilder(_with_order(g)) for g in spec.group_channels)
        b._fx_channels.extend(CprBusBuilder(_with_order(fx)) for fx in spec.fx_channels)
        b._vca_faders.extend(CprVcaBuilder(_with_order(v)) for v in spec.vca_faders)
        b._tracks.extend(CprTrackBuilder(_with_order(t)) for t in spec.tracks)
        b._next_order = next_ord
        b._zoom_left = spec.zoom_left
        b._zoom_right = spec.zoom_right
        b._zoom_factor = spec.zoom_factor
        return b

    def build_bytes(
        self,
        *,
        project_dir: str = "",
        audio_dir: Path | str | None = None,
        initial_view: Literal["project", "mixer"] | None = _UNSET,
        deselect_tracks: bool = _UNSET,
    ) -> bytes:
        """Compile the session into validated ``.cpr`` bytes in memory."""
        req = self.to_spec(initial_view=initial_view, deselect_tracks=deselect_tracks).to_request(
            template_path=self._template_path,
            template_bytes=self._template_bytes,
            project_dir=project_dir,
            audio_dir=audio_dir,
        )
        raw, _res = build_offline_cpr_bytes(req)
        return raw

    def save(
        self,
        output_path: Path | str,
        *,
        copy_audio_files: bool = False,
        audio_dir: Path | str | None = None,
        initial_view: Literal["project", "mixer"] | None = _UNSET,
        deselect_tracks: bool = _UNSET,
        overwrite_source: bool = False,
    ) -> OfflineCprWriteResult:
        """Compile and atomically save the ``.cpr`` project to *output_path*."""
        req = self.to_spec(initial_view=initial_view, deselect_tracks=deselect_tracks).to_request(
            template_path=self._template_path,
            template_bytes=self._template_bytes,
            audio_dir=audio_dir,
            copy_audio_files=copy_audio_files,
        )
        return write_offline_cpr_session(req, output_path, overwrite_source=overwrite_source)
