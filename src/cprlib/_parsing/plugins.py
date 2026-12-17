"""VST3 insert state decoders, plugin registry, and Slot A Trim inspection for ``cprlib`` (L2R)."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import math
import struct
from typing import Any
import zlib

from .._core.models import CprChannel, CprInsert, CprSlotATrimInfo
from .._core.plugin_codecs import (
    VST3_UID_STUDIO_EQ,
    VST3_UID_TRACKCONTROL,
    decode_steinberg_param_table,
    trackcontrol_norm_to_db,
)

MAX_PLUGIN_PAYLOAD_BYTES: int = 2 * 1024 * 1024
_MAX_JSON_DEPTH: int = 16

PluginDecoder = Callable[[CprInsert, bytes], dict[str, Any] | None]
_CUSTOM_DECODERS: dict[str, PluginDecoder] = {}

_STUDIO_EQ_GAIN_KEYS: tuple[str, ...] = ("gainlfl", "gainp1l", "gainp2l", "gainhfl")
_STUDIO_EQ_ON_KEYS: tuple[str, ...] = ("on1l", "on2l", "on3l", "on4l")


def register_plugin_decoder(key: str, decoder: PluginDecoder) -> None:
    """Register a custom VST3 state decoder keyed by plugin UID (hex) or plugin name (case-insensitive)."""
    cleaned = key.strip()
    if not cleaned:
        raise ValueError("Decoder key must be a non-empty plugin UID or name")
    _CUSTOM_DECODERS[cleaned.casefold()] = decoder


def unregister_plugin_decoder(key: str) -> None:
    """Remove a previously registered custom VST3 state decoder."""
    _CUSTOM_DECODERS.pop(key.strip().casefold(), None)


def insert_state_hash(blob: bytes) -> str | None:
    """Return the SHA-256 hex digest of a non-empty VST3 state blob, or ``None`` if empty."""
    return hashlib.sha256(blob).hexdigest() if blob else None


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token!r}")


def _exceeds_json_depth(obj: Any, max_depth: int = _MAX_JSON_DEPTH) -> bool:
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            return True
        if isinstance(cur, dict):
            stack.extend((v, depth + 1) for v in cur.values())
        elif isinstance(cur, list):
            stack.extend((v, depth + 1) for v in cur)
    return False


def _decompress_bounded(data: bytes, max_bytes: int = MAX_PLUGIN_PAYLOAD_BYTES) -> bytes | None:
    try:
        decomp = zlib.decompressobj()
        out = decomp.decompress(data, max_bytes + 1)
    except zlib.error:
        return None
    if len(out) > max_bytes or not decomp.eof or decomp.unconsumed_tail or decomp.unused_data.strip(b"\x00"):
        return None
    return out


def decode_trackcontrol_vst3_state(blob: bytes) -> dict[str, Any] | None:
    """Decode a DMG Audio ``TrackControl`` VST3 ``ZIP `` zlib-JSON ``audioComponent`` blob."""
    if len(blob) < 6 or blob[:4] != b"ZIP ":
        return None
    raw = _decompress_bounded(blob[4:])
    if raw is None:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8").rstrip("\x00"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict) or _exceeds_json_depth(parsed):
        return None
    presets = parsed.get("presets")
    if not isinstance(presets, list) or not presets or not isinstance(presets[0], dict):
        return None
    params = presets[0].get("parameters")
    if params == "default":
        return {"gain_db": 0.0, "bypassed": False, "is_clean_trim": True, "parameters": {}, "raw": parsed}
    if not isinstance(params, dict):
        return None
    norm = params.get("kOpGain")
    gain_db = 0.0
    if norm is not None:
        if isinstance(norm, bool) or not isinstance(norm, (int, float)) or not math.isfinite(norm):
            return None
        if not (-1e-6 <= float(norm) <= 1.0 + 1e-6):
            return None
        gain_db = trackcontrol_norm_to_db(max(0.0, min(1.0, float(norm))))
    bypass_val = params.get("kBypass")
    bypassed = (
        isinstance(bypass_val, (int, float))
        and not isinstance(bypass_val, bool)
        and math.isfinite(bypass_val)
        and bypass_val >= 0.5
    )
    is_clean = set(params.keys()) <= {"kOpGain"}
    return {
        "gain_db": gain_db,
        "bypassed": bypassed,
        "is_clean_trim": is_clean,
        "parameters": dict(params),
        "raw": parsed,
    }


def decode_vstw_bank_header(blob: bytes) -> dict[str, Any] | None:
    """Decode a Steinberg VST2-in-VST3 wrapper ``VstW`` / ``CcnK`` bank header (``Mix6To2``, etc.)."""
    if len(blob) < 40 or blob[:4] != b"VstW":
        return None
    fxb_off = blob.find(b"CcnK", 16)
    if fxb_off < 0 or fxb_off + 28 > len(blob):
        return None
    _magic, bank_size, bank_type, version, fx_id, fx_ver = struct.unpack_from(">4sI4sI4sI", blob, fxb_off)
    if bank_type not in (b"FxBk", b"FBCh"):
        return None
    info: dict[str, Any] = {
        "bank_type": bank_type.decode("ascii"),
        "fx_id": fx_id.decode("ascii", errors="replace"),
        "bank_size": int(bank_size),
        "version": int(version),
        "fx_version": int(fx_ver),
    }
    if bank_type == b"FxBk":
        fxp_off = fxb_off + 156
        if fxp_off + 56 <= len(blob) and blob[fxp_off : fxp_off + 4] == b"CcnK":
            _pm, _psz, fxp_type, _pv, _pfid, _pfv, nparams = struct.unpack_from(">4sI4sI4sII", blob, fxp_off)
            info["program_type"] = fxp_type.decode("ascii", errors="replace")
            if fxp_type == b"FxCk" and fxp_off + 56 + nparams * 4 <= len(blob):
                vals = struct.unpack_from(f">{nparams}f", blob, fxp_off + 56)
                if not all(math.isfinite(v) for v in vals):
                    return None
                info["num_params"] = int(nparams)
                info["params"] = tuple(round(float(v), 6) for v in vals)
    return info


def classify_and_detect_bypass(blob: bytes) -> tuple[str, bool]:
    """Classify *blob* and detect DSP-level bypass in a single decode pass."""
    if not blob:
        return "empty", False
    if blob[:4] == b"ZIP ":
        tc = decode_trackcontrol_vst3_state(blob)
        if tc is not None:
            return "dmg_zip_json", bool(tc["bypassed"])
    if blob[:4] == b"VstW" and decode_vstw_bank_header(blob) is not None:
        return "vstw_bank", False
    table = decode_steinberg_param_table(blob)
    if table is not None:
        return "steinberg_param_table", ("bypass" in table and table["bypass"][1] >= 0.5)
    return "unknown", False


def classify_vst3_state_blob(blob: bytes) -> str:
    """Identify the wire format of an embedded VST3 ``audioComponent`` state blob."""
    return classify_and_detect_bypass(blob)[0]


def decode_insert_state(insert: CprInsert, blob: bytes) -> dict[str, Any]:
    """Decode *blob* for *insert* via registered custom decoders or built-in Steinberg/DMG/VstW codecs."""
    for key in (insert.plugin_uid, insert.plugin_name):
        if key:
            custom = _CUSTOM_DECODERS.get(key.strip().casefold())
            if custom is not None:
                res = custom(insert, blob)
                if res is not None:
                    return res
    if not blob:
        return {"format": "empty"}
    norm_uid = (insert.plugin_uid or "").strip().upper()
    if norm_uid == VST3_UID_TRACKCONTROL or blob[:4] == b"ZIP ":
        tc = decode_trackcontrol_vst3_state(blob)
        if tc is not None:
            return {"format": "dmg_zip_json", **tc}
    table = decode_steinberg_param_table(blob)
    if table is not None:
        return {
            "format": "steinberg_param_table",
            "params": {name: val for name, (_pid, val) in table.items()},
            "param_ids": {name: pid for name, (pid, _val) in table.items()},
        }
    vstw = decode_vstw_bank_header(blob)
    if vstw is not None:
        return {"format": "vstw_bank", **vstw}
    return {"format": "unknown", "size": len(blob)}


def _is_studio_eq_clean_trim(params: dict[str, tuple[int, float]]) -> bool:
    for on_key, gain_key in zip(_STUDIO_EQ_ON_KEYS, _STUDIO_EQ_GAIN_KEYS, strict=True):
        on_entry = params.get(on_key)
        gain_entry = params.get(gain_key)
        band_on = on_entry is None or on_entry[1] >= 0.5
        if band_on and (gain_entry is None or abs(gain_entry[1]) > 1e-4):
            return False
    b1_on = params.get("on1l") is None or params["on1l"][1] >= 0.5
    if b1_on and "lftype" in params and abs(params["lftype"][1]) > 1e-4:
        return False
    b4_on = params.get("on4l") is None or params["on4l"][1] >= 0.5
    if b4_on and "hftype" in params and abs(params["hftype"][1]) > 1e-4:
        return False
    if "autogain" in params and params["autogain"][1] >= 0.5:
        return False
    return True


def inspect_slot_a_trim_from_blob(
    channel: CprChannel,
    insert: CprInsert,
    blob: bytes,
) -> CprSlotATrimInfo | None:
    """Inspect a Slot 1 (index 0) VST3 insert blob for known gain-trim plugins (TrackControl, StudioEQ)."""
    norm_uid = (insert.plugin_uid or "").strip().upper()
    if norm_uid == VST3_UID_TRACKCONTROL or insert.plugin_name.casefold() == "trackcontrol":
        tc = decode_trackcontrol_vst3_state(blob)
        if tc is None:
            return None
        return CprSlotATrimInfo(
            channel_index=channel.index,
            channel_name=channel.name,
            slot_index=insert.slot_index,
            plugin_id="trackcontrol",
            plugin_name=insert.plugin_name,
            plugin_uid=insert.plugin_uid,
            gain_db=tc["gain_db"],
            active=insert.active,
            bypassed=insert.bypassed or bool(tc["bypassed"]),
            is_clean_trim=bool(tc["is_clean_trim"]),
        )
    if norm_uid == VST3_UID_STUDIO_EQ or insert.plugin_name.casefold() == "studioeq":
        table = decode_steinberg_param_table(blob)
        if table is None or "outputl" not in table:
            return None
        gain_db = round(table["outputl"][1], 3)
        dsp_bypass = "bypass" in table and table["bypass"][1] >= 0.5
        return CprSlotATrimInfo(
            channel_index=channel.index,
            channel_name=channel.name,
            slot_index=insert.slot_index,
            plugin_id="studioeq",
            plugin_name=insert.plugin_name,
            plugin_uid=insert.plugin_uid,
            gain_db=0.0 if abs(gain_db) < 1e-9 else gain_db,
            active=insert.active,
            bypassed=insert.bypassed or dsp_bypass,
            is_clean_trim=_is_studio_eq_clean_trim(table),
        )
    return None
