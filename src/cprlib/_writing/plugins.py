"""VST3 state encoders and parameter-table builders for ``cprlib`` (L2W)."""

from __future__ import annotations

import copy
import json
import math
import struct
from typing import Any
import zlib

from .._core.models import CprCorruptFileError, CprValidationError
from .._core.plugin_codecs import (
    STEINBERG_PARAM_ENTRY_SIZE,
    STEINBERG_PARAM_NAME_SIZE,
    STEINBERG_PARAM_VAL_OFFSET,
    TRACKCONTROL_MAX_DB,
    TRACKCONTROL_MIN_DB,
    decode_steinberg_param_table,
    trackcontrol_db_to_norm,
)


def encode_trackcontrol_vst3_state(
    gain_db: float,
    *,
    base_state: dict[str, Any] | None = None,
) -> bytes:
    """Encode a DMG Audio ``TrackControl`` VST3 ``ZIP `` zlib-JSON ``audioComponent`` payload."""
    if isinstance(gain_db, bool) or not isinstance(gain_db, (int, float)) or not math.isfinite(gain_db):
        raise CprValidationError(f"TrackControl gain_db must be a finite real number, got {gain_db!r}")
    if not (TRACKCONTROL_MIN_DB <= float(gain_db) <= TRACKCONTROL_MAX_DB):
        raise CprValidationError(
            f"TrackControl gain_db must be within [{TRACKCONTROL_MIN_DB}, {TRACKCONTROL_MAX_DB}], got {gain_db!r}"
        )
    if base_state is not None and not isinstance(base_state, dict):
        raise CprValidationError(f"base_state must be a dict or None, got {type(base_state).__name__}")
    norm = round(trackcontrol_db_to_norm(float(gain_db)), 10)
    params: str | dict[str, float] = "default" if abs(float(gain_db)) < 1e-6 else {"kOpGain": norm}
    if base_state is not None:
        js = copy.deepcopy(base_state)
        presets = js.get("presets")
        if isinstance(presets, list) and presets and isinstance(presets[0], dict):
            presets[0]["parameters"] = params
        else:
            js["presets"] = [{"parameters": params, "name": "-"}]
        ab = js.get("ab")
        if isinstance(ab, list) and ab and isinstance(ab[0], dict):
            ab[0]["parameters"] = params
        else:
            js["ab"] = [{"parameters": params}]
    else:
        js = {
            "presets": [{"parameters": params, "name": "-"}],
            "ab": [{"parameters": params}],
            "settings": {
                "uimode": 0,
                "zoomState": 0,
                "freeWidth": 559,
                "freeHeight": 480,
                "grZoomed": False,
                "currentAB": 0,
                "lastAB": 1,
            },
            "v102": True,
        }
    try:
        raw_json = json.dumps(js, indent="\t", allow_nan=False).encode("utf-8") + b"\x00"
    except (TypeError, ValueError) as exc:
        raise CprValidationError(f"TrackControl state is not valid JSON: {exc}") from exc
    return b"ZIP " + zlib.compress(raw_json)


def patch_steinberg_param_table_bytes(blob: bytes, param_name: str, value: float) -> bytes:
    """Return a copy of a Steinberg 140-byte parameter table *blob* with *param_name* set to *value*."""
    if not isinstance(param_name, str) or not param_name.strip():
        raise CprValidationError(f"param_name must be a non-empty ASCII string, got {param_name!r}")
    try:
        target = param_name.encode("ascii")
    except UnicodeEncodeError as exc:
        raise CprValidationError(f"param_name must be ASCII, got {param_name!r}") from exc
    if not (1 <= len(target) <= STEINBERG_PARAM_NAME_SIZE) or any(b < 32 or b >= 127 for b in target):
        raise CprValidationError(
            f"param_name must be 1..{STEINBERG_PARAM_NAME_SIZE} printable ASCII bytes: {param_name!r}"
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CprValidationError(f"Parameter value must be a finite real number, got {value!r}")
    table = decode_steinberg_param_table(blob)
    if table is None:
        raise CprCorruptFileError(f"Unsupported or corrupt Steinberg parameter table ({len(blob)} bytes)")
    if param_name not in table:
        raise CprCorruptFileError(f"Steinberg parameter table does not contain parameter {param_name!r}")
    buf = bytearray(blob)
    count = (len(blob) - 4) // STEINBERG_PARAM_ENTRY_SIZE
    for idx in range(count):
        off = 4 + idx * STEINBERG_PARAM_ENTRY_SIZE
        raw_name = blob[off : off + STEINBERG_PARAM_NAME_SIZE].split(b"\x00", 1)[0]
        if raw_name == target:
            struct.pack_into("<d", buf, off + STEINBERG_PARAM_VAL_OFFSET, float(value))
            return bytes(buf)
    raise CprCorruptFileError(f"Steinberg parameter table does not contain parameter {param_name!r}")
