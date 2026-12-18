"""Pure VST3 UID constants and Steinberg parameter-table / TrackControl codecs (L1)."""

from __future__ import annotations

import math
import struct

VST3_UID_STUDIO_EQ: str = "946051208E29496E804F64A825C8A047"
VST3_UID_CHANNEL_EQ: str = "297BA567D83144E1AE921DEF07B41156"
VST3_UID_MIX6TO2: str = "5653544D6936326D697836746F320000"
VST3_UID_TRACKCONTROL: str = "56534544475443547261636B436F6E74"

STEINBERG_PARAM_ENTRY_SIZE: int = 140
STEINBERG_PARAM_NAME_SIZE: int = 128
STEINBERG_PARAM_VAL_OFFSET: int = 132

TRACKCONTROL_MIN_DB: float = -200.0
TRACKCONTROL_MAX_DB: float = 18.0
TRACKCONTROL_SPAN_DB: float = TRACKCONTROL_MAX_DB - TRACKCONTROL_MIN_DB


def trackcontrol_norm_to_db(norm: float) -> float:
    """Convert DMG Audio ``TrackControl`` normalized ``kOpGain`` to dB (2-decimal rounded)."""
    if isinstance(norm, bool) or not isinstance(norm, (int, float)) or not math.isfinite(norm):
        raise ValueError(f"TrackControl norm must be a finite real number, got {norm!r}")
    val = round(float(norm) * TRACKCONTROL_SPAN_DB + TRACKCONTROL_MIN_DB, 2)
    return 0.0 if abs(val) < 1e-9 else val


def trackcontrol_db_to_norm(gain_db: float) -> float:
    """Convert dB in ``[-200.0, +18.0]`` to DMG Audio ``TrackControl`` float32-quantized ``kOpGain``."""
    if isinstance(gain_db, bool) or not isinstance(gain_db, (int, float)) or not math.isfinite(gain_db):
        raise ValueError(f"TrackControl gain_db must be a finite real number, got {gain_db!r}")
    clamped = max(TRACKCONTROL_MIN_DB, min(TRACKCONTROL_MAX_DB, float(gain_db)))
    raw = (clamped - TRACKCONTROL_MIN_DB) / TRACKCONTROL_SPAN_DB
    return float(struct.unpack("<f", struct.pack("<f", raw))[0])


def decode_steinberg_param_table(blob: bytes) -> dict[str, tuple[int, float]] | None:
    """Decode a Steinberg 140-byte named parameter table (``InputFilter``, ``StudioEQ``, etc.)."""
    if len(blob) < 4 + STEINBERG_PARAM_ENTRY_SIZE or (len(blob) - 4) % STEINBERG_PARAM_ENTRY_SIZE != 0:
        return None
    count = (len(blob) - 4) // STEINBERG_PARAM_ENTRY_SIZE
    params: dict[str, tuple[int, float]] = {}
    for idx in range(count):
        off = 4 + idx * STEINBERG_PARAM_ENTRY_SIZE
        raw_name = blob[off : off + STEINBERG_PARAM_NAME_SIZE].split(b"\x00", 1)[0]
        if not raw_name or any(b < 32 or b >= 127 for b in raw_name):
            return None
        name = raw_name.decode("ascii")
        if name in params:
            return None
        pid = struct.unpack_from("<I", blob, off + STEINBERG_PARAM_NAME_SIZE)[0]
        val = struct.unpack_from("<d", blob, off + STEINBERG_PARAM_VAL_OFFSET)[0]
        if not math.isfinite(val):
            return None
        params[name] = (int(pid), float(val))
    return params
