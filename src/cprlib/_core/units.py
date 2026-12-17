"""Verified Cubase/Nuendo timing, fader, gain, and panner unit conversions (L1)."""

from __future__ import annotations

import math
import struct

CPR_PPQ: float = 480.0
CPR_VOLUME_UNITY_RAW: float = 25856.0
CPR_VOLUME_KNEE_RAW: float = 18688.0
CPR_VOLUME_MID_SLOPE: float = 14336.0
CPR_VOLUME_MID_OFFSET: float = 11520.0
CPR_VOLUME_BOOST_SLOPE: float = 6912.0
CPR_VOLUME_MAX_DB: float = 12.0
CPR_EQ_DEFAULT_Q_RAW: float = 0.09174
CPR_PRE_GAIN_CENTER_RAW: float = 16383.5
CPR_PRE_GAIN_MAX_DB: float = 20.0 * math.log10(256.0)


def ticks_to_seconds(ticks: float, bpm: float) -> float:
    """Convert arrangement ticks (480 PPQ) to seconds at *bpm*."""
    if isinstance(ticks, bool) or not isinstance(ticks, (int, float)) or not math.isfinite(ticks):
        raise ValueError(f"ticks must be a finite real number, got {ticks!r}")
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or bpm <= 0.0:
        raise ValueError(f"BPM must be finite and positive, got {bpm!r}")
    return float(ticks) * 60.0 / (float(bpm) * CPR_PPQ)


def seconds_to_ticks(seconds: float, bpm: float) -> float:
    """Convert seconds to arrangement ticks (480 PPQ) at *bpm*."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
        raise ValueError(f"seconds must be a finite real number, got {seconds!r}")
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or bpm <= 0.0:
        raise ValueError(f"BPM must be finite and positive, got {bpm!r}")
    return float(seconds) * float(bpm) * CPR_PPQ / 60.0


def raw_volume_to_db(raw_value: float) -> float | None:
    """Convert a Cubase ``Volume/Value`` raw scalar to dB using Steinberg's 3-segment fader law.

    Piecewise linear-to-quadratic curve across the full Cubase 12+ fader range:
    - ``raw >= 25856.0`` (``>= 0 dB``): ``lin = 1.0 + (raw - 25856.0) / 6912.0``
    - ``18688.0 <= raw < 25856.0`` (``-6.02..0 dB``): ``lin = (raw - 11520.0) / 14336.0``
    - ``0.0 < raw < 18688.0`` (``< -6.02 dB``): ``lin = 0.5 * (raw / 18688.0) ** 2``
    """
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        return None
    val = float(raw_value)
    if not math.isfinite(val) or val <= 0.0:
        return None
    if val >= CPR_VOLUME_UNITY_RAW:
        lin = 1.0 + (val - CPR_VOLUME_UNITY_RAW) / CPR_VOLUME_BOOST_SLOPE
    elif val >= CPR_VOLUME_KNEE_RAW:
        lin = (val - CPR_VOLUME_MID_OFFSET) / CPR_VOLUME_MID_SLOPE
    else:
        lin = 0.5 * ((val / CPR_VOLUME_KNEE_RAW) ** 2)
    if lin <= 0.0 or not math.isfinite(lin):
        return None
    return 20.0 * math.log10(lin)


def db_to_raw_volume(db: float) -> float:
    """Convert a dB fader level to a float32-quantized Cubase ``Volume/Value`` raw scalar."""
    if isinstance(db, bool) or not isinstance(db, (int, float)):
        raise ValueError(f"dB fader level must be a real number, got {db!r}")
    fval = float(db)
    if math.isnan(fval) or fval == math.inf:
        raise ValueError(f"dB fader level cannot be NaN or +inf, got {db!r}")
    if fval == -math.inf:
        return 0.0
    try:
        lin = 10.0 ** (fval / 20.0)
    except OverflowError as exc:
        raise ValueError(f"dB fader level overflows float range: {db!r}") from exc
    if not math.isfinite(lin):
        raise ValueError(f"dB fader level overflows float range: {db!r}")
    if lin >= 1.0:
        raw = CPR_VOLUME_UNITY_RAW + CPR_VOLUME_BOOST_SLOPE * (lin - 1.0)
    elif lin >= 0.5:
        raw = CPR_VOLUME_MID_SLOPE * lin + CPR_VOLUME_MID_OFFSET
    else:
        raw = CPR_VOLUME_KNEE_RAW * math.sqrt(2.0 * lin)
    if not math.isfinite(raw):
        raise ValueError(f"dB fader level overflows float range: {db!r}")
    try:
        return float(struct.unpack(">f", struct.pack(">f", raw))[0])
    except OverflowError as exc:
        raise ValueError(f"dB fader level overflows float32 range: {db!r}") from exc


def linear_gain_to_db(linear: float) -> float | None:
    """Convert a linear clip/event amplitude factor to dB (``None`` for ``<= 0``)."""
    if isinstance(linear, bool) or not isinstance(linear, (int, float)) or not math.isfinite(linear) or linear <= 0.0:
        return None
    return 20.0 * math.log10(float(linear))


def db_to_linear_gain(db: float) -> float:
    """Convert a dB gain offset to a linear amplitude multiplier."""
    if isinstance(db, bool) or not isinstance(db, (int, float)):
        raise ValueError(f"dB gain offset must be a real number, got {db!r}")
    fval = float(db)
    if math.isnan(fval) or fval == math.inf:
        raise ValueError(f"dB gain offset cannot be NaN or +inf, got {db!r}")
    if fval == -math.inf:
        return 0.0
    try:
        linear = 10.0 ** (fval / 20.0)
    except OverflowError as exc:
        raise ValueError(f"dB gain offset overflows float range: {db!r}") from exc
    if not math.isfinite(linear):
        raise ValueError(f"dB gain offset overflows float range: {db!r}")
    return linear


def pre_gain_raw_to_db(raw_value: float) -> float | None:
    """Convert a Cubase ``InputGain/Value`` raw scalar (``16383.5 == 0 dB``) to dB."""
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)) or not math.isfinite(raw_value):
        return None
    return ((float(raw_value) - CPR_PRE_GAIN_CENTER_RAW) / CPR_PRE_GAIN_CENTER_RAW) * CPR_PRE_GAIN_MAX_DB


def db_to_pre_gain_raw(db: float) -> float:
    """Convert a Pre-Gain dB offset (``±48.16 dB``) to a Cubase ``InputGain/Value`` float32-quantized scalar."""
    if isinstance(db, bool) or not isinstance(db, (int, float)) or not math.isfinite(db):
        raise ValueError(f"Pre-Gain dB must be a finite real number, got {db!r}")
    clamped = max(-CPR_PRE_GAIN_MAX_DB, min(CPR_PRE_GAIN_MAX_DB, float(db)))
    raw = CPR_PRE_GAIN_CENTER_RAW * (1.0 + clamped / CPR_PRE_GAIN_MAX_DB)
    return float(struct.unpack(">f", struct.pack(">f", raw))[0])


def panner_blob_to_pan(blob: bytes) -> tuple[float, float, float] | None:
    """Decode a Standard Balance ``Panner/audioComponent`` LE float32 pair into ``(pan, left, right)``.

    Accepts 8-byte (bare ``<ff``) or 20-byte (Cubase Standard Panner ``<ffIII``) blobs whose
    ``(left, right)`` floats are finite and within ``[0.0, 1.0]``. Returns ``None`` otherwise.
    """
    if len(blob) not in (8, 20):
        return None
    left, right = struct.unpack_from("<ff", blob, 0)
    if not (math.isfinite(left) and math.isfinite(right)):
        return None
    if not (0.0 <= left <= 1.0 and 0.0 <= right <= 1.0):
        return None
    pan = max(-1.0, min(1.0, (left * 2.0) - 1.0))
    return round(pan, 4), round(left, 6), round(right, 6)


def pan_to_panner_blob(pan: float, *, template_blob: bytes | None = None) -> bytes:
    """Encode a normalized balance pan value in ``[-1.0, +1.0]`` into a Panner LE float32 prefix."""
    if isinstance(pan, bool) or not isinstance(pan, (int, float)) or not math.isfinite(pan):
        raise ValueError(f"Pan must be a finite real number, got {pan!r}")
    if template_blob is not None and len(template_blob) < 8:
        raise ValueError(f"template_blob must be at least 8 bytes, got {len(template_blob)}")
    clamped = max(-1.0, min(1.0, float(pan)))
    norm = (clamped + 1.0) / 2.0
    if template_blob is not None:
        return struct.pack("<f", norm) + template_blob[4:]
    return struct.pack("<ff", norm, 0.5)
