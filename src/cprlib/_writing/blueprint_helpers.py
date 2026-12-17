"""Shared named-record constructors and scalar validators for L2W blueprints (L2W)."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal

from .._core.codec import (
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_INSTANCE,
    REC_SUBTYPE_INSTANCE_ARRAY,
    REC_SUBTYPE_INT64_ARRAY,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_SUBTYPE_STRING_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
)
from .._core.models import CprRecord, CprValidationError
from .._core.units import CPR_PRE_GAIN_MAX_DB, CPR_VOLUME_MAX_DB, db_to_raw_volume

I64_MAX: int = (1 << 63) - 1


def rec_i64(name: str, val: int) -> CprRecord:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CprValidationError(f"Record {name!r} int64 value must be an int (not bool), got {val!r}")
    return CprRecord(name=name, type_code=REC_TYPE_INT64, value=val)


def rec_f64(name: str, val: float) -> CprRecord:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise CprValidationError(f"Record {name!r} float64 value must be a finite real number, got {val!r}")
    return CprRecord(name=name, type_code=REC_TYPE_FLOAT64, value=float(val))


def rec_str(name: str, val: str, *, bom: bool = True) -> CprRecord:
    enc: Literal["bom", "plain_nul", "empty"] = "empty" if not val else ("bom" if bom else "plain_nul")
    return CprRecord(name=name, type_code=REC_TYPE_STRING, value=val, string_encoding=enc)


def rec_obj(name: str, children: Sequence[CprRecord]) -> CprRecord:
    return CprRecord(name=name, type_code=REC_TYPE_CONTAINER, subtype_code=REC_SUBTYPE_OBJECT, value=tuple(children))


def rec_blob(name: str, data: bytes) -> CprRecord:
    return CprRecord(name=name, type_code=REC_TYPE_CONTAINER, subtype_code=REC_SUBTYPE_BLOB, value=data)


def rec_i64_arr(name: str, vals: Sequence[int]) -> CprRecord:
    return CprRecord(name=name, type_code=REC_TYPE_CONTAINER, subtype_code=REC_SUBTYPE_INT64_ARRAY, value=tuple(vals))


def rec_str_arr(name: str, vals: Sequence[str]) -> CprRecord:
    return CprRecord(
        name=name,
        type_code=REC_TYPE_CONTAINER,
        subtype_code=REC_SUBTYPE_STRING_ARRAY,
        value=tuple(vals),
        trailing_bom_flags=tuple(False for _ in vals),
    )


def rec_record_arr(name: str, groups: Sequence[tuple[CprRecord, ...]]) -> CprRecord:
    return CprRecord(
        name=name, type_code=REC_TYPE_CONTAINER, subtype_code=REC_SUBTYPE_RECORD_ARRAY, value=tuple(groups)
    )


def rec_instance(name: str, class_name: str, uid: int, children: Sequence[CprRecord]) -> CprRecord:
    return CprRecord(
        name=name,
        type_code=REC_TYPE_CONTAINER,
        subtype_code=REC_SUBTYPE_INSTANCE,
        value=tuple(children),
        class_name=class_name,
        class_flags=0,
        uid=uid,
    )


def rec_instance_arr(name: str, items: Sequence[CprRecord | None]) -> CprRecord:
    return CprRecord(
        name=name, type_code=REC_TYPE_CONTAINER, subtype_code=REC_SUBTYPE_INSTANCE_ARRAY, value=tuple(items)
    )


def validate_nonneg_i64(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= I64_MAX):
        raise CprValidationError(f"{label} must be a non-negative 64-bit integer, got {value!r}")
    return value


def validate_volume_db(volume_db: float, label: str = "volume_db") -> tuple[float, float]:
    """Validate fader level dB and return ``(raw_volume, anchor_db)``."""
    if isinstance(volume_db, bool) or not isinstance(volume_db, (int, float)):
        raise CprValidationError(f"{label} must be a real number, got {volume_db!r}")
    fval = float(volume_db)
    if math.isnan(fval) or fval == math.inf or fval > CPR_VOLUME_MAX_DB:
        raise CprValidationError(f"{label} must be <= +{CPR_VOLUME_MAX_DB:.1f} dB (or -inf), got {volume_db!r}")
    raw = db_to_raw_volume(fval)
    anchor = -255.0 if (fval == -math.inf or raw == 0.0) else fval
    return raw, anchor


def validate_pre_gain_db(pre_gain_db: float) -> float:
    """Validate Pre-Gain dB offset within Steinberg's ``±48.16 dB`` range."""
    if isinstance(pre_gain_db, bool) or not isinstance(pre_gain_db, (int, float)):
        raise CprValidationError(f"pre_gain_db must be a real number, got {pre_gain_db!r}")
    fval = float(pre_gain_db)
    if not math.isfinite(fval) or abs(fval) > CPR_PRE_GAIN_MAX_DB:
        raise CprValidationError(f"pre_gain_db must be finite within ±{CPR_PRE_GAIN_MAX_DB:.3f} dB, got {pre_gain_db!r}")
    return fval


def validate_pan(pan: float, label: str = "pan") -> float:
    """Validate Standard Balance pan position in ``[-1.0, +1.0]``."""
    if isinstance(pan, bool) or not isinstance(pan, (int, float)):
        raise CprValidationError(f"{label} must be a finite real number in [-1.0, +1.0], got {pan!r}")
    fval = float(pan)
    if not math.isfinite(fval) or not (-1.0 <= fval <= 1.0):
        raise CprValidationError(f"{label} must be in [-1.0, +1.0], got {pan!r}")
    return fval
