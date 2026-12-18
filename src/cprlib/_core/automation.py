"""Track automation target codecs, value scaling, and unit-safe lane specifications (L1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import struct

from .models import (
    CprAutomationLane,
    CprAutomationPoint,
    CprAutomationTarget,
    CprCurveBezier,
    CprValidationError,
)
from .plugin_codecs import VST3_UID_STUDIO_EQ
from .units import (
    CPR_AUTOMATION_VOLUME_MAX_DB,
    CPR_AUTOMATION_VOLUME_SCALE,
    CPR_PRE_GAIN_AUTO_MAX_DB,
    db_to_raw_volume,
    height_px_to_track_rows,
    raw_volume_to_db,
    resolve_height_px,
)

AUTO_FLAG_DISCRETE: int = 0x01
AUTO_FLAG_BIPOLAR: int = 0x02
AUTO_FLAG_VISIBLE: int = 0x04
AUTO_FLAG_COLLAPSED_DEFAULT: int = 0x08
DEFAULT_AUTOMATION_LANE_HEIGHT_PX: int = 90

AUTO_PARAM_VOLUME: int = 0x04010000
AUTO_PARAM_MUTE: int = 0x04030000
AUTO_PARAM_SEND_ON: int = 0x10000000
AUTO_PARAM_SEND_LEVEL: int = 0x10010000
AUTO_PARAM_PAN_LR: int = 0x10690000
AUTO_PARAM_PRE_GAIN: int = 0x10690000
AUTO_PARAM_PRE_LOW_CUT_ON: int = 0x106B0000

AUTO_TAG_STUDIO_EQ_BAND1_GAIN: int = 4203
AUTO_TAG_STUDIO_EQ_OUTPUT: int = 4217
AUTO_TAG_STUDIO_EQ_BYPASS: int = 4242
AUTO_TAG_CHANNEL_EQ_BAND4_ON: int = 4227
AUTO_TAG_CHANNEL_EQ_BAND4_GAIN: int = 4235

STOCK_VST3_BYPASS_TAGS: dict[str, int] = {
    VST3_UID_STUDIO_EQ: AUTO_TAG_STUDIO_EQ_BYPASS,
}

_BOOLEAN_KINDS: frozenset[str] = frozenset({"mute", "pre_low_cut_on", "send_on", "insert_bypass"})
_VOLUME_LAW_KINDS: frozenset[str] = frozenset({"volume", "send_level"})
_GENERIC_KINDS: frozenset[str] = frozenset({"insert_param", "channel_eq_param", "raw"})

ContinuousPointInput = tuple[float, float] | tuple[float, float, CprCurveBezier | None]
DiscretePointInput = tuple[float, bool]
AnyPointInput = tuple[float, float | bool] | tuple[float, float | bool, CprCurveBezier | None]


def _f32(val: float) -> float:
    return float(struct.unpack(">f", struct.pack(">f", val))[0])


def validate_value_range(value_range: object) -> tuple[float, float]:
    """Validate a ``(min_val, max_val)`` linear scaling tuple (finite real numbers, ``lo < hi``)."""
    if not isinstance(value_range, tuple) or len(value_range) != 2:
        raise CprValidationError(f"value_range must be a (min, max) 2-tuple of finite numbers, got {value_range!r}")
    lo_raw, hi_raw = value_range
    if isinstance(lo_raw, bool) or not isinstance(lo_raw, (int, float)):
        raise CprValidationError(f"value_range[0] must be a finite real number, got {lo_raw!r}")
    if isinstance(hi_raw, bool) or not isinstance(hi_raw, (int, float)):
        raise CprValidationError(f"value_range[1] must be a finite real number, got {hi_raw!r}")
    lo, hi = float(lo_raw), float(hi_raw)
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(hi - lo)) or not (lo < hi):
        raise CprValidationError(f"value_range must satisfy finite lo < hi with finite span, got ({lo!r}, {hi!r})")
    return (lo, hi)


def validate_curve_bezier(bezier: object, *, label: str = "bezier") -> CprCurveBezier:
    """Validate a :class:`CprCurveBezier` instance (float32-packable finite controls and positive weight)."""
    if not isinstance(bezier, CprCurveBezier):
        raise CprValidationError(f"{label} must be a CprCurveBezier, got {type(bezier).__name__}")
    for fname in ("ctrl_x", "ctrl_y", "weight"):
        raw = getattr(bezier, fname)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raise CprValidationError(f"{label}.{fname} must be a finite real number, got {raw!r}")
    cx, cy, wt = float(bezier.ctrl_x), float(bezier.ctrl_y), float(bezier.weight)
    if wt <= 0.0:
        raise CprValidationError(f"{label}.weight must be > 0, got {bezier.weight!r}")
    try:
        packed = struct.pack(">fff", cx, cy, wt)
    except (OverflowError, struct.error) as exc:
        raise CprValidationError(f"{label} exceeds IEEE-754 float32 range: {bezier!r}") from exc
    cx32, cy32, wt32 = struct.unpack(">fff", packed)
    if not (math.isfinite(cx32) and math.isfinite(cy32) and math.isfinite(wt32)) or wt32 <= 0.0:
        raise CprValidationError(f"{label} underflows/overflows float32 representation: {bezier!r}")
    return bezier


def default_lane_flags_for_target(target: CprAutomationTarget) -> tuple[bool, bool]:
    """Return canonical ``(discrete, bipolar)`` defaults for *target*."""
    if target.kind in _BOOLEAN_KINDS:
        return (True, False)
    if target.kind == "pan":
        return (False, True)
    return (False, False)


def format_slot_subpath(prefix: str, slot_index: int) -> str:
    """Format a 0-based Cubase slot path segment (``0 -> '<prefix>\\Slot'``, ``1 -> '<prefix>\\Slot 2'``)."""
    if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not (0 <= slot_index <= 15):
        raise CprValidationError(f"slot_index must be an int in [0, 15], got {slot_index!r}")
    return f"{prefix}\\Slot" if slot_index == 0 else f"{prefix}\\Slot {slot_index + 1}"


def parse_slot_subpath(segment: str) -> int | None:
    """Parse ``'Slot' -> 0`` or ``'Slot N' -> N - 1`` (for ``N >= 2`` and ``N <= 16``); return ``None`` otherwise."""
    if segment == "Slot":
        return 0
    if segment.startswith("Slot "):
        suffix = segment[5:]
        if suffix.isdigit() and not suffix.startswith("0"):
            num = int(suffix)
            if 2 <= num <= 16:
                return num - 1
    return None


def classify_automation_lane(
    device_path: str,
    param_id: int,
    *,
    insert_bypass_tags: Mapping[int, int] | None = None,
) -> tuple[CprAutomationTarget, str]:
    """Classify a parsed ``(device_path, param_id)`` pair into a canonical target and human parameter name."""
    if device_path == "":
        if param_id == AUTO_PARAM_VOLUME:
            return CprAutomationTarget.volume(), "Volume"
        if param_id == AUTO_PARAM_MUTE:
            return CprAutomationTarget.mute(), "Mute"
        return CprAutomationTarget.raw(param_id), f"param_0x{param_id:08x}"
    if device_path == "Panner":
        if param_id == AUTO_PARAM_PAN_LR:
            return CprAutomationTarget.pan(), "Pan Left-Right"
        return CprAutomationTarget.raw(param_id, device_path=device_path), f"Panner.0x{param_id:08x}"
    if device_path == "InputFilter":
        if param_id == AUTO_PARAM_PRE_GAIN:
            return CprAutomationTarget.pre_gain(), "Pre-Gain"
        if param_id == AUTO_PARAM_PRE_LOW_CUT_ON:
            return CprAutomationTarget.pre_low_cut_on(), "Pre Low-Cut On"
        return CprAutomationTarget.raw(param_id, device_path=device_path), f"Pre.0x{param_id:08x}"
    parts = device_path.split("\\")
    if len(parts) == 2 and parts[0] == "Sends":
        slot = parse_slot_subpath(parts[1])
        if slot is not None:
            if param_id == AUTO_PARAM_SEND_LEVEL:
                return CprAutomationTarget.send_level(slot), f"Send {slot + 1} Level"
            if param_id == AUTO_PARAM_SEND_ON:
                return CprAutomationTarget.send_on(slot), f"Send {slot + 1} On"
    if len(parts) == 3 and parts[0] == "Inserts":
        slot = parse_slot_subpath(parts[1])
        if slot is not None and (param_id & 0xFFFF) == 0:
            tag = param_id >> 16
            if insert_bypass_tags is not None and insert_bypass_tags.get(slot) == tag:
                return CprAutomationTarget.insert_bypass(slot), f"Insert {slot + 1} Bypass"
            return CprAutomationTarget.insert_param(slot, tag), f"Insert {slot + 1} Param {tag}"
    if len(parts) == 3 and parts[0] == "Strips" and parts[1] == "Slot 3" and (param_id & 0xFFFF) == 0:
        tag = param_id >> 16
        return CprAutomationTarget.channel_eq_param(tag), f"Channel EQ Param {tag}"
    return CprAutomationTarget.raw(param_id, device_path=device_path), f"param_0x{param_id:08x}"


def _validate_codec_options(
    target: CprAutomationTarget,
    value_range: tuple[float, float] | None,
    discrete: bool,
) -> tuple[float, float] | None:
    if not isinstance(target, CprAutomationTarget):
        raise CprValidationError(f"target must be a CprAutomationTarget, got {type(target).__name__}")
    if not isinstance(discrete, bool):
        raise CprValidationError(f"discrete must be a bool, got {discrete!r}")
    if target.kind not in _GENERIC_KINDS:
        if value_range is not None:
            raise CprValidationError(f"value_range is not supported for built-in target kind {target.kind!r}")
        if discrete and target.kind not in _BOOLEAN_KINDS:
            raise CprValidationError(f"discrete=True is not valid for continuous target kind {target.kind!r}")
        return None
    if value_range is not None:
        if discrete:
            raise CprValidationError("value_range and discrete=True are mutually exclusive")
        return validate_value_range(value_range)
    return None


def encode_automation_value(
    target: CprAutomationTarget,
    value: float | bool,
    *,
    value_range: tuple[float, float] | None = None,
    discrete: bool = False,
) -> float:
    """Encode a natural-unit value into a float32-quantized Cubase automation scalar in ``[0.0, 1.0]``."""
    vrange = _validate_codec_options(target, value_range, discrete)
    is_bool_target = target.kind in _BOOLEAN_KINDS or discrete
    if is_bool_target:
        if not isinstance(value, bool):
            raise CprValidationError(f"Target {target.kind!r} requires a bool value, got {value!r}")
        return 1.0 if value else 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CprValidationError(f"Target {target.kind!r} requires a real number (not bool), got {value!r}")
    fval = float(value)
    if target.kind in _VOLUME_LAW_KINDS:
        if math.isnan(fval) or fval == math.inf or fval > CPR_AUTOMATION_VOLUME_MAX_DB:
            raise CprValidationError(
                f"{target.kind} automation value must be <= +{CPR_AUTOMATION_VOLUME_MAX_DB} dB or -inf, got {value!r}"
            )
        if fval == -math.inf:
            return 0.0
        return _f32(min(1.0, db_to_raw_volume(fval) / CPR_AUTOMATION_VOLUME_SCALE))
    if not math.isfinite(fval):
        raise CprValidationError(f"Target {target.kind!r} requires a finite real number, got {value!r}")
    if target.kind == "pan":
        if not (-1.0 <= fval <= 1.0):
            raise CprValidationError(f"Pan automation value must be in [-1.0, +1.0], got {value!r}")
        return _f32((fval + 1.0) / 2.0)
    if target.kind == "pre_gain":
        if not (-CPR_PRE_GAIN_AUTO_MAX_DB <= fval <= CPR_PRE_GAIN_AUTO_MAX_DB):
            raise CprValidationError(
                f"Pre-Gain automation value must be in [-{CPR_PRE_GAIN_AUTO_MAX_DB}, +{CPR_PRE_GAIN_AUTO_MAX_DB}] dB, got {value!r}"
            )
        return _f32(0.5 + fval / (2.0 * CPR_PRE_GAIN_AUTO_MAX_DB))
    if vrange is not None:
        lo, hi = vrange
        if not (lo <= fval <= hi):
            raise CprValidationError(f"Value {fval!r} is outside value_range ({lo}, {hi})")
        return _f32((fval - lo) / (hi - lo))
    if not (0.0 <= fval <= 1.0):
        raise CprValidationError(f"Normalized automation value must be in [0.0, 1.0], got {value!r}")
    return _f32(fval)


def decode_automation_value(
    target: CprAutomationTarget,
    norm: float,
    *,
    value_range: tuple[float, float] | None = None,
    discrete: bool = False,
) -> float | bool:
    """Decode a normalized Cubase automation scalar into its natural domain unit."""
    vrange = _validate_codec_options(target, value_range, discrete)
    if isinstance(norm, bool) or not isinstance(norm, (int, float)) or not math.isfinite(norm):
        raise CprValidationError(f"norm must be a finite real number, got {norm!r}")
    fval = float(norm)
    if target.kind in _VOLUME_LAW_KINDS:
        if fval < 0.0:
            raise CprValidationError(f"norm for {target.kind!r} must be >= 0.0, got {norm!r}")
        if fval == 0.0:
            return -math.inf
        db = raw_volume_to_db(fval * CPR_AUTOMATION_VOLUME_SCALE)
        return -math.inf if db is None else db
    if not (0.0 <= fval <= 1.0):
        raise CprValidationError(f"norm for {target.kind!r} must be in [0.0, 1.0], got {norm!r}")
    if target.kind in _BOOLEAN_KINDS or discrete:
        return fval >= 0.5
    if target.kind == "pan":
        return (fval * 2.0) - 1.0
    if target.kind == "pre_gain":
        return (fval - 0.5) * (2.0 * CPR_PRE_GAIN_AUTO_MAX_DB)
    if vrange is not None:
        lo, hi = vrange
        return lo + fval * (hi - lo)
    return fval


def _validate_lane_flags(
    target: CprAutomationTarget,
    discrete: bool | None,
    bipolar: bool | None,
    value_range: tuple[float, float] | None,
) -> bool:
    def_disc, def_bip = default_lane_flags_for_target(target)
    if discrete is not None and not isinstance(discrete, bool):
        raise CprValidationError(f"discrete must be bool or None, got {discrete!r}")
    if bipolar is not None and not isinstance(bipolar, bool):
        raise CprValidationError(f"bipolar must be bool or None, got {bipolar!r}")
    if target.kind not in _GENERIC_KINDS:
        if discrete is not None and discrete != def_disc:
            raise CprValidationError(f"discrete={discrete} conflicts with target kind {target.kind!r}")
        if bipolar is not None and bipolar != def_bip:
            raise CprValidationError(f"bipolar={bipolar} conflicts with target kind {target.kind!r}")
        if value_range is not None:
            raise CprValidationError(f"value_range is not valid for target kind {target.kind!r}")
        return def_disc
    eff_disc = bool(discrete) if discrete is not None else False
    if value_range is not None:
        if eff_disc:
            raise CprValidationError("value_range and discrete=True are mutually exclusive")
        validate_value_range(value_range)
    return eff_disc


def _encode_point_inputs(
    target: CprAutomationTarget,
    points: Sequence[AnyPointInput],
    *,
    value_range: tuple[float, float] | None,
    discrete: bool,
) -> tuple[CprAutomationPoint, ...]:
    if isinstance(points, (str, bytes)) or not isinstance(points, Sequence):
        raise CprValidationError(f"points must be a sequence of (ticks, value[, bezier]) tuples, got {type(points).__name__}")
    out: list[CprAutomationPoint] = []
    for idx, item in enumerate(points):
        if not isinstance(item, tuple) or len(item) not in (2, 3):
            raise CprValidationError(f"points[{idx}] must be a 2- or 3-tuple, got {item!r}")
        ticks_raw = item[0]
        if isinstance(ticks_raw, bool) or not isinstance(ticks_raw, (int, float)) or not math.isfinite(ticks_raw):
            raise CprValidationError(f"points[{idx}][0] (position_ticks) must be a finite real number, got {ticks_raw!r}")
        bezier = item[2] if len(item) == 3 else None
        if bezier is not None:
            if discrete or target.kind in _BOOLEAN_KINDS:
                raise CprValidationError(f"Bezier curves are not allowed on discrete automation target {target.kind!r}")
            validate_curve_bezier(bezier, label=f"points[{idx}][2]")
        norm = encode_automation_value(target, item[1], value_range=value_range, discrete=discrete)
        out.append(CprAutomationPoint(position_ticks=float(ticks_raw), value=norm, bezier=bezier))
    return tuple(out)


@dataclass(frozen=True)
class CprAutomationLaneSpec:
    """Validated track automation lane specification shared by patching, editor, builder, and JSON specs."""

    target: CprAutomationTarget
    points: tuple[CprAutomationPoint, ...] = ()
    read_enabled: bool | None = None
    write_enabled: bool | None = None
    visible: bool | None = None
    height_px: int | None = None
    discrete: bool | None = None
    bipolar: bool | None = None
    value_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target, CprAutomationTarget):
            raise CprValidationError(f"target must be a CprAutomationTarget, got {type(self.target).__name__}")
        for fname in ("read_enabled", "write_enabled", "visible"):
            val = getattr(self, fname)
            if val is not None and not isinstance(val, bool):
                raise CprValidationError(f"{fname} must be bool or None, got {val!r}")
        if self.height_px is not None:
            if (
                isinstance(self.height_px, bool)
                or not isinstance(self.height_px, int)
                or not (0 <= self.height_px <= 0xFFFFFFFF)
            ):
                raise CprValidationError(f"height_px must be an int in [0, 0xFFFFFFFF] or None, got {self.height_px!r}")
        eff_disc = _validate_lane_flags(self.target, self.discrete, self.bipolar, self.value_range)
        if not isinstance(self.points, tuple):
            raise CprValidationError(f"points must be a tuple of CprAutomationPoint, got {type(self.points).__name__}")
        if self.height_px is not None:
            eff_vis = self.visible if self.visible is not None else bool(self.points)
            if not eff_vis and self.height_px != 0:
                raise CprValidationError(f"height_px must be 0 or None when lane is hidden, got {self.height_px!r}")
            if eff_vis and self.height_px == 0:
                raise CprValidationError("height_px must be > 0 when lane is visible; pass visible=False to hide")
        prev_pos: float | None = None
        for idx, pt in enumerate(self.points):
            if not isinstance(pt, CprAutomationPoint):
                raise CprValidationError(f"points[{idx}] must be CprAutomationPoint, got {type(pt).__name__}")
            if isinstance(pt.position_ticks, bool) or not isinstance(pt.position_ticks, (int, float)) or not math.isfinite(pt.position_ticks):
                raise CprValidationError(f"points[{idx}].position_ticks must be finite, got {pt.position_ticks!r}")
            if isinstance(pt.value, bool) or not isinstance(pt.value, (int, float)) or not math.isfinite(pt.value) or not (0.0 <= float(pt.value) <= 1.0):
                raise CprValidationError(f"points[{idx}].value must be in [0.0, 1.0], got {pt.value!r}")
            if prev_pos is not None and float(pt.position_ticks) <= prev_pos:
                raise CprValidationError(
                    f"Automation points must have strictly increasing position_ticks "
                    f"(conflict at {pt.position_ticks} <= {prev_pos}); separate immediate ramps/steps by at least 1 tick"
                )
            if pt.bezier is not None:
                if eff_disc:
                    raise CprValidationError(f"Bezier curves are not allowed on discrete lane {self.target.kind!r}")
                validate_curve_bezier(pt.bezier, label=f"points[{idx}].bezier")
            prev_pos = float(pt.position_ticks)

    @property
    def height_rows(self) -> float | None:
        """Return the snapped Cubase row count for ``height_px`` (``None`` if unset)."""
        if self.height_px is None:
            return None
        return height_px_to_track_rows(self.height_px)

    @classmethod
    def from_values(
        cls,
        target: CprAutomationTarget,
        points: Sequence[AnyPointInput],
        *,
        value_range: tuple[float, float] | None = None,
        discrete: bool | None = None,
        bipolar: bool | None = None,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a lane spec from natural-unit ``(position_ticks, value[, bezier])`` tuples."""
        try:
            eff_height = resolve_height_px(height_rows=height_rows, height_px=height_px, default_px=None, allow_zero=True)
        except ValueError as exc:
            raise CprValidationError(str(exc)) from exc
        eff_disc = _validate_lane_flags(target, discrete, bipolar, value_range)
        encoded = _encode_point_inputs(target, points, value_range=value_range, discrete=eff_disc)
        return cls(
            target=target,
            points=encoded,
            read_enabled=read_enabled,
            write_enabled=write_enabled,
            visible=visible,
            height_px=eff_height,
            discrete=discrete,
            bipolar=bipolar,
            value_range=value_range,
        )

    @classmethod
    def volume(
        cls,
        points: Sequence[ContinuousPointInput],
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a Volume automation lane spec from ``(ticks, db[, bezier])`` tuples (``-inf..+6.02 dB``)."""
        return cls.from_values(
            CprAutomationTarget.volume(), points, read_enabled=read_enabled, write_enabled=write_enabled, visible=visible, height_px=height_px, height_rows=height_rows
        )

    @classmethod
    def mute(
        cls,
        points: Sequence[DiscretePointInput],
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a Mute automation lane spec from ``(ticks, muted_bool)`` tuples."""
        return cls.from_values(
            CprAutomationTarget.mute(), points, read_enabled=read_enabled, write_enabled=write_enabled, visible=visible, height_px=height_px, height_rows=height_rows
        )

    @classmethod
    def pan(
        cls,
        points: Sequence[ContinuousPointInput],
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a Pan Left-Right automation lane spec from ``(ticks, pan[, bezier])`` tuples (``-1.0..+1.0``)."""
        return cls.from_values(
            CprAutomationTarget.pan(), points, read_enabled=read_enabled, write_enabled=write_enabled, visible=visible, height_px=height_px, height_rows=height_rows
        )

    @classmethod
    def pre_gain(
        cls,
        points: Sequence[ContinuousPointInput],
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a Pre-Gain automation lane spec from ``(ticks, db[, bezier])`` tuples (``-48..+48 dB``)."""
        return cls.from_values(
            CprAutomationTarget.pre_gain(), points, read_enabled=read_enabled, write_enabled=write_enabled, visible=visible, height_px=height_px, height_rows=height_rows
        )

    @classmethod
    def pre_low_cut_on(
        cls,
        points: Sequence[DiscretePointInput],
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a Pre Low-Cut On automation lane spec from ``(ticks, enabled_bool)`` tuples."""
        return cls.from_values(
            CprAutomationTarget.pre_low_cut_on(), points, read_enabled=read_enabled, write_enabled=write_enabled, visible=visible, height_px=height_px, height_rows=height_rows
        )

    @classmethod
    def send_level(
        cls,
        slot_index: int,
        points: Sequence[ContinuousPointInput],
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a Send Level automation lane spec for 0-based *slot_index* from ``(ticks, db[, bezier])`` tuples."""
        return cls.from_values(
            CprAutomationTarget.send_level(slot_index), points, read_enabled=read_enabled, write_enabled=write_enabled, visible=visible, height_px=height_px, height_rows=height_rows
        )

    @classmethod
    def send_on(
        cls,
        slot_index: int,
        points: Sequence[DiscretePointInput],
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a Send On automation lane spec for 0-based *slot_index* from ``(ticks, enabled_bool)`` tuples."""
        return cls.from_values(
            CprAutomationTarget.send_on(slot_index), points, read_enabled=read_enabled, write_enabled=write_enabled, visible=visible, height_px=height_px, height_rows=height_rows
        )

    @classmethod
    def insert_bypass(
        cls,
        slot_index: int,
        points: Sequence[DiscretePointInput],
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build an Insert Bypass automation lane spec for 0-based *slot_index* from ``(ticks, bypassed_bool)`` tuples."""
        return cls.from_values(
            CprAutomationTarget.insert_bypass(slot_index), points, read_enabled=read_enabled, write_enabled=write_enabled, visible=visible, height_px=height_px, height_rows=height_rows
        )

    @classmethod
    def insert_param(
        cls,
        slot_index: int,
        param_tag: int,
        points: Sequence[AnyPointInput],
        *,
        value_range: tuple[float, float] | None = None,
        discrete: bool = False,
        bipolar: bool | None = None,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a VST3 insert parameter automation lane spec for 0-based *slot_index* and 16-bit *param_tag*."""
        return cls.from_values(
            CprAutomationTarget.insert_param(slot_index, param_tag),
            points,
            value_range=value_range,
            discrete=discrete,
            bipolar=bipolar,
            read_enabled=read_enabled,
            write_enabled=write_enabled,
            visible=visible,
            height_px=height_px,
            height_rows=height_rows,
        )

    @classmethod
    def channel_eq_param(
        cls,
        param_tag: int,
        points: Sequence[AnyPointInput],
        *,
        value_range: tuple[float, float] | None = None,
        discrete: bool = False,
        bipolar: bool | None = None,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build a built-in Channel EQ automation lane spec for 16-bit *param_tag*."""
        return cls.from_values(
            CprAutomationTarget.channel_eq_param(param_tag),
            points,
            value_range=value_range,
            discrete=discrete,
            bipolar=bipolar,
            read_enabled=read_enabled,
            write_enabled=write_enabled,
            visible=visible,
            height_px=height_px,
            height_rows=height_rows,
        )

    @classmethod
    def raw(
        cls,
        param_id: int,
        points: Sequence[AnyPointInput],
        *,
        device_path: str = "",
        value_range: tuple[float, float] | None = None,
        discrete: bool = False,
        bipolar: bool | None = None,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Build an explicit raw ``(param_id, device_path)`` automation lane spec."""
        return cls.from_values(
            CprAutomationTarget.raw(param_id, device_path=device_path),
            points,
            value_range=value_range,
            discrete=discrete,
            bipolar=bipolar,
            read_enabled=read_enabled,
            write_enabled=write_enabled,
            visible=visible,
            height_px=height_px,
            height_rows=height_rows,
        )

    @classmethod
    def from_lane(
        cls,
        lane: CprAutomationLane,
        *,
        target: CprAutomationTarget | None = None,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        visible: bool | None = None,
        height_px: int | None = None,
        height_rows: float | int | None = None,
    ) -> CprAutomationLaneSpec:
        """Copy a parsed :class:`CprAutomationLane` verbatim with optional target or state overrides."""
        if not isinstance(lane, CprAutomationLane):
            raise CprValidationError(f"lane must be a CprAutomationLane, got {type(lane).__name__}")
        eff_target = target if target is not None else (lane.target or CprAutomationTarget.raw(lane.param_id, device_path=lane.device_path))
        if not isinstance(eff_target, CprAutomationTarget):
            raise CprValidationError(f"target must be a CprAutomationTarget or None, got {type(eff_target).__name__}")
        try:
            explicit_h = resolve_height_px(height_rows=height_rows, height_px=height_px, default_px=None, allow_zero=True)
        except ValueError as exc:
            raise CprValidationError(str(exc)) from exc
        eff_visible = lane.visible if visible is None else visible
        if explicit_h is not None:
            eff_height: int | None = explicit_h
        elif eff_visible == lane.visible and (eff_visible or lane.height_px == 0) and (not eff_visible or lane.height_px > 0):
            eff_height = lane.height_px
        else:
            eff_height = None
        is_generic = eff_target.kind in _GENERIC_KINDS
        eff_disc = lane.discrete if is_generic else None
        eff_bip = lane.bipolar if is_generic else None
        pts = tuple(
            CprAutomationPoint(pt.position_ticks, pt.value, None if (eff_disc or eff_target.kind in _BOOLEAN_KINDS) else pt.bezier)
            for pt in lane.points
        )
        return cls(
            target=eff_target,
            points=pts,
            read_enabled=lane.read_enabled if read_enabled is None else read_enabled,
            write_enabled=lane.write_enabled if write_enabled is None else write_enabled,
            visible=eff_visible,
            height_px=eff_height,
            discrete=eff_disc,
            bipolar=eff_bip,
        )
