"""Safe fixed-size in-place mixer channel patchers (routing, pre-gain, phase, pan) for ``cprlib`` (L3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import struct

from .._core.archive_codec import read_archive_object_header
from .._core.codec import (
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
)
from .._core.format_tables import PRE_FILTER_DB_TO_SLOPE
from .._core.models import (
    CprCorruptFileError,
    CprNotFoundError,
    CprRecord,
    CprUnsupportedVersionError,
    CprValidationError,
)
from .._core.units import (
    CPR_PRE_GAIN_MAX_DB,
    CPR_VOLUME_MAX_DB,
    db_to_pre_gain_raw,
    db_to_raw_volume,
    pan_to_panner_blob,
    panner_blob_to_pan,
)
from .._parsing.container import parse_cpr_container, verify_cpr_container
from .._parsing.mixer import iter_channel_record_blocks
from .._parsing.records import child_object, find_child, parse_record_sequence
from .._writing.blueprint_helpers import rec_i64, rec_obj, rec_record_arr
from .._writing.mixer_blueprints import LinkGroupBlueprint, build_link_group_entry
from .._writing.plugins import patch_steinberg_param_table_bytes
from .._writing.records import serialize_record

_I64_MAX: int = (1 << 63) - 1
_STANDARD_PANNER_BLOB_SIZE: int = 20


def _patch_input_filter_param(
    buf: bytearray,
    data: bytes,
    recs: tuple[CprRecord, ...],
    param_name: str,
    value: float,
) -> None:
    """Synchronize a named parameter inside ``InputFilter/audioComponent`` if ``InputFilter`` exists."""
    if_rec = find_child(recs, "InputFilter")
    if if_rec is None:
        return
    if_obj = child_object(if_rec)
    if if_obj is None:
        raise CprCorruptFileError(f"InputFilter at 0x{if_rec.offset:x} is not a valid object record")
    ac_rec = find_child(if_obj, "audioComponent")
    if ac_rec is None:
        raise CprCorruptFileError("InputFilter record is missing its 'audioComponent' DSP state blob")
    if (
        ac_rec.type_code != REC_TYPE_CONTAINER
        or ac_rec.subtype_code != REC_SUBTYPE_BLOB
        or not isinstance(ac_rec.value, bytes)
    ):
        raise CprCorruptFileError(f"InputFilter/audioComponent at 0x{ac_rec.offset:x} is not a valid blob record")
    blob_len = len(ac_rec.value)
    blob_start = ac_rec.end_offset - blob_len
    hdr_off = blob_start - 8
    if hdr_off < ac_rec.offset or struct.unpack_from(">HHI", data, hdr_off) != (
        REC_TYPE_CONTAINER,
        REC_SUBTYPE_BLOB,
        blob_len,
    ):
        raise CprCorruptFileError(f"Invalid InputFilter/audioComponent blob framing at 0x{ac_rec.offset:x}")
    cur_blob = bytes(buf[blob_start : ac_rec.end_offset])
    try:
        patched_blob = patch_steinberg_param_table_bytes(cur_blob, param_name, float(value))
    except CprCorruptFileError as exc:
        raise CprCorruptFileError(
            f"Unsupported InputFilter/audioComponent at 0x{ac_rec.offset:x}: {exc}"
        ) from exc
    buf[blob_start : ac_rec.end_offset] = patched_blob


def _validate_channel_selector(channel_name: str, channel_index: int | None) -> str:
    if not isinstance(channel_name, str) or not channel_name.strip():
        raise CprValidationError(f"channel_name must be a non-empty string, got {channel_name!r}")
    if channel_index is not None and (
        not isinstance(channel_index, int) or isinstance(channel_index, bool) or channel_index < 0
    ):
        raise CprValidationError(f"channel_index must be a non-negative integer, got {channel_index!r}")
    return channel_name.strip()


@dataclass(frozen=True)
class ChannelMixerPatch:
    """In-place mixer scalar/blob patch specification for one channel in :func:`patch_channels_mixer`."""

    channel_name: str
    channel_index: int | None = None
    pre_gain_db: float | None = None
    volume_db: float | None = None
    phase_invert: bool | None = None
    pan: float | None = None
    output_bus_uid: int | None = None
    input_bus_uid: int | None = None


def _verify_cpr_for_mixer_patch(data: bytes, caller: str) -> None:
    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError(f"{caller} requires a 64-bit RIF2 Cubase 12+ project")
    pre_check = verify_cpr_container(data, allow_legacy=False)
    if not pre_check.ok:
        raise CprCorruptFileError(f"Source .cpr failed container verification: {'; '.join(pre_check.errors)}")


def _resolve_channel_from_blocks(
    blocks: Sequence[tuple[int, str, tuple[CprRecord, ...]]],
    channel_name: str,
    channel_index: int | None,
) -> tuple[int, str, tuple[CprRecord, ...]]:
    clean_name = _validate_channel_selector(channel_name, channel_index)
    needle = clean_name.casefold()
    if channel_index is not None:
        if not blocks:
            raise CprNotFoundError(f"Channel index {channel_index} out of range (project contains no mixer channels)")
        if channel_index >= len(blocks):
            raise CprNotFoundError(f"Channel index {channel_index} out of range (0..{len(blocks) - 1})")
        target = blocks[channel_index]
        if target[1].casefold() != needle:
            raise CprValidationError(
                f"Channel at index {channel_index} is named {target[1]!r}, expected {channel_name!r}"
            )
        return target
    matches = [blk for blk in blocks if blk[1].casefold() == needle]
    if not matches:
        raise CprNotFoundError(f"Channel not found: {channel_name!r}")
    if len(matches) > 1:
        raise CprValidationError(
            f"Ambiguous channel name {channel_name!r} ({len(matches)} matches); pass channel_index to disambiguate"
        )
    return matches[0]


def verify_and_resolve_channel(
    data: bytes,
    channel_name: str,
    channel_index: int | None,
    caller: str,
) -> tuple[int, str, tuple[CprRecord, ...]]:
    _validate_channel_selector(channel_name, channel_index)
    _verify_cpr_for_mixer_patch(data, caller)
    return _resolve_channel_from_blocks(iter_channel_record_blocks(data), channel_name, channel_index)


def finalize_patched(buf: bytearray) -> bytes:
    result = bytes(buf)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


def patch_scalar_record(buf: bytearray, rec: CprRecord, expected_type: int, fmt: str, value: int | float) -> None:
    if rec.type_code != expected_type:
        raise CprCorruptFileError(
            f"Record {rec.name!r} at 0x{rec.offset:x} has type {rec.type_code}, expected {expected_type}"
        )
    val_off = rec.end_offset - 8
    tag_off = val_off - 2
    if tag_off < rec.offset or rec.end_offset > len(buf):
        raise CprCorruptFileError(f"Invalid scalar record span for {rec.name!r} at 0x{rec.offset:x}")
    if struct.unpack_from(">H", buf, tag_off)[0] != expected_type:
        raise CprCorruptFileError(f"Scalar type tag mismatch for {rec.name!r} at 0x{tag_off:x}")
    struct.pack_into(fmt, buf, val_off, value)


def _find_channel_nested_record(
    recs: tuple[CprRecord, ...],
    container_name: str,
    child_name: str,
    channel_name: str,
) -> CprRecord:
    parent_obj = child_object(find_child(recs, container_name))
    if parent_obj is None:
        raise CprNotFoundError(f"Channel {channel_name!r} has no {container_name!r} record")
    child = find_child(parent_obj, child_name)
    if child is None:
        raise CprNotFoundError(f"Channel {channel_name!r} has no {container_name}/{child_name} record")
    return child


def _validate_bus_uid(uid: int, label: str) -> int:
    if not isinstance(uid, int) or isinstance(uid, bool) or not (0 <= uid <= _I64_MAX):
        raise CprValidationError(f"{label} must be a non-negative 64-bit integer, got {uid!r}")
    return uid


def _validate_pre_gain_db(pre_gain_db: float) -> float:
    if not isinstance(pre_gain_db, (int, float)) or isinstance(pre_gain_db, bool):
        raise CprValidationError(f"pre_gain_db must be a real number, got {pre_gain_db!r}")
    fval = float(pre_gain_db)
    if not math.isfinite(fval) or abs(fval) > CPR_PRE_GAIN_MAX_DB:
        raise CprValidationError(
            f"pre_gain_db must be finite and within ±{CPR_PRE_GAIN_MAX_DB:.3f} dB, got {pre_gain_db!r}"
        )
    return fval


def _validate_volume_db(volume_db: float) -> float:
    if not isinstance(volume_db, (int, float)) or isinstance(volume_db, bool):
        raise CprValidationError(f"volume_db must be a real number, got {volume_db!r}")
    fval = float(volume_db)
    if math.isnan(fval) or fval == math.inf or fval > CPR_VOLUME_MAX_DB:
        raise CprValidationError(
            f"volume_db must be <= +{CPR_VOLUME_MAX_DB:.1f} dB (or -inf), got {volume_db!r}"
        )
    return fval


def _validate_pan(pan: float) -> float:
    if not isinstance(pan, (int, float)) or isinstance(pan, bool):
        raise CprValidationError(f"pan must be a real number, got {pan!r}")
    fval = float(pan)
    if not math.isfinite(fval) or not (-1.0 <= fval <= 1.0):
        raise CprValidationError(f"pan must be finite and within [-1.0, 1.0], got {pan!r}")
    return fval


def _apply_routing_patch(
    buf: bytearray,
    resolved_name: str,
    recs: tuple[CprRecord, ...],
    out_uid: int | None,
    in_uid: int | None,
) -> None:
    if out_uid is not None:
        rec = _find_channel_nested_record(recs, "OutputBusValue", "Value", resolved_name)
        patch_scalar_record(buf, rec, REC_TYPE_INT64, ">q", out_uid)
    if in_uid is not None:
        rec = _find_channel_nested_record(recs, "InputBusValue", "Value", resolved_name)
        patch_scalar_record(buf, rec, REC_TYPE_INT64, ">q", in_uid)


def _apply_pre_gain_patch(
    buf: bytearray, data: bytes, resolved_name: str, recs: tuple[CprRecord, ...], fval: float,
) -> None:
    rec = _find_channel_nested_record(recs, "InputGain", "Value", resolved_name)
    patch_scalar_record(buf, rec, REC_TYPE_FLOAT64, ">d", db_to_pre_gain_raw(fval))
    _patch_input_filter_param(buf, data, recs, "input", fval)


def _apply_phase_patch(
    buf: bytearray, data: bytes, resolved_name: str, recs: tuple[CprRecord, ...], phase_invert: bool,
) -> None:
    rec = find_child(recs, "InputPhase")
    if rec is None:
        raise CprNotFoundError(f"Channel {resolved_name!r} has no 'InputPhase' record")
    patch_scalar_record(buf, rec, REC_TYPE_INT64, ">q", 1 if phase_invert else 0)
    _patch_input_filter_param(buf, data, recs, "phaseinvert", 1.0 if phase_invert else 0.0)


def _apply_pan_patch(
    buf: bytearray, data: bytes, resolved_name: str, recs: tuple[CprRecord, ...], fval: float,
) -> None:
    rec = _find_channel_nested_record(recs, "Panner", "audioComponent", resolved_name)
    if rec.type_code != REC_TYPE_CONTAINER or rec.subtype_code != REC_SUBTYPE_BLOB or not isinstance(rec.value, bytes):
        raise CprCorruptFileError(f"Channel {resolved_name!r} Panner/audioComponent is not a valid blob record")
    blob_len = len(rec.value)
    blob_start = rec.end_offset - blob_len
    hdr_off = blob_start - 8
    if hdr_off < rec.offset or struct.unpack_from(">HHI", data, hdr_off) != (
        REC_TYPE_CONTAINER,
        REC_SUBTYPE_BLOB,
        blob_len,
    ):
        raise CprCorruptFileError(f"Invalid Panner/audioComponent blob framing at 0x{rec.offset:x}")
    cur_blob = bytes(buf[blob_start : rec.end_offset])
    if len(cur_blob) != _STANDARD_PANNER_BLOB_SIZE or panner_blob_to_pan(cur_blob) is None:
        raise CprValidationError(
            f"Channel {resolved_name!r} Panner/audioComponent ({len(cur_blob)} bytes) is not a supported 20-byte Standard Balance Panner blob"
        )
    buf[blob_start : rec.end_offset] = pan_to_panner_blob(fval, template_blob=cur_blob)


def _apply_volume_patch(
    buf: bytearray, resolved_name: str, recs: tuple[CprRecord, ...], fval: float,
) -> None:
    vol_rec = find_child(recs, "Volume")
    vol_obj = child_object(vol_rec)
    if vol_obj is None:
        raise CprNotFoundError(f"Channel {resolved_name!r} has no 'Volume' record")
    val_rec = find_child(vol_obj, "Value")
    if val_rec is None:
        raise CprNotFoundError(f"Channel {resolved_name!r} has no 'Volume/Value' record")
    raw_val = db_to_raw_volume(fval)
    anchor_val = -255.0 if (fval == -math.inf or raw_val == 0.0) else fval
    patch_scalar_record(buf, val_rec, REC_TYPE_FLOAT64, ">d", raw_val)
    anchor_rec = find_child(vol_obj, "AnchorValue")
    if anchor_rec is not None and anchor_rec.type_code == REC_TYPE_FLOAT64:
        patch_scalar_record(buf, anchor_rec, REC_TYPE_FLOAT64, ">d", anchor_val)


def patch_channel_routing(
    data: bytes,
    channel_name: str,
    *,
    output_bus_uid: int | None = None,
    input_bus_uid: int | None = None,
    channel_index: int | None = None,
) -> bytes:
    """Update a channel's ``OutputBusValue/Value`` and/or ``InputBusValue/Value`` Bus UID in-place."""
    if output_bus_uid is None and input_bus_uid is None:
        raise CprValidationError("At least one of output_bus_uid or input_bus_uid must be provided")
    out_uid = _validate_bus_uid(output_bus_uid, "output_bus_uid") if output_bus_uid is not None else None
    in_uid = _validate_bus_uid(input_bus_uid, "input_bus_uid") if input_bus_uid is not None else None
    _off, resolved_name, recs = verify_and_resolve_channel(data, channel_name, channel_index, "patch_channel_routing")
    buf = bytearray(data)
    _apply_routing_patch(buf, resolved_name, recs, out_uid, in_uid)
    return finalize_patched(buf)


def patch_channel_pre_gain(
    data: bytes,
    channel_name: str,
    pre_gain_db: float,
    *,
    channel_index: int | None = None,
) -> bytes:
    """Update a channel's ``InputGain/Value`` (Pre-Gain dB in ``±48.16 dB``) in-place."""
    fval = _validate_pre_gain_db(pre_gain_db)
    _off, resolved_name, recs = verify_and_resolve_channel(data, channel_name, channel_index, "patch_channel_pre_gain")
    buf = bytearray(data)
    _apply_pre_gain_patch(buf, data, resolved_name, recs, fval)
    return finalize_patched(buf)


def patch_channel_phase(
    data: bytes,
    channel_name: str,
    phase_invert: bool,
    *,
    channel_index: int | None = None,
) -> bytes:
    """Update a channel's ``InputPhase`` polarity invert flag (``0`` or ``1``) in-place."""
    if not isinstance(phase_invert, bool):
        raise CprValidationError(f"phase_invert must be a bool, got {phase_invert!r}")
    _off, resolved_name, recs = verify_and_resolve_channel(data, channel_name, channel_index, "patch_channel_phase")
    buf = bytearray(data)
    _apply_phase_patch(buf, data, resolved_name, recs, phase_invert)
    return finalize_patched(buf)


def patch_channel_pan(
    data: bytes,
    channel_name: str,
    pan: float,
    *,
    channel_index: int | None = None,
) -> bytes:
    """Update a channel's ``Panner/audioComponent`` balance pan (``[-1.0, +1.0]``) in-place."""
    fval = _validate_pan(pan)
    _off, resolved_name, recs = verify_and_resolve_channel(data, channel_name, channel_index, "patch_channel_pan")
    buf = bytearray(data)
    _apply_pan_patch(buf, data, resolved_name, recs, fval)
    return finalize_patched(buf)


def patch_channel_volume(
    data: bytes,
    channel_name: str,
    volume_db: float,
    *,
    channel_index: int | None = None,
) -> bytes:
    """Update a channel's ``Volume/Value`` (and ``Volume/AnchorValue`` if present) in-place."""
    fval = _validate_volume_db(volume_db)
    _off, resolved_name, recs = verify_and_resolve_channel(data, channel_name, channel_index, "patch_channel_volume")
    buf = bytearray(data)
    _apply_volume_patch(buf, resolved_name, recs, fval)
    return finalize_patched(buf)


def _validate_batch_mixer_patch(
    patch: ChannelMixerPatch,
    blocks: Sequence[tuple[int, str, tuple[CprRecord, ...]]],
) -> tuple[str, tuple[CprRecord, ...], float | None, float | None, bool | None, float | None, int | None, int | None]:
    if not isinstance(patch, ChannelMixerPatch):
        raise CprValidationError(f"Expected ChannelMixerPatch, got {type(patch).__name__}")
    if (
        patch.pre_gain_db is None
        and patch.volume_db is None
        and patch.phase_invert is None
        and patch.pan is None
        and patch.output_bus_uid is None
        and patch.input_bus_uid is None
    ):
        raise CprValidationError(f"ChannelMixerPatch for {patch.channel_name!r} specifies no fields to update")
    pre_val = _validate_pre_gain_db(patch.pre_gain_db) if patch.pre_gain_db is not None else None
    vol_val = _validate_volume_db(patch.volume_db) if patch.volume_db is not None else None
    if patch.phase_invert is not None and not isinstance(patch.phase_invert, bool):
        raise CprValidationError(f"phase_invert must be a bool, got {patch.phase_invert!r}")
    pan_val = _validate_pan(patch.pan) if patch.pan is not None else None
    out_uid = _validate_bus_uid(patch.output_bus_uid, "output_bus_uid") if patch.output_bus_uid is not None else None
    in_uid = _validate_bus_uid(patch.input_bus_uid, "input_bus_uid") if patch.input_bus_uid is not None else None
    _off, resolved_name, recs = _resolve_channel_from_blocks(blocks, patch.channel_name, patch.channel_index)
    return resolved_name, recs, pre_val, vol_val, patch.phase_invert, pan_val, out_uid, in_uid


def patch_channels_mixer(data: bytes, patches: Sequence[ChannelMixerPatch]) -> bytes:
    """Apply a batch of fixed-size in-place mixer channel updates in a single container parse pass."""
    _verify_cpr_for_mixer_patch(data, "patch_channels_mixer")
    if not patches:
        return data
    blocks = iter_channel_record_blocks(data)
    staged = [_validate_batch_mixer_patch(p, blocks) for p in patches]
    buf = bytearray(data)
    for resolved_name, recs, pre_val, vol_val, phase_val, pan_val, out_uid, in_uid in staged:
        if out_uid is not None or in_uid is not None:
            _apply_routing_patch(buf, resolved_name, recs, out_uid, in_uid)
        if pre_val is not None:
            _apply_pre_gain_patch(buf, data, resolved_name, recs, pre_val)
        if phase_val is not None:
            _apply_phase_patch(buf, data, resolved_name, recs, phase_val)
        if pan_val is not None:
            _apply_pan_patch(buf, data, resolved_name, recs, pan_val)
        if vol_val is not None:
            _apply_volume_patch(buf, resolved_name, recs, vol_val)
    return finalize_patched(buf)


def _validate_pre_filter_updates(
    *,
    low_cut_enabled: bool | None,
    low_cut_freq_hz: float | None,
    low_cut_slope_db: int | None,
    high_cut_enabled: bool | None,
    high_cut_freq_hz: float | None,
    high_cut_slope_db: int | None,
    bypassed: bool | None,
) -> dict[str, float]:
    updates: dict[str, float] = {}
    for flag, key in ((low_cut_enabled, "lowcuton"), (high_cut_enabled, "highcuton"), (bypassed, "bypass")):
        if flag is not None:
            if not isinstance(flag, bool):
                raise CprValidationError(f"{key} flag must be bool, got {flag!r}")
            updates[key] = 1.0 if flag else 0.0
    for freq, key, lo, hi in (
        (low_cut_freq_hz, "lowcutfreq", 20.0, 20000.0),
        (high_cut_freq_hz, "highcutfreq", 50.0, 20000.0),
    ):
        if freq is not None:
            if isinstance(freq, bool) or not isinstance(freq, (int, float)):
                raise CprValidationError(f"{key} must be a real number in [{lo}, {hi}] Hz, got {freq!r}")
            fval = float(freq)
            if not math.isfinite(fval) or not (lo <= fval <= hi):
                raise CprValidationError(f"{key} must be in [{lo:g}, {hi:g}] Hz, got {freq!r}")
            updates[key] = fval
    for slope, key in ((low_cut_slope_db, "lowcutslope"), (high_cut_slope_db, "highcutslope")):
        if slope is not None:
            if isinstance(slope, bool) or not isinstance(slope, int) or slope not in PRE_FILTER_DB_TO_SLOPE:
                raise CprValidationError(
                    f"{key} must be one of {sorted(PRE_FILTER_DB_TO_SLOPE)} dB/oct, got {slope!r}"
                )
            updates[key] = float(PRE_FILTER_DB_TO_SLOPE[slope])
    if not updates:
        raise CprValidationError("At least one Pre filter parameter must be provided")
    return updates


def patch_channel_pre_filter(
    data: bytes,
    channel_name: str,
    *,
    low_cut_enabled: bool | None = None,
    low_cut_freq_hz: float | None = None,
    low_cut_slope_db: int | None = None,
    high_cut_enabled: bool | None = None,
    high_cut_freq_hz: float | None = None,
    high_cut_slope_db: int | None = None,
    bypassed: bool | None = None,
    channel_index: int | None = None,
) -> bytes:
    """Update Pre section Low-Cut (HPF) and/or High-Cut (LPF) parameters inside ``InputFilter`` in-place."""
    updates = _validate_pre_filter_updates(
        low_cut_enabled=low_cut_enabled,
        low_cut_freq_hz=low_cut_freq_hz,
        low_cut_slope_db=low_cut_slope_db,
        high_cut_enabled=high_cut_enabled,
        high_cut_freq_hz=high_cut_freq_hz,
        high_cut_slope_db=high_cut_slope_db,
        bypassed=bypassed,
    )
    _off, resolved_name, recs = verify_and_resolve_channel(data, channel_name, channel_index, "patch_channel_pre_filter")
    if find_child(recs, "InputFilter") is None:
        raise CprNotFoundError(f"Channel {resolved_name!r} has no 'InputFilter' Pre section record")
    buf = bytearray(data)
    for param_name, val in updates.items():
        _patch_input_filter_param(buf, data, recs, param_name, val)
    return finalize_patched(buf)


def _validate_direct_routing_args(
    output_bus_enabled: bool | None,
    summing_mode: bool | None,
    bypassed: bool | None,
    slot_outputs: Mapping[int, int] | None,
) -> dict[int, int]:
    if output_bus_enabled is None and summing_mode is None and bypassed is None and not slot_outputs:
        raise CprValidationError("At least one Direct Routing field must be provided")
    for flag, label in ((output_bus_enabled, "output_bus_enabled"), (summing_mode, "summing_mode"), (bypassed, "bypassed")):
        if flag is not None and not isinstance(flag, bool):
            raise CprValidationError(f"{label} must be bool, got {flag!r}")
    validated_slots: dict[int, int] = {}
    if slot_outputs is not None:
        if not isinstance(slot_outputs, Mapping):
            raise CprValidationError(f"slot_outputs must be a mapping of slot_index (1..7) -> bus_uid, got {slot_outputs!r}")
        for idx, uid in slot_outputs.items():
            if isinstance(idx, bool) or not isinstance(idx, int) or not (1 <= idx <= 7):
                raise CprValidationError(f"Direct Routing slot_index must be in 1..7, got {idx!r}")
            if isinstance(uid, bool) or not isinstance(uid, int) or not (0 <= uid <= _I64_MAX):
                raise CprValidationError(f"Direct Routing bus UID for slot {idx} must be in 0..{_I64_MAX}, got {uid!r}")
            validated_slots[idx] = uid
    return validated_slots


def patch_channel_direct_routing(
    data: bytes,
    channel_name: str,
    *,
    output_bus_enabled: bool | None = None,
    summing_mode: bool | None = None,
    bypassed: bool | None = None,
    slot_outputs: Mapping[int, int] | None = None,
    channel_index: int | None = None,
) -> bytes:
    """Patch Direct Routing flags and slot destination bus UIDs in-place (zero offset shifts).

    *slot_outputs* maps 1-based Direct Routing slot index ``1..7`` (Cubase UI Slots 2..8;
    Slot 0 / Main Output bus UID is edited via :func:`patch_channel_routing`) to destination
    bus UID (``0`` clears the assignment and zeroes an existing ``On`` record in-place).
    Note: because Cubase omits the 17-byte ``Slot[i]/On`` record when a slot is OFF,
    in-place patching cannot activate an OFF slot (cannot insert a missing ``On`` record).
    """
    validated_slots = _validate_direct_routing_args(output_bus_enabled, summing_mode, bypassed, slot_outputs)
    _off, resolved_name, recs = verify_and_resolve_channel(
        data, channel_name, channel_index, "patch_channel_direct_routing"
    )
    buf = bytearray(data)
    if output_bus_enabled is not None:
        rec = _find_channel_nested_record(recs, "outputBusEnable", "Value", resolved_name)
        patch_scalar_record(buf, rec, REC_TYPE_INT64, ">q", 1 if output_bus_enabled else 0)
    if summing_mode is not None or bypassed is not None or validated_slots:
        dr_obj = child_object(find_child(recs, "directRoutingFolder"))
        if dr_obj is None:
            raise CprNotFoundError(f"Channel {resolved_name!r} has no 'directRoutingFolder' record")
        if summing_mode is not None:
            sm_rec = find_child(dr_obj, "SummingMode")
            if sm_rec is None:
                raise CprNotFoundError(f"Channel {resolved_name!r} directRoutingFolder has no 'SummingMode' record")
            patch_scalar_record(buf, sm_rec, REC_TYPE_INT64, ">q", 1 if summing_mode else 0)
        if bypassed is not None:
            byp_rec = find_child(dr_obj, "Bypass")
            if byp_rec is None:
                raise CprNotFoundError(f"Channel {resolved_name!r} directRoutingFolder has no 'Bypass' record")
            patch_scalar_record(buf, byp_rec, REC_TYPE_INT64, ">q", 1 if bypassed else 0)
        if validated_slots:
            slot_rec = find_child(dr_obj, "Slot")
            if (
                slot_rec is None
                or slot_rec.type_code != REC_TYPE_CONTAINER
                or slot_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
            ):
                raise CprNotFoundError(f"Channel {resolved_name!r} directRoutingFolder has no 'Slot' array")
            for slot_idx, bus_uid in validated_slots.items():
                arr_idx = slot_idx - 1
                if arr_idx >= len(slot_rec.value):
                    raise CprNotFoundError(f"Channel {resolved_name!r} has no Direct Routing slot {slot_idx}")
                slot_group = slot_rec.value[arr_idx]
                out_obj = child_object(find_child(slot_group, "Output"))
                val_rec = find_child(out_obj, "Value") if out_obj is not None else None
                if val_rec is None:
                    raise CprNotFoundError(f"Channel {resolved_name!r} Direct Routing slot {slot_idx} has no Output/Value")
                patch_scalar_record(buf, val_rec, REC_TYPE_INT64, ">q", bus_uid)
                if bus_uid == 0:
                    on_rec = find_child(slot_group, "On")
                    if on_rec is not None and on_rec.type_code == REC_TYPE_INT64:
                        patch_scalar_record(buf, on_rec, REC_TYPE_INT64, ">q", 0)
    return finalize_patched(buf)


def _extract_existing_channel_links(
    mixer_children: tuple[CprRecord, ...],
) -> tuple[list[tuple[CprRecord, ...]], set[str], list[CprRecord], list[CprRecord]]:
    existing_groups: list[tuple[CprRecord, ...]] = []
    existing_ids: set[str] = set()
    extra_cl_children: list[CprRecord] = []
    other_children: list[CprRecord] = []
    for child in mixer_children:
        if child.name == "ChannelLinkVersion":
            continue
        if child.name == "ChannelLink" and isinstance(child.value, tuple):
            for cl_child in child.value:
                if (
                    cl_child.name == "groups"
                    and cl_child.subtype_code == REC_SUBTYPE_RECORD_ARRAY
                    and isinstance(cl_child.value, tuple)
                ):
                    for grp in cl_child.value:
                        existing_groups.append(grp)
                        id_rec = find_child(grp, "id")
                        if id_rec is not None and isinstance(id_rec.value, str):
                            existing_ids.add(id_rec.value.strip())
                else:
                    extra_cl_children.append(cl_child)
            continue
        other_children.append(child)
    return existing_groups, existing_ids, extra_cl_children, other_children


def patch_devices_channel_links(devices_payload: bytes, link_groups: Sequence[LinkGroupBlueprint]) -> bytes:
    """Surgically upsert ``link_groups`` into ``Devices -> Mixer -> ChannelLink/groups``."""
    if not link_groups:
        return devices_payload
    fa = read_archive_object_header(devices_payload, 0, {})
    if fa is None or fa.class_name != "FAttributes" or fa.payload_size < 4 or fa.end_offset > len(devices_payload):
        raise CprCorruptFileError("Devices section is missing a valid leading FAttributes header")
    body_len_off = fa.payload_offset - 8
    recs, stop_off, trunc_err = parse_record_sequence(devices_payload, fa.payload_offset + 4, fa.end_offset)
    mixer_rec = find_child(recs, "Mixer")
    if mixer_rec is None or mixer_rec.subtype_code != REC_SUBTYPE_OBJECT or not isinstance(mixer_rec.value, tuple):
        detail = f" ({trunc_err})" if trunc_err else ""
        raise CprCorruptFileError(f"Devices section is missing Mixer record{detail}")
    if trunc_err is not None and mixer_rec.end_offset > stop_off:
        raise CprCorruptFileError(f"Devices Mixer record truncated: {trunc_err}")

    existing_groups, existing_ids, extra_cl_children, other_children = _extract_existing_channel_links(mixer_rec.value)
    added_any = False
    for lg in link_groups:
        gid, entry = build_link_group_entry(lg)
        if gid not in existing_ids:
            existing_ids.add(gid)
            existing_groups.append(entry)
            added_any = True
    if not added_any:
        return devices_payload

    cl_rec = rec_obj("ChannelLink", (*extra_cl_children, rec_record_arr("groups", existing_groups)))
    new_mixer = rec_obj("Mixer", (*other_children, rec_i64("ChannelLinkVersion", 1), cl_rec))
    new_mixer_bytes = serialize_record(new_mixer)
    delta = len(new_mixer_bytes) - (mixer_rec.end_offset - mixer_rec.offset)
    new_body_len = fa.payload_size + delta
    if new_body_len < 4:
        raise CprCorruptFileError(f"Patched Devices FAttributes body length {new_body_len} is invalid")
    out = bytearray(devices_payload[: mixer_rec.offset] + new_mixer_bytes + devices_payload[mixer_rec.end_offset :])
    struct.pack_into(">Q", out, body_len_off, new_body_len)
    return bytes(out)


def remove_devices_channel_links(
    devices_payload: bytes,
    group_ids: Sequence[str],
) -> tuple[bytes, tuple[str, ...]]:
    """Remove *group_ids* from ``Devices -> Mixer -> ChannelLink/groups`` and return ``(payload, removed_ids)``."""
    if isinstance(group_ids, (str, bytes, bytearray)):
        raise CprValidationError("group_ids must be a sequence of group ID strings, not a bare string/bytes")
    target_ids: set[str] = set()
    for gid in group_ids:
        if not isinstance(gid, str):
            raise CprValidationError(f"group_ids entries must be str, got {type(gid).__name__}")
        cleaned = gid.strip()
        if cleaned:
            target_ids.add(cleaned)
    if not target_ids:
        return devices_payload, ()
    fa = read_archive_object_header(devices_payload, 0, {})
    if fa is None or fa.class_name != "FAttributes" or fa.payload_size < 4 or fa.end_offset > len(devices_payload):
        return devices_payload, ()
    body_len_off = fa.payload_offset - 8
    recs, stop_off, trunc_err = parse_record_sequence(devices_payload, fa.payload_offset + 4, fa.end_offset)
    mixer_rec = find_child(recs, "Mixer")
    if mixer_rec is None or mixer_rec.subtype_code != REC_SUBTYPE_OBJECT or not isinstance(mixer_rec.value, tuple):
        return devices_payload, ()
    if trunc_err is not None and mixer_rec.end_offset > stop_off:
        raise CprCorruptFileError(f"Devices Mixer record truncated: {trunc_err}")

    existing_groups, _existing_ids, extra_cl_children, other_children = _extract_existing_channel_links(mixer_rec.value)
    kept_groups: list[tuple[CprRecord, ...]] = []
    removed_ids: list[str] = []
    for grp in existing_groups:
        id_rec = find_child(grp, "id")
        gid = id_rec.value.strip() if (id_rec is not None and isinstance(id_rec.value, str)) else ""
        if gid and gid in target_ids:
            removed_ids.append(gid)
        else:
            kept_groups.append(grp)
    if not removed_ids:
        return devices_payload, ()

    cl_rec = rec_obj("ChannelLink", (*extra_cl_children, rec_record_arr("groups", kept_groups)))
    new_mixer = rec_obj("Mixer", (*other_children, rec_i64("ChannelLinkVersion", 1), cl_rec))
    new_mixer_bytes = serialize_record(new_mixer)
    delta = len(new_mixer_bytes) - (mixer_rec.end_offset - mixer_rec.offset)
    new_body_len = fa.payload_size + delta
    if new_body_len < 4:
        raise CprCorruptFileError(f"Patched Devices FAttributes body length {new_body_len} is invalid")
    out = bytearray(devices_payload[: mixer_rec.offset] + new_mixer_bytes + devices_payload[mixer_rec.end_offset :])
    struct.pack_into(">Q", out, body_len_off, new_body_len)
    return bytes(out), tuple(removed_ids)


def _clear_slot_array_bus_refs(
    buf: bytearray,
    slot_rec: CprRecord | None,
    deleted_uids: frozenset[int],
) -> bool:
    if (
        slot_rec is None
        or slot_rec.type_code != REC_TYPE_CONTAINER
        or slot_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
        or not isinstance(slot_rec.value, tuple)
    ):
        return False
    changed = False
    for slot_group in slot_rec.value:
        out_obj = child_object(find_child(slot_group, "Output"))
        val_rec = find_child(out_obj, "Value") if out_obj is not None else None
        if val_rec is not None and val_rec.type_code == REC_TYPE_INT64 and isinstance(val_rec.value, int):
            if val_rec.value in deleted_uids:
                patch_scalar_record(buf, val_rec, REC_TYPE_INT64, ">q", 0)
                for flag_name in ("On", "OldOn"):
                    flag_rec = find_child(slot_group, flag_name)
                    if flag_rec is not None and flag_rec.type_code == REC_TYPE_INT64:
                        patch_scalar_record(buf, flag_rec, REC_TYPE_INT64, ">q", 0)
                changed = True
    return changed


def clear_dangling_bus_refs(
    data: bytes,
    deleted_bus_uids: frozenset[int],
    *,
    skip_channel_indices: frozenset[int] = frozenset(),
) -> bytes:
    """In-place clear primary Output, Send, and Direct Routing slots targeting *deleted_bus_uids*."""
    if not deleted_bus_uids:
        return data
    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        return data
    blocks = iter_channel_record_blocks(data)
    buf = bytearray(data)
    changed = False
    for ch_idx, (_offset, _name, recs) in enumerate(blocks):
        if ch_idx in skip_channel_indices:
            continue
        out_obj = child_object(find_child(recs, "OutputBusValue"))
        out_val = find_child(out_obj, "Value") if out_obj is not None else None
        if out_val is not None and out_val.type_code == REC_TYPE_INT64 and isinstance(out_val.value, int):
            if out_val.value in deleted_bus_uids:
                patch_scalar_record(buf, out_val, REC_TYPE_INT64, ">q", 0)
                changed = True
        for folder_name in ("SendFolder", "directRoutingFolder"):
            folder_obj = child_object(find_child(recs, folder_name))
            slot_rec = find_child(folder_obj, "Slot") if folder_obj is not None else None
            if _clear_slot_array_bus_refs(buf, slot_rec, deleted_bus_uids):
                changed = True
    return bytes(buf) if changed else data
