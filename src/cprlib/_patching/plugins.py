"""Safe fixed-size in-place VST3 insert patchers (active/power, rack bypass, Steinberg params) (L3)."""

from __future__ import annotations

import math
import struct

from .._core.codec import (
    REC_SUBTYPE_BLOB,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_INT64,
)
from .._core.models import CprCorruptFileError, CprNotFoundError, CprRecord, CprValidationError
from .._parsing.records import child_object, find_child
from .._writing.plugins import patch_steinberg_param_table_bytes
from .mixer import finalize_patched, patch_scalar_record, verify_and_resolve_channel


def _validate_slot_index(slot_index: int) -> int:
    if not isinstance(slot_index, int) or isinstance(slot_index, bool) or slot_index < 0:
        raise CprValidationError(f"slot_index must be a non-negative integer, got {slot_index!r}")
    return slot_index


def _find_insert_slot_plugin(
    recs: tuple[CprRecord, ...],
    channel_name: str,
    slot_index: int,
) -> tuple[CprRecord, ...]:
    ins_obj = child_object(find_child(recs, "InsertFolder"))
    if ins_obj is None:
        raise CprNotFoundError(f"Channel {channel_name!r} has no 'InsertFolder' record")
    slot_rec = find_child(ins_obj, "Slot")
    if (
        slot_rec is None
        or slot_rec.type_code != REC_TYPE_CONTAINER
        or slot_rec.subtype_code != REC_SUBTYPE_RECORD_ARRAY
    ):
        raise CprCorruptFileError(f"Channel {channel_name!r} InsertFolder has no valid 'Slot' array")
    if not slot_rec.value:
        raise CprNotFoundError(f"Channel {channel_name!r} InsertFolder has no slots")
    if slot_index >= len(slot_rec.value):
        raise CprNotFoundError(
            f"Insert slot {slot_index} out of range on channel {channel_name!r} (0..{len(slot_rec.value) - 1})"
        )
    plugin_obj = child_object(find_child(slot_rec.value[slot_index], "Plugin"))
    if plugin_obj is None:
        raise CprNotFoundError(f"Insert slot {slot_index} on channel {channel_name!r} is empty")
    return plugin_obj


def patch_insert_active(
    data: bytes,
    channel_name: str,
    slot_index: int,
    active: bool,
    *,
    channel_index: int | None = None,
) -> bytes:
    """Set ``InsertFolder/Slot[slot_index]/Plugin/Active`` (power ON/OFF) in-place (zero offset shifts)."""
    _validate_slot_index(slot_index)
    if not isinstance(active, bool):
        raise CprValidationError(f"active must be a bool, got {active!r}")
    _off, resolved_name, recs = verify_and_resolve_channel(data, channel_name, channel_index, "patch_insert_active")
    plugin_obj = _find_insert_slot_plugin(recs, resolved_name, slot_index)
    active_rec = find_child(plugin_obj, "Active")
    if active_rec is None:
        raise CprNotFoundError(f"Insert slot {slot_index} on channel {resolved_name!r} has no 'Active' record")
    buf = bytearray(data)
    patch_scalar_record(buf, active_rec, REC_TYPE_INT64, ">q", 1 if active else 0)
    return finalize_patched(buf)


def patch_insert_folder_bypass(
    data: bytes,
    channel_name: str,
    bypassed: bool,
    *,
    channel_index: int | None = None,
) -> bytes:
    """Set channel-level ``InsertFolder/Bypass`` (``0`` or ``1``) in-place (zero offset shifts)."""
    if not isinstance(bypassed, bool):
        raise CprValidationError(f"bypassed must be a bool, got {bypassed!r}")
    _off, resolved_name, recs = verify_and_resolve_channel(
        data, channel_name, channel_index, "patch_insert_folder_bypass"
    )
    ins_obj = child_object(find_child(recs, "InsertFolder"))
    if ins_obj is None:
        raise CprNotFoundError(f"Channel {resolved_name!r} has no 'InsertFolder' record")
    bypass_rec = find_child(ins_obj, "Bypass")
    if bypass_rec is None:
        raise CprNotFoundError(f"Channel {resolved_name!r} InsertFolder has no 'Bypass' record")
    buf = bytearray(data)
    patch_scalar_record(buf, bypass_rec, REC_TYPE_INT64, ">q", 1 if bypassed else 0)
    return finalize_patched(buf)


def patch_insert_param(
    data: bytes,
    channel_name: str,
    slot_index: int,
    param_name: str,
    value: float,
    *,
    channel_index: int | None = None,
) -> bytes:
    """Update a named float64 parameter inside a Steinberg 140-byte ``audioComponent`` table in-place."""
    _validate_slot_index(slot_index)
    if not isinstance(param_name, str) or not param_name.strip():
        raise CprValidationError(f"param_name must be a non-empty string, got {param_name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CprValidationError(f"value must be a finite real number, got {value!r}")
    _off, resolved_name, recs = verify_and_resolve_channel(data, channel_name, channel_index, "patch_insert_param")
    plugin_obj = _find_insert_slot_plugin(recs, resolved_name, slot_index)
    ac_rec = find_child(plugin_obj, "audioComponent")
    if (
        ac_rec is None
        or ac_rec.type_code != REC_TYPE_CONTAINER
        or ac_rec.subtype_code != REC_SUBTYPE_BLOB
        or not isinstance(ac_rec.value, bytes)
    ):
        raise CprCorruptFileError(
            f"Insert slot {slot_index} on channel {resolved_name!r} has no valid 'audioComponent' blob"
        )
    blob = ac_rec.value
    blob_start = ac_rec.end_offset - len(blob)
    hdr_off = blob_start - 8
    if hdr_off < ac_rec.offset or struct.unpack_from(">HHI", data, hdr_off) != (
        REC_TYPE_CONTAINER,
        REC_SUBTYPE_BLOB,
        len(blob),
    ):
        raise CprCorruptFileError(f"Invalid audioComponent blob framing at 0x{ac_rec.offset:x}")
    patched_blob = patch_steinberg_param_table_bytes(blob, param_name, float(value))
    buf = bytearray(data)
    buf[blob_start : ac_rec.end_offset] = patched_blob
    return finalize_patched(buf)
