"""Byte-exact big-endian serializer for Steinberg named-record AST nodes (L2W)."""

from __future__ import annotations

from collections.abc import Sequence
import struct
from typing import Any

from .._core.codec import (
    MAX_CLASS_NAME_LEN,
    MAX_RECORD_DEPTH,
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
    encode_array_bom_string,
    encode_ascii_name,
    encode_bom_string,
)
from .._core.models import CprRecord, CprValidationError

_I64_MIN: int = -(1 << 63)
_I64_MAX: int = (1 << 63) - 1
_U32_MAX: int = (1 << 32) - 1
_U16_MAX: int = (1 << 16) - 1


def _pack_u16(val: Any, label: str) -> bytes:
    if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= _U16_MAX):
        raise CprValidationError(f"{label} must be an integer in 0..{_U16_MAX}, got {val!r}")
    return struct.pack(">H", val)


def _pack_u32(val: Any, label: str) -> bytes:
    if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= _U32_MAX):
        raise CprValidationError(f"{label} must be an integer in 0..{_U32_MAX}, got {val!r}")
    return struct.pack(">I", val)


def _pack_i64(val: Any, label: str) -> bytes:
    if not isinstance(val, int) or isinstance(val, bool) or not (_I64_MIN <= val <= _I64_MAX):
        raise CprValidationError(f"{label} must be a 64-bit signed integer, got {val!r}")
    return struct.pack(">q", val)


def _require_record_seq(val: Any, label: str) -> Sequence[CprRecord]:
    if not isinstance(val, (tuple, list)) or not all(isinstance(item, CprRecord) for item in val):
        raise CprValidationError(f"{label} must be a sequence of CprRecord")
    return val


def _serialize_instance_body(record: CprRecord, depth: int) -> bytes:
    if depth > MAX_RECORD_DEPTH:
        raise CprValidationError(f"Record nesting exceeded maximum depth ({MAX_RECORD_DEPTH})")
    if not isinstance(record.class_name, str) or not record.class_name:
        raise CprValidationError(f"Instance record {record.name!r} requires a non-empty class_name")
    children = _require_record_seq(record.value, f"Instance record {record.name!r} value")
    parts = [
        encode_ascii_name(record.class_name, max_len=MAX_CLASS_NAME_LEN),
        _pack_u32(record.class_flags, f"Instance {record.name!r} class_flags"),
        _pack_u32(record.uid, f"Instance {record.name!r} uid"),
        _pack_u32(len(children), f"Instance {record.name!r} child_count"),
    ]
    for child in children:
        parts.append(_serialize_record(child, depth + 1))
    return b"".join(parts)


def _serialize_container(record: CprRecord, depth: int) -> bytes:
    sub = record.subtype_code
    if sub is None:
        raise CprValidationError(f"Container record {record.name!r} is missing subtype_code")
    head = _pack_u16(sub, f"Container {record.name!r} subtype_code")
    if sub == REC_SUBTYPE_OBJECT:
        kids = _require_record_seq(record.value, f"Object {record.name!r}")
        return head + _pack_u32(len(kids), "object count") + b"".join(_serialize_record(c, depth + 1) for c in kids)
    if sub == REC_SUBTYPE_RECORD_ARRAY:
        return head + _serialize_record_array(record, depth)
    if sub == REC_SUBTYPE_BLOB:
        if not isinstance(record.value, (bytes, bytearray, memoryview)):
            raise CprValidationError(
                f"Blob record {record.name!r} requires bytes-like value, got {type(record.value).__name__}"
            )
        blob = bytes(record.value)
        return head + _pack_u32(len(blob), "blob size") + blob
    if sub == REC_SUBTYPE_INT64_ARRAY:
        if not isinstance(record.value, (tuple, list)):
            raise CprValidationError(f"Int64 array {record.name!r} requires a sequence of ints")
        return (
            head
            + _pack_u32(len(record.value), "int64 array count")
            + b"".join(_pack_i64(v, f"Int64 array {record.name!r} item") for v in record.value)
        )
    if sub == REC_SUBTYPE_STRING_ARRAY:
        return head + _serialize_string_array(record)
    if sub == REC_SUBTYPE_INSTANCE:
        return head + _serialize_instance_body(record, depth)
    if sub == REC_SUBTYPE_INSTANCE_ARRAY:
        return head + _serialize_instance_array(record, depth)
    raise CprValidationError(f"Unsupported container subtype 0x{sub:04x} for record {record.name!r}")


def _serialize_record_array(record: CprRecord, depth: int) -> bytes:
    if not isinstance(record.value, (tuple, list)):
        raise CprValidationError(f"Record array {record.name!r} requires a sequence of record sequences")
    parts = [_pack_u32(len(record.value), "record array count")]
    for group in record.value:
        recs = _require_record_seq(group, f"Record array {record.name!r} group")
        parts.append(_pack_u32(len(recs), "record group count"))
        parts.extend(_serialize_record(c, depth + 1) for c in recs)
    return b"".join(parts)


def _serialize_string_array(record: CprRecord) -> bytes:
    if not isinstance(record.value, (tuple, list)):
        raise CprValidationError(f"String array {record.name!r} requires a sequence of str")
    flags = record.trailing_bom_flags
    parts = [_pack_u32(len(record.value), "string array count")]
    for idx, item in enumerate(record.value):
        trailing = bool(flags[idx]) if idx < len(flags) else False
        parts.append(encode_array_bom_string(item, trailing_bom=trailing))
    return b"".join(parts)


def _serialize_instance_array(record: CprRecord, depth: int) -> bytes:
    if not isinstance(record.value, (tuple, list)):
        raise CprValidationError(f"Instance array {record.name!r} requires a sequence of CprRecord | None")
    parts = [_pack_u32(len(record.value), "instance array count")]
    for item in record.value:
        if item is None:
            parts.append(struct.pack(">H", 0))
        elif isinstance(item, CprRecord):
            parts.append(struct.pack(">H", REC_SUBTYPE_INSTANCE))
            parts.append(_serialize_instance_body(item, depth + 1))
        else:
            raise CprValidationError(f"Instance array {record.name!r} item must be CprRecord or None")
    return b"".join(parts)


def _serialize_record(record: CprRecord, depth: int) -> bytes:
    if depth > MAX_RECORD_DEPTH:
        raise CprValidationError(f"Record nesting exceeded maximum depth ({MAX_RECORD_DEPTH})")
    if not isinstance(record, CprRecord):
        raise CprValidationError(f"Expected CprRecord, got {type(record).__name__}")
    prefix = encode_ascii_name(record.name) + _pack_u16(record.type_code, f"Record {record.name!r} type_code")
    if record.type_code == REC_TYPE_INT64:
        return prefix + _pack_i64(record.value, f"Int64 record {record.name!r}")
    if record.type_code == REC_TYPE_FLOAT64:
        if not isinstance(record.value, (int, float)) or isinstance(record.value, bool):
            raise CprValidationError(f"Float64 record {record.name!r} requires numeric value, got {record.value!r}")
        try:
            packed_f64 = struct.pack(">d", float(record.value))
        except (OverflowError, ValueError, TypeError, struct.error) as exc:
            raise CprValidationError(f"Float64 record {record.name!r} value out of range: {record.value!r}") from exc
        return prefix + packed_f64
    if record.type_code == REC_TYPE_STRING:
        return prefix + encode_bom_string(record.value, encoding_kind=record.string_encoding)
    if record.type_code == REC_TYPE_CONTAINER:
        return prefix + _serialize_container(record, depth)
    raise CprValidationError(f"Unsupported record type {record.type_code} for record {record.name!r}")


def serialize_record(record: CprRecord) -> bytes:
    """Serialize a :class:`CprRecord` back into Steinberg big-endian named-record bytes."""
    return _serialize_record(record, 0)


def serialize_record_sequence(records: Sequence[CprRecord]) -> bytes:
    """Serialize a sequence of :class:`CprRecord` objects consecutively."""
    return b"".join(serialize_record(rec) for rec in records)
