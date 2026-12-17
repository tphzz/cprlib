"""Recursive big-endian named-record AST parser for Cubase/Nuendo ``.cpr`` (L2R)."""

from __future__ import annotations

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
    BinaryReader,
)
from .._core.models import CprCorruptFileError, CprRecord


def _require_count_fits(reader: BinaryReader, count: int, min_item_bytes: int, label: str, offset: int) -> None:
    if count * min_item_bytes > reader.remaining:
        raise CprCorruptFileError(
            f"{label} count {count} exceeds remaining {reader.remaining} bytes at offset {offset}"
        )


def _parse_instance_body(reader: BinaryReader, name: str, start: int, depth: int) -> CprRecord:
    if depth > MAX_RECORD_DEPTH:
        raise CprCorruptFileError(f"Record nesting exceeded maximum depth ({MAX_RECORD_DEPTH}) at offset {start}")
    class_name = reader.read_ascii_name(max_len=MAX_CLASS_NAME_LEN)
    class_flags = reader.u32()
    uid = reader.u32()
    child_count = reader.u32()
    _require_count_fits(reader, child_count, 8, f"Instance {class_name!r} children", start)
    children = tuple(_parse_record_from_reader(reader, depth + 1) for _ in range(child_count))
    return CprRecord(
        name=name,
        type_code=REC_TYPE_CONTAINER,
        subtype_code=REC_SUBTYPE_INSTANCE,
        value=children,
        offset=start,
        end_offset=reader.pos,
        class_name=class_name,
        class_flags=class_flags,
        uid=uid,
    )


def _parse_container(reader: BinaryReader, name: str, start: int, depth: int) -> CprRecord:
    subtype = reader.u16()
    if subtype == REC_SUBTYPE_OBJECT:
        count = reader.u32()
        _require_count_fits(reader, count, 8, f"Object {name!r}", start)
        kids = tuple(_parse_record_from_reader(reader, depth + 1) for _ in range(count))
        return CprRecord(name, REC_TYPE_CONTAINER, kids, subtype, start, reader.pos)
    if subtype == REC_SUBTYPE_RECORD_ARRAY:
        n_items = reader.u32()
        _require_count_fits(reader, n_items, 4, f"Record array {name!r}", start)
        groups_list: list[tuple[CprRecord, ...]] = []
        for _ in range(n_items):
            grp_off = reader.pos
            grp_count = reader.u32()
            _require_count_fits(reader, grp_count, 8, f"Record array group in {name!r}", grp_off)
            groups_list.append(tuple(_parse_record_from_reader(reader, depth + 1) for _ in range(grp_count)))
        return CprRecord(name, REC_TYPE_CONTAINER, tuple(groups_list), subtype, start, reader.pos)
    if subtype == REC_SUBTYPE_BLOB:
        size = reader.u32()
        blob = reader.read_bytes(size)
        return CprRecord(name, REC_TYPE_CONTAINER, blob, subtype, start, reader.pos)
    if subtype == REC_SUBTYPE_INT64_ARRAY:
        count = reader.u32()
        _require_count_fits(reader, count, 8, f"Int64 array {name!r}", start)
        ints = tuple(reader.i64() for _ in range(count))
        return CprRecord(name, REC_TYPE_CONTAINER, ints, subtype, start, reader.pos)
    if subtype == REC_SUBTYPE_STRING_ARRAY:
        count = reader.u32()
        _require_count_fits(reader, count, 4, f"String array {name!r}", start)
        parsed = [reader.read_array_bom_string_flagged() for _ in range(count)]
        strs = tuple(s for s, _flag in parsed)
        flags = tuple(flag for _s, flag in parsed)
        return CprRecord(name, REC_TYPE_CONTAINER, strs, subtype, start, reader.pos, trailing_bom_flags=flags)
    if subtype == REC_SUBTYPE_INSTANCE:
        return _parse_instance_body(reader, name, start, depth)
    if subtype == REC_SUBTYPE_INSTANCE_ARRAY:
        return _parse_instance_array(reader, name, start, depth)
    raise CprCorruptFileError(f"Unknown container subtype 0x{subtype:04x} for record {name!r} at offset {start}")


def _parse_instance_array(reader: BinaryReader, name: str, start: int, depth: int) -> CprRecord:
    count = reader.u32()
    _require_count_fits(reader, count, 2, f"Instance array {name!r}", start)
    items: list[CprRecord | None] = []
    for _ in range(count):
        item_start = reader.pos
        tag = reader.u16()
        if tag == REC_SUBTYPE_INSTANCE:
            items.append(_parse_instance_body(reader, "", item_start, depth + 1))
        elif tag == 0:
            items.append(None)
        else:
            raise CprCorruptFileError(f"Unexpected instance-array tag 0x{tag:04x} at offset {item_start}")
    return CprRecord(name, REC_TYPE_CONTAINER, tuple(items), REC_SUBTYPE_INSTANCE_ARRAY, start, reader.pos)


def _parse_record_from_reader(reader: BinaryReader, depth: int) -> CprRecord:
    if depth > MAX_RECORD_DEPTH:
        raise CprCorruptFileError(f"Record nesting exceeded maximum depth ({MAX_RECORD_DEPTH}) at offset {reader.pos}")
    start = reader.pos
    name = reader.read_ascii_name()
    type_code = reader.u16()
    if type_code == REC_TYPE_INT64:
        return CprRecord(name, type_code, reader.i64(), None, start, reader.pos)
    if type_code == REC_TYPE_FLOAT64:
        return CprRecord(name, type_code, reader.f64(), None, start, reader.pos)
    if type_code == REC_TYPE_STRING:
        text, enc_kind = reader.read_bom_string_flagged()
        return CprRecord(name, type_code, text, None, start, reader.pos, string_encoding=enc_kind)
    if type_code == REC_TYPE_CONTAINER:
        return _parse_container(reader, name, start, depth)
    raise CprCorruptFileError(f"Unknown record type {type_code} for {name!r} at offset {start}")


def parse_record(data: bytes | memoryview, pos: int = 0, end: int | None = None) -> CprRecord:
    """Parse one named Steinberg record starting at *pos*."""
    reader = BinaryReader(data, pos, end)
    return _parse_record_from_reader(reader, 0)


def parse_record_sequence(
    data: bytes | memoryview,
    pos: int = 0,
    end: int | None = None,
) -> tuple[tuple[CprRecord, ...], int, str | None]:
    """Parse consecutive named records from *pos* until *end* or parse boundary."""
    reader = BinaryReader(data, pos, end)
    records: list[CprRecord] = []
    while reader.remaining > 0:
        saved = reader.pos
        try:
            records.append(_parse_record_from_reader(reader, 0))
        except CprCorruptFileError as exc:
            return tuple(records), saved, str(exc)
    return tuple(records), reader.pos, None


def find_child(records: tuple[CprRecord, ...], name: str) -> CprRecord | None:
    """Return the first record in *records* whose ``name`` equals *name*."""
    for rec in records:
        if rec.name == name:
            return rec
    return None


def child_object(record: CprRecord | None) -> tuple[CprRecord, ...] | None:
    """Return child records when *record* is an object (``0x0006``) or instance (``0x0014``)."""
    if record is None or record.type_code != REC_TYPE_CONTAINER:
        return None
    if record.subtype_code in (REC_SUBTYPE_OBJECT, REC_SUBTYPE_INSTANCE):
        val = record.value
        if isinstance(val, tuple):
            return val
    return None


def child_blob(record: CprRecord | None) -> bytes | None:
    """Return raw bytes when *record* is a binary blob (``0x0007``)."""
    if record is not None and record.type_code == REC_TYPE_CONTAINER and record.subtype_code == REC_SUBTYPE_BLOB:
        if isinstance(record.value, (bytes, bytearray)):
            return bytes(record.value)
    return None


def child_string(record: CprRecord | None) -> str | None:
    """Unwrap either a direct string record or a ``{"String": ...}`` wrapper object."""
    if record is None:
        return None
    if record.type_code == REC_TYPE_STRING and isinstance(record.value, str):
        return record.value
    kids = child_object(record)
    if kids is not None:
        inner = find_child(kids, "String")
        if inner is not None and isinstance(inner.value, str):
            return inner.value
    return None


def record_to_dict(record: CprRecord) -> Any:
    """Convert a :class:`CprRecord` tree into JSON-friendly Python primitives."""
    if record.type_code != REC_TYPE_CONTAINER:
        return record.value
    sub = record.subtype_code
    if sub == REC_SUBTYPE_OBJECT:
        return _records_to_dict(record.value)
    if sub == REC_SUBTYPE_RECORD_ARRAY:
        return [_records_to_dict(group) for group in record.value]
    if sub == REC_SUBTYPE_BLOB:
        return f"<blob {len(record.value)} bytes>"
    if sub in (REC_SUBTYPE_INT64_ARRAY, REC_SUBTYPE_STRING_ARRAY):
        return list(record.value)
    if sub == REC_SUBTYPE_INSTANCE:
        out: dict[str, Any] = {"_class": record.class_name, "_uid": record.uid}
        out.update(_records_to_dict(record.value))
        return out
    if sub == REC_SUBTYPE_INSTANCE_ARRAY:
        return [record_to_dict(item) if item is not None else None for item in record.value]
    return record.value


def _records_to_dict(records: tuple[CprRecord, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    multi: set[str] = set()
    for rec in records:
        val = record_to_dict(rec)
        if rec.name in out:
            if rec.name not in multi:
                out[rec.name] = [out[rec.name]]
                multi.add(rec.name)
            out[rec.name].append(val)
        else:
            out[rec.name] = val
    return out
