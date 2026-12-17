"""Pure Steinberg 64-bit ``ARCH`` object-header and primitive reader codecs for ``cprlib`` (L1)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import re
import struct

from .codec import NUL_UTF8_BOM

_MAX_INLINE_CHAIN: int = 32
_MAX_ARCH_BOM_STR_LEN: int = 65_536
_INLINE_CHAIN_RE = re.compile(rb"\xff\xff\xff\xff\xff\xff\xff[\xfe\xff](?=\x00\x00\x00)")


@dataclass(frozen=True)
class ArchiveObjectHeader:
    """Decoded Steinberg 64-bit ``ARCH`` object header (inline class chain or ``0x80...`` classref)."""

    class_name: str
    class_version: int
    header_offset: int
    payload_offset: int
    payload_size: int

    @property
    def end_offset(self) -> int:
        return self.payload_offset + self.payload_size


def _read_inline_object_header(
    buf: bytes,
    pos: int,
    bound: int,
    class_table: dict[int, tuple[str, int]],
) -> ArchiveObjectHeader | None:
    cur = pos
    staged: dict[int, tuple[str, int]] = {}
    for _ in range(_MAX_INLINE_CHAIN):
        if cur + 12 > bound or struct.unpack_from(">I", buf, cur)[0] != 0xFFFFFFFF:
            return None
        tag2 = struct.unpack_from(">I", buf, cur + 4)[0]
        if tag2 not in (0xFFFFFFFE, 0xFFFFFFFF):
            return None
        def_off = cur
        cur += 8
        if cur + 4 > bound:
            return None
        ln = int(struct.unpack_from(">I", buf, cur)[0])
        if not (2 <= ln <= 128) or cur + 4 + ln + 2 > bound:
            return None
        raw_name = buf[cur + 4 : cur + 4 + ln]
        if not raw_name.endswith(b"\x00") or not all(32 <= b < 127 for b in raw_name[:-1]):
            return None
        name = raw_name[:-1].decode("ascii")
        ver = int(struct.unpack_from(">H", buf, cur + 4 + ln)[0])
        staged[def_off] = (name, ver)
        cur += 4 + ln + 2
        if tag2 == 0xFFFFFFFF:
            if cur + 8 > bound:
                return None
            size = int(struct.unpack_from(">Q", buf, cur)[0])
            if cur + 8 + size > bound:
                return None
            class_table.update(staged)
            return ArchiveObjectHeader(name, ver, pos, cur + 8, size)
    return None


def read_archive_object_header(
    buf: bytes,
    pos: int,
    class_table: dict[int, tuple[str, int]],
    *,
    limit: int | None = None,
) -> ArchiveObjectHeader | None:
    """Read one Steinberg inline class-definition chain or 64-bit classref + ``u64`` payload size."""
    bound = len(buf) if limit is None else min(limit, len(buf))
    if pos < 0 or pos + 16 > bound:
        return None
    hi, lo = struct.unpack_from(">II", buf, pos)
    if hi == 0xFFFFFFFF:
        return _read_inline_object_header(buf, pos, bound, class_table)
    if hi & 0x80000000:
        ref = ((hi & 0x7FFFFFFF) << 32) | lo
        if ref not in class_table:
            return None
        name, ver = class_table[ref]
        size = int(struct.unpack_from(">Q", buf, pos + 8)[0])
        if pos + 16 + size > bound:
            return None
        return ArchiveObjectHeader(name, ver, pos, pos + 16, size)
    return None


def build_archive_class_table(arch_buf: bytes) -> dict[int, tuple[str, int]]:
    """Populate a Steinberg 64-bit ``ARCH`` classref table from all inline class definitions in *arch_buf*."""
    class_table: dict[int, tuple[str, int]] = {}
    for match in _INLINE_CHAIN_RE.finditer(arch_buf):
        read_archive_object_header(arch_buf, match.start(), class_table)
    return class_table


def read_arch_bom_str(buf: bytes, pos: int, limit: int) -> tuple[str | None, int]:
    """Read a length-prefixed Steinberg ``ARCH`` BOM string (bounded to 64 KiB); ``length == 0`` returns ``("", pos+4)``."""
    if pos < 0 or pos + 4 > limit:
        return None, pos
    length = int(struct.unpack_from(">I", buf, pos)[0])
    if length == 0:
        return "", pos + 4
    end = pos + 4 + length
    if length > _MAX_ARCH_BOM_STR_LEN or end > limit:
        return None, pos
    raw = buf[pos + 4 : end]
    if raw.endswith(NUL_UTF8_BOM):
        return raw[:-4].decode("utf-8", errors="replace"), end
    return raw.rstrip(b"\x00").decode("utf-8", errors="replace"), end


def read_arch_obj_or_ref(
    arch_buf: bytes,
    pos: int,
    class_table: dict[int, tuple[str, int]],
    limit: int,
    *,
    require_backref: bool = False,
) -> tuple[ArchiveObjectHeader | None, int | None, int]:
    """Read an ``ARCH`` object or 8-byte instance reference; returns ``(obj_hdr, instance_ref, next_pos)``."""
    if pos < 0 or pos + 8 > limit:
        return None, None, pos
    hi, lo = struct.unpack_from(">II", arch_buf, pos)
    if hi == 0xFFFFFFFF or (hi & 0x80000000):
        oh = read_archive_object_header(arch_buf, pos, class_table, limit=limit)
        if oh is None:
            return None, None, pos
        return oh, None, oh.end_offset
    ref = (hi << 32) | lo
    if require_backref and ref >= pos:
        return None, None, pos
    return None, (ref if ref > 0 else None), pos + 8


def iter_archive_class_instances(
    arch_buf: bytes,
    class_table: dict[int, tuple[str, int]],
    target_class: str,
    start: int = 0,
    end: int | None = None,
) -> Iterator[ArchiveObjectHeader]:
    """Yield non-overlapping inline and ``0x80...`` classref instances of *target_class* in ``[start, end)``."""
    bound = len(arch_buf) if end is None else min(end, len(arch_buf))
    cls_defs = tuple(off for off, (cn, _v) in class_table.items() if cn == target_class)
    if not cls_defs:
        return
    candidates: list[int] = [off for off in cls_defs if start <= off < bound]
    for off in cls_defs:
        ref_b = struct.pack(">Q", 0x8000000000000000 | off)
        pos = start
        while pos < bound:
            hit = arch_buf.find(ref_b, pos, bound)
            if hit < 0:
                break
            candidates.append(hit)
            pos = hit + 1
    last_end = start
    for off in sorted(set(candidates)):
        if off < last_end:
            continue
        oh = read_archive_object_header(arch_buf, off, class_table, limit=bound)
        if oh is None or oh.class_name != target_class:
            continue
        last_end = oh.end_offset
        yield oh
