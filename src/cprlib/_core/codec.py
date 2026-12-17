"""Big-endian binary reader/writer primitives and format constants for ``cprlib`` (L1)."""

from __future__ import annotations

import struct
from typing import Literal

from .models import CprCorruptFileError, CprValidationError

# Container magic tags
RIF2_MAGIC: bytes = b"RIF2"
RIFF_MAGIC: bytes = b"RIFF"
ROOT_TAG: bytes = b"ROOT"
ARCH_TAG: bytes = b"ARCH"

# Named-record grammar type & subtype codes
REC_TYPE_INT64: int = 1
REC_TYPE_CONTAINER: int = 2
REC_TYPE_FLOAT64: int = 4
REC_TYPE_STRING: int = 8

REC_SUBTYPE_INT64_ARRAY: int = 0x0002
REC_SUBTYPE_STRING_ARRAY: int = 0x0004
REC_SUBTYPE_RECORD_ARRAY: int = 0x0005
REC_SUBTYPE_OBJECT: int = 0x0006
REC_SUBTYPE_BLOB: int = 0x0007
REC_SUBTYPE_INSTANCE: int = 0x0014
REC_SUBTYPE_INSTANCE_ARRAY: int = 0x00C9

# Modern Cubase 12+ binary anchors
UTF8_BOM: bytes = b"\xef\xbb\xbf"
NUL_UTF8_BOM: bytes = b"\x00\xef\xbb\xbf"
CHANNEL_ANCHOR: bytes = b"\x00\x00\x00\x05Name\x00\x00\x02\x00\x06\x00\x00\x00\x01\x00\x00\x00\x07String\x00\x00\x08"
TRACK_NODE_MAGIC: bytes = b"\x00\x00\x02\x0b\x00\x00\x02\xf0"
CLIP_DEF_MAGIC: bytes = b"\x80\x00\x06\x36"
INLINE_EVENT_DEF: bytes = b"\xff\xff\xff\xff\x00\x00\x00\x0cMAudioEvent\x00\x00\x05"

MAX_RECORD_NAME_LEN: int = 64
MAX_CLASS_NAME_LEN: int = 64
MAX_RECORD_DEPTH: int = 64


class BinaryReader:
    """Bounds-checked big-endian binary reader over an immutable buffer."""

    __slots__ = ("_data", "_pos", "_end")

    def __init__(self, data: bytes | memoryview, pos: int = 0, end: int | None = None) -> None:
        mv = memoryview(data)
        limit = len(mv) if end is None else min(end, len(mv))
        if pos < 0 or pos > limit:
            raise CprCorruptFileError(f"Reader start offset {pos} out of bounds [0, {limit}]")
        self._data = mv
        self._pos = pos
        self._end = limit

    @property
    def pos(self) -> int:
        return self._pos

    @property
    def end(self) -> int:
        return self._end

    @property
    def remaining(self) -> int:
        return self._end - self._pos

    def read_bytes(self, count: int) -> bytes:
        if count < 0 or self._pos + count > self._end:
            raise CprCorruptFileError(
                f"Unexpected EOF reading {count} byte(s) at offset {self._pos} (limit {self._end})"
            )
        chunk = bytes(self._data[self._pos : self._pos + count])
        self._pos += count
        return chunk

    def u16(self) -> int:
        return int(struct.unpack(">H", self.read_bytes(2))[0])

    def u32(self) -> int:
        return int(struct.unpack(">I", self.read_bytes(4))[0])

    def i64(self) -> int:
        return int(struct.unpack(">q", self.read_bytes(8))[0])

    def u64(self) -> int:
        return int(struct.unpack(">Q", self.read_bytes(8))[0])

    def f64(self) -> float:
        return float(struct.unpack(">d", self.read_bytes(8))[0])

    def read_ascii_name(self, *, max_len: int = MAX_RECORD_NAME_LEN) -> str:
        start = self._pos
        length = self.u32()
        if length == 0 or length > max_len:
            raise CprCorruptFileError(f"Invalid record name length {length} at offset {start}")
        raw = self.read_bytes(length)
        if raw[-1:] != b"\x00":
            raise CprCorruptFileError(f"Record name not NUL-terminated at offset {start}")
        text = raw[:-1]
        if not text or not all(32 <= b < 127 for b in text):
            raise CprCorruptFileError(f"Non-printable record name at offset {start}")
        return text.decode("ascii")

    def read_bom_string_flagged(self) -> tuple[str, Literal["bom", "plain_nul", "empty"]]:
        """Read a ``REC_TYPE_STRING`` payload and return ``(text, encoding_kind)``."""
        start = self._pos
        length = self.u32()
        if length > self.remaining:
            raise CprCorruptFileError(f"BOM string length {length} exceeds remaining bytes at offset {start}")
        if length == 0:
            return "", "empty"
        raw = self.read_bytes(length)
        if raw.endswith(NUL_UTF8_BOM):
            return raw[:-4].decode("utf-8", errors="replace"), "bom"
        if raw.endswith(b"\x00"):
            return raw[:-1].decode("utf-8", errors="replace"), "plain_nul"
        return raw.decode("utf-8", errors="replace"), "plain_nul"

    def read_bom_string(self) -> str:
        text, _kind = self.read_bom_string_flagged()
        return text

    def read_array_bom_string_flagged(self) -> tuple[str, bool]:
        """Read one ``0x0004`` string entry and return ``(text, bom_outside_len)``."""
        start = self._pos
        length = self.u32()
        if length > self.remaining:
            raise CprCorruptFileError(f"String-array entry length {length} exceeds remaining bytes at offset {start}")
        raw = self.read_bytes(length)
        trailing = False
        if self.remaining >= 3 and bytes(self._data[self._pos : self._pos + 3]) == UTF8_BOM:
            self._pos += 3
            trailing = True
        if raw.endswith(UTF8_BOM):
            raw = raw[:-3]
        return raw.rstrip(b"\x00").decode("utf-8", errors="replace"), trailing

    def read_array_bom_string(self) -> str:
        """Read one string entry inside a ``0x0004`` string array (BOM may trail ``u32`` length)."""
        text, _trailing = self.read_array_bom_string_flagged()
        return text


def encode_ascii_name(name: str, *, max_len: int = MAX_RECORD_NAME_LEN) -> bytes:
    """Encode an ASCII NUL-terminated record or class name with big-endian ``u32`` length."""
    if not isinstance(name, str):
        raise CprValidationError(f"Record name must be str, got {type(name).__name__}")
    try:
        encoded = name.encode("ascii")
    except UnicodeEncodeError as exc:
        raise CprValidationError(f"Record name must be ASCII: {name!r}") from exc
    if not encoded or len(encoded) + 1 > max_len:
        raise CprValidationError(f"Record name length out of range (1..{max_len - 1}): {name!r}")
    if not all(32 <= b < 127 for b in encoded):
        raise CprValidationError(f"Record name contains non-printable ASCII: {name!r}")
    return struct.pack(">I", len(encoded) + 1) + encoded + b"\x00"


def encode_bom_string(value: str, *, encoding_kind: str = "bom") -> bytes:
    """Encode a Steinberg string record (``'bom'``, ``'plain_nul'``, or ``'empty'``)."""
    if not isinstance(value, str):
        raise CprValidationError(f"BOM string value must be str, got {type(value).__name__}")
    if encoding_kind == "empty":
        if value != "":
            raise CprValidationError("encoding_kind='empty' requires an empty string")
        return struct.pack(">I", 0)
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CprValidationError(f"String value cannot be encoded as UTF-8: {value!r}") from exc
    if encoding_kind == "plain_nul":
        payload = encoded + b"\x00"
        return struct.pack(">I", len(payload)) + payload
    if encoding_kind != "bom":
        raise CprValidationError(f"Unsupported string encoding_kind {encoding_kind!r}")
    payload = encoded + NUL_UTF8_BOM
    return struct.pack(">I", len(payload)) + payload


def encode_array_bom_string(value: str, *, trailing_bom: bool = False) -> bytes:
    """Encode a ``0x0004`` string-array entry, optionally placing UTF-8 BOM after ``u32`` length."""
    if not isinstance(value, str):
        raise CprValidationError(f"String-array entry must be str, got {type(value).__name__}")
    if not trailing_bom:
        return encode_bom_string(value)
    try:
        payload = value.encode("utf-8") + b"\x00"
    except UnicodeEncodeError as exc:
        raise CprValidationError(f"String-array entry cannot be encoded as UTF-8: {value!r}") from exc
    return struct.pack(">I", len(payload)) + payload + UTF8_BOM


def decode_bom_string_before(data: bytes, end: int, *, max_len: int = 96) -> str | None:
    """Scan backwards from *end* (the ``\\x00`` before ``EF BB BF``) for a valid BOM string."""
    if end < 5 or end > len(data):
        return None
    for length in range(1, max_len + 1):
        start = end - length
        if start < 4:
            break
        stored = struct.unpack_from(">I", data, start - 4)[0]
        if stored == length + 4:
            try:
                return data[start:end].decode("utf-8")
            except UnicodeDecodeError:
                continue
    return None
