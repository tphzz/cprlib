"""Immutable-source ``.cpr`` binary buffer wrapper and section splicer for validated patching (L3)."""

from __future__ import annotations

from pathlib import Path
import struct

from .._core.codec import RIFF_MAGIC
from .._core.io import atomic_write_bytes, read_bytes_file
from .._core.models import CprCorruptFileError, CprHeaderInfo, CprValidationError
from .._parsing.container import parse_cpr_container
from .._writing.container import rebuild_rif2_container

_U32_MAX: int = 0xFFFFFFFF


class CprBuffer:
    """In-memory ``.cpr`` container buffer holding raw bytes and parsed section layout."""

    def __init__(self, data: bytes, *, header: CprHeaderInfo | None = None, allow_legacy: bool = False) -> None:
        self._data = bytes(data)
        self._header = header if header is not None else parse_cpr_container(self._data, allow_legacy=allow_legacy)

    @classmethod
    def from_file(cls, path: str | Path, *, allow_legacy: bool = False) -> CprBuffer:
        return cls(read_bytes_file(path), allow_legacy=allow_legacy)

    @classmethod
    def from_bytes(cls, data: bytes, *, allow_legacy: bool = False) -> CprBuffer:
        return cls(data, allow_legacy=allow_legacy)

    @property
    def raw_bytes(self) -> bytes:
        return self._data

    @property
    def header(self) -> CprHeaderInfo:
        return self._header

    def to_bytes(self) -> bytes:
        return self._data

    def save(self, path: str | Path) -> Path:
        """Write buffer bytes atomically to *path*."""
        return atomic_write_bytes(path, self._data)


def replace_section_payload(data: bytes, section_index: int, new_payload: bytes) -> bytes:
    """Replace one section's payload and recalculate both section and outer container sizes."""
    if isinstance(section_index, bool) or not isinstance(section_index, int):
        raise CprValidationError(f"section_index must be an int (not bool), got {section_index!r}")
    header = parse_cpr_container(data, allow_legacy=True)
    if not header.sections:
        raise CprCorruptFileError("Cannot replace section payload: container has no ROOT/ARCH sections")
    header_len = 16 if header.is_64bit else 12
    if header.sections[0].offset != header_len or header.sections[-1].end_offset != len(data):
        raise CprCorruptFileError(
            "Cannot replace section payload: container has unexpected prefix or trailing bytes outside ROOT/ARCH"
        )
    if not (0 <= section_index < len(header.sections)):
        raise CprValidationError(f"section_index {section_index} out of range (0..{len(header.sections) - 1})")
    if not isinstance(new_payload, (bytes, bytearray, memoryview)):
        raise CprValidationError(f"new_payload must be bytes-like, got {type(new_payload).__name__}")
    replacement = bytes(new_payload)
    form = header.form_tag.encode("ascii") if len(header.form_tag) == 4 else b"NUND"
    if header.is_64bit:
        rebuilt: list[tuple[str, bytes]] = [
            (sec.tag, replacement if idx == section_index else data[sec.payload_offset : sec.end_offset])
            for idx, sec in enumerate(header.sections)
        ]
        return rebuild_rif2_container(rebuilt, form_tag=form)

    parts: list[bytes] = []
    for idx, sec in enumerate(header.sections):
        pay = replacement if idx == section_index else data[sec.payload_offset : sec.end_offset]
        if len(pay) > _U32_MAX:
            raise CprValidationError(f"32-bit RIFF section payload exceeds u32 max ({len(pay)} bytes)")
        parts.append(sec.tag.encode("ascii") + struct.pack(">I", len(pay)) + pay)
    body = b"".join(parts)
    if len(body) + 4 > _U32_MAX:
        raise CprValidationError(f"32-bit RIFF container exceeds u32 max ({len(body) + 4} bytes)")
    return RIFF_MAGIC + struct.pack(">I", len(body) + 4) + form + body
