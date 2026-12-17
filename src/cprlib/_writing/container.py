"""``RIF2`` 64-bit container serializer for ``cprlib`` (L2W)."""

from __future__ import annotations

from collections.abc import Sequence
import struct

from .._core.codec import ARCH_TAG, RIF2_MAGIC, ROOT_TAG
from .._core.models import CprValidationError


def _to_ascii_4cc(value: object, label: str) -> bytes:
    if isinstance(value, str):
        try:
            raw = value.encode("ascii")
        except UnicodeEncodeError as exc:
            raise CprValidationError(f"{label} must be ASCII, got {value!r}") from exc
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
    else:
        raise CprValidationError(f"{label} must be str or bytes, got {type(value).__name__}")
    if len(raw) != 4 or not all(32 <= b < 127 for b in raw):
        raise CprValidationError(f"{label} must be 4 printable ASCII bytes, got {value!r}")
    return raw


def rebuild_rif2_container(
    sections: Sequence[tuple[str | bytes, bytes]],
    *,
    form_tag: str | bytes = b"NUND",
) -> bytes:
    """Serialize ``(tag, payload)`` sections into a byte-exact 64-bit ``RIF2`` container."""
    form_bytes = _to_ascii_4cc(form_tag, "RIF2 form_tag")
    body_parts: list[bytes] = []
    for raw_tag, payload in sections:
        tag_bytes = _to_ascii_4cc(raw_tag, "Section tag")
        if tag_bytes not in (ROOT_TAG, ARCH_TAG):
            raise CprValidationError(f"Unsupported section tag {raw_tag!r}; expected 'ROOT' or 'ARCH'")
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise CprValidationError(f"Section payload must be bytes-like, got {type(payload).__name__}")
        buf = bytes(payload)
        body_parts.append(tag_bytes + struct.pack(">Q", len(buf)) + buf)
    body = b"".join(body_parts)
    return RIF2_MAGIC + struct.pack(">Q", len(body)) + form_bytes + body
