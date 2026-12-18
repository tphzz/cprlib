"""Safe fixed-size in-place track patchers (selection and existing track color) for ``cprlib`` (L3)."""

from __future__ import annotations

import struct

from .._core.models import (
    CprCorruptFileError,
    CprHeaderInfo,
    CprNotFoundError,
    CprUnsupportedVersionError,
    CprValidationError,
)
from .._parsing.archive import (
    ArchiveFolderSpan,
    ArchiveTrackSpan,
    extract_color_palette,
    scan_archive_structure,
)
from .._parsing.container import find_arch_section, parse_cpr_container, verify_cpr_container

_I64_MAX: int = (1 << 63) - 1
_BRAF_PREFIX: bytes = b"braF\x00\x01"


def load_verified_structure(
    data: bytes,
    caller: str,
) -> tuple[CprHeaderInfo, tuple[ArchiveTrackSpan, ...], tuple[ArchiveFolderSpan, ...]]:
    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError(f"{caller} requires a 64-bit RIF2 Cubase 12+ project")
    pre_check = verify_cpr_container(data, allow_legacy=False)
    if not pre_check.ok:
        raise CprCorruptFileError(f"Source .cpr failed container verification: {'; '.join(pre_check.errors)}")
    if find_arch_section(header, "Arrangement1") is None:
        raise CprCorruptFileError(f"{caller}: Arrangement1 ARCH section not found")
    tracks, folders = scan_archive_structure(data, header)
    return header, tracks, folders


def resolve_target_track_span(
    spans: tuple[ArchiveTrackSpan, ...],
    track_name: str,
    track_index: int | None,
) -> ArchiveTrackSpan:
    needle = track_name.strip().casefold()
    if track_index is not None:
        if track_index >= len(spans):
            raise CprNotFoundError(f"Track index {track_index} out of range (0..{len(spans) - 1})")
        target = spans[track_index]
        if target.name.casefold() != needle:
            raise CprValidationError(f"Track at index {track_index} is named {target.name!r}, expected {track_name!r}")
        return target
    matches = [s for s in spans if s.name.casefold() == needle]
    if not matches:
        raise CprNotFoundError(f"Track not found: {track_name!r}")
    if len(matches) > 1:
        raise CprValidationError(
            f"Ambiguous track name {track_name!r} ({len(matches)} matches); pass track_index to disambiguate"
        )
    return matches[0]


def deselect_all_tracks(data: bytes) -> bytes:
    """Clear the ``selected`` flag on every track and folder in ``Arrangement1`` without shifting offsets."""
    _header, tracks, folders = load_verified_structure(data, "deselect_all_tracks")
    buf = bytearray(data)
    for span in tracks:
        if span.abs_payload_offset + 2 <= span.abs_end_offset:
            struct.pack_into(">H", buf, span.abs_payload_offset, 0)
    for folder in folders:
        if folder.abs_folder_payload_offset + 2 <= folder.abs_folder_end_offset:
            struct.pack_into(">H", buf, folder.abs_folder_payload_offset, 0)
    result = bytes(buf)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result


def patch_track_color(
    data: bytes,
    track_name: str,
    color_index: int,
    *,
    track_index: int | None = None,
) -> bytes:
    """Update an existing ``braF`` palette color index on *track_name* in-place (zero offset shifts).

    Raises :class:`CprValidationError` if *track_name* is ambiguous (pass *track_index* to
    disambiguate), if *color_index* is out of range, or if the track has no existing ``braF`` tag.
    """
    if not isinstance(track_name, str) or not track_name.strip():
        raise CprValidationError(f"track_name must be a non-empty string, got {track_name!r}")
    if not isinstance(color_index, int) or isinstance(color_index, bool) or not (0 <= color_index <= _I64_MAX):
        raise CprValidationError(f"color_index must be a non-negative 64-bit integer, got {color_index!r}")
    if track_index is not None and (
        not isinstance(track_index, int) or isinstance(track_index, bool) or track_index < 0
    ):
        raise CprValidationError(f"track_index must be a non-negative integer, got {track_index!r}")

    header, spans, _folders = load_verified_structure(data, "patch_track_color")
    palette = extract_color_palette(data, header)
    if not palette:
        raise CprCorruptFileError("Cannot patch track color: UColorSet palette not found in project")
    if color_index >= len(palette):
        raise CprValidationError(f"color_index {color_index} out of palette range (0..{len(palette) - 1})")

    target = resolve_target_track_span(spans, track_name, track_index)
    off = target.braf_value_abs_offset
    if off is None:
        raise CprValidationError(
            f"Track {track_name!r} has no existing 'braF' color property; in-place update requires an existing color tag"
        )
    if not (target.abs_payload_offset + 6 <= off <= target.abs_end_offset - 8) or data[off - 6 : off] != _BRAF_PREFIX:
        raise CprCorruptFileError(f"Invalid 'braF' color tag framing at offset 0x{off:x} for track {track_name!r}")
    buf = bytearray(data)
    struct.pack_into(">q", buf, off, color_index)
    result = bytes(buf)
    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(post_check.errors)}")
    return result
