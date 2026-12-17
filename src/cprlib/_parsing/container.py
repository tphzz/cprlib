"""Outer ``RIF2`` / ``RIFF`` container, ``ROOT``/``ARCH`` section table, and ``PAppVersion`` parser (L2R)."""

from __future__ import annotations

import re
import struct

from .._core.codec import ARCH_TAG, NUL_UTF8_BOM, RIF2_MAGIC, RIFF_MAGIC, ROOT_TAG, decode_bom_string_before
from .._core.models import (
    CprAppVersion,
    CprContainerCheckResult,
    CprCorruptFileError,
    CprError,
    CprHeaderInfo,
    CprSection,
    CprUnsupportedVersionError,
)

MIN_SUPPORTED_MAJOR_VERSION: int = 12
_VERSION_RE = re.compile(rb"(?:Cubase|Nuendo)[^\x00\r\n]{0,40}?(\d{1,2})\.\d+", re.IGNORECASE)
_LEGACY_SX_RE = re.compile(r"\b(?:cubase\s+)?sx\b", re.IGNORECASE)
_APP_NAME_RE = re.compile(r"\b(?:cubase|nuendo)\b", re.IGNORECASE)


def _parse_major_version(app_version: str | None) -> int | None:
    if not app_version:
        return None
    if _LEGACY_SX_RE.search(app_version):
        return 2
    match = re.search(r"(\d{1,2})\.\d+", app_version)
    if match:
        return int(match.group(1))
    return None


def _read_len_ascii(buf: bytes, pos: int) -> tuple[str | None, int]:
    if pos + 4 > len(buf):
        return None, pos
    length = int(struct.unpack_from(">I", buf, pos)[0])
    end = pos + 4 + length
    if length == 0 or length > 128 or end > len(buf):
        return None, pos
    raw = buf[pos + 4 : end]
    text = raw[:-1] if raw.endswith(b"\x00") else raw
    if not all(32 <= b < 127 for b in text):
        return None, pos
    return text.decode("ascii"), end


def _parse_root_descriptor(payload: bytes) -> tuple[str, str]:
    name, pos = _read_len_ascii(payload, 0)
    if name is None:
        return "", ""
    cls_name, _end = _read_len_ascii(payload, pos)
    return name, cls_name or ""


def parse_app_version_payload(payload: bytes) -> CprAppVersion | None:
    """Decode Steinberg's ``PAppVersion`` binary block inside the ``Version`` ``ARCH`` section."""
    marker = payload.find(b"PAppVersion\x00")
    if marker < 0 or marker + 22 > len(payload):
        return None
    pos = marker + len(b"PAppVersion\x00") + 2  # skip u16 class version
    declared = int(struct.unpack_from(">Q", payload, pos)[0])
    pos += 8
    if declared == 0 or pos + declared > len(payload):
        return None
    body = payload[pos : pos + declared]
    cursor = 0
    app_name, cursor = _read_len_ascii(body, cursor)
    version, cursor = _read_len_ascii(body, cursor)
    if not app_name or not version:
        return None
    build_date, cursor = _read_len_ascii(body, cursor)
    build_num: int | None = None
    platform: str | None = None
    encoding: str | None = None
    locale: str | None = None
    if build_date is not None and cursor + 4 <= len(body):
        build_num = int(struct.unpack_from(">I", body, cursor)[0])
        cursor += 4
        platform, cursor = _read_len_ascii(body, cursor)
        if platform is not None and cursor + 4 <= len(body):
            cursor += 4  # reserved u32
            encoding, cursor = _read_len_ascii(body, cursor)
            if encoding is not None:
                locale, _cursor = _read_len_ascii(body, cursor)
    return CprAppVersion(
        app_name=app_name,
        version=version,
        build_date=build_date or "",
        build_number=build_num,
        platform=platform or "",
        encoding=encoding or "",
        locale=locale or "",
    )


def extract_app_version(data: bytes, sections: tuple[CprSection, ...] = ()) -> tuple[str | None, CprAppVersion | None]:
    """Extract structured ``PAppVersion`` (preferred) or best-effort version string from *data*."""
    for sec in sections:
        if sec.tag == "ARCH" and sec.root_name == "Version":
            parsed = parse_app_version_payload(data[sec.payload_offset : sec.end_offset])
            if parsed is not None:
                return parsed.display, parsed

    parsed = parse_app_version_payload(data[: min(len(data), 4096)])
    if parsed is not None:
        return parsed.display, parsed

    generic_candidate: str | None = None
    for hit in re.finditer(b"PAppVersion", data):
        window = data[hit.start() : min(len(data), hit.start() + 512)]
        for marker in re.finditer(re.escape(NUL_UTF8_BOM), window):
            cand = decode_bom_string_before(window, marker.start(), max_len=96)
            if not cand:
                continue
            stripped = cand.strip()
            if _APP_NAME_RE.search(stripped):
                return stripped, None
            if generic_candidate is None and re.search(r"\d+\.\d+", stripped):
                generic_candidate = stripped
    match = _VERSION_RE.search(data[: min(len(data), 1_048_576)])
    if match:
        return match.group(0).decode("utf-8", errors="replace").strip(), None
    return generic_candidate, None


def _scan_sections(data: bytes, start_offset: int, *, is_64bit: bool) -> tuple[CprSection, ...]:
    """Walk sequential ``ROOT`` and ``ARCH`` sections (12-byte u64 headers in RIF2, 8-byte u32 in RIFF)."""
    sections: list[CprSection] = []
    pos = start_offset
    total = len(data)
    hdr_size = 12 if is_64bit else 8
    last_root = ("", "")
    while pos + hdr_size <= total:
        tag = data[pos : pos + 4]
        if tag not in (ROOT_TAG, ARCH_TAG):
            break
        size = int(struct.unpack_from(">Q" if is_64bit else ">I", data, pos + 4)[0])
        payload_start = pos + hdr_size
        if payload_start + size > total:
            raise CprCorruptFileError(
                f"Truncated {tag.decode('ascii')} section at offset {pos}: declared {size} bytes, "
                f"only {total - payload_start} available"
            )
        tag_str = tag.decode("ascii")
        if tag == ROOT_TAG:
            last_root = _parse_root_descriptor(data[payload_start : payload_start + size])
            r_name, r_cls = last_root
        else:
            r_name, r_cls = last_root
            last_root = ("", "")
        sections.append(
            CprSection(
                tag=tag_str,
                offset=pos,
                header_size=hdr_size,
                payload_offset=payload_start,
                payload_size=size,
                root_name=r_name,
                root_class=r_cls,
            )
        )
        pos = payload_start + size
    return tuple(sections)


def parse_cpr_container(data: bytes, *, allow_legacy: bool = False) -> CprHeaderInfo:
    """Validate and parse the outer ``RIF2`` / ``RIFF`` header and ``ROOT``/``ARCH`` section table."""
    if len(data) < 12:
        raise CprCorruptFileError(f"File too short ({len(data)} bytes) to be a valid .cpr project")
    magic = data[:4]
    if magic not in (RIF2_MAGIC, RIFF_MAGIC):
        raise CprCorruptFileError(f"Unsupported .cpr header magic {magic!r}; expected b'RIF2' or b'RIFF'")
    is_64bit = magic == RIF2_MAGIC
    if is_64bit:
        if len(data) < 16:
            raise CprCorruptFileError(f"Truncated RIF2 header ({len(data)} bytes)")
        declared_size = int(struct.unpack_from(">Q", data, 4)[0])
        form_raw = data[12:16]
        scan_start = 16
    else:
        declared_size = int(struct.unpack_from(">I", data, 4)[0])
        form_raw = data[8:12]
        scan_start = 12
    form_tag = form_raw.decode("ascii", errors="replace") if all(32 <= b < 127 for b in form_raw) else ""

    scan_end = min(len(data), scan_start + 128)
    candidates = [pos for tag in (ROOT_TAG, ARCH_TAG) if (pos := data.find(tag, scan_start, scan_end)) >= 0]
    sections = _scan_sections(data, min(candidates), is_64bit=is_64bit) if candidates else ()

    app_version, version_info = extract_app_version(data, sections)
    major = _parse_major_version(app_version)
    if not allow_legacy and major is not None and major < MIN_SUPPORTED_MAJOR_VERSION:
        raise CprUnsupportedVersionError(
            f"Unsupported legacy Cubase/Nuendo project ({app_version}); "
            f"cprlib requires Cubase/Nuendo {MIN_SUPPORTED_MAJOR_VERSION}+"
        )
    return CprHeaderInfo(
        magic=magic.decode("ascii"),
        declared_size=declared_size,
        is_64bit=is_64bit,
        form_tag=form_tag,
        app_version=app_version,
        app_version_info=version_info,
        sections=sections,
    )


def find_arch_section(header: CprHeaderInfo, root_name: str) -> CprSection | None:
    """Return the ``ARCH`` section paired with *root_name* (e.g. ``'Arrangement1'``, ``'Metadata'``)."""
    for sec in header.sections:
        if sec.tag == "ARCH" and sec.root_name == root_name:
            return sec
    return None


def section_for_offset(header: CprHeaderInfo, offset: int) -> tuple[str, int]:
    """Return ``(section_label, relative_offset)`` containing *offset*, or ``('HEADER'/'BODY', offset)``."""
    for idx, sec in enumerate(header.sections):
        if sec.offset <= offset < sec.end_offset:
            label = f"{sec.tag}[{idx}:{sec.root_name}]" if sec.root_name else f"{sec.tag}[{idx}]"
            return label, offset - sec.offset
    header_len = 16 if header.is_64bit else 12
    return ("HEADER", offset) if offset < header_len else ("BODY", offset)


def verify_cpr_container(data: bytes, *, allow_legacy: bool = True) -> CprContainerCheckResult:
    """Verify outer ``RIF2``/``RIFF`` size header, ``ROOT``/``ARCH`` framing, and zero trailing garbage."""
    errors: list[str] = []
    if len(data) < 12:
        return CprContainerCheckResult(False, "", 0, 0, 0, (f"Buffer too short ({len(data)} bytes)",))
    try:
        header = parse_cpr_container(data, allow_legacy=allow_legacy)
    except CprError as exc:
        return CprContainerCheckResult(False, data[:4].decode("latin-1"), 0, len(data), 0, (str(exc),))

    header_len = 16 if header.is_64bit else 12
    actual_payload = len(data) - header_len
    if header.is_64bit:
        if header.declared_size != actual_payload:
            errors.append(
                f"RIF2 declared payload size {header.declared_size} does not match actual {actual_payload} bytes"
            )
    elif header.declared_size != actual_payload + 4:
        errors.append(f"RIFF declared size {header.declared_size} does not match actual {actual_payload + 4} bytes")
    if not header.sections:
        errors.append("No ROOT/ARCH sections found in container")
    else:
        first_off = header.sections[0].offset
        if first_off != header_len:
            errors.append(f"First section starts at {first_off}, expected {header_len}")
        last_end = header.sections[-1].end_offset
        if last_end != len(data):
            errors.append(f"Sections end at {last_end}, leaving {len(data) - last_end} trailing byte(s)")
    return CprContainerCheckResult(
        ok=not errors,
        magic=header.magic,
        declared_size=header.declared_size,
        actual_payload_size=actual_payload,
        section_count=len(header.sections),
        errors=tuple(errors),
    )
