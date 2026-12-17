"""Project settings extraction from ``PArrangeSetup`` and ``Metadata`` (``StMedia::PAttributes``) (L2R)."""

from __future__ import annotations

from collections.abc import Mapping
import math
import struct
from types import MappingProxyType
from typing import Any

from .._core.codec import BinaryReader
from .._core.format_tables import FRAME_RATE_LABELS, PAN_LAW_LABELS
from .._core.models import CprCorruptFileError, CprHeaderInfo, CprSessionSettings
from .container import find_arch_section
from .records import parse_record, record_to_dict

_SAMPLE_FORMAT_BITS: Mapping[str, int] = MappingProxyType(
    {
        "int16": 16,
        "int24": 24,
        "int32": 32,
        "flt32": 32,
        "float32": 32,
        "flt64": 64,
        "float64": 64,
    }
)


def locate_arrange_setup(data: bytes, header: CprHeaderInfo | None = None) -> tuple[int, int, int] | None:
    """Return ``(payload_offset, payload_size, class_version)`` for ``PArrangeSetup`` if present."""
    search_start, search_end = 0, len(data)
    if header is not None:
        arr = find_arch_section(header, "Arrangement1")
        if arr is not None:
            search_start, search_end = arr.payload_offset, arr.end_offset
    marker = data.find(b"PArrangeSetup\x00", search_start, search_end)
    if marker < 0 or marker + 24 > search_end:
        return None
    version = int(struct.unpack_from(">H", data, marker + 14)[0])
    payload_size = int(struct.unpack_from(">Q", data, marker + 16)[0])
    payload_offset = marker + 24
    if payload_size < 80 or payload_offset + payload_size > search_end:
        return None
    return payload_offset, payload_size, version


def _parse_arrange_setup_format_tail(payload: bytes) -> tuple[str | None, str | None, int | None]:
    """Decode record file type and sample format tag following the 4CC header in ``PArrangeSetup``."""
    if len(payload) < 124 or not all(32 <= b < 127 for b in payload[116:120]):
        return None, None, None
    reader = BinaryReader(payload, 120, len(payload))
    try:
        _ext1 = reader.read_bom_string()
        _ext2 = reader.read_bom_string()
        file_type = reader.read_bom_string()
    except CprCorruptFileError:
        return None, None, None
    tail = payload[reader.pos :].split(b"\x00", 1)[0]
    if not tail or not all(32 <= b < 127 for b in tail):
        return file_type or None, None, None
    fmt = tail.decode("ascii").strip() or None
    bits = _SAMPLE_FORMAT_BITS.get(fmt.lower()) if fmt else None
    return file_type or None, fmt, bits


def _parse_arrange_setup(data: bytes, header: CprHeaderInfo | None) -> dict[str, Any]:
    loc = locate_arrange_setup(data, header)
    if loc is None:
        return {}
    pay_off, pay_size, _ver = loc
    pay = data[pay_off : pay_off + pay_size]
    start_sec = float(struct.unpack_from(">d", pay, 0)[0])
    dur_sec = float(struct.unpack_from(">d", pay, 20)[0])
    fps_code = int(struct.unpack_from(">I", pay, 40)[0])
    sr_f32 = float(struct.unpack_from(">f", pay, 48)[0])
    pan_code = int(struct.unpack_from(">I", pay, 76)[0])
    file_type, sample_fmt, bits = _parse_arrange_setup_format_tail(pay)
    return {
        "project_start_sec": round(start_sec, 6) if math.isfinite(start_sec) else None,
        "project_duration_sec": round(dur_sec, 6) if math.isfinite(dur_sec) else None,
        "frame_rate_code": fps_code,
        "sample_rate": round(sr_f32, 3) if math.isfinite(sr_f32) and sr_f32 >= 1.0 else None,
        "pan_law_code": pan_code,
        "record_file_type": file_type,
        "sample_format": sample_fmt,
        "bit_depth": bits,
    }


def _parse_metadata_attributes(data: bytes, header: CprHeaderInfo | None) -> dict[str, Any]:
    meta_sec = find_arch_section(header, "Metadata") if header is not None else None
    start = meta_sec.payload_offset if meta_sec is not None else 0
    end = meta_sec.end_offset if meta_sec is not None else len(data)
    pattr = data.find(b"\x00\x00\x00\x06PAttr\x00", start, end)
    if pattr < 0:
        return {}
    try:
        rec = parse_record(data, pattr, end)
    except CprCorruptFileError:
        return {}
    items = record_to_dict(rec)
    if not isinstance(items, list):
        return {}
    out: dict[str, Any] = {}
    for entry in items:
        if not isinstance(entry, dict) or not isinstance(entry.get("ID"), str):
            continue
        key = entry["ID"]
        for field_key in ("Float", "Long", "String", "Object"):
            if field_key in entry:
                out[key] = entry[field_key]
                break
    return out


def extract_session_settings(data: bytes, header: CprHeaderInfo | None = None) -> CprSessionSettings:
    """Extract merged project settings from ``PArrangeSetup`` and ``Metadata`` sections."""
    setup = _parse_arrange_setup(data, header)
    meta = _parse_metadata_attributes(data, header)

    sr = setup.get("sample_rate")
    if (
        sr is None
        and isinstance(meta.get("AudioSampleRate"), (int, float))
        and not isinstance(meta.get("AudioSampleRate"), bool)
    ):
        cand = float(meta["AudioSampleRate"])
        if math.isfinite(cand) and cand >= 1.0:
            sr = round(cand, 3)

    meta_bits = meta.get("AudioSampleSize")
    bit_depth: int | None = (
        int(meta_bits)
        if isinstance(meta_bits, int) and not isinstance(meta_bits, bool) and meta_bits > 0
        else setup.get("bit_depth")
    )
    pan_code = setup.get("pan_law_code")
    fps_code = setup.get("frame_rate_code")

    time_sig: tuple[int, int] | None = None
    sig_obj = meta.get("MusicalSignature")
    if (
        isinstance(sig_obj, dict)
        and isinstance(sig_obj.get("Numerator"), int)
        and not isinstance(sig_obj.get("Numerator"), bool)
        and isinstance(sig_obj.get("Denominator"), int)
        and not isinstance(sig_obj.get("Denominator"), bool)
        and sig_obj["Numerator"] > 0
        and sig_obj["Denominator"] > 0
    ):
        time_sig = (int(sig_obj["Numerator"]), int(sig_obj["Denominator"]))

    tempo_bpm: float | None = None
    raw_tempo = meta.get("MusicalTempo")
    if isinstance(raw_tempo, (int, float)) and not isinstance(raw_tempo, bool):
        cand_bpm = float(raw_tempo)
        if math.isfinite(cand_bpm) and cand_bpm > 0.0:
            tempo_bpm = round(cand_bpm, 4)

    author = meta.get("MediaAuthor") if isinstance(meta.get("MediaAuthor"), str) and meta["MediaAuthor"] else None
    proj_name = (
        meta.get("MediaProjectName")
        if isinstance(meta.get("MediaProjectName"), str) and meta["MediaProjectName"]
        else None
    )

    return CprSessionSettings(
        sample_rate=sr,
        bit_depth=bit_depth,
        sample_format=setup.get("sample_format"),
        pan_law_code=pan_code,
        pan_law_label=PAN_LAW_LABELS.get(pan_code) if pan_code is not None else None,
        frame_rate_code=fps_code,
        frame_rate_label=FRAME_RATE_LABELS.get(fps_code) if fps_code is not None else None,
        project_start_sec=setup.get("project_start_sec"),
        project_duration_sec=setup.get("project_duration_sec"),
        time_signature=time_sig,
        tempo_bpm=tempo_bpm,
        record_file_type=setup.get("record_file_type"),
        author=author,
        project_name=proj_name,
    )
