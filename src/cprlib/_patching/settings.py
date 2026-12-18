"""Validated project-settings patcher for Cubase/Nuendo 12+ ``.cpr`` files (L3)."""

from __future__ import annotations

import math
import re
import struct

from .._core.archive_codec import build_archive_class_table, iter_archive_class_instances, read_arch_bom_str
from .._core.codec import (
    BinaryReader,
    REC_SUBTYPE_INSTANCE,
    REC_SUBTYPE_INSTANCE_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_FLOAT64,
    REC_TYPE_INT64,
)
from .._core.format_tables import PAN_LAW_AUDIO_COMPONENT_MAP
from .._core.models import (
    CprCorruptFileError,
    CprHeaderInfo,
    CprNotFoundError,
    CprRecord,
    CprUnsupportedVersionError,
    CprValidationError,
)
from .._core.units import CPR_PPQ
from .._parsing.container import find_arch_section, parse_cpr_container, verify_cpr_container
from .._parsing.mixer import iter_channel_record_blocks
from .._parsing.records import child_object, find_child, parse_record
from .._parsing.settings import locate_arrange_setup
from .._writing.archive import ArchRelocationOp, collect_archive_objects, splice_arrangement_bytes
from .._writing.blueprints import build_fnpath_payload, normalize_project_paths
from .._writing.records import serialize_record
from .document import replace_section_payload

_BIT_DEPTH_FORMATS: dict[int, bytes] = {16: b"int16", 24: b"int24", 32: b"int32"}
_VERIFIED_ARRANGE_SETUP_VERSION: int = 9
_U32_MAX: int = 0xFFFFFFFF
_DEVICE_EVENT_HDR: bytes = b"\xff\xff\xff\xff\x00\x00\x00\x12MDeviceTrackEvent\x00"
_MARKER_EVENT_HDR: bytes = b"\xff\xff\xff\xff\x00\x00\x00\x12MMarkerTrackEvent\x00"


def _pack_positive_f32(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise CprValidationError(f"{label} must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise CprValidationError(f"{label} must be finite and positive, got {value!r}")
    try:
        packed = struct.pack(">f", fval)
    except OverflowError as exc:
        raise CprValidationError(f"{label} overflows float32 range: {value!r}") from exc
    unpacked = float(struct.unpack(">f", packed)[0])
    if not math.isfinite(unpacked) or unpacked <= 0.0:
        raise CprValidationError(f"{label} underflows/overflows float32 range: {value!r}")
    return unpacked


def _validate_settings_args(
    *,
    sample_rate: float | None,
    bit_depth: int | None,
    pan_law_code: int | None,
    frame_rate_code: int | None,
    project_start_sec: float | None,
    tempo_bpm: float | None,
) -> None:
    if sample_rate is not None:
        _pack_positive_f32(sample_rate, "sample_rate")
    if bit_depth is not None:
        if not isinstance(bit_depth, int) or isinstance(bit_depth, bool) or bit_depth not in _BIT_DEPTH_FORMATS:
            raise CprValidationError(f"bit_depth must be one of {sorted(_BIT_DEPTH_FORMATS)}, got {bit_depth!r}")
    if pan_law_code is not None:
        if (
            not isinstance(pan_law_code, int)
            or isinstance(pan_law_code, bool)
            or pan_law_code not in PAN_LAW_AUDIO_COMPONENT_MAP
        ):
            raise CprValidationError(
                f"pan_law_code must be one of {sorted(PAN_LAW_AUDIO_COMPONENT_MAP)}, got {pan_law_code!r}"
            )
    if frame_rate_code is not None:
        if (
            not isinstance(frame_rate_code, int)
            or isinstance(frame_rate_code, bool)
            or not (0 <= frame_rate_code <= _U32_MAX)
        ):
            raise CprValidationError(f"frame_rate_code must be an integer in 0..{_U32_MAX}, got {frame_rate_code!r}")
    if project_start_sec is not None:
        if (
            not isinstance(project_start_sec, (int, float))
            or isinstance(project_start_sec, bool)
            or not math.isfinite(float(project_start_sec))
            or float(project_start_sec) < 0.0
        ):
            raise CprValidationError(f"project_start_sec must be finite and >= 0, got {project_start_sec!r}")
    if tempo_bpm is not None:
        bpm = _pack_positive_f32(tempo_bpm, "tempo_bpm")
        _pack_positive_f32(60.0 / bpm, "tempo seconds-per-beat")


def _patch_bit_depth_tag(buf: bytearray, pay_off: int, pay_size: int, bit_depth: int) -> None:
    if pay_size < 125 or buf[pay_off + 116 : pay_off + 120] != b"WAVE":
        raise CprValidationError("Cannot patch bit_depth: PArrangeSetup record format is not WAVE")
    reader = BinaryReader(bytes(buf[pay_off : pay_off + pay_size]), 120, pay_size)
    for _ in range(3):
        reader.read_bom_string()
    tag_off = pay_off + reader.pos
    rem = bytes(buf[tag_off : pay_off + pay_size])
    nul_pos = rem.find(b"\x00")
    if nul_pos != 5:
        raise CprValidationError(
            f"Cannot patch bit_depth in-place: unsupported existing format tag length ({nul_pos} bytes)"
        )
    buf[tag_off : tag_off + 5] = _BIT_DEPTH_FORMATS[bit_depth]


def _patch_arrange_setup_bytes(
    buf: bytearray,
    *,
    pay_off: int,
    pay_size: int,
    sample_rate: float | None,
    bit_depth: int | None,
    pan_law_code: int | None,
    frame_rate_code: int | None,
    project_start_sec: float | None,
) -> float:
    """Mutate ``PArrangeSetup`` fields in-place and return ``project_duration_sec``."""
    if project_start_sec is not None:
        struct.pack_into(">d", buf, pay_off + 0, float(project_start_sec))
    if frame_rate_code is not None:
        struct.pack_into(">I", buf, pay_off + 40, int(frame_rate_code))
    if sample_rate is not None:
        struct.pack_into(">f", buf, pay_off + 48, float(sample_rate))
    if pan_law_code is not None:
        struct.pack_into(">I", buf, pay_off + 76, int(pan_law_code))
    if bit_depth is not None:
        _patch_bit_depth_tag(buf, pay_off, pay_size, bit_depth)
    return float(struct.unpack_from(">d", buf, pay_off + 20)[0])


def _patch_tempo_events(buf: bytearray, header: CprHeaderInfo, tempo_bpm: float, duration_sec: float) -> None:
    arr = find_arch_section(header, "Arrangement1")
    if arr is None:
        raise CprCorruptFileError("Cannot patch tempo_bpm: Arrangement1 ARCH section not found")
    slice_bytes = bytes(buf[arr.payload_offset : arr.end_offset])
    class_table = build_archive_class_table(slice_bytes)
    tempo_objs = list(iter_archive_class_instances(slice_bytes, class_table, "MTempoTrackEvent"))
    if not tempo_objs:
        raise CprCorruptFileError("Cannot patch tempo_bpm: no framed MTempoTrackEvent found in Arrangement1")
    if len(tempo_objs) > 1:
        raise CprValidationError("Cannot patch fixed tempo_bpm on a multi-event tempo map")
    oh = tempo_objs[0]
    if oh.payload_offset + 4 > oh.end_offset:
        raise CprCorruptFileError("Truncated MTempoTrackEvent payload in Arrangement1")
    entry_count = int(struct.unpack_from(">I", slice_bytes, oh.payload_offset)[0])
    if entry_count == 0:
        raise CprCorruptFileError("Cannot patch tempo_bpm: MTempoTrackEvent contains zero tempo entries")
    if entry_count > 1:
        raise CprValidationError("Cannot patch fixed tempo_bpm on a multi-event tempo map")
    if oh.payload_offset + 26 > oh.end_offset:
        raise CprCorruptFileError("Truncated MTempoTrackEvent entry payload in Arrangement1")

    bpm_f32 = _pack_positive_f32(tempo_bpm, "tempo_bpm")
    spb_f32 = _pack_positive_f32(60.0 / bpm_f32, "tempo seconds-per-beat")
    abs_payload = arr.payload_offset + oh.payload_offset
    spb_off = abs_payload + 4
    cur_spb = float(struct.unpack_from(">f", buf, spb_off)[0])
    if not math.isfinite(cur_spb) or cur_spb <= 0.0:
        raise CprCorruptFileError(f"Unexpected existing tempo SPB value {cur_spb!r} at offset {spb_off}")
    struct.pack_into(">f", buf, spb_off, spb_f32)
    if oh.payload_offset + 30 <= oh.end_offset:
        struct.pack_into(">f", buf, abs_payload + 26, bpm_f32)

    if math.isfinite(duration_sec) and duration_sec > 0.0:
        end_ticks = round(duration_sec * CPR_PPQ / spb_f32, 3)
        for hdr in (_DEVICE_EVENT_HDR, _MARKER_EVENT_HDR):
            for m in re.finditer(re.escape(hdr), slice_bytes):
                tick_off = arr.payload_offset + m.start() + 8 + 38
                if tick_off + 8 <= arr.end_offset:
                    cur_ticks = float(struct.unpack_from(">d", buf, tick_off)[0])
                    if math.isfinite(cur_ticks) and cur_ticks >= 0.0:
                        struct.pack_into(">d", buf, tick_off, end_ticks)


def _patch_devices_pan_law(buf: bytearray, header: CprHeaderInfo, pan_law_code: int) -> None:
    ac_code = PAN_LAW_AUDIO_COMPONENT_MAP[pan_law_code]
    for sec_name in ("Devices", "Arrangement1"):
        sec = find_arch_section(header, sec_name)
        if sec is None:
            continue
        sec_bytes = bytes(buf[sec.payload_offset : sec.end_offset])
        for _ch_off, _name, recs in iter_channel_record_blocks(sec_bytes):
            panner_kids = child_object(find_child(recs, "Panner"))
            if panner_kids is None:
                continue
            ac_rec = find_child(panner_kids, "audioComponent")
            if ac_rec is None or not isinstance(ac_rec.value, bytes) or len(ac_rec.value) != 20:
                continue
            blob_start = sec.payload_offset + ac_rec.end_offset - len(ac_rec.value)
            struct.pack_into("<I", buf, blob_start + 8, ac_code)


def _update_metadata_attr(item: CprRecord, updates: dict[str, tuple[int, int | float]]) -> CprRecord:
    if item.subtype_code != REC_SUBTYPE_INSTANCE or not isinstance(item.value, tuple):
        return item
    attr_id = next((c.value for c in item.value if c.name == "ID" and isinstance(c.value, str)), None)
    if attr_id not in updates:
        return item
    target_type, new_val = updates[attr_id]
    new_children = tuple(
        CprRecord(c.name, c.type_code, new_val, c.subtype_code, string_encoding=c.string_encoding)
        if c.type_code == target_type and c.name in ("Float", "Long")
        else c
        for c in item.value
    )
    return CprRecord(
        name=item.name,
        type_code=item.type_code,
        value=new_children,
        subtype_code=item.subtype_code,
        class_name=item.class_name,
        class_flags=item.class_flags,
        uid=item.uid,
    )


def _patch_metadata_section(
    data: bytes,
    *,
    sample_rate: float | None,
    bit_depth: int | None,
    tempo_bpm: float | None,
) -> bytes:
    updates: dict[str, tuple[int, int | float]] = {}
    if sample_rate is not None:
        updates["AudioSampleRate"] = (REC_TYPE_FLOAT64, float(sample_rate))
    if bit_depth is not None:
        updates["AudioSampleSize"] = (REC_TYPE_INT64, int(bit_depth))
    if tempo_bpm is not None:
        updates["MusicalTempo"] = (REC_TYPE_FLOAT64, float(tempo_bpm))
    if not updates:
        return data

    header = parse_cpr_container(data, allow_legacy=False)
    meta_sec = find_arch_section(header, "Metadata")
    if meta_sec is None:
        return data
    meta_idx = header.sections.index(meta_sec)
    payload = data[meta_sec.payload_offset : meta_sec.end_offset]
    marker = payload.find(b"StMedia::PAttributes\x00")
    if marker < 0 or marker + 31 > len(payload):
        raise CprCorruptFileError("Metadata ARCH section is missing valid StMedia::PAttributes header")
    old_body_size = int(struct.unpack_from(">Q", payload, marker + 23)[0])
    body_start = marker + 31
    body_end = body_start + old_body_size
    if body_end > len(payload):
        raise CprCorruptFileError("Truncated StMedia::PAttributes body inside Metadata ARCH section")
    pattr = payload.find(b"\x00\x00\x00\x06PAttr\x00", body_start, body_end)
    if pattr < 0:
        raise CprCorruptFileError("Metadata StMedia::PAttributes body is missing PAttr record")
    rec = parse_record(payload, pattr, body_end)
    if (
        rec.type_code != REC_TYPE_CONTAINER
        or rec.subtype_code != REC_SUBTYPE_INSTANCE_ARRAY
        or not isinstance(rec.value, tuple)
    ):
        raise CprCorruptFileError("Metadata PAttr record is not a valid instance array")
    new_items = tuple(
        _update_metadata_attr(item, updates) if isinstance(item, CprRecord) else None for item in rec.value
    )
    new_rec = CprRecord(rec.name, rec.type_code, new_items, rec.subtype_code)
    new_body = payload[body_start:pattr] + serialize_record(new_rec) + payload[rec.end_offset : body_end]
    new_payload = payload[: marker + 23] + struct.pack(">Q", len(new_body)) + new_body + payload[body_end:]
    return replace_section_payload(data, meta_idx, new_payload)


def patch_session_settings(
    data: bytes,
    *,
    sample_rate: float | None = None,
    bit_depth: int | None = None,
    pan_law_code: int | None = None,
    frame_rate_code: int | None = None,
    project_start_sec: float | None = None,
    tempo_bpm: float | None = None,
) -> bytes:
    """Patch project settings across ``PArrangeSetup``, ``Devices``, and ``Metadata``, then verify framing."""
    _validate_settings_args(
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        pan_law_code=pan_law_code,
        frame_rate_code=frame_rate_code,
        project_start_sec=project_start_sec,
        tempo_bpm=tempo_bpm,
    )
    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError("patch_session_settings requires a 64-bit RIF2 Cubase 12+ project")
    pre_check = verify_cpr_container(data, allow_legacy=False)
    if not pre_check.ok:
        raise CprCorruptFileError(f"Source .cpr failed container verification: {'; '.join(pre_check.errors)}")
    loc = locate_arrange_setup(data, header)
    if loc is None:
        raise CprCorruptFileError("Cannot patch session settings: PArrangeSetup block not found")
    pay_off, pay_size, ver = loc
    if ver != _VERIFIED_ARRANGE_SETUP_VERSION:
        raise CprUnsupportedVersionError(
            f"Unsupported PArrangeSetup class version {ver}; expected {_VERIFIED_ARRANGE_SETUP_VERSION}"
        )

    buf = bytearray(data)
    duration_sec = _patch_arrange_setup_bytes(
        buf,
        pay_off=pay_off,
        pay_size=pay_size,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        pan_law_code=pan_law_code,
        frame_rate_code=frame_rate_code,
        project_start_sec=project_start_sec,
    )
    if pan_law_code is not None:
        _patch_devices_pan_law(buf, header, pan_law_code)
    if tempo_bpm is not None:
        _patch_tempo_events(buf, header, tempo_bpm, duration_sec)

    patched = _patch_metadata_section(
        bytes(buf),
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        tempo_bpm=tempo_bpm,
    )
    check = verify_cpr_container(patched, allow_legacy=False)
    if not check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(check.errors)}")
    return patched


def _patch_project_paths_impl(data: bytes, *, project_dir: str, project_name: str, strict: bool) -> bytes:
    if not isinstance(project_dir, str) or not project_dir.strip():
        raise CprValidationError(f"project_dir must be a non-empty string, got {project_dir!r}")
    if not isinstance(project_name, str):
        raise CprValidationError(f"project_name must be a string, got {project_name!r}")
    header = parse_cpr_container(data, allow_legacy=not strict)
    if not header.is_64bit:
        if strict:
            raise CprUnsupportedVersionError("patch_project_paths requires a 64-bit RIF2 Cubase 12+ project")
        return data
    arr_sec = find_arch_section(header, "Arrangement1")
    if arr_sec is None:
        if strict:
            raise CprNotFoundError("Cannot patch project paths: Arrangement1 ARCH section not found")
        return data
    arr_idx = header.sections.index(arr_sec)
    arr = data[arr_sec.payload_offset : arr_sec.end_offset]
    _ct, objs = collect_archive_objects(arr)
    ppool = next((sp for sp in objs.values() if sp.class_name == "PPool"), None)
    if ppool is None:
        if strict:
            raise CprNotFoundError("Cannot patch project paths: Arrangement1 is missing PPool")
        return data
    dir_fn = next((sp for sp in objs.values() if sp.class_name == "FNPath" and sp.end_offset == ppool.header_offset), None)
    cpr_fn = next(
        (
            sp
            for sp in objs.values()
            if sp.class_name == "FNPath"
            and ppool.payload_offset <= sp.header_offset < ppool.end_offset
            and b"NDPR" in arr[sp.payload_offset : sp.end_offset]
        ),
        None,
    )
    if dir_fn is None and cpr_fn is None:
        if strict:
            raise CprNotFoundError("Cannot patch project paths: no project FNPath objects found around PPool")
        return data
    eff_name = project_name.strip()
    if not eff_name and cpr_fn is not None:
        existing_name, _ = read_arch_bom_str(arr, cpr_fn.payload_offset, cpr_fn.end_offset)
        eff_name = existing_name or ""
    cpr_name, folder_name, parent_sep, proj_sep = normalize_project_paths(eff_name, project_dir)
    changed = False
    if cpr_fn is not None:
        new_cpr = build_fnpath_payload(cpr_name, proj_sep, kind="cpr")
        if arr[cpr_fn.payload_offset : cpr_fn.end_offset] != new_cpr:
            arr = splice_arrangement_bytes(
                arr, ArchRelocationOp(cpr_fn.payload_offset, cpr_fn.end_offset, new_cpr, target_container_ref=cpr_fn.obj_ref)
            )
            changed = True
    if dir_fn is not None:
        new_dir = build_fnpath_payload(folder_name, parent_sep, kind="dir")
        if arr[dir_fn.payload_offset : dir_fn.end_offset] != new_dir:
            arr = splice_arrangement_bytes(
                arr, ArchRelocationOp(dir_fn.payload_offset, dir_fn.end_offset, new_dir, target_container_ref=dir_fn.obj_ref)
            )
            changed = True
    if not changed:
        return data
    patched = replace_section_payload(data, arr_idx, arr)
    check = verify_cpr_container(patched, allow_legacy=False)
    if not check.ok:
        raise CprCorruptFileError(f"Patched .cpr failed container verification: {'; '.join(check.errors)}")
    return patched


def patch_project_paths(data: bytes, *, project_dir: str, project_name: str = "") -> bytes:
    """Update the ``Arrangement1`` project-folder and ``PPool`` ``.cpr`` ``FNPath`` records to match *project_dir*."""
    return _patch_project_paths_impl(data, project_dir=project_dir, project_name=project_name, strict=True)


def sync_project_paths_if_present(data: bytes, *, project_dir: str, project_name: str = "") -> bytes:
    """Update project ``FNPath`` records when ``PPool`` is present; no-op cleanly on minimal synthetic files."""
    return _patch_project_paths_impl(data, project_dir=project_dir, project_name=project_name, strict=False)
