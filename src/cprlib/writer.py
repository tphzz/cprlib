"""Pure-Python offline Cubase/Nuendo ``.cpr`` batch writer (template injection and zero-donor synthesis) (L4)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Any, Literal

from ._core.archive_codec import (
    ArchiveObjectHeader,
    build_archive_class_table,
    iter_archive_class_instances,
    read_arch_bom_str,
    read_arch_obj_or_ref,
    read_archive_object_header,
)
from ._core.automation import (
    AUTO_FLAG_BIPOLAR,
    AUTO_FLAG_DISCRETE,
    AUTO_FLAG_VISIBLE,
    AUTO_PARAM_MUTE,
    AUTO_PARAM_PAN_LR,
    AUTO_PARAM_PRE_GAIN,
    AUTO_PARAM_PRE_LOW_CUT_ON,
    AUTO_PARAM_SEND_LEVEL,
    AUTO_PARAM_SEND_ON,
    AUTO_PARAM_VOLUME,
    CprAutomationLaneSpec,
    DEFAULT_AUTOMATION_LANE_HEIGHT_PX,
    STOCK_VST3_BYPASS_TAGS,
    default_lane_flags_for_target,
    format_slot_subpath,
)
from ._core.codec import REC_SUBTYPE_OBJECT, REC_SUBTYPE_RECORD_ARRAY
from ._core.io import atomic_write_bytes, read_bytes_file
from ._core.models import (
    CprCorruptFileError,
    CprNotFoundError,
    CprRecord,
    CprUnsupportedVersionError,
    CprValidationError,
    CprVolumeCurveBezier,
    CprVolumeCurvePoint,
)
from ._core.units import CPR_TRACK_HEIGHT_DEFAULT_PX, db_to_linear_gain, seconds_to_ticks
from ._parsing.archive import (
    SYSTEM_FOLDER_NAMES,
    ArchiveFolderSpan,
    scan_arrangement_structure,
)
from ._parsing.container import find_arch_section, parse_cpr_container, verify_cpr_container
from ._parsing.mixer import iter_channel_record_blocks
from ._parsing.parser import ParsedCprSession
from ._parsing.records import find_child
from ._patching.automation import (
    demote_later_inline_auto_classes_with_edits,
    patch_automation,
    patch_automation_state,
)
from ._patching.document import replace_section_payload
from ._patching.mixer import patch_devices_channel_links
from ._patching.settings import patch_session_settings, sync_project_paths_if_present
from ._patching.tracks import deselect_all_tracks
from ._patching.window_view import set_window_view
from ._writing.archive import (
    ArchRelocationOp,
    insert_pool_clip_entries,
    locate_mtracklist_child_count_offset,
    locate_track_id_map,
    splice_arrangement_bytes,
)
from ._writing.automation import ResolvedAutomationLane
from ._writing.blueprints import (
    ArchClassContext,
    AudioClipBlueprint,
    AudioEventBlueprint,
    AudioTrackBlueprint,
    build_audio_track_event,
    build_device_track_event,
    build_folder_track_event,
    build_minimal_project_layouts_section,
    build_minimal_window_layouts_section,
    folder_children_start_offset,
    resolve_class_context_before,
)
from ._writing.mixer_blueprints import (
    DeviceTrackBlueprint,
    InsertBlueprint,
    LinkGroupBlueprint,
    MasterChannelBlueprint,
    SendBlueprint,
)
from ._writing.skeleton import create_blank_cpr_bytes

_PCM_SUBFORMAT_GUID: bytes = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_IEEE_FLOAT_SUBFORMAT_GUID: bytes = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_VALID_WAV_BIT_DEPTHS: frozenset[int] = frozenset({8, 16, 24, 32, 64})
_SYSTEM_FOLDER_NAMES_CF: frozenset[str] = frozenset(n.casefold() for n in SYSTEM_FOLDER_NAMES)
_I64_MAX: int = (1 << 63) - 1
_CLIP_KEY_TYPE = tuple[str, str, int, float, int, int]
_MAX_SEND_SLOTS: int = 16
_MAX_INSERT_SLOTS: int = 16


@dataclass(frozen=True)
class OfflineVolumeCurvePoint:
    """Declarative Event Volume Curve breakpoint (accepts ``position_samples`` or ``position_sec`` + ``gain_db``)."""

    position_samples: float | None = None
    position_sec: float | None = None
    gain_db: float = 0.0
    bezier: CprVolumeCurveBezier | None = None


@dataclass(frozen=True)
class OfflineSendSpec:
    """Specification for one channel send slot (``0..15``; auto-assigned when ``slot_index=None``)."""

    destination: str | int
    level_db: float = 0.0
    enabled: bool = True
    pre_fader: bool = False
    pan: float = 0.0
    slot_index: int | None = None


@dataclass(frozen=True)
class OfflineInsertSpec:
    """Specification for one VST3 insert slot (``0..15``; auto-assigned when ``slot_index=None``)."""

    plugin_name: str
    plugin_uid: str
    slot_index: int | None = None
    active: bool = True
    audio_input_count: int = 1
    audio_output_count: int = 1
    input_arrangements: tuple[tuple[int, ...], ...] = ()
    output_arrangements: tuple[tuple[int, ...], ...] = ()
    audio_component: bytes = b""
    edit_controller: bytes = b""
    bypass_tag: int | None = None


@dataclass(frozen=True)
class OfflineAudioEventSpec:
    """Specification for one audio event (or Strip Silence subclip) on an offline track."""

    wav_path: Path | str
    clip_name: str | None = None
    event_name: str | None = None
    start_ticks: float = 0.0
    start_sec: float | None = None
    length_ticks: float | None = None
    length_sec: float | None = None
    offset_ticks: float = 0.0
    offset_sec: float | None = None
    gain_db: float = 0.0
    muted: bool = False
    fade_in_ticks: float = 0.0
    fade_in_ms: float | None = None
    fade_out_ticks: float = 0.0
    fade_out_ms: float | None = None
    frames: int | None = None
    sample_rate: float | None = None
    bit_depth: int | None = None
    channels: int | None = None
    wav_dir: str | None = None
    volume_curve: tuple[OfflineVolumeCurvePoint, ...] = ()


@dataclass(frozen=True)
class OfflineFolderRequest:
    """Request to create a user Folder Track in the target ``.cpr`` session."""

    name: str
    parent_folder: str | None = None
    color_index: int | None = None
    expanded: bool = True
    order: int | None = None
    height_px: int = CPR_TRACK_HEIGHT_DEFAULT_PX


@dataclass(frozen=True)
class OfflineGroupChannelRequest:
    """Request to create a Mono or Stereo Group Channel (``Type=2``) with inserts, sends, and routing."""

    name: str
    channels: int = 2
    folder: str | None = None
    link_to_folder: bool = False
    output_bus: str | int | None = None
    output_bus_enabled: bool = True
    volume_db: float = 0.0
    pre_gain_db: float = 0.0
    phase_invert: bool = False
    pan: float = 0.0
    muted: bool = False
    color_index: int | None = None
    vca_group: str | None = None
    inserts: tuple[OfflineInsertSpec, ...] = ()
    sends: tuple[OfflineSendSpec, ...] = ()
    automation_lanes: tuple[CprAutomationLaneSpec, ...] = ()
    automation_expanded: bool = False
    order: int | None = None
    height_px: int = CPR_TRACK_HEIGHT_DEFAULT_PX


@dataclass(frozen=True)
class OfflineFxChannelRequest:
    """Request to create a Mono or Stereo FX Channel (``Type=6``) with inserts, sends, and routing."""

    name: str
    channels: int = 2
    folder: str | None = None
    output_bus: str | int | None = None
    output_bus_enabled: bool = True
    volume_db: float = 0.0
    pre_gain_db: float = 0.0
    phase_invert: bool = False
    pan: float = 0.0
    muted: bool = False
    color_index: int | None = None
    vca_group: str | None = None
    inserts: tuple[OfflineInsertSpec, ...] = ()
    sends: tuple[OfflineSendSpec, ...] = ()
    automation_lanes: tuple[CprAutomationLaneSpec, ...] = ()
    automation_expanded: bool = False
    order: int | None = None
    height_px: int = CPR_TRACK_HEIGHT_DEFAULT_PX


@dataclass(frozen=True)
class OfflineVcaFaderRequest:
    """Request to create a VCA Fader Track (``Type=19``) with optional nested VCA linking."""

    name: str
    controls_group: str | None = None
    folder: str | None = None
    volume_db: float = 0.0
    muted: bool = False
    color_index: int | None = None
    vca_group: str | None = None
    automation_lanes: tuple[CprAutomationLaneSpec, ...] = ()
    automation_expanded: bool = False
    order: int | None = None
    height_px: int = CPR_TRACK_HEIGHT_DEFAULT_PX


@dataclass(frozen=True)
class OfflineLinkGroupRequest:
    """Request for one ``Devices -> Mixer -> ChannelLink/groups`` entry (zero-donor synthesis)."""

    group_id: str
    name: str
    includes: tuple[str, ...] = ()


@dataclass(frozen=True)
class OfflineMasterChannelSpec:
    """Optional customization for ``Stereo Out`` (zero-donor synthesis)."""

    volume_db: float = 0.0
    pre_gain_db: float = 0.0
    phase_invert: bool = False
    muted: bool = False
    inserts: tuple[OfflineInsertSpec, ...] = ()
    automation_lanes: tuple[CprAutomationLaneSpec, ...] = ()
    automation_expanded: bool = False


@dataclass(frozen=True)
class OfflineAudioTrackRequest:
    """Request to create a Mono or Stereo Audio Track with mixer settings, inserts, sends, and audio events."""

    name: str
    channels: int | None = None
    folder: str | None = None
    output_bus: str | int | None = None
    output_bus_enabled: bool = True
    input_bus_uid: int | None = None
    volume_db: float = 0.0
    pre_gain_db: float = 0.0
    phase_invert: bool = False
    pan: float = 0.0
    muted: bool = False
    color_index: int | None = None
    vca_group: str | None = None
    inserts: tuple[OfflineInsertSpec, ...] = ()
    sends: tuple[OfflineSendSpec, ...] = ()
    events: tuple[OfflineAudioEventSpec, ...] = ()
    automation_lanes: tuple[CprAutomationLaneSpec, ...] = ()
    automation_expanded: bool = False
    order: int | None = None
    height_px: int = CPR_TRACK_HEIGHT_DEFAULT_PX


@dataclass(frozen=True)
class OfflineCprWriteRequest:
    """Batch request for building or mutating a Cubase/Nuendo ``.cpr`` project offline."""

    template_path: Path | str | None = None
    template_bytes: bytes | None = None
    sample_rate: float = 48000.0
    bit_depth: int = 24
    is_float: bool = False
    bpm: float = 120.0
    time_signature: tuple[int, int] = (4, 4)
    pan_law_code: int | None = None
    frame_rate_code: int | None = None
    project_name: str = ""
    project_dir: str = ""
    author: str = ""
    audio_dir: Path | str | None = None
    copy_audio_files: bool = False
    colors: tuple[tuple[str, int], ...] | None = None
    link_groups: tuple[OfflineLinkGroupRequest, ...] = ()
    master_channel: OfflineMasterChannelSpec | None = None
    folders: tuple[OfflineFolderRequest, ...] = ()
    group_channels: tuple[OfflineGroupChannelRequest, ...] = ()
    fx_channels: tuple[OfflineFxChannelRequest, ...] = ()
    vca_faders: tuple[OfflineVcaFaderRequest, ...] = ()
    tracks: tuple[OfflineAudioTrackRequest, ...] = ()
    initial_view: Literal["project", "mixer"] | None = "project"
    deselect_tracks: bool = True
    zoom_left: float | None = None
    zoom_right: float | None = None
    zoom_factor: float | None = None
    folder_insert_position: Literal["end", "before_vca"] = "end"


@dataclass(frozen=True)
class OfflineCprWriteResult:
    """Summary returned by :func:`build_offline_cpr_bytes` and :func:`write_offline_cpr_session`."""

    output_path: Path | None
    byte_size: int
    folders_added: int
    tracks_added: int
    events_added: int
    clips_registered: int
    copied_audio_files: tuple[Path, ...]
    is_zero_donor: bool
    group_channels_added: int = 0
    fx_channels_added: int = 0
    vca_faders_added: int = 0


@dataclass
class _IdAllocator:
    next_runtime_id: int
    next_bus_uid: int
    next_audio_num: int
    next_group_num: int
    next_fx_num: int
    next_vca_num: int
    next_track_id: int
    plugin_instance_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class _FolderNode:
    request: OfflineFolderRequest
    path_key: tuple[str, ...]
    sort_key: tuple[int, int, int]
    children: list[_PlanNode] = field(default_factory=list)


@dataclass
class _PlanNode:
    kind: Literal["folder", "group", "fx", "vca", "audio"]
    item: Any
    sort_key: tuple[int, int, int]


@dataclass
class _WriteState:
    alloc: _IdAllocator
    bus_lookup: dict[str, list[int]]
    pre_bus_uids: dict[int, tuple[int, int]]
    default_out: int
    effective_bpm: float
    pan_law_code: int
    audio_dir_str: str | None
    known_clips: dict[_CLIP_KEY_TYPE, int] = field(default_factory=dict)
    batch_known_clips: dict[_CLIP_KEY_TYPE, int] = field(default_factory=dict)
    batch_insert_pos: int = 0
    pending_clips: list[tuple[str, int]] = field(default_factory=list)
    events_added: int = 0


def _validate_wav_fmt_chunk(fmt_bytes: bytes, path: Path) -> tuple[int, int, int, int]:
    if len(fmt_bytes) < 16:
        raise CprValidationError(f"Truncated WAV fmt chunk in {path}")
    fmt_tag, channels, sample_rate, _br, block_align, bit_depth = struct.unpack_from("<HHIIHH", fmt_bytes, 0)
    if fmt_tag == 0xFFFE:
        if len(fmt_bytes) < 40:
            raise CprValidationError(f"Truncated WAVE_FORMAT_EXTENSIBLE chunk in {path}")
        if fmt_bytes[24:40] not in (_PCM_SUBFORMAT_GUID, _IEEE_FLOAT_SUBFORMAT_GUID):
            raise CprValidationError(f"Unsupported WAVE_FORMAT_EXTENSIBLE SubFormat in {path}")
    elif fmt_tag not in (1, 3):
        raise CprValidationError(f"Unsupported compressed WAV audio format tag {fmt_tag} in {path}")
    if channels <= 0 or sample_rate <= 0 or bit_depth not in _VALID_WAV_BIT_DEPTHS or block_align <= 0:
        raise CprValidationError(f"Invalid WAV format metadata in {path}")
    min_align = channels * (bit_depth // 8)
    if block_align < min_align:
        raise CprValidationError(f"Invalid WAV block_align {block_align} (< {min_align}) in {path}")
    return channels, sample_rate, block_align, bit_depth


def _probe_wav_header(path: Path) -> tuple[int, float, int, int]:
    """Stream-read ``(frames, sample_rate, bit_depth, channels)`` from PCM or IEEE-float WAV/RF64 files."""
    file_size = path.stat().st_size
    if file_size < 44:
        raise CprValidationError(f"Unsupported or truncated WAV file: {path}")
    fmt_meta: tuple[int, int, int, int] | None = None
    data_offset: int | None = None
    raw_data_size: int | None = None
    ds64_data_size: int | None = None
    with path.open("rb") as fh:
        hdr12 = fh.read(12)
        if len(hdr12) < 12 or hdr12[:4] not in (b"RIFF", b"RF64") or hdr12[8:12] != b"WAVE":
            raise CprValidationError(f"Unsupported or corrupt WAV file: {path}")
        is_rf64 = hdr12[:4] == b"RF64"
        pos = 12
        while pos + 8 <= file_size:
            fh.seek(pos)
            chdr = fh.read(8)
            if len(chdr) < 8:
                break
            cid, csize = chdr[:4], struct.unpack_from("<I", chdr, 4)[0]
            cstart = pos + 8
            if cid == b"ds64" and csize >= 24 and cstart + 24 <= file_size:
                ds64_data_size = int(struct.unpack_from("<Q", fh.read(24), 8)[0])
            elif cid == b"fmt ":
                fmt_meta = _validate_wav_fmt_chunk(fh.read(min(csize, 64)), path)
            elif cid == b"data":
                data_offset, raw_data_size = cstart, csize
            if fmt_meta is not None and data_offset is not None and (not is_rf64 or ds64_data_size is not None):
                break
            step = ds64_data_size if (cid == b"data" and csize == 0xFFFFFFFF and ds64_data_size is not None) else csize
            pos = cstart + step + (step & 1)
    if fmt_meta is None or data_offset is None or raw_data_size is None:
        raise CprValidationError(f"Incomplete WAV chunks (missing fmt or data) in {path}")
    data_size = ds64_data_size if (raw_data_size == 0xFFFFFFFF and ds64_data_size is not None) else raw_data_size
    if data_size <= 0 or data_offset + data_size > file_size:
        raise CprValidationError(f"Truncated or empty WAV data chunk ({data_size} bytes) in {path}")
    channels, sample_rate, block_align, bit_depth = fmt_meta
    frames = data_size // block_align
    if frames <= 0:
        raise CprValidationError(f"WAV file contains zero audio frames: {path}")
    return frames, float(sample_rate), bit_depth, channels


def _scan_numbered_id(id_str: str, prefix: str, current_max: int) -> int:
    if id_str == prefix:
        return max(current_max, 1)
    if id_str.startswith(prefix + " "):
        tail = id_str[len(prefix) + 1 :].strip()
        if tail.isdigit():
            return max(current_max, int(tail))
    return current_max


def _format_numbered_id(prefix: str, num: int) -> str:
    return prefix if num <= 1 else f"{prefix} {num}"


_RUNTIME_ID_REC_HDR: bytes = b"\x00\x00\x00\x0aRuntimeID\x00\x00\x01"


def _scan_record_tree_ids(recs: Sequence[CprRecord]) -> tuple[int, int]:
    max_rid = 0
    max_bus = 0
    stack: list[CprRecord] = list(recs)
    while stack:
        rec = stack.pop()
        if isinstance(rec.value, int) and not isinstance(rec.value, bool):
            if rec.name == "RuntimeID" and rec.value > max_rid:
                max_rid = rec.value
            elif rec.name == "Bus UID" and rec.value > max_bus:
                max_bus = rec.value
        elif rec.subtype_code == REC_SUBTYPE_OBJECT and isinstance(rec.value, tuple):
            stack.extend(rec.value)
        elif rec.subtype_code == REC_SUBTYPE_RECORD_ARRAY and isinstance(rec.value, tuple):
            for grp in rec.value:
                if isinstance(grp, tuple):
                    stack.extend(grp)
    return max_rid, max_bus


def _preceding_channel_runtime_id(data: bytes, anchor_off: int) -> int:
    hdr_off = anchor_off - 24
    if hdr_off >= 0 and data[hdr_off : hdr_off + 16] == _RUNTIME_ID_REC_HDR:
        return int(struct.unpack_from(">q", data, hdr_off + 16)[0])
    return 0


def _init_allocator_and_buses(
    base_bytes: bytes,
    session: ParsedCprSession,
    arr: bytes,
) -> tuple[_IdAllocator, dict[str, list[int]], int]:
    max_rid, max_bus, max_audio, max_grp, max_fx, max_vca = 8782, 165, 0, 0, 0, 0
    for off, _name, recs in iter_channel_record_blocks(base_bytes):
        max_rid = max(max_rid, _preceding_channel_runtime_id(base_bytes, off))
        rec_rid, rec_bus = _scan_record_tree_ids(recs)
        max_rid = max(max_rid, rec_rid)
        max_bus = max(max_bus, rec_bus)
        id_rec = find_child(recs, "IDString")
        if id_rec is not None and isinstance(id_rec.value, str):
            max_audio = _scan_numbered_id(id_rec.value, "Audio", max_audio)
            max_grp = _scan_numbered_id(id_rec.value, "GroupChannel", max_grp)
            max_fx = _scan_numbered_id(id_rec.value, "FxChannel", max_fx)
            max_vca = _scan_numbered_id(id_rec.value, "VCAChannel", max_vca)

    default_out = 154
    bus_lookup: dict[str, list[int]] = {}
    for ch in session.channels:
        if ch.bus_uid is not None:
            max_bus = max(max_bus, ch.bus_uid)
            if ch.channel_type in ("output", "group", "fx"):
                uids = bus_lookup.setdefault(ch.name.casefold(), [])
                if ch.bus_uid not in uids:
                    uids.append(ch.bus_uid)
            if ch.channel_type == "output" and ch.name.casefold() == "stereo out":
                default_out = ch.bus_uid
    if default_out not in {c.bus_uid for c in session.channels if c.bus_uid is not None}:
        first_out = next((c.bus_uid for c in session.channels if c.channel_type == "output" and c.bus_uid is not None), None)
        if first_out is not None:
            default_out = first_out

    plugin_counts: dict[str, int] = {}
    for ch in session.channels:
        for ins in ch.inserts:
            if ins.id_string and "-" in ins.id_string:
                head, tail = ins.id_string.rsplit("-", 1)
                if tail.isdigit():
                    key = head.strip().upper()
                    plugin_counts[key] = max(plugin_counts.get(key, 0), int(tail) + 1)

    ct = build_archive_class_table(arr)
    _moff, _mend, entries = locate_track_id_map(arr, ct)
    max_tid = max((tid for tid, _ref in entries), default=0)
    alloc = _IdAllocator(
        max_rid + 200, max_bus + 1, max_audio + 1, max_grp + 1, max_fx + 1, max_vca + 1, max_tid + 1, plugin_counts
    )
    return alloc, bus_lookup, default_out


def _preallocate_bus_uids(
    request: OfflineCprWriteRequest,
    alloc: _IdAllocator,
    bus_lookup: dict[str, list[int]],
) -> dict[int, tuple[int, int]]:
    """Assign Bus UIDs for all new Group and FX channels upfront so forward routing and sends resolve."""
    pre: dict[int, tuple[int, int]] = {}
    all_buses: tuple[OfflineGroupChannelRequest | OfflineFxChannelRequest, ...] = (
        *request.group_channels,
        *request.fx_channels,
    )
    for ch_req in all_buses:
        clean = ch_req.name.strip() if isinstance(ch_req.name, str) else ""
        if not clean:
            raise CprValidationError("Group/FX channel name must be non-empty")
        buid = alloc.next_bus_uid
        rec_uid = alloc.next_bus_uid + 1
        alloc.next_bus_uid += 2
        pre[id(ch_req)] = (buid, rec_uid)
        uids = bus_lookup.setdefault(clean.casefold(), [])
        if buid not in uids:
            uids.append(buid)
    return pre


def _is_vca_device_track(arr: bytes, chdr: ArchiveObjectHeader) -> bool:
    """Return True when *chdr* is an ``MDeviceTrackEvent`` carrying a VCA channel strip (``Type == 19``)."""
    if chdr.class_name != "MDeviceTrackEvent":
        return False
    for _off, _name, recs in iter_channel_record_blocks(arr[chdr.payload_offset : chdr.end_offset]):
        type_rec = find_child(recs, "Type")
        return type_rec is not None and not isinstance(type_rec.value, bool) and type_rec.value == 19
    return False


def _find_first_vca_child_offset(
    arr: bytes,
    ct: dict[int, tuple[str, int]],
    cnt_off: int,
    list_end: int,
) -> int | None:
    """Return the header offset of the first direct-child VCA track inside an ``MTrackList``, or ``None``."""
    count = int(struct.unpack_from(">I", arr, cnt_off)[0])
    cur = cnt_off + 4
    for _ in range(min(count, 4096)):
        chdr = read_archive_object_header(arr, cur, ct, limit=list_end)
        if chdr is None:
            if cur + 8 <= list_end:
                ref_val = int(struct.unpack_from(">Q", arr, cur)[0])
                if 0 <= ref_val < cur:
                    cur += 8
                    continue
            break
        if _is_vca_device_track(arr, chdr):
            return chdr.header_offset
        cur = chdr.end_offset
    return None


def _resolve_container_insertion(
    arr: bytes,
    folder_selector: str | None,
    *,
    insert_position: Literal["end", "before_vca"] = "end",
) -> tuple[int, int, int]:
    """Locate ``(insert_pos, target_container_ref, child_count_offset)`` for root or an existing named folder."""
    ct = build_archive_class_table(arr)
    if folder_selector is None or not folder_selector.strip():
        pa = read_archive_object_header(arr, 0, ct)
        if pa is None:
            raise CprCorruptFileError("Arrangement1 is missing root PArrangement")
        mroot = read_archive_object_header(arr, pa.payload_offset, ct, limit=pa.end_offset)
        if mroot is None:
            raise CprCorruptFileError("Arrangement1 is missing MRoot")
        tl = read_archive_object_header(arr, mroot.payload_offset + 26, ct, limit=mroot.end_offset)
        if tl is None or tl.class_name != "MTrackList":
            raise CprCorruptFileError("Arrangement1 is missing root MTrackList")
        cnt_off = locate_mtracklist_child_count_offset(arr, tl.payload_offset, tl.end_offset)
        return tl.end_offset, tl.payload_offset - 8, cnt_off

    clean = folder_selector.strip()
    _, folders = scan_arrangement_structure(arr, class_table=ct)
    parts = tuple(p.strip().casefold() for p in clean.split("/") if p.strip())
    exact: list[ArchiveFolderSpan] = []
    leaf: list[ArchiveFolderSpan] = []
    for fld in folders:
        if fld.is_system:
            continue
        if tuple(p.casefold() for p in fld.folder_path) == parts:
            exact.append(fld)
        elif len(parts) == 1 and fld.name.casefold() == parts[0]:
            leaf.append(fld)
    if len(exact) > 1:
        raise CprValidationError(f"Ambiguous duplicate folder path {folder_selector!r} ({len(exact)} matches)")
    chosen = exact[0] if exact else (leaf[0] if len(leaf) == 1 else None)
    if chosen is None:
        if len(leaf) > 1:
            raise CprValidationError(f"Ambiguous folder name {folder_selector!r}; pass full slash path (e.g. 'Parent/Child')")
        raise CprNotFoundError(f"Target folder not found: {folder_selector!r}")
    cnt_off = locate_mtracklist_child_count_offset(arr, chosen.abs_list_payload_offset, chosen.abs_list_end_offset)
    insert_pos = chosen.abs_list_end_offset
    if insert_position == "before_vca":
        vca_off = _find_first_vca_child_offset(arr, ct, cnt_off, chosen.abs_list_end_offset)
        if vca_off is not None:
            insert_pos = vca_off
    return insert_pos, chosen.abs_list_payload_offset - 8, cnt_off


def _check_finite_real(val: object, label: str, *, allow_neg: bool = False, strictly_pos: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CprValidationError(f"{label} must be a real number, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise CprValidationError(f"{label} overflows float64: {val!r}") from exc
    if not math.isfinite(fval):
        raise CprValidationError(f"{label} must be finite, got {val!r}")
    if strictly_pos and fval <= 0.0:
        raise CprValidationError(f"{label} must be positive, got {val!r}")
    if not allow_neg and fval < 0.0:
        raise CprValidationError(f"{label} must be non-negative, got {val!r}")
    return fval


def _resolve_wav_format(spec: OfflineAudioEventSpec) -> tuple[int, float, int, int]:
    wpath = Path(spec.wav_path)
    has_all = all(v is not None for v in (spec.frames, spec.sample_rate, spec.bit_depth, spec.channels))
    if has_all:
        raw_frames, raw_sr, raw_bd, raw_ch = spec.frames, spec.sample_rate, spec.bit_depth, spec.channels
    elif wpath.is_file():
        pf, psr, pbd, pch = _probe_wav_header(wpath)
        raw_frames = spec.frames if spec.frames is not None else pf
        raw_sr = spec.sample_rate if spec.sample_rate is not None else psr
        raw_bd = spec.bit_depth if spec.bit_depth is not None else pbd
        raw_ch = spec.channels if spec.channels is not None else pch
    else:
        raise CprValidationError(
            f"WAV file {wpath} does not exist and explicit (frames, sample_rate, bit_depth, channels) were not provided"
        )
    if isinstance(raw_frames, bool) or not isinstance(raw_frames, int) or raw_frames <= 0:
        raise CprValidationError(f"Event frames must be a positive int, got {raw_frames!r}")
    sr = _check_finite_real(raw_sr, "event sample_rate", strictly_pos=True)
    if isinstance(raw_bd, bool) or not isinstance(raw_bd, int) or raw_bd not in _VALID_WAV_BIT_DEPTHS:
        raise CprValidationError(f"Event bit_depth must be in {sorted(_VALID_WAV_BIT_DEPTHS)}, got {raw_bd!r}")
    if isinstance(raw_ch, bool) or not isinstance(raw_ch, int) or not (1 <= raw_ch <= 64):
        raise CprValidationError(f"Event channels must be in 1..64, got {raw_ch!r}")
    return raw_frames, sr, raw_bd, raw_ch


def _resolve_volume_curve_points(
    points: tuple[OfflineVolumeCurvePoint, ...],
    sample_rate: float,
) -> tuple[CprVolumeCurvePoint, ...]:
    resolved: list[CprVolumeCurvePoint] = []
    for pt in points:
        if not isinstance(pt, OfflineVolumeCurvePoint):
            raise CprValidationError(f"Expected OfflineVolumeCurvePoint, got {type(pt).__name__}")
        if pt.position_samples is not None and pt.position_sec is not None:
            raise CprValidationError("Provide at most one of position_samples or position_sec on OfflineVolumeCurvePoint")
        if pt.position_sec is not None:
            pos_samples = _check_finite_real(pt.position_sec, "volume_curve position_sec") * sample_rate
        elif pt.position_samples is not None:
            pos_samples = _check_finite_real(pt.position_samples, "volume_curve position_samples")
        else:
            raise CprValidationError("OfflineVolumeCurvePoint requires either position_samples or position_sec")
        if isinstance(pt.gain_db, bool) or not isinstance(pt.gain_db, (int, float)):
            raise CprValidationError(f"volume_curve gain_db must be a real number, got {pt.gain_db!r}")
        try:
            lin = db_to_linear_gain(float(pt.gain_db))
        except ValueError as exc:
            raise CprValidationError(f"Invalid volume_curve gain_db: {pt.gain_db!r}") from exc
        resolved.append(
            CprVolumeCurvePoint(
                position_samples=pos_samples,
                gain_linear=lin,
                gain_db=None if lin == 0.0 else float(pt.gain_db),
                position_sec=pos_samples / sample_rate,
                bezier=pt.bezier,
            )
        )
    return tuple(resolved)


def _resolve_event_blueprint(
    spec: OfflineAudioEventSpec,
    bpm: float,
    audio_dir_override: str | None,
) -> tuple[AudioEventBlueprint, int]:
    frames, sr, bd, ch = _resolve_wav_format(spec)
    start_ticks = (
        seconds_to_ticks(_check_finite_real(spec.start_sec, "start_sec"), bpm)
        if spec.start_sec is not None
        else _check_finite_real(spec.start_ticks, "start_ticks")
    )
    offset_ticks = (
        seconds_to_ticks(_check_finite_real(spec.offset_sec, "offset_sec"), bpm)
        if spec.offset_sec is not None
        else _check_finite_real(spec.offset_ticks, "offset_ticks")
    )
    if spec.length_sec is not None:
        length_ticks = seconds_to_ticks(_check_finite_real(spec.length_sec, "length_sec", strictly_pos=True), bpm)
    elif spec.length_ticks is not None:
        length_ticks = _check_finite_real(spec.length_ticks, "length_ticks", strictly_pos=True)
    else:
        length_ticks = seconds_to_ticks(float(frames) / sr, bpm)
    fade_in = (
        seconds_to_ticks(_check_finite_real(spec.fade_in_ms, "fade_in_ms") / 1000.0, bpm)
        if spec.fade_in_ms is not None
        else _check_finite_real(spec.fade_in_ticks, "fade_in_ticks")
    )
    fade_out = (
        seconds_to_ticks(_check_finite_real(spec.fade_out_ms, "fade_out_ms") / 1000.0, bpm)
        if spec.fade_out_ms is not None
        else _check_finite_real(spec.fade_out_ticks, "fade_out_ticks")
    )
    wpath = Path(spec.wav_path)
    clip_name = spec.clip_name or wpath.stem
    clip_bp = AudioClipBlueprint(
        clip_name=clip_name,
        wav_filename=wpath.name,
        wav_dir=spec.wav_dir or audio_dir_override or str(wpath.parent),
        frames=frames,
        sample_rate=sr,
        bit_depth=bd,
        channels=ch,
        bpm=bpm,
    )
    ev_bp = AudioEventBlueprint(
        event_name=spec.event_name or clip_name,
        start_ticks=start_ticks,
        length_ticks=length_ticks,
        offset_ticks=offset_ticks,
        gain_db=spec.gain_db,
        muted=spec.muted,
        fade_in_ticks=fade_in,
        fade_out_ticks=fade_out,
        clip=clip_bp,
        volume_curve=_resolve_volume_curve_points(spec.volume_curve, sr),
    )
    return ev_bp, ch


def _resolve_bus_uid(
    target: str | int | None,
    bus_lookup: dict[str, list[int]],
    default_out: int,
    *,
    label: str = "output_bus",
    allow_zero: bool = True,
) -> int:
    if target is None:
        return default_out
    if isinstance(target, bool):
        raise CprValidationError(f"{label} cannot be bool, got {target!r}")
    if isinstance(target, int):
        lo = 0 if allow_zero else 1
        if not (lo <= target <= _I64_MAX):
            raise CprValidationError(f"{label} UID must be in {lo}..{_I64_MAX}, got {target!r}")
        return target
    if not isinstance(target, str) or not target.strip():
        raise CprValidationError(f"{label} must be a bus name or UID, got {target!r}")
    uids = bus_lookup.get(target.strip().casefold(), ())
    if not uids:
        raise CprNotFoundError(f"Bus {target!r} ({label}) not found in session mixer")
    if len(uids) > 1:
        raise CprValidationError(f"Ambiguous bus name {target!r} ({len(uids)} matching UIDs); pass numeric bus UID instead")
    return uids[0]


def _resolve_insert_blueprints(
    specs: Sequence[OfflineInsertSpec],
    plugin_counts: dict[str, int] | None = None,
) -> tuple[InsertBlueprint, ...]:
    if not specs:
        return ()
    counts = plugin_counts if plugin_counts is not None else {}
    used: set[int] = set()
    for sp in specs:
        if sp.slot_index is not None:
            if isinstance(sp.slot_index, bool) or not isinstance(sp.slot_index, int) or not (0 <= sp.slot_index < _MAX_INSERT_SLOTS):
                raise CprValidationError(f"Insert slot_index must be in 0..{_MAX_INSERT_SLOTS - 1}, got {sp.slot_index!r}")
            if sp.slot_index in used:
                raise CprValidationError(f"Duplicate insert slot_index {sp.slot_index}")
            used.add(sp.slot_index)
    out: list[InsertBlueprint] = []
    next_free = 0
    for sp in specs:
        if sp.slot_index is not None:
            idx = sp.slot_index
        else:
            while next_free in used:
                next_free += 1
            if next_free >= _MAX_INSERT_SLOTS:
                raise CprValidationError(f"Channel exceeds maximum {_MAX_INSERT_SLOTS} insert slots")
            idx = next_free
            used.add(idx)
        uid_key = sp.plugin_uid.strip().strip("{}").replace("-", "").upper() if isinstance(sp.plugin_uid, str) else ""
        inst_idx = counts.get(uid_key, 0)
        if uid_key:
            counts[uid_key] = inst_idx + 1
        eff_bypass = sp.bypass_tag if sp.bypass_tag is not None else STOCK_VST3_BYPASS_TAGS.get(uid_key)
        out.append(
            InsertBlueprint(
                slot_index=idx,
                plugin_name=sp.plugin_name,
                plugin_uid=sp.plugin_uid,
                active=sp.active,
                audio_input_count=sp.audio_input_count,
                audio_output_count=sp.audio_output_count,
                input_arrangements=sp.input_arrangements,
                output_arrangements=sp.output_arrangements,
                audio_component=sp.audio_component,
                edit_controller=sp.edit_controller,
                instance_index=inst_idx,
                bypass_tag=eff_bypass,
            )
        )
    return tuple(out)


def _resolve_offline_target_wire(
    spec: CprAutomationLaneSpec,
    track_name: str,
    *,
    is_vca: bool,
    inserts: Sequence[InsertBlueprint],
) -> tuple[str, int]:
    t = spec.target
    if is_vca and t.kind not in ("volume", "mute", "raw"):
        raise CprValidationError(f"Target kind {t.kind!r} is not supported on VCA track {track_name!r}")
    if t.kind == "volume":
        return "", AUTO_PARAM_VOLUME
    if t.kind == "mute":
        return "", AUTO_PARAM_MUTE
    if t.kind == "pan":
        return "Panner", AUTO_PARAM_PAN_LR
    if t.kind == "pre_gain":
        return "InputFilter", AUTO_PARAM_PRE_GAIN
    if t.kind == "pre_low_cut_on":
        return "InputFilter", AUTO_PARAM_PRE_LOW_CUT_ON
    if t.kind == "send_level":
        assert t.slot_index is not None
        return format_slot_subpath("Sends", t.slot_index), AUTO_PARAM_SEND_LEVEL
    if t.kind == "send_on":
        assert t.slot_index is not None
        return format_slot_subpath("Sends", t.slot_index), AUTO_PARAM_SEND_ON
    if t.kind in ("insert_bypass", "insert_param"):
        assert t.slot_index is not None
        ins = next((i for i in inserts if i.slot_index == t.slot_index), None)
        if ins is None:
            raise CprValidationError(f"Track {track_name!r} has no insert configured in slot {t.slot_index}")
        uid = ins.plugin_uid.strip().strip("{}").replace("-", "").upper()
        dpath = f"{format_slot_subpath('Inserts', t.slot_index)}\\{uid}-{ins.instance_index}"
        if t.kind == "insert_bypass":
            if ins.bypass_tag is None:
                raise CprValidationError(
                    f"Insert {ins.plugin_name!r} in slot {t.slot_index} on track {track_name!r} requires bypass_tag for insert_bypass automation"
                )
            if isinstance(ins.bypass_tag, bool) or not (0 <= ins.bypass_tag <= 0xFFFF):
                raise CprValidationError(
                    f"Insert BypassTag must be in 0..65535, got {ins.bypass_tag!r} "
                    "(32-bit VST3 parameter IDs use sequential 16-bit automation tags via CprAutomationTarget.insert_param)"
                )
            return dpath, ins.bypass_tag << 16
        assert t.param_tag is not None
        return dpath, t.param_tag << 16
    if t.kind == "channel_eq_param":
        raise CprValidationError(
            f"channel_eq_param automation on {track_name!r} requires a template track with StripFolder Channel EQ"
        )
    assert t.param_id is not None
    return t.device_path or "", t.param_id


def _resolve_offline_automation(
    specs: Sequence[CprAutomationLaneSpec],
    *,
    track_name: str,
    is_vca: bool,
    inserts: Sequence[InsertBlueprint],
    expanded: bool,
) -> tuple[tuple[ResolvedAutomationLane, ...], bool, bool, bool]:
    if not isinstance(expanded, bool):
        raise CprValidationError(f"automation_expanded must be bool, got {expanded!r}")
    if not specs:
        return (), expanded, False, False
    items: list[tuple[str, int, CprAutomationLaneSpec]] = []
    seen: set[tuple[str, int]] = set()
    dev_read: dict[str, bool] = {}
    dev_write: dict[str, bool] = {}
    for sp in specs:
        if not isinstance(sp, CprAutomationLaneSpec):
            raise CprValidationError(f"automation_lanes entries must be CprAutomationLaneSpec, got {type(sp).__name__}")
        dpath, pid = _resolve_offline_target_wire(sp, track_name, is_vca=is_vca, inserts=inserts)
        if (dpath, pid) in seen:
            raise CprValidationError(f"Duplicate automation target on track {track_name!r}: {sp.target!r}")
        seen.add((dpath, pid))
        if sp.read_enabled is not None:
            if dpath in dev_read and dev_read[dpath] != sp.read_enabled:
                raise CprValidationError(f"Conflicting read_enabled values for sub-device {dpath!r} on {track_name!r}")
            dev_read[dpath] = sp.read_enabled
        if sp.write_enabled is not None:
            if dpath in dev_write and dev_write[dpath] != sp.write_enabled:
                raise CprValidationError(f"Conflicting write_enabled values for sub-device {dpath!r} on {track_name!r}")
            dev_write[dpath] = sp.write_enabled
        items.append((dpath, pid, sp))
    activated_devs: set[str] = {dp for dp, _pid, sp in items if sp.points}
    sub_r: dict[str, bool] = {}
    sub_w: dict[str, bool] = {}
    for dp, _pid, _sp in items:
        if dp == "" or dp in sub_r:
            continue
        sub_r[dp] = dev_read[dp] if dp in dev_read else (dp in activated_devs)
        sub_w[dp] = dev_write.get(dp, False)
    any_read = any(sub_r.values()) or any(dev_read.get(dp, True) for dp in activated_devs) or any(dev_read.values())
    root_r = dev_read[""] if "" in dev_read else any_read
    root_w = dev_write.get("", False)
    sub_r[""] = root_r
    sub_w[""] = root_w
    resolved: list[ResolvedAutomationLane] = []
    for dp, pid, sp in items:
        eff_r, eff_w = sub_r[dp], sub_w[dp]
        def_disc, def_bip = default_lane_flags_for_target(sp.target)
        disc = sp.discrete if sp.discrete is not None else def_disc
        bip = sp.bipolar if sp.bipolar is not None else def_bip
        vis = sp.visible if sp.visible is not None else bool(sp.points)
        height = sp.height_px if sp.height_px is not None else (DEFAULT_AUTOMATION_LANE_HEIGHT_PX if vis else 0)
        flags = (AUTO_FLAG_DISCRETE if disc else 0) | (AUTO_FLAG_BIPOLAR if bip else 0) | (AUTO_FLAG_VISIBLE if vis else 0)
        resolved.append(ResolvedAutomationLane(dp, pid, sp.points, eff_r, eff_w, height, flags))
    return tuple(resolved), expanded, root_r, root_w


def _resolve_send_blueprints(
    specs: Sequence[OfflineSendSpec],
    bus_lookup: dict[str, list[int]],
) -> tuple[SendBlueprint, ...]:
    if not specs:
        return ()
    used: set[int] = set()
    for sp in specs:
        if sp.slot_index is not None:
            if isinstance(sp.slot_index, bool) or not isinstance(sp.slot_index, int) or not (0 <= sp.slot_index < _MAX_SEND_SLOTS):
                raise CprValidationError(f"Send slot_index must be in 0..{_MAX_SEND_SLOTS - 1}, got {sp.slot_index!r}")
            if sp.slot_index in used:
                raise CprValidationError(f"Duplicate send slot_index {sp.slot_index}")
            used.add(sp.slot_index)
    out: list[SendBlueprint] = []
    next_free = 0
    for sp in specs:
        if sp.slot_index is not None:
            idx = sp.slot_index
        else:
            while next_free in used:
                next_free += 1
            if next_free >= _MAX_SEND_SLOTS:
                raise CprValidationError(f"Channel exceeds maximum {_MAX_SEND_SLOTS} send slots")
            idx = next_free
            used.add(idx)
        dest_uid = _resolve_bus_uid(sp.destination, bus_lookup, 0, label="send destination", allow_zero=False)
        out.append(
            SendBlueprint(
                slot_index=idx,
                destination_bus_uid=dest_uid,
                level_db=sp.level_db,
                enabled=sp.enabled,
                pre_fader=sp.pre_fader,
                pan=sp.pan,
            )
        )
    return tuple(out)


def _collect_effective_link_groups(request: OfflineCprWriteRequest) -> tuple[LinkGroupBlueprint, ...]:
    by_id: dict[str, LinkGroupBlueprint] = {}
    for lg in request.link_groups:
        gid = lg.group_id.strip() if isinstance(lg.group_id, str) else ""
        if not gid:
            raise CprValidationError(f"Link group_id must be non-empty, got {lg.group_id!r}")
        if gid in by_id:
            raise CprValidationError(f"Duplicate link group_id {gid!r}")
        by_id[gid] = LinkGroupBlueprint(group_id=gid, name=lg.name, includes=lg.includes)
    for vca in request.vca_faders:
        if vca.controls_group is not None:
            if not isinstance(vca.controls_group, str) or not vca.controls_group.strip():
                raise CprValidationError(f"VCA controls_group must be a non-empty string or None, got {vca.controls_group!r}")
            gid = vca.controls_group.strip()
            if gid not in by_id:
                vname = vca.name.strip() if isinstance(vca.name, str) else ""
                if not vname:
                    raise CprValidationError(f"VCA fader name must be a non-empty string, got {vca.name!r}")
                by_id[gid] = LinkGroupBlueprint(group_id=gid, name=vname)
    return tuple(by_id.values())


def _validate_template_path(template_path: Path | str) -> Path:
    if isinstance(template_path, str):
        if not template_path.strip():
            raise CprValidationError("template_path must be a non-empty file path")
        tpl_path = Path(template_path)
    elif isinstance(template_path, Path):
        if not str(template_path).strip():
            raise CprValidationError("template_path must be a non-empty file path")
        tpl_path = template_path
    else:
        raise CprValidationError(f"template_path must be a Path or str, got {template_path!r}")
    if tpl_path.exists() and tpl_path.is_dir():
        raise CprValidationError(f"template_path points to a directory, not a .cpr file: {tpl_path}")
    return tpl_path


def _load_base_cpr_bytes(request: OfflineCprWriteRequest) -> tuple[bytes, bool]:
    if request.template_bytes is not None and request.template_path is not None:
        raise CprValidationError("Provide at most one of template_path or template_bytes")
    eff_link_groups = _collect_effective_link_groups(request)
    if request.template_bytes is not None or request.template_path is not None:
        if request.colors is not None or request.master_channel is not None:
            raise CprValidationError(
                "colors and master_channel are currently supported only for zero-donor synthesis"
            )
        if request.template_bytes is not None:
            raw = request.template_bytes
        else:
            assert request.template_path is not None
            raw = read_bytes_file(_validate_template_path(request.template_path))
        if request.pan_law_code is not None or request.frame_rate_code is not None:
            raw = patch_session_settings(raw, pan_law_code=request.pan_law_code, frame_rate_code=request.frame_rate_code)
        if eff_link_groups:
            hdr = parse_cpr_container(raw, allow_legacy=False)
            dev_sec = find_arch_section(hdr, "Devices")
            if dev_sec is None:
                raise CprNotFoundError("Base .cpr is missing Devices section for ChannelLink updates")
            dev_idx = next(i for i, s in enumerate(hdr.sections) if s is dev_sec)
            new_dev = patch_devices_channel_links(raw[dev_sec.payload_offset : dev_sec.end_offset], eff_link_groups)
            raw = replace_section_payload(raw, dev_idx, new_dev)
        return raw, False
    master_bp: MasterChannelBlueprint | None = None
    if request.master_channel is not None:
        if not isinstance(request.master_channel, OfflineMasterChannelSpec):
            raise CprValidationError(f"master_channel must be OfflineMasterChannelSpec or None, got {request.master_channel!r}")
        mc = request.master_channel
        master_bp = MasterChannelBlueprint(
            volume_db=mc.volume_db,
            pre_gain_db=mc.pre_gain_db,
            phase_invert=mc.phase_invert,
            muted=mc.muted,
            inserts=_resolve_insert_blueprints(mc.inserts),
        )
    blank = create_blank_cpr_bytes(
        sample_rate=request.sample_rate,
        bit_depth=request.bit_depth,
        is_float=request.is_float,
        bpm=request.bpm,
        time_signature=request.time_signature,
        project_name=request.project_name or "Untitled.cpr",
        project_dir=request.project_dir,
        author=request.author,
        pan_law_code=request.pan_law_code if request.pan_law_code is not None else 6,
        frame_rate_code=request.frame_rate_code if request.frame_rate_code is not None else 5,
        colors=request.colors,
        link_groups=eff_link_groups,
        master_channel=master_bp,
    )
    return blank, True


def _make_sort_key(order: int | None, tier: int, seq_idx: int) -> tuple[int, int, int]:
    if order is not None:
        if isinstance(order, bool) or not isinstance(order, int):
            raise CprValidationError(f"order must be an integer or None, got {order!r}")
        return (0, order, seq_idx)
    return (1, tier, seq_idx)


def _match_new_folder(
    selector: str | None,
    by_path: dict[tuple[str, ...], _FolderNode],
    by_leaf: dict[str, list[_FolderNode]],
) -> _FolderNode | None:
    if selector is None or not selector.strip():
        return None
    parts = tuple(p.strip().casefold() for p in selector.strip().split("/") if p.strip())
    if parts in by_path:
        return by_path[parts]
    if len(parts) == 1:
        hits = by_leaf.get(parts[0], [])
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise CprValidationError(f"Ambiguous folder name {selector!r}; pass full slash path (e.g. 'Parent/Child')")
    return None


def _opt_folder_selector(raw: object, label: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise CprValidationError(f"{label} must be a string or None, got {raw!r}")
    return raw.strip() or None


def _canonical_folder_key(selector: str | None) -> str | None:
    if selector is None:
        return None
    parts = [p.strip().casefold() for p in selector.split("/") if p.strip()]
    return "/".join(parts) if parts else None


def _register_new_folders(
    folders: Sequence[OfflineFolderRequest],
) -> tuple[dict[tuple[str, ...], _FolderNode], dict[str, list[_FolderNode]], dict[str | None, list[_PlanNode]], dict[str | None, str | None]]:
    by_path: dict[tuple[str, ...], _FolderNode] = {}
    by_leaf: dict[str, list[_FolderNode]] = {}
    batches: dict[str | None, list[_PlanNode]] = {}
    batch_selectors: dict[str | None, str | None] = {None: None}
    pending: list[tuple[int, OfflineFolderRequest, str, str | None]] = []
    for idx, fld in enumerate(folders):
        clean = fld.name.strip() if isinstance(fld.name, str) else ""
        if not clean:
            raise CprValidationError("Folder name must be non-empty")
        if "/" in clean:
            raise CprValidationError(f"Folder name {fld.name!r} cannot contain '/' (reserved for hierarchy paths)")
        parent_clean = _opt_folder_selector(fld.parent_folder, f"Folder {clean!r} parent_folder")
        if parent_clean is None and clean.casefold() in _SYSTEM_FOLDER_NAMES_CF:
            raise CprValidationError(f"Top-level folder name {fld.name!r} conflicts with a Cubase system folder")
        pending.append((idx, fld, clean, parent_clean))

    # Resolve new parent folders across passes so child-before-parent declarations work cleanly.
    while pending:
        progressed = False
        remaining: list[tuple[int, OfflineFolderRequest, str, str | None]] = []
        for idx, fld, clean, parent_clean in pending:
            parent_node = _match_new_folder(parent_clean, by_path, by_leaf) if parent_clean is not None else None
            if parent_clean is not None and parent_node is None:
                remaining.append((idx, fld, clean, parent_clean))
                continue
            path_key = (*parent_node.path_key, clean.casefold()) if parent_node else (clean.casefold(),)
            if path_key in by_path:
                raise CprValidationError(f"Duplicate folder path {'/'.join(path_key)!r}")
            fnode = _FolderNode(fld, path_key, _make_sort_key(fld.order, 0, idx))
            by_path[path_key] = fnode
            by_leaf.setdefault(clean.casefold(), []).append(fnode)
            pnode = _PlanNode("folder", fnode, fnode.sort_key)
            if parent_node is not None:
                parent_node.children.append(pnode)
            else:
                batches.setdefault(None, []).append(pnode)
            progressed = True
        if not progressed:
            # Remaining folders target pre-existing template folders.
            for idx, fld, clean, parent_clean in remaining:
                assert parent_clean is not None
                path_key = (*(p.strip().casefold() for p in parent_clean.split("/") if p.strip()), clean.casefold())
                if path_key in by_path:
                    raise CprValidationError(f"Duplicate folder path {'/'.join(path_key)!r}")
                fnode = _FolderNode(fld, path_key, _make_sort_key(fld.order, 0, idx))
                by_path[path_key] = fnode
                by_leaf.setdefault(clean.casefold(), []).append(fnode)
                bkey = _canonical_folder_key(parent_clean)
                batch_selectors.setdefault(bkey, parent_clean)
                batches.setdefault(bkey, []).append(_PlanNode("folder", fnode, fnode.sort_key))
            break
        pending = remaining
    return by_path, by_leaf, batches, batch_selectors


def _split_existing_folder_batch(
    target_sel: str | None,
    nodes: list[_PlanNode],
    insert_pos: Literal["end", "before_vca"],
) -> list[tuple[str | None, list[_PlanNode], Literal["end", "before_vca"]]]:
    if target_sel is None or insert_pos != "before_vca":
        return [(target_sel, nodes, "end")]
    last_non_vca = max((i for i, n in enumerate(nodes) if n.kind != "vca"), default=-1)
    if last_non_vca < 0:
        return [(target_sel, nodes, "end")]
    head, tail = nodes[: last_non_vca + 1], nodes[last_non_vca + 1 :]
    if tail:
        return [(target_sel, head, "before_vca"), (target_sel, tail, "end")]
    return [(target_sel, head, "before_vca")]


def _plan_insertion_batches(
    request: OfflineCprWriteRequest,
) -> list[tuple[str | None, list[_PlanNode], Literal["end", "before_vca"]]]:
    """Build ordered insertion batches grouped by casefolded existing target container (``None`` = root)."""
    by_path, by_leaf, batches, batch_selectors = _register_new_folders(request.folders)
    seq = len(request.folders)
    vca_tier, audio_tier = (4, 3) if request.folder_insert_position == "before_vca" else (3, 4)
    typed_groups: tuple[tuple[Literal["group", "fx", "vca", "audio"], int, Sequence[Any]], ...] = (
        ("group", 1, request.group_channels),
        ("fx", 2, request.fx_channels),
        ("vca", vca_tier, request.vca_faders),
        ("audio", audio_tier, request.tracks),
    )
    for kind, tier, items in typed_groups:
        for item in items:
            if kind == "group" and not isinstance(item.link_to_folder, bool):
                raise CprValidationError(f"Group channel link_to_folder must be bool, got {item.link_to_folder!r}")
            folder_sel = _opt_folder_selector(item.folder, f"{kind} {getattr(item, 'name', '')!r} folder")
            pnode = _PlanNode(kind, item, _make_sort_key(item.order, tier, seq))
            seq += 1
            target_fld = _match_new_folder(folder_sel, by_path, by_leaf)
            if target_fld is not None:
                target_fld.children.append(pnode)
            else:
                if kind == "group" and item.link_to_folder:
                    raise CprValidationError(
                        f"Group channel {item.name!r} with link_to_folder=True must target a newly created folder"
                    )
                bkey = _canonical_folder_key(folder_sel)
                batch_selectors.setdefault(bkey, folder_sel)
                batches.setdefault(bkey, []).append(pnode)

    for fnode in by_path.values():
        fnode.children.sort(key=lambda n: n.sort_key)
    ordered: list[tuple[str | None, list[_PlanNode], Literal["end", "before_vca"]]] = []
    for bkey, nodes in batches.items():
        nodes.sort(key=lambda n: n.sort_key)
        ordered.extend(_split_existing_folder_batch(batch_selectors.get(bkey), nodes, request.folder_insert_position))
    return ordered


def _resolve_track_channels(explicit: int | None, inferred: int | None, track_name: str) -> int:
    if explicit is not None:
        if isinstance(explicit, bool) or explicit not in (1, 2):
            raise CprValidationError(f"Audio track {track_name!r} channels must be 1 or 2, got {explicit!r}")
        return explicit
    return inferred if inferred in (1, 2) else 2


def _encode_device_node(
    kind: Literal["group", "fx", "vca"],
    req: Any,
    cur: int,
    ctx: ArchClassContext,
    state: _WriteState,
) -> tuple[bytes, int, ArchClassContext]:
    alloc = state.alloc
    rid = alloc.next_runtime_id
    alloc.next_runtime_id += 200
    if kind == "vca":
        id_str = _format_numbered_id("VCAChannel", alloc.next_vca_num)
        alloc.next_vca_num += 1
        auto_lanes, auto_exp, auto_rr, auto_rw = _resolve_offline_automation(
            req.automation_lanes, track_name=req.name, is_vca=True, inserts=(), expanded=req.automation_expanded
        )
        bp = DeviceTrackBlueprint(
            kind="vca",
            name=req.name,
            id_string=id_str,
            runtime_id=rid,
            volume_db=req.volume_db,
            muted=req.muted,
            color_index=req.color_index,
            vca_group=req.vca_group,
            vca_controls_group=req.controls_group,
            automation_lanes=auto_lanes,
            automation_expanded=auto_exp,
            automation_root_read=auto_rr,
            automation_root_write=auto_rw,
            height_px=req.height_px,
        )
    else:
        buid, rec_uid = state.pre_bus_uids[id(req)]
        if kind == "group":
            id_str = _format_numbered_id("GroupChannel", alloc.next_group_num)
            alloc.next_group_num += 1
        else:
            id_str = _format_numbered_id("FxChannel", alloc.next_fx_num)
            alloc.next_fx_num += 1
        out_uid = _resolve_bus_uid(req.output_bus, state.bus_lookup, state.default_out)
        if out_uid == buid:
            raise CprValidationError(f"{kind} channel {req.name!r} cannot route output_bus to itself (bus UID {buid})")
        resolved_sends = _resolve_send_blueprints(req.sends, state.bus_lookup)
        for snd in resolved_sends:
            if snd.destination_bus_uid == buid:
                raise CprValidationError(f"{kind} channel {req.name!r} cannot send to itself (bus UID {buid})")
        resolved_ins = _resolve_insert_blueprints(req.inserts, alloc.plugin_instance_counts)
        auto_lanes, auto_exp, auto_rr, auto_rw = _resolve_offline_automation(
            req.automation_lanes, track_name=req.name, is_vca=False, inserts=resolved_ins, expanded=req.automation_expanded
        )
        bp = DeviceTrackBlueprint(
            kind=kind,
            name=req.name,
            id_string=id_str,
            runtime_id=rid,
            bus_uid=buid,
            recorder_bus_uid=rec_uid,
            channels=req.channels,
            volume_db=req.volume_db,
            pre_gain_db=req.pre_gain_db,
            phase_invert=req.phase_invert,
            pan=req.pan,
            muted=req.muted,
            output_bus_uid=out_uid,
            output_bus_enabled=req.output_bus_enabled,
            color_index=req.color_index,
            vca_group=req.vca_group,
            inserts=resolved_ins,
            sends=resolved_sends,
            automation_lanes=auto_lanes,
            automation_expanded=auto_exp,
            automation_root_read=auto_rr,
            automation_root_write=auto_rw,
            height_px=req.height_px,
        )
    return build_device_track_event(bp, cur, ctx, pan_law_code=state.pan_law_code)


def _encode_audio_node(
    trk: OfflineAudioTrackRequest,
    cur: int,
    ctx: ArchClassContext,
    state: _WriteState,
) -> tuple[bytes, int, list[tuple[str, int]], ArchClassContext]:
    if not isinstance(trk.name, str) or not trk.name.strip():
        raise CprValidationError("Audio track name must be non-empty")
    ev_bps: list[AudioEventBlueprint] = []
    inferred_ch: int | None = None
    for ev_spec in trk.events:
        ev_bp, ev_ch = _resolve_event_blueprint(ev_spec, state.effective_bpm, state.audio_dir_str)
        ev_bps.append(ev_bp)
        if inferred_ch is None:
            inferred_ch = ev_ch
    channels = _resolve_track_channels(trk.channels, inferred_ch, trk.name)
    out_uid = _resolve_bus_uid(trk.output_bus, state.bus_lookup, state.default_out)
    alloc = state.alloc
    resolved_ins = _resolve_insert_blueprints(trk.inserts, alloc.plugin_instance_counts)
    auto_lanes, auto_exp, auto_rr, auto_rw = _resolve_offline_automation(
        trk.automation_lanes, track_name=trk.name.strip(), is_vca=False, inserts=resolved_ins, expanded=trk.automation_expanded
    )
    bp = AudioTrackBlueprint(
        name=trk.name.strip(),
        id_string=f"Audio {alloc.next_audio_num:02d}",
        runtime_id=alloc.next_runtime_id,
        bus_uid=alloc.next_bus_uid,
        channels=channels,
        volume_db=trk.volume_db,
        pre_gain_db=trk.pre_gain_db,
        phase_invert=trk.phase_invert,
        pan=trk.pan,
        muted=trk.muted,
        input_bus_uid=trk.input_bus_uid,
        output_bus_uid=out_uid,
        output_bus_enabled=trk.output_bus_enabled,
        color_index=trk.color_index,
        vca_group=trk.vca_group,
        inserts=resolved_ins,
        sends=_resolve_send_blueprints(trk.sends, state.bus_lookup),
        automation_lanes=auto_lanes,
        automation_expanded=auto_exp,
        automation_root_read=auto_rr,
        automation_root_write=auto_rw,
        height_px=trk.height_px,
    )
    alloc.next_audio_num += 1
    alloc.next_runtime_id += 200
    alloc.next_bus_uid += 1
    usable_clips: dict[_CLIP_KEY_TYPE, int] = {
        k: ref for k, ref in state.known_clips.items() if ref < state.batch_insert_pos
    }
    for k, ref in state.batch_known_clips.items():
        if ref < cur:
            usable_clips[k] = min(usable_clips[k], ref) if k in usable_clips else ref
    prev_keys = set(usable_clips.keys())
    trk_bytes, trk_ref, new_clips, next_ctx = build_audio_track_event(
        bp, ev_bps, cur, ctx, known_clip_refs=usable_clips, pan_law_code=state.pan_law_code
    )
    for k, ref in usable_clips.items():
        if k not in prev_keys:
            state.batch_known_clips[k] = min(state.batch_known_clips[k], ref) if k in state.batch_known_clips else ref
    state.events_added += len(ev_bps)
    return trk_bytes, trk_ref, new_clips, next_ctx


def _encode_node_sequence(
    nodes: Sequence[_PlanNode],
    start_offset: int,
    ctx: ArchClassContext,
    state: _WriteState,
    track_map_out: list[tuple[int, int]],
    new_clips_out: list[tuple[str, int]],
) -> tuple[bytes, int | None, ArchClassContext]:
    """Recursively encode an ordered sequence of folder/device/audio nodes in one single pass."""
    blobs: list[bytes] = []
    cur = start_offset
    linked_group_ref: int | None = None
    for node in nodes:
        if node.kind == "folder":
            fnode: _FolderNode = node.item
            clean_name = fnode.request.name.strip()
            orig_ctx = ctx
            child_start = folder_children_start_offset(cur, clean_name, orig_ctx)
            child_bytes, grp_ref, ctx = _encode_node_sequence(
                fnode.children, child_start, orig_ctx, state, track_map_out, new_clips_out
            )
            f_ctx = replace(
                ctx,
                mfolder_class_off=orig_ctx.mfolder_class_off,
                mtracklist_class_off=orig_ctx.mtracklist_class_off,
            )
            fbytes, rel_ref = build_folder_track_event(
                clean_name,
                child_bytes,
                len(fnode.children),
                f_ctx,
                color_index=fnode.request.color_index,
                expanded=fnode.request.expanded,
                group_track_ref=grp_ref,
                height_px=fnode.request.height_px,
            )
            tid = state.alloc.next_track_id
            state.alloc.next_track_id += 1
            track_map_out.append((tid, cur + rel_ref))
            blobs.append(fbytes)
            cur += len(fbytes)
        elif node.kind in ("group", "fx", "vca"):
            tbytes, tref, ctx = _encode_device_node(node.kind, node.item, cur, ctx, state)
            if node.kind == "group" and node.item.link_to_folder:
                if linked_group_ref is not None:
                    raise CprValidationError(f"Multiple group channels set link_to_folder=True in folder {node.item.folder!r}")
                linked_group_ref = tref
            tid = state.alloc.next_track_id
            state.alloc.next_track_id += 1
            track_map_out.append((tid, tref))
            blobs.append(tbytes)
            cur += len(tbytes)
        else:
            tbytes, tref, clips, ctx = _encode_audio_node(node.item, cur, ctx, state)
            tid = state.alloc.next_track_id
            state.alloc.next_track_id += 1
            track_map_out.append((tid, tref))
            new_clips_out.extend(clips)
            blobs.append(tbytes)
            cur += len(tbytes)
    return b"".join(blobs), linked_group_ref, ctx


def _apply_planned_batches(
    arr: bytes,
    batches: Sequence[tuple[str | None, list[_PlanNode], Literal["end", "before_vca"]]],
    state: _WriteState,
) -> bytes:
    for target_folder, nodes, batch_pos in batches:
        if not nodes:
            continue
        insert_pos, target_ref, cnt_off = _resolve_container_insertion(arr, target_folder, insert_position=batch_pos)
        ctx = resolve_class_context_before(arr, insert_pos)
        track_map_entries: list[tuple[int, int]] = []
        batch_clips: list[tuple[str, int]] = []
        state.batch_insert_pos = insert_pos
        state.batch_known_clips.clear()
        payload, _grp, next_ctx = _encode_node_sequence(nodes, insert_pos, ctx, state, track_map_entries, batch_clips)
        delta = len(payload)
        arr = splice_arrangement_bytes(
            arr,
            ArchRelocationOp(
                start=insert_pos,
                end=insert_pos,
                replacement=payload,
                target_container_ref=target_ref,
                child_count_offset=cnt_off,
                child_count_delta=len(nodes),
                extra_track_map_entries=tuple(track_map_entries),
            ),
        )
        intro_auto = [
            (cname, new_off)
            for cname, old_off, new_off in (
                ("MAutomationNode", ctx.mautonode_class_off, next_ctx.mautonode_class_off),
                ("MAutomationTrackEvent", ctx.mautotrack_ev_class_off, next_ctx.mautotrack_ev_class_off),
                ("MAutoListNode", ctx.mautolist_class_off, next_ctx.mautolist_class_off),
                ("MAutomationTrack", ctx.mautotrack_class_off, next_ctx.mautotrack_class_off),
                ("MParamEvent", ctx.mparamevent_class_off, next_ctx.mparamevent_class_off),
                ("MParamEventCurveRationalBezier", ctx.volcurve_bezier_class_off, next_ctx.volcurve_bezier_class_off),
            )
            if old_off is None and new_off is not None
        ]
        demote_edits: list[tuple[int, int]] = []
        if intro_auto:
            arr, demote_edits = demote_later_inline_auto_classes_with_edits(arr, insert_pos + delta, intro_auto)
        state.pending_clips = [(nm, ref + delta if ref >= insert_pos else ref) for nm, ref in state.pending_clips]
        state.pending_clips.extend(batch_clips)
        state.known_clips = {k: (ref + delta if ref >= insert_pos else ref) for k, ref in state.known_clips.items()}
        for k, ref in state.batch_known_clips.items():
            state.known_clips[k] = min(state.known_clips[k], ref) if k in state.known_clips else ref
        for edit_pos, neg_delta in demote_edits:
            state.pending_clips = [
                (nm, ref + neg_delta if ref >= edit_pos else ref) for nm, ref in state.pending_clips
            ]
            state.known_clips = {
                k: (ref + neg_delta if ref >= edit_pos else ref) for k, ref in state.known_clips.items()
            }
        state.batch_known_clips.clear()
    return arr


def _check_audio_basename_collisions(request: OfflineCprWriteRequest) -> None:
    if not request.copy_audio_files and request.audio_dir is None:
        return
    seen: dict[str, Path] = {}
    for trk in request.tracks:
        for ev in trk.events:
            if ev.wav_dir is not None and not request.copy_audio_files:
                continue
            src = Path(ev.wav_path).resolve()
            key = src.name.casefold()
            prev = seen.get(key)
            if prev is not None and prev != src:
                raise CprValidationError(
                    f"Audio filename collision for {src.name!r}: {prev} and {src} cannot both map to one Audio/ directory"
                )
            seen[key] = src


def _extract_visible_lane_rows(
    arr: bytes,
    ct: dict[int, tuple[str, int]],
    rel_s: int,
    rel_e: int,
) -> list[tuple[int, int]]:
    noh = next(iter_archive_class_instances(arr, ct, "MAutomationNode", rel_s, rel_e), None)
    if noh is None:
        return []
    text, after_str = read_arch_bom_str(arr, noh.payload_offset, noh.end_offset)
    if text is None or after_str + 4 > noh.end_offset:
        return []
    cur = after_str + 4
    for _ in range(2):
        _oh, _ref, nxt = read_arch_obj_or_ref(arr, cur, ct, noh.end_offset)
        if nxt == cur:
            return []
        cur = nxt
    if cur + 6 > noh.end_offset:
        return []
    lane_count = int(struct.unpack_from(">H", arr, cur + 4)[0])
    cur += 6
    visible_lanes: list[tuple[int, int]] = []
    for _ in range(min(lane_count, 2048)):
        loh = read_archive_object_header(arr, cur, ct, limit=noh.end_offset)
        if loh is None or loh.class_name != "MAutomationTrackEvent":
            break
        if loh.payload_offset + 26 <= loh.end_offset - 8:
            flags = int(struct.unpack_from(">I", arr, loh.end_offset - 4)[0])
            if flags & AUTO_FLAG_VISIBLE:
                al = read_archive_object_header(arr, loh.payload_offset + 26, ct, limit=loh.end_offset)
                h_px = DEFAULT_AUTOMATION_LANE_HEIGHT_PX
                if al is not None and al.class_name == "MAutoListNode" and al.end_offset + 12 <= loh.end_offset - 8:
                    at_start = al.end_offset + 4
                    _at_oh, _at_ref, after_at = read_arch_obj_or_ref(arr, at_start, ct, loh.end_offset - 8)
                    if after_at > at_start and after_at + 4 <= loh.end_offset - 8:
                        raw_h = int(struct.unpack_from(">I", arr, after_at)[0])
                        if raw_h > 0:
                            h_px = raw_h
                visible_lanes.append((loh.payload_offset - 8, h_px))
        cur = loh.end_offset
    _root_oh, _root_ref, after_root = read_arch_obj_or_ref(arr, cur, ct, noh.end_offset)
    if after_root == cur or after_root + 2 > noh.end_offset:
        return []
    if not struct.unpack_from(">H", arr, after_root)[0]:
        return []
    return visible_lanes


def _collect_visible_layout_rows(arr: bytes) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    ct = build_archive_class_table(arr)
    tracks, folders = scan_arrangement_structure(arr, class_table=ct)
    _moff, _mend, entries = locate_track_id_map(arr, ct)
    ref_to_tid: dict[int, int] = {ref: tid for tid, ref in entries}
    next_tid = max((tid for tid, _ in entries), default=0) + 1
    folders_by_ref = {fld.abs_folder_payload_offset - 8: fld for fld in folders}
    tracks_by_ref = {trk.abs_payload_offset - 8: trk for trk in tracks}
    linked_group_refs = {fld.group_track_ref for fld in folders if fld.group_track_ref is not None}
    rows: list[tuple[int, int]] = []
    extra_tids: list[tuple[int, int]] = []

    def _emit_lanes(pay_off: int, end_off: int) -> None:
        nonlocal next_tid
        for lane_ref, lane_h in _extract_visible_lane_rows(arr, ct, pay_off, end_off):
            tid = ref_to_tid.get(lane_ref)
            if tid is None:
                if next_tid > 0xFFFF:
                    raise CprValidationError("Track-ID map overflow while registering visible automation lanes")
                tid = next_tid
                next_tid += 1
                ref_to_tid[lane_ref] = tid
                extra_tids.append((tid, lane_ref))
            rows.append((tid, lane_h))

    def _walk(tl_hdr: ArchiveObjectHeader) -> None:
        text, after_str = read_arch_bom_str(arr, tl_hdr.payload_offset, tl_hdr.end_offset)
        if text is None or after_str + 18 > tl_hdr.end_offset:
            return
        count = int(struct.unpack_from(">I", arr, after_str + 14)[0])
        cur = after_str + 18
        for _ in range(min(count, 4096)):
            chdr = read_archive_object_header(arr, cur, ct, limit=tl_hdr.end_offset)
            if chdr is None:
                break
            ref = chdr.payload_offset - 8
            if chdr.class_name == "MFolderTrack":
                fld = folders_by_ref.get(ref)
                tid = ref_to_tid.get(ref)
                if tid is not None:
                    fh = (
                        fld.fixed_height_px
                        if (fld is not None and fld.fixed_height_px is not None)
                        else ((fld.height_px if fld is not None else 0) or CPR_TRACK_HEIGHT_DEFAULT_PX)
                    )
                    rows.append((tid, fh))
                if fld is not None and fld.group_track_ref is not None and fld.group_track_ref in tracks_by_ref:
                    grp = tracks_by_ref[fld.group_track_ref]
                    _emit_lanes(grp.abs_payload_offset, grp.abs_end_offset)
                if fld is None or fld.expanded:
                    sub_tl = read_archive_object_header(arr, chdr.payload_offset + 26, ct, limit=chdr.end_offset)
                    if sub_tl is not None and sub_tl.class_name == "MTrackList":
                        _walk(sub_tl)
            elif chdr.class_name in ("MAudioTrackEvent", "MDeviceTrackEvent") and ref not in linked_group_refs:
                trk = tracks_by_ref.get(ref)
                tid = ref_to_tid.get(ref)
                if tid is not None:
                    rows.append((tid, (trk.height_px if trk is not None else 0) or CPR_TRACK_HEIGHT_DEFAULT_PX))
                if trk is not None:
                    _emit_lanes(trk.abs_payload_offset, trk.abs_end_offset)
            cur = chdr.end_offset

    pa = read_archive_object_header(arr, 0, ct)
    mroot = read_archive_object_header(arr, pa.payload_offset, ct, limit=pa.end_offset) if pa else None
    root_tl = read_archive_object_header(arr, mroot.payload_offset + 26, ct, limit=mroot.end_offset) if mroot else None
    if root_tl is not None and root_tl.class_name == "MTrackList":
        _walk(root_tl)
    return rows, extra_tids


def _validate_request_zoom(request: OfflineCprWriteRequest) -> tuple[float | None, float | None, float | None]:
    zl = _check_finite_real(request.zoom_left, "zoom_left", allow_neg=True) if request.zoom_left is not None else None
    zr = _check_finite_real(request.zoom_right, "zoom_right", allow_neg=True) if request.zoom_right is not None else None
    zf = (
        _check_finite_real(request.zoom_factor, "zoom_factor", strictly_pos=True)
        if request.zoom_factor is not None
        else None
    )
    if zl is not None and zr is not None and zr <= zl:
        raise CprValidationError(f"zoom_right ({zr}) must be greater than zoom_left ({zl})")
    return zl, zr, zf


def _sync_zero_donor_layouts(
    out_bytes: bytes,
    zl: float | None,
    zr: float | None,
    zf: float | None,
) -> bytes:
    eff_zl = zl if zl is not None else 0.0
    eff_zr = zr if zr is not None else (eff_zl + 16.0)
    if not math.isfinite(eff_zr) or eff_zr <= eff_zl:
        raise CprValidationError(f"zoom_right ({eff_zr}) must be finite and greater than zoom_left ({eff_zl})")
    eff_zf = zf if zf is not None else 0.006
    hdr = parse_cpr_container(out_bytes, allow_legacy=False)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    if arr_sec is None:
        return out_bytes
    arr = out_bytes[arr_sec.payload_offset : arr_sec.end_offset]
    rows, extra_tids = _collect_visible_layout_rows(arr)
    result = out_bytes
    if extra_tids:
        arr = splice_arrangement_bytes(
            arr, ArchRelocationOp(start=0, end=0, replacement=b"", extra_track_map_entries=tuple(extra_tids))
        )
        result = replace_section_payload(result, hdr.sections.index(arr_sec), arr)
    wl_pl = build_minimal_window_layouts_section(
        vertical_scroll=0, zoom_left=eff_zl, zoom_right=eff_zr, zoom_factor=eff_zf, track_lists=rows
    )
    pl_pl = build_minimal_project_layouts_section(
        vertical_scroll=0, zoom_left=eff_zl, zoom_right=eff_zr, zoom_factor=eff_zf, track_lists=rows
    )
    for sec_name, new_pl in (("WindowLayouts", wl_pl), ("ProjectLayouts", pl_pl)):
        cur_hdr = parse_cpr_container(result, allow_legacy=False)
        sec = find_arch_section(cur_hdr, sec_name)
        if sec is not None:
            result = replace_section_payload(result, cur_hdr.sections.index(sec), new_pl)
    return result


def _finalize_offline_cpr_bytes(
    out_bytes: bytes,
    request: OfflineCprWriteRequest,
    *,
    is_zero_donor: bool,
) -> bytes:
    zl, zr, zf = _validate_request_zoom(request)
    if not is_zero_donor and request.project_dir.strip():
        out_bytes = sync_project_paths_if_present(
            out_bytes, project_dir=request.project_dir, project_name=request.project_name
        )
    if request.master_channel is not None:
        mc = request.master_channel
        if not isinstance(mc.automation_expanded, bool):
            raise CprValidationError(f"master automation_expanded must be bool, got {mc.automation_expanded!r}")
        if mc.automation_lanes:
            out_bytes = patch_automation(
                out_bytes, "Stereo Out", mc.automation_lanes, expanded=mc.automation_expanded, track_index=0
            )
        elif mc.automation_expanded:
            out_bytes = patch_automation_state(out_bytes, "Stereo Out", expanded=True, track_index=0)
    if is_zero_donor:
        out_bytes = _sync_zero_donor_layouts(out_bytes, zl, zr, zf)
    if request.initial_view is not None:
        eff_zl = zl if zl is not None else (0.0 if zr is None else None)
        out_bytes = set_window_view(
            out_bytes,
            view=request.initial_view,
            vertical_scroll=0,
            zoom_left=eff_zl,
            zoom_right=zr,
            zoom_factor=zf,
            deselect_tracks=request.deselect_tracks,
        )
    elif not is_zero_donor and (zl is not None or zr is not None or zf is not None):
        out_bytes = set_window_view(
            out_bytes,
            view=None,
            vertical_scroll=None,
            zoom_left=zl,
            zoom_right=zr,
            zoom_factor=zf,
            deselect_tracks=request.deselect_tracks,
        )
    elif request.deselect_tracks:
        out_bytes = deselect_all_tracks(out_bytes)
    post_check = verify_cpr_container(out_bytes, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Generated .cpr failed post-write validation: {'; '.join(post_check.errors)}")
    return out_bytes


def build_offline_cpr_bytes(request: OfflineCprWriteRequest) -> tuple[bytes, OfflineCprWriteResult]:
    """Build a complete Cubase/Nuendo ``.cpr`` byte buffer offline without touching disk."""
    if not isinstance(request.deselect_tracks, bool):
        raise CprValidationError(f"deselect_tracks must be bool, got {request.deselect_tracks!r}")
    if request.initial_view is not None and request.initial_view not in ("project", "mixer"):
        raise CprValidationError(f"initial_view must be 'project', 'mixer', or None, got {request.initial_view!r}")
    if request.folder_insert_position not in ("end", "before_vca"):
        raise CprValidationError(
            f"folder_insert_position must be 'end' or 'before_vca', got {request.folder_insert_position!r}"
        )
    _check_audio_basename_collisions(request)
    base_bytes, is_zero_donor = _load_base_cpr_bytes(request)
    header = parse_cpr_container(base_bytes, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError("Offline .cpr writing requires a 64-bit RIF2 Cubase 12+ project")
    pre_check = verify_cpr_container(base_bytes, allow_legacy=False)
    if not pre_check.ok:
        raise CprCorruptFileError(f"Base .cpr container is invalid: {'; '.join(pre_check.errors)}")
    arr_sec = find_arch_section(header, "Arrangement1")
    if arr_sec is None:
        raise CprNotFoundError("Base .cpr is missing Arrangement1 section")
    arr_idx = next(i for i, s in enumerate(header.sections) if s is arr_sec)

    session = ParsedCprSession.from_bytes(base_bytes)
    effective_bpm = (
        float(session.info.bpm)
        if session.info.bpm is not None
        else _check_finite_real(request.bpm, "bpm", strictly_pos=True)
    )
    eff_pan_law = (
        request.pan_law_code
        if request.pan_law_code is not None
        else (session.settings.pan_law_code if session.settings.pan_law_code is not None else 6)
    )
    arr = base_bytes[arr_sec.payload_offset : arr_sec.end_offset]
    alloc, bus_lookup, default_out = _init_allocator_and_buses(base_bytes, session, arr)
    pre_bus_uids = _preallocate_bus_uids(request, alloc, bus_lookup)
    batches = _plan_insertion_batches(request)
    state = _WriteState(
        alloc=alloc,
        bus_lookup=bus_lookup,
        pre_bus_uids=pre_bus_uids,
        default_out=default_out,
        effective_bpm=effective_bpm,
        pan_law_code=eff_pan_law,
        audio_dir_str=str(request.audio_dir) if request.audio_dir is not None else None,
    )
    arr = _apply_planned_batches(arr, batches, state)
    arr = insert_pool_clip_entries(arr, state.pending_clips)

    out_bytes = _finalize_offline_cpr_bytes(
        replace_section_payload(base_bytes, arr_idx, arr), request, is_zero_donor=is_zero_donor
    )
    result = OfflineCprWriteResult(
        output_path=None,
        byte_size=len(out_bytes),
        folders_added=len(request.folders),
        tracks_added=len(request.tracks),
        events_added=state.events_added,
        clips_registered=len(state.pending_clips),
        copied_audio_files=(),
        is_zero_donor=is_zero_donor,
        group_channels_added=len(request.group_channels),
        fx_channels_added=len(request.fx_channels),
        vca_faders_added=len(request.vca_faders),
    )
    return out_bytes, result


def _atomic_stream_copy(src: Path, dest: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "wb") as dst_fh, src.open("rb") as src_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        os.replace(tmp_name, dest)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _copy_requested_audio_files(request: OfflineCprWriteRequest, target_audio_dir: Path) -> tuple[Path, ...]:
    planned: dict[Path, Path] = {}
    for trk in request.tracks:
        for ev in trk.events:
            src = Path(ev.wav_path)
            if not src.is_file():
                continue
            resolved_src = src.resolve()
            dest = target_audio_dir / src.name
            prev_src = planned.get(dest)
            if prev_src is not None:
                if prev_src != resolved_src:
                    raise CprValidationError(
                        f"Audio filename collision for {src.name!r}: {prev_src} and {resolved_src}"
                    )
                continue
            planned[dest] = resolved_src
    if not planned:
        return ()
    target_audio_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for dest, src in planned.items():
        if src != dest.resolve():
            _atomic_stream_copy(src, dest)
        copied.append(dest)
    return tuple(copied)


def write_offline_cpr_session(
    request: OfflineCprWriteRequest,
    output_path: Path | str,
    *,
    overwrite_source: bool = False,
) -> OfflineCprWriteResult:
    """Atomically write an offline Cubase/Nuendo ``.cpr`` project (and optionally copy audio files)."""
    if not isinstance(overwrite_source, bool):
        raise CprValidationError(f"overwrite_source must be bool, got {overwrite_source!r}")
    logical_out = Path(os.path.abspath(output_path))
    out_path = Path(output_path).resolve()
    if request.template_path is not None and not overwrite_source:
        tpl_path = _validate_template_path(request.template_path)
        if tpl_path.resolve(strict=False) == out_path:
            raise CprValidationError(
                f"Refusing to overwrite template_path in place ({out_path}); pass overwrite_source=True to allow"
            )
    target_audio_dir = (
        Path(os.path.abspath(request.audio_dir)) if request.audio_dir is not None else (logical_out.parent / "Audio")
    )
    eff_req = replace(
        request,
        project_name=request.project_name or logical_out.name,
        project_dir=request.project_dir or str(logical_out.parent),
        audio_dir=target_audio_dir if (request.copy_audio_files or request.audio_dir is not None) else None,
    )
    raw, res = build_offline_cpr_bytes(eff_req)
    copied = _copy_requested_audio_files(request, target_audio_dir) if request.copy_audio_files else ()
    atomic_write_bytes(out_path, raw)
    return replace(res, output_path=out_path, copied_audio_files=copied)
