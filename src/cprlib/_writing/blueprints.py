"""Pure-Python zero-donor binary section, mixer, track, clip, and event blueprints for ``cprlib`` (L2W)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
import struct
import uuid

from .._core.archive_codec import build_archive_class_table
from .._core.codec import encode_ascii_name
from .._core.format_tables import FRAME_RATE_LABELS, PAN_LAW_LABELS
from .._core.models import (
    CprRecord,
    CprValidationError,
    CprVolumeCurveBezier,
    CprVolumeCurvePoint,
)
from .._core.units import (
    CPR_TRACK_HEIGHT_DEFAULT_PX,
    CPR_VOLUME_UNITY_RAW,
    db_to_linear_gain,
    db_to_pre_gain_raw,
)
from .archive import (
    encode_arch_bom,
    encode_arch_classref,
    encode_arch_inline_chain,
    locate_tempo_and_sig_refs,
)
from .automation import AutomationClassOffsets, ResolvedAutomationLane, build_automation_node_bytes
from .blueprint_helpers import (
    rec_f64,
    rec_i64,
    rec_i64_arr,
    rec_instance,
    rec_instance_arr,
    rec_obj,
    rec_record_arr,
    rec_str,
    rec_str_arr,
    validate_nonneg_i64 as _validate_nonneg_i64,
    validate_pan as _validate_pan,
    validate_pre_gain_db as _validate_pre_gain_db,
    validate_volume_db as _validate_volume_db,
)
from .mixer_blueprints import (
    DeviceTrackBlueprint,
    InsertBlueprint,
    LinkGroupBlueprint,
    MasterChannelBlueprint,
    SendBlueprint,
    build_channel_link_records,
    build_device_track_payload,
    build_insert_folder_record,
    build_panner_record,
    build_send_folder_record,
    validate_master_channel,
)
from .records import serialize_record_sequence

DEFAULT_EVENT_COLORS: tuple[tuple[str, int], ...] = (
    ("Color 1", 0xFFE53636),
    ("Color 2", 0xFFE57836),
    ("Color 3", 0xFFE5BA36),
    ("Color 4", 0xFFCCE536),
    ("Color 5", 0xFF8BE536),
    ("Color 6", 0xFF4AE536),
    ("Color 7", 0xFF36E565),
    ("Color 8", 0xFF36E5A7),
    ("Color 9", 0xFF36E5E5),
    ("Color 10", 0xFF36A7E5),
    ("Color 11", 0xFF3665E5),
    ("Color 12", 0xFF4A36E5),
    ("Color 13", 0xFF8B36E5),
    ("Color 14", 0xFFCC36E5),
    ("Color 15", 0xFFE536BA),
    ("Color 16", 0xFFE53678),
)

_DEFAULT_TIMELINE_TICKS: float = 576000.0
_DEFAULT_CUBASE_VERSION: str = "Version 16.0.5"
_DEFAULT_BUILD_DATE: str = "Oct 26 2026"
_DEFAULT_BUILD_NUM: int = 400
_I64_MAX: int = (1 << 63) - 1
_U64_MAX: int = (1 << 64) - 1
_VALID_CLIP_BIT_DEPTHS: frozenset[int] = frozenset({8, 16, 24, 32, 64})


def ensure_trailing_sep(path_str: str) -> str:
    """Append ``/`` for POSIX-style paths or ``\\`` for Windows-style paths when missing."""
    if not path_str or path_str.endswith(("/", "\\")):
        return path_str
    sep = "/" if ("/" in path_str and "\\" not in path_str) else "\\"
    return path_str + sep


@dataclass(frozen=True)
class ArchClassContext:
    """Resolved ``ARCH`` class and tempo/signature offsets strictly preceding an insertion point."""

    tempo_ref: int
    sig_ref: int
    mlistnode_class_off: int | None = None
    mtracklist_class_off: int | None = None
    mfolder_class_off: int | None = None
    mdevicetrack_ev_class_off: int | None = None
    mtrack_class_off: int | None = None
    mautonode_class_off: int | None = None
    mautotrack_ev_class_off: int | None = None
    mautolist_class_off: int | None = None
    mautotrack_class_off: int | None = None
    mparamevent_class_off: int | None = None
    maudiotrack_ev_class_off: int | None = None
    maudiotrack_class_off: int | None = None
    maudio_ev_class_off: int | None = None
    mfade_class_off: int | None = None
    mlinear_interp_class_off: int | None = None
    fnpath_class_off: int | None = None
    volcurve_node_class_off: int | None = None
    volcurve_ev_class_off: int | None = None
    volcurve_bezier_class_off: int | None = None


def resolve_class_context_before(arr: bytes, insert_pos: int) -> ArchClassContext:
    """Build an :class:`ArchClassContext` using only class definitions strictly before *insert_pos*."""
    ct = build_archive_class_table(arr)
    tempo_ref, sig_ref = locate_tempo_and_sig_refs(arr, ct)

    def _first_before(name: str) -> int | None:
        for off, (cname, _ver) in sorted(ct.items()):
            if off >= insert_pos:
                break
            if cname == name:
                return off
        return None

    return ArchClassContext(
        tempo_ref=tempo_ref,
        sig_ref=sig_ref,
        mlistnode_class_off=_first_before("MListNode"),
        mtracklist_class_off=_first_before("MTrackList"),
        mfolder_class_off=_first_before("MFolderTrack"),
        mdevicetrack_ev_class_off=_first_before("MDeviceTrackEvent"),
        mtrack_class_off=_first_before("MTrack"),
        mautonode_class_off=_first_before("MAutomationNode"),
        mautotrack_ev_class_off=_first_before("MAutomationTrackEvent"),
        mautolist_class_off=_first_before("MAutoListNode"),
        mautotrack_class_off=_first_before("MAutomationTrack"),
        mparamevent_class_off=_first_before("MParamEvent"),
        maudiotrack_ev_class_off=_first_before("MAudioTrackEvent"),
        maudiotrack_class_off=_first_before("MAudioTrack"),
        maudio_ev_class_off=_first_before("MAudioEvent"),
        mfade_class_off=_first_before("MFade"),
        mlinear_interp_class_off=_first_before("MLinearInterpolator"),
        fnpath_class_off=_first_before("FNPath"),
        volcurve_node_class_off=_first_before("VolumeCurveDataNode"),
        volcurve_ev_class_off=_first_before("VolumeCurveEvent"),
        volcurve_bezier_class_off=_first_before("MParamEventCurveRationalBezier"),
    )


def _arch_obj_or_ref(class_off: int | None, chain: Sequence[tuple[str, int]], payload: bytes) -> bytes:
    if class_off is not None:
        return encode_arch_classref(class_off, payload)
    return encode_arch_inline_chain(chain, payload)


def _arch_header_len(class_off: int | None, chain: Sequence[tuple[str, int]]) -> int:
    if class_off is not None:
        return 16
    return sum(8 + 4 + len(name) + 1 + 2 for name, _ver in chain) + 8


@dataclass(frozen=True)
class AudioTrackBlueprint:
    """Parameters for encoding a minimal ``MAudioTrack`` / ``MAudioTrackEvent``."""

    name: str
    id_string: str
    runtime_id: int
    bus_uid: int
    channels: int = 2
    volume_db: float = 0.0
    pre_gain_db: float = 0.0
    phase_invert: bool = False
    pan: float = 0.0
    input_bus_uid: int | None = None
    output_bus_uid: int = 154
    output_bus_enabled: bool = True
    muted: bool = False
    color_index: int | None = None
    vca_group: str | None = None
    inserts: tuple[InsertBlueprint, ...] = ()
    sends: tuple[SendBlueprint, ...] = ()
    selected: bool = False
    automation_lanes: tuple[ResolvedAutomationLane, ...] = ()
    automation_expanded: bool = False
    automation_root_read: bool = False
    automation_root_write: bool = False
    height_px: int = CPR_TRACK_HEIGHT_DEFAULT_PX


@dataclass(frozen=True)
class AudioClipBlueprint:
    """Parameters for encoding an inline ``PAudioClip`` + ``AudioCluster`` + ``AudioFile``."""

    clip_name: str
    wav_filename: str
    wav_dir: str
    frames: int
    sample_rate: float
    bit_depth: int
    channels: int
    bpm: float = 120.0


@dataclass(frozen=True)
class AudioEventBlueprint:
    """Parameters for encoding one ``MAudioEvent`` (inline ``PAudioClip`` or shared ``clip_ref``)."""

    event_name: str
    start_ticks: float
    length_ticks: float
    offset_ticks: float = 0.0
    gain_db: float = 0.0
    muted: bool = False
    fade_in_ticks: float = 0.0
    fade_out_ticks: float = 0.0
    clip: AudioClipBlueprint | None = None
    shared_clip_ref: int | None = None
    volume_curve: tuple[CprVolumeCurvePoint, ...] = ()


def pack_fattributes_body(records: Sequence[CprRecord]) -> bytes:
    """Serialize a counted Steinberg ``FAttributes`` record sequence (``u32 count + records``)."""
    return struct.pack(">I", len(records)) + serialize_record_sequence(records)


def _arr_in(channels: tuple[int, ...]) -> CprRecord:
    return rec_obj("Input Arrangement", (rec_i64_arr("Type", channels),))


def _arr_out(channels: tuple[int, ...]) -> CprRecord:
    return rec_obj("Output Arrangement", (rec_i64_arr("Type", channels),))


def build_version_section(
    *,
    app_name: str = "Cubase",
    version: str = _DEFAULT_CUBASE_VERSION,
    build_date: str = _DEFAULT_BUILD_DATE,
    build_number: int = _DEFAULT_BUILD_NUM,
    platform: str = "WIN64",
) -> bytes:
    """Build the ``Version`` (``PAppVersion v2``) ``ARCH`` section payload."""
    body = (
        encode_ascii_name(app_name)
        + encode_ascii_name(version)
        + encode_ascii_name(build_date)
        + struct.pack(">I", build_number)
        + encode_ascii_name(platform)
        + struct.pack(">I", 0)
        + encode_ascii_name("UTF-8")
        + encode_ascii_name("us")
    )
    return encode_arch_inline_chain((("CmObject", 0), ("PAppVersion", 2)), body)


def build_computer_guid_section(guid: str | None = None) -> bytes:
    """Build the ``ComputerGuid`` (``CmString``) ``ARCH`` section payload."""
    raw_guid = (guid or uuid.uuid4().hex).upper()
    return encode_arch_inline_chain((("CmObject", 0), ("CmString", 0)), encode_ascii_name(raw_guid))


def build_metadata_section(
    *,
    sample_rate: float = 48000.0,
    bit_depth: int = 24,
    is_float: bool = False,
    bpm: float = 120.0,
    time_signature: tuple[int, int] = (4, 4),
    project_name: str = "",
    author: str = "",
) -> bytes:
    """Build the ``Metadata`` (``StMedia::PAttributes``) ``ARCH`` section payload."""

    def _entry(uid: int, key: str, mtype: int, value_rec: CprRecord) -> CprRecord:
        return rec_instance(
            "",
            "StMedia::PStringIDMediaAttribute",
            uid,
            (rec_str("ID", key, bom=False), rec_i64("Type", mtype), rec_i64("Flags", 2), value_rec),
        )

    num, den = time_signature
    entries = (
        _entry(0x1001, "AudioSampleFormat", 1, rec_i64("Long", 2 if is_float else 1)),
        _entry(0x1002, "AudioSampleRate", 4, rec_f64("Float", sample_rate)),
        _entry(0x1003, "AudioSampleSize", 1, rec_i64("Long", bit_depth)),
        _entry(0x1004, "MediaAuthor", 8, rec_str("String", author)),
        _entry(0x1005, "MediaProjectName", 8, rec_str("String", project_name)),
        _entry(0x1006, "MediaType", 8, rec_str("String", "Prj")),
        _entry(0x1007, "MusicalSignature", 2, rec_obj("Object", (rec_i64("Numerator", num), rec_i64("Denominator", den)))),
        _entry(0x1008, "MusicalTempo", 4, rec_f64("Float", bpm)),
    )
    return encode_arch_inline_chain((("CmObject", 0), ("StMedia::PAttributes", 0)), pack_fattributes_body((rec_instance_arr("PAttr", entries),)))


@dataclass(frozen=True)
class _IoStripSpec:
    name: str
    id_string: str
    runtime_id: int
    type_code: int
    in_bus_uid: int
    out_bus_uid: int
    child_bus_uids: tuple[int, int]
    is_output: bool


def _build_default_io_strip(
    spec: _IoStripSpec,
    master_channel: MasterChannelBlueprint | None = None,
) -> tuple[CprRecord, ...]:
    parent_uid = spec.in_bus_uid if spec.is_output else spec.out_bus_uid
    child_btype = 18 if spec.is_output else 12
    child_l = (
        rec_str("Name", "Left"),
        rec_i64("Bus UID", spec.child_bus_uids[0]),
        rec_i64("Parent Bus UID", parent_uid),
        rec_i64("Bus Type", child_btype),
        _arr_in((1,)),
        _arr_out((1,)),
    )
    child_r = (
        rec_str("Name", "Right"),
        rec_i64("Bus UID", spec.child_bus_uids[1]),
        rec_i64("Parent Bus UID", parent_uid),
        rec_i64("Bus Type", child_btype),
        _arr_in((2,)),
        _arr_out((2,)),
    )
    own_in_children: list[CprRecord] = [
        rec_str("Name", spec.name),
        rec_i64("Bus UID", spec.in_bus_uid),
        rec_i64("Bus Type", 18 if spec.is_output else 10),
        _arr_in((1, 2)),
        _arr_out((1, 2)),
        rec_record_arr("Child Bus", (child_l, child_r)) if spec.is_output else rec_str_arr("Connections", ("", "")),
    ]
    out_bus_children: list[CprRecord] = [
        rec_str("Name", spec.name),
        rec_i64("Bus UID", spec.out_bus_uid),
        rec_i64("Bus Type", 11 if spec.is_output else 12),
        _arr_in((1, 2)),
        _arr_out((1, 2)),
        rec_str_arr("Connections", ("", "")) if spec.is_output else rec_record_arr("Child Bus", (child_l, child_r)),
    ]
    mc = master_channel if spec.is_output else None
    raw_vol, anchor_db, pre_db = validate_master_channel(mc) if mc is not None else (CPR_VOLUME_UNITY_RAW, 0.0, 0.0)
    recs: list[CprRecord] = [
        rec_i64("RuntimeID", spec.runtime_id),
        rec_obj("Name", (rec_str("String", spec.name),)),
        rec_i64("Type", spec.type_code),
        rec_obj("InputGain", (rec_f64("Value", db_to_pre_gain_raw(pre_db)),)),
        rec_i64("InputPhase", 1 if (mc is not None and mc.phase_invert) else 0),
        rec_obj("Volume", (rec_f64("Value", raw_vol), rec_f64("AnchorValue", anchor_db))),
    ]
    if mc is not None and mc.muted:
        recs.append(rec_i64("SoloFlag", 1))
    if mc is not None and mc.inserts:
        recs.append(rec_i64("hasAudioInserts", 1))
        recs.append(build_insert_folder_record(mc.inserts, channels=2, base_runtime_id=spec.runtime_id + 10))
    recs.extend(
        (
            rec_obj("OwnInputBus", own_in_children),
            rec_obj("InputBusValue", (rec_i64("Value", 0),)),
            rec_obj("OutputBusValue", (rec_i64("Value", 0),)),
            rec_obj("OutputBus", out_bus_children),
            rec_str("IDString", spec.id_string, bom=False),
        )
    )
    return tuple(recs)


def build_minimal_devices_section(
    *,
    link_groups: Sequence[LinkGroupBlueprint] = (),
    master_channel: MasterChannelBlueprint | None = None,
) -> bytes:
    """Build a minimal pure-Python ``Devices`` section (``Stereo In`` UID 150 + ``Stereo Out`` UID 154)."""
    stereo_in = _build_default_io_strip(
        _IoStripSpec("Stereo In", "InputChannel", 342, 7, 149, 150, (151, 152), is_output=False)
    )
    stereo_out = _build_default_io_strip(
        _IoStripSpec("Stereo Out", "OutputChannel", 392, 8, 154, 155, (156, 157), is_output=True),
        master_channel=master_channel,
    )
    vst_mixer = rec_obj(
        "VST Mixer",
        (
            rec_i64("DelayCompConstrained", 0),
            rec_i64("EqFastParamChange", 0),
            rec_record_arr("Input Channels", (stereo_in,)),
            rec_i64("Default Input", 0),
            rec_record_arr("Output Channels", (stereo_out,)),
            rec_i64("Default Output", 0),
            rec_i64("MutePreSendInMute", 1),
        ),
    )
    mixer_children = (rec_i64("Version", 1), *build_channel_link_records(link_groups))
    body = pack_fattributes_body(
        (
            rec_str_arr("StoredDevices", ("Video Player", "Mixer", "Transport", "VST Mixer")),
            rec_obj("Video Player", (rec_f64("Speed", 1.0),)),
            rec_obj("Mixer", mixer_children),
            rec_obj(
                "Transport",
                (rec_i64("RecordMode", 0), rec_i64("CycleRecordMode", 0), rec_i64("AudioRecordMode", 0)),
            ),
            vst_mixer,
        )
    )
    return encode_arch_inline_chain((("CmObject", 0), ("FAttributes", 0)), body)


def build_track_lists_record(entries: Sequence[tuple[int, int]]) -> CprRecord:
    """Build a ``Controller[0]/TrackLists`` record from ``(track_uid, height_px)`` pairs."""
    uids: list[int] = []
    rows: list[tuple[CprRecord, ...]] = []
    for tid, height in entries:
        _validate_nonneg_i64(tid, "TrackLists UID")
        _validate_nonneg_i64(height, "TrackLists Height")
        uids.append(tid)
        rows.append(
            (
                rec_i64("Height", height),
                rec_i64("TrackViewHeight", CPR_TRACK_HEIGHT_DEFAULT_PX),
                rec_i64("EditorHeight", 400),
                rec_i64("EditState", 0),
            )
        )
    return rec_record_arr(
        "TrackLists",
        ((rec_i64("snapped", 1), rec_i64_arr("UID", uids), rec_record_arr("TrackListEntry", rows)),),
    )


def _build_parrange_window_records(
    *,
    vertical_scroll: int = 0,
    zoom_left: float = 0.0,
    zoom_right: float = 16.0,
    zoom_factor: float = 0.006,
    maximized: bool = True,
    track_lists: Sequence[tuple[int, int]] | None = None,
) -> tuple[CprRecord, CprRecord]:
    ctrl_items: list[CprRecord] = [
        rec_i64("VerticalScroll", vertical_scroll),
        rec_f64("DataZoom", 1.0),
        rec_str("leftzone tab path", "project:leftzone:TrackInspectorID", bom=False),
        rec_str("rightzone tab path", "project:rightzone:MediaRackID", bom=False),
        rec_str("lowerzone tab path", "project:lowerzone:EditorZoneID", bom=False),
        rec_i64("TrackControlsWidth", 332),
    ]
    if track_lists:
        ctrl_items.append(build_track_lists_record(track_lists))
    state = rec_obj(
        "State",
        (
            rec_obj("Placement", (rec_i64("L", 40), rec_i64("T", 40), rec_i64("R", 1320), rec_i64("B", 840))),
            rec_i64("MenuHidden", 0),
            rec_i64("MenubarLines", 1),
            rec_obj("Position", (rec_i64("H", 0), rec_i64("V", 0))),
            rec_obj("Size", (rec_i64("H", 1920), rec_i64("V", 1040))),
            rec_i64("Maximized", 1 if maximized else 0),
            rec_i64("AttrDefaultVersion", 1),
            rec_obj("ClientSize", (rec_i64("H", 1920), rec_i64("V", 1040))),
            rec_obj("FrameRect", (rec_i64("L", 0), rec_i64("T", 0), rec_i64("R", 1920), rec_i64("B", 1080))),
            rec_f64("Zoom Left", zoom_left),
            rec_f64("Zoom Right", zoom_right),
            rec_f64("Zoom Factor", zoom_factor),
            rec_i64("Is PPQLinear", 1),
            rec_i64("StationaryCursorOnOff", 0),
            rec_i64("AutoscrollOnOff", 1),
            rec_i64("ManipulateSuspendsAutoScroll", 1),
            rec_i64("Time Scale Perspective", 0),
            rec_i64("SnapMode", 0),
            rec_i64("SnapOnOff", 1),
            rec_record_arr("Controller", (tuple(ctrl_items),)),
            rec_i64("Solo", 0),
            rec_i64("EditActiveContextOnly", 0),
            rec_i64("ShowPartBorders", 0),
            rec_i64("SoloEditorMode", 0),
            rec_i64("Version", 1),
            rec_str("Window-identifier", "project-page-1", bom=False),
        ),
    )
    return rec_str("Factory ID", "PArrangeWindow", bom=False), state


def build_minimal_window_layouts_section(
    *,
    vertical_scroll: int = 0,
    zoom_left: float = 0.0,
    zoom_right: float = 16.0,
    zoom_factor: float = 0.006,
    maximized: bool = True,
    track_lists: Sequence[tuple[int, int]] | None = None,
) -> bytes:
    """Build a minimal ``WindowLayouts`` (``UWindowLayout v0``) opening a Project window."""
    fid, state = _build_parrange_window_records(
        vertical_scroll=vertical_scroll,
        zoom_left=zoom_left,
        zoom_right=zoom_right,
        zoom_factor=zoom_factor,
        maximized=maximized,
        track_lists=track_lists,
    )
    layout_guid = uuid.uuid4().hex.upper().encode("ascii") + b"\x00"
    body = (
        struct.pack(">IIII", 6, 0, 1, 2)
        + serialize_record_sequence((fid, state))
        + struct.pack(">IIHII", 1, 0, 2, 1920, 1080)
        + layout_guid
    )
    return encode_arch_inline_chain((("CmObject", 0), ("UWindowLayout", 0)), body)


def build_minimal_project_layouts_section(
    *,
    vertical_scroll: int = 0,
    zoom_left: float = 0.0,
    zoom_right: float = 16.0,
    zoom_factor: float = 0.006,
    maximized: bool = True,
    track_lists: Sequence[tuple[int, int]] | None = None,
) -> bytes:
    """Build a minimal ``ProjectLayouts`` (``FAttributes v0``) opening a Project window."""
    fid, state = _build_parrange_window_records(
        vertical_scroll=vertical_scroll,
        zoom_left=zoom_left,
        zoom_right=zoom_right,
        zoom_factor=zoom_factor,
        maximized=maximized,
        track_lists=track_lists,
    )
    ws_guid = uuid.uuid4().hex.upper()
    none_ws = (
        rec_str("Name", "None"),
        rec_record_arr("Window States", ((fid, state),)),
        rec_i64_arr("Z-Order", (0,)),
        rec_i64("ScreenWidth", 1920),
        rec_i64("ScreenHeight", 1080),
        rec_i64("ID", -1),
        rec_i64("BelongsToProject", 1),
        rec_str("GUID", ws_guid, bom=False),
    )
    body = pack_fattributes_body(
        (
            rec_obj(
                "Workspaces",
                (
                    rec_str("Active Workspace GUID", ws_guid, bom=False),
                    rec_i64("Active Workspace Index", 0),
                    rec_record_arr("None Workspace", (none_ws,)),
                ),
            ),
            rec_i64("Version", 3),
        )
    )
    return encode_arch_inline_chain((("CmObject", 0), ("FAttributes", 0)), body)


def normalize_project_paths(project_name: str, project_dir: str) -> tuple[str, str, str, str]:
    """Normalize ``(project_name, project_dir)`` into ``(cpr_name, folder_name, parent_dir_sep, proj_dir_sep)``."""
    raw_name = project_name.strip()
    cpr_name = (Path(raw_name).name if raw_name else "") or "Untitled.cpr"
    if not cpr_name.casefold().endswith(".cpr"):
        cpr_name += ".cpr"
    raw_dir = project_dir.strip()
    if raw_dir:
        is_posix = "/" in raw_dir and "\\" not in raw_dir
        trimmed = raw_dir.rstrip("/\\")
        if is_posix:
            parts = trimmed.rsplit("/", 1)
            folder_name = parts[-1] or "Project"
            parent_str = (parts[0] or "/") if len(parts) == 2 else "/"
            return cpr_name, folder_name, ensure_trailing_sep(parent_str), ensure_trailing_sep(trimmed or "/")
        p = Path(raw_dir)
        folder_name = p.name or "Project"
        return cpr_name, folder_name, ensure_trailing_sep(str(p.parent)), ensure_trailing_sep(raw_dir)
    return cpr_name, "Project", ".\\", ".\\Project\\"


def build_fnpath_payload(
    filename: str,
    directory_with_sep: str,
    *,
    kind: str = "wav",
) -> bytes:
    """Build an ``FNPath v0`` payload for ``'wav'``, ``'cpr'``, or ``'dir'``."""
    if kind == "dir":
        return encode_arch_bom(filename) + b"\x00" * 16 + struct.pack(">IH", 1, 1) + encode_arch_bom(directory_with_sep)
    if kind == "cpr":
        return (
            encode_arch_bom(filename)
            + b"NDPR"
            + encode_arch_bom("cpr")
            + encode_arch_bom("cpr")
            + encode_arch_bom("Cubase Project File")
            + struct.pack(">IH", 1, 0)
            + encode_arch_bom(directory_with_sep)
        )
    return (
        encode_arch_bom(filename)
        + b"WAVE"
        + encode_arch_bom("wav")
        + encode_arch_bom("wav")
        + encode_arch_bom("Wave File")
        + struct.pack(">IH", 1, 0)
        + encode_arch_bom(directory_with_sep)
    )


def build_parrange_setup(
    *,
    sample_rate: float = 48000.0,
    bit_depth: int = 24,
    is_float: bool = False,
    pan_law_code: int = 6,
    frame_rate_code: int = 5,
) -> bytes:
    """Build ``PArrangeSetup v9`` (173-byte integer or 175-byte float payload)."""
    if isinstance(bit_depth, bool) or bit_depth not in (16, 24, 32, 64):
        raise CprValidationError(f"Unsupported bit_depth {bit_depth!r}; expected 16, 24, 32, or 64")
    if not isinstance(is_float, bool):
        raise CprValidationError(f"is_float must be a bool, got {is_float!r}")
    if is_float and bit_depth not in (32, 64):
        raise CprValidationError("Floating-point audio format requires bit_depth 32 or 64")
    if not is_float and bit_depth == 64:
        raise CprValidationError("64-bit integer audio format is unsupported; set is_float=True for 64-bit float")
    if isinstance(pan_law_code, bool) or pan_law_code not in PAN_LAW_LABELS:
        raise CprValidationError(f"Unsupported pan_law_code {pan_law_code!r}; expected one of {sorted(PAN_LAW_LABELS)}")
    if isinstance(frame_rate_code, bool) or frame_rate_code not in FRAME_RATE_LABELS:
        raise CprValidationError(
            f"Unsupported frame_rate_code {frame_rate_code!r}; expected one of {sorted(FRAME_RATE_LABELS)}"
        )
    fmt_tag = f"float{bit_depth}" if is_float else f"int{bit_depth}"
    legacy_bits = 32 if is_float else 24
    payload = (
        struct.pack(">QIddIdII", 0, 1, 1.0, 600.0, 1, 1.0, frame_rate_code, 0)
        + struct.pack(">fIQId", float(sample_rate), legacy_bits, 0, 1, 1.0)
        + struct.pack(">IQIddQ", pan_law_code, 0, 0, 1.0, 1.0, 100)
        + b"WAVE"
        + encode_arch_bom("wav")
        + encode_arch_bom("wav")
        + encode_arch_bom("Wave File")
        + fmt_tag.encode("ascii")
        + b"\x00" * 9
    )
    return encode_arch_inline_chain((("PArrangeSetup", 9),), payload)


def build_ucolorset_property(colors: Sequence[tuple[str, int]] = DEFAULT_EVENT_COLORS) -> bytes:
    """Build ``MRoot`` property ``oCvE`` (``UColorSet v0``: title + active table + default table + u16(0))."""
    if isinstance(colors, (str, bytes)) or not isinstance(colors, Sequence) or not colors or len(colors) > 4096:
        raise CprValidationError(f"Color palette must be a sequence of 1..4096 (name, argb) pairs, got {colors!r}")
    table_parts: list[bytes] = [struct.pack(">I", len(colors))]
    for entry in colors:
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence) or len(entry) != 2:
            raise CprValidationError(f"Color palette entry must be a (name, argb) pair, got {entry!r}")
        cname, argb = entry[0], entry[1]
        if not isinstance(cname, str) or isinstance(argb, bool) or not isinstance(argb, int) or not (0 <= argb <= 0xFFFFFFFF):
            raise CprValidationError(
                f"Invalid color palette entry ({cname!r}, {argb!r}); argb must be in 0..0xFFFFFFFF"
            )
        table_parts.append(encode_arch_bom(cname))
        table_parts.append(struct.pack(">I", argb))
    table = b"".join(table_parts)
    payload = encode_arch_bom("Event Colors") + table + table + b"\x00\x00"
    return b"oCvE" + struct.pack(">H", 0x0022) + encode_arch_inline_chain((("UColorSet", 0),), payload)


def build_iuex_property(project_uuid: str | None = None) -> bytes:
    """Build ``MRoot`` property ``IUEX`` (``CmString`` project UUID)."""
    uid_str = (project_uuid or str(uuid.uuid4())).upper()
    return b"IUEX" + struct.pack(">H", 0x0008) + encode_arch_inline_chain((("CmString", 0),), encode_ascii_name(uid_str))


def build_autofade_setting(base_offset: int, *, mlinear_class_off: int | None = None) -> tuple[bytes, int]:
    """Build ``MAutoFadeSetting v0`` (400-byte payload) and return ``(bytes, mlinear_class_off)``."""
    af_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MAutoFadeSetting") + struct.pack(">H", 0)
    prefix10 = struct.pack(">Hd", 0, 0.01)
    c_in = struct.pack(">I8d", 2, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0)
    c_out = struct.pack(">I8d", 2, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0)
    if mlinear_class_off is None:
        mi_part = struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("MInterpolator") + struct.pack(">H", 0)
        ml_part = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MLinearInterpolator") + struct.pack(">H", 0)
        mlinear_class_off = base_offset + len(af_hdr) + 8 + len(prefix10) + len(mi_part)
        c0 = mi_part + ml_part + struct.pack(">Q", len(c_in)) + c_in
    else:
        c0 = encode_arch_classref(mlinear_class_off, c_in)
    c1 = encode_arch_classref(mlinear_class_off, c_out)
    c2 = encode_arch_classref(mlinear_class_off, c_in)
    c3 = encode_arch_classref(mlinear_class_off, c_out)
    body = prefix10 + c0 + c1 + c2 + c3
    return af_hdr + struct.pack(">Q", len(body)) + body, mlinear_class_off


def _validate_audio_track_blueprint(spec: AudioTrackBlueprint) -> tuple[float, float]:
    if not isinstance(spec.name, str) or not spec.name.strip():
        raise CprValidationError(f"Track name must be a non-empty string, got {spec.name!r}")
    if isinstance(spec.channels, bool) or spec.channels not in (1, 2):
        raise CprValidationError(f"Audio track {spec.name!r} channels must be 1 (mono) or 2 (stereo), got {spec.channels!r}")
    if not isinstance(spec.phase_invert, bool) or not isinstance(spec.selected, bool) or not isinstance(spec.output_bus_enabled, bool) or not isinstance(spec.muted, bool):
        raise CprValidationError("Track phase_invert, muted, selected, and output_bus_enabled flags must be booleans")
    _validate_nonneg_i64(spec.runtime_id, "runtime_id")
    if isinstance(spec.height_px, bool) or not isinstance(spec.height_px, int) or not (1 <= spec.height_px <= 0xFFFFFFFF):
        raise CprValidationError(f"Audio track {spec.name!r} height_px must be an int in [1, 0xFFFFFFFF], got {spec.height_px!r}")
    _validate_nonneg_i64(spec.bus_uid, "bus_uid")
    _validate_nonneg_i64(spec.output_bus_uid, "output_bus_uid")
    if spec.input_bus_uid is not None:
        _validate_nonneg_i64(spec.input_bus_uid, "input_bus_uid")
    if spec.color_index is not None:
        _validate_nonneg_i64(spec.color_index, "color_index")
    if spec.vca_group is not None and (not isinstance(spec.vca_group, str) or not spec.vca_group.strip()):
        raise CprValidationError(f"Track vca_group must be a non-empty string or None, got {spec.vca_group!r}")
    raw_vol, anchor_db = _validate_volume_db(spec.volume_db)
    _validate_pre_gain_db(spec.pre_gain_db)
    _validate_pan(spec.pan)
    return raw_vol, anchor_db


def build_minimal_maudio_track_payload(spec: AudioTrackBlueprint, *, pan_law_code: int = 6) -> bytes:
    """Build a minimal ``MAudioTrack v0`` payload (Cubase auto-fills omitted UI defaults)."""
    raw_vol, anchor_db = _validate_audio_track_blueprint(spec)
    is_stereo = spec.channels == 2
    ch_tuple = (1, 2) if is_stereo else (1,)
    in_uid = spec.input_bus_uid if spec.input_bus_uid is not None else (150 if is_stereo else 151)
    recs: list[CprRecord] = [
        rec_i64("RuntimeID", spec.runtime_id),
        rec_obj("Name", (rec_str("String", spec.name),)),
        rec_i64("Type", 1),
        rec_obj("InputGain", (rec_f64("Value", db_to_pre_gain_raw(spec.pre_gain_db)),)),
        rec_i64("InputPhase", 1 if spec.phase_invert else 0),
        rec_obj("Volume", (rec_f64("Value", raw_vol), rec_f64("AnchorValue", anchor_db))),
    ]
    if spec.muted:
        recs.append(rec_i64("SoloFlag", 1))
    if spec.inserts:
        recs.append(rec_i64("hasAudioInserts", 1))
        recs.append(build_insert_folder_record(spec.inserts, channels=spec.channels, base_runtime_id=spec.runtime_id + 10))
    recs.extend((rec_i64("hasAudioStrips", 1), rec_i64("ChannelStripsPreInserts", 0)))
    if spec.sends:
        recs.append(
            build_send_folder_record(
                spec.sends, channels=spec.channels, base_runtime_id=spec.runtime_id + 60, pan_law_code=pan_law_code
            )
        )
    recs.extend(
        (
            build_panner_record(spec.pan, spec.runtime_id + 120, pan_law_code=pan_law_code),
            rec_i64("VUSelect", 1),
            rec_i64("VURange", 0),
            rec_obj("Monitor", (rec_i64("Value", 0), rec_i64("Min", 0), rec_i64("Max", 2))),
            rec_obj(
                "OwnInputBus",
                (
                    rec_str("Name", spec.id_string),
                    rec_i64("Bus UID", spec.bus_uid),
                    rec_i64("Bus Type", 13),
                    _arr_in(ch_tuple),
                    _arr_out(ch_tuple),
                ),
            ),
            rec_obj("InputBusValue", (rec_i64("Value", in_uid),)),
            rec_obj("OutputBusValue", (rec_i64("Value", spec.output_bus_uid),)),
            rec_i64("FreezePosition", 13),
            rec_i64("Listen Mode", 0),
            rec_i64("LinkedPanner", 1),
            rec_str("IDString", spec.id_string, bom=False),
            rec_obj("outputBusEnable", (rec_i64("Value", 1 if spec.output_bus_enabled else 0), rec_i64("Min", 0), rec_i64("Max", 1))),
            rec_i64("InputBusArrangementType", 1 if is_stereo else 0),
        )
    )
    if spec.vca_group:
        recs.append(rec_str("GroupName", spec.vca_group.strip(), bom=False))
    prefix = struct.pack(">H", 1) + encode_ascii_name("VST Multitrack") + struct.pack(">II", 1, 0xFFFEA4C8)
    return prefix + pack_fattributes_body(recs) + b"\x00\x00"


def _validate_clip_blueprint(clip: AudioClipBlueprint) -> None:
    if isinstance(clip.frames, bool) or not isinstance(clip.frames, int) or not (1 <= clip.frames <= _U64_MAX):
        raise CprValidationError(f"Audio clip frames must be a positive uint64, got {clip.frames!r}")
    if isinstance(clip.sample_rate, bool) or not isinstance(clip.sample_rate, (int, float)):
        raise CprValidationError(f"Audio clip sample_rate must be a real number, got {clip.sample_rate!r}")
    sr = float(clip.sample_rate)
    if not math.isfinite(sr) or not (8000.0 <= sr <= 384000.0):
        raise CprValidationError(f"Audio clip sample_rate out of range (8000..384000 Hz): {clip.sample_rate!r}")
    if isinstance(clip.bit_depth, bool) or clip.bit_depth not in _VALID_CLIP_BIT_DEPTHS:
        raise CprValidationError(f"Audio clip bit_depth must be in {sorted(_VALID_CLIP_BIT_DEPTHS)}, got {clip.bit_depth!r}")
    if isinstance(clip.channels, bool) or not isinstance(clip.channels, int) or not (1 <= clip.channels <= 64):
        raise CprValidationError(f"Audio clip channels must be in 1..64, got {clip.channels!r}")
    if isinstance(clip.bpm, bool) or not isinstance(clip.bpm, (int, float)):
        raise CprValidationError(f"Audio clip bpm must be a real number, got {clip.bpm!r}")
    if not math.isfinite(float(clip.bpm)) or not (1.0 <= float(clip.bpm) <= 999.0):
        raise CprValidationError(f"Audio clip bpm must be in 1..999, got {clip.bpm!r}")


def _build_clip_cluster(clip: AudioClipBlueprint, cl_off: int, fn_ref: int) -> bytes:
    cl_hdr = (
        struct.pack(">Q", 0xFFFFFFFFFFFFFFFE)
        + encode_ascii_name("AudioStream")
        + struct.pack(">H", 0)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)
        + encode_ascii_name("AudioCluster")
        + struct.pack(">H", 0)
    )
    cl_prefix = struct.pack(">QHI", fn_ref, 2, 1)
    af_off = cl_off + len(cl_hdr) + 8 + len(cl_prefix)
    af_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("AudioFile") + struct.pack(">H", 1)
    af_ref = af_off + len(af_hdr)
    block_align = clip.channels * (clip.bit_depth // 8)
    af_body = struct.pack(">QHHHfQQ", clip.frames, clip.bit_depth, block_align, clip.channels, float(clip.sample_rate), fn_ref, 0)
    af_obj = af_hdr + struct.pack(">Q", len(af_body)) + af_body
    seg_obj = encode_arch_inline_chain((("AClusterSegment", 0),), struct.pack(">QQQQ", af_ref, 0, clip.frames, 0))
    cl_body = cl_prefix + af_obj + struct.pack(">HI", 1, 1) + seg_obj
    return cl_hdr + struct.pack(">Q", len(cl_body)) + cl_body


def build_audio_clip_object(
    clip: AudioClipBlueprint,
    base_offset: int,
    *,
    tempo_ref: int,
    sig_ref: int,
    fnpath_class_off: int | None = None,
) -> tuple[bytes, int, int]:
    """Encode an inline ``PAudioClip v4`` at *base_offset*.

    Returns ``(clip_bytes, clip_obj_ref, resolved_fnpath_class_off)``.
    """
    _validate_clip_blueprint(clip)
    clip_hdr = (
        struct.pack(">Q", 0xFFFFFFFFFFFFFFFE)
        + encode_ascii_name("PMediaDescriptor")
        + struct.pack(">H", 1)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)
        + encode_ascii_name("PAudioClip")
        + struct.pack(">H", 4)
    )
    clip_ref = base_offset + len(clip_hdr)
    clip_pay_off = clip_ref + 8
    part1 = encode_arch_bom(clip.clip_name) + struct.pack(">IQQI", 0, tempo_ref, sig_ref, 1)
    hitpoint = encode_arch_inline_chain((("MHitPointEvent", 3),), struct.pack(">dfHIif", 43.0, 0.445, 0, 0, -1, 0.25))

    fn_off = clip_pay_off + len(part1) + len(hitpoint)
    fn_body = build_fnpath_payload(clip.wav_filename, ensure_trailing_sep(clip.wav_dir), kind="wav")
    if fnpath_class_off is None:
        fp_part = struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("FPath") + struct.pack(">H", 0)
        fnp_part = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("FNPath") + struct.pack(">H", 0)
        fnpath_class_off = fn_off + len(fp_part)
        fn_hdr = fp_part + fnp_part
    else:
        fn_hdr = struct.pack(">Q", 0x8000000000000000 | fnpath_class_off)
    fn_ref = fn_off + len(fn_hdr)
    fn_obj = fn_hdr + struct.pack(">Q", len(fn_body)) + fn_body

    duration_ticks = (float(clip.frames) / float(clip.sample_rate)) * float(clip.bpm) * 480.0 / 60.0
    grid_def = encode_arch_inline_chain(
        (("PGridDefinition", 0),),
        struct.pack(">IIIffQQ", 4, 4, 8, float(clip.bpm), float(clip.bpm), 0, 0),
    )
    warpscale = encode_arch_inline_chain(
        (("PWarpScale", 0), ("PAudioWarpScale", 2)),
        struct.pack(">I10d", 2, 0.0, 0.0, float(clip.frames), duration_ticks, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
    )
    clip_props = (
        b"\x00" * 18
        + struct.pack(">I", 2)
        + encode_ascii_name("GridDef")
        + struct.pack(">H", 0x0022)
        + grid_def
        + encode_ascii_name("Warpscale")
        + struct.pack(">H", 0x0022)
        + warpscale
    )
    cl_obj = _build_clip_cluster(clip, fn_off + len(fn_obj) + len(clip_props), fn_ref)
    body = part1 + hitpoint + fn_obj + clip_props + cl_obj + struct.pack(">HI", 1, 0)
    return clip_hdr + struct.pack(">Q", len(body)) + body, clip_ref, fnpath_class_off


def _build_fade_object(
    fade_ticks: float,
    base_offset: int,
    *,
    is_fade_in: bool,
    mfade_class_off: int | None,
    mlinear_class_off: int | None,
) -> tuple[bytes, int, int]:
    leaf_name = "MFadeIn" if is_fade_in else "MFadeOut"
    if mfade_class_off is None:
        hdr = (
            struct.pack(">Q", 0xFFFFFFFFFFFFFFFE)
            + encode_ascii_name("MFade")
            + struct.pack(">H", 3)
            + struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)
            + encode_ascii_name(leaf_name)
            + struct.pack(">H", 0)
        )
        mfade_class_off = base_offset
    else:
        hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name(leaf_name) + struct.pack(">H", 0)
    if is_fade_in:
        interp_body = struct.pack(">I8d", 2, 0.0, 0.0, fade_ticks, 1.0, 0.0, fade_ticks, 0.0, 1.0)
    else:
        interp_body = struct.pack(">I8d", 2, 0.0, 1.0, fade_ticks, 0.0, 0.0, fade_ticks, 0.0, 1.0)
    if mlinear_class_off is None:
        mi_part = struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("MInterpolator") + struct.pack(">H", 0)
        ml_part = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MLinearInterpolator") + struct.pack(">H", 0)
        mlinear_class_off = base_offset + len(hdr) + 8 + len(mi_part)
        interp = mi_part + ml_part + struct.pack(">Q", len(interp_body)) + interp_body
    else:
        interp = encode_arch_classref(mlinear_class_off, interp_body)
    body = interp + struct.pack(">d", 0.5)
    return hdr + struct.pack(">Q", len(body)) + body, mfade_class_off, mlinear_class_off


def _validate_event_blueprint(event: AudioEventBlueprint) -> float:
    if event.clip is None and event.shared_clip_ref is None:
        raise CprValidationError(f"Audio event {event.event_name!r} requires either clip or shared_clip_ref")
    if not isinstance(event.muted, bool):
        raise CprValidationError(f"Audio event muted flag must be bool, got {event.muted!r}")
    for label, val, strictly_pos in (
        ("start_ticks", event.start_ticks, False),
        ("length_ticks", event.length_ticks, True),
        ("offset_ticks", event.offset_ticks, False),
        ("fade_in_ticks", event.fade_in_ticks, False),
        ("fade_out_ticks", event.fade_out_ticks, False),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise CprValidationError(f"Audio event {label} must be finite, got {val!r}")
        if (strictly_pos and float(val) <= 0.0) or (not strictly_pos and float(val) < 0.0):
            raise CprValidationError(f"Audio event {label} out of range: {val!r}")
    if isinstance(event.gain_db, bool) or not isinstance(event.gain_db, (int, float)):
        raise CprValidationError(f"Audio event gain_db must be a real number, got {event.gain_db!r}")
    try:
        lin_gain = db_to_linear_gain(float(event.gain_db))
        packed = struct.pack(">f", float(lin_gain))
        unpacked = float(struct.unpack(">f", packed)[0])
    except (ValueError, OverflowError) as exc:
        raise CprValidationError(f"Audio event gain_db out of float32 range: {event.gain_db!r}") from exc
    if not math.isfinite(unpacked):
        raise CprValidationError(f"Audio event gain_db overflows float32: {event.gain_db!r}")
    return unpacked


def _validate_curve_point(pt: CprVolumeCurvePoint) -> tuple[float, float, tuple[float, float, float] | None]:
    if not isinstance(pt, CprVolumeCurvePoint):
        raise CprValidationError(f"Expected CprVolumeCurvePoint, got {type(pt).__name__}")
    if isinstance(pt.position_samples, bool) or not isinstance(pt.position_samples, (int, float)):
        raise CprValidationError(f"Volume curve position_samples must be real, got {pt.position_samples!r}")
    pos = float(pt.position_samples)
    if not math.isfinite(pos) or pos < 0.0:
        raise CprValidationError(f"Volume curve position_samples must be finite >= 0, got {pt.position_samples!r}")
    pos = 0.0 if pos == 0.0 else pos
    if isinstance(pt.gain_linear, bool) or not isinstance(pt.gain_linear, (int, float)):
        raise CprValidationError(f"Volume curve gain_linear must be real, got {pt.gain_linear!r}")
    gain = float(pt.gain_linear)
    if not math.isfinite(gain) or gain < 0.0:
        raise CprValidationError(f"Volume curve gain_linear must be finite >= 0, got {pt.gain_linear!r}")
    gain = 0.0 if gain == 0.0 else gain
    if pt.bezier is None:
        return pos, gain, None
    if not isinstance(pt.bezier, CprVolumeCurveBezier):
        raise CprValidationError(f"Expected CprVolumeCurveBezier, got {type(pt.bezier).__name__}")
    vals: list[float] = []
    for label, raw_v, unit_range in (
        ("ctrl_x", pt.bezier.ctrl_x, True),
        ("ctrl_y", pt.bezier.ctrl_y, True),
        ("weight", pt.bezier.weight, False),
    ):
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise CprValidationError(f"Bezier {label} must be real, got {raw_v!r}")
        fv = float(raw_v)
        if not math.isfinite(fv) or (unit_range and not (0.0 <= fv <= 1.0)) or (not unit_range and fv <= 0.0):
            raise CprValidationError(f"Bezier {label} out of range: {raw_v!r}")
        fv = 0.0 if fv == 0.0 else fv
        try:
            unpacked = float(struct.unpack(">f", struct.pack(">f", fv))[0])
        except OverflowError as exc:
            raise CprValidationError(f"Bezier {label} overflows float32: {raw_v!r}") from exc
        if not math.isfinite(unpacked) or (unit_range and not (0.0 <= unpacked <= 1.0)) or (not unit_range and unpacked <= 0.0):
            raise CprValidationError(f"Bezier {label} out of float32 range: {raw_v!r}")
        vals.append(0.0 if unpacked == 0.0 else unpacked)
    return pos, gain, (vals[0], vals[1], vals[2])


def build_volume_curve_points_bytes(
    points: Sequence[CprVolumeCurvePoint],
    base_offset: int,
    *,
    volcurve_ev_class_off: int | None = None,
    volcurve_bezier_class_off: int | None = None,
) -> tuple[bytes, int | None, int | None]:
    """Encode ``u32(point_count) + VolumeCurveEvent v0...`` starting at *base_offset*."""
    ev_cls = volcurve_ev_class_off
    bez_cls = volcurve_bezier_class_off
    parts: list[bytes] = [struct.pack(">I", len(points))]
    cur = base_offset + 4
    prev_pos: float | None = None
    for pt in points:
        pos, gain, bez = _validate_curve_point(pt)
        if prev_pos is not None and pos < prev_pos:
            raise CprValidationError(
                f"Volume curve points must have non-decreasing position_samples ({pos} < {prev_pos})"
            )
        prev_pos = pos
        if ev_cls is None:
            ehdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("VolumeCurveEvent") + struct.pack(">H", 0)
            ev_cls = cur
        else:
            ehdr = struct.pack(">Q", 0x8000000000000000 | ev_cls)
        if bez is None:
            ebody = struct.pack(">ddH", pos, gain, 0)
        else:
            bez_off = cur + len(ehdr) + 8 + 18
            bpay = struct.pack(">fff", bez[0], bez[1], bez[2])
            if bez_cls is None:
                bbase = struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("MParamEventCurveBase") + struct.pack(">H", 0)
                bleaf = (
                    struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)
                    + encode_ascii_name("MParamEventCurveRationalBezier")
                    + struct.pack(">H", 0)
                )
                bez_cls = bez_off + len(bbase)
                bobj = bbase + bleaf + struct.pack(">Q", len(bpay)) + bpay
            else:
                bobj = encode_arch_classref(bez_cls, bpay)
            ebody = struct.pack(">ddH", pos, gain, 1) + bobj
        eobj = ehdr + struct.pack(">Q", len(ebody)) + ebody
        parts.append(eobj)
        cur += len(eobj)
    return b"".join(parts), ev_cls, bez_cls


def build_volume_curve_node(
    points: Sequence[CprVolumeCurvePoint],
    base_offset: int,
    ctx: ArchClassContext,
) -> tuple[bytes, ArchClassContext]:
    """Encode a complete ``VolumeCurveDataNode v0`` at *base_offset*."""
    if ctx.volcurve_node_class_off is None:
        hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("VolumeCurveDataNode") + struct.pack(">H", 0)
        node_cls = base_offset
    else:
        hdr = struct.pack(">Q", 0x8000000000000000 | ctx.volcurve_node_class_off)
        node_cls = ctx.volcurve_node_class_off
    prefix24 = b"\x00" * 8 + struct.pack(">QQ", ctx.tempo_ref, ctx.sig_ref)
    pts_off = base_offset + len(hdr) + 8 + len(prefix24)
    pts_bytes, ev_cls, bez_cls = build_volume_curve_points_bytes(
        points,
        pts_off,
        volcurve_ev_class_off=ctx.volcurve_ev_class_off,
        volcurve_bezier_class_off=ctx.volcurve_bezier_class_off,
    )
    body = prefix24 + pts_bytes
    updated = replace(
        ctx,
        volcurve_node_class_off=node_cls,
        volcurve_ev_class_off=ev_cls,
        volcurve_bezier_class_off=bez_cls,
    )
    return hdr + struct.pack(">Q", len(body)) + body, updated


def build_audio_event_object(
    event: AudioEventBlueprint,
    base_offset: int,
    ctx: ArchClassContext,
) -> tuple[bytes, int | None, ArchClassContext]:
    """Encode one ``MAudioEvent v6`` at *base_offset*.

    Returns ``(event_bytes, newly_defined_clip_ref_or_None, updated_ctx)``.
    """
    lin_gain = _validate_event_blueprint(event)
    if ctx.maudio_ev_class_off is None:
        ev_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MAudioEvent") + struct.pack(">H", 6)
        new_ev_class_off = base_offset
    else:
        ev_hdr = struct.pack(">Q", 0x8000000000000000 | ctx.maudio_ev_class_off)
        new_ev_class_off = ctx.maudio_ev_class_off
    ev_pay_off = base_offset + len(ev_hdr) + 8
    flags = 0x0002 if event.muted else 0x0000
    prefix26 = struct.pack(">Hddd", flags, float(event.start_ticks), float(event.length_ticks), float(event.offset_ticks))

    fn_class, mf_class, ml_class = ctx.fnpath_class_off, ctx.mfade_class_off, ctx.mlinear_interp_class_off
    new_clip_ref: int | None = None
    if event.clip is not None:
        clip_bytes, new_clip_ref, fn_class = build_audio_clip_object(
            event.clip, ev_pay_off + 26, tempo_ref=ctx.tempo_ref, sig_ref=ctx.sig_ref, fnpath_class_off=fn_class
        )
    else:
        assert event.shared_clip_ref is not None
        clip_bytes = struct.pack(">Q", event.shared_clip_ref)

    after_clip_off = ev_pay_off + 26 + len(clip_bytes) + 8
    if event.fade_in_ticks > 0.0:
        fade_in_bytes, mf_class, ml_class = _build_fade_object(
            event.fade_in_ticks, after_clip_off, is_fade_in=True, mfade_class_off=mf_class, mlinear_class_off=ml_class
        )
    else:
        fade_in_bytes = b"\x00" * 8
    after_fi_off = after_clip_off + len(fade_in_bytes)
    if event.fade_out_ticks > 0.0:
        fade_out_bytes, mf_class, ml_class = _build_fade_object(
            event.fade_out_ticks, after_fi_off, is_fade_in=False, mfade_class_off=mf_class, mlinear_class_off=ml_class
        )
    else:
        fade_out_bytes = b"\x00" * 8

    head_before_vc = (
        prefix26
        + clip_bytes
        + struct.pack(">Q", 1)
        + fade_in_bytes
        + fade_out_bytes
        + b"\x00" * 8
        + encode_arch_bom(event.event_name)
        + struct.pack(">If", 0, lin_gain)
        + b"\x00" * 6
    )
    mid_ctx = replace(
        ctx,
        maudio_ev_class_off=new_ev_class_off,
        mfade_class_off=mf_class,
        mlinear_interp_class_off=ml_class,
        fnpath_class_off=fn_class,
    )
    vol_curve, updated_ctx = build_volume_curve_node(event.volume_curve, ev_pay_off + len(head_before_vc), mid_ctx)
    body = head_before_vc + vol_curve
    return ev_hdr + struct.pack(">Q", len(body)) + body, new_clip_ref, updated_ctx


def clip_dedup_key(clip: AudioClipBlueprint) -> tuple[str, str, int, float, int, int]:
    """Canonical deduplication key for shared ``PAudioClip`` references."""
    return (
        clip.wav_filename,
        ensure_trailing_sep(clip.wav_dir),
        clip.frames,
        float(clip.sample_rate),
        clip.bit_depth,
        clip.channels,
    )


def build_audio_track_event(
    spec: AudioTrackBlueprint,
    events: Sequence[AudioEventBlueprint],
    base_offset: int,
    ctx: ArchClassContext,
    *,
    known_clip_refs: dict[tuple[str, str, int, float, int, int], int] | None = None,
    pan_law_code: int = 6,
) -> tuple[bytes, int, list[tuple[str, int]], ArchClassContext]:
    """Encode an ``MAudioTrackEvent v1`` with its ``MAudioEvent`` list at *base_offset*.

    Automatically deduplicates repeated ``AudioClipBlueprint`` references (e.g. Strip Silence
    subclips) into shared 8-byte ``PAudioClip`` back-references.
    Returns ``(track_bytes, track_obj_ref, new_pool_clips, updated_ctx)``.
    """
    if ctx.maudiotrack_ev_class_off is None:
        ev_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MAudioTrackEvent") + struct.pack(">H", 1)
        te_class_off = base_offset
    else:
        ev_hdr = struct.pack(">Q", 0x8000000000000000 | ctx.maudiotrack_ev_class_off)
        te_class_off = ctx.maudiotrack_ev_class_off

    track_ref = base_offset + len(ev_hdr)
    pay_off = track_ref + 8
    prefix26 = struct.pack(">Hddd", 1 if spec.selected else 0, 0.0, _DEFAULT_TIMELINE_TICKS, 0.0)

    ml_hdr_len = _arch_header_len(ctx.mlistnode_class_off, (("MListNode", 0),))
    ml_class_off = ctx.mlistnode_class_off if ctx.mlistnode_class_off is not None else (pay_off + 26)
    ml_pay_off = pay_off + 26 + ml_hdr_len
    ml_prefix = encode_arch_bom(spec.name) + struct.pack(">IQQI", 0, ctx.tempo_ref, ctx.sig_ref, len(events))
    cur_ev_off = ml_pay_off + len(ml_prefix)
    cur_ctx = replace(ctx, maudiotrack_ev_class_off=te_class_off, mlistnode_class_off=ml_class_off)
    clip_cache = known_clip_refs if known_clip_refs is not None else {}
    ev_blobs: list[bytes] = []
    pool_clips: list[tuple[str, int]] = []
    for ev_bp in events:
        eff_ev = ev_bp
        if ev_bp.clip is not None and ev_bp.shared_clip_ref is None:
            ckey = clip_dedup_key(ev_bp.clip)
            if ckey in clip_cache:
                eff_ev = replace(ev_bp, clip=None, shared_clip_ref=clip_cache[ckey])
        eb, clip_ref, cur_ctx = build_audio_event_object(eff_ev, cur_ev_off, cur_ctx)
        ev_blobs.append(eb)
        if clip_ref is not None and eff_ev.clip is not None:
            clip_cache[clip_dedup_key(eff_ev.clip)] = clip_ref
            pool_clips.append((eff_ev.clip.clip_name, clip_ref))
        cur_ev_off += len(eb)
    ml_obj = _arch_obj_or_ref(ctx.mlistnode_class_off, (("MListNode", 0),), ml_prefix + b"".join(ev_blobs))

    props = (
        struct.pack(">I", 1) + b"braF" + struct.pack(">Hq", 0x0001, _validate_nonneg_i64(spec.color_index, "color_index"))
        if spec.color_index is not None
        else struct.pack(">I", 0)
    )
    track_payload = build_minimal_maudio_track_payload(spec, pan_law_code=pan_law_code)
    mt_off = pay_off + 26 + len(ml_obj) + len(props)
    mt_obj = _arch_obj_or_ref(cur_ctx.maudiotrack_class_off, (("MAudioTrack", 0),), track_payload)
    mt_class_off = cur_ctx.maudiotrack_class_off if cur_ctx.maudiotrack_class_off is not None else mt_off

    auto_node, updated_ctx = _encode_track_automation(spec, mt_off + len(mt_obj) + 12, replace(cur_ctx, maudiotrack_class_off=mt_class_off))
    body = prefix26 + ml_obj + props + mt_obj + struct.pack(">IQ", spec.height_px, 0) + auto_node + struct.pack(">Q", 0)
    return ev_hdr + struct.pack(">Q", len(body)) + body, track_ref, pool_clips, updated_ctx


def _encode_track_automation(
    spec: AudioTrackBlueprint | DeviceTrackBlueprint,
    auto_off: int,
    ctx: ArchClassContext,
) -> tuple[bytes, ArchClassContext]:
    auto_ctx = AutomationClassOffsets(
        tempo_ref=ctx.tempo_ref,
        sig_ref=ctx.sig_ref,
        mautonode_class_off=ctx.mautonode_class_off,
        mautotrack_ev_class_off=ctx.mautotrack_ev_class_off,
        mautolist_class_off=ctx.mautolist_class_off,
        mautotrack_class_off=ctx.mautotrack_class_off,
        mparamevent_class_off=ctx.mparamevent_class_off,
        bezier_class_off=ctx.volcurve_bezier_class_off,
    )
    node_bytes, next_auto = build_automation_node_bytes(
        spec.automation_lanes,
        expanded=spec.automation_expanded,
        root_read=spec.automation_root_read,
        root_write=spec.automation_root_write,
        base_offset=auto_off,
        ctx=auto_ctx,
    )
    updated = replace(
        ctx,
        mautonode_class_off=next_auto.mautonode_class_off,
        mautotrack_ev_class_off=next_auto.mautotrack_ev_class_off,
        mautolist_class_off=next_auto.mautolist_class_off,
        mautotrack_class_off=next_auto.mautotrack_class_off,
        mparamevent_class_off=next_auto.mparamevent_class_off,
        volcurve_bezier_class_off=next_auto.bezier_class_off,
    )
    return node_bytes, updated


def build_device_track_event(
    spec: DeviceTrackBlueprint,
    base_offset: int,
    ctx: ArchClassContext,
    *,
    pan_law_code: int = 6,
) -> tuple[bytes, int, ArchClassContext]:
    """Encode an ``MDeviceTrackEvent v0`` (Group Channel, FX Channel, or VCA Fader) at *base_offset*.

    Returns ``(track_bytes, track_obj_ref, updated_ctx)``.
    """
    if ctx.mdevicetrack_ev_class_off is None:
        ev_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MDeviceTrackEvent") + struct.pack(">H", 0)
        dev_cls = base_offset
    else:
        ev_hdr = struct.pack(">Q", 0x8000000000000000 | ctx.mdevicetrack_ev_class_off)
        dev_cls = ctx.mdevicetrack_ev_class_off
    track_ref = base_offset + len(ev_hdr)
    pay_off = track_ref + 8
    prefix26 = struct.pack(">Hddd", 1 if spec.selected else 0, 0.0, _DEFAULT_TIMELINE_TICKS, 0.0)
    ml_off = pay_off + 26
    ml_class_off = ctx.mlistnode_class_off if ctx.mlistnode_class_off is not None else ml_off
    ml_obj = _arch_obj_or_ref(
        ctx.mlistnode_class_off,
        (("MListNode", 0),),
        encode_arch_bom(spec.name.strip()) + struct.pack(">IQQI", 0, ctx.tempo_ref, ctx.sig_ref, 0),
    )
    props = (
        struct.pack(">I", 1) + b"braF" + struct.pack(">Hq", 0x0001, _validate_nonneg_i64(spec.color_index, "color_index"))
        if spec.color_index is not None
        else struct.pack(">I", 0)
    )
    mt_payload = build_device_track_payload(spec, pan_law_code=pan_law_code)
    mt_off = ml_off + len(ml_obj) + len(props)
    mt_class_off = ctx.mtrack_class_off if ctx.mtrack_class_off is not None else mt_off
    mt_obj = _arch_obj_or_ref(ctx.mtrack_class_off, (("MTrack", 2),), mt_payload)
    base_ctx = replace(ctx, mdevicetrack_ev_class_off=dev_cls, mlistnode_class_off=ml_class_off, mtrack_class_off=mt_class_off)
    auto_node, updated = _encode_track_automation(spec, mt_off + len(mt_obj) + 12, base_ctx)
    body = prefix26 + ml_obj + props + mt_obj + struct.pack(">IQ", spec.height_px, 0) + auto_node
    return ev_hdr + struct.pack(">Q", len(body)) + body, track_ref, updated


def build_folder_track_event(
    name: str,
    children_bytes: bytes,
    child_count: int,
    ctx: ArchClassContext,
    *,
    color_index: int | None = None,
    expanded: bool = True,
    group_track_ref: int | None = None,
    height_px: int = CPR_TRACK_HEIGHT_DEFAULT_PX,
) -> tuple[bytes, int]:
    """Encode a user ``MFolderTrack v0`` wrapping pre-encoded child track blobs.

    Returns ``(folder_bytes, rel_folder_obj_ref)``.
    """
    if not isinstance(expanded, bool):
        raise CprValidationError(f"Folder expanded flag must be bool, got {expanded!r}")
    if isinstance(height_px, bool) or not isinstance(height_px, int) or not (1 <= height_px <= 0xFFFFFFFF):
        raise CprValidationError(f"Folder {name!r} height_px must be an int in [1, 0xFFFFFFFF], got {height_px!r}")
    folder_chain = (("MTrackEvent", 2), ("MFolderTrack", 0))
    tl_chain = (("MListNode", 0), ("MDataNode", 0), ("MTrackList", 0))
    prefix26 = struct.pack(">Hddd", 0, 0.0, 600.0, 0.0)
    sub_tl_body = encode_arch_bom(name) + struct.pack(">IdHI", 1, 1.0, 0, child_count) + children_bytes
    sub_tl = _arch_obj_or_ref(ctx.mtracklist_class_off, tl_chain, sub_tl_body)
    props_list: list[bytes] = []
    if color_index is not None:
        props_list.append(b"braF" + struct.pack(">Hq", 0x0001, _validate_nonneg_i64(color_index, "color_index")))
    props_list.append(b"dpxE" + struct.pack(">HQ", 0x0001, 1 if expanded else 0))
    props_list.append(b"oloS" + struct.pack(">HQ", 0x0001, 0))
    if group_track_ref is not None:
        props_list.append(b"tGgF" + struct.pack(">HQ", 0x0012, _validate_nonneg_i64(group_track_ref, "group_track_ref")))
    prop_bag = struct.pack(">I", len(props_list)) + b"".join(props_list)
    tail = _arch_obj_or_ref(ctx.mtrack_class_off, (("MTrack", 2),), struct.pack(">HQ", 2, 0)) + struct.pack(">I", height_px) + b"\x00" * 16
    folder_bytes = _arch_obj_or_ref(ctx.mfolder_class_off, folder_chain, prefix26 + sub_tl + prop_bag + tail)
    rel_obj_ref = _arch_header_len(ctx.mfolder_class_off, folder_chain) - 8
    return folder_bytes, rel_obj_ref


def folder_children_start_offset(folder_base_offset: int, folder_name: str, ctx: ArchClassContext) -> int:
    """Return the exact byte offset where child 0 begins inside a ``build_folder_track_event``."""
    folder_hdr_len = _arch_header_len(ctx.mfolder_class_off, (("MTrackEvent", 2), ("MFolderTrack", 0)))
    tl_hdr_len = _arch_header_len(ctx.mtracklist_class_off, (("MListNode", 0), ("MDataNode", 0), ("MTrackList", 0)))
    return folder_base_offset + folder_hdr_len + 26 + tl_hdr_len + len(encode_arch_bom(folder_name)) + 18
