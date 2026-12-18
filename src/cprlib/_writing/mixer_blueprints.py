"""Mixer-channel, Group/FX/VCA track, SendFolder, InsertFolder, and ChannelLink blueprints (L2W)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
import struct
from typing import Literal

from .._core.codec import encode_ascii_name
from .._core.format_tables import PAN_LAW_AUDIO_COMPONENT_MAP
from .._core.models import CprRecord, CprValidationError
from .._core.units import (
    CPR_TRACK_HEIGHT_DEFAULT_PX,
    CPR_VOLUME_UNITY_RAW,
    db_to_pre_gain_raw,
    pan_to_panner_blob,
)
from .automation import ResolvedAutomationLane
from .blueprint_helpers import (
    I64_MAX as _I64_MAX,
    rec_blob as _rblob,
    rec_f64 as _rf64,
    rec_i64 as _ri64,
    rec_i64_arr as _ri64_arr,
    rec_obj as _robj,
    rec_record_arr as _rrec_arr,
    rec_str as _rstr,
    rec_str_arr as _rstr_arr,
    validate_nonneg_i64 as _validate_nonneg_i64,
    validate_pan as _validate_pan,
    validate_pre_gain_db as _validate_pre_gain_db,
    validate_volume_db as _validate_volume_db,
)
from .records import serialize_record_sequence

_HEX32_RE = re.compile(r"^[0-9A-F]{32}$")
_DEVICE_CHANNEL_TAGS: dict[str, tuple[int, int, int]] = {
    # kind -> (Type code, VST Multitrack channel_tag, OwnInputBus Bus Type)
    "group": (2, 4, 14),
    "fx": (6, 5, 17),
    "vca": (19, 9, 0),
}


@dataclass(frozen=True)
class SendBlueprint:
    """Parameters for encoding one populated slot inside a channel's ``SendFolder``."""

    slot_index: int
    destination_bus_uid: int
    level_db: float = 0.0
    enabled: bool = True
    pre_fader: bool = False
    pan: float = 0.0


@dataclass(frozen=True)
class InsertBlueprint:
    """Parameters for encoding one populated VST3 slot inside a channel's ``InsertFolder``."""

    slot_index: int
    plugin_name: str
    plugin_uid: str
    active: bool = True
    audio_input_count: int = 1
    audio_output_count: int = 1
    input_arrangements: tuple[tuple[int, ...], ...] = ()
    output_arrangements: tuple[tuple[int, ...], ...] = ()
    audio_component: bytes = b""
    edit_controller: bytes = b""
    instance_index: int = 0
    bypass_tag: int | None = None


@dataclass(frozen=True)
class LinkGroupBlueprint:
    """Parameters for one entry in ``Devices -> Mixer -> ChannelLink/groups``."""

    group_id: str
    name: str
    includes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MasterChannelBlueprint:
    """Optional customization for ``Devices -> VST Mixer -> Output Channels[0]`` (``Stereo Out``)."""

    volume_db: float = 0.0
    pre_gain_db: float = 0.0
    phase_invert: bool = False
    muted: bool = False
    inserts: tuple[InsertBlueprint, ...] = ()


@dataclass(frozen=True)
class DeviceTrackBlueprint:
    """Parameters for encoding a Group Channel (``Type=2``), FX Channel (``Type=6``), or VCA Fader (``Type=19``)."""

    kind: Literal["group", "fx", "vca"]
    name: str
    id_string: str
    runtime_id: int
    bus_uid: int = 0
    recorder_bus_uid: int = 0
    channels: int = 2
    volume_db: float = 0.0
    pre_gain_db: float = 0.0
    phase_invert: bool = False
    pan: float = 0.0
    muted: bool = False
    output_bus_uid: int = 154
    output_bus_enabled: bool = True
    color_index: int | None = None
    vca_group: str | None = None
    vca_controls_group: str | None = None
    inserts: tuple[InsertBlueprint, ...] = ()
    sends: tuple[SendBlueprint, ...] = ()
    selected: bool = False
    automation_lanes: tuple[ResolvedAutomationLane, ...] = ()
    automation_expanded: bool = False
    automation_root_read: bool = False
    automation_root_write: bool = False
    height_px: int = CPR_TRACK_HEIGHT_DEFAULT_PX


def _arr_pair(ch_tuple: tuple[int, ...]) -> tuple[CprRecord, CprRecord]:
    return (
        _robj("Input Arrangement", (_ri64_arr("Type", ch_tuple),)),
        _robj("Output Arrangement", (_ri64_arr("Type", ch_tuple),)),
    )


def normalize_vst3_uid(raw_uid: str) -> str:
    """Validate and normalize a VST3 FUID/GUID to a 32-character uppercase hex string."""
    if not isinstance(raw_uid, str):
        raise CprValidationError(f"VST3 plugin_uid must be a string, got {raw_uid!r}")
    cleaned = raw_uid.strip().strip("{}").replace("-", "").upper()
    if not _HEX32_RE.match(cleaned):
        raise CprValidationError(f"VST3 plugin_uid must be a 32-char hex GUID, got {raw_uid!r}")
    return cleaned


def build_panner_record(pan: float, runtime_id: int, *, pan_law_code: int = 6) -> CprRecord:
    """Build a Standard Balance ``Panner`` named-record object."""
    p_val = _validate_pan(pan)
    law_val = PAN_LAW_AUDIO_COMPONENT_MAP.get(pan_law_code, 4)
    template = struct.pack("<ffIII", 0.5, 0.5, law_val, 2, 0)
    blob = pan_to_panner_blob(p_val, template_blob=template)
    return _robj(
        "Panner",
        (
            _rstr("Plugin Name", "Standard Panner"),
            _ri64("Audio Input Count", 1),
            _ri64("Audio Output Count", 1),
            _ri64("Event Input Count", 0),
            _ri64("Event Output Count", 0),
            _rblob("audioComponent", blob),
            _rblob("editController", b""),
            _ri64("Version", 1),
            _ri64("Editor Size Count", 0),
            _ri64("Active", 1),
            _rstr("IDString", "Panner", bom=False),
            _rstr("Bay Program", ""),
            _ri64("RuntimeID", runtime_id),
        ),
    )


def _build_patcher_record(speakers: tuple[int, ...]) -> CprRecord:
    prev_out = tuple(
        (
            _ri64("Prev Output Speaker Type", spk),
            _rrec_arr(
                "Prev Output Connection",
                ((_ri64("ID", 0), _ri64("Arrangement Index", 0), _ri64("Speaker Type", spk)),),
            ),
        )
        for spk in speakers
    )
    in_conns = tuple(
        (
            _ri64("Input Speaker Type", spk),
            _rrec_arr(
                "Input Connection",
                ((_ri64("ID", 0), _ri64("Arrangement Index", 0), _ri64("Speaker Type", spk)),),
            ),
        )
        for spk in speakers
    )
    return _robj("Patcher", (_rrec_arr("Prev Output Connections", prev_out), _rrec_arr("Input Connections", in_conns)))


def _validate_arrangements(
    arrs: tuple[tuple[int, ...], ...],
    expected: int,
    label: str,
) -> tuple[tuple[int, ...], ...]:
    if not isinstance(arrs, tuple) or len(arrs) != expected:
        raise CprValidationError(f"{label} must contain {expected} bus arrangement(s), got {arrs!r}")
    out: list[tuple[int, ...]] = []
    for row in arrs:
        if not isinstance(row, tuple) or not row:
            raise CprValidationError(f"{label} arrangement entry must be a non-empty tuple of speaker codes, got {row!r}")
        for code in row:
            _validate_nonneg_i64(code, f"{label} speaker code")
        out.append(row)
    return tuple(out)


def _build_insert_slot_group(
    ins: InsertBlueprint,
    *,
    channels: int,
    slot_rid: int,
    plugin_rid: int,
) -> tuple[CprRecord, ...]:
    if not isinstance(ins.plugin_name, str) or not ins.plugin_name.strip():
        raise CprValidationError(f"Insert plugin_name must be non-empty, got {ins.plugin_name!r}")
    if not isinstance(ins.active, bool):
        raise CprValidationError(f"Insert active flag must be bool, got {ins.active!r}")
    if isinstance(ins.audio_input_count, bool) or not isinstance(ins.audio_input_count, int) or ins.audio_input_count < 1:
        raise CprValidationError(f"Insert audio_input_count must be >= 1, got {ins.audio_input_count!r}")
    if isinstance(ins.audio_output_count, bool) or not isinstance(ins.audio_output_count, int) or ins.audio_output_count < 1:
        raise CprValidationError(f"Insert audio_output_count must be >= 1, got {ins.audio_output_count!r}")
    if not isinstance(ins.audio_component, bytes) or not isinstance(ins.edit_controller, bytes):
        raise CprValidationError("Insert audio_component and edit_controller must be bytes")
    inst_idx = _validate_nonneg_i64(ins.instance_index, "insert instance_index")
    guid = normalize_vst3_uid(ins.plugin_uid)
    ch_spk = (1, 2) if channels == 2 else (0,)
    in_arrs = (
        _validate_arrangements(ins.input_arrangements, ins.audio_input_count, f"Insert {ins.plugin_name!r} input_arrangements")
        if ins.input_arrangements
        else (ch_spk,) * ins.audio_input_count
    )
    out_arrs = (
        _validate_arrangements(ins.output_arrangements, ins.audio_output_count, f"Insert {ins.plugin_name!r} output_arrangements")
        if ins.output_arrangements
        else (ch_spk,) * ins.audio_output_count
    )
    plugin_children: list[CprRecord] = [
        _robj("Plugin UID", (_rstr("GUID", guid),)),
        _rstr("Plugin Name", ins.plugin_name.strip()),
        _ri64("Audio Input Count", ins.audio_input_count),
        _rrec_arr("Audio Input Arrangement", tuple((_ri64_arr("Type", a),) for a in in_arrs)),
        _ri64("Audio Output Count", ins.audio_output_count),
        _rrec_arr("Audio Output Arrangement", tuple((_ri64_arr("Type", a),) for a in out_arrs)),
        _ri64("Event Input Count", 0),
        _ri64("Event Output Count", 0),
        _rblob("audioComponent", ins.audio_component),
        _rblob("editController", ins.edit_controller),
        _ri64("Version", 1),
        _ri64("Editor Size Count", 0),
        _ri64("Active", 1 if ins.active else 0),
        _rstr("IDString", f"{guid}-{inst_idx}", bom=False),
        _rstr("Bay Program", ""),
    ]
    if ins.bypass_tag is not None:
        if isinstance(ins.bypass_tag, bool) or not isinstance(ins.bypass_tag, int) or not (0 <= ins.bypass_tag <= 0xFFFFFFFF):
            raise CprValidationError(f"Insert bypass_tag must be an int in [0, 0xFFFFFFFF], got {ins.bypass_tag!r}")
        plugin_children.append(_ri64("BypassTag", ins.bypass_tag))
    plugin_children.append(_ri64("RuntimeID", plugin_rid))
    plugin_obj = _robj("Plugin", tuple(plugin_children))
    return (
        _ri64("RuntimeID", slot_rid),
        _rstr("Plugin isA", "VstCtrlInternalEffect", bom=False),
        plugin_obj,
        _build_patcher_record(ch_spk),
        _ri64("WasEnableBeforeFreeze", 0),
        _ri64("State", 1),
        _ri64("SlotType", -1),
    )


def build_insert_folder_record(
    inserts: Sequence[InsertBlueprint],
    *,
    channels: int,
    base_runtime_id: int,
    slot_count: int = 16,
    separation_position: int = 14,
) -> CprRecord:
    """Build a 16-slot ``InsertFolder`` record with populated VST3 slots and empty filler slots."""
    if isinstance(channels, bool) or channels not in (1, 2):
        raise CprValidationError(f"InsertFolder channels must be 1 or 2, got {channels!r}")
    _validate_nonneg_i64(base_runtime_id, "InsertFolder base_runtime_id")
    if isinstance(slot_count, bool) or not isinstance(slot_count, int) or slot_count < 1:
        raise CprValidationError(f"InsertFolder slot_count must be >= 1, got {slot_count!r}")
    _validate_nonneg_i64(separation_position, "InsertFolder separation_position")
    by_slot: dict[int, InsertBlueprint] = {}
    for ins in inserts:
        if isinstance(ins.slot_index, bool) or not isinstance(ins.slot_index, int) or not (0 <= ins.slot_index < slot_count):
            raise CprValidationError(f"Insert slot_index must be in 0..{slot_count - 1}, got {ins.slot_index!r}")
        if ins.slot_index in by_slot:
            raise CprValidationError(f"Duplicate insert slot_index {ins.slot_index}")
        by_slot[ins.slot_index] = ins
    slots: list[tuple[CprRecord, ...]] = []
    for idx in range(slot_count):
        s_rid = base_runtime_id + 1 + idx * 2
        if idx in by_slot:
            slots.append(_build_insert_slot_group(by_slot[idx], channels=channels, slot_rid=s_rid, plugin_rid=s_rid + 1))
        else:
            slots.append((_ri64("RuntimeID", s_rid), _ri64("State", 0), _ri64("SlotType", -1)))
    return _robj(
        "InsertFolder",
        (
            _ri64("RuntimeID", base_runtime_id),
            _ri64("Bypass", 0),
            _ri64("SeparationPosition", separation_position),
            _rrec_arr("Slot", slots),
            _ri64("SummingMode", 1),
        ),
    )


def build_send_folder_record(
    sends: Sequence[SendBlueprint],
    *,
    channels: int,
    base_runtime_id: int,
    slot_count: int = 16,
    pan_law_code: int = 6,
) -> CprRecord:
    """Build a 16-slot ``SendFolder`` record with wired sends and empty filler slots."""
    if isinstance(channels, bool) or channels not in (1, 2):
        raise CprValidationError(f"SendFolder channels must be 1 or 2, got {channels!r}")
    _validate_nonneg_i64(base_runtime_id, "SendFolder base_runtime_id")
    if isinstance(slot_count, bool) or not isinstance(slot_count, int) or slot_count < 1:
        raise CprValidationError(f"SendFolder slot_count must be >= 1, got {slot_count!r}")
    by_slot: dict[int, SendBlueprint] = {}
    for snd in sends:
        if isinstance(snd.slot_index, bool) or not isinstance(snd.slot_index, int) or not (0 <= snd.slot_index < slot_count):
            raise CprValidationError(f"Send slot_index must be in 0..{slot_count - 1}, got {snd.slot_index!r}")
        if snd.slot_index in by_slot:
            raise CprValidationError(f"Duplicate send slot_index {snd.slot_index}")
        if (
            isinstance(snd.destination_bus_uid, bool)
            or not isinstance(snd.destination_bus_uid, int)
            or not (0 < snd.destination_bus_uid <= _I64_MAX)
        ):
            raise CprValidationError(
                f"Send destination_bus_uid must be in 1..{_I64_MAX}, got {snd.destination_bus_uid!r}"
            )
        if not isinstance(snd.enabled, bool) or not isinstance(snd.pre_fader, bool):
            raise CprValidationError("Send enabled and pre_fader flags must be booleans")
        by_slot[snd.slot_index] = snd
    slots: list[tuple[CprRecord, ...]] = []
    for idx in range(slot_count):
        s_rid = base_runtime_id + 1 + idx * 2
        if idx in by_slot:
            snd = by_slot[idx]
            raw_vol, anchor_db = _validate_volume_db(snd.level_db, "send level_db")
            items: list[CprRecord] = [_ri64("RuntimeID", s_rid)]
            if snd.enabled:
                items.append(_ri64("On", 1))
            if snd.pre_fader:
                items.append(_ri64("Pre", 1))
            items.extend(
                (
                    _robj("Volume", (_rf64("Value", raw_vol), _rf64("AnchorValue", anchor_db))),
                    _robj("Output", (_ri64("Value", snd.destination_bus_uid),)),
                    build_panner_record(snd.pan, s_rid + 1, pan_law_code=pan_law_code),
                    _ri64("OldOn", 0),
                )
            )
            slots.append(tuple(items))
        else:
            slots.append(
                (
                    _ri64("RuntimeID", s_rid),
                    _robj("Volume", (_rf64("Value", CPR_VOLUME_UNITY_RAW), _rf64("AnchorValue", 0.0))),
                    _robj("Output", (_ri64("Value", 0),)),
                    _ri64("OldOn", 0),
                )
            )
    return _robj(
        "SendFolder",
        (
            _ri64("RuntimeID", base_runtime_id),
            _ri64("Bypass", 0),
            _ri64("SeparationPosition", 0),
            _rrec_arr("Slot", slots),
            _ri64("SummingMode", 1),
        ),
    )


def build_link_group_entry(lg: LinkGroupBlueprint) -> tuple[str, tuple[CprRecord, ...]]:
    """Validate and encode one ``ChannelLink/groups`` record-array entry."""
    gid = lg.group_id.strip() if isinstance(lg.group_id, str) else ""
    gname = lg.name.strip() if isinstance(lg.name, str) else ""
    if not gid or not gname:
        raise CprValidationError(f"Link group requires non-empty group_id and name, got {lg!r}")
    if isinstance(lg.includes, (str, bytes)) or not isinstance(lg.includes, Sequence):
        raise CprValidationError(f"Link group includes must be a sequence of strings, got {lg.includes!r}")
    clean_inc: list[str] = []
    for item in lg.includes:
        if not isinstance(item, str) or not item.strip():
            raise CprValidationError(f"Link group includes entry must be a non-empty string, got {item!r}")
        clean_inc.append(item.strip())
    items: list[CprRecord] = [_rstr("id", gid, bom=False), _ri64("incVersion", 2)]
    if clean_inc:
        items.append(_rstr_arr("includes", clean_inc))
    items.append(_rstr("name", gname))
    return gid, tuple(items)


def build_channel_link_records(link_groups: Sequence[LinkGroupBlueprint]) -> tuple[CprRecord, ...]:
    """Build ``ChannelLinkVersion`` + ``ChannelLink`` records for ``Devices -> Mixer``."""
    if not link_groups:
        return ()
    seen_ids: set[str] = set()
    groups: list[tuple[CprRecord, ...]] = []
    for lg in link_groups:
        gid, entry = build_link_group_entry(lg)
        if gid in seen_ids:
            raise CprValidationError(f"Duplicate link group_id {gid!r}")
        seen_ids.add(gid)
        groups.append(entry)
    return (
        _ri64("ChannelLinkVersion", 1),
        _robj("ChannelLink", (_rrec_arr("groups", groups),)),
    )


def _validate_device_track(spec: DeviceTrackBlueprint) -> tuple[float, float, int, int, int]:
    if spec.kind not in _DEVICE_CHANNEL_TAGS:
        raise CprValidationError(f"Unsupported device track kind {spec.kind!r}; expected 'group', 'fx', or 'vca'")
    if not isinstance(spec.name, str) or not spec.name.strip():
        raise CprValidationError(f"Device track name must be non-empty, got {spec.name!r}")
    if not isinstance(spec.id_string, str) or not spec.id_string.strip():
        raise CprValidationError(f"Device track id_string must be non-empty, got {spec.id_string!r}")
    if isinstance(spec.channels, bool) or spec.channels not in (1, 2):
        raise CprValidationError(f"Device track {spec.name!r} channels must be 1 or 2, got {spec.channels!r}")
    for flag, lbl in (
        (spec.phase_invert, "phase_invert"),
        (spec.muted, "muted"),
        (spec.output_bus_enabled, "output_bus_enabled"),
        (spec.selected, "selected"),
    ):
        if not isinstance(flag, bool):
            raise CprValidationError(f"Device track {lbl} must be bool, got {flag!r}")
    _validate_nonneg_i64(spec.runtime_id, "runtime_id")
    if isinstance(spec.height_px, bool) or not isinstance(spec.height_px, int) or not (1 <= spec.height_px <= 0xFFFFFFFF):
        raise CprValidationError(f"Device track {spec.name!r} height_px must be an int in [1, 0xFFFFFFFF], got {spec.height_px!r}")
    if spec.color_index is not None:
        _validate_nonneg_i64(spec.color_index, "color_index")
    for raw_grp, lbl in ((spec.vca_group, "vca_group"), (spec.vca_controls_group, "vca_controls_group")):
        if raw_grp is not None and (not isinstance(raw_grp, str) or not raw_grp.strip()):
            raise CprValidationError(f"Device track {lbl} must be a non-empty string or None, got {raw_grp!r}")
    raw_vol, anchor_db = _validate_volume_db(spec.volume_db)
    type_code, ch_tag, bus_type = _DEVICE_CHANNEL_TAGS[spec.kind]
    if spec.kind != "vca":
        _validate_pre_gain_db(spec.pre_gain_db)
        _validate_pan(spec.pan)
        if isinstance(spec.bus_uid, bool) or not isinstance(spec.bus_uid, int) or spec.bus_uid <= 0:
            raise CprValidationError(f"{spec.kind} channel {spec.name!r} requires positive bus_uid, got {spec.bus_uid!r}")
        if isinstance(spec.recorder_bus_uid, bool) or not isinstance(spec.recorder_bus_uid, int) or spec.recorder_bus_uid <= 0:
            raise CprValidationError(f"{spec.kind} channel {spec.name!r} requires positive recorder_bus_uid")
        _validate_nonneg_i64(spec.output_bus_uid, "output_bus_uid")
    return raw_vol, anchor_db, type_code, ch_tag, bus_type


def _build_vca_records(spec: DeviceTrackBlueprint, raw_vol: float, anchor_db: float) -> list[CprRecord]:
    recs: list[CprRecord] = [
        _ri64("RuntimeID", spec.runtime_id),
        _robj("Name", (_rstr("String", spec.name.strip()),)),
        _ri64("Type", 19),
        _ri64("InputPhase", 0),
        _robj("Volume", (_rf64("Value", raw_vol), _rf64("AnchorValue", anchor_db))),
    ]
    if spec.muted:
        recs.append(_ri64("SoloFlag", 1))
    recs.extend(
        (
            _ri64("VUSelect", 1),
            _ri64("VURange", 0),
            _robj("Monitor", (_ri64("Value", 0), _ri64("Min", 0), _ri64("Max", 2))),
            _robj("InputBusValue", (_ri64("Value", 0),)),
            _robj("OutputBusValue", (_ri64("Value", 0),)),
            _ri64("Listen Mode", 0),
            _ri64("LinkedPanner", 1),
            _rstr("IDString", spec.id_string.strip(), bom=False),
        )
    )
    if spec.vca_controls_group:
        recs.append(_rstr("GroupToControl", spec.vca_controls_group.strip(), bom=False))
    if spec.vca_group:
        recs.append(_rstr("GroupName", spec.vca_group.strip(), bom=False))
    return recs


def _build_bus_records(
    spec: DeviceTrackBlueprint,
    raw_vol: float,
    anchor_db: float,
    type_code: int,
    bus_type: int,
    pan_law_code: int,
) -> list[CprRecord]:
    ch_tuple = (1, 2) if spec.channels == 2 else (1,)
    recs: list[CprRecord] = [
        _ri64("RuntimeID", spec.runtime_id),
        _robj("Name", (_rstr("String", spec.name.strip()),)),
        _ri64("Type", type_code),
        _robj("InputGain", (_rf64("Value", db_to_pre_gain_raw(spec.pre_gain_db)),)),
        _ri64("InputPhase", 1 if spec.phase_invert else 0),
        _robj("Volume", (_rf64("Value", raw_vol), _rf64("AnchorValue", anchor_db))),
    ]
    if spec.muted:
        recs.append(_ri64("SoloFlag", 1))
    if spec.inserts:
        recs.append(_ri64("hasAudioInserts", 1))
        recs.append(build_insert_folder_record(spec.inserts, channels=spec.channels, base_runtime_id=spec.runtime_id + 10))
    recs.extend((_ri64("hasAudioStrips", 1), _ri64("ChannelStripsPreInserts", 0)))
    if spec.sends:
        recs.append(
            build_send_folder_record(
                spec.sends, channels=spec.channels, base_runtime_id=spec.runtime_id + 60, pan_law_code=pan_law_code
            )
        )
    recs.extend(
        (
            build_panner_record(spec.pan, spec.runtime_id + 120, pan_law_code=pan_law_code),
            _ri64("VUSelect", 1),
            _ri64("VURange", 0),
            _robj("Monitor", (_ri64("Value", 0), _ri64("Min", 0), _ri64("Max", 2))),
            _robj("OwnInputBus", (_rstr("Name", spec.name.strip()), _ri64("Bus UID", spec.bus_uid), _ri64("Bus Type", bus_type), *_arr_pair(ch_tuple))),
            _robj("InputBusValue", (_ri64("Value", 0),)),
            _robj("OutputBusValue", (_ri64("Value", spec.output_bus_uid),)),
            _robj("RecorderBus", (_rstr("Name", spec.name.strip()), _ri64("Bus UID", spec.recorder_bus_uid), _ri64("Bus Type", 20), *_arr_pair(ch_tuple))),
            _ri64("FreezePosition", 13),
            _ri64("Listen Mode", 0),
            _ri64("LinkedPanner", 1),
            _rstr("IDString", spec.id_string.strip(), bom=False),
            _robj("outputBusEnable", (_ri64("Value", 1 if spec.output_bus_enabled else 0), _ri64("Min", 0), _ri64("Max", 1))),
        )
    )
    if spec.vca_group:
        recs.append(_rstr("GroupName", spec.vca_group.strip(), bom=False))
    return recs


def validate_master_channel(master: MasterChannelBlueprint) -> tuple[float, float, float]:
    """Validate *master* and return ``(raw_volume, anchor_db, pre_gain_db)``."""
    if not isinstance(master.phase_invert, bool) or not isinstance(master.muted, bool):
        raise CprValidationError("Master channel phase_invert and muted flags must be booleans")
    raw_vol, anchor_db = _validate_volume_db(master.volume_db, "master volume_db")
    pre_db = _validate_pre_gain_db(master.pre_gain_db)
    return raw_vol, anchor_db, pre_db


def build_device_track_payload(spec: DeviceTrackBlueprint, *, pan_law_code: int = 6) -> bytes:
    """Build an ``MTrack v2`` payload for a Group (``Type=2``), FX (``Type=6``), or VCA (``Type=19``) channel."""
    raw_vol, anchor_db, type_code, ch_tag, bus_type = _validate_device_track(spec)
    recs = (
        _build_vca_records(spec, raw_vol, anchor_db)
        if spec.kind == "vca"
        else _build_bus_records(spec, raw_vol, anchor_db, type_code, bus_type, pan_law_code)
    )
    prefix = struct.pack(">H", 1) + encode_ascii_name("VST Multitrack") + struct.pack(">II", ch_tag, 0xFFFEA4C8)
    return prefix + struct.pack(">I", len(recs)) + serialize_record_sequence(recs)
