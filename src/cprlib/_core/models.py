"""Domain models, AST nodes, diagnostic reports, and exceptions for ``cprlib`` (L0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


class CprError(Exception):
    """Base exception for all ``cprlib`` errors."""


class CprValidationError(CprError, ValueError):
    """Raised when caller inputs or invariant checks fail validation."""


class CprNotFoundError(CprValidationError, KeyError):
    """Raised when a requested track, channel, clip, or record does not exist."""

    def __str__(self) -> str:
        return Exception.__str__(self)


class CprUnsupportedVersionError(CprError, ValueError):
    """Raised when a ``.cpr`` file uses an unsupported legacy Cubase/Nuendo format."""


class CprCorruptFileError(CprError, RuntimeError):
    """Raised when a ``.cpr`` binary payload is truncated, malformed, or invalid."""


@dataclass(frozen=True)
class CprSection:
    """Top-level ``ROOT`` or ``ARCH`` binary section inside a ``.cpr`` container."""

    tag: str
    offset: int
    header_size: int
    payload_offset: int
    payload_size: int
    root_name: str = ""
    root_class: str = ""

    @property
    def end_offset(self) -> int:
        return self.payload_offset + self.payload_size


@dataclass(frozen=True)
class CprAppVersion:
    """Structured application version parsed from the ``Version`` / ``PAppVersion`` section."""

    app_name: str
    version: str
    build_date: str = ""
    build_number: int | None = None
    platform: str = ""
    encoding: str = ""
    locale: str = ""

    @property
    def display(self) -> str:
        ver = self.version.removeprefix("Version ").strip()
        return f"{self.app_name} {ver}".strip()


@dataclass(frozen=True)
class CprSessionSettings:
    """Project-level settings decoded from ``PArrangeSetup`` and ``Metadata``."""

    sample_rate: float | None = None
    bit_depth: int | None = None
    sample_format: str | None = None
    pan_law_code: int | None = None
    pan_law_label: str | None = None
    frame_rate_code: int | None = None
    frame_rate_label: str | None = None
    project_start_sec: float | None = None
    project_duration_sec: float | None = None
    time_signature: tuple[int, int] | None = None
    tempo_bpm: float | None = None
    record_file_type: str | None = None
    author: str | None = None
    project_name: str | None = None


@dataclass(frozen=True)
class CprContainerCheckResult:
    """Integrity verification report for a ``.cpr`` container's framing and section lengths."""

    ok: bool
    magic: str
    declared_size: int
    actual_payload_size: int
    section_count: int
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class CprHeaderInfo:
    """Parsed outer framing metadata for a Cubase/Nuendo ``.cpr`` file."""

    magic: str
    declared_size: int
    is_64bit: bool
    form_tag: str = ""
    app_version: str | None = None
    app_version_info: CprAppVersion | None = None
    sections: tuple[CprSection, ...] = ()


@dataclass(frozen=True)
class CprRecord:
    """Typed AST node for Steinberg's big-endian recursive named-record grammar.

    ``type_code`` values:
      - ``1``: signed 64-bit integer (``int``)
      - ``4``: 64-bit IEEE-754 float (``float``)
      - ``8``: string record (``str``), preserving wire variant via ``string_encoding``
        (``"bom"``, ``"plain_nul"``, or ``"empty"``)
      - ``2``: container selected by ``subtype_code``:
        - ``0x0002``: ``tuple[int, ...]``
        - ``0x0004``: ``tuple[str, ...]``
        - ``0x0005``: ``tuple[tuple[CprRecord, ...], ...]`` (record-group array)
        - ``0x0006``: ``tuple[CprRecord, ...]`` (named child object)
        - ``0x0007``: ``bytes`` (raw binary blob)
        - ``0x0014``: ``tuple[CprRecord, ...]`` with ``class_name``, ``class_flags``, ``uid``
        - ``0x00C9``: ``tuple[CprRecord | None, ...]`` (instance array)
    """

    name: str
    type_code: int
    value: Any
    subtype_code: int | None = None
    offset: int = 0
    end_offset: int = 0
    class_name: str | None = None
    class_flags: int = 0
    uid: int = 0
    trailing_bom_flags: tuple[bool, ...] = ()
    string_encoding: Literal["bom", "plain_nul", "empty"] = "bom"


@dataclass(frozen=True)
class CprEqBand:
    """One band of Cubase's 4-band built-in Channel EQ."""

    index: int
    enabled: bool = False
    type_code: int | None = None
    gain_db: float | None = None
    freq_hz: float | None = None
    q_raw: float | None = None


@dataclass(frozen=True)
class CprPreFilter:
    """Built-in mixer Pre section Low-Cut (HPF) and High-Cut (LPF) filter settings."""

    low_cut_enabled: bool = False
    low_cut_freq_hz: float = 20.0
    low_cut_slope_db: int = 12
    high_cut_enabled: bool = False
    high_cut_freq_hz: float = 20000.0
    high_cut_slope_db: int = 12
    bypassed: bool = False


@dataclass(frozen=True)
class CprDirectRoutingSlot:
    """One Direct Routing destination slot (index 0 = Main Output Slot 1; 1..7 = Slots 2..8)."""

    slot_index: int
    enabled: bool = False
    destination_uid: int | None = None
    destination_name: str | None = None


@dataclass(frozen=True)
class CprDirectRouting:
    """Channel Direct Routing configuration (up to 8 post-fader output destinations + summing mode)."""

    summing_mode: bool = False
    bypassed: bool = False
    slots: tuple[CprDirectRoutingSlot, ...] = ()


@dataclass(frozen=True)
class CprCurveBezier:
    """Rational quadratic Bézier segment curvature shared by Event Volume Curves and Track Automation."""

    ctrl_x: float
    ctrl_y: float
    weight: float = 1.0


CprVolumeCurveBezier = CprCurveBezier


@dataclass(frozen=True)
class CprVolumeCurvePoint:
    """One breakpoint on an audio event's dynamic Event Volume Curve (``VolumeCurveEvent``)."""

    position_samples: float
    gain_linear: float
    gain_db: float | None = None
    position_sec: float | None = None
    bezier: CprCurveBezier | None = None


@dataclass(frozen=True)
class CprChannelEq:
    """Built-in 4-band Channel EQ state."""

    bypass: bool = False
    bands: tuple[CprEqBand, ...] = ()
    id_string: str | None = None


@dataclass(frozen=True)
class CprInsert:
    """One populated VST3 insert slot parsed from a mixer channel's ``InsertFolder``."""

    slot_index: int
    plugin_name: str
    plugin_uid: str | None = None
    active: bool = True
    bypassed: bool = False
    post_fader: bool = False
    bypass_tag: int | None = None
    audio_input_count: int = 0
    audio_output_count: int = 0
    state_size: int = 0
    state_sha256: str | None = None
    controller_state_size: int = 0
    state_format: str = "unknown"
    id_string: str | None = None
    program_name: str = ""


@dataclass(frozen=True)
class CprSlotATrimInfo:
    """Decoded gain-trim inspection result for a channel's Slot 1 (Slot A) insert."""

    channel_index: int
    channel_name: str
    slot_index: int
    plugin_id: str
    plugin_name: str
    plugin_uid: str | None
    gain_db: float | None
    active: bool
    bypassed: bool
    is_clean_trim: bool
    source: str = "vst3_insert"


@dataclass(frozen=True)
class CprSend:
    """One send slot parsed from a mixer channel's ``SendFolder``."""

    slot_index: int
    enabled: bool
    pre_fader: bool = False
    level_db: float | None = None
    level_raw: float | None = None
    destination_id: int | str | None = None
    destination_name: str | None = None


@dataclass(frozen=True)
class CprLinkGroup:
    """MixConsole Link Group parsed from ``Devices`` ``ChannelLink/groups``."""

    group_id: str
    name: str
    includes: tuple[str, ...] = ()
    member_channel_indices: tuple[int, ...] = ()
    vca_channel_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class CprRoutingNode:
    """Node in a project's audio signal-flow routing graph."""

    node_id: str
    name: str
    kind: str
    channel_width: int = 0
    bus_uid: int | None = None


@dataclass(frozen=True)
class CprRoutingEdge:
    """Directed audio routing edge (main output, direct routing, or send) between two :class:`CprRoutingNode`s."""

    source_id: str
    target_id: str
    kind: str  # "main" | "direct" | "send"
    enabled: bool = True
    pre_fader: bool = False
    level_db: float | None = None


@dataclass(frozen=True)
class CprRoutingGraph:
    """Directed signal-flow graph of channels, busses, and sends."""

    nodes: tuple[CprRoutingNode, ...] = ()
    edges: tuple[CprRoutingEdge, ...] = ()


@dataclass(frozen=True)
class CprColorEntry:
    """One palette slot from the project's ``UColorSet`` (``Event Colors``)."""

    index: int
    name: str
    argb_hex: str
    rgb_hex: str


@dataclass(frozen=True)
class CprFolderNode:
    """Hierarchical folder node built from ``MFolderTrack`` / ``MTrackList`` nesting.

    ``group_track_index`` and ``group_channel_index`` identify the resolved Group Channel
    track/channel when present (via ``tGgF`` link or same-name direct child fallback) and
    may be ``None`` even when ``has_group_channel`` is ``True`` if a link target is unresolved.
    """

    name: str
    folder_path: tuple[str, ...]
    is_system: bool = False
    has_group_channel: bool = False
    track_indices: tuple[int, ...] = ()
    children: tuple[CprFolderNode, ...] = ()
    group_track_index: int | None = None
    group_channel_index: int | None = None
    height_px: int = 0
    height_rows: float = 0.0


@dataclass(frozen=True)
class CprChannel:
    """Mixer channel strip extracted from a ``.cpr`` project."""

    index: int
    name: str
    volume_db: float | None = None
    volume_linear: float | None = None
    volume_raw: float | None = None
    pan: float | None = None
    pan_left: float | None = None
    pan_right: float | None = None
    eq: CprChannelEq | None = None
    inserts: tuple[CprInsert, ...] = ()
    inserts_bypassed: bool = False
    inserts_separation_position: int = 14
    sends: tuple[CprSend, ...] = ()
    offset: int = 0
    channel_type_code: int | None = None
    channel_type: str = "unknown"
    channel_width: int = 0
    id_string: str | None = None
    bus_uid: int | None = None
    output_bus_self_uid: int | None = None
    input_bus_uid: int | None = None
    output_bus_uid: int | None = None
    input_bus_name: str | None = None
    output_bus_name: str | None = None
    output_bus_enabled: bool = True
    direct_routing: CprDirectRouting | None = None
    pre_gain_db: float | None = None
    pre_filter: CprPreFilter | None = None
    phase_invert: bool = False
    muted: bool = False
    soloed: bool = False
    vca_group: str | None = None
    vca_controls_group: str | None = None
    section_name: str = ""


@dataclass(frozen=True)
class CprPoolClip:
    """Audio Pool clip definition mapping clip IDs/names to source media files."""

    clip_id: int | None
    name: str | None
    filename: str | None
    tempo_a: float | None = None
    tempo_b: float | None = None
    offset: int = 0
    directory: str | None = None
    orig_directory: str | None = None
    file_type: str | None = None
    sample_rate: float | None = None
    bit_depth: int | None = None
    channels: int | None = None
    length_samples: int | None = None
    follow_tempo: bool = False
    clip_ref: int | None = None


@dataclass(frozen=True)
class CprAudioEvent:
    """Single audio event on an arrangement track."""

    clip_name: str | None
    source_file: str | None
    pool_clip_id: int | None
    position_ticks: float
    position_sec: float | None
    length_samples: float
    length_sec: float
    source_offset_samples: float
    source_offset_sec: float
    gain_linear: float | None = None
    gain_db: float | None = None
    has_fade_in: bool = False
    has_fade_out: bool = False
    offset: int = 0
    length_ticks: float | None = None
    source_offset_ticks: float | None = None
    muted: bool = False
    fade_in_ticks: float | None = None
    fade_in_sec: float | None = None
    fade_out_ticks: float | None = None
    fade_out_sec: float | None = None
    flags: int = 0
    clip_ref: int | None = None
    volume_curve: tuple[CprVolumeCurvePoint, ...] = ()


@dataclass(frozen=True)
class CprRelinkEntry:
    """Media resolution status for one Audio Pool clip."""

    clip_name: str | None
    filename: str
    expected_path: str | None
    resolved_path: str | None
    status: Literal["found", "relocated", "missing"]


@dataclass(frozen=True)
class CprRelinkReport:
    """Aggregate media relink audit report for a ``.cpr`` session."""

    total_clips: int
    found_count: int
    relocated_count: int
    missing_count: int
    entries: tuple[CprRelinkEntry, ...] = ()


@dataclass(frozen=True)
class CprTempoEvent:
    """Single tempo map breakpoint parsed from ``MTempoTrackEvent`` v3."""

    position_ticks: float
    time_sec: float
    bpm: float
    is_ramp: bool = False


@dataclass(frozen=True)
class CprTimeSignatureEvent:
    """Single time-signature event parsed from ``MSignatureTrackEvent`` v3."""

    position_ticks: int
    numerator: int
    denominator: int


@dataclass(frozen=True)
class CprMarker:
    """Position or cycle marker parsed from ``MMarkerTrackEvent`` / ``MMarkerEvent``."""

    marker_id: int
    name: str
    position_ticks: float
    position_sec: float | None = None
    end_ticks: float | None = None
    is_cycle: bool = False
    flags: int = 0


@dataclass(frozen=True)
class CprTimeline:
    """Project timeline rulers: tempo map, time signatures, and markers."""

    tempo_events: tuple[CprTempoEvent, ...] = ()
    fixed_tempo_bpm: float | None = None
    time_signatures: tuple[CprTimeSignatureEvent, ...] = ()
    markers: tuple[CprMarker, ...] = ()


@dataclass(frozen=True)
class CprMidiNote:
    """Single MIDI note event parsed from ``MMidiPart`` v2."""

    position_ticks: float
    length_ticks: float
    pitch: int
    velocity: int
    channel: int = 0
    off_velocity: int = 64


@dataclass(frozen=True)
class CprMidiCC:
    """Single MIDI control-change event parsed from ``MMidiPart`` v2."""

    position_ticks: float
    controller: int
    value: int
    channel: int = 0


@dataclass(frozen=True)
class CprMidiPart:
    """MIDI part container parsed from ``MMidiPartEvent`` / ``MMidiPart`` v2."""

    name: str
    position_ticks: float
    length_ticks: float
    source_offset_ticks: float = 0.0
    notes: tuple[CprMidiNote, ...] = ()
    controllers: tuple[CprMidiCC, ...] = ()
    muted: bool = False
    flags: int = 0


AutomationTargetKind = Literal[
    "volume",
    "mute",
    "pan",
    "pre_gain",
    "pre_low_cut_on",
    "send_level",
    "send_on",
    "insert_bypass",
    "insert_param",
    "channel_eq_param",
    "raw",
]

_VALID_AUTO_KINDS: frozenset[str] = frozenset(
    {
        "volume",
        "mute",
        "pan",
        "pre_gain",
        "pre_low_cut_on",
        "send_level",
        "send_on",
        "insert_bypass",
        "insert_param",
        "channel_eq_param",
        "raw",
    }
)
_SLOT_AUTO_KINDS: frozenset[str] = frozenset({"send_level", "send_on", "insert_bypass", "insert_param"})
_TAG_AUTO_KINDS: frozenset[str] = frozenset({"insert_param", "channel_eq_param"})


def _check_auto_int_range(val: object, label: str, lo: int, hi: int) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise CprValidationError(f"{label} must be an int in [{lo}, {hi}], got {val!r}")


@dataclass(frozen=True)
class CprAutomationTarget:
    """Canonical address of an automatable Cubase/Nuendo track parameter."""

    kind: AutomationTargetKind
    slot_index: int | None = None
    param_tag: int | None = None
    param_id: int | None = None
    device_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in _VALID_AUTO_KINDS:
            raise CprValidationError(f"Unsupported automation target kind: {self.kind!r}")
        if self.kind in _SLOT_AUTO_KINDS:
            _check_auto_int_range(self.slot_index, "slot_index", 0, 15)
        elif self.slot_index is not None:
            raise CprValidationError(f"slot_index is not valid for automation target kind {self.kind!r}")
        if self.kind in _TAG_AUTO_KINDS:
            _check_auto_int_range(self.param_tag, "param_tag", 0, 0xFFFF)
        elif self.param_tag is not None:
            raise CprValidationError(f"param_tag is not valid for automation target kind {self.kind!r}")
        if self.kind == "raw":
            _check_auto_int_range(self.param_id, "param_id", 0, 0xFFFFFFFF)
            dp = "" if self.device_path is None else self.device_path
            if not isinstance(dp, str) or "\x00" in dp or not dp.isascii():
                raise CprValidationError(f"raw device_path must be an ASCII string without NUL bytes, got {dp!r}")
            object.__setattr__(self, "device_path", dp)
        elif self.param_id is not None or self.device_path is not None:
            raise CprValidationError(f"param_id and device_path are only valid for kind='raw', got kind={self.kind!r}")

    @classmethod
    def volume(cls) -> CprAutomationTarget:
        return cls(kind="volume")

    @classmethod
    def mute(cls) -> CprAutomationTarget:
        return cls(kind="mute")

    @classmethod
    def pan(cls) -> CprAutomationTarget:
        return cls(kind="pan")

    @classmethod
    def pre_gain(cls) -> CprAutomationTarget:
        return cls(kind="pre_gain")

    @classmethod
    def pre_low_cut_on(cls) -> CprAutomationTarget:
        return cls(kind="pre_low_cut_on")

    @classmethod
    def send_level(cls, slot_index: int) -> CprAutomationTarget:
        return cls(kind="send_level", slot_index=slot_index)

    @classmethod
    def send_on(cls, slot_index: int) -> CprAutomationTarget:
        return cls(kind="send_on", slot_index=slot_index)

    @classmethod
    def insert_bypass(cls, slot_index: int) -> CprAutomationTarget:
        return cls(kind="insert_bypass", slot_index=slot_index)

    @classmethod
    def insert_param(cls, slot_index: int, param_tag: int) -> CprAutomationTarget:
        return cls(kind="insert_param", slot_index=slot_index, param_tag=param_tag)

    @classmethod
    def channel_eq_param(cls, param_tag: int) -> CprAutomationTarget:
        return cls(kind="channel_eq_param", param_tag=param_tag)

    @classmethod
    def raw(cls, param_id: int, *, device_path: str = "") -> CprAutomationTarget:
        return cls(kind="raw", param_id=param_id, device_path=device_path)


@dataclass(frozen=True)
class CprAutomationPoint:
    """Single automation breakpoint parsed from ``MParamEvent`` v3 (normalized wire value in ``[0.0, 1.0]``)."""

    position_ticks: float
    value: float
    bezier: CprCurveBezier | None = None


@dataclass(frozen=True)
class CprAutomationLane:
    """Track automation lane parsed from ``MAutomationTrackEvent`` v1."""

    track_name: str
    param_id: int
    param_name: str
    read_enabled: bool = False
    points: tuple[CprAutomationPoint, ...] = ()
    write_enabled: bool = False
    device_path: str = ""
    target: CprAutomationTarget | None = None
    visible: bool = False
    discrete: bool = False
    bipolar: bool = False
    height_px: int = 0
    height_rows: float = 0.0
    flags: int = 0

    @property
    def is_active(self) -> bool:
        """Return ``True`` if this lane has breakpoints or is explicitly visible (not a dormant stub)."""
        return bool(self.points) or self.visible


@dataclass(frozen=True)
class CprWindowView:
    """Active window focus, Arrange scroll/zoom, and MixConsole scroll parsed from layouts and ``Devices -> Mixer -> unitAttr``."""

    active_window: str | None = None
    active_factory_id: str | None = None
    open_windows: tuple[str, ...] = ()
    vertical_scroll: int | None = None
    zoom_left: float | None = None
    zoom_right: float | None = None
    zoom_factor: float | None = None
    maximized: bool | None = None
    mixer_horizontal_scroll: int | None = None
    mixer_scroll_positions: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class CprTrack:
    """Arrangement track node with type, folder path, routing, color, events, MIDI, and automation."""

    index: int
    name: str
    declared_event_count: int
    events: tuple[CprAudioEvent, ...] = ()
    channel_index: int | None = None
    offset: int = 0
    track_type: str = "audio"
    class_name: str = ""
    channels: int = 0
    folder_path: tuple[str, ...] = ()
    bus_uid: int | None = None
    input_bus_uid: int | None = None
    input_bus_name: str | None = None
    output_bus_uid: int | None = None
    output_bus_name: str | None = None
    vca_group: str | None = None
    vca_controls_group: str | None = None
    color_index: int | None = None
    color_name: str | None = None
    color_hex: str | None = None
    selected: bool = False
    is_system: bool = False
    midi_parts: tuple[CprMidiPart, ...] = ()
    automation_lanes: tuple[CprAutomationLane, ...] = ()
    automation_expanded: bool = False
    automation_read: bool = False
    automation_write: bool = False
    height_px: int = 0
    height_rows: float = 0.0


@dataclass(frozen=True)
class CprSessionInfo:
    """High-level summary metadata for a parsed ``.cpr`` session."""

    file_format: str
    is_64bit: bool
    app_version: str | None
    bpm: float | None
    sample_rate: int
    track_count: int
    channel_count: int
    pool_clip_count: int
    event_count: int
    section_count: int = 0
    bit_depth: int | None = None
    pan_law: str | None = None
    frame_rate: str | None = None
    project_start_sec: float | None = None
    time_signature: tuple[int, int] | None = None


@dataclass(frozen=True)
class CprRecordDiff:
    """Single named-record difference between two ``.cpr`` snapshots."""

    scope: str
    path: str
    kind: str  # "added" | "removed" | "changed"
    before: Any = None
    after: Any = None
    before_offset: int | None = None
    after_offset: int | None = None


@dataclass(frozen=True)
class CprByteRangeDiff:
    """Changed contiguous byte range annotated with section context and scalar decodes."""

    offset: int
    length: int
    section_tag: str
    section_rel_offset: int
    nearest_anchor: str
    before_hex: str
    after_hex: str
    before_scalars: str
    after_scalars: str


@dataclass(frozen=True)
class CprSessionDiff:
    """Semantic and optional structural/byte diff between two ``.cpr`` files."""

    info_changes: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    tracks_added: tuple[str, ...] = ()
    tracks_removed: tuple[str, ...] = ()
    track_event_changes: dict[str, tuple[int, int]] = field(default_factory=dict)
    track_changes: dict[str, dict[str, tuple[Any, Any]]] = field(default_factory=dict)
    channels_added: tuple[str, ...] = ()
    channels_removed: tuple[str, ...] = ()
    channel_changes: dict[str, dict[str, tuple[Any, Any]]] = field(default_factory=dict)
    link_group_changes: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    timeline_changes: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    window_view_changes: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    pool_clips_added: tuple[str, ...] = ()
    pool_clips_removed: tuple[str, ...] = ()
    record_diffs: tuple[CprRecordDiff, ...] = ()
    byte_diffs: tuple[CprByteRangeDiff, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(
            self.info_changes
            or self.tracks_added
            or self.tracks_removed
            or self.track_event_changes
            or self.track_changes
            or self.channels_added
            or self.channels_removed
            or self.channel_changes
            or self.link_group_changes
            or self.timeline_changes
            or self.window_view_changes
            or self.pool_clips_added
            or self.pool_clips_removed
            or self.record_diffs
            or self.byte_diffs
        )


@dataclass(frozen=True)
class CprPruneResult:
    """Outcome of removing tracks or pruning empty folders, orphaned busses, and unused VCAs."""

    output_bytes: bytes
    folders_removed: tuple[tuple[str, ...], ...] = ()
    tracks_removed: tuple[str, ...] = ()
    buses_removed: tuple[str, ...] = ()
    vcas_removed: tuple[str, ...] = ()
    link_groups_removed: tuple[str, ...] = ()
    track_ids_removed: tuple[int, ...] = ()

    @property
    def total_removed(self) -> int:
        return len(self.folders_removed) + len(self.tracks_removed) + len(self.buses_removed) + len(self.vcas_removed)
