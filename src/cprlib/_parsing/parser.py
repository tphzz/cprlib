"""Read-only parsed ``.cpr`` session model combining container, archive, arrangement, pool, and mixer (L2R)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from typing import Any, Self

from .._core.archive_codec import build_archive_class_table
from .._core.io import read_bytes_file
from .._core.models import (
    CprChannel,
    CprColorEntry,
    CprFolderNode,
    CprHeaderInfo,
    CprLinkGroup,
    CprNotFoundError,
    CprPoolClip,
    CprRelinkReport,
    CprRoutingGraph,
    CprSessionInfo,
    CprSessionSettings,
    CprSlotATrimInfo,
    CprTimeline,
    CprTrack,
    CprValidationError,
    CprWindowView,
)
from .archive import ArchiveTrackSpan, extract_archive_tracks, extract_color_palette, scan_archive_structure
from .archive_events import extract_archive_pool_and_events
from .archive_timeline import (
    extract_archive_midi_and_automation_with_states,
    extract_archive_timeline,
)
from .arrangement import detect_bpm, extract_arrangement, find_pool_clips
from .container import find_arch_section, parse_cpr_container
from .graph_export import build_routing_graph
from .mixer import extract_channel_insert_blob_at_offset, extract_channels, extract_link_groups
from .plugins import inspect_slot_a_trim_from_blob
from .queries import (
    build_folder_tree,
    channel_for_track,
    is_track_audible,
    relink_check,
    unused_audio_files,
    used_audio_files,
    vcas_for_track,
)
from .settings import extract_session_settings
from .window_view import extract_window_view


def _link_tracks_to_channels(
    tracks: tuple[CprTrack, ...],
    channels: tuple[CprChannel, ...],
) -> tuple[CprTrack, ...]:
    """Best-effort fallback binder for synthetic fixtures lacking an ``MTrackList`` archive tree."""
    by_name: dict[str, list[int]] = {}
    for ch in channels:
        by_name.setdefault(ch.name.casefold(), []).append(ch.index)
    used_indices: set[int] = set()
    linked: list[CprTrack] = []
    for trk in tracks:
        candidates = by_name.get(trk.name.casefold(), [])
        chosen = next((idx for idx in candidates if idx not in used_indices), None)
        if chosen is not None:
            used_indices.add(chosen)
        linked.append(
            CprTrack(
                index=trk.index,
                name=trk.name,
                declared_event_count=trk.declared_event_count,
                events=trk.events,
                channel_index=chosen,
                offset=trk.offset,
            )
        )
    return tuple(linked)


def _build_session_info(
    header: CprHeaderInfo,
    settings: CprSessionSettings,
    tracks: tuple[CprTrack, ...],
    channels: tuple[CprChannel, ...],
    pool_clips: tuple[CprPoolClip, ...],
    *,
    resolved_bpm: float | None,
    effective_sr: int,
) -> CprSessionInfo:
    return CprSessionInfo(
        file_format=header.magic,
        is_64bit=header.is_64bit,
        app_version=header.app_version,
        bpm=resolved_bpm,
        sample_rate=effective_sr,
        track_count=len(tracks),
        channel_count=len(channels),
        pool_clip_count=len(pool_clips),
        event_count=sum(len(t.events) for t in tracks),
        section_count=len(header.sections),
        bit_depth=settings.bit_depth,
        pan_law=settings.pan_law_label,
        frame_rate=settings.frame_rate_label,
        project_start_sec=settings.project_start_sec,
        time_signature=settings.time_signature,
    )


def _validate_parse_overrides(sample_rate: int | None, bpm: float | None) -> tuple[int | None, float | None]:
    if sample_rate is not None and (
        isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0
    ):
        raise CprValidationError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    if bpm is not None and (
        isinstance(bpm, bool)
        or not isinstance(bpm, (int, float))
        or not math.isfinite(float(bpm))
        or float(bpm) <= 0.0
    ):
        raise CprValidationError(f"bpm must be finite and positive, got {bpm!r}")
    return sample_rate, (float(bpm) if bpm is not None else None)


def _attach_archive_midi_and_automation(
    data: bytes,
    header: CprHeaderInfo,
    track_spans: tuple[ArchiveTrackSpan, ...],
    tracks: tuple[CprTrack, ...],
    channels: tuple[CprChannel, ...],
    arch_ct: dict[int, tuple[str, int]] | None,
) -> tuple[CprTrack, ...]:
    ch_by_trk = {
        i: channels[t.channel_index]
        for i, t in enumerate(tracks)
        if t.channel_index is not None and 0 <= t.channel_index < len(channels)
    }
    midi_by_trk, auto_by_trk, auto_states = extract_archive_midi_and_automation_with_states(
        data, header, track_spans, class_table=arch_ct, channels_by_track=ch_by_trk
    )
    return tuple(
        replace(
            t,
            midi_parts=midi_by_trk.get(i, ()),
            automation_lanes=(lanes := auto_by_trk.get(i, ())),
            automation_expanded=auto_states.get(i, (False, False, False))[0],
            automation_read=auto_states.get(i, (False, False, False))[1] or any(ln.read_enabled for ln in lanes),
            automation_write=auto_states.get(i, (False, False, False))[2] or any(ln.write_enabled for ln in lanes),
        )
        for i, t in enumerate(tracks)
    )


class ParsedCprSession:
    """Decoded Cubase/Nuendo ``.cpr`` session (read-only base for :class:`cprlib.CprSession`)."""

    def __init__(
        self,
        *,
        header: CprHeaderInfo,
        info: CprSessionInfo,
        settings: CprSessionSettings,
        tracks: tuple[CprTrack, ...],
        channels: tuple[CprChannel, ...],
        pool_clips: tuple[CprPoolClip, ...],
        folders: tuple[CprFolderNode, ...] = (),
        color_palette: tuple[CprColorEntry, ...] = (),
        link_groups: tuple[CprLinkGroup, ...] = (),
        timeline: CprTimeline | None = None,
        window_view: CprWindowView | None = None,
        raw_bytes: bytes,
        source_path: Path | None = None,
    ) -> None:
        self.header = header
        self.info = info
        self.settings = settings
        self.tracks = tracks
        self.channels = channels
        self.pool_clips = pool_clips
        self.folders = folders
        self.color_palette = color_palette
        self.link_groups = link_groups
        self.timeline = timeline if timeline is not None else CprTimeline()
        self.window_view = window_view if window_view is not None else CprWindowView()
        self._raw_bytes = raw_bytes
        self.source_path = source_path

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        bpm: float | None = None,
        sample_rate: int | None = None,
        allow_legacy: bool = False,
    ) -> Self:
        """Open and parse a ``.cpr`` file from disk."""
        resolved = Path(path)
        return cls.from_bytes(
            read_bytes_file(resolved),
            bpm=bpm,
            sample_rate=sample_rate,
            allow_legacy=allow_legacy,
            source_path=resolved,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        bpm: float | None = None,
        sample_rate: int | None = None,
        allow_legacy: bool = False,
    ) -> Self:
        """Alias for :meth:`open`, matching ``ptxlib.PtxSession.from_file``."""
        return cls.open(path, bpm=bpm, sample_rate=sample_rate, allow_legacy=allow_legacy)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        bpm: float | None = None,
        sample_rate: int | None = None,
        allow_legacy: bool = False,
        source_path: Path | None = None,
    ) -> Self:
        """Parse a ``.cpr`` binary payload from memory."""
        req_sr, req_bpm = _validate_parse_overrides(sample_rate, bpm)
        header = parse_cpr_container(data, allow_legacy=allow_legacy)
        settings = extract_session_settings(data, header)
        detected_sr = int(round(settings.sample_rate)) if settings.sample_rate is not None else 0
        effective_sr = req_sr if req_sr is not None else (detected_sr if detected_sr > 0 else 44100)
        effective_bpm = req_bpm if req_bpm is not None else settings.tempo_bpm
        channels = extract_channels(data, header)
        link_groups = extract_link_groups(data, header, channels)
        palette = extract_color_palette(data, header)
        arr_sec = find_arch_section(header, "Arrangement1")
        arch_ct = build_archive_class_table(data[arr_sec.payload_offset : arr_sec.end_offset]) if arr_sec else None
        structure = scan_archive_structure(data, header, class_table=arch_ct)
        if structure[0] or structure[1]:
            resolved_bpm = effective_bpm if effective_bpm is not None else detect_bpm(data)
            events_by_track, _ev_spans, arch_clips = extract_archive_pool_and_events(
                data, header, structure[0], bpm=resolved_bpm, sample_rate=effective_sr, class_table=arch_ct
            )
            pool_clips = arch_clips if arch_clips else find_pool_clips(data)
            tracks, folders = extract_archive_tracks(
                data,
                header,
                channels,
                pool_clips,
                palette,
                bpm=resolved_bpm,
                sample_rate=effective_sr,
                structure=structure,
                events_by_track=events_by_track,
            )
            tracks = _attach_archive_midi_and_automation(
                data, header, structure[0], tracks, channels, arch_ct
            )
        else:
            raw_tracks, pool_clips, resolved_bpm = extract_arrangement(
                data, bpm=effective_bpm, sample_rate=effective_sr
            )
            tracks = _link_tracks_to_channels(raw_tracks, channels)
            folders = build_folder_tree(tracks, include_system=True)
        timeline = extract_archive_timeline(data, header, bpm=resolved_bpm, class_table=arch_ct)
        window_view = extract_window_view(data, header)
        info = _build_session_info(
            header, settings, tracks, channels, pool_clips, resolved_bpm=resolved_bpm, effective_sr=effective_sr
        )
        return cls(
            header=header,
            info=info,
            settings=settings,
            tracks=tracks,
            channels=channels,
            pool_clips=pool_clips,
            folders=folders,
            color_palette=palette,
            link_groups=link_groups,
            timeline=timeline,
            window_view=window_view,
            raw_bytes=data,
            source_path=source_path,
        )

    @property
    def raw_bytes(self) -> bytes:
        return self._raw_bytes

    def track(self, name: str) -> CprTrack:
        """Return the first track matching *name* (case-insensitive) or raise :class:`CprNotFoundError`."""
        found = self.track_by_name(name)
        if found is None:
            raise CprNotFoundError(f"Track not found: {name!r}")
        return found

    def track_by_name(self, name: str) -> CprTrack | None:
        needle = name.casefold()
        for trk in self.tracks:
            if trk.name.casefold() == needle:
                return trk
        return None

    def channel(self, name: str) -> CprChannel:
        """Return the first mixer channel matching *name* or raise :class:`CprNotFoundError`."""
        found = self.channel_by_name(name)
        if found is None:
            raise CprNotFoundError(f"Channel not found: {name!r}")
        return found

    def channel_by_name(self, name: str) -> CprChannel | None:
        needle = name.casefold()
        for ch in self.channels:
            if ch.name.casefold() == needle:
                return ch
        return None

    def channel_for_track(self, track: CprTrack) -> CprChannel | None:
        return channel_for_track(track, self.channels)

    def folder_tree(self, *, include_system: bool = False) -> tuple[CprFolderNode, ...]:
        """Return top-level :class:`CprFolderNode` trees (excluding system folders by default)."""
        if include_system:
            return self.folders
        return tuple(f for f in self.folders if not f.is_system)

    def vcas_for_track(self, track: CprTrack) -> tuple[CprTrack, ...]:
        return vcas_for_track(track, self.tracks)

    def is_track_audible(self, track: CprTrack) -> bool:
        return is_track_audible(track, self.tracks, self.channels)

    def routing_graph(self) -> CprRoutingGraph:
        return build_routing_graph(self.channels)

    def _channel_slice_bounds(self, ch: CprChannel) -> tuple[int, int]:
        start = ch.offset
        next_idx = ch.index + 1
        if next_idx < len(self.channels) and self.channels[next_idx].offset > start:
            return start, self.channels[next_idx].offset
        return start, len(self._raw_bytes)

    def insert_state_blob(
        self,
        channel_name: str,
        slot_index: int,
        *,
        component: str = "audioComponent",
        channel_index: int | None = None,
    ) -> bytes:
        """Return the raw ``audioComponent`` (or ``editController``) blob for *channel_name* at *slot_index*."""
        if component not in ("audioComponent", "editController"):
            raise CprValidationError(f"component must be 'audioComponent' or 'editController', got {component!r}")
        if not isinstance(slot_index, int) or isinstance(slot_index, bool) or slot_index < 0:
            raise CprValidationError(f"slot_index must be a non-negative integer, got {slot_index!r}")
        ch = self._resolve_channel_selector(channel_name, channel_index)
        start, limit = self._channel_slice_bounds(ch)
        blob = extract_channel_insert_blob_at_offset(self._raw_bytes, start, limit, slot_index, component=component)
        if blob is None:
            raise CprNotFoundError(f"No {component!r} blob at slot {slot_index} on channel {ch.name!r}")
        return blob

    def inspect_slot_a_trim(
        self,
        channel_name: str,
        *,
        channel_index: int | None = None,
    ) -> CprSlotATrimInfo | None:
        """Inspect Slot 1 (index 0) on *channel_name* for a known gain-trim VST3 plugin."""
        ch = self._resolve_channel_selector(channel_name, channel_index)
        slot0 = next((ins for ins in ch.inserts if ins.slot_index == 0), None)
        if slot0 is None:
            return None
        start, limit = self._channel_slice_bounds(ch)
        blob = extract_channel_insert_blob_at_offset(self._raw_bytes, start, limit, 0)
        if blob is None:
            return None
        return inspect_slot_a_trim_from_blob(ch, slot0, blob)

    def _resolve_channel_selector(self, channel_name: str, channel_index: int | None) -> CprChannel:
        if not isinstance(channel_name, str) or not channel_name.strip():
            raise CprValidationError(f"channel_name must be a non-empty string, got {channel_name!r}")
        needle = channel_name.strip().casefold()
        if channel_index is not None:
            if not isinstance(channel_index, int) or isinstance(channel_index, bool) or channel_index < 0:
                raise CprValidationError(f"channel_index must be a non-negative integer, got {channel_index!r}")
            if not self.channels:
                raise CprNotFoundError(f"Channel index {channel_index} out of range (session has no mixer channels)")
            if channel_index >= len(self.channels):
                raise CprNotFoundError(f"Channel index {channel_index} out of range (0..{len(self.channels) - 1})")
            ch = self.channels[channel_index]
            if ch.name.casefold() != needle:
                raise CprValidationError(
                    f"Channel at index {channel_index} is named {ch.name!r}, expected {channel_name!r}"
                )
            return ch
        matches = [ch for ch in self.channels if ch.name.casefold() == needle]
        if not matches:
            raise CprNotFoundError(f"Channel not found: {channel_name!r}")
        if len(matches) > 1:
            raise CprValidationError(
                f"Ambiguous channel name {channel_name!r} ({len(matches)} matches); pass channel_index to disambiguate"
            )
        return matches[0]

    def used_audio_files(self) -> tuple[str, ...]:
        return used_audio_files(self.tracks)

    def unused_audio_files(self) -> tuple[str, ...]:
        return unused_audio_files(self.tracks, self.pool_clips)

    def relink_check(
        self,
        *,
        project_dir: str | Path | None = None,
        search_dirs: Sequence[str | Path] = (),
    ) -> CprRelinkReport:
        """Audit whether every Audio Pool media file exists at its expected or fallback path."""
        base_dir = project_dir if project_dir is not None else (self.source_path.parent if self.source_path else None)
        return relink_check(self.pool_clips, project_dir=base_dir, search_dirs=search_dirs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "header": asdict(self.header),
            "info": asdict(self.info),
            "settings": asdict(self.settings),
            "folders": [asdict(f) for f in self.folders],
            "color_palette": [asdict(c) for c in self.color_palette],
            "link_groups": [asdict(g) for g in self.link_groups],
            "timeline": asdict(self.timeline),
            "window_view": asdict(self.window_view),
            "tracks": [asdict(t) for t in self.tracks],
            "channels": [asdict(c) for c in self.channels],
            "pool_clips": [asdict(p) for p in self.pool_clips],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
