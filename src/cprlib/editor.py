"""Fluent transactional immutable-source editor for Cubase/Nuendo ``.cpr`` sessions (L4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
from typing import Literal

from ._core.automation import CprAutomationLaneSpec
from ._core.io import atomic_write_bytes, read_bytes_file
from ._core.models import (
    CprAutomationTarget,
    CprCorruptFileError,
    CprPruneResult,
    CprUnsupportedVersionError,
    CprValidationError,
    CprVolumeCurvePoint,
)
from ._core.units import CPR_TRACK_HEIGHT_DEFAULT_PX, resolve_height_px
from ._parsing.container import parse_cpr_container, verify_cpr_container
from ._patching.automation import (
    clear_automation_lane,
    patch_automation,
    patch_automation_state,
)
from ._patching.events import patch_event_gain, patch_event_mute, patch_event_volume_curve
from ._patching.mixer import (
    ChannelMixerPatch,
    patch_channel_direct_routing,
    patch_channel_pan,
    patch_channel_phase,
    patch_channel_pre_filter,
    patch_channel_pre_gain,
    patch_channel_routing,
    patch_channel_volume,
    patch_channels_mixer,
)
from ._patching.plugins import (
    patch_insert_active,
    patch_insert_folder_bypass,
    patch_insert_param,
)
from ._patching.prune import prune_empty_folders, remove_tracks
from ._patching.settings import patch_session_settings, sync_project_paths_if_present
from ._patching.tracks import deselect_all_tracks, patch_track_color
from ._patching.window_view import (
    patch_folder_height,
    patch_mixer_scroll,
    patch_track_height,
    set_window_view,
)
from .writer import (
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineFolderRequest,
    OfflineFxChannelRequest,
    OfflineGroupChannelRequest,
    OfflineVcaFaderRequest,
    build_offline_cpr_bytes,
)


class CprSessionEditor:
    """Fluent transactional editor for applying surgical patches and structural additions to a ``.cpr`` buffer."""

    def __init__(self, data: bytes) -> None:
        raw = bytes(data)
        header = parse_cpr_container(raw, allow_legacy=False)
        if not header.is_64bit:
            raise CprUnsupportedVersionError("CprSessionEditor requires a 64-bit RIF2 Cubase 12+ project")
        check = verify_cpr_container(raw, allow_legacy=False)
        if not check.ok:
            raise CprCorruptFileError(f"Source .cpr failed container verification: {'; '.join(check.errors)}")
        self._data: bytes = raw
        self._snapshot: bytes | None = None
        self._last_prune_result: CprPruneResult | None = None
        self._snapshot_prune_result: CprPruneResult | None = None

    @classmethod
    def from_bytes(cls, data: bytes) -> CprSessionEditor:
        """Start an editing session from raw ``.cpr`` bytes."""
        return cls(data)

    @classmethod
    def open(cls, path: Path | str) -> CprSessionEditor:
        """Load a ``.cpr`` file into an immutable-source editing session."""
        return cls(read_bytes_file(Path(path)))

    def __enter__(self) -> CprSessionEditor:
        self._snapshot = self._data
        self._snapshot_prune_result = self._last_prune_result
        return self

    def __exit__(self, exc_type: object, _exc: object, _tb: object) -> None:
        if exc_type is not None and self._snapshot is not None:
            self._data = self._snapshot
            self._last_prune_result = self._snapshot_prune_result
        self._snapshot = None
        self._snapshot_prune_result = None
        return None

    @property
    def last_prune_result(self) -> CprPruneResult | None:
        """Return the :class:`CprPruneResult` from the most recent :meth:`remove_tracks` or :meth:`prune_empty_folders` call."""
        return self._last_prune_result

    def set_settings(
        self,
        *,
        sample_rate: float | None = None,
        bit_depth: int | None = None,
        pan_law_code: int | None = None,
        frame_rate_code: int | None = None,
        project_start_sec: float | None = None,
        tempo_bpm: float | None = None,
    ) -> CprSessionEditor:
        """Patch session-level settings (sample rate, bit depth, pan law, frame rate, start offset, tempo)."""
        self._data = patch_session_settings(
            self._data,
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            pan_law_code=pan_law_code,
            frame_rate_code=frame_rate_code,
            project_start_sec=project_start_sec,
            tempo_bpm=tempo_bpm,
        )
        return self

    def set_window_view(
        self,
        view: Literal["project", "mixer"] | None = "project",
        *,
        vertical_scroll: int | None = 0,
        zoom_left: float | None = 0.0,
        zoom_right: float | None = None,
        zoom_factor: float | None = None,
        deselect_tracks: bool = False,
        close_mixer: bool = False,
        mixer_horizontal_scroll: int | None = None,
        mixer_vertical_scroll: int | None = None,
    ) -> CprSessionEditor:
        """Set the active opening window, Arrange scroll/zoom, optional MixConsole close, and MixConsole scroll."""
        self._data = set_window_view(
            self._data,
            view=view,
            vertical_scroll=vertical_scroll,
            zoom_left=zoom_left,
            zoom_right=zoom_right,
            zoom_factor=zoom_factor,
            deselect_tracks=deselect_tracks,
            close_mixer=close_mixer,
            mixer_horizontal_scroll=mixer_horizontal_scroll,
            mixer_vertical_scroll=mixer_vertical_scroll,
        )
        return self

    def set_mixer_scroll(
        self,
        *,
        horizontal_scroll: int | None = 0,
        vertical_scroll: int | None = None,
    ) -> CprSessionEditor:
        """Set MixConsole horizontal/vertical scroll positions across ``Devices -> Mixer -> unitAttr``."""
        self._data = patch_mixer_scroll(
            self._data,
            horizontal_scroll=horizontal_scroll,
            vertical_scroll=vertical_scroll,
        )
        return self

    def deselect_all_tracks(self) -> CprSessionEditor:
        """Clear track selection flags across the project."""
        self._data = deselect_all_tracks(self._data)
        return self

    def set_track_color(
        self,
        track_name: str,
        color_index: int,
        *,
        track_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a track's palette color index (``braF``)."""
        self._data = patch_track_color(self._data, track_name, color_index, track_index=track_index)
        return self

    def set_track_height(
        self,
        track_name: str,
        *,
        height_rows: float | int | None = None,
        height_px: int | None = None,
        track_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a track's vertical height (``height_rows`` in ``0.5`` or whole ``>= 1``, or ``height_px``)."""
        self._data = patch_track_height(
            self._data, track_name, height_rows=height_rows, height_px=height_px, track_index=track_index
        )
        return self

    def set_folder_height(
        self,
        folder_selector: str,
        *,
        height_rows: float | int | None = None,
        height_px: int | None = None,
    ) -> CprSessionEditor:
        """Patch a user folder track's vertical height (``height_rows`` in ``0.5`` or whole ``>= 1``, or ``height_px``)."""
        self._data = patch_folder_height(self._data, folder_selector, height_rows=height_rows, height_px=height_px)
        return self

    def patch_channels_mixer(self, patches: Sequence[ChannelMixerPatch]) -> CprSessionEditor:
        """Apply a batch of fixed-size mixer channel updates in a single container pass."""
        self._data = patch_channels_mixer(self._data, patches)
        return self

    def set_channel_volume(
        self,
        channel_name: str,
        volume_db: float,
        *,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a mixer channel's fader volume in dB (updating both ``Value`` and ``AnchorValue``)."""
        self._data = patch_channel_volume(self._data, channel_name, volume_db, channel_index=channel_index)
        return self

    def set_channel_pre_gain(
        self,
        channel_name: str,
        pre_gain_db: float,
        *,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a mixer channel's Pre-Gain in dB."""
        self._data = patch_channel_pre_gain(self._data, channel_name, pre_gain_db, channel_index=channel_index)
        return self

    def set_channel_phase(
        self,
        channel_name: str,
        phase_invert: bool,
        *,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a mixer channel's phase polarity inversion."""
        self._data = patch_channel_phase(self._data, channel_name, phase_invert, channel_index=channel_index)
        return self

    def set_channel_pan(
        self,
        channel_name: str,
        pan: float,
        *,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a mixer channel's balance pan in ``[-1.0, +1.0]``."""
        self._data = patch_channel_pan(self._data, channel_name, pan, channel_index=channel_index)
        return self

    def set_channel_routing(
        self,
        channel_name: str,
        *,
        output_bus_uid: int | None = None,
        input_bus_uid: int | None = None,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a mixer channel's output and/or input bus UID."""
        self._data = patch_channel_routing(
            self._data,
            channel_name,
            output_bus_uid=output_bus_uid,
            input_bus_uid=input_bus_uid,
            channel_index=channel_index,
        )
        return self

    def set_channel_pre_filter(
        self,
        channel_name: str,
        *,
        low_cut_enabled: bool | None = None,
        low_cut_freq_hz: float | None = None,
        low_cut_slope_db: int | None = None,
        high_cut_enabled: bool | None = None,
        high_cut_freq_hz: float | None = None,
        high_cut_slope_db: int | None = None,
        bypassed: bool | None = None,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a mixer channel's Pre section Low-Cut (HPF) and/or High-Cut (LPF) filter settings."""
        self._data = patch_channel_pre_filter(
            self._data,
            channel_name,
            low_cut_enabled=low_cut_enabled,
            low_cut_freq_hz=low_cut_freq_hz,
            low_cut_slope_db=low_cut_slope_db,
            high_cut_enabled=high_cut_enabled,
            high_cut_freq_hz=high_cut_freq_hz,
            high_cut_slope_db=high_cut_slope_db,
            bypassed=bypassed,
            channel_index=channel_index,
        )
        return self

    def set_channel_direct_routing(
        self,
        channel_name: str,
        *,
        output_bus_enabled: bool | None = None,
        summing_mode: bool | None = None,
        bypassed: bool | None = None,
        slot_outputs: Mapping[int, int] | None = None,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch Direct Routing flags and slot destination bus UIDs (slots ``1..7`` = UI Slots 2..8; Slot 0 via :meth:`set_channel_routing`)."""
        self._data = patch_channel_direct_routing(
            self._data,
            channel_name,
            output_bus_enabled=output_bus_enabled,
            summing_mode=summing_mode,
            bypassed=bypassed,
            slot_outputs=slot_outputs,
            channel_index=channel_index,
        )
        return self

    def set_insert_active(
        self,
        channel_name: str,
        slot_index: int,
        active: bool,
        *,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Enable or bypass one VST3 insert slot."""
        self._data = patch_insert_active(self._data, channel_name, slot_index, active, channel_index=channel_index)
        return self

    def set_insert_folder_bypass(
        self,
        channel_name: str,
        bypassed: bool,
        *,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Set a channel's insert-rack global bypass state."""
        self._data = patch_insert_folder_bypass(self._data, channel_name, bypassed, channel_index=channel_index)
        return self

    def set_insert_param(
        self,
        channel_name: str,
        slot_index: int,
        param_name: str,
        value: float,
        *,
        channel_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch a supported VST3 insert parameter (e.g. TrackControl Trim or StudioEQ)."""
        self._data = patch_insert_param(
            self._data, channel_name, slot_index, param_name, value, channel_index=channel_index
        )
        return self

    def set_event_gain(
        self,
        track_name: str,
        event_index: int,
        gain_db: float,
        *,
        track_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch one audio event's Clip Gain in dB."""
        self._data = patch_event_gain(self._data, track_name, event_index, gain_db, track_index=track_index)
        return self

    def set_event_mute(
        self,
        track_name: str,
        event_index: int,
        muted: bool,
        *,
        track_index: int | None = None,
    ) -> CprSessionEditor:
        """Patch one audio event's mute state."""
        self._data = patch_event_mute(self._data, track_name, event_index, muted, track_index=track_index)
        return self

    def set_event_volume_curve(
        self,
        track_name: str,
        event_index: int,
        points: Sequence[CprVolumeCurvePoint],
        *,
        track_index: int | None = None,
    ) -> CprSessionEditor:
        """Replace one audio event's dynamic Event Volume Curve (``VolumeCurveDataNode``)."""
        self._data = patch_event_volume_curve(self._data, track_name, event_index, points, track_index=track_index)
        return self

    def set_automation(
        self,
        track_name: str,
        lanes: CprAutomationLaneSpec | Sequence[CprAutomationLaneSpec],
        *,
        expanded: bool | None = None,
        track_index: int | None = None,
    ) -> CprSessionEditor:
        """Create or replace one or more track automation lanes in a single ``ARCH`` relocation pass."""
        self._data = patch_automation(self._data, track_name, lanes, expanded=expanded, track_index=track_index)
        return self

    def clear_automation_lane(
        self,
        track_name: str,
        target: CprAutomationTarget,
        *,
        track_index: int | None = None,
    ) -> CprSessionEditor:
        """Clear breakpoints, hide lane, and prune its layout row (Cubase Remove Parameter)."""
        self._data = clear_automation_lane(self._data, track_name, target, track_index=track_index)
        return self

    def set_automation_state(
        self,
        track_name: str,
        *,
        read_enabled: bool | None = None,
        write_enabled: bool | None = None,
        expanded: bool | None = None,
        target: CprAutomationTarget | None = None,
        visible: bool | None = None,
        height_rows: float | int | None = None,
        height_px: int | None = None,
        track_index: int | None = None,
    ) -> CprSessionEditor:
        """Update track-wide or per-lane automation Read/Write, expansion, visibility, or height in-place."""
        self._data = patch_automation_state(
            self._data,
            track_name,
            read_enabled=read_enabled,
            write_enabled=write_enabled,
            expanded=expanded,
            target=target,
            visible=visible,
            height_rows=height_rows,
            height_px=height_px,
            track_index=track_index,
        )
        return self

    def add_folder(
        self,
        name: str,
        *,
        parent_folder: str | None = None,
        color_index: int | None = None,
        expanded: bool = True,
        height_rows: float | int | None = None,
        height_px: int | None = None,
        folder_insert_position: Literal["end", "before_vca"] = "end",
    ) -> CprSessionEditor:
        """Insert a new user Folder Track with full 64-bit ``ARCH`` relocation."""
        try:
            resolved_h = resolve_height_px(height_rows=height_rows, height_px=height_px, default_px=CPR_TRACK_HEIGHT_DEFAULT_PX)
        except ValueError as exc:
            raise CprValidationError(str(exc)) from exc
        assert resolved_h is not None
        req = OfflineCprWriteRequest(
            template_bytes=self._data,
            folders=(
                OfflineFolderRequest(
                    name=name,
                    parent_folder=parent_folder,
                    color_index=color_index,
                    expanded=expanded,
                    height_px=resolved_h,
                ),
            ),
            initial_view=None,
            deselect_tracks=False,
            folder_insert_position=folder_insert_position,
        )
        self._data, _ = build_offline_cpr_bytes(req)
        return self

    def add_audio_track(
        self,
        track: OfflineAudioTrackRequest,
        *,
        folder_insert_position: Literal["end", "before_vca"] = "end",
    ) -> CprSessionEditor:
        """Insert a new Mono/Stereo Audio Track (and any events/Pool clips) with full 64-bit ``ARCH`` relocation."""
        req = OfflineCprWriteRequest(
            template_bytes=self._data,
            tracks=(track,),
            initial_view=None,
            deselect_tracks=False,
            folder_insert_position=folder_insert_position,
        )
        self._data, _ = build_offline_cpr_bytes(req)
        return self

    def add_group_channel(
        self,
        group: OfflineGroupChannelRequest,
        *,
        folder_insert_position: Literal["end", "before_vca"] = "end",
    ) -> CprSessionEditor:
        """Insert a new Mono/Stereo Group Channel (``Type=2``) with full 64-bit ``ARCH`` relocation."""
        req = OfflineCprWriteRequest(
            template_bytes=self._data,
            group_channels=(group,),
            initial_view=None,
            deselect_tracks=False,
            folder_insert_position=folder_insert_position,
        )
        self._data, _ = build_offline_cpr_bytes(req)
        return self

    def add_fx_channel(
        self,
        fx: OfflineFxChannelRequest,
        *,
        folder_insert_position: Literal["end", "before_vca"] = "end",
    ) -> CprSessionEditor:
        """Insert a new Mono/Stereo FX Channel (``Type=6``) with full 64-bit ``ARCH`` relocation."""
        req = OfflineCprWriteRequest(
            template_bytes=self._data,
            fx_channels=(fx,),
            initial_view=None,
            deselect_tracks=False,
            folder_insert_position=folder_insert_position,
        )
        self._data, _ = build_offline_cpr_bytes(req)
        return self

    def add_vca_fader(self, vca: OfflineVcaFaderRequest) -> CprSessionEditor:
        """Insert a new VCA Fader Track (``Type=19``) with full 64-bit ``ARCH`` relocation."""
        req = OfflineCprWriteRequest(
            template_bytes=self._data,
            vca_faders=(vca,),
            initial_view=None,
            deselect_tracks=False,
        )
        self._data, _ = build_offline_cpr_bytes(req)
        return self

    def remove_tracks(
        self,
        *,
        track_indices: Sequence[int] = (),
        folder_paths: Sequence[str | Sequence[str]] = (),
        clean_dangling_refs: bool = True,
        prune_orphan_link_groups: bool = True,
    ) -> CprSessionEditor:
        """Remove tracks and/or folders cleanly across ``Arrangement1``, ``Devices``, and Layouts."""
        res = remove_tracks(
            self._data,
            track_indices=track_indices,
            folder_paths=folder_paths,
            clean_dangling_refs=clean_dangling_refs,
            prune_orphan_link_groups=prune_orphan_link_groups,
        )
        self._data = res.output_bytes
        self._last_prune_result = res
        return self

    def prune_empty_folders(
        self,
        *,
        prune_unused_buses: bool = True,
        prune_unused_vcas: bool = True,
        preserve_fx_folders: bool = True,
    ) -> CprSessionEditor:
        """Iteratively prune empty folders, orphaned downstream Group busses, and unused VCAs."""
        res = prune_empty_folders(
            self._data,
            prune_unused_buses=prune_unused_buses,
            prune_unused_vcas=prune_unused_vcas,
            preserve_fx_folders=preserve_fx_folders,
        )
        self._data = res.output_bytes
        self._last_prune_result = res
        return self

    def to_bytes(self) -> bytes:
        """Return the current edited ``.cpr`` byte buffer."""
        return self._data

    def save(self, output_path: Path | str, *, update_project_path: bool = True) -> Path:
        """Atomically write the edited ``.cpr`` project to *output_path* (updating project ``FNPath`` records by default)."""
        if not isinstance(update_project_path, bool):
            raise CprValidationError(f"update_project_path must be bool, got {update_project_path!r}")
        target = Path(output_path)
        payload = self._data
        if update_project_path:
            logical = Path(os.path.abspath(output_path))
            payload = sync_project_paths_if_present(payload, project_dir=str(logical.parent), project_name=logical.name)
        atomic_write_bytes(target, payload)
        return target
