"""Validated bytes-to-bytes ``.cpr`` patch helpers (L5)."""

from __future__ import annotations

from ._core.automation import CprAutomationLaneSpec
from ._core.io import atomic_write_bytes
from ._core.models import CprAutomationTarget, CprCurveBezier, CprPruneResult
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
from ._patching.settings import patch_project_paths, patch_session_settings
from ._patching.tracks import deselect_all_tracks, patch_track_color
from ._patching.window_view import (
    patch_folder_height,
    patch_layout_track_heights,
    patch_mixer_scroll,
    patch_track_height,
    prune_layout_track_ids,
    set_window_view,
)

__all__ = [
    "ChannelMixerPatch",
    "CprAutomationLaneSpec",
    "CprAutomationTarget",
    "CprCurveBezier",
    "CprPruneResult",
    "atomic_write_bytes",
    "clear_automation_lane",
    "deselect_all_tracks",
    "patch_automation",
    "patch_automation_state",
    "patch_channel_direct_routing",
    "patch_channel_pan",
    "patch_channel_phase",
    "patch_channel_pre_filter",
    "patch_channel_pre_gain",
    "patch_channel_routing",
    "patch_channel_volume",
    "patch_channels_mixer",
    "patch_event_gain",
    "patch_event_mute",
    "patch_event_volume_curve",
    "patch_folder_height",
    "patch_insert_active",
    "patch_insert_folder_bypass",
    "patch_insert_param",
    "patch_layout_track_heights",
    "patch_mixer_scroll",
    "patch_project_paths",
    "patch_session_settings",
    "patch_track_color",
    "patch_track_height",
    "prune_empty_folders",
    "prune_layout_track_ids",
    "remove_tracks",
    "set_window_view",
]
