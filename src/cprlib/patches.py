"""Validated bytes-to-bytes ``.cpr`` patch helpers (L5)."""

from __future__ import annotations

from ._core.io import atomic_write_bytes
from ._patching.events import patch_event_gain, patch_event_mute, patch_event_volume_curve
from ._patching.mixer import (
    patch_channel_direct_routing,
    patch_channel_pan,
    patch_channel_phase,
    patch_channel_pre_filter,
    patch_channel_pre_gain,
    patch_channel_routing,
    patch_channel_volume,
)
from ._patching.plugins import (
    patch_insert_active,
    patch_insert_folder_bypass,
    patch_insert_param,
)
from ._patching.settings import patch_session_settings
from ._patching.tracks import deselect_all_tracks, patch_track_color
from ._patching.window_view import set_window_view

__all__ = [
    "atomic_write_bytes",
    "deselect_all_tracks",
    "patch_channel_direct_routing",
    "patch_channel_pan",
    "patch_channel_phase",
    "patch_channel_pre_filter",
    "patch_channel_pre_gain",
    "patch_channel_routing",
    "patch_channel_volume",
    "patch_event_gain",
    "patch_event_mute",
    "patch_event_volume_curve",
    "patch_insert_active",
    "patch_insert_folder_bypass",
    "patch_insert_param",
    "patch_session_settings",
    "patch_track_color",
    "set_window_view",
]
