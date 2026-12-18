"""Behavior tests for single-pass batch mixer patching and fast ARCH splicing."""

from __future__ import annotations

import math

import pytest

from cprlib import (
    ChannelMixerPatch,
    CprNotFoundError,
    CprSession,
    CprSessionEditor,
    CprValidationError,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineFolderRequest,
    OfflineGroupChannelRequest,
    build_offline_cpr_bytes,
    patch_channel_pan,
    patch_channel_phase,
    patch_channel_pre_gain,
    patch_channel_routing,
    patch_channel_volume,
    patch_channels_mixer,
)
from cprlib.patches import (
    ChannelMixerPatch as PatchesChannelMixerPatch,
    patch_channels_mixer as patches_patch_channels_mixer,
)


def _build_multi_channel_fixture() -> bytes:
    data, _res = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            folders=(OfflineFolderRequest(name="Drums"), OfflineFolderRequest(name="BassBus")),
            group_channels=(OfflineGroupChannelRequest(name="Drums"), OfflineGroupChannelRequest(name="BassBus")),
            tracks=(
                OfflineAudioTrackRequest(name="Kick", channels=2, folder="Drums", output_bus="Drums"),
                OfflineAudioTrackRequest(name="Snare", channels=2, folder="Drums", output_bus="Drums"),
                OfflineAudioTrackRequest(name="Bass", channels=2, folder="BassBus", output_bus="BassBus"),
            ),
        )
    )
    return data


def test_patch_channels_mixer_matches_sequential_patching_byte_for_byte() -> None:
    """Single-pass batch mixer patching must produce exact byte-for-byte parity with sequential calls."""
    assert PatchesChannelMixerPatch is ChannelMixerPatch
    assert patches_patch_channels_mixer is patch_channels_mixer

    base = _build_multi_channel_fixture()
    sess = CprSession.from_bytes(base, allow_legacy=False)
    by_name = {ch.name: ch for ch in sess.channels}
    drums = by_name["Drums"]
    bass_bus = by_name["BassBus"]
    kick = by_name["Kick"]
    snare = by_name["Snare"]

    patches = [
        ChannelMixerPatch(channel_name="Drums", channel_index=drums.index, pre_gain_db=-6.5, volume_db=-2.25),
        ChannelMixerPatch(channel_name="BassBus", channel_index=bass_bus.index, pre_gain_db=3.0, volume_db=-4.0),
        ChannelMixerPatch(
            channel_name="Kick",
            channel_index=kick.index,
            pre_gain_db=-9.0,
            volume_db=1.5,
            phase_invert=True,
            pan=-0.35,
            output_bus_uid=bass_bus.bus_uid,
        ),
        ChannelMixerPatch(channel_name="Snare", channel_index=snare.index, pan=0.4, volume_db=-math.inf),
        # Second patch on the same channel must override earlier values cleanly.
        ChannelMixerPatch(channel_name="Drums", channel_index=drums.index, volume_db=-1.0),
    ]

    batched = patch_channels_mixer(base, patches)

    seq = base
    seq = patch_channel_pre_gain(seq, "Drums", -6.5, channel_index=drums.index)
    seq = patch_channel_volume(seq, "Drums", -2.25, channel_index=drums.index)
    seq = patch_channel_pre_gain(seq, "BassBus", 3.0, channel_index=bass_bus.index)
    seq = patch_channel_volume(seq, "BassBus", -4.0, channel_index=bass_bus.index)
    seq = patch_channel_routing(seq, "Kick", output_bus_uid=bass_bus.bus_uid, channel_index=kick.index)
    seq = patch_channel_pre_gain(seq, "Kick", -9.0, channel_index=kick.index)
    seq = patch_channel_phase(seq, "Kick", True, channel_index=kick.index)
    seq = patch_channel_pan(seq, "Kick", -0.35, channel_index=kick.index)
    seq = patch_channel_volume(seq, "Kick", 1.5, channel_index=kick.index)
    seq = patch_channel_pan(seq, "Snare", 0.4, channel_index=snare.index)
    seq = patch_channel_volume(seq, "Snare", -math.inf, channel_index=snare.index)
    seq = patch_channel_volume(seq, "Drums", -1.0, channel_index=drums.index)

    assert batched == seq

    reloaded = CprSession.from_bytes(batched, allow_legacy=False)
    re_by_name = {ch.name: ch for ch in reloaded.channels}
    assert re_by_name["Drums"].pre_gain_db == pytest.approx(-6.5, abs=0.02)
    assert re_by_name["Drums"].volume_db == pytest.approx(-1.0, abs=0.02)
    assert re_by_name["Kick"].phase_invert is True
    assert re_by_name["Kick"].pan == pytest.approx(-0.35, abs=0.01)
    assert re_by_name["Kick"].output_bus_uid == bass_bus.bus_uid


def test_patch_channels_mixer_validates_all_inputs_and_handles_empty_batch() -> None:
    """Empty batches return identical bytes; invalid patches fail before mutating any state."""
    base = _build_multi_channel_fixture()
    assert patch_channels_mixer(base, ()) == base

    with pytest.raises(CprValidationError, match="no fields"):
        patch_channels_mixer(base, [ChannelMixerPatch(channel_name="Drums")])

    with pytest.raises(CprValidationError, match="pre_gain_db"):
        patch_channels_mixer(base, [ChannelMixerPatch(channel_name="Drums", pre_gain_db=99.0)])

    with pytest.raises(CprNotFoundError):
        patch_channels_mixer(
            base,
            [
                ChannelMixerPatch(channel_name="Drums", volume_db=-3.0),
                ChannelMixerPatch(channel_name="NonExistentBus", volume_db=-1.0),
            ],
        )


def test_editor_patch_channels_mixer_commits_and_rolls_back() -> None:
    """CprSessionEditor.patch_channels_mixer updates channels and rolls back on exception."""
    base = _build_multi_channel_fixture()
    editor = CprSessionEditor.from_bytes(base)
    with pytest.raises(RuntimeError):
        with editor:
            editor.patch_channels_mixer([ChannelMixerPatch(channel_name="Drums", pre_gain_db=-4.0, volume_db=-2.0)])
            raise RuntimeError("abort")
    assert editor.to_bytes() == base

    editor.patch_channels_mixer([ChannelMixerPatch(channel_name="Drums", pre_gain_db=-4.0, volume_db=-2.0)])
    sess = CprSession.from_bytes(editor.to_bytes(), allow_legacy=False)
    drums = next(ch for ch in sess.channels if ch.name == "Drums")
    assert drums.pre_gain_db == pytest.approx(-4.0, abs=0.02)
    assert drums.volume_db == pytest.approx(-2.0, abs=0.02)


def test_multi_folder_template_injection_relocates_archive_cleanly() -> None:
    """Injecting multiple tracks across several folders into a template parses cleanly with exact counts."""
    base = _build_multi_channel_fixture()
    req = OfflineCprWriteRequest(
        template_bytes=base,
        tracks=[
            OfflineAudioTrackRequest(name=f"Injected_{i}", channels=2, folder="Drums" if i % 2 == 0 else "BassBus")
            for i in range(6)
        ],
    )
    out, result = build_offline_cpr_bytes(req)
    assert result.tracks_added == 6
    sess = CprSession.from_bytes(out, allow_legacy=False)
    names = {t.name for t in sess.tracks}
    for i in range(6):
        assert f"Injected_{i}" in names
