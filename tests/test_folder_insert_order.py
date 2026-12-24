"""Unit tests for structural folder_insert_position ('end' vs 'before_vca') in cprlib."""

from __future__ import annotations

from pathlib import Path

import pytest

from cprlib import (
    CprAutomationLaneSpec,
    CprCurveBezier,
    CprSession,
    CprSessionBuilder,
    CprSessionEditor,
    CprValidationError,
    OfflineAudioEventSpec,
    OfflineAudioTrackRequest,
    OfflineCprWriteRequest,
    OfflineFolderRequest,
    OfflineFxChannelRequest,
    OfflineGroupChannelRequest,
    OfflineVcaFaderRequest,
    build_offline_cpr_bytes,
    prune_empty_folders,
    verify_cpr_container,
    write_placeholder_wav,
)


def _folder_track_names(sess: CprSession, folder_path: tuple[str, ...]) -> list[tuple[str, str]]:
    """Return ``[(name, track_type), ...]`` for direct-child tracks of *folder_path* in Arrange order."""
    return [(t.name, t.track_type) for t in sess.tracks if t.folder_path == folder_path]


def _build_template_with_folder_vcas(tmp_path: Path) -> tuple[bytes, Path, Path]:
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(exist_ok=True)
    guide_wav = write_placeholder_wav(audio_dir / "guide.wav", duration_sec=1.0, sample_rate=48000, channels=1, bit_depth=24)
    kick_wav = write_placeholder_wav(audio_dir / "kick.wav", duration_sec=1.0, sample_rate=48000, channels=2, bit_depth=24)

    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_link_group("Group 1", "Kick Control")
    b.add_link_group("Group 2", "Vox Control")
    b.add_link_group("Group 3", "Master Control")

    # Folder 1: tGgF-linked Group + VCA deliberately NOT named '*-VCA' (proves structural Type=19 detection)
    b.add_folder("KIK")
    b.add_group_channel("KIK", folder="KIK", link_to_folder=True, output_bus="Stereo Out")
    b.add_vca_fader("Kick Master", controls_group="Group 1", folder="KIK")

    # Folder 2: existing Audio track + two VCAs
    b.add_folder("VOX")
    b.add_audio_track("Guide Vox", channels=1, folder="VOX", output_bus="Stereo Out").add_event(guide_wav, start_sec=0.0)
    b.add_vca_fader("Vox Level", controls_group="Group 2", folder="VOX")
    b.add_vca_fader("Vox Trim", folder="VOX")

    # Folder 3: tGgF-linked Group with NO VCA
    b.add_folder("SYN")
    b.add_group_channel("SYN", folder="SYN", link_to_folder=True, output_bus="Stereo Out")

    # Root-level VCA (must NOT pull root-level tracks before it)
    b.add_vca_fader("Master VCA", controls_group="Group 3")
    return b.build_bytes(), kick_wav, guide_wav


def test_folder_insert_before_vca_orders_audio_before_vca_with_tggf_group(tmp_path: Path) -> None:
    """folder_insert_position='before_vca' inserts audio before structural Type=19 VCAs while preserving tGgF and root order."""
    tpl_bytes, kick_wav, _guide_wav = _build_template_with_folder_vcas(tmp_path)

    req = OfflineCprWriteRequest(
        template_bytes=tpl_bytes,
        tracks=(
            OfflineAudioTrackRequest(
                name="KickIn",
                channels=2,
                folder="KIK",
                output_bus="KIK",
                events=(
                    OfflineAudioEventSpec(wav_path=kick_wav, start_sec=0.0, length_sec=0.4),
                    OfflineAudioEventSpec(wav_path=kick_wav, start_sec=0.5, length_sec=0.4),
                ),
            ),
            OfflineAudioTrackRequest(
                name="KickOut",
                channels=2,
                folder="KIK",
                output_bus="KIK",
                events=(OfflineAudioEventSpec(wav_path=kick_wav, start_sec=0.0),),
            ),
            OfflineAudioTrackRequest(
                name="Lead Vox",
                channels=2,
                folder="VOX",
                output_bus="Stereo Out",
                events=(OfflineAudioEventSpec(wav_path=kick_wav, start_sec=0.0),),
            ),
            OfflineAudioTrackRequest(name="Pad", channels=2, folder="SYN", output_bus="SYN"),
            OfflineAudioTrackRequest(name="Root Track", channels=2, folder=None, output_bus="Stereo Out"),
        ),
        initial_view=None,
        deselect_tracks=True,
        folder_insert_position="before_vca",
    )
    out_bytes, res = build_offline_cpr_bytes(req)
    assert res.tracks_added == 5
    assert verify_cpr_container(out_bytes, allow_legacy=False).ok

    sess = CprSession.from_bytes(out_bytes)
    assert _folder_track_names(sess, ("KIK",)) == [
        ("KIK", "group"),
        ("KickIn", "audio"),
        ("KickOut", "audio"),
        ("Kick Master", "vca"),
    ]
    assert _folder_track_names(sess, ("VOX",)) == [
        ("Guide Vox", "audio"),
        ("Lead Vox", "audio"),
        ("Vox Level", "vca"),
        ("Vox Trim", "vca"),
    ]
    assert _folder_track_names(sess, ("SYN",)) == [("SYN", "group"), ("Pad", "audio")]
    root_tracks = [(t.name, t.track_type) for t in sess.tracks if t.folder_path == () and not t.is_system]
    assert root_tracks == [("Master VCA", "vca"), ("Root Track", "audio")]

    # Verify tGgF link, VCA link, and deduplicated Strip Silence Pool clips remain intact
    kik_fld = next(f for f in sess.folders if f.name == "KIK")
    assert kik_fld.has_group_channel is True
    assert kik_fld.group_track_index is not None
    assert sess.tracks[kik_fld.group_track_index].name == "KIK"
    kick_in = next(t for t in sess.tracks if t.name == "KickIn")
    assert len(kick_in.events) == 2
    kick_vca = next(t for t in sess.tracks if t.name == "Kick Master")
    assert kick_vca.vca_controls_group == "Group 1"


def test_folder_insert_before_vca_when_vca_is_first_child_and_nested_subfolders(tmp_path: Path) -> None:
    """Insertion before a leading child VCA (index 0) and inside nested subfolders preserves later audio tracks."""
    wav = write_placeholder_wav(tmp_path / "loop.wav", duration_sec=1.0, sample_rate=48000, channels=2, bit_depth=24)

    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    b.add_folder("Outer")
    b.add_vca_fader("OuterCtrl", folder="Outer")
    b.add_folder("Inner", parent="Outer")
    b.add_vca_fader("InnerCtrl", folder="Outer/Inner")
    # Later folder already holds an audio track with inline MAudioTrackEvent / PAudioClip
    b.add_folder("Later")
    b.add_audio_track("ExistingLater", channels=2, folder="Later").add_event(wav, start_sec=0.0)
    tpl_bytes = b.build_bytes()

    req = OfflineCprWriteRequest(
        template_bytes=tpl_bytes,
        tracks=(
            OfflineAudioTrackRequest(
                name="OuterAudio",
                channels=2,
                folder="Outer",
                events=(OfflineAudioEventSpec(wav_path=wav, start_sec=0.0),),
            ),
            OfflineAudioTrackRequest(
                name="InnerAudio",
                channels=2,
                folder="Outer/Inner",
                events=(OfflineAudioEventSpec(wav_path=wav, start_sec=0.0),),
            ),
        ),
        initial_view=None,
        folder_insert_position="before_vca",
    )
    out_bytes, _res = build_offline_cpr_bytes(req)
    assert verify_cpr_container(out_bytes, allow_legacy=False).ok
    sess = CprSession.from_bytes(out_bytes)
    assert _folder_track_names(sess, ("Outer",)) == [("OuterAudio", "audio"), ("OuterCtrl", "vca")]
    assert _folder_track_names(sess, ("Outer", "Inner")) == [("InnerAudio", "audio"), ("InnerCtrl", "vca")]
    later = next(t for t in sess.tracks if t.name == "ExistingLater")
    assert len(later.events) == 1


def test_folder_insert_position_default_mixed_batch_editor_and_validation(tmp_path: Path) -> None:
    """Default 'end' preserves legacy order; 'before_vca' splits mixed audio+VCA batches, works in editor, and validates."""
    tpl_bytes, _kick_wav, _guide_wav = _build_template_with_folder_vcas(tmp_path)

    # Default ('end') appends after existing VCA
    end_bytes, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=tpl_bytes,
            tracks=(OfflineAudioTrackRequest(name="AfterVca", channels=2, folder="KIK"),),
            initial_view=None,
        )
    )
    assert _folder_track_names(CprSession.from_bytes(end_bytes), ("KIK",)) == [
        ("KIK", "group"),
        ("Kick Master", "vca"),
        ("AfterVca", "audio"),
    ]

    # Mixed batch into existing folder + new folder with folder_insert_position='before_vca'
    mixed_bytes, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=tpl_bytes,
            folders=(OfflineFolderRequest(name="NEWF"),),
            vca_faders=(
                OfflineVcaFaderRequest(name="KikExtraVca", folder="KIK"),
                OfflineVcaFaderRequest(name="NewfVca", folder="NEWF"),
            ),
            tracks=(
                OfflineAudioTrackRequest(name="KikAudio", channels=2, folder="KIK"),
                OfflineAudioTrackRequest(name="NewfAudio", channels=2, folder="NEWF"),
            ),
            initial_view=None,
            folder_insert_position="before_vca",
        )
    )
    mixed_sess = CprSession.from_bytes(mixed_bytes)
    assert _folder_track_names(mixed_sess, ("KIK",)) == [
        ("KIK", "group"),
        ("KikAudio", "audio"),
        ("Kick Master", "vca"),
        ("KikExtraVca", "vca"),
    ]
    assert _folder_track_names(mixed_sess, ("NEWF",)) == [("NewfAudio", "audio"), ("NewfVca", "vca")]

    # CprSessionEditor.add_audio_track supports folder_insert_position='before_vca'
    ed = CprSessionEditor.from_bytes(tpl_bytes).add_audio_track(
        OfflineAudioTrackRequest(name="EditedKick", channels=2, folder="KIK"),
        folder_insert_position="before_vca",
    )
    assert _folder_track_names(CprSession.from_bytes(ed.to_bytes()), ("KIK",)) == [
        ("KIK", "group"),
        ("EditedKick", "audio"),
        ("Kick Master", "vca"),
    ]

    with pytest.raises(CprValidationError, match="folder_insert_position"):
        build_offline_cpr_bytes(
            OfflineCprWriteRequest(template_bytes=tpl_bytes, folder_insert_position="top")  # type: ignore[arg-type]
        )


def test_folder_insert_before_vca_followed_by_prune_empty_folders(tmp_path: Path) -> None:
    """Injecting audio before VCAs composes cleanly with prune_empty_folders() removing unused folders and VCAs."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    b.add_link_group("Group 1", "KIK-VCA")
    b.add_link_group("Group 2", "UNUSED-VCA")
    b.add_folder("KIK")
    b.add_group_channel("KIK", folder="KIK", link_to_folder=True, output_bus="Stereo Out", vca_group="Group 1")
    b.add_vca_fader("KIK-VCA", controls_group="Group 1", folder="KIK")
    b.add_folder("UNUSED")
    b.add_group_channel("UNUSED", folder="UNUSED", link_to_folder=True, output_bus="Stereo Out", vca_group="Group 2")
    b.add_vca_fader("UNUSED-VCA", controls_group="Group 2", folder="UNUSED")
    tpl_bytes = b.build_bytes()

    wav = write_placeholder_wav(tmp_path / "bd.wav", duration_sec=0.5, sample_rate=48000, channels=2, bit_depth=24)
    injected, _ = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=tpl_bytes,
            tracks=(
                OfflineAudioTrackRequest(
                    name="Kick",
                    channels=2,
                    folder="KIK",
                    output_bus="KIK",
                    events=(OfflineAudioEventSpec(wav_path=wav, start_sec=0.0),),
                ),
            ),
            initial_view=None,
            folder_insert_position="before_vca",
        )
    )
    pruned = prune_empty_folders(injected, prune_unused_buses=True, prune_unused_vcas=True)
    assert verify_cpr_container(pruned.output_bytes, allow_legacy=False).ok
    assert ("UNUSED",) in pruned.folders_removed
    assert "UNUSED-VCA" in pruned.vcas_removed
    sess = CprSession.from_bytes(pruned.output_bytes)
    assert _folder_track_names(sess, ("KIK",)) == [("KIK", "group"), ("Kick", "audio"), ("KIK-VCA", "vca")]


def test_folder_insert_before_vca_builder_spec_editor_automation_demotion_and_tggf_shift(tmp_path: Path) -> None:
    """Covers builder->to_spec().to_request(), editor folder/group/fx forwarding, automation demotion, and tGgF shift."""
    # Template with VCA BEFORE its tGgF-linked Group (so before_vca insertion shifts both VCA and tGgF backref!)
    # and with inline automation + Bezier on the VCA (so introducing earlier automation triggers class demotion).
    tpl_b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    tpl_b.add_folder("DRM")
    tpl_b.add_vca_fader("DrmCtrl", folder="DRM", order=1).add_automation(
        CprAutomationLaneSpec.volume([(0.0, -3.0, CprCurveBezier(0.4, 0.6)), (1920.0, 0.0)])
    )
    tpl_b.add_group_channel("DRM", folder="DRM", link_to_folder=True, output_bus="Stereo Out", order=2)
    tpl_bytes = tpl_b.build_bytes()

    # CprSessionBuilder stamps explicit order= on every item; trailing VCA must still land at end!
    add_b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24)
    add_b.add_audio_track("Snare", channels=2, folder="DRM", output_bus="DRM").add_automation(
        CprAutomationLaneSpec.volume([(0.0, -6.0, CprCurveBezier(0.5, 0.5)), (960.0, -1.0)])
    )
    add_b.add_vca_fader("DrmTrim", folder="DRM")
    out_bytes, _ = build_offline_cpr_bytes(
        add_b.to_spec().to_request(template_bytes=tpl_bytes, folder_insert_position="before_vca")
    )
    assert verify_cpr_container(out_bytes, allow_legacy=False).ok
    sess = CprSession.from_bytes(out_bytes)
    assert _folder_track_names(sess, ("DRM",)) == [
        ("Snare", "audio"),
        ("DrmCtrl", "vca"),
        ("DRM", "group"),
        ("DrmTrim", "vca"),
    ]
    drm_fld = next(f for f in sess.folders if f.name == "DRM")
    assert drm_fld.has_group_channel is True
    assert drm_fld.group_track_index is not None
    assert sess.tracks[drm_fld.group_track_index].name == "DRM"
    assert len(next(t for t in sess.tracks if t.name == "Snare").automation_lanes) == 1
    assert len(next(t for t in sess.tracks if t.name == "DrmCtrl").automation_lanes) == 1

    # CprSessionEditor.add_folder / add_group_channel / add_fx_channel forward folder_insert_position='before_vca'
    ed = (
        CprSessionEditor.from_bytes(tpl_bytes)
        .add_folder("Sub", parent_folder="DRM", folder_insert_position="before_vca")
        .add_group_channel(
            OfflineGroupChannelRequest(name="DrmAux", folder="DRM", output_bus="Stereo Out"),
            folder_insert_position="before_vca",
        )
        .add_fx_channel(
            OfflineFxChannelRequest(name="DrmVerb", folder="DRM", output_bus="Stereo Out"),
            folder_insert_position="before_vca",
        )
    )
    ed_bytes = ed.to_bytes()
    assert verify_cpr_container(ed_bytes, allow_legacy=False).ok
    ed_sess = CprSession.from_bytes(ed_bytes)
    assert _folder_track_names(ed_sess, ("DRM",)) == [
        ("DrmAux", "group"),
        ("DrmVerb", "fx"),
        ("DrmCtrl", "vca"),
        ("DRM", "group"),
    ]
    assert any(c.name == "Sub" for c in next(f for f in ed_sess.folders if f.name == "DRM").children)
