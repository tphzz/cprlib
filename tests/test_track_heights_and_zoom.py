"""Unit tests for track/folder/lane row heights, layout TrackLists synchronization, and horizontal zoom."""

from __future__ import annotations

import json
import math

import pytest

import cprlib
from cprlib import (
    CprAutomationLaneSpec,
    CprAutomationTarget,
    CprNotFoundError,
    CprSession,
    CprSessionBuilder,
    CprSessionEditor,
    CprSessionSpec,
    CprValidationError,
    OfflineCprWriteRequest,
    build_offline_cpr_bytes,
    diff_cpr_sessions,
    height_px_to_track_rows,
    patch_automation,
    patch_automation_state,
    patch_folder_height,
    patch_track_height,
    set_window_view,
    snap_track_height_px,
    track_rows_to_height_px,
)
from cprlib.constants import (
    CPR_AUTOMATION_LANE_DEFAULT_ROWS,
    CPR_TRACK_HEIGHT_BASE_PX,
    CPR_TRACK_HEIGHT_DEFAULT_PX,
    CPR_TRACK_HEIGHT_DEFAULT_ROWS,
    CPR_TRACK_HEIGHT_MIN_PX,
    CPR_TRACK_HEIGHT_ROW_STEP_PX,
)
from cprlib.lowlevel import (
    build_archive_class_table,
    find_arch_section,
    locate_track_id_map,
    parse_cpr_container,
    parse_record,
    record_to_dict,
)
from cprlib.patches import patch_layout_track_heights


def _extract_section_track_lists(raw: bytes, section_name: str) -> list[tuple[int, int]]:
    hdr = parse_cpr_container(raw, allow_legacy=False)
    sec = find_arch_section(hdr, section_name)
    assert sec is not None
    payload = raw[sec.payload_offset : sec.end_offset]
    idx = payload.find(b"\x00\x00\x00\x0bTrackLists\x00")
    assert idx >= 0, f"{section_name} is missing TrackLists"
    rec = parse_record(payload, idx, len(payload))
    tl = record_to_dict(rec)[0]
    uids = tl["UID"]
    heights = [entry["Height"] for entry in tl["TrackListEntry"]]
    assert len(uids) == len(heights)
    return list(zip(uids, heights))


def test_row_height_unit_codecs_and_validation() -> None:
    assert CPR_TRACK_HEIGHT_MIN_PX == 14
    assert CPR_TRACK_HEIGHT_BASE_PX == 2
    assert CPR_TRACK_HEIGHT_ROW_STEP_PX == 22
    assert CPR_TRACK_HEIGHT_DEFAULT_PX == 46
    assert CPR_TRACK_HEIGHT_DEFAULT_ROWS == 2.0
    assert CPR_AUTOMATION_LANE_DEFAULT_ROWS == 4.0

    expected = [
        (0.5, 14),
        (1, 24),
        (2, 46),
        (3, 68),
        (4, 90),
        (5, 112),
        (6, 134),
        (7, 156),
        (9, 200),
        (26, 574),
    ]
    for rows, px in expected:
        assert track_rows_to_height_px(rows) == px
        assert height_px_to_track_rows(px) == float(rows)
        assert snap_track_height_px(px) == px

    assert height_px_to_track_rows(0) == 0.0
    assert height_px_to_track_rows(18) == 0.5
    assert snap_track_height_px(0) == 0
    assert snap_track_height_px(15) == 14
    assert snap_track_height_px(20) == 24
    assert snap_track_height_px(45) == 46
    assert snap_track_height_px(201) == 200

    for bad_rows in (0, -1, 0.25, 1.5, 2.1, True, False, math.nan, math.inf, -math.inf, "2"):
        with pytest.raises(ValueError):
            track_rows_to_height_px(bad_rows)  # type: ignore[arg-type]
    for bad_px in (-1, True, False, 0x100000000):
        with pytest.raises(ValueError):
            snap_track_height_px(bad_px)
    for bad_h in (-1, True, False):
        with pytest.raises(ValueError):
            height_px_to_track_rows(bad_h)


def test_automation_lane_spec_height_rows_and_exclusivity() -> None:
    slim = CprAutomationLaneSpec.volume([(0.0, 0.0)], height_rows=0.5)
    assert slim.height_px == 14
    assert slim.height_rows == 0.5

    tall = CprAutomationLaneSpec.pan([(0.0, 0.0)], height_rows=9)
    assert tall.height_px == 200
    assert tall.height_rows == 9.0

    default_spec = CprAutomationLaneSpec.mute([(0.0, False)])
    assert default_spec.height_px is None
    assert default_spec.height_rows is None

    with pytest.raises(CprValidationError, match="not both"):
        CprAutomationLaneSpec.volume([(0.0, 0.0)], height_rows=2, height_px=46)
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0)], height_rows=1.5)
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0)], visible=False, height_rows=2)


def test_zero_donor_builder_emits_heights_tracklists_and_zoom() -> None:
    b = CprSessionBuilder(project_name="LayoutTest.cpr", bpm=120.0)
    b.set_window_zoom(zoom_left=0.0, zoom_right=24.0, zoom_factor=0.012)

    canvas = b.add_folder("Canvas", color_index=0, expanded=True, height_rows=0.5)
    drums = b.add_folder("Drums", parent=canvas, color_index=1, expanded=True, height_rows=1)
    grp = b.add_group_channel("GRP_Drums", folder=drums, link_to_folder=True, height_rows=2)
    grp.add_automation(CprAutomationLaneSpec.volume([(0.0, 0.0), (1920.0, -3.0)], height_rows=3))
    grp.set_automation_expanded(True)

    lead = b.add_audio_track("Lead", folder=canvas, color_index=2, height_rows=0.5)
    lead.add_automation(CprAutomationLaneSpec.volume([(0.0, 0.0), (1920.0, -6.0)], height_rows=1))
    lead.add_automation(CprAutomationLaneSpec.pan([(0.0, -0.5), (1920.0, 0.5)], height_rows=6))
    lead.add_automation(CprAutomationLaneSpec.mute([(0.0, False)], visible=False))
    lead.set_automation_expanded(True)

    collapsed = b.add_folder("Collapsed", parent=canvas, expanded=False, height_rows=2)
    b.add_audio_track("HiddenChild", folder=collapsed, height_rows=3)

    b.add_fx_channel("FX_Verb", height_rows=3)
    b.add_vca_fader("VCA_All", height_rows=1)

    raw = b.build_bytes()
    sess = CprSession.from_bytes(raw)
    assert sess.window_view is not None
    assert sess.window_view.zoom_left == pytest.approx(0.0)
    assert sess.window_view.zoom_right == pytest.approx(24.0)
    assert sess.window_view.zoom_factor == pytest.approx(0.012)

    def _flatten_folders(nodes: tuple[cprlib.CprFolderNode, ...]) -> dict[str, cprlib.CprFolderNode]:
        out: dict[str, cprlib.CprFolderNode] = {}
        for node in nodes:
            out[node.name] = node
            out.update(_flatten_folders(node.children))
        return out

    folders_by_name = _flatten_folders(sess.folders)
    assert folders_by_name["Canvas"].height_px == 14
    assert folders_by_name["Canvas"].height_rows == 0.5
    assert folders_by_name["Drums"].height_px == 24
    assert folders_by_name["Drums"].height_rows == 1.0
    assert folders_by_name["Collapsed"].height_px == 46

    tracks_by_name = {t.name: t for t in sess.tracks}
    assert tracks_by_name["Lead"].height_px == 14
    assert tracks_by_name["Lead"].height_rows == 0.5
    assert tracks_by_name["FX_Verb"].height_px == 68
    assert tracks_by_name["FX_Verb"].height_rows == 3.0
    assert tracks_by_name["VCA_All"].height_px == 24
    assert tracks_by_name["VCA_All"].height_rows == 1.0

    lead_lanes = {ln.target.kind: ln for ln in tracks_by_name["Lead"].automation_lanes}
    assert lead_lanes["volume"].height_px == 24
    assert lead_lanes["volume"].height_rows == 1.0
    assert lead_lanes["pan"].height_px == 134
    assert lead_lanes["pan"].height_rows == 6.0
    assert lead_lanes["mute"].height_px == 0
    assert lead_lanes["mute"].height_rows == 0.0

    # Verify synchronized TrackLists in BOTH WindowLayouts and ProjectLayouts
    wl_rows = _extract_section_track_lists(raw, "WindowLayouts")
    pl_rows = _extract_section_track_lists(raw, "ProjectLayouts")
    assert wl_rows == pl_rows
    # Display order: Input/Output(20), Canvas(14), Drums(24), GRP_Drums.vol(68),
    # Lead(14), Lead.vol(24), Lead.pan(134), Collapsed(46), FX_Verb(68), VCA_All(24)
    assert [h for _tid, h in wl_rows] == [20, 14, 24, 68, 14, 24, 134, 46, 68, 24]

    # Every TrackLists UID must resolve in Arrangement1's MTrackIdMap
    hdr = parse_cpr_container(raw, allow_legacy=False)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    arr = raw[arr_sec.payload_offset : arr_sec.end_offset]
    _off, _end, map_entries = locate_track_id_map(arr, build_archive_class_table(arr))
    map_tids = {tid for tid, _ref in map_entries}
    assert {tid for tid, _h in wl_rows}.issubset(map_tids)


def test_session_spec_json_roundtrip_with_heights_and_zoom() -> None:
    b = CprSessionBuilder(project_name="SpecHeights.cpr")
    b.set_window_zoom(zoom_left=1.5, zoom_right=30.0, zoom_factor=0.018)
    fld = b.add_folder("F1", height_rows=0.5)
    b.add_group_channel("G1", folder=fld, height_rows=1).set_height(height_rows=3)
    b.add_fx_channel("FX1").set_height(height_px=24)
    b.add_vca_fader("V1").set_height(height_rows=0.5)
    trk = b.add_audio_track("T1", folder=fld).set_height(height_rows=0.5)
    trk.add_automation(CprAutomationLaneSpec.volume([(0.0, 0.0)], height_rows=5))
    trk.set_automation_expanded(True)

    spec = b.to_spec()
    text = spec.to_json()
    reloaded = CprSessionSpec.from_json(text)
    assert reloaded == spec
    assert reloaded.zoom_left == 1.5
    assert reloaded.zoom_right == 30.0
    assert reloaded.zoom_factor == 0.018
    assert reloaded.folders[0].height_px == 14
    assert reloaded.group_channels[0].height_px == 68
    assert reloaded.fx_channels[0].height_px == 24
    assert reloaded.vca_faders[0].height_px == 14
    assert reloaded.tracks[0].height_px == 14
    assert reloaded.tracks[0].automation_lanes[0].height_px == 112

    # Also accept declarative height_rows directly in JSON
    raw_dict = json.loads(text)
    raw_dict["folders"][0].pop("height_px")
    raw_dict["folders"][0]["height_rows"] = 3
    raw_dict["tracks"][0].pop("height_px")
    raw_dict["tracks"][0]["height_rows"] = 0.5
    raw_dict["tracks"][0]["automation_lanes"][0].pop("height_px")
    raw_dict["tracks"][0]["automation_lanes"][0]["height_rows"] = 6
    from_rows = CprSessionSpec.from_dict(raw_dict)
    assert from_rows.folders[0].height_px == 68
    assert from_rows.tracks[0].height_px == 14
    assert from_rows.tracks[0].automation_lanes[0].height_px == 134

    built = CprSessionBuilder.from_spec(from_rows).build_bytes()
    sess = CprSession.from_bytes(built)
    assert sess.window_view is not None
    assert sess.window_view.zoom_left == pytest.approx(1.5)
    assert sess.window_view.zoom_right == pytest.approx(30.0)
    assert sess.window_view.zoom_factor == pytest.approx(0.018)


def test_editor_and_patchers_update_heights_and_zoom_synchronously() -> None:
    b = CprSessionBuilder(project_name="EditHeights.cpr")
    fld = b.add_folder("Strings", height_rows=2)
    trk = b.add_audio_track("Violin", folder=fld, height_rows=2)
    trk.add_automation(CprAutomationLaneSpec.volume([(0.0, 0.0), (1920.0, -4.0)], height_rows=4))
    trk.set_automation_expanded(True)
    raw = b.build_bytes()

    edited = (
        CprSessionEditor.from_bytes(raw)
        .set_folder_height("Strings", height_rows=3)
        .set_track_height("Violin", height_rows=6)
        .set_automation_state("Violin", target=CprAutomationTarget.volume(), height_rows=0.5)
        .set_window_view("project", zoom_left=2.0, zoom_right=26.0, zoom_factor=0.015)
        .add_folder("Brass", height_rows=1)
        .to_bytes()
    )
    sess = CprSession.from_bytes(edited)
    folders = {f.name: f for f in sess.folders}
    tracks = {t.name: t for t in sess.tracks}
    assert folders["Strings"].height_px == 68
    assert folders["Strings"].height_rows == 3.0
    assert folders["Brass"].height_px == 24
    assert folders["Brass"].height_rows == 1.0
    assert tracks["Violin"].height_px == 134
    assert tracks["Violin"].height_rows == 6.0
    assert tracks["Violin"].automation_lanes[0].height_px == 14
    assert tracks["Violin"].automation_lanes[0].height_rows == 0.5
    assert sess.window_view is not None
    assert sess.window_view.zoom_left == pytest.approx(2.0)
    assert sess.window_view.zoom_right == pytest.approx(26.0)
    assert sess.window_view.zoom_factor == pytest.approx(0.015)

    # TrackLists in WindowLayouts & ProjectLayouts must match Arrangement1 edits
    wl_rows = _extract_section_track_lists(edited, "WindowLayouts")
    pl_rows = _extract_section_track_lists(edited, "ProjectLayouts")
    assert wl_rows == pl_rows
    assert [h for _tid, h in wl_rows] == [20, 68, 134, 14]


def test_height_and_zoom_validation_errors() -> None:
    b = CprSessionBuilder()
    b.add_folder("F")
    b.add_audio_track("Dup", folder="F")
    b.add_audio_track("Dup", folder="F")
    raw = b.build_bytes()

    with pytest.raises(CprValidationError):
        patch_track_height(raw, "Dup")
    with pytest.raises(CprValidationError):
        patch_track_height(raw, "Dup", height_rows=2, height_px=46)
    with pytest.raises(CprValidationError):
        patch_track_height(raw, "Dup", height_rows=1.5)
    with pytest.raises(CprValidationError, match="Ambiguous"):
        patch_track_height(raw, "Dup", height_rows=1)
    with pytest.raises(CprNotFoundError):
        patch_track_height(raw, "Missing", height_rows=1)

    with pytest.raises(CprNotFoundError):
        patch_folder_height(raw, "Input/Output", height_rows=1)
    with pytest.raises(CprNotFoundError):
        patch_folder_height(raw, "NoSuchFolder", height_rows=1)
    with pytest.raises(CprValidationError):
        patch_folder_height(raw, "F", height_px=0)

    with pytest.raises(CprValidationError):
        set_window_view(raw, zoom_left=10.0, zoom_right=5.0)
    with pytest.raises(CprValidationError):
        set_window_view(raw, zoom_factor=0.0)
    with pytest.raises(CprValidationError):
        set_window_view(raw, zoom_factor=-0.1)
    with pytest.raises(CprValidationError):
        set_window_view(raw, zoom_right=math.nan)
    with pytest.raises(CprValidationError):
        patch_layout_track_heights(raw, {1: 0})
    with pytest.raises(CprValidationError):
        patch_layout_track_heights(raw, {True: 46})
    with pytest.raises(CprValidationError):
        patch_automation_state(raw, "Dup", height_rows=2, track_index=1)

    # Public facade symbol visibility check
    assert cprlib.patch_track_height is patch_track_height
    assert cprlib.patch_folder_height is patch_folder_height


def test_template_mode_zoom_applies_and_validates_with_initial_view_none() -> None:
    base = (
        CprSessionBuilder(project_name="Base.cpr")
        .set_window_zoom(zoom_left=1.0, zoom_right=17.0, zoom_factor=0.01)
        .build_bytes()
    )
    base = set_window_view(base, view="project", vertical_scroll=12, zoom_left=None)

    patched, _res = build_offline_cpr_bytes(
        OfflineCprWriteRequest(
            template_bytes=base,
            initial_view=None,
            deselect_tracks=False,
            zoom_left=2.5,
            zoom_right=30.0,
            zoom_factor=0.02,
        )
    )
    sess = CprSession.from_bytes(patched)
    assert sess.window_view is not None
    assert sess.window_view.active_window == "project"
    assert sess.window_view.vertical_scroll == 12
    assert sess.window_view.zoom_left == pytest.approx(2.5)
    assert sess.window_view.zoom_right == pytest.approx(30.0)
    assert sess.window_view.zoom_factor == pytest.approx(0.02)

    with pytest.raises(CprValidationError):
        build_offline_cpr_bytes(
            OfflineCprWriteRequest(template_bytes=base, initial_view=None, zoom_left=50.0, zoom_right=5.0)
        )
    with pytest.raises(CprValidationError):
        build_offline_cpr_bytes(
            OfflineCprWriteRequest(template_bytes=base, initial_view=None, zoom_factor=-1.0)
        )


def test_tggf_linked_folder_and_group_height_patching_stays_synchronized() -> None:
    b = CprSessionBuilder(project_name="LinkedHeights.cpr")
    drums = b.add_folder("Drums", height_rows=2)
    b.add_group_channel("GRP_Drums", folder=drums, link_to_folder=True, height_rows=2)
    raw = b.build_bytes()

    after_track = patch_track_height(raw, "GRP_Drums", height_rows=6)
    sess_t = CprSession.from_bytes(after_track)
    assert {f.name: f for f in sess_t.folders}["Drums"].height_px == 134
    assert {t.name: t for t in sess_t.tracks}["GRP_Drums"].height_px == 134
    assert [h for _tid, h in _extract_section_track_lists(after_track, "WindowLayouts")] == [20, 134]
    assert [h for _tid, h in _extract_section_track_lists(after_track, "ProjectLayouts")] == [20, 134]

    after_folder = patch_folder_height(after_track, "Drums", height_rows=3)
    sess_f = CprSession.from_bytes(after_folder)
    assert {f.name: f for f in sess_f.folders}["Drums"].height_px == 68
    assert {t.name: t for t in sess_f.tracks}["GRP_Drums"].height_px == 68
    assert [h for _tid, h in _extract_section_track_lists(after_folder, "WindowLayouts")] == [20, 68]
    assert [h for _tid, h in _extract_section_track_lists(after_folder, "ProjectLayouts")] == [20, 68]


def test_patch_automation_synchronizes_and_prunes_layout_track_lists() -> None:
    b = CprSessionBuilder(project_name="AutoLayoutSync.cpr")
    trk = b.add_audio_track("Synth", height_rows=1)
    trk.add_automation(CprAutomationLaneSpec.volume([(0.0, 0.0), (1920.0, -3.0)], height_rows=2))
    trk.add_automation(CprAutomationLaneSpec.pan([(0.0, -0.5), (1920.0, 0.5)], height_rows=3))
    trk.set_automation_expanded(True)
    raw = b.build_bytes()
    assert [h for _tid, h in _extract_section_track_lists(raw, "WindowLayouts")] == [20, 24, 46, 68]

    resized = patch_automation(
        raw, "Synth", CprAutomationLaneSpec.volume([(0.0, 0.0), (1920.0, -6.0)], height_rows=6)
    )
    assert [h for _tid, h in _extract_section_track_lists(resized, "WindowLayouts")] == [20, 24, 134, 68]
    assert [h for _tid, h in _extract_section_track_lists(resized, "ProjectLayouts")] == [20, 24, 134, 68]

    hidden = patch_automation(
        resized, "Synth", CprAutomationLaneSpec.pan([(0.0, 0.0)], visible=False)
    )
    assert [h for _tid, h in _extract_section_track_lists(hidden, "WindowLayouts")] == [20, 24, 134]
    assert [h for _tid, h in _extract_section_track_lists(hidden, "ProjectLayouts")] == [20, 24, 134]

    collapsed = patch_automation(
        hidden, "Synth", CprAutomationLaneSpec.volume([(0.0, -2.0)], height_rows=4), expanded=False
    )
    assert [h for _tid, h in _extract_section_track_lists(collapsed, "WindowLayouts")] == [20, 24]
    assert [h for _tid, h in _extract_section_track_lists(collapsed, "ProjectLayouts")] == [20, 24]


def test_zero_donor_single_zoom_left_and_single_sided_zoom_validation() -> None:
    raw = CprSessionBuilder(project_name="ZoomRight.cpr").set_window_zoom(zoom_left=20.0).build_bytes()
    sess = CprSession.from_bytes(raw)
    assert sess.window_view is not None
    assert sess.window_view.zoom_left == pytest.approx(20.0)
    assert sess.window_view.zoom_right == pytest.approx(36.0)

    # Single-sided inverted bounds against existing view must fail validation
    with pytest.raises(CprValidationError):
        set_window_view(raw, view=None, vertical_scroll=None, zoom_left=40.0)
    with pytest.raises(CprValidationError):
        set_window_view(raw, view=None, vertical_scroll=None, zoom_left=None, zoom_right=10.0)


def test_huge_integer_overflow_rejected_cleanly_without_overflow_error() -> None:
    huge = 10**400
    with pytest.raises(ValueError):
        track_rows_to_height_px(huge)
    with pytest.raises(ValueError):
        height_px_to_track_rows(huge)
    with pytest.raises(CprValidationError):
        CprSessionBuilder().add_folder("F", height_rows=huge)
    with pytest.raises(CprValidationError):
        CprSessionBuilder().set_window_zoom(zoom_left=huge)
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0)], height_rows=huge)
    with pytest.raises(CprValidationError):
        build_offline_cpr_bytes(OfflineCprWriteRequest(zoom_left=huge))


def test_session_diff_reports_track_heights_and_zoom_factor() -> None:
    b = CprSessionBuilder(project_name="DiffCheck.cpr")
    b.add_audio_track("Violin", height_rows=2)
    base = b.build_bytes()
    mod = (
        CprSessionEditor.from_bytes(base)
        .set_track_height("Violin", height_rows=5)
        .set_window_view(None, vertical_scroll=None, zoom_left=None, zoom_factor=0.025)
        .to_bytes()
    )
    diff = diff_cpr_sessions(CprSession.from_bytes(base), CprSession.from_bytes(mod))
    assert diff.track_changes["Violin"]["height_px"] == (46, 112)
    assert diff.track_changes["Violin"]["height_rows"] == (2.0, 5.0)
    assert diff.window_view_changes["zoom_factor"] == (
        pytest.approx(0.006),
        pytest.approx(0.025),
    )


def test_contradictory_lane_visibility_and_spec_zoom_rejected() -> None:
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0)], visible=True, height_px=0)
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([(0.0, 0.0)], height_px=0)
    with pytest.raises(CprValidationError):
        CprAutomationLaneSpec.volume([], height_rows=2)

    b = CprSessionBuilder()
    trk = b.add_audio_track("Vox")
    trk.add_automation(CprAutomationLaneSpec.volume([(0.0, 0.0)], visible=True, height_rows=2))
    trk.add_automation(CprAutomationLaneSpec.pan([(0.0, 0.0)], visible=False))
    raw = b.build_bytes()

    with pytest.raises(CprValidationError):
        patch_automation_state(raw, "Vox", target=CprAutomationTarget.volume(), visible=True, height_px=0)
    with pytest.raises(CprValidationError):
        patch_automation_state(raw, "Vox", target=CprAutomationTarget.volume(), height_px=0)
    with pytest.raises(CprValidationError):
        patch_automation_state(raw, "Vox", target=CprAutomationTarget.pan(), height_rows=2)

    with pytest.raises(CprValidationError):
        CprSessionSpec.from_dict({"zoom_left": 20.0, "zoom_right": 10.0})
    with pytest.raises(CprValidationError):
        CprSessionSpec.from_dict({"zoom_factor": -5.0})


def test_32bit_vst3_bypass_tag_roundtrips_and_guides_to_insert_param() -> None:
    # 32-bit Vst::ParamID bypass tags round-trip in InsertFolder; automation uses 16-bit insert_param tags.
    b = CprSessionBuilder(project_name="Vst3Bypass32.cpr")
    trk = b.add_audio_track("MasterEq")
    trk.add_insert("Pro-Q 4", "5653544651347066616266696C746572", bypass_tag=0x40001069)
    trk.add_automation(
        CprAutomationLaneSpec.insert_param(0, 4760, [(0.0, False), (1920.0, True)], discrete=True, height_rows=2)
    )
    trk.set_automation_expanded(True)
    raw = b.build_bytes()

    sess = CprSession.from_bytes(raw)
    eq_track = {t.name: t for t in sess.tracks}["MasterEq"]
    lane = cprlib.find_automation_lane(eq_track, CprAutomationTarget.insert_param(0, 4760))
    assert lane is not None
    assert lane.target.kind == "insert_param"
    assert lane.target.param_tag == 4760
    assert lane.discrete is True

    with pytest.raises(CprValidationError, match="insert_param"):
        patch_automation(raw, "MasterEq", CprAutomationLaneSpec.insert_bypass(0, [(0.0, False), (1920.0, True)]))

    b_bad = CprSessionBuilder()
    t_bad = b_bad.add_audio_track("BadBypass")
    t_bad.add_insert("Pro-Q 4", "5653544651347066616266696C746572", bypass_tag=0x40001069)
    t_bad.add_automation(CprAutomationLaneSpec.insert_bypass(0, [(0.0, False)]))
    with pytest.raises(CprValidationError, match="insert_param"):
        b_bad.build_bytes()
