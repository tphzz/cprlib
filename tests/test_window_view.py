"""Unit tests for WindowLayouts/ProjectLayouts Z-order parsing and atomic set_window_view()."""

from __future__ import annotations

import math
import struct

import pytest

from cprlib import (
    CprCorruptFileError,
    CprNotFoundError,
    CprRecord,
    CprSession,
    CprUnsupportedVersionError,
    CprValidationError,
    diff_cpr_sessions,
    set_window_view,
)
from cprlib.lowlevel import (
    encode_bom_string,
    rebuild_rif2_container,
    serialize_record,
)


def _root_payload(name: str, obj_type: str) -> bytes:
    nb, tb = name.encode("ascii") + b"\x00", obj_type.encode("ascii") + b"\x00"
    return struct.pack(">I", len(nb)) + nb + struct.pack(">I", len(tb)) + tb


def _obj_inline(cls: str, payload: bytes, ver: int = 0) -> bytes:
    cb = cls.encode("ascii") + b"\x00"
    return (
        b"\xff\xff\xff\xff\xff\xff\xff\xff"
        + struct.pack(">I", len(cb))
        + cb
        + struct.pack(">HQ", ver, len(payload))
        + payload
    )


def _obj_chain(base_cls: str, sub_cls: str, payload: bytes) -> bytes:
    bb, sb = base_cls.encode("ascii") + b"\x00", sub_cls.encode("ascii") + b"\x00"
    return (
        b"\xff\xff\xff\xff\xff\xff\xff\xfe"
        + struct.pack(">I", len(bb))
        + bb
        + struct.pack(">H", 0)
        + b"\xff\xff\xff\xff\xff\xff\xff\xff"
        + struct.pack(">I", len(sb))
        + sb
        + struct.pack(">HQ", 0, len(payload))
        + payload
    )


def _make_arrange_window_recs(
    vscroll: int = 240,
    zoom_left: float | None = 12.5,
    zoom_right: float = 48.0,
) -> tuple[CprRecord, ...]:
    ctrl_grp = (CprRecord("VerticalScroll", 1, vscroll), CprRecord("DataZoom", 4, 1.0))
    state_children: list[CprRecord] = [CprRecord("Maximized", 1, 1)]
    if zoom_left is not None:
        state_children.append(CprRecord("Zoom Left", 4, zoom_left))
    state_children.extend(
        [
            CprRecord("Zoom Right", 4, zoom_right),
            CprRecord("Controller", 2, (ctrl_grp,), subtype_code=0x0005),
        ]
    )
    state = CprRecord("State", 2, tuple(state_children), subtype_code=0x0006)
    return (CprRecord("Factory ID", 8, "PArrangeWindow", string_encoding="plain_nul"), state)


def _make_simple_window_recs(factory_id: str) -> tuple[CprRecord, ...]:
    state = CprRecord("State", 2, (CprRecord("Maximized", 1, 0),), subtype_code=0x0006)
    return (CprRecord("Factory ID", 8, factory_id, string_encoding="plain_nul"), state)


def _encode_window_group(recs: tuple[CprRecord, ...]) -> bytes:
    return struct.pack(">I", len(recs)) + b"".join(serialize_record(r) for r in recs)


def _make_cpr_with_windows(
    order: tuple[str, ...] = ("Mixer", "PArrangeWindow"),
    *,
    z_order: tuple[int, ...] | None = None,
    pl_order: tuple[str, ...] | None = None,
    pl_z_order: tuple[int, ...] | None = None,
    vscroll: int = 240,
    zoom_left: float | None = 12.5,
    zoom_right: float = 48.0,
    include_window_layouts: bool = True,
    include_project_layouts: bool = True,
    selected_track: bool = True,
    corrupt_wl: bool = False,
) -> bytes:
    def _recs_for(fid: str) -> tuple[CprRecord, ...]:
        if fid == "PArrangeWindow":
            return _make_arrange_window_recs(vscroll=vscroll, zoom_left=zoom_left, zoom_right=zoom_right)
        return _make_simple_window_recs(fid)

    wl_groups = tuple(_recs_for(fid) for fid in order)
    wl_z = z_order if z_order is not None else tuple(range(len(wl_groups)))
    pl_eff_order = pl_order if pl_order is not None else order
    pl_groups = tuple(_recs_for(fid) for fid in pl_eff_order)
    pl_z = (
        pl_z_order
        if pl_z_order is not None
        else (z_order if pl_order is None and z_order is not None else tuple(range(len(pl_groups))))
    )

    ln = _obj_inline("MListNode", encode_bom_string("Track 1") + struct.pack(">IQQI", 0, 0, 0, 0), ver=0)
    trk = _obj_inline("MAudioTrackEvent", struct.pack(">H", 1 if selected_track else 0) + b"\x00" * 24 + ln, ver=1)
    tl = _obj_inline("MTrackList", struct.pack(">IIdHI", 0, 1, 1.0, 0, 1) + trk)
    arr = _obj_inline("PArrangement", _obj_inline("MRoot", b"\x00" * 26 + tl))

    sections: list[tuple[str, bytes]] = [
        ("ROOT", _root_payload("Arrangement1", "PArrangement")),
        ("ARCH", arr),
    ]
    if include_window_layouts:
        if corrupt_wl:
            sections.append(("ROOT", _root_payload("WindowLayouts", "UWindowLayout")))
            sections.append(("ARCH", _obj_chain("CmObject", "UWindowLayout", struct.pack(">IQ", 6, 2) + b"\x00\x00")))
        else:
            wl_footer = struct.pack(f">I{len(wl_z)}I", len(wl_z), *wl_z) + b"\x00\x02\x00\x00\x0d\x70\x00\x00\x09\xd8"
            wl_pay = (
                struct.pack(">IQ", 6, len(wl_groups)) + b"".join(_encode_window_group(g) for g in wl_groups) + wl_footer
            )
            sections.append(("ROOT", _root_payload("WindowLayouts", "UWindowLayout")))
            sections.append(("ARCH", _obj_chain("CmObject", "UWindowLayout", wl_pay)))
    if include_project_layouts:
        ws_group = (
            CprRecord("Name", 8, "None", string_encoding="plain_nul"),
            CprRecord("Window States", 2, pl_groups, subtype_code=0x0005),
            CprRecord("Z-Order", 2, pl_z, subtype_code=0x0002),
            CprRecord("GUID", 8, "AAA111", string_encoding="plain_nul"),
        )
        ws_rec = CprRecord(
            "Workspaces",
            2,
            (
                CprRecord("Active Workspace GUID", 8, "AAA111", string_encoding="plain_nul"),
                CprRecord("Active Workspace Index", 1, 0),
                CprRecord("None Workspace", 2, (ws_group,), subtype_code=0x0005),
            ),
            subtype_code=0x0006,
        )
        pl_pay = struct.pack(">I", 1) + serialize_record(ws_rec)
        sections.append(("ROOT", _root_payload("ProjectLayouts", "FAttributes")))
        sections.append(("ARCH", _obj_chain("CmObject", "FAttributes", pl_pay)))
    return rebuild_rif2_container(sections)


def test_window_view_parsing_and_in_place_set_window_view_round_trip() -> None:
    """Verify WindowLayouts + ProjectLayouts parsing, Z-order swap, scroll/zoom reset, deselection, and diffing."""
    raw_mixer = _make_cpr_with_windows(("Mixer", "PArrangeWindow"), vscroll=420, zoom_left=-0.069, selected_track=True)
    sess_mx = CprSession.from_bytes(raw_mixer)
    assert sess_mx.window_view.active_window == "mixer"
    assert sess_mx.window_view.open_windows == ("Mixer", "PArrangeWindow")
    assert sess_mx.window_view.vertical_scroll == 420
    assert sess_mx.window_view.zoom_left == pytest.approx(-0.069)
    assert sess_mx.window_view.maximized is True
    assert sess_mx.track("Track 1").selected is True

    patched = set_window_view(raw_mixer, "project", vertical_scroll=0, zoom_left=0.0, deselect_tracks=True)
    assert len(patched) == len(raw_mixer)
    sess_proj = CprSession.from_bytes(patched)
    assert sess_proj.window_view.active_window == "project"
    assert sess_proj.window_view.open_windows == ("PArrangeWindow", "Mixer")
    assert sess_proj.window_view.vertical_scroll == 0
    assert sess_proj.window_view.zoom_left == 0.0
    assert sess_proj.track("Track 1").selected is False
    assert "window_view" in sess_proj.to_dict()

    diff = diff_cpr_sessions(sess_mx, sess_proj, include_records=False)
    assert diff.has_changes
    assert diff.window_view_changes["active_window"] == ("mixer", "project")
    assert diff.window_view_changes["vertical_scroll"] == (420, 0)
    assert diff.window_view_changes["zoom_left"] == (-0.069, 0.0)

    # Round-trip back to mixer restoring negative zoom_left matches byte-for-byte
    raw_unselected = _make_cpr_with_windows(
        ("Mixer", "PArrangeWindow"), vscroll=420, zoom_left=-0.069, selected_track=False
    )
    to_proj = set_window_view(raw_unselected, "project", vertical_scroll=0, zoom_left=0.0)
    back_mx = set_window_view(to_proj, "mixer", vertical_scroll=420, zoom_left=-0.069)
    assert back_mx == raw_unselected


def test_non_identity_z_order_three_windows_nan_repair_and_negative_zoom() -> None:
    """Verify non-identity Z-Order (1, 0) & (2, 0, 1), NaN Zoom Left repair, and negative zoom_left preservation."""
    # Real-world Cubase case: entries=[PArrangeWindow, PPoolWindow], Z-Order=(1, 0) -> PPoolWindow is in front!
    pool_front = _make_cpr_with_windows(
        ("PArrangeWindow", "PPoolWindow"), z_order=(1, 0), zoom_left=math.nan, zoom_right=math.inf
    )
    s_pool = CprSession.from_bytes(pool_front)
    assert s_pool.window_view.active_factory_id == "PPoolWindow"
    assert s_pool.window_view.open_windows == ("PPoolWindow", "PArrangeWindow")
    assert s_pool.window_view.zoom_left is None and s_pool.window_view.zoom_right is None

    # Bringing project to front must normalize Z-Order to (0, 1) and repair NaN Zoom Left in-place!
    fixed_proj = set_window_view(pool_front, "project", vertical_scroll=(1 << 63) - 1, zoom_left=-0.05)
    s_fixed = CprSession.from_bytes(fixed_proj)
    assert s_fixed.window_view.active_window == "project"
    assert s_fixed.window_view.open_windows == ("PArrangeWindow", "PPoolWindow")
    assert s_fixed.window_view.vertical_scroll == (1 << 63) - 1
    assert s_fixed.window_view.zoom_left == pytest.approx(-0.05)

    # 3-window non-identity Z-Order (2, 0, 1): [Mixer, PPoolWindow, PArrangeWindow] -> front is PArrangeWindow
    tri = _make_cpr_with_windows(("Mixer", "PPoolWindow", "PArrangeWindow"), z_order=(2, 0, 1))
    assert CprSession.from_bytes(tri).window_view.open_windows == ("PArrangeWindow", "Mixer", "PPoolWindow")
    tri_mixer = set_window_view(tri, "mixer", vertical_scroll=None)
    assert CprSession.from_bytes(tri_mixer).window_view.active_window == "mixer"
    assert CprSession.from_bytes(tri_mixer).window_view.open_windows == ("Mixer", "PArrangeWindow", "PPoolWindow")


def test_window_view_atomicity_corruption_legacy_and_validation_errors() -> None:
    """Verify atomic failure on layout mismatch/corruption, legacy version rejection, and input validation."""
    pl_only = _make_cpr_with_windows(
        ("Mixer", "PArrangeWindow"), include_window_layouts=False, include_project_layouts=True
    )
    assert CprSession.from_bytes(pl_only).window_view.active_window == "mixer"
    assert (
        CprSession.from_bytes(set_window_view(pl_only, "project", vertical_scroll=0)).window_view.active_window
        == "project"
    )

    # Split-brain mismatch (WindowLayouts has no Mixer while ProjectLayouts has Mixer) must fail atomically
    split = _make_cpr_with_windows(("PArrangeWindow",), pl_order=("Mixer", "PArrangeWindow"))
    with pytest.raises(CprNotFoundError, match="Mixer"):
        set_window_view(split, "mixer", vertical_scroll=0)

    # Corrupt WindowLayouts alongside valid ProjectLayouts must raise CprCorruptFileError (never silently skip)
    corrupt_wl = _make_cpr_with_windows(("Mixer", "PArrangeWindow"), corrupt_wl=True)
    with pytest.raises(CprCorruptFileError, match="WindowLayouts"):
        set_window_view(corrupt_wl, "project")

    # Explicit zoom_left on PArrangeWindow missing Zoom Left record raises CprNotFoundError
    no_zl = _make_cpr_with_windows(("Mixer", "PArrangeWindow"), zoom_left=None)
    with pytest.raises(CprNotFoundError, match="Zoom Left"):
        set_window_view(no_zl, "project", zoom_left=0.0)

    # Legacy 32-bit RIFF and Cubase 11 RIF2 raise CprUnsupportedVersionError
    riff_legacy = b"RIFF" + struct.pack("<I", 4) + b"NUND"
    with pytest.raises(CprUnsupportedVersionError):
        set_window_view(riff_legacy, "project")
    cb11_ver = b"Cubase 11.0.0\x00"
    cb11 = rebuild_rif2_container([("ROOT", _root_payload("PAppVersion", "PAppVersion")), ("ARCH", cb11_ver)])
    with pytest.raises(CprUnsupportedVersionError):
        set_window_view(cb11, "project")

    # Strict input validation (including int64 overflow & huge-int float overflow)
    with pytest.raises(CprValidationError, match="view"):
        set_window_view(pl_only, "edit")  # type: ignore[arg-type]
    with pytest.raises(CprValidationError, match="vertical_scroll"):
        set_window_view(pl_only, "project", vertical_scroll=-1)
    with pytest.raises(CprValidationError, match="vertical_scroll"):
        set_window_view(pl_only, "project", vertical_scroll=1 << 63)
    with pytest.raises(CprValidationError, match="vertical_scroll"):
        set_window_view(pl_only, "project", vertical_scroll=True)
    with pytest.raises(CprValidationError, match="zoom_left"):
        set_window_view(pl_only, "project", zoom_left=math.nan)
    with pytest.raises(CprValidationError, match="zoom_left"):
        set_window_view(pl_only, "project", zoom_left=10**400)
    with pytest.raises(CprValidationError, match="deselect_tracks"):
        set_window_view(pl_only, "project", deselect_tracks=1)  # type: ignore[arg-type]

    no_layouts = _make_cpr_with_windows(include_window_layouts=False, include_project_layouts=False)
    assert CprSession.from_bytes(no_layouts).window_view.active_window is None
    with pytest.raises(CprNotFoundError, match="WindowLayouts"):
        set_window_view(no_layouts, "project")
    with pytest.raises(CprCorruptFileError):
        set_window_view(b"not-a-cpr", "project")
