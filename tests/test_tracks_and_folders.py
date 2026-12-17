"""Synthetic tests for Steinberg 64-bit ARCH folder/track hierarchy, routing, VCAs, colors, and patchers."""

from __future__ import annotations

import struct

import pytest

from cprlib import (
    CprCorruptFileError,
    CprNotFoundError,
    CprRecord,
    CprSession,
    CprValidationError,
    build_folder_tree,
    deselect_all_tracks,
    diff_cpr_sessions,
    patch_track_color,
    vcas_for_track,
    verify_cpr_container,
)
from cprlib.constants import (
    REC_SUBTYPE_INT64_ARRAY,
    REC_SUBTYPE_OBJECT,
    REC_SUBTYPE_RECORD_ARRAY,
    REC_TYPE_CONTAINER,
    REC_TYPE_INT64,
    REC_TYPE_STRING,
)
from cprlib.lowlevel import (
    encode_bom_string,
    read_archive_object_header,
    rebuild_rif2_container,
    scan_archive_structure,
    serialize_record_sequence,
)


def _len_ascii(text: str, *, nul: bool = True) -> bytes:
    raw = text.encode("ascii") + (b"\x00" if nul else b"")
    return struct.pack(">I", len(raw)) + raw


def _obj_inline(cls_name: str, payload: bytes, *, ver: int = 0) -> bytes:
    return b"\xff\xff\xff\xff\xff\xff\xff\xff" + _len_ascii(cls_name) + struct.pack(">HQ", ver, len(payload)) + payload


def _obj_ref(ref_off: int, payload: bytes) -> bytes:
    return struct.pack(">QQ", 0x8000000000000000 | ref_off, len(payload)) + payload


def _make_channel_rec(
    name: str,
    ch_type: int,
    *,
    width_types: tuple[int, ...] = (),
    bus_uid: int | None = None,
    out_self_uid: int | None = None,
    in_uid: int | None = None,
    out_uid: int | None = None,
    phase_invert: bool = False,
    vca_group: str | None = None,
    vca_ctrl: str | None = None,
    child_bus: tuple[tuple[str, int], ...] = (),
) -> bytes:
    recs: list[CprRecord] = [
        CprRecord("Name", REC_TYPE_CONTAINER, (CprRecord("String", REC_TYPE_STRING, name),), REC_SUBTYPE_OBJECT),
        CprRecord("Type", REC_TYPE_INT64, ch_type),
        CprRecord("InputPhase", REC_TYPE_INT64, 1 if phase_invert else 0),
    ]
    if bus_uid is not None:
        own_kids: list[CprRecord] = [
            CprRecord("Name", REC_TYPE_STRING, name),
            CprRecord("Bus UID", REC_TYPE_INT64, bus_uid),
            CprRecord(
                "Input Arrangement",
                REC_TYPE_CONTAINER,
                (CprRecord("Type", REC_TYPE_CONTAINER, width_types, REC_SUBTYPE_INT64_ARRAY),),
                REC_SUBTYPE_OBJECT,
            ),
        ]
        if child_bus:
            groups = tuple(
                (CprRecord("Name", REC_TYPE_STRING, cn), CprRecord("Bus UID", REC_TYPE_INT64, cu))
                for cn, cu in child_bus
            )
            own_kids.append(CprRecord("Child Bus", REC_TYPE_CONTAINER, groups, REC_SUBTYPE_RECORD_ARRAY))
        recs.append(CprRecord("OwnInputBus", REC_TYPE_CONTAINER, tuple(own_kids), REC_SUBTYPE_OBJECT))
    if out_self_uid is not None:
        recs.append(
            CprRecord(
                "OutputBus",
                REC_TYPE_CONTAINER,
                (CprRecord("Name", REC_TYPE_STRING, name), CprRecord("Bus UID", REC_TYPE_INT64, out_self_uid)),
                REC_SUBTYPE_OBJECT,
            )
        )
    if in_uid is not None:
        recs.append(
            CprRecord(
                "InputBusValue", REC_TYPE_CONTAINER, (CprRecord("Value", REC_TYPE_INT64, in_uid),), REC_SUBTYPE_OBJECT
            )
        )
    if out_uid is not None:
        recs.append(
            CprRecord(
                "OutputBusValue", REC_TYPE_CONTAINER, (CprRecord("Value", REC_TYPE_INT64, out_uid),), REC_SUBTYPE_OBJECT
            )
        )
    if vca_group is not None:
        recs.append(CprRecord("GroupName", REC_TYPE_STRING, vca_group))
    if vca_ctrl is not None:
        recs.append(CprRecord("GroupToControl", REC_TYPE_STRING, vca_ctrl))
    return serialize_record_sequence(recs)


def _track_body(
    name: str,
    ch_bytes: bytes,
    *,
    selected: bool = False,
    color_idx: int | None = None,
    notepad_bytes: bytes | None = None,
) -> bytes:
    node = _obj_inline("MListNode", encode_bom_string(name))
    prop_parts: list[bytes] = []
    if color_idx is not None:
        prop_parts.append(b"braF" + struct.pack(">Hq", 1, color_idx))
    if notepad_bytes is not None:
        prop_parts.append(b"daPN" + struct.pack(">H", 0x0022) + _obj_inline("UTextEditorBuffer", notepad_bytes))
    props = struct.pack(">I", len(prop_parts)) + b"".join(prop_parts)
    return struct.pack(">H", 1 if selected else 0) + b"\x00" * 24 + node + props + ch_bytes


def _tracklist_payload(list_name: str, children: list[bytes]) -> bytes:
    name_bytes = encode_bom_string(list_name) if list_name else struct.pack(">I", 0)
    return name_bytes + struct.pack(">IdHI", 1, 1.0, 0, len(children)) + b"".join(children)


def _folder_body(
    list_name: str,
    children: list[bytes],
    tracklist_ref_off: int,
    *,
    selected: bool = False,
    is_system_fved: bool = False,
    has_tggf: bool = False,
) -> bytes:
    props: list[bytes] = []
    if is_system_fved:
        props.append(b"FveD" + struct.pack(">H", 1) + b"\x00\x00\x00\x00FAsM")
    if has_tggf:
        props.append(b"tGgF" + struct.pack(">HQ", 0x0012, 0x100))
    tail = struct.pack(">I", len(props)) + b"".join(props)
    return (
        struct.pack(">H", 1 if selected else 0)
        + b"\x00" * 24
        + _obj_ref(tracklist_ref_off, _tracklist_payload(list_name, children))
        + tail
    )


def _build_archive_cpr(
    *,
    include_palette: bool = True,
    duplicate_track_name: bool = False,
    notepad_decoy: bool = False,
) -> bytes:
    ver_fields = _len_ascii("Cubase") + _len_ascii("Version 16.0.5")
    ver_arch = _len_ascii("PAppVersion") + struct.pack(">HQ", 2, len(ver_fields)) + ver_fields
    tl_ref = 89

    # Localized German system folder (FveD) containing Main Out (linked to Devices)
    sys_io = _obj_inline(
        "MFolderTrack",
        _folder_body(
            "Eingang/Ausgang",
            [_obj_inline("MDeviceTrackEvent", _track_body("Main Out", b""))],
            tl_ref,
            selected=True,
            is_system_fved=True,
        ),
    )
    drums_grp = _obj_inline(
        "MDeviceTrackEvent",
        _track_body("FLD_DRUMS", _make_channel_rec("FLD_DRUMS", 2, width_types=(1, 2), bus_uid=37, out_uid=6)),
    )
    kick_trk = _obj_inline(
        "MAudioTrackEvent",
        _track_body(
            "TRK_MONO_01",
            _make_channel_rec(
                "TRK_MONO_01",
                1,
                width_types=(0,),
                bus_uid=35,
                in_uid=3,
                out_uid=37,
                phase_invert=True,
                vca_group="Group 1",
            ),
            selected=True,
            color_idx=0,
        ),
    )
    # Decoy b"braF\x00\x01" inside Track Notepad must NOT be treated as a track color!
    decoy_bytes = b"note braF\x00\x01\x00\x00\x00\x00\x00\x00\x00\x05 end" if notepad_decoy else None
    dup_name = "TRK_MONO_01" if duplicate_track_name else "VCA_DRUMS"
    vca_trk = _obj_inline(
        "MDeviceTrackEvent",
        _track_body(
            dup_name,
            _make_channel_rec(dup_name, 19, vca_ctrl="Group 1"),
            color_idx=1 if duplicate_track_name else None,
            notepad_bytes=decoy_bytes,
        ),
    )
    folder_drums_1 = _obj_inline(
        "MFolderTrack", _folder_body("FLD_DRUMS", [drums_grp, kick_trk, vca_trk], tl_ref, selected=True, has_tggf=True)
    )
    folder_drums_2 = _obj_inline("MFolderTrack", _folder_body("FLD_DRUMS", [], tl_ref))
    folder_unnamed = _obj_inline("MFolderTrack", _folder_body("", [], tl_ref))

    top_tl = _obj_inline("MTrackList", _tracklist_payload("", [sys_io, folder_drums_1, folder_drums_2, folder_unnamed]))
    cs_body = (
        encode_bom_string("Event Colors")
        + struct.pack(">I", 2)
        + encode_bom_string("Color 1")
        + b"\xff\xe5\x36\x36"
        + encode_bom_string("Color 2")
        + b"\xff\xe5\x76\x36"
    )
    color_set = (
        (b"\xff\xff\xff\xff" + _len_ascii("UColorSet") + struct.pack(">HQ", 0, len(cs_body)) + cs_body)
        if include_palette
        else b""
    )
    mroot = _obj_inline("MRoot", b"\x00" * 26 + top_tl + color_set)
    arr_arch = _obj_inline("PArrangement", mroot)
    dev_arch = _make_channel_rec(
        "Stereo In", 7, width_types=(1, 2), bus_uid=1, out_self_uid=2, child_bus=(("Left", 3),)
    ) + _make_channel_rec("Main Out", 8, width_types=(1, 2), bus_uid=6)
    return rebuild_rif2_container(
        [
            ("ROOT", _len_ascii("Version", nul=False) + _len_ascii("PAppVersion", nul=False)),
            ("ARCH", ver_arch),
            ("ROOT", _len_ascii("Arrangement1", nul=False) + _len_ascii("PArrangement", nul=False)),
            ("ARCH", arr_arch),
            ("ROOT", _len_ascii("Devices", nul=False) + _len_ascii("FAttributes", nul=False)),
            ("ARCH", dev_arch),
        ]
    )


def test_archive_tracks_folders_routing_vca_palette_and_in_place_patchers() -> None:
    raw = _build_archive_cpr(notepad_decoy=True)
    assert verify_cpr_container(raw).ok is True

    sess = CprSession.from_bytes(raw)
    # Localized FveD German system folder excluded by default; duplicate sibling FLD_DRUMS & unnamed folder preserved!
    user_folders = sess.folder_tree()
    assert [f.name for f in user_folders] == ["FLD_DRUMS", "FLD_DRUMS", ""]
    assert user_folders[0].has_group_channel is True and user_folders[1].track_indices == ()
    assert user_folders[0].group_track_index == sess.track("FLD_DRUMS").index
    assert user_folders[0].group_channel_index == sess.channel("FLD_DRUMS").index
    assert user_folders[1].has_group_channel is False
    assert user_folders[1].group_track_index is None and user_folders[1].group_channel_index is None
    all_folders = sess.folder_tree(include_system=True)
    assert all_folders[0].name == "Eingang/Ausgang" and all_folders[0].is_system is True
    assert [f.name for f in build_folder_tree(sess.tracks)] == ["FLD_DRUMS"]

    # System Devices track Main Out linked deterministically; section_name populated
    main_out_trk = sess.track("Main Out")
    assert main_out_trk.track_type == "output" and main_out_trk.channels == 2 and main_out_trk.bus_uid == 6
    assert sess.channel("Main Out").section_name == "Devices"
    assert sess.channel("TRK_MONO_01").section_name == "Arrangement1"
    assert sess.channel("TRK_MONO_01").phase_invert is True

    mono = sess.track("TRK_MONO_01")
    assert mono.channels == 1 and mono.input_bus_name == "Stereo In (Left)" and mono.output_bus_name == "FLD_DRUMS"
    assert mono.selected is True and mono.color_index == 0 and mono.color_hex == "#e53636"
    # Notepad decoy braF on VCA_DRUMS must NOT be misread as a track color!
    vca = sess.track("VCA_DRUMS")
    assert vca.color_index is None and vcas_for_track(mono, sess.tracks) == (vca,)

    # deselect_all_tracks clears BOTH tracks AND MFolderTrack selection flags
    desel = deselect_all_tracks(raw)
    assert len(desel) == len(raw) and verify_cpr_container(desel).ok is True
    trks_d, flds_d = scan_archive_structure(desel, CprSession.from_bytes(desel).header)
    assert not any(t.selected for t in trks_d) and not any(f.selected for f in flds_d)

    # patch_track_color + diff_cpr_sessions track_changes
    recolored = patch_track_color(desel, "TRK_MONO_01", 1)
    diff = diff_cpr_sessions(CprSession.from_bytes(desel), CprSession.from_bytes(recolored), include_records=False)
    assert diff.has_changes is True and diff.track_changes["TRK_MONO_01"]["color_index"] == (0, 1)


def test_archive_safety_duplicate_names_bounds_and_malformed_headers() -> None:
    # Duplicate track names rejected unless track_index is supplied
    dup_raw = _build_archive_cpr(duplicate_track_name=True)
    with pytest.raises(CprValidationError):
        patch_track_color(dup_raw, "TRK_MONO_01", 1)
    patched = patch_track_color(dup_raw, "TRK_MONO_01", 0, track_index=3)
    assert CprSession.from_bytes(patched).tracks[3].color_index == 0

    # Overflow, missing palette, missing braF, missing track
    raw = _build_archive_cpr()
    with pytest.raises(CprValidationError):
        patch_track_color(raw, "TRK_MONO_01", 1 << 63)
    with pytest.raises(CprValidationError):
        patch_track_color(raw, "VCA_DRUMS", 0)
    with pytest.raises(CprNotFoundError):
        patch_track_color(raw, "MissingTrack", 0)
    with pytest.raises(CprCorruptFileError):
        patch_track_color(_build_archive_cpr(include_palette=False), "TRK_MONO_01", 0)

    # Malformed inline class chain must NOT pollute class_table
    tbl: dict[int, tuple[str, int]] = {}
    bad_chain = (
        b"\xff\xff\xff\xff\xff\xff\xff\xfe"
        + _len_ascii("GoodSuper")
        + struct.pack(">H", 0)
        + b"\xff\xff\xff\xff\x12\x34\x56\x78"
    )
    assert read_archive_object_header(bad_chain, 0, tbl) is None and tbl == {}


def test_tggf_resolves_external_group_channel_and_ignores_non_group_target() -> None:
    """Folder tGgF ref resolves a Group track outside the folder and rejects non-group targets."""
    ver_fields = _len_ascii("Cubase") + _len_ascii("Version 16.0.5")
    ver_arch = _len_ascii("PAppVersion") + struct.pack(">HQ", 2, len(ver_fields)) + ver_fields

    pa_hdr_len = 8 + len(_len_ascii("PArrangement")) + 2 + 8
    mroot_hdr_len = 8 + len(_len_ascii("MRoot")) + 2 + 8
    tl_off = pa_hdr_len + mroot_hdr_len + 26
    tl_hdr_len = 8 + len(_len_ascii("MTrackList")) + 2 + 8
    child0_off = tl_off + tl_hdr_len + 4 + 18

    ext_grp_body = _track_body("EXT_DRUMS_BUS", _make_channel_rec("EXT_DRUMS_BUS", 2, width_types=(1, 2), bus_uid=40))
    ext_grp_hdr_len = 8 + len(_len_ascii("MDeviceTrackEvent")) + 2
    ext_grp_ref = child0_off + ext_grp_hdr_len
    ext_grp = _obj_inline("MDeviceTrackEvent", ext_grp_body)

    audio_off = child0_off + len(ext_grp)
    audio_body = _track_body("RAW_AUDIO", _make_channel_rec("RAW_AUDIO", 1, width_types=(0,), bus_uid=41))
    audio_ref = audio_off + 8 + len(_len_ascii("MAudioTrackEvent")) + 2
    audio_trk = _obj_inline("MAudioTrackEvent", audio_body)

    def _folder_with_ref(name: str, target_ref: int) -> bytes:
        tail = struct.pack(">I", 1) + b"tGgF" + struct.pack(">HQ", 0x0012, target_ref)
        body = struct.pack(">H", 0) + b"\x00" * 24 + _obj_ref(tl_off, _tracklist_payload(name, [])) + tail
        return _obj_inline("MFolderTrack", body)

    fld_ext = _folder_with_ref("DRUMS", ext_grp_ref)
    fld_bad = _folder_with_ref("NON_GROUP_TARGET", audio_ref)
    fld_zero = _folder_with_ref("NULL_REF", 0)
    fld_dangling = _folder_with_ref("DANGLING_REF", 0xDEADBEEF)
    top_tl = _obj_inline("MTrackList", _tracklist_payload("", [ext_grp, audio_trk, fld_ext, fld_bad, fld_zero, fld_dangling]))
    arr_arch = _obj_inline("PArrangement", _obj_inline("MRoot", b"\x00" * 26 + top_tl))
    raw = rebuild_rif2_container(
        [
            ("ROOT", _len_ascii("Version", nul=False) + _len_ascii("PAppVersion", nul=False)),
            ("ARCH", ver_arch),
            ("ROOT", _len_ascii("Arrangement1", nul=False) + _len_ascii("PArrangement", nul=False)),
            ("ARCH", arr_arch),
        ]
    )

    sess = CprSession.from_bytes(raw)
    ext_trk = sess.track("EXT_DRUMS_BUS")
    ext_ch = sess.channel("EXT_DRUMS_BUS")
    tree = sess.folder_tree()
    assert [f.name for f in tree] == ["DRUMS", "NON_GROUP_TARGET", "NULL_REF", "DANGLING_REF"]
    assert tree[0].has_group_channel is True
    assert tree[0].group_track_index == ext_trk.index
    assert tree[0].group_channel_index == ext_ch.index
    assert tree[1].has_group_channel is True and tree[1].group_track_index is None and tree[1].group_channel_index is None
    assert tree[2].has_group_channel is False and tree[2].group_track_index is None and tree[2].group_channel_index is None
    assert tree[3].has_group_channel is True and tree[3].group_track_index is None and tree[3].group_channel_index is None

    _spans, folder_spans = scan_archive_structure(raw, sess.header)
    by_name = {fs.name: fs for fs in folder_spans}
    assert by_name["DRUMS"].group_track_ref == ext_grp_ref
    assert by_name["NULL_REF"].group_track_ref is None and by_name["NULL_REF"].has_group_link is False
    assert by_name["DANGLING_REF"].group_track_ref == 0xDEADBEEF

    exported = sess.to_dict()["folders"]
    assert exported[0]["group_track_index"] == ext_trk.index
    assert exported[0]["group_channel_index"] == ext_ch.index

    # Fallback build_folder_tree matches same-name direct child Group tracks with exact distinct indices
    fb_sess = CprSession.from_bytes(_build_archive_cpr())
    fallback = build_folder_tree(fb_sess.tracks)
    assert len(fallback) == 1
    assert fallback[0].group_track_index == fb_sess.track("FLD_DRUMS").index
    assert fallback[0].group_channel_index == fb_sess.channel("FLD_DRUMS").index
    assert fallback[0].group_track_index != fallback[0].group_channel_index
