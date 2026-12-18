"""Unit tests for track/folder removal, inline class promotion, layout pruning, and orphan pruning."""

from __future__ import annotations

import struct

import pytest

from cprlib import (
    CprNotFoundError,
    CprRecord,
    CprSession,
    CprSessionBuilder,
    CprSessionEditor,
    CprValidationError,
    prune_empty_folders,
    remove_tracks,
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
    clear_dangling_bus_refs,
    collect_archive_objects,
    delete_arrangement_subtrees,
    encode_arch_classref,
    encode_arch_inline_chain,
    extract_channels,
    find_arch_section,
    find_child,
    iter_channel_record_blocks,
    locate_track_id_map,
    parse_cpr_container,
    promote_inline_class,
    prune_layout_track_ids,
    rebuild_rif2_container,
    remove_devices_channel_links,
    replace_section_payload,
    serialize_record,
    serialize_record_sequence,
)


def _build_mixed_template_bytes() -> bytes:
    """Build a synthetic mix template with active, empty, nested, FX, parallel, and VCA chains."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_link_group("Group 1", "VCA_EMPTY")
    b.add_link_group("Group 2", "VCA_DRUMS")
    b.add_link_group("Group 3", "VCA_KICK")
    b.add_link_group("Group 4", "VCA_SNARE")
    b.add_link_group("Group 5", "VCA_ORPHAN")

    b.add_folder("FLD_EMPTY_BASIC")

    f_emp = b.add_folder("FLD_EMPTY_GRP")
    b.add_group_channel("GRP_EMPTY", folder=f_emp, link_to_folder=True, output_bus="BUS_MIX", vca_group="Group 1")
    b.add_vca_fader("VCA_EMPTY", folder=f_emp, controls_group="Group 1")

    f_drm = b.add_folder("FLD_DRUMS")
    b.add_group_channel("GRP_DRUMS", folder=f_drm, link_to_folder=True, output_bus="BUS_MIX", vca_group="Group 2")
    f_kik = b.add_folder("FLD_KICK", parent=f_drm)
    b.add_group_channel("GRP_KICK", folder=f_kik, link_to_folder=True, output_bus="GRP_DRUMS", vca_group="Group 3")
    b.add_vca_fader("VCA_KICK", folder=f_kik, controls_group="Group 3", vca_group="Group 2")
    (
        b.add_audio_track("TRK_KICK", folder=f_kik, output_bus="GRP_KICK")
        .add_send("FX_VERB", level_db=-10.0)
        .add_send("GRP_PARALLEL", level_db=-6.0)
    )
    f_snr = b.add_folder("FLD_SNARE", parent=f_drm)
    b.add_group_channel("GRP_SNARE", folder=f_snr, link_to_folder=True, output_bus="GRP_DRUMS", vca_group="Group 4")
    b.add_vca_fader("VCA_SNARE", folder=f_snr, controls_group="Group 4", vca_group="Group 2")

    f_orp = b.add_folder("FLD_ORPHAN_CHAIN")
    b.add_group_channel(
        "GRP_ORPHAN_SUB", folder=f_orp, link_to_folder=True, output_bus="BUS_ORPHAN_MID", vca_group="Group 5"
    )
    b.add_group_channel("BUS_ORPHAN_MID", output_bus="BUS_MIX")
    b.add_vca_fader("VCA_ORPHAN", controls_group="Group 5")

    b.add_group_channel("GRP_PARALLEL", output_bus="BUS_MIX")
    b.add_group_channel("BUS_MIX", output_bus="Stereo Out")
    b.add_vca_fader("VCA_DRUMS", controls_group="Group 2")

    f_fx = b.add_folder("FLD_FX")
    b.add_group_channel("GRP_FX", folder=f_fx, link_to_folder=True, output_bus="BUS_MIX")
    b.add_fx_channel("FX_VERB", folder=f_fx, output_bus="GRP_FX")
    b.add_fx_channel("FX_UNUSED", folder=f_fx, output_bus="GRP_FX")

    return b.build_bytes()


def _make_tracklists_section_bytes(tids: list[int]) -> bytes:
    """Construct a minimal WindowLayouts/ProjectLayouts ARCH payload with parallel TrackLists."""
    uid_rec = CprRecord(
        name="UID",
        type_code=REC_TYPE_CONTAINER,
        subtype_code=REC_SUBTYPE_INT64_ARRAY,
        value=tuple(tids),
    )
    entry_groups = tuple(
        (
            CprRecord(name="Height", type_code=REC_TYPE_INT64, subtype_code=0, value=56),
            CprRecord(name="TrackViewHeight", type_code=REC_TYPE_INT64, subtype_code=0, value=48),
            CprRecord(name="EditorHeight", type_code=REC_TYPE_INT64, subtype_code=0, value=0),
            CprRecord(name="EditState", type_code=REC_TYPE_INT64, subtype_code=0, value=0),
        )
        for _ in tids
    )
    entry_rec = CprRecord(
        name="TrackListEntry",
        type_code=REC_TYPE_CONTAINER,
        subtype_code=REC_SUBTYPE_RECORD_ARRAY,
        value=entry_groups,
    )
    tl_rec = CprRecord(
        name="TrackLists",
        type_code=REC_TYPE_CONTAINER,
        subtype_code=REC_SUBTYPE_RECORD_ARRAY,
        value=((uid_rec, entry_rec),),
    )
    rec_bytes = serialize_record(
        CprRecord(name="Name", type_code=REC_TYPE_STRING, subtype_code=0, value="Workspace")
    ) + serialize_record(tl_rec)
    return encode_arch_inline_chain([("FAttributes", 1)], struct.pack(">I", 2) + rec_bytes)


def test_prune_empty_folders_cascades_buses_vcas_and_is_idempotent() -> None:
    """Graph-aware pruning removes empty folders, orphan buses, and VCAs while preserving active paths."""
    raw = _build_mixed_template_bytes()
    res = prune_empty_folders(raw)
    assert verify_cpr_container(res.output_bytes, allow_legacy=False).ok
    assert set(res.folders_removed) == {
        ("FLD_EMPTY_BASIC",),
        ("FLD_EMPTY_GRP",),
        ("FLD_DRUMS", "FLD_SNARE"),
        ("FLD_ORPHAN_CHAIN",),
    }
    assert set(res.buses_removed) == {"GRP_EMPTY", "GRP_SNARE", "GRP_ORPHAN_SUB", "BUS_ORPHAN_MID"}
    assert set(res.vcas_removed) == {"VCA_EMPTY", "VCA_SNARE", "VCA_ORPHAN"}
    assert set(res.link_groups_removed) == {"Group 1", "Group 4", "Group 5"}
    assert res.total_removed == len(res.folders_removed) + len(res.buses_removed) + len(res.vcas_removed)

    after = CprSession.from_bytes(res.output_bytes)
    names = {t.name for t in after.tracks}
    assert {"Stereo Out", "GRP_DRUMS", "GRP_KICK", "VCA_KICK", "TRK_KICK", "GRP_PARALLEL", "BUS_MIX"} <= names
    assert {"VCA_DRUMS", "GRP_FX", "FX_VERB", "FX_UNUSED"} <= names
    assert not ({"GRP_EMPTY", "VCA_EMPTY", "GRP_SNARE", "VCA_SNARE", "GRP_ORPHAN_SUB", "BUS_ORPHAN_MID", "VCA_ORPHAN"} & names)
    assert {lg.group_id for lg in after.link_groups} == {"Group 2", "Group 3"}

    # Second call is a byte-identical no-op
    res2 = prune_empty_folders(res.output_bytes)
    assert res2.total_removed == 0
    assert res2.output_bytes == res.output_bytes


def test_prune_options_keep_buses_vcas_or_prune_unused_fx() -> None:
    """Verify prune_unused_buses, prune_unused_vcas, and preserve_fx_folders flags individually."""
    raw = _build_mixed_template_bytes()

    # Keep standalone downstream buses
    keep_bus = prune_empty_folders(raw, prune_unused_buses=False)
    after_kb = CprSession.from_bytes(keep_bus.output_bytes)
    assert "BUS_ORPHAN_MID" in {t.name for t in after_kb.tracks}
    assert "GRP_EMPTY" not in {t.name for t in after_kb.tracks}

    # Keep VCAs (folders containing VCAs survive to avoid deleting those VCAs)
    keep_vca = prune_empty_folders(raw, prune_unused_vcas=False)
    after_kv = CprSession.from_bytes(keep_vca.output_bytes)
    assert {"VCA_EMPTY", "VCA_SNARE", "VCA_ORPHAN"} <= {t.name for t in after_kv.tracks}
    assert ("FLD_EMPTY_BASIC",) in keep_vca.folders_removed

    # Prune unused FX while preserving Send-targeted FX_VERB
    prune_fx = prune_empty_folders(raw, preserve_fx_folders=False)
    after_fx = CprSession.from_bytes(prune_fx.output_bytes)
    fx_names = {t.name for t in after_fx.tracks if t.track_type == "fx"}
    assert fx_names == {"FX_VERB"}
    assert "FX_UNUSED" in prune_fx.buses_removed


def test_prune_breaks_folder_vca_external_orphan_bus_cycle() -> None:
    """Forward reachability cleanly prunes an empty folder whose VCA controls an external orphan bus."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_link_group("Group 1", "VCA_CYCLE")
    f_live = b.add_folder("LIVE")
    b.add_audio_track("Vocal", folder=f_live, output_bus="Stereo Out")

    f_dead = b.add_folder("DEAD")
    b.add_group_channel("GRP_DEAD", folder=f_dead, link_to_folder=True, output_bus="BUS_DEAD_EXT")
    b.add_vca_fader("VCA_CYCLE", folder=f_dead, controls_group="Group 1")
    b.add_group_channel("BUS_DEAD_EXT", output_bus="Stereo Out", vca_group="Group 1")

    res = prune_empty_folders(b.build_bytes())
    assert verify_cpr_container(res.output_bytes, allow_legacy=False).ok
    assert ("DEAD",) in res.folders_removed
    assert set(res.buses_removed) == {"GRP_DEAD", "BUS_DEAD_EXT"}
    assert res.vcas_removed == ("VCA_CYCLE",)
    assert res.link_groups_removed == ("Group 1",)
    after = CprSession.from_bytes(res.output_bytes)
    assert {t.name for t in after.tracks} == {"Stereo Out", "Vocal"}


def test_remove_tracks_clears_dangling_send_direct_routing_and_output_refs() -> None:
    """Deleting targeted buses clears Send, Direct Routing, and Output bus refs on surviving tracks."""
    raw = _build_mixed_template_bytes()
    sess = CprSession.from_bytes(raw)
    fx_idx = sess.track("FX_VERB").index
    par_idx = sess.track("GRP_PARALLEL").index

    res = remove_tracks(raw, track_indices=[fx_idx, par_idx])
    assert verify_cpr_container(res.output_bytes, allow_legacy=False).ok
    after = CprSession.from_bytes(res.output_bytes)
    kick = after.channel("TRK_KICK")
    assert kick.sends == ()
    assert kick.output_bus_name == "GRP_KICK"
    # Verify raw SendFolder Slot records have Output/Value == 0 and On == 0
    kick_recs = next(recs for _off, name, recs in iter_channel_record_blocks(res.output_bytes) if name == "TRK_KICK")
    sf_rec = find_child(kick_recs, "SendFolder")
    assert sf_rec is not None and isinstance(sf_rec.value, tuple)
    slot_arr = find_child(sf_rec.value, "Slot")
    assert slot_arr is not None and isinstance(slot_arr.value, tuple)
    for slot_grp in slot_arr.value:
        out_rec = find_child(slot_grp, "Output")
        val_rec = find_child(out_rec.value, "Value") if (out_rec and isinstance(out_rec.value, tuple)) else None
        assert val_rec is None or val_rec.value == 0
        on_rec = find_child(slot_grp, "On")
        assert on_rec is None or on_rec.value == 0

    # Primary output clearing when deleting a standalone bus targeted by an audio track
    b = CprSessionBuilder()
    b.add_group_channel("BUS_TMP", output_bus="Stereo Out")
    b.add_audio_track("Gtr", output_bus="BUS_TMP")
    raw2 = b.build_bytes()
    s2 = CprSession.from_bytes(raw2)
    res2 = remove_tracks(raw2, track_indices=[s2.track("BUS_TMP").index])
    after2 = CprSession.from_bytes(res2.output_bytes)
    assert after2.channel("Gtr").output_bus_uid is None
    assert after2.channel("Gtr").output_bus_name is None

    # Direct Routing + SendFolder OldOn clearing via clear_dangling_bus_refs on a synthetic channel record
    dr_slots = (
        (
            CprRecord(
                name="Output",
                type_code=REC_TYPE_CONTAINER,
                subtype_code=REC_SUBTYPE_OBJECT,
                value=(CprRecord(name="Value", type_code=REC_TYPE_INT64, subtype_code=0, value=77),),
            ),
            CprRecord(name="On", type_code=REC_TYPE_INT64, subtype_code=0, value=1),
        ),
        (
            CprRecord(
                name="Output",
                type_code=REC_TYPE_CONTAINER,
                subtype_code=REC_SUBTYPE_OBJECT,
                value=(CprRecord(name="Value", type_code=REC_TYPE_INT64, subtype_code=0, value=99),),
            ),
            CprRecord(name="On", type_code=REC_TYPE_INT64, subtype_code=0, value=1),
        ),
    )
    send_slots = (
        (
            CprRecord(
                name="Output",
                type_code=REC_TYPE_CONTAINER,
                subtype_code=REC_SUBTYPE_OBJECT,
                value=(CprRecord(name="Value", type_code=REC_TYPE_INT64, subtype_code=0, value=99),),
            ),
            CprRecord(name="OldOn", type_code=REC_TYPE_INT64, subtype_code=0, value=1),
        ),
    )
    ch_recs = (
        CprRecord(
            name="Name",
            type_code=REC_TYPE_CONTAINER,
            subtype_code=REC_SUBTYPE_OBJECT,
            value=(CprRecord(name="String", type_code=REC_TYPE_STRING, subtype_code=0, value="TRK_DR"),),
        ),
        CprRecord(
            name="SendFolder",
            type_code=REC_TYPE_CONTAINER,
            subtype_code=REC_SUBTYPE_OBJECT,
            value=(
                CprRecord(
                    name="Slot",
                    type_code=REC_TYPE_CONTAINER,
                    subtype_code=REC_SUBTYPE_RECORD_ARRAY,
                    value=send_slots,
                ),
            ),
        ),
        CprRecord(
            name="directRoutingFolder",
            type_code=REC_TYPE_CONTAINER,
            subtype_code=REC_SUBTYPE_OBJECT,
            value=(
                CprRecord(
                    name="Slot",
                    type_code=REC_TYPE_CONTAINER,
                    subtype_code=REC_SUBTYPE_RECORD_ARRAY,
                    value=dr_slots,
                ),
            ),
        ),
    )
    dr_cpr = rebuild_rif2_container([("ARCH", serialize_record_sequence(ch_recs))])
    cleaned = clear_dangling_bus_refs(dr_cpr, frozenset({99}))
    ch_after = extract_channels(cleaned, parse_cpr_container(cleaned, allow_legacy=False))[0]
    assert ch_after.sends == ()
    assert ch_after.direct_routing is not None
    assert [(sl.slot_index, sl.destination_uid, sl.enabled) for sl in ch_after.direct_routing.slots] == [
        (1, 77, True),
    ]


def test_remove_tracks_validation_guards_system_hardware_and_tggf_integrity() -> None:
    """Refuse deleting hardware outputs, system folders, invalid indices, or bare tGgF Group tracks."""
    raw = _build_mixed_template_bytes()
    sess = CprSession.from_bytes(raw)
    out_idx = next(t.index for t in sess.tracks if t.track_type == "output")
    tggf_grp_idx = sess.track("GRP_EMPTY").index

    with pytest.raises(CprValidationError, match="system or hardware"):
        remove_tracks(raw, track_indices=[out_idx])
    with pytest.raises(CprValidationError, match="system folder") as exc_str:
        remove_tracks(raw, folder_paths=["Input/Output"])
    assert not isinstance(exc_str.value, CprNotFoundError)
    with pytest.raises(CprValidationError, match="system folder") as exc_tup:
        remove_tracks(raw, folder_paths=[("Input/Output",)])
    assert not isinstance(exc_tup.value, CprNotFoundError)
    with pytest.raises(CprValidationError, match="folder-linked Group track"):
        remove_tracks(raw, track_indices=[tggf_grp_idx])
    with pytest.raises(CprNotFoundError):
        remove_tracks(raw, track_indices=[9999])
    with pytest.raises(CprNotFoundError):
        remove_tracks(raw, track_indices=[True])
    with pytest.raises(CprNotFoundError):
        remove_tracks(raw, folder_paths=["NO_SUCH_FOLDER"])
    # Strict public input validation (bare str/bytes & non-bool flags)
    with pytest.raises(CprValidationError):
        remove_tracks(raw, folder_paths="FLD_EMPTY_BASIC")  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        remove_tracks(raw, clean_dangling_refs=1)  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        prune_empty_folders(raw, prune_unused_buses="yes")  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        prune_layout_track_ids(raw, [True])
    with pytest.raises(CprValidationError):
        prune_layout_track_ids(raw, "12")  # type: ignore[arg-type]
    with pytest.raises(CprValidationError):
        remove_devices_channel_links(b"", "Group 1")  # type: ignore[arg-type]


def test_inline_class_promotion_and_batched_subtree_deletion() -> None:
    """Promoting an inline ARCH class from a deleted object keeps later class-refs valid."""
    b = CprSessionBuilder()
    b.add_folder("F1")
    b.add_folder("F2")
    b.add_folder("F3")
    raw = b.build_bytes()
    hdr = parse_cpr_container(raw, allow_legacy=False)
    arr_sec = find_arch_section(hdr, "Arrangement1")
    assert arr_sec is not None
    arr = raw[arr_sec.payload_offset : arr_sec.end_offset]

    # Inject a custom inline class inside F1's first span and two class-refs in F2/F3 via direct unit check
    custom_inline = encode_arch_inline_chain([("PTrackIconData", 2)], b"\x00" * 8)
    pa_prefix = b"\x00" * 16
    obj1_off = len(pa_prefix)
    # Build standalone minimal ARCH stream: PArrangement -> [inline PTrackIconData, ref1, ref2]
    fake_stream_inner = pa_prefix + custom_inline
    root_hdr_len = len(encode_arch_inline_chain([("PArrangement", 0)], b""))
    def_off = root_hdr_len + obj1_off
    ref1 = encode_arch_classref(def_off, b"\x11" * 8)
    ref2 = encode_arch_classref(def_off, b"\x22" * 8)
    synth_arr = encode_arch_inline_chain([("PArrangement", 0)], fake_stream_inner + ref1 + ref2)

    ref1_pos = def_off + len(custom_inline)
    promoted, delta = promote_inline_class(synth_arr, def_off, ref1_pos)
    assert delta == len(custom_inline) - 8 - 8 - 8  # 29-byte inline header minus 8-byte classref = 21 B
    ct, objs = collect_archive_objects(promoted)
    assert ref1_pos in ct and ct[ref1_pos] == ("PTrackIconData", 2)
    ref2_new_pos = ref1_pos + len(ref1) + delta
    raw_ref2 = struct.unpack_from(">Q", promoted, ref2_new_pos)[0]
    assert raw_ref2 == ((1 << 63) | ref1_pos)

    # Also verify deleting F1 in a real builder Arrangement1 promotes MFolderTrack inline class onto F2
    res = remove_tracks(raw, folder_paths=["F1"])
    assert verify_cpr_container(res.output_bytes, allow_legacy=False).ok
    after = CprSession.from_bytes(res.output_bytes)
    assert [f.name for f in after.folder_tree()] == ["F2", "F3"]
    hdr2 = parse_cpr_container(res.output_bytes, allow_legacy=False)
    arr2_sec = find_arch_section(hdr2, "Arrangement1")
    assert arr2_sec is not None
    arr2 = res.output_bytes[arr2_sec.payload_offset : arr2_sec.end_offset]
    ct2, _ = collect_archive_objects(arr2)
    _, _, entries2 = locate_track_id_map(arr2, ct2)
    assert len(entries2) == len(locate_track_id_map(arr, collect_archive_objects(arr)[0])[2]) - 1

    # No-op empty deletion list returns identical bytes
    unchanged, tids = delete_arrangement_subtrees(arr, ())
    assert unchanged == arr and tids == ()


def test_prune_layout_track_ids_shrinks_parallel_tracklists_by_114_bytes_per_entry() -> None:
    """Removing Track IDs shrinks WindowLayouts and ProjectLayouts TrackLists by exactly 114 B/row."""
    raw = CprSessionBuilder().build_bytes()
    hdr = parse_cpr_container(raw, allow_legacy=False)
    wl_sec = find_arch_section(hdr, "WindowLayouts")
    pl_sec = find_arch_section(hdr, "ProjectLayouts")
    assert wl_sec is not None and pl_sec is not None

    tl_payload = _make_tracklists_section_bytes([10, 20, 30, 40])
    seeded = replace_section_payload(raw, hdr.sections.index(wl_sec), tl_payload)
    hdr_s = parse_cpr_container(seeded, allow_legacy=False)
    pl_s = find_arch_section(hdr_s, "ProjectLayouts")
    assert pl_s is not None
    seeded = replace_section_payload(seeded, hdr_s.sections.index(pl_s), tl_payload)

    pruned = prune_layout_track_ids(seeded, [20, 40])
    assert verify_cpr_container(pruned, allow_legacy=False).ok
    hdr_a = parse_cpr_container(seeded, allow_legacy=False)
    hdr_b = parse_cpr_container(pruned, allow_legacy=False)
    for name in ("WindowLayouts", "ProjectLayouts"):
        sa = find_arch_section(hdr_a, name)
        sb = find_arch_section(hdr_b, name)
        assert sa is not None and sb is not None
        assert sb.payload_size - sa.payload_size == -2 * 114
        # Surviving UIDs 10 and 30 remain present; 20 and 40 are absent
        body = pruned[sb.payload_offset : sb.end_offset]
        assert struct.pack(">q", 10) in body and struct.pack(">q", 30) in body
        assert struct.pack(">q", 20) not in body and struct.pack(">q", 40) not in body


def test_editor_prune_and_remove_tracks_with_transactional_rollback() -> None:
    """CprSessionEditor supports fluent pruning/removal, last_prune_result, and rollback on error."""
    raw = _build_mixed_template_bytes()
    ed = CprSessionEditor.from_bytes(raw)
    assert ed.last_prune_result is None
    ed.prune_empty_folders()
    assert ed.last_prune_result is not None
    assert ed.last_prune_result.total_removed > 0
    pruned_bytes = ed.to_bytes()
    saved_res = ed.last_prune_result

    with pytest.raises(CprNotFoundError):
        with ed:
            ed.remove_tracks(folder_paths=["FLD_FX"])
            assert ed.last_prune_result != saved_res
            ed.remove_tracks(folder_paths=["DOES_NOT_EXIST"])

    assert ed.to_bytes() == pruned_bytes
    assert ed.last_prune_result == saved_res


def test_backref_scanner_skips_arch_headers_and_leaf_boundaries_without_corruption() -> None:
    """Unskipped ARCH object headers/u64 sizes never falsely match earlier obj_refs (e.g. 0x10ff)."""
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_link_group("Group 1", "VCA1")
    fa = b.add_folder("DuA")
    b.add_group_channel("GRP_D1", folder=fa, link_to_folder=True, output_bus="Stereo Out", vca_group="Group 1")
    b.add_vca_fader("VCA1", folder=fa, controls_group="Group 1")
    fb = b.add_folder("DuB")
    b.add_group_channel("GRP_D2", folder=fb, link_to_folder=True, output_bus="Stereo Out")
    b.add_audio_track("LiveTrack", output_bus="Stereo Out")
    raw = b.build_bytes()

    def _psp_payload(cpr: bytes) -> bytes:
        hdr = parse_cpr_container(cpr, allow_legacy=False)
        arr_sec = find_arch_section(hdr, "Arrangement1")
        assert arr_sec is not None
        arr = cpr[arr_sec.payload_offset : arr_sec.end_offset]
        _, objs = collect_archive_objects(arr)
        sp = next(s for s in objs.values() if s.class_name == "PersistentSoundProfiles")
        return arr[sp.payload_offset : sp.end_offset]

    orig_psp = _psp_payload(raw)
    res_rm = remove_tracks(raw, folder_paths=["DuA"])
    assert verify_cpr_container(res_rm.output_bytes, allow_legacy=False).ok
    assert _psp_payload(res_rm.output_bytes) == orig_psp

    res_pr = prune_empty_folders(raw)
    assert verify_cpr_container(res_pr.output_bytes, allow_legacy=False).ok
    assert _psp_payload(res_pr.output_bytes) == orig_psp
    assert {t.name for t in CprSession.from_bytes(res_pr.output_bytes).tracks} == {"Stereo Out", "LiveTrack"}


def test_duplicate_sibling_folder_names_prune_by_span_identity_and_reject_ambiguous_remove() -> None:
    """Duplicate sibling folders prune cleanly by span identity and reject ambiguous folder_paths."""
    # Case 1: Two empty sibling folders named "Dup" (3-byte in-place rename from DuA/DuB)
    b1 = CprSessionBuilder()
    b1.add_link_group("Group 1", "VCA_ONE")
    f1 = b1.add_folder("DuA")
    b1.add_group_channel("GRP_D1_X", folder=f1, link_to_folder=True, output_bus="Stereo Out", vca_group="Group 1")
    b1.add_vca_fader("VCA_ONE", folder=f1, controls_group="Group 1")
    f2 = b1.add_folder("DuB")
    b1.add_group_channel("GRP_D2_Y", folder=f2, link_to_folder=True, output_bus="Stereo Out")
    b1.add_audio_track("Live", output_bus="Stereo Out")
    raw1 = b1.build_bytes().replace(b"DuA\x00", b"Dup\x00").replace(b"DuB\x00", b"Dup\x00")

    with pytest.raises(CprValidationError, match="Ambiguous folder path"):
        remove_tracks(raw1, folder_paths=["Dup"])

    res1 = prune_empty_folders(raw1)
    assert verify_cpr_container(res1.output_bytes, allow_legacy=False).ok
    after1 = CprSession.from_bytes(res1.output_bytes)
    assert {t.name for t in after1.tracks} == {"Stereo Out", "Live"}
    assert after1.link_groups == ()
    assert len(res1.folders_removed) == 2

    # Case 2: One empty "Dup" sibling + one live "Dup" sibling -> only the empty one is pruned
    b2 = CprSessionBuilder()
    f_empty = b2.add_folder("DuA")
    b2.add_group_channel("GRP_DEAD", folder=f_empty, link_to_folder=True, output_bus="Stereo Out")
    f_live = b2.add_folder("DuB")
    b2.add_group_channel("GRP_ALIVE", folder=f_live, link_to_folder=True, output_bus="Stereo Out")
    b2.add_audio_track("Vocal", folder=f_live, output_bus="GRP_ALIVE")
    raw2 = b2.build_bytes().replace(b"DuA\x00", b"Dup\x00").replace(b"DuB\x00", b"Dup\x00")
    res2 = prune_empty_folders(raw2)
    assert verify_cpr_container(res2.output_bytes, allow_legacy=False).ok
    after2 = CprSession.from_bytes(res2.output_bytes)
    assert {t.name for t in after2.tracks} == {"Stereo Out", "GRP_ALIVE", "Vocal"}
    assert len(res2.folders_removed) == 1


def test_multiclass_inline_promotion_preserves_superclass_chain_and_validates_inputs(tmp_path) -> None:
    """Promoting a derived inline class preserves 0xFFFFFFFFFFFFFFFE base headers; clip deletion raises CprValidationError."""
    chain_obj = encode_arch_inline_chain([("BaseDemo", 1), ("LeafDemo", 2)], b"\xaa" * 8)
    root_hdr_len = len(encode_arch_inline_chain([("PArrangement", 0)], b""))
    base_off = root_hdr_len + 16
    base_hdr_len = 8 + 4 + len(b"BaseDemo\x00") + 2
    leaf_off = base_off + base_hdr_len
    ref1 = encode_arch_classref(leaf_off, b"\x11" * 8)
    ref2 = encode_arch_classref(leaf_off, b"\x22" * 8)
    synth = encode_arch_inline_chain([("PArrangement", 0)], b"\x00" * 16 + chain_obj + ref1 + ref2)

    ref1_pos = base_off + len(chain_obj)
    promoted, delta = promote_inline_class(synth, leaf_off, ref1_pos)
    ct, _objs = collect_archive_objects(promoted)
    assert ct.get(ref1_pos) == ("BaseDemo", 1)
    assert ct.get(ref1_pos + base_hdr_len) == ("LeafDemo", 2)
    ref2_new_pos = ref1_pos + len(ref1) + delta
    assert struct.unpack_from(">Q", promoted, ref2_new_pos)[0] == ((1 << 63) | (ref1_pos + base_hdr_len))

    # Reject unregistered offset in promote_inline_class
    with pytest.raises(CprValidationError):
        promote_inline_class(synth, 0x9999, ref1_pos)

    # Removing an audio track that owns a Pool-referenced PAudioClip raises CprValidationError (not CprCorruptFileError)
    from cprlib import write_placeholder_wav

    wav = write_placeholder_wav(tmp_path / "kick.wav", duration_sec=0.1, sample_rate=48000)
    b = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
    b.add_audio_track("ClipTrack", output_bus="Stereo Out").add_event(str(wav), start_sec=0.0)
    cpr_with_clip = b.build_bytes()
    s_clip = CprSession.from_bytes(cpr_with_clip)
    with pytest.raises(CprValidationError, match="PAudioClip"):
        remove_tracks(cpr_with_clip, track_indices=[s_clip.track("ClipTrack").index])
