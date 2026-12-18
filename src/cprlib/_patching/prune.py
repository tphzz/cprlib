"""Validated track removal and graph-aware empty folder / bus / VCA pruning for ``cprlib`` (L3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .._core.models import (
    CprCorruptFileError,
    CprNotFoundError,
    CprPruneResult,
    CprUnsupportedVersionError,
    CprValidationError,
)
from .._parsing.archive import ArchiveFolderSpan, ArchiveTrackSpan, scan_archive_structure
from .._parsing.container import find_arch_section, parse_cpr_container, verify_cpr_container
from .._parsing.parser import ParsedCprSession
from .._writing.archive_delete import delete_arrangement_subtrees
from .document import replace_section_payload
from .mixer import clear_dangling_bus_refs, remove_devices_channel_links
from .window_view import prune_layout_track_ids

_NON_DELETABLE_TYPES: frozenset[str] = frozenset({"input", "output"})


@dataclass(frozen=True)
class _SpanHierarchy:
    folder_spans: tuple[ArchiveFolderSpan, ...]
    track_spans: tuple[ArchiveTrackSpan, ...]
    parent_of_folder: tuple[int | None, ...]
    children_of_folder: tuple[tuple[int, ...], ...]
    direct_folder_of_track: tuple[int | None, ...]
    linked_group_of_folder: tuple[int | None, ...]
    tggf_owner_of_track: dict[int, int]


@dataclass(frozen=True)
class _DeletionPlan:
    subtrees: tuple[tuple[int, int, int], ...]
    folder_paths: tuple[tuple[str, ...], ...]
    track_indices: frozenset[int]
    channel_indices: frozenset[int]
    bus_uids: frozenset[int]
    tracks_removed: tuple[str, ...]
    buses_removed: tuple[str, ...]
    vcas_removed: tuple[str, ...]


def _validate_bool_flag(val: object, name: str) -> bool:
    if not isinstance(val, bool):
        raise CprValidationError(f"{name} must be a bool, got {type(val).__name__}")
    return val


def _validate_sequence_arg(val: object, name: str) -> Sequence[object]:
    if isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise CprValidationError(f"{name} must be a sequence (not a bare str/bytes), got {type(val).__name__}")
    return val


def _innermost_enclosing_folder(
    abs_off: int,
    folder_spans: Sequence[ArchiveFolderSpan],
    *,
    exclude_idx: int | None = None,
) -> int | None:
    best_idx: int | None = None
    best_size: int | None = None
    for f_idx, fspan in enumerate(folder_spans):
        if f_idx == exclude_idx:
            continue
        if fspan.abs_list_payload_offset <= abs_off < fspan.abs_list_end_offset:
            size = fspan.abs_list_end_offset - fspan.abs_list_payload_offset
            if best_size is None or size < best_size:
                best_size = size
                best_idx = f_idx
    return best_idx


def _build_span_hierarchy(
    folder_spans: tuple[ArchiveFolderSpan, ...],
    track_spans: tuple[ArchiveTrackSpan, ...],
    arr_base: int,
) -> _SpanHierarchy:
    n_folders = len(folder_spans)
    parent_of_folder: list[int | None] = []
    children_lists: list[list[int]] = [[] for _ in range(n_folders)]
    for f_idx, fspan in enumerate(folder_spans):
        parent_idx = _innermost_enclosing_folder(
            fspan.abs_folder_payload_offset, folder_spans, exclude_idx=f_idx
        )
        parent_of_folder.append(parent_idx)
        if parent_idx is not None:
            children_lists[parent_idx].append(f_idx)

    direct_folder_of_track: list[int | None] = []
    tref_to_idx: dict[int, int] = {}
    for t_idx, tspan in enumerate(track_spans):
        direct_folder_of_track.append(_innermost_enclosing_folder(tspan.abs_payload_offset, folder_spans))
        tref_to_idx[tspan.abs_payload_offset - arr_base - 8] = t_idx

    linked_group_of_folder: list[int | None] = []
    tggf_owner_of_track: dict[int, int] = {}
    for f_idx, fspan in enumerate(folder_spans):
        linked_tidx = tref_to_idx.get(fspan.group_track_ref) if fspan.group_track_ref is not None else None
        linked_group_of_folder.append(linked_tidx)
        if linked_tidx is not None:
            tggf_owner_of_track[linked_tidx] = f_idx

    return _SpanHierarchy(
        folder_spans=folder_spans,
        track_spans=track_spans,
        parent_of_folder=tuple(parent_of_folder),
        children_of_folder=tuple(tuple(ch) for ch in children_lists),
        direct_folder_of_track=tuple(direct_folder_of_track),
        linked_group_of_folder=tuple(linked_group_of_folder),
        tggf_owner_of_track=tggf_owner_of_track,
    )


def _resolve_folder_span_index(raw: object, folder_spans: Sequence[ArchiveFolderSpan]) -> int:
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise CprValidationError(f"Empty folder path is not allowed: {raw!r}")
        exact = [i for i, f in enumerate(folder_spans) if f.folder_path == (stripped,)]
        if exact:
            matches = exact
        else:
            parts = tuple(p.strip() for p in stripped.split("/") if p.strip())
            if not parts:
                raise CprValidationError(f"Empty folder path is not allowed: {raw!r}")
            matches = [i for i, f in enumerate(folder_spans) if f.folder_path == parts]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        parts = tuple(str(p).strip() for p in raw if str(p).strip())
        if not parts:
            raise CprValidationError(f"Empty folder path is not allowed: {raw!r}")
        matches = [i for i, f in enumerate(folder_spans) if f.folder_path == parts]
    else:
        raise CprValidationError(f"folder_path must be a string or tuple of strings, got {raw!r}")
    if not matches:
        raise CprNotFoundError(f"Folder not found: {raw!r}")
    if len(matches) > 1:
        raise CprValidationError(f"Ambiguous folder path {raw!r} matches {len(matches)} folders")
    return matches[0]


def _expand_deleted_folders(root_indices: Sequence[int], hierarchy: _SpanHierarchy) -> set[int]:
    del_folders: set[int] = set()
    stack = list(root_indices)
    while stack:
        f_idx = stack.pop()
        if f_idx in del_folders:
            continue
        fspan = hierarchy.folder_spans[f_idx]
        if fspan.is_system:
            raise CprValidationError(f"Refusing to delete system folder: {'/'.join(fspan.folder_path)!r}")
        del_folders.add(f_idx)
        stack.extend(hierarchy.children_of_folder[f_idx])
    return del_folders


def _build_deletion_plan(
    parsed: ParsedCprSession,
    hierarchy: _SpanHierarchy,
    arr_base: int,
    req_tracks: Sequence[int],
    req_folder_indices: Sequence[int],
) -> _DeletionPlan:
    if len(hierarchy.track_spans) != len(parsed.tracks):
        raise CprCorruptFileError("ArchiveTrackSpan count does not match parsed track count")
    del_folders = _expand_deleted_folders(req_folder_indices, hierarchy)

    del_tids: set[int] = set()
    for idx in req_tracks:
        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < len(parsed.tracks)):
            raise CprNotFoundError(f"Track index out of range: {idx!r}")
        del_tids.add(idx)
    for t_idx, direct_f in enumerate(hierarchy.direct_folder_of_track):
        if direct_f is not None and direct_f in del_folders:
            del_tids.add(t_idx)

    for idx in sorted(del_tids):
        trk = parsed.tracks[idx]
        if trk.is_system or trk.track_type in _NON_DELETABLE_TYPES:
            raise CprValidationError(f"Refusing to delete system or hardware track {trk.name!r}")
        owner_fidx = hierarchy.tggf_owner_of_track.get(idx)
        if owner_fidx is not None and owner_fidx not in del_folders:
            owner_fp = "/".join(hierarchy.folder_spans[owner_fidx].folder_path)
            raise CprValidationError(
                f"Cannot delete folder-linked Group track {trk.name!r} without also deleting folder {owner_fp!r}"
            )
    return _finalize_deletion_plan(parsed, hierarchy, del_folders, del_tids, arr_base)


def _finalize_deletion_plan(
    parsed: ParsedCprSession,
    hierarchy: _SpanHierarchy,
    del_folders: set[int],
    del_tids: set[int],
    arr_base: int,
) -> _DeletionPlan:
    subtrees: list[tuple[int, int, int]] = []
    for f_idx in sorted(del_folders):
        parent_idx = hierarchy.parent_of_folder[f_idx]
        if parent_idx is not None and parent_idx in del_folders:
            continue
        fspan = hierarchy.folder_spans[f_idx]
        if fspan.abs_header_offset is None or fspan.parent_count_abs_offset is None:
            raise CprCorruptFileError(f"Missing relocation coordinates for folder {fspan.name!r}")
        subtrees.append(
            (
                fspan.abs_header_offset - arr_base,
                fspan.abs_folder_end_offset - arr_base,
                fspan.parent_count_abs_offset - arr_base,
            )
        )
    for idx in sorted(del_tids):
        direct_f = hierarchy.direct_folder_of_track[idx]
        if direct_f is not None and direct_f in del_folders:
            continue
        tspan = hierarchy.track_spans[idx]
        if tspan.abs_header_offset is None or tspan.parent_count_abs_offset is None:
            raise CprCorruptFileError(f"Missing relocation coordinates for track {tspan.name!r}")
        subtrees.append(
            (
                tspan.abs_header_offset - arr_base,
                tspan.abs_end_offset - arr_base,
                tspan.parent_count_abs_offset - arr_base,
            )
        )

    ch_indices: set[int] = set()
    bus_uids: set[int] = set()
    tracks_rem: list[str] = []
    buses_rem: list[str] = []
    vcas_rem: list[str] = []
    for idx in sorted(del_tids):
        trk = parsed.tracks[idx]
        if trk.channel_index is not None:
            ch_indices.add(trk.channel_index)
        if trk.bus_uid is not None:
            bus_uids.add(trk.bus_uid)
        if trk.track_type == "vca":
            vcas_rem.append(trk.name)
        elif trk.track_type in ("group", "fx"):
            buses_rem.append(trk.name)
        else:
            tracks_rem.append(trk.name)

    removed_paths = tuple(hierarchy.folder_spans[i].folder_path for i in sorted(del_folders))
    return _DeletionPlan(
        subtrees=tuple(subtrees),
        folder_paths=removed_paths,
        track_indices=frozenset(del_tids),
        channel_indices=frozenset(ch_indices),
        bus_uids=frozenset(bus_uids),
        tracks_removed=tuple(tracks_rem),
        buses_removed=tuple(buses_rem),
        vcas_removed=tuple(vcas_rem),
    )


def _find_orphaned_link_groups(parsed: ParsedCprSession, del_tids: frozenset[int]) -> list[str]:
    removed_ctrl: set[str] = set()
    surviving_groups: set[str] = set()
    for trk in parsed.tracks:
        if trk.index in del_tids:
            if trk.vca_controls_group:
                removed_ctrl.add(trk.vca_controls_group.strip())
        else:
            if trk.vca_controls_group:
                surviving_groups.add(trk.vca_controls_group.strip())
            if trk.vca_group:
                surviving_groups.add(trk.vca_group.strip())
    return sorted(removed_ctrl - surviving_groups)


def _has_surviving_bus_refs(parsed: ParsedCprSession, plan: _DeletionPlan) -> bool:
    if not plan.bus_uids:
        return False
    for ch in parsed.channels:
        if ch.index in plan.channel_indices:
            continue
        if ch.output_bus_uid is not None and ch.output_bus_uid in plan.bus_uids:
            return True
        if any(
            isinstance(sd.destination_id, int)
            and not isinstance(sd.destination_id, bool)
            and sd.destination_id in plan.bus_uids
            for sd in ch.sends
        ):
            return True
        if ch.direct_routing is not None and any(
            sl.destination_uid is not None and sl.destination_uid in plan.bus_uids
            for sl in ch.direct_routing.slots
        ):
            return True
    return False


def _execute_removal(
    data: bytes,
    parsed: ParsedCprSession,
    plan: _DeletionPlan,
    *,
    clean_dangling_refs: bool,
    prune_orphan_link_groups: bool,
) -> CprPruneResult:
    if not plan.subtrees:
        return CprPruneResult(output_bytes=data)

    work = data
    if clean_dangling_refs and _has_surviving_bus_refs(parsed, plan):
        work = clear_dangling_bus_refs(work, plan.bus_uids, skip_channel_indices=plan.channel_indices)

    work_hdr = parse_cpr_container(work, allow_legacy=False)
    work_arr_sec = find_arch_section(work_hdr, "Arrangement1")
    if work_arr_sec is None:
        raise CprCorruptFileError("Arrangement1 ARCH section missing after reference cleanup")
    arr_bytes = work[work_arr_sec.payload_offset : work_arr_sec.end_offset]
    new_arr, removed_tids = delete_arrangement_subtrees(arr_bytes, plan.subtrees)
    result = replace_section_payload(work, work_hdr.sections.index(work_arr_sec), new_arr)

    removed_link_groups: tuple[str, ...] = ()
    if prune_orphan_link_groups:
        orphan_lgs = _find_orphaned_link_groups(parsed, plan.track_indices)
        if orphan_lgs:
            res_hdr = parse_cpr_container(result, allow_legacy=False)
            dev_sec = find_arch_section(res_hdr, "Devices")
            if dev_sec is not None:
                old_dev = result[dev_sec.payload_offset : dev_sec.end_offset]
                new_dev, removed_link_groups = remove_devices_channel_links(old_dev, orphan_lgs)
                if removed_link_groups:
                    result = replace_section_payload(result, res_hdr.sections.index(dev_sec), new_dev)

    if removed_tids:
        result = prune_layout_track_ids(result, removed_tids)

    post_check = verify_cpr_container(result, allow_legacy=False)
    if not post_check.ok:
        raise CprCorruptFileError(f"Pruned .cpr failed container verification: {'; '.join(post_check.errors)}")
    return CprPruneResult(
        output_bytes=result,
        folders_removed=plan.folder_paths,
        tracks_removed=plan.tracks_removed,
        buses_removed=plan.buses_removed,
        vcas_removed=plan.vcas_removed,
        link_groups_removed=removed_link_groups,
        track_ids_removed=removed_tids,
    )


def remove_tracks(
    data: bytes,
    *,
    track_indices: Sequence[int] = (),
    folder_paths: Sequence[str | Sequence[str]] = (),
    clean_dangling_refs: bool = True,
    prune_orphan_link_groups: bool = True,
) -> CprPruneResult:
    """Remove specified folders and/or tracks across ``Arrangement1``, ``Devices``, and Layouts.

    Note: removing an audio track that owns a Pool-referenced ``PAudioClip`` raises
    :class:`CprValidationError` to prevent dangling ``PPool`` references.
    """
    _validate_sequence_arg(track_indices, "track_indices")
    _validate_sequence_arg(folder_paths, "folder_paths")
    _validate_bool_flag(clean_dangling_refs, "clean_dangling_refs")
    _validate_bool_flag(prune_orphan_link_groups, "prune_orphan_link_groups")

    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError("remove_tracks requires a 64-bit RIF2 Cubase 12+ project")
    check = verify_cpr_container(data, allow_legacy=False)
    if not check.ok:
        raise CprCorruptFileError(f"Source .cpr failed container verification: {'; '.join(check.errors)}")
    arr_sec = find_arch_section(header, "Arrangement1")
    if arr_sec is None:
        raise CprCorruptFileError("Arrangement1 ARCH section not found")

    parsed = ParsedCprSession.from_bytes(data, allow_legacy=False)
    track_spans, folder_spans = scan_archive_structure(data, header)
    hierarchy = _build_span_hierarchy(folder_spans, track_spans, arr_sec.payload_offset)
    req_fidxs = [_resolve_folder_span_index(raw_fp, folder_spans) for raw_fp in folder_paths]
    plan = _build_deletion_plan(parsed, hierarchy, arr_sec.payload_offset, track_indices, req_fidxs)
    return _execute_removal(
        data,
        parsed,
        plan,
        clean_dangling_refs=clean_dangling_refs,
        prune_orphan_link_groups=prune_orphan_link_groups,
    )


def _build_routing_index(
    parsed: ParsedCprSession,
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Return ``(outgoing_bus_uids_by_track, initial_feeder_tracks_by_bus_track)``."""
    uid_to_tidx: dict[int, int] = {t.bus_uid: t.index for t in parsed.tracks if t.bus_uid is not None}
    outgoing_uids: dict[int, set[int]] = {}
    feeders_by_bus: dict[int, set[int]] = {t.index: set() for t in parsed.tracks}
    for trk in parsed.tracks:
        targets: set[int] = set()
        if trk.output_bus_uid is not None and trk.output_bus_uid > 0:
            targets.add(trk.output_bus_uid)
        if trk.channel_index is not None and 0 <= trk.channel_index < len(parsed.channels):
            ch = parsed.channels[trk.channel_index]
            for sd in ch.sends:
                if (
                    isinstance(sd.destination_id, int)
                    and not isinstance(sd.destination_id, bool)
                    and sd.destination_id > 0
                ):
                    targets.add(sd.destination_id)
            if ch.direct_routing is not None:
                for sl in ch.direct_routing.slots:
                    if sl.destination_uid is not None and sl.destination_uid > 0:
                        targets.add(sl.destination_uid)
        outgoing_uids[trk.index] = targets
        for tgt_uid in targets:
            dest_tidx = uid_to_tidx.get(tgt_uid)
            if dest_tidx is not None and dest_tidx != trk.index:
                feeders_by_bus[dest_tidx].add(trk.index)
    return outgoing_uids, feeders_by_bus


def _seed_live_tracks(
    parsed: ParsedCprSession,
    linked_grp_indices: frozenset[int],
    initial_feeders: dict[int, set[int]],
    *,
    prune_unused_buses: bool,
    prune_unused_vcas: bool,
    preserve_fx_folders: bool,
) -> set[int]:
    """Return initial root-live track indices before graph reachability propagation."""
    live: set[int] = set()
    for trk in parsed.tracks:
        if trk.is_system or trk.track_type in _NON_DELETABLE_TYPES:
            live.add(trk.index)
        elif trk.track_type == "group":
            if trk.index not in linked_grp_indices and (
                not prune_unused_buses or not initial_feeders.get(trk.index)
            ):
                live.add(trk.index)
        elif trk.track_type == "vca":
            if not prune_unused_vcas:
                live.add(trk.index)
        elif trk.track_type == "fx":
            if preserve_fx_folders:
                live.add(trk.index)
        else:
            live.add(trk.index)
    return live


def _propagate_liveness(
    parsed: ParsedCprSession,
    hierarchy: _SpanHierarchy,
    outgoing_uids: dict[int, set[int]],
    live_tracks: set[int],
    *,
    prune_unused_vcas: bool,
) -> set[int]:
    """Compute least-fixed-point live track and folder-span indices (cycle-free)."""
    uid_to_tidx = {t.bus_uid: t.index for t in parsed.tracks if t.bus_uid is not None}
    vcas_by_group: dict[str, list[int]] = {}
    for trk in parsed.tracks:
        if trk.track_type == "vca" and trk.vca_controls_group:
            vcas_by_group.setdefault(trk.vca_controls_group.strip(), []).append(trk.index)

    live_folders: set[int] = {i for i, f in enumerate(hierarchy.folder_spans) if f.is_system}
    changed = True
    while changed:
        changed = False
        for tidx in list(live_tracks):
            trk = parsed.tracks[tidx]
            for tgt_uid in outgoing_uids.get(tidx, ()):
                dest = uid_to_tidx.get(tgt_uid)
                if dest is not None and dest not in live_tracks:
                    live_tracks.add(dest)
                    changed = True
            if prune_unused_vcas and trk.vca_group:
                for vidx in vcas_by_group.get(trk.vca_group.strip(), ()):
                    if vidx not in live_tracks:
                        live_tracks.add(vidx)
                        changed = True
            direct_f = hierarchy.direct_folder_of_track[tidx]
            if direct_f is not None and direct_f not in live_folders:
                live_folders.add(direct_f)
                changed = True

        for f_idx in list(live_folders):
            parent_idx = hierarchy.parent_of_folder[f_idx]
            if parent_idx is not None and parent_idx not in live_folders:
                live_folders.add(parent_idx)
                changed = True
            linked_tidx = hierarchy.linked_group_of_folder[f_idx]
            if linked_tidx is not None and linked_tidx not in live_tracks:
                live_tracks.add(linked_tidx)
                changed = True
    return live_folders


def prune_empty_folders(
    data: bytes,
    *,
    prune_unused_buses: bool = True,
    prune_unused_vcas: bool = True,
    preserve_fx_folders: bool = True,
) -> CprPruneResult:
    """Iteratively prune empty folders, orphaned downstream Group busses, and unused VCAs."""
    _validate_bool_flag(prune_unused_buses, "prune_unused_buses")
    _validate_bool_flag(prune_unused_vcas, "prune_unused_vcas")
    _validate_bool_flag(preserve_fx_folders, "preserve_fx_folders")

    header = parse_cpr_container(data, allow_legacy=False)
    if not header.is_64bit:
        raise CprUnsupportedVersionError("prune_empty_folders requires a 64-bit RIF2 Cubase 12+ project")
    check = verify_cpr_container(data, allow_legacy=False)
    if not check.ok:
        raise CprCorruptFileError(f"Source .cpr failed container verification: {'; '.join(check.errors)}")
    arr_sec = find_arch_section(header, "Arrangement1")
    if arr_sec is None:
        raise CprCorruptFileError("Arrangement1 ARCH section not found")

    parsed = ParsedCprSession.from_bytes(data, allow_legacy=False)
    track_spans, folder_spans = scan_archive_structure(data, header)
    hierarchy = _build_span_hierarchy(folder_spans, track_spans, arr_sec.payload_offset)
    outgoing_uids, initial_feeders = _build_routing_index(parsed)
    live_tracks = _seed_live_tracks(
        parsed,
        frozenset(hierarchy.tggf_owner_of_track.keys()),
        initial_feeders,
        prune_unused_buses=prune_unused_buses,
        prune_unused_vcas=prune_unused_vcas,
        preserve_fx_folders=preserve_fx_folders,
    )
    live_folders = _propagate_liveness(
        parsed, hierarchy, outgoing_uids, live_tracks, prune_unused_vcas=prune_unused_vcas
    )
    del_fidxs = [i for i in range(len(folder_spans)) if i not in live_folders]
    del_tids = [t.index for t in parsed.tracks if t.index not in live_tracks]
    if not del_fidxs and not del_tids:
        return CprPruneResult(output_bytes=data)

    plan = _build_deletion_plan(parsed, hierarchy, arr_sec.payload_offset, del_tids, del_fidxs)
    return _execute_removal(
        data,
        parsed,
        plan,
        clean_dangling_refs=True,
        prune_orphan_link_groups=prune_unused_vcas,
    )
