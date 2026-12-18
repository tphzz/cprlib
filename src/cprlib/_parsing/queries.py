"""Pure query helpers over parsed ``cprlib`` session models (L2R)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

from .._core.models import (
    CprAutomationLane,
    CprAutomationTarget,
    CprChannel,
    CprFolderNode,
    CprPoolClip,
    CprRelinkEntry,
    CprRelinkReport,
    CprTrack,
    CprValidationError,
)
from .archive import SYSTEM_FOLDER_NAMES


def iter_tracks(
    tracks: Sequence[CprTrack],
    *,
    name: str | None = None,
    track_type: str | None = None,
    include_system: bool = True,
) -> Iterator[CprTrack]:
    """Yield tracks matching optional case-insensitive *name*, *track_type*, and *include_system*."""
    needle = name.casefold() if name is not None else None
    t_needle = track_type.casefold() if track_type is not None else None
    for trk in tracks:
        if not include_system and trk.is_system:
            continue
        if needle is not None and trk.name.casefold() != needle:
            continue
        if t_needle is not None and trk.track_type.casefold() != t_needle:
            continue
        yield trk


def channel_for_track(track: CprTrack, channels: Sequence[CprChannel]) -> CprChannel | None:
    """Resolve the mixer channel bound to *track* by index or case-insensitive name."""
    if track.channel_index is not None and 0 <= track.channel_index < len(channels):
        return channels[track.channel_index]
    needle = track.name.casefold()
    for ch in channels:
        if ch.name.casefold() == needle:
            return ch
    return None


def used_audio_files(tracks: Sequence[CprTrack]) -> tuple[str, ...]:
    """Return sorted unique audio source filenames referenced by arrangement events."""
    found = {ev.source_file for trk in tracks for ev in trk.events if ev.source_file}
    return tuple(sorted(found))


def unused_audio_files(tracks: Sequence[CprTrack], pool_clips: Sequence[CprPoolClip]) -> tuple[str, ...]:
    """Return sorted pool clip filenames not referenced by any arrangement event."""
    used = {f.casefold() for f in used_audio_files(tracks)}
    unused = {clip.filename for clip in pool_clips if clip.filename and clip.filename.casefold() not in used}
    return tuple(sorted(unused))


def build_folder_tree(tracks: Sequence[CprTrack], *, include_system: bool = False) -> tuple[CprFolderNode, ...]:
    """Construct nested :class:`CprFolderNode` trees from ``track.folder_path`` metadata."""
    order: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    by_path: dict[tuple[str, ...], list[CprTrack]] = {}
    for trk in tracks:
        if not trk.folder_path:
            continue
        if not include_system and (trk.is_system or trk.folder_path[0] in SYSTEM_FOLDER_NAMES):
            continue
        for depth in range(1, len(trk.folder_path) + 1):
            prefix = trk.folder_path[:depth]
            if prefix not in seen:
                seen.add(prefix)
                order.append(prefix)
        by_path.setdefault(trk.folder_path, []).append(trk)

    def _build(path: tuple[str, ...]) -> CprFolderNode:
        direct = by_path.get(path, [])
        name = path[-1]
        linked = next((t for t in direct if t.track_type == "group" and t.name == name), None)
        children = [p for p in order if len(p) == len(path) + 1 and p[:-1] == path]
        return CprFolderNode(
            name=name,
            folder_path=path,
            is_system=path[0] in SYSTEM_FOLDER_NAMES,
            has_group_channel=linked is not None,
            track_indices=tuple(t.index for t in direct),
            children=tuple(_build(cp) for cp in children),
            group_track_index=linked.index if linked is not None else None,
            group_channel_index=linked.channel_index if linked is not None else None,
        )

    return tuple(_build(p) for p in order if len(p) == 1)


def vcas_for_track(track: CprTrack, tracks: Sequence[CprTrack]) -> tuple[CprTrack, ...]:
    """Return all VCA Fader tracks controlling *track*'s VCA link group."""
    if not track.vca_group:
        return ()
    return tuple(t for t in tracks if t.track_type == "vca" and t.vca_controls_group == track.vca_group)


def find_automation_lane(track: CprTrack, target: CprAutomationTarget) -> CprAutomationLane | None:
    """Find the automation lane on *track* matching *target* (canonical equality + raw/bypass fallback)."""
    if not isinstance(target, CprAutomationTarget):
        raise CprValidationError(f"target must be a CprAutomationTarget, got {type(target).__name__}")
    for lane in track.automation_lanes:
        if lane.target == target:
            return lane
    if target.kind == "raw":
        want_dp = target.device_path or ""
        for lane in track.automation_lanes:
            if lane.device_path == want_dp and lane.param_id == target.param_id:
                return lane
    if target.kind == "insert_param" and target.param_tag is not None:
        want_pid = target.param_tag << 16
        for lane in track.automation_lanes:
            if (
                lane.target is not None
                and lane.target.kind == "insert_bypass"
                and lane.target.slot_index == target.slot_index
                and lane.param_id == want_pid
            ):
                return lane
    return None


def _build_channel_uid_map(channels: Sequence[CprChannel]) -> dict[int, CprChannel]:
    by_uid: dict[int, CprChannel] = {}
    for ch in channels:
        if ch.bus_uid is not None and ch.bus_uid > 0:
            by_uid.setdefault(ch.bus_uid, ch)
        if ch.output_bus_self_uid is not None and ch.output_bus_self_uid > 0:
            by_uid.setdefault(ch.output_bus_self_uid, ch)
    return by_uid


def _active_output_uids(ch: CprChannel, *, include_sends: bool) -> list[int]:
    uids: list[int] = []
    if ch.output_bus_uid is not None and ch.output_bus_uid > 0 and ch.output_bus_enabled:
        uids.append(ch.output_bus_uid)
    if ch.direct_routing is not None and not ch.direct_routing.bypassed:
        for sl in ch.direct_routing.slots:
            if sl.slot_index > 0 and sl.enabled and sl.destination_uid is not None and sl.destination_uid > 0:
                uids.append(sl.destination_uid)
    if include_sends:
        for send in ch.sends:
            if send.enabled and isinstance(send.destination_id, int) and not isinstance(send.destination_id, bool):
                if send.destination_id > 0:
                    uids.append(send.destination_id)
    return uids


def _is_downstream_of_solo(
    target_channel_index: int,
    channels: Sequence[CprChannel],
    by_uid: dict[int, CprChannel],
) -> bool:
    """BFS over enabled main outputs, active direct routes, and sends from unmuted soloed sources."""
    queue: deque[CprChannel] = deque(
        ch for ch in channels if ch.soloed and not ch.muted and ch.channel_type not in ("output", "input", "vca")
    )
    visited: set[int] = {ch.index for ch in queue}
    while queue:
        cur = queue.popleft()
        for uid in _active_output_uids(cur, include_sends=True):
            nxt = by_uid.get(uid)
            if nxt is None or nxt.index in visited or nxt.muted:
                continue
            if nxt.index == target_channel_index:
                return True
            visited.add(nxt.index)
            queue.append(nxt)
    return False


def _has_unmuted_output_path(ch: CprChannel, by_uid: dict[int, CprChannel]) -> bool:
    if ch.channel_type == "output":
        return True
    stack: list[tuple[CprChannel, bool]] = [(ch, False)]
    in_path: set[int] = set()
    dead: set[int] = set()
    while stack:
        cur, exiting = stack.pop()
        if exiting:
            in_path.discard(cur.index)
            dead.add(cur.index)
            continue
        if cur.index in dead or cur.index in in_path:
            continue
        has_configured_out = (cur.output_bus_uid is not None and cur.output_bus_uid > 0) or (
            cur.direct_routing is not None and any(s.slot_index > 0 for s in cur.direct_routing.slots)
        )
        targets = _active_output_uids(cur, include_sends=False)
        if not targets:
            if not has_configured_out:
                return True
            dead.add(cur.index)
            continue
        in_path.add(cur.index)
        stack.append((cur, True))
        for uid in targets:
            nxt = by_uid.get(uid)
            if nxt is None or nxt.index in in_path:
                return True
            if nxt.muted or nxt.index in dead:
                continue
            if nxt.channel_type == "output":
                return True
            stack.append((nxt, False))
    return False


def is_track_audible(
    track: CprTrack,
    tracks: Sequence[CprTrack],
    channels: Sequence[CprChannel],
) -> bool:
    """Return ``True`` if *track*'s signal is audible under Cubase Mute, Solo, Direct Routing, and output-bus rules."""
    _ = tracks
    ch = channel_for_track(track, channels)
    if ch is None or ch.channel_type == "vca" or ch.muted:
        return False
    by_uid = _build_channel_uid_map(channels)
    any_solo = any(c.soloed for c in channels if c.channel_type not in ("output", "input", "vca"))
    if any_solo and not ch.soloed:
        if ch.channel_type not in ("group", "fx", "output") or not _is_downstream_of_solo(ch.index, channels, by_uid):
            return False
    return _has_unmuted_output_path(ch, by_uid)


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _is_safe_filename(filename: str) -> bool:
    if not filename or filename != filename.strip():
        return False
    if "\x00" in filename or "/" in filename or "\\" in filename or ":" in filename:
        return False
    if filename in (".", ".."):
        return False
    p = Path(filename)
    return not p.is_absolute() and len(p.parts) == 1


def _resolve_expected_dir(raw_dir: str | None, project_path: Path | None) -> Path | None:
    if not raw_dir or "\x00" in raw_dir:
        return None
    d = Path(raw_dir)
    if d.is_absolute():
        return d
    if project_path is None:
        return None
    try:
        base = project_path.resolve()
        resolved = (base / d).resolve()
        resolved.relative_to(base)
        return resolved
    except (OSError, ValueError):
        return None


def _resolve_clip_path(
    clip: CprPoolClip,
    project_path: Path | None,
    search_paths: tuple[Path, ...],
) -> CprRelinkEntry:
    filename = clip.filename or ""
    if not _is_safe_filename(filename):
        return CprRelinkEntry(clip.name, filename, None, None, "missing")
    exp_dir = _resolve_expected_dir(clip.directory, project_path)
    expected = (exp_dir / filename) if exp_dir is not None else None
    if expected is not None and _safe_is_file(expected):
        return CprRelinkEntry(clip.name, filename, str(expected), str(expected), "found")
    candidates: list[Path] = []
    if project_path is not None:
        candidates.append(project_path / "Audio" / filename)
        candidates.append(project_path / filename)
    orig_dir = _resolve_expected_dir(clip.orig_directory, project_path)
    if orig_dir is not None:
        candidates.append(orig_dir / filename)
    for sdir in search_paths:
        candidates.append(sdir / filename)
    for cand in candidates:
        if _safe_is_file(cand):
            status: Literal["found", "relocated"] = "found" if expected is None else "relocated"
            return CprRelinkEntry(clip.name, filename, str(expected) if expected else None, str(cand), status)
    return CprRelinkEntry(clip.name, filename, str(expected) if expected else None, None, "missing")


def relink_check(
    pool_clips: Sequence[CprPoolClip],
    *,
    project_dir: str | Path | None = None,
    search_dirs: Sequence[str | Path] = (),
) -> CprRelinkReport:
    """Check whether each Audio Pool clip exists at its recorded path, ``<project>/Audio/``, or *search_dirs*.

    Clips with empty or ``None`` ``filename`` are excluded from ``total_clips``. Unsafe filenames
    containing path separators, drive prefixes, or ``..`` are never probed on disk and report ``"missing"``.
    """
    project_path = Path(project_dir) if project_dir is not None else None
    search_paths = tuple(Path(d) for d in search_dirs)
    entries = tuple(_resolve_clip_path(clip, project_path, search_paths) for clip in pool_clips if clip.filename)
    found = sum(1 for e in entries if e.status == "found")
    relocated = sum(1 for e in entries if e.status == "relocated")
    missing = sum(1 for e in entries if e.status == "missing")
    return CprRelinkReport(
        total_clips=len(entries),
        found_count=found,
        relocated_count=relocated,
        missing_count=missing,
        entries=entries,
    )
