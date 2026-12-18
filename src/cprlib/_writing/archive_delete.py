"""Batched Steinberg 64-bit ``ARCH`` subtree deletion and inline class promotion for ``cprlib`` (L2W)."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
import struct

from .._core.archive_codec import build_archive_class_table, read_archive_object_header
from .._core.models import CprCorruptFileError, CprValidationError
from .archive import (
    ArchObjectSpan,
    ArchRelocationOp,
    collect_all_archive_refs,
    collect_archive_objects,
    splice_arrangement_bytes,
)

_CLASS_CHAIN_BASE: int = 0xFFFFFFFFFFFFFFFE
_CLASS_CHAIN_LEAF: int = 0xFFFFFFFFFFFFFFFF
_CLASSREF_BIT: int = 1 << 63


def _in_ranges(pos: int, ranges: Sequence[tuple[int, int]]) -> bool:
    for s, e in ranges:
        if pos < s:
            return False
        if pos < e:
            return True
    return False


def _coalesce_subtrees(
    arr_len: int,
    subtrees: Sequence[tuple[int, int, int]],
) -> tuple[list[tuple[int, int]], dict[int, int]]:
    """Validate and deduplicate ``(start, end, parent_count_off)`` subtrees into disjoint outer ranges."""
    if not subtrees:
        return [], {}
    for s, e, cnt_off in subtrees:
        if s < 0 or e <= s or e > arr_len:
            raise CprValidationError(f"Invalid deletion span [{s}, {e}) for {arr_len}-byte Arrangement1")
        if cnt_off < 0 or cnt_off + 4 > arr_len:
            raise CprValidationError(f"Invalid parent child_count_offset 0x{cnt_off:x}")

    ordered = sorted(subtrees, key=lambda item: (item[0], -item[1]))
    del_ranges: list[tuple[int, int]] = []
    decrements: dict[int, int] = {}
    for s, e, cnt_off in ordered:
        if del_ranges:
            ps, pe = del_ranges[-1]
            if ps <= s and e <= pe:
                continue  # Nested inside an already-deleted parent folder
            if s < pe:
                raise CprValidationError(f"Partially overlapping deletion spans [{ps}, {pe}) and [{s}, {e})")
        del_ranges.append((s, e))
        decrements[cnt_off] = decrements.get(cnt_off, 0) + 1

    for cnt_off in decrements:
        for s, e in del_ranges:
            if s < cnt_off + 4 and cnt_off < e:
                raise CprValidationError(
                    f"parent child_count_offset 0x{cnt_off:x} overlaps deleted span [{s}, {e})"
                )
    return del_ranges, decrements


def _extract_concrete_inline_header(arr: bytes, def_off: int) -> bytes:
    """Validate and return concrete inline header bytes (``0xFFFFFFFFFFFFFFFF | name | ver``) for *def_off*."""
    if def_off < 0 or def_off + 14 > len(arr):
        raise CprCorruptFileError(f"Truncated inline class definition at 0x{def_off:x}")
    marker = struct.unpack_from(">Q", arr, def_off)[0]
    if marker not in (_CLASS_CHAIN_BASE, _CLASS_CHAIN_LEAF):
        raise CprValidationError(f"Offset 0x{def_off:x} is not an inline ARCH class header (marker=0x{marker:016x})")
    ln = int(struct.unpack_from(">I", arr, def_off + 8)[0])
    hdr_end = def_off + 12 + ln + 2
    if not (2 <= ln <= 128) or hdr_end > len(arr):
        raise CprCorruptFileError(f"Invalid inline class name length {ln} at 0x{def_off:x}")
    name_raw = arr[def_off + 12 : def_off + 12 + ln]
    if name_raw[-1] != 0 or not all(32 <= b < 127 for b in name_raw[:-1]):
        raise CprValidationError(f"Invalid non-ASCII inline class name at 0x{def_off:x}")
    return struct.pack(">Q", _CLASS_CHAIN_LEAF) + arr[def_off + 8 : hdr_end]


def _extract_inline_chain_for_promotion(
    arr: bytes,
    old_def_off: int,
    objs: dict[int, ArchObjectSpan],
) -> tuple[bytes, int, list[tuple[int, int]]]:
    """Return ``(chain_header_bytes, leaf_rel_offset, [(old_off, rel_off), ...])`` preserving base chains."""
    leaf_bytes = _extract_concrete_inline_header(arr, old_def_off)
    owner = next(
        (sp for sp in objs.values() if sp.header_offset < old_def_off < sp.payload_offset),
        None,
    )
    if owner is None:
        return leaf_bytes, 0, [(old_def_off, 0)]
    pos = owner.header_offset
    prefix_parts: list[bytes] = []
    old_to_rel: list[tuple[int, int]] = []
    rel_cursor = 0
    while pos < old_def_off:
        if pos + 14 > len(arr):
            return leaf_bytes, 0, [(old_def_off, 0)]
        marker = struct.unpack_from(">Q", arr, pos)[0]
        if marker != _CLASS_CHAIN_BASE:
            return leaf_bytes, 0, [(old_def_off, 0)]
        ln = int(struct.unpack_from(">I", arr, pos + 8)[0])
        nxt = pos + 12 + ln + 2
        if not (2 <= ln <= 128) or nxt > old_def_off:
            return leaf_bytes, 0, [(old_def_off, 0)]
        name_raw = arr[pos + 12 : pos + 12 + ln]
        if name_raw[-1] != 0 or not all(32 <= b < 127 for b in name_raw[:-1]):
            return leaf_bytes, 0, [(old_def_off, 0)]
        seg = arr[pos:nxt]
        prefix_parts.append(seg)
        old_to_rel.append((pos, rel_cursor))
        rel_cursor += len(seg)
        pos = nxt
    if pos != old_def_off:
        return leaf_bytes, 0, [(old_def_off, 0)]
    old_to_rel.append((old_def_off, rel_cursor))
    return b"".join(prefix_parts) + leaf_bytes, rel_cursor, old_to_rel


def promote_inline_class(arr: bytes, old_def_off: int, target_ref_pos: int) -> tuple[bytes, int]:
    """Promote inline class (plus any ``0xFFFFFFFFFFFFFFFE`` base chain) onto surviving *target_ref_pos*.

    Returns ``(updated_arr, byte_delta)``. Every surviving class-ref after *target_ref_pos*
    that referenced *old_def_off* (or its promoted base-chain entries) is retargeted accordingly.
    """
    if target_ref_pos < 0 or target_ref_pos + 16 > len(arr):
        raise CprValidationError(f"Invalid target_ref_pos 0x{target_ref_pos:x}")
    raw_ref = struct.unpack_from(">Q", arr, target_ref_pos)[0]
    if not (raw_ref & _CLASSREF_BIT) or (raw_ref & 0x7FFFFFFFFFFFFFFF) != old_def_off:
        raise CprValidationError(f"Offset 0x{target_ref_pos:x} is not a class-ref targeting 0x{old_def_off:x}")

    class_table, objs = collect_archive_objects(arr)
    if old_def_off not in class_table:
        raise CprValidationError(f"Offset 0x{old_def_off:x} is not a registered inline class definition")

    hdr_bytes, _leaf_rel, promoted_map = _extract_inline_chain_for_promotion(arr, old_def_off, objs)
    remap_by_old = {old_off: target_ref_pos + rel for old_off, rel in promoted_map}
    delta = len(hdr_bytes) - 8
    refs = collect_all_archive_refs(arr, class_table, objs)
    later_sites = [
        (pos, remap_by_old[tgt])
        for pos, tgt in refs.classref_sites
        if tgt in remap_by_old and pos > target_ref_pos
    ]

    spliced = bytearray(
        splice_arrangement_bytes(
            arr,
            ArchRelocationOp(start=target_ref_pos, end=target_ref_pos + 8, replacement=hdr_bytes),
        )
    )
    for pos, new_tgt in later_sites:
        struct.pack_into(">Q", spliced, pos + delta, _CLASSREF_BIT | new_tgt)
    return bytes(spliced), delta


def _promote_deleted_inline_classes(
    arr: bytes,
    del_ranges: list[tuple[int, int]],
    decrements: dict[int, int],
) -> tuple[bytes, list[tuple[int, int]], dict[int, int]]:
    """Promote any inline class defined inside *del_ranges* that surviving objects still reference."""
    cur_arr = arr
    cur_ranges = list(del_ranges)
    cur_decs = dict(decrements)
    for _ in range(256):
        class_table, objs = collect_archive_objects(cur_arr)
        refs = collect_all_archive_refs(cur_arr, class_table, objs, excluded_ranges=cur_ranges)
        earliest_by_def: dict[int, int] = {}
        for pos, tgt in refs.classref_sites:
            if _in_ranges(tgt, cur_ranges) and tgt not in earliest_by_def:
                earliest_by_def[tgt] = pos
        if not earliest_by_def:
            return cur_arr, cur_ranges, cur_decs
        def_off, first_pos = min(earliest_by_def.items(), key=lambda kv: kv[1])
        cur_arr, delta = promote_inline_class(cur_arr, def_off, first_pos)
        cur_ranges = [
            (s if s < first_pos else s + delta, e if e <= first_pos else e + delta)
            for s, e in cur_ranges
        ]
        cur_decs = {(off if off < first_pos else off + delta): cnt for off, cnt in cur_decs.items()}
    raise CprCorruptFileError("Exceeded inline class promotion limit (256)")


def _apply_multi_edit_patches(
    arr: bytes,
    edits: Sequence[tuple[int, int, bytes]],
    objs: dict[int, ArchObjectSpan],
    decrements: dict[int, int],
    classref_sites: Sequence[tuple[int, int]],
    backref_sites: Sequence[tuple[int, int]],
) -> bytes:
    """Concatenate multi-edit slices and relocate enclosing sizes, child counts, and refs in one pass."""
    starts = [s for s, _e, _r in edits]
    edit_ends = [e for _s, e, _r in edits]
    deltas = [len(rep) - (e - s) for s, e, rep in edits]
    cum_delta: list[int] = [0]
    for d in deltas:
        cum_delta.append(cum_delta[-1] + d)

    def map_pos(p: int) -> int:
        return p + cum_delta[bisect_right(edit_ends, p)]

    chunks: list[bytes] = []
    cursor = 0
    for s, e, rep in edits:
        chunks.append(arr[cursor:s])
        if rep:
            chunks.append(rep)
        cursor = e
    chunks.append(arr[cursor:])
    out = bytearray(b"".join(chunks))

    # Relocate enclosing ARCH object payload sizes in O(len(objs) * log(len(edits))) via prefix sums
    for ref_off, span in objs.items():
        i_lo = bisect_right(starts, span.payload_offset - 1)
        i_hi = bisect_right(edit_ends, span.end_offset)
        if i_lo < i_hi:
            # Verify no edit spans the boundary of *span* (i.e. span itself is not deleted)
            if any(s <= span.header_offset and span.end_offset <= e for s, e, _ in edits):
                continue
            span_delta = cum_delta[i_hi] - cum_delta[i_lo]
            if span_delta != 0:
                np = map_pos(ref_off)
                old_sz = struct.unpack_from(">Q", out, np)[0]
                if old_sz + span_delta < 0:
                    raise CprCorruptFileError(f"Negative ARCH payload size at 0x{np:x}")
                struct.pack_into(">Q", out, np, old_sz + span_delta)

    for cnt_off, dec in decrements.items():
        np = map_pos(cnt_off)
        old_cnt = struct.unpack_from(">I", out, np)[0]
        if old_cnt < dec:
            raise CprCorruptFileError(f"Child count underflow ({old_cnt} - {dec}) at 0x{np:x}")
        struct.pack_into(">I", out, np, old_cnt - dec)

    for pos, tgt in classref_sites:
        struct.pack_into(">Q", out, map_pos(pos), _CLASSREF_BIT | map_pos(tgt))
    for pos, val in backref_sites:
        struct.pack_into(">Q", out, map_pos(pos), map_pos(val))
    return bytes(out)


def delete_arrangement_subtrees(
    arr: bytes,
    subtrees: Sequence[tuple[int, int, int]],
) -> tuple[bytes, tuple[int, ...]]:
    """Delete one or more disjoint ``Arrangement1`` subtrees with inline class promotion & Track-ID cleanup.

    Each item in *subtrees* is ``(obj_header_offset, obj_end_offset, parent_mtracklist_count_offset)``.
    Returns ``(new_arr_bytes, removed_track_ids)``.
    """
    del_ranges, decrements = _coalesce_subtrees(len(arr), subtrees)
    if not del_ranges:
        return arr, ()

    arr, del_ranges, decrements = _promote_deleted_inline_classes(arr, del_ranges, decrements)
    class_table, objs = collect_archive_objects(arr)
    pa = read_archive_object_header(arr, 0, class_table)
    if pa is None or pa.class_name != "PArrangement" or pa.end_offset != len(arr):
        raise CprCorruptFileError("Arrangement1 root PArrangement header is missing or truncated")

    refs = collect_all_archive_refs(arr, class_table, objs, excluded_ranges=del_ranges)
    for pos, tgt in refs.classref_sites:
        if _in_ranges(tgt, del_ranges):
            raise CprCorruptFileError(
                f"Deletion leaves surviving class-ref at 0x{pos:x} targeting deleted class 0x{tgt:x}"
            )
    for pos, val in refs.backref_sites:
        if _in_ranges(val, del_ranges):
            cname = objs[val].class_name if val in objs else "object"
            raise CprValidationError(
                f"Cannot delete {cname!r} at 0x{val:x} because surviving object at 0x{pos:x} still references it"
            )

    edits: list[tuple[int, int, bytes]] = [(s, e, b"") for s, e in del_ranges]
    removed_tids: list[int] = []
    if refs.track_id_map is not None:
        map_off, _map_end, entries = refs.track_id_map
        entries_end = map_off + 2 + len(entries) * 10
        if any(s < entries_end and map_off < e for s, e in del_ranges):
            raise CprValidationError(f"Deletion span overlaps Arrangement1 Track-ID map [0x{map_off:x}, 0x{entries_end:x})")
        kept_entries: list[tuple[int, int]] = []
        for tid, ref in entries:
            if _in_ranges(ref, del_ranges):
                removed_tids.append(tid)
            else:
                kept_entries.append((tid, ref))
        del_starts = [s for s, _ in del_ranges]
        del_cum = [0]
        for s, e in del_ranges:
            del_cum.append(del_cum[-1] - (e - s))
        reloc_entries = [
            (tid, ref + del_cum[bisect_right(del_starts, ref)]) for tid, ref in kept_entries
        ]
        new_map = struct.pack(">H", len(reloc_entries)) + b"".join(
            struct.pack(">HQ", tid, ref) for tid, ref in reloc_entries
        )
        edits.append((map_off, entries_end, new_map))

    edits.sort(key=lambda item: item[0])
    result = _apply_multi_edit_patches(arr, edits, objs, decrements, refs.classref_sites, refs.backref_sites)
    pa_after = read_archive_object_header(result, 0, build_archive_class_table(result))
    if pa_after is None or pa_after.end_offset != len(result):
        raise CprCorruptFileError("Deleted Arrangement1 failed root PArrangement length validation")
    return result, tuple(removed_tids)
