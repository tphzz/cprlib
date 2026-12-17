"""Zero-donor pure-Python Cubase/Nuendo 12+ ``.cpr`` skeleton synthesizer for ``cprlib`` (L2W)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import struct

from .._core.codec import encode_ascii_name
from .._core.models import CprValidationError
from .archive import encode_arch_bom, encode_arch_classref, encode_arch_inline_chain
from .blueprints import (
    DEFAULT_EVENT_COLORS,
    build_autofade_setting,
    build_computer_guid_section,
    build_fnpath_payload,
    build_iuex_property,
    build_metadata_section,
    build_minimal_devices_section,
    build_minimal_project_layouts_section,
    build_minimal_window_layouts_section,
    build_parrange_setup,
    build_ucolorset_property,
    build_version_section,
    ensure_trailing_sep,
    pack_fattributes_body,
    rec_f64,
    rec_i64,
    rec_instance,
    rec_instance_arr,
)
from .container import rebuild_rif2_container
from .mixer_blueprints import LinkGroupBlueprint, MasterChannelBlueprint

_VALID_BIT_DEPTHS: frozenset[int] = frozenset({16, 24, 32, 64})
_VALID_DENOMINATORS: frozenset[int] = frozenset({1, 2, 4, 8, 16, 32, 64})
_DEFAULT_TIMELINE_TICKS: float = 576000.0


def _validate_blank_params(
    sample_rate: float,
    bit_depth: int,
    is_float: bool,
    bpm: float,
    time_signature: tuple[int, int],
) -> tuple[float, int, float, int, int]:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, float)):
        raise CprValidationError(f"sample_rate must be a real number, got {sample_rate!r}")
    sr = float(sample_rate)
    if not math.isfinite(sr) or sr < 8000.0 or sr > 384000.0:
        raise CprValidationError(f"sample_rate out of valid range (8000..384000 Hz): {sample_rate!r}")
    if isinstance(bit_depth, bool) or bit_depth not in _VALID_BIT_DEPTHS:
        raise CprValidationError(f"bit_depth must be one of {sorted(_VALID_BIT_DEPTHS)}, got {bit_depth!r}")
    if not isinstance(is_float, bool):
        raise CprValidationError(f"is_float must be a bool, got {is_float!r}")
    if is_float and bit_depth not in (32, 64):
        raise CprValidationError("Floating-point audio format requires bit_depth 32 or 64")
    if not is_float and bit_depth == 64:
        raise CprValidationError("64-bit integer audio format is unsupported; set is_float=True for 64-bit float")
    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)):
        raise CprValidationError(f"bpm must be a real number, got {bpm!r}")
    tempo = float(bpm)
    if not math.isfinite(tempo) or not (1.0 <= tempo <= 999.0):
        raise CprValidationError(f"bpm must be in 1..999, got {bpm!r}")
    if not isinstance(time_signature, tuple) or len(time_signature) != 2:
        raise CprValidationError(f"time_signature must be a (numerator, denominator) tuple, got {time_signature!r}")
    num, den = time_signature
    if isinstance(num, bool) or isinstance(den, bool) or not isinstance(num, int) or not isinstance(den, int):
        raise CprValidationError(f"time_signature entries must be integers, got {time_signature!r}")
    if not (1 <= num <= 64) or den not in _VALID_DENOMINATORS:
        raise CprValidationError(f"Unsupported time_signature {time_signature!r}")
    return sr, bit_depth, tempo, num, den


def _build_tempo_and_sig_objects(
    base_offset: int,
    bpm: float,
    numerator: int,
    denominator: int,
) -> tuple[bytes, int, bytes, int]:
    tempo_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MTempoTrackEvent") + struct.pack(">H", 3)
    tempo_ref = base_offset + len(tempo_hdr)
    tempo_scale = 60.0 / bpm
    tempo_body = (
        struct.pack(">IfddHfHI", 1, tempo_scale, 0.0, 0.0, 0, bpm, 0, 1)
        + b"kcoL"
        + struct.pack(">HQI", 0x0801, 0, 0)
    )
    tempo_obj = tempo_hdr + struct.pack(">Q", len(tempo_body)) + tempo_body

    sig_hdr_off = base_offset + len(tempo_obj)
    sig_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MSignatureTrackEvent") + struct.pack(">H", 3)
    sig_ref = sig_hdr_off + len(sig_hdr)
    sig_fattrs = encode_arch_inline_chain(
        (("FAttributes", 0),),
        pack_fattributes_body(
            (
                rec_instance_arr(
                    "SignatureEvent",
                    (
                        rec_instance(
                            "",
                            "MTimeSignatureEvent",
                            0x745A67F0,
                            (
                                rec_i64("Flags", 8),
                                rec_f64("Start", 0.0),
                                rec_f64("Length", 1.0),
                                rec_i64("Bar", 0),
                                rec_i64("Numerator", numerator),
                                rec_i64("Denominator", denominator),
                                rec_i64("TimeSignatureDisplayFlags", 0),
                                rec_i64("Position", 0),
                            ),
                        ),
                    ),
                ),
            )
        ),
    )
    sig_body = (
        struct.pack(">IIHHQI", 1, 0, numerator, denominator, 0, 2)
        + b"ScoL"
        + struct.pack(">HQ", 0x0001, 0)
        + b"sklC"
        + struct.pack(">H", 0x0002)
        + sig_fattrs
    )
    sig_obj = sig_hdr + struct.pack(">Q", len(sig_body)) + sig_body
    return tempo_obj, tempo_ref, sig_obj, sig_ref


def _build_io_folder_and_tracklist(
    tl_offset: int,
    bpm: float,
    numerator: int,
    denominator: int,
) -> tuple[bytes, int, int, int, int, int, int]:
    """Build root ``MTrackList`` containing ``Input/Output → Stereo Out``.

    Returns ``(tl_obj, io_folder_ref, stout_ref, tempo_ref, sig_ref, mlistnode_off, mtrack_off)``.
    """
    mlistnode_off = tl_offset
    tl_ml = struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("MListNode") + struct.pack(">H", 0)
    tl_md = struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("MDataNode") + struct.pack(">H", 0)
    tl_tl = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MTrackList") + struct.pack(">H", 0)
    tl_class_off = mlistnode_off + len(tl_ml) + len(tl_md)
    tl_hdr = tl_ml + tl_md + tl_tl
    tl_pay_off = mlistnode_off + len(tl_hdr) + 8
    tl_prefix = encode_arch_bom("") + struct.pack(">IdHI", 1, 1.0, 0, 1)

    io_off = tl_pay_off + len(tl_prefix)
    io_hdr = (
        struct.pack(">Q", 0xFFFFFFFFFFFFFFFE)
        + encode_ascii_name("MTrackEvent")
        + struct.pack(">H", 2)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFF)
        + encode_ascii_name("MFolderTrack")
        + struct.pack(">H", 0)
    )
    io_ref = io_off + len(io_hdr)
    io_sub_tl_prefix = encode_arch_bom("Input/Output") + struct.pack(">IdHI", 1, 1.0, 0, 1)
    stout_off = io_ref + 8 + 26 + 16 + len(io_sub_tl_prefix)
    stout_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MDeviceTrackEvent") + struct.pack(">H", 0)
    stout_ref = stout_off + len(stout_hdr)
    stout_ml_off = stout_ref + 8 + 26
    stout_ml_name = encode_arch_bom("Stereo Out") + struct.pack(">I", 0)

    tempo_obj, tempo_ref, sig_obj, sig_ref = _build_tempo_and_sig_objects(
        stout_ml_off + 16 + len(stout_ml_name), bpm, numerator, denominator
    )
    stout_ml_obj = encode_arch_classref(mlistnode_off, stout_ml_name + tempo_obj + sig_obj + struct.pack(">I", 0))
    mtrack_off = stout_ml_off + len(stout_ml_obj) + 4
    stout_mtrack = encode_arch_inline_chain(
        (("MTrack", 2),),
        struct.pack(">H", 0) + encode_ascii_name("VST Mixer\\Channels\\OutputChannel") + b"\x00" * 4,
    )
    stout_autonode = encode_arch_inline_chain(
        (("MAutomationNode", 1),),
        encode_arch_bom("Automation")
        + struct.pack(">IQQIH", 0, tempo_ref, sig_ref, 0, 0)
        + encode_arch_inline_chain((("MAutomationTrack", 2),), struct.pack(">IHQ", 0, 2, 0))
        + b"\x00\x00",
    )
    stout_body = (
        struct.pack(">Hddd", 0, 0.0, _DEFAULT_TIMELINE_TICKS, 0.0)
        + stout_ml_obj
        + struct.pack(">I", 0)
        + stout_mtrack
        + b"\x00" * 12
        + stout_autonode
    )
    stout_obj = stout_hdr + struct.pack(">Q", len(stout_body)) + stout_body
    io_sub_tl = encode_arch_classref(tl_class_off, io_sub_tl_prefix + stout_obj)
    io_props = (
        struct.pack(">I", 4)
        + b"FveD" + struct.pack(">HQ", 0x0001, 0x4641734D)
        + b"HxiF" + struct.pack(">HQ", 0x0001, 20)
        + b"dpxE" + struct.pack(">HQ", 0x0001, 0)
        + b"oloS" + struct.pack(">HQ", 0x0001, 0)
    )
    io_tail = encode_arch_classref(mtrack_off, struct.pack(">HQ", 2, 0)) + b"\x00" * 20
    io_body = struct.pack(">Hddd", 0, 0.0, 600.0, 0.0) + io_sub_tl + io_props + io_tail
    io_obj = io_hdr + struct.pack(">Q", len(io_body)) + io_body
    tl_body = tl_prefix + io_obj
    return tl_hdr + struct.pack(">Q", len(tl_body)) + tl_body, io_ref, stout_ref, tempo_ref, sig_ref, mlistnode_off, mtrack_off


def _build_empty_ppool(
    ppool_off: int,
    fnpath_class_off: int,
    cpr_filename: str,
    project_dir_with_sep: str,
) -> bytes:
    ppool_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("PPool") + struct.pack(">H", 5)
    gtree_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("GTree") + struct.pack(">H", 2)
    gte_off = ppool_off + len(ppool_hdr) + 8 + len(gtree_hdr) + 8
    gte_hdr = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("GTreeEntry") + struct.pack(">H", 3)

    audio_gte = encode_arch_classref(gte_off, struct.pack(">QHI", 0, 0x0242, 0) + encode_arch_bom("Audio") + struct.pack(">I", 1))
    video_gte = encode_arch_classref(gte_off, struct.pack(">QHI", 0, 0x0242, 0) + encode_arch_bom("Video") + struct.pack(">I", 2))
    trash_gte = encode_arch_classref(gte_off, struct.pack(">QHI", 0, 0x0242, 0) + encode_arch_bom("Trash") + struct.pack(">I", 3))
    media_body = struct.pack(">QHI", 0, 0x0260, 3) + audio_gte + video_gte + trash_gte + encode_arch_bom("Media") + struct.pack(">I", 0)
    media_gte = gte_hdr + struct.pack(">Q", len(media_body)) + media_body
    gtree_body = media_gte + struct.pack(">I", 5)
    gtree_obj = gtree_hdr + struct.pack(">Q", len(gtree_body)) + gtree_body

    cpr_fnpath = encode_arch_classref(fnpath_class_off, build_fnpath_payload(cpr_filename, project_dir_with_sep, kind="cpr"))
    psp = encode_arch_inline_chain((("PersistentSoundProfiles", 0),), struct.pack(">QQ", 0xFFFFFFFFFFFFFFFF, 0))
    ppool_body = gtree_obj + struct.pack(">Q", 0) + cpr_fnpath + b"\x00" * 20 + struct.pack(">IIHQI", 0xFFFFFFFF, 10, 1, 0, 1) + psp
    return ppool_hdr + struct.pack(">Q", len(ppool_body)) + ppool_body


def _normalize_project_paths(project_name: str, project_dir: str) -> tuple[str, str, str, str]:
    raw_name = project_name.strip()
    cpr_name = (Path(raw_name).name if raw_name else "") or "Untitled.cpr"
    if not cpr_name.casefold().endswith(".cpr"):
        cpr_name += ".cpr"
    raw_dir = project_dir.strip()
    if raw_dir:
        is_posix = "/" in raw_dir and "\\" not in raw_dir
        trimmed = raw_dir.rstrip("/\\")
        if is_posix:
            parts = trimmed.rsplit("/", 1)
            folder_name = parts[-1] or "Project"
            parent_str = (parts[0] or "/") if len(parts) == 2 else "/"
            return cpr_name, folder_name, ensure_trailing_sep(parent_str), ensure_trailing_sep(trimmed or "/")
        p = Path(raw_dir)
        folder_name = p.name or "Project"
        return cpr_name, folder_name, ensure_trailing_sep(str(p.parent)), ensure_trailing_sep(raw_dir)
    return cpr_name, "Project", ".\\", ".\\Project\\"


@dataclass(frozen=True)
class _BlankArrangementOpts:
    sample_rate: float
    bit_depth: int
    is_float: bool
    bpm: float
    numerator: int
    denominator: int
    project_name: str
    project_dir: str
    pan_law_code: int = 6
    frame_rate_code: int = 5
    colors: tuple[tuple[str, int], ...] = DEFAULT_EVENT_COLORS


def _build_blank_arrangement1(opts: _BlankArrangementOpts) -> bytes:
    pa_hdr = (
        struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("GDocument") + struct.pack(">H", 0)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("CmObject") + struct.pack(">H", 0)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("PArrangement") + struct.pack(">H", 5)
    )
    mroot_hdr = (
        struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("MGroupEvent") + struct.pack(">H", 0)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("MPartEvent") + struct.pack(">H", 1)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("MEvent") + struct.pack(">H", 1)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("CmIDLink") + struct.pack(">H", 0)
        + struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("MRoot") + struct.pack(">H", 6)
    )
    tl_off = len(pa_hdr) + 8 + len(mroot_hdr) + 8 + 26
    tl_obj, io_ref, _stout_ref, tempo_ref, sig_ref, mlistnode_off, mtrack_off = _build_io_folder_and_tracklist(
        tl_off, opts.bpm, opts.numerator, opts.denominator
    )
    mroot_props = struct.pack(">I", 2) + build_iuex_property() + build_ucolorset_property(opts.colors)

    cpr_name, folder_name, parent_sep, proj_sep = _normalize_project_paths(opts.project_name, opts.project_dir)
    dir_fn_off = tl_off + len(tl_obj) + len(mroot_props) + 6
    fp_part = struct.pack(">Q", 0xFFFFFFFFFFFFFFFE) + encode_ascii_name("FPath") + struct.pack(">H", 0)
    fnp_part = struct.pack(">Q", 0xFFFFFFFFFFFFFFFF) + encode_ascii_name("FNPath") + struct.pack(">H", 0)
    fnpath_class_off = dir_fn_off + len(fp_part)
    dir_fn_body = build_fnpath_payload(folder_name, parent_sep, kind="dir")
    dir_fn_obj = fp_part + fnp_part + struct.pack(">Q", len(dir_fn_body)) + dir_fn_body

    ppool_off = dir_fn_off + len(dir_fn_obj)
    ppool_obj = _build_empty_ppool(ppool_off, fnpath_class_off, cpr_name, proj_sep)

    marker_ml = encode_arch_classref(mlistnode_off, encode_arch_bom("Markers") + struct.pack(">IQQI", 0, tempo_ref, sig_ref, 0))
    marker_mtrack = encode_arch_classref(mtrack_off, struct.pack(">HQ", 2, 0))
    marker_body = struct.pack(">Hddd", 0, 0.0, _DEFAULT_TIMELINE_TICKS, 0.0) + marker_ml + struct.pack(">I", 0) + marker_mtrack + b"\x00" * 20
    marker_obj = encode_arch_inline_chain((("MMarkerTrackEvent", 0),), marker_body)
    after_marker_refs = struct.pack(">QQ", tempo_ref, sig_ref)

    af_off = ppool_off + len(ppool_obj) + len(marker_obj) + len(after_marker_refs)
    autofade_obj, _ = build_autofade_setting(af_off)
    track_map = struct.pack(">HHQQ", 1, 1, io_ref, 0)

    mroot_body = (
        struct.pack(">Hddd", 0, 0.0, 600.0, 0.0)
        + tl_obj
        + mroot_props
        + b"\x00" * 6
        + dir_fn_obj
        + ppool_obj
        + marker_obj
        + after_marker_refs
        + autofade_obj
        + track_map
    )
    mroot_obj = mroot_hdr + struct.pack(">Q", len(mroot_body)) + mroot_body
    lyrics_obj = encode_arch_inline_chain((("ProjectLyricsSettings", 1),), struct.pack(">I", 0))
    setup = build_parrange_setup(
        sample_rate=opts.sample_rate,
        bit_depth=opts.bit_depth,
        is_float=opts.is_float,
        pan_law_code=opts.pan_law_code,
        frame_rate_code=opts.frame_rate_code,
    )
    pa_body = mroot_obj + setup + b"\x00" * 28 + lyrics_obj
    return pa_hdr + struct.pack(">Q", len(pa_body)) + pa_body


def create_blank_cpr_bytes(
    *,
    sample_rate: float = 48000.0,
    bit_depth: int = 24,
    is_float: bool = False,
    bpm: float = 120.0,
    time_signature: tuple[int, int] = (4, 4),
    project_name: str = "Untitled.cpr",
    project_dir: str = "",
    author: str = "",
    maximized: bool = True,
    pan_law_code: int = 6,
    frame_rate_code: int = 5,
    colors: Sequence[tuple[str, int]] | None = None,
    link_groups: Sequence[LinkGroupBlueprint] = (),
    master_channel: MasterChannelBlueprint | None = None,
) -> bytes:
    """Synthesize a valid, Cubase 12+ compatible blank ``.cpr`` file purely in Python (zero donor files)."""
    sr, bd, tempo, num, den = _validate_blank_params(sample_rate, bit_depth, is_float, bpm, time_signature)
    if not isinstance(maximized, bool):
        raise CprValidationError(f"maximized must be a bool, got {maximized!r}")
    for raw_s, lbl in ((project_name, "project_name"), (project_dir, "project_dir"), (author, "author")):
        if not isinstance(raw_s, str):
            raise CprValidationError(f"{lbl} must be a string, got {raw_s!r}")
    if colors is not None and (isinstance(colors, (str, bytes)) or not isinstance(colors, Sequence)):
        raise CprValidationError(f"colors must be a sequence of (name, argb) pairs or None, got {colors!r}")
    palette = tuple(colors) if colors is not None else DEFAULT_EVENT_COLORS
    arr1 = _build_blank_arrangement1(
        _BlankArrangementOpts(
            sample_rate=sr,
            bit_depth=bd,
            is_float=is_float,
            bpm=tempo,
            numerator=num,
            denominator=den,
            project_name=project_name,
            project_dir=project_dir,
            pan_law_code=pan_law_code,
            frame_rate_code=frame_rate_code,
            colors=palette,
        )
    )
    sections = (
        ("Version", "PAppVersion", build_version_section()),
        ("Arrangement1", "PArrangement", arr1),
        ("ComputerGuid", "CmString", build_computer_guid_section()),
        ("Devices", "FAttributes", build_minimal_devices_section(link_groups=link_groups, master_channel=master_channel)),
        ("WindowLayouts", "UWindowLayout", build_minimal_window_layouts_section(maximized=maximized)),
        ("ProjectLayouts", "FAttributes", build_minimal_project_layouts_section(maximized=maximized)),
        (
            "Metadata",
            "StMedia::PAttributes",
            build_metadata_section(
                sample_rate=sr,
                bit_depth=bd,
                is_float=is_float,
                bpm=tempo,
                time_signature=(num, den),
                project_name=Path(project_name).stem if project_name else "",
                author=author,
            ),
        ),
    )
    pairs: list[tuple[str, bytes]] = []
    for rname, rcls, payload in sections:
        rn_b = rname.encode("ascii")
        rc_b = rcls.encode("ascii")
        pairs.append(("ROOT", struct.pack(">I", len(rn_b)) + rn_b + struct.pack(">I", len(rc_b)) + rc_b))
        pairs.append(("ARCH", payload))
    return rebuild_rif2_container(pairs)
