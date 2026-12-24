"""Command-line interface for ``cprlib`` (L5), mirroring ``ptxlib.cli``."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from typing import Any

from ._core.io import atomic_write_bytes, read_bytes_file
from ._core.models import CprError, CprValidationError
from ._parsing.mixer import iter_channel_record_blocks
from ._parsing.records import parse_record_sequence, record_to_dict
from ._patching.window_view import set_window_view
from ._version import __version__
from .builder import CprSessionSpec
from .diagnostics import diff_cpr_sessions
from .session import CprSession
from .writer import OfflineCprWriteRequest, write_offline_cpr_session


def _cmd_info(args: argparse.Namespace) -> int:
    sess = CprSession.open(args.cpr, bpm=args.bpm, sample_rate=args.samplerate, allow_legacy=args.allow_legacy)
    info = sess.info
    print(f"File       : {args.cpr}")
    print(
        f"Container  : {info.file_format} ({'64-bit' if info.is_64bit else '32-bit'}, {info.section_count} section(s))"
    )
    print(f"Version    : {info.app_version or 'unknown'}")
    print(f"Tempo      : {f'{info.bpm:g} BPM' if info.bpm is not None else 'not detected'}")
    sr_note = " (detected)" if sess.settings.sample_rate is not None and args.samplerate is None else ""
    print(f"SampleRate : {info.sample_rate} Hz{sr_note}")
    if info.bit_depth is not None or info.pan_law is not None or info.frame_rate is not None:
        print(
            f"Settings   : {info.bit_depth or '?'} bit, pan_law={info.pan_law or 'unknown'}, "
            f"fps={info.frame_rate or 'unknown'}"
        )
    if info.time_signature is not None or info.project_start_sec is not None:
        sig_str = f"{info.time_signature[0]}/{info.time_signature[1]}" if info.time_signature else "unknown"
        print(f"TimeSig    : {sig_str} (start={info.project_start_sec or 0.0:g}s)")
    print(
        f"Summary    : {info.track_count} track(s), {info.event_count} event(s), "
        f"{info.channel_count} mixer channel(s), {info.pool_clip_count} pool clip(s)"
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    sess = CprSession.open(args.cpr, bpm=args.bpm, sample_rate=args.samplerate, allow_legacy=args.allow_legacy)
    payload = sess.to_json(indent=2) + "\n"
    if args.output:
        atomic_write_bytes(Path(args.output), payload.encode("utf-8"))
    else:
        sys.stdout.write(payload)
    return 0


def _cmd_dump_records(args: argparse.Namespace) -> int:
    data = read_bytes_file(args.cpr)
    if args.channels:
        blocks = iter_channel_record_blocks(data)
        out: list[dict[str, Any]] = [
            {"offset": off, "name": name, "records": [{r.name: record_to_dict(r)} for r in recs]}
            for off, name, recs in blocks
        ]
        print(json.dumps(out, indent=2, default=str))
        return 0
    end = args.end if args.end is not None else len(data)
    recs, stop, err = parse_record_sequence(data, args.offset, end)
    summary: dict[str, Any] = {
        "parsed_count": len(recs),
        "stopped_offset": stop,
        "stop_reason": err,
        "records": [{r.name: record_to_dict(r)} for r in recs],
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _print_diff_text(diff: Any, *, show_bytes: bool) -> None:
    for key, (vb, va) in diff.info_changes.items():
        print(f"info.{key}: {vb!r} -> {va!r}")
    for name in diff.tracks_added:
        print(f"+ track: {name}")
    for name in diff.tracks_removed:
        print(f"- track: {name}")
    for name, (cb, ca) in diff.track_event_changes.items():
        print(f"~ track '{name}' events: {cb} -> {ca}")
    for name, tchanges in diff.track_changes.items():
        for attr, (vb, va) in tchanges.items():
            print(f"~ track '{name}'.{attr}: {vb!r} -> {va!r}")
    for name in diff.channels_added:
        print(f"+ channel: {name}")
    for name in diff.channels_removed:
        print(f"- channel: {name}")
    for name, changes in diff.channel_changes.items():
        for attr, (vb, va) in changes.items():
            print(f"~ channel '{name}'.{attr}: {vb!r} -> {va!r}")
    for gid, (gb, ga) in diff.link_group_changes.items():
        print(f"~ link_group '{gid}': {gb!r} -> {ga!r}")
    for key, (vb, va) in diff.timeline_changes.items():
        print(f"~ timeline.{key}: {vb!r} -> {va!r}")
    for key, (vb, va) in diff.window_view_changes.items():
        print(f"~ window_view.{key}: {vb!r} -> {va!r}")
    for clip in diff.pool_clips_added:
        print(f"+ pool_clip: {clip}")
    for clip in diff.pool_clips_removed:
        print(f"- pool_clip: {clip}")
    print(f"record_diffs: {len(diff.record_diffs)}, byte_diffs: {len(diff.byte_diffs)}")
    for rd in diff.record_diffs[:20]:
        print(f"  record [{rd.scope}] {rd.path} ({rd.kind}): {rd.before!r} -> {rd.after!r}")
    if show_bytes:
        for bd in diff.byte_diffs[:20]:
            anchor = f" near {bd.nearest_anchor}" if bd.nearest_anchor else ""
            print(
                f"  byte 0x{bd.offset:08x} ({bd.length}B, {bd.section_tag}+{bd.section_rel_offset}{anchor}): {bd.before_hex} -> {bd.after_hex}"
            )


def _cmd_diff(args: argparse.Namespace) -> int:
    before = CprSession.open(args.before, bpm=args.bpm, sample_rate=args.samplerate, allow_legacy=args.allow_legacy)
    after = CprSession.open(args.after, bpm=args.bpm, sample_rate=args.samplerate, allow_legacy=args.allow_legacy)
    diff = diff_cpr_sessions(
        before,
        after,
        include_records=True,
        include_bytes=args.bytes,
        max_byte_ranges=args.max_bytes,
    )
    if args.json:
        print(json.dumps(asdict(diff), indent=2, default=str))
        return 0
    if not diff.has_changes:
        print("No differences detected.")
        return 0
    _print_diff_text(diff, show_bytes=bool(args.bytes))
    return 0


def _parse_time_signature_arg(raw: str) -> tuple[int, int]:
    parts = raw.split("/")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"Invalid --time-signature {raw!r}; expected e.g. 4/4")
    return int(parts[0]), int(parts[1])


def _cmd_create(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    if args.spec:
        spec = CprSessionSpec.from_file(args.spec)
        if args.is_float or args.bit_depth == 64:
            eff_float = True
        elif args.bit_depth in (16, 24):
            eff_float = False
        else:
            eff_float = spec.is_float
        if args.bit_depth is not None:
            eff_bd = int(args.bit_depth)
        elif args.is_float and spec.bit_depth not in (32, 64):
            eff_bd = 32
        else:
            eff_bd = spec.bit_depth
        spec = replace(
            spec,
            sample_rate=float(args.sample_rate) if args.sample_rate is not None else spec.sample_rate,
            bit_depth=eff_bd,
            is_float=eff_float,
            bpm=float(args.bpm) if args.bpm is not None else spec.bpm,
            time_signature=(
                _parse_time_signature_arg(args.time_signature)
                if args.time_signature is not None
                else spec.time_signature
            ),
            author=str(args.author) if args.author is not None else spec.author,
        )
        req = spec.to_request(template_path=args.template, copy_audio_files=bool(args.copy_audio))
    else:
        ts = _parse_time_signature_arg(args.time_signature) if args.time_signature is not None else (4, 4)
        eff_float = bool(args.is_float) or (args.bit_depth == 64)
        eff_bd = int(args.bit_depth) if args.bit_depth is not None else (32 if eff_float else 24)
        req = OfflineCprWriteRequest(
            template_path=args.template,
            sample_rate=float(args.sample_rate) if args.sample_rate is not None else 48000.0,
            bit_depth=eff_bd,
            is_float=eff_float,
            bpm=float(args.bpm) if args.bpm is not None else 120.0,
            time_signature=ts,
            project_name=out_path.name,
            author=str(args.author or ""),
            copy_audio_files=bool(args.copy_audio),
        )
    res = write_offline_cpr_session(req, out_path)
    mode = "zero-donor" if res.is_zero_donor else "template"
    print(
        f"Wrote {res.output_path} ({res.byte_size} bytes, {mode}, "
        f"{res.folders_added} folder(s), {res.tracks_added} track(s), {res.events_added} event(s))"
    )
    return 0


def _cmd_set_view(args: argparse.Namespace) -> int:
    in_path = Path(args.input).resolve(strict=False)
    out_path = Path(args.output).resolve(strict=False)
    if in_path == out_path and not args.overwrite:
        raise CprValidationError(
            f"Refusing to overwrite input .cpr in place ({out_path}); pass --overwrite to allow"
        )
    raw = read_bytes_file(args.input)
    patched = set_window_view(
        raw,
        view=args.view,
        vertical_scroll=args.scroll,
        zoom_left=args.zoom_left,
        deselect_tracks=bool(args.deselect),
        close_mixer=bool(args.close_mixer),
        mixer_horizontal_scroll=args.mixer_scroll,
        mixer_vertical_scroll=args.mixer_vertical_scroll,
    )
    atomic_write_bytes(out_path, patched)
    print(f"Wrote {out_path} ({len(patched)} bytes, view={args.view})")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cprlib", description="Inspect, patch, and synthesize Cubase/Nuendo .cpr project files.")
    parser.add_argument("--version", action="version", version=f"cprlib {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--bpm", type=float, default=None, help="Override project BPM for tick-to-second conversion.")
    common.add_argument(
        "--samplerate", type=int, default=None, help="Override project sample rate (auto-detected if omitted)."
    )
    common.add_argument("--allow-legacy", action="store_true", help="Allow inspecting pre-Cubase 12 files.")

    p_info = sub.add_parser("info", parents=[common], help="Print .cpr header, tempo, track, and mixer summary.")
    p_info.add_argument("cpr", help="Path to .cpr project file.")
    p_info.set_defaults(func=_cmd_info)

    p_ins = sub.add_parser("inspect", parents=[common], help="Dump parsed .cpr arrangement, pool, and mixer as JSON.")
    p_ins.add_argument("cpr", help="Path to .cpr project file.")
    p_ins.add_argument("-o", "--output", help="Optional JSON output path.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_dump = sub.add_parser("dump-records", help="Dump Steinberg named-record trees from a .cpr file.")
    p_dump.add_argument("cpr", help="Path to .cpr project file.")
    p_dump.add_argument("--channels", action="store_true", help="Dump all anchored mixer channel record blocks.")
    p_dump.add_argument("--offset", type=int, default=0, help="Start byte offset when not using --channels.")
    p_dump.add_argument("--end", type=int, default=None, help="Optional end byte offset.")
    p_dump.set_defaults(func=_cmd_dump_records)

    p_diff = sub.add_parser(
        "diff", parents=[common], help="Compare two .cpr files semantically, by record, or by byte."
    )
    p_diff.add_argument("before", help="Baseline .cpr path.")
    p_diff.add_argument("after", help="Modified .cpr path.")
    p_diff.add_argument("--bytes", action="store_true", help="Include section-aware raw byte diffs.")
    p_diff.add_argument("--max-bytes", type=int, default=64, help="Maximum byte ranges to include (default: 64).")
    p_diff.add_argument("--json", action="store_true", help="Emit machine-readable JSON diff.")
    p_diff.set_defaults(func=_cmd_diff)

    p_create = sub.add_parser("create", help="Synthesize a zero-donor .cpr project or inject into a template.")
    p_create.add_argument("output", help="Destination .cpr file path.")
    p_create.add_argument("--spec", default=None, help="Optional CprSessionSpec JSON file (CLI flags override spec).")
    p_create.add_argument("--template", default=None, help="Optional existing .cpr template path.")
    p_create.add_argument("--sample-rate", type=float, default=None, help="Project sample rate (default: 48000).")
    p_create.add_argument("--bit-depth", type=int, default=None, choices=[16, 24, 32, 64], help="Bit depth (default: 24).")
    p_create.add_argument("--float", dest="is_float", action="store_true", help="Use IEEE float format (32 or 64 bit).")
    p_create.add_argument("--bpm", type=float, default=None, help="Project tempo in BPM (default: 120).")
    p_create.add_argument("--time-signature", default=None, help="Time signature as N/D (default: 4/4).")
    p_create.add_argument("--author", default=None, help="Optional project author metadata.")
    p_create.add_argument("--copy-audio", action="store_true", help="Copy referenced WAV files into Audio/.")
    p_create.set_defaults(func=_cmd_create)

    p_view = sub.add_parser("set-view", help="Set opening window view (Project or MixConsole), scroll, and zoom.")
    p_view.add_argument("input", help="Source .cpr file path.")
    p_view.add_argument("output", help="Destination .cpr file path.")
    p_view.add_argument("--view", choices=["project", "mixer"], default="project", help="Opening window view.")
    p_view.add_argument("--scroll", type=int, default=0, help="Vertical track scroll in pixels (default: 0).")
    p_view.add_argument("--zoom-left", type=float, default=0.0, help="Timeline horizontal left zoom (default: 0.0).")
    p_view.add_argument("--deselect", action="store_true", help="Deselect all tracks.")
    p_view.add_argument("--close-mixer", action="store_true", help="Close open MixConsole window(s) in layout sections.")
    p_view.add_argument("--mixer-scroll", type=int, default=None, help="Set MixConsole horizontal scroll offset (0 = leftmost).")
    p_view.add_argument("--mixer-vertical-scroll", type=int, default=None, help="Set MixConsole vertical scroll offset (0 = top).")
    p_view.add_argument("--overwrite", action="store_true", help="Allow overwriting the input file in place.")
    p_view.set_defaults(func=_cmd_set_view)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (CprError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
