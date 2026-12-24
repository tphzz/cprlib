# cprlib

Pure-Python, zero-dependency library and CLI for reading, inspecting, diffing, patching, and **zero-donor synthesizing** modern Steinberg **Cubase / Nuendo `.cpr`** (Cubase 12+ / Nuendo 12+) binary project files.

Modeled after [`ptxlib`](https://github.com/tphzz/ptxlib) with a strict 7-tier acyclic architecture (`L0..L5`), full static typing, and zero third-party runtime dependencies.

## Capabilities (`0.4.1`)

- **Zero third-party dependencies** (`requires-python >= 3.11`, pure stdlib).
- **Zero-donor `.cpr` synthesis & full mix-template authoring (`create_blank_cpr_bytes`, `CprSessionBuilder`, `CprSessionSpec`):** Synthesize complete Cubase 12+ / Pro 16 compatible projects and mix templates purely in Python with zero donor/template files — supporting sample rates (`44.1`–`384 kHz`), bit depths (`16`/`24`/`32`-bit int or `32`/`64`-bit float), tempo, time signatures, pan law & frame rate, custom `UColorSet` project color palettes, nested folders, **Group Channels** (including `tGgF`-linked Folder+Group pairs), **FX Channels**, **VCA Faders** with cascading `ChannelLink/groups`, **16-slot `SendFolder`** routing, **16-slot `InsertFolder`** VST3 plugin instantiation (multi-bus sidechain/output arrangements, unique per-instance IDs, and `(audioComponent, editController)` state blobs), **`Stereo Out` master channel** configuration, interleaved track ordering, Mono/Stereo audio tracks, fader/pre-gain/pan/phase/mute/color settings, audio clips with Strip Silence subclip deduplication, clip gain, dynamic **Event Volume Curves** (multi-point linear & rational Bézier envelopes), event mute, linear fade-in/fade-out, Cubase snapped vertical row heights (`height_rows=0.5` minimum `14 px` or whole rows `2 + 22 * N px`) with synchronized `WindowLayouts`/`ProjectLayouts` `TrackLists`, and initial Project/Mixer window view & horizontal zoom (`set_window_zoom`, `zoom_left`, `zoom_right`, `zoom_factor`).
- **Offline batch writer & 64-bit `ARCH` relocator (`write_offline_cpr_session`, `build_offline_cpr_bytes`):** Inject folders, Group/FX/VCA channels, Mono/Stereo audio tracks, sends, VST3 inserts, bus routing by name or UID, and Pool-registered WAV events into existing Cubase templates or blank sessions with full 64-bit `ARCH` object-size, classref, Track-ID map, and `PPool` relocation — including `folder_insert_position="before_vca"` to insert new tracks before any existing direct-child VCA faders (`Type=19`) inside target folders.
- **Transactional immutable-source editing, track automation, vertical row heights, project-path sync & graph-aware orphan pruning (`CprSession.edit()`, `CprSessionEditor`, `cprlib.patches`):** Fluent chaining with automatic context-manager rollback for settings, automatic project-directory & document `FNPath` synchronization on save (`patch_project_paths`, `CprSessionEditor.save(..., update_project_path=True)`), single-pass batch channel mixer patching (`ChannelMixerPatch`, `patch_channels_mixer`, `CprSessionEditor.patch_channels_mixer`), unit-safe **Track Automation** across Audio, Group, FX, VCA, and Master tracks (`CprAutomationTarget`, `CprAutomationLaneSpec`, `CprCurveBezier`, `patch_automation`, `clear_automation_lane`, `patch_automation_state`, `encode_automation_value`, `decode_automation_value`, `find_automation_lane` — covering Volume, Mute, Pan, Pre-Gain, Pre Low-Cut On, Sends 1–16 Level/On, VST3 Insert Bypass & parameters, built-in Channel Strip EQ parameters, rational Bézier curves, strictly increasing breakpoint validation with 1-tick immediate ramps, Read/Write/visibility/row-height/expansion toggles, and `CprSessionBuilder` / `CprSessionSpec` JSON authoring), synchronized track/folder/lane vertical row-height patching (`patch_track_height`, `patch_folder_height`, `patch_layout_track_heights`, `track_rows_to_height_px`, `height_px_to_track_rows`, `snap_track_height_px`), validated track & folder removal (`remove_tracks` — supports folders, Group/FX buses, VCAs, and clip-free tracks; raises `CprValidationError` if a track owns a Pool-referenced `PAudioClip`), and graph-aware orphan pruning (`prune_empty_folders`, `CprPruneResult` — removes empty folders, `tGgF`-linked Group Channels, cascading downstream Group buses with zero surviving feeders, and unused VCAs + orphaned `Devices/ChannelLink` entries while pruning `WindowLayouts`/`ProjectLayouts` `TrackLists`, promoting any deleted inline `ARCH` class chains onto surviving instances, clearing dangling Output/Send/Direct Routing references in-place, and preserving FX return folders by default), Steinberg 3-segment fader volume, Pre-Gain, Pre section Low-Cut/High-Cut filters (`6`/`12`/`24`/`36`/`48 dB/oct`), Standard Balance pan, phase polarity, main & Direct Routing (`outputBusEnable`, `SummingMode`, `Bypass`, and Slots 2–8 destination bus UIDs; note that OFF slot activation requires inserting a missing `On` record and is not toggled in-place), VST3 insert bypass/parameters, track color, clip gain, event mute, dynamic Event Volume Curves, opening window view, MixConsole window closing & scroll reset (`set_window_view(..., close_mixer=True, mixer_horizontal_scroll=0)`, `patch_mixer_scroll`, `CprSessionEditor.set_mixer_scroll`, `project`/`mixer`, `zoom_left`, `zoom_right`, `zoom_factor`), and structural folder/track/Group/FX/VCA additions.
- **Full `.cpr` inspection (`CprSession`):** Container framing (`RIF2`/`RIFF`), recursive Steinberg named-record AST codec, folder/track hierarchy (including resolved `tGgF` folder-to-Group track and channel indices, plus vertical `height_px` / `height_rows`), mixer channels (including Pre filters, Channel EQ strip identity & Direct Routing), routing graphs (JSON/Mermaid covering main, direct, and send edges), link groups, VST3 inserts & Slot-A trim inspection, Audio Pool clips & relink auditing, dynamic Event Volume Curves, MIDI parts, typed track automation lanes (breakpoints, Bézier curvature, Read/Write, visibility, height in pixels & rows, expansion), timeline (tempo, time signature, markers), and window view state (`zoom_left`, `zoom_right`, `zoom_factor`, `mixer_horizontal_scroll`, `mixer_scroll_positions`).
- **Session diff diagnostics & CLI (`cprlib`):** Semantic session diff (`diff_cpr_sessions`), structural named-record diff (`diff_cpr_records`), section-aware byte diff (`diff_cpr_bytes`), and CLI subcommands (`info`, `inspect`, `dump-records`, `diff`, `create`, `set-view`).

## Installation

Requires Python 3.11+ (zero third-party runtime dependencies):

```bash
pip install cprlib
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv add cprlib
```

## Public API Namespaces

- **`cprlib`** — High-level entry points (`CprSession`, `CprSessionBuilder`, `CprSessionSpec`, `CprSessionEditor`, `write_offline_cpr_session`, `create_blank_cpr_bytes`, `remove_tracks`, `prune_empty_folders`, `CprBuffer`), typed domain models (`CprPruneResult`, etc.), unit conversions, query helpers, and diff diagnostics.
- **`cprlib.constants`** — Format constants, magic markers, record type/subtype codes, and verified Steinberg unit scales (`CPR_PPQ`, `CPR_VOLUME_UNITY_RAW`, `CPR_VOLUME_KNEE_RAW`, `CPR_VOLUME_MAX_DB`).
- **`cprlib.patches`** — Validated bytes-to-bytes in-place patch helpers.
- **`cprlib.lowlevel`** — Binary readers/writers, container framing, 64-bit `ARCH` relocator, zero-donor blueprints, named-record parser & byte-exact serializer, and `CprBuffer`.

## Quick Start

```python
from cprlib import CprSession, CprSessionBuilder

builder = CprSessionBuilder(sample_rate=48000.0, bit_depth=24, bpm=120.0)
drums = builder.add_folder("Drums", color_index=2)
(
    builder.add_audio_track("Kick", folder=drums, volume_db=-6.0, pre_gain_db=-3.0, color_index=1)
    .add_event("Audio/kick.wav", start_sec=0.0, fade_in_ms=25.0, fade_out_ms=50.0)
)
builder.save("MixSession.cpr", copy_audio_files=True)

sess = CprSession.open("MixSession.cpr")
print(sess.info.app_version, sess.info.bpm, len(sess.tracks), len(sess.channels))
```

### Track Automation

```python
import math
from cprlib import (
    CprAutomationLaneSpec,
    CprAutomationTarget,
    CprCurveBezier,
    CprSession,
    decode_automation_value,
    find_automation_lane,
)

session = CprSession.open("MixSession.cpr")
(
    session.edit()
    .set_automation(
        "Kick",
        [
            CprAutomationLaneSpec.volume([(0, -6.0, CprCurveBezier(0.5, 0.2)), (1920, 0.0), (3840, -math.inf)]),
            CprAutomationLaneSpec.pan([(0, -0.5), (1920, 0.5)]),
            CprAutomationLaneSpec.mute([(0, False), (3840, True)]),
        ],
        expanded=True,
    )
    .set_automation_state("Kick", target=CprAutomationTarget.pan(), visible=False)
    .clear_automation_lane("Kick", CprAutomationTarget.mute())
    .save("MixSession_automated.cpr")
)

edited = CprSession.open("MixSession_automated.cpr")
vol = find_automation_lane(edited.track("Kick"), CprAutomationTarget.volume())
assert vol is not None and vol.is_active
levels_db = [decode_automation_value(vol.target, pt.value) for pt in vol.points]
```

## CLI Usage

```bash
cprlib info MySong.cpr
cprlib inspect MySong.cpr -o song.json
cprlib dump-records MySong.cpr --channels
cprlib diff MySong_v1.cpr MySong_v2.cpr --bytes
cprlib create NewSession.cpr --sample-rate 48000 --bit-depth 24 --bpm 124
cprlib create FromSpec.cpr --spec session.json --copy-audio
cprlib set-view MySong.cpr MySong_edit.cpr --view project --scroll 0 --zoom-left 0 --close-mixer --mixer-scroll 0 --deselect
```

## License

MIT — see [LICENSE](LICENSE).
