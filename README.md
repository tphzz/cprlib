# cprlib

Pure-Python, zero-dependency library and CLI for reading, inspecting, diffing, patching, and **zero-donor synthesizing** modern Steinberg **Cubase / Nuendo `.cpr`** (Cubase 12+ / Nuendo 12+) binary project files.

Modeled after [`ptxlib`](https://github.com/tphzz/ptxlib) with a strict 7-tier acyclic architecture (`L0..L5`), full static typing, and zero third-party runtime dependencies.

## Capabilities (`0.3.0`)

- **Zero third-party dependencies** (`requires-python >= 3.11`, pure stdlib).
- **Zero-donor `.cpr` synthesis & full mix-template authoring (`create_blank_cpr_bytes`, `CprSessionBuilder`, `CprSessionSpec`):** Synthesize complete Cubase 12+ / Pro 16 compatible projects and mix templates purely in Python with zero donor/template files — supporting sample rates (`44.1`–`384 kHz`), bit depths (`16`/`24`/`32`-bit int or `32`/`64`-bit float), tempo, time signatures, pan law & frame rate, custom `UColorSet` project color palettes, nested folders, **Group Channels** (including `tGgF`-linked Folder+Group pairs), **FX Channels**, **VCA Faders** with cascading `ChannelLink/groups`, **16-slot `SendFolder`** routing, **16-slot `InsertFolder`** VST3 plugin instantiation (multi-bus sidechain/output arrangements, unique per-instance IDs, and `(audioComponent, editController)` state blobs), **`Stereo Out` master channel** configuration, interleaved track ordering, Mono/Stereo audio tracks, fader/pre-gain/pan/phase/mute/color settings, audio clips with Strip Silence subclip deduplication, clip gain, dynamic **Event Volume Curves** (multi-point linear & rational Bézier envelopes), event mute, linear fade-in/fade-out, and initial Project/Mixer window view.
- **Offline batch writer & 64-bit `ARCH` relocator (`write_offline_cpr_session`, `build_offline_cpr_bytes`):** Inject folders, Group/FX/VCA channels, Mono/Stereo audio tracks, sends, VST3 inserts, bus routing by name or UID, and Pool-registered WAV events into existing Cubase templates or blank sessions with full 64-bit `ARCH` object-size, classref, Track-ID map, and `PPool` relocation.
- **Transactional immutable-source editing & graph-aware orphan pruning (`CprSession.edit()`, `CprSessionEditor`, `cprlib.patches`):** Fluent chaining with automatic context-manager rollback for settings, single-pass batch channel mixer patching (`ChannelMixerPatch`, `patch_channels_mixer`, `CprSessionEditor.patch_channels_mixer`), validated track & folder removal (`remove_tracks` — supports folders, Group/FX buses, VCAs, and clip-free tracks; raises `CprValidationError` if a track owns a Pool-referenced `PAudioClip`), and graph-aware orphan pruning (`prune_empty_folders`, `CprPruneResult` — removes empty folders, `tGgF`-linked Group Channels, cascading downstream Group buses with zero surviving feeders, and unused VCAs + orphaned `Devices/ChannelLink` entries while pruning `WindowLayouts`/`ProjectLayouts` `TrackLists`, promoting any deleted inline `ARCH` class chains onto surviving instances, clearing dangling Output/Send/Direct Routing references in-place, and preserving FX return folders by default), Steinberg 3-segment fader volume, Pre-Gain, Pre section Low-Cut/High-Cut filters (`6`/`12`/`24`/`36`/`48 dB/oct`), Standard Balance pan, phase polarity, main & Direct Routing (`outputBusEnable`, `SummingMode`, `Bypass`, and Slots 2–8 destination bus UIDs; note that OFF slot activation requires inserting a missing `On` record and is not toggled in-place), VST3 insert bypass/parameters, track color, clip gain, event mute, dynamic Event Volume Curves, opening window view (`project`/`mixer`), and structural folder/track/Group/FX/VCA additions.
- **Full `.cpr` inspection (`CprSession`):** Container framing (`RIF2`/`RIFF`), recursive Steinberg named-record AST codec, folder/track hierarchy (including resolved `tGgF` folder-to-Group track and channel indices), mixer channels (including Pre filters & Direct Routing), routing graphs (JSON/Mermaid covering main, direct, and send edges), link groups, VST3 inserts & Slot-A trim inspection, Audio Pool clips & relink auditing, dynamic Event Volume Curves, MIDI parts, automation lanes, timeline (tempo, time signature, markers), and window view state.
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

## CLI Usage

```bash
cprlib info MySong.cpr
cprlib inspect MySong.cpr -o song.json
cprlib dump-records MySong.cpr --channels
cprlib diff MySong_v1.cpr MySong_v2.cpr --bytes
cprlib create NewSession.cpr --sample-rate 48000 --bit-depth 24 --bpm 124
cprlib create FromSpec.cpr --spec session.json --copy-audio
cprlib set-view MySong.cpr MySong_edit.cpr --view project --scroll 0 --zoom-left 0 --deselect
```

## License

MIT — see [LICENSE](LICENSE).
