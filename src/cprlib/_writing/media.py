"""Pure-stdlib placeholder WAV media generator for offline ``.cpr`` testing and relink tools (L2W)."""

from __future__ import annotations

import io
import math
from pathlib import Path
import struct
import wave

from .._core.io import atomic_write_bytes
from .._core.models import CprValidationError

_MAX_PLACEHOLDER_SAMPLE_RATE: int = 1_000_000
_MAX_PLACEHOLDER_PCM_BYTES: int = 256 * 1024 * 1024  # 256 MiB safety cap (well under 4 GiB RIFF limit)


def _validate_wav_args(
    sample_rate: int,
    bit_depth: int,
    channels: int,
    duration_sec: float,
    frequency_hz: float,
    amplitude: float,
) -> tuple[int, int]:
    if (
        not isinstance(sample_rate, int)
        or isinstance(sample_rate, bool)
        or not (1 <= sample_rate <= _MAX_PLACEHOLDER_SAMPLE_RATE)
    ):
        raise CprValidationError(
            f"sample_rate must be an integer in 1..{_MAX_PLACEHOLDER_SAMPLE_RATE}, got {sample_rate!r}"
        )
    if bit_depth not in (16, 24) or isinstance(bit_depth, bool):
        raise CprValidationError(f"bit_depth must be 16 or 24, got {bit_depth!r}")
    if not isinstance(channels, int) or isinstance(channels, bool) or not (1 <= channels <= 64):
        raise CprValidationError(f"channels must be an integer in 1..64, got {channels!r}")
    if (
        isinstance(duration_sec, bool)
        or not isinstance(duration_sec, (int, float))
        or not math.isfinite(duration_sec)
        or duration_sec <= 0.0
    ):
        raise CprValidationError(f"duration_sec must be finite and positive, got {duration_sec!r}")
    if (
        isinstance(frequency_hz, bool)
        or not isinstance(frequency_hz, (int, float))
        or not math.isfinite(frequency_hz)
        or frequency_hz < 0.0
    ):
        raise CprValidationError(f"frequency_hz must be finite and non-negative, got {frequency_hz!r}")
    if (
        isinstance(amplitude, bool)
        or not isinstance(amplitude, (int, float))
        or not math.isfinite(amplitude)
        or not (0.0 <= amplitude <= 1.0)
    ):
        raise CprValidationError(f"amplitude must be finite and within [0.0, 1.0], got {amplitude!r}")
    raw_frames = float(duration_sec) * float(sample_rate)
    if not math.isfinite(raw_frames) or raw_frames > _MAX_PLACEHOLDER_PCM_BYTES:
        raise CprValidationError(f"Requested WAV duration exceeds safety limit: {duration_sec!r}s @ {sample_rate} Hz")
    n_frames = max(1, int(round(raw_frames)))
    sampwidth = bit_depth // 8
    total_bytes = n_frames * channels * sampwidth
    if total_bytes > _MAX_PLACEHOLDER_PCM_BYTES:
        raise CprValidationError(
            f"Requested WAV size ({total_bytes} bytes) exceeds {_MAX_PLACEHOLDER_PCM_BYTES} byte safety limit"
        )
    return n_frames, sampwidth


def write_placeholder_wav(
    path: str | Path,
    *,
    sample_rate: int = 48000,
    bit_depth: int = 24,
    channels: int = 1,
    duration_sec: float = 1.0,
    frequency_hz: float = 0.0,
    amplitude: float = 0.25,
) -> Path:
    """Atomically write a valid PCM WAV file (16-bit or 24-bit, mono/stereo/multichannel) using pure stdlib."""
    n_frames, sampwidth = _validate_wav_args(sample_rate, bit_depth, channels, duration_sec, frequency_hz, amplitude)
    out_path = Path(path)
    if frequency_hz == 0.0 or amplitude == 0.0:
        pcm: bytes | bytearray = bytes(n_frames * channels * sampwidth)
    else:
        max_pos = (1 << (bit_depth - 1)) - 1
        peak = float(amplitude) * max_pos
        buf = bytearray(n_frames * channels * sampwidth)
        pos = 0
        for i in range(n_frames):
            sample = max(
                -max_pos,
                min(max_pos, int(round(peak * math.sin(2.0 * math.pi * float(frequency_hz) * i / sample_rate)))),
            )
            encoded = struct.pack("<h", sample) if bit_depth == 16 else struct.pack("<i", sample)[:3]
            for _ in range(channels):
                buf[pos : pos + sampwidth] = encoded
                pos += sampwidth
        pcm = buf

    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    atomic_write_bytes(out_path, bio.getvalue())
    return out_path
