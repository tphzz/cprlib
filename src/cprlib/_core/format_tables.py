"""Immutable Cubase/Nuendo binary enumeration tables for ``cprlib`` (L1)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

# PArrangeSetup pan law codes (Cubase/Nuendo 12+)
PAN_LAW_LABELS: Mapping[int, str] = MappingProxyType(
    {
        1: "-6 dB",
        4: "0 dB",
        6: "Equal Power",
    }
)

# Mapping from PArrangeSetup pan law code to Standard Panner audioComponent u32 code
PAN_LAW_AUDIO_COMPONENT_MAP: Mapping[int, int] = MappingProxyType(
    {
        1: 0,  # -6 dB
        4: 2,  # 0 dB
        6: 4,  # Equal Power
    }
)

# PArrangeSetup project frame rate codes
FRAME_RATE_LABELS: Mapping[int, str] = MappingProxyType(
    {
        3: "25 fps",
        5: "30 fps",
    }
)

# Named-record mixer channel Type codes
CHANNEL_TYPE_LABELS: Mapping[int, str] = MappingProxyType(
    {
        1: "audio",
        2: "group",
        6: "fx",
        7: "input",
        8: "output",
        19: "vca",
    }
)

# Channel Strip Pre section Low-Cut / High-Cut filter slope indices <-> dB/oct
PRE_FILTER_SLOPE_TO_DB: Mapping[int, int] = MappingProxyType({0: 6, 1: 12, 2: 24, 3: 36, 4: 48})
PRE_FILTER_DB_TO_SLOPE: Mapping[int, int] = MappingProxyType({db: idx for idx, db in PRE_FILTER_SLOPE_TO_DB.items()})
