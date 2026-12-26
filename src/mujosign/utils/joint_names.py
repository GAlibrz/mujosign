# SPDX-License-Identifier: MIT
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

# Mapping from GestureSpec DOF names → MyoSuite myoHand joint names.
# MyoSuite 2 used unsuffixed names (`mcp2_flexion`); MyoSuite 3 uses a
# laterality suffix (`mcp2_flexion_r`). The adapter resolves both.
#
# Finger numbering: 2 = index, 3 = middle, 4 = ring, 5 = little.
# Wrist: model exposes flexion / deviation; spec aliases pitch / yaw.

DOF_MAP = {
    # Index
    "index_MCP_flex": "mcp2_flexion",
    "index_PIP_flex": "pm2_flexion",
    "index_DIP_flex": "md2_flexion",
    "index_MCP_abd": "mcp2_abduction",
    # Middle
    "middle_MCP_flex": "mcp3_flexion",
    "middle_PIP_flex": "pm3_flexion",
    "middle_DIP_flex": "md3_flexion",
    "middle_MCP_abd": "mcp3_abduction",
    # Ring
    "ring_MCP_flex": "mcp4_flexion",
    "ring_PIP_flex": "pm4_flexion",
    "ring_DIP_flex": "md4_flexion",
    "ring_MCP_abd": "mcp4_abduction",
    # Little
    "little_MCP_flex": "mcp5_flexion",
    "little_PIP_flex": "pm5_flexion",
    "little_DIP_flex": "md5_flexion",
    "little_MCP_abd": "mcp5_abduction",
    # Thumb
    "thumb_CMC_flex": "cmc_flexion",
    "thumb_CMC_abd": "cmc_abduction",
    "thumb_MCP_flex": "mp_flexion",
    "thumb_IP_flex": "ip_flexion",
    # Wrist aliases
    "wrist_pitch": "flexion",
    "wrist_yaw": "deviation",
    "wrist_pro_sup": "pro_sup",
}

TIP_SITES = {
    "thumb_tip": "THtip",
    "index_tip": "IFtip",
    "middle_tip": "MFtip",
    "ring_tip": "RFtip",
    "little_tip": "LFtip",
}

PALM_SITE = "S_grasp"
PALM_BODY = "capitate"
INDEX_MCP_BODY = "secondmc"
MIDDLE_MCP_BODY = "thirdmc"
LITTLE_MCP_BODY = "fifthmc"

# Canonical 39-muscle order used by myoHand (unsuffixed). Adapter / discovery
# may append `_r`.
DEFAULT_MUSCLE_ORDER = [
    "ECRL", "ECRB", "ECU", "FCR", "FCU", "PL", "PT", "PQ",
    "FDS5", "FDS4", "FDS3", "FDS2", "FDP5", "FDP4", "FDP3", "FDP2",
    "EDC5", "EDC4", "EDC3", "EDC2", "EDM", "EIP", "EPL", "EPB",
    "FPL", "APL", "OP",
    "RI2", "LU_RB2", "UI_UB2", "RI3", "LU_RB3", "UI_UB3",
    "RI4", "LU_RB4", "UI_UB4", "RI5", "LU_RB5", "UI_UB5",
]

_DISCOVERY_ROOT = Path("assets/discovery")
_LATERALITY_SUFFIXES = ("_r", "_l", "")


def strip_laterality(name: str) -> str:
    if name.endswith("_r") or name.endswith("_l"):
        return name[:-2]
    return name


def resolve_model_name(requested: str, available: Iterable[str]) -> Optional[str]:
    """Match a spec/model name against live names, with optional `_r`/`_l`."""
    names = list(available)
    lookup = {n: n for n in names}
    if requested in lookup:
        return requested
    for suf in _LATERALITY_SUFFIXES:
        cand = f"{requested}{suf}" if suf else requested
        if cand in lookup:
            return cand
    stripped = strip_laterality(requested)
    for n in names:
        if strip_laterality(n) == stripped:
            return n
    return None


def load_muscle_order(env_id: str = "myoHandPoseFixed-v0") -> List[str]:
    """
    Preferred: read actuator_names.json produced by scripts/inspect_names.py.
    Fallback: canonical myoHand 39-muscle list so unit tests and first-run
    CLIs still work before discovery is regenerated.
    """
    path = _DISCOVERY_ROOT / env_id / "actuator_names.json"
    if path.exists():
        names = json.loads(path.read_text())
        if isinstance(names, list) and names:
            return [str(n) for n in names]
    return list(DEFAULT_MUSCLE_ORDER)


def canonical_muscle_names(names: Sequence[str]) -> List[str]:
    return [strip_laterality(str(n)) for n in names]


MUSCLE_ORDER: Optional[List[str]] = None
