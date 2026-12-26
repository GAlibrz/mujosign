# SPDX-License-Identifier: MIT
"""Muscle groups for clinical nerve-palsy masks on the 39-actuator myoHand."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

from mujosign.utils.joint_names import DEFAULT_MUSCLE_ORDER, strip_laterality

# Innervation groups for the MyoSuite myoHand actuators.
MEDIAN_MUSCLES = [
    "FCR", "PL", "PT", "PQ",
    "FDS5", "FDS4", "FDS3", "FDS2",
    "FDP3", "FDP2",
    "FPL", "OP",
    "LU_RB2",
]
ULNAR_MUSCLES = [
    "FCU",
    "FDP5", "FDP4",
    "LU_RB3",
    "RI2", "UI_UB2", "RI3", "UI_UB3",
    "RI4", "LU_RB4", "UI_UB4",
    "RI5", "LU_RB5", "UI_UB5",
]
RADIAL_MUSCLES = [
    "ECRL", "ECRB", "ECU",
    "EDC5", "EDC4", "EDC3", "EDC2",
    "EDM", "EIP", "EPL", "EPB", "APL",
]

PALSY_GROUPS: Dict[str, List[str]] = {
    "median": MEDIAN_MUSCLES,
    "ulnar": ULNAR_MUSCLES,
    "radial": RADIAL_MUSCLES,
}


def muscle_mask(
    muscle_names: Sequence[str],
    *,
    palsy: Iterable[str] | None = None,
    palsy_scale: float = 0.05,
    healthy_scale: float = 1.0,
) -> List[float]:
    """Return a per-muscle force/activation scale in [0, 1]."""
    disabled = set()
    for group in palsy or []:
        key = str(group).lower()
        if key not in PALSY_GROUPS:
            raise ValueError(f"Unknown palsy group '{group}'. Options: {list(PALSY_GROUPS)}")
        disabled.update(PALSY_GROUPS[key])
    out = []
    for name in muscle_names:
        canon = strip_laterality(str(name))
        out.append(float(palsy_scale if canon in disabled else healthy_scale))
    if not out:
        out = [healthy_scale] * len(DEFAULT_MUSCLE_ORDER)
    return out
