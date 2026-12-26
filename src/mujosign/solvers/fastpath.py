# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import Callable, Dict, Any, Tuple, Optional
import numpy as np
import math
import random

from mujosign.scoring import score as default_score


def _score_adapter(adapter, spec, scoring_fn, action) -> Tuple[float, Dict[str, float], Dict[str, float], Dict[str, Any]]:
    snap = adapter.snapshot(activations=action)
    # Legacy scorers accepted (angles_deg, spec); new scorers accept a snapshot.
    try:
        breakdown = scoring_fn(snap, spec)
    except Exception:
        breakdown = scoring_fn(snap.get("angles_deg", {}), spec)
    if "total" not in breakdown:
        breakdown = default_score(snap, spec)
    total = float(breakdown.get("total", math.inf))
    return total, breakdown, snap.get("angles_deg", {}), snap


def _rollout_static_action(
    adapter,
    action: np.ndarray,
    steps: int = 30,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Apply a constant action for `steps`, then read joint angles.

    Returns:
        angles_deg: dict[str, float]
        info: dict with snapshot
    """
    obs, info0 = adapter.reset()
    for _ in range(steps):
        obs, rew, terminated, truncated, info = adapter.step(action)
        if terminated or truncated:
            obs, info0 = adapter.reset()
    snap = adapter.snapshot(activations=action)
    return snap.get("angles_deg", adapter.get_joint_angles_deg()), {"obs": obs, "snapshot": snap}


def optimize(
    adapter,
    spec: Dict[str, Any],
    scoring_fn: Callable = default_score,
    *,
    steps_per_eval: int = 30,
    passes: int = 3,
    step_schedule: Optional[list] = None,
    seed: int = 0,
    effort_weight: float = 0.0,
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float]]:
    """
    Coordinate-descent over activations a ∈ [0,1]^nu for a *static pose*.
    """
    rng = random.Random(seed)
    nu = getattr(adapter, "nu", None) or getattr(adapter.env.action_space, "shape", [None])[0]
    if not isinstance(nu, int):
        raise ValueError("Cannot determine action dimension (nu). Ensure adapter.nu is set.")

    if step_schedule is None:
        step_schedule = [0.2, 0.1, 0.05]
    if passes > len(step_schedule):
        last = step_schedule[-1]
        step_schedule = step_schedule + [last * (0.5 ** k) for k in range(1, passes - len(step_schedule) + 1)]
    else:
        step_schedule = step_schedule[:passes]

    def eval_action(a: np.ndarray) -> Tuple[float, Dict[str, float], Dict[str, float]]:
        adapter.reset()
        for _ in range(steps_per_eval):
            _, _, terminated, truncated, _ = adapter.step(a)
            if terminated or truncated:
                adapter.reset()
        total, breakdown, angles, _snap = _score_adapter(adapter, spec, scoring_fn, a)
        if effort_weight > 0:
            extra = effort_weight * float(np.sum(a * a))
            total = total + extra
            breakdown = dict(breakdown)
            breakdown["total"] = total
            breakdown["effort"] = float(breakdown.get("effort", 0.0)) + extra
        return total, breakdown, angles

    a = np.zeros((nu,), dtype=float)
    best_total, best_breakdown, best_angles = eval_action(a)

    if verbose:
        print(f"[fastpath] init total={best_total:.4f}")

    for pass_idx, delta in enumerate(step_schedule, 1):
        improved = False
        if verbose:
            print(f"[fastpath] pass {pass_idx}/{passes}  step={delta}")

        for i in range(nu):
            base_a = a.copy()

            cand_up = base_a.copy()
            cand_up[i] = min(1.0, max(0.0, cand_up[i] + delta))
            up_total, up_breakdown, up_angles = eval_action(cand_up)

            cand_dn = base_a.copy()
            cand_dn[i] = min(1.0, max(0.0, cand_dn[i] - delta))
            dn_total, dn_breakdown, dn_angles = eval_action(cand_dn)

            if up_total < best_total and up_total <= dn_total:
                a = cand_up
                best_total, best_breakdown, best_angles = up_total, up_breakdown, up_angles
                improved = True
                if verbose:
                    print(f"[fastpath]  i={i:02d}  +{delta:.3f}  total={best_total:.4f}")
            elif dn_total < best_total and dn_total < up_total:
                a = cand_dn
                best_total, best_breakdown, best_angles = dn_total, dn_breakdown, dn_angles
                improved = True
                if verbose:
                    print(f"[fastpath]  i={i:02d}  -{delta:.3f}  total={best_total:.4f}")

        if verbose:
            print(f"[fastpath] end pass {pass_idx}: total={best_total:.4f}")

        if not improved:
            if verbose:
                print("[fastpath] no improvement; stopping early.")
            break

    return a, best_breakdown, best_angles
