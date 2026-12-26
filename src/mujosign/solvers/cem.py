# SPDX-License-Identifier: MIT
"""Cross-entropy method over static muscle excitations in [0, 1]^nu."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from mujosign.scoring import score as default_score


def _eval_excitation(adapter, spec, scoring_fn, excitation, steps: int):
    adapter.reset()
    a = np.clip(np.asarray(excitation, dtype=np.float32), 0.0, 1.0)
    for _ in range(int(steps)):
        _, _, term, trunc, _ = adapter.step(a)
        if term or trunc:
            adapter.reset()
    snap = adapter.snapshot(activations=a)
    breakdown = scoring_fn(snap, spec)
    return float(breakdown.get("total", np.inf)), breakdown, snap


def optimize(
    adapter,
    spec: Dict[str, Any],
    scoring_fn: Callable = default_score,
    *,
    steps_per_eval: int = 30,
    population: int = 32,
    elite_frac: float = 0.2,
    iterations: int = 12,
    init_std: float = 0.35,
    seed: int = 0,
    verbose: bool = True,
    **_unused,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float]]:
    rng = np.random.default_rng(seed)
    nu = int(adapter.nu)
    mu = np.full((nu,), 0.25, dtype=float)
    std = np.full((nu,), float(init_std), dtype=float)
    elite_n = max(2, int(round(population * elite_frac)))

    best_a = mu.copy()
    best_total, best_br, best_snap = _eval_excitation(adapter, spec, scoring_fn, best_a, steps_per_eval)
    if verbose:
        print(f"[cem] init total={best_total:.4f}")

    for it in range(int(iterations)):
        samples = rng.normal(mu, std, size=(population, nu))
        samples = np.clip(samples, 0.0, 1.0)
        scored = []
        for i in range(population):
            total, br, snap = _eval_excitation(adapter, spec, scoring_fn, samples[i], steps_per_eval)
            scored.append((total, samples[i], br, snap))
            if total < best_total:
                best_total, best_a, best_br, best_snap = total, samples[i].copy(), br, snap
        scored.sort(key=lambda x: x[0])
        elite = np.stack([s[1] for s in scored[:elite_n]], axis=0)
        mu = elite.mean(axis=0)
        std = elite.std(axis=0) + 1e-3
        if verbose:
            print(f"[cem] iter {it+1}/{iterations} best={best_total:.4f} mean_elite={scored[0][0]:.4f}")

    angles = best_snap.get("angles_deg", {})
    return best_a.astype(float), best_br, angles
