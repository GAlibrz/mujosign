# SPDX-License-Identifier: MIT
"""Cross-entropy method over static muscle excitations in [0, 1]^nu."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from mujosign.scoring import score as default_score


def _clip_excitation(excitation, nu: int, excitation_filter=None) -> np.ndarray:
    a = np.clip(np.asarray(excitation, dtype=np.float32).reshape(-1), 0.0, 1.0)
    if a.shape[0] != nu:
        raise ValueError(f"Expected excitation dim {nu}, got {a.shape[0]}")
    if excitation_filter is not None:
        a = np.asarray(excitation_filter(a), dtype=np.float32).reshape(-1)
        a = np.clip(a, 0.0, 1.0)
    return a


def _eval_excitation(
    adapter,
    spec,
    scoring_fn,
    excitation,
    steps: int,
    *,
    start_state: Optional[Dict[str, Any]] = None,
    excitation_filter=None,
):
    if start_state is not None:
        adapter.set_state(start_state)
    else:
        adapter.reset()
    if hasattr(adapter, "reset_episode_clock"):
        adapter.reset_episode_clock()
    a = _clip_excitation(excitation, int(adapter.nu), excitation_filter)
    for _ in range(int(steps)):
        _, _, term, trunc, _ = adapter.step(a)
        if term or trunc:
            if start_state is not None:
                # Continuous evals must keep the captured pose; only refresh the
                # episode clock so TimeLimit does not freeze the hand open.
                if hasattr(adapter, "reset_episode_clock"):
                    adapter.reset_episode_clock()
            else:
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
    init_mean: Optional[Sequence[float]] = None,
    init_candidates: Optional[Sequence[Sequence[float]]] = None,
    start_state: Optional[Dict[str, Any]] = None,
    excitation_filter=None,
    **_unused,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float]]:
    rng = np.random.default_rng(seed)
    nu = int(adapter.nu)
    if init_mean is None:
        mu = np.full((nu,), 0.25, dtype=float)
    else:
        mu = _clip_excitation(init_mean, nu, excitation_filter).astype(float)
    std = np.full((nu,), float(init_std), dtype=float)
    elite_n = max(2, int(round(population * elite_frac)))

    seeds = [mu.copy()]
    if init_candidates:
        for cand in init_candidates:
            seeds.append(_clip_excitation(cand, nu, excitation_filter).astype(float))

    best_a = seeds[0].copy()
    best_total, best_br, best_snap = _eval_excitation(
        adapter,
        spec,
        scoring_fn,
        best_a,
        steps_per_eval,
        start_state=start_state,
        excitation_filter=excitation_filter,
    )
    for cand in seeds[1:]:
        total, br, snap = _eval_excitation(
            adapter,
            spec,
            scoring_fn,
            cand,
            steps_per_eval,
            start_state=start_state,
            excitation_filter=excitation_filter,
        )
        if total < best_total:
            best_total, best_a, best_br, best_snap = total, cand.copy(), br, snap
    if verbose:
        print(f"[cem] init total={best_total:.4f}")

    for it in range(int(iterations)):
        samples = rng.normal(mu, std, size=(population, nu))
        samples = np.clip(samples, 0.0, 1.0)
        # Keep the warm-start / incumbent inside the evaluated pool.
        samples[0] = best_a
        if it == 0 and len(seeds) > 1:
            for i, cand in enumerate(seeds[: min(len(seeds), population)]):
                samples[i] = cand
        scored = []
        for i in range(population):
            total, br, snap = _eval_excitation(
                adapter,
                spec,
                scoring_fn,
                samples[i],
                steps_per_eval,
                start_state=start_state,
                excitation_filter=excitation_filter,
            )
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
