# SPDX-License-Identifier: MIT
"""Solve and replay dynamic ASL letters (J, Z) as continuous keyframe trajectories."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mujosign.scoring import score, score_adapter
from mujosign.solvers.cem import optimize
from mujosign.specs import keyframe_spec


def is_trajectory(value: Any) -> bool:
    if isinstance(value, dict) and "keyframes" in value:
        return True
    if isinstance(value, (list, tuple)) and value and not np.isscalar(value[0]):
        arr = np.asarray(value[0], dtype=float)
        return arr.ndim == 1
    return False


def trajectory_activations(value: Any) -> List[np.ndarray]:
    if isinstance(value, dict) and "keyframes" in value:
        frames = value["keyframes"]
        out = []
        for kf in frames:
            if isinstance(kf, dict):
                out.append(np.asarray(kf["activations"], dtype=float))
            else:
                out.append(np.asarray(kf, dtype=float))
        return out
    if isinstance(value, (list, tuple)):
        return [np.asarray(v, dtype=float) for v in value]
    return [np.asarray(value, dtype=float)]


def static_activation(value: Any) -> np.ndarray:
    frames = trajectory_activations(value)
    return np.asarray(frames[-1], dtype=float)


def solve_dynamic_letter(
    adapter,
    spec: Dict[str, Any],
    *,
    iterations: int = 8,
    population: int = 16,
    steps_per_eval: int = 24,
    seed: int = 0,
    verbose: bool = False,
    excitation_filter=None,
    from_current_state: bool = False,
    init_activation: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Solve each keyframe from the previous keyframe's live MuJoCo state."""
    keyframes = list(spec.get("keyframes") or [])
    if not keyframes:
        raise ValueError(f"Spec {spec.get('gesture')} has no keyframes")

    if not from_current_state:
        adapter.reset()
    solved: List[Dict[str, Any]] = []
    prev_a: Optional[np.ndarray] = None if init_activation is None else np.asarray(init_activation, dtype=float)
    start_state = adapter.get_state()

    for i, kf in enumerate(keyframes):
        kf_spec = keyframe_spec(spec, kf)
        hold = int(kf.get("hold_steps") or steps_per_eval)
        init = prev_a if prev_a is not None else None
        a, breakdown, _angles = optimize(
            adapter,
            kf_spec,
            score,
            iterations=iterations,
            population=population,
            steps_per_eval=max(steps_per_eval, hold),
            seed=seed + i,
            verbose=verbose,
            init_mean=init,
            init_candidates=[init] if init is not None else None,
            start_state=start_state,
            excitation_filter=excitation_filter,
            init_std=0.22 if init is not None else 0.35,
        )
        adapter.set_state(start_state)
        a = np.asarray(a, dtype=float)
        if excitation_filter is not None:
            a = np.asarray(excitation_filter(a), dtype=float)
        for _ in range(hold):
            adapter.step(a)
        breakdown = score_adapter(adapter, kf_spec, activations=a, prev_activations=prev_a)
        solved.append(
            {
                "t": float(kf.get("t", i / max(1, len(keyframes) - 1))),
                "hold_steps": hold,
                "activations": a.tolist(),
                "scores": breakdown,
                "notes": kf.get("notes", ""),
            }
        )
        prev_a = a
        start_state = adapter.get_state()

    last = solved[-1]
    return {
        "letter": spec.get("letter"),
        "gesture": spec.get("gesture"),
        "dynamic": True,
        "activations": last["activations"],
        "keyframes": solved,
        "scores": last["scores"],
        "n_keyframes": len(solved),
    }


def replay_dynamic_letter(
    adapter,
    trajectory: Any,
    spec: Dict[str, Any],
    *,
    from_current_state: bool = False,
    excitation_filter=None,
) -> Dict[str, Any]:
    """Play a stored keyframe trajectory continuously. Does not reset qpos unless asked."""
    frames = trajectory_activations(trajectory)
    keyframes = list(spec.get("keyframes") or [])
    if not from_current_state:
        adapter.reset()
    timeline = []
    prev_a = None
    last_br = None
    for i, a in enumerate(frames):
        a = np.asarray(a, dtype=float)
        if excitation_filter is not None:
            a = np.asarray(excitation_filter(a), dtype=float)
        hold = 16
        kf_spec = spec
        if i < len(keyframes):
            hold = int(keyframes[i].get("hold_steps") or hold)
            kf_spec = keyframe_spec(spec, keyframes[i])
        if prev_a is not None:
            n = 8
            ts = np.linspace(0.0, 1.0, n, endpoint=False)
            ss = ts * ts * (3.0 - 2.0 * ts)
            for t in ss:
                blend = (1.0 - t) * prev_a + t * a
                adapter.step(blend)
        for _ in range(hold):
            adapter.step(a)
            last_br = score_adapter(adapter, kf_spec, activations=a, prev_activations=prev_a)
            timeline.append({"keyframe": i, "total": last_br["total"]})
        prev_a = a
    return {"scores": last_br, "timeline": timeline, "n_keyframes": len(frames)}
