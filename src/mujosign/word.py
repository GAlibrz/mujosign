# SPDX-License-Identifier: MIT
"""Continuous ASL word co-articulation under muscle dynamics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from mujosign.dynamic import (
    is_trajectory,
    replay_dynamic_letter,
    solve_dynamic_letter,
    static_activation,
    trajectory_activations,
)
from mujosign.scoring import score, score_adapter
from mujosign.solvers.cem import optimize
from mujosign.specs import load_asl_spec
from mujosign.utils.joint_names import strip_laterality

# Finger/thumb extensors. A passive release does not uncurl myoHand: after a
# fist, zero excitation leaves the fingers flexed near the joint stops.
_EXTENSOR_MUSCLES = {
    "EDC2", "EDC3", "EDC4", "EDC5", "EIP", "EDM", "EPL", "EPB", "APL",
}


def needs_opening(adapter, spec: Dict[str, Any], flex_margin_deg: float = 25.0) -> bool:
    """Open only when the next letter needs a currently flexed finger to extend."""
    angles = adapter.get_joint_angles_deg()
    joints = spec.get("joints") or {}
    for finger in ("index", "middle", "ring", "little"):
        rule = joints.get(f"{finger}_MCP_flex") or joints.get(f"{finger}_PIP_flex")
        if not rule:
            continue
        target = float(rule.get("target", 0.0))
        current = float(angles.get(f"{finger}_MCP_flex", 0.0))
        if target <= 30.0 and current > target + flex_margin_deg:
            return True
    return False


def opening_excitation(adapter, level: float = 0.82) -> np.ndarray:
    names = [strip_laterality(n) for n in (adapter.muscle_order or getattr(adapter, "_actuator_names", []))]
    a = np.full(int(adapter.nu), 0.03, dtype=float)
    for i, name in enumerate(names):
        if name in _EXTENSOR_MUSCLES:
            a[i] = float(level if name != "APL" else min(level, 0.55))
    return a

ActivationLike = Union[np.ndarray, Sequence[np.ndarray], Dict[str, Any]]


def _smoothness(traj: np.ndarray) -> float:
    if traj.shape[0] < 3:
        return 0.0
    vel = np.diff(traj, axis=0)
    acc = np.diff(vel, axis=0)
    return float(np.mean(np.sum(acc * acc, axis=1)))


def interpolate_activations(a0: np.ndarray, a1: np.ndarray, n: int) -> np.ndarray:
    n = max(1, int(n))
    ts = np.linspace(0.0, 1.0, n, endpoint=False)
    # Smoothstep for less jerky co-articulation.
    ss = ts * ts * (3.0 - 2.0 * ts)
    return np.stack([(1.0 - t) * a0 + t * a1 for t in ss], axis=0)


def _as_static(value: ActivationLike) -> np.ndarray:
    return static_activation(value)


def _eval_hold(adapter, spec, activations, hold_steps: int, excitation_filter=None):
    a = np.asarray(activations, dtype=float)
    if excitation_filter is not None:
        a = np.asarray(excitation_filter(a), dtype=float)
    last_br = None
    last_snap = None
    for _ in range(int(hold_steps)):
        adapter.step(a)
        last_snap = adapter.snapshot(activations=a)
        last_br = score(last_snap, spec, activations=a)
        if hasattr(adapter, "reset_episode_clock"):
            adapter.reset_episode_clock()
    return a, last_snap, last_br


def refine_from_state(
    adapter,
    spec: Dict[str, Any],
    warm_start: np.ndarray,
    *,
    iterations: int = 8,
    population: int = 16,
    steps_per_eval: int = 22,
    seed: int = 0,
    excitation_filter=None,
    extra_candidates: Optional[Sequence[np.ndarray]] = None,
) -> tuple[np.ndarray, Dict[str, float]]:
    """Warm-started CEM from the live MuJoCo state. Never teleports qpos on playback."""
    start_state = adapter.get_state()
    candidates = [np.asarray(warm_start, dtype=float)]
    if extra_candidates:
        candidates.extend(np.asarray(c, dtype=float) for c in extra_candidates)
    a, breakdown, _ = optimize(
        adapter,
        spec,
        score,
        iterations=iterations,
        population=population,
        steps_per_eval=steps_per_eval,
        seed=seed,
        verbose=False,
        init_mean=warm_start,
        init_candidates=candidates,
        start_state=start_state,
        excitation_filter=excitation_filter,
        init_std=0.18,
    )
    adapter.set_state(start_state)
    return np.asarray(a, dtype=float), breakdown


def run_word(
    adapter,
    word: str,
    activations_by_letter: Dict[str, ActivationLike],
    *,
    hold_steps: int = 25,
    transition_steps: int = 18,
    settle_score: bool = True,
    refine_transitions: bool = True,
    release_steps: int = 6,
    refine_iters: int = 12,
    refine_pop: int = 22,
    refine_steps: int = 40,
    seed: int = 0,
    excitation_filter=None,
) -> Dict[str, Any]:
    word = "".join(ch for ch in word.upper() if ch.isalpha())
    if not word:
        raise ValueError("Word must contain A-Z letters")

    letters = list(word)
    missing = [L for L in letters if L not in activations_by_letter]
    if missing:
        raise KeyError(f"Missing solved activations for letters: {missing}")

    adapter.reset()
    timeline: List[Dict[str, Any]] = []
    per_letter: List[Dict[str, Any]] = []
    angle_traj = []
    act_traj = []
    qpos_traj = []
    used_activations: Dict[str, Any] = {}

    prev_a = _as_static(activations_by_letter[letters[0]])

    def _record(letter: str, phase: str, a: np.ndarray):
        snap = adapter.snapshot(activations=a)
        spec = load_asl_spec(letter)
        breakdown = score(snap, spec, activations=a)
        rec = {
            "letter": letter,
            "phase": phase,
            "score": breakdown,
            "angles_deg": snap["angles_deg"],
            "effort": breakdown["effort"],
        }
        timeline.append(rec)
        angle_traj.append([snap["angles_deg"].get(k, 0.0) for k in sorted(snap["angles_deg"])])
        act_traj.append(np.asarray(a, dtype=float))
        qpos_traj.append(np.array(adapter.data.qpos, dtype=float, copy=True))
        return rec, snap, breakdown

    def _maybe_open(letter: str, spec: Dict[str, Any], trans_scores: list) -> np.ndarray:
        nonlocal prev_a
        if hasattr(adapter, "reset_episode_clock"):
            adapter.reset_episode_clock()
        if release_steps <= 0 or not needs_opening(adapter, spec):
            return prev_a
        release = opening_excitation(adapter)
        for a in interpolate_activations(prev_a, release, max(1, release_steps)):
            adapter.step(a)
            rec, _, br = _record(letter, "release", a)
            trans_scores.append(br["total"])
        for _ in range(max(12, release_steps * 3)):
            adapter.step(release)
            rec, _, br = _record(letter, "release", release)
            trans_scores.append(br["total"])
        prev_a = release
        return release

    for i, letter in enumerate(letters):
        spec = load_asl_spec(letter)
        stored = activations_by_letter[letter]
        trans_scores = []
        qpos_before = np.array(adapter.data.qpos, dtype=float, copy=True)
        hold_scores = []
        last_snap = None
        last_br = None

        if spec.get("dynamic") or is_trajectory(stored):
            if i > 0:
                _maybe_open(letter, spec, trans_scores)
            if not is_trajectory(stored):
                live = adapter.get_state()
                stored = solve_dynamic_letter(
                    adapter,
                    spec,
                    iterations=refine_iters,
                    population=refine_pop,
                    steps_per_eval=refine_steps,
                    seed=seed + i,
                    excitation_filter=excitation_filter,
                    from_current_state=True,
                    init_activation=prev_a if i > 0 else None,
                )
                adapter.set_state(live)
            frames = trajectory_activations(stored)
            target_a = frames[0]
            if i > 0:
                seq = interpolate_activations(prev_a, target_a, transition_steps)
                for a in seq:
                    adapter.step(a)
                    rec, _, br = _record(letter, "transition", a)
                    trans_scores.append(br["total"])
            last_a = frames[-1]
            for kf_i, frame_a in enumerate(frames):
                kf_hold = hold_steps if kf_i == len(frames) - 1 else max(8, hold_steps // 2)
                for _ in range(kf_hold):
                    adapter.step(frame_a)
                    rec, last_snap, last_br = _record(letter, "hold", frame_a)
                    hold_scores.append(last_br["total"])
                    if hasattr(adapter, "reset_episode_clock"):
                        adapter.reset_episode_clock()
                last_a = frame_a
            target_a = last_a
            used_activations[letter] = (
                stored
                if is_trajectory(stored)
                else {"activations": last_a.tolist(), "keyframes": [{"activations": f.tolist()} for f in frames]}
            )
        else:
            static_a = _as_static(stored)
            target_a = static_a.copy()
            if i > 0:
                _maybe_open(letter, spec, trans_scores)
                if refine_transitions:
                    refined, _ = refine_from_state(
                        adapter,
                        spec,
                        static_a,
                        iterations=refine_iters,
                        population=refine_pop,
                        steps_per_eval=refine_steps,
                        seed=seed + 31 * i,
                        excitation_filter=excitation_filter,
                        extra_candidates=[static_a, prev_a],
                    )
                    state_after_release = adapter.get_state()
                    _, _, replay_br = _eval_hold(adapter, spec, static_a, hold_steps, excitation_filter)
                    adapter.set_state(state_after_release)
                    _, _, refined_br = _eval_hold(adapter, spec, refined, hold_steps, excitation_filter)
                    adapter.set_state(state_after_release)
                    target_a = refined if refined_br["total"] <= replay_br["total"] else static_a
                seq = interpolate_activations(prev_a, target_a, transition_steps)
                for a in seq:
                    adapter.step(a)
                    rec, _, br = _record(letter, "transition", a)
                    trans_scores.append(br["total"])
            for _ in range(hold_steps):
                adapter.step(target_a)
                rec, last_snap, last_br = _record(letter, "hold", target_a)
                hold_scores.append(last_br["total"])
                if hasattr(adapter, "reset_episode_clock"):
                    adapter.reset_episode_clock()
            used_activations[letter] = np.asarray(target_a, dtype=float)

        hold_arr = np.asarray(hold_scores, dtype=float)
        effort_arr = np.asarray([r["effort"] for r in timeline if r["letter"] == letter], dtype=float)
        qpos_after = np.array(adapter.data.qpos, dtype=float, copy=True)
        per_letter.append({
            "letter": letter,
            "accuracy_score": float(hold_arr[-1] if settle_score else hold_arr.mean()),
            "mean_hold_score": float(hold_arr.mean()),
            "transition_time_steps": int(transition_steps if i > 0 else 0),
            "transition_final_score": float(trans_scores[-1]) if trans_scores else None,
            "peak_effort": float(effort_arr.max()) if effort_arr.size else 0.0,
            "mean_effort": float(effort_arr.mean()) if effort_arr.size else 0.0,
            "pose_error": float(last_br["pose_error"]) if last_br else None,
            "contact_error": float(last_br["contact_error"]) if last_br else None,
            "qpos_delta_from_prev": float(np.max(np.abs(qpos_after - qpos_before))),
        })
        prev_a = np.asarray(target_a, dtype=float)

    angles = np.asarray(angle_traj, dtype=float) if angle_traj else np.zeros((0, 1))
    acts = np.stack(act_traj, axis=0) if act_traj else np.zeros((0, adapter.nu))
    qpos = np.stack(qpos_traj, axis=0) if qpos_traj else np.zeros((0, 1))
    qpos_step = np.max(np.abs(np.diff(qpos, axis=0)), axis=1) if qpos.shape[0] >= 2 else np.zeros((0,))
    summary = {
        "word": word,
        "letters": per_letter,
        "mean_letter_score": float(np.mean([p["accuracy_score"] for p in per_letter])),
        "peak_effort": float(max(p["peak_effort"] for p in per_letter)),
        "mean_effort": float(np.mean([p["mean_effort"] for p in per_letter])),
        "trajectory_smoothness": _smoothness(angles),
        "activation_smoothness": _smoothness(acts),
        "n_steps": len(timeline),
        "max_qpos_step": float(qpos_step.max()) if qpos_step.size else 0.0,
        "refine_transitions": bool(refine_transitions),
    }
    return {"summary": summary, "timeline": timeline, "used_activations": used_activations, "qpos": qpos}


def load_activation_dir(path: Path | str) -> Dict[str, Any]:
    root = Path(path)
    out: Dict[str, Any] = {}

    def _ingest(letter: Optional[str], data: dict) -> None:
        if not letter:
            return
        if data.get("keyframes"):
            out[letter] = data
        elif "activations" in data:
            out[letter] = np.asarray(data["activations"], dtype=float)

    for fp in sorted(root.glob("**/activation.json")):
        data = json.loads(fp.read_text())
        letter = None
        gesture = str(data.get("gesture") or fp.parent.name)
        if gesture.upper().startswith("ASL_"):
            letter = gesture.split("_")[-1].upper()
        elif len(gesture) == 1:
            letter = gesture.upper()
        elif len(fp.parent.name) == 1:
            letter = fp.parent.name.upper()
        _ingest(letter, data)
    # Also accept per-letter npy/json
    for fp in sorted(root.glob("*.json")):
        if fp.name in ("summary.json", "activation.json"):
            continue
        try:
            data = json.loads(fp.read_text())
        except Exception:
            continue
        if isinstance(data, dict) and ("activations" in data or "keyframes" in data):
            letter = fp.stem.replace("asl_", "").upper()
            if len(letter) == 1:
                _ingest(letter, data)
    return out
