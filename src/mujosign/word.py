# SPDX-License-Identifier: MIT
"""Continuous ASL word co-articulation under muscle dynamics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mujosign.scoring import score
from mujosign.specs import load_asl_spec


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


def run_word(
    adapter,
    word: str,
    activations_by_letter: Dict[str, np.ndarray],
    *,
    hold_steps: int = 25,
    transition_steps: int = 18,
    settle_score: bool = True,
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

    prev_a = np.asarray(activations_by_letter[letters[0]], dtype=float)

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
        return rec, snap, breakdown

    for i, letter in enumerate(letters):
        target_a = np.asarray(activations_by_letter[letter], dtype=float)
        trans_scores = []
        if i > 0:
            seq = interpolate_activations(prev_a, target_a, transition_steps)
            for a in seq:
                adapter.step(a)
                rec, _, br = _record(letter, "transition", a)
                trans_scores.append(br["total"])
        # Hold the letter pose.
        hold_scores = []
        last_snap = None
        last_br = None
        for _ in range(hold_steps):
            adapter.step(target_a)
            rec, last_snap, last_br = _record(letter, "hold", target_a)
            hold_scores.append(last_br["total"])
        hold_arr = np.asarray(hold_scores, dtype=float)
        effort_arr = np.asarray([r["effort"] for r in timeline if r["letter"] == letter], dtype=float)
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
        })
        prev_a = target_a

    angles = np.asarray(angle_traj, dtype=float) if angle_traj else np.zeros((0, 1))
    acts = np.stack(act_traj, axis=0) if act_traj else np.zeros((0, adapter.nu))
    summary = {
        "word": word,
        "letters": per_letter,
        "mean_letter_score": float(np.mean([p["accuracy_score"] for p in per_letter])),
        "peak_effort": float(max(p["peak_effort"] for p in per_letter)),
        "mean_effort": float(np.mean([p["mean_effort"] for p in per_letter])),
        "trajectory_smoothness": _smoothness(angles),
        "activation_smoothness": _smoothness(acts),
        "n_steps": len(timeline),
    }
    return {"summary": summary, "timeline": timeline}


def load_activation_dir(path: Path | str) -> Dict[str, np.ndarray]:
    root = Path(path)
    out: Dict[str, np.ndarray] = {}
    for fp in sorted(root.glob("**/activation.json")):
        data = json.loads(fp.read_text())
        letter = None
        gesture = str(data.get("gesture") or fp.parent.name)
        if gesture.upper().startswith("ASL_"):
            letter = gesture.split("_")[-1].upper()
        elif len(gesture) == 1:
            letter = gesture.upper()
        if letter and "activations" in data:
            out[letter] = np.asarray(data["activations"], dtype=float)
    # Also accept per-letter npy/json
    for fp in sorted(root.glob("*.json")):
        if fp.name in ("summary.json", "activation.json"):
            continue
        try:
            data = json.loads(fp.read_text())
        except Exception:
            continue
        if isinstance(data, dict) and "activations" in data:
            letter = fp.stem.replace("asl_", "").upper()
            if len(letter) == 1:
                out[letter] = np.asarray(data["activations"], dtype=float)
    return out
