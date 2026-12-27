#!/usr/bin/env python3
"""Solve ASL letters in parallel and write activations, scores, and tables."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mujosign.specs import ALL_LETTERS, STATIC_LETTERS, load_asl_spec  # noqa: E402

HARD_LETTERS = ("S", "E", "N", "M")


def _pose_focus_spec(spec: dict) -> dict:
    focused = deepcopy(spec)
    weights = dict(focused.get("weights") or {})
    # Keep thumb-tuck / distance relations live; only relax brittle contacts.
    weights["contact_error"] = float(weights.get("contact_error", 1.6)) * 0.35
    focused["weights"] = weights
    return focused


def _thumb_tuck_seed(adapter) -> np.ndarray:
    from mujosign.utils.joint_names import strip_laterality

    names = [strip_laterality(n) for n in (adapter.muscle_order or getattr(adapter, "_actuator_names", []))]
    a = np.full(int(adapter.nu), 0.18, dtype=float)
    flexors = {"FDS2", "FDS3", "FDS4", "FDS5", "FDP2", "FDP3", "FDP4", "FDP5", "FPL", "OP"}
    for i, name in enumerate(names):
        if name in flexors:
            a[i] = 0.72
        if name in {"EPL", "EPB", "APL"}:
            a[i] = 0.08
    return a


def _eval_activation(adapter, spec, activations, steps: int):
    from mujosign.scoring import score_adapter

    adapter.reset()
    a = np.asarray(activations, dtype=float)
    for _ in range(int(steps)):
        adapter.step(a)
    return score_adapter(adapter, spec, activations=a), adapter.get_joint_angles_deg(), adapter.snapshot(activations=a)


def _solve_static(adapter, spec, payload: dict):
    from mujosign.scoring import score
    from mujosign.solvers import get_solver

    solver = get_solver(payload["solver"])
    kwargs = dict(payload["solver_kwargs"])
    letter = payload["letter"]
    hard = letter in HARD_LETTERS or bool(payload.get("refine_hard"))
    seeds = list(payload.get("seeds") or [kwargs.get("seed", 0)])
    steps = int(kwargs.get("steps_per_eval", 30))
    if hard:
        steps = max(steps, int(payload.get("hard_steps", 40)))
        kwargs["steps_per_eval"] = steps

    best = None
    for seed in seeds:
        local_kwargs = {**kwargs, "seed": int(seed)}
        tuck = _thumb_tuck_seed(adapter) if hard else None
        if hard and payload.get("two_stage", True):
            stage1_kwargs = dict(local_kwargs)
            if payload["solver"] == "cem" and tuck is not None:
                stage1_kwargs.update({"init_mean": tuck, "init_candidates": [tuck], "init_std": 0.22})
            a1, _, _ = solver(
                adapter=adapter,
                spec=_pose_focus_spec(spec),
                scoring_fn=score,
                **stage1_kwargs,
            )
            if payload["solver"] == "cem":
                cands = [a1]
                if tuck is not None:
                    cands.append(tuck)
                local_kwargs = {
                    **local_kwargs,
                    "init_mean": a1,
                    "init_candidates": cands,
                    "init_std": 0.18,
                }
        elif hard and payload["solver"] == "cem" and tuck is not None:
            local_kwargs = {
                **local_kwargs,
                "init_mean": tuck,
                "init_candidates": [tuck],
            }
        best_a, breakdown, angles = solver(
            adapter=adapter, spec=spec, scoring_fn=score, **local_kwargs
        )
        breakdown, angles, snap = _eval_activation(adapter, spec, best_a, steps)
        rec = {
            "activations": np.asarray(best_a, dtype=float),
            "scores": breakdown,
            "angles_deg": angles,
            "snap": snap,
            "seed": int(seed),
        }
        if best is None or rec["scores"]["total"] < best["scores"]["total"]:
            best = rec
    return best


def _solve_one(payload: dict) -> dict:
    os.environ.setdefault("MUJOCO_GL", payload.get("gl", "egl"))
    from mujosign.dynamic import solve_dynamic_letter
    from mujosign.runtime import make_adapter

    letter = payload["letter"]
    spec = load_asl_spec(letter)
    env, adapter = make_adapter(payload["env_id"])
    try:
        if spec.get("dynamic") and spec.get("keyframes"):
            kwargs = payload["solver_kwargs"]
            solved = solve_dynamic_letter(
                adapter,
                spec,
                iterations=int(kwargs.get("iterations", 8)),
                population=int(kwargs.get("population", 16)),
                steps_per_eval=int(kwargs.get("steps_per_eval", 24)),
                seed=int(kwargs.get("seed", 0)),
                verbose=False,
            )
            snap = adapter.snapshot(activations=solved["activations"])
            out = {
                "letter": letter,
                "gesture": spec["gesture"],
                "dynamic": True,
                "activations": solved["activations"],
                "keyframes": solved["keyframes"],
                "scores": solved["scores"],
                "angles_deg": adapter.get_joint_angles_deg(),
                "tips_m": {k: np.asarray(v).tolist() for k, v in snap["tips_m"].items()},
                "solver": payload["solver"],
                "n_keyframes": solved["n_keyframes"],
            }
            return out

        best = _solve_static(adapter, spec, payload)
        snap = best["snap"]
        out = {
            "letter": letter,
            "gesture": spec["gesture"],
            "activations": np.asarray(best["activations"], dtype=float).tolist(),
            "scores": best["scores"],
            "angles_deg": best["angles_deg"],
            "tips_m": {k: np.asarray(v).tolist() for k, v in snap["tips_m"].items()},
            "solver": payload["solver"],
            "seed": best["seed"],
        }
        return out
    finally:
        env.close()


def _write_tables(out_dir: Path, rows: list) -> None:
    rows = sorted(rows, key=lambda r: r["letter"])
    summary = {
        "n": len(rows),
        "mean_total": float(np.mean([r["scores"]["total"] for r in rows])) if rows else None,
        "letters": {r["letter"]: r["scores"] for r in rows},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = out_dir / "summary.csv"
    fields = ["letter", "total", "pose_error", "relation_error", "contact_error", "orientation_error", "effort"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            sc = r["scores"]
            w.writerow({"letter": r["letter"], **{k: sc.get(k) for k in fields if k != "letter"}})

    md = ["# ASL solve summary", "", "| Letter | Total | Pose | Relation | Contact | Effort |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        sc = r["scores"]
        md.append(
            f"| {r['letter']} | {sc['total']:.3f} | {sc['pose_error']:.3f} | {sc['relation_error']:.3f} | {sc['contact_error']:.3f} | {sc['effort']:.4f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Parallel ASL letter solver")
    ap.add_argument("--env-id", default="myoHandPoseFixed-v0")
    ap.add_argument("--letters", default="".join(STATIC_LETTERS), help="Letters to solve, e.g. AVO or ABC...")
    ap.add_argument("--solver", default="cem", choices=["cem", "fastpath"])
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--out", default="outputs/asl_solve")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps-per-eval", type=int, default=28)
    ap.add_argument("--cem-iters", type=int, default=10)
    ap.add_argument("--cem-pop", type=int, default=24)
    ap.add_argument("--fastpath-passes", type=int, default=2)
    ap.add_argument("--gl", default=os.environ.get("MUJOCO_GL", "egl"))
    ap.add_argument("--include-dynamic", action="store_true", help="Also solve J/Z as multi-keyframe trajectories")
    ap.add_argument("--refine-hard", action="store_true", help="Two-stage multi-seed refinement for S/E/N/M")
    ap.add_argument("--hard-seeds", type=int, default=3, help="Number of seeds for hard-letter refinement")
    ap.add_argument("--hard-steps", type=int, default=40, help="Longer settle horizon for thumb-tuck letters")
    args = ap.parse_args()

    letters = [ch.upper() for ch in args.letters if ch.isalpha()]
    if args.include_dynamic:
        for L in ALL_LETTERS:
            if L not in letters:
                letters.append(L)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.solver == "cem":
        solver_kwargs = {
            "steps_per_eval": args.steps_per_eval,
            "iterations": args.cem_iters,
            "population": args.cem_pop,
            "seed": args.seed,
            "verbose": False,
        }
    else:
        solver_kwargs = {
            "steps_per_eval": args.steps_per_eval,
            "passes": args.fastpath_passes,
            "seed": args.seed,
            "verbose": False,
        }

    payloads = []
    for i, L in enumerate(letters):
        hard = args.refine_hard and L in HARD_LETTERS
        seeds = [args.seed + i]
        if hard:
            seeds = [args.seed + i + 17 * k for k in range(max(1, args.hard_seeds))]
        payloads.append(
            {
                "letter": L,
                "env_id": args.env_id,
                "solver": args.solver,
                "solver_kwargs": {**solver_kwargs, "seed": args.seed + i},
                "gl": args.gl,
                "refine_hard": hard,
                "two_stage": True,
                "seeds": seeds,
                "hard_steps": args.hard_steps,
            }
        )

    rows = []
    workers = max(1, min(args.workers, len(payloads)))
    if workers == 1:
        for p in payloads:
            rec = _solve_one(p)
            rows.append(rec)
            letter_dir = out_dir / rec["letter"]
            letter_dir.mkdir(parents=True, exist_ok=True)
            (letter_dir / "activation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            extra = f" keyframes={rec.get('n_keyframes')}" if rec.get("dynamic") else ""
            print(f"[{rec['letter']}] total={rec['scores']['total']:.3f} pose={rec['scores']['pose_error']:.3f} contact={rec['scores']['contact_error']:.3f} effort={rec['scores']['effort']:.4f}{extra}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_solve_one, p): p["letter"] for p in payloads}
            for fut in as_completed(futs):
                rec = fut.result()
                rows.append(rec)
                letter_dir = out_dir / rec["letter"]
                letter_dir.mkdir(parents=True, exist_ok=True)
                (letter_dir / "activation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                extra = f" keyframes={rec.get('n_keyframes')}" if rec.get("dynamic") else ""
                print(f"[{rec['letter']}] total={rec['scores']['total']:.3f} pose={rec['scores']['pose_error']:.3f} contact={rec['scores']['contact_error']:.3f} effort={rec['scores']['effort']:.4f}{extra}")

    _write_tables(out_dir, rows)
    print(f"Wrote summary tables under {out_dir}")


if __name__ == "__main__":
    main()
