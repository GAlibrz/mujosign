#!/usr/bin/env python3
"""Solve ASL letters in parallel and write activations, scores, and tables."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mujosign.specs import ALL_LETTERS, STATIC_LETTERS, load_asl_spec  # noqa: E402


def _solve_one(payload: dict) -> dict:
    os.environ.setdefault("MUJOCO_GL", payload.get("gl", "egl"))
    from mujosign.runtime import make_adapter
    from mujosign.scoring import score_adapter
    from mujosign.solvers import get_solver

    letter = payload["letter"]
    spec = load_asl_spec(letter)
    env, adapter = make_adapter(payload["env_id"])
    try:
        solver = get_solver(payload["solver"])
        kwargs = dict(payload["solver_kwargs"])
        best_a, breakdown, angles = solver(adapter=adapter, spec=spec, scoring_fn=__import__("mujosign.scoring", fromlist=["score"]).score, **kwargs)
        adapter.reset()
        steps = int(kwargs.get("steps_per_eval", 30))
        for _ in range(steps):
            adapter.step(best_a)
        breakdown = score_adapter(adapter, spec, activations=best_a)
        angles = adapter.get_joint_angles_deg()
        snap = adapter.snapshot(activations=best_a)
        out = {
            "letter": letter,
            "gesture": spec["gesture"],
            "activations": np.asarray(best_a, dtype=float).tolist(),
            "scores": breakdown,
            "angles_deg": angles,
            "tips_m": {k: np.asarray(v).tolist() for k, v in snap["tips_m"].items()},
            "solver": payload["solver"],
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
    ap.add_argument("--include-dynamic", action="store_true", help="Also solve J/Z using their rest keyframe spec")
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

    payloads = [
        {
            "letter": L,
            "env_id": args.env_id,
            "solver": args.solver,
            "solver_kwargs": {**solver_kwargs, "seed": args.seed + i},
            "gl": args.gl,
        }
        for i, L in enumerate(letters)
    ]

    rows = []
    workers = max(1, min(args.workers, len(payloads)))
    if workers == 1:
        for p in payloads:
            rec = _solve_one(p)
            rows.append(rec)
            letter_dir = out_dir / rec["letter"]
            letter_dir.mkdir(parents=True, exist_ok=True)
            (letter_dir / "activation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(f"[{rec['letter']}] total={rec['scores']['total']:.3f} pose={rec['scores']['pose_error']:.3f} contact={rec['scores']['contact_error']:.3f} effort={rec['scores']['effort']:.4f}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_solve_one, p): p["letter"] for p in payloads}
            for fut in as_completed(futs):
                rec = fut.result()
                rows.append(rec)
                letter_dir = out_dir / rec["letter"]
                letter_dir.mkdir(parents=True, exist_ok=True)
                (letter_dir / "activation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                print(f"[{rec['letter']}] total={rec['scores']['total']:.3f} pose={rec['scores']['pose_error']:.3f} contact={rec['scores']['contact_error']:.3f} effort={rec['scores']['effort']:.4f}")

    _write_tables(out_dir, rows)
    print(f"Wrote summary tables under {out_dir}")


if __name__ == "__main__":
    main()
