#!/usr/bin/env python3
"""Clinical impairment stress-test: evaluate healthy ASL policies and re-optimize."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mujosign.impairment import PRESET_CONDITIONS  # noqa: E402
from mujosign.runtime import make_adapter, resolve_condition  # noqa: E402
from mujosign.scoring import score_adapter  # noqa: E402
from mujosign.specs import STATIC_LETTERS, load_asl_spec  # noqa: E402
from mujosign.word import load_activation_dir  # noqa: E402


def _eval_letter(adapter, letter: str, activations: np.ndarray, steps: int) -> dict:
    spec = load_asl_spec(letter)
    adapter.reset()
    a = np.asarray(activations, dtype=float)
    wrapper = getattr(adapter, "_impairment", None)
    if wrapper is not None:
        a = wrapper.filter_excitation(a)
    for _ in range(steps):
        adapter.step(a)
    breakdown = score_adapter(adapter, spec, activations=a)
    return breakdown


def _reopt(adapter, letter: str, seed: int, steps: int) -> tuple[np.ndarray, dict]:
    from mujosign.scoring import score
    from mujosign.solvers.cem import optimize

    spec = load_asl_spec(letter)
    a, _, _ = optimize(adapter, spec, score, iterations=5, population=12, steps_per_eval=steps, seed=seed, verbose=False)
    wrapper = getattr(adapter, "_impairment", None)
    if wrapper is not None:
        a = wrapper.filter_excitation(a)
    adapter.reset()
    for _ in range(steps):
        adapter.step(a)
    return np.asarray(a, dtype=float), score_adapter(adapter, spec, activations=a)


def _heatmap(path: Path, matrix: np.ndarray, rows: list, cols: list, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 3, 0.35 * len(rows) + 2))
    im = ax.imshow(matrix, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="myoHandPoseFixed-v0")
    ap.add_argument("--activations", default="outputs/asl_solve")
    ap.add_argument("--letters", default="".join(STATIC_LETTERS))
    ap.add_argument("--conditions", default="healthy,sarcopenia,ulnar_palsy,median_palsy,radial_palsy,fatigue_cap")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--reopt", action="store_true", help="Also re-optimize a low-strain variant per impaired condition")
    ap.add_argument("--out", default="outputs/impairment")
    ap.add_argument("--gl", default=os.environ.get("MUJOCO_GL", "egl"))
    args = ap.parse_args()
    os.environ["MUJOCO_GL"] = args.gl

    letters = [ch.upper() for ch in args.letters if ch.isalpha()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    acts = load_activation_dir(args.activations)
    missing = [L for L in letters if L not in acts]
    if missing:
        raise SystemExit(f"Missing solved activations for {missing}. Run scripts/solve_asl.py first.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {"letters": letters, "conditions": conditions, "eval": {}, "reopt": {}}
    fail_mat = np.zeros((len(letters), len(conditions)), dtype=float)
    strain_mat = np.zeros_like(fail_mat)

    for ci, cname in enumerate(conditions):
        cfg = resolve_condition(cname)
        env, adapter = make_adapter(args.env_id, impairment=cfg)
        try:
            results["eval"][cname] = {}
            results["reopt"][cname] = {}
            for li, letter in enumerate(letters):
                br = _eval_letter(adapter, letter, acts[letter], args.steps)
                results["eval"][cname][letter] = br
                fail_mat[li, ci] = float(br["total"])
                strain_mat[li, ci] = float(br["effort"])
                print(f"[{cname} {letter}] total={br['total']:.3f} effort={br['effort']:.4f}")
                if args.reopt and cname != "healthy":
                    a2, br2 = _reopt(adapter, letter, seed=li + 17, steps=args.steps)
                    results["reopt"][cname][letter] = {"activations": a2.tolist(), "scores": br2}
        finally:
            env.close()

    (out_dir / "impairment.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    with (out_dir / "failure.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["letter", *conditions])
        for i, letter in enumerate(letters):
            w.writerow([letter, *[f"{fail_mat[i, j]:.4f}" for j in range(len(conditions))]])
    with (out_dir / "strain.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["letter", *conditions])
        for i, letter in enumerate(letters):
            w.writerow([letter, *[f"{strain_mat[i, j]:.4f}" for j in range(len(conditions))]])

    _heatmap(out_dir / "failure_heatmap.png", fail_mat, letters, conditions, "ASL failure (total score)")
    _heatmap(out_dir / "strain_heatmap.png", strain_mat, letters, conditions, "ASL muscle effort")
    print(f"wrote impairment artefacts under {out_dir}")


if __name__ == "__main__":
    main()
