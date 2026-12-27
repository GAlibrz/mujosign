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

from mujosign.dynamic import static_activation  # noqa: E402
from mujosign.impairment import PRESET_CONDITIONS, adaptation_recovery  # noqa: E402
from mujosign.runtime import make_adapter, resolve_condition  # noqa: E402
from mujosign.scoring import score, score_adapter  # noqa: E402
from mujosign.solvers.cem import optimize  # noqa: E402
from mujosign.specs import STATIC_LETTERS, load_asl_spec  # noqa: E402
from mujosign.word import load_activation_dir  # noqa: E402


def _filter(adapter, activations: np.ndarray) -> np.ndarray:
    a = np.asarray(activations, dtype=float)
    wrapper = getattr(adapter, "_impairment", None)
    if wrapper is not None:
        a = wrapper.filter_excitation(a)
    return np.asarray(a, dtype=float)


def _eval_letter(adapter, letter: str, activations: np.ndarray, steps: int) -> dict:
    spec = load_asl_spec(letter)
    adapter.reset()
    a = _filter(adapter, activations)
    for _ in range(steps):
        adapter.step(a)
    breakdown = score_adapter(adapter, spec, activations=a)
    return breakdown


def _reopt(adapter, letter: str, healthy: np.ndarray, seed: int, steps: int, iterations: int, population: int) -> tuple[np.ndarray, dict, dict]:
    spec = load_asl_spec(letter)
    warm = _filter(adapter, healthy)
    wrapper = getattr(adapter, "_impairment", None)

    def _filt(a):
        return wrapper.filter_excitation(a) if wrapper is not None else np.clip(a, 0.0, 1.0)

    replay_br = _eval_letter(adapter, letter, warm, steps)
    a2, _, _ = optimize(
        adapter,
        spec,
        score,
        iterations=iterations,
        population=population,
        steps_per_eval=steps,
        seed=seed,
        verbose=False,
        init_mean=warm,
        init_candidates=[warm, healthy],
        excitation_filter=_filt if wrapper is not None else None,
        init_std=0.16,
    )
    a2 = _filter(adapter, a2)
    adapted_br = _eval_letter(adapter, letter, a2, steps)
    # Monotone non-regression: never keep a worse adapted policy.
    if adapted_br["total"] <= replay_br["total"]:
        chosen_a, chosen_br, source = a2, adapted_br, "reoptimized"
    else:
        chosen_a, chosen_br, source = warm, replay_br, "replay"
    meta = {
        "replay_scores": replay_br,
        "reopt_scores": adapted_br,
        "scores": chosen_br,
        "source": source,
        "adaptation_recovery": adaptation_recovery(float(replay_br["total"]), float(chosen_br["total"])),
        "improved": bool(chosen_br["total"] < replay_br["total"] - 1e-9),
    }
    return np.asarray(chosen_a, dtype=float), chosen_br, meta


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
    ap.add_argument("--reopt-iters", type=int, default=25)
    ap.add_argument("--reopt-pop", type=int, default=40)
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

    results = {"letters": letters, "conditions": conditions, "eval": {}, "reopt": {}, "recovery": {}}
    fail_mat = np.zeros((len(letters), len(conditions)), dtype=float)
    strain_mat = np.zeros_like(fail_mat)
    recover_mat = np.zeros_like(fail_mat)

    for ci, cname in enumerate(conditions):
        cfg = resolve_condition(cname)
        env, adapter = make_adapter(args.env_id, impairment=cfg)
        try:
            results["eval"][cname] = {}
            results["reopt"][cname] = {}
            results["recovery"][cname] = {}
            for li, letter in enumerate(letters):
                healthy_a = static_activation(acts[letter])
                br = _eval_letter(adapter, letter, healthy_a, args.steps)
                results["eval"][cname][letter] = br
                fail_mat[li, ci] = float(br["total"])
                strain_mat[li, ci] = float(br["effort"])
                print(f"[{cname} {letter}] total={br['total']:.3f} effort={br['effort']:.4f}")
                if args.reopt and cname != "healthy":
                    a2, br2, meta = _reopt(
                        adapter,
                        letter,
                        healthy_a,
                        seed=li + 17,
                        steps=args.steps,
                        iterations=args.reopt_iters,
                        population=args.reopt_pop,
                    )
                    recov = float(meta["adaptation_recovery"])
                    recover_mat[li, ci] = 100.0 * recov
                    results["reopt"][cname][letter] = {
                        "activations": a2.tolist(),
                        "scores": br2,
                        **meta,
                    }
                    results["recovery"][cname][letter] = recov
                    print(
                        f"  reopt {letter}: replay={meta['replay_scores']['total']:.3f} "
                        f"adapted={br2['total']:.3f} recovery={100.0 * recov:.1f}% source={meta['source']}"
                    )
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
    with (out_dir / "adaptation_recovery.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["letter", *conditions])
        for i, letter in enumerate(letters):
            w.writerow([letter, *[f"{recover_mat[i, j]:.4f}" for j in range(len(conditions))]])

    _heatmap(out_dir / "failure_heatmap.png", fail_mat, letters, conditions, "ASL failure (total score)")
    _heatmap(out_dir / "strain_heatmap.png", strain_mat, letters, conditions, "ASL muscle effort")
    _heatmap(out_dir / "adaptation_recovery_heatmap.png", recover_mat, letters, conditions, "Adaptation recovery %")
    print(f"wrote impairment artefacts under {out_dir}")


if __name__ == "__main__":
    main()
