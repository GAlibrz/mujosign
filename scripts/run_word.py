#!/usr/bin/env python3
"""Spell an ASL word with continuous muscle co-articulation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mujosign.runtime import make_adapter  # noqa: E402
from mujosign.specs import load_asl_spec  # noqa: E402
from mujosign.word import load_activation_dir, run_word  # noqa: E402


def _quick_solve(adapter, letter: str, seed: int = 0) -> np.ndarray:
    from mujosign.scoring import score
    from mujosign.solvers.cem import optimize

    spec = load_asl_spec(letter)
    a, _, _ = optimize(adapter, spec, score, iterations=4, population=12, steps_per_eval=20, seed=seed, verbose=False)
    return np.asarray(a, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--word", default="HELLO")
    ap.add_argument("--env-id", default="myoHandPoseFixed-v0")
    ap.add_argument("--activations", default="outputs/asl_solve", help="Directory of per-letter activation.json files")
    ap.add_argument("--hold-steps", type=int, default=20)
    ap.add_argument("--transition-steps", type=int, default=14)
    ap.add_argument("--out", default="outputs/words")
    ap.add_argument("--solve-missing", action="store_true", help="CEM-solve any letter missing from --activations")
    ap.add_argument("--refine-transitions", action="store_true", default=True, help="Warm-start each letter from the live state")
    ap.add_argument("--no-refine-transitions", action="store_false", dest="refine_transitions")
    ap.add_argument("--refine-iters", type=int, default=8)
    ap.add_argument("--refine-pop", type=int, default=16)
    ap.add_argument("--release-steps", type=int, default=6)
    args = ap.parse_args()

    env, adapter = make_adapter(args.env_id)
    try:
        acts = load_activation_dir(args.activations) if Path(args.activations).exists() else {}
        word = args.word.upper()
        if args.solve_missing:
            for i, L in enumerate(word):
                if L not in acts:
                    print(f"[word] solving missing letter {L}")
                    acts[L] = _quick_solve(adapter, L, seed=i)
        result = run_word(
            adapter,
            word,
            acts,
            hold_steps=args.hold_steps,
            transition_steps=args.transition_steps,
            refine_transitions=args.refine_transitions,
            refine_iters=args.refine_iters,
            refine_pop=args.refine_pop,
            release_steps=args.release_steps,
        )
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{word}.json"
        # Drop bulky timeline angles from the default dump? Keep summary + compact timeline scores.
        compact = {
            "summary": result["summary"],
            "timeline": [
                {"letter": t["letter"], "phase": t["phase"], "total": t["score"]["total"], "effort": t["effort"]}
                for t in result["timeline"]
            ],
        }
        path.write_text(json.dumps(compact, indent=2), encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))
        print(f"wrote {path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
