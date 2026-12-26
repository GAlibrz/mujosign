#!/usr/bin/env python3
"""Quick end-to-end smoke test on a couple of ASL letters."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--letters", default="AVO")
    ap.add_argument("--env-id", default="myoHandPoseFixed-v0")
    ap.add_argument("--gl", default=os.environ.get("MUJOCO_GL", "egl"))
    args = ap.parse_args()
    os.environ["MUJOCO_GL"] = args.gl

    from mujosign.runtime import make_adapter
    from mujosign.scoring import score_adapter
    from mujosign.specs import load_asl_spec
    from mujosign.solvers.cem import optimize
    from mujosign.scoring import score

    env, adapter = make_adapter(args.env_id)
    report = {}
    try:
        # Rest snapshot should expose abduction DOFs and nonzero effort after a driven pose.
        adapter.reset()
        rest = adapter.snapshot()
        assert "index_MCP_abd" in rest["angles_deg"], rest["angles_deg"].keys()
        for letter in [ch.upper() for ch in args.letters if ch.isalpha()]:
            spec = load_asl_spec(letter)
            a, _, _ = optimize(adapter, spec, score, iterations=3, population=10, steps_per_eval=20, seed=0, verbose=False)
            adapter.reset()
            for _ in range(24):
                adapter.step(a)
            br = score_adapter(adapter, spec, activations=a)
            snap = adapter.snapshot(activations=a)
            report[letter] = {
                "scores": br,
                "effort": br["effort"],
                "contact_error": br["contact_error"],
                "index_MCP_abd": snap["angles_deg"].get("index_MCP_abd"),
                "n_muscles": int(np.asarray(a).size),
            }
            print(letter, json.dumps(report[letter], indent=2))
            if letter in ("O", "F", "D"):
                assert br["contact_error"] >= 0.0
            assert br["effort"] > 0.0 or float(np.max(a)) > 0.0
            assert snap["activations"] is not None
        Path("outputs").mkdir(exist_ok=True)
        Path("outputs/smoke_asl.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("smoke ok")
    finally:
        env.close()


if __name__ == "__main__":
    main()
