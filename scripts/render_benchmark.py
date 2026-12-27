#!/usr/bin/env python3
"""Headless multi-view renderer for solved ASL poses, words, and impairment comparisons."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mujosign.render import (  # noqa: E402
    configure_headless_gl,
    render_frame,
    render_multiview,
    rollout_frames,
    save_mp4,
    save_png,
    side_by_side,
)
from mujosign.runtime import make_adapter, resolve_condition  # noqa: E402
from mujosign.word import interpolate_activations, load_activation_dir  # noqa: E402


def _settle(adapter, activations, steps: int):
    adapter.reset()
    a = np.asarray(activations, dtype=float)
    wrapper = getattr(adapter, "_impairment", None)
    if wrapper is not None:
        a = wrapper.filter_excitation(a)
    for _ in range(steps):
        adapter.step(a)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="myoHandPoseFixed-v0")
    ap.add_argument("--activations", default="outputs/asl_solve")
    ap.add_argument("--letters", default="AVO")
    ap.add_argument("--word", default="")
    ap.add_argument("--condition", default="healthy")
    ap.add_argument("--compare", default="", help="Second condition for side-by-side, e.g. ulnar_palsy")
    ap.add_argument("--out", default="outputs/renders")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--gl", default=os.environ.get("MUJOCO_GL", "egl"))
    ap.add_argument("--mp4", action="store_true")
    args = ap.parse_args()
    configure_headless_gl(args.gl)

    acts = load_activation_dir(args.activations)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    letters = [ch.upper() for ch in args.letters if ch.isalpha()]
    env, adapter = make_adapter(args.env_id, impairment=resolve_condition(args.condition))
    try:
        for letter in letters:
            if letter not in acts:
                print(f"skip {letter}: no activations")
                continue
            _settle(adapter, acts[letter], args.steps)
            frame = render_multiview(adapter, width=args.width, height=args.height)
            save_png(out_dir / f"{letter}_{args.condition}.png", frame)
            save_png(out_dir / f"{letter}_{args.condition}_top.png", render_frame(adapter, camera="hand_top", width=args.width, height=args.height))
            save_png(out_dir / f"{letter}_{args.condition}_palm.png", render_frame(adapter, camera="hand_palm", width=args.width, height=args.height))
            save_png(out_dir / f"{letter}_{args.condition}_oblique.png", render_frame(adapter, camera="hand_oblique", width=args.width, height=args.height))
            save_png(out_dir / f"{letter}_{args.condition}_radial.png", render_frame(adapter, camera="hand_side", width=args.width, height=args.height))
            if args.mp4:
                frames = rollout_frames(adapter, acts[letter], steps=args.steps, width=args.width, height=args.height)
                save_mp4(out_dir / f"{letter}_{args.condition}.mp4", frames, fps=20)
            print(f"rendered {letter}")

        if args.word:
            word = args.word.upper()
            frames = []
            adapter.reset()
            prev = None
            for L in word:
                if L not in acts:
                    continue
                target = np.asarray(acts[L], dtype=float)
                if prev is not None:
                    for a in interpolate_activations(prev, target, 12):
                        adapter.step(a)
                        frames.append(render_frame(adapter, camera="hand_palm", width=args.width, height=args.height))
                for _ in range(args.steps):
                    adapter.step(target)
                    frames.append(render_frame(adapter, camera="hand_palm", width=args.width, height=args.height))
                prev = target
            if frames:
                save_png(out_dir / f"word_{word}.png", frames[-1])
                if args.mp4:
                    save_mp4(out_dir / f"word_{word}.mp4", frames, fps=20)
    finally:
        env.close()

    if args.compare:
        env_a, ad_a = make_adapter(args.env_id, impairment=resolve_condition(args.condition))
        env_b, ad_b = make_adapter(args.env_id, impairment=resolve_condition(args.compare))
        try:
            for letter in letters:
                if letter not in acts:
                    continue
                _settle(ad_a, acts[letter], args.steps)
                _settle(ad_b, acts[letter], args.steps)
                left = render_frame(ad_a, camera="hand_palm", width=args.width, height=args.height)
                right = render_frame(ad_b, camera="hand_palm", width=args.width, height=args.height)
                save_png(out_dir / f"{letter}_{args.condition}_vs_{args.compare}.png", side_by_side(left, right))
        finally:
            env_a.close()
            env_b.close()

    print(f"wrote renders under {out_dir}")


if __name__ == "__main__":
    main()
