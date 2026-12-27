# Mujosign

Mujosign is a muscle-driven ASL fingerspelling and clinical impairment benchmark on Meta's [MyoSuite](https://github.com/facebookresearch/myosuite) `myoHand` (`myoHandPoseFixed-v0`). Gesture targets are JSON specs; solvers search for physiologically plausible 39-muscle activation vectors; a biomechanical scoring engine measures pose, abduction, contact, orientation, and effort.

## Overview

- **Gesture specs** – Legacy poses live in `gestures/`. Anatomically grounded ASL letters live in `gestures/asl/` (`A`–`Z`, with dynamic trajectories for `J` and `Z`).
- **Simulation adapter** – `src/mujosign/sim_adapter.py` wraps MyoSuite 2/3 and exposes joint angles (including finger abduction), fingertip/palm frames, activations, and contacts.
- **Scoring** – `src/mujosign/scoring.py` scores joint-angle error (including spread and wrist), fingertip/palm contact and distance, relative finger relations (crossed `R`, thumb-over/under), and mean-squared muscle effort.
- **Solvers** – Coordinate descent (`fastpath`) and cross-entropy (`cem`). `scripts/solve_asl.py` solves letters in parallel.
- **Word co-articulation** – `scripts/run_word.py` interpolates solved letters under muscle dynamics, warm-starts each later letter from the live MuJoCo state, and logs accuracy, transition time, effort, and smoothness. `J`/`Z` play multi-keyframe trajectories.
- **Clinical impairment** – `scripts/impair_benchmark.py` applies sarcopenia, ulnar/median/radial palsy masks, and fatigue/activation caps, warm-starts re-optimization from the healthy policy, and writes failure/strain/recovery heatmaps.
- **Headless rendering** – `scripts/render_benchmark.py` writes palm-front, 3/4 oblique, and radial-side PNG/MP4 using MuJoCo EGL/OSMesa.
- **RL training loop** – `scripts/train_rl_sac.py` trains SAC in `PoseActivationEnv`.

## Requirements

- Python 3.10+
- MuJoCo 3.x and MyoSuite 2.x or 3.x
- Headless GL: `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
export MUJOCO_GL=egl
```

Inspect model names once if discovery files are missing:

```bash
python scripts/inspect_names.py --env-id myoHandPoseFixed-v0
```

## Tests

```bash
pytest
```

Unit tests cover spec loading, schema validation, abduction/contact/relation/effort scoring, and nerve masks. Simulation smoke tests run when MyoSuite is installed.

## ASL benchmark (RunPod / multi-core)

Solve the 24 static letters in parallel:

```bash
python scripts/solve_asl.py \
  --letters ABCDEFGHIKLMNOPQRSTUVWXY \
  --solver cem \
  --workers "$(nproc)" \
  --refine-hard \
  --include-dynamic \
  --out outputs/asl_solve
```

Spell words with co-articulation:

```bash
python scripts/run_word.py --word HELLO --activations outputs/asl_solve --solve-missing
python scripts/run_word.py --word SIGN  --activations outputs/asl_solve --solve-missing
```

Clinical impairment stress-test:

```bash
python scripts/impair_benchmark.py \
  --activations outputs/asl_solve \
  --conditions healthy,sarcopenia,ulnar_palsy,median_palsy,radial_palsy,fatigue_cap \
  --reopt \
  --reopt-iters 25 \
  --reopt-pop 40 \
  --out outputs/impairment
```

Headless multi-view renders:

```bash
python scripts/render_benchmark.py \
  --activations outputs/asl_solve \
  --letters AVO \
  --word HELLO \
  --compare ulnar_palsy \
  --mp4 \
  --out outputs/renders
```

Quick simulation smoke test:

```bash
python scripts/smoke_asl.py --letters AVO
```

## Legacy quickstart

1. **Run a fast static search**
   ```bash
   python scripts/run_single.py --env-id myoHandPoseFixed-v0 \
     --spec gestures/thumbs_up.json \
     --opt fastpath \
     --opt-config configs/solver.fastpath.yaml
   ```

2. **Train with SAC**
   ```bash
   python scripts/train_rl_sac.py \
     --env-id myoHandPoseFixed-v0 \
     --specs gestures/v_sign.json \
     --total-steps 300000 \
     --logdir runs/v_sign/$(date +%Y%m%d-%H%M%S) \
     --save checkpoints/v_sign/latest
   ```

3. **Render a saved run**
   ```bash
   python scripts/render_pose.py --env-id myoHandPoseFixed-v0 \
     --run-dir library/v_sign/latest \
     --out reports/v_sign.png
   ```

## Gesture Creation with LLMs

Requires `OPENAI_API_KEY`:

```bash
export OPENAI_API_KEY=sk-...
scripts/gesture_and_train.sh ok_sign_2 \
  "Index and thumb form a ring, other fingers relaxed, neutral wrist." \
  --total-steps 60000 --hold 10 --max-steps 16
```

## Artefact Library

Each optimisation or RL evaluation writes a self-contained directory under `library/<gesture>/runs/<hash>/` with activations, scores, pose summary, spec, and provenance.

Solve/impairment/render CLIs write under `outputs/` by default (gitignored).

## Repository Layout

```
mujosign/
├─ gestures/                 # JSON gesture specs
│  └─ asl/                   # ASL fingerspelling letters A–Z
├─ library/                  # Generated artefacts (per gesture/run)
├─ outputs/                  # Solve, word, impairment, render products
├─ scripts/                  # Training, solve, impairment, render, validation
├─ src/mujosign/
│  ├─ artifacts.py
│  ├─ impairment.py
│  ├─ render.py
│  ├─ scoring.py
│  ├─ sim_adapter.py
│  ├─ word.py
│  ├─ rl/pose_env.py
│  ├─ solvers/
│  └─ utils/joint_names.py
├─ tests/
├─ schemas/gesture_spec.schema.json
└─ README.md
```

See `docs/` for design notes (`SPEC_GESTURE_JSON.md`, `SPEC_SCORING.md`, `ARCHITECTURE.md`).
