#!/usr/bin/env bash
set -euo pipefail

GESTURE="${1:?usage: $0 <gesture> [extra-args...]}"
shift || true
EXTRA_ARGS=("$@")

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "${MUJOSIGN_CONDA_ENV:-}" ]]; then
  if [[ -f "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
    conda activate "${MUJOSIGN_CONDA_ENV}"
  fi
fi

PYTHON_BIN="${MUJOSIGN_PYTHON:-python}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
ulimit -n 4096 || true

RUN_ID="$(date +%Y%m%d-%H%M%S)"
BASE_DIR="$PWD/runs/$GESTURE/$RUN_ID"
CKPT_DIR="$BASE_DIR/checkpoints"

mkdir -p "$CKPT_DIR" "runs/$GESTURE"
ln -sfn "$BASE_DIR" "runs/$GESTURE/latest"

SAVE_BASE="$CKPT_DIR/checkpoint"
RESUME_ARGS=()
if [[ -f "${SAVE_BASE}.zip" ]]; then
  echo "[info] Resuming from checkpoint ${SAVE_BASE}.zip"
  RESUME_ARGS+=(--resume)
fi

echo "[launch] gesture=${GESTURE}"
echo "  BASE_DIR: $BASE_DIR"

"$PYTHON_BIN" -u scripts/train_rl_sac.py \
  --env-id myoHandPoseFixed-v0 \
  --specs "gestures/${GESTURE}.json" \
  --total-steps 20000 \
  --hold 5 \
  --max-steps 16 \
  --success 1000.0 \
  --logdir "$BASE_DIR" \
  --save   "$SAVE_BASE" \
  --eval-hold 20 \
  --eval-horizon 1 \
  --eval-interval 200 \
  --lam-effort 0.0 \
  --lam-smooth 0.0 \
  "${RESUME_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
