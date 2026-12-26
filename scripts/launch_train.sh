#!/usr/bin/env bash
set -euo pipefail

# -------- args --------
GESTURE="${1:?usage: $0 <gesture> [extra-args...]}"
shift || true
EXTRA_ARGS=("$@")

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Optional conda env: set MUJOSIGN_CONDA_ENV to a name or prefix.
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
LOG_DIR="$BASE_DIR/logs"

for d in "$BASE_DIR" "$CKPT_DIR" "$LOG_DIR"; do
  if [[ -e "$d" ]]; then
    echo "Refusing to overwrite existing path: $d" >&2
    exit 1
  fi
done

mkdir -p "$CKPT_DIR" "$LOG_DIR" "runs/$GESTURE"
ln -sfn "$BASE_DIR" "runs/$GESTURE/latest"

SAVE_BASE="$CKPT_DIR/checkpoint"
RESUME_ARGS=()
if [[ -f "${SAVE_BASE}.zip" ]]; then
  echo "[info] Found existing checkpoint: ${SAVE_BASE}.zip — will resume."
  RESUME_ARGS+=(--resume)
fi

echo "[launch] gesture=${GESTURE}"
echo "  BASE_DIR:    $BASE_DIR"
echo "  CKPT_DIR:    $CKPT_DIR"
echo "  LOG_DIR:     $LOG_DIR"

PYTHONUNBUFFERED=1 nohup "$PYTHON_BIN" -u scripts/train_rl_sac.py \
  --env-id myoHandPoseFixed-v0 \
  --specs "gestures/${GESTURE}.json" \
  --total-steps 1500000 \
  --hold 19 \
  --max-steps 48 \
  --success 1000.0 \
  --logdir "$BASE_DIR" \
  --save   "$SAVE_BASE" \
  --eval-hold 19 \
  --eval-horizon 1 \
  --eval-interval 1000 \
  "${RESUME_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  1>"$LOG_DIR/train.stdout.log" \
  2>"$LOG_DIR/train.stderr.log" &

PID=$!
echo "Started PID=$PID"
echo "  tail -f $LOG_DIR/train.stdout.log"
