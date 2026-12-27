#!/bin/bash
#SBATCH --job-name=yb_train
#SBATCH --output=jobs/job%j.out
#SBATCH --error=jobs/job%j.err
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=liver
# Train a yoga-ball policy. Usage:
#   sbatch scripts/train.sbatch <task-id> <run-name> [extra train args...]
set -euo pipefail
TASK=${1:?task id}
RUN=${2:?run name}
shift 2
echo "node $(hostname), job ${SLURM_JOB_ID}, start $(date), task ${TASK}, run ${RUN}"
nvidia-smi --query-gpu=name --format=csv,noheader
cd "${SLURM_SUBMIT_DIR}" || exit 1
source scripts/env.sh
export PYTHONUNBUFFERED=1
echo "training source $(git describe --always --dirty --exclude='*')"
sha256sum assets/scene_train/scene.xml uv.lock
# Sanity check on the real GPU environment before spending an hour on it.
uv run --locked --extra train python scripts/smoke_test.py --device cuda:0 --task "${TASK}" --num-envs 64 || exit 1
uv run --locked --extra train python -m mjlab.scripts.train "${TASK}" \
  --env.scene.num-envs 4096 \
  --agent.run-name "${RUN}" \
  "$@" || exit 1
echo "done $(date)"
