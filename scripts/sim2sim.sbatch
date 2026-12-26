#!/bin/bash
#SBATCH --job-name=yb_s2s
#SBATCH --output=jobs/job%j.out
#SBATCH --error=jobs/job%j.err
#SBATCH --partition=gpu
#SBATCH --qos=high
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --exclude=liver
# Native-MuJoCo sim2sim: batch evaluation + uncut demo video (GPU only used for EGL rendering).
# Usage: sbatch scripts/sim2sim.sbatch <policy.onnx> <tag> [evaluate args...]
set -uo pipefail
POLICY=${1:?policy onnx}
TAG=${2:?tag}
shift 2
echo "node $(hostname), job ${SLURM_JOB_ID}, start $(date), policy ${POLICY}"
cd "${SLURM_SUBMIT_DIR}" || exit 1
source scripts/env.sh
# The exported scene is committed; re-export (scripts/export_scene.py) only after changing the task.
[ -f assets/scene_train/scene.xml ] || uv run --extra train python scripts/export_scene.py || exit 1
bash scripts/fetch_menagerie.sh || exit 1
uv run --extra train python -m sim2sim.evaluate --policy "${POLICY}" --out "results/${TAG}.json" \
  --workers "${SLURM_CPUS_PER_TASK}" "$@" || exit 1
uv run --extra train python -m sim2sim.record --policy "${POLICY}" --out "media/${TAG}_uncut.mp4" \
  --duration 60 --push 15:100:0 --push 25:100:90 --push 35:150:180 --push 45:150:270 || exit 1
echo "done $(date)"
