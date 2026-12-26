#!/bin/bash
#SBATCH --job-name=yb_parity
#SBATCH --output=jobs/job%j.out
#SBATCH --error=jobs/job%j.err
#SBATCH --partition=gpu
#SBATCH --qos=high
#SBATCH --time=0:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --gres=gpu:1
#SBATCH --exclude=liver
# Step-by-step comparison of the training simulator and native MuJoCo, plus training curves.
# Usage: sbatch scripts/parity.sbatch <policy.onnx> <tag> <run_dir>
set -uo pipefail
POLICY=${1:?policy onnx}
TAG=${2:?tag}
RUN_DIR=${3:?training run dir}
cd "${SLURM_SUBMIT_DIR}" || exit 1
source scripts/env.sh
[ -f assets/scene_train/scene.xml ] || uv run --extra train python scripts/export_scene.py || exit 1
uv run --extra train python scripts/parity_check.py --policy "${POLICY}" --steps 500 --out "results/parity_${TAG}.json" 2>&1 | grep -v "INFO" | tail -40
uv run --extra train python scripts/export_training_curve.py "${RUN_DIR}" "results/curve_${TAG}.json" || exit 1
uv run --extra train pytest -q || exit 1
echo "done $(date)"
