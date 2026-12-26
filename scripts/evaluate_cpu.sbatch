#!/bin/bash
#SBATCH --job-name=yb_eval
#SBATCH --output=jobs/job%j.out
#SBATCH --error=jobs/job%j.err
#SBATCH --partition=cpu
#SBATCH --qos=high
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=12G
# CPU-only batch evaluation in native MuJoCo (no video). Assumes the scene is already exported.
# Usage: sbatch scripts/evaluate_cpu.sbatch <policy.onnx> <tag> [evaluate args...]
set -uo pipefail
POLICY=${1:?policy onnx}
TAG=${2:?tag}
shift 2
echo "node $(hostname), job ${SLURM_JOB_ID}, start $(date), policy ${POLICY}"
cd "${SLURM_SUBMIT_DIR}" || exit 1
source scripts/env.sh
uv run --extra train python -m sim2sim.evaluate --policy "${POLICY}" --out "results/${TAG}.json" \
  --workers "${SLURM_CPUS_PER_TASK}" "$@" || exit 1
echo "done $(date)"
