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
set -euo pipefail
# Share exactly the same strict, staged evaluation as the CPU-only job. The sourced
# script sets POLICY, TAG and task from the given arguments and the training task.
source "${SLURM_SUBMIT_DIR}/scripts/evaluate_cpu.sbatch" "$@"
if [[ $task == walk ]]; then
  demo=(--seed 1 --command-at 8:0.2:0:0 --command-at 20:0:0.2:0 --command-at 32:-0.2:0:0
        --command-at 44:0:-0.2:0 --command-at 54:0:0:0)
else
  demo=(--seed 0 --push 12:100:0 --push 22:100:90 --push 32:100:180
        --push 42:100:270 --push 52:100:45)
fi
bash scripts/record.sbatch "$POLICY" "${TAG}_uncut" --duration 60 "${demo[@]}"
echo "done $(date)"
