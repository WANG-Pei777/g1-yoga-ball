#!/bin/bash
#SBATCH --job-name=yb_setup
#SBATCH --output=jobs/job%j.out
#SBATCH --error=jobs/job%j.err
#SBATCH --partition=cpu
#SBATCH --qos=high
#SBATCH --time=0:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
# Create the uv environment and run the CPU smoke test.
set -uo pipefail
echo "node $(hostname), job ${SLURM_JOB_ID}, start $(date)"
cd "${SLURM_SUBMIT_DIR}" || exit 1
source scripts/env.sh
bash scripts/setup_train.sh || exit 1
.venv-train/bin/python scripts/smoke_test.py --device cpu --num-envs 64 || exit 1
echo "done $(date)"
