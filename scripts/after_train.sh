#!/bin/bash
# Wait (on the login node, sleep only) for a training job, then submit its evaluation and parity jobs.
# Usage: scripts/after_train.sh <train_job_id> <run_name> [extra evaluate args...]
JOB=${1:?training job id}
RUN=${2:?run name}
shift 2
cd "$(dirname "$0")/.." || exit 1
while squeue -h -j "${JOB}" 2>/dev/null | grep -q .; do sleep 30; done
RUN_DIR=$(ls -d logs/rsl_rl/g1_yoga_ball/*_"${RUN}" | tail -1)
ONNX=$(ls -t "${RUN_DIR}"/*.onnx | head -1)
[ -f "${ONNX}" ] || { echo "no onnx in ${RUN_DIR}"; exit 1; }
cp "${ONNX}" "checkpoints/${RUN}.onnx"
sbatch --parsable --time=0:40:00 scripts/sim2sim.sbatch "checkpoints/${RUN}.onnx" "${RUN}" "$@"
sbatch --parsable --time=0:20:00 scripts/parity.sbatch "checkpoints/${RUN}.onnx" "${RUN}" "${RUN_DIR}"
