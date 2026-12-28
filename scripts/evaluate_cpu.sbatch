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
set -euo pipefail
POLICY=${1:?policy onnx}
TAG=${2:?tag}
shift 2
cd "${SLURM_SUBMIT_DIR}"
source scripts/env.sh
[[ $TAG =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid tag" >&2; exit 1; }
[[ -s assets/scene_train/scene.xml ]] || { echo "missing exported scene" >&2; exit 1; }
# after_train.sh exports the task. Manual jobs may specify it or use a walk_* name.
if [[ -z ${YB_TASK:-} ]]; then
  YB_TASK=G1-YogaBall-Stand
  if [[ $TAG == walk* || ${POLICY##*/} == walk* || " $* " == *" --num-walk 100 "* || " $* " == *" --num-walk=100 "* ]]; then
    YB_TASK=G1-YogaBall-Walk
  fi
fi
case "$YB_TASK" in
  G1-YogaBall-Stand) task=stand; walk=0 ;;
  G1-YogaBall-Walk) task=walk; walk=100 ;;
  *) echo "unknown YB_TASK: $YB_TASK" >&2; exit 1 ;;
esac
echo "node $(hostname), job ${SLURM_JOB_ID}, start $(date), policy $POLICY, task $task"
mkdir -p results
dest="results/$TAG.json"
[[ ! -e $dest ]] || { echo "refusing to overwrite $dest" >&2; exit 1; }
bash scripts/fetch_menagerie.sh
stage=$(mktemp -d results/.eval.XXXXXXXX)
trap 'rm -f "$stage/episodes.json"; rmdir "$stage"' EXIT
uv run --locked --extra train python -m sim2sim.evaluate "$@" --policy "$POLICY" \
  --out "$stage/episodes.json" --workers "${SLURM_CPUS_PER_TASK}" --num-walk "$walk" --require-complete
uv run --locked --extra train python scripts/verify_eval.py \
  --results "$stage/episodes.json" --policy "$POLICY" --task "$task" --require-current
ln "$stage/episodes.json" "$dest"
echo "evaluation verified $dest"
