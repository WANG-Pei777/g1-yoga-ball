#!/bin/bash
# Usage: scripts/after_train.sh <train_job_id> <run_name> [extra evaluate args...]
# For a fresh (non-resumed) job launched by train.sbatch. No training or inference here.
set -euo pipefail
JOB=${1:?training job id}
RUN=${2:?run name}
shift 2
cd "$(dirname "$0")/.."
fail() { echo "after_train: $*" >&2; exit 1; }
[[ $JOB =~ ^[0-9]+$ && $RUN =~ ^[A-Za-z0-9_-]+$ ]] || fail "invalid job id or run name"
# A missing queue entry alone is not evidence of successful completion. Allow sacct lag.
for ((attempt=0; ; attempt++)); do
  accounting=$(sacct -X -n -P -j "$JOB" --format=JobIDRaw,State,ExitCode)
  status=$(awk -F'|' -v id="$JOB" '$1 == id {print $2 "|" $3}' <<< "$accounting")
  case "$status" in
    'COMPLETED|0:0') break ;;
    PENDING\|*|RUNNING\|*|CONFIGURING\|*|COMPLETING\|*|SUSPENDED\|*) attempt=0 ;;
    '') (( attempt < 10 )) || fail "no accounting record for $JOB" ;;
    *) fail "training job $JOB ended with $status" ;;
  esac
  sleep 30
done

log="jobs/job$JOB.out"
[[ -s "$log" ]] && grep -q '^done ' "$log" || fail "missing completion marker in $log"
task=$(awk -v job="$JOB," -v run="$RUN" '$3=="job" && $4==job && $(NF-1)=="run" && $NF==run {
  sub(/,$/, "", $(NF-2)); print $(NF-2)
}' "$log")
case "$task" in
  G1-YogaBall-Stand|G1-YogaBall-Walk) export YB_TASK="$task" ;;
  *) fail "cannot match task, run name and job id in $log" ;;
esac
run_dir=$(sed -n 's/^\[INFO\] Logging experiment in directory: //p' "$log")
[[ -d $run_dir && $run_dir == */*_"$RUN" ]] || fail "ambiguous or missing run directory in $log"
# mjlab rewrites <run_dir>/<basename>.onnx on every save, even when older .pt files remain.
# Verify the final zero-based save and fail closed if the exporter reported an error.
iters=$(awk '$1=="max_iterations:" {print $2}' "$run_dir/params/agent.yaml")
[[ $iters =~ ^[1-9][0-9]*$ ]] || fail "missing max_iterations in agent.yaml"
pt="$run_dir/model_$((iters-1)).pt"
onnx="$run_dir/${run_dir##*/}.onnx"
[[ -s $pt && -s $onnx && ! $pt -nt $onnx ]] || fail "missing final checkpoint or stale ONNX"
if grep -Eq 'ONNX export failed|Loading model checkpoint from:' "$log"; then
  fail "export error or resumed run requires manual checkpoint verification"
fi
policy="checkpoints/$RUN.onnx"
mkdir -p checkpoints
stage=$(mktemp -d checkpoints/.handoff.XXXXXXXX)
trap 'rm -f "$stage/policy" "$stage/source"; rmdir "$stage"' EXIT
[[ ! -e $policy && ! -e $policy.source ]] || fail "choose a new run name (existing checkpoint)"
cp "$onnx" "$stage/policy"
{
  printf 'job=%s\ntask=%s\nlog=%s\nrun_dir=%s\niterations=%s\n' "$JOB" "$task" "$log" "$run_dir" "$iters"
  sha256sum "$pt" "$onnx"
} > "$stage/source"
ln "$stage/policy" "$policy"
ln "$stage/source" "$policy.source"
sbatch --parsable scripts/sim2sim.sbatch "$policy" "$RUN" "$@"
sbatch --parsable scripts/parity.sbatch "$policy" "$RUN" "$run_dir"
