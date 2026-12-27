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
set -euo pipefail
POLICY=${1:?policy onnx}
TAG=${2:?tag}
RUN_DIR=${3:?training run dir}
cd "${SLURM_SUBMIT_DIR}"
source scripts/env.sh
[[ $TAG =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid tag" >&2; exit 1; }
[[ -s assets/scene_train/scene.xml ]] || { echo "missing exported scene" >&2; exit 1; }
mkdir -p results
parity="results/parity_${TAG}.json"
curve="results/curve_${TAG}.json"
[[ ! -e $parity && ! -e $curve ]] || { echo "parity or curve already exists" >&2; exit 1; }
stage=$(mktemp -d results/.parity.XXXXXXXX)
trap 'rm -f "$stage/parity.json" "$stage/curve.json"; rmdir "$stage"' EXIT
# Even walk policies are tested with zero command on this scene, not evaluated for tracking.
device=${PARITY_DEVICE:-cuda:0}
echo "Parity: G1-YogaBall-Stand, zero command, matched capsule contacts, requested device $device"
uv run --locked --extra train python -m pytest -q tests/test_train_env.py tests/test_scene.py
uv run --locked --extra train python scripts/parity_check.py --policy "$POLICY" --steps 500 \
  --device "$device" --condition matched --out "$stage/parity.json"
uv run --locked --extra train python scripts/export_training_curve.py "$RUN_DIR" "$stage/curve.json"
uv run --locked --extra train python - "$stage" "$device" "$POLICY" <<'CHECK'
import hashlib
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
result = json.loads((stage / "parity.json").read_text())
curve = json.loads((stage / "curve.json").read_text())
if result["control_steps"] != 500 or result["training_device"] != sys.argv[2]:
    raise SystemExit("Incomplete parity run or unexpected device")
if result["policy_sha256"] != hashlib.sha256(Path(sys.argv[3]).read_bytes()).hexdigest():
    raise SystemExit("Policy changed during parity run")
if not curve["curves"].get("episode_length") or not curve["curves"].get("reward"):
    raise SystemExit("Missing TensorBoard curves")
CHECK
ln "$stage/curve.json" "$curve"
ln "$stage/parity.json" "$parity"
echo "done $(date)"
