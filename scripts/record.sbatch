#!/bin/bash
#SBATCH --job-name=yb_rec
#SBATCH --output=jobs/job%j.out
#SBATCH --error=jobs/job%j.err
#SBATCH --partition=gpu
#SBATCH --qos=high
#SBATCH --time=0:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
# Record one uncut MuJoCo episode and a small copy for embedding in the report.
# Usage: sbatch scripts/record.sbatch <policy.onnx> <name> [sim2sim.record args...]
set -euo pipefail
POLICY=${1:?policy onnx}
NAME=${2:?output name}
shift 2
[[ $NAME =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid video name" >&2; exit 1; }
cd "${SLURM_SUBMIT_DIR}"
source scripts/env.sh
mkdir -p media
full="media/$NAME.mp4"
small="media/${NAME}_small.mp4"
[[ ! -e $full && ! -e $small ]] || { echo "video already exists" >&2; exit 1; }
stage=$(mktemp -d media/.video.XXXXXXXX)
trap 'rm -f "$stage/full.mp4" "$stage/small.mp4"; rmdir "$stage"' EXIT
uv run --locked --extra train python -m sim2sim.record "$@" \
  --policy "$POLICY" --out "$stage/full.mp4" --require-full-duration
FFMPEG=$(uv run --locked --extra train python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
"$FFMPEG" -nostdin -n -xerror -loglevel error -i "$stage/full.mp4" -vf scale=960:540 \
  -c:v libx264 -crf 30 -preset slow -pix_fmt yuv420p -movflags +faststart -an "$stage/small.mp4"
ln "$stage/full.mp4" "$full"
ln "$stage/small.mp4" "$small"
ls -lh "$full" "$small"
