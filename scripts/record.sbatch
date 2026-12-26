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
POLICY=${1:?policy onnx}
NAME=${2:?output name}
shift 2
cd "${SLURM_SUBMIT_DIR}" || exit 1
source scripts/env.sh
export MUJOCO_GL=egl
uv run --extra train python -m sim2sim.record --policy "${POLICY}" --out "media/${NAME}.mp4" "$@" || exit 1
FFMPEG=$(uv run --extra train python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
"${FFMPEG}" -y -loglevel error -i "media/${NAME}.mp4" -vf scale=960:540 -c:v libx264 -crf 30 -preset slow \
  -pix_fmt yuv420p -movflags +faststart -an "media/${NAME}_small.mp4" || exit 1
ls -la "media/${NAME}.mp4" "media/${NAME}_small.mp4"
