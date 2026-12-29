"""Extract the report covers from the published MP4s without modifying any video."""

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
# Zero-based frame numbers at 30 fps: fifth push, loss of balance, backward command.
FRAMES = {"video": 1563, "failure_video": 161, "comparison_video": 162, "walk_video": 1125}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True, help="Directory for new JPEG files")
  args = parser.parse_args()
  config = json.loads((ROOT / "report/report_config.json").read_text())
  args.out.mkdir(parents=True, exist_ok=True)
  for key, frame in FRAMES.items():
    video = ROOT / config[key]
    dest = args.out / video.with_suffix(".jpg").name
    jpeg = subprocess.check_output([
      imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
      "-i", str(video), "-vf", rf"select=eq(n\,{frame}),scale=960:540",
      "-frames:v", "1", "-q:v", "3", "-c:v", "mjpeg", "-f", "image2pipe", "-",
    ])
    if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
      raise ValueError(f"Could not extract frame {frame} from {video.name}")
    with dest.open("xb") as out:
      out.write(jpeg)
    print(f"{video.name} frame {frame} -> {dest}")


if __name__ == "__main__":
  main()
