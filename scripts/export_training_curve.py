"""Dump the key training curves from a TensorBoard log into a small JSON file.

Usage: uv run python scripts/export_training_curve.py <run_dir> <out.json>
"""

import json
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = {
  "episode_length": "Train/mean_episode_length",
  "reward": "Train/mean_reward",
  "fell_off_ball": "Episode_Termination/fell_off_ball",
  "time_out": "Episode_Termination/time_out",
}
MAX_POINTS = 300


def main() -> None:
  if len(sys.argv) != 3:
    raise SystemExit(__doc__)
  run_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
  accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
  accumulator.Reload()
  available = set(accumulator.Tags()["scalars"])
  curves = {}
  for key, tag in TAGS.items():
    if tag not in available:
      print(f"[warn] tag '{tag}' missing; available: {sorted(available)[:40]}")
      continue
    events = accumulator.Scalars(tag)
    stride = max(1, len(events) // MAX_POINTS)
    curves[key] = [[e.step, e.value] for e in events[::stride]]
  wall = accumulator.Scalars(TAGS["reward"]) if TAGS["reward"] in available else []
  payload = {
    "run": run_dir.name,
    "wall_time_minutes": (wall[-1].wall_time - wall[0].wall_time) / 60 if wall else None,
    "curves": curves,
  }
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(payload))
  print(f"wrote {out_path}:", {k: len(v) for k, v in curves.items()})


if __name__ == "__main__":
  main()
