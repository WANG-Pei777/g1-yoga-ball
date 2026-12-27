"""Ten-minute standing test: does the policy stay up, and how far does it wander?

Usage:
  python -m sim2sim.endurance --policy checkpoints/stand_v3b.onnx --out runs/endurance.json
"""

import argparse
import dataclasses
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from sim2sim import conditions
from sim2sim.evaluate import _policy, _scene
from sim2sim.provenance import provenance
from sim2sim.rollout import EpisodeConfig, run_episode

FIRST_SEED = 5000
TRACK_INTERVAL = 5.0  # [s] between stored ball positions.


def _run(job: tuple[str, int, float]) -> dict:
  policy_path, seed, duration = job
  cond = conditions.NOMINAL
  model, handles = _scene(policy_path, cond)
  track: list[list[float]] = []

  def store_ball(_model, data, time: float) -> None:
    if time >= len(track) * TRACK_INTERVAL - 1e-6:
      track.append([round(float(v), 4) for v in data.xpos[handles.ball_body, :2]])

  result = run_episode(
    model, handles, _policy(policy_path), cond, EpisodeConfig(duration, seed), store_ball
  )
  return {"seed": seed, "duration_cap": duration, **dataclasses.asdict(result), "ball_track": track}


def summarize(episodes: list[dict]) -> dict:
  times = [e["survival_time"] for e in episodes]
  excursions = [e["max_ball_excursion"] for e in episodes]
  return {
    "episodes": len(episodes),
    "survived": sum(e["survived"] for e in episodes),
    "duration_cap": episodes[0]["duration_cap"],
    "mean_survival_time": float(np.mean(times)),
    "min_survival_time": min(times),
    "mean_max_excursion": float(np.mean(excursions)),
    "max_excursion": max(excursions),
    "mean_ball_speed": float(np.mean([e["mean_ball_speed"] for e in episodes])),
    "longest_airborne_s": max(e["longest_airborne_s"] for e in episodes),
    "max_tilt_deg": max(e["max_tilt_deg"] for e in episodes),
    "numerical_events": sum(
      e["mujoco_warnings"] + e["time_rewinds"] + e["nonfinite_steps"] for e in episodes
    ),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--count", type=int, default=20)
  parser.add_argument("--duration", type=float, default=600.0)
  parser.add_argument("--workers", type=int, default=mp.cpu_count())
  args = parser.parse_args()

  origin = provenance(args.policy)
  seeds = range(FIRST_SEED, FIRST_SEED + args.count)
  with mp.get_context("spawn").Pool(args.workers) as pool:
    episodes = pool.map(_run, [(str(args.policy), s, args.duration) for s in seeds], chunksize=1)
  summary = summarize(episodes)
  payload = {
    **origin,
    "condition": dataclasses.asdict(conditions.NOMINAL),
    "track_interval_s": TRACK_INTERVAL,
    "summary": summary,
    "episodes": episodes,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(payload) + "\n")
  print(json.dumps(summary, indent=1))


if __name__ == "__main__":
  main()
