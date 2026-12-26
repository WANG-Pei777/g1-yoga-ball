"""Batch evaluation in native MuJoCo. Writes one JSON file with every episode.

Usage:
  python -m sim2sim.evaluate --policy checkpoints/stand.onnx --out results/stand.json
"""

import argparse
import dataclasses
import functools
import hashlib
import json
import multiprocessing as mp
import platform
import sys
from pathlib import Path

import mujoco
import numpy as np

from sim2sim import conditions
from sim2sim.policy import OnnxPolicy
from sim2sim.rollout import EpisodeConfig, EpisodeResult, Push, run_episode
from sim2sim.scene import MENAGERIE_G1_XML, PhysicsCondition, load_scene

STAND_DURATION = 60.0  # [s] episode cap for the standing tests.
PUSH_DURATION = 0.2  # [s]
PUSH_TIME = 5.0  # [s]
PUSH_EPISODE_DURATION = 15.0  # [s]
PUSH_FORCES = (50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0)  # [N]
WALK_DURATION = 30.0  # [s]
WALK_SPEED = 0.2  # [m/s]


@dataclasses.dataclass(frozen=True)
class Job:
  suite: str
  label: str
  condition: PhysicsCondition
  episode: EpisodeConfig


@functools.lru_cache(maxsize=None)
def _policy(path: str) -> OnnxPolicy:
  return OnnxPolicy(Path(path))


@functools.lru_cache(maxsize=4)
def _scene(path: str, cond: PhysicsCondition):
  return load_scene(_policy(path).spec.joint_names, cond)


def _run(args: tuple[str, Job]) -> dict:
  policy_path, job = args
  model, handles = _scene(policy_path, job.condition)
  result: EpisodeResult = run_episode(model, handles, _policy(policy_path), job.condition, job.episode)
  return {
    "suite": job.suite,
    "label": job.label,
    "condition": job.condition.name,
    "seed": job.episode.seed,
    "duration_cap": job.episode.duration,
    **dataclasses.asdict(result),
  }


def _push_episode(seed: int, force: float) -> EpisodeConfig:
  angle = np.random.default_rng(10_000 + seed).uniform(-np.pi, np.pi)
  push = Push(PUSH_TIME, PUSH_DURATION, (force * np.cos(angle), force * np.sin(angle)))
  return EpisodeConfig(duration=PUSH_EPISODE_DURATION, seed=seed, pushes=(push,))


def build_jobs(
  num_stand: int, num_robust: int, num_push: int, num_walk: int, num_diag: int
) -> list[Job]:
  jobs: list[Job] = []
  for cond in (conditions.MATCHED, conditions.NOMINAL):
    jobs += [
      Job("stand", cond.name, cond, EpisodeConfig(duration=STAND_DURATION, seed=s))
      for s in range(num_stand)
    ]
  for cond in (*conditions.ROBUSTNESS, conditions.MENAGERIE):
    jobs += [
      Job("robustness", cond.name, cond, EpisodeConfig(duration=STAND_DURATION, seed=s))
      for s in range(num_robust)
    ]
  for cond in conditions.DIAGNOSTICS:
    jobs += [
      Job("diagnostic", cond.name, cond, EpisodeConfig(duration=STAND_DURATION, seed=s))
      for s in range(num_diag)
    ]
  for force in PUSH_FORCES:
    jobs += [
      Job("push", f"{force:.0f}N", conditions.NOMINAL, _push_episode(s, force))
      for s in range(num_push)
    ]
  directions = {"forward": (1, 0), "backward": (-1, 0), "left": (0, 1), "right": (0, -1)}
  for name, (dx, dy) in directions.items():
    command = (WALK_SPEED * dx, WALK_SPEED * dy, 0.0)
    jobs += [
      Job("walk", name, conditions.NOMINAL, EpisodeConfig(WALK_DURATION, s, command))
      for s in range(num_walk)
    ]
  return jobs


def summarize(episodes: list[dict]) -> list[dict]:
  groups: dict[tuple[str, str], list[dict]] = {}
  for ep in episodes:
    groups.setdefault((ep["suite"], ep["label"]), []).append(ep)
  rows = []
  for (suite, label), eps in groups.items():
    times = np.array([e["survival_time"] for e in eps])
    rows.append({
      "suite": suite,
      "label": label,
      "episodes": len(eps),
      "success_rate": float(np.mean([e["survived"] for e in eps])),
      "duration_cap": eps[0]["duration_cap"],
      "mean_survival_time": float(times.mean()),
      "median_survival_time": float(np.median(times)),
      "min_survival_time": float(times.min()),
      "mean_ball_travel": float(np.mean([e["ball_travel"] for e in eps])),
      "mean_tilt_deg": float(np.mean([e["mean_tilt_deg"] for e in eps])),
      "mean_velocity_xy": np.mean([e["mean_velocity_xy"] for e in eps], axis=0).tolist(),
      "mean_ball_displacement": float(np.mean([e["ball_displacement"] for e in eps])),
      "mean_max_ball_excursion": float(np.mean([e["max_ball_excursion"] for e in eps])),
      "mean_ball_speed": float(np.mean([e["mean_ball_speed"] for e in eps])),
      "mean_heading_velocity_xy": np.mean(
        [e["mean_heading_velocity_xy"] for e in eps], axis=0
      ).tolist(),
    })
  return rows


def _without_unavailable_models(jobs: list[Job]) -> list[Job]:
  """Drop the conditions that need the Menagerie model when it has not been downloaded."""
  if MENAGERIE_G1_XML.exists():
    return jobs
  kept = [job for job in jobs if job.condition.robot_model != "menagerie"]
  skipped = sorted({job.label for job in jobs if job.condition.robot_model == "menagerie"})
  if skipped:
    print(
      f"WARNING: skipping {skipped}: {MENAGERIE_G1_XML} not found. Run 'bash scripts/fetch_menagerie.sh' to include them.",
      file=sys.stderr,
    )
  return kept


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--num-stand", type=int, default=200)
  parser.add_argument("--num-robust", type=int, default=100)
  parser.add_argument("--num-push", type=int, default=100)
  parser.add_argument("--num-walk", type=int, default=0)
  parser.add_argument("--num-diag", type=int, default=50)
  parser.add_argument("--workers", type=int, default=mp.cpu_count())
  args = parser.parse_args()

  jobs = build_jobs(args.num_stand, args.num_robust, args.num_push, args.num_walk, args.num_diag)
  jobs = _without_unavailable_models(jobs)
  policy_path = str(args.policy.resolve())
  _policy(policy_path)  # Fail fast on a bad file before forking workers.
  with mp.get_context("spawn").Pool(args.workers) as pool:
    episodes = pool.map(_run, [(policy_path, j) for j in jobs], chunksize=4)

  summary = summarize(episodes)
  payload = {
    "policy_file": args.policy.name,
    "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
    "mujoco_version": mujoco.__version__,
    "platform": platform.platform(),
    "push": {"duration_s": PUSH_DURATION, "time_s": PUSH_TIME},
    "walk_speed": WALK_SPEED,
    "conditions": {n: dataclasses.asdict(c) for n, c in conditions.ALL.items()},
    "summary": summary,
    "episodes": episodes,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(payload, indent=1))
  for row in summary:
    print(
      f"{row['suite']:<11}{row['label']:<30} n={row['episodes']:<4} "
      f"success={row['success_rate'] * 100:5.1f}%  mean_time={row['mean_survival_time']:5.1f}s "
      f"/ {row['duration_cap']:.0f}s  ball_speed={row['mean_ball_speed']:.2f}m/s "
      f"excursion={row['mean_max_ball_excursion']:.2f}m "
      f"v_heading=({row['mean_heading_velocity_xy'][0]:+.2f},{row['mean_heading_velocity_xy'][1]:+.2f})"
    )


if __name__ == "__main__":
  main()
