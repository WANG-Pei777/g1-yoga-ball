"""Batch evaluation in native MuJoCo. Writes one JSON file with every episode.

Usage:
  python -m sim2sim.evaluate --policy checkpoints/stand.onnx --out results/stand.json
"""

import argparse
import dataclasses
import functools
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from sim2sim import conditions
from sim2sim.policy import OnnxPolicy
from sim2sim.provenance import provenance
from sim2sim.rollout import EpisodeConfig, EpisodeResult, Push, run_episode
from sim2sim.scene import MENAGERIE_G1_XML, PhysicsCondition, load_scene

STAND_DURATION = 60.0  # [s] episode cap for the standing tests.
PUSH_DURATION = 0.2  # [s]
PUSH_TIME = 5.0  # [s]
PUSH_EPISODE_DURATION = 15.0  # [s]
PUSH_SEED_OFFSET = 10_000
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


def push_episode(seed: int, force: float) -> EpisodeConfig:
  """One push per episode. The direction has its own random stream, so it is independent of
  the initial pose drawn from ``seed``."""
  angle = np.random.default_rng(PUSH_SEED_OFFSET + seed).uniform(-np.pi, np.pi)
  push = Push(PUSH_TIME, PUSH_DURATION, (force * np.cos(angle), force * np.sin(angle)))
  return EpisodeConfig(duration=PUSH_EPISODE_DURATION, seed=seed, pushes=(push,))


def build_jobs(
  num_stand: int, num_robust: int, num_push: int, num_walk: int, num_diag: int,
  num_supplementary: int = 0,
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
  for cond in conditions.SUPPLEMENTARY:
    jobs += [
      Job("supplementary", cond.name, cond, EpisodeConfig(duration=STAND_DURATION, seed=s))
      for s in range(num_supplementary)
    ]
  for cond in conditions.DIAGNOSTICS:
    jobs += [
      Job("diagnostic", cond.name, cond, EpisodeConfig(duration=STAND_DURATION, seed=s))
      for s in range(num_diag)
    ]
  for force in PUSH_FORCES:
    jobs += [
      Job("push", f"{force:.0f}N", conditions.NOMINAL, push_episode(s, force))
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


def summarize_monitor(episodes: list[dict]) -> list[dict]:
  """Worst cases of the diagnostics in monitor.py, among the episodes counted as successes."""
  groups: dict[tuple[str, str], list[dict]] = {}
  for ep in episodes:
    if ep["survived"]:
      groups.setdefault((ep["suite"], ep["label"]), []).append(ep)
  return [
    {
      "suite": suite,
      "label": label,
      "successes": len(eps),
      "longest_airborne_s": max(e["longest_airborne_s"] for e in eps),
      "min_foot_contact_fraction": min(e["foot_contact_fraction"] for e in eps),
      "max_other_contact_s": max(e["other_contact_s"] for e in eps),
      "max_pelvis_offset": max(e["max_pelvis_offset"] for e in eps),
      "max_tilt_deg": max(e["max_tilt_deg"] for e in eps),
      "mean_foot_penetration_mm": float(np.mean([e["mean_foot_penetration_mm"] for e in eps])),
      "numerical_events": sum(
        e["mujoco_warnings"] + e["time_rewinds"] + e["nonfinite_steps"] for e in eps
      ),
    }
    for (suite, label), eps in groups.items()
  ]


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
  parser.add_argument("--num-supplementary", type=int, default=0)
  parser.add_argument("--workers", type=int, default=mp.cpu_count())
  parser.add_argument("--require-complete", action="store_true",
                      help="Abort if any requested model is missing")
  args = parser.parse_args()
  counts = (args.num_stand, args.num_robust, args.num_push, args.num_walk, args.num_diag,
            args.num_supplementary)
  if min(counts) < 0 or not any(counts) or args.workers < 1:
    parser.error("use non-negative counts, at least one episode and a positive worker count")

  origin = provenance(args.policy)  # Before the run: the code may be edited while it lasts.
  jobs = build_jobs(
    args.num_stand, args.num_robust, args.num_push, args.num_walk, args.num_diag,
    args.num_supplementary,
  )
  requested = jobs
  jobs = _without_unavailable_models(requested)
  skipped = sorted({j.label for j in requested} - {j.label for j in jobs})
  if not jobs or (args.require_complete and skipped):
    parser.error(f"Missing required conditions: {skipped}. Run bash scripts/fetch_menagerie.sh")
  policy_path = str(args.policy.resolve())
  _policy(policy_path)  # Fail fast on a bad file before forking workers.
  with mp.get_context("spawn").Pool(args.workers) as pool:
    episodes = []
    for row in pool.imap(_run, [(policy_path, j) for j in jobs], chunksize=4):
      episodes.append(row)
      if len(episodes) % 100 == 0:
        print(f"Completed {len(episodes)}/{len(jobs)}", flush=True)
  after = provenance(args.policy)
  for field in ("source_sha256", "menagerie_xml_sha256"):
    if origin["code"][field] != after["code"][field]:
      raise RuntimeError(f"Inputs changed during evaluation: {field}")
  if origin["policy_sha256"] != after["policy_sha256"]:
    raise RuntimeError("Policy changed during evaluation")

  summary = summarize(episodes)
  payload = {
    **origin,
    "requested_episodes": len(requested),
    "skipped_conditions": skipped,
    "push": {"duration_s": PUSH_DURATION, "time_s": PUSH_TIME},
    "push_rule": (
      f"one push per episode on torso_link, direction uniform from default_rng({PUSH_SEED_OFFSET} + seed)"
    ),
    "walk_speed": WALK_SPEED,
    "conditions": {n: dataclasses.asdict(c) for n, c in conditions.ALL.items()},
    "summary": summary,
    "monitor": summarize_monitor(episodes),
    "episodes": episodes,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  import tempfile
  with tempfile.NamedTemporaryFile("w", dir=args.out.parent, delete=False) as output:
    output.write(json.dumps(payload, indent=1, allow_nan=False))
  Path(output.name).replace(args.out)
  for row in summary:
    print(
      f"{row['suite']:<14}{row['label']:<30} n={row['episodes']:<4} "
      f"success={row['success_rate'] * 100:5.1f}%  mean_time={row['mean_survival_time']:5.1f}s "
      f"/ {row['duration_cap']:.0f}s  ball_speed={row['mean_ball_speed']:.2f}m/s "
      f"excursion={row['mean_max_ball_excursion']:.2f}m "
      f"v_heading=({row['mean_heading_velocity_xy'][0]:+.2f},{row['mean_heading_velocity_xy'][1]:+.2f})"
    )


if __name__ == "__main__":
  main()
