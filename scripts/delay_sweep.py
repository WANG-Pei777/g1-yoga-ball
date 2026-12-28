"""Scan how much delay the standing policy can take. Written independently of check_sensor_delay.py.

Sensor signals are sampled at every physics step and reach the policy `sensor_ms` late. Joint
targets reach the PD loop `action_ms` late. The PD loop itself, the previous action and the
command stay current. Run from the repository root:

  uv run --locked python -m scripts.delay_sweep --out runs/delay_sweep.json --workers 4
"""

import argparse
import json
import multiprocessing as mp
from collections import deque
from dataclasses import replace
from itertools import groupby
from math import sqrt
from pathlib import Path
from statistics import fmean

import numpy as np

from sim2sim import conditions, rollout
from sim2sim.evaluate import STAND_DURATION, _policy, _scene, push_episode
from sim2sim.provenance import provenance
from sim2sim.rollout import EpisodeConfig, run_episode
from sim2sim.scene import REPO_ROOT
from sim2sim.sensing import SyncedState, read_signals

SENSOR_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
STEP_MS = 2
KEY = ("policy", "force", "action_ms", "sensor_ms")
SCAN_MS = (10, 16, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 44, 50, 60)
V3B, V4 = "stand_v3b.onnx", "stand_v4.onnx"
# (policy, push force in N, action delay in ms, sensor delay in ms)
GRID = (
  (V3B, 0, 0, 0),
  *((V3B, 0, ms, 0) for ms in SCAN_MS),
  *((V3B, 0, 0, ms) for ms in SCAN_MS),
  *((V3B, 0, ms, ms) for ms in (10, 12, 14, 16, 18, 20, 24)),
  *((V4, 0, a, s) for a, s in ((0, 0), (20, 0), (0, 20), (20, 20), (30, 0), (36, 0))),
  *((V3B, force, a, s) for force in (100, 150) for a, s in ((0, 0), (10, 0), (20, 0), (10, 10))),
)
BASE_CASES = tuple((V3B, 0, a, s) for a, s in ((0, 0), (20, 0), (0, 20), (20, 20)))


class SensorDelay:
  """Hands the policy the signals measured `steps` physics steps ago, one instance per episode."""

  def __init__(self, model, handles, spec, steps: int):
    self._handles, self._default = handles, spec.default_joint_pos
    self._synced = SyncedState(model)
    self._buffer = deque(maxlen=steps + 1)

  def _measure(self, synced, action, command):
    return read_signals(synced, self._handles, self._default, action, command)

  def after_physics_step(self, model, data, time):
    unused = np.zeros(len(self._default)), np.zeros(3)
    self._buffer.append(self._measure(self._synced.update(data), *unused))

  def read(self, synced, handles, default_joint_pos, last_action, command):
    now = self._measure(synced, last_action, command)
    if not self._buffer:  # At t = 0 only the initial measurement exists.
      self._buffer.append(now)
    old = self._buffer[0]
    return replace(now, **{term: getattr(old, term) for term in SENSOR_TERMS})


def run_trial(job) -> dict:
  name, force, action_ms, sensor_ms, seed = job
  path = str(REPO_ROOT / "checkpoints" / name)
  policy = _policy(path)
  model, handles = _scene(path, conditions.NOMINAL)  # Delays are not part of the model.
  condition = replace(conditions.NOMINAL, name="delay_scan", action_delay_s=action_ms / 1000)
  episode = push_episode(seed, force) if force else EpisodeConfig(STAND_DURATION, seed)
  sensors = SensorDelay(model, handles, policy.spec, round(sensor_ms / STEP_MS))
  rollout.read_signals = sensors.read
  try:
    r = run_episode(model, handles, policy, condition, episode, sensors.after_physics_step)
  finally:
    rollout.read_signals = read_signals
  if r.mujoco_warnings or r.nonfinite_steps or r.time_rewinds:
    raise RuntimeError(f"Numerical anomaly in {job}")
  return {
    **dict(zip(KEY, job[:4], strict=True)), "seed": seed, "survived": r.survived,
    "survival_time": r.survival_time, "failure_reason": r.failure_reason,
    "max_ball_excursion": r.max_ball_excursion,
  }


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
  p, d = successes / n, 1 + z * z / n
  half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  centre = (p + z * z / (2 * n)) / d
  return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def summarize(rows: list[dict]) -> list[dict]:
  summary = []
  for key, group in groupby(sorted(rows, key=lambda r: [r[k] for k in KEY]), key=lambda r: [r[k] for k in KEY]):
    group = list(group)
    wins = sum(r["survived"] for r in group)
    summary.append({
      **dict(zip(KEY, key, strict=True)), "total_ms": key[2] + key[3],
      "episodes": len(group), "survived": wins, "wilson_95": wilson(wins, len(group)),
      "mean_survival_time": round(fmean(r["survival_time"] for r in group), 3),
      "mean_max_ball_excursion": round(fmean(r["max_ball_excursion"] for r in group), 3),
    })
  return summary


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--seeds", type=int, default=100)
  parser.add_argument("--base-cases", action="store_true", help="only the four archived conditions")
  parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"), help="run every N-th job")
  args = parser.parse_args()
  if args.out.exists() or args.workers < 1 or args.seeds < 1:
    parser.error("Use a new output path and positive counts")
  grid = BASE_CASES if args.base_cases else GRID
  jobs = [(*case, seed) for case in grid for seed in range(args.seeds)]
  index, count = args.shard
  if not 0 <= index < count:
    parser.error("--shard requires 0 <= I < N")
  jobs = jobs[index::count]
  with mp.get_context("spawn").Pool(args.workers) as pool:
    rows = pool.map(run_trial, jobs, chunksize=4)
  summary = summarize(rows)
  policies = sorted({case[0] for case in grid})
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps({
    "provenance": {p: provenance(REPO_ROOT / "checkpoints" / p) for p in policies},
    "seeds": args.seeds, "shard": args.shard, "summary": summary, "episodes": rows,
  }, indent=1, allow_nan=False) + "\n")
  for s in summary:
    print(s["policy"], f"push {s['force']:>3} N  action {s['action_ms']:>2}  sensor {s['sensor_ms']:>2}  "
          f"total {s['total_ms']:>2} ms  {s['survived']:>3}/{s['episodes']}  mean {s['mean_survival_time']:.2f} s")


if __name__ == "__main__":
  main()
