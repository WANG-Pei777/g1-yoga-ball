"""Joint torque and speed, sampled at every 2 ms physics step.

Two groups on the standard test bench: quiet standing (60 s) and the 20 N·s push test, with
exactly the pushes of sim2sim.evaluate. The limits are those of the simulation model; a real
motor's limit also depends on speed, temperature and duration.

Usage:
  python -m sim2sim.actuator_diagnostics --policy checkpoints/stand_v3b.onnx --out runs/torque.json
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from sim2sim import conditions
from sim2sim.evaluate import PUSH_DURATION, PUSH_TIME, STAND_DURATION, _policy, _scene, push_episode
from sim2sim.provenance import provenance
from sim2sim.rollout import EpisodeConfig, run_episode

PUSH_FORCE = 100.0  # [N]
NEAR_LIMIT = 0.9  # Fraction of the model limit that counts as "close to the limit".


class TorqueRecorder:
  def __init__(self, limit: np.ndarray, dt: float):
    self._limit, self._dt = limit, dt
    n = len(limit)
    self._steps = 0
    self._peak, self._peak_requested, self._peak_speed = np.zeros(n), np.zeros(n), np.zeros(n)
    self._sum_squares, self._saturated, self._near = np.zeros(n), np.zeros(n), np.zeros(n)

  def __call__(self, requested: np.ndarray, applied: np.ndarray, velocity: np.ndarray) -> None:
    torque = np.abs(applied)
    self._steps += 1
    self._peak = np.maximum(self._peak, torque)
    self._peak_requested = np.maximum(self._peak_requested, np.abs(requested))
    self._peak_speed = np.maximum(self._peak_speed, np.abs(velocity))
    self._sum_squares = self._sum_squares + torque**2
    self._saturated = self._saturated + (np.abs(requested) >= self._limit)
    self._near = self._near + (torque >= NEAR_LIMIT * self._limit)

  def result(self) -> dict[str, list[float]]:
    return {
      "peak_torque": self._peak.tolist(),
      "peak_requested_torque": self._peak_requested.tolist(),
      "rms_torque": np.sqrt(self._sum_squares / self._steps).tolist(),
      "saturated_fraction": (self._saturated / self._steps).tolist(),
      "near_limit_s": (self._near * self._dt).tolist(),
      "peak_speed": self._peak_speed.tolist(),
    }


def _run(job: tuple[str, str, int]) -> dict:
  policy_path, group, seed = job
  cond = conditions.NOMINAL
  model, handles = _scene(policy_path, cond)
  episode = push_episode(seed, PUSH_FORCE) if group == "push" else EpisodeConfig(STAND_DURATION, seed)
  limit = np.abs(model.actuator_forcerange[handles.actuator_ids]).min(axis=1)
  recorder = TorqueRecorder(limit, cond.timestep)
  result = run_episode(model, handles, _policy(policy_path), cond, episode, torque_hook=recorder)
  return {
    "group": group,
    "seed": seed,
    "survived": result.survived,
    "survival_time": result.survival_time,
    "torque_limit": limit.tolist(),
    **recorder.result(),
  }


def summarize(episodes: list[dict], joint_names: list[str]) -> dict:
  groups = {}
  for group in dict.fromkeys(e["group"] for e in episodes):
    eps = [e for e in episodes if e["group"] == group]
    limit = np.array(eps[0]["torque_limit"])
    peak = np.array([e["peak_torque"] for e in eps])
    worst_episode, worst_joint = np.unravel_index((peak / limit).argmax(), peak.shape)
    joints = [
      {
        "joint": name,
        "limit": float(limit[j]),
        "peak": float(peak[:, j].max()),
        "utilization": float(peak[:, j].max() / limit[j]),
        "peak_seed": eps[int(peak[:, j].argmax())]["seed"],
        "peak_requested": max(e["peak_requested_torque"][j] for e in eps),
        "rms": float(np.mean([e["rms_torque"][j] for e in eps])),
        "max_episode_rms": max(e["rms_torque"][j] for e in eps),
        "saturated_fraction": float(np.mean([e["saturated_fraction"][j] for e in eps])),
        "max_near_limit_s": max(e["near_limit_s"][j] for e in eps),
        "peak_speed": max(e["peak_speed"][j] for e in eps),
      }
      for j, name in enumerate(joint_names)
    ]
    groups[group] = {
      "episodes": len(eps),
      "survived": sum(e["survived"] for e in eps),
      "worst_joint": joint_names[worst_joint],
      "worst_seed": eps[worst_episode]["seed"],
      "worst_utilization": float(peak[worst_episode, worst_joint] / limit[worst_joint]),
      "episodes_with_saturation": sum(max(e["saturated_fraction"]) > 0 for e in eps),
      "joints": joints,
    }
  return groups


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--num-stand", type=int, default=20)
  parser.add_argument("--num-push", type=int, default=100)
  parser.add_argument("--workers", type=int, default=mp.cpu_count())
  args = parser.parse_args()

  origin = provenance(args.policy)
  jobs = [(str(args.policy), "stand", s) for s in range(args.num_stand)]
  jobs += [(str(args.policy), "push", s) for s in range(args.num_push)]
  with mp.get_context("spawn").Pool(args.workers) as pool:
    episodes = pool.map(_run, jobs, chunksize=2)
  joint_names = list(_policy(str(args.policy)).spec.joint_names)
  summary = summarize(episodes, joint_names)
  payload = {
    **origin,
    "push": {"force_n": PUSH_FORCE, "duration_s": PUSH_DURATION, "time_s": PUSH_TIME},
    "sampling": "every physics step (2 ms)",
    "near_limit_threshold": NEAR_LIMIT,
    "joint_names": joint_names,
    "summary": summary,
    "episodes": episodes,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(payload) + "\n")
  for name, group in summary.items():
    print(
      f"{name}: {group['survived']}/{group['episodes']} survived, highest utilization "
      f"{group['worst_utilization']:.1%} ({group['worst_joint']}, seed {group['worst_seed']}), "
      f"episodes with saturation: {group['episodes_with_saturation']}"
    )


if __name__ == "__main__":
  main()
