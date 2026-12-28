"""Separate policy sensor latency from target latency in a paired CPU simulation.

uv run --locked python -m scripts.check_sensor_delay --out runs/sensor_delay.json
"""

import argparse
import json
import multiprocessing as mp
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import numpy as np

from sim2sim import conditions
from sim2sim.evaluate import STAND_DURATION, _policy, _scene
from sim2sim.policy import OnnxPolicy
from sim2sim.provenance import file_sha256, provenance
from sim2sim.rollout import EpisodeConfig, run_episode
from sim2sim.scene import REPO_ROOT

POLICY = REPO_ROOT / "checkpoints/stand_v3b.onnx"
REFERENCE = REPO_ROOT / "results/stand_v3b.json"
SEEDS = range(20)
TARGET_DELAY = conditions.ALL["action_delay_20ms"]
# (physics condition, delay policy sensor inputs by one policy period)
CASES = {
  "nominal": (conditions.NOMINAL, False),
  "action_delay_20ms": (TARGET_DELAY, False),
  "sensor_delay_20ms": (conditions.NOMINAL, True),
  "both_delay_20ms": (TARGET_DELAY, True),
}
SENSORS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")


class DelayedSensors:
  """One instance per episode. The policy still knows its previous action and current command."""

  def __init__(self, policy: OnnxPolicy):
    self.policy = policy
    self.spec = policy.spec
    self.previous = None
    n = self.spec.num_joints
    widths = {
      "base_ang_vel": 3, "projected_gravity": 3, "joint_pos": n,
      "joint_vel": n, "actions": n, "command": 3,
    }
    names = self.spec.observation_names
    if len(names) != len(widths) or set(names) != set(widths):
      raise ValueError("Unexpected observation terms")
    self.blocks = []
    start = 0
    for name, history in zip(names, self.spec.history_lengths, strict=True):
      end = start + widths[name] * max(1, history)
      if name in SENSORS:
        self.blocks.append(slice(start, end))
      start = end
    if start != policy.obs_dim:
      raise ValueError("Observation width differs from policy metadata")

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    # The first frame uses the initial measurement. Preserve entire oldest-first histories.
    delayed = obs.copy()
    if self.previous is not None:
      for block in self.blocks:
        delayed[block] = self.previous[block]
    self.previous = obs.copy()
    return self.policy(delayed)


def run_trial(case: str, seed: int) -> dict:
  condition, lag = CASES[case]
  policy = _policy(str(POLICY))
  model, handles = _scene(str(POLICY), condition)
  actor = DelayedSensors(policy) if lag else policy
  result = run_episode(model, handles, actor, condition, EpisodeConfig(STAND_DURATION, seed))
  if result.mujoco_warnings or result.nonfinite_steps or result.time_rewinds:
    raise RuntimeError(f"Numerical anomaly in {case}, seed {seed}")
  return {"case": case, "seed": seed, **asdict(result)}


def summarize(rows: list[dict]) -> dict:
  expected = {(case, seed) for case in CASES for seed in SEEDS}
  if len(rows) != len(expected) or {(e["case"], e["seed"]) for e in rows} != expected:
    raise ValueError("Missing, unexpected or repeated case/seed pair")
  summary = {}
  for case in CASES:
    group = [e for e in rows if e["case"] == case]
    summary[case] = {
      "episodes": len(group),
      "survived": sum(e["survived"] for e in group),
      "within_1m": sum(e["survived"] and e["max_ball_excursion"] <= 1 for e in group),
      "mean_survival_time": fmean(e["survival_time"] for e in group),
      "mean_max_ball_excursion": fmean(e["max_ball_excursion"] for e in group),
    }
  return summary


def compare_reference(rows: list[dict], origin: dict) -> dict:
  """Compare both controls with the archived main run. Retain cross-platform differences."""
  ref = json.loads(REFERENCE.read_text())
  if (ref["policy_sha256"] != origin["policy_sha256"]
      or ref["code"]["simulation_sha256"] != origin["code"]["simulation_sha256"]):
    raise ValueError("Reference policy or simulation changed")
  controls = {"nominal": "stand", "action_delay_20ms": "robustness"}
  expected = {}
  for ep in ref["episodes"]:
    label, seed = ep["label"], ep["seed"]
    if controls.get(label) != ep["suite"] or seed not in SEEDS:
      continue
    if (label, seed) in expected or ep["duration_cap"] != STAND_DURATION or ep["condition"] != label:
      raise ValueError("Invalid reference control")
    expected[label, seed] = {
      k: v for k, v in ep.items() if k not in ("label", "condition", "duration_cap", "suite")
    }
  if set(expected) != {(name, seed) for name in controls for seed in SEEDS}:
    raise ValueError("Missing reference control")
  changed = []
  for row in rows:
    case, seed = row["case"], row["seed"]
    if case in controls:
      original = expected.pop((case, seed))
      # JSON converts the two velocity tuples to lists.
      actual = json.loads(json.dumps({k: v for k, v in row.items() if k != "case"}))
      if actual != original:
        changed.append({"case": case, "seed": seed})
  if expected:
    raise ValueError("Incomplete control comparison")
  return {"file_sha256": file_sha256(REFERENCE), "compared": len(controls) * len(SEEDS),
          "different_rows": changed}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.workers < 1 or args.out.exists():
    parser.error("Use a positive worker count and a new output path")
  origin = provenance(POLICY)
  if conditions.NOMINAL.control_dt != 0.02 or TARGET_DELAY.control_dt != 0.02:
    raise ValueError("The sensor delay assumes a 20 ms policy period")
  jobs = [(case, seed) for case in CASES for seed in SEEDS]
  with mp.get_context("spawn").Pool(args.workers) as pool:
    rows = pool.starmap(run_trial, jobs)
  result = {
    **origin,
    "script_sha256": file_sha256(Path(__file__)),
    "scope": "Zero command, no pushes. Sensor lag affects policy inputs only. First frame uses "
             "initial readings. Current PD feedback, command and action histories.",
    "sensor_terms": SENSORS,
    "seeds": list(SEEDS),
    "duration_cap": STAND_DURATION,
    "conditions": {
      name: {**asdict(c), "sensor_delay_s": c.control_dt if lag else 0.0}
      for name, (c, lag) in CASES.items()
    },
    "summary": summarize(rows),
    "reference": compare_reference(rows, origin),
    "episodes": rows,
  }
  text = json.dumps(result, indent=2, allow_nan=False)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  with args.out.open("x") as out:
    out.write(text + "\n")
  print(result["reference"])
  for case, stats in result["summary"].items():
    print(case, stats)


if __name__ == "__main__":
  main()
