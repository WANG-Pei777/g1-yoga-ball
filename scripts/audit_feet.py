"""Measure sole loads in a native CPU replay. No GPU training data are read.

Example: uv run --locked python scripts/audit_feet.py --policy checkpoints/stand_v3b.onnx
Compare raising the unused sole by 15 mm with disabling it, using the same seeds
and MATCHED physics. This isolates the collision rules, without training noise,
randomization or latency. Force samples refer to the solve in the step just ended.
"""

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from sim2sim import conditions, scene
from sim2sim.feet import CAPSULE_GEOM_REGEX, CORNER_GEOM_REGEX, INACTIVE_LIFT
from sim2sim.policy import OnnxPolicy
from sim2sim.provenance import file_sha256, provenance
from sim2sim.rollout import EpisodeConfig, run_episode

FEET = ("left", "right")
SETS = {"capsules": CAPSULE_GEOM_REGEX, "corners": CORNER_GEOM_REGEX}
THRESHOLD_N = 0.1


@dataclass
class Loads:
  """Sum of scalar normal forces per sole set on one foot, sampled every physics step."""

  assigned_peak_N: float = 0.0
  unused_peak_N: float = 0.0
  unused_steps: int = 0
  mixed_steps: int = 0
  first_mixed: dict | None = None
  longest_run: int = 0
  current_run: int = 0

  def update(self, time: float, assigned: float, unused: float) -> None:
    self.assigned_peak_N = max(self.assigned_peak_N, assigned)
    self.unused_peak_N = max(self.unused_peak_N, unused)
    self.unused_steps += int(unused > THRESHOLD_N)
    if min(assigned, unused) > THRESHOLD_N:
      if self.first_mixed is None:
        self.first_mixed = {
          "step_end_s": round(time, 6),
          "assigned_N": assigned,
          "unused_N": unused,
        }
      self.mixed_steps += 1
      self.current_run += 1
      self.longest_run = max(self.longest_run, self.current_run)
    else:
      self.current_run = 0

  def result(self, steps: int, dt: float) -> dict:
    return {
      "assigned_peak_N": self.assigned_peak_N,
      "unused_peak_N": self.unused_peak_N,
      "unused_steps": self.unused_steps,
      "mixed_steps": self.mixed_steps,
      "mixed_fraction": self.mixed_steps / steps,
      "mixed_total_s": self.mixed_steps * dt,
      "mixed_longest_s": self.longest_run * dt,
      "first_mixed": self.first_mixed,
    }


def _load(policy, assigned, lifted):
  cond = replace(conditions.MATCHED, foot_contact=assigned)
  names = policy.spec.joint_names
  if lifted:
    spec = mujoco.MjSpec.from_file(str(scene.TRAIN_SCENE_XML))
    unused = "capsules" if assigned == "corners" else "corners"
    for geom in scene._foot_geoms(spec, SETS[unused]):
      geom.pos[2] += INACTIVE_LIFT
    model = spec.compile()
    handles = scene.resolve_handles(model, names)
    scene._apply_condition(model, handles, cond, names)
  else:
    model, handles = scene.load_scene(names, cond)
  groups = {}
  for i in range(model.ngeom):
    name = model.geom(i).name.split("/")[-1]
    for kind, pattern in SETS.items():
      if match := re.fullmatch(pattern, name):
        expected = lifted or kind == assigned
        if (bool(model.geom_contype[i]), bool(model.geom_conaffinity[i])) != (expected, expected):
          raise ValueError(f"Unexpected collision masks on {name}. Check the exported scene.")
        groups[i] = (match[1], kind == assigned)
  if len(groups) != 22:
    raise ValueError("Expected 14 capsules and 8 corner spheres")
  return cond, model, handles, groups


def _episode(policy, cfg, cond, model, handles, groups):
  stats = {foot: Loads() for foot in FEET}
  force = np.zeros(6)
  steps = mixed_steps = 0

  def sample(m, d, time):
    nonlocal steps, mixed_steps
    steps += 1
    loads = {}
    for i, contact in enumerate(d.contact):
      a, b = contact.geom
      if handles.ball_geom not in (a, b):
        continue
      group = groups.get(b if a == handles.ball_geom else a)
      if group is not None:
        mujoco.mj_contactForce(m, d, i, force)
        loads[group] = loads.get(group, 0.0) + float(force[0])
    for foot, stat in stats.items():
      stat.update(time, loads.get((foot, True), 0.0), loads.get((foot, False), 0.0))
    mixed_steps += int(any(s.current_run for s in stats.values()))

  result = run_episode(model, handles, policy, cond, cfg, frame_hook=sample)
  if result.time_rewinds or result.nonfinite_steps or result.mujoco_warnings:
    raise RuntimeError(f"Simulation anomaly for seed {cfg.seed}")
  return {
    "seed": cfg.seed,
    "survived": result.survived,
    "failure_reason": result.failure_reason,
    "steps": steps,
    "same_foot_mixed_steps": mixed_steps,
    **{foot: stat.result(steps, cond.timestep) for foot, stat in stats.items()},
  }


def audit(policy_path: Path, seeds: int, seconds: float) -> dict:
  dt = conditions.MATCHED.control_dt
  if (
    seeds < 1
    or not math.isfinite(seconds)
    or seconds < dt
    or (abs(seconds - dt * round(seconds / dt)) > 1e-9)
  ):
    raise ValueError("Use at least one seed and a positive multiple of the control period")
  policy = OnnxPolicy(policy_path)
  payload = {
    **provenance(policy_path),
    "scope": "Native CPU, zero command, no training randomization, latency or pushes.",
    "scene_sha256": file_sha256(scene.TRAIN_SCENE_XML),
    "script_sha256": file_sha256(Path(__file__)),
    "threshold_N": THRESHOLD_N,
    "threshold_rule": "Both normal-force sums on the same foot strictly above threshold.",
    "sample_interval_s": conditions.MATCHED.timestep,
    "duration_cap_s": seconds,
    "cases": [],
  }
  for assigned in ("corners", "capsules"):
    for lifted in (True, False):
      params = _load(policy, assigned, lifted)
      rows = [_episode(policy, EpisodeConfig(seconds, seed), *params) for seed in range(seeds)]
      payload["cases"].append(
        {
          "assigned": assigned,
          "unused": "lifted" if lifted else "disabled",
          "condition": asdict(params[0]),
          "lift_m": INACTIVE_LIFT if lifted else 0.0,
          "survived": sum(e["survived"] for e in rows),
          "mixed_episodes": sum(e["same_foot_mixed_steps"] > 0 for e in rows),
          "mixed_steps": sum(e["same_foot_mixed_steps"] for e in rows),
          "steps": sum(e["steps"] for e in rows),
          "episodes": rows,
        }
      )
  return payload


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--seeds", type=int, default=8)
  parser.add_argument("--seconds", type=float, default=5)
  parser.add_argument("--out", type=Path)
  args = parser.parse_args()
  payload = audit(args.policy, args.seeds, args.seconds)
  text = json.dumps(payload, indent=2, allow_nan=False)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as fp:
      fp.write(text + "\n")
    for case in payload["cases"]:
      print(
        f"{case['assigned']} / unused {case['unused']}: "
        f"{case['mixed_episodes']}/{args.seeds} episodes with mixed load, "
        f"{case['mixed_steps']}/{case['steps']} physics steps"
      )
  else:
    print(text)


if __name__ == "__main__":
  main()
