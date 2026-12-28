"""Test stand_v3b against hardware effects that its training did not cover. CPU only, no training.

uv run --locked python -m scripts.check_hardware_gaps --workers 4 --out runs/hardware_gaps.json

Every case changes the archived standard condition and reuses seeds 0-99:
  tilt      the measured gravity direction is off by a fixed angle, about one random horizontal
            body axis per episode, as with a misaligned or drifting attitude estimate
  friction  joint friction published by Unitree for each motor type, doubled for the ankles and the
            waist roll/pitch, which two motors drive together (training: 0-0.3 N m)
  limits    knee and hip roll limited to 90 N m, ankles and waist roll/pitch to 35 N m
  delay     joint targets arrive 20 ms late
  stall     at 5 s the policy stops for a while and the joints hold the last target
  no_policy the network output is replaced by zeros, so the joints hold the default pose
"""

import argparse
import copy
import functools
import json
import multiprocessing as mp
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean

import numpy as np

from sim2sim import conditions
from sim2sim.evaluate import STAND_DURATION, _policy, _scene, push_episode
from sim2sim.policy import OnnxPolicy
from sim2sim.provenance import file_sha256, provenance
from sim2sim.rollout import EpisodeConfig, run_episode
from sim2sim.scene import REPO_ROOT

POLICY = REPO_ROOT / "checkpoints/stand_v3b.onnx"
SEEDS = range(100)
AXIS_SEED_OFFSET = 777_000  # Own random stream, so initial states and pushes stay paired.
STALL_START_S, STALL_EPISODE_S = 5.0, 15.0
RL_LAB = "https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
SOURCES = {
  "friction": f"{RL_LAB}/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py",
  "knee_limit": "https://www.unitree.com/g1/ (90 N m for G1, 120 N m for G1 EDU)",
  "ankle_limit": "https://github.com/unitreerobotics/unitree_ros/blob/"
                 "7c40519e02d7dd16c06b25fe3fa3b67fdeb7cd74/robots/g1_description/g1_29dof_rev_1_0.urdf",
}
# Joint name parts -> (dry friction [N m], viscous friction [N m s/rad], lower torque limit [N m] or None).
MOTORS = (
  (("hip_pitch", "hip_yaw", "waist_yaw"), (1.6, 0.16, None)),
  (("hip_roll", "knee"), (2.4, 0.24, 90.0)),
  (("ankle", "waist_roll", "waist_pitch"), (1.2, 0.12, 35.0)),
  (("shoulder", "elbow", "wrist"), (0.6, 0.06, None)),
)


@dataclass(frozen=True)
class Case:
  push_n: float = 0.0
  tilt_deg: float = 0.0
  friction: bool = False
  limits: bool = False
  delay_s: float = 0.0
  stall_s: float = 0.0
  use_policy: bool = True


COMBINED = Case(tilt_deg=2.0, friction=True, limits=True, delay_s=0.02)
CASES = {
  "stand": Case(),
  "stand_no_policy": Case(use_policy=False),
  **{f"stand_tilt_{d}deg": Case(tilt_deg=d) for d in (1, 2, 3, 4, 5)},
  "stand_friction": Case(friction=True),
  "stand_combined": COMBINED,
  "push100": Case(push_n=100.0),
  "push100_limits": Case(push_n=100.0, limits=True),
  "push100_friction": Case(push_n=100.0, friction=True),
  "push100_tilt_2deg": Case(push_n=100.0, tilt_deg=2.0),
  "push100_delay_20ms": Case(push_n=100.0, delay_s=0.02),
  "push100_combined": replace(COMBINED, push_n=100.0),
  **{f"stall_{ms}ms": Case(stall_s=ms / 1000) for ms in (100, 200, 300, 400)},
}


def motor(joint: str) -> tuple[float, float, float | None]:
  matches = [values for parts, values in MOTORS if any(p in joint for p in parts)]
  if len(matches) != 1:
    raise ValueError(f"{joint} matches {len(matches)} motor types")
  return matches[0]


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
  x, y, z = axis
  cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
  return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


class FaultyPolicy:
  """Wraps the policy, one instance per episode: tilted gravity input, a pause, or no network."""

  def __init__(self, policy: OnnxPolicy, case: Case, seed: int, control_dt: float):
    self.spec = policy.spec
    self._policy, self._case, self._dt = policy, case, control_dt
    heading = np.random.default_rng(AXIS_SEED_OFFSET + seed).uniform(-np.pi, np.pi)
    axis = np.array([np.cos(heading), np.sin(heading), 0.0])
    self._rotation = rotation(axis, np.radians(case.tilt_deg))
    self._gravity = self._gravity_block()
    self._step, self._last = 0, np.zeros(self.spec.num_joints)

  def _gravity_block(self) -> slice:
    joints = self.spec.num_joints
    widths = {"base_ang_vel": 3, "projected_gravity": 3, "command": 3,
              "joint_pos": joints, "joint_vel": joints, "actions": joints}
    start = 0
    for name, history in zip(self.spec.observation_names, self.spec.history_lengths, strict=True):
      end = start + widths[name] * max(1, history)
      if name == "projected_gravity":
        return slice(start, end)
      start = end
    raise ValueError("The policy has no gravity input")

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    time = self._step * self._dt
    self._step += 1
    if not self._case.use_policy or STALL_START_S <= time + 1e-9 < STALL_START_S + self._case.stall_s:
      return self._last
    measured = obs.copy()
    if self._case.tilt_deg:
      measured[self._gravity] = (obs[self._gravity].reshape(-1, 3) @ self._rotation.T).ravel()
    self._last = self._policy(measured)
    return self._last


@functools.lru_cache(maxsize=4)
def scene(friction: bool, limits: bool):
  """The standard scene, or a changed copy. The cached original stays untouched."""
  original, handles = _scene(str(POLICY), conditions.NOMINAL)
  model = copy.copy(original)
  for joint, dof, actuator in zip(
    _policy(str(POLICY)).spec.joint_names, handles.joint_dof_adr, handles.actuator_ids, strict=True
  ):
    dry, viscous, limit = motor(joint)
    if friction:
      model.dof_frictionloss[dof], model.dof_damping[dof] = dry, viscous
    if limits and limit is not None:
      model.actuator_forcerange[actuator] = (-limit, limit)
  return model, handles


def run_trial(name: str, seed: int) -> dict:
  case = CASES[name]
  condition = replace(conditions.NOMINAL, name=name, action_delay_s=case.delay_s)
  model, handles = scene(case.friction, case.limits)
  if case.push_n:
    episode = push_episode(seed, case.push_n)
  else:
    episode = EpisodeConfig(STALL_EPISODE_S if case.stall_s else STAND_DURATION, seed)
  policy = FaultyPolicy(_policy(str(POLICY)), case, seed, condition.control_dt)
  result = run_episode(model, handles, policy, condition, episode)
  if result.mujoco_warnings or result.nonfinite_steps or result.time_rewinds:
    raise RuntimeError(f"Numerical anomaly in {name}, seed {seed}")
  return {"case": name, "seed": seed, "duration_cap": episode.duration, **asdict(result)}


def summarize(rows: list[dict]) -> dict:
  groups = {name: [r for r in rows if r["case"] == name] for name in CASES}
  return {
    name: {
      "episodes": len(group),
      "survived": sum(r["survived"] for r in group),
      "within_1m": sum(r["survived"] and r["max_ball_excursion"] <= 1 for r in group),
      "mean_survival_time": fmean(r["survival_time"] for r in group),
      "mean_max_ball_excursion": fmean(r["max_ball_excursion"] for r in group),
      "max_tilt_deg": max(r["max_tilt_deg"] for r in group),
    }
    for name, group in groups.items()
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.workers < 1 or args.out.exists():
    parser.error("Use a positive worker count and a new output path")
  origin = provenance(POLICY)
  jobs = [(name, seed) for name in CASES for seed in SEEDS]
  with mp.get_context("spawn").Pool(args.workers) as pool:
    rows = pool.starmap(run_trial, jobs, chunksize=4)
  result = {
    **origin, "script_sha256": file_sha256(Path(__file__)), "sources": SOURCES,
    "motors": [{"joints": parts, "dry_nm": v[0], "viscous_nms_per_rad": v[1], "limit_nm": v[2]}
               for parts, v in MOTORS],
    "seeds": [SEEDS.start, SEEDS.stop - 1], "cases": {name: asdict(case) for name, case in CASES.items()},
    "summary": summarize(rows), "episodes": rows,
  }
  text = json.dumps(result, indent=1, allow_nan=False)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  with args.out.open("x") as out:
    out.write(text + "\n")
  for name, stats in result["summary"].items():
    print(name, stats)


if __name__ == "__main__":
  main()
