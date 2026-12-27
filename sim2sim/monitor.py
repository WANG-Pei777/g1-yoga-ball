"""Diagnostics recorded next to the pass/fail result. None of them changes the verdict.

They answer "could an episode count as a success although something odd happened?":
the robot leaving the ball for a while, leaning on it with something other than its feet,
or MuJoCo reporting numerical trouble (it then resets the state silently).
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from sim2sim.scene import SceneHandles

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


@dataclass(frozen=True)
class MonitorResult:
  longest_airborne_s: float  # Longest stretch with neither foot touching the ball.
  foot_contact_fraction: float  # Share of time with at least one foot on the ball.
  other_contact_s: float  # Time any other part of the robot touched the ball or the floor.
  max_pelvis_offset: float  # Largest horizontal distance pelvis to ball centre [m].
  mean_foot_penetration_mm: float  # Mean contact overlap of the soles with the ball.
  mujoco_warnings: int
  time_rewinds: int  # MuJoCo resets the clock when it auto-resets a diverged simulation.
  nonfinite_steps: int


def _body_matches(model: mujoco.MjModel, body: int, name: str) -> bool:
  full = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
  return full.split("/")[-1] == name


class EpisodeMonitor:
  """Call ``update`` after every physics step."""

  def __init__(self, model: mujoco.MjModel, handles: SceneHandles):
    self._handles = handles
    self._dt = model.opt.timestep
    root = model.body_rootid[handles.pelvis_body]
    is_robot = model.body_rootid[model.geom_bodyid] == root
    is_foot = np.array(
      [any(_body_matches(model, b, n) for n in FOOT_BODIES) for b in model.geom_bodyid]
    )
    self._foot = is_foot
    self._other = is_robot & ~is_foot
    self._ball = np.arange(model.ngeom) == handles.ball_geom
    self._surface = self._ball | (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    self._steps = self._foot_steps = self._other_steps = 0
    self._airborne = self._longest_airborne = 0
    self._offset = 0.0
    self._penetration_sum, self._penetration_count = 0.0, 0
    self._rewinds = self._nonfinite = 0
    self._last_time = -np.inf

  def update(self, data: mujoco.MjData) -> None:
    self._steps += 1
    self._rewinds += int(data.time <= self._last_time)
    self._last_time = data.time
    self._nonfinite += int(not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()))

    pairs = data.contact.geom
    a, b = pairs[:, 0], pairs[:, 1]
    foot = (self._foot[a] & self._ball[b]) | (self._foot[b] & self._ball[a])
    self._other_steps += int(
      ((self._other[a] & self._surface[b]) | (self._other[b] & self._surface[a])).any()
    )
    if foot.any():
      self._foot_steps += 1
      self._airborne = 0
      depth = -data.contact.dist[foot]
      self._penetration_sum += float(depth.sum())
      self._penetration_count += len(depth)
    else:
      self._airborne += 1
      self._longest_airborne = max(self._longest_airborne, self._airborne)

    h = self._handles
    offset = data.xpos[h.pelvis_body, :2] - data.xpos[h.ball_body, :2]
    self._offset = max(self._offset, float(np.hypot(*offset)))

  def result(self, data: mujoco.MjData) -> MonitorResult:
    return MonitorResult(
      longest_airborne_s=self._longest_airborne * self._dt,
      foot_contact_fraction=self._foot_steps / max(self._steps, 1),
      other_contact_s=self._other_steps * self._dt,
      max_pelvis_offset=self._offset,
      mean_foot_penetration_mm=1000.0 * self._penetration_sum / max(self._penetration_count, 1),
      mujoco_warnings=int(sum(w.number for w in data.warning)),
      time_rewinds=self._rewinds,
      nonfinite_steps=self._nonfinite,
    )
