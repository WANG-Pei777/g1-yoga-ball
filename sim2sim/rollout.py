"""One closed-loop episode of the policy in native MuJoCo."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from sim2sim.monitor import EpisodeMonitor, MonitorResult
from sim2sim.observation import ObservationBuilder
from sim2sim.policy import OnnxPolicy
from sim2sim.scene import GRAVITY_DIRECTION, PhysicsCondition, SceneHandles
from sim2sim.sensing import SyncedState, quat_rotate_inverse, read_signals

# Failure criteria, identical to the training terminations. Like training, they are checked on
# the body poses mj_step leaves behind, i.e. one physics step old. mjlab documents this lag as
# intentional; only the observations are refreshed (see sensing.py).
MIN_PELVIS_HEIGHT_ABOVE_BALL = 0.45  # [m]
MAX_TILT = np.radians(60.0)
PELVIS_STAND_HEIGHT = 0.76  # [m]
SETTLE_TIME = 0.0  # [s]


@dataclass(frozen=True)
class Push:
  """A horizontal force on the torso, held for ``duration`` seconds."""

  start_time: float
  duration: float
  force_xy: tuple[float, float]


@dataclass(frozen=True)
class EpisodeConfig:
  duration: float = 30.0
  seed: int = 0
  command: tuple[float, float, float] = (0.0, 0.0, 0.0)
  pushes: tuple[Push, ...] = ()
  # Optional (start_time, command) pairs that override `command` from start_time onwards.
  command_schedule: tuple[tuple[float, tuple[float, float, float]], ...] = ()
  init_xy_offset: float = 0.04  # Robot starts up to this far off the ball centre [m].
  init_joint_noise: float = 0.05  # [rad]


@dataclass(frozen=True)
class EpisodeResult(MonitorResult):
  survived: bool
  survival_time: float
  failure_reason: str
  ball_travel: float  # Path length of the ball centre [m].
  ball_displacement: float  # Net displacement of the ball centre [m].
  mean_tilt_deg: float
  max_tilt_deg: float
  mean_abs_torque: float
  mean_velocity_xy: tuple[float, float]
  max_ball_excursion: float  # Farthest the ball centre got from its start [m].
  mean_ball_speed: float  # Path length / time [m/s].
  # Mean pelvis velocity in the robot's own heading frame (what a velocity command asks for).
  mean_heading_velocity_xy: tuple[float, float]


FrameHook = Callable[[mujoco.MjModel, mujoco.MjData, float], None]
# (requested torque, applied torque, joint velocity), policy joint order, before every physics
# step. The requested torque is the PD output before the motor limit. Explicit PD only.
TorqueHook = Callable[[np.ndarray, np.ndarray, np.ndarray], None]


def _to_heading_frame(quat_wxyz: np.ndarray, vec_xy: np.ndarray) -> np.ndarray:
  """Rotate a world-frame planar vector into the frame aligned with the robot's yaw."""
  w, x, y, z = quat_wxyz
  yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
  cos, sin = np.cos(yaw), np.sin(yaw)
  return np.array([cos * vec_xy[0] + sin * vec_xy[1], -sin * vec_xy[0] + cos * vec_xy[1]])


def _reset_state(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  handles: SceneHandles,
  default_joint_pos: np.ndarray,
  cfg: EpisodeConfig,
  rng: np.random.Generator,
) -> None:
  mujoco.mj_resetData(model, data)
  radius = handles.ball_radius
  ball_adr = model.jnt_qposadr[model.body_jntadr[handles.ball_body]]
  root_adr = model.jnt_qposadr[model.body_jntadr[handles.pelvis_body]]
  data.qpos[ball_adr : ball_adr + 3] = (0.0, 0.0, radius)
  data.qpos[ball_adr + 3 : ball_adr + 7] = (1.0, 0.0, 0.0, 0.0)

  offset = rng.uniform(-cfg.init_xy_offset, cfg.init_xy_offset, size=2)
  yaw = rng.uniform(-np.pi, np.pi)
  data.qpos[root_adr : root_adr + 3] = (offset[0], offset[1], 2 * radius + PELVIS_STAND_HEIGHT + 0.01)
  data.qpos[root_adr + 3 : root_adr + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
  noise = rng.uniform(-cfg.init_joint_noise, cfg.init_joint_noise, size=default_joint_pos.shape)
  data.qpos[handles.joint_qpos_adr] = default_joint_pos + noise
  mujoco.mj_forward(model, data)


def _tilt(data: mujoco.MjData, handles: SceneHandles) -> float:
  gravity_b = quat_rotate_inverse(data.xquat[handles.pelvis_body], GRAVITY_DIRECTION)
  return float(np.arccos(np.clip(-gravity_b[2], -1.0, 1.0)))


def _failure(data: mujoco.MjData, handles: SceneHandles) -> str:
  ball_top = data.xpos[handles.ball_body, 2] + handles.ball_radius
  if data.xpos[handles.pelvis_body, 2] < ball_top + MIN_PELVIS_HEIGHT_ABOVE_BALL:
    return "fell_off_ball"
  if _tilt(data, handles) > MAX_TILT:
    return "tipped_over"
  if not np.all(np.isfinite(data.qpos)):
    return "simulation_diverged"
  return ""


def _command_at(cfg: EpisodeConfig, time: float) -> np.ndarray:
  command = cfg.command
  for start_time, scheduled in sorted(cfg.command_schedule):
    if time >= start_time:
      command = scheduled
  return np.asarray(command, dtype=np.float64)


def _push_force(pushes: tuple[Push, ...], time: float) -> np.ndarray:
  force = np.zeros(3)
  for push in pushes:
    if push.start_time <= time < push.start_time + push.duration:
      force[:2] += push.force_xy
  return force


def run_episode(
  model: mujoco.MjModel,
  handles: SceneHandles,
  policy: OnnxPolicy,
  cond: PhysicsCondition,
  cfg: EpisodeConfig,
  frame_hook: FrameHook | None = None,
  *,
  torque_hook: TorqueHook | None = None,
  command_source: Callable[[np.ndarray, np.ndarray, float], np.ndarray] | None = None,
) -> EpisodeResult:
  spec = policy.spec
  rng = np.random.default_rng(cfg.seed)
  data = mujoco.MjData(model)
  _reset_state(model, data, handles, spec.default_joint_pos, cfg, rng)
  if torque_hook is not None and not cond.explicit_pd:
    raise ValueError("torque_hook needs a condition with explicit_pd")
  synced_state = SyncedState(model)
  monitor = EpisodeMonitor(model, handles)

  builder = ObservationBuilder(
    spec.observation_names, spec.history_lengths, noise_scale=cond.obs_noise_scale, rng=rng
  )
  kp = spec.stiffness * cond.kp_scale
  kd = spec.damping * cond.kd_scale
  if not np.all(model.actuator_forcelimited[handles.actuator_ids]):
    raise ValueError("Every actuated joint needs a force range: it is used as the motor torque limit")
  torque_limit = np.abs(model.actuator_forcerange[handles.actuator_ids]).min(axis=1)
  last_action = np.zeros(spec.num_joints)
  delay_steps = round(cond.action_delay_s / cond.timestep)
  target_queue: deque[np.ndarray] = deque(
    [spec.default_joint_pos.copy()] * (delay_steps + 1), maxlen=delay_steps + 1
  )

  ball_start = data.xpos[handles.ball_body, :2].copy()
  ball_prev = ball_start.copy()
  ball_travel = 0.0
  max_excursion = 0.0
  pelvis_prev = data.xpos[handles.pelvis_body, :2].copy()
  heading_displacement = np.zeros(2)
  tilts: list[float] = []
  torques: list[float] = []
  failure = ""
  num_control_steps = round(cfg.duration / cond.control_dt)

  for _ in range(num_control_steps):
    synced = synced_state.update(data)
    if command_source is None:
      command = _command_at(cfg, data.time)
    else:
      command = command_source(
        synced.xpos[handles.pelvis_body, :2], synced.xquat[handles.pelvis_body], cond.control_dt
      )
    obs = builder(read_signals(synced, handles, spec.default_joint_pos, last_action, command))
    last_action = np.asarray(policy(obs), dtype=np.float64)
    target = spec.default_joint_pos + spec.action_scale * last_action

    for _ in range(cond.decimation):
      target_queue.append(target)
      active_target = target_queue[0]
      if cond.explicit_pd:
        q = data.qpos[handles.joint_qpos_adr]
        qd = data.qvel[handles.joint_dof_adr]
        requested = kp * (active_target - q) - kd * qd
        torque = np.clip(requested, -torque_limit, torque_limit)
        data.ctrl[handles.actuator_ids] = torque
        if torque_hook is not None:
          torque_hook(requested, torque, qd)
      else:
        data.ctrl[handles.actuator_ids] = active_target
      data.xfrc_applied[handles.torso_body, :3] = _push_force(cfg.pushes, data.time)
      mujoco.mj_step(model, data)
      monitor.update(data)
      if frame_hook is not None:
        frame_hook(model, data, data.time)

    ball_now = data.xpos[handles.ball_body, :2].copy()
    ball_travel += float(np.linalg.norm(ball_now - ball_prev))
    ball_prev = ball_now
    max_excursion = max(max_excursion, float(np.linalg.norm(ball_now - ball_start)))
    pelvis_now = data.xpos[handles.pelvis_body, :2].copy()
    heading_displacement += _to_heading_frame(data.xquat[handles.pelvis_body], pelvis_now - pelvis_prev)
    pelvis_prev = pelvis_now
    tilts.append(_tilt(data, handles))
    torques.append(float(np.mean(np.abs(data.actuator_force[handles.actuator_ids]))))
    failure = _failure(data, handles)
    if failure:
      break

  elapsed = max(data.time, 1e-9)
  net = data.xpos[handles.ball_body, :2] - ball_start
  return EpisodeResult(
    **vars(monitor.result(data)),
    survived=not failure,
    survival_time=float(data.time),
    failure_reason=failure,
    ball_travel=ball_travel,
    ball_displacement=float(np.linalg.norm(net)),
    mean_tilt_deg=float(np.degrees(np.mean(tilts))),
    max_tilt_deg=float(np.degrees(np.max(tilts))),
    mean_abs_torque=float(np.mean(torques)),
    mean_velocity_xy=(float(net[0] / elapsed), float(net[1] / elapsed)),
    max_ball_excursion=max_excursion,
    mean_ball_speed=ball_travel / elapsed,
    mean_heading_velocity_xy=(
      float(heading_displacement[0] / elapsed),
      float(heading_displacement[1] / elapsed),
    ),
  )
