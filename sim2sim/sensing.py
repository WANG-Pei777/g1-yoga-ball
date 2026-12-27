"""Reads the policy's sensor signals from a simulation state, all at the same instant.

``mj_step`` computes positions, velocities and sensors first and integrates last. When it
returns, ``qpos``/``qvel`` are at time t but ``xpos``, ``xquat``, ``cvel`` and ``sensordata``
still describe t - dt. Training does not see that lag: mjlab calls ``sim.forward()`` before
it computes observations (ManagerBasedRlEnv.step, commit 8bb2bc9).

Calling ``mj_forward`` on the simulation itself would refresh them, but it also rewrites
``qacc`` and the solver's warm start, and so changes the next step slightly. Here the derived
quantities are recomputed in a second ``MjData`` instead: the physics is not touched at all.
"""

import mujoco
import numpy as np

from sim2sim.observation import RawSignals
from sim2sim.scene import GRAVITY_DIRECTION, SceneHandles

# Recorded in every result file, so results from before and after the fix cannot be mixed up.
OBSERVATION_SYNC = "derived quantities recomputed at the current qpos/qvel (separate MjData)"


def quat_rotate_inverse(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
  out = np.zeros(3)
  inv = np.zeros(4)
  mujoco.mju_negQuat(inv, quat_wxyz)
  mujoco.mju_rotVecQuat(out, vec, inv)
  return out


class SyncedState:
  """Body poses and velocity sensors evaluated at the current ``qpos``/``qvel``."""

  def __init__(self, model: mujoco.MjModel):
    self._model = model
    self._data = mujoco.MjData(model)

  def update(self, data: mujoco.MjData) -> mujoco.MjData:
    """Return a private MjData whose xpos, xquat and gyro match ``data.qpos``/``data.qvel``."""
    model, synced = self._model, self._data
    synced.time = data.time
    synced.qpos[:] = data.qpos
    synced.qvel[:] = data.qvel
    # The kinematic part of mj_forward: enough for poses and the gyro, without contacts or
    # constraint forces. tests/test_sensing.py checks it against a full mj_forward.
    mujoco.mj_kinematics(model, synced)
    mujoco.mj_comPos(model, synced)
    mujoco.mj_comVel(model, synced)
    mujoco.mj_sensorVel(model, synced)
    return synced


def read_signals(
  synced: mujoco.MjData,
  handles: SceneHandles,
  default_joint_pos: np.ndarray,
  last_action: np.ndarray,
  command: np.ndarray,
) -> RawSignals:
  """Everything the policy may see. ``synced`` must come from ``SyncedState.update``."""
  return RawSignals(
    base_ang_vel=synced.sensordata[handles.gyro_adr : handles.gyro_adr + 3].copy(),
    projected_gravity=quat_rotate_inverse(synced.xquat[handles.pelvis_body], GRAVITY_DIRECTION),
    joint_pos=synced.qpos[handles.joint_qpos_adr] - default_joint_pos,
    joint_vel=synced.qvel[handles.joint_dof_adr].copy(),
    actions=last_action.copy(),
    command=np.array(command, dtype=np.float64),
  )
