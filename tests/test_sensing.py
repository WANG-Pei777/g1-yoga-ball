"""Regression tests for observation timing, contact parameters and the push schedule."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim2sim import conditions, sensing
from sim2sim.evaluate import PUSH_DURATION, push_episode
from sim2sim.policy import OnnxPolicy
from sim2sim.rollout import EpisodeConfig, _push_force, run_episode
from sim2sim.scene import MENAGERIE_G1_XML, load_scene
from sim2sim.sensing import SyncedState, read_signals

ROOT = Path(__file__).resolve().parents[1]
POLICY = OnnxPolicy(ROOT / "checkpoints/stand_v3b.onnx")
JOINTS = POLICY.spec.joint_names


def _moving_state(cond):
  """The robot a few physics steps into a fall: every derived quantity is changing."""
  model, handles = load_scene(JOINTS, cond)
  data = mujoco.MjData(model)
  data.qpos[handles.joint_qpos_adr] = POLICY.spec.default_joint_pos
  data.qvel[:] = np.random.default_rng(0).uniform(-1.0, 1.0, model.nv)
  for _ in range(5):
    mujoco.mj_step(model, data)
  return model, handles, data


def _signals(source, handles):
  zeros = np.zeros(POLICY.spec.num_joints)
  return read_signals(source, handles, POLICY.spec.default_joint_pos, zeros, np.zeros(3))


@pytest.mark.parametrize("name", ["nominal", "matched", "menagerie_model"])
def test_signals_match_a_full_forward_at_the_current_state(name):
  if name == "menagerie_model" and not MENAGERIE_G1_XML.exists():
    pytest.skip("Menagerie model not downloaded")
  model, handles, data = _moving_state(conditions.ALL[name])
  reference = mujoco.MjData(model)
  reference.qpos[:], reference.qvel[:] = data.qpos, data.qvel
  mujoco.mj_forward(model, reference)

  synced = _signals(SyncedState(model).update(data), handles)

  expected = _signals(reference, handles)
  np.testing.assert_allclose(synced.base_ang_vel, expected.base_ang_vel, atol=1e-12)
  np.testing.assert_allclose(synced.projected_gravity, expected.projected_gravity, atol=1e-12)
  # The bug this guards against: reading `data` directly is measurably wrong.
  stale = _signals(data, handles)
  assert np.abs(stale.base_ang_vel - expected.base_ang_vel).max() > 1e-3
  assert np.abs(stale.projected_gravity - expected.projected_gravity).max() > 1e-4


def test_refreshing_the_sensors_leaves_the_physics_untouched():
  model, _, data = _moving_state(conditions.NOMINAL)
  kind = mujoco.mjtState.mjSTATE_INTEGRATION
  before, after = np.zeros((2, mujoco.mj_stateSize(model, kind)))
  mujoco.mj_getState(model, data, before, kind)

  SyncedState(model).update(data)

  mujoco.mj_getState(model, data, after, kind)
  np.testing.assert_array_equal(before, after)


def test_rollout_feeds_the_policy_synchronized_signals(monkeypatch):
  """End to end: recompute what the policy should have seen from the qpos/qvel it was given."""
  model, handles = load_scene(JOINTS, conditions.NOMINAL)
  live = {}
  errors = []
  real_update = SyncedState.update

  def update(self, data):
    live["qpos"], live["qvel"] = data.qpos.copy(), data.qvel.copy()
    return real_update(self, data)

  class CheckedPolicy:
    spec = POLICY.spec

    def __call__(self, obs):
      reference = mujoco.MjData(model)
      reference.qpos[:], reference.qvel[:] = live["qpos"], live["qvel"]
      mujoco.mj_forward(model, reference)
      expected = _signals(reference, handles)
      errors.append(np.abs(obs[12:15] - expected.base_ang_vel).max())  # newest of 5 gyro frames
      errors.append(np.abs(obs[27:30] - expected.projected_gravity).max())
      return POLICY(obs)

  monkeypatch.setattr(sensing.SyncedState, "update", update)
  run_episode(model, handles, CheckedPolicy(), conditions.NOMINAL, EpisodeConfig(duration=1.0))

  assert len(errors) == 100
  assert max(errors) < 1e-9


def _ball_contacts(cond_name: str) -> dict[str, tuple]:
  """Parameters MuJoCo actually uses in the ball's contacts, by partner."""
  model, handles = load_scene(JOINTS, conditions.ALL[cond_name])
  found = {}

  def read(model, data, _time):
    for c in data.contact[: data.ncon]:
      if handles.ball_geom in (c.geom1, c.geom2):
        other = c.geom2 if c.geom1 == handles.ball_geom else c.geom1
        partner = "floor" if model.geom_type[other] == mujoco.mjtGeom.mjGEOM_PLANE else "foot"
        found.setdefault(partner, set()).add((round(float(c.solref[0]), 6), int(c.dim)))

  run_episode(model, handles, POLICY, conditions.ALL[cond_name], EpisodeConfig(duration=1.0), read)
  return found


def test_ball_soft_contact_softens_the_floor_side_only():
  assert _ball_contacts("nominal") == {"floor": {(0.02, 6)}, "foot": {(0.02, 3)}}
  assert _ball_contacts("ball_soft_contact") == {"floor": {(0.035, 6)}, "foot": {(0.02, 3)}}
  assert _ball_contacts("soft_sole_and_floor_contact") == {
    "floor": {(0.035, 6)}, "foot": {(0.05, 3)},
  }


def test_push_lasts_exactly_its_duration():
  cfg = push_episode(seed=3, force=100.0)
  model, handles = load_scene(JOINTS, conditions.NOMINAL)
  impulse = np.zeros(2)
  steps = 0

  def read(model, data, _time):
    nonlocal impulse, steps
    force = data.xfrc_applied[handles.torso_body, :2]
    impulse = impulse + force * model.opt.timestep
    steps += bool(np.any(force))

  run_episode(model, handles, POLICY, conditions.NOMINAL, cfg, read)

  assert steps == round(PUSH_DURATION / model.opt.timestep)
  assert np.linalg.norm(impulse) == pytest.approx(20.0)
  assert np.linalg.norm(_push_force(cfg.pushes, 5.1)) == pytest.approx(100.0)


def test_push_direction_is_independent_of_the_initial_pose():
  angles = [np.arctan2(*push_episode(s, 1.0).pushes[0].force_xy[::-1]) for s in range(200)]
  offsets = [np.random.default_rng(s).uniform(-0.04, 0.04) for s in range(200)]

  assert abs(np.corrcoef(angles, offsets)[0, 1]) < 0.2


def test_policy_interface_matches_training():
  spec = POLICY.spec
  assert POLICY.obs_dim == 480
  assert spec.observation_names == (
    "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command",
  )
  assert spec.history_lengths == (5,) * 6
  assert spec.num_joints == 29 == len(set(spec.joint_names))
  model, handles = load_scene(JOINTS, conditions.MATCHED)
  for i, name in enumerate(spec.joint_names):
    actuator = handles.actuator_ids[i]
    joint = model.actuator_trnid[actuator, 0]
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint).split("/")[-1] == name
    assert model.actuator_gainprm[actuator, 0] == pytest.approx(spec.stiffness[i], abs=1e-3)
    assert -model.actuator_biasprm[actuator, 2] == pytest.approx(spec.damping[i], abs=1e-3)


def test_torque_hook_sees_the_torque_mujoco_applies():
  model, handles = load_scene(JOINTS, conditions.NOMINAL)
  hooked, applied = [], []
  run_episode(
    model, handles, POLICY, conditions.NOMINAL, EpisodeConfig(duration=0.2),
    lambda _m, data, _t: applied.append(data.actuator_force[handles.actuator_ids].copy()),
    torque_hook=lambda requested, torque, velocity: hooked.append(torque.copy()),
  )

  assert len(hooked) == 100
  np.testing.assert_allclose(hooked, applied, atol=1e-12)


def test_monitor_flags_a_robot_that_left_the_ball():
  """Without motor torque the robot collapses: the diagnostics must notice."""
  model, handles = load_scene(JOINTS, conditions.NOMINAL)

  class LimpPolicy:
    spec = POLICY.spec

    def __call__(self, _obs):
      return np.full(POLICY.spec.num_joints, 3.0)

  result = run_episode(
    model, handles, LimpPolicy(), conditions.NOMINAL, EpisodeConfig(duration=5.0)
  )

  assert not result.survived
  assert result.foot_contact_fraction < 1.0
  assert result.max_pelvis_offset > 0.2
  assert result.mujoco_warnings == result.time_rewinds == result.nonfinite_steps == 0


def _requested_torques(cond_name: str, action: float) -> np.ndarray:
  cond = conditions.ALL[cond_name]
  model, handles = load_scene(JOINTS, cond)
  requested = []

  class ConstantPolicy:
    spec = POLICY.spec

    def __call__(self, _obs):
      return np.full(POLICY.spec.num_joints, action)

  run_episode(
    model, handles, ConstantPolicy(), cond, EpisodeConfig(duration=0.06),
    torque_hook=lambda torque, _applied, _velocity: requested.append(torque.copy()),
  )
  return np.array(requested)


@pytest.mark.parametrize(("cond_name", "delay_steps"), [("action_delay_10ms", 5), ("action_delay_20ms", 10)])
def test_delayed_actions_arrive_after_exactly_the_delay(cond_name, delay_steps):
  """Until the first action arrives, the motors hold the default pose (= action zero)."""
  delayed = _requested_torques(cond_name, action=1.0)
  default_pose = _requested_torques("nominal", action=0.0)

  np.testing.assert_array_equal(delayed[:delay_steps], default_pose[:delay_steps])
  assert np.abs(delayed[delay_steps] - default_pose[delay_steps]).max() > 1.0

def test_full_demo_impulses_and_survival():
  from sim2sim.record import _parse_push

  settings = ("12:100:0", "22:100:90", "32:100:180", "42:100:270", "52:100:45")
  pushes = tuple(_parse_push(setting) for setting in settings)
  model, handles = load_scene(JOINTS, conditions.NOMINAL)
  forces = []

  def read(model, data, _time):
    forces.append(data.xfrc_applied[handles.torso_body, :2].copy())

  result = run_episode(
    model, handles, POLICY, conditions.NOMINAL, EpisodeConfig(duration=60, seed=0, pushes=pushes), read
  )
  assert result.survived and result.survival_time == pytest.approx(60)
  dt = model.opt.timestep
  forces = np.asarray(forces)
  active = np.flatnonzero(np.linalg.norm(forces, axis=1))
  windows = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
  assert len(windows) == 5
  for push, indices in zip(pushes, windows, strict=True):
    assert 0 <= indices[0] * dt - push.start_time <= dt + 1e-9
    assert len(indices) * dt == pytest.approx(0.2)
    np.testing.assert_allclose(forces[indices].sum(axis=0) * dt, np.array(push.force_xy) * 0.2)
