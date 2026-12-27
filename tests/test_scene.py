import pytest

from sim2sim.scene import PhysicsCondition


def test_decimation_from_timestep():
  assert PhysicsCondition(timestep=0.002, control_dt=0.02).decimation == 10
  assert PhysicsCondition(timestep=0.005, control_dt=0.02).decimation == 4


def test_incompatible_timestep_is_rejected():
  with pytest.raises(ValueError, match="multiple"):
    _ = PhysicsCondition(timestep=0.003, control_dt=0.02).decimation


def test_heading_frame_rotation():
  import numpy as np

  from sim2sim.rollout import _to_heading_frame

  facing_left = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])  # yaw = +90 deg

  result = _to_heading_frame(facing_left, np.array([0.0, 1.0]))  # moving along world +y

  np.testing.assert_allclose(result, [1.0, 0.0], atol=1e-9)  # = straight ahead for the robot


def _settled_foot_contacts(foot_contact: str) -> set[str]:
  """Names of the robot geoms touching the ball after dropping the robot onto it."""
  import mujoco

  from sim2sim.scene import TRAIN_SCENE_XML, load_train_model

  if not TRAIN_SCENE_XML.exists():
    pytest.skip("exported scene not present")
  model = load_train_model(foot_contact)
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball/ball_geom")
  touching: set[str] = set()
  for _ in range(150):  # 0.75 s of free fall onto the ball with motors holding the pose
    mujoco.mj_step(model, data)
    for c in data.contact[: data.ncon]:
      if ball in (c.geom1, c.geom2):
        other = c.geom2 if c.geom1 == ball else c.geom1
        touching.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or "")
  return {name for name in touching if name.startswith("robot/")}


@pytest.mark.parametrize("foot_contact", ["capsules", "raised_capsules"])
def test_capsule_modes_touch_the_ball_with_capsules_only(foot_contact):
  touching = _settled_foot_contacts(foot_contact)

  assert touching, "the feet never touched the ball"
  assert all("_collision" in name and "foot" in name for name in touching), touching


def test_corner_mode_touches_the_ball_with_corner_spheres_only():
  """Native corner mode must disable the capsule contacts in either exported scene."""
  touching = _settled_foot_contacts("corners")

  assert touching, "the feet never touched the ball"
  assert all("foot_corner" in name for name in touching), touching


@pytest.mark.parametrize("foot_contact", ["capsules", "raised_capsules", "corners"])
def test_foot_geoms_cause_no_self_contacts_at_rest(foot_contact):
  """Regression: lifting foot geoms too far made them collide with the ankle."""
  import mujoco

  from sim2sim.scene import TRAIN_SCENE_XML, load_train_model

  if not TRAIN_SCENE_XML.exists():
    pytest.skip("exported scene not present")
  model = load_train_model(foot_contact)
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)  # Robot in its default pose, hovering above the ball.

  mujoco.mj_forward(model, data)

  def name(geom_id: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""

  self_contacts = [
    (name(c.geom1), name(c.geom2))
    for c in data.contact[: data.ncon]
    if name(c.geom1).startswith("robot/") and name(c.geom2).startswith("robot/")
  ]
  assert self_contacts == []


def test_command_schedule_switches_at_given_times():
  import numpy as np

  from sim2sim.rollout import EpisodeConfig, _command_at

  cfg = EpisodeConfig(command_schedule=((5.0, (0.2, 0.0, 0.0)), (10.0, (0.0, 0.0, 0.0))))

  np.testing.assert_array_equal(_command_at(cfg, 1.0), [0.0, 0.0, 0.0])
  np.testing.assert_array_equal(_command_at(cfg, 7.0), [0.2, 0.0, 0.0])
  np.testing.assert_array_equal(_command_at(cfg, 12.0), [0.0, 0.0, 0.0])
