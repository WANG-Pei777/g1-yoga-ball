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


@pytest.mark.parametrize("foot_contact", ["capsules", "corners"])
def test_inactive_foot_geoms_cause_no_contacts_at_rest(foot_contact):
  """Regression: lifting the unused foot geoms too far made them collide with the ankle."""
  import mujoco

  from sim2sim.scene import TRAIN_SCENE_XML, _select_foot_contact

  if not TRAIN_SCENE_XML.exists():
    pytest.skip("exported scene not present")
  model = mujoco.MjModel.from_xml_path(str(TRAIN_SCENE_XML))
  _select_foot_contact(model, foot_contact)
  data = mujoco.MjData(model)

  mujoco.mj_forward(model, data)  # Robot in its default pose, hovering above the ball.

  robot_contacts = [
    c for c in data.contact[: data.ncon]
    if "robot/" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or "")
  ]
  assert robot_contacts == []
