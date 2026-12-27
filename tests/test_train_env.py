"""The training model itself (needs the `train` extra: skipped in the light install)."""

import re

import pytest

from sim2sim.feet import CAPSULE_GEOM_REGEX, CORNER_GEOM_REGEX, INACTIVE_LIFT

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mjlab")


BALL_GEOM = "ball/ball_geom"
# This tests the initial landing. Zero-action G1 subsequently falls and can touch the
# lifted sole as it tips. scripts/audit_feet.py measures dynamic overlap separately.
LANDING_SECONDS = 0.5


def _training_model():
  from mjlab.scene import Scene
  from mjlab.tasks.registry import load_env_cfg

  import g1_yoga_ball

  env_cfg = load_env_cfg(g1_yoga_ball.STAND_TASK_ID)
  model = Scene(env_cfg.scene, device="cpu").compile()
  # mjlab normally does this in Simulation.__init__, after Scene.compile().
  env_cfg.sim.mujoco.apply(model)
  assert model.opt.timestep == pytest.approx(0.005)
  assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  assert (model.opt.iterations, model.opt.ls_iterations) == (10, 20)
  return model


def _geom_ids(model, regex: str) -> list[int]:
  pattern = re.compile(regex)
  names = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom))
  return [g for g, name in enumerate(names) if pattern.match(name.split("/")[-1])]


def _contacts_while_settling(model, lifted: list[int]) -> tuple[set[int], set[tuple[int, int]]]:
  """Apply the foot-model event to one environment, drop the robot on the ball.

  Returns the robot geoms that touched the ball and the robot-robot contact pairs.
  """
  model.geom_pos[lifted, 2] += INACTIVE_LIFT
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
  robot = {
    g
    for g in range(model.ngeom)
    if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("robot/")
  }
  on_ball: set[int] = set()
  self_pairs: set[tuple[int, int]] = set()
  for _ in range(round(LANDING_SECONDS / model.opt.timestep)):
    mujoco.mj_step(model, data)
    for c in data.contact[: data.ncon]:
      if ball in (c.geom1, c.geom2):
        on_ball.add(c.geom2 if c.geom1 == ball else c.geom1)
      elif c.geom1 in robot and c.geom2 in robot:
        self_pairs.add((c.geom1, c.geom2))
  assert data.time == pytest.approx(LANDING_SECONDS)
  return on_ball & robot, self_pairs


def test_corner_spheres_are_collidable_in_the_training_model():
  """Regression: mjlab's CollisionCfg used to switch the corner spheres off."""
  model = _training_model()
  corners = _geom_ids(model, CORNER_GEOM_REGEX)

  assert len(corners) == 8
  assert len(_geom_ids(model, CAPSULE_GEOM_REGEX)) == 14
  assert (model.geom_contype[corners] == 1).all()
  assert (model.geom_conaffinity[corners] == 1).all()
  assert (model.geom_condim[corners] == 3).all()


def test_corner_environment_lands_on_corner_spheres_only():
  model = _training_model()
  corners, capsules = _geom_ids(model, CORNER_GEOM_REGEX), _geom_ids(model, CAPSULE_GEOM_REGEX)

  on_ball, self_pairs = _contacts_while_settling(model, lifted=capsules)

  assert on_ball and on_ball <= set(corners), on_ball
  assert not [p for p in self_pairs if set(p) & set(corners + capsules)], self_pairs


def test_capsule_environment_lands_on_capsules_only():
  model = _training_model()
  corners, capsules = _geom_ids(model, CORNER_GEOM_REGEX), _geom_ids(model, CAPSULE_GEOM_REGEX)

  on_ball, self_pairs = _contacts_while_settling(model, lifted=corners)

  assert on_ball and on_ball <= set(capsules), on_ball
  assert not [p for p in self_pairs if set(p) & set(corners + capsules)], self_pairs
