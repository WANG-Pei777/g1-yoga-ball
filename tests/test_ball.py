import mujoco
import pytest

from g1_yoga_ball.ball import BALL_MASS, BALL_RADIUS, get_ball_spec, thin_shell_inertia


def test_ball_is_a_hollow_sphere_with_rolling_friction():
  model = get_ball_spec().compile()

  assert model.body_mass[1] == pytest.approx(BALL_MASS)
  assert model.body_inertia[1, 0] == pytest.approx(thin_shell_inertia(BALL_MASS, BALL_RADIUS))
  assert model.geom_condim[0] == 6
  assert model.geom_type[0] == mujoco.mjtGeom.mjGEOM_SPHERE
