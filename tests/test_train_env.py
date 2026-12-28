"""The training model itself (needs the `train` extra: skipped in the light install).

These tests run native MuJoCo on the CPU with the training solver settings and zero
action. They distinguish initial landing from later contact as the robot tips over.
They do not establish contact rates for MuJoCo-Warp on the GPU or a running policy.

CPU sample (MuJoCo 3.16, 5 ms, implicitfast, 10/20 iterations, zero action).
Times label the end of each mj_step. Contacts are computed at the start of the step.

  mode      touchdown  first contact outside the assigned set
  corners   0.060 s    0.660 s  raised capsule left_foot3 (mixed contact, robot tipping)
  capsules  0.060 s    0.820 s  thighs

The landing checks stop at 0.5 s. The longer trace also measures if both sole
sets touch the ball on the same foot in the same step. This is a geometric check.
"""

import re
from dataclasses import dataclass

import pytest

from sim2sim.feet import CAPSULE_GEOM_REGEX, CORNER_GEOM_REGEX, INACTIVE_LIFT

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mjlab")

BALL_GEOM = "ball/ball_geom"
ROBOT_PREFIX = "robot/"
SIDES = ("left", "right")
TIMESTEP = 0.005
LANDING_WINDOW_S = 0.5
FALL_HORIZON_S = 1.5
# Both feet rest on the assigned set from 0.06 s to about 0.45 s; require half the window.
MIN_TWO_FOOT_STANCE_S = 0.25


@dataclass(frozen=True)
class DropTrace:
  """What touched what while the robot was dropped on the ball with zero action."""

  two_foot_stance_s: float  # time with both feet on the assigned set
  assigned_on_ball: frozenset[str]
  first_other_on_ball: tuple[float, str] | None  # first robot geom outside the assigned set
  mixed_steps: tuple[float, ...]  # timestamps with simultaneous same-foot contact
  foot_self_pairs: frozenset[tuple[str, str]]  # robot-robot contacts that involve a sole geom


def _training_model():
  from mjlab.scene import Scene
  from mjlab.tasks.registry import load_env_cfg

  import g1_yoga_ball

  env_cfg = load_env_cfg(g1_yoga_ball.STAND_TASK_ID)
  model = Scene(env_cfg.scene, device="cpu").compile()
  # Scene.compile() leaves MuJoCo's default options; the simulation applies these.
  env_cfg.sim.mujoco.apply(model)
  return model


def _geom_name(model, geom: int) -> str:
  return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""


def _geom_ids(model, regex: str) -> list[int]:
  pattern = re.compile(regex)
  return [g for g in range(model.ngeom) if pattern.match(_geom_name(model, g).split("/")[-1])]


def _drop(model, assigned: list[int], lifted: list[int], duration_s: float) -> DropTrace:
  """Apply the foot-model event to one environment and drop the robot on the ball."""
  model.geom_pos[lifted, 2] += INACTIVE_LIFT
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
  soles = set(assigned) | set(lifted)
  stance_steps = 0
  assigned_on_ball: set[str] = set()
  first_other: tuple[float, str] | None = None
  mixed_steps: list[float] = []
  foot_self_pairs: set[tuple[str, str]] = set()

  for _ in range(round(duration_s / model.opt.timestep)):
    mujoco.mj_step(model, data)
    sides_down: set[str] = set()
    raised_down: set[str] = set()
    for contact in data.contact[: data.ncon]:
      pair = (contact.geom1, contact.geom2)
      names = tuple(_geom_name(model, g) for g in pair)
      if ball not in pair:
        if all(n.startswith(ROBOT_PREFIX) for n in names) and soles & set(pair):
          foot_self_pairs.add(names)
        continue
      geom = pair[1] if pair[0] == ball else pair[0]
      name = _geom_name(model, geom)
      if geom in assigned:
        assigned_on_ball.add(name)
        sides_down.update(side for side in SIDES if side in name)
      elif name.startswith(ROBOT_PREFIX):
        if first_other is None:
          first_other = (float(data.time), name)
        if geom in lifted:
          raised_down.update(side for side in SIDES if side in name)
    if sides_down & raised_down:
      mixed_steps.append(float(data.time))
    stance_steps += len(sides_down) == len(SIDES)

  assert data.time == pytest.approx(duration_s)
  return DropTrace(
    two_foot_stance_s=stance_steps * model.opt.timestep,
    assigned_on_ball=frozenset(assigned_on_ball),
    first_other_on_ball=first_other,
    mixed_steps=tuple(mixed_steps),
    foot_self_pairs=frozenset(foot_self_pairs),
  )


def _drop_in_mode(mode: str, duration_s: float) -> DropTrace:
  model = _training_model()
  corners, capsules = _geom_ids(model, CORNER_GEOM_REGEX), _geom_ids(model, CAPSULE_GEOM_REGEX)
  assigned, lifted = (corners, capsules) if mode == "corners" else (capsules, corners)
  return _drop(model, assigned, lifted, duration_s)


def test_model_uses_the_training_solver_settings():
  model = _training_model()

  assert model.opt.timestep == pytest.approx(TIMESTEP)
  assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  assert (model.opt.iterations, model.opt.ls_iterations) == (10, 20)


def test_corner_spheres_are_collidable_in_the_training_model():
  """Regression: mjlab's CollisionCfg used to switch the corner spheres off."""
  model = _training_model()
  corners = _geom_ids(model, CORNER_GEOM_REGEX)

  assert len(corners) == 8
  assert len(_geom_ids(model, CAPSULE_GEOM_REGEX)) == 14
  assert (model.geom_contype[corners] == 1).all()
  assert (model.geom_conaffinity[corners] == 1).all()
  assert (model.geom_condim[corners] == 3).all()


def test_sole_and_knee_brace_contacts_are_excluded():
  """Raised capsules reach the knee link's brace geom; the pair must not collide."""
  model = _training_model()
  excluded = {
    (int(signature) >> 16, int(signature) & 0xFFFF) for signature in model.exclude_signature
  }

  for side in SIDES:
    knee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{ROBOT_PREFIX}{side}_knee_link")
    ankle = mujoco.mj_name2id(
      model, mujoco.mjtObj.mjOBJ_BODY, f"{ROBOT_PREFIX}{side}_ankle_roll_link"
    )
    assert knee >= 0 and ankle >= 0
    assert (knee, ankle) in excluded or (ankle, knee) in excluded


@pytest.mark.parametrize("mode", ["corners", "capsules"])
def test_robot_lands_on_its_assigned_sole_set_only(mode):
  trace = _drop_in_mode(mode, LANDING_WINDOW_S)

  assert trace.assigned_on_ball, "no assigned sole geom touched the ball"
  assert all(any(side in name for name in trace.assigned_on_ball) for side in SIDES)
  assert trace.two_foot_stance_s >= MIN_TWO_FOOT_STANCE_S
  assert trace.first_other_on_ball is None
  assert not trace.mixed_steps
  assert not trace.foot_self_pairs


@pytest.mark.parametrize("mode", ["corners", "capsules"])
def test_contacts_outside_the_assigned_set_begin_after_the_landing_window(mode, record_property):
  """Without a policy the robot falls; the landing window must end before that.

  This pins the limit of the test above: contacts outside the assigned set do occur
  later (in corner mode the raised capsules touch the ball first, i.e. mixed contact).
  """
  trace = _drop_in_mode(mode, FALL_HORIZON_S)

  record_property("first_other", str(trace.first_other_on_ball))
  record_property("same_foot_mixed_steps", len(trace.mixed_steps))
  assert all(t > LANDING_WINDOW_S for t in trace.mixed_steps)
  assert trace.first_other_on_ball is not None
  time_s, _ = trace.first_other_on_ball
  assert LANDING_WINDOW_S < time_s < FALL_HORIZON_S
  assert not trace.foot_self_pairs
