"""Loads the MuJoCo model for validation and applies per-condition physics settings."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCENE_XML = REPO_ROOT / "assets" / "scene_train" / "scene.xml"

GRAVITY_DIRECTION = np.array([0.0, 0.0, -1.0])
FOOT_GEOM_KEYWORD = "_foot"


@dataclass(frozen=True)
class PhysicsCondition:
  """Physics settings of one validation condition. ``None`` keeps the model's value."""

  name: str = "nominal"
  timestep: float = 0.002
  control_dt: float = 0.02
  explicit_pd: bool = True
  elliptic_cone: bool = False
  # MuJoCo's own defaults are 100 / 50; training uses a cheaper 10 / 20.
  solver_iterations: int = 100
  ls_iterations: int = 50
  ccd_iterations: int = 50
  ball_mass_scale: float = 1.0
  ball_roll_friction: float | None = None
  ball_solref_timeconst: float | None = None
  foot_friction: float | None = None
  action_delay_s: float = 0.0
  obs_noise_scale: float = 0.0
  kp_scale: float = 1.0
  kd_scale: float = 1.0

  @property
  def decimation(self) -> int:
    steps = round(self.control_dt / self.timestep)
    if abs(steps * self.timestep - self.control_dt) > 1e-9:
      raise ValueError("control_dt must be a multiple of timestep")
    return steps


@dataclass(frozen=True)
class SceneHandles:
  """Indices into the model, resolved once by name."""

  joint_qpos_adr: np.ndarray
  joint_dof_adr: np.ndarray
  actuator_ids: np.ndarray
  pelvis_body: int
  torso_body: int
  ball_body: int
  ball_geom: int
  gyro_adr: int
  ball_radius: float
  robot_mass: float


def _find(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
  """Look up ``name``, with or without the ``robot/`` / ``ball/`` scene prefixes."""
  for candidate in (name, f"robot/{name}", f"ball/{name}"):
    idx = mujoco.mj_name2id(model, obj_type, candidate)
    if idx >= 0:
      return idx
  raise KeyError(f"{obj_type.name} '{name}' not found in model")


def resolve_handles(model: mujoco.MjModel, joint_names: tuple[str, ...]) -> SceneHandles:
  joint_ids = [_find(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
  actuator_of_joint = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
  missing = [n for n, j in zip(joint_names, joint_ids, strict=True) if j not in actuator_of_joint]
  if missing:
    raise KeyError(f"Joints without an actuator: {missing}")

  pelvis = _find(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  gyro = _find(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
  ball_geom = _find(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
  robot_bodies = [b for b in range(model.nbody) if model.body_rootid[b] == model.body_rootid[pelvis]]
  return SceneHandles(
    joint_qpos_adr=model.jnt_qposadr[joint_ids].copy(),
    joint_dof_adr=model.jnt_dofadr[joint_ids].copy(),
    actuator_ids=np.array([actuator_of_joint[j] for j in joint_ids]),
    pelvis_body=pelvis,
    torso_body=_find(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"),
    ball_body=_find(model, mujoco.mjtObj.mjOBJ_BODY, "ball"),
    ball_geom=ball_geom,
    gyro_adr=int(model.sensor_adr[gyro]),
    ball_radius=float(model.geom_size[ball_geom, 0]),
    robot_mass=float(model.body_mass[robot_bodies].sum()),
  )


def _apply_condition(model: mujoco.MjModel, handles: SceneHandles, cond: PhysicsCondition) -> None:
  model.opt.timestep = cond.timestep
  # The exported MJCF carries no <option> block, so solver settings must be set here.
  model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  model.opt.iterations = cond.solver_iterations
  model.opt.ls_iterations = cond.ls_iterations
  model.opt.ccd_iterations = cond.ccd_iterations
  model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if cond.elliptic_cone else mujoco.mjtCone.mjCONE_PYRAMIDAL

  model.body_mass[handles.ball_body] *= cond.ball_mass_scale
  model.body_inertia[handles.ball_body] *= cond.ball_mass_scale
  if cond.ball_roll_friction is not None:
    model.geom_friction[handles.ball_geom, 2] = cond.ball_roll_friction
  if cond.ball_solref_timeconst is not None:
    model.geom_solref[handles.ball_geom, 0] = cond.ball_solref_timeconst
  if cond.foot_friction is not None:
    for geom_id in range(model.ngeom):
      name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
      if FOOT_GEOM_KEYWORD in name and name.endswith("_collision"):
        model.geom_friction[geom_id, 0] = cond.foot_friction

  if cond.explicit_pd:
    # Turn the built-in position servos into plain torque motors; the PD law
    # is then evaluated by our own controller at every physics step.
    ids = handles.actuator_ids
    model.actuator_gainprm[ids, 0] = 1.0
    model.actuator_biasprm[ids, 1:3] = 0.0
    model.actuator_ctrllimited[ids] = 0
  mujoco.mj_setConst(model, mujoco.MjData(model))


def load_scene(
  joint_names: tuple[str, ...], cond: PhysicsCondition, xml_path: Path = TRAIN_SCENE_XML
) -> tuple[mujoco.MjModel, SceneHandles]:
  if not xml_path.exists():
    raise FileNotFoundError(f"Scene file not found: {xml_path}")
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  handles = resolve_handles(model, joint_names)
  _apply_condition(model, handles, cond)
  return model, handles
