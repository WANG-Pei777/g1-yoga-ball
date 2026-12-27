"""Loads the MuJoCo model for validation and applies per-condition physics settings."""

import re
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from sim2sim.feet import CAPSULE_GEOM_REGEX, CORNER_GEOM_REGEX, FOOT_CONTACT_MODELS, INACTIVE_LIFT
from sim2sim.ball import BALL_GEOM_NAME, BALL_MATERIAL_NAME, BALL_RADIUS, add_ball, add_ball_material

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCENE_XML = REPO_ROOT / "assets" / "scene_train" / "scene.xml"
MENAGERIE_G1_XML = REPO_ROOT / "third_party" / "mujoco_menagerie" / "unitree_g1" / "g1.xml"
ROBOT_MODELS = ("train", "menagerie")
GYRO_SENSOR_NAMES = ("imu_ang_vel", "imu-pelvis-angular-velocity")

GRAVITY_DIRECTION = np.array([0.0, 0.0, -1.0])
FOOT_GEOM_KEYWORD = "_foot"


@dataclass(frozen=True)
class PhysicsCondition:
  """Physics settings of one validation condition. ``None`` keeps the model's value."""

  name: str = "nominal"
  # "train": the MJCF exported from training. "menagerie": the independently
  # authored G1 model from google-deepmind/mujoco_menagerie.
  robot_model: str = "train"
  # Which of the two foot contact models to use on the "train" model (sim2sim/feet.py).
  foot_contact: str = "capsules"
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
  # Set on the ball's own geom. What a contact ends up with also depends on the other geom:
  # ball/floor averages the two, foot/ball ignores this value (the soles have priority).
  ball_solref_timeconst: float | None = None
  foot_friction: float | None = None
  foot_solref_timeconst: float | None = None  # Softness of the sole/ball contact.
  action_delay_s: float = 0.0
  obs_noise_scale: float = 0.0
  kp_scale: float = 1.0
  kd_scale: float = 1.0
  # Diagnostics: override joint-level parameters on the robot's actuated joints.
  joint_frictionloss: float | None = None  # [N·m] dry friction in every joint.
  joint_armature: float | None = None  # [kg·m²] same rotor inertia on every joint.
  use_training_armature: bool = False  # Copy per-joint rotor inertia from the training model.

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


def _find_first(model: mujoco.MjModel, obj_type: mujoco.mjtObj, names: tuple[str, ...]) -> int:
  for name in names:
    try:
      return _find(model, obj_type, name)
    except KeyError:
      continue
  raise KeyError(f"None of {names} found in model")


def build_menagerie_model(g1_xml: Path = MENAGERIE_G1_XML) -> mujoco.MjModel:
  """Menagerie G1 + floor + ball, assembled here rather than exported from training."""
  if not g1_xml.exists():
    raise FileNotFoundError(f"{g1_xml} not found. Run scripts/fetch_menagerie.sh first.")
  spec = mujoco.MjSpec.from_file(str(g1_xml))
  spec.add_texture(
    name="floor_texture",
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    rgb1=(0.25, 0.35, 0.30),
    rgb2=(0.32, 0.44, 0.38),
    width=300,
    height=300,
  )
  floor_material = spec.add_material(name="floor_material", texrepeat=(5, 5), texuniform=True)
  floor_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_texture"
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0.0, 0.0, 0.05), material="floor_material"
  )
  spec.worldbody.add_light(
    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, dir=(0.3, 0.2, -1.0), diffuse=(0.8, 0.8, 0.8)
  )
  add_ball_material(spec)
  add_ball(spec.worldbody, pos=(0.0, 0.0, BALL_RADIUS), material=BALL_MATERIAL_NAME)
  return _compile_with_sky(spec)


def _compile_with_sky(spec: mujoco.MjSpec) -> mujoco.MjModel:
  """Add a gradient sky (cosmetic only) and compile."""
  spec.add_texture(
    name="sky",
    type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=(0.55, 0.70, 0.88),
    rgb2=(0.93, 0.95, 0.98),
    width=256,
    height=256 * 6,
  )
  spec.visual.headlight.ambient = (0.35, 0.35, 0.35)
  return spec.compile()


def resolve_handles(model: mujoco.MjModel, joint_names: tuple[str, ...]) -> SceneHandles:
  joint_ids = [_find(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
  actuator_of_joint = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
  missing = [n for n, j in zip(joint_names, joint_ids, strict=True) if j not in actuator_of_joint]
  if missing:
    raise KeyError(f"Joints without an actuator: {missing}")

  pelvis = _find(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  gyro = _find_first(model, mujoco.mjtObj.mjOBJ_SENSOR, GYRO_SENSOR_NAMES)
  ball_geom = _find(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM_NAME)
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


def _foot_geoms(spec: mujoco.MjSpec, regex: str) -> list:
  pattern = re.compile(regex)
  geoms = [g for g in spec.geoms if pattern.match(g.name.split("/")[-1])]
  if not geoms:
    raise KeyError(f"No foot geoms match '{regex}': re-export the scene (scripts/export_scene.py)")
  return geoms


def _select_foot_contact(spec: mujoco.MjSpec, foot_contact: str) -> None:
  """Choose which sole geometry touches the ball (must run before compiling).

  capsules:         7 capsules per foot, as authored in the training model.
  raised_capsules:  the same capsules moved INACTIVE_LIFT into the foot. This is what the
                    "corner" environments were for policies up to stand_v3b / walk_v3b
                    (see CORNER_FEET_PROBABILITY in src/g1_yoga_ball/env_cfg.py).
  corners:          4 small spheres per foot at Menagerie's positions.

  The set that is not selected is switched off, whatever the scene file says.
  """
  if foot_contact not in FOOT_CONTACT_MODELS:
    raise ValueError(f"foot_contact must be one of {FOOT_CONTACT_MODELS}, got '{foot_contact}'")
  capsules = _foot_geoms(spec, CAPSULE_GEOM_REGEX)
  corners = _foot_geoms(spec, CORNER_GEOM_REGEX)
  contype, conaffinity, condim = capsules[0].contype, capsules[0].conaffinity, capsules[0].condim
  active, inactive = (corners, capsules) if foot_contact == "corners" else (capsules, corners)
  for geom in active:
    geom.contype, geom.conaffinity, geom.condim = contype, conaffinity, condim
  for geom in inactive:
    geom.contype, geom.conaffinity = 0, 0
  if foot_contact == "raised_capsules":
    for geom in capsules:
      geom.pos = (geom.pos[0], geom.pos[1], geom.pos[2] + INACTIVE_LIFT)


def load_train_model(foot_contact: str = "capsules", xml_path: Path = TRAIN_SCENE_XML) -> mujoco.MjModel:
  """Compile the scene exported from training with the requested sole geometry."""
  if not xml_path.exists():
    raise FileNotFoundError(f"Scene file not found: {xml_path}")
  spec = mujoco.MjSpec.from_file(str(xml_path))
  _select_foot_contact(spec, foot_contact)
  return _compile_with_sky(spec)


def _training_armature(joint_names: tuple[str, ...]) -> np.ndarray:
  reference = mujoco.MjModel.from_xml_path(str(TRAIN_SCENE_XML))
  joint_ids = [_find(reference, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
  return reference.dof_armature[reference.jnt_dofadr[joint_ids]].copy()


def _sole_geom_ids(model: mujoco.MjModel) -> list[int]:
  names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
  return [
    g for g, name in enumerate(names)
    if FOOT_GEOM_KEYWORD in name and (name.endswith("_collision") or "_corner" in name)
  ]


def _apply_condition(
  model: mujoco.MjModel, handles: SceneHandles, cond: PhysicsCondition, joint_names: tuple[str, ...]
) -> None:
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
    model.geom_friction[_sole_geom_ids(model), 0] = cond.foot_friction
  if cond.foot_solref_timeconst is not None:
    model.geom_solref[_sole_geom_ids(model), 0] = cond.foot_solref_timeconst

  dofs = handles.joint_dof_adr
  if cond.joint_frictionloss is not None:
    model.dof_frictionloss[dofs] = cond.joint_frictionloss
  if cond.joint_armature is not None:
    model.dof_armature[dofs] = cond.joint_armature
  if cond.use_training_armature:
    model.dof_armature[dofs] = _training_armature(joint_names)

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
  if cond.robot_model not in ROBOT_MODELS:
    raise ValueError(f"robot_model must be one of {ROBOT_MODELS}, got '{cond.robot_model}'")
  if cond.robot_model == "menagerie":
    model = build_menagerie_model()
  else:
    model = load_train_model(cond.foot_contact, xml_path)
  handles = resolve_handles(model, joint_names)
  _apply_condition(model, handles, cond, joint_names)
  return model, handles
