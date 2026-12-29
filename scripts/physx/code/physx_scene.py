"""Rebuild the exported MuJoCo robot and ball as a USD scene and open it through Isaac Lab."""

import numpy as np
import torch
from isaacsim.core.cloner import GridCloner
from isaacsim.core.utils.stage import get_current_stage
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg

ENV_ROOT = "/World/envs"
ENV_SPACING = 3.0
CONTACT_OFFSET = 0.02
MAX_ANGULAR_VELOCITY_DEG = 1.0e5


def quat_mul(a, b):
  aw, av, bw, bv = a[0], np.asarray(a[1:]), b[0], np.asarray(b[1:])
  return np.concatenate([[aw * bw - av @ bv], aw * bv + bw * av + np.cross(av, bv)])


def quat_apply(q, v):
  u, v = np.asarray(q[1:]), np.asarray(v, dtype=float)
  return v + 2 * np.cross(u, np.cross(u, v) + q[0] * v)


def quat_from_x_axis(axis):
  """Rotation taking +X (the USD joint axis used here) onto ``axis``."""
  axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
  if axis[0] < -0.999999:
    return np.array([0.0, 0.0, 0.0, 1.0])
  q = np.concatenate([[1.0 + axis[0]], np.cross([1.0, 0.0, 0.0], axis)])
  return q / np.linalg.norm(q)


def gf_quat(q):
  return Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def gf_vec(v):
  return Gf.Vec3f(*[float(x) for x in v])


def set_pose(xform, pos, quat):
  xform.ClearXformOpOrder()
  xform.AddTranslateOp().Set(Gf.Vec3d(*[float(x) for x in pos]))
  xform.AddOrientOp().Set(gf_quat(quat))
  xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))


def add_material(stage, path, friction, combine):
  material = UsdShade.Material.Define(stage, path)
  api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
  api.CreateStaticFrictionAttr(friction)
  api.CreateDynamicFrictionAttr(friction)
  api.CreateRestitutionAttr(0.0)
  PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr(combine)
  return material


def make_collider(prim, material):
  UsdPhysics.CollisionAPI.Apply(prim)
  api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
  api.CreateContactOffsetAttr(CONTACT_OFFSET)
  api.CreateRestOffsetAttr(0.0)
  UsdShade.MaterialBindingAPI.Apply(prim).Bind(
    material, UsdShade.Tokens.weakerThanDescendants, "physics")


def make_body(prim, mass, com, inertia, inertia_quat):
  UsdPhysics.RigidBodyAPI.Apply(prim)
  api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
  api.CreateLinearDampingAttr(0.0)
  api.CreateAngularDampingAttr(0.0)
  api.CreateMaxAngularVelocityAttr(MAX_ANGULAR_VELOCITY_DEG)
  api.CreateSleepThresholdAttr(0.0)
  api.CreateStabilizationThresholdAttr(0.0)
  api.CreateEnableGyroscopicForcesAttr(True)
  m = UsdPhysics.MassAPI.Apply(prim)
  m.CreateMassAttr(float(mass))
  m.CreateCenterOfMassAttr(gf_vec(com))
  m.CreateDiagonalInertiaAttr(gf_vec(inertia))
  m.CreatePrincipalAxesAttr(gf_quat(inertia_quat))


def add_robot(stage, root, model, materials, solver):
  UsdGeom.Xform.Define(stage, root)
  poses = {}
  for body in model["bodies"]:
    if body["joint"] is None:
      poses[body["name"]] = (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    else:
      ppos, pquat = poses[body["parent"]]
      poses[body["name"]] = (ppos + quat_apply(pquat, body["pos"]), quat_mul(pquat, body["quat"]))
    link = UsdGeom.Xform.Define(stage, f"{root}/{body['name']}")
    set_pose(link, *poses[body["name"]])
    make_body(link.GetPrim(), body["mass"], body["com"], body["inertia"], body["inertia_quat"])
    for g in body["geoms"]:
      path = f"{root}/{body['name']}/{g['name']}"
      if g["type"] == "mjGEOM_CAPSULE":
        shape = UsdGeom.Capsule.Define(stage, path)
        shape.CreateAxisAttr("Z")
        shape.CreateRadiusAttr(g["size"][0])
        shape.CreateHeightAttr(2 * g["size"][1])
      elif g["type"] == "mjGEOM_SPHERE":
        shape = UsdGeom.Sphere.Define(stage, path)
        shape.CreateRadiusAttr(g["size"][0])
      else:
        raise ValueError(f"unsupported geom {g['type']}")
      set_pose(shape, g["pos"], g["quat"])
      make_collider(shape.GetPrim(), materials["foot" if "_foot" in g["name"] else "body"])
  base = stage.GetPrimAtPath(f"{root}/{model['bodies'][0]['name']}")
  UsdPhysics.ArticulationRootAPI.Apply(base)
  art = PhysxSchema.PhysxArticulationAPI.Apply(base)
  art.CreateEnabledSelfCollisionsAttr(True)
  art.CreateSolverPositionIterationCountAttr(solver[0])
  art.CreateSolverVelocityIterationCountAttr(solver[1])
  art.CreateSleepThresholdAttr(0.0)
  art.CreateStabilizationThresholdAttr(0.0)

  for body in model["bodies"]:
    j = body["joint"]
    if j is None:
      continue
    joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/joints/{j['name']}")
    joint.CreateBody0Rel().SetTargets([Sdf.Path(f"{root}/{body['parent']}")])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(f"{root}/{body['name']}")])
    align = quat_from_x_axis(j["axis"])
    joint.CreateAxisAttr("X")
    joint.CreateLocalPos0Attr(gf_vec(np.asarray(body["pos"]) + quat_apply(body["quat"], j["pos"])))
    joint.CreateLocalRot0Attr(gf_quat(quat_mul(body["quat"], align)))
    joint.CreateLocalPos1Attr(gf_vec(j["pos"]))
    joint.CreateLocalRot1Attr(gf_quat(align))
    joint.CreateLowerLimitAttr(float(np.degrees(j["range"][0])))
    joint.CreateUpperLimitAttr(float(np.degrees(j["range"][1])))
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(0.0)
    drive.CreateMaxForceAttr(1.0e6)
    pj = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
    pj.CreateArmatureAttr(j["armature"])
    pj.CreateJointFrictionAttr(0.0)
    pj.CreateMaxJointVelocityAttr(MAX_ANGULAR_VELOCITY_DEG)
  for a, b in model["excludes"]:
    api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"{root}/{a}"))
    api.CreateFilteredPairsRel().AddTarget(Sdf.Path(f"{root}/{b}"))


def add_ball(stage, path, model, material, solver):
  ball = model["ball"]
  body = UsdGeom.Xform.Define(stage, path)
  set_pose(body, (0, 0, ball["radius"]), (1, 0, 0, 0))
  make_body(body.GetPrim(), ball["mass"], (0, 0, 0), ball["inertia"], (1, 0, 0, 0))
  api = PhysxSchema.PhysxRigidBodyAPI(body.GetPrim())
  api.CreateSolverPositionIterationCountAttr(solver[0])
  api.CreateSolverVelocityIterationCountAttr(solver[1])
  shape = UsdGeom.Sphere.Define(stage, f"{path}/geom")
  shape.CreateRadiusAttr(ball["radius"])
  make_collider(shape.GetPrim(), material)


def actuators(model, implicit):
  names = model["joint_names"]
  table = lambda values: dict(zip(names, values, strict=True))
  armature = {b["joint"]["name"]: b["joint"]["armature"] for b in model["bodies"] if b["joint"]}
  common = dict(joint_names_expr=names, stiffness=table(model["kp"]), damping=table(model["kd"]),
                armature=armature)
  if implicit:
    return {"all": ImplicitActuatorCfg(effort_limit_sim=table(model["torque_limit"]), **common)}
  return {"all": IdealPDActuatorCfg(effort_limit=table(model["torque_limit"]), **common)}


def build(model, num_envs, dt, implicit, solver, device):
  physx = sim_utils.PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2,
                             gpu_max_rigid_patch_count=2**20)
  sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
    dt=dt, render_interval=10**6, device=device, gravity=tuple(model["gravity"]), physx=physx))
  stage = get_current_stage()
  if model["floor_friction"][0] != model["ball"]["friction"][0]:
    raise ValueError("floor and ball friction are expected to be equal")
  foot = {g["friction"][0] for b in model["bodies"] for g in b["geoms"] if "_foot" in g["name"]}
  if len(foot) != 1 or model["ball"]["friction"][0] != 1.0:
    raise ValueError("unexpected friction set-up")
  # MuJoCo uses the sole's own value (geom priority). "multiply" by the ball's 1.0 gives the same.
  materials = {
    "foot": add_material(stage, "/World/Materials/foot", foot.pop(), "multiply"),
    "body": add_material(stage, "/World/Materials/body", 1.0, "average"),
    "world": add_material(stage, "/World/Materials/world", 1.0, "average"),
  }
  ground = UsdGeom.Plane.Define(stage, "/World/ground")
  ground.CreateAxisAttr("Z")
  make_collider(ground.GetPrim(), materials["world"])

  cloner = GridCloner(spacing=ENV_SPACING)
  cloner.define_base_env(ENV_ROOT)
  UsdGeom.Xform.Define(stage, f"{ENV_ROOT}/env_0")
  add_robot(stage, f"{ENV_ROOT}/env_0/Robot", model, materials, solver)
  add_ball(stage, f"{ENV_ROOT}/env_0/Ball", model, materials["world"], solver)
  paths = cloner.generate_paths(f"{ENV_ROOT}/env", num_envs)
  origins = cloner.clone(source_prim_path=f"{ENV_ROOT}/env_0", prim_paths=paths,
                         replicate_physics=True, copy_from_source=False)
  cloner.filter_collisions(sim.cfg.physics_prim_path, "/World/collisions", paths,
                           global_paths=["/World/ground"])

  robot = Articulation(ArticulationCfg(
    prim_path=f"{ENV_ROOT}/env_.*/Robot", spawn=None, actuators=actuators(model, implicit)))
  ball = RigidObject(RigidObjectCfg(prim_path=f"{ENV_ROOT}/env_.*/Ball", spawn=None))
  sim.reset()
  return sim, robot, ball, torch.as_tensor(np.asarray(origins), dtype=torch.float32, device=device)
