"""Dump the compiled MuJoCo test scene to JSON so the same robot can be rebuilt for PhysX."""

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

NUM_SEEDS = 200
NUM_CHECK_POSES = 8


def name_of(model, kind, index):
  return (mujoco.mj_id2name(model, kind, index) or "").split("/")[-1]


def export_scene(repo, foot_contact):
  from sim2sim import conditions
  from sim2sim.evaluate import push_episode
  from sim2sim.policy import OnnxPolicy
  from sim2sim.rollout import EpisodeConfig, _reset_state
  from sim2sim.scene import load_scene

  policy_path = repo / "checkpoints" / "stand_v3b.onnx"
  spec = OnnxPolicy(policy_path).spec
  cond = dataclasses.replace(conditions.NOMINAL, foot_contact=foot_contact)
  model, h = load_scene(spec.joint_names, cond)
  B, J, G = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_GEOM
  root = model.body_rootid[h.pelvis_body]
  ids = [b for b in range(model.nbody) if model.body_rootid[b] == root]

  bodies = []
  for b in ids:
    joint = None
    j = model.body_jntadr[b]
    if model.body_jntnum[b] > 1:
      raise ValueError("one joint per body expected")
    if b != h.pelvis_body:
      if model.body_jntnum[b] != 1 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(f"unexpected joint on {name_of(model, B, b)}")
      d = model.jnt_dofadr[j]
      joint = {
        "name": name_of(model, J, j), "pos": model.jnt_pos[j].tolist(),
        "axis": model.jnt_axis[j].tolist(), "range": model.jnt_range[j].tolist(),
        "limited": bool(model.jnt_limited[j]), "armature": float(model.dof_armature[d]),
        "damping": float(model.dof_damping[d]), "friction": float(model.dof_frictionloss[d]),
      }
    geoms = [
      {"name": name_of(model, G, g), "type": mujoco.mjtGeom(model.geom_type[g]).name,
       "size": model.geom_size[g].tolist(), "pos": model.geom_pos[g].tolist(),
       "quat": model.geom_quat[g].tolist(), "friction": model.geom_friction[g].tolist(),
       "condim": int(model.geom_condim[g]), "priority": int(model.geom_priority[g])}
      for g in range(model.ngeom)
      if model.geom_bodyid[g] == b and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    bodies.append({
      "name": name_of(model, B, b), "parent": name_of(model, B, model.body_parentid[b]),
      "pos": model.body_pos[b].tolist(), "quat": model.body_quat[b].tolist(),
      "mass": float(model.body_mass[b]), "com": model.body_ipos[b].tolist(),
      "inertia": model.body_inertia[b].tolist(), "inertia_quat": model.body_iquat[b].tolist(),
      "joint": joint, "geoms": geoms,
    })

  signature = lambda e: (name_of(model, B, e >> 16), name_of(model, B, e & 0xFFFF))
  data = mujoco.MjData(model)
  rng = np.random.default_rng(1)
  poses = []
  for _ in range(NUM_CHECK_POSES):
    mujoco.mj_resetData(model, data)
    q = np.array([rng.uniform(*model.jnt_range[model.dof_jntid[d]]) for d in h.joint_dof_adr])
    root_adr = model.jnt_qposadr[model.body_jntadr[h.pelvis_body]]
    data.qpos[root_adr:root_adr + 3] = (0, 0, 3.0)
    data.qpos[h.joint_qpos_adr] = q
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    poses.append({
      "q": q.tolist(), "xpos": data.xpos[ids].tolist(), "xquat": data.xquat[ids].tolist(),
      "com": data.xipos[ids].tolist(),
      "mass_matrix": mass[np.ix_(h.joint_dof_adr, h.joint_dof_adr)].tolist(),
    })

  ball_adr = model.jnt_qposadr[model.body_jntadr[h.ball_body]]
  root_adr = model.jnt_qposadr[model.body_jntadr[h.pelvis_body]]
  initial = []
  for seed in range(NUM_SEEDS):
    cfg = EpisodeConfig(seed=seed)
    _reset_state(model, data, h, spec.default_joint_pos, cfg, np.random.default_rng(seed))
    push = push_episode(seed, 1.0).pushes[0]
    initial.append({
      "seed": seed, "root": data.qpos[root_adr:root_adr + 7].tolist(),
      "ball": data.qpos[ball_adr:ball_adr + 7].tolist(),
      "joints": data.qpos[h.joint_qpos_adr].tolist(), "push_direction": list(push.force_xy),
    })

  site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "robot/imu_in_pelvis")
  floor = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
  return {
    "foot_contact": foot_contact, "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
    "joint_names": list(spec.joint_names), "kp": spec.stiffness.tolist(), "kd": spec.damping.tolist(),
    "torque_limit": np.abs(model.actuator_forcerange[h.actuator_ids]).min(axis=1).tolist(),
    "imu_site_quat": model.site_quat[site].tolist(), "gravity": model.opt.gravity.tolist(),
    "bodies": bodies, "excludes": [signature(int(e)) for e in model.exclude_signature],
    "ball": {"radius": h.ball_radius, "mass": float(model.body_mass[h.ball_body]),
             "inertia": model.body_inertia[h.ball_body].tolist(),
             "friction": model.geom_friction[h.ball_geom].tolist()},
    "floor_friction": model.geom_friction[floor[0]].tolist(),
    "robot_mass": h.robot_mass, "check_poses": poses, "initial": initial,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--repo", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  sys.path.insert(0, str(args.repo))
  args.out.mkdir(parents=True, exist_ok=True)
  for foot in ("capsules", "corners"):
    scene = export_scene(args.repo, foot)
    (args.out / f"{foot}.json").write_text(json.dumps(scene))
    print(foot, len(scene["bodies"]), "bodies", scene["robot_mass"], "kg", scene["floor_friction"],
          "imu", scene["imu_site_quat"], "excludes", scene["excludes"],
          "geom types", sorted({g["type"] for b in scene["bodies"] for g in b["geoms"]}),
          "damping/friction", sorted({(b["joint"]["damping"], b["joint"]["friction"]) for b in scene["bodies"] if b["joint"]}))


if __name__ == "__main__":
  main()
