"""Prove that the PhysX robot is the MuJoCo robot before any policy is run on it."""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from physx_scene import build  # noqa: E402
from rolling import resistance_torque  # noqa: E402

DT = 0.002
G = 9.81


def rel_error(a, b):
  return float(np.abs(np.asarray(a) - np.asarray(b)).max() / max(np.abs(b).max(), 1e-12))


def main():
  model = json.loads(args.model.read_text())
  poses = model["check_poses"]
  n = len(poses)
  sim, robot, ball, origins = build(model, n, DT, False, (16, 4), args.device)
  view = robot.root_physx_view
  names = [b["name"] for b in model["bodies"]]
  body_ids = [robot.body_names.index(x) for x in names]
  joint_ids = [robot.joint_names.index(x) for x in model["joint_names"]]
  out = {"bodies": len(robot.body_names), "joints": len(robot.joint_names),
         "isaac_joint_order_equals_policy_order": robot.joint_names == model["joint_names"]}

  masses = view.get_masses()[0].cpu().numpy()[body_ids]
  out["mass_max_abs_error_kg"] = float(np.abs(masses - [b["mass"] for b in model["bodies"]]).max())
  out["total_mass_kg"] = float(masses.sum())
  coms = view.get_coms()[0].cpu().numpy()[body_ids][:, :3]
  out["com_max_abs_error_m"] = float(np.abs(coms - [b["com"] for b in model["bodies"]]).max())
  arm = view.get_dof_armatures()[0].cpu().numpy()[joint_ids]
  want = {b["joint"]["name"]: b["joint"] for b in model["bodies"] if b["joint"]}
  out["armature_rel_error"] = rel_error(arm, [want[j]["armature"] for j in model["joint_names"]])
  lim = view.get_dof_limits()[0].cpu().numpy()[joint_ids]
  out["limit_max_abs_error_rad"] = float(np.abs(lim - [want[j]["range"] for j in model["joint_names"]]).max())
  act = robot.actuators["all"]
  order = [act.joint_names.index(j) for j in model["joint_names"]]
  for key, tensor in (("kp", act.stiffness), ("kd", act.damping), ("torque_limit", act.effort_limit)):
    out[f"{key}_rel_error"] = rel_error(tensor[0].cpu().numpy()[order], model[key])

  # Forward kinematics and joint-space mass matrix at random joint configurations.
  q = torch.zeros((n, len(joint_ids)), device=args.device)
  q[:, joint_ids] = torch.tensor([p["q"] for p in poses], dtype=torch.float32, device=args.device)
  root = torch.zeros((n, 7), device=args.device)
  root[:, 2], root[:, 3] = 3.0, 1.0
  root[:, :3] += origins
  robot.write_root_pose_to_sim(root)
  robot.write_root_velocity_to_sim(torch.zeros((n, 6), device=args.device))
  robot.write_joint_state_to_sim(q, torch.zeros_like(q))
  sim.physics_sim_view.update_articulations_kinematic()
  links = view.get_link_transforms().cpu().numpy()[:, body_ids]
  xpos = links[..., :3] - origins.cpu().numpy()[:, None]
  quat = links[..., [6, 3, 4, 5]]
  ref_quat = np.array([p["xquat"] for p in poses])
  out["fk_position_max_error_m"] = float(np.abs(xpos - np.array([p["xpos"] for p in poses])).max())
  dots = np.clip(np.abs((quat * ref_quat).sum(-1)), 0, 1)
  out["fk_rotation_max_error_deg"] = float(np.degrees(2 * np.arccos(dots)).max())
  mass = view.get_generalized_mass_matrices().cpu().numpy()[:, -len(joint_ids):, -len(joint_ids):]
  mass = mass[:, joint_ids][:, :, joint_ids]
  ref = np.array([p["mass_matrix"] for p in poses])
  out["mass_matrix_rel_error"] = min(rel_error(mass, ref), rel_error(mass + np.diag(arm), ref))
  out["mass_matrix_excludes_armature"] = rel_error(mass + np.diag(arm), ref) < rel_error(mass, ref)

  # A 100 N world-frame force on the torso for 0.1 s must add 10 N*s, whatever the robot's heading.
  torso = robot.body_names.index("torso_link")
  yaw = torch.linspace(-3.0, 3.0, n, device=args.device)
  root[:, 3], root[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
  root[:, 2] = 6.0
  robot.write_root_pose_to_sim(root)
  robot.write_root_velocity_to_sim(torch.zeros((n, 6), device=args.device))
  default = torch.zeros((n, len(joint_ids)), device=args.device)
  first = torch.tensor(model["initial"][0]["joints"], dtype=torch.float32, device=args.device)
  default[:, joint_ids] = first
  robot.write_joint_state_to_sim(default, torch.zeros_like(default))
  robot.set_joint_position_target(default)
  # Ball rolls away at 1 m/s under the resistance model with only its own weight on the floor.
  r, mb = model["ball"]["radius"], model["ball"]["mass"]
  ball_state = torch.zeros((n, 13), device=args.device)
  ball_state[:, 0], ball_state[:, 2], ball_state[:, 3] = 1.0, r, 1.0
  ball_state[:, :3] += origins
  ball_state[:, 7], ball_state[:, 11] = 1.0, 1.0 / r
  ball.write_root_state_to_sim(ball_state)
  coeff = torch.full((n,), model["ball"]["friction"][2], device=args.device)
  force = torch.zeros((n, 1, 3), device=args.device)
  force[..., 0] = 100.0
  m = torch.tensor(masses, dtype=torch.float32, device=args.device)
  momentum = lambda: (robot.data.body_com_lin_vel_w[:, body_ids] * m[None, :, None]).sum(1)
  robot.update(DT); ball.update(DT)
  steps = 50
  for _ in range(steps):
    robot.instantaneous_wrench_composer.set_forces_and_torques(
      forces=force, torques=torch.zeros_like(force), body_ids=[torso], is_global=True)
    tau = resistance_torque(ball.data.root_ang_vel_w, coeff, coeff, mb * G, model["ball"]["inertia"][0], DT)
    ball.instantaneous_wrench_composer.set_forces_and_torques(
      forces=torch.zeros((n, 1, 3), device=args.device), torques=tau.unsqueeze(1), is_global=True)
    robot.write_data_to_sim(); ball.write_data_to_sim()
    sim.step(render=False)
    robot.update(DT); ball.update(DT)
  p = momentum().cpu().numpy()
  t = steps * DT
  out["push_impulse_Ns"] = {"expected": [100 * t, 0.0, -float(masses.sum()) * abs(model["gravity"][2]) * t],
                            "min": p.min(0).tolist(), "max": p.max(0).tolist()}
  inertia = model["ball"]["inertia"][0]
  expected = 1.0 - coeff[0].item() * mb * G * r / (inertia + mb * r * r) * t
  v = ball.data.root_lin_vel_w[:, 0].cpu().numpy()
  out["ball_speed_after_roll"] = {"expected": expected, "min": float(v.min()), "max": float(v.max())}

  limits = {"mass_max_abs_error_kg": 1e-4, "com_max_abs_error_m": 1e-5, "armature_rel_error": 1e-4,
            "limit_max_abs_error_rad": 1e-4, "kp_rel_error": 1e-5, "kd_rel_error": 1e-5,
            "torque_limit_rel_error": 1e-5, "fk_position_max_error_m": 1e-4,
            "fk_rotation_max_error_deg": 0.1, "mass_matrix_rel_error": 1e-3}
  failed = [k for k, bound in limits.items() if not out[k] <= bound]
  if np.abs(p - out["push_impulse_Ns"]["expected"]).max() > 0.2:
    failed.append("push_impulse")
  if np.abs(v - expected).max() > 0.01:
    failed.append("ball_roll")
  out["failed"] = failed
  args.out.write_text(json.dumps(out, indent=1))
  print("CHECK", json.dumps(out), flush=True)


# app.close() can hang after headless GPU runs. Everything is on disk by now, so leave directly.
code = 0
try:
  main()
except BaseException:
  traceback.print_exc()
  code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
