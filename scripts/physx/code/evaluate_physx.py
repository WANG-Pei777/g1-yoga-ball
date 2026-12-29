"""Run the unchanged stand_v3b ONNX policy on PhysX through Isaac Lab. Inference only.

The policy file, the observation code (sim2sim/observation.py), the start poses and the push
directions are the ones of the MuJoCo evaluation. Only the simulator is different.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--policy", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--conditions", nargs="+", required=True)
parser.add_argument("--n", type=int, default=100)
parser.add_argument("--max-duration", type=float, default=60.0)
parser.add_argument("--dt", type=float, default=0.002)
parser.add_argument("--implicit", action="store_true", help="PhysX joint drives instead of explicit PD")
parser.add_argument("--solver", type=int, nargs=2, default=(16, 4))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from physx_scene import build  # noqa: E402
from rolling import resistance_torque  # noqa: E402
from sim2sim.observation import ObservationBuilder, RawSignals  # noqa: E402
from sim2sim.policy import OnnxPolicy  # noqa: E402

CONTROL_DT = 0.02
PUSH_TIME, PUSH_DURATION = 5.0, 0.2
MIN_HEIGHT, MAX_TILT = 0.45, np.radians(60.0)
CONTACT_GAP = 0.001  # [m] closer than this counts as touching
G = 9.81
DEFAULT = dict(roll=1.0, delay_s=0.0, push=0.0, duration=60.0, zero_action=False)
CONDITIONS = {
  "stand": {},
  "no_rolling_resistance": dict(roll=0.0),
  "action_delay_20ms": dict(delay_s=0.02),
  "push_50N": dict(push=50.0, duration=15.0),
  "push_100N": dict(push=100.0, duration=15.0),
  "push_150N": dict(push=150.0, duration=15.0),
  "no_policy": dict(zero_action=True, duration=10.0),
}


def geometry_tables(robot, model, device):
  """Every collision shape as a capsule (a sphere has zero length)."""
  from physx_scene import quat_apply
  body, ends, radius, foot = [], [], [], []
  for b in model["bodies"]:
    for g in b["geoms"]:
      half = g["size"][1] if g["type"] == "mjGEOM_CAPSULE" else 0.0
      axis = quat_apply(g["quat"], (0, 0, half))
      body.append(robot.body_names.index(b["name"]))
      ends.append([np.asarray(g["pos"]) - axis, np.asarray(g["pos"]) + axis])
      radius.append(g["size"][0])
      foot.append("_foot" in g["name"])
  as_t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
  return torch.tensor(body, device=device), as_t(ends), as_t(radius), torch.tensor(foot, device=device)


def rotate(q, v):
  u = q[..., 1:]
  return v + 2 * torch.cross(u, torch.cross(u, v, dim=-1) + q[..., :1] * v, dim=-1)


def gaps(robot, ball, table, ball_radius):
  body, ends, radius, foot = table
  pos, quat = robot.data.body_link_pos_w[:, body], robot.data.body_link_quat_w[:, body]
  a, b = pos + rotate(quat, ends[None, :, 0].expand_as(pos)), pos + rotate(quat, ends[None, :, 1].expand_as(pos))
  ab, ac = b - a, ball.data.root_link_pos_w[:, None] - a
  t = ((ac * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-12)).clamp(0, 1)
  to_ball = (ac - t[..., None] * ab).norm(dim=-1) - radius - ball_radius
  to_floor = torch.minimum(a[..., 2], b[..., 2]) - radius
  foot_gap = to_ball[:, foot].amin(1)
  other = torch.minimum(to_ball[:, ~foot], to_floor[:, ~foot]).amin(1)
  return foot_gap, torch.minimum(other, to_floor[:, foot].amin(1))


def main():
  model = json.loads(args.model.read_text())
  policy_sha = hashlib.sha256(args.policy.read_bytes()).hexdigest()
  if policy_sha != model["policy_sha256"]:
    raise ValueError("policy differs from the one the model was exported for")
  if np.abs(np.asarray(model["imu_site_quat"]) - [1, 0, 0, 0]).max() > 1e-9:
    raise ValueError("the IMU is assumed to be aligned with the pelvis")
  policy = OnnxPolicy(args.policy)
  spec, device = policy.spec, args.device
  envs = [(name, {**DEFAULT, **CONDITIONS[name]}, seed) for name in args.conditions for seed in range(args.n)]
  n, dt = len(envs), args.dt
  decimation = round(CONTROL_DT / dt)
  sim, robot, ball, origins = build(model, n, dt, args.implicit, tuple(args.solver), device)
  jids = torch.tensor([robot.joint_names.index(j) for j in model["joint_names"]], device=device)
  torso = robot.body_names.index("torso_link")
  table = geometry_tables(robot, model, device)
  start = [model["initial"][seed] for _, _, seed in envs]
  as_t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)

  root, ball_pose, q0 = as_t([s["root"] for s in start]), as_t([s["ball"] for s in start]), torch.zeros((n, len(jids)), device=device)
  root[:, :3] += origins
  ball_pose[:, :3] += origins
  q0[:, jids] = as_t([s["joints"] for s in start])
  robot.write_root_pose_to_sim(root)
  robot.write_root_velocity_to_sim(torch.zeros((n, 6), device=device))
  robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
  ball.write_root_pose_to_sim(ball_pose)
  ball.write_root_velocity_to_sim(torch.zeros((n, 6), device=device))
  sim.physics_sim_view.update_articulations_kinematic()
  robot.update(0.0); ball.update(0.0)

  coeff = as_t([c["roll"] for _, c, _ in envs])
  roll, spin = coeff * model["ball"]["friction"][2], coeff * model["ball"]["friction"][1]
  weight = (model["robot_mass"] + model["ball"]["mass"]) * G  # static load on the floor contact
  push = as_t([np.array([*s["push_direction"], 0.0]) * c["push"] for (_, c, _), s in zip(envs, start)])
  delay = torch.tensor([round(c["delay_s"] / dt) for _, c, _ in envs], device=device)
  caps = np.array([min(c["duration"], args.max_duration) for _, c, _ in envs])
  default = np.asarray(spec.default_joint_pos)
  slots = int(delay.max()) + 1
  queue = as_t(default).repeat(slots, n, 1)
  builders = [ObservationBuilder(spec.observation_names, spec.history_lengths) for _ in envs]
  last = np.zeros((n, spec.num_joints))
  alive, done_time, reason = np.ones(n, bool), np.zeros(n), [""] * n
  start_xy = ball.data.root_link_pos_w[:, :2].cpu().numpy().astype(float)
  prev_xy, travel, excursion = start_xy.copy(), np.zeros(n), np.zeros(n)
  tilt_max, tilt_sum = np.zeros(n), np.zeros(n)
  air = torch.zeros(n, device=device); longest_air = torch.zeros_like(air)
  touch = torch.zeros_like(air); other = torch.zeros_like(air); peak = torch.zeros_like(air)
  deepest = torch.zeros_like(air)
  rows = torch.arange(n, device=device)
  zero = np.array([c["zero_action"] for _, c, _ in envs])
  limit = as_t(model["torque_limit"])
  trace, tick, wall = [], 0, time.time()

  for step in range(round(caps.max() / CONTROL_DT)):
    ang = robot.data.root_link_ang_vel_b.cpu().numpy().astype(float)
    grav = robot.data.projected_gravity_b.cpu().numpy().astype(float)
    q = robot.data.joint_pos[:, jids].cpu().numpy().astype(float)
    qd = robot.data.joint_vel[:, jids].cpu().numpy().astype(float)
    for i in np.flatnonzero(alive):
      obs = builders[i](RawSignals(ang[i], grav[i], q[i] - default, qd[i], last[i], np.zeros(3)))
      last[i] = 0.0 if zero[i] else policy(obs)
    target = as_t(default + spec.action_scale * last)
    running = torch.tensor(alive, device=device)
    for sub in range(decimation):
      queue[tick % slots] = target
      active = torch.zeros_like(q0)
      active[:, jids] = queue[(tick - delay) % slots, rows]
      now = tick * dt
      robot.set_joint_position_target(active)
      on = PUSH_TIME - 1e-9 <= now < PUSH_TIME + PUSH_DURATION - 1e-9
      if on:
        robot.instantaneous_wrench_composer.set_forces_and_torques(
          forces=push[:, None], torques=torch.zeros_like(push[:, None]), body_ids=[torso], is_global=True)
      tau = resistance_torque(ball.data.root_ang_vel_w, roll, spin, weight, model["ball"]["inertia"][0], dt)
      ball.instantaneous_wrench_composer.set_forces_and_torques(
        forces=torch.zeros_like(tau[:, None]), torques=tau[:, None], is_global=True)
      robot.write_data_to_sim(); ball.write_data_to_sim()
      sim.step(render=False)
      tick += 1
      robot.update(dt); ball.update(dt)
      foot_gap, other_gap = gaps(robot, ball, table, model["ball"]["radius"])
      in_air = foot_gap > CONTACT_GAP
      air = torch.where(in_air & running, air + dt, torch.zeros_like(air))
      longest_air = torch.maximum(longest_air, air)
      touch += dt * (~in_air & running)
      other += dt * ((other_gap < CONTACT_GAP) & running)
      deepest = torch.where(running, torch.minimum(deepest, foot_gap), deepest)
      peak = torch.where(running, torch.maximum(peak, (robot.data.applied_torque[:, jids].abs() / limit).amax(1)), peak)
    pelvis = robot.data.root_link_pos_w.cpu().numpy().astype(float)
    centre = ball.data.root_link_pos_w.cpu().numpy().astype(float)
    down = robot.data.projected_gravity_b.cpu().numpy().astype(float)
    tilt = np.arccos(np.clip(-down[:, 2], -1, 1))
    travel += np.where(alive, np.linalg.norm(centre[:, :2] - prev_xy, axis=1), 0)
    prev_xy = centre[:, :2].copy()
    excursion = np.where(alive, np.maximum(excursion, np.linalg.norm(centre[:, :2] - start_xy, axis=1)), excursion)
    tilt_max, tilt_sum = np.where(alive, np.maximum(tilt_max, tilt), tilt_max), tilt_sum + alive * tilt
    if step % 5 == 0:
      trace.append(np.concatenate([centre[:, :2] - start_xy, pelvis[:, 2:3] - centre[:, 2:3]], axis=1).astype(np.float32))
    clock = (step + 1) * CONTROL_DT
    low = pelvis[:, 2] < centre[:, 2] + model["ball"]["radius"] + MIN_HEIGHT
    finite = np.isfinite(pelvis).all(1) & np.isfinite(centre).all(1)
    for i in np.flatnonzero(alive):
      if not finite[i]:
        reason[i] = "simulation_diverged"
      elif low[i]:
        reason[i] = "fell_off_ball"
      elif tilt[i] > MAX_TILT:
        reason[i] = "tipped_over"
      if reason[i] or clock >= caps[i] - 1e-9:
        alive[i], done_time[i] = False, clock
    if step % 250 == 0:
      print(f"t={clock:.2f}s alive={alive.sum()}/{n} wall={time.time() - wall:.0f}s", flush=True)
    if not alive.any():
      break

  col = lambda t: t.cpu().numpy().astype(float)
  arrays = {k: col(v) for k, v in dict(longest_airborne_s=longest_air, foot_contact_s=touch, other_contact_s=other,
                                       peak_torque_fraction=peak, deepest_foot_gap_m=deepest).items()}
  episodes = [{
    "condition": name, "seed": seed, "duration_cap": float(caps[i]), "survived": not reason[i],
    "survival_time": float(done_time[i]), "failure_reason": reason[i], "ball_travel": float(travel[i]),
    "max_ball_excursion": float(excursion[i]), "max_tilt_deg": float(np.degrees(tilt_max[i])),
    "mean_tilt_deg": float(np.degrees(tilt_sum[i] * CONTROL_DT / done_time[i])),
    **{k: float(v[i]) for k, v in arrays.items()},
  } for i, (name, _, seed) in enumerate(envs)]
  summary = []
  for name in args.conditions:
    e = [x for x in episodes if x["condition"] == name]
    summary.append({
      "condition": name, "episodes": len(e), "survived": sum(x["survived"] for x in e),
      "duration_cap": e[0]["duration_cap"], "mean_survival_time": float(np.mean([x["survival_time"] for x in e])),
      "within_1m": sum(x["survived"] and x["max_ball_excursion"] <= 1.0 for x in e),
      "mean_max_ball_excursion": float(np.mean([x["max_ball_excursion"] for x in e])),
      "mean_ball_speed": float(np.mean([x["ball_travel"] / x["survival_time"] for x in e])),
      "max_longest_airborne_s": max(x["longest_airborne_s"] for x in e),
      "max_other_contact_s_survivors": max([x["other_contact_s"] for x in e if x["survived"]], default=None),
    })
  code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
  payload = {
    "engine": "PhysX (GPU, TGS) via Isaac Sim 5.1.0 and Isaac Lab 2.3.2", "gpu": torch.cuda.get_device_name(0),
    "policy_sha256": policy_sha, "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
    "foot_contact": model["foot_contact"], "timestep": dt, "control_dt": CONTROL_DT,
    "joint_control": "implicit PhysX drive" if args.implicit else "explicit PD at every physics step",
    "solver_iterations": list(args.solver), "static_floor_load_N": weight, "contact_gap_m": CONTACT_GAP,
    "code_sha256": code, "wall_s": time.time() - wall, "summary": summary, "episodes": episodes,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(payload, indent=1, allow_nan=False))
  np.savez_compressed(args.out.with_suffix(".npz"), trace=np.stack(trace), dt=5 * CONTROL_DT)
  for row in summary:
    print("RESULT", json.dumps(row), flush=True)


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
