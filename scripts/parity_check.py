"""Step-by-step comparison of the training simulator and the native-MuJoCo deployer.

1. Roll the ONNX policy in the mjlab (MuJoCo-Warp) environment, logging state,
   observation and action at every control step.
2. Start native MuJoCo from the same initial state and run sim2sim's own loop.
3. Report where observations / actions / states start to differ.

Usage: uv run python scripts/parity_check.py --policy checkpoints/stand.onnx
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import g1_yoga_ball
from sim2sim import conditions
from sim2sim.observation import ObservationBuilder
from sim2sim.policy import OnnxPolicy
from sim2sim.rollout import _read_signals
from sim2sim.scene import load_scene

OPTION_FIELDS = (
  "timestep", "integrator", "cone", "solver", "iterations", "ls_iterations",
  "tolerance", "impratio", "noslip_iterations", "ccd_iterations", "jacobian", "disableflags",
  "enableflags",
)


def _options(model: mujoco.MjModel) -> dict:
  return {f: (getattr(model.opt, f).item() if hasattr(getattr(model.opt, f), "item") else getattr(model.opt, f)) for f in OPTION_FIELDS}


def roll_mjlab(policy: OnnxPolicy, num_steps: int, device: str) -> dict:
  cfg = load_env_cfg(g1_yoga_ball.STAND_TASK_ID, play=True)
  cfg.scene.num_envs = 1
  # Remove per-environment randomization so both simulators hold the same model.
  # The foot contact model is kept but pinned to the capsule soles used by the native conditions.
  for name in [n for n, term in cfg.events.items() if term.mode == "startup" and n != "foot_contact_model"]:
    del cfg.events[name]
  cfg.events["foot_contact_model"].params["corner_probability"] = 0.0
  # Training randomizes the actuation delay per environment; the native side runs without delay.
  robot = cfg.scene.entities["robot"]
  undelayed = tuple(replace(a, delay_min_lag=0, delay_max_lag=0) for a in robot.articulation.actuators)
  cfg.scene.entities["robot"] = replace(robot, articulation=replace(robot.articulation, actuators=undelayed))
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  obs, _ = env.reset()
  log = {"qpos": [], "qvel": [], "obs": [], "action": []}
  for _ in range(num_steps):
    actor_obs = obs["actor"][0].cpu().numpy()
    action = policy(actor_obs)
    log["qpos"].append(env.sim.data.qpos[0].cpu().numpy().copy())
    log["qvel"].append(env.sim.data.qvel[0].cpu().numpy().copy())
    log["obs"].append(actor_obs.copy())
    log["action"].append(action.copy())
    obs, _, terminated, truncated, _ = env.step(torch.as_tensor(action, device=device)[None])
    if bool(terminated[0] | truncated[0]):
      break
  options = _options(env.sim.mj_model)
  env.close()
  return {**{k: np.array(v) for k, v in log.items()}, "options": options}


def roll_native(policy: OnnxPolicy, reference: dict, cond_name: str) -> dict:
  cond = conditions.ALL[cond_name]
  spec = policy.spec
  model, handles = load_scene(spec.joint_names, cond)
  data = mujoco.MjData(model)
  data.qpos[:] = reference["qpos"][0]
  data.qvel[:] = reference["qvel"][0]
  mujoco.mj_forward(model, data)
  builder = ObservationBuilder(spec.observation_names, spec.history_lengths)
  last_action = np.zeros(spec.num_joints)
  log = {"qpos": [], "obs": [], "action": []}
  for _ in range(len(reference["obs"])):
    obs = builder(_read_signals(data, handles, spec.default_joint_pos, last_action, np.zeros(3)))
    last_action = np.asarray(policy(obs), dtype=np.float64)
    log["qpos"].append(data.qpos.copy())
    log["obs"].append(obs.copy())
    log["action"].append(last_action.copy())
    target = spec.default_joint_pos + spec.action_scale * last_action
    for _ in range(cond.decimation):
      if cond.explicit_pd:
        q, qd = data.qpos[handles.joint_qpos_adr], data.qvel[handles.joint_dof_adr]
        limit = model.actuator_forcerange[handles.actuator_ids, 1]
        data.ctrl[handles.actuator_ids] = np.clip(spec.stiffness * (target - q) - spec.damping * qd, -limit, limit)
      else:
        data.ctrl[handles.actuator_ids] = target
      mujoco.mj_step(model, data)
  return {**{k: np.array(v) for k, v in log.items()}, "options": _options(model)}


def one_step_errors(policy: OnnxPolicy, reference: dict, cond_name: str) -> np.ndarray:
  """Teacher-forced test: restart native MuJoCo from every logged training state,
  apply the logged action for one control step and compare the resulting state.
  Errors cannot accumulate, so this isolates the engine difference itself."""
  cond = conditions.ALL[cond_name]
  spec = policy.spec
  model, handles = load_scene(spec.joint_names, cond)
  data = mujoco.MjData(model)
  errors = []
  for step in range(len(reference["qpos"]) - 1):
    mujoco.mj_resetData(model, data)
    data.qpos[:] = reference["qpos"][step]
    data.qvel[:] = reference["qvel"][step]
    data.ctrl[handles.actuator_ids] = spec.default_joint_pos + spec.action_scale * reference["action"][step]
    for _ in range(cond.decimation):
      mujoco.mj_step(model, data)
    errors.append(np.abs(data.qpos - reference["qpos"][step + 1]).max())
  return np.array(errors)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--steps", type=int, default=250)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--condition", default="matched")
  parser.add_argument("--out", type=Path, default=None)
  args = parser.parse_args()

  policy = OnnxPolicy(args.policy)
  ref = roll_mjlab(policy, args.steps, args.device)
  nat = roll_native(policy, ref, args.condition)

  print(f"mjlab rollout survived {len(ref['obs'])} / {args.steps} control steps")
  print("options  (training | native):")
  for field in OPTION_FIELDS:
    flag = "" if np.isclose(ref["options"][field], nat["options"][field]) else "   <-- differs"
    print(f"  {field:<18}{ref['options'][field]!s:<12}| {nat['options'][field]!s:<12}{flag}")

  spec = policy.spec
  slices, start = {}, 0
  for name, hist in zip(spec.observation_names, spec.history_lengths, strict=True):
    width = (len(ref["obs"][0]) and {"base_ang_vel": 3, "projected_gravity": 3, "command": 3}.get(name, spec.num_joints)) * max(1, hist)
    slices[name] = slice(start, start + width)
    start += width
  print("step-0 observation difference per term (max abs):")
  for name, sl in slices.items():
    print(f"  {name:<20}{np.abs(ref['obs'][0][sl] - nat['obs'][0][sl]).max():.2e}")
  print("divergence over time (max abs): step  obs  action  qpos")
  rows = []
  for step in (0, 1, 2, 5, 10, 25, 50, 100, 150, 200, len(ref["obs"]) - 1):
    if step >= len(ref["obs"]):
      continue
    row = {
      "step": step,
      "obs": float(np.abs(ref["obs"][step] - nat["obs"][step]).max()),
      "action": float(np.abs(ref["action"][step] - nat["action"][step]).max()),
      "qpos": float(np.abs(ref["qpos"][step] - nat["qpos"][step]).max()),
    }
    rows.append(row)
    print(f"  {row['step']:4d}  {row['obs']:.3e}  {row['action']:.3e}  {row['qpos']:.3e}")
  one_step = one_step_errors(policy, ref, "matched")
  print(
    "one-control-step state error, teacher-forced (max abs qpos): "
    f"median {np.median(one_step):.2e}  p95 {np.percentile(one_step, 95):.2e}  max {one_step.max():.2e}"
  )
  print("  first 8 steps:", np.array2string(one_step[:8], precision=2))
  if args.out is not None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"training_options": ref["options"], "native_options": nat["options"], "divergence": rows, "one_step_error": {"median": float(np.median(one_step)), "p95": float(np.percentile(one_step, 95)), "max": float(one_step.max())}}, indent=1))


if __name__ == "__main__":
  main()
