"""Step-by-step comparison of the training simulator and the native-MuJoCo deployer.

1. Roll the ONNX policy in the mjlab (MuJoCo-Warp) environment, logging state,
   observation and action at every control step.
2. Start native MuJoCo from the same initial state and run sim2sim's own loop.
3. Report where observations / actions / states start to differ.
4. Teacher-forced: restart native MuJoCo from every logged training state, advance one
   control step and compare state and sensor readings. Errors cannot accumulate here.

The ONNX metadata rounds the action scale to 3 decimals (up to 0.7 % for the wrists). The
deployer uses that rounded value, because it is what ships with the policy. Part 4 reports
the error with the rounded and with the exact scale, to separate it from engine differences.

--device is where mjlab (MuJoCo-Warp) runs: "cpu" (default) or e.g. "cuda:0". --steps is the
number of 20 ms control steps to roll. This tests the standing task, zero command,
capsule feet and matched physics only, even if the supplied ONNX accepts walk commands.
A completed run of N control steps logs N pre-step states and N-1 paired transitions.
A successful exit validates coverage and initial alignment, not a trajectory-error bound.

Usage: uv run --extra train python scripts/parity_check.py --policy checkpoints/stand_v3b.onnx
"""

import argparse
import json
import re
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np

from sim2sim import conditions
from sim2sim.observation import ObservationBuilder
from sim2sim.policy import OnnxPolicy
from sim2sim.provenance import file_sha256, provenance
from sim2sim.scene import load_scene
from sim2sim.sensing import SyncedState, read_signals

OPTION_FIELDS = (
  "timestep",
  "integrator",
  "cone",
  "solver",
  "iterations",
  "ls_iterations",
  "tolerance",
  "impratio",
  "noslip_iterations",
  "ccd_iterations",
  "jacobian",
  "disableflags",
  "enableflags",
)


def _options(model: mujoco.MjModel) -> dict:
  return {
    f: (
      getattr(model.opt, f).item()
      if hasattr(getattr(model.opt, f), "item")
      else getattr(model.opt, f)
    )
    for f in OPTION_FIELDS
  }


def roll_mjlab(policy: OnnxPolicy, num_steps: int, device: str, seed: int) -> dict:
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  import g1_yoga_ball

  cfg = load_env_cfg(g1_yoga_ball.STAND_TASK_ID, play=True)
  cfg.seed = seed
  cfg.scene.num_envs = 1
  # Remove per-environment randomization so both simulators hold the same model.
  # The foot contact model is kept but pinned to the capsule soles used by the native conditions.
  for name in [
    n for n, term in cfg.events.items() if term.mode == "startup" and n != "foot_contact_model"
  ]:
    del cfg.events[name]
  cfg.events["foot_contact_model"].params["corner_probability"] = 0.0
  # Training randomizes the actuation delay per environment; the native side runs without delay.
  robot = cfg.scene.entities["robot"]
  undelayed = tuple(
    replace(a, delay_min_lag=0, delay_max_lag=0) for a in robot.articulation.actuators
  )
  cfg.scene.entities["robot"] = replace(
    robot, articulation=replace(robot.articulation, actuators=undelayed)
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset()
    log = {"qpos": [], "qvel": [], "obs": [], "action": []}
    for step in range(num_steps):
      actor_obs = obs["actor"][0].cpu().numpy()
      action = policy(actor_obs)
      log["qpos"].append(env.sim.data.qpos[0].cpu().numpy().copy())
      log["qvel"].append(env.sim.data.qvel[0].cpu().numpy().copy())
      log["obs"].append(actor_obs.copy())
      log["action"].append(action.copy())
      obs, _, terminated, truncated, _ = env.step(torch.as_tensor(action, device=device)[None])
      if bool(terminated[0] | truncated[0]):
        raise RuntimeError(f"mjlab episode ended at step {step + 1}/{num_steps}")
    return {
      **{k: np.array(v) for k, v in log.items()},
      "options": _options(env.sim.mj_model),
      "device": str(env.device),
      "task": g1_yoga_ball.STAND_TASK_ID,
      "seed": int(env.cfg.seed),
    }
  finally:
    env.close()


def roll_native(policy: OnnxPolicy, reference: dict, cond_name: str) -> dict:
  cond = conditions.ALL[cond_name]
  spec = policy.spec
  model, handles = load_scene(spec.joint_names, cond)
  data = mujoco.MjData(model)
  data.qpos[:] = reference["qpos"][0]
  data.qvel[:] = reference["qvel"][0]
  mujoco.mj_forward(model, data)
  synced_state = SyncedState(model)
  builder = ObservationBuilder(spec.observation_names, spec.history_lengths)
  last_action = np.zeros(spec.num_joints)
  log = {"qpos": [], "obs": [], "action": []}
  for _ in range(len(reference["obs"])):
    obs = builder(
      read_signals(
        synced_state.update(data), handles, spec.default_joint_pos, last_action, np.zeros(3)
      )
    )
    last_action = np.asarray(policy(obs), dtype=np.float64)
    log["qpos"].append(data.qpos.copy())
    log["obs"].append(obs.copy())
    log["action"].append(last_action.copy())
    target = spec.default_joint_pos + spec.action_scale * last_action
    for _ in range(cond.decimation):
      if cond.explicit_pd:
        q, qd = data.qpos[handles.joint_qpos_adr], data.qvel[handles.joint_dof_adr]
        limit = model.actuator_forcerange[handles.actuator_ids, 1]
        data.ctrl[handles.actuator_ids] = np.clip(
          spec.stiffness * (target - q) - spec.damping * qd, -limit, limit
        )
      else:
        data.ctrl[handles.actuator_ids] = target
      mujoco.mj_step(model, data)
  return {**{k: np.array(v) for k, v in log.items()}, "options": _options(model)}


def _exact_action_scale(joint_names: tuple[str, ...]) -> np.ndarray:
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE

  return np.array(
    [next(v for k, v in G1_ACTION_SCALE.items() if re.fullmatch(k, name)) for name in joint_names]
  )


def _newest_frames(policy: OnnxPolicy, obs: np.ndarray) -> dict[str, np.ndarray]:
  """The latest gyro and gravity samples inside a stacked observation."""
  spec, frames, start = policy.spec, {}, 0
  for name, history in zip(spec.observation_names, spec.history_lengths, strict=True):
    width = 3 if name in ("base_ang_vel", "projected_gravity", "command") else spec.num_joints
    end = start + width * max(1, history)
    frames[name] = obs[end - width : end]
    start = end
  return {name: frames[name] for name in ("base_ang_vel", "projected_gravity")}


def one_step_errors(policy: OnnxPolicy, reference: dict, action_scale: np.ndarray) -> dict:
  """Restart native MuJoCo from every logged training state, apply the logged action for one
  control step and compare with the next logged state and observation."""
  cond = conditions.MATCHED
  spec = policy.spec
  model, handles = load_scene(spec.joint_names, cond)
  data = mujoco.MjData(model)
  synced_state = SyncedState(model)
  errors: dict[str, list[float]] = {
    "qpos": [],
    "gyro_synced": [],
    "gravity_synced": [],
    "gyro_stale": [],
    "gravity_stale": [],
  }
  zeros = np.zeros(spec.num_joints)
  for step in range(len(reference["qpos"]) - 1):
    mujoco.mj_resetData(model, data)
    data.qpos[:] = reference["qpos"][step]
    data.qvel[:] = reference["qvel"][step]
    data.ctrl[handles.actuator_ids] = (
      spec.default_joint_pos + action_scale * reference["action"][step]
    )
    for _ in range(cond.decimation):
      mujoco.mj_step(model, data)
    errors["qpos"].append(np.abs(data.qpos - reference["qpos"][step + 1]).max())
    logged = _newest_frames(policy, reference["obs"][step + 1])
    # "stale" is what the deployer did before the fix: read data right after mj_step.
    for kind, source in (("synced", synced_state.update(data)), ("stale", data)):
      signals = read_signals(source, handles, spec.default_joint_pos, zeros, np.zeros(3))
      errors[f"gyro_{kind}"].append(np.abs(signals.base_ang_vel - logged["base_ang_vel"]).max())
      errors[f"gravity_{kind}"].append(
        np.abs(signals.projected_gravity - logged["projected_gravity"]).max()
      )
  return {
    name: {
      "median": float(np.median(e)),
      "p95": float(np.percentile(e, 95)),
      "max": float(np.max(e)),
    }
    for name, e in errors.items()
  }


def _validate_trace(log: dict, steps: int, fields: tuple[str, ...]) -> None:
  for field in fields:
    samples = log[field]
    if len(samples) != steps:
      raise ValueError(f"{field}: expected {steps} samples, got {len(samples)}")
    if not np.isfinite(samples).all():
      raise ValueError(f"{field}: non-finite control trace")


def _validate_pair(ref: dict, nat: dict) -> None:
  different = [k for k in OPTION_FIELDS if not np.isclose(ref["options"][k], nat["options"][k])]
  if different:
    raise ValueError(f"Physics options differ: {different}")
  # Only the shared initial state can be required to match to float32 precision.
  if ref["obs"].shape != nat["obs"].shape:
    raise ValueError("Actor observation shapes differ")
  if not np.allclose(ref["obs"][0], nat["obs"][0], rtol=1e-5, atol=1e-5):
    raise ValueError("Initial actor observations differ")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--steps", type=int, default=250)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--condition", choices=("matched",), default="matched")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", type=Path, default=None)
  args = parser.parse_args()

  if args.steps < 2:
    parser.error("--steps must be at least 2 to compare successive states")
  if args.seed < 0:
    parser.error("--seed must be non-negative")
  metadata = provenance(args.policy)
  metadata["parity_script_sha256"] = file_sha256(Path(__file__))
  root = Path(__file__).resolve().parents[1]
  metadata["task_source_sha256"] = {
    f.name: file_sha256(f) for f in sorted((root / "src/g1_yoga_ball").glob("*.py"))
  }
  policy = OnnxPolicy(args.policy)
  ref = roll_mjlab(policy, args.steps, args.device, args.seed)
  _validate_trace(ref, args.steps, ("obs", "action", "qpos", "qvel"))
  nat = roll_native(policy, ref, args.condition)
  _validate_trace(nat, args.steps, ("obs", "action", "qpos"))

  print(f"mjlab rollout survived {len(ref['obs'])} / {args.steps} control steps")
  print("options  (training | native):")
  for field in OPTION_FIELDS:
    flag = "" if np.isclose(ref["options"][field], nat["options"][field]) else "   <-- differs"
    print(f"  {field:<18}{ref['options'][field]!s:<12}| {nat['options'][field]!s:<12}{flag}")

  _validate_pair(ref, nat)
  spec = policy.spec
  slices, start = {}, 0
  for name, hist in zip(spec.observation_names, spec.history_lengths, strict=True):
    size = 3 if name in ("base_ang_vel", "projected_gravity", "command") else spec.num_joints
    width = size * max(1, hist)
    slices[name] = slice(start, start + width)
    start += width
  if not np.all(ref["obs"][:, slices["command"]] == 0):
    raise ValueError("The standing trace must use zero command throughout")
  print("step-0 observation difference per term (max abs):")
  for name, sl in slices.items():
    print(f"  {name:<20}{np.abs(ref['obs'][0][sl] - nat['obs'][0][sl]).max():.2e}")
  print("divergence over time (max abs): step  obs  action  qpos")
  rows = []
  for step in sorted({0, 1, 2, 5, 10, 25, 50, 100, 150, 200, len(ref["obs"]) - 1}):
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
  one_step = {
    "metadata_action_scale": one_step_errors(policy, ref, spec.action_scale),
    "exact_action_scale": one_step_errors(policy, ref, _exact_action_scale(spec.joint_names)),
  }
  print("one control step from every logged training state (max abs per step):")
  for scale, rows_by_name in one_step.items():
    for name, e in rows_by_name.items():
      print(
        f"  {scale:<22} {name:<15} median {e['median']:.2e}  p95 {e['p95']:.2e}  max {e['max']:.2e}"
      )
  json.dumps(one_step, allow_nan=False)
  if args.out is not None:
    metadata["software"].update(
      {name: version(name) for name in ("mjlab", "mujoco-warp", "warp-lang", "torch", "mjviser")}
    )
    payload = {
      **metadata,
      "training_device": ref["device"],
      "training_task": ref["task"],
      "seed": ref["seed"],
      "command": [0.0, 0.0, 0.0],
      "control_dt_s": conditions.MATCHED.control_dt,
      "initial_observation_tolerance": {"rtol": 1e-5, "atol": 1e-5},
      "foot_contact": conditions.MATCHED.foot_contact,
      "requested_steps": args.steps,
      "paired_transitions": len(ref["obs"]) - 1,
      "control_steps": len(ref["obs"]),
      "condition": args.condition,
      "training_options": ref["options"],
      "native_options": nat["options"],
      "divergence": rows,
      "one_step_error": one_step,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False) as tmp:
      tmp.write(text)
    Path(tmp.name).replace(args.out)


if __name__ == "__main__":
  main()
