"""Build the environment, step it with zero actions and print what happens.

Usage: uv run python scripts/smoke_test.py [--device cpu] [--num-envs 8]
"""

import argparse
import re

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import g1_yoga_ball
from sim2sim.feet import CAPSULE_GEOM_REGEX, CORNER_GEOM_REGEX

NUM_STEPS = 150
FOOT_CHECK_STEP = 25  # 0.5 s after the reset: the robot has landed and is still standing.
BALL_GEOM = "ball/ball_geom"


def _geom_ids(model: mujoco.MjModel, regex: str) -> np.ndarray:
  pattern = re.compile(regex)
  names = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom))
  return np.array([g for g, name in enumerate(names) if pattern.match(name.split("/")[-1])])


def check_foot_contact_models(env: ManagerBasedRlEnv) -> None:
  """Every environment must stand on the foot model it was assigned, and only on that one."""
  mj_model = env.sim.mj_model
  capsules, corners = _geom_ids(mj_model, CAPSULE_GEOM_REGEX), _geom_ids(mj_model, CORNER_GEOM_REGEX)
  ball = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
  default_z = mj_model.geom_pos[capsules[0], 2]
  capsule_z = env.sim.wp_model.geom_pos.numpy()[:, capsules[0], 2]
  uses_corners = capsule_z > default_z + 1e-4

  data = env.sim.wp_data
  count = int(data.nacon.numpy()[0])
  geoms = data.contact.geom.numpy()[:count]
  worlds = data.contact.worldid.numpy()[:count]
  touching = data.contact.dist.numpy()[:count] < 0.0
  with_ball = (geoms == ball).any(axis=1) & touching
  on_capsules = np.zeros(env.num_envs, dtype=bool)
  on_corners = np.zeros(env.num_envs, dtype=bool)
  on_capsules[worlds[with_ball & np.isin(geoms, capsules).any(axis=1)]] = True
  on_corners[worlds[with_ball & np.isin(geoms, corners).any(axis=1)]] = True

  print(
    f"foot models: {uses_corners.sum()} corner envs, {(~uses_corners).sum()} capsule envs | "
    f"corner envs on corners {on_corners[uses_corners].sum()}, on capsules {on_capsules[uses_corners].sum()} | "
    f"capsule envs on capsules {on_capsules[~uses_corners].sum()}, on corners {on_corners[~uses_corners].sum()}"
  )
  assert uses_corners.any() and (~uses_corners).any(), "need both foot models: raise --num-envs"
  assert on_corners[uses_corners].all() and not on_capsules[uses_corners].any()
  assert on_capsules[~uses_corners].all() and not on_corners[~uses_corners].any()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--num-envs", type=int, default=8)
  parser.add_argument("--task", default=g1_yoga_ball.STAND_TASK_ID)
  args = parser.parse_args()

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  obs, _ = env.reset()
  print({k: tuple(v.shape) for k, v in obs.items()})

  robot, ball = env.scene["robot"], env.scene["ball"]
  action = torch.zeros(args.num_envs, env.action_manager.total_action_dim, device=args.device)
  steps_alive = torch.zeros(args.num_envs)
  done_once = torch.zeros(args.num_envs, dtype=torch.bool)
  for step in range(NUM_STEPS):
    obs, rew, terminated, truncated, _ = env.step(action)
    done = (terminated | truncated).cpu()
    steps_alive[~done_once] += 1
    done_once |= done
    if step == FOOT_CHECK_STEP:
      check_foot_contact_models(env)
    if step % 25 == 0:
      print(
        f"step {step:3d} pelvis_z {robot.data.root_link_pos_w[0, 2]:.3f} "
        f"ball_xy {ball.data.root_link_pos_w[0, :2].cpu().numpy().round(3)} "
        f"rew {rew.mean():.3f} feet_on_ball "
        f"{(env.scene['feet_ball_contact'].data.found > 0).float().mean():.2f}"
      )
  print("zero-action survival [s]:", (steps_alive * env.step_dt).numpy().round(2))
  assert torch.isfinite(obs["actor"]).all()
  env.close()


if __name__ == "__main__":
  main()
