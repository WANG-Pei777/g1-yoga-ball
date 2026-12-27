"""Check the mjlab environment and sample sole contacts with zero actions.

Usage: uv run --locked --extra train python scripts/smoke_test.py --num-envs 64
"""

import argparse
import re

import mujoco
import numpy as np

from sim2sim.feet import CAPSULE_GEOM_REGEX, CORNER_GEOM_REGEX, INACTIVE_LIFT

NUM_STEPS = 150
BALL_GEOM = "ball/ball_geom"


def _geom_ids(model: mujoco.MjModel, regex: str) -> np.ndarray:
  pattern = re.compile(regex)
  return np.array(
    [i for i in range(model.ngeom) if pattern.fullmatch(model.geom(i).name.split("/")[-1])],
    dtype=int,
  )


class FootContacts:
  """Inspect geometric contact once per control step, up to each world's first reset.

  Negative distance means overlap. It says nothing about the normal load, or contacts
  between snapshots. Use audit_feet.py for native per-physics-step force measurements.
  """

  def __init__(self, model: mujoco.MjModel, positions: np.ndarray, n: int):
    self.ball = model.geom(BALL_GEOM).id
    self.capsules = _geom_ids(model, CAPSULE_GEOM_REGEX)
    self.corners = _geom_ids(model, CORNER_GEOM_REGEX)
    if len(self.capsules) != 14 or len(self.corners) != 8:
      raise RuntimeError("Expected 14 capsules and 8 corner spheres")
    ids = np.concatenate((self.capsules, self.corners))
    if not (model.geom_contype[ids].all() and model.geom_conaffinity[ids].all()):
      raise RuntimeError("At least one training sole geom has collisions disabled")
    if positions.shape != (n, model.ngeom, 3):
      raise RuntimeError(f"Expected one geom_pos array per world, got {positions.shape}")
    # The event raises the unused set in each world. Verify every geom on both feet.
    dz = positions[:, ids, 2] - model.geom_pos[ids, 2]
    self.uses_corners = dz[:, 0] > INACTIVE_LIFT / 2
    expected = np.where(
      self.uses_corners[:, None] == (np.arange(len(ids)) < len(self.capsules)), INACTIVE_LIFT, 0
    )
    if not np.allclose(dz, expected, atol=1e-6):
      raise RuntimeError("Inconsistent per-world sole heights")
    if self.uses_corners.all() or not self.uses_corners.any():
      raise RuntimeError("Both foot models are required. Increase --num-envs")
    self.samples = np.zeros(n, dtype=int)
    self.assigned_only = np.zeros(n, dtype=int)
    self.both = np.zeros(n, dtype=int)
    self.other_only = np.zeros(n, dtype=int)

  def update(self, data, active: np.ndarray) -> None:
    count = int(data.nacon.numpy()[0])
    geoms = data.contact.geom.numpy()
    if not 0 <= count <= len(geoms):
      raise RuntimeError(f"Invalid contact count {count}, capacity {len(geoms)}")
    geoms = geoms[:count]
    worlds = data.contact.worldid.numpy()[:count]
    touching = data.contact.dist.numpy()[:count] < 0.0
    with_ball = (geoms == self.ball).any(axis=1) & touching
    capsules = np.zeros_like(self.uses_corners)
    corners = np.zeros_like(self.uses_corners)
    capsules[worlds[with_ball & np.isin(geoms, self.capsules).any(axis=1)]] = True
    corners[worlds[with_ball & np.isin(geoms, self.corners).any(axis=1)]] = True
    assigned = np.where(self.uses_corners, corners, capsules)
    self.samples += active
    self.assigned_only += active & assigned & (corners ^ capsules)
    self.both += active & corners & capsules
    self.other_only += active & ~assigned & (corners | capsules)

  def validate(self) -> None:
    for name, group in (("corners", self.uses_corners), ("capsules", ~self.uses_corners)):
      print(
        f"{name}: worlds={group.sum()}, pre-reset control samples={self.samples[group].sum()}, "
        f"assigned only={self.assigned_only[group].sum()}, both sets={self.both[group].sum()}, "
        f"other only={self.other_only[group].sum()}"
      )
    # Occasional mixed contacts do not establish that a whole model is disabled.
    missing = np.flatnonzero(self.assigned_only == 0)
    if missing.size:
      raise RuntimeError(f"No assigned-only landing sample in worlds {missing.tolist()}")


def main() -> None:
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  import g1_yoga_ball

  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--num-envs", type=int, default=64)
  parser.add_argument("--seed", type=int, default=0, help="Seed for this preflight only")
  parser.add_argument("--task", default=g1_yoga_ball.STAND_TASK_ID)
  args = parser.parse_args()

  cfg = load_env_cfg(args.task)
  # The foot assignments are drawn at startup, before the first env.reset().
  cfg.seed = args.seed
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    obs, _ = env.reset()
    print(f"{args.task} on {args.device}, sample interval {env.step_dt:.4f} s")
    print({k: tuple(v.shape) for k, v in obs.items()})
    contacts = FootContacts(env.sim.mj_model, env.sim.wp_model.geom_pos.numpy(), env.num_envs)
    action = torch.zeros(args.num_envs, env.action_manager.total_action_dim, device=args.device)
    steps_alive = np.zeros(args.num_envs, dtype=int)
    active = np.ones(args.num_envs, dtype=bool)
    for _ in range(NUM_STEPS):
      obs, rew, terminated, truncated, _ = env.step(action)
      if not all(torch.isfinite(x).all() for x in (obs["actor"], obs["critic"], rew)):
        raise RuntimeError("Non-finite observation or reward")
      steps_alive += active
      # mjlab returns post-reset contacts for terminated worlds.
      active &= ~(terminated | truncated).cpu().numpy()
      if active.any():
        contacts.update(env.sim.wp_data, active)
    print("zero-action survival [s]:", (steps_alive * env.step_dt).round(2))
    contacts.validate()
  finally:
    env.close()


if __name__ == "__main__":
  main()
