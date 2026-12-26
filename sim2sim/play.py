"""Interactive viewer: watch the policy balance in real time on your own machine.

Usage (macOS needs `mjpython` instead of `python`):
  python -m sim2sim.play --policy checkpoints/stand.onnx
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from sim2sim import conditions
from sim2sim.policy import OnnxPolicy
from sim2sim.rollout import EpisodeConfig, run_episode
from sim2sim.scene import load_scene


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--condition", default="nominal", choices=sorted(conditions.ALL))
  parser.add_argument("--duration", type=float, default=120.0)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--command", type=float, nargs=3, default=(0.0, 0.0, 0.0))
  args = parser.parse_args()

  cond = conditions.ALL[args.condition]
  policy = OnnxPolicy(args.policy)
  model, handles = load_scene(policy.spec.joint_names, cond)
  episode = EpisodeConfig(duration=args.duration, seed=args.seed, command=tuple(args.command))

  viewer_holder: dict = {}
  wall_start = time.perf_counter()

  def on_step(model: mujoco.MjModel, data: mujoco.MjData, sim_time: float) -> None:
    if "viewer" not in viewer_holder:
      viewer_holder["viewer"] = mujoco.viewer.launch_passive(model, data)
    viewer = viewer_holder["viewer"]
    if not viewer.is_running():
      raise KeyboardInterrupt
    viewer.sync()
    lag = sim_time - (time.perf_counter() - wall_start)
    if lag > 0:
      time.sleep(lag)

  try:
    result = run_episode(model, handles, policy, cond, episode, frame_hook=on_step)
    print(result)
  except KeyboardInterrupt:
    print("viewer closed")


if __name__ == "__main__":
  main()
