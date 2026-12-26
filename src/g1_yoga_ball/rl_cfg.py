"""PPO configuration for the yoga-ball task (rsl_rl)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

MAX_ITERATIONS = 6_000
SAVE_INTERVAL = 250


def g1_yoga_ball_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = "g1_yoga_ball"
  cfg.max_iterations = MAX_ITERATIONS
  cfg.save_interval = SAVE_INTERVAL
  cfg.logger = "tensorboard"
  return cfg
