"""Registers the G1 yoga-ball tasks with mjlab (loaded via the mjlab.tasks entry point)."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from g1_yoga_ball.env_cfg import g1_yoga_ball_env_cfg
from g1_yoga_ball.rl_cfg import g1_yoga_ball_ppo_runner_cfg

STAND_TASK_ID = "G1-YogaBall-Stand"
WALK_TASK_ID = "G1-YogaBall-Walk"
WALK_MAX_SPEED = 0.3  # [m/s]
WALK_MAX_YAW_RATE = 0.3  # [rad/s]

register_mjlab_task(
  task_id=STAND_TASK_ID,
  env_cfg=g1_yoga_ball_env_cfg(),
  play_env_cfg=g1_yoga_ball_env_cfg(play=True),
  rl_cfg=g1_yoga_ball_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id=WALK_TASK_ID,
  env_cfg=g1_yoga_ball_env_cfg(max_speed=WALK_MAX_SPEED, max_yaw_rate=WALK_MAX_YAW_RATE),
  play_env_cfg=g1_yoga_ball_env_cfg(
    play=True, max_speed=WALK_MAX_SPEED, max_yaw_rate=WALK_MAX_YAW_RATE
  ),
  rl_cfg=g1_yoga_ball_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
