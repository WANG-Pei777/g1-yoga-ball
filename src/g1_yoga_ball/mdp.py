"""Task-specific observation, reward and termination terms for the yoga-ball task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")
_BALL_CFG = SceneEntityCfg("ball")


def _robot_and_ball(
  env: ManagerBasedRlEnv, robot_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg
) -> tuple[Entity, Entity]:
  return env.scene[robot_cfg.name], env.scene[ball_cfg.name]


##
# Privileged observations (critic only: a real robot cannot measure these).
##


def ball_pos_in_robot_frame(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  ball_cfg: SceneEntityCfg = _BALL_CFG,
) -> torch.Tensor:
  """Ball centre relative to the robot root, expressed in the root frame."""
  robot, ball = _robot_and_ball(env, robot_cfg, ball_cfg)
  offset_w = ball.data.root_link_pos_w - robot.data.root_link_pos_w
  return quat_apply_inverse(robot.data.root_link_quat_w, offset_w)


def ball_lin_vel_in_robot_frame(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  ball_cfg: SceneEntityCfg = _BALL_CFG,
) -> torch.Tensor:
  robot, ball = _robot_and_ball(env, robot_cfg, ball_cfg)
  return quat_apply_inverse(robot.data.root_link_quat_w, ball.data.root_link_lin_vel_w)


def ball_ang_vel_in_robot_frame(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  ball_cfg: SceneEntityCfg = _BALL_CFG,
) -> torch.Tensor:
  robot, ball = _robot_and_ball(env, robot_cfg, ball_cfg)
  return quat_apply_inverse(robot.data.root_link_quat_w, ball.data.root_link_ang_vel_w)


##
# Rewards.
##


def ball_centering(
  env: ManagerBasedRlEnv,
  std: float,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  ball_cfg: SceneEntityCfg = _BALL_CFG,
) -> torch.Tensor:
  """Reward keeping the pelvis horizontally above the ball centre."""
  robot, ball = _robot_and_ball(env, robot_cfg, ball_cfg)
  offset_xy = robot.data.root_link_pos_w[:, :2] - ball.data.root_link_pos_w[:, :2]
  return torch.exp(-torch.sum(torch.square(offset_xy), dim=1) / std**2)


def feet_on_ball(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Fraction of feet currently touching the ball."""
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  assert found is not None
  return (found > 0).float().mean(dim=1)


##
# Terminations.
##


def fell_off_ball(
  env: ManagerBasedRlEnv,
  min_height_above_ball_top: float,
  ball_radius: float,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  ball_cfg: SceneEntityCfg = _BALL_CFG,
) -> torch.Tensor:
  """Terminate when the pelvis drops too close to the top of the ball."""
  robot, ball = _robot_and_ball(env, robot_cfg, ball_cfg)
  ball_top_z = ball.data.root_link_pos_w[:, 2] + ball_radius
  return robot.data.root_link_pos_w[:, 2] < ball_top_z + min_height_above_ball_top
