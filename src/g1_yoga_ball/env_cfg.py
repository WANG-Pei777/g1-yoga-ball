"""Unitree G1 on a yoga ball: environment configuration.

Built on top of mjlab's flat-ground G1 velocity task. What this file changes:

* adds a free-rolling ball entity and spawns the robot on top of it,
* removes every term that assumes the feet touch the ground,
* gives the actor only signals a real G1 can measure (IMU + joint encoders),
  with a short history so it can infer how the ball is moving,
* gives the critic privileged ball state,
* adds ball-related rewards, terminations and domain randomization.
"""

import math
from dataclasses import replace

import mujoco
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.spec_config import CollisionCfg

from g1_yoga_ball import mdp as ball_mdp
from sim2sim.feet import (
  CAPSULE_GEOM_REGEX,
  CORNER_FRICTION,
  CORNER_GEOM_REGEX,
  INACTIVE_LIFT,
  add_corner_contacts,
  exclude_foot_brace_contacts,
  corner_geom_names,
)
from sim2sim.ball import BALL_BODY_NAME, BALL_GEOM_NAME, BALL_RADIUS, get_ball_spec

# Robot pelvis height above the surface it stands on, in the knees-bent pose.
PELVIS_STAND_HEIGHT = 0.76
# Extra drop so the feet settle onto the curved top of the ball.
SPAWN_CLEARANCE = 0.0
# The robot is considered to have fallen when the pelvis is closer than this
# to the top of the ball (nominal standing value is ~0.74 m).
MIN_PELVIS_HEIGHT_ABOVE_BALL = 0.45
ACTOR_HISTORY_LENGTH = 5
# Width of the velocity-tracking reward [m/s]. The flat-ground default (0.5)
# tolerated a slow drift of the ball; 0.25 makes "stand still" mean still.
VELOCITY_TRACKING_STD = 0.25
VELOCITY_TRACKING_WEIGHT = 3.0
# Random shoves: instantaneous change of the robot's velocity [m/s], every few seconds.
PUSH_VELOCITY = 0.6
PUSH_INTERVAL_S = (2.0, 5.0)
# Motor gain mismatch between simulation and hardware.
GAIN_SCALE_RANGE = (0.9, 1.1)
# Latency between policy output and motor, in 5 ms physics steps: 0-20 ms.
ACTION_DELAY_STEPS = (0, 4)
# Dry friction in every joint [N·m]; Menagerie's G1 model assumes 0.3.
JOINT_FRICTION_RANGE = (0.0, 0.3)
# Share of environments that stand on the 4-corner foot contact model.
# Policies up to stand_v3b / walk_v3b were trained before CORNER_COLLISION below existed:
# mjlab's CollisionCfg had switched the corner spheres off, so their "corner" environments
# were really capsule soles moved INACTIVE_LIFT into the foot (sim2sim "raised_capsules").
CORNER_FEET_PROBABILITY = 0.5
FEET_BALL_SENSOR = "feet_ball_contact"
# The robot's own CollisionCfg enables only geoms named "*_collision" and switches every
# other geom off, corner spheres included. This second policy switches them back on with
# the same contact settings as the capsule soles.
CORNER_COLLISION = CollisionCfg(
  geom_names_expr=(CORNER_GEOM_REGEX,),
  contype=1,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(CORNER_FRICTION,),
  disable_other_geoms=False,
)

# Terms of the flat-ground task that rely on foot/ground contact or ground
# height scans. None of them make sense while standing on a ball.
_GROUND_ONLY_REWARDS = (
  "air_time",
  "foot_clearance",
  "foot_swing_height",
  "foot_slip",
  "soft_landing",
)
_GROUND_ONLY_SENSORS = ("foot_height_scan", "feet_ground_contact")

# Allowed joint deviation from the default pose while balancing (rad).
# Legs are loose (they must conform to the ball and step), waist stays tight.
_BALANCE_POSE_STD = {
  r".*hip_pitch.*": 0.3,
  r".*hip_roll.*": 0.15,
  r".*hip_yaw.*": 0.15,
  r".*knee.*": 0.35,
  r".*ankle_pitch.*": 0.25,
  r".*ankle_roll.*": 0.15,
  r".*waist_yaw.*": 0.2,
  r".*waist_roll.*": 0.08,
  r".*waist_pitch.*": 0.1,
  r".*shoulder_pitch.*": 0.2,
  r".*shoulder_roll.*": 0.2,
  r".*shoulder_yaw.*": 0.15,
  r".*elbow.*": 0.2,
  r".*wrist.*": 0.3,
}


def _g1_spec_with_both_foot_models() -> mujoco.MjSpec:
  spec = g1_constants.get_spec()
  add_corner_contacts(spec)
  exclude_foot_brace_contacts(spec)
  return spec


def _robot_cfg() -> EntityCfg:
  base = g1_constants.get_g1_robot_cfg()
  delayed_actuators = tuple(
    replace(a, delay_min_lag=ACTION_DELAY_STEPS[0], delay_max_lag=ACTION_DELAY_STEPS[1])
    for a in base.articulation.actuators
  )
  spawn_height = 2.0 * BALL_RADIUS + PELVIS_STAND_HEIGHT + SPAWN_CLEARANCE
  return replace(
    base,
    spec_fn=_g1_spec_with_both_foot_models,
    collisions=tuple(base.collisions) + (CORNER_COLLISION,),
    articulation=replace(base.articulation, actuators=delayed_actuators),
    init_state=replace(base.init_state, pos=(0.0, 0.0, spawn_height)),
  )


def _configure_scene(cfg: ManagerBasedRlEnvCfg) -> None:
  cfg.scene.entities["robot"] = _robot_cfg()
  cfg.scene.entities["ball"] = EntityCfg(
    spec_fn=get_ball_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, BALL_RADIUS)),
  )

  feet_ball_cfg = ContactSensorCfg(
    name=FEET_BALL_SENSOR,
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern=BALL_BODY_NAME, entity="ball"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  kept = tuple(s for s in (cfg.scene.sensors or ()) if s.name not in _GROUND_ONLY_SENSORS)
  cfg.scene.sensors = kept + (feet_ball_cfg,)

  # The ball/ground contact is 6-dimensional (rolling friction): leave headroom.
  cfg.sim.njmax = 400


def _configure_observations(cfg: ManagerBasedRlEnvCfg) -> None:
  actor = cfg.observations["actor"]
  # A real G1 has no direct measurement of its base linear velocity.
  del actor.terms["base_lin_vel"]
  actor.history_length = ACTOR_HISTORY_LENGTH

  critic = cfg.observations["critic"]
  del critic.terms["foot_height"]
  for name in ("foot_air_time", "foot_contact", "foot_contact_forces"):
    critic.terms[name].params["sensor_name"] = FEET_BALL_SENSOR
  critic.terms["ball_pos"] = ObservationTermCfg(func=ball_mdp.ball_pos_in_robot_frame)
  critic.terms["ball_lin_vel"] = ObservationTermCfg(func=ball_mdp.ball_lin_vel_in_robot_frame)
  critic.terms["ball_ang_vel"] = ObservationTermCfg(func=ball_mdp.ball_ang_vel_in_robot_frame)


def _configure_commands(cfg: ManagerBasedRlEnvCfg, max_speed: float, max_yaw_rate: float) -> None:
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.heading_command = False
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.rel_standing_envs = 1.0 if max_speed == 0.0 else 0.3
  twist.ranges = UniformVelocityCommandCfg.Ranges(
    lin_vel_x=(-max_speed, max_speed),
    lin_vel_y=(-max_speed, max_speed),
    ang_vel_z=(-max_yaw_rate, max_yaw_rate),
    heading=None,
  )
  twist.viz.z_offset = 2.0 * BALL_RADIUS + 1.15
  cfg.curriculum.pop("command_vel", None)


def _configure_events(cfg: ManagerBasedRlEnvCfg) -> None:
  # Robot starts slightly off-centre on the ball, with a random heading.
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.04, 0.04),
    "y": (-0.04, 0.04),
    "z": (0.0, 0.02),
    "yaw": (-math.pi, math.pi),
  }
  cfg.events["reset_ball"] = EventTermCfg(
    func=mdp.reset_root_state_uniform,
    mode="reset",
    params={
      "pose_range": {},
      "velocity_range": {},
      "asset_cfg": SceneEntityCfg("ball"),
    },
  )
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)

  cfg.events["push_robot"].interval_range_s = PUSH_INTERVAL_S
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-PUSH_VELOCITY, PUSH_VELOCITY),
    "y": (-PUSH_VELOCITY, PUSH_VELOCITY),
    "roll": (-0.3, 0.3),
    "pitch": (-0.3, 0.3),
    "yaw": (-0.4, 0.4),
  }
  cfg.events["motor_gains"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "kp_range": GAIN_SCALE_RANGE,
      "kd_range": GAIN_SCALE_RANGE,
    },
  )

  # Rubber on rubber: the soles do not get very slippery on a yoga ball.
  cfg.events["foot_friction"].params["ranges"] = (0.5, 1.2)
  foot_geoms = cfg.events["foot_friction"].params["asset_cfg"]
  foot_geoms.geom_names = tuple(foot_geoms.geom_names) + corner_geom_names()
  cfg.events["foot_contact_model"] = EventTermCfg(
    mode="startup",
    func=ball_mdp.randomize_foot_contact_model,
    params={
      "corner_probability": CORNER_FEET_PROBABILITY,
      "lift": INACTIVE_LIFT,
      "capsule_cfg": SceneEntityCfg("robot", geom_names=(CAPSULE_GEOM_REGEX,)),
      "corner_cfg": SceneEntityCfg("robot", geom_names=(CORNER_GEOM_REGEX,)),
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "ranges": JOINT_FRICTION_RANGE,
    },
  )

  ball_geom = SceneEntityCfg("ball", geom_names=(BALL_GEOM_NAME,))
  cfg.events["ball_slide_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={"asset_cfg": ball_geom, "operation": "abs", "axes": [0], "ranges": (0.7, 1.2)},
  )
  cfg.events["ball_roll_friction"] = EventTermCfg(
    mode="startup",
    func=dr.geom_friction,
    params={"asset_cfg": ball_geom, "operation": "abs", "axes": [2], "ranges": (0.005, 0.04)},
  )
  # alpha scales mass and inertia together by exp(2 * alpha): 0.5x .. 2x.
  cfg.events["ball_mass"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("ball", body_names=(BALL_BODY_NAME,)),
      "alpha_range": (-0.35, 0.35),
    },
  )


def _configure_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  for name in _GROUND_ONLY_REWARDS:
    del cfg.rewards[name]

  cfg.rewards["track_linear_velocity"].params["std"] = VELOCITY_TRACKING_STD
  cfg.rewards["track_linear_velocity"].weight = VELOCITY_TRACKING_WEIGHT

  pose_params = cfg.rewards["pose"].params
  pose_params["std_standing"] = dict(_BALANCE_POSE_STD)
  pose_params["std_walking"] = dict(_BALANCE_POSE_STD)

  cfg.rewards["alive"] = RewardTermCfg(func=mdp.is_alive, weight=1.0)
  cfg.rewards["ball_centering"] = RewardTermCfg(
    func=ball_mdp.ball_centering, weight=1.0, params={"std": 0.15}
  )
  cfg.rewards["feet_on_ball"] = RewardTermCfg(
    func=ball_mdp.feet_on_ball, weight=0.5, params={"sensor_name": FEET_BALL_SENSOR}
  )
  cfg.rewards["joint_torques"] = RewardTermCfg(func=mdp.joint_torques_l2, weight=-2.0e-5)


def _configure_terminations(cfg: ManagerBasedRlEnvCfg) -> None:
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(60.0)
  cfg.terminations["fell_off_ball"] = TerminationTermCfg(
    func=ball_mdp.fell_off_ball,
    params={
      "min_height_above_ball_top": MIN_PELVIS_HEIGHT_ABOVE_BALL,
      "ball_radius": BALL_RADIUS,
    },
  )


def g1_yoga_ball_env_cfg(
  play: bool = False, max_speed: float = 0.0, max_yaw_rate: float = 0.0
) -> ManagerBasedRlEnvCfg:
  """G1 balancing on a yoga ball.

  Args:
    play: evaluation mode (no observation noise, no pushes, endless episodes).
    max_speed: largest commanded planar speed [m/s]. 0 means "stand still".
    max_yaw_rate: largest commanded yaw rate [rad/s].
  """
  cfg = unitree_g1_flat_env_cfg(play=False)

  _configure_scene(cfg)
  _configure_observations(cfg)
  _configure_commands(cfg, max_speed, max_yaw_rate)
  _configure_events(cfg)
  _configure_rewards(cfg)
  _configure_terminations(cfg)

  cfg.viewer.distance = 4.0
  cfg.viewer.elevation = -10.0

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

  return cfg
