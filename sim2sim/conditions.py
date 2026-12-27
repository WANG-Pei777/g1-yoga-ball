"""Named validation conditions: how the MuJoCo test bench differs from training.

Training (mjlab / MuJoCo-Warp): 5 ms physics step, implicitfast integrator,
10 solver / 20 line-search iterations, built-in implicit position servos,
pyramidal friction cone, ball mass 2.5 kg, rolling friction 0.02 m.
"""

from sim2sim.scene import PhysicsCondition

# Closest reproduction of the training physics in native MuJoCo.
MATCHED = PhysicsCondition(
  name="matched", timestep=0.005, explicit_pd=False, solver_iterations=10, ls_iterations=20
)

# Default test bench: finer physics step and an explicit torque-level PD loop,
# the way a real robot's joint controller works.
NOMINAL = PhysicsCondition(name="nominal")

ROBUSTNESS: tuple[PhysicsCondition, ...] = (
  PhysicsCondition(name="raised_soles_15mm", foot_contact="raised_capsules"),
  PhysicsCondition(name="corner_feet", foot_contact="corners"),
  PhysicsCondition(name="elliptic_cone", elliptic_cone=True),
  PhysicsCondition(name="action_delay_10ms", action_delay_s=0.010),
  PhysicsCondition(name="action_delay_20ms", action_delay_s=0.020),
  PhysicsCondition(name="sensor_noise", obs_noise_scale=1.0),
  PhysicsCondition(name="ball_light_0.4x", ball_mass_scale=0.4),
  PhysicsCondition(name="ball_heavy_2.5x", ball_mass_scale=2.5),
  PhysicsCondition(name="ball_low_rolling_resistance", ball_roll_friction=0.002),
  # Softens the ball/floor contact only (time constant 0.02 -> 0.035 s in the contact itself).
  # The sole/ball contact is unchanged: the soles have a higher geom priority.
  PhysicsCondition(name="ball_soft_contact", ball_solref_timeconst=0.05),
  PhysicsCondition(name="slippery_feet_0.4", foot_friction=0.4),
  PhysicsCondition(name="weak_motors_kp0.8", kp_scale=0.8, kd_scale=0.8),
  PhysicsCondition(
    name="combined_hard",
    elliptic_cone=True,
    action_delay_s=0.010,
    obs_noise_scale=1.0,
    ball_mass_scale=0.6,
    ball_roll_friction=0.008,
    foot_friction=0.6,
  ),
)

# A second, independently authored description of the same robot: different foot
# contact geometry (4 corner points instead of 7 capsules, unseen through v3b),
# different joint armature, and 0.3 N·m joint friction. The delivered policy was trained
# with joint friction randomized over 0-0.3 N·m; the first two versions had none.
MENAGERIE = PhysicsCondition(name="menagerie_model", robot_model="menagerie")

# Diagnostics: apply Menagerie's differences one at a time to find which one matters.
DIAGNOSTICS: tuple[PhysicsCondition, ...] = (
  PhysicsCondition(name="train_model+joint_friction_0.3", joint_frictionloss=0.3),
  PhysicsCondition(name="train_model+joint_friction_0.1", joint_frictionloss=0.1),
  PhysicsCondition(name="train_model+uniform_armature_0.01", joint_armature=0.01),
  PhysicsCondition(name="menagerie-joint_friction", robot_model="menagerie", joint_frictionloss=0.0),
  PhysicsCondition(name="menagerie+training_armature", robot_model="menagerie", use_training_armature=True),
  PhysicsCondition(
    name="menagerie_feet_only",
    robot_model="menagerie",
    joint_frictionloss=0.0,
    use_training_armature=True,
  ),
)

# Added after the 14 robustness tests above and reported separately from them: a softer contact
# under the feet as well. Still a rigid sphere, not a deforming ball.
SUPPLEMENTARY: tuple[PhysicsCondition, ...] = (
  PhysicsCondition(
    name="soft_sole_and_floor_contact", ball_solref_timeconst=0.05, foot_solref_timeconst=0.05
  ),
)

ALL = {
  c.name: c for c in (MATCHED, NOMINAL, *ROBUSTNESS, MENAGERIE, *DIAGNOSTICS, *SUPPLEMENTARY)
}
