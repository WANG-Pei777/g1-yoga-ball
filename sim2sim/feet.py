"""Two interchangeable models of how the G1's sole touches the ball.

* "capsules": mjlab's default foot (7 thin capsules side by side). On a sphere
  every capsule touches at one point, all on a line across the foot, so the
  foot can rock freely about that line: close to a point contact.
* "corners": 4 small spheres at the corners of the sole (the layout used by
  the MuJoCo Menagerie G1). The foot sits on the ball like a plate and the
  ankle can transmit a moment to the ball.

A real rubber sole on a soft ball lies somewhere in between, so training
randomizes between the two and validation tests both.
"""

import mujoco

FOOT_CONTACT_MODELS = ("capsules", "raised_capsules", "corners")
ANKLE_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
# Corner positions in the ankle-roll-link frame [m] (from Menagerie's g1.xml).
CORNER_POSITIONS = (
  (-0.05, 0.025, -0.03),
  (-0.05, -0.025, -0.03),
  (0.12, 0.03, -0.03),
  (0.12, -0.03, -0.03),
)
CORNER_RADIUS = 0.005
CORNER_FRICTION = 0.6
# Training keeps both geom sets collidable and moves the set an environment does not use
# this far up into the foot. With all 4 corners on a 0.45 m ball the surface bulges 9 mm
# into the sole, so raised capsules stay 6 mm clear of it.
# Do not raise it: at 0.018 m and above the capsules run into the ankle linkage's
# own collision geometry (tests/test_scene.py guards this).
INACTIVE_LIFT = 0.015

CAPSULE_GEOM_REGEX = r"^(left|right)_foot[1-7]_collision$"
CORNER_GEOM_REGEX = r"^(left|right)_foot_corner[1-4]$"


def corner_geom_names() -> tuple[str, ...]:
  return tuple(
    f"{side}_foot_corner{i + 1}" for side in ("left", "right") for i in range(len(CORNER_POSITIONS))
  )


def add_corner_contacts(spec: mujoco.MjSpec) -> None:
  """Add the 4-corner contact set to both feet of a G1 spec."""
  for body_name in ANKLE_BODIES:
    side = body_name.split("_")[0]
    body = spec.body(body_name)
    if body is None:
      raise KeyError(f"Body '{body_name}' not found in robot spec")
    for i, pos in enumerate(CORNER_POSITIONS):
      body.add_geom(
        name=f"{side}_foot_corner{i + 1}",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(CORNER_RADIUS, 0.0, 0.0),
        pos=pos,
        condim=3,
        priority=1,
        friction=(CORNER_FRICTION, 0.005, 0.0001),
        contype=1,
        conaffinity=1,
        group=3,
        mass=0.0,
      )


def exclude_foot_brace_contacts(spec: mujoco.MjSpec) -> None:
  """Stop the soles from colliding with the knee link's ankle-linkage brace.

  Raised (inactive) capsules reach that brace when the ankle pitches. The real foot
  cannot: the ankle's joint limits stop it first.
  """
  for side in ("left", "right"):
    spec.add_exclude(
      name=f"{side}_sole_brace",
      bodyname1=f"{side}_knee_link",
      bodyname2=f"{side}_ankle_roll_link",
    )
