"""Two interchangeable models of how the G1's sole touches the ball.

* "capsules": mjlab's default foot (7 thin capsules side by side). On a sphere
  every capsule touches at one point, all on a line across the foot, so the
  foot can rock freely about that line: close to a point contact.
* "corners": 4 small spheres at the corners of the sole (the layout used by
  the MuJoCo Menagerie G1). The foot sits on the ball like a plate and the
  ankle can transmit a moment to the ball.

Policies through v3b saw capsules only, sometimes raised. The corrected training
model enables both sets and lifts one. During motion the lifted set may still make
contact. Native validation explicitly disables the unselected set.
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
# This offset is a training approximation, not a guarantee of separation.
# Do not change it for existing experiments. See scripts/audit_feet.py.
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

  Raised capsules can reach the brace during ankle pitch. This body-pair
  exclusion also affects the selected sole and is part of the scene definition.
  """
  for side in ("left", "right"):
    spec.add_exclude(
      name=f"{side}_sole_brace",
      bodyname1=f"{side}_knee_link",
      bodyname2=f"{side}_ankle_roll_link",
    )
