"""Yoga ball model shared by the training task and the sim2sim scene.

The ball is a rigid hollow sphere. Deformation of a real yoga ball is not
modelled; its two main effects (energy loss while rolling, soft contact) are
approximated by a rolling-friction coefficient and the contact solver softness.
"""

import mujoco

BALL_RADIUS = 0.45  # [m] 90 cm diameter ball.
BALL_MASS = 2.5  # [kg]
BALL_SLIDE_FRICTION = 1.0
BALL_TORSION_FRICTION = 0.02  # [m]
BALL_ROLL_FRICTION = 0.02  # [m] rolling resistance (stands in for deformation loss).
BALL_RGBA = (0.20, 0.55, 0.85, 1.0)
BALL_STRIPE_RGB = (0.95, 0.95, 0.95)
BALL_TEXTURE_NAME = "ball_texture"
BALL_MATERIAL_NAME = "ball_material"

BALL_BODY_NAME = "ball"
BALL_GEOM_NAME = "ball_geom"


def thin_shell_inertia(mass: float, radius: float) -> float:
  """Moment of inertia of a thin spherical shell about its centre."""
  return 2.0 / 3.0 * mass * radius**2


def add_ball_material(spec: mujoco.MjSpec) -> None:
  """Checker pattern so the ball's rolling is visible. Purely cosmetic."""
  spec.add_texture(
    name=BALL_TEXTURE_NAME,
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
    rgb1=BALL_RGBA[:3],
    rgb2=BALL_STRIPE_RGB,
    width=256,
    height=256,
  )
  material = spec.add_material(name=BALL_MATERIAL_NAME, texrepeat=(4, 2), texuniform=False)
  material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = BALL_TEXTURE_NAME


def add_ball(
  parent: mujoco.MjsBody,
  radius: float = BALL_RADIUS,
  mass: float = BALL_MASS,
  roll_friction: float = BALL_ROLL_FRICTION,
  pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
  material: str | None = None,
) -> mujoco.MjsBody:
  """Attach a free-floating hollow ball to ``parent`` and return its body."""
  body = parent.add_body(name=BALL_BODY_NAME, pos=pos)
  body.add_freejoint(name="ball_joint")
  inertia = thin_shell_inertia(mass, radius)
  body.mass = mass
  body.inertia = (inertia, inertia, inertia)
  body.explicitinertial = True
  body.add_geom(
    name=BALL_GEOM_NAME,
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=(radius, 0.0, 0.0),
    rgba=BALL_RGBA if material is None else (1.0, 1.0, 1.0, 1.0),
    material=material or "",
    condim=6,
    friction=(BALL_SLIDE_FRICTION, BALL_TORSION_FRICTION, roll_friction),
  )
  return body


def get_ball_spec() -> mujoco.MjSpec:
  """Stand-alone ball spec used as an mjlab entity."""
  spec = mujoco.MjSpec()
  add_ball_material(spec)
  add_ball(spec.worldbody, material=BALL_MATERIAL_NAME)
  return spec
