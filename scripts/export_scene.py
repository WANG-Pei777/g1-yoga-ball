"""Export the exact MJCF scene used for training (robot + actuators + ball + floor).

The sim2sim code loads this file in native MuJoCo, so both simulators start
from the same model description. The export is verified field by field against
the model mjlab compiles for training.

Usage: uv run python scripts/export_scene.py
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg

import g1_yoga_ball
from g1_yoga_ball.ball import BALL_MASS, BALL_RADIUS, thin_shell_inertia

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "scene_train"
SCENE_XML = OUTPUT_DIR / "scene.xml"
BALL_BODY_IN_SCENE = "ball/ball"

# The MJCF writer keeps 6 significant digits, hence the relative tolerance.
EXPORT_RTOL = 1e-5

# Model arrays that define the physics. Any mismatch aborts the export.
VERIFIED_FIELDS = (
  "body_mass", "body_inertia", "body_ipos", "body_pos", "body_quat",
  "dof_armature", "dof_damping", "dof_frictionloss", "jnt_range", "jnt_stiffness",
  "geom_size", "geom_pos", "geom_friction", "geom_condim", "geom_priority",
  "geom_contype", "geom_conaffinity", "geom_solref", "geom_solimp", "geom_margin",
  "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_ctrlrange",
  "actuator_trnid", "qpos0",
)


def _write_ball_inertial(xml_path: Path) -> None:
  """MjSpec's XML writer drops the ball's explicit inertia (MuJoCo would then
  recompute it as a solid sphere of water density: 382 kg). Write it back."""
  tree = ET.parse(xml_path)
  ball = next((b for b in tree.iter("body") if b.get("name") == BALL_BODY_IN_SCENE), None)
  if ball is None:
    raise RuntimeError(f"Body '{BALL_BODY_IN_SCENE}' not found in {xml_path}")
  for stale in ball.findall("inertial"):
    ball.remove(stale)
  inertia = thin_shell_inertia(BALL_MASS, BALL_RADIUS)
  inertial = ET.Element(
    "inertial", pos="0 0 0", mass=repr(BALL_MASS), diaginertia=f"{inertia!r} {inertia!r} {inertia!r}"
  )
  ball.insert(0, inertial)
  tree.write(xml_path)


def _verify(reference: mujoco.MjModel, exported: mujoco.MjModel) -> None:
  mismatches = []
  for field in VERIFIED_FIELDS:
    a, b = getattr(reference, field), getattr(exported, field)
    if a.shape != b.shape or not np.allclose(a, b, rtol=EXPORT_RTOL, atol=1e-9):
      mismatches.append(field)
  if mismatches:
    raise RuntimeError(f"Exported scene differs from the training model in: {mismatches}")


def main() -> None:
  env_cfg = load_env_cfg(g1_yoga_ball.STAND_TASK_ID)
  scene = Scene(env_cfg.scene, device="cpu")
  scene.write(OUTPUT_DIR)
  _write_ball_inertial(SCENE_XML)
  _verify(scene.compile(), mujoco.MjModel.from_xml_path(str(SCENE_XML)))
  print(f"Exported and verified {SCENE_XML} ({len(VERIFIED_FIELDS)} model fields match)")


if __name__ == "__main__":
  main()
