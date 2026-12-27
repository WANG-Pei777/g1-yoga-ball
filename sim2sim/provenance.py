"""Records what produced a result file: policy, library versions, platform and simulation code."""

import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import mujoco

from sim2sim.rollout import MAX_TILT, MIN_PELVIS_HEIGHT_ABOVE_BALL
from sim2sim.scene import REPO_ROOT, TRAIN_SCENE_XML, MENAGERIE_G1_XML
from sim2sim.sensing import OBSERVATION_SYNC

# The simulation core shared by all experiments. Test schedules (evaluate.py), the position
# controller (position_hold.py) and the pinned Menagerie model are not covered: each result
# file stores their settings, and the git commit identifies the rest.
SIMULATION_SOURCES = (
  "ball.py", "conditions.py", "feet.py", "monitor.py", "observation.py",
  "policy.py", "rollout.py", "scene.py", "sensing.py",
)


def file_sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def simulation_code_sha256() -> str:
  """One hash over the simulation sources and the exported scene."""
  digest = hashlib.sha256()
  for path in (*(REPO_ROOT / "sim2sim" / name for name in SIMULATION_SOURCES), TRAIN_SCENE_XML):
    digest.update(path.name.encode())
    digest.update(path.read_bytes())
  return digest.hexdigest()


def _git_commit() -> str | None:
  """Current commit, with "-dirty" when tracked files differ. None outside a checkout."""
  try:
    result = subprocess.run(
      ["git", "describe", "--always", "--abbrev=40", "--dirty", "--exclude=*"],
      cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
  except (OSError, subprocess.CalledProcessError):
    return None
  return result.stdout.strip()


def source_fingerprints() -> dict:
  """Identify executed sources even when the local branch has not been committed."""
  files = [REPO_ROOT / "sim2sim" / name for name in (
    *SIMULATION_SOURCES, "evaluate.py", "provenance.py", "endurance.py",
    "actuator_diagnostics.py", "position_hold.py",
  )]
  files += [TRAIN_SCENE_XML, REPO_ROOT / "uv.lock"]
  return {str(p.relative_to(REPO_ROOT)): file_sha256(p) for p in files}


def provenance(policy_path: Path) -> dict:
  return {
    "policy_file": policy_path.name,
    "policy_sha256": file_sha256(policy_path),
    "mujoco_version": mujoco.__version__,
    "platform": platform.platform(),
    "software": {
      "python": platform.python_version(),
      "numpy": version("numpy"),
      "onnxruntime": version("onnxruntime"),
      "machine": platform.machine(),
    },
    "code": {
      "simulation_sha256": simulation_code_sha256(),
      "git_commit": _git_commit(),
      "source_sha256": source_fingerprints(),
      "menagerie_xml_sha256": file_sha256(MENAGERIE_G1_XML) if MENAGERIE_G1_XML.exists() else None,
      "observation_sync": OBSERVATION_SYNC,
    },
    "failure_criteria": {
      "min_pelvis_height_above_ball_top_m": MIN_PELVIS_HEIGHT_ABOVE_BALL,
      "max_tilt_deg": round(float(MAX_TILT) * 57.29577951308232, 6),
      "note": "checked every 20 ms on body poses one physics step old, as in training",
    },
  }
