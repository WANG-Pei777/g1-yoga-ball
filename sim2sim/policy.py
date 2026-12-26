"""ONNX policy loading. Everything the controller needs travels in the ONNX metadata."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class PolicySpec:
  joint_names: tuple[str, ...]
  stiffness: np.ndarray
  damping: np.ndarray
  default_joint_pos: np.ndarray
  action_scale: np.ndarray
  observation_names: tuple[str, ...]
  history_lengths: tuple[int, ...]

  @property
  def num_joints(self) -> int:
    return len(self.joint_names)


class OnnxPolicy:
  """Thin wrapper around an ONNX Runtime session (single-threaded, CPU)."""

  def __init__(self, path: Path):
    if not path.exists():
      raise FileNotFoundError(f"Policy file not found: {path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    self._session = ort.InferenceSession(
      str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    self._input_name = self._session.get_inputs()[0].name
    self.obs_dim = int(self._session.get_inputs()[0].shape[-1])
    self.spec = _parse_spec(self._session.get_modelmeta().custom_metadata_map)

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    batch = obs.astype(np.float32).reshape(1, -1)
    return self._session.run(None, {self._input_name: batch})[0][0]


def _floats(text: str) -> np.ndarray:
  return np.array([float(x) for x in text.split(",")], dtype=np.float64)


def _parse_spec(meta: dict[str, str]) -> PolicySpec:
  required = (
    "joint_names",
    "joint_stiffness",
    "joint_damping",
    "default_joint_pos",
    "action_scale",
    "observation_names",
    "observation_terms_history_length",
  )
  missing = [k for k in required if k not in meta]
  if missing:
    raise ValueError(f"ONNX file lacks metadata keys: {missing}")

  joint_names = tuple(meta["joint_names"].split(","))
  action_scale = _floats(meta["action_scale"])
  if action_scale.size == 1:
    action_scale = np.full(len(joint_names), action_scale[0])
  return PolicySpec(
    joint_names=joint_names,
    stiffness=_floats(meta["joint_stiffness"]),
    damping=_floats(meta["joint_damping"]),
    default_joint_pos=_floats(meta["default_joint_pos"]),
    action_scale=action_scale,
    observation_names=tuple(meta["observation_names"].split(",")),
    history_lengths=tuple(int(x) for x in _floats(meta["observation_terms_history_length"])),
  )
