"""Builds the actor observation from raw MuJoCo sensor/state data.

Layout must match training: terms are concatenated in `observation_names`
order, and each term carries its own history, oldest sample first.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

# Uniform noise half-widths used during training, re-used for the noisy test condition.
TRAINING_NOISE = {
  "base_ang_vel": 0.2,
  "projected_gravity": 0.05,
  "joint_pos": 0.01,
  "joint_vel": 1.5,
}


@dataclass(frozen=True)
class RawSignals:
  """One control-step snapshot of everything the policy is allowed to see."""

  base_ang_vel: np.ndarray
  projected_gravity: np.ndarray
  joint_pos: np.ndarray  # Relative to the default pose.
  joint_vel: np.ndarray
  actions: np.ndarray  # Previous raw policy output.
  command: np.ndarray  # [vx, vy, yaw_rate]


class ObservationBuilder:
  def __init__(
    self,
    observation_names: tuple[str, ...],
    history_lengths: tuple[int, ...],
    noise_scale: float = 0.0,
    rng: np.random.Generator | None = None,
  ):
    unknown = [n for n in observation_names if n not in RawSignals.__dataclass_fields__]
    if unknown:
      raise ValueError(f"Policy expects observation terms this deployer cannot provide: {unknown}")
    self._names = observation_names
    self._lengths = tuple(max(1, h) for h in history_lengths)
    self._noise_scale = noise_scale
    self._rng = rng or np.random.default_rng(0)
    self._history: dict[str, deque[np.ndarray]] = {}

  def reset(self) -> None:
    self._history = {}

  def _corrupt(self, name: str, value: np.ndarray) -> np.ndarray:
    half_width = TRAINING_NOISE.get(name, 0.0) * self._noise_scale
    if half_width == 0.0:
      return value
    return value + self._rng.uniform(-half_width, half_width, size=value.shape)

  def __call__(self, signals: RawSignals) -> np.ndarray:
    parts = []
    for name, length in zip(self._names, self._lengths, strict=True):
      # np.array copies: the history must not alias an array the caller may reuse.
      value = self._corrupt(name, np.array(getattr(signals, name), dtype=np.float64))
      if name not in self._history:
        # Same convention as training: the first sample back-fills the history.
        self._history[name] = deque([value] * length, maxlen=length)
      else:
        self._history[name].append(value)
      parts.extend(self._history[name])
    return np.concatenate(parts)
