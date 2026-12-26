import numpy as np
import pytest

from sim2sim.observation import ObservationBuilder, RawSignals


def _signals(value: float) -> RawSignals:
  return RawSignals(
    base_ang_vel=np.full(3, value),
    projected_gravity=np.array([0.0, 0.0, -1.0]),
    joint_pos=np.full(2, value),
    joint_vel=np.full(2, value),
    actions=np.full(2, value),
    command=np.zeros(3),
  )


def test_first_sample_backfills_history():
  builder = ObservationBuilder(("base_ang_vel", "joint_pos"), (3, 2))

  obs = builder(_signals(1.0))

  assert obs.shape == (3 * 3 + 2 * 2,)
  assert np.all(obs == 1.0)


def test_history_is_term_major_and_oldest_first():
  builder = ObservationBuilder(("base_ang_vel", "joint_pos"), (2, 2))
  builder(_signals(1.0))

  obs = builder(_signals(2.0))

  expected = np.concatenate([np.full(3, 1.0), np.full(3, 2.0), np.full(2, 1.0), np.full(2, 2.0)])
  np.testing.assert_array_equal(obs, expected)


def test_zero_history_length_means_single_sample():
  builder = ObservationBuilder(("command",), (0,))

  assert builder(_signals(0.0)).shape == (3,)


def test_unknown_term_is_rejected():
  with pytest.raises(ValueError, match="cannot provide"):
    ObservationBuilder(("base_lin_vel",), (1,))


def test_noise_stays_within_training_bounds():
  builder = ObservationBuilder(("joint_pos",), (1,), noise_scale=1.0, rng=np.random.default_rng(1))

  obs = builder(_signals(0.0))

  assert np.all(np.abs(obs) <= 0.01) and np.any(obs != 0.0)
