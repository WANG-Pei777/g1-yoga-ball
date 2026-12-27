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


def _command_signals(command: np.ndarray) -> RawSignals:
  zeros = np.zeros(2)
  return RawSignals(np.zeros(3), np.zeros(3), zeros, zeros, zeros, command)


def test_history_keeps_snapshots_when_the_caller_reuses_its_array():
  """Regression: all five history slots pointed at one array and showed its latest value."""
  builder = ObservationBuilder(("command",), (5,))
  shared = np.zeros(3)
  for value in (1.0, 2.0, 3.0, 4.0, 5.0):
    shared[:] = value
    obs = builder(_command_signals(shared))

  np.testing.assert_array_equal(obs.reshape(5, 3)[:, 0], [1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.mark.parametrize("name", list(RawSignals.__dataclass_fields__))
def test_no_term_aliases_its_input(name):
  builder = ObservationBuilder((name,), (2,))
  signals = _signals(1.0)
  first = builder(signals)

  getattr(signals, name)[:] = 99.0

  second = builder(_signals(1.0))
  np.testing.assert_array_equal(first, second)


def test_reset_starts_a_new_history():
  builder = ObservationBuilder(("command",), (3,))
  builder(_command_signals(np.full(3, 1.0)))
  builder.reset()

  obs = builder(_command_signals(np.full(3, 7.0)))

  np.testing.assert_array_equal(obs, np.full(9, 7.0))


def test_position_hold_history_holds_five_different_commands():
  from sim2sim.position_hold import PositionHold

  builder, controller, sent = ObservationBuilder(("command",), (5,)), PositionHold(), []
  for i in range(5):
    command = controller(np.array([0.003 * i, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), 0.02)
    sent.append(float(command[0]))
    obs = builder(_command_signals(command))

  assert len(set(sent)) == 5
  np.testing.assert_array_equal(obs.reshape(5, 3)[:, 0], sent)
