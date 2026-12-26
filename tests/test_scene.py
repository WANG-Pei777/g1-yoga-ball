import pytest

from sim2sim.scene import PhysicsCondition


def test_decimation_from_timestep():
  assert PhysicsCondition(timestep=0.002, control_dt=0.02).decimation == 10
  assert PhysicsCondition(timestep=0.005, control_dt=0.02).decimation == 4


def test_incompatible_timestep_is_rejected():
  with pytest.raises(ValueError, match="multiple"):
    _ = PhysicsCondition(timestep=0.003, control_dt=0.02).decimation
