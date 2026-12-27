"""Contact checks runnable without torch, Warp or a GPU."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from scripts.audit_feet import THRESHOLD_N, Loads, audit
from scripts.smoke_test import FootContacts
from sim2sim.feet import INACTIVE_LIFT
from sim2sim.scene import REPO_ROOT, TRAIN_SCENE_XML


def test_mixed_load_duration_and_peak():
  stats = Loads()
  for step, unused in enumerate((0, 2, 3, THRESHOLD_N, 4), 1):
    stats.update(step * 0.005, 100, unused)
  result = stats.result(5, 0.005)
  assert result["mixed_steps"] == 3
  assert result["mixed_fraction"] == 0.6
  assert result["mixed_total_s"] == 0.015
  assert result["mixed_longest_s"] == 0.01
  assert result["first_mixed"] == {"step_end_s": 0.01, "assigned_N": 100, "unused_N": 2}
  assert result["unused_peak_N"] == 4


def test_short_paired_cpu_audit():
  data = audit(REPO_ROOT / "checkpoints/stand_v3b.onnx", seeds=1, seconds=0.3)
  assert len(data["cases"]) == 4
  for case in data["cases"]:
    assert case["steps"] == 60
    assert case["condition"]["foot_contact"] == case["assigned"]
    episode = case["episodes"][0]
    for foot in ("left", "right"):
      assert episode[foot]["assigned_peak_N"] > THRESHOLD_N
      if case["unused"] == "disabled":
        assert episode[foot]["unused_peak_N"] == 0
        assert episode[foot]["mixed_steps"] == 0


@pytest.fixture
def two_worlds():
  model = mujoco.MjModel.from_xml_path(str(TRAIN_SCENE_XML))
  positions = np.stack((model.geom_pos, model.geom_pos))
  for i in range(model.ngeom):
    name = model.geom(i).name
    if "_foot" in name:
      positions[int("_corner" in name), i, 2] += INACTIVE_LIFT
  return model, positions


def _contacts(rows):
  def array(values):
    return SimpleNamespace(numpy=lambda: np.asarray(values))

  return SimpleNamespace(
    nacon=array([len(rows)]),
    contact=SimpleNamespace(
      geom=array([[a, b] for _, a, b in rows]),
      worldid=array([w for w, _, _ in rows]),
      dist=array([-0.002] * len(rows)),
    ),
  )


def test_preflight_uses_first_episode_and_reports_mixed_samples(two_worlds):
  m, positions = two_worlds
  tracker = FootContacts(m, positions, 2)
  ball, corner, capsule = tracker.ball, tracker.corners[0], tracker.capsules[0]
  tracker.update(_contacts([(0, ball, corner), (1, capsule, ball)]), np.array([True, True]))
  tracker.update(
    _contacts([(0, ball, capsule), (0, ball, corner), (1, corner, ball)]), np.array([True, False])
  )
  tracker.validate()
  np.testing.assert_array_equal(tracker.both, [1, 0])
  np.testing.assert_array_equal(tracker.samples, [2, 1])
  np.testing.assert_array_equal(tracker.other_only, [0, 0])


def test_preflight_rejects_missing_intended_contacts(two_worlds):
  m, positions = two_worlds
  tracker = FootContacts(m, positions, 2)
  ball, capsule = tracker.ball, tracker.capsules[0]
  tracker.update(_contacts([(0, ball, capsule), (1, ball, capsule)]), np.array([True, True]))
  with pytest.raises(RuntimeError, match=r"worlds \[0\]"):
    tracker.validate()


def test_preflight_rejects_disabled_or_misplaced_corner(two_worlds):
  m, positions = two_worlds
  corner = m.geom("robot/right_foot_corner4").id
  positions[1, corner, 2] -= INACTIVE_LIFT
  with pytest.raises(RuntimeError, match="heights"):
    FootContacts(m, positions, 2)
  m.geom_contype[corner] = 0
  with pytest.raises(RuntimeError, match="collisions disabled"):
    FootContacts(m, positions, 2)
