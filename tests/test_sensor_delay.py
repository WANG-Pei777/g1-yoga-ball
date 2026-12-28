"""Check sensor timing and the archived paired CPU diagnostic without repeating 80 trials."""

import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_sensor_delay as delay
from sim2sim.provenance import file_sha256, simulation_code_sha256
from sim2sim.scene import REPO_ROOT


class IdentityPolicy:
  # Interleave commands/actions and sensors; use distinct history lengths.
  spec = SimpleNamespace(
    num_joints=2,
    observation_names=("command", "joint_pos", "actions", "base_ang_vel", "joint_vel",
                       "projected_gravity"),
    history_lengths=(1, 2, 3, 1, 3, 2),
  )
  obs_dim = 28

  def __call__(self, obs):
    return obs


def test_one_step_sensor_lag_preserves_current_action_and_command_histories():
  actor = delay.DelayedSensors(IdentityPolicy())
  current = np.arange(28)
  previous = current.copy()
  np.testing.assert_array_equal(actor(current), current)
  for _ in range(3):
    current += 100  # Reuse the caller's buffer, so aliasing the previous input would fail.
    expected = previous.copy()
    expected[:3] = current[:3]     # command
    expected[7:13] = current[7:13]  # three two-joint actions
    before = current.copy()
    np.testing.assert_array_equal(actor(current), expected)
    np.testing.assert_array_equal(current, before)
    previous = before
  np.testing.assert_array_equal(delay.DelayedSensors(IdentityPolicy())(current), current)


@pytest.fixture
def archive():
  return json.loads((REPO_ROOT / "results/diagnostics/sensor_delay.json").read_text())


def test_controls_replay_the_existing_episodes(archive):
  assert archive["script_sha256"] == file_sha256(Path(delay.__file__))
  assert archive["policy_sha256"] == file_sha256(delay.POLICY)
  assert archive["code"]["simulation_sha256"] == simulation_code_sha256()
  comparison = delay.compare_reference(archive["episodes"], archive)
  assert comparison == archive["reference"]
  assert comparison["compared"] == 40 and comparison["different_rows"] == []
  # An altered trajectory must be noticed even if the success count did not change.
  row = next(e for e in archive["episodes"] if e["case"] == "action_delay_20ms")
  row["max_ball_excursion"] += 0.05
  changed = delay.compare_reference(archive["episodes"], archive)["different_rows"]
  assert changed == [{"case": row["case"], "seed": row["seed"]}]


def test_paired_archive_covers_all_conditions_and_seeds(archive):
  assert archive["duration_cap"] == 60 and archive["seeds"] == list(range(20))
  assert set(archive["summary"]) == set(archive["conditions"]) == set(delay.CASES)
  assert len(archive["episodes"]) == 80
  for name, (condition, lag) in delay.CASES.items():
    assert archive["conditions"][name] == {
      **asdict(condition), "sensor_delay_s": 0.02 if lag else 0.0,
    }
    group = [e for e in archive["episodes"] if e["case"] == name]
    assert sorted(e["seed"] for e in group) == list(range(20))
    assert all(not (e["mujoco_warnings"] or e["nonfinite_steps"] or e["time_rewinds"]) for e in group)
    passed = [e for e in group if e["survived"]]
    assert all(e["survival_time"] == pytest.approx(60) for e in passed)
    assert archive["summary"][name] == {
      "episodes": 20,
      "survived": len(passed),
      "within_1m": sum(e["max_ball_excursion"] <= 1 for e in passed),
      "mean_survival_time": fmean(e["survival_time"] for e in group),
      "mean_max_ball_excursion": fmean(e["max_ball_excursion"] for e in group),
    }
  assert delay.summarize(archive["episodes"]) == archive["summary"]
  archive["episodes"][0] = archive["episodes"][1]
  with pytest.raises(ValueError, match="repeated"):
    delay.summarize(archive["episodes"])


def test_report_rejects_wrong_delay_experiment(tmp_path, archive):
  from report.inputs import _load_sensor_delay

  ref = json.loads(delay.REFERENCE.read_text())
  path = tmp_path / "experiment.json"
  for target, key, new in (
    (archive, "script_sha256", "0" * 64),
    (archive["conditions"]["both_delay_20ms"], "sensor_delay_s", 0),
    (archive["summary"]["both_delay_20ms"], "survived", 1),
    (archive["episodes"][0], "seed", archive["episodes"][1]["seed"]),
  ):
    old = target[key]
    target[key] = new
    path.write_text(json.dumps(archive))
    with pytest.raises(ValueError, match="ensor delay"):
      _load_sensor_delay(REPO_ROOT, path, ref)
    target[key] = old
