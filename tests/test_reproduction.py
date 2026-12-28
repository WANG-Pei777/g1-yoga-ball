import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from sim2sim.compare import check_exact, compare
from sim2sim.evaluate import summarize, summarize_monitor
from sim2sim.position_hold import BIAS, CASES, LIMIT, PositionHold
from sim2sim.position_hold import summarize as summarize_hold

ROOT = Path(__file__).resolve().parents[1]


ARCHIVE = "archive_524da5e"  # Results of the code before the observation fix.
SYNCED = "archive_a6278df"  # Observations fixed, before updating the exported scene.
OLD = ["stand_v1", "stand_v2", "stand_v3b", "stand_v3b_macos", "walk_v2", "walk_v3b"]
CURRENT = ["stand_v3b", "soft_contact_stand_v3b", "directions_walk_v2", "directions_walk_v3b"]


@pytest.mark.parametrize(
  "name",
  [
    *CURRENT,
    "linux/stand_v3b", "linux/stand_v4_selected", "linux/quick",
    *(f"{ARCHIVE}/{name}" for name in OLD),
    f"{SYNCED}/stand_v3b",
    f"{SYNCED}/soft_contact_stand_v3b",
  ],
)
def test_policy_and_summary(name):
  payload = json.loads((ROOT / f"results/{name}.json").read_text())
  policy = (ROOT / "checkpoints" / payload["policy_file"]).read_bytes()
  assert payload["policy_sha256"] == hashlib.sha256(policy).hexdigest()
  if not name.startswith(f"{ARCHIVE}/"):
    assert payload["monitor"] == summarize_monitor(payload["episodes"])
  rows = summarize(payload["episodes"])
  for row, saved in zip(rows, payload["summary"], strict=True):
    for key, value in row.items():
      if isinstance(value, str):
        assert value == saved[key]
      else:
        assert value == pytest.approx(saved[key], abs=1e-10, rel=1e-10)


@pytest.fixture
def sample():
  data = json.loads((ROOT / "results/stand_v3b.json").read_text())
  data["episodes"] = data["episodes"][:2]
  return data


def test_comparison_by_seed(sample):
  run = copy.deepcopy(sample)
  run["episodes"].reverse()
  run["episodes"][0].update(survived=False, failure_reason="tipped_over", survival_time=40)
  result = compare(sample, run)
  assert len(result["changed_outcomes"]) == 1
  assert result["changed_outcomes"][0]["key"] == ("stand", "matched", 1)
  assert result["groups"][0]["survival_time"]["mae"] == pytest.approx(10)


def test_comparison_rejects_missing_and_duplicate_episodes(sample):
  run = copy.deepcopy(sample)
  run["episodes"].pop()
  with pytest.raises(ValueError, match="Coverage"):
    compare(sample, run)
  assert compare(sample, run, subset=True)["missing"] == 1
  run["episodes"] *= 2
  with pytest.raises(ValueError, match="Duplicate"):
    compare(sample, run, subset=True)


@pytest.mark.parametrize("field", ["policy_sha256", "push", "mujoco_version"])
def test_comparison_rejects_incompatible_inputs(sample, field):
  with pytest.raises(ValueError, match=field):
    compare(sample, {**sample, field: "changed"})


def test_comparison_rejects_changed_condition_settings(sample):
  run = copy.deepcopy(sample)
  run["conditions"]["matched"]["foot_friction"] = 0.1
  with pytest.raises(ValueError, match="Different conditions: matched"):
    compare(sample, run)


def test_comparison_tells_code_changes_from_reproductions(sample):
  other_code = {**sample, "code": {**sample["code"], "simulation_sha256": "0" * 64}}
  other_platform = {**sample, "platform": "elsewhere"}

  assert compare(sample, sample)["relation"] == "same simulation code, same platform"
  assert "different platforms" in compare(sample, other_platform)["relation"]
  assert "not a reproduction" in compare(sample, other_code)["relation"]


def test_pose_command_rotates_and_saturates():
  xy = np.array([0.1, 0.0])
  forward = PositionHold()(xy, [1, 0, 0, 0], 0.02)
  backward = PositionHold()(xy, [0, 0, 0, 1], 0.02)
  assert forward[0] < BIAS[0] < backward[0]
  assert [forward[1], backward[1]] == pytest.approx([BIAS[1]] * 2)
  assert PositionHold()(100 * xy, [1, 0, 0, 0], 0.02)[0] == -LIMIT


def test_fall_inside_one_metre_is_failure():
  rows = []
  for case in CASES:
    for assisted in (True, False):
      rows.append(
        {"case": case, "assisted": assisted, "survived": False, "max_ball_excursion": 0.1}
      )
  assert all(row["within_1m"] == 0 for row in summarize_hold(rows))


@pytest.mark.parametrize("directory", [ARCHIVE, SYNCED, "."])
def test_hold_trial_pairs_and_summary(directory):
  data = json.loads((ROOT / "results" / directory / "position_hold.json").read_text())
  assert data["summary"] == summarize_hold(data["episodes"])
  assert (
    hashlib.sha256((ROOT / "checkpoints/walk_v3b.onnx").read_bytes()).hexdigest()
    == data["policy_sha256"]
  )
  seeds = list(range(1000, 1020))
  assert data["duration"] == 60
  assert len(data["episodes"]) == len(CASES) * 2 * len(seeds)
  assert set(data["conditions"]) == set(CASES)
  assert sorted(e["seed"] for e in data["nominal_bias_only"]) == seeds
  if directory != ARCHIVE:
    for e in [*data["episodes"], *data["nominal_bias_only"]]:
      assert e["mujoco_warnings"] == e["time_rewinds"] == e["nonfinite_steps"] == 0
  for row in data["summary"]:
    assert (
      sorted(
        e["seed"]
        for e in data["episodes"]
        if e["case"] == row["case"] and e["assisted"] == row["assisted"]
      )
      == seeds
    )


def test_linux_macos_comparison_of_the_old_code_is_unchanged():
  ref, replay, saved = [
    json.loads((ROOT / f"results/{ARCHIVE}/{name}.json").read_text())
    for name in ("stand_v3b", "stand_v3b_macos", "replay_macos")
  ]
  result = json.loads(json.dumps(compare(ref, replay)))
  assert {key: result[key] for key in saved} == saved
  assert saved["compared"] == 2800
  assert [e["key"] for e in saved["changed_outcomes"]] == [["push", "150N", 73]]

def test_changed_failure_criteria_block_comparison(sample):
  changed = copy.deepcopy(sample)
  changed["failure_criteria"]["max_tilt_deg"] += 1
  with pytest.raises(ValueError, match="failure_criteria"):
    compare(sample, changed)


def test_strict_replay_rejects_trajectory_drift_even_if_outcomes_match(sample):
  replay = copy.deepcopy(sample)
  replay["episodes"] = replay["episodes"][1:]
  check_exact(sample, replay)
  replay["episodes"][0]["mean_ball_speed"] += 1e-8
  assert not compare(sample, replay, subset=True)["changed_outcomes"]
  with pytest.raises(ValueError, match="Episode fields differ"):
    check_exact(sample, replay)


def test_strict_replay_checks_selected_trials_script():
  reference = json.loads((ROOT / "results/v4/stand_v4_selected.json").read_text())
  replay = {**reference, "episodes": reference["episodes"][:2]}
  assert compare(reference, replay, subset=True)["compared"] == 2
  check_exact(reference, replay)
  replay["selection_script_sha256"] = "0" * 64
  with pytest.raises(ValueError, match="selection_script_sha256"):
    check_exact(reference, replay)
  del replay["selection_script_sha256"]
  with pytest.raises(ValueError, match="selection_script_sha256"):
    check_exact(replay, replay)


@pytest.mark.parametrize("missing", ["reference", "replay"])
def test_strict_replay_rejects_one_sided_script_hash(sample, missing):
  recorded = {**sample, "selection_script_sha256": "a" * 64}
  pair = (sample, recorded) if missing == "reference" else (recorded, sample)
  with pytest.raises(ValueError, match="selection_script_sha256"):
    check_exact(*pair)


@pytest.mark.parametrize("digest", [None, 123, "a" * 63, "g" * 64])
def test_strict_replay_rejects_matching_invalid_script_hashes(sample, digest):
  sample["selection_script_sha256"] = digest
  with pytest.raises(ValueError, match="selection_script_sha256"):
    check_exact(sample, sample)


def test_independent_quick_replay_matches_every_field():
  reference = json.loads((ROOT / "results/stand_v3b.json").read_text())
  replay = json.loads((ROOT / "results/diagnostics/quick_stand_v3b.json").read_text())
  paired = compare(reference, replay, subset=True)
  assert paired["compared"] == 122
  assert paired["missing"] == 2678
  assert not paired["changed_outcomes"]
  check_exact(reference, replay)


def test_compare_command_exit_status(tmp_path, sample):
  import subprocess
  import sys

  ref = tmp_path / "ref.json"
  replay = tmp_path / "replay.json"
  ref.write_text(json.dumps(sample))

  def check(expected, *options):
    result = subprocess.run(
      [sys.executable, "-m", "sim2sim.compare", str(ref), str(replay), *options],
      cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == expected, result.stderr
    assert "Traceback" not in result.stderr
    return result

  check(2)  # Missing input.
  replay.write_text("not JSON")
  check(2)
  replay.write_text(json.dumps({**sample, "episodes": sample["episodes"][:1]}))
  assert "Coverage mismatch" in check(2).stderr
  assert "Compared 1, missing 1" in check(0, "--subset").stdout
  sample["episodes"][0]["mean_ball_speed"] += 0.001
  replay.write_text(json.dumps(sample))
  check(0)
  assert "Exact comparison failed" in check(1, "--exact").stderr
  sample["episodes"][0].update(survived=False, failure_reason="fell_off_ball")
  replay.write_text(json.dumps(sample))
  assert "changed outcomes 1" in check(1).stdout
