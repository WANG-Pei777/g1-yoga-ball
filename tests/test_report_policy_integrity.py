"""Changing a report input path must not silently relabel the evaluated policy."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from report import inputs

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "report/report_config.json"


@pytest.fixture
def walk():
  return json.loads(CONFIG.read_text())["walk"]


def test_report_rejects_reusing_b_for_a(monkeypatch):
  config = json.loads(CONFIG.read_text())
  config["walk"][0]["evaluation"] = config["walk"][1]["evaluation"]
  load = inputs._load_json
  monkeypatch.setattr(inputs, "_load_json", lambda path: config if path == CONFIG else load(path))
  with pytest.raises(ValueError, match="same evaluation file"):
    inputs.load_inputs(CONFIG)


def test_policy_slots_have_a_fixed_order(walk):
  for entries in (walk[::-1], walk[:1], [walk[0], walk[0]], [*walk, walk[1]]):
    with pytest.raises(ValueError, match="Walk A then Walk B"):
      inputs._load_walk(ROOT, entries)


def test_swapping_only_evaluation_paths_is_rejected(walk):
  a, b = walk
  a["evaluation"], b["evaluation"] = b["evaluation"], a["evaluation"]
  with pytest.raises(ValueError, match="walk_v2.onnx"):
    inputs._load_walk(ROOT, walk)


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize(("field", "value"), [
  ("policy_file", "different.onnx"),
  ("policy_sha256", "0" * 64),
  ("walk_speed", 0.25),
])
def test_walk_checks_both_slots(tmp_path, walk, slot, field, value):
  record = json.loads((ROOT / walk[slot]["evaluation"]).read_text())
  replay = tmp_path / "new_run.json"
  replay.write_text(json.dumps(record))
  walk[slot]["evaluation"] = str(replay)
  assert inputs._load_walk(ROOT, walk)[slot][1].policy_file == record["policy_file"]
  record[field] = value
  replay.write_text(json.dumps(record))
  with pytest.raises(ValueError, match="policy or hash|speed commands"):
    inputs._load_walk(ROOT, walk)


def test_walk_reads_the_actual_checkpoint(tmp_path, walk):
  for entry in walk:
    entry["evaluation"] = str(ROOT / entry["evaluation"])
  (tmp_path / "checkpoints").mkdir()
  (tmp_path / "checkpoints/walk_v2.onnx").write_bytes(b"wrong checkpoint")
  with pytest.raises(ValueError, match="walk_v2.onnx"):
    inputs._load_walk(tmp_path, walk)


def test_auxiliary_results_require_matching_policy_names_and_hashes():
  report = inputs.load_inputs(CONFIG)
  torque = {**report.torque, "policy_file": "walk_v3b.onnx"}
  with pytest.raises(ValueError, match="Supplementary"):
    inputs._check_consistency(replace(report, torque=torque))
  hold = {**report.hold, "policy_file": "walk_v2.onnx"}
  with pytest.raises(ValueError, match="Position feedback"):
    inputs._check_consistency(replace(report, hold=hold))


@pytest.mark.parametrize("error", ["missing", "duplicate", "summary", "velocity"])
def test_walk_verifies_raw_trials_against_summary(tmp_path, walk, error):
  record = json.loads((ROOT / walk[0]["evaluation"]).read_text())
  if error == "missing":
    record["episodes"].pop(0)
  elif error == "duplicate":
    record["episodes"][1] = record["episodes"][0]
  elif error == "summary":
    record["summary"][0]["success_rate"] = 0.99
  else:
    record["summary"][0]["mean_heading_velocity_xy"][0] += 0.2
  path = tmp_path / "edited.json"
  path.write_text(json.dumps(record))
  walk[0]["evaluation"] = str(path)
  with pytest.raises(ValueError, match="mismatch"):
    inputs._load_walk(ROOT, walk)


@pytest.mark.parametrize("slot", ["versions", "paired_stand", "quick"])
def test_report_rejects_linux_baseline(monkeypatch, slot):
  config = json.loads(CONFIG.read_text())
  if slot == "versions":
    config[slot][-1]["evaluation"] = "results/linux/stand_v3b.json"
  else:
    config[slot] = "results/linux/" + ("quick.json" if slot == "quick" else "stand_v4_selected.json")
  load = inputs._load_json
  monkeypatch.setattr(inputs, "_load_json", lambda path: config if path == CONFIG else load(path))
  with pytest.raises(ValueError, match=r"linux/.*macOS.*sim2sim.compare"):
    inputs.load_inputs(CONFIG)
