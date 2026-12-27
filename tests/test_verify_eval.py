"""Exercise the batch delivery gate, including the smaller four-direction experiment."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.verify_eval import verify

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/archive_524da5e"


def audit(path, policy, task, *, current=False):
  return verify(
    argparse.Namespace(
      results=path,
      policy=ROOT / f"checkpoints/{policy}.onnx",
      task=task,
      require_current=current,
    )
  )


@pytest.mark.parametrize(
  ("name", "policy", "task", "count"),
  [
    ("stand_v3b", "stand_v3b", "stand", 2800),
    ("directions_walk_v2", "walk_v2", "directions", 400),
    ("directions_walk_v3b", "walk_v3b", "directions", 400),
    ("soft_contact_stand_v3b", "stand_v3b", "supplementary", 100),
  ],
)
def test_delivery_protocol(name, policy, task, count):
  result = audit(ROOT / f"results/{name}.json", policy, task, current=True)
  assert result["verified"] and result["current_sources_checked"]
  assert result["episodes"] == count


def test_walk_subset_cannot_be_mistaken_for_the_full_walk_protocol(tmp_path):
  original = OLD / "walk_v2.json"
  result = audit(original, "walk_v2", "walk")
  assert result["episodes"] == 3200
  assert result["warnings"] and not result["current_sources_checked"]
  with pytest.raises(ValueError, match="unexpected group"):
    audit(original, "walk_v2", "directions")

  data = json.loads(original.read_text())
  for key in ("episodes", "summary"):
    data[key] = [row for row in data[key] if row["suite"] == "walk"]
  subset = tmp_path / "directions.json"
  subset.write_text(json.dumps(data))
  directions = audit(subset, "walk_v2", "directions")
  assert directions["walk_survivals"] == result["walk_survivals"]
  assert directions["nominal_successes"] is None
  assert directions["episodes"] == 400
  with pytest.raises(ValueError, match="summary coverage"):
    audit(subset, "walk_v2", "walk")


@pytest.mark.parametrize(
  ("mutate", "message"),
  [
    (lambda d: d["episodes"].pop(), "expected 100 seeds"),
    (lambda d: d["episodes"][1].update(seed=0), "invalid/duplicate"),
    (lambda d: d["episodes"][0].pop("mujoco_warnings"), "simulator anomaly"),
    (lambda d: d["episodes"][0].update(time_rewinds=1), "simulator anomaly"),
    (lambda d: d["episodes"][0].update(survived=True, survival_time=1), "outcome/reason"),
    (lambda d: d["summary"][0].update(success_rate=0.12345), "summary mismatch"),
    (lambda d: d["summary"].append(d["summary"][0]), "summary coverage"),
    (lambda d: d.update(requested_episodes=101, skipped_conditions=[]), "episode count"),
    (lambda d: d.update(requested_episodes=100, skipped_conditions=["nominal"]), "skipped"),
    (lambda d: d["conditions"]["soft_sole_and_floor_contact"].update(timestep=1), "parameters"),
  ],
)
def test_tampered_evaluation_rejected(tmp_path, mutate, message):
  original = ROOT / "results/archive_a6278df/soft_contact_stand_v3b.json"
  data = json.loads(original.read_text())
  mutate(data)
  path = tmp_path / "mutated.json"
  path.write_text(json.dumps(data))
  with pytest.raises(ValueError, match=message):
    audit(path, "stand_v3b", "supplementary")


def test_source_fingerprints_are_required_even_if_commit_looks_clean(tmp_path):
  data = json.loads((ROOT / "results/soft_contact_stand_v3b.json").read_text())
  data["code"]["git_commit"] = "a" * 40
  del data["code"]["source_sha256"]["sim2sim/evaluate.py"]
  path = tmp_path / "missing-source.json"
  path.write_text(json.dumps(data))
  with pytest.raises(ValueError, match="fingerprints"):
    audit(path, "stand_v3b", "supplementary", current=True)


def test_cli_policy_mismatch_exits_nonzero(tmp_path):
  result = subprocess.run(
    [
      sys.executable,
      str(ROOT / "scripts/verify_eval.py"),
      "--policy",
      str(ROOT / "checkpoints/stand_v1.onnx"),
      "--results",
      str(OLD / "stand_v3b.json"),
      "--task",
      "stand",
    ],
    cwd=tmp_path,
    check=False,
    capture_output=True,
    text=True,
  )
  assert result.returncode == 1
  assert json.loads(result.stdout) == {"verified": False, "error": "policy SHA-256 mismatch"}
