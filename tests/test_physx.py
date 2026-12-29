"""Cross-engine comparisons must stay paired and separate from the MuJoCo evaluation."""

import hashlib
import json
from pathlib import Path

import pytest

from report.physx import _run, load_physx

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/physx"


def test_cross_engine_records_and_paired_outcomes():
  sha = hashlib.sha256((ROOT / "checkpoints/stand_v3b.onnx").read_bytes()).hexdigest()
  runs = load_physx(ROOT, sha)
  a, b = runs["main"], runs["native"]
  assert sum(r["episodes"] for k, batch in runs.items() if k != "native" for r in batch.values()) == 1500
  assert a["stand"]["survived"] == b["stand"]["survived"] == 100
  assert a["stand"]["within_1m"] == b["stand"]["within_1m"] == 0
  assert a["push_100N"]["survived"] == 97
  assert a["push_150N"]["survived"] == 22
  assert b["push_150N"]["survived"] == 36
  assert len(set(a["push_150N"]["failed"]) | set(b["push_150N"]["failed"])) == 85
  assert runs["corners"]["push_100N"]["survived"] == 78
  assert b["corners"]["survived"] == 99
  assert runs["matched_5ms"]["push_100N"]["survived"] == 89
  assert b["matched_5ms"]["survived"] == 100
  assert runs["corners"]["stand"]["travel"] == pytest.approx(21.51, abs=0.005)
  assert runs["solver_32_8"]["push_100N"]["failed"] != a["push_100N"]["failed"]


@pytest.mark.parametrize("problem", ["repeat", "missing", "duration", "failure", "summary", "step"])
def test_physx_rejects_inconsistent_archive(problem):
  data = json.loads((BASE / "main.json").read_text())
  row = data["episodes"][0]
  if problem == "repeat":
    row["seed"] = data["episodes"][1]["seed"]
  elif problem == "missing":
    data["episodes"].pop()
  elif problem == "duration":
    row["survival_time"] = 59.98
  elif problem == "failure":
    row["failure_reason"] = "tipped_over"
  elif problem == "summary":
    data["summary"][0]["survived"] -= 1
  else:
    data["timestep"] = 0.005
  with pytest.raises(ValueError):
    _run(data, "main")


def test_physx_evidence_manifest():
  files = set()
  for line in (BASE / "SHA256SUMS").read_text().splitlines():
    digest, relative = line.split("  ")
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    files.add(relative)
  artifacts = {
    str(p.relative_to(ROOT)) for p in BASE.rglob("*")
    if not p.name.startswith("._") and p.suffix in (".json", ".npz")
  }
  assert artifacts <= files
