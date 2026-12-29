"""Check the recorded push replay separately from the benchmark."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FILM = ROOT / "media" / "recordings"


def test_recording_batch_is_separate_and_changes_two_outcomes():
  video = json.loads((FILM / "physx.json").read_text())
  original = json.loads((ROOT / "results/physx/main.json").read_text())
  for field in ("model_sha256", "policy_sha256", "foot_contact", "timestep", "control_dt", "solver_iterations"):
    assert video[field] == original[field]
  policy = ROOT / "checkpoints/stand_v3b.onnx"
  assert video["policy_sha256"] == hashlib.sha256(policy.read_bytes()).hexdigest()
  outcomes = {(e["condition"], e["seed"]): e["survived"] for e in original["episodes"]}
  rows = video["episodes"]
  assert [(e["condition"], e["seed"]) for e in rows] == [
    (name, seed) for name in ("push_100N", "push_150N") for seed in range(4)
  ]
  changed = {(e["condition"], e["seed"]) for e in rows if e["survived"] != outcomes[e["condition"], e["seed"]]}
  assert changed == {("push_100N", 1), ("push_150N", 3)}


def test_comparison_starts_from_the_same_pose_and_finishes():
  model = json.loads((ROOT / "results/physx/model/capsules.json").read_text())
  row = json.loads((FILM / "physx.json").read_text())["episodes"][2]
  assert row["seed"] == 2 and row["survived"] and row["survival_time"] == 15
  native = np.load(FILM / "mujoco.npy", allow_pickle=False)
  with np.load(FILM / "poses.npz", allow_pickle=False) as capture:
    assert capture["dt"] == pytest.approx(0.01)
    assert capture["joints"].tolist() == model["joint_names"]
    expected = np.array(model["initial"][2]["push_direction"]) * 100
    np.testing.assert_allclose(capture["push"][2, :2], expected, atol=1e-5)
    physx = capture["poses"][:, 2]
  assert native.shape == physx.shape == (1501, 43)
  np.testing.assert_allclose(native[0], physx[0], atol=1e-5)
  for positions, distance in ((native, 2.34), (physx, 1.26)):
    assert np.isfinite(positions).all()
    assert np.linalg.norm(positions[-1, 36:38] - positions[0, 36:38]) == pytest.approx(distance, abs=0.005)
