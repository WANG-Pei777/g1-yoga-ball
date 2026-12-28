"""Verify local v3b/v4 pairing from the archived episode records."""

import json
from pathlib import Path

import pytest

from report.paired import load_pair

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "results/stand_v3b.json"
CAND = ROOT / "results/v4/stand_v4_selected.json"


def _edited(tmp_path, source, edit):
  payload = json.loads(source.read_text())
  edit(payload)
  path = tmp_path / source.name
  path.write_text(json.dumps(payload))
  return path


def test_local_paired_results(tmp_path):
  rows = load_pair(ROOT, REF, CAND)
  assert [(r["suite"], r["condition"], r["n"]) for r in rows] == [
    ("stand", "nominal", 200), ("robustness", "corner_feet", 100),
    ("push", "100N", 100), ("push", "150N", 100),
  ]
  fields = {"suite", "condition", "n", "v3b", "v4", "v3b_only", "v4_only"}
  fields.update(("v3b_only_within", "v4_only_within"))
  assert (rows[1]["v3b_only_within"], rows[1]["v4_only_within"]) == (4, 11)
  assert all(set(r) == fields for r in rows)
  assert [(r["v3b"]["survived"], r["v4"]["survived"]) for r in rows] == [
    (200, 200), (100, 100), (100, 99), (36, 30),
  ]
  assert [(r["v3b_only"], r["v4_only"]) for r in rows] == [(0, 0), (0, 0), (1, 0), (28, 22)]
  assert [(r["v3b"]["within"], r["v4"]["within"]) for r in rows] == [
    (0, 0), (89, 96), (26, 0), (0, 0),
  ]
  assert rows[0]["v3b"]["mean_excursion"] == pytest.approx(4.65158937164301)
  assert rows[0]["v4"]["mean_excursion"] == pytest.approx(17.50956293224288)
  assert rows[0]["v3b"]["forward_count"] == 200
  assert rows[0]["v3b"]["mean_forward"] == pytest.approx(0.143629147)
  assert rows[0]["v4"]["median_forward"] == pytest.approx(0.327736794)
  # These include the failed trials. Averaging over survivors yields different values.
  assert rows[-1]["v4"]["mean_excursion"] == pytest.approx(1.809406773805243)
  assert rows[-1]["v3b"]["mean_ball_speed"] == pytest.approx(0.24471196564568334)
  reversed_rows = _edited(tmp_path, CAND, lambda d: d["episodes"].reverse())
  assert load_pair(ROOT, REF, reversed_rows) == rows


@pytest.mark.parametrize(("field", "value"), [
  (("platform",), "Linux"),
  (("software", "onnxruntime"), "unknown"),
  (("mujoco_version",), "4.2.0"),
  (("policy_sha256",), "stale"),
  (("code", "observation_sync"), "stale"),
  (("code", "source_sha256", "sim2sim/rollout.py"), "stale"),
  (("selection_script_sha256",), "stale"),
  (("selected_trials_only",), False),
  (("conditions", "corner_feet", "foot_contact"), "capsules"),
  (("failure_criteria", "max_tilt_deg"), 80.0),
  (("push_rule",), "fixed direction"),
  (("push", "duration_s"), 1),
  (("episodes", 0, "seed"), 1),  # duplicate
  (("episodes", 0, "seed"), 200),  # wrong range with the right count
  (("episodes", 0, "condition"), "matched"),
  (("episodes", 0, "duration_cap"), 15.0),
  (("episodes", 0, "survival_time"), 12.0),
  (("episodes", 0, "max_ball_excursion"), float("nan")),
  (("episodes", -1, "nonfinite_steps"), 1),  # even failed episodes must be clean
  (("summary", 0, "mean_ball_speed"), 0.0),
  (("monitor", 0, "numerical_events"), 1),
])
def test_rejects_incompatible_candidate(tmp_path, field, value):
  def edit(payload):
    for key in field[:-1]:
      payload = payload[key]
    payload[field[-1]] = value

  altered = _edited(tmp_path, CAND, edit)
  with pytest.raises(ValueError):
    load_pair(ROOT, REF, altered)


def test_missing_reference_episode(tmp_path):
  short = _edited(tmp_path, REF, lambda d: d["episodes"].pop())
  with pytest.raises(ValueError, match="coverage"):
    load_pair(ROOT, short, CAND)


def test_matching_but_stale_sources(tmp_path):
  def stale(data):
    data["code"]["source_sha256"]["assets/scene_train/scene.xml"] = "stale"

  ref, cand = (_edited(tmp_path, path, stale) for path in (REF, CAND))
  with pytest.raises(ValueError, match="hash"):
    load_pair(ROOT, ref, cand)
