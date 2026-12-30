"""The published results, report and videos belong together and to the current code."""

import base64
import hashlib
import json
import re
import subprocess
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

from report.build_report import build, load_inputs
from scripts.verify_eval import MENAGERIE_SHA
from sim2sim import actuator_diagnostics, conditions, endurance
from sim2sim.policy import OnnxPolicy
from sim2sim.provenance import (
  SIMULATION_SOURCES,
  file_sha256,
  simulation_code_sha256,
  source_fingerprints,
)

ROOT = Path(__file__).resolve().parents[1]
# List required files explicitly. A glob would silently pass when an experiment is missing.
CURRENT = {
  "stand_v3b": "stand_v3b",
  "soft_contact_stand_v3b": "stand_v3b",
  "endurance_stand_v3b": "stand_v3b",
  "torque_stand_v3b": "stand_v3b",
  "hardware_gaps": "stand_v3b",
  "diagnostics/hardware_gaps_mac": "stand_v3b",
  "parity_stand_v3b": "stand_v3b",
  "diagnostics/feet": "stand_v3b",
  "directions_walk_v2": "walk_v2",
  "directions_walk_v3b": "walk_v3b",
  "position_hold": "walk_v3b",
}
# macOS creates binary ._ sidecars alongside JSON and Python files on exFAT.
# Unchanged by the fixes after 524da5e: the policies must never be edited or retrained silently.
POLICY_SHA256 = {
  payload["policy_file"]: payload["policy_sha256"]
  for payload in (
    json.loads(p.read_text())
    for p in (ROOT / "results/archive_524da5e").glob("*_v*.json") if not p.name.startswith("._")
  )
  if "policy_file" in payload
}


@pytest.mark.parametrize("name", CURRENT)
def test_results_come_from_the_current_simulation_code(name):
  payload = json.loads((ROOT / f"results/{name}.json").read_text())

  # A run may predate the commit containing its inputs. Match each source, the exported
  # scene and the dependency lockfile even for a clean commit or a source checkout.
  assert payload["code"]["simulation_sha256"] == simulation_code_sha256()
  assert payload["code"]["source_sha256"] == source_fingerprints()
  if name in ("stand_v3b", "position_hold"):
    assert payload["code"]["menagerie_xml_sha256"] == MENAGERIE_SHA
  assert payload["failure_criteria"]["min_pelvis_height_above_ball_top_m"] == 0.45
  assert payload["failure_criteria"]["max_tilt_deg"] == 60.0
  assert payload["policy_file"] == CURRENT[name] + ".onnx"
  policy = ROOT / "checkpoints" / payload["policy_file"]
  assert payload["policy_sha256"] == file_sha256(policy)
  json.dumps(payload, allow_nan=False)


def test_parity_scope_and_sources():
  payload = json.loads((ROOT / "results/parity_stand_v3b.json").read_text())
  assert payload["parity_script_sha256"] == file_sha256(ROOT / "scripts/parity_check.py")
  assert payload["task_source_sha256"] == {
    p.name: file_sha256(p) for p in (ROOT / "src/g1_yoga_ball").glob("*.py") if not p.name.startswith("._")
  }
  assert payload["training_task"] == "G1-YogaBall-Stand"
  assert payload["training_device"] == "cpu"
  assert payload["condition"] == conditions.MATCHED.name
  assert payload["foot_contact"] == conditions.MATCHED.foot_contact
  assert payload["command"] == [0, 0, 0]
  assert payload["control_dt_s"] == conditions.MATCHED.control_dt
  assert payload["control_steps"] == payload["requested_steps"] == 500
  assert payload["paired_transitions"] == payload["divergence"][-1]["step"] == 499
  assert payload["training_options"] == pytest.approx(payload["native_options"])


def test_foot_diagnostics_are_for_this_scene_and_script():
  payload = json.loads((ROOT / "results/diagnostics/feet.json").read_text())
  assert payload["script_sha256"] == file_sha256(ROOT / "scripts/audit_feet.py")
  assert payload["scene_sha256"] == file_sha256(ROOT / "assets/scene_train/scene.xml")


def test_policies_are_the_ones_evaluated_before_the_fix():
  assert len(POLICY_SHA256) == 5
  for name, digest in POLICY_SHA256.items():
    assert hashlib.sha256((ROOT / "checkpoints" / name).read_bytes()).hexdigest() == digest


def test_simulation_hash_covers_every_module_a_rollout_imports():
  listed = set(SIMULATION_SOURCES)
  for name in listed:
    text = (ROOT / "sim2sim" / name).read_text()
    imported = {f"{m}.py" for m in re.findall(r"^\s*from sim2sim\.(\w+) import", text, re.MULTILINE)}
    assert imported <= listed, name


def test_endurance_summary_matches_episodes():
  payload = json.loads((ROOT / "results/endurance_stand_v3b.json").read_text())

  assert payload["summary"] == endurance.summarize(payload["episodes"])
  assert payload["condition"] == asdict(conditions.NOMINAL)
  assert payload["summary"]["numerical_events"] == 0
  assert payload["track_interval_s"] == 5.0
  assert [e["seed"] for e in payload["episodes"]] == list(range(5000, 5020))
  assert {e["duration_cap"] for e in payload["episodes"]} == {600.0}
  for e in payload["episodes"]:
    if e["survived"]:
      assert e["survival_time"] == pytest.approx(600)
      assert len(e["ball_track"]) == 121


def test_torque_summary_matches_episodes_and_the_main_push_test():
  payload = json.loads((ROOT / "results/torque_stand_v3b.json").read_text())
  main = json.loads((ROOT / "results/stand_v3b.json").read_text())

  names = payload["joint_names"]
  assert tuple(names) == OnnxPolicy(ROOT / "checkpoints/stand_v3b.onnx").spec.joint_names
  assert payload["push"] == {"force_n": 100, **main["push"]}
  assert payload["summary"] == actuator_diagnostics.summarize(payload["episodes"], names)
  assert len(payload["episodes"]) == 120
  # Check both groups against the main run. A dict keyed by seed alone hides duplicates.
  for group, label, n in [("stand", "nominal", 20), ("push", "100N", 100)]:
    rows = [e for e in payload["episodes"] if e["group"] == group]
    assert sorted(e["seed"] for e in rows) == list(range(n))
    expected = {e["seed"]: e for e in main["episodes"] if e["label"] == label}
    for e in rows:
      ref = expected[e["seed"]]
      assert (e["survived"], e["survival_time"]) == (ref["survived"], ref["survival_time"])


@pytest.fixture(scope="module")
def html():
  return build(load_inputs(ROOT / "report/report_config.json"))


def test_report_regenerates_and_contains_all_videos(html):
  # SHA-256 of the offline report linked in README.md.
  expected_digest = "4e523fd7fb5efb6ca6a93f873e477b90fdbb379a9f936e6c2cd0221c4f5bb7c3"
  assert hashlib.sha256(html.encode("utf-8")).hexdigest() == expected_digest
  videos = re.findall(r'src="data:video/mp4;base64,([^"]+)"', html)
  names = ["stand_replay", "fall_replay", "engines_replay", "walk_replay"]
  for name, data in zip(names, videos, strict=True):
    expected = (ROOT / f"media/{name}.mp4").read_bytes()
    assert base64.b64decode(data, validate=True) == expected


def test_report_links_and_comparison_are_visible(html):
  targets = re.findall(r' id="([^"]+)"', html)
  assert len(set(targets)) == len(targets)
  assert set(re.findall(r'href="#([^"]+)"', html)) <= set(targets)
  visible = re.sub(r"<details\b.*?</details>", "", html, flags=re.DOTALL)
  assert 'id="failure"' in visible and 'id="comparison"' in visible
  assert all(s in visible for s in ("5.44 s", "17.51 m", "4.65 m", "96/100", "30/100"))


@pytest.mark.parametrize("name", ["stand_v3b", "walk_v2"])
def test_native_video_metadata(name):
  for suffix in ("", "_small"):
    path = ROOT / f"media/{name}_demo{suffix}.mp4"
    with closing(imageio_ffmpeg.read_frames(str(path))) as frames:
      metadata = next(frames)
    assert metadata["codec"] == "h264"
    assert metadata["fps"] == 30
    # A frame at time zero and one at 60 seconds may add a frame to playback duration.
    assert metadata["duration"] == pytest.approx(60, abs=0.04)


def test_report_is_self_contained(html):
  sources = re.findall(r'(?:src|srcset|poster)="([^"]{0,40})', html)
  assert all(source.startswith("data:") for source in sources)
  assert "<script" not in html and "<link" not in html and "@import" not in html
  assert "/Users/" not in html


def test_report_shows_limits_without_opening_details(html):
  visible = re.sub(r"<details\b.*?</details>", "", html, flags=re.DOTALL)
  assert 'href="#delay"' in visible and 'id="delay"' in visible
  for fact in ("0/20", "10.27 s", "4.11 m", "17.59 m", "not on a real robot", "300 trials across 6 model parameter diagnostics"):
    assert fact in visible
  assert "32 of 700 single-push trials ended before the full 0.2 s push was applied" in visible
  assert "17 were pushed for 178 ms" in visible and "15 were pushed for 198 ms" in visible


def test_published_report_preserves_policy_order_and_hardware_caveats(html):
  comparison = html.split('id="comparison"', 1)[1].split("</section>", 1)[0]
  rows = [" ".join(re.sub(r"<[^>]+>", " ", r).split()) for r in re.findall("<tr>(.*?)</tr>", comparison)]
  assert "Test v3b (delivered) v4 (comparison)" in rows
  assert "Corner contacts, within 1 m throughout 89/100 96/100" in rows
  assert "Single 150 N push, lasted 15 s 36/100 30/100" in rows
  assert "13/100 trials with v4 lasted the full minute, compared with 0/100 with v3b" in comparison
  assert "still up at 15 s fell from 100 to 94" in html
  assert "116.6 N·m" in html and "at least one knee exceeded the basic model's rated 90 N·m in 13 of 100 trials" in html
  assert "the mean difference was 1.20 m and the largest single difference was 4.94 m" in html


@pytest.mark.parametrize(
  ("name", "seconds"),
  [("stand_replay", 60), ("fall_replay", 164 / 30), ("engines_replay", 15), ("walk_replay", 1801 / 30),
   ("stand_v3b_physx", 15), ("stand_v3b_comparison", 15), ("stand_v3b_blender", 60)],
)
def test_rendered_video_metadata_and_visibility(name, seconds):
  with closing(imageio_ffmpeg.read_frames(str(ROOT / f"media/{name}.mp4"))) as frames:
    metadata = next(frames)
  assert metadata["codec"] == "h264"
  assert metadata["fps"] == 30
  assert metadata["duration"] == pytest.approx(seconds, abs=0.01)

  # A camera outside the studio can still produce a valid MP4 with a visible timer.
  # Ignore the overlay and check each half of the side-by-side replay separately.
  raw = subprocess.check_output([
    imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror", "-nostdin",
    "-i", str(ROOT / f"media/{name}.mp4"), "-vf", "scale=96:54",
    "-pix_fmt", "gray", "-f", "rawvideo", "-",
  ])
  frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 54, 96)
  assert len(frames) == round(seconds * 30)
  views = 2 if name in {"stand_v3b_comparison", "engines_replay"} else 1
  for view, pixels in enumerate(np.split(frames[:, 6:], views, axis=2)):
    contrast = np.ptp(pixels[:, :, 2:-2], axis=(1, 2))
    blank = np.flatnonzero(contrast < 80)
    assert not blank.size, f"{name}, view {view}: low contrast at {blank[0] / 30:.2f} s"
