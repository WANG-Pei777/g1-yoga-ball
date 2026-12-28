"""Check that the uncut failure clip replays a single published trial."""

import json
import math
import sys
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import imageio_ffmpeg
import pytest

from sim2sim import evaluate, record
from sim2sim.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "checkpoints/stand_v3b.onnx"
CLIP = ROOT / "media/stand_v3b_failure.mp4"


@pytest.fixture(scope="module")
def failed_push():
  data = json.loads((ROOT / "results/stand_v3b.json").read_text())
  assert data["policy_sha256"] == file_sha256(POLICY)
  (episode,) = [
    e for e in data["episodes"] if (e["suite"], e["label"], e["seed"]) == ("push", "150N", 0)
  ]
  assert episode["condition"] == "nominal"
  assert episode["duration_cap"] == 15
  assert episode["survived"] is False
  assert episode["failure_reason"] == "fell_off_ball"
  assert episode["survival_time"] == pytest.approx(5.44)
  return episode


def test_record_cli_uses_the_evaluation_push(monkeypatch, tmp_path, failed_push):
  # Run the real CLI parser and episode setup. No OpenGL or second simulation is needed.
  out = tmp_path / CLIP.name
  argv = [
    "sim2sim.record",
    "--policy",
    str(POLICY),
    "--condition",
    "nominal",
    "--seed",
    "0",
    "--duration",
    "15",
    "--push",
    "5:150:6.008544838966494",
    "--out",
    str(out),
    "--title",
    "G1 stand_v3b | 150 N push | seed 0 | failure replay, uncut",
  ]
  monkeypatch.setattr(sys, "argv", argv)
  monkeypatch.setattr(record.mujoco, "Renderer", lambda *args: nullcontext())
  monkeypatch.setattr(record.imageio, "get_writer", lambda *args, **kwargs: nullcontext())
  rollout = Mock(return_value=SimpleNamespace(**failed_push))
  publish = Mock()
  monkeypatch.setattr(record, "run_episode", rollout)
  monkeypatch.setattr(record, "_publish_recording", publish)
  record.main()
  rollout.assert_called_once()
  condition, config = rollout.call_args.args[3:5]
  assert condition.name == failed_push["condition"]
  expected = evaluate.push_episode(failed_push["seed"], 150.0)
  (push,) = config.pushes
  # The random direction and the CLI's decimal angle can differ by a few ulps on x86.
  force = expected.pushes[0].force_xy
  assert push.force_xy == pytest.approx(force, rel=1e-12)
  assert replace(config, pushes=(replace(push, force_xy=force),)) == expected
  assert rollout.call_args.kwargs["command_source"] is None
  publish.assert_called_once()
  assert publish.call_args.args[1:] == (
    out,
    rollout.return_value,
    failed_push["duration_cap"],
    False,
  )


def test_failure_clip_covers_the_trial_until_termination(failed_push):
  with closing(imageio_ffmpeg.read_frames(str(CLIP))) as stream:
    meta = next(stream)
  assert meta["codec"] == "h264"
  assert meta["fps"] == record.FPS == 30
  frames, _ = imageio_ffmpeg.count_frames_and_secs(CLIP)
  # Sampling starts at t=0. The final frame covers the instant of the 5.44 s verdict.
  assert frames == 1 + math.floor(failed_push["survival_time"] * record.FPS) == 164
  assert meta["duration"] == pytest.approx(frames / record.FPS, abs=0.01)
