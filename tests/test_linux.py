"""Check the Linux replication without CUDA, training packages, or network access."""

import json
from pathlib import Path

import pytest

from report.linux import _sweep, load_linux
from scripts import delay_sweep
from sim2sim import rollout

ROOT = Path(__file__).resolve().parents[1]


def read(name):
  return json.loads((ROOT / "results" / name).read_text())


@pytest.fixture(scope="module")
def reference():
  return read("stand_v3b.json"), read("v4/stand_v4_selected.json")


def test_linux_replays_and_delay_counts(reference):
  data = load_linux(ROOT, *reference)
  assert data["quick"]["compared"] == 122
  assert not data["quick"]["changed_outcomes"]
  assert data["full"]["compared"] == 2800
  assert all(g["survived"]["mae"] == 0 for g in data["full"]["groups"])
  assert data["full"]["changed_outcomes"] == [
    {"key": ("push", "150N", 60), "before": "fell_off_ball", "after": "tipped_over"}
  ]
  assert data["v4"]["compared"] == 500
  assert data["v4"]["changed_outcomes"] == [
    {"key": ("push", "150N", 34), "before": "fell_off_ball", "after": ""}
  ]
  wins = data["delay"]
  assert {(name, f, a, s) for name, f, a, s in delay_sweep.GRID} == set(wins)
  policy = delay_sweep.V3B
  assert [wins[policy, 0, d, 0] for d in (20, 32, 36, 38, 40)] == [100, 100, 65, 4, 0]
  assert [wins[policy, f, a, 0] for f in (100, 150) for a in (0, 20)] == [100, 94, 36, 18]
  for total, expected in ((32, [100] * 3), (36, [65, 74, 73]), (40, [0, 0, 0])):
    assert [wins[policy, 0, a, total - a] for a in (total, 0, total // 2)] == expected
  assert wins[delay_sweep.V4, 0, 20, 20] == 13


def test_duplicate_and_wrong_origin_rejected(reference):
  refs = {r["policy_file"]: r for r in reference}
  parts = [read(f"linux/delay_sweep_{i}.json") for i in range(3)]
  rows = parts[0]["episodes"]
  rows[0] = rows[1]
  with pytest.raises(ValueError, match="Invalid Linux delay episode"):
    _sweep(parts, refs)
  parts[0]["provenance"][delay_sweep.V3B]["policy_sha256"] = "0" * 64
  with pytest.raises(ValueError, match="policy"):
    _sweep(parts, refs)


def test_sweep_sensor_sampling_restores_reader(monkeypatch):
  original = rollout.read_signals

  def fail(*args):
    assert rollout.read_signals is not original
    raise RuntimeError("aborted trial")

  monkeypatch.setattr(delay_sweep, "run_episode", fail)
  with pytest.raises(RuntimeError, match="aborted trial"):
    delay_sweep.run_trial((delay_sweep.V3B, 0, 0, 20, 0))
  assert rollout.read_signals is original


def test_sensor_age_in_physics_steps(monkeypatch):
  from types import SimpleNamespace

  import numpy as np

  from sim2sim.observation import RawSignals

  def read(step, handles, default, action, command):
    return RawSignals(step, step, step, step, action, command)

  monkeypatch.setattr(delay_sweep, "read_signals", read)
  monkeypatch.setattr(delay_sweep, "SyncedState", lambda _: SimpleNamespace(update=lambda t: t))
  spec = SimpleNamespace(default_joint_pos=np.zeros(2))
  delay = delay_sweep.SensorDelay(None, None, spec, steps=18)
  first = delay.read(0, None, None, 0, 0)
  assert first.joint_pos == 0
  for step in range(1, 41):
    delay.after_physics_step(None, step, step * 0.002)
    if step % 10 == 0:
      x = delay.read(step, None, None, step - 10, step)
      delayed = (x.base_ang_vel, x.projected_gravity, x.joint_pos, x.joint_vel)
      assert delayed == (max(0, step - 18),) * 4
      assert x.command == step and x.actions == step - 10


@pytest.mark.parametrize("i", range(3))
def test_sweep_archive_matches_recomputed_summary(i):
  shard = read(f"linux/delay_sweep_{i}.json")
  jobs = [(*case, seed) for case in delay_sweep.GRID for seed in range(100)]
  rows = shard["episodes"]
  assert [tuple(row[k] for k in (*delay_sweep.KEY, "seed")) for row in rows] == jobs[i::3]
  assert json.loads(json.dumps(delay_sweep.summarize(rows))) == shard["summary"]


def test_sweep_applies_delays_and_force(monkeypatch):
  import math

  def inspect(model, handles, policy, condition, episode, hook):
    assert condition.action_delay_s == pytest.approx(0.020)
    assert episode.seed == 13 and episode.duration == 15
    push, = episode.pushes
    assert (push.start_time, push.duration) == (5, 0.2)
    assert math.hypot(*push.force_xy) == pytest.approx(150)
    assert hook.__self__ is rollout.read_signals.__self__
    assert hook.__self__._buffer.maxlen == 1 + 18 // 2
    raise RuntimeError("checked inputs")

  monkeypatch.setattr(delay_sweep, "run_episode", inspect)
  with pytest.raises(RuntimeError, match="checked inputs"):
    delay_sweep.run_trial((delay_sweep.V3B, 150, 20, 18, 13))


@pytest.mark.parametrize("index,count", [(-1, 3), (3, 3), (0, 0)])
def test_sweep_rejects_invalid_shard(monkeypatch, tmp_path, index, count, capsys):
  import sys

  out = tmp_path / "unused.json"
  monkeypatch.setattr(sys, "argv", ["sweep", "--out", str(out), "--shard", str(index), str(count)])
  with pytest.raises(SystemExit) as exc:
    delay_sweep.main()
  assert exc.value.code == 2 and "0 <= I < N" in capsys.readouterr().err
  assert not out.exists()
