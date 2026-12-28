"""Check push timing against the unrounded stopping times in the published evaluation."""

import json
from pathlib import Path

import pytest

from report.inputs import load_inputs
from report.push_timing import push_step_counts

ROOT = Path(__file__).resolve().parents[1]


def test_report_push_steps():
  inputs = load_inputs(ROOT / "report/report_config.json")
  assert inputs.push_dt == 0.002
  assert inputs.push_steps == {89: 17, 99: 15, 100: 668}


@pytest.fixture(scope="module")
def main():
  return json.loads((ROOT / "results/stand_v3b.json").read_text())


@pytest.mark.parametrize(("label", "seed", "stop", "steps"), [
  ("400N", 4, 5.1799999999996515, 89),
  # At the displayed 5.20 s the final in-window integration has not happened yet.
  ("300N", 64, 5.199999999999649, 99),
  ("400N", 7, 5.199999999999649, 99),
  ("300N", 4, 5.219999999999647, 100),
])
def test_last_applied_step(main, label, seed, stop, steps):
  trial, = (ep for ep in main["episodes"] if (ep["label"], ep["seed"]) == (label, seed))
  assert trial["survival_time"] == stop
  assert push_step_counts({**main, "episodes": [trial]}) == {steps: 1}


@pytest.mark.parametrize("change", [
  {"time_rewinds": 1},
  {"condition": "matched"},
  {"survival_time": 5.20},  # Rounded for display.
  {"survival_time": 5.201999999999649},  # A physics step, not a control boundary.
])
def test_unreliable_timing_is_rejected(main, change):
  trial = next(ep for ep in main["episodes"] if ep["suite"] == "push")
  with pytest.raises(ValueError, match="clock"):
    push_step_counts({**main, "episodes": [{**trial, **change}]})
