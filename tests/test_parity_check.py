"""The parity CLI must not publish incomplete or mislabeled comparisons."""

import sys

import numpy as np
import pytest

from scripts import parity_check as parity


def _trace():
  return {
    "qpos": np.zeros((3, 43)),
    "obs": np.zeros((3, 480)),
    "options": {field: 1 for field in parity.OPTION_FIELDS},
  }


def test_trace_rejects_incomplete_or_non_finite_samples():
  log = _trace()
  parity._validate_trace(log, 3, ("obs", "qpos"))
  log["qpos"] = log["qpos"][:2]
  with pytest.raises(ValueError, match="expected 3"):
    parity._validate_trace(log, 3, ("obs", "qpos"))
  log["obs"][-1, 0] = np.nan
  with pytest.raises(ValueError, match="non-finite"):
    parity._validate_trace(log, 3, ("obs",))


def test_initial_alignment_is_distinct_from_closed_loop_drift():
  ref, native = _trace(), _trace()
  native["obs"][1] = 1.0
  parity._validate_pair(ref, native)
  native["obs"][0, 10] = 0.1
  with pytest.raises(ValueError, match="Initial actor"):
    parity._validate_pair(ref, native)
  native["options"]["iterations"] += 10
  with pytest.raises(ValueError, match="iterations"):
    parity._validate_pair(ref, native)


@pytest.mark.parametrize("option", [["--steps", "1"], ["--seed", "-1"], ["--condition", "nominal"]])
def test_rejects_invalid_parity_request_before_loading_policy(monkeypatch, option):
  monkeypatch.setattr(sys, "argv", ["parity_check", "--policy", "missing.onnx", *option])
  with pytest.raises(SystemExit) as error:
    parity.main()
  assert error.value.code == 2


def test_incomplete_reference_never_publishes_output(tmp_path, monkeypatch):
  out = tmp_path / "parity.json"
  monkeypatch.setattr(
    sys, "argv", ["parity_check", "--policy", "test.onnx", "--steps", "500", "--out", str(out)]
  )
  monkeypatch.setattr(parity, "OnnxPolicy", lambda _: None)
  monkeypatch.setattr(parity, "provenance", lambda _: {})
  monkeypatch.setattr(parity, "roll_mjlab", lambda *args: _trace())
  with pytest.raises(ValueError, match="expected 500"):
    parity.main()
  assert not out.exists()
