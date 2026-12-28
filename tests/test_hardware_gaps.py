"""Check the hardware-gap cases without running the full scan."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_hardware_gaps as gaps
from sim2sim import conditions
from sim2sim.evaluate import _policy, _scene
from sim2sim.sensing import GRAVITY_DIRECTION


def fake_policy(action=1.0):
  spec = SimpleNamespace(
    num_joints=2, observation_names=("base_ang_vel", "projected_gravity", "joint_pos"),
    history_lengths=(1, 2, 1),
  )
  seen = []

  def call(obs):
    seen.append(obs.copy())
    return np.full(2, action * len(seen))

  call_policy = type("Fake", (), {"spec": spec, "__call__": lambda self, obs: call(obs)})()
  return call_policy, seen


def test_tilt_rotates_every_gravity_sample_and_nothing_else():
  policy, seen = fake_policy()
  obs = np.concatenate([np.full(3, 7.0), GRAVITY_DIRECTION, GRAVITY_DIRECTION, np.full(2, 9.0)])
  original = obs.copy()
  gaps.FaultyPolicy(policy, gaps.Case(tilt_deg=3.0), 0, 0.02)(obs)
  assert np.array_equal(obs, original)
  assert np.array_equal(seen[0][:3], original[:3]) and np.array_equal(seen[0][9:], original[9:])
  for sample in seen[0][3:9].reshape(2, 3):
    assert np.linalg.norm(sample) == pytest.approx(1)
    assert np.degrees(np.arccos(sample @ GRAVITY_DIRECTION)) == pytest.approx(3.0)


def test_stall_holds_the_last_action_for_its_duration():
  policy, seen = fake_policy()
  wrapped = gaps.FaultyPolicy(policy, gaps.Case(stall_s=0.1), 0, 0.02)
  actions = [wrapped(np.zeros(11))[0] for _ in range(260)]
  assert len(seen) == 255
  assert actions[249:256] == [250, 250, 250, 250, 250, 250, 251]


def test_no_policy_never_calls_the_network():
  policy, seen = fake_policy()
  assert not gaps.FaultyPolicy(policy, gaps.Case(use_policy=False), 0, 0.02)(np.zeros(11)).any()
  assert not seen


def test_changed_scene_leaves_the_standard_scene_untouched():
  original, handles = _scene(str(gaps.POLICY), conditions.NOMINAL)
  names = _policy(str(gaps.POLICY)).spec.joint_names
  before = original.dof_frictionloss.copy(), original.dof_damping.copy(), original.actuator_forcerange.copy()
  model, _ = gaps.scene(True, True)
  after = original.dof_frictionloss, original.dof_damping, original.actuator_forcerange
  assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
  knee = names.index("left_knee_joint")
  assert model.dof_frictionloss[handles.joint_dof_adr[knee]] == 2.4
  assert tuple(model.actuator_forcerange[handles.actuator_ids[knee]]) == (-90, 90)
  assert all(gaps.motor(name) for name in names)


def test_hardware_archive_uses_the_same_policy_cases_and_baselines():
  import json
  from dataclasses import asdict
  from pathlib import Path

  root = Path(__file__).resolve().parents[1] / "results"
  scan = json.loads((root / "hardware_gaps.json").read_text())
  mac = json.loads((root / "diagnostics/hardware_gaps_mac.json").read_text())
  main = json.loads((root / "linux/stand_v3b.json").read_text())
  assert scan["script_sha256"] == mac["script_sha256"] == gaps.file_sha256(Path(gaps.__file__))
  assert scan["policy_sha256"] == mac["policy_sha256"] == main["policy_sha256"]
  assert scan["cases"] == {name: asdict(case) for name, case in gaps.CASES.items()}
  assert scan["summary"] == gaps.summarize(scan["episodes"])
  reference = {(e["suite"], e["label"], e["seed"]): e for e in main["episodes"]}
  for row in scan["episodes"]:
    if row["case"] not in ("stand", "push100"):
      continue
    key = ("stand", "nominal") if row["case"] == "stand" else ("push", "100N")
    expected = reference[*key, row["seed"]]
    assert all(v == expected[k] for k, v in row.items() if k != "case")
  combined = {e["seed"]: e["survived"] for e in scan["episodes"] if e["case"] == "push100_combined"}
  changed = {e["seed"] for e in mac["episodes"] if e["case"] == "push100_combined"
             and e["survived"] != combined[e["seed"]]}
  assert changed == {0, 17, 40, 74}
