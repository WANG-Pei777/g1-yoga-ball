"""Compare the four local v4 checks with the corresponding v3b episodes.

This module deliberately uses only the standard library. A report build need not
load MuJoCo or run a policy to verify the archived experiment inputs.
"""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

# (suite, label) -> number of seeds. Push labels refer to forces on the nominal scene.
_CASES = {
  ("stand", "nominal"): 200,
  ("robustness", "corner_feet"): 100,
  ("push", "100N"): 100,
  ("push", "150N"): 100,
}


def _sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_sources(root: Path, code: dict) -> None:
  # Mirror sim2sim.provenance without importing its physics dependencies. Only open
  # known repository paths, never paths supplied by a result file.
  core = (
    "ball", "conditions", "feet", "monitor", "observation", "policy", "rollout", "scene", "sensing",
  )
  extra = ("evaluate", "provenance", "endurance", "actuator_diagnostics", "position_hold")
  scene = "assets/scene_train/scene.xml"
  sources = [f"sim2sim/{name}.py" for name in (*core, *extra)] + [scene, "uv.lock"]
  if code["source_sha256"] != {name: _sha(root / name) for name in sources}:
    raise ValueError("Source, scene or dependency lock hash mismatch")
  digest = hashlib.sha256()
  for name in [*sources[: len(core)], scene]:
    path = root / name
    digest.update(path.name.encode())
    digest.update(path.read_bytes())
  if code["simulation_sha256"] != digest.hexdigest():
    raise ValueError("Simulation hash mismatch")


def _check_inputs(root: Path, ref: dict, cand: dict) -> None:
  for field in (
    "platform", "software", "mujoco_version", "conditions", "push", "push_rule",
    "failure_criteria", "walk_speed",
  ):
    if not ref[field] or ref[field] != cand[field]:
      raise ValueError(f"Missing or different {field}")
  for field in ("simulation_sha256", "source_sha256", "observation_sync"):
    if not ref["code"][field] or ref["code"][field] != cand["code"][field]:
      raise ValueError(f"Missing or different {field}")
  _check_sources(root, ref["code"])
  if not all(ref["software"].get(k) for k in ("machine", "python", "numpy", "onnxruntime")):
    raise ValueError("Incomplete runtime versions")
  for name, soles in (("nominal", "capsules"), ("corner_feet", "corners")):
    cond = ref["conditions"][name]
    if cond["name"] != name or cond["foot_contact"] != soles or cond["control_dt"] != 0.02:
      raise ValueError(f"Unexpected settings for {name}")
  if ref["push"] != {"time_s": 5.0, "duration_s": 0.2}:
    raise ValueError("Unexpected push timing")
  complete_ref = ref.get("selected_trials_only", False) is False
  if not complete_ref or cand["selected_trials_only"] is not True:
    raise ValueError("Expected full v3b evaluation and selected v4 trials")
  if cand["selection_script_sha256"] != _sha(root / "scripts/check_selected.py"):
    raise ValueError("Selection script hash mismatch")
  for data, policy in ((ref, "stand_v3b.onnx"), (cand, "stand_v4.onnx")):
    expected = _sha(root / "checkpoints" / policy)
    if data["policy_file"] != policy or data["policy_sha256"] != expected:
      raise ValueError(f"Unexpected policy or hash for {policy}")
  if ref["policy_sha256"] == cand["policy_sha256"]:
    raise ValueError("The two checkpoints are identical")


def _check_episode(ep: dict, suite: str, label: str) -> None:
  cap = 15.0 if suite == "push" else 60.0
  if ep["condition"] != ("nominal" if suite == "push" else label) or ep["duration_cap"] != cap:
    raise ValueError(f"Wrong physical condition or duration for {suite}/{label}")
  time = ep["survival_time"]
  if not 0 < time <= cap + 1e-8 or ep["survived"] is not (ep["failure_reason"] == ""):
    raise ValueError("Inconsistent survival result")
  if ep["survived"]:
    clean_contact = ep["other_contact_s"] == 0 and 0 < ep["foot_contact_fraction"] <= 1
    if not math.isclose(time, cap) or not clean_contact:
      raise ValueError("Successful episode has incomplete time or invalid contact diagnostics")
  elif ep["failure_reason"] not in ("tipped_over", "fell_off_ball"):
    raise ValueError("Unknown failure reason")
  if any(ep[k] != 0 for k in ("mujoco_warnings", "time_rewinds", "nonfinite_steps")):
    raise ValueError("Numerical event in episode")
  if not math.isclose(ep["mean_ball_speed"] * time, ep["ball_travel"], abs_tol=1e-10):
    raise ValueError("Ball speed disagrees with travel and elapsed time")
  if not 0 <= ep["ball_displacement"] <= ep["max_ball_excursion"] <= ep["ball_travel"] + 1e-10:
    raise ValueError("Invalid ball excursion")


def _by_case(rows: list[dict]) -> dict:
  result = {(r["suite"], r["label"]): r for r in rows}
  if len(result) != len(rows):
    raise ValueError("Duplicate aggregate row")
  return result


def _check_row(row: dict, **expected) -> None:
  for field, value in expected.items():
    matches = math.isclose(row[field], value, rel_tol=1e-12, abs_tol=1e-12)
    if not math.isfinite(value) or not matches:
      raise ValueError(f"Inconsistent {field} for {row['suite']}/{row['label']}")


def _index(data: dict, count: int) -> dict:
  complete = data["requested_episodes"] == len(data["episodes"]) == count
  if data["skipped_conditions"] != [] or not complete:
    raise ValueError(f"Expected complete coverage of {count} episodes")
  groups = defaultdict(dict)
  for ep in data["episodes"]:
    key, seed = (ep["suite"], ep["label"]), ep["seed"]
    if type(seed) is not int or seed in groups[key]:
      raise ValueError(f"Invalid or duplicate seed for {key}")
    _check_episode(ep, *key)
    groups[key][seed] = ep

  summary, monitor = _by_case(data["summary"]), _by_case(data["monitor"])
  if groups.keys() != summary.keys() or not _CASES.keys() <= groups.keys():
    raise ValueError("Unexpected case coverage")
  for key, seeds in groups.items():
    n = _CASES.get(key, len(seeds))
    if seeds.keys() != set(range(n)):
      raise ValueError(f"Missing or unexpected seeds for {key}")
    eps = seeds.values()
    passed = [ep for ep in eps if ep["survived"]]
    _check_row(
      summary[key], episodes=n, success_rate=len(passed) / n, duration_cap=seeds[0]["duration_cap"],
      mean_max_ball_excursion=mean(ep["max_ball_excursion"] for ep in eps),
      mean_ball_speed=mean(ep["mean_ball_speed"] for ep in eps),
      mean_survival_time=mean(ep["survival_time"] for ep in eps),
    )
    if passed:
      _check_row(
        monitor.pop(key), successes=len(passed), numerical_events=0,
        longest_airborne_s=max(ep["longest_airborne_s"] for ep in passed),
        min_foot_contact_fraction=min(ep["foot_contact_fraction"] for ep in passed),
        max_other_contact_s=max(ep["other_contact_s"] for ep in passed),
        max_pelvis_offset=max(ep["max_pelvis_offset"] for ep in passed),
        max_tilt_deg=max(ep["max_tilt_deg"] for ep in passed),
        mean_foot_penetration_mm=mean(ep["mean_foot_penetration_mm"] for ep in passed),
      )
  if monitor:
    raise ValueError("Unexpected monitor rows")
  return groups


def _stats(seeds: dict) -> dict:
  # Both means include falls, using each episode's actual observed duration.
  eps = seeds.values()
  forward = [e["mean_heading_velocity_xy"][0] for e in eps]
  return {
    "forward_count": sum(v > 0 for v in forward),
    "mean_forward": mean(forward),
    "median_forward": median(forward),
    "survived": sum(e["survived"] for e in eps),
    "within": sum(e["survived"] and e["max_ball_excursion"] <= 1.0 for e in eps),
    "mean_excursion": mean(e["max_ball_excursion"] for e in eps),
    "mean_ball_speed": mean(e["mean_ball_speed"] for e in eps),
  }


def load_pair(root: Path, ref: Path, cand: Path) -> list[dict]:
  """Return the local v3b/v4 comparison in display order, paired by case and seed."""
  try:
    before, after = (json.loads(p.read_text(encoding="utf-8")) for p in (ref, cand))
    _check_inputs(root, before, after)
    reference, candidate = _index(before, 2800), _index(after, sum(_CASES.values()))
  except (KeyError, TypeError) as exc:
    raise ValueError(f"Incomplete or invalid paired results: {exc}") from exc

  rows = []
  for case, n in _CASES.items():
    a, b = reference[case], candidate[case]
    left = {seed for seed in a if a[seed]["survived"]}
    right = {seed for seed in b if b[seed]["survived"]}
    near_a = {i for i in left if a[i]["max_ball_excursion"] <= 1.0}
    near_b = {i for i in right if b[i]["max_ball_excursion"] <= 1.0}
    rows.append({
      "v3b_only_within": len(near_a - near_b), "v4_only_within": len(near_b - near_a),
      "suite": case[0], "condition": case[1], "n": n,
      "v3b": _stats(a), "v4": _stats(b),
      "v3b_only": len(left - right), "v4_only": len(right - left),
    })
  return rows
