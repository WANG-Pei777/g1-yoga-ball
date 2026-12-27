"""Read-only audit of a G1 evaluation. Archived files only need the standard library.

Use --require-current with the project's Python environment to also check the exact
simulation and source fingerprints, run metadata and contact diagnostics.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean, median

# Canonical non-null parameters of the 22 full-suite conditions in b6b5bf5.
CONDITION_SHA = "3be0e503ee9654b7430cf6835d44b2105b8269fa75635dc5b91eb522bbfac16d"
NOMINAL_SHA = "36c52d796340923df602286b274f0dc78f5b919d28af2f36a8c5685176deb3cd"
SOFT_SHA = "8d5c736927788bbba147ff0ee5f5a3a419a4231dba0a1cf0164c6b3717eb300e"
# unitree_g1/g1.xml at the commit pinned by scripts/fetch_menagerie.sh.
MENAGERIE_SHA = "106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489"
ROBUST = """raised_soles_15mm corner_feet elliptic_cone action_delay_10ms action_delay_20ms
sensor_noise ball_light_0.4x ball_heavy_2.5x ball_low_rolling_resistance ball_soft_contact
slippery_feet_0.4 weak_motors_kp0.8 combined_hard menagerie_model"""
DIAG = """train_model+joint_friction_0.3 train_model+joint_friction_0.1
train_model+uniform_armature_0.01 menagerie-joint_friction menagerie+training_armature menagerie_feet_only"""
SUITES = {
  "stand": (200, 60, "matched nominal"),
  "robustness": (100, 60, ROBUST),
  "diagnostic": (50, 60, DIAG),
  "push": (100, 15, "50N 100N 150N 200N 250N 300N 400N"),
  "walk": (100, 30, "forward backward left right"),
  "supplementary": (100, 60, "soft_sole_and_floor_contact"),
}
STAND = ("stand", "robustness", "diagnostic", "push")
TASKS = {
  "stand": (STAND, CONDITION_SHA),
  "walk": ((*STAND, "walk"), CONDITION_SHA),
  "directions": (("walk",), NOMINAL_SHA),
  "supplementary": (("supplementary",), SOFT_SHA),
}


def require(ok, message):
  if not ok:
    raise ValueError(message)


def near(x, y):
  return type(x) in (int, float) and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


def check_summary(row, eps, cap, key):
  times = [e["survival_time"] for e in eps]
  expected = {
    "episodes": len(eps),
    "duration_cap": cap,
    "success_rate": fmean(e["survived"] for e in eps),
    "mean_survival_time": fmean(times),
    "min_survival_time": min(times),
    "median_survival_time": median(times),
  }
  for field in (
    "ball_travel",
    "ball_displacement",
    "max_ball_excursion",
    "mean_tilt_deg",
    "mean_ball_speed",
  ):
    name = field if field.startswith("mean_") else "mean_" + field
    expected[name] = fmean(e[field] for e in eps)
  for field, value in expected.items():
    require(near(row[field], value), f"{key} summary mismatch: {field}")
  for field in ("mean_velocity_xy", "mean_heading_velocity_xy"):
    require(all(len(e[field]) == 2 for e in [row, *eps]), f"{key} invalid {field}")
    for axis in (0, 1):
      require(
        near(row[field][axis], fmean(e[field][axis] for e in eps)),
        f"{key} mismatch: {field}[{axis}]",
      )


def check_current(d, task):
  # Import from this checkout when invoked as "python scripts/verify_eval.py".
  if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  from sim2sim.evaluate import summarize_monitor
  from sim2sim.provenance import simulation_code_sha256, source_fingerprints

  code = d["code"]
  require(code["simulation_sha256"] == simulation_code_sha256(), "simulation hash mismatch")
  require(code.get("source_sha256") == source_fingerprints(), "source fingerprints mismatch")
  if task in ("stand", "walk"):
    require(code["menagerie_xml_sha256"] == MENAGERIE_SHA, "Menagerie XML hash mismatch")
  require(
    d["push_rule"]
    == "one push per episode on torso_link, direction uniform from default_rng(10000 + seed)",
    "unexpected push rule",
  )
  criteria = d["failure_criteria"]
  require(
    criteria["max_tilt_deg"] == 60 and criteria["min_pelvis_height_above_ball_top_m"] == 0.45,
    "failure criteria mismatch",
  )
  require(d["monitor"] == summarize_monitor(d["episodes"]), "monitor summary mismatch")


def verify(args):
  d = json.loads(args.results.read_text(encoding="utf-8"))
  json.dumps(d, allow_nan=False)  # Reject NaN and infinity anywhere in the file.
  sha = hashlib.sha256(args.policy.read_bytes()).hexdigest()
  require(d["policy_sha256"] == sha, "policy SHA-256 mismatch")
  require(
    d["push"] == {"time_s": 5.0, "duration_s": 0.2} and d["walk_speed"] == 0.2, "push/walk settings"
  )
  warnings = []
  code = d.get("code", {}).get("simulation_sha256")
  if not code:
    warnings.append("No simulation hash. Verify source revision and scene independently.")
  else:
    require(re.fullmatch("[0-9a-f]{64}", code), "malformed simulation hash")
  if str(d.get("code", {}).get("git_commit")).endswith("-dirty"):
    warnings.append("Tracked changes at run start.")
  current = getattr(args, "require_current", False)
  suites, condition_sha = TASKS[args.task]
  groups = {(suite, label): {} for suite in suites for label in SUITES[suite][2].split()}
  # The directions-only run tests nominal physics. Do not require or count the
  # other groups that are part of --task walk.
  condition_names = {"nominal" if s in ("push", "walk") else n for s, n in groups}
  conditions = {
    n: {k: v for k, v in d["conditions"][n].items() if v is not None} for n in condition_names
  }
  require(
    hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest() == condition_sha,
    "condition parameters differ from the selected protocol",
  )
  if current or "requested_episodes" in d or "skipped_conditions" in d:
    require(d.get("requested_episodes") == len(d["episodes"]), "requested episode count mismatch")
    require(d.get("skipped_conditions") == [], "skipped conditions")
  monitored = current or "monitor" in d
  for e in d["episodes"]:
    key, seed = (e["suite"], e["label"]), e["seed"]
    require(key in groups, f"unexpected group {key}")
    n, cap, _ = SUITES[key[0]]
    tag = f"{key} seed {seed}"
    require(
      type(seed) is int and 0 <= seed < n and seed not in groups[key], f"{tag} invalid/duplicate"
    )
    cond = "nominal" if key[0] in ("push", "walk") else key[1]
    require(e["condition"] == cond and e["duration_cap"] == cap, f"{tag} condition/cap")
    t, ok, reason = e["survival_time"], e["survived"], e["failure_reason"]
    require(0 < t <= cap + 1e-8 and near(t, round(t / 0.02) * 0.02), f"{tag} invalid time")
    require(
      (ok is True and reason == "" and near(t, cap))
      or (ok is False and reason in ("fell_off_ball", "tipped_over")),
      f"{tag} outcome/reason",
    )
    require(
      all(
        e.get(f, None if monitored else 0) == 0
        for f in ("mujoco_warnings", "time_rewinds", "nonfinite_steps")
      ),
      f"{tag} simulator anomaly",
    )
    require(near(e["mean_ball_speed"], e["ball_travel"] / t), f"{tag} inconsistent speed")
    for field in (
      "max_tilt_deg",
      "mean_tilt_deg",
      "mean_abs_torque",
      "ball_displacement",
      "ball_travel",
      "max_ball_excursion",
    ):
      require(type(e[field]) in (int, float) and e[field] >= 0, f"{tag} invalid {field}")
    require(
      e["mean_tilt_deg"] <= e["max_tilt_deg"] + 1e-8 and (not ok or e["max_tilt_deg"] <= 60 + 1e-8),
      f"{tag} inconsistent tilt",
    )
    require(
      e["ball_displacement"] <= e["max_ball_excursion"] + 1e-8
      and e["max_ball_excursion"] <= e["ball_travel"] + 1e-8,
      f"{tag} inconsistent travel",
    )
    groups[key][seed] = e
  summaries = {(r["suite"], r["label"]): r for r in d["summary"]}
  require(
    len(summaries) == len(d["summary"]) and summaries.keys() == groups.keys(), "summary coverage"
  )
  counts = {}
  for key, by_seed in groups.items():
    n, cap, _ = SUITES[key[0]]
    require(len(by_seed) == n, f"{key} expected {n} seeds, found {len(by_seed)}")
    check_summary(summaries[key], list(by_seed.values()), cap, key)
    counts[key] = sum(e["survived"] for e in by_seed.values())
  if current:
    check_current(d, args.task)
  return {
    "verified": True,
    "task": args.task,
    "policy_sha256": sha,
    "simulation_sha256": code,
    "current_sources_checked": current,
    "episodes": len(d["episodes"]),
    "groups": len(groups),
    "nominal_successes": counts.get(("stand", "nominal")),
    "worst_robust_successes": min(
      (v for (s, _), v in counts.items() if s == "robustness"), default=None
    ),
    "push_successes": {k: v for (s, k), v in counts.items() if s == "push"},
    "supplementary_successes": {k: v for (s, k), v in counts.items() if s == "supplementary"},
    "walk_survivals": {k: v for (s, k), v in counts.items() if s == "walk"},
    "warnings": warnings,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--results", type=Path, required=True)
  parser.add_argument(
    "--task",
    choices=TASKS,
    required=True,
    help="stand 2800, walk 3200, directions only 400, supplementary only 100",
  )
  parser.add_argument(
    "--require-current",
    action="store_true",
    help="also check current checkout and monitor summary (needs project dependencies)",
  )
  try:
    result = verify(parser.parse_args())
  except (
    OSError,
    ValueError,
    TypeError,
    LookupError,
    AttributeError,
    ArithmeticError,
    ImportError,
  ) as exc:
    result = {"verified": False, "error": str(exc)}
  print(json.dumps(result, indent=2, ensure_ascii=False))
  raise SystemExit(0 if result["verified"] else 1)
