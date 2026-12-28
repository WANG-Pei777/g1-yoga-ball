"""Pair two native evaluations by suite, label and seed. Standard library only.

Exit status: 0 for a match, 1 for changed outcomes or a failed --exact check,
2 for input, coverage or output errors.
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean


def _index(payload):
  rows = {}
  for ep in payload["episodes"]:
    key = (ep["suite"], ep["label"], ep["seed"])
    if key in rows:
      raise ValueError(f"Duplicate episode {key}")
    rows[key] = ep
  if not rows:
    raise ValueError("Empty evaluation")
  return rows


def _code(payload):
  """Hash of the simulation code. Files written before it was recorded have none."""
  return payload.get("code", {}).get("simulation_sha256")


def _relation(reference, replay):
  """What a comparison of the two files can show."""
  a, b = _code(reference), _code(replay)
  if a is None and b is None:
    return "simulation code not recorded in either file"
  if a != b:
    return "different simulation code: before/after comparison, not a reproduction"
  if reference["platform"] == replay["platform"]:
    return "same simulation code, same platform"
  return "same simulation code, different platforms"


def _check_conditions(reference, replay, names):
  """Settings added to PhysicsCondition later are absent from old files; absent equals None."""
  for name in sorted(names):
    a, b = reference["conditions"].get(name), replay["conditions"].get(name)
    if a is None or b is None or any(a.get(k) != b.get(k) for k in a.keys() | b.keys()):
      raise ValueError(f"Different conditions: {name}")


def compare(reference, replay, subset=False):
  for field in ("policy_sha256", "mujoco_version", "push", "walk_speed"):
    if reference[field] != replay[field]:
      raise ValueError(f"Different {field}")
  rules = {payload.get("push_rule") for payload in (reference, replay)} - {None}
  if len(rules) > 1:
    raise ValueError("Different push_rule")
  if (
    "failure_criteria" in reference and "failure_criteria" in replay
    and reference["failure_criteria"] != replay["failure_criteria"]
  ):
    raise ValueError("Different failure_criteria")
  ref, run = _index(reference), _index(replay)
  _check_conditions(reference, replay, {ep["condition"] for ep in run.values()})
  missing = ref.keys() - run.keys()
  extra = run.keys() - ref.keys()
  if extra or (missing and not subset):
    raise ValueError(f"Coverage mismatch: missing={len(missing)}, extra={len(extra)}")
  groups = defaultdict(list)
  changes = []
  for key, trial in sorted(run.items()):
    original = ref[key]
    for field in ("condition", "duration_cap"):
      if original[field] != trial[field]:
        raise ValueError(f"Different {field} at {key}")
    if (original["survived"], original["failure_reason"]) != (
      trial["survived"],
      trial["failure_reason"],
    ):
      changes.append(
        {"key": key, "before": original["failure_reason"], "after": trial["failure_reason"]}
      )
    groups[key[:2]].append((original, trial))

  rows = []
  for (suite, label), pairs in groups.items():
    row = {"suite": suite, "label": label, "n": len(pairs)}
    for field in ("survived", "survival_time", "max_ball_excursion", "mean_ball_speed"):
      a, b = zip(*[(x[field], y[field]) for x, y in pairs], strict=True)
      if not all(map(math.isfinite, (*a, *b))):
        raise ValueError(f"Nonfinite {field}")
      errors = [abs(x - y) for x, y in zip(a, b, strict=True)]
      row[field] = {
        "reference": mean(a),
        "replay": mean(b),
        "mae": mean(errors),
        "max_abs": max(errors),
      }
    rows.append(row)
  return {
    "policy_sha256": reference["policy_sha256"],
    "mujoco_version": reference["mujoco_version"],
    "reference_platform": reference["platform"],
    "replay_platform": replay["platform"],
    "reference_code": _code(reference),
    "replay_code": _code(replay),
    "relation": _relation(reference, replay),
    "compared": len(run),
    "missing": len(missing),
    "changed_outcomes": changes,
    "groups": rows,
  }


def check_exact(reference, replay):
  """Check a same-platform rerun after compare() has verified coverage and settings."""
  if not _code(reference) or _code(reference) != _code(replay):
    raise ValueError("Exact comparison requires the same recorded simulation code")
  for field in ("platform", "software", "failure_criteria", "push_rule"):
    if field not in reference or reference[field] != replay.get(field):
      raise ValueError(f"Missing or different {field}")
  for field in ("source_sha256", "menagerie_xml_sha256"):
    if not reference["code"].get(field) or reference["code"][field] != replay["code"].get(field):
      raise ValueError(f"Missing or different {field}")
  # check_selected.py records its own digest outside code.source_sha256.
  field = "selection_script_sha256"
  if any(field in data or data.get("selected_trials_only") for data in (reference, replay)):
    digest = reference.get(field)
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
      raise ValueError(f"Missing or invalid {field}")
    if digest != replay.get(field):
      raise ValueError(f"Missing or different {field}")
  ref = _index(reference)
  for key, episode in _index(replay).items():
    if key not in ref or ref[key] != episode:
      raise ValueError(f"Episode fields differ at {key}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("reference", type=Path)
  parser.add_argument("replay", type=Path)
  parser.add_argument("--subset", action="store_true", help="Allow fewer seeds or conditions")
  parser.add_argument("--out", type=Path)
  parser.add_argument(
    "--exact", action="store_true", help="Also require identical sources, platform and episode fields"
  )
  args = parser.parse_args()
  try:
    reference = json.loads(args.reference.read_text())
    replay = json.loads(args.replay.read_text())
    result = compare(reference, replay, args.subset)
    if args.exact:
      try:
        check_exact(reference, replay)
      except ValueError as error:
        parser.exit(1, f"Exact comparison failed: {error}\n")
      print("Exact match of recorded environment, sources and every paired episode field")
    if args.out:
      args.out.write_text(json.dumps(result, indent=2) + "\n")
  except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
    parser.error(f"Cannot compare evaluations: {error}")
  print(
    f"Compared {result['compared']}, missing {result['missing']}, "
    f"changed outcomes {len(result['changed_outcomes'])}"
  )
  print(result["relation"])
  print("suite/condition: reference → replay success, mean absolute paired differences")
  for row in result["groups"]:
    rates = row["survived"]
    print(
      f"{row['suite']}/{row['label']} n={row['n']}: "
      f"{rates['reference']:.1%} → {rates['replay']:.1%}, "
      f"time {row['survival_time']['mae']:.3f} s, "
      f"excursion {row['max_ball_excursion']['mae']:.3f} m"
    )
  if result["changed_outcomes"]:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
