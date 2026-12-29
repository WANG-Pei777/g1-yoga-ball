"""Compare the frozen PhysX runs with the corresponding MuJoCo seeds, without Isaac Sim."""

import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

PUSHES = ("push_50N", "push_100N", "push_150N")
MAIN = ("stand", "no_rolling_resistance", "action_delay_20ms", *PUSHES, "no_policy")
RUNS = ("main", "matched_5ms", "corners", "solver_32_8", "dt_1ms")


def _digest(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _stats(rows: list[dict], cap: int) -> dict:
  if sorted(e["seed"] for e in rows) != list(range(100)):
    raise ValueError("Expected one episode per seed from 0 to 99")
  for e in rows:
    t = e["survival_time"]
    if (
      e["duration_cap"] != cap or not 0 < t <= cap + 1e-8
      or e["failure_reason"] not in ("", "fell_off_ball", "tipped_over")
      or e["survived"] is not (e["failure_reason"] == "")
      or (e["survived"] and not math.isclose(t, cap))
      or not 0 <= e["max_ball_excursion"] <= e["ball_travel"] + 1e-8
    ):
      raise ValueError(f"Invalid episode for seed {e['seed']}")
  return {
    "episodes": len(rows),
    "survived": sum(e["survived"] for e in rows),
    "within_1m": sum(e["survived"] and e["max_ball_excursion"] <= 1 for e in rows),
    "mean_survival_time": fmean(e["survival_time"] for e in rows),
    "mean_max_ball_excursion": fmean(e["max_ball_excursion"] for e in rows),
    "travel": fmean(e["ball_travel"] for e in rows),
    "failed": sorted(e["seed"] for e in rows if not e["survived"]),
  }


def _run(data: dict, name: str) -> dict:
  conditions = MAIN if name == "main" else ("stand", "push_100N")
  steps = {"matched_5ms": 0.005, "dt_1ms": 0.001}
  if (
    data["control_dt"] != 0.02 or data["timestep"] != steps.get(name, 0.002)
    or data["solver_iterations"] != ([32, 8] if name == "solver_32_8" else [16, 4])
    or data["foot_contact"] != ("corners" if name == "corners" else "capsules")
    or data["joint_control"] != (
      "implicit PhysX drive" if name == "matched_5ms" else "explicit PD at every physics step"
    )
    or len(data["episodes"]) != 100 * len(conditions)
    or [r["condition"] for r in data["summary"]] != list(conditions)
  ):
    raise ValueError(f"Unexpected PhysX configuration for {name}")
  groups = {}
  for row in data["summary"]:
    key = row["condition"]
    cap = 15 if key in PUSHES else 10 if key == "no_policy" else 60
    records = [e for e in data["episodes"] if e["condition"] == key]
    stats = _stats(records, cap)
    if row["duration_cap"] != cap or any(
      not math.isclose(stats[k], row[k], abs_tol=1e-9)
      for k in ("episodes", "survived", "within_1m", "mean_survival_time", "mean_max_ball_excursion")
    ):
      raise ValueError(f"PhysX summary disagrees with episodes in {name}/{key}")
    groups[key] = stats
  return groups


def load_physx(root: Path, policy_sha: str) -> dict:
  base = root / "results/physx"
  scripts = root / "scripts/physx"
  if policy_sha != _digest(root / "checkpoints/stand_v3b.onnx"):
    raise ValueError("Unexpected stand_v3b checkpoint")
  code = {p.name: _digest(p) for p in (scripts / "code").glob("*.py") if not p.name.startswith("._")}
  runs = {}
  for name in RUNS:
    data = json.loads((base / f"{name}.json").read_text())
    runs[name] = _run(data, name)
    model = base / "model" / (data["foot_contact"] + ".json")
    if (data["policy_sha256"] != policy_sha or data["code_sha256"] != code
        or data["model_sha256"] != _digest(model)):
      raise ValueError(f"Inconsistent PhysX policy, code or model for {name}")

  linux = json.loads((root / "results/linux/stand_v3b.json").read_text())
  extra = json.loads((base / "native_push.json").read_text())
  if (linux["policy_sha256"] != policy_sha or extra["policy_sha256"] != policy_sha
      or extra["script_sha256"] != _digest(scripts / "native_push.py")):
    raise ValueError("MuJoCo comparison uses a different policy or script")
  native = {}
  for key in ("stand", *PUSHES):
    label = "nominal" if key == "stand" else key.removeprefix("push_")
    rows = [e for e in linux["episodes"] if e["label"] == label and e["seed"] < 100]
    native[key] = _stats(rows, 60 if key == "stand" else 15)
  for key, condition in (("matched_5ms", "matched"), ("corners", "corner_feet")):
    rows = [e for e in extra["episodes"] if e["condition"] == condition and e["label"] == "100N"]
    native[key] = _stats(rows, 15)
  runs["native"] = native
  return runs


if __name__ == "__main__":
  root = Path(__file__).resolve().parents[1]
  for run, groups in load_physx(root, _digest(root / "checkpoints/stand_v3b.onnx")).items():
    for label, stats in groups.items():
      print(f"{run:14} {label:24} {stats['survived']:3}/100  "
            f"{stats['mean_survival_time']:5.2f} s  {stats['mean_max_ball_excursion']:.2f} m")
