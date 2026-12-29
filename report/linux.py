"""Read Linux replicates separately from the Mac evaluation. No simulator required."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from sim2sim.compare import compare

BASE = "568d94445206081ad151bd2439b814b8e1e09f94"


def _check_origin(run: dict, ref: dict, commit: str = BASE) -> None:
  if (
    not run["platform"].startswith("Linux-") or run["software"]["machine"] != "x86_64"
    or run["code"]["git_commit"] != commit
    or any(run[k] != ref[k] for k in ("policy_file", "policy_sha256", "mujoco_version"))
    or any(run["code"][k] != ref["code"][k] for k in ("source_sha256", "simulation_sha256"))
  ):
    raise ValueError("Linux run differs from the published simulation or policy")


def _sweep(parts: list[dict], refs: dict) -> dict:
  """Pool disjoint seeds, never simple averages over unequal shards."""
  groups = defaultdict(dict)
  for index, part in enumerate(parts):
    if part["shard"] != [index, 3] or part["seeds"] != 100 or len(part["episodes"]) != 1800:
      raise ValueError("Unexpected Linux delay shard")
    for policy, ref in refs.items():
      _check_origin(part["provenance"][policy], ref)
    for e in part["episodes"]:
      policy, force, a, s, seed = (e[k] for k in ("policy", "force", "action_ms", "sensor_ms", "seed"))
      group = groups[policy, force, a, s]
      t = e["survival_time"]
      cap = 15 if force else 60
      if (policy not in refs or seed in group or not 0 < t <= cap + 1e-8
          or e["survived"] is not (e["failure_reason"] == "")
          or e["failure_reason"] not in ("", "fell_off_ball", "tipped_over")
          or (e["survived"] and not math.isclose(t, cap))):
        raise ValueError("Invalid Linux delay episode")
      group[seed] = e["survived"]
  if len(groups) != 54 or any(set(g) != set(range(100)) for g in groups.values()):
    raise ValueError("Incomplete Linux delay sweep")
  return {key: sum(group.values()) for key, group in groups.items()}


def load_linux(root: Path, main: dict, v4: dict) -> dict:
  base = root / "results/linux"
  names = [
    "stand_v3b.json", "quick.json", "stand_v4_selected.json", "parity_gpu.json", "parity_gpu_repeat.json",
    *(f"delay_sweep_{i}.json" for i in range(3)),
  ]
  files = [root / "scripts/delay_sweep.py", *(base / n for n in names)]
  sums = {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
  expected = "".join(f"{sums[n]}  {n}\n" for n in sorted(sums))
  if (base / "SHA256SUMS").read_text() != expected:
    raise ValueError("Linux archive checksum mismatch")

  def read(name):
    return json.loads((base / name).read_text())

  refs = {r["policy_file"]: r for r in (main, v4)}
  gpu = [read("parity_gpu.json"), read("parity_gpu_repeat.json")]
  for index, record in enumerate(gpu):
    _check_origin(record, main, BASE + ("-dirty" if index else ""))
    if (
      record["training_device"] != "cuda:0" or record["training_task"] != "G1-YogaBall-Stand"
      or record["condition"] != "matched" or record["foot_contact"] != "capsules"
      or record["command"] != [0, 0, 0] or record["seed"] != 0 or record["control_dt_s"] != 0.02
      or record["control_steps"] != 500 or record["paired_transitions"] != 499
      or record["parity_script_sha256"] != hashlib.sha256(
        (root / "scripts/parity_check.py").read_bytes()
      ).hexdigest()
      or record["task_source_sha256"] != {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root / "src/g1_yoga_ball").glob("*.py") if not p.name.startswith("._")
      }
    ):
      raise ValueError(f"GPU check {index + 1}: configuration or source differs from the archived parity_check.py and src/g1_yoga_ball/*.py")

  counts = _sweep([read(f"delay_sweep_{i}.json") for i in range(3)], refs)
  full = read("stand_v3b.json")
  _check_origin(full, main)
  if full["code"]["menagerie_xml_sha256"] != main["code"]["menagerie_xml_sha256"]:
    raise ValueError("Linux evaluation used a different secondary model")
  quick = read("quick.json")
  selected = read("stand_v4_selected.json")
  _check_origin(quick, main)
  _check_origin(selected, v4)
  if (selected["selection_script_sha256"] != v4["selection_script_sha256"]
      or quick["code"]["menagerie_xml_sha256"] != main["code"]["menagerie_xml_sha256"]):
    raise ValueError("Unexpected Linux selection or secondary model")
  return {
    "gpu": gpu,
    "delay": counts,
    "quick": compare(main, quick, subset=True),
    "full": compare(main, full),
    "v4": compare(v4, selected),
  }
