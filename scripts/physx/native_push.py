"""Native 100 N controls for the two PhysX variants missing from the Linux archive."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

from sim2sim import conditions
from sim2sim.evaluate import Job, _run, push_episode


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  policy = Path("checkpoints/stand_v3b.onnx")
  jobs = [
    (str(policy), Job("push", "100N", cond, push_episode(seed, 100.0)))
    for cond in (conditions.MATCHED, conditions.ALL["corner_feet"])
    for seed in range(100)
  ]
  with multiprocessing.get_context("spawn").Pool(4) as pool:
    rows = pool.map(_run, jobs)
  record = {
    "policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "episodes": rows,
  }
  args.out.parent.mkdir(exist_ok=True, parents=True)
  with args.out.open("x") as stream:
    json.dump(record, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
  main()
