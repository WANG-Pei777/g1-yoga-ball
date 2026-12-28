"""Run 500 selected stand_v4 trials. Launch from the integrated repository root."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import multiprocessing as mp
import sys

sys.path.insert(0, str(Path.cwd()))
from sim2sim import evaluate as ev
from sim2sim.provenance import provenance

CASES = {("stand", "nominal"), ("robustness", "corner_feet"), ("push", "100N"), ("push", "150N")}


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("policy", type=Path)
  ap.add_argument("out", type=Path)
  ap.add_argument("--workers", type=int, default=7)
  args = ap.parse_args()
  if args.out.exists():
    raise FileExistsError(args.out)
  meta = provenance(args.policy)
  script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  jobs = [job for job in ev.build_jobs(200, 100, 100, 0, 0) if (job.suite, job.label) in CASES]
  assert len(jobs) == 500
  with mp.get_context("spawn").Pool(args.workers) as pool:
    episodes = []
    for row in pool.imap(ev._run, [(str(args.policy.resolve()), job) for job in jobs], chunksize=2):
      episodes.append(row)
      if len(episodes) % 50 == 0:
        print("Completed", len(episodes), flush=True)
  after = provenance(args.policy)
  assert meta["policy_sha256"] == after["policy_sha256"]
  assert meta["code"]["source_sha256"] == after["code"]["source_sha256"]
  assert script_hash == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  result = {
    **meta,
    "selected_trials_only": True,
    "selection_script_sha256": script_hash,
    "requested_episodes": len(jobs),
    "skipped_conditions": [],
    "push": {"duration_s": ev.PUSH_DURATION, "time_s": ev.PUSH_TIME},
    "push_rule": f"one push per episode on torso_link, direction uniform from default_rng({ev.PUSH_SEED_OFFSET} + seed)",
    "walk_speed": ev.WALK_SPEED,
    "conditions": {n: asdict(c) for n, c in ev.conditions.ALL.items()},
    "summary": ev.summarize(episodes),
    "monitor": ev.summarize_monitor(episodes),
    "episodes": episodes,
  }
  with args.out.open("x") as f:
    f.write(json.dumps(result, indent=1, allow_nan=False))

if __name__ == "__main__":
  main()
