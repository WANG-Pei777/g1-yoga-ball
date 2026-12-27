"""Optional sim-only position feedback for walk_v3b. Requires external localization."""

import argparse
import dataclasses
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean

import numpy as np

from sim2sim import conditions
from sim2sim.evaluate import _policy, _scene
from sim2sim.provenance import provenance
from sim2sim.rollout import EpisodeConfig, Push, _to_heading_frame, run_episode

POLICY = Path("checkpoints/walk_v3b.onnx")
BIAS = (-0.075, -0.02)
GAINS = (0.26, 0.2275)
LOOKAHEAD = 0.5
ALPHA = 0.08
LIMIT = 0.25
CASES = {
  "nominal": conditions.NOMINAL,
  "action_delay_20ms": conditions.ALL["action_delay_20ms"],
  "menagerie_model": conditions.MENAGERIE,
  "combined_hard": conditions.ALL["combined_hard"],
  "five_pushes": conditions.NOMINAL,
}
PUSHES = tuple(
  Push(t, 0.2, (100 * np.cos(np.radians(a)), 100 * np.sin(np.radians(a))))
  for t, a in [(12, 0), (22, 90), (32, 180), (42, 270), (52, 45)]
)


class PositionHold:
  """One instance per episode. Target world origin, where ball starts."""

  def __init__(self):
    self.previous = None
    self.velocity = np.zeros(2)

  def __call__(self, xy, quat, dt):
    if self.previous is not None:
      self.velocity += ALPHA * ((xy - self.previous) / dt - self.velocity)
    self.previous = xy.copy()
    error = _to_heading_frame(quat, xy + LOOKAHEAD * self.velocity)
    vx, vy = np.clip(BIAS - GAINS * error, -LIMIT, LIMIT)
    return np.array([vx, vy, 0.0])


def _trial(job):
  case, seed, assisted = job
  cond = CASES[case]
  model, handles = _scene(str(POLICY), cond)
  cfg = EpisodeConfig(60.0, seed, pushes=PUSHES if case == "five_pushes" else ())
  result = run_episode(
    model,
    handles,
    _policy(str(POLICY)),
    cond,
    cfg,
    command_source=PositionHold() if assisted else None,
  )
  return dict(case=case, seed=seed, assisted=assisted, **dataclasses.asdict(result))


def _fixed_bias(seed):
  model, handles = _scene(str(POLICY), conditions.NOMINAL)
  result = run_episode(
    model,
    handles,
    _policy(str(POLICY)),
    conditions.NOMINAL,
    EpisodeConfig(60.0, seed, command=(*BIAS, 0.0)),
  )
  return {"seed": seed, **dataclasses.asdict(result)}


def summarize(episodes):
  rows = []
  for case in CASES:
    for assisted in (False, True):
      group = [e for e in episodes if e["case"] == case and e["assisted"] == assisted]
      success = [e for e in group if e["survived"]]
      rows.append(
        {
          "case": case,
          "assisted": assisted,
          "n": len(group),
          "survived": len(success),
          "within_1m": sum(e["max_ball_excursion"] <= 1 for e in success),
          "mean_excursion_survivors": mean(e["max_ball_excursion"] for e in success)
          if success
          else None,
          "mean_speed_survivors": mean(e["mean_ball_speed"] for e in success) if success else None,
        }
      )
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--count", type=int, default=20)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.count < 1:
    parser.error("count must be positive")
  origin = provenance(POLICY)
  jobs = [
    (case, s, a) for case in CASES for s in range(1000, 1000 + args.count) for a in (False, True)
  ]
  with mp.get_context("spawn").Pool(args.workers) as pool:
    episodes = list(pool.imap(_trial, jobs, chunksize=2))
    bias_only = pool.map(_fixed_bias, range(1000, 1000 + args.count))
  rows = summarize(episodes)
  payload = {
    **origin,
    "conditions": {k: dataclasses.asdict(c) for k, c in CASES.items()},
    "duration": 60,
    "five_pushes": [dataclasses.asdict(p) for p in PUSHES],
    "feedback": {
      "bias": BIAS,
      "gains": GAINS,
      "lookahead": LOOKAHEAD,
      "alpha": ALPHA,
      "limit": LIMIT,
    },
    "nominal_bias_only": bias_only,
    "summary": rows,
    "episodes": episodes,
  }
  args.out.parent.mkdir(exist_ok=True, parents=True)
  args.out.write_text(json.dumps(payload, indent=1) + "\n")
  for row in rows:
    print(row)


if __name__ == "__main__":
  main()
