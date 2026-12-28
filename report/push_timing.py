"""Reconstruct the delivered evaluation's single-push timing without loading MuJoCo."""

from collections import Counter


def push_step_counts(current: dict) -> dict[int, int]:
  """Map the number of physics steps with applied force to the number of trials."""
  nominal = current["conditions"]["nominal"]
  dt, control_dt = nominal["timestep"], nominal["control_dt"]
  if (nominal["name"], dt, control_dt) != ("nominal", 0.002, 0.02):
    raise ValueError("Unexpected nominal push clock")
  start = current["push"]["time_s"]
  end = start + current["push"]["duration_s"]

  # rollout.py sets the force before mj_step and checks failure at control boundaries.
  # Repeated double addition is intentional. Multiplication or rounding shifts the window.
  time, steps = 0.0, 0
  at_stop = {}
  for _ in range(round(15 / control_dt)):
    for _ in range(round(control_dt / dt)):
      if start <= time < end:
        steps += 1
      time += dt
    at_stop[time] = steps

  counts = Counter()
  for ep in current["episodes"]:
    if ep["suite"] != "push":
      continue
    if ep["condition"] != "nominal" or ep["duration_cap"] != 15 or ep["time_rewinds"]:
      raise ValueError("Expected a nominal push trial with no clock rewinds")
    stop = ep["survival_time"]
    if stop not in at_stop:
      raise ValueError(f"Push survival time {stop} disagrees with the simulation clock")
    counts[at_stop[stop]] += 1
  return dict(sorted(counts.items()))
