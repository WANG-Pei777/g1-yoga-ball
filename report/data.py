"""Loads evaluation JSON files and derives the numbers shown in the report."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

WILSON_Z = 1.96  # 95 % confidence.

# Plain-language description of every validation condition.
CONDITION_TEXT = {
  "matched": ("Control group (5 ms)", "5 ms step, built-in position servo, training solver settings"),
  "nominal": ("Standard group (2 ms)", "2 ms step, joint torques computed separately, MuJoCo default solver precision"),
  "raised_soles_15mm": ("Sole collision shapes raised 1.5 cm", "Selected with about 50% probability when v3b was trained"),
  "corner_feet": ("Different sole contact model", "Soles changed from 7 thin capsules to 4 corner points. v3b was not trained with these corner points"),
  "elliptic_cone": ("Different friction model", "Elliptic friction cone (training used a pyramidal approximation)"),
  "action_delay_10ms": ("Joint targets delayed 10 ms", "Only the target angles are delayed. The joint controller still reads the current state"),
  "action_delay_20ms": ("Joint targets delayed 20 ms", "The upper limit of action delay in training. Readings passed to the policy are not delayed"),
  "sensor_noise": ("Sensor noise", "Noise at the training level added to angular velocity, gravity direction, joint angles and joint velocities"),
  "ball_light_0.4x": ("Lighter ball: 1.0 kg", "Outside the training range of 1.2–5.0 kg"),
  "ball_heavy_2.5x": ("Heavier ball: 6.25 kg", "Outside the training range"),
  "ball_low_rolling_resistance": ("Ball rolls more easily", "Rolling resistance reduced to 40% of the training minimum"),
  "ball_soft_contact": ("Softer contact between ball and floor", "Equivalent time constant of the actual contact 20 ms → 35 ms. Foot-ball contact unchanged. Ball deformation is not simulated"),
  "slippery_feet_0.4": ("More slippery soles", "Friction coefficient 0.4, below the training minimum of 0.5"),
  "weak_motors_kp0.8": ("Motors 20% softer", "All PD gains multiplied by 0.8, beyond the ±10% used in training"),
  "combined_hard": ("Several conditions combined", "Elliptic cone + 10 ms delay + noise + light ball + low rolling resistance (sole friction stays at the standard 0.6)"),
  "soft_sole_and_floor_contact": ("Softer foot-ball and ball-floor contacts", "Foot-ball 20 ms → 50 ms, ball-floor 20 ms → 35 ms. The ball is still rigid and does not deform"),
  "menagerie_model": ("Different robot model file", "The DeepMind Menagerie G1, with different sole collision shapes, joint inertia and joint friction"),
}
WALK_TEXT = {"forward": "Forward", "backward": "Backward", "left": "Left", "right": "Right"}


@dataclass(frozen=True)
class Row:
  suite: str
  label: str
  episodes: int
  successes: int
  duration_cap: float
  mean_survival_time: float
  median_survival_time: float
  min_survival_time: float
  mean_ball_travel: float
  mean_tilt_deg: float
  mean_velocity_xy: tuple[float, float]
  mean_ball_speed: float
  mean_max_ball_excursion: float
  mean_heading_velocity_xy: tuple[float, float]

  @property
  def success_rate(self) -> float:
    return self.successes / self.episodes

  @property
  def wilson_lower(self) -> float:
    """Lower end of the 95 % Wilson interval for the success rate."""
    n, p, z = self.episodes, self.success_rate, WILSON_Z
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / (1 + z * z / n))


@dataclass(frozen=True)
class Credibility:
  """Worst diagnostics (sim2sim/monitor.py) over the episodes counted as successes."""

  successes: int
  longest_airborne_s: float
  min_foot_contact_fraction: float
  episodes_with_other_contact: int
  max_pelvis_offset: float
  max_tilt_deg: float
  numerical_events: int


@dataclass(frozen=True)
class Evaluation:
  policy_file: str
  policy_sha256: str
  mujoco_version: str
  platform: str
  software: dict[str, str]
  simulation_sha256: str  # Hash of the simulation code; empty for archived results.
  push_duration_s: float
  walk_speed: float
  rows: tuple[Row, ...]
  failure_reasons: dict[str, int]
  within_one_metre: int
  credibility: Credibility | None  # None for results archived before the diagnostics existed.

  def suite(self, name: str) -> tuple[Row, ...]:
    return tuple(r for r in self.rows if r.suite == name)

  def row(self, suite: str, label: str) -> Row:
    for r in self.rows:
      if r.suite == suite and r.label == label:
        return r
    raise KeyError(f"No result for {suite}/{label} in {self.policy_file}")

  @property
  def total_episodes(self) -> int:
    return sum(r.episodes for r in self.rows)


def _credibility(episodes: list[dict]) -> Credibility | None:
  successes = [e for e in episodes if e["survived"]]
  if not successes or "longest_airborne_s" not in successes[0]:
    return None
  return Credibility(
    successes=len(successes),
    longest_airborne_s=max(e["longest_airborne_s"] for e in successes),
    min_foot_contact_fraction=min(e["foot_contact_fraction"] for e in successes),
    episodes_with_other_contact=sum(e["other_contact_s"] > 0 for e in successes),
    max_pelvis_offset=max(e["max_pelvis_offset"] for e in successes),
    max_tilt_deg=max(e["max_tilt_deg"] for e in successes),
    # All episodes: a failure caused by numerical trouble must show up here as well.
    numerical_events=sum(
      e["mujoco_warnings"] + e["time_rewinds"] + e["nonfinite_steps"] for e in episodes
    ),
  )


def load_evaluation(path: Path) -> Evaluation:
  if not path.exists():
    raise FileNotFoundError(f"Evaluation file not found: {path}")
  raw = json.loads(path.read_text())
  groups: dict[tuple[str, str], list[dict]] = {}
  reasons: dict[str, int] = {}
  for ep in raw["episodes"]:
    key = (ep["suite"], ep["label"])
    groups.setdefault(key, []).append(ep)
    if ep["failure_reason"]:
      reasons[ep["failure_reason"]] = reasons.get(ep["failure_reason"], 0) + 1
  summaries = {(s["suite"], s["label"]): s for s in raw["summary"]}
  if len(summaries) != len(raw["summary"]) or summaries.keys() != groups.keys():
    raise ValueError(f"Missing or duplicate summary in {path}")

  successes = {}
  for key, episodes in groups.items():
    summary = summaries[key]
    n = len(episodes)
    if (
      n != summary["episodes"] or {e["seed"] for e in episodes} != set(range(n))
      or any(e["duration_cap"] != summary["duration_cap"] for e in episodes)
    ):
      raise ValueError(f"Trial counts, seeds or duration mismatch for {key} in {path}")
    successes[key] = sum(e["survived"] for e in episodes)
    if not math.isclose(successes[key] / n, summary["success_rate"], abs_tol=1e-12):
      raise ValueError(f"Success rate mismatch for {key} in {path}")
    if key[0] == "walk":
      for axis in range(2):
        mean = fmean(e["mean_heading_velocity_xy"][axis] for e in episodes)
        if not math.isclose(mean, summary["mean_heading_velocity_xy"][axis], abs_tol=1e-12):
          raise ValueError(f"Walking velocity mismatch for {key} in {path}")

  rows = tuple(
    Row(
      suite=s["suite"],
      label=s["label"],
      episodes=s["episodes"],
      successes=successes[(s["suite"], s["label"])],
      duration_cap=s["duration_cap"],
      mean_survival_time=s["mean_survival_time"],
      median_survival_time=s["median_survival_time"],
      min_survival_time=s["min_survival_time"],
      mean_ball_travel=s["mean_ball_travel"],
      mean_tilt_deg=s["mean_tilt_deg"],
      mean_velocity_xy=tuple(s["mean_velocity_xy"]),
      mean_ball_speed=s["mean_ball_speed"],
      mean_max_ball_excursion=s["mean_max_ball_excursion"],
      mean_heading_velocity_xy=tuple(s["mean_heading_velocity_xy"]),
    )
    for s in raw["summary"]
  )
  return Evaluation(
    policy_file=raw["policy_file"],
    policy_sha256=raw["policy_sha256"],
    mujoco_version=raw["mujoco_version"],
    platform=raw["platform"],
    software=raw.get("software", {}),
    simulation_sha256=raw.get("code", {}).get("simulation_sha256", ""),
    push_duration_s=raw["push"]["duration_s"],
    walk_speed=raw["walk_speed"],
    rows=rows,
    failure_reasons=reasons,
    within_one_metre=sum(
      ep["survived"] and ep["max_ball_excursion"] <= 1.0
      for ep in raw["episodes"] if (ep["suite"], ep["label"]) == ("stand", "nominal")
    ),
    credibility=_credibility(raw["episodes"]),
  )


def push_force(label: str) -> float:
  return float(label.rstrip("N"))


def push_impulse(label: str, duration_s: float) -> float:
  """Impulse of a push in N·s."""
  return push_force(label) * duration_s
