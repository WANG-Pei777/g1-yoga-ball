"""Loads everything the report needs: result files, videos and the report configuration."""

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from report.data import WALK_TEXT, Evaluation, load_evaluation
from report.linux import load_linux
from report.paired import load_pair
from report.physx import load_physx
from report.push_timing import push_step_counts
from sim2sim.compare import check_exact, compare


@dataclass(frozen=True)
class Version:
  name: str
  change: str
  evaluation: Evaluation
  curve: dict | None


@dataclass(frozen=True)
class ReportInputs:
  author: str
  date: str
  repo_url: str
  versions: tuple[Version, ...]  # Oldest first; the last one is the delivered policy.
  history: tuple[Version, ...]  # Linux results, pre-sync only.
  walk: tuple[tuple[str, Evaluation], ...]  # (name, evaluation) of velocity-command policies.
  soft_contact: Evaluation  # Supplementary test, reported apart from the main evaluation.
  endurance: dict
  torque: dict
  hardware: dict
  sensor_delay: dict
  hold: dict
  before_after: dict  # sim2sim.compare: old and new simulation code on the same machine.
  quick_count: int
  scene_change: dict
  feet: dict
  hold_after_sync: dict
  hold_before: dict  # Position-hold results of the old code.
  cross_platform: dict  # sim2sim.compare: Linux and macOS, old simulation code only.
  parity: dict
  video_data_uri: str
  video_poster: str
  failure_video_data_uri: str
  failure_video_poster: str
  comparison_video_data_uri: str
  comparison_video_poster: str
  failure_episode: dict
  push_steps: dict[int, int]  # Applied physics steps -> number of single-push trials.
  push_dt: float  # Nominal physics timestep in seconds.
  linux: dict
  physx: dict
  paired: list[dict]
  video_description: str
  walk_video_data_uri: str | None
  walk_video_poster: str | None
  walk_video_description: str

  @property
  def final(self) -> Version:
    return self.versions[-1]


def _load_json(path: Path) -> dict:
  if not path.exists():
    raise FileNotFoundError(f"Missing input file: {path}")
  return json.loads(path.read_text())


def _video_data_uri(path: Path) -> str:
  if not path.exists():
    raise FileNotFoundError(f"Missing video: {path}")
  return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _poster_data_uri(video: Path) -> str:
  """Use the same-stem JPEG made by scripts/extract_posters.py. No decoder needed."""
  path = video.with_suffix(".jpg")
  jpeg = path.read_bytes()
  if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
    raise ValueError(f"Invalid JPEG poster: {path}")
  return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def _load_walk(root: Path, entries: list[dict]) -> tuple[tuple[str, Evaluation], ...]:
  """The text and video identify A and B by name, independent of the result paths."""
  policies = (("Walk A", "walk_v2.onnx"), ("Walk B", "walk_v3b.onnx"))
  if [e.get("name") for e in entries] != [name for name, _ in policies]:
    raise ValueError("Expected walking policies Walk A then Walk B")
  a, b = (root / e["evaluation"] for e in entries)
  if a.samefile(b):
    raise ValueError("Walking policies A and B use the same evaluation file")

  results = []
  for (name, policy), path in zip(policies, (a, b), strict=True):
    walk = load_evaluation(path)
    expected = hashlib.sha256((root / "checkpoints" / policy).read_bytes()).hexdigest()
    if walk.policy_file != policy or walk.policy_sha256 != expected:
      raise ValueError(f"Unexpected policy or hash for {name} ({policy}) in {path}")
    rows = walk.suite("walk")
    if (
      len(rows) != 4 or {r.label for r in rows} != WALK_TEXT.keys()
      or any(r.episodes != 100 or r.duration_cap != 30 for r in rows)
    ):
      raise ValueError("Report requires four directions at 100 trials of 30 seconds each")
    results.append((name, walk))
  first, second = (walk for _, walk in results)
  if first.policy_sha256 == second.policy_sha256:
    raise ValueError("Walking policies A and B have identical checkpoints")
  if first.walk_speed != second.walk_speed:
    raise ValueError("Walking policies A and B used different speed commands")
  return tuple(results)


def _load_sensor_delay(root: Path, path: Path, current: dict) -> dict:
  """Check the supplementary experiment before showing its results alongside the main run."""
  data = _load_json(path)
  digest = hashlib.sha256((root / "scripts/check_sensor_delay.py").read_bytes()).hexdigest()
  if data["script_sha256"] != digest or data["failure_criteria"] != current["failure_criteria"]:
    raise ValueError("Sensor delay protocol differs from the reported experiment")
  cases = {
    "nominal": ("nominal", 0.0), "action_delay_20ms": ("action_delay_20ms", 0.0),
    "sensor_delay_20ms": ("nominal", 0.02), "both_delay_20ms": ("action_delay_20ms", 0.02),
  }
  seeds = list(range(20))
  if data["duration_cap"] != 60 or data["seeds"] != seeds or len(data["episodes"]) != 80:
    raise ValueError("Expected four delay conditions on the same 20 seeds")
  for name, (base, delay) in cases.items():
    expected = {**current["conditions"][base], "sensor_delay_s": delay}
    rows = [e for e in data["episodes"] if e["case"] == name]
    if data["conditions"][name] != expected or sorted(e["seed"] for e in rows) != seeds:
      raise ValueError(f"Incorrect sensor delay conditions or seeds for {name}")
    summary = data["summary"][name]
    if (
      summary["episodes"] != len(rows) or summary["survived"] != sum(e["survived"] for e in rows)
      or summary["mean_survival_time"] != fmean(e["survival_time"] for e in rows)
      or any(e["time_rewinds"] or e["mujoco_warnings"] or e["nonfinite_steps"] for e in rows)
    ):
      raise ValueError(f"Unreliable sensor delay results for {name}")
  return data


def _hardware(root: Path, config: dict, reference: dict) -> dict:
  """Keep the Linux sensitivity scan separate from the two Mac checks."""
  script = hashlib.sha256((root / "scripts/check_hardware_gaps.py").read_bytes()).hexdigest()
  linux, mac = (_load_json(root / config[k]) for k in ("hardware", "hardware_mac"))
  outcomes = []
  for run, platform, cases in (
    (linux, "Linux-", set(linux["cases"])),
    (mac, "macOS-", {"push100_combined", "stand_no_policy"}),
  ):
    if (not run["platform"].startswith(platform) or run["script_sha256"] != script
        or run["policy_sha256"] != reference["policy_sha256"]
        or run["code"]["source_sha256"] != reference["code"]["source_sha256"]):
      raise ValueError(f"{platform} hardware checks differ from the published script or simulation")
    outcomes_by_case = {case: {} for case in cases}
    for e in run["episodes"]:
      group = outcomes_by_case[e["case"]]
      if e["seed"] in group or e["survived"] != (e["failure_reason"] == ""):
        raise ValueError("Duplicate seed or inconsistent hardware result")
      group[e["seed"]] = e["survived"]
    if any(set(group) != set(range(100)) for group in outcomes_by_case.values()):
      raise ValueError("Incomplete hardware check")
    outcomes.append(outcomes_by_case)
  full, sampled = outcomes
  key = "push100_combined"
  no_policy = [e["survival_time"] for e in linux["episodes"] if e["case"] == "stand_no_policy"]
  return {
    "wins": {case: sum(group.values()) for case, group in full.items()},
    "no_policy_time": fmean(no_policy),
    "mac_combined": sum(sampled[key].values()),
    "changed": sum(full[key][i] != result for i, result in sampled[key].items()),
  }


def load_inputs(config_path: Path) -> ReportInputs:
  config = _load_json(config_path)
  root = config_path.parent.parent
  walk = _load_walk(root, config.get("walk", []))

  def versions(group: str) -> tuple[Version, ...]:
    return tuple(
      Version(
        name=v["name"],
        change=v["change"],
        evaluation=load_evaluation(root / v["evaluation"]),
        curve=_load_json(root / v["curve"]) if v.get("curve") else None,
      )
      for v in config[group]
    )

  def baseline(path: Path) -> dict:
    data = _load_json(path)
    if not data.get("platform", "").startswith("macOS-"):
      raise ValueError(f"{path}: the report text is based on the macOS archive. Use sim2sim.compare to check Linux reruns.")
    return data

  delivered = root / config["versions"][-1]["evaluation"]
  current = baseline(delivered)
  quick = baseline(root / config["quick"])
  selected = baseline(root / config["paired_stand"])
  paired = load_pair(root, delivered, root / config["paired_stand"])
  failure, = (
    ep for ep in current["episodes"]
    if (ep["suite"], ep["label"], ep["seed"]) == ("push", "150N", 0)
  )
  if failure["survived"] or failure["failure_reason"] != "fell_off_ball":
    raise ValueError("The recorded failure no longer matches the published push trial")
  quick_pairs = compare(current, quick, subset=True)
  check_exact(current, quick)
  walk_video = config.get("walk_video")
  inputs = ReportInputs(
    author=config["author"],
    quick_count=quick_pairs["compared"],
    date=config["date"],
    repo_url=config["repo_url"],
    versions=versions("versions"),
    history=versions("history"),
    walk=walk,
    soft_contact=load_evaluation(root / config["soft_contact"]),
    endurance=_load_json(root / config["endurance"]),
    torque=_load_json(root / config["torque"]),
    hardware=_hardware(root, config, current),
    sensor_delay=_load_sensor_delay(root, root / config["sensor_delay"], current),
    hold=_load_json(root / config["hold"]),
    before_after=compare(
      _load_json(root / config["before_fix"]), _load_json(root / config["after_sync"])
    ),
    feet=_load_json(root / config["feet"]),
    hold_after_sync=_load_json(root / config["hold_after_sync"]),
    scene_change=compare(
      _load_json(root / config["after_sync"]), current
    ),
    hold_before=_load_json(root / config["hold_before_fix"]),
    cross_platform=_load_json(root / config["cross_platform"]),
    parity=_load_json(root / config["parity"]),
    video_data_uri=_video_data_uri(root / config["video"]),
    video_poster=_poster_data_uri(root / config["video"]),
    failure_video_data_uri=_video_data_uri(root / config["failure_video"]),
    failure_video_poster=_poster_data_uri(root / config["failure_video"]),
    comparison_video_data_uri=_video_data_uri(root / config["comparison_video"]),
    comparison_video_poster=_poster_data_uri(root / config["comparison_video"]),
    failure_episode=failure,
    push_steps=push_step_counts(current),
    push_dt=current["conditions"]["nominal"]["timestep"],
    linux=load_linux(root, current, selected),
    physx=load_physx(root, current["policy_sha256"]),
    paired=paired,
    video_description=config["video_description"],
    walk_video_data_uri=_video_data_uri(root / walk_video) if walk_video else None,
    walk_video_poster=_poster_data_uri(root / walk_video) if walk_video else None,
    walk_video_description=config.get("walk_video_description", ""),
  )
  _check_consistency(inputs)
  return inputs


def _check_consistency(inputs: ReportInputs) -> None:
  """Refuse to mix results of different policies or different simulation code."""
  final = inputs.final.evaluation
  code = final.simulation_sha256
  evaluations = [v.evaluation for v in inputs.versions] + [e for _, e in inputs.walk]
  hashes = {e.simulation_sha256 for e in (*evaluations, inputs.soft_contact)}
  hashes |= {
    d["code"]["simulation_sha256"]
    for d in (inputs.endurance, inputs.torque, inputs.hold, inputs.parity, inputs.feet, inputs.sensor_delay)
  }
  if not code or hashes != {code}:
    raise ValueError(f"Results come from different simulation code: {sorted(hashes)}")
  supplements = {
    (d["policy_file"], d["policy_sha256"])
    for d in (inputs.endurance, inputs.torque, inputs.parity, inputs.feet, inputs.sensor_delay)
  }
  supplements.add((inputs.soft_contact.policy_file, inputs.soft_contact.policy_sha256))
  if (
    supplements != {(final.policy_file, final.policy_sha256)}
    or inputs.cross_platform["policy_sha256"] != final.policy_sha256
  ):
    raise ValueError("Supplementary results do not belong to the delivered policy")
  walk_b = inputs.walk[1][1]
  if any(
    (d["policy_file"], d["policy_sha256"]) != (walk_b.policy_file, walk_b.policy_sha256)
    for d in (inputs.hold, inputs.hold_before, inputs.hold_after_sync)
  ):
    raise ValueError("Position feedback policy does not match walking policy B")
  old = [v.evaluation for v in inputs.history]
  if (
    len(old) != 3 or any(e.simulation_sha256 or not e.platform.startswith("Linux") for e in old)
    or old[-1].policy_sha256 != final.policy_sha256
    or inputs.scene_change["replay_code"] != code
    or inputs.before_after["replay_code"] != inputs.scene_change["reference_code"]
  ):
    raise ValueError("Historical and current protocols mixed or baseline policy changed")
  if final.total_episodes != 2800 or len(final.suite("robustness")) != 14:
    raise ValueError("Report requires a complete 2800-episode standing run")
