"""Loads everything the report needs: result files, videos and the report configuration."""

import base64
import json
from dataclasses import dataclass
from pathlib import Path

from report.data import Evaluation, load_evaluation
from report.paired import load_pair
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
  failure_episode: dict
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


def load_inputs(config_path: Path) -> ReportInputs:
  config = _load_json(config_path)
  root = config_path.parent.parent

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

  delivered = root / config["versions"][-1]["evaluation"]
  current = _load_json(delivered)
  paired = load_pair(root, delivered, root / config["paired_stand"])
  failure, = (
    ep for ep in current["episodes"]
    if (ep["suite"], ep["label"], ep["seed"]) == ("push", "150N", 0)
  )
  if failure["survived"] or failure["failure_reason"] != "fell_off_ball":
    raise ValueError("The recorded failure no longer matches the published push trial")
  quick = _load_json(root / config["quick"])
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
    walk=tuple((w["name"], load_evaluation(root / w["evaluation"])) for w in config.get("walk", [])),
    soft_contact=load_evaluation(root / config["soft_contact"]),
    endurance=_load_json(root / config["endurance"]),
    torque=_load_json(root / config["torque"]),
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
    failure_episode=failure,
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
    for d in (inputs.endurance, inputs.torque, inputs.hold, inputs.parity, inputs.feet)
  }
  if not code or hashes != {code}:
    raise ValueError(f"Results come from different simulation code: {sorted(hashes)}")
  delivered = {d["policy_sha256"] for d in (inputs.endurance, inputs.torque, inputs.parity, inputs.feet)}
  delivered |= {inputs.soft_contact.policy_sha256, inputs.cross_platform["policy_sha256"]}
  if delivered != {final.policy_sha256}:
    raise ValueError("Supplementary results do not belong to the delivered policy")
  walk_b = inputs.walk[1][1].policy_sha256
  if any(d["policy_sha256"] != walk_b for d in (
    inputs.hold, inputs.hold_before, inputs.hold_after_sync
  )):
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
  for _, walk in inputs.walk:
    if len(walk.suite("walk")) != 4 or any(r.episodes != 100 for r in walk.suite("walk")):
      raise ValueError("Report requires four directions at 100 trials each")
