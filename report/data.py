"""Loads evaluation JSON files and derives the numbers shown in the report."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

ROBOT_MASS_KG = 33.3  # Sum of the body masses in assets/scene_train/scene.xml.
WILSON_Z = 1.96  # 95 % confidence.

# Plain-language description of every validation condition.
CONDITION_TEXT = {
  "matched": ("对照组：尽量复刻训练环境", "5 ms 步长、内置位置伺服、与训练相同的求解器设置"),
  "nominal": ("标准验证台", "2 ms 步长、力矩级显式 PD 控制、MuJoCo 默认求解精度"),
  "raised_soles_15mm": ("脚底碰撞体上移 1.5 cm", "交付版训练时有一半机器人是这种设置（原因见「过程中发现的问题」第 3 条）"),
  "corner_feet": ("换一种脚底接触模型", "脚底由 7 条细胶囊换成 4 个角点（平板式接触）；所有版本训练时都没见过"),
  "elliptic_cone": ("换一种摩擦模型", "椭圆摩擦锥（训练用金字塔近似）"),
  "action_delay_10ms": ("指令延迟 10 ms", "模拟通信和电机响应延迟；在交付版训练范围 0–20 ms 之内"),
  "action_delay_20ms": ("指令延迟 20 ms", "交付版训练范围的上限；前两版训练时没有延迟"),
  "sensor_noise": ("传感器噪声", "陀螺仪、关节编码器加入与训练同幅度的噪声"),
  "ball_light_0.4x": ("球更轻：1.0 kg", "训练范围 1.2–5.0 kg 之外"),
  "ball_heavy_2.5x": ("球更重：6.25 kg", "训练范围之外"),
  "ball_low_rolling_resistance": ("球更容易滚", "滚动阻力降到训练下限的 40%"),
  "ball_soft_contact": ("球更软", "接触刚度降低（时间常数 0.02 s → 0.05 s）"),
  "slippery_feet_0.4": ("脚底更滑", "摩擦系数 0.4，低于训练下限 0.5"),
  "weak_motors_kp0.8": ("电机偏软 20%", "PD 增益整体乘 0.8，超出训练的 ±10%"),
  "combined_hard": ("多项叠加", "椭圆锥 + 10 ms 延迟 + 噪声 + 轻球 + 低滚阻 + 滑脚"),
  "menagerie_model": ("换一份机器人模型文件", "DeepMind Menagerie 版 G1：脚底碰撞体、关节惯量、关节摩擦都不同"),
}
WALK_TEXT = {"forward": "向前", "backward": "向后", "left": "向左", "right": "向右"}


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
class Evaluation:
  policy_file: str
  policy_sha256: str
  mujoco_version: str
  push_duration_s: float
  walk_speed: float
  rows: tuple[Row, ...]
  failure_reasons: dict[str, int]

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


def load_evaluation(path: Path) -> Evaluation:
  if not path.exists():
    raise FileNotFoundError(f"Evaluation file not found: {path}")
  raw = json.loads(path.read_text())
  successes: dict[tuple[str, str], int] = {}
  reasons: dict[str, int] = {}
  for ep in raw["episodes"]:
    key = (ep["suite"], ep["label"])
    successes[key] = successes.get(key, 0) + int(ep["survived"])
    if ep["failure_reason"]:
      reasons[ep["failure_reason"]] = reasons.get(ep["failure_reason"], 0) + 1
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
    push_duration_s=raw["push"]["duration_s"],
    walk_speed=raw["walk_speed"],
    rows=rows,
    failure_reasons=reasons,
  )


def push_force(label: str) -> float:
  return float(label.rstrip("N"))


def push_impulse(label: str, duration_s: float) -> float:
  """Impulse of a push in N·s."""
  return push_force(label) * duration_s
