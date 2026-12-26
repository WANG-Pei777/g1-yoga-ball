"""Render one uncut episode to an MP4 (headless, MUJOCO_GL=egl or osmesa).

Usage:
  python -m sim2sim.record --policy checkpoints/stand.onnx --out media/stand.mp4 \
      --duration 60 --push 20:150:0 --push 35:150:90
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim2sim import conditions
from sim2sim.policy import OnnxPolicy
from sim2sim.rollout import EpisodeConfig, Push, _command_at, run_episode
from sim2sim.scene import load_scene

FPS = 30
WIDTH, HEIGHT = 1280, 720
PUSH_DURATION = 0.2  # [s]
ARROW_LENGTH_PER_NEWTON = 0.006  # [m/N]
ARROW_WIDTH = 0.05
CAPTION_TOP = 14
CAPTION_LINE_HEIGHT = 34
PUSH_TEXT_RGB = (255, 120, 90)
ARROW_RGBA = np.array([1.0, 0.2, 0.1, 1.0], dtype=np.float32)
CAMERA_DISTANCE = 4.2
CAMERA_ELEVATION = -12.0
CAMERA_AZIMUTH = 135.0
CAMERA_SMOOTHING = 0.05


def _parse_push(text: str) -> Push:
  """'time:force_newton:direction_deg' -> Push."""
  time, force, angle_deg = (float(x) for x in text.split(":"))
  angle = np.radians(angle_deg)
  return Push(time, PUSH_DURATION, (force * np.cos(angle), force * np.sin(angle)))


def _parse_command_change(text: str) -> tuple[float, tuple[float, float, float]]:
  """'time:vx:vy:yaw_rate'."""
  time, vx, vy, wz = (float(x) for x in text.split(":"))
  return time, (vx, vy, wz)


def _add_arrow(scene: mujoco.MjvScene, origin: np.ndarray, force: np.ndarray) -> None:
  if scene.ngeom >= scene.maxgeom or not np.any(force):
    return
  geom = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(
    geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), ARROW_RGBA
  )
  tip = origin
  tail = origin - force * ARROW_LENGTH_PER_NEWTON
  mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, ARROW_WIDTH, tail, tip)
  scene.ngeom += 1


def _caption(frame: np.ndarray, lines: list[str], font: ImageFont.ImageFont) -> np.ndarray:
  image = Image.fromarray(frame).convert("RGBA")
  banner = Image.new("RGBA", image.size, (0, 0, 0, 0))
  draw = ImageDraw.Draw(banner)
  draw.rectangle((0, 0, image.width, CAPTION_TOP + CAPTION_LINE_HEIGHT * len(lines) + 8), fill=(0, 0, 0, 140))
  for i, line in enumerate(lines):
    color = PUSH_TEXT_RGB if line.startswith("PUSH") else (255, 255, 255)
    draw.text((24, CAPTION_TOP + CAPTION_LINE_HEIGHT * i), line, fill=color, font=font)
  return np.asarray(Image.alpha_composite(image, banner).convert("RGB"))


def _load_font() -> ImageFont.ImageFont:
  for path in (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
  ):
    if Path(path).exists():
      return ImageFont.truetype(path, 26)
  return ImageFont.load_default()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--policy", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--condition", default="nominal", choices=sorted(conditions.ALL))
  parser.add_argument("--duration", type=float, default=60.0)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--command", type=float, nargs=3, default=(0.0, 0.0, 0.0))
  parser.add_argument("--push", action="append", default=[], help="time:force_N:direction_deg")
  parser.add_argument(
    "--command-at", action="append", default=[], help="time:vx:vy:yaw_rate (switch command at time)"
  )
  parser.add_argument("--title", default="Unitree G1 on a yoga ball - native MuJoCo, uncut")
  args = parser.parse_args()

  cond = conditions.ALL[args.condition]
  policy = OnnxPolicy(args.policy)
  model, handles = load_scene(policy.spec.joint_names, cond)
  model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
  renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
  camera = mujoco.MjvCamera()
  camera.distance, camera.elevation, camera.azimuth = CAMERA_DISTANCE, CAMERA_ELEVATION, CAMERA_AZIMUTH
  font = _load_font()
  pushes = tuple(_parse_push(p) for p in args.push)
  episode = EpisodeConfig(
    duration=args.duration,
    seed=args.seed,
    command=tuple(args.command),
    pushes=pushes,
    command_schedule=tuple(_parse_command_change(c) for c in args.command_at),
  )

  args.out.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=7, macro_block_size=16)
  state = {"next_frame_time": 0.0, "lookat": None}

  def on_step(model: mujoco.MjModel, data: mujoco.MjData, time: float) -> None:
    if time < state["next_frame_time"]:
      return
    state["next_frame_time"] += 1.0 / FPS
    target = data.xpos[handles.ball_body] + np.array([0.0, 0.0, 0.6])
    state["lookat"] = (
      target.copy() if state["lookat"] is None
      else state["lookat"] + CAMERA_SMOOTHING * (target - state["lookat"])
    )
    camera.lookat[:] = state["lookat"]
    renderer.update_scene(data, camera)
    force = data.xfrc_applied[handles.torso_body, :3].copy()
    _add_arrow(renderer.scene, data.xpos[handles.torso_body], force)
    ball_xy = data.xpos[handles.ball_body, :2]
    lines = [
      args.title,
      f"t = {time:5.1f} s    ball position = ({ball_xy[0]:+.2f}, {ball_xy[1]:+.2f}) m",
    ]
    command = _command_at(episode, time)
    if np.any(command) or episode.command_schedule:
      lines.append(f"command: vx = {command[0]:+.1f} m/s, vy = {command[1]:+.1f} m/s, yaw = {command[2]:+.1f} rad/s")
    if np.any(force):
      lines.append(f"PUSH {np.linalg.norm(force):.0f} N for {PUSH_DURATION:.1f} s")
    writer.append_data(_caption(renderer.render(), lines, font))

  result = run_episode(model, handles, policy, cond, episode, frame_hook=on_step)
  writer.close()
  print(f"wrote {args.out}: survived={result.survived} time={result.survival_time:.1f}s "
        f"reason='{result.failure_reason}' ball_travel={result.ball_travel:.2f}m")


if __name__ == "__main__":
  main()
