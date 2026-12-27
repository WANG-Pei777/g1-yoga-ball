"""Render one uncut episode to an MP4 (headless, MUJOCO_GL=egl or osmesa).

Usage:
  python -m sim2sim.record --policy checkpoints/stand.onnx --out media/stand.mp4 \
      --duration 60 --push 20:150:0 --push 35:150:90
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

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
CAPTION_MARGIN = 24
TEXT_RGB = (255, 255, 255)
PUSH_TEXT_RGB = (255, 120, 90)
PUSH_DONE_DURATION = 1.0  # [s] the "push finished" note stays on screen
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


def _push_note(pushes: tuple[Push, ...], time: float, is_active: bool) -> str:
  """Text about the push at ``time``: while the force acts, and for one second after it."""
  for number, push in enumerate(pushes, start=1):
    count = f"PUSH {number}/{len(pushes)}"
    force = np.hypot(*push.force_xy)
    end = push.start_time + push.duration
    if is_active and push.start_time <= time <= end + 0.01:
      return f"{count}: {force:.0f} N for {push.duration:.1f} s"
    if not is_active and end - 0.01 <= time < end + PUSH_DONE_DURATION:
      return f"{count} finished"
  return ""


def _caption(
  frame: np.ndarray, lines: list[str], status: str, push_note: str, font: ImageFont.ImageFont
) -> np.ndarray:
  image = Image.fromarray(frame).convert("RGBA")
  banner = Image.new("RGBA", image.size, (0, 0, 0, 0))
  draw = ImageDraw.Draw(banner)
  bottom = CAPTION_TOP + CAPTION_LINE_HEIGHT * len(lines) + 8
  draw.rectangle((0, 0, image.width, bottom), fill=(0, 0, 0, 140))
  for i, line in enumerate(lines):
    draw.text((CAPTION_MARGIN, CAPTION_TOP + CAPTION_LINE_HEIGHT * i), line, fill=TEXT_RGB, font=font)
  # Right-aligned on the same two lines, so the banner never grows down over the robot.
  for i, (text, color) in enumerate(((status, TEXT_RGB), (push_note, PUSH_TEXT_RGB))):
    position = (image.width - CAPTION_MARGIN, CAPTION_TOP + CAPTION_LINE_HEIGHT * i)
    draw.text(position, text, fill=color, font=font, anchor="ra")
  return np.asarray(Image.alpha_composite(image, banner).convert("RGB"))


def _load_font() -> ImageFont.ImageFont:
  for path in (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
  ):
    if Path(path).exists():
      return ImageFont.truetype(path, 26)
  return ImageFont.load_default()


def _publish_recording(staged: Path, target: Path, result, duration: float, require_full: bool) -> None:
  """Only expose a closed, decodable clip. A hard link atomically refuses overwrites."""
  from imageio_ffmpeg import count_frames_and_secs

  if require_full and (not result.survived or abs(result.survival_time - duration) > 1e-6):
    raise RuntimeError(
      f"Incomplete episode: {result.survival_time:.3f}/{duration:.3f}s, {result.failure_reason}"
    )
  frames, _ = count_frames_and_secs(staged)
  # The first and last sampled frame may both be included.
  if frames <= 0 or abs(frames - result.survival_time * FPS) > 1.001:
    raise RuntimeError(f"Video length mismatch: {frames} frames for {result.survival_time:.3f}s")
  target.hardlink_to(staged)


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
  parser.add_argument("--position-hold", action="store_true", help="Use simulator pelvis pose with walk_v3b")
  parser.add_argument(
    "--require-full-duration", action="store_true",
    help="Fail and leave no output MP4 if the robot falls or the rollout is short",
  )
  args = parser.parse_args()
  if args.out.exists() or args.out.is_symlink():
    parser.error(f"Refusing to overwrite {args.out}")
  if not np.isfinite(args.duration) or args.duration <= 0:
    parser.error("--duration must be finite and positive")
  controller = None
  if args.position_hold:
    from sim2sim.position_hold import PositionHold

    if args.policy.name != "walk_v3b.onnx" or args.command_at or any(args.command):
      parser.error("--position-hold requires walk_v3b.onnx without manual commands")
    controller = PositionHold()

  cond = conditions.ALL[args.condition]
  policy = OnnxPolicy(args.policy)
  model, handles = load_scene(policy.spec.joint_names, cond)
  model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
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
    status = ""
    command = _command_at(episode, time)
    if controller is not None:
      status = f"sim pose feedback, {np.linalg.norm(ball_xy):.2f} m from start"
    elif np.any(command) or episode.command_schedule:
      status = f"command vx {command[0]:+.1f}, vy {command[1]:+.1f} m/s, yaw {command[2]:+.1f} rad/s"
    note = _push_note(pushes, time, bool(np.any(force)))
    writer.append_data(_caption(renderer.render(), lines, status, note, font))

  with TemporaryDirectory(dir=args.out.parent, prefix=".record-") as temp:
    staged = Path(temp) / "episode.mp4"
    with (
      mujoco.Renderer(model, HEIGHT, WIDTH) as renderer,
      imageio.get_writer(staged, fps=FPS, codec="libx264", quality=7, macro_block_size=16) as writer,
    ):
      result = run_episode(
        model, handles, policy, cond, episode, frame_hook=on_step, command_source=controller
      )
    _publish_recording(staged, args.out, result, args.duration, args.require_full_duration)
  print(f"wrote {args.out}: survived={result.survived} time={result.survival_time:.1f}s "
        f"reason='{result.failure_reason}' ball_travel={result.ball_travel:.2f}m")


if __name__ == "__main__":
  main()
