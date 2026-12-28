"""Each report video has an offline cover from the matching recording."""

import base64
import re
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageStat

from report.build_report import build
from report.inputs import _poster_data_uri, load_inputs

ROOT = Path(__file__).resolve().parents[1]


def test_covers_embedded_next_to_the_matching_video(tmp_path):
  html = build(load_inputs(ROOT / "report/report_config.json"))
  videos = re.findall(r"<video\b[^>]*>", html)
  names = ("stand_v3b_demo_small", "stand_v3b_failure", "walk_v2_demo_small")
  subprocess.run(
    [sys.executable, str(ROOT / "scripts/extract_posters.py"), "--out", str(tmp_path)],
    check=True,
  )
  for name, video in zip(names, videos, strict=True):
    assert re.search(r'aria-label="[^"]+"', video)
    poster = re.search(r'poster="data:image/jpeg;base64,([^"]+)"', video)
    assert poster
    path = ROOT / f"media/{name}.jpg"
    assert base64.b64decode(poster[1], validate=True) == path.read_bytes()
    with Image.open(path) as cover, Image.open(tmp_path / path.name) as frame:
      assert cover.format == "JPEG" and cover.size == frame.size == (960, 540)
      # JPEG encoders on different platforms can round differently.
      assert max(ImageStat.Stat(ImageChops.difference(cover, frame)).mean) < 3


def test_invalid_cover_stops_the_build(tmp_path):
  (tmp_path / "bad.jpg").write_bytes(b"truncated")
  with pytest.raises(ValueError, match="Invalid JPEG poster"):
    _poster_data_uri(tmp_path / "bad.mp4")
