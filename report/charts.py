"""Small dependency-free SVG chart helpers for the report (colors come from CSS variables)."""

from html import escape

AXIS_FONT_SIZE = 12
LINE_WIDTH = 2
MARKER_RADIUS = 4.5


def _scale(value: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
  return out_lo + (value - lo) / (hi - lo) * (out_hi - out_lo)


def _axes(
  width: int, height: int, pad: dict, x_ticks: list[tuple[float, str]], y_ticks: list[tuple[float, str]],
  x_range: tuple[float, float], y_range: tuple[float, float], x_label: str, y_label: str,
) -> tuple[list[str], callable, callable]:
  left, right, top, bottom = pad["l"], width - pad["r"], pad["t"], height - pad["b"]

  def sx(v: float) -> float:
    return _scale(v, *x_range, left, right)

  def sy(v: float) -> float:
    return _scale(v, *y_range, bottom, top)

  parts = []
  for value, label in y_ticks:
    y = sy(value)
    parts.append(f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
    parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{escape(label)}</text>')
  for value, label in x_ticks:
    parts.append(f'<text x="{sx(value):.1f}" y="{bottom + 25}" text-anchor="middle" class="tick">{escape(label)}</text>')
  parts.append(f'<line x1="{left}" x2="{right}" y1="{bottom}" y2="{bottom}" class="axis"/>')
  parts.append(f'<text x="{(left + right) / 2:.1f}" y="{height - 6}" text-anchor="middle" class="axis-label">{escape(x_label)}</text>')
  parts.append(f'<text x="4" y="{top - 22}" text-anchor="start" class="axis-label">{escape(y_label)}</text>')
  return parts, sx, sy


def line_chart(
  series: list[dict], x_ticks: list[tuple[float, str]], y_ticks: list[tuple[float, str]],
  x_range: tuple[float, float], y_range: tuple[float, float], x_label: str, y_label: str,
  title: str, markers: bool = False, width: int = 720, height: int = 320,
) -> str:
  """series: [{"name", "slot" (1-based palette slot), "points": [(x, y, tooltip)]}]."""
  # Leave room for larger labels on narrow screens, including ticks below the zero markers.
  pad = {"l": 56, "r": 120, "t": 44, "b": 60}
  parts, sx, sy = _axes(width, height, pad, x_ticks, y_ticks, x_range, y_range, x_label, y_label)
  for s in series:
    coords = [(sx(x), sy(y)) for x, y, _ in s["points"]]
    path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords))
    cls = f"series-{s['slot']}"
    parts.append(f'<path d="{path}" class="line {cls}"/>')
    if markers:
      for (cx, cy), (_, _, tip) in zip(coords, s["points"], strict=True):
        parts.append(
          f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{MARKER_RADIUS}" class="marker {cls}">'
          f"<title>{escape(tip)}</title></circle>"
        )
    end_x, end_y = coords[-1]
    label_y = end_y + s.get("label_dy", 0)
    parts.append(f'<path d="M{end_x + 12:.1f},{label_y:.1f}h14" class="line {cls}"/>')
    parts.append(f'<text x="{end_x + 32:.1f}" y="{label_y + 4:.1f}" class="direct-label">{escape(s["name"])}</text>')
  return (
    f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" class="chart">'
    + "".join(parts) + "</svg>"
  )


def meter(fraction: float) -> str:
  """Inline horizontal bar for a table cell."""
  pct = max(0.0, min(1.0, fraction)) * 100
  return f'<span class="meter"><span class="meter-fill" style="width:{pct:.1f}%"></span></span>'


def excursion_plot(data: dict) -> str:
  """One dot per 60-second trial, grouped by command source."""
  from math import ceil

  nominal = [e for e in data["episodes"] if e["case"] == "nominal"]
  groups = [
    ("Zero command", [e for e in nominal if not e["assisted"]]),
    ("Fixed command", data["nominal_bias_only"]),
    ("Fixed + position", [e for e in nominal if e["assisted"]]),
  ]
  bound = max(2, ceil(max(e["max_ball_excursion"] for _, group in groups for e in group)))
  unit = 480 / bound
  parts = [
    '<svg class="chart" viewBox="0 0 720 202" role="img" aria-label="Distribution of maximum ball centre excursion under standard conditions">',
    '<text x="132" y="18" class="axis-label">Maximum excursion of the ball centre (m)</text>',
    '<text x="707" y="18" text-anchor="end" class="axis-label">Mean</text>',
    f'<rect x="132" y="30" width="{unit}" height="144" fill="var(--good)" opacity=".08"/>',
  ]
  for tick in range(bound + 1):
    x = 132 + unit * tick
    parts.append(f'<path d="M{x} 30v144" class="grid"/>')
    parts.append(f'<text x="{x}" y="191" text-anchor="middle" class="tick">{tick}</text>')
  for index, (label, eps) in enumerate(groups):
    y = 54 + 48 * index
    parts.append(f'<text x="12" y="{y+5}" class="direct-label">{label}</text>')
    color = "var(--series-1)" if index == 2 else "var(--ink-soft)"
    for i, ep in enumerate(sorted(eps, key=lambda e: e["seed"])):
      distance = ep["max_ball_excursion"]
      x = 132 + distance * unit
      cy = y + (i % 5 - 2) * 5
      parts.append(
        f'<circle cx="{x:.2f}" cy="{cy}" r="3.8" fill="{color}" opacity=".74">'
        f'<title>Seed {ep["seed"]}, {distance:.2f} m</title></circle>'
      )
    avg = sum(e["max_ball_excursion"] for e in eps) / len(eps)
    parts.append(f'<text x="707" y="{y+5}" text-anchor="end" class="direct-label">{avg:.2f} m</text>')
  return "".join(parts) + "</svg>"


def track_plot(episodes: list[dict], interval_s: float, size: int = 460) -> str:
  """Top view of the ball's path, one line per long episode, all shifted to a common start."""
  from math import ceil

  tracks = [
    [(x - e["ball_track"][0][0], y - e["ball_track"][0][1]) for x, y in e["ball_track"]]
    for e in episodes
  ]
  bound = max(2, ceil(max(max(abs(x), abs(y)) for t in tracks for x, y in t)))
  step = 1 if bound <= 5 else 2
  bound = ceil(bound / step) * step
  lo, hi = 44, size - 16

  def sx(v: float) -> float:
    return _scale(v, -bound, bound, lo, hi)

  def sy(v: float) -> float:
    return _scale(v, -bound, bound, hi - 24, lo - 24)

  parts = [
    f'<svg class="chart square" viewBox="0 0 {size} {size}" role="img" aria-label="Top view of the ball centre paths">'
  ]
  for tick in range(-bound, bound + 1, step):
    parts.append(f'<path d="M{sx(tick):.1f} {sy(-bound):.1f}V{sy(bound):.1f}M{sx(-bound):.1f} {sy(tick):.1f}H{sx(bound):.1f}" class="grid"/>')
    parts.append(f'<text x="{sx(tick):.1f}" y="{sy(-bound) + 17:.1f}" text-anchor="middle" class="tick">{tick}</text>')
    parts.append(f'<text x="{lo - 8}" y="{sy(tick) + 4:.1f}" text-anchor="end" class="tick">{tick}</text>')
  for episode, track in zip(episodes, tracks, strict=True):
    path = "".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(track))
    parts.append(
      f'<path d="{path}" class="track"><title>Seed {episode["seed"]}, one point every {interval_s:.0f} s</title></path>'
    )
  for track in tracks:
    parts.append(f'<circle cx="{sx(track[-1][0]):.1f}" cy="{sy(track[-1][1]):.1f}" r="3" class="track-end"/>')
  radius = sx(1.0) - sx(0.0)
  parts.append(f'<circle cx="{sx(0):.1f}" cy="{sy(0):.1f}" r="{radius:.1f}" class="limit"/>')
  parts.append(f'<text x="{(lo + hi) / 2:.1f}" y="{size - 4}" text-anchor="middle" class="axis-label">Position relative to the start (m)</text>')
  return "".join(parts) + "</svg>"
