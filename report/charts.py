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
    parts.append(f'<text x="{sx(value):.1f}" y="{bottom + 18}" text-anchor="middle" class="tick">{escape(label)}</text>')
  parts.append(f'<line x1="{left}" x2="{right}" y1="{bottom}" y2="{bottom}" class="axis"/>')
  parts.append(f'<text x="{(left + right) / 2:.1f}" y="{height - 6}" text-anchor="middle" class="axis-label">{escape(x_label)}</text>')
  parts.append(f'<text x="{left - 8}" y="{top - 12}" text-anchor="end" class="axis-label">{escape(y_label)}</text>')
  return parts, sx, sy


def line_chart(
  series: list[dict], x_ticks: list[tuple[float, str]], y_ticks: list[tuple[float, str]],
  x_range: tuple[float, float], y_range: tuple[float, float], x_label: str, y_label: str,
  title: str, markers: bool = False, width: int = 720, height: int = 320,
) -> str:
  """series: [{"name", "slot" (1-based palette slot), "points": [(x, y, tooltip)]}]."""
  pad = {"l": 56, "r": 120, "t": 34, "b": 48}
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
    parts.append(f'<text x="{end_x + 10:.1f}" y="{end_y + 4 + s.get("label_dy", 0):.1f}" class="direct-label">{escape(s["name"])}</text>')
  return (
    f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" class="chart">'
    + "".join(parts) + "</svg>"
  )


def meter(fraction: float) -> str:
  """Inline horizontal bar for a table cell."""
  pct = max(0.0, min(1.0, fraction)) * 100
  return f'<span class="meter"><span class="meter-fill" style="width:{pct:.1f}%"></span></span>'
