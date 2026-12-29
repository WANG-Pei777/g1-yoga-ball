"""Data-driven HTML fragments of the report: tiles, tables and charts."""

from collections.abc import Sequence
from html import escape

from report import charts
from report.data import (
  CONDITION_TEXT,
  WALK_TEXT,
  Evaluation,
  Row,
  push_force,
  push_impulse,
)

PASS_THRESHOLD = 0.95
WEAK_THRESHOLD = 0.80


def pct(value: float) -> str:
  return f"{value * 100:.0f}%" if abs(value * 100 - round(value * 100)) < 0.05 else f"{value * 100:.1f}%"


def status_pill(rate: float) -> str:
  if rate >= PASS_THRESHOLD:
    return '<span class="pill good">Pass</span>'
  if rate >= WEAK_THRESHOLD:
    return '<span class="pill warn">Weak</span>'
  return '<span class="pill bad">Fail</span>'


def strongest_passed_push(evaluation: Evaluation) -> Row | None:
  passed = [r for r in evaluation.suite("push") if r.success_rate >= PASS_THRESHOLD]
  return max(passed, key=lambda r: push_force(r.label)) if passed else None


def weakest_condition(evaluation: Evaluation) -> Row:
  return min(evaluation.suite("robustness"), key=lambda r: (r.success_rate, r.mean_survival_time))


def tile(label: str, value: str, note: str) -> str:
  return (
    f'<div class="tile"><span class="label">{escape(label)}</span>'
    f'<span class="value">{escape(value)}</span><span class="note">{escape(note)}</span></div>'
  )


def summary_tiles(evaluation: Evaluation) -> str:
  nominal = evaluation.row("stand", "nominal")
  def pushed(label: str) -> str:
    row = evaluation.row("push", label)
    return tile(
      f"Horizontal push, {push_force(label):.0f} N",
      f"{row.successes}/{row.episodes}",
      f"Pushed for {evaluation.push_duration_s} s, still up at 15 s",
    )

  tiles = (
    tile(
      "Stood for the full minute",
      f"{nominal.successes}/{nominal.episodes}",
      f"Mean standing time {nominal.mean_survival_time:.1f} s, limit 60 s",
    ),
    tile(
      "Ball stayed within 1 m of the start",
      f"{evaluation.within_one_metre}/{nominal.episodes}",
      f"Mean maximum excursion {nominal.mean_max_ball_excursion:.2f} m",
    ),
    pushed("100N"),
    pushed("150N"),
  )
  return f'<div class="tiles">{"".join(tiles)}</div>'


def _condition_cell(label: str) -> str:
  title, detail = CONDITION_TEXT.get(label, (label, ""))
  return f'{escape(title)}<span class="sub">{escape(detail)}</span>'


def condition_table(rows: tuple[Row, ...]) -> str:
  body = []
  for r in rows:
    body.append(
      "<tr>"
      f"<td>{_condition_cell(r.label)}</td>"
      f'<td class="num">{charts.meter(r.success_rate)}{pct(r.success_rate)}</td>'
      f'<td class="num">{r.successes}/{r.episodes}</td>'
      f'<td class="num">{r.mean_survival_time:.1f} s</td>'
      f'<td class="num">{r.mean_ball_speed:.2f} m/s</td>'
      f"<td>{status_pill(r.success_rate)}</td>"
      "</tr>"
    )
  return (
    '<div class="table-wrap"><table><thead><tr>'
    '<th>Test condition</th><th class="num">Lasted 60 s</th><th class="num">Passed/total</th>'
    '<th class="num">Mean standing time</th><th class="num">Mean ball speed</th><th>Result</th>'
    f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
  )


def push_table(evaluation: Evaluation) -> str:
  body = []
  for r in sorted(evaluation.suite("push"), key=lambda r: push_force(r.label)):
    impulse = push_impulse(r.label, evaluation.push_duration_s)
    body.append(
      "<tr>"
      f'<td class="num">{push_force(r.label):.0f} N</td>'
      f'<td class="num">{impulse:.0f} N·s</td>'
      f'<td class="num">{charts.meter(r.success_rate)}{pct(r.success_rate)}</td>'
      f'<td class="num">{r.successes}/{r.episodes}</td>'
      f"<td>{status_pill(r.success_rate)}</td>"
      "</tr>"
    )
  return (
    '<div class="table-wrap"><table class="push"><thead><tr>'
    '<th class="num">Push</th><th class="num">Set impulse</th>'
    '<th class="num">Still up at 15 s</th><th class="num">Passed/total</th><th>Result</th>'
    f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
  )


def push_chart(versions: list[tuple[str, Evaluation]]) -> str:
  """Success rate against push impulse, one line per policy version (at most two)."""
  series = []
  for slot, (name, evaluation) in enumerate(versions[:2], start=1):
    rows = sorted(evaluation.suite("push"), key=lambda r: push_force(r.label))
    points = [
      (
        push_impulse(r.label, evaluation.push_duration_s),
        r.success_rate * 100,
        f"{name}, set to {push_force(r.label):.0f} N × {evaluation.push_duration_s} s, passed {r.successes}/{r.episodes}",
      )
      for r in rows
    ]
    # Both lines end at 0 %: keep the labels above the axis ticks.
    series.append({"name": name, "slot": slot, "points": points, "label_dy": -30 if slot == 1 else -12})
  max_impulse = max(p[0] for s in series for p in s["points"])
  x_ticks = [(float(v), f"{v}") for v in range(0, int(max_impulse) + 1, 20)]
  y_ticks = [(float(v), f"{v}%") for v in (0, 25, 50, 75, 100)]
  return charts.line_chart(
    series, x_ticks, y_ticks, (0.0, max_impulse), (0.0, 100.0),
    "Set impulse (N·s)", "Still on the ball after the push", "Share of trials that kept balance at each set impulse", markers=True,
    width=600, height=280,
  )


def training_chart(curves: list[tuple[str, dict]], control_dt: float = 0.02) -> str:
  series = []
  for slot, (name, curve) in enumerate(curves[:2], start=1):
    points = [(step, length * control_dt, "") for step, length in curve["curves"]["episode_length"]]
    series.append({"name": name, "slot": slot, "points": points, "label_dy": -8 if slot == 1 else 10})
  max_iter = max(p[0] for s in series for p in s["points"])
  x_ticks = [(float(v), f"{v}") for v in range(0, int(max_iter) + 1, 1000)]
  y_ticks = [(float(v), f"{v} s") for v in (0, 5, 10, 15, 20)]
  return charts.line_chart(
    series, x_ticks, y_ticks, (0.0, float(max_iter)), (0.0, 20.0),
    "Training iterations (each = 4096 robots × 24 steps)", "Mean standing time (capped at 20 s)", "Training curves",
  )


def walk_table(policies: list[tuple[str, Evaluation]]) -> str:
  """One row per commanded direction; per policy: speed achieved along the command, and success."""
  axis = {"forward": (0, 1), "backward": (0, -1), "left": (1, 1), "right": (1, -1)}
  reference = policies[0][1]
  body = []
  for row in reference.suite("walk"):
    index, sign = axis[row.label]
    cells = [f"<td>{WALK_TEXT[row.label]}</td>", f'<td class="num">{reference.walk_speed:.2f}</td>']
    for _, evaluation in policies:
      r = evaluation.row("walk", row.label)
      achieved = r.mean_heading_velocity_xy[index] * sign
      cells.append(f'<td class="num">{achieved:.2f}</td>')
      cells.append(f'<td class="num">{r.successes}/{r.episodes}</td>')
    body.append(f"<tr>{''.join(cells)}</tr>")
  columns = '<colgroup span="2"></colgroup>' * (1 + len(policies))
  groups = "".join(f'<th scope="colgroup" colspan="2">{escape(name)}</th>' for name, _ in policies)
  metrics = '<th class="num">Speed along command<br>m/s</th><th class="num">Stayed<br>on ball</th>' * len(policies)
  return (
    f'<div class="table-wrap"><table class="walk">{columns}<thead><tr>'
    '<th rowspan="2">Command direction</th><th rowspan="2" class="num">Commanded speed<br>m/s</th>'
    f'{groups}</tr><tr>{metrics}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
  )


def version_table(versions: list[tuple[str, str, Evaluation]]) -> str:
  """versions: (name, what changed, evaluation)."""

  def cell(evaluation: Evaluation, suite: str, label: str) -> str:
    try:
      r = evaluation.row(suite, label)
    except KeyError:
      return '<td class="num">Not tested</td>'
    return f'<td class="num">{pct(r.success_rate)}</td>'

  body = []
  for name, change, evaluation in versions:
    nominal = evaluation.row("stand", "nominal")
    body.append(
      "<tr>"
      f'<td>{escape(name)}<span class="sub">{escape(change)}</span></td>'
      + cell(evaluation, "stand", "nominal")
      + cell(evaluation, "robustness", "action_delay_20ms")
      + cell(evaluation, "robustness", "corner_feet")
      + cell(evaluation, "robustness", "menagerie_model")
      + cell(evaluation, "push", "100N")
      + cell(evaluation, "push", "150N")
      + f'<td class="num">{nominal.mean_ball_speed:.2f} m/s</td>'
      + f'<td class="num">{nominal.mean_max_ball_excursion:.1f} m</td>'
      + "</tr>"
    )
  return (
    '<div class="table-wrap"><table><thead><tr>'
    '<th>Policy version</th><th class="num">Standard</th><th class="num">20 ms<br>delay</th>'
    '<th class="num">Corner<br>contacts</th><th class="num">Other<br>model file</th><th class="num">20 N·s<br>push</th><th class="num">30 N·s<br>push</th>'
    '<th class="num">Mean<br>ball speed</th><th class="num">Mean maximum<br>excursion</th>'
    f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
  )


def table(head: tuple[str, ...], rows: list[tuple[str, ...]], text_columns: int = 1) -> str:
  """Plain table. The first ``text_columns`` columns are text, the others numbers. Cells are HTML."""

  def cls(index: int) -> str:
    return "" if index < text_columns else ' class="num"'

  head_html = "".join(f"<th{cls(i)}>{h}</th>" for i, h in enumerate(head))
  body = "".join(
    "<tr>" + "".join(f"<td{cls(i)}>{c}</td>" for i, c in enumerate(row)) + "</tr>" for row in rows
  )
  return (
    f'<div class="table-wrap"><table><thead><tr>{head_html}</tr></thead>'
    f"<tbody>{body}</tbody></table></div>"
  )


def join_and(items: Sequence[str]) -> str:
  """["a", "b", "c"] -> a, b and c"""
  *head, last = items
  return f"{', '.join(head)} and {last}" if head else last


def joint_text(name: str) -> str:
  """left_hip_pitch_joint -> left hip pitch"""
  return name.split("/")[-1].removesuffix("_joint").replace("_", " ")


def torque_table(torque: dict, count: int = 6) -> str:
  """The joints that came closest to the model's torque limit in the push test."""
  stand = {j["joint"]: j for j in torque["summary"]["stand"]["joints"]}
  push = sorted(torque["summary"]["push"]["joints"], key=lambda j: -j["utilization"])[:count]
  rows = [
    (
      joint_text(j["joint"]).capitalize(),
      f"{j['limit']:.0f}",
      f"{stand[j['joint']]['rms']:.1f}",
      f"{stand[j['joint']]['peak']:.1f} ({pct(stand[j['joint']]['utilization'])})",
      f"{j['peak']:.1f} ({pct(j['utilization'])})",
      f"{j['peak_speed']:.1f}",
    )
    for j in push
  ]
  return table(
    ("Joint", "Model limit<br>N·m", "Standing RMS<br>N·m", "Standing peak<br>N·m", "Push group peak<br>N·m", "Push group top speed<br>rad/s"),
    rows,
  )


def hold_excursion(data: dict, assisted: bool) -> float:
  """Mean over all nominal trials of the ball's largest distance from the start [m]."""
  trials = [
    e["max_ball_excursion"]
    for e in data["episodes"]
    if e["case"] == "nominal" and e["assisted"] == assisted
  ]
  return sum(trials) / len(trials)


def before_after_table(comparison: dict) -> str:
  """Old and new simulation code, same machine, same seeds. ``comparison``: sim2sim.compare."""
  groups = {(g["suite"], g["label"]): g for g in comparison["groups"]}
  shown = [("stand", "nominal"), ("robustness", "menagerie_model"), ("robustness", "combined_hard")]
  shown += sorted((k for k in groups if k[0] == "push"), key=lambda k: push_force(k[1]))
  rows = []
  for key in shown:
    g = groups[key]

    def count(side: str, g: dict = g) -> str:
      return f"{round(g['survived'][side] * g['n'])}/{g['n']}"

    def pair(field: str, digits: int, g: dict = g) -> str:
      return f"{g[field]['reference']:.{digits}f} → {g[field]['replay']:.{digits}f}"

    title = f"{push_force(key[1]):.0f} N push" if key[0] == "push" else CONDITION_TEXT[key[1]][0]
    rows.append((
      escape(title), count("reference"), count("replay"),
      pair("mean_ball_speed", 3), pair("max_ball_excursion", 2),
    ))
  return table(("Test", "Before", "After", "Mean ball speed, m/s", "Mean maximum excursion, m"), rows)
