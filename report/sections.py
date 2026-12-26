"""Data-driven HTML fragments of the report: tiles, tables and charts."""

from html import escape

from report import charts
from report.data import (
  CONDITION_TEXT,
  ROBOT_MASS_KG,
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
    return '<span class="pill good">通过</span>'
  if rate >= WEAK_THRESHOLD:
    return '<span class="pill warn">偏弱</span>'
  return '<span class="pill bad">未通过</span>'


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


def _weakness_tile(evaluation: Evaluation, weakest: Row, weakest_title: str) -> str:
  if weakest.success_rate < PASS_THRESHOLD:
    return tile("最薄弱的条件", pct(weakest.success_rate), f"{weakest_title}（{weakest.successes}/{weakest.episodes}）")
  nominal = evaluation.row("stand", "nominal")
  return tile(
    "主要不足：站不定",
    f"{nominal.mean_ball_speed:.2f} m/s",
    f"球带着机器人游走，60 秒内平均最远离开出发点 {nominal.mean_max_ball_excursion:.1f} 米",
  )


def summary_tiles(evaluation: Evaluation) -> str:
  nominal = evaluation.row("stand", "nominal")
  push = strongest_passed_push(evaluation)
  weakest = weakest_condition(evaluation)
  weakest_title = CONDITION_TEXT.get(weakest.label, (weakest.label, ""))[0]
  push_value, push_note = ("无", "所有推力档位成功率都低于 95%")
  if push is not None:
    impulse = push_impulse(push.label, evaluation.push_duration_s)
    push_value = f"{impulse:.0f} N·s"
    push_note = (
      f"{push_force(push.label):.0f} N 持续 {evaluation.push_duration_s} 秒，"
      f"{push.successes}/{push.episodes} 次不掉球"
    )
  tiles = (
    tile(
      "标准条件：站满 60 秒",
      pct(nominal.success_rate),
      f"{nominal.successes}/{nominal.episodes} 次；95% 置信下限 {pct(nominal.wilson_lower)}",
    ),
    tile("平均站立时长", f"{nominal.mean_survival_time:.1f} 秒", "每次测试上限 60 秒，到时即停"),
    tile("能扛住的推力", push_value, push_note),
    _weakness_tile(evaluation, weakest, weakest_title),
    tile("MuJoCo 测试总回合", f"{evaluation.total_episodes}", "全部由脚本自动运行，结果文件随代码提交"),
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
      f'<td class="num">{r.mean_survival_time:.1f} 秒</td>'
      f'<td class="num">{r.mean_ball_speed:.2f} m/s</td>'
      f"<td>{status_pill(r.success_rate)}</td>"
      "</tr>"
    )
  return (
    '<div class="table-wrap"><table><thead><tr>'
    '<th>测试条件</th><th class="num">站满 60 秒的比例</th><th class="num">成功/总数</th>'
    '<th class="num">平均站立时长</th><th class="num">球的平均移动速度</th><th>结论</th>'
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
      f'<td class="num">{impulse / ROBOT_MASS_KG:.2f} m/s</td>'
      f'<td class="num">{charts.meter(r.success_rate)}{pct(r.success_rate)}</td>'
      f'<td class="num">{r.successes}/{r.episodes}</td>'
      f"<td>{status_pill(r.success_rate)}</td>"
      "</tr>"
    )
  return (
    '<div class="table-wrap"><table><thead><tr>'
    '<th class="num">推力</th><th class="num">冲量</th><th class="num">相当于让机器人瞬间获得的速度</th>'
    '<th class="num">推后 10 秒仍在球上</th><th class="num">成功/总数</th><th>结论</th>'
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
        f"{name}：{push_force(r.label):.0f} N × {evaluation.push_duration_s} s，成功 {r.successes}/{r.episodes}",
      )
      for r in rows
    ]
    series.append({"name": name, "slot": slot, "points": points, "label_dy": -8 if slot == 1 else 10})
  max_impulse = max(p[0] for s in series for p in s["points"])
  x_ticks = [(float(v), f"{v}") for v in range(0, int(max_impulse) + 1, 20)]
  y_ticks = [(float(v), f"{v}%") for v in (0, 25, 50, 75, 100)]
  return charts.line_chart(
    series, x_ticks, y_ticks, (0.0, max_impulse), (0.0, 100.0),
    "推力冲量（N·s）", "推后仍在球上的比例", "推力越大，成功率越低", markers=True,
  )


def training_chart(curves: list[tuple[str, dict]], control_dt: float = 0.02) -> str:
  series = []
  for slot, (name, curve) in enumerate(curves[:2], start=1):
    points = [(step, length * control_dt, "") for step, length in curve["curves"]["episode_length"]]
    series.append({"name": name, "slot": slot, "points": points, "label_dy": -8 if slot == 1 else 10})
  max_iter = max(p[0] for s in series for p in s["points"])
  x_ticks = [(float(v), f"{v}") for v in range(0, int(max_iter) + 1, 1000)]
  y_ticks = [(float(v), f"{v} 秒") for v in (0, 5, 10, 15, 20)]
  return charts.line_chart(
    series, x_ticks, y_ticks, (0.0, float(max_iter)), (0.0, 20.0),
    "训练轮数（每轮 = 4096 个机器人各走 24 步）", "平均站立时长（上限 20 秒）", "训练曲线",
  )


def walk_table(policies: list[tuple[str, Evaluation]]) -> str:
  """One row per commanded direction; per policy: speed achieved along the command, and success."""
  axis = {"forward": (0, 1), "backward": (0, -1), "left": (1, 1), "right": (1, -1)}
  reference = policies[0][1]
  body = []
  for row in reference.suite("walk"):
    index, sign = axis[row.label]
    cells = [f"<td>{WALK_TEXT[row.label]}</td>", f'<td class="num">{reference.walk_speed:.2f} m/s</td>']
    for _, evaluation in policies:
      r = evaluation.row("walk", row.label)
      achieved = r.mean_heading_velocity_xy[index] * sign
      cells.append(f'<td class="num">{achieved:.2f} m/s</td>')
      cells.append(f'<td class="num">{pct(r.success_rate)}（{r.successes}/{r.episodes}）</td>')
    body.append(f"<tr>{''.join(cells)}</tr>")
  head = "".join(
    f'<th class="num">{escape(name)} 实际速度</th><th class="num">{escape(name)} 不掉球</th>'
    for name, _ in policies
  )
  return (
    '<div class="table-wrap"><table><thead><tr>'
    f'<th>指令方向</th><th class="num">指令速度</th>{head}'
    f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
  )


def version_table(versions: list[tuple[str, str, Evaluation]]) -> str:
  """versions: (name, what changed, evaluation)."""

  def cell(evaluation: Evaluation, suite: str, label: str) -> str:
    try:
      r = evaluation.row(suite, label)
    except KeyError:
      return '<td class="num">未测</td>'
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
      + "</tr>"
    )
  return (
    '<div class="table-wrap"><table><thead><tr>'
    '<th>策略版本</th><th class="num">标准条件</th><th class="num">延迟 20 ms</th>'
    '<th class="num">角点脚</th><th class="num">换模型文件</th><th class="num">推 20 N·s</th><th class="num">推 30 N·s</th>'
    '<th class="num">站立时球速</th>'
    f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
  )
