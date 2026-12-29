"""Report sections with the results: summary, demo, standing, drift, endurance, walking."""

from html import escape
from statistics import fmean

from report import charts, sections
from report.data import CONDITION_TEXT, Evaluation, push_impulse
from report.inputs import ReportInputs
from report.sections import pct

HOLD_CASES = {
  "nominal": "标准条件",
  "action_delay_20ms": "动作延迟 20 ms",
  "menagerie_model": "换 G1 模型",
  "combined_hard": "多项叠加",
  "five_pushes": "连续五推",
}
# Shown outside the collapsed table: the tests closest to what changes on a real robot.
REPRESENTATIVE = ("menagerie_model", "action_delay_20ms", "corner_feet", "combined_hard")


def _hold_rows(data: dict) -> dict:
  return {(r["case"], r["assisted"]): r for r in data["summary"]}


def _robustness_verdict(final: Evaluation) -> str:
  rows = final.suite("robustness")
  failed = [r for r in rows if r.success_rate < sections.PASS_THRESHOLD]
  if not failed:
    lowest = sections.weakest_condition(final)
    return f"{len(rows)} 项全部达到项目的 95% 门槛，最低的一项是 {lowest.successes}/{lowest.episodes}。"
  names = "、".join(f"「{CONDITION_TEXT[r.label][0]}」（{r.successes}/{r.episodes}）" for r in failed)
  return f"{len(rows)} 项里有 {len(rows) - len(failed)} 项的成功率在 95% 以上，没有达到的是{names}。"


def _push_sentence(final: Evaluation) -> str:
  push = sections.strongest_passed_push(final)
  if push is None:
    return "单次推力测试的各个档位成功率都低于 95%"
  impulse = push_impulse(push.label, final.push_duration_s)
  return f"躯干被推一下（冲量 {impulse:.0f} N·s）时，{push.episodes} 次里有 {push.successes} 次没有掉下来"


def _push_limit(final: Evaluation) -> str:
  weak = [r for r in final.suite("push") if r.success_rate < sections.PASS_THRESHOLD]
  if not weak:
    return ""
  limit = min(weak, key=lambda r: push_impulse(r.label, final.push_duration_s))
  impulse = push_impulse(limit.label, final.push_duration_s)
  return f"。加到 {impulse:.0f} N·s 时是 {limit.successes}/{limit.episodes}"


def header(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  near_start = (
    "没有一次能让球心全程留在起点 1 米内"
    if final.within_one_metre == 0
    else f"有 {final.within_one_metre} 次让球心全程留在起点 1 米内"
  )
  url = escape(inputs.repo_url)
  delay = inputs.sensor_delay["summary"]["both_delay_20ms"]
  return f"""
<header>
  <p class="meta">MuJoCo 与 Isaac Lab 仿真验证　{escape(inputs.author)}　<time>{escape(inputs.date)}</time></p>
  <h1>宇树 G1 瑜伽球平衡测试</h1>
  <p class="lead">每次开始时，G1 已经站在直径 90 厘米的球上。球可以自由滚动，G1 靠迈小步保持平衡。
  在原生 MuJoCo 的标准测试中，{nominal.successes}/{nominal.episodes} 次站满了一分钟。{near_start}。每次取球心离起点最远的距离，平均为 {nominal.mean_max_ball_excursion:.2f} 米。</p>
  <p><strong>目前只做了仿真，还没做真机测试。</strong>机器人不会自己上下球，也没有跌落保护。</p>
  {sections.summary_tiles(final)}
  <p>换到 <a href="#physx">Isaac Lab</a> 后，不推时 {inputs.physx["main"]["stand"]["survived"]}/100 次站满一分钟。用 150 牛的力推一次，站到第 15 秒的有 {inputs.physx["main"]["push_150N"]["survived"]} 次，原生 MuJoCo 有 {inputs.physx["native"]["push_150N"]["survived"]} 次。</p>
  <p class="callout warn"><strong>延迟会影响平衡。</strong>不加推力，只让传感器读数和关节目标各晚 20 毫秒，{delay["survived"]}/{delay["episodes"]} 次站满一分钟，平均站立 {delay["mean_survival_time"]:.2f} 秒。<a href="#delay">查看四组对照</a>。</p>
  <p class="callout">两套仿真用的都是 <strong>stand_v3b</strong>。训练时脚底四角的接触点没有生效。修正场景后，我们保留原来的网络权重，重新跑了测试。
  重新训练的 <a href="#comparison">v4</a> 也能站满一分钟，但在标准条件下球滚得更远。<br>
  <a href="{url}">GitHub 仓库</a>里有代码、模型、逐回合记录和复现步骤。</p>
  <nav aria-label="跳转到报告章节"><a href="#demo">一分钟视频</a><a href="#tests">站立与推力</a><a href="#failure">失稳回放</a><a href="#physx">Isaac Lab</a><a href="#drift">漂移</a><a href="#comparison">版本对照</a><a href="#limits">实机限制</a><a href="#repeat">如何复现</a></nav>
</header>"""


def demo(inputs: ReportInputs) -> str:
  return f"""
<section>
  <h2 id="demo">一分钟演示</h2>
  <p>这段录像由 MuJoCo 直接录制，连续 60 秒，原速播放，未经剪辑。左上角是时间和球心坐标，红箭头标出推力方向。</p>
  <figure>
    <video aria-label="G1 球上站立一分钟与五次推力演示" controls muted playsinline preload="metadata"
      poster="{inputs.video_poster}" src="{inputs.video_data_uri}"></video>
    <figcaption>{escape(inputs.video_description)}</figcaption>
  </figure>
</section>"""


def capabilities(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  robustness = final.suite("robustness")
  passed = sum(r.success_rate >= sections.PASS_THRESHOLD for r in robustness)
  long = inputs.endurance["summary"]
  delay = inputs.sensor_delay["summary"]["both_delay_20ms"]
  rows = [
    ("站满一分钟", "能", f"{nominal.successes}/{nominal.episodes} 次站满 60 秒"),
    ("站满十分钟", "能" if long["survived"] == long["episodes"] else "部分",
     f"{long['survived']}/{long['episodes']} 次站满 {long['duration_cap'] / 60:.0f} 分钟"),
    ("改变模型参数或脚底形状", "能" if passed == len(robustness) else "多数能",
     f"{len(robustness)} 项改变条件的测试中，{passed} 项成功率不低于 95%"),
    ("合计延迟 40 毫秒", "不能" if not delay["survived"] else "见对照",
     f'读数和目标各晚 20 毫秒，超出训练范围，{delay["survived"]}/{delay["episodes"]} 次站满一分钟'),
    ("受推后保持平衡", "有限",
     _push_sentence(final) + _push_limit(final)),
    ("留在原地", "不能", f"{final.within_one_metre}/{nominal.episodes} 次全程留在起点 1 米内"),
    ("按指令走", "初步", "另外训练的行走策略能接收速度指令，实测速度和目标有偏差"),
    ("自己上球、下球", "没有做", "每次测试都从站在球顶开始"),
    ("真机", "没有测", "上真机前要做的工作见后文"),
  ]
  return f"""
<section>
  <h2>MuJoCo 测试结果</h2>
  {sections.table(("能力", "现状", "依据"), rows, text_columns=3)}
  <p>在 Linux 上，关闭神经网络，让关节一直保持默认站姿，{inputs.hardware["wins"]["stand_no_policy"]}/100 次站满一分钟，平均只站了 {inputs.hardware["no_policy_time"]:.2f} 秒。用交付策略从同一批起始状态出发，{inputs.hardware["wins"]["stand"]}/100 次站满。</p>
  <p>这里把单项成功率达到 95% 记为通过。这个标准只用于本次仿真。</p>
</section>"""


def _credibility(final: Evaluation) -> str:
  c = final.credibility
  other = (
    "没有一次用脚以外的部位碰过球或地面"
    if c.episodes_with_other_contact == 0
    else f"有 {c.episodes_with_other_contact} 次曾用脚以外的部位碰到球或地面，仍按原标准计为成功"
  )
  numerical = (
    "MuJoCo 没有报告任何数值警告或自动重置"
    if c.numerical_events == 0
    else f"MuJoCo 共报告 {c.numerical_events} 次数值异常"
  )
  return f"""
  <p>在主评测中，共有 {c.successes:,} 个回合达到各自的时间上限。我们逐个物理步检查了这些回合的接触记录。{other}。
  双脚同时离开球面最长 {c.longest_airborne_s * 1000:.0f} 毫秒，包含开局时从球面上方落下的时间。按回合统计，至少一只脚与球面接触的时间占比最低为 {pct(c.min_foot_contact_fraction)}。接触记录不能说明脚承受了多大的力。
  骨盆偏离球心正上方最多 {c.max_pelvis_offset * 100:.0f} 厘米，每 20 毫秒采样的最大身体倾角为 {c.max_tilt_deg:.0f}°。{numerical}。</p>"""


def _delay_comparison(inputs: ReportInputs) -> str:
  data = inputs.sensor_delay
  linux = inputs.linux["delay"]

  def wins(force, action_ms, sensor_ms=0):
    return linux["stand_v3b.onnx", force, action_ms, sensor_ms]

  def split_counts(total):
    counts = [wins(0, a, total - a) for a in (total, 0, total // 2)]
    if len(set(counts)) == 1 and counts[0]:
      return f"三组各有 {counts[0]} 次站满一分钟"
    if not any(counts):
      return "三组都没有一次站满一分钟"
    return "三组分别有 " + "、".join(map(str, counts)) + " 次站满一分钟"

  rows = []
  for name, title in (
    ("nominal", "无额外延迟"),
    ("action_delay_20ms", "关节目标晚 20 毫秒"),
    ("sensor_delay_20ms", "传感器读数晚 20 毫秒"),
    ("both_delay_20ms", "两处各晚 20 毫秒"),
  ):
    r = data["summary"][name]
    rows.append((title, f'{r["survived"]}/{r["episodes"]}', f'{r["mean_survival_time"]:.2f} 秒'))
  return f"""
  <h3 id="delay">传感器和关节指令的延迟</h3>
  <p>策略每 20 毫秒更新一次。我们分别让传感器读数和关节目标晚一个周期，再把两种延迟叠加。四组使用同样的 {len(data["seeds"])} 个初始状态，无推力，每次最多 60 秒。</p>
  {sections.table(("延迟加在哪里", "站满一分钟", "平均站立时长"), rows)}
  <p>上表来自 Mac。训练时只让关节目标随机延迟 0–20 毫秒，没有给传感器读数另加延迟。最后一组合计 40 毫秒，是训练上限的两倍。测试时延迟固定，关节控制器仍每 2 毫秒读取当前角度和速度。</p>
  <p><strong>延迟也会影响受推后的恢复。</strong>在 Linux 上另测了几组，每组 100 次。关节目标晚 20 毫秒时，无推力仍有 {wins(0, 20)} 次站满一分钟。用 100 牛的力推 0.2 秒，站到第 15 秒的次数从 {wins(100, 0)} 次降到 {wins(100, 20)} 次，低于本项目的 {sections.PASS_THRESHOLD:.0%} 通过线。用 150 牛推，站住的次数从 {wins(150, 0)} 次降到 {wins(150, 20)} 次。</p>
  <p>不推时，我们把延迟全部加在关节目标上、全部加在传感器读数上，或两处各加一半。合计晚 32 毫秒时，{split_counts(32)}。晚 36 毫秒时，{split_counts(36)}。增至 40 毫秒后，{split_counts(40)}。36 毫秒附近容易失稳，换电脑后同一回合的成败也可能改变。真机还可能遇到信号抖动和丢包，不能用这些结果设定安全上限。</p>"""


def _push_duration_note(inputs: ReportInputs) -> str:
  duration = inputs.final.evaluation.push_duration_s
  full = round(duration / inputs.push_dt)
  early = [(steps, n) for steps, n in inputs.push_steps.items() if steps < full]
  if not early:
    return ""
  durations = "，".join(
    f"{n} 次施力 {steps * inputs.push_dt * 1000:.0f} 毫秒" for steps, n in early
  )
  return (
    f"<p>按每个回合的结束时间和物理步长复算，{sum(inputs.push_steps.values())} 次单推中有"
    f" {sum(n for _, n in early)} 次没有推满 {duration} 秒。其中 {durations}。这些回合都计为失败。</p>"
  )


def standing(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  robustness = final.suite("robustness")
  weaker = final.row("robustness", "weak_motors_kp0.8")
  shown = tuple(final.row("robustness", label) for label in REPRESENTATIVE)
  floor = final.row("robustness", "ball_soft_contact")
  soft = inputs.soft_contact.suite("supplementary")
  diag = final.suite("diagnostic")
  counts = {
    s: sum(x.episodes for x in final.suite(s))
    for s in ("stand", "robustness", "diagnostic", "push")
  }
  push_rows = final.suite("push")
  return f"""
<section>
  <h2 id="tests">MuJoCo 站立和受推测试</h2>
  <p>机器人从球顶附近起步，前后、左右各随机偏移最多 4 厘米，朝向随机，关节角度也略有变化。骨盆离球顶不足 45 厘米，或者身体倾斜超过 60°，就算失败。</p>
  <p>程序每 20 毫秒检查一次，使用上一个物理步的姿态，标准条件下相差 2 毫秒。脚部接触等异常单独记录，不参与判定。</p>
  <p>主评测共 {final.total_episodes:,} 次，包括标准和对照 {counts["stand"]} 次、稳健性 {counts["robustness"]:,} 次、{len(diag)} 项模型参数诊断 {counts["diagnostic"]} 次、单推 {counts["push"]} 次。各组条件和时限有差别，也会重复使用相同的起始状态，因此分组报告成功率。</p>
  <h3>能站多久</h3>
  <p>每次最长 60 秒，站满即停。标准测试 {nominal.episodes} 次，平均站立 {nominal.mean_survival_time:.1f} 秒，最短 {nominal.min_survival_time:.1f} 秒。
  即使这批样本全部站满，也不能保证下一次一定成功。按同样条件估算，成功率的 95% 置信区间下限为 {pct(nominal.wilson_lower)}。</p>
  {sections.condition_table(final.suite("stand"))}
  {_credibility(final)}
  <h3>条件变化后还能站住吗</h3>
  <p>我们改变了 {len(robustness)} 种条件，每种测 {robustness[0].episodes} 次，每次最多 60 秒。{_robustness_verdict(final)}</p>
  <p><strong>这里只看能否站满一分钟。</strong>例如把关节控制的刚度和阻尼都调低 20%，{weaker.episodes} 次中有 {weaker.successes} 次站满，球心离起点的最远距离却平均达到 {weaker.mean_max_ball_excursion:.2f} 米。</p>
  {sections.condition_table(shown)}
  <details><summary>查看全部 {len(robustness)} 项条件和参数</summary>
  {sections.condition_table(robustness)}
  </details>
  <p class="callout warn"><strong>脚底接触会影响漂移。</strong>只调软球与地面的接触，{floor.successes}/{floor.episodes} 次站满，球心平均最远偏移 {floor.mean_max_ball_excursion:.2f} 米。
  保持这个设置，再调软脚与球的接触，补测 {soft[0].successes}/{soft[0].episodes} 次站满，平均最远偏移增至 {soft[0].mean_max_ball_excursion:.2f} 米。两组用相同的初始种子，球本身仍不会变形。</p>
  <details><summary>软接触补测参数</summary>{sections.condition_table(soft)}</details>
  {_delay_comparison(inputs)}
  <h3>不同推力下的成功率</h3>
  <p>机器人站 5 秒后，从随机方向水平推一下躯干。每个力度测 {push_rows[0].episodes} 次，每回合最多 {push_rows[0].duration_cap:.0f} 秒。开头录像的连续五推不计入统计。</p>
  <p>图表按设定冲量分组。例如用 100 N 的力推 {final.push_duration_s} 秒，设定冲量就是 {100 * final.push_duration_s:.0f} N·s。程序一旦判定失败，仿真和施力同时停止。如果还没推满 {final.push_duration_s} 秒，实际冲量就会更小。</p>
  <figure>{sections.push_chart([(inputs.final.name, final)])}
  <figcaption>横轴是设定冲量，纵轴是站到第 {push_rows[0].duration_cap:.0f} 秒的比例。各档成功次数见下表。</figcaption></figure>
  {sections.push_table(final)}
  {_push_duration_note(inputs)}
  <h3 id="failure">150 牛推力下的失稳录像</h3>
  <figure class="failure">
    <video aria-label="150 牛单推失稳回放" controls muted playsinline preload="metadata"
      poster="{inputs.failure_video_poster}" src="{inputs.failure_video_data_uri}"></video>
    <figcaption>第 5 秒，躯干受到 150 牛的水平推力，持续 {final.push_duration_s} 秒。
    第 {inputs.failure_episode["survival_time"]:.2f} 秒，骨盆离球顶不足 45 厘米，仿真随即停止。画面到判定失败为止，没有继续模拟落地过程。<br>
    这是主评测中该档第一回合（种子 {inputs.failure_episode["seed"]}）的原速重放，使用相同参数重新渲染，未重复计数。</figcaption>
  </figure>
</section>"""


def drift(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  rows = []
  for r in final.suite("stand"):
    rows.append((
      CONDITION_TEXT[r.label][0], f"{r.mean_ball_speed:.3f} m/s", f"{r.mean_max_ball_excursion:.2f} 米",
    ))
  long = inputs.endurance["summary"]
  return f"""
<section>
  <h2 id="drift">MuJoCo 里球滚了多远</h2>
  <p>速度指令始终是零，但标准组有 {inputs.paired[0]["v3b"]["forward_count"]}/{nominal.episodes} 次，机器人沿自身朝向的平均速度为正。把每一步骨盆的移动按当时的朝向换算，平均每秒向前 {inputs.paired[0]["v3b"]["mean_forward"]:.3f} 米。策略不知道自己离起点多远。为什么它偏向前走，还没有查清。</p>
  {sections.table(("同一份策略", "平均球速", "60 秒内平均最远偏移"), rows)}
  <p>两组都在原生 MuJoCo 上运行。对照组沿用训练时的步长、关节控制和求解参数。多项设置同时改变，无法把差别归到其中某一项。</p>
  <p>从上往下看，球心的轨迹大致呈环形。十分钟里，球心平均走了 {fmean(e["ball_travel"] for e in inputs.endurance["episodes"]):.0f} 米，但离起点最远的距离平均只有 {long["mean_max_excursion"]:.2f} 米。</p>
  <figure>{charts.track_plot(inputs.endurance["episodes"], inputs.endurance["track_interval_s"])}
  <figcaption>交付策略 {long["episodes"]} 次 {long["duration_cap"] / 60:.0f} 分钟测试的球心轨迹俯视图，起点对齐到中心，圆点是结束位置，绿圈是 1 米范围。
  最远的一次离起点 {long["max_excursion"]:.2f} 米。</figcaption></figure>
  <p>这里的最大值只覆盖已测样本，不能用来确定真机的安全场地半径。加上定位能改善多少，见<a href="#position-hold">定位辅助实验</a>。</p>
</section>"""


def paired_comparison(inputs: ReportInputs) -> str:
  nominal, corners, light, heavy = inputs.paired
  delay = inputs.linux["delay"]
  total = sum(r["n"] for r in inputs.paired)
  policies = ("v3b", "v4")

  def count(title: str, case: dict, field: str = "survived") -> tuple[str, ...]:
    return (title, *(f'{case[p][field]}/{case["n"]}' for p in policies))

  def distance(title: str, case: dict, digits: int) -> tuple[str, ...]:
    return (title, *(f'{case[p]["mean_excursion"]:.{digits}f} 米' for p in policies))

  rows = [
    count("标准脚底，站满 60 秒", nominal),
    distance("标准脚底，平均最远偏移", nominal, 2),
    count("标准脚底，全程在 1 米内", nominal, "within"),
    count("四角着地，站满 60 秒", corners),
    distance("四角着地，平均最远偏移", corners, 3),
    count("四角着地，全程在 1 米内", corners, "within"),
    count("100 牛单推，站满 15 秒", light),
    count("150 牛单推，站满 15 秒", heavy),
  ]
  return f"""
<section>
  <h2 id="comparison">v3b 和 v4 的差别</h2>
  <p>修正脚底接触代码后，重新训练得到 v4。两版在标准脚底下都站住了，但 v4 平均最远偏移
  {nominal["v4"]["mean_excursion"]:.2f} 米，v3b 为 {nominal["v3b"]["mean_excursion"]:.2f} 米。按机器人自身朝向计算，每回合前向平均速度的中位数从 v3b 的 {nominal["v3b"]["median_forward"]:.2f} m/s 增至 v4 的 {nominal["v4"]["median_forward"]:.2f} m/s。考虑到场地需求，本次保留 v3b。</p>
  <p>换成每只脚四个角点接触球面后，{corners["n"]} 对回合中，有 {corners["v4_only_within"]} 对只有 v4 全程留在起点 1 米内，有 {corners["v3b_only_within"]} 对只有 v3b 做到。还需要重复训练才能判断这个差别是否稳定。两档推力测试都用标准脚底，每次推 0.2 秒。</p>
  {sections.table(("测试项目", "v3b（交付版）", "v4（对照版）"), rows)}
  <p>共 {total} 对回合。两版使用同一台电脑、同一套验证程序和相同的随机种子，逐对比较。
  v3b 的回合来自前面的主评测，v4 在本机选取这四组条件做对照。表中「全程在 1 米内」还要求站满 60 秒。</p>
  <p>150 牛单推时，有 {heavy["v3b_only"]} 对只有 v3b 站住，有 {heavy["v4_only"]} 对只有 v4 站住。
  单看成功次数，无法断定哪版抗推更好。</p>
  <p>在 Linux 上另做的延迟测试中，v4 表现更好。不施加推力，让传感器读数和关节目标各晚 20 毫秒，v4 有 {delay["stand_v4.onnx", 0, 20, 20]}/100 次站满一分钟，v3b 是 {delay["stand_v3b.onnx", 0, 20, 20]}/100。两版都低于通过线。每版只比较了一份训练结果，无法把差异单独归因于脚底修正。</p>
</section>"""


def _torque_sentence(group: dict, what: str) -> str:
  saturated = (
    "没有一次达到上限"
    if group["episodes_with_saturation"] == 0
    else f"有 {group['episodes_with_saturation']} 次达到上限并被截断"
  )
  return (
    f"{what} {group['episodes']} 次，单个关节最高用到模型上限的 {pct(group['worst_utilization'])}"
    f"（{sections.joint_text(group['worst_joint'])}，种子 {group['worst_seed']}），{saturated}。"
  )


def endurance_and_torque(inputs: ReportInputs) -> str:
  long, torque = inputs.endurance["summary"], inputs.torque["summary"]
  near = max(j["max_near_limit_s"] for j in torque["push"]["joints"])
  threshold = inputs.torque["near_limit_threshold"]
  pushed = [e for e in inputs.torque["episodes"] if e["group"] == "push"]
  names = inputs.torque["joint_names"]
  knees = [names.index(f"{side}_knee_joint") for side in ("left", "right")]
  ankle = names.index("right_ankle_pitch_joint")
  peak = max(e["peak_torque"][knees[1]] for e in pushed)
  exceed = sum(max(e["peak_torque"][i] for i in knees) > 90 for e in pushed)
  return f"""
<section>
  <h2>长时间站立和关节力矩</h2>
  <p>把时间上限从 60 秒延长到 {long["duration_cap"] / 60:.0f} 分钟，测 {long["episodes"]} 次，{long["survived"]} 次站满，平均 {long["mean_survival_time"]:.0f} 秒，最短 {long["min_survival_time"]:.0f} 秒。
  这组测试只用标准条件，没有推力，也没有模拟电机发热。</p>
  <p>关节力矩每 2 毫秒记录一次。{_torque_sentence(torque["stand"], "静站 60 秒")}{_torque_sentence(torque["push"], "推 20 N·s")}
  受推组中，单个关节达到或超过模型上限 {threshold:.0%} 的时间，单回合累计最多 {near * 1000:.0f} 毫秒。</p>
  <p><strong>仿真中的力矩上限高于厂商公布的膝关节最大力矩。</strong>在 {inputs.torque["push"]["force_n"]:.0f} 牛推力组，右膝峰值为 {peak:.1f} N·m，约为<a href="https://www.unitree.com/g1/">宇树公布的 G1 EDU 膝关节最大力矩</a>（120 N·m）的 {peak / 120:.0%}。本策略控制 29 个关节，需核实具体机型的关节配置和实际出力。</p>
  <details class="torque"><summary>查看关节峰值和模型上限</summary>
  {sections.torque_table(inputs.torque)}
  <p>表中列出受推组最接近上限的六个关节。力矩和转速在整个回合内分别取峰值，可能发生在不同时间，甚至来自不同回合。</p>
  <p>基础版 G1 有 23 个自由度，不能直接运行这份 29 关节策略。仅作数值对照，{len(pushed)} 次中有 {exceed} 次至少一侧膝关节超过基础版标称的 90 N·m。</p>
  <p>本项目模型的膝关节限值为 {pushed[0]["torque_limit"][knees[1]]:.0f} N·m，踝关节俯仰限值为 {pushed[0]["torque_limit"][ankle]:.0f} N·m。宇树公开的<a href="https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_rev_1_0.urdf">29 关节模型文件</a>分别写作 139 和 35 N·m。真机出力还受转速、温度和持续时间影响。</p>
  </details>
</section>"""


def _walking(inputs: ReportInputs) -> str:
  reference = inputs.walk[0][1]
  backward = reference.row("walk", "backward").mean_heading_velocity_xy
  left_b = inputs.walk[1][1].row("walk", "left").mean_heading_velocity_xy
  return f"""
  <h3>按速度指令行走</h3>
  <p>另测两份能接收速度指令的策略，行走 A（walk_v2）和行走 B（walk_v3b）。前、后、左、右各测 {reference.suite("walk")[0].episodes} 次，每次 30 秒。
  速度指令为 {reference.walk_speed} m/s。</p>
  <p>前后左右随机器人转身而改变。我们按每一时刻的机身朝向计算骨盆速度，只列出沿指令方向的平均分量，负值代表反向移动。机器人可能一边前进一边转弯，最后又回到起点附近。</p>
  {sections.walk_table(list(inputs.walk))}
  <p>例如让行走 A 向后移动时，速度的向后分量平均为 {-backward[0]:.2f} m/s，向左分量为 {backward[1]:.2f} m/s。
  行走 B 收到向左指令时，向左分量为 {left_b[1]:.2f} m/s，向前分量为 {left_b[0]:.2f} m/s。两份策略均未作为主交付。这组测试没有叠加推力。</p>
  <details><summary>观看行走 A 的四向指令演示</summary>
  <figure>
    <video aria-label="行走 A 四向速度指令演示" controls muted playsinline preload="metadata"
      poster="{inputs.walk_video_poster}" src="{inputs.walk_video_data_uri}"></video>
    <figcaption>{escape(inputs.walk_video_description)}</figcaption>
  </figure>
  </details>"""


def _position_hold(inputs: ReportInputs) -> str:
  data = inputs.hold
  pairs = _hold_rows(data)
  bias = data["nominal_bias_only"]
  bias_mean = fmean(e["max_ball_excursion"] for e in bias)
  bias_near = sum(e["survived"] and e["max_ball_excursion"] <= 1 for e in bias)
  base, aided = pairs["nominal", False], pairs["nominal", True]
  second, pushes = pairs["menagerie_model", True], pairs["five_pushes", True]
  rows = []
  for case, title in HOLD_CASES.items():
    cells = [title]
    for assisted in (False, True):
      r = pairs[case, assisted]
      cells += [f"{r['survived']}/{r['n']}", f"{r['within_1m']}/{r['n']}"]
    rows.append(tuple(cells))
  return f"""
  <h3 id="position-hold">加入定位后的表现</h3>
  <p class="callout">这次用行走 B 做实验，保留原来的网络权重。控制程序在固定速度指令的基础上，按照仿真器给出的骨盆位置和朝向调整速度，让机器人往起点走。结果单列。</p>
  <p>标准条件下，零指令组平均最远偏移 {sections.hold_excursion(data, False):.2f} 米，只有固定指令时为 {bias_mean:.2f} 米，加上理想定位后为 {sections.hold_excursion(data, True):.2f} 米。三组全程留在 1 米内的次数分别为 {base["within_1m"]}/{base["n"]}、{bias_near}/{len(bias)} 和 {aided["within_1m"]}/{aided["n"]}。</p>
  <p><strong>换另一份 G1 模型</strong>后，只有 {second["within_1m"]}/{second["n"]} 次站满并留在 1 米内。连续五次受推后为 {pushes["within_1m"]}/{pushes["n"]}。</p>
  <figure>{charts.excursion_plot(data)}
  <figcaption>每点是一个 60 秒回合，浅色区为起点 1 米内。三组使用相同的 {base["n"]} 个初始状态。中间一组只给固定的反向指令，不看位置。</figcaption></figure>
  {sections.table(("测试", "零指令站满", "零指令 1 米内", "定位辅助站满", "定位辅助 1 米内"), rows)}
  <p>「1 米内」要求全程没有摔倒。这里用的是仿真器给出的理想定位，没有噪声、丢失和延迟，真实定位下的效果还没有测过。控制参数是在修正观测错误之前用另外 8 个种子选定的，这次没有重新调整。</p>"""


def walking_and_position_hold(inputs: ReportInputs) -> str:
  return f"""
<section>
  <h2>行走和定位辅助</h2>
  {_walking(inputs)}
  {_position_hold(inputs)}
</section>"""


def engine_comparison(inputs: ReportInputs) -> str:
  groups = inputs.physx
  main, native = groups["main"], groups["native"]
  keys = ("stand", "push_50N", "push_100N", "push_150N")
  rows = [
    (label, f'{native[key]["survived"]}/100', f'{main[key]["survived"]}/100')
    for key, label in zip(keys, ("不推，60 秒", "推 50 牛", "推 100 牛", "推 150 牛"), strict=True)
  ]
  both = 100 - len(set(native["push_150N"]["failed"]) | set(main["push_150N"]["failed"]))
  corners = groups["corners"]["stand"]
  variants = [
    ("标准脚底，2 毫秒", "main"),
    ("脚底四角着地", "corners"),
    ("5 毫秒，内置位置驱动", "matched_5ms"),
    ("求解迭代次数加倍", "solver_32_8"),
    ("步长缩短到 1 毫秒", "dt_1ms"),
  ]
  extra = [
    (label, f'{groups[key]["stand"]["survived"]}/100', f'{groups[key]["push_100N"]["survived"]}/100')
    for label, key in variants
  ]
  return f"""
<section>
  <h2 id="physx">同一份策略在 Isaac Lab 里的表现</h2>
  <p>我们把同一份站立策略交给另一套物理引擎 PhysX，没有重新训练。每组测 100 次，起始姿势和推力方向随机选，两边逐次对应。单推组在第 5 秒水平推躯干 0.2 秒，站到第 15 秒算成功。</p>
  {sections.table(("测试", "MuJoCo", "PhysX"), rows)}
  <p>不推时，两边都能站满一分钟，也都没有一次全程留在起点 1 米内。这里取 Linux 上前 100 次 MuJoCo 站立记录，球心平均最远偏移 {native["stand"]["mean_max_ball_excursion"]:.2f} 米，PhysX 为 {main["stand"]["mean_max_ball_excursion"]:.2f} 米。</p>
  <p><strong>推力加到 150 牛时，100 对测试中只有 {both} 对在两边都站住了。</strong>脚底和球的接触算法不同，推之前机器人的姿势就可能有差别。单靠仿真还不能判断真机经得住多大的推力。</p>
  <details><summary>换脚底和调整仿真参数后，结果怎么变</summary>
  <p>下表是 PhysX 的结果。每行分别做 100 次站立测试和 100 次单推测试。</p>
  {sections.table(("设置", "站满一分钟", "推 100 牛"), extra)}
  <p>用四角脚底时，{corners["within_1m"]} 次都在起点 1 米内，但一分钟里球心平均走了 {corners["travel"]:.2f} 米，一直在小范围内滚动。受推时有 {groups["corners"]["push_100N"]["survived"]} 次站住，MuJoCo 同样换成四角脚底后有 {native["corners"]["survived"]} 次站住。改用 5 毫秒步长和内置位置驱动，PhysX 有 {groups["matched_5ms"]["push_100N"]["survived"]} 次站住，MuJoCo 有 {native["matched_5ms"]["survived"]} 次站住。两组 MuJoCo 单推在 Mac 上补测。</p>
  <p>求解迭代次数加倍，单推站住的总数没变，摔倒的却是另外几次。只让关节目标晚 20 毫秒，或去掉球的附加滚动和自旋阻力，不推时分别有 {main["action_delay_20ms"]["survived"]} 次和 {main["no_rolling_resistance"]["survived"]} 次站满一分钟。关闭策略，只让关节维持默认站姿，最多观察 10 秒，平均 {main["no_policy"]["mean_survival_time"]:.2f} 秒就失稳了。</p></details>
  <details><summary>两套程序有哪些差别</summary>
  <p>PhysX 共测 1,500 次，单独统计。两套程序用同一段代码整理最近五次传感器读数、运行神经网络。关节按名称对应。PhysX 里的接触较硬，球的滚动和自旋阻力按静止时的总重量估算。真实的球受力后会变形，两个模型都没模拟这一点。</p>
  <p>两边每 20 毫秒按相同的高度和倾角门槛判定。PhysX 读取当前姿态，MuJoCo 读取前一个物理步的姿态。标准单推时，PhysX 从第 5.000 秒开始施力，MuJoCo 从第 5.002 秒开始。</p></details>
</section>"""
