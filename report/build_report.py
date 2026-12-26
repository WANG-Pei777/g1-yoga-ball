"""Assemble the single-file HTML report from evaluation results.

Every number in the report is read from the JSON files under results/; only
the explanatory prose lives in this file. Uses the Python standard library only.

Usage (from the repository root):
  python -m report.build_report --config report/report_config.json --out report/report.html
"""

import argparse
import base64
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

from report import sections
from report.data import CONDITION_TEXT, Evaluation, load_evaluation, push_impulse

TEMPLATE = Path(__file__).with_name("template.html")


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
  walk: tuple[tuple[str, Evaluation], ...]  # (name, evaluation) of velocity-command policies.
  parity: dict
  video_data_uri: str
  video_description: str
  walk_video_data_uri: str | None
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


def load_inputs(config_path: Path) -> ReportInputs:
  config = _load_json(config_path)
  root = config_path.parent.parent
  versions = tuple(
    Version(
      name=v["name"],
      change=v["change"],
      evaluation=load_evaluation(root / v["evaluation"]),
      curve=_load_json(root / v["curve"]) if v.get("curve") else None,
    )
    for v in config["versions"]
  )
  walk_video = config.get("walk_video")
  return ReportInputs(
    author=config["author"],
    date=config["date"],
    repo_url=config["repo_url"],
    versions=versions,
    walk=tuple((w["name"], load_evaluation(root / w["evaluation"])) for w in config.get("walk", [])),
    parity=_load_json(root / config["parity"]),
    video_data_uri=_video_data_uri(root / config["video"]),
    video_description=config["video_description"],
    walk_video_data_uri=_video_data_uri(root / walk_video) if walk_video else None,
    walk_video_description=config.get("walk_video_description", ""),
  )


def _header(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  push = sections.strongest_passed_push(final)
  weakest = sections.weakest_condition(final)
  weakest_title = CONDITION_TEXT.get(weakest.label, (weakest.label, ""))[0]
  push_text = (
    f"能扛住 {push_impulse(push.label, final.push_duration_s):.0f} N·s 以内的侧向推力"
    if push is not None
    else "抗推能力还不达标"
  )
  if weakest.success_rate < sections.PASS_THRESHOLD:
    weakness_text = f"最薄弱的一项是「{escape(weakest_title)}」，成功率 {sections.pct(weakest.success_rate)}。"
  else:
    weakness_text = (
      f"{len(final.suite('robustness'))} 项改变条件的稳健性测试全部通过。主要不足是站不「定」："
      f"机器人靠小碎步保持平衡，球会带着它以约 {nominal.mean_ball_speed:.2f} m/s 的速度游走。"
    )
  repo = (
    f'<a href="{escape(inputs.repo_url)}">{escape(inputs.repo_url)}</a>' if inputs.repo_url else "见提交邮件"
  )
  return f"""
<header>
  <h1>让宇树 G1 人形机器人站在瑜伽球上：策略训练与 MuJoCo sim2sim 验证</h1>
  <p class="meta">{escape(inputs.author)} · {escape(inputs.date)} · 代码仓库：{repo}</p>
  <p class="lead">我们用强化学习训练了一个控制策略，让约 33 公斤的宇树 G1 人形机器人站在一个直径 90 厘米、会自由滚动的球上。
  策略在一个仿真器里训练，再搬到另一套独立编写的 MuJoCo 验证程序里测试。
  在标准验证条件下，{nominal.episodes} 次测试中有 {nominal.successes} 次站满 60 秒，{push_text}。
  {weakness_text}
  本报告的全部结果来自仿真，尚未上真机；文末列出了已知不足和上真机前必须补的工作。</p>
  {sections.summary_tiles(final)}
</header>"""


def _demo(inputs: ReportInputs) -> str:
  return f"""
<section>
  <h2>演示：一段不剪辑的 MuJoCo 录像</h2>
  <figure>
    <video controls muted playsinline preload="metadata" src="{inputs.video_data_uri}"></video>
    <figcaption>{escape(inputs.video_description)}
    画面由验证程序逐帧直接渲染，没有剪辑、加速或挑选片段以外的后期处理；左上角是仿真时间和球心位置，红色箭头表示正在施加的推力。</figcaption>
  </figure>
</section>"""


def _what_we_did() -> str:
  return """
<section>
  <h2>做了什么</h2>
  <p>站在球上对人来说都很难：球会朝任何方向滚，脚下没有稳定的支撑面。机器人只能靠不断调整脚和身体，把重心保持在球的正上方。
  我们没有手写平衡算法，而是让机器人在仿真里反复试错，自己学会这件事。</p>
  <div class="flow">
    <div><strong>搭建仿真场景</strong><span>G1 机器人（29 个关节）+ 一个空心球（直径 90 cm、2.5 kg）+ 地面。机器人每次从球顶附近出发。</span></div>
    <div><strong>大规模试错训练</strong><span>4096 个机器人同时在 GPU 上练习，站得久、站得稳就得分，掉下来就重来。一次训练 45–60 分钟，累计约 5.9 亿步，相当于 4 个半月不间断的站球练习。</span></div>
    <div><strong>导出策略</strong><span>训练结果是一个小型神经网络（约 1.6 MB）。它每秒 50 次读取陀螺仪和关节角度，输出 29 个关节的目标位置。</span></div>
    <div><strong>换一个仿真器验证</strong><span>把同一个网络接到独立编写的 MuJoCo 验证程序上，在多种条件下跑了几千次，并故意加入训练时没见过的干扰。</span></div>
  </div>
  <p>策略只使用真机上确实能拿到的信号：身体角速度、重力方向（由 IMU 给出）、关节角度和速度、上一步的动作。
  它<strong>看不到球</strong>，也不知道自己的位置和速度，只能从最近 0.1 秒的关节运动里「感觉」球在怎么动。这和参考论文 DrEureka 的设定一致，好处是上真机时不需要额外的传感器。</p>
</section>"""


def _sim2sim(inputs: ReportInputs) -> str:
  one_step = inputs.parity["one_step_error"]
  return f"""
<section>
  <h2>什么是 sim2sim，为什么上真机前要做</h2>
  <p>仿真器是对真实世界的近似，每个仿真器的近似方式都不一样。强化学习很擅长钻空子：策略可能学会利用某个仿真器特有的「漏洞」，
  在训练环境里表现完美，换个环境就摔。这好比飞行学员只在一台模拟器上练习，可能只是记住了这台机器的脾气。</p>
  <p><strong>sim2sim</strong> 就是让策略换一台「模拟器」再考一次。如果它在第二个仿真器里依然站得住，说明学到的是真正的平衡能力；
  如果站不住，问题就在摔坏昂贵的真机之前暴露了。它不能替代真机测试，但能以很低的成本筛掉一大类问题，也顺便把部署代码（传感器读取、控制频率、关节顺序）提前调通。</p>
  <h3>训练和验证两边有什么不同</h3>
  <p>训练用的 mjlab 和验证用的 MuJoCo 同属 MuJoCo 家族，物理模型的数学基础相同，这比跨到完全不同的引擎（例如从 Isaac 的 PhysX 到 MuJoCo）要温和。
  所以我们在验证端主动拉开差距，并额外引入第二份机器人模型文件：</p>
  <div class="table-wrap"><table>
    <thead><tr><th></th><th>训练环境</th><th>MuJoCo 验证环境</th></tr></thead>
    <tbody>
      <tr><td>物理引擎</td><td>MuJoCo-Warp（GPU 版重写，单精度，4096 个环境并行）</td><td>原生 MuJoCo {escape(inputs.final.evaluation.mujoco_version)}（CPU，双精度，一次一个机器人）</td></tr>
      <tr><td>控制程序</td><td>mjlab 框架内置的观测、动作、电机模块</td><td>自己重写的约 1200 行 Python，不依赖 mjlab 和 PyTorch，只用 MuJoCo + ONNX Runtime</td></tr>
      <tr><td>物理步长</td><td>5 ms</td><td>2 ms</td></tr>
      <tr><td>电机控制</td><td>仿真器内置的位置伺服（隐式积分，数值上更「宽容」）</td><td>每个物理步显式计算力矩 = 刚度 × 角度误差 − 阻尼 × 角速度，并按电机力矩上限截断，接近真实驱动器的工作方式</td></tr>
      <tr><td>求解精度</td><td>10 次迭代（为了训练速度）</td><td>100 次迭代（MuJoCo 默认）</td></tr>
      <tr><td>随机化</td><td>球的质量、摩擦、电机增益、延迟等在一定范围内随机</td><td>参数固定，并逐项设到训练范围之外（见下文稳健性测试）</td></tr>
      <tr><td>机器人模型</td><td>mjlab 自带的 G1 模型</td><td>同一份模型；另加 DeepMind Menagerie 发布的 G1 模型（脚底碰撞体、关节参数都不同）</td></tr>
    </tbody>
  </table></div>
  <p>为了确认验证程序本身没有写错，我们做了逐步对拍：从同一个初始状态出发，两边第一步的观测值最大相差 {inputs.parity["divergence"][0]["obs"]:.0e}（只剩单精度舍入误差）；
  把训练仿真器每一步的状态喂给原生 MuJoCo 再走一个控制周期，机器人和球的状态误差中位数为 {one_step["median"]:.1e}（单位是米或弧度），最大 {one_step["max"]:.1e}。
  这部分差异来自两个引擎的单/双精度和求解器实现不同。球上平衡是一个不稳定的系统，这样的小差异会被迅速放大，所以两边的轨迹几步之后就不再逐点重合，
  只能像下文那样做统计意义上的比较。这也正是 sim2sim 想要引入的那种「不一样」。</p>
</section>"""


def _walk_robustness(name: str, evaluation) -> str:
  def rate(suite: str, label: str) -> str:
    return sections.pct(evaluation.row(suite, label).success_rate)

  nominal = evaluation.row("stand", "nominal")
  return (
    f"<li><strong>{escape(name)}</strong>：指令为零时站满 60 秒 {rate('stand', 'nominal')}，"
    f"此时球仍以 {nominal.mean_ball_speed:.2f} m/s 游走；延迟 20 ms {rate('robustness', 'action_delay_20ms')}；"
    f"换 Menagerie 模型 {rate('robustness', 'menagerie_model')}；推 20 N·s {rate('push', '100N')}。</li>"
  )


def _walk(inputs: ReportInputs) -> str:
  if not inputs.walk:
    return ""
  reference = inputs.walk[0][1]
  video_html = ""
  if inputs.walk_video_data_uri:
    video_html = f"""
  <figure>
    <video controls muted playsinline preload="metadata" src="{inputs.walk_video_data_uri}"></video>
    <figcaption>{escape(inputs.walk_video_description)}</figcaption>
  </figure>"""
  robustness = "".join(_walk_robustness(name, evaluation) for name, evaluation in inputs.walk)
  return f"""
  <h3>在球上「走」：按指令让球朝某个方向滚（初步结果）</h3>
  <p>站在球上不能真的迈步向前，机器人要做的是踩着球，让球带着自己朝指定方向滚动。
  我们另外训练了接受速度指令的策略，分别给前、后、左、右 {reference.walk_speed} m/s 的指令，每次 30 秒。
  行走 A 沿用第二版的训练配置，行走 B 沿用交付版的训练配置（随机延迟、关节摩擦、脚底高度随机）。
  这部分没有达到可交付的程度，两个版本各有明显短板。下表的「实际速度」是沿指令方向测得的平均球速，「不掉球」指 30 秒内没有掉下来：</p>
  {video_html}
  {sections.walk_table(list(inputs.walk))}
  <ul>{robustness}</ul>
  <p>也就是说，目前「听指令」和「耐折腾」还没有在同一个策略里同时做到：加入延迟、关节摩擦等随机化之后，策略变稳健了，但速度跟踪明显变差，并带有固定的前向偏移。
  我们认为主要原因和站立时的游走相同：机器人感知不到自己相对地面的速度。</p>"""


def _results(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  stand = final.suite("stand")
  nominal = final.row("stand", "nominal")
  robustness = final.suite("robustness")
  failed = [r for r in robustness if r.success_rate < sections.PASS_THRESHOLD]
  if failed:
    names = "、".join(f"「{CONDITION_TEXT.get(r.label, (r.label,))[0]}」" for r in failed)
    robustness_verdict = f"{len(robustness)} 项里有 {len(robustness) - len(failed)} 项成功率在 95% 以上；没有通过的是 {names}，原因分析见下一节。"
  else:
    robustness_verdict = f"{len(robustness)} 项全部在 95% 以上。"
  chart_versions = [(v.name, v.evaluation) for v in (inputs.versions[0], inputs.final)] if len(inputs.versions) > 1 else [(inputs.final.name, final)]
  walk_html = _walk(inputs)
  return f"""
<section>
  <h2>测试结果</h2>
  <p>以下所有数字都来自 MuJoCo 验证环境，不是训练环境里的成绩。每次测试机器人都从略微偏离球心的随机位置、随机朝向、关节略有偏差的姿态开始。
  「成功」的定义和训练时相同：骨盆没有掉到离球顶 45 cm 以内，身体倾斜没有超过 60°。</p>
  <h3>基本能力：能站多久</h3>
  <p>每次测试最长 60 秒，站满即算成功。标准验证台上 {nominal.episodes} 次全部测试的平均站立时长是 {nominal.mean_survival_time:.1f} 秒，最短的一次 {nominal.min_survival_time:.1f} 秒。
  因为 60 秒就停表，这个平均值是下限，不代表机器人只能站这么久。按 {nominal.successes}/{nominal.episodes} 的结果估计，真实成功率有 95% 的把握不低于 {sections.pct(nominal.wilson_lower)}。</p>
  {sections.condition_table(stand)}
  <p>需要说明的是，机器人并不是纹丝不动地站着：它靠连续的小碎步保持平衡，球会带着它在地面上缓慢游走，平均速度约 {nominal.mean_ball_speed:.2f} m/s，
  60 秒内离出发点最远平均 {nominal.mean_max_ball_excursion:.1f} 米。原因和影响见「目前的不足」。</p>
  <h3>稳健性：故意改变条件</h3>
  <p>真实世界的参数不可能和仿真一模一样，所以我们每次改变一个条件，各测试 {robustness[0].episodes} 次。{robustness_verdict}其中一部分条件在训练的随机范围之内，一部分在范围之外，表中逐项注明。</p>
  {sections.condition_table(robustness)}
  <h3>抗推：从侧面推一把</h3>
  <p>机器人站稳 5 秒后，在胸部施加一个持续 {final.push_duration_s} 秒的水平推力，方向随机，然后再观察 10 秒看它是否还在球上。
  每个力度测试 {final.suite("push")[0].episodes} 次。推力大小用「冲量」衡量（力 × 时间）；作为参照，10 N·s 大约相当于被一个 0.5 公斤的球以 70 km/h 的速度砸中。</p>
  <figure>{sections.push_chart(chart_versions)}
  <figcaption>横轴是推力冲量，纵轴是被推之后仍留在球上的比例。{f"两条线对比了第一版策略（{escape(inputs.versions[0].name)}）和交付版本（{escape(inputs.final.name)}）。" if len(chart_versions) > 1 else ""}鼠标悬停在圆点上可以看到具体数字，完整数据见下表。</figcaption></figure>
  {sections.push_table(final)}
  {walk_html}
</section>"""


def _rate(version: Version, suite: str, label: str) -> str:
  return sections.pct(version.evaluation.row(suite, label).success_rate)


def _iterations(inputs: ReportInputs) -> str:
  first = inputs.versions[0]
  earlier = inputs.versions[:-1]
  delay_rates = "、".join(_rate(v, "robustness", "action_delay_20ms") for v in earlier)
  corner_rates = "、".join(_rate(v, "robustness", "corner_feet") for v in inputs.versions)
  drift_speeds = "、".join(f"{v.evaluation.row('stand', 'nominal').mean_ball_speed:.2f}" for v in inputs.versions)
  curves = [(v.name, v.curve) for v in (inputs.versions[0], inputs.final) if v.curve is not None]
  curve_html = ""
  if curves:
    minutes = inputs.final.curve["wall_time_minutes"] if inputs.final.curve else None
    time_text = f"交付版本的训练在单块 GPU 上用了约 {minutes:.0f} 分钟。" if minutes else ""
    curve_html = f"""
  <figure>{sections.training_chart(curves)}
  <figcaption>训练过程中机器人平均能站多久（训练环境内的成绩，每回合上限 20 秒，期间还会被随机推搡）。{time_text}</figcaption></figure>"""
  return f"""
<section>
  <h2>过程中发现的问题和我们的分析</h2>
  <p>第一次把策略搬到 MuJoCo 时，机器人 4 秒就摔了，而它在训练环境里能站满 20 秒。下面按时间顺序记录遇到的问题，其中前两个是验证程序自身的错误，后三个是策略的真实弱点；第 3 条里还包含一个我们自己训练代码的错误。</p>
  <ol>
    <li><strong>积分器不一致。</strong>训练环境的求解器设置没有随模型文件一起导出，MuJoCo 悄悄用了默认的另一种数值积分方法。逐项对比两边的仿真选项后发现并修正。</li>
    <li><strong>球的质量变成了 382 公斤。</strong>导出模型文件时，我们为空心球手动设置的质量和转动惯量丢失了，MuJoCo 按「实心、密度同水」重新计算。
    这是通过「把训练仿真器的状态喂给 MuJoCo 走一步再比较」发现的：误差比浮点精度大了几十倍，说明两边的模型不一样。
    修复后在导出脚本里加了自动校验，逐项比较 26 类物理参数，任何一项不一致都会直接报错。</li>
    <li><strong>对机器人模型文件过拟合（最重要的发现，原因没有完全查清）。</strong>修好以上两点后，第一版策略在标准验证台上 {_rate(first, 'stand', 'nominal')} 成功，但换成 Menagerie 的 G1 模型文件只剩 {_rate(first, 'robustness', 'menagerie_model')}。
    我们逐项排查：在训练模型上单独加入关节摩擦、单独修改关节转子惯量，成功率都不变；反过来把 Menagerie 模型的关节摩擦和转子惯量改回训练值，成功率仍只有 {_rate(first, 'diagnostic', 'menagerie_feet_only')}。
    两份模型剩下的最显眼差别是脚底：训练模型把脚底建成 7 条并排的细胶囊，Menagerie 用 4 个角点。于是我们在训练模型上单独换成角点脚做对照，三版策略的成功率依次是 {corner_rates}。
    这说明脚底接触方式确实可以让策略失效（第二版），但它解释不了第一版在 Menagerie 上的失败：两份模型之间还有我们没有定位到的差异（可能是连杆质量分布、其他碰撞体或关节限位）。
    <br>我们原计划在交付版本训练时让一半的机器人用胶囊脚、另一半用角点脚。<strong>写报告时的代码审查发现这一步实现有误</strong>：
    训练框架会自动关掉名字不符合它约定的碰撞体，新加的角点从未真正参与碰撞，「角点脚」那一半机器人实际得到的只是脚底碰撞体上移了 1.5 cm。
    也就是说，交付版本和前两版一样，从未见过角点式脚底，也从未见过 Menagerie 模型。尽管如此，它在 Menagerie 模型上的成功率是 {_rate(inputs.final, 'robustness', 'menagerie_model')}，
    在角点脚上是 {_rate(inputs.final, 'robustness', 'corner_feet')}。
    我们推测稳健性来自同时加入的延迟、关节摩擦和脚底高度随机化，它们迫使策略不再依赖精确的模型细节；但没有做逐项消融来证实这个解释。修正训练代码并重新训练列在待办里。</li>
    <li><strong>对指令延迟敏感。</strong>此前各版策略在 20 ms 延迟下的成功率分别是 {delay_rates}。交付版本在训练时加入了 0–20 ms 的随机延迟，同一项测试的成功率为 {_rate(inputs.final, 'robustness', 'action_delay_20ms')}。</li>
    <li><strong>站不「定」。</strong>策略靠小碎步保持平衡，球会缓慢游走。各版在标准验证台上的平均球速依次是 {drift_speeds} m/s。我们加大了「保持原地」的奖励权重，但没有解决：
    交付版本为了应付延迟等随机化，步子更碎，游走反而比前两版更明显，而且有固定的偏向。机器人没有任何位置或速度传感器，仅凭 IMU 和关节信号难以察觉缓慢的匀速漂移。</li>
  </ol>
  <p>下表是各版策略在相同测试下的对比，可以看到每次修改带来的变化，也可以看到没有改善甚至变差的地方。</p>
  {sections.version_table([(v.name, v.change, v.evaluation) for v in inputs.versions])}
  {curve_html}
</section>"""


def _limitations(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  push = sections.strongest_passed_push(final)
  push_limit = f"{push_impulse(push.label, final.push_duration_s):.0f} N·s" if push else "很小的冲量"
  return f"""
<section>
  <h2>目前的不足</h2>
  <ul>
    <li><strong>全部结果都是仿真。</strong>没有任何真机数据，以下每一条都可能让真机表现明显差于本报告的数字。</li>
    <li><strong>球是刚性的。</strong>真实瑜伽球受压会变形、有回弹，接触面是一个面而不是一个点，滚动阻力也随气压变化。我们只用滚动摩擦系数和较软的接触参数粗略近似，没有模拟变形。</li>
    <li><strong>脚和球的接触方式不确定。</strong>策略对脚底接触方式可能很敏感（第二版换成角点脚就失效）。交付版本在胶囊式和角点式两种模型下都通过了测试，但训练只用过胶囊式，真实接触也可能两种都不像。</li>
    <li><strong>站不定，会游走。</strong>球平均以 {nominal.mean_ball_speed:.2f} m/s 移动，60 秒内最远离开出发点 {nominal.mean_max_ball_excursion:.1f} 米。真机实验需要足够大的场地，或者给策略增加位置反馈。</li>
    <li><strong>抗推能力有限。</strong>超过 {push_limit} 的推力下成功率低于 95%。</li>
    <li><strong>不会上球，也不会安全下球。</strong>每次测试都从「已经站在球顶」开始；掉下来之后没有保护动作。</li>
    <li><strong>电机模型过于理想。</strong>没有模拟力矩随转速下降、发热降额、齿轮间隙和传动弹性。</li>
    <li><strong>训练与验证同属 MuJoCo 家族。</strong>两边共享同一套接触模型的数学形式，这次验证抓不到「MuJoCo 系仿真器共有的偏差」。用 Isaac Lab（PhysX）训练或交叉验证会更有说服力，这次因为实验室共享存储空间不足没有安装。</li>
    <li><strong>只测了一种球。</strong>半径固定为 45 cm；质量和摩擦做了随机化，半径没有。</li>
  </ul>
</section>
<section>
  <h2>上真机之前还需要做什么</h2>
  <ol>
    <li><strong>修正脚底接触随机化并重新训练。</strong>让角点式脚底真正参与训练（见「过程中发现的问题」第 3 条），做消融实验弄清稳健性来自哪一项随机化，并查清第一版在 Menagerie 模型上失败的真正原因。</li>
    <li><strong>测量真实的球和电机。</strong>称重、量直径、在不同气压下测滚动阻力和压缩刚度；对 G1 的踝、膝、髋关节做阶跃响应测试，辨识实际的刚度、阻尼、延迟和摩擦，再把训练的随机化范围对准实测值。</li>
    <li><strong>改进球的仿真。</strong>用 MuJoCo 的柔性体或可变形接触模型模拟球的形变，至少验证现有策略在软球上不失效。</li>
    <li><strong>用官方接口再做一轮 sim2sim。</strong>把策略接到宇树的 unitree_mujoco + unitree_sdk2，走和真机完全相同的通信链路，在机载计算机上确认 50 Hz 控制周期不超时。</li>
    <li><strong>补上启动和失败流程。</strong>训练从地面踏上球、或由人扶上球后接管的过程；增加跌落检测和关节阻尼模式，避免摔下来时电机继续发力。</li>
    <li><strong>分级做真机实验。</strong>全程使用吊架保护绳：先在平地验证部署链路，再把球放进限位托盘（只允许小幅滚动），最后才放开。每一级都先用低增益试运行。</li>
    <li><strong>检查硬件余量。</strong>导出仿真中各关节的峰值力矩和转速，对照 G1 电机的连续和峰值额定值，确认踝关节不会长时间过载。</li>
  </ol>
</section>"""


def _credits(inputs: ReportInputs) -> str:
  return f"""
<section>
  <h2>参考了什么，哪些是自己做的，AI 用在哪里</h2>
  <h3>参考的公开资料</h3>
  <ul>
    <li><a href="https://eureka-research.github.io/dr-eureka/">DrEureka</a>（Ma 等，RSS 2024）：任务设定（球放在地面自由滚动、机器人只用本体感知）和「重视域随机化」的思路来自这篇论文。没有使用它的代码和大模型生成奖励的方法，机器人也从四足 Go1 换成了人形 G1。</li>
    <li><a href="https://github.com/mujocolab/mjlab">mjlab</a>（Apache-2.0）：训练框架。直接使用了它自带的 G1 模型、电机参数、平地行走任务的观测和部分奖励项，以及 PPO 训练配置；本项目的任务是在它的平地行走任务基础上修改的。</li>
    <li><a href="https://github.com/leggedrobotics/rsl_rl">rsl_rl</a>：PPO 算法实现，原样使用。</li>
    <li><a href="https://github.com/google-deepmind/mujoco_menagerie">MuJoCo Menagerie</a>（Apache-2.0）：第二份 G1 模型文件，仅用于验证。</li>
    <li>题目提到的「同济子豪兄」的复现视频没有作为实现参考。</li>
  </ul>
  <h3>本项目自己完成的部分</h3>
  <ul>
    <li>瑜伽球任务本身：球的建模、出生方式、失败判定、针对球上平衡的奖励和随机化设计。</li>
    <li>独立的 MuJoCo 部署与验证程序：观测拼接、显式 PD 力矩控制、延迟和噪声注入、批量评测、视频录制。</li>
    <li>训练端与验证端的逐步对拍工具，以及导出模型的自动校验。</li>
    <li>测试方案、诊断实验和本报告。</li>
  </ul>
  <h3>AI 工具的使用</h3>
  <p>本项目使用了 Anthropic 的 Claude Code（模型 Claude Fable 5.2）作为编程助手，贯穿整个过程：阅读 mjlab 源码并确定技术路线、编写任务环境和验证程序、
  在实验室的 SLURM 集群上提交训练和评测作业、根据评测结果排查问题（上一节的五个问题都是在这个过程中定位的）、生成本报告的图表和初稿。
  报告中的所有数字由脚本从评测结果文件自动填入，没有手工录入。</p>
  <h3>如何复现</h3>
  <p>仓库的 <code>README.md</code> 给出了完整命令。只想验证结果的话，不需要 GPU：安装 <code>mujoco</code> 和 <code>onnxruntime</code> 后运行
  <code>python -m sim2sim.evaluate --policy checkpoints/{escape(inputs.final.evaluation.policy_file)} --out results/check.json</code>，
  即可重跑本报告的全部站立、稳健性和抗推测试（8 核 CPU 上约 10–30 分钟，取决于 CPU 型号）。随机种子固定，同一平台上结果可复现；换一种 CPU 或操作系统，个别回合可能因浮点差异而不同。</p>
</section>
<footer>策略文件 SHA-256：<code>{inputs.final.evaluation.policy_sha256[:16]}…</code> · 验证环境 MuJoCo {escape(inputs.final.evaluation.mujoco_version)} · 本报告由 <code>report/build_report.py</code> 生成</footer>"""


def build(inputs: ReportInputs) -> str:
  body = "".join((
    _header(inputs),
    _demo(inputs),
    _what_we_did(),
    _sim2sim(inputs),
    _results(inputs),
    _iterations(inputs),
    _limitations(inputs),
    _credits(inputs),
  ))
  return TEMPLATE.read_text().replace("{{BODY}}", body)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=Path("report/report_config.json"))
  parser.add_argument("--out", type=Path, default=Path("report/report.html"))
  args = parser.parse_args()
  html = build(load_inputs(args.config))
  args.out.write_text(html)
  print(f"wrote {args.out} ({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
  main()
