"""Report sections around the results: method, problems found, limits, credits."""

from html import escape

from report import sections
from report.inputs import ReportInputs, Version
from report.sections import pct


def _training_details() -> str:
  return """
  <details><summary>策略怎么训练，机器人能感知什么</summary>
  <p>我们没有手写平衡算法，而是让机器人在仿真里反复试错，站得久、站得稳就得分，掉下来就重来。</p>
  <div class="flow">
    <div><strong>搭建场景</strong><span>G1 机器人（29 个关节）、一个空心球（直径 90 厘米、2.5 公斤）和地面。每次从球顶附近出发。</span></div>
    <div><strong>大规模试错</strong><span>4096 个机器人同时在 GPU 上练习。6000 轮累计约 5.9 亿个控制步。</span></div>
    <div><strong>导出策略</strong><span>训练结果是一个小型神经网络（约 1.6 MB），每秒 50 次读取传感器，输出 29 个关节的目标角度。</span></div>
    <div><strong>换环境验证</strong><span>把同一个网络接到独立编写的 MuJoCo 程序上，在多种条件下测试几千次。</span></div>
  </div>
  <p>策略的输入是身体角速度、重力方向、关节角度和速度、上一步的动作，以及一个速度指令（站立时恒为零），各保留最近 5 次（0.1 秒）。
  它看不到球，也没有对地位置和对地线速度信息。</p></details>"""


def _setup_table(inputs: ReportInputs) -> str:
  mujoco_version = escape(inputs.final.evaluation.mujoco_version)
  rows = [
    ("物理引擎", "MuJoCo-Warp，GPU，单精度，4096 个环境并行", f"原生 MuJoCo {mujoco_version}，CPU，双精度，一次一个机器人"),
    ("控制程序", "mjlab 自带的观测、动作和电机模块", "本项目的 Python 程序，只依赖 MuJoCo、ONNX Runtime 和 NumPy"),
    ("物理步长", "5 ms", "2 ms"),
    ("电机控制", "仿真器内置的位置伺服", "每个物理步计算力矩（刚度 × 角度误差 − 阻尼 × 角速度），超过上限就截断"),
    ("求解迭代上限", "10 次", "100 次"),
    ("物理参数", "球的质量、摩擦、电机增益、延迟等随机变化", "固定，再逐项改变，部分超出训练范围"),
    ("机器人模型", "mjlab 自带的 G1", "同一份 G1；另加 DeepMind Menagerie 发布的 G1"),
  ]
  return sections.table(("", "训练", "验证"), rows, text_columns=3)


def _parity(inputs: ReportInputs) -> str:
  parity = inputs.parity
  rounded, exact = (
    parity["one_step_error"]["metadata_action_scale"], parity["one_step_error"]["exact_action_scale"]
  )
  return f"""
  <h3>从相同状态出发，误差有多大</h3>
  <p>这次只核对站立任务。两端都用 CPU，步长 5 毫秒，胶囊脚底，零速度指令，没有随机延迟。
  连续记录 {parity["control_steps"]} 个控制步，第一次输入的最大分量差为 {parity["divergence"][0]["obs"]:.2g}。这项核对没有覆盖 GPU 或行走指令。</p>
  <p>再从训练端存下的状态出发，每次只走 20 毫秒，逐次比较 {parity["paired_transitions"]} 对结果。
  同步读取传感器后，角速度最大分量差的中位数由 {rounded["gyro_stale"]["median"]:.2g} 降到 {rounded["gyro_synced"]["median"]:.2g} rad/s。</p>
  <p>使用策略文件里的动作缩放系数时，位置状态向量的最大分量差中位数为 {rounded["qpos"]["median"]:.2g}。
  在对照实验中改用训练配置原始精度后为 {exact["qpos"]["median"]:.2g}。向量含位置、四元数及关节角，不能把这个差值换算成距离。
  正式评测保留文件原值。各自连续运行时轨迹仍会分开，到记录的最后一个控制步，位置状态向量最大分量差为 {parity["divergence"][-1]["qpos"]:.3g}。</p>"""


def sim2sim(inputs: ReportInputs) -> str:
  return f"""
<section>
  <h2>什么是 sim2sim，为什么要做</h2>
  <p>仿真器只是对真实世界的近似。策略可能学会利用某个仿真器特有的漏洞，在训练环境里表现很好，换个环境就摔。
  <strong>sim2sim</strong> 就是把训练好的策略原样搬到另一套仿真程序里再考一次。它不能替代真机测试，但能在摔坏机器人之前，用很低的成本发现一批问题。</p>
  <p>训练使用 GPU 上的 MuJoCo-Warp，验证使用独立编写的原生 MuJoCo 程序。验证端重新实现传感器读取和关节控制，改变物理步长、求解参数，并测试另一份机器人模型。两边共享 MuJoCo 的物理基础，仍可能存在共同的仿真偏差。<strong>这里验证了策略能否移植到独立控制程序，没有进行跨物理引擎验证。</strong></p>
  <details><summary>训练和标准验证的参数差异</summary>{_setup_table(inputs)}
  <p>站立表里的对照组和标准组都在原生 MuJoCo 上运行。对照组沿用训练时的步长、关节控制和求解参数。两组同时改变了多项设置，无法单独看出某一项的影响。</p></details>
  <details><summary>两套程序的逐步核对</summary>{_parity(inputs)}</details>
  {_training_details()}
</section>"""


def _rate(version: Version, suite: str, label: str) -> str:
  return pct(version.evaluation.row(suite, label).success_rate)


def _hold_change(inputs: ReportInputs) -> str:
  def aided(data: dict) -> dict:
    row = next(r for r in data["summary"] if r["case"] == "nominal" and r["assisted"])
    return {**row, "excursion": sections.hold_excursion(data, True)}

  old, new = aided(inputs.hold_before), aided(inputs.hold_after_sync)
  return (
    f"定位辅助实验在标准条件下，修正前 {old['within_1m']}/{old['n']} 次留在 1 米内、平均最远偏移 {old['excursion']:.3f} 米，"
    f"修正后是 {new['within_1m']}/{new['n']} 次、{new['excursion']:.3f} 米"
  )


def _corrections(inputs: ReportInputs) -> str:
  """Errors in the validation program found in the final review, with old and new numbers."""
  comparison = inputs.before_after
  changed = len(comparison["changed_outcomes"])
  return f"""
  <h3>同一策略，为什么成绩会变化</h3>
  <p>原生程序过去在物理步结束后直接读取姿态和角速度，读数落后一个物理步。现在读取前先刷新，标准条件下消除了 2 毫秒的错位。
  定位实验另有一处指令历史被覆盖的问题，也已修正。</p>
  <p>固定策略、电脑和种子，先修正观测，{comparison["compared"]} 个回合中有 {changed} 个的成败或失败原因改变。
  随后在保留同步观测的情况下更新场景与部署代码，成败或失败原因改变的回合数为 {len(inputs.scene_change["changed_outcomes"])}。两次都没有重新训练 v3b。</p>
  <details><summary>两轮改动前后逐项对比（macOS）</summary>
  <h3>第一轮 · 同一旧场景，修正观测</h3>
  {sections.before_after_table(comparison)}
  <p>{_hold_change(inputs)}。该实验同时修正了传感器时序和指令历史，无法分别归因。</p>
  <h3>第二轮 · 保留同步观测，更新场景和部署程序</h3>
  {sections.before_after_table(inputs.scene_change)}
  <p>表内的推力以牛顿计，设定时长为 0.2 秒。提前判负时停止施力。</p>
  </details>"""


def _overfitting(inputs: ReportInputs) -> str:
  first = inputs.history[0]
  corners = "、".join(_rate(v, "robustness", "corner_feet") for v in inputs.history)
  return f"""
  <h3>换一份机器人模型就摔，原因还没有完全查清</h3>
  <p><strong>发现了什么。</strong>第一版策略在标准条件下成功率 {_rate(first, "stand", "nominal")}，换成 Menagerie 的 G1 模型只剩 {_rate(first, "robustness", "menagerie_model")}。交付版在同一项测试里是 {_rate(inputs.history[-1], "robustness", "menagerie_model")}。</p>
  <p><strong>排除了什么。</strong>在训练模型上单独加入关节摩擦，第一版的成功率是 {_rate(first, "diagnostic", "train_model+joint_friction_0.3")}；单独改变关节转子惯量，是 {_rate(first, "diagnostic", "train_model+uniform_armature_0.01")}。
  反过来，把 Menagerie 模型的这两项改回训练值，成功率仍只有 {_rate(first, "diagnostic", "menagerie_feet_only")}。所以这两项不足以解释失败。
  脚底接触方式有影响，三个版本换成角点脚的成功率依次是 {corners}，但第一版换角点脚时的表现解释不了它在 Menagerie 上的失败。</p>
  <p><strong>还不知道什么。</strong>两份模型之间还有没定位到的差异，可能是质量分布、其他碰撞体或关节限位。交付版为什么更稳健也没有做逐项对照，我们猜测与训练时加入的延迟、关节摩擦和脚底高度变化有关。</p>"""


def problems(inputs: ReportInputs) -> str:
  cases = {(c["assigned"], c["unused"]): c for c in inputs.feet["cases"]}
  lift, mask = cases["corners", "lifted"], cases["corners", "disabled"]
  earlier = inputs.history[:-1]
  delays = "、".join(_rate(v, "robustness", "action_delay_20ms") for v in earlier)
  curves = [(v.name, v.curve) for v in (inputs.history[0], inputs.final)]
  minutes = inputs.final.curve["wall_time_minutes"]
  return f"""
<section>
  <h2>发现的问题与修正</h2>
  <p class="callout warn"><strong>训练脚底曾经配错。</strong>训练 v3b 时，原计划让部分机器人用四个角点踩球。
  角点碰撞被框架关掉了，这些机器人只得到抬高 1.5 厘米的胶囊脚底。现在源码已启用角点，并排除同侧膝部支架与脚底碰撞。
  旧策略没有因此改变。原生程序单独启用角点后，v3b 的成功率是 {_rate(inputs.final, "robustness", "corner_feet")}。</p>
  <p><strong>两种脚底仍可能同时受力。</strong>训练通过抬高备用接触体切换脚底，验证则直接关闭备用接触体。
  用 v3b 在原生 CPU 上各跑 8 次，每次 5 秒，角点模式下，前者有 {lift["mixed_steps"]}/{lift["steps"]} 个物理步混触，后者为 {mask["mixed_steps"]}/{mask["steps"]}。
  混触指同一只脚两组法向力分别超过 {inputs.feet["threshold_N"]} N。这是短时对照，无法代表 GPU 训练的发生率。</p>
  {_corrections(inputs)}
  <details><summary>历史实验 · 旧版 Linux 数据与训练曲线</summary>
  <p>本栏三版均来自修正观测前的 Linux 存档，保留它们是为了说明开发过程。请勿用这里的数字替代上方新场景复测。</p>
  <ul>
    <li><strong>积分方法不一致。</strong>第一次搬到 MuJoCo 时，机器人 4 秒就摔了。原因之一是训练端的求解器设置没有随模型导出，MuJoCo 用了默认的另一种积分方法。</li>
    <li><strong>球变成了 382 公斤。</strong>导出时丢失了空心球的质量设置，MuJoCo 按实心球重新计算。修正后，导出脚本会逐项核对 26 类物理参数，不一致就报错。</li>
    <li><strong>怕延迟。</strong>前两版在 20 毫秒延迟下的成功率是 {delays}。交付版训练时加入了 0–20 毫秒的随机延迟，同一项测试是 {_rate(inputs.history[-1], "robustness", "action_delay_20ms")}。</li>
    <li><strong>站不定。</strong>我们加大了「保持原地」的奖励，漂移仍然没有解决，球速和最远偏移分别列在下表。</li>
  </ul>
  {_overfitting(inputs)}
  <h3>三个版本的对比</h3>
  {sections.version_table([(v.name, v.change, v.evaluation) for v in inputs.history])}
  <figure>{sections.training_chart(curves)}
  <figcaption>训练过程中机器人平均能站多久。这是训练环境里的成绩，每回合上限 20 秒，期间会被随机推搡。交付版在单块 GPU 上训练了约 {minutes:.0f} 分钟。</figcaption></figure>
  </details>
</section>"""


def limitations(inputs: ReportInputs) -> str:
  worst = inputs.torque["summary"]["push"]
  return f"""
<section>
  <h2 id="limits">局限，以及上真机前要做的事</h2>
  <h3>已知局限</h3>
  <ul>
    <li><strong>没有真机数据。</strong>真机表现可能明显差于本报告的数字。</li>
    <li><strong>球不会变形。</strong>真实瑜伽球会被踩扁、会回弹，滚动阻力随气压变化。仿真里的球是刚性的，直径也只测了 90 厘米一种。</li>
    <li><strong>不能留在原地。</strong>没有外部定位时，场地必须足够大。</li>
    <li><strong>不会上球，也不会安全下球。</strong>掉下来之后没有保护动作。</li>
    <li><strong>电机过于理想。</strong>没有模拟力矩随转速下降、发热降额、齿轮间隙和传动弹性。</li>
    <li><strong>训练和验证都属于 MuJoCo 家族。</strong>两边共有的偏差测不出来。换用 PhysX 等其他引擎验证会更有说服力，这次没有做。</li>
  </ul>
  <h3>上真机前</h3>
  <ol>
    <li><strong>核验训练时脚底如何受力。</strong>已在原生仿真中对比新旧策略。还需在 GPU 训练环境中跟踪两种脚底同时受力的频率，并分别重复训练，区分脚底改动与训练随机性的影响。</li>
    <li><strong>测量真实的球和电机。</strong>测球的重量、直径、滚动阻力和压缩刚度；测踝、膝、髋关节的实际刚度、延迟和摩擦，再调整训练范围。</li>
    <li><strong>在会变形的球上测试。</strong>先在仿真里加入球的形变，确认策略不失效。</li>
    <li><strong>接入宇树官方接口。</strong>用 unitree_mujoco 和 unitree_sdk2 走一遍与真机相同的通信链路，确认机载计算机能稳定跑 50 Hz。</li>
    <li><strong>核对电机余量。</strong>仿真中被推时，{sections.joint_text(worst["worst_joint"])}最高用到模型上限的 {pct(worst["worst_utilization"])}。要对照真实电机的转速、力矩和温升曲线，确认能不能承受。</li>
    <li><strong>补上启动和失败流程。</strong>包括扶上球后的接管、跌落检测和关节阻尼模式。</li>
    <li><strong>分级试验。</strong>由现场安全负责人确认防坠、隔离、急停和退出条件后，分阶段开展受保护测试。</li>
  </ol>
</section>"""


def _cross_platform(inputs: ReportInputs) -> str:
  replay = inputs.cross_platform
  same = replay["compared"] - len(replay["changed_outcomes"])
  groups = {(g["suite"], g["label"]): g["max_ball_excursion"] for g in replay["groups"]}
  largest = max(g["max_abs"] for g in groups.values())
  final = inputs.final.evaluation
  return f"""
  <p>修正前的程序在 Linux 和 macOS 上各跑过一遍，{replay["compared"]} 个回合里有 {same} 个的成败一致。
  成败一致不等于轨迹一致：两台电脑上同一回合的最远偏移，标准条件平均相差 {groups["stand", "nominal"]["mae"]:.2f} 米，多项叠加平均相差 {groups["robustness", "combined_hard"]["mae"]:.2f} 米，单个回合最多相差 {largest:.2f} 米。
  本报告的新场景复测在 macOS（{escape(final.software["machine"])}）上完成，尚未做同版本跨平台核对。</p>"""


def credits(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  policy = escape(final.policy_file)
  return f"""
<section>
  <h2>参考资料、贡献、AI 使用和复现方法</h2>
  <h3>使用的框架和第三方模型</h3>
  <ul>
    <li><a href="https://github.com/mujocolab/mjlab">mjlab</a>（Apache-2.0）：训练框架。使用了它的 G1 模型、电机参数、平地行走任务的观测和部分奖励，以及 PPO 配置。本项目的任务是在它的平地行走任务上修改的。</li>
    <li><a href="https://github.com/leggedrobotics/rsl_rl">rsl_rl</a>：PPO 算法，原样使用。</li>
    <li><a href="https://github.com/google-deepmind/mujoco_menagerie">MuJoCo Menagerie</a>（unitree_g1 目录随附 Unitree 许可）：第二份 G1 模型，只用于验证。</li>
  </ul>
  <h3>参考的思路</h3>
  <ul>
    <li><a href="https://eureka-research.github.io/dr-eureka/">DrEureka</a>（Ma 等，RSS 2024）：球在地面自由滚动、机器人只用本体感知的任务设定，以及重视参数随机化的思路。没有使用它的代码，也没有用大模型生成奖励。机器人从四足 Go1 换成了人形 G1。</li>
    <li>题目提到的「同济子豪兄」复现视频没有作为实现参考。</li>
  </ul>
  <h3>本项目新增的内容</h3>
  <ul>
    <li>瑜伽球任务：球的建模、出生方式、失败判定、奖励和随机化。</li>
    <li>独立的 MuJoCo 验证程序：观测拼接、关节力矩控制、延迟和噪声注入、批量评测、异常诊断、录像。</li>
    <li>训练端与验证端的逐步核对工具、耐久和力矩测试、定位辅助实验，以及本报告。</li>
  </ul>
  <h3>AI 工具</h3>
  <p>作者确定了任务目标和验收要求，要求评测时保留原始权重、保持判定标准、记录失败回合。</p>
  <ul>
    <li><strong>Claude Code</strong> 协助阅读 mjlab 源码、编写训练任务和初版验证程序、提交和跟踪训练及评测作业、修正训练脚底碰撞、核对 v4 训练来源、起草报告，并独立复核交付数据。</li>
    <li><strong>OpenAI Codex</strong> 协助审查观测和评测口径、整合训练与部署代码、检查脚底受力、在 macOS 上复测和录像、逐回合比较两版策略、更新报告及验证复现步骤。</li>
  </ul>
  <p>项目还修正了传感器读取时序和指令历史，补做了耐久与力矩测试。现有记录能核对代码和结果，无法逐项确认这些早期改动由哪个 AI 工具协助完成。</p>
  <h3 id="repeat">如何复现</h3>
  <p>复测不需要 GPU。安装 uv 和 Git 后，在仓库或配套交付包的根目录依次运行下列命令。首次安装依赖需要联网。第二份 G1 模型已随交付包提供，从 GitHub 取得源码时脚本会下载同一版本并校验文件。</p>
  <pre><code>uv sync --locked
bash scripts/fetch_menagerie.sh
uv run --locked python -m sim2sim.evaluate --policy checkpoints/{policy} --require-complete --out runs/check.json
uv run --locked python scripts/verify_eval.py --task stand --policy checkpoints/{policy} --results runs/check.json --require-current
uv run --locked python -m sim2sim.compare results/stand_v3b.json runs/check.json</code></pre>
  <p>完整评测 {final.total_episodes} 个回合。另在解压目录内独立抽查了 {inputs.quick_count} 个回合，全部记录字段与对应的主评测回合一致。快速抽查、版本对照、失稳回放、耐久、力矩和定位辅助的命令见 README。</p>
  {_cross_platform(inputs)}
</section>
<footer>策略文件 SHA-256：<code>{final.policy_sha256}</code><br>
验证程序版本：<code>{final.simulation_sha256[:16]}</code> · MuJoCo {escape(final.mujoco_version)} · Python {escape(final.software["python"])} · {escape(final.platform)}<br>
本报告由 <code>report/build_report.py</code> 从结果文件生成。</footer>"""
