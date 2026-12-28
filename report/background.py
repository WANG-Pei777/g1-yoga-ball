"""Report sections around the results: method, problems found, limits, credits."""

from html import escape

from report import sections
from report.inputs import ReportInputs, Version
from report.sections import pct


def _training_details() -> str:
  return """
  <details><summary>策略怎么训练，机器人能感知什么</summary>
  <p>我们采用现有的强化学习算法 PPO 训练一个小型神经网络。机器人在仿真里反复试错，站得久、站得稳就得分，掉下来就重来。</p>
  <div class="flow">
    <div><strong>搭建场景</strong><span>G1 机器人（29 个关节）、一个空心球（直径 90 厘米、2.5 公斤）和地面。每次从球顶附近出发。</span></div>
    <div><strong>大规模试错</strong><span>4096 个机器人同时在 GPU 上练习。6000 轮累计约 5.9 亿个控制步。</span></div>
    <div><strong>导出策略</strong><span>小型神经网络（约 1.6 MB）每秒给出 50 组动作。控制程序将各关节的调整量按比例加到默认站姿上，得到 29 个目标角度。</span></div>
    <div><strong>换环境验证</strong><span>把同一个网络接到独立编写的 MuJoCo 程序上，在多种条件下测试几千次。</span></div>
  </div>
  <p>训练时，跟随速度指令、保持平衡、让骨盆留在球心上方和双脚接触球面都会得分，关节用力过大会扣分。站立的目标速度是零，但没有哪一项直接要求机器人回到起点。</p>
  <p>策略的输入是身体角速度、重力方向、关节角度和速度、上一步的动作，以及一个速度指令（站立时恒为零），各保留最近 5 次，采样间隔 20 毫秒。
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
  gpu = [e["one_step_error"]["metadata_action_scale"]["gyro_synced"] for e in inputs.linux["gpu"]]
  rounded, exact = (
    parity["one_step_error"]["metadata_action_scale"], parity["one_step_error"]["exact_action_scale"]
  )
  return f"""
  <h3>从相同状态出发，误差有多大</h3>
  <p>先在 CPU 上核对站立任务。两端都用 5 毫秒步长和胶囊脚底，速度指令为零，关闭随机延迟。
  连续记录 {parity["control_steps"]} 个控制步，第一次输入的最大分量差为 {parity["divergence"][0]["obs"]:.2g}。没有测试行走指令。</p>
  <p>再从训练端存下的状态出发，每次只走 20 毫秒，逐次比较 {parity["paired_transitions"]} 对结果。
  同步读取传感器后，角速度最大分量差的中位数由 {rounded["gyro_stale"]["median"]:.2g} 降到 {rounded["gyro_synced"]["median"]:.2g} rad/s。</p>
  <p>使用策略文件里的动作缩放系数时，位置状态向量的最大分量差中位数为 {rounded["qpos"]["median"]:.2g}。
  在对照实验中改用训练配置原始精度后为 {exact["qpos"]["median"]:.2g}。向量含位置、四元数及关节角，不能把这个差值换算成距离。
  正式评测保留文件原值。各自连续运行时轨迹仍会分开，到记录的最后一个控制步，位置状态向量最大分量差为 {parity["divergence"][-1]["qpos"]:.3g}。</p>
  <p>另在 Linux 上把训练端换成 GPU，验证端仍用 CPU。用同一份策略核对两次，每次 {inputs.linux["gpu"][0]["paired_transitions"]} 对。同步后，角速度最大分量差的中位数分别为 {gpu[0]["median"]:.3g} 和 {gpu[1]["median"]:.3g} rad/s，最大值分别为 {gpu[0]["max"]:.3g} 和 {gpu[1]["max"]:.3g} rad/s。两次结果也有差别，不能保证长时间运行时动作一致。</p>"""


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
  <p>表内的推力以牛顿计，设定时长 0.2 秒。最远偏移从开局算到判负或到时，包括受推前的 5 秒。越早失稳，记录越短。不能据此把偏移小解读成更抗推。</p>
  <h3>第一轮，在旧场景中修正观测</h3>
  {sections.before_after_table(comparison)}
  <p>{_hold_change(inputs)}。该实验同时修正了传感器时序和指令历史，无法分别归因。</p>
  <h3>第二轮，保留同步观测，更新场景和部署程序</h3>
  {sections.before_after_table(inputs.scene_change)}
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
  <details><summary>历史实验和旧版 Linux 训练曲线</summary>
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
  scan = inputs.hardware
  wins = scan["wins"]
  return f"""
<section>
  <h2 id="limits">局限，以及上真机前要做的事</h2>
  <p class="callout warn"><strong>当前交付只验证了仿真中的平衡能力。</strong>真机测试为零。机器人从球顶附近起步，不会上球、下球，也没有跌落保护。现有策略不能直接用于真机上球。</p>
  <h3>几种误差一起出现时会怎样</h3>
  <p>我们在 Linux 上做了补测，每组 100 次。我们同时增大关节摩擦、降低部分关节的力矩上限，让姿态读数偏 2°，再让关节目标晚 20 毫秒。不推时有 {wins["stand_combined"]} 次站满一分钟。用 100 牛推 0.2 秒，站到第 15 秒的次数从原来的 {wins["push100"]} 次降到 {wins["push100_combined"]} 次。相同的组合推力测试在 Mac 上有 {scan["mac_combined"]} 次站住，逐对比较有 {scan["changed"]} 次成败不同。</p>
  <p>这些参数是用来找弱点的假设。没有用真机校准，不能把结果当作真机成功率。</p>
  <details><summary>单独改变一个条件的结果和参数来源</summary>
  <p>同样用 100 牛推，只降低力矩上限时站住 {wins["push100_limits"]} 次，只加摩擦 {wins["push100_friction"]} 次，只加 2° 偏差 {wins["push100_tilt_2deg"]} 次，只延迟关节目标 {wins["push100_delay_20ms"]} 次。无推力时，只把姿态读数偏差设为 3°、4°、5°，依次有 {wins["stand_tilt_3deg"]}、{wins["stand_tilt_4deg"]}、{wins["stand_tilt_5deg"]} 次站满一分钟。</p>
  <p>摩擦系数参考宇树公开的电机仿真参数，踝和腰部部分关节取双倍。把膝与髋侧摆的力矩上限设为 90 N·m，踝与腰部俯仰、侧倾设为 35 N·m。姿态误差只作用于策略看到的重力方向。详细设定及复现命令见交付包的 results/README.md。</p></details>
  <h3>仿真里还缺什么</h3>
  <ul>
    <li><strong>球不会变形。</strong>真实瑜伽球会被踩扁、会回弹，滚动阻力随气压变化。仿真里的球是刚性的，直径也只测了 90 厘米一种。</li>
    <li><strong>姿态来自仿真器。</strong>程序直接用骨盆姿态计算重力方向。真机需要从惯性传感器估计姿态，测量偏差、时钟错位和丢包都可能影响平衡。</li>
    <li><strong>无法保证活动范围。</strong>标准测试中没有一次全程留在起点 1 米内，仿真测到的最大偏移也不能用作真机安全距离。</li>
    <li><strong>电机过于理想。</strong>没有模拟力矩随转速下降、发热降额、齿轮间隙和传动弹性。</li>
    <li><strong>两边都用 MuJoCo。</strong>训练和验证可能共享同样的物理偏差，尚未做跨引擎验证。</li>
  </ul>
  <h3>从仿真走向实机（sim2real）还要做哪些验证</h3>
  <ol>
    <li><strong>核验训练时脚底如何受力。</strong>已在原生仿真中对比新旧策略。还需在 GPU 训练环境中跟踪两种脚底同时受力的频率，并分别重复训练，区分脚底改动与训练随机性的影响。</li>
    <li><strong>测量接触和形变。</strong>在台架上量出不同气压下球的压缩、回弹、滚动阻力和脚底摩擦。把实测范围放回仿真，同时检查跌落和漂移。</li>
    <li><strong>先在仿真中跑通硬件接口。</strong>核对具体机型和开发权限，用<a href="https://github.com/unitreerobotics/unitree_mujoco">宇树的仿真接口</a>逐项核对关节顺序、方向、单位和时间戳。分别测量采样到推理、推理到执行的延迟，重放抖动、丢包和超时。只测网络运行频率会漏掉这些风险。</li>
    <li><strong>核对电机能力。</strong>100 牛受推组的完整回合中，{sections.joint_text(worst["worst_joint"])}最高用到模型上限的 {pct(worst["worst_utilization"])}。要用同一时刻的力矩、转速和持续负荷，对照实测电机曲线与温升限制。</li>
    <li><strong>验证异常退出。</strong>先在台架验证传感器失效、指令超时、越界和失稳时能否安全退出。接管和退出方案、防坠、人员隔离及急停必须由现场安全负责人验证。任何一项未通过，都不进入上球测试。参见<a href="https://www.unitree.com/g1/">宇树 G1 官方安全提示</a>。</li>
  </ol>
</section>"""


def _cross_platform(inputs: ReportInputs) -> str:
  current = inputs.linux["full"]
  changes = current["changed_outcomes"]
  flipped = sum(bool(e["before"]) != bool(e["after"]) for e in changes)
  v4 = inputs.linux["v4"]
  flips = [e["key"] for e in v4["changed_outcomes"] if bool(e["before"]) != bool(e["after"])]
  cases = "、".join(sorted({f"{label[:-1]} 牛单推" if suite == "push" else escape(label)
                           for suite, label, _ in flips}))
  where = f"，涉及{cases}" if cases else ""
  standard = next(g for g in current["groups"] if (g["suite"], g["label"]) == ("stand", "nominal"))
  drift = {g["label"]: g["max_ball_excursion"] for g in current["groups"] if g["suite"] == "robustness"}
  replay = inputs.cross_platform
  same = replay["compared"] - len(replay["changed_outcomes"])
  groups = {(g["suite"], g["label"]): g["max_ball_excursion"] for g in replay["groups"]}
  largest = max(g["max_abs"] for g in groups.values())
  final = inputs.final.evaluation
  return f"""
  <h3>换一台电脑，结果一样吗</h3>
  <p>首页数据来自 Mac（{escape(final.software["machine"])}）。在 Linux 上用相同的 v3b 策略、模型和验证程序重跑，{current["compared"] - flipped:,}/{current["compared"]:,} 个回合的成败一致。有 {len(changes) - flipped} 个回合在两边都失败，但程序记录的失败原因不同。</p>
  <p>两边即使都站住，球也不一定走同一路线。标准组中，球心最远偏移在 Mac 上平均为 {standard["max_ball_excursion"]["reference"]:.2f} 米，在 Linux 上为 {standard["max_ball_excursion"]["replay"]:.2f} 米。按相同起始条件逐对比较，偏移的绝对差平均为 {standard["max_ball_excursion"]["mae"]:.2f} 米。加上传感器噪声后，平均相差 {drift["sensor_noise"]["mae"]:.2f} 米，单次最多相差 {drift["sensor_noise"]["max_abs"]:.2f} 米。多项条件叠加时平均相差 {drift["combined_hard"]["mae"]:.2f} 米。</p>
  <p>另用 v4 复跑 {v4["compared"]} 个回合。有 {len(flips)} 个回合改变了成败{where}。</p>
  <details><summary>旧版程序的跨平台记录</summary>
  <p>修正观测前，两台电脑的 {replay["compared"]} 个回合里有 {same} 个的成败和失败原因一致。
  最远偏移在标准条件下平均相差 {groups["stand", "nominal"]["mae"]:.2f} 米，多项叠加时平均相差 {groups["robustness", "combined_hard"]["mae"]:.2f} 米，单个回合最多相差 {largest:.2f} 米。</p></details>"""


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
    <li><strong>Claude Code</strong> 协助阅读 mjlab 源码、编写训练任务和初版验证程序、提交和跟踪训练及评测作业、修正训练脚底碰撞、核对 v4 训练来源、起草报告，并编写延迟扫描与硬件敏感性测试，在 Linux 上复核交付数据。</li>
    <li><strong>OpenAI Codex</strong> 协助审查观测和评测口径、整合训练与部署代码、检查脚底受力、在 macOS 上复测和录像、逐回合比较两版策略、更新报告及验证复现步骤，复核 Linux 依赖和 GPU 对拍，补测传感器读数与关节目标分别延迟的影响，复核组合测试和无策略对照。</li>
  </ul>
  <p>项目还修正了传感器读取时序和指令历史，补做了耐久与力矩测试。现有记录能核对代码和结果，无法逐项确认这些早期改动由哪个 AI 工具协助完成。</p>
  <h3 id="repeat">如何复现</h3>
  <p>复测不需要 GPU。安装 uv 和 Git 后，在仓库或配套交付包的根目录依次运行下列命令。首次安装依赖需要联网。第二份 G1 模型已随交付包提供，从 GitHub 取得源码时脚本会下载同一版本并校验文件。</p>
  <pre><code>uv sync --locked
bash scripts/fetch_menagerie.sh
uv run --locked python -m sim2sim.evaluate --policy checkpoints/{policy} --workers 4 --require-complete --out runs/check.json
uv run --locked python scripts/verify_eval.py --task stand --policy checkpoints/{policy} --results runs/check.json --require-current
uv run --locked python -m sim2sim.compare results/stand_v3b.json runs/check.json</code></pre>
  <p>完整评测 {final.total_episodes} 个回合。另在解压目录内独立抽查了 {inputs.quick_count} 个回合，全部记录字段与对应的主评测回合一致。快速抽查、版本对照、延迟补测、失稳回放、耐久、力矩和定位辅助的命令见 README。</p>
  {_cross_platform(inputs)}
</section>
<footer>策略文件 SHA-256：<code>{final.policy_sha256}</code><br>
验证程序版本：<code>{final.simulation_sha256[:16]}</code> · MuJoCo {escape(final.mujoco_version)} · Python {escape(final.software["python"])} · {escape(final.platform)}<br>
本报告由 <code>report/build_report.py</code> 从结果文件生成。</footer>"""
