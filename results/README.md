# 评测记录

[Isaac Lab 交叉验证](physx/README.md)包含 1,500 个 PhysX 回合和另外补测的 200 个 MuJoCo 单推回合。以下是原生 MuJoCo 的主评测及其他实验。

报告使用 [stand_v3b.json](stand_v3b.json) 里的 2,800 个回合。复测前修正了读取传感器的时机，更新了训练场景，`checkpoints/stand_v3b.onnx` 的权重没变。旧结果在两个 `archive_*` 目录中。

[Linux 复测](linux/README.md)记录了同一回合在两台电脑上的差别、GPU 单步误差和 5,400 次延迟测试。

## 文件索引

| 文件 | 范围 |
|---|---|
| `stand_v3b.json` | 2,800 回合。对照和标准各 200，14 项稳健性各 100，6 项诊断各 50，7 档推力各 100 |
| [`v4/stand_v4_selected.json`](v4/README.md) | 站立 v4 的 500 条对照记录，按条件和种子配对。v3b 数据来自上一行，回放也不重复计数 |
| `endurance_stand_v3b.json` | 标准条件 600 秒，20 回合，种子 5000–5019，含每 5 秒记录的球心轨迹 |
| `torque_stand_v3b.json` | 20 次静站及 100 次 20 N·s 单推。每 2 毫秒采样关节力矩和转速，存逐回合统计。与主评测使用相同种子 |
| `soft_contact_stand_v3b.json` | 另测 100 次，同时调软脚与球、球与地的接触。刚性球，不含形变 |
| `parity_stand_v3b.json` | mjlab/MuJoCo-Warp CPU 与原生 CPU 的对照。500 个控制步、499 对相邻状态，站立、零指令、胶囊脚 |
| `diagnostics/quick_stand_v3b.json` | 独立解压目录中使用锁定的原生评测环境另跑 122 个回合，用于逐字段复核，不重复计入总数 |
| [`diagnostics/sensor_delay.json`](diagnostics/sensor_delay.json) | 传感器读数与关节目标各延迟 0 或 20 毫秒，四种组合各 20 次，无推力。前两组复核主评测已有回合。整组单列 |
| `diagnostics/feet.json` | 角点与胶囊、抬高与禁用的四组短时受力对照。8 个种子各 5 秒，原生 CPU |
| `directions_walk_v2.json`、`directions_walk_v3b.json` | 行走 A、B 在标准条件下各 400 回合，只含四向指令 |
| `position_hold.json` | 行走 B 的理想定位辅助，含 200 回合配对和另 20 回合固定偏置 |
| `curve_*.json` | 旧策略的原训练曲线，独立于本次验证 |

除特别标明，组内种子从 0 开始，不同组重复使用同一批初始种子。推力方向用独立的 `10000 + seed` 生成，同一种子在不同力度下方向相同。成功只表示达到该组的时间上限且未触发跌落判定。平均最远偏移是先取每回合球心离起点最远的水平距离，再对回合求平均。球速用路径长除以实测时长，失败回合只计算到失败为止。

### 单推的实际施力时长

七档按设定推力分组。设定 0.2 秒，判负时停止。668 次完整施力，另外 32 次均计为失败。

| 设定推力 | 次数 | 回合结束时间（显示值） | 施力步数 | 实际时长 | 实际冲量 |
|---|---:|---:|---:|---:|---:|
| 400 N | 17 | 5.18 秒 | 89 | 178 ms | 71.2 N·s |
| 300 N | 1 | 5.20 秒 | 99 | 198 ms | 59.4 N·s |
| 400 N | 14 | 5.20 秒 | 99 | 198 ms | 79.2 N·s |

[控制循环](../sim2sim/rollout.py)在每个 2 毫秒物理步开始前判断 `5.0 <= time < 5.2`。时间按双精度逐步累加，步号从 0 开始。第 2500 步前是 4.999999999999671 秒，施力从第 2501 步开始。第 2600 步开始前是 5.199999999999649 秒，仍在施力窗口内。表中显示为 5.20 秒的 15 次，此时已判定失稳，仿真停在第 99 个施力步结束处。最后 2 毫秒没有执行，所以实际只推了 198 毫秒。这 15 次都算失败。

[报告生成器](../report/push_timing.py)用未舍入的终止时间重建施力步数。存档没有保存逐步的外力曲线。

## 评测用的代码版本

传感器延迟补测由提交 `674e0dd` 中的脚本运行。报告和测试会核对脚本摘要、评测条件和原始记录。

主评测用的是 `b6b5bf5` 和 `a6278df` 合并后的本地代码。当时还没提交，`code.git_commit` 因此带有 `-dirty`。只检出 `b6b5bf5` 会缺少后续改动。复测时使用报告随附的源码，按 `code.source_sha256` 逐个核对文件。

该字段覆盖仿真核心、批评测和补测程序、场景 XML 与 uv.lock。主评测另记录第二份机器人的 XML 摘要。单步比较、脚底诊断和传感器延迟补测还记录各自脚本的摘要。解压到非 Git 目录后，复测输出中 Git 提交一项可为空。

`uv run --locked python -m pytest -q` 校验当前源码、策略、场景、结果、报告重建和内嵌视频。完整组还可用 `scripts/verify_eval.py --require-current` 单独核验。它检查条件、种子覆盖、时长、数值异常、统计和来源。只有实际重跑并逐回合比较，才能验证本机是否得到一致结果。

## 历史存档

- `archive_524da5e/` 保存修正观测前的历史结果。三版站立对比只使用其中的 Linux 记录。`stand_v3b_macos.json` 与同目录 Linux 结果的比较见 `replay_macos.json`。当时未记录完整源码指纹。
- `archive_a6278df/` 是同步观测后、更新场景前在 macOS 的存档。旧版逐步比较用的依赖不同，报告采用独立环境重测的结果。
- 历史数字不与新结果合并。新场景未完整复跑前两份站立策略，也未重跑两份行走策略的全套零指令测试。v4 只出现在单独的对照实验中。

## 硬件敏感性补测

[Linux 记录](hardware_gaps.json)来自 `22ce271` 的验证程序，另加[测试脚本](../scripts/check_hardware_gaps.py)。19 种条件各 100 次，重复使用种子 0–99。无干扰和 100 N 单推对照与 Linux 主评测重叠，不能累加。关闭策略时网络输出固定为零，关节仍由控制器维持默认站姿。静站上限 60 秒，单推和暂停测试上限 15 秒。单推从第 5 秒开始，持续 0.2 秒。暂停时从第 5 秒起保持最后一个动作，控制器和观测历史仍更新。

装好评测环境后，在项目根目录运行。只用 CPU，输出文件名不能重复。

```bash
uv run --locked python -m scripts.check_hardware_gaps --workers 4 --out runs/hardware_gaps.json
```

这组实验同时改了四项设置，数值未经真机标定。

* 参考[宇树的仿真电机参数](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py)，用 MuJoCo 的干摩擦和黏性阻尼近似。将踝关节和腰部俯仰、侧倾的参数乘二是本次假设。未复现原程序的摩擦过渡函数和力矩转速曲线。
* 膝和髋侧摆上限降至 90 N·m，踝和腰部俯仰、侧倾降至 35 N·m。参考[产品页](https://www.unitree.com/g1/)的膝关节最大力矩和[公开模型](https://github.com/unitreerobotics/unitree_ros/blob/7c40519e02d7dd16c06b25fe3fa3b67fdeb7cd74/robots/g1_description/g1_29dof_rev_1_0.urdf)的踝关节限值。髋和腰的取值是本次实验的假设。
* 每回合在机身水平面内随机选一根轴，将策略看到的重力方向绕该轴旋转 2°。角速度、真实姿态和判负依据不变。
* 关节目标晚 20 毫秒，传感器和关节控制器的反馈不延迟。

[Mac 抽查](diagnostics/hardware_gaps_mac.json)只跑了 `stand_no_policy` 和 `push100_combined` 两组，同样各 100 次。工作目录当时有未提交改动，保留了 `-dirty`。测试核对两端策略、脚本、仿真源码、模型与锁文件的指纹。Linux 和 Mac 的无策略组都没有站满的回合。组合推力组分别站住 67 和 65 次，种子 0、17、40、74 的成败不同。可直接用上面的命令重跑全部条件，或只复查这两组。

```bash
uv run --locked python - <<'PY'
from scripts.check_hardware_gaps import run_trial
for name in ("stand_no_policy", "push100_combined"):
    rows = [run_trial(name, seed) for seed in range(100)]
    print(name, sum(row["survived"] for row in rows))
PY
```
