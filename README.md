# Unitree G1 在瑜伽球上保持平衡

G1 靠小碎步在球上保持平衡。控制器根据身体姿态、角速度和关节状态调整动作。它看不到球，也不知道起点在哪儿。

[![第 52 秒，G1 第五次受推](media/stand_v3b_demo_small.jpg)](media/stand_v3b_demo.mp4)

这段录像是原生 MuJoCo 连续跑完的一分钟。第 12 秒开始，每隔 10 秒向躯干施加一次水平推力，每次 100 N，持续 0.2 秒。红箭头标出方向。左上角的坐标能看出球滚了多远。

在原生 MuJoCo 里，按标准条件不加推力，`stand_v3b` 测了 200 次，每次都站满 60 秒，但没有一次能把球心一直留在起点 1 米内。按每次离起点最远的距离算，平均是 4.65 米。把时长延到十分钟后，另测的 20 次也都站满了。

[实验报告](report/report.html)里有球心轨迹、逐项结果和失稳录像。下载 HTML 后用浏览器打开，断网也能看。

## 换到 Isaac Lab 还能站多久

把同一份 [stand_v3b.onnx](checkpoints/stand_v3b.onnx) 放到 Isaac Lab 里，用 PhysX 算机器人、球和地面之间的碰撞。没有重新训练。两边各取相同的 100 组起始姿势，推力方向也一一对应。

| 测试 | 原生 MuJoCo | Isaac Lab（PhysX） |
| --- | ---: | ---: |
| 不推，站满 60 秒 | 100/100 | 100/100 |
| 推一次，50 N | 100/100 | 100/100 |
| 推一次，100 N | 100/100 | 97/100 |
| 推一次，150 N | 36/100 | 22/100 |

单推在第 5 秒开始，水平推躯干 0.2 秒，站到第 15 秒算成功。骨盆离球顶不足 45 厘米，或倾斜超过 60°，就算失稳。开头的五次连推录像单独录制，不计入表中。

不推时，两边都没有一次能让球心全程留在起点 1 米内。用 150 N 推时，只有 15 组起始姿势在两边都站住了。换成四角脚底再用 100 N 推，MuJoCo 站住 99 次，PhysX 站住 78 次。两边都把球当作刚体，还没测过真实瑜伽球受力后的形变和回弹。[逐回合记录和复算方法](results/physx/README.md)

MuJoCo 单独测了七档推力，共 700 次。200 N 组有 11/100 次站住。300 N 和 400 N 两组里有 32 次提前失稳，没推满 0.2 秒，都算失败。[150 N 组第一次失稳的录像](media/stand_v3b_failure.mp4)里，骨盆在第 5.44 秒降到判定线以下。[各档实际施力时间](results/README.md#单推的实际施力时长)

## 运行仿真

训练用 [mjlab](https://github.com/mujocolab/mjlab) 和 MuJoCo-Warp，物理步长 5 毫秒。下面的命令在 CPU 上运行[另写的 MuJoCo 程序](sim2sim/rollout.py)，每 2 毫秒算一次关节力矩。[训练和验证的设置](REPRODUCE.md#训练和验证的差别)

用 `uv run --locked python -m report.physx` 可以从存档复算上表。重新运行 PhysX 仿真另需 NVIDIA GPU、Isaac Sim 5.1.0 和 Isaac Lab 2.3.2。

先装 Git 和 [uv](https://docs.astral.sh/uv/)。首次安装需要联网。克隆私有仓库需要读权限。拿到交付包的话，解压后进入 `g1-yoga-ball`，从 `uv sync` 开始。

```bash
git clone --branch main https://github.com/WANG-Pei777/g1-yoga-ball.git
cd g1-yoga-ball
git rev-parse HEAD
uv sync --locked
bash scripts/fetch_menagerie.sh
uv run --locked python -m pytest -q
```

在交互窗口里看 G1 站球。macOS 下把 `python` 换成 `mjpython`。

```bash
uv run --locked python -m sim2sim.play --policy checkpoints/stand_v3b.onnx
```

只想核对结果，可以跳过窗口，直接跑下面的 122 个回合。

```bash
uv run --locked python -m sim2sim.evaluate \
  --policy checkpoints/stand_v3b.onnx \
  --num-stand 5 --num-robust 3 --num-push 10 --num-diag 0 --workers 4 \
  --require-complete --out runs/quick.json
uv run --locked python -m sim2sim.compare \
  results/stand_v3b.json runs/quick.json --subset
```

本机输出为 `Compared 122, missing 2678, changed outcomes 0`。`missing` 是这次没选的回合。默认环境不装 mjlab，测试时会跳过训练模块。

完整评测中，v3b 在 Mac 和 Linux 上的 2,800 个回合成败一致。有一回合两边都摔了，记录的原因不同，完整比较会返回 1。[逐回合对照](results/linux/README.md)

[复现实验](REPRODUCE.md)列出了完整评测、录像和训练命令。[原始记录](results/README.md)按实验分组。

## 为什么保留 v3b

训练 v3b 时，每个环境有一半概率选用脚底四角的接触点。后来检查碰撞记录，发现这些点没有生效。修好后重新训练了 v4，两版都用更新后的场景复测。

用默认的胶囊脚底，两版各测 200 次，都站满了一分钟。v4 平均最远偏移 17.51 米，v3b 是 4.65 米。换成四角着地，v4 有 96/100 次全程留在 1 米内，v3b 有 89/100 次。每版只测了一个训练结果，训练本身的随机性也会影响差距。[两版的 500 对记录](results/v4/README.md)

v4 在[延迟测试](results/linux/README.md#固定延迟与受推)里也有改善。在 Linux 上不加推力，让读数和关节目标各晚 20 毫秒，v4 站满一分钟的有 13/100 次，v3b 是 0/100。两版都经常失稳。默认选 v3b，主要考虑标准条件下球滚出的范围更小。

[行走录像](media/walk_v2_demo.mp4)用的是另一份策略 `walk_v2`。录像里依次给了向前、向左、向后和向右的指令。实际走的方向还有偏差。

## 真机还没测

传感器读数和关节目标各晚 20 毫秒时，即使没人推，20 次也都没站满一分钟，平均只站了 10.27 秒。单独延迟其中一项，两组各 20 次都站满了。[延迟实验](results/diagnostics/sensor_delay.json)

把关节摩擦调大、力矩上限调低，同时加上 2° 姿态误差和 20 毫秒目标延迟，再用 100 N 推一次，Linux 上站住了 67/100 次，Mac 上是 65/100 次。[这些参数](results/README.md#硬件敏感性补测)还没用真机校准。

100 N 单推组的[右膝峰值](results/torque_stand_v3b.json)是 116.6 N·m。模型上限是 139 N·m，[G1 EDU 公布的最大值](https://www.unitree.com/g1/)是 120 N·m。还要核对具体机型的关节配置，测量不同转速和温度下的出力。

仿真用的是直径 90 厘米的刚性球，踩上去不会变形。每次都从球顶开始，没做自主上下球和跌落保护。

## 参考和分工

球上平衡的设定参考了 [DrEureka](https://arxiv.org/abs/2406.01967) 的四足机器人实验。这里用人形 G1，没用论文代码。训练从 [mjlab 的 G1 平地行走任务](https://github.com/mujocolab/mjlab) 改起，PPO 用 rsl_rl 的实现。[训练任务](src/g1_yoga_ball/)里改了场景、奖励和失败条件。[部署和评测程序](sim2sim/)单独实现了观测、力矩控制和测试流程。

我确定了任务目标和验收要求。具体推力档位和失稳阈值由 AI 协助拟定。Claude Code 协助写训练任务、初版验证程序、延迟测试和硬件误差测试，修正脚底碰撞，在 Linux 上复测并起草报告，也编写了 Isaac Lab 适配程序并运行评测。OpenAI Codex 协助整合代码、核对控制逻辑，在 Mac 上复测、录制视频并整理报告，还复算了 PhysX 结果，补测了两组 MuJoCo 单推。详细分工见报告末节。

mjlab 采用 [Apache 2.0 许可](licenses/mjlab-Apache-2.0.txt)。两份 G1 模型共用 35 个 [Unitree 网格文件](scripts/menagerie_g1.sha256)，见 [Unitree 许可](licenses/Unitree-G1.txt)。
