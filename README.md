# G1 on a Yoga Ball

在 MuJoCo 里，Unitree G1 靠小碎步在瑜伽球上保持平衡。200 次标准测试都站满了 60 秒，但没有一次能让球心始终留在起点 1 米内。每次记录球心离起点最远的距离，平均是 4.65 米。另做了 20 次十分钟测试，球心轨迹画在[实验报告](report/report.html)里，下载后可以离线看。

[![仿真第 52.1 秒，G1 受到第五次水平推力](media/stand_v3b_demo_small.jpg)](media/stand_v3b_demo.mp4)

点图打开一分钟录像。若网页无法播放，可以下载观看，离线报告也有完整录像。从第 12 秒开始，每隔 10 秒推一次，每次 100 N，持续 0.2 秒。红箭头表示施加在躯干上的力。全程没有剪辑。

## 运行 sim2sim

训练用 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo-Warp，GPU）。导出 [ONNX 策略](checkpoints/stand_v3b.onnx) 后，验证用原生 MuJoCo 在 CPU 上跑。两个环境的物理步长分别是 5 毫秒和 2 毫秒。训练时用内置位置伺服，验证时在[控制循环](sim2sim/rollout.py)里每个物理步算一次 PD 力矩。

本次复测使用 Apple M4。锁定的 ONNX Runtime 提供 macOS 14 及以上的 Apple 芯片安装包，Linux 对应 glibc 2.28 及以上的 x86_64 或 aarch64。请先安装 [uv](https://docs.astral.sh/uv/) 和 Git。首次安装需要联网，私有仓库需要读取权限。没有仓库权限也可以用配套交付包复现。使用交付包时，进入解压后的项目目录，从 `uv sync` 开始。

```bash
git clone --branch main https://github.com/WANG-Pei777/g1-yoga-ball.git
cd g1-yoga-ball
git rev-parse HEAD
uv sync --locked
bash scripts/fetch_menagerie.sh
uv run --locked python -m pytest -q
```

先跑 122 个回合，和仓库里的[原始记录](results/README.md)逐个比较。

```bash
uv run --locked python -m sim2sim.evaluate \
  --policy checkpoints/stand_v3b.onnx \
  --num-stand 5 --num-robust 3 --num-push 10 --num-diag 0 --workers 4 \
  --require-complete --out runs/quick.json
uv run --locked python -m sim2sim.compare \
  results/stand_v3b.json runs/quick.json --subset
```

同一环境下应看到 `Compared 122, missing 2678, changed outcomes 0`。这里的 `2678` 是快测没跑的回合数。轻量环境会跳过依赖 mjlab 的训练测试。

我们在 Linux x86_64 上又跑了 v3b 的 2,800 个回合，和 Mac 逐一对照，成败全部一致。150 N 组的第 60 号种子两边都在第 6 秒失败，程序记录的失败原因不同，所以完整比较会返回 1。标准组平均最远偏移在 Mac 上是 4.65 米，在 Linux 上是 4.66 米。[跨平台记录和复核命令](results/linux/README.md)

## 受推表现

每回合最多 15 秒。第 5 秒从随机方向水平推一次，设定时长 0.2 秒。程序每 20 毫秒检查一次，判定失败就停止施力和仿真。全部七档共 700 次，其中 32 次没推满 0.2 秒，都在 300 N 和 400 N 两档，均计为失败。[各档记录和计时方法](results/README.md)。上面的五推演示不计入统计。

| 水平推力 | 站到第 15 秒 |
| --- | ---: |
| 100 N | 100/100 |
| 150 N | 36/100 |
| 200 N | 11/100 |

[这次 150 N 的回放](media/stand_v3b_failure.mp4)在第 5.44 秒结束。此时骨盆离球顶已经不足 45 厘米，程序判定失败。

## 离真机还有多远

还没上过真机。最值得警惕的是延迟。训练时，关节目标随机延迟 0–20 毫秒。用同一批初始状态做[补测](results/diagnostics/sensor_delay.json)，只让传感器读数晚 20 毫秒，或只让关节目标晚 20 毫秒，两组各 20 次都站满了一分钟。两处各晚 20 毫秒，合计多等 40 毫秒，**20 次全部失稳，平均只站了 10.27 秒**。这组仿真没有施加推力，也没有延迟关节控制器自身的反馈。实际硬件能承受多大延迟还不知道。

策略控制 29 个关节，无法直接用于 23 自由度的基础版 G1。模型的膝关节上限是 139 N·m。[100 N 推力组](results/torque_stand_v3b.json)中，右膝峰值为 116.6 N·m，约为[宇树公布的 G1 EDU 膝关节最大力矩](https://www.unitree.com/g1/)（120 N·m）的 97%。具体机器的关节配置和实际出力仍需核实。

在 [Linux 补测](results/linux/README.md)里，只让关节目标晚 20 毫秒，不推时仍有 100/100 次站满一分钟。水平推 0.2 秒后，100 N 组站到第 15 秒的次数从 100/100 降到 94/100，150 N 组从 36/100 降到 18/100。

在[另一组仿真](results/README.md#硬件敏感性补测)中，我们把较大的关节摩擦、较低的力矩上限、2° 姿态偏差和 20 毫秒关节目标延迟叠加起来。用 100 N 推 0.2 秒，Linux 上从 100/100 降到 67/100，Mac 上是 65/100。这些设定没有用真机标定。

球的接触也很敏感。只调软球和地面的接触，平均最远偏移是 4.11 米。保持这个设置，再调软脚和球的接触，平均最远偏移增至 17.59 米。两组各 100 次都站满了。仿真里的球直径 90 厘米，受力不会变形。

每次仿真都从球顶附近开始，机器人还不会自己上球、下球或在跌落时保护自己。真机上的姿态估计、通信时序、电机温升和防坠措施都没有验证。

## v3b 和 v4

训练 v3b 时，原计划让每个环境在初始化时有一半概率选四角脚底。后来发现，这四个角点没有参与碰撞。修好后重新训练，得到 v4。

换成四角着地后，v4 有 96/100 次全程留在起点 1 米内，v3b 有 89/100 次。同一批起始状态里，有 11 次只有 v4 做到，4 次只有 v3b 做到。两版各训练了一份用于对照的策略，差异能否重复还有待验证。用默认的胶囊脚底，两版各跑 200 次都站满了 60 秒，但 v4 平均最远漂了 17.51 米，v3b 是 4.65 米。

另做的 [Linux 延迟测试](results/linux/README.md)中，传感器读数和关节目标各晚 20 毫秒，没有推力。v4 有 13/100 次站满一分钟，v3b 是 0/100。两版在这项测试里都经常失稳。考虑到标准条件下的漂移，默认策略仍是 `stand_v3b`。两版在相同条件下的结果见[对照实验](results/v4/README.md)。

另外训练了两份行走策略。[这段录像](media/walk_v2_demo.mp4)用的是 `walk_v2`，依次给了向前、向左、向后和向右的指令。G1 能在球上移动，但方向还不够准。

## 复现实验

<details>
<summary>完整评测（v3b 2,800 回合，v4 500 回合）</summary>

```bash
uv run --locked python -m sim2sim.evaluate --policy checkpoints/stand_v3b.onnx --workers 4 --require-complete --out runs/check.json
uv run --locked python scripts/verify_eval.py --task stand --policy checkpoints/stand_v3b.onnx --results runs/check.json --require-current
uv run --locked python -m sim2sim.compare results/stand_v3b.json runs/check.json
```

主评测包含标准与对照各 200，14 项稳健性各 100，6 项诊断各 50，7 档推力各 100。条件间重复使用种子，2,800 次不能合并成一个通用成功率。新结果都写到 `runs/`，这个目录不进版本库，不会覆盖 `results/` 里的存档。

不指定 `--workers` 时，程序按系统报告的 CPU 数量启动进程，可能超出容器的内存配额。建议先用 4 个进程。Linux 上跑完 2,800 回合的那次用了 10 个进程，申请 24 GiB 内存，耗时约 36 分钟。[CPU 作业模板](scripts/evaluate_cpu.sbatch)沿用这组配置，请按机器资源调整。

`compare` 先核对策略文件的 SHA-256、MuJoCo 版本和测试条件，任何一项不同就报错。然后按测试组、条件和种子逐回合配对，并说明两份结果是否来自同一版验证程序。
退出码 0 表示配对回合的成败和失败原因都一致，1 表示至少一项不同，2 表示文件、覆盖范围、测试条件等不满足比较要求。系统和依赖版本相同时，可以追加 `--exact`，再核对仿真源码、环境和每个回合的记录字段。严格核对不通过也返回 1。换平台后个别回合可能变化，成败一致时轨迹也可能不同。`mae` 是逐回合差值绝对值的平均。

### v4 对照复测（可选，500 回合）

```bash
mkdir -p runs
uv run --locked python scripts/check_selected.py checkpoints/stand_v4.onnx runs/stand_v4_selected.json --workers 8
uv run --locked python -m sim2sim.compare results/v4/stand_v4_selected.json runs/stand_v4_selected.json
```

只跑标准、角点、100 N 和 150 N 单推四组。v3b 对应回合已包含在主评测内。相同平台可在比较命令后加 `--exact` 逐字段核验，另检查两份结果记录的选样脚本 SHA-256 是否一致。报告生成时会核对两份策略、场景、验证程序、参数、回合数及种子。

### v3b 复测结果

| 检查 | 结果 |
|---|---|
| 标准站立，每回合上限 60 秒 | 200/200，平均 60.0 秒 |
| 改变 14 种条件 | 每种都 100/100 站满，关节刚度和阻尼调低 20% 时球心平均最远偏移 11.11 米 |
| 单次水平推力，持续 0.2 秒 | 20 N·s 为 100/100，30 N·s 为 36/100，每回合最多 15 秒 |
| 球的移动 | 平均 0.169 m/s，平均最远偏移 4.65 米，全程留在 1 米内 0/200 |
| 补测更软的脚与球、球与地接触 | 100/100，平均最远偏移 17.59 米 |
| 标准条件 10 分钟耐久 | 20/20，平均最远偏移 5.06 米，最大 5.86 米 |

上表在 Apple M4 的 macOS 上复测。旧 Linux 存档采用不同的观测时序，30 N·s 下站住了 34/100 次，标准组平均最远偏移 6.32 米。

在同一台 Mac 上同步观测后，再更新场景与部署代码，2,800 条主评测记录没有变化。存档中的 Git 状态来自评测当天，早于整合提交。源码校验方法见[结果说明](results/README.md)。配套交付包另含 `SHA256SUMS`。

</details>

<details>
<summary>播放、录像、重放失败回合和重建报告</summary>

```bash
uv run --locked python -m sim2sim.play --policy checkpoints/stand_v3b.onnx
```

macOS 上看交互画面时，把 `python` 换成 `mjpython`。没有显示器的服务器录像前要设置 `export MUJOCO_GL=egl`（有 GPU）或 `osmesa`。请把录像写到支持硬链接的文件系统上，例如 APFS 或 ext4。直接输出到 exFAT 会在保存时失败。以下命令各录一分钟。

```bash
uv run --locked python -m sim2sim.record --policy checkpoints/stand_v3b.onnx --out runs/stand_v3b_demo.mp4 --duration 60 --require-full-duration --push 12:100:0 --push 22:100:90 --push 32:100:180 --push 42:100:270 --push 52:100:45
uv run --locked python -m sim2sim.record --policy checkpoints/walk_v2.onnx --out runs/walk_v2_demo.mp4 --duration 60 --require-full-duration --seed 1 --command-at 8:0.2:0:0 --command-at 20:0:0.2:0 --command-at 32:-0.2:0:0 --command-at 44:0:-0.2:0 --command-at 54:0:0:0
```

`--push` 的格式是 `时刻:牛顿:方向角度`。录像从仿真直接采样，30 帧/秒，从 0 到 60 秒共 1,801 帧。录制脚本拒绝覆盖旧文件。报告内嵌的缩小版只转码，保留所有帧。可用以下命令生成。

```bash
for tag in stand_v3b walk_v2; do
  uv run --locked python -c 'import imageio_ffmpeg,subprocess,sys; subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-n","-i",sys.argv[1],"-vf","scale=960:540","-an","-c:v","libx264","-crf","30","-preset","medium","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",sys.argv[2]],check=True)' runs/${tag}_demo.mp4 runs/${tag}_demo_small.mp4
done
```

### 重放一次失败

以下命令重放主评测中 150 N 单推组的第一个回合。角度取自该回合的随机推力，15 秒为时间上限。该次在第 5.44 秒触发 `fell_off_ball`，录制随即结束。报告和仓库使用同一份 164 帧视频，只做压缩转码。重放不增加评测次数。

```bash
mkdir -p runs
uv run --locked python -m sim2sim.record --policy checkpoints/stand_v3b.onnx --condition nominal --seed 0 --duration 15 --push 5:150:6.008544838966494 --title 'G1 stand_v3b | 150 N push | seed 0 | failure replay, uncut' --out runs/stand_v3b_failure.mp4
ff=$(uv run --locked python -c 'import imageio_ffmpeg as ff; print(ff.get_ffmpeg_exe())')
"$ff" -nostdin -n -xerror -loglevel error -i runs/stand_v3b_failure.mp4 -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p -movflags +faststart -an runs/stand_v3b_failure_small.mp4
```

### 报告用了哪些文件

报告读取 [`report/report_config.json`](report/report_config.json) 列出的结果文件、三段视频和同名 JPEG 封面。它还按 [Linux 校验清单](results/linux/SHA256SUMS) 核对固定的 8 个 JSON 文件和延迟扫描脚本。封面分别取自站立第五次受推、失稳后仰和行走后退指令的画面，仅在播放前显示，不改变录像帧数和时长。

如需核对封面，可运行 `uv run --locked python scripts/extract_posters.py --out runs/posters`，从发布的 MP4 重新抽帧到新目录。脚本拒绝覆盖已有文件。报告默认使用 `media/` 下的封面。数据说明见 [`results/README.md`](results/README.md)。可用下列命令重建报告。

```bash
uv run --locked python -m report.build_report --out runs/report.html
```

不加 `--out` 会覆盖 `report/report.html`。在 Linux 和 Mac 上都能从存档重建报告。正文以随附的 macOS 记录为基准，请保留原有配置。自己跑出的结果用 `sim2sim.compare` 核对，直接替换 JSON 可能导致报告校验失败。主评测、补测和行走必须使用相同的仿真核心。行走 A 对应 `walk_v2.onnx`，行走 B 对应 `walk_v3b.onnx`。生成器核对策略文件名和模型的 SHA-256，拒绝重复引用同一份行走结果。历史组仅供前后对比。

</details>

<details>
<summary>延迟、耐久、力矩、定位辅助、软接触和行走</summary>

### 传感器和关节目标分别延迟

```bash
uv run --locked python -m scripts.check_sensor_delay --out runs/sensor_delay.json
```

标准条件下，每组用种子 0–19，最多 60 秒，无推力。依次测无额外延迟、只延迟关节目标、只延迟策略收到的传感器读数、两处都延迟。每处延迟一个 20 毫秒的控制周期。策略每秒更新 50 次，关节控制器每秒读取 500 次当前关节角度和速度。上一步动作和速度指令仍用本地记录。

前两组与主评测的 40 条对应记录逐字段比较，差异写入 `reference.different_rows`。四组都不另计入主评测。脚本拒绝覆盖已有文件，复跑时请换一个输出文件名。

### 其他补测

```bash
uv run --locked python -m sim2sim.endurance --policy checkpoints/stand_v3b.onnx --out runs/endurance.json
uv run --locked python -m sim2sim.actuator_diagnostics --policy checkpoints/stand_v3b.onnx --out runs/torque.json
uv run --locked python -m sim2sim.position_hold --workers 8 --out runs/hold.json
uv run --locked python -m sim2sim.evaluate --policy checkpoints/stand_v3b.onnx --num-stand 0 --num-robust 0 --num-push 0 --num-diag 0 --num-supplementary 100 --require-complete --out runs/soft_contact.json
```

| 测试 | 回合 | 种子 |
|---|---|---|
| 耐久：标准条件 600 秒 | 20 | 5000–5019 |
| 力矩：静站 60 秒 | 20 | 0–19 |
| 力矩：100 N × 0.2 秒推力，与主评测同一批推力 | 100 | 0–99 |
| 定位辅助：5 种条件 × 有无定位，外加仅固定偏置 | 220 | 1000–1019 |
| 软接触：脚与球、球与地都变软 | 100 | 0–99 |

定位辅助用的是 `walk_v3b`，权重不变。控制程序在固定速度偏置上叠加定位反馈，使用仿真器给出的理想骨盆位置和朝向。另测只给固定偏置的情况。这些回合不计入站立策略的成绩。控制参数用种子 300–307 选定，是在修正观测错误之前选的，之后没有重新调整。

### 四向移动与脚底接触复查

```bash
for tag in walk_v2 walk_v3b; do
  uv run --locked python -m sim2sim.evaluate --policy checkpoints/$tag.onnx --out runs/directions_$tag.json --num-stand 0 --num-robust 0 --num-push 0 --num-diag 0 --num-walk 100 --require-complete
  uv run --locked python scripts/verify_eval.py --task directions --policy checkpoints/$tag.onnx --results runs/directions_$tag.json --require-current
  uv run --locked python -m sim2sim.compare results/directions_$tag.json runs/directions_$tag.json
done
uv run --locked python -m scripts.audit_feet --policy checkpoints/stand_v3b.onnx --out runs/feet.json
```

两份行走策略分别测试前后左右各 100 次，速度指令 0.2 m/s，每次 30 秒。脚底诊断是原生 CPU 上的独立短测，胶囊和角点分别比较抬高与禁用两种切换方式，每组 8 个种子、5 秒。仅统计同一只脚两组法向力分别超过 0.1 N 的物理步。它与训练前零动作预检的几何接触口径不同。

行走速度按每个时刻机身的朝向计算，表示骨盆沿指令方向的速度分量。机器人转身时，前进方向也会跟着变。

</details>

<details>
<summary>训练与验证的差异、脚底接触和逐步对拍</summary>

训练和验证都用 MuJoCo，下面列出实际使用的设置。

| | 训练（mjlab） | 验证（`sim2sim/`） |
|---|---|---|
| 物理引擎 | MuJoCo-Warp，GPU，单精度，4096 并行 | 原生 MuJoCo，CPU，双精度 |
| 控制代码 | mjlab 的观测/动作/电机管理器 | 独立实现，只用 `mujoco` + `onnxruntime` + `numpy` |
| 物理步长 | 5 ms | 2 ms |
| 电机 | 内置隐式位置伺服 | 每个物理步显式计算 PD 力矩并截断 |
| 求解器迭代 | 10 / 20 | 100 / 50 |
| 参数 | 域随机化 | 固定，逐项改变，部分设到训练范围之外（`sim2sim/conditions.py`） |
| 机器人模型 | mjlab 自带 G1 | 同一份导出模型；另加 Menagerie 的 G1 |

`MATCHED` 是对照组，沿用训练时的步长、关节控制和求解参数。`NOMINAL` 是标准组，采用上表右列的设置。两组都在原生 MuJoCo 上运行，一起改变了多项参数。下面的 CPU 对拍从同一状态出发，比较 mjlab 与原生程序的单步结果。

当前代码已重新启用角点，并排除了同侧膝部支架与脚底之间的碰撞。训练通过抬高 15 mm 切换接触几何，运动中仍可能短暂混触。原生验证明确关闭未选中的几何。新场景复测和旧场景历史数据分开统计。

另用训练模型和求解参数在原生 CPU 上做零动作落脚检查。两种脚底的前 0.5 秒都只有指定几何碰球。继续到 1.5 秒，角点模式在第 0.660 秒出现同脚两组几何同时碰球，胶囊模式在第 0.820 秒出现大腿碰球。这里按 5 ms 步末时间标记接触，接触在步初计算。详见 [训练模型测试](tests/test_train_env.py)。这个检查没有加载策略，不能用来推算训练中两组脚底同时碰球的频率。

### macOS 上核对训练端和部署端（可选，CPU）

普通评测不依赖 PyTorch。对拍另建环境，避免 macOS 锁定版 torch 2.16 缺少 `torch.jit.script`，以及新版 mjviser 引入另一套 MuJoCo 二进制依赖。此次使用真实 JIT，没有替换函数。这个环境直接调用它的 Python，运行 `uv run` 会重新同步依赖。

```bash
(
  set -e
  export UV_PROJECT_ENVIRONMENT="$PWD/.venv-parity"
  uv sync --locked --extra train --no-install-package mujoco-core --no-install-package torch --no-install-package mjviser
  uv pip install --no-deps --python "$UV_PROJECT_ENVIRONMENT/bin/python" torch==2.14.1 mjviser==0.0.14
  uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
  "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/parity_check.py --policy checkpoints/stand_v3b.onnx --steps 500 --device cpu --seed 0 --out runs/parity.json
  "$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q
)
```

对拍以 `G1-YogaBall-Stand` 的 5 毫秒设置为基准，选胶囊脚、零速度指令、关闭随机延迟。记录 500 个控制步，得到 499 对相邻状态。训练侧抬高备用角点，原生侧禁用。另用 [Linux GPU 训练环境与原生 CPU 做了两次对拍](results/linux/README.md)。单步误差小不能保证连续运行时轨迹重合，也没有覆盖行走指令。

</details>

<details>
<summary>在 Linux 上用 NVIDIA GPU 训练</summary>

只做评测可以跳过这节。Linux 训练使用独立的 `.venv-train`，普通评测仍用 `.venv`。从项目根目录安装并检查环境。

```bash
bash scripts/setup_train.sh
.venv-train/bin/python -m pytest -q
.venv-train/bin/python scripts/smoke_test.py --device cuda:0 --task G1-YogaBall-Stand --num-envs 64
```

训练依赖里的 mjviser 0.0.17 会带入 mujoco-core 4.2.0，覆盖 MuJoCo 3.16.0 的部分文件。脚本保留评测用的 `uv.lock` 和 Linux 的 PyTorch 2.14.1+cu130，安装训练环境时跳过这两个冲突包，单独安装 mjviser 0.0.14，再检查依赖和实际加载的引擎版本。请直接调用这个环境的 Python，`uv run --extra train` 会重新装入冲突包。SLURM 模板先运行 `scripts/setup_env.sbatch`，成功后再提交训练或对拍任务。

以下命令会启动新训练。复现已交付策略的结果无需运行。

```bash
.venv-train/bin/python -m mjlab.scripts.train G1-YogaBall-Stand --env.scene.num-envs 4096 --agent.run-name my_run
```

单块 RTX 4090/5090 上 6000 轮约需 40–80 分钟。ONNX 文件和 `.pt` 一起写在 `logs/rsl_rl/g1_yoga_ball/` 下。
`G1-YogaBall-Stand` 是站立任务；`G1-YogaBall-Walk` 接受 ±0.3 m/s 的平面速度指令和 ±0.3 rad/s 的转向指令。本版代码训练出的新策略与原有 v3b 的训练设置不同。预检逐环境追踪第一次重置前的几何接触并报告混触，不能保证整个训练只有一组脚底受力。

导出训练场景并逐项校验（会覆盖 `assets/scene_train/`）：

```bash
.venv-train/bin/python scripts/export_scene.py
```

逐步核对训练端和验证端。`--steps` 是控制步数（每步 20 ms），`--device` 是训练端运行的设备，默认 `cpu`，用 GPU 时写 `cuda:0`：

```bash
.venv-train/bin/python scripts/parity_check.py --policy checkpoints/stand_v3b.onnx --steps 500 --device cpu --out runs/parity.json
```

`scripts/*.sbatch` 是针对原 SLURM 集群的模板，需按站点配置调整。在集群上跑过 GPU 预检和逐步对照。新版脚本从启动训练到自动评测、录像的整套流程还没有在集群上完整跑过。训练期间 ONNX 每次保存都会被覆盖。`after_train.sh` 只支持未恢复训练的新作业，核对作业成功、最终迭代、导出时间和来源，再安排后续验证。它会提交新作业，复现本报告不用运行。

</details>

<details>
<summary>文件校验、历史数据与目录结构</summary>

uv 会自动安装 Python 3.12。主评测在 macOS（Apple M4）上完成，Linux 复测单独放在 [results/linux/](results/linux/README.md)。

从 GitHub 克隆或下载源码包后，用 `bash scripts/fetch_menagerie.sh` 获取第二份 G1 模型。

**配套交付包**　解压后进入 `g1-yoga-ball` 目录。包内另含第二份 G1 模型和 `SHA256SUMS`，可用 `shasum -a 256 -c SHA256SUMS` 校验。为缩小体积，交付包省略了历史版本的视频。

`fetch_menagerie.sh` 检查第二份 G1 模型的 XML、网格和许可文件，逐个核对 SHA-256。仅在缺少模型目录时从 GitHub 下载固定版本。v3b 快速抽查和完整评测都使用 `--require-complete`，缺少模型会终止。若省略此选项，默认评测会跳过 1 项稳健性和 3 项诊断，不能当作完整结果。轻量环境会跳过依赖 mjlab 的训练测试。

### 与早先版本的区别

`524da5e` 和 `a6278df` 是历史存档的标识，在当前仓库里可以比较两份记录。旧版验证程序读取的身体姿态和角速度晚一个物理步。定位辅助实验的指令历史也曾被最新值覆盖。
下列命令分别比较观测修正前后，以及保留同步观测并更新场景和部署代码前后。两次均使用同一台 macOS 机器对应的记录，成败有变化时退出码为 1。其他策略只将本次实际复测的部分计入当前结果。

```bash
uv run --locked python -m sim2sim.compare results/archive_524da5e/stand_v3b_macos.json results/archive_a6278df/stand_v3b.json
uv run --locked python -m sim2sim.compare results/archive_a6278df/stand_v3b.json results/stand_v3b.json
```

### 目录

```
src/g1_yoga_ball/   训练任务：环境配置、奖励/终止/随机化、PPO 配置（依赖 mjlab）
sim2sim/            原生 MuJoCo 部署与评测（不依赖 mjlab）
  ball.py feet.py     球和脚底接触模型，训练和验证共用同一份定义（训练侧和验证侧的切换方式不同）
  policy.py           读取 ONNX 及其元数据（关节顺序、PD 增益、默认姿态、动作缩放）
  sensing.py          在同一时刻读取全部传感器信号，不影响物理计算
  observation.py      按训练时的顺序和历史长度拼观测
  scene.py            加载模型，施加每个测试条件的物理设置
  rollout.py          单回合闭环：观测 → 策略 → PD 力矩 → 物理步进
  conditions.py       全部测试条件
  monitor.py          逐物理步记录异常（离球、非脚部接触、数值警告），不影响成败判定
  provenance.py       记录策略哈希、软件版本、平台和验证程序版本
  evaluate.py compare.py endurance.py actuator_diagnostics.py position_hold.py record.py play.py
scripts/            导出场景、对拍、训练曲线导出、SLURM 作业脚本
report/             报告生成器（数字全部读自 results/）
tests/              单元测试：uv run pytest
assets/scene_train/ 从训练环境导出的 MJCF 场景（验证端加载它）
```

</details>

## 参考

球上平衡的任务设定来自 [DrEureka](https://arxiv.org/abs/2406.01967)，没有用它的代码。项目基于 mjlab 的 G1 平地行走任务，改写了[训练任务](src/g1_yoga_ball/)和奖励，另写了 [MuJoCo 验证程序](sim2sim/)。PPO 使用 rsl_rl 的实现。

训练环境和基础奖励基于 mjlab（[Apache-2.0](licenses/mjlab-Apache-2.0.txt)）。训练场景与 MuJoCo Menagerie 版 G1 使用相同的 35 个 Unitree 网格文件，见 [Unitree 许可](licenses/Unitree-G1.txt) 和[文件清单](scripts/menagerie_g1.sha256)。

开发和复核用到了 Claude Code 和 OpenAI Codex，具体分工见报告末节。
