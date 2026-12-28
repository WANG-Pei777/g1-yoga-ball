# G1 on a Yoga Ball

Unitree G1 人形机器人在瑜伽球上保持平衡：用 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo-Warp，GPU）训练，
再用一套独立编写的原生 MuJoCo 程序做 sim2sim 验证。

交付策略能在球上保持平衡，但不能留在原地。全部结果来自仿真，没有上过真机。

- 报告（单文件，双击打开）：[`report/report.html`](report/report.html)
- 连续演示视频（60 秒）[站立五推](media/stand_v3b_demo.mp4) · [四向行走](media/walk_v2_demo.mp4)
- [150 N 单推失稳回放](media/stand_v3b_failure.mp4)从起步录到第 5.44 秒判负
- 主交付为 [`stand_v3b.onnx`](checkpoints/stand_v3b.onnx)。[v4 对照策略](checkpoints/stand_v4.onnx)和行走策略只用于实验
- 全部评测原始数据：[`results/`](results/README.md)（每个回合一条记录）

**为什么保留 v3b**　修正脚底接触后重训得到 v4。在同一台 Mac 的标准条件下，两版都 200/200 站满一分钟，球心平均最远偏移分别为 v3b 的 4.65 米和 v4 的 17.51 米。换成四角接触时，v4 有 96/100 次全程留在 1 米内，v3b 为 89/100。详见 [500 对回合的统计与复现](results/v4/README.md)。

**训练限制**　v3b 训练时角点碰撞未生效。当前代码已重新启用角点并排除同侧膝部支架与脚底碰撞。训练通过抬高 15 mm 切换接触几何，运动中仍可能短暂混触。原生验证明确关闭未选中的几何。新场景复测和旧场景历史数据分开统计。

### 本包的复测结果

| 检查 | 结果 |
|---|---|
| 标准站立，每回合上限 60 秒 | 200/200，平均 60.0 秒 |
| 改变 14 种条件 | 每种 100/100 |
| 单次水平推力，持续 0.2 秒 | 20 N·s 为 100/100，30 N·s 为 36/100，每回合共 15 秒 |
| 球的移动 | 平均 0.169 m/s，平均最远偏移 4.65 米，全程留在 1 米内 0/200 |
| 补测更软的脚与球、球与地接触 | 100/100，平均最远偏移 17.59 米 |
| 标准条件 10 分钟耐久 | 20/20，平均最远偏移 5.06 米，最大 5.86 米 |

旧 Linux 记录的 30 N·s 为 34/100，平均最远偏移 6.32 米。两者使用的观测时序和平台不同。保留同步观测后，在本机更新验证场景与部署代码，2,800 条主评测记录与同步版旧场景一致。评测早于本地整合提交，存档保留运行时的 Git 状态。复现依据见 [结果说明](results/README.md) 和包内 `SHA256SUMS`。

## 1. 只验证结果（不需要 GPU）

需要 macOS 或 Linux、[uv](https://docs.astral.sh/uv/) 和 git。uv 会自动安装 Python 3.12。当前结果是在 macOS（Apple M4）上得到的。
单文件报告下载到本地后可离线打开，包含视频和封面。首次安装 Python 依赖需要联网。请选择一种方式取得项目。

- **私有仓库**　有读取权限时，运行以下命令取得 `main` 并记录版本。通过 Git 克隆或下载 GitHub 自动生成的源码包后，还需用下方脚本获取第二份 G1 模型。

  ```bash
  git clone --branch main https://github.com/WANG-Pei777/g1-yoga-ball.git
  cd g1-yoga-ball
  git rev-parse HEAD
  ```

- **配套交付包**　解压后进入 `g1-yoga-ball` 目录。包内另含第二份 G1 模型和 `SHA256SUMS`，可用 `shasum -a 256 -c SHA256SUMS` 校验。为缩小体积，交付包省略了历史版本的视频。

两种方式都在项目根目录运行以下命令。请使用同一版本的代码、策略、评测记录和报告。

```bash
uv sync --locked
bash scripts/fetch_menagerie.sh
uv run --locked python -m pytest -q
```

`fetch_menagerie.sh` 检查第二份 G1 模型的 XML、网格和许可文件，逐个核对 SHA-256。仅在缺少模型目录时从 GitHub 下载固定版本。v3b 快速抽查和完整评测都使用 `--require-complete`，缺少模型会终止。若省略此选项，默认评测会跳过 1 项稳健性和 3 项诊断，不能当作完整结果。轻量环境会跳过依赖 mjlab 的训练测试。

### 快速抽查：122 回合

```bash
uv run --locked python -m sim2sim.evaluate --policy checkpoints/stand_v3b.onnx --num-stand 5 --num-robust 3 --num-push 10 --num-diag 0 --require-complete --out runs/quick.json
uv run --locked python -m sim2sim.compare results/stand_v3b.json runs/quick.json --subset
```

### v4 对照复测（可选，500 回合）

```bash
mkdir -p runs
uv run --locked python scripts/check_selected.py checkpoints/stand_v4.onnx runs/stand_v4_selected.json --workers 8
uv run --locked python -m sim2sim.compare results/v4/stand_v4_selected.json runs/stand_v4_selected.json
```

只跑标准、角点、100 N 和 150 N 单推四组。v3b 对应回合已包含在主评测内。相同平台可在比较命令后加 `--exact` 逐字段核验。报告生成时会核对两份策略、场景、验证程序、参数、回合数及种子。

### 完整评测：2,800 回合

```bash
uv run --locked python -m sim2sim.evaluate --policy checkpoints/stand_v3b.onnx --require-complete --out runs/check.json
uv run --locked python scripts/verify_eval.py --task stand --policy checkpoints/stand_v3b.onnx --results runs/check.json --require-current
uv run --locked python -m sim2sim.compare results/stand_v3b.json runs/check.json
```

主评测包含标准与对照各 200，14 项稳健性各 100，6 项诊断各 50，7 档推力各 100。条件间重复使用种子，2,800 次不能合并成一个通用成功率。评测耗时随负载变化。默认进程数等于 CPU 核数，可用 `--workers` 调整。新结果都写到 `runs/`，这个目录不进版本库，不会覆盖 `results/` 里的存档。

`compare` 先核对策略文件的 SHA-256、MuJoCo 版本和测试条件，任何一项不同就报错。然后按测试组、条件和种子逐回合配对，并说明两份结果是否来自同一版验证程序。
退出码 0 表示所有回合的成败和失败原因都一致，1 表示至少有一个回合变了。同一台电脑、同一版程序应该是 0。若系统和依赖版本也一致，可给比较命令追加 `--exact`，强制核对来源、环境和每个回合的所有记录字段。换平台后个别回合可能变化，成败一致时轨迹也可能不同；`mae` 是逐回合差值绝对值的平均。

### 耐久、力矩、定位辅助和软接触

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

定位辅助用的是 `walk_v3b`，权重不变。控制程序读取仿真器给出的理想位置和朝向，不计入站立策略的成绩。控制参数用种子 300–307 选定，是在修正观测错误之前选的，之后没有重新调整。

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

另用训练模型和求解参数在原生 CPU 上做零动作落脚检查。两种脚底的前 0.5 秒都只有指定几何碰球。继续到 1.5 秒，角点模式在第 0.660 秒出现同脚两组几何同时碰球，胶囊模式在第 0.820 秒出现大腿碰球。这里按 5 ms 步末时间标记接触，接触在步初计算。详见 [训练模型测试](tests/test_train_env.py)。这是一次无策略的倾倒过程，无法据此推断训练中的混触频率。

### 观看和录像

```bash
uv run --locked python -m sim2sim.play --policy checkpoints/stand_v3b.onnx
```

macOS 上看交互画面时，把 `python` 换成 `mjpython`。没有显示器的服务器录像前要设置 `export MUJOCO_GL=egl`（有 GPU）或 `osmesa`。以下命令录制两段一分钟的演示。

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

报告读取 [`report/report_config.json`](report/report_config.json) 列出的结果文件、三段视频和同名 JPEG 封面。封面分别取自站立第五次受推、失稳后仰和行走后退指令的画面，仅在播放前显示，不改变录像帧数和时长。

如需核对封面，可运行 `uv run --locked python scripts/extract_posters.py --out runs/posters`，从发布的 MP4 重新抽帧到新目录。脚本拒绝覆盖已有文件。报告默认使用 `media/` 下的封面。数据说明见 [`results/README.md`](results/README.md)。可用下列命令重建报告。

```bash
uv run --locked python -m report.build_report --out runs/report.html
```

不加 `--out` 会覆盖 `report/report.html`。要用新跑的结果，先修改配置里的路径。主评测、补测和行走必须使用相同的仿真核心，策略哈希逐项检查。历史组仅供前后对比。配置文件路径按仓库根目录解析。

### 与早先版本的区别

提交 `524da5e` 及更早的验证程序有两个错误：策略读到的身体姿态和角速度晚一个物理步；定位辅助实验的指令历史被最新值覆盖。
本包保留了两套完整的 v3b 站立历史对照。下列命令分别比较观测修正前后，以及保留同步观测并更新场景和部署代码前后。两次均使用同一台 macOS 机器对应的记录，成败有变化时退出码为 1。其他策略只将本次实际复测的部分计入当前结果。

```bash
uv run --locked python -m sim2sim.compare results/archive_524da5e/stand_v3b_macos.json results/archive_a6278df/stand_v3b.json
uv run --locked python -m sim2sim.compare results/archive_a6278df/stand_v3b.json results/stand_v3b.json
```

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

对拍以 `G1-YogaBall-Stand` 的 5 毫秒设置为基准，选胶囊脚、零速度指令、关闭随机延迟。记录 500 个控制步，得到 499 对相邻状态。训练侧抬高备用角点，原生侧禁用。单步误差小不能保证闭环轨迹重合，也不能证明 GPU 或有指令时一致。

## 2. 重新训练（需要 Linux 和 NVIDIA GPU）

验证不需要这一步。Linux 锁定的 PyTorch 为 2.14.1+cu130。训练依赖还会引入 mujoco-core 4.2，独立目录未在干净 Linux GPU 环境重测，请先核对实际加载的引擎版本。

```bash
uv sync --locked --extra train
uv run --locked --extra train python -c 'import mujoco, torch, mjlab; print(mujoco.__version__, torch.__version__); assert mujoco.mj_versionString() == "3.16.0" and callable(torch.jit.script)'
uv run --locked --extra train python scripts/smoke_test.py --device cuda:0 --task G1-YogaBall-Stand --num-envs 64
uv run --locked --extra train python -m mjlab.scripts.train G1-YogaBall-Stand --env.scene.num-envs 4096 --agent.run-name my_run
```

单块 RTX 4090/5090 上 6000 轮约需 40–80 分钟。ONNX 文件和 `.pt` 一起写在 `logs/rsl_rl/g1_yoga_ball/` 下。
`G1-YogaBall-Stand` 是站立任务；`G1-YogaBall-Walk` 接受 ±0.3 m/s 的平面速度指令和 ±0.3 rad/s 的转向指令。本版代码训练出的新策略与原有 v3b 的训练设置不同。预检逐环境追踪第一次重置前的几何接触并报告混触，不能保证整个训练只有一组脚底受力。

导出训练场景并逐项校验（会覆盖 `assets/scene_train/`）：

```bash
uv run --locked --extra train python scripts/export_scene.py
```

逐步核对训练端和验证端。`--steps` 是控制步数（每步 20 ms），`--device` 是训练端运行的设备，默认 `cpu`，用 GPU 时写 `cuda:0`：

```bash
uv run --locked --extra train python scripts/parity_check.py --policy checkpoints/stand_v3b.onnx --steps 500 --device cpu --out runs/parity.json
```

`scripts/*.sbatch` 是针对原 SLURM 集群的模板，需按站点配置调整。当前训练前检查和训练结束后校验流程仅在独立目录中改进，未在集群实跑。训练期间 ONNX 每次保存都会被覆盖。`after_train.sh` 只支持未恢复训练的新作业，核对作业成功、最终迭代、导出时间和来源，再安排后续验证。它会提交新作业，复现本报告不用运行。

## 3. 训练环境和验证环境的区别

两边同属 MuJoCo 家族，所以在验证端主动拉开差距：

| | 训练（mjlab） | 验证（`sim2sim/`） |
|---|---|---|
| 物理引擎 | MuJoCo-Warp，GPU，单精度，4096 并行 | 原生 MuJoCo，CPU，双精度 |
| 控制代码 | mjlab 的观测/动作/电机管理器 | 独立实现，只用 `mujoco` + `onnxruntime` + `numpy` |
| 物理步长 | 5 ms | 2 ms |
| 电机 | 内置隐式位置伺服 | 每个物理步显式计算 PD 力矩并截断 |
| 求解器迭代 | 10 / 20 | 100 / 50 |
| 参数 | 域随机化 | 固定，逐项改变，部分设到训练范围之外（`sim2sim/conditions.py`） |
| 机器人模型 | mjlab 自带 G1 | 同一份导出模型；另加 Menagerie 的 G1 |

`conditions.MATCHED` 是尽量复刻训练设置的对照组，用来区分「引擎差异」和「部署设置差异」。

## 4. 目录

```
src/g1_yoga_ball/   训练任务：环境配置、奖励/终止/随机化、PPO 配置（依赖 mjlab）
sim2sim/            原生 MuJoCo 部署与评测（不依赖 mjlab）
  ball.py feet.py     球和脚底接触模型，训练和验证共用同一份定义（训练侧和验证侧的切换方式不同，见顶部说明）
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

## 5. 参考与许可

- 任务设定参考 DrEureka（Ma et al., RSS 2024）；未使用其代码。
- 训练框架、G1 模型、基础奖励项来自 mjlab（[Apache-2.0](licenses/mjlab-Apache-2.0.txt)）；`assets/scene_train/` 中的网格文件随 mjlab 分发，原始来源为 Unitree。
- PPO 实现：rsl_rl。第二份验证模型取自 MuJoCo Menagerie 的 `unitree_g1`，按该目录的 [Unitree 许可](licenses/Unitree-G1.txt) 分发。固定提交及文件清单见 `scripts/fetch_menagerie.sh` 与 `scripts/menagerie_g1.sha256`。
- 开发过程使用了 Claude Code 和 OpenAI Codex，详见报告最后一节。
