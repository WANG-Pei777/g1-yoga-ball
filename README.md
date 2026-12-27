# G1 on a Yoga Ball

Unitree G1 人形机器人在瑜伽球上保持平衡：用 [mjlab](https://github.com/mujocolab/mjlab)（MuJoCo-Warp，GPU）训练，
再用一套独立编写的原生 MuJoCo 程序做 sim2sim 验证。

- 报告（单文件，双击打开）：[`report/report.html`](report/report.html)
- 演示视频（不剪辑）：[`media/`](media/)
- 交付的策略：[`checkpoints/stand_v3b.onnx`](checkpoints/)（站立）；`checkpoints/` 里还有此前各版和行走策略（ONNX，各约 1.6 MB）
- 全部评测原始数据：[`results/`](results/)（每个回合一条记录）

> **当前状态（2026-12-28）**：报告里写的“脚底接触随机化错误”已在训练代码中修复（角点球现在真的参与碰撞，
> `tests/test_train_env.py` 和训练前的 GPU 检查都确认每个环境只踩自己那组脚底）。
> 仓库里现有的策略和报告结果都是**修复前**训练的；修复后的重训（`stand_v4`、`walk_v4`）正在进行，
> 结果出来后会更新报告。修复同时重新导出了 `assets/scene_train/scene.xml`（多了脚底与膝部连杆支架的接触排除），
> 报告中的评测数字是用旧场景文件得到的。

## 1. 只验证结果（不需要 GPU，约 5 分钟上手）

验证程序 `sim2sim/` 不依赖 mjlab、PyTorch 或 GPU。

```bash
git clone https://github.com/WANG-Pei777/g1-yoga-ball.git && cd g1-yoga-ball
uv sync                      # 或: pip install mujoco onnxruntime numpy imageio[ffmpeg] pillow
```

实时观看（macOS 把 `python` 换成 `mjpython`）：

```bash
uv run python -m sim2sim.play --policy checkpoints/stand_v3b.onnx
```

录一段带推力的不剪辑视频（`--push 时刻:牛顿:方向角度`）：

```bash
uv run python -m sim2sim.record --policy checkpoints/stand_v3b.onnx --out media/check.mp4 --duration 60 --push 15:100:0 --push 30:100:90
```

重跑报告里的全部站立、稳健性、抗推测试（随机种子固定，结果应与 `results/stand_v3b.json` 一致，不同平台上个别回合可能有浮点差异；8 核 CPU 约 10–30 分钟，取决于 CPU 型号）：

```bash
uv run python -m sim2sim.evaluate --policy checkpoints/stand_v3b.onnx --out results/check.json
```

小样本快速检查：加 `--num-stand 20 --num-robust 10 --num-push 10 --num-diag 0`。

「换一份机器人模型文件」这一项需要先取 Menagerie 的 G1 模型（约 57 MB）；没有取的话评测会跳过这一项并给出提示：

```bash
bash scripts/fetch_menagerie.sh
```

报告里两段视频的录制命令：

```bash
uv run python -m sim2sim.record --policy checkpoints/stand_v3b.onnx --out media/stand_v3b_demo.mp4 --duration 60 \
  --push 12:100:0 --push 22:100:90 --push 32:100:180 --push 42:100:270 --push 52:100:45
uv run python -m sim2sim.record --policy checkpoints/walk_v2.onnx --out media/walk_v2_demo.mp4 --duration 60 --seed 1 \
  --command-at 8:0.2:0:0 --command-at 20:0:0.2:0 --command-at 32:-0.2:0:0 --command-at 44:0:-0.2:0 --command-at 54:0:0:0
```

无显示器的服务器上录视频需要 `export MUJOCO_GL=egl`（有 GPU）或 `osmesa`。

## 2. 重新训练（需要 NVIDIA GPU）

```bash
uv sync --extra train
uv run --extra train python scripts/smoke_test.py                     # 确认环境能跑
uv run --extra train python -m mjlab.scripts.train G1-YogaBall-Stand --env.scene.num-envs 4096 --agent.run-name my_run
```

单块 RTX 4090/5090 上 6000 轮 45–60 分钟。每 250 轮保存一次，ONNX 文件和 `.pt` 一起写在
`logs/rsl_rl/g1_yoga_ball/<时间>_my_run/`。两个任务：

| 任务 ID | 说明 |
|---|---|
| `G1-YogaBall-Stand` | 原地站立（速度指令恒为 0） |
| `G1-YogaBall-Walk` | 接受 ±0.3 m/s 的平面速度指令和 ±0.3 rad/s 的转向指令 |

训练完成后的完整流程：

```bash
uv run --extra train python scripts/export_scene.py                   # 导出训练场景并逐项校验
uv run --extra train python scripts/parity_check.py --policy <policy.onnx> --out results/parity.json
uv run python -m sim2sim.evaluate --policy <policy.onnx> --out results/<tag>.json
uv run python -m report.build_report                                  # 重新生成报告
```

`scripts/*.sbatch` 是在 SLURM 集群上跑以上步骤用的作业脚本。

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
  ball.py feet.py     球和脚底接触模型，训练和验证共用同一份定义（脚底随机化的错误已修，见下方“当前状态”）
  policy.py           读取 ONNX 及其元数据（关节顺序、PD 增益、默认姿态、动作缩放）
  observation.py      按训练时的顺序和历史长度拼观测
  scene.py            加载模型，施加每个测试条件的物理设置
  rollout.py          单回合闭环：观测 → 策略 → PD 力矩 → 物理步进
  conditions.py       全部测试条件
  evaluate.py record.py play.py
scripts/            导出场景、对拍、训练曲线导出、SLURM 作业脚本
report/             报告生成器（数字全部读自 results/）
tests/              单元测试：uv run pytest
assets/scene_train/ 从训练环境导出的 MJCF 场景（验证端加载它）
```

## 5. 参考与许可

- 任务设定参考 DrEureka（Ma et al., RSS 2024）；未使用其代码。
- 训练框架、G1 模型、基础奖励项来自 mjlab（Apache-2.0）；`assets/scene_train/` 中的网格文件随 mjlab 分发，原始来源为 Unitree。
- PPO 实现：rsl_rl。第二份验证模型：MuJoCo Menagerie（Apache-2.0，运行时下载，不随仓库分发）。
- 开发过程使用了 Claude Code，详见报告最后一节。
