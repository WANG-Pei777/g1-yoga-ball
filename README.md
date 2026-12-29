# Unitree G1 站瑜伽球

站立时，我给 G1 的速度指令一直是零。球一滚，它就得挪脚。在原生 MuJoCo 里不加推力测了 200 次，每次都站满一分钟，球心却没有一次能全程留在起点 1 米内。每次取球心离起点最远的距离，平均是 4.65 米。目前只做了仿真，还没上真机。

[![G1 在球上受推后调整脚步，点击看完整录像](media/stand_v3b_blender.jpg)](media/stand_v3b_blender.mp4)

第 52 秒是第五次受推。G1 的身体歪了一下，连挪几步才稳住。点击图片可以看完整的一分钟。画面用 Blender Cycles 渲染，镜头跟着球走。想看球实际滚了多远，可以看[原生 MuJoCo 录像](media/stand_v3b_demo.mp4)左上角的坐标。两段视频都用相同的起始姿势，从第 12 秒起每隔 10 秒推一次，每次 100 N，持续 0.2 秒。

[实验报告](report/report.html)内嵌了原始录像、失稳回放和球心轨迹。下载后用浏览器打开，断网也能看。

## 同一份策略在两个物理引擎里的表现

我用 [mjlab](https://github.com/mujocolab/mjlab) 和 MuJoCo-Warp 训练 G1，导出 [stand_v3b.onnx](checkpoints/stand_v3b.onnx)，再用[单独写的控制程序](sim2sim/rollout.py)在原生 MuJoCo 里测试。训练时每 5 毫秒算一步，测试时每 2 毫秒算一次关节力矩。后来又把这份策略放进 Isaac Lab，换用 PhysX，没有重新训练。

下表每组各测 100 次，起始姿势和推力方向按种子一一对应。单推组在第 5 秒水平推躯干 0.2 秒，站到第 15 秒算成功。开头的五次连推录像单独录制。

| 测试 | 原生 MuJoCo | Isaac Lab（PhysX） |
| --- | ---: | ---: |
| 不推，站满 60 秒 | 100/100 | 100/100 |
| 推一次，50 N | 100/100 | 100/100 |
| 推一次，100 N | 100/100 | 97/100 |
| 推一次，150 N | 36/100 | 22/100 |

150 N 组里，两边都站住的只有 15 对。[MuJoCo 第一回合](media/stand_v3b_failure.mp4)到第 5.44 秒就结束了，骨盆离球顶不足 45 厘米。另一种判负条件是骨盆倾斜超过 60°。

脚底怎么接触球面也影响结果。把脚底的胶囊形碰撞体换成四角接触点，再用 100 N 推一次，MuJoCo 站住了 99 次，PhysX 站住了 78 次。[逐回合记录和复算方法](results/physx/README.md)

MuJoCo 另有完整的[七档单推记录](results/README.md#单推的实际施力时长)。200 N 组有 11/100 次站住。300 N 和 400 N 两组里有 32 次提前失稳，没推满 0.2 秒，都算失败。

## 运行仿真

原生 MuJoCo 只需要 CPU。先装 Git 和 [uv](https://docs.astral.sh/uv/)，首次安装依赖需要联网。用配套压缩包时，解压后进入 `g1-yoga-ball`，从 `uv sync` 开始。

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

不打开窗口，抽测 122 个回合并对照存档。

```bash
uv run --locked python -m sim2sim.evaluate \
  --policy checkpoints/stand_v3b.onnx \
  --num-stand 5 --num-robust 3 --num-push 10 --num-diag 0 --workers 4 \
  --require-complete --out runs/quick.json
uv run --locked python -m sim2sim.compare \
  results/stand_v3b.json runs/quick.json --subset
```

本机输出为 `Compared 122, missing 2678, changed outcomes 0`。`missing` 是这次没选的回合。默认环境不装 mjlab，测试时会跳过训练模块。

用 `uv run --locked python -m report.physx` 可以从存档复算上面的跨引擎对照表。重新运行 PhysX 另需 NVIDIA GPU、Isaac Sim 5.1.0 和 Isaac Lab 2.3.2。

完整评测中，v3b 在 Mac 和 Linux 上的 2,800 个回合成败一致。有一回合两边都摔了，记录的原因不同，完整比较会返回 1。[逐回合对照](results/linux/README.md)

[复现实验](REPRODUCE.md)列出了完整评测、录像和训练命令。[原始记录](results/README.md)按实验分组。

## 为什么默认用 v3b

训练 v3b 时，原本想让一半环境用脚底四角着地。查了接触记录才发现，四角的碰撞体没有生效。修好后重新训练了 v4，两份策略都在修正后的场景里测过。

标准脚底下，两版各测 200 次，都站满了一分钟。v4 平均最远偏移 17.51 米，v3b 是 4.65 米。考虑到球会滚多远，我保留了 v3b。另用 v3b 把时长延到十分钟，20 次也都站满了。

换成四角着地，v4 有 96/100 次全程留在 1 米内，v3b 有 89/100 次。每版只测了一份训练结果，训练本身的随机性也会影响差距。[500 对测试记录](results/v4/README.md)

[行走录像](media/walk_v2_demo.mp4)用的是另一份策略 `walk_v2`。录像里依次给了向前、向左、向后和向右的指令。实际走的方向还有偏差。

## 真机还没测

在 Mac 上分别把传感器读数、关节目标延迟 20 毫秒，两组各 20 次都站满了。两处一起延迟，20 次都没站满，平均只站了 10.27 秒。[延迟实验](results/diagnostics/sensor_delay.json)

在 Linux 上把两处都延迟 20 毫秒，不加推力，v3b 站满一分钟的有 0/100 次，v4 有 13/100 次。[两版的延迟测试](results/linux/README.md#固定延迟与受推)

把关节摩擦调大、力矩上限调低，同时加上 2° 姿态误差和 20 毫秒目标延迟，再用 100 N 推一次，Linux 上站住了 67/100 次，Mac 上是 65/100 次。[这些参数](results/README.md#硬件敏感性补测)还没用真机校准。

100 N 单推组的[右膝峰值](results/torque_stand_v3b.json)是 116.6 N·m。模型上限是 139 N·m，[G1 EDU 公布的最大值](https://www.unitree.com/g1/)是 120 N·m。还要核对具体机型的关节配置，测量不同转速和温度下的出力。

两种仿真都把球当作刚体。真实瑜伽球踩下去会变形，形变和回弹还没测。每次测试都从球顶开始，没做自主上下球和跌落保护。

## 参考和分工

[DrEureka](https://arxiv.org/abs/2406.01967) 里做这个实验的是四足机器人 Go1。这里换成人形 G1，沿用[自由滚动的空心球设定](https://github.com/eureka-research/DrEureka/blob/1d4e00700423170717654516f4ef4b24cb0f3a84/globe_walking/go1_gym/envs/base/legged_robot_config.py#L391-L396)。G1 这组实验用直径 90 厘米、质量 2.5 公斤的球。[球的模型](sim2sim/ball.py)按薄球壳计算转动惯量。项目没用论文代码，也没用论文里的方法自动生成奖励。

[训练任务](src/g1_yoga_ball/)从 mjlab 的 G1 平地行走任务改起，加入瑜伽球，调整了起始姿势、奖励和失败条件。PPO 用 rsl_rl 的实现。[部署和评测程序](sim2sim/)负责读传感器、算关节力矩和记录每次测试的结果。站立策略只看身体和关节的状态、上一步动作和速度指令，读不到球心和起点的位置。

我确定任务目标和验收要求。推力档位和失稳阈值由 AI 协助拟定。

- Claude Code 协助编写训练任务、初版验证程序和 Isaac Lab 适配程序，修正脚底碰撞，做延迟、硬件误差和 Linux 复测，起草报告。
- OpenAI Codex 协助整合代码、检查控制逻辑，在 Mac 上补测，复算 PhysX 数据，录制并渲染视频，整理报告。

mjlab 采用 [Apache 2.0 许可](licenses/mjlab-Apache-2.0.txt)。两份 G1 模型共用 35 个 [Unitree 网格文件](scripts/menagerie_g1.sha256)，见 [Unitree 许可](licenses/Unitree-G1.txt)。
