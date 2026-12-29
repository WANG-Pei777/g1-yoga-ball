# Linux 与 macOS 的复测结果

评测用的是提交 `568d944` 的策略、模型和原生 MuJoCo 程序。报告首页的 200 次标准站立取自 Mac。与 PhysX 比较时用的是 Linux 上前 100 个种子。Mac 和 Linux 都用 MuJoCo 3.16.0。Linux 为 x86_64，Python 3.12.15，ONNX Runtime 1.32.0，NumPy 2.5.5。

在仓库根目录执行以下命令。第一条校验存档和扫描脚本。比较程序退出码 1 代表有回合改变了成败或失败原因，可以用 `--out` 查看对应的条件和种子。

```bash
shasum -a 256 -c results/linux/SHA256SUMS
uv run --locked python -m sim2sim.compare results/stand_v3b.json results/linux/quick.json --subset
uv run --locked python scripts/verify_eval.py --task stand --policy checkpoints/stand_v3b.onnx --results results/linux/stand_v3b.json --require-current
uv run --locked python -m sim2sim.compare results/stand_v3b.json results/linux/stand_v3b.json
uv run --locked python -m sim2sim.compare results/v4/stand_v4_selected.json results/linux/stand_v4_selected.json
```

* 按 [README](../../README.md) 抽测的 122 个回合，成败和失败原因都一致。
* v3b 的 2,800 个回合成败都一致，包含上面的 122 个回合。比较程序报告一处差异，150 N 单推的种子 60 在两边都于第 6 秒失败。Mac 记录为骨盆过低，Linux 记录为倾斜超限。Mac 上的倾角也超过了 60°，程序先查高度，每次只记录一项原因。
* 标准组在两台电脑上各测 200 次。每次都站满了 60 秒，每次也都超出了 1 米范围。平均最远偏移是 Mac 4.65 米、Linux 4.66 米。逐对取绝对差再平均得到 0.15 米。14 项稳健性各 100/100，100 N 和 150 N 单推分别为 100/100 和 36/100。实际施力时长的分组计数也一致。
* v4 的 500 个回合有 1 次不同。150 N 单推，第 34 号种子在 Mac 上触发骨盆过低，在 Linux 上站到 15 秒。该组成功次数为 Mac 30 次，Linux 31 次。角点脚底组都站满 100 次，始终留在 1 米内的次数分别为 96 和 93。两边都站住的回合，球滚过的距离也可能不同。

第一次在 Linux 上跑完整评测时，分配了 24 个进程和 16 GiB 内存，出现内存不足并超时，只记录到进度 1,000/2,800。存档来自重新开始、完整跑完并通过核验的一次，使用 10 个进程，申请 24 GiB 内存。调度器记录的峰值内存为 `14718196K`（约 14 GiB），用时 36 分 05 秒。两次没有拼接。

## 固定延迟与受推

[扫描程序](../../scripts/delay_sweep.py)执行了 54 组测试，每组种子 0–99。三个文件按任务序号轮流分配，各有 1,800 条记录。每个条件下，各文件的回合数可能相差 1。因此合并时按条件和种子核对全部 5,400 条记录，直接数成功次数。扫描包含部分已有条件，同一种子也会重复使用，不能与主评测相加。

存档生成后，扫描脚本修正了用法示例，增加了分片编号检查。有效分片的参数和计算逻辑未改动。清单校验的是当前脚本。

在仓库根目录用下列命令重跑。每个输出文件都要求此前不存在。无需安装训练环境。

```bash
mkdir -p runs
for i in 0 1 2; do
  uv run --locked python -m scripts.delay_sweep --workers 4 --shard "$i" 3 --out "runs/delay_sweep_$i.json" || break
done
```

传感器延迟作用于身体角速度、重力方向、关节角和关节角速度。传感器每 2 毫秒采样，策略每 20 毫秒取一次对应时刻的读数。历史不足时用初始读数。目标延迟作用于策略发出的关节角目标，关节控制器仍每 2 毫秒按当前关节状态计算力矩。上一步动作和速度指令都不延迟。此次没有模拟时钟抖动、丢包或电机本地反馈滞后。

下表是 v3b 的部分结果。无推力时看能否站满 60 秒。单推测试在第 5 秒水平推 0.2 秒，看能否站到第 15 秒。每列都是 100 次。

| 关节目标晚多少 | 传感器晚多少 | 无推力 | 100 N | 150 N |
|---:|---:|---:|---:|---:|
| 0 ms | 0 ms | 100 | 100 | 36 |
| 10 ms | 0 ms | 100 | 100 | 31 |
| 20 ms | 0 ms | 100 | 94 | 18 |
| 10 ms | 10 ms | 100 | 95 | 19 |

无推力时，只延迟目标 32、36、38 和 40 毫秒，分别成功 100、65、4 和 0 次。只延迟传感器相同时间，分别成功 100、74、7 和 0 次。两端各延迟 20 毫秒时，v3b 为 0/100，v4 为 13/100。36 毫秒附近已经接近失稳边缘。换电脑重跑时，同一种子的成败可能改变，成功次数也会变。固定延迟下的变化不能推算真机的安全阈值。

## 用 GPU 核对单步结果

按[训练说明](../../REPRODUCE.md#训练)装好 Linux 环境后，在仓库根目录运行。此命令只做比较，不训练。

```bash
mkdir -p runs
.venv-train/bin/python scripts/parity_check.py --policy checkpoints/stand_v3b.onnx --steps 500 --device cuda:0 --seed 0 --out runs/parity_gpu.json
```

`parity_gpu.json` 是在干净检出目录用兼容环境运行的。`parity_gpu_repeat.json` 在应用训练安装脚本和跨平台测试修复后复跑，保留了原始的 `-dirty` 标记。两份记录都包含策略、单步比较程序、训练任务、场景、验证代码和锁文件的摘要。两次的实际版本均为 mjviser 0.0.14、PyTorch 2.14.1+cu130、MuJoCo-Warp 3.16.0。脚底为胶囊，零速度指令，训练端为 GPU，原生端为 CPU。每次 500 个控制步，得到 499 对相邻状态。独立运行时误差会累积，两次单步误差的最大值也有不同。

[GPU 预检记录](preflight_22ce271.txt)来自提交 `22ce271`。训练端零动作预检每 20 毫秒取一次几何接触样本，遇到首次重置即停止统计该环境。在一次 64 环境预检中，30 个角点环境共 1,083 个样本，有 64 个同时检测到两组几何接触球，41 个只检测到备用胶囊。另 34 个胶囊环境共 1,252 个样本，未发现这两种情况。统计以整台机器人为单位，没有区分左右脚，也没有量接触力。没有使用策略，不能据此估计训练时的受力比例。要复测请按[训练说明](../../REPRODUCE.md#训练)运行 GPU 预检。
