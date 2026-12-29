# G1 在 Isaac Lab 里的表现

用训练好的 `stand_v3b.onnx` 在 Isaac Lab 2.3.2 和 Isaac Sim 5.1.0 里运行。PhysX 在 GPU 上计算运动和接触，ONNX Runtime 在 CPU 上计算动作。这 1,500 个回合单独统计，不计入原生 MuJoCo 的 2,800 个回合。

## 从存档复算

在仓库根目录运行。第一条命令检查文件，第二条从每个回合的记录重新统计站满次数、平均站立时间和平均最远偏移。两条命令都不运行仿真。

```bash
shasum -a 256 -c results/physx/SHA256SUMS
uv run --locked python -m report.physx
```

每组用种子 0 到 99。主测的原生 MuJoCo 对照取自 [Linux 存档](../linux/stand_v3b.json)。按种子配对，起始姿态和推力方向相同。两边都不推时，平均最远偏移分别为 MuJoCo 4.67 米、PhysX 3.19 米。README 开头的 4.65 米是 Mac 上全部 200 次的均值。

| 条件 | PhysX 站满次数 | 原生 MuJoCo 站满次数 |
| --- | ---: | ---: |
| [标准站立](main.json)，60 秒 | 100 | 100 |
| 50 N 单推 | 100 | 100 |
| 100 N 单推 | 97 | 100 |
| 150 N 单推 | 22 | 36 |
| [四角脚底](corners.json)，100 N 单推 | 78 | 99 |
| [5 毫秒步长和内置驱动](matched_5ms.json)，100 N 单推 | 89 | 100 |

后两行的 MuJoCo 对照在 Mac 上[另测 200 次](native_push.json)。以下命令会新建结果文件。

```bash
uv run --locked python -m scripts.physx.native_push --out runs/native_push.json
```

150 N 组有 15 对都站住，21 对只有 MuJoCo 站住，7 对只有 PhysX 站住，57 对都倒了。相同初始姿态不能保证受推时两边姿态相同。

[迭代次数加倍](solver_32_8.json)后，100 N 单推仍有 97 次站住，失败的种子从 0、1、40 换成了 21、91、95。[步长减到 1 毫秒](dt_1ms.json)后有 99 次站住。这两组以及四角脚底、5 毫秒组的不推测试，各有 100 次站满 60 秒。四角脚底的 100 次全程都在起点 1 米内，球心平均累计走了 21.51 米。

`main.json` 另有三组。只延迟关节目标 20 毫秒、取消球的附加滚动和自旋阻力，各有 100 次站满一分钟。关闭策略后仍有默认站姿的关节控制，100 次都在 10 秒内失稳，平均站了 0.83 秒。

## 哪些条件没法完全对齐

- [适配程序](../../scripts/physx/code/evaluate_physx.py)沿用 MuJoCo 程序的观测历史和 ONNX 推理。两边都每 20 毫秒更新目标角度，标准设置下每 2 毫秒计算一次力矩。关节顺序不同，按名字映射。[胶囊脚底](check_capsules.json)和[四角脚底](check_corners.json)各用 8 组姿态检查关节、质量和运动学。检查程序用 100 N 推 0.1 秒核对动量，正式单推持续 0.2 秒。
- PhysX 接触较硬。球与地面的滚动和自旋阻力由[附加力矩](../../scripts/physx/code/rolling.py)近似，按机器人和球的总重量计算，不随实际接触力变化。两边都是直径 90 厘米、质量 2.5 公斤的刚性球。没有测过真球的形变和回弹。
- 标准单推在 PhysX 从 5.000 秒开始，原生 MuJoCo 因浮点计时从 5.002 秒开始，均施力 100 步，观察至 15 秒。骨盆离球顶不足 45 厘米或倾角超过 60° 判负。两边每 20 毫秒检查一次，MuJoCo 用前一物理步的姿态，PhysX 用当前姿态。PhysX 按几何间隙估计脚底接触，未用接触时长判定成败。
- 同名 NPZ 中的 `trace` 按时间、回合、分量排列。回合顺序与 JSON 的 `episodes` 相同，三个分量是球心水平位移 x、y 和骨盆相对球心的高度，单位为米。从 0.02 秒起每 0.1 秒存一帧，使用时截到各自的 `survival_time`。最大偏移取 JSON 的 50 Hz 记录。50 N 组种子 83 按轨迹只能看到 0.997 米，实际记录为 1.002 米。

## 重新运行 PhysX

本次在 Linux 上用 RTX 6000 Ada 做主测，RTX 4090 跑其余四批。另备 NVIDIA GPU 和已装好 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 2.3.2、Isaac Sim 5.1.0、NumPy、ONNX Runtime 的环境。项目的 `uv sync` 只安装原生评测依赖。以下命令从仓库根目录执行，`ISAAC_PYTHON` 指向能导入上述组件的 Python 或 Isaac Sim 的 python.sh。用存档的两个模型可省去导出步骤。

```bash
uv run --locked python scripts/physx/export_model.py --repo . --out runs/export
```

重新导出时不同平台的浮点舍入可能改变文件摘要。下面的命令用存档模型。我按这次评测的实际参数整理了命令，还没在新环境里逐条重跑。实际评测还用 `--kit_args=--/app/extensions/registryEnabled=false` 关闭了在线扩展库。运行前请设置 `ISAAC_PYTHON`。每批会启动独立的仿真进程，输出目录应为空。

```bash
set -eu
: "${ISAAC_PYTHON:?Set ISAAC_PYTHON first}"
export PYTHONPATH="$PWD:$PWD/scripts/physx/code${PYTHONPATH:+:$PYTHONPATH}"
code="$PWD/scripts/physx/code"
model="$PWD/results/physx/model"
out="$PWD/runs/physx"
mkdir -p runs
mkdir "$out"
for foot in capsules corners; do
  "$ISAAC_PYTHON" "$code/check_model.py" --headless --device cuda:0 \
    --model "$model/$foot.json" --out "$out/check_$foot.json"
done
run_physx() {
  batch="$1"
  foot="$2"
  shift 2
  "$ISAAC_PYTHON" "$code/evaluate_physx.py" --headless --device cuda:0 \
    --policy "$PWD/checkpoints/stand_v3b.onnx" --n 100 \
    --model "$model/$foot.json" --out "$out/$batch.json" "$@"
}
run_physx main capsules --conditions stand no_rolling_resistance action_delay_20ms push_50N push_100N push_150N no_policy
run_physx matched_5ms capsules --conditions stand push_100N --dt 0.005 --implicit
run_physx corners corners --conditions stand push_100N
run_physx solver_32_8 capsules --conditions stand push_100N --solver 32 8
run_physx dt_1ms capsules --conditions stand push_100N --dt 0.001
```

比较时按批次、条件和种子看 `episodes`，不要把不同批次的站立次数加在一起当作同一组。GPU、求解设置和并行环境的布局都可能影响结果。
