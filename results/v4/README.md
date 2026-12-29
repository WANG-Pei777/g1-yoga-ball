# v3b 和 v4 在相同起点下的 500 对测试

默认使用 `stand_v3b`。在同一台 Mac 上用标准脚底测了 200 次，两版每次都站满 60 秒。球心离起点最远的距离，v3b 平均为 4.65 米，v4 为 17.51 米。

换成脚底四角着地，两版用同样的 100 组初始姿势测试。85 组里两版都能让球心全程留在起点 1 米内，另有 11 组只有 v4 做到，4 组只有 v3b 做到。每版只测了一份训练结果，训练本身的随机性也会影响差距。

| 测试 | v3b 站满 | v4 站满 | 站满且球心全程距起点 ≤ 1 米（v3b、v4 次数） |
|---|---:|---:|---:|
| 标准脚底，60 秒 | 200/200 | 200/200 | 0、0 |
| 角点脚底，60 秒 | 100/100 | 100/100 | 89、96 |
| 20 N·s，15 秒 | 100/100 | 99/100 | 26、0 |
| 30 N·s，15 秒 | 36/100 | 30/100 | 0、0 |

[配对程序](../../report/paired.py) 从 [v3b 主测](../stand_v3b.json) 的 2,800 回合中取出对应的 500 条，按测试组、条件和种子与 [v4 复测](stand_v4_selected.json) 逐条配对。标准组种子为 0–199，其余各组为 0–99。推力组用标准脚底，第 5 秒向上身施加一次 100 或 150 N 的水平力，持续 0.2 秒，同种子方向相同。30 N·s 下仅 v3b 站住 28 对，仅 v4 站住 22 对，样本不足以判定哪版更抗推。偏移和球速均值包含提前失败的回合。另做的抽查有重复种子，不合并计数。

## 复现

从项目根目录运行。先用存档重算配对表，不启动仿真。

```bash
uv sync --locked
uv run --locked python - <<'PY'
from pathlib import Path
from report.paired import load_pair
root = Path.cwd()
for row in load_pair(root, root / "results/stand_v3b.json", root / "results/v4/stand_v4_selected.json"):
    print(row)
PY
```

要核对仿真结果，在 CPU 上重跑 v4。请使用新的输出文件名。

```bash
bash scripts/fetch_menagerie.sh
mkdir -p runs
uv run --locked python scripts/check_selected.py checkpoints/stand_v4.onnx runs/stand_v4_selected.json --workers 8
uv run --locked python -m sim2sim.compare results/v4/stand_v4_selected.json runs/stand_v4_selected.json
```

同平台、同依赖和同源码时可在最后一行加 `--exact`，严格检查逐回合字段。跨平台复测请保留普通比较，成败或失败原因不同会返回退出码 1。要在另一平台重新配对，请同时按[站立评测](../../REPRODUCE.md#站立评测)重跑 v3b 完整评测，再把上面 `load_pair` 的两个路径换成本机生成的文件。

## 文件来源

2026 年 12 月 28 日，Claude 核对了训练日志、末次检查点和导出的 ONNX 指纹，Codex 核对收到的文件指纹并在 macOS 上完成上述复测。未在本机从训练检查点重新导出。下列 SHA-256 对应本包文件，场景及验证源码指纹见结果 JSON 的 `code` 字段。

```text
a41590505ec632b7259c36c288712c8d4efba83cea1fdafc921d98837aaf2e03  checkpoints/stand_v4.onnx
694624b78b7a0aae63b85ca73a21b17bc143053344ff23034366de3e4bfd20d8  scripts/check_selected.py
be45d2c0059806315fabe2238237cdde7dba5b3e9bf9e774e0844d153ad3606f  results/v4/stand_v4_selected.json
```

Linux 旧版和 macOS 新版都使用 MuJoCo 3.16.0，但平台和观测更新时序不同，旧版缺少完整源码指纹。旧版 v4 标准组平均最远偏移为 17.01 米，20 和 30 N·s 分别站满 100 和 29 次。与新版对应的 500 回合中，8 次成败改变，另 3 次仅失败原因改变。仓库没有收录这份 Linux 旧版 v4 的逐回合 JSON，无法仅凭本仓库重算这些历史差异。旧版结果不计入上表。
