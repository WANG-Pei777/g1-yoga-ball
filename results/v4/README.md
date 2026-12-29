# Comparing v3b and v4 from 500 matched starts

The default policy is `stand_v3b`. Both versions finished all 200 standard one-minute trials on the same Mac. The mean maximum distance from the start was 4.65 m for v3b and 17.51 m for v4.

With corner contacts, both policies kept the ball within 1 m throughout 85 of the same 100 starts. Only v4 succeeded in another 11 and only v3b in four. Each version uses one checkpoint, so training variability could contribute to the difference.

| Test | v3b finished | v4 finished | Finished within 1 m throughout (v3b, v4) |
|---|---:|---:|---:|
| Standard feet, 60 s | 200/200 | 200/200 | 0, 0 |
| Corner contacts, 60 s | 100/100 | 100/100 | 89, 96 |
| 20 N·s, 15 s | 100/100 | 99/100 | 26, 0 |
| 30 N·s, 15 s | 36/100 | 30/100 | 0, 0 |

The [comparison script](../../report/paired.py) selects 500 of the [2,800 v3b trials](../stand_v3b.json) and pairs them with [v4](stand_v4_selected.json) by group, condition and seed. Standard trials use seeds 0–199. Other groups use 0–99. With standard feet, a horizontal push of 100 or 150 N acts on the torso at 5 s for 0.2 s. Each seed fixes its direction. At 30 N·s only v3b passed in 28 pairs and only v4 passed in 22. This sample cannot establish which resists pushes better. Drift and speed include early failures. Spot checks reuse seeds and stay separate.

## Reproduce the comparison

Run from the project root. First compute the table from saved trials without starting a simulation.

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

To check the simulation, rerun v4 on a CPU using a new output filename.

```bash
bash scripts/fetch_menagerie.sh
mkdir -p runs
uv run --locked python scripts/check_selected.py checkpoints/stand_v4.onnx runs/stand_v4_selected.json --workers 8
uv run --locked python -m sim2sim.compare results/v4/stand_v4_selected.json runs/stand_v4_selected.json
```

Add `--exact` on the same platform with the same source and dependencies to compare all fields. The ordinary cross-platform comparison returns 1 for a changed outcome or failure reason. To build new pairs on another platform, repeat the [full v3b evaluation](../../REPRODUCE.md#standing) and pass both local paths to `load_pair`.

## Provenance

On 28 December 2026, Claude checked the training logs, final checkpoint and exported ONNX hash. Codex verified the received files and ran the Mac tests without re-exporting the checkpoint. The hashes below identify the supplied files. The result JSON stores scene and evaluation hashes under `code`.

```text
a41590505ec632b7259c36c288712c8d4efba83cea1fdafc921d98837aaf2e03  checkpoints/stand_v4.onnx
694624b78b7a0aae63b85ca73a21b17bc143053344ff23034366de3e4bfd20d8  scripts/check_selected.py
be45d2c0059806315fabe2238237cdde7dba5b3e9bf9e774e0844d153ad3606f  results/v4/stand_v4_selected.json
```

An earlier Linux run and the new Mac run both used MuJoCo 3.16.0. Platform and observation timing differed and the old source hashes were incomplete. Old v4 mean maximum drift was 17.01 m. It finished 100 trials at 20 N·s and 29 at 30 N·s. Eight outcomes and three additional failure reasons changed across 500 pairs. The earlier Linux v4 trial JSON is unavailable here, so those historical differences cannot be recalculated from this repository. The table excludes that run.
