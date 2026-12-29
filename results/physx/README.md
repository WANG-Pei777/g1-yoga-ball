# G1 in Isaac Lab

Isaac Lab 2.3.2 and Isaac Sim 5.1.0 ran the unchanged `stand_v3b.onnx` policy. PhysX computed motion and contacts on the GPU. ONNX Runtime computed actions on the CPU. These 1,500 trials are separate from the 2,800 native MuJoCo trials.

## Recalculate the results

Run from the repository root. The first command verifies the files. The second counts completed trials and computes average standing time and mean maximum drift from saved episodes. Neither starts a simulation.

```bash
shasum -a 256 -c results/physx/SHA256SUMS
uv run --locked python -m report.physx
```

Each group uses seeds 0–99. For the main comparison, [Linux MuJoCo records](../linux/stand_v3b.json) supply the same initial poses and push directions as PhysX. Mean maximum drift without pushes was 4.67 m in MuJoCo and 3.19 m in PhysX. The 4.65 m in the project README covers all 200 standard Mac trials.

| Condition | PhysX passes | Native MuJoCo passes |
| --- | ---: | ---: |
| [Standard standing](main.json), 60 s | 100 | 100 |
| One 50 N push | 100 | 100 |
| One 100 N push | 97 | 100 |
| One 150 N push | 22 | 36 |
| [Corner contacts](corners.json), 100 N | 78 | 99 |
| [5 ms step and built-in drives](matched_5ms.json), 100 N | 89 | 100 |

The last two MuJoCo rows come from [200 additional Mac trials](native_push.json). To run them again, choose a new output path.

```bash
uv run --locked python -m scripts.physx.native_push --out runs/native_push.json
```

At 150 N, both engines passed in 15 pairs, only MuJoCo passed in 21, only PhysX passed in seven and both failed in 57. Starting from identical poses does not guarantee identical poses by the time the push arrives.

[Doubling the solver iterations](solver_32_8.json) kept the 100 N result at 97 passes but changed the failures from seeds 0, 1 and 40 to 21, 91 and 95. [Reducing the step to 1 ms](dt_1ms.json) gave 99 passes. Both changes, corner contacts and the 5 ms setup each passed 100/100 without pushes for 60 s. In all 100 corner trials, the ball stayed within 1 m of the start despite travelling 21.51 m on average.

In `main.json`, delaying joint targets by 20 ms and removing added rolling and spin resistance each gave 100/100 unforced passes. With policy output set to zero, joint control still held the default targets. All 100 trials failed within 10 s, averaging 0.83 s upright.

## Differences between the engines

- The [adapter](../../scripts/physx/code/evaluate_physx.py) reuses MuJoCo observation history and ONNX inference. Both update target angles every 20 ms and compute torques every 2 ms by default. Joints map by name. Checks for [capsules](check_capsules.json) and [corners](check_corners.json) compare joints, mass and kinematics across eight poses each. The momentum check uses 100 N for 0.1 s. The evaluation uses 0.2 s.
- PhysX contacts are stiffer. An [extra torque](../../scripts/physx/code/rolling.py) approximates rolling and spin resistance using the static weight of the robot and ball. It does not track actual contact force. Both simulations use a rigid ball, 90 cm across and 2.5 kg. Deformation and rebound remain unmeasured.
- The standard push starts at 5.000 s in PhysX and 5.002 s in native MuJoCo because of floating-point timing. Both apply force for 100 steps and observe until 15 s. A pelvis less than 45 cm above the ball's top or tilted more than 60° ends the trial. Both check every 20 ms. MuJoCo uses the previous physics step's pose and PhysX uses the current pose. PhysX estimates foot contact from geometric gaps. Contact duration does not determine success.
- Each matching NPZ file stores `trace` by time, episode and component. Episode order matches the JSON. Components give horizontal ball displacement in x and y and pelvis height relative to the ball centre, in metres. Samples start at 0.02 s and repeat every 0.1 s. Trim at each episode's `survival_time`. Use the 50 Hz JSON summaries for maxima. At 50 N, seed 83 reaches 0.997 m in the trace but 1.002 m in the full record.

## Run PhysX

The main Linux batch used an RTX 6000 Ada. The other four used an RTX 4090. Use an NVIDIA GPU and a separate Python environment with [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 2.3.2, Isaac Sim 5.1.0, NumPy and ONNX Runtime. The project's `uv sync` installs the native dependencies only. Run from the repository root. Set `ISAAC_PYTHON` to a compatible Python executable or Isaac Sim's python.sh. Skip this export if using the two archived models.

```bash
uv run --locked python scripts/physx/export_model.py --repo . --out runs/export
```

Platform rounding can change exported hashes. These commands use archived models and the recorded settings. I have not replayed the entire sequence in a fresh environment. The original run also disabled the online extension registry with `--kit_args=--/app/extensions/registryEnabled=false`. Each batch starts its own process. Use a fresh output directory.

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

Compare `episodes` by batch, condition and seed. Do not pool standing trials across batches. GPU model, solver settings and the layout of parallel environments can all affect outcomes. The [video runs](../../media/README.md) are separate.
