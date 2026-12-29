# Linux and macOS replay

Both systems used the policy, model and native evaluator from `568d944` and MuJoCo 3.16.0. The report opens with 200 Mac trials. The PhysX comparison uses the first 100 Linux seeds. Linux ran on x86_64 with Python 3.12.15, ONNX Runtime 1.32.0 and NumPy 2.5.5.

Run from the project root. The first command checks the archive and sweep script. Exit code 1 from the comparison means an outcome or failure reason changed. Add `--out` with a path to inspect the conditions and seeds.

```bash
shasum -a 256 -c results/linux/SHA256SUMS
uv run --locked python -m sim2sim.compare results/stand_v3b.json results/linux/quick.json --subset
uv run --locked python scripts/verify_eval.py --task stand --policy checkpoints/stand_v3b.onnx --results results/linux/stand_v3b.json --require-current
uv run --locked python -m sim2sim.compare results/stand_v3b.json results/linux/stand_v3b.json
uv run --locked python -m sim2sim.compare results/v4/stand_v4_selected.json results/linux/stand_v4_selected.json
```

* All 122 trials from the [quick check](../../README.md) agreed on outcome and failure reason.
* All 2,800 v3b trials, including those 122, agreed on outcome. One failure reason differed. Seed 60 at 150 N failed at 6 s on both systems. The Mac recorded low pelvis height and Linux recorded excessive tilt. Tilt also exceeded 60° on the Mac. The code checks height first and records one reason.
* Both systems passed all 200 standard one-minute trials. The ball left the 1 m circle every time. Mean maximum drift was 4.65 m on Mac and 4.66 m on Linux. The mean absolute difference by pair was 0.15 m. Each of the 14 variations passed 100/100. The 100 N and 150 N groups passed 100/100 and 36/100 respectively. Counts by actual push duration also agreed.
* One of 500 v4 outcomes changed. At 150 N, seed 34 failed the height check on Mac but lasted 15 s on Linux. The group finished 30 times on Mac and 31 on Linux. Both finished 100/100 with corner contacts, staying within 1 m in 96 and 93 trials respectively. Matching outcomes can still hide different paths.

The first Linux attempt ran out of memory and timed out at 1,000/2,800 with 24 workers and 16 GiB. The archive contains a complete restart with 10 workers and 24 GiB requested. Peak memory was `14718196K` (about 14 GiB). The verified run took 36 min 05 s and includes no partial results from the first attempt.

## Fixed delays and pushes

The [sweep](../../scripts/delay_sweep.py) uses 54 settings and seeds 0–99. Round-robin assignment gives 1,800 records in each of three files. Individual groups can differ by one trial per file. Check all 5,400 condition and seed pairs and count successes directly. Some settings and seeds overlap the main run.

After the run, the script gained a corrected usage example and shard index checks. The parameters and calculations for valid shards stayed unchanged. The manifest checks the current script.

Run from the project root with fresh filenames. The evaluation environment is sufficient.

```bash
mkdir -p runs
for i in 0 1 2; do
  uv run --locked python -m scripts.delay_sweep --workers 4 --shard "$i" 3 --out "runs/delay_sweep_$i.json" || break
done
```

Sensor delay applies to angular velocity, gravity direction, joint angles and joint speeds. Measurements arrive every 2 ms. Every 20 ms the policy reads the requested historical sample or the initial sample if history is short. Target delay shifts commanded joint angles. Local PD feedback still uses current joint state every 2 ms. Previous actions and velocity commands stay current. The sweep omits clock jitter, dropped packets and local feedback lag.

Selected v3b results follow. Each cell counts passes out of 100. Unforced trials last 60 s. Push trials last 15 s with a 0.2 s horizontal push at 5 s.

| Target delay | Sensor delay | No push | 100 N | 150 N |
|---:|---:|---:|---:|---:|
| 0 ms | 0 ms | 100 | 100 | 36 |
| 10 ms | 0 ms | 100 | 100 | 31 |
| 20 ms | 0 ms | 100 | 94 | 18 |
| 10 ms | 10 ms | 100 | 95 | 19 |

Without pushes, target delays of 32, 36, 38 and 40 ms gave 100, 65, 4 and 0 passes. Sensor delays alone gave 100, 74, 7 and 0. With 20 ms on each side, v3b passed 0/100 and v4 passed 13/100. Near 36 ms, small changes can alter outcomes. Results can vary by platform. Fixed delays in simulation cannot establish hardware safety limits.

## GPU step comparison

Follow the [Linux training setup](../../REPRODUCE.md#training), then run this comparison from the project root. It does not train a policy.

```bash
mkdir -p runs
.venv-train/bin/python scripts/parity_check.py --policy checkpoints/stand_v3b.onnx --steps 500 --device cuda:0 --seed 0 --out runs/parity_gpu.json
```

`parity_gpu.json` came from a clean checkout. `parity_gpu_repeat.json` followed the training setup and cross-platform test fixes and retains the original `-dirty` flag. Both store hashes for the policy, comparison script, training task, scene, evaluator and lockfile. Both used mjviser 0.0.14, PyTorch 2.14.1+cu130 and MuJoCo-Warp 3.16.0. Each compared 499 adjacent pairs across 500 control steps with capsule feet and zero commands, using a GPU for training-side physics and a CPU for native MuJoCo. Maximum one-step errors differed. Errors can accumulate when the two simulations run independently.

The [GPU preflight](preflight_22ce271.txt) from `22ce271` samples geometric contacts every 20 ms with zero actions until each environment first resets. In 30 corner environments, 64 of 1,083 samples showed both sets touching the ball and 41 showed only the spare capsules. Neither occurred in 1,252 samples from 34 capsule environments. This counts contacts across the whole robot without separating feet or measuring force. No policy ran. The sample cannot estimate load sharing during training. See the [preflight instructions](../../REPRODUCE.md#training).
