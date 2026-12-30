# Reproducing the G1 balance tests

Follow the [setup instructions](README.md#run-the-simulation) first. Run all commands from the project root. Native MuJoCo and analysis of the archived results only require a CPU. [Isaac Lab setup and commands](results/physx/README.md) are separate.

```bash
mkdir -p runs
```

The [one-minute video](media/stand_v3b_blender.mp4) follows one continuous simulation with the standard settings and seed 0. The commands below record native MuJoCo footage with coordinates and push arrows. The Blender replay samples the same setup at 30 fps. The camera pulls back and follows the ball. Both play at normal speed.

Save results under `runs/`. Choose a fresh output name each time so you can compare runs.

## Platform

I used an Apple M4. The pinned ONNX Runtime supports Apple silicon on macOS 14 or later. Linux requires glibc 2.28 or newer on x86_64 or aarch64.

## Standing

### All 2,800 v3b trials

```bash
uv run --locked python -m sim2sim.evaluate --policy checkpoints/stand_v3b.onnx --workers 4 --require-complete --out runs/check.json
uv run --locked python scripts/verify_eval.py --task stand --policy checkpoints/stand_v3b.onnx --results runs/check.json --require-current
uv run --locked python -m sim2sim.compare results/stand_v3b.json runs/check.json
```

The standard and training-matched groups each contain 200 trials. Another 14 variations have 100 trials each, six diagnostics have 50 each and seven push levels have 100 each. Some conditions share starting states. Compare rates within each group.

Start with `--workers 4` if memory is tight. The default uses the reported CPU count, which can exhaust container memory. The Linux run took about 36 minutes with 10 workers and 24 GiB requested. The [CPU job template](scripts/evaluate_cpu.sbatch) uses those settings.

`compare` checks the policy SHA-256, MuJoCo version and test settings. It then pairs trials by group, condition and seed and reports whether both runs used the same evaluator.
Exit code 0 means all paired outcomes and failure reasons agree. Code 1 indicates a difference. Code 2 indicates incompatible files, settings or coverage. On the same platform with matching dependencies, add `--exact` to check the source, environment and every recorded field. A strict mismatch also returns 1. Trajectories can differ across platforms even when the outcomes agree. `mae` is the mean absolute difference across paired trials.

### Optional v4 comparison

```bash
mkdir -p runs
uv run --locked python scripts/check_selected.py checkpoints/stand_v4.onnx runs/stand_v4_selected.json --workers 8
uv run --locked python -m sim2sim.compare results/v4/stand_v4_selected.json runs/stand_v4_selected.json
```

The 500 trials cover standard standing, corner contacts and single pushes of 100 N and 150 N. The corresponding v3b trials already belong to the main evaluation. On the same platform, `--exact` also checks individual fields and the sampling script hash. The report checks both policies, the scene, evaluator, settings, counts and seeds.

### v3b on macOS

| Test | Result |
|---|---|
| Standard, 60 s per trial | 200/200, mean 60.0 s |
| 14 changes to the model or controller | 100/100 in each group. Reducing joint stiffness and damping by 20% raised mean maximum drift to 11.11 m. |
| One horizontal push for 0.2 s, 15 s per trial | 100/100 at 20 N·s and 36/100 at 30 N·s |
| Ball motion | Mean speed 0.169 m/s, mean maximum drift 4.65 m, within 1 m throughout in 0/200 trials |
| Softer contact at both the feet and floor | 100/100, mean maximum drift 17.59 m |
| Ten minutes under standard conditions | 20/20, mean maximum drift 5.06 m, worst case 5.86 m |

These results come from the M4. An older Linux run used different sensor timing and recorded 34/100 at 30 N·s and 6.32 m mean maximum drift under standard conditions.

Once the sensor timing was corrected on the Mac, updating the scene and deployment code left all 2,800 trial records unchanged. The archived Git status predates the integration commit. See [source verification](results/README.md). The project ZIP also includes `SHA256SUMS`.

## Record video and build the report

```bash
uv run --locked python -m sim2sim.play --policy checkpoints/stand_v3b.onnx
```

For the viewer on macOS use `mjpython` instead of `python`. On a headless server set `MUJOCO_GL=egl` for GPU rendering or `MUJOCO_GL=osmesa` for software rendering. Record to a filesystem that supports hard links, such as APFS or ext4. Saving directly to exFAT fails. Each command records one minute.

```bash
uv run --locked python -m sim2sim.record --policy checkpoints/stand_v3b.onnx --out runs/stand_v3b_demo.mp4 --duration 60 --require-full-duration --push 12:100:0 --push 22:100:90 --push 32:100:180 --push 42:100:270 --push 52:100:45
uv run --locked python -m sim2sim.record --policy checkpoints/walk_v2.onnx --out runs/walk_v2_demo.mp4 --duration 60 --require-full-duration --seed 1 --command-at 8:0.2:0:0 --command-at 20:0:0.2:0 --command-at 32:-0.2:0:0 --command-at 44:0:-0.2:0 --command-at 54:0:0:0
```

Each `--push` takes `seconds:newtons:degrees`. The recorder samples at 30 fps and includes both endpoints, giving 1,801 frames over 60 seconds. It refuses to overwrite files. To make compact copies of the native recordings while keeping every frame, run the following loop. The report uses separate Blender replays.

```bash
for tag in stand_v3b walk_v2; do
  uv run --locked python -c 'import imageio_ffmpeg,subprocess,sys; subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-n","-i",sys.argv[1],"-vf","scale=960:540","-an","-c:v","libx264","-crf","30","-preset","medium","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",sys.argv[2]],check=True)' runs/${tag}_demo.mp4 runs/${tag}_demo_small.mp4
done
```

### Replay the first failure at 150 N

The angle below comes from the first trial in the 150 N group. The trial had a 15 s limit but ended at 5.44 s with `fell_off_ball`. The report uses a Blender replay of the same 164 sampled poses. This replay adds no trials to the count.

```bash
mkdir -p runs
uv run --locked python -m sim2sim.record --policy checkpoints/stand_v3b.onnx --condition nominal --seed 0 --duration 15 --push 5:150:6.008544838966494 --title 'G1 stand_v3b | 150 N push | seed 0 | failure replay, uncut' --out runs/stand_v3b_failure.mp4
ff=$(uv run --locked python -c 'import imageio_ffmpeg as ff; print(ff.get_ffmpeg_exe())')
"$ff" -nostdin -n -xerror -loglevel error -i runs/stand_v3b_failure.mp4 -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p -movflags +faststart -an runs/stand_v3b_failure_small.mp4
```

### Report inputs

[Report configuration](report/report_config.json) lists the records and four Blender replays. See [recording notes](media/README.md) for the relationship to the native videos. Each video has a matching JPEG poster. The build also checks eight JSON files and the delay script against the [Linux manifest](results/linux/SHA256SUMS). The posters show the fifth push, a backward fall, the paired push and a backward command. They only appear before playback.

Run `uv run --locked python scripts/extract_posters.py --out runs/posters` to extract the posters again. Use a fresh directory. The report reads the posters in `media/` by default. See the [data index](results/README.md). To rebuild the report, run the following command.

```bash
uv run --locked python -m report.build_report --out runs/report.html
```

Without `--out`, the builder writes `report/report.html`. Git ignores this local copy. The test suite rebuilds the report and checks its SHA-256 digest against the version linked in the README.

Keep the supplied configuration because the text uses the Mac results. Compare new files with `sim2sim.compare`. Substituting other JSON files can fail the consistency checks. Standing, supplementary tests and walking must use the same simulation core. Walking A is `walk_v2.onnx` and B is `walk_v3b.onnx`. The builder checks policy names and model hashes and rejects duplicate walking data. Historical groups serve only as references.

## Additional experiments

See the [Linux replay](results/linux/README.md) for 5,400 delay trials and [hardware sensitivity](results/README.md#hardware-sensitivity) for the combined friction, torque, attitude and delay test.

### Delaying sensor readings and joint targets

```bash
uv run --locked python -m scripts.check_sensor_delay --out runs/sensor_delay.json
```

The four groups use seeds 0–19, no push and a 60 s limit. They test no extra delay, delayed targets, delayed sensors and both delays. Each delay lasts one 20 ms control cycle. The policy runs at 50 Hz. The joint controller still reads current angles and speeds at 500 Hz. Previous actions and velocity commands use local history.

The first two groups are checked field by field against 40 corresponding trials. See `reference.different_rows` for differences. All four groups stay outside the main count. Choose a new filename for each run.

### Other checks

```bash
uv run --locked python -m sim2sim.endurance --policy checkpoints/stand_v3b.onnx --out runs/endurance.json
uv run --locked python -m sim2sim.actuator_diagnostics --policy checkpoints/stand_v3b.onnx --out runs/torque.json
uv run --locked python -m sim2sim.position_hold --workers 8 --out runs/hold.json
uv run --locked python -m sim2sim.evaluate --policy checkpoints/stand_v3b.onnx --num-stand 0 --num-robust 0 --num-push 0 --num-diag 0 --num-supplementary 100 --require-complete --out runs/soft_contact.json
```

| Test | Trials | Seeds |
|---|---|---|
| Stand for 600 s under standard conditions | 20 | 5000–5019 |
| Joint torques during 60 s of standing | 20 | 0–19 |
| Joint torques during one 100 N push for 0.2 s in the original direction | 100 | 0–99 |
| With and without position feedback in five settings, plus a fixed offset control | 220 | 1000–1019 |
| Softer foot–ball and ball–floor contacts | 100 | 0–99 |

The position controller adds feedback to a fixed velocity offset for the unchanged `walk_v3b` policy. It reads the simulator's exact pelvis position and heading. A separate control uses only the offset. These tests do not count towards the standing results. I chose the gains on seeds 300–307 before the observation fix and left them unchanged afterwards.

### Direction tracking and foot contacts

```bash
for tag in walk_v2 walk_v3b; do
  uv run --locked python -m sim2sim.evaluate --policy checkpoints/$tag.onnx --out runs/directions_$tag.json --num-stand 0 --num-robust 0 --num-push 0 --num-diag 0 --num-walk 100 --require-complete
  uv run --locked python scripts/verify_eval.py --task directions --policy checkpoints/$tag.onnx --results runs/directions_$tag.json --require-current
  uv run --locked python -m sim2sim.compare results/directions_$tag.json runs/directions_$tag.json
done
uv run --locked python -m scripts.audit_feet --policy checkpoints/stand_v3b.onnx --out runs/feet.json
```

Each walking policy receives four directions, 100 trials per direction, at 0.2 m/s for 30 s. In the CPU foot test, native MuJoCo compares lifting and disabling unused collision shapes for both foot designs. Each group runs eight seeds for 5 s. A mixed contact requires both sets on the same foot to carry more than 0.1 N of normal force in one physics step. The zero-action preflight only checks geometry.

The reported walking speed projects pelvis velocity onto the command direction in the current body frame. Forward turns with the robot.

## Training and deployment

The table compares mjlab with native MuJoCo. A third test uses PhysX in Isaac Lab. Both deployment programs share observation history and ONNX inference code but use separate physics and joint control implementations.

| Setting | Training in mjlab | Native evaluation in `sim2sim/` |
|---|---|---|
| Physics | MuJoCo-Warp, GPU, single precision, 4,096 parallel environments | MuJoCo, CPU, double precision |
| Controller | mjlab observation, action and actuator managers | Independent loop using mujoco, onnxruntime and numpy |
| Physics step | 5 ms | 2 ms |
| Actuation | Implicit position drive | Explicit PD torque each step, clipped to joint limits |
| Solver iterations | 10 / 20 | 100 / 50 |
| Parameters | Domain randomisation | Fixed per test, sometimes outside training ranges, see `sim2sim/conditions.py` |
| Robot | mjlab G1 | Exported training model and an additional Menagerie G1 |

In native MuJoCo, `MATCHED` uses the training timestep, drives and solver settings. `NOMINAL` uses the right column. This changes several variables at once. To isolate controller differences, advance both programs by one control cycle from the same CPU state.

The current training code enables the corner shapes and excludes contact between each sole and its knee bracket. Training lifts unused shapes by 15 mm, so both sets can still touch the ball. Native evaluation disables the unused set. The report separates old and new scenes.

In a [zero-action CPU check](tests/test_train_env.py) with training solver settings, only the selected foot shapes touched the ball in the first 0.5 s. Continuing to 1.5 s revealed mixed contacts on one foot at 0.660 s in corner mode and thigh contact at 0.820 s in capsule mode. Times mark the end of a 5 ms step. Contacts are computed at its start. This test cannot estimate contact frequency during training.

### Optional CPU comparison on macOS

Use a separate environment for PyTorch. The locked macOS torch 2.16 lacks `torch.jit.script`, and newer mjviser versions pull in another MuJoCo binary. Call this environment's Python directly to prevent uv from resyncing it.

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

This comparison uses the 5 ms settings for `G1-YogaBall-Stand`, capsule feet, zero velocity and no random delays. It records 500 control steps for 499 adjacent state pairs. Training lifts unused corners and native MuJoCo disables them. See also [two Linux GPU comparisons](results/linux/README.md). Small one-step errors do not guarantee matching trajectories. Walking commands were outside this test.

## Training

Skip this section to evaluate existing policies. Linux training uses `.venv-train` alongside the standard `.venv`. Run the setup and preflight from the project root.

```bash
bash scripts/setup_train.sh
.venv-train/bin/python -m pytest -q
.venv-train/bin/python scripts/smoke_test.py --device cuda:0 --task G1-YogaBall-Stand --num-envs 64
```

mjviser 0.0.17 installs mujoco-core 4.2.0 over some MuJoCo 3.16.0 files. The setup script keeps the evaluation lock and Linux PyTorch 2.14.1+cu130, skips those two conflicting packages, installs mjviser 0.0.14 separately and checks dependencies and the loaded engine. Use this environment's Python directly. Running `uv run --extra train` reinstalls the conflict. With Slurm, wait for `scripts/setup_env.sbatch` to succeed before submitting training or parity jobs.

The next command starts training. Skip it when replaying the supplied policies.

```bash
.venv-train/bin/python -m mjlab.scripts.train G1-YogaBall-Stand --env.scene.num-envs 4096 --agent.run-name my_run
```

On one RTX 4090 or 5090, 6,000 iterations took about 40–80 minutes. The ONNX file and PyTorch checkpoints go to `logs/rsl_rl/g1_yoga_ball/`.
`G1-YogaBall-Stand` trains balance. `G1-YogaBall-Walk` takes planar speed commands up to ±0.3 m/s and yaw rates up to ±0.3 rad/s. The current training settings differ from those used for v3b. The preflight checks each environment for mixed contacts until the first reset. It cannot rule them out later.

Exporting and checking the training scene replaces `assets/scene_train/`.

```bash
.venv-train/bin/python scripts/export_scene.py
```

For step comparisons, `--steps` counts 20 ms control cycles. Set `--device` to `cuda:0` for GPU training-side execution. The default is `cpu`.

```bash
.venv-train/bin/python scripts/parity_check.py --policy checkpoints/stand_v3b.onnx --steps 500 --device cpu --out runs/parity.json
```

Adapt the Slurm templates in `scripts/` to the local cluster. The GPU preflight and parity check have run on the cluster. The revised training-to-video pipeline has yet to run end to end. Each ONNX save replaces the previous export. `after_train.sh` handles fresh jobs only. It checks job success, final iteration, export time and provenance before submitting follow-up jobs. Reproduction requires none of those jobs.

## Verification and older versions

uv installs Python 3.12 automatically. The primary evaluation ran on an M4 Mac. [Linux results](results/linux/README.md) are separate.

After cloning or downloading a GitHub archive, run `bash scripts/fetch_menagerie.sh` to fetch the second G1 model.

In the supplied project ZIP, enter `g1-yoga-ball` after extraction. The package includes the second model and a manifest for `shasum -a 256 -c SHA256SUMS`. It omits historical videos to keep the download smaller.

The fetch script checks SHA-256 for the XML, meshes and licence. It downloads the pinned files only if the model directory is missing. Both v3b evaluations use `--require-complete` to stop if the second model is missing. Without this flag, the default run skips one robustness test and three diagnostics. The lightweight environment skips training tests that import mjlab.

### Comparing older records

The archive labels `524da5e` and `a6278df` identify older results. The old evaluator read body orientation and angular velocity one physics step late. In the position experiment, the latest command also overwrote earlier entries in command history.
The two comparisons below isolate the observation fix first, then the scene and deployment changes with synchronised observations. Both use Mac records. A changed outcome returns 1. Only rerun conditions count as current results for the other policies.

```bash
uv run --locked python -m sim2sim.compare results/archive_524da5e/stand_v3b_macos.json results/archive_a6278df/stand_v3b.json
uv run --locked python -m sim2sim.compare results/archive_a6278df/stand_v3b.json results/stand_v3b.json
```

### Directory guide

```
src/g1_yoga_ball/   mjlab environment, rewards, termination, randomisation and PPO settings
sim2sim/            Native MuJoCo deployment and evaluation without mjlab
  ball.py feet.py   Shared shape definitions with different switching rules
  policy.py         ONNX metadata, joint order, PD gains, initial pose and action scale
  sensing.py        Synchronised sensor reads without changing physics
  observation.py    Observation order and history
  scene.py          Model loading and test settings
  rollout.py        Closed-loop inference, torque calculation and stepping
  conditions.py     Test conditions
  monitor.py        Contact and numerical diagnostics, independent of pass criteria
  provenance.py     Policy hash, software versions, platform and evaluator identity
  evaluate.py compare.py endurance.py actuator_diagnostics.py position_hold.py record.py play.py
scripts/            Scene export, step comparisons, training curves and Slurm templates
report/             Offline report builder and HTML template
tests/              Unit tests
assets/scene_train/ MJCF scene exported from training and loaded by the evaluator
```
