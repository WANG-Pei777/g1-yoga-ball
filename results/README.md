# Evaluation records

[Isaac Lab](physx/README.md) covers 1,500 PhysX trials and another 200 native MuJoCo pushes. This page covers the main MuJoCo evaluation and supporting experiments.

The report uses 2,800 trials from [stand_v3b.json](stand_v3b.json). I corrected sensor timing and updated the training scene before this run. The weights in `checkpoints/stand_v3b.onnx` stayed the same. The two `archive_*` folders contain older results.

[Linux checks](linux/README.md) cover cross-platform differences, GPU step comparisons and 5,400 delay trials.

## Files

| File | Coverage |
|---|---|
| `stand_v3b.json` | 2,800 trials. Matched and standard settings each have 200 trials, 14 variations have 100 each, six diagnostics have 50 each and seven push levels have 100 each. |
| [`v4/stand_v4_selected.json`](v4/README.md) | 500 v4 trials paired by condition and seed with the v3b data above. Replays count once. |
| `endurance_stand_v3b.json` | 20 standard 600 s trials with seeds 5000–5019. Ball positions recorded every 5 s. |
| `torque_stand_v3b.json` | Joint torque and speed sampled every 2 ms and summarised per trial. 20 standing trials and 100 single pushes of 20 N·s, reusing the main seeds. |
| `soft_contact_stand_v3b.json` | 100 additional trials with softer contacts at the feet and floor. The ball remains rigid. |
| `parity_stand_v3b.json` | mjlab on MuJoCo-Warp versus native MuJoCo, both on CPU. 500 control steps, 499 adjacent pairs, zero speed and capsule feet. |
| `diagnostics/quick_stand_v3b.json` | 122 trials repeated from an unpacked copy with locked dependencies for field-by-field comparison. |
| [`diagnostics/sensor_delay.json`](diagnostics/sensor_delay.json) | Sensor readings and targets each delayed by 0 or 20 ms. Four groups of 20 without pushes. The first two repeat existing trials. |
| `diagnostics/feet.json` | Four CPU checks of force on corner and capsule feet with unused shapes lifted or disabled. Eight seeds for 5 s each. |
| `directions_walk_v2.json`, `directions_walk_v3b.json` | 400 trials per walking policy, covering four directions under standard conditions. |
| `position_hold.json` | Walking B with ideal position feedback. 200 runs in paired comparisons and 20 offset-only trials. |
| `curve_*.json` | Original learning curves for older policies. |

Unless indicated otherwise, seeds start at zero and repeat across conditions. Push directions use a separate generator seeded with `10000 + seed`, keeping the direction fixed across force levels. A pass means the robot reached the time limit without triggering a fall condition. For drift, take the greatest horizontal distance from the ball's starting point in each trial, then average those maxima. Speed is path length divided by elapsed time up to failure or the time limit.

### Push duration

The seven groups use the requested force. Of 700 pushes, 668 lasted the full 0.2 s. The other 32 ended early when G1 fell. All 32 count as failures.

| Force | Trials | Displayed stop time | Steps under force | Duration | Impulse |
|---|---:|---:|---:|---:|---:|
| 400 N | 17 | 5.18 s | 89 | 178 ms | 71.2 N·s |
| 300 N | 1 | 5.20 s | 99 | 198 ms | 59.4 N·s |
| 400 N | 14 | 5.20 s | 99 | 198 ms | 79.2 N·s |

The [control loop](../sim2sim/rollout.py) checks `5.0 <= time < 5.2` before each 2 ms step. Double-precision accumulation puts zero-based step 2500 at 4.999999999999671 s. Force begins at step 2501. Step 2600 would begin at 5.199999999999649 s, still inside the window. In the 15 failures displayed as 5.20 s, the simulation stopped after 99 loaded steps. The final 2 ms never ran.

The [report code](../report/push_timing.py) reconstructs the number of steps from unrounded stop times. The archive has no per-step force trace.

## Source verification

The sensor delay test ran with the script from `674e0dd`. The report and tests check its hash, settings and records.

The main run used a local merge of `b6b5bf5` and `a6278df` before it was committed. This explains the `-dirty` suffix in `code.git_commit`. Checking out `b6b5bf5` alone misses subsequent changes. Use the source shipped with the report and compare individual files against `code.source_sha256`.

The hashes cover the simulation core, evaluation and supplementary programs, scene XML and uv.lock. The main run records the second robot XML hash too. The step, foot and sensor checks record their own script hashes. An extracted ZIP may leave the Git commit field empty.

`uv run --locked python -m pytest -q` checks the source, policies, scene, records, report rebuild and embedded videos. For a full run, `scripts/verify_eval.py --require-current` checks conditions, coverage, durations, numerical warnings, statistics and provenance. Repeating the simulation and comparing individual trials tests local reproducibility.

## Historical records

- `archive_524da5e/` predates the observation fix. The historical three-policy comparison uses only Linux records. See `replay_macos.json` for the comparison with `stand_v3b_macos.json`. Full source hashes were unavailable.
- `archive_a6278df/` contains Mac results after the observation fix but before the scene update. The old step comparison had different dependencies. The report uses a rerun in a separate environment.
- Historical counts stay separate. The first two standing policies and the full zero-command walking suites were not rerun in the updated scene. v4 appears in separate comparisons.

## Hardware sensitivity

The [Linux run](hardware_gaps.json) used the evaluator from `22ce271` with [this script](../scripts/check_hardware_gaps.py). All 19 settings reuse seeds 0–99. The no-push and 100 N controls overlap the main run. With the policy off, zero network output leaves the joint controller holding the default pose. Standing trials last up to 60 s. Push and pause trials last up to 15 s. A push starts at 5 s and lasts 0.2 s. A pause holds the last action from 5 s while joint control and observation history continue to update.

Run from the project root in the CPU evaluation environment with a new output filename.

```bash
uv run --locked python -m scripts.check_hardware_gaps --workers 4 --out runs/hardware_gaps.json
```

The combined test changes four settings. None has been calibrated against the physical robot.

* Friction uses MuJoCo dry friction and viscous damping based on [Unitree's actuator parameters](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py). I doubled the ankle and waist pitch and roll terms as an assumption. The model omits the original friction transition and torque–speed curve.
* I set knee and hip roll limits to 90 N·m and ankle and waist pitch and roll limits to 35 N·m. The [product page](https://www.unitree.com/g1/) and [published model](https://github.com/unitreerobotics/unitree_ros/blob/7c40519e02d7dd16c06b25fe3fa3b67fdeb7cd74/robots/g1_description/g1_29dof_rev_1_0.urdf) give context for the knee and ankle. Hip and waist values are assumptions.
* The policy sees gravity rotated by 2° about a randomly chosen horizontal body axis per trial. Angular velocity, actual pose and failure checks remain unchanged.
* Joint targets arrive 20 ms late. Sensors and local joint feedback stay current.

The [Mac subset](diagnostics/hardware_gaps_mac.json) covers `stand_no_policy` and `push100_combined`, 100 trials each. Its original `-dirty` flag is preserved. Tests check hashes of policies, scripts, simulation code, models and the lockfile. With the policy off, every trial failed on both systems. Under combined changes, 67 trials passed on Linux and 65 on Mac. Seeds 0, 17, 40 and 74 differed. Use the command above for all conditions or the following for the subset.

```bash
uv run --locked python - <<'PY'
from scripts.check_hardware_gaps import run_trial
for name in ("stand_no_policy", "push100_combined"):
    rows = [run_trial(name, seed) for seed in range(100)]
    print(name, sum(row["survived"] for row in rows))
PY
```
