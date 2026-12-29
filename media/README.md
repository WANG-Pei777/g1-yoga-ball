# Reading the videos

The videos below replay simulator poses at normal speed in the same Blender Cycles scene. The camera follows the ball. Its position on screen tells you little about how far it has rolled. The push label turns orange during the 0.2 s force pulse and stays dark for about a second afterwards.

| Video | What to watch |
| --- | --- |
| [MuJoCo, one continuous minute](stand_v3b_blender.mp4) | Five 100 N pushes at 12, 22, 32, 42 and 52 s. The last push tips the pelvis about 29°. By 54 s the tilt is back to about 4°. |
| [MuJoCo and Isaac Lab, side by side](stand_v3b_comparison.mp4) | Left and right start from the same pose. At 5 s, both get a single 100 N push. Around 6 s the feet land differently. At 15 s the ball is 2.34 m from the start in MuJoCo and 1.26 m in PhysX. |
| [Isaac Lab, full width](stand_v3b_physx.mp4) | The same PhysX trial as the right half of the comparison. G1 leans at about 5.4 s and continues adjusting its stance through 15 s. |
| [MuJoCo, loss of balance](fall_replay.mp4) | One 150 N push at 5 s. The pelvis drops below the height limit at 5.44 s. Recording stops at the failure check. |
| [MuJoCo, walking experiment](walk_replay.mp4) | Forward at 8 s, left at 20 s, back at 32 s, right at 44 s and zero velocity at 54 s. The label shows the command in the robot's frame. |

## Where the motion came from

The one-minute standing run uses `stand_v3b`, standard feet and seed 0. The fall uses the first 150 N trial, also seed 0. Walking uses `walk_v2` and seed 1. The [reproduction guide](../REPRODUCE.md#record-video-and-build-the-report) gives the exact simulation commands. The original MuJoCo recordings for [standing](stand_v3b_demo.mp4), [falling](stand_v3b_failure.mp4) and [walking](walk_v2_demo.mp4) remain available for checking coordinates, commands and forces.

The 15-second comparison uses `stand_v3b` and seed 2. The archived PhysX traces contain only ball displacement and relative pelvis height. I ran the policy again to capture the full motion. I chose an example in which both engines finished. The native loop started the push at 5.002 s and PhysX at 5.000 s. Both applied the same horizontal force for 100 physics steps.

The [recording batch](recordings/physx.json) used four seeds at 100 N and 150 N on an RTX PRO 6000 Blackwell. The [original test](../results/physx/main.json) used an RTX 6000 Ada and a larger batch. At 100 N, seed 1 passed the rerun after failing the original. At 150 N, seed 3 failed the rerun after passing the original. These eight recordings stay outside the published counts. Several settings changed together, so this comparison cannot isolate the cause.

## Check the comparison

The [capture patch](recordings/capture.patch) adds pose logging to the [PhysX evaluator](../scripts/physx/code/evaluate_physx.py). To inspect or repeat it, apply the patch in a disposable checkout. Use the [Isaac Lab environment](../results/physx/README.md#run-physx) with the standard capsule model and pass `--n 4 --conditions push_100N push_150N`. Keep the original checkout unchanged for the report's source checks.

[PhysX poses](recordings/poses.npz) store time, trial and pose coordinates in that order. Index 2 is the filmed trial. Stop each trial at its recorded survival time. [MuJoCo poses](recordings/mujoco.npy) store only the paired trial. Each row gives the root position and quaternion, 29 joint positions in policy order, then ball position and quaternion. Quaternions use scalar first. Poses are sampled at 100 Hz including both endpoints. At 30 fps the display uses the closest recorded sample. Only the camera path is smoothed.

Run from the project root to check the distance in the final recorded state.

```bash
uv run --locked python - <<'PY'
import numpy as np
native = np.load("media/recordings/mujoco.npy")
with np.load("media/recordings/poses.npz") as recording:
    physx = recording["poses"][:, 2]
assert native.shape == physx.shape == (1501, 43)
assert np.allclose(native[0], physx[0], atol=1e-5)
for engine, poses in [("MuJoCo", native), ("PhysX", physx)]:
    print(engine, round(float(np.linalg.norm(poses[-1, 36:38] - poses[0, 36:38])), 2))
PY
```
