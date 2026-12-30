# Balancing a Unitree G1 on a yoga ball

I gave the robot a constant speed command of zero. As the ball rolled, G1 kept stepping to stay on top. It stayed upright for a full minute in **200 out of 200** standard MuJoCo trials. The ball left a one-metre circle around the start in **every trial**. Its greatest distance from the start averaged 4.65 m.

[![Unitree G1 recovering from a push on a rolling ball](media/stand_v3b_blender.jpg)](media/stand_v3b_blender.mp4)

[Watch the full minute in MuJoCo](media/stand_v3b_blender.mp4). The first push comes at 12 seconds. Four more follow at 22, 32, 42 and 52 seconds, each in a different direction. Each push applies 100 N for 0.2 s. The last one tips the pelvis about 29° before G1 steps back under its weight. The camera follows the ball. The [raw MuJoCo recording](media/stand_v3b_demo.mp4) shows its coordinates and the force arrows.

[Compare MuJoCo and Isaac Lab side by side](media/stand_v3b_comparison.mp4). At 5 seconds, both robots get the same 100 N push. Watch their feet as the ball rolls away. Both finish the 15-second trial. The [Isaac Lab replay](media/stand_v3b_physx.mp4) shows the right-hand run on its own. These Blender videos use recorded simulation poses. See [how the recordings were made](media/README.md).

The [offline report](https://github.com/WANG-Pei777/g1-yoga-ball/blob/882884a319b4c8ff4207ae39c772728c72b94ae2/report/report.html) includes the results, ball trajectories and four replays. Click **Download raw file** on GitHub, then open the HTML file in a browser. You can also [build it locally](REPRODUCE.md#report-inputs).

## How well does the same policy work in two engines?

I trained G1 with PPO in [mjlab](https://github.com/mujocolab/mjlab) using MuJoCo-Warp on a GPU. I exported [the policy](checkpoints/stand_v3b.onnx) and wrote a [separate control loop](sim2sim/rollout.py) for native MuJoCo on a CPU. Training used a 5 ms physics step and built-in joint drives. The native loop computes joint torques every 2 ms. I then ran the same weights in Isaac Lab to see how the controller handled a different physics engine, PhysX.

Each row uses 100 matched starting poses per engine. In the push tests, a horizontal force acts on the torso for 0.2 s at the 5-second mark. The robot has to stay up through 15 seconds. The videos above come from separate runs.

| Test | Native MuJoCo | Isaac Lab (PhysX) |
| --- | ---: | ---: |
| Stand for 60 s without a push | 100/100 | 100/100 |
| One 50 N push | 100/100 | 100/100 |
| One 100 N push | 100/100 | 97/100 |
| One 150 N push | 36/100 | 22/100 |

At 150 N, only 15 of the 100 pairs finished in both engines. In the [first MuJoCo trial](media/fall_replay.mp4), the pelvis dropped below 45 cm above the top of the ball at 5.44 s. A pelvic tilt over 60° also ends a trial.

Foot geometry mattered. With four contact points under each foot in place of the standard capsules, G1 survived the 100 N push in 99 MuJoCo trials and 78 PhysX trials. [Paired results and scripts](results/physx/README.md)

The [full MuJoCo sweep](results/README.md#push-duration) also includes stronger pushes. G1 finished 11/100 trials at 200 N. In the 300 N and 400 N groups, 32 trials ended before the force had acted for the full 0.2 s. All 32 count as failures.

## Run the simulation

Native MuJoCo runs on a CPU. Install Git and [uv](https://docs.astral.sh/uv/) and connect to the internet for the initial setup. If you have the project ZIP, open the extracted `g1-yoga-ball` directory and start at `uv sync`.

```bash
git clone --branch main https://github.com/WANG-Pei777/g1-yoga-ball.git
cd g1-yoga-ball
git rev-parse HEAD
uv sync --locked
bash scripts/fetch_menagerie.sh
uv run --locked python -m pytest -q
```

Open the viewer. On macOS, replace `python` with `mjpython` for this command.

```bash
uv run --locked python -m sim2sim.play --policy checkpoints/stand_v3b.onnx
```

To run 122 trials without a viewer and compare them with the archive, use the following commands.

```bash
uv run --locked python -m sim2sim.evaluate \
  --policy checkpoints/stand_v3b.onnx \
  --num-stand 5 --num-robust 3 --num-push 10 --num-diag 0 --workers 4 \
  --require-complete --out runs/quick.json
uv run --locked python -m sim2sim.compare \
  results/stand_v3b.json runs/quick.json --subset
```

My run printed `Compared 122, missing 2678, changed outcomes 0`. The other 2,678 trials were outside the sample. The default installation skips the training tests that require mjlab.

Run `uv run --locked python -m report.physx` to recalculate the table from the archived data. Running PhysX itself requires an NVIDIA GPU, Isaac Sim 5.1.0 and Isaac Lab 2.3.2.

All 2,800 v3b trials had the same pass or fail outcome on macOS and Linux. In one failure the recorded reason differed, so the full comparison returns exit code 1. [Linux replay](results/linux/README.md)

[Reproduction guide](REPRODUCE.md) covers the full evaluation, recordings and training. The [results index](results/README.md) lists the experiments and their inputs.

## Why I kept v3b

During v3b training, half the environments were meant to use four contacts per foot. The contact logs showed that the corner shapes never touched the ball. I fixed the collision settings, trained v4 and tested both policies in the updated scene.

With the standard feet, both versions finished all 200 one-minute trials. The average maximum distance from the start was 17.51 m for v4 and 4.65 m for v3b. I kept v3b for its lower drift. It also finished all 20 ten-minute endurance trials.

With corner contacts, v4 kept the ball within one metre in 96/100 trials, compared with 89/100 for v3b. Only one trained checkpoint per version was tested, so training variability could explain part of the difference. [500 matched trials](results/v4/README.md)

The [walking experiment](media/walk_replay.mp4) uses a separate policy, `walk_v2`. It receives commands to move forward, left, backward and right. Direction tracking is still inconsistent.

## What remains untested on hardware

In a [Mac timing test](results/diagnostics/sensor_delay.json), G1 finished all 20 trials with a 20 ms delay on sensor readings alone and all 20 with the same delay on joint targets alone. With both delays, it fell in every trial, averaging 10.27 s upright.

On Linux, with both delays and no push, v3b finished 0/100 one-minute trials and v4 finished 13/100. [Delay tests](results/linux/README.md)

I also increased friction, reduced torque limits, added a 2° attitude error and delayed joint targets by 20 ms. With a 100 N push, G1 finished 67/100 trials on Linux and 65/100 on macOS. These [settings](results/README.md#hardware-sensitivity) have yet to be calibrated on a real robot.

[Peak right knee torque](results/torque_stand_v3b.json) reached 116.6 N·m in the 100 N tests. The simulated limit was 139 N·m. [Unitree lists](https://www.unitree.com/g1/) 120 N·m for the G1 EDU knee. The specific joint configuration and available torque at operating speed and temperature still need checking.

Both engines treat the ball as rigid. A real exercise ball deforms and rebounds under load. All trials start on top of the ball. Mounting, dismounting and fall protection remain untested. I have not run this policy on hardware.

## Sources and contributions

[DrEureka](https://arxiv.org/abs/2406.01967) used a four-legged Go1. I adapted the task to a humanoid and kept the [freely rolling hollow sphere](https://github.com/eureka-research/DrEureka/blob/1d4e00700423170717654516f4ef4b24cb0f3a84/globe_walking/go1_gym/envs/base/legged_robot_config.py#L391-L396). The [G1 model](sim2sim/ball.py) uses a 90 cm ball weighing 2.5 kg with thin-shell inertia. I did not use the paper's code or its automated reward design method.

The [training task](src/g1_yoga_ball/) builds on mjlab's flat-ground G1 locomotion example. I added the ball and changed the initial pose, rewards and termination rules. PPO comes from rsl_rl. The [deployment code](sim2sim/) reads sensors, computes torques and logs each trial. The policy receives body and joint measurements, previous actions and velocity commands. It has no input for the ball centre or the starting position.

I set the task and acceptance criteria. AI tools helped choose push levels and failure thresholds.

- Claude Code helped implement the training task, initial evaluator and Isaac Lab adapter, fix foot collisions, run delay and hardware sensitivity tests, repeat the tests on Linux and write the report.
- OpenAI Codex helped integrate the code, check the controller, run macOS tests, recalculate the PhysX results, record and render the videos and edit the report.

mjlab uses the [Apache 2.0 licence](licenses/mjlab-Apache-2.0.txt). The two G1 models share [35 Unitree meshes](scripts/menagerie_g1.sha256). See the [Unitree licence](licenses/Unitree-G1.txt).
