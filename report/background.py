"""Report sections around the results: method, problems found, limits, credits."""

from html import escape

from report import sections
from report.inputs import ReportInputs, Version
from report.sections import pct


def _training_details() -> str:
  return """
  <details><summary>How the policy was trained and what the robot senses</summary>
  <p>We trained a small neural network with PPO, an existing reinforcement learning algorithm. The robot learns by trial and error in simulation. It scores for staying up and staying steady, and starts over when it falls off.</p>
  <div class="flow">
    <div><strong>Build the scene</strong><span>A G1 robot (29 joints), a hollow ball (90 cm across, 2.5 kg) and a floor. Each trial starts near the top of the ball.</span></div>
    <div><strong>Train in parallel</strong><span>4096 robots practise on the GPU at once. The 6000 iterations add up to about 590 million control steps.</span></div>
    <div><strong>Export the policy</strong><span>A small network (about 1.6 MB) outputs 50 sets of actions per second. The controller scales each joint's action and adds it to the default standing pose to get 29 target angles.</span></div>
    <div><strong>Validate</strong><span>The same network is connected to a separately written MuJoCo program and tested thousands of times under many conditions.</span></div>
  </div>
  <p>In training, the robot scores for following the velocity command, keeping its balance, keeping its pelvis above the centre of the ball and keeping both feet on the ball. High joint effort costs points. The target velocity for standing is zero, but no reward directly asks the robot to return to its starting point.</p>
  <p>The policy reads body angular velocity, gravity direction, joint angles and velocities, its previous action and a velocity command, which is always zero for standing. It gets the last 5 samples of each, taken 20 ms apart.
  It cannot see the ball, and it does not know its position or linear velocity relative to the floor.</p></details>"""


def _setup_table(inputs: ReportInputs) -> str:
  mujoco_version = escape(inputs.final.evaluation.mujoco_version)
  rows = [
    ("Physics engine", "MuJoCo-Warp, GPU, single precision, 4096 environments in parallel", f"Native MuJoCo {mujoco_version}, CPU, double precision, one robot at a time"),
    ("Control program", "Observation, action and motor modules from mjlab", "This project's Python program, which depends only on MuJoCo, ONNX Runtime and NumPy"),
    ("Physics step", "5 ms", "2 ms"),
    ("Motor control", "Position servo built into the simulator", "Torque computed at every physics step (stiffness × angle error − damping × angular velocity) and clipped at the limit"),
    ("Solver iteration limit", "10", "100"),
    ("Physical parameters", "Ball mass, friction, motor gains, delay and others vary at random", "Fixed, then changed one at a time, in some cases beyond the training range"),
    ("Robot model", "The G1 that ships with mjlab", "The same G1, plus a separate test with the G1 published in DeepMind Menagerie"),
  ]
  return sections.table(("", "Training", "Validation"), rows, text_columns=3)


def _parity(inputs: ReportInputs) -> str:
  parity = inputs.parity
  gpu = [e["one_step_error"]["metadata_action_scale"]["gyro_synced"] for e in inputs.linux["gpu"]]
  rounded, exact = (
    parity["one_step_error"]["metadata_action_scale"], parity["one_step_error"]["exact_action_scale"]
  )
  return f"""
  <h3>How far apart are the two programs when they start from the same state?</h3>
  <p>We first checked the standing task on the CPU. Both sides used a 5 ms step, capsule soles and a zero velocity command, with random delay turned off.
  Over {parity["control_steps"]} consecutive control steps, the largest component difference in the first input was {parity["divergence"][0]["obs"]:.2g}. Walking commands were not tested.</p>
  <p>We then started from states saved on the training side, advanced only 20 ms each time, and compared {parity["paired_transitions"]} pairs of results.
  After the sensor reads were synchronised, the median of the largest angular velocity component difference fell from {rounded["gyro_stale"]["median"]:.2g} to {rounded["gyro_synced"]["median"]:.2g} rad/s.</p>
  <p>With the action scale stored in the policy file, the median of the largest component difference in the position state vector was {rounded["qpos"]["median"]:.2g}.
  A control run with the full-precision value from the training configuration gave {exact["qpos"]["median"]:.2g}. The vector mixes positions, a quaternion and joint angles, so this difference cannot be read as a distance.
  The main evaluation keeps the value from the file. The two trajectories still drift apart when each side runs on its own. At the last recorded control step, the largest component difference in the position state vector was {parity["divergence"][-1]["qpos"]:.3g}.</p>
  <p>We also ran the training side on a GPU under Linux and kept the validation side on the CPU. The same policy was checked twice, with {inputs.linux["gpu"][0]["paired_transitions"]} pairs each time. After synchronisation, the median of the largest angular velocity component difference was {gpu[0]["median"]:.3g} and {gpu[1]["median"]:.3g} rad/s, and the maximum was {gpu[0]["max"]:.3g} and {gpu[1]["max"]:.3g} rad/s. The two runs also differ from each other, so identical motion over a long run cannot be guaranteed.</p>"""


def sim2sim(inputs: ReportInputs) -> str:
  return f"""
<section>
  <h2>Why run sim2sim before using a real robot?</h2>
  <p>In training, the robot practises in simulation until it learns to adjust its movements to its body posture. For testing, we save the trained neural network to a file and hand it to a different simulation program, with no further training. This is called <strong>sim2sim</strong>.</p>
  <p>Training used MuJoCo-Warp on a GPU. For validation, a separately written program runs native MuJoCo on a CPU, reads the sensors itself and computes the torque of every joint. The physics step went from 5 ms to 2 ms, and we also tested a second G1 model.</p>
  <p>A policy that stands steadily in its training environment may fall at the first step under a different control program. Trying it in simulation first can reveal problems such as late sensor readings or mismatched joint control without putting a real robot at risk.</p>
  <p>Training and the first round of validation both used MuJoCo. When a foot presses on the ball, the way the ball rolls depends on how the program computes contact forces. We therefore retested the same standing policy in NVIDIA Isaac Lab, which uses the PhysX engine.</p>
  <p><strong>Sim2sim cannot replace tests on a real robot.</strong> Both programs read the robot's posture directly from the simulation, and both treat the yoga ball as a hard ball that never deforms.</p>
  <details><summary>Parameter differences between training and standard validation</summary>{_setup_table(inputs)}
  <p>The control and standard groups in the standing table both ran in native MuJoCo. The control group keeps the step size, joint control and solver settings used in training. Several settings differ between the two groups, so the effect of any single one cannot be isolated.</p></details>
  <details><summary>Step-by-step check of the two programs</summary>{_parity(inputs)}</details>
  {_training_details()}
</section>"""


def _rate(version: Version, suite: str, label: str) -> str:
  return pct(version.evaluation.row(suite, label).success_rate)


def _hold_change(inputs: ReportInputs) -> str:
  def aided(data: dict) -> dict:
    row = next(r for r in data["summary"] if r["case"] == "nominal" and r["assisted"])
    return {**row, "excursion": sections.hold_excursion(data, True)}

  old, new = aided(inputs.hold_before), aided(inputs.hold_after_sync)
  return (
    f"In the position-assist experiment under standard conditions, {old['within_1m']}/{old['n']} trials stayed within 1 m before the fix, with a mean maximum excursion of {old['excursion']:.3f} m. "
    f"After the fix it was {new['within_1m']}/{new['n']} trials and {new['excursion']:.3f} m"
  )


def _corrections(inputs: ReportInputs) -> str:
  """Errors in the validation program found in the final review, with old and new numbers."""
  comparison = inputs.before_after
  changed = len(comparison["changed_outcomes"])
  return f"""
  <h3>Why do results change for the same policy?</h3>
  <p>The native program used to read posture and angular velocity straight after a physics step, which left the readings one physics step behind. It now refreshes them before reading, which removes a 2 ms offset under standard conditions.
  The position-assist experiment also had a bug that overwrote part of the command history. That is fixed too.</p>
  <p>With the policy, computer and seeds held fixed, we corrected the observations first. The outcome or the failure reason changed in {changed} of {comparison["compared"]} trials.
  We then kept the synchronised observations and updated the scene and deployment code. The outcome or failure reason changed in {len(inputs.scene_change["changed_outcomes"])} trials. The v3b policy was not retrained in either round.</p>
  <details><summary>Before and after each of the two rounds (macOS)</summary>
  <p>Pushes in the table are in newtons, with a set duration of 0.2 s. Maximum excursion is measured from the start of the trial until failure or the time limit, including the 5 s before the push. A trial that fails early has a shorter record, so a small excursion does not mean better push resistance.</p>
  <h3>Round 1: corrected observations in the old scene</h3>
  {sections.before_after_table(comparison)}
  <p>{_hold_change(inputs)}. Sensor timing and command history were corrected together in this experiment, so their effects cannot be separated.</p>
  <h3>Round 2: synchronised observations kept, scene and deployment program updated</h3>
  {sections.before_after_table(inputs.scene_change)}
  </details>"""


def _overfitting(inputs: ReportInputs) -> str:
  first = inputs.history[0]
  corners = sections.join_and([_rate(v, "robustness", "corner_feet") for v in inputs.history])
  return f"""
  <h3>Version 1 fell with a different robot model, and the cause is not fully understood</h3>
  <p><strong>What we found.</strong> The first policy had a success rate of {_rate(first, "stand", "nominal")} under standard conditions, but only {_rate(first, "robustness", "menagerie_model")} with the Menagerie G1 model. The delivered policy scored {_rate(inputs.history[-1], "robustness", "menagerie_model")} on the same test.</p>
  <p><strong>Joint friction and rotor inertia.</strong> With joint friction alone added to the training model, version 1 had a success rate of {_rate(first, "diagnostic", "train_model+joint_friction_0.3")}. With only the joint rotor inertia changed, it was {_rate(first, "diagnostic", "train_model+uniform_armature_0.01")}.
  In the other direction, setting both back to their training values in the Menagerie model still gave only {_rate(first, "diagnostic", "menagerie_feet_only")}. These two parameters are therefore not enough to explain the failures.
  The type of foot contact matters. With corner contacts, the three versions scored {corners}, in that order. But the result of version 1 with corner contacts does not explain its failures on the Menagerie model.</p>
  <p>We have not found which remaining difference between the two models is responsible. It could be mass distribution, other collision shapes or joint limits. We also have no one-by-one comparison showing why the delivered policy is more robust. Our guess is that the delay, joint friction and sole height variation added in training helped.</p>"""


def problems(inputs: ReportInputs) -> str:
  cases = {(c["assigned"], c["unused"]): c for c in inputs.feet["cases"]}
  lift, mask = cases["corners", "lifted"], cases["corners", "disabled"]
  earlier = inputs.history[:-1]
  delays = " and ".join(_rate(v, "robustness", "action_delay_20ms") for v in earlier)
  curves = [(v.name, v.curve) for v in (inputs.history[0], inputs.final)]
  minutes = inputs.final.curve["wall_time_minutes"]
  return f"""
<section>
  <h2>Problems found and corrected</h2>
  <p class="callout warn"><strong>The four corner contacts on each sole were inactive while v3b was trained.</strong> The plan was for some of the robots to stand on the ball with four corner points per foot.
  The framework had turned those collisions off, so these robots only got capsule soles raised by 1.5 cm. The source code now enables the corner points and excludes collisions between the sole and the knee bracket on the same side.
  The old policy itself did not change. With only the corner points enabled in the native program, v3b has a success rate of {_rate(inputs.final, "robustness", "corner_feet")}.</p>
  <p><strong>The two sets of sole contacts can still carry load at the same time.</strong> Training switches soles by raising the unused contact shapes, while validation turns the unused shapes off.
  We ran v3b 8 times for 5 s each way on the native CPU program. In corner mode, mixed contact occurred in {lift["mixed_steps"]}/{lift["steps"]} physics steps with the training method and in {mask["mixed_steps"]}/{mask["steps"]} with the validation method.
  Mixed contact means that both sets of contacts on the same foot carry a normal force above {inputs.feet["threshold_N"]} N. This is a short comparison and does not show how often it happened during GPU training.</p>
  {_corrections(inputs)}
  <details><summary>Earlier experiments and old Linux training curves</summary>
  <p>All three versions in this section come from Linux archives made before the observations were corrected. They are kept to show how the project developed. Do not use these numbers in place of the retests in the updated scene above.</p>
  <ul>
    <li><strong>Different integrators.</strong> On the first move to MuJoCo, the robot fell within 4 s. One cause was that the training solver settings were not exported with the model, so MuJoCo used its default integrator instead.</li>
    <li><strong>The ball weighed 382 kg.</strong> The mass setting of the hollow ball was lost on export, and MuJoCo recomputed it as a solid ball. After the fix, the export script checks 26 kinds of physical parameters one by one and stops on any mismatch.</li>
    <li><strong>Action delay.</strong> With a 20 ms delay, the first two versions had success rates of {delays}. The delivered version was trained with a random delay of 0–20 ms and scored {_rate(inputs.history[-1], "robustness", "action_delay_20ms")} on the same test.</li>
    <li><strong>Ball drift.</strong> We increased the reward for staying in place, but the drift remained. Ball speed and maximum excursion are listed in the table below.</li>
  </ul>
  {_overfitting(inputs)}
  <h3>The three versions compared</h3>
  {sections.version_table([(v.name, v.change, v.evaluation) for v in inputs.history])}
  <figure>{sections.training_chart(curves)}
  <figcaption>How long the robot stood on average during training. These are results in the training environment, where each trial is capped at 20 s and the robot is pushed at random. The delivered version took about {minutes:.0f} minutes to train on a single GPU.</figcaption></figure>
  </details>
</section>"""


def limitations(inputs: ReportInputs) -> str:
  worst = inputs.torque["summary"]["push"]
  scan = inputs.hardware
  wins = scan["wins"]
  return f"""
<section>
  <h2 id="limits">What is still missing before a real robot test</h2>
  <p class="callout warn"><strong>The current policy must not be used directly to put a real robot on a ball.</strong> Every simulation starts near the top of the ball. The robot cannot get on or off by itself, and there is no fall protection.</p>
  <h3>What happens when several errors occur together</h3>
  <p>Each group was tested 100 times in native MuJoCo on Linux. We increased joint friction, lowered the torque limits of some joints, tilted the posture reading by 2° and delayed the joint targets by 20 ms, all at once. Without a push, {wins["stand_combined"]} trials lasted the full minute. With a 100 N push for 0.2 s, the number still standing at 15 s fell from {wins["push100"]} to {wins["push100_combined"]}. In the same combined push test on a Mac, {scan["mac_combined"]} trials stayed up. Compared pair by pair, {scan["changed"]} trials had a different outcome on the two computers.</p>
  <p>These parameters were not calibrated with measured data, so the results must not be read as success rates for a real robot.</p>
  <details><summary>Results with one condition changed at a time, and where the parameters come from</summary>
  <p>With the same 100 N push, {wins["push100_limits"]} trials stayed up with only the torque limits lowered, {wins["push100_friction"]} with only friction added, {wins["push100_tilt_2deg"]} with only the 2° error and {wins["push100_delay_20ms"]} with only the joint targets delayed. Without a push, and with only the posture error set to 3°, 4° and 5°, {wins["stand_tilt_3deg"]}, {wins["stand_tilt_4deg"]} and {wins["stand_tilt_5deg"]} trials lasted the full minute.</p>
  <p>The friction coefficients follow the motor simulation parameters published by Unitree, doubled for the ankles and some waist joints. Torque limits were set to 90 N·m for the knee and hip roll joints, and to 35 N·m for the ankle joints and waist pitch and roll. The posture error only affects the gravity direction seen by the policy. Full settings and commands are in results/README.md in the delivery package.</p></details>
  <h3>What the simulation leaves out</h3>
  <ul>
    <li><strong>The ball does not deform.</strong> A real yoga ball flattens and rebounds, and its rolling resistance changes with air pressure. The simulated ball is rigid, and only one diameter, 90 cm, was tested.</li>
    <li><strong>Posture comes from the simulator.</strong> The program computes the gravity direction directly from the pelvis orientation. A real robot has to estimate it from an inertial sensor, and measurement bias, clock offsets and lost packets could all affect balance.</li>
    <li><strong>The robot's range of movement is not bounded.</strong> No standard trial stayed within 1 m of the start throughout, and the largest excursion seen in simulation must not be used as a safe distance for a real robot.</li>
    <li><strong>The motors are too ideal.</strong> The model has no torque loss with speed, no thermal derating, no gear backlash and no transmission elasticity.</li>
  </ul>
  <h3>Validation plan before a real robot test</h3>
  <ol>
    <li><strong>Check how the soles carry load in training.</strong> The old and new policies have been compared in native simulation. We still need to track how often both sets of sole contacts carry load in the GPU training environment, and to repeat each training run to separate the effect of the sole change from training randomness.</li>
    <li><strong>Measure contact and deformation.</strong> Measure the ball's compression, rebound, rolling resistance and sole friction on a test stand at different air pressures. Put the measured ranges back into the simulation and check both falls and drift.</li>
    <li><strong>Get the hardware interface working in simulation first.</strong> Confirm the exact robot model and developer access, then use <a href="https://github.com/unitreerobotics/unitree_mujoco">Unitree's simulation interface</a> to check joint order, direction, units and timestamps one by one. Measure the delay from sampling to inference and from inference to execution separately, and replay jitter, lost packets and timeouts. Measuring only how fast the network runs would miss these risks.</li>
    <li><strong>Check motor capability.</strong> Over the full trials of the 100 N push group, the {sections.joint_text(worst["worst_joint"])} joint reached up to {pct(worst["worst_utilization"])} of the model limit. Torque, speed and sustained load at the same moment need to be compared with measured motor curves and temperature limits.</li>
    <li><strong>Verify emergency exits.</strong> First confirm on a test stand that the robot can exit safely after a sensor failure, a command timeout, a limit violation or a loss of balance. The person responsible for on-site safety must verify the takeover and exit procedures, fall protection, separation of people and the emergency stop. If any item fails, do not proceed to tests on the ball. See <a href="https://www.unitree.com/g1/">Unitree's official G1 safety notes</a>.</li>
  </ol>
</section>"""


def _cross_platform(inputs: ReportInputs) -> str:
  current = inputs.linux["full"]
  changes = current["changed_outcomes"]
  flipped = sum(bool(e["before"]) != bool(e["after"]) for e in changes)
  v4 = inputs.linux["v4"]
  flips = [e["key"] for e in v4["changed_outcomes"] if bool(e["before"]) != bool(e["after"])]
  cases = ", ".join(sorted({f"single {label[:-1]} N pushes" if suite == "push" else escape(label)
                           for suite, label, _ in flips}))
  where = f" ({cases})" if cases else ""
  standard = next(g for g in current["groups"] if (g["suite"], g["label"]) == ("stand", "nominal"))
  drift = {g["label"]: g["max_ball_excursion"] for g in current["groups"] if g["suite"] == "robustness"}
  replay = inputs.cross_platform
  same = replay["compared"] - len(replay["changed_outcomes"])
  groups = {(g["suite"], g["label"]): g["max_ball_excursion"] for g in replay["groups"]}
  largest = max(g["max_abs"] for g in groups.values())
  final = inputs.final.evaluation
  return f"""
  <h3>Are the results the same on another computer?</h3>
  <p>The numbers at the top of this report come from a Mac ({escape(final.software["machine"])}). We reran the same v3b policy, model and validation program on Linux, and {current["compared"] - flipped:,}/{current["compared"]:,} trials had the same outcome. The number of trials that failed on both sides but with a different recorded reason was {len(changes) - flipped}.</p>
  <p>Even when both sides stay up, the ball does not necessarily take the same path. In the standard group, the maximum excursion of the ball centre averaged {standard["max_ball_excursion"]["reference"]:.2f} m on the Mac and {standard["max_ball_excursion"]["replay"]:.2f} m on Linux. Compared pair by pair from the same starting conditions, the mean absolute difference was {standard["max_ball_excursion"]["mae"]:.2f} m. With sensor noise added, the mean difference was {drift["sensor_noise"]["mae"]:.2f} m and the largest single difference was {drift["sensor_noise"]["max_abs"]:.2f} m. With several conditions combined, the mean difference was {drift["combined_hard"]["mae"]:.2f} m.</p>
  <p>We also reran {v4["compared"]} trials with v4. The outcome changed in {len(flips)} of them{where}.</p>
  <details><summary>Cross-platform record of the old program</summary>
  <p>Before the observations were corrected, {same} of {replay["compared"]} trials had the same outcome and failure reason on the two computers.
  The mean difference in maximum excursion was {groups["stand", "nominal"]["mae"]:.2f} m under standard conditions and {groups["robustness", "combined_hard"]["mae"]:.2f} m with several conditions combined. The largest difference in a single trial was {largest:.2f} m.</p></details>"""


def credits(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  policy = escape(final.policy_file)
  return f"""
<section>
  <h2>References and who did what</h2>
  <p><a href="https://eureka-research.github.io/dr-eureka/">DrEureka</a> (Ma et al., RSS 2024) had a quadruped, the Go1, stand on a ball that rolls freely. This project uses the humanoid G1 instead. It keeps the idea that the robot balances using only its own sensors, and it also varies friction and other parameters during training. It does not use the paper's code or its large language model workflow for generating rewards.</p>
  <h3>Code and models</h3>
  <ul>
    <li>Training starts from the G1 flat-ground walking task in <a href="https://github.com/mujocolab/mjlab">mjlab</a> and keeps its robot model, motor parameters, observations, some of its rewards and its PPO configuration. mjlab is released under the Apache-2.0 licence. The PPO implementation comes from <a href="https://github.com/leggedrobotics/rsl_rl">rsl_rl</a>.</li>
    <li>This project added the yoga ball and redesigned the starting pose, rewards, random disturbances and failure criteria. The validation program has its own sensor reading, joint control and video recording, and can rerun chosen tests in batches.</li>
    <li>The second G1 model comes from <a href="https://github.com/google-deepmind/mujoco_menagerie">MuJoCo Menagerie</a> and is used only for validation. The Unitree licence is supplied with the model.</li>
  </ul>
  <h3>AI tools</h3>
  <p>I set the task goals and acceptance requirements. The specific push levels and failure thresholds were drafted with AI assistance. Retests kept the original policy weights and failure criteria, and failed trials were recorded too.</p>
  <p><strong>Claude Code</strong> helped read the mjlab source code, write the training task and the first validation program, monitor training and evaluation, and draft the report. Later work included fixing the sole collisions, checking the v4 training records, writing the delay and hardware error tests, retesting on Linux, and converting the scene, writing the control program and running the GPU evaluation for Isaac Lab.</p>
  <p><strong>OpenAI Codex</strong> helped integrate the training and deployment code, check observations, sole loads and pass/fail decisions, retest and record video on a Mac, compare the two policy versions, and record PhysX trajectories and render the replays in Blender. It also helped with additional tests of sensor and joint command delay, checked the Linux dependencies, the GPU single-step results, the combined-error tests and the control group with the network turned off, and revised the report and checked the steps for reproducing the results. It recomputed the PhysX results from the trial records and ran additional single-push tests in MuJoCo with corner contacts and with a 5 ms step.</p>
  <p>Early records for sensor read timing, command history, endurance and torque tests are incomplete, so the contributions of the two tools to those items cannot be separated.</p>
  <h3 id="repeat">How to reproduce the results</h3>
  <p>The commands below rerun the native MuJoCo tests and do not need a GPU. Install uv and Git, then run them in order from the root of the repository or the delivery package. The first installation of dependencies needs an internet connection. The delivery package includes the second G1 model. If you get the source from GitHub, the script downloads the same version and verifies the files.</p>
  <pre><code>uv sync --locked
bash scripts/fetch_menagerie.sh
uv run --locked python -m sim2sim.evaluate --policy checkpoints/{policy} --workers 4 --require-complete --out runs/check.json
uv run --locked python scripts/verify_eval.py --task stand --policy checkpoints/{policy} --results runs/check.json --require-current
uv run --locked python -m sim2sim.compare results/stand_v3b.json runs/check.json</code></pre>
  <p><code>uv run --locked python -m report.physx</code> recomputes the comparison table of the two simulators from the archived records. Rerunning PhysX requires a separate installation of Isaac Sim and Isaac Lab and an NVIDIA GPU. Versions and commands are in <code>results/physx/README.md</code>.</p>
  <p>The main MuJoCo evaluation has {final.total_episodes} trials. We also spot-checked {inputs.quick_count} trials independently in an unpacked copy, and every recorded field matched the corresponding trial in the main evaluation. The spot-check command is in README.md. Commands for the other experiments are in REPRODUCE.md.</p>
  {_cross_platform(inputs)}
</section>
<footer>Policy file SHA-256 <code>{final.policy_sha256}</code><br>
Native MuJoCo validation program version <code>{final.simulation_sha256[:16]}</code>, MuJoCo {escape(final.mujoco_version)}, Python {escape(final.software["python"])}, {escape(final.platform)}<br>
This report was generated from the result files by <code>report/build_report.py</code>.</footer>"""
