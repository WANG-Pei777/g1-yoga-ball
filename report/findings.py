"""Report sections with the results: summary, demo, standing, drift, endurance, walking."""

from html import escape
from statistics import fmean

from report import charts, sections
from report.data import CONDITION_TEXT, Evaluation, push_impulse
from report.inputs import ReportInputs
from report.sections import pct

HOLD_CASES = {
  "nominal": "Standard conditions",
  "action_delay_20ms": "20 ms action delay",
  "menagerie_model": "Other G1 model",
  "combined_hard": "Several conditions combined",
  "five_pushes": "Five pushes in a row",
}
# Shown outside the collapsed table: the tests closest to what changes on a real robot.
REPRESENTATIVE = ("menagerie_model", "action_delay_20ms", "corner_feet", "combined_hard")


def _hold_rows(data: dict) -> dict:
  return {(r["case"], r["assisted"]): r for r in data["summary"]}


def _robustness_verdict(final: Evaluation) -> str:
  rows = final.suite("robustness")
  failed = [r for r in rows if r.success_rate < sections.PASS_THRESHOLD]
  if not failed:
    lowest = sections.weakest_condition(final)
    return f"All {len(rows)} met the project's 95% threshold. The lowest result was {lowest.successes}/{lowest.episodes}."
  names = sections.join_and([f"“{CONDITION_TEXT[r.label][0]}” ({r.successes}/{r.episodes})" for r in failed])
  return f"{len(rows) - len(failed)} of {len(rows)} had a success rate of at least 95%. These did not: {names}."


def _push_sentence(final: Evaluation) -> str:
  push = sections.strongest_passed_push(final)
  if push is None:
    return "No push level in the single-push test reached a 95% success rate"
  impulse = push_impulse(push.label, final.push_duration_s)
  return f"After one push to the torso ({impulse:.0f} N·s impulse), {push.successes} of {push.episodes} trials stayed up"


def _push_limit(final: Evaluation) -> str:
  weak = [r for r in final.suite("push") if r.success_rate < sections.PASS_THRESHOLD]
  if not weak:
    return ""
  limit = min(weak, key=lambda r: push_impulse(r.label, final.push_duration_s))
  impulse = push_impulse(limit.label, final.push_duration_s)
  return f". At {impulse:.0f} N·s it was {limit.successes}/{limit.episodes}"


def header(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  near_start = (
    "In no trial did the ball centre stay within 1 m of the start throughout"
    if final.within_one_metre == 0
    else f"In {final.within_one_metre} trials the ball centre stayed within 1 m of the start throughout"
  )
  url = escape(inputs.repo_url)
  delay = inputs.sensor_delay["summary"]["both_delay_20ms"]
  return f"""
<header>
  <p class="meta">Simulation tests in MuJoCo and Isaac Lab · {escape(inputs.author)} · <time>{escape(inputs.date)}</time></p>
  <h1>Unitree G1 yoga ball balance test</h1>
  <p class="lead">At the start of each trial, the G1 is already standing on a ball 90 cm across. The ball can roll freely, and the G1 keeps its balance with small steps.
  In the standard native MuJoCo test, {nominal.successes}/{nominal.episodes} trials lasted the full minute. {near_start}. The greatest distance between the ball centre and its starting point averaged {nominal.mean_max_ball_excursion:.2f} m per trial.</p>
  <p><strong>So far this has only been tested in simulation, not on a real robot.</strong> The robot cannot get on or off the ball by itself, and there is no fall protection.</p>
  {sections.summary_tiles(final)}
  <p>In <a href="#physx">Isaac Lab</a>, {inputs.physx["main"]["stand"]["survived"]}/100 trials without a push lasted the full minute. After one 150 N push, {inputs.physx["main"]["push_150N"]["survived"]} trials were still up at 15 s, compared with {inputs.physx["native"]["push_150N"]["survived"]} in native MuJoCo.</p>
  <p class="callout warn"><strong>Delay affects balance.</strong> With no push, but with sensor readings and joint targets each 20 ms late, {delay["survived"]}/{delay["episodes"]} trials lasted the full minute. Mean standing time was {delay["mean_survival_time"]:.2f} s. <a href="#delay">See the four-way comparison</a>.</p>
  <p class="callout">Both simulators ran the same policy, <strong>stand_v3b</strong>. The corner contacts on the soles were inactive while it was trained. After correcting the scene, we kept the original network weights and ran the tests again.
  A retrained policy, <a href="#comparison">v4</a>, also stands for the full minute, but the ball rolls farther under standard conditions.<br>
  The <a href="{url}">GitHub repository</a> has the code, models, trial records and steps for reproducing the results.</p>
  <nav aria-label="Jump to a section"><a href="#demo">One-minute video</a><a href="#tests">Standing and pushes</a><a href="#failure">Failure replay</a><a href="#physx">Isaac Lab</a><a href="#drift">Drift</a><a href="#comparison">Version comparison</a><a href="#limits">Real robot limits</a><a href="#repeat">Reproduce</a></nav>
</header>"""


def demo(inputs: ReportInputs) -> str:
  return f"""
<section>
  <h2 id="demo">One-minute demo</h2>
  <p>This is one uninterrupted minute of native MuJoCo simulation at normal speed. The camera follows the ball, so the replay understates how far it rolls. All videos in this report use Blender to show recorded poses. The original simulator recordings are in the repository.</p>
  <figure>
    <video aria-label="G1 standing on a ball for one minute with five pushes" controls muted playsinline preload="metadata"
      poster="{inputs.video_poster}" src="{inputs.video_data_uri}"></video>
    <figcaption>{escape(inputs.video_description)}</figcaption>
  </figure>
</section>"""


def capabilities(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  robustness = final.suite("robustness")
  passed = sum(r.success_rate >= sections.PASS_THRESHOLD for r in robustness)
  long = inputs.endurance["summary"]
  delay = inputs.sensor_delay["summary"]["both_delay_20ms"]
  rows = [
    ("Stand for one minute", "Yes", f"{nominal.successes}/{nominal.episodes} trials lasted 60 s"),
    ("Stand for ten minutes", "Yes" if long["survived"] == long["episodes"] else "Partly",
     f"{long['survived']}/{long['episodes']} trials lasted {long['duration_cap'] / 60:.0f} minutes"),
    ("Cope with changed model parameters or sole shapes", "Yes" if passed == len(robustness) else "Mostly",
     f"{passed} of {len(robustness)} changed-condition tests had a success rate of at least 95%"),
    ("Cope with 40 ms of total delay", "No" if not delay["survived"] else "See comparison",
     f'Readings and targets each 20 ms late, beyond the training range: {delay["survived"]}/{delay["episodes"]} trials lasted the full minute'),
    ("Keep balance after a push", "Limited",
     _push_sentence(final) + _push_limit(final)),
    ("Stay in place", "No", f"{final.within_one_metre}/{nominal.episodes} trials stayed within 1 m of the start throughout"),
    ("Walk on command", "Early stage", "Separately trained walking policies accept velocity commands, but measured speeds differ from the target"),
    ("Get on and off the ball", "Not attempted", "Every test starts with the robot standing on top of the ball"),
    ("Real robot", "Not tested", "The work needed first is listed later in this report"),
  ]
  return f"""
<section>
  <h2>MuJoCo results</h2>
  {sections.table(("Ability", "Status", "Evidence"), rows, text_columns=3)}
  <p>On Linux, with the neural network turned off and the joints holding the default standing pose, {inputs.hardware["wins"]["stand_no_policy"]}/100 trials lasted the full minute, and mean standing time was only {inputs.hardware["no_policy_time"]:.2f} s. From the same starting states, {inputs.hardware["wins"]["stand"]}/100 trials with the delivered policy lasted the full minute.</p>
  <p>We count a test as passed when its success rate reaches 95%. This threshold applies only to these simulations.</p>
</section>"""


def _credibility(final: Evaluation) -> str:
  c = final.credibility
  other = (
    "In none of them did any part of the body other than the feet touch the ball or the floor"
    if c.episodes_with_other_contact == 0
    else f"In {c.episodes_with_other_contact} of them, a part of the body other than the feet touched the ball or the floor. They still count as successes under the original criteria"
  )
  numerical = (
    "MuJoCo reported no numerical warnings or automatic resets"
    if c.numerical_events == 0
    else f"MuJoCo reported {c.numerical_events} numerical problems"
  )
  return f"""
  <p>In the main evaluation, {c.successes:,} trials reached their time limit. We checked their contact records at every physics step. {other}.
  The longest time with both feet off the ball was {c.longest_airborne_s * 1000:.0f} ms, including the short drop onto the ball at the start. The lowest share of time in any trial with at least one foot on the ball was {pct(c.min_foot_contact_fraction)}. Contact records do not show how much force the feet carried.
  The pelvis was never more than {c.max_pelvis_offset * 100:.0f} cm horizontally from the ball centre, and the largest body tilt, sampled every 20 ms, was {c.max_tilt_deg:.0f}°. {numerical}.</p>"""


def _delay_comparison(inputs: ReportInputs) -> str:
  data = inputs.sensor_delay
  linux = inputs.linux["delay"]

  def wins(force, action_ms, sensor_ms=0):
    return linux["stand_v3b.onnx", force, action_ms, sensor_ms]

  def split_counts(total):
    counts = [wins(0, a, total - a) for a in (total, 0, total // 2)]
    if len(set(counts)) == 1 and counts[0]:
      return f"each of the three splits had {counts[0]} trials that lasted the full minute"
    if not any(counts):
      return "none of the three splits had a trial that lasted the full minute"
    return "the three splits had " + sections.join_and([str(n) for n in counts]) + " trials that lasted the full minute, in that order"

  rows = []
  for name, title in (
    ("nominal", "No added delay"),
    ("action_delay_20ms", "Joint targets 20 ms late"),
    ("sensor_delay_20ms", "Sensor readings 20 ms late"),
    ("both_delay_20ms", "Both 20 ms late"),
  ):
    r = data["summary"][name]
    rows.append((title, f'{r["survived"]}/{r["episodes"]}', f'{r["mean_survival_time"]:.2f} s'))
  return f"""
  <h3 id="delay">Delay in sensor readings and joint commands</h3>
  <p>The policy updates every 20 ms. We delayed the sensor readings and the joint targets by one cycle separately, then combined the two. All four groups use the same {len(data["seeds"])} starting states, with no push and a limit of 60 s per trial.</p>
  {sections.table(("Where the delay was added", "Lasted the full minute", "Mean standing time"), rows)}
  <p>The table comes from a Mac. Training delayed only the joint targets, at random by 0–20 ms, and added no delay to the sensor readings. The last group has 40 ms in total, twice the training maximum. The delay is fixed during each test, and the joint controller still reads the current angle and velocity every 2 ms.</p>
  <p><strong>Delay also affects recovery after a push.</strong> We ran more groups on Linux, 100 trials each. With joint targets 20 ms late and no push, {wins(0, 20)} trials still lasted the full minute. With a 100 N push for 0.2 s, the number still up at 15 s fell from {wins(100, 0)} to {wins(100, 20)}, below this project's {sections.PASS_THRESHOLD:.0%} pass line. With a 150 N push, it fell from {wins(150, 0)} to {wins(150, 20)}.</p>
  <p>Without a push, we put all of the delay on the joint targets, all of it on the sensor readings, or half on each. With 32 ms in total, {split_counts(32)}. With 36 ms, {split_counts(36)}. With 40 ms, {split_counts(40)}. The robot easily loses balance at around 36 ms, and the outcome of a given trial may change on another computer. A real robot may also face signal jitter and lost packets, so these results must not be used to set a safe upper limit.</p>"""


def _push_duration_note(inputs: ReportInputs) -> str:
  duration = inputs.final.evaluation.push_duration_s
  full = round(duration / inputs.push_dt)
  early = [(steps, n) for steps, n in inputs.push_steps.items() if steps < full]
  if not early:
    return ""
  durations = sections.join_and(
    [f"{n} were pushed for {steps * inputs.push_dt * 1000:.0f} ms" for steps, n in early]
  )
  return (
    f"<p>Recomputed from the end time and physics step of each trial, {sum(n for _, n in early)} of"
    f" {sum(inputs.push_steps.values())} single-push trials ended before the full {duration} s push was applied. Of these, {durations}. All of them count as failures.</p>"
  )


def standing(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  robustness = final.suite("robustness")
  weaker = final.row("robustness", "weak_motors_kp0.8")
  shown = tuple(final.row("robustness", label) for label in REPRESENTATIVE)
  floor = final.row("robustness", "ball_soft_contact")
  soft = inputs.soft_contact.suite("supplementary")
  diag = final.suite("diagnostic")
  counts = {
    s: sum(x.episodes for x in final.suite(s))
    for s in ("stand", "robustness", "diagnostic", "push")
  }
  push_rows = final.suite("push")
  return f"""
<section>
  <h2 id="tests">Standing and push tests in MuJoCo</h2>
  <p>The robot starts near the top of the ball, offset at random by up to 4 cm forward or back and left or right, facing a random direction and with slightly varied joint angles. A trial fails if the pelvis is less than 45 cm above the top of the ball or the body tilts more than 60°.</p>
  <p>The program checks every 20 ms and uses the posture from the previous physics step, which is 2 ms old under standard conditions. Foot contact and other anomalies are recorded separately and do not affect the outcome.</p>
  <p>The main evaluation has {final.total_episodes:,} trials: {counts["stand"]} standard and control trials, {counts["robustness"]:,} robustness trials, {counts["diagnostic"]} trials across {len(diag)} model parameter diagnostics, and {counts["push"]} single-push trials. Conditions and time limits differ between groups, and some starting states are reused, so success rates are reported per group.</p>
  <h3>How long can it stand?</h3>
  <p>Each trial lasts up to 60 s. In {nominal.episodes} standard trials, mean standing time was {nominal.mean_survival_time:.1f} s and the shortest was {nominal.min_survival_time:.1f} s.
  Even if every trial in this sample lasted the full time, the next one is not guaranteed to. Under the same conditions, the lower bound of the 95% confidence interval for the success rate is {pct(nominal.wilson_lower)}.</p>
  {sections.condition_table(final.suite("stand"))}
  {_credibility(final)}
  <h3>Can it still stand when conditions change?</h3>
  <p>We changed {len(robustness)} conditions and tested each one {robustness[0].episodes} times, for up to 60 s per trial. {_robustness_verdict(final)}</p>
  <p><strong>This only measures whether the robot stands for the full minute.</strong> For example, with joint stiffness and damping both lowered by 20%, {weaker.successes} of {weaker.episodes} trials lasted the full time, but the maximum excursion of the ball centre averaged {weaker.mean_max_ball_excursion:.2f} m.</p>
  {sections.condition_table(shown)}
  <details><summary>All {len(robustness)} conditions and parameters</summary>
  {sections.condition_table(robustness)}
  </details>
  <p class="callout warn"><strong>Sole contact affects drift.</strong> With only the contact between ball and floor softened, {floor.successes}/{floor.episodes} trials lasted the full time and the mean maximum excursion of the ball centre was {floor.mean_max_ball_excursion:.2f} m.
  With that setting kept and the foot-ball contact softened as well, an additional test had {soft[0].successes}/{soft[0].episodes} full-length trials, and the mean maximum excursion rose to {soft[0].mean_max_ball_excursion:.2f} m. Both groups use the same starting seeds, and the ball itself still does not deform.</p>
  <details><summary>Parameters of the additional soft-contact test</summary>{sections.condition_table(soft)}</details>
  {_delay_comparison(inputs)}
  <h3>Success rate at different push levels</h3>
  <p>After the robot has stood for 5 s, its torso is pushed once horizontally from a random direction. Each level is tested {push_rows[0].episodes} times, with a limit of {push_rows[0].duration_cap:.0f} s per trial. The five pushes in the opening video are not included in these statistics.</p>
  <p>The chart groups trials by set impulse. For example, a 100 N push for {final.push_duration_s} s has a set impulse of {100 * final.push_duration_s:.0f} N·s. The simulation and the push both stop as soon as a failure is detected. If that happens before the full {final.push_duration_s} s, the actual impulse is smaller.</p>
  <figure>{sections.push_chart([(inputs.final.name, final)])}
  <figcaption>The horizontal axis is the set impulse. The vertical axis is the share of trials still up at {push_rows[0].duration_cap:.0f} s. The table below gives the number of successes at each level.</figcaption></figure>
  {sections.push_table(final)}
  {_push_duration_note(inputs)}
  <h3 id="failure">Failure after a 150 N push</h3>
  <figure class="failure">
    <video aria-label="Replay of a failure after a single 150 N push" controls muted playsinline preload="metadata"
      poster="{inputs.failure_video_poster}" src="{inputs.failure_video_data_uri}"></video>
    <figcaption>At 5 s, a horizontal 150 N push acts on the torso for {final.push_duration_s} s.
    At {inputs.failure_episode["survival_time"]:.2f} s, the pelvis is less than 45 cm above the top of the ball and the simulation stops. The video ends when the failure is detected and does not show the robot reaching the floor.<br>
    This is an original-speed replay of the first trial at this level in the main evaluation (seed {inputs.failure_episode["seed"]}). The replay uses the same MuJoCo settings and does not add another trial to the count.</figcaption>
  </figure>
</section>"""


def drift(inputs: ReportInputs) -> str:
  final = inputs.final.evaluation
  nominal = final.row("stand", "nominal")
  rows = []
  for r in final.suite("stand"):
    rows.append((
      CONDITION_TEXT[r.label][0], f"{r.mean_ball_speed:.3f} m/s", f"{r.mean_max_ball_excursion:.2f} m",
    ))
  long = inputs.endurance["summary"]
  return f"""
<section>
  <h2 id="drift">How far the ball rolled in MuJoCo</h2>
  <p>The velocity command is always zero, yet in {inputs.paired[0]["v3b"]["forward_count"]}/{nominal.episodes} standard trials the robot's mean velocity along its own heading was positive. Converting each movement of the pelvis to the heading at that moment gives a mean forward speed of {inputs.paired[0]["v3b"]["mean_forward"]:.3f} m/s. The policy does not know how far it is from the start. We have not found out why it tends to move forward.</p>
  {sections.table(("Same policy", "Mean ball speed", "Mean maximum excursion in 60 s"), rows)}
  <p>Both groups ran in native MuJoCo. The control group keeps the step size, joint control and solver settings used in training. Several settings differ at once, so the difference cannot be attributed to any single one.</p>
  <p>Seen from above, the ball centre moves in rough loops. Over ten minutes it travelled {fmean(e["ball_travel"] for e in inputs.endurance["episodes"]):.0f} m on average, but its maximum distance from the start averaged only {long["mean_max_excursion"]:.2f} m.</p>
  <figure>{charts.track_plot(inputs.endurance["episodes"], inputs.endurance["track_interval_s"])}
  <figcaption>Top view of the ball centre paths in {long["episodes"]} tests of {long["duration_cap"] / 60:.0f} minutes with the delivered policy. All starts are aligned at the centre, dots mark the end positions and the green circle has a radius of 1 m.
  The greatest distance from the start in any trial was {long["max_excursion"]:.2f} m.</figcaption></figure>
  <p>This maximum covers only the trials we ran and must not be used to set a safe radius for a real robot. For the effect of adding position feedback, see the <a href="#position-hold">position-assist experiment</a>.</p>
</section>"""


def paired_comparison(inputs: ReportInputs) -> str:
  nominal, corners, light, heavy = inputs.paired
  delay = inputs.linux["delay"]
  total = sum(r["n"] for r in inputs.paired)
  policies = ("v3b", "v4")

  def count(title: str, case: dict, field: str = "survived") -> tuple[str, ...]:
    return (title, *(f'{case[p][field]}/{case["n"]}' for p in policies))

  def distance(title: str, case: dict, digits: int) -> tuple[str, ...]:
    return (title, *(f'{case[p]["mean_excursion"]:.{digits}f} m' for p in policies))

  rows = [
    count("Standard soles, lasted 60 s", nominal),
    distance("Standard soles, mean maximum excursion", nominal, 2),
    count("Standard soles, within 1 m throughout", nominal, "within"),
    count("Corner contacts, lasted 60 s", corners),
    distance("Corner contacts, mean maximum excursion", corners, 3),
    count("Corner contacts, within 1 m throughout", corners, "within"),
    count("Single 100 N push, lasted 15 s", light),
    count("Single 150 N push, lasted 15 s", heavy),
  ]
  return f"""
<section>
  <h2 id="comparison">How v3b and v4 differ</h2>
  <p>We trained v4 after correcting the sole contact code. Both versions stayed up with standard soles, but the mean maximum excursion was
  {nominal["v4"]["mean_excursion"]:.2f} m for v4 and {nominal["v3b"]["mean_excursion"]:.2f} m for v3b. Measured along the robot's own heading, the median of the mean forward velocity per trial rose from {nominal["v3b"]["median_forward"]:.2f} m/s for v3b to {nominal["v4"]["median_forward"]:.2f} m/s for v4. We kept v3b because it needs less space.</p>
  <p>With four corner points per foot touching the ball, only v4 stayed within 1 m of the start throughout in {corners["v4_only_within"]} of {corners["n"]} pairs, and only v3b did so in {corners["v3b_only_within"]}. Repeated training runs are needed to tell whether this difference is stable. Both push tests used standard soles and a 0.2 s push.</p>
  {sections.table(("Test", "v3b (delivered)", "v4 (comparison)"), rows)}
  <p>There are {total} pairs of trials. Both versions used the same computer, validation program and random seeds, and were compared pair by pair.
  The v3b trials come from the main evaluation above. For v4 we ran these four conditions on the same machine. “Within 1 m throughout” in the table also requires standing for the full 60 s.</p>
  <p>With a single 150 N push, only v3b stayed up in {heavy["v3b_only"]} pairs and only v4 stayed up in {heavy["v4_only"]}.
  The success counts alone do not show which version resists pushes better.</p>
  <p>In separate delay tests on Linux, v4 did better. With no push, and with sensor readings and joint targets each 20 ms late, {delay["stand_v4.onnx", 0, 20, 20]}/100 trials with v4 lasted the full minute, compared with {delay["stand_v3b.onnx", 0, 20, 20]}/100 with v3b. Both are below the pass line. Only one training run of each version was compared, so the difference cannot be attributed to the sole correction alone.</p>
</section>"""


def _torque_sentence(group: dict, what: str) -> str:
  saturated = (
    "no trial reached a limit"
    if group["episodes_with_saturation"] == 0
    else f"{group['episodes_with_saturation']} trials reached a limit and were clipped"
  )
  return (
    f"{what} ({group['episodes']} trials): the highest load on any joint was {pct(group['worst_utilization'])} of its model limit"
    f" ({sections.joint_text(group['worst_joint'])}, seed {group['worst_seed']}), and {saturated}. "
  )


def endurance_and_torque(inputs: ReportInputs) -> str:
  long, torque = inputs.endurance["summary"], inputs.torque["summary"]
  near = max(j["max_near_limit_s"] for j in torque["push"]["joints"])
  threshold = inputs.torque["near_limit_threshold"]
  pushed = [e for e in inputs.torque["episodes"] if e["group"] == "push"]
  names = inputs.torque["joint_names"]
  knees = [names.index(f"{side}_knee_joint") for side in ("left", "right")]
  ankle = names.index("right_ankle_pitch_joint")
  peak = max(e["peak_torque"][knees[1]] for e in pushed)
  exceed = sum(max(e["peak_torque"][i] for i in knees) > 90 for e in pushed)
  return f"""
<section>
  <h2>Long-duration standing and joint torque</h2>
  <p>We raised the time limit from 60 s to {long["duration_cap"] / 60:.0f} minutes and ran {long["episodes"]} trials. {long["survived"]} lasted the full time, with a mean of {long["mean_survival_time"]:.0f} s and a minimum of {long["min_survival_time"]:.0f} s.
  These tests cover standard conditions only, without pushes and without motor heating.</p>
  <p>Joint torque was recorded every 2 ms. {_torque_sentence(torque["stand"], "Standing for 60 s")}{_torque_sentence(torque["push"], "A 20 N·s push")}
  In the push group, the longest total time in one trial that a joint spent at or above {threshold:.0%} of its model limit was {near * 1000:.0f} ms.</p>
  <p><strong>The knee torque limit in the simulation is higher than the maximum published by the manufacturer.</strong> In the {inputs.torque["push"]["force_n"]:.0f} N push group, the right knee peaked at {peak:.1f} N·m, about {peak / 120:.0%} of the <a href="https://www.unitree.com/g1/">maximum knee torque Unitree publishes for the G1 EDU</a> (120 N·m). This policy controls 29 joints, so the joint configuration and actual output of the specific robot must be checked.</p>
  <details class="torque"><summary>Joint peaks and model limits</summary>
  {sections.torque_table(inputs.torque)}
  <p>The table lists the six joints that came closest to their limits in the push group. Peak torque and peak speed are taken separately over whole trials, so they may occur at different times or even in different trials.</p>
  <p>The basic G1 has 23 degrees of freedom and cannot run this 29-joint policy directly. As a numerical comparison only, at least one knee exceeded the basic model's rated 90 N·m in {exceed} of {len(pushed)} trials.</p>
  <p>In this project's model, the limit is {pushed[0]["torque_limit"][knees[1]]:.0f} N·m for the knee and {pushed[0]["torque_limit"][ankle]:.0f} N·m for ankle pitch. Unitree's public <a href="https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_rev_1_0.urdf">29-joint model file</a> lists 139 and 35 N·m. The output of a real robot also depends on speed, temperature and duration.</p>
  </details>
</section>"""


def _walking(inputs: ReportInputs) -> str:
  reference = inputs.walk[0][1]
  backward = reference.row("walk", "backward").mean_heading_velocity_xy
  left_b = inputs.walk[1][1].row("walk", "left").mean_heading_velocity_xy
  return f"""
  <h3>Walking to velocity commands</h3>
  <p>We also tested two policies that accept velocity commands, Walk A (walk_v2) and Walk B (walk_v3b). Forward, backward, left and right were each tested {reference.suite("walk")[0].episodes} times for 30 s.
  The commanded speed was {reference.walk_speed} m/s.</p>
  <p>The directions turn with the robot. We compute the pelvis velocity relative to the body heading at each moment and list only the mean component along the command. Negative values mean movement the opposite way. The robot may turn while it moves forward and end up near where it started.</p>
  {sections.walk_table(list(inputs.walk))}
  <p>For example, when Walk A is told to move backward, its mean backward component is {-backward[0]:.2f} m/s and its mean leftward component is {backward[1]:.2f} m/s.
  When Walk B is told to move left, its leftward component is {left_b[1]:.2f} m/s and its forward component is {left_b[0]:.2f} m/s. Neither policy is the main deliverable. No pushes were applied in this group.</p>
  <details><summary>Watch Walk A follow commands in four directions</summary>
  <figure>
    <video aria-label="Walk A following velocity commands in four directions" controls muted playsinline preload="metadata"
      poster="{inputs.walk_video_poster}" src="{inputs.walk_video_data_uri}"></video>
    <figcaption>{escape(inputs.walk_video_description)}</figcaption>
  </figure>
  </details>"""


def _position_hold(inputs: ReportInputs) -> str:
  data = inputs.hold
  pairs = _hold_rows(data)
  bias = data["nominal_bias_only"]
  bias_mean = fmean(e["max_ball_excursion"] for e in bias)
  bias_near = sum(e["survived"] and e["max_ball_excursion"] <= 1 for e in bias)
  base, aided = pairs["nominal", False], pairs["nominal", True]
  second, pushes = pairs["menagerie_model", True], pairs["five_pushes", True]
  rows = []
  for case, title in HOLD_CASES.items():
    cells = [title]
    for assisted in (False, True):
      r = pairs[case, assisted]
      cells += [f"{r['survived']}/{r['n']}", f"{r['within_1m']}/{r['n']}"]
    rows.append(tuple(cells))
  return f"""
  <h3 id="position-hold">Adding position feedback</h3>
  <p class="callout">This experiment uses Walk B with its original network weights. The control program starts from a fixed velocity command and adjusts it using the pelvis position and heading given by the simulator, so that the robot walks back towards the start. These results are listed separately.</p>
  <p>Under standard conditions, the mean maximum excursion was {sections.hold_excursion(data, False):.2f} m with a zero command, {bias_mean:.2f} m with only a fixed command, and {sections.hold_excursion(data, True):.2f} m with ideal position feedback added. The number of trials that stayed within 1 m throughout was {base["within_1m"]}/{base["n"]}, {bias_near}/{len(bias)} and {aided["within_1m"]}/{aided["n"]}.</p>
  <p><strong>With the other G1 model</strong>, only {second["within_1m"]}/{second["n"]} trials lasted the full time and stayed within 1 m. With five pushes in a row, it was {pushes["within_1m"]}/{pushes["n"]}.</p>
  <figure>{charts.excursion_plot(data)}
  <figcaption>Each dot is one 60 s trial. The shaded area is within 1 m of the start. All three groups use the same {base["n"]} starting states. The middle group gets only a fixed reverse command and ignores position.</figcaption></figure>
  {sections.table(("Test", "Zero command, full time", "Zero command, within 1 m", "Position assist, full time", "Position assist, within 1 m"), rows)}
  <p>“Within 1 m” also requires that the robot never fell. The position comes straight from the simulator, with no noise, dropouts or delay. Performance with a real positioning system has not been tested. The control parameters were chosen with 8 other seeds before the observation error was corrected, and were not retuned.</p>"""


def walking_and_position_hold(inputs: ReportInputs) -> str:
  return f"""
<section>
  <h2>Walking and position assist</h2>
  {_walking(inputs)}
  {_position_hold(inputs)}
</section>"""


def engine_comparison(inputs: ReportInputs) -> str:
  groups = inputs.physx
  main, native = groups["main"], groups["native"]
  keys = ("stand", "push_50N", "push_100N", "push_150N")
  rows = [
    (label, f'{native[key]["survived"]}/100', f'{main[key]["survived"]}/100')
    for key, label in zip(keys, ("No push, 60 s", "50 N push", "100 N push", "150 N push"), strict=True)
  ]
  both = 100 - len(set(native["push_150N"]["failed"]) | set(main["push_150N"]["failed"]))
  corners = groups["corners"]["stand"]
  variants = [
    ("Standard soles, 2 ms", "main"),
    ("Corner contacts", "corners"),
    ("5 ms, built-in position drive", "matched_5ms"),
    ("Solver iterations doubled", "solver_32_8"),
    ("Step shortened to 1 ms", "dt_1ms"),
  ]
  extra = [
    (label, f'{groups[key]["stand"]["survived"]}/100', f'{groups[key]["push_100N"]["survived"]}/100')
    for label, key in variants
  ]
  return f"""
<section>
  <h2 id="physx">The same policy in Isaac Lab</h2>
  <figure>
    <video aria-label="MuJoCo on the left and Isaac Lab on the right, with one 100 N push at five seconds" controls muted playsinline preload="metadata"
      poster="{inputs.comparison_video_poster}" src="{inputs.comparison_video_data_uri}"></video>
    <figcaption>Left, MuJoCo. Right, Isaac Lab. From the same starting pose, G1 takes a 100 N push at 5 s and finishes the 15 s test in both engines. The ball ends farther from the start in MuJoCo. This example uses seed 2 from a separate recording run.</figcaption>
  </figure>
  <p>For filming, we repeated eight PhysX trials with a different GPU and a smaller batch. Two outcomes changed, one at each push level. The table below uses the original evaluation. The recording runs do not contribute to the totals.</p>
  <p>We gave the same standing policy to a different physics engine, PhysX, without retraining. Each group has 100 trials with random starting poses and push directions, matched one to one between the two engines. In the single-push groups, the torso is pushed horizontally for 0.2 s at 5 s, and a trial succeeds if the robot is still up at 15 s.</p>
  {sections.table(("Test", "MuJoCo", "PhysX"), rows)}
  <p>Without a push, every trial lasted the full minute in both engines, and none stayed within 1 m of the start throughout. For the first 100 standing trials in the Linux MuJoCo record, the mean maximum excursion of the ball centre was {native["stand"]["mean_max_ball_excursion"]:.2f} m. In PhysX it was {main["stand"]["mean_max_ball_excursion"]:.2f} m.</p>
  <p><strong>With a 150 N push, only {both} of 100 pairs stayed up in both engines.</strong> The engines compute contact between the soles and the ball differently, so the robot's posture may already differ before the push. Simulation alone cannot show how strong a push a real robot could withstand.</p>
  <details><summary>Results with other soles and simulation settings</summary>
  <p>The table shows PhysX results. Each row has 100 standing trials and 100 single-push trials.</p>
  {sections.table(("Setting", "Lasted the full minute", "100 N push"), extra)}
  <p>With corner contacts, {corners["within_1m"]} trials stayed within 1 m of the start, but the ball centre travelled {corners["travel"]:.2f} m on average in one minute. It kept rolling within a small area. After a push, {groups["corners"]["push_100N"]["survived"]} trials stayed up, compared with {native["corners"]["survived"]} in MuJoCo with the same corner contacts. With a 5 ms step and the built-in position drive, {groups["matched_5ms"]["push_100N"]["survived"]} trials stayed up in PhysX and {native["matched_5ms"]["survived"]} in MuJoCo. Both of these MuJoCo push groups were additional tests on a Mac.</p>
  <p>Doubling the solver iterations left the number of successful push trials unchanged, but different trials failed. Without a push, {main["action_delay_20ms"]["survived"]} trials lasted the full minute with only the joint targets 20 ms late, and {main["no_rolling_resistance"]["survived"]} did so with the ball's added rolling and spinning resistance removed. With the policy turned off and the joints only holding the default standing pose, the robot was observed for up to 10 s and lost its balance after {main["no_policy"]["mean_survival_time"]:.2f} s on average.</p></details>
  <details><summary>How the two programs differ</summary>
  <p>PhysX was tested 1,500 times, counted separately. Both programs use the same code to collect the last five sensor samples and run the neural network. Joints are matched by name. Contacts in PhysX are stiffer, and the ball's rolling and spinning resistance is estimated from the total weight at rest. A real ball deforms under load, which neither model simulates.</p>
  <p>Both sides check the same height and tilt limits every 20 ms. PhysX reads the current posture, while MuJoCo reads the posture from the previous physics step. In the standard single-push test, the push starts at 5.000 s in PhysX and at 5.002 s in MuJoCo.</p></details>
</section>"""
