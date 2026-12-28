"""Run the batch control flow with fake SLURM/uv commands. No network, training or renderer."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from sim2sim.record import _publish_recording

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_recording_requires_success_and_never_overwrites(tmp_path, monkeypatch):
    import imageio_ffmpeg

    staged, out = tmp_path / "staged.mp4", tmp_path / "out.mp4"
    staged.write_bytes(b"closed clip")
    result = SimpleNamespace(survived=False, survival_time=60.0, failure_reason="tipped_over")
    with pytest.raises(RuntimeError, match="Incomplete"):
        _publish_recording(staged, out, result, 60.0, True)
    result.survived = True
    monkeypatch.setattr(imageio_ffmpeg, "count_frames_and_secs", lambda _: (240, 8.0))
    with pytest.raises(RuntimeError, match="length mismatch"):
        _publish_recording(staged, out, result, 60.0, True)
    assert not out.exists()
    monkeypatch.setattr(imageio_ffmpeg, "count_frames_and_secs", lambda _: (1801, 60.03))
    _publish_recording(staged, out, result, 60.0, True)
    with pytest.raises(FileExistsError):
        _publish_recording(staged, out, result, 60.0, True)


@pytest.fixture
def cluster(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in (
        "after_train.sh",
        "setup_env.sbatch",
        "setup_train.sh",
        "evaluate_cpu.sbatch",
        "sim2sim.sbatch",
        "parity.sbatch",
        "record.sbatch",
    ):
        shutil.copyfile(SCRIPTS / name, scripts / name)
    (scripts / "env.sh").write_text("")
    (scripts / "fetch_menagerie.sh").write_text("echo fetch >> calls\n")
    (tmp_path / "assets/scene_train").mkdir(parents=True)
    (tmp_path / "assets/scene_train/scene.xml").write_text("test")
    (tmp_path / "jobs").mkdir()
    run_dir = tmp_path / "logs/2026-01-01_demo"
    (run_dir / "params").mkdir(parents=True)
    (run_dir / "params/agent.yaml").write_text("max_iterations: 6000\n")
    (run_dir / "model_5999.pt").write_bytes(b"pt")
    (run_dir / f"{run_dir.name}.onnx").write_bytes(b"last")
    (run_dir / "other.onnx").write_bytes(b"unrelated but newer")
    (tmp_path / "jobs/job14.out").write_text(
        f"node host, job 14, start test, task G1-YogaBall-Stand, run demo\n"
        f"[INFO] Logging experiment in directory: {run_dir}\ndone test\n"
    )
    commands = {
        "sacct": 'echo "14|$JOB_STATE|0:0"',
        "sbatch": 'echo "$YB_TASK $*" >> calls',
        "sha256sum": 'echo "mock hash of $*"',
        "uv": """
echo "$*" >> calls
if [[ -n $FAIL_AT && $* == *"$FAIL_AT"* ]]; then exit 23; fi
if [[ $* == *imageio_ffmpeg* ]]; then echo "$PWD/encode"; fi
while (( $# )); do
  if [[ $1 == --out ]]; then echo staged > "$2"; fi
  shift
done
""",
        "encode": 'echo small > "${!#}"',
    }
    for command, body in commands.items():
        exe = tmp_path / command
        exe.write_text("#!/bin/bash\n" + body + "\n")
        exe.chmod(0o755)

    train_bin = tmp_path / ".venv-train/bin"
    train_bin.mkdir(parents=True)
    (train_bin / "python").symlink_to(tmp_path / "uv")

    def run(script, *args, state="COMPLETED", fail_at=""):
        env = {
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "SLURM_SUBMIT_DIR": str(tmp_path),
            "SLURM_JOB_ID": "16",
            "SLURM_CPUS_PER_TASK": "8",
            "JOB_STATE": state,
            "FAIL_AT": fail_at,
        }
        return subprocess.run(
            ["bash", scripts / script, *args],
            env=env,
            cwd=tmp_path,
            timeout=30,
            text=True,
            capture_output=True,
            check=False,
        )

    return run


def test_training_install_checks_dependencies_before_smoke(tmp_path, cluster):
    result = cluster("setup_env.sbatch")
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text()
    assert calls.count("sync --locked --extra train") == 1
    assert "--no-install-package mujoco-core" in calls
    assert "--no-install-package mjviser" in calls
    assert calls.index("mjviser==0.0.14") < calls.index("pip check") < calls.index("smoke_test.py")
    assert "run --" not in calls


def test_training_dependency_failure_prevents_smoke(tmp_path, cluster):
    assert cluster("setup_env.sbatch", fail_at="pip check").returncode
    assert "smoke_test.py" not in (tmp_path / "calls").read_text()


def test_handoff_checks_job_and_final_checkpoint(tmp_path, cluster):
    args = ("after_train.sh", "14", "demo")
    assert cluster(*args, state="TIMEOUT").returncode
    checkpoint = tmp_path / "logs/2026-01-01_demo/model_5999.pt"
    earlier = checkpoint.with_name("model_5750.pt")
    checkpoint.rename(earlier)
    assert cluster(*args).returncode
    assert not (tmp_path / "calls").exists()
    earlier.rename(checkpoint)
    result = cluster(*args)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "checkpoints/demo.onnx").read_bytes() == b"last"
    assert cluster(*args).returncode
    assert (tmp_path / "calls").read_text().count("G1-YogaBall-Stand") == 2


@pytest.mark.parametrize("task", ["stand", "walk"])
def test_verified_evaluation_and_actual_demo_schedule(tmp_path, cluster, task):
    result = cluster("sim2sim.sbatch", "policy.onnx", f"{task}_test")
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text()
    assert "--extra train" not in calls
    assert "--require-complete" in calls and "--require-full-duration" in calls
    assert calls.index("fetch") < calls.index("verify_eval.py") < calls.index("sim2sim.record")
    assert f"--task {task}" in calls
    if task == "walk":
        assert "--num-walk 100" in calls and "--command-at 54:0:0:0" in calls
        assert "--push" not in calls
    else:
        assert calls.count("--push") == 5 and "--push 52:100:45" in calls
        assert "--command-at" not in calls
    assert (tmp_path / f"media/{task}_test_uncut_small.mp4").exists()


def test_failed_verification_stops_publication_and_video(tmp_path, cluster):
    assert cluster("sim2sim.sbatch", "p.onnx", "demo", fail_at="verify_eval.py").returncode
    assert not (tmp_path / "results/demo.json").exists()
    assert "sim2sim.record" not in (tmp_path / "calls").read_text()


def test_parity_failure_propagates_before_curve_export(tmp_path, cluster):
    result = cluster("parity.sbatch", "p.onnx", "demo", "logs", fail_at="parity_check.py")
    assert result.returncode == 23
    assert "export_training_curve" not in (tmp_path / "calls").read_text()
    assert not (tmp_path / "results/parity_demo.json").exists()
