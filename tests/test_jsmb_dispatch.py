from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.jsmb_dispatch import (
    MEMORY_MAX_BYTES,
    _gpu_check,
    _systemd_run_command,
    _try_lock,
    _write_once_json,
    build_invocation,
    job_status,
    resume_job,
    stop_job,
    submit_job,
)


ROOT = Path(__file__).resolve().parents[1]


def _private_env(path: Path, value: str = "unit-secret-value-987654321") -> Path:
    path.write_text(f"SARVAM_API_KEY={value}\n", encoding="utf-8")
    path.chmod(0o600)
    return path


def _wait_terminal(dispatch_root: Path, job_id: str, timeout: float = 12.0):
    deadline = time.monotonic() + timeout
    latest = None
    while time.monotonic() < deadline:
        latest = job_status(dispatch_root, job_id)
        if latest["state"] in {"completed", "failed", "stopped", "stale"}:
            return latest
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {latest}")


def _helper(path: Path, source: str) -> Path:
    path.write_text(source, encoding="utf-8")
    return path


def test_detached_parent_exit_survival_and_idempotent_launch(tmp_path: Path) -> None:
    dispatch_root = tmp_path / "dispatch"
    env_file = _private_env(tmp_path / ".env")
    marker = tmp_path / "survived.txt"
    helper = _helper(
        tmp_path / "delayed_marker.py",
        "import pathlib,sys,time\ntime.sleep(0.5)\npathlib.Path(sys.argv[1]).write_text('once')\n",
    )
    launch = [
        sys.executable,
        "-m",
        "src.jsmb_dispatch",
        "--root",
        str(dispatch_root),
        "launch",
        "--job-id",
        "survival",
        "--cwd",
        str(tmp_path),
        "--env-file",
        str(env_file),
        "--heartbeat-seconds",
        "0.25",
        "--backend",
        "setsid",
        "--",
        sys.executable,
        str(helper),
        str(marker),
    ]
    # This launcher exits immediately; the new session must keep running.
    completed = subprocess.run(
        launch,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=5,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    first = json.loads(completed.stdout)
    assert first["attempt"] == 1

    second = submit_job(
        dispatch_root,
        job_id="survival",
        command=(sys.executable, str(helper), str(marker)),
        cwd=tmp_path,
        env_file=env_file,
        heartbeat_seconds=0.25,
        backend="setsid",
    )
    assert second["attempt"] == 1
    assert _wait_terminal(dispatch_root, "survival")["state"] == "completed"
    assert marker.read_text(encoding="utf-8") == "once"
    assert len(list((dispatch_root / "jobs" / "survival" / "attempts").iterdir())) == 1
    assert resume_job(dispatch_root, "survival")["attempt"] == 1


def test_gpu_flock_excludes_a_second_process(tmp_path: Path) -> None:
    lock = tmp_path / "gpu-2.lock"
    ready = tmp_path / "ready"
    holder = _helper(
        tmp_path / "hold_lock.py",
        """import fcntl,os,pathlib,sys,time
fd=os.open(sys.argv[1], os.O_RDWR|os.O_CREAT, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX)
pathlib.Path(sys.argv[2]).write_text('ready')
time.sleep(30)
""",
    )
    process = subprocess.Popen([sys.executable, str(holder), str(lock), str(ready)])
    try:
        deadline = time.monotonic() + 3
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        assert _try_lock(lock) is None
    finally:
        process.terminate()
        process.wait(timeout=3)
    lease = _try_lock(lock)
    assert lease is not None
    lease.release()


def test_score_blind_gpu_check_accepts_only_idle_physical_index(tmp_path: Path) -> None:
    fake = _helper(
        tmp_path / "nvidia-smi",
        f"""#!{sys.executable}
import sys
index=sys.argv[sys.argv.index('-i')+1]
if any(arg.startswith('--query-gpu=') for arg in sys.argv):
    print(f'{{index}}, GPU-unit-{{index}}, Tesla K80')
elif any(arg.startswith('--query-compute-apps=') for arg in sys.argv):
    pass
""",
    )
    fake.chmod(0o755)
    check = _gpu_check(2, str(fake))
    assert check["physical_gpu"] == 2
    assert check["available"] is True
    assert check["check_kind"] == "score_blind_nvidia_smi_availability"
    with pytest.raises(Exception, match="physical GPU"):
        _gpu_check(1, str(fake))


def test_private_value_is_redacted_from_logs_and_all_receipts(tmp_path: Path) -> None:
    secret = "unit-secret-value-987654321"
    dispatch_root = tmp_path / "dispatch"
    env_file = _private_env(tmp_path / ".env", secret)
    helper = _helper(
        tmp_path / "print_private.py",
        """import os,sys
value=os.environ['SARVAM_API_KEY']
print(value)
print('api_key='+value, file=sys.stderr)
""",
    )
    submit_job(
        dispatch_root,
        job_id="redaction",
        command=(sys.executable, str(helper)),
        cwd=tmp_path,
        env_file=env_file,
        allow_private=("SARVAM_API_KEY",),
        require_private=("SARVAM_API_KEY",),
        heartbeat_seconds=0.25,
        backend="setsid",
    )
    assert _wait_terminal(dispatch_root, "redaction")["state"] == "completed"
    job_dir = dispatch_root / "jobs" / "redaction"
    assert "[REDACTED]" in (job_dir / "attempts/0001/stdout.log").read_text()
    assert "[REDACTED]" in (job_dir / "attempts/0001/stderr.log").read_text()
    for path in job_dir.rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes(), path


def test_child_receives_frozen_thread_pool_and_cpu_gpu_isolation(tmp_path: Path) -> None:
    dispatch_root = tmp_path / "dispatch"
    env_file = _private_env(tmp_path / ".env")
    observed = tmp_path / "resources.json"
    helper = _helper(
        tmp_path / "resources.py",
        """import json,os,pathlib,sys
names=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']
value={name:os.environ.get(name) for name in names}
value['CUDA_VISIBLE_DEVICES']=os.environ.get('CUDA_VISIBLE_DEVICES')
pathlib.Path(sys.argv[1]).write_text(json.dumps(value,sort_keys=True))
""",
    )
    submit_job(
        dispatch_root,
        job_id="cpu-resources",
        command=(sys.executable, str(helper), str(observed)),
        cwd=tmp_path,
        env_file=env_file,
        heartbeat_seconds=0.25,
        backend="setsid",
    )
    assert _wait_terminal(dispatch_root, "cpu-resources")["state"] == "completed"
    value = json.loads(observed.read_text())
    assert value == {
        "CUDA_VISIBLE_DEVICES": "",
        "MKL_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
    }
    invocation = json.loads(
        (dispatch_root / "jobs/cpu-resources/invocation.json").read_text()
    )
    assert invocation["resource_request"] == {
        "allowed_physical_gpus": [2, 3],
        "gpu": "cpu",
        "max_workers_global": 3,
        "memory_max_bytes": MEMORY_MAX_BYTES,
        "threads": 8,
    }


def test_stale_pid_is_detected_and_resume_preserves_prior_attempt(tmp_path: Path) -> None:
    dispatch_root = tmp_path / "dispatch"
    env_file = _private_env(tmp_path / ".env")
    marker = tmp_path / "resumed.txt"
    helper = _helper(
        tmp_path / "write_marker.py",
        "import pathlib,sys\npathlib.Path(sys.argv[1]).write_text('resumed')\n",
    )
    invocation = build_invocation(
        job_id="stale-resume",
        command=(sys.executable, str(helper), str(marker)),
        cwd=tmp_path,
        env_file=env_file,
        heartbeat_seconds=0.25,
        backend="setsid",
    )
    job_dir = dispatch_root / "jobs" / "stale-resume"
    attempt = job_dir / "attempts" / "0001"
    attempt.mkdir(parents=True)
    _write_once_json(job_dir / "invocation.json", invocation)
    _write_once_json(
        attempt / "dispatch.json",
        {
            "supervisor_pid": 99999999,
            "supervisor_start_marker": "linux:never",
        },
    )
    assert job_status(dispatch_root, "stale-resume")["state"] == "stale"
    resumed = resume_job(dispatch_root, "stale-resume")
    assert resumed["attempt"] == 2
    assert _wait_terminal(dispatch_root, "stale-resume")["state"] == "completed"
    assert marker.read_text() == "resumed"
    assert (attempt / "stale.json").exists()
    assert len(list((job_dir / "attempts").iterdir())) == 2


def test_graceful_stop_writes_terminal_receipt(tmp_path: Path) -> None:
    dispatch_root = tmp_path / "dispatch"
    env_file = _private_env(tmp_path / ".env")
    helper = _helper(tmp_path / "sleep.py", "import time\ntime.sleep(30)\n")
    submit_job(
        dispatch_root,
        job_id="stop-me",
        command=(sys.executable, str(helper)),
        cwd=tmp_path,
        env_file=env_file,
        heartbeat_seconds=0.25,
        backend="setsid",
    )
    deadline = time.monotonic() + 5
    while job_status(dispatch_root, "stop-me")["state"] != "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    stop_job(dispatch_root, "stop-me", grace_seconds=1)
    status = _wait_terminal(dispatch_root, "stop-me")
    assert status["state"] == "stopped"
    exit_receipt = json.loads(
        (dispatch_root / "jobs/stop-me/attempts/0001/exit.json").read_text()
    )
    assert exit_receipt["state"] == "stopped"


def test_command_rejects_credential_arguments(tmp_path: Path) -> None:
    env_file = _private_env(tmp_path / ".env")
    with pytest.raises(Exception, match="credentials"):
        build_invocation(
            job_id="unsafe",
            command=("program", "--api-key=sk_should-not-be-here"),
            cwd=tmp_path,
            env_file=env_file,
        )


def test_systemd_command_has_hard_limits_and_no_secret_value(tmp_path: Path) -> None:
    secret = "must-not-enter-unit-argv-123456"
    command = _systemd_run_command(
        unit="jsmb-unit-test.service",
        project_root=tmp_path,
        supervisor_command=(sys.executable, "-m", "src.jsmb_dispatch", "_supervise"),
    )
    joined = "\n".join(command)
    assert "--user" in command
    assert "--no-block" in command
    assert "--property=CPUQuota=800%" in command
    assert f"--property=MemoryMax={MEMORY_MAX_BYTES}" in command
    assert "--property=Restart=no" in command
    assert "--property=UnsetEnvironment=KAGGLE_API_TOKEN SARVAM_API_KEY" in command
    assert secret not in joined
