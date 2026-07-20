#!/usr/bin/env python3
"""Durable, resource-bounded dispatcher for remote JSMB scientific jobs.

The command submitted by the operator is never passed through a shell.  A
small detached supervisor owns one global CPU-worker lease and, for GPU jobs,
one physical GPU lease for the lifetime of the child.  All operational state
is content-free JSON; private values are loaded only by
``scripts/run_with_private_env.py`` inside the child process.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
DISPATCHER_ID = "jsmb-durable-dispatch-v1"
MAX_WORKERS = 3
THREADS_PER_WORKER = 8
MEMORY_MAX_BYTES = 32 * 1024**3
PHYSICAL_GPUS = (2, 3)
PRIVATE_KEYS = frozenset({"KAGGLE_API_TOKEN", "SARVAM_API_KEY"})
THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_JOB_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SECRET_SHAPE = re.compile(
    r"(?i)(?:Bearer\s+[A-Za-z0-9._~+/=-]{8,}|(?:sk|KGAT)[_-][A-Za-z0-9_-]{8,}|(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*\S+)"
)
_SENSITIVE_OPTION = re.compile(
    r"(?i)^--?(?:api[_-]?key|access[_-]?token|token|password|secret|authorization)(?:=|$)"
)
_TERMINAL_STATES = frozenset({"completed", "failed", "stopped"})
_ACTIVE_STATES = frozenset({"dispatching", "queued", "running", "stopping"})
_STOP_REQUESTED = False


class DispatchError(RuntimeError):
    """The requested operation would violate the durable-dispatch contract."""


class InvocationConflict(DispatchError):
    """A job id is already bound to a different immutable invocation."""


@dataclasses.dataclass(frozen=True)
class LockLease:
    path: Path
    descriptor: int

    def release(self) -> None:
        with contextlib.suppress(OSError):
            fcntl.flock(self.descriptor, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(self.descriptor)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def _canonical_bytes(value: Any) -> bytes:
    try:
        return (
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise DispatchError("dispatcher evidence must be canonical JSON") from exc


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value).rstrip(b"\n")).hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _write_once_json(path: Path, value: Mapping[str, Any]) -> None:
    encoded = _canonical_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != encoded:
            raise InvocationConflict(f"immutable receipt changed: {path}")
        return
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != encoded:
                raise InvocationConflict(f"concurrent immutable receipt changed: {path}")
        _fsync_directory(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DispatchError(f"invalid dispatcher artifact: {path}") from exc
    if not isinstance(value, dict):
        raise DispatchError(f"dispatcher artifact is not an object: {path}")
    return value


def _job_dir(root: Path, job_id: str) -> Path:
    if _JOB_ID.fullmatch(job_id) is None:
        raise DispatchError("job_id must be 1-96 safe filename characters")
    return root.resolve() / "jobs" / job_id


def _attempt_dirs(job_dir: Path) -> list[Path]:
    attempts = job_dir / "attempts"
    if not attempts.exists():
        return []
    return sorted(
        path
        for path in attempts.iterdir()
        if path.is_dir() and re.fullmatch(r"[0-9]{4}", path.name)
    )


def _latest_attempt(job_dir: Path) -> Path | None:
    values = _attempt_dirs(job_dir)
    return values[-1] if values else None


def _try_lock(path: Path) -> LockLease | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    os.fchmod(descriptor, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    return LockLease(path=path, descriptor=descriptor)


@contextlib.contextmanager
def _blocking_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    os.fchmod(descriptor, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _pid_marker(pid: int) -> str | None:
    if pid <= 0:
        return None
    proc_stat = Path(f"/proc/{pid}/stat")
    try:
        # ``comm`` is parenthesized and may itself contain spaces, so split
        # after its final ')' instead of whitespace-tokenizing the full line.
        remainder = proc_stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
        if len(remainder) > 19:
            if remainder[0] == "Z":
                return None
            return f"linux:{remainder[19]}"
    except (OSError, IndexError):
        pass
    try:
        completed = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        completed = None
    if completed is not None:
        value = completed.stdout.strip()
        if completed.returncode == 0 and value:
            return f"ps:{value}"
    # Some managed macOS sandboxes deny ``ps``. Linux production uses the
    # stronger kernel start-tick marker above; this explicit fallback still
    # detects an absent PID and makes the weaker provenance visible.
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return None
    return f"pid-only:{pid}"


def _pid_is_same(pid: int, marker: str | None) -> bool:
    if marker is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    if marker == f"pid-only:{pid}":
        return True
    return _pid_marker(pid) == marker


def _assert_secret_free_command(command: Sequence[str]) -> tuple[str, ...]:
    if not command:
        raise DispatchError("a direct argv command is required after --")
    safe: list[str] = []
    for raw in command:
        value = str(raw)
        if not value or "\x00" in value or "\n" in value or "\r" in value:
            raise DispatchError("command arguments must be nonempty single-line strings")
        if _SECRET_SHAPE.search(value) or _SENSITIVE_OPTION.search(value):
            raise DispatchError("credentials are forbidden in command arguments")
        safe.append(value)
    return tuple(safe)


def build_invocation(
    *,
    job_id: str,
    command: Sequence[str],
    cwd: Path,
    env_file: Path,
    allow_private: Sequence[str] = (),
    require_private: Sequence[str] = (),
    gpu: str = "cpu",
    backend: str = "auto",
    heartbeat_seconds: float = 15.0,
) -> dict[str, Any]:
    _job_dir(Path("."), job_id)
    safe_command = _assert_secret_free_command(command)
    resolved_cwd = cwd.resolve(strict=True)
    if not resolved_cwd.is_dir():
        raise DispatchError("cwd must be a directory")
    resolved_env = env_file.resolve(strict=True)
    allowed = tuple(sorted(set(allow_private)))
    required = tuple(sorted(set(require_private)))
    if set(allowed) - PRIVATE_KEYS:
        raise DispatchError("only the frozen private-key allowlist may be requested")
    if not set(required) <= set(allowed):
        raise DispatchError("required private variables must also be allowlisted")
    if gpu not in {"cpu", "auto", "2", "3"}:
        raise DispatchError("gpu must be cpu, auto, 2, or 3")
    if backend not in {"auto", "systemd", "setsid"}:
        raise DispatchError("backend must be auto, systemd, or setsid")
    if not (0.25 <= float(heartbeat_seconds) <= 300.0):
        raise DispatchError("heartbeat_seconds must be between 0.25 and 300")
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dispatcher_id": DISPATCHER_ID,
        "job_id": job_id,
        "command": list(safe_command),
        "cwd": os.fspath(resolved_cwd),
        "private_env_file": os.fspath(resolved_env),
        "allow_private_names": list(allowed),
        "require_private_names": list(required),
        "resource_request": {
            "gpu": gpu,
            "max_workers_global": MAX_WORKERS,
            "threads": THREADS_PER_WORKER,
            "memory_max_bytes": MEMORY_MAX_BYTES,
            "allowed_physical_gpus": list(PHYSICAL_GPUS),
        },
        "detach_backend": backend,
        "heartbeat_seconds": float(heartbeat_seconds),
        "shell": False,
    }
    body["invocation_sha256"] = _sha256(body)
    return body


def _validate_invocation(value: Mapping[str, Any]) -> None:
    claimed = value.get("invocation_sha256")
    if not isinstance(claimed, str) or _SHA256.fullmatch(claimed) is None:
        raise DispatchError("invocation hash is missing or invalid")
    body = dict(value)
    del body["invocation_sha256"]
    if _sha256(body) != claimed:
        raise DispatchError("immutable invocation hash mismatch")
    _assert_secret_free_command(value.get("command", []))
    resources = value.get("resource_request")
    if not isinstance(resources, dict):
        raise DispatchError("resource request is invalid")
    if resources.get("max_workers_global") != MAX_WORKERS:
        raise DispatchError("worker ceiling differs from the frozen limit")
    if resources.get("threads") != THREADS_PER_WORKER:
        raise DispatchError("thread count differs from the frozen limit")
    if resources.get("memory_max_bytes") != MEMORY_MAX_BYTES:
        raise DispatchError("memory ceiling differs from the frozen limit")
    if resources.get("allowed_physical_gpus") != list(PHYSICAL_GPUS):
        raise DispatchError("physical GPU allowlist differs from the frozen limit")
    if value.get("detach_backend") not in {"auto", "systemd", "setsid"}:
        raise DispatchError("detach backend is invalid")


def _status_payload(
    invocation: Mapping[str, Any],
    attempt: int,
    state: str,
    **extra: Any,
) -> dict[str, Any]:
    value = {
        "schema_version": SCHEMA_VERSION,
        "dispatcher_id": DISPATCHER_ID,
        "job_id": invocation["job_id"],
        "invocation_sha256": invocation["invocation_sha256"],
        "attempt": attempt,
        "state": state,
        "updated_at": _utc_now(),
    }
    value.update(extra)
    return value


def _load_dispatch(attempt_dir: Path) -> dict[str, Any] | None:
    path = attempt_dir / "dispatch.json"
    return _read_object(path) if path.exists() else None


def _classify(job_dir: Path) -> dict[str, Any]:
    invocation_path = job_dir / "invocation.json"
    if not invocation_path.exists():
        return {"state": "unknown", "job_id": job_dir.name}
    invocation = _read_object(invocation_path)
    _validate_invocation(invocation)
    attempt_dir = _latest_attempt(job_dir)
    if attempt_dir is None:
        return _status_payload(invocation, 0, "created")
    attempt = int(attempt_dir.name)
    exit_path = attempt_dir / "exit.json"
    if exit_path.exists():
        value = _read_object(exit_path)
        return _status_payload(
            invocation,
            attempt,
            str(value["state"]),
            returncode=value.get("returncode"),
            finished_at=value.get("finished_at"),
        )
    child_path = attempt_dir / "pid.json"
    if child_path.exists():
        child = _read_object(child_path)
        pid = int(child["child_pid"])
        if _pid_is_same(pid, child.get("child_start_marker")):
            current = (
                _read_object(attempt_dir / "status.json")
                if (attempt_dir / "status.json").exists()
                else {}
            )
            state = str(current.get("state", "running"))
            return _status_payload(
                invocation,
                attempt,
                state if state in _ACTIVE_STATES else "running",
                child_pid=pid,
                physical_gpu=child.get("physical_gpu"),
                worker_slot=child.get("worker_slot"),
                cpu_affinity=child.get("cpu_affinity", []),
            )
    supervisor_path = attempt_dir / "supervisor.json"
    if supervisor_path.exists():
        supervisor = _read_object(supervisor_path)
        pid = int(supervisor["supervisor_pid"])
        if _pid_is_same(pid, supervisor.get("supervisor_start_marker")):
            current = (
                _read_object(attempt_dir / "status.json")
                if (attempt_dir / "status.json").exists()
                else {}
            )
            state = str(current.get("state", "dispatching"))
            return _status_payload(
                invocation,
                attempt,
                state if state in _ACTIVE_STATES else "dispatching",
                supervisor_pid=pid,
                backend=supervisor.get("backend"),
                systemd_unit=supervisor.get("systemd_unit"),
                physical_gpu=current.get("physical_gpu"),
                worker_slot=current.get("worker_slot"),
            )
    dispatch = _load_dispatch(attempt_dir)
    if dispatch is not None:
        raw_pid = dispatch.get("supervisor_pid")
        if raw_pid is not None and _pid_is_same(
            int(raw_pid), dispatch.get("supervisor_start_marker")
        ):
            current = (
                _read_object(attempt_dir / "status.json")
                if (attempt_dir / "status.json").exists()
                else {}
            )
            state = str(current.get("state", "dispatching"))
            return _status_payload(
                invocation,
                attempt,
                state if state in _ACTIVE_STATES else "dispatching",
                supervisor_pid=int(raw_pid),
                backend=dispatch.get("backend"),
                physical_gpu=current.get("physical_gpu"),
                worker_slot=current.get("worker_slot"),
            )
        unit = dispatch.get("systemd_unit")
        if isinstance(unit, str) and _systemd_unit_active(unit):
            current = (
                _read_object(attempt_dir / "status.json")
                if (attempt_dir / "status.json").exists()
                else {}
            )
            state = str(current.get("state", "dispatching"))
            return _status_payload(
                invocation,
                attempt,
                state if state in _ACTIVE_STATES else "dispatching",
                backend=dispatch.get("backend"),
                systemd_unit=unit,
                physical_gpu=current.get("physical_gpu"),
                worker_slot=current.get("worker_slot"),
            )
    stale = _status_payload(invocation, attempt, "stale")
    stale_receipt = attempt_dir / "stale.json"
    if not stale_receipt.exists():
        try:
            _write_once_json(stale_receipt, stale)
        except InvocationConflict:
            # Another read-only status process won the immutable stale-receipt
            # race. Its receipt remains authoritative; status is still safe.
            pass
    _atomic_json(attempt_dir / "status.json", stale)
    return stale


def job_status(root: Path, job_id: str) -> dict[str, Any]:
    return _classify(_job_dir(root, job_id))


def _sanitized_environment() -> dict[str, str]:
    environment = dict(os.environ)
    for name in PRIVATE_KEYS:
        environment.pop(name, None)
    return environment


def _systemd_user_available() -> bool:
    systemctl = shutil.which("systemctl")
    systemd_run = shutil.which("systemd-run")
    if not systemctl or not systemd_run:
        return False
    try:
        completed = subprocess.run(
            [systemctl, "--user", "show", "--property=Version", "--value"],
            env=_sanitized_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _unit_name(invocation: Mapping[str, Any], attempt: int) -> str:
    digest = str(invocation["invocation_sha256"])[:20]
    return f"jsmb-{digest}-a{attempt:04d}.service"


def _systemd_run_command(
    *,
    unit: str,
    project_root: Path,
    supervisor_command: Sequence[str],
) -> list[str]:
    binary = shutil.which("systemd-run") or "systemd-run"
    return [
        binary,
        "--user",
        "--no-block",
        f"--unit={unit}",
        f"--working-directory={project_root}",
        "--property=Type=exec",
        "--property=Restart=no",
        "--property=KillMode=control-group",
        "--property=CPUQuota=800%",
        f"--property=MemoryMax={MEMORY_MAX_BYTES}",
        "--property=TasksMax=512",
        "--property=UMask=0077",
        "--property=StandardOutput=journal",
        "--property=StandardError=journal",
        "--property=UnsetEnvironment=KAGGLE_API_TOKEN SARVAM_API_KEY",
        "--",
        *supervisor_command,
    ]


def _systemd_unit_active(unit: str) -> bool:
    systemctl = shutil.which("systemctl")
    if not systemctl:
        return False
    try:
        completed = subprocess.run(
            [systemctl, "--user", "is-active", "--quiet", unit],
            env=_sanitized_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _spawn_attempt(root: Path, job_dir: Path, invocation: Mapping[str, Any]) -> dict[str, Any]:
    attempts = _attempt_dirs(job_dir)
    number = int(attempts[-1].name) + 1 if attempts else 1
    attempt_dir = job_dir / "attempts" / f"{number:04d}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    token = secrets.token_hex(16)
    created = _status_payload(invocation, number, "dispatching")
    _write_once_json(attempt_dir / "created.json", created)
    _atomic_json(attempt_dir / "status.json", created)
    dispatcher_log = attempt_dir / "dispatcher.log"
    descriptor = os.open(dispatcher_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(descriptor, 0o600)
    os.close(descriptor)
    project_root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        "-m",
        "src.jsmb_dispatch",
        "--root",
        os.fspath(root.resolve()),
        "_supervise",
        "--job-id",
        str(invocation["job_id"]),
        "--attempt",
        str(number),
        "--token",
        token,
    ]
    preference = str(invocation["detach_backend"])
    use_systemd = preference == "systemd" or (
        preference == "auto" and _systemd_user_available()
    )
    if preference == "systemd" and not _systemd_user_available():
        raise DispatchError("systemd user manager is required but unavailable")
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "job_id": invocation["job_id"],
        "invocation_sha256": invocation["invocation_sha256"],
        "attempt": number,
        "dispatched_at": _utc_now(),
        "dispatch_token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
    }
    if use_systemd:
        unit = _unit_name(invocation, number)
        completed = subprocess.run(
            _systemd_run_command(
                unit=unit,
                project_root=project_root,
                supervisor_command=command,
            ),
            cwd=project_root,
            env=_sanitized_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
        if completed.returncode != 0:
            raise DispatchError("systemd user unit launch failed")
        receipt.update(
            {
                "backend": "systemd-user-transient-unit",
                "systemd_unit": unit,
                "supervisor_pid": None,
                "supervisor_start_marker": None,
                "detachment": "systemd_user_linger_transient_unit",
                "cpu_quota_percent": 800,
                "memory_max_bytes": MEMORY_MAX_BYTES,
                "restart_policy": "no",
                "journal_unit": unit,
            }
        )
    else:
        descriptor = os.open(
            dispatcher_log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
        )
        try:
            process = subprocess.Popen(
                command,
                cwd=project_root,
                env=_sanitized_environment(),
                stdin=subprocess.DEVNULL,
                stdout=descriptor,
                stderr=descriptor,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            os.close(descriptor)
        marker = None
        for _ in range(20):
            marker = _pid_marker(process.pid)
            if marker is not None:
                break
            time.sleep(0.01)
        receipt.update(
            {
                "backend": "setsid-fallback",
                "supervisor_pid": process.pid,
                "supervisor_start_marker": marker,
                "detachment": "start_new_session_equivalent_to_setsid_nohup",
                "memory_max_bytes": MEMORY_MAX_BYTES,
                "restart_policy": "no",
            }
        )
    _write_once_json(attempt_dir / "dispatch.json", receipt)
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        status = _classify(job_dir)
        if status["state"] not in {"dispatching", "created"}:
            return status
        time.sleep(0.02)
    return _classify(job_dir)


def submit_job(
    root: Path,
    *,
    job_id: str,
    command: Sequence[str],
    cwd: Path,
    env_file: Path,
    allow_private: Sequence[str] = (),
    require_private: Sequence[str] = (),
    gpu: str = "cpu",
    backend: str = "auto",
    heartbeat_seconds: float = 15.0,
) -> dict[str, Any]:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    job_dir = _job_dir(root, job_id)
    invocation = build_invocation(
        job_id=job_id,
        command=command,
        cwd=cwd,
        env_file=env_file,
        allow_private=allow_private,
        require_private=require_private,
        gpu=gpu,
        backend=backend,
        heartbeat_seconds=heartbeat_seconds,
    )
    with _blocking_lock(root / "locks" / f"job-{job_id}.lock"):
        job_dir.mkdir(parents=True, exist_ok=True)
        invocation_path = job_dir / "invocation.json"
        _write_once_json(invocation_path, invocation)
        current = _classify(job_dir)
        if current["state"] in _ACTIVE_STATES | _TERMINAL_STATES:
            return current
        if current["state"] not in {"created", "stale"}:
            raise DispatchError(f"cannot launch job in state {current['state']}")
        return _spawn_attempt(root, job_dir, invocation)


def resume_job(root: Path, job_id: str) -> dict[str, Any]:
    root = root.resolve()
    job_dir = _job_dir(root, job_id)
    with _blocking_lock(root / "locks" / f"job-{job_id}.lock"):
        invocation = _read_object(job_dir / "invocation.json")
        _validate_invocation(invocation)
        current = _classify(job_dir)
        if current["state"] in _ACTIVE_STATES or current["state"] == "completed":
            return current
        if current["state"] not in {"failed", "stopped", "stale", "created"}:
            raise DispatchError(f"cannot resume job in state {current['state']}")
        return _spawn_attempt(root, job_dir, invocation)


def _gpu_check(index: int, nvidia_smi: str | None = None) -> dict[str, Any]:
    if index not in PHYSICAL_GPUS:
        raise DispatchError("only physical GPU 2 or 3 may be inspected")
    binary = nvidia_smi or shutil.which("nvidia-smi")
    if not binary:
        raise DispatchError("nvidia-smi is unavailable")
    environment = _sanitized_environment()
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    identity = subprocess.run(
        [
            binary,
            "-i",
            str(index),
            "--query-gpu=index,uuid,name",
            "--format=csv,noheader,nounits",
        ],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=15,
        check=False,
    )
    if identity.returncode != 0 or not identity.stdout.strip():
        raise DispatchError(f"physical GPU {index} identity check failed")
    parts = [part.strip() for part in identity.stdout.strip().split(",", 2)]
    if len(parts) != 3 or parts[0] != str(index):
        raise DispatchError("nvidia-smi returned a different physical GPU index")
    processes = subprocess.run(
        [
            binary,
            "-i",
            str(index),
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=15,
        check=False,
    )
    if processes.returncode != 0:
        raise DispatchError(f"physical GPU {index} process check failed")
    active = [line.strip() for line in processes.stdout.splitlines() if line.strip().isdigit()]
    return {
        "schema_version": SCHEMA_VERSION,
        "check_kind": "score_blind_nvidia_smi_availability",
        "checked_at": _utc_now(),
        "physical_gpu": index,
        "gpu_uuid": parts[1],
        "gpu_name": parts[2],
        "active_compute_process_count": len(active),
        "available": not active,
    }


def _stop_requested(attempt_dir: Path) -> bool:
    return _STOP_REQUESTED or (attempt_dir / "stop_request.json").exists()


def _heartbeat(
    attempt_dir: Path,
    invocation: Mapping[str, Any],
    attempt: int,
    state: str,
    **extra: Any,
) -> None:
    value = _status_payload(invocation, attempt, state, **extra)
    _atomic_json(attempt_dir / "heartbeat.json", value)
    _atomic_json(attempt_dir / "status.json", value)


def _wait_for_worker(
    root: Path,
    attempt_dir: Path,
    invocation: Mapping[str, Any],
    attempt: int,
    heartbeat_seconds: float,
    physical_gpu: int | None,
) -> tuple[int, LockLease] | None:
    while not _stop_requested(attempt_dir):
        for slot in range(MAX_WORKERS):
            lease = _try_lock(root / "locks" / f"worker-{slot}.lock")
            if lease is not None:
                return slot, lease
        _heartbeat(
            attempt_dir,
            invocation,
            attempt,
            "queued",
            queue_reason="global_worker_limit",
            physical_gpu=physical_gpu,
        )
        time.sleep(min(heartbeat_seconds, 1.0))
    return None


def _cpu_affinity_for_slot(slot: int) -> tuple[int, ...]:
    """Return a disjoint, inherited eight-CPU lease on Linux.

    Native thread variables remain the portable bound.  Linux affinity adds
    an OS-enforced ceiling and is inherited by grandchildren, so a campaign
    command cannot accidentally escape the global 3 x 8 allocation merely by
    creating its own process pool.
    """

    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:
        return ()
    available = sorted(int(value) for value in getter(0))
    start = slot * THREADS_PER_WORKER
    selected = tuple(available[start : start + THREADS_PER_WORKER])
    if len(selected) != THREADS_PER_WORKER:
        raise DispatchError("host affinity cannot provide three disjoint eight-CPU slots")
    return selected


def _configure_child_limits(cpus: tuple[int, ...]) -> None:
    if cpus:
        os.sched_setaffinity(0, cpus)
    # macOS reports RLIMIT_AS but rejects finite values. The production Linux
    # path has both this inherited limit and systemd MemoryMax.
    if sys.platform.startswith("linux"):
        _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        ceiling = MEMORY_MAX_BYTES
        if hard != resource.RLIM_INFINITY:
            ceiling = min(ceiling, int(hard))
        resource.setrlimit(resource.RLIMIT_AS, (ceiling, ceiling))


def _wait_for_gpu(
    root: Path,
    attempt_dir: Path,
    invocation: Mapping[str, Any],
    attempt: int,
    heartbeat_seconds: float,
) -> tuple[int, LockLease, dict[str, Any]] | None:
    requested = str(invocation["resource_request"]["gpu"])
    candidates = PHYSICAL_GPUS if requested == "auto" else (int(requested),)
    while not _stop_requested(attempt_dir):
        reasons: list[str] = []
        for index in candidates:
            lease = _try_lock(root / "locks" / f"gpu-{index}.lock")
            if lease is None:
                reasons.append(f"gpu{index}_leased")
                continue
            try:
                check = _gpu_check(index)
            except Exception:
                lease.release()
                raise
            if check["available"]:
                return index, lease, check
            reasons.append(f"gpu{index}_external_process")
            lease.release()
        _heartbeat(
            attempt_dir,
            invocation,
            attempt,
            "queued",
            queue_reason=",".join(reasons) or "gpu_unavailable",
        )
        time.sleep(min(heartbeat_seconds, 2.0))
    return None


def _write_exit(
    attempt_dir: Path,
    invocation: Mapping[str, Any],
    attempt: int,
    *,
    state: str,
    returncode: int | None,
    started_at: str | None,
    physical_gpu: int | None,
    worker_slot: int | None,
    cpu_affinity: Sequence[int] = (),
    failure_class: str | None = None,
) -> dict[str, Any]:
    value = {
        "schema_version": SCHEMA_VERSION,
        "dispatcher_id": DISPATCHER_ID,
        "job_id": invocation["job_id"],
        "invocation_sha256": invocation["invocation_sha256"],
        "attempt": attempt,
        "state": state,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "returncode": returncode,
        "physical_gpu": physical_gpu,
        "worker_slot": worker_slot,
        "cpu_affinity": list(cpu_affinity),
        "failure_class": failure_class,
        "failure_preserved": state == "failed",
    }
    _write_once_json(attempt_dir / "exit.json", value)
    _atomic_json(attempt_dir / "status.json", _status_payload(
        invocation,
        attempt,
        state,
        returncode=returncode,
        finished_at=value["finished_at"],
        physical_gpu=physical_gpu,
        worker_slot=worker_slot,
        cpu_affinity=list(cpu_affinity),
    ))
    return value


def _signal_handler(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def _supervise(root: Path, job_id: str, attempt: int, token: str) -> int:
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    root = root.resolve()
    job_dir = _job_dir(root, job_id)
    attempt_dir = job_dir / "attempts" / f"{attempt:04d}"
    invocation = _read_object(job_dir / "invocation.json")
    _validate_invocation(invocation)
    dispatch_path = attempt_dir / "dispatch.json"
    # Parent and detached supervisor race by a few milliseconds.  Refuse to
    # run if the content-free token is not committed promptly.
    deadline = time.monotonic() + 5.0
    dispatch: dict[str, Any] | None = None
    token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
    while time.monotonic() < deadline:
        if dispatch_path.exists():
            dispatch = _read_object(dispatch_path)
            break
        time.sleep(0.01)
    if dispatch is None or dispatch.get("dispatch_token_sha256") != token_hash:
        return 70
    _write_once_json(
        attempt_dir / "supervisor.json",
        {
            "schema_version": SCHEMA_VERSION,
            "job_id": job_id,
            "attempt": attempt,
            "supervisor_pid": os.getpid(),
            "supervisor_start_marker": _pid_marker(os.getpid()),
            "started_at": _utc_now(),
            "backend": dispatch.get("backend"),
            "systemd_unit": dispatch.get("systemd_unit"),
        },
    )
    heartbeat_seconds = float(invocation["heartbeat_seconds"])
    gpu_lease: LockLease | None = None
    worker_lease: LockLease | None = None
    physical_gpu: int | None = None
    worker_slot: int | None = None
    cpu_affinity: tuple[int, ...] = ()
    started_at: str | None = None
    child: subprocess.Popen[bytes] | None = None
    try:
        requested_gpu = str(invocation["resource_request"]["gpu"])
        gpu_check: dict[str, Any] | None = None
        if requested_gpu != "cpu":
            acquired = _wait_for_gpu(
                root,
                attempt_dir,
                invocation,
                attempt,
                heartbeat_seconds,
            )
            if acquired is None:
                _write_exit(
                    attempt_dir,
                    invocation,
                    attempt,
                    state="stopped",
                    returncode=None,
                    started_at=None,
                    physical_gpu=None,
                    worker_slot=None,
                )
                return 0
            physical_gpu, gpu_lease, gpu_check = acquired
        worker = _wait_for_worker(
            root,
            attempt_dir,
            invocation,
            attempt,
            heartbeat_seconds,
            physical_gpu,
        )
        if worker is None:
            _write_exit(
                attempt_dir,
                invocation,
                attempt,
                state="stopped",
                returncode=None,
                started_at=None,
                physical_gpu=physical_gpu,
                worker_slot=None,
            )
            return 0
        worker_slot, worker_lease = worker
        cpu_affinity = _cpu_affinity_for_slot(worker_slot)
        if physical_gpu is not None:
            # Recheck after any worker-queue delay; this remains outcome blind.
            gpu_check = _gpu_check(physical_gpu)
            if not gpu_check["available"]:
                raise DispatchError("reserved physical GPU became busy before launch")
            _write_once_json(attempt_dir / "gpu_availability.json", gpu_check)
        if _stop_requested(attempt_dir):
            _write_exit(
                attempt_dir,
                invocation,
                attempt,
                state="stopped",
                returncode=None,
                started_at=None,
                physical_gpu=physical_gpu,
                worker_slot=worker_slot,
            )
            return 0

        project_root = Path(__file__).resolve().parents[1]
        wrapper = project_root / "scripts" / "run_with_private_env.py"
        stdout_log = attempt_dir / "stdout.log"
        stderr_log = attempt_dir / "stderr.log"
        command = [
            sys.executable,
            os.fspath(wrapper),
            "--env-file",
            str(invocation["private_env_file"]),
        ]
        for name in invocation["allow_private_names"]:
            command.extend(("--allow", str(name)))
        for name in invocation["require_private_names"]:
            command.extend(("--require", str(name)))
        command.extend(
            (
                "--stdout-log",
                os.fspath(stdout_log),
                "--stderr-log",
                os.fspath(stderr_log),
                "--",
            )
        )
        command.extend(str(value) for value in invocation["command"])
        environment = _sanitized_environment()
        for name in THREAD_ENV:
            environment[name] = str(THREADS_PER_WORKER)
        environment["CUDA_VISIBLE_DEVICES"] = (
            "" if physical_gpu is None else str(physical_gpu)
        )
        environment["JSMB_PHYSICAL_GPU"] = (
            "none" if physical_gpu is None else str(physical_gpu)
        )
        environment["JSMB_DISPATCH_JOB_ID"] = job_id
        environment["JSMB_DISPATCH_ATTEMPT"] = str(attempt)
        dispatcher_fd = os.open(
            attempt_dir / "dispatcher.log",
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            child = subprocess.Popen(
                command,
                cwd=str(invocation["cwd"]),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=dispatcher_fd,
                stderr=dispatcher_fd,
                start_new_session=True,
                close_fds=True,
                preexec_fn=lambda: _configure_child_limits(cpu_affinity),
            )
        finally:
            os.close(dispatcher_fd)
        marker = None
        for _ in range(20):
            marker = _pid_marker(child.pid)
            if marker is not None:
                break
            time.sleep(0.01)
        started_at = _utc_now()
        start_receipt = {
            "schema_version": SCHEMA_VERSION,
            "job_id": job_id,
            "invocation_sha256": invocation["invocation_sha256"],
            "attempt": attempt,
            "started_at": started_at,
            "supervisor_pid": os.getpid(),
            "physical_gpu": physical_gpu,
            "cuda_visible_devices": "cpu-disabled" if physical_gpu is None else physical_gpu,
            "worker_slot": worker_slot,
            "threads": THREADS_PER_WORKER,
            "memory_max_bytes": MEMORY_MAX_BYTES,
            "cpu_affinity": list(cpu_affinity),
        }
        _write_once_json(attempt_dir / "start.json", start_receipt)
        _write_once_json(
            attempt_dir / "pid.json",
            {
                "schema_version": SCHEMA_VERSION,
                "job_id": job_id,
                "attempt": attempt,
                "child_pid": child.pid,
                # start_new_session=True guarantees PGID == child PID even if
                # a very short-lived wrapper exits before this receipt.
                "child_pgid": child.pid,
                "child_start_marker": marker,
                "physical_gpu": physical_gpu,
                "worker_slot": worker_slot,
                "cpu_affinity": list(cpu_affinity),
            },
        )
        stopping_at: float | None = None
        grace_seconds = 30.0
        while True:
            returncode = child.poll()
            if returncode is not None:
                state = "stopped" if stopping_at is not None else (
                    "completed" if returncode == 0 else "failed"
                )
                _write_exit(
                    attempt_dir,
                    invocation,
                    attempt,
                    state=state,
                    returncode=int(returncode),
                    started_at=started_at,
                    physical_gpu=physical_gpu,
                    worker_slot=worker_slot,
                    cpu_affinity=list(cpu_affinity),
                    failure_class=None if returncode == 0 else "child_nonzero_exit",
                )
                return 0 if returncode == 0 or stopping_at is not None else int(returncode)
            if _stop_requested(attempt_dir) and stopping_at is None:
                stopping_at = time.monotonic()
                request_path = attempt_dir / "stop_request.json"
                if request_path.exists():
                    grace_seconds = float(_read_object(request_path).get("grace_seconds", 30.0))
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
                _heartbeat(
                    attempt_dir,
                    invocation,
                    attempt,
                    "stopping",
                    child_pid=child.pid,
                    physical_gpu=physical_gpu,
                    worker_slot=worker_slot,
                    cpu_affinity=list(cpu_affinity),
                )
            elif stopping_at is not None and time.monotonic() - stopping_at >= grace_seconds:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
            else:
                _heartbeat(
                    attempt_dir,
                    invocation,
                    attempt,
                    "running",
                    child_pid=child.pid,
                    physical_gpu=physical_gpu,
                    worker_slot=worker_slot,
                    cpu_affinity=list(cpu_affinity),
                )
            time.sleep(min(heartbeat_seconds, 1.0 if stopping_at is not None else heartbeat_seconds))
    except Exception as exc:
        if child is not None and child.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=5)
            if child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
        _write_exit(
            attempt_dir,
            invocation,
            attempt,
            state="failed",
            returncode=None,
            started_at=started_at,
            physical_gpu=physical_gpu,
            worker_slot=worker_slot,
            cpu_affinity=list(cpu_affinity),
            failure_class=type(exc).__name__,
        )
        # Never render exception text: a child/tool error could echo a token.
        return 70
    finally:
        if worker_lease is not None:
            worker_lease.release()
        if gpu_lease is not None:
            gpu_lease.release()


def stop_job(root: Path, job_id: str, grace_seconds: float = 30.0) -> dict[str, Any]:
    if not (1.0 <= float(grace_seconds) <= 300.0):
        raise DispatchError("grace_seconds must be between 1 and 300")
    root = root.resolve()
    job_dir = _job_dir(root, job_id)
    with _blocking_lock(root / "locks" / f"job-{job_id}.lock"):
        current = _classify(job_dir)
        if current["state"] in _TERMINAL_STATES | {"stale", "unknown", "created"}:
            return current
        attempt_dir = _latest_attempt(job_dir)
        assert attempt_dir is not None
        request_path = attempt_dir / "stop_request.json"
        if not request_path.exists():
            _write_once_json(
                request_path,
                {
                    "schema_version": SCHEMA_VERSION,
                    "job_id": job_id,
                    "attempt": int(attempt_dir.name),
                    "requested_at": _utc_now(),
                    "grace_seconds": float(grace_seconds),
                },
            )
        dispatch = _load_dispatch(attempt_dir)
        signaled = False
        supervisor_path = attempt_dir / "supervisor.json"
        if supervisor_path.exists():
            supervisor = _read_object(supervisor_path)
            pid = int(supervisor["supervisor_pid"])
            if _pid_is_same(pid, supervisor.get("supervisor_start_marker")):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGTERM)
                    signaled = True
        if not signaled and dispatch is not None and dispatch.get("supervisor_pid") is not None:
            pid = int(dispatch["supervisor_pid"])
            if _pid_is_same(pid, dispatch.get("supervisor_start_marker")):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGTERM)
                    signaled = True
        if not signaled and dispatch is not None and isinstance(
            dispatch.get("systemd_unit"), str
        ):
            systemctl = shutil.which("systemctl")
            if systemctl:
                subprocess.run(
                    [
                        systemctl,
                        "--user",
                        "kill",
                        "--kill-whom=main",
                        "--signal=SIGTERM",
                        str(dispatch["systemd_unit"]),
                    ],
                    env=_sanitized_environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
        return _classify(job_dir)


def list_jobs(root: Path) -> list[dict[str, Any]]:
    jobs = root.resolve() / "jobs"
    if not jobs.exists():
        return []
    return [job_status(root, path.name) for path in sorted(jobs.iterdir()) if path.is_dir()]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="action", required=True)
    launch = subparsers.add_parser("launch", help="immutably submit a detached job")
    launch.add_argument("--job-id", required=True)
    launch.add_argument("--cwd", required=True, type=Path)
    launch.add_argument("--env-file", required=True, type=Path)
    launch.add_argument("--allow-private", action="append", default=[])
    launch.add_argument("--require-private", action="append", default=[])
    launch.add_argument("--gpu", choices=("cpu", "auto", "2", "3"), default="cpu")
    launch.add_argument(
        "--backend", choices=("auto", "systemd", "setsid"), default="auto"
    )
    launch.add_argument("--heartbeat-seconds", type=float, default=15.0)
    launch.add_argument("command", nargs=argparse.REMAINDER)
    resume = subparsers.add_parser("resume", help="resume the same immutable invocation")
    resume.add_argument("--job-id", required=True)
    status = subparsers.add_parser("status", help="show one current status")
    status.add_argument("--job-id", required=True)
    stop = subparsers.add_parser("stop", help="request graceful process-group termination")
    stop.add_argument("--job-id", required=True)
    stop.add_argument("--grace-seconds", type=float, default=30.0)
    subparsers.add_parser("list", help="list current job states")
    supervise = subparsers.add_parser("_supervise", help=argparse.SUPPRESS)
    supervise.add_argument("--job-id", required=True)
    supervise.add_argument("--attempt", type=int, required=True)
    supervise.add_argument("--token", required=True)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        if args.action == "launch":
            command = list(args.command)
            if command and command[0] == "--":
                command = command[1:]
            result = submit_job(
                args.root,
                job_id=args.job_id,
                command=command,
                cwd=args.cwd,
                env_file=args.env_file,
                allow_private=args.allow_private,
                require_private=args.require_private,
                gpu=args.gpu,
                backend=args.backend,
                heartbeat_seconds=args.heartbeat_seconds,
            )
        elif args.action == "resume":
            result = resume_job(args.root, args.job_id)
        elif args.action == "status":
            result = job_status(args.root, args.job_id)
        elif args.action == "stop":
            result = stop_job(args.root, args.job_id, args.grace_seconds)
        elif args.action == "list":
            result = {"jobs": list_jobs(args.root)}
        elif args.action == "_supervise":
            raise SystemExit(_supervise(args.root, args.job_id, args.attempt, args.token))
        else:  # pragma: no cover - argparse makes this unreachable
            parser.error("unknown action")
            return
    except DispatchError as exc:
        parser.exit(2, f"dispatcher error: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
