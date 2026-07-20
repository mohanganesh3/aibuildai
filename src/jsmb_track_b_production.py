#!/usr/bin/env python3
"""Production composition for the locked 480-cell JSMB Track-B run.

The lower-level :mod:`src.jsmb_track_b_runner` deliberately receives provider
callables so that its ownership, atomicity, and policy-isolation invariants can
be tested without a dataset.  This module is the production binding for those
callables.  It has four fail-closed inputs:

* audited ``prepared/public`` task trees loaded by ``load_prepared_public``;
* completed, hash-verified A-open ``manager_designer`` bundles;
* canonical admitted-source or explicit-abstention artifacts for the two
  external data states; and
* the existing public-only OOF physical executor.

No private grader, test-label path, network client, mock planner, or synthetic
metric seam is accepted here.  The resulting ``TrackBPhysicalRunner`` retains
its exact 4 x 5 x 8 x 3 frame, three-worker ceiling, atomic resume contract,
and post-Track-A oracle gate.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import pickle
import re
import resource
import signal
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.jsmb_aopen import (
    AOpenPlan,
    CompiledCandidate,
    TaskContext,
    compile_candidate,
    parse_designer_response,
)
from src.jsmb_aopen_physical_bridge import hash_in_memory
from src.jsmb_aopen_runner import _verify_bundle
from src.jsmb_datasets import PreparedPublicDataset, load_prepared_public
from src.jsmb_dispatch import (
    DISPATCHER_ID,
    MAX_WORKERS as DISPATCHER_MAX_WORKERS,
    MEMORY_MAX_BYTES,
    PHYSICAL_GPUS,
    THREADS_PER_WORKER,
    DispatchError,
    _validate_invocation as _validate_dispatcher_invocation,
)
from src.jsmb_physical import PhysicalTask, PublicFold, PublicTrainingData
from src.jsmb_sources import ALLOWED_LICENSES
from src.jsmb_track_b import canonical_json, stable_hash
from src.jsmb_track_b_runner import (
    CELL_WALL_LIMIT_S,
    CellExecutionFailure,
    EXPECTED_PHYSICAL_CELLS,
    LOCKED_DATA_STATES,
    LOCKED_MODEL_STATES,
    LOCKED_TASKS,
    LOCKED_TRAINING_SEEDS,
    TrackAClosureReceipt,
    TrackBPhysicalRunner,
    TrackBProviders,
    TrackBPublicData,
    TrackBRunnerConfig,
    TrackBRunnerError,
    default_physical_executor,
)


SCHEMA_VERSION = "jsmb-track-b-production-v1"
TRANSFORM_VERSION = "jsmb-track-b-data-states-v1"
EXTERNAL_ARTIFACT_VERSION = "jsmb-track-b-external-source-v1"
CANDIDATE_VERSION = "jsmb-track-b-aopen-bundle-candidates-v1"
PUBLIC_PROVIDER_VERSION = "jsmb-track-b-prepared-public-v1"
EXECUTOR_VERSION = "jsmb-track-b-hard-timeout-oof-executor-v1"
DISPATCHER_CONTRACT_VERSION = "jsmb-track-b-dispatcher-contract-v1"
POSTSEAL_BENCHMARK_VERSION = "jsmb-track-b-postseal-cli-v1"
EXTERNAL_STATES = ("external_source_1", "external_source_2")
TRAINING_TO_AGENT_SEED = {17: 0, 29: 1, 43: 2}
MAX_EXTERNAL_ARTIFACT_BYTES = 64 * 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_SECRET_RES = (
    re.compile(r"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}"),
)
_CONFIG_FIELDS = {
    "schema_version",
    "data_root",
    "aopen_root",
    "external_root",
    "output_root",
    "worker_count",
    "threads_per_worker",
}
_DISPATCHER_RECEIPT_FIELDS = {
    "schema_version",
    "role",
    "worker_id",
    "worker_count",
    "track_b_invocation_sha256",
    "track_b_config_path",
    "track_b_config_file_sha256",
    "dispatcher_invocation_path",
    "dispatcher_invocation_file_sha256",
    "dispatcher_invocation_sha256",
    "dispatcher_job_id",
    "resource_request",
    "command_sha256",
    "receipt_sha256",
}
_EXTERNAL_FIELDS = {
    "schema_version",
    "task_id",
    "data_state",
    "decision",
    "source_id",
    "license_id",
    "approved",
    "overlap_audit_passed",
    "is_competition_rehost",
    "contains_test_labels",
    "train_inputs",
    "train_targets",
    "reason",
    "content_sha256",
}


class TrackBProductionError(TrackBRunnerError):
    """Production input, plan bundle, transform, or configuration is invalid."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_line(value: Any) -> bytes:
    return canonical_json(value) + b"\n"


def _reject_secrets(value: Any, path: str = "value") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if normalized in {
                "api_key",
                "password",
                "private_labels",
                "private_path",
                "private_score",
                "secret",
                "test_labels",
                "token",
                "y_private",
                "y_test",
            }:
                raise TrackBProductionError(f"forbidden field at {path}.{key}")
            _reject_secrets(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_secrets(item, f"{path}[{index}]")
    elif isinstance(value, str) and any(pattern.search(value) for pattern in _SECRET_RES):
        raise TrackBProductionError(f"credential-shaped value at {path}")


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _reject_symlink_chain(path: Path, *, allow_missing_leaf: bool = False) -> None:
    absolute = _absolute(path)
    current = absolute
    first = True
    while True:
        if current.exists() or current.is_symlink():
            if current.is_symlink():
                raise TrackBProductionError(f"path may not traverse a symlink: {path}")
        elif not (allow_missing_leaf and first):
            raise TrackBProductionError(f"required path is missing: {path}")
        if current.parent == current:
            break
        first = False
        current = current.parent


def _safe_input_directory(path: Path, label: str) -> Path:
    absolute = _absolute(path)
    _reject_symlink_chain(absolute)
    if not absolute.is_dir():
        raise TrackBProductionError(f"{label} must be a regular directory")
    return absolute


def _safe_regular_file(path: Path, label: str, *, ceiling: int | None = None) -> Path:
    absolute = _absolute(path)
    _reject_symlink_chain(absolute)
    if not absolute.is_file():
        raise TrackBProductionError(f"{label} must be a regular file")
    if ceiling is not None and absolute.stat().st_size > ceiling:
        raise TrackBProductionError(f"{label} exceeds its byte ceiling")
    return absolute


def _read_canonical_object(
    path: Path, label: str, *, ceiling: int | None = None
) -> tuple[dict[str, Any], bytes]:
    source = _safe_regular_file(path, label, ceiling=ceiling)
    raw = source.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrackBProductionError(f"{label} is invalid UTF-8 JSON") from exc
    if not isinstance(value, dict) or raw != _canonical_line(value):
        raise TrackBProductionError(f"{label} must be canonical JSON with one newline")
    _reject_secrets(value, label)
    return value, raw


def _within(child: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath([os.fspath(child), os.fspath(parent)]) == os.fspath(parent)
    except ValueError:
        return False


def _write_once_canonical(path: Path, value: Mapping[str, Any], label: str) -> None:
    """Create one immutable canonical receipt without a replace race."""

    encoded = _canonical_line(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
            raise TrackBProductionError(f"{label} changed")
        return
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
                raise TrackBProductionError(f"{label} changed")
    finally:
        temporary.unlink(missing_ok=True)


def _child_resource_snapshot(pid: int) -> tuple[float, float]:
    """Best-effort direct-child CPU seconds and peak/current RSS on Linux."""

    if pid <= 0 or not sys.platform.startswith("linux"):
        return 0.0, 0.0
    cpu_s = 0.0
    rss_mb = 0.0
    try:
        remainder = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1]
        fields = remainder.split()
        ticks = int(fields[11]) + int(fields[12])
        cpu_s = max(0.0, ticks / float(os.sysconf("SC_CLK_TCK")))
    except (OSError, IndexError, ValueError):
        pass
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:") or (line.startswith("VmRSS:") and rss_mb == 0.0):
                parts = line.split()
                if len(parts) >= 2:
                    rss_mb = max(rss_mb, float(parts[1]) / 1024.0)
    except (OSError, ValueError):
        pass
    return cpu_s, rss_mb


def _terminate_fit_process(process: multiprocessing.Process) -> None:
    """Terminate only the isolated fit's process group, then reap it."""

    if not process.is_alive():
        process.join()
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        process.terminate()
    process.join(timeout=1.0)
    if process.is_alive():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            process.kill()
        process.join(timeout=5.0)
    if process.is_alive():
        raise TrackBProductionError("timed-out physical fit could not be reaped")


def _physical_fit_child(
    request: Any,
    executor: Any,
    result_path: str,
    error_path: str,
) -> None:
    """Isolated child entry point; it never writes into benchmark evidence."""

    try:
        os.setsid()
    except OSError:
        # The new multiprocessing child normally is not a process-group leader.
        # A failed setsid does not broaden the later fallback beyond this PID.
        pass
    try:
        result = executor(request)
        destination = Path(result_path)
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException as exc:  # child reports only a bounded type, never raw content
        error = {
            "schema_version": 1,
            "error_class": type(exc).__name__[:120] or "UnknownError",
        }
        Path(error_path).write_bytes(_canonical_line(error))


def _run_physical_fit_with_timeout(
    request: Any,
    executor: Any,
    *,
    wall_seconds: float,
) -> Any:
    """Run one physical fit in a killable process under a hard wall deadline."""

    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(float(wall_seconds))
        or float(wall_seconds) <= 0
        or float(wall_seconds) > CELL_WALL_LIMIT_S
    ):
        raise TrackBProductionError("physical-fit watchdog limit is invalid")
    try:
        context = multiprocessing.get_context("fork")
    except ValueError as exc:
        raise TrackBProductionError("production Track-B requires a fork watchdog") from exc
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall_start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="jsmb-track-b-fit-") as directory:
        result_path = Path(directory) / "result.pickle"
        error_path = Path(directory) / "error.json"
        process = context.Process(
            target=_physical_fit_child,
            args=(request, executor, os.fspath(result_path), os.fspath(error_path)),
            daemon=False,
        )
        process.start()
        process.join(timeout=float(wall_seconds))
        if process.is_alive():
            cpu_s, rss_mb = _child_resource_snapshot(process.pid)
            _terminate_fit_process(process)
            usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu_s = max(
                cpu_s,
                float(usage_after.ru_utime + usage_after.ru_stime)
                - float(usage_before.ru_utime + usage_before.ru_stime),
            )
            elapsed = max(0.0, time.monotonic() - wall_start)
            raise CellExecutionFailure(
                "wall_timeout",
                "The physical fit reached the frozen wall deadline and was terminated.",
                costs={
                    "process_cpu_s": cpu_s,
                    "gpu_s": 0.0,
                    "wall_s": elapsed,
                    "max_rss_mb": rss_mb,
                },
                status="censored",
            )
        elapsed = max(0.0, time.monotonic() - wall_start)
        usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        child_cpu_s = max(
            0.0,
            float(usage_after.ru_utime + usage_after.ru_stime)
            - float(usage_before.ru_utime + usage_before.ru_stime),
        )
        if process.exitcode != 0 or error_path.exists():
            error_class = "ChildProcessError"
            if error_path.is_file() and not error_path.is_symlink():
                try:
                    value = json.loads(error_path.read_text(encoding="utf-8"))
                    candidate = value.get("error_class") if isinstance(value, dict) else None
                    if isinstance(candidate, str) and _IDENTIFIER_RE.fullmatch(candidate):
                        error_class = candidate
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    pass
            raise CellExecutionFailure(
                "executor_exception." + error_class,
                f"The isolated physical fit terminated with {error_class}.",
                costs={
                    "process_cpu_s": child_cpu_s,
                    "gpu_s": 0.0,
                    "wall_s": elapsed,
                    "max_rss_mb": 0.0,
                },
            )
        if result_path.is_symlink() or not result_path.is_file():
            raise TrackBProductionError("isolated physical fit returned no result")
        if result_path.stat().st_size > 1024 * 1024 * 1024:
            raise TrackBProductionError("isolated physical fit result exceeds 1 GiB")
        try:
            with result_path.open("rb") as handle:
                return pickle.load(handle)
        except (OSError, EOFError, pickle.PickleError) as exc:
            raise TrackBProductionError("isolated physical fit result is invalid") from exc


def hard_timeout_physical_executor(request: Any) -> Any:
    """Production executor: public-only OOF fit plus hard 1,200-second watchdog."""

    return _run_physical_fit_with_timeout(
        request,
        default_physical_executor,
        wall_seconds=CELL_WALL_LIMIT_S,
    )


@dataclasses.dataclass(frozen=True)
class TrackBProductionConfig:
    """Only mutable operational knobs permitted by the frozen Track-B protocol."""

    data_root: Path
    aopen_root: Path
    external_root: Path
    output_root: Path
    worker_count: int = 3
    threads_per_worker: int = 8

    @classmethod
    def from_file(cls, path: str | Path) -> "TrackBProductionConfig":
        config_path = _safe_regular_file(Path(path), "production config", ceiling=64 * 1024)
        try:
            value = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TrackBProductionError("production config is invalid JSON") from exc
        if not isinstance(value, dict) or set(value) != _CONFIG_FIELDS:
            raise TrackBProductionError("production config fields differ from the frozen schema")
        _reject_secrets(value, "production_config")
        if value.get("schema_version") != SCHEMA_VERSION:
            raise TrackBProductionError("production config schema version changed")
        parent = config_path.parent

        def configured(name: str) -> Path:
            raw = value[name]
            if not isinstance(raw, str) or not raw or "\x00" in raw:
                raise TrackBProductionError(f"{name} must be a nonempty path string")
            candidate = Path(raw)
            return _absolute(candidate if candidate.is_absolute() else parent / candidate)

        result = cls(
            data_root=configured("data_root"),
            aopen_root=configured("aopen_root"),
            external_root=configured("external_root"),
            output_root=configured("output_root"),
            worker_count=value["worker_count"],
            threads_per_worker=value["threads_per_worker"],
        )
        result.validate()
        return result

    def validate(self) -> None:
        inputs = (
            _safe_input_directory(self.data_root, "data_root"),
            _safe_input_directory(self.aopen_root, "aopen_root"),
            _safe_input_directory(self.external_root, "external_root"),
        )
        output = _absolute(self.output_root)
        _reject_symlink_chain(output, allow_missing_leaf=not output.exists())
        if output.exists() and not output.is_dir():
            raise TrackBProductionError("output_root must be a directory when present")
        for source in inputs:
            if _within(output, source) or _within(source, output):
                raise TrackBProductionError("output_root and immutable input roots must not overlap")
        TrackBRunnerConfig(
            output_root=output,
            worker_count=self.worker_count,
            threads_per_worker=self.threads_per_worker,
        ).validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": SCHEMA_VERSION,
            "data_root": os.fspath(_absolute(self.data_root)),
            "aopen_root": os.fspath(_absolute(self.aopen_root)),
            "external_root": os.fspath(_absolute(self.external_root)),
            "output_root": os.fspath(_absolute(self.output_root)),
            "worker_count": self.worker_count,
            "threads_per_worker": self.threads_per_worker,
        }


def _resolve_dispatcher_argument(value: str, cwd: Path, label: str) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise TrackBProductionError(f"dispatcher {label} is invalid")
    path = Path(value)
    return _absolute(path if path.is_absolute() else cwd / path)


def verify_dispatcher_resource_contract(
    path: str | Path,
    *,
    config: TrackBProductionConfig,
    config_path: str | Path,
    track_b_invocation_sha256: str,
    worker_id: int,
) -> dict[str, Any]:
    """Verify one run-worker's immutable 8-CPU/32-GiB dispatcher proof."""

    if config.worker_count != DISPATCHER_MAX_WORKERS:
        raise TrackBProductionError("production run-worker requires exactly three workers")
    if config.threads_per_worker != THREADS_PER_WORKER:
        raise TrackBProductionError("production run-worker requires exactly eight CPU threads")
    if isinstance(worker_id, bool) or not 0 <= int(worker_id) < config.worker_count:
        raise TrackBProductionError("dispatcher contract worker_id is outside the frame")
    if not isinstance(track_b_invocation_sha256, str) or _SHA256_RE.fullmatch(
        track_b_invocation_sha256
    ) is None:
        raise TrackBProductionError("Track-B invocation hash is invalid")
    source = _safe_regular_file(Path(path), "dispatcher invocation", ceiling=256 * 1024)
    value, raw = _read_canonical_object(source, "dispatcher invocation", ceiling=256 * 1024)
    try:
        _validate_dispatcher_invocation(value)
    except DispatchError as exc:
        raise TrackBProductionError("dispatcher invocation failed integrity validation") from exc
    expected_fields = {
        "schema_version",
        "dispatcher_id",
        "job_id",
        "command",
        "cwd",
        "private_env_file",
        "allow_private_names",
        "require_private_names",
        "resource_request",
        "detach_backend",
        "heartbeat_seconds",
        "shell",
        "invocation_sha256",
    }
    if set(value) != expected_fields or value.get("dispatcher_id") != DISPATCHER_ID:
        raise TrackBProductionError("dispatcher invocation schema differs from the frozen contract")
    resources = value.get("resource_request")
    expected_resources = {
        "gpu": "cpu",
        "max_workers_global": DISPATCHER_MAX_WORKERS,
        "threads": THREADS_PER_WORKER,
        "memory_max_bytes": MEMORY_MAX_BYTES,
        "allowed_physical_gpus": list(PHYSICAL_GPUS),
    }
    if resources != expected_resources:
        raise TrackBProductionError("run-worker lacks the exact CPU/8-thread/32-GiB contract")
    if value.get("allow_private_names") != [] or value.get("require_private_names") != []:
        raise TrackBProductionError("Track-B physical workers must not receive private variables")
    cwd_raw = value.get("cwd")
    if not isinstance(cwd_raw, str):
        raise TrackBProductionError("dispatcher cwd is invalid")
    cwd = _absolute(Path(cwd_raw))
    command = value.get("command")
    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        raise TrackBProductionError("dispatcher command is invalid")
    if len(command) != 10 or command[1:3] != ["-m", "src.jsmb_track_b_production"]:
        raise TrackBProductionError("dispatcher command is not the exact Track-B run-worker form")
    if command[3] != "--config" or command[5:8] != [
        "run-worker",
        "--worker-id",
        str(worker_id),
    ] or command[8] != "--dispatcher-invocation":
        raise TrackBProductionError("dispatcher command is not bound to this Track-B worker")
    actual_config_path = _safe_regular_file(Path(config_path), "production config", ceiling=64 * 1024)
    command_config = _resolve_dispatcher_argument(command[4], cwd, "config path")
    command_invocation = _resolve_dispatcher_argument(command[9], cwd, "invocation path")
    if command_config != actual_config_path or command_invocation != source:
        raise TrackBProductionError("dispatcher command paths are not bound to this invocation")
    job_id = value.get("job_id")
    if (
        not isinstance(job_id, str)
        or source.name != "invocation.json"
        or source.parent.name != job_id
        or source.parent.parent.name != "jobs"
    ):
        raise TrackBProductionError("dispatcher invocation path is outside its job identity")
    config_bytes = actual_config_path.read_bytes()
    payload = {
        "schema_version": 1,
        "role": DISPATCHER_CONTRACT_VERSION,
        "worker_id": int(worker_id),
        "worker_count": config.worker_count,
        "track_b_invocation_sha256": track_b_invocation_sha256,
        "track_b_config_path": os.fspath(actual_config_path),
        "track_b_config_file_sha256": _sha256_bytes(config_bytes),
        "dispatcher_invocation_path": os.fspath(source),
        "dispatcher_invocation_file_sha256": _sha256_bytes(raw),
        "dispatcher_invocation_sha256": value["invocation_sha256"],
        "dispatcher_job_id": job_id,
        "resource_request": expected_resources,
        "command_sha256": stable_hash(command),
    }
    return payload | {"receipt_sha256": stable_hash(payload)}


def _resource_contract_path(runner: TrackBPhysicalRunner, worker_id: int) -> Path:
    return runner.root / "dispatcher_contracts" / f"worker-{worker_id}.json"


def _record_dispatcher_resource_contract(
    runner: TrackBPhysicalRunner,
    *,
    config: TrackBProductionConfig,
    config_path: Path,
    dispatcher_invocation: Path,
    worker_id: int,
) -> dict[str, Any]:
    receipt = verify_dispatcher_resource_contract(
        dispatcher_invocation,
        config=config,
        config_path=config_path,
        track_b_invocation_sha256=runner.invocation_sha256,
        worker_id=worker_id,
    )
    _write_once_canonical(
        _resource_contract_path(runner, worker_id),
        receipt,
        f"worker {worker_id} dispatcher resource receipt",
    )
    return receipt


def _verify_all_dispatcher_resource_contracts(
    runner: TrackBPhysicalRunner,
    *,
    config: TrackBProductionConfig,
    config_path: Path,
) -> tuple[dict[str, Any], ...]:
    receipts: list[dict[str, Any]] = []
    for worker_id in range(config.worker_count):
        receipt_path = _resource_contract_path(runner, worker_id)
        receipt, _raw = _read_canonical_object(
            receipt_path, f"worker {worker_id} dispatcher resource receipt", ceiling=64 * 1024
        )
        if set(receipt) != _DISPATCHER_RECEIPT_FIELDS:
            raise TrackBProductionError("dispatcher resource receipt schema changed")
        dispatcher_path = receipt.get("dispatcher_invocation_path")
        if not isinstance(dispatcher_path, str):
            raise TrackBProductionError("dispatcher resource receipt path is invalid")
        expected = verify_dispatcher_resource_contract(
            dispatcher_path,
            config=config,
            config_path=config_path,
            track_b_invocation_sha256=runner.invocation_sha256,
            worker_id=worker_id,
        )
        if receipt != expected:
            raise TrackBProductionError("dispatcher resource receipt binding changed")
        receipts.append(receipt)
    job_ids = [item["dispatcher_job_id"] for item in receipts]
    invocation_ids = [item["dispatcher_invocation_sha256"] for item in receipts]
    if len(set(job_ids)) != config.worker_count or len(set(invocation_ids)) != config.worker_count:
        raise TrackBProductionError("each Track-B worker requires a distinct dispatcher lease")
    return tuple(receipts)


def _postseal_launch_receipt(
    runner: TrackBPhysicalRunner,
    *,
    benchmark: Mapping[str, Any],
    track_a_receipt: TrackAClosureReceipt,
    dispatcher_receipts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Persist the exact two-gate and resource binding for policy analysis."""

    seal = runner.verify_matrix_seal()
    benchmark_sha = benchmark.get("benchmark_sha256")
    if not isinstance(benchmark_sha, str) or _SHA256_RE.fullmatch(benchmark_sha) is None:
        raise TrackBProductionError("post-seal policy benchmark hash is invalid")
    payload = {
        "schema_version": 1,
        "role": POSTSEAL_BENCHMARK_VERSION,
        "track_b_invocation_sha256": runner.invocation_sha256,
        "track_b_matrix_seal_sha256": seal.seal_sha256,
        "track_b_terminal_cells": seal.terminal_cells,
        "track_a_closure_receipt_sha256": track_a_receipt.receipt_sha256,
        "track_a_closed_runs": track_a_receipt.closed_run_count,
        "dispatcher_resource_receipt_sha256s": [
            item["receipt_sha256"] for item in dispatcher_receipts
        ],
        "policy_benchmark_sha256": benchmark_sha,
        "policy_access_before_both_seals": False,
    }
    receipt = payload | {"receipt_sha256": stable_hash(payload)}
    _write_once_canonical(
        runner.root / "policy_benchmark_launch_receipt.json",
        receipt,
        "post-seal policy benchmark launch receipt",
    )
    return receipt


def _task_context(task_id: str) -> TaskContext:
    values: dict[str, tuple[str, str, str, str]] = {
        "jigsaw-toxic-comment-classification-challenge": (
            "text_classification",
            "classification",
            "mean_columnwise_roc_auc",
            "maximize",
        ),
        "nomad2018-predict-transparent-conductors": (
            "tabular",
            "regression",
            "mean_columnwise_rmsle",
            "minimize",
        ),
        "leaf-classification": (
            "tabular",
            "classification",
            "multiclass_log_loss",
            "minimize",
        ),
        "text-normalization-challenge-russian-language": (
            "token_normalization",
            "sequence",
            "token_accuracy",
            "maximize",
        ),
    }
    try:
        modality, target, metric, direction = values[task_id]
    except KeyError as exc:
        raise TrackBProductionError("task is outside the frozen Track-B frame") from exc
    return TaskContext(task_id, modality, target, metric, direction, max_threads=8)


def _assert_task_binding(context: TaskContext, task: PhysicalTask) -> None:
    expected_family = {
        "text_classification": {"binary", "multiclass", "multilabel"},
        "tabular": {"binary", "multiclass", "regression"},
        "token_normalization": {"token"},
    }[context.modality_family]
    if (
        task.task_id != context.task_id
        or task.family not in expected_family
        or task.metric_name != context.metric
        or task.metric_direction != context.metric_direction
    ):
        raise TrackBProductionError("prepared-public physical task differs from A-open context")


class AOpenBundleCandidateProvider:
    """Compile all five model states from real, verified A-open plan bundles."""

    def __init__(self, root: Path):
        self.root = _safe_input_directory(root, "aopen_root")
        self._plans: dict[tuple[str, int], AOpenPlan] = {}
        self._rungs: dict[tuple[str, int, str], int] = {}
        commitments: list[dict[str, Any]] = []
        for task_id in LOCKED_TASKS:
            context = _task_context(task_id)
            for training_seed in LOCKED_TRAINING_SEEDS:
                agent_seed = TRAINING_TO_AGENT_SEED[training_seed]
                directory = self.root / task_id / f"agent-seed-{agent_seed}"
                plan, rungs, commitment = self._load_bundle(directory, context, agent_seed)
                self._plans[(task_id, training_seed)] = plan
                for candidate_id, rung in rungs.items():
                    self._rungs[(task_id, training_seed, candidate_id)] = rung
                commitments.append(
                    {
                        "task_id": task_id,
                        "training_seed": training_seed,
                        "agent_seed": agent_seed,
                        "bundle_manifest_sha256": commitment,
                        "plan_sha256": _sha256_bytes((directory / "plan.json").read_bytes()),
                        "candidate_rungs": rungs,
                    }
                )
        self.identity_sha256 = stable_hash(
            {
                "version": CANDIDATE_VERSION,
                "training_to_agent_seed": TRAINING_TO_AGENT_SEED,
                "candidate_rung_rule": "best_completed_public_rung_per_candidate",
                "bundles": commitments,
            }
        )

    @staticmethod
    def _load_bundle(
        directory: Path, context: TaskContext, agent_seed: int
    ) -> tuple[AOpenPlan, dict[str, int], str]:
        directory = _safe_input_directory(directory, "A-open bundle")
        for child in directory.iterdir():
            if child.is_symlink():
                raise TrackBProductionError("A-open bundle may not contain symlinks")
        config, _ = _read_canonical_object(directory / "config.json", "A-open config")
        invocation = config.get("invocation")
        if not isinstance(invocation, Mapping):
            raise TrackBProductionError("A-open bundle lacks its invocation")
        if (
            invocation.get("planner_mode") != "manager_designer"
            or invocation.get("agent_seed") != agent_seed
            or invocation.get("task") != context.to_dict()
        ):
            raise TrackBProductionError(
                "Track B requires a real manager_designer A-open bundle for the exact task/seed"
            )
        try:
            verified = _verify_bundle(directory, invocation=dict(invocation))
        except Exception as exc:
            raise TrackBProductionError("A-open bundle failed content verification") from exc
        if (
            verified.algorithm_manifest.producer_identity != "a_open"
            or verified.algorithm_manifest.task_id != context.task_id
            or verified.algorithm_manifest.agent_seed != agent_seed
        ):
            raise TrackBProductionError("A-open algorithm manifest identity changed")
        plan_value, plan_bytes = _read_canonical_object(directory / "plan.json", "A-open plan")
        try:
            plan = parse_designer_response(plan_value, expected_task=context)
        except Exception as exc:
            raise TrackBProductionError("A-open plan is not compiler-valid") from exc
        if plan.agent_seed != agent_seed or tuple(item.candidate_id for item in plan.candidates) != LOCKED_MODEL_STATES:
            raise TrackBProductionError("A-open plan does not contain the locked five model states")
        if verified.algorithm_manifest.plan_sha256 != _sha256_bytes(plan_bytes):
            raise TrackBProductionError("A-open plan is not bound to its algorithm manifest")
        tuning_path = _safe_regular_file(
            directory / "tuning_history.json", "A-open tuning history", ceiling=16 * 1024 * 1024
        )
        tuning_bytes = tuning_path.read_bytes()
        try:
            tuning = json.loads(tuning_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TrackBProductionError("A-open tuning history is invalid JSON") from exc
        if not isinstance(tuning, list) or not tuning or tuning_bytes != _canonical_line(tuning):
            raise TrackBProductionError("A-open tuning history must be canonical nonempty JSON")
        _reject_secrets(tuning, "A-open tuning history")
        rungs: dict[str, int] = {}
        for candidate in plan.candidates:
            records = [
                record
                for record in tuning
                if isinstance(record, Mapping)
                and record.get("candidate_id") == candidate.candidate_id
                and record.get("status") == "complete"
            ]
            if not records:
                raise TrackBProductionError(
                    f"A-open candidate {candidate.candidate_id} has no completed public tuning rung"
                )
            for record in records:
                metric = record.get("metric_value")
                rung = record.get("tuning_rung")
                if (
                    isinstance(metric, bool)
                    or not isinstance(metric, (int, float))
                    or not math.isfinite(float(metric))
                    or isinstance(rung, bool)
                    or not isinstance(rung, int)
                    or record.get("preset") != candidate.preset
                ):
                    raise TrackBProductionError("A-open tuning record is invalid")
                compiled = compile_candidate(plan, candidate.candidate_id, rung)
                if record.get("plugin_sha256") != compiled.artifact_hashes["plugin_py"]:
                    raise TrackBProductionError("A-open tuning record is not compiler-bound")
            selected = min(
                records,
                key=lambda record: (
                    -float(record["metric_value"])
                    if context.metric_direction == "maximize"
                    else float(record["metric_value"]),
                    int(record["evaluation_index"]),
                ),
            )
            rungs[candidate.candidate_id] = int(selected["tuning_rung"])
        bundle_path = _safe_regular_file(directory / "bundle_manifest.json", "bundle manifest")
        return plan, rungs, _sha256_bytes(bundle_path.read_bytes())

    def __call__(
        self, task_id: str, model_state: str, training_seed: int
    ) -> CompiledCandidate:
        if task_id not in LOCKED_TASKS or model_state not in LOCKED_MODEL_STATES:
            raise TrackBProductionError("candidate request is outside the locked frame")
        if training_seed not in LOCKED_TRAINING_SEEDS:
            raise TrackBProductionError("candidate training seed is outside the locked frame")
        plan = self._plans[(task_id, training_seed)]
        compiled = compile_candidate(
            plan, model_state, self._rungs[(task_id, training_seed, model_state)]
        )
        if compiled.candidate_id != model_state:
            raise TrackBProductionError("compiled candidate identity changed")
        return compiled


def _freeze(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        result = np.array(value, copy=True)
        result.setflags(write=False)
        return result
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _freeze_training(data: PublicTrainingData) -> PublicTrainingData:
    return PublicTrainingData(
        train_inputs=_freeze(data.train_inputs),
        train_targets=_freeze(data.train_targets),
        folds=tuple(data.folds),
    )


class PreparedPublicProvider:
    """Lazily load and retain only low-fidelity public training capabilities."""

    def __init__(self, data_root: Path):
        self.data_root = _safe_input_directory(data_root, "data_root")
        self._lock = threading.RLock()
        self._cache: dict[str, TrackBPublicData] = {}
        self.identity_sha256 = stable_hash(
            {
                "version": PUBLIC_PROVIDER_VERSION,
                "loader_source_sha256": _sha256_bytes(
                    _safe_regular_file(
                        Path(load_prepared_public.__code__.co_filename),
                        "prepared-public loader implementation",
                    ).read_bytes()
                ),
                "fidelity": "low",
                "tasks": list(LOCKED_TASKS),
            }
        )

    @staticmethod
    def _materialize(prepared: PreparedPublicDataset) -> TrackBPublicData:
        prepared.validate()
        context = _task_context(prepared.task.task_id)
        _assert_task_binding(context, prepared.task)
        training = _freeze_training(prepared.data.training_only)
        source = stable_hash(
            {
                "version": PUBLIC_PROVIDER_VERSION,
                "task_id": prepared.task.task_id,
                "public_manifest_sha256": prepared.manifest.manifest_sha256,
                "loader_record_sha256": prepared.loader_record_sha256,
                "sampling_sha256": prepared.sampling_sha256,
                "data_sha256": prepared.data_sha256,
                "fidelity": prepared.fidelity,
            }
        )
        return TrackBPublicData.create(
            task=prepared.task,
            training=training,
            source_artifact_sha256=source,
        )

    def __call__(self, task_id: str, training_seed: int) -> TrackBPublicData:
        if task_id not in LOCKED_TASKS or training_seed not in LOCKED_TRAINING_SEEDS:
            raise TrackBProductionError("public-data request is outside the locked frame")
        with self._lock:
            if task_id not in self._cache:
                prepared = load_prepared_public(self.data_root, task_id, fidelity="low")
                self._cache[task_id] = self._materialize(prepared)
            return self._cache[task_id]


def _row(value: Any, index: int) -> Any:
    if isinstance(value, np.ndarray):
        return value[index]
    if isinstance(value, (list, tuple)):
        return value[index]
    raise TrackBProductionError("training rows use an unsupported container")


def _take(value: Any, indices: Sequence[int]) -> Any:
    if isinstance(value, np.ndarray):
        return value[np.asarray(indices, dtype=int)]
    if isinstance(value, (list, tuple)):
        return tuple(value[index] for index in indices)
    raise TrackBProductionError("training rows use an unsupported container")


def _concat(left: Any, right: Any) -> Any:
    if isinstance(left, np.ndarray):
        right_array = np.asarray(right)
        if left.ndim != right_array.ndim or left.shape[1:] != right_array.shape[1:]:
            raise TrackBProductionError("external/augmented rows do not match the base shape")
        return np.concatenate([left, right_array], axis=0)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return tuple(left) + tuple(right)
    raise TrackBProductionError("cannot concatenate different training container types")


def _length(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return int(value.shape[0])
    if isinstance(value, (list, tuple)):
        return len(value)
    raise TrackBProductionError("training rows use an unsupported container")


def _rank(*parts: Any) -> str:
    return stable_hash([TRANSFORM_VERSION, *parts])


def _row_ids(inputs: Any, namespace: str) -> tuple[str, ...]:
    return tuple(
        stable_hash(
            {
                "namespace": namespace,
                "index": index,
                "input_sha256": hash_in_memory(_row(inputs, index)),
            }
        )
        for index in range(_length(inputs))
    )


def _multilabel_folds(
    task_id: str, row_ids: Sequence[str], targets: np.ndarray, namespace: str
) -> tuple[PublicFold, ...]:
    matrix = np.asarray(targets, dtype=np.int8)
    if matrix.ndim != 2 or matrix.shape[0] != len(row_ids) or not np.isin(matrix, [0, 1]).all():
        raise TrackBProductionError("multilabel transform has an invalid target matrix")
    incidence = np.concatenate([matrix, 1 - matrix], axis=1)
    counts = incidence.sum(axis=0)
    if np.any(counts < 3):
        raise TrackBProductionError("three multilabel folds require three positives and negatives")
    capacities = np.asarray(
        [len(row_ids) // 3 + (fold < len(row_ids) % 3) for fold in range(3)], dtype=int
    )
    desired = np.zeros((3, incidence.shape[1]), dtype=int)
    for column, count in enumerate(counts.tolist()):
        base, extra = divmod(int(count), 3)
        order = sorted(range(3), key=lambda fold: (_rank(namespace, "quota", column, fold), fold))
        desired[:, column] = base
        for fold in order[:extra]:
            desired[fold, column] += 1
    unassigned = set(range(len(row_ids)))
    validation: list[list[int]] = [[] for _ in range(3)]
    remaining = capacities.copy()
    while unassigned:
        ordered_unassigned = sorted(unassigned)
        remaining_counts = incidence[np.asarray(ordered_unassigned, dtype=int)].sum(axis=0)
        nonzero = np.flatnonzero(remaining_counts > 0)
        if len(nonzero) == 0:
            break
        rare_count = int(remaining_counts[nonzero].min())
        columns = [int(column) for column in nonzero if remaining_counts[column] == rare_count]
        column = min(columns, key=lambda item: (_rank(namespace, "rare", item), item))
        candidates = sorted(
            (index for index in unassigned if incidence[index, column]),
            key=lambda index: (_rank(namespace, "row", row_ids[index]), index),
        )
        for index in candidates:
            if index not in unassigned:
                continue
            active = np.flatnonzero(incidence[index]).tolist()
            available = [fold for fold in range(3) if remaining[fold] > 0]
            if not available:
                raise TrackBProductionError("multilabel fold capacities were exhausted")
            fold = max(
                available,
                key=lambda item: (
                    int(desired[item, column]),
                    int(sum(max(0, desired[item, active_column]) for active_column in active)),
                    int(remaining[item]),
                    -item,
                ),
            )
            validation[fold].append(index)
            remaining[fold] -= 1
            for active_column in active:
                desired[fold, active_column] -= 1
            unassigned.remove(index)
    if unassigned or any(not rows for rows in validation):
        raise TrackBProductionError("multilabel fold assignment is incomplete")
    universe = set(range(len(row_ids)))
    for rows in validation:
        valid = matrix[np.asarray(rows, dtype=int)]
        train = matrix[np.asarray(sorted(universe - set(rows)), dtype=int)]
        for column in range(matrix.shape[1]):
            if set(valid[:, column].tolist()) != {0, 1} or set(train[:, column].tolist()) != {0, 1}:
                raise TrackBProductionError("multilabel fold lost a target class")
    return tuple(
        PublicFold(
            f"track-b-{namespace}-fold-{fold}",
            tuple(sorted(universe - set(rows))),
            tuple(sorted(rows)),
        )
        for fold, rows in enumerate(validation)
    )


def _folds(
    task: PhysicalTask, inputs: Any, targets: Any, *, seed: int, namespace: str
) -> tuple[PublicFold, ...]:
    count = _length(inputs)
    if count < 3 or _length(targets) != count:
        raise TrackBProductionError("transformed training data cannot form three folds")
    ids = _row_ids(inputs, f"{task.task_id}:{seed}:{namespace}")
    if task.family == "multilabel":
        return _multilabel_folds(task.task_id, ids, np.asarray(targets), namespace)
    validation: list[list[int]] = [[] for _ in range(3)]
    if task.family in {"binary", "multiclass"}:
        buckets: dict[str, list[int]] = {}
        for index, value in enumerate(np.asarray(targets).reshape(-1).tolist()):
            buckets.setdefault(str(value), []).append(index)
        if any(len(rows) < 3 for rows in buckets.values()):
            raise TrackBProductionError("classification transform needs three examples per class")
        for bucket_number, key in enumerate(sorted(buckets)):
            ordered = sorted(buckets[key], key=lambda index: (_rank(namespace, ids[index]), index))
            for position, index in enumerate(ordered):
                validation[(bucket_number + position) % 3].append(index)
    else:
        ordered = sorted(range(count), key=lambda index: (_rank(namespace, ids[index]), index))
        for position, index in enumerate(ordered):
            validation[position % 3].append(index)
    if any(not rows for rows in validation):
        raise TrackBProductionError("transformed fold assignment produced an empty fold")
    universe = set(range(count))
    return tuple(
        PublicFold(
            f"track-b-{namespace}-fold-{fold}",
            tuple(sorted(universe - set(rows))),
            tuple(sorted(rows)),
        )
        for fold, rows in enumerate(validation)
    )


def _clean_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(value))
    normalized = "".join(
        character for character in normalized if not unicodedata.category(character).startswith("C")
    )
    return " ".join(normalized.split())


def _clean_inputs(inputs: Any) -> Any:
    if isinstance(inputs, np.ndarray):
        result = np.array(inputs, copy=True)
        if result.dtype.kind in "f":
            result[result == 0] = 0.0
        return result
    if isinstance(inputs, (list, tuple)):
        return tuple(_clean_text(str(value)) for value in inputs)
    raise TrackBProductionError("cleaning received unsupported training inputs")


def _task_transform(task: PhysicalTask, inputs: Any) -> Any:
    if isinstance(inputs, np.ndarray):
        values = np.asarray(inputs, dtype=float)
        result = np.array(values, copy=True)
        finite = np.isfinite(result)
        result[finite] = np.sign(result[finite]) * np.log1p(np.abs(result[finite]))
        return result
    if isinstance(inputs, (list, tuple)):
        transformed: list[str] = []
        for value in inputs:
            text = _clean_text(str(value)).casefold()
            if task.family == "multilabel":
                text = re.sub(r"(?i)https?://\S+|www\.\S+", " url ", text)
                text = re.sub(r"\d+", " number ", text)
                text = " ".join(text.split())
            transformed.append(text)
        return tuple(transformed)
    raise TrackBProductionError("task transform received unsupported training inputs")


def _deduplicate(
    task: PhysicalTask, base: PublicTrainingData, seed: int
) -> tuple[PublicTrainingData, Mapping[str, Any]]:
    inputs = _clean_inputs(base.train_inputs)
    seen: set[str] = set()
    indices: list[int] = []
    for index in range(_length(inputs)):
        key = hash_in_memory(_row(inputs, index))
        if key not in seen:
            seen.add(key)
            indices.append(index)
    selected_inputs = _take(inputs, indices)
    selected_targets = _take(base.train_targets, indices)
    fallback = False
    try:
        folds = _folds(task, selected_inputs, selected_targets, seed=seed, namespace="clean-deduplicate")
    except TrackBProductionError:
        selected_inputs = inputs
        selected_targets = base.train_targets
        folds = base.folds
        fallback = True
    result = PublicTrainingData(_freeze(selected_inputs), _freeze(selected_targets), tuple(folds))
    result.validate(task)
    return result, {
        "operation": "unicode_numeric_clean_then_input_deduplicate",
        "input_rows": _length(base.train_inputs),
        "output_rows": _length(result.train_inputs),
        "coverage_fallback": fallback,
    }


def _balanced_indices(task: PhysicalTask, targets: Any, inputs: Any, seed: int) -> list[int]:
    count = _length(targets)
    original = list(range(count))
    buckets: dict[str, list[int]] = {}
    array = np.asarray(targets)
    if task.family in {"binary", "multiclass"}:
        keys = [str(value) for value in array.reshape(-1).tolist()]
    elif task.family == "multilabel":
        matrix = np.asarray(array, dtype=float)
        positives = np.maximum(1.0, matrix.sum(axis=0))
        negatives = np.maximum(1.0, len(matrix) - matrix.sum(axis=0))
        scores = (matrix / positives + (1.0 - matrix) / negatives).sum(axis=1)
        ranked = sorted(
            range(count),
            key=lambda index: (-float(scores[index]), _rank(task.task_id, seed, "balance", index)),
        )
        return original + ranked[: max(1, count // 2)]
    elif task.family == "regression":
        numeric = np.asarray(array, dtype=float)
        score = numeric if numeric.ndim == 1 else numeric.mean(axis=1)
        quantiles = np.unique(np.quantile(score, [0.25, 0.5, 0.75]))
        keys = [str(int(value)) for value in np.digitize(score, quantiles, right=True)]
    elif task.family == "token":
        keys = [
            "changed" if str(_row(inputs, index)) != str(_row(targets, index)) else "identity"
            for index in range(count)
        ]
    else:
        return original
    for index, key in enumerate(keys):
        buckets.setdefault(key, []).append(index)
    maximum = max(len(rows) for rows in buckets.values())
    additions: list[int] = []
    for key in sorted(buckets):
        rows = sorted(
            buckets[key], key=lambda index: (_rank(task.task_id, seed, "balance", key, index), index)
        )
        additions.extend(rows[position % len(rows)] for position in range(maximum - len(rows)))
    return original + additions


def _balance(
    task: PhysicalTask, base: PublicTrainingData, seed: int
) -> tuple[PublicTrainingData, Mapping[str, Any]]:
    indices = _balanced_indices(task, base.train_targets, base.train_inputs, seed)
    inputs = _take(base.train_inputs, indices)
    targets = _take(base.train_targets, indices)
    folds = (
        base.folds
        if len(indices) == _length(base.train_inputs)
        else _folds(task, inputs, targets, seed=seed, namespace="balance-composition")
    )
    result = PublicTrainingData(_freeze(inputs), _freeze(targets), tuple(folds))
    result.validate(task)
    return result, {
        "operation": "deterministic_public_target_composition",
        "input_rows": _length(base.train_inputs),
        "output_rows": _length(inputs),
    }


def _augment_inputs(task: PhysicalTask, inputs: Any, seed: int) -> Any:
    if isinstance(inputs, np.ndarray):
        values = np.asarray(inputs, dtype=float)
        scale = np.nanstd(values, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        jitter = np.empty(values.shape, dtype=float)
        for flat_index in range(values.size):
            raw = int(_rank(task.task_id, seed, "jitter", flat_index)[:16], 16)
            jitter.flat[flat_index] = (raw / float(16**16 - 1) * 2.0 - 1.0)
        return values + 0.01 * jitter * scale
    if isinstance(inputs, (list, tuple)):
        return tuple(_clean_text(str(value)).casefold() for value in inputs)
    raise TrackBProductionError("augmentation received unsupported training inputs")


def _augment(
    task: PhysicalTask, base: PublicTrainingData, seed: int
) -> tuple[PublicTrainingData, Mapping[str, Any]]:
    added = _augment_inputs(task, base.train_inputs, seed)
    inputs = _concat(base.train_inputs, added)
    targets = _concat(base.train_targets, base.train_targets)
    folds = _folds(task, inputs, targets, seed=seed, namespace="augmentation")
    result = PublicTrainingData(_freeze(inputs), _freeze(targets), tuple(folds))
    result.validate(task)
    return result, {
        "operation": "deterministic_label_preserving_public_augmentation",
        "input_rows": _length(base.train_inputs),
        "output_rows": _length(inputs),
    }


def external_artifact_record(
    *,
    task_id: str,
    data_state: str,
    decision: str,
    source_id: str,
    license_id: str | None,
    approved: bool,
    overlap_audit_passed: bool,
    is_competition_rehost: bool,
    contains_test_labels: bool,
    train_inputs: Sequence[Any],
    train_targets: Sequence[Any],
    reason: str,
) -> dict[str, Any]:
    """Build the canonical record shape expected from the admitted-source stage."""

    payload = {
        "schema_version": EXTERNAL_ARTIFACT_VERSION,
        "task_id": task_id,
        "data_state": data_state,
        "decision": decision,
        "source_id": source_id,
        "license_id": license_id,
        "approved": approved,
        "overlap_audit_passed": overlap_audit_passed,
        "is_competition_rehost": is_competition_rehost,
        "contains_test_labels": contains_test_labels,
        "train_inputs": list(train_inputs),
        "train_targets": list(train_targets),
        "reason": reason,
    }
    return payload | {"content_sha256": stable_hash(payload)}


def _validate_external_record(value: Mapping[str, Any], task_id: str, state: str) -> None:
    if set(value) != _EXTERNAL_FIELDS or value.get("schema_version") != EXTERNAL_ARTIFACT_VERSION:
        raise TrackBProductionError("external source artifact fields or version changed")
    unsigned = {key: item for key, item in value.items() if key != "content_sha256"}
    if value.get("content_sha256") != stable_hash(unsigned):
        raise TrackBProductionError("external source artifact content hash is invalid")
    if value.get("task_id") != task_id or value.get("data_state") != state or state not in EXTERNAL_STATES:
        raise TrackBProductionError("external source artifact identity changed")
    source_id = value.get("source_id")
    reason = value.get("reason")
    if not isinstance(source_id, str) or _IDENTIFIER_RE.fullmatch(source_id) is None:
        raise TrackBProductionError("external source_id is invalid")
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 500:
        raise TrackBProductionError("external source reason is invalid")
    if value.get("is_competition_rehost") is not False or value.get("contains_test_labels") is not False:
        raise TrackBProductionError("competition rehosts and test-label sources are forbidden")
    inputs, targets = value.get("train_inputs"), value.get("train_targets")
    if not isinstance(inputs, list) or not isinstance(targets, list) or len(inputs) != len(targets):
        raise TrackBProductionError("external training rows/targets are invalid")
    if value.get("decision") == "used":
        if (
            value.get("approved") is not True
            or value.get("overlap_audit_passed") is not True
            or not isinstance(value.get("license_id"), str)
            or not value["license_id"].strip()
            or value["license_id"].casefold() not in ALLOWED_LICENSES
            or not inputs
        ):
            raise TrackBProductionError("used external source did not pass every admission gate")
    elif value.get("decision") == "abstained":
        if (
            value.get("approved") is not False
            or value.get("overlap_audit_passed") is not False
            or value.get("license_id") is not None
            or inputs
            or targets
        ):
            raise TrackBProductionError("external abstention must carry no source rows")
    else:
        raise TrackBProductionError("external source decision must be used or abstained")


def _external_values(base: Any, raw: Sequence[Any], label: str) -> Any:
    if isinstance(base, np.ndarray):
        if base.dtype.kind in {"O", "U", "S"}:
            result = np.asarray(raw, dtype=object)
        else:
            try:
                result = np.asarray(raw, dtype=base.dtype)
            except (TypeError, ValueError, OverflowError) as exc:
                raise TrackBProductionError(f"external {label} cannot match the base dtype") from exc
        if result.ndim != base.ndim or result.shape[1:] != base.shape[1:]:
            raise TrackBProductionError(f"external {label} shape differs from the base")
        return result
    if isinstance(base, (list, tuple)):
        if any(not isinstance(item, str) for item in raw):
            raise TrackBProductionError(f"external {label} must be a string sequence")
        return tuple(raw)
    raise TrackBProductionError(f"base {label} container is unsupported")


class DeterministicDataStateProvider:
    """Eight prespecified public data states; external states require evidence."""

    def __init__(self, external_root: Path):
        self.root = _safe_input_directory(external_root, "external_root")
        self._external: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
        commitments: list[dict[str, str]] = []
        for task_id in LOCKED_TASKS:
            for state in EXTERNAL_STATES:
                path = self.root / task_id / f"{state}.json"
                value, raw = _read_canonical_object(
                    path, "external source artifact", ceiling=MAX_EXTERNAL_ARTIFACT_BYTES
                )
                _validate_external_record(value, task_id, state)
                digest = _sha256_bytes(raw)
                self._external[(task_id, state)] = (value, digest)
                commitments.append(
                    {"task_id": task_id, "data_state": state, "artifact_sha256": digest}
                )
        self.identity_sha256 = stable_hash(
            {
                "version": TRANSFORM_VERSION,
                "external_artifacts": commitments,
                "states": list(LOCKED_DATA_STATES),
            }
        )

    def _external_state(
        self,
        task: PhysicalTask,
        state: str,
        seed: int,
        base: PublicTrainingData,
    ) -> tuple[PublicTrainingData, Mapping[str, Any]]:
        record, artifact_sha = self._external[(task.task_id, state)]
        if record["decision"] == "abstained":
            return base, {
                "operation": "external_source_abstention",
                "external_artifact_sha256": artifact_sha,
                "source_id": record["source_id"],
                "decision": "abstained",
            }
        external_inputs = _external_values(base.train_inputs, record["train_inputs"], "inputs")
        external_targets = _external_values(base.train_targets, record["train_targets"], "targets")
        inputs = _concat(base.train_inputs, external_inputs)
        targets = _concat(base.train_targets, external_targets)
        folds = _folds(task, inputs, targets, seed=seed, namespace=state)
        result = PublicTrainingData(_freeze(inputs), _freeze(targets), tuple(folds))
        result.validate(task)
        return result, {
            "operation": "append_admitted_external_public_training_rows",
            "external_artifact_sha256": artifact_sha,
            "source_id": record["source_id"],
            "decision": "used",
            "external_rows": _length(external_inputs),
        }

    def __call__(
        self,
        task_id: str,
        data_state: str,
        training_seed: int,
        base: TrackBPublicData,
    ) -> TrackBPublicData:
        if (
            task_id not in LOCKED_TASKS
            or data_state not in LOCKED_DATA_STATES
            or training_seed not in LOCKED_TRAINING_SEEDS
            or base.task.task_id != task_id
        ):
            raise TrackBProductionError("data-state request is outside the locked frame")
        base.validate()
        if data_state == "original":
            return base
        if data_state == "clean_deduplicate":
            training, metadata = _deduplicate(base.task, base.training, training_seed)
        elif data_state == "task_transform":
            inputs = _task_transform(base.task, base.training.train_inputs)
            training = PublicTrainingData(_freeze(inputs), base.training.train_targets, base.training.folds)
            training.validate(base.task)
            metadata = {"operation": "frozen_modality_transform", "rows": _length(inputs)}
        elif data_state == "balance_composition":
            training, metadata = _balance(base.task, base.training, training_seed)
        elif data_state == "augmentation":
            training, metadata = _augment(base.task, base.training, training_seed)
        elif data_state in EXTERNAL_STATES:
            training, metadata = self._external_state(
                base.task, data_state, training_seed, base.training
            )
        elif data_state == "noop_abstention":
            training = base.training
            metadata = {
                "operation": "prespecified_noop_abstention",
                "reason": "negative_control_and_legitimate_no_data_action",
            }
        else:  # pragma: no cover - protected by the locked-state check
            raise TrackBProductionError("unsupported data state")
        source = stable_hash(
            {
                "version": TRANSFORM_VERSION,
                "task_id": task_id,
                "data_state": data_state,
                "training_seed": training_seed,
                "base_data_sha256": base.data_sha256,
                "metadata": metadata,
                "train_inputs_sha256": hash_in_memory(training.train_inputs),
                "train_targets_sha256": hash_in_memory(training.train_targets),
                "fold_sha256": training.fold_sha256,
            }
        )
        return TrackBPublicData.create(
            task=base.task,
            training=_freeze_training(training),
            source_artifact_sha256=source,
        )


def _implementation_sha256(callable_object: Any) -> str:
    source = Path(callable_object.__code__.co_filename)
    return _sha256_bytes(_safe_regular_file(source, "provider implementation").read_bytes())


def configure_process_resources(threads_per_worker: int) -> None:
    """Bound native CPU pools and hide GPUs before model libraries execute."""

    if isinstance(threads_per_worker, bool) or not 1 <= int(threads_per_worker) <= 8:
        raise TrackBProductionError("threads_per_worker must be between one and eight")
    value = str(int(threads_per_worker))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        current = os.environ.get(name)
        try:
            excessive = current is None or int(current) > int(threads_per_worker) or int(current) < 1
        except ValueError:
            excessive = True
        if excessive:
            os.environ[name] = value
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def build_production_runner(config: TrackBProductionConfig) -> TrackBPhysicalRunner:
    """Preflight every immutable input and return the exact resumable runner."""

    if not isinstance(config, TrackBProductionConfig):
        raise TrackBProductionError("production runner requires TrackBProductionConfig")
    config.validate()
    configure_process_resources(config.threads_per_worker)
    public = PreparedPublicProvider(config.data_root)
    candidates = AOpenBundleCandidateProvider(config.aopen_root)
    states = DeterministicDataStateProvider(config.external_root)
    providers = TrackBProviders(
        public_data=public,
        candidate=candidates,
        data_state=states,
        executor=hard_timeout_physical_executor,
        public_data_sha256=public.identity_sha256,
        candidate_sha256=candidates.identity_sha256,
        data_state_sha256=states.identity_sha256,
        executor_sha256=stable_hash(
            {
                "version": EXECUTOR_VERSION,
                "wall_seconds_per_cell": CELL_WALL_LIMIT_S,
                "watchdog": "isolated_process_group_hard_deadline",
                "executor_source_sha256": _implementation_sha256(
                    hard_timeout_physical_executor
                ),
            }
        ),
    )
    runner = TrackBPhysicalRunner(
        TrackBRunnerConfig(
            output_root=_absolute(config.output_root),
            worker_count=config.worker_count,
            threads_per_worker=config.threads_per_worker,
        ),
        providers,
    )
    if len(runner.expected_cells()) != EXPECTED_PHYSICAL_CELLS:
        raise TrackBProductionError("production composition changed the 480-cell frame")
    return runner


def _status(runner: TrackBPhysicalRunner) -> dict[str, Any]:
    terminal = 0
    statuses = {"complete": 0, "failed": 0, "censored": 0}
    for cell in runner.expected_cells():
        path = runner.cells_root / cell.cell_id / "record.json"
        if not path.is_file() or path.is_symlink():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        status = record.get("status")
        if status in statuses:
            terminal += 1
            statuses[status] += 1
    return {
        "schema_version": SCHEMA_VERSION,
        "invocation_sha256": runner.invocation_sha256,
        "expected_cells": EXPECTED_PHYSICAL_CELLS,
        "terminal_cells": terminal,
        "status_counts": statuses,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the production JSMB Track-B frame")
    parser.add_argument("--config", required=True, type=Path)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate", help="preflight all bundles and external artifacts")
    worker = subparsers.add_parser("run-worker", help="run/resume one deterministic shard")
    worker.add_argument("--worker-id", required=True, type=int)
    worker.add_argument("--dispatcher-invocation", required=True, type=Path)
    subparsers.add_parser(
        "run-all", help="prohibited in production; use three dispatcher-bound run-workers"
    )
    subparsers.add_parser("seal", help="seal 480 terminal cells after all worker receipts exist")
    benchmark = subparsers.add_parser(
        "benchmark-policies",
        help="run deterministic policies only after Track-A closure and the 480-cell seal",
    )
    benchmark.add_argument("--track-a-run-records", required=True, type=Path)
    subparsers.add_parser("status", help="report the current terminal denominator")
    args = parser.parse_args(argv)
    try:
        config = TrackBProductionConfig.from_file(args.config)
        configure_process_resources(config.threads_per_worker)
        runner = build_production_runner(config)
        if args.command == "validate":
            result: Any = {
                "ok": True,
                "schema_version": SCHEMA_VERSION,
                "invocation_sha256": runner.invocation_sha256,
                "expected_cells": EXPECTED_PHYSICAL_CELLS,
                "worker_count": config.worker_count,
                "threads_per_worker": config.threads_per_worker,
            }
        elif args.command == "run-worker":
            _record_dispatcher_resource_contract(
                runner,
                config=config,
                config_path=_absolute(args.config),
                dispatcher_invocation=args.dispatcher_invocation,
                worker_id=args.worker_id,
            )
            result = runner.run_worker(args.worker_id)
        elif args.command == "run-all":
            raise TrackBProductionError(
                "production run-all is prohibited; launch three dispatcher-bound run-worker jobs"
            )
        elif args.command == "seal":
            _verify_all_dispatcher_resource_contracts(
                runner,
                config=config,
                config_path=_absolute(args.config),
            )
            result = runner.seal_matrix().to_dict()
        elif args.command == "benchmark-policies":
            receipt = TrackAClosureReceipt.from_run_records(args.track_a_run_records)
            dispatcher_receipts = _verify_all_dispatcher_resource_contracts(
                runner,
                config=config,
                config_path=_absolute(args.config),
            )
            benchmark_result = runner.run_policy_benchmark(receipt)
            result = _postseal_launch_receipt(
                runner,
                benchmark=benchmark_result,
                track_a_receipt=receipt,
                dispatcher_receipts=dispatcher_receipts,
            )
        else:
            result = _status(runner)
        print(canonical_json(result).decode("utf-8"))
        return 0
    except (TrackBProductionError, TrackBRunnerError) as exc:
        print(
            canonical_json(
                {
                    "ok": False,
                    "error_class": type(exc).__name__,
                    "message": str(exc),
                }
            ).decode("utf-8")
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AOpenBundleCandidateProvider",
    "DeterministicDataStateProvider",
    "PreparedPublicProvider",
    "SCHEMA_VERSION",
    "TrackBProductionConfig",
    "TrackBProductionError",
    "build_production_runner",
    "configure_process_resources",
    "external_artifact_record",
    "hard_timeout_physical_executor",
    "main",
    "verify_dispatcher_resource_contract",
]
