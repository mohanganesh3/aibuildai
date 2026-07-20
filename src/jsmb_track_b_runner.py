#!/usr/bin/env python3
"""Physical 480-cell runner and closure gate for the locked JSMB Track B.

This module deliberately separates two phases:

1. three deterministically-owned workers materialize all physical cells without
   constructing or calling a policy; and
2. only a sealed 480-cell matrix plus a verified Track-A closure receipt can be
   bridged into :mod:`src.jsmb_track_b` for policy trajectories and oracle
   reveal.

Every terminal attempt is an atomic, content-addressed directory.  Ordinary
failures remain in the denominator, while process interruption leaves no
terminal record and is safely resumable.  Provider/executor implementation
hashes and per-cell input hashes make resume drift fail closed.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
import resource
import shutil
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Protocol, Sequence

from src.jsmb_aopen import CompiledCandidate
from src.jsmb_aopen_physical_bridge import hash_in_memory
from src.jsmb_physical import (
    PhysicalPublicEvaluationResult,
    PhysicalTask,
    PublicTrainingData,
    evaluate_public_candidate,
    prediction_bytes,
    stable_hash as physical_stable_hash,
)
from src.jsmb_track_b import (
    CellRecord,
    PolicyMetrics,
    aggregate_win_tie_loss,
    benchmark_policies,
    canonical_json,
    default_policies,
    deterministic_random_replay,
    stable_hash,
)


RUNNER_VERSION = "jsmb-track-b-physical-runner-v1"
SCHEMA_VERSION = 1
LOCKED_TASKS = (
    "jigsaw-toxic-comment-classification-challenge",
    "nomad2018-predict-transparent-conductors",
    "leaf-classification",
    "text-normalization-challenge-russian-language",
)
LOCKED_MODEL_STATES = ("anchor", "c1", "c2", "c3", "c4")
LOCKED_DATA_STATES = (
    "original",
    "clean_deduplicate",
    "task_transform",
    "balance_composition",
    "augmentation",
    "external_source_1",
    "external_source_2",
    "noop_abstention",
)
LOCKED_TRAINING_SEEDS = (17, 29, 43)
LOCKED_TRACK_A_TASKS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    "spooky-author-identification",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)
LOCKED_TRACK_A_ARMS = ("B0", "M", "D", "SEQ", "JOINT")
EXPECTED_PHYSICAL_CELLS = 480
EXPECTED_TRACK_A_RUNS = 120
MAX_WORKERS = 3
MAX_THREADS_PER_WORKER = 8
CELL_WALL_LIMIT_S = 1200.0
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_PRIVATE_KEYS = frozenset(
    {
        "ground_truth",
        "ground_truth_rows",
        "private",
        "private_data",
        "private_labels",
        "private_path",
        "private_score",
        "test_labels",
        "y_private",
        "y_test",
    }
)
_SECRET_RES = (
    re.compile(r"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}"),
)
_COST_FIELDS = ("process_cpu_s", "gpu_s", "wall_s", "max_rss_mb")


class TrackBRunnerError(RuntimeError):
    """Base error for physical execution, closure, or policy admission."""


class TrackBResumeDriftError(TrackBRunnerError):
    """A saved invocation/cell differs from the current frozen inputs."""


class TrackBWorkerLockError(TrackBRunnerError):
    """A cell is concurrently owned or its ownership record was modified."""


class TrackBMatrixNotSealedError(TrackBRunnerError):
    """Policy access was attempted before all 480 attempts were sealed."""


class TrackAClosureRequiredError(TrackBRunnerError):
    """Oracle reveal was attempted without the closed Track-A run frame."""


class TrackBPolicyMatrixError(TrackBRunnerError):
    """A sealed matrix contains failures and cannot be silently imputed."""


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise TrackBRunnerError(f"{name} must be a lowercase SHA-256")
    return value


def _require_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise TrackBRunnerError(f"{name} must be a bounded identifier")
    return value


def _reject_private(value: Any, path: str = "value") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if normalized in _PRIVATE_KEYS or normalized.startswith("private_label"):
                raise TrackBRunnerError(f"private-shaped field is forbidden at {path}")
            _reject_private(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_private(item, f"{path}[{index}]")
    elif isinstance(value, str):
        if any(pattern.search(value) for pattern in _SECRET_RES):
            raise TrackBRunnerError(f"secret-shaped value is forbidden at {path}")


def _normalize_costs(value: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(_COST_FIELDS):
        raise TrackBRunnerError(f"costs must contain exactly {list(_COST_FIELDS)}")
    output: dict[str, float] = {}
    for name in _COST_FIELDS:
        item = value[name]
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            or float(item) < 0
        ):
            raise TrackBRunnerError(f"cost {name} must be finite and nonnegative")
        output[name] = float(item)
    return output


def _zero_costs() -> dict[str, float]:
    return {name: 0.0 for name in _COST_FIELDS}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _record_hash(value: Mapping[str, Any], field: str) -> str:
    return stable_hash({key: item for key, item in value.items() if key != field})


def _canonical_file_bytes(value: Any) -> bytes:
    return canonical_json(value) + b"\n"


def _assert_no_symlink_chain(path: Path) -> None:
    absolute = Path(os.path.abspath(os.fspath(path)))
    for item in (absolute, *absolute.parents):
        if item.is_symlink():
            raise TrackBRunnerError("runner paths may not traverse symlinks")


def _atomic_write_once(path: Path, data: bytes, *, drift_label: str) -> None:
    path = Path(path)
    _assert_no_symlink_chain(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise TrackBResumeDriftError(f"{drift_label} changed")
        return
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                raise TrackBResumeDriftError(f"{drift_label} changed")
    finally:
        temporary.unlink(missing_ok=True)


def _read_canonical_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise TrackBResumeDriftError(f"{label} is missing or not a regular file")
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrackBResumeDriftError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict) or raw != _canonical_file_bytes(value):
        raise TrackBResumeDriftError(f"{label} is not canonical JSON")
    return value


def _read_canonical_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise TrackBRunnerError(f"{label} is missing or not a regular file")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_bytes().splitlines(), 1):
        if not line:
            raise TrackBRunnerError(f"{label} contains a blank line")
        try:
            value = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TrackBRunnerError(f"{label} line {number} is invalid JSON") from exc
        if not isinstance(value, dict) or canonical_json(value) != line:
            raise TrackBRunnerError(f"{label} line {number} is not canonical JSON")
        rows.append(value)
    return rows


@dataclasses.dataclass(frozen=True)
class TrackBPublicData:
    """Path-free public training capability for one task/data state/seed."""

    task: PhysicalTask
    training: PublicTrainingData
    source_artifact_sha256: str
    data_sha256: str
    fidelity: str = "low"

    @classmethod
    def create(
        cls,
        *,
        task: PhysicalTask,
        training: PublicTrainingData,
        source_artifact_sha256: str,
    ) -> "TrackBPublicData":
        if not isinstance(task, PhysicalTask) or not isinstance(training, PublicTrainingData):
            raise TrackBRunnerError("public-data provider returned unsupported records")
        training.validate(task)
        source = _require_sha256(source_artifact_sha256, "source_artifact_sha256")
        payload = {
            "task": task.to_dict(),
            "role": training.role,
            "train_inputs_sha256": hash_in_memory(training.train_inputs),
            "train_targets_sha256": hash_in_memory(training.train_targets),
            "fold_sha256": training.fold_sha256,
            "source_artifact_sha256": source,
        }
        return cls(task, training, source, stable_hash(payload))

    def validate(self) -> None:
        recreated = TrackBPublicData.create(
            task=self.task,
            training=self.training,
            source_artifact_sha256=self.source_artifact_sha256,
        )
        if recreated != self:
            raise TrackBResumeDriftError("public in-memory data hash changed")
        if self.fidelity != "low":
            raise TrackBRunnerError("Track-B accepts only the frozen low-fidelity public view")

    def identity(self) -> dict[str, Any]:
        self.validate()
        return {
            "task": self.task.to_dict(),
            "fold_sha256": self.training.fold_sha256,
            "source_artifact_sha256": self.source_artifact_sha256,
            "data_sha256": self.data_sha256,
            "fidelity": self.fidelity,
        }


@dataclasses.dataclass(frozen=True)
class PhysicalCellIdentity:
    task_id: str
    model_state: str
    data_state: str
    training_seed: int

    @property
    def cell_id(self) -> str:
        return "cell_" + stable_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "model_state": self.model_state,
            "data_state": self.data_state,
            "training_seed": self.training_seed,
        }


@dataclasses.dataclass(frozen=True)
class TrackBExecutionRequest:
    cell: PhysicalCellIdentity
    task: PhysicalTask
    training: PublicTrainingData
    candidate: CompiledCandidate
    threads: int


@dataclasses.dataclass(frozen=True)
class TrackBExecutionResult:
    metric_value: float
    predictions_bytes: bytes
    predictions_sha256: str
    costs: Mapping[str, float]
    physical_record: Mapping[str, Any]

    @classmethod
    def create(
        cls,
        *,
        metric_value: float,
        predictions_bytes: bytes,
        costs: Mapping[str, Any],
        physical_record: Mapping[str, Any],
    ) -> "TrackBExecutionResult":
        if (
            isinstance(metric_value, bool)
            or not isinstance(metric_value, (int, float))
            or not math.isfinite(float(metric_value))
        ):
            raise TrackBRunnerError("physical metric must be finite")
        if not isinstance(predictions_bytes, bytes) or not predictions_bytes:
            raise TrackBRunnerError("physical predictions must be nonempty immutable bytes")
        if not isinstance(physical_record, Mapping):
            raise TrackBRunnerError("physical record must be a mapping")
        _reject_private(physical_record, "physical_record")
        canonical_json(physical_record)
        return cls(
            float(metric_value),
            predictions_bytes,
            _sha256_bytes(predictions_bytes),
            _normalize_costs(costs),
            dict(physical_record),
        )


class CellExecutionFailure(RuntimeError):
    """Expected terminal failure carrying already-measured resource cost."""

    def __init__(
        self,
        failure_class: str,
        failure_message: str,
        *,
        costs: Mapping[str, Any] | None = None,
        status: str = "failed",
    ) -> None:
        self.failure_class = _require_identifier(failure_class, "failure_class")
        if (
            not isinstance(failure_message, str)
            or not 1 <= len(failure_message.strip()) <= 500
            or any(pattern.search(failure_message) for pattern in _SECRET_RES)
        ):
            raise TrackBRunnerError("failure_message must be bounded safe text")
        if status not in {"failed", "censored"}:
            raise TrackBRunnerError("terminal failure status must be failed or censored")
        self.failure_message = failure_message.strip()
        self.costs = _normalize_costs(costs or _zero_costs())
        self.status = status
        super().__init__(self.failure_message)


class PublicDataProvider(Protocol):
    def __call__(self, task_id: str, training_seed: int) -> TrackBPublicData: ...


class CandidateProvider(Protocol):
    def __call__(
        self, task_id: str, model_state: str, training_seed: int
    ) -> CompiledCandidate: ...


class DataStateProvider(Protocol):
    def __call__(
        self,
        task_id: str,
        data_state: str,
        training_seed: int,
        base: TrackBPublicData,
    ) -> TrackBPublicData: ...


class PhysicalExecutor(Protocol):
    def __call__(
        self, request: TrackBExecutionRequest
    ) -> TrackBExecutionResult | PhysicalPublicEvaluationResult: ...


@dataclasses.dataclass(frozen=True)
class TrackBProviders:
    public_data: PublicDataProvider
    candidate: CandidateProvider
    data_state: DataStateProvider
    executor: PhysicalExecutor
    public_data_sha256: str
    candidate_sha256: str
    data_state_sha256: str
    executor_sha256: str

    def validate(self) -> None:
        for name in ("public_data", "candidate", "data_state", "executor"):
            if not callable(getattr(self, name)):
                raise TrackBRunnerError(f"{name} provider must be callable")
        for name in (
            "public_data_sha256",
            "candidate_sha256",
            "data_state_sha256",
            "executor_sha256",
        ):
            _require_sha256(getattr(self, name), name)

    def identity(self) -> dict[str, str]:
        self.validate()
        return {
            "public_data_sha256": self.public_data_sha256,
            "candidate_sha256": self.candidate_sha256,
            "data_state_sha256": self.data_state_sha256,
            "executor_sha256": self.executor_sha256,
        }


@dataclasses.dataclass(frozen=True)
class TrackBRunnerConfig:
    output_root: Path
    worker_count: int = 3
    threads_per_worker: int = 8
    wall_seconds_per_cell: float = CELL_WALL_LIMIT_S
    policy_cost_units_per_cell: float = 1.0

    def validate(self) -> None:
        if (
            isinstance(self.worker_count, bool)
            or not isinstance(self.worker_count, int)
            or not 1 <= self.worker_count <= MAX_WORKERS
        ):
            raise TrackBRunnerError("worker_count must be between one and three")
        if (
            isinstance(self.threads_per_worker, bool)
            or not isinstance(self.threads_per_worker, int)
            or not 1 <= self.threads_per_worker <= MAX_THREADS_PER_WORKER
        ):
            raise TrackBRunnerError("threads_per_worker must be between one and eight")
        if float(self.wall_seconds_per_cell) != CELL_WALL_LIMIT_S:
            raise TrackBRunnerError("Track-B cell wall limit is frozen at 1200 seconds")
        if float(self.policy_cost_units_per_cell) != 1.0:
            raise TrackBRunnerError("Track-B v1 uses one predeclared cost unit per cell")
        _assert_no_symlink_chain(Path(self.output_root).parent)

    def invocation(self, provider_identity: Mapping[str, str]) -> dict[str, Any]:
        self.validate()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "tasks": list(LOCKED_TASKS),
            "model_states": list(LOCKED_MODEL_STATES),
            "data_states": list(LOCKED_DATA_STATES),
            "training_seeds": list(LOCKED_TRAINING_SEEDS),
            "physical_cells": EXPECTED_PHYSICAL_CELLS,
            "worker_count": self.worker_count,
            "maximum_workers": MAX_WORKERS,
            "threads_per_worker": self.threads_per_worker,
            "wall_seconds_per_cell": float(self.wall_seconds_per_cell),
            "policy_cost_units_per_cell": float(self.policy_cost_units_per_cell),
            "provider_identity": dict(provider_identity),
            "policy_access": "forbidden_until_matrix_seal_and_track_a_closure",
        }
        return payload | {"invocation_sha256": stable_hash(payload)}


@dataclasses.dataclass(frozen=True)
class TrackAClosureReceipt:
    schema_version: int
    role: str
    closed_run_count: int
    run_records_sha256: str
    coverage_sha256: str
    receipt_sha256: str

    @classmethod
    def from_run_records(cls, path: str | Path) -> "TrackAClosureReceipt":
        source = Path(path)
        rows = _read_canonical_jsonl(source, "Track-A run records")
        expected = {
            (task, arm, seed)
            for task in LOCKED_TRACK_A_TASKS
            for arm in LOCKED_TRACK_A_ARMS
            for seed in (0, 1, 2)
        }
        actual: set[tuple[str, str, int]] = set()
        run_ids: set[str] = set()
        for row in rows:
            try:
                key = (str(row["task_id"]), str(row["arm"]), row["agent_seed"])
            except KeyError as exc:
                raise TrackAClosureRequiredError("Track-A run record lacks its identity") from exc
            if isinstance(key[2], bool) or not isinstance(key[2], int):
                raise TrackAClosureRequiredError("Track-A agent seed is invalid")
            if key in actual:
                raise TrackAClosureRequiredError("Track-A run coverage contains duplicates")
            actual.add(key)
            run_id = row.get("run_id")
            if not isinstance(run_id, str) or not run_id or run_id in run_ids:
                raise TrackAClosureRequiredError("Track-A run IDs are absent or duplicated")
            run_ids.add(run_id)
            if row.get("status") not in {"complete", "failed", "censored"}:
                raise TrackAClosureRequiredError("Track-A run status is not terminal")
        if len(rows) != EXPECTED_TRACK_A_RUNS or actual != expected:
            raise TrackAClosureRequiredError("Track-A does not have exact 8 x 5 x 3 closure")
        coverage = [list(item) for item in sorted(actual)]
        payload = {
            "schema_version": SCHEMA_VERSION,
            "role": "jsmb_track_a_closure_gate",
            "closed_run_count": len(rows),
            "run_records_sha256": _sha256_bytes(source.read_bytes()),
            "coverage_sha256": stable_hash(coverage),
        }
        return cls(**payload, receipt_sha256=stable_hash(payload))

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION or self.role != "jsmb_track_a_closure_gate":
            raise TrackAClosureRequiredError("Track-A closure receipt identity is invalid")
        if self.closed_run_count != EXPECTED_TRACK_A_RUNS:
            raise TrackAClosureRequiredError("Track-A closure receipt count is invalid")
        _require_sha256(self.run_records_sha256, "run_records_sha256")
        _require_sha256(self.coverage_sha256, "coverage_sha256")
        payload = {
            "schema_version": self.schema_version,
            "role": self.role,
            "closed_run_count": self.closed_run_count,
            "run_records_sha256": self.run_records_sha256,
            "coverage_sha256": self.coverage_sha256,
        }
        expected_coverage = [
            list(item)
            for item in sorted(
                (task, arm, seed)
                for task in LOCKED_TRACK_A_TASKS
                for arm in LOCKED_TRACK_A_ARMS
                for seed in (0, 1, 2)
            )
        ]
        if self.coverage_sha256 != stable_hash(expected_coverage):
            raise TrackAClosureRequiredError("Track-A closure coverage hash is invalid")
        if self.receipt_sha256 != stable_hash(payload):
            raise TrackAClosureRequiredError("Track-A closure receipt hash is invalid")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class MatrixSeal:
    invocation_sha256: str
    cells_jsonl_sha256: str
    matrix_commitment_sha256: str
    terminal_cells: int
    complete_cells: int
    failed_cells: int
    censored_cells: int
    seal_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "invocation_sha256": self.invocation_sha256,
            "cells_jsonl_sha256": self.cells_jsonl_sha256,
            "matrix_commitment_sha256": self.matrix_commitment_sha256,
            "terminal_cells": self.terminal_cells,
            "complete_cells": self.complete_cells,
            "failed_cells": self.failed_cells,
            "censored_cells": self.censored_cells,
            "seal_sha256": self.seal_sha256,
        }

    @classmethod
    def create(
        cls,
        *,
        invocation_sha256: str,
        cells_jsonl_sha256: str,
        records: Sequence[Mapping[str, Any]],
    ) -> "MatrixSeal":
        counts = {
            status: sum(record.get("status") == status for record in records)
            for status in ("complete", "failed", "censored")
        }
        payload = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "invocation_sha256": _require_sha256(invocation_sha256, "invocation_sha256"),
            "cells_jsonl_sha256": _require_sha256(cells_jsonl_sha256, "cells_jsonl_sha256"),
            "matrix_commitment_sha256": stable_hash(list(records)),
            "terminal_cells": len(records),
            "complete_cells": counts["complete"],
            "failed_cells": counts["failed"],
            "censored_cells": counts["censored"],
        }
        return cls(
            invocation_sha256=payload["invocation_sha256"],
            cells_jsonl_sha256=payload["cells_jsonl_sha256"],
            matrix_commitment_sha256=payload["matrix_commitment_sha256"],
            terminal_cells=payload["terminal_cells"],
            complete_cells=payload["complete_cells"],
            failed_cells=payload["failed_cells"],
            censored_cells=payload["censored_cells"],
            seal_sha256=stable_hash(payload),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MatrixSeal":
        required = {
            "schema_version",
            "runner_version",
            "invocation_sha256",
            "cells_jsonl_sha256",
            "matrix_commitment_sha256",
            "terminal_cells",
            "complete_cells",
            "failed_cells",
            "censored_cells",
            "seal_sha256",
        }
        if set(value) != required or value.get("schema_version") != SCHEMA_VERSION:
            raise TrackBResumeDriftError("matrix seal fields or schema changed")
        for name in (
            "invocation_sha256",
            "cells_jsonl_sha256",
            "matrix_commitment_sha256",
            "seal_sha256",
        ):
            try:
                _require_sha256(value.get(name), name)
            except TrackBRunnerError as exc:
                raise TrackBResumeDriftError(str(exc)) from exc
        for name in (
            "terminal_cells",
            "complete_cells",
            "failed_cells",
            "censored_cells",
        ):
            item = value.get(name)
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise TrackBResumeDriftError("matrix seal counts must be nonnegative integers")
        if (
            value["complete_cells"] + value["failed_cells"] + value["censored_cells"]
            != value["terminal_cells"]
        ):
            raise TrackBResumeDriftError("matrix seal terminal counts do not sum")
        result = cls(
            invocation_sha256=str(value["invocation_sha256"]),
            cells_jsonl_sha256=str(value["cells_jsonl_sha256"]),
            matrix_commitment_sha256=str(value["matrix_commitment_sha256"]),
            terminal_cells=int(value["terminal_cells"]),
            complete_cells=int(value["complete_cells"]),
            failed_cells=int(value["failed_cells"]),
            censored_cells=int(value["censored_cells"]),
            seal_sha256=str(value["seal_sha256"]),
        )
        payload = {key: value[key] for key in required if key != "seal_sha256"}
        if value.get("runner_version") != RUNNER_VERSION or result.seal_sha256 != stable_hash(payload):
            raise TrackBResumeDriftError("matrix seal hash is invalid")
        return result


def default_physical_executor(
    request: TrackBExecutionRequest,
) -> PhysicalPublicEvaluationResult:
    """Default executor uses the no-test-capability public OOF seam."""

    return evaluate_public_candidate(
        task=request.task,
        data=request.training,
        candidate=request.candidate,
        seed=request.cell.training_seed,
        threads=request.threads,
    )


def _candidate_identity(candidate: CompiledCandidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "preset": candidate.preset,
        "tuning_rung": candidate.tuning_rung,
        "tuning_config_sha256": _sha256_bytes(candidate.tuning_config_json.encode("utf-8")),
        "artifact_hashes": dict(candidate.artifact_hashes),
    }


def _normalize_result(
    value: TrackBExecutionResult | PhysicalPublicEvaluationResult,
    request: TrackBExecutionRequest,
) -> TrackBExecutionResult:
    if isinstance(value, TrackBExecutionResult):
        return TrackBExecutionResult.create(
            metric_value=value.metric_value,
            predictions_bytes=value.predictions_bytes,
            costs=value.costs,
            physical_record=value.physical_record,
        )
    if not isinstance(value, PhysicalPublicEvaluationResult):
        raise TrackBRunnerError("physical executor returned an unsupported result")
    scientific = value.scientific_payload()
    if physical_stable_hash(scientific) != value.scientific_record_sha256:
        raise TrackBRunnerError("physical result scientific hash is invalid")
    if (
        value.task != request.task
        or value.candidate_id != request.candidate.candidate_id
        or value.preset != request.candidate.preset
        or value.tuning_rung != request.candidate.tuning_rung
        or value.fold_sha256 != request.training.fold_sha256
        or dict(value.artifact_hashes) != dict(request.candidate.artifact_hashes)
    ):
        raise TrackBRunnerError("physical result is bound to another task/candidate/data split")
    resources = value.resources.to_dict()
    return TrackBExecutionResult.create(
        metric_value=value.validation_metric,
        predictions_bytes=prediction_bytes(value.oof_predictions),
        costs={
            "process_cpu_s": resources["process_cpu_s"],
            "gpu_s": resources["gpu_s"],
            "wall_s": resources["wall_s"],
            "max_rss_mb": resources["peak_rss_mb"],
        },
        physical_record=scientific
        | {
            "resources": resources,
            "scientific_record_sha256": value.scientific_record_sha256,
        },
    )


class TrackBPhysicalRunner:
    """Execute/resume the exact locked physical frame, then seal it."""

    def __init__(self, config: TrackBRunnerConfig, providers: TrackBProviders) -> None:
        config.validate()
        providers.validate()
        self.config = config
        self.providers = providers
        self.root = Path(os.path.abspath(os.fspath(config.output_root)))
        _assert_no_symlink_chain(self.root.parent)
        if self.root.exists() and (self.root.is_symlink() or not self.root.is_dir()):
            raise TrackBResumeDriftError("runner root changed type or became a symlink")
        self.root.mkdir(parents=True, exist_ok=True)
        self.cells_root = self.root / "cells"
        self.locks_root = self.root / "locks"
        self.work_root = self.root / ".work"
        self.workers_root = self.root / "workers"
        for directory in (
            self.cells_root,
            self.locks_root,
            self.work_root,
            self.workers_root,
        ):
            if directory.exists() and (directory.is_symlink() or not directory.is_dir()):
                raise TrackBResumeDriftError("runner directory boundary changed")
            directory.mkdir(exist_ok=True)
        self.invocation = config.invocation(providers.identity())
        self.invocation_sha256 = str(self.invocation["invocation_sha256"])
        _atomic_write_once(
            self.root / "invocation.json",
            _canonical_file_bytes(self.invocation),
            drift_label="Track-B invocation",
        )
        self._cache_lock = threading.RLock()
        self._base_cache: dict[tuple[str, int], TrackBPublicData] = {}
        self._state_cache: dict[tuple[str, str, int], TrackBPublicData] = {}
        self._candidate_cache: dict[tuple[str, str, int], CompiledCandidate] = {}

    @staticmethod
    def expected_cells() -> tuple[PhysicalCellIdentity, ...]:
        cells = tuple(
            PhysicalCellIdentity(task, model, data, seed)
            for task in LOCKED_TASKS
            for model in LOCKED_MODEL_STATES
            for data in LOCKED_DATA_STATES
            for seed in LOCKED_TRAINING_SEEDS
        )
        if len(cells) != EXPECTED_PHYSICAL_CELLS:
            raise AssertionError("locked Track-B frame no longer contains 480 cells")
        return cells

    def owner_for(self, cell: PhysicalCellIdentity) -> int:
        try:
            index = self.expected_cells().index(cell)
        except ValueError as exc:
            raise TrackBRunnerError("cell is outside the locked frame") from exc
        return index % self.config.worker_count

    def _base_data(self, task_id: str, seed: int) -> TrackBPublicData:
        key = (task_id, seed)
        with self._cache_lock:
            if key not in self._base_cache:
                value = self.providers.public_data(task_id, seed)
                if not isinstance(value, TrackBPublicData):
                    raise TrackBRunnerError("public-data provider returned an unsupported value")
                value.validate()
                if value.task.task_id != task_id:
                    raise TrackBRunnerError("public-data provider returned another task")
                self._base_cache[key] = value
            return self._base_cache[key]

    def _state_data(self, cell: PhysicalCellIdentity) -> TrackBPublicData:
        key = (cell.task_id, cell.data_state, cell.training_seed)
        with self._cache_lock:
            if key not in self._state_cache:
                base = self._base_data(cell.task_id, cell.training_seed)
                value = self.providers.data_state(
                    cell.task_id,
                    cell.data_state,
                    cell.training_seed,
                    base,
                )
                if not isinstance(value, TrackBPublicData):
                    raise TrackBRunnerError("data-state provider returned an unsupported value")
                value.validate()
                if value.task != base.task or value.task.task_id != cell.task_id:
                    raise TrackBRunnerError("data-state provider changed the physical task")
                self._state_cache[key] = value
            return self._state_cache[key]

    def _candidate(self, cell: PhysicalCellIdentity) -> CompiledCandidate:
        key = (cell.task_id, cell.model_state, cell.training_seed)
        with self._cache_lock:
            if key not in self._candidate_cache:
                value = self.providers.candidate(*key)
                if not isinstance(value, CompiledCandidate):
                    raise TrackBRunnerError("candidate provider returned an unsupported value")
                self._candidate_cache[key] = value
            return self._candidate_cache[key]

    def _prepare(
        self, cell: PhysicalCellIdentity
    ) -> tuple[TrackBPublicData, CompiledCandidate, dict[str, Any], str]:
        data = self._state_data(cell)
        candidate = self._candidate(cell)
        inputs = {
            "schema_version": SCHEMA_VERSION,
            "invocation_sha256": self.invocation_sha256,
            "cell": cell.to_dict(),
            "public_data": data.identity(),
            "candidate": _candidate_identity(candidate),
        }
        return data, candidate, inputs, stable_hash(inputs)

    def _lock_record(self, cell: PhysicalCellIdentity) -> dict[str, Any]:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "invocation_sha256": self.invocation_sha256,
            "cell_id": cell.cell_id,
            "owner_worker": self.owner_for(cell),
            "worker_count": self.config.worker_count,
        }
        return payload | {"lock_sha256": stable_hash(payload)}

    @contextmanager
    def _cell_lock(self, cell: PhysicalCellIdentity) -> Iterator[None]:
        lock_path = self.locks_root / f"{cell.cell_id}.lock"
        expected = _canonical_file_bytes(self._lock_record(cell))
        _atomic_write_once(lock_path, expected, drift_label="cell ownership lock")
        handle = lock_path.open("r+b")
        try:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise TrackBWorkerLockError(
                    f"cell {cell.cell_id} is already owned by another worker"
                ) from exc
            if handle.read() != expected:
                raise TrackBWorkerLockError("cell ownership lock content changed")
            yield
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()

    def _cell_dir(self, cell: PhysicalCellIdentity) -> Path:
        return self.cells_root / cell.cell_id

    def _complete_record(
        self,
        *,
        cell: PhysicalCellIdentity,
        input_sha256: str,
        data: TrackBPublicData,
        candidate: CompiledCandidate,
        result: TrackBExecutionResult,
        artifact_sha256: str,
        physical_sha256: str,
    ) -> dict[str, Any]:
        if result.costs["wall_s"] > self.config.wall_seconds_per_cell:
            raise CellExecutionFailure(
                "wall_budget_exceeded",
                "The physical cell exceeded the frozen 1200-second wall budget.",
                costs=result.costs,
                status="censored",
            )
        direction = data.task.metric_direction
        loss = result.metric_value if direction == "minimize" else -result.metric_value
        payload = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "cell_id": cell.cell_id,
            **cell.to_dict(),
            "owner_worker": self.owner_for(cell),
            "status": "complete",
            "metric_name": data.task.metric_name,
            "metric_direction": direction,
            "metric_value": result.metric_value,
            "loss": loss,
            "predictions_sha256": result.predictions_sha256,
            "costs": dict(result.costs),
            "failure_class": None,
            "failure_message": None,
            "input_sha256": input_sha256,
            "data_sha256": data.data_sha256,
            "candidate": _candidate_identity(candidate),
            "physical_record_sha256": physical_sha256,
            "artifact_sha256": artifact_sha256,
            "policy_cost_units": self.config.policy_cost_units_per_cell,
        }
        return payload | {"record_sha256": stable_hash(payload)}

    def _failure_record(
        self,
        *,
        cell: PhysicalCellIdentity,
        failure: CellExecutionFailure,
        input_sha256: str | None,
        artifact_sha256: str,
    ) -> dict[str, Any]:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "cell_id": cell.cell_id,
            **cell.to_dict(),
            "owner_worker": self.owner_for(cell),
            "status": failure.status,
            "metric_name": None,
            "metric_direction": None,
            "metric_value": None,
            "loss": None,
            "predictions_sha256": None,
            "costs": dict(failure.costs),
            "failure_class": failure.failure_class,
            "failure_message": failure.failure_message,
            "input_sha256": input_sha256,
            "data_sha256": None,
            "candidate": None,
            "physical_record_sha256": None,
            "artifact_sha256": artifact_sha256,
            "policy_cost_units": self.config.policy_cost_units_per_cell,
        }
        return payload | {"record_sha256": stable_hash(payload)}

    def _write_terminal(
        self,
        cell: PhysicalCellIdentity,
        files: Mapping[str, bytes],
    ) -> None:
        destination = self._cell_dir(cell)
        if destination.exists():
            raise TrackBResumeDriftError("terminal cell appeared during execution")
        work = self.work_root / cell.cell_id
        if work.exists():
            if work.is_symlink() or not work.is_dir():
                raise TrackBResumeDriftError("cell work path changed type")
            shutil.rmtree(work)
        work.mkdir()
        try:
            for name, data in files.items():
                path = work / name
                path.write_bytes(data)
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
            os.replace(work, destination)
        except BaseException:
            if work.exists() and not work.is_symlink():
                shutil.rmtree(work)
            raise

    def _execute_cell(self, cell: PhysicalCellIdentity) -> dict[str, Any]:
        input_sha: str | None = None
        inputs: dict[str, Any] | None = None
        data: TrackBPublicData | None = None
        candidate: CompiledCandidate | None = None
        wall_start = time.perf_counter()
        cpu_start = time.process_time()
        try:
            data, candidate, inputs, input_sha = self._prepare(cell)
            request = TrackBExecutionRequest(
                cell=cell,
                task=data.task,
                training=data.training,
                candidate=candidate,
                threads=self.config.threads_per_worker,
            )
            result = _normalize_result(self.providers.executor(request), request)
            data.validate()  # Detect an executor mutating a shared public capability.
            physical_bytes = _canonical_file_bytes(dict(result.physical_record))
            physical_hash = _sha256_bytes(physical_bytes)
            artifact_hash = stable_hash(
                {
                    "predictions_sha256": result.predictions_sha256,
                    "physical_record_file_sha256": physical_hash,
                }
            )
            record = self._complete_record(
                cell=cell,
                input_sha256=input_sha,
                data=data,
                candidate=candidate,
                result=result,
                artifact_sha256=artifact_hash,
                physical_sha256=physical_hash,
            )
            self._write_terminal(
                cell,
                {
                    "input.json": _canonical_file_bytes(inputs),
                    "oof_predictions.bin": result.predictions_bytes,
                    "physical.json": physical_bytes,
                    "record.json": _canonical_file_bytes(record),
                },
            )
            return record
        except CellExecutionFailure as exc:
            failure = exc
        except Exception as exc:
            raw_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rss_mb = raw_rss / (1024.0 * 1024.0) if sys.platform == "darwin" else raw_rss / 1024.0
            failure = CellExecutionFailure(
                "executor_exception." + _require_identifier(type(exc).__name__, "exception_type"),
                f"The frozen physical cell terminated with {type(exc).__name__}.",
                costs={
                    "process_cpu_s": max(0.0, time.process_time() - cpu_start),
                    "gpu_s": 0.0,
                    "wall_s": max(0.0, time.perf_counter() - wall_start),
                    "max_rss_mb": max(0.0, rss_mb),
                },
            )
        failure_payload = {
            "schema_version": SCHEMA_VERSION,
            "status": failure.status,
            "failure_class": failure.failure_class,
            "failure_message": failure.failure_message,
            "costs": failure.costs,
        }
        failure_payload["failure_sha256"] = stable_hash(failure_payload)
        failure_bytes = _canonical_file_bytes(failure_payload)
        record = self._failure_record(
            cell=cell,
            failure=failure,
            input_sha256=input_sha,
            artifact_sha256=_sha256_bytes(failure_bytes),
        )
        files = {
            "failure.json": failure_bytes,
            "record.json": _canonical_file_bytes(record),
        }
        if inputs is not None:
            files["input.json"] = _canonical_file_bytes(inputs)
        self._write_terminal(
            cell,
            files,
        )
        return record

    def _verify_terminal(
        self, cell: PhysicalCellIdentity, *, verify_inputs: bool = True
    ) -> dict[str, Any]:
        directory = self._cell_dir(cell)
        if directory.is_symlink() or not directory.is_dir():
            raise TrackBResumeDriftError(f"terminal cell is absent: {cell.cell_id}")
        record = _read_canonical_json(directory / "record.json", "cell record")
        if record.get("record_sha256") != _record_hash(record, "record_sha256"):
            raise TrackBResumeDriftError("cell record hash is invalid")
        if (
            record.get("cell_id") != cell.cell_id
            or any(record.get(key) != value for key, value in cell.to_dict().items())
            or record.get("runner_version") != RUNNER_VERSION
            or record.get("owner_worker") != self.owner_for(cell)
        ):
            raise TrackBResumeDriftError("terminal cell identity changed")
        _normalize_costs(record.get("costs"))
        status = record.get("status")
        names = {path.name for path in directory.iterdir()}
        if any(path.is_symlink() or not path.is_file() for path in directory.iterdir()):
            raise TrackBResumeDriftError("terminal cell artifacts must be regular files")
        if status == "complete":
            if names != {"input.json", "oof_predictions.bin", "physical.json", "record.json"}:
                raise TrackBResumeDriftError("complete cell artifact set changed")
            predictions_hash = _sha256_bytes((directory / "oof_predictions.bin").read_bytes())
            physical_hash = _sha256_bytes((directory / "physical.json").read_bytes())
            artifact_hash = stable_hash(
                {
                    "predictions_sha256": predictions_hash,
                    "physical_record_file_sha256": physical_hash,
                }
            )
            if (
                record.get("predictions_sha256") != predictions_hash
                or record.get("physical_record_sha256") != physical_hash
                or record.get("artifact_sha256") != artifact_hash
                or record.get("failure_class") is not None
                or record.get("failure_message") is not None
            ):
                raise TrackBResumeDriftError("complete cell artifact hashes changed")
            inputs = _read_canonical_json(directory / "input.json", "cell input")
            if stable_hash(inputs) != record.get("input_sha256"):
                raise TrackBResumeDriftError("saved cell input hash is invalid")
            if verify_inputs:
                _, _, expected_inputs, expected_sha = self._prepare(cell)
                if inputs != expected_inputs or record.get("input_sha256") != expected_sha:
                    raise TrackBResumeDriftError("cell provider/candidate input drifted")
        elif status in {"failed", "censored"}:
            expected_names = {"failure.json", "record.json"}
            if record.get("input_sha256") is not None:
                expected_names.add("input.json")
            if names != expected_names:
                raise TrackBResumeDriftError("failed cell artifact set changed")
            failure = _read_canonical_json(directory / "failure.json", "cell failure")
            if failure.get("failure_sha256") != _record_hash(failure, "failure_sha256"):
                raise TrackBResumeDriftError("cell failure hash is invalid")
            if (
                record.get("artifact_sha256")
                != _sha256_bytes((directory / "failure.json").read_bytes())
                or record.get("failure_class") != failure.get("failure_class")
                or record.get("failure_message") != failure.get("failure_message")
                or record.get("costs") != failure.get("costs")
            ):
                raise TrackBResumeDriftError("failed cell evidence changed")
            if "input.json" in names:
                inputs = _read_canonical_json(directory / "input.json", "failed cell input")
                if stable_hash(inputs) != record.get("input_sha256"):
                    raise TrackBResumeDriftError("failed cell input hash is invalid")
                if verify_inputs:
                    _, _, expected_inputs, expected_sha = self._prepare(cell)
                    if inputs != expected_inputs or expected_sha != record.get("input_sha256"):
                        raise TrackBResumeDriftError("failed cell provider/candidate input drifted")
        else:
            raise TrackBResumeDriftError("terminal cell status is invalid")
        return record

    def run_worker(self, worker_id: int) -> dict[str, Any]:
        if (
            isinstance(worker_id, bool)
            or not isinstance(worker_id, int)
            or not 0 <= worker_id < self.config.worker_count
        ):
            raise TrackBRunnerError("worker_id is outside the frozen worker frame")
        owned = tuple(
            cell for cell in self.expected_cells() if self.owner_for(cell) == worker_id
        )
        records: list[dict[str, Any]] = []
        for cell in owned:
            with self._cell_lock(cell):
                if self._cell_dir(cell).exists():
                    record = self._verify_terminal(cell)
                else:
                    record = self._execute_cell(cell)
                    record = self._verify_terminal(cell)
                records.append(record)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "invocation_sha256": self.invocation_sha256,
            "worker_id": worker_id,
            "worker_count": self.config.worker_count,
            "owned_cell_count": len(owned),
            "terminal_cell_ids": [record["cell_id"] for record in records],
            "terminal_record_sha256s": [record["record_sha256"] for record in records],
            "status_counts": {
                status: sum(record["status"] == status for record in records)
                for status in ("complete", "failed", "censored")
            },
        }
        receipt = payload | {"worker_receipt_sha256": stable_hash(payload)}
        _atomic_write_once(
            self.workers_root / f"worker-{worker_id}.json",
            _canonical_file_bytes(receipt),
            drift_label=f"worker {worker_id} receipt",
        )
        return receipt

    def run_all(self) -> tuple[dict[str, Any], ...]:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.config.worker_count,
            thread_name_prefix="jsmb-track-b",
        ) as pool:
            futures = [pool.submit(self.run_worker, worker) for worker in range(self.config.worker_count)]
            results = [future.result() for future in futures]
        return tuple(sorted(results, key=lambda item: item["worker_id"]))

    def _verify_worker_receipts(self) -> None:
        for worker in range(self.config.worker_count):
            receipt = _read_canonical_json(
                self.workers_root / f"worker-{worker}.json", "worker receipt"
            )
            if receipt.get("worker_receipt_sha256") != _record_hash(
                receipt, "worker_receipt_sha256"
            ):
                raise TrackBResumeDriftError("worker receipt hash is invalid")
            expected_ids = [
                cell.cell_id
                for cell in self.expected_cells()
                if self.owner_for(cell) == worker
            ]
            expected_records = [
                self._verify_terminal(cell)
                for cell in self.expected_cells()
                if self.owner_for(cell) == worker
            ]
            if (
                receipt.get("invocation_sha256") != self.invocation_sha256
                or receipt.get("worker_id") != worker
                or receipt.get("worker_count") != self.config.worker_count
                or receipt.get("terminal_cell_ids") != expected_ids
                or receipt.get("owned_cell_count") != len(expected_ids)
                or receipt.get("terminal_record_sha256s")
                != [record["record_sha256"] for record in expected_records]
                or receipt.get("status_counts")
                != {
                    status: sum(record["status"] == status for record in expected_records)
                    for status in ("complete", "failed", "censored")
                }
            ):
                raise TrackBResumeDriftError("worker receipt ownership changed")

    def seal_matrix(self) -> MatrixSeal:
        """Seal all terminal attempts; no policy is constructed in this method."""

        self._verify_worker_receipts()
        records = [self._verify_terminal(cell) for cell in self.expected_cells()]
        if len(records) != EXPECTED_PHYSICAL_CELLS:
            raise TrackBMatrixNotSealedError("Track-B matrix does not contain 480 terminal cells")
        cells_bytes = b"".join(canonical_json(record) + b"\n" for record in records)
        _atomic_write_once(
            self.root / "cells.jsonl",
            cells_bytes,
            drift_label="sealed cells.jsonl",
        )
        seal = MatrixSeal.create(
            invocation_sha256=self.invocation_sha256,
            cells_jsonl_sha256=_sha256_bytes(cells_bytes),
            records=records,
        )
        _atomic_write_once(
            self.root / "matrix_seal.json",
            _canonical_file_bytes(seal.to_dict()),
            drift_label="matrix seal",
        )
        return self.verify_matrix_seal()

    def verify_matrix_seal(self) -> MatrixSeal:
        path = self.root / "matrix_seal.json"
        if not path.exists():
            raise TrackBMatrixNotSealedError("physical matrix is not sealed")
        seal = MatrixSeal.from_dict(_read_canonical_json(path, "matrix seal"))
        cells_path = self.root / "cells.jsonl"
        rows = _read_canonical_jsonl(cells_path, "sealed cells")
        if (
            seal.invocation_sha256 != self.invocation_sha256
            or seal.terminal_cells != EXPECTED_PHYSICAL_CELLS
            or seal.cells_jsonl_sha256 != _sha256_bytes(cells_path.read_bytes())
            or seal.matrix_commitment_sha256 != stable_hash(rows)
        ):
            raise TrackBResumeDriftError("sealed matrix commitment changed")
        recreated = MatrixSeal.create(
            invocation_sha256=self.invocation_sha256,
            cells_jsonl_sha256=_sha256_bytes(cells_path.read_bytes()),
            records=rows,
        )
        if recreated != seal:
            raise TrackBResumeDriftError("sealed matrix counts or commitment changed")
        expected_ids = [cell.cell_id for cell in self.expected_cells()]
        if [row.get("cell_id") for row in rows] != expected_ids:
            raise TrackBResumeDriftError("sealed matrix order/coverage changed")
        artifact_rows = [self._verify_terminal(cell) for cell in self.expected_cells()]
        if artifact_rows != rows:
            raise TrackBResumeDriftError("sealed cells disagree with atomic cell artifacts")
        for row in rows:
            if row.get("record_sha256") != _record_hash(row, "record_sha256"):
                raise TrackBResumeDriftError("sealed cell record hash is invalid")
        return seal

    def _sealed_rows_for_policy(
        self, receipt: TrackAClosureReceipt
    ) -> tuple[MatrixSeal, list[dict[str, Any]]]:
        if not isinstance(receipt, TrackAClosureReceipt):
            raise TrackAClosureRequiredError("a verified Track-A closure receipt is required")
        receipt.validate()
        seal = self.verify_matrix_seal()
        rows = _read_canonical_jsonl(self.root / "cells.jsonl", "sealed cells")
        failures = [row for row in rows if row.get("status") != "complete"]
        if failures:
            raise TrackBPolicyMatrixError(
                f"sealed physical matrix retains {len(failures)} failed/censored cells; policy outcomes are not imputed"
            )
        return seal, rows

    def run_policy_benchmark(
        self,
        track_a_receipt: TrackAClosureReceipt,
        *,
        random_replays: int = 10_000,
    ) -> dict[str, Any]:
        """After both gates close, run six policies and count-matched RAND replays."""

        if random_replays != 10_000:
            raise TrackBRunnerError("Track-B v1 requires exactly 10,000 random replays")
        seal, rows = self._sealed_rows_for_policy(track_a_receipt)
        by_key = {
            (row["task_id"], row["model_state"], row["data_state"], row["training_seed"]): row
            for row in rows
        }
        run_payloads: list[dict[str, Any]] = []
        replay_payloads: list[dict[str, Any]] = []
        policy_metrics: list[PolicyMetrics] = []
        policy_root = self.root / "policy_ledgers"
        for task in LOCKED_TASKS:
            for seed in LOCKED_TRAINING_SEEDS:
                records = tuple(
                    CellRecord.create(
                        (model, data),
                        loss=float(by_key[(task, model, data, seed)]["loss"]),
                        cost_units=self.config.policy_cost_units_per_cell,
                        artifact_sha256=str(
                            by_key[(task, model, data, seed)]["artifact_sha256"]
                        ),
                    )
                    for model in LOCKED_MODEL_STATES
                    for data in LOCKED_DATA_STATES
                )
                runs = benchmark_policies(
                    task_id=task,
                    records=records,
                    algorithms=LOCKED_MODEL_STATES,
                    data_states=LOCKED_DATA_STATES,
                    anchor_algorithm="anchor",
                    baseline_data="original",
                    ledger_directory=policy_root / task / f"training-seed-{seed}",
                    policies=default_policies(random_seed=20260713 + seed),
                    epsilon_normalized=0.1,
                )
                replay_by_count: dict[int, dict[str, Any]] = {}
                for run in runs:
                    policy_metrics.append(run.metrics)
                    run_payloads.append(
                        {
                            "task_id": task,
                            "training_seed": seed,
                            "metrics": run.metrics.to_dict(),
                            "purchases": [item.to_dict() for item in run.purchases],
                            "oracle": run.oracle.to_dict(),
                        }
                    )
                    matched_count = run.metrics.cells_purchased
                    if run.metrics.cost_units_spent != float(matched_count):
                        raise TrackBRunnerError(
                            "fixed-unit Track-B quote no longer equals purchased-cell count"
                        )
                    if matched_count not in replay_by_count:
                        replay_by_count[matched_count] = deterministic_random_replay(
                            records,
                            n_replays=random_replays,
                            seed=20260713 + seed,
                            epsilon_normalized=0.1,
                            purchase_count=matched_count,
                        )
                    replay_payloads.append(
                        {
                            "task_id": task,
                            "training_seed": seed,
                            "matched_live_policy": run.metrics.policy_name,
                            "matched_live_run_id": run.metrics.run_id,
                            "matched_purchase_count": matched_count,
                            "matched_cost_units_spent": run.metrics.cost_units_spent,
                            "result": replay_by_count[matched_count],
                        }
                    )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "runner_version": RUNNER_VERSION,
            "role": "jsmb_track_b_post_closure_policy_benchmark",
            "matrix_seal_sha256": seal.seal_sha256,
            "track_a_closure_receipt_sha256": track_a_receipt.receipt_sha256,
            "policy_budget": {"max_cells": 16, "max_cost_units": 40.0},
            "cost_quote_rule": "one_predeclared_unit_per_cell",
            "cost_normalization": "degenerate_fixed_unit_low_fidelity_quotes",
            "efficiency_axis": "purchased_cells",
            "regret_area_metric": "regret_cell_area",
            "lattice_cells_per_task_seed": 40,
            "random_replay_binding_count": len(replay_payloads),
            "random_replay_matching": "one_binding_per_task_seed_live_policy_purchase_count",
            "policy_runs": run_payloads,
            "random_replays": replay_payloads,
            "u3_vs_seq_normalized_regret": aggregate_win_tie_loss(
                policy_metrics,
                challenger="U3",
                baseline="SEQ",
                metric="normalized_regret",
            ),
            "u3_vs_seq_regret_cell_area": aggregate_win_tie_loss(
                policy_metrics,
                challenger="U3",
                baseline="SEQ",
                metric="regret_cell_area",
            ),
        }
        result = payload | {"benchmark_sha256": stable_hash(payload)}
        _reject_private(result, "policy_benchmark")
        _atomic_write_once(
            self.root / "policy_benchmark.json",
            _canonical_file_bytes(result),
            drift_label="post-closure policy benchmark",
        )
        return result


__all__ = [
    "CELL_WALL_LIMIT_S",
    "CellExecutionFailure",
    "EXPECTED_PHYSICAL_CELLS",
    "LOCKED_DATA_STATES",
    "LOCKED_MODEL_STATES",
    "LOCKED_TASKS",
    "LOCKED_TRAINING_SEEDS",
    "MatrixSeal",
    "PhysicalCellIdentity",
    "TrackAClosureReceipt",
    "TrackAClosureRequiredError",
    "TrackBExecutionRequest",
    "TrackBExecutionResult",
    "TrackBMatrixNotSealedError",
    "TrackBPhysicalRunner",
    "TrackBPolicyMatrixError",
    "TrackBProviders",
    "TrackBPublicData",
    "TrackBResumeDriftError",
    "TrackBRunnerConfig",
    "TrackBRunnerError",
    "TrackBWorkerLockError",
    "default_physical_executor",
]
