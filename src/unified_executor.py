#!/usr/bin/env python3
"""Atomic judge/executor boundary for typed unified-lattice edges."""

from __future__ import annotations

import dataclasses
import errno
import fcntl
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Protocol

try:
    from .unified_state import (
        AlgorithmState,
        CellObservation,
        DataState,
        EdgeProposal,
        SharedMemoryStore,
        StateError,
        canonical_json,
        reject_sensitive_metadata,
        require_sha256,
        sha256_bytes,
        stable_hash,
    )
except ImportError:
    from unified_state import (
        AlgorithmState,
        CellObservation,
        DataState,
        EdgeProposal,
        SharedMemoryStore,
        StateError,
        canonical_json,
        reject_sensitive_metadata,
        require_sha256,
        sha256_bytes,
        stable_hash,
    )


class ExecutorError(RuntimeError):
    pass


class ExecutionBusy(ExecutorError):
    pass


class EvaluationFailed(ExecutorError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class ExecutionContext:
    task_id: str
    seed: int
    metric_name: str
    metric_direction: str
    source_train_sha256: str
    fold_sha256: str
    spec_sha256: str

    def validate(self) -> None:
        if not self.task_id or not self.metric_name:
            raise ExecutorError("execution task and metric are required")
        if self.seed < 0:
            raise ExecutorError("execution seed must be nonnegative")
        if self.metric_direction not in {"minimize", "maximize"}:
            raise ExecutorError("execution metric direction is invalid")
        for value, name in (
            (self.source_train_sha256, "source_train_sha256"),
            (self.fold_sha256, "fold_sha256"),
            (self.spec_sha256, "spec_sha256"),
        ):
            try:
                require_sha256(value, name)
            except StateError as exc:
                raise ExecutorError(str(exc)) from exc

    @property
    def identity_payload(self) -> dict[str, Any]:
        self.validate()
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class EvaluationPayload:
    metric_value: float
    oof_bytes: bytes
    costs: dict[str, float]
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        metric_value: float,
        oof_bytes: bytes,
        costs: Mapping[str, float],
        metadata: Mapping[str, Any] | None = None,
    ) -> "EvaluationPayload":
        return cls(
            metric_value=float(metric_value),
            oof_bytes=bytes(oof_bytes),
            costs={str(key): float(value) for key, value in costs.items()},
            metadata=dict(metadata or {}),
        )

    def validate(self) -> None:
        if not math.isfinite(self.metric_value):
            raise ExecutorError("evaluator returned a non-finite metric")
        if not self.oof_bytes:
            raise ExecutorError("evaluator returned an empty OOF artifact")
        required = {"process_cpu_s", "wall_s", "peak_rss_mb"}
        if required.difference(self.costs):
            raise ExecutorError(
                f"evaluator costs lack required fields: {sorted(required.difference(self.costs))}"
            )
        for name, value in self.costs.items():
            if not name or not math.isfinite(value) or value < 0.0:
                raise ExecutorError("evaluator costs must be named, finite, and nonnegative")
        reject_sensitive_metadata(self.metadata)
        canonical_json(self.metadata)


class CellEvaluator(Protocol):
    def __call__(
        self,
        algorithm: AlgorithmState,
        data: DataState,
        context: ExecutionContext,
    ) -> EvaluationPayload:
        ...


@dataclasses.dataclass(frozen=True)
class ExecutionResult:
    observation: CellObservation
    resumed: bool
    artifact_dir: Path


class _CellLock:
    def __init__(self, path: Path):
        self.path = path
        self.handle: Any | None = None

    def __enter__(self) -> "_CellLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            self.handle = None
            if exc.errno in {errno.EACCES, errno.EAGAIN}:
                raise ExecutionBusy("the exact cell identity is already being evaluated") from exc
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.handle is not None:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()


class UnifiedEdgeExecutor:
    """Executes a target cell once and registers its immutable judge result."""

    MANIFEST_SCHEMA = 1

    def __init__(self, store: SharedMemoryStore, *, artifact_root: Path | None = None):
        self.store = store
        self.artifact_root = artifact_root or (store.root / "executions")
        self.lock_root = store.root / "execution_locks"

    def _identity(
        self,
        algorithm: AlgorithmState,
        data: DataState,
        context: ExecutionContext,
    ) -> tuple[str, dict[str, Any]]:
        payload = {
            "task_id": context.task_id,
            "algorithm_id": algorithm.algorithm_id,
            "data_id": data.data_id,
            "seed": context.seed,
            "metric_name": context.metric_name,
            "metric_direction": context.metric_direction,
            "source_train_sha256": context.source_train_sha256,
            "fold_sha256": context.fold_sha256,
            "spec_sha256": context.spec_sha256,
        }
        return stable_hash(payload), payload

    def _verify_file_bound_state(self, value: AlgorithmState | DataState) -> None:
        capabilities = set(value.capabilities)
        if "file_hash_bound" not in capabilities:
            return
        path_value = value.artifact_path
        if not path_value:
            raise ExecutorError("file-hash-bound state has no artifact path")
        path = Path(path_value)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file() or sha256_file(path) != value.artifact_sha256:
            raise ExecutorError("file-hash-bound state artifact is missing or changed")

    def _matching_observations(
        self,
        algorithm_id: str,
        data_id: str,
        context: ExecutionContext,
    ) -> list[CellObservation]:
        snapshot = self.store.snapshot()["observation"]
        matches: list[CellObservation] = []
        for observation_id in snapshot:
            value = self.store.load("observation", observation_id)
            if (
                value.task_id == context.task_id
                and value.algorithm_id == algorithm_id
                and value.data_id == data_id
                and value.seed == context.seed
                and value.source_train_sha256 == context.source_train_sha256
                and value.fold_sha256 == context.fold_sha256
                and value.spec_sha256 == context.spec_sha256
            ):
                matches.append(value)
        return matches

    def _find_existing(
        self,
        algorithm_id: str,
        data_id: str,
        context: ExecutionContext,
        *,
        allow_retry_failed: bool,
    ) -> CellObservation | None:
        matches = self._matching_observations(algorithm_id, data_id, context)
        complete = [value for value in matches if value.status == "complete"]
        if len(complete) > 1:
            raise ExecutorError("multiple complete observations occupy one cell identity")
        if complete:
            return complete[0]
        failures = [value for value in matches if value.status != "complete"]
        if failures and not allow_retry_failed:
            raise EvaluationFailed(
                "a failed/censored observation already exists; explicit retry authorization is required"
            )
        return None

    def _artifact_dir(self, identity_sha256: str) -> Path:
        return self.artifact_root / identity_sha256

    def _manifest_bytes(
        self,
        *,
        identity: Mapping[str, Any],
        algorithm: AlgorithmState,
        data: DataState,
        payload: EvaluationPayload,
        oof_sha256: str,
    ) -> bytes:
        manifest = {
            "schema_version": self.MANIFEST_SCHEMA,
            "identity": dict(identity),
            "algorithm_artifact_sha256": algorithm.artifact_sha256,
            "data_artifact_sha256": data.artifact_sha256,
            "metric_value": payload.metric_value,
            "oof_sha256": oof_sha256,
            "costs": payload.costs,
            "metadata": payload.metadata,
        }
        reject_sensitive_metadata(manifest)
        return (canonical_json(manifest) + "\n").encode("utf-8")

    def _publish(
        self,
        *,
        destination: Path,
        oof_bytes: bytes,
        manifest_bytes: bytes,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            oof_path = destination / "oof.bin"
            result_path = destination / "result.json"
            if not destination.is_dir() or not oof_path.is_file() or not result_path.is_file():
                raise ExecutorError("published execution directory is incomplete")
            if oof_path.read_bytes() != oof_bytes or result_path.read_bytes() != manifest_bytes:
                raise ExecutorError("published execution artifacts conflict with this result")
            return
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
        )
        try:
            for name, content in (("oof.bin", oof_bytes), ("result.json", manifest_bytes)):
                path = temporary / name
                with path.open("wb") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def _recover_published(
        self,
        *,
        destination: Path,
        identity: Mapping[str, Any],
        algorithm: AlgorithmState,
        data: DataState,
    ) -> CellObservation | None:
        if not destination.exists():
            return None
        result_path = destination / "result.json"
        oof_path = destination / "oof.bin"
        if not result_path.is_file() or not oof_path.is_file():
            raise ExecutorError("published execution directory is incomplete")
        try:
            manifest = json.loads(result_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ExecutorError("published result manifest is invalid JSON") from exc
        expected_keys = {
            "schema_version",
            "identity",
            "algorithm_artifact_sha256",
            "data_artifact_sha256",
            "metric_value",
            "oof_sha256",
            "costs",
            "metadata",
        }
        if set(manifest) != expected_keys or manifest["schema_version"] != self.MANIFEST_SCHEMA:
            raise ExecutorError("published result manifest has an invalid schema")
        if (
            manifest["identity"] != dict(identity)
            or manifest["algorithm_artifact_sha256"] != algorithm.artifact_sha256
            or manifest["data_artifact_sha256"] != data.artifact_sha256
            or sha256_file(oof_path) != manifest["oof_sha256"]
        ):
            raise ExecutorError("published result manifest does not match the cell identity")
        canonical_manifest = (canonical_json(manifest) + "\n").encode("utf-8")
        if result_path.read_bytes() != canonical_manifest:
            raise ExecutorError("published result manifest is not canonical JSON")
        payload = EvaluationPayload.create(
            metric_value=manifest["metric_value"],
            oof_bytes=oof_path.read_bytes(),
            costs=manifest["costs"],
            metadata=manifest["metadata"],
        )
        payload.validate()
        observation = CellObservation.create(
            task_id=str(identity["task_id"]),
            algorithm_id=str(identity["algorithm_id"]),
            data_id=str(identity["data_id"]),
            seed=int(identity["seed"]),
            status="complete",
            metric_name=str(identity["metric_name"]),
            metric_direction=str(identity["metric_direction"]),
            metric_value=payload.metric_value,
            source_train_sha256=str(identity["source_train_sha256"]),
            fold_sha256=str(identity["fold_sha256"]),
            spec_sha256=str(identity["spec_sha256"]),
            oof_sha256=manifest["oof_sha256"],
            result_sha256=sha256_file(result_path),
            costs=payload.costs,
            metadata={
                "execution_artifact_identity": destination.name,
            },
        )
        observation.validate()
        return observation

    def execute_cell(
        self,
        *,
        algorithm_id: str,
        data_id: str,
        context: ExecutionContext,
        evaluator: CellEvaluator,
        allow_retry_failed: bool = False,
    ) -> ExecutionResult:
        context.validate()
        algorithm = self.store.load("algorithm", algorithm_id)
        data = self.store.load("data", data_id)
        if algorithm.task_id != context.task_id or data.task_id != context.task_id:
            raise ExecutorError("executor state belongs to a different task")
        self._verify_file_bound_state(algorithm)
        self._verify_file_bound_state(data)
        identity_sha, identity = self._identity(algorithm, data, context)
        destination = self._artifact_dir(identity_sha)
        existing = self._find_existing(
            algorithm_id,
            data_id,
            context,
            allow_retry_failed=allow_retry_failed,
        )
        if existing is not None:
            recovered = self._recover_published(
                destination=destination,
                identity=identity,
                algorithm=algorithm,
                data=data,
            )
            if recovered is None or recovered.observation_id != existing.observation_id:
                raise ExecutorError("registered observation and published artifacts disagree")
            return ExecutionResult(existing, True, destination)

        lock_path = self.lock_root / f"{identity_sha}.lock"
        with _CellLock(lock_path):
            existing = self._find_existing(
                algorithm_id,
                data_id,
                context,
                allow_retry_failed=allow_retry_failed,
            )
            if existing is not None:
                return ExecutionResult(existing, True, destination)
            published = self._recover_published(
                destination=destination,
                identity=identity,
                algorithm=algorithm,
                data=data,
            )
            if published is not None:
                self.store.register("observation", published, actor="judge")
                return ExecutionResult(published, True, destination)

            started_wall = time.monotonic()
            started_cpu = time.process_time()
            try:
                payload = evaluator(algorithm, data, context)
                if not isinstance(payload, EvaluationPayload):
                    raise ExecutorError("evaluator returned the wrong payload type")
                payload.validate()
            except Exception as exc:
                failure = CellObservation.create(
                    task_id=context.task_id,
                    algorithm_id=algorithm_id,
                    data_id=data_id,
                    seed=context.seed,
                    status="failed",
                    metric_name=context.metric_name,
                    metric_direction=context.metric_direction,
                    source_train_sha256=context.source_train_sha256,
                    fold_sha256=context.fold_sha256,
                    spec_sha256=context.spec_sha256,
                    failure_kind=type(exc).__name__,
                    costs={
                        "process_cpu_s": max(0.0, time.process_time() - started_cpu),
                        "wall_s": max(0.0, time.monotonic() - started_wall),
                    },
                    metadata={
                        "exception_sha256": stable_hash(
                            {"type": type(exc).__name__, "message": str(exc)}
                        ),
                    },
                )
                self.store.register("observation", failure, actor="judge")
                raise EvaluationFailed(
                    f"cell evaluator failed with {type(exc).__name__}; details were hash-redacted"
                ) from exc

            oof_sha = sha256_bytes(payload.oof_bytes)
            manifest_bytes = self._manifest_bytes(
                identity=identity,
                algorithm=algorithm,
                data=data,
                payload=payload,
                oof_sha256=oof_sha,
            )
            self._publish(
                destination=destination,
                oof_bytes=payload.oof_bytes,
                manifest_bytes=manifest_bytes,
            )
            observation = self._recover_published(
                destination=destination,
                identity=identity,
                algorithm=algorithm,
                data=data,
            )
            if observation is None:  # pragma: no cover - publish guarantees it
                raise ExecutorError("published result could not be recovered")
            self.store.register("observation", observation, actor="judge")
            return ExecutionResult(observation, False, destination)

    def execute_edge(
        self,
        *,
        edge_id: str,
        context: ExecutionContext,
        evaluator: CellEvaluator,
        allow_retry_failed: bool = False,
    ) -> ExecutionResult:
        edge: EdgeProposal = self.store.load("edge", edge_id)
        if edge.task_id != context.task_id:
            raise ExecutorError("edge and execution context belong to different tasks")
        return self.execute_cell(
            algorithm_id=edge.to_algorithm_id,
            data_id=edge.to_data_id,
            context=context,
            evaluator=evaluator,
            allow_retry_failed=allow_retry_failed,
        )
