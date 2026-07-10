#!/usr/bin/env python3
"""Versioned, content-addressed state and append-only memory for the unified lattice."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


SCHEMA_VERSION = 1
GENESIS_HASH = "0" * 64
HEX = set("0123456789abcdef")
ACTORS = {"aibuildai", "datamaster", "judge", "scheduler", "system"}
ALGORITHM_PRODUCERS = {"aibuildai", "classical", "imported"}
DATA_PRODUCERS = {"datamaster", "catalog", "baseline", "imported"}
DATA_STAGES = {"baseline", "inplace", "red", "black", "trusted_catalog"}
EDGE_TYPES = {"model", "data", "interaction"}
OBSERVATION_STATES = {"complete", "failed", "censored"}
SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "password",
    "private_key",
    "secret",
    "token",
}


class StateError(RuntimeError):
    pass


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise StateError("state contains a non-canonical JSON value") from exc


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def stable_hash(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def require_sha256(value: str | None, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or len(value) != 64 or set(value) - HEX:
        raise StateError(f"{name} must be a lowercase SHA-256")


def require_identifier(value: str | None, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value or len(value) > 200:
        raise StateError(f"{name} must be a nonempty bounded string")
    if any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-" for character in value):
        raise StateError(f"{name} contains unsafe characters")


def reject_sensitive_metadata(value: Any, path: str = "metadata") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key).casefold().replace("-", "_")
            sensitive = name in SENSITIVE_KEYS or name.endswith(
                ("_api_key", "_credential", "_password", "_secret", "_token")
            )
            if sensitive:
                raise StateError(f"sensitive field is forbidden in shared memory: {path}.{key}")
            reject_sensitive_metadata(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            reject_sensitive_metadata(item, f"{path}[{index}]")
    else:
        canonical_json(value)


def _content_id(prefix: str, payload: Mapping[str, Any]) -> str:
    return f"{prefix}_{stable_hash(payload)}"


def _frozen_metadata(value: Mapping[str, Any] | None) -> dict[str, Any]:
    result = dict(value or {})
    reject_sensitive_metadata(result)
    canonical_json(result)
    return result


@dataclasses.dataclass(frozen=True)
class AlgorithmState:
    schema_version: int
    algorithm_id: str
    task_id: str
    producer: str
    artifact_sha256: str
    artifact_path: str | None
    parent_algorithm_id: str | None
    operation: str
    capabilities: tuple[str, ...]
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        producer: str,
        artifact_sha256: str,
        operation: str,
        artifact_path: str | None = None,
        parent_algorithm_id: str | None = None,
        capabilities: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> "AlgorithmState":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "producer": producer,
            "artifact_sha256": artifact_sha256,
            "artifact_path": artifact_path,
            "parent_algorithm_id": parent_algorithm_id,
            "operation": operation,
            "capabilities": sorted(set(map(str, capabilities))),
            "metadata": _frozen_metadata(metadata),
        }
        return cls(
            algorithm_id=_content_id("alg", payload),
            **{**payload, "capabilities": tuple(payload["capabilities"])},
        )

    def validate(self) -> None:
        require_identifier(self.algorithm_id, "algorithm_id")
        require_identifier(self.task_id, "task_id")
        if self.schema_version != SCHEMA_VERSION:
            raise StateError("unsupported algorithm-state schema")
        if self.producer not in ALGORITHM_PRODUCERS:
            raise StateError("invalid algorithm-state producer")
        require_sha256(self.artifact_sha256, "artifact_sha256")
        require_identifier(self.parent_algorithm_id, "parent_algorithm_id", optional=True)
        if not self.operation:
            raise StateError("algorithm operation is required")
        reject_sensitive_metadata(self.metadata)
        expected = AlgorithmState.create(
            task_id=self.task_id,
            producer=self.producer,
            artifact_sha256=self.artifact_sha256,
            artifact_path=self.artifact_path,
            parent_algorithm_id=self.parent_algorithm_id,
            operation=self.operation,
            capabilities=self.capabilities,
            metadata=self.metadata,
        ).algorithm_id
        if self.algorithm_id != expected:
            raise StateError("algorithm-state content address is invalid")

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["capabilities"] = list(self.capabilities)
        return value


@dataclasses.dataclass(frozen=True)
class DatasetManifest:
    schema_version: int
    dataset_id: str
    task_id: str
    name: str
    source_kind: str
    source_uri: str
    version: str
    license_id: str
    content_sha256: str
    schema_sha256: str
    provenance_sha256: str
    external: bool
    approved: bool
    approval_sha256: str | None
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        name: str,
        source_kind: str,
        source_uri: str,
        version: str,
        license_id: str,
        content_sha256: str,
        schema_sha256: str,
        provenance_sha256: str,
        external: bool,
        approved: bool,
        approval_sha256: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "DatasetManifest":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "name": name,
            "source_kind": source_kind,
            "source_uri": source_uri,
            "version": version,
            "license_id": license_id,
            "content_sha256": content_sha256,
            "schema_sha256": schema_sha256,
            "provenance_sha256": provenance_sha256,
            "external": bool(external),
            "approved": bool(approved),
            "approval_sha256": approval_sha256,
            "metadata": _frozen_metadata(metadata),
        }
        return cls(dataset_id=_content_id("dataset", payload), **payload)

    def validate(self) -> None:
        require_identifier(self.dataset_id, "dataset_id")
        require_identifier(self.task_id, "task_id")
        if self.schema_version != SCHEMA_VERSION:
            raise StateError("unsupported dataset-manifest schema")
        for name, value in {
            "name": self.name,
            "source_kind": self.source_kind,
            "source_uri": self.source_uri,
            "version": self.version,
            "license_id": self.license_id,
        }.items():
            if not isinstance(value, str) or not value.strip():
                raise StateError(f"dataset {name} is required")
        require_sha256(self.content_sha256, "content_sha256")
        require_sha256(self.schema_sha256, "schema_sha256")
        require_sha256(self.provenance_sha256, "provenance_sha256")
        require_sha256(self.approval_sha256, "approval_sha256", optional=True)
        if self.external and self.approved and self.approval_sha256 is None:
            raise StateError("approved external dataset requires an approval hash")
        if not self.external and not self.approved:
            raise StateError("canonical/in-place dataset manifests must be approved")
        reject_sensitive_metadata(self.metadata)
        expected = DatasetManifest.create(
            task_id=self.task_id,
            name=self.name,
            source_kind=self.source_kind,
            source_uri=self.source_uri,
            version=self.version,
            license_id=self.license_id,
            content_sha256=self.content_sha256,
            schema_sha256=self.schema_sha256,
            provenance_sha256=self.provenance_sha256,
            external=self.external,
            approved=self.approved,
            approval_sha256=self.approval_sha256,
            metadata=self.metadata,
        ).dataset_id
        if self.dataset_id != expected:
            raise StateError("dataset-manifest content address is invalid")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class DataState:
    schema_version: int
    data_id: str
    task_id: str
    producer: str
    stage: str
    artifact_sha256: str
    artifact_path: str | None
    parent_data_id: str | None
    operation: str
    dataset_ids: tuple[str, ...]
    external: bool
    capabilities: tuple[str, ...]
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        producer: str,
        stage: str,
        artifact_sha256: str,
        operation: str,
        artifact_path: str | None = None,
        parent_data_id: str | None = None,
        dataset_ids: Iterable[str] = (),
        external: bool = False,
        capabilities: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> "DataState":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "producer": producer,
            "stage": stage,
            "artifact_sha256": artifact_sha256,
            "artifact_path": artifact_path,
            "parent_data_id": parent_data_id,
            "operation": operation,
            "dataset_ids": sorted(set(map(str, dataset_ids))),
            "external": bool(external),
            "capabilities": sorted(set(map(str, capabilities))),
            "metadata": _frozen_metadata(metadata),
        }
        return cls(
            data_id=_content_id("data", payload),
            **{
                **payload,
                "dataset_ids": tuple(payload["dataset_ids"]),
                "capabilities": tuple(payload["capabilities"]),
            },
        )

    def validate(self) -> None:
        require_identifier(self.data_id, "data_id")
        require_identifier(self.task_id, "task_id")
        if self.schema_version != SCHEMA_VERSION:
            raise StateError("unsupported data-state schema")
        if self.producer not in DATA_PRODUCERS:
            raise StateError("invalid data-state producer")
        if self.stage not in DATA_STAGES:
            raise StateError("invalid data-state stage")
        require_sha256(self.artifact_sha256, "artifact_sha256")
        require_identifier(self.parent_data_id, "parent_data_id", optional=True)
        if not self.operation:
            raise StateError("data operation is required")
        for dataset_id in self.dataset_ids:
            require_identifier(dataset_id, "dataset_id")
        if self.external and not self.dataset_ids:
            raise StateError("external data state must reference a dataset manifest")
        reject_sensitive_metadata(self.metadata)
        expected = DataState.create(
            task_id=self.task_id,
            producer=self.producer,
            stage=self.stage,
            artifact_sha256=self.artifact_sha256,
            artifact_path=self.artifact_path,
            parent_data_id=self.parent_data_id,
            operation=self.operation,
            dataset_ids=self.dataset_ids,
            external=self.external,
            capabilities=self.capabilities,
            metadata=self.metadata,
        ).data_id
        if self.data_id != expected:
            raise StateError("data-state content address is invalid")

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["dataset_ids"] = list(self.dataset_ids)
        value["capabilities"] = list(self.capabilities)
        return value


@dataclasses.dataclass(frozen=True)
class EdgeProposal:
    schema_version: int
    edge_id: str
    task_id: str
    edge_type: str
    from_algorithm_id: str | None
    from_data_id: str | None
    to_algorithm_id: str
    to_data_id: str
    proposed_by: str
    expected_gain: float
    expected_cost_s: float
    rationale: str
    prior_sha256: str | None
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        edge_type: str,
        to_algorithm_id: str,
        to_data_id: str,
        proposed_by: str,
        expected_gain: float,
        expected_cost_s: float,
        rationale: str,
        from_algorithm_id: str | None = None,
        from_data_id: str | None = None,
        prior_sha256: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "EdgeProposal":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "edge_type": edge_type,
            "from_algorithm_id": from_algorithm_id,
            "from_data_id": from_data_id,
            "to_algorithm_id": to_algorithm_id,
            "to_data_id": to_data_id,
            "proposed_by": proposed_by,
            "expected_gain": float(expected_gain),
            "expected_cost_s": float(expected_cost_s),
            "rationale": rationale,
            "prior_sha256": prior_sha256,
            "metadata": _frozen_metadata(metadata),
        }
        return cls(edge_id=_content_id("edge", payload), **payload)

    def validate(self) -> None:
        require_identifier(self.edge_id, "edge_id")
        require_identifier(self.task_id, "task_id")
        if self.schema_version != SCHEMA_VERSION or self.edge_type not in EDGE_TYPES:
            raise StateError("unsupported edge proposal")
        for name, value in {
            "to_algorithm_id": self.to_algorithm_id,
            "to_data_id": self.to_data_id,
            "proposed_by": self.proposed_by,
        }.items():
            require_identifier(value, name)
        require_identifier(self.from_algorithm_id, "from_algorithm_id", optional=True)
        require_identifier(self.from_data_id, "from_data_id", optional=True)
        require_sha256(self.prior_sha256, "prior_sha256", optional=True)
        if not math.isfinite(self.expected_gain):
            raise StateError("edge expected gain must be finite")
        if not math.isfinite(self.expected_cost_s) or self.expected_cost_s < 0:
            raise StateError("edge expected cost must be finite and nonnegative")
        if not self.rationale.strip():
            raise StateError("edge rationale is required")
        if self.edge_type == "model":
            if self.from_algorithm_id is None or self.from_data_id is None:
                raise StateError("model edge requires a complete source cell")
            if self.to_algorithm_id == self.from_algorithm_id:
                raise StateError("model edge must change the algorithm state")
            if self.to_data_id != self.from_data_id:
                raise StateError("model edge may not change the data state")
        elif self.edge_type == "data":
            if self.from_algorithm_id is None or self.from_data_id is None:
                raise StateError("data edge requires a complete source cell")
            if self.to_algorithm_id != self.from_algorithm_id:
                raise StateError("data edge may not change the algorithm state")
            if self.to_data_id == self.from_data_id:
                raise StateError("data edge must change the data state")
        reject_sensitive_metadata(self.metadata)
        expected = EdgeProposal.create(
            task_id=self.task_id,
            edge_type=self.edge_type,
            from_algorithm_id=self.from_algorithm_id,
            from_data_id=self.from_data_id,
            to_algorithm_id=self.to_algorithm_id,
            to_data_id=self.to_data_id,
            proposed_by=self.proposed_by,
            expected_gain=self.expected_gain,
            expected_cost_s=self.expected_cost_s,
            rationale=self.rationale,
            prior_sha256=self.prior_sha256,
            metadata=self.metadata,
        ).edge_id
        if self.edge_id != expected:
            raise StateError("edge content address is invalid")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CellObservation:
    schema_version: int
    observation_id: str
    task_id: str
    algorithm_id: str
    data_id: str
    seed: int
    status: str
    metric_name: str
    metric_direction: str
    metric_value: float | None
    source_train_sha256: str
    fold_sha256: str
    spec_sha256: str
    oof_sha256: str | None
    result_sha256: str | None
    costs: dict[str, float]
    failure_kind: str | None
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        algorithm_id: str,
        data_id: str,
        seed: int,
        status: str,
        metric_name: str,
        metric_direction: str,
        source_train_sha256: str,
        fold_sha256: str,
        spec_sha256: str,
        metric_value: float | None = None,
        oof_sha256: str | None = None,
        result_sha256: str | None = None,
        costs: Mapping[str, float] | None = None,
        failure_kind: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "CellObservation":
        normalized_costs = {str(key): float(value) for key, value in (costs or {}).items()}
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "algorithm_id": algorithm_id,
            "data_id": data_id,
            "seed": int(seed),
            "status": status,
            "metric_name": metric_name,
            "metric_direction": metric_direction,
            "metric_value": None if metric_value is None else float(metric_value),
            "source_train_sha256": source_train_sha256,
            "fold_sha256": fold_sha256,
            "spec_sha256": spec_sha256,
            "oof_sha256": oof_sha256,
            "result_sha256": result_sha256,
            "costs": normalized_costs,
            "failure_kind": failure_kind,
            "metadata": _frozen_metadata(metadata),
        }
        return cls(observation_id=_content_id("obs", payload), **payload)

    def validate(self) -> None:
        require_identifier(self.observation_id, "observation_id")
        require_identifier(self.task_id, "task_id")
        require_identifier(self.algorithm_id, "algorithm_id")
        require_identifier(self.data_id, "data_id")
        if self.schema_version != SCHEMA_VERSION or self.status not in OBSERVATION_STATES:
            raise StateError("unsupported cell observation")
        if self.seed < 0:
            raise StateError("observation seed must be nonnegative")
        if self.metric_direction not in {"minimize", "maximize"} or not self.metric_name:
            raise StateError("observation metric is invalid")
        require_sha256(self.source_train_sha256, "source_train_sha256")
        require_sha256(self.fold_sha256, "fold_sha256")
        require_sha256(self.spec_sha256, "spec_sha256")
        require_sha256(self.oof_sha256, "oof_sha256", optional=True)
        require_sha256(self.result_sha256, "result_sha256", optional=True)
        if self.status == "complete":
            if self.metric_value is None or not math.isfinite(self.metric_value):
                raise StateError("complete observation requires a finite metric")
            if self.oof_sha256 is None or self.result_sha256 is None:
                raise StateError("complete observation requires OOF and result hashes")
            if self.failure_kind is not None:
                raise StateError("complete observation cannot have a failure kind")
        elif not self.failure_kind:
            raise StateError("failed/censored observation requires a failure kind")
        for name, value in self.costs.items():
            if not name or not math.isfinite(value) or value < 0:
                raise StateError("observation costs must be named, finite, and nonnegative")
        reject_sensitive_metadata(self.metadata)
        expected = CellObservation.create(
            task_id=self.task_id,
            algorithm_id=self.algorithm_id,
            data_id=self.data_id,
            seed=self.seed,
            status=self.status,
            metric_name=self.metric_name,
            metric_direction=self.metric_direction,
            metric_value=self.metric_value,
            source_train_sha256=self.source_train_sha256,
            fold_sha256=self.fold_sha256,
            spec_sha256=self.spec_sha256,
            oof_sha256=self.oof_sha256,
            result_sha256=self.result_sha256,
            costs=self.costs,
            failure_kind=self.failure_kind,
            metadata=self.metadata,
        ).observation_id
        if self.observation_id != expected:
            raise StateError("observation content address is invalid")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


OBJECT_TYPES = {
    "algorithm": (AlgorithmState, "algorithm_id"),
    "dataset": (DatasetManifest, "dataset_id"),
    "data": (DataState, "data_id"),
    "edge": (EdgeProposal, "edge_id"),
    "observation": (CellObservation, "observation_id"),
}


@contextlib.contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class SharedMemoryStore:
    """Immutable objects plus a hash-chained append-only registration log."""

    def __init__(self, root: Path):
        self.root = root
        self.objects = root / "objects"
        self.events_path = root / "events.jsonl"
        self.lock_path = root / ".lock"
        self.schema_path = root / "schema.json"
        root.mkdir(parents=True, exist_ok=True)
        schema = {
            "schema_version": SCHEMA_VERSION,
            "object_types": sorted(OBJECT_TYPES),
            "event_chain": "sha256-canonical-json-v1",
        }
        encoded = (json.dumps(schema, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if self.schema_path.exists():
            if self.schema_path.read_bytes() != encoded:
                raise StateError("shared-memory schema file is incompatible")
        else:
            _atomic_write(self.schema_path, encoded)

    def _object_path(self, kind: str, object_id: str) -> Path:
        if kind not in OBJECT_TYPES:
            raise StateError(f"unknown object kind: {kind}")
        require_identifier(object_id, "object_id")
        return self.objects / kind / f"{object_id}.json"

    def _read_events_unlocked(self) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []
        events = []
        for number, line in enumerate(self.events_path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise StateError(f"corrupt event JSON on line {number}") from exc
            events.append(value)
        self._verify_event_chain(events)
        return events

    @staticmethod
    def _verify_event_chain(events: list[dict[str, Any]]) -> None:
        previous = GENESIS_HASH
        for index, event in enumerate(events):
            expected_keys = {
                "schema_version",
                "sequence",
                "previous_event_sha256",
                "event_type",
                "object_kind",
                "object_id",
                "object_sha256",
                "actor",
                "recorded_at_ns",
                "event_sha256",
            }
            if set(event) != expected_keys:
                raise StateError(f"event {index} has an invalid schema")
            if event["schema_version"] != SCHEMA_VERSION or event["sequence"] != index:
                raise StateError(f"event {index} has invalid sequence/schema")
            if event["previous_event_sha256"] != previous:
                raise StateError(f"event {index} breaks the hash chain")
            supplied = event["event_sha256"]
            payload = dict(event)
            payload.pop("event_sha256")
            computed = stable_hash(payload)
            if supplied != computed:
                raise StateError(f"event {index} hash mismatch")
            previous = supplied

    def _validate_references(
        self, kind: str, value: Any, registered: set[tuple[str, str]]
    ) -> None:
        def need(reference_kind: str, object_id: str | None, label: str) -> Any | None:
            if object_id is None:
                return None
            if (reference_kind, object_id) not in registered:
                raise StateError(f"{label} is not registered: {object_id}")
            referenced = self.load(reference_kind, object_id)
            if referenced.task_id != value.task_id:
                raise StateError(
                    f"{label} belongs to task {referenced.task_id}, not {value.task_id}"
                )
            return referenced

        if kind == "algorithm":
            need("algorithm", value.parent_algorithm_id, "parent algorithm")
        elif kind == "data":
            need("data", value.parent_data_id, "parent data state")
            for dataset_id in value.dataset_ids:
                dataset = need("dataset", dataset_id, "dataset manifest")
                assert dataset is not None
                if value.external and not dataset.approved:
                    raise StateError("external data state references an unapproved dataset")
        elif kind == "edge":
            need("algorithm", value.to_algorithm_id, "target algorithm")
            need("data", value.to_data_id, "target data state")
            need("algorithm", value.from_algorithm_id, "source algorithm")
            need("data", value.from_data_id, "source data state")
        elif kind == "observation":
            need("algorithm", value.algorithm_id, "observation algorithm")
            need("data", value.data_id, "observation data state")

    def _validate_observation_uniqueness(
        self, value: CellObservation, events: list[dict[str, Any]]
    ) -> None:
        if value.status != "complete":
            return
        identity = (
            value.task_id,
            value.algorithm_id,
            value.data_id,
            value.seed,
            value.source_train_sha256,
            value.fold_sha256,
            value.spec_sha256,
        )
        for event in events:
            if event["object_kind"] != "observation":
                continue
            previous = self.load("observation", event["object_id"])
            previous_identity = (
                previous.task_id,
                previous.algorithm_id,
                previous.data_id,
                previous.seed,
                previous.source_train_sha256,
                previous.fold_sha256,
                previous.spec_sha256,
            )
            if (
                previous.status == "complete"
                and previous_identity == identity
                and previous.observation_id != value.observation_id
            ):
                raise StateError(
                    "conflicting complete observation already exists for this cell identity"
                )

    def register(self, kind: str, value: Any, *, actor: str) -> str:
        if kind not in OBJECT_TYPES:
            raise StateError(f"unknown object kind: {kind}")
        expected_type, id_field = OBJECT_TYPES[kind]
        if not isinstance(value, expected_type):
            raise StateError(f"{kind} object has the wrong Python type")
        if actor not in ACTORS:
            raise StateError("invalid memory actor")
        value.validate()
        payload = value.to_dict()
        object_id = str(payload[id_field])
        encoded = (canonical_json(payload) + "\n").encode("utf-8")
        object_sha = sha256_bytes(encoded)
        path = self._object_path(kind, object_id)
        with _exclusive_lock(self.lock_path):
            events = self._read_events_unlocked()
            registered = {(item["object_kind"], item["object_id"]) for item in events}
            self._validate_references(kind, value, registered)
            if kind == "observation":
                self._validate_observation_uniqueness(value, events)
            matching = [
                item
                for item in events
                if item["object_kind"] == kind and item["object_id"] == object_id
            ]
            if matching:
                if len(matching) != 1 or matching[0]["object_sha256"] != object_sha:
                    raise StateError("object registration history is inconsistent")
                if not path.exists() or path.read_bytes() != encoded:
                    raise StateError("registered object bytes are missing or changed")
                return object_id
            if path.exists() and path.read_bytes() != encoded:
                raise StateError("immutable object path contains different bytes")
            if not path.exists():
                _atomic_write(path, encoded)
            previous = events[-1]["event_sha256"] if events else GENESIS_HASH
            event = {
                "schema_version": SCHEMA_VERSION,
                "sequence": len(events),
                "previous_event_sha256": previous,
                "event_type": "register",
                "object_kind": kind,
                "object_id": object_id,
                "object_sha256": object_sha,
                "actor": actor,
                "recorded_at_ns": time.time_ns(),
            }
            event["event_sha256"] = stable_hash(event)
            line = (canonical_json(event) + "\n").encode("utf-8")
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(
                self.events_path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o644,
            )
            try:
                offset = 0
                while offset < len(line):
                    written = os.write(descriptor, line[offset:])
                    if written <= 0:
                        raise StateError("failed to append shared-memory event")
                    offset += written
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return object_id

    def load(self, kind: str, object_id: str) -> Any:
        expected_type, _id_field = OBJECT_TYPES[kind]
        path = self._object_path(kind, object_id)
        if not path.exists():
            raise StateError(f"missing {kind} object: {object_id}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if expected_type is AlgorithmState:
                payload["capabilities"] = tuple(payload["capabilities"])
            elif expected_type is DataState:
                payload["dataset_ids"] = tuple(payload["dataset_ids"])
                payload["capabilities"] = tuple(payload["capabilities"])
            value = expected_type(**payload)
            value.validate()
            return value
        except (TypeError, KeyError, json.JSONDecodeError) as exc:
            raise StateError(f"invalid stored {kind} object: {object_id}") from exc

    def _snapshot_unlocked(
        self, events: list[dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        result = {kind: {} for kind in OBJECT_TYPES}
        seen: set[tuple[str, str]] = set()
        for event in events:
            key = (event["object_kind"], event["object_id"])
            if key in seen:
                raise StateError("duplicate object registration in event log")
            seen.add(key)
            path = self._object_path(*key)
            if not path.exists() or sha256_bytes(path.read_bytes()) != event["object_sha256"]:
                raise StateError(f"object bytes do not match event: {key}")
            value = self.load(*key)
            result[key[0]][key[1]] = value.to_dict()
        return result

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with _exclusive_lock(self.lock_path):
            events = self._read_events_unlocked()
            return self._snapshot_unlocked(events)

    def audit(self) -> dict[str, Any]:
        with _exclusive_lock(self.lock_path):
            events = self._read_events_unlocked()
            snapshot = self._snapshot_unlocked(events)
            registered_paths = {
                self._object_path(event["object_kind"], event["object_id"]).resolve()
                for event in events
            }
            all_paths = {
                path.resolve()
                for kind in OBJECT_TYPES
                for path in (self.objects / kind).glob("*.json")
            }
            return {
                "schema_version": SCHEMA_VERSION,
                "event_count": len(events),
                "last_event_sha256": events[-1]["event_sha256"] if events else GENESIS_HASH,
                "object_counts": {kind: len(values) for kind, values in snapshot.items()},
                "orphan_object_count": len(all_paths - registered_paths),
            }
