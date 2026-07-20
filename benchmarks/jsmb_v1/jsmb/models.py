"""Frozen, content-addressed public records for the JSMB-8 evidence chain."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, ClassVar, Mapping

from .common import (
    SCHEMA_VERSION,
    JSMBError,
    content_id,
    freeze,
    reject_sensitive,
    require_git_commit,
    require_identifier,
    require_nonnegative_mapping,
    require_sha256,
    require_text,
    require_utc,
    to_primitive,
)


AGENT_SEEDS = (0, 1, 2)


class _ContentAddressed:
    ID_FIELD: ClassVar[str]
    ID_PREFIX: ClassVar[str]
    RECORD_TYPE: ClassVar[str]

    @property
    def record_id(self) -> str:
        return str(getattr(self, self.ID_FIELD))

    def _payload(self) -> dict[str, Any]:
        return {
            field.name: to_primitive(getattr(self, field.name))
            for field in dataclasses.fields(self)
            if field.name != self.ID_FIELD
        }

    def to_dict(self) -> dict[str, Any]:
        return {self.ID_FIELD: self.record_id, **self._payload()}

    def _validate_address(self) -> None:
        if getattr(self, "schema_version", None) != SCHEMA_VERSION:
            raise JSMBError(f"unsupported {self.RECORD_TYPE} schema version")
        require_identifier(self.record_id, self.ID_FIELD)
        expected = content_id(self.ID_PREFIX, self._payload())
        if self.record_id != expected:
            raise JSMBError(f"{self.ID_FIELD} does not match canonical content")
        reject_sensitive(self._payload(), self.RECORD_TYPE)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]):
        if not isinstance(value, Mapping):
            raise JSMBError(f"{cls.RECORD_TYPE} must be a mapping")
        allowed = {field.name for field in dataclasses.fields(cls)}
        unknown = set(value) - allowed
        missing = allowed - set(value)
        if unknown:
            raise JSMBError(f"unknown {cls.RECORD_TYPE} fields: {sorted(unknown)}")
        if missing:
            raise JSMBError(f"missing {cls.RECORD_TYPE} fields: {sorted(missing)}")
        if value.get("schema_version") != SCHEMA_VERSION:
            raise JSMBError(f"unsupported {cls.RECORD_TYPE} schema version")
        supplied_id = value.get(cls.ID_FIELD)
        params = {key: item for key, item in value.items() if key not in {cls.ID_FIELD, "schema_version"}}
        created = cls.create(**params)
        if supplied_id is not None and supplied_id != created.record_id:
            raise JSMBError(f"{cls.ID_FIELD} does not match canonical content")
        return created


def _construct(cls, payload: dict[str, Any]):
    frozen = {key: freeze(item) for key, item in payload.items()}
    identifier = content_id(cls.ID_PREFIX, frozen)
    result = cls(**{cls.ID_FIELD: identifier, **frozen})
    result.validate()
    return result


@dataclasses.dataclass(frozen=True)
class TaskSpec(_ContentAddressed):
    ID_FIELD: ClassVar[str] = "spec_id"
    ID_PREFIX: ClassVar[str] = "task"
    RECORD_TYPE: ClassVar[str] = "task_spec"

    spec_id: str
    schema_version: int
    task_id: str
    competition: str
    modality: str
    metric_name: str
    metric_direction: str
    submission_schema: Mapping[str, Any]
    public_split_sha256: str
    rules_sha256: str
    resource_budget: Mapping[str, Any]
    grader_commit: str
    development_overlap: bool

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        competition: str,
        modality: str,
        metric_name: str,
        metric_direction: str,
        submission_schema: Mapping[str, Any],
        public_split_sha256: str,
        rules_sha256: str,
        resource_budget: Mapping[str, Any],
        grader_commit: str,
        development_overlap: bool = False,
    ) -> "TaskSpec":
        return _construct(
            cls,
            {
                "schema_version": SCHEMA_VERSION,
                "task_id": task_id,
                "competition": competition,
                "modality": modality,
                "metric_name": metric_name,
                "metric_direction": metric_direction,
                "submission_schema": dict(submission_schema),
                "public_split_sha256": public_split_sha256,
                "rules_sha256": rules_sha256,
                "resource_budget": dict(resource_budget),
                "grader_commit": grader_commit,
                "development_overlap": bool(development_overlap),
            },
        )

    def validate(self) -> None:
        require_identifier(self.task_id, "task_id")
        require_identifier(self.competition, "competition")
        if self.modality not in {"text", "tabular", "image_classification", "image_to_image", "seq2seq"}:
            raise JSMBError("unsupported task modality")
        require_identifier(self.metric_name, "metric_name")
        if self.metric_direction not in {"maximize", "minimize"}:
            raise JSMBError("metric_direction must be maximize or minimize")
        if not self.submission_schema:
            raise JSMBError("submission_schema must not be empty")
        require_sha256(self.public_split_sha256, "public_split_sha256")
        require_sha256(self.rules_sha256, "rules_sha256")
        require_git_commit(self.grader_commit, "grader_commit")
        require_nonnegative_mapping(
            self.resource_budget,
            "resource_budget",
            ("wall_seconds", "cpu_threads", "memory_gb"),
        )
        self._validate_address()


@dataclasses.dataclass(frozen=True)
class AlgorithmManifest(_ContentAddressed):
    ID_FIELD: ClassVar[str] = "algorithm_id"
    ID_PREFIX: ClassVar[str] = "alg"
    RECORD_TYPE: ClassVar[str] = "algorithm_manifest"

    algorithm_id: str
    schema_version: int
    task_id: str
    producer_identity: str
    agent_seed: int
    plan_sha256: str
    compiler_grammar_sha256: str
    code_sha256: str
    config_sha256: str
    tuning_history_sha256: str
    oof_predictions_sha256: str
    inference_entrypoint: str
    submission_entrypoint: str
    checkpoint_sha256: str | None
    capabilities: tuple[str, ...]

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        producer_identity: str,
        agent_seed: int,
        plan_sha256: str,
        compiler_grammar_sha256: str,
        code_sha256: str,
        config_sha256: str,
        tuning_history_sha256: str,
        oof_predictions_sha256: str,
        inference_entrypoint: str,
        submission_entrypoint: str,
        checkpoint_sha256: str | None = None,
        capabilities: tuple[str, ...] | list[str] = (),
    ) -> "AlgorithmManifest":
        return _construct(
            cls,
            {
                "schema_version": SCHEMA_VERSION,
                "task_id": task_id,
                "producer_identity": producer_identity,
                "agent_seed": agent_seed,
                "plan_sha256": plan_sha256,
                "compiler_grammar_sha256": compiler_grammar_sha256,
                "code_sha256": code_sha256,
                "config_sha256": config_sha256,
                "tuning_history_sha256": tuning_history_sha256,
                "oof_predictions_sha256": oof_predictions_sha256,
                "inference_entrypoint": inference_entrypoint,
                "submission_entrypoint": submission_entrypoint,
                "checkpoint_sha256": checkpoint_sha256,
                "capabilities": sorted(set(map(str, capabilities))),
            },
        )

    def validate(self) -> None:
        require_identifier(self.task_id, "task_id")
        if self.producer_identity not in {"released_initial", "a_open", "official_aibuildai", "imported"}:
            raise JSMBError("invalid algorithm producer identity")
        if isinstance(self.agent_seed, bool) or not isinstance(self.agent_seed, int) or self.agent_seed not in AGENT_SEEDS:
            raise JSMBError("agent_seed must be one of the frozen seeds 0, 1, or 2")
        for name in (
            "plan_sha256",
            "compiler_grammar_sha256",
            "code_sha256",
            "config_sha256",
            "tuning_history_sha256",
            "oof_predictions_sha256",
        ):
            require_sha256(getattr(self, name), name)
        require_sha256(self.checkpoint_sha256, "checkpoint_sha256", optional=True)
        require_text(self.inference_entrypoint, "inference_entrypoint", limit=500)
        require_text(self.submission_entrypoint, "submission_entrypoint", limit=500)
        for capability in self.capabilities:
            require_identifier(capability, "capability")
        self._validate_address()


@dataclasses.dataclass(frozen=True)
class DataStateManifest(_ContentAddressed):
    ID_FIELD: ClassVar[str] = "data_state_id"
    ID_PREFIX: ClassVar[str] = "data"
    RECORD_TYPE: ClassVar[str] = "data_state_manifest"

    data_state_id: str
    schema_version: int
    task_id: str
    producer_identity: str
    agent_seed: int
    algorithm_code_sha256: str
    loader_sha256: str
    data_artifact_sha256: str
    node_ids: tuple[str, ...]
    node_stages: tuple[str, ...]
    ancestry: tuple[str, ...]
    accepted_source_ids: tuple[str, ...]
    rejected_source_ids: tuple[str, ...]
    source_licenses: Mapping[str, Any]
    provenance_sha256: str
    overlap_audit_sha256: str
    overlap_audit_passed: bool
    abstained: bool
    abstention_reason: str | None

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        producer_identity: str,
        agent_seed: int,
        algorithm_code_sha256: str,
        loader_sha256: str,
        data_artifact_sha256: str,
        node_ids: tuple[str, ...] | list[str],
        node_stages: tuple[str, ...] | list[str],
        ancestry: tuple[str, ...] | list[str],
        accepted_source_ids: tuple[str, ...] | list[str],
        rejected_source_ids: tuple[str, ...] | list[str],
        source_licenses: Mapping[str, str],
        provenance_sha256: str,
        overlap_audit_sha256: str,
        overlap_audit_passed: bool,
        abstained: bool = False,
        abstention_reason: str | None = None,
    ) -> "DataStateManifest":
        return _construct(
            cls,
            {
                "schema_version": SCHEMA_VERSION,
                "task_id": task_id,
                "producer_identity": producer_identity,
                "agent_seed": agent_seed,
                "algorithm_code_sha256": algorithm_code_sha256,
                "loader_sha256": loader_sha256,
                "data_artifact_sha256": data_artifact_sha256,
                "node_ids": tuple(node_ids),
                "node_stages": tuple(node_stages),
                "ancestry": tuple(ancestry),
                "accepted_source_ids": sorted(set(accepted_source_ids)),
                "rejected_source_ids": sorted(set(rejected_source_ids)),
                "source_licenses": dict(source_licenses),
                "provenance_sha256": provenance_sha256,
                "overlap_audit_sha256": overlap_audit_sha256,
                "overlap_audit_passed": bool(overlap_audit_passed),
                "abstained": bool(abstained),
                "abstention_reason": abstention_reason,
            },
        )

    def validate(self) -> None:
        require_identifier(self.task_id, "task_id")
        if self.producer_identity not in {"released_datamaster", "datamaster_compatible", "baseline"}:
            raise JSMBError("invalid data-state producer identity")
        if isinstance(self.agent_seed, bool) or not isinstance(self.agent_seed, int) or self.agent_seed not in AGENT_SEEDS:
            raise JSMBError("agent_seed must be one of the frozen seeds 0, 1, or 2")
        for name in (
            "algorithm_code_sha256",
            "loader_sha256",
            "data_artifact_sha256",
            "provenance_sha256",
            "overlap_audit_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if len(self.node_ids) != len(self.node_stages):
            raise JSMBError("node_ids and node_stages must have equal length")
        if len(set(self.node_ids)) != len(self.node_ids):
            raise JSMBError("DataMaster node IDs must be unique")
        for node_id in self.node_ids:
            require_identifier(node_id, "node_id")
        for ancestor_id in self.ancestry:
            require_identifier(ancestor_id, "ancestry node ID")
        if set(self.ancestry) - set(self.node_ids):
            raise JSMBError("ancestry may reference only recorded DataMaster nodes")
        for stage in self.node_stages:
            if stage not in {"initial", "red", "black", "terminal"}:
                raise JSMBError("invalid DataMaster node stage")
        if not self.abstained and self.producer_identity != "baseline":
            if self.node_stages.count("initial") < 1 or self.node_stages.count("red") < 2 or self.node_stages.count("black") < 2:
                raise JSMBError("non-abstaining released tree requires initial + two red + two black nodes")
            if not self.node_stages or self.node_stages[0] != "initial":
                raise JSMBError("released tree must begin with an initial node")
        else:
            if self.abstained:
                require_text(self.abstention_reason, "abstention_reason")
        if self.abstained and self.accepted_source_ids:
            raise JSMBError("an abstaining data state cannot accept a source")
        if self.accepted_source_ids and not self.overlap_audit_passed:
            raise JSMBError("accepted sources require a passing overlap audit")
        if set(self.accepted_source_ids) & set(self.rejected_source_ids):
            raise JSMBError("a source cannot be both accepted and rejected")
        for source_id in (*self.accepted_source_ids, *self.rejected_source_ids):
            require_identifier(source_id, "source_id")
        if set(self.source_licenses) != set(self.accepted_source_ids):
            raise JSMBError("every accepted source must have exactly one licence record")
        for license_id in self.source_licenses.values():
            require_text(str(license_id), "source licence", limit=200)
        self._validate_address()


@dataclasses.dataclass(frozen=True)
class CellObservation(_ContentAddressed):
    ID_FIELD: ClassVar[str] = "observation_id"
    ID_PREFIX: ClassVar[str] = "obs"
    RECORD_TYPE: ClassVar[str] = "cell_observation"

    observation_id: str
    schema_version: int
    task_id: str
    arm: str
    algorithm_id: str
    data_state_id: str
    agent_seed: int
    training_seed: int
    status: str
    metric_name: str
    metric_direction: str
    metric_value: float | None
    predictions_sha256: str | None
    costs: Mapping[str, Any]
    sarvam_usage: Mapping[str, Any]
    failure_class: str | None
    failure_message: str | None

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        arm: str,
        algorithm_id: str,
        data_state_id: str,
        agent_seed: int,
        training_seed: int,
        status: str,
        metric_name: str,
        metric_direction: str,
        metric_value: float | None,
        predictions_sha256: str | None,
        costs: Mapping[str, float | int],
        sarvam_usage: Mapping[str, float | int],
        failure_class: str | None = None,
        failure_message: str | None = None,
    ) -> "CellObservation":
        return _construct(
            cls,
            {
                "schema_version": SCHEMA_VERSION,
                "task_id": task_id,
                "arm": arm,
                "algorithm_id": algorithm_id,
                "data_state_id": data_state_id,
                "agent_seed": agent_seed,
                "training_seed": training_seed,
                "status": status,
                "metric_name": metric_name,
                "metric_direction": metric_direction,
                "metric_value": metric_value,
                "predictions_sha256": predictions_sha256,
                "costs": dict(costs),
                "sarvam_usage": dict(sarvam_usage),
                "failure_class": failure_class,
                "failure_message": failure_message,
            },
        )

    def validate(self) -> None:
        require_identifier(self.task_id, "task_id")
        if self.arm not in {"B0", "M", "D", "SEQ", "JOINT"}:
            raise JSMBError("invalid experimental arm")
        require_identifier(self.algorithm_id, "algorithm_id")
        require_identifier(self.data_state_id, "data_state_id")
        if isinstance(self.agent_seed, bool) or not isinstance(self.agent_seed, int) or self.agent_seed not in AGENT_SEEDS:
            raise JSMBError("agent_seed must be one of the frozen seeds 0, 1, or 2")
        for name in ("training_seed",):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise JSMBError(f"{name} must be a nonnegative integer")
        if self.status not in {"complete", "failed", "censored"}:
            raise JSMBError("invalid observation status")
        require_identifier(self.metric_name, "metric_name")
        if self.metric_direction not in {"maximize", "minimize"}:
            raise JSMBError("invalid metric direction")
        if self.status == "complete":
            if isinstance(self.metric_value, bool) or not isinstance(self.metric_value, (int, float)) or not math.isfinite(float(self.metric_value)):
                raise JSMBError("complete observation requires a finite metric")
            require_sha256(self.predictions_sha256, "predictions_sha256")
            if self.failure_class is not None or self.failure_message is not None:
                raise JSMBError("complete observation cannot carry failure fields")
        else:
            if self.metric_value is not None or self.predictions_sha256 is not None:
                raise JSMBError("failed/censored observation cannot carry outcome data")
            require_identifier(self.failure_class, "failure_class")
            require_text(self.failure_message, "failure_message")
        require_nonnegative_mapping(
            self.costs,
            "costs",
            ("process_cpu_s", "wall_s", "max_rss_mb"),
        )
        require_nonnegative_mapping(
            self.sarvam_usage,
            "sarvam_usage",
            ("input_tokens", "output_tokens", "inr"),
        )
        self._validate_address()


@dataclasses.dataclass(frozen=True)
class ClosedRun(_ContentAddressed):
    ID_FIELD: ClassVar[str] = "run_id"
    ID_PREFIX: ClassVar[str] = "run"
    RECORD_TYPE: ClassVar[str] = "closed_run"

    run_id: str
    schema_version: int
    task_id: str
    arm: str
    agent_seed: int
    selected_observation_id: str
    decision_ledger_root: str
    submission_sha256: str
    environment_sha256: str
    dependencies_sha256: str
    closed_at: str

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        arm: str,
        agent_seed: int,
        selected_observation_id: str,
        decision_ledger_root: str,
        submission_sha256: str,
        environment_sha256: str,
        dependencies_sha256: str,
        closed_at: str,
    ) -> "ClosedRun":
        return _construct(
            cls,
            {
                "schema_version": SCHEMA_VERSION,
                "task_id": task_id,
                "arm": arm,
                "agent_seed": agent_seed,
                "selected_observation_id": selected_observation_id,
                "decision_ledger_root": decision_ledger_root,
                "submission_sha256": submission_sha256,
                "environment_sha256": environment_sha256,
                "dependencies_sha256": dependencies_sha256,
                "closed_at": closed_at,
            },
        )

    def validate(self) -> None:
        require_identifier(self.task_id, "task_id")
        if self.arm not in {"B0", "M", "D", "SEQ", "JOINT"}:
            raise JSMBError("invalid closed-run arm")
        if isinstance(self.agent_seed, bool) or not isinstance(self.agent_seed, int) or self.agent_seed not in AGENT_SEEDS:
            raise JSMBError("agent_seed must be one of the frozen seeds 0, 1, or 2")
        require_identifier(self.selected_observation_id, "selected_observation_id")
        for name in ("decision_ledger_root", "submission_sha256", "environment_sha256", "dependencies_sha256"):
            require_sha256(getattr(self, name), name)
        require_utc(self.closed_at, "closed_at")
        self._validate_address()


@dataclasses.dataclass(frozen=True)
class GradeRecord(_ContentAddressed):
    ID_FIELD: ClassVar[str] = "grade_id"
    ID_PREFIX: ClassVar[str] = "grade"
    RECORD_TYPE: ClassVar[str] = "grade_record"

    grade_id: str
    schema_version: int
    run_id: str
    task_id: str
    grader_commit: str
    grader_receipt_sha256: str
    graded_at: str
    metric_name: str
    metric_direction: str
    private_score: float | None
    normalized_gain: float | None
    medal: str
    valid_submission: bool
    failure_class: str | None

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        task_id: str,
        grader_commit: str,
        grader_receipt_sha256: str,
        graded_at: str,
        metric_name: str,
        metric_direction: str,
        private_score: float | None,
        normalized_gain: float | None,
        medal: str,
        valid_submission: bool,
        failure_class: str | None = None,
    ) -> "GradeRecord":
        return _construct(
            cls,
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "task_id": task_id,
                "grader_commit": grader_commit,
                "grader_receipt_sha256": grader_receipt_sha256,
                "graded_at": graded_at,
                "metric_name": metric_name,
                "metric_direction": metric_direction,
                "private_score": private_score,
                "normalized_gain": normalized_gain,
                "medal": medal,
                "valid_submission": bool(valid_submission),
                "failure_class": failure_class,
            },
        )

    def validate(self) -> None:
        require_identifier(self.run_id, "run_id")
        require_identifier(self.task_id, "task_id")
        require_git_commit(self.grader_commit, "grader_commit")
        require_sha256(self.grader_receipt_sha256, "grader_receipt_sha256")
        require_utc(self.graded_at, "graded_at")
        require_identifier(self.metric_name, "metric_name")
        if self.metric_direction not in {"maximize", "minimize"}:
            raise JSMBError("invalid metric direction")
        if self.medal not in {"none", "bronze", "silver", "gold", "not_graded"}:
            raise JSMBError("invalid medal")
        if self.valid_submission:
            value = self.private_score
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise JSMBError("valid grade requires finite private_score")
            # A valid system score can legitimately lack a normalized gain when
            # its paired B0 attempt failed.  That missing value is retained,
            # never imputed.  When present it remains strictly finite.
            if self.normalized_gain is not None and (
                isinstance(self.normalized_gain, bool)
                or not isinstance(self.normalized_gain, (int, float))
                or not math.isfinite(float(self.normalized_gain))
            ):
                raise JSMBError("normalized_gain must be finite when present")
            if self.failure_class is not None:
                raise JSMBError("valid grade cannot carry a failure class")
        else:
            if self.private_score is not None or self.normalized_gain is not None:
                raise JSMBError("invalid grade cannot carry private outcome values")
            if self.medal != "not_graded":
                raise JSMBError("invalid grade must use medal=not_graded")
            require_identifier(self.failure_class, "failure_class")
        self._validate_address()


@dataclasses.dataclass(frozen=True)
class ClaimRecord(_ContentAddressed):
    ID_FIELD: ClassVar[str] = "claim_id"
    ID_PREFIX: ClassVar[str] = "claim"
    RECORD_TYPE: ClassVar[str] = "claim_record"

    claim_id: str
    schema_version: int
    statement: str
    claim_kind: str
    status: str
    values: Mapping[str, Any]
    artifact_hashes: Mapping[str, Any]
    destinations: tuple[str, ...]
    created_at: str

    @classmethod
    def create(
        cls,
        *,
        statement: str,
        claim_kind: str,
        status: str,
        values: Mapping[str, Any],
        artifact_hashes: Mapping[str, str],
        destinations: tuple[str, ...] | list[str],
        created_at: str,
    ) -> "ClaimRecord":
        return _construct(
            cls,
            {
                "schema_version": SCHEMA_VERSION,
                "statement": statement,
                "claim_kind": claim_kind,
                "status": status,
                "values": dict(values),
                "artifact_hashes": dict(artifact_hashes),
                "destinations": tuple(destinations),
                "created_at": created_at,
            },
        )

    def validate(self) -> None:
        require_text(self.statement, "statement", limit=2000)
        if self.claim_kind not in {"result", "method", "limitation", "identity", "cost", "integrity"}:
            raise JSMBError("invalid claim kind")
        if self.status not in {"supported", "failed", "pending", "context_only"}:
            raise JSMBError("invalid claim status")
        if not self.artifact_hashes:
            raise JSMBError("claim must cite at least one artifact")
        for path, digest in self.artifact_hashes.items():
            if not isinstance(path, str) or path.startswith(("/", "../")) or "/../" in path:
                raise JSMBError("claim artifact paths must be package-relative")
            require_sha256(str(digest), f"artifact hash for {path}")
        for destination in self.destinations:
            require_text(destination, "claim destination", limit=500)
        require_utc(self.created_at, "created_at")
        self._validate_address()


RECORD_TYPES = {
    cls.RECORD_TYPE: cls
    for cls in (TaskSpec, AlgorithmManifest, DataStateManifest, CellObservation, ClosedRun, GradeRecord, ClaimRecord)
}


def record_from_dict(record_type: str, value: Mapping[str, Any]):
    try:
        cls = RECORD_TYPES[record_type]
    except KeyError as exc:
        raise JSMBError(f"unknown record type: {record_type}") from exc
    return cls.from_dict(value)
