#!/usr/bin/env python3
"""Offline, outcome-blind source discovery and admission gate for JSMB-8.

This module does not perform network I/O. Callers may translate already-fetched
public catalog metadata into :class:`SourceCandidate` records, after which every
decision is immutable, content-addressed, and appended to a tamper-evident chain.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qsl, urlparse


SCHEMA_VERSION = 1
GENESIS_HASH = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,240}$")
_SECRET_VALUE_RES = (
    re.compile(r"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}"),
    re.compile(r"(?i)(api[_-]?key|access[_-]?token|secret|password)[=:][^\s&]{8,}"),
)
_FORBIDDEN_OUTCOME_KEYS = {
    "accuracy",
    "auc",
    "ground_truth",
    "leaderboard",
    "medal",
    "metric_value",
    "private_labels",
    "private_score",
    "rank",
    "score",
    "submission_score",
    "test_labels",
    "target_values",
    "y_private",
    "y_test",
}
_SOLUTION_FILE_RE = re.compile(
    r"(?i)(^|[._/-])(solution|answers?|ground[_-]?truth|private[_-]?labels?|"
    r"test[_-]?labels?|y[_-]?test|sample[_-]?submission|submission)([._/-]|$)"
)
_OUTCOME_TEXT_RE = re.compile(
    r"(?i)(private[_ -]?labels?|test[_ -]?labels?|private[_ -]?score|"
    r"submission[_ -]?score|ground[_ -]?truth|y[_ -]?test)"
)

PUBLIC_CATALOG_ENDPOINTS: Mapping[str, str] = MappingProxyType(
    {
        "huggingface": "https://huggingface.co/api/datasets",
        "openml": "https://www.openml.org/api/v1/json/data/list",
        "uci": "https://archive.ics.uci.edu/api/datasets",
        "zenodo": "https://zenodo.org/api/records",
    }
)
ALLOWED_LICENSES = frozenset(
    {
        "apache-2.0",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "cc0-1.0",
        "mit",
        "odbl-1.0",
        "odc-by-1.0",
        "public-domain",
    }
)
MODALITIES = frozenset({"text", "tabular", "image_classification", "image_to_image", "seq2seq"})
ORIGIN_KINDS = frozenset({"official_dataset", "research_repository", "community_dataset", "competition_rehost"})
DECISIONS = frozenset({"discovered", "rejected", "failed", "admitted", "used", "abstained"})
REJECTION_CODES = frozenset(
    {
        "catalog_endpoint_mismatch",
        "catalog_not_allowed",
        "competition_rehost",
        "content_hash_missing",
        "exact_overlap",
        "external_budget_exceeded",
        "label_schema_incompatible",
        "language_incompatible",
        "license_disallowed",
        "license_hash_missing",
        "license_unclear",
        "manifest_hash_missing",
        "modality_incompatible",
        "near_duplicate_overlap",
        "overlap_audit_missing",
        "overlap_threshold_mismatch",
        "provenance_hash_missing",
        "solution_or_test_labels",
        "source_count_exceeded",
        "source_size_exceeded",
    }
)
FAILURE_CODES = frozenset(
    {"catalog_fetch_failed", "catalog_parse_failed", "hashing_failed", "schema_inspection_failed"}
)
ABSTENTION_CODES = frozenset(
    {"all_candidates_rejected", "budget_exhausted", "catalog_failures_only", "legal_uncertainty", "no_eligible_sources"}
)
_DECISION_REASON_CODES = {
    "discovered": frozenset({"catalog_recorded"}),
    "rejected": REJECTION_CODES,
    "failed": FAILURE_CODES,
    "admitted": frozenset({"all_gates_passed"}),
    "used": frozenset({"materialized_and_used"}),
    "abstained": ABSTENTION_CODES,
}
_EVIDENCE_NAMES = frozenset(
    {
        "candidate_sha256",
        "content_sha256",
        "failure_evidence_sha256",
        "license_sha256",
        "manifest_sha256",
        "materialization_sha256",
        "overlap_audit_sha256",
        "provenance_sha256",
        "task_card_sha256",
    }
)


class SourceGateError(ValueError):
    """A source record, transition, or immutable ledger invariant failed."""


def _primitive(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {field.name: _primitive(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _primitive(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_primitive(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise SourceGateError(f"unsupported or non-finite canonical value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            _primitive(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        if isinstance(exc, SourceGateError):
            raise
        raise SourceGateError("value is not canonical JSON") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _content_id(prefix: str, value: Mapping[str, Any]) -> str:
    return f"{prefix}_{stable_hash(value)}"


def _require_identifier(value: Any, name: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise SourceGateError(f"{name} must be a bounded safe identifier")


def _require_text(value: Any, name: str, limit: int = 2000) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > limit or "\x00" in value:
        raise SourceGateError(f"{name} must be nonempty bounded text")
    for pattern in _SECRET_VALUE_RES:
        if pattern.search(value):
            raise SourceGateError(f"credential-shaped value is forbidden in {name}")


def _require_sha256(value: Any, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise SourceGateError(f"{name} must be a lowercase SHA-256")
    if len(set(value)) == 1 or value == _EMPTY_SHA256:
        raise SourceGateError(f"{name} must not be a placeholder or empty-content SHA-256")


def _reject_outcome_keys(value: Any, path: str = "record") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if normalized in _FORBIDDEN_OUTCOME_KEYS or normalized.startswith("private_label") or normalized.startswith("test_label"):
                raise SourceGateError(f"outcome/private-label field is forbidden: {path}.{key}")
            _reject_outcome_keys(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _reject_outcome_keys(item, f"{path}[{index}]")
    elif isinstance(value, str):
        for pattern in _SECRET_VALUE_RES:
            if pattern.search(value):
                raise SourceGateError(f"credential-shaped value is forbidden: {path}")
    else:
        _primitive(value)


def _exact_record(value: Mapping[str, Any], fields: set[str], label: str) -> None:
    if not isinstance(value, Mapping):
        raise SourceGateError(f"{label} must be a mapping")
    unknown = set(value) - fields
    missing = fields - set(value)
    if unknown:
        if any(
            str(key).casefold().replace("-", "_") in _FORBIDDEN_OUTCOME_KEYS
            or str(key).casefold().replace("-", "_").startswith(("private_label", "test_label"))
            for key in unknown
        ):
            raise SourceGateError(f"outcome/private-label field is forbidden in {label}")
        raise SourceGateError(f"unknown {label} fields: {sorted(unknown)}")
    if missing:
        raise SourceGateError(f"missing {label} fields: {sorted(missing)}")


@dataclasses.dataclass(frozen=True)
class TaskCard:
    card_id: str
    schema_version: int
    task_id: str
    competition_slug: str
    modality: str
    label_schema: tuple[str, ...]
    languages: tuple[str, ...]
    allowed_catalogs: tuple[str, ...]
    max_source_bytes: int
    total_external_bytes_budget: int
    max_admitted_sources: int
    near_duplicate_threshold: float
    rules_sha256: str
    public_train_features_sha256: str
    public_test_features_sha256: str

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        competition_slug: str,
        modality: str,
        label_schema: Iterable[str],
        languages: Iterable[str],
        allowed_catalogs: Iterable[str],
        max_source_bytes: int,
        total_external_bytes_budget: int,
        max_admitted_sources: int,
        near_duplicate_threshold: float,
        rules_sha256: str,
        public_train_features_sha256: str,
        public_test_features_sha256: str,
    ) -> "TaskCard":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "competition_slug": competition_slug,
            "modality": modality,
            "label_schema": sorted(set(map(str, label_schema))),
            "languages": sorted(set(map(str, languages))),
            "allowed_catalogs": sorted(set(map(str, allowed_catalogs))),
            "max_source_bytes": max_source_bytes,
            "total_external_bytes_budget": total_external_bytes_budget,
            "max_admitted_sources": max_admitted_sources,
            "near_duplicate_threshold": near_duplicate_threshold,
            "rules_sha256": rules_sha256,
            "public_train_features_sha256": public_train_features_sha256,
            "public_test_features_sha256": public_test_features_sha256,
        }
        card = cls(card_id=_content_id("taskcard", payload), **{**payload, "label_schema": tuple(payload["label_schema"]), "languages": tuple(payload["languages"]), "allowed_catalogs": tuple(payload["allowed_catalogs"])})
        card.validate()
        return card

    def _payload(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value.pop("card_id")
        return value

    def to_dict(self) -> dict[str, Any]:
        return {"card_id": self.card_id, **self._payload()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskCard":
        fields = {field.name for field in dataclasses.fields(cls)}
        _exact_record(value, fields, "task card")
        _reject_outcome_keys(value, "task_card")
        created = cls.create(**{key: item for key, item in value.items() if key not in {"card_id", "schema_version"}})
        if value["schema_version"] != SCHEMA_VERSION or value["card_id"] != created.card_id:
            raise SourceGateError("task card content address or schema is invalid")
        return created

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise SourceGateError("unsupported task-card schema")
        _require_identifier(self.task_id, "task_id")
        _require_identifier(self.competition_slug, "competition_slug")
        if self.modality not in MODALITIES:
            raise SourceGateError("unsupported task modality")
        if not self.label_schema:
            raise SourceGateError("outcome-blind task card still requires public label semantics")
        for label in self.label_schema:
            _require_identifier(label, "label_schema item")
        for language in self.languages:
            _require_identifier(language, "language")
        if not self.allowed_catalogs or set(self.allowed_catalogs) - set(PUBLIC_CATALOG_ENDPOINTS):
            raise SourceGateError("task card names a non-allowlisted public catalog")
        for name in ("max_source_bytes", "total_external_bytes_budget", "max_admitted_sources"):
            item = getattr(self, name)
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                raise SourceGateError(f"{name} must be a positive integer")
        if self.max_source_bytes > self.total_external_bytes_budget:
            raise SourceGateError("per-source limit cannot exceed total external-data budget")
        if isinstance(self.near_duplicate_threshold, bool) or not isinstance(self.near_duplicate_threshold, (int, float)) or not 0 < float(self.near_duplicate_threshold) <= 1:
            raise SourceGateError("near_duplicate_threshold must be in (0, 1]")
        for name in ("rules_sha256", "public_train_features_sha256", "public_test_features_sha256"):
            _require_sha256(getattr(self, name), name)
        _reject_outcome_keys(self.to_dict(), "task_card")
        if self.card_id != _content_id("taskcard", self._payload()):
            raise SourceGateError("task-card content address is invalid")


@dataclasses.dataclass(frozen=True)
class SourceCandidate:
    candidate_id: str
    schema_version: int
    catalog_id: str
    catalog_record_id: str
    catalog_endpoint: str
    source_uri: str
    source_name: str
    origin_kind: str
    modality: str
    label_schema: tuple[str, ...]
    languages: tuple[str, ...]
    license_id: str | None
    estimated_bytes: int
    file_names: tuple[str, ...]
    is_competition_rehost: bool
    contains_solution_files: bool
    contains_test_label_files: bool
    exact_overlap_count: int
    near_duplicate_count: int
    near_duplicate_threshold: float
    content_sha256: str | None
    provenance_sha256: str | None
    license_text_sha256: str | None
    manifest_sha256: str | None
    overlap_audit_sha256: str | None

    @classmethod
    def create(cls, **values: Any) -> "SourceCandidate":
        expected = {field.name for field in dataclasses.fields(cls)} - {"candidate_id", "schema_version"}
        _exact_record(values, expected, "source candidate constructor")
        payload = {
            "schema_version": SCHEMA_VERSION,
            **values,
            "label_schema": sorted(set(map(str, values["label_schema"]))),
            "languages": sorted(set(map(str, values["languages"]))),
            "file_names": sorted(set(map(str, values["file_names"]))),
        }
        candidate = cls(
            candidate_id=_content_id("source", payload),
            **{
                **payload,
                "label_schema": tuple(payload["label_schema"]),
                "languages": tuple(payload["languages"]),
                "file_names": tuple(payload["file_names"]),
            },
        )
        candidate.validate()
        return candidate

    def _payload(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value.pop("candidate_id")
        return value

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, **self._payload()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SourceCandidate":
        fields = {field.name for field in dataclasses.fields(cls)}
        _exact_record(value, fields, "source candidate")
        _reject_outcome_keys(value, "source_candidate")
        created = cls.create(**{key: item for key, item in value.items() if key not in {"candidate_id", "schema_version"}})
        if value["schema_version"] != SCHEMA_VERSION or value["candidate_id"] != created.candidate_id:
            raise SourceGateError("source candidate content address or schema is invalid")
        return created

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise SourceGateError("unsupported source-candidate schema")
        _require_identifier(self.catalog_id, "catalog_id")
        _require_text(self.catalog_record_id, "catalog_record_id", 500)
        _require_text(self.catalog_endpoint, "catalog_endpoint", 1000)
        _require_text(self.source_uri, "source_uri", 2000)
        _require_text(self.source_name, "source_name", 500)
        endpoint = urlparse(self.catalog_endpoint)
        source = urlparse(self.source_uri)
        if endpoint.scheme != "https" or source.scheme != "https" or not endpoint.hostname or not source.hostname:
            raise SourceGateError("catalog endpoint and source URI must be absolute HTTPS URLs")
        if endpoint.username or endpoint.password or source.username or source.password:
            raise SourceGateError("catalog/source URLs may not contain credentials")
        for parsed in (endpoint, source):
            for key, value in parse_qsl(parsed.query, keep_blank_values=True):
                normalized = key.casefold().replace("-", "_")
                if any(token in normalized for token in ("key", "token", "secret", "password", "signature")) and value:
                    raise SourceGateError("catalog/source URLs may not contain credential query parameters")
        if self.origin_kind not in ORIGIN_KINDS:
            raise SourceGateError("invalid origin_kind")
        if self.modality not in MODALITIES:
            raise SourceGateError("invalid candidate modality")
        if not self.label_schema:
            raise SourceGateError("candidate label semantics are required")
        for item in (*self.label_schema, *self.languages):
            _require_identifier(item, "candidate schema/language item")
        if self.license_id is not None:
            _require_identifier(self.license_id, "license_id")
        if isinstance(self.estimated_bytes, bool) or not isinstance(self.estimated_bytes, int) or self.estimated_bytes <= 0:
            raise SourceGateError("estimated_bytes must be a positive integer")
        for file_name in self.file_names:
            _require_text(file_name, "file name", 500)
            if Path(file_name).is_absolute() or ".." in Path(file_name).parts:
                raise SourceGateError("source file names must be safe relative paths")
        for name in ("is_competition_rehost", "contains_solution_files", "contains_test_label_files"):
            if not isinstance(getattr(self, name), bool):
                raise SourceGateError(f"{name} must be boolean")
        for name in ("exact_overlap_count", "near_duplicate_count"):
            item = getattr(self, name)
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise SourceGateError(f"{name} must be a nonnegative integer")
        if isinstance(self.near_duplicate_threshold, bool) or not isinstance(self.near_duplicate_threshold, (int, float)) or not 0 < float(self.near_duplicate_threshold) <= 1:
            raise SourceGateError("candidate near-duplicate threshold must be in (0, 1]")
        for name in ("content_sha256", "provenance_sha256", "license_text_sha256", "manifest_sha256", "overlap_audit_sha256"):
            _require_sha256(getattr(self, name), name, optional=True)
        _reject_outcome_keys(self.to_dict(), "source_candidate")
        if self.candidate_id != _content_id("source", self._payload()):
            raise SourceGateError("source-candidate content address is invalid")


@dataclasses.dataclass(frozen=True)
class SourceEvent:
    event_id: str
    schema_version: int
    task_card_id: str
    candidate_id: str | None
    decision: str
    reason_codes: tuple[str, ...]
    evidence: tuple[tuple[str, str], ...]
    source_bytes: int | None
    detail: str

    @classmethod
    def create(
        cls,
        *,
        task_card_id: str,
        candidate_id: str | None,
        decision: str,
        reason_codes: Iterable[str],
        evidence: Mapping[str, str],
        source_bytes: int | None,
        detail: str,
    ) -> "SourceEvent":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_card_id": task_card_id,
            "candidate_id": candidate_id,
            "decision": decision,
            "reason_codes": sorted(set(map(str, reason_codes))),
            "evidence": sorted((str(name), str(digest)) for name, digest in evidence.items()),
            "source_bytes": source_bytes,
            "detail": detail,
        }
        event = cls(
            event_id=_content_id("event", payload),
            **{
                **payload,
                "reason_codes": tuple(payload["reason_codes"]),
                "evidence": tuple(tuple(item) for item in payload["evidence"]),
            },
        )
        event.validate()
        return event

    def _payload(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value.pop("event_id")
        return value

    def to_dict(self) -> dict[str, Any]:
        return {"event_id": self.event_id, **self._payload()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SourceEvent":
        fields = {field.name for field in dataclasses.fields(cls)}
        _exact_record(value, fields, "source event")
        _reject_outcome_keys(value, "source_event")
        params = {key: item for key, item in value.items() if key not in {"event_id", "schema_version"}}
        evidence = params.get("evidence")
        if not isinstance(evidence, (tuple, list)):
            raise SourceGateError("source-event evidence must be a list of pairs")
        try:
            evidence_mapping = {str(name): str(digest) for name, digest in evidence}
        except (TypeError, ValueError) as exc:
            raise SourceGateError("source-event evidence must contain name/hash pairs") from exc
        if len(evidence_mapping) != len(evidence):
            raise SourceGateError("source-event evidence names must be unique")
        params["evidence"] = evidence_mapping
        created = cls.create(**params)
        if value["schema_version"] != SCHEMA_VERSION or value["event_id"] != created.event_id:
            raise SourceGateError("source event content address or schema is invalid")
        return created

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise SourceGateError("unsupported source-event schema")
        _require_identifier(self.task_card_id, "task_card_id")
        if self.decision not in DECISIONS:
            raise SourceGateError("invalid source decision")
        if self.decision == "abstained":
            if self.candidate_id is not None:
                raise SourceGateError("abstention cannot name a candidate")
        else:
            _require_identifier(self.candidate_id, "candidate_id")
        if not self.reason_codes or set(self.reason_codes) - _DECISION_REASON_CODES[self.decision]:
            raise SourceGateError(f"invalid reason code for {self.decision}")
        if self.decision in {"discovered", "admitted", "used"} and len(self.reason_codes) != 1:
            raise SourceGateError(f"{self.decision} requires its single canonical reason")
        for name, digest in self.evidence:
            if name not in _EVIDENCE_NAMES:
                raise SourceGateError(f"unsupported evidence field: {name}")
            _require_sha256(digest, f"evidence {name}")
        if len({name for name, _digest in self.evidence}) != len(self.evidence):
            raise SourceGateError("evidence names must be unique")
        evidence_names = {name for name, _digest in self.evidence}
        required_evidence = {
            "discovered": {"candidate_sha256"},
            "rejected": {"candidate_sha256"},
            "failed": {"failure_evidence_sha256", "task_card_sha256"},
            "admitted": {
                "candidate_sha256",
                "content_sha256",
                "license_sha256",
                "manifest_sha256",
                "overlap_audit_sha256",
                "provenance_sha256",
            },
            "used": {
                "candidate_sha256",
                "content_sha256",
                "license_sha256",
                "manifest_sha256",
                "materialization_sha256",
                "overlap_audit_sha256",
                "provenance_sha256",
            },
            "abstained": {"task_card_sha256"},
        }[self.decision]
        if not required_evidence.issubset(evidence_names):
            raise SourceGateError(f"{self.decision} event is missing required hash evidence")
        if self.decision in {"discovered", "rejected", "admitted", "used"}:
            assert self.candidate_id is not None
            expected_candidate_hash = self.candidate_id.split("_", 1)[-1]
            if dict(self.evidence).get("candidate_sha256") != expected_candidate_hash:
                raise SourceGateError("candidate evidence hash does not match candidate_id")
        if self.decision in {"failed", "abstained"}:
            expected_task_hash = self.task_card_id.split("_", 1)[-1]
            if dict(self.evidence).get("task_card_sha256") != expected_task_hash:
                raise SourceGateError("task-card evidence hash does not match task_card_id")
        if self.source_bytes is not None and (isinstance(self.source_bytes, bool) or not isinstance(self.source_bytes, int) or self.source_bytes <= 0):
            raise SourceGateError("source_bytes must be a positive integer when present")
        if self.decision in {"discovered", "admitted", "used", "rejected"} and self.source_bytes is None:
            raise SourceGateError(f"{self.decision} event requires source_bytes")
        if self.decision in {"failed", "abstained"} and self.source_bytes is not None:
            raise SourceGateError(f"{self.decision} event cannot claim source bytes")
        _require_text(self.detail, "event detail", 2000)
        if _OUTCOME_TEXT_RE.search(self.detail):
            raise SourceGateError("event detail may not contain outcome/private-label material")
        _reject_outcome_keys(self.to_dict(), "source_event")
        if self.event_id != _content_id("event", self._payload()):
            raise SourceGateError("source-event content address is invalid")


class SourceEventLedger:
    """Locked append-only canonical JSONL with idempotent event replay."""

    def __init__(self, path: str | Path, task_card: TaskCard):
        task_card.validate()
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.task_card = task_card
        if self.path.exists():
            self.events()

    def _locked_descriptor(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        os.fchmod(descriptor, 0o600)
        return descriptor

    @staticmethod
    def _decode(raw: bytes, task_card: TaskCard) -> list[tuple[dict[str, Any], SourceEvent]]:
        if raw and not raw.endswith(b"\n"):
            raise SourceGateError("source event ledger ends with a partial line")
        previous = GENESIS_HASH
        output: list[tuple[dict[str, Any], SourceEvent]] = []
        seen_ids: set[str] = set()
        for index, line in enumerate(raw.splitlines()):
            if not line:
                raise SourceGateError(f"blank source-event ledger line {index}")
            try:
                envelope = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SourceGateError(f"invalid source-event JSON at line {index + 1}") from exc
            if canonical_json(envelope).encode("utf-8") != line:
                raise SourceGateError(f"non-canonical source-event bytes at line {index + 1}")
            if set(envelope) != {"schema_version", "index", "previous_sha256", "event", "event_sha256"}:
                raise SourceGateError(f"invalid source-event envelope at line {index + 1}")
            if envelope["schema_version"] != SCHEMA_VERSION or envelope["index"] != index:
                raise SourceGateError(f"invalid source-event sequence at line {index + 1}")
            if envelope["previous_sha256"] != previous:
                raise SourceGateError(f"broken source-event chain at line {index + 1}")
            unsigned = {key: value for key, value in envelope.items() if key != "event_sha256"}
            expected_hash = stable_hash(unsigned)
            if envelope["event_sha256"] != expected_hash:
                raise SourceGateError(f"invalid source-event hash at line {index + 1}")
            event = SourceEvent.from_dict(envelope["event"])
            if event.task_card_id != task_card.card_id:
                raise SourceGateError("source-event ledger mixes task cards")
            if event.event_id in seen_ids:
                raise SourceGateError("duplicate source-event ID in ledger")
            seen_ids.add(event.event_id)
            previous = expected_hash
            output.append((envelope, event))
        SourceEventLedger._validate_transitions([event for _envelope, event in output], task_card)
        return output

    @staticmethod
    def _validate_transitions(events: Iterable[SourceEvent], task_card: TaskCard) -> None:
        states: dict[str, list[str]] = {}
        source_bytes: dict[str, int] = {}
        source_evidence: dict[str, dict[str, str]] = {}
        abstained = False
        admitted_count = 0
        admitted_bytes = 0
        for event in events:
            if event.decision == "abstained":
                if abstained or any("admitted" in history or "used" in history for history in states.values()):
                    raise SourceGateError("abstention is invalid after an admission or prior abstention")
                abstained = True
                continue
            if abstained:
                raise SourceGateError("no source events may follow a terminal abstention")
            assert event.candidate_id is not None
            history = states.setdefault(event.candidate_id, [])
            if event.decision != "failed":
                assert event.source_bytes is not None
                previous_bytes = source_bytes.setdefault(event.candidate_id, event.source_bytes)
                if previous_bytes != event.source_bytes:
                    raise SourceGateError("candidate source-byte evidence drifted across transitions")
                prior_evidence = source_evidence.setdefault(event.candidate_id, {})
                for name, digest in event.evidence:
                    if name == "materialization_sha256":
                        continue
                    if name in prior_evidence and prior_evidence[name] != digest:
                        raise SourceGateError("candidate hash evidence drifted across transitions")
                    prior_evidence[name] = digest
            if event.decision == "discovered":
                if history:
                    raise SourceGateError("candidate may be discovered only once")
            elif event.decision in {"rejected", "admitted"}:
                if history != ["discovered"]:
                    raise SourceGateError(f"{event.decision} requires exactly one prior discovery")
            elif event.decision == "failed":
                if history and history != ["discovered"]:
                    raise SourceGateError("failed transition conflicts with a prior terminal decision")
            elif event.decision == "used":
                if history != ["discovered", "admitted"]:
                    raise SourceGateError("used transition requires a prior admission")
            if event.decision == "admitted":
                assert event.source_bytes is not None
                admitted_count += 1
                admitted_bytes += event.source_bytes
                if event.source_bytes > task_card.max_source_bytes:
                    raise SourceGateError("ledger admission exceeds the per-source byte limit")
                if admitted_count > task_card.max_admitted_sources:
                    raise SourceGateError("ledger admission exceeds the source-count budget")
                if admitted_bytes > task_card.total_external_bytes_budget:
                    raise SourceGateError("ledger admission exceeds the total external-byte budget")
            history.append(event.decision)

    def _read_locked(self, descriptor: int) -> list[tuple[dict[str, Any], SourceEvent]]:
        del descriptor
        if not self.path.exists():
            return []
        return self._decode(self.path.read_bytes(), self.task_card)

    def events(self) -> tuple[SourceEvent, ...]:
        descriptor = self._locked_descriptor()
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH)
            return tuple(event for _envelope, event in self._read_locked(descriptor))
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    @property
    def root_hash(self) -> str:
        descriptor = self._locked_descriptor()
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH)
            decoded = self._read_locked(descriptor)
            return decoded[-1][0]["event_sha256"] if decoded else GENESIS_HASH
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def append(self, event: SourceEvent) -> SourceEvent:
        event.validate()
        if event.task_card_id != self.task_card.card_id:
            raise SourceGateError("event belongs to a different task card")
        descriptor = self._locked_descriptor()
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            decoded = self._read_locked(descriptor)
            for _envelope, existing in decoded:
                if existing.event_id == event.event_id:
                    if existing != event:
                        raise SourceGateError("event ID collision")
                    return existing
            candidate_events = [existing for _envelope, existing in decoded]
            self._validate_transitions([*candidate_events, event], self.task_card)
            previous = decoded[-1][0]["event_sha256"] if decoded else GENESIS_HASH
            unsigned = {
                "schema_version": SCHEMA_VERSION,
                "index": len(decoded),
                "previous_sha256": previous,
                "event": event.to_dict(),
            }
            envelope = {**unsigned, "event_sha256": stable_hash(unsigned)}
            encoded = canonical_json(envelope).encode("utf-8") + b"\n"
            file_descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            os.fchmod(file_descriptor, 0o600)
            with os.fdopen(file_descriptor, "ab") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            directory_descriptor = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
            return event
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def state_for(self, candidate_id: str) -> str | None:
        states = [event.decision for event in self.events() if event.candidate_id == candidate_id]
        return states[-1] if states else None

    def admitted_events(self) -> tuple[SourceEvent, ...]:
        return tuple(event for event in self.events() if event.decision == "admitted")


class SourceAdmissionGate:
    """Deterministic source policy over a frozen outcome-blind task card."""

    def __init__(self, task_card: TaskCard):
        task_card.validate()
        self.task_card = task_card

    def _ensure_ledger(self, ledger: SourceEventLedger) -> None:
        if ledger.task_card.card_id != self.task_card.card_id:
            raise SourceGateError("admission gate and source ledger use different task cards")

    def rejection_reasons(self, candidate: SourceCandidate, ledger: SourceEventLedger) -> tuple[str, ...]:
        candidate.validate()
        self._ensure_ledger(ledger)
        reasons: list[str] = []
        expected_endpoint = PUBLIC_CATALOG_ENDPOINTS.get(candidate.catalog_id)
        if candidate.catalog_id not in self.task_card.allowed_catalogs:
            reasons.append("catalog_not_allowed")
        if expected_endpoint is None or candidate.catalog_endpoint != expected_endpoint:
            reasons.append("catalog_endpoint_mismatch")
        else:
            endpoint_host = urlparse(expected_endpoint).hostname
            if urlparse(candidate.source_uri).hostname != endpoint_host:
                reasons.append("catalog_endpoint_mismatch")
        competition_token = self.task_card.competition_slug.casefold()
        origin_text = f"{candidate.catalog_record_id} {candidate.source_name} {candidate.source_uri}".casefold()
        rehost_markers = (competition_token, "kaggle", "mle-bench", "competition-rehost", "/competitions/")
        if (
            candidate.is_competition_rehost
            or candidate.origin_kind == "competition_rehost"
            or any(marker in origin_text for marker in rehost_markers)
        ):
            reasons.append("competition_rehost")
        if (
            candidate.contains_solution_files
            or candidate.contains_test_label_files
            or any(_SOLUTION_FILE_RE.search(name) for name in candidate.file_names)
        ):
            reasons.append("solution_or_test_labels")
        if candidate.modality != self.task_card.modality:
            reasons.append("modality_incompatible")
        if candidate.label_schema != self.task_card.label_schema:
            reasons.append("label_schema_incompatible")
        if candidate.languages != self.task_card.languages:
            reasons.append("language_incompatible")
        if candidate.license_id is None:
            reasons.append("license_unclear")
        elif candidate.license_id not in ALLOWED_LICENSES:
            reasons.append("license_disallowed")
        if candidate.content_sha256 is None:
            reasons.append("content_hash_missing")
        if candidate.provenance_sha256 is None:
            reasons.append("provenance_hash_missing")
        if candidate.license_text_sha256 is None:
            reasons.append("license_hash_missing")
        if candidate.manifest_sha256 is None:
            reasons.append("manifest_hash_missing")
        if candidate.overlap_audit_sha256 is None:
            reasons.append("overlap_audit_missing")
        if not math.isclose(
            float(candidate.near_duplicate_threshold),
            float(self.task_card.near_duplicate_threshold),
            rel_tol=0,
            abs_tol=1e-12,
        ):
            reasons.append("overlap_threshold_mismatch")
        if candidate.exact_overlap_count:
            reasons.append("exact_overlap")
        if candidate.near_duplicate_count:
            reasons.append("near_duplicate_overlap")
        if candidate.estimated_bytes > self.task_card.max_source_bytes:
            reasons.append("source_size_exceeded")
        admitted = ledger.admitted_events()
        if len(admitted) >= self.task_card.max_admitted_sources:
            reasons.append("source_count_exceeded")
        if sum(event.source_bytes or 0 for event in admitted) + candidate.estimated_bytes > self.task_card.total_external_bytes_budget:
            reasons.append("external_budget_exceeded")
        return tuple(dict.fromkeys(reasons))

    def _candidate_evidence(self, candidate: SourceCandidate) -> dict[str, str]:
        evidence = {"candidate_sha256": candidate.candidate_id.split("_", 1)[1]}
        for output_name, attribute in (
            ("content_sha256", "content_sha256"),
            ("provenance_sha256", "provenance_sha256"),
            ("license_sha256", "license_text_sha256"),
            ("manifest_sha256", "manifest_sha256"),
            ("overlap_audit_sha256", "overlap_audit_sha256"),
        ):
            value = getattr(candidate, attribute)
            if value is not None:
                evidence[output_name] = value
        return evidence

    def evaluate(self, candidate: SourceCandidate, ledger: SourceEventLedger) -> SourceEvent:
        candidate.validate()
        self._ensure_ledger(ledger)
        state = ledger.state_for(candidate.candidate_id)
        if state in {"rejected", "admitted", "used", "failed"}:
            return next(
                event
                for event in reversed(ledger.events())
                if event.candidate_id == candidate.candidate_id and event.decision == state
            )
        evidence = self._candidate_evidence(candidate)
        ledger.append(
            SourceEvent.create(
                task_card_id=self.task_card.card_id,
                candidate_id=candidate.candidate_id,
                decision="discovered",
                reason_codes=("catalog_recorded",),
                evidence=evidence,
                source_bytes=candidate.estimated_bytes,
                detail="Public catalog metadata was recorded without outcome access.",
            )
        )
        reasons = self.rejection_reasons(candidate, ledger)
        decision = "rejected" if reasons else "admitted"
        event = SourceEvent.create(
            task_card_id=self.task_card.card_id,
            candidate_id=candidate.candidate_id,
            decision=decision,
            reason_codes=reasons or ("all_gates_passed",),
            evidence=evidence,
            source_bytes=candidate.estimated_bytes,
            detail=(
                "Candidate failed one or more frozen admission gates."
                if reasons
                else "Candidate passed all frozen legal, compatibility, overlap, and resource gates."
            ),
        )
        return ledger.append(event)

    def mark_used(
        self,
        candidate: SourceCandidate,
        ledger: SourceEventLedger,
        *,
        materialization_sha256: str,
    ) -> SourceEvent:
        candidate.validate()
        self._ensure_ledger(ledger)
        _require_sha256(materialization_sha256, "materialization_sha256")
        evidence = self._candidate_evidence(candidate)
        evidence["materialization_sha256"] = materialization_sha256
        proposed = SourceEvent.create(
            task_card_id=self.task_card.card_id,
            candidate_id=candidate.candidate_id,
            decision="used",
            reason_codes=("materialized_and_used",),
            evidence=evidence,
            source_bytes=candidate.estimated_bytes,
            detail="Admitted source materialization was hash-verified and used.",
        )
        if ledger.state_for(candidate.candidate_id) == "used":
            existing = next(event for event in reversed(ledger.events()) if event.candidate_id == candidate.candidate_id)
            if existing != proposed:
                raise SourceGateError("used decision drifted on resume")
            return existing
        if ledger.state_for(candidate.candidate_id) != "admitted":
            raise SourceGateError("a source may be used only after admission")
        return ledger.append(proposed)

    def record_failure(
        self,
        ledger: SourceEventLedger,
        *,
        catalog_id: str,
        failure_code: str,
        detail: str,
        failure_evidence_sha256: str,
    ) -> SourceEvent:
        self._ensure_ledger(ledger)
        if catalog_id not in self.task_card.allowed_catalogs:
            raise SourceGateError("cannot record a failure for a non-allowlisted catalog")
        if failure_code not in FAILURE_CODES:
            raise SourceGateError("invalid catalog failure code")
        _require_sha256(failure_evidence_sha256, "failure_evidence_sha256")
        return ledger.append(
            SourceEvent.create(
                task_card_id=self.task_card.card_id,
                candidate_id=f"catalog:{catalog_id}",
                decision="failed",
                reason_codes=(failure_code,),
                evidence={
                    "failure_evidence_sha256": failure_evidence_sha256,
                    "task_card_sha256": self.task_card.card_id.split("_", 1)[1],
                },
                source_bytes=None,
                detail=detail,
            )
        )

    def abstain(
        self,
        ledger: SourceEventLedger,
        *,
        reason_code: str,
        detail: str,
    ) -> SourceEvent:
        self._ensure_ledger(ledger)
        if reason_code not in ABSTENTION_CODES:
            raise SourceGateError("invalid abstention reason")
        if ledger.admitted_events():
            raise SourceGateError("cannot abstain after admitting a source")
        existing = [event for event in ledger.events() if event.decision == "abstained"]
        if existing:
            proposed = SourceEvent.create(
                task_card_id=self.task_card.card_id,
                candidate_id=None,
                decision="abstained",
                reason_codes=(reason_code,),
                evidence={"task_card_sha256": self.task_card.card_id.split("_", 1)[1]},
                source_bytes=None,
                detail=detail,
            )
            if existing[0] != proposed:
                raise SourceGateError("abstention decision drifted on resume")
            return existing[0]
        return ledger.append(
            SourceEvent.create(
                task_card_id=self.task_card.card_id,
                candidate_id=None,
                decision="abstained",
                reason_codes=(reason_code,),
                evidence={"task_card_sha256": self.task_card.card_id.split("_", 1)[1]},
                source_bytes=None,
                detail=detail,
            )
        )
