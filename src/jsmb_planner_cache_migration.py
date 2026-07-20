#!/usr/bin/env python3
"""Fail-closed migration of outcome-blind Track-A planner cache records.

Campaign version changes intentionally make an old Track-A output tree
immutable.  The two paid A-open planning calls, however, depend only on the
locked task semantics, agent seed, and manager response.  This module verifies
that boundary from first principles and copies only the canonical manager and
optional designer cache records into a fresh campaign.

No arm artifact, observation, closure, score, or provider response is written
to the migration receipt.  Source and destination campaign artifacts are
hash-pinned by the caller, and destination files are created exclusively;
nothing is ever overwritten.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from src.jsmb_aopen import (
    TaskContext,
    _sarvam_forward_body,
    build_designer_request,
    build_manager_request,
    canonical_json,
    parse_designer_response,
    parse_manager_response,
    sha256_json,
)
from src.jsmb_budget_profiles import AGENT_SEEDS, TASK_IDS, profile_id
from src.jsmb_tasks import get_task_spec
from src.jsmb_track_a_production import (
    PLANNER_CACHE_VERSION,
    SCHEMA_VERSION,
    _block_evidence_root,
)


MIGRATION_VERSION = "jsmb-aopen-planner-cache-migration-v3"
_LEGACY_MIGRATION_VERSION = "jsmb-aopen-planner-cache-migration-v2"
MIGRATION_SCOPE = "manager_designer_planner_cache_only"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CAMPAIGN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,255}$")
_CACHE_FIELDS = frozenset(
    {
        "schema_version",
        "cache_version",
        "task_id",
        "agent_seed",
        "stage",
        "profile_id",
        "request_sha256",
        "response_sha256",
        "response",
        "record_sha256",
    }
)
_CACHE_STAGES = ("manager", "designer")
_EMPTY_FILE_SHA256 = hashlib.sha256(b"").hexdigest()
_COPIED_FILE_FIELDS = frozenset(
    {
        "stage",
        "relative_path",
        "request_sha256",
        "response_sha256",
        "record_sha256",
        "source_file_sha256",
        "destination_file_sha256",
    }
)
_BASE_MIGRATION_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "migration_version",
        "migration_scope",
        "task_id",
        "agent_seed",
        "profile_id",
        "budget_config_compatibility",
        "source_budget_config_file_sha256",
        "destination_budget_config_file_sha256",
        "source_budget_pilot_id",
        "destination_budget_pilot_id",
        "source_aopen_profile_record_sha256",
        "destination_aopen_profile_record_sha256",
        "source_campaign_id",
        "source_campaign_content_sha256",
        "source_campaign_file_sha256",
        "source_block_content_sha256",
        "source_block_file_sha256",
        "source_failed_receipt_content_sha256",
        "source_failed_receipt_file_sha256",
        "source_block_evidence_root",
        "destination_campaign_id",
        "destination_campaign_content_sha256",
        "destination_campaign_file_sha256",
        "copied_stages",
        "files",
        "copied_files_root_sha256",
        "receipt_sha256",
    }
)
_OPERATIONAL_RECEIPT_FIELDS = frozenset(
    {
        "source_operational_artifacts",
        "source_operational_artifacts_root_sha256",
    }
)
_STAGE_LOCK_ARTIFACT_FIELDS = frozenset(
    {"kind", "relative_path", "file_sha256", "size_bytes", "mode"}
)
_PRIOR_RECEIPT_ARTIFACT_FIELDS = frozenset(
    {
        "kind",
        "relative_path",
        "file_sha256",
        "receipt_content_sha256",
        "migration_version",
        "migration_scope",
        "source_campaign_id",
        "destination_campaign_id",
        "destination_campaign_content_sha256",
        "size_bytes",
        "mode",
    }
)
_FORBIDDEN_CACHE_KEYS = frozenset(
    {
        "grade",
        "grade_record",
        "leaderboard",
        "metric_value",
        "outcome",
        "private_label",
        "private_labels",
        "private_score",
        "public_score",
        "score",
        "test_labels",
        "y_private",
        "y_test",
    }
)
_FORBIDDEN_RECEIPT_KEYS = frozenset(
    {
        "failed_arms",
        "grade",
        "leaderboard",
        "metric",
        "metric_value",
        "outcome",
        "private_score",
        "public_score",
        "score",
        "status",
        "successful_arms",
    }
)
_SECRET_TOKEN_RE = re.compile(
    r"(?i)(?:bearer\s+[A-Za-z0-9._~+/-]{12,}|\bsk_[A-Za-z0-9_-]{16,}|\bKGAT_[A-Za-z0-9]{16,})"
)
_CREDENTIAL_KEYS = frozenset(
    {"api_key", "authorization", "credential", "password", "secret", "token"}
)
_BUDGET_ROOT_FIELDS = frozenset(
    {
        "schema_version",
        "pilot_id",
        "global_max_inr",
        "unallocated_contingency_inr",
        "groups",
        "profiles",
    }
)
_BUDGET_PROFILE_FIELDS = frozenset(
    {
        "group",
        "max_attempts",
        "max_inr",
        "max_completion_tokens",
        "context_window_tokens",
    }
)


class PlannerCacheMigrationError(RuntimeError):
    """A planner cache cannot be migrated without weakening the protocol."""


@dataclasses.dataclass(frozen=True)
class MigrationSpec:
    source_campaign_root: Path
    destination_campaign_root: Path
    source_budget_config_path: Path
    destination_budget_config_path: Path
    task_id: str
    agent_seed: int
    destination_campaign_id: str
    expected_source_campaign_sha256: str
    expected_source_block_sha256: str
    expected_source_receipt_sha256: str
    expected_source_evidence_root: str
    expected_destination_campaign_sha256: str
    expected_source_budget_config_file_sha256: str
    expected_destination_budget_config_file_sha256: str
    expected_source_migration_receipt_file_sha256: str | None = None
    expected_source_migration_receipt_content_sha256: str | None = None

    def validate(self) -> None:
        if self.task_id not in TASK_IDS:
            raise PlannerCacheMigrationError("task is outside the locked JSMB-8 frame")
        if isinstance(self.agent_seed, bool) or self.agent_seed not in AGENT_SEEDS:
            raise PlannerCacheMigrationError("agent_seed must be one of 0, 1, or 2")
        if _CAMPAIGN_ID_RE.fullmatch(self.destination_campaign_id) is None:
            raise PlannerCacheMigrationError("destination campaign ID is invalid")
        for name in (
            "expected_source_campaign_sha256",
            "expected_source_block_sha256",
            "expected_source_receipt_sha256",
            "expected_source_evidence_root",
            "expected_destination_campaign_sha256",
            "expected_source_budget_config_file_sha256",
            "expected_destination_budget_config_file_sha256",
        ):
            _require_sha256(getattr(self, name), name)
        prior_pins = (
            self.expected_source_migration_receipt_file_sha256,
            self.expected_source_migration_receipt_content_sha256,
        )
        if (prior_pins[0] is None) != (prior_pins[1] is None):
            raise PlannerCacheMigrationError(
                "source migration receipt file/content pins must be supplied together"
            )
        for name, value in (
            (
                "expected_source_migration_receipt_file_sha256",
                prior_pins[0],
            ),
            (
                "expected_source_migration_receipt_content_sha256",
                prior_pins[1],
            ),
        ):
            if value is not None:
                _require_sha256(value, name)


@dataclasses.dataclass(frozen=True)
class MigrationResult:
    receipt_path: Path
    receipt_sha256: str
    copied_stages: tuple[str, ...]
    copied_files_root_sha256: str


@dataclasses.dataclass(frozen=True)
class _ValidatedCache:
    stage: str
    source_path: Path
    raw: bytes
    request_sha256: str
    response_sha256: str
    record_sha256: str
    file_sha256: str
    response: Mapping[str, Any]


@dataclasses.dataclass(frozen=True)
class _BudgetConfigBinding:
    source_file_sha256: str
    destination_file_sha256: str
    source_pilot_id: str
    destination_pilot_id: str
    profile_id: str
    source_profile_sha256: str
    destination_profile_sha256: str
    compatibility: str


@dataclasses.dataclass(frozen=True)
class _ValidatedSourceCache:
    caches: tuple[_ValidatedCache, ...]
    operational_artifacts: tuple[Mapping[str, Any], ...]


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise PlannerCacheMigrationError(f"{name} must be a lowercase SHA-256")
    return value


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _require_real_directory(path: Path, label: str) -> Path:
    absolute = _absolute(path)
    if not absolute.is_dir() or absolute.is_symlink():
        raise PlannerCacheMigrationError(f"{label} must be one real directory")
    if Path(os.path.realpath(absolute)) != absolute:
        raise PlannerCacheMigrationError(f"{label} may not traverse symlinks")
    return absolute


def _canonical_bytes(value: Any) -> bytes:
    try:
        return (canonical_json(value) + "\n").encode("utf-8")
    except Exception as exc:
        raise PlannerCacheMigrationError("artifact is not canonical JSON") from exc


def _content_sha256(value: Any) -> str:
    try:
        return sha256_json(value)
    except Exception as exc:
        raise PlannerCacheMigrationError("artifact content cannot be hashed") from exc


def _file_sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_canonical_object(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        raise PlannerCacheMigrationError(f"{label} is missing or unsafe")
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PlannerCacheMigrationError(f"{label} is unreadable or invalid") from exc
    if not isinstance(value, dict) or raw != _canonical_bytes(value):
        raise PlannerCacheMigrationError(f"{label} is not canonical JSON")
    if mode & 0o022:
        raise PlannerCacheMigrationError(f"{label} is group/world writable")
    return value, raw


def _require_real_file(path: Path, label: str) -> Path:
    absolute = _absolute(path)
    if not absolute.is_file() or absolute.is_symlink():
        raise PlannerCacheMigrationError(f"{label} is missing or unsafe")
    if Path(os.path.realpath(absolute)) != absolute:
        raise PlannerCacheMigrationError(f"{label} may not traverse symlinks")
    return absolute


def _positive_inr(value: Any, label: str) -> Decimal:
    if not isinstance(value, str):
        raise PlannerCacheMigrationError(f"{label} must be a canonical decimal string")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise PlannerCacheMigrationError(f"{label} is not a decimal INR value") from exc
    if not amount.is_finite() or amount <= 0:
        raise PlannerCacheMigrationError(f"{label} must be positive and finite")
    return amount


def _validate_budget_config_shape(config: Mapping[str, Any], label: str) -> None:
    if set(config) != _BUDGET_ROOT_FIELDS or config.get("schema_version") != 1:
        raise PlannerCacheMigrationError(f"{label} has an invalid root schema")
    if not isinstance(config.get("pilot_id"), str) or not config["pilot_id"]:
        raise PlannerCacheMigrationError(f"{label} has an invalid pilot ID")
    groups = config.get("groups")
    profiles = config.get("profiles")
    if not isinstance(groups, Mapping) or not groups:
        raise PlannerCacheMigrationError(f"{label} has invalid groups")
    if not isinstance(profiles, Mapping) or not profiles:
        raise PlannerCacheMigrationError(f"{label} has invalid profiles")

    group_caps: dict[str, Decimal] = {}
    for group_id, record in groups.items():
        if (
            not isinstance(group_id, str)
            or not group_id
            or not isinstance(record, Mapping)
            or set(record) != {"max_inr"}
        ):
            raise PlannerCacheMigrationError(f"{label} has an invalid group record")
        group_caps[group_id] = _positive_inr(
            record["max_inr"], f"{label} group {group_id} max_inr"
        )

    allocations = {group_id: Decimal("0") for group_id in group_caps}
    for identifier, record in profiles.items():
        if (
            not isinstance(identifier, str)
            or _PROFILE_ID_RE.fullmatch(identifier) is None
            or not isinstance(record, Mapping)
            or set(record) != _BUDGET_PROFILE_FIELDS
        ):
            raise PlannerCacheMigrationError(f"{label} has an invalid profile record")
        group_id = record.get("group")
        if group_id not in group_caps:
            raise PlannerCacheMigrationError(
                f"{label} profile {identifier} has an invalid group"
            )
        for field in (
            "max_attempts",
            "max_completion_tokens",
            "context_window_tokens",
        ):
            item = record.get(field)
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                raise PlannerCacheMigrationError(
                    f"{label} profile {identifier} has invalid {field}"
                )
        allocations[str(group_id)] += _positive_inr(
            record.get("max_inr"), f"{label} profile {identifier} max_inr"
        )

    for group_id, allocated in allocations.items():
        if allocated > group_caps[group_id]:
            raise PlannerCacheMigrationError(
                f"{label} over-allocates budget group {group_id}"
            )
    global_cap = _positive_inr(config.get("global_max_inr"), f"{label} global_max_inr")
    contingency = _positive_inr(
        config.get("unallocated_contingency_inr"),
        f"{label} unallocated_contingency_inr",
    )
    if sum(group_caps.values(), Decimal("0")) + contingency != global_cap:
        raise PlannerCacheMigrationError(
            f"{label} group caps and contingency do not equal the global cap"
        )


def _aopen_profile_record(
    config: Mapping[str, Any],
    *,
    expected_profile_id: str,
    label: str,
) -> dict[str, Any]:
    profiles = config.get("profiles")
    if not isinstance(profiles, Mapping) or expected_profile_id not in profiles:
        raise PlannerCacheMigrationError(
            f"{label} does not contain the unchanged A-open profile ID"
        )
    record = profiles[expected_profile_id]
    if (
        not isinstance(record, Mapping)
        or set(record) != _BUDGET_PROFILE_FIELDS
        or record.get("group") != "a_open"
    ):
        raise PlannerCacheMigrationError(f"{label} A-open profile is invalid")
    return dict(record)


def _verify_budget_config_pair(
    source_campaign: Mapping[str, Any],
    destination_campaign: Mapping[str, Any],
    spec: MigrationSpec,
) -> _BudgetConfigBinding:
    source_path = _require_real_file(
        spec.source_budget_config_path, "source budget config"
    )
    destination_path = _require_real_file(
        spec.destination_budget_config_path, "destination budget config"
    )
    source_config, source_raw = _read_canonical_object(
        source_path, "source budget config"
    )
    destination_config, destination_raw = _read_canonical_object(
        destination_path, "destination budget config"
    )
    _validate_budget_config_shape(source_config, "source budget config")
    _validate_budget_config_shape(destination_config, "destination budget config")

    source_file_sha = _file_sha256_bytes(source_raw)
    destination_file_sha = _file_sha256_bytes(destination_raw)
    if source_file_sha != spec.expected_source_budget_config_file_sha256:
        raise PlannerCacheMigrationError("source budget config differs from its file pin")
    if destination_file_sha != spec.expected_destination_budget_config_file_sha256:
        raise PlannerCacheMigrationError(
            "destination budget config differs from its file pin"
        )
    source_campaign_sha = _require_sha256(
        source_campaign.get("budget_config_sha256"),
        "source campaign budget_config_sha256",
    )
    destination_campaign_sha = _require_sha256(
        destination_campaign.get("budget_config_sha256"),
        "destination campaign budget_config_sha256",
    )
    if source_file_sha != source_campaign_sha:
        raise PlannerCacheMigrationError(
            "source budget config file hash differs from its campaign binding"
        )
    if destination_file_sha != destination_campaign_sha:
        raise PlannerCacheMigrationError(
            "destination budget config file hash differs from its campaign binding"
        )

    expected_profile = profile_id("aopen", spec.task_id, spec.agent_seed)
    source_profile = _aopen_profile_record(
        source_config,
        expected_profile_id=expected_profile,
        label="source budget config",
    )
    destination_profile = _aopen_profile_record(
        destination_config,
        expected_profile_id=expected_profile,
        label="destination budget config",
    )
    source_profile_raw = _canonical_bytes(source_profile)
    destination_profile_raw = _canonical_bytes(destination_profile)
    if source_file_sha == destination_file_sha:
        if source_raw != destination_raw:
            raise PlannerCacheMigrationError(
                "equal budget config hashes do not identify byte-equal files"
            )
        compatibility = "identical_budget_config"
    else:
        if source_profile_raw != destination_profile_raw:
            raise PlannerCacheMigrationError(
                "A-open profile drifted across budget configurations"
            )
        compatibility = "identical_aopen_profile"

    source_profile_sha = _file_sha256_bytes(source_profile_raw)
    destination_profile_sha = _file_sha256_bytes(destination_profile_raw)
    if source_profile_sha != destination_profile_sha:
        raise PlannerCacheMigrationError(
            "A-open profile canonical hash drifted across budget configurations"
        )
    return _BudgetConfigBinding(
        source_file_sha256=source_file_sha,
        destination_file_sha256=destination_file_sha,
        source_pilot_id=str(source_config["pilot_id"]),
        destination_pilot_id=str(destination_config["pilot_id"]),
        profile_id=expected_profile,
        source_profile_sha256=source_profile_sha,
        destination_profile_sha256=destination_profile_sha,
        compatibility=compatibility,
    )


def _reject_cache_content(value: Any, path: str = "cache") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if (
                normalized in _FORBIDDEN_CACHE_KEYS
                or "private" in normalized
                or normalized in _CREDENTIAL_KEYS
            ):
                raise PlannerCacheMigrationError(
                    f"planner cache contains forbidden content at {path}.{key}"
                )
            _reject_cache_content(child, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_cache_content(child, f"{path}[{index}]")
        return
    if isinstance(value, str) and _SECRET_TOKEN_RE.search(value):
        raise PlannerCacheMigrationError(
            f"planner cache resembles credential material at {path}"
        )


def _assert_receipt_has_no_outcome_fields(value: Any, path: str = "receipt") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if (
                normalized in _FORBIDDEN_RECEIPT_KEYS
                or "private" in normalized
                or "public" in normalized
                or "outcome" in normalized
            ):
                raise PlannerCacheMigrationError(
                    f"migration receipt contains an outcome-shaped field at {path}.{key}"
                )
            _assert_receipt_has_no_outcome_fields(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_receipt_has_no_outcome_fields(child, f"{path}[{index}]")


def _locked_task_context(task_id: str, threads: int) -> TaskContext:
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 8:
        raise PlannerCacheMigrationError("source planner thread count is invalid")
    spec = get_task_spec(task_id)
    if spec.submission_family in {"binary", "multiclass", "multilabel"}:
        if spec.modality == "text":
            modality = "text_classification"
        elif spec.modality == "image_classification":
            modality = "image_feature_classification"
        else:
            modality = "tabular"
        target = "classification"
    elif spec.submission_family == "regression":
        modality, target = "tabular", "regression"
    elif spec.submission_family == "image_to_image":
        modality, target = "image_denoising", "regression"
    elif spec.submission_family == "seq2seq":
        modality, target = "token_normalization", "sequence"
    else:  # pragma: no cover - the locked frame closes this set.
        raise PlannerCacheMigrationError("locked task has no A-open context mapping")
    return TaskContext(
        task_id=task_id,
        modality_family=modality,
        target_kind=target,
        metric=spec.metric_name,
        metric_direction=spec.metric_direction,
        max_threads=threads,
    )


def _verify_campaign_pair(
    source: Mapping[str, Any],
    destination: Mapping[str, Any],
    block: Mapping[str, Any],
    spec: MigrationSpec,
) -> tuple[str, int]:
    source_id = source.get("campaign_id")
    if not isinstance(source_id, str) or _CAMPAIGN_ID_RE.fullmatch(source_id) is None:
        raise PlannerCacheMigrationError("source campaign ID is invalid")
    if source_id == spec.destination_campaign_id:
        raise PlannerCacheMigrationError("migration requires a new campaign ID")
    if destination.get("campaign_id") != spec.destination_campaign_id:
        raise PlannerCacheMigrationError("destination campaign ID does not match its pin")
    for label, campaign in (("source", source), ("destination", destination)):
        if (
            campaign.get("schema_version") != SCHEMA_VERSION
            or campaign.get("planner_mode") != "manager_designer"
            or campaign.get("private_data_on_gpu") is not False
            or spec.task_id not in campaign.get("tasks", [])
            or spec.agent_seed not in campaign.get("agent_seeds", [])
        ):
            raise PlannerCacheMigrationError(f"{label} campaign planning frame is invalid")
    if source.get("producer_identity") != destination.get("producer_identity"):
        raise PlannerCacheMigrationError("A-open producer identity changed across campaigns")
    source_task_hashes = source.get("task_hashes")
    destination_task_hashes = destination.get("task_hashes")
    if (
        not isinstance(source_task_hashes, Mapping)
        or not isinstance(destination_task_hashes, Mapping)
        or source_task_hashes.get(spec.task_id) != destination_task_hashes.get(spec.task_id)
        or source_task_hashes.get(spec.task_id) != block.get("task_hashes")
    ):
        raise PlannerCacheMigrationError("task/rules hashes changed across campaigns")
    threads = block.get("threads")
    if (
        isinstance(threads, bool)
        or not isinstance(threads, int)
        or not 1 <= threads <= 8
        or source.get("threads_per_process") != threads
        or destination.get("threads_per_process") != threads
    ):
        raise PlannerCacheMigrationError("planner thread count changed across campaigns")
    expected_profile = profile_id("aopen", spec.task_id, spec.agent_seed)
    if (
        block.get("schema_version") != SCHEMA_VERSION
        or block.get("campaign_id") != source_id
        or block.get("task_id") != spec.task_id
        or block.get("agent_seed") != spec.agent_seed
        or block.get("aopen_profile_id") != expected_profile
        or block.get("planner_paid_call_ceiling") != 2
        or block.get("private_data_on_gpu") is not False
    ):
        raise PlannerCacheMigrationError("source campaign block identity is invalid")
    return source_id, threads


def _verify_failed_receipt(
    receipt: Mapping[str, Any],
    block: Mapping[str, Any],
    expected_receipt_sha256: str,
    expected_evidence_root: str,
    block_root: Path,
) -> None:
    unsigned = dict(receipt)
    recorded = unsigned.pop("receipt_sha256", None)
    if recorded != _content_sha256(unsigned) or recorded != expected_receipt_sha256:
        raise PlannerCacheMigrationError("source failed receipt hash is invalid")
    if receipt.get("status") != "failed":
        raise PlannerCacheMigrationError("source block is not a terminal failed block")
    if any(receipt.get(key) != value for key, value in block.items()):
        raise PlannerCacheMigrationError("source failed receipt is not bound to its block")
    if receipt.get("block_evidence_root") != expected_evidence_root:
        raise PlannerCacheMigrationError("source receipt evidence root differs from its pin")
    try:
        computed = _block_evidence_root(block_root)
    except Exception as exc:
        raise PlannerCacheMigrationError("source block evidence failed verification") from exc
    if computed != expected_evidence_root:
        raise PlannerCacheMigrationError("source block evidence root changed")


def _stage_json(
    stage_root: Path, stage: str
) -> tuple[Path | None, Mapping[str, Any] | None]:
    if not stage_root.exists():
        return None, None
    _require_real_directory(stage_root, f"source {stage} cache directory")
    if stat.S_IMODE(stage_root.stat().st_mode) & 0o022:
        raise PlannerCacheMigrationError(
            f"source {stage} cache directory is group/world writable"
        )
    json_files: list[Path] = []
    lock_artifact: Mapping[str, Any] | None = None
    for entry in stage_root.iterdir():
        if entry.name == ".lock":
            if entry.is_symlink() or not entry.is_file():
                raise PlannerCacheMigrationError(f"source {stage} lock is unsafe")
            try:
                metadata = entry.stat()
                mode = stat.S_IMODE(metadata.st_mode)
                raw = entry.read_bytes()
            except OSError as exc:
                raise PlannerCacheMigrationError(
                    f"source {stage} lock is unreadable"
                ) from exc
            if mode != 0o600 or metadata.st_nlink != 1 or raw:
                raise PlannerCacheMigrationError(
                    f"source {stage} lock has unsafe mode or content"
                )
            lock_artifact = {
                "kind": "stage_lock",
                "relative_path": f"{stage}/.lock",
                "file_sha256": _EMPTY_FILE_SHA256,
                "size_bytes": 0,
                "mode": "0600",
            }
            continue
        if entry.is_symlink() or not entry.is_file() or entry.suffix != ".json":
            raise PlannerCacheMigrationError(f"source {stage} cache has an unexpected entry")
        json_files.append(entry)
    if len(json_files) != 1:
        raise PlannerCacheMigrationError(
            f"source {stage} cache must contain exactly one JSON record"
        )
    return json_files[0], lock_artifact


def _validate_operational_artifact_records(value: Any, label: str) -> None:
    if not isinstance(value, list):
        raise PlannerCacheMigrationError(f"{label} must be one list")
    paths: list[str] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise PlannerCacheMigrationError(f"{label} has a non-object record")
        kind = item.get("kind")
        if kind == "stage_lock":
            if (
                set(item) != _STAGE_LOCK_ARTIFACT_FIELDS
                or item.get("relative_path")
                not in {"manager/.lock", "designer/.lock"}
                or item.get("file_sha256") != _EMPTY_FILE_SHA256
                or item.get("size_bytes") != 0
                or item.get("mode") != "0600"
            ):
                raise PlannerCacheMigrationError(
                    f"{label} has an invalid stage-lock record"
                )
        elif kind == "prior_migration_receipt":
            if (
                set(item) != _PRIOR_RECEIPT_ARTIFACT_FIELDS
                or item.get("relative_path") != "migration_receipt.json"
                or item.get("migration_version")
                not in {_LEGACY_MIGRATION_VERSION, MIGRATION_VERSION}
                or item.get("migration_scope") != MIGRATION_SCOPE
                or item.get("mode") != "0400"
                or isinstance(item.get("size_bytes"), bool)
                or not isinstance(item.get("size_bytes"), int)
                or item["size_bytes"] <= 0
            ):
                raise PlannerCacheMigrationError(
                    f"{label} has an invalid prior-receipt record"
                )
            for key in (
                "file_sha256",
                "receipt_content_sha256",
                "destination_campaign_content_sha256",
            ):
                _require_sha256(item.get(key), f"{label} {key}")
            for key in ("source_campaign_id", "destination_campaign_id"):
                identity = item.get(key)
                if not isinstance(identity, str) or _CAMPAIGN_ID_RE.fullmatch(identity) is None:
                    raise PlannerCacheMigrationError(
                        f"{label} has an invalid campaign identity"
                    )
        else:
            raise PlannerCacheMigrationError(f"{label} has an unknown artifact kind")
        path = item.get("relative_path")
        if not isinstance(path, str):  # covered above; keeps sorting type-safe.
            raise PlannerCacheMigrationError(f"{label} has an invalid path")
        paths.append(path)
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise PlannerCacheMigrationError(
            f"{label} paths must be unique and canonically sorted"
        )


def _validate_prior_migration_receipt(
    path: Path,
    *,
    caches: Sequence[_ValidatedCache],
    task_id: str,
    agent_seed: int,
    source_campaign_id: str,
    source_campaign_content_sha256: str,
    source_campaign_file_sha256: str,
    budget_binding: _BudgetConfigBinding,
    expected_file_sha256: str,
    expected_content_sha256: str,
) -> Mapping[str, Any]:
    receipt, raw = _read_canonical_object(path, "source migration receipt")
    metadata = path.stat()
    mode = stat.S_IMODE(metadata.st_mode)
    if mode != 0o400 or metadata.st_nlink != 1:
        raise PlannerCacheMigrationError(
            "source migration receipt has an unsafe or noncanonical mode"
        )
    file_sha256 = _file_sha256_bytes(raw)
    if file_sha256 != expected_file_sha256:
        raise PlannerCacheMigrationError(
            "source migration receipt differs from its caller file pin"
        )
    version = receipt.get("migration_version")
    fields = set(receipt)
    expected_fields = (
        _BASE_MIGRATION_RECEIPT_FIELDS
        if version == _LEGACY_MIGRATION_VERSION
        else _BASE_MIGRATION_RECEIPT_FIELDS | _OPERATIONAL_RECEIPT_FIELDS
    )
    if version not in {_LEGACY_MIGRATION_VERSION, MIGRATION_VERSION} or fields != expected_fields:
        raise PlannerCacheMigrationError("source migration receipt schema changed")
    unsigned = dict(receipt)
    recorded = unsigned.pop("receipt_sha256", None)
    if recorded != _content_sha256(unsigned) or recorded != expected_content_sha256:
        raise PlannerCacheMigrationError("source migration receipt self-hash is invalid")
    _assert_receipt_has_no_outcome_fields(receipt)
    _reject_cache_content(receipt, "source migration receipt")
    for key, value in receipt.items():
        if key.endswith("_sha256"):
            _require_sha256(value, f"source migration receipt {key}")

    expected_profile = profile_id("aopen", task_id, agent_seed)
    if (
        receipt.get("schema_version") != SCHEMA_VERSION
        or receipt.get("migration_scope") != MIGRATION_SCOPE
        or receipt.get("task_id") != task_id
        or receipt.get("agent_seed") != agent_seed
        or receipt.get("profile_id") != expected_profile
        or receipt.get("destination_campaign_id") != source_campaign_id
        or receipt.get("destination_campaign_content_sha256")
        != source_campaign_content_sha256
        or receipt.get("destination_campaign_file_sha256")
        != source_campaign_file_sha256
        or receipt.get("destination_budget_config_file_sha256")
        != budget_binding.source_file_sha256
        or receipt.get("destination_budget_pilot_id")
        != budget_binding.source_pilot_id
        or receipt.get("destination_aopen_profile_record_sha256")
        != budget_binding.source_profile_sha256
    ):
        raise PlannerCacheMigrationError(
            "source migration receipt is not bound to this source campaign"
        )
    if receipt.get("budget_config_compatibility") not in {
        "identical_budget_config",
        "identical_aopen_profile",
    }:
        raise PlannerCacheMigrationError(
            "source migration receipt budget compatibility is invalid"
        )
    for key in (
        "source_budget_pilot_id",
        "destination_budget_pilot_id",
        "source_campaign_id",
        "destination_campaign_id",
    ):
        if not isinstance(receipt.get(key), str) or not receipt[key]:
            raise PlannerCacheMigrationError(
                "source migration receipt has an invalid identity"
            )

    copied_stages = [cache.stage for cache in caches]
    files = receipt.get("files")
    if receipt.get("copied_stages") != copied_stages or not isinstance(files, list):
        raise PlannerCacheMigrationError(
            "source migration receipt copied-stage binding changed"
        )
    if len(files) != len(caches):
        raise PlannerCacheMigrationError(
            "source migration receipt copied-file count changed"
        )
    for item, cache in zip(files, caches, strict=True):
        if not isinstance(item, Mapping) or set(item) != _COPIED_FILE_FIELDS:
            raise PlannerCacheMigrationError(
                "source migration receipt copied-file schema changed"
            )
        for key, value in item.items():
            if key.endswith("_sha256"):
                _require_sha256(value, f"source migration receipt file {key}")
        if (
            item.get("stage") != cache.stage
            or item.get("relative_path")
            != f"{cache.stage}/{cache.source_path.name}"
            or item.get("request_sha256") != cache.request_sha256
            or item.get("response_sha256") != cache.response_sha256
            or item.get("record_sha256") != cache.record_sha256
            or item.get("destination_file_sha256") != cache.file_sha256
            or item.get("source_file_sha256") != cache.file_sha256
        ):
            raise PlannerCacheMigrationError(
                "source migration receipt copied-file identity changed"
            )
    if receipt.get("copied_files_root_sha256") != _content_sha256(files):
        raise PlannerCacheMigrationError(
            "source migration receipt copied-files root is invalid"
        )

    if version == MIGRATION_VERSION:
        prior_artifacts = receipt.get("source_operational_artifacts")
        _validate_operational_artifact_records(
            prior_artifacts, "source migration receipt operational artifacts"
        )
        if receipt.get(
            "source_operational_artifacts_root_sha256"
        ) != _content_sha256(prior_artifacts):
            raise PlannerCacheMigrationError(
                "source migration receipt operational-artifact root is invalid"
            )

    return {
        "kind": "prior_migration_receipt",
        "relative_path": "migration_receipt.json",
        "file_sha256": file_sha256,
        "receipt_content_sha256": str(recorded),
        "migration_version": str(version),
        "migration_scope": MIGRATION_SCOPE,
        "source_campaign_id": str(receipt["source_campaign_id"]),
        "destination_campaign_id": str(receipt["destination_campaign_id"]),
        "destination_campaign_content_sha256": str(
            receipt["destination_campaign_content_sha256"]
        ),
        "size_bytes": len(raw),
        "mode": "0400",
    }


def _validate_cache_record(
    path: Path,
    *,
    stage: str,
    task_id: str,
    agent_seed: int,
    expected_profile: str,
    expected_request_sha256: str,
) -> _ValidatedCache:
    record, raw = _read_canonical_object(path, f"source {stage} cache")
    _reject_cache_content(record)
    if set(record) != _CACHE_FIELDS:
        raise PlannerCacheMigrationError(f"source {stage} cache schema changed")
    response = record.get("response")
    unsigned = dict(record)
    record_sha = unsigned.pop("record_sha256", None)
    if (
        record.get("schema_version") != SCHEMA_VERSION
        or record.get("cache_version") != PLANNER_CACHE_VERSION
        or record.get("task_id") != task_id
        or record.get("agent_seed") != agent_seed
        or record.get("stage") != stage
        or record.get("profile_id") != expected_profile
        or record.get("request_sha256") != expected_request_sha256
        or path.name != f"{expected_request_sha256}.json"
        or not isinstance(response, Mapping)
        or record.get("response_sha256") != _content_sha256(response)
        or record_sha != _content_sha256(unsigned)
    ):
        raise PlannerCacheMigrationError(
            f"source {stage} cache failed identity/content verification"
        )
    return _ValidatedCache(
        stage=stage,
        source_path=path,
        raw=raw,
        request_sha256=expected_request_sha256,
        response_sha256=str(record["response_sha256"]),
        record_sha256=str(record_sha),
        file_sha256=_file_sha256_bytes(raw),
        response=dict(response),
    )


def _validate_source_cache(
    source_root: Path,
    *,
    task_id: str,
    agent_seed: int,
    threads: int,
    source_campaign_id: str,
    source_campaign_content_sha256: str,
    source_campaign_file_sha256: str,
    budget_binding: _BudgetConfigBinding,
    expected_prior_receipt_file_sha256: str | None,
    expected_prior_receipt_content_sha256: str | None,
) -> _ValidatedSourceCache:
    cache_root = (
        source_root
        / "planning_cache"
        / task_id
        / f"agent-seed-{agent_seed}"
    )
    _require_real_directory(cache_root, "source planning cache root")
    if stat.S_IMODE(cache_root.stat().st_mode) & 0o022:
        raise PlannerCacheMigrationError(
            "source planning cache root is group/world writable"
        )
    allowed_root_entries = set(_CACHE_STAGES) | {"migration_receipt.json"}
    unexpected = sorted(
        entry.name
        for entry in cache_root.iterdir()
        if entry.name not in allowed_root_entries
    )
    if unexpected:
        raise PlannerCacheMigrationError("source planning cache has unexpected entries")
    prior_receipt_path = cache_root / "migration_receipt.json"
    if prior_receipt_path.exists() and (
        prior_receipt_path.is_symlink() or not prior_receipt_path.is_file()
    ):
        raise PlannerCacheMigrationError("source migration receipt is unsafe")
    if prior_receipt_path.exists() and (
        expected_prior_receipt_file_sha256 is None
        or expected_prior_receipt_content_sha256 is None
    ):
        raise PlannerCacheMigrationError(
            "source migration receipt exists but is not caller-pinned"
        )
    if not prior_receipt_path.exists() and (
        expected_prior_receipt_file_sha256 is not None
        or expected_prior_receipt_content_sha256 is not None
    ):
        raise PlannerCacheMigrationError(
            "caller pinned a source migration receipt that is absent"
        )

    manager_path, manager_lock = _stage_json(cache_root / "manager", "manager")
    designer_path, designer_lock = _stage_json(cache_root / "designer", "designer")
    if manager_path is None:
        raise PlannerCacheMigrationError("source planning cache lacks its manager record")
    if designer_path is not None and manager_path is None:  # defensive clarity
        raise PlannerCacheMigrationError("designer cache cannot exist without manager cache")

    context = _locked_task_context(task_id, threads)
    _, manager_request_sha = _sarvam_forward_body(
        build_manager_request(context, agent_seed)
    )
    expected_profile = profile_id("aopen", task_id, agent_seed)
    manager_cache = _validate_cache_record(
        manager_path,
        stage="manager",
        task_id=task_id,
        agent_seed=agent_seed,
        expected_profile=expected_profile,
        expected_request_sha256=manager_request_sha,
    )
    try:
        manager = parse_manager_response(
            manager_cache.response,
            expected_task=context,
            expected_seed=agent_seed,
        )
    except Exception as exc:
        raise PlannerCacheMigrationError("source manager response is not compiler-valid") from exc
    result = [manager_cache]
    if designer_path is not None:
        _, designer_request_sha = _sarvam_forward_body(
            build_designer_request(context, manager, agent_seed)
        )
        designer_cache = _validate_cache_record(
            designer_path,
            stage="designer",
            task_id=task_id,
            agent_seed=agent_seed,
            expected_profile=expected_profile,
            expected_request_sha256=designer_request_sha,
        )
        try:
            parse_designer_response(
                designer_cache.response,
                expected_task=context,
                expected_manager=manager,
            )
        except Exception as exc:
            raise PlannerCacheMigrationError(
                "source designer response is not compiler-valid"
            ) from exc
        result.append(designer_cache)
    caches = tuple(result)
    operational_artifacts: list[Mapping[str, Any]] = [
        artifact
        for artifact in (manager_lock, designer_lock)
        if artifact is not None
    ]
    if prior_receipt_path.exists():
        operational_artifacts.append(
            _validate_prior_migration_receipt(
                prior_receipt_path,
                caches=caches,
                task_id=task_id,
                agent_seed=agent_seed,
                source_campaign_id=source_campaign_id,
                source_campaign_content_sha256=source_campaign_content_sha256,
                source_campaign_file_sha256=source_campaign_file_sha256,
                budget_binding=budget_binding,
                expected_file_sha256=str(expected_prior_receipt_file_sha256),
                expected_content_sha256=str(expected_prior_receipt_content_sha256),
            )
        )
    operational_artifacts.sort(key=lambda item: str(item["relative_path"]))
    _validate_operational_artifact_records(
        operational_artifacts, "source operational artifacts"
    )
    return _ValidatedSourceCache(
        caches=caches,
        operational_artifacts=tuple(operational_artifacts),
    )


def _ensure_parent_chain(destination_root: Path, task_id: str) -> Path:
    planning = destination_root / "planning_cache"
    task = planning / task_id
    for path in (planning, task):
        if path.exists():
            _require_real_directory(path, "destination cache parent")
            if stat.S_IMODE(path.stat().st_mode) & 0o022:
                raise PlannerCacheMigrationError(
                    "destination cache parent is group/world writable"
                )
        else:
            path.mkdir(mode=0o700)
            os.chmod(path, 0o700)
    return task


def _exclusive_write(path: Path, raw: bytes, mode: int = 0o400) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor: int | None = None
    try:
        descriptor = os.open(path, flags, mode)
        view = memoryview(raw)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("short exclusive write")
            view = view[written:]
        os.fsync(descriptor)
        os.fchmod(descriptor, mode)
    except FileExistsError as exc:
        raise PlannerCacheMigrationError(
            f"destination artifact already exists: {path.name}"
        ) from exc
    except OSError as exc:
        raise PlannerCacheMigrationError(
            f"destination artifact could not be created: {path.name}"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _directory_fsync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def migrate_planner_cache(spec: MigrationSpec) -> MigrationResult:
    """Validate and exclusively copy one source block's paid planner cache."""

    spec.validate()
    source_root = _require_real_directory(spec.source_campaign_root, "source campaign root")
    destination_root = _require_real_directory(
        spec.destination_campaign_root, "destination campaign root"
    )
    if source_root == destination_root:
        raise PlannerCacheMigrationError("source and destination campaigns must differ")

    source_campaign, source_campaign_raw = _read_canonical_object(
        source_root / "campaign.json", "source campaign"
    )
    destination_campaign, destination_campaign_raw = _read_canonical_object(
        destination_root / "campaign.json", "destination campaign"
    )
    source_campaign_sha = _content_sha256(source_campaign)
    destination_campaign_sha = _content_sha256(destination_campaign)
    if source_campaign_sha != spec.expected_source_campaign_sha256:
        raise PlannerCacheMigrationError("source campaign content differs from its pin")
    if destination_campaign_sha != spec.expected_destination_campaign_sha256:
        raise PlannerCacheMigrationError("destination campaign content differs from its pin")
    budget_binding = _verify_budget_config_pair(
        source_campaign,
        destination_campaign,
        spec,
    )

    source_block_root = _require_real_directory(
        source_root / spec.task_id / f"agent-seed-{spec.agent_seed}",
        "source campaign block root",
    )
    block, block_raw = _read_canonical_object(
        source_block_root / "campaign_block.json", "source campaign block"
    )
    receipt, receipt_raw = _read_canonical_object(
        source_block_root / "campaign_receipt.json", "source failed receipt"
    )
    block_sha = _content_sha256(block)
    if block_sha != spec.expected_source_block_sha256:
        raise PlannerCacheMigrationError("source campaign block differs from its pin")
    source_campaign_id, threads = _verify_campaign_pair(
        source_campaign, destination_campaign, block, spec
    )
    _verify_failed_receipt(
        receipt,
        block,
        spec.expected_source_receipt_sha256,
        spec.expected_source_evidence_root,
        source_block_root,
    )

    # A destination campaign must be scientifically fresh.  The campaign
    # manifest itself is allowed; block evidence and planner cache are not.
    destination_block_root = (
        destination_root / spec.task_id / f"agent-seed-{spec.agent_seed}"
    )
    destination_seed_root = (
        destination_root
        / "planning_cache"
        / spec.task_id
        / f"agent-seed-{spec.agent_seed}"
    )
    if destination_block_root.exists() or destination_seed_root.exists():
        raise PlannerCacheMigrationError(
            "destination campaign already contains this block or planner cache"
        )

    source_cache = _validate_source_cache(
        source_root,
        task_id=spec.task_id,
        agent_seed=spec.agent_seed,
        threads=threads,
        source_campaign_id=source_campaign_id,
        source_campaign_content_sha256=source_campaign_sha,
        source_campaign_file_sha256=_file_sha256_bytes(source_campaign_raw),
        budget_binding=budget_binding,
        expected_prior_receipt_file_sha256=(
            spec.expected_source_migration_receipt_file_sha256
        ),
        expected_prior_receipt_content_sha256=(
            spec.expected_source_migration_receipt_content_sha256
        ),
    )
    caches = source_cache.caches
    task_parent = _ensure_parent_chain(destination_root, spec.task_id)
    try:
        destination_seed_root.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise PlannerCacheMigrationError(
            "destination planner cache was created concurrently"
        ) from exc

    copied_records: list[dict[str, Any]] = []
    try:
        for cache in caches:
            stage_root = destination_seed_root / cache.stage
            stage_root.mkdir(mode=0o700)
            target = stage_root / cache.source_path.name
            _exclusive_write(target, cache.raw)
            destination_file_sha = _file_sha256_bytes(target.read_bytes())
            if destination_file_sha != cache.file_sha256:
                raise PlannerCacheMigrationError(
                    f"destination {cache.stage} cache is not byte-exact"
                )
            copied_records.append(
                {
                    "stage": cache.stage,
                    "relative_path": f"{cache.stage}/{target.name}",
                    "request_sha256": cache.request_sha256,
                    "response_sha256": cache.response_sha256,
                    "record_sha256": cache.record_sha256,
                    "source_file_sha256": cache.file_sha256,
                    "destination_file_sha256": destination_file_sha,
                }
            )
            _directory_fsync(stage_root)

        copied_root = _content_sha256(copied_records)
        receipt_body: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "migration_version": MIGRATION_VERSION,
            "migration_scope": MIGRATION_SCOPE,
            "task_id": spec.task_id,
            "agent_seed": spec.agent_seed,
            "profile_id": budget_binding.profile_id,
            "budget_config_compatibility": budget_binding.compatibility,
            "source_budget_config_file_sha256": (
                budget_binding.source_file_sha256
            ),
            "destination_budget_config_file_sha256": (
                budget_binding.destination_file_sha256
            ),
            "source_budget_pilot_id": budget_binding.source_pilot_id,
            "destination_budget_pilot_id": budget_binding.destination_pilot_id,
            "source_aopen_profile_record_sha256": (
                budget_binding.source_profile_sha256
            ),
            "destination_aopen_profile_record_sha256": (
                budget_binding.destination_profile_sha256
            ),
            "source_campaign_id": source_campaign_id,
            "source_campaign_content_sha256": source_campaign_sha,
            "source_campaign_file_sha256": _file_sha256_bytes(source_campaign_raw),
            "source_block_content_sha256": block_sha,
            "source_block_file_sha256": _file_sha256_bytes(block_raw),
            "source_failed_receipt_content_sha256": spec.expected_source_receipt_sha256,
            "source_failed_receipt_file_sha256": _file_sha256_bytes(receipt_raw),
            "source_block_evidence_root": spec.expected_source_evidence_root,
            "destination_campaign_id": spec.destination_campaign_id,
            "destination_campaign_content_sha256": destination_campaign_sha,
            "destination_campaign_file_sha256": _file_sha256_bytes(
                destination_campaign_raw
            ),
            "copied_stages": [cache.stage for cache in caches],
            "files": copied_records,
            "copied_files_root_sha256": copied_root,
            "source_operational_artifacts": [
                dict(record) for record in source_cache.operational_artifacts
            ],
            "source_operational_artifacts_root_sha256": _content_sha256(
                source_cache.operational_artifacts
            ),
        }
        _assert_receipt_has_no_outcome_fields(receipt_body)
        receipt_body["receipt_sha256"] = _content_sha256(receipt_body)
        receipt_path = destination_seed_root / "migration_receipt.json"
        _exclusive_write(receipt_path, _canonical_bytes(receipt_body))
        _directory_fsync(destination_seed_root)
        _directory_fsync(task_parent)
    except Exception:
        # The seed root was created exclusively by this invocation.  Removing
        # it on failure cannot delete pre-existing work and prevents a partial
        # cache from being mistaken for a valid migration.
        with contextlib.suppress(OSError):
            shutil.rmtree(destination_seed_root)
        raise

    return MigrationResult(
        receipt_path=receipt_path,
        receipt_sha256=str(receipt_body["receipt_sha256"]),
        copied_stages=tuple(cache.stage for cache in caches),
        copied_files_root_sha256=copied_root,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-campaign-root", type=Path, required=True)
    parser.add_argument("--destination-campaign-root", type=Path, required=True)
    parser.add_argument("--source-budget-config", type=Path, required=True)
    parser.add_argument("--destination-budget-config", type=Path, required=True)
    parser.add_argument("--task-id", choices=TASK_IDS, required=True)
    parser.add_argument("--agent-seed", type=int, choices=AGENT_SEEDS, required=True)
    parser.add_argument("--destination-campaign-id", required=True)
    parser.add_argument("--expected-source-campaign-sha256", required=True)
    parser.add_argument("--expected-source-block-sha256", required=True)
    parser.add_argument("--expected-source-receipt-sha256", required=True)
    parser.add_argument("--expected-source-evidence-root", required=True)
    parser.add_argument("--expected-destination-campaign-sha256", required=True)
    parser.add_argument("--expected-source-budget-config-file-sha256", required=True)
    parser.add_argument(
        "--expected-destination-budget-config-file-sha256", required=True
    )
    parser.add_argument("--expected-source-migration-receipt-file-sha256")
    parser.add_argument("--expected-source-migration-receipt-content-sha256")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = migrate_planner_cache(
            MigrationSpec(
                source_campaign_root=args.source_campaign_root,
                destination_campaign_root=args.destination_campaign_root,
                source_budget_config_path=args.source_budget_config,
                destination_budget_config_path=args.destination_budget_config,
                task_id=args.task_id,
                agent_seed=args.agent_seed,
                destination_campaign_id=args.destination_campaign_id,
                expected_source_campaign_sha256=args.expected_source_campaign_sha256,
                expected_source_block_sha256=args.expected_source_block_sha256,
                expected_source_receipt_sha256=args.expected_source_receipt_sha256,
                expected_source_evidence_root=args.expected_source_evidence_root,
                expected_destination_campaign_sha256=(
                    args.expected_destination_campaign_sha256
                ),
                expected_source_budget_config_file_sha256=(
                    args.expected_source_budget_config_file_sha256
                ),
                expected_destination_budget_config_file_sha256=(
                    args.expected_destination_budget_config_file_sha256
                ),
                expected_source_migration_receipt_file_sha256=(
                    args.expected_source_migration_receipt_file_sha256
                ),
                expected_source_migration_receipt_content_sha256=(
                    args.expected_source_migration_receipt_content_sha256
                ),
            )
        )
    except PlannerCacheMigrationError as exc:
        print(
            json.dumps(
                {
                    "error_class": type(exc).__name__,
                    "message": str(exc),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    print(
        json.dumps(
            {
                "receipt_path": os.fspath(result.receipt_path),
                "receipt_sha256": result.receipt_sha256,
                "copied_stages": list(result.copied_stages),
                "copied_files_root_sha256": result.copied_files_root_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


__all__ = [
    "MIGRATION_VERSION",
    "MigrationResult",
    "MigrationSpec",
    "PlannerCacheMigrationError",
    "main",
    "migrate_planner_cache",
]


if __name__ == "__main__":
    raise SystemExit(main())
