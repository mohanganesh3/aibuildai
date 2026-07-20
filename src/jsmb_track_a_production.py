#!/usr/bin/env python3
"""Executable, fail-closed JSMB-8 Track-A campaign orchestration.

This module is deliberately the thin production layer above
``src.jsmb_production``.  It freezes the 8 x 3 campaign frame, gives every
block deterministic seeds, leases the two content-free Sarvam budget
gateways, memoizes the outcome-blind manager/designer exchange once per
task/agent seed, and then executes the five-arm Track-A block.

Only prepared/public data is admitted.  A closed arm whose selected
observation failed remains a scientific failure: the campaign status never
turns such a block into a completion merely because a closure receipt exists.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import decimal
import fcntl
import hashlib
import importlib
import json
import math
import os
import re
import secrets
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from src.jsmb_aopen import MODEL as SARVAM_MODEL
from src.jsmb_aopen import _sarvam_forward_body
from src.jsmb_budget_profiles import (
    AGENT_SEEDS,
    DATAMASTER_CONTROL_SMOKE_PROFILE_ID,
    FROZEN_CONFIG_SHA256,
    TASK_IDS,
    load_budget_config,
    profile_id,
)
from src.jsmb_datamaster import (
    CONTROL_ADAPTER_ID,
    PAID_REQUEST_TRANSFORM_ID,
    PINNED_DATAMASTER_COMMIT,
    DataMasterRunSpec,
    execute as execute_released_datamaster,
)
from src.jsmb_datamaster_loader_compiler import (
    COMPILER_GRAMMAR_ID,
    PROPOSAL_SCHEMA_ID,
)
from src.jsmb_environment import SnapshotError
from src.jsmb_environment import (
    validate_runtime_snapshot as validate_execution_runtime_snapshot,
)
from src.jsmb_physical import (
    OUTPUT_DOMAIN_ADAPTER_ID,
    PhysicalTask,
    output_domain_adapter,
)
from src.jsmb_production import ProductionConfig, build_production_bundle
from src.jsmb_tasks import discover_public_task, get_task_spec
from src.jsmb_track_a import (
    ARMS,
    ARM_ORDER_SALT,
    TrackABlockResult,
    run_track_a_block,
)


SCHEMA_VERSION = 1
CAMPAIGN_ID = "jsmb-8-track-a-v2.2-denoising-shared-canvas"
TRACK_A_WORKER_COUNT = 3
TRAINING_SEED_DOMAIN = "jsmb-8-track-a-training-seed-v1"
RANDOMIZATION_SEED_DOMAIN = "jsmb-8-track-a-arm-randomization-v1"
PLANNER_CACHE_VERSION = "jsmb-aopen-outcome-free-cache-v1"
PLANNER_CACHE_MIGRATION_VERSION = "jsmb-aopen-planner-cache-migration-v3"
PLANNER_CACHE_MIGRATION_SCOPE = "manager_designer_planner_cache_only"
DATAMASTER_CONTROL_SMOKE_ID = (
    "jsmb-datamaster-production-context-smoke-v7-nomad-seed1"
)
DATAMASTER_CONTROL_SMOKE_BLOCK = (
    "nomad2018-predict-transparent-conductors",
    1,
)
PROTOCOL_AMENDMENT_RELATIVE = Path(
    "benchmarks/jsmb_v1/protocol/amendment_v2_2.json"
)
PROTOCOL_AMENDMENT_FILE_SHA256 = (
    "a17e9e30b1b9ec24067698ba0591b474949e559a80947b4c9fbdc623e79edda4"
)
INVALIDATED_CAMPAIGN_RELATIVE = Path(
    "benchmarks/jsmb_v1/protocol/invalidation_v2_1_denoising_materialization.json"
)
INVALIDATED_CAMPAIGN_FILE_SHA256 = (
    "3ccf64be4a485e2296f9620ffe369947b4e371c42c29d6437671676d781d56c9"
)
DATAMASTER_WRITER_SOURCE = Path(
    "playground/search_dataset_tools/operate_submission/for_datanode.py"
)
DATAMASTER_COMPILER_SOURCE = Path("src/jsmb_datamaster_loader_compiler.py")
DATAMASTER_SMOKE_ALGORITHM_SOURCE = Path(
    "initial_code/data_loader_format/nomad2018-predict-transparent-conductors/algo.py"
)
DATAMASTER_WRITER_SCHEMA_SHA256 = (
    "b43638c4642f36754e7441e281b57bc9cbebb9be487598f9b75fa88632622090"
)
REPAIRED_PLANNER_BLOCK = (
    "nomad2018-predict-transparent-conductors",
    1,
)
# These commitments are all published in the retained v1.5 failure record.
# The manager/designer cache for the repaired block may come from no other
# campaign, even if another migration receipt is internally self-consistent.
FROZEN_V1_5_PLANNER_SOURCE = MappingProxyType({
    "source_campaign_id": "jsmb-8-track-a-v1.5-complete-runtime-freeze",
    "source_campaign_content_sha256": "1922adc7ade1407530eaf670890b691b2874d087b28421fafdf35e603376e237",
    "source_campaign_file_sha256": "330401f40be6cf1c3194896823d0d7dfe233c8e653bfe2aa9b3d06f719122a6a",
    "source_block_content_sha256": "a7038a8e3a96ea44c6b01ec4d4e1a2f5af5d7fe5618150e7204187f665ff8d47",
    "source_block_file_sha256": "44e086ca737f3b40a52707ec51f86da5e2ab0f4305d9a9a8159994b9c349764c",
    "source_failed_receipt_content_sha256": "888f3be563920b79766fc3b263220db019eb896035be0eac5e19ae7278a1f622",
    "source_failed_receipt_file_sha256": "0374563fbaec4fd7a14ead33c9973705de5e88ff2f9fe573538c6349cf53c01d",
    "source_block_evidence_root": "0c9051042c16e6a0ee0ae6341ad901cbb50ff1126e9a4d383169c1509a059a75",
    "source_budget_config_file_sha256": "1fc543aee5baa4ad987fd481fd93bcdbd708336555dbe2172aa5ae1eb0a3e580",
    "source_budget_pilot_id": "jsmb-8-sarvam-v4",
    "copied_files_root_sha256": "1bbd7924a946b18e40d4cdc3e088e54e3b811d7a563f054e9d988a23a5e1d24c",
})
FROZEN_V1_5_PRIOR_MIGRATION = MappingProxyType({
    "kind": "prior_migration_receipt",
    "relative_path": "migration_receipt.json",
    "file_sha256": "a8d093dbf9b3da119149c3918ca4ebf1bc14c5056efec80928fdc9ac9f9f227d",
    "receipt_content_sha256": "7c1c17b78965d596c32703b96dd6c1b8525a04dc1df5d30f7a745cf75369bc13",
    "migration_version": "jsmb-aopen-planner-cache-migration-v2",
    "migration_scope": PLANNER_CACHE_MIGRATION_SCOPE,
    "source_campaign_id": "jsmb-8-track-a-v1.1-public-transport-fix",
    "destination_campaign_id": "jsmb-8-track-a-v1.5-complete-runtime-freeze",
    "destination_campaign_content_sha256": "1922adc7ade1407530eaf670890b691b2874d087b28421fafdf35e603376e237",
    "size_bytes": 3216,
    "mode": "0400",
})
DEFAULT_ENVIRONMENT_SHA256 = ""
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CAMPAIGN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_SECRET_TOKEN = re.compile(
    r"(?i)(?:bearer\s+[A-Za-z0-9._~+/-]{12,}|\bsk_[A-Za-z0-9_-]{16,}|\bKGAT_[A-Za-z0-9]{16,})"
)
_FORBIDDEN_OUTCOME_KEYS = frozenset(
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
    }
)
_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_KAGGLE_ENV_PREFIXES = ("KAGGLE_",)
_EXACT_INR = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]{1,9})?$")
_PLANNER_MIGRATION_FIELDS = frozenset(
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
        "source_operational_artifacts",
        "source_operational_artifacts_root_sha256",
        "receipt_sha256",
    }
)
_PLANNER_MIGRATION_FILE_FIELDS = frozenset(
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
_PLANNER_MIGRATION_LOCK_FIELDS = frozenset(
    {"kind", "relative_path", "file_sha256", "size_bytes", "mode"}
)
_PLANNER_MIGRATION_PRIOR_FIELDS = frozenset(FROZEN_V1_5_PRIOR_MIGRATION)
_PLANNER_CACHE_RECORD_FIELDS = frozenset(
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
_CONTROL_SMOKE_FIELDS = frozenset(
    {
        "schema_version",
        "smoke_id",
        "status",
        "failure_class",
        "task_id",
        "agent_seed",
        "profile_id",
        "attempts_before",
        "attempts_after",
        "attempts_delta",
        "committed_inr_before",
        "committed_inr_after",
        "control_adapter_id",
        "paid_request_transform_id",
        "compiler_grammar_id",
        "proposal_schema_id",
        "reference_commit",
        "released_algorithm_sha256",
        "writer_source_sha256",
        "compiler_source_sha256",
        "run_status",
        "released_path_executed",
        "algorithm_preserved",
        "search_contract_passed",
        "protocol_control_passed",
        "depth_gate_passed",
        "stage_counts",
        "physical_node_count",
        "submission_count",
        "paid_proposal_count",
        "paid_stage_counts",
        "valid_typed_proposal_count",
        "generation_failure_abstention_count",
        "compiler_receipt_count",
        "compiler_receipt_sha256",
        "protocol_errors",
        "paid_response_shapes",
        "provider_code_accepted",
        "task_rows_forwarded",
        "outcome_fields_forwarded",
        "request_or_response_content_persisted",
        "private_labels_present",
        "protocol_evidence_sha256",
        "audit_sha256",
        "public_task_data_present",
        "public_metric_read_by_wrapper",
        "private_labels_used",
        "provider_content_or_code_persisted_in_receipt",
        "receipt_sha256",
    }
)
_CONTROL_SMOKE_RESPONSE_SHAPE_FIELDS = frozenset(
    {
        "http_status",
        "choice_count",
        "finish_reason",
        "tool_call_count",
        "content_present",
        "reasoning_content_present",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }
)
_CONTROL_SMOKE_FINISH_REASONS = frozenset(
    {None, "tool_calls", "stop", "length", "content_filter", "other"}
)


class CampaignError(RuntimeError):
    """The frozen campaign cannot proceed without weakening its protocol."""


class CampaignResumeError(CampaignError):
    """A durable campaign/cache artifact differs from the requested run."""


class GatewayLeaseError(CampaignError):
    """A budget gateway is unhealthy, exhausted, or mismatched."""


class DataMasterProtocolControlError(CampaignError):
    """A paid released tree failed the score-blind protocol postcondition."""


class PlannerCacheError(CampaignError):
    """The outcome-free A-open planning cache is unsafe or inconsistent."""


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
        raise CampaignError("campaign evidence is not canonical JSON") from exc


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value).rstrip(b"\n")).hexdigest()


def _require_sha256(value: str, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise CampaignError(f"{label} must be one lowercase SHA-256")
    return value


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _write_once_json(path: Path, value: Mapping[str, Any]) -> None:
    encoded = _canonical_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            current = path.read_bytes()
        except OSError as exc:
            raise CampaignResumeError(f"immutable artifact is unreadable: {path.name}") from exc
        if current != encoded:
            raise CampaignResumeError(f"immutable artifact changed: {path.name}")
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
                raise CampaignResumeError(f"concurrent immutable write changed: {path.name}")
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CampaignResumeError(f"artifact is unreadable or invalid: {path.name}") from exc
    if not isinstance(value, dict):
        raise CampaignResumeError(f"artifact root is not an object: {path.name}")
    return value


def deterministic_training_seed(task_id: str, agent_seed: int) -> int:
    """Return the frozen, task-specific physical training seed."""

    _validate_block_identity(task_id, agent_seed)
    digest = hashlib.sha256(
        f"{TRAINING_SEED_DOMAIN}\0{task_id}\0{agent_seed}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFF_FFFF


def deterministic_randomization_seed(task_id: str, agent_seed: int) -> int:
    """Return the frozen score-blind within-block arm-order seed."""

    _validate_block_identity(task_id, agent_seed)
    digest = hashlib.sha256(
        f"{RANDOMIZATION_SEED_DOMAIN}\0{task_id}\0{agent_seed}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF


def campaign_blocks() -> tuple[tuple[str, int], ...]:
    """The immutable 24-block JSMB-8 frame in task-major order."""

    return tuple((task, seed) for task in TASK_IDS for seed in AGENT_SEEDS)


def worker_blocks(worker_id: int) -> tuple[tuple[str, int], ...]:
    """Return one stable, disjoint Track-A dispatcher shard.

    Sharding is a runtime-only resource decision: it filters the already
    frozen task-major campaign frame by ordinal and cannot change a task,
    seed, arm, budget, or metric.  With three agent seeds, worker ``i`` owns
    seed ``i`` for each of the eight locked tasks.
    """

    if (
        isinstance(worker_id, bool)
        or not isinstance(worker_id, int)
        or not 0 <= worker_id < TRACK_A_WORKER_COUNT
    ):
        raise CampaignError("worker_id must be one of 0, 1, or 2")
    return tuple(
        block
        for index, block in enumerate(campaign_blocks())
        if index % TRACK_A_WORKER_COUNT == worker_id
    )


def task_output_domain_adapter(task_id: str) -> dict[str, Any]:
    """Derive the exact physical output-domain commitment from locked semantics.

    ``discover_public_task`` separately proves that prepared/public agrees with
    this locked task specification.  No task ID or observed value participates
    in the adapter choice: only the physical family and metric semantics do.
    """

    if task_id not in TASK_IDS:
        raise CampaignError("output-domain task is outside the locked JSMB-8 frame")
    spec = get_task_spec(task_id)
    family = {
        "binary": "binary",
        "multiclass": "multiclass",
        "multilabel": "multilabel",
        "regression": "regression",
        "image_to_image": "denoising",
        "seq2seq": "token",
    }[spec.submission_family]
    class_labels: tuple[str, ...] = ()
    target_names: tuple[str, ...] = ()
    if family == "binary":
        class_labels = ("class_0", "class_1")
    elif family == "multiclass":
        class_labels = ("class_0", "class_1")
    elif family == "multilabel":
        target_names = tuple(spec.training_label_columns)
    elif family == "regression" and spec.locked_target_columns is not None:
        target_names = tuple(spec.locked_target_columns)
    record = output_domain_adapter(
        PhysicalTask(
            task_id=task_id,
            family=family,
            metric_name=spec.metric_name,
            metric_direction=spec.metric_direction,
            class_labels=class_labels,
            target_names=target_names,
        )
    )
    if record.get("adapter_id") != OUTPUT_DOMAIN_ADAPTER_ID:
        raise CampaignError("physical output-domain adapter identity changed")
    return record


def _validate_block_identity(task_id: str, agent_seed: int) -> None:
    if task_id not in TASK_IDS:
        raise CampaignError(f"task is outside the locked JSMB-8 frame: {task_id}")
    if isinstance(agent_seed, bool) or agent_seed not in AGENT_SEEDS:
        raise CampaignError("agent_seed must be one of 0, 1, or 2")


def _require_launch_bindings(
    config: "CampaignConfig", task_id: str, agent_seed: int
) -> None:
    """Require all v2.1 production-context launch gates for the requested block."""

    smoke_complete = (
        config.datamaster_control_smoke_receipt_path is not None
        and config.expected_datamaster_control_smoke_receipt_file_sha256
        is not None
    )
    if not smoke_complete:
        raise CampaignError(
            "v2.1 run-block requires the passed DataMaster production-context receipt and file SHA"
        )
    if config.expected_planner_migration_receipt_file_sha256 is not None:
        raise PlannerCacheError(
            "the clean v2.1 campaign forbids planner-cache migration"
        )


@dataclasses.dataclass(frozen=True)
class CampaignConfig:
    project_root: Path
    data_root: Path
    output_root: Path
    reference_dir: Path
    environment_sha256: str
    dependencies_sha256: str
    budget_config: Path
    ledger_dir: Path
    threads: int = 8
    max_processes: int = 3
    fidelity: str = "full"
    planner_mode: str = "manager_designer"
    gateway_base_port: int = 22080
    gpu_device: int | None = None
    joint_budget_s: float = 5400.0
    joint_max_steps: int = 7
    expected_cell_cost_s: float = 600.0
    approved_sources_root: Path | None = None
    upstream_base: str = "https://api.sarvam.ai/v1"
    snapshot_receipt_sha256: str | None = None
    datamaster_control_preflight_sha256: str | None = None
    expected_planner_migration_receipt_file_sha256: str | None = None
    datamaster_control_smoke_receipt_path: Path | None = None
    expected_datamaster_control_smoke_receipt_file_sha256: str | None = None

    def validate(self, *, require_all_data: bool = False) -> None:
        for name in ("environment_sha256", "dependencies_sha256"):
            _require_sha256(getattr(self, name), name)
        if self.snapshot_receipt_sha256 is not None:
            _require_sha256(
                self.snapshot_receipt_sha256, "snapshot_receipt_sha256"
            )
        if self.datamaster_control_preflight_sha256 is not None:
            _require_sha256(
                self.datamaster_control_preflight_sha256,
                "datamaster_control_preflight_sha256",
            )
        if self.expected_planner_migration_receipt_file_sha256 is not None:
            _require_sha256(
                self.expected_planner_migration_receipt_file_sha256,
                "expected_planner_migration_receipt_file_sha256",
            )
        smoke_path_supplied = self.datamaster_control_smoke_receipt_path is not None
        smoke_sha_supplied = (
            self.expected_datamaster_control_smoke_receipt_file_sha256 is not None
        )
        if smoke_path_supplied != smoke_sha_supplied:
            raise CampaignError(
                "DataMaster control-smoke receipt path and expected file SHA must be supplied together"
            )
        if self.expected_datamaster_control_smoke_receipt_file_sha256 is not None:
            _require_sha256(
                self.expected_datamaster_control_smoke_receipt_file_sha256,
                "expected_datamaster_control_smoke_receipt_file_sha256",
            )
        if self.planner_mode != "manager_designer":
            raise CampaignError(
                "production Track-A requires live manager_designer; deterministic_mock is forbidden"
            )
        if isinstance(self.threads, bool) or not 1 <= self.threads <= 8:
            raise CampaignError("threads must be between one and eight")
        if isinstance(self.max_processes, bool) or not 1 <= self.max_processes <= 3:
            raise CampaignError("max_processes must be between one and three")
        if self.max_processes * self.threads > 24:
            raise CampaignError("campaign CPU allocation may not exceed 24 worker threads")
        if self.fidelity != "full":
            raise CampaignError("Track-A production fidelity is frozen to full")
        if self.gpu_device is not None and self.gpu_device not in {1, 2, 3}:
            raise CampaignError("only score-blind-approved GPU 1, 2, or 3 is allowed")
        if (
            isinstance(self.gateway_base_port, bool)
            or not 1024 <= self.gateway_base_port <= 65437
        ):
            raise CampaignError("gateway_base_port cannot safely allocate 48 block ports")
        if (
            not math.isfinite(float(self.joint_budget_s))
            or float(self.joint_budget_s) <= 0
            or isinstance(self.joint_max_steps, bool)
            or not isinstance(self.joint_max_steps, int)
            or self.joint_max_steps < 1
            or not math.isfinite(float(self.expected_cell_cost_s))
            or float(self.expected_cell_cost_s) <= 0
        ):
            raise CampaignError("joint scheduler limits are invalid")
        project = _absolute(self.project_root)
        data = _absolute(self.data_root)
        output = _absolute(self.output_root)
        reference = _absolute(self.reference_dir)
        if not project.is_dir() or not reference.is_dir() or not data.is_dir():
            raise CampaignError("project, reference, and data roots must exist")
        for relative, expected, label in (
            (
                PROTOCOL_AMENDMENT_RELATIVE,
                PROTOCOL_AMENDMENT_FILE_SHA256,
                "v2.2 protocol amendment",
            ),
            (
                INVALIDATED_CAMPAIGN_RELATIVE,
                INVALIDATED_CAMPAIGN_FILE_SHA256,
                "v2.1 denoising-materialization invalidation receipt",
            ),
        ):
            if _sha256_bound_file(project / relative, label) != expected:
                raise CampaignError(f"{label} differs from its frozen file SHA")
        if data == output or data in output.parents or output in data.parents:
            raise CampaignError("campaign outputs and public data must be disjoint")
        if not _absolute(self.budget_config).is_file():
            raise CampaignError("frozen budget config is missing")
        if self.approved_sources_root is not None:
            approved = _absolute(self.approved_sources_root)
            if approved.is_symlink() or not approved.is_dir():
                raise CampaignError(
                    "approved_sources_root must be one real local base directory"
                )
        load_budget_config(_absolute(self.budget_config))
        if self.upstream_base.rstrip("/") != "https://api.sarvam.ai/v1":
            raise CampaignError("production may use only the official Sarvam v1 endpoint")
        if require_all_data:
            validate_task_frame(self)

    def to_payload(self, task_hashes: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": CAMPAIGN_ID,
            "tasks": list(TASK_IDS),
            "agent_seeds": list(AGENT_SEEDS),
            "blocks": [
                {
                    "task_id": task,
                    "agent_seed": seed,
                    "training_seed": deterministic_training_seed(task, seed),
                    "randomization_seed": deterministic_randomization_seed(task, seed),
                    "arm_order_salt": ARM_ORDER_SALT,
                    "output_domain_adapter_id": OUTPUT_DOMAIN_ADAPTER_ID,
                    "output_domain_adapter": task_output_domain_adapter(task),
                }
                for task, seed in campaign_blocks()
            ],
            "task_hashes": {task: dict(task_hashes[task]) for task in TASK_IDS},
            "environment_sha256": self.environment_sha256,
            "dependencies_sha256": self.dependencies_sha256,
            "budget_config_sha256": FROZEN_CONFIG_SHA256,
            "threads_per_process": self.threads,
            "max_processes": self.max_processes,
            "max_total_threads": self.threads * self.max_processes,
            "planner_mode": self.planner_mode,
            "producer_identity": "a_open_not_official_aibuildai",
            "datamaster_identity": "released_datamaster",
            "datamaster_control_adapter_id": CONTROL_ADAPTER_ID,
            "datamaster_paid_request_transform_id": PAID_REQUEST_TRANSFORM_ID,
            "protocol_amendment_file_sha256": PROTOCOL_AMENDMENT_FILE_SHA256,
            "invalidated_campaign_file_sha256": INVALIDATED_CAMPAIGN_FILE_SHA256,
            "score_blind_control_smoke_required": True,
            "private_data_on_gpu": False,
            "gpu_device": self.gpu_device,
        }
        if self.snapshot_receipt_sha256 is not None:
            payload["snapshot_receipt_sha256"] = self.snapshot_receipt_sha256
        if self.datamaster_control_preflight_sha256 is not None:
            payload["datamaster_control_preflight_sha256"] = (
                self.datamaster_control_preflight_sha256
            )
        return payload


def validate_task_frame(config: CampaignConfig) -> dict[str, dict[str, str]]:
    """Validate all eight prepared-public trees and return their exact hashes."""

    hashes: dict[str, dict[str, str]] = {}
    data_root = _absolute(config.data_root)
    for task_id in TASK_IDS:
        prepared = data_root / task_id / "prepared"
        public = prepared / "public"
        if not public.is_dir():
            raise CampaignError(f"prepared/public is missing for {task_id}")
        if (prepared / "private").exists():
            raise CampaignError(f"private data is forbidden on the GPU for {task_id}")
        manifest = discover_public_task(data_root, task_id)
        hashes[task_id] = {
            "public_split_sha256": manifest.public_tree_sha256,
            "rules_sha256": manifest.rules_sha256,
        }
    return hashes


class GatewayLease(Protocol):
    profile_id: str

    def start(self) -> None: ...

    def health(self) -> Mapping[str, Any]: ...

    def environment(self) -> Mapping[str, str]: ...

    def usage_snapshot(self) -> Mapping[str, float]: ...

    def accounting_snapshot(self) -> Mapping[str, Any]: ...

    def stop(self) -> None: ...


def _profile_record(config_path: Path, identifier: str) -> dict[str, Any]:
    config = load_budget_config(config_path)
    record = config["profiles"].get(identifier)
    if not isinstance(record, dict):
        raise GatewayLeaseError("gateway profile is absent from the frozen budget config")
    return record


def _read_canonical_bound_object(
    path: Path, label: str
) -> tuple[dict[str, Any], bytes]:
    """Read one immutable canonical JSON object without following symlinks."""

    absolute = _absolute(path)
    if (
        absolute.is_symlink()
        or not absolute.is_file()
        or Path(os.path.realpath(absolute)) != absolute
    ):
        raise CampaignError(f"{label} is missing or unsafe")
    try:
        mode = stat.S_IMODE(absolute.stat().st_mode)
        raw = absolute.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CampaignError(f"{label} is unreadable or invalid") from exc
    if mode & 0o022:
        raise CampaignError(f"{label} is group/world writable")
    if not isinstance(value, dict) or raw != _canonical_bytes(value):
        raise CampaignError(f"{label} is not canonical JSON")
    return value, raw


def _sha256_bound_file(path: Path, label: str) -> str:
    """Hash one real, non-writable frozen source file without following links."""

    absolute = _absolute(path)
    if (
        absolute.is_symlink()
        or not absolute.is_file()
        or Path(os.path.realpath(absolute)) != absolute
    ):
        raise CampaignError(f"{label} is missing or unsafe")
    try:
        mode = stat.S_IMODE(absolute.stat().st_mode)
        raw = absolute.read_bytes()
    except OSError as exc:
        raise CampaignError(f"{label} is unreadable") from exc
    if mode & 0o022:
        raise CampaignError(f"{label} is group/world writable")
    return hashlib.sha256(raw).hexdigest()


def _profile_file_sha256(record: Mapping[str, Any]) -> str:
    """Match the migration tool's canonical profile-record file hash."""

    return hashlib.sha256(_canonical_bytes(dict(record))).hexdigest()


def _validate_planner_migration_receipt(
    config: CampaignConfig,
    *,
    task_id: str,
    agent_seed: int,
    task_hashes: Mapping[str, str],
) -> dict[str, Any] | None:
    """Validate and return the exact block-scoped planner migration binding."""

    expected_file_sha = config.expected_planner_migration_receipt_file_sha256
    if expected_file_sha is None:
        return None
    if (task_id, agent_seed) != REPAIRED_PLANNER_BLOCK:
        raise PlannerCacheError(
            "planner migration is not frozen for this task/agent-seed block"
        )
    receipt_path = (
        _absolute(config.output_root)
        / "planning_cache"
        / task_id
        / f"agent-seed-{agent_seed}"
        / "migration_receipt.json"
    )
    receipt, receipt_raw = _read_canonical_bound_object(
        receipt_path, "planner migration receipt"
    )
    actual_file_sha = hashlib.sha256(receipt_raw).hexdigest()
    if actual_file_sha != expected_file_sha:
        raise PlannerCacheError("planner migration receipt differs from its file SHA pin")
    if set(receipt) != _PLANNER_MIGRATION_FIELDS:
        raise PlannerCacheError("planner migration receipt schema changed")
    unsigned_receipt = dict(receipt)
    recorded_receipt_sha = unsigned_receipt.pop("receipt_sha256", None)
    if (
        _SHA256.fullmatch(str(recorded_receipt_sha)) is None
        or recorded_receipt_sha != _sha256(unsigned_receipt)
    ):
        raise PlannerCacheError("planner migration receipt self-hash is invalid")
    for key, value in receipt.items():
        if key.endswith("_sha256"):
            _require_sha256(value, f"planner migration {key}")
    expected_profile = profile_id("aopen", task_id, agent_seed)
    if (
        receipt.get("schema_version") != SCHEMA_VERSION
        or receipt.get("migration_version") != PLANNER_CACHE_MIGRATION_VERSION
        or receipt.get("migration_scope") != PLANNER_CACHE_MIGRATION_SCOPE
        or receipt.get("task_id") != task_id
        or receipt.get("agent_seed") != agent_seed
        or receipt.get("profile_id") != expected_profile
    ):
        raise PlannerCacheError("planner migration receipt identity or scope is invalid")
    if receipt.get("destination_campaign_id") != CAMPAIGN_ID:
        raise PlannerCacheError("planner migration campaign identity is invalid")
    if any(
        receipt.get(key) != expected
        for key, expected in FROZEN_V1_5_PLANNER_SOURCE.items()
    ):
        raise PlannerCacheError(
            "planner migration is not rooted in the frozen v1.5 Nomad seed-1 failure"
        )
    operational = receipt.get("source_operational_artifacts")
    empty_sha = hashlib.sha256(b"").hexdigest()
    expected_locks = [
        {
            "kind": "stage_lock",
            "relative_path": f"{stage}/.lock",
            "file_sha256": empty_sha,
            "size_bytes": 0,
            "mode": "0600",
        }
        for stage in ("designer", "manager")
    ]
    if (
        not isinstance(operational, list)
        or len(operational) != 3
        or operational[:2] != expected_locks
        or not isinstance(operational[2], Mapping)
        or set(operational[2]) != _PLANNER_MIGRATION_PRIOR_FIELDS
        or dict(operational[2]) != dict(FROZEN_V1_5_PRIOR_MIGRATION)
        or receipt.get("source_operational_artifacts_root_sha256")
        != _sha256(operational)
    ):
        raise PlannerCacheError(
            "planner migration operational provenance is invalid"
        )
    if receipt.get("budget_config_compatibility") not in {
        "identical_budget_config",
        "identical_aopen_profile",
    }:
        raise PlannerCacheError("planner migration budget compatibility is invalid")
    for key in ("source_budget_pilot_id", "destination_budget_pilot_id"):
        if not isinstance(receipt.get(key), str) or not receipt[key]:
            raise PlannerCacheError("planner migration budget pilot identity is invalid")

    campaign, campaign_raw = _read_canonical_bound_object(
        _absolute(config.output_root) / "campaign.json",
        "destination campaign",
    )
    campaign_content_sha = _sha256(campaign)
    campaign_file_sha = hashlib.sha256(campaign_raw).hexdigest()
    campaign_task_hashes = campaign.get("task_hashes")
    campaign_blocks_payload = campaign.get("blocks")
    matching_blocks = (
        [
            item
            for item in campaign_blocks_payload
            if isinstance(item, Mapping)
            and item.get("task_id") == task_id
            and item.get("agent_seed") == agent_seed
        ]
        if isinstance(campaign_blocks_payload, list)
        else []
    )
    if (
        campaign.get("schema_version") != SCHEMA_VERSION
        or campaign.get("campaign_id") != CAMPAIGN_ID
        or campaign.get("planner_mode") != "manager_designer"
        or campaign.get("datamaster_control_adapter_id") != CONTROL_ADAPTER_ID
        or campaign.get("datamaster_paid_request_transform_id")
        != PAID_REQUEST_TRANSFORM_ID
        or campaign.get("repaired_planner_block")
        != {
            "task_id": REPAIRED_PLANNER_BLOCK[0],
            "agent_seed": REPAIRED_PLANNER_BLOCK[1],
        }
        or campaign.get("score_blind_control_smoke_required") is not True
        or campaign.get("private_data_on_gpu") is not False
        or campaign.get("environment_sha256") != config.environment_sha256
        or campaign.get("dependencies_sha256") != config.dependencies_sha256
        or campaign.get("threads_per_process") != config.threads
        or campaign.get("max_processes") != config.max_processes
        or campaign.get("gpu_device") != config.gpu_device
        or not isinstance(campaign_task_hashes, Mapping)
        or campaign_task_hashes.get(task_id) != dict(task_hashes)
        or len(matching_blocks) != 1
        or matching_blocks[0].get("training_seed")
        != deterministic_training_seed(task_id, agent_seed)
        or matching_blocks[0].get("randomization_seed")
        != deterministic_randomization_seed(task_id, agent_seed)
        or matching_blocks[0].get("output_domain_adapter_id")
        != OUTPUT_DOMAIN_ADAPTER_ID
    ):
        raise PlannerCacheError("destination campaign does not match this launch")
    if (
        receipt.get("destination_campaign_content_sha256")
        != campaign_content_sha
        or receipt.get("destination_campaign_file_sha256") != campaign_file_sha
    ):
        raise PlannerCacheError("planner migration destination campaign hash changed")

    budget_path = _absolute(config.budget_config)
    budget, budget_raw = _read_canonical_bound_object(
        budget_path, "destination budget config"
    )
    budget_file_sha = hashlib.sha256(budget_raw).hexdigest()
    profiles = budget.get("profiles")
    active_profile = (
        profiles.get(expected_profile) if isinstance(profiles, Mapping) else None
    )
    if not isinstance(active_profile, Mapping):
        raise PlannerCacheError("destination budget lacks the active A-open profile")
    active_profile_sha = _profile_file_sha256(active_profile)
    if (
        campaign.get("budget_config_sha256") != budget_file_sha
        or receipt.get("destination_budget_config_file_sha256") != budget_file_sha
        or receipt.get("destination_budget_pilot_id") != budget.get("pilot_id")
        or receipt.get("destination_aopen_profile_record_sha256")
        != active_profile_sha
        or receipt.get("source_aopen_profile_record_sha256") != active_profile_sha
    ):
        raise PlannerCacheError("planner migration destination budget binding changed")
    if receipt.get("budget_config_compatibility") == "identical_budget_config" and (
        receipt.get("source_budget_config_file_sha256") != budget_file_sha
        or receipt.get("source_budget_pilot_id") != budget.get("pilot_id")
    ):
        raise PlannerCacheError("planner migration identical-budget claim is invalid")

    copied_stages = receipt.get("copied_stages")
    files = receipt.get("files")
    if copied_stages != ["manager", "designer"]:
        raise PlannerCacheError(
            "planner migration must bind both manager and designer stages"
        )
    if not isinstance(files, list) or len(files) != 2:
        raise PlannerCacheError("planner migration copied-file schema is invalid")
    cache_root = receipt_path.parent
    observed_stages: list[str] = []
    for index, stage in enumerate(("manager", "designer")):
        item = files[index]
        if not isinstance(item, Mapping) or set(item) != _PLANNER_MIGRATION_FILE_FIELDS:
            raise PlannerCacheError("planner migration copied-file schema changed")
        observed_stages.append(str(item.get("stage")))
        for key, value in item.items():
            if key.endswith("_sha256"):
                _require_sha256(value, f"planner migration file {key}")
        request_sha = item.get("request_sha256")
        expected_relative = f"{stage}/{request_sha}.json"
        if (
            item.get("stage") != stage
            or item.get("relative_path") != expected_relative
            or item.get("source_file_sha256")
            != item.get("destination_file_sha256")
        ):
            raise PlannerCacheError("planner migration copied-file identity is invalid")
        cache_record, cache_raw = _read_canonical_bound_object(
            cache_root / expected_relative,
            f"migrated {stage} cache",
        )
        if hashlib.sha256(cache_raw).hexdigest() != item.get(
            "destination_file_sha256"
        ):
            raise PlannerCacheError("planner migration copied-file hash changed")
        if set(cache_record) != _PLANNER_CACHE_RECORD_FIELDS:
            raise PlannerCacheError("migrated planner cache schema changed")
        response = cache_record.get("response")
        unsigned_cache = dict(cache_record)
        cache_record_sha = unsigned_cache.pop("record_sha256", None)
        if (
            cache_record.get("schema_version") != SCHEMA_VERSION
            or cache_record.get("cache_version") != PLANNER_CACHE_VERSION
            or cache_record.get("task_id") != task_id
            or cache_record.get("agent_seed") != agent_seed
            or cache_record.get("stage") != stage
            or cache_record.get("profile_id") != expected_profile
            or cache_record.get("request_sha256") != request_sha
            or cache_record.get("response_sha256") != item.get("response_sha256")
            or cache_record_sha != item.get("record_sha256")
            or not isinstance(response, Mapping)
            or cache_record.get("response_sha256") != _sha256(response)
            or cache_record_sha != _sha256(unsigned_cache)
            or _contains_forbidden_outcome(cache_record)
        ):
            raise PlannerCacheError("migrated planner cache content is invalid")
        _assert_secret_free(cache_record)
    if observed_stages != copied_stages or receipt.get(
        "copied_files_root_sha256"
    ) != _sha256(files):
        raise PlannerCacheError("planner migration copied-files root is invalid")
    _assert_secret_free(receipt)
    return {
        "receipt_file_sha256": actual_file_sha,
        "receipt": dict(receipt),
    }


def _validate_datamaster_control_smoke_receipt(
    config: CampaignConfig,
) -> dict[str, Any] | None:
    """Validate one global score-blind DataMaster control-shape smoke."""

    path = config.datamaster_control_smoke_receipt_path
    expected_file_sha = (
        config.expected_datamaster_control_smoke_receipt_file_sha256
    )
    if path is None and expected_file_sha is None:
        return None
    if path is None or expected_file_sha is None:  # guarded by validate; defensive
        raise CampaignError("DataMaster control-smoke binding is incomplete")
    receipt, raw = _read_canonical_bound_object(
        path, "DataMaster control-smoke receipt"
    )
    actual_file_sha = hashlib.sha256(raw).hexdigest()
    if actual_file_sha != expected_file_sha:
        raise CampaignError("DataMaster control-smoke receipt differs from its file SHA pin")
    if set(receipt) != _CONTROL_SMOKE_FIELDS:
        raise CampaignError("DataMaster control-smoke receipt schema changed")
    unsigned = dict(receipt)
    recorded_sha = unsigned.pop("receipt_sha256", None)
    if (
        _SHA256.fullmatch(str(recorded_sha)) is None
        or recorded_sha != _sha256(unsigned)
    ):
        raise CampaignError("DataMaster control-smoke receipt self-hash is invalid")
    for key in (
        "protocol_evidence_sha256",
        "audit_sha256",
        "released_algorithm_sha256",
        "writer_source_sha256",
        "compiler_source_sha256",
    ):
        _require_sha256(receipt.get(key), f"DataMaster control-smoke {key}")
    compiler_receipts = receipt.get("compiler_receipt_sha256")
    if (
        not isinstance(compiler_receipts, list)
        or len(compiler_receipts) != 4
        or len(set(compiler_receipts)) != 4
        or any(_SHA256.fullmatch(str(item)) is None for item in compiler_receipts)
    ):
        raise CampaignError("DataMaster control-smoke compiler receipts are invalid")
    response_shapes = receipt.get("paid_response_shapes")
    if not isinstance(response_shapes, list) or len(response_shapes) != 4:
        raise CampaignError("DataMaster control-smoke response shape is invalid")
    for response_shape in response_shapes:
        if (
            not isinstance(response_shape, Mapping)
            or set(response_shape) != _CONTROL_SMOKE_RESPONSE_SHAPE_FIELDS
            or response_shape.get("finish_reason") not in _CONTROL_SMOKE_FINISH_REASONS
            or not isinstance(response_shape.get("content_present"), bool)
            or not isinstance(response_shape.get("reasoning_content_present"), bool)
            or response_shape.get("http_status") != 200
        ):
            raise CampaignError("DataMaster control-smoke response shape is invalid")
        for key in (
            "choice_count",
            "tool_call_count",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        ):
            value = response_shape.get(key)
            if (
                value is not None
                and (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value <= 10**9
                )
            ):
                raise CampaignError("DataMaster control-smoke response shape is invalid")
    writer_source_sha = _sha256_bound_file(
        _absolute(config.reference_dir) / DATAMASTER_WRITER_SOURCE,
        "frozen DataMaster writer source",
    )
    algorithm_source_sha = _sha256_bound_file(
        _absolute(config.reference_dir) / DATAMASTER_SMOKE_ALGORITHM_SOURCE,
        "frozen Nomad released algorithm",
    )
    compiler_source_sha = _sha256_bound_file(
        _absolute(config.project_root) / DATAMASTER_COMPILER_SOURCE,
        "frozen DataMaster typed loader compiler",
    )
    attempts_before = receipt.get("attempts_before")
    attempts_after = receipt.get("attempts_after")
    valid_typed = receipt.get("valid_typed_proposal_count")
    abstained = receipt.get("generation_failure_abstention_count")
    if (
        receipt.get("schema_version") != SCHEMA_VERSION
        or receipt.get("smoke_id") != DATAMASTER_CONTROL_SMOKE_ID
        or receipt.get("status") != "passed"
        or receipt.get("failure_class") is not None
        or receipt.get("protocol_errors") != []
        or receipt.get("profile_id") != DATAMASTER_CONTROL_SMOKE_PROFILE_ID
        or receipt.get("control_adapter_id") != CONTROL_ADAPTER_ID
        or receipt.get("paid_request_transform_id") != PAID_REQUEST_TRANSFORM_ID
        or receipt.get("compiler_grammar_id") != COMPILER_GRAMMAR_ID
        or receipt.get("proposal_schema_id") != PROPOSAL_SCHEMA_ID
        or (receipt.get("task_id"), receipt.get("agent_seed"))
        != DATAMASTER_CONTROL_SMOKE_BLOCK
        or receipt.get("reference_commit") != PINNED_DATAMASTER_COMMIT
        or receipt.get("released_algorithm_sha256") != algorithm_source_sha
        or receipt.get("writer_source_sha256") != writer_source_sha
        or receipt.get("compiler_source_sha256") != compiler_source_sha
        or receipt.get("run_status") != "completed"
        or receipt.get("released_path_executed") is not True
        or receipt.get("algorithm_preserved") is not True
        or receipt.get("search_contract_passed") is not True
        or receipt.get("protocol_control_passed") is not True
        or receipt.get("depth_gate_passed") is not True
        or receipt.get("stage_counts") != {"initial": 1, "red": 2, "black": 2}
        or receipt.get("physical_node_count") != 5
        or receipt.get("submission_count") != 5
        or receipt.get("paid_proposal_count") != 4
        or receipt.get("paid_stage_counts") != {"red": 2, "black": 2}
        or isinstance(valid_typed, bool)
        or not isinstance(valid_typed, int)
        or isinstance(abstained, bool)
        or not isinstance(abstained, int)
        or valid_typed + abstained != 4
        or receipt.get("compiler_receipt_count") != 4
        or receipt.get("provider_code_accepted") is not False
        or receipt.get("task_rows_forwarded") is not False
        or receipt.get("outcome_fields_forwarded") is not False
        or receipt.get("request_or_response_content_persisted") is not False
        or receipt.get("private_labels_present") is not False
        or isinstance(attempts_before, bool)
        or not isinstance(attempts_before, int)
        or attempts_before != 0
        or isinstance(attempts_after, bool)
        or not isinstance(attempts_after, int)
        or attempts_after != 4
        or receipt.get("attempts_delta") != 4
        or receipt.get("public_task_data_present") is not True
        or receipt.get("private_labels_used") is not False
        or receipt.get("public_metric_read_by_wrapper") is not False
        or receipt.get("provider_content_or_code_persisted_in_receipt") is not False
    ):
        raise CampaignError("DataMaster control-smoke receipt did not pass the frozen gate")
    committed: dict[str, decimal.Decimal] = {}
    for key in ("committed_inr_before", "committed_inr_after"):
        if not isinstance(receipt.get(key), str) or _EXACT_INR.fullmatch(
            receipt[key]
        ) is None:
            raise CampaignError("DataMaster control-smoke accounting is invalid")
        committed[key] = decimal.Decimal(receipt[key])
    if (
        committed["committed_inr_before"] != decimal.Decimal("0")
        or committed["committed_inr_after"] <= decimal.Decimal("0")
        or committed["committed_inr_after"] > decimal.Decimal("4")
    ):
        raise CampaignError("DataMaster control-smoke accounting is outside its INR-4 profile")
    _assert_secret_free(receipt)
    return {
        "receipt_file_sha256": actual_file_sha,
        "receipt": dict(receipt),
    }


def _float_nonnegative(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, str))
    ):
        raise GatewayLeaseError(f"{label} is not numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GatewayLeaseError(f"{label} is not numeric") from exc
    if not math.isfinite(number) or number < 0:
        raise GatewayLeaseError(f"{label} must be finite and nonnegative")
    return number


def _exact_inr(value: Any, label: str) -> tuple[str, decimal.Decimal]:
    if not isinstance(value, str) or _EXACT_INR.fullmatch(value) is None:
        raise GatewayLeaseError(f"{label} is not an exact nonnegative INR decimal")
    number = decimal.Decimal(value)
    if not number.is_finite() or number < 0:
        raise GatewayLeaseError(f"{label} must be finite and nonnegative")
    return value, number


def _normalize_datamaster_accounting(
    value: Mapping[str, Any],
    *,
    expected_profile_id: str,
    expected_max_attempts: int,
    expected_max_inr: str,
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise GatewayLeaseError(f"{label} is not an accounting mapping")
    attempts = value.get("attempts_started")
    maximum = value.get("max_attempts")
    hashes = value.get("request_sha256")
    if value.get("profile_id") != expected_profile_id:
        raise GatewayLeaseError(f"{label} names another budget profile")
    if (
        isinstance(attempts, bool)
        or not isinstance(attempts, int)
        or isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or maximum != expected_max_attempts
        or not 0 <= attempts <= maximum
    ):
        raise GatewayLeaseError(f"{label} attempt counters are invalid")
    if (
        not isinstance(hashes, list)
        or len(hashes) != attempts
        or any(_SHA256.fullmatch(str(item)) is None for item in hashes)
    ):
        raise GatewayLeaseError(f"{label} request-hash sequence is invalid")
    if value.get("request_or_response_content_persisted") is not False:
        raise GatewayLeaseError(f"{label} does not prove content-free accounting")
    committed_text, committed = _exact_inr(
        value.get("committed_inr"), f"{label}.committed_inr"
    )
    maximum_text, maximum_inr = _exact_inr(
        value.get("max_inr"), f"{label}.max_inr"
    )
    expected_maximum_text, expected_maximum = _exact_inr(
        expected_max_inr, "frozen DataMaster max_inr"
    )
    if maximum_inr != expected_maximum or committed > maximum_inr:
        raise GatewayLeaseError(f"{label} INR counters differ from the frozen cap")
    return {
        "profile_id": expected_profile_id,
        "attempts_started": attempts,
        "max_attempts": maximum,
        "committed_inr": committed_text,
        "max_inr": (
            maximum_text
            if maximum_text == expected_maximum_text
            else format(maximum_inr, "f")
        ),
        "request_sha256": [str(item) for item in hashes],
        "request_or_response_content_persisted": False,
    }


def _datamaster_accounting_delta(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, Any]:
    before_attempts = int(before["attempts_started"])
    after_attempts = int(after["attempts_started"])
    before_hashes = list(before["request_sha256"])
    after_hashes = list(after["request_sha256"])
    if after_attempts < before_attempts or after_hashes[:before_attempts] != before_hashes:
        raise GatewayLeaseError(
            "DataMaster accounting changed its historical request-hash prefix"
        )
    if (
        after.get("profile_id") != before.get("profile_id")
        or after.get("max_attempts") != before.get("max_attempts")
        or decimal.Decimal(str(after["max_inr"]))
        != decimal.Decimal(str(before["max_inr"]))
    ):
        raise GatewayLeaseError("DataMaster accounting identity changed during the block")
    before_inr = decimal.Decimal(str(before["committed_inr"]))
    after_inr = decimal.Decimal(str(after["committed_inr"]))
    if after_inr < before_inr:
        raise GatewayLeaseError("DataMaster committed INR decreased during the block")
    return {
        "attempts_started": after_attempts - before_attempts,
        "request_sha256_suffix": after_hashes[before_attempts:],
        "committed_inr": format(after_inr - before_inr, "f"),
    }


def _datamaster_block_allowance(before: Mapping[str, Any]) -> dict[str, int]:
    remaining = int(before["max_attempts"]) - int(before["attempts_started"])
    if remaining < 8:
        raise GatewayLeaseError(
            "DataMaster profile lacks eight calls for mandatory D and SEQ trees"
        )
    optional_joint_trees = min(2, (remaining - 8) // 4)
    return {
        "mandatory_trees": 2,
        "optional_joint_trees": optional_joint_trees,
        "effective_tree_ceiling": 2 + optional_joint_trees,
        "effective_paid_call_ceiling": 8 + 4 * optional_joint_trees,
    }


def validate_gateway_lease(
    lease: GatewayLease,
    *,
    family: str,
    task_id: str,
    agent_seed: int,
    budget_config: Path,
) -> dict[str, Any]:
    expected = profile_id(family, task_id, agent_seed)
    if getattr(lease, "profile_id", None) != expected:
        raise GatewayLeaseError("gateway lease profile differs from the frozen profile")
    health = lease.health()
    if not isinstance(health, Mapping) or health.get("status") != "ok":
        raise GatewayLeaseError("budget gateway is not healthy")
    if health.get("profile_id") != expected:
        raise GatewayLeaseError("budget gateway reports another profile")
    record = _profile_record(budget_config, expected)
    attempts = health.get("attempts_started")
    if (
        isinstance(attempts, bool)
        or not isinstance(attempts, int)
        or not 0 <= attempts <= int(record["max_attempts"])
    ):
        raise GatewayLeaseError("budget gateway attempt counter is invalid or exhausted")
    committed = _float_nonnegative(health.get("committed_inr"), "committed_inr")
    if committed > float(record["max_inr"]):
        raise GatewayLeaseError("budget gateway INR counter exceeds the frozen cap")
    return dict(health)


class ManagedBudgetGateway:
    """A single-profile localhost forwarder whose ledgers contain no content."""

    def __init__(
        self,
        *,
        project_root: Path,
        budget_config: Path,
        ledger_dir: Path,
        family: str,
        task_id: str,
        agent_seed: int,
        port: int,
        upstream_base: str = "https://api.sarvam.ai/v1",
        profile_id_override: str | None = None,
    ):
        self.project_root = _absolute(project_root)
        self.budget_config = _absolute(budget_config)
        self.ledger_dir = _absolute(ledger_dir)
        if profile_id_override is None:
            self.profile_id = profile_id(family, task_id, agent_seed)
        elif (
            family == "datamaster"
            and profile_id_override == DATAMASTER_CONTROL_SMOKE_PROFILE_ID
        ):
            self.profile_id = profile_id_override
        else:
            raise GatewayLeaseError("unsupported managed-gateway profile override")
        self.family = family
        self.port = int(port)
        self.upstream_base = upstream_base.rstrip("/")
        self._local_key: str | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._record = _profile_record(self.budget_config, self.profile_id)

    @property
    def ledger_path(self) -> Path:
        return self.ledger_dir / f"{self.profile_id}.json"

    def start(self) -> None:
        if self._process is not None:
            raise GatewayLeaseError("gateway lease was started twice")
        upstream_key = os.environ.get("SARVAM_API_KEY", "").strip()
        if not upstream_key:
            raise GatewayLeaseError("SARVAM_API_KEY is absent at live gateway start")
        if self.upstream_base != "https://api.sarvam.ai/v1":
            raise GatewayLeaseError("managed production gateway requires official Sarvam")
        with socket.socket() as probe:
            probe.settimeout(0.2)
            if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                raise GatewayLeaseError("allocated localhost gateway port is already in use")
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.ledger_dir, 0o700)
        self._local_key = "sk-local-" + secrets.token_urlsafe(32)
        gateway_python = self.project_root / ".gateway-venv" / "bin" / "python"
        python = gateway_python if gateway_python.is_file() else Path(sys.executable)
        command = [
            os.fspath(python),
            os.fspath(self.project_root / "gateway" / "budget_forwarder.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--profile-id",
            self.profile_id,
            "--max-attempts",
            str(self._record["max_attempts"]),
            "--max-inr",
            str(self._record["max_inr"]),
            "--max-completion-tokens",
            str(self._record["max_completion_tokens"]),
            "--context-window-tokens",
            str(self._record["context_window_tokens"]),
            "--ledger",
            os.fspath(self.ledger_path),
            "--upstream-base",
            self.upstream_base,
            "--pilot-budget-config",
            os.fspath(self.budget_config),
            "--pilot-ledger-dir",
            os.fspath(self.ledger_dir),
        ]
        child_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", os.fspath(self.project_root)),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "SARVAM_API_KEY": upstream_key,
            "BUDGET_PROXY_LOCAL_KEY": self._local_key,
        }
        for optional in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
            if optional in os.environ:
                child_env[optional] = os.environ[optional]
        self._process = subprocess.Popen(
            command,
            cwd=self.project_root,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        for _ in range(100):
            if self._process.poll() is not None:
                self.stop()
                raise GatewayLeaseError("budget gateway exited during startup")
            try:
                self.health()
                return
            except GatewayLeaseError:
                time.sleep(0.1)
        self.stop()
        raise GatewayLeaseError("budget gateway did not become healthy")

    def health(self) -> Mapping[str, Any]:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.port}/health", timeout=1.0
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise GatewayLeaseError("budget gateway health check failed") from exc
        if not isinstance(payload, dict):
            raise GatewayLeaseError("budget gateway health response is invalid")
        return payload

    def environment(self) -> Mapping[str, str]:
        if not self._local_key:
            raise GatewayLeaseError("gateway environment requested before start")
        base = f"http://127.0.0.1:{self.port}/v1"
        return {
            "DATA_AGENT_BASE_URL": base,
            "DATA_AGENT_API_KEY": self._local_key,
            "DATA_AGENT_BUDGET_PROFILE_ID": self.profile_id,
            "LLM_BASE_URL": base,
            "LLM_API_KEY": self._local_key,
            "LLM_MODEL": SARVAM_MODEL,
            "LLM_BUDGET_PROFILE_ID": self.profile_id,
        }

    def accounting_snapshot(self) -> Mapping[str, Any]:
        health = dict(self.health())
        try:
            ledger = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GatewayLeaseError("content-free budget ledger is unreadable") from exc
        entries = ledger.get("entries") if isinstance(ledger, Mapping) else None
        if not isinstance(entries, list) or any(
            not isinstance(entry, Mapping)
            or _SHA256.fullmatch(str(entry.get("body_sha256", ""))) is None
            for entry in entries
        ):
            raise GatewayLeaseError("content-free budget ledger request hashes are invalid")
        request_hashes = [str(entry["body_sha256"]) for entry in entries]
        if len(request_hashes) != health.get("attempts_started"):
            raise GatewayLeaseError("budget ledger count and request hashes disagree")
        return {
            "profile_id": health.get("profile_id"),
            "attempts_started": health.get("attempts_started"),
            "max_attempts": health.get("max_attempts"),
            "committed_inr": health.get("committed_inr"),
            "max_inr": health.get("max_inr"),
            "request_sha256": request_hashes,
            "request_or_response_content_persisted": False,
        }

    def usage_snapshot(self) -> Mapping[str, float]:
        health = self.health()
        prompt = completion = 0
        try:
            state = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GatewayLeaseError("content-free budget ledger is unreadable") from exc
        entries = state.get("entries") if isinstance(state, dict) else None
        if not isinstance(entries, list):
            raise GatewayLeaseError("content-free budget ledger entries are invalid")
        for entry in entries:
            usage = entry.get("usage") if isinstance(entry, dict) else None
            if isinstance(usage, dict):
                prompt += int(usage.get("prompt_tokens", 0))
                completion += int(usage.get("completion_tokens", 0))
        return {
            "input_tokens": float(prompt),
            "output_tokens": float(completion),
            "inr": _float_nonnegative(health.get("committed_inr"), "committed_inr"),
        }

    def complete(self, provider_body: Mapping[str, Any]) -> Mapping[str, Any]:
        if not self._local_key:
            raise GatewayLeaseError("gateway completion requested before start")
        accounting = self.accounting_snapshot()
        attempts = accounting.get("attempts_started")
        maximum = accounting.get("max_attempts")
        if (
            isinstance(attempts, int)
            and not isinstance(attempts, bool)
            and isinstance(maximum, int)
            and not isinstance(maximum, bool)
            and attempts >= maximum
        ):
            raise GatewayLeaseError("frozen Sarvam profile is exhausted")
        encoded = _canonical_bytes(provider_body).rstrip(b"\n")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=encoded,
            headers={
                "authorization": "Bearer " + self._local_key,
                "content-type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=65.0) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                raise GatewayLeaseError("frozen Sarvam profile is exhausted") from None
            raise GatewayLeaseError("budget gateway rejected an A-open request") from None
        except Exception as exc:
            raise GatewayLeaseError("budget gateway A-open request failed") from exc
        if not isinstance(payload, dict):
            raise GatewayLeaseError("budget gateway returned a non-object completion")
        return payload

    def stop(self) -> None:
        process, self._process = self._process, None
        self._local_key = None
        if process is None or process.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def _contains_forbidden_outcome(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold()
            if normalized in _FORBIDDEN_OUTCOME_KEYS or "private" in normalized:
                return True
            if _contains_forbidden_outcome(item):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_contains_forbidden_outcome(item) for item in value)
    return False


def _assert_secret_free(value: Any) -> None:
    encoded = _canonical_bytes(value).decode("utf-8")
    candidates = [os.environ.get("SARVAM_API_KEY", "")]
    if any(secret and secret in encoded for secret in candidates) or _SECRET_TOKEN.search(encoded):
        raise PlannerCacheError("planner response resembled secret material; nothing was persisted")
    def credential_key(item: Any) -> bool:
        if isinstance(item, Mapping):
            return any(
                str(key).casefold() in {
                    "api_key",
                    "authorization",
                    "credential",
                    "password",
                    "secret",
                    "token",
                }
                or credential_key(child)
                for key, child in item.items()
            )
        if isinstance(item, (list, tuple)):
            return any(credential_key(child) for child in item)
        return False

    if credential_key(value):
        raise PlannerCacheError("planner response contains a credential-like field")


class MemoizingPlannerTransport:
    """Outcome-blind, content-addressed manager/designer transport.

    The delegate is paid at most once for each of the two frozen stages.  The
    durable cache can be reused by M, SEQ, JOINT, and an immutable resume.
    """

    def __init__(
        self,
        delegate: Any,
        *,
        cache_dir: Path,
        task_id: str,
        agent_seed: int,
        frozen_profile_id: str,
    ):
        _validate_block_identity(task_id, agent_seed)
        expected = profile_id("aopen", task_id, agent_seed)
        if frozen_profile_id != expected:
            raise PlannerCacheError("memo transport received a non-frozen A-open profile")
        if not callable(getattr(delegate, "complete", None)):
            raise PlannerCacheError("planner delegate lacks complete()")
        if not callable(getattr(delegate, "usage_summary", None)):
            raise PlannerCacheError("planner delegate lacks usage_summary()")
        self.delegate = delegate
        self.cache_dir = _absolute(cache_dir)
        self.task_id = task_id
        self.agent_seed = agent_seed
        self.profile_id = frozen_profile_id
        self.paid_calls = 0

    def usage_summary(self) -> Mapping[str, float]:
        value = self.delegate.usage_summary()
        if not isinstance(value, Mapping) or set(value) != {
            "input_tokens",
            "output_tokens",
            "inr",
        }:
            raise PlannerCacheError("planner delegate usage schema changed")
        return {key: _float_nonnegative(value[key], key) for key in value}

    def _stage(self, request: Mapping[str, Any]) -> str:
        metadata = request.get("metadata")
        if not isinstance(metadata, Mapping):
            raise PlannerCacheError("A-open request lacks frozen metadata")
        stage = metadata.get("stage")
        if stage not in {"manager", "designer"}:
            raise PlannerCacheError("only manager/designer may use the paid planning cache")
        if metadata.get("agent_seed") != self.agent_seed:
            raise PlannerCacheError("A-open request seed differs from the block")
        return str(stage)

    def complete(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        if not isinstance(request, Mapping) or _contains_forbidden_outcome(request):
            raise PlannerCacheError("planning request contains an outcome/private field")
        stage = self._stage(request)
        provider_body, request_sha = _sarvam_forward_body(request)
        stage_root = self.cache_dir / stage
        stage_root.mkdir(parents=True, exist_ok=True)
        os.chmod(stage_root, 0o700)
        lock_path = stage_root / ".lock"
        lock_descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX)
            existing = tuple(sorted(stage_root.glob("*.json")))
            target = stage_root / f"{request_sha}.json"
            if existing and target not in existing:
                raise CampaignResumeError(
                    f"outcome-free {stage} request changed after its first paid call"
                )
            if target.is_file():
                record = _read_object(target)
                return self._validate_record(record, stage, request_sha)
            response = self.delegate.complete(provider_body)
            if not isinstance(response, Mapping):
                raise PlannerCacheError("planner delegate returned a non-object")
            response = dict(response)
            _assert_secret_free(response)
            response_sha = _sha256(response)
            body = {
                "schema_version": SCHEMA_VERSION,
                "cache_version": PLANNER_CACHE_VERSION,
                "task_id": self.task_id,
                "agent_seed": self.agent_seed,
                "stage": stage,
                "profile_id": self.profile_id,
                "request_sha256": request_sha,
                "response_sha256": response_sha,
                "response": response,
            }
            body["record_sha256"] = _sha256(body)
            _write_once_json(target, body)
            os.chmod(target, 0o400)
            self.paid_calls += 1
            return dict(response)
        finally:
            fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
            os.close(lock_descriptor)

    def _validate_record(
        self, record: Mapping[str, Any], stage: str, request_sha: str
    ) -> dict[str, Any]:
        response = record.get("response")
        unsigned = dict(record)
        record_sha = unsigned.pop("record_sha256", None)
        if (
            record.get("schema_version") != SCHEMA_VERSION
            or record.get("cache_version") != PLANNER_CACHE_VERSION
            or record.get("task_id") != self.task_id
            or record.get("agent_seed") != self.agent_seed
            or record.get("stage") != stage
            or record.get("profile_id") != self.profile_id
            or record.get("request_sha256") != request_sha
            or not isinstance(response, Mapping)
            or record.get("response_sha256") != _sha256(response)
            or record_sha != _sha256(unsigned)
        ):
            raise CampaignResumeError("content-addressed planner cache failed verification")
        _assert_secret_free(response)
        return dict(response)


class GatewayPlannerDelegate:
    def __init__(self, lease: GatewayLease):
        self.lease = lease

    def complete(self, provider_body: Mapping[str, Any]) -> Mapping[str, Any]:
        complete = getattr(self.lease, "complete", None)
        if not callable(complete):
            raise GatewayLeaseError("A-open gateway lease cannot send completions")
        return complete(provider_body)

    def usage_summary(self) -> Mapping[str, float]:
        return self.lease.usage_snapshot()


@contextlib.contextmanager
def _scoped_environment(values: Mapping[str, str], *, strip_kaggle: bool) -> Iterator[None]:
    original = dict(os.environ)
    try:
        if strip_kaggle:
            for key in tuple(os.environ):
                if key.startswith(_KAGGLE_ENV_PREFIXES):
                    os.environ.pop(key, None)
        # The direct DataMaster process may use only its localhost credential.
        os.environ.pop("SARVAM_API_KEY", None)
        for key, value in values.items():
            if not isinstance(key, str) or not isinstance(value, str) or not value:
                raise GatewayLeaseError("gateway environment contains an invalid entry")
            os.environ[key] = value
        yield
    finally:
        os.environ.clear()
        os.environ.update(original)


class MeteredDataMasterRunner:
    def __init__(
        self,
        lease: GatewayLease,
        *,
        task_id: str,
        agent_seed: int,
        budget_config: Path,
        delegate: Callable[[DataMasterRunSpec], Mapping[str, Any]] = execute_released_datamaster,
    ):
        self.lease = lease
        self.task_id = task_id
        self.agent_seed = agent_seed
        self.budget_config = budget_config
        self.delegate = delegate
        self.profile_id = profile_id("datamaster", task_id, agent_seed)

    def __call__(self, spec: DataMasterRunSpec) -> Mapping[str, Any]:
        if spec.task_id != self.task_id or spec.agent_seed != self.agent_seed:
            raise GatewayLeaseError("DataMaster runner received another block")
        health = validate_gateway_lease(
            self.lease,
            family="datamaster",
            task_id=self.task_id,
            agent_seed=self.agent_seed,
            budget_config=self.budget_config,
        )
        remaining_attempts = int(health["max_attempts"]) - int(
            health["attempts_started"]
        )
        if remaining_attempts < 4:
            raise GatewayLeaseError(
                "DataMaster budget profile lacks four attempts for a released-tree run"
            )
        effective = dataclasses.replace(spec, profile_id=self.profile_id)
        effective.validate()
        environment = self.lease.environment()
        if environment.get("LLM_BUDGET_PROFILE_ID") != self.profile_id:
            raise GatewayLeaseError("DataMaster localhost environment names another profile")
        with _scoped_environment(environment, strip_kaggle=True):
            payload = self.delegate(effective)
        after_health = validate_gateway_lease(
            self.lease,
            family="datamaster",
            task_id=self.task_id,
            agent_seed=self.agent_seed,
            budget_config=self.budget_config,
        )
        if not isinstance(payload, Mapping):
            raise GatewayLeaseError("DataMaster returned a non-object payload")
        audit = payload.get("audit")
        router = audit.get("protocol_router") if isinstance(audit, Mapping) else None
        if payload.get("status") == "completed" and (
            int(after_health["attempts_started"]) - int(health["attempts_started"]) != 4
            or not isinstance(audit, Mapping)
            or audit.get("protocol_control_passed") is not True
            or not isinstance(router, Mapping)
            or router.get("role") != CONTROL_ADAPTER_ID
            or router.get("paid_proposal_count") != 4
            or not isinstance(router.get("paid_request_sha256"), list)
            or len(router["paid_request_sha256"]) != 4
        ):
            raise DataMasterProtocolControlError(
                "completed released DataMaster tree lacks exactly four audited paid proposals"
            )
        return payload


@dataclasses.dataclass(frozen=True)
class BlockOutcome:
    task_id: str
    agent_seed: int
    status: str
    successful_arms: tuple[str, ...]
    failed_arms: tuple[str, ...]
    block_root: Path
    aopen_accounting: Mapping[str, Any]
    datamaster_accounting: Mapping[str, Any]
    resumed_arms: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return self.status == "complete" and not self.failed_arms


def _result_arm_status(result: TrackABlockResult) -> tuple[tuple[str, ...], tuple[str, ...]]:
    by_id = {observation.observation_id: observation for observation in result.observations}
    success: list[str] = []
    failed: list[str] = []
    for closed in result.closed_runs:
        observation = by_id.get(closed.selected_observation_id)
        if observation is not None and observation.status == "complete":
            success.append(closed.arm)
        else:
            failed.append(closed.arm)
    return tuple(sorted(success)), tuple(sorted(failed))


def _verify_receipt_hash(receipt: Mapping[str, Any]) -> None:
    unsigned = dict(receipt)
    recorded = unsigned.pop("receipt_sha256", None)
    if recorded != _sha256(unsigned):
        raise CampaignResumeError("campaign block receipt hash is absent or invalid")


def _file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise CampaignResumeError(f"block evidence file is absent or unsafe: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _block_evidence_root(block_root: Path) -> str:
    """Hash the Track-A ledgers, all closure receipts, and closed artifacts."""

    root = _absolute(block_root)
    records: list[dict[str, str]] = []
    for relative in (
        "campaign_block.json",
        "invocation.json",
        "execution_order.json",
        "observations.jsonl",
        "closed_runs.jsonl",
    ):
        path = root / relative
        records.append({"path": relative, "sha256": _file_sha256(path)})
    for arm in ARMS:
        relative = f"arms/{arm}/closure.json"
        closure_path = root / relative
        closure = _read_object(closure_path)
        artifact_relative = Path(str(closure.get("artifact_relative", "")))
        if (
            artifact_relative.is_absolute()
            or not artifact_relative.parts
            or ".." in artifact_relative.parts
        ):
            raise CampaignResumeError("closure artifact path escapes its arm")
        artifact = root / "arms" / arm / artifact_relative
        artifact_sha = _file_sha256(artifact)
        if artifact_sha != closure.get("artifact_sha256"):
            raise CampaignResumeError("closed artifact differs from its closure receipt")
        records.extend(
            (
                {"path": relative, "sha256": _file_sha256(closure_path)},
                {
                    "path": f"arms/{arm}/{artifact_relative.as_posix()}",
                    "sha256": artifact_sha,
                },
            )
        )
    return _sha256(records)


def _load_released_baseline(config: CampaignConfig, task_id: str) -> Any:
    """Import the real baseline lazily so validation/status need no task runtime."""

    try:
        module = importlib.import_module("src.jsmb_released_baseline")
    except ImportError as exc:
        raise CampaignError("released baseline provider module is unavailable") from exc
    production_factory = getattr(module, "build_released_initial_baseline", None)
    if callable(production_factory):
        return production_factory(
            task_id=task_id,
            reference_dir=_absolute(config.reference_dir),
            data_root=_absolute(config.data_root),
            timeout_s=5400,
            memory_gib=32,
            gpu_device=config.gpu_device,
        )
    for name in (
        "build_released_baseline_provider",
        "build_released_initial_provider",
        "create_provider",
    ):
        factory = getattr(module, name, None)
        if callable(factory):
            try:
                return factory(task_id=task_id)
            except TypeError:
                return factory(task_id)
    provider_class = getattr(module, "ReleasedBaselineProvider", None)
    if callable(provider_class):
        return provider_class(task_id=task_id)
    raise CampaignError("released baseline module exposes no supported provider factory")


def _default_gateway_factory(
    config: CampaignConfig,
    *,
    family: str,
    task_id: str,
    agent_seed: int,
    port: int,
) -> GatewayLease:
    return ManagedBudgetGateway(
        project_root=config.project_root,
        budget_config=config.budget_config,
        ledger_dir=config.ledger_dir,
        family=family,
        task_id=task_id,
        agent_seed=agent_seed,
        port=port,
        upstream_base=config.upstream_base,
    )


GatewayFactory = Callable[[str, str, int, int], GatewayLease]


def _block_index(task_id: str, agent_seed: int) -> int:
    return campaign_blocks().index((task_id, agent_seed))


def _block_task_hashes(config: CampaignConfig, task_id: str) -> dict[str, str]:
    prepared = _absolute(config.data_root) / task_id / "prepared"
    if (prepared / "private").exists():
        raise CampaignError("private data is forbidden in a Track-A worker")
    manifest = discover_public_task(_absolute(config.data_root), task_id)
    return {
        "public_split_sha256": manifest.public_tree_sha256,
        "rules_sha256": manifest.rules_sha256,
    }


def _block_approved_sources_root(
    config: CampaignConfig, task_id: str
) -> Path | None:
    root = (
        _absolute(config.approved_sources_root) / task_id
        if config.approved_sources_root is not None
        else _absolute(config.data_root) / ".jsmb_approved_sources" / task_id
    )
    if config.approved_sources_root is not None and (
        root.is_symlink() or not root.is_dir()
    ):
        raise CampaignError(
            f"explicit approved-source base has no real task directory for {task_id}"
        )
    if root.is_symlink():
        raise CampaignError("task approved-source directory may not be a symlink")
    return root if root.is_dir() else None


def _bind_datamaster_accounting_baseline(
    *,
    block_record_path: Path,
    static_request: Mapping[str, Any],
    observed_accounting: Mapping[str, Any],
    expected_profile: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    expected_profile_id = str(static_request["datamaster_profile_id"])
    expected_max_attempts = int(expected_profile["max_attempts"])
    expected_max_inr = str(expected_profile["max_inr"])
    observed = _normalize_datamaster_accounting(
        observed_accounting,
        expected_profile_id=expected_profile_id,
        expected_max_attempts=expected_max_attempts,
        expected_max_inr=expected_max_inr,
        label="DataMaster accounting observed before block execution",
    )
    if block_record_path.is_file():
        existing = _read_object(block_record_path)
        if any(existing.get(key) != value for key, value in static_request.items()):
            raise CampaignResumeError(
                "existing campaign block differs from this invocation"
            )
        raw_before = existing.get("datamaster_accounting_before")
        if not isinstance(raw_before, Mapping):
            raise CampaignResumeError(
                "existing campaign block predates historical accounting binding"
            )
        before = _normalize_datamaster_accounting(
            raw_before,
            expected_profile_id=expected_profile_id,
            expected_max_attempts=expected_max_attempts,
            expected_max_inr=expected_max_inr,
            label="frozen DataMaster accounting baseline",
        )
        # A partial durable resume may have consumed calls, but every prior
        # request must remain the exact frozen prefix.
        _datamaster_accounting_delta(before, observed)
    else:
        before = observed
    allowance = _datamaster_block_allowance(before)
    request = {
        **dict(static_request),
        "datamaster_accounting_before": before,
        "datamaster_effective_tree_count_ceiling": allowance[
            "effective_tree_ceiling"
        ],
        "datamaster_effective_paid_call_ceiling": allowance[
            "effective_paid_call_ceiling"
        ],
        "datamaster_optional_joint_tree_ceiling": allowance[
            "optional_joint_trees"
        ],
    }
    if block_record_path.is_file() and _read_object(block_record_path) != request:
        raise CampaignResumeError(
            "existing campaign block accounting allowance changed"
        )
    return request, before, allowance


def run_production_block(
    config: CampaignConfig,
    task_id: str,
    agent_seed: int,
    *,
    gateway_factory: GatewayFactory | None = None,
    baseline_provider: Any = None,
    datamaster_delegate: Callable[[DataMasterRunSpec], Mapping[str, Any]] = execute_released_datamaster,
    bundle_builder: Callable[..., Any] = build_production_bundle,
    block_runner: Callable[..., TrackABlockResult] = run_track_a_block,
) -> BlockOutcome:
    """Execute/resume one five-arm block through frozen live providers."""

    config.validate()
    _validate_block_identity(task_id, agent_seed)
    _require_launch_bindings(config, task_id, agent_seed)
    task_hashes = _block_task_hashes(config, task_id)
    approved_sources_root = _block_approved_sources_root(config, task_id)
    approved_manifest = (
        approved_sources_root / "approved_sources.json"
        if approved_sources_root is not None
        else None
    )
    block_root = (
        _absolute(config.output_root) / task_id / f"agent-seed-{agent_seed}"
    )
    planner_migration_binding = _validate_planner_migration_receipt(
        config,
        task_id=task_id,
        agent_seed=agent_seed,
        task_hashes=task_hashes,
    )
    control_smoke_binding = _validate_datamaster_control_smoke_receipt(config)
    request = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": CAMPAIGN_ID,
        "task_id": task_id,
        "agent_seed": agent_seed,
        "training_seed": deterministic_training_seed(task_id, agent_seed),
        "randomization_seed": deterministic_randomization_seed(task_id, agent_seed),
        "arm_order_salt": ARM_ORDER_SALT,
        "output_domain_adapter_id": OUTPUT_DOMAIN_ADAPTER_ID,
        "output_domain_adapter": task_output_domain_adapter(task_id),
        "task_hashes": task_hashes,
        "environment_sha256": config.environment_sha256,
        "dependencies_sha256": config.dependencies_sha256,
        "aopen_profile_id": profile_id("aopen", task_id, agent_seed),
        "datamaster_profile_id": profile_id("datamaster", task_id, agent_seed),
        "planner_paid_call_ceiling": 2,
        "datamaster_mandatory_tree_minimum": 2,
        "datamaster_tree_count_ceiling": 4,
        "datamaster_paid_calls_per_tree": 4,
        "datamaster_paid_call_ceiling": 16,
        "datamaster_control_identity": CONTROL_ADAPTER_ID,
        "datamaster_paid_request_transform_identity": (
            PAID_REQUEST_TRANSFORM_ID
        ),
        "protocol_amendment_file_sha256": PROTOCOL_AMENDMENT_FILE_SHA256,
        "invalidated_campaign_file_sha256": INVALIDATED_CAMPAIGN_FILE_SHA256,
        "threads": config.threads,
        "private_data_on_gpu": False,
        "approved_sources_manifest_sha256": (
            hashlib.sha256(approved_manifest.read_bytes()).hexdigest()
            if approved_manifest is not None and approved_manifest.is_file()
            else None
        ),
    }
    if config.snapshot_receipt_sha256 is not None:
        request["snapshot_receipt_sha256"] = config.snapshot_receipt_sha256
    if config.datamaster_control_preflight_sha256 is not None:
        request["datamaster_control_preflight_sha256"] = (
            config.datamaster_control_preflight_sha256
        )
    if planner_migration_binding is not None:
        request["planner_migration_receipt_file_sha256"] = (
            planner_migration_binding["receipt_file_sha256"]
        )
        request["planner_migration_receipt"] = planner_migration_binding["receipt"]
    if control_smoke_binding is not None:
        request["datamaster_control_smoke_receipt_file_sha256"] = (
            control_smoke_binding["receipt_file_sha256"]
        )
        request["datamaster_control_smoke_receipt"] = control_smoke_binding["receipt"]
    terminal_receipt = block_root / "campaign_receipt.json"
    if terminal_receipt.is_file():
        receipt = _read_object(terminal_receipt)
        _verify_receipt_hash(receipt)
        if receipt.get("block_evidence_root") != _block_evidence_root(block_root):
            raise CampaignResumeError("terminal block evidence root changed")
        if any(receipt.get(key) != value for key, value in request.items()):
            raise CampaignResumeError("terminal campaign block differs from this invocation")
        success = tuple(sorted(str(item) for item in receipt.get("successful_arms", [])))
        failed = tuple(sorted(str(item) for item in receipt.get("failed_arms", [])))
        state = (
            "complete"
            if receipt.get("status") == "complete"
            and set(success) == set(ARMS)
            and not failed
            else "failed"
        )
        return BlockOutcome(
            task_id=task_id,
            agent_seed=agent_seed,
            status=state,
            successful_arms=success,
            failed_arms=failed,
            block_root=block_root,
            aopen_accounting=dict(receipt.get("aopen_accounting", {})),
            datamaster_accounting=dict(receipt.get("datamaster_accounting", {})),
            resumed_arms=tuple(success),
        )
    index = _block_index(task_id, agent_seed)
    ports = (config.gateway_base_port + 2 * index, config.gateway_base_port + 2 * index + 1)
    factory = gateway_factory or (
        lambda family, task, seed, port: _default_gateway_factory(
            config, family=family, task_id=task, agent_seed=seed, port=port
        )
    )
    aopen = factory("aopen", task_id, agent_seed, ports[0])
    datamaster = factory("datamaster", task_id, agent_seed, ports[1])
    started: list[GatewayLease] = []
    try:
        for lease, family in ((aopen, "aopen"), (datamaster, "datamaster")):
            lease.start()
            started.append(lease)
            validate_gateway_lease(
                lease,
                family=family,
                task_id=task_id,
                agent_seed=agent_seed,
                budget_config=_absolute(config.budget_config),
            )
        datamaster_profile = _profile_record(
            _absolute(config.budget_config),
            profile_id("datamaster", task_id, agent_seed),
        )
        request, datamaster_accounting_before, datamaster_allowance = (
            _bind_datamaster_accounting_baseline(
                block_record_path=block_root / "campaign_block.json",
                static_request=request,
                observed_accounting=datamaster.accounting_snapshot(),
                expected_profile=datamaster_profile,
            )
        )
        planner = MemoizingPlannerTransport(
            GatewayPlannerDelegate(aopen),
            cache_dir=(
                _absolute(config.output_root)
                / "planning_cache"
                / task_id
                / f"agent-seed-{agent_seed}"
            ),
            task_id=task_id,
            agent_seed=agent_seed,
            frozen_profile_id=profile_id("aopen", task_id, agent_seed),
        )
        dm_runner = MeteredDataMasterRunner(
            datamaster,
            task_id=task_id,
            agent_seed=agent_seed,
            budget_config=_absolute(config.budget_config),
            delegate=datamaster_delegate,
        )
        provider = (
            baseline_provider
            if baseline_provider is not None
            else _load_released_baseline(config, task_id)
        )
        production = ProductionConfig(
            task_id=task_id,
            agent_seed=agent_seed,
            training_seed=deterministic_training_seed(task_id, agent_seed),
            data_root=_absolute(config.data_root),
            output_root=_absolute(config.output_root),
            reference_dir=_absolute(config.reference_dir),
            planner_mode="manager_designer",
            planner_transport=planner,
            baseline_provider=provider,
            datamaster_runner=dm_runner,
            datamaster_usage_snapshot=datamaster.usage_snapshot,
            allow_unmetered_mock=False,
            fidelity="full",
            threads=config.threads,
            gpu_device=config.gpu_device,
            joint_budget_s=config.joint_budget_s,
            joint_max_steps=config.joint_max_steps,
            joint_datamaster_tree_ceiling=datamaster_allowance[
                "optional_joint_trees"
            ],
            expected_cell_cost_s=config.expected_cell_cost_s,
            approved_sources_root=approved_sources_root,
        )
        bundle = bundle_builder(
            production,
            environment_sha256=config.environment_sha256,
            dependencies_sha256=config.dependencies_sha256,
        )
        block_spec = dataclasses.replace(
            bundle.block_spec,
            randomization_seed=deterministic_randomization_seed(task_id, agent_seed),
        )
        if (
            production.training_seed != request["training_seed"]
            or block_spec.randomization_seed != request["randomization_seed"]
        ):
            raise CampaignError("production seed binding differs from the frozen request")
        _write_once_json(block_root / "campaign_block.json", request)
        thread_values = {key: str(config.threads) for key in _THREAD_ENV}
        with _scoped_environment(thread_values, strip_kaggle=True):
            result = block_runner(block_spec, bundle.executors)
        success, failed = _result_arm_status(result)
        aopen_accounting = dict(aopen.accounting_snapshot())
        datamaster_accounting = _normalize_datamaster_accounting(
            datamaster.accounting_snapshot(),
            expected_profile_id=profile_id("datamaster", task_id, agent_seed),
            expected_max_attempts=int(datamaster_profile["max_attempts"]),
            expected_max_inr=str(datamaster_profile["max_inr"]),
            label="DataMaster accounting observed after block execution",
        )
        datamaster_accounting_delta = _datamaster_accounting_delta(
            datamaster_accounting_before, datamaster_accounting
        )
        attempts = aopen_accounting.get("attempts_started")
        # A fully successful block must have exactly manager + designer.  Cache
        # hits on immutable resume keep the same durable count.
        if not failed and attempts != 2:
            raise GatewayLeaseError(
                "successful Track-A block did not account for exactly two A-open paid calls"
            )
        dm_attempts = datamaster_accounting_delta["attempts_started"]
        dm_hashes = datamaster_accounting_delta["request_sha256_suffix"]
        allowed_successful_deltas = {
            attempts
            for attempts in (8, 12, 16)
            if attempts
            <= datamaster_allowance["effective_paid_call_ceiling"]
        }
        if not failed and (
            isinstance(dm_attempts, bool)
            or not isinstance(dm_attempts, int)
            or dm_attempts not in allowed_successful_deltas
        ):
            raise GatewayLeaseError(
                "successful Track-A block must account for two mandatory released "
                "trees plus the historically affordable U3 trees"
            )
        if not failed and (
            not isinstance(dm_hashes, list)
            or len(dm_hashes) != dm_attempts
            or any(_SHA256.fullmatch(str(item)) is None for item in dm_hashes)
            or datamaster_accounting.get("request_or_response_content_persisted")
            is not False
        ):
            raise GatewayLeaseError(
                "successful Track-A block lacks one content-free request hash per "
                "metered DataMaster call"
            )
        receipt = {
            **request,
            "status": "complete" if not failed and set(success) == set(ARMS) else "failed",
            "successful_arms": list(success),
            "failed_arms": list(failed),
            "aopen_accounting": aopen_accounting,
            "datamaster_accounting": datamaster_accounting,
            "datamaster_accounting_after": datamaster_accounting,
            "datamaster_accounting_delta": datamaster_accounting_delta,
            "planning_cache_paid_calls_this_process": planner.paid_calls,
            "resumed_arms": list(result.resumed_arms),
            "block_evidence_root": _block_evidence_root(result.block_root),
        }
        receipt["receipt_sha256"] = _sha256(receipt)
        _assert_secret_free(receipt)
        _write_once_json(block_root / "campaign_receipt.json", receipt)
        return BlockOutcome(
            task_id=task_id,
            agent_seed=agent_seed,
            status=str(receipt["status"]),
            successful_arms=success,
            failed_arms=failed,
            block_root=result.block_root,
            aopen_accounting=aopen_accounting,
            datamaster_accounting=datamaster_accounting,
            resumed_arms=result.resumed_arms,
        )
    finally:
        for lease in reversed(started):
            with contextlib.suppress(Exception):
                lease.stop()


@dataclasses.dataclass(frozen=True)
class BlockStatus:
    task_id: str
    agent_seed: int
    state: str
    successful_arms: tuple[str, ...]
    failed_arms: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class CampaignStatus:
    blocks: tuple[BlockStatus, ...]
    campaign_id: str = CAMPAIGN_ID

    @property
    def complete(self) -> int:
        return sum(item.state == "complete" for item in self.blocks)

    @property
    def failed(self) -> int:
        return sum(item.state == "failed" for item in self.blocks)

    @property
    def pending(self) -> int:
        return len(self.blocks) - self.complete - self.failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": self.campaign_id,
            "frame_blocks": len(self.blocks),
            "complete_blocks": self.complete,
            "failed_blocks": self.failed,
            "pending_blocks": self.pending,
            "campaign_complete": self.complete == len(self.blocks) and self.failed == 0,
            "blocks": [dataclasses.asdict(item) for item in self.blocks],
        }


@dataclasses.dataclass(frozen=True)
class WorkerStatus:
    """Content-free status for one durable Track-A dispatcher shard."""

    worker_id: int
    blocks: tuple[BlockStatus, ...]
    campaign_id: str = CAMPAIGN_ID

    @property
    def complete(self) -> int:
        return sum(item.state == "complete" for item in self.blocks)

    @property
    def failed(self) -> int:
        return sum(item.state == "failed" for item in self.blocks)

    @property
    def pending(self) -> int:
        return len(self.blocks) - self.complete - self.failed

    @property
    def succeeded(self) -> bool:
        return self.complete == len(self.blocks) and self.failed == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": self.campaign_id,
            "worker_id": self.worker_id,
            "assigned_blocks": len(self.blocks),
            "complete_blocks": self.complete,
            "failed_blocks": self.failed,
            "pending_blocks": self.pending,
            "worker_complete": self.succeeded,
            "blocks": [dataclasses.asdict(item) for item in self.blocks],
        }


def campaign_status(output_root: Path) -> CampaignStatus:
    output = _absolute(output_root)
    campaign_id = CAMPAIGN_ID
    campaign_manifest = output / "campaign.json"
    if campaign_manifest.exists():
        manifest = _read_object(campaign_manifest)
        candidate = manifest.get("campaign_id")
        if (
            manifest.get("schema_version") != SCHEMA_VERSION
            or not isinstance(candidate, str)
            or _CAMPAIGN_ID_RE.fullmatch(candidate) is None
        ):
            raise CampaignResumeError("campaign manifest identity is invalid")
        campaign_id = candidate
    statuses: list[BlockStatus] = []
    for task_id, agent_seed in campaign_blocks():
        root = output / task_id / f"agent-seed-{agent_seed}"
        receipt = root / "campaign_receipt.json"
        if receipt.is_file():
            try:
                value = _read_object(receipt)
                _verify_receipt_hash(value)
                if value.get("campaign_id") != campaign_id:
                    raise CampaignResumeError("campaign block belongs to another campaign")
                if value.get("block_evidence_root") != _block_evidence_root(root):
                    raise CampaignResumeError("campaign block evidence root changed")
                success = tuple(sorted(str(item) for item in value.get("successful_arms", [])))
                failed = tuple(sorted(str(item) for item in value.get("failed_arms", [])))
                state = "complete" if value.get("status") == "complete" and set(success) == set(ARMS) and not failed else "failed"
            except CampaignResumeError:
                success, failed, state = (), tuple(ARMS), "failed"
        elif root.exists():
            success, failed, state = (), (), "partial"
        else:
            success, failed, state = (), (), "pending"
        statuses.append(BlockStatus(task_id, agent_seed, state, success, failed))
    return CampaignStatus(tuple(statuses), campaign_id)


def worker_status(output_root: Path, worker_id: int) -> WorkerStatus:
    """Read one shard without exposing task rows or provider content."""

    assigned = frozenset(worker_blocks(worker_id))
    campaign = campaign_status(output_root)
    blocks = tuple(
        item
        for item in campaign.blocks
        if (item.task_id, item.agent_seed) in assigned
    )
    if len(blocks) != len(assigned):
        raise CampaignResumeError("worker shard status does not cover its locked frame")
    return WorkerStatus(worker_id, blocks, campaign.campaign_id)


@contextlib.contextmanager
def _worker_runtime_lease(output_root: Path, worker_id: int) -> Iterator[None]:
    """Prevent two durable jobs from claiming the same shard concurrently."""

    worker_blocks(worker_id)
    lock_root = _absolute(output_root) / ".track-a-worker-locks"
    lock_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if lock_root.is_symlink() or not lock_root.is_dir():
        raise CampaignError("Track-A worker lock root is unsafe")
    lock_path = lock_root / f"worker-{worker_id}.lock"
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise CampaignError("Track-A worker lock is unavailable") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise CampaignError("Track-A worker lock is not a regular file")
        os.fchmod(descriptor, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CampaignError(
                f"Track-A worker {worker_id} is already active"
            ) from None
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def prepare_campaign(config: CampaignConfig) -> dict[str, Any]:
    config.validate(require_all_data=True)
    task_hashes = validate_task_frame(config)
    payload = config.to_payload(task_hashes)
    _assert_secret_free(payload)
    _write_once_json(_absolute(config.output_root) / "campaign.json", payload)
    return payload


def _config_payload(config: CampaignConfig) -> dict[str, Any]:
    return {
        field.name: (
            os.fspath(getattr(config, field.name))
            if isinstance(getattr(config, field.name), Path)
            else getattr(config, field.name)
        )
        for field in dataclasses.fields(config)
    }


def _config_from_payload(value: Mapping[str, Any]) -> CampaignConfig:
    fields = {field.name: field for field in dataclasses.fields(CampaignConfig)}
    if set(value) != set(fields):
        raise CampaignError("worker campaign config schema changed")
    normalized = dict(value)
    for name in (
        "project_root",
        "data_root",
        "output_root",
        "reference_dir",
        "budget_config",
        "ledger_dir",
    ):
        normalized[name] = Path(str(normalized[name]))
    if normalized["datamaster_control_smoke_receipt_path"] is not None:
        normalized["datamaster_control_smoke_receipt_path"] = Path(
            str(normalized["datamaster_control_smoke_receipt_path"])
        )
    return CampaignConfig(**normalized)


def _worker_entry(payload: tuple[dict[str, Any], str, int]) -> dict[str, Any]:
    raw_config, task_id, agent_seed = payload
    outcome = run_production_block(_config_from_payload(raw_config), task_id, agent_seed)
    return {
        "task_id": outcome.task_id,
        "agent_seed": outcome.agent_seed,
        "status": outcome.status,
        "failed_arms": list(outcome.failed_arms),
    }


def _verify_repaired_terminal_before_run_all(config: CampaignConfig) -> None:
    """Prove the repaired block actually launched through both v1.6 gates."""

    task_id, agent_seed = REPAIRED_PLANNER_BLOCK
    block_root = (
        _absolute(config.output_root) / task_id / f"agent-seed-{agent_seed}"
    )
    receipt, _raw = _read_canonical_bound_object(
        block_root / "campaign_receipt.json",
        "repaired v1.5 block terminal receipt",
    )
    _verify_receipt_hash(receipt)
    planner_file_sha = receipt.get(
        "planner_migration_receipt_file_sha256"
    )
    _require_sha256(
        planner_file_sha, "repaired planner migration receipt file SHA"
    )
    task_hashes = _block_task_hashes(config, task_id)
    repaired_config = dataclasses.replace(
        config,
        expected_planner_migration_receipt_file_sha256=planner_file_sha,
    )
    planner_binding = _validate_planner_migration_receipt(
        repaired_config,
        task_id=task_id,
        agent_seed=agent_seed,
        task_hashes=task_hashes,
    )
    smoke_binding = _validate_datamaster_control_smoke_receipt(config)
    if planner_binding is None or smoke_binding is None:
        raise CampaignResumeError("repaired block launch bindings are absent")
    successful = receipt.get("successful_arms")
    failed = receipt.get("failed_arms")
    if (
        receipt.get("schema_version") != SCHEMA_VERSION
        or receipt.get("campaign_id") != CAMPAIGN_ID
        or receipt.get("task_id") != task_id
        or receipt.get("agent_seed") != agent_seed
        or receipt.get("status") not in {"complete", "failed"}
        or not isinstance(successful, list)
        or not isinstance(failed, list)
        or set(successful) & set(failed)
        or set(successful) | set(failed) != set(ARMS)
        or receipt.get("planner_migration_receipt_file_sha256")
        != planner_binding["receipt_file_sha256"]
        or receipt.get("planner_migration_receipt")
        != planner_binding["receipt"]
        or receipt.get("datamaster_control_smoke_receipt_file_sha256")
        != smoke_binding["receipt_file_sha256"]
        or receipt.get("datamaster_control_smoke_receipt")
        != smoke_binding["receipt"]
        or receipt.get("block_evidence_root")
        != _block_evidence_root(block_root)
    ):
        raise CampaignResumeError(
            "repaired v1.5 terminal receipt does not prove a bound v1.6 launch"
        )


def run_worker(config: CampaignConfig, worker_id: int) -> WorkerStatus:
    """Execute one durable eight-block shard sequentially in this process.

    One ``run-worker`` invocation is designed to occupy exactly one dispatcher
    lease (eight logical CPUs and 32 GiB).  It therefore never creates child
    worker processes.  Complete and scientifically failed blocks are terminal
    and are not replayed; partial/pending blocks retain the existing
    ``run_production_block`` resume semantics.
    """

    assigned = worker_blocks(worker_id)
    if config.max_processes != 1:
        raise CampaignError(
            "run-worker requires max_processes=1 so one dispatcher lease owns one process"
        )
    if config.expected_planner_migration_receipt_file_sha256 is not None:
        raise CampaignError(
            "planner migration receipt file SHA is block-scoped; use run-block"
        )
    if (
        config.datamaster_control_smoke_receipt_path is None
        or config.expected_datamaster_control_smoke_receipt_file_sha256 is None
    ):
        raise CampaignError(
            "v2.1 run-worker requires the passed DataMaster production-context receipt and file SHA"
        )
    _validate_datamaster_control_smoke_receipt(config)

    with _worker_runtime_lease(config.output_root, worker_id):
        # All three workers execute this same immutable preparation.  The
        # write-once campaign manifest makes concurrent preparation idempotent
        # and rejects any mismatched invocation before a paid block can start.
        prepare_campaign(config)
        before = worker_status(config.output_root, worker_id)
        terminal = {
            (item.task_id, item.agent_seed)
            for item in before.blocks
            if item.state in {"complete", "failed"}
        }
        for task_id, agent_seed in assigned:
            if (task_id, agent_seed) not in terminal:
                run_production_block(config, task_id, agent_seed)
        return worker_status(config.output_root, worker_id)


def run_all(config: CampaignConfig) -> CampaignStatus:
    """Execute every nonterminal block in at most three OS worker processes."""

    if config.expected_planner_migration_receipt_file_sha256 is not None:
        raise CampaignError(
            "planner migration receipt file SHA is block-scoped; use run-block"
        )
    if (
        config.datamaster_control_smoke_receipt_path is None
        or config.expected_datamaster_control_smoke_receipt_file_sha256 is None
    ):
        raise CampaignError(
            "v2.1 run-all requires the passed DataMaster production-context receipt and file SHA"
        )
    prepare_campaign(config)
    before = campaign_status(config.output_root)
    terminal = {(item.task_id, item.agent_seed) for item in before.blocks if item.state in {"complete", "failed"}}
    pending = [block for block in campaign_blocks() if block not in terminal]
    payloads = [(_config_payload(config), task, seed) for task, seed in pending]
    if payloads:
        if config.max_processes == 1:
            for payload in payloads:
                _worker_entry(payload)
        else:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=config.max_processes
            ) as pool:
                futures = [pool.submit(_worker_entry, payload) for payload in payloads]
                for future in concurrent.futures.as_completed(futures):
                    future.result()
    return campaign_status(config.output_root)


def bind_cli_runtime_snapshot(
    config: CampaignConfig, snapshot_dir: Path
) -> CampaignConfig:
    """Fail closed unless this CLI process exactly matches the frozen runtime.

    ``snapshot_dir`` remains a machine-local verification input.  Only the
    canonical receipt hash is copied into campaign/block evidence.
    """

    project = _absolute(config.project_root)
    references = project / "references"
    aibuildai_reference = references / "AI-Build-AI"
    try:
        binding = validate_execution_runtime_snapshot(
            snapshot_dir=_absolute(snapshot_dir),
            project_root=project,
            datamaster_reference=_absolute(config.reference_dir),
            mlebench_reference=references / "MLE-Bench-official",
            aibuildai_reference=(
                aibuildai_reference if aibuildai_reference.is_dir() else None
            ),
            threads=config.threads,
            gpu_device=config.gpu_device,
            expected_environment_sha256=config.environment_sha256,
            expected_dependencies_sha256=config.dependencies_sha256,
        )
    except SnapshotError as exc:
        raise CampaignError(f"execution snapshot gate failed: {exc}") from None
    if (
        binding.get("environment_sha256") != config.environment_sha256
        or binding.get("dependencies_sha256") != config.dependencies_sha256
    ):
        # The validator already checks this; retaining the local assertion
        # prevents a future replacement implementation from weakening the gate.
        raise CampaignError("execution snapshot gate returned different commitments")
    datamaster_module = importlib.import_module("src.jsmb_datamaster")
    control_preflight = getattr(
        datamaster_module, "preflight_datamaster_control_plane", None
    )
    if not callable(control_preflight):
        raise CampaignError("DataMaster control-plane import preflight is unavailable")
    try:
        control_record = control_preflight(_absolute(config.reference_dir))
    except Exception:
        # The underlying preflight intentionally emits a generic failure.  Do
        # not copy subprocess/import details into a scientific launch receipt.
        raise CampaignError("DataMaster control-plane import preflight failed") from None
    if not isinstance(control_record, Mapping):
        raise CampaignError("DataMaster control-plane import preflight returned no record")
    unsigned_control = dict(control_record)
    recorded_control_sha256 = unsigned_control.pop("record_sha256", None)
    if (
        control_record.get("status") != "ready"
        or recorded_control_sha256 != _sha256(unsigned_control)
    ):
        raise CampaignError("DataMaster control-plane import preflight record is invalid")
    receipt_sha256 = binding.get("snapshot_receipt_sha256")
    _require_sha256(str(receipt_sha256), "snapshot_receipt_sha256")
    return dataclasses.replace(
        config,
        snapshot_receipt_sha256=str(receipt_sha256),
        datamaster_control_preflight_sha256=str(recorded_control_sha256),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("validate", "run-block", "run-worker", "run-all", "status"),
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--budget-config", type=Path)
    parser.add_argument("--ledger-dir", type=Path)
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument(
        "--expected-planner-migration-receipt-file-sha256"
    )
    parser.add_argument("--datamaster-control-smoke-receipt", type=Path)
    parser.add_argument(
        "--expected-datamaster-control-smoke-receipt-file-sha256"
    )
    parser.add_argument("--environment-sha256", default=DEFAULT_ENVIRONMENT_SHA256)
    parser.add_argument("--dependencies-sha256", default=DEFAULT_ENVIRONMENT_SHA256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-processes", type=int, default=3)
    parser.add_argument("--gateway-base-port", type=int, default=22080)
    parser.add_argument("--gpu-device", type=int, choices=(1, 2, 3))
    parser.add_argument("--task-id", choices=TASK_IDS)
    parser.add_argument("--agent-seed", type=int, choices=AGENT_SEEDS)
    parser.add_argument(
        "--worker-id", type=int, choices=tuple(range(TRACK_A_WORKER_COUNT))
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> CampaignConfig:
    project = _absolute(args.project_root)
    return CampaignConfig(
        project_root=project,
        data_root=_absolute(args.data_root),
        output_root=_absolute(args.output_root),
        reference_dir=_absolute(args.reference_dir or project / "references" / "DataMaster"),
        environment_sha256=args.environment_sha256,
        dependencies_sha256=args.dependencies_sha256,
        budget_config=_absolute(args.budget_config or project / "configs" / "jsmb_sarvam_budget_profiles.json"),
        ledger_dir=_absolute(args.ledger_dir or project / "gateway" / "ledger"),
        threads=args.threads,
        max_processes=args.max_processes,
        gateway_base_port=args.gateway_base_port,
        gpu_device=args.gpu_device,
        expected_planner_migration_receipt_file_sha256=(
            args.expected_planner_migration_receipt_file_sha256
        ),
        datamaster_control_smoke_receipt_path=(
            _absolute(args.datamaster_control_smoke_receipt)
            if args.datamaster_control_smoke_receipt is not None
            else None
        ),
        expected_datamaster_control_smoke_receipt_file_sha256=(
            args.expected_datamaster_control_smoke_receipt_file_sha256
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    config = _config_from_args(args)
    try:
        if (
            config.expected_planner_migration_receipt_file_sha256 is not None
            and args.command != "run-block"
        ):
            parser.error(
                "--expected-planner-migration-receipt-file-sha256 is valid only with run-block"
            )
        if args.command in {"run-block", "run-worker", "run-all"} and (
            config.datamaster_control_smoke_receipt_path is None
            or config.expected_datamaster_control_smoke_receipt_file_sha256
            is None
        ):
            parser.error(
                "run-block, run-worker, and run-all require both DataMaster control-smoke receipt flags"
            )
        if args.command == "run-worker":
            if args.worker_id is None:
                parser.error("run-worker requires --worker-id")
            if config.max_processes != 1:
                parser.error("run-worker requires --max-processes 1")
        elif args.worker_id is not None:
            parser.error("--worker-id is valid only with run-worker")
        if config.expected_planner_migration_receipt_file_sha256 is not None:
            parser.error("the clean v2.1 campaign forbids planner-cache migration")
        if args.command == "status":
            print(json.dumps(campaign_status(config.output_root).to_dict(), sort_keys=True))
            return 0
        if args.snapshot_dir is None:
            parser.error(
                "validate, run-block, run-worker, and run-all require --snapshot-dir"
            )
        config = bind_cli_runtime_snapshot(config, args.snapshot_dir)
        if args.command == "validate":
            payload = prepare_campaign(config)
            print(json.dumps({"status": "valid", "campaign_sha256": _sha256(payload)}, sort_keys=True))
            return 0
        if args.command == "run-block":
            if args.task_id is None or args.agent_seed is None:
                parser.error("run-block requires --task-id and --agent-seed")
            outcome = run_production_block(config, args.task_id, args.agent_seed)
            print(json.dumps({"task_id": outcome.task_id, "agent_seed": outcome.agent_seed, "status": outcome.status, "failed_arms": list(outcome.failed_arms)}, sort_keys=True))
            return 0 if outcome.complete else 1
        if args.command == "run-worker":
            # The presence check above narrows this value for readers and type
            # checkers without accepting an implicit shard.
            if args.worker_id is None:
                raise CampaignError("run-worker has no bound worker_id")
            worker = run_worker(config, args.worker_id)
            print(json.dumps(worker.to_dict(), sort_keys=True))
            return 0 if worker.succeeded else 1
        status = run_all(config)
        print(json.dumps(status.to_dict(), sort_keys=True))
        return 0 if status.complete == 24 and status.failed == 0 else 1
    except CampaignError as exc:
        # Messages are authored above and intentionally contain no environment or
        # upstream response content.
        print(json.dumps({"status": "error", "error_class": type(exc).__name__, "message": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


__all__ = [
    "BlockOutcome",
    "BlockStatus",
    "CAMPAIGN_ID",
    "CampaignConfig",
    "CampaignError",
    "CampaignResumeError",
    "CampaignStatus",
    "DataMasterProtocolControlError",
    "GatewayLease",
    "GatewayLeaseError",
    "GatewayPlannerDelegate",
    "ManagedBudgetGateway",
    "MemoizingPlannerTransport",
    "MeteredDataMasterRunner",
    "PlannerCacheError",
    "TRACK_A_WORKER_COUNT",
    "WorkerStatus",
    "campaign_blocks",
    "campaign_status",
    "bind_cli_runtime_snapshot",
    "deterministic_randomization_seed",
    "deterministic_training_seed",
    "main",
    "prepare_campaign",
    "run_all",
    "run_worker",
    "run_production_block",
    "task_output_domain_adapter",
    "validate_gateway_lease",
    "validate_task_frame",
    "worker_blocks",
    "worker_status",
]


if __name__ == "__main__":
    raise SystemExit(main())
