#!/usr/bin/env python3
"""Bounded, auditable launcher for the pinned released DataMaster DataTree.

This module deliberately does not reimplement DataMaster's search.  It prepares a
bounded copy of a released task config, passes an A-open algorithm *as source
content* to the released ``DataTreePlayground``, and audits the emitted tree.

Private MLE-Bench labels are not needed here.  A clearly labeled compatibility
endpoint validates only the public sample-submission contract; model selection
is based on the public validation metric printed by the candidate program.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import http.client
import importlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
import re
import resource
import secrets
import tempfile
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import yaml

from benchmarks.jsmb_v1.jsmb.models import DataStateManifest
from gateway.jsmb_datamaster_router import (
    CONTROL_ADAPTER_ID,
    PAID_REQUEST_TRANSFORM_ID,
    build_server as build_protocol_router,
)
from src.jsmb_datamaster_loader_compiler import (
    COMPILER_GRAMMAR_ID,
    PROVIDER_FAILURE_CODES,
    PROPOSAL_SCHEMA_ID,
    LoaderCompilerError,
    ProposalContext,
    proposal_schema,
    reviewed_helper_source,
    sha256_json as compiler_sha256_json,
    sha256_text as compiler_sha256_text,
    validate_proposal,
    verify_receipt,
)


PINNED_DATAMASTER_COMMIT = "bdecba346277bdad43c63e5003d4f9fe13689803"
JSMB_TASKS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    "spooky-author-identification",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)
SENSITIVE_ENV_MARKERS = (
    "ANTHROPIC",
    "AWS_",
    "AZURE_",
    "DEEPSEEK",
    "GITHUB_TOKEN",
    "HF_TOKEN",
    "KAGGLE",
    "OPENAI_API_KEY",
    "SARVAM_API_KEY",
    "SERPER",
)
_ENV_PLACEHOLDER = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
NODE_AGENT_MAX_TURNS = 2
METRIC_AGENT_MAX_TURNS = 1
RAW_PROTOCOL_ATTEMPTS_PER_COMPLETED_NODE = (
    NODE_AGENT_MAX_TURNS + METRIC_AGENT_MAX_TURNS
)
CONTROL_PLANE_PREFLIGHT_ID = "jsmb-datamaster-control-plane-preflight-v1"
CONTROL_PLANE_PATH_ORDER = (
    "runtime_overlay",
    "pinned_datamaster_reference",
    "pinned_datamaster_mle_bench",
)
CONTROL_PLANE_FACT_MODULES = (
    "playground.data_master.core.playground",
    "evomaster.core",
    "pydantic",
    "pydantic_settings",
    "mcp",
    "omegaconf",
    "openai",
)
CONTROL_PLANE_DISTRIBUTIONS = {
    "pydantic": ("pydantic",),
    "pydantic_settings": ("pydantic-settings",),
    "mcp": ("mcp",),
    "omegaconf": ("omegaconf",),
    "openai": ("openai",),
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RELEASED_ARTIFACT_REDACTION_ROLE = (
    "jsmb_released_datamaster_transcript_redaction_receipt_v1"
)
_ROUTER_PERSISTENCE_CLAIM_SCOPE = (
    "protocol_router_inbound_and_upstream_request_response_content_only"
)

# A paid record is deliberately a closed evidence type.  In particular it may
# contain hashes, bounded provider-shape facts and compiler identities, but no
# prompt, response, proposal source, row, label or metric content.  Schema
# changes therefore require an explicit protocol version change rather than an
# audit silently accepting additional fields.
_PAID_RECORD_FIELDS = frozenset(
    {
        "assembly_sha256",
        "authoritative_binding_injected",
        "compiled_loader_sha256",
        "compiler_grammar_id",
        "compiler_receipt",
        "generation_failure_abstention",
        "http_status",
        "mixed_content_removed",
        "node_id_sha256",
        "normalized_response_sha256",
        "ordinal",
        "outcome_fields_forwarded",
        "planner_status",
        "proposal_schema_id",
        "provider_code_accepted",
        "provider_failure_code",
        "request_sha256",
        "request_transform_identity",
        "response_sha256",
        "response_shape",
        "slot",
        "stage",
        "task_rows_forwarded",
        "typed_plan_valid",
        "variant_id",
        "workspace_sha256",
        "write_authenticated",
        "artifact_sha256_verified",
    }
)
_RESPONSE_SHAPE_FIELDS = frozenset(
    {
        "choice_count",
        "completion_tokens",
        "content_present",
        "finish_reason",
        "prompt_tokens",
        "reasoning_content_present",
        "tool_call_count",
        "total_tokens",
    }
)
_COMPILER_RECEIPT_FIELDS = frozenset(
    {
        "algorithm_sha256",
        "assembly_sha256",
        "base_dataloader_sha256",
        "base_loader_sha256",
        "compiled_loader_sha256",
        "compiler_grammar_id",
        "context",
        "helper_sha256",
        "immutable_test_semantics",
        "immutable_validation_semantics",
        "mutation_scope",
        "planner_status",
        "proposal_codes",
        "proposal_schema_id",
        "proposal_schema_sha256",
        "proposal_sha256",
        "provider_code_accepted",
        "provider_failure_code",
        "provider_rows_or_outcomes_forwarded",
        "receipt_sha256",
        "schema_version",
        "variant_id",
    }
)
_INITIAL_WRITE_RECORD_FIELDS = frozenset(
    {
        "artifact_sha256_verified",
        "expected_tool_result_count",
        "initial_write_record_sha256",
        "loader_sha256",
        "node_id_sha256",
        "template_sha256",
        "workspace_sha256",
        "write_authenticated",
    }
)
_PROTOCOL_EVIDENCE_FIELDS = frozenset(
    {
        "agent_seed",
        "algorithm_sha256",
        "compiler_grammar_id",
        "deterministic_counts",
        "evidence_sha256",
        "finished_node_count",
        "generation_failure_abstention_count",
        "identity_label",
        "inbound_request_count",
        "inbound_request_sha256",
        "initial_write_record",
        "outcome_fields_forwarded",
        "paid_proposal_count",
        "paid_records",
        "paid_request_sha256",
        "paid_request_transform_identity",
        "paid_stage_counts",
        "pending_finish_count",
        "proposal_schema_id",
        "protocol_errors",
        "provider_code_accepted",
        "released_loader_sha256",
        "role",
        "router_request_or_response_content_persisted",
        "schema_version",
        "task_id",
        "task_rows_forwarded",
        "unique_node_count",
        "valid_typed_proposal_count",
        "workspace_root_sha256",
    }
)


class DataMasterLaunchError(RuntimeError):
    """The bounded released-DataMaster contract was violated."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(canonical_json(dict(payload)) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _sanitize_released_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Retain only bounded released-run control facts.

    Released DataMaster returns per-stage objects that can include agent
    trajectories, prompts, tool messages, and model output.  The filesystem
    snapshots are the authoritative execution evidence, so those free-form
    return values must never enter the immutable JSMB result.  Only the status
    and explicitly namespaced JSMB control records cross this boundary.
    """

    if not isinstance(result, Mapping):
        raise DataMasterLaunchError("released DataMaster returned a non-mapping result")
    retained = {
        str(key): value
        for key, value in result.items()
        if key == "status" or (isinstance(key, str) and key.startswith("jsmb_"))
    }
    # A canonical round trip both copies the result and rejects non-evidence
    # Python objects before any output file is opened.
    try:
        return json.loads(canonical_json(retained))
    except (TypeError, ValueError) as exc:
        raise DataMasterLaunchError(
            "released DataMaster control summary is not canonical JSON"
        ) from exc


def _scope_router_persistence_claim(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Make the router's no-persistence claim explicitly router-local.

    This claim does not describe released DataMaster's own transient
    trajectories.  Those are handled independently by the hash-and-delete
    receipt below.
    """

    scoped = dict(evidence)
    legacy = scoped.get("request_or_response_content_persisted")
    if "router_request_or_response_content_persisted" in scoped:
        explicit = scoped["router_request_or_response_content_persisted"]
        if legacy is not None and legacy is not explicit:
            raise DataMasterLaunchError("router persistence claims disagree")
        # Modern router evidence already carries the unambiguous field inside
        # its own self-hash.  Preserve it byte-for-byte.
        return scoped
    explicit = legacy
    if legacy is not None and explicit is not None and legacy is not explicit:
        raise DataMasterLaunchError("router persistence claims disagree")
    if explicit is not None:
        scoped["request_or_response_content_persisted"] = explicit
        scoped["router_request_or_response_content_persisted"] = explicit
    scoped["request_or_response_content_persistence_scope"] = (
        _ROUTER_PERSISTENCE_CLAIM_SCOPE
    )
    if "evidence_sha256" in scoped:
        scoped.pop("evidence_sha256", None)
        scoped["evidence_sha256"] = sha256_bytes(
            canonical_json(scoped).encode("utf-8")
        )
    return scoped


def _raw_released_artifact_kind(path: Path, *, root: Path) -> str | None:
    """Classify only known raw transcript/log artifacts, never evidence files."""

    relative = path.relative_to(root)
    lowered_parts = tuple(part.lower() for part in relative.parts)
    name = path.name.lower()
    if "trajectories" in lowered_parts or "transcripts" in lowered_parts:
        return "trajectory_or_transcript_tree"
    if name in {
        "trajectory.json",
        "trajectory.jsonl",
        "transcript.json",
        "transcript.jsonl",
    }:
        return "trajectory_or_transcript_file"
    if "memory_tree" in lowered_parts:
        # Released global/node memory can contain prompts, model summaries,
        # code excerpts and tool output.  It is used during the live tree, then
        # retained only by content hash after the run.
        return "released_memory_artifact"
    if path.suffix.lower() == ".log":
        return "released_log_file"
    return None


def _redact_released_artifacts(
    *,
    run_dir: Path,
    config_dir: Path,
    forbidden_values: Sequence[str] = (),
) -> dict[str, Any]:
    """Hash and remove raw released transcripts/logs, retaining model evidence.

    The receipt is content-free: it records only a bounded root label, hashed
    relative path, size, kind, and artifact SHA-256.  Code, node snapshots, stdout, memory
    manifests, and submissions are intentionally outside the deletion rules.
    """

    run_root = Path(run_dir).resolve()
    config_root = Path(config_dir).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    roots: list[tuple[str, Path]] = [("run", run_root)]
    if config_root != run_root:
        roots.append(("config", config_root))

    candidates: dict[Path, tuple[str, Path, str]] = {}
    for root_label, root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        for path in sorted(root.rglob("*")):
            if not (path.is_file() or path.is_symlink()):
                continue
            kind = _raw_released_artifact_kind(path, root=root)
            if kind is None:
                continue
            resolved_identity = path.absolute()
            candidates.setdefault(resolved_identity, (root_label, root, kind))

    removed: list[dict[str, Any]] = []
    for path in sorted(candidates, key=lambda item: str(item)):
        root_label, root, kind = candidates[path]
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            link_bytes = os.readlink(path).encode("utf-8", errors="surrogateescape")
            digest = sha256_bytes(link_bytes)
            size = len(link_bytes)
            artifact_type = "symlink"
        else:
            digest = sha256_file(path)
            size = path.stat().st_size
            artifact_type = "file"
        path.unlink()
        removed.append(
            {
                "root": root_label,
                # Even artifact filenames are treated as untrusted released
                # output.  A hash identifies the removed path without
                # persisting provider-controlled text in the receipt.
                "path_sha256": sha256_bytes(relative.encode("utf-8")),
                "kind": kind,
                "artifact_type": artifact_type,
                "bytes": int(size),
                "sha256": digest,
            }
        )

    # Remove now-empty raw-content containers without touching logs/uct_nodes,
    # whose deterministic snapshots remain scientific evidence.
    for _root_label, root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        directories = sorted(
            (path for path in root.rglob("*") if path.is_dir()),
            key=lambda item: len(item.parts),
            reverse=True,
        )
        for directory in directories:
            relative_parts = tuple(
                part.lower() for part in directory.relative_to(root).parts
            )
            if (
                directory.name.lower() not in {"trajectories", "transcripts"}
                and "memory_tree" not in relative_parts
            ):
                continue
            with contextlib.suppress(OSError):
                directory.rmdir()

    # Fail closed if the released runner created a matching artifact while the
    # receipt was being assembled.
    for _root_label, root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        for path in root.rglob("*"):
            if (path.is_file() or path.is_symlink()) and _raw_released_artifact_kind(
                path, root=root
            ) is not None:
                raise DataMasterLaunchError(
                    "raw released transcript/log remained after redaction"
                )

    forbidden_bytes = {
        value.encode("utf-8")
        for value in forbidden_values
        if isinstance(value, str) and len(value) >= 8
    }
    credential_pattern = re.compile(
        rb"(?:sk|KGAT)_[A-Za-z0-9_-]{16,}|Bearer[ \t]+[A-Za-z0-9._~-]{16,}"
    )
    for _root_label, root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        for path in root.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                raw = path.read_bytes()
            except OSError as exc:
                raise DataMasterLaunchError(
                    "released artifact could not be secret-scanned"
                ) from exc
            if any(secret in raw for secret in forbidden_bytes) or credential_pattern.search(
                raw
            ):
                with contextlib.suppress(OSError):
                    path.unlink()
                raise DataMasterLaunchError(
                    "released artifact secret scan quarantined a credential"
                )

    receipt: dict[str, Any] = {
        "schema_version": 1,
        "role": _RELEASED_ARTIFACT_REDACTION_ROLE,
        "content_persisted": False,
        "removed_artifact_count": len(removed),
        "removed_bytes": sum(item["bytes"] for item in removed),
        "removed_artifacts": removed,
        "retained_evidence_classes": [
            "code",
            "node_snapshots",
            "memory_artifact_content_hashes",
            "submissions",
        ],
    }
    receipt["receipt_sha256"] = sha256_bytes(canonical_json(receipt).encode("utf-8"))
    atomic_write_json(run_root / "jsmb_redaction_receipt.json", receipt)
    return receipt


@contextlib.contextmanager
def _temporary_process_environment(environment: Mapping[str, str]):
    """Install a scrubbed child environment and restore the caller byte-for-byte."""

    original = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update({str(key): str(value) for key, value in environment.items()})
        yield
    finally:
        os.environ.clear()
        os.environ.update(original)


@dataclasses.dataclass(frozen=True)
class BoundedLimits:
    # Five is the mathematical minimum for the frozen 1 initial / 2 red /
    # 2 black global completion gate.  The released runner interprets a step
    # as one ingested node, not a search "round".
    max_steps: int = 5
    max_llm_calls: int = 16
    wall_timeout_s: int = 5400
    max_completion_tokens: int = 4096
    cpu_threads: int = 8
    memory_gib: int = 32
    min_red_nodes: int = 2
    min_black_nodes: int = 2

    def validate(self) -> None:
        if (self.min_red_nodes, self.min_black_nodes) != (2, 2):
            raise DataMasterLaunchError(
                "the frozen released-tree gate is exactly two red and two black nodes"
            )
        minimum_nodes = 1 + self.min_red_nodes + self.min_black_nodes
        if self.max_steps != minimum_nodes:
            raise DataMasterLaunchError(
                f"max_steps must equal the smallest legitimate completed tree ({minimum_nodes})"
            )
        if self.max_llm_calls != 16:
            raise DataMasterLaunchError(
                "max_llm_calls must equal the frozen shared task/seed profile cap of 16"
            )
        if not 1 <= self.wall_timeout_s <= 5400:
            raise DataMasterLaunchError("wall_timeout_s exceeds the 90-minute gate")
        if not 256 <= self.max_completion_tokens <= 4096:
            raise DataMasterLaunchError("completion-token ceiling is outside the frozen range")
        if not 1 <= self.cpu_threads <= 8:
            raise DataMasterLaunchError("CPU thread ceiling is outside the frozen range")
        if not 1 <= self.memory_gib <= 32:
            raise DataMasterLaunchError("memory ceiling is outside the frozen range")


@dataclasses.dataclass(frozen=True)
class DataMasterRunSpec:
    task_id: str
    agent_seed: int
    reference_dir: Path
    data_root: Path
    algorithm_path: Path
    expected_algorithm_sha256: str
    config_out: Path
    run_dir: Path
    result_out: Path
    profile_id: str
    llm_model: str = "sarvam-105b"
    gpu_device: int | None = None
    catalog_discovery_enabled: bool = False
    approved_sources_root: Path | None = None
    limits: BoundedLimits = dataclasses.field(default_factory=BoundedLimits)

    def validate(self) -> None:
        self.limits.validate()
        if self.task_id not in JSMB_TASKS:
            raise DataMasterLaunchError(f"task is outside JSMB-8: {self.task_id}")
        if self.agent_seed not in {0, 1, 2}:
            raise DataMasterLaunchError("agent_seed must be 0, 1, or 2")
        if not self.profile_id.startswith("jsmb-datamaster-"):
            raise DataMasterLaunchError("unexpected Sarvam budget profile id")
        if self.gpu_device is not None and self.gpu_device not in {1, 2, 3}:
            raise DataMasterLaunchError("JSMB may use only GPU 1, 2, or 3")
        if not isinstance(self.catalog_discovery_enabled, bool):
            raise DataMasterLaunchError("catalog_discovery_enabled must be boolean")
        if self.approved_sources_root is not None:
            approved = Path(self.approved_sources_root).resolve()
            if not approved.is_dir() or approved.is_symlink():
                raise DataMasterLaunchError(
                    "approved_sources_root must be a real local directory"
                )
        for name, path in {
            "reference_dir": self.reference_dir,
            "data_root": self.data_root,
            "algorithm_path": self.algorithm_path,
        }.items():
            if not Path(path).resolve().exists():
                raise DataMasterLaunchError(f"{name} does not exist: {path}")
        prepared = Path(self.data_root).resolve() / self.task_id / "prepared"
        public = prepared / "public"
        if not public.is_dir():
            raise DataMasterLaunchError("prepared/public is missing on the execution host")
        if (prepared / "private").exists():
            raise DataMasterLaunchError(
                "prepared/private is forbidden on the GPU execution host"
            )
        actual = sha256_file(Path(self.algorithm_path))
        if actual != self.expected_algorithm_sha256:
            raise DataMasterLaunchError(
                f"A-open algorithm hash mismatch: expected={self.expected_algorithm_sha256} "
                f"actual={actual}"
            )


def _git_head(reference_dir: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(Path(reference_dir).resolve()), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0:
        raise DataMasterLaunchError("DataMaster reference is not a readable Git checkout")
    return completed.stdout.strip()


def validate_reference(reference_dir: Path, *, expected_commit: str = PINNED_DATAMASTER_COMMIT) -> dict[str, str]:
    root = Path(reference_dir).resolve()
    actual_commit = _git_head(root)
    if actual_commit != expected_commit:
        raise DataMasterLaunchError(
            f"DataMaster commit drift: expected={expected_commit} actual={actual_commit}"
        )
    required = {
        "runner": root / "run.py",
        "playground": root / "playground/data_master/core/playground.py",
        "datanode_tool": root / "playground/search_dataset_tools/operate_submission/for_datanode.py",
        "assembly": root / "playground/search_dataset_tools/operate_submission/_submission_utils.py",
    }
    for label, path in required.items():
        if not path.is_file():
            raise DataMasterLaunchError(f"missing released DataMaster {label}: {path}")
    return {"commit": actual_commit, **{f"{k}_sha256": sha256_file(v) for k, v in required.items()}}


def resolve_task_config(reference_dir: Path, task_id: str) -> Path:
    if task_id not in JSMB_TASKS:
        raise DataMasterLaunchError(f"task is outside JSMB-8: {task_id}")
    folder = Path(reference_dir) / "configs/data_master/yaml_configs" / task_id
    exact = folder / f"config_{task_id}.yaml"
    if exact.is_file():
        return exact
    candidates = sorted(folder.glob("config_*.yaml"))
    if not candidates:
        raise DataMasterLaunchError(f"released DataMaster config is missing for {task_id}")
    # Deterministic fallback is recorded; it is never outcome-selected.
    return candidates[0]


def _bounded_port(task_id: str, agent_seed: int) -> int:
    suffix = int(sha256_bytes(f"{task_id}:{agent_seed}".encode())[:6], 16) % 1000
    return 58000 + suffix


def _validation_server_is_healthy(port: int) -> bool:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        response.read()
        return response.status == 200
    except OSError:
        return False
    finally:
        connection.close()


@contextlib.contextmanager
def _released_public_validation_server(
    spec: DataMasterRunSpec, *, reference_dir: Path | None = None
):
    """Start the public-only compatibility validator used by released DataMaster.

    The released validator refuses to start without MLE-Bench's private tree.
    Supplying that tree would violate JSMB isolation, so this explicit
    DataMaster-compatible seam validates the exact public sample-submission
    contract and exposes no score endpoint.
    """

    # Keep the keyword for callers/tests that also pass it to the released-run
    # adapters.  The compatibility server itself deliberately imports no code
    # or private dataset layout from that checkout.
    del reference_dir
    project_root = Path(__file__).resolve().parents[1]
    runner = project_root / "gateway/jsmb_public_validator.py"
    if not runner.is_file():
        raise DataMasterLaunchError(
            f"JSMB public validation adapter is missing: {runner}"
        )
    port = _bounded_port(spec.task_id, spec.agent_seed)
    if _validation_server_is_healthy(port):
        raise DataMasterLaunchError(
            f"refusing to reuse an unowned validation endpoint on port {port}"
        )

    log_path = Path(spec.config_out).resolve().parent / "validation-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "role": "datamaster_compatible_public_submission_validator",
        "runner_sha256": sha256_file(runner),
        "private_labels_present": False,
        "score_endpoint_present": False,
        "port": port,
        "compatibility_reason": "released_validator_requires_forbidden_private_tree",
    }
    process: subprocess.Popen[str] | None = None
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "gateway.jsmb_public_validator",
                "--data-root",
                str(Path(spec.data_root).resolve()),
                "--task-id",
                spec.task_id,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(project_root),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    log_handle.flush()
                    detail = log_path.read_text(
                        encoding="utf-8", errors="replace"
                    )[-2000:]
                    raise DataMasterLaunchError(
                        "public compatibility validator exited early: " + detail
                    )
                if _validation_server_is_healthy(port):
                    break
                time.sleep(0.25)
            else:
                raise DataMasterLaunchError(
                    "public compatibility validator failed its health check"
                )
            yield record
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            log_handle.flush()
    record["log_sha256"] = sha256_file(log_path)


@contextlib.contextmanager
def _bounded_released_search_config(spec: DataMasterRunSpec):
    """Expose per-parent breadth ceilings to the released UCT code.

    The pinned runner constructs ``UCTSearchConfig()`` internally and its
    released default permits only one red child *per parent*.  These fields are
    not global node counts: after the initial batch, completion callbacks may
    add red/black siblings and descendants.  The separate immutable audit
    therefore evaluates the global 1/2/2 completion gate from real snapshots.
    """

    module = importlib.import_module("playground.data_master.core.playground")
    original = module.UCTSearchConfig
    released_defaults = original()
    playground_class = getattr(module, "DataTreePlayground", None)
    original_select_batch = (
        getattr(playground_class, "_select_stages_batch", None)
        if playground_class is not None
        else None
    )
    original_expand_after = (
        getattr(playground_class, "_expand_after_node_completion", None)
        if playground_class is not None
        else None
    )
    schedule_patchable = callable(original_select_batch) and callable(original_expand_after)

    def bounded(*args: Any, **kwargs: Any):
        config = original(*args, **kwargs)
        # These are released per-parent ceilings, not promises about exact
        # global breadth.  Never manufacture or relabel nodes to meet the
        # global audit gate.
        config.num_red = int(spec.limits.min_red_nodes)
        config.num_black = int(spec.limits.min_black_nodes)
        return config

    module.UCTSearchConfig = bounded
    if schedule_patchable:
        def exact_global_batch(instance: Any, target: Any, search_cfg: Any):
            if getattr(target, "stage", None) != "initial":
                return original_select_batch(instance, target, search_cfg)
            if getattr(instance, "_jsmb_exact_global_batch_queued", False):
                raise DataMasterLaunchError("exact global DataMaster batch was requested twice")
            instance._jsmb_exact_global_batch_queued = True
            previous_code = getattr(target, "code", "")
            previous_output = getattr(target, "stdout", "")
            # These are real released red/black nodes, created through
            # UCTSearchManager.create_child and executed by the released EXPs.
            # The adapter freezes their global count/composition so a five-node
            # run cannot drift into an outcome-dependent red-only chain.  The
            # released UCT heap may execute equal-priority children in any
            # cross-stage order, and no ordering claim is made.
            return [
                (stage, previous_code, previous_output, "")
                for stage in ("red", "red", "black", "black")
            ]

        def stop_descendants_after_exact_batch(instance: Any, *args: Any, **kwargs: Any):
            if getattr(instance, "_jsmb_exact_global_batch_queued", False):
                return None
            return original_expand_after(instance, *args, **kwargs)

        playground_class._select_stages_batch = exact_global_batch
        playground_class._expand_after_node_completion = stop_descendants_after_exact_batch
    record = {
        "role": "bounded_released_uct_per_parent_breadth",
        "semantics": "red_black_values_are_maximum_children_per_parent_not_global_counts",
        "released_default_red_children_per_parent": int(released_defaults.num_red),
        "released_default_black_children_per_parent": int(released_defaults.num_black),
        "bounded_red_children_per_parent": int(spec.limits.min_red_nodes),
        "bounded_black_children_per_parent": int(spec.limits.min_black_nodes),
        "global_minimum_completed_nodes": {
            "initial": 1,
            "red": int(spec.limits.min_red_nodes),
            "black": int(spec.limits.min_black_nodes),
        },
        "max_completed_nodes": int(spec.limits.max_steps),
        "node_agent_max_turns": NODE_AGENT_MAX_TURNS,
        "metric_agent_max_turns": METRIC_AGENT_MAX_TURNS,
        "raw_protocol_attempts_per_completed_node_upper_bound": (
            RAW_PROTOCOL_ATTEMPTS_PER_COMPLETED_NODE
        ),
        "raw_protocol_attempt_upper_bound": (
            int(spec.limits.max_steps) * RAW_PROTOCOL_ATTEMPTS_PER_COMPLETED_NODE
        ),
        "paid_sarvam_proposal_upper_bound": (
            int(spec.limits.min_red_nodes) + int(spec.limits.min_black_nodes)
        ),
        "initial_generation_mode": "deterministic_supplied_algorithm_and_pinned_loader",
        "tool_followup_mode": "deterministic_local_finish",
        "metric_parse_mode": "deterministic_local_public_marker",
        "control_adapter_identity": CONTROL_ADAPTER_ID,
        "global_stage_count_frame_identity": (
            "datamaster_compatible_exact_global_counts_1_initial_2_red_2_black_v2"
        ),
        "exact_global_stage_counts_enforced": schedule_patchable,
        "cross_stage_execution_order_claimed": False,
        "descendant_expansion_after_exact_batch": "disabled",
    }
    try:
        yield record
    finally:
        module.UCTSearchConfig = original
        if schedule_patchable:
            playground_class._select_stages_batch = original_select_batch
            playground_class._expand_after_node_completion = original_expand_after


def _resolve_released_config_paths(
    loaded: dict[str, Any], *, source_path: Path, reference_dir: Path
) -> None:
    """Absolutize released config references before writing a bounded copy.

    DataMaster resolves MCP files relative to the config file.  Our bounded
    copy lives outside the pinned checkout, so retaining ``../../`` entries
    would silently detach it from the released tools and prompts.
    """

    source_parent = source_path.parent.resolve()
    reference = reference_dir.resolve()

    def resolve_mcp(value: Any, label: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise DataMasterLaunchError(f"released {label} path is invalid")
        expanded = value.replace("${PROJECT_ROOT}", str(reference))
        candidate = Path(expanded)
        if not candidate.is_absolute():
            candidate = (source_parent / candidate).resolve()
        if not candidate.is_file():
            raise DataMasterLaunchError(f"released {label} file is missing: {candidate}")
        return str(candidate)

    def resolve_prompt(value: Any, label: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise DataMasterLaunchError(f"released {label} path is invalid")
        expanded = value.replace("${PROJECT_ROOT}", str(reference))
        candidate = Path(expanded)
        candidates: list[Path] = []
        if candidate.is_absolute():
            candidates.append(candidate)
        else:
            candidates.append((source_parent / candidate).resolve())
            parts = candidate.parts
            if "prompts" in parts:
                prompt_index = parts.index("prompts")
                candidates.append(
                    reference
                    / "playground"
                    / "data_master"
                    / Path(*parts[prompt_index:])
                )
        for item in candidates:
            if item.is_file():
                return str(item.resolve())
        raise DataMasterLaunchError(
            f"released {label} file is missing; tried {[str(item) for item in candidates]}"
        )

    mcp = loaded.get("mcp")
    if isinstance(mcp, dict) and "config_file" in mcp:
        mcp["config_file"] = resolve_mcp(mcp["config_file"], "mcp.config_file")
    for agent_name, agent in loaded.get("agents", {}).items():
        if not isinstance(agent, dict):
            continue
        tools = agent.get("tools")
        if isinstance(tools, dict) and tools.get("mcp"):
            tools["mcp"] = resolve_mcp(
                tools["mcp"], f"agents.{agent_name}.tools.mcp"
            )
        for key in ("system_prompt_file", "user_prompt_file"):
            if agent.get(key):
                agent[key] = resolve_prompt(
                    agent[key], f"agents.{agent_name}.{key}"
                )


def _write_runtime_overlay(overlay: Path, reference_dir: Path) -> str:
    """Write the exact namespace overlay shared by preflight and execution."""

    overlay = Path(overlay).resolve()
    reference = Path(reference_dir).resolve()
    namespace_source = (
        '"""JSMB runtime namespace shim for the pinned DataMaster tree."""\n'
        "from pkgutil import extend_path\n"
        "__path__ = extend_path(__path__, __name__)\n"
    )
    namespace_paths = (
        overlay / "playground/__init__.py",
        overlay / "playground/search_dataset_tools/__init__.py",
    )
    for namespace_path in namespace_paths:
        namespace_path.parent.mkdir(parents=True, exist_ok=True)
        namespace_path.write_text(namespace_source, encoding="utf-8")
    operate_namespace = (
        overlay / "playground/search_dataset_tools/operate_submission/__init__.py"
    )
    operate_namespace.parent.mkdir(parents=True, exist_ok=True)
    released_operate_package = (
        reference
        / "playground/search_dataset_tools/operate_submission"
    )
    if not released_operate_package.is_dir():
        raise DataMasterLaunchError(
            "released DataMaster operate_submission package is missing"
        )
    operate_source = namespace_source + (
        "__path__.append(" + repr(str(released_operate_package)) + ")\n"
    )
    operate_namespace.write_text(operate_source, encoding="utf-8")
    manifest = {
        str(path.relative_to(overlay)): sha256_file(path)
        for path in (*namespace_paths, operate_namespace)
    }
    return sha256_bytes(canonical_json(manifest).encode("utf-8"))


_CONTROL_PLANE_PREFLIGHT_SCRIPT = r"""
import hashlib
import importlib
import importlib.metadata
import json
import os
import sys

network_attempted = False

def deny_network(event, args):
    global network_attempted
    if event in {
        "socket.connect",
        "socket.connect_ex",
        "socket.getaddrinfo",
        "socket.gethostbyname",
    }:
        network_attempted = True
        raise RuntimeError("network disabled")

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

sys.addaudithook(deny_network)
stage = "decode_contract"
try:
    roots = json.loads(sys.argv[1])
    fact_modules = json.loads(sys.argv[2])
    fact_distributions = json.loads(sys.argv[3])
    stage = "path_setup"
    sys.path[:] = roots + [
        entry for entry in sys.path if entry and entry not in set(roots)
    ]
    stage = "registration_import"
    importlib.import_module("playground.data_master.core.playground")
    stage = "registry_check"
    from evomaster.core import get_registry_info

    registered = get_registry_info().get("data_master")
    if registered != "DataTreePlayground":
        raise RuntimeError("registration failed")
    stage = "module_facts"
    facts = []
    for name in fact_modules:
        stage = "module_facts:" + name
        module = sys.modules.get(name)
        if module is None:
            continue
        source = getattr(module, "__file__", None)
        if not isinstance(source, str) or not os.path.isfile(source):
            raise RuntimeError("module source unavailable")
        if os.path.getsize(source) > 10 * 1024 * 1024:
            raise RuntimeError("module source too large")
        versions = []
        for distribution in fact_distributions.get(name, []):
            versions.append({
                "name": distribution,
                "version": importlib.metadata.version(distribution),
            })
        facts.append({
            "module": name,
            "source_sha256": file_sha256(source),
            "distributions": versions,
        })
    print(json.dumps({
        "ok": True,
        "network_attempted": network_attempted,
        "registered_playground_class": registered,
        "python_version": sys.version.split()[0],
        "module_facts": facts,
    }, sort_keys=True, separators=(",", ":")))
except BaseException:
    print(json.dumps({
        "failure_stage": stage,
        "ok": False,
        "network_attempted": network_attempted,
    }, sort_keys=True, separators=(",", ":")))
"""


def preflight_datamaster_control_plane(reference_dir: Path) -> dict[str, Any]:
    """Prove the real pinned DataMaster registration import without network I/O.

    The child uses the current interpreter and the same namespace overlay and
    path precedence as the released run.  Failures intentionally expose no
    exception text, paths, environment values, or response content.
    """

    reference = Path(reference_dir).resolve()
    reference_contract = validate_reference(reference)
    executable = Path(os.path.abspath(os.path.expanduser(sys.executable)))
    if not executable.is_file():
        raise DataMasterLaunchError(
            "released DataMaster control-plane runtime preflight failed"
        )
    environment = {
        key: value
        for key, value in os.environ.items()
        if key in {"HOME", "LANG", "LC_ALL", "PATH", "TMPDIR"}
        and not any(marker in key.upper() for marker in SENSITIVE_ENV_MARKERS)
    }
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "TRANSFORMERS_OFFLINE": "1",
            "WANDB_DISABLED": "true",
        }
    )
    failure = "released DataMaster control-plane runtime preflight failed"
    with tempfile.TemporaryDirectory(prefix="jsmb-datamaster-preflight-") as folder:
        overlay = (Path(folder) / "runtime_overlay").resolve()
        overlay_sha256 = _write_runtime_overlay(overlay, reference)
        roots = (overlay, reference, reference / "mle-bench")
        try:
            completed = subprocess.run(
                [
                    str(executable),
                    "-B",
                    "-c",
                    _CONTROL_PLANE_PREFLIGHT_SCRIPT,
                    canonical_json([str(path) for path in roots]),
                    canonical_json(list(CONTROL_PLANE_FACT_MODULES)),
                    canonical_json(CONTROL_PLANE_DISTRIBUTIONS),
                ],
                check=False,
                capture_output=True,
                cwd=reference,
                env=environment,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DataMasterLaunchError(failure) from None
    if (
        completed.returncode != 0
        or len(completed.stdout) > 65_536
        or len(completed.stderr) > 16_384
    ):
        raise DataMasterLaunchError(failure)
    lines = completed.stdout.decode("utf-8", errors="replace").strip().splitlines()
    if not lines:
        raise DataMasterLaunchError(failure)
    try:
        raw = json.loads(lines[-1])
    except json.JSONDecodeError:
        raise DataMasterLaunchError(failure) from None
    if not isinstance(raw, dict) or set(raw) - {
        "ok",
        "failure_stage",
        "network_attempted",
        "registered_playground_class",
        "python_version",
        "module_facts",
    }:
        raise DataMasterLaunchError(failure)
    if (
        raw.get("ok") is not True
        or raw.get("network_attempted") is not False
        or raw.get("registered_playground_class") != "DataTreePlayground"
    ):
        raise DataMasterLaunchError(failure)
    python_version = raw.get("python_version")
    facts = raw.get("module_facts")
    if not isinstance(python_version, str) or not 1 <= len(python_version) <= 64:
        raise DataMasterLaunchError(failure)
    if not isinstance(facts, list) or not 2 <= len(facts) <= len(
        CONTROL_PLANE_FACT_MODULES
    ):
        raise DataMasterLaunchError(failure)
    allowed = set(CONTROL_PLANE_FACT_MODULES)
    seen: set[str] = set()
    for fact in facts:
        if not isinstance(fact, dict) or set(fact) != {
            "module",
            "source_sha256",
            "distributions",
        }:
            raise DataMasterLaunchError(failure)
        module = fact.get("module")
        source_sha256 = fact.get("source_sha256")
        distributions = fact.get("distributions")
        if (
            not isinstance(module, str)
            or module not in allowed
            or module in seen
            or not isinstance(source_sha256, str)
            or _SHA256.fullmatch(source_sha256) is None
            or not isinstance(distributions, list)
            or len(distributions) > 8
        ):
            raise DataMasterLaunchError(failure)
        seen.add(module)
        for distribution in distributions:
            if not isinstance(distribution, dict) or set(distribution) != {
                "name",
                "version",
            }:
                raise DataMasterLaunchError(failure)
            if any(
                not isinstance(distribution.get(key), str)
                or not 1 <= len(distribution[key]) <= 200
                for key in ("name", "version")
            ):
                raise DataMasterLaunchError(failure)
    required = {
        "playground.data_master.core.playground",
        "evomaster.core",
    }
    if not required.issubset(seen):
        raise DataMasterLaunchError(failure)
    playground_fact = next(
        fact
        for fact in facts
        if fact["module"] == "playground.data_master.core.playground"
    )
    if playground_fact["source_sha256"] != reference_contract["playground_sha256"]:
        raise DataMasterLaunchError(failure)
    payload = {
        "schema_version": 1,
        "preflight_id": CONTROL_PLANE_PREFLIGHT_ID,
        "status": "ready",
        "datamaster_commit": reference_contract["commit"],
        "registered_playground_class": "DataTreePlayground",
        "python_version": python_version,
        "python_executable_sha256": sha256_file(executable),
        "reference_contract_sha256": sha256_bytes(
            canonical_json(reference_contract).encode("utf-8")
        ),
        "runtime_overlay_sha256": overlay_sha256,
        "path_order": list(CONTROL_PLANE_PATH_ORDER),
        "path_order_sha256": sha256_bytes(
            canonical_json(list(CONTROL_PLANE_PATH_ORDER)).encode("utf-8")
        ),
        "module_facts": facts,
        "module_facts_sha256": sha256_bytes(
            canonical_json(facts).encode("utf-8")
        ),
        "network_accessed": False,
    }
    payload["record_sha256"] = sha256_bytes(
        canonical_json(payload).encode("utf-8")
    )
    return payload


def _render_bounded_mcp_configs(
    loaded: dict[str, Any], *, spec: DataMasterRunSpec
) -> dict[str, str]:
    """Copy released MCP JSON while adding the minimal safe process runtime.

    The released MCP client passes each JSON ``env`` mapping as the *entire*
    child environment rather than merging it with the parent.  A byte-pinned
    Python tool therefore cannot import ``playground`` unless the bounded copy
    explicitly supplies PATH/PYTHONPATH.  Source JSON stays immutable and both
    source and bounded hashes are recorded.
    """

    paths: list[tuple[dict[str, Any], str]] = []
    mcp = loaded.get("mcp")
    if isinstance(mcp, dict) and isinstance(mcp.get("config_file"), str):
        paths.append((mcp, "config_file"))
    for agent in loaded.get("agents", {}).values():
        if not isinstance(agent, dict):
            continue
        tools = agent.get("tools")
        if isinstance(tools, dict) and isinstance(tools.get("mcp"), str):
            paths.append((tools, "mcp"))

    overlay = Path(spec.config_out).resolve().parent / "runtime_overlay"
    overlay_sha256 = _write_runtime_overlay(overlay, spec.reference_dir)

    substitutions = {
        "DATA_ROOT": str(Path(spec.data_root).resolve()),
        "PROJECT_ROOT": str(Path(spec.reference_dir).resolve()),
        "HF_HOME": str(Path(spec.run_dir).resolve() / "hf_home"),
    }
    common_env = {
        "PATH": os.pathsep.join((str(Path(sys.prefix) / "bin"), os.defpath)),
        "PYTHONPATH": os.pathsep.join(
            (
                str(overlay),
                str(Path(spec.reference_dir).resolve()),
                str(Path(spec.reference_dir).resolve() / "mle-bench"),
            )
        ),
        "VIRTUAL_ENV": str(Path(sys.prefix)),
        "OMP_NUM_THREADS": str(spec.limits.cpu_threads),
        "OPENBLAS_NUM_THREADS": str(spec.limits.cpu_threads),
        "MKL_NUM_THREADS": str(spec.limits.cpu_threads),
        "NUMEXPR_NUM_THREADS": str(spec.limits.cpu_threads),
        "PYTHONHASHSEED": "0",
        "TOKENIZERS_PARALLELISM": "false",
        "CUDA_VISIBLE_DEVICES": "" if spec.gpu_device is None else str(spec.gpu_device),
    }

    output_dir = Path(spec.config_out).resolve().parent / "mcp"
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered: dict[str, str] = {
        f"runtime_overlay:{overlay}": overlay_sha256
    }
    replacements: dict[str, str] = {}
    for holder, key in paths:
        source = str(Path(holder[key]).resolve())
        if source in replacements:
            holder[key] = replacements[source]
            continue
        source_path = Path(source)
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataMasterLaunchError(f"released MCP JSON is invalid: {source_path}") from exc
        servers = payload.get("mcpServers") if isinstance(payload, dict) else None
        if not isinstance(servers, dict) or not servers:
            raise DataMasterLaunchError(f"released MCP JSON has no servers: {source_path}")
        for server_name, server in servers.items():
            if not isinstance(server, dict):
                raise DataMasterLaunchError(f"released MCP server is invalid: {server_name}")
            raw_env = server.get("env", {})
            if not isinstance(raw_env, dict):
                raise DataMasterLaunchError(f"released MCP env is invalid: {server_name}")
            safe_env: dict[str, str] = {}
            for env_name, raw_value in raw_env.items():
                name = str(env_name)
                value = str(raw_value)
                if any(marker in name.upper() for marker in SENSITIVE_ENV_MARKERS):
                    safe_env[name] = ""
                    continue
                safe_env[name] = _ENV_PLACEHOLDER.sub(
                    lambda match: substitutions.get(match.group(1), ""), value
                )
            safe_env.update(common_env)
            if "ML_MASTER_GRADING_SERVERS" in raw_env:
                safe_env["ML_MASTER_GRADING_SERVERS"] = (
                    f"http://127.0.0.1:{_bounded_port(spec.task_id, spec.agent_seed)}"
                )
            server["env"] = safe_env
            if server.get("command") == "python":
                # Do not resolve a venv interpreter symlink: invoking its base
                # target directly drops the venv site-packages (including MCP).
                server["command"] = str(Path(sys.executable).absolute())
            args = server.get("args")
            if isinstance(args, list):
                normalized_args = []
                for raw_arg in args:
                    arg = str(raw_arg)
                    candidate = Path(arg)
                    if not candidate.is_absolute() and arg.endswith(".py"):
                        candidate = Path(spec.reference_dir).resolve() / candidate
                        if not candidate.is_file():
                            raise DataMasterLaunchError(
                                f"released MCP script is missing: {candidate}"
                            )
                        arg = str(candidate)
                    normalized_args.append(arg)
                server["args"] = normalized_args

        source_sha = sha256_file(source_path)
        target = output_dir / f"{source_path.stem}-{source_sha[:12]}.json"
        atomic_write_json(target, payload)
        bounded_sha = sha256_file(target)
        replacements[source] = str(target)
        holder[key] = str(target)
        rendered[source] = bounded_sha
    return rendered


def render_bounded_config(spec: DataMasterRunSpec) -> dict[str, Any]:
    """Write a bounded config copy without mutating the pinned checkout."""

    spec.validate()
    reference_contract = validate_reference(spec.reference_dir)
    source_path = resolve_task_config(spec.reference_dir, spec.task_id)
    loaded = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise DataMasterLaunchError("released task config is not a mapping")
    _resolve_released_config_paths(
        loaded,
        source_path=source_path,
        reference_dir=Path(spec.reference_dir),
    )
    bounded_mcp_hashes = _render_bounded_mcp_configs(loaded, spec=spec)

    loaded["data_root"] = str(Path(spec.data_root).resolve())
    loaded["project_root"] = str(Path(spec.reference_dir).resolve())
    loaded["max_steps"] = spec.limits.max_steps
    loaded["grading_servers"] = [
        f"http://127.0.0.1:{_bounded_port(spec.task_id, spec.agent_seed)}"
    ]

    llm_section = loaded.setdefault("llm", {})
    for name, value in list(llm_section.items()):
        if name == "default" or not isinstance(value, dict):
            continue
        value["provider"] = "openai"
        value["model"] = spec.llm_model
        value["api_key"] = "${LLM_API_KEY}"
        value["base_url"] = "${LLM_BASE_URL}"
        value["max_tokens"] = spec.limits.max_completion_tokens
        value["timeout"] = min(int(value.get("timeout", 300)), 300)
        # EvoMaster interprets this field as total HTTP attempts (range(N)),
        # despite its name.  One means exactly one attempt and therefore zero
        # retries; zero would disable every LLM call.
        value["max_retries"] = 1
        value["retry_delay"] = 0

    for name, value in loaded.setdefault("agents", {}).items():
        if not isinstance(value, dict):
            continue
        if name in {"initial", "red", "black"}:
            # One proposal writes through the released tool boundary and one
            # observes the tool result and calls finish.
            value["max_turns"] = NODE_AGENT_MAX_TURNS
        elif name == "metric":
            # Metric parsing has no tools and must finish in one proposal.
            value["max_turns"] = METRIC_AGENT_MAX_TURNS
        else:
            value["max_turns"] = 1

    session = loaded.setdefault("session", {})
    session["type"] = "local"
    local = session.setdefault("local", {})
    local["timeout"] = min(int(local.get("timeout", 600)), 1200)
    local["cpu_devices"] = f"0-{spec.limits.cpu_threads - 1}"
    local["gpu_devices"] = [] if spec.gpu_device is None else [str(spec.gpu_device)]
    parallel = local.setdefault("parallel", {})
    parallel["enabled"] = False
    parallel["max_parallel"] = 1
    parallel["split_workspace_for_exp"] = False
    # Released task loaders read ``input/train.csv`` etc.  The released local
    # environment supports a directory-content link map, so expose only the
    # already-audited public tree at ``input``.  DataTree's own ``input/public``
    # link remains a redundant compatibility view; no private sibling exists.
    public_root = (
        Path(spec.data_root).resolve()
        / spec.task_id
        / "prepared"
        / "public"
    )
    local["symlinks"] = {str(public_root): "input"}

    loaded.setdefault("llm_output", {})["show_in_console"] = False
    loaded["llm_output"]["log_to_file"] = False
    loaded.setdefault("logging", {})["level"] = "INFO"
    # Released DataMaster otherwise persists full LLM prompts/responses in its
    # ordinary log stream.  Disable every supported file/console sink; the
    # post-run redaction receipt is a fail-closed backstop for artifacts made
    # by lower-level components that do not honor these flags.
    loaded["logging"]["file"] = None
    loaded["logging"]["console"] = False
    loaded["logging"]["log_path"] = None
    loaded["jsmb_contract"] = {
        "schema_version": 1,
        "task_id": spec.task_id,
        "agent_seed": spec.agent_seed,
        "algorithm_sha256": spec.expected_algorithm_sha256,
        "profile_id": spec.profile_id,
        "private_labels_present": False,
        "catalog_seed": {
            "enabled": spec.catalog_discovery_enabled,
            "producer_identity": "datamaster_compatible_catalog_seed",
            "scope": "outcome_blind_metadata_and_preverified_local_sources_only",
            "dataset_content_downloaded_by_seed": False,
            "released_tree_replaced": False,
        },
        "max_llm_calls_enforced_by_forwarder": spec.limits.max_llm_calls,
        "llm_proposal_accounting": {
            "node_agent_max_turns": NODE_AGENT_MAX_TURNS,
            "metric_agent_max_turns": METRIC_AGENT_MAX_TURNS,
            "raw_protocol_attempts_per_completed_node_upper_bound": (
                RAW_PROTOCOL_ATTEMPTS_PER_COMPLETED_NODE
            ),
            "completed_node_cap": spec.limits.max_steps,
            "raw_protocol_attempt_upper_bound": (
                spec.limits.max_steps * RAW_PROTOCOL_ATTEMPTS_PER_COMPLETED_NODE
            ),
            "paid_sarvam_proposal_upper_bound_per_tree": (
                spec.limits.min_red_nodes + spec.limits.min_black_nodes
            ),
            "maximum_released_trees_per_shared_profile": (
                spec.limits.max_llm_calls
                // (spec.limits.min_red_nodes + spec.limits.min_black_nodes)
            ),
            "shared_forwarder_paid_call_cap": spec.limits.max_llm_calls,
            "initial_generation_mode": (
                "deterministic_supplied_algorithm_and_pinned_loader"
            ),
            "tool_followup_mode": "deterministic_local_finish",
            "metric_parse_mode": "deterministic_local_public_marker",
            "control_adapter_identity": CONTROL_ADAPTER_ID,
            "http_attempts_per_turn": 1,
        },
        "released_tree_semantics": {
            "num_red_and_num_black_scope": "per_parent_child_ceiling",
            "global_stage_count_frame_identity": (
                "datamaster_compatible_exact_global_counts_1_initial_2_red_2_black_v2"
            ),
            "cross_stage_execution_order_claimed": False,
            "descendant_expansion_after_exact_batch": "disabled",
            "global_completion_gate": {
                "initial": 1,
                "red": spec.limits.min_red_nodes,
                "black": spec.limits.min_black_nodes,
            },
            "smallest_legitimate_completed_tree_nodes": (
                1 + spec.limits.min_red_nodes + spec.limits.min_black_nodes
            ),
        },
        "reference": reference_contract,
        "bounded_mcp_hashes": bounded_mcp_hashes,
    }

    spec.config_out.parent.mkdir(parents=True, exist_ok=True)
    spec.config_out.write_text(
        yaml.safe_dump(loaded, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return {
        "config_path": str(spec.config_out.resolve()),
        "config_sha256": sha256_file(spec.config_out),
        "source_config_path": str(source_path.resolve()),
        "source_config_sha256": sha256_file(source_path),
        "reference": reference_contract,
    }


def build_child_environment(
    parent: Mapping[str, str],
    *,
    gpu_device: int | None,
    cpu_threads: int,
    reference_dir: Path | None = None,
) -> dict[str, str]:
    """Return a minimal child environment without real provider or Kaggle secrets."""

    required = {"LLM_API_KEY", "LLM_BASE_URL"}
    missing = sorted(required - set(parent))
    if missing:
        raise DataMasterLaunchError(f"missing budget-forwarder environment: {missing}")
    parsed = urlparse(parent["LLM_BASE_URL"])
    if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise DataMasterLaunchError("DataMaster LLM traffic must use the localhost budget forwarder")

    allowed = {
        "HOME",
        "LANG",
        "LC_ALL",
        "PATH",
        "PYTHONPATH",
        "TMPDIR",
        "VIRTUAL_ENV",
        "LLM_API_KEY",
        "LLM_BASE_URL",
    }
    child = {key: value for key, value in parent.items() if key in allowed}
    for key in list(child):
        upper = key.upper()
        if key not in required and any(marker in upper for marker in SENSITIVE_ENV_MARKERS):
            child.pop(key, None)
    child.update(
        {
            "OMP_NUM_THREADS": str(cpu_threads),
            "OPENBLAS_NUM_THREADS": str(cpu_threads),
            "MKL_NUM_THREADS": str(cpu_threads),
            "NUMEXPR_NUM_THREADS": str(cpu_threads),
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONHASHSEED": "0",
            "CUDA_VISIBLE_DEVICES": "" if gpu_device is None else str(gpu_device),
        }
    )
    python_dir = str(Path(sys.prefix) / "bin")
    inherited_path = child.get("PATH", "")
    child["PATH"] = python_dir + (os.pathsep + inherited_path if inherited_path else "")
    child["VIRTUAL_ENV"] = str(Path(sys.prefix))
    if reference_dir is not None:
        reference = str(Path(reference_dir).resolve())
        inherited_pythonpath = child.get("PYTHONPATH", "")
        child["PYTHONPATH"] = reference + (
            os.pathsep + inherited_pythonpath if inherited_pythonpath else ""
        )
    return child


@contextlib.contextmanager
def _datamaster_protocol_router(
    spec: DataMasterRunSpec,
    *,
    upstream_base: str,
    upstream_api_key: str,
):
    """Route one released tree through the honest four-proposal control seam."""

    loader_path = (
        Path(spec.reference_dir).resolve()
        / "initial_code"
        / "data_loader_format"
        / spec.task_id
        / "data_loader.py"
    )
    if not loader_path.is_file():
        raise DataMasterLaunchError(
            f"pinned released DataMaster loader is missing for {spec.task_id}"
        )
    algorithm_source = Path(spec.algorithm_path).resolve().read_text(encoding="utf-8")
    loader_source = loader_path.read_text(encoding="utf-8")
    local_key = secrets.token_urlsafe(32)
    server = build_protocol_router(
        "127.0.0.1",
        0,
        algorithm_source=algorithm_source,
        loader_source=loader_source,
        task_id=spec.task_id,
        agent_seed=spec.agent_seed,
        reference_dir=str(Path(spec.reference_dir).resolve()),
        workspace_root=str(Path(spec.run_dir).resolve()),
        upstream_base=upstream_base,
        upstream_api_key=upstream_api_key,
        local_api_key=local_key,
        timeout_s=300.0,
    )
    thread = threading.Thread(
        target=server.serve_forever,
        name="jsmb-datamaster-control",
        daemon=True,
    )
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield {
            "base_url": f"http://{host}:{port}/v1",
            "api_key": local_key,
            "state": server.state,
            "released_loader_path": str(loader_path),
            "released_loader_sha256": sha256_file(loader_path),
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        if thread.is_alive():
            raise DataMasterLaunchError("DataMaster protocol router did not stop cleanly")


def _run_released_playground(spec: DataMasterRunSpec) -> dict[str, Any]:
    """Invoke the released DataTree in-process so initial code is source, not a path."""

    reference = Path(spec.reference_dir).resolve()
    # Resolve every caller path before entering the released checkout.  Relative
    # paths otherwise silently rebase onto DataMaster and break hash-bound runs.
    algorithm_path = Path(spec.algorithm_path).resolve()
    config_path = Path(spec.config_out).resolve()
    run_dir = Path(spec.run_dir).resolve()
    description_path = (
        Path(spec.data_root).resolve()
        / spec.task_id
        / "prepared"
        / "public"
        / "description.md"
    )
    algorithm_source = algorithm_path.read_text(encoding="utf-8")
    description = description_path.read_text(encoding="utf-8")
    catalog_seed: dict[str, Any] | None = None
    if spec.catalog_discovery_enabled:
        from .jsmb_catalog_seed import run_catalog_seed

        catalog_seed = run_catalog_seed(
            data_root=Path(spec.data_root).resolve(),
            task_id=spec.task_id,
            agent_seed=spec.agent_seed,
            run_dir=run_dir,
            reference_dir=reference,
            approved_sources_root=spec.approved_sources_root,
        )
    original_cwd = Path.cwd()
    original_sys_path = list(sys.path)
    original_pythonpath = os.environ.get("PYTHONPATH")
    root_logger = logging.getLogger()
    original_root_handlers = tuple(root_logger.handlers)
    original_root_handler_ids = {id(handler) for handler in original_root_handlers}
    original_root_filters = tuple(root_logger.filters)
    original_root_level = root_logger.level
    original_logging_disable = logging.root.manager.disable
    try:
        os.chdir(reference)
        overlay = config_path.parent / "runtime_overlay"
        required_paths = [overlay, reference, reference / "mle-bench"]
        existing = [
            entry
            for entry in original_sys_path
            if entry not in {str(path) for path in required_paths}
        ]
        sys.path[:] = [str(path) for path in required_paths if path.is_dir()] + existing
        # DataTree starts the released grading server in a fresh subprocess.
        # Updating ``sys.path`` is sufficient for the in-process runner but is
        # invisible to that child, so export the exact same hash-recorded
        # runtime roots through PYTHONPATH for the duration of the released run.
        # The overlay must remain first because it resolves the upstream
        # ``operate_submission.py``/``operate_submission/`` namespace clash.
        inherited_pythonpath = [
            entry
            for entry in (original_pythonpath or "").split(os.pathsep)
            if entry and entry not in {str(path) for path in required_paths}
        ]
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(path) for path in required_paths if path.is_dir()]
            + inherited_pythonpath
        )
        playground_class = _ensure_datamaster_registered()
        from run import run_single_task  # type: ignore  # imported from pinned reference

        with _bounded_released_search_config(spec) as search_record:
            with _released_public_validation_server(
                spec, reference_dir=reference
            ) as validation_record:
                result = run_single_task(
                    "data_master",
                    config_path,
                    run_dir,
                    spec.task_id,
                    description,
                    initial_code=algorithm_source,
                    initial_instruction=(
                        "Use the supplied algorithm template byte-for-byte. Data nodes may modify only "
                        "MyDataLoader.setup(); never modify model, metric, folds, or submission schema."
                    ),
                    test_feedback=False,
                )
    finally:
        # Released DataMaster adds a root FileHandler for each run but does not
        # remove it.  Without this ownership cleanup, a later JOINT run writes
        # into D's already-closed log and correctly trips the arm-isolation
        # guard.  Preserve caller-owned handlers and close only handlers added
        # by this released invocation.
        for handler in list(root_logger.handlers):
            if id(handler) in original_root_handler_ids:
                continue
            root_logger.removeHandler(handler)
            with contextlib.suppress(Exception):
                handler.flush()
            with contextlib.suppress(Exception):
                handler.close()
        for handler in original_root_handlers:
            if all(handler is not current for current in root_logger.handlers):
                root_logger.addHandler(handler)
        root_logger.filters[:] = list(original_root_filters)
        root_logger.setLevel(original_root_level)
        logging.disable(original_logging_disable)
        os.chdir(original_cwd)
        sys.path[:] = original_sys_path
        if original_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = original_pythonpath
    if not isinstance(result, dict):
        raise DataMasterLaunchError("released DataMaster returned a non-mapping result")
    return {
        **result,
        "jsmb_playground_class": playground_class,
        "jsmb_validation_server": validation_record,
        "jsmb_search_limits": search_record,
        **(
            {"jsmb_catalog_seed": catalog_seed}
            if spec.catalog_discovery_enabled
            else {}
        ),
    }


def _ensure_datamaster_registered() -> str:
    """Load the released registration side effect and reject BasePlayground fallback."""

    importlib.import_module("playground.data_master.core.playground")
    from evomaster.core import get_registry_info  # type: ignore

    registered = get_registry_info()
    class_name = registered.get("data_master")
    if class_name != "DataTreePlayground":
        raise DataMasterLaunchError(
            "released data_master did not register DataTreePlayground; refusing BasePlayground fallback"
        )
    return class_name


def _snapshot_records(run_dir: Path) -> list[dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(run_dir).glob("**/logs/uct_nodes/*.json")):
        if path.name == "node.json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        event = payload.get("snapshot_event")
        executed = event == "completed" or (
            event == "updated" and int(payload.get("visits") or 0) > 0
        )
        if not executed or payload.get("stage") not in {
            "initial",
            "red",
            "black",
            "terminal",
        }:
            continue
        node_id = str(payload.get("id", path.stem))
        records[node_id] = payload
    return [records[key] for key in sorted(records)]


class _ProtocolEvidenceError(ValueError):
    """A content-free reason that router evidence cannot support the claim."""


def _protocol_require(condition: bool, code: str) -> None:
    if not condition:
        raise _ProtocolEvidenceError(code)


def _regular_utf8(path: Path, *, code: str) -> str:
    try:
        _protocol_require(path.is_file() and not path.is_symlink(), code)
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise _ProtocolEvidenceError(code) from exc


def _valid_bounded_shape(shape: Any) -> bool:
    if not isinstance(shape, Mapping) or set(shape) != _RESPONSE_SHAPE_FIELDS:
        return False
    if type(shape.get("content_present")) is not bool:
        return False
    if type(shape.get("reasoning_content_present")) is not bool:
        return False
    if shape.get("finish_reason") not in {
        None,
        "tool_calls",
        "stop",
        "length",
        "content_filter",
        "other",
    }:
        return False
    for name in (
        "choice_count",
        "tool_call_count",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    ):
        value = shape.get(name)
        if value is not None and (
            type(value) is not int or not 0 <= value <= 10**9
        ):
            return False
    return True


def _verify_protocol_evidence(
    spec: DataMasterRunSpec,
    evidence: Any,
    snapshot_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify content-addressed router evidence against physical node artifacts.

    The router's aggregate counters are treated only as redundant summaries.
    A positive result requires every one of the four paid records, its compiler
    receipt and its exact released ``code_<node>_dataloader.py`` artifact.
    Cross-stage order is intentionally not specified; within each stage, slots
    must be purchased exactly once in the frozen order 0 then 1.
    """

    try:
        _protocol_require(isinstance(evidence, Mapping), "evidence_not_mapping")
        _protocol_require(
            set(evidence) == _PROTOCOL_EVIDENCE_FIELDS,
            "evidence_schema_invalid",
        )
        claimed_hash = evidence.get("evidence_sha256")
        _protocol_require(
            type(claimed_hash) is str and bool(_SHA256.fullmatch(claimed_hash)),
            "evidence_hash_invalid",
        )
        evidence_body = dict(evidence)
        evidence_body.pop("evidence_sha256", None)
        _protocol_require(
            sha256_bytes(canonical_json(evidence_body).encode("utf-8"))
            == claimed_hash,
            "evidence_hash_mismatch",
        )
        _protocol_require(evidence.get("schema_version") == 2, "schema_version_invalid")
        _protocol_require(evidence.get("role") == CONTROL_ADAPTER_ID, "role_invalid")
        _protocol_require(
            evidence.get("paid_request_transform_identity")
            == PAID_REQUEST_TRANSFORM_ID,
            "transform_identity_invalid",
        )
        _protocol_require(
            evidence.get("compiler_grammar_id") == COMPILER_GRAMMAR_ID,
            "compiler_identity_invalid",
        )
        _protocol_require(
            evidence.get("proposal_schema_id") == PROPOSAL_SCHEMA_ID,
            "proposal_schema_identity_invalid",
        )
        _protocol_require(evidence.get("task_id") == spec.task_id, "task_mismatch")
        _protocol_require(
            evidence.get("agent_seed") == spec.agent_seed, "agent_seed_mismatch"
        )
        _protocol_require(
            evidence.get("algorithm_sha256") == spec.expected_algorithm_sha256,
            "algorithm_hash_mismatch",
        )
        _protocol_require(
            evidence.get("provider_code_accepted") is False
            and evidence.get("task_rows_forwarded") is False
            and evidence.get("outcome_fields_forwarded") is False
            and evidence.get("router_request_or_response_content_persisted") is False,
            "privacy_boundary_invalid",
        )

        expected_paid = spec.limits.min_red_nodes + spec.limits.min_black_nodes
        minimum_nodes = 1 + expected_paid
        expected_inbound = (
            minimum_nodes * RAW_PROTOCOL_ATTEMPTS_PER_COMPLETED_NODE
        )
        inbound_hashes = evidence.get("inbound_request_sha256")
        _protocol_require(
            evidence.get("inbound_request_count") == expected_inbound
            and isinstance(inbound_hashes, list)
            and len(inbound_hashes) == expected_inbound
            and all(
                type(value) is str and bool(_SHA256.fullmatch(value))
                for value in inbound_hashes
            ),
            "inbound_request_evidence_invalid",
        )
        paid_records = evidence.get("paid_records")
        _protocol_require(
            isinstance(paid_records, list) and len(paid_records) == expected_paid,
            "paid_records_missing_or_wrong_count",
        )

        # Resolve immutable physical inputs once.  These hashes are rechecked in
        # every compiler receipt instead of trusting a router-level aggregate.
        reference = Path(spec.reference_dir).resolve()
        base_loader_path = (
            reference
            / "initial_code"
            / "data_loader_format"
            / spec.task_id
            / "data_loader.py"
        )
        base_dataloader_path = (
            reference
            / "playground/search_dataset_tools/operate_submission/base_dataloader.py"
        )
        base_loader_source = _regular_utf8(
            base_loader_path, code="physical_base_loader_missing"
        )
        base_dataloader_source = _regular_utf8(
            base_dataloader_path, code="physical_base_dataloader_missing"
        )
        algorithm_source = _regular_utf8(
            Path(spec.algorithm_path).resolve(), code="physical_algorithm_missing"
        )
        base_loader_sha256 = compiler_sha256_text(base_loader_source)
        base_dataloader_sha256 = compiler_sha256_text(base_dataloader_source)
        _protocol_require(
            base_loader_sha256 == evidence.get("released_loader_sha256"),
            "released_loader_hash_mismatch",
        )
        _protocol_require(
            evidence.get("workspace_root_sha256")
            == sha256_bytes(str(Path(spec.run_dir).resolve()).encode("utf-8")),
            "workspace_root_hash_mismatch",
        )

        initial_snapshots = [
            snapshot
            for snapshot in snapshot_records
            if snapshot.get("stage") == "initial"
            and type(snapshot.get("id")) is str
            and re.fullmatch(r"[A-Za-z0-9_-]+", str(snapshot["id"]))
        ]
        _protocol_require(
            len(initial_snapshots) == 1, "initial_snapshot_count_invalid"
        )
        initial_id = str(initial_snapshots[0]["id"])
        initial_record = evidence.get("initial_write_record")
        _protocol_require(
            isinstance(initial_record, Mapping)
            and set(initial_record) == _INITIAL_WRITE_RECORD_FIELDS,
            "initial_write_record_schema_invalid",
        )
        initial_claimed_hash = initial_record.get("initial_write_record_sha256")
        _protocol_require(
            type(initial_claimed_hash) is str
            and bool(_SHA256.fullmatch(initial_claimed_hash)),
            "initial_write_record_hash_invalid",
        )
        initial_body = dict(initial_record)
        initial_body.pop("initial_write_record_sha256", None)
        _protocol_require(
            sha256_bytes(canonical_json(initial_body).encode("utf-8"))
            == initial_claimed_hash,
            "initial_write_record_hash_mismatch",
        )
        _protocol_require(
            initial_record.get("node_id_sha256")
            == sha256_bytes(initial_id.encode("utf-8"))
            and initial_record.get("template_sha256")
            == spec.expected_algorithm_sha256
            and initial_record.get("loader_sha256") == base_loader_sha256
            and initial_record.get("expected_tool_result_count") == 2
            and initial_record.get("write_authenticated") is True
            and initial_record.get("artifact_sha256_verified") is True,
            "initial_write_record_binding_invalid",
        )
        all_templates = [
            path
            for path in Path(spec.run_dir).glob("**/code_*_template.py")
            if path.name == f"code_{initial_id}_template.py"
        ]
        all_initial_loaders = [
            path
            for path in Path(spec.run_dir).glob("**/code_*_dataloader.py")
            if path.name == f"code_{initial_id}_dataloader.py"
        ]
        _protocol_require(
            len(all_templates) == 1 and len(all_initial_loaders) == 1,
            "initial_write_artifact_count_invalid",
        )
        _protocol_require(
            all_templates[0].parent.resolve() == all_initial_loaders[0].parent.resolve()
            and sha256_bytes(
                str(all_templates[0].parent.resolve()).encode("utf-8")
            )
            == initial_record.get("workspace_sha256"),
            "initial_workspace_binding_mismatch",
        )
        initial_template_source = _regular_utf8(
            all_templates[0], code="initial_template_artifact_invalid"
        )
        initial_loader_source = _regular_utf8(
            all_initial_loaders[0], code="initial_loader_artifact_invalid"
        )
        _protocol_require(
            compiler_sha256_text(initial_template_source)
            == spec.expected_algorithm_sha256
            and compiler_sha256_text(initial_loader_source) == base_loader_sha256,
            "initial_write_artifact_hash_mismatch",
        )

        node_by_hash: dict[str, tuple[str, str]] = {}
        for snapshot in snapshot_records:
            node_id = snapshot.get("id")
            stage = snapshot.get("stage")
            if (
                type(node_id) is str
                and re.fullmatch(r"[A-Za-z0-9_-]+", node_id)
                and stage in {"red", "black"}
            ):
                node_hash = sha256_bytes(node_id.encode("utf-8"))
                _protocol_require(node_hash not in node_by_hash, "duplicate_node_hash")
                node_by_hash[node_hash] = (node_id, str(stage))
        _protocol_require(
            len(node_by_hash) == expected_paid, "paid_snapshot_count_mismatch"
        )

        slots_seen: dict[str, list[int]] = {"red": [], "black": []}
        paid_hashes: list[str] = []
        typed_count = 0
        failure_count = 0
        bound_artifact_hashes: list[str] = []
        for index, record in enumerate(paid_records, start=1):
            _protocol_require(isinstance(record, Mapping), "paid_record_not_mapping")
            _protocol_require(
                set(record) == _PAID_RECORD_FIELDS, "paid_record_schema_invalid"
            )
            _protocol_require(record.get("ordinal") == index, "paid_ordinal_invalid")
            stage = record.get("stage")
            slot = record.get("slot")
            _protocol_require(stage in {"red", "black"}, "paid_stage_invalid")
            _protocol_require(type(slot) is int and slot in {0, 1}, "paid_slot_invalid")
            _protocol_require(
                slot == len(slots_seen[str(stage)]), "within_stage_slot_order_invalid"
            )
            slots_seen[str(stage)].append(slot)

            for hash_field in (
                "node_id_sha256",
                "workspace_sha256",
                "request_sha256",
                "response_sha256",
                "normalized_response_sha256",
                "compiled_loader_sha256",
                "assembly_sha256",
            ):
                value = record.get(hash_field)
                _protocol_require(
                    type(value) is str and bool(_SHA256.fullmatch(value)),
                    "paid_hash_field_invalid",
                )
            paid_hashes.append(str(record["request_sha256"]))
            _protocol_require(
                record.get("request_transform_identity")
                == PAID_REQUEST_TRANSFORM_ID,
                "record_transform_identity_invalid",
            )
            _protocol_require(
                record.get("compiler_grammar_id") == COMPILER_GRAMMAR_ID
                and record.get("proposal_schema_id") == PROPOSAL_SCHEMA_ID,
                "record_compiler_identity_invalid",
            )
            _protocol_require(
                record.get("authoritative_binding_injected") is True
                and record.get("write_authenticated") is True
                and record.get("artifact_sha256_verified") is True
                and record.get("provider_code_accepted") is False
                and record.get("task_rows_forwarded") is False
                and record.get("outcome_fields_forwarded") is False
                and type(record.get("mixed_content_removed")) is bool,
                "record_control_boundary_invalid",
            )
            _protocol_require(
                type(record.get("http_status")) is int
                and 0 <= int(record["http_status"]) <= 599,
                "http_status_invalid",
            )
            _protocol_require(
                _valid_bounded_shape(record.get("response_shape")),
                "response_shape_invalid",
            )

            node_binding = node_by_hash.get(str(record["node_id_sha256"]))
            _protocol_require(node_binding is not None, "paid_node_not_in_tree")
            node_id, snapshot_stage = node_binding
            _protocol_require(snapshot_stage == stage, "paid_node_stage_mismatch")
            candidates = [
                path
                for path in Path(spec.run_dir).glob("**/code_*_dataloader.py")
                if path.name == f"code_{node_id}_dataloader.py"
            ]
            _protocol_require(
                len(candidates) == 1, "compiled_loader_artifact_count_invalid"
            )
            _protocol_require(
                sha256_bytes(str(candidates[0].parent.resolve()).encode("utf-8"))
                == record.get("workspace_sha256"),
                "workspace_artifact_binding_mismatch",
            )
            artifact_source = _regular_utf8(
                candidates[0], code="compiled_loader_artifact_invalid"
            )
            artifact_sha256 = compiler_sha256_text(artifact_source)
            _protocol_require(
                artifact_sha256 == record.get("compiled_loader_sha256"),
                "compiled_loader_artifact_hash_mismatch",
            )

            receipt = record.get("compiler_receipt")
            _protocol_require(isinstance(receipt, Mapping), "receipt_not_mapping")
            _protocol_require(
                set(receipt) == _COMPILER_RECEIPT_FIELDS,
                "receipt_schema_invalid",
            )
            try:
                verify_receipt(receipt)
            except LoaderCompilerError as exc:
                raise _ProtocolEvidenceError("receipt_hash_invalid") from exc

            context = ProposalContext(
                task_id=spec.task_id,
                stage=str(stage),
                slot=int(slot),
                agent_seed=spec.agent_seed,
            )
            expected_context = context.as_dict()
            _protocol_require(
                receipt.get("context") == expected_context,
                "receipt_context_mismatch",
            )
            _protocol_require(
                receipt.get("schema_version") == 1
                and receipt.get("compiler_grammar_id") == COMPILER_GRAMMAR_ID
                and receipt.get("proposal_schema_id") == PROPOSAL_SCHEMA_ID
                and receipt.get("provider_code_accepted") is False
                and receipt.get("provider_rows_or_outcomes_forwarded") is False
                and receipt.get("immutable_test_semantics") is True
                and receipt.get("immutable_validation_semantics") is True,
                "receipt_control_boundary_invalid",
            )
            _protocol_require(
                receipt.get("algorithm_sha256") == spec.expected_algorithm_sha256
                and receipt.get("base_loader_sha256") == base_loader_sha256
                and receipt.get("base_dataloader_sha256") == base_dataloader_sha256
                and receipt.get("compiled_loader_sha256") == artifact_sha256
                and receipt.get("compiled_loader_sha256")
                == record.get("compiled_loader_sha256")
                and receipt.get("assembly_sha256") == record.get("assembly_sha256"),
                "receipt_artifact_binding_invalid",
            )
            expected_assembly = (
                base_dataloader_source.rstrip()
                + "\n\n"
                + artifact_source.rstrip()
                + "\n\n"
                + algorithm_source.rstrip()
                + "\n"
            )
            _protocol_require(
                compiler_sha256_text(expected_assembly)
                == receipt.get("assembly_sha256"),
                "assembly_hash_mismatch",
            )
            _protocol_require(
                compiler_sha256_json(proposal_schema(context))
                == receipt.get("proposal_schema_sha256"),
                "proposal_schema_hash_mismatch",
            )

            typed = record.get("typed_plan_valid")
            failed = record.get("generation_failure_abstention")
            _protocol_require(
                type(typed) is bool and type(failed) is bool and typed != failed,
                "typed_failure_partition_invalid",
            )
            if typed:
                typed_count += 1
                _protocol_require(
                    record.get("provider_failure_code") is None
                    and receipt.get("provider_failure_code") is None,
                    "typed_provider_failure_invalid",
                )
                proposal_codes = receipt.get("proposal_codes")
                _protocol_require(
                    isinstance(proposal_codes, Mapping), "typed_proposal_missing"
                )
                try:
                    validated = validate_proposal(
                        {"proposal": dict(proposal_codes)}, context
                    )
                except LoaderCompilerError as exc:
                    raise _ProtocolEvidenceError("typed_proposal_invalid") from exc
                _protocol_require(
                    receipt.get("proposal_sha256")
                    == compiler_sha256_json(validated.as_dict()),
                    "proposal_hash_mismatch",
                )
                _protocol_require(
                    record.get("variant_id") == validated.variant_id
                    and receipt.get("variant_id") == validated.variant_id
                    and record.get("planner_status")
                    == receipt.get("planner_status")
                    and receipt.get("planner_status") in {"applied", "model_abstention"},
                    "typed_planner_status_invalid",
                )
                if receipt.get("planner_status") == "applied":
                    _protocol_require(
                        receipt.get("mutation_scope") == "training_only"
                        and receipt.get("helper_sha256")
                        == compiler_sha256_text(
                            reviewed_helper_source(validated.variant_id)
                        ),
                        "applied_helper_binding_invalid",
                    )
                else:
                    _protocol_require(
                        receipt.get("mutation_scope") == "none"
                        and receipt.get("helper_sha256") is None,
                        "model_abstention_scope_invalid",
                    )
                _protocol_require(
                    200 <= int(record["http_status"]) < 300,
                    "typed_http_status_invalid",
                )
            else:
                failure_count += 1
                failure_code = record.get("provider_failure_code")
                _protocol_require(
                    failure_code in PROVIDER_FAILURE_CODES
                    and receipt.get("provider_failure_code") == failure_code
                    and record.get("planner_status")
                    == receipt.get("planner_status")
                    == "generation_failure_abstention"
                    and record.get("variant_id")
                    == receipt.get("variant_id")
                    == "generation_failure_abstention"
                    and receipt.get("proposal_codes") is None
                    and receipt.get("proposal_sha256") is None
                    and receipt.get("mutation_scope") == "none"
                    and receipt.get("helper_sha256") is None,
                    "generation_failure_receipt_invalid",
                )
                status = int(record["http_status"])
                _protocol_require(
                    (failure_code == "transport_error" and status == 0)
                    or (failure_code == "http_error" and not 200 <= status < 300)
                    or (
                        failure_code not in {"transport_error", "http_error"}
                        and 200 <= status < 300
                    ),
                    "generation_failure_http_status_invalid",
                )
            bound_artifact_hashes.append(artifact_sha256)

        _protocol_require(
            slots_seen == {"red": [0, 1], "black": [0, 1]},
            "stage_slot_frame_incomplete",
        )
        _protocol_require(
            len(set(paid_hashes)) == expected_paid,
            "paid_request_hashes_not_unique",
        )
        _protocol_require(
            evidence.get("paid_proposal_count") == expected_paid
            and evidence.get("paid_stage_counts")
            == {
                "red": spec.limits.min_red_nodes,
                "black": spec.limits.min_black_nodes,
            }
            and evidence.get("paid_request_sha256") == paid_hashes
            and evidence.get("valid_typed_proposal_count") == typed_count
            and evidence.get("generation_failure_abstention_count") == failure_count,
            "paid_aggregate_mismatch",
        )
        _protocol_require(
            evidence.get("unique_node_count") == minimum_nodes
            and evidence.get("finished_node_count") == minimum_nodes
            and evidence.get("pending_finish_count") == 0
            and evidence.get("deterministic_counts")
            == {"initial": 1, "finish": minimum_nodes, "metric": minimum_nodes}
            and evidence.get("protocol_errors") == [],
            "node_control_aggregate_mismatch",
        )
        return {
            "passed": True,
            "failure_codes": [],
            "verified_paid_record_count": expected_paid,
            "verified_compiled_loader_sha256": bound_artifact_hashes,
            "cross_stage_order_claimed": False,
            "within_stage_slot_order": {"red": [0, 1], "black": [0, 1]},
        }
    except (
        _ProtocolEvidenceError,
        LoaderCompilerError,
        OSError,
        UnicodeError,
        ValueError,
        TypeError,
    ) as exc:
        code = str(exc) if isinstance(exc, _ProtocolEvidenceError) else "verification_error"
        return {
            "passed": False,
            "failure_codes": [code],
            "verified_paid_record_count": 0,
            "verified_compiled_loader_sha256": [],
            "cross_stage_order_claimed": False,
            "within_stage_slot_order": {"red": [0, 1], "black": [0, 1]},
        }


def _catalog_source_summary(
    spec: DataMasterRunSpec, result: Mapping[str, Any]
) -> dict[str, Any]:
    seed = result.get("jsmb_catalog_seed")
    if not spec.catalog_discovery_enabled:
        if seed is not None:
            raise DataMasterLaunchError(
                "catalog seed appeared although discovery was disabled"
            )
        return {
            "enabled": False,
            "accepted": (),
            "rejected": (),
            "licenses": {},
            "overlap_audit_passed": True,
            "overlap_audit_sha256": sha256_bytes(
                canonical_json(
                    {"schema_version": 1, "role": "catalog_seed_disabled"}
                ).encode()
            ),
            "provenance": {"catalog_seed_enabled": False},
            "source_decisions": [],
            "source_abstention": None,
        }
    if not isinstance(seed, Mapping):
        raise DataMasterLaunchError(
            "enabled catalog discovery lacks its immutable seed receipt"
        )
    unsigned = dict(seed)
    receipt_sha = unsigned.pop("receipt_sha256", None)
    if (
        receipt_sha != sha256_bytes(canonical_json(unsigned).encode())
        or seed.get("producer_identity")
        != "datamaster_compatible_catalog_seed"
        or seed.get("task_id") != spec.task_id
        or seed.get("agent_seed") != spec.agent_seed
        or seed.get("private_labels_present") is not False
        or seed.get("dataset_content_downloaded_by_seed") is not False
    ):
        raise DataMasterLaunchError("catalog seed receipt identity/hash is invalid")
    raw_decisions = seed.get("source_decisions")
    if not isinstance(raw_decisions, list):
        raise DataMasterLaunchError("catalog seed source decisions are malformed")
    accepted: list[str] = []
    rejected: list[str] = []
    licenses: dict[str, str] = {}
    normalized: list[dict[str, Any]] = []
    for raw in raw_decisions:
        if not isinstance(raw, Mapping) or set(raw) != {
            "source_id",
            "decision",
            "license",
            "overlap_audit_passed",
        }:
            raise DataMasterLaunchError("catalog source-decision schema is invalid")
        source_id = str(raw["source_id"])
        if not re.fullmatch(r"source_[0-9a-f]{64}", source_id):
            raise DataMasterLaunchError("catalog source ID is not content-addressed")
        decision = raw["decision"]
        overlap = raw["overlap_audit_passed"] is True
        license_id = raw["license"]
        if decision == "accepted":
            if not overlap or not isinstance(license_id, str) or not license_id:
                raise DataMasterLaunchError(
                    "accepted catalog source lacks licence/overlap evidence"
                )
            accepted.append(source_id)
            licenses[source_id] = license_id
        elif decision == "rejected":
            rejected.append(source_id)
        else:
            raise DataMasterLaunchError("unknown catalog source decision")
        normalized.append(
            {
                "source_id": source_id,
                "decision": decision,
                "license": license_id,
                "overlap_audit_passed": overlap,
            }
        )
    if len({row["source_id"] for row in normalized}) != len(normalized) or set(
        accepted
    ) & set(rejected):
        raise DataMasterLaunchError("catalog source decisions conflict")
    admitted_ids = seed.get("admitted_source_ids")
    seed_used_ids = seed.get("used_source_ids")
    if (
        not isinstance(admitted_ids, list)
        or sorted(accepted) != sorted(map(str, admitted_ids))
        or not isinstance(seed_used_ids, list)
        or set(map(str, seed_used_ids)) - set(accepted)
    ):
        raise DataMasterLaunchError(
            "catalog accepted decisions differ from admitted/used source evidence"
        )
    usage = result.get("jsmb_catalog_usage")
    used_ids = list(map(str, seed_used_ids))
    usage_provenance: dict[str, Any] | None = None
    if usage is not None:
        if not isinstance(usage, Mapping):
            raise DataMasterLaunchError("catalog usage receipt is malformed")
        unsigned_usage = dict(usage)
        usage_sha = unsigned_usage.pop("usage_receipt_sha256", None)
        raw_used = usage.get("used_source_ids")
        raw_admitted = usage.get("admitted_source_ids")
        if (
            usage_sha != sha256_bytes(canonical_json(unsigned_usage).encode())
            or usage.get("producer_identity")
            != "datamaster_compatible_catalog_seed"
            or usage.get("task_id") != spec.task_id
            or usage.get("agent_seed") != spec.agent_seed
            or usage.get("task_card_id") != seed.get("task_card_id")
            or usage.get("seed_receipt_sha256") != receipt_sha
            or usage.get("private_labels_present") is not False
            or not isinstance(raw_admitted, list)
            or sorted(map(str, raw_admitted)) != sorted(accepted)
            or not isinstance(raw_used, list)
            or set(map(str, raw_used)) - set(accepted)
        ):
            raise DataMasterLaunchError("catalog usage receipt identity/hash is invalid")
        used_ids = sorted(map(str, raw_used))
        usage_provenance = {
            "usage_receipt_sha256": usage_sha,
            "selected_node_id": usage.get("selected_node_id"),
            "selected_loader_sha256": usage.get("selected_loader_sha256"),
            "source_event_root_after_sha256": usage.get(
                "source_event_root_after_sha256"
            ),
            "used_source_ids": used_ids,
            "claim_boundary": usage.get("claim_boundary"),
        }
    overlap_receipt = {
        "schema_version": 1,
        "role": "outcome_blind_catalog_source_gate",
        "task_card_id": seed.get("task_card_id"),
        "source_event_root_sha256": seed.get("source_event_root_sha256"),
        "accepted_source_ids": sorted(accepted),
        "rejected_source_ids": sorted(rejected),
        "all_accepted_overlap_audits_passed": True,
    }
    return {
        "enabled": True,
        "accepted": tuple(sorted(accepted)),
        "rejected": tuple(sorted(rejected)),
        "licenses": dict(sorted(licenses.items())),
        "overlap_audit_passed": True,
        "overlap_audit_sha256": sha256_bytes(
            canonical_json(overlap_receipt).encode()
        ),
        "provenance": {
            "catalog_seed_enabled": True,
            "producer_identity": seed.get("producer_identity"),
            "claim_boundary": seed.get("claim_boundary"),
            "seed_sha256": seed.get("seed_sha256"),
            "receipt_sha256": receipt_sha,
            "task_card_id": seed.get("task_card_id"),
            "discovery_result_sha256": seed.get("discovery_result_sha256"),
            "source_event_root_sha256": seed.get("source_event_root_sha256"),
            "source_abstention": seed.get("source_abstention"),
            "admitted_source_ids": list(map(str, admitted_ids)),
            "used_source_ids": used_ids,
            "source_usage_scope": seed.get("source_usage_scope"),
            "selected_loader_usage": usage_provenance,
        },
        "source_decisions": normalized,
        "source_abstention": seed.get("source_abstention"),
    }


def _public_metric_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return records carrying a finite public-validation metric and a submission."""

    eligible = []
    for record in records:
        metric = record.get("metric")
        if (
            record.get("stage") not in {"initial", "red", "black"}
            or isinstance(metric, bool)
            or not isinstance(metric, (int, float))
            or not math.isfinite(float(metric))
            or record.get("has_submission") is not True
        ):
            continue
        eligible.append(record)
    return eligible


def _released_data_state(
    spec: DataMasterRunSpec,
    records: list[dict[str, Any]],
    result: Mapping[str, Any],
) -> tuple[DataStateManifest, dict[str, Any]]:
    eligible = _public_metric_records(records)
    if not eligible:
        raise DataMasterLaunchError(
            "released tree produced no public-metric data state"
        )
    directions = {
        bool(record.get("maximize"))
        for record in eligible
        if record.get("maximize") is not None
    }
    if len(directions) > 1:
        raise DataMasterLaunchError("released tree metric direction drifted")
    maximize = next(iter(directions), False)
    stage_rank = {"initial": 0, "red": 1, "black": 2}
    selected = sorted(
        eligible,
        key=lambda record: (
            -float(record["metric"]) if maximize else float(record["metric"]),
            stage_rank[str(record["stage"])],
            str(record["id"]),
        ),
    )[0]
    selected_id = str(selected["id"])
    loaders = sorted(Path(spec.run_dir).glob(f"**/code_{selected_id}_dataloader.py"))
    if len(loaders) != 1:
        raise DataMasterLaunchError(
            "selected released node does not have exactly one loader artifact"
        )
    loader = loaders[0]
    loader_sha = sha256_file(loader)

    catalog_usage: dict[str, Any] | None = None
    result_for_catalog: Mapping[str, Any] = result
    if spec.catalog_discovery_enabled:
        from .jsmb_catalog_seed import finalize_catalog_usage

        catalog_usage = finalize_catalog_usage(
            data_root=Path(spec.data_root).resolve(),
            task_id=spec.task_id,
            agent_seed=spec.agent_seed,
            run_dir=Path(spec.run_dir).resolve(),
            selected_node_id=selected_id,
            selected_loader_path=loader,
            approved_sources_root=spec.approved_sources_root,
        )
        result_for_catalog = {**dict(result), "jsmb_catalog_usage": catalog_usage}

    stage_order = {"initial": 0, "red": 1, "black": 2}
    ordered = sorted(
        records,
        key=lambda record: (
            stage_order.get(str(record.get("stage")), 9),
            str(record.get("snapshot_ts", "")),
            str(record.get("id", "")),
        ),
    )
    by_id = {str(record["id"]): record for record in ordered}
    ancestry_reversed: list[str] = []
    cursor: str | None = selected_id
    while cursor in by_id:
        ancestry_reversed.append(cursor)
        parent = by_id[cursor].get("parent")
        cursor = str(parent) if isinstance(parent, str) and parent else None
    ancestry = tuple(reversed(ancestry_reversed))
    catalog = _catalog_source_summary(spec, result_for_catalog)
    provenance = {
        "schema_version": 1,
        "role": "released_datamaster_tree_selection",
        "selection_scope": "public_validation_only",
        "selected_node_id": selected_id,
        "selected_public_metric": float(selected["metric"]),
        "maximize": maximize,
        "node_ids": [str(record["id"]) for record in ordered],
        "node_stages": [str(record["stage"]) for record in ordered],
        "accepted_source_ids": list(catalog["accepted"]),
        "rejected_source_ids": list(catalog["rejected"]),
        "catalog_seed": catalog["provenance"],
    }
    overlap = {
        "schema_version": 1,
        "role": "source_overlap_audit",
        "accepted_source_ids": list(catalog["accepted"]),
        "decision": (
            "pass_all_accepted_sources_audited"
            if catalog["accepted"]
            else "pass_no_external_source_admitted"
        ),
        "catalog_overlap_audit_sha256": catalog["overlap_audit_sha256"],
    }
    manifest = DataStateManifest.create(
        task_id=spec.task_id,
        producer_identity="datamaster_compatible",
        agent_seed=spec.agent_seed,
        algorithm_code_sha256=spec.expected_algorithm_sha256,
        loader_sha256=loader_sha,
        data_artifact_sha256=loader_sha,
        node_ids=tuple(str(record["id"]) for record in ordered),
        node_stages=tuple(str(record["stage"]) for record in ordered),
        ancestry=ancestry,
        accepted_source_ids=catalog["accepted"],
        rejected_source_ids=catalog["rejected"],
        source_licenses=catalog["licenses"],
        provenance_sha256=sha256_bytes(canonical_json(provenance).encode()),
        overlap_audit_sha256=catalog["overlap_audit_sha256"],
        overlap_audit_passed=bool(catalog["overlap_audit_passed"]),
    )
    return manifest, {
        "selected_node_id": selected_id,
        "selected_loader_path": str(loader.resolve()),
        "selected_loader_sha256": loader_sha,
        "selection_provenance": provenance,
        "overlap_audit": overlap,
        "source_decisions": catalog["source_decisions"],
        "source_abstention": catalog["source_abstention"],
        "catalog_usage": catalog_usage,
    }


def audit_released_run(spec: DataMasterRunSpec, result: Mapping[str, Any]) -> dict[str, Any]:
    records = _snapshot_records(spec.run_dir)
    stage_counts = {
        stage: sum(1 for item in records if item.get("stage") == stage)
        for stage in ("initial", "red", "black")
    }
    templates = sorted(Path(spec.run_dir).glob("**/code_*_template.py"))
    template_hashes = {str(path.resolve()): sha256_file(path) for path in templates}
    algorithm_preserved = bool(template_hashes) and all(
        digest == spec.expected_algorithm_sha256 for digest in template_hashes.values()
    )
    redaction = result.get("jsmb_released_artifact_redaction")
    removed_artifacts = (
        redaction.get("removed_artifacts")
        if isinstance(redaction, Mapping)
        else []
    )
    memory_artifact_hashes = sorted(
        str(item["sha256"])
        for item in removed_artifacts
        if isinstance(item, Mapping)
        and item.get("kind") == "released_memory_artifact"
        and isinstance(item.get("sha256"), str)
        and _SHA256.fullmatch(str(item["sha256"]))
    )
    # Census exactly the node-addressed submissions.  The released final save
    # also leaves e.g. working/submission.csv and input/sample_submission.csv,
    # which are not per-node evidence and must not inflate the count.
    node_ids = {
        str(item.get("id"))
        for item in records
        if isinstance(item.get("id"), str) and item.get("id")
    }
    submissions = sorted(
        path
        for path in Path(spec.run_dir).glob("**/submission_*.csv")
        if path.name[len("submission_") : -len(".csv")] in node_ids
    )
    node_trees = sorted(Path(spec.run_dir).glob("**/logs/uct_nodes/node.json"))
    tree_hashes = {str(path.resolve()): sha256_file(path) for path in node_trees}

    completed_node_count = sum(stage_counts.values())
    minimum_completed_node_count = (
        1 + spec.limits.min_red_nodes + spec.limits.min_black_nodes
    )
    search_limits = result.get("jsmb_search_limits")
    expected_raw_attempt_bound = (
        spec.limits.max_steps * RAW_PROTOCOL_ATTEMPTS_PER_COMPLETED_NODE
    )
    expected_paid_proposal_bound = (
        spec.limits.min_red_nodes + spec.limits.min_black_nodes
    )
    search_contract_passed = bool(
        isinstance(search_limits, Mapping)
        and search_limits.get("role") == "bounded_released_uct_per_parent_breadth"
        and search_limits.get("bounded_red_children_per_parent")
        == spec.limits.min_red_nodes
        and search_limits.get("bounded_black_children_per_parent")
        == spec.limits.min_black_nodes
        and search_limits.get("max_completed_nodes") == spec.limits.max_steps
        and search_limits.get("raw_protocol_attempt_upper_bound")
        == expected_raw_attempt_bound
        and search_limits.get("paid_sarvam_proposal_upper_bound")
        == expected_paid_proposal_bound
        and search_limits.get("control_adapter_identity") == CONTROL_ADAPTER_ID
        and search_limits.get("global_stage_count_frame_identity")
        == "datamaster_compatible_exact_global_counts_1_initial_2_red_2_black_v2"
        and search_limits.get("exact_global_stage_counts_enforced") is True
        and search_limits.get("cross_stage_execution_order_claimed") is False
        and search_limits.get("descendant_expansion_after_exact_batch") == "disabled"
    )
    protocol_router = result.get("jsmb_protocol_router")
    protocol_evidence_verification = _verify_protocol_evidence(
        spec, protocol_router, records
    )
    protocol_control_passed = protocol_evidence_verification["passed"] is True
    completed_node_cap_passed = completed_node_count <= spec.limits.max_steps
    depth_gate = (
        stage_counts["initial"] >= 1
        and stage_counts["red"] >= spec.limits.min_red_nodes
        and stage_counts["black"] >= spec.limits.min_black_nodes
        and completed_node_count >= minimum_completed_node_count
        and completed_node_cap_passed
        and search_contract_passed
        and protocol_control_passed
    )
    status = str(result.get("status", "unknown"))
    data_state_manifest: dict[str, Any] | None = None
    data_state_selection: dict[str, Any] | None = None
    # A tree whose nodes never emit the JSMB_PUBLIC_VALIDATION marker (the
    # control-shape smoke pins the raw released algorithm, which prints none)
    # has no metric-bearing record.  That is an observable outcome, not an
    # audit failure: both fields stay None and consumers that require a
    # selected data state reject None explicitly.
    if (
        depth_gate
        and status == "completed"
        and algorithm_preserved
        and _public_metric_records(records)
    ):
        manifest, selection = _released_data_state(spec, records, result)
        data_state_manifest = manifest.to_dict()
        data_state_selection = selection
    catalog_result: Mapping[str, Any] = result
    if data_state_selection and data_state_selection.get("catalog_usage") is not None:
        catalog_result = {
            **dict(result),
            "jsmb_catalog_usage": data_state_selection["catalog_usage"],
        }
    catalog_summary = _catalog_source_summary(spec, catalog_result)
    audit = {
        "schema_version": 1,
        "role": "released_datamaster_bounded_run_audit",
        "task_id": spec.task_id,
        "agent_seed": spec.agent_seed,
        "profile_id": spec.profile_id,
        "reference_commit": _git_head(spec.reference_dir),
        "algorithm_sha256": spec.expected_algorithm_sha256,
        "algorithm_preserved": algorithm_preserved,
        "template_hashes": template_hashes,
        "stage_counts": stage_counts,
        "completed_node_count": completed_node_count,
        "minimum_completed_node_count": minimum_completed_node_count,
        "completed_node_cap": spec.limits.max_steps,
        "completed_node_cap_passed": completed_node_cap_passed,
        "search_limit_semantics": search_limits,
        "search_contract_passed": search_contract_passed,
        "control_adapter_identity": CONTROL_ADAPTER_ID,
        "protocol_router": protocol_router,
        "protocol_control_passed": protocol_control_passed,
        "protocol_evidence_verification": protocol_evidence_verification,
        "raw_protocol_attempt_upper_bound": expected_raw_attempt_bound,
        "paid_sarvam_proposal_upper_bound": expected_paid_proposal_bound,
        "shared_forwarder_paid_call_cap": spec.limits.max_llm_calls,
        "maximum_released_trees_per_shared_profile": (
            spec.limits.max_llm_calls // expected_paid_proposal_bound
        ),
        "depth_gate_passed": depth_gate,
        "run_status": status,
        "released_playground_class": result.get("jsmb_playground_class"),
        "released_path_executed": result.get("jsmb_playground_class")
        == "DataTreePlayground",
        "submission_count": len({path.name for path in submissions}),
        "submission_hashes": {str(p.resolve()): sha256_file(p) for p in submissions},
        "memory_file_count": len(memory_artifact_hashes),
        "memory_artifact_content_retained": False,
        "memory_artifact_sha256": memory_artifact_hashes,
        "released_artifact_redaction_receipt_sha256": (
            redaction.get("receipt_sha256")
            if isinstance(redaction, Mapping)
            else None
        ),
        "tree_hashes": tree_hashes,
        "data_state_manifest": data_state_manifest,
        "data_state_selection": data_state_selection,
        "catalog_seed_enabled": catalog_summary["enabled"],
        "catalog_seed_provenance": catalog_summary["provenance"],
        "source_decisions": catalog_summary["source_decisions"],
        "source_abstention": catalog_summary["source_abstention"],
        "private_labels_present": False,
        "claim_boundary": (
            "released bounded DataTree/UCT/loader execution with a DataMaster-compatible "
            "deterministic control adapter; not the 40-round/12-hour DataMaster paper run"
        ),
    }
    audit["audit_sha256"] = sha256_bytes(canonical_json(audit).encode())
    return audit


def execute(spec: DataMasterRunSpec, *, prepare_only: bool = False) -> dict[str, Any]:
    spec.validate()
    config_record = render_bounded_config(spec)
    if prepare_only:
        payload = {"status": "prepared", "config": config_record}
        atomic_write_json(spec.result_out, payload)
        return payload

    # Validate/scrub before changing directory or importing the released runner.
    child_env = build_child_environment(
        os.environ,
        gpu_device=spec.gpu_device,
        cpu_threads=spec.limits.cpu_threads,
        reference_dir=spec.reference_dir,
    )
    upstream_base = child_env["LLM_BASE_URL"]
    upstream_api_key = child_env["LLM_API_KEY"]
    with _datamaster_protocol_router(
        spec,
        upstream_base=upstream_base,
        upstream_api_key=upstream_api_key,
    ) as router:
        child_env["LLM_BASE_URL"] = str(router["base_url"])
        child_env["LLM_API_KEY"] = str(router["api_key"])
        with _temporary_process_environment(child_env):
            self_before = resource.getrusage(resource.RUSAGE_SELF)
            children_before = resource.getrusage(resource.RUSAGE_CHILDREN)
            started = time.monotonic()
            result = _run_released_playground(spec)
            elapsed = time.monotonic() - started
            redaction_receipt = _redact_released_artifacts(
                run_dir=spec.run_dir,
                config_dir=Path(spec.config_out).resolve().parent,
                forbidden_values=(upstream_api_key, str(router["api_key"])),
            )
            protocol_evidence = _scope_router_persistence_claim(
                router["state"].evidence()
            )
    result = _sanitize_released_result({
        **dict(result),
        "jsmb_protocol_router": protocol_evidence,
        "jsmb_released_loader": {
            "path": router["released_loader_path"],
            "sha256": router["released_loader_sha256"],
        },
        "jsmb_released_artifact_redaction": redaction_receipt,
    })
    self_after = resource.getrusage(resource.RUSAGE_SELF)
    children_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    process_cpu_s = (
        (self_after.ru_utime + self_after.ru_stime)
        - (self_before.ru_utime + self_before.ru_stime)
        + (children_after.ru_utime + children_after.ru_stime)
        - (children_before.ru_utime + children_before.ru_stime)
    )
    rss_scale = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    max_rss_mb = max(self_after.ru_maxrss, children_after.ru_maxrss) / rss_scale
    audit = audit_released_run(spec, result)
    payload = {
        "status": "completed" if result.get("status") == "completed" else "failed",
        "config": config_record,
        "elapsed_s": elapsed,
        "resources": {
            "process_cpu_s": max(0.0, float(process_cpu_s)),
            "wall_s": max(0.0, float(elapsed)),
            "max_rss_mb": max(0.0, float(max_rss_mb)),
            "gpu_s": 0.0,
        },
        "released_result": result,
        "audit": audit,
        "source_decisions": audit["source_decisions"],
        "source_abstention": audit["source_abstention"],
    }
    atomic_write_json(spec.result_out, payload)
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True, choices=JSMB_TASKS)
    parser.add_argument("--agent-seed", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--algorithm", type=Path, required=True)
    parser.add_argument("--algorithm-sha256", required=True)
    parser.add_argument("--config-out", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--result-out", type=Path, required=True)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--gpu-device", type=int, choices=(1, 2, 3))
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    spec = DataMasterRunSpec(
        task_id=args.task_id,
        agent_seed=args.agent_seed,
        reference_dir=args.reference_dir,
        data_root=args.data_root,
        algorithm_path=args.algorithm,
        expected_algorithm_sha256=args.algorithm_sha256,
        config_out=args.config_out,
        run_dir=args.run_dir,
        result_out=args.result_out,
        profile_id=args.profile_id,
        gpu_device=args.gpu_device,
        catalog_discovery_enabled=True,
    )
    payload = execute(spec, prepare_only=args.prepare_only)
    return 0 if payload.get("status") in {"prepared", "completed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
