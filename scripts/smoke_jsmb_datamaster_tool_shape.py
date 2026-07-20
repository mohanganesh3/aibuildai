#!/usr/bin/env python3
"""Qualify the v2.1 DataMaster boundary through one real released tree.

The qualification runs the pinned Nomad seed-1 initial algorithm against only
``prepared/public`` data through ``src.jsmb_datamaster.execute``.  The released
DataTree must physically complete exactly one initial, two red, and two black
nodes.  Four score-blind Sarvam calls may select only typed enum plans; the
closed compiler owns all executable source.  The durable receipt contains only
bounded counters, booleans, enums, and SHA-256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

PROJECT_IMPORT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_IMPORT_ROOT))

from gateway.jsmb_datamaster_router import (
    CONTROL_ADAPTER_ID,
    PAID_REQUEST_TRANSFORM_ID,
    canonical_json,
)
from src.jsmb_budget_profiles import DATAMASTER_CONTROL_SMOKE_PROFILE_ID
from src.jsmb_datamaster import (
    BoundedLimits,
    DataMasterRunSpec,
    PINNED_DATAMASTER_COMMIT,
    execute as execute_released_datamaster,
    validate_reference,
)
from src.jsmb_datamaster_loader_compiler import (
    COMPILER_GRAMMAR_ID,
    PROPOSAL_SCHEMA_ID,
    LoaderCompilerError,
    verify_receipt as verify_compiler_receipt,
)
from src.jsmb_track_a_production import (
    DATAMASTER_CONTROL_SMOKE_ID,
    ManagedBudgetGateway,
    _scoped_environment,
)


SCHEMA_VERSION = 1
SMOKE_ID = DATAMASTER_CONTROL_SMOKE_ID
TASK_ID = "nomad2018-predict-transparent-conductors"
AGENT_SEED = 1
EXPECTED_STAGES = {"initial": 1, "red": 2, "black": 2}
EXPECTED_PAID_STAGES = {"red": 2, "black": 2}
EXPECTED_PAID_ATTEMPTS = 4
EXPECTED_PHYSICAL_NODES = 5
ALGORITHM_RELATIVE = Path(
    "initial_code/data_loader_format/nomad2018-predict-transparent-conductors/algo.py"
)
WRITER_RELATIVE = Path(
    "playground/search_dataset_tools/operate_submission/for_datanode.py"
)
COMPILER_RELATIVE = Path("src/jsmb_datamaster_loader_compiler.py")

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROTOCOL_ERROR_ENUM = re.compile(r"[a-z][a-z0-9_]{0,127}")
_SAFE_FINISH_REASONS = frozenset(
    {None, "tool_calls", "stop", "length", "content_filter", "other"}
)
_PAID_RESPONSE_SHAPE_FIELDS = (
    "http_status",
    "choice_count",
    "finish_reason",
    "tool_call_count",
    "content_present",
    "reasoning_content_present",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(canonical_json(dict(payload)) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _bounded_count(value: Any, *, maximum: int = 10**9) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= maximum else None


def _protocol_errors(router: Mapping[str, Any]) -> list[str]:
    errors = router.get("protocol_errors")
    if not isinstance(errors, list):
        return []
    return [
        value
        if isinstance(value, str) and _PROTOCOL_ERROR_ENUM.fullmatch(value)
        else "unclassified_protocol_error"
        for value in errors
    ]


def _paid_response_shapes(router: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return a fixed projection that cannot carry provider content or code."""

    records = router.get("paid_records")
    if not isinstance(records, list):
        return []
    shapes: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        raw = record.get("response_shape")
        if not isinstance(raw, Mapping):
            continue
        finish_reason = raw.get("finish_reason")
        if finish_reason not in _SAFE_FINISH_REASONS:
            finish_reason = "other"
        shape = {
            "http_status": _bounded_count(record.get("http_status"), maximum=599),
            "choice_count": _bounded_count(raw.get("choice_count")),
            "finish_reason": finish_reason,
            "tool_call_count": _bounded_count(raw.get("tool_call_count")),
            "content_present": raw.get("content_present") is True,
            "reasoning_content_present": raw.get("reasoning_content_present") is True,
            "prompt_tokens": _bounded_count(raw.get("prompt_tokens")),
            "completion_tokens": _bounded_count(raw.get("completion_tokens")),
            "total_tokens": _bounded_count(raw.get("total_tokens")),
        }
        assert tuple(shape) == _PAID_RESPONSE_SHAPE_FIELDS
        shapes.append(shape)
    return shapes


def _compiler_receipt_hashes(router: Mapping[str, Any]) -> list[str]:
    records = router.get("paid_records")
    if not isinstance(records, list):
        return []
    hashes: list[str] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        receipt = record.get("compiler_receipt")
        if not isinstance(receipt, Mapping):
            continue
        try:
            verify_compiler_receipt(receipt)
        except LoaderCompilerError:
            continue
        receipt_sha = receipt.get("receipt_sha256")
        if isinstance(receipt_sha, str) and _SHA256.fullmatch(receipt_sha):
            hashes.append(receipt_sha)
    return hashes


def _content_free_execution_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    audit = payload.get("audit")
    if not isinstance(audit, Mapping):
        audit = {}
    router = audit.get("protocol_router")
    if not isinstance(router, Mapping):
        router = {}
    stage_counts = audit.get("stage_counts")
    if not isinstance(stage_counts, Mapping):
        stage_counts = {}
    compiler_hashes = _compiler_receipt_hashes(router)
    return {
        "run_status": payload.get("status") if payload.get("status") in {"completed", "failed"} else "unknown",
        "released_path_executed": audit.get("released_path_executed") is True,
        "algorithm_preserved": audit.get("algorithm_preserved") is True,
        "search_contract_passed": audit.get("search_contract_passed") is True,
        "protocol_control_passed": audit.get("protocol_control_passed") is True,
        "depth_gate_passed": audit.get("depth_gate_passed") is True,
        "stage_counts": {
            stage: _bounded_count(stage_counts.get(stage), maximum=5)
            for stage in ("initial", "red", "black")
        },
        "physical_node_count": _bounded_count(
            audit.get("completed_node_count"), maximum=5
        ),
        "submission_count": _bounded_count(audit.get("submission_count"), maximum=100),
        "paid_proposal_count": _bounded_count(
            router.get("paid_proposal_count"), maximum=4
        ),
        "paid_stage_counts": {
            stage: _bounded_count(
                (router.get("paid_stage_counts") or {}).get(stage), maximum=2
            )
            if isinstance(router.get("paid_stage_counts"), Mapping)
            else None
            for stage in ("red", "black")
        },
        "valid_typed_proposal_count": _bounded_count(
            router.get("valid_typed_proposal_count"), maximum=4
        ),
        "generation_failure_abstention_count": _bounded_count(
            router.get("generation_failure_abstention_count"), maximum=4
        ),
        "compiler_receipt_count": len(compiler_hashes),
        "compiler_receipt_sha256": compiler_hashes,
        "protocol_errors": _protocol_errors(router),
        "paid_response_shapes": _paid_response_shapes(router),
        "provider_code_accepted": router.get("provider_code_accepted"),
        "task_rows_forwarded": router.get("task_rows_forwarded"),
        "outcome_fields_forwarded": router.get("outcome_fields_forwarded"),
        "request_or_response_content_persisted": router.get(
            "router_request_or_response_content_persisted"
        ),
        "private_labels_present": audit.get("private_labels_present"),
        "protocol_evidence_sha256": (
            router.get("evidence_sha256")
            if isinstance(router.get("evidence_sha256"), str)
            and _SHA256.fullmatch(router["evidence_sha256"])
            else None
        ),
        "audit_sha256": (
            audit.get("audit_sha256")
            if isinstance(audit.get("audit_sha256"), str)
            and _SHA256.fullmatch(audit["audit_sha256"])
            else None
        ),
    }


def _qualification_passed(summary: Mapping[str, Any]) -> bool:
    typed = summary.get("valid_typed_proposal_count")
    abstained = summary.get("generation_failure_abstention_count")
    return bool(
        summary.get("run_status") == "completed"
        and summary.get("released_path_executed") is True
        and summary.get("algorithm_preserved") is True
        and summary.get("search_contract_passed") is True
        and summary.get("protocol_control_passed") is True
        and summary.get("depth_gate_passed") is True
        and summary.get("stage_counts") == EXPECTED_STAGES
        and summary.get("physical_node_count") == EXPECTED_PHYSICAL_NODES
        and summary.get("submission_count") == EXPECTED_PHYSICAL_NODES
        and summary.get("paid_proposal_count") == EXPECTED_PAID_ATTEMPTS
        and summary.get("paid_stage_counts") == EXPECTED_PAID_STAGES
        and isinstance(typed, int)
        and not isinstance(typed, bool)
        and isinstance(abstained, int)
        and not isinstance(abstained, bool)
        and typed + abstained == EXPECTED_PAID_ATTEMPTS
        and summary.get("compiler_receipt_count") == EXPECTED_PAID_ATTEMPTS
        and len(summary.get("compiler_receipt_sha256") or [])
        == EXPECTED_PAID_ATTEMPTS
        and summary.get("protocol_errors") == []
        and len(summary.get("paid_response_shapes") or [])
        == EXPECTED_PAID_ATTEMPTS
        and summary.get("provider_code_accepted") is False
        and summary.get("task_rows_forwarded") is False
        and summary.get("outcome_fields_forwarded") is False
        and summary.get("request_or_response_content_persisted") is False
        and summary.get("private_labels_present") is False
        and isinstance(summary.get("protocol_evidence_sha256"), str)
        and isinstance(summary.get("audit_sha256"), str)
    )


def run_smoke(args: argparse.Namespace) -> dict[str, Any]:
    project_root = args.project_root.resolve(strict=True)
    reference_dir = args.reference_dir.resolve(strict=True)
    data_root = args.data_root.resolve(strict=True)
    budget_config = args.budget_config.resolve(strict=True)
    ledger_dir = args.ledger_dir.resolve()
    output_root = args.output_root.resolve()
    if args.task_id != TASK_ID or args.agent_seed != AGENT_SEED:
        raise RuntimeError("production-context smoke is locked to Nomad seed 1")
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError("production-context smoke output root is not empty")
    output_root.mkdir(parents=True, exist_ok=True)
    os.chmod(output_root, 0o700)

    public_root = data_root / TASK_ID / "prepared" / "public"
    private_root = data_root / TASK_ID / "prepared" / "private"
    if not public_root.is_dir() or private_root.exists():
        raise RuntimeError("Nomad prepared/public must exist and prepared/private is forbidden")
    reference = validate_reference(
        reference_dir, expected_commit=PINNED_DATAMASTER_COMMIT
    )
    algorithm_path = reference_dir / ALGORITHM_RELATIVE
    writer_source = reference_dir / WRITER_RELATIVE
    compiler_source = project_root / COMPILER_RELATIVE
    algorithm_sha256 = _sha256_file(algorithm_path)

    gateway = ManagedBudgetGateway(
        project_root=project_root,
        budget_config=budget_config,
        ledger_dir=ledger_dir,
        family="datamaster",
        task_id=TASK_ID,
        agent_seed=AGENT_SEED,
        port=args.port,
        profile_id_override=DATAMASTER_CONTROL_SMOKE_PROFILE_ID,
    )
    spec = DataMasterRunSpec(
        task_id=TASK_ID,
        agent_seed=AGENT_SEED,
        reference_dir=reference_dir,
        data_root=data_root,
        algorithm_path=algorithm_path,
        expected_algorithm_sha256=algorithm_sha256,
        config_out=output_root / "bounded.yaml",
        run_dir=output_root / "released_tree",
        result_out=output_root / "released_result.json",
        profile_id=DATAMASTER_CONTROL_SMOKE_PROFILE_ID,
        gpu_device=None,
        catalog_discovery_enabled=False,
        limits=BoundedLimits(max_steps=EXPECTED_PHYSICAL_NODES),
    )
    spec.validate()

    before: Mapping[str, Any] | None = None
    after: Mapping[str, Any] | None = None
    failure_class: str | None = None
    payload: Mapping[str, Any] = {}
    try:
        gateway.start()
        before = gateway.accounting_snapshot()
        with _scoped_environment(gateway.environment(), strip_kaggle=True):
            candidate = execute_released_datamaster(spec)
        if not isinstance(candidate, Mapping):
            raise RuntimeError("released DataMaster returned a non-object")
        payload = candidate
        after = gateway.accounting_snapshot()
    except Exception as exc:
        failure_class = type(exc).__name__[:200] or "smoke_failure"
        try:
            after = gateway.accounting_snapshot()
        except Exception:
            after = None
    finally:
        gateway.stop()

    summary = _content_free_execution_summary(payload)
    before_attempts = int(before["attempts_started"]) if before else -1
    after_attempts = int(after["attempts_started"]) if after else -1
    attempts_delta = (
        after_attempts - before_attempts
        if before_attempts >= 0 and after_attempts >= 0
        else None
    )
    passed = bool(
        failure_class is None
        and before is not None
        and after is not None
        and before.get("profile_id") == DATAMASTER_CONTROL_SMOKE_PROFILE_ID
        and after.get("profile_id") == DATAMASTER_CONTROL_SMOKE_PROFILE_ID
        and before_attempts == 0
        and attempts_delta == EXPECTED_PAID_ATTEMPTS
        and _qualification_passed(summary)
    )
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "smoke_id": SMOKE_ID,
        "status": "passed" if passed else "failed",
        "failure_class": failure_class,
        "task_id": TASK_ID,
        "agent_seed": AGENT_SEED,
        "profile_id": DATAMASTER_CONTROL_SMOKE_PROFILE_ID,
        "attempts_before": before_attempts,
        "attempts_after": after_attempts,
        "attempts_delta": attempts_delta,
        "committed_inr_before": before.get("committed_inr") if before else None,
        "committed_inr_after": after.get("committed_inr") if after else None,
        "control_adapter_id": CONTROL_ADAPTER_ID,
        "paid_request_transform_id": PAID_REQUEST_TRANSFORM_ID,
        "compiler_grammar_id": COMPILER_GRAMMAR_ID,
        "proposal_schema_id": PROPOSAL_SCHEMA_ID,
        "reference_commit": reference["commit"],
        "released_algorithm_sha256": algorithm_sha256,
        "writer_source_sha256": _sha256_file(writer_source),
        "compiler_source_sha256": _sha256_file(compiler_source),
        **summary,
        "public_task_data_present": True,
        "public_metric_read_by_wrapper": False,
        "private_labels_used": False,
        "provider_content_or_code_persisted_in_receipt": False,
    }
    unsigned = dict(receipt)
    receipt["receipt_sha256"] = _sha256_bytes(canonical_json(unsigned).encode())
    _atomic_json(output_root / "score_blind_smoke_receipt.json", receipt)
    return receipt


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--budget-config", type=Path, required=True)
    parser.add_argument("--ledger-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task-id", required=True, choices=(TASK_ID,))
    parser.add_argument("--agent-seed", type=int, required=True, choices=(AGENT_SEED,))
    parser.add_argument("--port", type=int, default=22108)
    return parser.parse_args()


def main() -> int:
    receipt = run_smoke(_parse_args())
    print(
        canonical_json(
            {
                "status": receipt["status"],
                "receipt_sha256": receipt["receipt_sha256"],
                "attempts_delta": receipt["attempts_delta"],
                "physical_node_count": receipt["physical_node_count"],
            }
        )
    )
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
