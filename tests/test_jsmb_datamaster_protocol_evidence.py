from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from gateway.jsmb_datamaster_router import (
    CONTROL_ADAPTER_ID,
    PAID_REQUEST_TRANSFORM_ID,
)
from src.jsmb_datamaster import (
    DataMasterRunSpec,
    _verify_protocol_evidence,
    canonical_json,
)
from src.jsmb_datamaster_loader_compiler import (
    COMPILER_GRAMMAR_ID,
    PROPOSAL_SCHEMA_ID,
    ProposalContext,
    compile_loader,
    compile_provider_failure_abstention,
    variant_catalog,
)


TASK = "spooky-author-identification"


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _reseal(payload: dict) -> None:
    payload.pop("evidence_sha256", None)
    payload["evidence_sha256"] = _sha(canonical_json(payload))


def _fixture(tmp_path: Path) -> tuple[DataMasterRunSpec, list[dict], dict]:
    reference = tmp_path / "DataMaster"
    base_path = (
        reference
        / "playground/search_dataset_tools/operate_submission/base_dataloader.py"
    )
    loader_path = (
        reference / "initial_code/data_loader_format" / TASK / "data_loader.py"
    )
    base_path.parent.mkdir(parents=True)
    loader_path.parent.mkdir(parents=True)
    base_source = "class BaseDataLoader:\n    pass\n"
    loader_source = (
        "class MyDataLoader(BaseDataLoader):\n"
        "    def setup(self):\n"
        "        self.train_data = {}\n"
        "        self.test_data = {}\n"
    )
    base_path.write_text(base_source, encoding="utf-8")
    loader_path.write_text(loader_source, encoding="utf-8")

    algorithm = tmp_path / "algorithm.py"
    algorithm_source = "def main():\n    return None\n"
    algorithm.write_text(algorithm_source, encoding="utf-8")
    data_root = tmp_path / "data"
    (data_root / TASK / "prepared/public").mkdir(parents=True)
    run_dir = tmp_path / "run"
    workspace = run_dir / "workspace"
    workspace.mkdir(parents=True)
    spec = DataMasterRunSpec(
        task_id=TASK,
        agent_seed=1,
        reference_dir=reference,
        data_root=data_root,
        algorithm_path=algorithm,
        expected_algorithm_sha256=_sha(algorithm_source),
        config_out=tmp_path / "bounded.yaml",
        run_dir=run_dir,
        result_out=tmp_path / "result.json",
        profile_id="jsmb-datamaster-fixture",
    )

    snapshots: list[dict] = [
        {"id": "initial0", "stage": "initial", "snapshot_event": "completed"}
    ]
    (workspace / "code_initial0_template.py").write_text(
        algorithm_source, encoding="utf-8"
    )
    (workspace / "code_initial0_dataloader.py").write_text(
        loader_source, encoding="utf-8"
    )
    paid_records: list[dict] = []
    frames = (("red", 0), ("red", 1), ("black", 0), ("black", 1))
    for ordinal, (stage, slot) in enumerate(frames, start=1):
        context = ProposalContext(
            task_id=TASK, stage=stage, slot=slot, agent_seed=spec.agent_seed
        )
        if ordinal == 1:
            compiled = compile_provider_failure_abstention(
                reference_dir=reference,
                context=context,
                provider_failure_code="wrong_shape",
                algorithm_source=algorithm_source,
                expected_base_loader_sha256=_sha(loader_source),
            )
            typed = False
            failure = True
            failure_code = "wrong_shape"
            status = 200
        else:
            variant = variant_catalog(context)[0]
            compiled = compile_loader(
                reference_dir=reference,
                context=context,
                payload={
                    "proposal": {
                        "variant_id": variant.variant_id,
                        "expected_gain_band": "small",
                        "expected_cost_band": "low",
                        "risk_code": "none",
                    }
                },
                algorithm_source=algorithm_source,
                expected_base_loader_sha256=_sha(loader_source),
            )
            typed = True
            failure = False
            failure_code = None
            status = 200
        node_id = f"node{ordinal}"
        (workspace / f"code_{node_id}_dataloader.py").write_text(
            compiled.source, encoding="utf-8"
        )
        snapshots.append(
            {"id": node_id, "stage": stage, "snapshot_event": "completed"}
        )
        paid_records.append(
            {
                "ordinal": ordinal,
                "stage": stage,
                "slot": slot,
                "node_id_sha256": _sha(node_id),
                "workspace_sha256": _sha(str(workspace)),
                "request_sha256": _sha(f"request-{ordinal}"),
                "http_status": status,
                "response_sha256": _sha(f"response-{ordinal}"),
                "response_shape": {
                    "choice_count": 1,
                    "finish_reason": "tool_calls",
                    "tool_call_count": 1,
                    "content_present": False,
                    "reasoning_content_present": False,
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                },
                "request_transform_identity": PAID_REQUEST_TRANSFORM_ID,
                "normalized_response_sha256": _sha(f"normalized-{ordinal}"),
                "compiler_receipt": dict(compiled.receipt),
                "compiler_grammar_id": COMPILER_GRAMMAR_ID,
                "proposal_schema_id": PROPOSAL_SCHEMA_ID,
                "typed_plan_valid": typed,
                "generation_failure_abstention": failure,
                "provider_failure_code": failure_code,
                "planner_status": compiled.receipt["planner_status"],
                "variant_id": compiled.receipt["variant_id"],
                "compiled_loader_sha256": compiled.receipt[
                    "compiled_loader_sha256"
                ],
                "assembly_sha256": compiled.receipt["assembly_sha256"],
                "mixed_content_removed": False,
                "authoritative_binding_injected": True,
                "task_rows_forwarded": False,
                "outcome_fields_forwarded": False,
                "provider_code_accepted": False,
                "write_authenticated": True,
                "artifact_sha256_verified": True,
            }
        )

    initial_write_record = {
        "node_id_sha256": _sha("initial0"),
        "workspace_sha256": _sha(str(workspace.resolve())),
        "template_sha256": spec.expected_algorithm_sha256,
        "loader_sha256": _sha(loader_source),
        "expected_tool_result_count": 2,
        "write_authenticated": True,
        "artifact_sha256_verified": True,
    }
    initial_write_record["initial_write_record_sha256"] = _sha(
        canonical_json(initial_write_record)
    )
    evidence = {
        "schema_version": 2,
        "role": CONTROL_ADAPTER_ID,
        "identity_label": (
            "DataMaster-compatible outcome-blind typed-plan compiler adapter; "
            "test fixture"
        ),
        "paid_request_transform_identity": PAID_REQUEST_TRANSFORM_ID,
        "compiler_grammar_id": COMPILER_GRAMMAR_ID,
        "proposal_schema_id": PROPOSAL_SCHEMA_ID,
        "task_id": TASK,
        "agent_seed": spec.agent_seed,
        "algorithm_sha256": spec.expected_algorithm_sha256,
        "released_loader_sha256": _sha(loader_source),
        "workspace_root_sha256": _sha(str(run_dir.resolve())),
        "initial_write_record": initial_write_record,
        "inbound_request_count": 15,
        "inbound_request_sha256": [
            _sha(f"inbound-{index}") for index in range(15)
        ],
        "deterministic_counts": {"initial": 1, "finish": 5, "metric": 5},
        "paid_proposal_count": 4,
        "paid_stage_counts": {"red": 2, "black": 2},
        "paid_request_sha256": [record["request_sha256"] for record in paid_records],
        "paid_records": paid_records,
        "valid_typed_proposal_count": 3,
        "generation_failure_abstention_count": 1,
        "provider_code_accepted": False,
        "task_rows_forwarded": False,
        "outcome_fields_forwarded": False,
        "unique_node_count": 5,
        "finished_node_count": 5,
        "pending_finish_count": 0,
        "protocol_errors": [],
        "router_request_or_response_content_persisted": False,
    }
    _reseal(evidence)
    return spec, snapshots, evidence


def test_strict_protocol_evidence_binds_every_compiled_loader(tmp_path: Path):
    spec, snapshots, evidence = _fixture(tmp_path)
    result = _verify_protocol_evidence(spec, evidence, snapshots)
    assert result["passed"] is True
    assert result["verified_paid_record_count"] == 4
    assert len(result["verified_compiled_loader_sha256"]) == 4
    assert result["cross_stage_order_claimed"] is False


def test_cross_stage_order_is_not_claimed_or_required(tmp_path: Path):
    spec, snapshots, evidence = _fixture(tmp_path)
    records = evidence["paid_records"]
    evidence["paid_records"] = [records[0], records[2], records[1], records[3]]
    for ordinal, record in enumerate(evidence["paid_records"], start=1):
        record["ordinal"] = ordinal
    evidence["paid_request_sha256"] = [
        record["request_sha256"] for record in evidence["paid_records"]
    ]
    _reseal(evidence)
    assert _verify_protocol_evidence(spec, evidence, snapshots)["passed"] is True


@pytest.mark.parametrize(
    "mutation",
    (
        "aggregate_only",
        "evidence_hash",
        "extra_record_field",
        "within_stage_slot_order",
        "receipt_context",
        "provider_failure_mismatch",
        "physical_loader_tamper",
    ),
)
def test_strict_protocol_evidence_rejects_unbound_claims(
    tmp_path: Path, mutation: str
):
    spec, snapshots, evidence = _fixture(tmp_path)
    if mutation == "aggregate_only":
        evidence.pop("paid_records")
        _reseal(evidence)
    elif mutation == "evidence_hash":
        evidence["finished_node_count"] = 4
    elif mutation == "extra_record_field":
        evidence["paid_records"][0]["provider_payload"] = "forbidden"
        _reseal(evidence)
    elif mutation == "within_stage_slot_order":
        evidence["paid_records"][0]["slot"] = 1
        _reseal(evidence)
    elif mutation == "receipt_context":
        receipt = evidence["paid_records"][0]["compiler_receipt"]
        receipt["context"]["slot"] = 1
        receipt.pop("receipt_sha256")
        receipt["receipt_sha256"] = _sha(canonical_json(receipt))
        _reseal(evidence)
    elif mutation == "provider_failure_mismatch":
        evidence["paid_records"][0]["provider_failure_code"] = "not_json"
        _reseal(evidence)
    elif mutation == "physical_loader_tamper":
        loader = spec.run_dir / "workspace/code_node2_dataloader.py"
        loader.write_text(loader.read_text(encoding="utf-8") + "# tamper\n")
    else:  # pragma: no cover - parametrization is closed above
        raise AssertionError(mutation)
    assert _verify_protocol_evidence(spec, evidence, snapshots)["passed"] is False
