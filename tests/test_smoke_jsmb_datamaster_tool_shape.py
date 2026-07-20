from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "smoke_jsmb_datamaster_tool_shape.py"
)
SPEC = importlib.util.spec_from_file_location("jsmb_tool_shape_smoke", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


def _sha(value) -> str:
    return hashlib.sha256(smoke.canonical_json(value).encode()).hexdigest()


def _compiler_receipt(index: int) -> dict:
    receipt = {
        "schema_version": 1,
        "compiler_grammar_id": smoke.COMPILER_GRAMMAR_ID,
        "proposal_schema_id": smoke.PROPOSAL_SCHEMA_ID,
        "variant_id": f"fixture.variant.{index}",
        "provider_code_accepted": False,
    }
    receipt["receipt_sha256"] = _sha(receipt)
    return receipt


def _qualified_payload(*, provider_code_accepted: bool = False) -> dict:
    stages = ("red", "red", "black", "black")
    records = []
    for index, stage in enumerate(stages):
        records.append(
            {
                "ordinal": index + 1,
                "stage": stage,
                "http_status": 200,
                "response_shape": {
                    "choice_count": 1,
                    "finish_reason": "stop",
                    "tool_call_count": 1,
                    "content_present": True,
                    "reasoning_content_present": True,
                    "prompt_tokens": 425,
                    "completion_tokens": 34,
                    "total_tokens": 459,
                    "provider_text": "Harmless provider text beside a tool call.",
                },
                "compiler_receipt": _compiler_receipt(index),
            }
        )
    router = {
        "role": smoke.CONTROL_ADAPTER_ID,
        "paid_request_transform_identity": smoke.PAID_REQUEST_TRANSFORM_ID,
        "compiler_grammar_id": smoke.COMPILER_GRAMMAR_ID,
        "proposal_schema_id": smoke.PROPOSAL_SCHEMA_ID,
        "paid_proposal_count": 4,
        "paid_stage_counts": {"red": 2, "black": 2},
        "valid_typed_proposal_count": 3,
        "generation_failure_abstention_count": 1,
        "protocol_errors": [],
        "paid_records": records,
        "provider_code_accepted": provider_code_accepted,
        "task_rows_forwarded": False,
        "outcome_fields_forwarded": False,
        "router_request_or_response_content_persisted": False,
        "evidence_sha256": "8" * 64,
    }
    return {
        "status": "completed",
        "audit": {
            "released_path_executed": True,
            "algorithm_preserved": True,
            "search_contract_passed": True,
            "protocol_control_passed": True,
            "depth_gate_passed": True,
            "stage_counts": {"initial": 1, "red": 2, "black": 2},
            "completed_node_count": 5,
            "submission_count": 5,
            "protocol_router": router,
            "private_labels_present": False,
            "audit_sha256": "9" * 64,
            "selected_public_metric": 0.123,
        },
    }


class _FakeGateway:
    active = None

    def __init__(self, **kwargs):
        self.profile_id = kwargs["profile_id_override"]
        assert self.profile_id == smoke.DATAMASTER_CONTROL_SMOKE_PROFILE_ID
        self.attempts = 0
        _FakeGateway.active = self

    def start(self):
        return None

    def stop(self):
        return None

    def environment(self):
        return {
            "LLM_BASE_URL": "http://127.0.0.1:22108/v1",
            "LLM_API_KEY": "local-test-key",
            "LLM_MODEL": "sarvam-105b",
            "LLM_BUDGET_PROFILE_ID": self.profile_id,
        }

    def accounting_snapshot(self):
        return {
            "profile_id": self.profile_id,
            "attempts_started": self.attempts,
            "max_attempts": 4,
            "committed_inr": f"{self.attempts * 0.192:.9f}",
            "max_inr": "4.000000000",
            "request_sha256": ["a" * 64] * self.attempts,
            "request_or_response_content_persisted": False,
        }


def _args(tmp_path: Path) -> argparse.Namespace:
    project = tmp_path / "project"
    reference = tmp_path / "reference"
    data = tmp_path / "data"
    budget = tmp_path / "budget.json"
    ledger = tmp_path / "ledger"
    algorithm = reference / smoke.ALGORITHM_RELATIVE
    writer = reference / smoke.WRITER_RELATIVE
    compiler = project / smoke.COMPILER_RELATIVE
    for path, content in (
        (algorithm, "def main():\n    return None\n"),
        (writer, "def write_code():\n    pass\n"),
        (compiler, "# compiler fixture\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    public = data / smoke.TASK_ID / "prepared" / "public"
    public.mkdir(parents=True)
    (public / "sample_submission.csv").write_text("id,target\n", encoding="utf-8")
    budget.write_text("{}\n", encoding="utf-8")
    return argparse.Namespace(
        project_root=project,
        reference_dir=reference,
        data_root=data,
        budget_config=budget,
        ledger_dir=ledger,
        output_root=tmp_path / "output",
        task_id=smoke.TASK_ID,
        agent_seed=smoke.AGENT_SEED,
        port=22108,
    )


def _install_fakes(monkeypatch, payload: dict) -> None:
    monkeypatch.setattr(smoke, "ManagedBudgetGateway", _FakeGateway)
    monkeypatch.setattr(
        smoke,
        "validate_reference",
        lambda *_args, **_kwargs: {"commit": smoke.PINNED_DATAMASTER_COMMIT},
    )

    def execute(spec):
        assert spec.task_id == smoke.TASK_ID
        assert spec.agent_seed == smoke.AGENT_SEED
        assert spec.algorithm_path == spec.reference_dir / smoke.ALGORITHM_RELATIVE
        assert spec.limits.max_steps == 5
        assert spec.catalog_discovery_enabled is False
        assert os.environ["LLM_BUDGET_PROFILE_ID"] == (
            smoke.DATAMASTER_CONTROL_SMOKE_PROFILE_ID
        )
        assert "SARVAM_API_KEY" not in os.environ
        assert not any(key.startswith("KAGGLE") for key in os.environ)
        assert _FakeGateway.active is not None
        _FakeGateway.active.attempts += 4
        return payload

    monkeypatch.setattr(smoke, "execute_released_datamaster", execute)


def test_production_context_smoke_runs_real_execution_contract(
    tmp_path, monkeypatch
):
    args = _args(tmp_path)
    _install_fakes(monkeypatch, _qualified_payload())
    monkeypatch.setenv("SARVAM_API_KEY", "upstream-secret-must-be-scrubbed")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "private-token-must-be-scrubbed")

    receipt = smoke.run_smoke(args)

    assert receipt["status"] == "passed"
    assert receipt["smoke_id"] == smoke.DATAMASTER_CONTROL_SMOKE_ID
    assert receipt["attempts_delta"] == 4
    assert receipt["stage_counts"] == {"initial": 1, "red": 2, "black": 2}
    assert receipt["physical_node_count"] == 5
    assert receipt["submission_count"] == 5
    assert receipt["compiler_receipt_count"] == 4
    assert len(receipt["compiler_receipt_sha256"]) == 4
    assert receipt["provider_code_accepted"] is False
    assert receipt["task_rows_forwarded"] is False
    assert receipt["outcome_fields_forwarded"] is False
    assert receipt["private_labels_present"] is False
    assert receipt["public_task_data_present"] is True
    assert len(receipt["paid_response_shapes"]) == 4
    assert all(shape["http_status"] == 200 for shape in receipt["paid_response_shapes"])
    assert os.environ["SARVAM_API_KEY"] == "upstream-secret-must-be-scrubbed"
    assert os.environ["KAGGLE_API_TOKEN"] == "private-token-must-be-scrubbed"

    encoded = (args.output_root / "score_blind_smoke_receipt.json").read_text(
        encoding="utf-8"
    )
    assert "Harmless provider text" not in encoded
    assert "selected_public_metric" not in encoded
    assert "class MyDataLoader" not in encoded
    assert "local-test-key" not in encoded
    assert "upstream-secret" not in encoded


def test_production_context_smoke_fails_gate_when_provider_gets_code_authority(
    tmp_path, monkeypatch
):
    args = _args(tmp_path)
    _install_fakes(monkeypatch, _qualified_payload(provider_code_accepted=True))

    receipt = smoke.run_smoke(args)

    assert receipt["status"] == "failed"
    assert receipt["attempts_delta"] == 4
    assert receipt["provider_code_accepted"] is True
    assert receipt["failure_class"] is None


def test_content_free_diagnostics_drop_unbounded_values():
    router = {
        "protocol_errors": [
            "paid_response_truncated",
            "provider leaked: class MyDataLoader",
        ],
        "paid_records": [
            {
                "http_status": 200,
                "response_shape": {
                    "choice_count": 1,
                    "finish_reason": "provider leaked finish text",
                    "tool_call_count": 1,
                    "content_present": "provider text",
                    "reasoning_content_present": True,
                    "prompt_tokens": 425,
                    "completion_tokens": -1,
                    "total_tokens": 10**10,
                    "provider_text": "class MyDataLoader: secret",
                },
            }
        ],
    }

    assert smoke._protocol_errors(router) == [
        "paid_response_truncated",
        "unclassified_protocol_error",
    ]
    shapes = smoke._paid_response_shapes(router)
    assert shapes == [
        {
            "http_status": 200,
            "choice_count": 1,
            "finish_reason": "other",
            "tool_call_count": 1,
            "content_present": False,
            "reasoning_content_present": True,
            "prompt_tokens": 425,
            "completion_tokens": None,
            "total_tokens": None,
        }
    ]
    assert "MyDataLoader" not in json.dumps(shapes)
    assert "provider leaked finish text" not in json.dumps(shapes)
