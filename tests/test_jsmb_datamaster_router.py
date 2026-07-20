from __future__ import annotations

import json
from pathlib import Path

import pytest

from gateway.jsmb_datamaster_router import (
    CONTROL_ADAPTER_ID,
    PAID_REQUEST_TRANSFORM_ID,
    PROVIDER_PLAN_TOOL,
    ProtocolRouterError,
    ProtocolRouterState,
)
from src.jsmb_datamaster_loader_compiler import (
    COMPILER_GRAMMAR_ID,
    PROPOSAL_SCHEMA_ID,
    sha256_json,
)


INITIAL_WRITE = "operate_submission_for_initial_write_code"
DATA_WRITE = "operate_submission_write_code"
TASK_ID = "nomad2018-predict-transparent-conductors"
REFERENCE = Path(__file__).resolve().parents[1] / "references" / "DataMaster"
LOADER = REFERENCE / "initial_code" / "data_loader_format" / TASK_ID / "data_loader.py"


def _tools(*names: str) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": "released tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in names
    ]


def _state(
    *,
    loader_source: str | None = None,
    task_id: str = TASK_ID,
    workspace_root: str = "/tmp/jsmb-work",
) -> ProtocolRouterState:
    Path(workspace_root).mkdir(parents=True, exist_ok=True)
    task_loader = (
        REFERENCE / "initial_code" / "data_loader_format" / task_id / "data_loader.py"
    )
    return ProtocolRouterState(
        algorithm_source="def main():\n    return None\n",
        loader_source=loader_source or task_loader.read_text(encoding="utf-8"),
        task_id=task_id,
        agent_seed=0,
        reference_dir=str(REFERENCE),
        workspace_root=workspace_root,
    )


def _node_request(
    stage: str,
    node: str,
    *,
    secret: str = "",
    workspace: str = "/tmp/jsmb-work",
) -> dict:
    system = {
        "initial": "You are an agent.",
        "red": "This is a **Red node** operation - external data sourcing and integration.",
        "black": "# Black Node: Skilled Data Cleaner",
    }[stage]
    marker = "\n# Initial Node: First Valid Submission Builder" if stage == "initial" else ""
    return {
        "model": "untrusted-model-name",
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"Your workspace: {workspace}\nYour node_id: {node}{marker}\n"
                    f"execution_output metric_value=0.123 parent_code={secret} task_row={secret}"
                ),
            },
        ],
        "tools": _tools(
            INITIAL_WRITE if stage == "initial" else DATA_WRITE,
            "search_web",
            "finish",
        ),
        "max_tokens": 4096,
    }


def _followup(first: dict, completion: dict) -> dict:
    body = json.loads(json.dumps(first))
    assistant = completion["choices"][0]["message"]
    body["messages"].append(assistant)
    for call in assistant["tool_calls"]:
        arguments = json.loads(call["function"]["arguments"])
        suffix = (
            "_template.py"
            if arguments.get("file_type") == "template"
            else "_dataloader.py"
        )
        artifact = Path(arguments["workspace"]) / f"code_{arguments['node_id']}{suffix}"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(arguments["code"], encoding="utf-8")
        body["messages"].append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "name": call["function"]["name"],
                "content": "tool completed",
            }
        )
    return body


def _typed_paid_response(request_payload: bytes, *, content: str | None = None) -> tuple[int, bytes, str]:
    request = json.loads(request_payload)
    function = request["tools"][0]["function"]
    proposal = function["parameters"]["properties"]["proposal"]["properties"]
    arguments = {
        "proposal": {
            "variant_id": proposal["variant_id"]["enum"][0],
            "expected_gain_band": "small",
            "expected_cost_band": "low",
            "risk_code": "none",
        }
    }
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": "provider-call",
                            "type": "function",
                            "function": {
                                "name": function["name"],
                                "arguments": json.dumps(arguments, sort_keys=True),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
    }
    return 200, json.dumps(response, separators=(",", ":")).encode(), "application/json"


def _metric_request(index: int) -> dict:
    return {
        "model": "sarvam-105b",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Output only pure JSON with metric, lower_is_better, is_bug, "
                    "has_submission and summary. Execution output: "
                    f'JSMB_PUBLIC_VALIDATION={{"metric_value":{0.1 + index / 100},'
                    '"metric_direction":"minimize","private_score_accessed":false}} '
                    "submission/submission.csv"
                ),
            }
        ],
    }


def test_exact_released_five_node_shape_routes_four_outcome_blind_typed_calls() -> None:
    state = _state()
    forwarded: list[dict] = []
    secret = "PRIVATE_ROW_AND_PUBLIC_METRIC_MARKER"

    def forward(payload: bytes):
        forwarded.append(json.loads(payload))
        return _typed_paid_response(payload)

    nodes = (
        ("initial", "nodeinit0"),
        ("red", "nodered01"),
        ("red", "nodered02"),
        ("black", "nodeblack1"),
        ("black", "nodeblack2"),
    )
    for index, (stage, node) in enumerate(nodes):
        request = _node_request(stage, node, secret=secret)
        status, raw, _ = state.handle(request, forward=forward)
        assert status == 200
        completion = json.loads(raw)
        calls = completion["choices"][0]["message"]["tool_calls"]
        if stage == "initial":
            assert len(calls) == 2
            assert len(forwarded) == 0
        else:
            bound = json.loads(calls[0]["function"]["arguments"])
            assert set(bound) == {"code", "node_id", "workspace", "override"}
            assert bound["node_id"] == node
            assert bound["workspace"] == str(Path("/tmp/jsmb-work").resolve())
            assert bound["override"] is True
            compile(bound["code"], "<compiled-loader>", "exec")
            paid = forwarded[-1]
            assert paid["model"] == "sarvam-105b"
            assert [tool["function"]["name"] for tool in paid["tools"]] == [
                PROVIDER_PLAN_TOOL
            ]
            assert set(paid["tools"][0]["function"]["parameters"]["properties"]) == {"proposal"}
            serialized = json.dumps(paid)
            assert secret not in serialized
            assert node not in serialized
            assert "/tmp/jsmb-work" not in serialized
            assert "metric_value" not in serialized
            assert "parent_code" not in serialized
            assert '"code"' not in serialized
        status, finish_raw, _ = state.handle(_followup(request, completion), forward=forward)
        assert status == 200
        assert json.loads(finish_raw)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "finish"
        metric_status, metric_raw, _ = state.handle(_metric_request(index), forward=forward)
        assert metric_status == 200
        assert json.loads(json.loads(metric_raw)["choices"][0]["message"]["content"])["is_bug"] is False

    evidence = state.evidence()
    assert evidence["role"] == CONTROL_ADAPTER_ID
    assert evidence["paid_request_transform_identity"] == PAID_REQUEST_TRANSFORM_ID
    assert evidence["compiler_grammar_id"] == COMPILER_GRAMMAR_ID
    assert evidence["proposal_schema_id"] == PROPOSAL_SCHEMA_ID
    assert evidence["paid_proposal_count"] == 4
    assert evidence["paid_stage_counts"] == {"red": 2, "black": 2}
    assert evidence["valid_typed_proposal_count"] == 4
    assert evidence["generation_failure_abstention_count"] == 0
    assert evidence["task_rows_forwarded"] is False
    assert evidence["outcome_fields_forwarded"] is False
    assert evidence["provider_code_accepted"] is False
    assert evidence["router_request_or_response_content_persisted"] is False
    assert evidence["protocol_errors"] == []
    assert evidence["deterministic_counts"] == {"initial": 1, "finish": 5, "metric": 5}
    assert evidence["finished_node_count"] == 5


@pytest.mark.parametrize("source_count", [0, 1])
def test_provider_gets_only_bounded_approved_source_availability_not_paths_or_content(
    tmp_path: Path, source_count: int
) -> None:
    workspace = tmp_path / "workspace"
    memory = workspace / "memory_tree"
    memory.mkdir(parents=True)
    source = tmp_path / "APPROVED_PATH_MUST_NOT_LEAVE.csv"
    source.write_text("UNIQUE_SOURCE_CONTENT_MUST_NOT_LEAVE,EAP\n", encoding="utf-8")
    data_link = {}
    if source_count:
        description = {
            "approval_sha256": "a" * 64,
            "candidate_id": "source_" + "b" * 64,
            "content_sha256": "c" * 64,
            "license": "cc-by-4.0",
            "materialized_path_sha256": sha256_json(
                {"absolute_materialization_path": str(source.resolve())}
            ),
            "overlap_audit_passed": True,
            "producer_identity": "datamaster_compatible_catalog_seed",
            "seed_sha256": "d" * 64,
            "task_id": "spooky-author-identification",
        }
        data_link[source.name] = {
            "dataset_id": 1,
            "path": str(source.resolve()),
            "init_description": json.dumps(
                description, sort_keys=True, separators=(",", ":")
            ),
            "comment": [],
        }
    (memory / "data_link.json").write_text(
        json.dumps(data_link, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    state = _state(
        task_id="spooky-author-identification",
        workspace_root=str(workspace.resolve()),
    )
    forwarded: list[dict] = []

    def forward(payload: bytes):
        forwarded.append(json.loads(payload))
        return _typed_paid_response(payload)

    status, _raw, _ = state.handle(
        _node_request(
            "red",
            "noderedsource2",
            workspace=str(workspace.resolve()),
            secret="PRIVATE_SENTINEL_MUST_NOT_LEAVE",
        ),
        forward=forward,
    )
    assert status == 200
    assert len(forwarded) == 1
    serialized = json.dumps(forwarded[0], sort_keys=True)
    metadata_text = forwarded[0]["messages"][1]["content"]
    assert f'"approved_source_available":{str(bool(source_count)).lower()}' in metadata_text
    assert f'"approved_source_count":{source_count}' in metadata_text
    assert str(source.resolve()) not in serialized
    assert source.name not in serialized
    assert "UNIQUE_SOURCE_CONTENT_MUST_NOT_LEAVE" not in serialized
    assert "PRIVATE_SENTINEL_MUST_NOT_LEAVE" not in serialized


def test_mixed_provider_content_is_removed_but_typed_plan_is_compiled() -> None:
    state = _state()
    status, raw, _ = state.handle(
        _node_request("black", "nodeblack3"),
        forward=lambda payload: _typed_paid_response(payload, content="untrusted prose"),
    )
    assert status == 200
    message = json.loads(raw)["choices"][0]["message"]
    assert message["content"] is None
    record = state.evidence()["paid_records"][0]
    assert record["mixed_content_removed"] is True
    assert record["typed_plan_valid"] is True


@pytest.mark.parametrize(
    ("failure_code", "response"),
    [
        ("truncated", {"choices": [{"message": {}, "finish_reason": "length"}]}),
        ("wrong_shape", {"choices": []}),
        (
            "wrong_tool",
            {
                "choices": [{
                    "message": {"tool_calls": [{"function": {"name": "search_web", "arguments": "{}"}}]},
                    "finish_reason": "tool_calls",
                }]
            },
        ),
        (
            "invalid_arguments",
            {
                "choices": [{
                    "message": {"tool_calls": [{"function": {"name": PROVIDER_PLAN_TOOL, "arguments": "not-json"}}]},
                    "finish_reason": "tool_calls",
                }]
            },
        ),
        (
            "schema_invalid",
            {
                "choices": [{
                    "message": {"tool_calls": [{"function": {"name": PROVIDER_PLAN_TOOL, "arguments": json.dumps({"code": "provider python"})}}]},
                    "finish_reason": "tool_calls",
                }]
            },
        ),
    ],
)
def test_provider_format_failures_become_one_audited_no_retry_abstention(
    failure_code: str, response: dict
) -> None:
    state = _state()
    calls = 0

    def forward(_payload: bytes):
        nonlocal calls
        calls += 1
        return 200, json.dumps(response).encode(), "application/json"

    status, raw, _ = state.handle(_node_request("black", "nodefailure1"), forward=forward)
    assert status == 200
    assert calls == 1
    arguments = json.loads(
        json.loads(raw)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    )
    assert arguments["code"] == LOADER.read_text(encoding="utf-8")
    evidence = state.evidence()
    assert evidence["protocol_errors"] == []
    assert evidence["valid_typed_proposal_count"] == 0
    assert evidence["generation_failure_abstention_count"] == 1
    assert evidence["paid_records"][0]["provider_failure_code"] == failure_code
    assert evidence["paid_records"][0]["planner_status"] == "generation_failure_abstention"


def test_duplicate_node_retry_and_third_same_stage_fail_before_another_paid_call() -> None:
    state = _state()
    request = _node_request("black", "nodeblack4")
    state.handle(request, forward=_typed_paid_response)
    with pytest.raises(ProtocolRouterError, match="duplicate_or_retried_node_proposal"):
        state.handle(request, forward=_typed_paid_response)
    state.handle(_node_request("black", "nodeblack5"), forward=_typed_paid_response)
    with pytest.raises(ProtocolRouterError, match="paid_stage_slot_exhausted"):
        state.handle(_node_request("black", "nodeblack6"), forward=_typed_paid_response)
    assert state.evidence()["paid_proposal_count"] == 2


def test_metric_parser_never_forwards() -> None:
    state = _state()

    def forbidden(_payload: bytes):
        raise AssertionError("metric parser must not call provider")

    status, raw, _ = state.handle(_metric_request(0), forward=forbidden)
    assert status == 200
    assert json.loads(json.loads(raw)["choices"][0]["message"]["content"])["metric"] == 0.1


def test_ambiguous_stage_fails_before_paid_call() -> None:
    state = _state()
    request = _node_request("red", "nodeambiguous")
    request["messages"][0]["content"] += "\n# Black node: skilled data cleaner"
    with pytest.raises(ProtocolRouterError, match="ambiguous_node_stage"):
        state.handle(request, forward=_typed_paid_response)
    assert state.evidence()["paid_proposal_count"] == 0


def test_pinned_loader_hash_drift_is_an_internal_fail_closed_error() -> None:
    state = _state(loader_source=LOADER.read_text(encoding="utf-8") + "\n# drift\n")
    with pytest.raises(ProtocolRouterError, match="typed_loader_compiler_internal_error"):
        state.handle(_node_request("black", "nodehashdrift"), forward=_typed_paid_response)
    assert state.evidence()["paid_proposal_count"] == 1


def test_initial_write_uses_only_locally_bound_frozen_sources() -> None:
    state = _state()
    status, raw, _ = state.handle(
        _node_request("initial", "nodeinitial9"),
        forward=lambda _payload: (_ for _ in ()).throw(AssertionError("no paid call")),
    )
    assert status == 200
    calls = json.loads(raw)["choices"][0]["message"]["tool_calls"]
    arguments = [json.loads(call["function"]["arguments"]) for call in calls]
    assert [item["file_type"] for item in arguments] == ["template", "dataloader"]
    assert arguments[1]["code"] == LOADER.read_text(encoding="utf-8")
    assert all(item["node_id"] == "nodeinitial9" for item in arguments)


@pytest.mark.parametrize(
    ("failure_code", "forward"),
    [
        (
            "transport_error",
            lambda _payload: (_ for _ in ()).throw(
                ProtocolRouterError("paid_transport_error")
            ),
        ),
        ("http_error", lambda _payload: (503, b"upstream unavailable", "text/plain")),
        ("not_json", lambda _payload: (200, b"not-json", "text/plain")),
    ],
)
def test_provider_transport_http_and_json_failures_are_single_abstentions(
    failure_code: str, forward
) -> None:
    state = _state()
    status, raw, content_type = state.handle(
        _node_request("red", "nodeproviderfailure"), forward=forward
    )
    assert status == 200
    assert content_type == "application/json"
    arguments = json.loads(
        json.loads(raw)["choices"][0]["message"]["tool_calls"][0]["function"][
            "arguments"
        ]
    )
    assert arguments["code"] == LOADER.read_text(encoding="utf-8")
    record = state.evidence()["paid_records"][0]
    assert record["provider_failure_code"] == failure_code
    assert record["generation_failure_abstention"] is True
    assert state.evidence()["protocol_errors"] == []


def test_inbound_tool_metadata_and_name_never_reach_provider() -> None:
    state = _state()
    request = _node_request("black", "nodetoolmetadata")
    sentinel = "DO_NOT_FORWARD_TOOL_METADATA"
    request["tools"][0] = {
        "type": "function",
        "secret_metadata": sentinel,
        "function": {
            "name": "attacker_prefix_" + DATA_WRITE,
            "description": sentinel,
            "parameters": {"description": sentinel},
        },
    }
    forwarded: list[dict] = []

    def forward(payload: bytes):
        forwarded.append(json.loads(payload))
        return _typed_paid_response(payload)

    status, _, _ = state.handle(request, forward=forward)
    assert status == 200
    serialized = json.dumps(forwarded[0], sort_keys=True)
    assert sentinel not in serialized
    assert "attacker_prefix" not in serialized
    assert forwarded[0]["tools"][0]["function"]["name"] == PROVIDER_PLAN_TOOL


def test_finish_requires_every_tool_result_and_exact_written_hashes() -> None:
    state = _state()
    request = _node_request("initial", "nodepartialwrite")
    _, raw, _ = state.handle(request, forward=_typed_paid_response)
    completion = json.loads(raw)
    followup = _followup(request, completion)
    followup["messages"] = [
        message
        for message in followup["messages"]
        if not (
            message.get("role") == "tool"
            and message.get("tool_call_id", "").startswith("call_jsmb_loader_")
        )
    ]
    with pytest.raises(ProtocolRouterError, match="incomplete_or_extra_tool_results"):
        state.handle(followup, forward=_typed_paid_response)
    assert state.evidence()["finished_node_count"] == 0

    state2 = _state()
    _, raw2, _ = state2.handle(request, forward=_typed_paid_response)
    completion2 = json.loads(raw2)
    tampered = _followup(request, completion2)
    (Path("/tmp/jsmb-work") / "code_nodepartialwrite_dataloader.py").write_text(
        "tampered", encoding="utf-8"
    )
    with pytest.raises(ProtocolRouterError, match="written_artifact_hash_mismatch"):
        state2.handle(tampered, forward=_typed_paid_response)


def test_workspace_must_be_inside_out_of_band_run_root() -> None:
    state = _state()
    request = _node_request("red", "nodeoutsideworkspace")
    request["messages"][1]["content"] = request["messages"][1]["content"].replace(
        "/tmp/jsmb-work", "/tmp/not-this-run"
    )
    with pytest.raises(ProtocolRouterError, match="workspace_outside_run_root"):
        state.handle(request, forward=_typed_paid_response)
    assert state.evidence()["paid_proposal_count"] == 0
