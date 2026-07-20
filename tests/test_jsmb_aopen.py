from __future__ import annotations

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from src.jsmb_aopen import (
    AGENT_SEEDS,
    COMPILER_GRAMMAR_VERSION,
    INPUT_NANO_RUPEES_PER_TOKEN,
    MANIFEST_VERSION,
    MODEL,
    OUTPUT_NANO_RUPEES_PER_TOKEN,
    PRODUCER_ID,
    PRODUCER_IDENTITY,
    SARVAM_ENDPOINT,
    SARVAM_INPUT_TOKEN_CEILING,
    SARVAM_OUTPUT_TOKEN_CEILING,
    AOpenError,
    CompilationError,
    MockTransport,
    MockTransportError,
    PlanValidationError,
    SarvamAuthenticationError,
    SarvamBudgetError,
    SarvamBudgetLedger,
    SarvamBudgetPolicy,
    SarvamProtocolError,
    SarvamTransport,
    SarvamTransportError,
    SarvamUsageError,
    TaskContext,
    audit_generated_source,
    build_algorithm_manifest,
    build_designer_request,
    build_manager_request,
    build_mock_transport,
    canonical_json,
    compile_candidate,
    compile_plan,
    deterministic_designer_payload,
    deterministic_manager_payload,
    describe_allowlist,
    finalize_candidate,
    ordered_presets,
    parse_designer_response,
    parse_manager_response,
    run_mock_planning,
    run_sarvam_planning,
    sha256_json,
    sha256_text,
    three_seed_manager_requests,
    tuning_ladder,
)


TASKS = {
    "text": TaskContext(
        "spooky-author-identification",
        "text_classification",
        "classification",
        "multiclass_log_loss",
        "minimize",
    ),
    "tabular_classification": TaskContext(
        "leaf-classification",
        "tabular",
        "classification",
        "multiclass_log_loss",
        "minimize",
    ),
    "tabular_regression": TaskContext(
        "nomad2018-predict-transparent-conductors",
        "tabular",
        "regression",
        "rmsle",
        "minimize",
    ),
    "image_features": TaskContext(
        "aerial-cactus-identification",
        "image_feature_classification",
        "classification",
        "roc_auc",
        "maximize",
    ),
    "denoising": TaskContext(
        "denoising-dirty-documents",
        "image_denoising",
        "regression",
        "rmse",
        "minimize",
    ),
    "tokens": TaskContext(
        "text-normalization-challenge-english-language",
        "token_normalization",
        "sequence",
        "sentence_accuracy",
        "maximize",
    ),
}


def _module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<unit-generated>", "exec"), namespace)
    return namespace


def _valid_manager(task: TaskContext, seed: int = 0):
    return parse_manager_response(
        deterministic_manager_payload(task, seed),
        expected_task=task,
        expected_seed=seed,
    )


class FakeSarvamResponse:
    def __init__(self, status_code: int, payload, *, content: bytes = b"{}"):
        self.status_code = status_code
        self._payload = payload
        self.content = content

    def json(self):
        if isinstance(self._payload, BaseException):
            raise self._payload
        return copy.deepcopy(self._payload)


class QueuePost:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, copy.deepcopy(kwargs)))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _success_payload(content: str, *, prompt=100, completion=50, cached=0):
    return {
        "model": MODEL,
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


def _production_transport(outcomes, *, absolute="5", profile="2", **kwargs):
    policy = SarvamBudgetPolicy.from_inr(
        absolute_cap_inr=absolute,
        profile_caps_inr={"aopen-unit": profile},
    )
    ledger = SarvamBudgetLedger(policy)
    post = QueuePost(outcomes)
    sleeps = []
    transport = SarvamTransport(
        ledger,
        http_post=post,
        sleep=sleeps.append,
        **kwargs,
    )
    return transport, ledger, post, sleeps


def test_three_agent_seed_requests_are_reproducible_distinct_and_honest():
    first = three_seed_manager_requests(TASKS["text"])
    second = three_seed_manager_requests(TASKS["text"])
    assert first == second
    assert tuple(request["metadata"]["agent_seed"] for request in first) == AGENT_SEEDS
    assert len({sha256_json(request) for request in first}) == 3
    assert len({request["messages"][1]["content"] for request in first}) == 3
    for request in first:
        assert request["metadata"] == {
            "producer_id": "a-open",
            "producer_identity": "not_official_aibuildai",
            "stage": "manager",
            "agent_seed": request["metadata"]["agent_seed"],
        }
        serialized = canonical_json(request)
        assert "api_key" not in serialized.casefold()
        assert "private_score" not in serialized.casefold()


def test_task_context_rejects_wrong_modality_target_and_candidate_count():
    with pytest.raises(PlanValidationError, match="incompatible"):
        TaskContext("bad", "image_denoising", "classification", "rmse", "minimize")
    with pytest.raises(PlanValidationError, match="five candidates"):
        TaskContext(
            "bad",
            "tabular",
            "classification",
            "accuracy",
            "maximize",
            max_candidates=6,
        )
    with pytest.raises(PlanValidationError, match="unknown modality"):
        TaskContext("bad", "arbitrary_code", "classification", "score", "maximize")


def test_manager_and_designer_parse_chat_envelopes_and_bind_task():
    task = TASKS["text"]
    manager_payload = deterministic_manager_payload(task, 1)
    manager_envelope = {
        "id": "mock",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(manager_payload)},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    manager = parse_manager_response(
        manager_envelope, expected_task=task, expected_seed=1
    )
    designer_payload = deterministic_designer_payload(task, manager)
    designer_envelope = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(designer_payload),
                    "refusal": None,
                }
            }
        ]
    }
    plan = parse_designer_response(
        designer_envelope, expected_task=task, expected_manager=manager
    )
    assert plan.agent_seed == 1
    assert tuple(candidate.preset for candidate in plan.candidates) == ordered_presets(
        task.modality_family, 1
    )
    assert plan.candidates[0].candidate_id == "anchor"


def test_manager_accepts_observed_sarvam_null_standard_wrapper_fields():
    task = TASKS["tabular_regression"]
    manager_payload = deterministic_manager_payload(task, 0)
    observed_envelope = {
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "logprobs": None,
                "message": {
                    "content": json.dumps(manager_payload),
                    "reasoning_content": None,
                    "refusal": None,
                    "role": "assistant",
                    "tool_calls": None,
                },
            }
        ],
        "created": 1784193474,
        "id": "observed-sarvam-response",
        "model": MODEL,
        "object": "chat.completion",
        "service_tier": None,
        "system_fingerprint": None,
        "usage": {
            "completion_tokens": 147,
            "completion_tokens_details": None,
            "prompt_tokens": 221,
            "prompt_tokens_details": None,
            "total_tokens": 368,
        },
    }

    manager = parse_manager_response(
        observed_envelope, expected_task=task, expected_seed=0
    )

    assert manager.task == task
    assert manager.agent_seed == 0


def test_manager_accepts_observed_plain_prose_containing_from_tabular():
    task = TASKS["tabular_regression"]
    payload = deterministic_manager_payload(task, 0)
    payload["objective"] = (
        "Predict transparent conductor performance metrics from tabular data while "
        "minimizing RMSLE across columns"
    )

    manager = parse_manager_response(payload, expected_task=task, expected_seed=0)

    assert manager.objective == payload["objective"]


@pytest.mark.parametrize(
    "executable_import",
    [
        "import os",
        "from os import path",
        "Review the candidate first.\n  import numpy as np",
        "Review the candidate first; from sklearn import metrics",
        "from . import helpers",
    ],
)
def test_manager_rejects_real_python_import_statements(executable_import):
    task = TASKS["tabular_regression"]
    payload = deterministic_manager_payload(task, 0)
    payload["objective"] = executable_import

    with pytest.raises(PlanValidationError, match="code-like"):
        parse_manager_response(payload, expected_task=task, expected_seed=0)


@pytest.mark.parametrize(
    "scope,field,value,match",
    [
        ("message", "reasoning_content", "hidden reasoning", "reasoning_content"),
        ("message", "tool_calls", [{"id": "call-1"}], "tool_calls"),
        ("message", "refusal", "cannot comply", "refused"),
        ("choice", "logprobs", {"content": []}, "logprobs"),
        ("message", "audio", None, "unsupported fields"),
        ("choice", "seed", None, "unsupported fields"),
    ],
)
def test_manager_rejects_nonempty_or_unknown_sarvam_wrapper_fields(
    scope, field, value, match
):
    task = TASKS["tabular_regression"]
    manager_payload = deterministic_manager_payload(task, 0)
    envelope = {
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "logprobs": None,
                "message": {
                    "content": json.dumps(manager_payload),
                    "reasoning_content": None,
                    "refusal": None,
                    "role": "assistant",
                    "tool_calls": None,
                },
            }
        ]
    }
    target = envelope["choices"][0]
    if scope == "message":
        target = target["message"]
    target[field] = value

    with pytest.raises(PlanValidationError, match=match):
        parse_manager_response(envelope, expected_task=task, expected_seed=0)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda value: value.update({"code": "import os"}), "fields differ"),
        (
            lambda value: value["candidates"][0].update(
                {"rationale": "import os; os.system('bad')"}
            ),
            "code-like",
        ),
        (
            lambda value: value["candidates"][0].update({"preset": "unreviewed_model"}),
            "unknown or out-of-order",
        ),
        (
            lambda value: value["candidates"][0].update({"candidate_id": "c1"}),
            "candidate ids or order",
        ),
    ],
)
def test_designer_rejects_code_unknown_ops_and_schema_drift(mutation, match):
    task = TASKS["text"]
    manager = _valid_manager(task)
    payload = deterministic_designer_payload(task, manager)
    mutation(payload)
    with pytest.raises(PlanValidationError, match=match):
        parse_designer_response(payload, expected_task=task, expected_manager=manager)


def test_parser_rejects_markdown_duplicate_keys_nan_and_refusal():
    with pytest.raises(PlanValidationError, match="Markdown"):
        parse_manager_response("```json\n{}\n```")
    with pytest.raises(PlanValidationError, match="duplicate JSON key"):
        parse_manager_response('{"schema_version":"a","schema_version":"b"}')
    with pytest.raises(PlanValidationError, match="non-finite"):
        parse_manager_response('{"x":NaN}')
    with pytest.raises(PlanValidationError, match="refused"):
        parse_manager_response(
            {"choices": [{"message": {"content": "{}", "refusal": "no"}}]}
        )


def test_manager_cannot_change_preset_order_or_task_binding():
    task = TASKS["tabular_classification"]
    payload = deterministic_manager_payload(task, 2)
    payload["allowed_presets"] = list(reversed(payload["allowed_presets"]))
    with pytest.raises(PlanValidationError, match="preset order"):
        parse_manager_response(payload, expected_task=task, expected_seed=2)
    payload = deterministic_manager_payload(task, 2)
    payload["task_id"] = "different-task"
    with pytest.raises(PlanValidationError, match="task binding"):
        parse_manager_response(payload, expected_task=task, expected_seed=2)


def test_mock_transport_is_exact_request_only_and_returns_deep_copies():
    task = TASKS["text"]
    transport = build_mock_transport(task, 0)
    request = build_manager_request(task, 0)
    first = transport.complete(request)
    first["objective"] = "mutated by caller"
    second = transport.complete(request)
    assert second["objective"] != first["objective"]
    assert transport.calls == [sha256_json(request), sha256_json(request)]
    changed = copy.deepcopy(request)
    changed["max_tokens"] += 1
    with pytest.raises(MockTransportError, match="unregistered"):
        transport.complete(changed)
    unsafe = copy.deepcopy(request)
    unsafe["transport"] = "http"
    with pytest.raises(MockTransportError, match="constrained transport"):
        transport.complete(unsafe)
    with pytest.raises(MockTransportError, match="SHA-256"):
        MockTransport({"manager": {}})


def test_mock_planning_builds_five_candidates_for_every_family_and_seed():
    for task in TASKS.values():
        for seed in AGENT_SEEDS:
            plan = run_mock_planning(task, seed)
            assert plan.task == task
            assert plan.agent_seed == seed
            assert len(plan.candidates) == 5
            assert len({candidate.preset for candidate in plan.candidates}) == 5


def test_all_presets_and_tuning_rungs_compile_to_audited_python():
    for task in TASKS.values():
        plan = run_mock_planning(task, 0)
        assert len(compile_plan(plan)) == 5
        for candidate in plan.candidates:
            ladder = tuning_ladder(candidate.preset)
            assert ladder
            for rung in range(len(ladder)):
                artifact = compile_candidate(plan, candidate.candidate_id, rung)
                plugin_audit = audit_generated_source(artifact.plugin_source)
                inference_audit = audit_generated_source(artifact.inference_source)
                submission_audit = audit_generated_source(artifact.submission_source)
                assert {"fit_model", "predict_model"} <= set(plugin_audit["functions"])
                assert "run_inference" in inference_audit["functions"]
                assert "build_submission" in submission_audit["functions"]
                assert artifact.artifact_hashes["plugin_py"] == sha256_text(
                    artifact.plugin_source
                )


def test_compiler_rejects_unknown_candidates_and_tuning_rungs():
    plan = run_mock_planning(TASKS["text"], 0)
    with pytest.raises(CompilationError, match="unknown candidate"):
        compile_candidate(plan, "invented", 0)
    with pytest.raises(CompilationError, match="outside the frozen ladder"):
        compile_candidate(plan, "anchor", 99)
    with pytest.raises(CompilationError, match="validated AOpenPlan"):
        compile_candidate({}, "anchor", 0)  # type: ignore[arg-type]


def test_source_auditor_rejects_arbitrary_imports_dynamic_code_and_file_io():
    with pytest.raises(CompilationError, match="outside the compiler allowlist"):
        audit_generated_source("import os\ndef fit_model():\n    return 1\n")
    with pytest.raises(CompilationError, match="call to 'exec'"):
        audit_generated_source("def fit_model():\n    exec('x = 1')\n")
    with pytest.raises(CompilationError, match="attribute 'read_text'"):
        audit_generated_source("def fit_model(path):\n    return path.read_text()\n")
    with pytest.raises(CompilationError, match="outside the compiler allowlist"):
        audit_generated_source(
            "from scipy.io import loadmat\ndef fit_model(path):\n    return loadmat(path)\n"
        )
    with pytest.raises(CompilationError, match="call to 'getattr'"):
        audit_generated_source(
            "def fit_model(value):\n    return getattr(value, '__class__')\n"
        )
    with pytest.raises(CompilationError, match="attribute '__subclasses__'"):
        audit_generated_source(
            "def fit_model(value):\n    return value.__class__.__subclasses__()\n"
        )
    with pytest.raises(CompilationError, match="name '__builtins__'"):
        audit_generated_source(
            "def fit_model():\n    return __builtins__['open']\n"
        )


def test_text_plugin_fit_predict_inference_and_submission_execute():
    plan = run_mock_planning(TASKS["text"], 0)
    artifact = compile_candidate(plan, "anchor", 0)
    plugin = _module(artifact.plugin_source)
    model = plugin["fit_model"](
        ["red ghost", "blue moon", "red spirit", "blue sky", "red shade", "blue cloud"],
        [0, 1, 0, 1, 0, 1],
        seed=11,
        threads=1,
    )
    predictions = plugin["predict_model"](model, ["red cloud", "blue ghost"])
    assert predictions.shape == (2, 2)
    inference = _module(artifact.inference_source)
    replayed = inference["run_inference"](
        model, ["red cloud", "blue ghost"], plugin["predict_model"]
    )
    assert np.allclose(predictions, replayed)
    submission = _module(artifact.submission_source)["build_submission"](
        ["a", "b"], predictions, prediction_columns=["class0", "class1"]
    )
    assert submission["columns"] == ["id", "class0", "class1"]
    assert len(submission["rows"]) == 2


@pytest.mark.parametrize("target_kind", ["classification", "regression"])
def test_tabular_plugin_supports_both_target_kinds(target_kind):
    task = TASKS[f"tabular_{target_kind}"]
    plan = run_mock_planning(task, 0)
    artifact = compile_candidate(plan, "anchor", 0)
    plugin = _module(artifact.plugin_source)
    inputs = np.asarray(
        [[0.0, 1.0], [1.0, 0.0], [0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.8, 0.2]]
    )
    targets = [0, 1, 0, 1, 0, 1] if target_kind == "classification" else [0.1, 1.1, 0.2, 1.0, 0.3, 0.9]
    model = plugin["fit_model"](inputs, targets, seed=7, threads=1)
    predictions = np.asarray(plugin["predict_model"](model, inputs[:2]))
    if target_kind == "classification":
        assert predictions.shape == (2, 2)
    else:
        assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()


def test_image_feature_plugin_fit_and_predict_execute():
    plan = run_mock_planning(TASKS["image_features"], 0)
    artifact = compile_candidate(plan, "anchor", 0)
    plugin = _module(artifact.plugin_source)
    images = np.asarray(
        [
            np.zeros((3, 3, 1)),
            np.ones((3, 3, 1)),
            np.zeros((3, 3, 1)) + 0.1,
            np.ones((3, 3, 1)) * 0.9,
            np.zeros((3, 3, 1)) + 0.2,
            np.ones((3, 3, 1)) * 0.8,
        ]
    )
    model = plugin["fit_model"](images, [0, 1, 0, 1, 0, 1], seed=3, threads=1)
    predictions = plugin["predict_model"](model, images[:2])
    assert predictions.shape == (2, 2)


def test_denoising_plugin_preserves_shape_and_is_finite():
    plan = run_mock_planning(TASKS["denoising"], 0)
    artifact = compile_candidate(plan, "c1", 0)
    plugin = _module(artifact.plugin_source)
    images = np.arange(32, dtype=float).reshape(2, 4, 4)
    model = plugin["fit_model"](images, images, seed=3, threads=1)
    predictions = plugin["predict_model"](model, images)
    assert predictions.shape == images.shape
    assert np.isfinite(predictions).all()


def test_token_normalization_plugin_uses_deterministic_frequency_map_and_rules():
    plan = run_mock_planning(TASKS["tokens"], 0)
    hybrid_id = next(
        candidate.candidate_id
        for candidate in plan.candidates
        if candidate.preset == "hybrid_dictionary_rules"
    )
    artifact = compile_candidate(plan, hybrid_id, 0)
    plugin = _module(artifact.plugin_source)
    model = plugin["fit_model"](
        ["NYC", "NYC", "NYC", "Other"],
        ["New York", "New York", "N.Y.C.", "other"],
        seed=3,
        threads=1,
    )
    assert plugin["predict_model"](model, ["NYC", "+0012", "HELLO"]) == [
        "New York",
        "12",
        "hello",
    ]


def test_manifest_has_honest_identity_and_content_hashes():
    task = TASKS["text"]
    plan = run_mock_planning(task, 2)
    artifact = compile_candidate(plan, "anchor", 1)
    request_hash = sha256_json(build_manager_request(task, 2))
    history = [
        {"rung": 0, "public_metric": 0.42},
        {"rung": 1, "public_metric": 0.39},
    ]
    oof = [[0.8, 0.2], [0.3, 0.7]]
    manifest = build_algorithm_manifest(
        plan,
        artifact,
        tuning_history=history,
        oof_predictions=oof,
        request_sha256=request_hash,
        checkpoint_sha256="a" * 64,
    )
    assert manifest["schema_version"] == MANIFEST_VERSION
    assert manifest["producer"] == {
        "id": PRODUCER_ID,
        "identity": PRODUCER_IDENTITY,
        "model": "sarvam-105b",
        "official_aibuildai_product": False,
    }
    assert manifest["compiler"] == {
        "grammar_version": COMPILER_GRAMMAR_VERSION,
        "arbitrary_model_code_accepted": False,
    }
    assert manifest["hashes"]["plan_sha256"] == plan.sha256
    assert manifest["hashes"]["plugin_py_sha256"] == sha256_text(
        artifact.plugin_source
    )
    assert manifest["hashes"]["oof_predictions_sha256"] == sha256_text(
        canonical_json(oof)
    )
    manifest_id = manifest.pop("manifest_id")
    assert manifest_id == "sha256:" + sha256_json(manifest)


def test_manifest_refuses_sources_not_emitted_by_deterministic_compiler():
    plan = run_mock_planning(TASKS["text"], 0)
    artifact = compile_candidate(plan, "anchor")
    counterfeit = replace(
        artifact,
        plugin_source=artifact.plugin_source + "\n# unregistered mutation\n",
    )
    with pytest.raises(AOpenError, match="differ from the deterministic"):
        build_algorithm_manifest(
            plan,
            counterfeit,
            tuning_history=[],
            oof_predictions=[],
        )


def test_finalize_candidate_keeps_oof_and_history_as_hashed_sidecars():
    plan = run_mock_planning(TASKS["text"], 0)
    artifact = compile_candidate(plan, "anchor")
    finalized = finalize_candidate(
        plan,
        artifact,
        tuning_history=[{"rung": 0, "score": 0.5}],
        oof_predictions=[0.2, 0.8],
    )
    assert json.loads(finalized.tuning_history_json) == [{"rung": 0, "score": 0.5}]
    assert json.loads(finalized.oof_predictions_json) == [0.2, 0.8]
    assert finalized.manifest["hashes"]["tuning_history_sha256"] == sha256_text(
        finalized.tuning_history_json
    )
    assert finalized.manifest["hashes"]["oof_predictions_sha256"] == sha256_text(
        finalized.oof_predictions_json
    )


def test_manifest_and_canonical_hashes_fail_closed_on_nonfinite_or_bad_sha():
    with pytest.raises(AOpenError, match="canonical JSON"):
        canonical_json({"bad": float("nan")})
    plan = run_mock_planning(TASKS["text"], 0)
    artifact = compile_candidate(plan, "anchor")
    with pytest.raises(AOpenError, match="request_sha256"):
        build_algorithm_manifest(
            plan,
            artifact,
            tuning_history=[],
            oof_predictions=[],
            request_sha256="bad",
        )


def test_allowlist_description_is_complete_and_hashable():
    contract = describe_allowlist()
    assert contract["producer_identity"] == "not_official_aibuildai"
    assert set(contract["presets"]) == {
        "text_classification",
        "tabular",
        "image_feature_classification",
        "image_denoising",
        "token_normalization",
    }
    assert set(contract["agent_seeds"]) == {0, 1, 2}
    assert len(sha256_json(contract)) == 64


def test_production_transport_reads_key_at_call_time_and_emits_safe_receipt():
    task = TASKS["text"]
    request = build_manager_request(task, 0)
    manager_payload = deterministic_manager_payload(task, 0)
    provider_payload = _success_payload(json.dumps(manager_payload), prompt=100, completion=50, cached=20)
    transport, ledger, post, sleeps = _production_transport(
        [FakeSarvamResponse(200, provider_payload)],
        max_attempts=1,
        retry_delays=(),
    )
    # Construction succeeds without touching process environment. The rotated
    # credential is supplied only to this call and is never put on the object.
    secret = "unit-secret-never-persist"
    returned = transport.complete(
        request,
        profile_id="aopen-unit",
        environ={"SARVAM_API_KEY": secret},
    )
    assert returned == provider_payload
    assert sleeps == []
    assert len(post.calls) == 1
    url, kwargs = post.calls[0]
    assert url == SARVAM_ENDPOINT
    assert kwargs["headers"]["Authorization"] == "Bearer " + secret
    assert kwargs["json"]["model"] == "sarvam-105b"
    assert kwargs["json"]["seed"] == 0
    assert kwargs["json"]["reasoning_effort"] is None
    assert kwargs["timeout"] == 60

    receipts = ledger.receipts
    assert len(receipts) == 1
    receipt = receipts[0]
    expected_cost = (
        80 * INPUT_NANO_RUPEES_PER_TOKEN
        + 20 * 2_500
        + 50 * OUTPUT_NANO_RUPEES_PER_TOKEN
    )
    assert receipt["charged_nano_inr"] == expected_cost
    assert receipt["charged_inr"] == "0.001170000"
    assert receipt["usage"] == {
        "prompt_tokens": 100,
        "cached_prompt_tokens": 20,
        "completion_tokens": 50,
        "total_tokens": 150,
    }
    assert receipt["status"] == {
        "state": "completed",
        "http_status": 200,
        "retryable": False,
    }
    assert receipt["request_sha256"] == sha256_json(kwargs["json"])
    receipt_hash = receipt.pop("receipt_sha256")
    assert receipt_hash == sha256_json(receipt)
    safe_state = canonical_json(
        {
            "transport": repr(vars(transport)),
            "ledger": ledger.summary(),
            "receipts": ledger.receipts,
        }
    )
    assert secret not in safe_state


def test_production_transport_missing_key_fails_before_budget_or_http():
    request = build_manager_request(TASKS["text"], 0)
    transport, ledger, post, _ = _production_transport(
        [pytest.fail], max_attempts=1, retry_delays=()
    )
    with pytest.raises(SarvamAuthenticationError, match="required at call time"):
        transport.complete(request, profile_id="aopen-unit", environ={})
    assert post.calls == []
    assert ledger.receipts == ()
    assert ledger.summary()["active_reserved_nano_inr"] == 0


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda request: request.update({"model": "other-model"}), "sarvam-105b"),
        (lambda request: request.update({"max_tokens": 4001}), "4k ceiling"),
        (lambda request: request.update({"tools": []}), "outside the A-open"),
        (lambda request: request.update({"stream": True}), "non-streaming"),
        (
            lambda request: request["metadata"].update({"producer_identity": "official"}),
            "producer identity",
        ),
    ],
)
def test_production_transport_rejects_identity_and_request_drift_before_http(
    mutation, match
):
    request = build_manager_request(TASKS["text"], 0)
    mutation(request)
    transport, ledger, post, _ = _production_transport(
        [pytest.fail], max_attempts=1, retry_delays=()
    )
    with pytest.raises((SarvamProtocolError, PlanValidationError), match=match):
        transport.complete(
            request,
            profile_id="aopen-unit",
            environ={"SARVAM_API_KEY": "unused-secret"},
        )
    assert post.calls == []
    assert ledger.receipts == ()


def test_production_transport_enforces_conservative_32k_input_before_http():
    request = build_manager_request(TASKS["text"], 0)
    request["messages"][1]["content"] = "x" * SARVAM_INPUT_TOKEN_CEILING
    transport, ledger, post, _ = _production_transport(
        [pytest.fail], max_attempts=1, retry_delays=()
    )
    with pytest.raises(SarvamProtocolError, match="32k input ceiling"):
        transport.complete(
            request,
            profile_id="aopen-unit",
            environ={"SARVAM_API_KEY": "unused-secret"},
        )
    assert post.calls == []
    assert ledger.receipts == ()


def test_budget_admission_reserves_worst_case_under_profile_and_global_caps():
    request = build_manager_request(TASKS["text"], 0)
    for absolute, profile, expected in (
        ("5", "0.1", "profile INR cap"),
        ("0.1", "5", "absolute INR cap"),
    ):
        transport, ledger, post, _ = _production_transport(
            [pytest.fail],
            absolute=absolute,
            profile=profile,
            max_attempts=1,
            retry_delays=(),
        )
        with pytest.raises(SarvamBudgetError, match=expected):
            transport.complete(
                request,
                profile_id="aopen-unit",
                environ={"SARVAM_API_KEY": "unused-secret"},
            )
        assert post.calls == []
        assert ledger.receipts == ()
        assert ledger.summary()["charged_nano_inr"] == 0


def test_retry_backoff_is_bounded_and_every_attempt_is_conservatively_charged():
    secret = "retry-key"
    request = build_manager_request(TASKS["text"], 0)
    provider_payload = _success_payload(
        json.dumps(deterministic_manager_payload(TASKS["text"], 0)),
        prompt=10,
        completion=5,
    )
    transport, ledger, post, sleeps = _production_transport(
        [
            RuntimeError("simulated transport failure " + secret),
            FakeSarvamResponse(429, {"error": "rate limited"}),
            FakeSarvamResponse(200, provider_payload),
        ],
        max_attempts=3,
        retry_delays=(0.1, 0.2),
    )
    assert transport.complete(
        request,
        profile_id="aopen-unit",
        environ={"SARVAM_API_KEY": secret},
    ) == provider_payload
    assert sleeps == [0.1, 0.2]
    assert len(post.calls) == 3
    receipts = ledger.receipts
    assert [item["status"]["state"] for item in receipts] == [
        "transport_error",
        "http_error",
        "completed",
    ]
    assert [item["attempt_index"] for item in receipts] == [1, 2, 3]
    assert receipts[0]["accounting"] == "full_reservation_missing_or_invalid_usage"
    assert receipts[1]["accounting"] == "full_reservation_missing_or_invalid_usage"
    assert receipts[2]["accounting"] == "provider_reported_usage"
    assert receipts[1]["previous_receipt_sha256"] == receipts[0]["receipt_sha256"]
    assert receipts[2]["previous_receipt_sha256"] == receipts[1]["receipt_sha256"]
    assert secret not in canonical_json({"summary": ledger.summary(), "receipts": receipts})


def test_retry_attempt_limit_and_backoff_configuration_fail_closed():
    policy = SarvamBudgetPolicy.from_inr(
        absolute_cap_inr="2", profile_caps_inr={"aopen-unit": "1"}
    )
    ledger = SarvamBudgetLedger(policy)
    with pytest.raises(SarvamProtocolError, match="one and three"):
        SarvamTransport(ledger, http_post=lambda *_args, **_kwargs: None, max_attempts=4)
    with pytest.raises(SarvamProtocolError, match="one delay"):
        SarvamTransport(
            ledger,
            http_post=lambda *_args, **_kwargs: None,
            max_attempts=2,
            retry_delays=(),
        )
    with pytest.raises(SarvamProtocolError, match="at most five"):
        SarvamTransport(
            ledger,
            http_post=lambda *_args, **_kwargs: None,
            max_attempts=2,
            retry_delays=(6,),
        )
    with pytest.raises(SarvamProtocolError, match="numeric"):
        SarvamTransport(
            ledger,
            http_post=lambda *_args, **_kwargs: None,
            max_attempts=2,
            retry_delays=("not-a-number",),
        )


def test_nonretry_auth_failure_does_not_echo_key_or_provider_payload():
    secret = "auth-key-must-not-escape"
    request = build_manager_request(TASKS["text"], 0)
    transport, ledger, post, sleeps = _production_transport(
        [FakeSarvamResponse(401, {"error": "invalid " + secret})],
        max_attempts=3,
        retry_delays=(0.1, 0.2),
    )
    with pytest.raises(SarvamAuthenticationError) as caught:
        transport.complete(
            request,
            profile_id="aopen-unit",
            environ={"SARVAM_API_KEY": secret},
        )
    assert secret not in str(caught.value)
    assert len(post.calls) == 1
    assert sleeps == []
    assert ledger.receipts[0]["charged_nano_inr"] == ledger.receipts[0][
        "reserved_nano_inr"
    ]
    assert secret not in canonical_json(ledger.receipts)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"prompt_tokens": 10, "completion_tokens": 5000, "total_tokens": 5010},
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 99},
        {"prompt_tokens": 32001, "completion_tokens": 5, "total_tokens": 32006},
    ],
)
def test_success_without_valid_usage_is_rejected_and_full_reservation_is_charged(usage):
    payload = {
        "model": MODEL,
        "choices": [{"message": {"role": "assistant", "content": "{}"}}],
    }
    if usage is not None:
        payload["usage"] = usage
    request = build_manager_request(TASKS["text"], 0)
    transport, ledger, _, _ = _production_transport(
        [FakeSarvamResponse(200, payload)], max_attempts=1, retry_delays=()
    )
    with pytest.raises(SarvamUsageError, match="full reservation"):
        transport.complete(
            request,
            profile_id="aopen-unit",
            environ={"SARVAM_API_KEY": "unit-secret"},
        )
    receipt = ledger.receipts[0]
    assert receipt["usage"] is None
    assert receipt["charged_nano_inr"] == receipt["reserved_nano_inr"]
    assert receipt["accounting"] == "full_reservation_missing_or_invalid_usage"


def test_success_with_wrong_provider_model_is_not_accepted():
    payload = _success_payload("{}", prompt=10, completion=5)
    payload["model"] = "other-model"
    request = build_manager_request(TASKS["text"], 0)
    transport, ledger, _, _ = _production_transport(
        [FakeSarvamResponse(200, payload)], max_attempts=1, retry_delays=()
    )
    with pytest.raises(SarvamProtocolError, match="identity contract"):
        transport.complete(
            request,
            profile_id="aopen-unit",
            environ={"SARVAM_API_KEY": "unit-secret"},
        )
    assert ledger.receipts[0]["status"]["state"] == "protocol_error"


def test_success_without_provider_model_is_not_accepted():
    payload = _success_payload("{}", prompt=10, completion=5)
    payload.pop("model")
    request = build_manager_request(TASKS["text"], 0)
    transport, ledger, _, _ = _production_transport(
        [FakeSarvamResponse(200, payload)], max_attempts=1, retry_delays=()
    )
    with pytest.raises(SarvamProtocolError, match="identity contract"):
        transport.complete(
            request,
            profile_id="aopen-unit",
            environ={"SARVAM_API_KEY": "unit-secret"},
        )
    assert ledger.receipts[0]["status"]["state"] == "protocol_error"


def test_budget_policy_requires_exact_positive_caller_supplied_caps():
    with pytest.raises(SarvamBudgetError, match="nonempty"):
        SarvamBudgetPolicy.from_inr(absolute_cap_inr="1", profile_caps_inr={})
    with pytest.raises(SarvamBudgetError, match="positive"):
        SarvamBudgetPolicy.from_inr(
            absolute_cap_inr="1", profile_caps_inr={"aopen-unit": "0"}
        )
    with pytest.raises(SarvamBudgetError, match="unsupported characters"):
        SarvamBudgetPolicy.from_inr(
            absolute_cap_inr="1", profile_caps_inr={"bad/profile": "1"}
        )
    policy = SarvamBudgetPolicy.from_inr(
        absolute_cap_inr="900",
        profile_caps_inr={"aopen-task-seed-0": "10", "aopen-task-seed-1": "10"},
    )
    assert policy.model == "sarvam-105b"
    assert policy.input_token_ceiling == 32_000
    assert policy.output_token_ceiling == SARVAM_OUTPUT_TOKEN_CEILING
    assert len(policy.policy_sha256) == 64


def test_production_entry_point_runs_manager_then_designer_with_two_receipts():
    task = TASKS["text"]
    manager_payload = deterministic_manager_payload(task, 2)
    manager = parse_manager_response(
        manager_payload, expected_task=task, expected_seed=2
    )
    designer_payload = deterministic_designer_payload(task, manager)
    transport, ledger, post, sleeps = _production_transport(
        [
            FakeSarvamResponse(
                200,
                _success_payload(json.dumps(manager_payload), prompt=100, completion=40),
            ),
            FakeSarvamResponse(
                200,
                _success_payload(json.dumps(designer_payload), prompt=150, completion=80),
            ),
        ],
        max_attempts=1,
        retry_delays=(),
    )
    plan = run_sarvam_planning(
        task,
        2,
        transport,
        profile_id="aopen-unit",
        environ={"SARVAM_API_KEY": "unit-secret"},
    )
    assert plan.agent_seed == 2
    assert len(plan.candidates) == 5
    assert len(post.calls) == 2
    assert post.calls[0][1]["json"]["seed"] == 2
    assert post.calls[1][1]["json"]["seed"] == 2
    assert [receipt["status"]["state"] for receipt in ledger.receipts] == [
        "completed",
        "completed",
    ]
    assert ledger.receipts[0]["request_sha256"] != ledger.receipts[1]["request_sha256"]
    assert sleeps == []
