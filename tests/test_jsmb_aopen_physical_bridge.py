from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.jsmb_aopen import TaskContext, compile_candidate, run_mock_planning
from src.jsmb_aopen_physical_bridge import (
    AOpenPhysicalBridge,
    AOpenPhysicalBridgeError,
    FINALIZATION_FILES,
    verify_finalization_bundle,
)
from src.jsmb_aopen_runner import (
    FinalizationRequest,
    PublicEvaluation,
    PublicEvaluationRequest,
    run_aopen_profile,
)
from src.jsmb_physical import (
    PhysicalExecutionError,
    PhysicalTask,
    PublicFold,
    PublicPredictionData,
    PublicTrainingData,
    evaluate_public_candidate,
    output_domain_adapter,
    prediction_sha256,
    predictions_from_json,
)


CONTEXT = TaskContext(
    "spooky-author-identification",
    "text_classification",
    "classification",
    "multiclass_log_loss",
    "minimize",
    max_threads=1,
)
PHYSICAL_TASK = PhysicalTask(
    CONTEXT.task_id,
    "multiclass",
    CONTEXT.metric,
    CONTEXT.metric_direction,
    class_labels=("EAP", "HPL", "MWS"),
)


def _public_parts():
    labels = np.asarray(["EAP", "HPL", "MWS"] * 4)
    vocabulary = {
        "EAP": "raven chamber midnight",
        "HPL": "eldritch ocean ancient",
        "MWS": "castle creature storm",
    }
    texts = [
        f"{vocabulary[str(label)]} sampletoken{index}"
        for index, label in enumerate(labels)
    ]
    folds = (
        PublicFold("fold-0", tuple(range(6, 12)), tuple(range(0, 6))),
        PublicFold("fold-1", tuple(range(0, 6)), tuple(range(6, 12))),
    )
    training = PublicTrainingData(texts, labels, folds)
    prediction = PublicPredictionData(
        ["raven midnight", "ancient ocean", "castle storm"],
        ("id-a", "id-b", "id-c"),
        "id",
        ("EAP", "HPL", "MWS"),
    )
    return training, prediction


def _bridge(tmp_path: Path) -> AOpenPhysicalBridge:
    training, prediction = _public_parts()
    return AOpenPhysicalBridge(
        context=CONTEXT,
        physical_task=PHYSICAL_TASK,
        training=training,
        prediction=prediction,
        output_dir=tmp_path / "closed-prediction",
        threads=1,
        base_seed=7301,
    )


def test_public_candidate_api_has_no_test_input_capability_and_emits_hash_bound_oof():
    training, _ = _public_parts()
    candidate = compile_candidate(run_mock_planning(CONTEXT, 0), "anchor", 0)
    result = evaluate_public_candidate(
        task=PHYSICAL_TASK,
        data=training,
        candidate=candidate,
        seed=19,
        threads=1,
    )

    record = result.to_record()
    assert record["selection_data_role"] == "public_validation_only"
    assert record["test_predictions_computed"] is False
    assert record["score_accessed"] is False
    assert record["output_domain_adapter"] == output_domain_adapter(PHYSICAL_TASK)
    assert "test_predictions" not in record
    restored = predictions_from_json(record["oof_predictions"])
    assert restored.shape == (12, 3)
    assert prediction_sha256(restored) == record["oof_sha256"]
    assert record["resource_usage_sha256"]

    with pytest.raises(PhysicalExecutionError, match="PublicTrainingData"):
        evaluate_public_candidate(
            task=PHYSICAL_TASK,
            data=object(),  # type: ignore[arg-type]
            candidate=candidate,
            seed=19,
        )


def test_profile_bridge_evaluates_all_rungs_then_refits_and_closes_one_submission(
    tmp_path: Path, monkeypatch
):
    import src.jsmb_aopen_physical_bridge as bridge_module

    bridge = _bridge(tmp_path)
    evaluate_calls = []
    refit_calls = []
    real_evaluate = bridge_module.evaluate_public_candidate
    real_refit = bridge_module.refit_public_candidate

    def recording_evaluate(**kwargs):
        assert isinstance(kwargs["data"], PublicTrainingData)
        evaluate_calls.append(kwargs["candidate"].tuning_rung)
        return real_evaluate(**kwargs)

    def recording_refit(**kwargs):
        refit_calls.append(kwargs["candidate"].candidate_id)
        return real_refit(**kwargs)

    monkeypatch.setattr(bridge_module, "evaluate_public_candidate", recording_evaluate)
    monkeypatch.setattr(bridge_module, "refit_public_candidate", recording_refit)
    profile_dir = tmp_path / "profile"
    result = run_aopen_profile(
        CONTEXT,
        0,
        profile_dir,
        public_evaluator=bridge.evaluate,
        evaluator_sha256=bridge.evaluator_sha256,
        finalizer=bridge.finalize,
        finalizer_sha256=bridge.finalizer_sha256,
        planner_mode="deterministic_mock",
    )

    assert result.evaluation_count == 15
    assert len(evaluate_calls) == 15
    assert len(refit_calls) == 1
    assert {path.name for path in bridge.output_dir.iterdir()} == FINALIZATION_FILES
    receipt = verify_finalization_bundle(bridge.output_dir)
    assert receipt.manifest["selected_candidate"]["candidate_id"] == result.selected_candidate_id
    assert receipt.manifest["selected_candidate"]["tuning_rung"] == result.selected_tuning_rung
    assert receipt.manifest["private_labels_accessed"] is False
    assert receipt.manifest["score_accessed"] is False
    assert receipt.manifest["output_domain_adapter"] == output_domain_adapter(
        PHYSICAL_TASK
    )
    assert receipt.manifest["physical_finalization_record"][
        "output_domain_adapter"
    ] == output_domain_adapter(PHYSICAL_TASK)

    final_oof = json.loads((profile_dir / "oof_predictions.json").read_text(encoding="utf-8"))
    assert final_oof["role"] == "jsmb_aopen_selected_public_oof"
    assert final_oof["closed_prediction_manifest_sha256"] == receipt.manifest_sha256
    assert final_oof["selected_public_evaluation"]["physical_record"][
        "test_predictions_computed"
    ] is False
    csv_lines = (bridge.output_dir / "submission.csv").read_text(encoding="utf-8").splitlines()
    assert csv_lines[0] == "id,EAP,HPL,MWS"
    assert len(csv_lines) == 4

    before = {
        path.name: path.read_bytes() for path in sorted(bridge.output_dir.iterdir())
    }
    resumed = run_aopen_profile(
        CONTEXT,
        0,
        profile_dir,
        public_evaluator=bridge.evaluate,
        evaluator_sha256=bridge.evaluator_sha256,
        finalizer=bridge.finalize,
        finalizer_sha256=bridge.finalizer_sha256,
        planner_mode="deterministic_mock",
    )
    assert resumed.resumed is True
    assert len(evaluate_calls) == 15
    assert len(refit_calls) == 1
    assert before == {
        path.name: path.read_bytes() for path in sorted(bridge.output_dir.iterdir())
    }


def test_finalizer_rejects_tampered_selected_oof_before_test_inference(
    tmp_path: Path, monkeypatch
):
    import src.jsmb_aopen_physical_bridge as bridge_module

    bridge = _bridge(tmp_path)
    candidate = compile_candidate(run_mock_planning(CONTEXT, 0), "anchor", 0)
    evaluation_request = PublicEvaluationRequest(
        task=CONTEXT,
        agent_seed=0,
        evaluation_index=0,
        candidate=candidate,
    )
    evaluation = bridge.evaluate(evaluation_request)
    tampered = copy.deepcopy(evaluation.oof_predictions)
    tampered["physical_record"]["test_predictions_computed"] = True
    selected = PublicEvaluation.success(
        metric_value=float(evaluation.metric_value),
        oof_predictions=tampered,
        costs=evaluation.costs,
    )
    request = FinalizationRequest(
        task=CONTEXT,
        agent_seed=0,
        selected_evaluation_index=0,
        selected_candidate=candidate,
        selected_public_evaluation=selected,
    )
    refit_calls = []
    real_refit = bridge_module.refit_public_candidate

    def recording_refit(**kwargs):
        refit_calls.append(True)
        return real_refit(**kwargs)

    monkeypatch.setattr(bridge_module, "refit_public_candidate", recording_refit)
    with pytest.raises(AOpenPhysicalBridgeError, match="hash is invalid"):
        bridge.finalize(request)
    assert refit_calls == []
    assert not bridge.output_dir.exists()


def test_repeated_finalizer_verifies_closed_bundle_without_a_second_refit(
    tmp_path: Path, monkeypatch
):
    import src.jsmb_aopen_physical_bridge as bridge_module

    bridge = _bridge(tmp_path)
    candidate = compile_candidate(run_mock_planning(CONTEXT, 0), "anchor", 0)
    evaluation = bridge.evaluate(PublicEvaluationRequest(CONTEXT, 0, 0, candidate))
    request = FinalizationRequest(CONTEXT, 0, 0, candidate, evaluation)
    refit_calls = []
    real_refit = bridge_module.refit_public_candidate

    def recording_refit(**kwargs):
        refit_calls.append(True)
        return real_refit(**kwargs)

    monkeypatch.setattr(bridge_module, "refit_public_candidate", recording_refit)
    first = bridge.finalize(request)
    closed_bytes = {
        path.name: path.read_bytes() for path in sorted(bridge.output_dir.iterdir())
    }
    second = bridge.finalize(request)
    assert len(refit_calls) == 1
    assert first.oof_predictions == second.oof_predictions
    assert first.costs == second.costs
    assert closed_bytes == {
        path.name: path.read_bytes() for path in sorted(bridge.output_dir.iterdir())
    }


def test_closed_bundle_tampering_is_detected(tmp_path: Path):
    bridge = _bridge(tmp_path)
    candidate = compile_candidate(run_mock_planning(CONTEXT, 0), "anchor", 0)
    evaluation = bridge.evaluate(
        PublicEvaluationRequest(CONTEXT, 0, 0, candidate)
    )
    bridge.finalize(
        FinalizationRequest(CONTEXT, 0, 0, candidate, evaluation)
    )
    (bridge.output_dir / "submission.csv").write_text(
        "id,EAP,HPL,MWS\nid-a,1,0,0\n", encoding="utf-8"
    )
    with pytest.raises(AOpenPhysicalBridgeError, match="artifact hash mismatch"):
        verify_finalization_bundle(bridge.output_dir)
