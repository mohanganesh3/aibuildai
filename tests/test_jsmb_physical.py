from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.jsmb_aopen import TaskContext, compile_candidate, run_mock_planning
from src.jsmb_physical import (
    InMemoryPublicData,
    OUTPUT_DOMAIN_ADAPTER_ID,
    PhysicalExecutionError,
    PhysicalTask,
    PublicFold,
    PublicPredictionData,
    PublicTrainingData,
    apply_output_domain_adapter,
    evaluate_public_candidate,
    execute_candidates,
    output_domain_adapter,
    prediction_bytes,
    prediction_sha256,
    refit_public_candidate,
)


def _folds(n_rows: int, fold_count: int = 3) -> tuple[PublicFold, ...]:
    """Contiguous, exhaustive validation folds with exact complements."""

    chunks = [tuple(range(start, n_rows, fold_count)) for start in range(fold_count)]
    universe = set(range(n_rows))
    return tuple(
        PublicFold(
            fold_id=f"fold-{index}",
            train_indices=tuple(sorted(universe - set(valid))),
            validation_indices=valid,
        )
        for index, valid in enumerate(chunks)
    )


def _compiled(
    *,
    task_id: str,
    modality: str,
    target_kind: str,
    metric: str,
    direction: str,
    candidate_id: str = "anchor",
    rungs: tuple[int, ...] = (0,),
):
    context = TaskContext(task_id, modality, target_kind, metric, direction)
    plan = run_mock_planning(context, 0)
    return tuple(compile_candidate(plan, candidate_id, rung) for rung in rungs)


def _data(train_inputs, train_targets, test_inputs, *, fold_count: int = 3):
    return InMemoryPublicData(
        train_inputs=train_inputs,
        train_targets=train_targets,
        test_inputs=test_inputs,
        test_ids=tuple(f"test-{index}" for index in range(len(test_inputs))),
        folds=_folds(len(train_inputs), fold_count),
    )


def _assert_common(result, n_train: int, n_test: int) -> None:
    assert result.oof_predictions.shape[0] == n_train
    assert result.test_predictions.shape[0] == n_test
    assert result.oof_sha256 == prediction_sha256(result.oof_predictions)
    assert result.test_sha256 == prediction_sha256(result.test_predictions)
    assert hashlib.sha256(result.scientific_bytes()).hexdigest() == result.scientific_record_sha256
    assert result.resources.gpu_s == 0.0
    assert result.final_refit_resources.gpu_s == 0.0
    assert result.resources.wall_s >= 0.0
    assert result.resources.process_cpu_s >= 0.0
    assert result.resources.peak_rss_mb > 0.0
    assert result.scientific_payload()["selection_data_role"] == "public_validation_only"
    assert result.scientific_payload()["final_refit_scope"] == "all_public_training_rows"
    assert all(item["test_predictions_computed"] is False for item in result.tuning_history)


def test_binary_image_feature_execution_uses_aligned_probabilities_and_cpu_resources():
    values = np.asarray([0.0, 1.0] * 6, dtype=float)
    images = np.stack([np.full((3, 3, 1), value) for value in values])
    targets = np.asarray([0, 1] * 6)
    test = np.stack(
        [np.full((3, 3, 1), 0.1), np.full((3, 3, 1), 0.9)]
    )
    task = PhysicalTask(
        "aerial-cactus-identification",
        "binary",
        "roc_auc",
        "maximize",
        class_labels=(0, 1),
    )
    result = execute_candidates(
        task=task,
        data=_data(images, targets, test),
        candidates=_compiled(
            task_id=task.task_id,
            modality="image_feature_classification",
            target_kind="classification",
            metric="roc_auc",
            direction="maximize",
        ),
        seed=123,
        threads=1,
    )

    _assert_common(result, 12, 2)
    assert result.oof_predictions.shape == (12, 2)
    assert result.test_predictions.shape == (2, 2)
    np.testing.assert_allclose(result.oof_predictions.sum(axis=1), 1.0)
    assert 0.0 <= result.selected_validation_metric <= 1.0


def test_multiclass_text_execution_reorders_model_classes_to_frozen_order():
    labels = np.asarray([0, 1, 2] * 4)
    vocabulary = {0: "raven night poe", 1: "castle moon shelley", 2: "ghost tale lovecraft"}
    texts = [vocabulary[int(label)] + f" sample{index}" for index, label in enumerate(labels)]
    task = PhysicalTask(
        "spooky-author-identification",
        "multiclass",
        "multiclass_log_loss",
        "minimize",
        class_labels=(2, 0, 1),
    )
    result = execute_candidates(
        task=task,
        data=_data(texts, labels, ["raven night", "castle moon", "ghost tale"]),
        candidates=_compiled(
            task_id=task.task_id,
            modality="text_classification",
            target_kind="classification",
            metric="multiclass_log_loss",
            direction="minimize",
        ),
        seed=7,
        threads=1,
    )

    _assert_common(result, 12, 3)
    assert result.test_predictions.shape == (3, 3)
    np.testing.assert_allclose(result.test_predictions.sum(axis=1), 1.0)
    # sklearn's native order is (0, 1, 2); the frozen task order is (2, 0, 1).
    predicted_labels = np.asarray(task.class_labels)[np.argmax(result.test_predictions, axis=1)]
    np.testing.assert_array_equal(predicted_labels, np.asarray([0, 1, 2]))


def test_multilabel_text_execution_fits_one_independent_probability_head_per_target():
    patterns = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]] * 3)
    texts = [
        f"{'alpha' if row[0] else 'quiet'} {'beta' if row[1] else 'plain'} row{index}"
        for index, row in enumerate(patterns)
    ]
    task = PhysicalTask(
        "jigsaw-toxic-comment-classification-challenge",
        "multilabel",
        "mean_columnwise_roc_auc",
        "maximize",
        target_names=("toxic", "insult"),
    )
    result = execute_candidates(
        task=task,
        data=_data(texts, patterns, ["alpha plain", "quiet beta"]),
        candidates=_compiled(
            task_id=task.task_id,
            modality="text_classification",
            target_kind="classification",
            metric="mean_columnwise_roc_auc",
            direction="maximize",
        ),
        seed=5,
        threads=1,
    )

    _assert_common(result, 12, 2)
    assert result.oof_predictions.shape == (12, 2)
    assert result.test_predictions.shape == (2, 2)
    assert np.logical_and(result.test_predictions >= 0, result.test_predictions <= 1).all()
    assert 0.0 <= result.selected_validation_metric <= 1.0


@pytest.mark.parametrize(
    ("targets", "target_names", "metric", "expected_shape"),
    [
        (np.asarray([1.0, 2.0, 3.0, 4.0] * 3), (), "rmse", (3, 1)),
        (
            np.asarray([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]] * 3),
            ("formation_energy", "bandgap_energy"),
            "mean_columnwise_rmsle",
            (3, 2),
        ),
    ],
)
def test_tabular_regression_supports_single_and_independent_multioutput_heads(
    targets, target_names, metric, expected_shape
):
    features = np.asarray(
        [[float(index % 4), float((index * 3) % 5), float(index)] for index in range(12)]
    )
    task = PhysicalTask(
        "nomad2018-predict-transparent-conductors",
        "regression",
        metric,
        "minimize",
        target_names=target_names,
    )
    result = execute_candidates(
        task=task,
        data=_data(features, targets, features[:3] + 0.25),
        candidates=_compiled(
            task_id=task.task_id,
            modality="tabular",
            target_kind="regression",
            metric="rmsle",
            direction="minimize",
        ),
        seed=19,
        threads=1,
    )

    _assert_common(result, 12, 3)
    assert result.test_predictions.shape == expected_shape
    assert np.isfinite(result.test_predictions).all()
    assert result.selected_validation_metric >= 0.0


def test_image_denoising_execution_preserves_tensor_shape_and_rmse_contract():
    images = np.stack(
        [np.arange(16, dtype=float).reshape(4, 4) + float(index) for index in range(6)]
    )
    targets = images.copy()
    task = PhysicalTask(
        "denoising-dirty-documents", "denoising", "rmse", "minimize"
    )
    result = execute_candidates(
        task=task,
        data=_data(images, targets, images[:2], fold_count=3),
        candidates=_compiled(
            task_id=task.task_id,
            modality="image_denoising",
            target_kind="regression",
            metric="rmse",
            direction="minimize",
        ),
        seed=0,
        threads=1,
    )

    _assert_common(result, 6, 2)
    assert result.oof_predictions.shape == images.shape
    assert result.test_predictions.shape == images[:2].shape
    assert result.selected_validation_metric == pytest.approx(0.0)


def test_token_normalization_execution_scores_exact_token_accuracy():
    inputs = ["Alpha", "BETA", "gamma", "Delta", "EPS", "zeta"]
    targets = list(inputs)
    task = PhysicalTask(
        "text-normalization-challenge-english-language",
        "token",
        "token_accuracy",
        "maximize",
    )
    result = execute_candidates(
        task=task,
        data=_data(inputs, targets, ["Theta", "9.0"], fold_count=3),
        candidates=_compiled(
            task_id=task.task_id,
            modality="token_normalization",
            target_kind="sequence",
            metric="sentence_accuracy",
            direction="maximize",
        ),
        seed=11,
        threads=1,
    )

    _assert_common(result, 6, 2)
    np.testing.assert_array_equal(result.test_predictions, np.asarray(["Theta", "9.0"]))
    assert result.selected_validation_metric == pytest.approx(1.0)


def test_tuning_uses_oof_validation_only_and_refits_selected_rung_once_after_selection():
    labels = np.asarray([0, 1, 2] * 4)
    texts = [f"class{label} signal class{label} sample{index}" for index, label in enumerate(labels)]
    task = PhysicalTask(
        "spooky-author-identification",
        "multiclass",
        "multiclass_log_loss",
        "minimize",
        class_labels=(0, 1, 2),
    )
    result = execute_candidates(
        task=task,
        data=_data(texts, labels, ["class0 signal", "class2 signal"]),
        candidates=_compiled(
            task_id=task.task_id,
            modality="text_classification",
            target_kind="classification",
            metric="multiclass_log_loss",
            direction="minimize",
            rungs=(0, 1, 2),
        ),
        seed=31,
        threads=1,
    )

    assert len(result.tuning_history) == 3
    best = min(
        result.tuning_history,
        key=lambda item: (item["validation_metric"], item["tuning_rung"]),
    )
    assert result.selected_rung == best["tuning_rung"]
    assert result.selected_validation_metric == best["validation_metric"]
    assert result.oof_sha256 == best["oof_sha256"]
    assert all(item["selection_data_role"] == "public_validation_only" for item in result.tuning_history)
    assert all(item["test_predictions_computed"] is False for item in result.tuning_history)


def test_pathlike_values_private_roles_and_invalid_fold_partitions_fail_closed():
    task = PhysicalTask("task", "regression", "rmse", "minimize")
    candidate = _compiled(
        task_id="task",
        modality="tabular",
        target_kind="regression",
        metric="rmsle",
        direction="minimize",
    )
    base = _data(np.arange(12, dtype=float).reshape(6, 2), np.arange(6, dtype=float), [[1, 2]])

    with pytest.raises(PhysicalExecutionError, match="path-like"):
        execute_candidates(
            task=task,
            data=replace(base, train_inputs=[Path("/private/forbidden")] * 6),
            candidates=candidate,
            seed=0,
        )
    with pytest.raises(PhysicalExecutionError, match="public in-memory"):
        execute_candidates(
            task=task,
            data=replace(base, role="private_test"),
            candidates=candidate,
            seed=0,
        )
    invalid_folds = (
        PublicFold("a", (1, 2, 3, 4, 5), (0,)),
        PublicFold("b", (0, 2, 3, 4, 5), (1,)),
    )
    with pytest.raises(PhysicalExecutionError, match="cover each row exactly once"):
        execute_candidates(
            task=task,
            data=replace(base, folds=invalid_folds),
            candidates=candidate,
            seed=0,
        )


def _bad_prediction_source(expression: str) -> str:
    return f'''from __future__ import annotations
import numpy as np

def fit_model(train_inputs, train_targets, *, seed, threads):
    return {{"seed": seed}}

def predict_model(model, inputs):
    return {expression}
'''


def test_metric_driven_output_domain_adapter_clips_only_rmsle_family() -> None:
    values = np.asarray([[-2.5, 1.25], [-0.0, 3.0]], dtype=np.float64)
    rmsle_task = PhysicalTask(
        "arbitrary-regression-task",
        "regression",
        "mean_columnwise_rmsle",
        "minimize",
        target_names=("a", "b"),
    )
    rmse_task = PhysicalTask(
        "arbitrary-regression-task",
        "regression",
        "rmse",
        "minimize",
        target_names=("a", "b"),
    )

    adapter = output_domain_adapter(rmsle_task)
    assert adapter == {
        "adapter_id": OUTPUT_DOMAIN_ADAPTER_ID,
        "selection": {
            "family": "regression",
            "metric_name": "mean_columnwise_rmsle",
        },
        "finite_required": True,
        "transform": "clip_lower_bound",
        "lower_bound": 0.0,
        "upper_bound": None,
    }
    np.testing.assert_array_equal(
        apply_output_domain_adapter(rmsle_task, values),
        np.asarray([[0.0, 1.25], [0.0, 3.0]], dtype=np.float64),
    )
    unchanged = apply_output_domain_adapter(rmse_task, values)
    assert unchanged is values
    np.testing.assert_array_equal(unchanged, values)
    assert output_domain_adapter(rmse_task)["transform"] == "identity"
    with pytest.raises(PhysicalExecutionError, match="nonfinite"):
        apply_output_domain_adapter(rmsle_task, np.asarray([[np.nan, 1.0]]))


@pytest.mark.parametrize(
    ("metric", "expected"),
    (
        ("rmsle", 0.0),
        ("rmse", -2.0),
    ),
)
def test_output_domain_is_identical_for_oof_refit_inference_and_submission(
    metric: str, expected: float
) -> None:
    task = PhysicalTask("metric-domain-fixture", "regression", metric, "minimize")
    base = _compiled(
        task_id=task.task_id,
        modality="tabular",
        target_kind="regression",
        metric="rmsle",
        direction="minimize",
    )[0]
    candidate = replace(
        base,
        plugin_source=_bad_prediction_source("np.full(len(inputs), -2.0)"),
    )
    features = np.arange(24, dtype=float).reshape(12, 2)
    targets = np.arange(12, dtype=float)
    training = PublicTrainingData(features, targets, _folds(len(features)))
    prediction = PublicPredictionData(
        features[:3],
        ("test-0", "test-1", "test-2"),
        "id",
        ("target",),
    )

    evaluation = evaluate_public_candidate(
        task=task,
        data=training,
        candidate=candidate,
        seed=41,
        threads=1,
    )
    finalization = refit_public_candidate(
        task=task,
        training=training,
        prediction=prediction,
        candidate=candidate,
        seed=41,
        threads=1,
    )

    np.testing.assert_array_equal(
        evaluation.oof_predictions,
        np.full((len(features), 1), expected, dtype=np.float64),
    )
    np.testing.assert_array_equal(
        finalization.test_predictions,
        np.full((3, 1), expected, dtype=np.float64),
    )
    assert [row[1] for row in finalization.submission["rows"]] == [expected] * 3
    expected_adapter = output_domain_adapter(task)
    assert evaluation.scientific_payload()["output_domain_adapter"] == expected_adapter
    assert finalization.scientific_payload()["output_domain_adapter"] == expected_adapter


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("np.full((len(inputs), 2), np.nan)", "nonfinite"),
        ("np.full((len(inputs) + 1, 2), 0.5)", "shape is malformed"),
    ],
)
def test_audited_but_nonfinite_or_malformed_predictions_are_rejected(expression, message):
    candidates = _compiled(
        task_id="binary",
        modality="tabular",
        target_kind="classification",
        metric="roc_auc",
        direction="maximize",
    )
    candidate = replace(candidates[0], plugin_source=_bad_prediction_source(expression))
    task = PhysicalTask(
        "binary", "binary", "roc_auc", "maximize", class_labels=(0, 1)
    )
    features = np.arange(24, dtype=float).reshape(12, 2)
    targets = np.asarray([0, 1] * 6)

    with pytest.raises(PhysicalExecutionError, match=message):
        execute_candidates(
            task=task,
            data=_data(features, targets, features[:2]),
            candidates=(candidate,),
            seed=0,
        )


def test_execution_time_reaudit_rejects_malicious_source_before_any_fit():
    candidate = _compiled(
        task_id="task",
        modality="tabular",
        target_kind="regression",
        metric="rmsle",
        direction="minimize",
    )[0]
    malicious = replace(
        candidate,
        plugin_source='''from __future__ import annotations
import os

def fit_model(train_inputs, train_targets, *, seed, threads):
    return os.listdir("/")

def predict_model(model, inputs):
    return model
''',
    )
    task = PhysicalTask("task", "regression", "rmse", "minimize")
    features = np.arange(24, dtype=float).reshape(12, 2)

    with pytest.raises(PhysicalExecutionError, match="execution-time source audit"):
        execute_candidates(
            task=task,
            data=_data(features, np.arange(12, dtype=float), features[:2]),
            candidates=(malicious,),
            seed=0,
        )


def test_identical_replay_is_byte_exact_except_explicitly_separate_resource_timings():
    images = np.stack(
        [np.arange(9, dtype=float).reshape(3, 3) + index for index in range(6)]
    )
    task = PhysicalTask("denoise", "denoising", "rmse", "minimize")
    candidate = _compiled(
        task_id="denoise",
        modality="image_denoising",
        target_kind="regression",
        metric="rmse",
        direction="minimize",
    )
    data = _data(images, images.copy(), images[:2])

    first = execute_candidates(task=task, data=data, candidates=candidate, seed=42)
    second = execute_candidates(task=task, data=data, candidates=candidate, seed=42)

    assert first.scientific_bytes() == second.scientific_bytes()
    assert first.scientific_record_sha256 == second.scientific_record_sha256
    assert prediction_bytes(first.oof_predictions) == prediction_bytes(second.oof_predictions)
    assert prediction_bytes(first.test_predictions) == prediction_bytes(second.test_predictions)
    # Timings/RSS are measured evidence and deliberately excluded from replay bytes.
    assert "resources" not in first.scientific_payload()
    assert "resources" in first.to_dict()
