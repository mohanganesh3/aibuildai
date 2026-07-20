from __future__ import annotations

from dataclasses import replace

import pytest

from src.jsmb_checkpoint import (
    CheckpointDescriptor,
    CheckpointError,
    EquivalenceTrial,
    WarmStartTarget,
    assess_checkpoint_compatibility,
    evaluate_checkpoint_equivalence,
)


H = "a" * 64


def descriptor():
    return CheckpointDescriptor(
        checkpoint_id="checkpoint_1",
        task_id="task_1",
        algorithm_id="algorithm_1",
        data_state_id="data_original",
        model_family="linear",
        checkpoint_format="joblib-v1",
        checkpoint_sha256=H,
        code_sha256=H,
        config_sha256=H,
        feature_schema_sha256=H,
        output_schema_sha256=H,
        capabilities=("partial_fit",),
    )


def target():
    source = descriptor()
    return WarmStartTarget(
        task_id=source.task_id,
        algorithm_id=source.algorithm_id,
        data_state_id="data_augmented",
        model_family=source.model_family,
        checkpoint_format=source.checkpoint_format,
        code_sha256=source.code_sha256,
        config_sha256=source.config_sha256,
        feature_schema_sha256=source.feature_schema_sha256,
        output_schema_sha256=source.output_schema_sha256,
        required_capability="partial_fit",
    )


def test_checkpoint_gate_allows_only_exact_capability_contract():
    allowed = assess_checkpoint_compatibility(descriptor(), target())
    assert allowed.allowed and allowed.action == "warm_start"
    blocked = assess_checkpoint_compatibility(
        descriptor(), replace(target(), feature_schema_sha256="b" * 64)
    )
    assert not blocked.allowed
    assert blocked.action == "retrain_from_scratch"
    assert "feature_schema_mismatch" in blocked.reason


def trials(*, good=True):
    rows = []
    for task_index in range(2):
        for seed in range(3):
            scratch = 0.5 + 0.01 * seed
            warm = scratch + (0.05 if good else 0.2)
            rows.append(
                EquivalenceTrial(
                    task_id=f"task_{task_index}",
                    seed=seed,
                    scratch_normalized_score=scratch,
                    warm_normalized_score=warm,
                    scratch_compute_s=100.0,
                    warm_compute_s=70.0 if good else 95.0,
                    compatibility_sha256=H,
                )
            )
    return rows


def test_equivalence_support_requires_two_tasks_performance_and_saving():
    passing = evaluate_checkpoint_equivalence(trials())
    assert passing.supported
    assert len(passing.task_results) == 2
    assert all(result.equivalent and result.saves_compute for result in passing.task_results)

    failing = evaluate_checkpoint_equivalence(trials(good=False))
    assert not failing.supported
    assert "unsupported" in failing.conclusion


def test_equivalence_rejects_duplicate_task_seed():
    duplicate = trials()[:1] * 2
    with pytest.raises(CheckpointError, match="duplicated"):
        evaluate_checkpoint_equivalence(duplicate)
