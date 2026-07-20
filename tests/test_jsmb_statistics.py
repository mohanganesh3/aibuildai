from __future__ import annotations

import dataclasses
import math

import pytest

from src.jsmb_statistics import (
    ARMS,
    CONFIRMATORY_TASKS,
    DEVELOPMENT_TASK,
    JSMB_TASKS,
    PRIMARY_EFFICIENCY,
    PRIMARY_PERFORMANCE,
    SEEDS,
    AnalysisRecord,
    FrozenReferenceFrame,
    RunObservation,
    StatisticsError,
    TaskReference,
    analyze_jsmb,
    exact_paired_sign_flip,
    holm_adjust,
    normalized_gain,
    spearman_rank_correlation,
)


FROZEN_AT = "2026-07-13T00:00:00Z"
CLOSED_AT = "2026-07-14T00:00:00Z"
PROTOCOL_HASH = "a" * 64


def reference(task_id: str) -> TaskReference:
    maximize = task_id in {
        "aerial-cactus-identification",
        "jigsaw-toxic-comment-classification-challenge",
        "text-normalization-challenge-english-language",
        "text-normalization-challenge-russian-language",
    }
    metric_names = {
        "aerial-cactus-identification": "roc_auc",
        "denoising-dirty-documents": "rmse",
        "jigsaw-toxic-comment-classification-challenge": "mean_columnwise_roc_auc",
        "leaf-classification": "multiclass_log_loss",
        "nomad2018-predict-transparent-conductors": "mean_columnwise_rmsle",
        DEVELOPMENT_TASK: "multiclass_log_loss",
        "text-normalization-challenge-english-language": "token_accuracy",
        "text-normalization-challenge-russian-language": "token_accuracy",
    }
    return TaskReference.create(
        task_id=task_id,
        metric_name=metric_names[task_id],
        metric_direction="maximize" if maximize else "minimize",
        median_score=0.5 if maximize else 1.0,
        gold_score=0.9 if maximize else 0.5,
    )


def frame() -> FrozenReferenceFrame:
    return FrozenReferenceFrame.create(
        frozen_at=FROZEN_AT,
        protocol_sha256=PROTOCOL_HASH,
        references=[reference(task_id) for task_id in reversed(JSMB_TASKS)],
    )


def score(task_id: str, arm: str, seed: int, *, public: bool) -> float:
    maximize = reference(task_id).metric_direction == "maximize"
    progress = {"B0": 0.00, "M": 0.05, "D": 0.03, "SEQ": 0.08, "JOINT": 0.10}[arm]
    # The paired seed term cancels in system comparisons but still produces
    # distinct runs and rankings.
    seed_term = seed * 0.002
    public_offset = 0.001 if public else 0.0
    if maximize:
        return 0.60 + progress + seed_term + public_offset
    return 0.90 - progress - seed_term - public_offset


def observations() -> list[RunObservation]:
    records = []
    compute = {"B0": 40.0, "M": 75.0, "D": 60.0, "SEQ": 100.0, "JOINT": 70.0}
    for task_id in JSMB_TASKS:
        for seed in SEEDS:
            for arm in ARMS:
                records.append(
                    RunObservation.create(
                        task_id=task_id,
                        seed=seed,
                        arm=arm,
                        public_score=score(task_id, arm, seed, public=True),
                        private_score=score(task_id, arm, seed, public=False),
                        regret_adjusted_compute=compute[arm],
                        closed_at=CLOSED_AT,
                    )
                )
    return records


def comparison(payload: dict, comparison_id: str) -> dict:
    return next(
        item for item in payload["comparisons"] if item["comparison_id"] == comparison_id
    )


def test_normalized_gain_obeys_metric_direction_and_frozen_scale():
    maximize = reference("aerial-cactus-identification")
    minimize = reference("leaf-classification")
    assert normalized_gain(
        system_score=0.7, baseline_score=0.6, reference=maximize
    ) == pytest.approx(0.25)
    assert normalized_gain(
        system_score=0.7, baseline_score=0.9, reference=minimize
    ) == pytest.approx(0.4)
    assert normalized_gain(
        system_score=0.5, baseline_score=0.6, reference=maximize
    ) < 0


def test_complete_analysis_has_only_two_corrected_tests_and_excludes_spooky():
    result = analyze_jsmb(
        observations(),
        reference_frame=frame(),
        bootstrap_replicates=250,
        bootstrap_seed=17,
    )
    result.validate()
    payload = result.to_dict()

    assert payload["input_observation_count"] == 8 * 3 * 5 == 120
    assert len(payload["normalized_gains"]) == 120
    assert all(
        item["normalized_gain"] == 0.0
        for item in payload["normalized_gains"]
        if item["arm"] == "B0"
    )
    assert {item["comparison_id"] for item in payload["comparisons"]} == {
        PRIMARY_PERFORMANCE,
        PRIMARY_EFFICIENCY,
    }

    for item in payload["comparisons"]:
        assert len(item["raw_task_deltas"]) == 7
        assert len(item["raw_seed_deltas"]) == 7
        assert DEVELOPMENT_TASK not in {
            delta["task_id"] for delta in item["raw_task_deltas"]
        }
        assert item["exact_sign_flip"]["enumerations"] == 128
        assert item["exact_sign_flip"]["exact_p_value"] == pytest.approx(1 / 128)
        assert item["holm_adjusted_p_value"] == pytest.approx(2 / 128)
        assert item["win_tie_loss"]["win_count"] == 7
        assert item["win_tie_loss"]["loss_count"] == 0
        assert item["hypothesis_verdict"] == "directional_hypothesis_supported"
        assert item["hierarchical_bootstrap"]["descriptive_only"] is True

    performance = comparison(payload, PRIMARY_PERFORMANCE)
    efficiency = comparison(payload, PRIMARY_EFFICIENCY)
    assert performance["task_unit_mean_delta"] > 0
    assert efficiency["task_unit_mean_delta"] == pytest.approx(0.30)
    rank = payload["public_private_rank_correlation"]
    assert rank["descriptive_only"] is True
    assert len(rank["tasks"]) == 8
    assert rank["confirmatory_defined_task_count"] == 7
    assert payload["development_overlap_excluded_from_inference"] is True
    assert "superiority" in payload["inference_note"]


def test_analysis_is_deterministic_and_input_order_independent():
    records = observations()
    ordinary = analyze_jsmb(
        records,
        reference_frame=frame(),
        bootstrap_replicates=100,
        bootstrap_seed=9,
    )
    reversed_order = analyze_jsmb(
        reversed(records),
        reference_frame=frame(),
        bootstrap_replicates=100,
        bootstrap_seed=9,
    )
    other_bootstrap_seed = analyze_jsmb(
        records,
        reference_frame=frame(),
        bootstrap_replicates=100,
        bootstrap_seed=10,
    )
    assert ordinary.analysis_sha256 == reversed_order.analysis_sha256
    assert ordinary.canonical_payload == reversed_order.canonical_payload
    assert ordinary.analysis_sha256 != other_bootstrap_seed.analysis_sha256


def test_spooky_outcome_changes_evidence_hash_but_not_confirmatory_inference():
    original_records = observations()
    changed_records = list(original_records)
    index = next(
        index
        for index, item in enumerate(changed_records)
        if item.key == (DEVELOPMENT_TASK, 0, "JOINT")
    )
    previous = changed_records[index]
    changed_records[index] = RunObservation.create(
        task_id=previous.task_id,
        seed=previous.seed,
        arm=previous.arm,
        public_score=10_000.0,
        private_score=-10_000.0,
        regret_adjusted_compute=previous.regret_adjusted_compute,
        closed_at=previous.closed_at,
    )
    first = analyze_jsmb(
        original_records, reference_frame=frame(), bootstrap_replicates=50
    )
    second = analyze_jsmb(
        changed_records, reference_frame=frame(), bootstrap_replicates=50
    )
    assert first.analysis_sha256 != second.analysis_sha256
    assert first.to_dict()["comparisons"] == second.to_dict()["comparisons"]


def test_exact_sign_flip_enumerates_all_signs_and_holm_family_is_locked():
    test = exact_paired_sign_flip([1.0] * 7)
    assert test == {
        "alternative": "greater",
        "observed_mean_delta": 1.0,
        "enumerations": 128,
        "exceedances": 1,
        "exact_p_value": 1 / 128,
    }
    zeros = exact_paired_sign_flip([0.0] * 7)
    assert zeros["exact_p_value"] == 1.0
    adjusted = holm_adjust(
        {PRIMARY_PERFORMANCE: 0.02, PRIMARY_EFFICIENCY: 0.03}
    )
    assert adjusted[PRIMARY_PERFORMANCE] == pytest.approx(0.04)
    assert adjusted[PRIMARY_EFFICIENCY] == pytest.approx(0.04)
    with pytest.raises(StatisticsError, match="exactly the two"):
        holm_adjust({PRIMARY_PERFORMANCE: 0.02})
    with pytest.raises(StatisticsError, match="exactly seven"):
        exact_paired_sign_flip([1.0] * 6)


def test_spearman_is_tie_aware_and_reports_constant_rank_as_undefined():
    assert spearman_rank_correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman_rank_correlation([1, 1, 2, 2], [1, 1, 3, 3]) == pytest.approx(
        1.0
    )
    assert spearman_rank_correlation([1, 1, 1], [1, 2, 3]) is None


def test_missing_duplicate_or_out_of_frame_observations_fail_closed():
    records = observations()
    with pytest.raises(StatisticsError, match="duplicate"):
        analyze_jsmb(
            [*records, records[0]],
            reference_frame=frame(),
            bootstrap_replicates=10,
        )
    with pytest.raises(StatisticsError, match="exact preregistered 120"):
        analyze_jsmb(
            records[:-1], reference_frame=frame(), bootstrap_replicates=10
        )
    with pytest.raises(StatisticsError, match="task replacement"):
        RunObservation.create(
            task_id="replacement-after-seeing-results",
            seed=0,
            arm="B0",
            public_score=0.5,
            private_score=0.5,
            regret_adjusted_compute=1,
            closed_at=CLOSED_AT,
        )


def test_nonfinite_scores_fail_and_zero_efficiency_denominator_is_missing_not_imputed():
    with pytest.raises(StatisticsError, match="finite"):
        RunObservation.create(
            task_id=JSMB_TASKS[0],
            seed=0,
            arm="B0",
            public_score=math.nan,
            private_score=0.5,
            regret_adjusted_compute=1,
            closed_at=CLOSED_AT,
        )

    records = observations()
    index = next(
        index for index, item in enumerate(records) if item.key == (JSMB_TASKS[0], 0, "SEQ")
    )
    old = records[index]
    records[index] = RunObservation.create(
        task_id=old.task_id,
        seed=old.seed,
        arm=old.arm,
        public_score=old.public_score,
        private_score=old.private_score,
        regret_adjusted_compute=0,
        closed_at=old.closed_at,
    )
    payload = analyze_jsmb(
        records, reference_frame=frame(), bootstrap_replicates=10
    ).to_dict()
    efficiency = comparison(payload, PRIMARY_EFFICIENCY)
    first_task = next(
        row
        for row in efficiency["raw_seed_deltas"]
        if row["task_id"] == JSMB_TASKS[0]
    )
    assert first_task["pair_count"] == 2
    assert first_task["missing_seeds"] == [0]


def test_one_failed_joint_run_stays_in_120_denominator_without_score_imputation():
    records = observations()
    task_id = CONFIRMATORY_TASKS[0]
    index = next(
        index
        for index, item in enumerate(records)
        if item.key == (task_id, 0, "JOINT")
    )
    old = records[index]
    records[index] = RunObservation.create(
        task_id=old.task_id,
        seed=old.seed,
        arm=old.arm,
        public_score=None,
        private_score=None,
        regret_adjusted_compute=old.regret_adjusted_compute,
        closed_at=old.closed_at,
        status="failed",
        failure_class="training_failed",
    )
    payload = analyze_jsmb(
        records, reference_frame=frame(), bootstrap_replicates=25
    ).to_dict()
    assert payload["input_observation_count"] == 120
    assert payload["failure_policy"]["status_counts"] == {
        "complete": 119,
        "failed": 1,
        "censored": 0,
    }
    missing_gain = next(
        row
        for row in payload["normalized_gains"]
        if (row["task_id"], row["seed"], row["arm"]) == (task_id, 0, "JOINT")
    )
    assert missing_gain["private_score"] is None
    assert missing_gain["normalized_gain"] is None
    performance = comparison(payload, PRIMARY_PERFORMANCE)
    task_pairs = next(
        row for row in performance["raw_seed_deltas"] if row["task_id"] == task_id
    )
    assert task_pairs["pair_count"] == 2
    assert task_pairs["missing_seeds"] == [0]
    assert performance["exact_sign_flip"]["evaluable"] is True


def test_zero_valid_pairs_for_one_task_makes_claim_not_evaluable_without_aborting():
    records = observations()
    task_id = CONFIRMATORY_TASKS[0]
    for seed in SEEDS:
        index = next(
            index
            for index, item in enumerate(records)
            if item.key == (task_id, seed, "JOINT")
        )
        old = records[index]
        records[index] = RunObservation.create(
            task_id=old.task_id,
            seed=old.seed,
            arm=old.arm,
            public_score=None,
            private_score=None,
            regret_adjusted_compute=old.regret_adjusted_compute,
            closed_at=old.closed_at,
            status="censored",
            failure_class="budget_exhausted",
        )
    payload = analyze_jsmb(
        records, reference_frame=frame(), bootstrap_replicates=25
    ).to_dict()
    performance = comparison(payload, PRIMARY_PERFORMANCE)
    assert performance["task_unit_mean_delta"] is None
    assert performance["exact_sign_flip"]["exact_p_value"] == 1.0
    assert performance["exact_sign_flip"]["missing_task_ids"] == [task_id]
    assert performance["holm_adjusted_p_value"] == 1.0
    assert performance["hypothesis_verdict"] == (
        "directional_hypothesis_not_evaluable_missing_pairs"
    )


def test_failed_b0_is_not_zero_imputed_and_does_not_censor_joint_minus_m():
    records = observations()
    task_id = CONFIRMATORY_TASKS[0]
    for seed in SEEDS:
        index = next(
            index
            for index, item in enumerate(records)
            if item.key == (task_id, seed, "B0")
        )
        old = records[index]
        records[index] = RunObservation.create(
            task_id=old.task_id,
            seed=old.seed,
            arm=old.arm,
            public_score=None,
            private_score=None,
            regret_adjusted_compute=old.regret_adjusted_compute,
            closed_at=old.closed_at,
            status="censored",
            failure_class="released_baseline_budget_exhausted",
        )
    payload = analyze_jsmb(
        records, reference_frame=frame(), bootstrap_replicates=25
    ).to_dict()
    data_effect = payload["paired_score_effects"]["D_MINUS_B0"]
    missing_task = next(
        row for row in data_effect["task_results"] if row["task_id"] == task_id
    )
    assert missing_task["pair_count"] == 0
    assert missing_task["mean_paired_delta"] is None
    assert data_effect["evaluable_task_count"] == 6
    assert data_effect["macro_mean_delta"] is None
    # JOINT-M is paired directly and remains confirmatory despite unavailable B0.
    performance = comparison(payload, PRIMARY_PERFORMANCE)
    assert performance["exact_sign_flip"]["evaluable"] is True
    joint_m = payload["paired_score_effects"]["JOINT_MINUS_M"]
    assert joint_m["evaluable_task_count"] == 7


def test_references_are_exact_hash_bound_and_frozen_before_runs():
    frozen = frame()
    frozen.validate()
    with pytest.raises(StatisticsError, match="hash is invalid"):
        dataclasses.replace(frozen, frame_sha256="0" * 64).validate()
    with pytest.raises(StatisticsError, match="gold threshold"):
        TaskReference.create(
            task_id="aerial-cactus-identification",
            metric_name="roc_auc",
            metric_direction="maximize",
            median_score=0.9,
            gold_score=0.5,
        )
    late = FrozenReferenceFrame.create(
        frozen_at="2026-07-15T00:00:00Z",
        protocol_sha256=PROTOCOL_HASH,
        references=[reference(task_id) for task_id in JSMB_TASKS],
    )
    with pytest.raises(StatisticsError, match="not frozen before"):
        analyze_jsmb(observations(), reference_frame=late, bootstrap_replicates=10)


def test_tampered_observation_and_analysis_record_are_rejected():
    records = observations()
    records[0] = dataclasses.replace(records[0], private_score=999.0)
    with pytest.raises(StatisticsError, match="observation hash"):
        analyze_jsmb(records, reference_frame=frame(), bootstrap_replicates=10)

    result = analyze_jsmb(
        observations(), reference_frame=frame(), bootstrap_replicates=10
    )
    tampered_hash = dataclasses.replace(result, analysis_sha256="0" * 64)
    with pytest.raises(StatisticsError, match="analysis record hash"):
        tampered_hash.validate()
    noncanonical = AnalysisRecord(
        canonical_payload=b'{"b":2, "a":1}',
        analysis_sha256="f" * 64,
    )
    with pytest.raises(StatisticsError):
        noncanonical.validate()
