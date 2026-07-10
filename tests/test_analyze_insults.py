from __future__ import annotations

import numpy as np
import pytest

from src.analyze_insults import (
    class_stratified_samples,
    equivalence_spread,
    paired_column_metrics,
    placebo_audit,
)


def probabilities(y: np.ndarray, confidence: float) -> np.ndarray:
    positive = np.where(y == 1, confidence, 1.0 - confidence)
    return np.column_stack([1.0 - positive, positive])


def test_identical_control_is_equivalent_and_paired_delta_is_zero():
    y = np.asarray([0, 1] * 50)
    baseline = probabilities(y, 0.8)
    samples = class_stratified_samples(y, 200, 7)
    metrics = paired_column_metrics(y, baseline, baseline.copy(), samples)
    assert metrics["logloss_delta_vs_d0"] == pytest.approx(0.0)
    assert metrics["roc_auc_delta_vs_d0"] == pytest.approx(0.0)
    assert metrics["logloss_delta_ci95"] == pytest.approx([0.0, 0.0])

    result = equivalence_spread(
        y,
        {"D0": baseline, "D1": baseline.copy(), "D2": baseline.copy()},
        samples,
        0.005,
    )
    assert result["observed_logloss_spread"] == pytest.approx(0.0)
    assert result["decision"] == "equivalent_within_margin"


def test_large_control_difference_is_nonzero_beyond_margin():
    y = np.asarray([0, 1] * 100)
    strong = probabilities(y, 0.9)
    weak = probabilities(y, 0.55)
    samples = class_stratified_samples(y, 300, 11)
    result = equivalence_spread(
        y, {"D0": strong, "D1": weak}, samples, 0.005
    )
    assert result["observed_logloss_spread"] > 0.1
    assert result["bootstrap_ci95"][0] > 0.005
    assert result["decision"] == "nonzero_beyond_margin"


def test_placebo_audit_checks_every_row_and_seed():
    y = np.asarray([0, 1] * 10)
    proba = probabilities(y, 0.75)
    arrays = {
        (row, column, seed): proba.copy()
        for row in ["anchor", "tfidf"]
        for column in ["D0", "P0"]
        for seed in [0, 1]
    }
    result = placebo_audit(
        arrays, y, ["anchor", "tfidf"], [0, 1], "D0", "P0", 1e-12
    )
    assert result["passed"]
    assert len(result["records"]) == 4

    arrays[("tfidf", "P0", 1)][0] = [0.499, 0.501]
    with pytest.raises(RuntimeError, match="row-reorder placebo"):
        placebo_audit(
            arrays, y, ["anchor", "tfidf"], [0, 1], "D0", "P0", 1e-12
        )
