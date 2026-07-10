from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import analyze


def test_exact_additive_matrix_is_recovered_and_loocv_predicts_it():
    rows = ["anchor", "r1", "r2"]
    columns = ["D0_baseline", "D1", "D2"]
    row_effect = np.asarray([0.2, -0.1, 0.05])
    column_effect = np.asarray([0.0, -0.03, 0.04])
    matrix = pd.DataFrame(
        0.8 + row_effect[:, None] + column_effect[None, :],
        index=rows,
        columns=columns,
    )
    fitted = analyze.additive_fit(matrix)
    loocv = analyze.additive_loocv(matrix)
    completion = analyze.cross_completion(matrix, "anchor", "D0_baseline")
    assert fitted["r2"] == pytest.approx(1.0)
    assert fitted["interaction_rmse"] == pytest.approx(0.0, abs=1e-14)
    assert fitted["partial_r2"] == pytest.approx(1.0)
    assert loocv["loocv_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert completion["rmse"] == pytest.approx(0.0, abs=1e-12)
    assert completion["selection_regret"] == pytest.approx(0.0)


def test_interaction_is_retained_and_completion_selects_only_unrevealed_cells():
    matrix = pd.DataFrame(
        [
            [0.40, 0.20, 0.45],
            [0.60, 0.52, 0.57],
            [0.55, 0.58, 0.30],
        ],
        index=["anchor", "r1", "r2"],
        columns=["D0_baseline", "D1", "D2"],
    )
    fitted = analyze.additive_fit(matrix)
    completion = analyze.cross_completion(matrix, "anchor", "D0_baseline")
    assert fitted["interaction_rmse"] > 0
    selected = tuple(completion["selected_cell"])
    assert selected[0] != "anchor"
    assert selected[1] != "D0_baseline"
    assert completion["holdout_n"] == 4


def test_anchor_transfer_reports_cluster_bootstrap_intervals():
    rows = ["anchor", "r1"]
    columns = ["D0_baseline", "D1", "D2", "D3"]
    seeds = [0, 1, 2]
    values = {}
    for seed in seeds:
        values[("anchor", "D0_baseline", seed)] = 0.80 + seed * 0.001
        values[("r1", "D0_baseline", seed)] = 0.60 + seed * 0.001
        for index, column in enumerate(columns[1:], start=1):
            anchor_gain = [0.03, -0.01, 0.02][index - 1] + seed * 0.0002
            row_gain = 1.5 * anchor_gain + 0.002
            values[("anchor", column, seed)] = values[("anchor", "D0_baseline", seed)] - anchor_gain
            values[("r1", column, seed)] = values[("r1", "D0_baseline", seed)] - row_gain
    score_cube = pd.Series(values)
    results = pd.DataFrame(
        [
            {"row": row, "col": column, "seed": seed, "model_cpu_s": 1.0 if row == "anchor" else 4.0}
            for row in rows
            for column in columns
            for seed in seeds
        ]
    )
    metrics, scatter = analyze.anchor_transfer(
        score_cube,
        rows,
        columns,
        seeds,
        "anchor",
        "D0_baseline",
        results,
        n_boot=100,
        bootstrap_seed=9,
    )
    assert metrics["r1"]["pearson"] > 0.99
    assert metrics["r1"]["slope"] == pytest.approx(1.5, rel=0.02)
    assert metrics["r1"]["anchor_to_row_cpu_ratio"] == pytest.approx(0.25)
    assert len(metrics["r1"]["pearson_ci95"]) == 2
    assert scatter["r1"][0].shape == (9,)


def probability_for_truth(y: np.ndarray, correct: float) -> np.ndarray:
    output = np.full((len(y), 3), (1.0 - correct) / 2.0)
    output[np.arange(len(y)), y] = correct
    return output


def test_paired_stratified_matrix_bootstrap_is_finite_and_reproducible():
    rows = ["anchor", "r1"]
    columns = ["D0_baseline", "D1"]
    seeds = [0, 1, 2]
    y = np.asarray([0, 1, 2] * 4)
    arrays = {}
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(columns):
            for seed in seeds:
                correct = 0.50 + 0.06 * row_index + 0.03 * column_index + 0.002 * seed
                probability = probability_for_truth(y, correct)
                # Preserve alignment while giving the paired bootstrap real example variation.
                probability[::2] = probability_for_truth(y[::2], correct - 0.02)
                arrays[(row, column, seed)] = probability
    first = analyze.bootstrap_matrix_statistics(
        arrays,
        y,
        rows,
        columns,
        seeds,
        "anchor",
        "D0_baseline",
        n_boot=50,
        bootstrap_seed=17,
    )
    second = analyze.bootstrap_matrix_statistics(
        arrays,
        y,
        rows,
        columns,
        seeds,
        "anchor",
        "D0_baseline",
        n_boot=50,
        bootstrap_seed=17,
    )
    assert first == second
    assert set(first) == {
        "descriptive_additive_r2",
        "interaction_rmse",
        "cross_completion_rmse",
        "cross_completion_selection_regret",
    }
    assert all(np.isfinite(bound) for interval in first.values() for bound in interval)


def test_sarvam_prior_calibration_reports_quality_cost_and_rupees():
    rows = ["anchor", "r1"]
    columns = ["D0_baseline", "D1", "D2"]
    matrix = pd.DataFrame(
        [[0.8, 0.76, 0.82], [0.6, 0.54, 0.63]], index=rows, columns=columns
    )
    results = pd.DataFrame(
        [
            {
                "row": row,
                "col": column,
                "seed": seed,
                "model_cpu_s": 10.0 + columns.index(column),
                "prep_cpu_s": float(columns.index(column)),
            }
            for row in rows
            for column in columns
            for seed in (0, 1, 2)
        ]
    )
    priors = {
        "_meta": {
            "pricing_checked_at": "2026-07-10",
            "pricing_inr_per_million_tokens": {
                "uncached_input": 4.0,
                "cached_input": 2.5,
                "output": 16.0,
            },
        }
    }
    for row in rows:
        for column, gain in (("D1", 5.0), ("D2", -3.0)):
            priors[f"{row}__{column}"] = {
                "expected_gain_pct": gain,
                "expected_cost_s": 12.0,
                "status": {"state": "ok"},
                "attempt_history": [
                    {
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "prompt_tokens_details": {"cached_tokens": 25},
                        }
                    }
                ],
            }
    calibrated = analyze.sarvam_prior_calibration(
        priors, matrix, results, rows, columns, "D0_baseline"
    )
    assert calibrated is not None
    assert calibrated["n_scoped_nonbaseline"] == 4
    assert calibrated["gain_sign_accuracy"] == 1.0
    assert calibrated["gain_spearman"] > 0
    assert calibrated["usage"]["prompt_tokens"] == 400
    assert calibrated["usage"]["cached_prompt_tokens"] == 100
    assert calibrated["usage"]["completion_tokens"] == 80
    assert calibrated["usage"]["estimated_cost_inr"] > 0
