from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.analyze_product_comparison import ProductAnalysisError, analyze_product_ablation


def probabilities(y: np.ndarray, correct: float) -> np.ndarray:
    result = np.full((len(y), 3), (1.0 - correct) / 2.0)
    result[np.arange(len(y)), y] = correct
    return result


def fixture() -> tuple[dict[str, Any], dict, np.ndarray, pd.DataFrame]:
    y = np.asarray([0, 0, 1, 1, 2, 2])
    row = "aibuildai_v1_candidate"
    arrays = {
        (row, "D0_baseline", 0): probabilities(y, 0.55),
        (row, "D0_baseline", 1): probabilities(y, 0.56),
        (row, "D0_baseline", 2): probabilities(y, 0.54),
        (row, "D1_clean", 0): probabilities(y, 0.62),
        (row, "D1_clean", 1): probabilities(y, 0.61),
        (row, "D1_clean", 2): probabilities(y, 0.60),
        (row, "D3_concat", 0): probabilities(y, 0.63),
        (row, "D3_concat", 1): probabilities(y, 0.62),
        (row, "D3_concat", 2): probabilities(y, 0.61),
        (row, "D_agent_sarvam", 0): probabilities(y, 0.64),
        (row, "D_agent_sarvam", 1): probabilities(y, 0.65),
        (row, "D_agent_sarvam", 2): probabilities(y, 0.63),
    }
    records = [
        {
            "row": key[0],
            "col": key[1],
            "seed": key[2],
            "model_cpu_s": 2.0,
            "prep_cpu_s": 0.5,
            "model_wall_s": 1.0,
            "prep_wall_s": 0.25,
        }
        for key in arrays
    ]
    spec = {
        "task": "spooky_product",
        "rows": {row: {}},
        "columns": {
            "D0_baseline": {},
            "D1_clean": {},
            "D3_concat": {},
            "D_agent_sarvam": {},
        },
        "seeds": [0, 1, 2],
        "data_seed": 7,
        "bootstrap_resamples": 50,
        "baseline_column": "D0_baseline",
        "primary_product_row": row,
        "before_seed_members": [0, 1, 2],
        "after_data_members": ["D0_baseline", "D1_clean", "D3_concat"],
        "data_agent_column": "D_agent_sarvam",
        "product_artifacts": {
            "aibuildai_candidate_sha256": "a" * 64,
            "datamaster_loader_sha256": "b" * 64,
        },
    }
    return spec, arrays, y, pd.DataFrame(records)


def test_product_ablation_uses_only_predeclared_equal_member_comparisons():
    spec, arrays, y, results = fixture()
    summary = analyze_product_ablation(spec, arrays, y, results)
    assert summary["comparison_role"].startswith("fixed_algorithm")
    assert len(summary["before"]["members"]) == len(summary["after"]["members"]) == 3
    assert summary["after"]["ensemble_logloss"] < summary["before"]["ensemble_logloss"]
    paired = summary["after"]["paired_vs_before"]
    assert paired["candidate_minus_reference_logloss"] < 0
    assert paired["paired_stratified_ci95"][1] < 0
    assert summary["frozen_data_agent"]["seed_ensemble_logloss"] < summary["before"][
        "ensemble_logloss"
    ]
    assert summary["before"]["process_cpu_s"] == pytest.approx(6.5)
    assert summary["after"]["process_cpu_s"] == pytest.approx(7.5)
    assert summary["before"]["wall_s"] == pytest.approx(3.25)


def test_product_ablation_refuses_mismatched_member_count_and_missing_oof():
    spec, arrays, y, results = fixture()
    spec["after_data_members"] = ["D0_baseline", "D1_clean"]
    with pytest.raises(ProductAnalysisError, match="equal nonzero"):
        analyze_product_ablation(spec, arrays, y, results)

    spec["after_data_members"] = ["D0_baseline", "D1_clean", "D3_concat"]
    arrays.pop(("aibuildai_v1_candidate", "D3_concat", 0))
    with pytest.raises(ProductAnalysisError, match="missing preregistered"):
        analyze_product_ablation(spec, arrays, y, results)


def test_controlled_bridge_summary_refuses_aibuildai_attribution():
    spec, arrays, y, results = fixture()
    spec["product_artifacts"] = {
        "algorithm_origin": "controlled_bridge_algorithm",
        "algorithm_sha256": "c" * 64,
        "datamaster_loader_sha256": "b" * 64,
    }
    summary = analyze_product_ablation(spec, arrays, y, results)
    assert summary["comparison_role"].startswith("controlled_bridge")
    assert summary["algorithm_sha256"] == "c" * 64
    assert summary["before"]["process_cpu_s"] is None
    assert summary["before"]["wall_s"] == pytest.approx(3.25)
    assert summary["cost_accounting"]["process_cpu_status"].startswith("unavailable")
    assert "not AIBuildAI performance" in summary["interpretation_rule"]
