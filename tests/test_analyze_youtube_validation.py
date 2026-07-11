from __future__ import annotations

import numpy as np
import pandas as pd

from src.analyze_youtube_validation import (
    hierarchical_video_bootstrap,
    matched_systems,
)


def test_matched_systems_use_frozen_scopes_and_oracle_regret():
    rows = ["anchor", "a1", "a2", "a3"]
    columns = ["D0", "D1", "D2", "D3", "D4", "D5"]
    spec = {
        "rows": {name: {} for name in rows},
        "columns": {name: {} for name in columns},
        "anchor_row": "anchor",
        "baseline_column": "D0",
    }
    row_effect = {"anchor": 0.30, "a1": 0.25, "a2": 0.27, "a3": 0.29}
    column_effect = {"D0": 0.0, "D1": -0.01, "D2": 0.01, "D3": -0.02, "D4": -0.03, "D5": -0.04}
    losses = {(row, col): row_effect[row] + column_effect[col] for row in rows for col in columns}
    costs = {cell: 1.0 for cell in losses}
    live_cells = [
        ("anchor", "D0"), ("a1", "D0"), ("a2", "D0"), ("a3", "D0"),
        ("anchor", "D1"), ("anchor", "D2"), ("anchor", "D3"),
        ("anchor", "D4"), ("anchor", "D5"), ("a1", "D5"), ("a1", "D4"),
    ]
    live = {
        "observations": [
            {"cell": list(cell), "loss": losses[cell]} for cell in live_cells
        ],
        "selected_cell": ["a1", "D5"],
    }
    systems, structural = matched_systems(
        spec=spec, losses=losses, costs=costs, live_summary=live
    )
    assert systems["A"]["cells_evaluated"] == 4
    assert systems["D"]["cells_evaluated"] == 6
    assert systems["SEQ"]["cells_evaluated"] == 9
    assert systems["ADD"]["cells_evaluated"] == 9
    assert systems["U2"]["cells_evaluated"] == 11
    assert systems["U2"]["selection_regret_vs_X"] == 0.0
    assert structural["completion_rmse"] < 1e-12


def test_hierarchical_bootstrap_is_deterministic_and_group_aware():
    y = np.asarray([0, 1, 0, 1] * 3)
    groups = np.asarray(["v1"] * 4 + ["v2"] * 4 + ["v3"] * 4)
    baseline = np.column_stack([np.where(y == 0, 0.7, 0.3), np.where(y == 1, 0.7, 0.3)])
    candidate = np.column_stack([np.where(y == 0, 0.8, 0.2), np.where(y == 1, 0.8, 0.2)])
    first = hierarchical_video_bootstrap(
        y=y,
        groups=groups,
        baseline_probability=baseline,
        candidate_probability=candidate,
        n_boot=200,
        seed=17,
    )
    second = hierarchical_video_bootstrap(
        y=y,
        groups=groups,
        baseline_probability=baseline,
        candidate_probability=candidate,
        n_boot=200,
        seed=17,
    )
    assert first == second
    assert first["n_groups"] == 3
    assert first["logloss_delta_ci95"][1] < 0.0
