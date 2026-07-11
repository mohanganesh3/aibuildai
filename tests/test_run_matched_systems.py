from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src.run_grid import scientific_spec_hash
from src.run_matched_systems import run_measured_matched_systems
from src.unified_scheduler import SYSTEMS


def test_measured_driver_runs_all_systems_with_frozen_percentages(tmp_path: Path):
    spec = {
        "task": "tiny",
        "rows": {"anchor": {}, "a1": {}},
        "columns": {
            "D0_baseline": {"op": "none"},
            "D1_clean": {"op": "clean_dedup"},
        },
        "seeds": [0, 1],
        "anchor_row": "anchor",
        "baseline_column": "D0_baseline",
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    records = []
    for row_index, row in enumerate(spec["rows"]):
        for col_index, col in enumerate(spec["columns"]):
            for seed in spec["seeds"]:
                records.append(
                    {
                        "row": row,
                        "col": col,
                        "seed": seed,
                        "cv_logloss": 0.8 - 0.1 * row_index - 0.02 * col_index,
                        "model_cpu_s": 2.0 + row_index,
                        "prep_cpu_s": 0.5 + col_index,
                        "model_wall_s": 1.0,
                        "prep_wall_s": 0.1,
                    }
                )
    results_path = tmp_path / "results.csv"
    pd.DataFrame(records).to_csv(results_path, index=False)
    cells = {}
    for index, (row, col) in enumerate(
        (row, col) for row in spec["rows"] for col in spec["columns"]
    ):
        cells[f"{row}__{col}"] = {
            "admitted_expected_cost_s": float(index + 1),
            "expected_gain_pct": float(index),
            "cost_source": "unit_frozen",
        }
    scheduler_path = tmp_path / "scheduler.json"
    scheduler_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "task": "tiny",
                "spec_sha256": scientific_spec_hash(spec),
                "prior_cache_sha256": "a" * 64,
                "cells": cells,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "matched.json"
    payload = run_measured_matched_systems(
        spec_path=spec_path,
        results_path=results_path,
        scheduler_inputs_path=scheduler_path,
        output_path=output,
        decision_root=tmp_path / "decisions",
    )
    first_bytes = output.read_bytes()
    repeated = run_measured_matched_systems(
        spec_path=spec_path,
        results_path=results_path,
        scheduler_inputs_path=scheduler_path,
        output_path=output,
        decision_root=tmp_path / "decisions",
    )
    assert set(payload["systems"]) == set(SYSTEMS)
    assert payload["systems"]["X"]["summary"]["cells_evaluated"] == 4
    assert payload["systems"]["U"]["decision_ledger"]["event_count"] > 0
    u_actions = payload["systems"]["U"]["actions"]
    assert all("expected_gain_pct" in action["metadata"] for action in u_actions)
    assert repeated == payload
    assert output.read_bytes() == first_bytes
    assert json.loads(output.read_text(encoding="utf-8"))["claim_boundary"].startswith(
        "A is a frozen model-edge surrogate"
    )
