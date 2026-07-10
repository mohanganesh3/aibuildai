from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.freeze_scheduler_inputs import (
    FreezeSchedulerInputsError,
    freeze_scheduler_inputs,
    load_scheduler_inputs,
)
from src.run_grid import scientific_spec_hash


def inputs(tmp_path: Path):
    spec = {
        "task": "spooky",
        "baseline_column": "D0",
        "rows": {"r1": {"kind": "a"}, "r2": {"kind": "b"}},
        "columns": {"D0": {"op": "none"}, "D1": {"op": "x"}, "D2": {"op": "y"}},
        "external_data_confirmed_legal": False,
    }
    records = {}
    costs = {("r1", "D1"): 0.0, ("r1", "D2"): 10.0, ("r2", "D1"): 20.0, ("r2", "D2"): 40.0}
    for row in spec["rows"]:
        for column in spec["columns"]:
            baseline = column == "D0"
            records[f"{row}__{column}"] = {
                "status": {"state": "deterministic_baseline" if baseline else "ok"},
                "expected_gain_pct": 0.0 if baseline else 2.0,
                "expected_cost_s": 0.0 if baseline else costs[(row, column)],
            }
    cache = {
        "_meta": {
            "task": "spooky",
            "spec_sha256": scientific_spec_hash(spec),
            "baseline_column": "D0",
            "budget_profile_id": "sarvam-spooky-priors-v1",
            "prompt_template_sha256": "a" * 64,
            "pilot_budget_config_sha256": "b" * 64,
        },
        **records,
    }
    spec_path = tmp_path / "spec.yaml"
    cache_path = tmp_path / "priors.json"
    output_path = tmp_path / "scheduler.json"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    cache_path.write_text(json.dumps(cache, sort_keys=True))
    return spec, spec_path, cache_path, output_path


def test_freezer_replaces_only_nonpositive_costs_from_preoutcome_row_median(tmp_path: Path):
    spec, spec_path, cache_path, output_path = inputs(tmp_path)
    manifest = freeze_scheduler_inputs(spec_path, cache_path, output_path)
    assert manifest["fallback_cell_count"] == 3
    assert manifest["cells"]["r1__D0"]["admitted_expected_cost_s"] == 10.0
    assert manifest["cells"]["r1__D1"]["admitted_expected_cost_s"] == 10.0
    assert manifest["cells"]["r1__D2"]["cost_source"] == "declared_positive_prior"
    assert manifest["cells"]["r2__D0"]["admitted_expected_cost_s"] == 30.0
    costs, gains, sources, manifest_sha = load_scheduler_inputs(output_path, spec)
    assert costs[("r2", "D1")] == 20.0
    assert gains[("r1", "D2")] == 2.0
    assert sources[("r1", "D1")] == "row_median_positive_prior_fallback"
    assert len(manifest_sha) == 64


def test_freezer_refuses_cache_identity_or_cell_tampering(tmp_path: Path):
    _spec, spec_path, cache_path, output_path = inputs(tmp_path)
    cache = json.loads(cache_path.read_text())
    cache["_meta"]["spec_sha256"] = "c" * 64
    cache_path.write_text(json.dumps(cache))
    with pytest.raises(FreezeSchedulerInputsError, match="identity"):
        freeze_scheduler_inputs(spec_path, cache_path, output_path)

