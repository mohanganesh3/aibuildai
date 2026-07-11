#!/usr/bin/env python3
"""Run the seven frozen system definitions against one complete measured matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

try:
    from .replay import measured_grid_from_frame, scoped_columns
    from .run_grid import atomic_write_text, scientific_spec_hash, sha256_file, stable_json_hash
    from .unified_scheduler import (
        SYSTEMS,
        DecisionLedger,
        HiddenOutcome,
        run_matched_system,
    )
except ImportError:
    from replay import measured_grid_from_frame, scoped_columns
    from run_grid import atomic_write_text, scientific_spec_hash, sha256_file, stable_json_hash
    from unified_scheduler import (
        SYSTEMS,
        DecisionLedger,
        HiddenOutcome,
        run_matched_system,
    )


class MatchedRunError(RuntimeError):
    pass


def _load_mapping(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise MatchedRunError(f"expected a JSON mapping: {path}")
    return value


def _existing_decision_ids(path: Path) -> list[str]:
    identifiers: list[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            event = json.loads(line)
            identifier = event["decision"]["decision_id"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise MatchedRunError(
                f"invalid existing decision ledger at line {line_number}"
            ) from exc
        identifiers.append(str(identifier))
    return identifiers


def run_measured_matched_systems(
    *,
    spec_path: Path,
    results_path: Path,
    scheduler_inputs_path: Path,
    output_path: Path,
    decision_root: Path,
) -> dict[str, Any]:
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise MatchedRunError("grid spec must be a mapping")
    rows = tuple(str(value) for value in spec["rows"])
    columns = scoped_columns(spec, "primary")
    seeds = tuple(spec["seeds"])
    frame = pd.read_csv(results_path)
    frame = frame[frame["col"].astype(str).isin(columns)].copy()
    grid = measured_grid_from_frame(frame, rows, columns, seeds)

    frozen = _load_mapping(scheduler_inputs_path)
    scientific_sha = scientific_spec_hash(spec)
    if (
        frozen.get("schema_version") != 1
        or frozen.get("task") != spec["task"]
        or frozen.get("spec_sha256") != scientific_sha
    ):
        raise MatchedRunError("scheduler inputs do not match the frozen scientific spec")
    cells = frozen.get("cells")
    if not isinstance(cells, dict):
        raise MatchedRunError("scheduler inputs lack cell records")

    expected_costs: dict[tuple[str, str], float] = {}
    percentages: dict[tuple[str, str], float] = {}
    cost_sources: dict[tuple[str, str], str] = {}
    for row in rows:
        for column in columns:
            cell = (row, column)
            key = f"{row}__{column}"
            record = cells.get(key)
            if not isinstance(record, dict):
                raise MatchedRunError(f"missing frozen scheduler input {key}")
            expected_costs[cell] = float(record["admitted_expected_cost_s"])
            percentages[cell] = float(record["expected_gain_pct"])
            cost_sources[cell] = str(record["cost_source"])
            if expected_costs[cell] <= 0.0:
                raise MatchedRunError(f"non-positive admitted expected cost for {key}")

    mean_losses = grid.mean_map(grid.losses)
    mean_model_cpu = grid.mean_map(grid.model_cpu_costs)
    actual_costs = {
        (row, column): float(mean_model_cpu[(row, column)] + grid.prep_cpu_costs[column])
        for row in rows
        for column in columns
    }
    hidden = {
        cell: HiddenOutcome(loss=mean_losses[cell], actual_cost_s=actual_costs[cell])
        for cell in mean_losses
    }
    anchor = str(spec.get("anchor_row", "anchor"))
    baseline = str(spec.get("baseline_column", "D0_baseline"))
    prior_sha = str(frozen.get("prior_cache_sha256", ""))
    if len(prior_sha) != 64:
        raise MatchedRunError("scheduler inputs lack a pinned prior cache hash")

    runs: dict[str, Any] = {}
    for system in SYSTEMS:
        run_id = f"{spec['task']}-measured-mean-{system.lower()}-{scientific_sha[:12]}"
        ledger = DecisionLedger(decision_root / "U") if system == "U" else None
        ledger_existed = ledger.path.exists() if ledger is not None else False
        result = run_matched_system(
            system=system,
            task_id=str(spec["task"]),
            run_id=run_id,
            algorithms=rows,
            data_states=columns,
            anchor_algorithm_id=anchor,
            baseline_data_id=baseline,
            expected_costs=expected_costs,
            hidden_outcomes=hidden,
            expected_gain_percentages=percentages,
            cost_sources=cost_sources,
            prior_sha256=prior_sha,
            ledger=None if ledger_existed else ledger,
        )
        if ledger is not None and ledger_existed:
            if _existing_decision_ids(ledger.path) != list(result.scheduler_decision_ids):
                raise MatchedRunError(
                    "existing U decision ledger conflicts with deterministic measured replay"
                )
        runs[system] = {
            "summary": result.summary(),
            "actions": [action.to_dict() for action in result.actions],
            "observations": [observation.to_dict() for observation in result.observations],
            "scheduler_decision_ids": list(result.scheduler_decision_ids),
            "decision_ledger": ledger.audit() if ledger is not None else None,
        }

    payload = {
        "schema_version": 1,
        "task": str(spec["task"]),
        "scope": "primary_in_place_D0_D3",
        "outcome_aggregation": "mean_across_frozen_model_seeds",
        "system_cost_definition": (
            "mean model process CPU plus median per-column preparation CPU for each evaluated cell; "
            "primary first-touch cost/regret curves are reported separately by replay.py"
        ),
        "claim_boundary": (
            "A is a frozen model-edge surrogate because the measured AIBuildAI product action "
            "failed to emit a candidate; its scores are not AIBuildAI product performance."
        ),
        "scientific_spec_sha256": scientific_sha,
        "spec_file_sha256": sha256_file(spec_path),
        "results_sha256": sha256_file(results_path),
        "scheduler_inputs_sha256": sha256_file(scheduler_inputs_path),
        "prior_cache_sha256": prior_sha,
        "rows": list(rows),
        "columns": list(columns),
        "seeds": list(seeds),
        "input_identity_sha256": stable_json_hash(
            {
                "scientific_spec_sha256": scientific_sha,
                "results_sha256": sha256_file(results_path),
                "scheduler_inputs_sha256": sha256_file(scheduler_inputs_path),
            }
        ),
        "systems": runs,
    }
    atomic_write_text(
        output_path,
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=Path("configs/grid_spec_spooky.yaml"))
    parser.add_argument("--results", type=Path, default=Path("out/spooky_results.csv"))
    parser.add_argument(
        "--scheduler-inputs",
        type=Path,
        default=Path("out/spooky_scheduler_inputs.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("out/spooky_matched_systems.json")
    )
    parser.add_argument(
        "--decision-root", type=Path, default=Path("out/matched_systems/spooky")
    )
    args = parser.parse_args()
    payload = run_measured_matched_systems(
        spec_path=args.spec,
        results_path=args.results,
        scheduler_inputs_path=args.scheduler_inputs,
        output_path=args.output,
        decision_root=args.decision_root,
    )
    summaries = {
        name: value["summary"] for name, value in payload["systems"].items()
    }
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
