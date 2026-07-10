#!/usr/bin/env python3
"""Freeze positive, pre-outcome scheduler gain/cost inputs from a prior cache."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping

import yaml

try:
    from .run_grid import atomic_write_json, scientific_spec_hash, sha256_file
except ImportError:
    from run_grid import atomic_write_json, scientific_spec_hash, sha256_file


class FreezeSchedulerInputsError(RuntimeError):
    pass


def _mapping(path: Path, label: str) -> dict[str, Any]:
    try:
        value = (
            yaml.safe_load(path.read_text(encoding="utf-8"))
            if path.suffix.lower() in {".yaml", ".yml"}
            else json.loads(path.read_text(encoding="utf-8"))
        )
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise FreezeSchedulerInputsError(f"{label} is unreadable") from exc
    if not isinstance(value, dict):
        raise FreezeSchedulerInputsError(f"{label} must be a mapping")
    return value


def _number(value: Any, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FreezeSchedulerInputsError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        raise FreezeSchedulerInputsError(f"{name} is outside its finite range")
    return result


def freeze_scheduler_inputs(
    spec_path: Path,
    prior_cache_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    spec = _mapping(spec_path, "grid spec")
    cache = _mapping(prior_cache_path, "prior cache")
    rows = spec.get("rows")
    columns = spec.get("columns")
    baseline = spec.get("baseline_column")
    if not isinstance(rows, dict) or not rows or not isinstance(columns, dict) or not columns:
        raise FreezeSchedulerInputsError("grid spec lacks rows or columns")
    if baseline not in columns:
        raise FreezeSchedulerInputsError("grid baseline column is absent")
    meta = cache.get("_meta")
    expected_spec_sha = scientific_spec_hash(spec)
    if (
        not isinstance(meta, dict)
        or meta.get("task") != spec.get("task")
        or meta.get("spec_sha256") != expected_spec_sha
        or meta.get("baseline_column") != baseline
        or meta.get("budget_profile_id") != "sarvam-spooky-priors-v1"
    ):
        raise FreezeSchedulerInputsError("prior cache identity does not match the grid")
    expected_keys = {f"{row}__{column}" for row in rows for column in columns}
    if set(cache).difference({"_meta"}) != expected_keys:
        raise FreezeSchedulerInputsError("prior cache does not contain the exact frozen grid")

    parsed: dict[tuple[str, str], dict[str, Any]] = {}
    positive_by_row: dict[str, list[float]] = {str(row): [] for row in rows}
    all_positive: list[float] = []
    for row in rows:
        for column in columns:
            key = f"{row}__{column}"
            record = cache[key]
            if not isinstance(record, dict) or not isinstance(record.get("status"), dict):
                raise FreezeSchedulerInputsError(f"invalid prior record {key}")
            state = record["status"].get("state")
            required_state = "deterministic_baseline" if column == baseline else {"ok", "failed"}
            if (
                state != required_state
                if isinstance(required_state, str)
                else state not in required_state
            ):
                raise FreezeSchedulerInputsError(f"unfinalized prior record {key}")
            gain = _number(record.get("expected_gain_pct"), f"{key} gain")
            cost = _number(record.get("expected_cost_s"), f"{key} cost", nonnegative=True)
            parsed[(str(row), str(column))] = {
                "gain": gain,
                "cost": cost,
                "state": state,
            }
            if column != baseline and cost > 0.0:
                positive_by_row[str(row)].append(cost)
                all_positive.append(cost)
    if not all_positive:
        raise FreezeSchedulerInputsError("no positive expected cost exists for fallback")
    global_median = float(statistics.median(all_positive))
    row_medians = {
        row: (
            float(statistics.median(values)) if values else global_median
        )
        for row, values in positive_by_row.items()
    }

    cells: dict[str, Any] = {}
    for row in rows:
        for column in columns:
            key = f"{row}__{column}"
            value = parsed[(str(row), str(column))]
            declared = float(value["cost"])
            if declared > 0.0:
                admitted = declared
                source = "declared_positive_prior"
            else:
                admitted = row_medians[str(row)]
                source = "row_median_positive_prior_fallback"
            if admitted <= 0.0 or not math.isfinite(admitted):
                raise FreezeSchedulerInputsError(f"admitted cost is invalid for {key}")
            cells[key] = {
                "expected_gain_pct": float(value["gain"]),
                "declared_expected_cost_s": declared,
                "admitted_expected_cost_s": admitted,
                "cost_source": source,
                "prior_state": value["state"],
            }

    manifest = {
        "schema_version": 1,
        "task": spec["task"],
        "spec_sha256": expected_spec_sha,
        "prior_cache_path": str(prior_cache_path),
        "prior_cache_sha256": sha256_file(prior_cache_path),
        "prompt_template_sha256": meta.get("prompt_template_sha256"),
        "budget_profile_id": meta.get("budget_profile_id"),
        "pilot_budget_config_sha256": meta.get("pilot_budget_config_sha256"),
        "baseline_column": baseline,
        "fallback_rule": (
            "non-positive declared cost -> median positive declared cost in the same "
            "algorithm row; global positive median only if the row has none"
        ),
        "global_positive_cost_median_s": global_median,
        "row_positive_cost_medians_s": row_medians,
        "fallback_cell_count": sum(
            value["cost_source"] == "row_median_positive_prior_fallback"
            for value in cells.values()
        ),
        "cells": cells,
    }
    atomic_write_json(output_path, manifest)
    return manifest


def load_scheduler_inputs(
    path: Path,
    spec: Mapping[str, Any],
) -> tuple[
    dict[tuple[str, str], float],
    dict[tuple[str, str], float],
    dict[tuple[str, str], str],
    str,
]:
    manifest = _mapping(path, "scheduler input manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("task") != spec.get("task")
        or manifest.get("spec_sha256") != scientific_spec_hash(dict(spec))
    ):
        raise FreezeSchedulerInputsError("scheduler inputs do not match the grid")
    rows = tuple(str(row) for row in spec["rows"])
    columns = tuple(str(column) for column in spec["columns"])
    expected = {f"{row}__{column}" for row in rows for column in columns}
    cells = manifest.get("cells")
    if not isinstance(cells, dict) or set(cells) != expected:
        raise FreezeSchedulerInputsError("scheduler input cells are incomplete")
    costs: dict[tuple[str, str], float] = {}
    gains: dict[tuple[str, str], float] = {}
    sources: dict[tuple[str, str], str] = {}
    for row in rows:
        for column in columns:
            key = f"{row}__{column}"
            value = cells[key]
            if not isinstance(value, dict):
                raise FreezeSchedulerInputsError(f"invalid scheduler cell {key}")
            cost = _number(
                value.get("admitted_expected_cost_s"),
                f"{key} admitted cost",
                nonnegative=True,
            )
            if cost <= 0.0:
                raise FreezeSchedulerInputsError(f"non-positive scheduler cost for {key}")
            costs[(row, column)] = cost
            gains[(row, column)] = _number(
                value.get("expected_gain_pct"), f"{key} gain"
            )
            source = value.get("cost_source")
            if source not in {
                "declared_positive_prior",
                "row_median_positive_prior_fallback",
            }:
                raise FreezeSchedulerInputsError(f"invalid cost source for {key}")
            sources[(row, column)] = source
    return costs, gains, sources, sha256_file(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--priors", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = freeze_scheduler_inputs(args.spec, args.priors, args.output)
    print(
        f"scheduler inputs frozen: {args.output} "
        f"fallback_cells={manifest['fallback_cell_count']} "
        f"sha256={sha256_file(args.output)}"
    )


if __name__ == "__main__":
    main()

