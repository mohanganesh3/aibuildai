#!/usr/bin/env python3
"""Analyze a prospectively frozen binary replication without a placebo column."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .analyze import load_complete_artifacts
    from .analyze_insults import (
        class_stratified_samples,
        equivalence_spread,
        make_figure,
        paired_column_metrics,
    )
    from .run_grid import atomic_write_text
except ImportError:
    from analyze import load_complete_artifacts
    from analyze_insults import (
        class_stratified_samples,
        equivalence_spread,
        make_figure,
        paired_column_metrics,
    )
    from run_grid import atomic_write_text


def analyze_binary_replication(
    spec: dict[str, Any],
    results: pd.DataFrame,
    arrays: dict[tuple[str, str, int], np.ndarray],
    y: np.ndarray,
) -> dict[str, Any]:
    row = str(spec["primary_control_row"])
    baseline = str(spec["baseline_column"])
    columns = [str(value) for value in spec["control_columns"]]
    seeds = [int(value) for value in spec["seeds"]]
    if row not in spec["rows"] or baseline not in columns:
        raise ValueError("primary row or baseline is absent from the replication spec")
    if any(column not in spec["columns"] for column in columns):
        raise ValueError("replication control column is absent from the grid")

    probability = {
        column: np.mean([arrays[(row, column, seed)] for seed in seeds], axis=0)
        for column in columns
    }
    samples = class_stratified_samples(
        y, int(spec.get("bootstrap_resamples", 2000)), int(spec["data_seed"])
    )
    baseline_probability = probability[baseline]
    metrics = {
        column: paired_column_metrics(
            y, baseline_probability, probability[column], samples
        )
        for column in columns
    }
    spread = equivalence_spread(
        y,
        probability,
        samples,
        float(spec["equivalence_margin_logloss"]),
    )
    descriptive_best = min(columns, key=lambda column: metrics[column]["logloss"])
    costs: dict[str, Any] = {}
    for column in columns:
        selected = results[(results["row"] == row) & (results["col"] == column)]
        costs[column] = {
            "mean_model_cpu_s": float(selected["model_cpu_s"].mean()),
            "median_prep_cpu_s": float(
                results.loc[results["col"] == column, "prep_cpu_s"].median()
            ),
            "mean_wall_s": float(selected["wall_s"].mean()),
        }
    figure = make_figure(
        str(spec["task"]),
        columns,
        metrics,
        float(spec["equivalence_margin_logloss"]),
        str(spread["decision"]),
    )
    return {
        "task": spec["task"],
        "analysis_role": "prospective_open_binary_replication_not_H5_replacement",
        "primary_row": row,
        "seed_ensemble": seeds,
        "columns": columns,
        "column_metrics": metrics,
        "equivalence_spread": spread,
        "descriptive_best_column": descriptive_best,
        "descriptive_best_rule": (
            "post-outcome minimum shown descriptively; no multiplicity-adjusted superiority claim"
        ),
        "costs": costs,
        "figure": str(figure),
        "interpretation_constraints": [
            "does not replace or estimate the unavailable Detecting Insults H5",
            "all columns and paired intervals are reported regardless of direction",
            "best-column label is descriptive and post-outcome",
            "one open binary task cannot establish universal transfer",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    spec, execution_hash, canonical, results, classes, arrays, y = (
        load_complete_artifacts(args.spec, "primary")
    )
    if spec.get("metric") != "binary_logloss_roc_auc" or len(classes) != 2:
        raise RuntimeError("binary replication requires two classes and the binary metric")
    summary = analyze_binary_replication(spec, results, arrays, y)
    summary.update(
        {
            "execution_spec_hash": execution_hash,
            "n_original": int(len(canonical)),
            "positive_rate": float(np.mean(y)),
            "class_order": classes,
        }
    )
    output = Path(f"out/{spec['task']}_binary_summary.json")
    text_output = Path(f"out/{spec['task']}_binary_summary.txt")
    atomic_write_text(
        output,
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    lines = [
        f"task: {spec['task']} (prospective open binary replication)",
        f"primary row: {summary['primary_row']}; seeds: {summary['seed_ensemble']}",
    ]
    for column in summary["columns"]:
        metric = summary["column_metrics"][column]
        lines.append(
            f"{column}: logloss={metric['logloss']:.6f}, "
            f"delta_vs_D0={metric['logloss_delta_vs_d0']:+.6f}, "
            f"CI95={metric['logloss_delta_ci95']}, ROC_AUC={metric['roc_auc']:.6f}"
        )
    lines.extend(
        [
            (
                "spread: "
                f"{summary['equivalence_spread']['observed_logloss_spread']:.6f}, "
                f"CI95={summary['equivalence_spread']['bootstrap_ci95']}, "
                f"decision={summary['equivalence_spread']['decision']}"
            ),
            (
                "interpretation: prospective replication; descriptive minimum is not a "
                "multiplicity-adjusted superiority claim"
            ),
        ]
    )
    atomic_write_text(text_output, "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

