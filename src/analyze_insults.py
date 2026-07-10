#!/usr/bin/env python3
"""Analyze the preregistered binary Insults negative-control matrix."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

try:
    from .analyze import load_complete_artifacts
    from .run_grid import atomic_write_text
except ImportError:
    from analyze import load_complete_artifacts
    from run_grid import atomic_write_text


def class_stratified_samples(
    y: np.ndarray, n_boot: int, seed: int
) -> list[np.ndarray]:
    if n_boot < 1:
        raise ValueError("bootstrap resamples must be positive")
    groups = [np.flatnonzero(y == label) for label in np.unique(y)]
    if len(groups) != 2 or any(len(group) == 0 for group in groups):
        raise ValueError("binary stratified bootstrap requires both classes")
    rng = np.random.default_rng(seed)
    return [
        np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )
        for _ in range(n_boot)
    ]


def per_example_binary_logloss(y: np.ndarray, probability: np.ndarray) -> np.ndarray:
    if probability.shape != (len(y), 2):
        raise ValueError("binary probability matrix must be N x 2")
    selected = probability[np.arange(len(y)), y]
    return -np.log(np.clip(selected, 1e-15, 1.0))


def paired_column_metrics(
    y: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    samples: list[np.ndarray],
) -> dict[str, Any]:
    baseline_loss = per_example_binary_logloss(y, baseline)
    candidate_loss = per_example_binary_logloss(y, candidate)
    point_loss = float(candidate_loss.mean())
    point_auc = float(roc_auc_score(y, candidate[:, 1]))
    baseline_point_auc = float(roc_auc_score(y, baseline[:, 1]))
    loss_delta = candidate_loss - baseline_loss
    boot_loss = np.empty(len(samples), dtype=float)
    boot_loss_delta = np.empty(len(samples), dtype=float)
    boot_auc = np.empty(len(samples), dtype=float)
    boot_auc_delta = np.empty(len(samples), dtype=float)
    for index, sampled in enumerate(samples):
        boot_loss[index] = float(candidate_loss[sampled].mean())
        boot_loss_delta[index] = float(loss_delta[sampled].mean())
        candidate_auc = float(roc_auc_score(y[sampled], candidate[sampled, 1]))
        baseline_auc = float(roc_auc_score(y[sampled], baseline[sampled, 1]))
        boot_auc[index] = candidate_auc
        boot_auc_delta[index] = candidate_auc - baseline_auc

    def interval(values: np.ndarray) -> list[float]:
        return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]

    return {
        "logloss": point_loss,
        "logloss_ci95": interval(boot_loss),
        "logloss_delta_vs_d0": float(loss_delta.mean()),
        "logloss_delta_ci95": interval(boot_loss_delta),
        "roc_auc": point_auc,
        "roc_auc_ci95": interval(boot_auc),
        "roc_auc_delta_vs_d0": point_auc - baseline_point_auc,
        "roc_auc_delta_ci95": interval(boot_auc_delta),
    }


def equivalence_spread(
    y: np.ndarray,
    probabilities: dict[str, np.ndarray],
    samples: list[np.ndarray],
    margin: float,
) -> dict[str, Any]:
    if margin <= 0:
        raise ValueError("equivalence margin must be positive")
    names = list(probabilities)
    losses = np.column_stack(
        [per_example_binary_logloss(y, probabilities[name]) for name in names]
    )
    observed_by_column = losses.mean(axis=0)
    observed = float(observed_by_column.max() - observed_by_column.min())
    boot = np.empty(len(samples), dtype=float)
    for index, sampled in enumerate(samples):
        values = losses[sampled].mean(axis=0)
        boot[index] = float(values.max() - values.min())
    interval = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    if interval[1] < margin:
        decision = "equivalent_within_margin"
    elif interval[0] > margin:
        decision = "nonzero_beyond_margin"
    else:
        decision = "inconclusive"
    return {
        "columns": names,
        "observed_logloss_spread": observed,
        "bootstrap_ci95": interval,
        "margin": margin,
        "decision": decision,
        "decision_rule": "equivalent only when bootstrap upper 95% bound is below margin",
    }


def placebo_audit(
    arrays: dict[tuple[str, str, int], np.ndarray],
    y: np.ndarray,
    rows: list[str],
    seeds: list[int],
    baseline: str,
    placebo: str,
    tolerance: float,
) -> dict[str, Any]:
    records = []
    for row in rows:
        for seed in seeds:
            left = arrays[(row, baseline, seed)]
            right = arrays[(row, placebo, seed)]
            delta = float(np.max(np.abs(left - right)))
            records.append(
                {
                    "row": row,
                    "seed": seed,
                    "max_abs_probability_delta": delta,
                    "logloss_delta": float(log_loss(y, right) - log_loss(y, left)),
                    "roc_auc_delta": float(
                        roc_auc_score(y, right[:, 1]) - roc_auc_score(y, left[:, 1])
                    ),
                }
            )
    maximum = max(record["max_abs_probability_delta"] for record in records)
    passed = maximum <= tolerance
    if not passed:
        raise RuntimeError(
            f"row-reorder placebo changed predictions by {maximum:.3g}, tolerance={tolerance:.3g}"
        )
    return {
        "passed": True,
        "tolerance": tolerance,
        "max_abs_probability_delta": maximum,
        "records": records,
    }


def make_figure(
    task: str,
    columns: list[str],
    metrics: dict[str, dict[str, Any]],
    margin: float,
    decision: str,
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(len(columns))
    auc = np.asarray([metrics[column]["roc_auc"] for column in columns])
    auc_low = np.asarray([metrics[column]["roc_auc_ci95"][0] for column in columns])
    auc_high = np.asarray([metrics[column]["roc_auc_ci95"][1] for column in columns])
    axes[0].errorbar(
        x,
        auc,
        yerr=np.vstack([auc - auc_low, auc_high - auc]),
        fmt="o",
        capsize=4,
        color="steelblue",
    )
    axes[0].set_xticks(x, columns, rotation=35, ha="right")
    axes[0].set_ylabel("OOF ROC AUC (higher is better)")
    axes[0].set_title("A. official metric with stratified 95% intervals")
    axes[0].set_ylim(max(0.0, float(auc_low.min()) - 0.02), 1.002)
    axes[0].grid(axis="y", alpha=0.25)

    delta = np.asarray([metrics[column]["logloss_delta_vs_d0"] for column in columns])
    delta_low = np.asarray([metrics[column]["logloss_delta_ci95"][0] for column in columns])
    delta_high = np.asarray([metrics[column]["logloss_delta_ci95"][1] for column in columns])
    axes[1].axhspan(-margin, margin, color="seagreen", alpha=0.12, label="± equivalence margin")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].errorbar(
        x,
        delta,
        yerr=np.vstack([delta - delta_low, delta_high - delta]),
        fmt="o",
        capsize=4,
        color="darkorange",
    )
    axes[1].set_xticks(x, columns, rotation=35, ha="right")
    axes[1].set_ylabel("paired Δ binary log loss vs D0 (lower is better)")
    axes[1].set_title(
        f"B. data-effect equivalence decision: {decision.replace('_', ' ')}"
    )
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    figure.suptitle(f"{task}: preregistered no-external-data control")
    figure.tight_layout()
    output = Path(f"out/{task}_control_figure.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args()
    spec, spec_hash, canonical, results, classes, arrays, y = load_complete_artifacts(
        args.spec, "primary"
    )
    if spec.get("metric") != "binary_logloss_roc_auc" or len(classes) != 2:
        raise RuntimeError("Insults analysis requires the frozen binary metric and two classes")

    rows = list(spec["rows"])
    seeds = [int(value) for value in spec["seeds"]]
    baseline = str(spec["baseline_column"])
    placebo = str(spec["placebo_column"])
    substantive = [str(value) for value in spec["control_columns"]]
    figure_columns = substantive + [placebo]
    primary_row = str(spec["primary_control_row"])
    if primary_row not in rows or baseline not in substantive:
        raise RuntimeError("primary row or baseline is absent")
    if any(column not in spec["columns"] for column in figure_columns):
        raise RuntimeError("control or placebo column is absent")

    n_boot = int(spec.get("bootstrap_resamples", 2000))
    samples = class_stratified_samples(y, n_boot, int(spec["data_seed"]))
    probabilities = {
        column: np.mean(
            [arrays[(primary_row, column, seed)] for seed in seeds], axis=0
        )
        for column in figure_columns
    }
    baseline_probability = probabilities[baseline]
    column_metrics = {
        column: paired_column_metrics(
            y, baseline_probability, probabilities[column], samples
        )
        for column in figure_columns
    }
    margin = float(spec["equivalence_margin_logloss"])
    spread = equivalence_spread(
        y,
        {column: probabilities[column] for column in substantive},
        samples,
        margin,
    )
    placebo_result = placebo_audit(
        arrays,
        y,
        rows,
        seeds,
        baseline,
        placebo,
        float(spec["placebo_probability_tolerance"]),
    )

    row_context: dict[str, Any] = {}
    for row in rows:
        frame = results[results["row"] == row]
        grouped = frame.groupby("col").agg(
            mean_logloss=("cv_logloss", "mean"),
            mean_roc_auc=("cv_roc_auc", "mean"),
            mean_model_cpu_s=("model_cpu_s", "mean"),
        )
        scoped = grouped.loc[substantive]
        row_context[row] = {
            "columns": scoped.reset_index().to_dict(orient="records"),
            "mean_logloss_spread": float(
                scoped["mean_logloss"].max() - scoped["mean_logloss"].min()
            ),
        }

    costs = {}
    for column in figure_columns:
        selected = results[
            (results["row"] == primary_row) & (results["col"] == column)
        ]
        costs[column] = {
            "mean_model_cpu_s": float(selected["model_cpu_s"].mean()),
            "median_prep_cpu_s": float(
                results.loc[results["col"] == column, "prep_cpu_s"].median()
            ),
        }
        costs[column]["total_primary_cpu_s"] = (
            costs[column]["mean_model_cpu_s"] + costs[column]["median_prep_cpu_s"]
        )

    figure = make_figure(
        spec["task"], figure_columns, column_metrics, margin, spread["decision"]
    )
    summary = {
        "task": spec["task"],
        "execution_spec_hash": spec_hash,
        "n_original": len(canonical),
        "positive_rate": float(np.mean(y)),
        "class_order": classes,
        "primary_row": primary_row,
        "seed_ensemble": seeds,
        "column_metrics": column_metrics,
        "equivalence_spread": spread,
        "placebo": placebo_result,
        "row_context": row_context,
        "costs": costs,
        "figure": str(figure),
        "limitations": [
            "negative control does not reproduce DataMaster's external search setting",
            "equivalence is declared only by the preregistered log-loss margin",
            "ROC AUC and log loss answer different questions under class imbalance",
        ],
    }
    summary_path = Path(f"out/{spec['task']}_control_summary.json")
    text_path = Path(f"out/{spec['task']}_control_summary.txt")
    atomic_write_text(
        summary_path,
        json.dumps(json_safe(summary), indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    lines = [
        f"task: {spec['task']} (binary no-external-data control)",
        f"primary row: {primary_row}; seeds ensembled: {seeds}",
        (
            "log-loss spread: "
            f"{spread['observed_logloss_spread']:.6f}, CI95={spread['bootstrap_ci95']}, "
            f"margin={margin:.6f}, decision={spread['decision']}"
        ),
        (
            "placebo: passed; max |probability delta|="
            f"{placebo_result['max_abs_probability_delta']:.3g}"
        ),
    ]
    for column in figure_columns:
        value = column_metrics[column]
        lines.append(
            f"{column}: ROC_AUC={value['roc_auc']:.6f} "
            f"(CI95={value['roc_auc_ci95']}), logloss={value['logloss']:.6f}, "
            f"delta_vs_D0={value['logloss_delta_vs_d0']:+.6f}"
        )
    lines.append("interpretation: retain equivalent, nonzero, or inconclusive outcome exactly as computed")
    atomic_write_text(text_path, "\n".join(lines) + "\n")
    atomic_write_text(Path("out/summary_insults.txt"), "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
