#!/usr/bin/env python3
"""Analyze the preregistered fixed-row AIBuildAI/DataMaster product ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

try:
    from .analyze import load_complete_artifacts, stratified_bootstrap_difference
    from .run_grid import atomic_write_text
except ImportError:
    from analyze import load_complete_artifacts, stratified_bootstrap_difference
    from run_grid import atomic_write_text


class ProductAnalysisError(RuntimeError):
    pass


Cell = tuple[str, str, int]


def per_example_logloss(y: np.ndarray, probability: np.ndarray) -> np.ndarray:
    if probability.ndim != 2 or probability.shape[0] != len(y):
        raise ProductAnalysisError("probability array has incompatible shape")
    if probability.shape[1] != len(np.unique(y)):
        raise ProductAnalysisError("probability class dimension is incompatible")
    return -np.log(np.clip(probability[np.arange(len(y)), y], 1e-15, 1.0))


def _keys_as_lists(keys: list[Cell]) -> list[list[Any]]:
    return [[row, column, int(seed)] for row, column, seed in keys]


def _blend(arrays: Mapping[Cell, np.ndarray], keys: list[Cell]) -> np.ndarray:
    missing = [key for key in keys if key not in arrays]
    if missing:
        raise ProductAnalysisError(f"missing preregistered OOF members: {missing}")
    values = [np.asarray(arrays[key], dtype=np.float64) for key in keys]
    if any(value.shape != values[0].shape for value in values[1:]):
        raise ProductAnalysisError("OOF member shapes disagree")
    blended = np.mean(values, axis=0)
    blended /= blended.sum(axis=1, keepdims=True)
    return blended


def _cell_record(results: pd.DataFrame, key: Cell) -> pd.Series:
    row, column, seed = key
    selected = results.loc[
        (results["row"] == row)
        & (results["col"] == column)
        & (results["seed"] == seed)
    ]
    if len(selected) != 1:
        raise ProductAnalysisError(f"expected one result record for {key}, found {len(selected)}")
    return selected.iloc[0]


def ensemble_cpu_cost(results: pd.DataFrame, keys: list[Cell]) -> float:
    total = 0.0
    seen_columns: set[str] = set()
    for key in keys:
        record = _cell_record(results, key)
        if "model_cpu_s" not in record:
            raise ProductAnalysisError("results lack model_cpu_s")
        total += float(record["model_cpu_s"])
        column = key[1]
        if column not in seen_columns:
            if "prep_cpu_s" not in results:
                raise ProductAnalysisError("results lack prep_cpu_s")
            total += float(results.loc[results["col"] == column, "prep_cpu_s"].median())
            seen_columns.add(column)
    return total


def ensemble_wall_cost(results: pd.DataFrame, keys: list[Cell]) -> float:
    total = 0.0
    seen_columns: set[str] = set()
    for key in keys:
        record = _cell_record(results, key)
        if "model_wall_s" not in record:
            raise ProductAnalysisError("results lack model_wall_s")
        total += float(record["model_wall_s"])
        column = key[1]
        if column not in seen_columns:
            if "prep_wall_s" not in results:
                raise ProductAnalysisError("results lack prep_wall_s")
            total += float(results.loc[results["col"] == column, "prep_wall_s"].median())
            seen_columns.add(column)
    return total


def paired_delta(
    candidate: np.ndarray,
    reference: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    candidate_loss = per_example_logloss(y, candidate)
    reference_loss = per_example_logloss(y, reference)
    point, low, high = stratified_bootstrap_difference(
        candidate_loss, reference_loss, y, n_boot, seed
    )
    return {
        "candidate_minus_reference_logloss": point,
        "paired_stratified_ci95": [low, high],
        "direction": "negative_favors_candidate",
    }


def analyze_product_ablation(
    spec: Mapping[str, Any],
    arrays: Mapping[Cell, np.ndarray],
    y: np.ndarray,
    results: pd.DataFrame,
) -> dict[str, Any]:
    row = str(spec.get("primary_product_row", ""))
    baseline = str(spec.get("baseline_column", "D0_baseline"))
    seed_members = [int(value) for value in spec.get("before_seed_members", [])]
    data_members = [str(value) for value in spec.get("after_data_members", [])]
    agent_column = str(spec.get("data_agent_column", ""))
    if not row or row not in spec.get("rows", {}):
        raise ProductAnalysisError("product spec lacks the primary product row")
    if not seed_members or not data_members or len(seed_members) != len(data_members):
        raise ProductAnalysisError("before/after ensembles must have equal nonzero member counts")
    if seed_members[0] not in [int(value) for value in spec.get("seeds", [])]:
        raise ProductAnalysisError("product ensemble seed is absent from the spec")
    if not agent_column or agent_column not in spec.get("columns", {}):
        raise ProductAnalysisError("product spec lacks the frozen data-agent column")

    before_keys = [(row, baseline, seed) for seed in seed_members]
    after_keys = [(row, column, seed_members[0]) for column in data_members]
    agent_keys = [(row, agent_column, seed) for seed in seed_members]
    before = _blend(arrays, before_keys)
    after = _blend(arrays, after_keys)
    agent = _blend(arrays, agent_keys)
    d0_seed0 = _blend(arrays, [(row, baseline, seed_members[0])])
    agent_seed0 = _blend(arrays, [(row, agent_column, seed_members[0])])
    n_boot = int(spec.get("bootstrap_resamples", 2000))
    bootstrap_seed = int(spec.get("data_seed", 20260710))

    def losses(keys: list[Cell]) -> list[float]:
        return [
            float(log_loss(y, arrays[key], labels=list(range(arrays[key].shape[1]))))
            for key in keys
        ]

    before_loss = float(log_loss(y, before, labels=list(range(before.shape[1]))))
    after_loss = float(log_loss(y, after, labels=list(range(after.shape[1]))))
    agent_loss = float(log_loss(y, agent, labels=list(range(agent.shape[1]))))
    agent_seed0_loss = float(
        log_loss(y, agent_seed0, labels=list(range(agent_seed0.shape[1])))
    )
    artifacts = dict(spec.get("product_artifacts", {}))
    algorithm_origin = str(artifacts.get("algorithm_origin", "aibuildai_algorithm"))
    controlled_bridge = algorithm_origin == "controlled_bridge_algorithm"
    origin_label = "controlled bridge algorithm" if controlled_bridge else "AIBuildAI algorithm"
    process_cpu_status = (
        "unavailable_joblib_descendants_excluded_from_RUSAGE_SELF"
        if controlled_bridge
        else "available_parent_process_accounting"
    )

    def process_cpu(keys: list[Cell]) -> float | None:
        return None if controlled_bridge else ensemble_cpu_cost(results, keys)

    return {
        "task": spec.get("task"),
        "comparison_role": (
            "controlled_bridge_data_ablation_not_aibuildai_product_performance"
            if controlled_bridge
            else "fixed_algorithm_causal_ablation_not_complete_unified_system"
        ),
        "algorithm_origin": algorithm_origin,
        "algorithm_row": row,
        "algorithm_sha256": artifacts.get(
            "algorithm_sha256", artifacts.get("aibuildai_candidate_sha256")
        ),
        "datamaster_loader_sha256": artifacts.get("datamaster_loader_sha256"),
        "cost_accounting": {
            "process_cpu_status": process_cpu_status,
            "wall_time_status": "available",
            "note": (
                "The controlled plugin uses persistent joblib children; per-cell RUSAGE_SELF "
                "excludes descendant CPU. Controlled CPU comparisons are suppressed rather than "
                "estimated. Canonical primary-grid process CPU remains the scheduler cost basis."
                if controlled_bridge
                else "Per-cell parent-process CPU accounting is available."
            ),
        },
        "before": {
            "definition": f"same {origin_label} on D0 across preregistered model seeds",
            "members": _keys_as_lists(before_keys),
            "component_logloss": losses(before_keys),
            "ensemble_logloss": before_loss,
            "diversity_dividend": float(np.mean(losses(before_keys)) - before_loss),
            "process_cpu_s": process_cpu(before_keys),
            "wall_s": ensemble_wall_cost(results, before_keys),
        },
        "after": {
            "definition": f"same {origin_label} across predeclared D0/D1/D3 data states",
            "members": _keys_as_lists(after_keys),
            "component_logloss": losses(after_keys),
            "ensemble_logloss": after_loss,
            "diversity_dividend": float(np.mean(losses(after_keys)) - after_loss),
            "process_cpu_s": process_cpu(after_keys),
            "wall_s": ensemble_wall_cost(results, after_keys),
            "paired_vs_before": paired_delta(
                after, before, y, n_boot=n_boot, seed=bootstrap_seed
            ),
        },
        "frozen_data_agent": {
            "definition": "one pre-outcome DataMaster/Sarvam loader state, reported separately",
            "members": _keys_as_lists(agent_keys),
            "seed0_logloss": agent_seed0_loss,
            "seed_ensemble_logloss": agent_loss,
            "seed_ensemble_process_cpu_s": process_cpu(agent_keys),
            "seed_ensemble_wall_s": ensemble_wall_cost(results, agent_keys),
            "seed0_paired_vs_d0_seed0": paired_delta(
                agent_seed0, d0_seed0, y, n_boot=n_boot, seed=bootstrap_seed + 1
            ),
            "seed_ensemble_paired_vs_before": paired_delta(
                agent, before, y, n_boot=n_boot, seed=bootstrap_seed + 2
            ),
        },
        "interpretation_rule": (
            "Report all components and intervals; controlled bridge scores are not AIBuildAI "
            "performance, descendant CPU is unavailable, and this ablation cannot by itself be "
            "labeled the unified system."
            if controlled_bridge
            else "Report all components and intervals; this ablation cannot by itself be labeled "
            "the unified AIBuildAI-DataMaster system."
        ),
    }


def make_figure(summary: Mapping[str, Any], output: Path) -> None:
    before = summary["before"]
    after = summary["after"]
    agent = summary["frozen_data_agent"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].bar(
        ["D0 seed\nensemble", "D0/D1/D3\ndata ensemble", "agent-state\nseed ensemble"],
        [
            before["ensemble_logloss"],
            after["ensemble_logloss"],
            agent["seed_ensemble_logloss"],
        ],
        color=["steelblue", "darkorange", "seagreen"],
    )
    axes[0].set_ylabel("OOF multiclass log loss (lower is better)")
    axes[0].set_title(
        "A. preregistered controlled data ablation"
        if summary.get("algorithm_origin") == "controlled_bridge_algorithm"
        else "A. preregistered fixed-row product ablation"
    )
    axes[0].grid(axis="y", alpha=0.25)

    comparisons = [after["paired_vs_before"], agent["seed_ensemble_paired_vs_before"]]
    point = np.asarray([item["candidate_minus_reference_logloss"] for item in comparisons])
    low = np.asarray([item["paired_stratified_ci95"][0] for item in comparisons])
    high = np.asarray([item["paired_stratified_ci95"][1] for item in comparisons])
    x = np.arange(2)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].errorbar(
        x,
        point,
        yerr=np.vstack([point - low, high - point]),
        fmt="o",
        capsize=5,
        color="darkslateblue",
    )
    axes[1].set_xticks(x, ["data ensemble\n− before", "agent ensemble\n− before"])
    axes[1].set_ylabel("paired Δ OOF log loss (negative is better)")
    axes[1].set_title("B. paired stratified 95% intervals")
    axes[1].grid(axis="y", alpha=0.25)
    title = (
        "Controlled bridge: fixed-algorithm data contribution"
        if summary.get("algorithm_origin") == "controlled_bridge_algorithm"
        else "AIBuildAI candidate: fixed-algorithm data contribution"
    )
    figure.suptitle(title)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec", type=Path, default=Path("configs/grid_spec_spooky_product.yaml")
    )
    args = parser.parse_args()
    spec, _spec_hash, canonical, results, classes, arrays, y = load_complete_artifacts(
        args.spec, "primary"
    )
    summary = analyze_product_ablation(spec, arrays, y, results)
    figure = Path(f"out/{spec['task']}_comparison.png")
    make_figure(summary, figure)
    summary["n_original"] = int(len(canonical))
    summary["class_order"] = list(classes)
    summary["figure"] = str(figure)
    json_path = Path(f"out/{spec['task']}_comparison.json")
    text_path = Path(f"out/{spec['task']}_comparison.txt")
    atomic_write_text(
        json_path,
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    lines = [
        f"task: {spec['task']}",
        f"before D0 seed ensemble logloss: {summary['before']['ensemble_logloss']:.6f}",
        f"after D0/D1/D3 data ensemble logloss: {summary['after']['ensemble_logloss']:.6f}",
        (
            "after-minus-before paired delta: "
            f"{summary['after']['paired_vs_before']['candidate_minus_reference_logloss']:+.6f} "
            f"CI95={summary['after']['paired_vs_before']['paired_stratified_ci95']}"
        ),
        f"frozen data-agent seed ensemble logloss: {summary['frozen_data_agent']['seed_ensemble_logloss']:.6f}",
        (
            "interpretation: controlled bridge data ablation; not AIBuildAI product "
            "performance or the complete unified scheduler"
            if summary["algorithm_origin"] == "controlled_bridge_algorithm"
            else "interpretation: fixed-row causal ablation; not the complete unified scheduler"
        ),
    ]
    atomic_write_text(text_path, "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
