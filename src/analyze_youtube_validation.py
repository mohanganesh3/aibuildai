#!/usr/bin/env python3
"""Analyze the prospectively frozen grouped-domain external-data validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss, roc_auc_score

try:
    from .analyze import load_complete_artifacts
    from .run_grid import atomic_write_json, sha256_file, stable_json_hash
except ImportError:
    from analyze import load_complete_artifacts
    from run_grid import atomic_write_json, sha256_file, stable_json_hash


Cell = tuple[str, str]


def cell_means(results: pd.DataFrame) -> tuple[dict[Cell, float], dict[Cell, float]]:
    grouped = results.groupby(["row", "col"], sort=False)
    losses = {
        (str(row), str(column)): float(group["cv_logloss"].mean())
        for (row, column), group in grouped
    }
    costs = {
        (str(row), str(column)): float(group["cpu_s"].sum())
        for (row, column), group in grouped
    }
    return losses, costs


def additive_from_cross(
    *,
    rows: list[str],
    columns: list[str],
    anchor: str,
    baseline: str,
    losses: Mapping[Cell, float],
) -> tuple[dict[Cell, float], list[Cell]]:
    cross = [
        (anchor, baseline),
        *((row, baseline) for row in rows if row != anchor),
        *((anchor, column) for column in columns if column != baseline),
    ]
    root = float(losses[(anchor, baseline)])
    prediction = {
        (row, column): float(
            losses[(row, baseline)] + losses[(anchor, column)] - root
        )
        for row in rows
        for column in columns
    }
    return prediction, cross


def _best_cell(cells: list[Cell], losses: Mapping[Cell, float], rank: Mapping[Cell, int]) -> Cell:
    return min(cells, key=lambda cell: (float(losses[cell]), int(rank[cell])))


def matched_systems(
    *,
    spec: Mapping[str, Any],
    losses: Mapping[Cell, float],
    costs: Mapping[Cell, float],
    live_summary: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = list(map(str, spec["rows"]))
    columns = list(map(str, spec["columns"]))
    anchor = str(spec["anchor_row"])
    baseline = str(spec["baseline_column"])
    all_cells = [(row, column) for row in rows for column in columns]
    rank = {cell: index for index, cell in enumerate(all_cells)}
    oracle = _best_cell(all_cells, losses, rank)
    oracle_loss = float(losses[oracle])
    prediction, cross = additive_from_cross(
        rows=rows,
        columns=columns,
        anchor=anchor,
        baseline=baseline,
        losses=losses,
    )
    a_cells = [(row, baseline) for row in rows]
    d_cells = [(anchor, column) for column in columns]
    a_best = _best_cell(a_cells, losses, rank)
    seq_cells = list(dict.fromkeys([*a_cells, *((a_best[0], column) for column in columns)]))
    add_selected = min(all_cells, key=lambda cell: (prediction[cell], rank[cell]))
    live_cells = [
        (str(value["cell"][0]), str(value["cell"][1]))
        for value in live_summary["observations"]
    ]
    live_selected = tuple(map(str, live_summary["selected_cell"]))
    if live_selected not in live_cells:
        raise RuntimeError("live scheduler selected an unobserved cell")
    systems_def: dict[str, tuple[list[Cell], Cell]] = {
        "C0": ([(anchor, baseline)], (anchor, baseline)),
        "A": (a_cells, _best_cell(a_cells, losses, rank)),
        "D": (d_cells, _best_cell(d_cells, losses, rank)),
        "SEQ": (seq_cells, _best_cell(seq_cells, losses, rank)),
        "ADD": (cross, add_selected),
        "U2": (live_cells, live_selected),
        "X": (all_cells, oracle),
    }
    systems: dict[str, Any] = {}
    for name, (evaluated, selected) in systems_def.items():
        observed_best = _best_cell(evaluated, losses, rank)
        systems[name] = {
            "cells_evaluated": len(evaluated),
            "cell_fraction": float(len(evaluated) / len(all_cells)),
            "process_cost_s": float(sum(costs[cell] for cell in evaluated)),
            "best_observed_cell": list(observed_best),
            "best_observed_loss": float(losses[observed_best]),
            "selected_cell": list(selected),
            "selected_loss": float(losses[selected]),
            "selection_regret_vs_X": float(losses[selected] - oracle_loss),
            "evaluated_cells": [list(cell) for cell in evaluated],
        }

    unobserved = [cell for cell in all_cells if cell not in cross]
    errors = np.asarray([prediction[cell] - losses[cell] for cell in unobserved])
    structural = {
        "cross_cells": len(cross),
        "unobserved_cells": len(unobserved),
        "completion_rmse": float(np.sqrt(np.mean(errors**2))),
        "completion_mae": float(np.mean(np.abs(errors))),
        "max_abs_error": float(np.max(np.abs(errors))),
        "additive_selected_cell": list(add_selected),
        "additive_selection_regret": float(losses[add_selected] - oracle_loss),
        "oracle_cell": list(oracle),
        "oracle_loss": oracle_loss,
    }
    return systems, structural


def hierarchical_video_bootstrap(
    *,
    y: np.ndarray,
    groups: np.ndarray,
    baseline_probability: np.ndarray,
    candidate_probability: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if len(y) != len(groups) or baseline_probability.shape != candidate_probability.shape:
        raise ValueError("bootstrap arrays are not aligned")
    unique_groups = sorted(set(map(str, groups)))
    if len(unique_groups) < 2:
        raise ValueError("hierarchical bootstrap needs at least two groups")
    baseline_example = -np.log(
        np.clip(baseline_probability[np.arange(len(y)), y], 1e-15, 1.0)
    )
    candidate_example = -np.log(
        np.clip(candidate_probability[np.arange(len(y)), y], 1e-15, 1.0)
    )
    delta_example = candidate_example - baseline_example
    indices_by_group_label = {
        (group, label): np.flatnonzero((groups.astype(str) == group) & (y == label))
        for group in unique_groups
        for label in sorted(np.unique(y))
    }
    rng = np.random.default_rng(seed)
    loss_delta = np.empty(n_boot, dtype=float)
    auc_delta = np.empty(n_boot, dtype=float)
    for iteration in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_parts: list[np.ndarray] = []
        for group in sampled_groups:
            for label in sorted(np.unique(y)):
                pool = indices_by_group_label[(str(group), int(label))]
                if len(pool):
                    sampled_parts.append(rng.choice(pool, size=len(pool), replace=True))
        sampled = np.concatenate(sampled_parts)
        loss_delta[iteration] = float(delta_example[sampled].mean())
        auc_delta[iteration] = float(
            roc_auc_score(y[sampled], candidate_probability[sampled, 1])
            - roc_auc_score(y[sampled], baseline_probability[sampled, 1])
        )
    interval = lambda values: [
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    ]
    return {
        "method": "paired_hierarchical_video_then_within_video_class_bootstrap",
        "groups": unique_groups,
        "n_groups": len(unique_groups),
        "resamples": n_boot,
        "logloss_delta_ci95": interval(loss_delta),
        "roc_auc_delta_ci95": interval(auc_delta),
    }


def paired_grouped_effect(
    *,
    y: np.ndarray,
    groups: np.ndarray,
    baseline_probability: np.ndarray,
    candidate_probability: np.ndarray,
    n_boot: int,
    seed: int,
    directional_threshold: float,
) -> dict[str, Any]:
    baseline_loss = float(log_loss(y, baseline_probability, labels=[0, 1]))
    candidate_loss = float(log_loss(y, candidate_probability, labels=[0, 1]))
    baseline_auc = float(roc_auc_score(y, baseline_probability[:, 1]))
    candidate_auc = float(roc_auc_score(y, candidate_probability[:, 1]))
    per_group: dict[str, Any] = {}
    for group in sorted(set(map(str, groups))):
        selected = groups.astype(str) == group
        per_group[group] = {
            "n": int(selected.sum()),
            "baseline_logloss": float(
                log_loss(y[selected], baseline_probability[selected], labels=[0, 1])
            ),
            "candidate_logloss": float(
                log_loss(y[selected], candidate_probability[selected], labels=[0, 1])
            ),
        }
        per_group[group]["logloss_delta"] = float(
            per_group[group]["candidate_logloss"]
            - per_group[group]["baseline_logloss"]
        )
    worst_baseline = max(value["baseline_logloss"] for value in per_group.values())
    worst_candidate = max(value["candidate_logloss"] for value in per_group.values())
    bootstrap = hierarchical_video_bootstrap(
        y=y,
        groups=groups,
        baseline_probability=baseline_probability,
        candidate_probability=candidate_probability,
        n_boot=n_boot,
        seed=seed,
    )
    delta = candidate_loss - baseline_loss
    return {
        "baseline_logloss": baseline_loss,
        "candidate_logloss": candidate_loss,
        "logloss_delta": float(delta),
        "directional_threshold": float(directional_threshold),
        "directional_threshold_met": bool(delta <= directional_threshold),
        "baseline_roc_auc": baseline_auc,
        "candidate_roc_auc": candidate_auc,
        "roc_auc_delta": float(candidate_auc - baseline_auc),
        "worst_group_baseline_logloss": float(worst_baseline),
        "worst_group_candidate_logloss": float(worst_candidate),
        "worst_group_logloss_delta": float(worst_candidate - worst_baseline),
        "per_group": per_group,
        "bootstrap": bootstrap,
    }


def random_matched_replays(
    *,
    all_cells: list[Cell],
    losses: Mapping[Cell, float],
    costs: Mapping[Cell, float],
    oracle_loss: float,
    u_cells: int,
    u_cost: float,
    n_replays: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    count_regret = np.empty(n_replays, dtype=float)
    count_cost = np.empty(n_replays, dtype=float)
    budget_regret = np.empty(n_replays, dtype=float)
    budget_cells = np.empty(n_replays, dtype=int)
    for index in range(n_replays):
        order = rng.permutation(len(all_cells))
        count_selected = [all_cells[int(value)] for value in order[:u_cells]]
        count_regret[index] = min(losses[cell] for cell in count_selected) - oracle_loss
        count_cost[index] = sum(costs[cell] for cell in count_selected)
        selected: list[Cell] = []
        spent = 0.0
        for value in order:
            cell = all_cells[int(value)]
            if selected and spent + costs[cell] > u_cost:
                continue
            if not selected and costs[cell] > u_cost:
                continue
            selected.append(cell)
            spent += costs[cell]
        if not selected:
            raise RuntimeError("random cost envelope could not admit any cell")
        budget_regret[index] = min(losses[cell] for cell in selected) - oracle_loss
        budget_cells[index] = len(selected)

    def summary(values: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "q025": float(np.quantile(values, 0.025)),
            "q975": float(np.quantile(values, 0.975)),
        }

    return {
        "replays": n_replays,
        "seed": seed,
        "count_matched": {
            "logical_cells": u_cells,
            "selection_regret": summary(count_regret),
            "process_cost_s": summary(count_cost),
        },
        "measured_cost_envelope": {
            "process_cost_s": u_cost,
            "selection_regret": summary(budget_regret),
            "logical_cells": summary(budget_cells.astype(float)),
        },
        "raw_identity_sha256": stable_json_hash(
            {
                "count_regret": count_regret.tolist(),
                "count_cost": count_cost.tolist(),
                "budget_regret": budget_regret.tolist(),
                "budget_cells": budget_cells.tolist(),
            }
        ),
    }


def analyze(
    *,
    spec: dict[str, Any],
    canonical: pd.DataFrame,
    results: pd.DataFrame,
    arrays: dict[tuple[str, str, int], np.ndarray],
    y: np.ndarray,
    live_summary: dict[str, Any],
) -> dict[str, Any]:
    rows = list(map(str, spec["rows"]))
    columns = list(map(str, spec["columns"]))
    seeds = list(map(int, spec["seeds"]))
    losses, costs = cell_means(results)
    systems, structural = matched_systems(
        spec=spec, losses=losses, costs=costs, live_summary=live_summary
    )
    ensembles = {
        (row, column): np.mean(
            [arrays[(row, column, seed)] for seed in seeds], axis=0
        )
        for row in rows
        for column in columns
    }
    groups = canonical["original_id"].astype(str).str.split(":", n=1).str[0].to_numpy()
    primary_row = str(spec["primary_control_row"])
    baseline = str(spec["baseline_column"])
    external_primary = paired_grouped_effect(
        y=y,
        groups=groups,
        baseline_probability=ensembles[(primary_row, baseline)],
        candidate_probability=ensembles[(primary_row, "D5_external_075")],
        n_boot=int(spec["bootstrap_resamples"]),
        seed=int(spec["data_seed"]),
        directional_threshold=-0.002,
    )
    external_dose = paired_grouped_effect(
        y=y,
        groups=groups,
        baseline_probability=ensembles[(primary_row, baseline)],
        candidate_probability=ensembles[(primary_row, "D4_external_025")],
        n_boot=int(spec["bootstrap_resamples"]),
        seed=int(spec["data_seed"]) + 1,
        directional_threshold=-0.002,
    )
    all_cells = [(row, column) for row in rows for column in columns]
    random = random_matched_replays(
        all_cells=all_cells,
        losses=losses,
        costs=costs,
        oracle_loss=float(structural["oracle_loss"]),
        u_cells=int(systems["U2"]["cells_evaluated"]),
        u_cost=float(systems["U2"]["process_cost_s"]),
        n_replays=int(spec["scheduler_v2"]["random_replays"]),
        seed=int(spec["scheduler_v2"]["random_seed"]),
    )
    target_regret = float(spec["scheduler_v2"]["target_regret_logloss"])
    scheduler_pass = bool(
        systems["U2"]["selection_regret_vs_X"] <= target_regret
        and systems["U2"]["cells_evaluated"]
        <= len(rows) + len(columns) - 1
        + int(spec["scheduler_v2"]["max_interaction_probes"])
    )
    return {
        "schema_version": 1,
        "task": spec["task"],
        "analysis_role": "prospective_grouped_domain_external_validation",
        "n_original": int(len(canonical)),
        "n_video_groups": int(len(set(groups))),
        "rows": rows,
        "columns": columns,
        "seeds": seeds,
        "logical_cells": len(all_cells),
        "systems": systems,
        "structural_completion": structural,
        "random_matched_replays": random,
        "primary_scheduler_decision": {
            "target_regret": target_regret,
            "max_cells": len(rows) + len(columns) - 1
            + int(spec["scheduler_v2"]["max_interaction_probes"]),
            "passed": scheduler_pass,
            "observed_regret": systems["U2"]["selection_regret_vs_X"],
            "observed_cells": systems["U2"]["cells_evaluated"],
            "u2_minus_seq_regret": float(
                systems["U2"]["selection_regret_vs_X"]
                - systems["SEQ"]["selection_regret_vs_X"]
            ),
            "u2_to_seq_cost_ratio": float(
                systems["U2"]["process_cost_s"] / systems["SEQ"]["process_cost_s"]
            ),
        },
        "primary_external_effect": external_primary,
        "external_dose_025_diagnostic": external_dose,
        "interpretation_constraints": [
            "actual AIBuildAI product performance is unavailable; A is a bounded model-arm surrogate",
            "the controlled algorithm plugin is not an AIBuildAI-emitted candidate",
            "five video groups support only descriptive grouped uncertainty",
            "one prospective target cannot establish universal scheduler or data-transfer superiority",
            "all cells and systems are retained regardless of direction",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--live-summary", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    spec, execution_hash, canonical, results, classes, arrays, y = (
        load_complete_artifacts(args.spec, "all")
    )
    if classes != ["ham", "spam"]:
        raise RuntimeError("YouTube validation requires frozen ham/spam class order")
    live_summary = json.loads(args.live_summary.read_text(encoding="utf-8"))
    summary = analyze(
        spec=spec,
        canonical=canonical,
        results=results,
        arrays=arrays,
        y=y,
        live_summary=live_summary,
    )
    summary["execution_spec_sha256"] = execution_hash
    summary["spec_file_sha256"] = sha256_file(args.spec)
    summary["results_sha256"] = sha256_file(Path(f"out/{spec['task']}_results.csv"))
    summary["live_summary_sha256"] = sha256_file(args.live_summary)
    output = args.output or Path(f"out/{spec['task']}_analysis.json")
    atomic_write_json(output, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
