#!/usr/bin/env python3
"""Analyze aligned score-matrix artifacts under the preregistered protocol."""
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
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import log_loss, mean_squared_error, r2_score

try:  # package import during tests
    from .run_grid import (
        atomic_write_text,
        build_fold_manifest,
        cell_paths,
        load_sources,
        load_spec,
        scientific_spec_hash,
        stable_json_hash,
        validate_saved_cell,
    )
except ImportError:  # direct execution: python src/analyze.py
    from run_grid import (
        atomic_write_text,
        build_fold_manifest,
        cell_paths,
        load_sources,
        load_spec,
        scientific_spec_hash,
        stable_json_hash,
        validate_saved_cell,
    )


def scope_columns(spec: dict[str, Any], scope: str) -> list[str]:
    columns = []
    for name, cfg in spec["columns"].items():
        external = cfg.get("op") in {"gutenberg_external", "approved_external_csv"}
        if scope == "primary" and external:
            continue
        columns.append(name)
    return columns


def load_complete_artifacts(
    spec_path: Path, scope: str
) -> tuple[
    dict[str, Any],
    str,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    dict[tuple[str, str, int], np.ndarray],
    np.ndarray,
]:
    spec, spec_hash = load_spec(spec_path)
    canonical, _, source_hashes = load_sources(spec)
    manifest, classes, fold_hash = build_fold_manifest(
        canonical, spec, source_hashes["train"]
    )
    columns = scope_columns(spec, scope)
    expected = {
        (row, col, int(seed))
        for row in spec["rows"]
        for col in columns
        for seed in spec["seeds"]
    }
    results_path = Path(f"out/{spec['task']}_results.csv")
    if not results_path.exists():
        raise RuntimeError(f"missing {results_path}")
    results = pd.read_csv(results_path)
    if results.duplicated(["row", "col", "seed"]).any():
        raise RuntimeError("duplicate cells in results.csv")
    present = {
        (str(row.row), str(row.col), int(row.seed))
        for row in results.itertuples(index=False)
        if str(row.col) in columns
    }
    missing, extra = expected - present, present - expected
    if missing or extra:
        raise RuntimeError(
            f"incomplete {scope} matrix: missing={sorted(missing)[:10]} "
            f"({len(missing)}), extra={sorted(extra)[:10]} ({len(extra)})"
        )
    results = results[results["col"].isin(columns)].copy()
    ids_hash = stable_json_hash(canonical["original_id"].astype(str).tolist())
    arrays: dict[tuple[str, str, int], np.ndarray] = {}
    class_to_int = {label: idx for idx, label in enumerate(classes)}
    y = canonical["label"].map(class_to_int).to_numpy(dtype=int)
    for key in sorted(expected):
        row, col, seed = key
        paths = cell_paths(spec["task"], row, col, seed)
        validate_saved_cell(
            paths, len(canonical), classes, ids_hash, fold_hash, spec_hash, y
        )
        proba = np.load(paths["oof"], allow_pickle=False)
        measured = float(
            results.loc[
                (results["row"] == row)
                & (results["col"] == col)
                & (results["seed"] == seed),
                "cv_logloss",
            ].iloc[0]
        )
        recomputed = float(log_loss(y, proba, labels=list(range(len(classes)))))
        if not math.isclose(measured, recomputed, rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"score/OOF mismatch for {key}: {measured} != {recomputed}")
        arrays[key] = proba
    return spec, spec_hash, canonical, results, classes, arrays, y


def additive_fit(matrix: pd.DataFrame) -> dict[str, Any]:
    values = matrix.to_numpy(dtype=float)
    mu = float(values.mean())
    row_effect = values.mean(axis=1) - mu
    col_effect = values.mean(axis=0) - mu
    prediction = mu + row_effect[:, None] + col_effect[None, :]
    residual = values - prediction
    row_prediction = mu + row_effect[:, None] + np.zeros((1, values.shape[1]))
    ss_total = float(((values - mu) ** 2).sum())
    additive_sse = float((residual**2).sum())
    row_sse = float(((values - row_prediction) ** 2).sum())
    additive_r2 = 1.0 - additive_sse / ss_total if ss_total else 1.0
    row_r2 = (
        1.0 - row_sse / ss_total
        if ss_total
        else 1.0
    )
    partial_r2 = (row_sse - additive_sse) / row_sse if row_sse else 0.0
    return {
        "mu": mu,
        "prediction": prediction,
        "residual": residual,
        "r2": additive_r2,
        "row_only_r2": row_r2,
        "r2_gain_over_row_only": additive_r2 - row_r2,
        "partial_r2": partial_r2,
        "interaction_rmse": float(np.sqrt(np.mean(residual**2))),
        "interaction_variance_fraction": float(np.var(residual) / np.var(values))
        if np.var(values)
        else 0.0,
    }


def additive_loocv(matrix: pd.DataFrame) -> dict[str, float]:
    row_names, col_names = list(matrix.index), list(matrix.columns)
    observations = [
        (row, col, float(matrix.loc[row, col]))
        for row in row_names
        for col in col_names
    ]

    def design(row: str, col: str) -> list[float]:
        return (
            [1.0]
            + [float(row == name) for name in row_names[1:]]
            + [float(col == name) for name in col_names[1:]]
        )

    truth, predicted = [], []
    for held_index, (held_row, held_col, held_value) in enumerate(observations):
        train = [item for idx, item in enumerate(observations) if idx != held_index]
        x = np.asarray([design(row, col) for row, col, _ in train], dtype=float)
        target = np.asarray([value for _, _, value in train], dtype=float)
        coefficients, *_ = np.linalg.lstsq(x, target, rcond=None)
        predicted.append(float(np.asarray(design(held_row, held_col)) @ coefficients))
        truth.append(held_value)
    return {
        "loocv_r2": float(r2_score(truth, predicted)),
        "loocv_rmse": float(mean_squared_error(truth, predicted) ** 0.5),
    }


def cross_completion(
    matrix: pd.DataFrame, anchor: str, baseline: str
) -> dict[str, Any]:
    if anchor not in matrix.index or baseline not in matrix.columns:
        raise RuntimeError("anchor/baseline absent from matrix")
    prediction = pd.DataFrame(index=matrix.index, columns=matrix.columns, dtype=float)
    for row in matrix.index:
        for col in matrix.columns:
            prediction.loc[row, col] = (
                matrix.loc[row, baseline]
                + matrix.loc[anchor, col]
                - matrix.loc[anchor, baseline]
            )
    holdout = [
        (row, col)
        for row in matrix.index
        if row != anchor
        for col in matrix.columns
        if col != baseline
    ]
    actual = np.asarray([matrix.loc[row, col] for row, col in holdout], dtype=float)
    predicted = np.asarray(
        [prediction.loc[row, col] for row, col in holdout], dtype=float
    )
    observed_cross = [
        float(matrix.loc[row, baseline]) for row in matrix.index
    ] + [
        float(matrix.loc[anchor, col])
        for col in matrix.columns
        if col != baseline
    ]
    global_mean = float(np.mean(observed_cross))
    row_only = np.asarray([matrix.loc[row, baseline] for row, _ in holdout])
    col_only = np.asarray([matrix.loc[anchor, col] for _, col in holdout])
    chosen = min(holdout, key=lambda item: float(prediction.loc[item[0], item[1]]))
    best_actual = float(min(matrix.loc[row, col] for row, col in holdout))
    return {
        "prediction": prediction,
        "holdout_n": len(holdout),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "mae": float(np.mean(np.abs(actual - predicted))),
        "global_mean_rmse": float(np.sqrt(np.mean((actual - global_mean) ** 2))),
        "row_only_rmse": float(mean_squared_error(actual, row_only) ** 0.5),
        "column_only_rmse": float(mean_squared_error(actual, col_only) ** 0.5),
        "selected_cell": chosen,
        "selected_actual": float(matrix.loc[chosen[0], chosen[1]]),
        "selection_regret": float(matrix.loc[chosen[0], chosen[1]] - best_actual),
    }


def safe_correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(pearsonr(x, y)[0] if method == "pearson" else spearmanr(x, y)[0])


def sarvam_prior_calibration(
    priors: dict[str, Any],
    matrix: pd.DataFrame,
    results: pd.DataFrame,
    rows: list[str],
    columns: list[str],
    baseline: str,
) -> dict[str, Any] | None:
    """Compare frozen pre-result Sarvam estimates with measured gains and CPU costs."""

    if not priors:
        return None
    records = []
    for row in rows:
        baseline_loss = float(matrix.loc[row, baseline])
        for column in columns:
            if column == baseline:
                continue
            entry = priors.get(f"{row}__{column}")
            if not isinstance(entry, dict):
                continue
            status = entry.get("status", {})
            state = status.get("state") if isinstance(status, dict) else None
            try:
                predicted_gain_pct = float(entry["expected_gain_pct"])
                predicted_cost = float(entry["expected_cost_s"])
            except (KeyError, TypeError, ValueError):
                continue
            measured_cost = float(
                results.loc[
                    (results["row"] == row) & (results["col"] == column),
                    "model_cpu_s",
                ].mean()
                + results.loc[results["col"] == column, "prep_cpu_s"].median()
            )
            records.append(
                {
                    "row": row,
                    "column": column,
                    "state": state,
                    "predicted_gain_pct": predicted_gain_pct,
                    "predicted_gain_logloss": baseline_loss * predicted_gain_pct / 100.0,
                    "measured_gain_logloss": baseline_loss
                    - float(matrix.loc[row, column]),
                    "predicted_cost_s": predicted_cost,
                    "measured_cost_s": measured_cost,
                }
            )
    if not records:
        return None
    frame = pd.DataFrame(records)
    gain_pred = frame["predicted_gain_logloss"].to_numpy(dtype=float)
    gain_true = frame["measured_gain_logloss"].to_numpy(dtype=float)
    cost_pred = frame["predicted_cost_s"].to_numpy(dtype=float)
    cost_true = frame["measured_cost_s"].to_numpy(dtype=float)
    positive_cost = (cost_pred > 0) & (cost_true > 0)

    prompt_tokens = completion_tokens = cached_tokens = 0
    for key, entry in priors.items():
        if key == "_meta" or not isinstance(entry, dict):
            continue
        for attempt in entry.get("attempt_history", []):
            usage = attempt.get("usage") if isinstance(attempt, dict) else None
            if not isinstance(usage, dict):
                continue
            prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            details = usage.get("prompt_tokens_details", {})
            if isinstance(details, dict):
                cached_tokens += int(details.get("cached_tokens", 0) or 0)
    cached_tokens = min(cached_tokens, prompt_tokens)
    pricing = priors.get("_meta", {}).get(
        "pricing_inr_per_million_tokens",
        {"uncached_input": 4.0, "cached_input": 2.5, "output": 16.0},
    )
    estimated_inr = (
        (prompt_tokens - cached_tokens) * float(pricing["uncached_input"])
        + cached_tokens * float(pricing["cached_input"])
        + completion_tokens * float(pricing["output"])
    ) / 1_000_000.0
    return {
        "n_scoped_nonbaseline": int(len(frame)),
        "n_successful_priors": int((frame["state"] == "ok").sum()),
        "n_neutral_fallbacks": int((frame["state"] == "failed").sum()),
        "gain_sign_accuracy": float(np.mean(np.sign(gain_pred) == np.sign(gain_true))),
        "gain_pearson": safe_correlation(gain_pred, gain_true, "pearson"),
        "gain_spearman": safe_correlation(gain_pred, gain_true, "spearman"),
        "gain_mae_logloss": float(np.mean(np.abs(gain_pred - gain_true))),
        "gain_rmse_logloss": float(np.sqrt(np.mean((gain_pred - gain_true) ** 2))),
        "cost_pearson": safe_correlation(cost_pred, cost_true, "pearson"),
        "cost_spearman": safe_correlation(cost_pred, cost_true, "spearman"),
        "cost_log_ratio_mae": (
            float(np.mean(np.abs(np.log(cost_pred[positive_cost] / cost_true[positive_cost]))))
            if positive_cost.any()
            else float("nan")
        ),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_inr": estimated_inr,
            "pricing_checked_at": priors.get("_meta", {}).get("pricing_checked_at"),
            "pricing_inr_per_million_tokens": pricing,
        },
        "cell_records": records,
    }


def anchor_transfer(
    score_cube: pd.Series,
    rows: list[str],
    columns: list[str],
    seeds: list[int],
    anchor: str,
    baseline: str,
    results: pd.DataFrame,
    n_boot: int,
    bootstrap_seed: int,
) -> tuple[dict[str, dict[str, float]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    nonbaseline = [column for column in columns if column != baseline]
    anchor_delta = np.asarray(
        [
            score_cube.loc[(anchor, baseline, seed)]
            - score_cube.loc[(anchor, column, seed)]
            for column in nonbaseline
            for seed in seeds
        ]
    )
    metrics: dict[str, dict[str, float]] = {}
    scatter: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for row in rows:
        if row == anchor:
            continue
        row_delta = np.asarray(
            [
                score_cube.loc[(row, baseline, seed)]
                - score_cube.loc[(row, column, seed)]
                for column in nonbaseline
                for seed in seeds
            ]
        )
        slope, intercept = (
            np.polyfit(anchor_delta, row_delta, 1)
            if np.std(anchor_delta) > 0
            else (float("nan"), float(row_delta.mean()))
        )
        anchor_grid = anchor_delta.reshape(len(nonbaseline), len(seeds))
        row_grid = row_delta.reshape(len(nonbaseline), len(seeds))
        rng = np.random.default_rng(
            np.random.SeedSequence([bootstrap_seed, rows.index(row)])
        )
        bootstrap_values: dict[str, list[float]] = {
            "pearson": [],
            "spearman": [],
            "slope": [],
            "sign_agreement": [],
            "fitted_mae": [],
        }
        for _ in range(n_boot):
            sampled_columns = rng.integers(0, len(nonbaseline), size=len(nonbaseline))
            boot_anchor = anchor_grid[sampled_columns].reshape(-1)
            boot_row = row_grid[sampled_columns].reshape(-1)
            boot_slope, boot_intercept = (
                np.polyfit(boot_anchor, boot_row, 1)
                if np.std(boot_anchor) > 0
                else (float("nan"), float(np.mean(boot_row)))
            )
            bootstrap_values["pearson"].append(
                safe_correlation(boot_anchor, boot_row, "pearson")
            )
            bootstrap_values["spearman"].append(
                safe_correlation(boot_anchor, boot_row, "spearman")
            )
            bootstrap_values["slope"].append(float(boot_slope))
            bootstrap_values["sign_agreement"].append(
                float(np.mean(np.sign(boot_anchor) == np.sign(boot_row)))
            )
            bootstrap_values["fitted_mae"].append(
                float(
                    np.mean(
                        np.abs(boot_row - (boot_slope * boot_anchor + boot_intercept))
                    )
                )
            )

        def interval(values: list[float]) -> list[float]:
            finite = np.asarray(values, dtype=float)
            finite = finite[np.isfinite(finite)]
            if not len(finite):
                return [float("nan"), float("nan")]
            return [
                float(np.quantile(finite, 0.025)),
                float(np.quantile(finite, 0.975)),
            ]
        # Leave one data-state out; all model seeds for the held column are excluded together.
        predictions, actual = [], []
        for held_column in nonbaseline:
            train_mask = np.asarray(
                [
                    column != held_column
                    for column in nonbaseline
                    for _ in seeds
                ]
            )
            test_mask = ~train_mask
            if np.std(anchor_delta[train_mask]) > 0:
                fit_slope, fit_intercept = np.polyfit(
                    anchor_delta[train_mask], row_delta[train_mask], 1
                )
                predictions.extend(
                    fit_slope * anchor_delta[test_mask] + fit_intercept
                )
            else:
                predictions.extend(
                    np.repeat(row_delta[train_mask].mean(), test_mask.sum())
                )
            actual.extend(row_delta[test_mask])
        anchor_cost = results.loc[results["row"] == anchor, "model_cpu_s"].mean()
        row_cost = results.loc[results["row"] == row, "model_cpu_s"].mean()
        metrics[row] = {
            "pearson": safe_correlation(anchor_delta, row_delta, "pearson"),
            "spearman": safe_correlation(anchor_delta, row_delta, "spearman"),
            "slope": float(slope),
            "intercept": float(intercept),
            "sign_agreement": float(np.mean(np.sign(anchor_delta) == np.sign(row_delta))),
            "in_sample_mae": float(
                np.mean(np.abs(row_delta - (slope * anchor_delta + intercept)))
            ),
            "loco_mae": float(np.mean(np.abs(np.asarray(actual) - np.asarray(predictions)))),
            "zero_effect_mae": float(np.mean(np.abs(row_delta))),
            "anchor_to_row_cpu_ratio": float(anchor_cost / row_cost),
            "bootstrap_unit": "data_state_cluster_with_all_model_seeds",
            **{
                f"{name}_ci95": interval(values)
                for name, values in bootstrap_values.items()
            },
        }
        scatter[row] = (anchor_delta, row_delta)
    return metrics, scatter


def seedwise_additivity(
    results: pd.DataFrame,
    rows: list[str],
    columns: list[str],
    seeds: list[int],
    anchor: str,
    baseline: str,
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for seed in seeds:
        matrix = (
            results.loc[results["seed"] == seed]
            .pivot(index="row", columns="col", values="cv_logloss")
            .reindex(index=rows, columns=columns)
        )
        if matrix.isna().any().any():
            raise RuntimeError(f"seed {seed} matrix is incomplete")
        additive = additive_fit(matrix)
        completion = cross_completion(matrix, anchor, baseline)
        output[str(seed)] = {
            "descriptive_additive_r2": float(additive["r2"]),
            "interaction_rmse": float(additive["interaction_rmse"]),
            "cross_completion_rmse": float(completion["rmse"]),
            "cross_completion_selection_regret": float(completion["selection_regret"]),
        }
    return output


def bootstrap_matrix_statistics(
    arrays: dict[tuple[str, str, int], np.ndarray],
    y: np.ndarray,
    rows: list[str],
    columns: list[str],
    seeds: list[int],
    anchor: str,
    baseline: str,
    n_boot: int,
    bootstrap_seed: int,
) -> dict[str, list[float]]:
    """Paired, class-stratified bootstrap over original validation examples."""

    if n_boot < 1:
        raise ValueError("bootstrap resamples must be positive")
    cells = [(row, column) for row in rows for column in columns]
    per_example = np.empty((len(y), len(cells)), dtype=float)
    truth_index = np.arange(len(y))
    for cell_index, (row, column) in enumerate(cells):
        seed_losses = []
        for seed in seeds:
            probability = arrays[(row, column, seed)]
            if probability.shape[0] != len(y):
                raise RuntimeError(f"unaligned OOF length for {(row, column, seed)}")
            seed_losses.append(
                -np.log(np.clip(probability[truth_index, y], 1e-15, 1.0))
            )
        per_example[:, cell_index] = np.mean(seed_losses, axis=0)

    class_indices = [np.flatnonzero(y == label) for label in np.unique(y)]
    rng = np.random.default_rng(bootstrap_seed)
    collected = {
        "descriptive_additive_r2": np.empty(n_boot, dtype=float),
        "interaction_rmse": np.empty(n_boot, dtype=float),
        "cross_completion_rmse": np.empty(n_boot, dtype=float),
        "cross_completion_selection_regret": np.empty(n_boot, dtype=float),
    }
    for index in range(n_boot):
        sampled = np.concatenate(
            [rng.choice(values, size=len(values), replace=True) for values in class_indices]
        )
        values = per_example[sampled].mean(axis=0).reshape(len(rows), len(columns))
        matrix = pd.DataFrame(values, index=rows, columns=columns)
        additive = additive_fit(matrix)
        completion = cross_completion(matrix, anchor, baseline)
        collected["descriptive_additive_r2"][index] = additive["r2"]
        collected["interaction_rmse"][index] = additive["interaction_rmse"]
        collected["cross_completion_rmse"][index] = completion["rmse"]
        collected["cross_completion_selection_regret"][index] = completion[
            "selection_regret"
        ]
    return {
        name: [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ]
        for name, values in collected.items()
    }


def rank_blend(probabilities: list[np.ndarray]) -> np.ndarray:
    ranked = []
    for proba in probabilities:
        transformed = np.column_stack(
            [rankdata(proba[:, col], method="average") for col in range(proba.shape[1])]
        )
        transformed /= transformed.sum(axis=1, keepdims=True)
        ranked.append(transformed)
    output = np.mean(ranked, axis=0)
    return output / output.sum(axis=1, keepdims=True)


def stratified_bootstrap_difference(
    left_loss: np.ndarray,
    right_loss: np.ndarray,
    y: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    difference = left_loss - right_loss
    estimates = np.empty(n_boot, dtype=float)
    class_indices = [np.flatnonzero(y == label) for label in np.unique(y)]
    for index in range(n_boot):
        sampled = np.concatenate(
            [rng.choice(values, size=len(values), replace=True) for values in class_indices]
        )
        estimates[index] = float(difference[sampled].mean())
    return (
        float(difference.mean()),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def ensemble_analysis(
    spec: dict[str, Any],
    columns: list[str],
    arrays: dict[tuple[str, str, int], np.ndarray],
    y: np.ndarray,
    results: pd.DataFrame,
) -> dict[str, Any] | None:
    row = "tfidf_lr"
    baseline = spec.get("baseline_column", "D0_baseline")
    data_members = [baseline, "D1_clean", "D3_concat"]
    seeds = [int(value) for value in spec["seeds"]]
    if (
        row not in spec["rows"]
        or not all(column in columns for column in data_members)
        or len(seeds) < 3
    ):
        return None
    seed_keys = [(row, baseline, seed) for seed in seeds[:3]]
    data_keys = [(row, column, seeds[0]) for column in data_members]
    seed_components = [arrays[key] for key in seed_keys]
    data_components = [arrays[key] for key in data_keys]
    seed_blend = np.mean(seed_components, axis=0)
    data_blend = np.mean(data_components, axis=0)
    seed_loss = float(log_loss(y, seed_blend))
    data_loss = float(log_loss(y, data_blend))
    seed_component_losses = [float(log_loss(y, item)) for item in seed_components]
    data_component_losses = [float(log_loss(y, item)) for item in data_components]
    seed_per_example = -np.log(np.clip(seed_blend[np.arange(len(y)), y], 1e-15, 1))
    data_per_example = -np.log(np.clip(data_blend[np.arange(len(y)), y], 1e-15, 1))

    def cost(keys: list[tuple[str, str, int]]) -> float:
        total = 0.0
        seen_columns: set[str] = set()
        for member_row, member_col, member_seed in keys:
            record = results.loc[
                (results["row"] == member_row)
                & (results["col"] == member_col)
                & (results["seed"] == member_seed)
            ].iloc[0]
            total += float(record["model_cpu_s"])
            if member_col not in seen_columns:
                total += float(
                    results.loc[results["col"] == member_col, "prep_cpu_s"].median()
                )
                seen_columns.add(member_col)
        return total

    diff, ci_low, ci_high = stratified_bootstrap_difference(
        data_per_example,
        seed_per_example,
        y,
        int(spec.get("bootstrap_resamples", 2000)),
        int(spec["data_seed"]),
    )
    rank_seed = rank_blend(seed_components)
    rank_data = rank_blend(data_components)
    return {
        "row": row,
        "seed_members": seed_keys,
        "data_members": data_keys,
        "seed_component_losses": seed_component_losses,
        "data_component_losses": data_component_losses,
        "seed_probability_loss": seed_loss,
        "data_probability_loss": data_loss,
        "seed_diversity_dividend": float(np.mean(seed_component_losses) - seed_loss),
        "data_diversity_dividend": float(np.mean(data_component_losses) - data_loss),
        "data_minus_seed_loss": diff,
        "data_minus_seed_ci95": [ci_low, ci_high],
        "seed_cpu_cost": cost(seed_keys),
        "data_cpu_cost": cost(data_keys),
        "seed_rank_loss": float(log_loss(y, rank_seed)),
        "data_rank_loss": float(log_loss(y, rank_data)),
    }


def load_replay(task: str, scope: str) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    suffix = "" if scope == "primary" else f"_{scope}"
    path = Path(f"out/{task}{suffix}_replay.csv")
    summary_path = Path(f"out/{task}{suffix}_replay_summary.json")
    frame = pd.read_csv(path) if path.exists() else None
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return frame, summary


def make_figure(
    task: str,
    scope: str,
    matrix: pd.DataFrame,
    additive: dict[str, Any],
    scatter: dict[str, tuple[np.ndarray, np.ndarray]],
    anchor_metrics: dict[str, dict[str, float]],
    ensemble: dict[str, Any] | None,
    replay: pd.DataFrame | None,
) -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(14, 11))
    residual = additive["residual"]
    scale = float(np.max(np.abs(residual))) or 1.0
    image = axes[0, 0].imshow(residual, cmap="RdBu_r", vmin=-scale, vmax=scale)
    axes[0, 0].set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    axes[0, 0].set_yticks(range(len(matrix.index)), matrix.index)
    axes[0, 0].set_title(
        f"A. residuals | descriptive additive R²={additive['r2']:.3f}"
    )
    figure.colorbar(image, ax=axes[0, 0], shrink=0.8)

    for row, (x, y_values) in scatter.items():
        metrics = anchor_metrics[row]
        axes[0, 1].scatter(
            x,
            y_values,
            alpha=0.75,
            label=f"{row} (ρ={metrics['pearson']:.2f})",
        )
    axes[0, 1].axhline(0, color="gray", linewidth=0.8)
    axes[0, 1].axvline(0, color="gray", linewidth=0.8)
    axes[0, 1].set_xlabel("anchor paired Δ log loss")
    axes[0, 1].set_ylabel("row paired Δ log loss")
    axes[0, 1].set_title("B. anchor transfer (exploratory)")
    axes[0, 1].legend(fontsize=7)

    if ensemble:
        values = [
            float(np.mean(ensemble["seed_component_losses"])),
            ensemble["seed_probability_loss"],
            float(np.mean(ensemble["data_component_losses"])),
            ensemble["data_probability_loss"],
        ]
        axes[1, 0].bar(
            ["seed member\nmean", "seed\nensemble", "data member\nmean", "data\nensemble"],
            values,
            color=["lightsteelblue", "steelblue", "moccasin", "darkorange"],
        )
        axes[1, 0].set_title("C. preregistered tfidf_lr ensemble comparison")
        axes[1, 0].set_ylabel("OOF log loss (lower is better)")
    else:
        axes[1, 0].text(0.5, 0.5, "ensemble analysis not applicable", ha="center")

    if replay is not None and {"policy", "cum_cost", "best_score"}.issubset(replay.columns):
        if "replay_mode" in replay.columns:
            replay = replay.loc[replay["replay_mode"] == "mean"].copy()
        for policy, group in replay.groupby("policy"):
            curve = group.groupby("step").agg(
                cum_cost=("cum_cost", "mean"), best_score=("best_score", "mean")
            )
            axes[1, 1].plot(curve["cum_cost"], curve["best_score"], label=policy)
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].set_xlabel("cumulative primary CPU cost")
        axes[1, 1].set_ylabel("best measured log loss")
        axes[1, 1].set_title("D. offline acquisition replay")
    else:
        axes[1, 1].text(0.5, 0.5, "replay not yet available", ha="center")

    figure.suptitle(f"{task}: score-matrix mechanism screen ({scope})")
    figure.tight_layout()
    suffix = "" if scope == "primary" else f"_{scope}"
    output = Path(f"out/{task}{suffix}_figure.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument(
        "--column-scope", choices=["primary", "all"], default="primary"
    )
    args = parser.parse_args()
    (
        spec,
        _,
        canonical,
        results,
        classes,
        arrays,
        y,
    ) = load_complete_artifacts(args.spec, args.column_scope)
    task = spec["task"]
    columns = scope_columns(spec, args.column_scope)
    rows = list(spec["rows"])
    seeds = [int(value) for value in spec["seeds"]]
    baseline = spec.get("baseline_column", "D0_baseline")
    anchor = spec.get("anchor_row", "anchor")

    score_cube = results.set_index(["row", "col", "seed"])["cv_logloss"].sort_index()
    matrix = (
        results.groupby(["row", "col"])["cv_logloss"]
        .mean()
        .unstack()
        .reindex(index=rows, columns=columns)
    )
    if matrix.isna().any().any():
        raise RuntimeError("matrix contains missing values after completeness checks")
    additive = additive_fit(matrix)
    loocv = additive_loocv(matrix)
    completion = cross_completion(matrix, anchor, baseline)
    n_boot = int(spec.get("bootstrap_resamples", 2000))
    anchor_metrics, scatter = anchor_transfer(
        score_cube,
        rows,
        columns,
        seeds,
        anchor,
        baseline,
        results,
        n_boot,
        int(spec["data_seed"]),
    )
    seedwise = seedwise_additivity(results, rows, columns, seeds, anchor, baseline)
    matrix_bootstrap = bootstrap_matrix_statistics(
        arrays,
        y,
        rows,
        columns,
        seeds,
        anchor,
        baseline,
        n_boot,
        int(spec["data_seed"]),
    )
    ensemble = ensemble_analysis(spec, columns, arrays, y, results)
    priors_path = Path(f"out/{task}_priors.json")
    priors = json.loads(priors_path.read_text()) if priors_path.exists() else {}
    if priors and priors.get("_meta", {}).get("spec_sha256") != scientific_spec_hash(spec):
        raise RuntimeError("Sarvam prior cache does not match the frozen scientific spec")
    prior_calibration = sarvam_prior_calibration(
        priors, matrix, results, rows, columns, baseline
    )
    replay, replay_summary = load_replay(task, args.column_scope)
    figure_path = make_figure(
        task,
        args.column_scope,
        matrix,
        additive,
        scatter,
        anchor_metrics,
        ensemble,
        replay,
    )

    max_index = np.unravel_index(
        int(np.abs(additive["residual"]).argmax()), additive["residual"].shape
    )
    largest = {
        "row": rows[max_index[0]],
        "col": columns[max_index[1]],
        "residual": float(additive["residual"][max_index]),
    }
    summary = {
        "task": task,
        "scope": args.column_scope,
        "n_original": len(canonical),
        "class_order": classes,
        "matrix_shape": list(matrix.shape),
        "descriptive_additive_r2": additive["r2"],
        "row_only_r2": additive["row_only_r2"],
        "r2_gain_over_row_only": additive["r2_gain_over_row_only"],
        "partial_r2": additive["partial_r2"],
        "interaction_rmse": additive["interaction_rmse"],
        "interaction_variance_fraction": additive["interaction_variance_fraction"],
        "largest_interaction": largest,
        **loocv,
        "seedwise": seedwise,
        "paired_stratified_bootstrap_ci95": matrix_bootstrap,
        "cross_completion": {
            key: value
            for key, value in completion.items()
            if key != "prediction"
        },
        "anchor_transfer": anchor_metrics,
        "ensemble": ensemble,
        "sarvam_prior_calibration": prior_calibration,
        "replay": replay_summary,
        "figure": str(figure_path),
        "limitations": [
            "mechanism-screening pilot on one small text task",
            "anchor correlations have few correlated data states",
            "offline replay is not a deployed online scheduler",
            "external columns are noncanonical sensitivity analyses",
        ],
    }
    suffix = "" if args.column_scope == "primary" else f"_{args.column_scope}"
    json_path = Path(f"out/{task}{suffix}_summary.json")
    text_path = Path(f"out/{task}{suffix}_summary.txt")
    def json_safe(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        if isinstance(value, (np.floating, float)):
            return float(value) if math.isfinite(float(value)) else None
        if isinstance(value, np.integer):
            return int(value)
        return value

    serialized_summary = json.dumps(
        json_safe(summary), indent=2, sort_keys=True, allow_nan=False
    ) + "\n"
    atomic_write_text(json_path, serialized_summary)
    lines = [
        f"task: {task} ({args.column_scope})",
        f"descriptive additive R^2: {additive['r2']:.6f}",
        f"row-only R^2: {additive['row_only_r2']:.6f}",
        f"partial R^2 (column | row): {additive['partial_r2']:.6f}",
        f"leave-one-cell-out R^2: {loocv['loocv_r2']:.6f}",
        f"cross-completion RMSE: {completion['rmse']:.6f}",
        f"cross-completion selection regret: {completion['selection_regret']:.6f}",
        (
            "largest interaction: "
            f"{largest['row']} x {largest['col']} = {largest['residual']:+.6f}"
        ),
    ]
    for row, values in anchor_metrics.items():
        lines.append(
            f"anchor transfer {row}: pearson={values['pearson']:.4f}, "
            f"spearman={values['spearman']:.4f}, LOCO_MAE={values['loco_mae']:.6f}, "
            f"cost_ratio={values['anchor_to_row_cpu_ratio']:.4f}"
        )
    if ensemble:
        lines.append(
            "ensemble tfidf_lr: "
            f"seed={ensemble['seed_probability_loss']:.6f}, "
            f"data={ensemble['data_probability_loss']:.6f}, "
            f"data-minus-seed={ensemble['data_minus_seed_loss']:+.6f}, "
            f"CI95={ensemble['data_minus_seed_ci95']}"
        )
    if prior_calibration:
        lines.append(
            "Sarvam priors: "
            f"sign_accuracy={prior_calibration['gain_sign_accuracy']:.4f}, "
            f"spearman={prior_calibration['gain_spearman']:.4f}, "
            f"gain_MAE={prior_calibration['gain_mae_logloss']:.6f}, "
            f"estimated_INR={prior_calibration['usage']['estimated_cost_inr']:.4f}"
        )
    if replay_summary:
        lines.append(f"replay summary: {json.dumps(replay_summary, sort_keys=True)}")
    lines.append("interpretation: mechanism-screening pilot; negative results are retained")
    summary_text = "\n".join(lines) + "\n"
    atomic_write_text(text_path, summary_text)
    if args.column_scope == "primary":
        atomic_write_text(Path("out/summary.txt"), summary_text)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
