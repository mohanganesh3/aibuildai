#!/usr/bin/env python3
"""Offline acquisition replay for the measured algorithm x data-state matrix.

Every policy receives exactly the same information and starts from the same
``A + D - 1`` cross: every row at ``D0_baseline`` and every column on the
``anchor`` row.  Policies can then acquire only non-anchor/non-baseline cells.
The policy view contains observed losses, legal actions, action costs, and (for
the two Sarvam policies) frozen priors.  It never contains unobserved losses.

The preregistered primary cost is model process CPU seconds plus column
preparation CPU charged once, at first touch.  Since the initial cross touches
every column, all preparation cost is part of the common starting cost.  Wall
time is retained as a secondary axis.  ``wall_s`` may be used as primary cost
only with the explicit compatibility flag.

The policy constants below are fixed before measured-result replay:

* prior-free UCB1 uses ``sqrt(2)`` exploration and row-level rewards;
* PUCT-style hierarchical acquisition uses ``c_puct=1.2``;
* realized reward is row-specific D0 log-loss gain per cost, normalized by a
  fixed 0.01-log-loss reward scale and the median legal action cost;
* Sarvam action priors are a softmax of standardized predicted
  gain-per-predicted-cost with temperature 1.0.  All policies are still charged
  the same measured primary cost after an action is selected.

"PUCT-style" is deliberate: rows are revisitable parents with Q/N statistics,
but terminal cell acquisitions are one-shot rather than a fully revisitable
game tree.

CLI compatibility:

    python src/replay.py --spec configs/grid_spec_spooky.yaml --n-sim 1000

Outputs:

* ``out/<task>_replay.csv``: complete trajectories, including the common cross;
* ``out/<task>_replay_summary.csv``: policy-level replay outcomes;
* ``out/<task>_replay_summary.json``: constants, cost provenance, and metrics.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml


Cell = tuple[str, str]

BASELINE_COL = "D0_baseline"
ANCHOR_ROW = "anchor"
REPLAY_SEED = 20260710
EPSILON_LOGLOSS = 0.002
UCB_EXPLORATION = math.sqrt(2.0)
PUCT_EXPLORATION = 1.2
REWARD_SCALE_LOGLOSS = 0.01
PRIOR_TEMPERATURE = 1.0
BUDGET_FRACTIONS = (0.25, 0.50, 0.75, 1.00)
TIE_TOLERANCE = 1e-12

POLICIES = (
    "uniform_random",
    "prior_free_ucb1",
    "additive_completion_greedy",
    "sarvam_prior_greedy",
    "puct_style_hierarchical",
)

POLICY_ALIASES = {
    "random": "uniform_random",
    "uniform": "uniform_random",
    "ucb1": "prior_free_ucb1",
    "additive_greedy": "additive_completion_greedy",
    "greedy_additive": "additive_completion_greedy",
    "greedy_prior": "sarvam_prior_greedy",
    "prior_greedy": "sarvam_prior_greedy",
    "puct": "puct_style_hierarchical",
}


def scoped_columns(spec: Mapping[str, Any], scope: str) -> tuple[str, ...]:
    """Return the preregistered primary columns or the disclosed full sensitivity set."""

    if scope not in {"primary", "all"}:
        raise ValueError("column scope must be 'primary' or 'all'")
    selected = tuple(
        str(name)
        for name, config in spec["columns"].items()
        if scope == "all" or config.get("op") != "gutenberg_external"
    )
    baseline = str(spec.get("baseline_column", BASELINE_COL))
    if baseline not in selected:
        raise ValueError(f"scoped replay is missing baseline column {baseline!r}")
    if len(selected) < 2:
        raise ValueError("scoped replay needs a baseline and at least one treatment column")
    return selected


def validate_prior_cache(
    priors: Mapping[str, Any],
    rows: Sequence[str],
    columns: Sequence[str],
    baseline_col: str,
    scientific_spec_sha256: str,
) -> None:
    meta = priors.get("_meta") if isinstance(priors, Mapping) else None
    if not isinstance(meta, Mapping):
        raise ValueError("Sarvam prior cache is missing protocol metadata")
    if meta.get("spec_sha256") != scientific_spec_sha256:
        raise ValueError("Sarvam prior cache does not match the scientific grid spec")
    expected = {
        f"{row}__{column}"
        for row in rows
        for column in columns
        if column != baseline_col
    }
    missing = sorted(expected.difference(priors))
    if missing:
        raise ValueError(f"Sarvam prior cache is incomplete for replay: {missing[:5]}")
    invalid = []
    for key in sorted(expected):
        record = priors[key]
        state = record.get("status", {}).get("state") if isinstance(record, Mapping) else None
        if state not in {"ok", "failed"}:
            invalid.append((key, state))
    if invalid:
        raise ValueError(f"Sarvam prior cache has unfinalized entries: {invalid[:5]}")


def _canonical_policy(name: str) -> str:
    canonical = POLICY_ALIASES.get(name, name)
    if canonical not in POLICIES:
        raise ValueError(f"unknown replay policy {name!r}; expected one of {POLICIES}")
    return canonical


def initial_cross(
    rows: Sequence[str],
    columns: Sequence[str],
    anchor_row: str = ANCHOR_ROW,
    baseline_col: str = BASELINE_COL,
) -> tuple[Cell, ...]:
    """Return the unique, deterministic ``A + D - 1`` initialization cross."""

    if anchor_row not in rows:
        raise ValueError(f"anchor row {anchor_row!r} is absent")
    if baseline_col not in columns:
        raise ValueError(f"baseline column {baseline_col!r} is absent")
    return tuple(
        [(row, baseline_col) for row in rows]
        + [(anchor_row, col) for col in columns if col != baseline_col]
    )


def interaction_cells(
    rows: Sequence[str],
    columns: Sequence[str],
    anchor_row: str = ANCHOR_ROW,
    baseline_col: str = BASELINE_COL,
) -> tuple[Cell, ...]:
    """Return the only cells policies are legally allowed to acquire."""

    return tuple(
        (row, col)
        for row in rows
        if row != anchor_row
        for col in columns
        if col != baseline_col
    )


@dataclass(frozen=True)
class PolicyView:
    """Information exposed to a policy at one acquisition decision.

    In particular, there is intentionally no score/truth mapping for legal
    actions.  ``observed_losses`` contains only the cross and cells already
    acquired by the policy.
    """

    rows: tuple[str, ...]
    columns: tuple[str, ...]
    anchor_row: str
    baseline_col: str
    legal_actions: tuple[Cell, ...]
    all_interactions: tuple[Cell, ...]
    observed_losses: Mapping[Cell, float]
    primary_costs: Mapping[Cell, float]


@dataclass(frozen=True)
class MeasuredGrid:
    rows: tuple[str, ...]
    columns: tuple[str, ...]
    seeds: tuple[Any, ...]
    losses: Mapping[tuple[str, str, Any], float]
    model_cpu_costs: Mapping[tuple[str, str, Any], float]
    model_wall_costs: Mapping[tuple[str, str, Any], float]
    prep_cpu_costs: Mapping[str, float]
    prep_wall_costs: Mapping[str, float]
    primary_cost_source: str
    wall_cost_source: str
    score_column: str

    def mean_map(self, values: Mapping[tuple[str, str, Any], float]) -> dict[Cell, float]:
        return {
            (row, col): float(np.mean([values[(row, col, seed)] for seed in self.seeds]))
            for row in self.rows
            for col in self.columns
        }

    def seed_map(
        self, values: Mapping[tuple[str, str, Any], float], seed: Any
    ) -> dict[Cell, float]:
        return {
            (row, col): float(values[(row, col, seed)])
            for row in self.rows
            for col in self.columns
        }

    def heldout_loss_map(self, observation_seed: Any) -> dict[Cell, float]:
        heldout = tuple(seed for seed in self.seeds if seed != observation_seed)
        if not heldout:
            raise ValueError("noisy held-out replay requires at least two model seeds")
        return {
            (row, col): float(
                np.mean([self.losses[(row, col, seed)] for seed in heldout])
            )
            for row in self.rows
            for col in self.columns
        }


def _first_present(df: pd.DataFrame, names: Sequence[str]) -> str | None:
    return next((name for name in names if name in df.columns), None)


def _numeric_column(df: pd.DataFrame, name: str) -> pd.Series:
    values = pd.to_numeric(df[name], errors="raise").astype(float)
    if not np.isfinite(values).all():
        raise ValueError(f"result column {name!r} contains NaN or infinite values")
    return values


def _derive_cost_columns(
    df: pd.DataFrame, allow_wall_cost_fallback: bool
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, str, str]:
    """Derive per-cell model cost and per-record preparation cost.

    The current exact schema is ``cpu_s``, ``prep_cpu_s``, ``model_cpu_s``,
    ``wall_s``, ``prep_wall_s``, and ``model_wall_s``.  Older user/system CPU
    pairs are accepted.  Total CPU is reduced by preparation CPU when an
    explicit model CPU column is unavailable, preventing double charging.
    """

    prep_cpu_name = _first_present(
        df, ("prep_cpu_s", "column_prep_cpu_s", "preparation_cpu_s")
    )
    prep_cpu = (
        _numeric_column(df, prep_cpu_name)
        if prep_cpu_name is not None
        else pd.Series(0.0, index=df.index)
    )

    if "model_cpu_s" in df.columns:
        model_cpu = _numeric_column(df, "model_cpu_s")
        primary_source = "model_cpu_s + first_touch_median(prep_cpu_s)"
    elif "cpu_s" in df.columns:
        total_cpu = _numeric_column(df, "cpu_s")
        model_cpu = total_cpu - prep_cpu
        primary_source = "cpu_s - prep_cpu_s + first_touch_median(prep_cpu_s)"
    else:
        pair = next(
            (
                pair
                for pair in (
                    ("cpu_user_s", "cpu_system_s"),
                    ("process_user_s", "process_system_s"),
                    ("user_cpu_s", "system_cpu_s"),
                    ("process_user_cpu_s", "process_system_cpu_s"),
                )
                if all(name in df.columns for name in pair)
            ),
            None,
        )
        if pair is not None:
            total_cpu = _numeric_column(df, pair[0]) + _numeric_column(df, pair[1])
            model_cpu = total_cpu - prep_cpu
            primary_source = (
                f"{pair[0]} + {pair[1]} - prep_cpu_s "
                "+ first_touch_median(prep_cpu_s)"
            )
        else:
            model_cpu = pd.Series(dtype=float)
            primary_source = ""

    prep_wall_name = _first_present(df, ("prep_wall_s", "preparation_wall_s"))
    prep_wall = (
        _numeric_column(df, prep_wall_name)
        if prep_wall_name is not None
        else pd.Series(0.0, index=df.index)
    )
    if "model_wall_s" in df.columns:
        model_wall = _numeric_column(df, "model_wall_s")
        wall_source = "model_wall_s + first_touch_median(prep_wall_s)"
    elif "wall_s" in df.columns:
        model_wall = _numeric_column(df, "wall_s") - prep_wall
        wall_source = "wall_s - prep_wall_s + first_touch_median(prep_wall_s)"
    elif not model_cpu.empty:
        model_wall = model_cpu.copy()
        prep_wall = prep_cpu.copy()
        wall_source = "unavailable; mirrored primary CPU for compatibility"
    else:
        model_wall = pd.Series(dtype=float)
        wall_source = ""

    if model_cpu.empty:
        if not allow_wall_cost_fallback:
            raise ValueError(
                "results have no process CPU cost. Expected model_cpu_s/cpu_s or a "
                "legacy user+system CPU pair. Pass --allow-wall-cost-fallback only "
                "for explicitly labeled legacy replay."
            )
        if model_wall.empty:
            raise ValueError("results contain neither process CPU nor wall-clock cost")
        warnings.warn(
            "using wall time as primary replay cost; this is a legacy compatibility "
            "analysis, not the preregistered primary cost",
            RuntimeWarning,
            stacklevel=2,
        )
        model_cpu = model_wall.copy()
        prep_cpu = prep_wall.copy()
        primary_source = "wall_s explicit compatibility fallback"

    for label, values in (
        ("model CPU", model_cpu),
        ("preparation CPU", prep_cpu),
        ("model wall", model_wall),
        ("preparation wall", prep_wall),
    ):
        if (values < -1e-9).any():
            raise ValueError(f"derived {label} cost is negative")
    model_cpu = model_cpu.clip(lower=0.0)
    prep_cpu = prep_cpu.clip(lower=0.0)
    model_wall = model_wall.clip(lower=0.0)
    prep_wall = prep_wall.clip(lower=0.0)
    if (model_cpu <= 0.0).any():
        raise ValueError("every cell must have positive model CPU cost")

    return model_cpu, prep_cpu, model_wall, prep_wall, primary_source, wall_source


def measured_grid_from_frame(
    df: pd.DataFrame,
    rows: Sequence[str],
    columns: Sequence[str],
    seeds: Sequence[Any],
    *,
    allow_wall_cost_fallback: bool = False,
) -> MeasuredGrid:
    """Validate a complete result matrix and construct replay-ready measurements."""

    required = {"row", "col", "seed"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"results are missing required columns: {sorted(missing)}")
    score_column = _first_present(df, ("cv_logloss", "logloss", "score"))
    if score_column is None:
        raise ValueError("results need cv_logloss (or compatible logloss/score) values")

    expected_rows = tuple(str(row) for row in rows)
    expected_columns = tuple(str(col) for col in columns)
    expected_seeds = tuple(seeds)
    data = df.copy()
    data["row"] = data["row"].astype(str)
    data["col"] = data["col"].astype(str)
    data[score_column] = _numeric_column(data, score_column)

    unknown_rows = sorted(set(data["row"]).difference(expected_rows))
    unknown_cols = sorted(set(data["col"]).difference(expected_columns))
    if unknown_rows or unknown_cols:
        raise ValueError(
            f"results contain cells outside the frozen grid: rows={unknown_rows}, "
            f"columns={unknown_cols}"
        )
    if data.duplicated(["row", "col", "seed"]).any():
        duplicate = data.loc[
            data.duplicated(["row", "col", "seed"], keep=False),
            ["row", "col", "seed"],
        ].iloc[0]
        raise ValueError(
            "duplicate result for "
            f"({duplicate['row']}, {duplicate['col']}, seed={duplicate['seed']})"
        )

    # Match YAML integer seeds to CSV numeric seeds without silently coercing labels.
    actual_keys = {
        (row, col, seed)
        for row, col, seed in data[["row", "col", "seed"]].itertuples(index=False, name=None)
    }
    expected_keys = {
        (row, col, seed)
        for row in expected_rows
        for col in expected_columns
        for seed in expected_seeds
    }
    if actual_keys != expected_keys:
        missing_keys = sorted(expected_keys.difference(actual_keys), key=str)
        extra_keys = sorted(actual_keys.difference(expected_keys), key=str)
        raise ValueError(
            "replay requires the complete frozen matrix; "
            f"missing={missing_keys[:5]} (n={len(missing_keys)}), "
            f"extra={extra_keys[:5]} (n={len(extra_keys)})"
        )

    (
        data["_model_cpu"],
        data["_prep_cpu"],
        data["_model_wall"],
        data["_prep_wall"],
        primary_source,
        wall_source,
    ) = _derive_cost_columns(data, allow_wall_cost_fallback)

    indexed = data.set_index(["row", "col", "seed"], verify_integrity=True)
    losses = {key: float(value) for key, value in indexed[score_column].items()}
    model_cpu = {key: float(value) for key, value in indexed["_model_cpu"].items()}
    model_wall = {key: float(value) for key, value in indexed["_model_wall"].items()}

    # Preparation may be repeated on every result record.  It is a column-level,
    # first-touch cost, so collapse it robustly and charge the median exactly once.
    prep_cpu = {
        col: float(data.loc[data["col"] == col, "_prep_cpu"].median())
        for col in expected_columns
    }
    prep_wall = {
        col: float(data.loc[data["col"] == col, "_prep_wall"].median())
        for col in expected_columns
    }

    return MeasuredGrid(
        rows=expected_rows,
        columns=expected_columns,
        seeds=expected_seeds,
        losses=losses,
        model_cpu_costs=model_cpu,
        model_wall_costs=model_wall,
        prep_cpu_costs=prep_cpu,
        prep_wall_costs=prep_wall,
        primary_cost_source=primary_source,
        wall_cost_source=wall_source,
        score_column=score_column,
    )


def load_grid(
    results_path: str | Path,
    spec: Mapping[str, Any],
    *,
    allow_wall_cost_fallback: bool = False,
) -> MeasuredGrid:
    frame = pd.read_csv(results_path)
    selected_columns = tuple(str(column) for column in spec["columns"])
    frame = frame[frame["col"].astype(str).isin(selected_columns)].copy()
    return measured_grid_from_frame(
        frame,
        tuple(spec["rows"]),
        tuple(spec["columns"]),
        tuple(spec["seeds"]),
        allow_wall_cost_fallback=allow_wall_cost_fallback,
    )


def load(task: str) -> pd.DataFrame:
    """Legacy loader retained for callers of the original script API.

    It returns mean score/cost rows and explicitly labels wall time as a
    compatibility cost when the historical result schema has no CPU columns.
    New code should use :func:`load_grid`.
    """

    df = pd.read_csv(f"out/{task}_results.csv")
    score_col = _first_present(df, ("cv_logloss", "logloss", "score"))
    if score_col is None:
        raise ValueError("results need cv_logloss/logloss/score")
    if "model_cpu_s" in df:
        cost = _numeric_column(df, "model_cpu_s")
    elif "cpu_s" in df:
        prep = _numeric_column(df, "prep_cpu_s") if "prep_cpu_s" in df else 0.0
        cost = _numeric_column(df, "cpu_s") - prep
    elif all(name in df for name in ("cpu_user_s", "cpu_system_s")):
        cost = _numeric_column(df, "cpu_user_s") + _numeric_column(df, "cpu_system_s")
    else:
        warnings.warn("legacy load() is using wall_s as cost", RuntimeWarning, stacklevel=2)
        cost = _numeric_column(df, "wall_s")
    work = df.assign(_score=_numeric_column(df, score_col), _cost=cost)
    return (
        work.groupby(["row", "col"], sort=False)
        .agg(score=("_score", "mean"), cost=("_cost", "mean"))
        .reset_index()
    )


def _choose_tied_max(
    scored: Mapping[Cell | str, float], rng: np.random.Generator
) -> Cell | str:
    if not scored:
        raise ValueError("cannot choose from an empty action set")
    values = np.asarray(list(scored.values()), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("policy produced a non-finite acquisition score")
    best = float(values.max())
    tied = sorted(
        (key for key, value in scored.items() if abs(float(value) - best) <= TIE_TOLERANCE),
        key=str,
    )
    return tied[int(rng.integers(len(tied)))]


def _reward_rate(action: Cell, view: PolicyView) -> float:
    row, _ = action
    baseline = float(view.observed_losses[(row, view.baseline_col)])
    observed = float(view.observed_losses[action])
    median_cost = float(np.median([view.primary_costs[cell] for cell in view.all_interactions]))
    normalized_cost = float(view.primary_costs[action]) / median_cost
    return ((baseline - observed) / REWARD_SCALE_LOGLOSS) / normalized_cost


def _select_uniform(view: PolicyView, rng: np.random.Generator) -> Cell:
    ordered = sorted(view.legal_actions)
    return ordered[int(rng.integers(len(ordered)))]


def _select_ucb1(view: PolicyView, rng: np.random.Generator) -> Cell:
    """Prior-free row-level UCB1.

    This function deliberately has no priors argument.  Within the selected row
    it draws uniformly from remaining cells, so both row and column selection
    are independent of Sarvam content.
    """

    rows = sorted({row for row, _ in view.legal_actions})
    observed_interactions = [
        cell for cell in view.all_interactions if cell in view.observed_losses
    ]
    total_pulls = len(observed_interactions)
    row_scores: dict[str, float] = {}
    for row in rows:
        pulls = [cell for cell in observed_interactions if cell[0] == row]
        if not pulls:
            row_scores[row] = float("inf")
            continue
        q = float(np.mean([_reward_rate(cell, view) for cell in pulls]))
        row_scores[row] = q + UCB_EXPLORATION * math.sqrt(
            math.log(max(2, total_pulls)) / len(pulls)
        )

    # Handle the conventional +inf initialization without passing it through
    # the finite-score tie helper.
    unvisited = sorted(row for row, score in row_scores.items() if math.isinf(score))
    if unvisited:
        selected_row = unvisited[int(rng.integers(len(unvisited)))]
    else:
        selected_row = str(_choose_tied_max(row_scores, rng))
    candidates = sorted(cell for cell in view.legal_actions if cell[0] == selected_row)
    return candidates[int(rng.integers(len(candidates)))]


def _additive_predictions(view: PolicyView) -> dict[Cell, float]:
    """Least-squares additive completion fit using observed cells only."""

    rows, columns = view.rows, view.columns
    observations = list(view.observed_losses.items())
    design = np.zeros((len(observations), 1 + len(rows) - 1 + len(columns) - 1))
    target = np.zeros(len(observations))
    for i, ((row, col), loss) in enumerate(observations):
        design[i, 0] = 1.0
        if row != rows[0]:
            design[i, 1 + rows.index(row) - 1] = 1.0
        if col != columns[0]:
            design[i, 1 + len(rows) - 1 + columns.index(col) - 1] = 1.0
        target[i] = float(loss)
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]

    predictions: dict[Cell, float] = {}
    for action in view.legal_actions:
        row, col = action
        x = np.zeros(design.shape[1])
        x[0] = 1.0
        if row != rows[0]:
            x[1 + rows.index(row) - 1] = 1.0
        if col != columns[0]:
            x[1 + len(rows) - 1 + columns.index(col) - 1] = 1.0
        predictions[action] = float(x @ coefficients)
    return predictions


def _select_additive(view: PolicyView, rng: np.random.Generator) -> Cell:
    predictions = _additive_predictions(view)
    scores = {
        action: (
            float(view.observed_losses[(action[0], view.baseline_col)])
            - predictions[action]
        )
        / float(view.primary_costs[action])
        for action in view.legal_actions
    }
    return _choose_tied_max(scores, rng)  # type: ignore[return-value]


def _prior_record(priors: Mapping[str, Any], action: Cell) -> Mapping[str, Any]:
    payload: Mapping[str, Any] = priors
    nested = priors.get("priors") if isinstance(priors, Mapping) else None
    if isinstance(nested, Mapping):
        payload = nested
    record = payload.get(f"{action[0]}__{action[1]}", {})
    return record if isinstance(record, Mapping) else {}


def _prior_gain_logloss(
    priors: Mapping[str, Any], action: Cell, row_baseline_loss: float
) -> float:
    record = _prior_record(priors, action)
    try:
        if "expected_gain_logloss" in record:
            value = float(record["expected_gain_logloss"])
        elif "expected_gain" in record:
            value = float(record["expected_gain"])
        else:
            value = row_baseline_loss * float(record.get("expected_gain_pct", 0.0)) / 100.0
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _prior_rates(view: PolicyView, priors: Mapping[str, Any]) -> dict[Cell, float]:
    rates: dict[Cell, float] = {}
    for action in view.all_interactions:
        record = _prior_record(priors, action)
        try:
            predicted_cost = float(record.get("expected_cost_s", 0.0))
        except (TypeError, ValueError):
            predicted_cost = 0.0
        if not math.isfinite(predicted_cost) or predicted_cost <= 0.0:
            # Failed/missing priors are neutral and use the common known action
            # cost only to keep the rate finite; successful Sarvam estimates use
            # their own predicted cost, never an unseen measured score.
            predicted_cost = float(view.primary_costs[action])
        rates[action] = _prior_gain_logloss(
            priors,
            action,
            float(view.observed_losses[(action[0], view.baseline_col)]),
        ) / predicted_cost
    return rates


def _prior_probabilities(
    view: PolicyView, priors: Mapping[str, Any]
) -> dict[Cell, float]:
    rates = _prior_rates(view, priors)
    ordered = list(view.all_interactions)
    values = np.asarray([rates[action] for action in ordered], dtype=float)
    std = float(values.std())
    standardized = (values - float(values.mean())) / std if std > 0.0 else np.zeros_like(values)
    logits = standardized / PRIOR_TEMPERATURE
    logits -= logits.max()
    weights = np.exp(logits)
    weights /= weights.sum()
    return {action: float(weight) for action, weight in zip(ordered, weights)}


def _select_prior_greedy(
    view: PolicyView, priors: Mapping[str, Any], rng: np.random.Generator
) -> Cell:
    rates = _prior_rates(view, priors)
    return _choose_tied_max(
        {action: rates[action] for action in view.legal_actions}, rng
    )  # type: ignore[return-value]


def _select_puct_style(
    view: PolicyView, priors: Mapping[str, Any], rng: np.random.Generator
) -> Cell:
    """Select through row Q/N statistics and frozen Sarvam child priors."""

    probabilities = _prior_probabilities(view, priors)
    observed_interactions = [
        cell for cell in view.all_interactions if cell in view.observed_losses
    ]
    total_visits = len(observed_interactions)
    available_rows = sorted({row for row, _ in view.legal_actions})
    remaining_mass = {
        row: sum(
            probabilities[action]
            for action in view.legal_actions
            if action[0] == row
        )
        for row in available_rows
    }
    mass_total = sum(remaining_mass.values())
    if mass_total <= 0.0:
        row_prior = {row: 1.0 / len(available_rows) for row in available_rows}
    else:
        row_prior = {row: remaining_mass[row] / mass_total for row in available_rows}

    row_scores: dict[str, float] = {}
    for row in available_rows:
        pulls = [cell for cell in observed_interactions if cell[0] == row]
        q = float(np.mean([_reward_rate(cell, view) for cell in pulls])) if pulls else 0.0
        u = (
            PUCT_EXPLORATION
            * row_prior[row]
            * math.sqrt(1.0 + total_visits)
            / (1.0 + len(pulls))
        )
        row_scores[row] = q + u
    selected_row = str(_choose_tied_max(row_scores, rng))
    child_scores = {
        action: probabilities[action]
        for action in view.legal_actions
        if action[0] == selected_row
    }
    return _choose_tied_max(child_scores, rng)  # type: ignore[return-value]


def choose_action(
    policy: str,
    view: PolicyView,
    rng: np.random.Generator,
    priors: Mapping[str, Any] | None = None,
) -> Cell:
    """Choose one legal action without access to unobserved result scores."""

    canonical = _canonical_policy(policy)
    if not view.legal_actions:
        raise ValueError("policy was asked to choose after all interactions were observed")
    if canonical == "uniform_random":
        return _select_uniform(view, rng)
    if canonical == "prior_free_ucb1":
        # Do not pass priors into the UCB implementation.  This structural
        # separation is what makes changed Sarvam files irrelevant to UCB.
        return _select_ucb1(view, rng)
    if canonical == "additive_completion_greedy":
        return _select_additive(view, rng)
    if canonical == "sarvam_prior_greedy":
        return _select_prior_greedy(view, priors or {}, rng)
    return _select_puct_style(view, priors or {}, rng)


def _cost_of_cells(
    cells: Sequence[Cell],
    model_costs: Mapping[Cell, float],
    prep_costs: Mapping[str, float],
    touched_columns: set[str] | None = None,
) -> tuple[float, set[str]]:
    touched = set() if touched_columns is None else set(touched_columns)
    total = 0.0
    for cell in cells:
        total += float(model_costs[cell])
        column = cell[1]
        if column not in touched:
            total += float(prep_costs.get(column, 0.0))
            touched.add(column)
    return total, touched


def _row_specific_gain(
    action: Cell,
    losses: Mapping[Cell, float],
    baseline_col: str,
) -> float:
    return float(losses[(action[0], baseline_col)] - losses[action])


def run_trajectory(
    *,
    policy: str,
    rows: Sequence[str],
    columns: Sequence[str],
    observation_losses: Mapping[Cell, float],
    evaluation_losses: Mapping[Cell, float],
    primary_model_costs: Mapping[Cell, float],
    wall_model_costs: Mapping[Cell, float],
    prep_cpu_costs: Mapping[str, float],
    prep_wall_costs: Mapping[str, float],
    priors: Mapping[str, Any] | None,
    rng: np.random.Generator,
    mode: str = "mean",
    sim: int = 0,
    observation_seed: Any | None = None,
    anchor_row: str = ANCHOR_ROW,
    baseline_col: str = BASELINE_COL,
    max_interaction_steps: int | None = None,
) -> pd.DataFrame:
    """Run one replay trajectory.

    ``observation_losses`` is consulted by the simulator only *after* the
    policy returns an action.  ``evaluation_losses`` is held-out/reporting
    truth and is never included in :class:`PolicyView`.
    """

    row_order, column_order = tuple(rows), tuple(columns)
    cross = initial_cross(row_order, column_order, anchor_row, baseline_col)
    interactions = interaction_cells(row_order, column_order, anchor_row, baseline_col)
    expected_cells = set(cross).union(interactions)
    for label, mapping in (
        ("observation loss", observation_losses),
        ("evaluation loss", evaluation_losses),
        ("primary model cost", primary_model_costs),
        ("wall model cost", wall_model_costs),
    ):
        absent = expected_cells.difference(mapping)
        if absent:
            raise ValueError(f"{label} mapping is missing cells: {sorted(absent)[:5]}")
    if any(float(primary_model_costs[cell]) <= 0.0 for cell in expected_cells):
        raise ValueError("primary model action costs must be positive")

    observed = {cell: float(observation_losses[cell]) for cell in cross}
    revealed = set(cross)
    legal = list(interactions)
    common_cpu, touched_cpu = _cost_of_cells(
        cross, primary_model_costs, prep_cpu_costs
    )
    common_wall, touched_wall = _cost_of_cells(cross, wall_model_costs, prep_wall_costs)
    cumulative_cpu, cumulative_wall = common_cpu, common_wall
    all_cpu, _ = _cost_of_cells(
        tuple(cross) + tuple(interactions), primary_model_costs, prep_cpu_costs
    )
    interaction_budget = all_cpu - common_cpu

    oracle_best_loss = min(float(evaluation_losses[cell]) for cell in expected_cells)
    oracle_best_cells = {
        cell
        for cell in expected_cells
        if abs(float(evaluation_losses[cell]) - oracle_best_loss) <= TIE_TOLERANCE
    }
    oracle_best_gain = max(
        0.0,
        max(
            _row_specific_gain(cell, evaluation_losses, baseline_col)
            for cell in interactions
        ),
    )

    records: list[dict[str, Any]] = []

    def append_record(
        *,
        step: int,
        phase: str,
        selected: Cell | None,
        incremental_cpu: float,
        incremental_wall: float,
    ) -> None:
        best_loss = min(float(evaluation_losses[cell]) for cell in revealed)
        found_interactions = [cell for cell in interactions if cell in revealed]
        best_gain = max(
            [0.0]
            + [
                _row_specific_gain(cell, evaluation_losses, baseline_col)
                for cell in found_interactions
            ]
        )
        regret = max(0.0, best_loss - oracle_best_loss)
        gain_regret = max(0.0, oracle_best_gain - best_gain)
        progress = (
            (cumulative_cpu - common_cpu) / interaction_budget
            if interaction_budget > 0.0
            else 1.0
        )
        selected_observed = (
            float(observation_losses[selected]) if selected is not None else np.nan
        )
        selected_evaluation = (
            float(evaluation_losses[selected]) if selected is not None else np.nan
        )
        selected_observed_gain = (
            _row_specific_gain(selected, observation_losses, baseline_col)
            if selected is not None
            else np.nan
        )
        selected_evaluation_gain = (
            _row_specific_gain(selected, evaluation_losses, baseline_col)
            if selected is not None
            else np.nan
        )
        records.append(
            {
                "policy": _canonical_policy(policy),
                "replay_mode": mode,
                "sim": sim,
                "observation_seed": observation_seed,
                "step": step,
                "phase": phase,
                "selected_row": selected[0] if selected is not None else "",
                "selected_col": selected[1] if selected is not None else "",
                "revealed_cells": len(revealed),
                "initial_cross_cells": len(cross),
                "incremental_primary_cpu_s": float(incremental_cpu),
                "cum_primary_cpu_s": float(cumulative_cpu),
                "cum_cost": float(cumulative_cpu),
                "cum_cost_s": float(cumulative_cpu),
                "incremental_wall_s": float(incremental_wall),
                "cum_wall_s": float(cumulative_wall),
                "acquisition_cost_fraction": float(np.clip(progress, 0.0, 1.0)),
                "selected_observed_logloss": selected_observed,
                "selected_evaluation_logloss": selected_evaluation,
                "selected_observed_gain_vs_row_d0": selected_observed_gain,
                "selected_evaluation_gain_vs_row_d0": selected_evaluation_gain,
                "best_logloss": float(best_loss),
                "best_score": float(best_loss),
                "oracle_best_logloss": float(oracle_best_loss),
                "regret": float(regret),
                "epsilon_optimal_hit": bool(regret <= EPSILON_LOGLOSS + TIE_TOLERANCE),
                "exact_best_hit": bool(revealed.intersection(oracle_best_cells)),
                "best_row_specific_gain": float(best_gain),
                "oracle_best_row_specific_gain": float(oracle_best_gain),
                "row_specific_gain_regret": float(gain_regret),
            }
        )

    append_record(
        step=0,
        phase="initial_cross",
        selected=None,
        incremental_cpu=common_cpu,
        incremental_wall=common_wall,
    )

    n_steps = len(interactions) if max_interaction_steps is None else min(
        len(interactions), max_interaction_steps
    )
    for step in range(1, n_steps + 1):
        view = PolicyView(
            rows=row_order,
            columns=column_order,
            anchor_row=anchor_row,
            baseline_col=baseline_col,
            legal_actions=tuple(legal),
            all_interactions=interactions,
            observed_losses=dict(observed),
            primary_costs=dict(primary_model_costs),
        )
        selected = choose_action(policy, view, rng, priors)
        if selected not in legal:
            raise AssertionError(f"policy returned illegal or repeated action {selected}")

        # This is the sole reveal point: only after selection does the simulator
        # read the selected cell's measured observation.
        observed[selected] = float(observation_losses[selected])
        revealed.add(selected)
        legal.remove(selected)
        incremental_cpu, touched_cpu = _cost_of_cells(
            [selected], primary_model_costs, prep_cpu_costs, touched_cpu
        )
        incremental_wall, touched_wall = _cost_of_cells(
            [selected], wall_model_costs, prep_wall_costs, touched_wall
        )
        cumulative_cpu += incremental_cpu
        cumulative_wall += incremental_wall
        append_record(
            step=step,
            phase="interaction",
            selected=selected,
            incremental_cpu=incremental_cpu,
            incremental_wall=incremental_wall,
        )

    return pd.DataFrame.from_records(records)


def _stepwise_aurc(trajectory: pd.DataFrame) -> float:
    ordered = trajectory.sort_values("step")
    fractions = ordered["acquisition_cost_fraction"].to_numpy(dtype=float)
    regrets = ordered["regret"].to_numpy(dtype=float)
    area, previous_x, previous_regret = 0.0, 0.0, float(regrets[0])
    for x, regret in zip(fractions[1:], regrets[1:]):
        x = float(np.clip(x, previous_x, 1.0))
        area += (x - previous_x) * previous_regret
        previous_x, previous_regret = x, float(regret)
    area += (1.0 - previous_x) * previous_regret
    return float(area)


def trajectory_metrics(trajectory: pd.DataFrame) -> dict[str, Any]:
    """Calculate preregistered outcomes for one complete stochastic simulation."""

    ordered = trajectory.sort_values("step").reset_index(drop=True)
    if float(ordered.iloc[-1]["acquisition_cost_fraction"]) < 1.0 - 1e-9:
        raise ValueError("summary metrics require a complete replay trajectory")
    metrics: dict[str, Any] = {"aurc": _stepwise_aurc(ordered)}
    for fraction in BUDGET_FRACTIONS:
        eligible = ordered[ordered["acquisition_cost_fraction"] <= fraction + 1e-12]
        state = eligible.iloc[-1] if not eligible.empty else ordered.iloc[0]
        metrics[f"regret_at_{int(100 * fraction)}pct"] = float(state["regret"])
        metrics[f"gain_regret_at_{int(100 * fraction)}pct"] = float(
            state["row_specific_gain_regret"]
        )

    common_cost = float(ordered.iloc[0]["cum_primary_cpu_s"])
    for label, column in (
        ("epsilon", "epsilon_optimal_hit"),
        ("exact_best", "exact_best_hit"),
    ):
        hits = ordered[ordered[column].astype(bool)]
        reached = not hits.empty
        metrics[f"{label}_reached"] = reached
        metrics[f"{label}_cost_s"] = (
            float(hits.iloc[0]["cum_primary_cpu_s"]) if reached else np.nan
        )
        metrics[f"{label}_additional_cost_s"] = (
            float(hits.iloc[0]["cum_primary_cpu_s"] - common_cost)
            if reached
            else np.nan
        )
        metrics[f"{label}_cost_fraction"] = (
            float(hits.iloc[0]["acquisition_cost_fraction"]) if reached else np.nan
        )
    return metrics


def summarize_replays(replay: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-simulation and aggregate policy metrics."""

    simulation_rows: list[dict[str, Any]] = []
    keys = ["replay_mode", "policy", "sim"]
    for key, trajectory in replay.groupby(keys, sort=False, dropna=False):
        metrics = trajectory_metrics(trajectory)
        simulation_rows.append(dict(zip(keys, key)) | metrics)
    per_sim = pd.DataFrame(simulation_rows)

    aggregate_rows: list[dict[str, Any]] = []
    for (mode, policy), group in per_sim.groupby(["replay_mode", "policy"], sort=False):
        row: dict[str, Any] = {
            "replay_mode": mode,
            "policy": policy,
            "n_sim": int(len(group)),
            "aurc_mean": float(group["aurc"].mean()),
            "aurc_median": float(group["aurc"].median()),
        }
        for fraction in BUDGET_FRACTIONS:
            suffix = f"{int(100 * fraction)}pct"
            row[f"regret_at_{suffix}_mean"] = float(group[f"regret_at_{suffix}"].mean())
            row[f"regret_at_{suffix}_median"] = float(
                group[f"regret_at_{suffix}"].median()
            )
            row[f"gain_regret_at_{suffix}_mean"] = float(
                group[f"gain_regret_at_{suffix}"].mean()
            )
        for label in ("epsilon", "exact_best"):
            reached = group[f"{label}_reached"].astype(bool)
            row[f"{label}_success_probability"] = float(reached.mean())
            # Failures stay censored (NaN) and are never assigned full-budget costs.
            successful_costs = group.loc[reached, f"{label}_cost_s"]
            successful_fractions = group.loc[reached, f"{label}_cost_fraction"]
            row[f"{label}_cost_median_s"] = (
                float(successful_costs.median()) if not successful_costs.empty else np.nan
            )
            row[f"{label}_cost_fraction_median"] = (
                float(successful_fractions.median())
                if not successful_fractions.empty
                else np.nan
            )
        aggregate_rows.append(row)
    aggregate = pd.DataFrame(aggregate_rows)

    # Ratios are reported only when both policies reach the target in every
    # simulation.  This avoids manufacturing a number from censored failures.
    for mode in aggregate["replay_mode"].unique():
        mode_mask = aggregate["replay_mode"] == mode
        random_rows = aggregate[
            mode_mask & (aggregate["policy"] == "uniform_random")
        ]
        if random_rows.empty:
            continue
        random_row = random_rows.iloc[0]
        for label in ("epsilon", "exact_best"):
            ratio_col = f"{label}_cost_ratio_vs_uniform_random"
            aggregate.loc[mode_mask, ratio_col] = np.nan
            random_ok = random_row[f"{label}_success_probability"] == 1.0
            random_cost = float(random_row[f"{label}_cost_median_s"])
            if not random_ok or not math.isfinite(random_cost) or random_cost <= 0.0:
                continue
            for index, candidate in aggregate[mode_mask].iterrows():
                candidate_ok = candidate[f"{label}_success_probability"] == 1.0
                candidate_cost = float(candidate[f"{label}_cost_median_s"])
                if candidate_ok and math.isfinite(candidate_cost):
                    aggregate.loc[index, ratio_col] = candidate_cost / random_cost
    return per_sim, aggregate


def _trajectory_seed(base_seed: int, mode_index: int, policy_index: int, sim: int) -> int:
    # SeedSequence avoids Python's process-randomized hash and makes every
    # policy/mode/simulation stream stable across machines.
    return int(
        np.random.SeedSequence([base_seed, mode_index, policy_index, sim]).generate_state(1)[0]
    )


def replay_grid(
    grid: MeasuredGrid,
    priors: Mapping[str, Any] | None,
    *,
    n_sim: int,
    base_seed: int = REPLAY_SEED,
    include_noisy_holdout: bool = True,
    anchor_row: str = ANCHOR_ROW,
    baseline_col: str = BASELINE_COL,
) -> pd.DataFrame:
    if n_sim <= 0:
        raise ValueError("n_sim must be positive")
    mean_losses = grid.mean_map(grid.losses)
    mean_cpu = grid.mean_map(grid.model_cpu_costs)
    mean_wall = grid.mean_map(grid.model_wall_costs)
    modes = ["mean"]
    if include_noisy_holdout and len(grid.seeds) >= 2:
        modes.append("noisy_seed_to_heldout")

    trajectories: list[pd.DataFrame] = []
    for mode_index, mode in enumerate(modes):
        for policy_index, policy in enumerate(POLICIES):
            for sim in range(n_sim):
                if mode == "mean":
                    observation_seed = None
                    observation_losses = mean_losses
                    evaluation_losses = mean_losses
                    model_cpu = mean_cpu
                    model_wall = mean_wall
                else:
                    observation_seed = grid.seeds[sim % len(grid.seeds)]
                    observation_losses = grid.seed_map(grid.losses, observation_seed)
                    evaluation_losses = grid.heldout_loss_map(observation_seed)
                    model_cpu = grid.seed_map(grid.model_cpu_costs, observation_seed)
                    model_wall = grid.seed_map(grid.model_wall_costs, observation_seed)
                rng = np.random.default_rng(
                    _trajectory_seed(base_seed, mode_index, policy_index, sim)
                )
                trajectories.append(
                    run_trajectory(
                        policy=policy,
                        rows=grid.rows,
                        columns=grid.columns,
                        observation_losses=observation_losses,
                        evaluation_losses=evaluation_losses,
                        primary_model_costs=model_cpu,
                        wall_model_costs=model_wall,
                        prep_cpu_costs=grid.prep_cpu_costs,
                        prep_wall_costs=grid.prep_wall_costs,
                        priors=priors,
                        rng=rng,
                        mode=mode,
                        sim=sim,
                        observation_seed=observation_seed,
                        anchor_row=anchor_row,
                        baseline_col=baseline_col,
                    )
                )
    return pd.concat(trajectories, ignore_index=True)


def run_policy(
    name: str,
    g: pd.DataFrame,
    priors: Mapping[str, Any],
    rng: np.random.Generator,
    gamma: float = 1.0,
    c_puct: float = PUCT_EXPLORATION,
) -> tuple[list[Cell], dict[Cell, float], dict[Cell, float]]:
    """Compatibility wrapper around the original ``run_policy`` API.

    The returned order now correctly begins with the common cross and then the
    legal interactions.  Policy constants are frozen; non-default overrides
    are rejected rather than silently changing the preregistered replay.
    """

    if gamma != 1.0 or c_puct != PUCT_EXPLORATION:
        raise ValueError("replay policy constants are frozen by preregistration")
    required = {"row", "col", "score", "cost"}
    if not required.issubset(g.columns):
        raise ValueError(f"legacy policy frame must contain {sorted(required)}")
    rows = tuple(dict.fromkeys(g["row"].astype(str)))
    columns = tuple(dict.fromkeys(g["col"].astype(str)))
    score = {
        (str(row), str(col)): float(value)
        for row, col, value in g[["row", "col", "score"]].itertuples(index=False, name=None)
    }
    cost = {
        (str(row), str(col)): float(value)
        for row, col, value in g[["row", "col", "cost"]].itertuples(index=False, name=None)
    }
    trajectory = run_trajectory(
        policy=name,
        rows=rows,
        columns=columns,
        observation_losses=score,
        evaluation_losses=score,
        primary_model_costs=cost,
        wall_model_costs=cost,
        prep_cpu_costs={col: 0.0 for col in columns},
        prep_wall_costs={col: 0.0 for col in columns},
        priors=priors,
        rng=rng,
    )
    cross = list(initial_cross(rows, columns))
    selected = list(
        zip(
            trajectory.loc[trajectory["phase"] == "interaction", "selected_row"],
            trajectory.loc[trajectory["phase"] == "interaction", "selected_col"],
        )
    )
    return cross + selected, score, cost


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--n-sim", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=REPLAY_SEED)
    parser.add_argument("--results")
    parser.add_argument("--priors")
    parser.add_argument("--output")
    parser.add_argument("--summary-output")
    parser.add_argument("--summary-json")
    parser.add_argument("--mean-only", action="store_true")
    parser.add_argument("--allow-wall-cost-fallback", action="store_true")
    parser.add_argument(
        "--allow-missing-priors",
        action="store_true",
        help="synthetic rehearsal only: explicitly replace absent Sarvam priors with neutral values",
    )
    parser.add_argument(
        "--column-scope",
        choices=["primary", "all"],
        default="primary",
        help=(
            "primary uses only in-place D0-D3 columns; all is the separately "
            "disclosed external-data sensitivity analysis"
        ),
    )
    args = parser.parse_args()
    if args.seed != REPLAY_SEED:
        parser.error(
            f"the replay RNG seed is preregistered as {REPLAY_SEED} and cannot be changed"
        )

    spec_path = Path(args.spec)
    spec = yaml.safe_load(spec_path.read_text())
    task = str(spec["task"])
    selected_columns = scoped_columns(spec, args.column_scope)
    replay_spec = copy.deepcopy(spec)
    replay_spec["columns"] = {
        name: spec["columns"][name] for name in selected_columns
    }
    results_path = Path(args.results or f"out/{task}_results.csv")
    priors_path = Path(args.priors or f"out/{task}_priors.json")
    scope_suffix = "" if args.column_scope == "primary" else "_all"
    output_path = Path(args.output or f"out/{task}{scope_suffix}_replay.csv")
    summary_path = Path(
        args.summary_output or f"out/{task}{scope_suffix}_replay_summary.csv"
    )
    summary_json_path = Path(
        args.summary_json or f"out/{task}{scope_suffix}_replay_summary.json"
    )

    grid = load_grid(
        results_path,
        replay_spec,
        allow_wall_cost_fallback=args.allow_wall_cost_fallback,
    )
    if priors_path.exists():
        priors: Mapping[str, Any] = json.loads(priors_path.read_text())
        from priors_sarvam import _sha256_json, _scientific_spec

        validate_prior_cache(
            priors,
            grid.rows,
            grid.columns,
            str(spec.get("baseline_column", BASELINE_COL)),
            _sha256_json(_scientific_spec(spec)),
        )
        priors_status = "frozen_cache_validated"
    elif args.allow_missing_priors:
        priors = {}
        priors_status = "explicit_neutral_synthetic_rehearsal"
    else:
        raise FileNotFoundError(
            f"missing frozen Sarvam prior cache {priors_path}; collect priors before replay"
        )
    replay = replay_grid(
        grid,
        priors,
        n_sim=args.n_sim,
        base_seed=args.seed,
        include_noisy_holdout=not args.mean_only,
    )
    per_sim, summary = summarize_replays(replay)

    for path in (output_path, summary_path, summary_json_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    replay.to_csv(output_path, index=False)
    summary.to_csv(summary_path, index=False)
    metadata = {
        "task": task,
        "column_scope": args.column_scope,
        "columns": list(selected_columns),
        "results_path": str(results_path),
        "priors_path": str(priors_path),
        "priors_status": priors_status,
        "n_sim_per_policy_mode": args.n_sim,
        "policies": list(POLICIES),
        "initialization": "all rows at D0 plus all columns on anchor (A + D - 1)",
        "legal_post_initialization_actions": "non-anchor x nonbaseline interactions only",
        "primary_cost_source": grid.primary_cost_source,
        "wall_cost_source": grid.wall_cost_source,
        "epsilon_logloss": EPSILON_LOGLOSS,
        "budget_fractions": list(BUDGET_FRACTIONS),
        "constants": {
            "replay_seed": args.seed,
            "ucb_exploration": UCB_EXPLORATION,
            "puct_style_exploration": PUCT_EXPLORATION,
            "reward_scale_logloss": REWARD_SCALE_LOGLOSS,
            "sarvam_prior_temperature": PRIOR_TEMPERATURE,
        },
        "noisy_replay": (
            "one model seed observed; mean of all remaining seeds used only for evaluation"
            if not args.mean_only and len(grid.seeds) >= 2
            else "disabled"
        ),
        "summary": summary.to_dict(orient="records"),
    }
    summary_json_path.write_text(
        json.dumps(_json_safe(metadata), indent=2, sort_keys=True) + "\n"
    )
    print(f"replay written: {output_path}")
    print(f"replay summary written: {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
