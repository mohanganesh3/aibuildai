from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import replay


ROWS = ("anchor", "row_a", "row_b")
COLS = ("D0_baseline", "D1", "D2")


def synthetic_losses(interaction_shift: float = 0.0):
    losses = {
        ("anchor", "D0_baseline"): 0.80,
        ("anchor", "D1"): 0.77,
        ("anchor", "D2"): 0.82,
        ("row_a", "D0_baseline"): 0.60,
        ("row_a", "D1"): 0.55 + interaction_shift,
        ("row_a", "D2"): 0.62 - interaction_shift,
        ("row_b", "D0_baseline"): 0.70,
        ("row_b", "D1"): 0.69 - interaction_shift,
        ("row_b", "D2"): 0.64 + interaction_shift,
    }
    return losses


def unit_costs():
    return {cell: 1.0 for cell in synthetic_losses()}


def priors(prefer_d1: bool):
    high, low = (50.0, -50.0) if prefer_d1 else (-50.0, 50.0)
    return {
        f"{row}__D1": {"expected_gain_pct": high}
        for row in ("row_a", "row_b")
    } | {
        f"{row}__D2": {"expected_gain_pct": low}
        for row in ("row_a", "row_b")
    }


def run(policy, losses=None, prior_values=None, seed=7, max_steps=None):
    losses = losses or synthetic_losses()
    costs = unit_costs()
    return replay.run_trajectory(
        policy=policy,
        rows=ROWS,
        columns=COLS,
        observation_losses=losses,
        evaluation_losses=losses,
        primary_model_costs=costs,
        wall_model_costs=costs,
        prep_cpu_costs={"D0_baseline": 2.0, "D1": 3.0, "D2": 4.0},
        prep_wall_costs={"D0_baseline": 2.0, "D1": 3.0, "D2": 4.0},
        priors=prior_values or {},
        rng=np.random.default_rng(seed),
        max_interaction_steps=max_steps,
    )


def selected_order(frame):
    interactions = frame[frame["phase"] == "interaction"]
    return list(zip(interactions["selected_row"], interactions["selected_col"]))


def test_every_policy_starts_with_same_cross_and_only_selects_interactions():
    expected_cross = set(replay.initial_cross(ROWS, COLS))
    expected_interactions = set(replay.interaction_cells(ROWS, COLS))
    for policy in replay.POLICIES:
        frame = run(policy, prior_values=priors(True))
        initial = frame.iloc[0]
        assert initial["phase"] == "initial_cross"
        assert initial["revealed_cells"] == len(expected_cross)
        # Five cross model runs + all three first-touch prep costs.
        assert initial["cum_primary_cpu_s"] == pytest.approx(5.0 + 2.0 + 3.0 + 4.0)
        order = selected_order(frame)
        assert set(order) == expected_interactions
        assert len(order) == len(expected_interactions)
        # Prep cannot be charged again after the cross touched every column.
        assert frame.iloc[-1]["cum_primary_cpu_s"] == pytest.approx(18.0)


def test_first_action_has_no_unobserved_score_oracle_leakage():
    """Changing only hidden interactions cannot change a policy's first choice."""

    original = synthetic_losses(interaction_shift=0.0)
    adversarial = synthetic_losses(interaction_shift=10_000.0)
    # The complete A+D-1 observation is identical; only hidden interactions differ.
    for cell in replay.initial_cross(ROWS, COLS):
        assert original[cell] == adversarial[cell]

    for policy in replay.POLICIES:
        first_original = selected_order(
            run(policy, original, priors(True), seed=123, max_steps=1)
        )
        first_adversarial = selected_order(
            run(policy, adversarial, priors(True), seed=123, max_steps=1)
        )
        assert first_original == first_adversarial, policy


def test_ucb1_order_is_byte_identical_when_sarvam_priors_change():
    first = run("prior_free_ucb1", prior_values=priors(True), seed=991)
    second = run("prior_free_ucb1", prior_values=priors(False), seed=991)
    assert selected_order(first) == selected_order(second)
    assert first.to_csv(index=False).encode() == second.to_csv(index=False).encode()


def test_noisy_replay_observes_one_seed_and_evaluates_other_seeds():
    rows, cols, seeds = ROWS, COLS, (0, 1, 2)
    records = []
    base = synthetic_losses()
    for seed in seeds:
        for (row, col), loss in base.items():
            records.append(
                {
                    "row": row,
                    "col": col,
                    "seed": seed,
                    "cv_logloss": loss + seed * 0.01,
                    "cpu_s": 3.0,
                    "prep_cpu_s": 1.0,
                    "model_cpu_s": 2.0,
                    "wall_s": 4.0,
                    "prep_wall_s": 1.0,
                    "model_wall_s": 3.0,
                }
            )
    grid = replay.measured_grid_from_frame(pd.DataFrame(records), rows, cols, seeds)
    frame = replay.replay_grid(grid, priors(True), n_sim=1)
    noisy = frame[
        (frame["replay_mode"] == "noisy_seed_to_heldout")
        & (frame["policy"] == "uniform_random")
    ]
    selected = noisy[noisy["phase"] == "interaction"].iloc[0]
    cell = (selected["selected_row"], selected["selected_col"])
    assert selected["observation_seed"] == 0
    assert selected["selected_observed_logloss"] == pytest.approx(base[cell])
    assert selected["selected_evaluation_logloss"] == pytest.approx(base[cell] + 0.015)


def test_wall_primary_cost_requires_explicit_compatibility_flag():
    records = []
    for seed in (0,):
        for (row, col), loss in synthetic_losses().items():
            records.append(
                {
                    "row": row,
                    "col": col,
                    "seed": seed,
                    "cv_logloss": loss,
                    "wall_s": 2.0,
                }
            )
    frame = pd.DataFrame(records)
    with pytest.raises(ValueError, match="no process CPU cost"):
        replay.measured_grid_from_frame(frame, ROWS, COLS, (0,))
    with pytest.warns(RuntimeWarning, match="using wall time as primary"):
        grid = replay.measured_grid_from_frame(
            frame, ROWS, COLS, (0,), allow_wall_cost_fallback=True
        )
    assert grid.primary_cost_source == "wall_s explicit compatibility fallback"


def test_summary_has_regret_aurc_epsilon_and_exact_best_outcomes():
    trajectories = []
    for sim in range(3):
        frame = run("uniform_random", seed=sim)
        frame["sim"] = sim
        trajectories.append(frame)
    replay_frame = pd.concat(trajectories, ignore_index=True)
    per_sim, summary = replay.summarize_replays(replay_frame)
    assert {"aurc", "regret_at_25pct", "epsilon_reached", "exact_best_reached"}.issubset(
        per_sim.columns
    )
    assert {
        "aurc_mean",
        "regret_at_50pct_mean",
        "epsilon_success_probability",
        "exact_best_cost_median_s",
    }.issubset(summary.columns)
    assert summary.iloc[0]["epsilon_success_probability"] == 1.0


def test_default_primary_scope_excludes_external_columns():
    spec = {
        "baseline_column": "D0_baseline",
        "columns": {
            "D0_baseline": {"op": "none"},
            "D1": {"op": "clean_dedup"},
            "D4": {"op": "gutenberg_external"},
        },
    }
    assert replay.scoped_columns(spec, "primary") == ("D0_baseline", "D1")
    assert replay.scoped_columns(spec, "all") == ("D0_baseline", "D1", "D4")


def test_prior_cache_must_match_spec_and_finalize_every_scoped_edge():
    rows = ("anchor", "r1")
    columns = ("D0_baseline", "D1")
    cache = {
        "_meta": {"spec_sha256": "frozen"},
        "anchor__D1": {"status": {"state": "ok"}},
        "r1__D1": {"status": {"state": "failed"}},
    }
    replay.validate_prior_cache(cache, rows, columns, "D0_baseline", "frozen")
    with pytest.raises(ValueError, match="does not match"):
        replay.validate_prior_cache(cache, rows, columns, "D0_baseline", "changed")
    del cache["r1__D1"]
    with pytest.raises(ValueError, match="incomplete"):
        replay.validate_prior_cache(cache, rows, columns, "D0_baseline", "frozen")
