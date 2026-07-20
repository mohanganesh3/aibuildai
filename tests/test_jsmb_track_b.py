from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.jsmb_track_b import (
    AdditiveCompletionPolicy,
    Budget,
    BudgetViolation,
    CategoricalGPEIPolicy,
    CellRecord,
    DEFAULT_BUDGET,
    LedgerIntegrityError,
    NaiveAlternatingPolicy,
    OracleAccessError,
    PolicyMetrics,
    PolicyViolation,
    RandomKPolicy,
    SealedLookupBroker,
    SequentialPolicy,
    TrackBError,
    U3Policy,
    aggregate_win_tie_loss,
    benchmark_policies,
    deterministic_random_replay,
    run_policy,
)


ALGORITHMS = ("anchor", "model_a", "model_b")
DATA_STATES = (
    "D0_original",
    "D1_clean",
    "D2_transform",
    "D3_external",
    "D4_noop",
)
ROOT = ("anchor", "D0_original")


def matrix(*, hidden_shift: float = 0.0, flat_cost: float | None = None):
    row = {"anchor": 0.34, "model_a": 0.25, "model_b": 0.29}
    column = {
        "D0_original": 0.0,
        "D1_clean": -0.010,
        "D2_transform": -0.015,
        "D3_external": -0.030,
        "D4_noop": 0.0,
    }
    records = []
    for row_index, algorithm in enumerate(ALGORITHMS):
        for column_index, data in enumerate(DATA_STATES):
            interaction = 0.0
            if (algorithm, data) == ("model_a", "D3_external"):
                interaction = -0.040 + hidden_shift
            if (algorithm, data) == ("model_b", "D3_external"):
                interaction = 0.025
            cost = (
                flat_cost
                if flat_cost is not None
                else 1.0 + 0.35 * row_index + 0.15 * column_index
            )
            records.append(
                CellRecord.create(
                    (algorithm, data),
                    loss=row[algorithm] + column[data] + interaction,
                    cost_units=cost,
                )
            )
    return tuple(records)


def broker(
    tmp_path: Path,
    *,
    policy_name: str = "SEQ",
    records=None,
    budget: Budget = DEFAULT_BUDGET,
    ledger_name: str = "ledger.jsonl",
):
    return SealedLookupBroker(
        task_id="synthetic-jsmb",
        run_id=f"synthetic-{policy_name.casefold()}",
        policy_name=policy_name,
        algorithms=ALGORITHMS,
        data_states=DATA_STATES,
        anchor_algorithm="anchor",
        baseline_data="D0_original",
        records=records or matrix(),
        ledger_path=tmp_path / ledger_name,
        budget=budget,
    )


def decide_and_purchase(instance: SealedLookupBroker, cell):
    instance.record_decision(cell, diagnostics={"test": True})
    return instance.purchase_pending()


def stop_and_reveal(instance: SealedLookupBroker):
    instance.record_decision(None, diagnostics={"test_stop": True})
    instance.close_pending(reason="test_stop")
    return instance.reveal_oracle()


def test_cell_records_are_canonical_and_tamper_evident():
    first = CellRecord.create(("a", "D0"), loss=0.2, cost_units=1.5)
    second = CellRecord.create(["a", "D0"], loss=0.2, cost_units=1.5)
    assert first == second
    with pytest.raises(Exception, match="cost_units"):
        CellRecord.create(("a", "D0"), loss=0.2, cost_units=0)
    with pytest.raises(Exception, match="content hash"):
        replace(first, record_sha256="0" * 64).validate()


def test_policy_snapshot_contains_only_quotes_and_purchased_outcomes(tmp_path: Path):
    instance = broker(tmp_path)
    initial = instance.snapshot()
    assert initial.observations == ()
    assert not hasattr(initial, "oracle")
    assert all(not hasattr(quote, "loss") for quote in initial.quotes)
    assert "loss" not in json.dumps([quote.to_dict() for quote in initial.quotes])

    observed = decide_and_purchase(instance, ROOT)
    current = instance.snapshot()
    assert current.observations == (observed,)
    assert set(current.observation_map) == {ROOT}
    assert len(current.quotes) == len(ALGORITHMS) * len(DATA_STATES)
    with pytest.raises(OracleAccessError, match="unavailable"):
        _ = instance.oracle


def test_hidden_unpurchased_scores_cannot_change_policy_first_choice(tmp_path: Path):
    ordinary = broker(tmp_path, ledger_name="ordinary.jsonl")
    adversarial = broker(
        tmp_path,
        records=matrix(hidden_shift=10_000.0),
        ledger_name="adversarial.jsonl",
    )
    policy = SequentialPolicy()
    assert policy.choose(ordinary.snapshot()) == ROOT
    first_diagnostics = dict(policy.last_diagnostics)
    assert policy.choose(adversarial.snapshot()) == ROOT
    assert policy.last_diagnostics == first_diagnostics
    # Only the commitment changes; neither snapshot contains the hidden values.
    assert ordinary.outcome_commitment != adversarial.outcome_commitment
    assert ordinary.snapshot().to_policy_dict() == adversarial.snapshot().to_policy_dict()


def test_oracle_requires_irreversible_close_and_purchase_is_forbidden_after(tmp_path: Path):
    instance = broker(tmp_path)
    decide_and_purchase(instance, ROOT)
    with pytest.raises(OracleAccessError, match="close-before-reveal"):
        instance.reveal_oracle()
    reveal = stop_and_reveal(instance)
    assert reveal.best_cell == ("model_a", "D3_external")
    assert instance.oracle == reveal
    assert instance.reveal_oracle() == reveal  # idempotent; no duplicate event
    with pytest.raises(PolicyViolation, match="after close"):
        instance.record_decision(("model_a", "D0_original"))
    event_types = instance.ledger.audit()["event_types"]
    assert event_types.index("close") < event_types.index("oracle_reveal")
    assert event_types.count("oracle_reveal") == 1


def test_broker_catches_cell_and_cost_budget_violations(tmp_path: Path):
    cell_limited = broker(
        tmp_path,
        budget=Budget(max_cells=1, max_cost_units=40),
        ledger_name="cell-limit.jsonl",
    )
    decide_and_purchase(cell_limited, ROOT)
    with pytest.raises(BudgetViolation, match="cell policy budget"):
        cell_limited.record_decision(("model_a", "D0_original"))

    cost_limited = broker(
        tmp_path,
        records=matrix(flat_cost=3.0),
        budget=Budget(max_cells=16, max_cost_units=4.0),
        ledger_name="cost-limit.jsonl",
    )
    decide_and_purchase(cost_limited, ROOT)
    with pytest.raises(BudgetViolation, match="unit policy budget"):
        cost_limited.record_decision(("model_a", "D0_original"))


def test_policy_cannot_repeat_or_buy_without_a_recorded_decision(tmp_path: Path):
    instance = broker(tmp_path)
    with pytest.raises(PolicyViolation, match="pending cell decision"):
        instance.purchase_pending()
    decide_and_purchase(instance, ROOT)
    with pytest.raises(PolicyViolation, match="repeated"):
        instance.record_decision(ROOT)


def test_live_policy_can_never_purchase_the_final_oracle_cell(tmp_path: Path):
    instance = broker(tmp_path, budget=Budget(max_cells=99, max_cost_units=999))
    for cell in instance.snapshot().cells[:-1]:
        decide_and_purchase(instance, cell)
    assert instance.snapshot().affordable_cells() == ()
    with pytest.raises(OracleAccessError, match="post-close oracle"):
        instance.record_decision(instance.snapshot().cells[-1])
    reveal = stop_and_reveal(instance)
    assert len(reveal.records) == len(instance.snapshot().cells)
    assert len(instance.purchases) == len(reveal.records) - 1


def test_hash_chained_ledger_detects_any_edit(tmp_path: Path):
    instance = broker(tmp_path)
    decide_and_purchase(instance, ROOT)
    lines = instance.ledger.path.read_text(encoding="utf-8").splitlines()
    event = json.loads(lines[1])
    event["payload"]["selected_cell"] = ["model_b", "D4_noop"]
    lines[1] = json.dumps(event, sort_keys=True)
    instance.ledger.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        instance.ledger.audit()


def test_resume_completes_a_pending_purchase_without_redecision(tmp_path: Path):
    first = broker(tmp_path, ledger_name="resume.jsonl")
    first.record_decision(ROOT, diagnostics={"phase": "root"})
    assert first.purchases == ()

    resumed = broker(tmp_path, ledger_name="resume.jsonl")
    result = run_policy(SequentialPolicy(), resumed)
    assert result.purchases[0].cell == ROOT
    assert len({record.cell for record in result.purchases}) == len(result.purchases)
    assert result.metrics.close_reason in {"policy_stop", "budget_exhausted"}
    assert resumed.ledger.audit()["event_types"].count("decision") == len(
        result.purchases
    ) + 1


def test_all_required_live_policies_share_exact_16_cell_40_cost_ceiling(tmp_path: Path):
    policies = (
        SequentialPolicy(),
        NaiveAlternatingPolicy(),
        RandomKPolicy(seed=77),
        AdditiveCompletionPolicy(),
        CategoricalGPEIPolicy(),
        U3Policy(),
    )
    runs = benchmark_policies(
        task_id="synthetic-jsmb",
        records=matrix(),
        algorithms=ALGORITHMS,
        data_states=DATA_STATES,
        anchor_algorithm="anchor",
        baseline_data="D0_original",
        ledger_directory=tmp_path / "policies",
        policies=policies,
    )
    assert {run.metrics.policy_name for run in runs} == {
        "SEQ",
        "NAIVE",
        "RAND-k",
        "ADD",
        "GP-EI",
        "U3",
    }
    assert {(run.metrics.max_cells, run.metrics.max_cost_units) for run in runs} == {
        (16, 40.0)
    }
    for run in runs:
        assert run.metrics.cells_purchased <= 16
        assert run.metrics.cost_units_spent <= 40.0
        assert 0.0 <= run.metrics.normalized_regret <= 1.0
        assert 0.0 <= run.metrics.regret_cell_area <= 1.0
        ledger = Path(tmp_path / "policies" / f"{run.metrics.policy_name.casefold().replace('-', '-')}.jsonl")
        # File names are implementation slugs; inspect the terminal identity instead.
        assert len(run.metrics.ledger_terminal_sha256) == 64
        assert run.oracle.best_cell == ("model_a", "D3_external")


def test_additive_and_u3_never_read_oracle_during_live_decisions(tmp_path: Path):
    for policy in (AdditiveCompletionPolicy(), U3Policy()):
        instance = broker(
            tmp_path,
            policy_name=policy.name,
            ledger_name=f"{policy.name}.jsonl",
        )
        result = run_policy(policy, instance)
        events = instance.ledger.read()
        reveal_index = next(
            index for index, event in enumerate(events) if event["event_type"] == "oracle_reveal"
        )
        assert all(
            event["event_type"] != "decision" for event in events[reveal_index + 1 :]
        )
        assert result.metrics.cells_purchased < len(matrix())


def test_categorical_gp_deterministic_fallback_is_stable_and_audited(tmp_path: Path):
    policy = CategoricalGPEIPolicy(warmup=1, force_fallback=True)
    instance = broker(
        tmp_path, policy_name=policy.name, ledger_name="gp-fallback.jsonl"
    )
    decide_and_purchase(instance, ROOT)
    first = policy.choose(instance.snapshot())
    diagnostics = dict(policy.last_diagnostics)
    second = policy.choose(instance.snapshot())
    assert first == second
    assert diagnostics == policy.last_diagnostics
    assert diagnostics["fallback"] is True
    assert diagnostics["fallback_reason"] == "forced_for_contract_test"


def test_normalized_regret_cell_area_and_epsilon_exact_flags_are_reported(tmp_path: Path):
    instance = broker(tmp_path, policy_name="SEQ")
    result = run_policy(SequentialPolicy(), instance, epsilon_normalized=0.05)
    metrics = result.metrics
    assert metrics.raw_regret >= 0
    assert metrics.normalized_regret == pytest.approx(
        metrics.raw_regret / (result.oracle.worst_loss - result.oracle.best_loss)
    )
    assert metrics.exact_best is (metrics.raw_regret <= 1e-12)
    assert metrics.epsilon_best is (metrics.normalized_regret <= 0.05 + 1e-12)
    assert 0 <= metrics.regret_cell_area <= 1


def test_ten_thousand_random_replay_is_byte_deterministic():
    first = deterministic_random_replay(
        matrix(), n_replays=10_000, seed=123, purchase_count=7
    )
    second = deterministic_random_replay(
        matrix(), n_replays=10_000, seed=123, purchase_count=7
    )
    assert first == second
    assert first["n_replays"] == 10_000
    assert first["budget"] == {"max_cells": 16, "max_cost_units": 40.0}
    assert first["matched_purchase_count"] == 7
    assert first["cells_purchased"]["mean"] == 7
    assert first["efficiency_axis"] == "purchased_cells"
    assert "regret_cell_area" in first
    assert len(first["replay_identity_sha256"]) == 64
    assert 0 <= first["exact_best_rate"] <= 1
    assert 0 <= first["epsilon_best_rate"] <= 1

    with pytest.raises(TrackBError, match="purchase_count"):
        deterministic_random_replay(matrix(), n_replays=1, purchase_count=17)


def metric(task: str, policy: str, regret: float, *, regret_cell_area: float = 0.2):
    return PolicyMetrics(
        task_id=task,
        run_id=f"{task}-{policy}",
        policy_name=policy,
        selected_cell=ROOT,
        selected_loss=0.2 + regret,
        oracle_cell=ROOT,
        oracle_loss=0.2,
        raw_regret=regret,
        normalized_regret=regret,
        regret_cell_area=regret_cell_area,
        epsilon_best=regret <= 0.01,
        exact_best=regret <= 1e-12,
        cells_purchased=4,
        cost_units_spent=4,
        max_cells=16,
        max_cost_units=40,
        close_reason="policy_stop",
        ledger_terminal_sha256="a" * 64,
    )


def test_win_tie_loss_is_task_level_and_seed_averaged():
    values = [
        metric("t1", "U3", 0.01),
        metric("t1", "U3", 0.03),
        metric("t1", "SEQ", 0.04),
        metric("t2", "U3", 0.02),
        metric("t2", "SEQ", 0.02),
        metric("t3", "U3", 0.05),
        metric("t3", "SEQ", 0.01),
    ]
    result = aggregate_win_tie_loss(
        values, challenger="U3", baseline="SEQ"
    )
    assert result["tasks_compared"] == 3
    assert (result["wins"], result["ties"], result["losses"]) == (1, 1, 1)
    assert result["task_outcomes"] == {
        "t1": "win",
        "t2": "tie",
        "t3": "loss",
    }
