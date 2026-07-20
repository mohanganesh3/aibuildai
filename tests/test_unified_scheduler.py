from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.unified_scheduler import (
    DecisionLedger,
    HiddenOutcome,
    OnlineObservation,
    SchedulerAction,
    SchedulerConfig,
    SchedulerError,
    SchedulerView,
    SYSTEMS,
    UnifiedPUCTScheduler,
    build_frozen_lattice_actions,
    decision_bytes,
    run_live_unified_trajectory,
    run_matched_system,
    run_unified_trajectory,
)
from src.unified_state import StateError


ALGORITHMS = ("anchor", "a1", "a2")
DATA = ("D0", "D1", "D2")
ROOT = ("anchor", "D0")


def expected_costs(value: float = 1.0):
    return {
        (algorithm, data): value
        for algorithm in ALGORITHMS
        for data in DATA
    }


def outcomes(interaction_shift: float = 0.0, hidden_cost: float = 1.0):
    losses = {
        ("anchor", "D0"): 0.80,
        ("anchor", "D1"): 0.77,
        ("anchor", "D2"): 0.82,
        ("a1", "D0"): 0.60,
        ("a1", "D1"): 0.55 + interaction_shift,
        ("a1", "D2"): 0.62 - interaction_shift,
        ("a2", "D0"): 0.70,
        ("a2", "D1"): 0.69 - interaction_shift,
        ("a2", "D2"): 0.64 + interaction_shift,
    }
    return {
        cell: HiddenOutcome(loss=loss, actual_cost_s=hidden_cost)
        for cell, loss in losses.items()
    }


def actions(gains=None, costs=None):
    return build_frozen_lattice_actions(
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        expected_costs=costs or expected_costs(),
        expected_gains=gains or {},
    )


def run(hidden=None, action_values=None, **kwargs):
    return run_unified_trajectory(
        task_id="synthetic",
        run_id="synthetic-u-v1",
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        actions=action_values or actions(),
        hidden_outcomes=hidden or outcomes(),
        scheduler=UnifiedPUCTScheduler(),
        **kwargs,
    )


def selected(decisions):
    return [
        decision.selected_action_id
        for decision in decisions
        if decision.selected_action_id is not None
    ]


def test_typed_action_contract_rejects_axis_drift():
    legal = SchedulerAction.create(
        edge_type="model",
        phase="cross",
        source_cell=ROOT,
        target_cell=("a1", "D0"),
        expected_gain=0,
        expected_cost_s=1,
        rationale="legal",
    )
    legal.validate()
    illegal = SchedulerAction.create(
        edge_type="data",
        phase="search",
        source_cell=ROOT,
        target_cell=("a1", "D1"),
        expected_gain=0,
        expected_cost_s=1,
        rationale="changes both axes",
    )
    with pytest.raises(SchedulerError, match="may not change the algorithm"):
        illegal.validate()


def test_hidden_interaction_scores_and_costs_cannot_change_first_choice():
    first, _ = run(hidden=outcomes(interaction_shift=0, hidden_cost=1), max_steps=5)
    adversarial = outcomes(interaction_shift=10_000, hidden_cost=1)
    for algorithm in ("a1", "a2"):
        for data in ("D1", "D2"):
            adversarial[(algorithm, data)] = HiddenOutcome(
                loss=adversarial[(algorithm, data)].loss,
                actual_cost_s=99_999,
            )
    second, _ = run(hidden=adversarial, max_steps=5)
    # Four cross actions and the first still-hidden interaction are identical.
    assert selected(first) == selected(second)
    # Even the full first decision record is outcome-independent.
    assert first[0].to_dict() == second[0].to_dict()


def test_full_cross_is_acquired_before_any_interaction():
    decisions, observations = run()
    by_id = {action.action_id: action for action in actions()}
    chosen = [by_id[action_id] for action_id in selected(decisions)]
    assert [action.phase for action in chosen[:4]] == ["cross"] * 4
    assert [action.phase for action in chosen[4:]] == ["search"] * 4
    assert {observation.cell for observation in observations} == set(outcomes())
    assert decisions[-1].stop_reason == "legal_actions_exhausted"


def test_decisions_are_byte_exact_on_deterministic_replay():
    first, _ = run()
    second, _ = run()
    assert decision_bytes(first) == decision_bytes(second)


def test_live_trajectory_materializes_only_committed_cells(tmp_path: Path):
    calls = []
    hidden = outcomes()

    def evaluate(cell):
        calls.append(cell)
        return hidden[cell]

    ledger = DecisionLedger(tmp_path / "live-ledger")
    decisions, observations = run_live_unified_trajectory(
        task_id="synthetic",
        run_id="live-u3-v1",
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        actions=actions(),
        root_outcome=hidden[ROOT],
        evaluate=evaluate,
        scheduler=UnifiedPUCTScheduler(),
        max_steps=3,
        ledger=ledger,
    )

    selected_cells = {
        action.action_id: action.target_cell for action in actions()
    }
    committed = [
        selected_cells[decision.selected_action_id]
        for decision in decisions
        if decision.selected_action_id is not None
    ]
    assert calls == committed
    assert len(calls) == 3
    assert {observation.cell for observation in observations} == {ROOT, *calls}
    assert decisions[-1].stop_reason == "explicit_stop"
    assert ledger.audit()["event_count"] == len(decisions)


def test_live_trajectory_first_decision_cannot_observe_callback_outcomes():
    first_calls = []
    second_calls = []

    def first_evaluator(cell):
        first_calls.append(cell)
        return HiddenOutcome(loss=0.0, actual_cost_s=1)

    def adversarial_evaluator(cell):
        second_calls.append(cell)
        return HiddenOutcome(loss=1_000_000.0, actual_cost_s=99_999)

    kwargs = dict(
        task_id="synthetic",
        run_id="live-no-oracle-v1",
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        actions=actions(),
        root_outcome=HiddenOutcome(loss=0.8, actual_cost_s=1),
        scheduler=UnifiedPUCTScheduler(),
        max_steps=1,
    )
    first, _ = run_live_unified_trajectory(evaluate=first_evaluator, **kwargs)
    second, _ = run_live_unified_trajectory(evaluate=adversarial_evaluator, **kwargs)
    assert first[0].to_dict() == second[0].to_dict()
    assert first_calls == second_calls


def test_percentage_prior_is_converted_only_from_an_observed_baseline():
    action_values = build_frozen_lattice_actions(
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        expected_costs=expected_costs(),
        expected_gain_percentages={cell: 10.0 for cell in expected_costs()},
    )
    decisions, _ = run(action_values=action_values, max_steps=1)
    selected_row = next(
        row for row in decisions[0].candidates if row["selected"]
    )
    # The only observed reference at step zero is root loss 0.8.
    assert selected_row["prior_gain"] == pytest.approx(0.08)


def test_candidate_trace_records_selected_and_rejected_actions():
    decisions, _ = run(max_steps=2)
    second = decisions[1]
    assert len(second.candidates) == len(actions())
    selected_rows = [row for row in second.candidates if row["selected"]]
    assert len(selected_rows) == 1
    assert selected_rows[0]["eligible"] is True
    assert any(row["rejection_reason"] == "action_already_attempted" for row in second.candidates)
    assert any(row["rejection_reason"] == "initial_cross_pending" for row in second.candidates)


def test_budget_is_admitted_on_frozen_estimate_not_hidden_actual_cost():
    decision, observation = run(budget_s=1.5)
    assert selected(decision) == []
    assert decision[-1].stop_reason == "budget_exhausted"
    assert len(observation) == 1


def test_failure_limit_and_external_gate_fail_closed():
    action_values = list(actions())
    gated = action_values[0]
    action_values[0] = SchedulerAction.create(
        edge_type=gated.edge_type,
        phase=gated.phase,
        source_cell=gated.source_cell,
        target_cell=gated.target_cell,
        expected_gain=gated.expected_gain,
        expected_cost_s=gated.expected_cost_s,
        rationale=gated.rationale,
        metadata={"approved": False},
    )
    hidden = outcomes()
    for action in action_values[1:4]:
        hidden[action.target_cell] = HiddenOutcome(
            loss=None,
            actual_cost_s=1,
            status="failed",
            failure_kind="synthetic_failure",
        )
    config = SchedulerConfig(max_failures=1)
    decisions, _ = run_unified_trajectory(
        task_id="synthetic",
        run_id="failure-v1",
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        actions=action_values,
        hidden_outcomes=hidden,
        scheduler=UnifiedPUCTScheduler(config),
    )
    assert decisions[-1].stop_reason == "failure_limit"
    assert all(
        row["rejection_reason"] == "action_gate_not_approved"
        for row in decisions[0].candidates
        if row["action_id"] == action_values[0].action_id
    )


def test_decision_ledger_is_idempotent_and_tamper_evident(tmp_path: Path):
    ledger = DecisionLedger(tmp_path / "ledger")
    decisions, _ = run(max_steps=1)
    for decision in decisions:
        ledger.append(decision)
        ledger.append(decision)
    assert ledger.audit()["event_count"] == len(decisions)
    lines = ledger.path.read_text().splitlines()
    value = json.loads(lines[0])
    value["decision"]["stop_reason"] = "tampered"
    lines[0] = json.dumps(value)
    ledger.path.write_text("\n".join(lines) + "\n")
    with pytest.raises(SchedulerError, match="hash chain"):
        ledger.audit()


def test_secret_context_cannot_enter_decision_trace():
    with pytest.raises(StateError, match="sensitive field"):
        SchedulerAction.create(
            edge_type="model",
            phase="cross",
            source_cell=ROOT,
            target_cell=("a1", "D0"),
            expected_gain=0,
            expected_cost_s=1,
            rationale="bad metadata is caught on creation",
            metadata={"api_token": "not-allowed"},
        )


def test_all_matched_system_definitions_are_executable_and_typed():
    results = {
        system: run_matched_system(
            system=system,
            task_id="synthetic",
            run_id=f"system-{system}",
            algorithms=ALGORITHMS,
            data_states=DATA,
            anchor_algorithm_id="anchor",
            baseline_data_id="D0",
            expected_costs=expected_costs(),
            hidden_outcomes=outcomes(),
        )
        for system in SYSTEMS
    }
    assert {result.system for result in results.values()} == set(SYSTEMS)
    assert len(results["C0"].observations) == 1
    assert len(results["A"].observations) == 3
    assert {action.edge_type for action in results["A"].actions} == {"model"}
    assert len(results["D"].observations) == 3
    assert {action.edge_type for action in results["D"].actions} == {"data"}
    assert results["SEQ"].selected_algorithm_id == "a1"
    assert [action.edge_type for action in results["SEQ"].actions] == [
        "model",
        "model",
        "data",
        "data",
    ]
    assert len(results["ALT"].observations) == 9
    assert len(results["U"].observations) == 9
    assert len(results["X"].observations) == 9
    assert {action.edge_type for action in results["U"].actions[:4]} == {
        "model",
        "data",
    }
    assert {action.edge_type for action in results["U"].actions[4:]} == {
        "interaction"
    }


def test_matched_u_retains_frozen_percentage_prior_metadata():
    percentages = {cell: float(index) for index, cell in enumerate(expected_costs(), 1)}
    sources = {cell: "frozen_unit_prior" for cell in expected_costs()}
    result = run_matched_system(
        system="U",
        task_id="synthetic",
        run_id="system-U-percentages",
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        expected_costs=expected_costs(),
        hidden_outcomes=outcomes(),
        expected_gain_percentages=percentages,
        cost_sources=sources,
        prior_sha256="a" * 64,
    )
    assert result.actions
    for action in result.actions:
        assert action.metadata["expected_gain_pct"] == percentages[action.target_cell]
        assert action.metadata["expected_cost_source"] == "frozen_unit_prior"
        assert action.prior_sha256 == "a" * 64


def test_seq_selects_only_from_observed_d0_results():
    adversarial = outcomes()
    adversarial[("a2", "D1")] = HiddenOutcome(loss=-10_000, actual_cost_s=1)
    result = run_matched_system(
        system="SEQ",
        task_id="synthetic",
        run_id="seq-no-oracle",
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        expected_costs=expected_costs(),
        hidden_outcomes=adversarial,
    )
    assert result.selected_algorithm_id == "a1"
    assert ("a2", "D1") not in {observation.cell for observation in result.observations}


def test_matched_system_budget_uses_expected_admission_cost():
    result = run_matched_system(
        system="A",
        task_id="synthetic",
        run_id="a-budget",
        algorithms=ALGORITHMS,
        data_states=DATA,
        anchor_algorithm_id="anchor",
        baseline_data_id="D0",
        expected_costs=expected_costs(),
        hidden_outcomes=outcomes(hidden_cost=1000),
        budget_s=1.5,
    )
    assert result.stop_reason == "budget_exhausted"
    assert len(result.observations) == 1
