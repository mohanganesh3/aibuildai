from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.prospective_scheduler_v2 import (
    LiveDecisionLedger,
    LiveObservation,
    StructuralSchedulerError,
    StructuralSchedulerV2,
    run_live_trajectory,
)
from src.run_grid import stable_json_hash


def scheduler() -> StructuralSchedulerV2:
    return StructuralSchedulerV2(
        algorithms=["anchor", "a1", "a2", "a3"],
        data_states=["D0", "D1", "D2", "D3", "D4_external", "D5_external"],
        anchor_algorithm="anchor",
        baseline_data="D0",
        external_data_states=["D4_external", "D5_external"],
        interaction_tolerance=0.008,
        target_regret=0.002,
        min_interaction_probes=2,
        max_interaction_probes=4,
        external_risk_multiplier=2.0,
    )


def outcome(cell: tuple[str, str], *, interaction: float = 0.0) -> float:
    row = {"anchor": 0.30, "a1": 0.25, "a2": 0.27, "a3": 0.29}[cell[0]]
    column = {
        "D0": 0.0,
        "D1": -0.005,
        "D2": 0.002,
        "D3": -0.010,
        "D4_external": -0.020,
        "D5_external": -0.030,
    }[cell[1]]
    return row + column + interaction


def make_observation(cell: tuple[str, str], loss: float) -> LiveObservation:
    return LiveObservation(
        cell=cell,
        loss=loss,
        process_cost_s=1.0,
        artifact_sha256=stable_json_hash({"cell": cell, "loss": loss}),
    )


def test_exact_additive_matrix_stops_after_two_probes_without_hidden_reads(tmp_path: Path):
    policy = scheduler()
    revealed: list[tuple[str, str]] = []

    def evaluate(cell: tuple[str, str]) -> LiveObservation:
        revealed.append(cell)
        return make_observation(cell, outcome(cell))

    ledger = LiveDecisionLedger(tmp_path / "ledger.jsonl", policy.config_sha256)
    history, terminal = run_live_trajectory(
        scheduler=policy, evaluator=evaluate, ledger=ledger
    )
    assert len(history) == 11  # 9-cell cross plus the frozen minimum of two probes.
    assert len(revealed) == 11
    assert terminal.stop_reason == "bounded_additive_completion"
    selected = min(history, key=lambda value: value.loss)
    exhaustive_best = min((outcome(cell), cell) for cell in policy.cells)
    assert selected.loss == pytest.approx(exhaustive_best[0])
    assert set(revealed) != set(policy.cells)
    assert ledger.audit()["event_count"] == 23

    # Completed replay consumes neither evaluator nor hidden outcomes.
    second, second_terminal = run_live_trajectory(
        scheduler=policy,
        evaluator=lambda _cell: (_ for _ in ()).throw(AssertionError("re-evaluated")),
        ledger=ledger,
    )
    assert second == history
    assert second_terminal == terminal


def test_large_interaction_forces_frozen_probe_cap(tmp_path: Path):
    policy = scheduler()
    count = 0

    def evaluate(cell: tuple[str, str]) -> LiveObservation:
        nonlocal count
        count += 1
        interaction = 0.03 if cell not in policy.cross else 0.0
        return make_observation(cell, outcome(cell, interaction=interaction))

    history, terminal = run_live_trajectory(
        scheduler=policy,
        evaluator=evaluate,
        ledger=LiveDecisionLedger(tmp_path / "cap.jsonl", policy.config_sha256),
    )
    assert len(history) == 13
    assert count == 13
    assert terminal.stop_reason == "interaction_probe_cap"
    assert terminal.diagnostics["max_abs_interaction_residual"] == pytest.approx(0.03)


def test_ledger_detects_tampering(tmp_path: Path):
    policy = scheduler()
    ledger = LiveDecisionLedger(tmp_path / "tamper.jsonl", policy.config_sha256)
    decision = policy.decide([])
    ledger.append("decision", {"decision": decision.to_dict()})
    lines = ledger.path.read_text().splitlines()
    record = json.loads(lines[0])
    record["decision"]["target_cell"] = ["a3", "D5_external"]
    ledger.path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(StructuralSchedulerError, match="content hash"):
        ledger.read()
