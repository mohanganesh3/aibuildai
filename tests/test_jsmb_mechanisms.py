from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.jsmb_checkpoint import CheckpointDescriptor, EquivalenceTrial, WarmStartTarget
from src.jsmb_mechanisms import (
    FixedCellLattice,
    MechanismCoordinator,
    MechanismResumeDrift,
    PriorCellInput,
    PublicOnlyViolation,
)
from src.jsmb_valuation import AnchorDirectPair, PriorObservation, ValuationRequest


H = "a" * 64


def lattice() -> FixedCellLattice:
    algorithms = ("anchor", "candidate")
    data_states = ("original", "approved_source")
    return FixedCellLattice(
        algorithms=algorithms,
        data_states=data_states,
        anchor_algorithm_id="anchor",
        baseline_data_id="original",
        expected_costs={
            (algorithm, data_state): float(index + 1) * 10.0
            for index, (algorithm, data_state) in enumerate(
                (a, d) for a in algorithms for d in data_states
            )
        },
    )


def valuation(algorithm_id: str) -> ValuationRequest:
    return ValuationRequest(
        task_id="fixture_task",
        algorithm_id=algorithm_id,
        source_id="approved_source",
        oof_losses=(0.05, 0.05, 0.8, 1.0),
        public_descriptors=((0.0, 0.0), (0.1, 0.0), (5.0, 5.0), (5.2, 5.0)),
        source_descriptors=((5.0, 5.0), (5.3, 4.9)),
        estimated_cost_s=20.0,
        source_license="CC-BY-4.0",
        approved=True,
        overlap_audit_passed=True,
    )


def reliable_pairs() -> tuple[AnchorDirectPair, ...]:
    return tuple(
        AnchorDirectPair(f"pair_{index}", anchor, anchor * 2.0)
        for index, anchor in enumerate((0.1, 0.2, 0.3, 0.4))
    )


def cell_inputs() -> dict[tuple[str, str], PriorCellInput]:
    return {
        ("anchor", "original"): PriorCellInput(),
        ("candidate", "original"): PriorCellInput(),
        ("anchor", "approved_source"): PriorCellInput(
            valuation_request=valuation("anchor")
        ),
        ("candidate", "approved_source"): PriorCellInput(
            valuation_request=valuation("candidate"),
            reward_history=(PriorObservation("public_reward_0", 0.4, 0.5),),
            anchor_gain=0.25,
        ),
    }


def test_scheduler_bundle_persists_coverage_correction_and_calibrated_transfer(
    tmp_path: Path,
):
    coordinator = MechanismCoordinator(tmp_path / "mechanisms")
    receipt = coordinator.build_scheduler_priors(
        profile_id="profile_0",
        task_id="fixture_task",
        lattice=lattice(),
        cell_inputs=cell_inputs(),
        transfer_pairs=reliable_pairs(),
        public_context={"split_manifest_sha256": H, "metric_scope": "public_oof"},
    )

    assert not receipt.resumed
    assert set(receipt.expected_gains) == set(lattice().cells)
    assert receipt.expected_gains[("anchor", "original")] == 0.0
    candidate = receipt.metadata[("candidate", "approved_source")]
    assert candidate["transfer_allowed"] is True
    assert candidate["transfer_applied"] is True
    assert candidate["reward_observation_count"] == 1
    assert candidate["coverage_valuation_sha256"]
    assert receipt.expected_gains[("candidate", "approved_source")] > 0.5
    assert receipt.expected_costs == lattice().expected_costs
    persisted = json.loads(receipt.artifact_path.read_text(encoding="utf-8"))
    assert persisted["artifact_sha256"] == receipt.bundle.artifact_sha256
    assert persisted["outcome_scope"] == "public_validation"


def test_uncalibrated_or_unreliable_anchor_transfer_is_disabled(tmp_path: Path):
    inverse = tuple(
        AnchorDirectPair(f"pair_{index}", anchor, 1.0 - anchor)
        for index, anchor in enumerate((0.1, 0.2, 0.3, 0.4))
    )
    receipt = MechanismCoordinator(tmp_path).build_scheduler_priors(
        profile_id="profile_unreliable",
        task_id="fixture_task",
        lattice=lattice(),
        cell_inputs=cell_inputs(),
        transfer_pairs=inverse,
    )
    metadata = receipt.metadata[("candidate", "approved_source")]
    assert metadata["transfer_status"] == "unreliable"
    assert metadata["transfer_allowed"] is False
    assert metadata["transfer_applied"] is False
    record = next(
        item
        for item in receipt.bundle.cells
        if item.cell == ("candidate", "approved_source")
    )
    assert record.prior_basis.startswith("training_free_oof_source_coverage")
    assert record.transfer_gain is None


def test_nonexternal_state_records_explicit_training_free_valuation_abstention(
    tmp_path: Path,
):
    inputs = {
        (algorithm, data_state): (
            PriorCellInput()
            if data_state == "original"
            else PriorCellInput(
                abstention_reason="non_external_transform_not_coverage_valuable"
            )
        )
        for algorithm, data_state in lattice().cells
    }
    receipt = MechanismCoordinator(tmp_path).build_scheduler_priors(
        profile_id="profile_abstention",
        task_id="fixture_task",
        lattice=lattice(),
        cell_inputs=inputs,
    )
    record = next(
        row
        for row in receipt.bundle.cells
        if row.cell == ("candidate", "approved_source")
    )
    assert record.expected_gain == 0.0
    assert record.uncertainty == 1.0
    assert record.prior_basis == (
        "explicit_valuation_abstention:"
        "non_external_transform_not_coverage_valuable"
    )
    assert receipt.metadata[record.cell]["coverage_valuation_sha256"] is None


@pytest.mark.parametrize(
    "context",
    [
        {"oracle_scores": [0.9]},
        {"private_labels": [0, 1]},
        {"sarvam_api_key": "sk_abcdefghijklmnop"},
    ],
)
def test_scheduler_prior_boundary_rejects_oracle_private_and_credentials(
    tmp_path: Path, context
):
    with pytest.raises(PublicOnlyViolation):
        MechanismCoordinator(tmp_path).build_scheduler_priors(
            profile_id="profile_forbidden",
            task_id="fixture_task",
            lattice=lattice(),
            cell_inputs=cell_inputs(),
            transfer_pairs=reliable_pairs(),
            public_context=context,
        )
    assert not list(tmp_path.rglob("scheduler-priors.json"))


def test_scheduler_priors_replay_byte_exact_and_tamper_fails_closed(tmp_path: Path):
    coordinator = MechanismCoordinator(tmp_path)
    arguments = dict(
        profile_id="profile_replay",
        task_id="fixture_task",
        lattice=lattice(),
        cell_inputs=cell_inputs(),
        transfer_pairs=reliable_pairs(),
        public_context={"rules_sha256": H},
    )
    first = coordinator.build_scheduler_priors(**arguments)
    original = first.artifact_path.read_bytes()
    second = coordinator.build_scheduler_priors(**arguments)
    assert second.resumed
    assert second.bundle.artifact_sha256 == first.bundle.artifact_sha256
    assert second.artifact_path.read_bytes() == original

    second.artifact_path.write_bytes(original + b" ")
    with pytest.raises(MechanismResumeDrift, match="drifted"):
        coordinator.build_scheduler_priors(**arguments)


def checkpoint() -> CheckpointDescriptor:
    return CheckpointDescriptor(
        checkpoint_id="checkpoint_1",
        task_id="fixture_task",
        algorithm_id="candidate",
        data_state_id="original",
        model_family="linear",
        checkpoint_format="joblib-v1",
        checkpoint_sha256=H,
        code_sha256=H,
        config_sha256=H,
        feature_schema_sha256=H,
        output_schema_sha256=H,
        capabilities=("partial_fit",),
    )


def target() -> WarmStartTarget:
    source = checkpoint()
    return WarmStartTarget(
        task_id=source.task_id,
        algorithm_id=source.algorithm_id,
        data_state_id="approved_source",
        model_family=source.model_family,
        checkpoint_format=source.checkpoint_format,
        code_sha256=source.code_sha256,
        config_sha256=source.config_sha256,
        feature_schema_sha256=source.feature_schema_sha256,
        output_schema_sha256=source.output_schema_sha256,
        required_capability="partial_fit",
    )


def equivalence_trials() -> tuple[EquivalenceTrial, ...]:
    rows = []
    for task_index in range(2):
        for seed in range(3):
            score = 0.5 + seed * 0.01
            rows.append(
                EquivalenceTrial(
                    task_id=f"equivalence_task_{task_index}",
                    seed=seed,
                    scratch_normalized_score=score,
                    warm_normalized_score=score + 0.02,
                    scratch_compute_s=100.0,
                    warm_compute_s=70.0,
                    compatibility_sha256=H,
                )
            )
    return tuple(rows)


def test_checkpoint_requires_capability_and_equivalence_and_records_retrain(
    tmp_path: Path,
):
    coordinator = MechanismCoordinator(tmp_path)
    warm = coordinator.record_checkpoint_decision(
        decision_id="warm_edge",
        source=checkpoint(),
        target=target(),
        equivalence_trials=equivalence_trials(),
    )
    assert warm.record.action == "warm_start"
    assert warm.record.compatibility_allowed
    assert warm.record.equivalence_summary["supported"] is True

    incompatible = coordinator.record_checkpoint_decision(
        decision_id="incompatible_edge",
        source=checkpoint(),
        target=replace(target(), feature_schema_sha256="b" * 64),
        equivalence_trials=equivalence_trials(),
    )
    assert incompatible.record.action == "retrain_from_scratch"
    assert "feature_schema_mismatch" in incompatible.record.reason

    insufficient = coordinator.record_checkpoint_decision(
        decision_id="insufficient_edge",
        source=checkpoint(),
        target=target(),
        equivalence_trials=equivalence_trials()[:2],
    )
    assert insufficient.record.action == "retrain_from_scratch"
    assert insufficient.record.reason == "checkpoint_equivalence_not_demonstrated"

    unavailable = coordinator.record_checkpoint_decision(
        decision_id="unavailable_edge",
        source=None,
        target=target(),
        equivalence_trials=equivalence_trials(),
    )
    assert unavailable.record.action == "retrain_from_scratch"
    assert unavailable.record.reason == "source_checkpoint_unavailable"


def test_checkpoint_decision_replay_is_exact_and_public_only(tmp_path: Path):
    coordinator = MechanismCoordinator(tmp_path)
    arguments = dict(
        decision_id="replay_edge",
        source=checkpoint(),
        target=target(),
        equivalence_trials=equivalence_trials(),
        public_context={"oof_manifest_sha256": H},
    )
    first = coordinator.record_checkpoint_decision(**arguments)
    before = first.artifact_path.read_bytes()
    second = coordinator.record_checkpoint_decision(**arguments)
    assert second.resumed
    assert second.record.record_sha256 == first.record.record_sha256
    assert second.artifact_path.read_bytes() == before

    with pytest.raises(PublicOnlyViolation):
        coordinator.record_checkpoint_decision(
            **{
                **arguments,
                "decision_id": "oracle_edge",
                "public_context": {"hidden_outcome": 0.99},
            },
        )
    with pytest.raises(PublicOnlyViolation, match="public-validation"):
        coordinator.record_checkpoint_decision(
            **{**arguments, "decision_id": "scope_check"},
            outcome_scope="private_grade",
        )
