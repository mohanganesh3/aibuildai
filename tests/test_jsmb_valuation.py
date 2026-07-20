from __future__ import annotations

import pytest

from src.jsmb_valuation import (
    AnchorDirectPair,
    PriorObservation,
    ValuationError,
    ValuationRequest,
    calibrate_anchor_transfer,
    correct_gain_prior,
    scheduler_prior_metadata,
    value_source_coverage,
)


def request(source, *, approved=True, overlap=True):
    return ValuationRequest(
        task_id="fixture",
        algorithm_id="alg_fixture",
        source_id="source_fixture",
        oof_losses=(0.05, 0.05, 0.8, 1.0),
        public_descriptors=((0.0, 0.0), (0.1, 0.0), (5.0, 5.0), (5.2, 5.0)),
        source_descriptors=tuple(source),
        estimated_cost_s=10.0,
        source_license="CC-BY-4.0",
        approved=approved,
        overlap_audit_passed=overlap,
    )


def test_training_free_valuation_is_deterministic_and_targets_error_region():
    targeted = value_source_coverage(request(((5.0, 5.0), (5.3, 4.9))))
    unrelated = value_source_coverage(request(((-5.0, -5.0), (-4.8, -5.1))))
    assert targeted.valuation_sha256 == value_source_coverage(
        request(((5.0, 5.0), (5.3, 4.9)))
    ).valuation_sha256
    assert targeted.targeted_coverage > unrelated.targeted_coverage
    assert targeted.prior_gain > unrelated.prior_gain
    assert scheduler_prior_metadata(targeted)["prior_sha256"] == targeted.valuation_sha256


@pytest.mark.parametrize("approved,overlap", [(False, True), (True, False)])
def test_valuation_fails_closed_before_source_gates(approved, overlap):
    with pytest.raises(ValuationError, match="approved"):
        value_source_coverage(
            request(((5.0, 5.0),), approved=approved, overlap=overlap)
        )


def test_anchor_transfer_requires_and_retains_calibration():
    short = calibrate_anchor_transfer(
        [AnchorDirectPair("p0", 0.1, 0.2), AnchorDirectPair("p1", 0.2, 0.4)]
    )
    assert short.status == "uncalibrated" and not short.transfer_allowed
    with pytest.raises(ValuationError, match="not calibrated"):
        short.correct(0.3)

    reliable = calibrate_anchor_transfer(
        [
            AnchorDirectPair("p0", 0.1, 0.2),
            AnchorDirectPair("p1", 0.2, 0.4),
            AnchorDirectPair("p2", 0.3, 0.6),
            AnchorDirectPair("p3", 0.4, 0.8),
        ]
    )
    assert reliable.status == "reliable" and reliable.transfer_allowed
    assert reliable.correct(0.5) == pytest.approx(1.0)

    inverse = calibrate_anchor_transfer(
        [
            AnchorDirectPair("p0", 0.1, 0.8),
            AnchorDirectPair("p1", 0.2, 0.6),
            AnchorDirectPair("p2", 0.3, 0.4),
        ]
    )
    assert inverse.status == "unreliable" and not inverse.transfer_allowed


def test_observed_rewards_correct_but_shrink_the_prior():
    corrected = correct_gain_prior(
        0.2,
        [
            PriorObservation("o0", 0.1, 0.3),
            PriorObservation("o1", 0.2, 0.4),
        ],
    )
    assert 0.2 < corrected.corrected_gain < 0.4
    assert corrected.observation_count == 2
    assert len(corrected.correction_sha256) == 64
