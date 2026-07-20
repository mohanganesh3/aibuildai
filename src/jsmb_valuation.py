#!/usr/bin/env python3
"""Training-free public-error/source-coverage priors for JSMB U3.

This module never trains a model and never accepts paths or private outcomes.
It uses frozen public OOF losses plus deterministic numeric descriptors to
estimate whether an approved source covers regions where the current model is
weak.  The estimate is a scheduler prior, not an empirical score claim.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


SCHEMA_VERSION = 1


class ValuationError(RuntimeError):
    pass


def canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValuationError("valuation evidence is not canonical finite JSON") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _bounded_id(value: str, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 240:
        raise ValuationError(f"{name} must be bounded nonempty text")
    if any(ord(character) < 32 for character in value):
        raise ValuationError(f"{name} contains control characters")
    return value


def _finite(value: float, name: str, *, positive: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        raise ValuationError(f"{name} must be finite" + (" and positive" if positive else ""))
    return result


def _matrix(value: Sequence[Sequence[float]], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not 1 <= array.shape[1] <= 512 or array.shape[0] < 1:
        raise ValuationError(f"{name} must be a nonempty two-dimensional descriptor matrix")
    if array.shape[0] > 1_000_000 or not np.isfinite(array).all():
        raise ValuationError(f"{name} is too large or nonfinite")
    return array


@dataclasses.dataclass(frozen=True)
class ValuationRequest:
    task_id: str
    algorithm_id: str
    source_id: str
    oof_losses: tuple[float, ...]
    public_descriptors: tuple[tuple[float, ...], ...]
    source_descriptors: tuple[tuple[float, ...], ...]
    estimated_cost_s: float
    source_license: str
    approved: bool
    overlap_audit_passed: bool
    high_error_quantile: float = 0.8

    def validate(self) -> None:
        _bounded_id(self.task_id, "task_id")
        _bounded_id(self.algorithm_id, "algorithm_id")
        _bounded_id(self.source_id, "source_id")
        _bounded_id(self.source_license, "source_license")
        _finite(self.estimated_cost_s, "estimated_cost_s", positive=True)
        if self.approved is not True or self.overlap_audit_passed is not True:
            raise ValuationError("only approved, overlap-audited sources may receive a gain prior")
        quantile = _finite(self.high_error_quantile, "high_error_quantile")
        if not 0.5 <= quantile < 1.0:
            raise ValuationError("high_error_quantile must lie in [0.5, 1.0)")
        losses = np.asarray(self.oof_losses, dtype=np.float64)
        public = _matrix(self.public_descriptors, "public_descriptors")
        source = _matrix(self.source_descriptors, "source_descriptors")
        if losses.ndim != 1 or len(losses) != len(public) or len(losses) < 2:
            raise ValuationError("OOF losses must align one-to-one with public descriptors")
        if not np.isfinite(losses).all() or (losses < 0.0).any():
            raise ValuationError("OOF losses must be finite and nonnegative")
        if public.shape[1] != source.shape[1]:
            raise ValuationError("public/source descriptor dimensions differ")

    def to_hash_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "algorithm_id": self.algorithm_id,
            "source_id": self.source_id,
            "oof_losses": [float(value) for value in self.oof_losses],
            "public_descriptors": [list(map(float, row)) for row in self.public_descriptors],
            "source_descriptors": [list(map(float, row)) for row in self.source_descriptors],
            "estimated_cost_s": float(self.estimated_cost_s),
            "source_license": self.source_license,
            "approved": self.approved,
            "overlap_audit_passed": self.overlap_audit_passed,
            "high_error_quantile": float(self.high_error_quantile),
        }


@dataclasses.dataclass(frozen=True)
class CoverageValuation:
    request_sha256: str
    source_id: str
    high_error_rows: int
    source_rows: int
    error_mass_fraction: float
    targeted_coverage: float
    overall_coverage: float
    targeting_lift: float
    prior_gain: float
    prior_uncertainty: float
    expected_cost_s: float
    gain_per_cost: float
    valuation_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _scaled_unit_vectors(public: np.ndarray, source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    median = np.median(public, axis=0)
    q25 = np.quantile(public, 0.25, axis=0)
    q75 = np.quantile(public, 0.75, axis=0)
    scale = q75 - q25
    scale[scale < 1e-12] = 1.0
    public_scaled = (public - median) / scale
    source_scaled = (source - median) / scale

    def unit(value: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(value, axis=1, keepdims=True)
        norm[norm < 1e-12] = 1.0
        return value / norm

    return unit(public_scaled), unit(source_scaled)


def value_source_coverage(request: ValuationRequest) -> CoverageValuation:
    request.validate()
    request_sha = stable_hash(request.to_hash_payload())
    losses = np.asarray(request.oof_losses, dtype=np.float64)
    public = _matrix(request.public_descriptors, "public_descriptors")
    source = _matrix(request.source_descriptors, "source_descriptors")
    public_unit, source_unit = _scaled_unit_vectors(public, source)
    similarities = np.clip((public_unit @ source_unit.T + 1.0) / 2.0, 0.0, 1.0)
    nearest = similarities.max(axis=1)
    threshold = float(np.quantile(losses, request.high_error_quantile))
    high_mask = losses >= threshold
    if not high_mask.any():
        high_mask[int(np.argmax(losses))] = True
    total_error = float(losses.sum())
    error_mass = float(losses[high_mask].sum() / total_error) if total_error > 0.0 else 0.0
    high_losses = losses[high_mask]
    weights = (
        high_losses / float(high_losses.sum())
        if float(high_losses.sum()) > 0.0
        else np.full(len(high_losses), 1.0 / len(high_losses))
    )
    targeted = float(np.sum(nearest[high_mask] * weights))
    overall = float(np.mean(nearest))
    lift = max(0.0, targeted - overall)
    mean_loss = float(np.mean(losses))
    reduction_fraction = float(np.clip(error_mass * (0.5 * targeted + 0.5 * lift), 0.0, 1.0))
    prior_gain = mean_loss * reduction_fraction
    sampling = math.sqrt(1.0 / len(source) + 1.0 / int(high_mask.sum()))
    uncertainty = max(1e-12, mean_loss * sampling + prior_gain * (1.0 - targeted))
    gain_per_cost = prior_gain / float(request.estimated_cost_s)
    unsigned = {
        "schema_version": SCHEMA_VERSION,
        "request_sha256": request_sha,
        "source_id": request.source_id,
        "high_error_rows": int(high_mask.sum()),
        "source_rows": int(len(source)),
        "error_mass_fraction": error_mass,
        "targeted_coverage": targeted,
        "overall_coverage": overall,
        "targeting_lift": lift,
        "prior_gain": prior_gain,
        "prior_uncertainty": uncertainty,
        "expected_cost_s": float(request.estimated_cost_s),
        "gain_per_cost": gain_per_cost,
    }
    return CoverageValuation(**{key: value for key, value in unsigned.items() if key != "schema_version"}, valuation_sha256=stable_hash(unsigned))


@dataclasses.dataclass(frozen=True)
class AnchorDirectPair:
    pair_id: str
    anchor_gain: float
    direct_gain: float

    def validate(self) -> None:
        _bounded_id(self.pair_id, "pair_id")
        _finite(self.anchor_gain, "anchor_gain")
        _finite(self.direct_gain, "direct_gain")


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


@dataclasses.dataclass(frozen=True)
class TransferCalibration:
    pair_count: int
    status: str
    transfer_allowed: bool
    slope: float
    intercept: float
    spearman: float | None
    normalized_rmse: float | None
    calibration_sha256: str

    def correct(self, anchor_gain: float) -> float:
        if not self.transfer_allowed:
            raise ValuationError("cheap-anchor transfer is not calibrated")
        return self.intercept + self.slope * _finite(anchor_gain, "anchor_gain")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def calibrate_anchor_transfer(
    pairs: Sequence[AnchorDirectPair],
    *,
    min_pairs: int = 3,
    min_spearman: float = 0.5,
    max_normalized_rmse: float = 0.75,
) -> TransferCalibration:
    if min_pairs < 3:
        raise ValuationError("min_pairs must be at least three")
    if not -1.0 <= min_spearman <= 1.0 or max_normalized_rmse <= 0.0:
        raise ValuationError("transfer calibration thresholds are invalid")
    identifiers: set[str] = set()
    for pair in pairs:
        pair.validate()
        if pair.pair_id in identifiers:
            raise ValuationError("transfer calibration pair IDs are duplicated")
        identifiers.add(pair.pair_id)
    if len(pairs) < min_pairs:
        unsigned = {
            "schema_version": SCHEMA_VERSION,
            "pair_count": len(pairs),
            "status": "uncalibrated",
            "transfer_allowed": False,
            "slope": 1.0,
            "intercept": 0.0,
            "spearman": None,
            "normalized_rmse": None,
            "thresholds": {
                "min_pairs": min_pairs,
                "min_spearman": min_spearman,
                "max_normalized_rmse": max_normalized_rmse,
            },
        }
        return TransferCalibration(
            **{key: value for key, value in unsigned.items() if key not in {"schema_version", "thresholds"}},
            calibration_sha256=stable_hash(unsigned),
        )

    anchor = np.asarray([pair.anchor_gain for pair in pairs], dtype=np.float64)
    direct = np.asarray([pair.direct_gain for pair in pairs], dtype=np.float64)
    variance = float(np.sum((anchor - anchor.mean()) ** 2))
    slope = float(np.sum((anchor - anchor.mean()) * (direct - direct.mean())) / variance) if variance > 1e-18 else 0.0
    intercept = float(direct.mean() - slope * anchor.mean())
    predicted = intercept + slope * anchor
    scale = max(float(np.ptp(direct)), float(np.mean(np.abs(direct))), 1e-12)
    nrmse = float(np.sqrt(np.mean((predicted - direct) ** 2)) / scale)
    anchor_rank = _average_ranks(anchor)
    direct_rank = _average_ranks(direct)
    rank_denominator = float(np.linalg.norm(anchor_rank - anchor_rank.mean()) * np.linalg.norm(direct_rank - direct_rank.mean()))
    spearman = (
        float(np.dot(anchor_rank - anchor_rank.mean(), direct_rank - direct_rank.mean()) / rank_denominator)
        if rank_denominator > 1e-18
        else 0.0
    )
    allowed = slope > 0.0 and spearman >= min_spearman and nrmse <= max_normalized_rmse
    unsigned = {
        "schema_version": SCHEMA_VERSION,
        "pair_count": len(pairs),
        "status": "reliable" if allowed else "unreliable",
        "transfer_allowed": allowed,
        "slope": slope,
        "intercept": intercept,
        "spearman": spearman,
        "normalized_rmse": nrmse,
        "pair_sha256": stable_hash(
            [dataclasses.asdict(pair) for pair in sorted(pairs, key=lambda item: item.pair_id)]
        ),
        "thresholds": {
            "min_pairs": min_pairs,
            "min_spearman": min_spearman,
            "max_normalized_rmse": max_normalized_rmse,
        },
    }
    return TransferCalibration(
        **{
            key: value
            for key, value in unsigned.items()
            if key not in {"schema_version", "pair_sha256", "thresholds"}
        },
        calibration_sha256=stable_hash(unsigned),
    )


@dataclasses.dataclass(frozen=True)
class PriorObservation:
    observation_id: str
    prior_gain: float
    observed_gain: float

    def validate(self) -> None:
        _bounded_id(self.observation_id, "observation_id")
        _finite(self.prior_gain, "prior_gain")
        _finite(self.observed_gain, "observed_gain")


@dataclasses.dataclass(frozen=True)
class CorrectedPrior:
    original_gain: float
    corrected_gain: float
    residual_mean: float
    residual_rmse: float
    observation_count: int
    correction_sha256: str


def correct_gain_prior(prior_gain: float, observations: Sequence[PriorObservation]) -> CorrectedPrior:
    original = _finite(prior_gain, "prior_gain")
    seen: set[str] = set()
    residuals: list[float] = []
    for observation in observations:
        observation.validate()
        if observation.observation_id in seen:
            raise ValuationError("prior-observation IDs are duplicated")
        seen.add(observation.observation_id)
        residuals.append(observation.observed_gain - observation.prior_gain)
    if residuals:
        mean = float(np.mean(residuals))
        rmse = float(np.sqrt(np.mean(np.square(residuals))))
        shrinkage = len(residuals) / (len(residuals) + 2.0)
    else:
        mean = rmse = shrinkage = 0.0
    corrected = original + shrinkage * mean
    unsigned = {
        "schema_version": SCHEMA_VERSION,
        "original_gain": original,
        "corrected_gain": corrected,
        "residual_mean": mean,
        "residual_rmse": rmse,
        "observation_count": len(residuals),
        "observations_sha256": stable_hash(
            [dataclasses.asdict(item) for item in sorted(observations, key=lambda item: item.observation_id)]
        ),
    }
    return CorrectedPrior(
        **{key: value for key, value in unsigned.items() if key not in {"schema_version", "observations_sha256"}},
        correction_sha256=stable_hash(unsigned),
    )


def scheduler_prior_metadata(
    valuation: CoverageValuation,
    *,
    corrected: CorrectedPrior | None = None,
    transfer: TransferCalibration | None = None,
) -> Mapping[str, Any]:
    gain = valuation.prior_gain if corrected is None else corrected.corrected_gain
    return {
        "approved": True,
        "prior_kind": "training_free_oof_source_coverage",
        "expected_gain": float(gain),
        "expected_cost_s": float(valuation.expected_cost_s),
        "uncertainty": float(valuation.prior_uncertainty),
        "prior_sha256": valuation.valuation_sha256,
        "correction_sha256": None if corrected is None else corrected.correction_sha256,
        "transfer_status": None if transfer is None else transfer.status,
        "transfer_allowed": None if transfer is None else transfer.transfer_allowed,
    }
