#!/usr/bin/env python3
"""Locked statistical analysis for the JSMB-8 benchmark.

The module deliberately has no score-discovery or experiment-selection API.
It accepts one complete, previously closed JSMB-8 result frame, verifies that
the frame is exactly the preregistered 8 tasks x 3 seeds x 5 arms, and performs
inference on the seven confirmatory tasks only.  Spooky Author Identification
is retained in the evidence record but is never an inferential unit.

There are exactly two co-primary directional tests:

* JOINT minus M normalized private-score performance; and
* JOINT minus SEQ efficiency, represented by the relative reduction in
  regret-adjusted compute ``(SEQ - JOINT) / SEQ``.

Each seed-paired delta is averaged within task before exact enumeration of all
``2**7`` sign assignments.  Holm correction is applied across only those two
tests.  The hierarchical bootstrap is deterministic and descriptive; it does
not replace the task-level randomization inference.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import itertools
import json
import math
import random
import re
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 1
ANALYSIS_VERSION = "jsmb-v1-locked-analysis-2"
SEEDS = (0, 1, 2)
ARMS = ("B0", "M", "D", "SEQ", "JOINT")
DEVELOPMENT_TASK = "spooky-author-identification"
CONFIRMATORY_TASKS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)
JSMB_TASKS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    DEVELOPMENT_TASK,
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)
TASK_METRICS: Mapping[str, tuple[str, str]] = {
    "aerial-cactus-identification": ("roc_auc", "maximize"),
    "denoising-dirty-documents": ("rmse", "minimize"),
    "jigsaw-toxic-comment-classification-challenge": (
        "mean_columnwise_roc_auc",
        "maximize",
    ),
    "leaf-classification": ("multiclass_log_loss", "minimize"),
    "nomad2018-predict-transparent-conductors": (
        "mean_columnwise_rmsle",
        "minimize",
    ),
    DEVELOPMENT_TASK: ("multiclass_log_loss", "minimize"),
    "text-normalization-challenge-english-language": (
        "token_accuracy",
        "maximize",
    ),
    "text-normalization-challenge-russian-language": (
        "token_accuracy",
        "maximize",
    ),
}
PRIMARY_PERFORMANCE = "JOINT_MINUS_M_PERFORMANCE"
PRIMARY_EFFICIENCY = "JOINT_MINUS_SEQ_EFFICIENCY"
CO_PRIMARY_COMPARISONS = (PRIMARY_PERFORMANCE, PRIMARY_EFFICIENCY)
ALPHA = 0.05
TIE_TOLERANCE = 1e-12
_SHA256 = re.compile(r"[0-9a-f]{64}")
_UTC_SECONDS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


class StatisticsError(RuntimeError):
    """The closed result frame violates the locked analysis contract."""


def canonical_json(value: Any) -> bytes:
    """Encode a value using the one byte representation used for commitments."""

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise StatisticsError("value is not canonical-JSON serializable") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _finite(value: Any, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool):
        raise StatisticsError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise StatisticsError(f"{name} must be a finite number") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        qualifier = "finite and nonnegative" if nonnegative else "finite"
        raise StatisticsError(f"{name} must be {qualifier}")
    return result


def _sha256(value: str, name: str) -> str:
    result = str(value)
    if not _SHA256.fullmatch(result):
        raise StatisticsError(f"{name} must be a lowercase SHA-256")
    return result


def _utc(value: str, name: str) -> dt.datetime:
    result = str(value)
    if not _UTC_SECONDS.fullmatch(result):
        raise StatisticsError(f"{name} must use canonical UTC-second format")
    try:
        parsed = dt.datetime.strptime(result, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise StatisticsError(f"{name} is not a valid timestamp") from exc
    return parsed.replace(tzinfo=dt.timezone.utc)


@dataclasses.dataclass(frozen=True)
class TaskReference:
    """A score-blind, frozen median/gold normalization reference."""

    task_id: str
    metric_name: str
    metric_direction: str
    median_score: float
    gold_score: float

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        metric_name: str,
        metric_direction: str,
        median_score: float,
        gold_score: float,
    ) -> "TaskReference":
        result = cls(
            task_id=str(task_id),
            metric_name=str(metric_name),
            metric_direction=str(metric_direction),
            median_score=_finite(median_score, "median_score"),
            gold_score=_finite(gold_score, "gold_score"),
        )
        result.validate()
        return result

    @property
    def direction(self) -> int:
        return 1 if self.metric_direction == "maximize" else -1

    @property
    def scale(self) -> float:
        return abs(self.gold_score - self.median_score)

    def validate(self) -> None:
        if self.task_id not in TASK_METRICS:
            raise StatisticsError(f"task replacement is forbidden: {self.task_id}")
        expected_metric, expected_direction = TASK_METRICS[self.task_id]
        if (self.metric_name, self.metric_direction) != (
            expected_metric,
            expected_direction,
        ):
            raise StatisticsError(
                f"metric identity changed for frozen task {self.task_id}"
            )
        median = _finite(self.median_score, "median_score")
        gold = _finite(self.gold_score, "gold_score")
        direction = 1 if self.metric_direction == "maximize" else -1
        if direction * (gold - median) <= 0.0:
            raise StatisticsError(
                f"gold threshold must outperform median for {self.task_id}"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "task_id": self.task_id,
            "metric_name": self.metric_name,
            "metric_direction": self.metric_direction,
            "median_score": self.median_score,
            "gold_score": self.gold_score,
        }


@dataclasses.dataclass(frozen=True)
class FrozenReferenceFrame:
    """Content-addressed references demonstrably frozen before all runs."""

    frozen_at: str
    protocol_sha256: str
    references: tuple[TaskReference, ...]
    frame_sha256: str

    @classmethod
    def create(
        cls,
        *,
        frozen_at: str,
        protocol_sha256: str,
        references: Iterable[TaskReference],
    ) -> "FrozenReferenceFrame":
        ordered = tuple(sorted(tuple(references), key=lambda item: item.task_id))
        payload = {
            "schema_version": SCHEMA_VERSION,
            "frozen_at": str(frozen_at),
            "protocol_sha256": str(protocol_sha256),
            "references": [item.to_dict() for item in ordered],
        }
        result = cls(
            frozen_at=str(frozen_at),
            protocol_sha256=str(protocol_sha256),
            references=ordered,
            frame_sha256=stable_hash(payload),
        )
        result.validate()
        return result

    def validate(self) -> None:
        _utc(self.frozen_at, "frozen_at")
        _sha256(self.protocol_sha256, "protocol_sha256")
        identifiers = [reference.task_id for reference in self.references]
        if len(set(identifiers)) != len(identifiers):
            raise StatisticsError("frozen references contain duplicate tasks")
        if set(identifiers) != set(JSMB_TASKS) or len(identifiers) != len(JSMB_TASKS):
            raise StatisticsError(
                "frozen references must contain the exact JSMB-8 task frame; "
                "after-the-fact task replacement is forbidden"
            )
        if tuple(identifiers) != tuple(sorted(identifiers)):
            raise StatisticsError("frozen references are not in canonical task order")
        for reference in self.references:
            reference.validate()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "frozen_at": self.frozen_at,
            "protocol_sha256": self.protocol_sha256,
            "references": [item.to_dict() for item in self.references],
        }
        if stable_hash(payload) != self.frame_sha256:
            raise StatisticsError("frozen reference frame hash is invalid")

    @property
    def by_task(self) -> Mapping[str, TaskReference]:
        self.validate()
        return {item.task_id: item for item in self.references}

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": SCHEMA_VERSION,
            "frozen_at": self.frozen_at,
            "protocol_sha256": self.protocol_sha256,
            "references": [item.to_dict() for item in self.references],
            "frame_sha256": self.frame_sha256,
        }


@dataclasses.dataclass(frozen=True)
class RunObservation:
    """One terminal Track-A attempt, including failed and censored attempts.

    Scores are deliberately nullable only for non-complete attempts.  Costs are
    never nullable: failures remain in the 120-attempt resource and validity
    denominators without assigning an invented performance value.
    """

    task_id: str
    seed: int
    arm: str
    public_score: float | None
    private_score: float | None
    regret_adjusted_compute: float
    closed_at: str
    source_artifact_sha256: str
    status: str
    failure_class: str | None
    observation_sha256: str

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        seed: int,
        arm: str,
        public_score: float | None,
        private_score: float | None,
        regret_adjusted_compute: float,
        closed_at: str,
        source_artifact_sha256: str | None = None,
        status: str = "complete",
        failure_class: str | None = None,
    ) -> "RunObservation":
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise StatisticsError("seed must be an integer")
        terminal_status = str(status)
        if terminal_status not in {"complete", "failed", "censored"}:
            raise StatisticsError("status must be complete, failed, or censored")
        if terminal_status == "complete":
            public_value: float | None = _finite(public_score, "public_score")
            private_value: float | None = _finite(private_score, "private_score")
            if failure_class is not None:
                raise StatisticsError("complete observations cannot carry a failure class")
            failure_value = None
        else:
            if public_score is not None or private_score is not None:
                raise StatisticsError("failed/censored observations cannot carry outcome scores")
            if not isinstance(failure_class, str) or not failure_class.strip():
                raise StatisticsError("failed/censored observations require a failure class")
            public_value = None
            private_value = None
            failure_value = failure_class.strip()
        base = {
            "schema_version": SCHEMA_VERSION,
            "task_id": str(task_id),
            "seed": seed,
            "arm": str(arm),
            "public_score": public_value,
            "private_score": private_value,
            "regret_adjusted_compute": _finite(
                regret_adjusted_compute,
                "regret_adjusted_compute",
                nonnegative=True,
            ),
            "closed_at": str(closed_at),
            "status": terminal_status,
            "failure_class": failure_value,
        }
        artifact = source_artifact_sha256 or stable_hash(
            {"kind": "closed_run_source", **base}
        )
        base["source_artifact_sha256"] = artifact
        result = cls(
            task_id=base["task_id"],
            seed=seed,
            arm=base["arm"],
            public_score=base["public_score"],
            private_score=base["private_score"],
            regret_adjusted_compute=base["regret_adjusted_compute"],
            closed_at=base["closed_at"],
            source_artifact_sha256=str(artifact),
            status=terminal_status,
            failure_class=failure_value,
            observation_sha256=stable_hash(base),
        )
        result.validate()
        return result

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.task_id, self.seed, self.arm)

    def validate(self) -> None:
        if self.task_id not in JSMB_TASKS:
            raise StatisticsError(f"task replacement is forbidden: {self.task_id}")
        if isinstance(self.seed, bool) or self.seed not in SEEDS:
            raise StatisticsError(f"seed is outside the frozen frame: {self.seed}")
        if self.arm not in ARMS:
            raise StatisticsError(f"arm is outside the frozen frame: {self.arm}")
        if self.status not in {"complete", "failed", "censored"}:
            raise StatisticsError("invalid terminal observation status")
        if self.status == "complete":
            _finite(self.public_score, "public_score")
            _finite(self.private_score, "private_score")
            if self.failure_class is not None:
                raise StatisticsError("complete observations cannot carry a failure class")
        else:
            if self.public_score is not None or self.private_score is not None:
                raise StatisticsError("failed/censored observations cannot carry outcome scores")
            if not isinstance(self.failure_class, str) or not self.failure_class.strip():
                raise StatisticsError("failed/censored observations require a failure class")
        _finite(
            self.regret_adjusted_compute,
            "regret_adjusted_compute",
            nonnegative=True,
        )
        _utc(self.closed_at, "closed_at")
        _sha256(self.source_artifact_sha256, "source_artifact_sha256")
        base = {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "seed": self.seed,
            "arm": self.arm,
            "public_score": self.public_score,
            "private_score": self.private_score,
            "regret_adjusted_compute": self.regret_adjusted_compute,
            "closed_at": self.closed_at,
            "source_artifact_sha256": self.source_artifact_sha256,
            "status": self.status,
            "failure_class": self.failure_class,
        }
        if stable_hash(base) != self.observation_sha256:
            raise StatisticsError("run observation hash is invalid")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "seed": self.seed,
            "arm": self.arm,
            "public_score": self.public_score,
            "private_score": self.private_score,
            "regret_adjusted_compute": self.regret_adjusted_compute,
            "closed_at": self.closed_at,
            "source_artifact_sha256": self.source_artifact_sha256,
            "status": self.status,
            "failure_class": self.failure_class,
            "observation_sha256": self.observation_sha256,
        }


@dataclasses.dataclass(frozen=True)
class AnalysisRecord:
    """Immutable canonical payload plus its SHA-256 commitment."""

    canonical_payload: bytes
    analysis_sha256: str

    @classmethod
    def create(cls, payload: Mapping[str, Any]) -> "AnalysisRecord":
        encoded = canonical_json(dict(payload))
        return cls(encoded, hashlib.sha256(encoded).hexdigest())

    def validate(self) -> None:
        if hashlib.sha256(self.canonical_payload).hexdigest() != self.analysis_sha256:
            raise StatisticsError("analysis record hash is invalid")
        try:
            payload = json.loads(self.canonical_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StatisticsError("analysis record payload is invalid") from exc
        if canonical_json(payload) != self.canonical_payload:
            raise StatisticsError("analysis record payload is not canonical")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        payload = json.loads(self.canonical_payload.decode("utf-8"))
        payload["analysis_sha256"] = self.analysis_sha256
        return payload


def normalized_gain(
    *, system_score: float, baseline_score: float, reference: TaskReference
) -> float:
    """Return the frozen median-to-gold normalized gain over B0."""

    reference.validate()
    system = _finite(system_score, "system_score")
    baseline = _finite(baseline_score, "baseline_score")
    return reference.direction * (system - baseline) / reference.scale


def exact_paired_sign_flip(task_deltas: Sequence[float]) -> dict[str, Any]:
    """Exact one-sided test of a positive mean over seven paired task deltas."""

    if len(task_deltas) != len(CONFIRMATORY_TASKS):
        raise StatisticsError("sign-flip inference requires exactly seven tasks")
    deltas = tuple(_finite(value, "task delta") for value in task_deltas)
    observed = sum(deltas) / len(deltas)
    exceedances = 0
    enumerations = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(deltas)):
        permuted = sum(sign * value for sign, value in zip(signs, deltas)) / len(
            deltas
        )
        enumerations += 1
        if permuted >= observed - TIE_TOLERANCE:
            exceedances += 1
    if enumerations != 2 ** len(CONFIRMATORY_TASKS):  # defensive invariant
        raise StatisticsError("sign-flip enumeration is incomplete")
    return {
        "alternative": "greater",
        "observed_mean_delta": observed,
        "enumerations": enumerations,
        "exceedances": exceedances,
        "exact_p_value": exceedances / enumerations,
    }


def holm_adjust(raw_p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjust the two and only two preregistered co-primary p-values."""

    if set(raw_p_values) != set(CO_PRIMARY_COMPARISONS) or len(raw_p_values) != 2:
        raise StatisticsError("Holm family must be exactly the two co-primary tests")
    ordered = sorted(
        ((comparison, _finite(value, "p-value")) for comparison, value in raw_p_values.items()),
        key=lambda item: (item[1], item[0]),
    )
    for _, value in ordered:
        if not 0.0 <= value <= 1.0:
            raise StatisticsError("p-value must be in [0, 1]")
    adjusted: dict[str, float] = {}
    running = 0.0
    family_size = len(ordered)
    for index, (comparison, value) in enumerate(ordered):
        candidate = min(1.0, (family_size - index) * value)
        running = max(running, candidate)
        adjusted[comparison] = running
    return adjusted


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        stop = start + 1
        while stop < len(indexed) and indexed[stop][1] == indexed[start][1]:
            stop += 1
        average = ((start + 1) + stop) / 2.0
        for original_index, _ in indexed[start:stop]:
            ranks[original_index] = average
        start = stop
    return ranks


def spearman_rank_correlation(
    first: Sequence[float], second: Sequence[float]
) -> float | None:
    """Tie-aware Spearman rho; ``None`` denotes a constant ranking."""

    if len(first) != len(second) or len(first) < 2:
        raise StatisticsError("rank correlation requires paired vectors of length >= 2")
    left = [_finite(value, "rank value") for value in first]
    right = [_finite(value, "rank value") for value in second]
    left_rank = _average_ranks(left)
    right_rank = _average_ranks(right)
    left_mean = sum(left_rank) / len(left_rank)
    right_mean = sum(right_rank) / len(right_rank)
    numerator = sum(
        (x - left_mean) * (y - right_mean)
        for x, y in zip(left_rank, right_rank)
    )
    left_scale = sum((x - left_mean) ** 2 for x in left_rank)
    right_scale = sum((y - right_mean) ** 2 for y in right_rank)
    if left_scale <= 0.0 or right_scale <= 0.0:
        return None
    return numerator / math.sqrt(left_scale * right_scale)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise StatisticsError("quantile requires at least one value")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _hierarchical_bootstrap(
    seed_deltas: Mapping[str, Sequence[float]],
    *,
    replicates: int,
    rng_seed: int,
) -> dict[str, Any]:
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise StatisticsError("bootstrap_replicates must be a positive integer")
    if isinstance(rng_seed, bool) or not isinstance(rng_seed, int):
        raise StatisticsError("bootstrap_seed must be an integer")
    if set(seed_deltas) != set(CONFIRMATORY_TASKS):
        raise StatisticsError("bootstrap task frame differs from confirmatory frame")
    for task_id, values in seed_deltas.items():
        if not values or len(values) > len(SEEDS):
            raise StatisticsError(
                f"bootstrap requires one to three available paired seeds for {task_id}"
            )
        for value in values:
            _finite(value, "bootstrap delta")

    generator = random.Random(rng_seed)
    task_ids = tuple(CONFIRMATORY_TASKS)
    distribution: list[float] = []
    for _ in range(replicates):
        sampled_task_means: list[float] = []
        for _ in task_ids:
            task_id = task_ids[generator.randrange(len(task_ids))]
            values = seed_deltas[task_id]
            sampled = [values[generator.randrange(len(values))] for _ in values]
            sampled_task_means.append(sum(sampled) / len(sampled))
        distribution.append(sum(sampled_task_means) / len(sampled_task_means))
    return {
        "descriptive_only": True,
        "method": "tasks_then_paired_run_seeds_with_replacement",
        "replicates": replicates,
        "rng": "python_random_mt19937",
        "rng_seed": rng_seed,
        "mean": sum(distribution) / len(distribution),
        "interval_95": [
            _quantile(distribution, 0.025),
            _quantile(distribution, 0.975),
        ],
        "distribution_sha256": stable_hash(distribution),
    }


def _win_tie_loss(task_deltas: Mapping[str, float]) -> dict[str, Any]:
    wins = sorted(task for task, value in task_deltas.items() if value > TIE_TOLERANCE)
    losses = sorted(task for task, value in task_deltas.items() if value < -TIE_TOLERANCE)
    ties = sorted(task for task, value in task_deltas.items() if abs(value) <= TIE_TOLERANCE)
    if len(wins) + len(ties) + len(losses) != len(CONFIRMATORY_TASKS):
        raise StatisticsError("win/tie/loss classification is incomplete")
    return {
        "win_count": len(wins),
        "tie_count": len(ties),
        "loss_count": len(losses),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "positive_favors": "JOINT",
        "tie_tolerance": TIE_TOLERANCE,
    }


def _unavailable_test(missing_tasks: Sequence[str]) -> dict[str, Any]:
    """Conservative preregistered outcome when a task has no valid pair."""

    return {
        "alternative": "greater",
        "observed_mean_delta": None,
        "enumerations": 0,
        "exceedances": None,
        "exact_p_value": 1.0,
        "evaluable": False,
        "missing_task_ids": list(missing_tasks),
        "reason": "at_least_one_valid_paired_seed_required_per_confirmatory_task",
    }


def _verdict(mean_delta: float | None, adjusted_p_value: float) -> str:
    if mean_delta is None:
        return "directional_hypothesis_not_evaluable_missing_pairs"
    if mean_delta <= TIE_TOLERANCE:
        return "directional_hypothesis_not_supported_nonpositive_effect"
    if adjusted_p_value < ALPHA:
        return "directional_hypothesis_supported"
    return "directional_hypothesis_not_supported_at_holm_alpha"


def _validate_complete_frame(
    observations: Iterable[RunObservation], frame: FrozenReferenceFrame
) -> tuple[RunObservation, ...]:
    frame.validate()
    frozen_at = _utc(frame.frozen_at, "frozen_at")
    records = tuple(observations)
    by_key: dict[tuple[str, int, str], RunObservation] = {}
    for observation in records:
        if not isinstance(observation, RunObservation):
            raise StatisticsError("all inputs must be RunObservation records")
        observation.validate()
        if observation.key in by_key:
            raise StatisticsError(f"duplicate task/seed/arm observation: {observation.key}")
        if _utc(observation.closed_at, "closed_at") <= frozen_at:
            raise StatisticsError("threshold frame was not frozen before every run")
        by_key[observation.key] = observation

    expected = {
        (task_id, seed, arm)
        for task_id in JSMB_TASKS
        for seed in SEEDS
        for arm in ARMS
    }
    found = set(by_key)
    if found != expected or len(records) != len(expected):
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        raise StatisticsError(
            "closed frame must be the exact preregistered 120 observations; "
            f"missing={missing[:3]} extra={extra[:3]}"
        )
    return tuple(by_key[key] for key in sorted(by_key))


def analyze_jsmb(
    observations: Iterable[RunObservation],
    *,
    reference_frame: FrozenReferenceFrame,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 20260713,
) -> AnalysisRecord:
    """Execute the complete locked analysis and return a hash-bound record."""

    records = _validate_complete_frame(observations, reference_frame)
    by_key = {record.key: record for record in records}
    references = reference_frame.by_task

    gains: dict[tuple[str, int, str], float] = {}
    normalized_gain_records: list[dict[str, Any]] = []
    for task_id in JSMB_TASKS:
        reference = references[task_id]
        for seed in SEEDS:
            baseline_record = by_key[(task_id, seed, "B0")]
            baseline = baseline_record.private_score
            for arm in ARMS:
                record = by_key[(task_id, seed, arm)]
                score = record.private_score
                gain: float | None = None
                if score is not None and baseline is not None:
                    gain = normalized_gain(
                        system_score=score,
                        baseline_score=baseline,
                        reference=reference,
                    )
                    gains[(task_id, seed, arm)] = gain
                normalized_gain_records.append(
                    {
                        "task_id": task_id,
                        "seed": seed,
                        "arm": arm,
                        "status": record.status,
                        "private_score": score,
                        "baseline_private_score": baseline,
                        "metric_direction": reference.metric_direction,
                        "median_to_gold_scale": reference.scale,
                        "normalized_gain": gain,
                        "available": gain is not None,
                    }
                )

    performance_seed_deltas: dict[str, list[float]] = defaultdict(list)
    efficiency_seed_deltas: dict[str, list[float]] = defaultdict(list)
    performance_seeds: dict[str, list[int]] = defaultdict(list)
    efficiency_seeds: dict[str, list[int]] = defaultdict(list)
    for task_id in CONFIRMATORY_TASKS:
        reference = references[task_id]
        for seed in SEEDS:
            joint_score = by_key[(task_id, seed, "JOINT")].private_score
            model_score = by_key[(task_id, seed, "M")].private_score
            if joint_score is not None and model_score is not None:
                performance_seed_deltas[task_id].append(
                    reference.direction * (joint_score - model_score) / reference.scale
                )
                performance_seeds[task_id].append(seed)
            sequential = by_key[(task_id, seed, "SEQ")].regret_adjusted_compute
            joint = by_key[(task_id, seed, "JOINT")].regret_adjusted_compute
            if sequential > 0.0:
                efficiency_seed_deltas[task_id].append((sequential - joint) / sequential)
                efficiency_seeds[task_id].append(seed)

    seed_deltas = {
        PRIMARY_PERFORMANCE: dict(performance_seed_deltas),
        PRIMARY_EFFICIENCY: dict(efficiency_seed_deltas),
    }
    paired_seeds = {
        PRIMARY_PERFORMANCE: dict(performance_seeds),
        PRIMARY_EFFICIENCY: dict(efficiency_seeds),
    }
    task_deltas: dict[str, dict[str, float]] = {}
    tests: dict[str, dict[str, Any]] = {}
    for comparison in CO_PRIMARY_COMPARISONS:
        per_task = {
            task_id: sum(seed_deltas[comparison].get(task_id, ()))
            / len(seed_deltas[comparison][task_id])
            for task_id in CONFIRMATORY_TASKS
            if seed_deltas[comparison].get(task_id)
        }
        task_deltas[comparison] = per_task
        missing_tasks = [task for task in CONFIRMATORY_TASKS if task not in per_task]
        if missing_tasks:
            tests[comparison] = _unavailable_test(missing_tasks)
        else:
            tests[comparison] = exact_paired_sign_flip(
                [per_task[task_id] for task_id in CONFIRMATORY_TASKS]
            )
            tests[comparison]["evaluable"] = True
            tests[comparison]["missing_task_ids"] = []

    adjusted = holm_adjust(
        {
            comparison: tests[comparison]["exact_p_value"]
            for comparison in CO_PRIMARY_COMPARISONS
        }
    )
    comparisons: list[dict[str, Any]] = []
    definitions = {
        PRIMARY_PERFORMANCE: (
            "mean_seed(normalized_gain_JOINT - normalized_gain_M) within task"
        ),
        PRIMARY_EFFICIENCY: (
            "mean_seed((regret_adjusted_compute_SEQ - "
            "regret_adjusted_compute_JOINT) / regret_adjusted_compute_SEQ) within task"
        ),
    }
    for comparison in CO_PRIMARY_COMPARISONS:
        per_task = task_deltas[comparison]
        test = tests[comparison]
        missing_tasks = [task for task in CONFIRMATORY_TASKS if task not in per_task]
        if missing_tasks:
            wins = sorted(task for task, value in per_task.items() if value > TIE_TOLERANCE)
            losses = sorted(task for task, value in per_task.items() if value < -TIE_TOLERANCE)
            ties = sorted(task for task, value in per_task.items() if abs(value) <= TIE_TOLERANCE)
            win_tie_loss = {
                "win_count": len(wins),
                "tie_count": len(ties),
                "loss_count": len(losses),
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "unevaluable_count": len(missing_tasks),
                "unevaluable_tasks": missing_tasks,
                "positive_favors": "JOINT",
                "tie_tolerance": TIE_TOLERANCE,
            }
            bootstrap: dict[str, Any] = {
                "descriptive_only": True,
                "status": "not_evaluable_missing_task_pairs",
                "missing_task_ids": missing_tasks,
                "replicates": 0,
            }
        else:
            win_tie_loss = _win_tie_loss(per_task)
            win_tie_loss["unevaluable_count"] = 0
            win_tie_loss["unevaluable_tasks"] = []
            bootstrap = _hierarchical_bootstrap(
                seed_deltas[comparison],
                replicates=bootstrap_replicates,
                rng_seed=bootstrap_seed,
            )
        comparisons.append(
            {
                "comparison_id": comparison,
                "effect_definition": definitions[comparison],
                "positive_favors": "JOINT",
                "raw_seed_deltas": [
                    {
                        "task_id": task_id,
                        "paired_seeds": list(paired_seeds[comparison].get(task_id, ())),
                        "seed_deltas": list(seed_deltas[comparison].get(task_id, ())),
                        "pair_count": len(seed_deltas[comparison].get(task_id, ())),
                        "missing_seeds": [
                            seed
                            for seed in SEEDS
                            if seed not in paired_seeds[comparison].get(task_id, ())
                        ],
                    }
                    for task_id in CONFIRMATORY_TASKS
                ],
                "raw_task_deltas": [
                    {
                        "task_id": task_id,
                        "mean_paired_delta": per_task.get(task_id),
                        "pair_count": len(seed_deltas[comparison].get(task_id, ())),
                    }
                    for task_id in CONFIRMATORY_TASKS
                ],
                "task_unit_mean_delta": test["observed_mean_delta"],
                "exact_sign_flip": test,
                "holm_adjusted_p_value": adjusted[comparison],
                "holm_family_size": 2,
                "alpha": ALPHA,
                "hypothesis_verdict": _verdict(
                    test["observed_mean_delta"], adjusted[comparison]
                ),
                "win_tie_loss": win_tie_loss,
                "hierarchical_bootstrap": bootstrap,
            }
        )

    correlations: list[dict[str, Any]] = []
    for task_id in JSMB_TASKS:
        task_records = [record for record in records if record.task_id == task_id]
        score_pairs = [
            (float(record.public_score), float(record.private_score))
            for record in task_records
            if record.public_score is not None and record.private_score is not None
        ]
        public = [pair[0] for pair in score_pairs]
        private = [pair[1] for pair in score_pairs]
        correlations.append(
            {
                "task_id": task_id,
                "n_runs": len(score_pairs),
                "attempted_runs": len(task_records),
                "spearman_rho": (
                    spearman_rank_correlation(public, private)
                    if len(score_pairs) >= 2
                    else None
                ),
                "confirmatory": task_id in CONFIRMATORY_TASKS,
            }
        )
    confirmatory_rhos = [
        record["spearman_rho"]
        for record in correlations
        if record["confirmatory"] and record["spearman_rho"] is not None
    ]

    status_counts = {
        status: sum(record.status == status for record in records)
        for status in ("complete", "failed", "censored")
    }
    arm_validity = [
        {
            "arm": arm,
            "attempted": sum(record.arm == arm for record in records),
            "valid_submissions": sum(
                record.arm == arm and record.status == "complete" for record in records
            ),
            "failed": sum(record.arm == arm and record.status == "failed" for record in records),
            "censored": sum(record.arm == arm and record.status == "censored" for record in records),
        }
        for arm in ARMS
    ]

    def paired_score_effect(system_arm: str, comparison_arm: str) -> dict[str, Any]:
        task_rows: list[dict[str, Any]] = []
        for task_id in CONFIRMATORY_TASKS:
            reference = references[task_id]
            values: list[float] = []
            paired: list[int] = []
            for seed in SEEDS:
                system = by_key[(task_id, seed, system_arm)].private_score
                comparison_score = by_key[(task_id, seed, comparison_arm)].private_score
                if system is None or comparison_score is None:
                    continue
                values.append(
                    reference.direction * (system - comparison_score) / reference.scale
                )
                paired.append(seed)
            task_rows.append(
                {
                    "task_id": task_id,
                    "paired_seeds": paired,
                    "pair_count": len(values),
                    "seed_deltas": values,
                    "mean_paired_delta": sum(values) / len(values) if values else None,
                }
            )
        available = [float(row["mean_paired_delta"]) for row in task_rows if row["mean_paired_delta"] is not None]
        return {
            "system_arm": system_arm,
            "comparison_arm": comparison_arm,
            "positive_favors": system_arm,
            "task_results": task_rows,
            "evaluable_task_count": len(available),
            "confirmatory_task_count": len(CONFIRMATORY_TASKS),
            "macro_mean_delta": (
                sum(available) / len(available)
                if len(available) == len(CONFIRMATORY_TASKS)
                else None
            ),
            "win_count": sum(value > TIE_TOLERANCE for value in available),
            "tie_count": sum(abs(value) <= TIE_TOLERANCE for value in available),
            "loss_count": sum(value < -TIE_TOLERANCE for value in available),
        }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "status": "complete_locked_analysis",
        "confirmatory_task_ids": list(CONFIRMATORY_TASKS),
        "development_overlap_task_id": DEVELOPMENT_TASK,
        "development_overlap_excluded_from_inference": True,
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "co_primary_comparisons": list(CO_PRIMARY_COMPARISONS),
        "reference_frame": reference_frame.to_dict(),
        "input_observation_count": len(records),
        "input_observation_sha256s": [
            record.observation_sha256 for record in records
        ],
        "input_commitment_sha256": stable_hash(
            [record.observation_sha256 for record in records]
        ),
        "failure_policy": {
            "attempted_denominator": len(records),
            "score_imputation": "none",
            "paired_inference_rule": (
                "use all available valid paired seeds; every confirmatory task must "
                "retain at least one pair or the comparison is not evaluable"
            ),
            "status_counts": status_counts,
            "valid_submission_rate": status_counts["complete"] / len(records),
            "by_arm": arm_validity,
        },
        "normalized_gains": normalized_gain_records,
        "comparisons": comparisons,
        "paired_score_effects": {
            "D_MINUS_B0": paired_score_effect("D", "B0"),
            "JOINT_MINUS_M": paired_score_effect("JOINT", "M"),
            "JOINT_MINUS_SEQ": paired_score_effect("JOINT", "SEQ"),
        },
        "public_private_rank_correlation": {
            "descriptive_only": True,
            "method": "tie_aware_spearman_across_5_arms_x_3_seeds_within_task",
            "tasks": correlations,
            "confirmatory_macro_mean_rho": (
                sum(confirmatory_rhos) / len(confirmatory_rhos)
                if confirmatory_rhos
                else None
            ),
            "confirmatory_defined_task_count": len(confirmatory_rhos),
        },
        "inference_note": (
            "Hypothesis verdicts are measurement-driven. A supported directional "
            "hypothesis is not a blanket claim of product superiority."
        ),
    }
    return AnalysisRecord.create(payload)


__all__ = [
    "ALPHA",
    "ANALYSIS_VERSION",
    "ARMS",
    "CO_PRIMARY_COMPARISONS",
    "CONFIRMATORY_TASKS",
    "DEVELOPMENT_TASK",
    "FrozenReferenceFrame",
    "JSMB_TASKS",
    "PRIMARY_EFFICIENCY",
    "PRIMARY_PERFORMANCE",
    "RunObservation",
    "SEEDS",
    "StatisticsError",
    "TaskReference",
    "AnalysisRecord",
    "analyze_jsmb",
    "exact_paired_sign_flip",
    "holm_adjust",
    "normalized_gain",
    "spearman_rank_correlation",
]
