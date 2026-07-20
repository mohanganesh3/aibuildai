#!/usr/bin/env python3
"""Capability gates and paired equivalence evidence for checkpoint inheritance."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any


SCHEMA_VERSION = 1
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CheckpointError(RuntimeError):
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
        raise CheckpointError("checkpoint evidence is not canonical finite JSON") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 240:
        raise CheckpointError(f"{name} must be bounded nonempty text")
    return value


def _sha(value: str, name: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise CheckpointError(f"{name} must be a lowercase SHA-256")
    return value


def _finite(value: float, name: str, *, positive: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        raise CheckpointError(f"{name} must be finite" + (" and positive" if positive else ""))
    return result


@dataclasses.dataclass(frozen=True)
class CheckpointDescriptor:
    checkpoint_id: str
    task_id: str
    algorithm_id: str
    data_state_id: str
    model_family: str
    checkpoint_format: str
    checkpoint_sha256: str
    code_sha256: str
    config_sha256: str
    feature_schema_sha256: str
    output_schema_sha256: str
    capabilities: tuple[str, ...]

    def validate(self) -> None:
        for name in (
            "checkpoint_id",
            "task_id",
            "algorithm_id",
            "data_state_id",
            "model_family",
            "checkpoint_format",
        ):
            _identifier(getattr(self, name), name)
        for name in (
            "checkpoint_sha256",
            "code_sha256",
            "config_sha256",
            "feature_schema_sha256",
            "output_schema_sha256",
        ):
            _sha(getattr(self, name), name)
        if tuple(sorted(set(self.capabilities))) != self.capabilities:
            raise CheckpointError("checkpoint capabilities must be sorted and unique")
        for capability in self.capabilities:
            _identifier(capability, "capability")


@dataclasses.dataclass(frozen=True)
class WarmStartTarget:
    task_id: str
    algorithm_id: str
    data_state_id: str
    model_family: str
    checkpoint_format: str
    code_sha256: str
    config_sha256: str
    feature_schema_sha256: str
    output_schema_sha256: str
    required_capability: str

    def validate(self) -> None:
        for name in (
            "task_id",
            "algorithm_id",
            "data_state_id",
            "model_family",
            "checkpoint_format",
            "required_capability",
        ):
            _identifier(getattr(self, name), name)
        for name in (
            "code_sha256",
            "config_sha256",
            "feature_schema_sha256",
            "output_schema_sha256",
        ):
            _sha(getattr(self, name), name)


@dataclasses.dataclass(frozen=True)
class CompatibilityDecision:
    allowed: bool
    action: str
    reason: str
    source_checkpoint_id: str
    target_algorithm_id: str
    decision_sha256: str


def assess_checkpoint_compatibility(
    source: CheckpointDescriptor, target: WarmStartTarget
) -> CompatibilityDecision:
    source.validate()
    target.validate()
    failures: list[str] = []
    comparisons = (
        (source.task_id, target.task_id, "task"),
        (source.algorithm_id, target.algorithm_id, "algorithm"),
        (source.model_family, target.model_family, "model_family"),
        (source.checkpoint_format, target.checkpoint_format, "checkpoint_format"),
        (source.code_sha256, target.code_sha256, "code"),
        (source.config_sha256, target.config_sha256, "config"),
        (source.feature_schema_sha256, target.feature_schema_sha256, "feature_schema"),
        (source.output_schema_sha256, target.output_schema_sha256, "output_schema"),
    )
    for left, right, label in comparisons:
        if left != right:
            failures.append(f"{label}_mismatch")
    if target.required_capability not in source.capabilities:
        failures.append("capability_missing")
    allowed = not failures
    reason = "compatible_exact_contract" if allowed else "+".join(failures)
    unsigned = {
        "schema_version": SCHEMA_VERSION,
        "allowed": allowed,
        "action": "warm_start" if allowed else "retrain_from_scratch",
        "reason": reason,
        "source_checkpoint_id": source.checkpoint_id,
        "target_algorithm_id": target.algorithm_id,
        "source_sha256": stable_hash(dataclasses.asdict(source)),
        "target_sha256": stable_hash(dataclasses.asdict(target)),
    }
    return CompatibilityDecision(
        **{key: value for key, value in unsigned.items() if key not in {"schema_version", "source_sha256", "target_sha256"}},
        decision_sha256=stable_hash(unsigned),
    )


@dataclasses.dataclass(frozen=True)
class EquivalenceTrial:
    task_id: str
    seed: int
    scratch_normalized_score: float
    warm_normalized_score: float
    scratch_compute_s: float
    warm_compute_s: float
    compatibility_sha256: str

    def validate(self) -> None:
        _identifier(self.task_id, "task_id")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise CheckpointError("seed must be a nonnegative integer")
        _finite(self.scratch_normalized_score, "scratch_normalized_score")
        _finite(self.warm_normalized_score, "warm_normalized_score")
        _finite(self.scratch_compute_s, "scratch_compute_s", positive=True)
        _finite(self.warm_compute_s, "warm_compute_s", positive=True)
        _sha(self.compatibility_sha256, "compatibility_sha256")

    @property
    def absolute_delta(self) -> float:
        return abs(float(self.warm_normalized_score) - float(self.scratch_normalized_score))

    @property
    def compute_saving(self) -> float:
        return 1.0 - float(self.warm_compute_s) / float(self.scratch_compute_s)


@dataclasses.dataclass(frozen=True)
class TaskEquivalence:
    task_id: str
    trial_count: int
    max_absolute_delta: float
    median_compute_saving: float
    equivalent: bool
    saves_compute: bool


@dataclasses.dataclass(frozen=True)
class EquivalenceSummary:
    supported: bool
    conclusion: str
    task_results: tuple[TaskEquivalence, ...]
    equivalence_margin: float
    minimum_compute_saving: float
    summary_sha256: str


def evaluate_checkpoint_equivalence(
    trials: Sequence[EquivalenceTrial],
    *,
    equivalence_margin: float = 0.10,
    minimum_compute_saving: float = 0.20,
    minimum_tasks: int = 2,
    minimum_trials_per_task: int = 3,
) -> EquivalenceSummary:
    margin = _finite(equivalence_margin, "equivalence_margin", positive=True)
    saving_gate = _finite(minimum_compute_saving, "minimum_compute_saving")
    if not 0.0 < saving_gate < 1.0 or minimum_tasks < 2 or minimum_trials_per_task < 1:
        raise CheckpointError("checkpoint equivalence gates are invalid")
    by_task: dict[str, list[EquivalenceTrial]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for trial in trials:
        trial.validate()
        key = (trial.task_id, trial.seed)
        if key in seen:
            raise CheckpointError("equivalence task/seed pairs are duplicated")
        seen.add(key)
        by_task[trial.task_id].append(trial)
    results: list[TaskEquivalence] = []
    for task_id in sorted(by_task):
        task_trials = by_task[task_id]
        deltas = sorted(trial.absolute_delta for trial in task_trials)
        savings = sorted(trial.compute_saving for trial in task_trials)
        median = savings[len(savings) // 2] if len(savings) % 2 else 0.5 * (savings[len(savings) // 2 - 1] + savings[len(savings) // 2])
        enough = len(task_trials) >= minimum_trials_per_task
        results.append(
            TaskEquivalence(
                task_id=task_id,
                trial_count=len(task_trials),
                max_absolute_delta=max(deltas),
                median_compute_saving=median,
                equivalent=enough and max(deltas) <= margin,
                saves_compute=enough and median >= saving_gate,
            )
        )
    passing = [result for result in results if result.equivalent and result.saves_compute]
    supported = len(passing) >= minimum_tasks
    conclusion = (
        "checkpoint_inheritance_supported"
        if supported
        else "checkpoint_inheritance_unsupported_retrain_from_scratch"
    )
    unsigned = {
        "schema_version": SCHEMA_VERSION,
        "supported": supported,
        "conclusion": conclusion,
        "task_results": [dataclasses.asdict(result) for result in results],
        "equivalence_margin": margin,
        "minimum_compute_saving": saving_gate,
        "minimum_tasks": minimum_tasks,
        "minimum_trials_per_task": minimum_trials_per_task,
    }
    return EquivalenceSummary(
        supported=supported,
        conclusion=conclusion,
        task_results=tuple(results),
        equivalence_margin=margin,
        minimum_compute_saving=saving_gate,
        summary_sha256=stable_hash(unsigned),
    )
