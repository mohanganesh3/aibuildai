#!/usr/bin/env python3
"""No-oracle online scheduler for the typed algorithm x data-state lattice.

The policy receives only immutable state IDs, completed observations, frozen
gain/cost estimates, and its own prior decisions.  A measured outcome mapping
is owned by the replay environment and is consulted only after an action has
been selected.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

try:
    from .unified_state import (
        GENESIS_HASH,
        SCHEMA_VERSION,
        StateError,
        canonical_json,
        reject_sensitive_metadata,
        stable_hash,
    )
except ImportError:
    from unified_state import (
        GENESIS_HASH,
        SCHEMA_VERSION,
        StateError,
        canonical_json,
        reject_sensitive_metadata,
        stable_hash,
    )


Cell = tuple[str, str]
SYSTEMS = ("C0", "A", "D", "SEQ", "ALT", "U", "X")
EDGE_TYPES = {"model", "data", "interaction"}
PHASES = {"cross", "search"}
OBSERVATION_STATES = {"complete", "failed", "censored"}
TIE_TOLERANCE = 1e-12


class SchedulerError(RuntimeError):
    pass


def _require_text(value: str | None, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value or len(value) > 300:
        raise SchedulerError(f"{name} must be a nonempty bounded string")


def _finite(value: float, name: str, *, nonnegative: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        qualifier = "finite and nonnegative" if nonnegative else "finite"
        raise SchedulerError(f"{name} must be {qualifier}")
    return result


def _cell_list(cell: Cell | None) -> list[str] | None:
    return None if cell is None else [cell[0], cell[1]]


@dataclasses.dataclass(frozen=True)
class SchedulerAction:
    schema_version: int
    action_id: str
    edge_id: str | None
    edge_type: str
    phase: str
    source_cell: Cell | None
    target_cell: Cell
    expected_gain: float
    expected_cost_s: float
    prior_sha256: str | None
    rationale: str
    metadata: dict[str, Any]

    @classmethod
    def create(
        cls,
        *,
        edge_type: str,
        phase: str,
        target_cell: Cell,
        expected_gain: float,
        expected_cost_s: float,
        rationale: str,
        source_cell: Cell | None = None,
        edge_id: str | None = None,
        prior_sha256: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "SchedulerAction":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "edge_id": edge_id,
            "edge_type": edge_type,
            "phase": phase,
            "source_cell": _cell_list(source_cell),
            "target_cell": _cell_list(target_cell),
            "expected_gain": float(expected_gain),
            "expected_cost_s": float(expected_cost_s),
            "prior_sha256": prior_sha256,
            "rationale": rationale,
            "metadata": dict(metadata or {}),
        }
        reject_sensitive_metadata(payload["metadata"])
        action_id = f"action_{stable_hash(payload)}"
        return cls(
            action_id=action_id,
            source_cell=source_cell,
            target_cell=target_cell,
            **{key: value for key, value in payload.items() if key not in {"source_cell", "target_cell"}},
        )

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise SchedulerError("unsupported scheduler-action schema")
        _require_text(self.action_id, "action_id")
        _require_text(self.edge_id, "edge_id", optional=True)
        if self.edge_type not in EDGE_TYPES or self.phase not in PHASES:
            raise SchedulerError("scheduler action has invalid edge type or phase")
        for item, name in ((self.target_cell[0], "target algorithm"), (self.target_cell[1], "target data")):
            _require_text(item, name)
        if self.source_cell is not None:
            _require_text(self.source_cell[0], "source algorithm")
            _require_text(self.source_cell[1], "source data")
        _finite(self.expected_gain, "expected gain")
        if _finite(self.expected_cost_s, "expected cost", nonnegative=True) <= 0.0:
            raise SchedulerError("expected action cost must be positive")
        _require_text(self.rationale, "rationale")
        reject_sensitive_metadata(self.metadata)
        if self.edge_type in {"model", "data"} and self.source_cell is None:
            raise SchedulerError(f"{self.edge_type} action requires a source cell")
        if self.edge_type == "model" and self.source_cell is not None:
            if self.source_cell[0] == self.target_cell[0]:
                raise SchedulerError("model action must change the algorithm state")
            if self.source_cell[1] != self.target_cell[1]:
                raise SchedulerError("model action may not change the data state")
        if self.edge_type == "data" and self.source_cell is not None:
            if self.source_cell[0] != self.target_cell[0]:
                raise SchedulerError("data action may not change the algorithm state")
            if self.source_cell[1] == self.target_cell[1]:
                raise SchedulerError("data action must change the data state")
        if self.phase == "cross" and self.edge_type == "interaction":
            raise SchedulerError("interaction actions cannot belong to the initial cross")
        recreated = SchedulerAction.create(
            edge_type=self.edge_type,
            phase=self.phase,
            source_cell=self.source_cell,
            target_cell=self.target_cell,
            expected_gain=self.expected_gain,
            expected_cost_s=self.expected_cost_s,
            rationale=self.rationale,
            edge_id=self.edge_id,
            prior_sha256=self.prior_sha256,
            metadata=self.metadata,
        )
        if recreated.action_id != self.action_id:
            raise SchedulerError("scheduler-action content address is invalid")

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["source_cell"] = _cell_list(self.source_cell)
        value["target_cell"] = _cell_list(self.target_cell)
        return value


@dataclasses.dataclass(frozen=True)
class OnlineObservation:
    schema_version: int
    observation_id: str
    cell: Cell
    action_id: str | None
    status: str
    loss: float | None
    actual_cost_s: float
    failure_kind: str | None

    @classmethod
    def create(
        cls,
        *,
        cell: Cell,
        status: str,
        actual_cost_s: float,
        loss: float | None = None,
        action_id: str | None = None,
        failure_kind: str | None = None,
    ) -> "OnlineObservation":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "cell": _cell_list(cell),
            "action_id": action_id,
            "status": status,
            "loss": None if loss is None else float(loss),
            "actual_cost_s": float(actual_cost_s),
            "failure_kind": failure_kind,
        }
        return cls(
            observation_id=f"online_obs_{stable_hash(payload)}",
            cell=cell,
            **{key: value for key, value in payload.items() if key != "cell"},
        )

    def validate(self) -> None:
        _require_text(self.observation_id, "observation_id")
        _require_text(self.cell[0], "observation algorithm")
        _require_text(self.cell[1], "observation data")
        _require_text(self.action_id, "action_id", optional=True)
        if self.schema_version != SCHEMA_VERSION or self.status not in OBSERVATION_STATES:
            raise SchedulerError("unsupported online observation")
        _finite(self.actual_cost_s, "actual cost", nonnegative=True)
        if self.status == "complete":
            if self.loss is None or not math.isfinite(float(self.loss)):
                raise SchedulerError("complete online observation requires a finite loss")
            if self.failure_kind is not None:
                raise SchedulerError("complete online observation cannot have a failure kind")
        else:
            if not self.failure_kind:
                raise SchedulerError("failed/censored observation requires a failure kind")
            if self.loss is not None:
                raise SchedulerError("failed/censored observation cannot contain a loss")
        recreated = OnlineObservation.create(
            cell=self.cell,
            status=self.status,
            actual_cost_s=self.actual_cost_s,
            loss=self.loss,
            action_id=self.action_id,
            failure_kind=self.failure_kind,
        )
        if recreated.observation_id != self.observation_id:
            raise SchedulerError("online-observation content address is invalid")

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["cell"] = _cell_list(self.cell)
        return value


@dataclasses.dataclass(frozen=True)
class SchedulerConfig:
    c_puct: float = 1.2
    reward_scale_logloss: float = 0.01
    prior_temperature: float = 0.75
    uncertainty_weight: float = 0.25
    initial_uncertainty_logloss: float = 0.01
    epsilon_logloss: float = 0.002
    confidence_z: float = 1.96
    min_interactions_for_confidence_stop: int = 4
    max_failures: int = 3
    tie_break_seed: int = 20260710
    require_full_cross: bool = True
    enable_confidence_stop: bool = False

    def validate(self) -> None:
        for name in (
            "c_puct",
            "reward_scale_logloss",
            "prior_temperature",
            "uncertainty_weight",
            "initial_uncertainty_logloss",
            "epsilon_logloss",
            "confidence_z",
        ):
            if _finite(getattr(self, name), name, nonnegative=True) <= 0.0:
                raise SchedulerError(f"{name} must be positive")
        if self.min_interactions_for_confidence_stop < 1 or self.max_failures < 1:
            raise SchedulerError("scheduler count limits must be positive")
        if self.tie_break_seed < 0:
            raise SchedulerError("tie-break seed must be nonnegative")

    @property
    def config_sha256(self) -> str:
        self.validate()
        return stable_hash(dataclasses.asdict(self))


@dataclasses.dataclass(frozen=True)
class SchedulerView:
    task_id: str
    run_id: str
    step: int
    algorithms: tuple[str, ...]
    data_states: tuple[str, ...]
    anchor_algorithm_id: str
    baseline_data_id: str
    actions: tuple[SchedulerAction, ...]
    observations: Mapping[Cell, OnlineObservation]
    attempted_action_ids: frozenset[str]
    spent_s: float
    budget_s: float | None
    explicit_stop: bool = False

    def validate(self) -> None:
        _require_text(self.task_id, "task_id")
        _require_text(self.run_id, "run_id")
        if self.step < 0:
            raise SchedulerError("scheduler step must be nonnegative")
        if len(set(self.algorithms)) != len(self.algorithms) or not self.algorithms:
            raise SchedulerError("algorithm IDs must be nonempty and unique")
        if len(set(self.data_states)) != len(self.data_states) or not self.data_states:
            raise SchedulerError("data-state IDs must be nonempty and unique")
        if self.anchor_algorithm_id not in self.algorithms:
            raise SchedulerError("anchor algorithm is absent")
        if self.baseline_data_id not in self.data_states:
            raise SchedulerError("baseline data state is absent")
        _finite(self.spent_s, "spent cost", nonnegative=True)
        if self.budget_s is not None:
            _finite(self.budget_s, "budget", nonnegative=True)
        action_ids: set[str] = set()
        for action in self.actions:
            action.validate()
            if action.action_id in action_ids:
                raise SchedulerError("duplicate scheduler action ID")
            action_ids.add(action.action_id)
            if action.target_cell[0] not in self.algorithms or action.target_cell[1] not in self.data_states:
                raise SchedulerError("action target is outside the frozen lattice")
            if action.source_cell is not None and (
                action.source_cell[0] not in self.algorithms
                or action.source_cell[1] not in self.data_states
            ):
                raise SchedulerError("action source is outside the frozen lattice")
        for cell, observation in self.observations.items():
            observation.validate()
            if observation.cell != cell:
                raise SchedulerError("observation mapping key does not match its cell")

    @property
    def root_cell(self) -> Cell:
        return (self.anchor_algorithm_id, self.baseline_data_id)

    def to_hash_payload(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "step": self.step,
            "algorithms": list(self.algorithms),
            "data_states": list(self.data_states),
            "anchor_algorithm_id": self.anchor_algorithm_id,
            "baseline_data_id": self.baseline_data_id,
            "actions": [action.to_dict() for action in sorted(self.actions, key=lambda item: item.action_id)],
            "observations": [
                self.observations[cell].to_dict() for cell in sorted(self.observations)
            ],
            "attempted_action_ids": sorted(self.attempted_action_ids),
            "spent_s": float(self.spent_s),
            "budget_s": self.budget_s,
            "explicit_stop": self.explicit_stop,
        }


@dataclasses.dataclass(frozen=True)
class SchedulerDecision:
    schema_version: int
    decision_id: str
    task_id: str
    run_id: str
    step: int
    view_sha256: str
    config_sha256: str
    selected_action_id: str | None
    stop_reason: str | None
    candidates: tuple[dict[str, Any], ...]

    @classmethod
    def create(
        cls,
        *,
        task_id: str,
        run_id: str,
        step: int,
        view_sha256: str,
        config_sha256: str,
        selected_action_id: str | None,
        stop_reason: str | None,
        candidates: Sequence[Mapping[str, Any]],
    ) -> "SchedulerDecision":
        normalized = tuple(dict(candidate) for candidate in candidates)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "run_id": run_id,
            "step": int(step),
            "view_sha256": view_sha256,
            "config_sha256": config_sha256,
            "selected_action_id": selected_action_id,
            "stop_reason": stop_reason,
            "candidates": list(normalized),
        }
        reject_sensitive_metadata(payload)
        canonical_json(payload)
        return cls(
            decision_id=f"decision_{stable_hash(payload)}",
            candidates=normalized,
            **{key: value for key, value in payload.items() if key != "candidates"},
        )

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["candidates"] = list(self.candidates)
        return value


def _complete(observation: OnlineObservation | None) -> bool:
    return observation is not None and observation.status == "complete"


def _action_parent(action: SchedulerAction) -> str:
    if action.edge_type == "model":
        return f"model:{action.source_cell[1] if action.source_cell else 'root'}"
    if action.edge_type == "data":
        return f"data:{action.source_cell[0] if action.source_cell else 'root'}"
    return f"interaction:{action.target_cell[0]}"


def _action_prior_gain(view: SchedulerView, action: SchedulerAction) -> float:
    percentage = action.metadata.get("expected_gain_pct")
    if isinstance(percentage, (int, float)) and not isinstance(percentage, bool):
        percentage = float(percentage)
        if math.isfinite(percentage):
            reference = view.observations.get(
                (action.target_cell[0], view.baseline_data_id)
            )
            if not _complete(reference) and action.source_cell is not None:
                reference = view.observations.get(action.source_cell)
            if not _complete(reference):
                reference = view.observations.get(view.root_cell)
            if _complete(reference):
                assert reference is not None
                return float(reference.loss) * percentage / 100.0
    return float(action.expected_gain)


def _softmax_priors(
    view: SchedulerView,
    actions: Sequence[SchedulerAction],
    temperature: float,
) -> dict[str, float]:
    if not actions:
        return {}
    rates = np.asarray(
        [_action_prior_gain(view, action) / action.expected_cost_s for action in actions],
        dtype=float,
    )
    standard_deviation = float(rates.std())
    standardized = (
        (rates - float(rates.mean())) / standard_deviation
        if standard_deviation > 0.0
        else np.zeros_like(rates)
    )
    logits = standardized / temperature
    logits -= float(logits.max())
    weights = np.exp(logits)
    weights /= float(weights.sum())
    return {
        action.action_id: float(weight)
        for action, weight in zip(actions, weights)
    }


class UnifiedPUCTScheduler:
    """Deterministic, no-oracle selector with a complete candidate trace."""

    def __init__(self, config: SchedulerConfig | None = None):
        self.config = config or SchedulerConfig()
        self.config.validate()

    def _eligibility(
        self, view: SchedulerView
    ) -> tuple[list[SchedulerAction], dict[str, str]]:
        remaining_cross = [
            action
            for action in view.actions
            if action.phase == "cross"
            and action.action_id not in view.attempted_action_ids
            and action.target_cell not in view.observations
        ]
        cross_pending = self.config.require_full_cross and bool(remaining_cross)
        eligible: list[SchedulerAction] = []
        rejected: dict[str, str] = {}
        remaining_budget = None if view.budget_s is None else view.budget_s - view.spent_s
        for action in sorted(view.actions, key=lambda item: item.action_id):
            reason: str | None = None
            observation = view.observations.get(action.target_cell)
            if action.action_id in view.attempted_action_ids:
                reason = "action_already_attempted"
            elif observation is not None:
                reason = f"target_already_{observation.status}"
            elif cross_pending and action.phase != "cross":
                reason = "initial_cross_pending"
            elif not cross_pending and action.phase == "cross":
                reason = "initial_cross_closed"
            elif action.source_cell is not None and not _complete(
                view.observations.get(action.source_cell)
            ):
                reason = "source_cell_not_complete"
            elif action.edge_type == "interaction" and (
                not _complete(
                    view.observations.get(
                        (action.target_cell[0], view.baseline_data_id)
                    )
                )
                or not _complete(
                    view.observations.get(
                        (view.anchor_algorithm_id, action.target_cell[1])
                    )
                )
            ):
                reason = "interaction_cross_parents_not_complete"
            elif action.metadata.get("approved", True) is not True:
                reason = "action_gate_not_approved"
            elif remaining_budget is not None and action.expected_cost_s > remaining_budget + TIE_TOLERANCE:
                reason = "insufficient_remaining_budget"
            if reason is None:
                eligible.append(action)
            else:
                rejected[action.action_id] = reason
        return eligible, rejected

    def _completion(
        self, view: SchedulerView, action: SchedulerAction
    ) -> tuple[float | None, float, float]:
        row, column = action.target_cell
        root = view.observations.get(view.root_cell)
        row_baseline = view.observations.get((row, view.baseline_data_id))
        anchor_column = view.observations.get((view.anchor_algorithm_id, column))
        prediction: float | None = None
        residuals: list[float] = []
        row_residuals: list[float] = []
        if _complete(root) and _complete(row_baseline) and _complete(anchor_column):
            assert root is not None and row_baseline is not None and anchor_column is not None
            prediction = float(row_baseline.loss + anchor_column.loss - root.loss)
            for cell, observation in view.observations.items():
                if not _complete(observation):
                    continue
                observed_row, observed_column = cell
                if (
                    observed_row == view.anchor_algorithm_id
                    or observed_column == view.baseline_data_id
                ):
                    continue
                base = view.observations.get((observed_row, view.baseline_data_id))
                anchor = view.observations.get(
                    (view.anchor_algorithm_id, observed_column)
                )
                if not _complete(base) or not _complete(anchor):
                    continue
                assert base is not None and anchor is not None
                expected = float(base.loss + anchor.loss - root.loss)
                residual = float(observation.loss - expected)
                residuals.append(residual)
                if observed_row == row:
                    row_residuals.append(residual)
            correction_source = row_residuals if row_residuals else residuals
            if correction_source:
                prediction += float(np.mean(correction_source))

        uncertainty_source = row_residuals if len(row_residuals) >= 2 else residuals
        if len(uncertainty_source) >= 2:
            uncertainty = float(np.sqrt(np.mean(np.square(uncertainty_source))))
        elif len(uncertainty_source) == 1:
            uncertainty = abs(float(uncertainty_source[0]))
        else:
            uncertainty = self.config.initial_uncertainty_logloss
        uncertainty = max(uncertainty, self.config.epsilon_logloss)

        reference = row_baseline if _complete(row_baseline) else None
        if reference is None and action.source_cell is not None:
            source = view.observations.get(action.source_cell)
            reference = source if _complete(source) else None
        if prediction is not None and reference is not None:
            predicted_gain = float(reference.loss - prediction)
        else:
            predicted_gain = _action_prior_gain(view, action)
        return prediction, predicted_gain, uncertainty

    def _group_statistics(
        self, view: SchedulerView, expected_cost_median: float
    ) -> tuple[dict[str, list[float]], dict[str, int], int]:
        action_lookup = {action.action_id: action for action in view.actions}
        rewards: dict[str, list[float]] = {}
        visits: dict[str, int] = {}
        total = 0
        for observation in view.observations.values():
            if observation.action_id is None:
                continue
            action = action_lookup.get(observation.action_id)
            if action is None:
                continue
            parent = _action_parent(action)
            visits[parent] = visits.get(parent, 0) + 1
            total += 1
            if observation.status != "complete":
                rewards.setdefault(parent, []).append(-1.0)
                continue
            reference: OnlineObservation | None = None
            if action.source_cell is not None:
                candidate = view.observations.get(action.source_cell)
                if _complete(candidate):
                    reference = candidate
            if reference is None:
                candidate = view.observations.get(
                    (action.target_cell[0], view.baseline_data_id)
                )
                if _complete(candidate):
                    reference = candidate
            if reference is None:
                candidate = view.observations.get(view.root_cell)
                if _complete(candidate):
                    reference = candidate
            if reference is None:
                continue
            normalized_cost = max(
                observation.actual_cost_s / expected_cost_median, TIE_TOLERANCE
            )
            reward = (
                float(reference.loss - observation.loss)
                / self.config.reward_scale_logloss
                / normalized_cost
            )
            rewards.setdefault(parent, []).append(reward)
        return rewards, visits, total

    def decide(self, view: SchedulerView) -> SchedulerDecision:
        view.validate()
        view_sha = stable_hash(view.to_hash_payload())
        config_sha = self.config.config_sha256
        if view.explicit_stop:
            return SchedulerDecision.create(
                task_id=view.task_id,
                run_id=view.run_id,
                step=view.step,
                view_sha256=view_sha,
                config_sha256=config_sha,
                selected_action_id=None,
                stop_reason="explicit_stop",
                candidates=(),
            )
        failures = sum(
            observation.status != "complete" for observation in view.observations.values()
        )
        if failures >= self.config.max_failures:
            return SchedulerDecision.create(
                task_id=view.task_id,
                run_id=view.run_id,
                step=view.step,
                view_sha256=view_sha,
                config_sha256=config_sha,
                selected_action_id=None,
                stop_reason="failure_limit",
                candidates=(),
            )

        eligible, rejected = self._eligibility(view)
        expected_costs = [action.expected_cost_s for action in view.actions]
        expected_cost_median = float(np.median(expected_costs)) if expected_costs else 1.0
        expected_cost_median = max(expected_cost_median, TIE_TOLERANCE)
        priors = _softmax_priors(view, eligible, self.config.prior_temperature)
        rewards, visits, total_visits = self._group_statistics(
            view, expected_cost_median
        )
        candidate_rows: list[dict[str, Any]] = []
        scored: dict[str, float] = {}
        predicted_bounds: list[tuple[float, float]] = []
        for action in sorted(view.actions, key=lambda item: item.action_id):
            row: dict[str, Any] = {
                "action_id": action.action_id,
                "edge_id": action.edge_id,
                "edge_type": action.edge_type,
                "phase": action.phase,
                "source_cell": _cell_list(action.source_cell),
                "target_cell": _cell_list(action.target_cell),
                "expected_gain": float(action.expected_gain),
                "prior_gain": float(_action_prior_gain(view, action)),
                "expected_cost_s": float(action.expected_cost_s),
                "prior_probability": 0.0,
                "parent_visits": 0,
                "parent_q": 0.0,
                "predicted_loss": None,
                "predicted_gain": None,
                "uncertainty_logloss": None,
                "completion_component": None,
                "exploration_component": None,
                "uncertainty_component": None,
                "puct_score": None,
                "eligible": action in eligible,
                "rejection_reason": rejected.get(action.action_id),
                "selected": False,
            }
            if action in eligible:
                prediction, predicted_gain, uncertainty = self._completion(view, action)
                parent = _action_parent(action)
                parent_rewards = rewards.get(parent, [])
                parent_q = float(np.mean(parent_rewards)) if parent_rewards else 0.0
                parent_visits = visits.get(parent, 0)
                normalized_cost = max(
                    action.expected_cost_s / expected_cost_median, TIE_TOLERANCE
                )
                completion_component = (
                    predicted_gain
                    / self.config.reward_scale_logloss
                    / normalized_cost
                )
                exploitation = (
                    completion_component
                    if parent_visits == 0
                    else 0.5 * completion_component + 0.5 * parent_q
                )
                exploration = (
                    self.config.c_puct
                    * priors[action.action_id]
                    * math.sqrt(1.0 + total_visits)
                    / (1.0 + parent_visits)
                )
                uncertainty_component = (
                    self.config.uncertainty_weight
                    * uncertainty
                    / self.config.reward_scale_logloss
                    / normalized_cost
                    / math.sqrt(1.0 + parent_visits)
                )
                score = exploitation + exploration + uncertainty_component
                scored[action.action_id] = score
                if prediction is not None:
                    predicted_bounds.append((prediction, uncertainty))
                row.update(
                    {
                        "prior_probability": float(priors[action.action_id]),
                        "parent_visits": int(parent_visits),
                        "parent_q": float(parent_q),
                        "predicted_loss": prediction,
                        "predicted_gain": float(predicted_gain),
                        "uncertainty_logloss": float(uncertainty),
                        "completion_component": float(completion_component),
                        "exploration_component": float(exploration),
                        "uncertainty_component": float(uncertainty_component),
                        "puct_score": float(score),
                    }
                )
            candidate_rows.append(row)

        if not eligible:
            budget_rejections = any(
                reason == "insufficient_remaining_budget" for reason in rejected.values()
            )
            stop_reason = "budget_exhausted" if budget_rejections else "legal_actions_exhausted"
            return SchedulerDecision.create(
                task_id=view.task_id,
                run_id=view.run_id,
                step=view.step,
                view_sha256=view_sha,
                config_sha256=config_sha,
                selected_action_id=None,
                stop_reason=stop_reason,
                candidates=candidate_rows,
            )

        interaction_count = sum(
            observation.status == "complete"
            and observation.cell[0] != view.anchor_algorithm_id
            and observation.cell[1] != view.baseline_data_id
            for observation in view.observations.values()
        )
        cross_pending = any(action.phase == "cross" for action in eligible)
        complete_losses = [
            float(observation.loss)
            for observation in view.observations.values()
            if observation.status == "complete"
        ]
        if (
            self.config.enable_confidence_stop
            and not cross_pending
            and interaction_count >= self.config.min_interactions_for_confidence_stop
            and predicted_bounds
            and complete_losses
        ):
            optimistic_unseen = min(
                prediction - self.config.confidence_z * uncertainty
                for prediction, uncertainty in predicted_bounds
            )
            if optimistic_unseen >= min(complete_losses) - self.config.epsilon_logloss:
                return SchedulerDecision.create(
                    task_id=view.task_id,
                    run_id=view.run_id,
                    step=view.step,
                    view_sha256=view_sha,
                    config_sha256=config_sha,
                    selected_action_id=None,
                    stop_reason="epsilon_confidence",
                    candidates=candidate_rows,
                )

        best_score = max(scored.values())
        tied = sorted(
            action_id
            for action_id, score in scored.items()
            if abs(score - best_score) <= TIE_TOLERANCE
        )
        tie_payload = {
            "seed": self.config.tie_break_seed,
            "run_id": view.run_id,
            "step": view.step,
            "view_sha256": view_sha,
            "tied": tied,
        }
        selected = tied[int(stable_hash(tie_payload)[:16], 16) % len(tied)]
        for row in candidate_rows:
            row["selected"] = row["action_id"] == selected
        return SchedulerDecision.create(
            task_id=view.task_id,
            run_id=view.run_id,
            step=view.step,
            view_sha256=view_sha,
            config_sha256=config_sha,
            selected_action_id=selected,
            stop_reason=None,
            candidates=candidate_rows,
        )


@contextlib.contextmanager
def _lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class DecisionLedger:
    """Idempotent hash-chained decision trace, separate from hidden outcomes."""

    def __init__(self, root: Path):
        self.root = root
        self.path = root / "decisions.jsonl"
        self.lock_path = root / ".decision.lock"
        self.schema_path = root / "decision_schema.json"
        schema = {
            "schema_version": SCHEMA_VERSION,
            "kind": "unified_scheduler_decision_chain",
            "hash": "sha256-canonical-json-v1",
        }
        encoded = (json.dumps(schema, indent=2, sort_keys=True) + "\n").encode()
        root.mkdir(parents=True, exist_ok=True)
        if self.schema_path.exists() and self.schema_path.read_bytes() != encoded:
            raise SchedulerError("decision-ledger schema is incompatible")
        if not self.schema_path.exists():
            _atomic_write(self.schema_path, encoded)

    def _events_unlocked(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events = []
        for line_number, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), 1
        ):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchedulerError(
                    f"corrupt decision-ledger JSON on line {line_number}"
                ) from exc
            events.append(event)
        previous = GENESIS_HASH
        for sequence, event in enumerate(events):
            supplied = event.get("event_sha256")
            payload = dict(event)
            payload.pop("event_sha256", None)
            if (
                event.get("schema_version") != SCHEMA_VERSION
                or event.get("sequence") != sequence
                or event.get("previous_event_sha256") != previous
                or supplied != stable_hash(payload)
            ):
                raise SchedulerError(f"decision event {sequence} breaks the hash chain")
            decision = event.get("decision")
            if not isinstance(decision, dict) or decision.get("decision_id") != f"decision_{stable_hash({key: value for key, value in decision.items() if key != 'decision_id'})}":
                raise SchedulerError(f"decision event {sequence} has invalid content address")
            previous = supplied
        return events

    def append(self, decision: SchedulerDecision) -> str:
        body = decision.to_dict()
        reject_sensitive_metadata(body)
        with _lock(self.lock_path):
            events = self._events_unlocked()
            same_step = [
                event
                for event in events
                if event["decision"]["run_id"] == decision.run_id
                and event["decision"]["step"] == decision.step
            ]
            if same_step:
                if len(same_step) != 1 or same_step[0]["decision"]["decision_id"] != decision.decision_id:
                    raise SchedulerError("decision ledger has a conflicting run step")
                return decision.decision_id
            event = {
                "schema_version": SCHEMA_VERSION,
                "sequence": len(events),
                "previous_event_sha256": events[-1]["event_sha256"] if events else GENESIS_HASH,
                "recorded_at_ns": time.time_ns(),
                "decision": body,
            }
            event["event_sha256"] = stable_hash(event)
            line = (canonical_json(event) + "\n").encode()
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                offset = 0
                while offset < len(line):
                    written = os.write(descriptor, line[offset:])
                    if written <= 0:
                        raise SchedulerError("failed to append decision event")
                    offset += written
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        return decision.decision_id

    def audit(self) -> dict[str, Any]:
        with _lock(self.lock_path):
            events = self._events_unlocked()
            return {
                "event_count": len(events),
                "last_event_sha256": events[-1]["event_sha256"] if events else GENESIS_HASH,
                "run_ids": sorted({event["decision"]["run_id"] for event in events}),
            }


def build_frozen_lattice_actions(
    *,
    algorithms: Sequence[str],
    data_states: Sequence[str],
    anchor_algorithm_id: str,
    baseline_data_id: str,
    expected_costs: Mapping[Cell, float],
    expected_gains: Mapping[Cell, float] | None = None,
    expected_gain_percentages: Mapping[Cell, float] | None = None,
    cost_sources: Mapping[Cell, str] | None = None,
    prior_sha256: str | None = None,
) -> tuple[SchedulerAction, ...]:
    """Build the unique model/data cross plus direct interaction confirmations."""

    algorithm_order = tuple(algorithms)
    data_order = tuple(data_states)
    if anchor_algorithm_id not in algorithm_order or baseline_data_id not in data_order:
        raise SchedulerError("anchor/baseline is absent from the lattice")
    root = (anchor_algorithm_id, baseline_data_id)
    gains = expected_gains or {}
    gain_percentages = expected_gain_percentages or {}
    sources = cost_sources or {}

    def metadata(target: Cell) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if target in gain_percentages:
            result["expected_gain_pct"] = float(gain_percentages[target])
        if target in sources:
            result["expected_cost_source"] = str(sources[target])
        return result

    actions: list[SchedulerAction] = []
    for algorithm_id in algorithm_order:
        if algorithm_id == anchor_algorithm_id:
            continue
        target = (algorithm_id, baseline_data_id)
        actions.append(
            SchedulerAction.create(
                edge_type="model",
                phase="cross",
                source_cell=root,
                target_cell=target,
                expected_gain=float(gains.get(target, 0.0)),
                expected_cost_s=float(expected_costs[target]),
                prior_sha256=prior_sha256,
                rationale="Acquire one frozen algorithm state on baseline data.",
                metadata=metadata(target),
            )
        )
    for data_id in data_order:
        if data_id == baseline_data_id:
            continue
        target = (anchor_algorithm_id, data_id)
        actions.append(
            SchedulerAction.create(
                edge_type="data",
                phase="cross",
                source_cell=root,
                target_cell=target,
                expected_gain=float(gains.get(target, 0.0)),
                expected_cost_s=float(expected_costs[target]),
                prior_sha256=prior_sha256,
                rationale="Acquire one frozen data state with the cheap anchor algorithm.",
                metadata=metadata(target),
            )
        )
    for algorithm_id in algorithm_order:
        if algorithm_id == anchor_algorithm_id:
            continue
        for data_id in data_order:
            if data_id == baseline_data_id:
                continue
            target = (algorithm_id, data_id)
            actions.append(
                SchedulerAction.create(
                    edge_type="interaction",
                    phase="search",
                    source_cell=None,
                    target_cell=target,
                    expected_gain=float(gains.get(target, 0.0)),
                    expected_cost_s=float(expected_costs[target]),
                    prior_sha256=prior_sha256,
                    rationale="Directly confirm one algorithm/data interaction after the cross.",
                    metadata=metadata(target),
                )
            )
    for action in actions:
        action.validate()
    return tuple(actions)


@dataclasses.dataclass(frozen=True)
class HiddenOutcome:
    loss: float | None
    actual_cost_s: float
    status: str = "complete"
    failure_kind: str | None = None

    def validate(self) -> None:
        _finite(self.actual_cost_s, "hidden outcome cost", nonnegative=True)
        if self.status == "complete":
            if self.loss is None or not math.isfinite(float(self.loss)):
                raise SchedulerError("complete hidden outcome requires finite loss")
        elif (
            self.status not in {"failed", "censored"}
            or not self.failure_kind
            or self.loss is not None
        ):
            raise SchedulerError("hidden outcome failure is invalid")


def run_unified_trajectory(
    *,
    task_id: str,
    run_id: str,
    algorithms: Sequence[str],
    data_states: Sequence[str],
    anchor_algorithm_id: str,
    baseline_data_id: str,
    actions: Sequence[SchedulerAction],
    hidden_outcomes: Mapping[Cell, HiddenOutcome],
    scheduler: UnifiedPUCTScheduler,
    budget_s: float | None = None,
    max_steps: int | None = None,
    ledger: DecisionLedger | None = None,
) -> tuple[list[SchedulerDecision], list[OnlineObservation]]:
    """Execute U with one explicit reveal point owned by the environment."""

    root = (anchor_algorithm_id, baseline_data_id)
    if root not in hidden_outcomes:
        raise SchedulerError("hidden environment lacks the root outcome")
    for outcome in hidden_outcomes.values():
        outcome.validate()
    root_outcome = hidden_outcomes[root]
    if root_outcome.status != "complete":
        raise SchedulerError("root outcome must be complete")
    root_observation = OnlineObservation.create(
        cell=root,
        status="complete",
        loss=root_outcome.loss,
        actual_cost_s=root_outcome.actual_cost_s,
    )
    observations: dict[Cell, OnlineObservation] = {root: root_observation}
    attempted: set[str] = set()
    spent = float(root_outcome.actual_cost_s)
    decisions: list[SchedulerDecision] = []
    ordered_actions = tuple(actions)
    action_lookup = {action.action_id: action for action in ordered_actions}
    if len(action_lookup) != len(ordered_actions):
        raise SchedulerError("trajectory action IDs are not unique")

    step = 0
    while True:
        view = SchedulerView(
            task_id=task_id,
            run_id=run_id,
            step=step,
            algorithms=tuple(algorithms),
            data_states=tuple(data_states),
            anchor_algorithm_id=anchor_algorithm_id,
            baseline_data_id=baseline_data_id,
            actions=ordered_actions,
            observations=dict(observations),
            attempted_action_ids=frozenset(attempted),
            spent_s=spent,
            budget_s=budget_s,
        )
        decision = scheduler.decide(view)
        decisions.append(decision)
        if ledger is not None:
            ledger.append(decision)
        if decision.selected_action_id is None:
            break
        if max_steps is not None and len(attempted) >= max_steps:
            break
        selected = action_lookup[decision.selected_action_id]
        # Sole reveal point. The scheduler never owns or receives hidden_outcomes.
        outcome = hidden_outcomes.get(selected.target_cell)
        if outcome is None:
            raise SchedulerError(f"hidden environment lacks target {selected.target_cell}")
        observation = OnlineObservation.create(
            cell=selected.target_cell,
            action_id=selected.action_id,
            status=outcome.status,
            loss=outcome.loss,
            actual_cost_s=outcome.actual_cost_s,
            failure_kind=outcome.failure_kind,
        )
        observation.validate()
        observations[selected.target_cell] = observation
        attempted.add(selected.action_id)
        spent += float(outcome.actual_cost_s)
        step += 1
        if max_steps is not None and len(attempted) >= max_steps:
            terminal_view = dataclasses.replace(
                view,
                step=step,
                observations=dict(observations),
                attempted_action_ids=frozenset(attempted),
                spent_s=spent,
                explicit_stop=True,
            )
            terminal = scheduler.decide(terminal_view)
            decisions.append(terminal)
            if ledger is not None:
                ledger.append(terminal)
            break
    return decisions, list(observations.values())


def run_live_unified_trajectory(
    *,
    task_id: str,
    run_id: str,
    algorithms: Sequence[str],
    data_states: Sequence[str],
    anchor_algorithm_id: str,
    baseline_data_id: str,
    actions: Sequence[SchedulerAction],
    root_outcome: HiddenOutcome,
    evaluate: Callable[[Cell], HiddenOutcome],
    scheduler: UnifiedPUCTScheduler,
    budget_s: float | None = None,
    max_steps: int | None = None,
    ledger: DecisionLedger | None = None,
) -> tuple[list[SchedulerDecision], list[OnlineObservation]]:
    """Run the unified policy against an on-demand physical evaluator.

    Unlike :func:`run_unified_trajectory`, this entry point never receives a
    completed outcome matrix.  The scheduler commits one decision using only
    purchased observations; only then is ``evaluate`` called for that selected
    cell.  This is the executable boundary used by JSMB Track A.
    """

    algorithm_order = tuple(algorithms)
    data_order = tuple(data_states)
    if len(set(algorithm_order)) != len(algorithm_order) or not algorithm_order:
        raise SchedulerError("live trajectory algorithms must be nonempty and unique")
    if len(set(data_order)) != len(data_order) or not data_order:
        raise SchedulerError("live trajectory data states must be nonempty and unique")
    if anchor_algorithm_id not in algorithm_order or baseline_data_id not in data_order:
        raise SchedulerError("live trajectory anchor/baseline is absent")
    if not callable(evaluate):
        raise SchedulerError("live trajectory evaluator must be callable")
    if max_steps is not None and (isinstance(max_steps, bool) or max_steps < 0):
        raise SchedulerError("max_steps must be a nonnegative integer or None")

    root = (anchor_algorithm_id, baseline_data_id)
    root_outcome.validate()
    if root_outcome.status != "complete":
        raise SchedulerError("live root outcome must be complete")
    root_observation = OnlineObservation.create(
        cell=root,
        status="complete",
        loss=root_outcome.loss,
        actual_cost_s=root_outcome.actual_cost_s,
    )
    root_observation.validate()

    ordered_actions = tuple(actions)
    action_lookup = {action.action_id: action for action in ordered_actions}
    if len(action_lookup) != len(ordered_actions):
        raise SchedulerError("live trajectory action IDs are not unique")
    for action in ordered_actions:
        action.validate()
        if action.target_cell[0] not in algorithm_order or action.target_cell[1] not in data_order:
            raise SchedulerError("live action target is outside the frozen lattice")

    observations: dict[Cell, OnlineObservation] = {root: root_observation}
    attempted: set[str] = set()
    spent = float(root_outcome.actual_cost_s)
    decisions: list[SchedulerDecision] = []
    step = 0

    while True:
        force_stop = max_steps is not None and len(attempted) >= max_steps
        view = SchedulerView(
            task_id=task_id,
            run_id=run_id,
            step=step,
            algorithms=algorithm_order,
            data_states=data_order,
            anchor_algorithm_id=anchor_algorithm_id,
            baseline_data_id=baseline_data_id,
            actions=ordered_actions,
            observations=dict(observations),
            attempted_action_ids=frozenset(attempted),
            spent_s=spent,
            budget_s=budget_s,
            explicit_stop=force_stop,
        )
        decision = scheduler.decide(view)
        decisions.append(decision)
        if ledger is not None:
            ledger.append(decision)
        if decision.selected_action_id is None:
            break

        selected = action_lookup.get(decision.selected_action_id)
        if selected is None:
            raise SchedulerError("scheduler selected an unknown live action")
        # This is the sole outcome-reveal point.  No unselected cell is passed
        # to the evaluator, materialized, or exposed to the policy.
        outcome = evaluate(selected.target_cell)
        if not isinstance(outcome, HiddenOutcome):
            raise SchedulerError("live evaluator returned an invalid outcome type")
        outcome.validate()
        observation = OnlineObservation.create(
            cell=selected.target_cell,
            action_id=selected.action_id,
            status=outcome.status,
            loss=outcome.loss,
            actual_cost_s=outcome.actual_cost_s,
            failure_kind=outcome.failure_kind,
        )
        observation.validate()
        observations[selected.target_cell] = observation
        attempted.add(selected.action_id)
        spent += float(outcome.actual_cost_s)
        step += 1

    return decisions, list(observations.values())


def decision_bytes(decisions: Iterable[SchedulerDecision]) -> bytes:
    """Canonical outcome-free bytes used by deterministic replay tests."""

    return (canonical_json([decision.to_dict() for decision in decisions]) + "\n").encode()


@dataclasses.dataclass(frozen=True)
class MatchedSystemRun:
    system: str
    task_id: str
    run_id: str
    observations: tuple[OnlineObservation, ...]
    actions: tuple[SchedulerAction, ...]
    stop_reason: str
    selected_algorithm_id: str | None
    scheduler_decision_ids: tuple[str, ...] = ()

    def validate(self) -> None:
        if self.system not in SYSTEMS:
            raise SchedulerError("unknown matched system")
        _require_text(self.task_id, "task_id")
        _require_text(self.run_id, "run_id")
        _require_text(self.stop_reason, "stop_reason")
        seen_cells: set[Cell] = set()
        for observation in self.observations:
            observation.validate()
            if observation.cell in seen_cells:
                raise SchedulerError("matched system evaluated one cell more than once")
            seen_cells.add(observation.cell)
        for action in self.actions:
            action.validate()
        if len(self.actions) != max(0, len(self.observations) - 1):
            raise SchedulerError("matched-system actions and observations are misaligned")

    def summary(self) -> dict[str, Any]:
        self.validate()
        complete = [
            observation
            for observation in self.observations
            if observation.status == "complete"
        ]
        return {
            "system": self.system,
            "cells_evaluated": len(self.observations),
            "successful_cells": len(complete),
            "failed_or_censored_cells": len(self.observations) - len(complete),
            "process_cost_s": float(
                sum(observation.actual_cost_s for observation in self.observations)
            ),
            "best_observed_loss": (
                min(float(observation.loss) for observation in complete)
                if complete
                else None
            ),
            "stop_reason": self.stop_reason,
            "selected_algorithm_id": self.selected_algorithm_id,
        }


def _edge_action_for_target(
    *,
    edge_type: str,
    source: Cell | None,
    target: Cell,
    expected_costs: Mapping[Cell, float],
    expected_gains: Mapping[Cell, float],
    rationale: str,
    phase: str = "search",
    system: str,
) -> SchedulerAction:
    if target not in expected_costs:
        raise SchedulerError(f"missing frozen expected cost for {target}")
    return SchedulerAction.create(
        edge_type=edge_type,
        phase=phase,
        source_cell=source,
        target_cell=target,
        expected_gain=float(expected_gains.get(target, 0.0)),
        expected_cost_s=float(expected_costs[target]),
        rationale=rationale,
        metadata={"matched_system": system},
    )


def run_matched_system(
    *,
    system: str,
    task_id: str,
    run_id: str,
    algorithms: Sequence[str],
    data_states: Sequence[str],
    anchor_algorithm_id: str,
    baseline_data_id: str,
    expected_costs: Mapping[Cell, float],
    hidden_outcomes: Mapping[Cell, HiddenOutcome],
    expected_gains: Mapping[Cell, float] | None = None,
    expected_gain_percentages: Mapping[Cell, float] | None = None,
    cost_sources: Mapping[Cell, str] | None = None,
    prior_sha256: str | None = None,
    budget_s: float | None = None,
    scheduler: UnifiedPUCTScheduler | None = None,
    ledger: DecisionLedger | None = None,
) -> MatchedSystemRun:
    """Execute one preregistered system definition against a hidden lattice.

    `C0`, `A`, `D`, `SEQ`, `ALT`, and `X` use deterministic structural rules.
    `U` delegates to :class:`UnifiedPUCTScheduler`.  Only the local ``reveal``
    closure can access measured outcomes.
    """

    if system not in SYSTEMS:
        raise SchedulerError(f"unknown system {system!r}; expected one of {SYSTEMS}")
    algorithm_order = tuple(algorithms)
    data_order = tuple(data_states)
    if len(set(algorithm_order)) != len(algorithm_order) or not algorithm_order:
        raise SchedulerError("matched-system algorithms must be nonempty and unique")
    if len(set(data_order)) != len(data_order) or not data_order:
        raise SchedulerError("matched-system data states must be nonempty and unique")
    if anchor_algorithm_id not in algorithm_order or baseline_data_id not in data_order:
        raise SchedulerError("matched-system anchor/baseline is absent")
    gains = expected_gains or {}
    all_cells = {
        (algorithm_id, data_id)
        for algorithm_id in algorithm_order
        for data_id in data_order
    }
    if set(hidden_outcomes) != all_cells:
        raise SchedulerError("hidden outcomes must contain the exact frozen lattice")
    if set(expected_costs) != all_cells:
        raise SchedulerError("expected costs must contain the exact frozen lattice")
    for outcome in hidden_outcomes.values():
        outcome.validate()
    root = (anchor_algorithm_id, baseline_data_id)

    if system == "U":
        action_pool = build_frozen_lattice_actions(
            algorithms=algorithm_order,
            data_states=data_order,
            anchor_algorithm_id=anchor_algorithm_id,
            baseline_data_id=baseline_data_id,
            expected_costs=expected_costs,
            expected_gains=gains,
            expected_gain_percentages=expected_gain_percentages,
            cost_sources=cost_sources,
            prior_sha256=prior_sha256,
        )
        decisions, observations = run_unified_trajectory(
            task_id=task_id,
            run_id=run_id,
            algorithms=algorithm_order,
            data_states=data_order,
            anchor_algorithm_id=anchor_algorithm_id,
            baseline_data_id=baseline_data_id,
            actions=action_pool,
            hidden_outcomes=hidden_outcomes,
            scheduler=scheduler or UnifiedPUCTScheduler(),
            budget_s=budget_s,
            ledger=ledger,
        )
        action_lookup = {action.action_id: action for action in action_pool}
        executed = tuple(
            action_lookup[decision.selected_action_id]
            for decision in decisions
            if decision.selected_action_id is not None
        )
        result = MatchedSystemRun(
            system=system,
            task_id=task_id,
            run_id=run_id,
            observations=tuple(observations),
            actions=executed,
            stop_reason=decisions[-1].stop_reason or "unknown",
            selected_algorithm_id=None,
            scheduler_decision_ids=tuple(decision.decision_id for decision in decisions),
        )
        result.validate()
        return result

    root_outcome = hidden_outcomes[root]
    if root_outcome.status != "complete":
        raise SchedulerError("matched-system root outcome must be complete")
    observation_by_cell: dict[Cell, OnlineObservation] = {
        root: OnlineObservation.create(
            cell=root,
            status="complete",
            loss=root_outcome.loss,
            actual_cost_s=root_outcome.actual_cost_s,
        )
    }
    executed_actions: list[SchedulerAction] = []
    spent = float(root_outcome.actual_cost_s)
    stop_reason = "system_scope_complete"
    selected_algorithm: str | None = None

    def reveal(action: SchedulerAction) -> bool:
        nonlocal spent, stop_reason
        if action.target_cell in observation_by_cell:
            raise SchedulerError("matched system attempted to evaluate a cell twice")
        remaining = None if budget_s is None else budget_s - spent
        if remaining is not None and action.expected_cost_s > remaining + TIE_TOLERANCE:
            stop_reason = "budget_exhausted"
            return False
        # Sole reveal point for deterministic matched-system baselines.
        outcome = hidden_outcomes[action.target_cell]
        observation = OnlineObservation.create(
            cell=action.target_cell,
            action_id=action.action_id,
            status=outcome.status,
            loss=outcome.loss,
            actual_cost_s=outcome.actual_cost_s,
            failure_kind=outcome.failure_kind,
        )
        observation.validate()
        observation_by_cell[action.target_cell] = observation
        executed_actions.append(action)
        spent += float(outcome.actual_cost_s)
        return True

    model_cross = [
        _edge_action_for_target(
            edge_type="model",
            source=root,
            target=(algorithm_id, baseline_data_id),
            expected_costs=expected_costs,
            expected_gains=gains,
            rationale="Frozen AIBuildAI candidate order on baseline data.",
            phase="cross",
            system=system,
        )
        for algorithm_id in algorithm_order
        if algorithm_id != anchor_algorithm_id
    ]
    anchor_data = [
        _edge_action_for_target(
            edge_type="data",
            source=root,
            target=(anchor_algorithm_id, data_id),
            expected_costs=expected_costs,
            expected_gains=gains,
            rationale="Frozen DataMaster proposal order for one fixed algorithm.",
            phase="cross",
            system=system,
        )
        for data_id in data_order
        if data_id != baseline_data_id
    ]

    if system == "C0":
        pass
    elif system == "A":
        for action in model_cross:
            if not reveal(action):
                break
    elif system == "D":
        for action in anchor_data:
            if not reveal(action):
                break
    elif system == "SEQ":
        for action in model_cross:
            if not reveal(action):
                break
        if stop_reason != "budget_exhausted":
            baseline_observations = [
                observation
                for cell, observation in observation_by_cell.items()
                if cell[1] == baseline_data_id and observation.status == "complete"
            ]
            if not baseline_observations:
                stop_reason = "no_complete_algorithm_candidate"
            else:
                algorithm_rank = {name: index for index, name in enumerate(algorithm_order)}
                best = min(
                    baseline_observations,
                    key=lambda observation: (
                        float(observation.loss),
                        algorithm_rank[observation.cell[0]],
                    ),
                )
                selected_algorithm = best.cell[0]
                source = (selected_algorithm, baseline_data_id)
                for data_id in data_order:
                    if data_id == baseline_data_id:
                        continue
                    action = _edge_action_for_target(
                        edge_type="data",
                        source=source,
                        target=(selected_algorithm, data_id),
                        expected_costs=expected_costs,
                        expected_gains=gains,
                        rationale=(
                            "SEQ finishes model search, selects the best observed D0 "
                            "algorithm, then applies DataMaster proposals in frozen order."
                        ),
                        system=system,
                    )
                    if not reveal(action):
                        break
    elif system == "ALT":
        desired_type = "model"
        algorithm_rank = {name: index for index, name in enumerate(algorithm_order)}
        data_rank = {name: index for index, name in enumerate(data_order)}
        while len(observation_by_cell) < len(all_cells):
            candidates: dict[tuple[str, Cell], SchedulerAction] = {}
            complete_sources = sorted(
                (
                    cell
                    for cell, observation in observation_by_cell.items()
                    if observation.status == "complete"
                ),
                key=lambda cell: (algorithm_rank[cell[0]], data_rank[cell[1]]),
            )
            for source in complete_sources:
                for target in sorted(
                    all_cells.difference(observation_by_cell),
                    key=lambda cell: (algorithm_rank[cell[0]], data_rank[cell[1]]),
                ):
                    edge_type: str | None = None
                    if source[1] == target[1] and source[0] != target[0]:
                        edge_type = "model"
                    elif source[0] == target[0] and source[1] != target[1]:
                        edge_type = "data"
                    if edge_type is None:
                        continue
                    key = (edge_type, target)
                    candidates.setdefault(
                        key,
                        _edge_action_for_target(
                            edge_type=edge_type,
                            source=source,
                            target=target,
                            expected_costs=expected_costs,
                            expected_gains=gains,
                            rationale=(
                                "ALT alternates legal one-axis actions using frozen "
                                "state order and no completion or outcome ranking."
                            ),
                            system=system,
                        ),
                    )
            preferred = [
                action for (edge_type, _target), action in candidates.items()
                if edge_type == desired_type
            ]
            fallback = list(candidates.values())
            choices = preferred or fallback
            if not choices:
                stop_reason = "no_reachable_one_axis_action"
                break
            action = min(
                choices,
                key=lambda item: (
                    algorithm_rank[item.target_cell[0]],
                    data_rank[item.target_cell[1]],
                    item.action_id,
                ),
            )
            if not reveal(action):
                break
            desired_type = "data" if action.edge_type == "model" else "model"
    elif system == "X":
        exhaustive = model_cross + anchor_data
        for algorithm_id in algorithm_order:
            if algorithm_id == anchor_algorithm_id:
                continue
            for data_id in data_order:
                if data_id == baseline_data_id:
                    continue
                exhaustive.append(
                    _edge_action_for_target(
                        edge_type="interaction",
                        source=None,
                        target=(algorithm_id, data_id),
                        expected_costs=expected_costs,
                        expected_gains=gains,
                        rationale="X exhaustively measures every frozen cell once.",
                        system=system,
                    )
                )
        for action in exhaustive:
            if not reveal(action):
                break
    else:  # pragma: no cover - guarded by SYSTEMS validation
        raise AssertionError(system)

    result = MatchedSystemRun(
        system=system,
        task_id=task_id,
        run_id=run_id,
        observations=tuple(observation_by_cell.values()),
        actions=tuple(executed_actions),
        stop_reason=stop_reason,
        selected_algorithm_id=selected_algorithm,
    )
    result.validate()
    return result
