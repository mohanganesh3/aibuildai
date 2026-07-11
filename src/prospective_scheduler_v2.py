"""Prospectively frozen structural scheduler for an algorithm x data-state lattice."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    from .run_grid import stable_json_hash
except ImportError:
    from run_grid import stable_json_hash


Cell = tuple[str, str]


class StructuralSchedulerError(RuntimeError):
    pass


@dataclass(frozen=True)
class LiveObservation:
    cell: Cell
    loss: float
    process_cost_s: float
    artifact_sha256: str

    def validate(self) -> None:
        if len(self.cell) != 2 or not all(isinstance(value, str) and value for value in self.cell):
            raise StructuralSchedulerError("observation cell is invalid")
        if not math.isfinite(self.loss) or self.loss < 0.0:
            raise StructuralSchedulerError("observation loss is invalid")
        if not math.isfinite(self.process_cost_s) or self.process_cost_s < 0.0:
            raise StructuralSchedulerError("observation cost is invalid")
        if len(self.artifact_sha256) != 64 or any(
            value not in "0123456789abcdef" for value in self.artifact_sha256
        ):
            raise StructuralSchedulerError("observation artifact hash is invalid")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "cell": list(self.cell),
            "loss": float(self.loss),
            "process_cost_s": float(self.process_cost_s),
            "artifact_sha256": self.artifact_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LiveObservation":
        cell = value.get("cell")
        if not isinstance(cell, list) or len(cell) != 2:
            raise StructuralSchedulerError("stored observation cell is invalid")
        item = cls(
            cell=(str(cell[0]), str(cell[1])),
            loss=float(value["loss"]),
            process_cost_s=float(value["process_cost_s"]),
            artifact_sha256=str(value["artifact_sha256"]),
        )
        item.validate()
        return item


@dataclass(frozen=True)
class StructuralDecision:
    action: str
    target_cell: Cell | None
    stop_reason: str | None
    phase: str
    diagnostics: dict[str, Any]

    def validate(self) -> None:
        if self.action not in {"evaluate", "stop"}:
            raise StructuralSchedulerError("decision action is invalid")
        if self.action == "evaluate":
            if self.target_cell is None or self.stop_reason is not None:
                raise StructuralSchedulerError("evaluate decision fields are inconsistent")
        elif self.target_cell is not None or not self.stop_reason:
            raise StructuralSchedulerError("stop decision fields are inconsistent")
        if self.phase not in {"cross", "interaction", "terminal"}:
            raise StructuralSchedulerError("decision phase is invalid")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "action": self.action,
            "target_cell": list(self.target_cell) if self.target_cell else None,
            "stop_reason": self.stop_reason,
            "phase": self.phase,
            "diagnostics": self.diagnostics,
        }


class StructuralSchedulerV2:
    def __init__(
        self,
        *,
        algorithms: Sequence[str],
        data_states: Sequence[str],
        anchor_algorithm: str,
        baseline_data: str,
        external_data_states: Sequence[str],
        interaction_tolerance: float,
        target_regret: float,
        min_interaction_probes: int,
        max_interaction_probes: int,
        external_risk_multiplier: float,
    ) -> None:
        self.algorithms = tuple(map(str, algorithms))
        self.data_states = tuple(map(str, data_states))
        self.anchor_algorithm = str(anchor_algorithm)
        self.baseline_data = str(baseline_data)
        self.external_data_states = frozenset(map(str, external_data_states))
        self.interaction_tolerance = float(interaction_tolerance)
        self.target_regret = float(target_regret)
        self.min_interaction_probes = int(min_interaction_probes)
        self.max_interaction_probes = int(max_interaction_probes)
        self.external_risk_multiplier = float(external_risk_multiplier)
        self._validate_config()
        root = (self.anchor_algorithm, self.baseline_data)
        self.cross = (
            root,
            *(
                (algorithm, self.baseline_data)
                for algorithm in self.algorithms
                if algorithm != self.anchor_algorithm
            ),
            *(
                (self.anchor_algorithm, data_state)
                for data_state in self.data_states
                if data_state != self.baseline_data
            ),
        )
        self.cells = tuple(
            (algorithm, data_state)
            for algorithm in self.algorithms
            for data_state in self.data_states
        )
        self._cell_rank = {cell: index for index, cell in enumerate(self.cells)}

    def _validate_config(self) -> None:
        if not self.algorithms or len(set(self.algorithms)) != len(self.algorithms):
            raise StructuralSchedulerError("algorithms must be nonempty and unique")
        if not self.data_states or len(set(self.data_states)) != len(self.data_states):
            raise StructuralSchedulerError("data states must be nonempty and unique")
        if self.anchor_algorithm not in self.algorithms or self.baseline_data not in self.data_states:
            raise StructuralSchedulerError("anchor/baseline is absent from the lattice")
        if not self.external_data_states <= set(self.data_states):
            raise StructuralSchedulerError("external risk state is absent from data states")
        if self.interaction_tolerance <= 0.0 or self.target_regret < 0.0:
            raise StructuralSchedulerError("scheduler tolerances are invalid")
        if not 1 <= self.min_interaction_probes <= self.max_interaction_probes:
            raise StructuralSchedulerError("interaction probe limits are invalid")
        cross_count = len(self.algorithms) + len(self.data_states) - 1
        if self.max_interaction_probes >= len(self.algorithms) * len(self.data_states) - cross_count:
            raise StructuralSchedulerError("probe cap must leave at least one oracle-only cell")
        if self.external_risk_multiplier < 1.0:
            raise StructuralSchedulerError("external risk multiplier must be at least one")

    def config_dict(self) -> dict[str, Any]:
        return {
            "algorithms": list(self.algorithms),
            "data_states": list(self.data_states),
            "anchor_algorithm": self.anchor_algorithm,
            "baseline_data": self.baseline_data,
            "external_data_states": sorted(self.external_data_states),
            "interaction_tolerance": self.interaction_tolerance,
            "target_regret": self.target_regret,
            "min_interaction_probes": self.min_interaction_probes,
            "max_interaction_probes": self.max_interaction_probes,
            "external_risk_multiplier": self.external_risk_multiplier,
        }

    @property
    def config_sha256(self) -> str:
        return stable_json_hash(self.config_dict())

    def _validated_history(
        self, history: Sequence[LiveObservation]
    ) -> tuple[dict[Cell, LiveObservation], list[Cell]]:
        by_cell: dict[Cell, LiveObservation] = {}
        order: list[Cell] = []
        for observation in history:
            observation.validate()
            if observation.cell not in self._cell_rank:
                raise StructuralSchedulerError(f"observation is outside lattice: {observation.cell}")
            if observation.cell in by_cell:
                raise StructuralSchedulerError("scheduler history repeats a cell")
            by_cell[observation.cell] = observation
            order.append(observation.cell)
        expected_prefix = list(self.cross[: min(len(order), len(self.cross))])
        if order[: len(expected_prefix)] != expected_prefix:
            raise StructuralSchedulerError("live history violates the frozen cross order")
        return by_cell, order

    def additive_predictions(
        self, observations: Mapping[Cell, LiveObservation]
    ) -> dict[Cell, float]:
        missing = [cell for cell in self.cross if cell not in observations]
        if missing:
            raise StructuralSchedulerError("additive completion requires the full cross")
        root = observations[(self.anchor_algorithm, self.baseline_data)].loss
        return {
            (algorithm, data_state): float(
                observations[(algorithm, self.baseline_data)].loss
                + observations[(self.anchor_algorithm, data_state)].loss
                - root
            )
            for algorithm in self.algorithms
            for data_state in self.data_states
        }

    def _risk_multiplier(self, cell: Cell) -> float:
        return (
            self.external_risk_multiplier
            if cell[1] in self.external_data_states
            else 1.0
        )

    def decide(self, history: Sequence[LiveObservation]) -> StructuralDecision:
        observations, order = self._validated_history(history)
        if len(order) < len(self.cross):
            target = self.cross[len(order)]
            return StructuralDecision(
                action="evaluate",
                target_cell=target,
                stop_reason=None,
                phase="cross",
                diagnostics={
                    "cross_index": len(order),
                    "cross_size": len(self.cross),
                    "scheduler_config_sha256": self.config_sha256,
                },
            )

        predictions = self.additive_predictions(observations)
        probe_cells = order[len(self.cross) :]
        residuals = {
            f"{cell[0]}__{cell[1]}": float(observations[cell].loss - predictions[cell])
            for cell in probe_cells
        }
        remaining = [cell for cell in self.cells if cell not in observations]
        best_observed = min(value.loss for value in observations.values())
        best_observed_cell = min(
            observations,
            key=lambda cell: (observations[cell].loss, self._cell_rank[cell]),
        )
        lower_bounds = {
            cell: float(
                predictions[cell]
                - self.interaction_tolerance * self._risk_multiplier(cell)
            )
            for cell in remaining
        }
        best_remaining_lower = min(lower_bounds.values()) if lower_bounds else None
        max_abs_residual = max((abs(value) for value in residuals.values()), default=0.0)
        diagnostics = {
            "scheduler_config_sha256": self.config_sha256,
            "cross_size": len(self.cross),
            "interaction_probe_count": len(probe_cells),
            "interaction_residuals": residuals,
            "max_abs_interaction_residual": float(max_abs_residual),
            "best_observed_cell": list(best_observed_cell),
            "best_observed_loss": float(best_observed),
            "best_remaining_lower_bound": best_remaining_lower,
            "remaining_cell_count": len(remaining),
        }
        if not remaining:
            return StructuralDecision(
                action="stop",
                target_cell=None,
                stop_reason="lattice_exhausted",
                phase="terminal",
                diagnostics=diagnostics,
            )
        if len(probe_cells) >= self.min_interaction_probes:
            residual_condition = max_abs_residual <= self.interaction_tolerance
            regret_condition = bool(
                best_remaining_lower is not None
                and best_remaining_lower >= best_observed - self.target_regret
            )
            diagnostics["early_stop_residual_condition"] = residual_condition
            diagnostics["early_stop_regret_condition"] = regret_condition
            if residual_condition and regret_condition:
                return StructuralDecision(
                    action="stop",
                    target_cell=None,
                    stop_reason="bounded_additive_completion",
                    phase="terminal",
                    diagnostics=diagnostics,
                )
        if len(probe_cells) >= self.max_interaction_probes:
            return StructuralDecision(
                action="stop",
                target_cell=None,
                stop_reason="interaction_probe_cap",
                phase="terminal",
                diagnostics=diagnostics,
            )
        target = min(
            remaining,
            key=lambda cell: (
                lower_bounds[cell],
                predictions[cell],
                self._cell_rank[cell],
            ),
        )
        diagnostics["selected_predicted_loss"] = float(predictions[target])
        diagnostics["selected_lower_bound"] = float(lower_bounds[target])
        diagnostics["selected_risk_multiplier"] = float(self._risk_multiplier(target))
        return StructuralDecision(
            action="evaluate",
            target_cell=target,
            stop_reason=None,
            phase="interaction",
            diagnostics=diagnostics,
        )


class LiveDecisionLedger:
    """Append-only, hash-chained decision/observation ledger with crash-safe resume."""

    def __init__(self, path: Path, scheduler_config_sha256: str) -> None:
        self.path = path
        self.scheduler_config_sha256 = scheduler_config_sha256

    @staticmethod
    def _canonical(value: Any) -> bytes:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        parent: str | None = None
        for index, line in enumerate(self.path.read_text(encoding="utf-8").splitlines()):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise StructuralSchedulerError(f"ledger line {index} is invalid JSON") from exc
            event_sha = record.pop("event_sha256", None)
            if record.get("sequence") != index:
                raise StructuralSchedulerError("ledger sequence is not contiguous")
            if record.get("parent_event_sha256") != parent:
                raise StructuralSchedulerError("ledger hash chain is broken")
            if record.get("scheduler_config_sha256") != self.scheduler_config_sha256:
                raise StructuralSchedulerError("ledger belongs to a different scheduler config")
            computed = hashlib.sha256(self._canonical(record)).hexdigest()
            if event_sha != computed:
                raise StructuralSchedulerError("ledger event content hash mismatch")
            record["event_sha256"] = event_sha
            records.append(record)
            parent = event_sha
        self._validate_alternation(records)
        return records

    @staticmethod
    def _validate_alternation(records: Sequence[Mapping[str, Any]]) -> None:
        expect = "decision"
        terminal = False
        for record in records:
            if terminal:
                raise StructuralSchedulerError("ledger contains events after terminal decision")
            if record.get("event_type") != expect:
                raise StructuralSchedulerError("ledger decision/observation order is invalid")
            if expect == "decision":
                decision = record.get("decision")
                if not isinstance(decision, dict):
                    raise StructuralSchedulerError("ledger decision payload is missing")
                if decision.get("action") == "stop":
                    terminal = True
                elif decision.get("action") != "evaluate":
                    raise StructuralSchedulerError("ledger decision action is invalid")
                expect = "observation"
            else:
                expect = "decision"
        if terminal and expect != "observation":
            raise StructuralSchedulerError("terminal ledger state is invalid")

    def append(self, event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        records = self.read()
        parent = records[-1]["event_sha256"] if records else None
        record: dict[str, Any] = {
            "schema_version": 1,
            "sequence": len(records),
            "event_type": event_type,
            "scheduler_config_sha256": self.scheduler_config_sha256,
            "parent_event_sha256": parent,
            **dict(payload),
        }
        event_sha = hashlib.sha256(self._canonical(record)).hexdigest()
        encoded = self._canonical({**record, "event_sha256": event_sha}) + b"\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            self.path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            os.write(descriptor, encoded)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        checked = self.read()
        if checked[-1]["event_sha256"] != event_sha:
            raise StructuralSchedulerError("ledger append verification failed")
        return checked[-1]

    def audit(self) -> dict[str, Any]:
        records = self.read()
        return {
            "path": str(self.path),
            "event_count": len(records),
            "terminal_event_sha256": records[-1]["event_sha256"] if records else None,
            "file_sha256": (
                hashlib.sha256(self.path.read_bytes()).hexdigest()
                if self.path.exists()
                else None
            ),
        }


def _history_from_events(records: Sequence[Mapping[str, Any]]) -> list[LiveObservation]:
    return [
        LiveObservation.from_dict(record["observation"])
        for record in records
        if record.get("event_type") == "observation"
    ]


def run_live_trajectory(
    *,
    scheduler: StructuralSchedulerV2,
    evaluator: Callable[[Cell], LiveObservation],
    ledger: LiveDecisionLedger,
) -> tuple[list[LiveObservation], StructuralDecision]:
    while True:
        records = ledger.read()
        history = _history_from_events(records)
        if records and records[-1]["event_type"] == "decision":
            stored = records[-1]["decision"]
            if stored.get("action") == "stop":
                return history, StructuralDecision(
                    action="stop",
                    target_cell=None,
                    stop_reason=str(stored["stop_reason"]),
                    phase=str(stored["phase"]),
                    diagnostics=dict(stored["diagnostics"]),
                )
            target_raw = stored.get("target_cell")
            if not isinstance(target_raw, list) or len(target_raw) != 2:
                raise StructuralSchedulerError("pending ledger target is invalid")
            target = (str(target_raw[0]), str(target_raw[1]))
            expected = scheduler.decide(history)
            if expected.to_dict() != stored:
                raise StructuralSchedulerError("pending decision is not reproducible")
            observation = evaluator(target)
            if observation.cell != target:
                raise StructuralSchedulerError("evaluator returned the wrong cell")
            ledger.append("observation", {"observation": observation.to_dict()})
            continue

        decision = scheduler.decide(history)
        ledger.append("decision", {"decision": decision.to_dict()})
        if decision.action == "stop":
            return history, decision
