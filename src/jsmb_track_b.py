#!/usr/bin/env python3
"""Sealed, replayable policy benchmark for JSMB Track B.

The broker owns the complete score matrix but exposes only immutable cost
quotes and outcomes for cells that a policy has already purchased.  A policy
must close its run before the exhaustive matrix can be revealed.  Decisions,
purchases, closure, and reveal are written to a deterministic hash-chained
ledger so an interrupted run can resume without changing its trajectory.

Loss is the canonical optimization direction: lower is better.  Callers that
start from a higher-is-better competition metric must direction-normalize it
before constructing :class:`CellRecord` objects.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

import numpy as np


SCHEMA_VERSION = 1
Cell = tuple[str, str]
EXACT_TOLERANCE = 1e-12


class TrackBError(RuntimeError):
    """Base error for the sealed Track-B benchmark."""


class OracleAccessError(TrackBError):
    """Raised when exhaustive outcomes are requested before run closure."""


class BudgetViolation(TrackBError):
    """Raised when a policy attempts a cell outside its frozen budget."""


class LedgerIntegrityError(TrackBError):
    """Raised when a decision ledger is malformed or has been modified."""


class PolicyViolation(TrackBError):
    """Raised when a policy proposes an illegal or non-progressing action."""


def canonical_json(value: Any) -> bytes:
    """Return the one canonical byte representation used by every hash."""

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TrackBError("value is not canonical-JSON serializable") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _finite(value: float, name: str, *, positive: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        raise TrackBError(f"{name} must be {qualifier}")
    return result


def canonical_cell(value: Sequence[str] | Cell) -> Cell:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TrackBError("cell must contain exactly algorithm and data IDs")
    result = (str(value[0]), str(value[1]))
    for part in result:
        if not part or len(part) > 240 or any(ord(char) < 32 for char in part):
            raise TrackBError("cell IDs must be nonempty bounded text")
    return result


def _cell_list(cell: Cell | None) -> list[str] | None:
    return None if cell is None else [cell[0], cell[1]]


@dataclasses.dataclass(frozen=True)
class Budget:
    """Frozen policy ceiling.  All headline policies use 16 cells / 40 units."""

    max_cells: int = 16
    max_cost_units: float = 40.0

    def validate(self) -> None:
        if not isinstance(self.max_cells, int) or self.max_cells < 1:
            raise TrackBError("max_cells must be a positive integer")
        _finite(self.max_cost_units, "max_cost_units", positive=True)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "max_cells": self.max_cells,
            "max_cost_units": float(self.max_cost_units),
        }


DEFAULT_BUDGET = Budget(max_cells=16, max_cost_units=40.0)


@dataclasses.dataclass(frozen=True)
class CellRecord:
    """Canonical hidden result plus the public, predeclared purchase cost."""

    cell: Cell
    loss: float
    cost_units: float
    artifact_sha256: str
    record_sha256: str

    @classmethod
    def create(
        cls,
        cell: Sequence[str] | Cell,
        *,
        loss: float,
        cost_units: float,
        artifact_sha256: str | None = None,
    ) -> "CellRecord":
        canonical = canonical_cell(cell)
        loss_value = _finite(loss, "loss")
        cost_value = _finite(cost_units, "cost_units", positive=True)
        artifact = artifact_sha256 or stable_hash(
            {"cell": _cell_list(canonical), "loss": loss_value}
        )
        if not re.fullmatch(r"[0-9a-f]{64}", artifact):
            raise TrackBError("artifact_sha256 must be a lowercase SHA-256")
        payload = {
            "schema_version": SCHEMA_VERSION,
            "cell": _cell_list(canonical),
            "loss": loss_value,
            "cost_units": cost_value,
            "artifact_sha256": artifact,
        }
        return cls(
            cell=canonical,
            loss=loss_value,
            cost_units=cost_value,
            artifact_sha256=artifact,
            record_sha256=stable_hash(payload),
        )

    def validate(self) -> None:
        recreated = CellRecord.create(
            self.cell,
            loss=self.loss,
            cost_units=self.cost_units,
            artifact_sha256=self.artifact_sha256,
        )
        if recreated != self:
            raise TrackBError("cell record content hash is invalid")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": SCHEMA_VERSION,
            "cell": _cell_list(self.cell),
            "loss": self.loss,
            "cost_units": self.cost_units,
            "artifact_sha256": self.artifact_sha256,
            "record_sha256": self.record_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CellRecord":
        if value.get("schema_version") != SCHEMA_VERSION:
            raise TrackBError("cell record schema version is unsupported")
        result = cls(
            cell=canonical_cell(value["cell"]),
            loss=float(value["loss"]),
            cost_units=float(value["cost_units"]),
            artifact_sha256=str(value["artifact_sha256"]),
            record_sha256=str(value["record_sha256"]),
        )
        result.validate()
        return result


@dataclasses.dataclass(frozen=True)
class CostQuote:
    """The only per-cell information visible before a purchase."""

    cell: Cell
    cost_units: float
    quote_sha256: str

    @classmethod
    def create(cls, cell: Cell, cost_units: float) -> "CostQuote":
        canonical = canonical_cell(cell)
        cost = _finite(cost_units, "cost quote", positive=True)
        payload = {"cell": _cell_list(canonical), "cost_units": cost}
        return cls(canonical, cost, stable_hash(payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell": _cell_list(self.cell),
            "cost_units": self.cost_units,
            "quote_sha256": self.quote_sha256,
        }


@dataclasses.dataclass(frozen=True)
class PurchaseRecord:
    purchase_index: int
    cell: Cell
    loss: float
    cost_units: float
    cumulative_cost_units: float
    source_record_sha256: str
    purchase_sha256: str

    @classmethod
    def create(
        cls,
        *,
        purchase_index: int,
        source: CellRecord,
        cumulative_cost_units: float,
    ) -> "PurchaseRecord":
        if purchase_index < 0:
            raise TrackBError("purchase index must be nonnegative")
        cumulative = _finite(
            cumulative_cost_units, "cumulative cost", positive=True
        )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "purchase_index": purchase_index,
            "cell": _cell_list(source.cell),
            "loss": source.loss,
            "cost_units": source.cost_units,
            "cumulative_cost_units": cumulative,
            "source_record_sha256": source.record_sha256,
        }
        return cls(
            purchase_index=purchase_index,
            cell=source.cell,
            loss=source.loss,
            cost_units=source.cost_units,
            cumulative_cost_units=cumulative,
            source_record_sha256=source.record_sha256,
            purchase_sha256=stable_hash(payload),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "purchase_index": self.purchase_index,
            "cell": _cell_list(self.cell),
            "loss": self.loss,
            "cost_units": self.cost_units,
            "cumulative_cost_units": self.cumulative_cost_units,
            "source_record_sha256": self.source_record_sha256,
            "purchase_sha256": self.purchase_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PurchaseRecord":
        if value.get("schema_version") != SCHEMA_VERSION:
            raise LedgerIntegrityError("purchase schema version is unsupported")
        payload = {
            "schema_version": SCHEMA_VERSION,
            "purchase_index": int(value["purchase_index"]),
            "cell": value["cell"],
            "loss": float(value["loss"]),
            "cost_units": float(value["cost_units"]),
            "cumulative_cost_units": float(value["cumulative_cost_units"]),
            "source_record_sha256": str(value["source_record_sha256"]),
        }
        expected = stable_hash(payload)
        if expected != value.get("purchase_sha256"):
            raise LedgerIntegrityError("purchase content hash is invalid")
        return cls(
            purchase_index=payload["purchase_index"],
            cell=canonical_cell(payload["cell"]),
            loss=payload["loss"],
            cost_units=payload["cost_units"],
            cumulative_cost_units=payload["cumulative_cost_units"],
            source_record_sha256=payload["source_record_sha256"],
            purchase_sha256=expected,
        )


@dataclasses.dataclass(frozen=True)
class BrokerSnapshot:
    """Immutable policy view; no unpurchased loss exists in this object."""

    task_id: str
    run_id: str
    policy_name: str
    algorithms: tuple[str, ...]
    data_states: tuple[str, ...]
    anchor_algorithm: str
    baseline_data: str
    quotes: tuple[CostQuote, ...]
    observations: tuple[PurchaseRecord, ...]
    budget: Budget
    closed: bool

    @property
    def cells(self) -> tuple[Cell, ...]:
        return tuple(quote.cell for quote in self.quotes)

    @property
    def purchased_cells(self) -> frozenset[Cell]:
        return frozenset(record.cell for record in self.observations)

    @property
    def spent_cost_units(self) -> float:
        return (
            0.0
            if not self.observations
            else self.observations[-1].cumulative_cost_units
        )

    @property
    def remaining_cost_units(self) -> float:
        return self.budget.max_cost_units - self.spent_cost_units

    @property
    def remaining_cells(self) -> int:
        return self.budget.max_cells - len(self.observations)

    @property
    def observation_map(self) -> Mapping[Cell, PurchaseRecord]:
        return {record.cell: record for record in self.observations}

    @property
    def quote_map(self) -> Mapping[Cell, CostQuote]:
        return {quote.cell: quote for quote in self.quotes}

    def affordable(self, cell: Cell) -> bool:
        canonical = canonical_cell(cell)
        quote = self.quote_map.get(canonical)
        return bool(
            not self.closed
            and quote is not None
            and canonical not in self.purchased_cells
            and self.remaining_cells > 0
            # X is an oracle, not a live policy.  Reserve at least one hidden
            # cell even when the numerical budget could buy the whole matrix.
            and len(self.observations) + 1 < len(self.cells)
            and quote.cost_units <= self.remaining_cost_units + EXACT_TOLERANCE
        )

    def affordable_cells(self) -> tuple[Cell, ...]:
        return tuple(cell for cell in self.cells if self.affordable(cell))

    def to_policy_dict(self) -> dict[str, Any]:
        """Serializable proof of the exact information released to a policy."""

        return {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "policy_name": self.policy_name,
            "algorithms": list(self.algorithms),
            "data_states": list(self.data_states),
            "anchor_algorithm": self.anchor_algorithm,
            "baseline_data": self.baseline_data,
            "quotes": [quote.to_dict() for quote in self.quotes],
            "observations": [record.to_dict() for record in self.observations],
            "budget": self.budget.to_dict(),
            "closed": self.closed,
        }


@dataclasses.dataclass(frozen=True)
class OracleReveal:
    outcome_commitment: str
    records: tuple[CellRecord, ...]
    best_cell: Cell
    best_loss: float
    worst_loss: float
    reveal_sha256: str

    @classmethod
    def create(
        cls, records: Sequence[CellRecord], outcome_commitment: str
    ) -> "OracleReveal":
        ordered = tuple(records)
        if not ordered:
            raise TrackBError("cannot reveal an empty oracle")
        best = min(ordered, key=lambda record: (record.loss, record.cell))
        worst = max(record.loss for record in ordered)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "outcome_commitment": outcome_commitment,
            "records": [record.to_dict() for record in ordered],
            "best_cell": _cell_list(best.cell),
            "best_loss": best.loss,
            "worst_loss": worst,
        }
        return cls(
            outcome_commitment=outcome_commitment,
            records=ordered,
            best_cell=best.cell,
            best_loss=best.loss,
            worst_loss=worst,
            reveal_sha256=stable_hash(payload),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "outcome_commitment": self.outcome_commitment,
            "records": [record.to_dict() for record in self.records],
            "best_cell": _cell_list(self.best_cell),
            "best_loss": self.best_loss,
            "worst_loss": self.worst_loss,
            "reveal_sha256": self.reveal_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OracleReveal":
        if value.get("schema_version") != SCHEMA_VERSION:
            raise LedgerIntegrityError("oracle reveal schema version is unsupported")
        records = tuple(CellRecord.from_dict(item) for item in value["records"])
        result = cls.create(records, str(value["outcome_commitment"]))
        if result.reveal_sha256 != value.get("reveal_sha256"):
            raise LedgerIntegrityError("oracle reveal content hash is invalid")
        if result.best_cell != canonical_cell(value["best_cell"]):
            raise LedgerIntegrityError("oracle reveal best cell is invalid")
        if result.best_loss != float(value["best_loss"]):
            raise LedgerIntegrityError("oracle reveal best loss is invalid")
        if result.worst_loss != float(value["worst_loss"]):
            raise LedgerIntegrityError("oracle reveal worst loss is invalid")
        return result


class HashChainLedger:
    """Append-only deterministic JSONL ledger with a strict parent hash."""

    def __init__(self, path: Path, *, run_id: str, config_sha256: str) -> None:
        self.path = Path(path)
        self.run_id = str(run_id)
        self.config_sha256 = str(config_sha256)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events: list[dict[str, Any]] = []
        parent: str | None = None
        for sequence, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines()
        ):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(
                    f"ledger line {sequence} is invalid JSON"
                ) from exc
            event_hash = event.pop("event_sha256", None)
            if event.get("schema_version") != SCHEMA_VERSION:
                raise LedgerIntegrityError("ledger schema version is unsupported")
            if event.get("sequence") != sequence:
                raise LedgerIntegrityError("ledger sequence is not contiguous")
            if event.get("parent_event_sha256") != parent:
                raise LedgerIntegrityError("ledger parent hash chain is broken")
            if event.get("run_id") != self.run_id:
                raise LedgerIntegrityError("ledger belongs to a different run")
            if event.get("config_sha256") != self.config_sha256:
                raise LedgerIntegrityError("ledger configuration hash changed")
            computed = stable_hash(event)
            if computed != event_hash:
                raise LedgerIntegrityError("ledger event content hash is invalid")
            event["event_sha256"] = event_hash
            events.append(event)
            parent = event_hash
        return events

    def append(self, event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not re.fullmatch(r"[a-z_]+", event_type):
            raise TrackBError("event type is invalid")
        canonical_json(payload)
        events = self.read()
        event = {
            "schema_version": SCHEMA_VERSION,
            "sequence": len(events),
            "parent_event_sha256": (
                events[-1]["event_sha256"] if events else None
            ),
            "run_id": self.run_id,
            "config_sha256": self.config_sha256,
            "event_type": event_type,
            "payload": dict(payload),
        }
        event["event_sha256"] = stable_hash(event)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(event).decode("utf-8") + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return event

    def audit(self) -> dict[str, Any]:
        events = self.read()
        return {
            "event_count": len(events),
            "terminal_event_sha256": (
                events[-1]["event_sha256"] if events else None
            ),
            "event_types": [event["event_type"] for event in events],
        }


_NO_PENDING = object()


class SealedLookupBroker:
    """Own hidden outcomes and enforce decision-before-observation semantics."""

    def __init__(
        self,
        *,
        task_id: str,
        run_id: str,
        policy_name: str,
        algorithms: Sequence[str],
        data_states: Sequence[str],
        anchor_algorithm: str,
        baseline_data: str,
        records: Sequence[CellRecord],
        ledger_path: Path,
        budget: Budget = DEFAULT_BUDGET,
    ) -> None:
        self.task_id = str(task_id)
        self.run_id = str(run_id)
        self.policy_name = str(policy_name)
        self.algorithms = tuple(map(str, algorithms))
        self.data_states = tuple(map(str, data_states))
        self.anchor_algorithm = str(anchor_algorithm)
        self.baseline_data = str(baseline_data)
        self.budget = budget
        self._validate_identity()

        order = tuple(
            (algorithm, data)
            for algorithm in self.algorithms
            for data in self.data_states
        )
        by_cell: dict[Cell, CellRecord] = {}
        for record in records:
            record.validate()
            if record.cell in by_cell:
                raise TrackBError(f"duplicate hidden cell: {record.cell}")
            by_cell[record.cell] = record
        if set(by_cell) != set(order):
            missing = sorted(set(order) - set(by_cell))
            extra = sorted(set(by_cell) - set(order))
            raise TrackBError(
                f"hidden matrix must be complete; missing={missing}, extra={extra}"
            )
        if len(order) < 2:
            raise TrackBError("Track-B needs at least two cells to keep an oracle sealed")
        self._ordered_cells = order
        self._hidden = {cell: by_cell[cell] for cell in order}
        self._quotes = tuple(
            CostQuote.create(cell, self._hidden[cell].cost_units) for cell in order
        )
        self.outcome_commitment = stable_hash(
            [self._hidden[cell].to_dict() for cell in order]
        )
        config = {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "run_id": self.run_id,
            "policy_name": self.policy_name,
            "algorithms": list(self.algorithms),
            "data_states": list(self.data_states),
            "anchor_algorithm": self.anchor_algorithm,
            "baseline_data": self.baseline_data,
            "budget": self.budget.to_dict(),
            "quotes": [quote.to_dict() for quote in self._quotes],
            "outcome_commitment": self.outcome_commitment,
        }
        self.config_sha256 = stable_hash(config)
        self.ledger = HashChainLedger(
            ledger_path, run_id=self.run_id, config_sha256=self.config_sha256
        )
        self._purchases: list[PurchaseRecord] = []
        self._pending: object | Cell | None = _NO_PENDING
        self._closed = False
        self._selected_cell: Cell | None = None
        self._close_reason: str | None = None
        self._oracle: OracleReveal | None = None

        if not self.ledger.read():
            self.ledger.append("open", config)
        self._restore(config)

    def _validate_identity(self) -> None:
        for value, name in (
            (self.task_id, "task_id"),
            (self.run_id, "run_id"),
            (self.policy_name, "policy_name"),
        ):
            if not value or len(value) > 240:
                raise TrackBError(f"{name} must be bounded nonempty text")
        if not self.algorithms or len(set(self.algorithms)) != len(self.algorithms):
            raise TrackBError("algorithms must be nonempty and unique")
        if not self.data_states or len(set(self.data_states)) != len(self.data_states):
            raise TrackBError("data states must be nonempty and unique")
        if self.anchor_algorithm not in self.algorithms:
            raise TrackBError("anchor algorithm is absent")
        if self.baseline_data not in self.data_states:
            raise TrackBError("baseline data state is absent")
        self.budget.validate()

    def _snapshot_hash(self) -> str:
        return stable_hash(self.snapshot().to_policy_dict())

    def _best_purchased_cell(self) -> Cell:
        if not self._purchases:
            raise PolicyViolation("cannot select from an empty run")
        return min(self._purchases, key=lambda item: (item.loss, item.cell)).cell

    def _restore(self, expected_open: Mapping[str, Any]) -> None:
        events = self.ledger.read()
        if not events or events[0]["event_type"] != "open":
            raise LedgerIntegrityError("ledger must begin with an open event")
        if events[0]["payload"] != expected_open:
            raise LedgerIntegrityError("ledger open payload does not match inputs")
        for event in events[1:]:
            event_type, payload = event["event_type"], event["payload"]
            if self._oracle is not None:
                raise LedgerIntegrityError("events exist after oracle reveal")
            if event_type == "decision":
                if self._closed or self._pending is not _NO_PENDING:
                    raise LedgerIntegrityError("decision order is invalid")
                if payload.get("snapshot_sha256") != self._snapshot_hash():
                    raise LedgerIntegrityError("decision snapshot hash is invalid")
                selected = payload.get("selected_cell")
                self._pending = (
                    None if selected is None else canonical_cell(selected)
                )
                if self._pending is not None:
                    self._validate_purchase_candidate(self._pending)
            elif event_type == "purchase":
                if self._closed or not isinstance(self._pending, tuple):
                    raise LedgerIntegrityError("purchase has no pending decision")
                purchase = PurchaseRecord.from_dict(payload)
                if purchase.cell != self._pending:
                    raise LedgerIntegrityError("purchase differs from decision")
                source = self._hidden[purchase.cell]
                cumulative = (
                    purchase.cost_units
                    + (
                        self._purchases[-1].cumulative_cost_units
                        if self._purchases
                        else 0.0
                    )
                )
                expected = PurchaseRecord.create(
                    purchase_index=len(self._purchases),
                    source=source,
                    cumulative_cost_units=cumulative,
                )
                if purchase != expected:
                    raise LedgerIntegrityError("purchase does not match sealed outcome")
                self._purchases.append(purchase)
                self._pending = _NO_PENDING
            elif event_type == "close":
                if self._closed or self._pending is not None:
                    raise LedgerIntegrityError("close must follow a stop decision")
                selected = canonical_cell(payload["selected_cell"])
                if selected != self._best_purchased_cell():
                    raise LedgerIntegrityError("close did not select best purchased cell")
                self._selected_cell = selected
                self._close_reason = str(payload["reason"])
                self._closed = True
                self._pending = _NO_PENDING
            elif event_type == "oracle_reveal":
                if not self._closed:
                    raise LedgerIntegrityError("oracle was revealed before close")
                reveal = OracleReveal.from_dict(payload)
                expected = OracleReveal.create(
                    [self._hidden[cell] for cell in self._ordered_cells],
                    self.outcome_commitment,
                )
                if reveal != expected:
                    raise LedgerIntegrityError("oracle reveal differs from commitment")
                self._oracle = reveal
            elif event_type != "open":
                raise LedgerIntegrityError(f"unknown ledger event: {event_type}")
            else:
                raise LedgerIntegrityError("open event may occur only once")

    @property
    def purchases(self) -> tuple[PurchaseRecord, ...]:
        return tuple(self._purchases)

    @property
    def pending_decision(self) -> object | Cell | None:
        return self._pending

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def selected_cell(self) -> Cell | None:
        return self._selected_cell

    @property
    def close_reason(self) -> str | None:
        return self._close_reason

    @property
    def oracle(self) -> OracleReveal:
        if self._oracle is None:
            raise OracleAccessError("oracle is unavailable until close and reveal")
        return self._oracle

    def snapshot(self) -> BrokerSnapshot:
        return BrokerSnapshot(
            task_id=self.task_id,
            run_id=self.run_id,
            policy_name=self.policy_name,
            algorithms=self.algorithms,
            data_states=self.data_states,
            anchor_algorithm=self.anchor_algorithm,
            baseline_data=self.baseline_data,
            quotes=self._quotes,
            observations=tuple(self._purchases),
            budget=self.budget,
            closed=self._closed,
        )

    def _validate_purchase_candidate(self, cell: Cell) -> None:
        canonical = canonical_cell(cell)
        snapshot = self.snapshot()
        if canonical not in self._hidden:
            raise PolicyViolation(f"policy selected an unknown cell: {canonical}")
        if canonical in snapshot.purchased_cells:
            raise PolicyViolation(f"policy repeated a purchased cell: {canonical}")
        if len(self._purchases) + 1 >= len(self._hidden):
            raise OracleAccessError(
                "the final exhaustive cell is reserved for post-close oracle reveal"
            )
        if snapshot.remaining_cells <= 0:
            raise BudgetViolation(
                f"{self.budget.max_cells}-cell policy budget is exhausted"
            )
        cost = self._hidden[canonical].cost_units
        if cost > snapshot.remaining_cost_units + EXACT_TOLERANCE:
            raise BudgetViolation(
                f"{self.budget.max_cost_units:g}-unit policy budget would be exceeded by {canonical}"
            )

    def record_decision(
        self,
        selected_cell: Cell | None,
        *,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        if self._closed:
            raise PolicyViolation("cannot decide after close")
        if self._pending is not _NO_PENDING:
            raise PolicyViolation("a prior decision has not been executed")
        if selected_cell is None:
            if not self._purchases:
                raise PolicyViolation("a run cannot stop before purchasing any cell")
            canonical = None
        else:
            canonical = canonical_cell(selected_cell)
            self._validate_purchase_candidate(canonical)
        payload = {
            "policy_name": self.policy_name,
            "step": len(self._purchases),
            "snapshot_sha256": self._snapshot_hash(),
            "selected_cell": _cell_list(canonical),
            "diagnostics": dict(diagnostics or {}),
        }
        canonical_json(payload)
        self.ledger.append("decision", payload)
        self._pending = canonical

    def purchase_pending(self) -> PurchaseRecord:
        if self._closed:
            raise PolicyViolation("cannot purchase after close")
        if not isinstance(self._pending, tuple):
            raise PolicyViolation("purchase requires a pending cell decision")
        cell = canonical_cell(self._pending)
        self._validate_purchase_candidate(cell)
        source = self._hidden[cell]
        cumulative = source.cost_units + (
            self._purchases[-1].cumulative_cost_units
            if self._purchases
            else 0.0
        )
        purchase = PurchaseRecord.create(
            purchase_index=len(self._purchases),
            source=source,
            cumulative_cost_units=cumulative,
        )
        self.ledger.append("purchase", purchase.to_dict())
        self._purchases.append(purchase)
        self._pending = _NO_PENDING
        return purchase

    def close_pending(self, *, reason: str) -> Cell:
        if self._closed:
            return self._selected_cell  # type: ignore[return-value]
        if self._pending is not None:
            raise PolicyViolation("close requires a pending stop decision")
        if not reason or len(reason) > 240:
            raise PolicyViolation("close reason must be bounded nonempty text")
        selected = self._best_purchased_cell()
        selected_loss = self.snapshot().observation_map[selected].loss
        self.ledger.append(
            "close",
            {
                "selected_cell": _cell_list(selected),
                "selected_loss": selected_loss,
                "reason": reason,
                "purchased_cells": len(self._purchases),
                "spent_cost_units": self.snapshot().spent_cost_units,
            },
        )
        self._selected_cell = selected
        self._close_reason = reason
        self._closed = True
        self._pending = _NO_PENDING
        return selected

    def reveal_oracle(self) -> OracleReveal:
        if not self._closed:
            raise OracleAccessError("exhaustive oracle requires close-before-reveal")
        if self._oracle is not None:
            return self._oracle
        reveal = OracleReveal.create(
            [self._hidden[cell] for cell in self._ordered_cells],
            self.outcome_commitment,
        )
        self.ledger.append("oracle_reveal", reveal.to_dict())
        self._oracle = reveal
        return reveal


class TrackBPolicy(Protocol):
    name: str
    last_diagnostics: Mapping[str, Any]

    def choose(self, view: BrokerSnapshot) -> Cell | None: ...


class _PolicyBase:
    name = "BASE"

    def __init__(self) -> None:
        self.last_diagnostics: dict[str, Any] = {}

    def _return(
        self, cell: Cell | None, **diagnostics: Any
    ) -> Cell | None:
        self.last_diagnostics = diagnostics
        return cell


def _cell_order(view: BrokerSnapshot) -> dict[Cell, int]:
    return {cell: index for index, cell in enumerate(view.cells)}


def _root(view: BrokerSnapshot) -> Cell:
    return (view.anchor_algorithm, view.baseline_data)


def _cross(view: BrokerSnapshot) -> tuple[Cell, ...]:
    root = _root(view)
    return (
        root,
        *(
            (algorithm, view.baseline_data)
            for algorithm in view.algorithms
            if algorithm != view.anchor_algorithm
        ),
        *(
            (view.anchor_algorithm, data)
            for data in view.data_states
            if data != view.baseline_data
        ),
    )


def _interleaved_cross(view: BrokerSnapshot) -> tuple[Cell, ...]:
    model = [
        (algorithm, view.baseline_data)
        for algorithm in view.algorithms
        if algorithm != view.anchor_algorithm
    ]
    data = [
        (view.anchor_algorithm, state)
        for state in view.data_states
        if state != view.baseline_data
    ]
    cells: list[Cell] = [_root(view)]
    for index in range(max(len(model), len(data))):
        if index < len(model):
            cells.append(model[index])
        if index < len(data):
            cells.append(data[index])
    return tuple(cells)


def _first_affordable(
    view: BrokerSnapshot, candidates: Iterable[Cell]
) -> Cell | None:
    return next((cell for cell in candidates if view.affordable(cell)), None)


def _best_observed(view: BrokerSnapshot) -> PurchaseRecord:
    if not view.observations:
        raise PolicyViolation("policy needs at least one observation")
    order = _cell_order(view)
    return min(
        view.observations,
        key=lambda record: (record.loss, order[record.cell]),
    )


def _additive_predictions(view: BrokerSnapshot) -> dict[Cell, float]:
    observed = view.observation_map
    missing = [cell for cell in _cross(view) if cell not in observed]
    if missing:
        raise PolicyViolation("additive prediction requires the complete cross")
    root = observed[_root(view)].loss
    return {
        (algorithm, data): float(
            observed[(algorithm, view.baseline_data)].loss
            + observed[(view.anchor_algorithm, data)].loss
            - root
        )
        for algorithm in view.algorithms
        for data in view.data_states
    }


class SequentialPolicy(_PolicyBase):
    """Sweep models on D0, then sweep data on the best observed model."""

    name = "SEQ"

    def choose(self, view: BrokerSnapshot) -> Cell | None:
        root = _root(view)
        if not view.observations:
            return self._return(root, phase="root")
        baseline_sweep = [
            (algorithm, view.baseline_data) for algorithm in view.algorithms
        ]
        cell = _first_affordable(view, baseline_sweep)
        if cell is not None:
            return self._return(cell, phase="model_sweep")
        baseline_observed = [
            record
            for record in view.observations
            if record.cell[1] == view.baseline_data
        ]
        order = _cell_order(view)
        best_algorithm = min(
            baseline_observed,
            key=lambda record: (record.loss, order[record.cell]),
        ).cell[0]
        row_sweep = [(best_algorithm, data) for data in view.data_states]
        cell = _first_affordable(view, row_sweep)
        if cell is not None:
            return self._return(
                cell, phase="data_sweep", best_algorithm=best_algorithm
            )
        return self._return(None, phase="stop", best_algorithm=best_algorithm)


class NaiveAlternatingPolicy(_PolicyBase):
    """Alternate model and data moves, then greedily expand best-cell axes."""

    name = "NAIVE"

    def choose(self, view: BrokerSnapshot) -> Cell | None:
        if not view.observations:
            return self._return(_root(view), phase="root")
        cell = _first_affordable(view, _interleaved_cross(view))
        if cell is not None:
            return self._return(cell, phase="alternating_cross")
        best = _best_observed(view).cell
        last_axis = "data"
        if len(view.observations) >= 2:
            previous, latest = view.observations[-2].cell, view.observations[-1].cell
            last_axis = "model" if previous[1] == latest[1] else "data"
        preferred = "data" if last_axis == "model" else "model"
        row = [(best[0], data) for data in view.data_states]
        column = [(algorithm, best[1]) for algorithm in view.algorithms]
        candidates = row if preferred == "data" else column
        cell = _first_affordable(view, candidates)
        if cell is None:
            cell = _first_affordable(view, column if preferred == "data" else row)
        if cell is None:
            cell = _first_affordable(view, view.cells)
        return self._return(
            cell,
            phase="greedy_alternation" if cell is not None else "stop",
            best_observed_cell=_cell_list(best),
            preferred_axis=preferred,
        )


class RandomKPolicy(_PolicyBase):
    name = "RAND-k"

    def __init__(self, *, seed: int = 20260713, k: int = 16) -> None:
        super().__init__()
        if seed < 0 or k < 1:
            raise TrackBError("RAND-k seed/k are invalid")
        self.seed = int(seed)
        self.k = int(k)

    def choose(self, view: BrokerSnapshot) -> Cell | None:
        if len(view.observations) >= min(self.k, view.budget.max_cells):
            return self._return(None, phase="stop", k=self.k, seed=self.seed)
        cells = list(view.cells)
        derived = int(
            stable_hash([self.seed, view.task_id, view.policy_name])[:16], 16
        )
        random.Random(derived).shuffle(cells)
        cell = _first_affordable(view, cells)
        return self._return(
            cell,
            phase="random" if cell is not None else "stop",
            k=self.k,
            seed=self.seed,
            permutation_sha256=stable_hash([_cell_list(item) for item in cells]),
        )


class AdditiveCompletionPolicy(_PolicyBase):
    """Purchase A + D - 1 cross, then its single predicted-best cell."""

    name = "ADD"

    def choose(self, view: BrokerSnapshot) -> Cell | None:
        cell = _first_affordable(view, _cross(view))
        if cell is not None:
            return self._return(cell, phase="cross")
        predictions = _additive_predictions(view)
        probes = [cell for cell in view.purchased_cells if cell not in _cross(view)]
        if probes:
            return self._return(None, phase="stop", probes=len(probes))
        order = _cell_order(view)
        candidates = [cell for cell in view.cells if view.affordable(cell)]
        if not candidates:
            return self._return(None, phase="stop", probes=0)
        selected = min(candidates, key=lambda item: (predictions[item], order[item]))
        return self._return(
            selected,
            phase="predicted_best",
            predicted_loss=predictions[selected],
            prediction_sha256=stable_hash(
                {f"{a}::{d}": predictions[(a, d)] for a, d in view.cells}
            ),
        )


def _hamming(left: Cell, right: Cell) -> int:
    return int(left[0] != right[0]) + int(left[1] != right[1])


class CategoricalGPEIPolicy(_PolicyBase):
    """Categorical GP expected improvement per cost with a fixed fallback."""

    name = "GP-EI"

    def __init__(
        self,
        *,
        warmup: int = 4,
        length_scale: float = 1.0,
        noise: float = 1e-6,
        force_fallback: bool = False,
    ) -> None:
        super().__init__()
        if warmup < 1:
            raise TrackBError("GP warmup must be positive")
        self.warmup = int(warmup)
        self.length_scale = _finite(length_scale, "length scale", positive=True)
        self.noise = _finite(noise, "noise", positive=True)
        self.force_fallback = bool(force_fallback)

    def _fallback(
        self, view: BrokerSnapshot, candidates: Sequence[Cell], reason: str
    ) -> Cell:
        observed = tuple(record.cell for record in view.observations)
        order = _cell_order(view)
        quotes = view.quote_map
        selected = min(
            candidates,
            key=lambda cell: (
                -min((_hamming(cell, item) for item in observed), default=2),
                quotes[cell].cost_units,
                order[cell],
            ),
        )
        self.last_diagnostics = {
            "phase": "deterministic_fallback",
            "fallback": True,
            "fallback_reason": reason,
        }
        return selected

    def choose(self, view: BrokerSnapshot) -> Cell | None:
        if len(view.observations) < self.warmup:
            cell = _first_affordable(view, _interleaved_cross(view))
            if cell is None:
                return self._return(None, phase="stop", fallback=False)
            return self._return(cell, phase="warmup", fallback=False)
        candidates = [cell for cell in view.cells if view.affordable(cell)]
        if not candidates:
            return self._return(None, phase="stop", fallback=False)
        if self.force_fallback:
            return self._fallback(view, candidates, "forced_for_contract_test")

        observed_cells = [record.cell for record in view.observations]
        y = np.asarray([record.loss for record in view.observations], dtype=float)
        mean = float(np.mean(y))
        kernel = np.asarray(
            [
                [
                    math.exp(-_hamming(left, right) / self.length_scale)
                    for right in observed_cells
                ]
                for left in observed_cells
            ],
            dtype=float,
        )
        kernel += np.eye(len(observed_cells)) * self.noise
        try:
            alpha = np.linalg.solve(kernel, y - mean)
            solved = np.linalg.inv(kernel)
        except np.linalg.LinAlgError:
            return self._fallback(view, candidates, "singular_kernel")

        best = float(np.min(y))
        acquisition: dict[Cell, float] = {}
        posterior: dict[str, dict[str, float]] = {}
        for cell in candidates:
            vector = np.asarray(
                [
                    math.exp(-_hamming(cell, item) / self.length_scale)
                    for item in observed_cells
                ],
                dtype=float,
            )
            mu = float(mean + vector @ alpha)
            variance = max(
                float(1.0 + self.noise - vector @ solved @ vector), 0.0
            )
            sigma = math.sqrt(variance)
            improvement = best - mu
            if sigma <= 1e-14:
                expected_improvement = max(improvement, 0.0)
            else:
                z = improvement / sigma
                cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
                pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
                expected_improvement = improvement * cdf + sigma * pdf
            score = expected_improvement / view.quote_map[cell].cost_units
            if not math.isfinite(score):
                return self._fallback(view, candidates, "nonfinite_acquisition")
            acquisition[cell] = score
            posterior[f"{cell[0]}::{cell[1]}"] = {
                "mean": mu,
                "std": sigma,
                "ei_per_cost": score,
            }
        order = _cell_order(view)
        selected = min(
            candidates,
            key=lambda cell: (-acquisition[cell], order[cell]),
        )
        return self._return(
            selected,
            phase="gp_expected_improvement",
            fallback=False,
            acquisition_sha256=stable_hash(posterior),
            selected_ei_per_cost=acquisition[selected],
        )


class U3Policy(_PolicyBase):
    """Interaction-aware additive completion with cost-normalized probes."""

    name = "U3"

    def __init__(
        self,
        *,
        interaction_tolerance: float = 0.01,
        target_regret: float = 0.005,
        min_interaction_probes: int = 2,
        max_interaction_probes: int = 4,
        external_risk_multiplier: float = 1.5,
    ) -> None:
        super().__init__()
        self.interaction_tolerance = _finite(
            interaction_tolerance, "interaction tolerance", positive=True
        )
        self.target_regret = _finite(target_regret, "target regret")
        if self.target_regret < 0:
            raise TrackBError("target regret must be nonnegative")
        if not 1 <= min_interaction_probes <= max_interaction_probes:
            raise TrackBError("interaction probe limits are invalid")
        self.min_interaction_probes = int(min_interaction_probes)
        self.max_interaction_probes = int(max_interaction_probes)
        self.external_risk_multiplier = _finite(
            external_risk_multiplier, "external risk multiplier", positive=True
        )
        if self.external_risk_multiplier < 1.0:
            raise TrackBError("external risk multiplier must be at least one")

    @staticmethod
    def _external(cell: Cell) -> bool:
        lowered = cell[1].casefold()
        return any(marker in lowered for marker in ("external", "source", "augment"))

    def choose(self, view: BrokerSnapshot) -> Cell | None:
        cell = _first_affordable(view, _cross(view))
        if cell is not None:
            return self._return(cell, phase="cross")
        predictions = _additive_predictions(view)
        observed = view.observation_map
        cross = frozenset(_cross(view))
        probes = [cell for cell in view.cells if cell in observed and cell not in cross]
        residuals = {
            cell: observed[cell].loss - predictions[cell] for cell in probes
        }
        remaining = [cell for cell in view.cells if view.affordable(cell)]
        if not remaining or len(probes) >= self.max_interaction_probes:
            return self._return(
                None,
                phase="stop",
                stop_reason=(
                    "no_affordable_cells"
                    if not remaining
                    else "interaction_probe_cap"
                ),
                interaction_probes=len(probes),
            )
        residual_scale = max(
            self.interaction_tolerance,
            math.sqrt(
                sum(value * value for value in residuals.values())
                / max(len(residuals), 1)
            ),
        )
        best = min(record.loss for record in view.observations)
        lower_bounds = {
            cell: predictions[cell]
            - residual_scale
            * (
                self.external_risk_multiplier if self._external(cell) else 1.0
            )
            for cell in remaining
        }
        max_abs_residual = max(
            (abs(value) for value in residuals.values()), default=0.0
        )
        if len(probes) >= self.min_interaction_probes:
            safe_additive = max_abs_residual <= self.interaction_tolerance
            regret_bounded = min(lower_bounds.values()) >= best - self.target_regret
            if safe_additive and regret_bounded:
                return self._return(
                    None,
                    phase="stop",
                    stop_reason="bounded_additive_completion",
                    interaction_probes=len(probes),
                    max_abs_residual=max_abs_residual,
                )
        acquisition = {
            cell: max(0.0, best - lower_bounds[cell])
            / view.quote_map[cell].cost_units
            for cell in remaining
        }
        order = _cell_order(view)
        selected = min(
            remaining,
            key=lambda cell: (
                -acquisition[cell],
                lower_bounds[cell],
                view.quote_map[cell].cost_units,
                order[cell],
            ),
        )
        return self._return(
            selected,
            phase="interaction_probe",
            interaction_probes=len(probes),
            residual_scale=residual_scale,
            max_abs_residual=max_abs_residual,
            selected_lower_bound=lower_bounds[selected],
            selected_gain_per_cost=acquisition[selected],
            completion_sha256=stable_hash(
                {
                    f"{cell[0]}::{cell[1]}": {
                        "prediction": predictions[cell],
                        "lower_bound": lower_bounds[cell],
                    }
                    for cell in remaining
                }
            ),
        )


@dataclasses.dataclass(frozen=True)
class PolicyMetrics:
    task_id: str
    run_id: str
    policy_name: str
    selected_cell: Cell
    selected_loss: float
    oracle_cell: Cell
    oracle_loss: float
    raw_regret: float
    normalized_regret: float
    regret_cell_area: float
    epsilon_best: bool
    exact_best: bool
    cells_purchased: int
    cost_units_spent: float
    max_cells: int
    max_cost_units: float
    close_reason: str
    ledger_terminal_sha256: str

    def to_dict(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["selected_cell"] = _cell_list(self.selected_cell)
        value["oracle_cell"] = _cell_list(self.oracle_cell)
        return value


@dataclasses.dataclass(frozen=True)
class PolicyRun:
    metrics: PolicyMetrics
    purchases: tuple[PurchaseRecord, ...]
    oracle: OracleReveal


def _trajectory_metrics(
    purchases: Sequence[PurchaseRecord],
    reveal: OracleReveal,
    budget: Budget,
    *,
    epsilon_normalized: float,
) -> tuple[float, float, bool, bool, Cell, float]:
    if not purchases:
        raise TrackBError("a policy run must purchase at least one cell")
    score_range = reveal.worst_loss - reveal.best_loss
    selected = min(purchases, key=lambda item: (item.loss, item.cell))
    raw_regret = max(0.0, selected.loss - reveal.best_loss)
    normalized = 0.0 if score_range <= EXACT_TOLERANCE else raw_regret / score_range

    previous_cell_count = 0
    previous_regret = 0.0 if score_range <= EXACT_TOLERANCE else 1.0
    best_so_far = math.inf
    area = 0.0
    for cell_count, purchase in enumerate(purchases, 1):
        area += previous_regret * (
            cell_count - previous_cell_count
        ) / budget.max_cells
        best_so_far = min(best_so_far, purchase.loss)
        previous_regret = (
            0.0
            if score_range <= EXACT_TOLERANCE
            else max(0.0, best_so_far - reveal.best_loss) / score_range
        )
        previous_cell_count = cell_count
    area += previous_regret * max(
        0, budget.max_cells - previous_cell_count
    ) / budget.max_cells
    exact = raw_regret <= EXACT_TOLERANCE
    epsilon = normalized <= epsilon_normalized + EXACT_TOLERANCE
    return raw_regret, normalized, epsilon, exact, selected.cell, selected.loss


def _finish_run(
    broker: SealedLookupBroker,
    *,
    epsilon_normalized: float,
) -> PolicyRun:
    reveal = broker.oracle
    raw, normalized, epsilon, exact, selected_cell, selected_loss = (
        _trajectory_metrics(
            broker.purchases,
            reveal,
            broker.budget,
            epsilon_normalized=epsilon_normalized,
        )
    )
    # Recompute the preregistered regret-cell area once here to keep the
    # public tuple explicit. Physical Track-B quotes are all one fixed unit,
    # so this is not presented as a measured compute-cost integral.
    score_range = reveal.worst_loss - reveal.best_loss
    previous_cell_count = 0
    previous_regret = 0.0 if score_range <= EXACT_TOLERANCE else 1.0
    best_so_far = math.inf
    regret_cell_area = 0.0
    for cell_count, purchase in enumerate(broker.purchases, 1):
        regret_cell_area += previous_regret * (
            cell_count - previous_cell_count
        ) / broker.budget.max_cells
        best_so_far = min(best_so_far, purchase.loss)
        previous_regret = (
            0.0
            if score_range <= EXACT_TOLERANCE
            else max(0.0, best_so_far - reveal.best_loss) / score_range
        )
        previous_cell_count = cell_count
    regret_cell_area += previous_regret * max(
        0, broker.budget.max_cells - previous_cell_count
    ) / broker.budget.max_cells
    audit = broker.ledger.audit()
    metrics = PolicyMetrics(
        task_id=broker.task_id,
        run_id=broker.run_id,
        policy_name=broker.policy_name,
        selected_cell=selected_cell,
        selected_loss=selected_loss,
        oracle_cell=reveal.best_cell,
        oracle_loss=reveal.best_loss,
        raw_regret=raw,
        normalized_regret=normalized,
        regret_cell_area=regret_cell_area,
        epsilon_best=epsilon,
        exact_best=exact,
        cells_purchased=len(broker.purchases),
        cost_units_spent=broker.snapshot().spent_cost_units,
        max_cells=broker.budget.max_cells,
        max_cost_units=broker.budget.max_cost_units,
        close_reason=broker.close_reason or "unknown",
        ledger_terminal_sha256=audit["terminal_event_sha256"],
    )
    return PolicyRun(metrics=metrics, purchases=broker.purchases, oracle=reveal)


def run_policy(
    policy: TrackBPolicy,
    broker: SealedLookupBroker,
    *,
    epsilon_normalized: float = 0.01,
) -> PolicyRun:
    """Run or resume one sealed policy trajectory, then reveal after close."""

    if policy.name != broker.policy_name:
        raise PolicyViolation("policy name does not match sealed broker")
    if not 0.0 <= epsilon_normalized <= 1.0:
        raise TrackBError("epsilon_normalized must be in [0, 1]")
    while not broker.closed:
        pending = broker.pending_decision
        if isinstance(pending, tuple):
            broker.purchase_pending()
            continue
        if pending is None:
            reason = (
                "budget_exhausted"
                if not broker.snapshot().affordable_cells()
                else "policy_stop"
            )
            broker.close_pending(reason=reason)
            continue
        view = broker.snapshot()
        selected = policy.choose(view)
        broker.record_decision(
            selected, diagnostics=dict(policy.last_diagnostics)
        )
    broker.reveal_oracle()
    return _finish_run(broker, epsilon_normalized=epsilon_normalized)


def default_policies(*, random_seed: int = 20260713) -> tuple[TrackBPolicy, ...]:
    return (
        SequentialPolicy(),
        NaiveAlternatingPolicy(),
        RandomKPolicy(seed=random_seed),
        AdditiveCompletionPolicy(),
        CategoricalGPEIPolicy(),
        U3Policy(),
    )


def benchmark_policies(
    *,
    task_id: str,
    records: Sequence[CellRecord],
    algorithms: Sequence[str],
    data_states: Sequence[str],
    anchor_algorithm: str,
    baseline_data: str,
    ledger_directory: Path,
    policies: Sequence[TrackBPolicy] | None = None,
    budget: Budget = DEFAULT_BUDGET,
    epsilon_normalized: float = 0.01,
) -> tuple[PolicyRun, ...]:
    """Run policies with one identical frozen budget and hidden matrix."""

    budget.validate()
    chosen = tuple(policies or default_policies())
    if len({policy.name for policy in chosen}) != len(chosen):
        raise TrackBError("policy names must be unique")
    directory = Path(ledger_directory)
    directory.mkdir(parents=True, exist_ok=True)
    runs: list[PolicyRun] = []
    for policy in chosen:
        slug = re.sub(r"[^a-z0-9]+", "-", policy.name.casefold()).strip("-")
        broker = SealedLookupBroker(
            task_id=task_id,
            run_id=f"{task_id}--{slug}",
            policy_name=policy.name,
            algorithms=algorithms,
            data_states=data_states,
            anchor_algorithm=anchor_algorithm,
            baseline_data=baseline_data,
            records=records,
            ledger_path=directory / f"{slug}.jsonl",
            budget=budget,
        )
        runs.append(
            run_policy(
                policy, broker, epsilon_normalized=epsilon_normalized
            )
        )
    ceilings = {(run.metrics.max_cells, run.metrics.max_cost_units) for run in runs}
    if ceilings != {(budget.max_cells, float(budget.max_cost_units))}:
        raise TrackBError("policy budget ceilings are not equal")
    return tuple(runs)


def deterministic_random_replay(
    records: Sequence[CellRecord],
    *,
    budget: Budget = DEFAULT_BUDGET,
    n_replays: int = 10_000,
    seed: int = 20260713,
    epsilon_normalized: float = 0.01,
    purchase_count: int | None = None,
) -> dict[str, Any]:
    """Offline 10k count-matched RAND-k replay of a sealed trajectory."""

    if n_replays < 1 or seed < 0:
        raise TrackBError("replay count/seed are invalid")
    budget.validate()
    target_count = budget.max_cells if purchase_count is None else purchase_count
    if (
        isinstance(target_count, bool)
        or not isinstance(target_count, int)
        or not 1 <= target_count <= budget.max_cells
    ):
        raise TrackBError("random replay purchase_count must be within the cell budget")
    ordered = tuple(sorted(records, key=lambda record: record.cell))
    if not ordered:
        raise TrackBError("random replay requires records")
    for record in ordered:
        record.validate()
    if len({record.cell for record in ordered}) != len(ordered):
        raise TrackBError("random replay records contain duplicate cells")
    reveal = OracleReveal.create(
        ordered, stable_hash([record.to_dict() for record in ordered])
    )
    rng = random.Random(seed)
    regrets: list[float] = []
    regret_cell_areas: list[float] = []
    exacts: list[float] = []
    epsilons: list[float] = []
    cells_used: list[float] = []
    costs_used: list[float] = []
    for _ in range(n_replays):
        permutation = list(ordered)
        rng.shuffle(permutation)
        purchases: list[PurchaseRecord] = []
        spent = 0.0
        for source in permutation:
            if len(purchases) >= target_count:
                break
            if spent + source.cost_units > budget.max_cost_units + EXACT_TOLERANCE:
                continue
            spent += source.cost_units
            purchases.append(
                PurchaseRecord.create(
                    purchase_index=len(purchases),
                    source=source,
                    cumulative_cost_units=spent,
                )
            )
        if len(purchases) != target_count:
            raise TrackBError("random replay cannot satisfy the exact matched purchase count")
        raw, normalized, epsilon, exact, _, _ = _trajectory_metrics(
            purchases,
            reveal,
            budget,
            epsilon_normalized=epsilon_normalized,
        )
        del raw
        score_range = reveal.worst_loss - reveal.best_loss
        previous_cell_count = 0
        previous_regret = 0.0 if score_range <= EXACT_TOLERANCE else 1.0
        best_so_far = math.inf
        area = 0.0
        for cell_count, purchase in enumerate(purchases, 1):
            area += previous_regret * (
                cell_count - previous_cell_count
            ) / budget.max_cells
            best_so_far = min(best_so_far, purchase.loss)
            previous_regret = (
                0.0
                if score_range <= EXACT_TOLERANCE
                else max(0.0, best_so_far - reveal.best_loss) / score_range
            )
            previous_cell_count = cell_count
        area += previous_regret * max(
            0, budget.max_cells - previous_cell_count
        ) / budget.max_cells
        regrets.append(normalized)
        regret_cell_areas.append(area)
        exacts.append(float(exact))
        epsilons.append(float(epsilon))
        cells_used.append(float(len(purchases)))
        costs_used.append(spent)

    def describe(values: Sequence[float]) -> dict[str, float]:
        array = np.asarray(values, dtype=float)
        return {
            "mean": float(np.mean(array)),
            "median": float(np.median(array)),
            "q025": float(np.quantile(array, 0.025)),
            "q975": float(np.quantile(array, 0.975)),
        }

    identity = stable_hash(
        {
            "normalized_regret": regrets,
            "regret_cell_area": regret_cell_areas,
            "exact": exacts,
            "epsilon": epsilons,
            "cells": cells_used,
            "cost": costs_used,
        }
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "policy": "RAND-k",
        "n_replays": n_replays,
        "seed": seed,
        "budget": budget.to_dict(),
        "matched_purchase_count": target_count,
        "efficiency_axis": "purchased_cells",
        "epsilon_normalized": epsilon_normalized,
        "exact_best_rate": float(np.mean(exacts)),
        "epsilon_best_rate": float(np.mean(epsilons)),
        "normalized_regret": describe(regrets),
        "regret_cell_area": describe(regret_cell_areas),
        "cells_purchased": describe(cells_used),
        "cost_units_spent": describe(costs_used),
        "replay_identity_sha256": identity,
    }


def aggregate_win_tie_loss(
    metrics: Sequence[PolicyMetrics],
    *,
    challenger: str,
    baseline: str,
    metric: str = "normalized_regret",
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Compute task-level W/T/L using the mean metric across available seeds."""

    if metric not in {
        "normalized_regret",
        "regret_cell_area",
        "cost_units_spent",
    }:
        raise TrackBError("win/tie/loss metric is unsupported")
    if tolerance < 0:
        raise TrackBError("win/tie/loss tolerance must be nonnegative")
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for item in metrics:
        grouped[(item.task_id, item.policy_name)].append(float(getattr(item, metric)))
    tasks = sorted(
        task
        for task in {item.task_id for item in metrics}
        if (task, challenger) in grouped and (task, baseline) in grouped
    )
    outcomes: dict[str, str] = {}
    for task in tasks:
        left = float(np.mean(grouped[(task, challenger)]))
        right = float(np.mean(grouped[(task, baseline)]))
        if left < right - tolerance:
            outcomes[task] = "win"
        elif left > right + tolerance:
            outcomes[task] = "loss"
        else:
            outcomes[task] = "tie"
    return {
        "challenger": challenger,
        "baseline": baseline,
        "metric": metric,
        "tolerance": tolerance,
        "tasks_compared": len(tasks),
        "wins": sum(value == "win" for value in outcomes.values()),
        "ties": sum(value == "tie" for value in outcomes.values()),
        "losses": sum(value == "loss" for value in outcomes.values()),
        "task_outcomes": outcomes,
    }


__all__ = [
    "AdditiveCompletionPolicy",
    "Budget",
    "BudgetViolation",
    "BrokerSnapshot",
    "CategoricalGPEIPolicy",
    "CellRecord",
    "DEFAULT_BUDGET",
    "HashChainLedger",
    "LedgerIntegrityError",
    "NaiveAlternatingPolicy",
    "OracleAccessError",
    "PolicyMetrics",
    "PolicyRun",
    "PolicyViolation",
    "RandomKPolicy",
    "SealedLookupBroker",
    "SequentialPolicy",
    "TrackBError",
    "U3Policy",
    "aggregate_win_tie_loss",
    "benchmark_policies",
    "canonical_cell",
    "default_policies",
    "deterministic_random_replay",
    "run_policy",
    "stable_hash",
]
