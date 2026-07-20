#!/usr/bin/env python3
"""Production mechanism evidence for JSMB's live model/data scheduler.

This module joins the deliberately small, pure mechanisms in
``jsmb_valuation`` and ``jsmb_checkpoint`` to a persistence boundary suitable
for Track A.  It does not train, grade, or inspect a private split.  Its two
outputs are:

* a frozen mapping of every lattice cell to an expected gain, expected cost,
  and audit metadata; and
* an explicit warm-start or scratch-retrain decision backed by an exact
  capability check and the preregistered equivalence evidence.

Artifacts are canonical JSON, content addressed, immutable on resume, and
bound to a caller-supplied profile/decision identity.  Supplying different
inputs under an existing identity or changing any saved byte fails closed.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

try:
    from .jsmb_checkpoint import (
        CheckpointDescriptor,
        EquivalenceTrial,
        WarmStartTarget,
        assess_checkpoint_compatibility,
        evaluate_checkpoint_equivalence,
    )
    from .jsmb_valuation import (
        AnchorDirectPair,
        PriorObservation,
        ValuationRequest,
        calibrate_anchor_transfer,
        correct_gain_prior,
        value_source_coverage,
    )
except ImportError:  # pragma: no cover - direct script compatibility
    from jsmb_checkpoint import (
        CheckpointDescriptor,
        EquivalenceTrial,
        WarmStartTarget,
        assess_checkpoint_compatibility,
        evaluate_checkpoint_equivalence,
    )
    from jsmb_valuation import (
        AnchorDirectPair,
        PriorObservation,
        ValuationRequest,
        calibrate_anchor_transfer,
        correct_gain_prior,
        value_source_coverage,
    )


SCHEMA_VERSION = 1
COORDINATOR_VERSION = "jsmb-mechanisms-v1"
PUBLIC_OUTCOME_SCOPE = "public_validation"
Cell = tuple[str, str]

_ABSTENTION_REASONS = frozenset(
    {
        "no_eligible_external_source",
        "non_external_transform_not_coverage_valuable",
        "source_not_materialized_before_purchase",
        "anchor_transfer_uncalibrated",
    }
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SECRET_VALUE_RES = (
    re.compile(r"\bsk_[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{12,}"),
)
_FORBIDDEN_PUBLIC_KEYS = frozenset(
    {
        "answer_key",
        "api_key",
        "authorization",
        "competition_solution",
        "gold_score",
        "ground_truth",
        "hidden_outcome",
        "leaderboard_rank",
        "leaderboard_score",
        "oracle",
        "oracle_score",
        "oracle_scores",
        "outcome_table",
        "password",
        "private",
        "private_data",
        "private_labels",
        "private_path",
        "private_score",
        "secret",
        "test_labels",
        "token",
        "y_private",
        "y_test",
    }
)


class MechanismError(RuntimeError):
    """A mechanism input or persistence invariant was violated."""


class PublicOnlyViolation(MechanismError):
    """Private, oracle, or credential-shaped data crossed the public seam."""


class MechanismResumeDrift(MechanismError):
    """An immutable mechanism identity was replayed with different bytes."""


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
        raise MechanismError("mechanism evidence is not canonical finite JSON") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise MechanismError(f"{name} must be a bounded safe identifier")
    normalized = value.casefold().replace("-", "_")
    if normalized in _FORBIDDEN_PUBLIC_KEYS or normalized.startswith("private_"):
        raise PublicOnlyViolation(f"private/oracle-shaped identifier is forbidden for {name}")
    return value


def _finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MechanismError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        suffix = " and positive" if positive else ""
        raise MechanismError(f"{name} must be finite{suffix}")
    return result


def _sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise MechanismError(f"{name} must be a lowercase SHA-256")
    return value


def _reject_nonpublic(value: Any, path: str = "value") -> None:
    if dataclasses.is_dataclass(value):
        _reject_nonpublic(dataclasses.asdict(value), path)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if (
                normalized in _FORBIDDEN_PUBLIC_KEYS
                or normalized.endswith("_api_key")
                or normalized.endswith("_password")
                or normalized.endswith("_secret")
                or normalized.startswith("private_label")
            ):
                raise PublicOnlyViolation(f"forbidden field at {path}.{key}")
            _reject_nonpublic(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            _reject_nonpublic(item, f"{path}[{index}]")
        return
    if isinstance(value, Path):
        value = os.fspath(value)
    if isinstance(value, str):
        if any(pattern.search(value) for pattern in _SECRET_VALUE_RES):
            raise PublicOnlyViolation(f"credential-shaped value at {path}")
        components = re.split(r"[/\\]", value.casefold())
        if any(
            component.replace("-", "_") in {"private", "private_labels", "ground_truth"}
            for component in components
        ):
            raise PublicOnlyViolation(f"private-shaped path at {path}")


def _public_context(value: Mapping[str, Any] | None) -> dict[str, Any]:
    context = {} if value is None else dict(value)
    _reject_nonpublic(context, "public_context")
    payload = canonical_json(context)
    if len(payload) > 1_000_000:
        raise MechanismError("public_context exceeds the one-megabyte evidence bound")
    return json.loads(payload.decode("utf-8"))


def _scope(value: str) -> str:
    if value != PUBLIC_OUTCOME_SCOPE:
        raise PublicOnlyViolation("mechanisms accept public-validation outcomes only")
    return value


@dataclasses.dataclass(frozen=True)
class FixedCellLattice:
    algorithms: tuple[str, ...]
    data_states: tuple[str, ...]
    anchor_algorithm_id: str
    baseline_data_id: str
    expected_costs: Mapping[Cell, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "algorithms", tuple(self.algorithms))
        object.__setattr__(self, "data_states", tuple(self.data_states))
        object.__setattr__(self, "expected_costs", MappingProxyType(dict(self.expected_costs)))
        self.validate()

    @property
    def cells(self) -> tuple[Cell, ...]:
        return tuple(
            (algorithm, data_state)
            for algorithm in self.algorithms
            for data_state in self.data_states
        )

    def validate(self) -> None:
        if len(self.algorithms) < 2 or len(set(self.algorithms)) != len(self.algorithms):
            raise MechanismError("a fixed lattice requires at least two unique algorithms")
        if len(self.data_states) < 2 or len(set(self.data_states)) != len(self.data_states):
            raise MechanismError("a fixed lattice requires at least two unique data states")
        for identifier in (*self.algorithms, *self.data_states):
            _identifier(identifier, "lattice state")
        if self.anchor_algorithm_id not in self.algorithms:
            raise MechanismError("anchor algorithm is outside the fixed lattice")
        if self.baseline_data_id not in self.data_states:
            raise MechanismError("baseline data is outside the fixed lattice")
        if set(self.expected_costs) != set(self.cells):
            raise MechanismError("expected costs must cover the exact fixed lattice")
        for cell, cost in self.expected_costs.items():
            if not isinstance(cell, tuple) or len(cell) != 2 or cell not in self.cells:
                raise MechanismError("expected-cost key is not a fixed lattice cell")
            _finite(cost, f"expected cost for {cell}", positive=True)

    def to_payload(self) -> dict[str, Any]:
        self.validate()
        return {
            "algorithms": list(self.algorithms),
            "data_states": list(self.data_states),
            "anchor_algorithm_id": self.anchor_algorithm_id,
            "baseline_data_id": self.baseline_data_id,
            "expected_costs": [
                {
                    "algorithm_id": algorithm,
                    "data_state_id": data_state,
                    "expected_cost_s": float(self.expected_costs[(algorithm, data_state)]),
                }
                for algorithm, data_state in self.cells
            ],
        }


@dataclasses.dataclass(frozen=True)
class PriorCellInput:
    """Public-only evidence available before purchasing one lattice cell."""

    valuation_request: ValuationRequest | None = None
    reward_history: tuple[PriorObservation, ...] = ()
    anchor_gain: float | None = None
    abstention_reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "reward_history", tuple(self.reward_history))


@dataclasses.dataclass(frozen=True)
class PriorCellRecord:
    algorithm_id: str
    data_state_id: str
    expected_gain: float
    expected_cost_s: float
    uncertainty: float
    prior_basis: str
    coverage_valuation: Mapping[str, Any] | None
    reward_history: tuple[Mapping[str, Any], ...]
    correction_sha256: str | None
    transfer_applied: bool
    transfer_gain: float | None
    anchor_gain: float | None
    record_sha256: str

    @property
    def cell(self) -> Cell:
        return (self.algorithm_id, self.data_state_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm_id": self.algorithm_id,
            "data_state_id": self.data_state_id,
            "expected_gain": self.expected_gain,
            "expected_cost_s": self.expected_cost_s,
            "uncertainty": self.uncertainty,
            "prior_basis": self.prior_basis,
            "coverage_valuation": self.coverage_valuation,
            "reward_history": list(self.reward_history),
            "correction_sha256": self.correction_sha256,
            "transfer_applied": self.transfer_applied,
            "transfer_gain": self.transfer_gain,
            "anchor_gain": self.anchor_gain,
            "record_sha256": self.record_sha256,
        }


@dataclasses.dataclass(frozen=True)
class SchedulerPriorBundle:
    profile_id: str
    task_id: str
    request_sha256: str
    lattice_sha256: str
    public_context: Mapping[str, Any]
    public_context_sha256: str
    transfer_calibration: Mapping[str, Any]
    transfer_pairs: tuple[Mapping[str, Any], ...]
    cells: tuple[PriorCellRecord, ...]
    artifact_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "coordinator_version": COORDINATOR_VERSION,
            "artifact_type": "scheduler_prior_bundle",
            "profile_id": self.profile_id,
            "task_id": self.task_id,
            "outcome_scope": PUBLIC_OUTCOME_SCOPE,
            "request_sha256": self.request_sha256,
            "lattice_sha256": self.lattice_sha256,
            "public_context": dict(self.public_context),
            "public_context_sha256": self.public_context_sha256,
            "transfer_calibration": dict(self.transfer_calibration),
            "transfer_pairs": list(self.transfer_pairs),
            "cells": [record.to_dict() for record in self.cells],
            "artifact_sha256": self.artifact_sha256,
        }

    @property
    def expected_gains(self) -> Mapping[Cell, float]:
        return MappingProxyType({record.cell: record.expected_gain for record in self.cells})

    @property
    def expected_costs(self) -> Mapping[Cell, float]:
        return MappingProxyType({record.cell: record.expected_cost_s for record in self.cells})

    @property
    def metadata(self) -> Mapping[Cell, Mapping[str, Any]]:
        result: dict[Cell, Mapping[str, Any]] = {}
        calibration = self.transfer_calibration
        for record in self.cells:
            result[record.cell] = MappingProxyType(
                {
                    "prior_kind": record.prior_basis,
                    "uncertainty": record.uncertainty,
                    "prior_record_sha256": record.record_sha256,
                    "coverage_valuation_sha256": None
                    if record.coverage_valuation is None
                    else record.coverage_valuation["valuation_sha256"],
                    "correction_sha256": record.correction_sha256,
                    "reward_observation_count": len(record.reward_history),
                    "transfer_status": calibration["status"],
                    "transfer_allowed": calibration["transfer_allowed"],
                    "transfer_applied": record.transfer_applied,
                    "transfer_calibration_sha256": calibration["calibration_sha256"],
                    "bundle_sha256": self.artifact_sha256,
                }
            )
        return MappingProxyType(result)

    def scheduler_inputs(
        self,
    ) -> tuple[Mapping[Cell, float], Mapping[Cell, float], Mapping[Cell, Mapping[str, Any]]]:
        """Return ``expected_gains``, ``expected_costs``, and cell metadata."""

        return self.expected_gains, self.expected_costs, self.metadata


@dataclasses.dataclass(frozen=True)
class SchedulerPriorReceipt:
    bundle: SchedulerPriorBundle
    artifact_path: Path
    resumed: bool

    @property
    def expected_gains(self) -> Mapping[Cell, float]:
        return self.bundle.expected_gains

    @property
    def expected_costs(self) -> Mapping[Cell, float]:
        return self.bundle.expected_costs

    @property
    def metadata(self) -> Mapping[Cell, Mapping[str, Any]]:
        return self.bundle.metadata


@dataclasses.dataclass(frozen=True)
class CheckpointEvidencePolicy:
    equivalence_margin: float = 0.10
    minimum_compute_saving: float = 0.20
    minimum_tasks: int = 2
    minimum_trials_per_task: int = 3

    def validate(self) -> None:
        margin = _finite(self.equivalence_margin, "equivalence margin", positive=True)
        saving = _finite(self.minimum_compute_saving, "minimum compute saving")
        if margin > 1.0 or not 0.0 < saving < 1.0:
            raise MechanismError("checkpoint evidence margins are invalid")
        if (
            isinstance(self.minimum_tasks, bool)
            or not isinstance(self.minimum_tasks, int)
            or self.minimum_tasks < 2
            or isinstance(self.minimum_trials_per_task, bool)
            or not isinstance(self.minimum_trials_per_task, int)
            or self.minimum_trials_per_task < 1
        ):
            raise MechanismError("checkpoint evidence counts are invalid")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CheckpointDecisionRecord:
    decision_id: str
    task_id: str
    target_algorithm_id: str
    source_checkpoint_id: str | None
    compatibility_allowed: bool
    compatibility_action: str
    compatibility_reason: str
    compatibility_sha256: str | None
    equivalence_summary: Mapping[str, Any]
    equivalence_trials: tuple[Mapping[str, Any], ...]
    action: str
    reason: str
    request_sha256: str
    public_context: Mapping[str, Any]
    public_context_sha256: str
    record_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "coordinator_version": COORDINATOR_VERSION,
            "artifact_type": "checkpoint_decision",
            "outcome_scope": PUBLIC_OUTCOME_SCOPE,
            "decision_id": self.decision_id,
            "task_id": self.task_id,
            "target_algorithm_id": self.target_algorithm_id,
            "source_checkpoint_id": self.source_checkpoint_id,
            "compatibility_allowed": self.compatibility_allowed,
            "compatibility_action": self.compatibility_action,
            "compatibility_reason": self.compatibility_reason,
            "compatibility_sha256": self.compatibility_sha256,
            "equivalence_summary": dict(self.equivalence_summary),
            "equivalence_trials": list(self.equivalence_trials),
            "action": self.action,
            "reason": self.reason,
            "request_sha256": self.request_sha256,
            "public_context": dict(self.public_context),
            "public_context_sha256": self.public_context_sha256,
            "record_sha256": self.record_sha256,
        }


@dataclasses.dataclass(frozen=True)
class CheckpointDecisionReceipt:
    record: CheckpointDecisionRecord
    artifact_path: Path
    resumed: bool


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_once(path: Path, payload: bytes) -> bool:
    if path.exists() or path.is_symlink():
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError as exc:  # pragma: no cover - adversarial race
            raise MechanismResumeDrift(f"artifact disappeared during resume: {path}") from exc
        if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
            raise MechanismResumeDrift(f"immutable artifact is not a regular file: {path}")
        if path.read_bytes() != payload:
            raise MechanismResumeDrift(f"immutable mechanism artifact drifted: {path.name}")
        return True
    _atomic_write(path, payload)
    return False


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise MechanismResumeDrift("mechanism lock path may not be a symlink")
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class MechanismCoordinator:
    """Build/resume public scheduler priors and checkpoint decisions."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        if self.root.exists() and self.root.is_symlink():
            raise MechanismError("mechanism root may not be a symlink")
        self.root.mkdir(parents=True, exist_ok=True)

    def _persist(
        self,
        *,
        identity_kind: str,
        identity: str,
        filename: str,
        artifact_sha256: str,
        payload: Mapping[str, Any],
    ) -> tuple[Path, bool]:
        identity = _identifier(identity, identity_kind)
        digest = _sha256(artifact_sha256, "artifact_sha256")
        data = canonical_json(payload) + b"\n"
        object_path = self.root / "objects" / digest[:2] / f"{digest}.json"
        identity_path = self.root / identity_kind / identity / filename
        lock = self.root / ".locks" / f"{identity_kind}-{identity}.lock"
        with _exclusive_lock(lock):
            resumed_identity = _write_once(identity_path, data)
            _write_once(object_path, data)
        return identity_path, resumed_identity

    def build_scheduler_priors(
        self,
        *,
        profile_id: str,
        task_id: str,
        lattice: FixedCellLattice,
        cell_inputs: Mapping[Cell, PriorCellInput],
        transfer_pairs: Sequence[AnchorDirectPair] = (),
        public_context: Mapping[str, Any] | None = None,
        outcome_scope: str = PUBLIC_OUTCOME_SCOPE,
    ) -> SchedulerPriorReceipt:
        """Compute and immutably persist all U3 gain/cost priors.

        ``reward_history`` and ``transfer_pairs`` are interpreted as public
        validation observations.  There is intentionally no private-score or
        generic outcome callback in this API.
        """

        profile = _identifier(profile_id, "profile_id")
        task = _identifier(task_id, "task_id")
        _scope(outcome_scope)
        lattice.validate()
        context = _public_context(public_context)
        inputs = dict(cell_inputs)
        if set(inputs) != set(lattice.cells):
            raise MechanismError("prior inputs must cover the exact fixed lattice")
        pairs = tuple(transfer_pairs)
        _reject_nonpublic(pairs, "transfer_pairs")
        calibration = calibrate_anchor_transfer(pairs)
        calibration_payload = calibration.to_dict()
        pair_payload = tuple(
            dataclasses.asdict(pair) for pair in sorted(pairs, key=lambda item: item.pair_id)
        )

        request_cells: list[dict[str, Any]] = []
        records: list[PriorCellRecord] = []
        for cell in lattice.cells:
            algorithm_id, data_state_id = cell
            evidence = inputs[cell]
            if not isinstance(evidence, PriorCellInput):
                raise MechanismError(f"prior input for {cell} has the wrong type")
            history = tuple(evidence.reward_history)
            _reject_nonpublic(evidence, f"cell_inputs.{algorithm_id}.{data_state_id}")
            for observation in history:
                observation.validate()
            if len({item.observation_id for item in history}) != len(history):
                raise MechanismError(f"reward history contains duplicate IDs for {cell}")

            expected_cost = _finite(
                lattice.expected_costs[cell], f"expected cost for {cell}", positive=True
            )
            baseline = data_state_id == lattice.baseline_data_id
            if baseline:
                if (
                    evidence.valuation_request is not None
                    or history
                    or evidence.anchor_gain is not None
                    or evidence.abstention_reason is not None
                ):
                    raise MechanismError("baseline cells must have zero-prior empty evidence")
                coverage_payload = None
                correction_sha = None
                expected_gain = 0.0
                uncertainty = 0.0
                prior_basis = "baseline_zero_prior"
                transfer_applied = False
                transfer_gain = None
                anchor_gain = None
            else:
                request = evidence.valuation_request
                if request is None:
                    reason = evidence.abstention_reason
                    if reason not in _ABSTENTION_REASONS:
                        raise MechanismError(
                            f"nonbaseline cell {cell} requires valuation or explicit abstention"
                        )
                    if history or evidence.anchor_gain is not None:
                        raise MechanismError(
                            "an abstained valuation cannot consume reward or transfer evidence"
                        )
                    coverage_payload = None
                    correction_sha = None
                    expected_gain = 0.0
                    uncertainty = 1.0
                    prior_basis = "explicit_valuation_abstention:" + reason
                    transfer_applied = False
                    transfer_gain = None
                    anchor_gain = None
                else:
                    if evidence.abstention_reason is not None:
                        raise MechanismError(
                            "valuation evidence and abstention are mutually exclusive"
                        )
                    if not isinstance(request, ValuationRequest):
                        raise MechanismError(
                            f"nonbaseline cell {cell} requires a valuation request"
                        )
                    request.validate()
                    if request.task_id != task:
                        raise MechanismError(
                            f"valuation task differs from fixed task for {cell}"
                        )
                    if request.algorithm_id != algorithm_id or request.source_id != data_state_id:
                        raise MechanismError(
                            f"valuation identities differ from fixed cell {cell}"
                        )
                    valuation = value_source_coverage(request)
                    coverage_payload = valuation.to_dict()
                    anchor_gain = (
                        None
                        if evidence.anchor_gain is None
                        else _finite(evidence.anchor_gain, f"anchor gain for {cell}")
                    )
                    if algorithm_id == lattice.anchor_algorithm_id and anchor_gain is not None:
                        raise MechanismError(
                            "anchor cells cannot themselves consume anchor transfer"
                        )
                    transfer_applied = bool(
                        algorithm_id != lattice.anchor_algorithm_id
                        and anchor_gain is not None
                        and calibration.transfer_allowed
                    )
                    transfer_gain = (
                        calibration.correct(anchor_gain) if transfer_applied else None
                    )
                    uncorrected_gain = (
                        float(transfer_gain)
                        if transfer_applied
                        else float(valuation.prior_gain)
                    )
                    corrected = correct_gain_prior(uncorrected_gain, history)
                    expected_gain = corrected.corrected_gain
                    correction_sha = corrected.correction_sha256
                    uncertainty = max(
                        float(valuation.prior_uncertainty),
                        float(corrected.residual_rmse),
                    )
                    prior_basis = (
                        "calibrated_cheap_anchor_then_public_reward_correction"
                        if transfer_applied
                        else "training_free_oof_source_coverage_then_public_reward_correction"
                    )

            history_payload = tuple(
                dataclasses.asdict(item)
                for item in sorted(history, key=lambda item: item.observation_id)
            )
            unsigned_record = {
                "algorithm_id": algorithm_id,
                "data_state_id": data_state_id,
                "expected_gain": expected_gain,
                "expected_cost_s": expected_cost,
                "uncertainty": uncertainty,
                "prior_basis": prior_basis,
                "coverage_valuation": coverage_payload,
                "reward_history": list(history_payload),
                "correction_sha256": correction_sha,
                "transfer_applied": transfer_applied,
                "transfer_gain": transfer_gain,
                "anchor_gain": anchor_gain,
                "calibration_sha256": calibration.calibration_sha256,
            }
            records.append(
                PriorCellRecord(
                    **{
                        key: value
                        for key, value in unsigned_record.items()
                        if key not in {"calibration_sha256", "reward_history"}
                    },
                    reward_history=history_payload,
                    record_sha256=stable_hash(unsigned_record),
                )
            )
            request_cells.append(
                {
                    "algorithm_id": algorithm_id,
                    "data_state_id": data_state_id,
                    "valuation_request_sha256": None
                    if evidence.valuation_request is None
                    else stable_hash(evidence.valuation_request.to_hash_payload()),
                    "reward_history_sha256": stable_hash(list(history_payload)),
                    "anchor_gain": anchor_gain,
                    "abstention_reason": evidence.abstention_reason,
                }
            )

        lattice_payload = lattice.to_payload()
        lattice_sha = stable_hash(lattice_payload)
        request_payload = {
            "schema_version": SCHEMA_VERSION,
            "coordinator_version": COORDINATOR_VERSION,
            "profile_id": profile,
            "task_id": task,
            "outcome_scope": outcome_scope,
            "lattice_sha256": lattice_sha,
            "cells": request_cells,
            "transfer_pairs": list(pair_payload),
            "public_context_sha256": stable_hash(context),
        }
        request_sha = stable_hash(request_payload)
        unsigned_bundle = {
            "schema_version": SCHEMA_VERSION,
            "coordinator_version": COORDINATOR_VERSION,
            "artifact_type": "scheduler_prior_bundle",
            "profile_id": profile,
            "task_id": task,
            "outcome_scope": outcome_scope,
            "request_sha256": request_sha,
            "lattice_sha256": lattice_sha,
            "public_context": context,
            "public_context_sha256": stable_hash(context),
            "transfer_calibration": calibration_payload,
            "transfer_pairs": list(pair_payload),
            "cells": [record.to_dict() for record in records],
        }
        artifact_sha = stable_hash(unsigned_bundle)
        bundle = SchedulerPriorBundle(
            profile_id=profile,
            task_id=task,
            request_sha256=request_sha,
            lattice_sha256=lattice_sha,
            public_context=MappingProxyType(context),
            public_context_sha256=stable_hash(context),
            transfer_calibration=MappingProxyType(calibration_payload),
            transfer_pairs=pair_payload,
            cells=tuple(records),
            artifact_sha256=artifact_sha,
        )
        artifact_path, resumed = self._persist(
            identity_kind="profiles",
            identity=profile,
            filename="scheduler-priors.json",
            artifact_sha256=artifact_sha,
            payload=bundle.to_dict(),
        )
        return SchedulerPriorReceipt(bundle=bundle, artifact_path=artifact_path, resumed=resumed)

    def record_checkpoint_decision(
        self,
        *,
        decision_id: str,
        target: WarmStartTarget,
        source: CheckpointDescriptor | None,
        equivalence_trials: Sequence[EquivalenceTrial] = (),
        policy: CheckpointEvidencePolicy = CheckpointEvidencePolicy(),
        public_context: Mapping[str, Any] | None = None,
        outcome_scope: str = PUBLIC_OUTCOME_SCOPE,
    ) -> CheckpointDecisionReceipt:
        """Persist the capability/equivalence-gated action for one edge."""

        identity = _identifier(decision_id, "decision_id")
        _scope(outcome_scope)
        target.validate()
        _reject_nonpublic(target, "target")
        if source is not None:
            source.validate()
            _reject_nonpublic(source, "source")
        policy.validate()
        context = _public_context(public_context)
        trials = tuple(equivalence_trials)
        _reject_nonpublic(trials, "equivalence_trials")
        summary = evaluate_checkpoint_equivalence(
            trials,
            equivalence_margin=policy.equivalence_margin,
            minimum_compute_saving=policy.minimum_compute_saving,
            minimum_tasks=policy.minimum_tasks,
            minimum_trials_per_task=policy.minimum_trials_per_task,
        )
        summary_payload = {
            "supported": summary.supported,
            "conclusion": summary.conclusion,
            "task_results": [dataclasses.asdict(item) for item in summary.task_results],
            "equivalence_margin": summary.equivalence_margin,
            "minimum_compute_saving": summary.minimum_compute_saving,
            "summary_sha256": summary.summary_sha256,
            "policy": policy.to_dict(),
        }
        trial_payload = tuple(
            dataclasses.asdict(item)
            for item in sorted(trials, key=lambda item: (item.task_id, item.seed))
        )

        if source is None:
            compatibility_allowed = False
            compatibility_action = "retrain_from_scratch"
            compatibility_reason = "source_checkpoint_unavailable"
            compatibility_sha = None
            source_id = None
        else:
            compatibility = assess_checkpoint_compatibility(source, target)
            compatibility_allowed = compatibility.allowed
            compatibility_action = compatibility.action
            compatibility_reason = compatibility.reason
            compatibility_sha = compatibility.decision_sha256
            source_id = source.checkpoint_id

        if source is None:
            action = "retrain_from_scratch"
            reason = "source_checkpoint_unavailable"
        elif not compatibility_allowed:
            action = "retrain_from_scratch"
            reason = f"checkpoint_incompatible:{compatibility_reason}"
        elif not summary.supported:
            action = "retrain_from_scratch"
            reason = "checkpoint_equivalence_not_demonstrated"
        else:
            action = "warm_start"
            reason = "exact_capability_contract_and_equivalence_supported"

        request_payload = {
            "schema_version": SCHEMA_VERSION,
            "coordinator_version": COORDINATOR_VERSION,
            "decision_id": identity,
            "outcome_scope": outcome_scope,
            "source": None if source is None else dataclasses.asdict(source),
            "target": dataclasses.asdict(target),
            "equivalence_trials": list(trial_payload),
            "policy": policy.to_dict(),
            "public_context_sha256": stable_hash(context),
        }
        request_sha = stable_hash(request_payload)
        unsigned_record = {
            "schema_version": SCHEMA_VERSION,
            "coordinator_version": COORDINATOR_VERSION,
            "artifact_type": "checkpoint_decision",
            "outcome_scope": outcome_scope,
            "decision_id": identity,
            "task_id": target.task_id,
            "target_algorithm_id": target.algorithm_id,
            "source_checkpoint_id": source_id,
            "compatibility_allowed": compatibility_allowed,
            "compatibility_action": compatibility_action,
            "compatibility_reason": compatibility_reason,
            "compatibility_sha256": compatibility_sha,
            "equivalence_summary": summary_payload,
            "equivalence_trials": list(trial_payload),
            "action": action,
            "reason": reason,
            "request_sha256": request_sha,
            "public_context": context,
            "public_context_sha256": stable_hash(context),
        }
        record_sha = stable_hash(unsigned_record)
        record = CheckpointDecisionRecord(
            **{
                key: value
                for key, value in unsigned_record.items()
                if key
                not in {
                    "schema_version",
                    "coordinator_version",
                    "artifact_type",
                    "outcome_scope",
                    "equivalence_summary",
                    "equivalence_trials",
                    "public_context",
                }
            },
            equivalence_trials=trial_payload,
            public_context=MappingProxyType(context),
            equivalence_summary=MappingProxyType(summary_payload),
            record_sha256=record_sha,
        )
        path, resumed = self._persist(
            identity_kind="checkpoint-decisions",
            identity=identity,
            filename="decision.json",
            artifact_sha256=record_sha,
            payload=record.to_dict(),
        )
        return CheckpointDecisionReceipt(record=record, artifact_path=path, resumed=resumed)
