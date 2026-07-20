#!/usr/bin/env python3
"""Automatic, outcome-bound evaluation of the eight preregistered JSMB gates.

This module intentionally has no API for setting a gate to ``supported``.
Statuses are derived from the closed 120-attempt frame, one-shot grades,
content-addressed manifests, and the locked statistical analysis.  A supplied
claim may ask for ``computed`` or repeat the computed status; a contradictory
hand-authored status is rejected before evidence export.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from benchmarks.jsmb_v1.jsmb.models import (
    AlgorithmManifest,
    DataStateManifest,
    GradeRecord,
)
from src.jsmb_evidence_export import ClaimDecision
from src.jsmb_statistics import (
    CONFIRMATORY_TASKS,
    PRIMARY_EFFICIENCY,
    PRIMARY_PERFORMANCE,
)


GATE_EVALUATOR_VERSION = "jsmb-v1-preregistered-gates-1"
GATE_ORDER = (
    "integration",
    "released_tree",
    "data_effect",
    "joint_effect",
    "joint_efficiency",
    "warm_start",
    "integrity",
    "reproducibility",
)


class GateEvaluationError(RuntimeError):
    """Gate inputs or a caller-supplied claim contradict immutable evidence."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise GateEvaluationError("gate evidence is not canonical finite JSON") from exc


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GateEvaluationError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise GateEvaluationError(f"{label} must be finite")
    return result


@dataclasses.dataclass(frozen=True)
class GateOutcome:
    gate: str
    status: str
    criterion: str
    values: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate,
            "status": self.status,
            "criterion": self.criterion,
            "values": dict(self.values),
        }


@dataclasses.dataclass(frozen=True)
class GateEvaluation:
    outcomes: tuple[GateOutcome, ...]
    evaluation_sha256: str

    @property
    def by_gate(self) -> Mapping[str, GateOutcome]:
        return {outcome.gate: outcome for outcome in self.outcomes}

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": 1,
            "gate_evaluator_version": GATE_EVALUATOR_VERSION,
            "outcomes": [outcome.to_dict() for outcome in self.outcomes],
        }
        if _hash(payload) != self.evaluation_sha256:
            raise GateEvaluationError("gate evaluation commitment changed")
        return payload | {"evaluation_sha256": self.evaluation_sha256}


def _comparison(analysis: Mapping[str, Any], comparison_id: str) -> Mapping[str, Any]:
    rows = analysis.get("comparisons")
    if not isinstance(rows, list):
        raise GateEvaluationError("analysis comparisons are missing")
    matches = [row for row in rows if isinstance(row, Mapping) and row.get("comparison_id") == comparison_id]
    if len(matches) != 1:
        raise GateEvaluationError(f"analysis comparison is missing or duplicated: {comparison_id}")
    return matches[0]


def _paired_effect(analysis: Mapping[str, Any], effect_id: str) -> Mapping[str, Any]:
    effects = analysis.get("paired_score_effects")
    if not isinstance(effects, Mapping) or not isinstance(effects.get(effect_id), Mapping):
        raise GateEvaluationError(f"paired score effect is missing: {effect_id}")
    return effects[effect_id]


def _outcome(gate: str, criterion: str, supported: bool, values: Mapping[str, Any]) -> GateOutcome:
    return GateOutcome(
        gate=gate,
        status="supported" if supported else "failed",
        criterion=criterion,
        values=dict(values),
    )


def evaluate_preregistered_gates(
    *,
    preregistration: Mapping[str, Any],
    run_rows: Sequence[Mapping[str, Any]],
    grades: Sequence[GradeRecord],
    algorithms: Sequence[AlgorithmManifest],
    data_states: Sequence[DataStateManifest],
    analysis: Mapping[str, Any],
    warm_start_summaries: Sequence[Mapping[str, Any]] = (),
    integrity_checks: Mapping[str, bool] | None = None,
    reproducibility_checks: Mapping[str, bool] | None = None,
) -> GateEvaluation:
    """Derive all gate statuses; unavailable outcomes always fail, never impute."""

    criteria = preregistration.get("claim_gates")
    if not isinstance(criteria, Mapping) or tuple(criteria) != GATE_ORDER:
        raise GateEvaluationError("preregistered gate identities/order changed")
    grade_by_run = {grade.run_id: grade for grade in grades}
    if len(grade_by_run) != len(grades) or len(run_rows) != 120 or len(grades) != 120:
        raise GateEvaluationError("gate evaluation requires the exact 120-attempt denominator")
    algorithms_by_id = {item.algorithm_id: item for item in algorithms}
    data_by_id = {item.data_state_id: item for item in data_states}

    confirmatory_joint = [
        row
        for row in run_rows
        if row.get("task_id") in CONFIRMATORY_TASKS and row.get("arm") == "JOINT"
    ]
    successful_joint = [
        row
        for row in confirmatory_joint
        if (grade := grade_by_run.get(str(row.get("run_id")))) is not None
        and grade.valid_submission
    ]
    binding_failures: list[str] = []
    for row in successful_joint:
        key = f"{row['task_id']}/seed-{row['agent_seed']}"
        algorithm = algorithms_by_id.get(str(row.get("algorithm_id")))
        data_state = data_by_id.get(str(row.get("data_state_id")))
        if (
            algorithm is None
            or algorithm.producer_identity != "a_open"
            or algorithm.task_id != row["task_id"]
            or algorithm.agent_seed != row["agent_seed"]
            or data_state is None
            or data_state.producer_identity != "datamaster_compatible"
            or data_state.task_id != row["task_id"]
            or data_state.agent_seed != row["agent_seed"]
            or data_state.algorithm_code_sha256 != algorithm.code_sha256
        ):
            binding_failures.append(key)
    integration_values = {
        "confirmatory_joint_attempts": len(confirmatory_joint),
        "valid_autonomous_submissions": len(successful_joint),
        "minimum_required": 20,
        "manifest_binding_failures": sorted(binding_failures),
    }
    outcomes = [
        _outcome(
            "integration",
            str(criteria["integration"]),
            len(confirmatory_joint) == 21
            and len(successful_joint) >= 20
            and not binding_failures,
            integration_values,
        )
    ]

    # A released-tree profile is satisfied by at least one successfully bound
    # D/SEQ/JOINT data state for every frozen task/seed.  Each manifest's own
    # validator enforces either initial+2 red+2 black or explicit abstention.
    tree_profiles: set[tuple[str, int]] = set()
    tree_binding_failures: list[str] = []
    executed = abstained = 0
    for row in run_rows:
        if row.get("arm") not in {"D", "SEQ", "JOINT"} or row.get("status") != "complete":
            continue
        key = f"{row['task_id']}/{row['arm']}/seed-{row['agent_seed']}"
        state = data_by_id.get(str(row.get("data_state_id")))
        if state is None or state.producer_identity != "datamaster_compatible":
            tree_binding_failures.append(key)
            continue
        try:
            state.validate()
        except Exception:
            tree_binding_failures.append(key)
            continue
        tree_profiles.add((str(row["task_id"]), int(row["agent_seed"])))
        if state.abstained:
            abstained += 1
        else:
            executed += 1
    tree_values = {
        "required_task_seed_profiles": 24,
        "covered_task_seed_profiles": len(tree_profiles),
        "released_tree_manifests": executed,
        "legitimate_abstentions": abstained,
        "binding_or_schema_failures": sorted(tree_binding_failures),
    }
    outcomes.append(
        _outcome(
            "released_tree",
            str(criteria["released_tree"]),
            len(tree_profiles) == 24 and not tree_binding_failures,
            tree_values,
        )
    )

    data_effect = _paired_effect(analysis, "D_MINUS_B0")
    data_macro = data_effect.get("macro_mean_delta")
    data_evaluable = int(data_effect.get("evaluable_task_count", -1))
    data_wins = int(data_effect.get("win_count", -1))
    data_values = {
        "evaluable_tasks": data_evaluable,
        "required_tasks": 7,
        "macro_normalized_gain": data_macro,
        "improved_tasks": data_wins,
        "required_improved_tasks": 4,
        "task_results": data_effect.get("task_results", []),
        "missing_values_imputed": False,
    }
    outcomes.append(
        _outcome(
            "data_effect",
            str(criteria["data_effect"]),
            data_evaluable == 7
            and isinstance(data_macro, (int, float))
            and not isinstance(data_macro, bool)
            and _finite(data_macro, "D-B0 macro") > 0.0
            and data_wins >= 4,
            data_values,
        )
    )

    joint_comparison = _comparison(analysis, PRIMARY_PERFORMANCE)
    joint_test = joint_comparison.get("exact_sign_flip", {})
    joint_wtl = joint_comparison.get("win_tie_loss", {})
    joint_task_rows = joint_comparison.get("raw_task_deltas", [])
    material_margin = _finite(
        preregistration.get("material_degradation_margin"),
        "material degradation margin",
    )
    material_losses = [
        str(row.get("task_id"))
        for row in joint_task_rows
        if isinstance(row, Mapping)
        and isinstance(row.get("mean_paired_delta"), (int, float))
        and not isinstance(row.get("mean_paired_delta"), bool)
        and float(row["mean_paired_delta"]) < -material_margin
    ]
    joint_mean = joint_comparison.get("task_unit_mean_delta")
    joint_adjusted = joint_comparison.get("holm_adjusted_p_value")
    joint_values = {
        "evaluable": joint_test.get("evaluable") is True,
        "task_unit_mean_delta": joint_mean,
        "holm_adjusted_exact_p_value": joint_adjusted,
        "alpha": 0.05,
        "improved_tasks": joint_wtl.get("win_count"),
        "minimum_improved_tasks": 5,
        "material_degradation_margin": material_margin,
        "materially_degraded_tasks": material_losses,
        "maximum_materially_degraded_tasks": 1,
        "paired_task_results": joint_task_rows,
    }
    outcomes.append(
        _outcome(
            "joint_effect",
            str(criteria["joint_effect"]),
            joint_test.get("evaluable") is True
            and isinstance(joint_mean, (int, float))
            and not isinstance(joint_mean, bool)
            and _finite(joint_mean, "JOINT-M mean") > 0.0
            and isinstance(joint_adjusted, (int, float))
            and not isinstance(joint_adjusted, bool)
            and _finite(joint_adjusted, "JOINT-M adjusted p") < 0.05
            and int(joint_wtl.get("win_count", -1)) >= 5
            and len(material_losses) <= 1,
            joint_values,
        )
    )

    seq_score = _paired_effect(analysis, "JOINT_MINUS_SEQ")
    seq_macro = seq_score.get("macro_mean_delta")
    efficiency = _comparison(analysis, PRIMARY_EFFICIENCY)
    efficiency_test = efficiency.get("exact_sign_flip", {})
    efficiency_wtl = efficiency.get("win_tie_loss", {})
    compute_reduction = efficiency.get("task_unit_mean_delta")
    efficiency_values = {
        "score_evaluable_tasks": seq_score.get("evaluable_task_count"),
        "score_macro_delta_vs_seq": seq_macro,
        "noninferiority_margin": 0.10,
        "compute_evaluable": efficiency_test.get("evaluable") is True,
        "mean_regret_adjusted_compute_reduction": compute_reduction,
        "minimum_compute_reduction": 0.20,
        "efficiency_win_tasks": efficiency_wtl.get("win_count"),
        "minimum_efficiency_win_tasks": 5,
        "score_task_results": seq_score.get("task_results", []),
        "compute_task_results": efficiency.get("raw_task_deltas", []),
    }
    outcomes.append(
        _outcome(
            "joint_efficiency",
            str(criteria["joint_efficiency"]),
            int(seq_score.get("evaluable_task_count", -1)) == 7
            and isinstance(seq_macro, (int, float))
            and not isinstance(seq_macro, bool)
            and _finite(seq_macro, "JOINT-SEQ score macro") >= -0.10
            and efficiency_test.get("evaluable") is True
            and isinstance(compute_reduction, (int, float))
            and not isinstance(compute_reduction, bool)
            and _finite(compute_reduction, "JOINT-SEQ compute reduction") >= 0.20
            and int(efficiency_wtl.get("win_count", -1)) >= 5,
            efficiency_values,
        )
    )

    passing_warm_tasks: set[str] = set()
    warm_hashes: list[str] = []
    for summary in warm_start_summaries:
        if not isinstance(summary, Mapping):
            continue
        digest = summary.get("summary_sha256")
        if isinstance(digest, str) and len(digest) == 64:
            warm_hashes.append(digest)
        for row in summary.get("task_results", []):
            if not isinstance(row, Mapping):
                continue
            if (
                int(row.get("trial_count", 0)) >= 3
                and _finite(row.get("max_absolute_delta"), "warm-start delta") <= 0.10
                and _finite(row.get("median_compute_saving"), "warm-start saving") >= 0.20
                and row.get("equivalent") is True
                and row.get("saves_compute") is True
            ):
                passing_warm_tasks.add(str(row.get("task_id")))
    warm_values = {
        "equivalence_margin": 0.10,
        "minimum_compute_saving": 0.20,
        "minimum_tasks": 2,
        "minimum_trials_per_task": 3,
        "passing_tasks": sorted(passing_warm_tasks),
        "evidence_summary_sha256s": sorted(set(warm_hashes)),
    }
    outcomes.append(
        _outcome(
            "warm_start",
            str(criteria["warm_start"]),
            len(passing_warm_tasks) >= 2,
            warm_values,
        )
    )

    integrity = dict(integrity_checks or {})
    integrity_required = (
        "exact_denominators",
        "environment_bound",
        "failure_preservation",
        "hashes_complete",
        "label_boundary_isolation",
        "resume_consistent",
        "secrets_absent",
        "sources_approved",
        "costs_complete",
    )
    integrity_values = {
        "required_checks": list(integrity_required),
        "checks": {name: integrity.get(name) is True for name in integrity_required},
        "failed_checks": [name for name in integrity_required if integrity.get(name) is not True],
    }
    outcomes.append(
        _outcome(
            "integrity",
            str(criteria["integrity"]),
            all(integrity.get(name) is True for name in integrity_required),
            integrity_values,
        )
    )

    reproducibility = dict(reproducibility_checks or {})
    reproducibility_required = (
        "evidence_package",
        "offline_verifier",
        "report",
        "brief",
        "slides",
        "demo",
        "single_evidence_root",
    )
    reproducibility_values = {
        "required_checks": list(reproducibility_required),
        "checks": {
            name: reproducibility.get(name) is True
            for name in reproducibility_required
        },
        "failed_checks": [
            name
            for name in reproducibility_required
            if reproducibility.get(name) is not True
        ],
    }
    outcomes.append(
        _outcome(
            "reproducibility",
            str(criteria["reproducibility"]),
            all(reproducibility.get(name) is True for name in reproducibility_required),
            reproducibility_values,
        )
    )

    payload = {
        "schema_version": 1,
        "gate_evaluator_version": GATE_EVALUATOR_VERSION,
        "outcomes": [outcome.to_dict() for outcome in outcomes],
    }
    return GateEvaluation(tuple(outcomes), _hash(payload))


def resolve_claim_decisions(
    decisions: Sequence[ClaimDecision],
    *,
    evaluation: GateEvaluation,
    preregistration: Mapping[str, Any],
) -> tuple[ClaimDecision, ...]:
    """Replace templates with computed values and reject false assertions."""

    criteria = preregistration.get("claim_gates", {})
    supplied = {decision.gate: decision for decision in decisions}
    if len(supplied) != len(decisions) or set(supplied) != set(GATE_ORDER):
        raise GateEvaluationError("claim templates do not exactly cover all gates")
    resolved: list[ClaimDecision] = []
    for gate in GATE_ORDER:
        decision = supplied[gate]
        outcome = evaluation.by_gate[gate]
        if decision.status not in {"computed", outcome.status}:
            raise GateEvaluationError(
                f"claim {gate} says {decision.status} but immutable evidence computes {outcome.status}"
            )
        if decision.values and dict(decision.values) != dict(outcome.values):
            raise GateEvaluationError(
                f"claim {gate} contains hand-authored values that differ from computed evidence"
            )
        artifact_paths = tuple(
            sorted(
                set(decision.artifact_paths)
                | {
                    "protocol/preregistration.json",
                    "results/analysis.json",
                    "results/gate_evaluation.json",
                }
            )
        )
        resolved_decision = ClaimDecision(
            gate=gate,
            statement=f"{criteria[gate]} — automatic verdict: {outcome.status}",
            claim_kind=decision.claim_kind,
            status=outcome.status,
            values={
                **dict(outcome.values),
                "gate_evaluator_version": GATE_EVALUATOR_VERSION,
                "gate_evaluation_sha256": evaluation.evaluation_sha256,
            },
            artifact_paths=artifact_paths,
            destinations=decision.destinations,
            created_at=decision.created_at,
        )
        resolved_decision.validate()
        resolved.append(resolved_decision)
    return tuple(resolved)


def load_warm_start_summaries(block_roots: Iterable[Path]) -> tuple[Mapping[str, Any], ...]:
    """Read only hash-bound coordinator decisions, deduplicated by summary hash."""

    found: dict[str, Mapping[str, Any]] = {}
    for block_root in block_roots:
        for path in sorted(Path(block_root).glob("mechanisms/checkpoint-decisions/*/decision.json")):
            if path.is_symlink() or not path.is_file():
                raise GateEvaluationError("checkpoint decision evidence is not a regular file")
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GateEvaluationError("checkpoint decision evidence is invalid JSON") from exc
            if not isinstance(payload, Mapping) or not isinstance(payload.get("equivalence_summary"), Mapping):
                raise GateEvaluationError("checkpoint decision lacks equivalence summary")
            unsigned = dict(payload)
            record_sha = unsigned.pop("record_sha256", None)
            if not isinstance(record_sha, str) or _hash(unsigned) != record_sha:
                raise GateEvaluationError("checkpoint decision record hash changed")
            summary = dict(payload["equivalence_summary"])
            digest = summary.get("summary_sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise GateEvaluationError("checkpoint equivalence summary hash is missing")
            found[digest] = summary
    return tuple(found[key] for key in sorted(found))


__all__ = [
    "GATE_EVALUATOR_VERSION",
    "GATE_ORDER",
    "GateEvaluation",
    "GateEvaluationError",
    "GateOutcome",
    "evaluate_preregistered_gates",
    "load_warm_start_summaries",
    "resolve_claim_decisions",
]
