from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.jsmb_v1.jsmb.models import AlgorithmManifest, DataStateManifest, GradeRecord
from src.jsmb_evidence_export import ClaimDecision
from src.jsmb_gates import (
    GATE_ORDER,
    GateEvaluationError,
    evaluate_preregistered_gates,
    resolve_claim_decisions,
)
from src.jsmb_statistics import (
    ARMS,
    JSMB_TASKS,
    SEEDS,
    FrozenReferenceFrame,
    RunObservation,
    TaskReference,
    analyze_jsmb,
    normalized_gain,
)


ROOT = Path(__file__).resolve().parents[1]
H = "a" * 64
COMMIT = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"


def _reference(task_id: str) -> TaskReference:
    metric = {
        "aerial-cactus-identification": ("roc_auc", "maximize"),
        "denoising-dirty-documents": ("rmse", "minimize"),
        "jigsaw-toxic-comment-classification-challenge": ("mean_columnwise_roc_auc", "maximize"),
        "leaf-classification": ("multiclass_log_loss", "minimize"),
        "nomad2018-predict-transparent-conductors": ("mean_columnwise_rmsle", "minimize"),
        "spooky-author-identification": ("multiclass_log_loss", "minimize"),
        "text-normalization-challenge-english-language": ("token_accuracy", "maximize"),
        "text-normalization-challenge-russian-language": ("token_accuracy", "maximize"),
    }[task_id]
    return TaskReference.create(
        task_id=task_id,
        metric_name=metric[0],
        metric_direction=metric[1],
        median_score=0.5 if metric[1] == "maximize" else 1.0,
        gold_score=0.9 if metric[1] == "maximize" else 0.5,
    )


def _score(task_id: str, arm: str, seed: int) -> float:
    progress = {"B0": 0.00, "M": 0.05, "D": 0.03, "SEQ": 0.08, "JOINT": 0.10}[arm]
    if _reference(task_id).metric_direction == "maximize":
        return 0.60 + progress + seed * 0.002
    return 0.90 - progress - seed * 0.002


def _campaign():
    frame = FrozenReferenceFrame.create(
        frozen_at="2026-07-13T00:00:00Z",
        protocol_sha256=H,
        references=[_reference(task) for task in JSMB_TASKS],
    )
    observations = []
    runs = []
    grades = []
    algorithms = []
    states = []
    algorithm_index = {}
    state_index = {}
    compute = {"B0": 40.0, "M": 75.0, "D": 60.0, "SEQ": 100.0, "JOINT": 70.0}
    for task in JSMB_TASKS:
        reference = _reference(task)
        for seed in SEEDS:
            for producer in ("released_initial", "a_open"):
                manifest = AlgorithmManifest.create(
                    task_id=task,
                    producer_identity=producer,
                    agent_seed=seed,
                    plan_sha256=H,
                    compiler_grammar_sha256="b" * 64,
                    code_sha256=("c" if producer == "released_initial" else "d") * 64,
                    config_sha256="e" * 64,
                    tuning_history_sha256="f" * 64,
                    oof_predictions_sha256="1" * 64,
                    inference_entrypoint="inference.py:run",
                    submission_entrypoint="submission.py:run",
                )
                algorithms.append(manifest)
                algorithm_index[(task, seed, producer)] = manifest
            for producer in ("baseline", "datamaster_compatible"):
                algorithm = algorithm_index[
                    (task, seed, "released_initial" if producer == "baseline" else "a_open")
                ]
                state = DataStateManifest.create(
                    task_id=task,
                    producer_identity=producer,
                    agent_seed=seed,
                    algorithm_code_sha256=algorithm.code_sha256,
                    loader_sha256="2" * 64,
                    data_artifact_sha256="3" * 64,
                    node_ids=([] if producer == "baseline" else ["n0", "r1", "r2", "b1", "b2"]),
                    node_stages=([] if producer == "baseline" else ["initial", "red", "red", "black", "black"]),
                    ancestry=(),
                    accepted_source_ids=(),
                    rejected_source_ids=(),
                    source_licenses={},
                    provenance_sha256="4" * 64,
                    overlap_audit_sha256="5" * 64,
                    overlap_audit_passed=True,
                )
                states.append(state)
                state_index[(task, seed, producer)] = state
            for arm in ARMS:
                algorithm_producer = "released_initial" if arm in {"B0", "D"} else "a_open"
                state_producer = "baseline" if arm in {"B0", "M"} else "datamaster_compatible"
                algorithm = algorithm_index[(task, seed, algorithm_producer)]
                # Released DataMaster must bind the exact selected algorithm.
                if state_producer == "datamaster_compatible" and arm == "D":
                    state = DataStateManifest.create(
                        task_id=task,
                        producer_identity="datamaster_compatible",
                        agent_seed=seed,
                        algorithm_code_sha256=algorithm.code_sha256,
                        loader_sha256="2" * 64,
                        data_artifact_sha256="6" * 64,
                        node_ids=["n0", "r1", "r2", "b1", "b2"],
                        node_stages=["initial", "red", "red", "black", "black"],
                        ancestry=(),
                        accepted_source_ids=(),
                        rejected_source_ids=(),
                        source_licenses={},
                        provenance_sha256="4" * 64,
                        overlap_audit_sha256="5" * 64,
                        overlap_audit_passed=True,
                    )
                    states.append(state)
                else:
                    state = state_index[(task, seed, state_producer)]
                run_id = f"run-{task}-{arm}-{seed}"
                score = _score(task, arm, seed)
                runs.append(
                    {
                        "task_id": task,
                        "arm": arm,
                        "agent_seed": seed,
                        "run_id": run_id,
                        "status": "complete",
                        "algorithm_id": algorithm.algorithm_id,
                        "data_state_id": state.data_state_id,
                    }
                )
                grades.append(
                    GradeRecord.create(
                        run_id=run_id,
                        task_id=task,
                        grader_commit=COMMIT,
                        grader_receipt_sha256=H,
                        graded_at="2026-07-14T00:00:00Z",
                        metric_name=reference.metric_name,
                        metric_direction=reference.metric_direction,
                        private_score=score,
                        normalized_gain=normalized_gain(
                            system_score=score,
                            baseline_score=_score(task, "B0", seed),
                            reference=reference,
                        ),
                        medal="none",
                        valid_submission=True,
                    )
                )
                observations.append(
                    RunObservation.create(
                        task_id=task,
                        seed=seed,
                        arm=arm,
                        public_score=score + 0.001 * reference.direction,
                        private_score=score,
                        regret_adjusted_compute=compute[arm],
                        closed_at="2026-07-14T00:00:00Z",
                    )
                )
    analysis = analyze_jsmb(
        observations,
        reference_frame=frame,
        bootstrap_replicates=25,
    ).to_dict()
    prereg = json.loads(
        (ROOT / "benchmarks/jsmb_v1/protocol/preregistration.json").read_text()
    )
    return prereg, runs, grades, algorithms, states, analysis


def test_gate_statuses_are_derived_from_evidence_not_claim_prose():
    prereg, runs, grades, algorithms, states, analysis = _campaign()
    evaluation = evaluate_preregistered_gates(
        preregistration=prereg,
        run_rows=runs,
        grades=grades,
        algorithms=algorithms,
        data_states=states,
        analysis=analysis,
        integrity_checks={
            name: True
            for name in (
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
        },
        reproducibility_checks={},
    )
    evaluation.to_dict()
    statuses = {gate: outcome.status for gate, outcome in evaluation.by_gate.items()}
    assert statuses == {
        "integration": "supported",
        "released_tree": "supported",
        "data_effect": "supported",
        "joint_effect": "supported",
        "joint_efficiency": "supported",
        "warm_start": "failed",
        "integrity": "supported",
        "reproducibility": "failed",
    }

    templates = [
        ClaimDecision(
            gate=gate,
            statement="template text cannot determine outcome",
            claim_kind="result",
            status="computed",
            values={},
            artifact_paths=("results/analysis.json",),
            destinations=("report",),
            created_at="2026-07-14T00:00:00Z",
        )
        for gate in GATE_ORDER
    ]
    resolved = resolve_claim_decisions(
        templates, evaluation=evaluation, preregistration=prereg
    )
    assert {item.gate: item.status for item in resolved} == statuses
    assert all(item.values["gate_evaluation_sha256"] == evaluation.evaluation_sha256 for item in resolved)


def test_false_supported_claim_and_hand_authored_values_fail_closed():
    prereg, runs, grades, algorithms, states, analysis = _campaign()
    evaluation = evaluate_preregistered_gates(
        preregistration=prereg,
        run_rows=runs,
        grades=grades,
        algorithms=algorithms,
        data_states=states,
        analysis=analysis,
    )
    templates = [
        ClaimDecision(
            gate=gate,
            statement="claim",
            claim_kind="result",
            status=("supported" if gate == "warm_start" else "computed"),
            values={},
            artifact_paths=("results/analysis.json",),
            destinations=("report",),
            created_at="2026-07-14T00:00:00Z",
        )
        for gate in GATE_ORDER
    ]
    with pytest.raises(GateEvaluationError, match="warm_start.*computes failed"):
        resolve_claim_decisions(
            templates, evaluation=evaluation, preregistration=prereg
        )

    templates[0] = ClaimDecision(
        **{
            **templates[0].__dict__,
            "status": "computed",
            "values": {"valid_autonomous_submissions": 21},
        }
    )
    with pytest.raises(GateEvaluationError, match="hand-authored values"):
        resolve_claim_decisions(
            templates, evaluation=evaluation, preregistration=prereg
        )
