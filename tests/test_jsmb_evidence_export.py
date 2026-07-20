from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from benchmarks.jsmb_v1.jsmb import (
    AlgorithmManifest,
    AppendOnlyJSONL,
    CellObservation,
    ClosedRun,
    DataStateManifest,
    GradeRecord,
    canonical_json,
    sha256_file,
    stable_hash,
    verify_package,
)
from benchmarks.jsmb_v1.jsmb.integrity import EXPECTED_ARMS, EXPECTED_TASKS
from src.jsmb_evidence_export import (
    ClaimDecision,
    EvidenceExportError,
    export_complete_evidence,
)
from src.jsmb_track_b_runner import (
    LOCKED_DATA_STATES,
    LOCKED_MODEL_STATES,
    LOCKED_TASKS,
    LOCKED_TRAINING_SEEDS,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "jsmb_v1"
MLE_COMMIT = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"


def _canonical(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def _released_preflight(package: Path) -> None:
    prereg = json.loads((package / "protocol/preregistration.json").read_text(encoding="utf-8"))
    rows = []
    for task in EXPECTED_TASKS:
        checks = [
            {"check_id": check_id, "status": "pass", "reason": "score-blind fixture", "details": {}}
            for check_id in (
                "source_pin",
                "public_boundary",
                "public_layout",
                "python_imports",
                "module_load",
                "offline_assets",
                "accelerator",
            )
        ]
        report = {
            "schema_version": 1,
            "version": "jsmb-released-b0-preflight-v1",
            "task_id": task,
            "status": "ready",
            "checks": checks,
            "datamaster_commit": prereg["official_pins"]["datamaster_commit"],
            "public_manifest_sha256": stable_hash({"public": task}),
            "source_assembled_sha256": stable_hash({"released": task}),
            "python_executable": "python",
            "gpu_device": None,
            "runtime_probe_identity": "fixture",
            "training_started": False,
            "private_score_accessed": False,
            "network_accessed": False,
        }
        report = report | {"report_sha256": stable_hash(report)}
        _canonical(package / f"provenance/released_b0_preflight/{task}.json", report)
        rows.append(
            {"task_id": task, "status": "ready", "report_sha256": report["report_sha256"]}
        )
    index = {
        "schema_version": 1,
        "version": "jsmb-released-b0-preflight-v1",
        "tasks": rows,
        "ready": len(rows),
        "censored": 0,
        "training_started": False,
        "private_score_accessed": False,
        "network_accessed": False,
    }
    _canonical(
        package / "provenance/released_b0_preflight/index.json",
        index | {"index_sha256": stable_hash(index)},
    )


def _algorithm(task: str, seed: int, producer: str) -> AlgorithmManifest:
    identity = {"task": task, "seed": seed, "producer": producer}
    return AlgorithmManifest.create(
        task_id=task,
        producer_identity=producer,
        agent_seed=seed,
        plan_sha256=stable_hash({"plan": identity}),
        compiler_grammar_sha256=stable_hash({"grammar": 1}),
        code_sha256=stable_hash({"code": identity}),
        config_sha256=stable_hash({"config": identity}),
        tuning_history_sha256=stable_hash({"tuning": identity}),
        oof_predictions_sha256=stable_hash({"oof": identity}),
        inference_entrypoint=f"generated/{task}/{seed}/{producer}/infer.py",
        submission_entrypoint=f"generated/{task}/{seed}/{producer}/submit.py",
        capabilities=("cpu", "predict_proba"),
    )


def _data(
    task: str,
    seed: int,
    algorithm: AlgorithmManifest,
    producer: str,
) -> DataStateManifest:
    identity = {
        "task": task,
        "seed": seed,
        "algorithm": algorithm.algorithm_id,
        "producer": producer,
    }
    released = producer == "released_datamaster"
    nodes = ("initial0", "red0", "red1", "black0", "black1") if released else ()
    stages = ("initial", "red", "red", "black", "black") if released else ()
    return DataStateManifest.create(
        task_id=task,
        producer_identity=producer,
        agent_seed=seed,
        algorithm_code_sha256=algorithm.code_sha256,
        loader_sha256=stable_hash({"loader": task}),
        data_artifact_sha256=stable_hash({"data": identity}),
        node_ids=nodes,
        node_stages=stages,
        ancestry=nodes,
        accepted_source_ids=(),
        rejected_source_ids=(),
        source_licenses={},
        provenance_sha256=stable_hash({"provenance": identity}),
        overlap_audit_sha256=stable_hash({"overlap": identity}),
        overlap_audit_passed=True,
    )


def _fixture(tmp_path: Path):
    package = tmp_path / "jsmb-package"
    shutil.copytree(PACKAGE_ROOT, package)
    tasks_payload = json.loads((package / "protocol/tasks.json").read_text(encoding="utf-8"))
    task_config = {}
    for task in tasks_payload["tasks"]:
        task["rules_sha256"] = stable_hash({"rules": task["task_id"]})
        task["public_split_sha256"] = stable_hash({"public": task["task_id"]})
        task_config[task["task_id"]] = task
    (package / "protocol/tasks.json").write_text(
        json.dumps(tasks_payload, indent=2) + "\n", encoding="utf-8"
    )
    _canonical(
        package / "provenance/environment.json",
        {
            "schema_version": 1,
            "snapshot_version": "jsmb-execution-snapshot-v1",
            "role": "jsmb_execution_environment",
            "execution": {
                "mode": "cpu",
                "selected_gpu_index": None,
                "threads_per_process": 8,
                "thread_limits": {
                    "OMP_NUM_THREADS": "8",
                    "OPENBLAS_NUM_THREADS": "8",
                    "MKL_NUM_THREADS": "8",
                    "NUMEXPR_NUM_THREADS": "8",
                },
                "kaggle_auth_material_present": False,
                "private_data_present": False,
            },
        },
    )
    prereg = json.loads((package / "protocol/preregistration.json").read_text(encoding="utf-8"))
    _canonical(
        package / "provenance/dependencies.json",
        {
            "schema_version": 1,
            "snapshot_version": "jsmb-execution-snapshot-v1",
            "role": "jsmb_execution_dependencies",
            "project": {
                "files": [
                    {"path": "src/jsmb_finalize.py", "bytes": 10, "sha256": stable_hash({"source": 1})}
                ]
            },
            "official_references": [
                {
                    "identity": "DataMaster",
                    "present": True,
                    "tracked_clean": True,
                    "commit": prereg["official_pins"]["datamaster_commit"],
                    "files": [{"path": "run.py", "bytes": 10, "sha256": stable_hash({"dm": 1})}],
                },
                {
                    "identity": "MLE-Bench",
                    "present": True,
                    "tracked_clean": True,
                    "commit": prereg["official_pins"]["mle_bench_commit"],
                    "files": [{"path": "mlebench/grade.py", "bytes": 10, "sha256": stable_hash({"mle": 1})}],
                },
            ],
            "python_distributions": [{"name": "pytest", "version": "1"}],
        },
    )
    environment_sha256 = sha256_file(package / "provenance/environment.json")
    dependencies_sha256 = sha256_file(package / "provenance/dependencies.json")
    _released_preflight(package)

    blocks = []
    algorithms = []
    data_states = []
    grades = []
    for task in EXPECTED_TASKS:
        config = task_config[task]
        for seed in (0, 1, 2):
            block = tmp_path / "track-a" / task / f"agent-seed-{seed}"
            blocks.append(block)
            _canonical(block / "invocation.json", {"agent_seed": seed, "task_id": task})
            released = _algorithm(task, seed, "released_initial")
            a_open = _algorithm(task, seed, "a_open")
            algorithms.extend((released, a_open))
            baseline_released = _data(task, seed, released, "baseline")
            baseline_open = _data(task, seed, a_open, "baseline")
            dm_released = _data(task, seed, released, "released_datamaster")
            dm_open = _data(task, seed, a_open, "released_datamaster")
            data_states.extend((baseline_released, baseline_open, dm_released, dm_open))
            bindings = {
                "B0": (released, baseline_released),
                "M": (a_open, baseline_open),
                "D": (released, dm_released),
                "SEQ": (a_open, dm_open),
                "JOINT": (a_open, dm_open),
            }
            observation_ledger = AppendOnlyJSONL(block / "observations.jsonl", "cell_observation")
            closed_ledger = AppendOnlyJSONL(block / "closed_runs.jsonl", "closed_run")
            for arm in EXPECTED_ARMS:
                algorithm, state = bindings[arm]
                identity = {"task": task, "seed": seed, "arm": arm}
                observation = CellObservation.create(
                    task_id=task,
                    arm=arm,
                    algorithm_id=algorithm.algorithm_id,
                    data_state_id=state.data_state_id,
                    agent_seed=seed,
                    training_seed=(17, 29, 43)[seed],
                    status="complete",
                    metric_name=config["metric_name"],
                    metric_direction=config["metric_direction"],
                    metric_value=0.5 + seed / 100.0,
                    predictions_sha256=stable_hash({"predictions": identity}),
                    costs={
                        "process_cpu_s": 10.0,
                        "gpu_s": 0.0,
                        "wall_s": 8.0,
                        "max_rss_mb": 256.0,
                    },
                    sarvam_usage={"input_tokens": 10, "output_tokens": 5, "inr": 0.01},
                )
                observation_ledger.append(observation)
                artifact = block / "arms" / arm / "closed" / "submission.csv"
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_text(f"id,prediction\n{seed},0.5\n", encoding="utf-8")
                closed = ClosedRun.create(
                    task_id=task,
                    arm=arm,
                    agent_seed=seed,
                    selected_observation_id=observation.observation_id,
                    decision_ledger_root=stable_hash({"decisions": identity}),
                    submission_sha256=sha256_file(artifact),
                    environment_sha256=environment_sha256,
                    dependencies_sha256=dependencies_sha256,
                    closed_at="2026-07-14T05:00:00Z",
                )
                closed_ledger.append(closed)
                _canonical(
                    block / "arms" / arm / "closure.json",
                    {
                        "artifact_relative": "closed/submission.csv",
                        "artifact_sha256": sha256_file(artifact),
                        "closed_run": closed.to_dict(),
                        "observations": [observation.to_dict()],
                    },
                )
                grades.append(
                    GradeRecord.create(
                        run_id=closed.run_id,
                        task_id=task,
                        grader_commit=MLE_COMMIT,
                        grader_receipt_sha256=stable_hash({"grade-receipt": identity}),
                        graded_at="2026-07-14T06:00:00Z",
                        metric_name=config["metric_name"],
                        metric_direction=config["metric_direction"],
                        private_score=0.5 + seed / 100.0,
                        normalized_gain=0.1 + seed / 100.0,
                        medal="bronze",
                        valid_submission=True,
                    )
                )

    track_b = tmp_path / "track-b"
    rows = []
    for task in LOCKED_TASKS:
        for model in LOCKED_MODEL_STATES:
            for data in LOCKED_DATA_STATES:
                for seed in LOCKED_TRAINING_SEEDS:
                    identity = {"task": task, "model": model, "data": data, "seed": seed}
                    payload = {
                        "cell_id": "cell_" + stable_hash(identity),
                        "costs": {
                            "gpu_s": 0.0,
                            "max_rss_mb": 128.0,
                            "process_cpu_s": 2.0,
                            "wall_s": 1.0,
                        },
                        "data_state": data,
                        "model_state": model,
                        "status": "complete",
                        "task_id": task,
                        "training_seed": seed,
                    }
                    rows.append(payload | {"record_sha256": stable_hash(payload)})
    track_b.mkdir()
    (track_b / "cells.jsonl").write_text(
        "".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8"
    )
    _canonical(
        track_b / "matrix_seal.json",
        {
            "cells_jsonl_sha256": sha256_file(track_b / "cells.jsonl"),
            "matrix_commitment_sha256": stable_hash(rows),
            "terminal_cells": len(rows),
        },
    )
    analysis_payload = {
        "schema_version": 1,
        "analysis_version": "synthetic-export-fixture",
        "input_observation_count": 120,
    }
    _canonical(package / "results/analysis.json", analysis_payload)
    gate_version = "jsmb-v1-preregistered-gates-1"
    gate_outcomes = [
        {
            "gate": gate,
            "status": "failed" if gate == "warm_start" else "supported",
            "criterion": criterion,
            "values": {"evaluated": True},
        }
        for gate, criterion in prereg["claim_gates"].items()
    ]
    gate_unsigned = {
        "schema_version": 1,
        "gate_evaluator_version": gate_version,
        "outcomes": gate_outcomes,
    }
    gate_sha = stable_hash(gate_unsigned)
    _canonical(
        package / "results/gate_evaluation.json",
        gate_unsigned | {"evaluation_sha256": gate_sha},
    )
    outcome_by_gate = {row["gate"]: row for row in gate_outcomes}
    claims = [
        ClaimDecision(
            gate=gate,
            statement=(
                f"{prereg['claim_gates'][gate]} — automatic verdict: "
                f"{outcome_by_gate[gate]['status']}"
            ),
            claim_kind="integrity" if gate in {"integrity", "reproducibility"} else "result",
            status=outcome_by_gate[gate]["status"],
            values={
                **outcome_by_gate[gate]["values"],
                "gate_evaluator_version": gate_version,
                "gate_evaluation_sha256": gate_sha,
            },
            artifact_paths=(
                "results/analysis.json",
                "results/gate_evaluation.json",
                "results/run_records.jsonl",
                "results/costs.jsonl",
                "results/cells.jsonl",
                "provenance/algorithms.jsonl",
                "provenance/data_states.jsonl",
            ),
            destinations=("scorecard",),
            created_at="2026-07-14T07:00:00Z",
        )
        for gate in prereg["claim_gates"]
    ]
    return package, blocks, track_b / "cells.jsonl", algorithms, data_states, grades, claims


def test_complete_export_is_deterministic_verifier_ready_and_idempotent(tmp_path: Path):
    package, blocks, cells, algorithms, states, grades, claims = _fixture(tmp_path)
    first = export_complete_evidence(
        package_root=package,
        track_a_block_roots=blocks,
        track_b_cells_path=cells,
        algorithm_manifests=algorithms,
        data_state_manifests=states,
        grade_records=grades,
        claim_decisions=claims,
        host_role="private_grader",
    )
    assert first.run_count == 120
    assert first.track_b_cell_count == 480
    assert first.resumed is False
    report = verify_package(package, require_complete=True)
    assert report.ok, report.issues

    second = export_complete_evidence(
        package_root=package,
        track_a_block_roots=list(reversed(blocks)),
        track_b_cells_path=cells,
        algorithm_manifests=list(reversed(algorithms)),
        data_state_manifests=list(reversed(states)),
        grade_records=list(reversed(grades)),
        claim_decisions=list(reversed(claims)),
        host_role="private_grader",
    )
    assert second.resumed is True
    assert second.evidence_root == first.evidence_root
    assert second.export_receipt_sha256 == first.export_receipt_sha256


def test_export_rejects_gpu_private_grades_raw_rows_and_missing_denominators(tmp_path: Path):
    with pytest.raises(EvidenceExportError, match="forbidden on the GPU"):
        export_complete_evidence(
            package_root=PACKAGE_ROOT,
            track_a_block_roots=(),
            track_b_cells_path=tmp_path / "missing",
            algorithm_manifests=(),
            data_state_manifests=(),
            grade_records=(),
            claim_decisions=(),
            host_role="gpu_public",
        )

    package, blocks, cells, algorithms, states, grades, claims = _fixture(tmp_path)
    with pytest.raises(EvidenceExportError, match="GradeRecord objects"):
        export_complete_evidence(
            package_root=package,
            track_a_block_roots=blocks,
            track_b_cells_path=cells,
            algorithm_manifests=algorithms,
            data_state_manifests=states,
            grade_records=[grade.to_dict() for grade in grades],  # type: ignore[list-item]
            claim_decisions=claims,
            host_role="private_grader",
        )
    with pytest.raises(EvidenceExportError, match="do not exactly cover"):
        export_complete_evidence(
            package_root=package,
            track_a_block_roots=blocks,
            track_b_cells_path=cells,
            algorithm_manifests=algorithms,
            data_state_manifests=states,
            grade_records=grades[:-1],
            claim_decisions=claims,
            host_role="private_grader",
        )


def test_export_rejects_tampered_closure_before_writing_results(tmp_path: Path):
    package, blocks, cells, algorithms, states, grades, claims = _fixture(tmp_path)
    invocation = blocks[0] / "invocation.json"
    invocation_value = json.loads(invocation.read_text(encoding="utf-8"))
    _canonical(
        invocation,
        {**invocation_value, "sarvam_api_key": "sk_" + "x" * 24},
    )
    with pytest.raises(EvidenceExportError, match="secret/private-label field|credential-shaped"):
        export_complete_evidence(
            package_root=package,
            track_a_block_roots=blocks,
            track_b_cells_path=cells,
            algorithm_manifests=algorithms,
            data_state_manifests=states,
            grade_records=grades,
            claim_decisions=claims,
            host_role="private_grader",
        )
    _canonical(invocation, invocation_value)

    closure = blocks[0] / "arms" / "JOINT" / "closure.json"
    value = json.loads(closure.read_text(encoding="utf-8"))
    value["artifact_sha256"] = stable_hash({"tampered": True})
    _canonical(closure, value)
    with pytest.raises(EvidenceExportError, match="artifact hash changed"):
        export_complete_evidence(
            package_root=package,
            track_a_block_roots=blocks,
            track_b_cells_path=cells,
            algorithm_manifests=algorithms,
            data_state_manifests=states,
            grade_records=grades,
            claim_decisions=claims,
            host_role="private_grader",
        )
    assert not (package / "results/run_records.jsonl").exists()


def test_export_rejects_missing_or_unbound_execution_snapshot(tmp_path: Path):
    package, blocks, cells, algorithms, states, grades, claims = _fixture(tmp_path)
    (package / "provenance/environment.json").unlink()
    with pytest.raises(EvidenceExportError, match="execution environment/dependency snapshots"):
        export_complete_evidence(
            package_root=package,
            track_a_block_roots=blocks,
            track_b_cells_path=cells,
            algorithm_manifests=algorithms,
            data_state_manifests=states,
            grade_records=grades,
            claim_decisions=claims,
            host_role="private_grader",
        )

    package, blocks, cells, algorithms, states, grades, claims = _fixture(
        tmp_path / "unbound"
    )
    environment = json.loads(
        (package / "provenance/environment.json").read_text(encoding="utf-8")
    )
    environment["execution"]["threads_per_process"] = 7
    environment["execution"]["thread_limits"] = {
        "OMP_NUM_THREADS": "7",
        "OPENBLAS_NUM_THREADS": "7",
        "MKL_NUM_THREADS": "7",
        "NUMEXPR_NUM_THREADS": "7",
    }
    _canonical(package / "provenance/environment.json", environment)
    with pytest.raises(EvidenceExportError, match="do not all bind"):
        export_complete_evidence(
            package_root=package,
            track_a_block_roots=blocks,
            track_b_cells_path=cells,
            algorithm_manifests=algorithms,
            data_state_manifests=states,
            grade_records=grades,
            claim_decisions=claims,
            host_role="private_grader",
        )
