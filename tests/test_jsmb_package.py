from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "benchmarks" / "jsmb_v1"
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.jsmb_v1.jsmb import (  # noqa: E402
    AlgorithmManifest,
    AppendOnlyJSONL,
    CellObservation,
    ClaimRecord,
    ClosedRun,
    DataStateManifest,
    GradeRecord,
    JSMBError,
    TaskSpec,
    build_evidence_manifest,
    canonical_json,
    compute_evidence_root,
    record_from_dict,
    sha256_file,
    stable_hash,
    verify_evidence_manifest,
    verify_failure_accounting,
    verify_package,
    verify_source_decision,
)


GIT_COMMIT = "5" * 40
MLE_BENCH_COMMIT = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"


def digest(character: str) -> str:
    return character * 64


def make_algorithm(**overrides) -> AlgorithmManifest:
    values = {
        "task_id": "spooky-author-identification",
        "producer_identity": "a_open",
        "agent_seed": 0,
        "plan_sha256": digest("1"),
        "compiler_grammar_sha256": digest("2"),
        "code_sha256": digest("3"),
        "config_sha256": digest("4"),
        "tuning_history_sha256": digest("5"),
        "oof_predictions_sha256": digest("6"),
        "inference_entrypoint": "generated/infer.py",
        "submission_entrypoint": "generated/submit.py",
        "capabilities": ("cpu", "predict_proba"),
    }
    values.update(overrides)
    return AlgorithmManifest.create(**values)


def make_data(**overrides) -> DataStateManifest:
    values = {
        "task_id": "spooky-author-identification",
        "producer_identity": "released_datamaster",
        "agent_seed": 0,
        "algorithm_code_sha256": digest("3"),
        "loader_sha256": digest("7"),
        "data_artifact_sha256": digest("8"),
        "node_ids": ("initial0", "red0", "red1", "black0", "black1"),
        "node_stages": ("initial", "red", "red", "black", "black"),
        "ancestry": ("initial0", "red0", "red1", "black0", "black1"),
        "accepted_source_ids": ("uci_sms",),
        "rejected_source_ids": ("kaggle_rehost",),
        "source_licenses": {"uci_sms": "CC-BY-4.0"},
        "provenance_sha256": digest("9"),
        "overlap_audit_sha256": digest("a"),
        "overlap_audit_passed": True,
    }
    values.update(overrides)
    return DataStateManifest.create(**values)


def make_observation(**overrides) -> CellObservation:
    values = {
        "task_id": "spooky-author-identification",
        "arm": "JOINT",
        "algorithm_id": make_algorithm().algorithm_id,
        "data_state_id": make_data().data_state_id,
        "agent_seed": 0,
        "training_seed": 17,
        "status": "complete",
        "metric_name": "multiclass_log_loss",
        "metric_direction": "minimize",
        "metric_value": 0.19931,
        "predictions_sha256": digest("b"),
        "costs": {"process_cpu_s": 12.5, "wall_s": 8.0, "max_rss_mb": 512.0},
        "sarvam_usage": {"input_tokens": 1000, "output_tokens": 100, "inr": 0.5},
    }
    values.update(overrides)
    return CellObservation.create(**values)


def write_canonical_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8")


def rebuild_evidence(root: Path) -> None:
    include = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name not in {"manifest.json", "EVIDENCE_ROOT"}
        and not path.name.startswith(".")
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    ]
    manifest = build_evidence_manifest(root, include)
    (root / "evidence" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "evidence" / "EVIDENCE_ROOT").write_text(compute_evidence_root(manifest) + "\n", encoding="utf-8")


def write_released_preflight(root: Path, prereg) -> None:
    summaries = []
    for task in (item["task_id"] for item in json.loads((root / "protocol/tasks.json").read_text(encoding="utf-8"))["tasks"]):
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
        path = root / "provenance/released_b0_preflight" / f"{task}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(canonical_json(report) + "\n", encoding="utf-8")
        summaries.append(
            {"task_id": task, "status": "ready", "report_sha256": report["report_sha256"]}
        )
    index = {
        "schema_version": 1,
        "version": "jsmb-released-b0-preflight-v1",
        "tasks": summaries,
        "ready": len(summaries),
        "censored": 0,
        "training_started": False,
        "private_score_accessed": False,
        "network_accessed": False,
    }
    (root / "provenance/released_b0_preflight/index.json").write_text(
        canonical_json(index | {"index_sha256": stable_hash(index)}) + "\n",
        encoding="utf-8",
    )


def materialize_complete_package(tmp_path: Path) -> Path:
    root = tmp_path / "complete-jsmb"
    shutil.copytree(PACKAGE_ROOT, root)
    tasks_payload = json.loads((root / "protocol" / "tasks.json").read_text(encoding="utf-8"))
    task_config = {}
    for task in tasks_payload["tasks"]:
        task["rules_sha256"] = stable_hash({"rules": task["task_id"], "version": 1})
        task["public_split_sha256"] = stable_hash({"split": task["task_id"], "version": 1})
        task_config[task["task_id"]] = task
    (root / "protocol" / "tasks.json").write_text(json.dumps(tasks_payload, indent=2) + "\n", encoding="utf-8")

    prereg = json.loads((root / "protocol" / "preregistration.json").read_text(encoding="utf-8"))
    environment_payload = {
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
    }
    dependencies_payload = {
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
    }
    (root / "provenance" / "environment.json").write_text(
        canonical_json(environment_payload) + "\n", encoding="utf-8"
    )
    (root / "provenance" / "dependencies.json").write_text(
        canonical_json(dependencies_payload) + "\n", encoding="utf-8"
    )
    environment_sha256 = sha256_file(root / "provenance" / "environment.json")
    dependencies_sha256 = sha256_file(root / "provenance" / "dependencies.json")
    write_released_preflight(root, prereg)
    systems = ["B0", "M", "D", "SEQ", "JOINT"]
    seeds = [0, 1, 2]
    failed_key = (tasks_payload["tasks"][0]["task_id"], "JOINT", 2)
    censored_key = (tasks_payload["tasks"][1]["task_id"], "M", 1)
    run_rows = []
    cost_rows = []
    failure_rows = []
    closed_runs = AppendOnlyJSONL(root / "submissions" / "closed_runs.jsonl", "closed_run")
    algorithms = AppendOnlyJSONL(root / "provenance" / "algorithms.jsonl", "algorithm_manifest")
    data_states = AppendOnlyJSONL(root / "provenance" / "data_states.jsonl", "data_state_manifest")
    for task in tasks_payload["tasks"]:
        for arm in systems:
            for seed in seeds:
                key = (task["task_id"], arm, seed)
                status = "failed" if key == failed_key else "censored" if key == censored_key else "complete"
                identity = {"task": key[0], "arm": arm, "seed": seed}
                algorithm_id = None
                data_state_id = None
                if arm == "JOINT" and status == "complete":
                    algorithm = AlgorithmManifest.create(
                        task_id=key[0],
                        producer_identity="a_open",
                        agent_seed=seed,
                        plan_sha256=stable_hash({"plan": identity}),
                        compiler_grammar_sha256=stable_hash({"grammar": 1}),
                        code_sha256=stable_hash({"code": identity}),
                        config_sha256=stable_hash({"config": identity}),
                        tuning_history_sha256=stable_hash({"tuning": identity}),
                        oof_predictions_sha256=stable_hash({"oof": identity}),
                        inference_entrypoint=f"generated/{key[0]}/{seed}/infer.py",
                        submission_entrypoint=f"generated/{key[0]}/{seed}/submit.py",
                        capabilities=("cpu", "predict_proba"),
                    )
                    algorithms.append(algorithm)
                    data_state = DataStateManifest.create(
                        task_id=key[0],
                        producer_identity="released_datamaster",
                        agent_seed=seed,
                        algorithm_code_sha256=algorithm.code_sha256,
                        loader_sha256=stable_hash({"loader": key[0]}),
                        data_artifact_sha256=stable_hash({"data": identity}),
                        node_ids=("initial0", "red0", "red1", "black0", "black1"),
                        node_stages=("initial", "red", "red", "black", "black"),
                        ancestry=("initial0", "red0", "red1", "black0", "black1"),
                        accepted_source_ids=(),
                        rejected_source_ids=(),
                        source_licenses={},
                        provenance_sha256=stable_hash({"provenance": identity}),
                        overlap_audit_sha256=stable_hash({"overlap": identity}),
                        overlap_audit_passed=True,
                    )
                    data_states.append(data_state)
                    algorithm_id = algorithm.algorithm_id
                    data_state_id = data_state.data_state_id
                closed = ClosedRun.create(
                    task_id=key[0],
                    arm=arm,
                    agent_seed=seed,
                    selected_observation_id="obs_" + stable_hash({"observation": identity}),
                    decision_ledger_root=stable_hash({"decisions": identity}),
                    submission_sha256=stable_hash({"submission_or_failure_receipt": identity, "status": status}),
                    environment_sha256=environment_sha256,
                    dependencies_sha256=dependencies_sha256,
                    closed_at="2026-07-13T08:00:00Z",
                )
                closed_runs.append(closed)
                run_rows.append(
                    {
                        "agent_seed": seed,
                        "algorithm_id": algorithm_id,
                        "arm": arm,
                        "data_state_id": data_state_id,
                        "run_id": closed.run_id,
                        "status": status,
                        "task_id": key[0],
                    }
                )
                cost_rows.append(
                    {
                        "agent_seed": seed,
                        "arm": arm,
                        "gpu_s": 0.0,
                        "max_rss_mb": 512.0,
                        "process_cpu_s": 10.0,
                        "sarvam_inr": 0.0,
                        "sarvam_input_tokens": 0,
                        "sarvam_output_tokens": 0,
                        "task_id": key[0],
                        "wall_s": 8.0,
                    }
                )
                if status != "complete":
                    failure_rows.append(
                        {
                            "agent_seed": seed,
                            "arm": arm,
                            "failure_class": "runtime_failure" if status == "failed" else "budget_censoring",
                            "failure_message": "The frozen attempt terminated without a valid private submission.",
                            "status": status,
                            "task_id": key[0],
                        }
                    )
    write_canonical_jsonl(root / "results" / "run_records.jsonl", run_rows)
    write_canonical_jsonl(root / "results" / "costs.jsonl", cost_rows)
    write_canonical_jsonl(root / "results" / "failures.jsonl", failure_rows)

    cell_rows = []
    for task_id in prereg["track_b"]["tasks"]:
        for model_index in range(prereg["track_b"]["model_states"]):
            for data_state in prereg["track_b"]["data_states"]:
                for training_seed in prereg["training_seeds"]:
                    identity = {
                        "task": task_id,
                        "model": model_index,
                        "data": data_state,
                        "seed": training_seed,
                    }
                    cell_rows.append(
                        {
                            "cell_id": "cell_" + stable_hash(identity),
                            "costs": {"gpu_s": 0.0, "max_rss_mb": 256.0, "process_cpu_s": 2.0, "wall_s": 1.5},
                            "data_state": data_state,
                            "model_state": f"model_{model_index}",
                            "status": "complete",
                            "task_id": task_id,
                            "training_seed": training_seed,
                        }
                    )
    write_canonical_jsonl(root / "results" / "cells.jsonl", cell_rows)

    grades = AppendOnlyJSONL(root / "results" / "private_scores.jsonl", "grade_record")
    for run in run_rows:
        complete = run["status"] == "complete"
        config = task_config[run["task_id"]]
        grades.append(
            GradeRecord.create(
                run_id=run["run_id"],
                task_id=run["task_id"],
                grader_commit=MLE_BENCH_COMMIT,
                grader_receipt_sha256=stable_hash({"receipt": run["run_id"]}),
                graded_at="2026-07-13T09:00:00Z",
                metric_name=config["metric_name"],
                metric_direction=config["metric_direction"],
                private_score=0.5 if complete else None,
                normalized_gain=0.1 if complete else None,
                medal="bronze" if complete else "not_graded",
                valid_submission=complete,
                failure_class=None if complete else "invalid_or_missing_submission",
            )
        )

    analysis_payload = {
        "schema_version": 1,
        "analysis_version": "synthetic-complete-package-fixture",
        "input_observation_count": 120,
    }
    (root / "results" / "analysis.json").write_text(
        canonical_json(analysis_payload) + "\n", encoding="utf-8"
    )
    gate_version = "jsmb-v1-preregistered-gates-1"
    gate_outcomes = [
        {
            "gate": gate,
            "status": "failed",
            "criterion": criterion,
            "values": {"synthetic_fixture": True},
        }
        for gate, criterion in prereg["claim_gates"].items()
    ]
    unsigned_gate_evaluation = {
        "schema_version": 1,
        "gate_evaluator_version": gate_version,
        "outcomes": gate_outcomes,
    }
    gate_evaluation_sha = stable_hash(unsigned_gate_evaluation)
    (root / "results" / "gate_evaluation.json").write_text(
        canonical_json(
            unsigned_gate_evaluation
            | {"evaluation_sha256": gate_evaluation_sha}
        )
        + "\n",
        encoding="utf-8",
    )
    run_hash = sha256_file(root / "results" / "run_records.jsonl")
    claims = AppendOnlyJSONL(root / "evidence" / "claims.jsonl", "claim_record")
    for outcome in gate_outcomes:
        gate = outcome["gate"]
        claims.append(
            ClaimRecord.create(
                statement=(
                    f"{prereg['claim_gates'][gate]} — automatic verdict: failed"
                ),
                claim_kind="result",
                status="failed",
                values={
                    "gate": gate,
                    **outcome["values"],
                    "gate_evaluator_version": gate_version,
                    "gate_evaluation_sha256": gate_evaluation_sha,
                },
                artifact_hashes={"results/run_records.jsonl": run_hash},
                destinations=("scorecard",),
                created_at="2026-07-13T10:00:00Z",
            )
        )
    rebuild_evidence(root)
    return root


def test_canonical_json_and_content_hash_are_deterministic_and_fail_closed():
    assert canonical_json({"b": [2, 1], "a": "é"}) == '{"a":"é","b":[2,1]}'
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
    with pytest.raises(JSMBError, match="non-finite"):
        canonical_json({"bad": float("nan")})
    with pytest.raises(JSMBError, match="unsupported"):
        canonical_json({"bad": {1, 2}})


def test_task_spec_is_deeply_immutable_content_addressed_and_tamper_evident():
    task = TaskSpec.create(
        task_id="spooky-author-identification",
        competition="spooky-author-identification",
        modality="text",
        metric_name="multiclass_log_loss",
        metric_direction="minimize",
        submission_schema={"kind": "csv", "columns": ["id", "EAP", "HPL", "MWS"]},
        public_split_sha256=digest("1"),
        rules_sha256=digest("2"),
        resource_budget={"wall_seconds": 5400, "cpu_threads": 8, "memory_gb": 32},
        grader_commit=GIT_COMMIT,
        development_overlap=True,
    )
    assert TaskSpec.from_dict(task.to_dict()) == task
    with pytest.raises(TypeError):
        task.resource_budget["wall_seconds"] = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        task.task_id = "changed"
    tampered = task.to_dict()
    tampered["metric_direction"] = "maximize"
    with pytest.raises(JSMBError, match="does not match"):
        TaskSpec.from_dict(tampered)


def test_algorithm_manifest_round_trip_rejects_secrets_and_identity_drift():
    algorithm = make_algorithm(capabilities=("predict_proba", "cpu", "cpu"))
    assert algorithm.capabilities == ("cpu", "predict_proba")
    assert record_from_dict("algorithm_manifest", algorithm.to_dict()) == algorithm
    secret = make_algorithm().to_dict()
    secret["inference_entrypoint"] = "sk_" + "x" * 24
    with pytest.raises(JSMBError, match="credential-shaped"):
        AlgorithmManifest.from_dict(secret)
    with pytest.raises(JSMBError, match="producer"):
        make_algorithm(producer_identity="official_aibuildai_style")
    with pytest.raises(JSMBError, match="frozen seeds"):
        make_algorithm(agent_seed=3)
    with pytest.raises(JSMBError, match="frozen seeds"):
        make_algorithm(agent_seed=1.0)


def test_datamaster_manifest_enforces_real_tree_source_licence_and_abstention_rules():
    state = make_data()
    assert DataStateManifest.from_dict(state.to_dict()) == state
    with pytest.raises(JSMBError, match=r"initial \+ two red \+ two black"):
        make_data(
            node_ids=("i", "r", "b"),
            node_stages=("initial", "red", "black"),
            ancestry=("i", "r", "b"),
        )
    with pytest.raises(JSMBError, match="licence"):
        make_data(source_licenses={})
    with pytest.raises(JSMBError, match="overlap audit"):
        make_data(overlap_audit_passed=False)
    abstention = make_data(
        node_ids=("initial0", "terminal0"),
        node_stages=("initial", "terminal"),
        ancestry=("initial0", "terminal0"),
        accepted_source_ids=(),
        source_licenses={},
        abstained=True,
        abstention_reason="No legally admissible compatible source remained.",
    )
    assert abstention.abstained is True


def test_observation_closed_run_grade_and_claim_are_strictly_validated():
    observation = make_observation()
    assert CellObservation.from_dict(observation.to_dict()) == observation
    with pytest.raises(JSMBError, match="non-finite|finite metric"):
        make_observation(metric_value=float("nan"))
    failed = make_observation(
        status="failed",
        metric_value=None,
        predictions_sha256=None,
        failure_class="timeout",
        failure_message="Process exceeded the frozen wall-time limit.",
    )
    assert failed.metric_value is None
    with pytest.raises(JSMBError, match="missing required"):
        make_observation(costs={"wall_s": 1})

    run = ClosedRun.create(
        task_id=observation.task_id,
        arm="JOINT",
        agent_seed=0,
        selected_observation_id=observation.observation_id,
        decision_ledger_root=digest("c"),
        submission_sha256=digest("d"),
        environment_sha256=digest("e"),
        dependencies_sha256=digest("f"),
        closed_at="2026-07-13T08:00:00Z",
    )
    assert ClosedRun.from_dict(run.to_dict()) == run
    grade = GradeRecord.create(
        run_id=run.run_id,
        task_id=run.task_id,
        grader_commit=GIT_COMMIT,
        grader_receipt_sha256=digest("1"),
        graded_at="2026-07-13T09:00:00Z",
        metric_name="multiclass_log_loss",
        metric_direction="minimize",
        private_score=0.2,
        normalized_gain=0.4,
        medal="silver",
        valid_submission=True,
    )
    assert GradeRecord.from_dict(grade.to_dict()) == grade
    with pytest.raises(JSMBError, match="cannot carry private"):
        GradeRecord.create(
            run_id=run.run_id,
            task_id=run.task_id,
            grader_commit=GIT_COMMIT,
            grader_receipt_sha256=digest("1"),
            graded_at="2026-07-13T09:00:00Z",
            metric_name="multiclass_log_loss",
            metric_direction="minimize",
            private_score=0.2,
            normalized_gain=None,
            medal="not_graded",
            valid_submission=False,
            failure_class="invalid_schema",
        )
    claim = ClaimRecord.create(
        statement="JOINT completed this run.",
        claim_kind="result",
        status="supported",
        values={"completed": 1},
        artifact_hashes={"results/run.json": digest("2")},
        destinations=("report.page.2", "deck.slide.2"),
        created_at="2026-07-13T10:00:00Z",
    )
    assert ClaimRecord.from_dict(claim.to_dict()) == claim


def test_append_only_ledger_round_trip_duplicate_and_prior_byte_tampering(tmp_path: Path):
    path = tmp_path / "algorithms.jsonl"
    ledger = AppendOnlyJSONL(path, "algorithm_manifest")
    first = make_algorithm(agent_seed=0)
    second = make_algorithm(agent_seed=1)
    root1 = ledger.append(first)
    root2 = ledger.append(second)
    assert root1 != root2 == ledger.root_hash
    assert ledger.read() == [first, second]
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(JSMBError, match="duplicate"):
        ledger.append(first)

    raw = path.read_bytes()
    path.write_bytes(raw.replace(b'"agent_seed":0', b'"agent_seed":2', 1))
    with pytest.raises(JSMBError, match="event hash|content"):
        ledger.read()

    partial = tmp_path / "partial.jsonl"
    partial.write_bytes(b"{}")
    with pytest.raises(JSMBError, match="partial"):
        AppendOnlyJSONL(partial, "algorithm_manifest").read()


def test_source_decision_gate_rejects_rehosts_labels_licence_and_overlap():
    accepted = {
        "source_id": "uci_sms",
        "decision": "used",
        "approved": True,
        "license_id": "CC-BY-4.0",
        "overlap_audit_passed": True,
        "is_competition_rehost": False,
        "contains_test_labels": False,
    }
    verify_source_decision(accepted)
    for field, value, message in (
        ("approved", False, "not approved"),
        ("license_id", "", "no licence"),
        ("overlap_audit_passed", False, "overlap"),
        ("is_competition_rehost", True, "rehosts"),
        ("contains_test_labels", True, "test labels"),
    ):
        invalid = {**accepted, field: value}
        with pytest.raises(JSMBError, match=message):
            verify_source_decision(invalid)
    rejected = {**accepted, "decision": "rejected", "approved": False, "license_id": ""}
    verify_source_decision(rejected)


def test_failure_accounting_keeps_failures_and_censored_runs_in_denominator():
    expected = [("task1", "B0", 1), ("task1", "M", 1), ("task1", "D", 1)]
    records = [
        {"task_id": "task1", "arm": "B0", "agent_seed": 1, "status": "complete"},
        {"task_id": "task1", "arm": "M", "agent_seed": 1, "status": "failed"},
        {"task_id": "task1", "arm": "D", "agent_seed": 1, "status": "censored"},
    ]
    assert verify_failure_accounting(records, expected) == {"complete": 1, "failed": 1, "censored": 1, "total": 3}
    with pytest.raises(JSMBError, match="denominator mismatch"):
        verify_failure_accounting(records[:-1], expected)
    with pytest.raises(JSMBError, match="duplicate"):
        verify_failure_accounting(records + [records[0]], expected)


def test_evidence_manifest_detects_content_tampering_and_unsafe_paths(tmp_path: Path):
    root = tmp_path / "package"
    (root / "protocol").mkdir(parents=True)
    artifact = root / "protocol" / "frozen.json"
    artifact.write_text('{"frozen":true}\n', encoding="utf-8")
    manifest = build_evidence_manifest(root, ["protocol/frozen.json"])
    (root / "evidence").mkdir()
    (root / "evidence" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "evidence" / "EVIDENCE_ROOT").write_text(compute_evidence_root(manifest) + "\n", encoding="utf-8")
    assert verify_evidence_manifest(root).ok
    artifact.write_text('{"frozen":false}\n', encoding="utf-8")
    report = verify_evidence_manifest(root)
    assert not report.ok
    assert any("mismatch" in issue for issue in report.issues)
    with pytest.raises(JSMBError, match="unsafe"):
        build_evidence_manifest(root, ["../escape"])


def test_package_verifier_accepts_frozen_skeleton_and_detects_secret_private_labels_and_untracked_artifacts(tmp_path: Path):
    manifest = json.loads(
        (PACKAGE_ROOT / "evidence" / "manifest.json").read_text(encoding="utf-8")
    )
    declared_paths = {entry["path"] for entry in manifest["files"]}
    required_managed_paths = {
        "protocol/amendment_v1_1.json",
        "protocol/amendment_v1_2.json",
        "protocol/amendment_v1_3.json",
        "protocol/amendment_v1_4.json",
        "protocol/amendment_v1_5.json",
        "protocol/amendment_v1_6.json",
        "protocol/amendment_v1_7.json",
        "protocol/amendment_v1_8.json",
        "protocol/amendment_v1_9.json",
        "protocol/amendment_v2_0.json",
        "protocol/amendment_v2_1.json",
        "protocol/amendment_v2_2.json",
        "protocol/invalidation_v1_6_track_a.json",
        "protocol/invalidation_v1_7_prelaunch.json",
        "protocol/invalidation_v1_8_prelaunch.json",
        "protocol/invalidation_v1_9_production_context.json",
        "protocol/invalidation_v2_1_denoising_materialization.json",
        "protocol/interruption_v1_2_nomad_seed1.json",
        "protocol/interruption_v1_3_nomad_seed1.json",
        "protocol/interruption_v1_4_nomad_seed1.json",
        "protocol/interruption_v1_5_nomad_seed1.json",
        "protocol/ledger_migration_v1.json",
        "provenance/snapshot.json",
        "provenance/environment.json",
        "provenance/dependencies.json",
        "provenance/released_b0_preflight/index.json",
        "provenance/released_b0_preflight/aerial-cactus-identification.json",
        "provenance/released_b0_preflight/denoising-dirty-documents.json",
        "provenance/released_b0_preflight/jigsaw-toxic-comment-classification-challenge.json",
        "provenance/released_b0_preflight/leaf-classification.json",
        "provenance/released_b0_preflight/nomad2018-predict-transparent-conductors.json",
        "provenance/released_b0_preflight/spooky-author-identification.json",
        "provenance/released_b0_preflight/text-normalization-challenge-english-language.json",
        "provenance/released_b0_preflight/text-normalization-challenge-russian-language.json",
    }
    assert required_managed_paths <= declared_paths
    pristine = verify_package(PACKAGE_ROOT)
    assert pristine.ok, pristine.issues
    copied = tmp_path / "jsmb"
    shutil.copytree(PACKAGE_ROOT, copied)
    leak = copied / "results" / "private_labels.json"
    leak.write_text(json.dumps({"api_key": "sk_" + "z" * 24, "private_labels": [0, 1]}), encoding="utf-8")
    (copied / "submissions" / "debug.csv").write_text("id,y_test\n1,0\n", encoding="utf-8")
    (copied / "protocol" / "unfrozen_override.json").write_text("{}\n", encoding="utf-8")
    report = verify_package(copied)
    assert not report.ok
    assert any("secret-shaped" in issue for issue in report.issues)
    assert any("private-label" in issue for issue in report.issues)
    assert any("absent from evidence manifest" in issue for issue in report.issues)
    assert any("immutable package file" in issue for issue in report.issues)


def test_protocol_hash_chain_detects_nested_reference_and_self_hash_tampering(
    tmp_path: Path,
) -> None:
    nested = tmp_path / "nested"
    shutil.copytree(PACKAGE_ROOT, nested)
    amendment_path = nested / "protocol" / "amendment_v1_6.json"
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    expected = amendment["source_artifacts"]["amendment_v1_5_file_sha256"]
    amendment["source_artifacts"]["amendment_v1_5_file_sha256"] = (
        ("0" if expected[0] != "0" else "1") + expected[1:]
    )
    committed = dict(amendment)
    committed.pop("amendment_sha256")
    amendment["amendment_sha256"] = stable_hash(committed)
    amendment_path.write_text(json.dumps(amendment, indent=2) + "\n", encoding="utf-8")
    rebuild_evidence(nested)
    nested_report = verify_package(nested)
    assert not nested_report.ok
    assert any(
        "protocol source artifact hash mismatch" in issue
        for issue in nested_report.issues
    )

    self_hash = tmp_path / "self-hash"
    shutil.copytree(PACKAGE_ROOT, self_hash)
    interruption_path = (
        self_hash / "protocol" / "interruption_v1_5_nomad_seed1.json"
    )
    interruption = json.loads(interruption_path.read_text(encoding="utf-8"))
    receipt = interruption["receipt_sha256"]
    interruption["receipt_sha256"] = (
        ("0" if receipt[0] != "0" else "1") + receipt[1:]
    )
    interruption_path.write_text(
        json.dumps(interruption, indent=2) + "\n", encoding="utf-8"
    )
    rebuild_evidence(self_hash)
    self_report = verify_package(self_hash)
    assert not self_report.ok
    assert any(
        "protocol self-commitment mismatch" in issue
        for issue in self_report.issues
    )


def test_complete_verifier_rejects_unmaterialized_skeleton_and_missing_evidence_classes():
    prereg = json.loads((PACKAGE_ROOT / "protocol" / "preregistration.json").read_text(encoding="utf-8"))
    assert prereg["agent_seeds"] == [0, 1, 2]
    report = verify_package(PACKAGE_ROOT, require_complete=True)
    assert not report.ok
    # Rule/public hashes are now genuinely materialized for all accepted tasks;
    # the skeleton remains incomplete only because no scientific results were
    # manufactured before execution.
    assert not any("null or invalid rules_sha256" in issue for issue in report.issues)
    assert not any("null or invalid public_split_sha256" in issue for issue in report.issues)
    assert any("run_records.jsonl" in issue for issue in report.issues)
    assert any("costs.jsonl" in issue for issue in report.issues)
    assert any("failures.jsonl" in issue for issue in report.issues)
    assert any("closed_runs.jsonl" in issue for issue in report.issues)
    assert any("algorithms.jsonl" in issue for issue in report.issues)
    assert any("data_states.jsonl" in issue for issue in report.issues)
    # Managed released-B0 preflight evidence is now materialized; only the
    # not-yet-executed scientific result classes should remain incomplete.
    assert not any("released_b0_preflight/index.json" in issue for issue in report.issues)
    assert any("analysis.json" in issue for issue in report.issues)
    assert any("gate_evaluation.json" in issue for issue in report.issues)
    assert any("claims.jsonl" in issue for issue in report.issues)


def test_complete_verifier_accepts_exact_120_run_and_480_cell_evidence(tmp_path: Path):
    complete = materialize_complete_package(tmp_path)
    report = verify_package(complete, require_complete=True)
    assert report.ok, report.issues


def test_complete_verifier_rejects_missing_and_unbound_execution_snapshots(tmp_path: Path):
    complete = materialize_complete_package(tmp_path / "missing")
    (complete / "provenance/environment.json").unlink()
    rebuild_evidence(complete)
    report = verify_package(complete, require_complete=True)
    assert any("provenance/environment.json" in issue for issue in report.issues)

    complete = materialize_complete_package(tmp_path / "unbound")
    path = complete / "provenance/environment.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["execution"]["threads_per_process"] = 7
    payload["execution"]["thread_limits"] = {
        "OMP_NUM_THREADS": "7",
        "OPENBLAS_NUM_THREADS": "7",
        "MKL_NUM_THREADS": "7",
        "NUMEXPR_NUM_THREADS": "7",
    }
    path.write_text(canonical_json(payload) + "\n", encoding="utf-8")
    rebuild_evidence(complete)
    report = verify_package(complete, require_complete=True)
    assert any("snapshot hash disagrees" in issue for issue in report.issues)


def test_complete_verifier_rejects_tampered_released_b0_preflight(tmp_path: Path):
    complete = materialize_complete_package(tmp_path)
    task = json.loads((complete / "protocol/tasks.json").read_text(encoding="utf-8"))["tasks"][0]["task_id"]
    report_path = complete / "provenance/released_b0_preflight" / f"{task}.json"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["checks"][0]["status"] = "censored"
    report_path.write_text(canonical_json(payload) + "\n", encoding="utf-8")
    rebuild_evidence(complete)
    report = verify_package(complete, require_complete=True)
    assert any("released B0 preflight" in issue for issue in report.issues)


def test_complete_verifier_rejects_cost_failure_claim_gaps_and_placeholder_digests(tmp_path: Path):
    complete = materialize_complete_package(tmp_path)
    cost_path = complete / "results" / "costs.jsonl"
    original_costs = [json.loads(line) for line in cost_path.read_text(encoding="utf-8").splitlines()]
    write_canonical_jsonl(cost_path, original_costs[:-1])
    rebuild_evidence(complete)
    report = verify_package(complete, require_complete=True)
    assert any("cost coverage mismatch" in issue for issue in report.issues)

    write_canonical_jsonl(cost_path, original_costs)
    failure_path = complete / "results" / "failures.jsonl"
    original_failures = failure_path.read_text(encoding="utf-8")
    failure_path.write_text(original_failures.splitlines(keepends=True)[0], encoding="utf-8")
    rebuild_evidence(complete)
    report = verify_package(complete, require_complete=True)
    assert any("failure preservation mismatch" in issue for issue in report.issues)

    failure_path.write_text(original_failures, encoding="utf-8")
    claims_path = complete / "evidence" / "claims.jsonl"
    original_claims = claims_path.read_text(encoding="utf-8")
    claims_path.write_text("".join(original_claims.splitlines(keepends=True)[:-1]), encoding="utf-8")
    rebuild_evidence(complete)
    report = verify_package(complete, require_complete=True)
    assert any("claim-gate coverage mismatch" in issue for issue in report.issues)

    claims_path.write_text(original_claims, encoding="utf-8")
    original_costs[0]["artifact_sha256"] = "0" * 64
    write_canonical_jsonl(cost_path, original_costs)
    rebuild_evidence(complete)
    report = verify_package(complete, require_complete=True)
    assert any("placeholder digest" in issue for issue in report.issues)


def test_claim_verification_detects_wrong_artifact_hash(tmp_path: Path):
    copied = tmp_path / "jsmb"
    shutil.copytree(PACKAGE_ROOT, copied)
    artifact = copied / "results" / "score.json"
    artifact.write_text('{"score":0.5}\n', encoding="utf-8")
    claim = ClaimRecord.create(
        statement="The score is 0.5.",
        claim_kind="result",
        status="supported",
        values={"score": 0.5},
        artifact_hashes={"results/score.json": digest("f")},
        destinations=("report.page.2",),
        created_at="2026-07-13T10:00:00Z",
    )
    AppendOnlyJSONL(copied / "evidence" / "claims.jsonl", "claim_record").append(claim)
    include = [
        path.relative_to(copied).as_posix()
        for path in copied.rglob("*")
        if path.is_file()
        and path.name not in {"manifest.json", "EVIDENCE_ROOT"}
        and not path.name.startswith(".")
    ]
    manifest = build_evidence_manifest(copied, include)
    (copied / "evidence" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (copied / "evidence" / "EVIDENCE_ROOT").write_text(compute_evidence_root(manifest) + "\n", encoding="utf-8")
    report = verify_package(copied)
    assert not report.ok
    assert any("cites missing/mismatched artifact" in issue for issue in report.issues)


def test_complete_verifier_rejects_resealed_false_supported_gate(tmp_path: Path):
    complete = materialize_complete_package(tmp_path)
    claims_path = complete / "evidence" / "claims.jsonl"
    records = AppendOnlyJSONL(claims_path, "claim_record").read()
    original = records[0]
    gate = str(original.values["gate"])
    prereg = json.loads(
        (complete / "protocol/preregistration.json").read_text(encoding="utf-8")
    )
    records[0] = ClaimRecord.create(
        statement=f"{prereg['claim_gates'][gate]} — automatic verdict: supported",
        claim_kind=original.claim_kind,
        status="supported",
        values=dict(original.values),
        artifact_hashes=dict(original.artifact_hashes),
        destinations=original.destinations,
        created_at=original.created_at,
    )
    claims_path.unlink()
    ledger = AppendOnlyJSONL(claims_path, "claim_record")
    for record in records:
        ledger.append(record)
    # An attacker can rebuild outer hashes; the verifier must still recompute
    # the binding to the automatic gate outcome.
    rebuild_evidence(complete)
    report = verify_package(complete, require_complete=True)
    assert not report.ok
    assert any("contradicts automatic gate" in issue for issue in report.issues)


def test_cli_smoke_and_verify_are_offline_and_deterministic():
    smoke = subprocess.run(
        [sys.executable, "-m", "benchmarks.jsmb_v1.jsmb.cli", "smoke"],
        cwd=PACKAGE_ROOT.parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert smoke.returncode == 0, smoke.stderr
    assert json.loads(smoke.stdout)["ok"] is True
    verify = subprocess.run(
        [sys.executable, "-m", "benchmarks.jsmb_v1.jsmb.cli", "verify", "--root", str(PACKAGE_ROOT)],
        cwd=PACKAGE_ROOT.parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert verify.returncode == 0, verify.stdout + verify.stderr
    payload = json.loads(verify.stdout)
    assert payload["ok"] is True
    assert payload["checked_files"] >= 16


def test_standalone_verify_wrapper_forwards_complete_flag():
    completed = subprocess.run(
        [
            sys.executable,
            "benchmarks/jsmb_v1/scripts/verify.py",
            "--complete",
        ],
        cwd=PACKAGE_ROOT.parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload["ok"] is False
    assert payload["issues"]
