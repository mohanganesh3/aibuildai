from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.jsmb_v1.jsmb import CellObservation, ClosedRun, canonical_json, sha256_file
from benchmarks.jsmb_v1.jsmb.integrity import (
    EXPECTED_AGENT_SEEDS,
    EXPECTED_ARMS,
    EXPECTED_TASKS,
)
from src import jsmb_finalize
from src.jsmb_evidence_export import EvidenceExportResult, PRIVATE_GRADER_ROLE
from src.jsmb_finalize import (
    EXPECTED_TRACK_A_RUNS,
    EXPECTED_TRACK_B_CELLS,
    REGRET_DERIVATION,
    FinalizationConfig,
    FinalizationError,
    _RunArtifact,
    _ValidatedInputs,
    _read_raw_grade_ledger,
    _validate_execution_snapshot_bindings,
    regret_input_commitment,
    run_finalization,
    validate_finalization,
)
from src.jsmb_mlebench import append_hash_chained_record
from src.jsmb_statistics import FrozenReferenceFrame, TaskReference


FROZEN_AT = "2026-07-13T00:00:00Z"
CLOSED_AT = "2026-07-14T00:00:00Z"


def _metric(task_id: str) -> tuple[str, str]:
    values = {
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
        "spooky-author-identification": ("multiclass_log_loss", "minimize"),
        "text-normalization-challenge-english-language": (
            "token_accuracy",
            "maximize",
        ),
        "text-normalization-challenge-russian-language": (
            "token_accuracy",
            "maximize",
        ),
    }
    return values[task_id]


def _reference(task_id: str) -> TaskReference:
    metric, direction = _metric(task_id)
    return TaskReference.create(
        task_id=task_id,
        metric_name=metric,
        metric_direction=direction,
        median_score=0.5 if direction == "maximize" else 1.0,
        gold_score=0.9 if direction == "maximize" else 0.5,
    )


def _score(task_id: str, arm: str, seed: int, *, private: bool) -> float:
    _metric_name, direction = _metric(task_id)
    gain = {"B0": 0.00, "M": 0.04, "D": 0.02, "SEQ": 0.07, "JOINT": 0.09}[arm]
    offset = seed * 0.001 + (0.0005 if not private else 0.0)
    return (0.60 + gain + offset) if direction == "maximize" else (0.90 - gain - offset)


def _fixture(tmp_path: Path) -> tuple[_ValidatedInputs, dict[str, float]]:
    package = tmp_path / "package"
    (package / "results").mkdir(parents=True)
    (package / "provenance").mkdir()
    (package / "provenance/environment.json").write_text(
        canonical_json(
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
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (package / "provenance/dependencies.json").write_text(
        canonical_json(
            {
                "schema_version": 1,
                "snapshot_version": "jsmb-execution-snapshot-v1",
                "role": "jsmb_execution_dependencies",
                "project": {
                    "files": [
                        {
                            "path": "src/jsmb_finalize.py",
                            "bytes": 10,
                            "sha256": hashlib.sha256(b"source").hexdigest(),
                        }
                    ]
                },
                "official_references": [
                    {
                        "identity": "DataMaster",
                        "present": True,
                        "tracked_clean": True,
                        "commit": "bdecba346277bdad43c63e5003d4f9fe13689803",
                        "files": [
                            {
                                "path": "run.py",
                                "bytes": 10,
                                "sha256": hashlib.sha256(b"datamaster").hexdigest(),
                            }
                        ],
                    },
                    {
                        "identity": "MLE-Bench",
                        "present": True,
                        "tracked_clean": True,
                        "commit": "507f92e1138bb6e40dac5c6ee7a6758e6424bf97",
                        "files": [
                            {
                                "path": "mlebench/grade.py",
                                "bytes": 10,
                                "sha256": hashlib.sha256(b"mlebench").hexdigest(),
                            }
                        ],
                    },
                ],
                "python_distributions": [{"name": "pytest", "version": "1"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    environment_sha256 = sha256_file(package / "provenance/environment.json")
    dependencies_sha256 = sha256_file(package / "provenance/dependencies.json")
    private_data = tmp_path / "private-data"
    private_data.mkdir()
    config = FinalizationConfig(
        package_root=package,
        track_a_root=tmp_path / "track-a",
        track_b_cells=tmp_path / "track-b/cells.jsonl",
        reference_dir=tmp_path / "mle-bench",
        private_data_dir=private_data,
        private_work_dir=private_data / "finalization",
        algorithm_manifests=tmp_path / "algorithms.jsonl",
        data_state_manifests=tmp_path / "data-states.jsonl",
        reference_frame=tmp_path / "reference-frame.json",
        regret_compute=tmp_path / "regret.jsonl",
        claim_decisions=tmp_path / "claims.json",
        host_role=PRIVATE_GRADER_ROLE,
        bootstrap_replicates=20,
        bootstrap_seed=17,
    )
    frame = FrozenReferenceFrame.create(
        frozen_at=FROZEN_AT,
        protocol_sha256="a" * 64,
        references=[_reference(task_id) for task_id in EXPECTED_TASKS],
    )
    task_config = {
        task_id: {
            "task_id": task_id,
            "metric_name": _metric(task_id)[0],
            "metric_direction": _metric(task_id)[1],
        }
        for task_id in EXPECTED_TASKS
    }
    run_rows = []
    cost_rows = []
    closed_runs = []
    observations = []
    artifacts = {}
    private_scores: dict[str, float] = {}
    track_b_sha = "b" * 64
    regret_rows = {}
    process_cost = {"B0": 40.0, "M": 70.0, "D": 60.0, "SEQ": 100.0, "JOINT": 70.0}
    for task_id in EXPECTED_TASKS:
        metric_name, direction = _metric(task_id)
        for arm in EXPECTED_ARMS:
            for seed in EXPECTED_AGENT_SEEDS:
                root = tmp_path / "closures" / task_id / arm / str(seed)
                root.mkdir(parents=True)
                submission = root / "submission.csv"
                submission.write_text("id,prediction\n1,0.5\n", encoding="utf-8")
                public_score = _score(task_id, arm, seed, private=False)
                observation = CellObservation.create(
                    task_id=task_id,
                    arm=arm,
                    algorithm_id=f"alg-{arm.lower()}-{seed}",
                    data_state_id=f"data-{arm.lower()}-{seed}",
                    agent_seed=seed,
                    training_seed=17,
                    status="complete",
                    metric_name=metric_name,
                    metric_direction=direction,
                    metric_value=public_score,
                    predictions_sha256="1" * 64,
                    costs={
                        "process_cpu_s": process_cost[arm],
                        "gpu_s": 0.0,
                        "wall_s": process_cost[arm],
                        "max_rss_mb": 100.0,
                    },
                    sarvam_usage={"input_tokens": 0, "output_tokens": 0, "inr": 0},
                )
                closed = ClosedRun.create(
                    task_id=task_id,
                    arm=arm,
                    agent_seed=seed,
                    selected_observation_id=observation.observation_id,
                    decision_ledger_root="2" * 64,
                    submission_sha256=sha256_file(submission),
                    environment_sha256=environment_sha256,
                    dependencies_sha256=dependencies_sha256,
                    closed_at=CLOSED_AT,
                )
                closure = root / "closure.json"
                closure.write_text(
                    canonical_json(
                        {
                            "artifact_relative": "submission.csv",
                            "closed_run": closed.to_dict(),
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                artifact = _RunArtifact(
                    block_root=root,
                    closure_path=closure,
                    artifact_path=submission.resolve(),
                    closed_run=closed,
                    selected=observation,
                )
                artifacts[closed.run_id] = artifact
                closed_runs.append(closed)
                observations.append(observation)
                private_scores[closed.run_id] = _score(task_id, arm, seed, private=True)
                run_row = {
                    "agent_seed": seed,
                    "algorithm_id": observation.algorithm_id,
                    "arm": arm,
                    "attempt_failures": [],
                    "data_state_id": observation.data_state_id,
                    "metric_direction": direction,
                    "metric_name": metric_name,
                    "observation_count": 1,
                    "public_metric_value": public_score,
                    "run_id": closed.run_id,
                    "selected_observation_id": observation.observation_id,
                    "status": "complete",
                    "task_id": task_id,
                    "training_seed": 17,
                }
                cost_row = {
                    "agent_seed": seed,
                    "arm": arm,
                    "gpu_s": 0.0,
                    "max_rss_mb": 100.0,
                    "observation_count": 1,
                    "process_cpu_s": process_cost[arm],
                    "run_id": closed.run_id,
                    "sarvam_inr": 0.0,
                    "sarvam_input_tokens": 0.0,
                    "sarvam_output_tokens": 0.0,
                    "task_id": task_id,
                    "wall_s": process_cost[arm],
                }
                key = (task_id, arm, seed)
                regret_rows[key] = {
                    "task_id": task_id,
                    "arm": arm,
                    "agent_seed": seed,
                    "run_id": closed.run_id,
                    "regret_adjusted_compute": process_cost[arm],
                    "derivation": REGRET_DERIVATION,
                    "input_commitment_sha256": regret_input_commitment(
                        run_row, cost_row, track_b_sha
                    ),
                }
                run_rows.append(run_row)
                cost_rows.append(cost_row)
    inputs = _ValidatedInputs(
        config=config,
        preregistration={
            "claim_gates": {},
            "official_pins": {
                "datamaster_commit": "bdecba346277bdad43c63e5003d4f9fe13689803",
                "mle_bench_commit": "507f92e1138bb6e40dac5c6ee7a6758e6424bf97",
            },
        },
        task_config=task_config,
        block_roots=(),
        run_rows=tuple(run_rows),
        cost_rows=tuple(cost_rows),
        closed_runs=tuple(closed_runs),
        observations=tuple(observations),
        cells=tuple({"cell_id": f"cell-{index}"} for index in range(EXPECTED_TRACK_B_CELLS)),
        run_artifacts=artifacts,
        algorithms=(),
        data_states=(),
        reference_frame=frame,
        regret_rows=regret_rows,
        claim_decisions=(),
        grader_commit="507f92e1138bb6e40dac5c6ee7a6758e6424bf97",
        track_b_cells_sha256=track_b_sha,
        existing_raw_receipts=0,
        existing_grade_records=0,
    )
    assert len(inputs.run_rows) == EXPECTED_TRACK_A_RUNS
    return inputs, private_scores


def _grader(private_scores: dict[str, float], calls: list[str]):
    def grade(**kwargs):
        run_id = kwargs["run_id"]
        task_id = kwargs["task_id"]
        reference = _reference(task_id)
        direction = _metric(task_id)[1]
        calls.append(run_id)
        record = {
            "schema_version": 1,
            "role": "one_shot_private_grade",
            "task_id": task_id,
            "run_id": run_id,
            "closed_manifest_sha256": sha256_file(kwargs["closed_manifest"]),
            "submission_sha256": sha256_file(kwargs["submission"]),
            "graded_at_unix": 1_784_035_200,
            "report": {
                "competition_id": task_id,
                "score": private_scores[run_id],
                "gold_threshold": reference.gold_score,
                "silver_threshold": (reference.gold_score + reference.median_score) / 2,
                "bronze_threshold": (reference.gold_score + 2 * reference.median_score) / 3,
                "median_threshold": reference.median_score,
                "any_medal": False,
                "gold_medal": False,
                "silver_medal": False,
                "bronze_medal": False,
                "above_median": True,
                "submission_exists": True,
                "valid_submission": True,
                "is_lower_better": direction == "minimize",
                "created_at": "2026-07-14T00:00:00",
                "submission_path": str(Path(kwargs["submission"]).resolve()),
            },
            "feedback_returned_to_agent": False,
        }
        return append_hash_chained_record(kwargs["ledger"], record)

    return grade


def _exporter(calls: list[dict]):
    def export(**kwargs):
        calls.append(kwargs)
        assert len(kwargs["grade_records"]) == EXPECTED_TRACK_A_RUNS
        return EvidenceExportResult(
            package_root=Path(kwargs["package_root"]),
            evidence_root="e" * 64,
            export_receipt_sha256="f" * 64,
            run_count=EXPECTED_TRACK_A_RUNS,
            track_b_cell_count=EXPECTED_TRACK_B_CELLS,
            resumed=False,
        )

    return export


def test_full_finalizer_grades_once_analyzes_and_resumes(tmp_path: Path, monkeypatch):
    inputs, scores = _fixture(tmp_path)
    monkeypatch.setattr(jsmb_finalize, "_validate_and_load", lambda _config: inputs)
    grade_calls: list[str] = []
    export_calls: list[dict] = []

    first = run_finalization(
        inputs.config,
        grade_fn=_grader(scores, grade_calls),
        export_fn=_exporter(export_calls),
    )
    assert first.track_a_closed_runs == EXPECTED_TRACK_A_RUNS
    assert first.track_b_terminal_cells == EXPECTED_TRACK_B_CELLS
    assert first.grade_records == EXPECTED_TRACK_A_RUNS
    assert first.raw_grade_receipts == EXPECTED_TRACK_A_RUNS
    assert len(grade_calls) == EXPECTED_TRACK_A_RUNS
    assert len(export_calls) == 1
    assert (inputs.config.package_root / "results/analysis.json").is_file()
    assert (inputs.config.package_root / "results/analysis_inputs.jsonl").is_file()

    second = run_finalization(
        inputs.config,
        grade_fn=_grader(scores, grade_calls),
        export_fn=_exporter(export_calls),
    )
    assert second.analysis_sha256 == first.analysis_sha256
    assert len(grade_calls) == EXPECTED_TRACK_A_RUNS
    assert len(export_calls) == 2


def test_missing_track_b_cell_fails_before_private_grading(tmp_path: Path, monkeypatch):
    inputs, scores = _fixture(tmp_path)
    incomplete = dataclasses.replace(inputs, cells=inputs.cells[:-1])
    monkeypatch.setattr(jsmb_finalize, "_validate_and_load", lambda _config: incomplete)
    calls: list[str] = []
    with pytest.raises(FinalizationError, match="exactly 480"):
        run_finalization(incomplete.config, grade_fn=_grader(scores, calls))
    assert calls == []
    assert not incomplete.config.private_work_dir.exists()


def test_execution_snapshot_drift_fails_before_private_grading(tmp_path: Path):
    inputs, _scores = _fixture(tmp_path)
    hashes = _validate_execution_snapshot_bindings(
        inputs.config.package_root, inputs.closed_runs, inputs.preregistration
    )
    assert hashes["environment_sha256"] == inputs.closed_runs[0].environment_sha256
    path = inputs.config.package_root / "provenance/environment.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["changed"] = True
    path.write_text(canonical_json(payload) + "\n", encoding="utf-8")
    with pytest.raises(FinalizationError, match="do not bind"):
        _validate_execution_snapshot_bindings(
            inputs.config.package_root, inputs.closed_runs, inputs.preregistration
        )
    assert not inputs.config.private_work_dir.exists()


def test_non_private_host_fails_before_loading_or_grading(tmp_path: Path, monkeypatch):
    inputs, scores = _fixture(tmp_path)
    public = dataclasses.replace(inputs.config, host_role="gpu_public")
    loaded = False

    def unexpected(_config):
        nonlocal loaded
        loaded = True
        return inputs

    monkeypatch.setattr(jsmb_finalize, "_validate_and_load", unexpected)
    with pytest.raises(FinalizationError, match="private_grader"):
        run_finalization(public, grade_fn=_grader(scores, []))
    assert loaded is False


def test_duplicate_raw_grade_run_ids_fail_closed(tmp_path: Path, monkeypatch):
    inputs, scores = _fixture(tmp_path)
    monkeypatch.setattr(jsmb_finalize, "_validate_and_load", lambda _config: inputs)
    run_finalization(
        inputs.config,
        grade_fn=_grader(scores, []),
        export_fn=_exporter([]),
    )
    ledger = inputs.config.private_work_dir / "raw_mlebench_grades.jsonl"
    first = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    duplicate = {
        key: value
        for key, value in first.items()
        if key not in {"previous_sha256", "record_sha256"}
    }
    append_hash_chained_record(ledger, duplicate)
    with pytest.raises(FinalizationError, match="duplicate"):
        _read_raw_grade_ledger(ledger, inputs.run_artifacts)


def test_dry_validation_performs_no_writes(tmp_path: Path, monkeypatch):
    inputs, _scores = _fixture(tmp_path)
    monkeypatch.setattr(jsmb_finalize, "_validate_and_load", lambda _config: inputs)
    report = validate_finalization(inputs.config)
    assert report.track_a_closed_runs == EXPECTED_TRACK_A_RUNS
    assert report.track_b_terminal_cells == EXPECTED_TRACK_B_CELLS
    assert report.to_dict()["grading_performed"] is False
    assert not inputs.config.private_work_dir.exists()


def test_cli_validate_emits_machine_readable_dry_receipt(tmp_path: Path, monkeypatch, capsys):
    inputs, _scores = _fixture(tmp_path)
    monkeypatch.setattr(jsmb_finalize, "_validate_and_load", lambda _config: inputs)
    argv = [
        "validate",
        "--package-root",
        str(tmp_path / "p"),
        "--track-a-root",
        str(tmp_path / "a"),
        "--track-b-cells",
        str(tmp_path / "b"),
        "--reference-dir",
        str(tmp_path / "r"),
        "--private-data-dir",
        str(tmp_path / "d"),
        "--private-work-dir",
        str(tmp_path / "w"),
        "--algorithm-manifests",
        str(tmp_path / "am"),
        "--data-state-manifests",
        str(tmp_path / "dm"),
        "--reference-frame",
        str(tmp_path / "rf"),
        "--regret-compute",
        str(tmp_path / "rc"),
        "--claim-decisions",
        str(tmp_path / "c"),
        "--host-role",
        PRIVATE_GRADER_ROLE,
    ]
    assert jsmb_finalize.main(argv) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "dry_validation_passed"
    assert output["track_a_closed_runs"] == EXPECTED_TRACK_A_RUNS
