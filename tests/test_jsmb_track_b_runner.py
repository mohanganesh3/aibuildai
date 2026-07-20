from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from src.jsmb_aopen import TaskContext, compile_candidate, run_mock_planning
from src.jsmb_physical import PhysicalTask, PublicFold, PublicTrainingData
from src.jsmb_track_b import canonical_json, stable_hash
from src.jsmb_track_b_runner import (
    CellExecutionFailure,
    EXPECTED_PHYSICAL_CELLS,
    LOCKED_DATA_STATES,
    LOCKED_MODEL_STATES,
    LOCKED_TASKS,
    LOCKED_TRAINING_SEEDS,
    TrackAClosureReceipt,
    TrackAClosureRequiredError,
    TrackBExecutionResult,
    TrackBMatrixNotSealedError,
    TrackBPhysicalRunner,
    TrackBPolicyMatrixError,
    TrackBProviders,
    TrackBPublicData,
    TrackBResumeDriftError,
    TrackBRunnerConfig,
    TrackBRunnerError,
)


def _sha(label: str) -> str:
    return stable_hash({"test_identity": label})


def _training(task_id: str, source_label: str) -> TrackBPublicData:
    task = PhysicalTask(task_id, "regression", "rmse", "minimize")
    inputs = np.asarray(
        [[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.5], [4.0, 2.0], [5.0, 3.0]]
    )
    targets = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    folds = (
        PublicFold("fold-0", (3, 4, 5), (0, 1, 2)),
        PublicFold("fold-1", (0, 1, 2), (3, 4, 5)),
    )
    return TrackBPublicData.create(
        task=task,
        training=PublicTrainingData(inputs, targets, folds),
        source_artifact_sha256=_sha(source_label),
    )


class FakeProviders:
    def __init__(self, *, changed_data: bool = False, interrupt_after=None, fail_cell=None):
        self.changed_data = changed_data
        self.interrupt_after = interrupt_after
        self.fail_cell = fail_cell
        self.calls = []
        self.lock = threading.Lock()
        self.plans = {}

    def public_data(self, task_id, training_seed):
        return _training(task_id, f"base:{task_id}:{training_seed}")

    def data_state(self, task_id, data_state, training_seed, base):
        suffix = ":changed" if self.changed_data else ""
        return TrackBPublicData.create(
            task=base.task,
            training=base.training,
            source_artifact_sha256=_sha(
                f"state:{task_id}:{data_state}:{training_seed}{suffix}"
            ),
        )

    def candidate(self, task_id, model_state, training_seed):
        key = (task_id, training_seed)
        if key not in self.plans:
            context = TaskContext(
                task_id,
                "tabular",
                "regression",
                "rmse",
                "minimize",
                max_threads=1,
            )
            self.plans[key] = run_mock_planning(context, 0)
        return compile_candidate(self.plans[key], model_state, 0)

    def executor(self, request):
        with self.lock:
            self.calls.append(request.cell.cell_id)
            call_count = len(self.calls)
        if self.interrupt_after is not None and call_count == self.interrupt_after:
            raise KeyboardInterrupt("synthetic process kill")
        if self.fail_cell is not None and request.cell == self.fail_cell:
            raise CellExecutionFailure(
                "synthetic_fit_failure",
                "The frozen synthetic fit failed as requested by the test.",
                costs={
                    "process_cpu_s": 4.0,
                    "gpu_s": 0.0,
                    "wall_s": 5.0,
                    "max_rss_mb": 64.0,
                },
            )
        raw = int(stable_hash(request.cell.to_dict())[:12], 16)
        metric = 0.05 + (raw % 900_000) / 1_000_000.0
        predictions = canonical_json(
            {"cell_id": request.cell.cell_id, "metric": metric}
        )
        return TrackBExecutionResult.create(
            metric_value=metric,
            predictions_bytes=predictions,
            costs={
                "process_cpu_s": 0.2,
                "gpu_s": 0.0,
                "wall_s": 0.1,
                "max_rss_mb": 32.0,
            },
            physical_record={
                "schema_version": 1,
                "role": "synthetic_public_oof_fit",
                "cell_id": request.cell.cell_id,
                "test_predictions_computed": False,
                "score_accessed": False,
            },
        )

    def bindings(self):
        return TrackBProviders(
            public_data=self.public_data,
            candidate=self.candidate,
            data_state=self.data_state,
            executor=self.executor,
            public_data_sha256=_sha("public-data-provider-v1"),
            candidate_sha256=_sha("candidate-provider-v1"),
            data_state_sha256=_sha("data-state-provider-v1"),
            executor_sha256=_sha("executor-v1"),
        )


def _runner(tmp_path: Path, fake: FakeProviders, *, workers: int = 3):
    return TrackBPhysicalRunner(
        TrackBRunnerConfig(
            output_root=tmp_path / "track-b",
            worker_count=workers,
            threads_per_worker=1,
        ),
        fake.bindings(),
    )


def _track_a_receipt(tmp_path: Path) -> TrackAClosureReceipt:
    from src.jsmb_track_b_runner import LOCKED_TRACK_A_ARMS, LOCKED_TRACK_A_TASKS

    rows = []
    for task in LOCKED_TRACK_A_TASKS:
        for arm in LOCKED_TRACK_A_ARMS:
            for seed in (0, 1, 2):
                identity = {"task": task, "arm": arm, "seed": seed}
                rows.append(
                    {
                        "agent_seed": seed,
                        "algorithm_id": "algorithm_" + stable_hash(identity),
                        "arm": arm,
                        "data_state_id": "data_" + stable_hash(identity),
                        "run_id": "run_" + stable_hash(identity),
                        "status": "complete",
                        "task_id": task,
                    }
                )
    path = tmp_path / "track-a-run-records.jsonl"
    path.write_bytes(b"".join(canonical_json(row) + b"\n" for row in rows))
    return TrackAClosureReceipt.from_run_records(path)


def test_exact_480_cell_frame_is_owned_sealed_then_bridged_after_track_a_closure(
    tmp_path: Path,
):
    fake = FakeProviders()
    runner = _runner(tmp_path, fake)
    receipt = _track_a_receipt(tmp_path)

    with pytest.raises(TrackBMatrixNotSealedError, match="not sealed"):
        runner.run_policy_benchmark(receipt)

    workers = runner.run_all()
    assert [item["owned_cell_count"] for item in workers] == [160, 160, 160]
    assert len(fake.calls) == EXPECTED_PHYSICAL_CELLS
    assert len(set(fake.calls)) == EXPECTED_PHYSICAL_CELLS
    lock_files = sorted(runner.locks_root.glob("*.lock"))
    assert len(lock_files) == EXPECTED_PHYSICAL_CELLS
    assert {
        json.loads(path.read_text(encoding="utf-8"))["owner_worker"]
        for path in lock_files
    } == {0, 1, 2}
    seal = runner.seal_matrix()
    assert seal.terminal_cells == 480
    assert seal.complete_cells == 480
    assert seal.failed_cells == seal.censored_cells == 0

    rows = [
        json.loads(line)
        for line in (runner.root / "cells.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 480
    assert {row["task_id"] for row in rows} == set(LOCKED_TASKS)
    assert {row["model_state"] for row in rows} == set(LOCKED_MODEL_STATES)
    assert {row["data_state"] for row in rows} == set(LOCKED_DATA_STATES)
    assert {row["training_seed"] for row in rows} == set(LOCKED_TRAINING_SEEDS)
    assert all(row["status"] == "complete" for row in rows)
    assert all(set(row["costs"]) == {"process_cpu_s", "gpu_s", "wall_s", "max_rss_mb"} for row in rows)
    from benchmarks.jsmb_v1.jsmb.integrity import _verify_track_b_cells

    _verify_track_b_cells(
        rows,
        {
            "training_seeds": list(LOCKED_TRAINING_SEEDS),
            "track_b": {
                "tasks": list(LOCKED_TASKS),
                "model_states": 5,
                "data_states": list(LOCKED_DATA_STATES),
                "physical_fits": EXPECTED_PHYSICAL_CELLS,
            },
        },
    )

    with pytest.raises(TrackAClosureRequiredError, match="required"):
        runner.run_policy_benchmark(None)  # type: ignore[arg-type]
    benchmark = runner.run_policy_benchmark(receipt)
    assert benchmark["track_a_closure_receipt_sha256"] == receipt.receipt_sha256
    assert len(benchmark["policy_runs"]) == 4 * 3 * 6
    assert len(benchmark["random_replays"]) == 4 * 3 * 6
    assert benchmark["random_replay_binding_count"] == 4 * 3 * 6
    assert benchmark["efficiency_axis"] == "purchased_cells"
    assert benchmark["regret_area_metric"] == "regret_cell_area"
    assert benchmark["cost_normalization"] == "degenerate_fixed_unit_low_fidelity_quotes"
    assert all(
        item["result"]["n_replays"] == 10_000
        for item in benchmark["random_replays"]
    )
    assert all(
        item["matched_purchase_count"]
        == item["result"]["matched_purchase_count"]
        == int(item["matched_cost_units_spent"])
        for item in benchmark["random_replays"]
    )
    assert benchmark["u3_vs_seq_normalized_regret"]["tasks_compared"] == 4


def test_kill_resume_reuses_completed_cells_and_rejects_data_hash_drift(tmp_path: Path):
    interrupted = FakeProviders(interrupt_after=6)
    runner = _runner(tmp_path, interrupted)
    with pytest.raises(KeyboardInterrupt, match="synthetic process kill"):
        runner.run_worker(0)
    completed_before = len(list(runner.cells_root.iterdir()))
    assert completed_before == 5
    assert not (runner.workers_root / "worker-0.json").exists()

    resumed_fake = FakeProviders()
    resumed = _runner(tmp_path, resumed_fake)
    receipt = resumed.run_worker(0)
    assert receipt["owned_cell_count"] == 160
    assert len(resumed_fake.calls) == 160 - completed_before
    assert len(list(resumed.cells_root.iterdir())) == 160

    changed = _runner(tmp_path, FakeProviders(changed_data=True))
    with pytest.raises(TrackBResumeDriftError, match="input drifted"):
        changed.run_worker(0)


def test_failures_remain_in_480_denominator_and_block_policy_imputation(tmp_path: Path):
    target = TrackBPhysicalRunner.expected_cells()[77]
    fake = FakeProviders(fail_cell=target)
    runner = _runner(tmp_path, fake)
    runner.run_all()
    seal = runner.seal_matrix()
    assert seal.terminal_cells == 480
    assert seal.complete_cells == 479
    assert seal.failed_cells == 1
    failure_dir = runner.cells_root / target.cell_id
    failure = json.loads((failure_dir / "failure.json").read_text(encoding="utf-8"))
    record = json.loads((failure_dir / "record.json").read_text(encoding="utf-8"))
    assert failure["failure_class"] == "synthetic_fit_failure"
    assert record["costs"] == {
        "gpu_s": 0.0,
        "max_rss_mb": 64.0,
        "process_cpu_s": 4.0,
        "wall_s": 5.0,
    }
    with pytest.raises(TrackBPolicyMatrixError, match="not imputed"):
        runner.run_policy_benchmark(_track_a_receipt(tmp_path))


def test_worker_ceiling_receipt_tamper_and_atomic_cell_tamper_fail_closed(tmp_path: Path):
    with pytest.raises(TrackBRunnerError, match="between one and three"):
        TrackBRunnerConfig(tmp_path / "bad", worker_count=4).validate()

    fake = FakeProviders()
    runner = _runner(tmp_path, fake, workers=1)
    runner.run_worker(0)

    first = TrackBPhysicalRunner.expected_cells()[0]
    lock_path = runner.locks_root / f"{first.cell_id}.lock"
    original_lock = lock_path.read_bytes()
    lock = json.loads(original_lock)
    lock["owner_worker"] = 1
    unsigned_lock = {key: value for key, value in lock.items() if key != "lock_sha256"}
    lock["lock_sha256"] = stable_hash(unsigned_lock)
    lock_path.write_bytes(canonical_json(lock) + b"\n")
    with pytest.raises(TrackBResumeDriftError, match="ownership lock"):
        runner.run_worker(0)
    lock_path.write_bytes(original_lock)

    worker_path = runner.workers_root / "worker-0.json"
    original_worker = worker_path.read_bytes()
    worker = json.loads(original_worker)
    worker["terminal_record_sha256s"][0] = "0" * 64
    unsigned_worker = {
        key: value for key, value in worker.items() if key != "worker_receipt_sha256"
    }
    worker["worker_receipt_sha256"] = stable_hash(unsigned_worker)
    worker_path.write_bytes(canonical_json(worker) + b"\n")
    with pytest.raises(TrackBResumeDriftError, match="ownership changed"):
        runner.seal_matrix()
    worker_path.write_bytes(original_worker)

    runner.seal_matrix()
    record_path = runner.cells_root / first.cell_id / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["metric_value"] += 1.0
    record_path.write_bytes(canonical_json(record) + b"\n")
    with pytest.raises(TrackBResumeDriftError, match="record hash"):
        runner.verify_matrix_seal()
