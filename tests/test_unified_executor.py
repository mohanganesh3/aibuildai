from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.unified_executor import (
    EvaluationFailed,
    EvaluationPayload,
    ExecutionContext,
    ExecutorError,
    UnifiedEdgeExecutor,
)
from src.unified_state import (
    AlgorithmState,
    DataState,
    EdgeProposal,
    SharedMemoryStore,
)


HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_store(tmp_path: Path):
    algorithm_file = tmp_path / "algorithm.py"
    data_file = tmp_path / "loader.py"
    algorithm_file.write_text("def model(): return 1\n")
    data_file.write_text("def loader(): return 1\n")
    store = SharedMemoryStore(tmp_path / "memory")
    root_algorithm = AlgorithmState.create(
        task_id="spooky",
        producer="classical",
        artifact_sha256=sha(algorithm_file),
        artifact_path=str(algorithm_file),
        operation="root",
        capabilities=["file_hash_bound"],
    )
    next_algorithm = AlgorithmState.create(
        task_id="spooky",
        producer="aibuildai",
        artifact_sha256=HASH_A,
        parent_algorithm_id=root_algorithm.algorithm_id,
        operation="candidate",
    )
    root_data = DataState.create(
        task_id="spooky",
        producer="baseline",
        stage="baseline",
        artifact_sha256=sha(data_file),
        artifact_path=str(data_file),
        operation="root",
        capabilities=["file_hash_bound"],
    )
    next_data = DataState.create(
        task_id="spooky",
        producer="datamaster",
        stage="black",
        artifact_sha256=HASH_B,
        parent_data_id=root_data.data_id,
        operation="clean",
    )
    for kind, value, actor in (
        ("algorithm", root_algorithm, "system"),
        ("algorithm", next_algorithm, "aibuildai"),
        ("data", root_data, "system"),
        ("data", next_data, "datamaster"),
    ):
        store.register(kind, value, actor=actor)
    model_edge = EdgeProposal.create(
        task_id="spooky",
        edge_type="model",
        from_algorithm_id=root_algorithm.algorithm_id,
        from_data_id=root_data.data_id,
        to_algorithm_id=next_algorithm.algorithm_id,
        to_data_id=root_data.data_id,
        proposed_by="aibuildai",
        expected_gain=0.01,
        expected_cost_s=1,
        rationale="model candidate",
    )
    data_edge = EdgeProposal.create(
        task_id="spooky",
        edge_type="data",
        from_algorithm_id=root_algorithm.algorithm_id,
        from_data_id=root_data.data_id,
        to_algorithm_id=root_algorithm.algorithm_id,
        to_data_id=next_data.data_id,
        proposed_by="datamaster",
        expected_gain=0.01,
        expected_cost_s=1,
        rationale="data candidate",
    )
    interaction = EdgeProposal.create(
        task_id="spooky",
        edge_type="interaction",
        from_algorithm_id=root_algorithm.algorithm_id,
        from_data_id=root_data.data_id,
        to_algorithm_id=next_algorithm.algorithm_id,
        to_data_id=next_data.data_id,
        proposed_by="scheduler",
        expected_gain=0.01,
        expected_cost_s=1,
        rationale="interaction confirmation",
    )
    for edge in (model_edge, data_edge, interaction):
        store.register("edge", edge, actor="system")
    return store, root_algorithm, next_algorithm, root_data, next_data, model_edge, data_edge, interaction


def context(task="spooky"):
    return ExecutionContext(
        task_id=task,
        seed=0,
        metric_name="logloss",
        metric_direction="minimize",
        source_train_sha256=HASH_A,
        fold_sha256=HASH_B,
        spec_sha256=HASH_C,
    )


def payload(metric=0.5):
    return EvaluationPayload.create(
        metric_value=metric,
        oof_bytes=b"immutable-oof-predictions",
        costs={"process_cpu_s": 2, "wall_s": 1, "peak_rss_mb": 32},
        metadata={"judge": "synthetic"},
    )


def test_executor_routes_mixed_edges_and_resumes_exact_cell(tmp_path: Path):
    store, _root_alg, _next_alg, _root_data, _next_data, model, data, interaction = fixture_store(tmp_path)
    executor = UnifiedEdgeExecutor(store)
    calls = []

    def evaluate(algorithm, data_state, execution_context):
        calls.append((algorithm.algorithm_id, data_state.data_id))
        return payload(0.5 + len(calls) / 100)

    first = executor.execute_edge(edge_id=model.edge_id, context=context(), evaluator=evaluate)
    resumed = executor.execute_edge(edge_id=model.edge_id, context=context(), evaluator=evaluate)
    resumed_by_cell = executor.execute_cell(
        algorithm_id=model.to_algorithm_id,
        data_id=model.to_data_id,
        context=context(),
        evaluator=evaluate,
    )
    executor.execute_edge(edge_id=data.edge_id, context=context(), evaluator=evaluate)
    executor.execute_edge(edge_id=interaction.edge_id, context=context(), evaluator=evaluate)
    assert first.resumed is False
    assert resumed.resumed is True
    assert resumed.observation.observation_id == first.observation.observation_id
    assert resumed_by_cell.observation.observation_id == first.observation.observation_id
    assert len(calls) == 3
    assert store.audit()["object_counts"]["observation"] == 3
    assert first.artifact_dir.joinpath("oof.bin").is_file()
    assert first.artifact_dir.joinpath("result.json").is_file()


def test_context_and_file_hash_mismatch_stop_before_evaluator(tmp_path: Path):
    store, root_alg, _next_alg, root_data, _next_data, _model, _data, _interaction = fixture_store(tmp_path)
    executor = UnifiedEdgeExecutor(store)
    called = False

    def evaluate(*_args):
        nonlocal called
        called = True
        return payload()

    with pytest.raises(ExecutorError, match="different task"):
        executor.execute_cell(
            algorithm_id=root_alg.algorithm_id,
            data_id=root_data.data_id,
            context=context("other"),
            evaluator=evaluate,
        )
    Path(root_alg.artifact_path).write_text("tampered\n")
    with pytest.raises(ExecutorError, match="missing or changed"):
        executor.execute_cell(
            algorithm_id=root_alg.algorithm_id,
            data_id=root_data.data_id,
            context=context(),
            evaluator=evaluate,
        )
    assert called is False


def test_failure_is_hash_redacted_recorded_and_not_silently_retried(tmp_path: Path):
    store, root_alg, _next_alg, root_data, _next_data, _model, _data, _interaction = fixture_store(tmp_path)
    executor = UnifiedEdgeExecutor(store)
    secret_marker = "credential-value-must-not-be-written"

    def fail(*_args):
        raise RuntimeError(secret_marker)

    with pytest.raises(EvaluationFailed, match="hash-redacted"):
        executor.execute_cell(
            algorithm_id=root_alg.algorithm_id,
            data_id=root_data.data_id,
            context=context(),
            evaluator=fail,
        )
    with pytest.raises(EvaluationFailed, match="retry authorization"):
        executor.execute_cell(
            algorithm_id=root_alg.algorithm_id,
            data_id=root_data.data_id,
            context=context(),
            evaluator=lambda *_args: payload(),
        )
    memory_bytes = b"".join(path.read_bytes() for path in store.root.rglob("*") if path.is_file())
    assert secret_marker.encode() not in memory_bytes
    observations = store.snapshot()["observation"]
    assert len(observations) == 1
    assert next(iter(observations.values()))["status"] == "failed"


def test_worker_death_releases_cell_lock_for_resume(tmp_path: Path):
    store, root_alg, _next_alg, root_data, _next_data, _model, _data, _interaction = fixture_store(tmp_path)
    project = Path(__file__).resolve().parents[1]
    script = """
import os, sys
from pathlib import Path
from src.unified_executor import ExecutionContext, UnifiedEdgeExecutor
from src.unified_state import SharedMemoryStore
root, algorithm_id, data_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
context = ExecutionContext(task_id='spooky', seed=0, metric_name='logloss', metric_direction='minimize', source_train_sha256='a'*64, fold_sha256='b'*64, spec_sha256='c'*64)
def crash(*_args):
    os._exit(17)
UnifiedEdgeExecutor(SharedMemoryStore(root)).execute_cell(algorithm_id=algorithm_id, data_id=data_id, context=context, evaluator=crash)
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(project)
    completed = subprocess.run(
        [sys.executable, "-c", script, str(store.root), root_alg.algorithm_id, root_data.data_id],
        env=environment,
        check=False,
    )
    assert completed.returncode == 17
    result = UnifiedEdgeExecutor(store).execute_cell(
        algorithm_id=root_alg.algorithm_id,
        data_id=root_data.data_id,
        context=context(),
        evaluator=lambda *_args: payload(),
    )
    assert result.resumed is False
    assert result.observation.status == "complete"


def test_published_artifact_is_recovered_if_registration_was_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    store, root_alg, _next_alg, root_data, _next_data, _model, _data, _interaction = fixture_store(tmp_path)
    executor = UnifiedEdgeExecutor(store)
    original_register = store.register
    calls = 0

    def evaluate(*_args):
        nonlocal calls
        calls += 1
        return payload()

    def interrupted_register(kind, value, *, actor):
        if kind == "observation":
            raise RuntimeError("simulated interruption after atomic artifact publication")
        return original_register(kind, value, actor=actor)

    monkeypatch.setattr(store, "register", interrupted_register)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        executor.execute_cell(
            algorithm_id=root_alg.algorithm_id,
            data_id=root_data.data_id,
            context=context(),
            evaluator=evaluate,
        )
    monkeypatch.setattr(store, "register", original_register)
    recovered = executor.execute_cell(
        algorithm_id=root_alg.algorithm_id,
        data_id=root_data.data_id,
        context=context(),
        evaluator=evaluate,
    )
    assert recovered.resumed is True
    assert calls == 1
    assert store.audit()["object_counts"]["observation"] == 1
