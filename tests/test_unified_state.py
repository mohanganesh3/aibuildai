from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.unified_state import (
    AlgorithmState,
    CellObservation,
    DataState,
    DatasetManifest,
    EdgeProposal,
    SharedMemoryStore,
    StateError,
)


HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64
HASH_D = "d" * 64


def base_objects():
    algorithm = AlgorithmState.create(
        task_id="spooky",
        producer="aibuildai",
        artifact_sha256=HASH_A,
        artifact_path="artifacts/candidate.py",
        operation="generate_candidate",
        capabilities=["predict_proba", "cpu"],
        metadata={"version": "1.0.2"},
    )
    data = DataState.create(
        task_id="spooky",
        producer="baseline",
        stage="baseline",
        artifact_sha256=HASH_B,
        artifact_path="configs/grid_spec_spooky.yaml",
        operation="identity",
        capabilities=["fold_local"],
    )
    return algorithm, data


def test_content_addresses_are_stable_and_sensitive_metadata_is_rejected():
    first, data = base_objects()
    second, _ = base_objects()
    assert first.algorithm_id == second.algorithm_id
    changed = AlgorithmState.create(
        task_id="spooky",
        producer="aibuildai",
        artifact_sha256=HASH_A,
        operation="different",
    )
    assert changed.algorithm_id != first.algorithm_id
    with pytest.raises(StateError, match="sensitive field"):
        AlgorithmState.create(
            task_id="spooky",
            producer="aibuildai",
            artifact_sha256=HASH_A,
            operation="bad",
            metadata={"api_token": "must-not-enter-memory"},
        )
    first.validate()
    data.validate()


def test_typed_edges_enforce_model_and_data_ownership():
    algorithm, data = base_objects()
    next_algorithm = AlgorithmState.create(
        task_id="spooky",
        producer="aibuildai",
        artifact_sha256=HASH_C,
        parent_algorithm_id=algorithm.algorithm_id,
        operation="tune_regularization",
    )
    next_data = DataState.create(
        task_id="spooky",
        producer="datamaster",
        stage="black",
        artifact_sha256=HASH_D,
        parent_data_id=data.data_id,
        operation="clean_dedup",
    )
    model_edge = EdgeProposal.create(
        task_id="spooky",
        edge_type="model",
        from_algorithm_id=algorithm.algorithm_id,
        from_data_id=data.data_id,
        to_algorithm_id=next_algorithm.algorithm_id,
        to_data_id=data.data_id,
        proposed_by="aibuildai",
        expected_gain=0.01,
        expected_cost_s=4,
        rationale="Try a different regularization strength.",
    )
    model_edge.validate()
    data_edge = EdgeProposal.create(
        task_id="spooky",
        edge_type="data",
        from_algorithm_id=algorithm.algorithm_id,
        from_data_id=data.data_id,
        to_algorithm_id=algorithm.algorithm_id,
        to_data_id=next_data.data_id,
        proposed_by="datamaster",
        expected_gain=0.02,
        expected_cost_s=2,
        rationale="Remove normalized duplicates within training folds.",
    )
    data_edge.validate()

    illegal = EdgeProposal.create(
        task_id="spooky",
        edge_type="data",
        from_algorithm_id=algorithm.algorithm_id,
        from_data_id=data.data_id,
        to_algorithm_id=next_algorithm.algorithm_id,
        to_data_id=next_data.data_id,
        proposed_by="datamaster",
        expected_gain=1,
        expected_cost_s=1,
        rationale="Illegally modify both axes.",
    )
    with pytest.raises(StateError, match="may not change the algorithm"):
        illegal.validate()


def test_external_data_requires_approved_registered_manifest(tmp_path: Path):
    store = SharedMemoryStore(tmp_path / "memory")
    dataset = DatasetManifest.create(
        task_id="spooky",
        name="public author text",
        source_kind="web",
        source_uri="https://example.invalid/data",
        version="v1",
        license_id="public-domain",
        content_sha256=HASH_A,
        schema_sha256=HASH_B,
        provenance_sha256=HASH_C,
        external=True,
        approved=False,
    )
    store.register("dataset", dataset, actor="datamaster")
    state = DataState.create(
        task_id="spooky",
        producer="datamaster",
        stage="red",
        artifact_sha256=HASH_D,
        operation="append_external",
        dataset_ids=[dataset.dataset_id],
        external=True,
    )
    with pytest.raises(StateError, match="unapproved dataset"):
        store.register("data", state, actor="datamaster")

    approved = DatasetManifest.create(
        task_id="spooky",
        name="approved author text",
        source_kind="web",
        source_uri="https://example.invalid/approved",
        version="v1",
        license_id="public-domain",
        content_sha256=HASH_A,
        schema_sha256=HASH_B,
        provenance_sha256=HASH_C,
        external=True,
        approved=True,
        approval_sha256=HASH_D,
    )
    store.register("dataset", approved, actor="datamaster")
    admitted = DataState.create(
        task_id="spooky",
        producer="datamaster",
        stage="red",
        artifact_sha256=HASH_D,
        operation="append_external",
        dataset_ids=[approved.dataset_id],
        external=True,
    )
    store.register("data", admitted, actor="datamaster")


def test_hash_chained_store_is_idempotent_reconstructable_and_tamper_evident(tmp_path: Path):
    store = SharedMemoryStore(tmp_path / "memory")
    algorithm, data = base_objects()
    store.register("algorithm", algorithm, actor="aibuildai")
    store.register("data", data, actor="datamaster")
    store.register("algorithm", algorithm, actor="aibuildai")
    observation = CellObservation.create(
        task_id="spooky",
        algorithm_id=algorithm.algorithm_id,
        data_id=data.data_id,
        seed=0,
        status="complete",
        metric_name="logloss",
        metric_direction="minimize",
        metric_value=0.7,
        source_train_sha256=HASH_A,
        fold_sha256=HASH_B,
        spec_sha256=HASH_C,
        oof_sha256=HASH_D,
        result_sha256=HASH_A,
        costs={"process_cpu_s": 2.5, "wall_s": 1.5},
    )
    store.register("observation", observation, actor="judge")
    snapshot = store.snapshot()
    assert list(snapshot["algorithm"]) == [algorithm.algorithm_id]
    assert list(snapshot["data"]) == [data.data_id]
    audit = store.audit()
    assert audit["event_count"] == 3
    assert audit["orphan_object_count"] == 0

    object_path = store._object_path("algorithm", algorithm.algorithm_id)
    payload = json.loads(object_path.read_text())
    payload["operation"] = "tampered"
    object_path.write_text(json.dumps(payload))
    with pytest.raises(StateError, match="object bytes do not match event"):
        store.snapshot()


def test_observation_validation_is_fail_closed():
    algorithm, data = base_objects()
    incomplete = CellObservation.create(
        task_id="spooky",
        algorithm_id=algorithm.algorithm_id,
        data_id=data.data_id,
        seed=0,
        status="complete",
        metric_name="logloss",
        metric_direction="minimize",
        source_train_sha256=HASH_A,
        fold_sha256=HASH_B,
        spec_sha256=HASH_C,
    )
    with pytest.raises(StateError, match="finite metric"):
        incomplete.validate()
    failed = CellObservation.create(
        task_id="spooky",
        algorithm_id=algorithm.algorithm_id,
        data_id=data.data_id,
        seed=0,
        status="failed",
        metric_name="logloss",
        metric_direction="minimize",
        source_train_sha256=HASH_A,
        fold_sha256=HASH_B,
        spec_sha256=HASH_C,
        failure_kind="training_error",
        costs={"process_cpu_s": 1.0},
    )
    failed.validate()


def test_references_cannot_cross_task_boundaries(tmp_path: Path):
    store = SharedMemoryStore(tmp_path / "memory")
    algorithm, data = base_objects()
    store.register("algorithm", algorithm, actor="aibuildai")
    store.register("data", data, actor="datamaster")
    cross_task = EdgeProposal.create(
        task_id="different_task",
        edge_type="interaction",
        to_algorithm_id=algorithm.algorithm_id,
        to_data_id=data.data_id,
        proposed_by="scheduler",
        expected_gain=0,
        expected_cost_s=1,
        rationale="This edge must not import states from another task.",
    )
    with pytest.raises(StateError, match="belongs to task spooky"):
        store.register("edge", cross_task, actor="scheduler")


def test_conflicting_complete_observations_for_one_cell_are_rejected(tmp_path: Path):
    store = SharedMemoryStore(tmp_path / "memory")
    algorithm, data = base_objects()
    store.register("algorithm", algorithm, actor="aibuildai")
    store.register("data", data, actor="datamaster")
    common = {
        "task_id": "spooky",
        "algorithm_id": algorithm.algorithm_id,
        "data_id": data.data_id,
        "seed": 0,
        "status": "complete",
        "metric_name": "logloss",
        "metric_direction": "minimize",
        "source_train_sha256": HASH_A,
        "fold_sha256": HASH_B,
        "spec_sha256": HASH_C,
        "oof_sha256": HASH_D,
        "result_sha256": HASH_A,
    }
    first = CellObservation.create(metric_value=0.7, costs={"wall_s": 1}, **common)
    conflicting = CellObservation.create(
        metric_value=0.6, costs={"wall_s": 2}, **common
    )
    store.register("observation", first, actor="judge")
    store.register("observation", first, actor="judge")
    with pytest.raises(StateError, match="conflicting complete observation"):
        store.register("observation", conflicting, actor="judge")


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX flock")
def test_concurrent_writers_produce_one_valid_event_chain(tmp_path: Path):
    root = tmp_path / "memory"
    project = Path(__file__).resolve().parents[1]
    script = """
import sys
from pathlib import Path
from src.unified_state import AlgorithmState, SharedMemoryStore
root, serial = Path(sys.argv[1]), int(sys.argv[2])
state = AlgorithmState.create(
    task_id="spooky",
    producer="classical",
    artifact_sha256=(format(serial, "064x")),
    operation="candidate_" + str(serial),
)
SharedMemoryStore(root).register("algorithm", state, actor="system")
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(project)
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(root), str(serial)], env=environment
        )
        for serial in range(1, 7)
    ]
    assert [process.wait() for process in processes] == [0] * 6
    store = SharedMemoryStore(root)
    audit = store.audit()
    assert audit["event_count"] == 6
    assert audit["object_counts"]["algorithm"] == 6
    assert audit["orphan_object_count"] == 0
