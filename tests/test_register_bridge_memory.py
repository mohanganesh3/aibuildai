from __future__ import annotations

from pathlib import Path

from src.register_bridge_memory import register_bridge
from src.unified_state import AlgorithmState, DataState, DatasetManifest, SharedMemoryStore


def test_register_bridge_adds_typed_artifacts_idempotently(tmp_path: Path):
    root = tmp_path / "memory"
    store = SharedMemoryStore(root)
    dataset = DatasetManifest.create(
        task_id="spooky",
        name="canonical",
        source_kind="unit",
        source_uri="unit://spooky",
        version="1",
        license_id="unit",
        content_sha256="1" * 64,
        schema_sha256="2" * 64,
        provenance_sha256="3" * 64,
        external=False,
        approved=True,
    )
    store.register("dataset", dataset, actor="system")
    parent = AlgorithmState.create(
        task_id="spooky",
        producer="classical",
        artifact_sha256="4" * 64,
        operation="grid_row:tfidf_lr",
        metadata={"row_name": "tfidf_lr"},
    )
    store.register("algorithm", parent, actor="system")
    baseline = DataState.create(
        task_id="spooky",
        producer="baseline",
        stage="baseline",
        artifact_sha256="5" * 64,
        operation="grid_column:D0_baseline",
        dataset_ids=[dataset.dataset_id],
        metadata={"column_name": "D0_baseline"},
    )
    store.register("data", baseline, actor="system")

    project = Path(__file__).parents[1]
    kwargs = {
        "root": root,
        "algorithm_plugin": project / "artifacts/frozen/controlled_bridge_tfidf_lr.py",
        "algorithm_manifest_path": project
        / "artifacts/frozen/controlled_bridge_tfidf_lr.manifest.json",
        "loader_plugin": project / "artifacts/frozen/datamaster_tree_black_loader.py",
        "loader_manifest_path": project
        / "artifacts/frozen/datamaster_tree_black_loader.manifest.json",
    }
    first = register_bridge(**kwargs)
    second = register_bridge(**kwargs)
    assert first == second
    assert first["audit"]["object_counts"] == {
        "algorithm": 2,
        "data": 2,
        "dataset": 1,
        "edge": 1,
        "observation": 0,
    }
    snapshot = SharedMemoryStore(root).snapshot()
    controlled = snapshot["algorithm"][first["algorithm_id"]]
    data = snapshot["data"][first["data_id"]]
    edge = snapshot["edge"][first["edge_id"]]
    assert controlled["metadata"]["not_aibuildai_output"] is True
    assert data["producer"] == "datamaster" and data["stage"] == "black"
    assert edge["edge_type"] == "data"
    assert edge["metadata"]["red_abstained"] is True
