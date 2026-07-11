from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import run_grid
from src.register_grid_cell import register_grid_cell, register_grid_matrix
from src.unified_state import (
    AlgorithmState,
    DataState,
    DatasetManifest,
    SharedMemoryStore,
)


def test_validated_grid_cell_registers_once_through_executor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    labels = ["A", "B", "C"]
    pd.DataFrame(
        [
            {
                "id": f"id-{index:03d}",
                "text": f"class {labels[index % 3]} stable unique sentence {index}",
                "author": labels[index % 3],
            }
            for index in range(30)
        ]
    ).to_csv(data_dir / "train.csv", index=False)
    pd.DataFrame(
        {"id": ["test-0"], "text": ["one public unlabeled test sentence"]}
    ).to_csv(data_dir / "test.csv", index=False)
    spec = {
        "task": "tiny_grid",
        "data_seed_namespace": "tiny",
        "data_dir": str(data_dir),
        "metric": "logloss",
        "n_folds": 5,
        "seeds": [0],
        "fold_seed": 42,
        "fold_grouping": "normalized_text",
        "data_seed": 20260710,
        "text_column": "text",
        "label_column": "author",
        "id_column": "id",
        "class_order": labels,
        "val_hash_file": str(tmp_path / "out" / "tiny_val.sha256"),
        "rows": {"anchor": {"kind": "fake", "params": {}}},
        "columns": {
            "D0_baseline": {"op": "none"},
            "D4_external": {"op": "gutenberg_external", "ratio": 0.5},
        },
        "external_data_confirmed_legal": False,
    }
    spec_path = tmp_path / "grid.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    loaded, spec_hash = run_grid.load_spec(spec_path)
    canonical, _, hashes = run_grid.load_sources(loaded)
    manifest, classes, fold_hash = run_grid.build_fold_manifest(
        canonical, loaded, hashes["train"]
    )

    class UniformModel:
        classes_ = np.asarray([0, 1, 2])

        def fit(self, _texts, _labels):
            return self

        def predict_proba(self, texts):
            return np.full((len(texts), 3), 1.0 / 3.0)

    monkeypatch.setattr(run_grid, "build_model", lambda *_args, **_kwargs: UniformModel())
    run_grid.run_cell(
        canonical,
        manifest,
        classes,
        fold_hash,
        hashes,
        loaded,
        spec_hash,
        "anchor",
        "D0_baseline",
        0,
        1,
        None,
    )

    memory_root = tmp_path / "memory"
    store = SharedMemoryStore(memory_root)
    dataset = DatasetManifest.create(
        task_id="tiny",
        name="tiny",
        source_kind="unit",
        source_uri="unit://tiny",
        version="1",
        license_id="unit",
        content_sha256="1" * 64,
        schema_sha256="2" * 64,
        provenance_sha256="3" * 64,
        external=False,
        approved=True,
    )
    store.register("dataset", dataset, actor="system")
    algorithm = AlgorithmState.create(
        task_id="tiny",
        producer="classical",
        artifact_sha256="4" * 64,
        operation="grid_row:anchor",
        metadata={"row_name": "anchor"},
    )
    data = DataState.create(
        task_id="tiny",
        producer="baseline",
        stage="baseline",
        artifact_sha256="5" * 64,
        operation="grid_column:D0_baseline",
        dataset_ids=[dataset.dataset_id],
        metadata={"column_name": "D0_baseline"},
    )
    store.register("algorithm", algorithm, actor="system")
    store.register("data", data, actor="system")

    kwargs = {
        "memory_root": memory_root,
        "spec_path": spec_path,
        "row": "anchor",
        "col": "D0_baseline",
        "seed": 0,
    }
    first = register_grid_cell(**kwargs)
    second = register_grid_cell(**kwargs)
    assert first["observation_id"] == second["observation_id"]
    assert first["resumed"] is False and second["resumed"] is True
    assert np.isclose(first["metric_value"], np.log(3.0), rtol=0.0, atol=1e-15)
    assert second["audit"]["object_counts"]["observation"] == 1
    execution_manifest = json.loads(
        (Path(first["artifact_dir"]) / "result.json").read_text(encoding="utf-8")
    )
    assert execution_manifest["metadata"]["grid_task"] == "tiny_grid"
    assert execution_manifest["metadata"]["grid_oof_sha256"] == first["oof_sha256"]
    matrix = register_grid_matrix(memory_root=memory_root, spec_path=spec_path)
    assert matrix["registered_cells"] == 1
    assert matrix["new_observations"] == 0
    assert matrix["resumed_observations"] == 1
