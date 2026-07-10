from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.bootstrap_unified_memory import BootstrapError, bootstrap_memory
from src.unified_state import SharedMemoryStore


def inputs(tmp_path: Path) -> tuple[Path, Path]:
    spec = {
        "task": "spooky",
        "data_dir": "data/spooky",
        "data_seed": 7,
        "data_seed_namespace": "spooky",
        "baseline_column": "D0",
        "anchor_row": "anchor",
        "rows": {
            "anchor": {"kind": "logreg_hash", "params": {"n_features": 32}},
            "candidate": {"kind": "logreg_tfidf", "params": {"C": 2}},
        },
        "columns": {
            "D0": {"op": "none"},
            "D1": {"op": "clean_dedup"},
            "D4": {"op": "gutenberg_external", "ratio": 0.5},
        },
    }
    source = {
        "schema_version": 1,
        "task": "spooky",
        "competition": "spooky-author-identification",
        "requested_files_only": ["train.zip", "test.zip"],
        "extracted": {
            "train": {
                "sha256": "a" * 64,
                "rows": 10,
                "columns": ["id", "text", "author"],
                "null_counts": {"id": 0, "text": 0, "author": 0},
            },
            "test": {
                "sha256": "b" * 64,
                "rows": 4,
                "columns": ["id", "text"],
                "null_counts": {"id": 0, "text": 0},
            },
        },
    }
    spec_path = tmp_path / "spec.yaml"
    source_path = tmp_path / "source.json"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    source_path.write_text(json.dumps(source))
    return spec_path, source_path


def test_bootstrap_registers_initial_cross_and_defers_external_columns(tmp_path: Path):
    spec, source = inputs(tmp_path)
    root = tmp_path / "memory"
    first = bootstrap_memory(spec, source, root)
    second = bootstrap_memory(spec, source, root)
    assert first["dataset_id"] == second["dataset_id"]
    assert first["algorithm_ids"] == second["algorithm_ids"]
    assert first["data_ids"] == second["data_ids"]
    assert first["external_columns_deferred"] == ["D4"]
    assert first["audit"]["object_counts"] == {
        "algorithm": 2,
        "dataset": 1,
        "data": 2,
        "edge": 2,
        "observation": 0,
    }
    assert second["audit"]["event_count"] == 7
    assert SharedMemoryStore(root).audit()["orphan_object_count"] == 0


def test_bootstrap_rejects_mismatched_source_identity(tmp_path: Path):
    spec, source = inputs(tmp_path)
    value = json.loads(source.read_text())
    value["task"] = "different"
    source.write_text(json.dumps(value))
    with pytest.raises(BootstrapError, match="identity"):
        bootstrap_memory(spec, source, tmp_path / "memory")
