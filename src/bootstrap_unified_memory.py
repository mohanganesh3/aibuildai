#!/usr/bin/env python3
"""Register the frozen canonical grid as the initial unified lattice and Data Pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

try:
    from .run_grid import runner_implementation_hash, sha256_file, stable_json_hash
    from .unified_state import (
        AlgorithmState,
        DataState,
        DatasetManifest,
        EdgeProposal,
        SharedMemoryStore,
        StateError,
        stable_hash,
    )
except ImportError:
    from run_grid import runner_implementation_hash, sha256_file, stable_json_hash
    from unified_state import (
        AlgorithmState,
        DataState,
        DatasetManifest,
        EdgeProposal,
        SharedMemoryStore,
        StateError,
        stable_hash,
    )


class BootstrapError(RuntimeError):
    pass


def load_inputs(spec_path: Path, source_manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not isinstance(source, dict):
        raise BootstrapError("spec and source manifest must be mappings")
    required_spec = {"task", "rows", "columns", "data_dir", "baseline_column", "anchor_row"}
    if required_spec - set(spec):
        raise BootstrapError("grid spec lacks unified bootstrap fields")
    if source.get("schema_version") != 1 or source.get("task") != spec["task"]:
        raise BootstrapError("source manifest identity does not match the grid task")
    extracted = source.get("extracted")
    if not isinstance(extracted, dict) or set(extracted) != {"train", "test"}:
        raise BootstrapError("source manifest must contain exact train/test records")
    for role in ("train", "test"):
        digest = extracted[role].get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise BootstrapError(f"source manifest has invalid {role} hash")
    return spec, source


def bootstrap_memory(
    spec_path: Path,
    source_manifest_path: Path,
    root: Path,
) -> dict[str, Any]:
    spec, source = load_inputs(spec_path, source_manifest_path)
    store = SharedMemoryStore(root)
    task = str(spec["task"])
    extracted = source["extracted"]
    source_schema = {
        role: {
            "columns": extracted[role].get("columns"),
            "rows": extracted[role].get("rows"),
            "null_counts": extracted[role].get("null_counts"),
        }
        for role in ("train", "test")
    }
    dataset = DatasetManifest.create(
        task_id=task,
        name=f"{source.get('competition', task)} canonical public inputs",
        source_kind="kaggle_competition",
        source_uri=f"https://www.kaggle.com/competitions/{source.get('competition', task)}",
        version=extracted["train"]["sha256"][:16],
        license_id="competition-rules-user-accepted",
        content_sha256=stable_hash(
            {
                "train": extracted["train"]["sha256"],
                "test": extracted["test"]["sha256"],
            }
        ),
        schema_sha256=stable_hash(source_schema),
        provenance_sha256=sha256_file(source_manifest_path),
        external=False,
        approved=True,
        metadata={
            "competition": source.get("competition"),
            "requested_files_only": source.get("requested_files_only"),
            "source_manifest_path": str(source_manifest_path),
        },
    )
    store.register("dataset", dataset, actor="system")

    runner_sha = runner_implementation_hash()
    algorithms: dict[str, AlgorithmState] = {}
    for row_name, row_config in spec["rows"].items():
        state = AlgorithmState.create(
            task_id=task,
            producer="classical",
            artifact_sha256=stable_hash(
                {"runner_sha256": runner_sha, "row_name": row_name, "config": row_config}
            ),
            artifact_path="src/run_grid.py",
            operation=f"grid_row:{row_name}",
            capabilities=["cpu", "predict_proba", "fold_local_fit"],
            metadata={
                "row_name": row_name,
                "kind": row_config.get("kind"),
                "config_sha256": stable_json_hash(row_config),
            },
        )
        store.register("algorithm", state, actor="system")
        algorithms[str(row_name)] = state

    baseline_name = str(spec["baseline_column"])
    if baseline_name not in spec["columns"]:
        raise BootstrapError("baseline data column is absent")
    data_states: dict[str, DataState] = {}
    primary_columns = [
        name
        for name, config in spec["columns"].items()
        if config.get("op") != "gutenberg_external"
    ]
    for column_name in primary_columns:
        column_config = spec["columns"][column_name]
        is_baseline = column_name == baseline_name
        parent = None if is_baseline else data_states.get(baseline_name)
        if not is_baseline and parent is None:
            raise BootstrapError("baseline column must precede derived data columns")
        state = DataState.create(
            task_id=task,
            producer="baseline" if is_baseline else "catalog",
            stage="baseline" if is_baseline else "inplace",
            artifact_sha256=stable_hash(
                {
                    "runner_sha256": runner_sha,
                    "column_name": column_name,
                    "config": column_config,
                    "data_seed": spec.get("data_seed"),
                    "data_seed_namespace": spec.get("data_seed_namespace", task),
                }
            ),
            artifact_path=str(spec_path),
            parent_data_id=None if parent is None else parent.data_id,
            operation=f"grid_column:{column_name}",
            dataset_ids=[dataset.dataset_id],
            external=False,
            capabilities=["fold_local", "deterministic", "ancestry_checked"],
            metadata={
                "column_name": column_name,
                "op": column_config.get("op"),
                "config_sha256": stable_json_hash(column_config),
            },
        )
        store.register("data", state, actor="system")
        data_states[str(column_name)] = state

    anchor_name = str(spec["anchor_row"])
    if anchor_name not in algorithms:
        raise BootstrapError("anchor algorithm row is absent")
    anchor = algorithms[anchor_name]
    baseline = data_states[baseline_name]
    edge_ids = []
    for row_name, algorithm in algorithms.items():
        if row_name == anchor_name:
            continue
        edge = EdgeProposal.create(
            task_id=task,
            edge_type="model",
            from_algorithm_id=anchor.algorithm_id,
            from_data_id=baseline.data_id,
            to_algorithm_id=algorithm.algorithm_id,
            to_data_id=baseline.data_id,
            proposed_by="system",
            expected_gain=0.0,
            expected_cost_s=0.0,
            rationale="Frozen initial-cross model row; prior and cost are not yet observed.",
            metadata={"row_name": row_name, "initial_cross": True},
        )
        edge_ids.append(store.register("edge", edge, actor="system"))
    for column_name, data_state in data_states.items():
        if column_name == baseline_name:
            continue
        edge = EdgeProposal.create(
            task_id=task,
            edge_type="data",
            from_algorithm_id=anchor.algorithm_id,
            from_data_id=baseline.data_id,
            to_algorithm_id=anchor.algorithm_id,
            to_data_id=data_state.data_id,
            proposed_by="system",
            expected_gain=0.0,
            expected_cost_s=0.0,
            rationale="Frozen initial-cross data column; prior and cost are not yet observed.",
            metadata={"column_name": column_name, "initial_cross": True},
        )
        edge_ids.append(store.register("edge", edge, actor="system"))

    audit = store.audit()
    return {
        "task": task,
        "dataset_id": dataset.dataset_id,
        "algorithm_ids": {name: state.algorithm_id for name, state in algorithms.items()},
        "data_ids": {name: state.data_id for name, state in data_states.items()},
        "initial_cross_edge_ids": edge_ids,
        "external_columns_deferred": [
            name for name in spec["columns"] if name not in data_states
        ],
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=Path("configs/grid_spec_spooky.yaml"))
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("data/spooky/source_manifest.json")
    )
    parser.add_argument("--root", type=Path, default=Path("out/unified_memory/spooky"))
    args = parser.parse_args()
    result = bootstrap_memory(args.spec, args.source_manifest, args.root)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
