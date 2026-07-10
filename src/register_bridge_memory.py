#!/usr/bin/env python3
"""Register the controlled algorithm and released-tree data edge in unified memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

try:
    from .integration_contract import inspect_plugin, sha256_file
    from .unified_state import (
        AlgorithmState,
        DataState,
        EdgeProposal,
        SharedMemoryStore,
        StateError,
    )
except ImportError:
    from integration_contract import inspect_plugin, sha256_file
    from unified_state import (
        AlgorithmState,
        DataState,
        EdgeProposal,
        SharedMemoryStore,
        StateError,
    )


class BridgeRegistrationError(RuntimeError):
    pass


def _load_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value.get("admitted_to_runner"):
        raise BridgeRegistrationError(f"artifact manifest is not admitted: {path}")
    return value


def _one(values: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool], label: str) -> dict[str, Any]:
    selected = [value for value in values if predicate(value)]
    if len(selected) != 1:
        raise BridgeRegistrationError(f"expected exactly one {label}, found {len(selected)}")
    return selected[0]


def register_bridge(
    *,
    root: Path,
    algorithm_plugin: Path,
    algorithm_manifest_path: Path,
    loader_plugin: Path,
    loader_manifest_path: Path,
) -> dict[str, Any]:
    store = SharedMemoryStore(root)
    snapshot = store.snapshot()
    algorithm_manifest = _load_manifest(algorithm_manifest_path)
    loader_manifest = _load_manifest(loader_manifest_path)
    if algorithm_manifest.get("artifact_role") != "controlled_bridge_algorithm":
        raise BridgeRegistrationError("algorithm manifest is not the controlled bridge")
    if loader_manifest.get("artifact_role") != "datamaster_released_tree_black_loader":
        raise BridgeRegistrationError("loader manifest is not the released-tree black artifact")
    algorithm_report = inspect_plugin(
        algorithm_plugin,
        artifact_kind="algorithm",
        required_function="build_model",
    )
    loader_report = inspect_plugin(
        loader_plugin,
        artifact_kind="loader",
        required_function="transform_training_rows",
    )
    if algorithm_manifest.get("sha256") != algorithm_report["sha256"]:
        raise BridgeRegistrationError("controlled algorithm manifest/hash mismatch")
    if loader_manifest.get("sha256") != loader_report["sha256"]:
        raise BridgeRegistrationError("tree loader manifest/hash mismatch")
    if loader_manifest.get("algorithm_sha256") != algorithm_report["sha256"]:
        raise BridgeRegistrationError("tree loader is bound to a different algorithm")

    algorithms = list(snapshot["algorithm"].values())
    data_states = list(snapshot["data"].values())
    datasets = list(snapshot["dataset"].values())
    parent_algorithm = _one(
        algorithms,
        lambda value: value.get("task_id") == "spooky"
        and value.get("metadata", {}).get("row_name") == "tfidf_lr",
        "spooky tfidf_lr parent algorithm",
    )
    baseline = _one(
        data_states,
        lambda value: value.get("task_id") == "spooky"
        and value.get("metadata", {}).get("column_name") == "D0_baseline",
        "spooky baseline data state",
    )
    dataset = _one(
        datasets,
        lambda value: value.get("task_id") == "spooky" and not value.get("external"),
        "spooky canonical dataset",
    )

    algorithm = AlgorithmState.create(
        task_id="spooky",
        producer="classical",
        artifact_sha256=algorithm_report["sha256"],
        artifact_path=str(algorithm_plugin),
        parent_algorithm_id=parent_algorithm["algorithm_id"],
        operation="controlled_bridge:tfidf_lr_plugin",
        capabilities=["cpu", "fold_local_fit", "predict_proba", "executable"],
        metadata={
            "artifact_role": "controlled_bridge_algorithm",
            "manifest_sha256": sha256_file(algorithm_manifest_path),
            "not_aibuildai_output": True,
        },
    )
    store.register("algorithm", algorithm, actor="system")

    selection = loader_manifest.get("selection") or {}
    red = loader_manifest.get("red_gate_decision") or {}
    tree = loader_manifest.get("tree") or {}
    data_state = DataState.create(
        task_id="spooky",
        producer="datamaster",
        stage="black",
        artifact_sha256=loader_report["sha256"],
        artifact_path=str(loader_plugin),
        parent_data_id=baseline["data_id"],
        operation=f"released_tree:black:{selection.get('operation', 'unknown')}",
        dataset_ids=[dataset["dataset_id"]],
        external=False,
        capabilities=["ancestry_checked", "deterministic", "fold_local", "released_uct"],
        metadata={
            "artifact_role": "datamaster_released_tree_black_loader",
            "manifest_sha256": sha256_file(loader_manifest_path),
            "profile_id": loader_manifest.get("profile_id"),
            "red_gate_decision": red.get("decision"),
            "red_gate_status": red.get("gate_status"),
            "uct_selection_order": tree.get("uct_selection_order"),
        },
    )
    store.register("data", data_state, actor="datamaster")

    edge = EdgeProposal.create(
        task_id="spooky",
        edge_type="data",
        from_algorithm_id=algorithm.algorithm_id,
        from_data_id=baseline["data_id"],
        to_algorithm_id=algorithm.algorithm_id,
        to_data_id=data_state.data_id,
        proposed_by="datamaster_released_tree",
        expected_gain=0.0,
        expected_cost_s=float(selection.get("expected_cost_s", 0.0)),
        rationale=(
            "Pinned released-tree black node selected a trusted in-place operation before outcomes; "
            "raw percentage gain is retained only as metadata until a baseline is observed."
        ),
        prior_sha256=loader_manifest.get("selection_sha256"),
        metadata={
            "operation": selection.get("operation"),
            "raw_expected_gain_pct": selection.get("expected_gain_pct"),
            "red_abstained": red.get("decision") == "abstain",
            "controlled_algorithm": True,
        },
    )
    store.register("edge", edge, actor="datamaster")
    return {
        "algorithm_id": algorithm.algorithm_id,
        "data_id": data_state.data_id,
        "edge_id": edge.edge_id,
        "audit": store.audit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path("out/unified_memory/spooky"), type=Path)
    parser.add_argument("--algorithm-plugin", required=True, type=Path)
    parser.add_argument("--algorithm-manifest", required=True, type=Path)
    parser.add_argument("--loader-plugin", required=True, type=Path)
    parser.add_argument("--loader-manifest", required=True, type=Path)
    args = parser.parse_args()
    result = register_bridge(
        root=args.root,
        algorithm_plugin=args.algorithm_plugin,
        algorithm_manifest_path=args.algorithm_manifest,
        loader_plugin=args.loader_plugin,
        loader_manifest_path=args.loader_manifest,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
