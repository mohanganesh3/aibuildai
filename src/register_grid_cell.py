#!/usr/bin/env python3
"""Validate a completed grid cell and import it through the unified judge boundary."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

try:
    from .run_grid import (
        audit_cross_fold_duplicates,
        build_fold_manifest,
        cell_paths,
        load_sources,
        load_spec,
        select_cells,
        sha256_file,
        stable_json_hash,
        validate_saved_cell,
    )
    from .unified_executor import EvaluationPayload, ExecutionContext, UnifiedEdgeExecutor
    from .unified_state import SharedMemoryStore
except ImportError:
    from run_grid import (
        audit_cross_fold_duplicates,
        build_fold_manifest,
        cell_paths,
        load_sources,
        load_spec,
        select_cells,
        sha256_file,
        stable_json_hash,
        validate_saved_cell,
    )
    from unified_executor import EvaluationPayload, ExecutionContext, UnifiedEdgeExecutor
    from unified_state import SharedMemoryStore


class GridCellRegistrationError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _prepare_grid(spec_path_value: str) -> tuple[Any, ...]:
    spec_path = Path(spec_path_value)
    spec, spec_hash = load_spec(spec_path)
    canonical, _, source_hashes = load_sources(spec)
    manifest, classes, fold_hash = build_fold_manifest(
        canonical, spec, source_hashes["train"]
    )
    audit_cross_fold_duplicates(canonical, manifest, spec)
    ids_hash = stable_json_hash(canonical["original_id"].astype(str).tolist())
    y = canonical["label"].map(
        {label: index for index, label in enumerate(classes)}
    ).to_numpy()
    return spec, spec_hash, canonical, source_hashes, classes, fold_hash, ids_hash, y


def _one(
    values: list[dict[str, Any]],
    predicate: Callable[[dict[str, Any]], bool],
    label: str,
) -> dict[str, Any]:
    selected = [value for value in values if predicate(value)]
    if len(selected) != 1:
        raise GridCellRegistrationError(
            f"expected exactly one unified {label}, found {len(selected)}"
        )
    return selected[0]


def _resolve_states(
    snapshot: dict[str, dict[str, dict[str, Any]]],
    *,
    memory_task: str,
    row: str,
    row_cfg: dict[str, Any],
    col: str,
    col_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    algorithms = list(snapshot["algorithm"].values())
    data_states = list(snapshot["data"].values())
    if row_cfg.get("kind") in {"aibuildai_plugin", "algorithm_plugin"}:
        algorithm_sha = str(row_cfg.get("params", {}).get("sha256", ""))
        algorithm = _one(
            algorithms,
            lambda value: value.get("task_id") == memory_task
            and value.get("artifact_sha256") == algorithm_sha,
            f"algorithm state for {row}",
        )
    else:
        algorithm = _one(
            algorithms,
            lambda value: value.get("task_id") == memory_task
            and value.get("metadata", {}).get("row_name") == row,
            f"algorithm state for {row}",
        )
    if col_cfg.get("op") == "datamaster_loader_plugin":
        data_sha = str(col_cfg.get("sha256", ""))
        data_state = _one(
            data_states,
            lambda value: value.get("task_id") == memory_task
            and value.get("artifact_sha256") == data_sha,
            f"data state for {col}",
        )
    else:
        data_state = _one(
            data_states,
            lambda value: value.get("task_id") == memory_task
            and value.get("metadata", {}).get("column_name") == col,
            f"data state for {col}",
        )
    return algorithm, data_state


def register_grid_cell(
    *,
    memory_root: Path,
    spec_path: Path,
    row: str,
    col: str,
    seed: int,
) -> dict[str, Any]:
    (
        spec,
        spec_hash,
        canonical,
        source_hashes,
        classes,
        fold_hash,
        ids_hash,
        y,
    ) = _prepare_grid(str(spec_path.resolve()))
    if row not in spec["rows"] or col not in spec["columns"]:
        raise GridCellRegistrationError("requested row/column is absent from the frozen spec")
    if seed not in {int(value) for value in spec["seeds"]}:
        raise GridCellRegistrationError("requested seed is absent from the frozen spec")

    paths = cell_paths(str(spec["task"]), row, col, seed)
    validate_saved_cell(
        paths, len(canonical), classes, ids_hash, fold_hash, spec_hash, y
    )
    result = json.loads(paths["result"].read_text(encoding="utf-8"))

    memory_task = str(spec.get("data_seed_namespace", spec["task"]))
    store = SharedMemoryStore(memory_root)
    algorithm, data_state = _resolve_states(
        store.snapshot(),
        memory_task=memory_task,
        row=row,
        row_cfg=spec["rows"][row],
        col=col,
        col_cfg=spec["columns"][col],
    )
    context = ExecutionContext(
        task_id=memory_task,
        seed=seed,
        metric_name="cv_logloss",
        metric_direction="minimize",
        source_train_sha256=source_hashes["train"],
        fold_sha256=fold_hash,
        spec_sha256=spec_hash,
    )
    costs = {
        "process_cpu_s": float(result["cpu_s"]),
        "wall_s": float(result["wall_s"]),
        "peak_rss_mb": float(result["peak_rss_mb"]),
        "cpu_user_s": float(result["cpu_user_s"]),
        "cpu_system_s": float(result["cpu_system_s"]),
        "prep_cpu_s": float(result["prep_cpu_s"]),
        "prep_wall_s": float(result["prep_wall_s"]),
        "model_cpu_s": float(result["model_cpu_s"]),
        "model_wall_s": float(result["model_wall_s"]),
    }
    metadata = {
        "grid_task": str(spec["task"]),
        "row": row,
        "column": col,
        "grid_result_sha256": sha256_file(paths["result"]),
        "grid_meta_sha256": sha256_file(paths["meta"]),
        "grid_oof_sha256": sha256_file(paths["oof"]),
        "source_test_sha256": str(result["source_test_sha256"]),
        "ids_sha256": str(result["ids_hash"]),
        "data_state_sha256": str(result["data_state_hash"]),
        "component_hashes": dict(result.get("component_hashes", {})),
        "threads": int(result["threads"]),
    }
    if "controlled_bridge_algorithm" in metadata["component_hashes"]:
        metadata["process_cpu_scope"] = (
            "parent_process_only_joblib_descendants_excluded"
        )
    payload = EvaluationPayload.create(
        metric_value=float(result["cv_logloss"]),
        oof_bytes=paths["oof"].read_bytes(),
        costs=costs,
        metadata=metadata,
    )
    execution = UnifiedEdgeExecutor(store).execute_cell(
        algorithm_id=str(algorithm["algorithm_id"]),
        data_id=str(data_state["data_id"]),
        context=context,
        evaluator=lambda _algorithm, _data, _context: payload,
    )
    return {
        "observation_id": execution.observation.observation_id,
        "algorithm_id": execution.observation.algorithm_id,
        "data_id": execution.observation.data_id,
        "metric_value": execution.observation.metric_value,
        "oof_sha256": execution.observation.oof_sha256,
        "result_sha256": execution.observation.result_sha256,
        "resumed": execution.resumed,
        "artifact_dir": str(execution.artifact_dir),
        "audit": store.audit(),
    }


def register_grid_matrix(
    *,
    memory_root: Path,
    spec_path: Path,
    column_scope: str = "primary",
) -> dict[str, Any]:
    spec = _prepare_grid(str(spec_path.resolve()))[0]
    observations: dict[str, str] = {}
    new_count = 0
    resumed_count = 0
    cells = select_cells(spec, "0/1", None, None, None, column_scope)
    for row, col, seed in cells:
        result = register_grid_cell(
            memory_root=memory_root,
            spec_path=spec_path,
            row=str(row),
            col=str(col),
            seed=int(seed),
        )
        key = f"{row}__{col}__{seed}"
        observations[key] = str(result["observation_id"])
        if result["resumed"]:
            resumed_count += 1
        else:
            new_count += 1
    return {
        "task": str(spec["task"]),
        "registered_cells": len(observations),
        "new_observations": new_count,
        "resumed_observations": resumed_count,
        "observation_ids": observations,
        "audit": SharedMemoryStore(memory_root).audit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-root", type=Path, default=Path("out/unified_memory/spooky"))
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--all", action="store_true", help="register the complete frozen matrix")
    parser.add_argument(
        "--column-scope", choices=["primary", "all", "external"], default="primary"
    )
    parser.add_argument("--row")
    parser.add_argument("--col")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.all:
        if args.row is not None or args.col is not None or args.seed is not None:
            parser.error("--all cannot be combined with --row/--col/--seed")
        result = register_grid_matrix(
            memory_root=args.memory_root,
            spec_path=args.spec,
            column_scope=args.column_scope,
        )
    else:
        if args.row is None or args.col is None or args.seed is None:
            parser.error("single-cell mode requires --row, --col, and --seed")
        result = register_grid_cell(
            memory_root=args.memory_root,
            spec_path=args.spec,
            row=args.row,
            col=args.col,
            seed=args.seed,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
