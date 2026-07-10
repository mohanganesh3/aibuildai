#!/usr/bin/env python3
"""Create the hash-pinned fixed-row product-ablation grid specification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

try:
    from .integration_contract import inspect_plugin, sha256_file
    from .run_grid import atomic_write_text, scientific_spec_hash
except ImportError:
    from integration_contract import inspect_plugin, sha256_file
    from run_grid import atomic_write_text, scientific_spec_hash


class FreezeError(RuntimeError):
    pass


def read_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value.get("admitted_to_runner"):
        raise FreezeError(f"artifact manifest is not admitted: {path}")
    return value


def repo_relative(path: Path, root: Path) -> str:
    resolved = path.resolve(strict=True)
    try:
        return str(resolved.relative_to(root.resolve(strict=True)))
    except ValueError as exc:
        raise FreezeError(f"frozen artifact must live inside the pilot repository: {path}") from exc


def build_product_spec(
    base_spec_path: Path,
    candidate_plugin: Path,
    candidate_manifest_path: Path,
    loader_plugin: Path,
    loader_manifest_path: Path,
    *,
    project_root: Path,
) -> dict[str, Any]:
    base = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict) or base.get("task") != "spooky":
        raise FreezeError("product extension requires the frozen Spooky base spec")
    candidate_manifest = read_manifest(candidate_manifest_path)
    loader_manifest = read_manifest(loader_manifest_path)
    candidate_report = inspect_plugin(
        candidate_plugin,
        artifact_kind="algorithm",
        required_function="build_model",
    )
    loader_report = inspect_plugin(
        loader_plugin,
        artifact_kind="loader",
        required_function="transform_training_rows",
    )
    candidate_sha = candidate_report["sha256"]
    loader_sha = loader_report["sha256"]
    if candidate_manifest.get("sha256") != candidate_sha:
        raise FreezeError("candidate manifest/plugin SHA-256 mismatch")
    if loader_manifest.get("sha256") != loader_sha:
        raise FreezeError("loader manifest/plugin SHA-256 mismatch")
    if loader_manifest.get("algorithm_sha256") != candidate_sha:
        raise FreezeError("loader was not frozen against this candidate algorithm")

    algorithm_origin = candidate_manifest.get("artifact_role", "aibuildai_algorithm")
    if algorithm_origin not in {"aibuildai_algorithm", "controlled_bridge_algorithm"}:
        raise FreezeError("candidate manifest has an unsupported algorithm origin")
    product_generated = algorithm_origin == "aibuildai_algorithm"
    task_name = "spooky_product" if product_generated else "spooky_controlled_bridge"
    row_name = "aibuildai_v1_candidate" if product_generated else "controlled_bridge_tfidf_lr"
    data_column = "D_agent_sarvam" if product_generated else "D_datamaster_tree"

    required_base_columns = ["D0_baseline", "D1_clean", "D3_concat"]
    if any(name not in base["columns"] for name in required_base_columns):
        raise FreezeError("base spec lacks a predeclared product column")
    candidate_relative = repo_relative(candidate_plugin, project_root)
    loader_relative = repo_relative(loader_plugin, project_root)
    candidate_manifest_relative = repo_relative(candidate_manifest_path, project_root)
    loader_manifest_relative = repo_relative(loader_manifest_path, project_root)
    output = {
        "task": task_name,
        "data_seed_namespace": base.get("data_seed_namespace", base["task"]),
        "data_dir": base["data_dir"],
        "metric": base["metric"],
        "n_folds": base["n_folds"],
        "seeds": list(base["seeds"]),
        "fold_seed": base["fold_seed"],
        "fold_grouping": base.get("fold_grouping", "none"),
        "data_seed": base["data_seed"],
        "text_column": base["text_column"],
        "label_column": base["label_column"],
        "id_column": base["id_column"],
        "class_order": list(base["class_order"]),
        "val_hash_file": base["val_hash_file"],
        "baseline_column": "D0_baseline",
        "primary_product_row": row_name,
        "primary_algorithm_row": row_name,
        "before_seed_members": [0, 1, 2],
        "after_data_members": ["D0_baseline", "D1_clean", "D3_concat"],
        "data_agent_column": data_column,
        "bootstrap_resamples": int(base.get("bootstrap_resamples", 2000)),
        "rows": {
            row_name: {
                "kind": "aibuildai_plugin" if product_generated else "algorithm_plugin",
                "params": {
                    "path": candidate_relative,
                    "sha256": candidate_sha,
                    "factory": "build_model",
                },
            }
        },
        "columns": {
            name: dict(base["columns"][name]) for name in required_base_columns
        },
        "product_artifacts": {
            "algorithm_origin": algorithm_origin,
            "algorithm_sha256": candidate_sha,
            "algorithm_manifest": candidate_manifest_relative,
            "algorithm_manifest_sha256": sha256_file(candidate_manifest_path),
            "aibuildai_version": "1.0.2" if product_generated else None,
            "aibuildai_candidate_sha256": candidate_sha if product_generated else None,
            "primary_aibuildai_outcome": (
                "accepted_candidate" if product_generated else "failed_no_candidate"
            ),
            "datamaster_loader_sha256": loader_sha,
            "datamaster_loader_manifest": loader_manifest_relative,
            "datamaster_loader_manifest_sha256": sha256_file(loader_manifest_path),
            "datamaster_selection": loader_manifest.get("selection"),
            "datamaster_profile_id": loader_manifest.get("profile_id"),
        },
        "external_data_confirmed_legal": False,
    }
    output["columns"][data_column] = {
        "op": "datamaster_loader_plugin",
        "path": loader_relative,
        "sha256": loader_sha,
        "max_output_multiplier": 3.0,
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-spec", type=Path, default=Path("configs/grid_spec_spooky.yaml"))
    parser.add_argument("--candidate-plugin", required=True, type=Path)
    parser.add_argument("--candidate-manifest", required=True, type=Path)
    parser.add_argument("--loader-plugin", required=True, type=Path)
    parser.add_argument("--loader-manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("configs/grid_spec_spooky_product.yaml"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    spec = build_product_spec(
        args.base_spec,
        args.candidate_plugin,
        args.candidate_manifest,
        args.loader_plugin,
        args.loader_manifest,
        project_root=args.project_root,
    )
    encoded = yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != encoded:
        raise FreezeError(f"refusing to replace a different frozen product spec: {args.output}")
    atomic_write_text(args.output, encoded)
    print(f"wrote {args.output}")
    print(f"scientific_spec_sha256={scientific_spec_hash(spec)}")
    print(f"file_sha256={sha256_file(args.output)}")


if __name__ == "__main__":
    main()
