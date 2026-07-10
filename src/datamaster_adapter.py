#!/usr/bin/env python3
"""Freeze and audit artifacts at the AIBuildAI/DataMaster integration seam."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from pathlib import Path
from typing import Any

try:
    from .integration_contract import (
        POLICY_VERSION,
        ContractViolation,
        audit_separated_datamaster_artifacts,
        inspect_plugin,
        sha256_file,
    )
    from .run_grid import atomic_write_json
except ImportError:
    from integration_contract import (
        POLICY_VERSION,
        ContractViolation,
        audit_separated_datamaster_artifacts,
        inspect_plugin,
        sha256_file,
    )
    from run_grid import atomic_write_json


PINNED_DATAMASTER_COMMIT = "bdecba346277bdad43c63e5003d4f9fe13689803"


def audit_datamaster_reference(reference_dir: Path) -> dict[str, Any]:
    root = reference_dir.resolve(strict=True)
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if commit != PINNED_DATAMASTER_COMMIT:
        raise ContractViolation(
            f"DataMaster reference commit mismatch: {commit} != {PINNED_DATAMASTER_COMMIT}"
        )
    tool_path = root / "playground/search_dataset_tools/operate_submission/for_datanode.py"
    assembly_path = root / "playground/search_dataset_tools/operate_submission/_submission_utils.py"
    tool_source = tool_path.read_text(encoding="utf-8")
    tree = ast.parse(tool_source)
    function_reports = {}
    for name in ["write_code", "fix_code"]:
        matches = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        ]
        if len(matches) != 1:
            raise ContractViolation(f"expected exactly one DataMaster {name} tool")
        writes = [
            node
            for node in ast.walk(matches[0])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "write_text"
        ]
        if not writes:
            raise ContractViolation(f"DataMaster {name} no longer contains an artifact write")
        receivers = []
        for write in writes:
            receiver = write.func.value
            receivers.append(receiver.id if isinstance(receiver, ast.Name) else ast.dump(receiver))
        if set(receivers) != {"dataloader_path"}:
            raise ContractViolation(f"DataMaster {name} writes outside dataloader_path: {receivers}")
        function_reports[name] = {"write_receivers": receivers}

    assembly_source = assembly_path.read_text(encoding="utf-8")
    required_fragments = [
        "base_dataloader_content",
        "dataloader_content",
        "template_content",
        "def _assemble_code",
    ]
    if any(fragment not in assembly_source for fragment in required_fragments):
        raise ContractViolation("DataMaster separated assembly contract changed")
    return {
        "policy_version": POLICY_VERSION,
        "datamaster_commit": commit,
        "for_datanode_path": str(tool_path.relative_to(root)),
        "for_datanode_sha256": sha256_file(tool_path),
        "assembly_path": str(assembly_path.relative_to(root)),
        "assembly_sha256": sha256_file(assembly_path),
        "write_tools": function_reports,
        "finding": "write_code and fix_code write only dataloader_path; template remains read-only",
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    atomic_write_json(path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    algorithm = subparsers.add_parser("freeze-algorithm")
    algorithm.add_argument("--plugin", required=True, type=Path)
    algorithm.add_argument("--factory", default="build_model")
    algorithm.add_argument(
        "--artifact-role",
        choices=["aibuildai_algorithm", "controlled_bridge_algorithm"],
        default="aibuildai_algorithm",
    )
    algorithm.add_argument("--output", required=True, type=Path)

    loader = subparsers.add_parser("freeze-loader")
    loader.add_argument("--plugin", required=True, type=Path)
    loader.add_argument("--algorithm-sha256", required=True)
    loader.add_argument("--upstream-loader", type=Path)
    loader.add_argument("--output", required=True, type=Path)

    separated = subparsers.add_parser("audit-separated")
    separated.add_argument("--frozen-template", required=True, type=Path)
    separated.add_argument("--node-template", required=True, type=Path)
    separated.add_argument("--loader", required=True, type=Path)
    separated.add_argument("--output", required=True, type=Path)

    reference = subparsers.add_parser("audit-reference")
    reference.add_argument("--reference-dir", required=True, type=Path)
    reference.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.command == "freeze-algorithm":
        report = inspect_plugin(
            args.plugin,
            artifact_kind="algorithm",
            required_function=args.factory,
        )
        write_manifest(
            args.output,
            {
                "schema_version": 1,
                "artifact_role": args.artifact_role,
                "admitted_to_runner": True,
                **report,
            },
        )
    elif args.command == "freeze-loader":
        report = inspect_plugin(
            args.plugin,
            artifact_kind="loader",
            required_function="transform_training_rows",
        )
        manifest = {
            "schema_version": 1,
            "artifact_role": "datamaster_loader",
            "admitted_to_runner": True,
            "algorithm_sha256": args.algorithm_sha256,
            **report,
        }
        if args.upstream_loader:
            manifest["upstream_datamaster_loader_path"] = str(
                args.upstream_loader.resolve(strict=True)
            )
            manifest["upstream_datamaster_loader_sha256"] = sha256_file(
                args.upstream_loader
            )
        write_manifest(args.output, manifest)
    elif args.command == "audit-separated":
        report = audit_separated_datamaster_artifacts(
            args.frozen_template, args.node_template, args.loader
        )
        write_manifest(
            args.output,
            {
                "schema_version": 1,
                "artifact_role": "datamaster_separation_audit",
                **report,
            },
        )
    elif args.command == "audit-reference":
        write_manifest(
            args.output,
            {
                "schema_version": 1,
                "artifact_role": "datamaster_reference_audit",
                **audit_datamaster_reference(args.reference_dir),
            },
        )


if __name__ == "__main__":
    main()
