"""Executable integrity contract between AIBuildAI algorithms and DataMaster loaders."""

from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


POLICY_VERSION = "aibuildai-datamaster-plugin-v1"
ALGORITHM_IMPORT_ROOTS = {
    "__future__",
    "collections",
    "dataclasses",
    "lightgbm",
    "math",
    "numpy",
    "re",
    "scipy",
    "sklearn",
    "typing",
}
LOADER_IMPORT_ROOTS = {
    "__future__",
    "collections",
    "math",
    "numpy",
    "re",
    "typing",
    "unicodedata",
}
DENIED_NAMES = {
    "__builtins__",
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "exit",
    "globals",
    "help",
    "input",
    "locals",
    "open",
    "quit",
}
DENIED_ATTRIBUTES = {
    "connect",
    "dump",
    "dumps",
    "fromfile",
    "load",
    "loads",
    "open",
    "popen",
    "read_bytes",
    "read_csv",
    "read_json",
    "read_parquet",
    "read_text",
    "request",
    "run",
    "save",
    "savetxt",
    "system",
    "to_csv",
    "to_json",
    "to_parquet",
    "urlopen",
    "write_bytes",
    "write_text",
}
LOADER_MODEL_IMPORT_PREFIXES = {
    "catboost",
    "lightgbm",
    "sklearn.ensemble",
    "sklearn.linear_model",
    "sklearn.naive_bayes",
    "sklearn.neural_network",
    "sklearn.svm",
    "torch.nn",
    "torch.optim",
    "xgboost",
}
LOADER_MODEL_IDENTIFIERS = {
    "classifier",
    "estimator",
    "fit",
    "fit_predict",
    "fit_transform",
    "model",
    "optimizer",
    "predict",
    "predict_proba",
    "regressor",
}
SEPARATION_AUDIT_ALGORITHM_IDENTIFIERS = {
    "classifier",
    "estimator",
    "fit",
    "model",
    "optimizer",
    "predict",
    "predict_proba",
    "regressor",
}


class ContractViolation(RuntimeError):
    """An artifact violates the frozen integration boundary."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_and_hash(path: Path, expected_sha256: str | None) -> tuple[Path, str]:
    resolved = Path(path).resolve(strict=True)
    actual = sha256_file(resolved)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ContractViolation(
            f"artifact hash mismatch for {resolved}: expected={expected_sha256} actual={actual}"
        )
    return resolved, actual


def _import_names(tree: ast.AST) -> list[str]:
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ContractViolation("relative imports are not permitted in plugins")
            imports.append(node.module or "")
    return sorted(set(imports))


def _validate_function_definition(node: ast.FunctionDef) -> None:
    defaults = list(node.args.defaults) + [
        value for value in node.args.kw_defaults if value is not None
    ]
    for value in defaults:
        try:
            ast.literal_eval(value)
        except (ValueError, TypeError):
            raise ContractViolation("plugin function defaults must be literal constants") from None
    annotations = [node.returns, *(arg.annotation for arg in node.args.args)]
    annotations.extend(arg.annotation for arg in node.args.kwonlyargs)
    if any(
        isinstance(descendant, ast.Call)
        for annotation in annotations
        if annotation is not None
        for descendant in ast.walk(annotation)
    ):
        raise ContractViolation("plugin annotations may not execute calls")


def _validate_class_definition(node: ast.ClassDef) -> None:
    if node.keywords or any(isinstance(descendant, ast.Call) for base in node.bases for descendant in ast.walk(base)):
        raise ContractViolation("plugin class bases may not execute calls or metaclasses")
    for item in node.body:
        if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(
            item.value.value, str
        ):
            continue
        if isinstance(item, ast.FunctionDef):
            if item.decorator_list:
                raise ContractViolation("plugin decorators are not permitted")
            _validate_function_definition(item)
            continue
        if isinstance(item, (ast.Assign, ast.AnnAssign)):
            try:
                ast.literal_eval(item.value)
            except (ValueError, TypeError):
                raise ContractViolation("plugin class assignments must be literal constants") from None
            continue
        if isinstance(item, ast.Pass):
            continue
        raise ContractViolation(
            f"class-level executable statement {type(item).__name__} is not permitted"
        )


def _validate_top_level(tree: ast.Module) -> None:
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(
            node.value.value, str
        ):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.decorator_list:
                raise ContractViolation("plugin decorators are not permitted")
            if isinstance(node, ast.FunctionDef):
                _validate_function_definition(node)
            if isinstance(node, ast.ClassDef):
                _validate_class_definition(node)
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            try:
                ast.literal_eval(value)
            except (ValueError, TypeError):
                raise ContractViolation("top-level assignments must be literal constants") from None
            continue
        raise ContractViolation(
            f"top-level executable statement {type(node).__name__} is not permitted"
        )


def validate_plugin_source(
    source: str,
    *,
    artifact_kind: str,
    required_function: str,
) -> dict[str, Any]:
    if artifact_kind not in {"algorithm", "loader"}:
        raise ValueError("artifact_kind must be algorithm or loader")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ContractViolation(f"plugin is not valid Python: {exc}") from exc
    _validate_top_level(tree)
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == required_function
    ]
    if len(functions) != 1:
        raise ContractViolation(f"plugin must define exactly one {required_function} function")
    required_args = {
        arg.arg for arg in functions[0].args.args + functions[0].args.kwonlyargs
    }
    expected_args = {"seed", "threads"} if artifact_kind == "algorithm" else {"rows", "rng"}
    if not expected_args <= required_args:
        raise ContractViolation(
            f"{required_function} must accept arguments {sorted(expected_args)}"
        )

    imports = _import_names(tree)
    allowed_roots = ALGORITHM_IMPORT_ROOTS if artifact_kind == "algorithm" else LOADER_IMPORT_ROOTS
    for imported in imports:
        root = imported.split(".", 1)[0]
        if root not in allowed_roots:
            raise ContractViolation(f"import {imported!r} is outside the {artifact_kind} allowlist")
        if artifact_kind == "loader" and any(
            imported == prefix or imported.startswith(prefix + ".")
            for prefix in LOADER_MODEL_IMPORT_PREFIXES
        ):
            raise ContractViolation(f"loader imports model code: {imported}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in DENIED_NAMES or node.id.startswith("__"):
                raise ContractViolation(f"denied identifier in plugin: {node.id}")
            if artifact_kind == "loader" and node.id.casefold() in LOADER_MODEL_IDENTIFIERS:
                raise ContractViolation(f"loader contains algorithm identifier: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in DENIED_ATTRIBUTES or node.attr.startswith("__"):
                raise ContractViolation(f"denied attribute in plugin: {node.attr}")
            if artifact_kind == "loader" and node.attr.casefold() in LOADER_MODEL_IDENTIFIERS:
                raise ContractViolation(f"loader contains algorithm attribute: {node.attr}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in DENIED_NAMES:
                raise ContractViolation(f"denied call in plugin: {node.func.id}")

    return {
        "policy_version": POLICY_VERSION,
        "artifact_kind": artifact_kind,
        "required_function": required_function,
        "imports": imports,
        "ast_sha256": hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(),
    }


def inspect_plugin(
    path: Path,
    *,
    artifact_kind: str,
    required_function: str,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    resolved, actual = _resolve_and_hash(path, expected_sha256)
    source = resolved.read_text(encoding="utf-8")
    report = validate_plugin_source(
        source,
        artifact_kind=artifact_kind,
        required_function=required_function,
    )
    return {"path": str(resolved), "sha256": actual, **report}


def _restricted_builtins() -> dict[str, Any]:
    names = {
        "Exception",
        "RuntimeError",
        "ValueError",
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "max",
        "min",
        "object",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "super",
        "tuple",
        "type",
        "zip",
        "__build_class__",
        "__import__",
    }
    return {name: getattr(builtins, name) for name in names}


def _load_function(path: Path, report: dict[str, Any]) -> Any:
    namespace: dict[str, Any] = {
        "__builtins__": _restricted_builtins(),
        "__name__": f"pilot_plugin_{report['sha256'][:16]}",
    }
    source = path.read_text(encoding="utf-8")
    exec(compile(source, str(path), "exec"), namespace, namespace)
    function = namespace.get(report["required_function"])
    if not callable(function):
        raise ContractViolation("required plugin function is not callable after load")
    return function


def build_candidate_model(
    path: Path,
    expected_sha256: str,
    *,
    seed: int,
    threads: int,
    factory: str = "build_model",
) -> Any:
    report = inspect_plugin(
        path,
        artifact_kind="algorithm",
        required_function=factory,
        expected_sha256=expected_sha256,
    )
    function = _load_function(Path(report["path"]), report)
    model = function(seed=int(seed), threads=int(threads))
    if not callable(getattr(model, "fit", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise ContractViolation("candidate factory must return a fresh fit/predict_proba estimator")
    return model


def _validate_loader_rows(
    before: list[dict[str, str]],
    after: Any,
    *,
    max_output_multiplier: float,
) -> list[dict[str, str]]:
    required = {"original_id", "text", "label", "source", "parent_ids"}
    if not isinstance(after, list) or not after:
        raise ContractViolation("loader plugin must return a non-empty list")
    if len(after) > max(1, int(math_ceil(len(before) * max_output_multiplier))):
        raise ContractViolation("loader plugin exceeded the frozen output-row multiplier")
    before_by_id = {row["original_id"]: row for row in before}
    output: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw in after:
        if not isinstance(raw, dict) or set(raw) != required:
            raise ContractViolation("each loader row must contain exactly the five contract fields")
        row = {key: str(raw[key]) for key in required}
        if not row["original_id"] or not row["text"].strip() or not row["label"]:
            raise ContractViolation("loader row ID, text, and label must be non-empty")
        if row["original_id"] in seen:
            raise ContractViolation("loader output IDs must be unique")
        seen.add(row["original_id"])
        parents = row["parent_ids"].split("|")
        if row["source"] == "original":
            original = before_by_id.get(row["original_id"])
            if original is None or parents != [row["original_id"]]:
                raise ContractViolation("original loader rows must preserve their ID and self-parent")
            if row["label"] != original["label"]:
                raise ContractViolation("loader cannot change an original row label")
        elif row["source"] == "synthetic":
            if row["original_id"] in before_by_id:
                raise ContractViolation("synthetic loader row cannot reuse an original ID")
            if not parents or any(parent not in before_by_id for parent in parents):
                raise ContractViolation("synthetic loader row has unknown training parent")
            parent_labels = {before_by_id[parent]["label"] for parent in parents}
            if parent_labels != {row["label"]}:
                raise ContractViolation("synthetic row label must agree with every parent")
        else:
            raise ContractViolation("loader plugins may emit only original or synthetic rows")
        output.append(row)
    return output


def math_ceil(value: float) -> int:
    integer = int(value)
    return integer if value == integer else integer + 1


def apply_loader_plugin(
    frame: pd.DataFrame,
    path: Path,
    expected_sha256: str,
    *,
    data_seed: int,
    max_output_multiplier: float = 3.0,
) -> pd.DataFrame:
    if max_output_multiplier < 1.0:
        raise ValueError("max_output_multiplier must be at least 1")
    report = inspect_plugin(
        path,
        artifact_kind="loader",
        required_function="transform_training_rows",
        expected_sha256=expected_sha256,
    )
    function = _load_function(Path(report["path"]), report)
    before = [
        {key: str(value) for key, value in row.items()}
        for row in frame[
            ["original_id", "text", "label", "source", "parent_ids"]
        ].to_dict(orient="records")
    ]

    def execute_once() -> list[dict[str, str]]:
        raw = function(rows=copy.deepcopy(before), rng=np.random.default_rng(data_seed))
        return _validate_loader_rows(
            before, raw, max_output_multiplier=max_output_multiplier
        )

    first = execute_once()
    second = execute_once()
    if json.dumps(first, sort_keys=True, separators=(",", ":")) != json.dumps(
        second, sort_keys=True, separators=(",", ":")
    ):
        raise ContractViolation("loader plugin is not deterministic for its frozen data seed")
    return pd.DataFrame(first, columns=["original_id", "text", "label", "source", "parent_ids"])


def audit_separated_datamaster_artifacts(
    frozen_template: Path,
    node_template: Path,
    loader_path: Path,
) -> dict[str, Any]:
    frozen_template, frozen_sha = _resolve_and_hash(frozen_template, None)
    node_template, node_sha = _resolve_and_hash(node_template, None)
    loader_path, loader_sha = _resolve_and_hash(loader_path, None)
    if frozen_sha != node_sha or frozen_template.read_bytes() != node_template.read_bytes():
        raise ContractViolation("DataMaster node changed the frozen algorithm template")
    source = loader_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ContractViolation(f"DataMaster loader is invalid Python: {exc}") from exc
    imports = _import_names(tree)
    for imported in imports:
        if any(
            imported == prefix or imported.startswith(prefix + ".")
            for prefix in LOADER_MODEL_IMPORT_PREFIXES
        ):
            raise ContractViolation(f"DataMaster loader imports algorithm module {imported}")
    for node in ast.walk(tree):
        name = None
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.Attribute):
            name = node.attr
        if name and name.casefold() in SEPARATION_AUDIT_ALGORITHM_IDENTIFIERS:
            raise ContractViolation(f"DataMaster loader contains algorithm operation {name}")
    return {
        "policy_version": POLICY_VERSION,
        "template_unchanged": True,
        "algorithm_template_sha256": frozen_sha,
        "node_template_sha256": node_sha,
        "loader_sha256": loader_sha,
        "loader_imports": imports,
        "admitted_to_runner": False,
        "note": "separation audit only; convert to the stricter transform_training_rows contract before execution",
    }
