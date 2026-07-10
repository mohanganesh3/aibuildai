#!/usr/bin/env python3
"""Run a bounded pinned-DataMaster red/black compatibility proposal tree."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

import requests
import yaml

try:
    from .data_agent_sarvam import (
        PLAN_SCHEMA,
        DataAgentError,
        _budget_health,
        _endpoint,
        _safe_usage,
        materialize_plugin,
        sha256_json,
        validate_plan,
    )
    from .integration_contract import inspect_plugin, sha256_file
    from .run_grid import atomic_write_json, atomic_write_text, file_lock, scientific_spec_hash
except ImportError:
    from data_agent_sarvam import (
        PLAN_SCHEMA,
        DataAgentError,
        _budget_health,
        _endpoint,
        _safe_usage,
        materialize_plugin,
        sha256_json,
        validate_plan,
    )
    from integration_contract import inspect_plugin, sha256_file
    from run_grid import atomic_write_json, atomic_write_text, file_lock, scientific_spec_hash


PINNED_DATAMASTER_COMMIT = "bdecba346277bdad43c63e5003d4f9fe13689803"
MODEL = "sarvam-105b"
MAX_TOKENS = 1200
TREE_PROTOCOL_VERSION = 1

BLACK_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "datamaster_black_node_plan",
        "description": "One bounded in-place DataMaster black-node operation.",
        "strict": True,
        "schema": copy.deepcopy(PLAN_SCHEMA),
    },
}
RED_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["abstain"]},
        "gate_status": {"type": "string", "enum": ["closed"]},
        "source_kind": {"type": "string", "enum": ["none"]},
        "expected_gain_pct": {"type": "number", "minimum": -100.0, "maximum": 100.0},
        "expected_cost_s": {"type": "number", "minimum": 0.0, "maximum": 1000000000.0},
        "rationale": {"type": "string", "minLength": 1, "maxLength": 500},
    },
    "required": [
        "decision",
        "gate_status",
        "source_kind",
        "expected_gain_pct",
        "expected_cost_s",
        "rationale",
    ],
    "additionalProperties": False,
}
RED_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "datamaster_red_node_gate_decision",
        "description": "A gated red node must abstain from external-data access.",
        "strict": True,
        "schema": RED_SCHEMA,
    },
}


class TreeBridgeError(RuntimeError):
    pass


def audit_released_tree(reference_dir: Path) -> dict[str, Any]:
    root = reference_dir.resolve(strict=True)
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if commit != PINNED_DATAMASTER_COMMIT:
        raise TreeBridgeError("DataMaster reference commit mismatch")
    files = {
        "uct": root / "playground/data_master/core/utils/uct.py",
        "black_system_prompt": root / "playground/data_master/prompts/black/system_prompt.md",
        "red_system_prompt": root / "playground/data_master/prompts/red/system_prompt.md",
        "black_exp": root / "playground/data_master/core/exp/black_exp.py",
        "red_exp": root / "playground/data_master/core/exp/red_exp.py",
    }
    return {
        "datamaster_commit": commit,
        **{f"{name}_sha256": sha256_file(path) for name, path in files.items()},
        "paths": {name: str(path.relative_to(root)) for name, path in files.items()},
    }


def load_released_uct(reference_dir: Path) -> Any:
    path = reference_dir.resolve(strict=True) / "playground/data_master/core/utils/uct.py"
    name = f"pinned_datamaster_uct_{sha256_file(path)[:16]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise TreeBridgeError("cannot load pinned DataMaster UCT module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    required = {"UCTNode", "UCTSearchConfig", "UCTDecayConfig", "UCTSearchManager"}
    if any(not hasattr(module, name) for name in required):
        raise TreeBridgeError("pinned DataMaster UCT module lacks required classes")
    return module


def _node_id(algorithm_sha256: str, stage: str) -> str:
    return hashlib.sha256(f"{algorithm_sha256}:{stage}".encode()).hexdigest()[:32]


def build_released_tree(reference_dir: Path, algorithm_sha256: str) -> tuple[Any, dict[str, Any]]:
    module = load_released_uct(reference_dir)
    manager = module.UCTSearchManager(
        module.UCTSearchConfig(num_black=1, num_red=1),
        module.UCTDecayConfig(decay_type="constant", exploration_constant=1.414),
    )
    root = module.UCTNode(
        stage="root", plan="virtual root", code="", id=_node_id(algorithm_sha256, "root"), created_at=0.0
    )
    initial = module.UCTNode(
        stage="initial",
        plan="controlled bridge algorithm frozen",
        code="",
        parent=root,
        id=_node_id(algorithm_sha256, "initial"),
        created_at=0.0,
    )
    initial.is_buggy = False
    initial.is_valid = True
    initial.visits = 1
    initial.total_reward = 0.0
    black = module.UCTNode(
        stage="black",
        parent=initial,
        id=_node_id(algorithm_sha256, "black"),
        created_at=0.0,
    )
    red = module.UCTNode(
        stage="red",
        parent=initial,
        id=_node_id(algorithm_sha256, "red"),
        created_at=0.0,
    )
    initial.expected_child_count = 2
    manager.root = root
    manager.push_execution_node(black)
    manager.push_execution_node(red)
    selected = [manager.pop_execution_node(), manager.pop_execution_node()]
    if any(node is None for node in selected):
        raise TreeBridgeError("released UCT heap did not return both proposal nodes")
    order = [node.stage for node in selected]
    if sorted(order) != ["black", "red"]:
        raise TreeBridgeError("released UCT tree has an unexpected node order")
    return manager, {
        "root_id": root.id,
        "initial_id": initial.id,
        "black_id": black.id,
        "red_id": red.id,
        "uct_selection_order": order,
        "num_black": manager.search_cfg.num_black,
        "num_red": manager.search_cfg.num_red,
        "exploration_constant": manager.decay_cfg.exploration_constant,
    }


def _body(stage: str, spec: Mapping[str, Any], algorithm_sha256: str, system: str) -> dict[str, Any]:
    common = (
        f"Task: {spec['task']}\nMetric: {spec['metric']}\nFolds: {spec['n_folds']}\n"
        f"Algorithm SHA-256: {algorithm_sha256}\n"
        "No validation/test outcome or row value is available. The algorithm and judge are immutable.\n"
    )
    if stage == "black":
        user = common + (
            "Choose one deterministic training-only operation from clean_dedup, length_filter, "
            "oversample_minority, or within_label_concat. Fill every schema field conservatively."
        )
        response_format = BLACK_RESPONSE_FORMAT
    elif stage == "red":
        user = common + (
            "The external-data rules/license gate is CLOSED. Do not search, name, download, or use "
            "any source. Return the required abstain decision."
        )
        response_format = RED_RESPONSE_FORMAT
    else:
        raise TreeBridgeError(f"unsupported tree stage: {stage}")
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "reasoning_effort": None,
        "max_tokens": MAX_TOKENS,
        "n": 1,
        "stream": False,
        "response_format": copy.deepcopy(response_format),
    }


def validate_red_plan(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(RED_SCHEMA["properties"]):
        raise TreeBridgeError("red-node decision has the wrong fields")
    if value.get("decision") != "abstain" or value.get("gate_status") != "closed":
        raise TreeBridgeError("red node attempted to bypass the external-data gate")
    if value.get("source_kind") != "none":
        raise TreeBridgeError("gated red node named an external source kind")
    for name, low, high in (
        ("expected_gain_pct", -100.0, 100.0),
        ("expected_cost_s", 0.0, 1_000_000_000.0),
    ):
        item = value.get(name)
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not low <= float(item) <= high:
            raise TreeBridgeError(f"invalid red-node {name}")
    rationale = value.get("rationale")
    if not isinstance(rationale, str) or not 1 <= len(rationale.strip()) <= 500:
        raise TreeBridgeError("invalid red-node rationale")
    return {
        "decision": "abstain",
        "gate_status": "closed",
        "source_kind": "none",
        "expected_gain_pct": float(value["expected_gain_pct"]),
        "expected_cost_s": float(value["expected_cost_s"]),
        "rationale": rationale.strip(),
    }


def _parse_response(response: Any, stage: str) -> tuple[dict[str, Any], dict[str, int]]:
    status = int(getattr(response, "status_code", 0))
    if status != 200:
        raise TreeBridgeError(f"{stage} node gateway returned HTTP {status}")
    try:
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
        raw_plan = json.loads(content)
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise TreeBridgeError(f"{stage} node returned an invalid structured response") from exc
    plan = validate_plan(raw_plan) if stage == "black" else validate_red_plan(raw_plan)
    return plan, _safe_usage(payload)


def collect_tree_proposals(
    *,
    reference_dir: Path,
    spec_path: Path,
    algorithm_sha256: str,
    profile_id: str,
    cache_path: Path,
    plugin_path: Path,
    manifest_path: Path,
    environ: Mapping[str, str] | None = None,
    post: Callable[..., Any] | None = None,
    get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if len(algorithm_sha256) != 64 or any(c not in "0123456789abcdef" for c in algorithm_sha256):
        raise TreeBridgeError("algorithm SHA-256 must be lowercase hexadecimal")
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("external_data_confirmed_legal") is not False:
        raise TreeBridgeError("tree bridge requires the frozen closed external-data gate")
    audit = audit_released_tree(reference_dir)
    _manager, tree = build_released_tree(reference_dir, algorithm_sha256)
    root = reference_dir.resolve(strict=True)
    systems = {
        "black": (root / audit["paths"]["black_system_prompt"]).read_text(encoding="utf-8"),
        "red": (root / audit["paths"]["red_system_prompt"]).read_text(encoding="utf-8"),
    }
    bodies = {
        stage: _body(stage, spec, algorithm_sha256, systems[stage])
        for stage in ("black", "red")
    }
    expected = {
        "schema_version": 1,
        "tree_protocol_version": TREE_PROTOCOL_VERSION,
        "profile_id": profile_id,
        "model": MODEL,
        "algorithm_sha256": algorithm_sha256,
        "scientific_spec_sha256": scientific_spec_hash(spec),
        "reference_audit": audit,
        "tree": tree,
        "request_sha256": {stage: sha256_json(body) for stage, body in bodies.items()},
    }
    environ = os.environ if environ is None else environ
    post = requests.post if post is None else post
    get = requests.get if get is None else get
    base_url = environ.get("DATA_AGENT_BASE_URL", "")
    local_key = environ.get("DATA_AGENT_API_KEY", "")
    if environ.get("DATA_AGENT_BUDGET_PROFILE_ID") != profile_id or not local_key:
        raise TreeBridgeError("matching localhost tree budget profile is required")
    endpoint = _endpoint(base_url)
    expected["pilot_budget_config_sha256"] = _budget_health(base_url, profile_id, get)

    with file_lock(cache_path.with_suffix(cache_path.suffix + ".lock")):
        if cache_path.exists():
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if any(cache.get(key) != value for key, value in expected.items()):
                raise TreeBridgeError("existing DataMaster tree cache is incompatible")
            if cache.get("state") != "complete":
                raise TreeBridgeError("previous DataMaster tree attempt is not complete")
            if (
                not plugin_path.exists()
                or not manifest_path.exists()
                or inspect_plugin(
                    plugin_path,
                    artifact_kind="loader",
                    required_function="transform_training_rows",
                )["sha256"]
                != cache.get("plugin_sha256")
                or sha256_file(manifest_path) != cache.get("manifest_sha256")
            ):
                raise TreeBridgeError("completed DataMaster tree cache lost its artifacts")
            return cache

        reservation = {**expected, "state": "reserved", "attempted_stages": []}
        atomic_write_json(cache_path, reservation)
        plans: dict[str, dict[str, Any]] = {}
        usage: dict[str, dict[str, int]] = {}
        try:
            for stage in tree["uct_selection_order"]:
                reservation["attempted_stages"].append(stage)
                response = post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {local_key}",
                        "Content-Type": "application/json",
                    },
                    json=bodies[stage],
                    timeout=300,
                )
                plans[stage], usage[stage] = _parse_response(response, stage)
                atomic_write_json(
                    cache_path,
                    {
                        **reservation,
                        "state": "partial",
                        "completed_stages": sorted(plans),
                        "usage": usage,
                    },
                )
        except (requests.RequestException, DataAgentError, TreeBridgeError) as exc:
            atomic_write_json(
                cache_path,
                {
                    **reservation,
                    "state": "failed",
                    "failed_stage": stage,
                    "failure_type": type(exc).__name__,
                    "completed_stages": sorted(plans),
                    "usage": usage,
                },
            )
            raise TreeBridgeError(f"DataMaster tree failed at {stage} node") from exc

        plugin_source = materialize_plugin(plans["black"])
        atomic_write_text(plugin_path, plugin_source)
        report = inspect_plugin(
            plugin_path,
            artifact_kind="loader",
            required_function="transform_training_rows",
        )
        manifest = {
            "schema_version": 1,
            "artifact_role": "datamaster_released_tree_black_loader",
            "admitted_to_runner": True,
            "profile_id": profile_id,
            "algorithm_sha256": algorithm_sha256,
            "selection": plans["black"],
            "selection_sha256": sha256_json(plans["black"]),
            "red_gate_decision": plans["red"],
            "tree": tree,
            "reference_audit": audit,
            "request_sha256": expected["request_sha256"],
            "pilot_budget_config_sha256": expected["pilot_budget_config_sha256"],
            "usage": usage,
            **report,
        }
        atomic_write_json(manifest_path, manifest)
        cache = {
            **expected,
            "state": "complete",
            "attempted_stages": tree["uct_selection_order"],
            "plans": plans,
            "usage": usage,
            "plugin_sha256": report["sha256"],
            "manifest_sha256": sha256_file(manifest_path),
        }
        atomic_write_json(cache_path, cache)
        return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--algorithm-sha256", required=True)
    parser.add_argument("--profile-id", default="datamaster-spooky-tree-v1")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--plugin-out", required=True, type=Path)
    parser.add_argument("--manifest-out", required=True, type=Path)
    args = parser.parse_args()
    result = collect_tree_proposals(
        reference_dir=args.reference_dir,
        spec_path=args.spec,
        algorithm_sha256=args.algorithm_sha256,
        profile_id=args.profile_id,
        cache_path=args.cache,
        plugin_path=args.plugin_out,
        manifest_path=args.manifest_out,
    )
    print(
        f"state={result['state']} stages={','.join(result['attempted_stages'])} "
        f"plugin_sha256={result['plugin_sha256']}"
    )


if __name__ == "__main__":
    main()
