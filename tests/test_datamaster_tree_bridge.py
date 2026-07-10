from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.datamaster_tree_bridge import (
    PINNED_DATAMASTER_COMMIT,
    TreeBridgeError,
    audit_released_tree,
    build_released_tree,
    collect_tree_proposals,
)
from src.integration_contract import inspect_plugin


class Response:
    def __init__(self, payload: dict[str, Any], status_code: int = 200):
        self.payload = payload
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return self.payload


def completion(content: dict[str, Any]) -> Response:
    return Response(
        {
            "choices": [{"message": {"content": json.dumps(content)}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
    )


def reference_root() -> Path:
    return Path(__file__).parents[1] / "references/DataMaster"


@pytest.mark.skipif(not reference_root().exists(), reason="pinned DataMaster clone absent")
def test_released_tree_audit_and_selection_are_deterministic():
    audit = audit_released_tree(reference_root())
    assert audit["datamaster_commit"] == PINNED_DATAMASTER_COMMIT
    _first, first_tree = build_released_tree(reference_root(), "a" * 64)
    _second, second_tree = build_released_tree(reference_root(), "a" * 64)
    assert first_tree == second_tree
    assert sorted(first_tree["uct_selection_order"]) == ["black", "red"]


@pytest.mark.skipif(not reference_root().exists(), reason="pinned DataMaster clone absent")
def test_bounded_tree_materializes_only_black_loader(tmp_path: Path):
    calls: list[dict[str, Any]] = []

    def get(_url: str, **_kwargs: Any) -> Response:
        return Response(
            {
                "profile_id": "tree-profile",
                "pilot_budget": {"config_sha256": "f" * 64},
            }
        )

    def post(_url: str, **kwargs: Any) -> Response:
        body = kwargs["json"]
        calls.append(body)
        schema_name = body["response_format"]["json_schema"]["name"]
        if schema_name == "datamaster_black_node_plan":
            return completion(
                {
                    "operation": "clean_dedup",
                    "min_chars": 10,
                    "max_chars": 800,
                    "strength": 0.5,
                    "pairs_frac": 0.2,
                    "expected_gain_pct": 0.2,
                    "expected_cost_s": 3.0,
                    "rationale": "Deterministic cleanup.",
                    "primary_risk": "May remove repeated evidence.",
                }
            )
        return completion(
            {
                "decision": "abstain",
                "gate_status": "closed",
                "source_kind": "none",
                "expected_gain_pct": 0.0,
                "expected_cost_s": 0.0,
                "rationale": "External-data gate is closed.",
            }
        )

    plugin = tmp_path / "tree_loader.py"
    manifest = tmp_path / "tree_loader.manifest.json"
    cache = collect_tree_proposals(
        reference_dir=reference_root(),
        spec_path=Path(__file__).parents[1] / "configs/grid_spec_spooky.yaml",
        algorithm_sha256="a" * 64,
        profile_id="tree-profile",
        cache_path=tmp_path / "tree.cache.json",
        plugin_path=plugin,
        manifest_path=manifest,
        environ={
            "DATA_AGENT_BASE_URL": "http://127.0.0.1:18081/v1",
            "DATA_AGENT_API_KEY": "local",
            "DATA_AGENT_BUDGET_PROFILE_ID": "tree-profile",
        },
        post=post,
        get=get,
    )
    assert cache["state"] == "complete"
    assert len(calls) == 2
    assert manifest.exists()
    frozen = json.loads(manifest.read_text())
    assert frozen["artifact_role"] == "datamaster_released_tree_black_loader"
    assert frozen["red_gate_decision"]["decision"] == "abstain"
    assert frozen["algorithm_sha256"] == "a" * 64
    assert inspect_plugin(
        plugin, artifact_kind="loader", required_function="transform_training_rows"
    )["sha256"] == cache["plugin_sha256"]


@pytest.mark.skipif(not reference_root().exists(), reason="pinned DataMaster clone absent")
def test_tree_failure_is_single_pass_and_creates_no_plugin(tmp_path: Path):
    calls = 0

    def get(_url: str, **_kwargs: Any) -> Response:
        return Response(
            {"profile_id": "tree-profile", "pilot_budget": {"config_sha256": "f" * 64}}
        )

    def post(_url: str, **_kwargs: Any) -> Response:
        nonlocal calls
        calls += 1
        return completion({"invalid": True})

    plugin = tmp_path / "never.py"
    cache_path = tmp_path / "tree.cache.json"
    with pytest.raises(TreeBridgeError, match="failed at"):
        collect_tree_proposals(
            reference_dir=reference_root(),
            spec_path=Path(__file__).parents[1] / "configs/grid_spec_spooky.yaml",
            algorithm_sha256="a" * 64,
            profile_id="tree-profile",
            cache_path=cache_path,
            plugin_path=plugin,
            manifest_path=tmp_path / "never.json",
            environ={
                "DATA_AGENT_BASE_URL": "http://127.0.0.1:18081/v1",
                "DATA_AGENT_API_KEY": "local",
                "DATA_AGENT_BUDGET_PROFILE_ID": "tree-profile",
            },
            post=post,
            get=get,
        )
    assert calls == 1
    assert json.loads(cache_path.read_text())["state"] == "failed"
    assert not plugin.exists()
