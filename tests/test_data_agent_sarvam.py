from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_agent_sarvam import (
    DataAgentError,
    collect_loader_plan,
    materialize_plugin,
    validate_plan,
)
from src.integration_contract import apply_loader_plugin, inspect_plugin, sha256_file


VALID_PLAN = {
    "operation": "oversample_minority",
    "min_chars": 10,
    "max_chars": 800,
    "strength": 0.75,
    "pairs_frac": 0.25,
    "expected_gain_pct": 1.2,
    "expected_cost_s": 4.0,
    "rationale": "Class balance may improve calibration without changing validation rows.",
    "primary_risk": "Duplicated minority examples can overfit.",
}


class FakeResponse:
    status_code = 200

    def __init__(self, content: str):
        self.content = content

    def json(self):
        return {
            "model": "sarvam-105b",
            "choices": [
                {
                    "message": {"content": self.content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }


def write_spec(tmp_path: Path) -> Path:
    path = tmp_path / "spec.yaml"
    path.write_text(
        """task: unit_task
metric: logloss
n_folds: 5
text_column: text
label_column: label
rows: {anchor: {kind: logreg_hash, params: {}}}
columns: {D0: {op: none}}
external_data_confirmed_legal: false
"""
    )
    return path


def paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return (
        tmp_path / "cache.json",
        tmp_path / "loader.py",
        tmp_path / "manifest.json",
    )


def test_one_budgeted_plan_is_cached_and_never_replayed(tmp_path: Path):
    cache, plugin, manifest = paths(tmp_path)
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse(json.dumps(VALID_PLAN))

    environment = {
        "DATA_AGENT_BASE_URL": "http://127.0.0.1:18081/v1",
        "DATA_AGENT_API_KEY": "local-budget-key",
    }
    result = collect_loader_plan(
        write_spec(tmp_path),
        "a" * 64,
        "unit-profile",
        cache,
        plugin,
        manifest,
        environ=environment,
        post=post,
    )
    assert result["state"] == "complete"
    assert result["selection"]["operation"] == "oversample_minority"
    assert len(calls) == 1
    assert calls[0][0] == "http://127.0.0.1:18081/v1/chat/completions"
    assert calls[0][1]["headers"]["Authorization"] == "Bearer local-budget-key"
    assert "local-budget-key" not in cache.read_text()
    assert "local-budget-key" not in manifest.read_text()
    inspect_plugin(
        plugin,
        artifact_kind="loader",
        required_function="transform_training_rows",
        expected_sha256=result["plugin_sha256"],
    )

    def forbidden_post(*_args, **_kwargs):
        raise AssertionError("completed cache must prevent a second HTTP call")

    resumed = collect_loader_plan(
        write_spec(tmp_path),
        "a" * 64,
        "unit-profile",
        cache,
        plugin,
        manifest,
        environ=environment,
        post=forbidden_post,
    )
    assert resumed == result


def test_invalid_response_is_fail_closed_and_not_retried(tmp_path: Path):
    cache, plugin, manifest = paths(tmp_path)
    environment = {
        "DATA_AGENT_BASE_URL": "http://localhost:18081/v1",
        "DATA_AGENT_API_KEY": "local-only",
    }
    with pytest.raises(DataAgentError, match="invalid structured plan"):
        collect_loader_plan(
            write_spec(tmp_path),
            "b" * 64,
            "invalid-profile",
            cache,
            plugin,
            manifest,
            environ=environment,
            post=lambda *_args, **_kwargs: FakeResponse("not JSON"),
        )
    assert json.loads(cache.read_text())["state"] == "invalid_response"

    with pytest.raises(DataAgentError, match="previous data-agent attempt"):
        collect_loader_plan(
            write_spec(tmp_path),
            "b" * 64,
            "invalid-profile",
            cache,
            plugin,
            manifest,
            environ=environment,
            post=lambda *_args, **_kwargs: pytest.fail("must not retry"),
        )


def test_data_agent_refuses_nonlocal_budget_endpoint_before_reservation(tmp_path: Path):
    cache, plugin, manifest = paths(tmp_path)
    with pytest.raises(DataAgentError, match="localhost budget forwarder"):
        collect_loader_plan(
            write_spec(tmp_path),
            "c" * 64,
            "external-profile",
            cache,
            plugin,
            manifest,
            environ={
                "DATA_AGENT_BASE_URL": "https://api.sarvam.ai/v1",
                "DATA_AGENT_API_KEY": "should-not-be-used",
            },
            post=lambda *_args, **_kwargs: pytest.fail("must not call"),
        )
    assert not cache.exists()


@pytest.mark.parametrize(
    "operation",
    ["clean_dedup", "length_filter", "oversample_minority", "within_label_concat"],
)
def test_every_trusted_catalog_template_passes_contract_and_executes(
    tmp_path: Path, operation: str
):
    plan = validate_plan({**VALID_PLAN, "operation": operation})
    plugin = tmp_path / f"{operation}.py"
    plugin.write_text(materialize_plugin(plan))
    inspect_plugin(
        plugin,
        artifact_kind="loader",
        required_function="transform_training_rows",
    )
    frame = pd.DataFrame(
        {
            "original_id": ["a0", "a1", "b0"],
            "text": ["alpha text one", "alpha text two", "beta text"],
            "label": ["A", "A", "B"],
            "source": ["original"] * 3,
            "parent_ids": ["a0", "a1", "b0"],
        }
    )
    output = apply_loader_plugin(
        frame,
        plugin,
        sha256_file(plugin),
        data_seed=9,
        max_output_multiplier=3.0,
    )
    assert not output.empty
    assert set(output["source"]) <= {"original", "synthetic"}
