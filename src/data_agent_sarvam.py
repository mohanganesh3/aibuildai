#!/usr/bin/env python3
"""Use one budgeted Sarvam call to freeze a trusted DataMaster-style loader edge."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

import requests
import yaml

try:
    from .integration_contract import inspect_plugin
    from .run_grid import atomic_write_json, atomic_write_text, file_lock, scientific_spec_hash
except ImportError:
    from integration_contract import inspect_plugin
    from run_grid import atomic_write_json, atomic_write_text, file_lock, scientific_spec_hash


MODEL = "sarvam-105b"
PROMPT_VERSION = 1
MAX_TOKENS = 500
SYSTEM_PROMPT = """You are the data-edge planner in a fixed-algorithm machine-learning study. Choose exactly one conservative, deterministic training-only transformation from the supplied catalog. You receive task/configuration metadata but no measured validation or test outcome. The algorithm, validation rows, test rows, external data, and labels of original rows are immutable. Return only the schema-constrained JSON object."""
USER_PROMPT_TEMPLATE = """Task identifier: {task}
Metric: {metric}
Cross-validation folds: {folds}
Candidate algorithm SHA-256: {algorithm_sha256}
Text field: {text_column}
Label field: {label_column}

Allowed training-only operations:
- clean_dedup: Unicode/whitespace normalization plus exact same-label deduplication.
- length_filter: retain a conservative character-length interval.
- oversample_minority: duplicate minority training rows toward the largest class.
- within_label_concat: concatenate a bounded fraction of same-label training pairs.

No data values, validation outcomes, test outcomes, or external sources are available. Select one edge and provide conservative parameters. Unused numeric parameters must still be valid values."""

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "operation": {
            "type": "string",
            "enum": [
                "clean_dedup",
                "length_filter",
                "oversample_minority",
                "within_label_concat",
            ],
        },
        "min_chars": {"type": "integer", "minimum": 1, "maximum": 200},
        "max_chars": {"type": "integer", "minimum": 201, "maximum": 2000},
        "strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "pairs_frac": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "expected_gain_pct": {"type": "number", "minimum": -100.0, "maximum": 100.0},
        "expected_cost_s": {"type": "number", "minimum": 0.0, "maximum": 1000000000.0},
        "rationale": {"type": "string", "minLength": 1, "maxLength": 500},
        "primary_risk": {"type": "string", "minLength": 1, "maxLength": 300},
    },
    "required": [
        "operation",
        "min_chars",
        "max_chars",
        "strength",
        "pairs_frac",
        "expected_gain_pct",
        "expected_cost_s",
        "rationale",
        "primary_risk",
    ],
    "additionalProperties": False,
}
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "datamaster_loader_edge",
        "description": "One frozen training-only data transformation.",
        "strict": True,
        "schema": PLAN_SCHEMA,
    },
}


class DataAgentError(RuntimeError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


PROMPT_TEMPLATE_SHA256 = sha256_json(
    {
        "model": MODEL,
        "prompt_version": PROMPT_VERSION,
        "system": SYSTEM_PROMPT,
        "user_template": USER_PROMPT_TEMPLATE,
        "response_format": RESPONSE_FORMAT,
    }
)


def load_spec(path: Path) -> dict[str, Any]:
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise DataAgentError("grid spec must be a mapping")
    required = {"task", "metric", "n_folds", "text_column", "label_column"}
    if required - set(spec):
        raise DataAgentError("grid spec lacks required task metadata")
    return spec


def request_body(spec: Mapping[str, Any], algorithm_sha256: str) -> dict[str, Any]:
    user = USER_PROMPT_TEMPLATE.format(
        task=spec["task"],
        metric=spec["metric"],
        folds=spec["n_folds"],
        algorithm_sha256=algorithm_sha256,
        text_column=spec["text_column"],
        label_column=spec["label_column"],
    )
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "reasoning_effort": None,
        "max_tokens": MAX_TOKENS,
        "n": 1,
        "stream": False,
        "response_format": copy.deepcopy(RESPONSE_FORMAT),
    }


def validate_plan(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(PLAN_SCHEMA["properties"]):
        raise DataAgentError("data-agent plan has the wrong fields")
    operation = value["operation"]
    if operation not in PLAN_SCHEMA["properties"]["operation"]["enum"]:
        raise DataAgentError("data-agent selected an unsupported operation")

    def integer(name: str, low: int, high: int) -> int:
        item = value[name]
        if isinstance(item, bool) or not isinstance(item, int) or not low <= item <= high:
            raise DataAgentError(f"invalid {name}")
        return item

    def number(name: str, low: float, high: float) -> float:
        item = value[name]
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise DataAgentError(f"invalid {name}")
        item = float(item)
        if not math.isfinite(item) or not low <= item <= high:
            raise DataAgentError(f"invalid {name}")
        return item

    min_chars = integer("min_chars", 1, 200)
    max_chars = integer("max_chars", 201, 2000)
    if min_chars >= max_chars:
        raise DataAgentError("min_chars must be smaller than max_chars")
    rationale = value["rationale"]
    risk = value["primary_risk"]
    if not isinstance(rationale, str) or not 1 <= len(rationale.strip()) <= 500:
        raise DataAgentError("invalid rationale")
    if not isinstance(risk, str) or not 1 <= len(risk.strip()) <= 300:
        raise DataAgentError("invalid primary_risk")
    return {
        "operation": operation,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "strength": number("strength", 0.0, 1.0),
        "pairs_frac": number("pairs_frac", 0.0, 1.0),
        "expected_gain_pct": number("expected_gain_pct", -100.0, 100.0),
        "expected_cost_s": number("expected_cost_s", 0.0, 1_000_000_000.0),
        "rationale": rationale.strip(),
        "primary_risk": risk.strip(),
    }


def materialize_plugin(plan: Mapping[str, Any]) -> str:
    operation = plan["operation"]
    if operation == "clean_dedup":
        return '''import re
import unicodedata

def transform_training_rows(rows, rng):
    output = []
    seen = {}
    for row in rows:
        item = dict(row)
        item["text"] = re.sub(r"\\s+", " ", unicodedata.normalize("NFKC", item["text"])).strip()
        key = item["text"].casefold()
        prior = seen.get(key)
        if prior is None:
            seen[key] = item["label"]
            output.append(item)
        elif prior != item["label"]:
            output.append(item)
    return output
'''
    if operation == "length_filter":
        return f'''def transform_training_rows(rows, rng):
    output = [dict(row) for row in rows if {int(plan["min_chars"])} <= len(row["text"]) <= {int(plan["max_chars"])}]
    return output if output else [dict(row) for row in rows]
'''
    if operation == "oversample_minority":
        return f'''def transform_training_rows(rows, rng):
    output = [dict(row) for row in rows]
    by_label = {{}}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    target = max(len(group) for group in by_label.values())
    serial = 0
    for label in sorted(by_label):
        group = by_label[label]
        needed = int(round((target - len(group)) * {float(plan["strength"]):.17g}))
        if needed <= 0:
            continue
        for selected in rng.choice(len(group), size=needed, replace=True):
            parent = group[int(selected)]
            item = dict(parent)
            item["original_id"] = "synthetic:oversample:" + label + ":" + str(serial) + ":" + parent["original_id"]
            item["source"] = "synthetic"
            item["parent_ids"] = parent["original_id"]
            output.append(item)
            serial += 1
    return output
'''
    if operation == "within_label_concat":
        return f'''def transform_training_rows(rows, rng):
    output = [dict(row) for row in rows]
    by_label = {{}}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    serial = 0
    for label in sorted(by_label):
        group = by_label[label]
        order = rng.permutation(len(group))
        pair_count = int(len(group) * {float(plan["pairs_frac"]):.17g} / 2)
        for offset in range(pair_count):
            left = group[int(order[2 * offset])]
            right = group[int(order[2 * offset + 1])]
            output.append({{
                "original_id": "synthetic:concat:" + label + ":" + str(serial),
                "text": left["text"] + " " + right["text"],
                "label": label,
                "source": "synthetic",
                "parent_ids": left["original_id"] + "|" + right["original_id"],
            }})
            serial += 1
    return output
'''
    raise DataAgentError("cannot materialize unsupported operation")


def _safe_usage(payload: Any) -> dict[str, int]:
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return {}
    output = {}
    for key in ["prompt_tokens", "completion_tokens", "total_tokens"]:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            output[key] = value
    return output


def _endpoint(base_url: str) -> str:
    parsed = urlparse(base_url.rstrip("/"))
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise DataAgentError("data agent may call only the localhost budget forwarder")
    suffix = "/chat/completions" if parsed.path.rstrip("/").endswith("/v1") else "/v1/chat/completions"
    return base_url.rstrip("/") + suffix


def _budget_health(
    base_url: str,
    profile_id: str,
    get: Callable[..., Any],
) -> str | None:
    parsed = urlparse(base_url.rstrip("/"))
    health_url = f"{parsed.scheme}://{parsed.netloc}/health"
    try:
        response = get(health_url, timeout=2)
        status = int(getattr(response, "status_code", 0))
        payload = response.json()
    except (requests.RequestException, TypeError, ValueError) as exc:
        raise DataAgentError("data-agent budget health check failed") from exc
    if (
        status != 200
        or not isinstance(payload, dict)
        or payload.get("profile_id") != profile_id
    ):
        raise DataAgentError("running data-agent budget profile does not match")
    pilot = payload.get("pilot_budget")
    if pilot is None:
        return None
    config_sha = pilot.get("config_sha256") if isinstance(pilot, dict) else None
    if (
        not isinstance(config_sha, str)
        or len(config_sha) != 64
        or any(character not in "0123456789abcdef" for character in config_sha)
    ):
        raise DataAgentError("data-agent pilot-budget health metadata is invalid")
    return config_sha


def collect_loader_plan(
    spec_path: Path,
    algorithm_sha256: str,
    profile_id: str,
    cache_path: Path,
    plugin_path: Path,
    manifest_path: Path,
    *,
    environ: Mapping[str, str] | None = None,
    post: Callable[..., Any] | None = None,
    get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if len(algorithm_sha256) != 64 or any(c not in "0123456789abcdef" for c in algorithm_sha256):
        raise DataAgentError("algorithm SHA-256 must be lowercase hexadecimal")
    spec = load_spec(spec_path)
    body = request_body(spec, algorithm_sha256)
    expected = {
        "schema_version": 1,
        "profile_id": profile_id,
        "model": MODEL,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "request_sha256": sha256_json(body),
        "scientific_spec_sha256": scientific_spec_hash(spec),
        "algorithm_sha256": algorithm_sha256,
    }
    environ = os.environ if environ is None else environ
    post = requests.post if post is None else post
    get = requests.get if get is None else get
    base_url = environ.get("DATA_AGENT_BASE_URL", "")
    local_key = environ.get("DATA_AGENT_API_KEY", "")
    active_profile = environ.get("DATA_AGENT_BUDGET_PROFILE_ID", "")
    if not base_url or not local_key or active_profile != profile_id:
        raise DataAgentError(
            "matching localhost data-agent budget profile environment is required"
        )
    endpoint = _endpoint(base_url)
    pilot_budget_config_sha256 = _budget_health(base_url, profile_id, get)
    expected["pilot_budget_config_sha256"] = pilot_budget_config_sha256
    with file_lock(cache_path.with_suffix(cache_path.suffix + ".lock")):
        if cache_path.exists():
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if any(cache.get(key) != value for key, value in expected.items()):
                raise DataAgentError("existing data-agent cache is incompatible")
            if cache.get("state") != "complete":
                raise DataAgentError(
                    "previous data-agent attempt was not complete; inspect its budget ledger before a new profile"
                )
            if not plugin_path.exists() or not manifest_path.exists():
                raise DataAgentError("completed data-agent cache is missing frozen artifacts")
            if cache.get("plugin_sha256") != inspect_plugin(
                plugin_path,
                artifact_kind="loader",
                required_function="transform_training_rows",
            )["sha256"]:
                raise DataAgentError("cached data-agent plugin hash mismatch")
            if cache.get("manifest_sha256") != hashlib.sha256(
                manifest_path.read_bytes()
            ).hexdigest():
                raise DataAgentError("cached data-agent manifest hash mismatch")
            return cache

        reservation = {**expected, "state": "reserved", "attempted": True}
        atomic_write_json(cache_path, reservation)
        try:
            response = post(
                endpoint,
                headers={"Authorization": f"Bearer {local_key}", "Content-Type": "application/json"},
                json=body,
                timeout=300,
            )
        except requests.RequestException as exc:
            atomic_write_json(cache_path, {**reservation, "state": "transport_error"})
            raise DataAgentError(f"data-agent gateway transport failed: {type(exc).__name__}") from exc
        status = int(getattr(response, "status_code", 0))
        if status != 200:
            atomic_write_json(
                cache_path,
                {**reservation, "state": "gateway_error", "http_status": status},
            )
            raise DataAgentError(f"data-agent gateway returned HTTP {status}")
        try:
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
            plan = validate_plan(json.loads(content))
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            atomic_write_json(
                cache_path,
                {
                    **reservation,
                    "state": "invalid_response",
                    "http_status": 200,
                    "usage": _safe_usage(locals().get("payload")),
                },
            )
            raise DataAgentError("data-agent returned an invalid structured plan") from exc

        plugin_source = materialize_plugin(plan)
        atomic_write_text(plugin_path, plugin_source)
        report = inspect_plugin(
            plugin_path,
            artifact_kind="loader",
            required_function="transform_training_rows",
        )
        manifest = {
            "schema_version": 1,
            "artifact_role": "datamaster_sarvam_loader",
            "admitted_to_runner": True,
            "profile_id": profile_id,
            "algorithm_sha256": algorithm_sha256,
            "selection": plan,
            "selection_sha256": sha256_json(plan),
            "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
            "request_sha256": expected["request_sha256"],
            "pilot_budget_config_sha256": pilot_budget_config_sha256,
            "usage": _safe_usage(payload),
            **report,
        }
        atomic_write_json(manifest_path, manifest)
        cache = {
            **expected,
            "state": "complete",
            "attempted": True,
            "http_status": 200,
            "selection": plan,
            "selection_sha256": manifest["selection_sha256"],
            "plugin_sha256": report["sha256"],
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "usage": manifest["usage"],
        }
        atomic_write_json(cache_path, cache)
        return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--algorithm-sha256", required=True)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--plugin-out", required=True, type=Path)
    parser.add_argument("--manifest-out", required=True, type=Path)
    parser.add_argument("--print-prompt-hash", action="store_true")
    args = parser.parse_args()
    if args.print_prompt_hash:
        print(PROMPT_TEMPLATE_SHA256)
    result = collect_loader_plan(
        args.spec,
        args.algorithm_sha256,
        args.profile_id,
        args.cache,
        args.plugin_out,
        args.manifest_out,
    )
    print(
        f"data-agent state={result['state']} operation={result['selection']['operation']} "
        f"plugin_sha256={result['plugin_sha256']}"
    )


if __name__ == "__main__":
    main()
