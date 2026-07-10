#!/usr/bin/env python3
"""Collect frozen, cached Sarvam priors for the score-matrix replay.

The protocol intentionally makes the five baseline (D0) priors deterministic and
uses the API only for the 30 nonbaseline cells.  HTTP attempts, including retries,
are reserved durably before each request so a kill/restart cannot exceed the
global budget of 35.

Production traffic is accepted only through the localhost pilot-budget
forwarder. The collector receives a local dummy key, never ``SARVAM_API_KEY``.
The upstream credential is never accepted as a command-line argument and is
never included in the cache or progress output.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

import requests
import yaml


UPSTREAM_ENDPOINT = "https://api.sarvam.ai/v1/chat/completions"
MODEL = "sarvam-105b"
BUDGET_PROFILE_ID = "sarvam-spooky-priors-v1"
CACHE_SCHEMA_VERSION = 1
EXPECTED_TOTAL_CELLS = 35
EXPECTED_NONBASELINE_PRIORS = 30
MAX_HTTP_ATTEMPTS = 35
MAX_ATTEMPTS_PER_PRIOR = 2
MAX_FAILURE_RATE = 0.10
REQUEST_TIMEOUT_S = 60
RETRY_BACKOFF_S = 2.0
PRICING_CHECKED_AT = "2026-07-10"
PRICING_INR_PER_MILLION = {
    "uncached_input": 4.0,
    "cached_input": 2.5,
    "output": 16.0,
}

SYSTEM_PROMPT = """You provide preregistered priors for an offline supervised-machine-learning acquisition study. You receive only task and configuration metadata, never measured outcomes. Estimate (1) the percentage metric improvement of the candidate data state relative to the named baseline data state for the same algorithm, where positive means better in the stated metric direction, and (2) the full fitting-and-evaluation cost in seconds. Be conservative. Return only the schema-constrained JSON object."""

USER_PROMPT_TEMPLATE = """Task metadata (no measured outcomes):
task_identifier: {task}
metric: {metric}
metric_direction: {metric_direction}
cross_validation_folds: {n_folds}

Algorithm state:
name: {row_name}
config_json: {row_config}

Baseline data state:
name: {baseline_name}
config_json: {baseline_config}

Candidate data state:
name: {column_name}
config_json: {column_config}

Predict the candidate data state's effect relative to the baseline for this same algorithm. expected_gain_pct is the percentage metric improvement (positive is beneficial); expected_cost_s is total seconds for the candidate cell."""

PRIOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expected_gain_pct": {
            "type": "number",
            "minimum": -100.0,
            "maximum": 100.0,
        },
        "expected_cost_s": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1_000_000_000.0,
        },
        "rationale": {
            "type": "string",
            "minLength": 1,
            "maxLength": 500,
        },
    },
    "required": ["expected_gain_pct", "expected_cost_s", "rationale"],
    "additionalProperties": False,
}

RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "score_matrix_prior",
        "description": "A prior over metric gain and evaluation cost for one data state.",
        "strict": True,
        "schema": PRIOR_SCHEMA,
    },
}


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _scientific_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Exclude only operational authority that does not alter a treatment."""

    frozen = copy.deepcopy(dict(spec))
    frozen.pop("external_data_confirmed_legal", None)
    return frozen


PROMPT_TEMPLATE_SHA256 = _sha256_json(
    {
        "model": MODEL,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_template": USER_PROMPT_TEMPLATE,
        "response_format": RESPONSE_FORMAT,
        "template_version": 1,
    }
)


class PriorCollectionError(RuntimeError):
    """Base class for safe, secret-free collection failures."""


class CacheCompatibilityError(PriorCollectionError):
    """The existing cache does not belong to this frozen experiment."""


class AttemptBudgetExceeded(PriorCollectionError):
    """The global HTTP-attempt ceiling was reached."""


class TooManyPriorFailures(PriorCollectionError):
    """More than ten percent of intended priors failed."""


class SarvamAuthenticationError(PriorCollectionError):
    """Authentication is ambiguous and requires human intervention."""


class SarvamBillingError(PriorCollectionError):
    """A billing/payment response requires human intervention."""


_SECRET_PATTERNS = (
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+\-/=]+"),
    re.compile(r"\bsk_[A-Za-z0-9_-]{8,}\b"),
)


def _sanitize_text(value: Any, secret: str | None = None, limit: int = 4_000) -> str:
    text = str(value)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return text[:limit]


def _sanitize_value(value: Any, secret: str | None = None, depth: int = 0) -> Any:
    """Make untrusted response fragments JSON-safe, bounded, and secret-free."""
    if depth > 6:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return _sanitize_text(value, secret)
    if isinstance(value, Mapping):
        clean: dict[str, Any] = {}
        for key, item in list(value.items())[:100]:
            clean[_sanitize_text(key, secret, limit=200)] = _sanitize_value(
                item, secret, depth + 1
            )
        return clean
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, secret, depth + 1) for item in value[:100]]
    return _sanitize_text(type(value).__name__, secret)


def _contains_secret_material(value: Any, secret: str | None = None) -> bool:
    serialized = _canonical_json(value)
    if secret and secret in serialized:
        return True
    return any(pattern.search(serialized) for pattern in _SECRET_PATTERNS)


def _atomic_write_json(path: Path, value: Any, secret: str | None = None) -> None:
    """Atomically replace *path* with a complete, fsynced JSON document."""
    if _contains_secret_material(value, secret):
        raise PriorCollectionError(
            "Potential secret material detected; refusing to persist the cache."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        os.chmod(temporary, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                value,
                handle,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                indent=2,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


@contextlib.contextmanager
def _exclusive_cache_lock(path: Path):
    """Serialize collectors so concurrent invocations share one attempt budget."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f"{path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        os.chmod(lock_path, 0o600)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _load_spec(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    if not isinstance(spec, dict):
        raise PriorCollectionError("Grid spec must be a YAML mapping.")
    rows = spec.get("rows")
    columns = spec.get("columns")
    if not isinstance(rows, dict) or not rows:
        raise PriorCollectionError("Grid spec must define nonempty rows.")
    if not isinstance(columns, dict) or not columns:
        raise PriorCollectionError("Grid spec must define nonempty columns.")
    baselines = [name for name, cfg in columns.items() if cfg.get("op") == "none"]
    if len(baselines) != 1:
        raise PriorCollectionError("Grid spec must contain exactly one baseline op=none column.")
    total_cells = len(rows) * len(columns)
    intended = len(rows) * (len(columns) - 1)
    if total_cells != EXPECTED_TOTAL_CELLS or intended != EXPECTED_NONBASELINE_PRIORS:
        raise PriorCollectionError(
            "Frozen Sarvam protocol requires 35 cells and exactly 30 nonbaseline priors."
        )
    task = spec.get("task")
    if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", task):
        raise PriorCollectionError("Grid task identifier is missing or unsafe.")
    return spec


def _metric_direction(spec: Mapping[str, Any]) -> str:
    explicit = spec.get("metric_direction")
    if explicit in {"lower_is_better", "higher_is_better"}:
        return str(explicit)
    metric = str(spec.get("metric", "unspecified")).lower()
    if any(token in metric for token in ("loss", "error", "rmse", "mae")):
        return "lower_is_better"
    return "higher_is_better"


def _build_messages(
    spec: Mapping[str, Any], row_name: str, column_name: str, baseline_name: str
) -> list[dict[str, str]]:
    user_prompt = USER_PROMPT_TEMPLATE.format(
        task=spec["task"],
        metric=spec.get("metric", "unspecified"),
        metric_direction=_metric_direction(spec),
        n_folds=spec.get("n_folds", "unspecified"),
        row_name=row_name,
        row_config=_canonical_json(spec["rows"][row_name]),
        baseline_name=baseline_name,
        baseline_config=_canonical_json(spec["columns"][baseline_name]),
        column_name=column_name,
        column_config=_canonical_json(spec["columns"][column_name]),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _request_body(messages: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "reasoning_effort": None,
        "max_tokens": 300,
        "n": 1,
        "stream": False,
        "response_format": copy.deepcopy(RESPONSE_FORMAT),
    }


def _neutral_prior() -> dict[str, Any]:
    return {
        "expected_gain_pct": 0.0,
        "expected_cost_s": 0.0,
        "rationale": "Sarvam prior unavailable; neutral fallback.",
    }


def _validate_prior(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(PRIOR_SCHEMA["properties"]):
        raise ValueError("prior must contain exactly the three schema fields")
    gain = value["expected_gain_pct"]
    cost = value["expected_cost_s"]
    rationale = value["rationale"]
    if isinstance(gain, bool) or not isinstance(gain, (int, float)):
        raise ValueError("expected_gain_pct must be numeric")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        raise ValueError("expected_cost_s must be numeric")
    gain = float(gain)
    cost = float(cost)
    if not math.isfinite(gain) or not -100.0 <= gain <= 100.0:
        raise ValueError("expected_gain_pct is outside the schema range")
    if not math.isfinite(cost) or not 0.0 <= cost <= 1_000_000_000.0:
        raise ValueError("expected_cost_s is outside the schema range")
    if not isinstance(rationale, str):
        raise ValueError("rationale must be a string")
    rationale = rationale.strip()
    if not 1 <= len(rationale) <= 500:
        raise ValueError("rationale is outside the schema length range")
    return {
        "expected_gain_pct": gain,
        "expected_cost_s": cost,
        "rationale": rationale,
    }


def _safe_error_response(response: Any, secret: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        error = payload["error"]
        return {
            "error": {
                key: _sanitize_text(error[key], secret, limit=1_000)
                for key in ("code", "message", "request_id")
                if key in error
            }
        }
    text = getattr(response, "text", "")
    return {"error": {"message": _sanitize_text(text, secret, limit=1_000)}}


def _safe_usage(payload: Any, secret: str) -> dict[str, Any] | None:
    if not isinstance(payload, dict) or not isinstance(payload.get("usage"), dict):
        return None
    return _sanitize_value(payload["usage"], secret)


def _budget_transport(
    environ: Mapping[str, str], expected_profile_id: str
) -> tuple[str, str]:
    base_url = environ.get("LLM_BASE_URL", "").rstrip("/")
    local_key = environ.get("LLM_API_KEY", "")
    active_profile = environ.get("LLM_BUDGET_PROFILE_ID", "")
    if not base_url or not local_key or active_profile != expected_profile_id:
        raise SarvamAuthenticationError(
            "matching localhost budget-forwarder environment is required for priors"
        )
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise SarvamAuthenticationError(
            "prior collector may call only the localhost budget forwarder"
        )
    suffix = (
        "/chat/completions"
        if parsed.path.rstrip("/").endswith("/v1")
        else "/v1/chat/completions"
    )
    return base_url + suffix, local_key


def _budget_health(
    endpoint: str,
    expected_profile_id: str,
    get: Callable[..., Any],
) -> str | None:
    parsed = urlparse(endpoint)
    health_url = f"{parsed.scheme}://{parsed.netloc}/health"
    try:
        response = get(health_url, timeout=2)
        status = int(getattr(response, "status_code", 0))
        payload = response.json()
    except (requests.RequestException, TypeError, ValueError) as exc:
        raise SarvamAuthenticationError(
            "localhost budget-forwarder health check failed"
        ) from exc
    if (
        status != 200
        or not isinstance(payload, dict)
        or payload.get("profile_id") != expected_profile_id
    ):
        raise SarvamAuthenticationError(
            "localhost budget-forwarder profile does not match priors"
        )
    pilot = payload.get("pilot_budget")
    if pilot is None:
        return None
    config_sha = pilot.get("config_sha256") if isinstance(pilot, dict) else None
    if (
        not isinstance(config_sha, str)
        or len(config_sha) != 64
        or any(character not in "0123456789abcdef" for character in config_sha)
    ):
        raise SarvamAuthenticationError(
            "localhost pilot-budget health metadata is invalid"
        )
    return config_sha


def _perform_attempt(
    body: dict[str, Any],
    endpoint: str,
    local_key: str,
    post: Callable[..., Any],
    clock: Callable[[], float],
) -> dict[str, Any]:
    """Perform one request and return only whitelisted, sanitized diagnostics."""
    started = clock()
    try:
        response = post(
            endpoint,
            headers={
                "Authorization": f"Bearer {local_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=REQUEST_TIMEOUT_S,
        )
    except requests.RequestException as exc:
        return {
            "status": {
                "state": "network_error",
                "http_status": None,
                "exception_type": _sanitize_text(type(exc).__name__, local_key, 200),
                "retryable": True,
            },
            "latency_s": max(0.0, float(clock() - started)),
            "usage": None,
            "response": None,
        }

    latency = max(0.0, float(clock() - started))
    status_code = int(getattr(response, "status_code", 0))
    if status_code != 200:
        if status_code in {401, 403}:
            state, retryable = "authentication_error", False
        elif status_code == 402:
            state, retryable = "billing_error", False
        else:
            state = "http_error"
            retryable = status_code in {408, 409, 425, 429} or status_code >= 500
        return {
            "status": {
                "state": state,
                "http_status": status_code,
                "retryable": retryable,
            },
            "latency_s": latency,
            "usage": None,
            "response": _safe_error_response(response, local_key),
        }

    try:
        payload = response.json()
    except (TypeError, ValueError):
        return {
            "status": {
                "state": "invalid_response",
                "http_status": 200,
                "reason": "response_body_not_json",
                "retryable": True,
            },
            "latency_s": latency,
            "usage": None,
            "response": {
                "content": _sanitize_text(getattr(response, "text", ""), local_key)
            },
        }

    usage = _safe_usage(payload, local_key)
    try:
        choice = payload["choices"][0]
        message_content = choice["message"]["content"]
        if not isinstance(message_content, str):
            raise (TypeError("message content is not text"))
        parsed = _validate_prior(json.loads(message_content))
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        content = ""
        with contextlib.suppress(KeyError, IndexError, TypeError):
            content = payload["choices"][0]["message"]["content"]
        return {
            "status": {
                "state": "invalid_response",
                "http_status": 200,
                "reason": _sanitize_text(type(exc).__name__, local_key, 200),
                "retryable": True,
            },
            "latency_s": latency,
            "usage": usage,
            "response": {
                "model": _sanitize_text(payload.get("model", ""), local_key, 200),
                "content": _sanitize_text(content, local_key),
            },
        }

    parsed = _sanitize_value(parsed, local_key)
    response_summary = {
        "model": _sanitize_text(payload.get("model", ""), local_key, 200),
        "finish_reason": _sanitize_text(choice.get("finish_reason", ""), local_key, 200),
        "content": _sanitize_text(message_content, local_key),
    }
    return {
        "status": {"state": "ok", "http_status": 200, "retryable": False},
        "latency_s": latency,
        "usage": usage,
        "response": response_summary,
        "parsed": parsed,
    }


def _aggregate_usage(history: list[dict[str, Any]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for attempt in history:
        usage = attempt.get("usage")
        if not isinstance(usage, dict):
            continue
        for key, value in usage.items():
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                totals[key] = totals.get(key, 0) + value
    return totals


def _finalize_entry(entry: dict[str, Any], parsed: dict[str, Any], state: str) -> None:
    history = entry["attempt_history"]
    entry.update(parsed)
    entry["parsed"] = parsed
    entry["response"] = history[-1].get("response") if history else None
    entry["status"] = {
        "state": state,
        "http_status": history[-1].get("status", {}).get("http_status") if history else None,
        "attempts": len(history),
    }
    entry["latency_s"] = sum(float(item.get("latency_s") or 0.0) for item in history)
    entry["usage"] = _aggregate_usage(history)


def _baseline_entry(request_prompt_sha256: str) -> dict[str, Any]:
    parsed = {
        "expected_gain_pct": 0.0,
        "expected_cost_s": 0.0,
        "rationale": "Deterministic baseline; no Sarvam request.",
    }
    return {
        **parsed,
        "parsed": parsed,
        "response": None,
        "status": {
            "state": "deterministic_baseline",
            "http_status": None,
            "attempts": 0,
        },
        "latency_s": 0.0,
        "usage": {},
        "attempt_history": [],
        "request_prompt_sha256": request_prompt_sha256,
    }


def _edge_keys(
    spec: Mapping[str, Any], baseline_name: str
) -> tuple[list[str], list[str]]:
    baseline = [f"{row}__{baseline_name}" for row in spec["rows"]]
    nonbaseline = [
        f"{row}__{column}"
        for row in spec["rows"]
        for column in spec["columns"]
        if column != baseline_name
    ]
    return baseline, nonbaseline


def _new_cache(
    spec: Mapping[str, Any],
    baseline_name: str,
    spec_sha256: str,
    endpoint: str,
    budget_profile_id: str,
    pilot_budget_config_sha256: str | None,
) -> dict[str, Any]:
    return {
        "_meta": {
            "schema_version": CACHE_SCHEMA_VERSION,
            "endpoint": endpoint,
            "upstream_endpoint": UPSTREAM_ENDPOINT,
            "budget_profile_id": budget_profile_id,
            "pilot_budget_config_sha256": pilot_budget_config_sha256,
            "model": MODEL,
            "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
            "spec_sha256": spec_sha256,
            "task": spec["task"],
            "baseline_column": baseline_name,
            "intended_nonbaseline_priors": EXPECTED_NONBASELINE_PRIORS,
            "max_http_attempts": MAX_HTTP_ATTEMPTS,
            "pricing_checked_at": PRICING_CHECKED_AT,
            "pricing_inr_per_million_tokens": PRICING_INR_PER_MILLION,
            "http_attempts": 0,
            "successful_nonbaseline": 0,
            "failed_nonbaseline": 0,
            "completed_nonbaseline": 0,
        }
    }


def _load_cache(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        cache = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheCompatibilityError("Existing Sarvam cache is unreadable.") from exc
    if not isinstance(cache, dict):
        raise CacheCompatibilityError("Existing Sarvam cache is not a JSON object.")
    if _contains_secret_material(cache):
        raise CacheCompatibilityError(
            "Potential secret material exists in the Sarvam cache; refusing to continue."
        )
    return cache


def _entry_state(entry: Any) -> str | None:
    if not isinstance(entry, dict) or not isinstance(entry.get("status"), dict):
        return None
    state = entry["status"].get("state")
    return state if isinstance(state, str) else None


def _refresh_counts(cache: dict[str, Any], nonbaseline_keys: list[str]) -> None:
    states = [_entry_state(cache.get(key)) for key in nonbaseline_keys]
    successful = states.count("ok")
    failed = states.count("failed")
    cache["_meta"]["successful_nonbaseline"] = successful
    cache["_meta"]["failed_nonbaseline"] = failed
    cache["_meta"]["completed_nonbaseline"] = successful + failed


def _validate_cache(
    cache: dict[str, Any],
    spec: Mapping[str, Any],
    baseline_name: str,
    spec_sha256: str,
    baseline_keys: list[str],
    nonbaseline_keys: list[str],
    endpoint: str,
    budget_profile_id: str,
    pilot_budget_config_sha256: str | None,
) -> None:
    meta = cache.get("_meta")
    expected_meta = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "endpoint": endpoint,
        "upstream_endpoint": UPSTREAM_ENDPOINT,
        "budget_profile_id": budget_profile_id,
        "pilot_budget_config_sha256": pilot_budget_config_sha256,
        "model": MODEL,
        "prompt_template_sha256": PROMPT_TEMPLATE_SHA256,
        "spec_sha256": spec_sha256,
        "task": spec["task"],
        "baseline_column": baseline_name,
        "intended_nonbaseline_priors": EXPECTED_NONBASELINE_PRIORS,
        "max_http_attempts": MAX_HTTP_ATTEMPTS,
        "pricing_checked_at": PRICING_CHECKED_AT,
        "pricing_inr_per_million_tokens": PRICING_INR_PER_MILLION,
    }
    if not isinstance(meta, dict) or any(meta.get(k) != v for k, v in expected_meta.items()):
        raise CacheCompatibilityError(
            "Existing cache does not match the frozen model, prompt, or grid spec."
        )
    allowed = {"_meta", *baseline_keys, *nonbaseline_keys}
    if set(cache) - allowed:
        raise CacheCompatibilityError("Existing cache contains unexpected edge keys.")
    attempts_from_history = 0
    for key in nonbaseline_keys:
        entry = cache.get(key)
        if entry is None:
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("attempt_history"), list):
            raise CacheCompatibilityError("Existing cache contains an invalid edge entry.")
        attempts_from_history += len(entry["attempt_history"])
        state = _entry_state(entry)
        if state in {"ok", "failed"}:
            try:
                parsed = _validate_prior(entry.get("parsed"))
            except ValueError as exc:
                raise CacheCompatibilityError(
                    "Existing cache contains an invalid finalized prior."
                ) from exc
            if any(entry.get(field) != parsed[field] for field in parsed):
                raise CacheCompatibilityError(
                    "Existing cache prior fields disagree with parsed data."
                )
        elif state not in {"pending", "authentication_error", "billing_error"}:
            raise CacheCompatibilityError("Existing cache contains an unknown edge state.")
    attempts = meta.get("http_attempts")
    if (
        isinstance(attempts, bool)
        or not isinstance(attempts, int)
        or attempts != attempts_from_history
        or not 0 <= attempts <= MAX_HTTP_ATTEMPTS
    ):
        raise CacheCompatibilityError("Existing cache has an invalid HTTP-attempt ledger.")
    _refresh_counts(cache, nonbaseline_keys)


def _failure_limit_exceeded(cache: Mapping[str, Any]) -> bool:
    failed = int(cache["_meta"]["failed_nonbaseline"])
    intended = int(cache["_meta"]["intended_nonbaseline_priors"])
    return failed / intended > MAX_FAILURE_RATE


def _reserve_attempt(
    cache: dict[str, Any], key: str, request_prompt_sha256: str, path: Path, secret: str
) -> dict[str, Any]:
    meta = cache["_meta"]
    if meta["http_attempts"] >= MAX_HTTP_ATTEMPTS:
        raise AttemptBudgetExceeded(
            f"Global Sarvam HTTP-attempt budget exhausted ({MAX_HTTP_ATTEMPTS}/{MAX_HTTP_ATTEMPTS})."
        )
    entry = cache.setdefault(
        key,
        {
            "status": {"state": "pending", "http_status": None},
            "attempt_history": [],
            "request_prompt_sha256": request_prompt_sha256,
        },
    )
    if entry.get("request_prompt_sha256") != request_prompt_sha256:
        raise CacheCompatibilityError("Cached edge prompt hash does not match the frozen request.")
    meta["http_attempts"] += 1
    entry["status"] = {"state": "pending", "http_status": None}
    entry["attempt_history"].append(
        {
            "global_attempt": meta["http_attempts"],
            "status": {"state": "reserved", "http_status": None},
            "latency_s": None,
            "usage": None,
            "response": None,
        }
    )
    _atomic_write_json(path, cache, secret)
    return entry


def collect_priors(
    spec_path: str | Path,
    cache_path: str | Path | None = None,
    *,
    post: Callable[..., Any] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    environ: Mapping[str, str] | None = None,
    progress: Callable[[str], None] | None = None,
    profile_id: str = BUDGET_PROFILE_ID,
    get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Collect or resume the frozen set of priors and return the cache object.

    ``post``, ``sleep``, ``clock`` and ``environ`` are dependency-injection seams
    for tests.  Production callers should leave them at their defaults.
    """
    spec_path = Path(spec_path)
    spec = _load_spec(spec_path)
    spec_sha256 = _sha256_json(_scientific_spec(spec))
    baseline_name = next(
        name for name, cfg in spec["columns"].items() if cfg.get("op") == "none"
    )
    baseline_keys, nonbaseline_keys = _edge_keys(spec, baseline_name)
    path = Path(cache_path) if cache_path is not None else Path("out") / f"{spec['task']}_priors.json"
    post = post or requests.post
    get = get or requests.get
    environ = os.environ if environ is None else environ
    transport_present = any(
        environ.get(name)
        for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_BUDGET_PROFILE_ID")
    )
    if transport_present:
        endpoint, local_key = _budget_transport(environ, profile_id)
        pilot_budget_config_sha256 = _budget_health(endpoint, profile_id, get)
    elif path.exists():
        endpoint, local_key = "", ""
        pilot_budget_config_sha256 = None
    else:
        raise SarvamAuthenticationError(
            "localhost budget-forwarder environment is required for a new prior cache"
        )

    with _exclusive_cache_lock(path):
        if path.exists():
            cache = _load_cache(path)
            if not endpoint:
                meta = cache.get("_meta")
                if (
                    not isinstance(meta, dict)
                    or meta.get("budget_profile_id") != profile_id
                    or not isinstance(meta.get("endpoint"), str)
                ):
                    raise CacheCompatibilityError(
                        "completed cache lacks the frozen budget transport identity"
                    )
                endpoint = meta["endpoint"]
                pilot_budget_config_sha256 = meta.get(
                    "pilot_budget_config_sha256"
                )
                parsed_endpoint = urlparse(endpoint)
                if parsed_endpoint.hostname not in {
                    "127.0.0.1",
                    "localhost",
                    "::1",
                }:
                    raise CacheCompatibilityError(
                        "cached prior transport is not a localhost budget endpoint"
                    )
            _validate_cache(
                cache,
                spec,
                baseline_name,
                spec_sha256,
                baseline_keys,
                nonbaseline_keys,
                endpoint,
                profile_id,
                pilot_budget_config_sha256,
            )
        else:
            cache = _new_cache(
                spec,
                baseline_name,
                spec_sha256,
                endpoint,
                profile_id,
                pilot_budget_config_sha256,
            )

        changed = False
        for row_name in spec["rows"]:
            key = f"{row_name}__{baseline_name}"
            messages = _build_messages(spec, row_name, baseline_name, baseline_name)
            request_hash = _sha256_json(_request_body(messages))
            expected = _baseline_entry(request_hash)
            if key not in cache:
                cache[key] = expected
                changed = True
            elif cache[key] != expected:
                raise CacheCompatibilityError(
                    "Cached deterministic baseline does not match the frozen protocol."
                )
        if changed or not path.exists():
            _atomic_write_json(path, cache)

        _refresh_counts(cache, nonbaseline_keys)
        if _failure_limit_exceeded(cache):
            failed = cache["_meta"]["failed_nonbaseline"]
            raise TooManyPriorFailures(
                f"Sarvam prior failures exceed 10% ({failed}/{EXPECTED_NONBASELINE_PRIORS}); stop for review."
            )

        for row_name in spec["rows"]:
            for column_name in spec["columns"]:
                if column_name == baseline_name:
                    continue
                key = f"{row_name}__{column_name}"
                messages = _build_messages(spec, row_name, column_name, baseline_name)
                body = _request_body(messages)
                request_hash = _sha256_json(body)
                entry = cache.get(key)
                state = _entry_state(entry)
                if state in {"ok", "failed"}:
                    continue
                if state == "billing_error":
                    raise SarvamBillingError(
                        "Sarvam returned a payment/billing response; stop for account review."
                    )

                history = entry.get("attempt_history", []) if isinstance(entry, dict) else []
                if len(history) >= MAX_ATTEMPTS_PER_PRIOR and state != "authentication_error":
                    _finalize_entry(entry, _neutral_prior(), "failed")
                    _refresh_counts(cache, nonbaseline_keys)
                    _atomic_write_json(path, cache)
                    if _failure_limit_exceeded(cache):
                        failed = cache["_meta"]["failed_nonbaseline"]
                        raise TooManyPriorFailures(
                            f"Sarvam prior failures exceed 10% ({failed}/{EXPECTED_NONBASELINE_PRIORS}); stop for review."
                        )
                    continue

                if not local_key:
                    raise SarvamAuthenticationError(
                        "localhost budget-forwarder environment is required to continue priors"
                    )

                # Authentication failures stop the current invocation.  A later run with a
                # corrected key may consume one more globally reserved attempt for this edge.
                attempts_this_invocation = 0
                while True:
                    if cache["_meta"]["http_attempts"] >= MAX_HTTP_ATTEMPTS:
                        raise AttemptBudgetExceeded(
                            f"Global Sarvam HTTP-attempt budget exhausted ({MAX_HTTP_ATTEMPTS}/{MAX_HTTP_ATTEMPTS})."
                        )
                    entry = _reserve_attempt(cache, key, request_hash, path, local_key)
                    attempts_this_invocation += 1
                    outcome = _perform_attempt(
                        body,
                        endpoint,
                        local_key,
                        post,
                        clock,
                    )
                    entry["attempt_history"][-1] = {
                        "global_attempt": entry["attempt_history"][-1]["global_attempt"],
                        **outcome,
                    }
                    outcome_state = outcome["status"]["state"]

                    if outcome_state == "ok":
                        _finalize_entry(entry, outcome["parsed"], "ok")
                        _refresh_counts(cache, nonbaseline_keys)
                        _atomic_write_json(path, cache, local_key)
                        if progress:
                            progress(f"{key}: cached")
                        break

                    if outcome_state == "authentication_error":
                        entry["status"] = {
                            "state": "authentication_error",
                            "http_status": outcome["status"]["http_status"],
                        }
                        _atomic_write_json(path, cache, local_key)
                        raise SarvamAuthenticationError(
                            "Sarvam authentication failed; stop and verify the rotated key."
                        )
                    if outcome_state == "billing_error":
                        entry["status"] = {
                            "state": "billing_error",
                            "http_status": outcome["status"]["http_status"],
                        }
                        _atomic_write_json(path, cache, local_key)
                        raise SarvamBillingError(
                            "Sarvam returned a payment/billing response; stop for account review."
                        )

                    retryable = bool(outcome["status"].get("retryable"))
                    can_retry_edge = len(entry["attempt_history"]) < MAX_ATTEMPTS_PER_PRIOR
                    can_retry_global = cache["_meta"]["http_attempts"] < MAX_HTTP_ATTEMPTS
                    if retryable and can_retry_edge and can_retry_global:
                        entry["status"] = {
                            "state": "pending",
                            "http_status": outcome["status"].get("http_status"),
                        }
                        _atomic_write_json(path, cache, local_key)
                        sleep(RETRY_BACKOFF_S * attempts_this_invocation)
                        continue

                    _finalize_entry(entry, _neutral_prior(), "failed")
                    _refresh_counts(cache, nonbaseline_keys)
                    _atomic_write_json(path, cache, local_key)
                    if progress:
                        progress(f"{key}: neutral fallback")
                    if _failure_limit_exceeded(cache):
                        failed = cache["_meta"]["failed_nonbaseline"]
                        raise TooManyPriorFailures(
                            f"Sarvam prior failures exceed 10% ({failed}/{EXPECTED_NONBASELINE_PRIORS}); stop for review."
                        )
                    break

        _refresh_counts(cache, nonbaseline_keys)
        if cache["_meta"]["completed_nonbaseline"] != EXPECTED_NONBASELINE_PRIORS:
            raise AttemptBudgetExceeded(
                "Sarvam attempt budget ended before all intended priors were finalized."
            )
        _atomic_write_json(path, cache)
        return cache


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", help="Frozen grid specification YAML")
    parser.add_argument("--out", help="Cache path (default: out/<task>_priors.json)")
    parser.add_argument("--profile-id", default=BUDGET_PROFILE_ID)
    parser.add_argument(
        "--print-prompt-hash",
        action="store_true",
        help="Print the frozen prompt-template SHA-256 (safe; makes no request)",
    )
    args = parser.parse_args(argv)
    if args.print_prompt_hash:
        print(PROMPT_TEMPLATE_SHA256)
        if not args.spec:
            return 0
    if not args.spec:
        parser.error("--spec is required unless only --print-prompt-hash is used")

    cache = collect_priors(
        args.spec,
        args.out,
        progress=print,
        profile_id=args.profile_id,
    )
    meta = cache["_meta"]
    destination = args.out or f"out/{meta['task']}_priors.json"
    print(
        f"{meta['completed_nonbaseline']} nonbaseline priors finalized; "
        f"{meta['http_attempts']}/{MAX_HTTP_ATTEMPTS} HTTP attempts; cache: {destination}"
    )
    print(f"prompt_template_sha256: {PROMPT_TEMPLATE_SHA256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
