#!/usr/bin/env python3
"""Constrained, reproducible A-open planning and compilation.

This module is intentionally *not* a wrapper around the closed AIBuildAI product.
It implements a small, auditable manager/designer protocol whose only executable
outputs come from a frozen allowlisted compiler.  Model responses may select and
explain presets, but they can never provide Python source, imports, or filesystem
operations.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "jsmb-aopen-plan-v1"
MANIFEST_VERSION = "jsmb-algorithm-manifest-v1"
COMPILER_GRAMMAR_VERSION = "jsmb-aopen-allowlist-v1"
MODEL = "sarvam-105b"
PRODUCER_ID = "a-open"
PRODUCER_IDENTITY = "not_official_aibuildai"
AGENT_SEEDS = (0, 1, 2)
SARVAM_ENDPOINT = "https://api.sarvam.ai/v1/chat/completions"
SARVAM_INPUT_TOKEN_CEILING = 32_000
SARVAM_OUTPUT_TOKEN_CEILING = 4_000
SARVAM_MAX_ATTEMPTS = 3
SARVAM_TIMEOUT_SECONDS = 60
SARVAM_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
NANO_RUPEES_PER_RUPEE = 1_000_000_000
INPUT_NANO_RUPEES_PER_TOKEN = 4_000
CACHED_INPUT_NANO_RUPEES_PER_TOKEN = 2_500
OUTPUT_NANO_RUPEES_PER_TOKEN = 16_000
PRICING_CHECKED_ON = "2026-07-10"

MODALITY_FAMILIES = (
    "text_classification",
    "tabular",
    "image_feature_classification",
    "image_denoising",
    "token_normalization",
)
TARGET_KINDS = ("classification", "regression", "sequence")
METRIC_DIRECTIONS = ("maximize", "minimize")

_COMPATIBLE_TARGETS = {
    "text_classification": frozenset({"classification"}),
    "tabular": frozenset({"classification", "regression"}),
    "image_feature_classification": frozenset({"classification"}),
    "image_denoising": frozenset({"regression"}),
    "token_normalization": frozenset({"sequence"}),
}

_PRESETS = {
    "text_classification": (
        "word_tfidf_logreg",
        "char_tfidf_logreg",
        "word_char_tfidf_logreg",
        "word_tfidf_complement_nb",
        "hashing_sgd_logloss",
    ),
    "tabular": (
        "scaled_linear",
        "robust_linear",
        "hist_gradient_boosting",
        "random_forest",
        "extra_trees",
    ),
    "image_feature_classification": (
        "flat_logreg",
        "pooled_logreg",
        "flat_sgd_logloss",
        "random_forest_pixels",
        "extra_trees_pixels",
    ),
    "image_denoising": (
        "identity_denoiser",
        "median_filter",
        "gaussian_filter",
        "uniform_filter",
        "wiener_filter",
    ),
    "token_normalization": (
        "identity_tokens",
        "lowercase_tokens",
        "frequency_dictionary",
        "numeric_rules",
        "hybrid_dictionary_rules",
    ),
}

_TUNING_LADDERS: dict[str, tuple[dict[str, Any], ...]] = {
    "word_tfidf_logreg": (
        {"ngram_max": 1, "min_df": 1, "c": 1.0},
        {"ngram_max": 2, "min_df": 1, "c": 2.0},
        {"ngram_max": 2, "min_df": 2, "c": 0.5},
    ),
    "char_tfidf_logreg": (
        {"ngram_min": 3, "ngram_max": 5, "min_df": 1, "c": 1.0},
        {"ngram_min": 2, "ngram_max": 5, "min_df": 1, "c": 2.0},
        {"ngram_min": 3, "ngram_max": 6, "min_df": 2, "c": 0.5},
    ),
    "word_char_tfidf_logreg": (
        {"word_max": 1, "char_min": 3, "char_max": 5, "c": 1.0},
        {"word_max": 2, "char_min": 3, "char_max": 5, "c": 2.0},
        {"word_max": 2, "char_min": 2, "char_max": 6, "c": 0.5},
    ),
    "word_tfidf_complement_nb": (
        {"ngram_max": 1, "min_df": 1, "alpha": 1.0},
        {"ngram_max": 2, "min_df": 1, "alpha": 0.5},
        {"ngram_max": 2, "min_df": 2, "alpha": 0.1},
    ),
    "hashing_sgd_logloss": (
        {"ngram_max": 1, "n_features": 16384, "alpha": 0.0001},
        {"ngram_max": 2, "n_features": 32768, "alpha": 0.0001},
        {"ngram_max": 2, "n_features": 65536, "alpha": 0.00001},
    ),
    "scaled_linear": (
        {"regularization": 1.0},
        {"regularization": 0.25},
        {"regularization": 4.0},
    ),
    "robust_linear": (
        {"regularization": 1.0},
        {"regularization": 0.25},
        {"regularization": 4.0},
    ),
    "hist_gradient_boosting": (
        {"learning_rate": 0.08, "max_iter": 100, "l2": 0.0},
        {"learning_rate": 0.05, "max_iter": 180, "l2": 0.1},
        {"learning_rate": 0.12, "max_iter": 80, "l2": 1.0},
    ),
    "random_forest": (
        {"n_estimators": 100, "max_depth": 0, "min_samples_leaf": 1},
        {"n_estimators": 180, "max_depth": 12, "min_samples_leaf": 2},
        {"n_estimators": 240, "max_depth": 20, "min_samples_leaf": 1},
    ),
    "extra_trees": (
        {"n_estimators": 100, "max_depth": 0, "min_samples_leaf": 1},
        {"n_estimators": 180, "max_depth": 12, "min_samples_leaf": 2},
        {"n_estimators": 240, "max_depth": 20, "min_samples_leaf": 1},
    ),
    "flat_logreg": (
        {"c": 1.0},
        {"c": 0.25},
        {"c": 4.0},
    ),
    "pooled_logreg": (
        {"c": 1.0},
        {"c": 0.25},
        {"c": 4.0},
    ),
    "flat_sgd_logloss": (
        {"alpha": 0.0001},
        {"alpha": 0.001},
        {"alpha": 0.00001},
    ),
    "random_forest_pixels": (
        {"n_estimators": 100, "max_depth": 0},
        {"n_estimators": 180, "max_depth": 12},
        {"n_estimators": 240, "max_depth": 20},
    ),
    "extra_trees_pixels": (
        {"n_estimators": 100, "max_depth": 0},
        {"n_estimators": 180, "max_depth": 12},
        {"n_estimators": 240, "max_depth": 20},
    ),
    "identity_denoiser": ({"strength": 0.0},),
    "median_filter": (
        {"size": 3},
        {"size": 5},
        {"size": 7},
    ),
    "gaussian_filter": (
        {"sigma": 0.6},
        {"sigma": 1.0},
        {"sigma": 1.4},
    ),
    "uniform_filter": (
        {"size": 3},
        {"size": 5},
        {"size": 7},
    ),
    "wiener_filter": (
        {"size": 3},
        {"size": 5},
        {"size": 7},
    ),
    "identity_tokens": ({"min_count": 1},),
    "lowercase_tokens": ({"min_count": 1},),
    "frequency_dictionary": (
        {"min_count": 1},
        {"min_count": 2},
        {"min_count": 3},
    ),
    "numeric_rules": ({"min_count": 1},),
    "hybrid_dictionary_rules": (
        {"min_count": 1},
        {"min_count": 2},
        {"min_count": 3},
    ),
}

_SEED_FOCUS = (
    "prioritize a cheap linear anchor and lexical diversity",
    "prioritize robustness to sparse, noisy, or shifted inputs",
    "prioritize nonlinear alternatives while respecting the fixed budget",
)


class AOpenError(RuntimeError):
    """Base failure for the constrained A-open protocol."""


class PlanValidationError(AOpenError):
    """A structured manager or designer response violates the frozen schema."""


class CompilationError(AOpenError):
    """A plan cannot be compiled by the allowlisted grammar."""


class MockTransportError(AOpenError):
    """A mock request was not explicitly registered."""


class SarvamTransportError(AOpenError):
    """A production Sarvam request failed without exposing provider payloads."""


class SarvamAuthenticationError(SarvamTransportError):
    """The call-time key is absent or the provider rejected authentication."""


class SarvamBudgetError(SarvamTransportError):
    """A worst-case reservation cannot fit the caller-supplied caps."""


class SarvamProtocolError(SarvamTransportError):
    """A request or provider response violates the frozen transport contract."""


class SarvamUsageError(SarvamTransportError):
    """Provider usage is missing or invalid, so the full reservation is charged."""


def canonical_json(value: Any) -> str:
    """Return canonical finite JSON used for every content hash."""

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AOpenError(f"value is not canonical JSON: {exc}") from exc


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _exact_fields(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise PlanValidationError(f"{label} fields differ: missing={missing} extra={extra}")


def _plain_string(value: Any, name: str, *, maximum: int = 500) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= maximum:
        raise PlanValidationError(f"invalid {name}")
    cleaned = value.strip()
    code_patterns = (
        r"(?:^|[\n;])\s*import\s+[A-Za-z_][A-Za-z0-9_.]*",
        r"(?:^|[\n;])\s*from\s+(?:[A-Za-z_][A-Za-z0-9_.]*|\.+[A-Za-z0-9_.]*)\s+import\s+(?:[A-Za-z_*]|\()",
        r"\b(?:eval|exec|compile|open|__import__)\s*\(",
        r"```",
        r"(?:^|\n)\s*(?:def|class)\s+[A-Za-z_]",
    )
    if any(re.search(pattern, cleaned, flags=re.IGNORECASE) for pattern in code_patterns):
        raise PlanValidationError(f"{name} contains code-like content")
    return cleaned


def _identifier(value: Any, name: str) -> str:
    cleaned = _plain_string(value, name, maximum=160)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]*", cleaned):
        raise PlanValidationError(f"invalid {name} identifier")
    return cleaned


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise PlanValidationError(f"invalid {name}")
    return value


@dataclass(frozen=True)
class TaskContext:
    task_id: str
    modality_family: str
    target_kind: str
    metric: str
    metric_direction: str
    max_threads: int = 8
    max_candidates: int = 5

    def __post_init__(self) -> None:
        _identifier(self.task_id, "task_id")
        if self.modality_family not in MODALITY_FAMILIES:
            raise PlanValidationError("unknown modality_family")
        if self.target_kind not in TARGET_KINDS:
            raise PlanValidationError("unknown target_kind")
        if self.target_kind not in _COMPATIBLE_TARGETS[self.modality_family]:
            raise PlanValidationError("target_kind is incompatible with modality_family")
        _identifier(self.metric, "metric")
        if self.metric_direction not in METRIC_DIRECTIONS:
            raise PlanValidationError("metric_direction must be maximize or minimize")
        _integer(self.max_threads, "max_threads", 1, 48)
        if self.max_candidates != 5:
            raise PlanValidationError("A-open requires exactly five candidates")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TaskContext":
        if not isinstance(value, Mapping):
            raise PlanValidationError("task context must be a mapping")
        required = {
            "task_id",
            "modality_family",
            "target_kind",
            "metric",
            "metric_direction",
        }
        missing = required - set(value)
        if missing:
            raise PlanValidationError(f"task context lacks {sorted(missing)}")
        return cls(
            task_id=value["task_id"],
            modality_family=value["modality_family"],
            target_kind=value["target_kind"],
            metric=value["metric"],
            metric_direction=value["metric_direction"],
            max_threads=value.get("max_threads", 8),
            max_candidates=value.get("max_candidates", 5),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "modality_family": self.modality_family,
            "target_kind": self.target_kind,
            "metric": self.metric,
            "metric_direction": self.metric_direction,
            "max_threads": self.max_threads,
            "max_candidates": self.max_candidates,
        }


@dataclass(frozen=True)
class ManagerPlan:
    task: TaskContext
    agent_seed: int
    objective: str
    primary_risk: str
    allowed_presets: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "stage": "manager",
            "task_id": self.task.task_id,
            "agent_seed": self.agent_seed,
            "modality_family": self.task.modality_family,
            "target_kind": self.task.target_kind,
            "metric": self.task.metric,
            "metric_direction": self.task.metric_direction,
            "objective": self.objective,
            "primary_risk": self.primary_risk,
            "candidate_count": 5,
            "allowed_presets": list(self.allowed_presets),
        }


@dataclass(frozen=True)
class CandidatePlan:
    candidate_id: str
    preset: str
    rationale: str

    def to_dict(self) -> dict[str, str]:
        return {
            "candidate_id": self.candidate_id,
            "preset": self.preset,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class AOpenPlan:
    task: TaskContext
    agent_seed: int
    candidates: tuple[CandidatePlan, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "stage": "designer",
            "task_id": self.task.task_id,
            "agent_seed": self.agent_seed,
            "modality_family": self.task.modality_family,
            "target_kind": self.task.target_kind,
            "metric": self.task.metric,
            "metric_direction": self.task.metric_direction,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }

    @property
    def sha256(self) -> str:
        return sha256_json(self.to_dict())


@dataclass(frozen=True)
class CompiledCandidate:
    candidate_id: str
    preset: str
    tuning_rung: int
    tuning_config_json: str
    plugin_source: str
    inference_source: str
    submission_source: str

    @property
    def tuning_config(self) -> dict[str, Any]:
        return json.loads(self.tuning_config_json)

    @property
    def artifact_hashes(self) -> Mapping[str, str]:
        return MappingProxyType(
            {
                "plugin_py": sha256_text(self.plugin_source),
                "inference_py": sha256_text(self.inference_source),
                "submission_py": sha256_text(self.submission_source),
            }
        )


@dataclass(frozen=True)
class FinalizedCandidate:
    compiled: CompiledCandidate
    manifest_json: str
    tuning_history_json: str
    oof_predictions_json: str

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_json)


MANAGER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "stage",
        "task_id",
        "agent_seed",
        "modality_family",
        "target_kind",
        "metric",
        "metric_direction",
        "objective",
        "primary_risk",
        "candidate_count",
        "allowed_presets",
    ],
    "properties": {
        "schema_version": {"type": "string", "const": SCHEMA_VERSION},
        "stage": {"type": "string", "const": "manager"},
        "task_id": {"type": "string"},
        "agent_seed": {"type": "integer", "enum": list(AGENT_SEEDS)},
        "modality_family": {"type": "string", "enum": list(MODALITY_FAMILIES)},
        "target_kind": {"type": "string", "enum": list(TARGET_KINDS)},
        "metric": {"type": "string"},
        "metric_direction": {"type": "string", "enum": list(METRIC_DIRECTIONS)},
        "objective": {"type": "string", "minLength": 1, "maxLength": 500},
        "primary_risk": {"type": "string", "minLength": 1, "maxLength": 500},
        "candidate_count": {"type": "integer", "const": 5},
        "allowed_presets": {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "uniqueItems": True,
            "items": {"type": "string"},
        },
    },
}

DESIGNER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "stage",
        "task_id",
        "agent_seed",
        "modality_family",
        "target_kind",
        "metric",
        "metric_direction",
        "candidates",
    ],
    "properties": {
        "schema_version": {"type": "string", "const": SCHEMA_VERSION},
        "stage": {"type": "string", "const": "designer"},
        "task_id": {"type": "string"},
        "agent_seed": {"type": "integer", "enum": list(AGENT_SEEDS)},
        "modality_family": {"type": "string", "enum": list(MODALITY_FAMILIES)},
        "target_kind": {"type": "string", "enum": list(TARGET_KINDS)},
        "metric": {"type": "string"},
        "metric_direction": {"type": "string", "enum": list(METRIC_DIRECTIONS)},
        "candidates": {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["candidate_id", "preset", "rationale"],
                "properties": {
                    "candidate_id": {"type": "string"},
                    "preset": {"type": "string"},
                    "rationale": {"type": "string", "minLength": 1, "maxLength": 500},
                },
            },
        },
    },
}


def _validate_agent_seed(seed: Any) -> int:
    if isinstance(seed, bool) or seed not in AGENT_SEEDS:
        raise PlanValidationError(f"agent_seed must be one of {AGENT_SEEDS}")
    return int(seed)


def ordered_presets(modality_family: str, agent_seed: int) -> tuple[str, ...]:
    """Return one fixed anchor plus a seed-specific rotation of alternatives."""

    if modality_family not in _PRESETS:
        raise PlanValidationError("unknown modality_family")
    seed = _validate_agent_seed(agent_seed)
    anchor, *alternatives = _PRESETS[modality_family]
    offset = seed % len(alternatives)
    rotated = alternatives[offset:] + alternatives[:offset]
    return (anchor, *rotated)


def tuning_ladder(preset: str) -> tuple[Mapping[str, Any], ...]:
    if preset not in _TUNING_LADDERS:
        raise CompilationError(f"unknown preset {preset!r}")
    return tuple(MappingProxyType(copy.deepcopy(item)) for item in _TUNING_LADDERS[preset])


def _response_format(name: str, schema: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": copy.deepcopy(dict(schema)),
        },
    }


def build_manager_request(task: TaskContext | Mapping[str, Any], agent_seed: int) -> dict[str, Any]:
    """Build a deterministic, secret-free manager request for one preregistered seed."""

    context = task if isinstance(task, TaskContext) else TaskContext.from_mapping(task)
    seed = _validate_agent_seed(agent_seed)
    presets = ordered_presets(context.modality_family, seed)
    system = (
        "You are the manager of A-open, an auditable research implementation that is not "
        "the official AIBuildAI product. Return only schema-valid JSON. Do not emit code, "
        "imports, shell commands, URLs, files, data values, private outcomes, or new operations."
    )
    user = canonical_json(
        {
            "task": context.to_dict(),
            "agent_seed": seed,
            "seed_focus": _SEED_FOCUS[seed],
            "allowed_presets_in_required_order": list(presets),
            "instruction": (
                "Restate the bounded objective and primary risk. Keep candidate_count at five "
                "and allowed_presets byte-for-byte equal to the supplied ordered list."
            ),
        }
    )
    return {
        "transport": "mock-or-budget-forwarder-only",
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_tokens": 1200,
        "n": 1,
        "stream": False,
        "metadata": {
            "producer_id": PRODUCER_ID,
            "producer_identity": PRODUCER_IDENTITY,
            "stage": "manager",
            "agent_seed": seed,
        },
        "response_format": _response_format("jsmb_aopen_manager", MANAGER_RESPONSE_SCHEMA),
    }


def build_designer_request(
    task: TaskContext | Mapping[str, Any],
    manager: ManagerPlan,
    agent_seed: int,
) -> dict[str, Any]:
    context = task if isinstance(task, TaskContext) else TaskContext.from_mapping(task)
    seed = _validate_agent_seed(agent_seed)
    if manager.task != context or manager.agent_seed != seed:
        raise PlanValidationError("manager plan is not bound to this task and seed")
    system = (
        "You are the constrained designer for A-open, not the official AIBuildAI product. "
        "Return only schema-valid JSON. You may select only the supplied presets. Never emit "
        "source code, imports, commands, URLs, arbitrary hyperparameters, or private outcomes."
    )
    user = canonical_json(
        {
            "task": context.to_dict(),
            "manager_plan_sha256": sha256_json(manager.to_dict()),
            "agent_seed": seed,
            "required_candidate_ids": ["anchor", "c1", "c2", "c3", "c4"],
            "required_presets_in_order": list(manager.allowed_presets),
            "seed_focus": _SEED_FOCUS[seed],
            "instruction": (
                "Return all five candidates in the required order. Add only a short scientific "
                "rationale to each; the deterministic compiler owns code and hyperparameters."
            ),
        }
    )
    return {
        "transport": "mock-or-budget-forwarder-only",
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_tokens": 1600,
        "n": 1,
        "stream": False,
        "metadata": {
            "producer_id": PRODUCER_ID,
            "producer_identity": PRODUCER_IDENTITY,
            "stage": "designer",
            "agent_seed": seed,
        },
        "response_format": _response_format("jsmb_aopen_designer", DESIGNER_RESPONSE_SCHEMA),
    }


def three_seed_manager_requests(
    task: TaskContext | Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    requests = tuple(build_manager_request(task, seed) for seed in AGENT_SEEDS)
    if len({sha256_json(request) for request in requests}) != 3:
        raise AssertionError("three preregistered agent requests must be distinct")
    return requests  # type: ignore[return-value]


def _no_duplicate_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise PlanValidationError(f"duplicate JSON key {key!r}")
        output[key] = value
    return output


def _parse_json_text(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise PlanValidationError("response content must be nonempty JSON text")
    if "```" in text:
        raise PlanValidationError("Markdown fences are not permitted")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicate_object,
            parse_constant=lambda token: (_ for _ in ()).throw(
                PlanValidationError(f"non-finite JSON constant {token}")
            ),
        )
    except PlanValidationError:
        raise
    except (json.JSONDecodeError, TypeError) as exc:
        raise PlanValidationError(f"invalid JSON response: {exc}") from exc
    if not isinstance(value, dict):
        raise PlanValidationError("structured response must be one JSON object")
    return value


def extract_structured_payload(raw: Any) -> dict[str, Any]:
    """Parse either strict JSON text, a direct object, or a chat-completion envelope."""

    if isinstance(raw, str):
        return _parse_json_text(raw)
    if not isinstance(raw, Mapping):
        raise PlanValidationError("structured response has unsupported type")
    if "choices" not in raw:
        try:
            return _parse_json_text(canonical_json(dict(raw)))
        except AOpenError as exc:
            if isinstance(exc, PlanValidationError):
                raise
            raise PlanValidationError(str(exc)) from exc
    choices = raw.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise PlanValidationError("chat response must contain exactly one choice")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise PlanValidationError("chat choice must be an object")
    allowed_choice_fields = {"finish_reason", "index", "logprobs", "message"}
    if set(choice) - allowed_choice_fields:
        raise PlanValidationError("chat choice has unsupported fields")
    if choice.get("logprobs") not in (None, "", [], {}):
        raise PlanValidationError("chat choice logprobs must be empty")
    message = choice.get("message")
    allowed_message_fields = {
        "role",
        "content",
        "reasoning_content",
        "refusal",
        "tool_calls",
    }
    if not isinstance(message, Mapping) or set(message) - allowed_message_fields:
        raise PlanValidationError("chat message has unsupported fields")
    if message.get("refusal") not in (None, ""):
        raise PlanValidationError("model refused the structured request")
    if message.get("reasoning_content") not in (None, "", [], {}):
        raise PlanValidationError("chat message reasoning_content must be empty")
    if message.get("tool_calls") not in (None, "", [], {}):
        raise PlanValidationError("chat message tool_calls must be empty")
    return _parse_json_text(message.get("content"))


_MANAGER_FIELDS = set(MANAGER_RESPONSE_SCHEMA["required"])
_DESIGNER_FIELDS = set(DESIGNER_RESPONSE_SCHEMA["required"])


def parse_manager_response(
    raw: Any,
    *,
    expected_task: TaskContext | Mapping[str, Any] | None = None,
    expected_seed: int | None = None,
) -> ManagerPlan:
    value = extract_structured_payload(raw)
    _exact_fields(value, _MANAGER_FIELDS, "manager response")
    if value["schema_version"] != SCHEMA_VERSION or value["stage"] != "manager":
        raise PlanValidationError("manager schema version or stage is invalid")
    seed = _validate_agent_seed(value["agent_seed"])
    if expected_seed is not None and seed != _validate_agent_seed(expected_seed):
        raise PlanValidationError("manager response agent_seed mismatch")
    context = TaskContext(
        task_id=value["task_id"],
        modality_family=value["modality_family"],
        target_kind=value["target_kind"],
        metric=value["metric"],
        metric_direction=value["metric_direction"],
    )
    if expected_task is not None:
        expected = expected_task if isinstance(expected_task, TaskContext) else TaskContext.from_mapping(expected_task)
        if (
            context.task_id,
            context.modality_family,
            context.target_kind,
            context.metric,
            context.metric_direction,
        ) != (
            expected.task_id,
            expected.modality_family,
            expected.target_kind,
            expected.metric,
            expected.metric_direction,
        ):
            raise PlanValidationError("manager response task binding mismatch")
        context = expected
    if value["candidate_count"] != 5:
        raise PlanValidationError("manager must request exactly five candidates")
    allowed = value["allowed_presets"]
    if not isinstance(allowed, list) or any(not isinstance(item, str) for item in allowed):
        raise PlanValidationError("allowed_presets must be a string list")
    expected_presets = ordered_presets(context.modality_family, seed)
    if tuple(allowed) != expected_presets:
        raise PlanValidationError("manager changed the frozen preset order")
    return ManagerPlan(
        task=context,
        agent_seed=seed,
        objective=_plain_string(value["objective"], "objective"),
        primary_risk=_plain_string(value["primary_risk"], "primary_risk"),
        allowed_presets=expected_presets,
    )


def parse_designer_response(
    raw: Any,
    *,
    expected_task: TaskContext | Mapping[str, Any] | None = None,
    expected_manager: ManagerPlan | None = None,
) -> AOpenPlan:
    value = extract_structured_payload(raw)
    _exact_fields(value, _DESIGNER_FIELDS, "designer response")
    if value["schema_version"] != SCHEMA_VERSION or value["stage"] != "designer":
        raise PlanValidationError("designer schema version or stage is invalid")
    seed = _validate_agent_seed(value["agent_seed"])
    context = TaskContext(
        task_id=value["task_id"],
        modality_family=value["modality_family"],
        target_kind=value["target_kind"],
        metric=value["metric"],
        metric_direction=value["metric_direction"],
    )
    if expected_task is not None:
        expected = expected_task if isinstance(expected_task, TaskContext) else TaskContext.from_mapping(expected_task)
        if (
            context.task_id,
            context.modality_family,
            context.target_kind,
            context.metric,
            context.metric_direction,
        ) != (
            expected.task_id,
            expected.modality_family,
            expected.target_kind,
            expected.metric,
            expected.metric_direction,
        ):
            raise PlanValidationError("designer response task binding mismatch")
        context = expected
    if expected_manager is not None:
        if expected_manager.task != context or expected_manager.agent_seed != seed:
            raise PlanValidationError("designer response manager binding mismatch")
        expected_presets = expected_manager.allowed_presets
    else:
        expected_presets = ordered_presets(context.modality_family, seed)
    raw_candidates = value["candidates"]
    if not isinstance(raw_candidates, list) or len(raw_candidates) != 5:
        raise PlanValidationError("designer must return exactly five candidates")
    expected_ids = ("anchor", "c1", "c2", "c3", "c4")
    candidates: list[CandidatePlan] = []
    for index, item in enumerate(raw_candidates):
        if not isinstance(item, Mapping):
            raise PlanValidationError("candidate must be an object")
        _exact_fields(item, {"candidate_id", "preset", "rationale"}, "candidate")
        candidate_id = _identifier(item["candidate_id"], "candidate_id")
        if candidate_id != expected_ids[index]:
            raise PlanValidationError("candidate ids or order changed")
        if item["preset"] != expected_presets[index]:
            raise PlanValidationError("candidate selected an unknown or out-of-order preset")
        candidates.append(
            CandidatePlan(
                candidate_id=candidate_id,
                preset=item["preset"],
                rationale=_plain_string(item["rationale"], "rationale"),
            )
        )
    return AOpenPlan(task=context, agent_seed=seed, candidates=tuple(candidates))


def deterministic_manager_payload(task: TaskContext, agent_seed: int) -> dict[str, Any]:
    seed = _validate_agent_seed(agent_seed)
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "manager",
        "task_id": task.task_id,
        "agent_seed": seed,
        "modality_family": task.modality_family,
        "target_kind": task.target_kind,
        "metric": task.metric,
        "metric_direction": task.metric_direction,
        "objective": f"Optimize {task.metric} using only the frozen public-validation protocol.",
        "primary_risk": "Selection noise may make a more complex preset look better than it generalizes.",
        "candidate_count": 5,
        "allowed_presets": list(ordered_presets(task.modality_family, seed)),
    }


def deterministic_designer_payload(
    task: TaskContext, manager: ManagerPlan
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": "designer",
        "task_id": task.task_id,
        "agent_seed": manager.agent_seed,
        "modality_family": task.modality_family,
        "target_kind": task.target_kind,
        "metric": task.metric,
        "metric_direction": task.metric_direction,
        "candidates": [
            {
                "candidate_id": candidate_id,
                "preset": preset,
                "rationale": f"Evaluate allowlisted preset {preset} under the same frozen split and budget.",
            }
            for candidate_id, preset in zip(
                ("anchor", "c1", "c2", "c3", "c4"), manager.allowed_presets
            )
        ],
    }


class MockTransport:
    """Exact-request mock transport; it has no network or environment access."""

    def __init__(self, responses_by_request_sha256: Mapping[str, Any]):
        self._responses = copy.deepcopy(dict(responses_by_request_sha256))
        for key in self._responses:
            if not re.fullmatch(r"[0-9a-f]{64}", key):
                raise MockTransportError("mock response keys must be request SHA-256 values")
        self.calls: list[str] = []

    def complete(self, request: Mapping[str, Any]) -> Any:
        if request.get("transport") != "mock-or-budget-forwarder-only":
            raise MockTransportError("request did not opt into the constrained transport")
        request_sha256 = sha256_json(dict(request))
        if request_sha256 not in self._responses:
            raise MockTransportError(f"unregistered mock request {request_sha256}")
        self.calls.append(request_sha256)
        return copy.deepcopy(self._responses[request_sha256])


def build_mock_transport(task: TaskContext, agent_seed: int) -> MockTransport:
    manager_request = build_manager_request(task, agent_seed)
    manager_payload = deterministic_manager_payload(task, agent_seed)
    manager = parse_manager_response(
        manager_payload, expected_task=task, expected_seed=agent_seed
    )
    designer_request = build_designer_request(task, manager, agent_seed)
    return MockTransport(
        {
            sha256_json(manager_request): manager_payload,
            sha256_json(designer_request): deterministic_designer_payload(task, manager),
        }
    )


def run_mock_planning(task: TaskContext, agent_seed: int) -> AOpenPlan:
    transport = build_mock_transport(task, agent_seed)
    manager_request = build_manager_request(task, agent_seed)
    manager = parse_manager_response(
        transport.complete(manager_request), expected_task=task, expected_seed=agent_seed
    )
    designer_request = build_designer_request(task, manager, agent_seed)
    return parse_designer_response(
        transport.complete(designer_request),
        expected_task=task,
        expected_manager=manager,
    )


def _inr_to_nano(value: Any, label: str) -> int:
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise SarvamBudgetError(f"{label} must be a decimal INR amount") from exc
    nano = amount * NANO_RUPEES_PER_RUPEE
    if not amount.is_finite() or amount <= 0 or nano != nano.to_integral_value():
        raise SarvamBudgetError(f"{label} must be positive to nano-rupee precision")
    return int(nano)


def _nano_to_inr(nano_rupees: int) -> str:
    return format(Decimal(nano_rupees) / NANO_RUPEES_PER_RUPEE, ".9f")


def _budget_profile_id(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) is None:
        raise SarvamBudgetError("budget profile id contains unsupported characters")
    return value


@dataclass(frozen=True)
class SarvamBudgetPolicy:
    """Immutable caller-supplied caps shared by every A-open Sarvam call."""

    absolute_cap_nano_inr: int
    profile_caps_nano_json: str
    input_token_ceiling: int = SARVAM_INPUT_TOKEN_CEILING
    output_token_ceiling: int = SARVAM_OUTPUT_TOKEN_CEILING
    model: str = MODEL
    pricing_checked_on: str = PRICING_CHECKED_ON
    input_nano_rupees_per_token: int = INPUT_NANO_RUPEES_PER_TOKEN
    cached_input_nano_rupees_per_token: int = CACHED_INPUT_NANO_RUPEES_PER_TOKEN
    output_nano_rupees_per_token: int = OUTPUT_NANO_RUPEES_PER_TOKEN

    def __post_init__(self) -> None:
        if isinstance(self.absolute_cap_nano_inr, bool) or self.absolute_cap_nano_inr <= 0:
            raise SarvamBudgetError("absolute budget cap must be positive")
        try:
            caps = json.loads(self.profile_caps_nano_json)
        except (json.JSONDecodeError, TypeError) as exc:
            raise SarvamBudgetError("profile budget caps are invalid JSON") from exc
        if not isinstance(caps, dict) or not caps:
            raise SarvamBudgetError("at least one profile budget cap is required")
        for profile_id, cap in caps.items():
            _budget_profile_id(profile_id)
            if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
                raise SarvamBudgetError("profile budget caps must be positive integer nano-INR")
        if self.profile_caps_nano_json != canonical_json(caps):
            raise SarvamBudgetError("profile budget caps must use canonical JSON")
        if self.model != MODEL:
            raise SarvamProtocolError("budget policy permits only sarvam-105b")
        if self.input_token_ceiling != SARVAM_INPUT_TOKEN_CEILING:
            raise SarvamProtocolError("A-open input ceiling must remain 32k tokens")
        if self.output_token_ceiling != SARVAM_OUTPUT_TOKEN_CEILING:
            raise SarvamProtocolError("A-open output ceiling must remain 4k tokens")
        for name in (
            "input_nano_rupees_per_token",
            "cached_input_nano_rupees_per_token",
            "output_nano_rupees_per_token",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise SarvamBudgetError("pricing values must be positive integer nano-INR")

    @classmethod
    def from_inr(
        cls,
        *,
        absolute_cap_inr: Any,
        profile_caps_inr: Mapping[str, Any],
    ) -> "SarvamBudgetPolicy":
        if not isinstance(profile_caps_inr, Mapping) or not profile_caps_inr:
            raise SarvamBudgetError("profile_caps_inr must be a nonempty mapping")
        caps: dict[str, int] = {}
        for raw_profile_id, amount in profile_caps_inr.items():
            profile_id = _budget_profile_id(raw_profile_id)
            caps[profile_id] = _inr_to_nano(amount, f"profile {profile_id!r} cap")
        return cls(
            absolute_cap_nano_inr=_inr_to_nano(absolute_cap_inr, "absolute cap"),
            profile_caps_nano_json=canonical_json(caps),
        )

    @property
    def profile_caps_nano_inr(self) -> Mapping[str, int]:
        return MappingProxyType(json.loads(self.profile_caps_nano_json))

    @property
    def policy_sha256(self) -> str:
        return sha256_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "absolute_cap_nano_inr": self.absolute_cap_nano_inr,
            "absolute_cap_inr": _nano_to_inr(self.absolute_cap_nano_inr),
            "profile_caps_nano_inr": dict(self.profile_caps_nano_inr),
            "profile_caps_inr": {
                profile_id: _nano_to_inr(cap)
                for profile_id, cap in self.profile_caps_nano_inr.items()
            },
            "input_token_ceiling": self.input_token_ceiling,
            "output_token_ceiling": self.output_token_ceiling,
            "pricing_checked_on": self.pricing_checked_on,
            "input_nano_rupees_per_token": self.input_nano_rupees_per_token,
            "cached_input_nano_rupees_per_token": self.cached_input_nano_rupees_per_token,
            "output_nano_rupees_per_token": self.output_nano_rupees_per_token,
        }


@dataclass(frozen=True)
class _SarvamReservation:
    reservation_id: str
    profile_id: str
    request_sha256: str
    attempt_index: int
    max_completion_tokens: int
    reserved_nano_inr: int


def _normalize_usage_cost(
    raw_usage: Any,
    policy: SarvamBudgetPolicy,
    *,
    max_completion_tokens: int,
) -> tuple[dict[str, int], int]:
    if not isinstance(raw_usage, Mapping):
        raise SarvamUsageError("provider usage is missing")

    def token(name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SarvamUsageError(f"provider {name} is invalid")
        return value

    prompt = token("prompt_tokens", raw_usage.get("prompt_tokens"))
    completion = token("completion_tokens", raw_usage.get("completion_tokens"))
    if prompt > policy.input_token_ceiling:
        raise SarvamUsageError("provider prompt usage exceeds the 32k ceiling")
    if completion > min(max_completion_tokens, policy.output_token_ceiling):
        raise SarvamUsageError("provider completion usage exceeds the admitted ceiling")
    details = raw_usage.get("prompt_tokens_details") or {}
    if not isinstance(details, Mapping):
        raise SarvamUsageError("provider prompt token details are invalid")
    cached = token("cached_tokens", details.get("cached_tokens", 0))
    if cached > prompt:
        raise SarvamUsageError("cached prompt tokens exceed prompt tokens")
    total = raw_usage.get("total_tokens", prompt + completion)
    total = token("total_tokens", total)
    if total != prompt + completion:
        raise SarvamUsageError("provider total_tokens is inconsistent")
    uncached = prompt - cached
    charged = (
        uncached * policy.input_nano_rupees_per_token
        + cached * policy.cached_input_nano_rupees_per_token
        + completion * policy.output_nano_rupees_per_token
    )
    return (
        {
            "prompt_tokens": prompt,
            "cached_prompt_tokens": cached,
            "completion_tokens": completion,
            "total_tokens": total,
        },
        charged,
    )


class SarvamBudgetLedger:
    """Thread-safe conservative reservations and content-free usage receipts."""

    def __init__(self, policy: SarvamBudgetPolicy):
        if not isinstance(policy, SarvamBudgetPolicy):
            raise SarvamBudgetError("ledger requires a SarvamBudgetPolicy")
        self.policy = policy
        self._lock = threading.RLock()
        self._charged_nano_inr = 0
        self._profile_charged: dict[str, int] = {
            profile_id: 0 for profile_id in policy.profile_caps_nano_inr
        }
        self._active: dict[str, _SarvamReservation] = {}
        self._receipts: list[dict[str, Any]] = []
        self._reservation_counter = 0

    def reserve(
        self,
        *,
        profile_id: str,
        request_sha256: str,
        attempt_index: int,
        max_completion_tokens: int,
    ) -> _SarvamReservation:
        profile_id = _budget_profile_id(profile_id)
        if profile_id not in self.policy.profile_caps_nano_inr:
            raise SarvamBudgetError("budget profile is not in the caller-supplied policy")
        _validate_sha256(request_sha256, "request_sha256")
        if (
            isinstance(attempt_index, bool)
            or not isinstance(attempt_index, int)
            or attempt_index < 1
        ):
            raise SarvamBudgetError("attempt_index must be a positive integer")
        if (
            isinstance(max_completion_tokens, bool)
            or not isinstance(max_completion_tokens, int)
            or not 1 <= max_completion_tokens <= self.policy.output_token_ceiling
        ):
            raise SarvamBudgetError("completion reservation exceeds the 4k ceiling")
        reserved = (
            self.policy.input_token_ceiling * self.policy.input_nano_rupees_per_token
            + max_completion_tokens * self.policy.output_nano_rupees_per_token
        )
        with self._lock:
            active_total = sum(item.reserved_nano_inr for item in self._active.values())
            active_profile = sum(
                item.reserved_nano_inr
                for item in self._active.values()
                if item.profile_id == profile_id
            )
            if self._charged_nano_inr + active_total + reserved > self.policy.absolute_cap_nano_inr:
                raise SarvamBudgetError(
                    "absolute INR cap cannot admit another worst-case Sarvam request"
                )
            profile_cap = self.policy.profile_caps_nano_inr[profile_id]
            if self._profile_charged[profile_id] + active_profile + reserved > profile_cap:
                raise SarvamBudgetError(
                    "profile INR cap cannot admit another worst-case Sarvam request"
                )
            self._reservation_counter += 1
            reservation_id = sha256_json(
                {
                    "policy_sha256": self.policy.policy_sha256,
                    "profile_id": profile_id,
                    "request_sha256": request_sha256,
                    "attempt_index": attempt_index,
                    "reservation_counter": self._reservation_counter,
                }
            )
            reservation = _SarvamReservation(
                reservation_id=reservation_id,
                profile_id=profile_id,
                request_sha256=request_sha256,
                attempt_index=attempt_index,
                max_completion_tokens=max_completion_tokens,
                reserved_nano_inr=reserved,
            )
            self._active[reservation_id] = reservation
            return reservation

    def settle(
        self,
        reservation: _SarvamReservation,
        *,
        state: str,
        http_status: int | None,
        retryable: bool,
        raw_usage: Any,
        response_sha256: str | None,
    ) -> tuple[dict[str, Any], bool]:
        if not isinstance(reservation, _SarvamReservation):
            raise SarvamBudgetError("settlement requires a valid reservation")
        state = _identifier(state, "receipt state")
        if http_status is not None and (
            isinstance(http_status, bool)
            or not isinstance(http_status, int)
            or not 100 <= http_status <= 599
        ):
            raise SarvamProtocolError("HTTP status is invalid")
        response_hash = _validate_sha256(response_sha256, "response_sha256")
        usage_valid = True
        try:
            usage, charged = _normalize_usage_cost(
                raw_usage,
                self.policy,
                max_completion_tokens=reservation.max_completion_tokens,
            )
            accounting = "provider_reported_usage"
        except SarvamUsageError:
            usage = None
            charged = reservation.reserved_nano_inr
            accounting = "full_reservation_missing_or_invalid_usage"
            usage_valid = False
        if charged > reservation.reserved_nano_inr:
            usage = None
            charged = reservation.reserved_nano_inr
            accounting = "full_reservation_usage_exceeded_reservation"
            usage_valid = False
        with self._lock:
            active = self._active.pop(reservation.reservation_id, None)
            if active != reservation:
                raise SarvamBudgetError("reservation is absent, altered, or already settled")
            self._charged_nano_inr += charged
            self._profile_charged[reservation.profile_id] += charged
            previous = self._receipts[-1]["receipt_sha256"] if self._receipts else None
            body: dict[str, Any] = {
                "schema_version": "jsmb-sarvam-usage-receipt-v1",
                "sequence": len(self._receipts) + 1,
                "policy_sha256": self.policy.policy_sha256,
                "profile_id": reservation.profile_id,
                "request_sha256": reservation.request_sha256,
                "attempt_index": reservation.attempt_index,
                "model": MODEL,
                "status": {
                    "state": state,
                    "http_status": http_status,
                    "retryable": bool(retryable),
                },
                "usage": usage,
                "accounting": accounting,
                "reserved_nano_inr": reservation.reserved_nano_inr,
                "reserved_inr": _nano_to_inr(reservation.reserved_nano_inr),
                "charged_nano_inr": charged,
                "charged_inr": _nano_to_inr(charged),
                "response_sha256": response_hash,
                "previous_receipt_sha256": previous,
            }
            body["receipt_sha256"] = sha256_json(body)
            self._receipts.append(body)
            return copy.deepcopy(body), usage_valid

    @property
    def receipts(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(copy.deepcopy(item) for item in self._receipts)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            active_total = sum(item.reserved_nano_inr for item in self._active.values())
            return {
                "schema_version": "jsmb-sarvam-budget-summary-v1",
                "policy_sha256": self.policy.policy_sha256,
                "absolute_cap_nano_inr": self.policy.absolute_cap_nano_inr,
                "charged_nano_inr": self._charged_nano_inr,
                "charged_inr": _nano_to_inr(self._charged_nano_inr),
                "active_reserved_nano_inr": active_total,
                "profile_charged_nano_inr": copy.deepcopy(self._profile_charged),
                "receipt_count": len(self._receipts),
                "receipt_chain_tip": self._receipts[-1]["receipt_sha256"] if self._receipts else None,
            }


_AOPEN_PROVIDER_FIELDS = frozenset(
    {
        "max_tokens",
        "messages",
        "model",
        "n",
        "reasoning_effort",
        "response_format",
        "seed",
        "stream",
        "temperature",
    }
)
_INTERNAL_REQUEST_FIELDS = frozenset({"metadata", "transport"})
_RETRYABLE_HTTP_STATUSES = frozenset({408, 409, 425, 429})


def _sarvam_forward_body(request: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if not isinstance(request, Mapping):
        raise SarvamProtocolError("Sarvam request must be a mapping")
    value = copy.deepcopy(dict(request))
    if value.get("transport") != "mock-or-budget-forwarder-only":
        raise SarvamProtocolError("request lacks the frozen A-open transport marker")
    metadata = value.get("metadata")
    if not isinstance(metadata, Mapping):
        raise SarvamProtocolError("request lacks A-open metadata")
    if set(metadata) != {"producer_id", "producer_identity", "stage", "agent_seed"}:
        raise SarvamProtocolError("A-open request metadata fields changed")
    if metadata.get("producer_id") != PRODUCER_ID or metadata.get("producer_identity") != PRODUCER_IDENTITY:
        raise SarvamProtocolError("A-open request producer identity changed")
    stage = metadata.get("stage")
    if stage not in {"manager", "designer"}:
        raise SarvamProtocolError("A-open request stage is invalid")
    try:
        seed = _validate_agent_seed(metadata.get("agent_seed"))
    except PlanValidationError as exc:
        raise SarvamProtocolError("A-open request agent seed is invalid") from exc
    value.pop("transport")
    value.pop("metadata")
    if set(value) - _AOPEN_PROVIDER_FIELDS:
        raise SarvamProtocolError("request contains fields outside the A-open Sarvam allowlist")
    if value.get("model") != MODEL:
        raise SarvamProtocolError("only sarvam-105b is permitted")
    if value.get("n") != 1 or value.get("stream") is not False:
        raise SarvamProtocolError("A-open requires one non-streaming completion")
    if value.get("temperature") != 0:
        raise SarvamProtocolError("A-open production planning freezes temperature at zero")
    max_tokens = value.get("max_tokens")
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or not 1 <= max_tokens <= SARVAM_OUTPUT_TOKEN_CEILING
    ):
        raise SarvamProtocolError("max_tokens must be within the strict 4k ceiling")
    messages = value.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise SarvamProtocolError("A-open planning requires exactly two messages")
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
            raise SarvamProtocolError("A-open message schema changed")
        expected_role = "system" if index == 0 else "user"
        if message.get("role") != expected_role or not isinstance(message.get("content"), str):
            raise SarvamProtocolError("A-open message role or content is invalid")
    expected_schema = MANAGER_RESPONSE_SCHEMA if stage == "manager" else DESIGNER_RESPONSE_SCHEMA
    expected_format = _response_format(f"jsmb_aopen_{stage}", expected_schema)
    if value.get("response_format") != expected_format:
        raise SarvamProtocolError("A-open response schema changed")
    if value.get("reasoning_effort", None) is not None:
        raise SarvamProtocolError("A-open disables billable reasoning")
    value["reasoning_effort"] = None
    value["seed"] = seed
    unknown = set(value) - _AOPEN_PROVIDER_FIELDS
    if unknown:
        raise SarvamProtocolError("normalized request contains unsupported fields")
    encoded = canonical_json(value).encode("utf-8")
    # With no official offline tokenizer, bytes are a conservative upper bound:
    # every provider token must consume at least one encoded byte. Provider usage
    # is checked again after the call against the same 32k ceiling.
    if len(encoded) > SARVAM_INPUT_TOKEN_CEILING:
        raise SarvamProtocolError("request exceeds the conservative 32k input ceiling")
    return value, hashlib.sha256(encoded).hexdigest()


class SarvamTransport:
    """Production Sarvam transport with no stored secret and no implicit budget."""

    def __init__(
        self,
        ledger: SarvamBudgetLedger,
        *,
        http_post: Any = None,
        sleep: Any = time.sleep,
        max_attempts: int = SARVAM_MAX_ATTEMPTS,
        retry_delays: Sequence[float] | None = None,
        timeout_seconds: int = SARVAM_TIMEOUT_SECONDS,
    ):
        if not isinstance(ledger, SarvamBudgetLedger):
            raise SarvamBudgetError("production transport requires a shared budget ledger")
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or not 1 <= max_attempts <= SARVAM_MAX_ATTEMPTS
        ):
            raise SarvamProtocolError("max_attempts must be between one and three")
        if retry_delays is None:
            retry_delays = (0.5, 2.0)[: max_attempts - 1]
        try:
            delays = tuple(float(value) for value in retry_delays)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SarvamProtocolError("retry delays must be numeric") from exc
        if len(delays) != max_attempts - 1:
            raise SarvamProtocolError("retry_delays must contain one delay per possible retry")
        if any(not math.isfinite(value) or value < 0 or value > 5 for value in delays):
            raise SarvamProtocolError("each retry delay must be finite and at most five seconds")
        if sum(delays) > 10:
            raise SarvamProtocolError("total retry backoff must not exceed ten seconds")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int)
            or not 1 <= timeout_seconds <= SARVAM_TIMEOUT_SECONDS
        ):
            raise SarvamProtocolError("timeout must be between one and sixty seconds")
        if http_post is not None and not callable(http_post):
            raise SarvamProtocolError("injected HTTP client must be callable")
        if not callable(sleep):
            raise SarvamProtocolError("sleep hook must be callable")
        self.ledger = ledger
        self._http_post = http_post
        self._sleep = sleep
        self._max_attempts = max_attempts
        self._retry_delays = delays
        self._timeout_seconds = timeout_seconds

    def _post(self, **kwargs: Any) -> Any:
        if self._http_post is not None:
            return self._http_post(SARVAM_ENDPOINT, **kwargs)
        import requests

        return requests.post(SARVAM_ENDPOINT, **kwargs)

    def complete(
        self,
        request: Mapping[str, Any],
        *,
        profile_id: str,
        environ: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        body, request_sha256 = _sarvam_forward_body(request)
        environment = os.environ if environ is None else environ
        api_key = environment.get("SARVAM_API_KEY")
        if not isinstance(api_key, str) or not api_key.strip():
            raise SarvamAuthenticationError("SARVAM_API_KEY is required at call time")
        api_key = api_key.strip()
        if api_key in canonical_json(body):
            raise SarvamAuthenticationError("secret material appeared in the request body")
        max_tokens = body["max_tokens"]
        last_state = "transport_error"
        for attempt_index in range(1, self._max_attempts + 1):
            reservation = self.ledger.reserve(
                profile_id=profile_id,
                request_sha256=request_sha256,
                attempt_index=attempt_index,
                max_completion_tokens=max_tokens,
            )
            headers = {
                "Authorization": "Bearer " + api_key,
                "Content-Type": "application/json",
            }
            try:
                response = self._post(
                    json=copy.deepcopy(body),
                    headers=headers,
                    timeout=self._timeout_seconds,
                )
            except Exception:
                retryable = attempt_index < self._max_attempts
                self.ledger.settle(
                    reservation,
                    state="transport_error",
                    http_status=None,
                    retryable=retryable,
                    raw_usage=None,
                    response_sha256=None,
                )
                last_state = "transport_error"
                if retryable:
                    self._sleep(self._retry_delays[attempt_index - 1])
                    continue
                raise SarvamTransportError(
                    "Sarvam transport failed after the bounded attempt budget"
                ) from None
            finally:
                headers.clear()

            status_code = getattr(response, "status_code", None)
            if (
                isinstance(status_code, bool)
                or not isinstance(status_code, int)
                or not 100 <= status_code <= 599
            ):
                self.ledger.settle(
                    reservation,
                    state="protocol_error",
                    http_status=None,
                    retryable=False,
                    raw_usage=None,
                    response_sha256=None,
                )
                raise SarvamProtocolError("Sarvam returned an invalid HTTP status")
            content = getattr(response, "content", b"")
            if isinstance(content, str):
                content_size = len(content.encode("utf-8"))
            elif isinstance(content, (bytes, bytearray)):
                content_size = len(content)
            else:
                content_size = 0
            if content_size > SARVAM_MAX_RESPONSE_BYTES:
                self.ledger.settle(
                    reservation,
                    state="protocol_error",
                    http_status=status_code,
                    retryable=False,
                    raw_usage=None,
                    response_sha256=None,
                )
                raise SarvamProtocolError("Sarvam response exceeded the fixed byte ceiling")
            try:
                payload = response.json()
                if not isinstance(payload, Mapping):
                    raise ValueError("non-object")
                payload = copy.deepcopy(dict(payload))
                payload_json = canonical_json(payload)
                response_sha256 = sha256_text(payload_json)
            except Exception:
                retryable = (
                    status_code in _RETRYABLE_HTTP_STATUSES or status_code >= 500
                ) and attempt_index < self._max_attempts
                self.ledger.settle(
                    reservation,
                    state="protocol_error",
                    http_status=status_code,
                    retryable=retryable,
                    raw_usage=None,
                    response_sha256=None,
                )
                last_state = "protocol_error"
                if retryable:
                    self._sleep(self._retry_delays[attempt_index - 1])
                    continue
                raise SarvamProtocolError("Sarvam returned an invalid JSON response") from None
            usage = payload.get("usage")
            retryable_status = status_code in _RETRYABLE_HTTP_STATUSES or status_code >= 500
            if not 200 <= status_code < 300:
                retryable = retryable_status and attempt_index < self._max_attempts
                self.ledger.settle(
                    reservation,
                    state="http_error",
                    http_status=status_code,
                    retryable=retryable,
                    raw_usage=usage,
                    response_sha256=response_sha256,
                )
                last_state = "http_error"
                if status_code in {401, 403}:
                    raise SarvamAuthenticationError("Sarvam rejected authentication")
                if status_code == 402:
                    raise SarvamBudgetError("Sarvam reported a billing failure")
                if retryable:
                    self._sleep(self._retry_delays[attempt_index - 1])
                    continue
                raise SarvamTransportError("Sarvam returned a non-retryable HTTP failure")
            protocol_violation = api_key in payload_json or payload.get("model") != MODEL
            _, usage_valid = self.ledger.settle(
                reservation,
                state="protocol_error" if protocol_violation else "completed",
                http_status=status_code,
                retryable=False,
                raw_usage=usage,
                response_sha256=response_sha256,
            )
            if protocol_violation:
                raise SarvamProtocolError("Sarvam response violated the frozen identity contract")
            if not usage_valid:
                raise SarvamUsageError(
                    "Sarvam success lacked valid usage; full reservation was charged"
                )
            return payload
        raise SarvamTransportError(f"Sarvam call ended in {last_state}")


def run_sarvam_planning(
    task: TaskContext | Mapping[str, Any],
    agent_seed: int,
    transport: SarvamTransport,
    *,
    profile_id: str,
    environ: Mapping[str, str] | None = None,
) -> AOpenPlan:
    """Execute the bounded manager→designer protocol through production Sarvam."""

    context = task if isinstance(task, TaskContext) else TaskContext.from_mapping(task)
    seed = _validate_agent_seed(agent_seed)
    if not isinstance(transport, SarvamTransport):
        raise SarvamProtocolError("run_sarvam_planning requires a production transport")
    manager_request = build_manager_request(context, seed)
    manager_response = transport.complete(
        manager_request,
        profile_id=profile_id,
        environ=environ,
    )
    manager = parse_manager_response(
        manager_response,
        expected_task=context,
        expected_seed=seed,
    )
    designer_request = build_designer_request(context, manager, seed)
    designer_response = transport.complete(
        designer_request,
        profile_id=profile_id,
        environ=environ,
    )
    return parse_designer_response(
        designer_response,
        expected_task=context,
        expected_manager=manager,
    )


_ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "collections",
        "numpy",
        "re",
        "scipy.ndimage",
        "scipy.signal",
        "sklearn.ensemble",
        "sklearn.feature_extraction.text",
        "sklearn.impute",
        "sklearn.linear_model",
        "sklearn.naive_bayes",
        "sklearn.pipeline",
        "sklearn.preprocessing",
        "unicodedata",
    }
)
_DENIED_CALL_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)
_DENIED_NAMES = frozenset(
    {"__builtins__", "exit", "help", "quit"}
)
_DENIED_ATTRIBUTES = frozenset(
    {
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
        "read_text",
        "request",
        "run",
        "save",
        "savetxt",
        "system",
        "to_csv",
        "to_json",
        "urlopen",
        "write_bytes",
        "write_text",
    }
)


def audit_generated_source(source: str) -> dict[str, Any]:
    """Fail closed if a compiler template ever crosses the execution allowlist."""

    try:
        tree = ast.parse(source)
        compile(tree, "<a-open-generated>", "exec")
    except SyntaxError as exc:
        raise CompilationError(f"generated source is invalid: {exc}") from exc
    imports: set[str] = set()
    functions: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise CompilationError("relative imports are forbidden")
            imports.add(node.module or "")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise CompilationError("global and nonlocal mutation are forbidden")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.add(node.name)
            if node.decorator_list:
                raise CompilationError("decorators are forbidden")
        elif isinstance(node, ast.Name) and node.id in _DENIED_NAMES:
            raise CompilationError(f"name {node.id!r} is forbidden")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _DENIED_CALL_NAMES:
                raise CompilationError(f"call to {node.func.id!r} is forbidden")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in _DENIED_ATTRIBUTES:
                raise CompilationError(f"attribute {node.attr!r} is forbidden")
    for imported in imports:
        if imported not in _ALLOWED_IMPORTS:
            raise CompilationError(f"import {imported!r} is outside the compiler allowlist")
    return {
        "sha256": sha256_text(source),
        "imports": sorted(imports),
        "functions": sorted(functions),
    }


def _text_plugin(preset: str, config: Mapping[str, Any]) -> str:
    shared = '''from __future__ import annotations

def _texts(inputs):
    return [str(item.get("text", "") if isinstance(item, dict) else item) for item in inputs]
'''
    if preset == "word_tfidf_logreg":
        body = f'''from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, {config['ngram_max']}), min_df={config['min_df']}, sublinear_tf=True)),
        ("model", LogisticRegression(C={config['c']!r}, max_iter=500, random_state=seed, n_jobs=threads)),
    ])
    model.fit(_texts(train_inputs), train_targets)
    return model
'''
    elif preset == "char_tfidf_logreg":
        body = f'''from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=({config['ngram_min']}, {config['ngram_max']}), min_df={config['min_df']}, sublinear_tf=True)),
        ("model", LogisticRegression(C={config['c']!r}, max_iter=500, random_state=seed, n_jobs=threads)),
    ])
    model.fit(_texts(train_inputs), train_targets)
    return model
'''
    elif preset == "word_char_tfidf_logreg":
        body = f'''from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

def fit_model(train_inputs, train_targets, *, seed, threads):
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, {config['word_max']}), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=({config['char_min']}, {config['char_max']}), min_df=1, sublinear_tf=True)),
    ])
    model = Pipeline([
        ("features", features),
        ("model", LogisticRegression(C={config['c']!r}, max_iter=500, random_state=seed, n_jobs=threads)),
    ])
    model.fit(_texts(train_inputs), train_targets)
    return model
'''
    elif preset == "word_tfidf_complement_nb":
        body = f'''from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, {config['ngram_max']}), min_df={config['min_df']}, sublinear_tf=True)),
        ("model", ComplementNB(alpha={config['alpha']!r})),
    ])
    model.fit(_texts(train_inputs), train_targets)
    return model
'''
    elif preset == "hashing_sgd_logloss":
        body = f'''from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("hash", HashingVectorizer(analyzer="word", ngram_range=(1, {config['ngram_max']}), n_features={config['n_features']}, alternate_sign=False, norm="l2")),
        ("model", SGDClassifier(loss="log_loss", alpha={config['alpha']!r}, max_iter=1000, tol=0.001, random_state=seed)),
    ])
    model.fit(_texts(train_inputs), train_targets)
    return model
'''
    else:
        raise CompilationError(f"unsupported text preset {preset!r}")
    predict = '''
def predict_model(model, inputs):
    rows = _texts(inputs)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(rows)
    return model.predict(rows)
'''
    return shared + body + predict


def _tabular_plugin(preset: str, config: Mapping[str, Any], target_kind: str) -> str:
    classifier = target_kind == "classification"
    imports = '''from __future__ import annotations
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
'''
    if preset in {"scaled_linear", "robust_linear"}:
        scaler_import = (
            "from sklearn.preprocessing import StandardScaler\n"
            if preset == "scaled_linear"
            else "from sklearn.preprocessing import RobustScaler\n"
        )
        model_import = (
            "from sklearn.linear_model import LogisticRegression\n"
            if classifier
            else "from sklearn.linear_model import Ridge\n"
        )
        scaler = "StandardScaler()" if preset == "scaled_linear" else "RobustScaler()"
        regularization = float(config["regularization"])
        estimator = (
            f"LogisticRegression(C={regularization!r}, max_iter=500, random_state=seed, n_jobs=threads)"
            if classifier
            else f"Ridge(alpha={regularization!r})"
        )
        body = f'''{scaler_import}{model_import}
def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", {scaler}),
        ("model", {estimator}),
    ])
    model.fit(np.asarray(train_inputs, dtype=float), train_targets)
    return model
'''
    elif preset == "hist_gradient_boosting":
        model_import = (
            "from sklearn.ensemble import HistGradientBoostingClassifier\n"
            if classifier
            else "from sklearn.ensemble import HistGradientBoostingRegressor\n"
        )
        cls = "HistGradientBoostingClassifier" if classifier else "HistGradientBoostingRegressor"
        body = f'''{model_import}
def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", {cls}(learning_rate={config['learning_rate']!r}, max_iter={config['max_iter']}, l2_regularization={config['l2']!r}, random_state=seed)),
    ])
    model.fit(np.asarray(train_inputs, dtype=float), train_targets)
    return model
'''
    elif preset in {"random_forest", "extra_trees"}:
        cls = (
            ("RandomForestClassifier" if classifier else "RandomForestRegressor")
            if preset == "random_forest"
            else ("ExtraTreesClassifier" if classifier else "ExtraTreesRegressor")
        )
        model_import = f"from sklearn.ensemble import {cls}\n"
        max_depth = "None" if config["max_depth"] == 0 else str(config["max_depth"])
        body = f'''{model_import}
def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", {cls}(n_estimators={config['n_estimators']}, max_depth={max_depth}, min_samples_leaf={config['min_samples_leaf']}, random_state=seed, n_jobs=threads)),
    ])
    model.fit(np.asarray(train_inputs, dtype=float), train_targets)
    return model
'''
    else:
        raise CompilationError(f"unsupported tabular preset {preset!r}")
    predict = '''
def predict_model(model, inputs):
    matrix = np.asarray(inputs, dtype=float)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(matrix)
    return model.predict(matrix)
'''
    return imports + body + predict


def _image_feature_plugin(preset: str, config: Mapping[str, Any]) -> str:
    header = '''from __future__ import annotations
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def _features(inputs, mode):
    array = np.asarray(inputs, dtype=float)
    if array.ndim < 2:
        raise ValueError("image inputs require a leading sample dimension")
    flat = array.reshape(array.shape[0], -1)
    if mode == "flat":
        return flat
    if array.ndim == 2:
        return flat
    axes = (1, 2) if array.ndim == 3 else tuple(range(1, array.ndim - 1))
    mean = np.mean(array, axis=axes).reshape(array.shape[0], -1)
    std = np.std(array, axis=axes).reshape(array.shape[0], -1)
    minimum = np.min(array, axis=axes).reshape(array.shape[0], -1)
    maximum = np.max(array, axis=axes).reshape(array.shape[0], -1)
    return np.concatenate([mean, std, minimum, maximum], axis=1)
'''
    mode = "pooled" if preset == "pooled_logreg" else "flat"
    if preset in {"flat_logreg", "pooled_logreg"}:
        body = f'''from sklearn.linear_model import LogisticRegression

def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C={config['c']!r}, max_iter=500, random_state=seed, n_jobs=threads)),
    ])
    model.fit(_features(train_inputs, "{mode}"), train_targets)
    return ("{mode}", model)
'''
    elif preset == "flat_sgd_logloss":
        body = f'''from sklearn.linear_model import SGDClassifier

def fit_model(train_inputs, train_targets, *, seed, threads):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", SGDClassifier(loss="log_loss", alpha={config['alpha']!r}, max_iter=1000, tol=0.001, random_state=seed)),
    ])
    model.fit(_features(train_inputs, "flat"), train_targets)
    return ("flat", model)
'''
    elif preset in {"random_forest_pixels", "extra_trees_pixels"}:
        cls = "RandomForestClassifier" if preset == "random_forest_pixels" else "ExtraTreesClassifier"
        max_depth = "None" if config["max_depth"] == 0 else str(config["max_depth"])
        body = f'''from sklearn.ensemble import {cls}

def fit_model(train_inputs, train_targets, *, seed, threads):
    model = {cls}(n_estimators={config['n_estimators']}, max_depth={max_depth}, random_state=seed, n_jobs=threads)
    model.fit(_features(train_inputs, "flat"), train_targets)
    return ("flat", model)
'''
    else:
        raise CompilationError(f"unsupported image-feature preset {preset!r}")
    predict = '''
def predict_model(model_bundle, inputs):
    mode, model = model_bundle
    features = _features(inputs, mode)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)
    return model.predict(features)
'''
    return header + body + predict


def _denoising_plugin(preset: str, config: Mapping[str, Any]) -> str:
    header = '''from __future__ import annotations
import numpy as np
'''
    if preset == "identity_denoiser":
        implementation = '''
def _denoise(image, config):
    return np.asarray(image, dtype=float).copy()
'''
    elif preset == "median_filter":
        implementation = f'''from scipy.ndimage import median_filter

def _denoise(image, config):
    return median_filter(np.asarray(image, dtype=float), size={config['size']}, mode="reflect")
'''
    elif preset == "gaussian_filter":
        implementation = f'''from scipy.ndimage import gaussian_filter

def _denoise(image, config):
    return gaussian_filter(np.asarray(image, dtype=float), sigma={config['sigma']!r}, mode="reflect")
'''
    elif preset == "uniform_filter":
        implementation = f'''from scipy.ndimage import uniform_filter

def _denoise(image, config):
    return uniform_filter(np.asarray(image, dtype=float), size={config['size']}, mode="reflect")
'''
    elif preset == "wiener_filter":
        implementation = f'''from scipy.signal import wiener

def _denoise(image, config):
    return np.asarray(wiener(np.asarray(image, dtype=float), mysize={config['size']}), dtype=float)
'''
    else:
        raise CompilationError(f"unsupported denoising preset {preset!r}")
    footer = f'''
def fit_model(train_inputs, train_targets, *, seed, threads):
    return {{"preset": "{preset}", "config": {canonical_json(dict(config))}}}

def predict_model(model, inputs):
    return np.stack([_denoise(image, model["config"]) for image in inputs], axis=0)
'''
    return header + implementation + footer


def _token_plugin(preset: str, config: Mapping[str, Any]) -> str:
    header = '''from __future__ import annotations
import re
import unicodedata
from collections import Counter

def _token(value):
    return unicodedata.normalize("NFKC", str(value)).strip()

def _numeric(value):
    text = _token(value)
    if re.fullmatch(r"[+-]?[0-9]+", text):
        return str(int(text))
    if re.fullmatch(r"[+-]?[0-9]+[.][0-9]+", text):
        return str(float(text))
    return None
'''
    if preset in {"frequency_dictionary", "hybrid_dictionary_rules"}:
        fit = f'''
def fit_model(train_inputs, train_targets, *, seed, threads):
    counts = {{}}
    for source, target in zip(train_inputs, train_targets):
        key = _token(source)
        counts.setdefault(key, Counter())[str(target)] += 1
    mapping = {{}}
    for key in sorted(counts):
        total = sum(counts[key].values())
        if total >= {config['min_count']}:
            mapping[key] = sorted(counts[key].items(), key=lambda item: (-item[1], item[0]))[0][0]
    return mapping
'''
    else:
        fit = '''
def fit_model(train_inputs, train_targets, *, seed, threads):
    return {}
'''
    if preset == "identity_tokens":
        normalize = '''
def _normalize(value, mapping):
    return _token(value)
'''
    elif preset == "lowercase_tokens":
        normalize = '''
def _normalize(value, mapping):
    return _token(value).casefold()
'''
    elif preset == "frequency_dictionary":
        normalize = '''
def _normalize(value, mapping):
    text = _token(value)
    return mapping.get(text, text)
'''
    elif preset == "numeric_rules":
        normalize = '''
def _normalize(value, mapping):
    text = _token(value)
    numeric = _numeric(text)
    return numeric if numeric is not None else text
'''
    elif preset == "hybrid_dictionary_rules":
        normalize = '''
def _normalize(value, mapping):
    text = _token(value)
    if text in mapping:
        return mapping[text]
    numeric = _numeric(text)
    return numeric if numeric is not None else text.casefold()
'''
    else:
        raise CompilationError(f"unsupported token-normalization preset {preset!r}")
    footer = '''
def predict_model(model, inputs):
    return [_normalize(value, model) for value in inputs]
'''
    return header + fit + normalize + footer


_INFERENCE_SOURCE = '''from __future__ import annotations

def run_inference(model, inputs, predict_fn):
    if not callable(predict_fn):
        raise TypeError("predict_fn must be the compiled plugin's predict_model function")
    return predict_fn(model, inputs)
'''

_SUBMISSION_SOURCE = '''from __future__ import annotations
import numpy as np

def build_submission(ids, predictions, *, id_column="id", prediction_columns=None):
    identifiers = [str(value) for value in ids]
    values = np.asarray(predictions)
    if values.ndim == 0 or values.shape[0] != len(identifiers):
        raise ValueError("predictions must have one leading row per id")
    matrix = values.reshape(values.shape[0], -1)
    if prediction_columns is None:
        prediction_columns = ["prediction"] if matrix.shape[1] == 1 else ["prediction_" + str(index) for index in range(matrix.shape[1])]
    if len(prediction_columns) != matrix.shape[1]:
        raise ValueError("prediction column count does not match prediction width")
    columns = [str(id_column)] + [str(value) for value in prediction_columns]
    rows = []
    for row_index, identifier in enumerate(identifiers):
        rows.append([identifier] + [value.item() if hasattr(value, "item") else value for value in matrix[row_index]])
    return {"columns": columns, "rows": rows}
'''


def compile_candidate(plan: AOpenPlan, candidate_id: str, tuning_rung: int = 0) -> CompiledCandidate:
    """Compile one preset; no model-provided source or hyperparameters are accepted."""

    if not isinstance(plan, AOpenPlan):
        raise CompilationError("compile_candidate requires a validated AOpenPlan")
    matches = [candidate for candidate in plan.candidates if candidate.candidate_id == candidate_id]
    if len(matches) != 1:
        raise CompilationError(f"unknown candidate_id {candidate_id!r}")
    candidate = matches[0]
    ladder = _TUNING_LADDERS.get(candidate.preset)
    if ladder is None:
        raise CompilationError(f"unknown preset {candidate.preset!r}")
    if isinstance(tuning_rung, bool) or not isinstance(tuning_rung, int) or not 0 <= tuning_rung < len(ladder):
        raise CompilationError("tuning_rung is outside the frozen ladder")
    config = copy.deepcopy(ladder[tuning_rung])
    family = plan.task.modality_family
    if family == "text_classification":
        plugin_source = _text_plugin(candidate.preset, config)
    elif family == "tabular":
        plugin_source = _tabular_plugin(candidate.preset, config, plan.task.target_kind)
    elif family == "image_feature_classification":
        plugin_source = _image_feature_plugin(candidate.preset, config)
    elif family == "image_denoising":
        plugin_source = _denoising_plugin(candidate.preset, config)
    elif family == "token_normalization":
        plugin_source = _token_plugin(candidate.preset, config)
    else:
        raise CompilationError(f"unsupported modality family {family!r}")
    for source, required in (
        (plugin_source, {"fit_model", "predict_model"}),
        (_INFERENCE_SOURCE, {"run_inference"}),
        (_SUBMISSION_SOURCE, {"build_submission"}),
    ):
        audit = audit_generated_source(source)
        missing = required - set(audit["functions"])
        if missing:
            raise CompilationError(f"generated artifact lacks functions {sorted(missing)}")
    return CompiledCandidate(
        candidate_id=candidate.candidate_id,
        preset=candidate.preset,
        tuning_rung=tuning_rung,
        tuning_config_json=canonical_json(config),
        plugin_source=plugin_source,
        inference_source=_INFERENCE_SOURCE,
        submission_source=_SUBMISSION_SOURCE,
    )


def compile_plan(plan: AOpenPlan) -> tuple[CompiledCandidate, ...]:
    """Compile the anchor and all four alternatives at the first frozen rung."""

    return tuple(compile_candidate(plan, candidate.candidate_id, 0) for candidate in plan.candidates)


def _validate_sha256(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise AOpenError(f"{name} must be a lowercase SHA-256 or null")
    return value


def build_algorithm_manifest(
    plan: AOpenPlan,
    compiled: CompiledCandidate,
    *,
    tuning_history: Sequence[Mapping[str, Any]],
    oof_predictions: Any,
    request_sha256: str | None = None,
    checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a self-identifying manifest without overstating product provenance."""

    if not isinstance(plan, AOpenPlan) or not isinstance(compiled, CompiledCandidate):
        raise AOpenError("manifest inputs must be validated and compiled objects")
    candidate = next(
        (item for item in plan.candidates if item.candidate_id == compiled.candidate_id), None
    )
    if candidate is None or candidate.preset != compiled.preset:
        raise AOpenError("compiled candidate is not bound to the supplied plan")
    expected_compilation = compile_candidate(
        plan, compiled.candidate_id, compiled.tuning_rung
    )
    if compiled != expected_compilation:
        raise AOpenError("compiled artifacts differ from the deterministic allowlisted compiler")
    history = [copy.deepcopy(dict(item)) for item in tuning_history]
    history_json = canonical_json(history)
    oof_json = canonical_json(oof_predictions)
    request_hash = _validate_sha256(request_sha256, "request_sha256")
    checkpoint_hash = _validate_sha256(checkpoint_sha256, "checkpoint_sha256")
    body: dict[str, Any] = {
        "schema_version": MANIFEST_VERSION,
        "producer": {
            "id": PRODUCER_ID,
            "identity": PRODUCER_IDENTITY,
            "model": MODEL,
            "official_aibuildai_product": False,
        },
        "task": {
            "task_id": plan.task.task_id,
            "modality_family": plan.task.modality_family,
            "target_kind": plan.task.target_kind,
            "metric": plan.task.metric,
            "metric_direction": plan.task.metric_direction,
        },
        "agent_seed": plan.agent_seed,
        "candidate": {
            "candidate_id": compiled.candidate_id,
            "preset": compiled.preset,
            "tuning_rung": compiled.tuning_rung,
            "tuning_config": compiled.tuning_config,
        },
        "compiler": {
            "grammar_version": COMPILER_GRAMMAR_VERSION,
            "arbitrary_model_code_accepted": False,
        },
        "hashes": {
            "plan_sha256": plan.sha256,
            "request_sha256": request_hash,
            "plugin_py_sha256": compiled.artifact_hashes["plugin_py"],
            "inference_py_sha256": compiled.artifact_hashes["inference_py"],
            "submission_py_sha256": compiled.artifact_hashes["submission_py"],
            "tuning_history_sha256": sha256_text(history_json),
            "oof_predictions_sha256": sha256_text(oof_json),
            "checkpoint_sha256": checkpoint_hash,
        },
        "entry_points": {
            "training": "plugin.py:fit_model",
            "prediction": "plugin.py:predict_model",
            "inference": "inference.py:run_inference",
            "submission": "submission.py:build_submission",
        },
        "counts": {
            "tuning_events": len(history),
            "oof_prediction_rows": len(oof_predictions) if hasattr(oof_predictions, "__len__") else 0,
        },
    }
    body["manifest_id"] = "sha256:" + sha256_json(body)
    return body


def finalize_candidate(
    plan: AOpenPlan,
    compiled: CompiledCandidate,
    *,
    tuning_history: Sequence[Mapping[str, Any]],
    oof_predictions: Any,
    request_sha256: str | None = None,
    checkpoint_sha256: str | None = None,
) -> FinalizedCandidate:
    history_json = canonical_json([dict(item) for item in tuning_history])
    oof_json = canonical_json(oof_predictions)
    manifest = build_algorithm_manifest(
        plan,
        compiled,
        tuning_history=tuning_history,
        oof_predictions=oof_predictions,
        request_sha256=request_sha256,
        checkpoint_sha256=checkpoint_sha256,
    )
    return FinalizedCandidate(
        compiled=compiled,
        manifest_json=canonical_json(manifest),
        tuning_history_json=history_json,
        oof_predictions_json=oof_json,
    )


def describe_allowlist() -> dict[str, Any]:
    """Public, hashable compiler contract for preregistration."""

    return {
        "schema_version": SCHEMA_VERSION,
        "compiler_grammar_version": COMPILER_GRAMMAR_VERSION,
        "producer_id": PRODUCER_ID,
        "producer_identity": PRODUCER_IDENTITY,
        "agent_seeds": list(AGENT_SEEDS),
        "modality_targets": {
            family: sorted(targets) for family, targets in _COMPATIBLE_TARGETS.items()
        },
        "presets": {family: list(presets) for family, presets in _PRESETS.items()},
        "tuning_ladders": copy.deepcopy(_TUNING_LADDERS),
        "allowed_imports": sorted(_ALLOWED_IMPORTS),
    }
