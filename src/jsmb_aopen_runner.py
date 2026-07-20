#!/usr/bin/env python3
"""Atomic public-validation profile runner for constrained A-open plans.

The runner accepts no datasets, labels, graders, or private-score interface.  Its
only scoring seam is an injected ``public_evaluator`` which receives a compiled
allowlisted candidate and public-validation metadata.  Every frozen tuning rung
is purchased exactly once unless a hash-validated work journal proves it already
completed before a kill/resume event.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from benchmarks.jsmb_v1.jsmb import AlgorithmManifest

try:
    from .jsmb_aopen import (
        AGENT_SEEDS,
        AOpenPlan,
        CompiledCandidate,
        TaskContext,
        build_designer_request,
        build_manager_request,
        canonical_json,
        compile_candidate,
        describe_allowlist,
        deterministic_designer_payload,
        deterministic_manager_payload,
        parse_designer_response,
        parse_manager_response,
        run_mock_planning,
        sha256_json,
        sha256_text,
        tuning_ladder,
    )
except ImportError:
    from jsmb_aopen import (
        AGENT_SEEDS,
        AOpenPlan,
        CompiledCandidate,
        TaskContext,
        build_designer_request,
        build_manager_request,
        canonical_json,
        compile_candidate,
        describe_allowlist,
        deterministic_designer_payload,
        deterministic_manager_payload,
        parse_designer_response,
        parse_manager_response,
        run_mock_planning,
        sha256_json,
        sha256_text,
        tuning_ladder,
    )


RUNNER_VERSION = "jsmb-aopen-profile-runner-v1"
WORK_STATE_VERSION = "jsmb-aopen-work-state-v1"
BUNDLE_VERSION = "jsmb-aopen-artifact-bundle-v1"
PLANNER_MODES = ("manager_designer", "deterministic_mock")
REQUIRED_COST_FIELDS = ("process_cpu_s", "wall_s", "max_rss_mb", "gpu_s")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_PRIVATE_KEYS = frozenset(
    {
        "ground_truth",
        "ground_truth_rows",
        "private_labels",
        "private_score",
        "test_labels",
        "y_private",
        "y_test",
    }
)


class ProfileRunnerError(RuntimeError):
    """The A-open public profile could not be completed safely."""


class ResumeDriftError(ProfileRunnerError):
    """Existing work or output differs from the current scientific invocation."""


class NoSuccessfulCandidateError(ProfileRunnerError):
    """Every candidate/rung evaluation failed public validation."""


class ProfileFinalizationError(ProfileRunnerError):
    """The injected final refit failed or returned an invalid result."""


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ProfileRunnerError(f"{name} must be a lowercase SHA-256")
    return value


def _require_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise ProfileRunnerError(f"{name} must be a bounded safe identifier")
    return value


def _reject_private_keys(value: Any, path: str = "artifact") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if normalized in _PRIVATE_KEYS or normalized.startswith("private_label"):
                raise ProfileRunnerError(f"private-label-shaped field is forbidden at {path}")
            _reject_private_keys(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_private_keys(item, f"{path}[{index}]")


def _normalize_costs(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(REQUIRED_COST_FIELDS):
        raise ProfileRunnerError(
            f"costs must contain exactly {list(REQUIRED_COST_FIELDS)}"
        )
    output: dict[str, float] = {}
    for name in REQUIRED_COST_FIELDS:
        item = value[name]
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            or float(item) < 0
        ):
            raise ProfileRunnerError(f"cost {name} must be finite and nonnegative")
        output[name] = float(item)
    return output


def _zero_costs() -> dict[str, float]:
    return {name: 0.0 for name in REQUIRED_COST_FIELDS}


@dataclass(frozen=True)
class PublicEvaluation:
    """One public-validation outcome; private labels cannot enter this schema."""

    status: str
    metric_value: float | None
    oof_predictions_json: str | None
    costs_json: str
    failure_code: str | None

    @classmethod
    def success(
        cls,
        *,
        metric_value: float,
        oof_predictions: Any,
        costs: Mapping[str, Any],
    ) -> "PublicEvaluation":
        if (
            isinstance(metric_value, bool)
            or not isinstance(metric_value, (int, float))
            or not math.isfinite(float(metric_value))
        ):
            raise ProfileRunnerError("public metric must be finite")
        _reject_private_keys(oof_predictions, "oof_predictions")
        oof_json = canonical_json(oof_predictions)
        return cls(
            status="complete",
            metric_value=float(metric_value),
            oof_predictions_json=oof_json,
            costs_json=canonical_json(_normalize_costs(costs)),
            failure_code=None,
        )

    @classmethod
    def failure(
        cls,
        *,
        failure_code: str,
        costs: Mapping[str, Any],
    ) -> "PublicEvaluation":
        return cls(
            status="failed",
            metric_value=None,
            oof_predictions_json=None,
            costs_json=canonical_json(_normalize_costs(costs)),
            failure_code=_require_identifier(failure_code, "failure_code"),
        )

    @property
    def costs(self) -> dict[str, float]:
        return json.loads(self.costs_json)

    @property
    def oof_predictions(self) -> Any:
        return None if self.oof_predictions_json is None else json.loads(self.oof_predictions_json)


@dataclass(frozen=True)
class PublicEvaluationRequest:
    task: TaskContext
    agent_seed: int
    evaluation_index: int
    candidate: CompiledCandidate
    evaluation_scope: str = "public_validation_only"


@dataclass(frozen=True)
class FinalizationRequest:
    task: TaskContext
    agent_seed: int
    selected_evaluation_index: int
    selected_candidate: CompiledCandidate
    selected_public_evaluation: PublicEvaluation
    evaluation_scope: str = "public_training_and_validation_only"


@dataclass(frozen=True)
class FinalizationResult:
    """Result of refitting the selected preset on the allowed public partition."""

    oof_predictions_json: str
    costs_json: str
    checkpoint_bytes: bytes | None = None

    @classmethod
    def create(
        cls,
        *,
        oof_predictions: Any,
        costs: Mapping[str, Any],
        checkpoint_bytes: bytes | None = None,
    ) -> "FinalizationResult":
        _reject_private_keys(oof_predictions, "final_oof_predictions")
        if checkpoint_bytes is not None and not isinstance(checkpoint_bytes, bytes):
            raise ProfileRunnerError("checkpoint_bytes must be immutable bytes or null")
        return cls(
            oof_predictions_json=canonical_json(oof_predictions),
            costs_json=canonical_json(_normalize_costs(costs)),
            checkpoint_bytes=checkpoint_bytes,
        )

    @property
    def oof_predictions(self) -> Any:
        return json.loads(self.oof_predictions_json)

    @property
    def costs(self) -> dict[str, float]:
        return json.loads(self.costs_json)


@dataclass(frozen=True)
class ProfileRunResult:
    output_dir: Path
    algorithm_manifest: AlgorithmManifest
    selected_candidate_id: str
    selected_tuning_rung: int
    evaluation_count: int
    failed_evaluation_count: int
    resumed: bool


def _planner_protocol_sha256() -> str:
    return sha256_json(
        {
            "runner_version": RUNNER_VERSION,
            "manager_request": build_manager_request(
                TaskContext(
                    "protocol-probe",
                    "text_classification",
                    "classification",
                    "log_loss",
                    "minimize",
                ),
                0,
            )["response_format"],
            "designer_payload_fields": sorted(
                deterministic_designer_payload(
                    TaskContext(
                        "protocol-probe",
                        "text_classification",
                        "classification",
                        "log_loss",
                        "minimize",
                    ),
                    parse_manager_response(
                        deterministic_manager_payload(
                            TaskContext(
                                "protocol-probe",
                                "text_classification",
                                "classification",
                                "log_loss",
                                "minimize",
                            ),
                            0,
                        )
                    ),
                )
            ),
        }
    )


def _invocation(
    task: TaskContext,
    agent_seed: int,
    *,
    planner_mode: str,
    evaluator_sha256: str,
    finalizer_sha256: str,
) -> dict[str, Any]:
    if planner_mode not in PLANNER_MODES:
        raise ProfileRunnerError(f"planner_mode must be one of {PLANNER_MODES}")
    if agent_seed not in AGENT_SEEDS:
        raise ProfileRunnerError("agent_seed must be 0, 1, or 2")
    return {
        "runner_version": RUNNER_VERSION,
        "task": task.to_dict(),
        "agent_seed": agent_seed,
        "planner_mode": planner_mode,
        "planner_protocol_sha256": _planner_protocol_sha256(),
        "compiler_allowlist_sha256": sha256_json(describe_allowlist()),
        "evaluator_sha256": _require_sha256(evaluator_sha256, "evaluator_sha256"),
        "finalizer_sha256": _require_sha256(finalizer_sha256, "finalizer_sha256"),
        "selection_rule": "metric_direction_then_evaluation_index",
        "evaluation_scope": "public_validation_only",
    }


def _call_transport(transport: Any, request: Mapping[str, Any]) -> Any:
    if transport is None:
        raise ProfileRunnerError("manager_designer mode requires an injected planner transport")
    complete = getattr(transport, "complete", None)
    if callable(complete):
        return complete(request)
    if callable(transport):
        return transport(request)
    raise ProfileRunnerError("planner transport must be callable or expose complete(request)")


def _create_plan(
    task: TaskContext,
    agent_seed: int,
    planner_mode: str,
    planner_transport: Any,
) -> AOpenPlan:
    if planner_mode == "deterministic_mock":
        if planner_transport is not None:
            raise ProfileRunnerError(
                "deterministic_mock mode forbids a planner transport to prevent accidental calls"
            )
        return run_mock_planning(task, agent_seed)
    if planner_mode != "manager_designer":
        raise ProfileRunnerError(f"unsupported planner_mode {planner_mode!r}")
    manager_request = build_manager_request(task, agent_seed)
    manager = parse_manager_response(
        _call_transport(planner_transport, manager_request),
        expected_task=task,
        expected_seed=agent_seed,
    )
    designer_request = build_designer_request(task, manager, agent_seed)
    return parse_designer_response(
        _call_transport(planner_transport, designer_request),
        expected_task=task,
        expected_manager=manager,
    )


def _expected_cells(plan: AOpenPlan) -> list[tuple[str, int]]:
    if len(plan.candidates) != 5:
        raise ProfileRunnerError("A-open plan must contain exactly five candidates")
    cells: list[tuple[str, int]] = []
    for candidate in plan.candidates:
        for rung in range(len(tuning_ladder(candidate.preset))):
            cells.append((candidate.candidate_id, rung))
    return cells


def _evaluation_record(
    request: PublicEvaluationRequest,
    result: PublicEvaluation,
) -> dict[str, Any]:
    oof_hash = (
        None
        if result.oof_predictions_json is None
        else sha256_text(result.oof_predictions_json)
    )
    return {
        "evaluation_index": request.evaluation_index,
        "candidate_id": request.candidate.candidate_id,
        "preset": request.candidate.preset,
        "tuning_rung": request.candidate.tuning_rung,
        "tuning_config": request.candidate.tuning_config,
        "plugin_sha256": request.candidate.artifact_hashes["plugin_py"],
        "status": result.status,
        "metric_value": result.metric_value,
        "oof_predictions": result.oof_predictions,
        "oof_predictions_sha256": oof_hash,
        "costs": result.costs,
        "failure_code": result.failure_code,
        "evaluation_scope": request.evaluation_scope,
    }


def _safe_evaluate(
    evaluator: Callable[[PublicEvaluationRequest], PublicEvaluation],
    request: PublicEvaluationRequest,
) -> PublicEvaluation:
    try:
        result = evaluator(request)
        if not isinstance(result, PublicEvaluation):
            raise ProfileRunnerError("public evaluator returned an unsupported result type")
        if result.status not in {"complete", "failed"}:
            raise ProfileRunnerError("public evaluator status is invalid")
        if result.status == "complete":
            if result.metric_value is None or result.oof_predictions_json is None or result.failure_code is not None:
                raise ProfileRunnerError("complete public evaluation is internally inconsistent")
            _reject_private_keys(result.oof_predictions, "public_evaluator_oof")
            if canonical_json(result.oof_predictions) != result.oof_predictions_json:
                raise ProfileRunnerError("public evaluator OOF encoding is noncanonical")
        else:
            if result.metric_value is not None or result.oof_predictions_json is not None or result.failure_code is None:
                raise ProfileRunnerError("failed public evaluation is internally inconsistent")
        _normalize_costs(result.costs)
        return result
    except Exception as exc:
        failure_class = re.sub(r"[^A-Za-z0-9_.:-]", "_", type(exc).__name__)[:80]
        return PublicEvaluation.failure(
            failure_code="evaluator_exception." + (failure_class or "Exception"),
            costs=_zero_costs(),
        )


def _select_record(records: Sequence[Mapping[str, Any]], direction: str) -> dict[str, Any]:
    complete = [record for record in records if record.get("status") == "complete"]
    if not complete:
        raise NoSuccessfulCandidateError("all frozen A-open candidate/rung evaluations failed")
    if direction == "maximize":
        return copy.deepcopy(
            min(complete, key=lambda record: (-float(record["metric_value"]), int(record["evaluation_index"])))
        )
    if direction == "minimize":
        return copy.deepcopy(
            min(complete, key=lambda record: (float(record["metric_value"]), int(record["evaluation_index"])))
        )
    raise ProfileRunnerError("task metric direction is invalid")


def _state_hash(state: Mapping[str, Any]) -> str:
    return sha256_json({key: value for key, value in state.items() if key != "state_sha256"})


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix="." + path.name + ".",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_state(path: Path, state: Mapping[str, Any]) -> None:
    value = copy.deepcopy(dict(state))
    value["state_sha256"] = _state_hash(value)
    _atomic_write(path, (canonical_json(value) + "\n").encode("utf-8"))


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResumeDriftError(f"{label} is absent or invalid") from exc
    if not isinstance(value, dict):
        raise ResumeDriftError(f"{label} must be a JSON object")
    return value


_STATE_FIELDS = {
    "schema_version",
    "runner_version",
    "invocation",
    "invocation_sha256",
    "plan",
    "evaluations",
    "finalization_attempts",
    "finalization",
    "state_sha256",
}


def _validate_state(
    value: Mapping[str, Any],
    *,
    invocation: Mapping[str, Any],
    task: TaskContext,
    agent_seed: int,
) -> tuple[AOpenPlan, list[dict[str, Any]]]:
    if set(value) != _STATE_FIELDS:
        raise ResumeDriftError("work-state fields changed")
    if value.get("schema_version") != WORK_STATE_VERSION or value.get("runner_version") != RUNNER_VERSION:
        raise ResumeDriftError("work-state version changed")
    if value.get("state_sha256") != _state_hash(value):
        raise ResumeDriftError("work-state content hash mismatch")
    if value.get("invocation") != invocation or value.get("invocation_sha256") != sha256_json(invocation):
        raise ResumeDriftError("scientific invocation drifted since the saved work state")
    try:
        plan = parse_designer_response(value.get("plan"), expected_task=task)
    except Exception as exc:
        raise ResumeDriftError("saved A-open plan is invalid") from exc
    if plan.agent_seed != agent_seed:
        raise ResumeDriftError("saved A-open plan seed changed")
    expected = _expected_cells(plan)
    raw_records = value.get("evaluations")
    if not isinstance(raw_records, list) or len(raw_records) > len(expected):
        raise ResumeDriftError("saved evaluation prefix is invalid")
    records: list[dict[str, Any]] = []
    required = {
        "evaluation_index",
        "candidate_id",
        "preset",
        "tuning_rung",
        "tuning_config",
        "plugin_sha256",
        "status",
        "metric_value",
        "oof_predictions",
        "oof_predictions_sha256",
        "costs",
        "failure_code",
        "evaluation_scope",
    }
    for index, raw in enumerate(raw_records):
        if not isinstance(raw, Mapping) or set(raw) != required:
            raise ResumeDriftError("saved evaluation record fields changed")
        candidate_id, rung = expected[index]
        compiled = compile_candidate(plan, candidate_id, rung)
        if (
            raw.get("evaluation_index") != index
            or raw.get("candidate_id") != candidate_id
            or raw.get("preset") != compiled.preset
            or raw.get("tuning_rung") != rung
            or raw.get("tuning_config") != compiled.tuning_config
            or raw.get("plugin_sha256") != compiled.artifact_hashes["plugin_py"]
            or raw.get("evaluation_scope") != "public_validation_only"
        ):
            raise ResumeDriftError("saved evaluation no longer matches the frozen compiler")
        try:
            _normalize_costs(raw.get("costs"))
            if raw.get("status") == "complete":
                metric = raw.get("metric_value")
                if (
                    isinstance(metric, bool)
                    or not isinstance(metric, (int, float))
                    or not math.isfinite(float(metric))
                    or raw.get("failure_code") is not None
                ):
                    raise ProfileRunnerError("invalid completed record")
                _reject_private_keys(raw.get("oof_predictions"), "saved_oof_predictions")
                expected_oof_hash = sha256_text(canonical_json(raw.get("oof_predictions")))
                if raw.get("oof_predictions_sha256") != expected_oof_hash:
                    raise ProfileRunnerError("saved OOF hash mismatch")
            elif raw.get("status") == "failed":
                if (
                    raw.get("metric_value") is not None
                    or raw.get("oof_predictions") is not None
                    or raw.get("oof_predictions_sha256") is not None
                ):
                    raise ProfileRunnerError("invalid failed record")
                _require_identifier(raw.get("failure_code"), "failure_code")
            else:
                raise ProfileRunnerError("invalid saved status")
        except Exception as exc:
            raise ResumeDriftError("saved evaluation result is invalid") from exc
        records.append(copy.deepcopy(dict(raw)))
    attempts = value.get("finalization_attempts")
    if not isinstance(attempts, list):
        raise ResumeDriftError("finalization attempts must be a list")
    for attempt_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping) or set(attempt) != {
            "attempt_index",
            "status",
            "failure_code",
            "costs",
        }:
            raise ResumeDriftError("finalization attempt record fields changed")
        if attempt.get("attempt_index") != attempt_index:
            raise ResumeDriftError("finalization attempt order changed")
        _normalize_costs(attempt.get("costs"))
        if attempt.get("status") not in {"complete", "failed"}:
            raise ResumeDriftError("finalization attempt status is invalid")
    finalization = value.get("finalization")
    if finalization is not None:
        if not isinstance(finalization, Mapping) or set(finalization) != {
            "selected_evaluation_index",
            "candidate_id",
            "preset",
            "tuning_rung",
            "oof_predictions",
            "oof_predictions_sha256",
            "checkpoint_base64",
            "checkpoint_sha256",
            "costs",
        }:
            raise ResumeDriftError("saved finalization fields changed")
        selected = _select_record(records, task.metric_direction)
        if (
            finalization.get("selected_evaluation_index") != selected["evaluation_index"]
            or finalization.get("candidate_id") != selected["candidate_id"]
            or finalization.get("preset") != selected["preset"]
            or finalization.get("tuning_rung") != selected["tuning_rung"]
        ):
            raise ResumeDriftError("saved finalization selection changed")
        _reject_private_keys(finalization.get("oof_predictions"), "saved_final_oof")
        if finalization.get("oof_predictions_sha256") != sha256_text(
            canonical_json(finalization.get("oof_predictions"))
        ):
            raise ResumeDriftError("saved final OOF hash mismatch")
        checkpoint_text = finalization.get("checkpoint_base64")
        checkpoint_hash = finalization.get("checkpoint_sha256")
        if checkpoint_text is None:
            if checkpoint_hash is not None:
                raise ResumeDriftError("checkpoint hash exists without checkpoint bytes")
        else:
            try:
                checkpoint = base64.b64decode(checkpoint_text, validate=True)
            except Exception as exc:
                raise ResumeDriftError("saved checkpoint encoding is invalid") from exc
            if checkpoint_hash != hashlib.sha256(checkpoint).hexdigest():
                raise ResumeDriftError("saved checkpoint hash mismatch")
        _normalize_costs(finalization.get("costs"))
    return plan, records


def _initial_state(invocation: Mapping[str, Any], plan: AOpenPlan) -> dict[str, Any]:
    return {
        "schema_version": WORK_STATE_VERSION,
        "runner_version": RUNNER_VERSION,
        "invocation": copy.deepcopy(dict(invocation)),
        "invocation_sha256": sha256_json(invocation),
        "plan": plan.to_dict(),
        "evaluations": [],
        "finalization_attempts": [],
        "finalization": None,
    }


def _capabilities(task: TaskContext, checkpoint: bytes | None) -> tuple[str, ...]:
    capabilities = {"cpu", "deterministic_compiler"}
    if task.target_kind == "classification":
        capabilities.add("predict_proba")
    if task.modality_family == "image_denoising":
        capabilities.add("image_to_image")
    if task.modality_family == "token_normalization":
        capabilities.add("seq2seq")
    if checkpoint is not None:
        capabilities.add("checkpoint")
    return tuple(sorted(capabilities))


def _file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _materialize_bundle(
    output_dir: Path,
    *,
    invocation: Mapping[str, Any],
    plan: AOpenPlan,
    records: Sequence[Mapping[str, Any]],
    finalization: Mapping[str, Any],
    finalization_attempts: Sequence[Mapping[str, Any]],
) -> AlgorithmManifest:
    selected = _select_record(records, plan.task.metric_direction)
    compiled = compile_candidate(
        plan,
        selected["candidate_id"],
        int(selected["tuning_rung"]),
    )
    checkpoint = (
        None
        if finalization["checkpoint_base64"] is None
        else base64.b64decode(finalization["checkpoint_base64"], validate=True)
    )
    plan_bytes = (canonical_json(plan.to_dict()) + "\n").encode("utf-8")
    plugin_bytes = compiled.plugin_source.encode("utf-8")
    inference_bytes = compiled.inference_source.encode("utf-8")
    submission_bytes = compiled.submission_source.encode("utf-8")
    public_history = [
        {key: copy.deepcopy(value) for key, value in record.items() if key != "oof_predictions"}
        for record in records
    ]
    tuning_bytes = (canonical_json(public_history) + "\n").encode("utf-8")
    oof_bytes = (canonical_json(finalization["oof_predictions"]) + "\n").encode("utf-8")
    config = {
        "schema_version": BUNDLE_VERSION,
        "runner_version": RUNNER_VERSION,
        "invocation": copy.deepcopy(dict(invocation)),
        "invocation_sha256": sha256_json(invocation),
        "evaluation_scope": "public_validation_only",
        "selected_evaluation_index": selected["evaluation_index"],
        "candidate_id": compiled.candidate_id,
        "preset": compiled.preset,
        "tuning_rung": compiled.tuning_rung,
        "tuning_config": compiled.tuning_config,
        "selection_rule": "metric_direction_then_evaluation_index",
        "finalization": {
            "scope": "public_training_and_validation_only",
            "costs": copy.deepcopy(finalization["costs"]),
            "checkpoint_present": checkpoint is not None,
            "attempts": copy.deepcopy(list(finalization_attempts)),
        },
        "artifact_source_hashes": dict(compiled.artifact_hashes),
    }
    config_bytes = (canonical_json(config) + "\n").encode("utf-8")
    manifest = AlgorithmManifest.create(
        task_id=plan.task.task_id,
        producer_identity="a_open",
        agent_seed=plan.agent_seed,
        plan_sha256=_file_sha256(plan_bytes),
        compiler_grammar_sha256=sha256_json(describe_allowlist()),
        code_sha256=_file_sha256(plugin_bytes),
        config_sha256=_file_sha256(config_bytes),
        tuning_history_sha256=_file_sha256(tuning_bytes),
        oof_predictions_sha256=_file_sha256(oof_bytes),
        inference_entrypoint="inference.py:run_inference",
        submission_entrypoint="submission.py:build_submission",
        checkpoint_sha256=None if checkpoint is None else _file_sha256(checkpoint),
        capabilities=_capabilities(plan.task, checkpoint),
    )
    manifest_bytes = (canonical_json(manifest.to_dict()) + "\n").encode("utf-8")
    artifacts: dict[str, bytes] = {
        "plan.json": plan_bytes,
        "plugin.py": plugin_bytes,
        "inference.py": inference_bytes,
        "submission.py": submission_bytes,
        "config.json": config_bytes,
        "tuning_history.json": tuning_bytes,
        "oof_predictions.json": oof_bytes,
        "algorithm_manifest.json": manifest_bytes,
    }
    if checkpoint is not None:
        artifacts["checkpoint.bin"] = checkpoint
    bundle_manifest = {
        "schema_version": BUNDLE_VERSION,
        "invocation_sha256": sha256_json(invocation),
        "algorithm_id": manifest.algorithm_id,
        "files": [
            {
                "path": name,
                "sha256": _file_sha256(data),
                "bytes": len(data),
            }
            for name, data in sorted(artifacts.items())
        ],
    }
    artifacts["bundle_manifest.json"] = (
        canonical_json(bundle_manifest) + "\n"
    ).encode("utf-8")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix="." + output_dir.name + ".staging.",
            dir=output_dir.parent,
        )
    )
    try:
        for name, data in artifacts.items():
            path = staging / name
            with path.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        try:
            os.rename(staging, output_dir)
        except OSError as exc:
            raise ResumeDriftError("output appeared concurrently during atomic commit") from exc
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


def _verify_bundle(
    output_dir: Path,
    *,
    invocation: Mapping[str, Any],
) -> ProfileRunResult:
    bundle = _load_json(output_dir / "bundle_manifest.json", "bundle manifest")
    if set(bundle) != {"schema_version", "invocation_sha256", "algorithm_id", "files"}:
        raise ResumeDriftError("bundle manifest fields changed")
    if bundle.get("schema_version") != BUNDLE_VERSION:
        raise ResumeDriftError("bundle version changed")
    if bundle.get("invocation_sha256") != sha256_json(invocation):
        raise ResumeDriftError("completed output belongs to a different invocation")
    files = bundle.get("files")
    if not isinstance(files, list) or not files:
        raise ResumeDriftError("bundle file list is invalid")
    expected_names: set[str] = {"bundle_manifest.json"}
    for entry in files:
        if not isinstance(entry, Mapping) or set(entry) != {"path", "sha256", "bytes"}:
            raise ResumeDriftError("bundle file entry is invalid")
        name = entry.get("path")
        if not isinstance(name, str) or Path(name).name != name or name.startswith("."):
            raise ResumeDriftError("bundle file path is unsafe")
        if name in expected_names:
            raise ResumeDriftError("bundle file path is duplicated")
        expected_names.add(name)
        path = output_dir / name
        if not path.is_file():
            raise ResumeDriftError(f"bundle artifact {name} is missing")
        data = path.read_bytes()
        if len(data) != entry.get("bytes") or _file_sha256(data) != entry.get("sha256"):
            raise ResumeDriftError(f"bundle artifact {name} changed")
    required_names = {
        "algorithm_manifest.json",
        "config.json",
        "inference.py",
        "oof_predictions.json",
        "plan.json",
        "plugin.py",
        "submission.py",
        "tuning_history.json",
    }
    listed_names = expected_names - {"bundle_manifest.json"}
    if not required_names <= listed_names or listed_names - required_names - {"checkpoint.bin"}:
        raise ResumeDriftError("bundle artifact set differs from the runner contract")
    actual_names = {path.name for path in output_dir.iterdir() if path.is_file()}
    if actual_names != expected_names or any(path.is_dir() for path in output_dir.iterdir()):
        raise ResumeDriftError("bundle contains unregistered files or directories")
    manifest_value = _load_json(output_dir / "algorithm_manifest.json", "algorithm manifest")
    try:
        manifest = AlgorithmManifest.from_dict(manifest_value)
    except Exception as exc:
        raise ResumeDriftError("JSMB AlgorithmManifest is invalid") from exc
    if manifest.algorithm_id != bundle.get("algorithm_id"):
        raise ResumeDriftError("algorithm id differs from bundle manifest")
    expected_artifact_hashes = {
        "plan_sha256": _file_sha256((output_dir / "plan.json").read_bytes()),
        "code_sha256": _file_sha256((output_dir / "plugin.py").read_bytes()),
        "config_sha256": _file_sha256((output_dir / "config.json").read_bytes()),
        "tuning_history_sha256": _file_sha256(
            (output_dir / "tuning_history.json").read_bytes()
        ),
        "oof_predictions_sha256": _file_sha256(
            (output_dir / "oof_predictions.json").read_bytes()
        ),
        "compiler_grammar_sha256": sha256_json(describe_allowlist()),
    }
    for field, expected_hash in expected_artifact_hashes.items():
        if getattr(manifest, field) != expected_hash:
            raise ResumeDriftError(f"AlgorithmManifest {field} is not artifact-bound")
    checkpoint_path = output_dir / "checkpoint.bin"
    expected_checkpoint = _file_sha256(checkpoint_path.read_bytes()) if checkpoint_path.is_file() else None
    if manifest.checkpoint_sha256 != expected_checkpoint:
        raise ResumeDriftError("AlgorithmManifest checkpoint hash is not artifact-bound")
    if manifest.producer_identity != "a_open":
        raise ResumeDriftError("AlgorithmManifest producer is not a_open")
    if (
        manifest.task_id != invocation["task"]["task_id"]
        or manifest.agent_seed != invocation["agent_seed"]
        or manifest.inference_entrypoint != "inference.py:run_inference"
        or manifest.submission_entrypoint != "submission.py:build_submission"
    ):
        raise ResumeDriftError("AlgorithmManifest identity or entrypoints drifted")
    config = _load_json(output_dir / "config.json", "profile config")
    if (
        config.get("invocation") != invocation
        or config.get("invocation_sha256") != sha256_json(invocation)
    ):
        raise ResumeDriftError("profile config invocation changed")
    tuning = json.loads((output_dir / "tuning_history.json").read_text(encoding="utf-8"))
    if not isinstance(tuning, list) or not tuning:
        raise ResumeDriftError("tuning history is invalid")
    failed = sum(record.get("status") == "failed" for record in tuning if isinstance(record, Mapping))
    return ProfileRunResult(
        output_dir=output_dir,
        algorithm_manifest=manifest,
        selected_candidate_id=config["candidate_id"],
        selected_tuning_rung=int(config["tuning_rung"]),
        evaluation_count=len(tuning),
        failed_evaluation_count=failed,
        resumed=True,
    )


def run_aopen_profile(
    task: TaskContext | Mapping[str, Any],
    agent_seed: int,
    output_dir: str | Path,
    *,
    public_evaluator: Callable[[PublicEvaluationRequest], PublicEvaluation],
    evaluator_sha256: str,
    finalizer: Callable[[FinalizationRequest], FinalizationResult],
    finalizer_sha256: str,
    planner_mode: str = "manager_designer",
    planner_transport: Any = None,
) -> ProfileRunResult:
    """Run or byte-exactly resume one task/agent-seed A-open profile."""

    context = task if isinstance(task, TaskContext) else TaskContext.from_mapping(task)
    if not callable(public_evaluator):
        raise ProfileRunnerError("public_evaluator must be callable")
    if not callable(finalizer):
        raise ProfileRunnerError("finalizer must be callable")
    invocation = _invocation(
        context,
        agent_seed,
        planner_mode=planner_mode,
        evaluator_sha256=evaluator_sha256,
        finalizer_sha256=finalizer_sha256,
    )
    output = Path(output_dir)
    if output.exists():
        if not output.is_dir():
            raise ResumeDriftError("completed output path is not a directory")
        return _verify_bundle(output, invocation=invocation)
    output.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output.parent / ("." + output.name + ".work")
    state_path = work_dir / "state.json"
    if work_dir.exists():
        if not work_dir.is_dir() or not state_path.is_file():
            raise ResumeDriftError("work directory exists without a valid state journal")
        state = _load_json(state_path, "work state")
        plan, records = _validate_state(
            state,
            invocation=invocation,
            task=context,
            agent_seed=agent_seed,
        )
    else:
        work_dir.mkdir()
        plan = _create_plan(context, agent_seed, planner_mode, planner_transport)
        state = _initial_state(invocation, plan)
        records = []
        _write_state(state_path, state)
    cells = _expected_cells(plan)
    for evaluation_index in range(len(records), len(cells)):
        candidate_id, rung = cells[evaluation_index]
        compiled = compile_candidate(plan, candidate_id, rung)
        request = PublicEvaluationRequest(
            task=context,
            agent_seed=agent_seed,
            evaluation_index=evaluation_index,
            candidate=compiled,
        )
        result = _safe_evaluate(public_evaluator, request)
        record = _evaluation_record(request, result)
        records.append(record)
        state["evaluations"] = copy.deepcopy(records)
        _write_state(state_path, state)
    selected = _select_record(records, context.metric_direction)
    compiled = compile_candidate(
        plan, selected["candidate_id"], int(selected["tuning_rung"])
    )
    finalization = state.get("finalization")
    if finalization is None:
        selected_result = PublicEvaluation.success(
            metric_value=float(selected["metric_value"]),
            oof_predictions=selected["oof_predictions"],
            costs=selected["costs"],
        )
        request = FinalizationRequest(
            task=context,
            agent_seed=agent_seed,
            selected_evaluation_index=int(selected["evaluation_index"]),
            selected_candidate=compiled,
            selected_public_evaluation=selected_result,
        )
        attempt_index = len(state["finalization_attempts"])
        try:
            finalized = finalizer(request)
            if not isinstance(finalized, FinalizationResult):
                raise ProfileRunnerError("finalizer returned an unsupported result type")
            _normalize_costs(finalized.costs)
            _reject_private_keys(finalized.oof_predictions, "finalizer_oof")
            if canonical_json(finalized.oof_predictions) != finalized.oof_predictions_json:
                raise ProfileRunnerError("finalizer OOF encoding is noncanonical")
            checkpoint = finalized.checkpoint_bytes
            checkpoint_base64 = (
                None if checkpoint is None else base64.b64encode(checkpoint).decode("ascii")
            )
            finalization = {
                "selected_evaluation_index": request.selected_evaluation_index,
                "candidate_id": compiled.candidate_id,
                "preset": compiled.preset,
                "tuning_rung": compiled.tuning_rung,
                "oof_predictions": finalized.oof_predictions,
                "oof_predictions_sha256": sha256_text(finalized.oof_predictions_json),
                "checkpoint_base64": checkpoint_base64,
                "checkpoint_sha256": None if checkpoint is None else hashlib.sha256(checkpoint).hexdigest(),
                "costs": finalized.costs,
            }
            state["finalization_attempts"].append(
                {
                    "attempt_index": attempt_index,
                    "status": "complete",
                    "failure_code": None,
                    "costs": finalized.costs,
                }
            )
            state["finalization"] = copy.deepcopy(finalization)
            _write_state(state_path, state)
        except Exception as exc:
            failure_class = re.sub(r"[^A-Za-z0-9_.:-]", "_", type(exc).__name__)[:80]
            state["finalization_attempts"].append(
                {
                    "attempt_index": attempt_index,
                    "status": "failed",
                    "failure_code": "finalizer_exception." + (failure_class or "Exception"),
                    "costs": _zero_costs(),
                }
            )
            _write_state(state_path, state)
            raise ProfileFinalizationError("public final refit failed; work journal retained") from None
    manifest = _materialize_bundle(
        output,
        invocation=invocation,
        plan=plan,
        records=records,
        finalization=finalization,
        finalization_attempts=state["finalization_attempts"],
    )
    shutil.rmtree(work_dir)
    return ProfileRunResult(
        output_dir=output,
        algorithm_manifest=manifest,
        selected_candidate_id=selected["candidate_id"],
        selected_tuning_rung=int(selected["tuning_rung"]),
        evaluation_count=len(records),
        failed_evaluation_count=sum(record["status"] == "failed" for record in records),
        resumed=False,
    )
