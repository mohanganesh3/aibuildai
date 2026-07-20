#!/usr/bin/env python3
"""Deterministic in-memory physical executor for A-open candidates.

This module has no dataset-file adapter, private-path hook, grader call, GPU
branch, or network path.  It re-audits every :class:`CompiledCandidate` source
immediately before execution, tunes rungs using OOF public-validation metrics,
then refits only the selected rung on all public training rows and predicts the
in-memory public test inputs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import os
import resource
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable

import numpy as np
from threadpoolctl import threadpool_limits

from src.jsmb_aopen import (
    CompiledCandidate,
    CompilationError,
    audit_generated_source,
    sha256_text,
)


SCHEMA_VERSION = 1
OUTPUT_DOMAIN_ADAPTER_ID = "jsmb-task-metric-output-domain-v1"
_LOWER_BOUNDED_METRICS = frozenset({"rmsle", "mean_columnwise_rmsle"})


class PhysicalExecutionError(RuntimeError):
    """Candidate, in-memory data, prediction, or metric contract failure."""


def canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PhysicalExecutionError("record is not canonical finite JSON") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise PhysicalExecutionError(f"{name} must be finite")
    return result


SUPPORTED_FAMILIES = {
    "binary",
    "multiclass",
    "multilabel",
    "regression",
    "denoising",
    "token",
}


@dataclasses.dataclass(frozen=True)
class PhysicalTask:
    task_id: str
    family: str
    metric_name: str
    metric_direction: str
    class_labels: tuple[Any, ...] = ()
    target_names: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.task_id or len(self.task_id) > 240:
            raise PhysicalExecutionError("task_id must be bounded nonempty text")
        if self.family not in SUPPORTED_FAMILIES:
            raise PhysicalExecutionError("physical task family is unsupported")
        expected_metrics = {
            "binary": {"roc_auc", "binary_log_loss"},
            "multiclass": {"multiclass_log_loss", "accuracy"},
            "multilabel": {"mean_columnwise_roc_auc"},
            "regression": {"rmse", "rmsle", "mean_columnwise_rmsle"},
            "denoising": {"rmse"},
            "token": {"token_accuracy"},
        }[self.family]
        if self.metric_name not in expected_metrics:
            raise PhysicalExecutionError("metric is incompatible with task family")
        expected_direction = (
            "maximize"
            if self.metric_name in {"roc_auc", "accuracy", "mean_columnwise_roc_auc", "token_accuracy"}
            else "minimize"
        )
        if self.metric_direction != expected_direction:
            raise PhysicalExecutionError("metric direction is incompatible with metric")
        if self.family == "binary" and len(self.class_labels) != 2:
            raise PhysicalExecutionError("binary task requires two ordered class labels")
        if self.family == "multiclass" and len(self.class_labels) < 2:
            raise PhysicalExecutionError("multiclass task requires ordered class labels")
        if self.family == "multilabel" and not self.target_names:
            raise PhysicalExecutionError("multilabel task requires target names")
        if len(set(map(str, self.class_labels))) != len(self.class_labels):
            raise PhysicalExecutionError("class labels must be unique")
        if len(set(self.target_names)) != len(self.target_names):
            raise PhysicalExecutionError("target names must be unique")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "task_id": self.task_id,
            "family": self.family,
            "metric_name": self.metric_name,
            "metric_direction": self.metric_direction,
            "class_labels": [_plain_scalar(value) for value in self.class_labels],
            "target_names": list(self.target_names),
        }


def output_domain_adapter(task: PhysicalTask) -> dict[str, Any]:
    """Return the deterministic, task-metric-driven prediction-domain rule.

    The adapter intentionally has no task-ID branch.  RMSLE-family metrics have
    the mathematical output domain ``[0, +inf)``; every other locked metric is
    an identity transform after its existing family-specific validation.
    """

    if not isinstance(task, PhysicalTask):
        raise PhysicalExecutionError("output-domain adapter requires PhysicalTask")
    task.validate()
    lower_bounded = (
        task.family == "regression" and task.metric_name in _LOWER_BOUNDED_METRICS
    )
    return {
        "adapter_id": OUTPUT_DOMAIN_ADAPTER_ID,
        "selection": {
            "family": task.family,
            "metric_name": task.metric_name,
        },
        "finite_required": task.family != "token",
        "transform": "clip_lower_bound" if lower_bounded else "identity",
        "lower_bound": 0.0 if lower_bounded else None,
        "upper_bound": None,
    }


def apply_output_domain_adapter(
    task: PhysicalTask, predictions: np.ndarray
) -> np.ndarray:
    """Apply the frozen output-domain rule after shape/family normalization."""

    adapter = output_domain_adapter(task)
    if task.family == "token":
        return np.asarray(predictions)
    values = np.asarray(predictions)
    try:
        numeric = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PhysicalExecutionError("physical predictions must be numeric") from exc
    if not np.isfinite(numeric).all():
        raise PhysicalExecutionError("physical predictions are nonfinite")
    if adapter["transform"] == "clip_lower_bound":
        return np.maximum(numeric, float(adapter["lower_bound"]))
    # All physical numeric prediction seams already normalize to float64.  Keep
    # the identity path byte-for-byte unchanged when that invariant holds.
    return values if values.dtype == np.float64 else numeric


@dataclasses.dataclass(frozen=True)
class PublicFold:
    fold_id: str
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "train_indices": list(self.train_indices),
            "validation_indices": list(self.validation_indices),
        }


@dataclasses.dataclass(frozen=True)
class PublicTrainingData:
    """Public training/validation rows without any test-input capability.

    Keeping this type separate from :class:`InMemoryPublicData` is deliberate:
    a tuning evaluator that receives this object cannot accidentally predict the
    public test rows while model/rung selection is still in progress.
    """

    train_inputs: Any
    train_targets: Any
    folds: tuple[PublicFold, ...]
    role: str = "public_training_validation_only"

    def validate(self, task: PhysicalTask) -> None:
        task.validate()
        if self.role != "public_training_validation_only":
            raise PhysicalExecutionError("selection data must be public training/validation only")
        for value in (self.train_inputs, self.train_targets):
            if _contains_pathlike(value):
                raise PhysicalExecutionError("path-like values are forbidden in physical data")
        train_count = _leading_length(self.train_inputs, "train_inputs")
        target_count = _leading_length(self.train_targets, "train_targets")
        if train_count < 2 or target_count != train_count:
            raise PhysicalExecutionError("training inputs/targets have inconsistent lengths")
        _validate_folds(self.folds, train_count)
        _validate_targets(task, self.train_targets, train_count)

    @property
    def fold_sha256(self) -> str:
        return stable_hash([fold.to_dict() for fold in self.folds])


@dataclasses.dataclass(frozen=True)
class PublicPredictionData:
    """Unlabelled public test inputs plus their frozen submission contract."""

    test_inputs: Any
    test_ids: tuple[Any, ...]
    id_column: str
    prediction_columns: tuple[str, ...]
    role: str = "public_test_inputs_only"

    def validate(self) -> None:
        if self.role != "public_test_inputs_only":
            raise PhysicalExecutionError("prediction data must contain public test inputs only")
        if _contains_pathlike(self.test_inputs) or _contains_pathlike(self.test_ids):
            raise PhysicalExecutionError("path-like values are forbidden in physical data")
        test_count = _leading_length(self.test_inputs, "test_inputs")
        if len(self.test_ids) != test_count or test_count < 1:
            raise PhysicalExecutionError("test inputs/IDs have inconsistent lengths")
        identifiers = [str(value) for value in self.test_ids]
        if any(not value or "\x00" in value for value in identifiers):
            raise PhysicalExecutionError("test IDs must be nonempty text")
        if len(identifiers) != len(set(identifiers)):
            raise PhysicalExecutionError("test IDs are duplicated")
        columns = (self.id_column, *self.prediction_columns)
        if (
            not self.id_column
            or not self.prediction_columns
            or any(not isinstance(value, str) or not value or "\x00" in value for value in columns)
            or len(columns) != len(set(columns))
        ):
            raise PhysicalExecutionError("submission columns must be nonempty unique text")


@dataclasses.dataclass(frozen=True)
class InMemoryPublicData:
    train_inputs: Any
    train_targets: Any
    test_inputs: Any
    test_ids: tuple[Any, ...]
    folds: tuple[PublicFold, ...]
    role: str = "public_in_memory"

    def validate(self, task: PhysicalTask) -> None:
        task.validate()
        if self.role != "public_in_memory":
            raise PhysicalExecutionError("executor accepts public in-memory data only")
        for value in (self.train_inputs, self.train_targets, self.test_inputs, self.test_ids):
            if _contains_pathlike(value):
                raise PhysicalExecutionError("path-like values are forbidden in physical data")
        train_count = _leading_length(self.train_inputs, "train_inputs")
        target_count = _leading_length(self.train_targets, "train_targets")
        test_count = _leading_length(self.test_inputs, "test_inputs")
        if train_count < 2 or target_count != train_count:
            raise PhysicalExecutionError("training inputs/targets have inconsistent lengths")
        if len(self.test_ids) != test_count or test_count < 1:
            raise PhysicalExecutionError("test inputs/IDs have inconsistent lengths")
        normalized_ids = [str(value) for value in self.test_ids]
        if any(not value or "\x00" in value for value in normalized_ids):
            raise PhysicalExecutionError("test IDs must be nonempty text")
        if len(normalized_ids) != len(set(normalized_ids)):
            raise PhysicalExecutionError("test IDs are duplicated")
        _validate_folds(self.folds, train_count)
        _validate_targets(task, self.train_targets, train_count)

    @property
    def fold_sha256(self) -> str:
        return stable_hash([fold.to_dict() for fold in self.folds])

    @property
    def training_only(self) -> PublicTrainingData:
        return PublicTrainingData(
            train_inputs=self.train_inputs,
            train_targets=self.train_targets,
            folds=self.folds,
        )


def _validate_folds(folds: Sequence[PublicFold], train_count: int) -> None:
    if len(folds) < 2:
        raise PhysicalExecutionError("at least two public folds are required")
    if any(not isinstance(fold, PublicFold) for fold in folds):
        raise PhysicalExecutionError("folds must be PublicFold records")
    if len({fold.fold_id for fold in folds}) != len(folds):
        raise PhysicalExecutionError("fold IDs are duplicated")
    universe = set(range(train_count))
    validation_seen: list[int] = []
    for fold in folds:
        if not fold.fold_id:
            raise PhysicalExecutionError("fold ID is empty")
        train = tuple(fold.train_indices)
        valid = tuple(fold.validation_indices)
        if not train or not valid:
            raise PhysicalExecutionError("fold train/validation partitions cannot be empty")
        if len(set(train)) != len(train) or len(set(valid)) != len(valid):
            raise PhysicalExecutionError("fold indices are duplicated")
        if set(train) & set(valid) or set(train) | set(valid) != universe:
            raise PhysicalExecutionError("each fold must be an exact disjoint partition")
        if any(index not in universe for index in (*train, *valid)):
            raise PhysicalExecutionError("fold index is out of range")
        validation_seen.extend(valid)
    if sorted(validation_seen) != list(range(train_count)):
        raise PhysicalExecutionError("validation folds must cover each row exactly once")


def _contains_pathlike(value: Any) -> bool:
    if isinstance(value, os.PathLike):
        return True
    if isinstance(value, Mapping):
        return any(_contains_pathlike(key) or _contains_pathlike(item) for key, item in value.items())
    if isinstance(value, np.ndarray):
        if value.dtype != object:
            return False
        return any(_contains_pathlike(item) for item in value.flat)
    if isinstance(value, (list, tuple)):
        return any(_contains_pathlike(item) for item in value)
    return False


def _leading_length(value: Any, name: str) -> int:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            raise PhysicalExecutionError(f"{name} needs a leading sample dimension")
        return int(value.shape[0])
    if isinstance(value, (list, tuple)):
        return len(value)
    raise PhysicalExecutionError(f"{name} must be an in-memory array/list/tuple")


def _take(value: Any, indices: Sequence[int]) -> Any:
    if isinstance(value, np.ndarray):
        return value[np.asarray(indices, dtype=int)]
    if isinstance(value, (list, tuple)):
        return [value[index] for index in indices]
    raise PhysicalExecutionError("cannot slice unsupported in-memory container")


def _plain_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _validate_targets(task: PhysicalTask, targets: Any, n_rows: int) -> None:
    array = np.asarray(targets)
    if array.shape[0] != n_rows:
        raise PhysicalExecutionError("target leading dimension is invalid")
    if task.family in {"binary", "multiclass"}:
        if array.ndim != 1:
            raise PhysicalExecutionError("single-label classification targets must be one-dimensional")
        allowed = set(task.class_labels)
        if any(_plain_scalar(value) not in allowed for value in array):
            raise PhysicalExecutionError("classification target is outside frozen class labels")
    elif task.family == "multilabel":
        if array.ndim != 2 or array.shape[1] != len(task.target_names):
            raise PhysicalExecutionError("multilabel target matrix shape is invalid")
        numeric = np.asarray(array, dtype=float)
        if not np.isfinite(numeric).all() or not np.isin(numeric, [0.0, 1.0]).all():
            raise PhysicalExecutionError("multilabel targets must be finite binary values")
    elif task.family == "regression":
        if array.ndim not in {1, 2}:
            raise PhysicalExecutionError("regression targets must be one- or two-dimensional")
        numeric = np.asarray(array, dtype=float)
        if not np.isfinite(numeric).all():
            raise PhysicalExecutionError("regression targets must be finite")
        output_count = 1 if numeric.ndim == 1 else numeric.shape[1]
        if task.target_names and len(task.target_names) != output_count:
            raise PhysicalExecutionError("regression target names do not match output count")
        if "rmsle" in task.metric_name and (numeric < 0).any():
            raise PhysicalExecutionError("RMSLE targets must be nonnegative")
    elif task.family == "denoising":
        if array.ndim < 2:
            raise PhysicalExecutionError("denoising targets need sample and image dimensions")
        numeric = np.asarray(array, dtype=float)
        if not np.isfinite(numeric).all():
            raise PhysicalExecutionError("denoising targets must be finite")
    elif task.family == "token":
        if array.ndim != 1 or any(not isinstance(value, str) for value in list(targets)):
            raise PhysicalExecutionError("token targets must be a one-dimensional string sequence")


@dataclasses.dataclass(frozen=True)
class ResourceUsage:
    wall_s: float
    process_cpu_s: float
    peak_rss_mb: float
    gpu_s: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "wall_s": _finite(self.wall_s, "wall_s"),
            "process_cpu_s": _finite(self.process_cpu_s, "process_cpu_s"),
            "peak_rss_mb": _finite(self.peak_rss_mb, "peak_rss_mb"),
            "gpu_s": _finite(self.gpu_s, "gpu_s"),
        }


def _peak_rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _measure(call: Callable[[], Any]) -> tuple[Any, ResourceUsage]:
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    value = call()
    usage = ResourceUsage(
        wall_s=max(0.0, time.perf_counter() - wall_start),
        process_cpu_s=max(0.0, time.process_time() - cpu_start),
        peak_rss_mb=max(0.0, _peak_rss_mb()),
        gpu_s=0.0,
    )
    return value, usage


@dataclasses.dataclass(frozen=True)
class _RuntimeCandidate:
    fit_model: Callable[..., Any]
    predict_model: Callable[..., Any]
    run_inference: Callable[..., Any]
    build_submission: Callable[..., Any]
    artifact_hashes: Mapping[str, str]


def _exec_audited(source: str, label: str) -> dict[str, Any]:
    try:
        audit_generated_source(source)
    except CompilationError as exc:
        raise PhysicalExecutionError(f"{label} failed execution-time source audit: {exc}") from exc
    namespace: dict[str, Any] = {"__name__": f"_jsmb_{label}"}
    try:
        exec(compile(source, f"<jsmb-{label}>", "exec"), namespace)
    except Exception as exc:
        raise PhysicalExecutionError(f"{label} source failed during audited load: {type(exc).__name__}") from exc
    return namespace


def _load_runtime(candidate: CompiledCandidate) -> _RuntimeCandidate:
    if not isinstance(candidate, CompiledCandidate):
        raise PhysicalExecutionError("executor accepts CompiledCandidate artifacts only")
    plugin = _exec_audited(candidate.plugin_source, "plugin")
    inference = _exec_audited(candidate.inference_source, "inference")
    submission = _exec_audited(candidate.submission_source, "submission")
    for namespace, required, label in (
        (plugin, {"fit_model", "predict_model"}, "plugin"),
        (inference, {"run_inference"}, "inference"),
        (submission, {"build_submission"}, "submission"),
    ):
        missing = required - set(namespace)
        if missing or any(not callable(namespace[name]) for name in required if name in namespace):
            raise PhysicalExecutionError(f"audited {label} lacks callable entries {sorted(missing)}")
    return _RuntimeCandidate(
        fit_model=plugin["fit_model"],
        predict_model=plugin["predict_model"],
        run_inference=inference["run_inference"],
        build_submission=submission["build_submission"],
        artifact_hashes={
            "plugin_py": sha256_text(candidate.plugin_source),
            "inference_py": sha256_text(candidate.inference_source),
            "submission_py": sha256_text(candidate.submission_source),
        },
    )


def _seed(base_seed: int, *parts: Any) -> int:
    digest = stable_hash([base_seed, *map(str, parts)])
    return int(digest[:8], 16)


def _extract_classes(model: Any) -> tuple[Any, ...] | None:
    if hasattr(model, "classes_"):
        values = getattr(model, "classes_")
        return tuple(_plain_scalar(value) for value in np.asarray(values).tolist())
    if isinstance(model, (tuple, list)):
        for item in model:
            result = _extract_classes(item)
            if result is not None:
                return result
    return None


def _aligned_probabilities(
    raw: Any,
    model: Any,
    labels: Sequence[Any],
    n_rows: int,
) -> np.ndarray:
    values = np.asarray(raw, dtype=float)
    if values.ndim == 1:
        if len(labels) != 2 or values.shape[0] != n_rows:
            raise PhysicalExecutionError("one-dimensional class scores are valid only for binary tasks")
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise PhysicalExecutionError("binary probabilities are nonfinite or outside [0, 1]")
        return np.column_stack([1.0 - values, values]).astype(np.float64)
    if values.ndim != 2 or values.shape[0] != n_rows:
        raise PhysicalExecutionError("classification prediction shape is malformed")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise PhysicalExecutionError("classification probabilities are nonfinite or outside [0, 1]")
    model_labels = _extract_classes(model)
    if model_labels is None or len(model_labels) != values.shape[1]:
        raise PhysicalExecutionError("model class columns cannot be identified for alignment")
    if len(set(model_labels)) != len(model_labels):
        raise PhysicalExecutionError("model class columns are duplicated")
    aligned = np.zeros((n_rows, len(labels)), dtype=np.float64)
    frozen_labels = tuple(_plain_scalar(value) for value in labels)
    for source_index, label in enumerate(model_labels):
        if label not in frozen_labels:
            raise PhysicalExecutionError(f"model emitted unknown probability class {label!r}")
        aligned[:, frozen_labels.index(label)] = values[:, source_index]
    totals = aligned.sum(axis=1)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise PhysicalExecutionError("aligned probability rows have no finite mass")
    aligned /= totals[:, None]
    if not np.isfinite(aligned).all():
        raise PhysicalExecutionError("aligned probabilities became nonfinite")
    return aligned


def _regression_vector(raw: Any, n_rows: int) -> np.ndarray:
    values = np.asarray(raw, dtype=float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or values.shape[0] != n_rows:
        raise PhysicalExecutionError("regression prediction shape is malformed")
    if not np.isfinite(values).all():
        raise PhysicalExecutionError("regression predictions are nonfinite")
    return values.astype(np.float64)


def _token_vector(raw: Any, n_rows: int) -> np.ndarray:
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != n_rows:
        raise PhysicalExecutionError("token prediction shape is malformed")
    plain = list(raw)
    if any(not isinstance(value, str) or "\x00" in value for value in plain):
        raise PhysicalExecutionError("token predictions must be strings without NUL")
    return np.asarray(plain, dtype=str)


def _fit_models(
    runtime: _RuntimeCandidate,
    task: PhysicalTask,
    train_inputs: Any,
    train_targets: Any,
    *,
    seed: int,
    threads: int,
    scope: str,
) -> Any:
    target_array = np.asarray(train_targets)
    if task.family in {"multilabel", "regression"} and target_array.ndim == 2:
        models = []
        for output_index in range(target_array.shape[1]):
            models.append(
                runtime.fit_model(
                    train_inputs,
                    target_array[:, output_index],
                    seed=_seed(seed, scope, "head", output_index),
                    threads=threads,
                )
            )
        return tuple(models)
    return runtime.fit_model(
        train_inputs,
        train_targets,
        seed=_seed(seed, scope, "single"),
        threads=threads,
    )


def _predict_models(
    runtime: _RuntimeCandidate,
    task: PhysicalTask,
    models: Any,
    inputs: Any,
    *,
    expected_trailing_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    n_rows = _leading_length(inputs, "prediction inputs")

    def predict(model: Any) -> Any:
        return runtime.run_inference(model, inputs, runtime.predict_model)

    if task.family in {"binary", "multiclass"}:
        result = _aligned_probabilities(
            predict(models), models, task.class_labels, n_rows
        )
    elif task.family == "multilabel":
        if not isinstance(models, tuple) or len(models) != len(task.target_names):
            raise PhysicalExecutionError("multilabel independent-head model bundle is malformed")
        columns = [
            _aligned_probabilities(predict(model), model, (0, 1), n_rows)[:, 1]
            for model in models
        ]
        result = np.column_stack(columns).astype(np.float64)
    elif task.family == "regression":
        if isinstance(models, tuple):
            result = np.column_stack(
                [_regression_vector(predict(model), n_rows) for model in models]
            ).astype(np.float64)
        else:
            result = _regression_vector(predict(models), n_rows)[:, None]
    elif task.family == "denoising":
        result = np.asarray(predict(models), dtype=float)
        expected = (n_rows, *(expected_trailing_shape or ()))
        if result.shape != expected:
            raise PhysicalExecutionError(
                f"denoising prediction shape {result.shape} differs from expected {expected}"
            )
        result = result.astype(np.float64)
    elif task.family == "token":
        return _token_vector(predict(models), n_rows)
    else:
        raise PhysicalExecutionError("unsupported prediction family")
    return apply_output_domain_adapter(task, result)


def _allocate_oof(task: PhysicalTask, targets: Any, n_rows: int) -> np.ndarray:
    target_array = np.asarray(targets)
    if task.family in {"binary", "multiclass"}:
        return np.full((n_rows, len(task.class_labels)), np.nan, dtype=np.float64)
    if task.family == "multilabel":
        return np.full((n_rows, len(task.target_names)), np.nan, dtype=np.float64)
    if task.family == "regression":
        outputs = 1 if target_array.ndim == 1 else target_array.shape[1]
        return np.full((n_rows, outputs), np.nan, dtype=np.float64)
    if task.family == "denoising":
        return np.full(target_array.shape, np.nan, dtype=np.float64)
    if task.family == "token":
        # A fixed-width string array created from an empty value is U1 and
        # silently truncates every OOF token during indexed assignment.
        return np.full(n_rows, "", dtype=object)
    raise PhysicalExecutionError("cannot allocate OOF array")


def _binary_auc(target: np.ndarray, score: np.ndarray, positive: Any) -> float:
    y = np.asarray([1 if _plain_scalar(value) == positive else 0 for value in target], dtype=int)
    values = np.asarray(score, dtype=float)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        raise PhysicalExecutionError("ROC AUC requires both target classes")
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[order[end]] == values[order[index]]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        ranks[order[index:end]] = average_rank
        index = end
    rank_sum = float(ranks[y == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _score(task: PhysicalTask, targets: Any, predictions: np.ndarray) -> float:
    target = np.asarray(targets)
    if task.family == "binary":
        if task.metric_name == "roc_auc":
            value = _binary_auc(target, predictions[:, 1], task.class_labels[1])
        else:
            label_to_index = {_plain_scalar(label): index for index, label in enumerate(task.class_labels)}
            indices = np.asarray([label_to_index[_plain_scalar(value)] for value in target], dtype=int)
            value = -float(np.mean(np.log(np.clip(predictions[np.arange(len(target)), indices], 1e-15, 1.0))))
    elif task.family == "multiclass":
        if task.metric_name == "accuracy":
            predicted = np.asarray(task.class_labels, dtype=object)[np.argmax(predictions, axis=1)]
            value = float(np.mean(predicted == target))
        else:
            label_to_index = {_plain_scalar(label): index for index, label in enumerate(task.class_labels)}
            indices = np.asarray([label_to_index[_plain_scalar(value)] for value in target], dtype=int)
            value = -float(np.mean(np.log(np.clip(predictions[np.arange(len(target)), indices], 1e-15, 1.0))))
    elif task.family == "multilabel":
        numeric = np.asarray(target, dtype=float)
        value = float(
            np.mean(
                [
                    _binary_auc(numeric[:, index], predictions[:, index], 1)
                    for index in range(numeric.shape[1])
                ]
            )
        )
    elif task.family == "regression":
        numeric = np.asarray(target, dtype=float)
        if numeric.ndim == 1:
            numeric = numeric[:, None]
        if task.metric_name == "rmse":
            value = float(np.sqrt(np.mean((numeric - predictions) ** 2)))
        else:
            if (numeric < 0).any() or (predictions < 0).any():
                raise PhysicalExecutionError("RMSLE score received negative values")
            per_output = np.sqrt(
                np.mean((np.log1p(numeric) - np.log1p(predictions)) ** 2, axis=0)
            )
            value = float(per_output[0] if task.metric_name == "rmsle" else np.mean(per_output))
    elif task.family == "denoising":
        value = float(np.sqrt(np.mean((np.asarray(target, dtype=float) - predictions) ** 2)))
    elif task.family == "token":
        value = float(np.mean(np.asarray(target, dtype=str) == predictions))
    else:
        raise PhysicalExecutionError("unsupported metric family")
    return _finite(value, "validation metric")


def prediction_bytes(value: np.ndarray) -> bytes:
    array = np.asarray(value)
    if array.dtype.kind in {"U", "S", "O"}:
        if array.ndim != 1 or any(not isinstance(item, str) for item in array.tolist()):
            raise PhysicalExecutionError("text prediction serialization requires a string vector")
        return canonical_json({"dtype": "str", "shape": list(array.shape), "values": array.tolist()})
    numeric = np.ascontiguousarray(array, dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise PhysicalExecutionError("cannot serialize nonfinite predictions")
    buffer = io.BytesIO()
    np.save(buffer, numeric, allow_pickle=False)
    return buffer.getvalue()


def prediction_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(prediction_bytes(value)).hexdigest()


def _run_oof(
    runtime: _RuntimeCandidate,
    task: PhysicalTask,
    data: PublicTrainingData | InMemoryPublicData,
    *,
    seed: int,
    threads: int,
    rung: int,
) -> tuple[np.ndarray, float]:
    n_rows = _leading_length(data.train_inputs, "train_inputs")
    oof = _allocate_oof(task, data.train_targets, n_rows)
    trailing = tuple(np.asarray(data.train_targets).shape[1:]) if task.family == "denoising" else None
    for fold_index, fold in enumerate(data.folds):
        train_inputs = _take(data.train_inputs, fold.train_indices)
        train_targets = _take(data.train_targets, fold.train_indices)
        valid_inputs = _take(data.train_inputs, fold.validation_indices)
        models = _fit_models(
            runtime,
            task,
            train_inputs,
            train_targets,
            seed=seed,
            threads=threads,
            scope=f"rung-{rung}-fold-{fold_index}",
        )
        predictions = _predict_models(
            runtime,
            task,
            models,
            valid_inputs,
            expected_trailing_shape=trailing,
        )
        oof[np.asarray(fold.validation_indices, dtype=int)] = predictions
    if task.family == "token":
        if any(value == "" for value in oof.tolist()):
            raise PhysicalExecutionError("token OOF predictions are incomplete")
    elif not np.isfinite(np.asarray(oof, dtype=float)).all():
        raise PhysicalExecutionError("OOF predictions are incomplete or nonfinite")
    return oof, _score(task, data.train_targets, oof)


def _candidate_identity(candidate: CompiledCandidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "preset": candidate.preset,
        "tuning_rung": candidate.tuning_rung,
        "tuning_config_json_sha256": sha256_text(candidate.tuning_config_json),
        "artifact_hashes": dict(candidate.artifact_hashes),
    }


def _validate_seed_threads(seed: int, threads: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise PhysicalExecutionError("seed must be a nonnegative integer")
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 48:
        raise PhysicalExecutionError("threads must be between one and 48")


def prediction_json(value: np.ndarray) -> dict[str, Any]:
    """Canonical JSON representation used in append-only public OOF records."""

    array = np.asarray(value)
    if array.dtype.kind in {"U", "S", "O"}:
        if array.ndim != 1 or any(not isinstance(item, str) for item in array.tolist()):
            raise PhysicalExecutionError("text predictions require a one-dimensional string vector")
        return {"dtype": "str", "shape": list(array.shape), "values": array.tolist()}
    numeric = np.asarray(array, dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise PhysicalExecutionError("predictions contain nonfinite values")
    return {"dtype": "float64", "shape": list(numeric.shape), "values": numeric.tolist()}


def predictions_from_json(value: Mapping[str, Any]) -> np.ndarray:
    """Decode and strictly re-encode a canonical prediction record."""

    if not isinstance(value, Mapping) or set(value) != {"dtype", "shape", "values"}:
        raise PhysicalExecutionError("prediction JSON fields are invalid")
    shape = value.get("shape")
    if (
        not isinstance(shape, list)
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in shape)
    ):
        raise PhysicalExecutionError("prediction JSON shape is invalid")
    if value.get("dtype") == "str":
        array = np.asarray(value.get("values"), dtype=object)
        if array.ndim != 1 or any(not isinstance(item, str) for item in array.tolist()):
            raise PhysicalExecutionError("text prediction JSON is invalid")
        array = np.asarray(array.tolist(), dtype=str)
    elif value.get("dtype") == "float64":
        try:
            array = np.asarray(value.get("values"), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise PhysicalExecutionError("numeric prediction JSON is invalid") from exc
        if not np.isfinite(array).all():
            raise PhysicalExecutionError("numeric prediction JSON is nonfinite")
    else:
        raise PhysicalExecutionError("prediction JSON dtype is invalid")
    if list(array.shape) != shape:
        raise PhysicalExecutionError("prediction JSON shape does not match values")
    if prediction_json(array) != dict(value):
        raise PhysicalExecutionError("prediction JSON is not canonical")
    return array


@dataclasses.dataclass(frozen=True)
class PhysicalPublicEvaluationResult:
    """One candidate/rung evaluated only through public OOF folds."""

    task: PhysicalTask
    candidate_id: str
    preset: str
    tuning_rung: int
    validation_metric: float
    oof_predictions: np.ndarray
    oof_sha256: str
    fold_sha256: str
    artifact_hashes: Mapping[str, str]
    resources: ResourceUsage
    scientific_record_sha256: str

    def scientific_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "role": "jsmb_public_candidate_evaluation",
            "task": self.task.to_dict(),
            "candidate_id": self.candidate_id,
            "preset": self.preset,
            "tuning_rung": self.tuning_rung,
            "output_domain_adapter": output_domain_adapter(self.task),
            "validation_metric": self.validation_metric,
            "selection_data_role": "public_validation_only",
            "test_predictions_computed": False,
            "score_accessed": False,
            "oof_sha256": self.oof_sha256,
            "fold_sha256": self.fold_sha256,
            "artifact_hashes": dict(self.artifact_hashes),
            "resource_usage_sha256": stable_hash(self.resources.to_dict()),
        }

    def to_record(self) -> dict[str, Any]:
        payload = self.scientific_payload()
        if stable_hash(payload) != self.scientific_record_sha256:
            raise PhysicalExecutionError("public evaluation scientific hash is invalid")
        return payload | {
            "oof_predictions": prediction_json(self.oof_predictions),
            "resources": self.resources.to_dict(),
            "scientific_record_sha256": self.scientific_record_sha256,
        }


@dataclasses.dataclass(frozen=True)
class PhysicalPublicFinalizationResult:
    """One selected candidate refitted once on all public training rows."""

    task: PhysicalTask
    candidate_id: str
    preset: str
    tuning_rung: int
    test_predictions: np.ndarray
    submission: Mapping[str, Any]
    test_sha256: str
    submission_sha256: str
    artifact_hashes: Mapping[str, str]
    resources: ResourceUsage
    scientific_record_sha256: str

    def scientific_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "role": "jsmb_public_candidate_finalization",
            "task": self.task.to_dict(),
            "candidate_id": self.candidate_id,
            "preset": self.preset,
            "tuning_rung": self.tuning_rung,
            "output_domain_adapter": output_domain_adapter(self.task),
            "final_refit_scope": "all_public_training_rows",
            "test_input_role": "public_test_inputs_only",
            "private_labels_accessed": False,
            "score_accessed": False,
            "test_sha256": self.test_sha256,
            "submission_sha256": self.submission_sha256,
            "artifact_hashes": dict(self.artifact_hashes),
            "resource_usage_sha256": stable_hash(self.resources.to_dict()),
        }


def evaluate_public_candidate(
    *,
    task: PhysicalTask,
    data: PublicTrainingData,
    candidate: CompiledCandidate,
    seed: int,
    threads: int = 1,
) -> PhysicalPublicEvaluationResult:
    """Evaluate exactly one compiled rung without possessing public test inputs."""

    task.validate()
    if not isinstance(data, PublicTrainingData):
        raise PhysicalExecutionError("public evaluator requires PublicTrainingData")
    data.validate(task)
    _validate_seed_threads(seed, threads)
    if not isinstance(candidate, CompiledCandidate):
        raise PhysicalExecutionError("public evaluator requires one CompiledCandidate")
    with threadpool_limits(limits=threads):
        runtime = _load_runtime(candidate)
        (oof, metric), usage = _measure(
            lambda: _run_oof(
                runtime,
                task,
                data,
                seed=seed,
                threads=threads,
                rung=candidate.tuning_rung,
            )
        )
    oof_hash = prediction_sha256(oof)
    artifacts = dict(candidate.artifact_hashes)
    scientific = {
        "schema_version": SCHEMA_VERSION,
        "role": "jsmb_public_candidate_evaluation",
        "task": task.to_dict(),
        "candidate_id": candidate.candidate_id,
        "preset": candidate.preset,
        "tuning_rung": candidate.tuning_rung,
        "output_domain_adapter": output_domain_adapter(task),
        "validation_metric": float(metric),
        "selection_data_role": "public_validation_only",
        "test_predictions_computed": False,
        "score_accessed": False,
        "oof_sha256": oof_hash,
        "fold_sha256": data.fold_sha256,
        "artifact_hashes": artifacts,
        "resource_usage_sha256": stable_hash(usage.to_dict()),
    }
    return PhysicalPublicEvaluationResult(
        task=task,
        candidate_id=candidate.candidate_id,
        preset=candidate.preset,
        tuning_rung=candidate.tuning_rung,
        validation_metric=float(metric),
        oof_predictions=oof,
        oof_sha256=oof_hash,
        fold_sha256=data.fold_sha256,
        artifact_hashes=artifacts,
        resources=usage,
        scientific_record_sha256=stable_hash(scientific),
    )


def _submission_matrix(task: PhysicalTask, predictions: np.ndarray, width: int) -> np.ndarray:
    values = np.asarray(predictions)
    if task.family == "token":
        if width != 1:
            raise PhysicalExecutionError("token submissions require exactly one prediction column")
        return values.reshape(-1, 1)
    if task.family == "binary" and width == 1:
        if values.ndim != 2 or values.shape[1] != 2:
            raise PhysicalExecutionError("binary positive-class projection requires two probabilities")
        return values[:, 1:2]
    if values.ndim == 1:
        values = values[:, None]
    else:
        values = values.reshape(values.shape[0], -1)
    if values.shape[1] != width:
        raise PhysicalExecutionError("prediction width differs from the frozen submission columns")
    return values


def _validate_submission_record(
    task: PhysicalTask,
    data: PublicPredictionData,
    value: Any,
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"columns", "rows"}:
        raise PhysicalExecutionError("compiled submission returned invalid fields")
    columns = value.get("columns")
    rows = value.get("rows")
    expected_columns = [data.id_column, *data.prediction_columns]
    if columns != expected_columns or not isinstance(rows, list) or len(rows) != len(data.test_ids):
        raise PhysicalExecutionError("compiled submission violates the frozen shape contract")
    normalized_rows: list[list[Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(expected_columns):
            raise PhysicalExecutionError("compiled submission row is malformed")
        if str(row[0]) != str(data.test_ids[index]):
            raise PhysicalExecutionError("compiled submission changed public test ID order")
        targets = row[1:]
        if task.family == "token":
            if any(not isinstance(item, str) or not item or "\x00" in item for item in targets):
                raise PhysicalExecutionError("token submission contains an invalid prediction")
        else:
            try:
                numeric = np.asarray(targets, dtype=float)
            except (TypeError, ValueError) as exc:
                raise PhysicalExecutionError("submission predictions must be numeric") from exc
            if not np.isfinite(numeric).all():
                raise PhysicalExecutionError("submission predictions are nonfinite")
            if task.family in {"binary", "multiclass", "multilabel"}:
                if ((numeric < 0) | (numeric > 1)).any():
                    raise PhysicalExecutionError("submission probabilities are outside [0, 1]")
                if task.family == "multiclass" and not math.isclose(
                    float(numeric.sum()), 1.0, abs_tol=1e-6
                ):
                    raise PhysicalExecutionError("multiclass submission probabilities do not sum to one")
            if "rmsle" in task.metric_name and (numeric < 0).any():
                raise PhysicalExecutionError("RMSLE submission predictions are negative")
        normalized_rows.append([str(row[0]), *[_plain_scalar(item) for item in targets]])
    normalized = {"columns": expected_columns, "rows": normalized_rows}
    canonical_json(normalized)
    return normalized


def refit_public_candidate(
    *,
    task: PhysicalTask,
    training: PublicTrainingData,
    prediction: PublicPredictionData,
    candidate: CompiledCandidate,
    seed: int,
    threads: int = 1,
) -> PhysicalPublicFinalizationResult:
    """Refit one already-selected candidate and create one public submission."""

    task.validate()
    if not isinstance(training, PublicTrainingData) or not isinstance(prediction, PublicPredictionData):
        raise PhysicalExecutionError("final refit requires separated public training and test inputs")
    training.validate(task)
    prediction.validate()
    _validate_seed_threads(seed, threads)
    if not isinstance(candidate, CompiledCandidate):
        raise PhysicalExecutionError("final refit requires one CompiledCandidate")
    with threadpool_limits(limits=threads):
        runtime = _load_runtime(candidate)
        trailing = (
            tuple(np.asarray(training.train_targets).shape[1:])
            if task.family == "denoising"
            else None
        )

        def run() -> tuple[np.ndarray, dict[str, Any]]:
            models = _fit_models(
                runtime,
                task,
                training.train_inputs,
                training.train_targets,
                seed=seed,
                threads=threads,
                scope="final-public-refit",
            )
            predictions = _predict_models(
                runtime,
                task,
                models,
                prediction.test_inputs,
                expected_trailing_shape=trailing,
            )
            matrix = _submission_matrix(task, predictions, len(prediction.prediction_columns))
            raw_submission = runtime.build_submission(
                prediction.test_ids,
                matrix,
                id_column=prediction.id_column,
                prediction_columns=prediction.prediction_columns,
            )
            return predictions, _validate_submission_record(task, prediction, raw_submission)

        (test_predictions, submission), usage = _measure(run)
    test_hash = prediction_sha256(test_predictions)
    submission_hash = stable_hash(submission)
    artifacts = dict(candidate.artifact_hashes)
    scientific = {
        "schema_version": SCHEMA_VERSION,
        "role": "jsmb_public_candidate_finalization",
        "task": task.to_dict(),
        "candidate_id": candidate.candidate_id,
        "preset": candidate.preset,
        "tuning_rung": candidate.tuning_rung,
        "output_domain_adapter": output_domain_adapter(task),
        "final_refit_scope": "all_public_training_rows",
        "test_input_role": "public_test_inputs_only",
        "private_labels_accessed": False,
        "score_accessed": False,
        "test_sha256": test_hash,
        "submission_sha256": submission_hash,
        "artifact_hashes": artifacts,
        "resource_usage_sha256": stable_hash(usage.to_dict()),
    }
    return PhysicalPublicFinalizationResult(
        task=task,
        candidate_id=candidate.candidate_id,
        preset=candidate.preset,
        tuning_rung=candidate.tuning_rung,
        test_predictions=test_predictions,
        submission=submission,
        test_sha256=test_hash,
        submission_sha256=submission_hash,
        artifact_hashes=artifacts,
        resources=usage,
        scientific_record_sha256=stable_hash(scientific),
    )


@dataclasses.dataclass(frozen=True)
class PhysicalExecutionResult:
    task: PhysicalTask
    candidate_id: str
    preset: str
    selected_rung: int
    selected_validation_metric: float
    tuning_history: tuple[Mapping[str, Any], ...]
    oof_predictions: np.ndarray
    test_predictions: np.ndarray
    oof_sha256: str
    test_sha256: str
    fold_sha256: str
    selected_artifact_hashes: Mapping[str, str]
    resources: ResourceUsage
    final_refit_resources: ResourceUsage
    scientific_record_sha256: str

    def scientific_payload(self) -> dict[str, Any]:
        history = [
            {
                key: value
                for key, value in item.items()
                if key not in {"resources"}
            }
            for item in self.tuning_history
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "role": "jsmb_public_physical_execution",
            "task": self.task.to_dict(),
            "candidate_id": self.candidate_id,
            "preset": self.preset,
            "selected_rung": self.selected_rung,
            "output_domain_adapter": output_domain_adapter(self.task),
            "selected_validation_metric": self.selected_validation_metric,
            "selection_data_role": "public_validation_only",
            "final_refit_scope": "all_public_training_rows",
            "oof_sha256": self.oof_sha256,
            "test_sha256": self.test_sha256,
            "fold_sha256": self.fold_sha256,
            "selected_artifact_hashes": dict(self.selected_artifact_hashes),
            "tuning_history": history,
            "gpu_s": 0.0,
        }

    def scientific_bytes(self) -> bytes:
        payload = self.scientific_payload()
        if stable_hash(payload) != self.scientific_record_sha256:
            raise PhysicalExecutionError("scientific record hash is invalid")
        return canonical_json(payload)

    def to_dict(self) -> dict[str, Any]:
        return self.scientific_payload() | {
            "resources": self.resources.to_dict(),
            "final_refit_resources": self.final_refit_resources.to_dict(),
            "scientific_record_sha256": self.scientific_record_sha256,
        }


def execute_candidates(
    *,
    task: PhysicalTask,
    data: InMemoryPublicData,
    candidates: Sequence[CompiledCandidate],
    seed: int,
    threads: int = 1,
) -> PhysicalExecutionResult:
    """Tune candidate rungs on OOF validation, then refit/predict once."""

    task.validate()
    data.validate(task)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise PhysicalExecutionError("seed must be a nonnegative integer")
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 48:
        raise PhysicalExecutionError("threads must be between one and 48")
    ordered = tuple(sorted(candidates, key=lambda item: item.tuning_rung))
    if not ordered or any(not isinstance(item, CompiledCandidate) for item in ordered):
        raise PhysicalExecutionError("at least one CompiledCandidate is required")
    if len({item.tuning_rung for item in ordered}) != len(ordered):
        raise PhysicalExecutionError("candidate tuning rungs are duplicated")
    if len({(item.candidate_id, item.preset) for item in ordered}) != 1:
        raise PhysicalExecutionError("all tuning rungs must belong to one candidate/preset")

    histories: list[dict[str, Any]] = []
    oof_by_rung: dict[int, np.ndarray] = {}
    total_wall = 0.0
    total_cpu = 0.0
    peak_rss = _peak_rss_mb()
    with threadpool_limits(limits=threads):
        for candidate in ordered:
            # Re-audit and load immediately before this rung executes.
            runtime = _load_runtime(candidate)
            (oof, metric), usage = _measure(
                lambda candidate=candidate, runtime=runtime: _run_oof(
                    runtime,
                    task,
                    data,
                    seed=seed,
                    threads=threads,
                    rung=candidate.tuning_rung,
                )
            )
            oof_by_rung[candidate.tuning_rung] = oof
            identity = _candidate_identity(candidate)
            histories.append(
                {
                    "tuning_rung": candidate.tuning_rung,
                    "validation_metric": metric,
                    "selection_data_role": "public_validation_only",
                    "test_predictions_computed": False,
                    "oof_sha256": prediction_sha256(oof),
                    "candidate_identity": identity,
                    "resources": usage.to_dict(),
                }
            )
            total_wall += usage.wall_s
            total_cpu += usage.process_cpu_s
            peak_rss = max(peak_rss, usage.peak_rss_mb)

        selected_history = min(
            histories,
            key=lambda item: (
                item["validation_metric"]
                if task.metric_direction == "minimize"
                else -item["validation_metric"],
                item["tuning_rung"],
            ),
        )
        selected = next(
            item for item in ordered if item.tuning_rung == selected_history["tuning_rung"]
        )
        # Re-audit once more immediately before final public refit/inference.
        runtime = _load_runtime(selected)
        trailing = tuple(np.asarray(data.train_targets).shape[1:]) if task.family == "denoising" else None

        def final_refit_predict() -> np.ndarray:
            models = _fit_models(
                runtime,
                task,
                data.train_inputs,
                data.train_targets,
                seed=seed,
                threads=threads,
                scope="final-public-refit",
            )
            return _predict_models(
                runtime,
                task,
                models,
                data.test_inputs,
                expected_trailing_shape=trailing,
            )

        test_predictions, final_usage = _measure(final_refit_predict)
    total_wall += final_usage.wall_s
    total_cpu += final_usage.process_cpu_s
    peak_rss = max(peak_rss, final_usage.peak_rss_mb)
    total_usage = ResourceUsage(total_wall, total_cpu, peak_rss, 0.0)
    selected_oof = oof_by_rung[selected.tuning_rung]
    oof_hash = prediction_sha256(selected_oof)
    test_hash = prediction_sha256(test_predictions)
    selected_hashes = dict(selected.artifact_hashes)
    scientific = {
        "schema_version": SCHEMA_VERSION,
        "role": "jsmb_public_physical_execution",
        "task": task.to_dict(),
        "candidate_id": selected.candidate_id,
        "preset": selected.preset,
        "selected_rung": selected.tuning_rung,
        "output_domain_adapter": output_domain_adapter(task),
        "selected_validation_metric": float(selected_history["validation_metric"]),
        "selection_data_role": "public_validation_only",
        "final_refit_scope": "all_public_training_rows",
        "oof_sha256": oof_hash,
        "test_sha256": test_hash,
        "fold_sha256": data.fold_sha256,
        "selected_artifact_hashes": selected_hashes,
        "tuning_history": [
            {key: value for key, value in item.items() if key != "resources"}
            for item in histories
        ],
        "gpu_s": 0.0,
    }
    return PhysicalExecutionResult(
        task=task,
        candidate_id=selected.candidate_id,
        preset=selected.preset,
        selected_rung=selected.tuning_rung,
        selected_validation_metric=float(selected_history["validation_metric"]),
        tuning_history=tuple(histories),
        oof_predictions=selected_oof,
        test_predictions=test_predictions,
        oof_sha256=oof_hash,
        test_sha256=test_hash,
        fold_sha256=data.fold_sha256,
        selected_artifact_hashes=selected_hashes,
        resources=total_usage,
        final_refit_resources=final_usage,
        scientific_record_sha256=stable_hash(scientific),
    )


__all__ = [
    "InMemoryPublicData",
    "OUTPUT_DOMAIN_ADAPTER_ID",
    "PhysicalExecutionError",
    "PhysicalExecutionResult",
    "PhysicalPublicEvaluationResult",
    "PhysicalPublicFinalizationResult",
    "PhysicalTask",
    "PublicFold",
    "PublicPredictionData",
    "PublicTrainingData",
    "ResourceUsage",
    "apply_output_domain_adapter",
    "evaluate_public_candidate",
    "execute_candidates",
    "output_domain_adapter",
    "prediction_bytes",
    "prediction_json",
    "prediction_sha256",
    "predictions_from_json",
    "refit_public_candidate",
]
