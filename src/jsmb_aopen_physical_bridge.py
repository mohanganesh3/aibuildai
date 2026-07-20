#!/usr/bin/env python3
"""Fail-closed bridge between the A-open profile runner and physical fits.

The two callable seams intentionally have different capabilities.  ``evaluate``
receives only :class:`PublicTrainingData`, so no candidate/rung can run public
test inference during selection.  ``finalize`` is invoked by the profile runner
only after selection; it refits that one compiled candidate, predicts the
unlabelled public test inputs once, and atomically closes a hash-bound submission
bundle.  An already-closed bundle is verified and reused after a kill/resume
instead of predicting a second time.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.jsmb_aopen import CompiledCandidate, TaskContext, canonical_json, sha256_json
from src.jsmb_aopen_runner import (
    FinalizationRequest,
    FinalizationResult,
    ProfileRunnerError,
    PublicEvaluation,
    PublicEvaluationRequest,
)
from src.jsmb_physical import (
    PhysicalExecutionError,
    PhysicalPublicFinalizationResult,
    PhysicalTask,
    PublicPredictionData,
    PublicTrainingData,
    evaluate_public_candidate,
    output_domain_adapter,
    prediction_bytes,
    prediction_sha256,
    predictions_from_json,
    refit_public_candidate,
    stable_hash,
)


BRIDGE_VERSION = "jsmb-aopen-physical-bridge-v2-output-domain"
FINALIZATION_BUNDLE_VERSION = "jsmb-physical-finalization-bundle-v1"
FINALIZATION_FILES = frozenset(
    {
        "manifest.json",
        "submission.csv",
        "submission.json",
        "test_predictions.bin",
    }
)
FINALIZATION_IDENTITY_FIELDS = frozenset(
    {
        "schema_version",
        "role",
        "bridge_version",
        "finalizer_sha256",
        "task_context",
        "physical_task",
        "output_domain_adapter",
        "agent_seed",
        "selected_evaluation_index",
        "selected_candidate",
        "selected_public_evaluation_sha256",
        "public_training_sha256",
        "public_prediction_sha256",
        "final_refit_scope",
        "test_input_role",
        "private_labels_accessed",
        "score_accessed",
    }
)


class AOpenPhysicalBridgeError(ProfileRunnerError):
    """Bridge data, request, receipt, or materialization failed closed."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _update_memory_hash(digest: Any, value: Any) -> None:
    """Hash supported in-memory containers without accepting filesystem paths."""

    if isinstance(value, os.PathLike):
        raise AOpenPhysicalBridgeError("path-like values are forbidden in bridge data")
    if isinstance(value, np.ndarray):
        digest.update(b"array\0")
        digest.update(str(value.dtype).encode("ascii", "strict"))
        digest.update(b"\0")
        digest.update(canonical_json(list(value.shape)).encode("utf-8"))
        digest.update(b"\0")
        if value.dtype.kind == "O":
            for item in value.flat:
                _update_memory_hash(digest, item)
        elif value.dtype.kind in {"U", "S"}:
            for item in value.flat:
                _update_memory_hash(digest, str(item))
        else:
            canonical = np.ascontiguousarray(value)
            digest.update(canonical.tobytes(order="C"))
        return
    if isinstance(value, Mapping):
        digest.update(b"mapping\0")
        encoded: list[tuple[bytes, Any]] = []
        for key, item in value.items():
            key_digest = hashlib.sha256()
            _update_memory_hash(key_digest, key)
            encoded.append((key_digest.digest(), item))
        for key_hash, item in sorted(encoded, key=lambda pair: pair[0]):
            digest.update(key_hash)
            _update_memory_hash(digest, item)
        return
    if isinstance(value, tuple):
        digest.update(b"tuple\0")
        digest.update(str(len(value)).encode("ascii"))
        digest.update(b"\0")
        for item in value:
            _update_memory_hash(digest, item)
        return
    if isinstance(value, list):
        digest.update(b"list\0")
        digest.update(str(len(value)).encode("ascii"))
        digest.update(b"\0")
        for item in value:
            _update_memory_hash(digest, item)
        return
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise AOpenPhysicalBridgeError("bridge data contains a nonfinite scalar")
    if not isinstance(value, (str, int, float, bool, type(None))):
        raise AOpenPhysicalBridgeError(
            f"unsupported in-memory bridge value {type(value).__name__}"
        )
    digest.update(b"scalar\0")
    digest.update(canonical_json(value).encode("utf-8"))
    digest.update(b"\0")


def hash_in_memory(value: Any) -> str:
    digest = hashlib.sha256()
    _update_memory_hash(digest, value)
    return digest.hexdigest()


def _training_sha256(data: PublicTrainingData) -> str:
    return sha256_json(
        {
            "role": data.role,
            "train_inputs_sha256": hash_in_memory(data.train_inputs),
            "train_targets_sha256": hash_in_memory(data.train_targets),
            "fold_sha256": data.fold_sha256,
        }
    )


def _prediction_sha256(data: PublicPredictionData) -> str:
    return sha256_json(
        {
            "role": data.role,
            "test_inputs_sha256": hash_in_memory(data.test_inputs),
            "test_ids_sha256": hash_in_memory(data.test_ids),
            "id_column": data.id_column,
            "prediction_columns": list(data.prediction_columns),
        }
    )


def _costs(resources: Mapping[str, Any]) -> dict[str, float]:
    expected = {"wall_s", "process_cpu_s", "peak_rss_mb", "gpu_s"}
    if not isinstance(resources, Mapping) or set(resources) != expected:
        raise AOpenPhysicalBridgeError("physical resource fields changed")
    source_names = ("process_cpu_s", "wall_s", "peak_rss_mb", "gpu_s")
    if any(
        isinstance(resources[name], bool)
        or not isinstance(resources[name], (int, float))
        for name in source_names
    ):
        raise AOpenPhysicalBridgeError("physical resources must be numeric")
    result = {
        "process_cpu_s": float(resources["process_cpu_s"]),
        "wall_s": float(resources["wall_s"]),
        "max_rss_mb": float(resources["peak_rss_mb"]),
        "gpu_s": float(resources["gpu_s"]),
    }
    if any(not math.isfinite(value) or value < 0 for value in result.values()):
        raise AOpenPhysicalBridgeError("physical resources must be finite and nonnegative")
    return result


def _candidate_identity(candidate: CompiledCandidate) -> dict[str, Any]:
    return {
        "candidate_id": candidate.candidate_id,
        "preset": candidate.preset,
        "tuning_rung": candidate.tuning_rung,
        "tuning_config_sha256": hashlib.sha256(
            candidate.tuning_config_json.encode("utf-8")
        ).hexdigest(),
        "artifact_hashes": dict(candidate.artifact_hashes),
    }


def _evaluation_seed(base_seed: int, agent_seed: int) -> int:
    return int(sha256_json([BRIDGE_VERSION, base_seed, agent_seed])[:8], 16)


def _assert_context_alignment(context: TaskContext, task: PhysicalTask) -> None:
    if (
        context.task_id != task.task_id
        or context.metric != task.metric_name
        or context.metric_direction != task.metric_direction
    ):
        raise AOpenPhysicalBridgeError("A-open context and physical task are not aligned")
    target_family = {
        "binary": "classification",
        "multiclass": "classification",
        "multilabel": "classification",
        "regression": "regression",
        "denoising": "regression",
        "token": "sequence",
    }[task.family]
    if context.target_kind != target_family:
        raise AOpenPhysicalBridgeError("A-open target kind and physical task are not aligned")


def _adapter_from_task_record(value: Any) -> dict[str, Any]:
    expected = {
        "task_id",
        "family",
        "metric_name",
        "metric_direction",
        "class_labels",
        "target_names",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise AOpenPhysicalBridgeError("closed physical-task record is invalid")
    try:
        task = PhysicalTask(
            task_id=value["task_id"],
            family=value["family"],
            metric_name=value["metric_name"],
            metric_direction=value["metric_direction"],
            class_labels=tuple(value["class_labels"]),
            target_names=tuple(value["target_names"]),
        )
        return output_domain_adapter(task)
    except (KeyError, TypeError, PhysicalExecutionError) as exc:
        raise AOpenPhysicalBridgeError("closed physical-task record is invalid") from exc


def _evaluation_payload(
    *,
    request: PublicEvaluationRequest,
    physical_record: Mapping[str, Any],
    evaluator_sha256: str,
    training_sha256: str,
) -> dict[str, Any]:
    payload = {
        "schema_version": BRIDGE_VERSION,
        "role": "jsmb_aopen_physical_public_evaluation",
        "evaluator_sha256": evaluator_sha256,
        "task": request.task.to_dict(),
        "agent_seed": request.agent_seed,
        "evaluation_index": request.evaluation_index,
        "candidate": _candidate_identity(request.candidate),
        "public_training_sha256": training_sha256,
        "evaluation_scope": request.evaluation_scope,
        "physical_record": dict(physical_record),
    }
    return payload | {"record_sha256": sha256_json(payload)}


def _verify_evaluation_payload(
    value: Any,
    *,
    request: FinalizationRequest,
    evaluator_sha256: str,
    training_sha256: str,
    fold_sha256: str,
    physical_task: PhysicalTask,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AOpenPhysicalBridgeError("selected OOF evidence must be one object")
    required = {
        "schema_version",
        "role",
        "evaluator_sha256",
        "task",
        "agent_seed",
        "evaluation_index",
        "candidate",
        "public_training_sha256",
        "evaluation_scope",
        "physical_record",
        "record_sha256",
    }
    if set(value) != required:
        raise AOpenPhysicalBridgeError("selected OOF evidence fields changed")
    unsigned = {key: value[key] for key in required if key != "record_sha256"}
    if value.get("record_sha256") != sha256_json(unsigned):
        raise AOpenPhysicalBridgeError("selected OOF evidence hash is invalid")
    if (
        value.get("schema_version") != BRIDGE_VERSION
        or value.get("role") != "jsmb_aopen_physical_public_evaluation"
        or value.get("evaluator_sha256") != evaluator_sha256
        or value.get("task") != request.task.to_dict()
        or value.get("agent_seed") != request.agent_seed
        or value.get("evaluation_index") != request.selected_evaluation_index
        or value.get("candidate") != _candidate_identity(request.selected_candidate)
        or value.get("public_training_sha256") != training_sha256
        or value.get("evaluation_scope") != "public_validation_only"
    ):
        raise AOpenPhysicalBridgeError("selected OOF evidence is bound to another invocation")
    physical = value.get("physical_record")
    if not isinstance(physical, Mapping):
        raise AOpenPhysicalBridgeError("physical public-evaluation record is absent")
    required_physical = {
        "schema_version",
        "role",
        "task",
        "candidate_id",
        "preset",
        "tuning_rung",
        "output_domain_adapter",
        "validation_metric",
        "selection_data_role",
        "test_predictions_computed",
        "score_accessed",
        "oof_sha256",
        "fold_sha256",
        "artifact_hashes",
        "resource_usage_sha256",
        "oof_predictions",
        "resources",
        "scientific_record_sha256",
    }
    if set(physical) != required_physical:
        raise AOpenPhysicalBridgeError("physical public-evaluation fields changed")
    scientific = {
        key: physical[key]
        for key in required_physical
        if key not in {"oof_predictions", "resources", "scientific_record_sha256"}
    }
    if physical.get("scientific_record_sha256") != stable_hash(scientific):
        raise AOpenPhysicalBridgeError("physical public-evaluation hash is invalid")
    predictions = predictions_from_json(physical["oof_predictions"])
    if prediction_sha256(predictions) != physical.get("oof_sha256"):
        raise AOpenPhysicalBridgeError("physical OOF prediction hash is invalid")
    resources = physical.get("resources")
    if stable_hash(resources) != physical.get("resource_usage_sha256"):
        raise AOpenPhysicalBridgeError("physical resource hash is invalid")
    metric = physical.get("validation_metric")
    if (
        physical.get("role") != "jsmb_public_candidate_evaluation"
        or physical.get("task") != physical_task.to_dict()
        or physical.get("candidate_id") != request.selected_candidate.candidate_id
        or physical.get("preset") != request.selected_candidate.preset
        or physical.get("tuning_rung") != request.selected_candidate.tuning_rung
        or physical.get("output_domain_adapter")
        != output_domain_adapter(physical_task)
        or physical.get("artifact_hashes") != dict(request.selected_candidate.artifact_hashes)
        or physical.get("selection_data_role") != "public_validation_only"
        or physical.get("test_predictions_computed") is not False
        or physical.get("score_accessed") is not False
        or physical.get("fold_sha256") != fold_sha256
        or isinstance(metric, bool)
        or not isinstance(metric, (int, float))
        or not math.isfinite(float(metric))
        or float(metric) != float(request.selected_public_evaluation.metric_value)
    ):
        raise AOpenPhysicalBridgeError("physical public-evaluation identity is invalid")
    _costs(resources)
    return value


def _submission_csv_bytes(submission: Mapping[str, Any]) -> bytes:
    if (
        not isinstance(submission, Mapping)
        or set(submission) != {"columns", "rows"}
        or not isinstance(submission.get("columns"), list)
        or not isinstance(submission.get("rows"), list)
    ):
        raise AOpenPhysicalBridgeError("submission record fields are invalid")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(submission["columns"])
    writer.writerows(submission["rows"])
    return output.getvalue().encode("utf-8")


def _reject_symlink_chain(path: Path) -> None:
    current = Path(path).absolute()
    for item in (current, *current.parents):
        if item.is_symlink():
            raise AOpenPhysicalBridgeError("finalization paths may not traverse symlinks")


def _manifest_hash(value: Mapping[str, Any]) -> str:
    return sha256_json({key: item for key, item in value.items() if key != "manifest_sha256"})


@dataclass(frozen=True)
class FinalizationBundleReceipt:
    output_dir: Path
    manifest: Mapping[str, Any]
    resumed: bool

    @property
    def manifest_sha256(self) -> str:
        return str(self.manifest["manifest_sha256"])

    @property
    def costs(self) -> dict[str, float]:
        return _costs(self.manifest["resources"])


def _expected_finalization_identity(
    *,
    finalizer_sha256: str,
    context: TaskContext,
    task: PhysicalTask,
    training_sha256: str,
    prediction_sha256_value: str,
    request: FinalizationRequest,
    selected_evaluation_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": FINALIZATION_BUNDLE_VERSION,
        "role": "jsmb_closed_public_prediction_bundle",
        "bridge_version": BRIDGE_VERSION,
        "finalizer_sha256": finalizer_sha256,
        "task_context": context.to_dict(),
        "physical_task": task.to_dict(),
        "output_domain_adapter": output_domain_adapter(task),
        "agent_seed": request.agent_seed,
        "selected_evaluation_index": request.selected_evaluation_index,
        "selected_candidate": _candidate_identity(request.selected_candidate),
        "selected_public_evaluation_sha256": selected_evaluation_sha256,
        "public_training_sha256": training_sha256,
        "public_prediction_sha256": prediction_sha256_value,
        "final_refit_scope": "all_public_training_rows",
        "test_input_role": "public_test_inputs_only",
        "private_labels_accessed": False,
        "score_accessed": False,
    }


def verify_finalization_bundle(
    output_dir: str | Path,
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> FinalizationBundleReceipt:
    output = Path(output_dir)
    _reject_symlink_chain(output)
    if not output.is_dir() or {item.name for item in output.iterdir()} != FINALIZATION_FILES:
        raise AOpenPhysicalBridgeError("closed finalization bundle files are incomplete or unexpected")
    if any(item.is_symlink() or not item.is_file() for item in output.iterdir()):
        raise AOpenPhysicalBridgeError("closed finalization artifacts must be regular files")
    manifest_path = output / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AOpenPhysicalBridgeError("closed finalization manifest is invalid") from exc
    if not isinstance(manifest, Mapping):
        raise AOpenPhysicalBridgeError("closed finalization manifest must be one object")
    required_extra = {
        "test_predictions_sha256",
        "submission_json_sha256",
        "submission_csv_sha256",
        "physical_finalization_record",
        "physical_finalization_record_sha256",
        "resources",
        "resource_usage_sha256",
        "manifest_sha256",
    }
    expected_keys = set(FINALIZATION_IDENTITY_FIELDS) | required_extra
    if set(manifest) != expected_keys:
        raise AOpenPhysicalBridgeError("closed finalization manifest fields changed")
    if expected_identity is not None:
        if set(expected_identity) != set(FINALIZATION_IDENTITY_FIELDS) or any(
            manifest.get(key) != value for key, value in expected_identity.items()
        ):
            raise AOpenPhysicalBridgeError("closed finalization bundle belongs to another invocation")
    if (
        manifest.get("schema_version") != FINALIZATION_BUNDLE_VERSION
        or manifest.get("role") != "jsmb_closed_public_prediction_bundle"
        or manifest.get("bridge_version") != BRIDGE_VERSION
        or manifest.get("output_domain_adapter")
        != _adapter_from_task_record(manifest.get("physical_task"))
        or manifest.get("final_refit_scope") != "all_public_training_rows"
        or manifest.get("test_input_role") != "public_test_inputs_only"
        or manifest.get("private_labels_accessed") is not False
        or manifest.get("score_accessed") is not False
    ):
        raise AOpenPhysicalBridgeError("closed finalization safety identity is invalid")
    if (
        isinstance(manifest.get("agent_seed"), bool)
        or manifest.get("agent_seed") not in {0, 1, 2}
        or isinstance(manifest.get("selected_evaluation_index"), bool)
        or not isinstance(manifest.get("selected_evaluation_index"), int)
        or manifest["selected_evaluation_index"] < 0
    ):
        raise AOpenPhysicalBridgeError("closed finalization selection identity is invalid")
    selected_candidate = manifest.get("selected_candidate")
    if not isinstance(selected_candidate, Mapping) or set(selected_candidate) != {
        "candidate_id",
        "preset",
        "tuning_rung",
        "tuning_config_sha256",
        "artifact_hashes",
    }:
        raise AOpenPhysicalBridgeError("closed selected-candidate identity is invalid")
    for name in (
        "finalizer_sha256",
        "selected_public_evaluation_sha256",
        "public_training_sha256",
        "public_prediction_sha256",
        "test_predictions_sha256",
        "submission_json_sha256",
        "submission_csv_sha256",
        "physical_finalization_record_sha256",
        "resource_usage_sha256",
        "manifest_sha256",
    ):
        value = manifest.get(name)
        if not isinstance(value, str) or len(value) != 64 or any(
            char not in "0123456789abcdef" for char in value
        ):
            raise AOpenPhysicalBridgeError(f"closed finalization {name} is not a SHA-256")
    if manifest.get("manifest_sha256") != _manifest_hash(manifest):
        raise AOpenPhysicalBridgeError("closed finalization manifest hash is invalid")
    file_hashes = {
        "test_predictions_sha256": _sha256_bytes((output / "test_predictions.bin").read_bytes()),
        "submission_json_sha256": _sha256_bytes((output / "submission.json").read_bytes()),
        "submission_csv_sha256": _sha256_bytes((output / "submission.csv").read_bytes()),
    }
    if any(manifest.get(key) != value for key, value in file_hashes.items()):
        raise AOpenPhysicalBridgeError("closed finalization artifact hash mismatch")
    try:
        submission = json.loads((output / "submission.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AOpenPhysicalBridgeError("closed submission JSON is invalid") from exc
    if canonical_json(submission).encode("utf-8") + b"\n" != (output / "submission.json").read_bytes():
        raise AOpenPhysicalBridgeError("closed submission JSON is not canonical")
    if _submission_csv_bytes(submission) != (output / "submission.csv").read_bytes():
        raise AOpenPhysicalBridgeError("closed submission CSV disagrees with submission JSON")
    resources = manifest.get("resources")
    _costs(resources)
    if stable_hash(resources) != manifest.get("resource_usage_sha256"):
        raise AOpenPhysicalBridgeError("closed finalization resource hash is invalid")
    physical_record = manifest.get("physical_finalization_record")
    required_physical_fields = {
        "schema_version",
        "role",
        "task",
        "candidate_id",
        "preset",
        "tuning_rung",
        "output_domain_adapter",
        "final_refit_scope",
        "test_input_role",
        "private_labels_accessed",
        "score_accessed",
        "test_sha256",
        "submission_sha256",
        "artifact_hashes",
        "resource_usage_sha256",
    }
    if (
        not isinstance(physical_record, Mapping)
        or set(physical_record) != required_physical_fields
        or stable_hash(physical_record)
        != manifest.get("physical_finalization_record_sha256")
    ):
        raise AOpenPhysicalBridgeError("closed physical finalization record hash is invalid")
    if (
        physical_record.get("role") != "jsmb_public_candidate_finalization"
        or physical_record.get("task") != manifest.get("physical_task")
        or physical_record.get("candidate_id") != selected_candidate.get("candidate_id")
        or physical_record.get("preset") != selected_candidate.get("preset")
        or physical_record.get("tuning_rung") != selected_candidate.get("tuning_rung")
        or physical_record.get("output_domain_adapter")
        != manifest.get("output_domain_adapter")
        or physical_record.get("artifact_hashes")
        != selected_candidate.get("artifact_hashes")
        or physical_record.get("final_refit_scope") != "all_public_training_rows"
        or physical_record.get("test_input_role") != "public_test_inputs_only"
        or physical_record.get("test_sha256") != manifest.get("test_predictions_sha256")
        or physical_record.get("submission_sha256")
        != _sha256_bytes(canonical_json(submission).encode("utf-8"))
        or physical_record.get("resource_usage_sha256")
        != manifest.get("resource_usage_sha256")
        or physical_record.get("private_labels_accessed") is not False
        or physical_record.get("score_accessed") is not False
    ):
        raise AOpenPhysicalBridgeError("closed physical finalization identity is invalid")
    return FinalizationBundleReceipt(output, dict(manifest), resumed=True)


def _materialize_finalization_bundle(
    output_dir: Path,
    *,
    identity: Mapping[str, Any],
    result: PhysicalPublicFinalizationResult,
) -> FinalizationBundleReceipt:
    if stable_hash(result.scientific_payload()) != result.scientific_record_sha256:
        raise AOpenPhysicalBridgeError("physical finalization scientific hash is invalid")
    test_bytes = prediction_bytes(result.test_predictions)
    if _sha256_bytes(test_bytes) != result.test_sha256:
        raise AOpenPhysicalBridgeError("physical finalization prediction hash is invalid")
    submission_bytes = canonical_json(dict(result.submission)).encode("utf-8") + b"\n"
    if stable_hash(result.submission) != result.submission_sha256:
        raise AOpenPhysicalBridgeError("physical finalization submission hash is invalid")
    csv_bytes = _submission_csv_bytes(result.submission)
    resources = result.resources.to_dict()
    physical_record = result.scientific_payload()
    manifest = dict(identity) | {
        "test_predictions_sha256": _sha256_bytes(test_bytes),
        "submission_json_sha256": _sha256_bytes(submission_bytes),
        "submission_csv_sha256": _sha256_bytes(csv_bytes),
        "physical_finalization_record": physical_record,
        "physical_finalization_record_sha256": result.scientific_record_sha256,
        "resources": resources,
        "resource_usage_sha256": stable_hash(resources),
    }
    manifest["manifest_sha256"] = _manifest_hash(manifest)
    manifest_bytes = canonical_json(manifest).encode("utf-8") + b"\n"
    output = Path(output_dir)
    _reject_symlink_chain(output.parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        return verify_finalization_bundle(output, expected_identity=identity)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        (temporary / "test_predictions.bin").write_bytes(test_bytes)
        (temporary / "submission.json").write_bytes(submission_bytes)
        (temporary / "submission.csv").write_bytes(csv_bytes)
        (temporary / "manifest.json").write_bytes(manifest_bytes)
        for path in temporary.iterdir():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
        os.replace(temporary, output)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return FinalizationBundleReceipt(output, manifest, resumed=False)


@dataclass(frozen=True)
class AOpenPhysicalBridge:
    """Bound evaluator/finalizer pair for one task and output bundle."""

    context: TaskContext
    physical_task: PhysicalTask
    training: PublicTrainingData
    prediction: PublicPredictionData
    output_dir: Path
    threads: int = 1
    base_seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.context, TaskContext) or not isinstance(self.physical_task, PhysicalTask):
            raise AOpenPhysicalBridgeError("bridge task records have invalid types")
        _assert_context_alignment(self.context, self.physical_task)
        self.training.validate(self.physical_task)
        self.prediction.validate()
        if (
            isinstance(self.threads, bool)
            or not isinstance(self.threads, int)
            or not 1 <= self.threads <= self.context.max_threads
        ):
            raise AOpenPhysicalBridgeError("bridge threads exceed the frozen task limit")
        if isinstance(self.base_seed, bool) or not isinstance(self.base_seed, int) or self.base_seed < 0:
            raise AOpenPhysicalBridgeError("bridge base seed must be a nonnegative integer")
        output = Path(self.output_dir)
        _reject_symlink_chain(output.parent)
        object.__setattr__(self, "output_dir", output)

    @property
    def public_training_sha256(self) -> str:
        return _training_sha256(self.training)

    @property
    def public_prediction_sha256(self) -> str:
        return _prediction_sha256(self.prediction)

    @property
    def evaluator_sha256(self) -> str:
        return sha256_json(
            {
                "bridge_version": BRIDGE_VERSION,
                "role": "public_candidate_evaluator",
                "task_context": self.context.to_dict(),
                "physical_task": self.physical_task.to_dict(),
                "output_domain_adapter": output_domain_adapter(self.physical_task),
                "public_training_sha256": self.public_training_sha256,
                "threads": self.threads,
                "base_seed": self.base_seed,
                "test_input_capability": False,
            }
        )

    @property
    def finalizer_sha256(self) -> str:
        return sha256_json(
            {
                "bridge_version": BRIDGE_VERSION,
                "role": "selected_candidate_finalizer",
                "task_context": self.context.to_dict(),
                "physical_task": self.physical_task.to_dict(),
                "output_domain_adapter": output_domain_adapter(self.physical_task),
                "public_training_sha256": self.public_training_sha256,
                "public_prediction_sha256": self.public_prediction_sha256,
                "threads": self.threads,
                "base_seed": self.base_seed,
                "final_refit_count": 1,
            }
        )

    def evaluate(self, request: PublicEvaluationRequest) -> PublicEvaluation:
        if not isinstance(request, PublicEvaluationRequest):
            raise AOpenPhysicalBridgeError("bridge evaluator request type is invalid")
        if (
            request.task != self.context
            or request.evaluation_scope != "public_validation_only"
            or request.agent_seed not in {0, 1, 2}
        ):
            raise AOpenPhysicalBridgeError("bridge evaluator request is outside its frozen invocation")
        result = evaluate_public_candidate(
            task=self.physical_task,
            data=self.training,
            candidate=request.candidate,
            seed=_evaluation_seed(self.base_seed, request.agent_seed),
            threads=self.threads,
        )
        physical_record = result.to_record()
        oof_evidence = _evaluation_payload(
            request=request,
            physical_record=physical_record,
            evaluator_sha256=self.evaluator_sha256,
            training_sha256=self.public_training_sha256,
        )
        return PublicEvaluation.success(
            metric_value=result.validation_metric,
            oof_predictions=oof_evidence,
            costs=_costs(result.resources.to_dict()),
        )

    def verify_public_evaluation(
        self,
        request: PublicEvaluationRequest,
        evaluation: PublicEvaluation,
    ) -> np.ndarray:
        """Verify and decode one persisted public OOF evaluation without refitting.

        The JOINT scheduler needs the cheap anchor's row-level public OOF errors
        before it can value an external-data purchase.  This method exposes the
        same hash, invocation, fold, candidate, and prediction checks used by
        finalization, while deliberately providing no public-test inference path.
        """

        if not isinstance(request, PublicEvaluationRequest) or not isinstance(
            evaluation, PublicEvaluation
        ):
            raise AOpenPhysicalBridgeError("public evaluation verification type is invalid")
        if evaluation.status != "complete" or evaluation.metric_value is None:
            raise AOpenPhysicalBridgeError("only a complete public evaluation can be verified")
        selected = _verify_evaluation_payload(
            evaluation.oof_predictions,
            request=FinalizationRequest(
                task=request.task,
                agent_seed=request.agent_seed,
                selected_evaluation_index=request.evaluation_index,
                selected_candidate=request.candidate,
                selected_public_evaluation=evaluation,
            ),
            evaluator_sha256=self.evaluator_sha256,
            training_sha256=self.public_training_sha256,
            fold_sha256=self.training.fold_sha256,
            physical_task=self.physical_task,
        )
        physical = selected["physical_record"]
        assert isinstance(physical, Mapping)  # established by the verifier above
        return predictions_from_json(physical["oof_predictions"])

    def finalize(self, request: FinalizationRequest) -> FinalizationResult:
        if not isinstance(request, FinalizationRequest):
            raise AOpenPhysicalBridgeError("bridge finalizer request type is invalid")
        if (
            request.task != self.context
            or request.evaluation_scope != "public_training_and_validation_only"
            or request.agent_seed not in {0, 1, 2}
        ):
            raise AOpenPhysicalBridgeError("bridge finalizer request is outside its frozen invocation")
        selected = _verify_evaluation_payload(
            request.selected_public_evaluation.oof_predictions,
            request=request,
            evaluator_sha256=self.evaluator_sha256,
            training_sha256=self.public_training_sha256,
            fold_sha256=self.training.fold_sha256,
            physical_task=self.physical_task,
        )
        selected_sha = str(selected["record_sha256"])
        identity = _expected_finalization_identity(
            finalizer_sha256=self.finalizer_sha256,
            context=self.context,
            task=self.physical_task,
            training_sha256=self.public_training_sha256,
            prediction_sha256_value=self.public_prediction_sha256,
            request=request,
            selected_evaluation_sha256=selected_sha,
        )
        if self.output_dir.exists():
            receipt = verify_finalization_bundle(
                self.output_dir, expected_identity=identity
            )
        else:
            physical = refit_public_candidate(
                task=self.physical_task,
                training=self.training,
                prediction=self.prediction,
                candidate=request.selected_candidate,
                seed=_evaluation_seed(self.base_seed, request.agent_seed),
                threads=self.threads,
            )
            receipt = _materialize_finalization_bundle(
                self.output_dir,
                identity=identity,
                result=physical,
            )
        final_oof = {
            "schema_version": BRIDGE_VERSION,
            "role": "jsmb_aopen_selected_public_oof",
            "selected_public_evaluation": dict(selected),
            "closed_prediction_manifest_sha256": receipt.manifest_sha256,
            "test_predictions_sha256": receipt.manifest["test_predictions_sha256"],
            "submission_csv_sha256": receipt.manifest["submission_csv_sha256"],
            "score_accessed": False,
        }
        return FinalizationResult.create(
            oof_predictions=final_oof,
            costs=receipt.costs,
            checkpoint_bytes=None,
        )


__all__ = [
    "AOpenPhysicalBridge",
    "AOpenPhysicalBridgeError",
    "BRIDGE_VERSION",
    "FINALIZATION_FILES",
    "FinalizationBundleReceipt",
    "hash_in_memory",
    "verify_finalization_bundle",
]
