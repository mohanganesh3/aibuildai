#!/usr/bin/env python3
"""Production composition for the public JSMB Track-A pipeline.

This is the concrete seam that the lower-level JSMB modules intentionally do
not own.  It binds prepared-public task data to A-open planning and physical
evaluation, renders the selected compiler output for the pinned released
DataMaster loader boundary, converts a completed released tree into a
``DataStateManifest``, and exposes real ``TrackAExecutors`` callbacks.

The closed AIBuildAI product is never represented here.  ``a_open`` is the
explicit producer identity.  A B0 provider must separately attest that its
source and execution are the released initial baseline; if none is supplied,
the B0-dependent arms fail closed rather than substituting an A-open model.
"""

from __future__ import annotations

import dataclasses
import heapq
import hashlib
import json
import math
import os
import re
import resource
import shutil
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from benchmarks.jsmb_v1.jsmb import AlgorithmManifest, DataStateManifest, TaskSpec

from src.jsmb_aopen import (
    AOpenPlan,
    CandidatePlan,
    CompiledCandidate,
    SarvamTransport,
    TaskContext,
    build_designer_request,
    build_manager_request,
    canonical_json,
    compile_candidate,
    describe_allowlist,
    parse_designer_response,
    parse_manager_response,
    run_mock_planning,
    sha256_json,
    sha256_text,
)
from src.jsmb_aopen_physical_bridge import AOpenPhysicalBridge
from src.jsmb_aopen_runner import (
    FinalizationRequest,
    PublicEvaluation,
    PublicEvaluationRequest,
    ProfileRunResult,
    run_aopen_profile,
)
from src.jsmb_datamaster import (
    CONTROL_ADAPTER_ID,
    PAID_REQUEST_TRANSFORM_ID,
    PINNED_DATAMASTER_COMMIT,
    BoundedLimits,
    DataMasterRunSpec,
    execute as execute_released_datamaster,
    sha256_file,
)
from src.jsmb_datamaster_loader_compiler import (
    COMPILER_GRAMMAR_ID,
    PROPOSAL_SCHEMA_ID,
)
from src.jsmb_datamaster_template import render_datamaster_algorithm
from src.jsmb_datasets import PreparedPublicDataset, load_prepared_public
from src.jsmb_catalog_seed import (
    ApprovedSource,
    CatalogSeedError,
    build_outcome_blind_task_card,
    load_approved_sources,
)
from src.jsmb_checkpoint import (
    CheckpointDescriptor,
    EquivalenceTrial,
    WarmStartTarget,
)
from src.jsmb_mechanisms import (
    FixedCellLattice,
    MechanismCoordinator,
    PriorCellInput,
    SchedulerPriorReceipt,
)
from src.jsmb_physical import PhysicalTask, PublicPredictionData
from src.jsmb_tasks import validate_submission
from src.jsmb_valuation import AnchorDirectPair, ValuationRequest
from src.jsmb_track_a import (
    ArmContext,
    JointPlan,
    PublicExecutionResult,
    TrackABlockSpec,
    TrackAError,
    TrackAExecutors,
)


PRODUCTION_VERSION = "jsmb-production-composition-v4-output-domain"
GRADER_COMMIT = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"
OOF_COVERAGE_VERSION = "jsmb-public-oof-source-coverage-v1"
_PUBLIC_DESCRIPTOR_ROW_CAP = 20_000
_SOURCE_DESCRIPTOR_ROW_CAP = 256
_SOURCE_DESCRIPTOR_CHUNK_BYTES = 4096
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_COST_KEYS = ("process_cpu_s", "wall_s", "max_rss_mb", "gpu_s")
_USAGE_KEYS = ("input_tokens", "output_tokens", "inr")


class ProductionWiringError(RuntimeError):
    """A production component could not be bound without weakening evidence."""


class ReleasedBaselineUnavailable(ProductionWiringError):
    """No bounded released-initial B0 implementation was supplied."""


class DataMasterEvidenceError(ProductionWiringError):
    """A released DataMaster result lacks the evidence needed for a data state."""


class MeteredDataMasterFailure(ProductionWiringError):
    """A DataMaster failure whose content-free ledger delta was preserved."""

    def __init__(
        self,
        *,
        failure_class: str,
        costs: Mapping[str, Any],
        sarvam_usage: Mapping[str, Any],
    ) -> None:
        self.failure_class = _require_identifier(
            failure_class, "DataMaster failure class"
        )
        self.costs = _normalize_numbers(
            costs, _COST_KEYS, "failed DataMaster costs"
        )
        self.sarvam_usage = _normalize_numbers(
            sarvam_usage, _USAGE_KEYS, "failed DataMaster usage"
        )
        super().__init__(
            "released DataMaster execution failed after content-free metering"
        )


class ProductionResumeError(ProductionWiringError, TrackAError):
    """Existing production artifacts differ from the requested invocation."""


def _canonical_bytes(value: Any) -> bytes:
    try:
        return (
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ProductionWiringError(
            "production evidence is not canonical JSON"
        ) from exc


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value).rstrip(b"\n")).hexdigest()


def _require_sha(value: str, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ProductionWiringError(f"{name} must be a lowercase SHA-256")
    return value


def _require_identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ProductionWiringError(f"{name} must be a bounded safe identifier")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = Path(path).read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProductionResumeError(f"invalid JSON artifact: {path.name}") from exc
    if not isinstance(value, dict):
        raise ProductionResumeError(f"JSON artifact is not an object: {path.name}")
    return value


def _write_once(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise ProductionResumeError(
                f"immutable production artifact drifted: {path.name}"
            )
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _write_once_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_once(path, _canonical_bytes(dict(value)))


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _inside(path: Path, root: Path, name: str, *, file: bool = True) -> Path:
    candidate = _absolute(path)
    boundary = _absolute(root)
    try:
        candidate.relative_to(boundary)
    except ValueError as exc:
        raise ProductionWiringError(f"{name} escapes its isolated arm output") from exc
    if candidate.is_symlink() or (file and not candidate.is_file()):
        raise ProductionWiringError(f"{name} is not one regular in-arm file")
    return candidate


def _normalize_numbers(
    value: Mapping[str, Any], keys: Sequence[str], name: str
) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(value) != set(keys):
        raise ProductionWiringError(f"{name} must contain exactly {list(keys)}")
    output: dict[str, float] = {}
    for key in keys:
        item = value[key]
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            or float(item) < 0.0
        ):
            raise ProductionWiringError(f"{name}.{key} must be finite and nonnegative")
        output[key] = float(item)
    return output


def _zero_costs() -> dict[str, float]:
    return {key: 0.0 for key in _COST_KEYS}


def _zero_usage() -> dict[str, float]:
    return {key: 0.0 for key in _USAGE_KEYS}


def _sum_costs(*values: Mapping[str, Any]) -> dict[str, float]:
    rows = [_normalize_numbers(value, _COST_KEYS, "costs") for value in values]
    return {
        "process_cpu_s": sum(row["process_cpu_s"] for row in rows),
        "wall_s": sum(row["wall_s"] for row in rows),
        "max_rss_mb": max((row["max_rss_mb"] for row in rows), default=0.0),
        "gpu_s": sum(row["gpu_s"] for row in rows),
    }


def _sum_usage(*values: Mapping[str, Any]) -> dict[str, float]:
    rows = [_normalize_numbers(value, _USAGE_KEYS, "sarvam_usage") for value in values]
    return {key: sum(row[key] for row in rows) for key in _USAGE_KEYS}


def _usage_delta(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, float]:
    left = _normalize_numbers(before, _USAGE_KEYS, "usage snapshot")
    right = _normalize_numbers(after, _USAGE_KEYS, "usage snapshot")
    result = {key: right[key] - left[key] for key in _USAGE_KEYS}
    if any(value < -1e-12 for value in result.values()):
        raise ProductionWiringError("usage counter moved backwards")
    return {key: max(0.0, value) for key, value in result.items()}


def _max_rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB; macOS reports bytes.
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


@dataclasses.dataclass(frozen=True)
class ReleasedBaselineDescriptor:
    """Outcome-free identity for one genuinely released initial algorithm."""

    algorithm_id: str
    algorithm_source: str
    algorithm_source_sha256: str
    provider_sha256: str

    @classmethod
    def create(
        cls, *, algorithm_id: str, algorithm_source: str, provider_sha256: str
    ) -> "ReleasedBaselineDescriptor":
        result = cls(
            algorithm_id=algorithm_id,
            algorithm_source=algorithm_source,
            algorithm_source_sha256=sha256_text(algorithm_source),
            provider_sha256=provider_sha256,
        )
        result.validate()
        return result

    def validate(self) -> None:
        _require_identifier(self.algorithm_id, "released baseline algorithm_id")
        if (
            not isinstance(self.algorithm_source, str)
            or not self.algorithm_source.strip()
        ):
            raise ProductionWiringError("released baseline source must be nonempty")
        if sha256_text(self.algorithm_source) != self.algorithm_source_sha256:
            raise ProductionWiringError("released baseline source hash changed")
        _require_sha(self.provider_sha256, "released baseline provider_sha256")


@dataclasses.dataclass(frozen=True)
class ReleasedBaselineRun:
    descriptor: ReleasedBaselineDescriptor
    public_metric_value: float
    predictions_path: Path
    submission_path: Path
    costs: Mapping[str, float]
    sarvam_usage: Mapping[str, float]

    def validate(self, *, output_dir: Path, prepared: PreparedPublicDataset) -> None:
        self.descriptor.validate()
        if (
            isinstance(self.public_metric_value, bool)
            or not isinstance(self.public_metric_value, (int, float))
            or not math.isfinite(float(self.public_metric_value))
        ):
            raise ProductionWiringError("released baseline metric is invalid")
        _inside(self.predictions_path, output_dir, "released baseline predictions")
        submission = _inside(
            self.submission_path, output_dir, "released baseline submission"
        )
        validate_submission(submission, prepared.manifest)
        _normalize_numbers(self.costs, _COST_KEYS, "released baseline costs")
        _normalize_numbers(self.sarvam_usage, _USAGE_KEYS, "released baseline usage")


class ReleasedInitialBaselineProvider(Protocol):
    @property
    def descriptor(self) -> ReleasedBaselineDescriptor:
        ...

    def run(
        self,
        *,
        prepared: PreparedPublicDataset,
        output_dir: Path,
        training_seed: int,
        threads: int,
    ) -> ReleasedBaselineRun:
        ...


class _UnavailableBaseline:
    @property
    def descriptor(self) -> ReleasedBaselineDescriptor:
        return ReleasedBaselineDescriptor.create(
            algorithm_id="released_initial_unavailable",
            algorithm_source="# released initial baseline unavailable\n",
            provider_sha256=_stable_hash(
                {"version": PRODUCTION_VERSION, "state": "baseline_unavailable"}
            ),
        )

    def run(self, **_kwargs: Any) -> ReleasedBaselineRun:
        raise ReleasedBaselineUnavailable(
            "no bounded released-initial baseline provider was supplied; refusing an A-open substitute"
        )


class DataMasterRunner(Protocol):
    def __call__(self, spec: DataMasterRunSpec) -> Mapping[str, Any]:
        ...


@dataclasses.dataclass(frozen=True)
class AnchorOOFEvidence:
    """Hash-bound public OOF evidence from the mandatory cheap A-open anchor."""

    algorithm_id: str
    task: PhysicalTask
    train_inputs: Any
    train_targets: Any
    oof_predictions: np.ndarray
    public_evaluation_sha256: str
    public_training_sha256: str
    oof_predictions_sha256: str

    def validate(self) -> None:
        _require_identifier(self.algorithm_id, "anchor algorithm_id")
        self.task.validate()
        for name in (
            "public_evaluation_sha256",
            "public_training_sha256",
            "oof_predictions_sha256",
        ):
            _require_sha(getattr(self, name), name)
        rows = _leading_row_count(self.train_inputs, "public train inputs")
        if rows < 2 or _leading_row_count(
            self.train_targets, "public train targets"
        ) != rows:
            raise ProductionWiringError("anchor public training rows are misaligned")
        predictions = np.asarray(self.oof_predictions)
        if predictions.ndim < 1 or predictions.shape[0] != rows:
            raise ProductionWiringError("anchor OOF predictions are misaligned")
        if predictions.dtype.kind not in {"U", "S", "O"} and not np.isfinite(
            np.asarray(predictions, dtype=np.float64)
        ).all():
            raise ProductionWiringError("anchor OOF predictions are nonfinite")


def _leading_row_count(value: Any, name: str) -> int:
    if isinstance(value, Mapping):
        lengths = {_leading_row_count(item, name) for item in value.values()}
        if len(lengths) != 1:
            raise ProductionWiringError(f"{name} mapping columns are misaligned")
        return next(iter(lengths))
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        raise ProductionWiringError(f"{name} must be a row container")
    try:
        length = len(value)
    except (TypeError, AttributeError) as exc:
        raise ProductionWiringError(f"{name} has no leading row dimension") from exc
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ProductionWiringError(f"{name} is empty or invalid")
    return length


def _row_at(value: Any, index: int) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _row_at(item, index)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return value[index]


def _row_bytes(value: Any) -> bytes:
    """Canonical in-memory row bytes used only to derive numeric descriptors."""

    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        return b"text\0" + value.encode("utf-8", "surrogatepass")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return b"bytes\0" + bytes(value)
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        header = _canonical_bytes(
            {"dtype": str(array.dtype), "shape": list(array.shape)}
        )
        if array.dtype.kind in {"O", "U", "S"}:
            pieces = [_row_bytes(item) for item in array.reshape(-1).tolist()]
            return b"array-text\0" + header + b"".join(
                len(piece).to_bytes(8, "big") + piece for piece in pieces
            )
        return b"array\0" + header + np.ascontiguousarray(array).tobytes(order="C")
    if isinstance(value, Mapping):
        pieces: list[bytes] = []
        for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
            key_bytes = str(key).encode("utf-8", "surrogatepass")
            item_bytes = _row_bytes(item)
            pieces.append(
                len(key_bytes).to_bytes(4, "big")
                + key_bytes
                + len(item_bytes).to_bytes(8, "big")
                + item_bytes
            )
        return b"mapping\0" + b"".join(pieces)
    if isinstance(value, (list, tuple)):
        pieces = [_row_bytes(item) for item in value]
        return b"sequence\0" + b"".join(
            len(piece).to_bytes(8, "big") + piece for piece in pieces
        )
    if isinstance(value, (type(None), bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ProductionWiringError("public descriptor row contains a nonfinite value")
        return b"scalar\0" + _canonical_bytes(value)
    raise ProductionWiringError(
        f"unsupported public descriptor row type: {type(value).__name__}"
    )


def _byte_descriptor(payload: bytes) -> tuple[float, ...]:
    data = np.frombuffer(payload or b"\0", dtype=np.uint8).astype(np.float64)
    scaled = data / 255.0
    histogram = np.bincount(data.astype(np.uint8), minlength=256).astype(np.float64)
    probabilities = histogram[histogram > 0] / float(len(data))
    entropy = float(-np.sum(probabilities * np.log2(probabilities)) / 8.0)
    descriptor = (
        math.log1p(len(payload)),
        float(np.mean(scaled)),
        float(np.std(scaled)),
        float(np.min(scaled)),
        float(np.quantile(scaled, 0.25)),
        float(np.quantile(scaled, 0.50)),
        float(np.quantile(scaled, 0.75)),
        float(np.max(scaled)),
        float(np.mean(((data >= 65) & (data <= 90)) | ((data >= 97) & (data <= 122)))),
        float(np.mean((data >= 48) & (data <= 57))),
        float(np.mean(np.isin(data, (9, 10, 13, 32)))),
        float(np.mean(((data >= 33) & (data <= 47)) | ((data >= 58) & (data <= 64)))),
        float(np.mean(data == 0)),
        float(np.mean(data >= 128)),
        entropy,
        float(np.count_nonzero(histogram) / 256.0),
    )
    if len(descriptor) != 16 or not all(math.isfinite(item) for item in descriptor):
        raise ProductionWiringError("descriptor construction produced invalid values")
    return descriptor


def _public_descriptor_sample(
    train_inputs: Any,
) -> tuple[tuple[int, ...], tuple[tuple[float, ...], ...], int]:
    total = _leading_row_count(train_inputs, "public train inputs")
    heap: list[tuple[int, int, int, tuple[float, ...]]] = []
    for index in range(total):
        payload = _row_bytes(_row_at(train_inputs, index))
        rank = int.from_bytes(
            hashlib.sha256(
                b"jsmb-public-descriptor-v1\0"
                + index.to_bytes(8, "big")
                + payload
            ).digest(),
            "big",
        )
        item = (-rank, -index, index, _byte_descriptor(payload))
        if len(heap) < _PUBLIC_DESCRIPTOR_ROW_CAP:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    selected = sorted(heap, key=lambda item: item[2])
    return (
        tuple(item[2] for item in selected),
        tuple(item[3] for item in selected),
        total,
    )


def _same_label(left: Any, right: Any) -> bool:
    try:
        result = left == right
        return bool(result) if isinstance(result, (bool, np.bool_)) else False
    except Exception:
        return False


def _label_indices(targets: np.ndarray, labels: tuple[Any, ...]) -> np.ndarray:
    if targets.ndim != 1:
        raise ProductionWiringError("classification targets must be one-dimensional")
    output: list[int] = []
    for target in targets.tolist():
        matches = [index for index, label in enumerate(labels) if _same_label(target, label)]
        if len(matches) != 1:
            raise ProductionWiringError("public target is outside the frozen class schema")
        output.append(matches[0])
    return np.asarray(output, dtype=np.int64)


def _per_row_oof_losses(evidence: AnchorOOFEvidence) -> np.ndarray:
    evidence.validate()
    task = evidence.task
    targets = np.asarray(evidence.train_targets)
    predictions = np.asarray(evidence.oof_predictions)
    rows = _leading_row_count(evidence.train_targets, "public train targets")
    epsilon = 1e-12
    if task.family in {"binary", "multiclass"}:
        probabilities = np.asarray(predictions, dtype=np.float64)
        if probabilities.shape != (rows, len(task.class_labels)):
            raise ProductionWiringError("classification OOF probabilities have the wrong shape")
        indices = _label_indices(targets, task.class_labels)
        losses = -np.log(np.clip(probabilities[np.arange(rows), indices], epsilon, 1.0))
    elif task.family == "multilabel":
        expected = np.asarray(targets, dtype=np.float64)
        probabilities = np.asarray(predictions, dtype=np.float64)
        if expected.shape != probabilities.shape or expected.ndim != 2:
            raise ProductionWiringError("multilabel OOF values have the wrong shape")
        if not np.isin(expected, (0.0, 1.0)).all():
            raise ProductionWiringError("multilabel public targets must be binary")
        probabilities = np.clip(probabilities, epsilon, 1.0 - epsilon)
        losses = np.mean(
            -(expected * np.log(probabilities) + (1.0 - expected) * np.log(1.0 - probabilities)),
            axis=1,
        )
    elif task.family in {"regression", "denoising"}:
        expected = np.asarray(targets, dtype=np.float64)
        values = np.asarray(predictions, dtype=np.float64)
        if expected.ndim == 1 and values.shape == (rows, 1):
            values = values[:, 0]
        if expected.shape != values.shape or expected.shape[0] != rows:
            raise ProductionWiringError("regression OOF values have the wrong shape")
        if task.metric_name in {"rmsle", "mean_columnwise_rmsle"}:
            differences = np.log1p(np.maximum(values, 0.0)) - np.log1p(
                np.maximum(expected, 0.0)
            )
        else:
            differences = values - expected
        losses = np.square(differences).reshape(rows, -1).mean(axis=1)
    elif task.family == "token":
        expected = np.asarray(targets, dtype=str)
        values = np.asarray(predictions, dtype=str)
        if expected.shape != (rows,) or values.shape != (rows,):
            raise ProductionWiringError("token OOF values have the wrong shape")
        losses = (values != expected).astype(np.float64)
    else:  # PhysicalTask.validate makes this unreachable.
        raise ProductionWiringError("unsupported public OOF loss family")
    losses = np.asarray(losses, dtype=np.float64)
    if losses.shape != (rows,) or not np.isfinite(losses).all() or (losses < 0).any():
        raise ProductionWiringError("row-level public OOF losses are invalid")
    return losses


_TEXT_SOURCE_SUFFIXES = frozenset(
    {".csv", ".tsv", ".txt", ".json", ".jsonl", ".md", ".xml", ".html"}
)


def _materialized_files(root: Path) -> tuple[Path, ...]:
    if root.is_file():
        return (root,)
    return tuple(sorted(path for path in root.rglob("*") if path.is_file()))


def _source_records(path: Path) -> Iterator[tuple[str, int, bytes]]:
    base = path if path.is_dir() else path.parent
    for file_path in _materialized_files(path):
        relative = file_path.relative_to(base).as_posix()
        ordinal = 0
        with file_path.open("rb") as handle:
            if file_path.suffix.casefold() in _TEXT_SOURCE_SUFFIXES:
                for line in handle:
                    for start in range(0, max(1, len(line)), _SOURCE_DESCRIPTOR_CHUNK_BYTES):
                        chunk = line[start : start + _SOURCE_DESCRIPTOR_CHUNK_BYTES]
                        if chunk:
                            yield relative, ordinal, chunk
                            ordinal += 1
            else:
                while True:
                    chunk = handle.read(_SOURCE_DESCRIPTOR_CHUNK_BYTES)
                    if not chunk:
                        break
                    yield relative, ordinal, chunk
                    ordinal += 1


def _source_descriptor_sample(
    source: ApprovedSource,
) -> tuple[tuple[tuple[float, ...], ...], int]:
    heap: list[tuple[int, int, tuple[float, ...]]] = []
    total = 0
    for relative, ordinal, payload in _source_records(source.materialized_path):
        total += 1
        rank = int.from_bytes(
            hashlib.sha256(
                b"jsmb-source-descriptor-v1\0"
                + source.candidate.candidate_id.encode("utf-8")
                + b"\0"
                + relative.encode("utf-8")
                + b"\0"
                + ordinal.to_bytes(8, "big")
                + payload
            ).digest(),
            "big",
        )
        item = (-rank, -ordinal, _byte_descriptor(payload))
        if len(heap) < _SOURCE_DESCRIPTOR_ROW_CAP:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    if not heap:
        raise ProductionWiringError("approved source produced no descriptor records")
    return tuple(item[2] for item in sorted(heap, reverse=True)), total


@dataclasses.dataclass(frozen=True)
class MechanismEvidence:
    """Outcome-public-only evidence available before U3 purchases a cell."""

    cell_inputs: Mapping[tuple[str, str], PriorCellInput]
    transfer_pairs: tuple[AnchorDirectPair, ...] = ()
    public_context: Mapping[str, Any] = dataclasses.field(default_factory=dict)


class MechanismEvidenceProvider(Protocol):
    @property
    def provider_sha256(self) -> str:
        ...

    def build(
        self,
        *,
        task_id: str,
        algorithms: tuple[str, ...],
        data_states: tuple[str, ...],
        anchor_algorithm_id: str,
        baseline_data_id: str,
        expected_costs: Mapping[tuple[str, str], float],
        anchor_evidence: AnchorOOFEvidence,
    ) -> MechanismEvidence:
        ...


class ExplicitAbstentionMechanismProvider:
    """Fail-honest default when no approved external source is materialized yet."""

    @property
    def provider_sha256(self) -> str:
        return _stable_hash(
            {
                "version": PRODUCTION_VERSION,
                "role": "explicit_training_free_valuation_abstention",
                "reason": "non_external_transform_not_coverage_valuable",
            }
        )

    def build(
        self,
        *,
        task_id: str,
        algorithms: tuple[str, ...],
        data_states: tuple[str, ...],
        anchor_algorithm_id: str,
        baseline_data_id: str,
        expected_costs: Mapping[tuple[str, str], float],
        anchor_evidence: AnchorOOFEvidence,
    ) -> MechanismEvidence:
        anchor_evidence.validate()
        if anchor_evidence.algorithm_id != anchor_algorithm_id:
            raise ProductionWiringError("anchor abstention evidence identity differs")
        del expected_costs
        return MechanismEvidence(
            cell_inputs={
                (algorithm_id, data_state_id): (
                    PriorCellInput()
                    if data_state_id == baseline_data_id
                    else PriorCellInput(
                        abstention_reason=(
                            "non_external_transform_not_coverage_valuable"
                        )
                    )
                )
                for algorithm_id in algorithms
                for data_state_id in data_states
            },
            public_context={
                "task_id": task_id,
                "source_scope": "released_datamaster_transform_generator",
                "external_source_admitted_before_purchase": False,
                "anchor_public_evaluation_sha256": (
                    anchor_evidence.public_evaluation_sha256
                ),
                "anchor_oof_predictions_sha256": (
                    anchor_evidence.oof_predictions_sha256
                ),
            },
        )


class ApprovedSourceOOFMechanismProvider:
    """Value approved sources from the cheap anchor's public OOF error regions.

    The provider never parses source labels and never transfers the anchor prior
    to another model without prespecified calibration pairs.  Multiple approved
    materializations form one provenance-bound candidate pool because the fixed
    JOINT lattice has one released-DataMaster data state.
    """

    def __init__(
        self,
        *,
        data_root: Path,
        task_id: str,
        approved_sources_root: Path | None = None,
    ) -> None:
        self._data_root = _absolute(data_root)
        self._task_id = _require_identifier(task_id, "mechanism task_id")
        self._approved_root = (
            _absolute(approved_sources_root)
            if approved_sources_root is not None
            else self._data_root / ".jsmb_approved_sources" / task_id
        )
        card, public_manifest = build_outcome_blind_task_card(
            self._data_root, self._task_id
        )
        self._card_id = card.card_id
        self._public_manifest_sha256 = public_manifest.manifest_sha256
        sources = load_approved_sources(self._approved_root, card)
        self._source_receipts = self._receipt_identities(sources)
        self._provider_sha256 = _stable_hash(
            {
                "version": OOF_COVERAGE_VERSION,
                "role": "approved_source_public_oof_coverage_provider",
                "task_id": self._task_id,
                "task_card_id": self._card_id,
                "public_manifest_sha256": self._public_manifest_sha256,
                "descriptor_dimension": 16,
                "public_descriptor_row_cap": _PUBLIC_DESCRIPTOR_ROW_CAP,
                "source_descriptor_row_cap_per_source": _SOURCE_DESCRIPTOR_ROW_CAP,
                "source_receipts": list(self._source_receipts),
                "anchor_transfer": "disabled_without_prespecified_direct_pairs",
            }
        )

    @staticmethod
    def _receipt_identities(
        sources: Sequence[ApprovedSource],
    ) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "candidate_id": item.candidate.candidate_id,
                "content_sha256": item.candidate.content_sha256,
                "license_id": item.candidate.license_id,
                "license_text_sha256": item.candidate.license_text_sha256,
                "source_manifest_sha256": item.candidate.manifest_sha256,
                "overlap_audit_sha256": item.candidate.overlap_audit_sha256,
                "approval_sha256": item.approval_sha256,
                "estimated_bytes": item.candidate.estimated_bytes,
            }
            for item in sources
        )

    def _verified_sources(self) -> tuple[ApprovedSource, ...]:
        try:
            card, public_manifest = build_outcome_blind_task_card(
                self._data_root, self._task_id
            )
            sources = load_approved_sources(self._approved_root, card)
        except CatalogSeedError as exc:
            raise ProductionResumeError(
                "approved source materialization or evidence failed re-verification"
            ) from exc
        if (
            card.card_id != self._card_id
            or public_manifest.manifest_sha256 != self._public_manifest_sha256
        ):
            raise ProductionResumeError(
                "public task/source-search card changed after mechanism freeze"
            )
        if self._receipt_identities(sources) != self._source_receipts:
            raise ProductionResumeError(
                "approved source or licence/overlap receipt changed after mechanism freeze"
            )
        return sources

    @property
    def provider_sha256(self) -> str:
        return self._provider_sha256

    def build(
        self,
        *,
        task_id: str,
        algorithms: tuple[str, ...],
        data_states: tuple[str, ...],
        anchor_algorithm_id: str,
        baseline_data_id: str,
        expected_costs: Mapping[tuple[str, str], float],
        anchor_evidence: AnchorOOFEvidence,
    ) -> MechanismEvidence:
        if task_id != self._task_id or anchor_algorithm_id not in algorithms:
            raise ProductionWiringError("OOF provider differs from the fixed lattice")
        if baseline_data_id not in data_states or set(expected_costs) != {
            (algorithm, state)
            for algorithm in algorithms
            for state in data_states
        }:
            raise ProductionWiringError("OOF provider received an incomplete lattice")
        anchor_evidence.validate()
        if (
            anchor_evidence.algorithm_id != anchor_algorithm_id
            or anchor_evidence.task.task_id != task_id
        ):
            raise ProductionWiringError("public OOF anchor is bound to another cell")
        sources = self._verified_sources()
        cells: dict[tuple[str, str], PriorCellInput] = {}
        for algorithm in algorithms:
            for state in data_states:
                cells[(algorithm, state)] = (
                    PriorCellInput()
                    if state == baseline_data_id
                    else PriorCellInput(
                        abstention_reason=(
                            "no_eligible_external_source"
                            if not sources
                            else "anchor_transfer_uncalibrated"
                        )
                    )
                )

        context: dict[str, Any] = {
            "task_id": task_id,
            "role": "training_free_public_oof_source_coverage",
            "descriptor_version": OOF_COVERAGE_VERSION,
            "descriptor_dimension": 16,
            "task_card_id": self._card_id,
            "anchor_algorithm_id": anchor_algorithm_id,
            "anchor_public_evaluation_sha256": (
                anchor_evidence.public_evaluation_sha256
            ),
            "anchor_public_training_sha256": anchor_evidence.public_training_sha256,
            "anchor_oof_predictions_sha256": anchor_evidence.oof_predictions_sha256,
            "approved_source_receipt_root_sha256": _stable_hash(
                list(self._source_receipts)
            ),
            "approved_source_receipts": list(self._source_receipts),
            "eligible_source_count": len(sources),
            "anchor_transfer_policy": "disabled_without_prespecified_direct_pairs",
            "public_outcome_scope": "public_validation_oof_only",
            "source_labels_parsed": False,
        }
        if not sources:
            context.update(
                {
                    "valuation_status": "abstained_no_eligible_external_source",
                    "external_source_admitted_before_purchase": False,
                }
            )
            return MechanismEvidence(cell_inputs=cells, public_context=context)

        all_losses = _per_row_oof_losses(anchor_evidence)
        indices, public_descriptors, public_total = _public_descriptor_sample(
            anchor_evidence.train_inputs
        )
        sampled_losses = tuple(float(all_losses[index]) for index in indices)
        source_descriptors: list[tuple[float, ...]] = []
        source_descriptor_receipts: list[dict[str, Any]] = []
        for source in sources:
            descriptors, total_records = _source_descriptor_sample(source)
            source_descriptors.extend(descriptors)
            source_descriptor_receipts.append(
                {
                    "candidate_id": source.candidate.candidate_id,
                    "sampled_descriptor_rows": len(descriptors),
                    "materialized_descriptor_records": total_records,
                    "descriptor_sha256": _stable_hash(
                        [list(row) for row in descriptors]
                    ),
                    "content_sha256": source.candidate.content_sha256,
                    "license_id": source.candidate.license_id,
                    "license_text_sha256": source.candidate.license_text_sha256,
                    "overlap_audit_sha256": source.candidate.overlap_audit_sha256,
                    "approval_sha256": source.approval_sha256,
                }
            )
        if not source_descriptors:
            raise ProductionWiringError("approved sources yielded no coverage descriptors")
        licenses = sorted(
            {str(source.candidate.license_id) for source in sources if source.candidate.license_id}
        )
        if not licenses:
            raise ProductionWiringError("approved source is missing its licence identity")
        licence_identity = ";".join(licenses)
        if len(licence_identity) > 240:
            licence_identity = "approved-license-set-" + _stable_hash(licenses)
        for state in data_states:
            if state == baseline_data_id:
                continue
            request = ValuationRequest(
                task_id=task_id,
                algorithm_id=anchor_algorithm_id,
                source_id=state,
                oof_losses=sampled_losses,
                public_descriptors=public_descriptors,
                source_descriptors=tuple(source_descriptors),
                estimated_cost_s=float(expected_costs[(anchor_algorithm_id, state)]),
                source_license=licence_identity,
                approved=True,
                overlap_audit_passed=True,
            )
            request.validate()
            cells[(anchor_algorithm_id, state)] = PriorCellInput(
                valuation_request=request
            )
        context.update(
            {
                "valuation_status": "anchor_public_oof_coverage_computed",
                "external_source_admitted_before_purchase": True,
                "public_descriptor_total_rows": public_total,
                "public_descriptor_sampled_rows": len(indices),
                "public_descriptor_sampling": "lowest_sha256_rank_outcome_blind",
                "public_descriptor_sha256": _stable_hash(
                    [list(row) for row in public_descriptors]
                ),
                "sampled_public_oof_loss_sha256": _stable_hash(list(sampled_losses)),
                "source_descriptor_sha256": _stable_hash(
                    [list(row) for row in source_descriptors]
                ),
                "source_descriptor_receipts": source_descriptor_receipts,
            }
        )
        return MechanismEvidence(cell_inputs=cells, public_context=context)


@dataclasses.dataclass(frozen=True)
class ProductionConfig:
    task_id: str
    agent_seed: int
    training_seed: int
    data_root: Path
    output_root: Path
    reference_dir: Path
    planner_mode: str = "deterministic_mock"
    planner_transport: Any = None
    baseline_provider: ReleasedInitialBaselineProvider | None = None
    datamaster_runner: DataMasterRunner = execute_released_datamaster
    datamaster_usage_snapshot: Callable[[], Mapping[str, Any]] | None = None
    allow_unmetered_mock: bool = False
    fidelity: str = "full"
    threads: int = 8
    gpu_device: int | None = None
    joint_budget_s: float = 5400.0
    # Root A-open anchor + bounded model/data probes. The shared live gateway
    # separately enforces at most sixteen DataMaster calls across D, SEQ, and
    # JOINT, so U3 may stop without being forced to spend its full allowance.
    joint_max_steps: int = 7
    joint_datamaster_tree_ceiling: int = 2
    expected_cell_cost_s: float = 600.0
    approved_sources_root: Path | None = None
    mechanism_provider: MechanismEvidenceProvider | None = None
    checkpoint_equivalence_trials: tuple[EquivalenceTrial, ...] = ()

    def validate(self) -> None:
        _require_identifier(self.task_id, "task_id")
        if self.agent_seed not in {0, 1, 2}:
            raise ProductionWiringError("agent_seed must be 0, 1, or 2")
        if (
            isinstance(self.training_seed, bool)
            or not isinstance(self.training_seed, int)
            or self.training_seed < 0
        ):
            raise ProductionWiringError("training_seed must be nonnegative")
        if self.planner_mode not in {"deterministic_mock", "manager_designer"}:
            raise ProductionWiringError("planner mode is unsupported")
        if self.planner_mode == "manager_designer" and self.planner_transport is None:
            raise ProductionWiringError(
                "live manager/designer mode requires a transport"
            )
        if self.fidelity not in {"full", "low"}:
            raise ProductionWiringError("fidelity must be full or low")
        if isinstance(self.threads, bool) or not 1 <= self.threads <= 8:
            raise ProductionWiringError(
                "production threads must be between one and eight"
            )
        if self.gpu_device is not None and self.gpu_device not in {1, 2, 3}:
            raise ProductionWiringError("only GPU 1, 2, or 3 may be selected")
        if not callable(self.datamaster_runner):
            raise ProductionWiringError("datamaster_runner must be callable")
        if self.datamaster_usage_snapshot is not None and not callable(
            self.datamaster_usage_snapshot
        ):
            raise ProductionWiringError("DataMaster usage snapshot must be callable")
        for trial in self.checkpoint_equivalence_trials:
            if not isinstance(trial, EquivalenceTrial):
                raise ProductionWiringError(
                    "checkpoint equivalence evidence has an invalid record"
                )
            trial.validate()
        if (
            not math.isfinite(float(self.joint_budget_s))
            or float(self.joint_budget_s) <= 0
            or isinstance(self.joint_max_steps, bool)
            or not isinstance(self.joint_max_steps, int)
            or self.joint_max_steps < 1
            or not math.isfinite(float(self.expected_cell_cost_s))
            or float(self.expected_cell_cost_s) <= 0
        ):
            raise ProductionWiringError(
                "joint budget, steps, or expected cost is invalid"
            )
        if (
            isinstance(self.joint_datamaster_tree_ceiling, bool)
            or not isinstance(self.joint_datamaster_tree_ceiling, int)
            or not 0 <= self.joint_datamaster_tree_ceiling <= 2
        ):
            raise ProductionWiringError(
                "joint DataMaster tree ceiling must be zero, one, or two"
            )
        for name, path in (
            ("data_root", self.data_root),
            ("reference_dir", self.reference_dir),
        ):
            if not _absolute(path).is_dir():
                raise ProductionWiringError(f"{name} is not a directory")
        public = _absolute(self.data_root) / self.task_id / "prepared" / "public"
        if not public.is_dir() or (public.parent / "private").exists():
            raise ProductionWiringError(
                "production requires prepared/public and forbids prepared/private"
            )
        output = _absolute(self.output_root)
        if public == output or public in output.parents or output in public.parents:
            raise ProductionWiringError(
                "public and production output trees must be disjoint"
            )
        approved = self.resolved_approved_sources_root
        if self.approved_sources_root is not None and (
            approved.is_symlink() or not approved.is_dir()
        ):
            raise ProductionWiringError(
                "explicit approved_sources_root must be one real local directory"
            )
        if approved.exists() and approved.is_symlink():
            raise ProductionWiringError("approved source root may not be a symlink")
        provider = self.resolved_mechanism_provider()
        if not callable(getattr(provider, "build", None)):
            raise ProductionWiringError("mechanism evidence provider must be callable")
        _require_sha(provider.provider_sha256, "mechanism provider hash")

    @property
    def resolved_approved_sources_root(self) -> Path:
        return (
            _absolute(self.approved_sources_root)
            if self.approved_sources_root is not None
            else _absolute(self.data_root)
            / ".jsmb_approved_sources"
            / self.task_id
        )

    def resolved_mechanism_provider(self) -> MechanismEvidenceProvider:
        if self.mechanism_provider is not None:
            return self.mechanism_provider
        return ApprovedSourceOOFMechanismProvider(
            data_root=self.data_root,
            task_id=self.task_id,
            approved_sources_root=self.resolved_approved_sources_root,
        )

    @property
    def model_generator_sha256(self) -> str:
        transport_identity = (
            "deterministic_mock"
            if self.planner_mode == "deterministic_mock"
            else type(self.planner_transport).__module__
            + "."
            + type(self.planner_transport).__qualname__
        )
        return _stable_hash(
            {
                "version": PRODUCTION_VERSION,
                "producer_identity": "a_open_not_official_aibuildai",
                "planner_mode": self.planner_mode,
                "transport_identity": transport_identity,
                "allowlist": describe_allowlist(),
            }
        )

    @property
    def data_generator_sha256(self) -> str:
        provider = self.resolved_mechanism_provider()
        return _stable_hash(
            {
                "version": PRODUCTION_VERSION,
                "producer_identity": "datamaster_compatible",
                "commit": PINNED_DATAMASTER_COMMIT,
                "control_adapter_id": CONTROL_ADAPTER_ID,
                "paid_request_transform_id": PAID_REQUEST_TRANSFORM_ID,
                "compiler_grammar_id": COMPILER_GRAMMAR_ID,
                "proposal_schema_id": PROPOSAL_SCHEMA_ID,
                "bounded_limits": dataclasses.asdict(BoundedLimits()),
                "scheduler_mechanism_provider_sha256": provider.provider_sha256,
            }
        )


@dataclasses.dataclass(frozen=True)
class ProductionBundle:
    config: ProductionConfig
    prepared: PreparedPublicDataset
    block_spec: TrackABlockSpec
    executors: TrackAExecutors


@dataclasses.dataclass(frozen=True)
class _AOpenOutcome:
    logical_algorithm_id: str
    manifest: AlgorithmManifest
    compiled: CompiledCandidate
    metric: float
    predictions_path: Path
    submission_path: Path
    checkpoint_path: Path | None
    costs: Mapping[str, float]
    usage: Mapping[str, float]


@dataclasses.dataclass(frozen=True)
class _DataMasterOutcome:
    logical_data_state_id: str
    manifest: DataStateManifest
    metric: float
    predictions_path: Path
    submission_path: Path
    costs: Mapping[str, float]
    usage: Mapping[str, float]


class _BoundPlannerTransport:
    def __init__(self, transport: Any, profile_id: str):
        self.transport = transport
        self.profile_id = profile_id

    def complete(self, request: Mapping[str, Any]) -> Any:
        if isinstance(self.transport, SarvamTransport):
            return self.transport.complete(request, profile_id=self.profile_id)
        complete = getattr(self.transport, "complete", None)
        if callable(complete):
            return complete(request)
        if callable(self.transport):
            return self.transport(request)
        raise ProductionWiringError("planner transport is not callable")


def _transport_usage(transport: Any) -> dict[str, float] | None:
    if isinstance(transport, SarvamTransport):
        receipts = transport.ledger.receipts
        prompt = completion = 0.0
        for receipt in receipts:
            usage = receipt.get("usage")
            if isinstance(usage, Mapping):
                prompt += float(usage.get("prompt_tokens", 0.0))
                completion += float(usage.get("completion_tokens", 0.0))
        summary = transport.ledger.summary()
        return {
            "input_tokens": prompt,
            "output_tokens": completion,
            "inr": float(summary["charged_inr"]),
        }
    summary = getattr(transport, "usage_summary", None)
    if callable(summary):
        return _normalize_numbers(summary(), _USAGE_KEYS, "planner usage")
    return None


def _task_context(prepared: PreparedPublicDataset, threads: int) -> TaskContext:
    family = prepared.task.family
    if family in {"binary", "multiclass", "multilabel"}:
        modality = (
            "text_classification"
            if prepared.manifest.modality == "text"
            else "image_feature_classification"
            if prepared.manifest.modality == "image_classification"
            else "tabular"
        )
        target = "classification"
    elif family == "regression":
        modality, target = "tabular", "regression"
    elif family == "denoising":
        modality, target = "image_denoising", "regression"
    elif family == "token":
        modality, target = "token_normalization", "sequence"
    else:  # pragma: no cover - PreparedPublicDataset already closes this set.
        raise ProductionWiringError("prepared task has no A-open context mapping")
    return TaskContext(
        task_id=prepared.manifest.task_id,
        modality_family=modality,
        target_kind=target,
        metric=prepared.task.metric_name,
        metric_direction=prepared.task.metric_direction,
        max_threads=threads,
    )


def _prediction_data(prepared: PreparedPublicDataset) -> PublicPredictionData:
    columns = prepared.manifest.sample.columns
    return PublicPredictionData(
        test_inputs=prepared.data.test_inputs,
        test_ids=tuple(prepared.data.test_ids),
        id_column=columns[0],
        prediction_columns=tuple(columns[1:]),
    )


def _plan_from_json(value: Mapping[str, Any], expected: TaskContext) -> AOpenPlan:
    # parse_designer_response performs the complete frozen schema validation.
    return parse_designer_response(value, expected_task=expected)


def _selected_metric(profile: ProfileRunResult) -> tuple[float, dict[str, Any]]:
    history_path = profile.output_dir / "tuning_history.json"
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProductionWiringError("A-open tuning history is unreadable") from exc
    if not isinstance(history, list):
        raise ProductionWiringError("A-open tuning history is not a list")
    selected = [
        row
        for row in history
        if isinstance(row, Mapping)
        and row.get("candidate_id") == profile.selected_candidate_id
        and row.get("tuning_rung") == profile.selected_tuning_rung
        and row.get("status") == "complete"
    ]
    if len(selected) != 1 or not isinstance(
        selected[0].get("metric_value"), (int, float)
    ):
        raise ProductionWiringError("A-open selected public metric is absent")
    return float(selected[0]["metric_value"]), dict(selected[0])


def _compiled_from_profile(profile: ProfileRunResult) -> CompiledCandidate:
    config = _read_json(profile.output_dir / "config.json")
    compiled = CompiledCandidate(
        candidate_id=str(config["candidate_id"]),
        preset=str(config["preset"]),
        tuning_rung=int(config["tuning_rung"]),
        tuning_config_json=canonical_json(config["tuning_config"]),
        plugin_source=(profile.output_dir / "plugin.py").read_text(encoding="utf-8"),
        inference_source=(profile.output_dir / "inference.py").read_text(
            encoding="utf-8"
        ),
        submission_source=(profile.output_dir / "submission.py").read_text(
            encoding="utf-8"
        ),
    )
    if compiled.artifact_hashes["plugin_py"] != profile.algorithm_manifest.code_sha256:
        raise ProductionWiringError(
            "A-open profile plugin differs from AlgorithmManifest"
        )
    return compiled


def _profile_costs(profile: ProfileRunResult) -> dict[str, float]:
    history = json.loads(
        (profile.output_dir / "tuning_history.json").read_text(encoding="utf-8")
    )
    config = _read_json(profile.output_dir / "config.json")
    rows = [
        _normalize_numbers(row["costs"], _COST_KEYS, "A-open evaluation costs")
        for row in history
    ]
    rows.append(
        _normalize_numbers(
            config["finalization"]["costs"], _COST_KEYS, "A-open finalization costs"
        )
    )
    return _sum_costs(*rows)


def _persist_manifest(
    path: Path, manifest: AlgorithmManifest | DataStateManifest
) -> None:
    _write_once_json(path, manifest.to_dict())


def _original_data_manifest(
    *,
    prepared: PreparedPublicDataset,
    agent_seed: int,
    algorithm_code_sha256: str,
    output_dir: Path,
) -> DataStateManifest:
    overlap = {
        "schema_version": 1,
        "scope": "original_prepared_public_only",
        "accepted_sources": [],
        "overlap_audit_passed": True,
        "public_tree_sha256": prepared.manifest.public_tree_sha256,
    }
    manifest = DataStateManifest.create(
        task_id=prepared.manifest.task_id,
        producer_identity="baseline",
        agent_seed=agent_seed,
        algorithm_code_sha256=algorithm_code_sha256,
        loader_sha256=prepared.loader_record_sha256,
        data_artifact_sha256=prepared.data_sha256,
        node_ids=(),
        node_stages=(),
        ancestry=(),
        accepted_source_ids=(),
        rejected_source_ids=(),
        source_licenses={},
        provenance_sha256=prepared.manifest.manifest_sha256,
        overlap_audit_sha256=_stable_hash(overlap),
        overlap_audit_passed=True,
    )
    _persist_manifest(output_dir / f"{manifest.data_state_id}.json", manifest)
    return manifest


def _safe_source_decisions(
    payload: Mapping[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str], str, bool]:
    raw = payload.get("source_decisions", [])
    if not isinstance(raw, list):
        raise DataMasterEvidenceError("DataMaster source_decisions must be a list")
    accepted: list[str] = []
    rejected: list[str] = []
    licenses: dict[str, str] = {}
    normalized: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise DataMasterEvidenceError("DataMaster source decision is malformed")
        source_id = _require_identifier(str(item.get("source_id")), "source_id")
        decision = item.get("decision")
        if decision not in {"accepted", "rejected"}:
            raise DataMasterEvidenceError(
                "source decision must be accepted or rejected"
            )
        overlap = item.get("overlap_audit_passed") is True
        license_id = item.get("license")
        if decision == "accepted":
            if not overlap or not isinstance(license_id, str) or not license_id.strip():
                raise DataMasterEvidenceError(
                    "accepted source lacks licence or passing overlap audit"
                )
            accepted.append(source_id)
            licenses[source_id] = license_id.strip()
        else:
            rejected.append(source_id)
        normalized.append(
            {
                "source_id": source_id,
                "decision": decision,
                "license": license_id,
                "overlap_audit_passed": overlap,
            }
        )
    if set(accepted) & set(rejected):
        raise DataMasterEvidenceError("one source was both accepted and rejected")
    passed = all(
        item["overlap_audit_passed"]
        for item in normalized
        if item["decision"] == "accepted"
    )
    return (
        tuple(sorted(set(accepted))),
        tuple(sorted(set(rejected))),
        dict(sorted(licenses.items())),
        _stable_hash(
            {"source_decisions": sorted(normalized, key=lambda row: row["source_id"])}
        ),
        passed,
    )


def _completed_tree_nodes(run_dir: Path) -> tuple[dict[str, Any], ...]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(run_dir).glob("**/logs/uct_nodes/*.json")):
        if path.name == "node.json" or path.is_symlink():
            continue
        value = _read_json(path)
        if value.get("snapshot_event") != "completed":
            continue
        node_id = _require_identifier(str(value.get("id")), "DataMaster node ID")
        stage = value.get("stage")
        if stage not in {"initial", "red", "black", "terminal"}:
            raise DataMasterEvidenceError("released tree emitted an unknown node stage")
        if node_id in records and records[node_id] != value:
            raise DataMasterEvidenceError("released tree node ID is duplicated")
        records[node_id] = value
    order = {"initial": 0, "red": 1, "black": 2, "terminal": 3}
    return tuple(
        sorted(
            records.values(), key=lambda row: (order[str(row["stage"])], str(row["id"]))
        )
    )


def _selected_tree_node(
    records: Sequence[Mapping[str, Any]], metric_direction: str
) -> dict[str, Any]:
    eligible = []
    for row in records:
        metric = row.get("metric")
        if (
            row.get("has_submission") is True
            and isinstance(metric, (int, float))
            and not isinstance(metric, bool)
            and math.isfinite(float(metric))
            and isinstance(row.get("submission_file"), str)
        ):
            eligible.append(dict(row))
    if not eligible:
        raise DataMasterEvidenceError(
            "released tree has no scored public submission node"
        )
    sign = 1.0 if metric_direction == "minimize" else -1.0
    return min(eligible, key=lambda row: (sign * float(row["metric"]), str(row["id"])))


def _resolve_submission(run_dir: Path, raw: str) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return _inside(candidate, run_dir, "DataMaster submission")
    direct = _absolute(run_dir / candidate)
    if direct.is_file():
        return _inside(direct, run_dir, "DataMaster submission")
    matches = [
        path for path in Path(run_dir).glob(f"**/{candidate.name}") if path.is_file()
    ]
    if len(matches) != 1:
        raise DataMasterEvidenceError(
            "DataMaster submission path is absent or ambiguous"
        )
    return _inside(matches[0], run_dir, "DataMaster submission")


def _data_state_from_released_tree(
    *,
    prepared: PreparedPublicDataset,
    spec: DataMasterRunSpec,
    payload: Mapping[str, Any],
    logical_data_state_id: str,
    output_dir: Path,
) -> tuple[DataStateManifest, float, Path, Path]:
    if payload.get("status") != "completed":
        raise DataMasterEvidenceError("released DataMaster run did not complete")
    audit = payload.get("audit")
    if not isinstance(audit, Mapping):
        raise DataMasterEvidenceError("released DataMaster audit is absent")
    required = (
        audit.get("released_path_executed") is True,
        audit.get("released_playground_class") == "DataTreePlayground",
        audit.get("algorithm_preserved") is True,
        audit.get("depth_gate_passed") is True,
        audit.get("private_labels_present") is False,
    )
    if not all(required):
        raise DataMasterEvidenceError(
            "released DataMaster evidence gates did not all pass"
        )
    released_manifest_raw = audit.get("data_state_manifest")
    selection = audit.get("data_state_selection")
    if not isinstance(released_manifest_raw, Mapping) or not isinstance(
        selection, Mapping
    ):
        raise DataMasterEvidenceError(
            "released DataMaster audit lacks its selected data-state manifest"
        )
    try:
        released_manifest = DataStateManifest.from_dict(released_manifest_raw)
    except Exception as exc:
        raise DataMasterEvidenceError(
            "released DataMaster emitted an invalid data-state manifest"
        ) from exc
    if (
        released_manifest.task_id != prepared.manifest.task_id
        or released_manifest.agent_seed != spec.agent_seed
        or released_manifest.producer_identity != "datamaster_compatible"
        or released_manifest.algorithm_code_sha256 != spec.expected_algorithm_sha256
    ):
        raise DataMasterEvidenceError(
            "released DataMaster data-state identity differs from this invocation"
        )
    records = _completed_tree_nodes(spec.run_dir)
    stages = tuple(str(row["stage"]) for row in records)
    if (
        stages.count("initial") < 1
        or stages.count("red") < 2
        or stages.count("black") < 2
    ):
        raise DataMasterEvidenceError(
            "released tree lacks initial + two red + two black nodes"
        )
    stage_by_id = {str(row["id"]): str(row["stage"]) for row in records}
    if set(released_manifest.node_ids) != set(stage_by_id) or any(
        stage_by_id.get(node_id) != stage
        for node_id, stage in zip(
            released_manifest.node_ids, released_manifest.node_stages
        )
    ):
        raise DataMasterEvidenceError(
            "released DataMaster manifest does not match its immutable node snapshots"
        )
    selected = _selected_tree_node(records, prepared.task.metric_direction)
    if selection.get("selected_node_id") != selected["id"]:
        raise DataMasterEvidenceError(
            "released DataMaster audit and public-metric selection disagree"
        )
    submission = _resolve_submission(spec.run_dir, str(selected["submission_file"]))
    validation = validate_submission(submission, prepared.manifest)
    evidence_dir = Path(output_dir)
    raw_loader_path = selection.get("selected_loader_path")
    if not isinstance(raw_loader_path, str):
        raise DataMasterEvidenceError(
            "released DataMaster selected loader path is absent"
        )
    selected_loader = _inside(
        Path(raw_loader_path), spec.run_dir, "released DataMaster selected loader"
    )
    loader_sha = sha256_file(selected_loader)
    if (
        selection.get("selected_loader_sha256") != loader_sha
        or released_manifest.loader_sha256 != loader_sha
    ):
        raise DataMasterEvidenceError(
            "released DataMaster selected loader hash changed"
        )
    loader_path = evidence_dir / "selected_loader.py"
    _write_once(loader_path, selected_loader.read_bytes())
    code = selected.get("code")
    if not isinstance(code, str) or not code.strip():
        raise DataMasterEvidenceError(
            "selected released node lacks loader/code evidence"
        )
    selected_code_path = evidence_dir / "selected_node_code.py"
    _write_once(selected_code_path, code.encode("utf-8"))
    accepted, rejected, licenses, overlap_hash, overlap_passed = _safe_source_decisions(
        payload
    )
    catalog_seed_receipt_sha256: str | None = None
    catalog_usage_receipt_sha256: str | None = None
    source_event_ledger_sha256: str | None = None
    released_result = payload.get("released_result")
    catalog_seed = (
        released_result.get("jsmb_catalog_seed")
        if isinstance(released_result, Mapping)
        else None
    )
    if catalog_seed is not None:
        if not isinstance(catalog_seed, Mapping):
            raise DataMasterEvidenceError("catalog seed receipt is malformed")
        catalog_seed_path = evidence_dir / "catalog_seed_receipt.json"
        _write_once_json(catalog_seed_path, dict(catalog_seed))
        catalog_seed_receipt_sha256 = sha256_file(catalog_seed_path)
        source_ledger = _inside(
            spec.run_dir / "catalog_seed" / "source_events.jsonl",
            spec.run_dir,
            "catalog source-event ledger",
        )
        source_event_path = evidence_dir / "source_events.jsonl"
        _write_once(source_event_path, source_ledger.read_bytes())
        source_event_ledger_sha256 = sha256_file(source_event_path)
        catalog_usage = selection.get("catalog_usage")
        if catalog_usage is not None:
            if not isinstance(catalog_usage, Mapping):
                raise DataMasterEvidenceError("catalog usage receipt is malformed")
            usage_path = evidence_dir / "catalog_usage_receipt.json"
            _write_once_json(usage_path, dict(catalog_usage))
            catalog_usage_receipt_sha256 = sha256_file(usage_path)
    if accepted or rejected:
        if (
            released_manifest.accepted_source_ids
            or released_manifest.rejected_source_ids
        ):
            if (
                tuple(released_manifest.accepted_source_ids) != accepted
                or tuple(released_manifest.rejected_source_ids) != rejected
                or dict(released_manifest.source_licenses) != licenses
            ):
                raise DataMasterEvidenceError(
                    "released manifest and source-decision evidence disagree"
                )
        manifest = DataStateManifest.create(
            task_id=released_manifest.task_id,
            producer_identity=released_manifest.producer_identity,
            agent_seed=released_manifest.agent_seed,
            algorithm_code_sha256=released_manifest.algorithm_code_sha256,
            loader_sha256=released_manifest.loader_sha256,
            data_artifact_sha256=released_manifest.data_artifact_sha256,
            node_ids=released_manifest.node_ids,
            node_stages=released_manifest.node_stages,
            ancestry=released_manifest.ancestry,
            accepted_source_ids=accepted,
            rejected_source_ids=rejected,
            source_licenses=licenses,
            provenance_sha256=_stable_hash(
                {
                    "released_data_state_id": released_manifest.data_state_id,
                    "released_audit_sha256": audit.get("audit_sha256"),
                    "source_decisions_sha256": overlap_hash,
                }
            ),
            overlap_audit_sha256=overlap_hash,
            overlap_audit_passed=overlap_passed,
        )
    else:
        manifest = released_manifest
    artifact = {
        "schema_version": 1,
        "logical_data_state_id": logical_data_state_id,
        "selected_node_id": selected["id"],
        "selected_stage": selected["stage"],
        "selected_metric": float(selected["metric"]),
        "selected_submission_sha256": validation.submission_sha256,
        "selected_loader_sha256": sha256_file(loader_path),
        "selected_node_code_sha256": sha256_file(selected_code_path),
        "released_data_state_id": released_manifest.data_state_id,
        "authoritative_data_state_id": manifest.data_state_id,
        "data_context": selected.get("data_context"),
        "tree_node_sha256": _stable_hash([dict(row) for row in records]),
        "catalog_seed_receipt_sha256": catalog_seed_receipt_sha256,
        "catalog_usage_receipt_sha256": catalog_usage_receipt_sha256,
        "source_event_ledger_sha256": source_event_ledger_sha256,
    }
    artifact_path = evidence_dir / "data_state_artifact.json"
    _write_once_json(artifact_path, artifact)
    _persist_manifest(
        evidence_dir / "released_data_state_manifest.json", released_manifest
    )
    _persist_manifest(evidence_dir / "data_state_manifest.json", manifest)
    binding = {
        "schema_version": 1,
        "logical_data_state_id": logical_data_state_id,
        "data_state_manifest_id": manifest.data_state_id,
        "released_data_state_manifest_id": released_manifest.data_state_id,
        "algorithm_code_sha256": spec.expected_algorithm_sha256,
        "submission_sha256": validation.submission_sha256,
        "evidence_artifact_sha256": sha256_file(artifact_path),
        "released_audit_sha256": audit.get("audit_sha256"),
        "catalog_seed_receipt_sha256": catalog_seed_receipt_sha256,
        "catalog_usage_receipt_sha256": catalog_usage_receipt_sha256,
        "source_event_ledger_sha256": source_event_ledger_sha256,
    }
    _write_once_json(evidence_dir / "logical_state_binding.json", binding)
    prediction_path = evidence_dir / "selected_predictions.csv"
    _write_once(prediction_path, submission.read_bytes())
    return manifest, float(selected["metric"]), prediction_path, submission


class ProductionTrackA:
    """Concrete, arm-isolated callbacks consumed by :mod:`src.jsmb_track_a`."""

    def __init__(self, config: ProductionConfig, prepared: PreparedPublicDataset):
        config.validate()
        prepared.validate()
        if config.task_id != prepared.manifest.task_id:
            raise ProductionWiringError("production config and prepared task differ")
        self.config = config
        self.prepared = prepared
        self.task_context = _task_context(prepared, config.threads)
        self.prediction = _prediction_data(prepared)
        self.baseline: ReleasedInitialBaselineProvider = (
            config.baseline_provider or _UnavailableBaseline()
        )
        self.baseline.descriptor.validate()
        self.mechanism_provider: MechanismEvidenceProvider = (
            config.resolved_mechanism_provider()
        )
        self._model_generator_sha256 = config.model_generator_sha256
        self._data_generator_sha256 = _stable_hash(
            {
                "version": PRODUCTION_VERSION,
                "producer_identity": "datamaster_compatible",
                "commit": PINNED_DATAMASTER_COMMIT,
                "control_adapter_id": CONTROL_ADAPTER_ID,
                "paid_request_transform_id": PAID_REQUEST_TRANSFORM_ID,
                "compiler_grammar_id": COMPILER_GRAMMAR_ID,
                "proposal_schema_id": PROPOSAL_SCHEMA_ID,
                "bounded_limits": dataclasses.asdict(BoundedLimits()),
                "scheduler_mechanism_provider_sha256": (
                    self.mechanism_provider.provider_sha256
                ),
            }
        )
        mechanism_root = (
            _absolute(config.output_root)
            / config.task_id
            / f"agent-seed-{config.agent_seed}"
            / "mechanisms"
        )
        self.mechanisms = MechanismCoordinator(mechanism_root)
        self.original_state_id = "original_" + prepared.data_sha256[:24]
        self.datamaster_state_id = (
            "dm_tree_"
            + _stable_hash(
                {
                    "task_id": config.task_id,
                    "agent_seed": config.agent_seed,
                    "commit": PINNED_DATAMASTER_COMMIT,
                    "generator": self._data_generator_sha256,
                }
            )[:24]
        )
        self._joint_compiled: dict[str, CompiledCandidate] = {}
        self._joint_anchor_id: str | None = None
        self._joint_manifests: dict[str, AlgorithmManifest] = {}
        self._joint_results: dict[str, PublicExecutionResult] = {}
        self._joint_evaluations: dict[str, PublicEvaluation] = {}
        self._joint_anchor_evidence: AnchorOOFEvidence | None = None
        self._joint_plan: AOpenPlan | None = None
        self._joint_prior_receipt: SchedulerPriorReceipt | None = None
        self._joint_planning_usage = _zero_usage()
        self._joint_planning_costs = _zero_costs()

    @property
    def bundle(self) -> TrackAExecutors:
        return TrackAExecutors(
            b0=self.b0,
            model=self.model,
            data=self.data,
            sequential=self.sequential,
            joint_plan=self.joint_plan,
            joint_cell=self.joint_cell,
            validate_submission=self.validate_submission,
        )

    def _assert_context(self, context: ArmContext, arm: str) -> None:
        if (
            context.arm != arm
            or context.task_id != self.config.task_id
            or context.agent_seed != self.config.agent_seed
            or context.training_seed != self.config.training_seed
            or _absolute(context.public_data_dir)
            != _absolute(self.config.data_root)
            / self.config.task_id
            / "prepared"
            / "public"
            or context.model_generator_sha256 != self._model_generator_sha256
            or context.data_generator_sha256 != self._data_generator_sha256
        ):
            raise ProductionWiringError(
                "Track-A context differs from production composition"
            )

    def _planner_binding(self, profile_id: str) -> _BoundPlannerTransport | None:
        if self.config.planner_mode == "deterministic_mock":
            return None
        return _BoundPlannerTransport(self.config.planner_transport, profile_id)

    def _planning_usage_before(self) -> dict[str, float]:
        if self.config.planner_mode == "deterministic_mock":
            return _zero_usage()
        value = _transport_usage(self.config.planner_transport)
        if value is None:
            if self.config.allow_unmetered_mock:
                return _zero_usage()
            raise ProductionWiringError("live planner lacks a metered usage ledger")
        return value

    def _planning_usage_after(self) -> dict[str, float]:
        return self._planning_usage_before()

    def _plan(self, output_dir: Path, *, profile_id: str) -> AOpenPlan:
        plan_path = output_dir / "aopen_plan.json"
        receipt_path = output_dir / "planning_receipt.json"
        if plan_path.exists():
            if not receipt_path.is_file():
                raise ProductionResumeError(
                    "saved A-open plan is missing its metering receipt"
                )
            plan = _plan_from_json(_read_json(plan_path), self.task_context)
            if plan.agent_seed != self.config.agent_seed:
                raise ProductionResumeError("saved A-open plan seed changed")
            receipt = _read_json(receipt_path)
            expected_invocation = {
                "task_id": self.config.task_id,
                "agent_seed": self.config.agent_seed,
                "profile_id": profile_id,
                "planner_mode": self.config.planner_mode,
            }
            if receipt.get("invocation") != expected_invocation or receipt.get(
                "plan_sha256"
            ) != sha256_file(plan_path):
                raise ProductionResumeError("saved A-open planning receipt changed")
            self._joint_planning_usage = _normalize_numbers(
                receipt.get("sarvam_usage"), _USAGE_KEYS, "A-open planning usage"
            )
            self._joint_planning_costs = _normalize_numbers(
                receipt.get("costs"), _COST_KEYS, "A-open planning costs"
            )
            return plan
        if receipt_path.exists():
            raise ProductionResumeError(
                "A-open planning receipt exists without its plan"
            )
        before = self._planning_usage_before()
        started_wall, started_cpu = time.monotonic(), time.process_time()
        if self.config.planner_mode == "deterministic_mock":
            plan = run_mock_planning(self.task_context, self.config.agent_seed)
        else:
            transport = self._planner_binding(profile_id)
            assert transport is not None
            manager = parse_manager_response(
                transport.complete(
                    build_manager_request(self.task_context, self.config.agent_seed)
                ),
                expected_task=self.task_context,
                expected_seed=self.config.agent_seed,
            )
            plan = parse_designer_response(
                transport.complete(
                    build_designer_request(
                        self.task_context, manager, self.config.agent_seed
                    )
                ),
                expected_task=self.task_context,
                expected_manager=manager,
            )
        after = self._planning_usage_after()
        self._joint_planning_usage = _usage_delta(before, after)
        self._joint_planning_costs = {
            "process_cpu_s": max(0.0, time.process_time() - started_cpu),
            "wall_s": max(0.0, time.monotonic() - started_wall),
            "max_rss_mb": _max_rss_mb(),
            "gpu_s": 0.0,
        }
        _write_once_json(plan_path, plan.to_dict())
        _write_once_json(
            receipt_path,
            {
                "schema_version": 1,
                "invocation": {
                    "task_id": self.config.task_id,
                    "agent_seed": self.config.agent_seed,
                    "profile_id": profile_id,
                    "planner_mode": self.config.planner_mode,
                },
                "plan_sha256": sha256_file(plan_path),
                "costs": self._joint_planning_costs,
                "sarvam_usage": self._joint_planning_usage,
            },
        )
        return plan

    def _run_profile(self, context: ArmContext, label: str) -> _AOpenOutcome:
        runtime = context.output_dir / "production" / label
        bridge = AOpenPhysicalBridge(
            context=self.task_context,
            physical_task=self.prepared.task,
            training=self.prepared.data.training_only,
            prediction=self.prediction,
            output_dir=runtime / "finalization",
            threads=self.config.threads,
            base_seed=self.config.training_seed,
        )
        before = self._planning_usage_before()
        result = run_aopen_profile(
            self.task_context,
            self.config.agent_seed,
            runtime / "profile",
            public_evaluator=bridge.evaluate,
            evaluator_sha256=bridge.evaluator_sha256,
            finalizer=bridge.finalize,
            finalizer_sha256=bridge.finalizer_sha256,
            planner_mode=self.config.planner_mode,
            planner_transport=self._planner_binding(
                f"jsmb-aopen-{self.config.task_id}-seed{self.config.agent_seed}-{label}"
            ),
        )
        after = self._planning_usage_after()
        usage = _usage_delta(before, after)
        metric, _record = _selected_metric(result)
        compiled = _compiled_from_profile(result)
        finalization = runtime / "finalization"
        submission = _inside(
            finalization / "submission.csv", context.output_dir, "A-open submission"
        )
        validate_submission(submission, self.prepared.manifest)
        predictions = _inside(
            finalization / "test_predictions.bin",
            context.output_dir,
            "A-open predictions",
        )
        checkpoint_path: Path | None = None
        if result.algorithm_manifest.checkpoint_sha256 is not None:
            checkpoint_path = _inside(
                runtime / "profile" / "checkpoint.bin",
                context.output_dir,
                "A-open checkpoint",
            )
            if sha256_file(checkpoint_path) != result.algorithm_manifest.checkpoint_sha256:
                raise ProductionWiringError("A-open checkpoint hash changed")
        return _AOpenOutcome(
            logical_algorithm_id=result.algorithm_manifest.algorithm_id,
            manifest=result.algorithm_manifest,
            compiled=compiled,
            metric=metric,
            predictions_path=predictions,
            submission_path=submission,
            checkpoint_path=checkpoint_path,
            costs=_profile_costs(result),
            usage=usage,
        )

    def _run_baseline(self, context: ArmContext, label: str) -> ReleasedBaselineRun:
        output = context.output_dir / "production" / label / "baseline"
        run = self.baseline.run(
            prepared=self.prepared,
            output_dir=output,
            training_seed=context.training_seed,
            threads=self.config.threads,
        )
        run.validate(output_dir=output, prepared=self.prepared)
        if run.descriptor != self.baseline.descriptor:
            raise ProductionWiringError(
                "baseline run differs from outcome-free descriptor"
            )
        return run

    def _datamaster_usage_before(self) -> dict[str, float]:
        if self.config.datamaster_usage_snapshot is None:
            if self.config.allow_unmetered_mock:
                return _zero_usage()
            raise ProductionWiringError(
                "DataMaster execution requires a metered budget-forwarder usage snapshot"
            )
        return _normalize_numbers(
            self.config.datamaster_usage_snapshot(), _USAGE_KEYS, "DataMaster usage"
        )

    def _run_datamaster_once(
        self,
        *,
        context: ArmContext,
        label: str,
        logical_data_state_id: str,
        algorithm_source: str,
    ) -> _DataMasterOutcome:
        root = context.output_dir / "production" / label / "datamaster"
        algorithm_path = root / "algorithm.py"
        _write_once(algorithm_path, algorithm_source.encode("utf-8"))
        algorithm_sha = sha256_file(algorithm_path)
        spec = DataMasterRunSpec(
            task_id=self.config.task_id,
            agent_seed=self.config.agent_seed,
            reference_dir=_absolute(self.config.reference_dir),
            data_root=_absolute(self.config.data_root),
            algorithm_path=algorithm_path,
            expected_algorithm_sha256=algorithm_sha,
            config_out=root / "bounded.yaml",
            run_dir=root / "run",
            result_out=root / "released_result.json",
            profile_id=(
                f"jsmb-datamaster-{self.config.task_id}-seed{self.config.agent_seed}-"
                + _stable_hash(label)[:10]
            ),
            gpu_device=self.config.gpu_device,
            # Deterministic unit harnesses do not impersonate the catalog
            # seeding seam. Every metered/live campaign invocation enables it.
            catalog_discovery_enabled=not self.config.allow_unmetered_mock,
            approved_sources_root=(
                self.config.resolved_approved_sources_root
                if self.config.resolved_approved_sources_root.is_dir()
                else None
            ),
            # Exactly one initial + two red + two black executions.
            limits=BoundedLimits(max_steps=5),
        )
        spec.validate()
        invocation = {
            "version": PRODUCTION_VERSION,
            "task_id": spec.task_id,
            "agent_seed": spec.agent_seed,
            "algorithm_sha256": algorithm_sha,
            "logical_data_state_id": logical_data_state_id,
            "reference_commit": PINNED_DATAMASTER_COMMIT,
            "profile_id": spec.profile_id,
            "bounded_limits": dataclasses.asdict(spec.limits),
            "catalog_discovery_enabled": spec.catalog_discovery_enabled,
            "approved_sources_manifest_sha256": (
                sha256_file(spec.approved_sources_root / "approved_sources.json")
                if spec.approved_sources_root is not None
                and (spec.approved_sources_root / "approved_sources.json").is_file()
                else None
            ),
        }
        receipt_path = root / "production_receipt.json"
        metering_baseline_path = root / "production_metering_baseline.json"

        def metering_baseline_sha256() -> str:
            try:
                return sha256_file(
                    _inside(
                        metering_baseline_path,
                        root,
                        "DataMaster metering baseline",
                    )
                )
            except ProductionWiringError:
                raise ProductionResumeError(
                    "DataMaster metering baseline is missing or unsafe"
                ) from None

        if os.path.lexists(receipt_path):
            try:
                receipt_file = _inside(
                    receipt_path, root, "DataMaster success receipt"
                )
                result_file = _inside(
                    spec.result_out, root, "released DataMaster result"
                )
            except ProductionWiringError:
                raise ProductionResumeError(
                    "DataMaster success artifacts are missing or unsafe"
                ) from None
            receipt = _read_json(receipt_file)
            if receipt.get("invocation") != invocation:
                raise ProductionResumeError("DataMaster invocation changed")
            payload = _read_json(result_file)
            if sha256_file(result_file) != receipt.get("released_result_sha256"):
                raise ProductionResumeError("released DataMaster result hash changed")
            if receipt.get("metering_baseline_sha256") != metering_baseline_sha256():
                raise ProductionResumeError(
                    "DataMaster success receipt lost its metering baseline"
                )
            costs = _normalize_numbers(receipt["costs"], _COST_KEYS, "DataMaster costs")
            usage = _normalize_numbers(
                receipt["sarvam_usage"], _USAGE_KEYS, "DataMaster usage"
            )
        else:
            if os.path.lexists(spec.result_out):
                raise ProductionResumeError(
                    "released DataMaster result exists without a production receipt"
                )
            before_usage = self._datamaster_usage_before()
            started_wall, started_cpu = time.monotonic(), time.process_time()
            old_environment = dict(os.environ)
            try:
                payload_value = self.config.datamaster_runner(spec)
            finally:
                os.environ.clear()
                os.environ.update(old_environment)
            if not isinstance(payload_value, Mapping):
                raise DataMasterEvidenceError(
                    "DataMaster runner returned a non-mapping"
                )
            payload = dict(payload_value)
            encoded = _canonical_bytes(payload)
            if spec.result_out.exists():
                existing = spec.result_out.read_bytes()
                if existing != encoded:
                    try:
                        parsed = json.loads(existing.decode("utf-8"))
                    except Exception as exc:
                        raise DataMasterEvidenceError(
                            "DataMaster result file is invalid"
                        ) from exc
                    if parsed != payload:
                        raise DataMasterEvidenceError(
                            "DataMaster return value differs from result file"
                        )
            else:
                _write_once(spec.result_out, encoded)
            after_usage = self._datamaster_usage_before()
            usage = (
                _normalize_numbers(
                    payload["sarvam_usage"], _USAGE_KEYS, "DataMaster usage"
                )
                if isinstance(payload.get("sarvam_usage"), Mapping)
                else _usage_delta(before_usage, after_usage)
            )
            measured = {
                "process_cpu_s": max(0.0, time.process_time() - started_cpu),
                "wall_s": max(0.0, time.monotonic() - started_wall),
                "max_rss_mb": _max_rss_mb(),
                "gpu_s": 0.0,
            }
            costs = (
                _normalize_numbers(payload["costs"], _COST_KEYS, "DataMaster costs")
                if isinstance(payload.get("costs"), Mapping)
                else measured
            )
            receipt = {
                "schema_version": 1,
                "invocation": invocation,
                "released_result_sha256": sha256_file(spec.result_out),
                "metering_baseline_sha256": metering_baseline_sha256(),
                "costs": costs,
                "sarvam_usage": usage,
            }
            _write_once_json(receipt_path, receipt)
        manifest, metric, predictions, submission = _data_state_from_released_tree(
            prepared=self.prepared,
            spec=spec,
            payload=payload,
            logical_data_state_id=logical_data_state_id,
            output_dir=root / "evidence",
        )
        return _DataMasterOutcome(
            logical_data_state_id=logical_data_state_id,
            manifest=manifest,
            metric=metric,
            predictions_path=predictions,
            submission_path=submission,
            costs=costs,
            usage=usage,
        )

    def _run_datamaster(
        self,
        *,
        context: ArmContext,
        label: str,
        logical_data_state_id: str,
        algorithm_source: str,
    ) -> _DataMasterOutcome:
        """Run one tree and preserve paid usage even when its protocol fails.

        The budget-forwarder ledger is the accounting authority.  Released
        DataMaster can fail after that ledger has committed one or more paid
        calls, so the ordinary success receipt is not guaranteed to exist.
        This wrapper reconciles the before/after cumulative snapshots into a
        content-free failure receipt and raises only a sanitized, metered
        exception.  An immutable replay reuses that receipt without another
        provider call.
        """

        root = context.output_dir / "production" / label / "datamaster"
        failure_receipt_path = root / "production_failure_receipt.json"
        metering_baseline_path = root / "production_metering_baseline.json"
        released_result_path = root / "released_result.json"
        success_receipt_path = root / "production_receipt.json"
        invocation = {
            "version": PRODUCTION_VERSION,
            "task_id": self.config.task_id,
            "agent_seed": self.config.agent_seed,
            "arm": context.arm,
            "label": label,
            "logical_data_state_id": logical_data_state_id,
            "algorithm_source_sha256": hashlib.sha256(
                algorithm_source.encode("utf-8")
            ).hexdigest(),
            "data_generator_sha256": self._data_generator_sha256,
        }

        def optional_artifact_sha256(path: Path, name: str) -> str | None:
            if not os.path.lexists(path):
                return None
            try:
                return sha256_file(_inside(path, root, name))
            except ProductionWiringError:
                raise ProductionResumeError(f"{name} is unsafe") from None

        def load_metering_baseline() -> dict[str, float] | None:
            if not os.path.lexists(metering_baseline_path):
                return None
            try:
                receipt_file = _inside(
                    metering_baseline_path,
                    root,
                    "DataMaster metering baseline",
                )
            except ProductionWiringError:
                raise ProductionResumeError(
                    "DataMaster metering baseline changed"
                ) from None
            receipt = _read_json(receipt_file)
            expected_keys = {
                "schema_version",
                "receipt_role",
                "invocation",
                "sarvam_usage_before",
                "usage_source",
                "request_or_response_content_persisted",
                "receipt_sha256",
            }
            unsigned = {
                key: value
                for key, value in receipt.items()
                if key != "receipt_sha256"
            }
            if (
                set(receipt) != expected_keys
                or receipt.get("schema_version") != 1
                or receipt.get("receipt_role")
                != "content_free_datamaster_metering_baseline"
                or receipt.get("invocation") != invocation
                or receipt.get("usage_source")
                != "budget_forwarder_cumulative_ledger"
                or receipt.get("request_or_response_content_persisted") is not False
                or receipt.get("receipt_sha256") != _stable_hash(unsigned)
                or receipt_file.read_bytes() != _canonical_bytes(receipt)
            ):
                raise ProductionResumeError(
                    "DataMaster metering baseline changed"
                )
            try:
                return _normalize_numbers(
                    receipt.get("sarvam_usage_before"),
                    _USAGE_KEYS,
                    "DataMaster usage baseline",
                )
            except ProductionWiringError:
                raise ProductionResumeError(
                    "DataMaster metering baseline changed"
                ) from None

        before_usage = load_metering_baseline()

        def raise_metered_failure(
            *,
            failure_class: str,
            costs: Mapping[str, Any],
            usage: Mapping[str, Any],
        ) -> None:
            normalized_costs = _normalize_numbers(
                costs, _COST_KEYS, "failed DataMaster costs"
            )
            normalized_usage = _normalize_numbers(
                usage, _USAGE_KEYS, "failed DataMaster usage"
            )
            root.mkdir(parents=True, exist_ok=True)
            unsigned = {
                "schema_version": 2,
                "receipt_role": "content_free_failed_datamaster_metering",
                "invocation": invocation,
                "failure_class": failure_class,
                "costs": normalized_costs,
                "sarvam_usage": normalized_usage,
                "usage_source": "budget_forwarder_cumulative_ledger_delta",
                "released_result_sha256": optional_artifact_sha256(
                    released_result_path, "failed DataMaster released result"
                ),
                "production_receipt_sha256": optional_artifact_sha256(
                    success_receipt_path, "failed DataMaster success receipt"
                ),
                "metering_baseline_sha256": optional_artifact_sha256(
                    metering_baseline_path, "DataMaster metering baseline"
                ),
                "request_or_response_content_persisted": False,
            }
            receipt = {**unsigned, "receipt_sha256": _stable_hash(unsigned)}
            _write_once_json(failure_receipt_path, receipt)
            raise MeteredDataMasterFailure(
                failure_class=failure_class,
                costs=normalized_costs,
                sarvam_usage=normalized_usage,
            ) from None

        if os.path.lexists(failure_receipt_path):
            try:
                receipt_file = _inside(
                    failure_receipt_path,
                    root,
                    "failed DataMaster metering receipt",
                )
            except ProductionWiringError:
                raise ProductionResumeError(
                    "failed DataMaster metering receipt changed"
                ) from None
            receipt = _read_json(receipt_file)
            expected_keys = {
                "schema_version",
                "receipt_role",
                "invocation",
                "failure_class",
                "costs",
                "sarvam_usage",
                "usage_source",
                "released_result_sha256",
                "production_receipt_sha256",
                "metering_baseline_sha256",
                "request_or_response_content_persisted",
                "receipt_sha256",
            }
            unsigned = {
                key: value
                for key, value in receipt.items()
                if key != "receipt_sha256"
            }
            if (
                set(receipt) != expected_keys
                or receipt.get("schema_version") != 2
                or receipt.get("receipt_role")
                != "content_free_failed_datamaster_metering"
                or receipt.get("invocation") != invocation
                or receipt.get("usage_source")
                != "budget_forwarder_cumulative_ledger_delta"
                or receipt.get("request_or_response_content_persisted") is not False
                or receipt.get("receipt_sha256") != _stable_hash(unsigned)
                or receipt.get("released_result_sha256")
                != optional_artifact_sha256(
                    released_result_path, "failed DataMaster released result"
                )
                or receipt.get("production_receipt_sha256")
                != optional_artifact_sha256(
                    success_receipt_path, "failed DataMaster success receipt"
                )
                or before_usage is None
                or receipt.get("metering_baseline_sha256")
                != optional_artifact_sha256(
                    metering_baseline_path, "DataMaster metering baseline"
                )
                or receipt_file.read_bytes() != _canonical_bytes(receipt)
            ):
                raise ProductionResumeError(
                    "failed DataMaster metering receipt changed"
                )
            try:
                failure_class = _require_identifier(
                    receipt.get("failure_class"), "DataMaster failure class"
                )
                costs = _normalize_numbers(
                    receipt.get("costs"),
                    _COST_KEYS,
                    "failed DataMaster costs",
                )
                usage = _normalize_numbers(
                    receipt.get("sarvam_usage"),
                    _USAGE_KEYS,
                    "failed DataMaster usage",
                )
            except ProductionWiringError:
                raise ProductionResumeError(
                    "failed DataMaster metering receipt changed"
                ) from None
            raise MeteredDataMasterFailure(
                failure_class=failure_class,
                costs=costs,
                sarvam_usage=usage,
            ) from None

        if before_usage is None:
            before_usage = self._datamaster_usage_before()
            baseline_unsigned = {
                "schema_version": 1,
                "receipt_role": "content_free_datamaster_metering_baseline",
                "invocation": invocation,
                "sarvam_usage_before": before_usage,
                "usage_source": "budget_forwarder_cumulative_ledger",
                "request_or_response_content_persisted": False,
            }
            baseline_receipt = {
                **baseline_unsigned,
                "receipt_sha256": _stable_hash(baseline_unsigned),
            }
            _write_once_json(metering_baseline_path, baseline_receipt)
        elif not os.path.lexists(success_receipt_path):
            current_usage = self._datamaster_usage_before()
            interrupted_usage = _usage_delta(before_usage, current_usage)
            if any(value > 1e-12 for value in interrupted_usage.values()):
                raise_metered_failure(
                    failure_class="InterruptedDataMasterAttempt",
                    costs=_zero_costs(),
                    usage=interrupted_usage,
                )
        started_wall, started_cpu = time.monotonic(), time.process_time()
        try:
            return self._run_datamaster_once(
                context=context,
                label=label,
                logical_data_state_id=logical_data_state_id,
                algorithm_source=algorithm_source,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except ProductionResumeError:
            raise
        except Exception as exc:
            after_usage = self._datamaster_usage_before()
            usage = _usage_delta(before_usage, after_usage)
            costs = {
                "process_cpu_s": max(0.0, time.process_time() - started_cpu),
                "wall_s": max(0.0, time.monotonic() - started_wall),
                "max_rss_mb": _max_rss_mb(),
                "gpu_s": 0.0,
            }
            raw_failure_class = type(exc).__name__[:200]
            failure_class = (
                raw_failure_class
                if _IDENTIFIER.fullmatch(raw_failure_class) is not None
                else "DataMasterExecutionError"
            )
            raise_metered_failure(
                failure_class=failure_class,
                costs=costs,
                usage=usage,
            )

    def _render_for_datamaster(self, compiled: CompiledCandidate) -> str:
        rendered = render_datamaster_algorithm(
            task_id=self.config.task_id,
            agent_seed=self.config.agent_seed,
            compiled=compiled,
            submission_contract={
                "columns": list(self.prepared.manifest.sample.columns)
            },
            threads=self.config.threads,
        )
        return rendered.source

    def _record_checkpoint_gate(
        self,
        *,
        context: ArmContext,
        logical_algorithm_id: str,
        manifest: AlgorithmManifest,
        compiled: CompiledCandidate,
        checkpoint_path: Path | None,
        label: str,
    ) -> str:
        """Record the mandatory capability/equivalence decision before a data edge."""

        source_feature_sha = _stable_hash(
            {
                "prepared_data_sha256": self.prepared.data_sha256,
                "loader_record_sha256": self.prepared.loader_record_sha256,
                "data_state_id": self.original_state_id,
            }
        )
        target_feature_sha = _stable_hash(
            {
                "prepared_data_sha256": self.prepared.data_sha256,
                "loader_record_sha256": self.prepared.loader_record_sha256,
                "data_state_id": self.datamaster_state_id,
                "schema_equivalence_proven": False,
            }
        )
        output_schema_sha = _stable_hash(self.prepared.manifest.sample.to_dict())
        target = WarmStartTarget(
            task_id=self.config.task_id,
            algorithm_id=logical_algorithm_id,
            data_state_id=self.datamaster_state_id,
            model_family=compiled.preset,
            checkpoint_format="aopen-checkpoint-v1",
            code_sha256=manifest.code_sha256,
            config_sha256=manifest.config_sha256,
            feature_schema_sha256=target_feature_sha,
            output_schema_sha256=output_schema_sha,
            required_capability="checkpoint",
        )
        source: CheckpointDescriptor | None = None
        if manifest.checkpoint_sha256 is not None:
            if checkpoint_path is None:
                raise ProductionWiringError(
                    "checkpoint manifest exists without an immutable artifact"
                )
            path = _inside(checkpoint_path, context.output_dir, "A-open checkpoint")
            if sha256_file(path) != manifest.checkpoint_sha256:
                raise ProductionWiringError("checkpoint artifact hash changed")
            source = CheckpointDescriptor(
                checkpoint_id="checkpoint_" + manifest.checkpoint_sha256,
                task_id=self.config.task_id,
                algorithm_id=logical_algorithm_id,
                data_state_id=self.original_state_id,
                model_family=compiled.preset,
                checkpoint_format="aopen-checkpoint-v1",
                checkpoint_sha256=manifest.checkpoint_sha256,
                code_sha256=manifest.code_sha256,
                config_sha256=manifest.config_sha256,
                feature_schema_sha256=source_feature_sha,
                output_schema_sha256=output_schema_sha,
                capabilities=manifest.capabilities,
            )
        decision_id = "checkpoint_" + _stable_hash(
            {
                "task_id": self.config.task_id,
                "agent_seed": self.config.agent_seed,
                "arm": context.arm,
                "algorithm_id": logical_algorithm_id,
                "target_data_state_id": self.datamaster_state_id,
                "label": label,
            }
        )
        receipt = self.mechanisms.record_checkpoint_decision(
            decision_id=decision_id,
            target=target,
            source=source,
            equivalence_trials=self.config.checkpoint_equivalence_trials,
            public_context={
                "task_id": self.config.task_id,
                "arm": context.arm,
                "algorithm_manifest_id": manifest.algorithm_id,
                "public_split_sha256": self.prepared.manifest.public_tree_sha256,
                "target_data_state_id": self.datamaster_state_id,
            },
        )
        _write_once_json(
            context.output_dir
            / "production"
            / label
            / "checkpoint_decision_binding.json",
            {
                "schema_version": 1,
                "decision_id": receipt.record.decision_id,
                "decision_sha256": receipt.record.record_sha256,
                "action": receipt.record.action,
                "reason": receipt.record.reason,
                "checkpoint_inheritance_used": receipt.record.action == "warm_start",
            },
        )
        return receipt.record.action

    def _result(
        self,
        *,
        context: ArmContext,
        algorithm_id: str,
        data_state_id: str,
        algorithm_origin: str,
        data_origin: str,
        metric: float,
        predictions: Path,
        submission: Path,
        costs: Mapping[str, Any],
        usage: Mapping[str, Any],
    ) -> PublicExecutionResult:
        return PublicExecutionResult(
            algorithm_id=algorithm_id,
            data_state_id=data_state_id,
            algorithm_origin=algorithm_origin,
            data_origin=data_origin,
            status="complete",
            public_metric_value=float(metric),
            predictions_path=_inside(
                predictions, context.output_dir, "cell predictions"
            ),
            submission_path=_inside(submission, context.output_dir, "cell submission"),
            costs=_normalize_numbers(costs, _COST_KEYS, "cell costs"),
            sarvam_usage=_normalize_numbers(usage, _USAGE_KEYS, "cell usage"),
            model_generator_sha256=(
                context.model_generator_sha256
                if context.arm in {"M", "SEQ", "JOINT"}
                else None
            ),
            data_generator_sha256=(
                context.data_generator_sha256
                if context.arm in {"D", "SEQ", "JOINT"}
                else None
            ),
        )

    def _datamaster_failure_result(
        self,
        *,
        context: ArmContext,
        algorithm_id: str,
        algorithm_origin: str,
        prior_costs: Mapping[str, Any],
        prior_usage: Mapping[str, Any],
        failure: MeteredDataMasterFailure,
    ) -> PublicExecutionResult:
        """Create the public failure row without persisting provider content."""

        return PublicExecutionResult(
            algorithm_id=algorithm_id,
            data_state_id=self.datamaster_state_id,
            algorithm_origin=algorithm_origin,
            data_origin="released_datamaster",
            status="failed",
            public_metric_value=None,
            predictions_path=None,
            submission_path=None,
            costs=_sum_costs(prior_costs, failure.costs),
            sarvam_usage=_sum_usage(prior_usage, failure.sarvam_usage),
            model_generator_sha256=(
                context.model_generator_sha256
                if context.arm in {"M", "SEQ", "JOINT"}
                else None
            ),
            data_generator_sha256=context.data_generator_sha256,
            failure_class=failure.failure_class,
            failure_message=(
                "Released DataMaster failed; its content-free metered usage was "
                "retained in this observation."
            ),
        )

    def b0(self, context: ArmContext) -> PublicExecutionResult:
        self._assert_context(context, "B0")
        baseline = self._run_baseline(context, "b0")
        state = _original_data_manifest(
            prepared=self.prepared,
            agent_seed=self.config.agent_seed,
            algorithm_code_sha256=baseline.descriptor.algorithm_source_sha256,
            output_dir=context.output_dir / "production" / "b0" / "manifests",
        )
        _write_once_json(
            context.output_dir / "production" / "b0" / "logical_state_binding.json",
            {
                "logical_data_state_id": self.original_state_id,
                "data_state_manifest_id": state.data_state_id,
            },
        )
        return self._result(
            context=context,
            algorithm_id=baseline.descriptor.algorithm_id,
            data_state_id=self.original_state_id,
            algorithm_origin="released_initial",
            data_origin="original",
            metric=baseline.public_metric_value,
            predictions=baseline.predictions_path,
            submission=baseline.submission_path,
            costs=baseline.costs,
            usage=baseline.sarvam_usage,
        )

    def model(self, context: ArmContext) -> PublicExecutionResult:
        self._assert_context(context, "M")
        model = self._run_profile(context, "model")
        state = _original_data_manifest(
            prepared=self.prepared,
            agent_seed=self.config.agent_seed,
            algorithm_code_sha256=model.manifest.code_sha256,
            output_dir=context.output_dir / "production" / "model" / "manifests",
        )
        _write_once_json(
            context.output_dir / "production" / "model" / "logical_state_binding.json",
            {
                "logical_data_state_id": self.original_state_id,
                "data_state_manifest_id": state.data_state_id,
                "algorithm_manifest_id": model.manifest.algorithm_id,
            },
        )
        return self._result(
            context=context,
            algorithm_id=model.logical_algorithm_id,
            data_state_id=self.original_state_id,
            algorithm_origin="a_open",
            data_origin="original",
            metric=model.metric,
            predictions=model.predictions_path,
            submission=model.submission_path,
            costs=model.costs,
            usage=model.usage,
        )

    def data(self, context: ArmContext) -> PublicExecutionResult:
        self._assert_context(context, "D")
        baseline = self._run_baseline(context, "data")
        try:
            dm = self._run_datamaster(
                context=context,
                label="data",
                logical_data_state_id=self.datamaster_state_id,
                algorithm_source=baseline.descriptor.algorithm_source,
            )
        except MeteredDataMasterFailure as failure:
            return self._datamaster_failure_result(
                context=context,
                algorithm_id=baseline.descriptor.algorithm_id,
                algorithm_origin="released_initial",
                prior_costs=baseline.costs,
                prior_usage=baseline.sarvam_usage,
                failure=failure,
            )
        return self._result(
            context=context,
            algorithm_id=baseline.descriptor.algorithm_id,
            data_state_id=self.datamaster_state_id,
            algorithm_origin="released_initial",
            data_origin="released_datamaster",
            metric=dm.metric,
            predictions=dm.predictions_path,
            submission=dm.submission_path,
            costs=_sum_costs(baseline.costs, dm.costs),
            usage=_sum_usage(baseline.sarvam_usage, dm.usage),
        )

    def sequential(self, context: ArmContext) -> PublicExecutionResult:
        self._assert_context(context, "SEQ")
        model = self._run_profile(context, "sequential")
        self._record_checkpoint_gate(
            context=context,
            logical_algorithm_id=model.logical_algorithm_id,
            manifest=model.manifest,
            compiled=model.compiled,
            checkpoint_path=model.checkpoint_path,
            label="sequential",
        )
        try:
            dm = self._run_datamaster(
                context=context,
                label="sequential",
                logical_data_state_id=self.datamaster_state_id,
                algorithm_source=self._render_for_datamaster(model.compiled),
            )
        except MeteredDataMasterFailure as failure:
            return self._datamaster_failure_result(
                context=context,
                algorithm_id=model.logical_algorithm_id,
                algorithm_origin="a_open",
                prior_costs=model.costs,
                prior_usage=model.usage,
                failure=failure,
            )
        return self._result(
            context=context,
            algorithm_id=model.logical_algorithm_id,
            data_state_id=self.datamaster_state_id,
            algorithm_origin="a_open",
            data_origin="released_datamaster",
            metric=dm.metric,
            predictions=dm.predictions_path,
            submission=dm.submission_path,
            costs=_sum_costs(model.costs, dm.costs),
            usage=_sum_usage(model.usage, dm.usage),
        )

    def _joint_public_evaluation(
        self,
        *,
        context: ArmContext,
        logical_algorithm_id: str,
        compiled: CompiledCandidate,
    ) -> tuple[AOpenPhysicalBridge, PublicEvaluation, np.ndarray]:
        """Evaluate or byte-exactly resume one public OOF candidate receipt."""

        if self._joint_plan is None:
            raise ProductionWiringError("joint plan is not loaded")
        cell_root = (
            context.output_dir
            / "production"
            / "joint_cells"
            / logical_algorithm_id
            / self.original_state_id
        )
        bridge = AOpenPhysicalBridge(
            context=self.task_context,
            physical_task=self.prepared.task,
            training=self.prepared.data.training_only,
            prediction=self.prediction,
            output_dir=cell_root / "finalization",
            threads=self.config.threads,
            base_seed=self.config.training_seed,
        )
        request = PublicEvaluationRequest(
            task=self.task_context,
            agent_seed=self.config.agent_seed,
            evaluation_index=0,
            candidate=compiled,
        )
        identity = {
            "version": PRODUCTION_VERSION,
            "role": "immutable_joint_public_oof_evaluation",
            "task_id": self.config.task_id,
            "agent_seed": self.config.agent_seed,
            "training_seed": self.config.training_seed,
            "logical_algorithm_id": logical_algorithm_id,
            "plan_sha256": self._joint_plan.sha256,
            "candidate_id": compiled.candidate_id,
            "preset": compiled.preset,
            "tuning_rung": compiled.tuning_rung,
            "tuning_config_sha256": sha256_text(compiled.tuning_config_json),
            "plugin_sha256": compiled.artifact_hashes["plugin_py"],
            "evaluator_sha256": bridge.evaluator_sha256,
            "public_training_sha256": bridge.public_training_sha256,
        }
        receipt_path = cell_root / "public_evaluation.json"
        if logical_algorithm_id in self._joint_evaluations:
            evaluation = self._joint_evaluations[logical_algorithm_id]
        elif receipt_path.exists():
            receipt = _read_json(receipt_path)
            if set(receipt) != {"schema_version", "identity", "evaluation", "receipt_sha256"}:
                raise ProductionResumeError("joint public-evaluation receipt fields changed")
            unsigned = {
                "schema_version": receipt["schema_version"],
                "identity": receipt["identity"],
                "evaluation": receipt["evaluation"],
            }
            if (
                receipt["schema_version"] != 1
                or receipt["identity"] != identity
                or receipt["receipt_sha256"] != _stable_hash(unsigned)
            ):
                raise ProductionResumeError("joint public-evaluation receipt changed")
            raw = receipt["evaluation"]
            if not isinstance(raw, Mapping) or set(raw) != {
                "status",
                "metric_value",
                "oof_predictions",
                "costs",
                "failure_code",
            }:
                raise ProductionResumeError("joint public-evaluation payload changed")
            if raw["status"] != "complete" or raw["failure_code"] is not None:
                raise ProductionResumeError("saved JOINT anchor evaluation is not complete")
            evaluation = PublicEvaluation.success(
                metric_value=raw["metric_value"],
                oof_predictions=raw["oof_predictions"],
                costs=raw["costs"],
            )
        else:
            evaluation = bridge.evaluate(request)
            if evaluation.status != "complete" or evaluation.metric_value is None:
                raise ProductionWiringError("joint A-open candidate failed public evaluation")
            raw = {
                "status": evaluation.status,
                "metric_value": evaluation.metric_value,
                "oof_predictions": evaluation.oof_predictions,
                "costs": evaluation.costs,
                "failure_code": evaluation.failure_code,
            }
            unsigned = {
                "schema_version": 1,
                "identity": identity,
                "evaluation": raw,
            }
            _write_once_json(
                receipt_path,
                {**unsigned, "receipt_sha256": _stable_hash(unsigned)},
            )
        predictions = bridge.verify_public_evaluation(request, evaluation)
        self._joint_evaluations[logical_algorithm_id] = evaluation
        return bridge, evaluation, predictions

    def _anchor_evidence(
        self,
        *,
        logical_algorithm_id: str,
        evaluation: PublicEvaluation,
        predictions: np.ndarray,
    ) -> AnchorOOFEvidence:
        value = evaluation.oof_predictions
        if not isinstance(value, Mapping):
            raise ProductionWiringError("anchor public OOF record is absent")
        physical = value.get("physical_record")
        if not isinstance(physical, Mapping):
            raise ProductionWiringError("anchor physical OOF record is absent")
        evidence = AnchorOOFEvidence(
            algorithm_id=logical_algorithm_id,
            task=self.prepared.task,
            train_inputs=self.prepared.data.train_inputs,
            train_targets=self.prepared.data.train_targets,
            oof_predictions=predictions,
            public_evaluation_sha256=_require_sha(
                value.get("record_sha256"), "anchor public evaluation hash"
            ),
            public_training_sha256=_require_sha(
                value.get("public_training_sha256"), "anchor public training hash"
            ),
            oof_predictions_sha256=_require_sha(
                physical.get("oof_sha256"), "anchor OOF prediction hash"
            ),
        )
        evidence.validate()
        return evidence

    def joint_plan(self, context: ArmContext) -> JointPlan:
        self._assert_context(context, "JOINT")
        plan = self._plan(
            context.output_dir / "production" / "joint_plan",
            profile_id=(
                f"jsmb-aopen-{self.config.task_id}-seed{self.config.agent_seed}-joint"
            ),
        )
        self._joint_plan = plan
        compiled_by_id: dict[str, CompiledCandidate] = {}
        for candidate in plan.candidates:
            compiled = compile_candidate(plan, candidate.candidate_id, 0)
            logical = (
                "aopen_"
                + _stable_hash(
                    {
                        "plan_sha256": plan.sha256,
                        "candidate_id": candidate.candidate_id,
                        "preset": candidate.preset,
                        "tuning_rung": 0,
                        "plugin_sha256": compiled.artifact_hashes["plugin_py"],
                    }
                )[:32]
            )
            compiled_by_id[logical] = compiled
        self._joint_compiled = compiled_by_id
        if len(compiled_by_id) != 5:
            raise ProductionWiringError("JOINT requires exactly five compiled A-open candidates")
        anchor_ids = sorted(
            logical
            for logical, compiled in compiled_by_id.items()
            if compiled.candidate_id == "anchor"
        )
        if len(anchor_ids) != 1:
            raise ProductionWiringError("JOINT A-open plan requires exactly one cheap anchor")
        anchor_id = anchor_ids[0]
        self._joint_anchor_id = anchor_id
        algorithms = tuple(sorted(compiled_by_id))
        data_states = (self.original_state_id, self.datamaster_state_id)
        cells = {(algorithm, data) for algorithm in algorithms for data in data_states}
        expected_costs = {
            cell: float(self.config.expected_cell_cost_s) for cell in cells
        }
        lattice = FixedCellLattice(
            algorithms=algorithms,
            data_states=data_states,
            anchor_algorithm_id=anchor_id,
            baseline_data_id=self.original_state_id,
            expected_costs=expected_costs,
        )
        _anchor_bridge, anchor_evaluation, anchor_predictions = (
            self._joint_public_evaluation(
                context=context,
                logical_algorithm_id=anchor_id,
                compiled=compiled_by_id[anchor_id],
            )
        )
        anchor_evidence = self._anchor_evidence(
            logical_algorithm_id=anchor_id,
            evaluation=anchor_evaluation,
            predictions=anchor_predictions,
        )
        self._joint_anchor_evidence = anchor_evidence
        evidence = self.mechanism_provider.build(
            task_id=self.config.task_id,
            algorithms=algorithms,
            data_states=data_states,
            anchor_algorithm_id=anchor_id,
            baseline_data_id=self.original_state_id,
            expected_costs=expected_costs,
            anchor_evidence=anchor_evidence,
        )
        if not isinstance(evidence, MechanismEvidence):
            raise ProductionWiringError(
                "mechanism provider returned an invalid evidence bundle"
            )
        public_context = {
            **dict(evidence.public_context),
            "plan_sha256": plan.sha256,
            "public_split_sha256": self.prepared.manifest.public_tree_sha256,
            "rules_sha256": self.prepared.manifest.rules_sha256,
            "mechanism_provider_sha256": self.mechanism_provider.provider_sha256,
            "anchor_public_oof_precedes_expensive_data_purchase": True,
        }
        receipt = self.mechanisms.build_scheduler_priors(
            profile_id=(
                f"jsmb-mechanisms-{self.config.task_id}-"
                f"seed-{self.config.agent_seed}-v1"
            ),
            task_id=self.config.task_id,
            lattice=lattice,
            cell_inputs=evidence.cell_inputs,
            transfer_pairs=evidence.transfer_pairs,
            public_context=public_context,
        )
        self._joint_prior_receipt = receipt
        evidence_rows = []
        for cell in sorted(cells):
            item = evidence.cell_inputs[cell]
            request = item.valuation_request
            evidence_rows.append(
                {
                    "algorithm_id": cell[0],
                    "data_state_id": cell[1],
                    "valuation_request_sha256": (
                        _stable_hash(request.to_hash_payload())
                        if request is not None
                        else None
                    ),
                    "abstention_reason": item.abstention_reason,
                    "reward_history_count": len(item.reward_history),
                    "anchor_transfer_requested": item.anchor_gain is not None,
                }
            )
        mechanism_unsigned = {
            "schema_version": 1,
            "role": "content_addressed_public_oof_mechanism_provider_receipt",
            "task_id": self.config.task_id,
            "agent_seed": self.config.agent_seed,
            "plan_sha256": plan.sha256,
            "mechanism_provider_sha256": self.mechanism_provider.provider_sha256,
            "anchor_algorithm_id": anchor_id,
            "anchor_public_evaluation_sha256": (
                anchor_evidence.public_evaluation_sha256
            ),
            "anchor_oof_predictions_sha256": (
                anchor_evidence.oof_predictions_sha256
            ),
            "public_context_sha256": _stable_hash(public_context),
            "evidence_rows": evidence_rows,
            "transfer_pair_count": len(evidence.transfer_pairs),
            "prior_request_sha256": receipt.bundle.request_sha256,
            "prior_artifact_sha256": receipt.bundle.artifact_sha256,
            "source_or_public_row_content_persisted": False,
        }
        _write_once_json(
            context.output_dir
            / "production"
            / "joint_plan"
            / "mechanism_provider_receipt.json",
            {
                **mechanism_unsigned,
                "receipt_sha256": _stable_hash(mechanism_unsigned),
            },
        )
        _write_once_json(
            context.output_dir / "production" / "joint_plan" / "lattice.json",
            {
                "schema_version": 1,
                "kind": "training_free_scheduler_prior_bundle",
                "plan_sha256": plan.sha256,
                "algorithms": list(algorithms),
                "data_states": list(data_states),
                "cells": [list(cell) for cell in sorted(cells)],
                "prior_artifact_sha256": receipt.bundle.artifact_sha256,
                "prior_request_sha256": receipt.bundle.request_sha256,
                "mechanism_provider_sha256": self.mechanism_provider.provider_sha256,
                "model_generator_sha256": self._model_generator_sha256,
                "data_generator_sha256": self._data_generator_sha256,
            },
        )
        return JointPlan(
            algorithms=algorithms,
            data_states=data_states,
            algorithm_origins={algorithm: "a_open" for algorithm in algorithms},
            data_origins={
                self.original_state_id: "original",
                self.datamaster_state_id: "released_datamaster",
            },
            anchor_algorithm_id=anchor_id,
            baseline_data_id=self.original_state_id,
            expected_costs=dict(receipt.expected_costs),
            expected_gains=dict(receipt.expected_gains),
            prior_sha256=receipt.bundle.artifact_sha256,
            model_generator_sha256=self._model_generator_sha256,
            data_generator_sha256=self._data_generator_sha256,
            budget_s=float(self.config.joint_budget_s),
            max_steps=self.config.joint_max_steps,
        )

    def _joint_candidate_manifest(
        self,
        *,
        context: ArmContext,
        logical_algorithm_id: str,
        compiled: CompiledCandidate,
        evaluation: PublicEvaluation,
        plan: AOpenPlan,
        output_dir: Path,
    ) -> AlgorithmManifest:
        if evaluation.oof_predictions_json is None:
            raise ProductionWiringError("joint A-open evaluation lacks OOF evidence")
        config = {
            "logical_algorithm_id": logical_algorithm_id,
            "candidate_id": compiled.candidate_id,
            "preset": compiled.preset,
            "tuning_rung": compiled.tuning_rung,
            "tuning_config": compiled.tuning_config,
        }
        history = {
            "metric": evaluation.metric_value,
            "costs": evaluation.costs,
            "selection_scope": "public_validation_only",
        }
        manifest = AlgorithmManifest.create(
            task_id=self.config.task_id,
            producer_identity="a_open",
            agent_seed=self.config.agent_seed,
            plan_sha256=plan.sha256,
            compiler_grammar_sha256=sha256_json(describe_allowlist()),
            code_sha256=compiled.artifact_hashes["plugin_py"],
            config_sha256=_stable_hash(config),
            tuning_history_sha256=_stable_hash(history),
            oof_predictions_sha256=sha256_text(evaluation.oof_predictions_json),
            inference_entrypoint="inference.py:run_inference",
            submission_entrypoint="submission.py:build_submission",
            checkpoint_sha256=None,
            capabilities=("cpu", "deterministic_compiler", "predict_proba"),
        )
        _persist_manifest(output_dir / "algorithm_manifest.json", manifest)
        _write_once_json(
            output_dir / "logical_algorithm_binding.json",
            {
                "logical_algorithm_id": logical_algorithm_id,
                "algorithm_manifest_id": manifest.algorithm_id,
                "plugin_sha256": compiled.artifact_hashes["plugin_py"],
            },
        )
        return manifest

    def _joint_aopen_original(
        self,
        context: ArmContext,
        logical_algorithm_id: str,
        compiled: CompiledCandidate,
    ) -> PublicExecutionResult:
        if self._joint_plan is None:
            raise ProductionWiringError("joint plan is not loaded")
        cached = self._joint_results.get(logical_algorithm_id)
        if cached is not None:
            return cached
        cell_root = (
            context.output_dir
            / "production"
            / "joint_cells"
            / logical_algorithm_id
            / self.original_state_id
        )
        bridge, evaluation, _predictions = self._joint_public_evaluation(
            context=context,
            logical_algorithm_id=logical_algorithm_id,
            compiled=compiled,
        )
        finalized = bridge.finalize(
            FinalizationRequest(
                task=self.task_context,
                agent_seed=self.config.agent_seed,
                selected_evaluation_index=0,
                selected_candidate=compiled,
                selected_public_evaluation=evaluation,
            )
        )
        manifest = self._joint_candidate_manifest(
            context=context,
            logical_algorithm_id=logical_algorithm_id,
            compiled=compiled,
            evaluation=evaluation,
            plan=self._joint_plan,
            output_dir=cell_root,
        )
        self._joint_manifests[logical_algorithm_id] = manifest
        state = _original_data_manifest(
            prepared=self.prepared,
            agent_seed=self.config.agent_seed,
            algorithm_code_sha256=manifest.code_sha256,
            output_dir=cell_root / "manifests",
        )
        _write_once_json(
            cell_root / "logical_data_binding.json",
            {
                "logical_data_state_id": self.original_state_id,
                "data_state_manifest_id": state.data_state_id,
            },
        )
        is_anchor = logical_algorithm_id == self._joint_anchor_id
        result = self._result(
            context=context,
            algorithm_id=logical_algorithm_id,
            data_state_id=self.original_state_id,
            algorithm_origin="a_open",
            data_origin="original",
            metric=evaluation.metric_value,
            predictions=cell_root / "finalization" / "test_predictions.bin",
            submission=cell_root / "finalization" / "submission.csv",
            costs=_sum_costs(
                evaluation.costs,
                finalized.costs,
                self._joint_planning_costs if is_anchor else _zero_costs(),
            ),
            usage=(self._joint_planning_usage if is_anchor else _zero_usage()),
        )
        self._joint_results[logical_algorithm_id] = result
        return result

    def joint_cell(
        self, context: ArmContext, cell: tuple[str, str]
    ) -> PublicExecutionResult:
        self._assert_context(context, "JOINT")
        if self._joint_plan is None or not self._joint_compiled:
            # A process restart may call the builder before the first cell; reload
            # the frozen plan without revealing any cell outcome.
            self.joint_plan(context)
        algorithm_id, data_state_id = cell
        if data_state_id == self.original_state_id:
            compiled = self._joint_compiled.get(algorithm_id)
            if compiled is None:
                raise ProductionWiringError("unknown joint A-open algorithm state")
            return self._joint_aopen_original(context, algorithm_id, compiled)
        if data_state_id != self.datamaster_state_id:
            raise ProductionWiringError("unknown joint data state")
        compiled = self._joint_compiled.get(algorithm_id)
        if compiled is None:
            raise ProductionWiringError("unknown joint A-open algorithm state")
        target_receipt = (
            context.output_dir
            / "production"
            / f"joint-{algorithm_id}"
            / "datamaster"
            / "production_receipt.json"
        )
        completed_joint_trees = list(
            (context.output_dir / "production").glob(
                "joint-*/datamaster/production_receipt.json"
            )
        )
        if (
            not target_receipt.is_file()
            and len(completed_joint_trees)
            >= self.config.joint_datamaster_tree_ceiling
        ):
            raise DataMasterEvidenceError(
                "U3 stopped at the shared profile allowance: JOINT may purchase "
                f"at most {self.config.joint_datamaster_tree_ceiling} released "
                "DataMaster trees after mandatory D and SEQ"
            )
        manifest = self._joint_manifests.get(algorithm_id)
        if manifest is None:
            raise ProductionWiringError(
                "joint interaction lacks its purchased original-data manifest"
            )
        self._record_checkpoint_gate(
            context=context,
            logical_algorithm_id=algorithm_id,
            manifest=manifest,
            compiled=compiled,
            checkpoint_path=None,
            label=f"joint-{algorithm_id}",
        )
        source = self._render_for_datamaster(compiled)
        try:
            dm = self._run_datamaster(
                context=context,
                label=f"joint-{algorithm_id}",
                logical_data_state_id=self.datamaster_state_id,
                algorithm_source=source,
            )
        except MeteredDataMasterFailure as failure:
            return self._datamaster_failure_result(
                context=context,
                algorithm_id=algorithm_id,
                algorithm_origin="a_open",
                prior_costs=_zero_costs(),
                prior_usage=_zero_usage(),
                failure=failure,
            )
        return self._result(
            context=context,
            algorithm_id=algorithm_id,
            data_state_id=data_state_id,
            algorithm_origin="a_open",
            data_origin="released_datamaster",
            metric=dm.metric,
            predictions=dm.predictions_path,
            submission=dm.submission_path,
            costs=dm.costs,
            usage=dm.usage,
        )

    def validate_submission(self, context: ArmContext, submission: Path) -> None:
        if context.task_id != self.config.task_id:
            raise ProductionWiringError("submission validator received another task")
        _inside(submission, context.output_dir, "sealed Track-A submission")
        validation = validate_submission(submission, self.prepared.manifest)
        if validation.score_accessed is not False or not validation.finite_values:
            raise ProductionWiringError(
                "submission validation crossed the score boundary"
            )


def build_production_bundle(
    config: ProductionConfig,
    *,
    environment_sha256: str,
    dependencies_sha256: str,
) -> ProductionBundle:
    """Build a frozen block spec and the concrete executors that satisfy it."""

    config.validate()
    _require_sha(environment_sha256, "environment_sha256")
    _require_sha(dependencies_sha256, "dependencies_sha256")
    prepared = load_prepared_public(
        _absolute(config.data_root), config.task_id, fidelity=config.fidelity
    )
    manifest = prepared.manifest
    task_spec = TaskSpec.create(
        task_id=config.task_id,
        competition=config.task_id,
        modality=manifest.modality,
        metric_name=manifest.metric_name,
        metric_direction=manifest.metric_direction,
        submission_schema={
            "id": manifest.sample.columns[0],
            "targets": list(manifest.sample.columns[1:]),
        },
        public_split_sha256=manifest.public_tree_sha256,
        rules_sha256=manifest.rules_sha256,
        resource_budget={
            "wall_seconds": 5400,
            "cpu_threads": config.threads,
            "memory_gb": 32,
        },
        grader_commit=GRADER_COMMIT,
        development_overlap=config.task_id == "spooky-author-identification",
    )
    block_spec = TrackABlockSpec(
        task_spec=task_spec,
        public_data_dir=(
            _absolute(config.data_root) / config.task_id / "prepared" / "public"
        ),
        output_root=_absolute(config.output_root),
        agent_seed=config.agent_seed,
        training_seed=config.training_seed,
        environment_sha256=environment_sha256,
        dependencies_sha256=dependencies_sha256,
        model_generator_sha256=config.model_generator_sha256,
        data_generator_sha256=config.data_generator_sha256,
    )
    block_spec.validate()
    production = ProductionTrackA(config, prepared)
    return ProductionBundle(
        config=config,
        prepared=prepared,
        block_spec=block_spec,
        executors=production.bundle,
    )


__all__ = [
    "DataMasterEvidenceError",
    "MeteredDataMasterFailure",
    "ProductionBundle",
    "ProductionConfig",
    "ProductionResumeError",
    "ProductionTrackA",
    "ProductionWiringError",
    "ReleasedBaselineDescriptor",
    "ReleasedBaselineRun",
    "ReleasedBaselineUnavailable",
    "ReleasedInitialBaselineProvider",
    "build_production_bundle",
]
