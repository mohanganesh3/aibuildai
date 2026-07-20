#!/usr/bin/env python3
"""Causal five-arm orchestration for the JSMB-8 Track-A benchmark.

This module deliberately owns orchestration and evidence boundaries, not model
training.  Physical A-open and DataMaster implementations are injected through
``TrackAExecutors``.  The resulting boundary has three useful properties:

* every arm receives a fresh, capability-scoped memory and output directory;
* selection can observe only the prepared public task and public metrics; and
* JOINT uses :func:`run_live_unified_trajectory`, so an outcome is materialized
  only after U3 has committed the corresponding action.

Each task/agent-seed block has a deterministic randomized arm order, immutable
closure receipts, and append-only JSMB observation/closure ledgers.  A killed
process can therefore recover a completed arm without executing it again.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence

from benchmarks.jsmb_v1.jsmb import (
    AppendOnlyJSONL,
    CellObservation,
    ClosedRun,
    TaskSpec,
    canonical_json,
    sha256_file,
    stable_hash,
)

try:
    from .jsmb_tasks import TaskAdapterError, discover_public_task
    from .unified_scheduler import (
        Cell,
        DecisionLedger,
        HiddenOutcome,
        SchedulerConfig,
        UnifiedPUCTScheduler,
        build_frozen_lattice_actions,
        run_live_unified_trajectory,
    )
except ImportError:  # pragma: no cover - direct script import compatibility
    from jsmb_tasks import TaskAdapterError, discover_public_task
    from unified_scheduler import (
        Cell,
        DecisionLedger,
        HiddenOutcome,
        SchedulerConfig,
        UnifiedPUCTScheduler,
        build_frozen_lattice_actions,
        run_live_unified_trajectory,
    )


SCHEMA_VERSION = 1
TRACK_A_VERSION = "jsmb-track-a-v13-source-use-contract-hardened"
# Arm randomization is part of the frozen experimental protocol.  Keep its
# salt independent from implementation-version bumps so maintenance releases
# cannot silently reorder arms inside a paired block.
ARM_ORDER_SALT = "jsmb-track-a-v3-public-transport-fix"
ARMS = ("B0", "M", "D", "SEQ", "JOINT")
ARM_DEFINITIONS = {
    "B0": "released initial algorithm on original public data",
    "M": "A-open model search on original public data",
    "D": "released DataMaster search with the released initial algorithm frozen",
    "SEQ": "complete A-open model search, then released DataMaster search",
    "JOINT": "same frozen generators controlled jointly by live U3",
}
GENESIS_HASH = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")
_SECRET_RES = (
    re.compile(r"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}"),
)
_PRIVATE_KEYS = frozenset(
    {
        "ground_truth",
        "ground_truth_rows",
        "private",
        "private_data",
        "private_labels",
        "private_path",
        "private_score",
        "test_labels",
        "y_private",
        "y_test",
    }
)
_PRIVATE_COMPONENTS = frozenset(
    {
        "ground_truth",
        "private",
        "private_data",
        "private_labels",
        "test_labels",
        "y_private",
        "y_test",
    }
)
_EXPECTED_ORIGINS = {
    "B0": ("released_initial", "original"),
    "M": ("a_open", "original"),
    "D": ("released_initial", "released_datamaster"),
    "SEQ": ("a_open", "released_datamaster"),
}
_REQUIRED_COSTS = ("process_cpu_s", "wall_s", "max_rss_mb")
_REQUIRED_USAGE = ("input_tokens", "output_tokens", "inr")


class TrackAError(RuntimeError):
    """A frozen Track-A invariant was violated."""


class PrivateDataViolation(TrackAError):
    """Private-label-shaped data or paths crossed the public execution seam."""


class ArmIsolationError(TrackAError):
    """An executor changed another arm's state."""


class ResumeDriftError(TrackAError):
    """Existing immutable work conflicts with the requested invocation."""


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise TrackAError(f"{name} must be a lowercase SHA-256")
    return value


def _require_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise TrackAError(f"{name} must be a bounded safe identifier")
    return value


def _require_public_identifier(value: Any, name: str) -> str:
    result = _require_identifier(value, name)
    normalized = result.casefold().replace("-", "_")
    if normalized in _PRIVATE_COMPONENTS or normalized.startswith("private_"):
        raise PrivateDataViolation(f"private-shaped identifier is forbidden for {name}")
    return result


def _finite_nonnegative_mapping(
    value: Mapping[str, Any], *, name: str, required: Sequence[str]
) -> dict[str, float]:
    if not isinstance(value, Mapping) or set(required) - set(value):
        raise TrackAError(f"{name} must contain {list(required)}")
    result: dict[str, float] = {}
    for key, item in value.items():
        _require_identifier(str(key), f"{name} key")
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            or float(item) < 0.0
        ):
            raise TrackAError(f"{name}.{key} must be finite and nonnegative")
        result[str(key)] = float(item)
    return result


def _reject_private(value: Any, path: str = "value") -> None:
    """Reject private-label and credential-shaped content recursively."""

    if dataclasses.is_dataclass(value):
        _reject_private(dataclasses.asdict(value), path)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if normalized in _PRIVATE_KEYS or normalized.startswith("private_label"):
                raise PrivateDataViolation(f"private field is forbidden at {path}.{key}")
            _reject_private(item, f"{path}.{key}")
        return
    if isinstance(value, (tuple, list, set, frozenset)):
        for index, item in enumerate(value):
            _reject_private(item, f"{path}[{index}]")
        return
    if isinstance(value, Path):
        _reject_private_path(value, path)
        return
    if isinstance(value, str):
        for pattern in _SECRET_RES:
            if pattern.search(value):
                raise TrackAError(f"credential-shaped value is forbidden at {path}")
        # A prose failure message may use the word "private" legitimately.  We
        # reject it only when it is shaped like a path component.
        if re.search(r"(?:^|[/\\])private(?:[/\\]|$)", value, re.IGNORECASE):
            raise PrivateDataViolation(f"private-shaped path is forbidden at {path}")


def _reject_private_path(path: Path, name: str) -> None:
    parts = list(Path(path).parts)
    # macOS canonically hosts /var and /tmp beneath the OS-owned /private
    # prefix (for example /private/var/folders/...).  That prefix carries no
    # benchmark semantics.  Ignore only this exact system prefix; any later
    # component named private, including prepared/private, remains forbidden.
    if (
        len(parts) >= 3
        and parts[0] == os.path.sep
        and parts[1].casefold() == "private"
        and parts[2].casefold() in {"var", "tmp"}
    ):
        parts = parts[3:]
    for part in parts:
        normalized = part.casefold().replace("-", "_")
        stem = Path(normalized).stem
        if normalized in _PRIVATE_COMPONENTS or stem in _PRIVATE_COMPONENTS:
            raise PrivateDataViolation(f"private-shaped path is forbidden for {name}")


def _atomic_write(path: Path, payload: bytes, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_once(path: Path, payload: bytes, *, mode: int = 0o600) -> None:
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise ResumeDriftError(f"immutable artifact drifted: {path.name}")
        return
    _atomic_write(path, payload, mode=mode)


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _safe_file_within(path: Path, root: Path, name: str) -> Path:
    lexical = Path(os.path.abspath(os.fspath(path)))
    root_lexical = Path(os.path.abspath(os.fspath(root)))
    try:
        lexical.relative_to(root_lexical)
    except ValueError as exc:
        raise TrackAError(f"{name} must stay inside its arm output directory") from exc
    _reject_private_path(lexical.relative_to(root_lexical), name)
    current = Path(lexical.anchor)
    for part in lexical.parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError as exc:
            raise TrackAError(f"{name} does not exist") from exc
        if stat.S_ISLNK(mode):
            raise TrackAError(f"symlink is forbidden for {name}")
    if not lexical.is_file():
        raise TrackAError(f"{name} must be a regular file")
    return lexical


def _reject_existing_symlink_chain(path: Path, name: str) -> None:
    """Reject symlinks in the existing prefix of a possibly-new path."""

    lexical = Path(os.path.abspath(os.fspath(path)))
    current = Path(lexical.anchor)
    for part in lexical.parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise TrackAError(f"symlink is forbidden in {name}")


def _directory_digest(path: Path) -> str | None:
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_dir():
        return stable_hash({"kind": "unexpected", "path": path.name})
    records: list[dict[str, Any]] = []
    for item in sorted(path.rglob("*"), key=lambda candidate: candidate.as_posix()):
        relative = item.relative_to(path).as_posix()
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode):
            records.append({"path": relative, "kind": "symlink", "target": os.readlink(item)})
        elif stat.S_ISDIR(mode):
            records.append({"path": relative, "kind": "directory"})
        elif stat.S_ISREG(mode):
            records.append(
                {
                    "path": relative,
                    "kind": "file",
                    "bytes": item.stat().st_size,
                    "sha256": sha256_file(item),
                }
            )
        else:
            records.append({"path": relative, "kind": "special"})
    return stable_hash(records)


def _foreign_arm_snapshot(arms_root: Path, current_arm: str) -> dict[str, str | None]:
    return {
        arm: _directory_digest(arms_root / arm)
        for arm in ARMS
        if arm != current_arm
    }


def _guard_arm_call(
    *, arms_root: Path, current_arm: str, callback: Callable[..., Any], args: tuple[Any, ...]
) -> Any:
    before = _foreign_arm_snapshot(arms_root, current_arm)
    callback_error: BaseException | None = None
    result: Any = None
    try:
        result = callback(*args)
    except BaseException as exc:  # preserve KeyboardInterrupt/SystemExit semantics
        callback_error = exc
    after = _foreign_arm_snapshot(arms_root, current_arm)
    if before != after:
        raise ArmIsolationError(f"{current_arm} executor modified another arm's state")
    if callback_error is not None:
        raise callback_error
    return result


class ArmMemory:
    """A capability-scoped, append-only key/value memory for exactly one arm."""

    __slots__ = ("__arm", "__path")

    def __init__(self, arm: str, path: Path):
        self.__arm = arm
        self.__path = path

    @property
    def arm(self) -> str:
        return self.__arm

    def _events(self) -> list[dict[str, Any]]:
        path = self.__path
        if not path.exists():
            return []
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            raise ResumeDriftError("arm memory ends with a partial event")
        events: list[dict[str, Any]] = []
        previous = GENESIS_HASH
        for index, line in enumerate(raw.splitlines()):
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ResumeDriftError("arm memory contains invalid JSON") from exc
            if canonical_json(event).encode("utf-8") != line:
                raise ResumeDriftError("arm memory is not canonically encoded")
            unsigned = {key: value for key, value in event.items() if key != "event_sha256"}
            if (
                event.get("schema_version") != SCHEMA_VERSION
                or event.get("index") != index
                or event.get("arm") != self.__arm
                or event.get("previous_sha256") != previous
                or event.get("event_sha256") != stable_hash(unsigned)
            ):
                raise ResumeDriftError("arm memory hash chain is invalid")
            _reject_private(event, "arm_memory")
            previous = event["event_sha256"]
            events.append(event)
        return events

    def put_once(self, key: str, value: Any) -> str:
        _require_identifier(key, "memory key")
        _reject_private(value, f"memory.{key}")
        self.__path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.__path.with_suffix(".lock")
        with _exclusive_lock(lock):
            events = self._events()
            matches = [event for event in events if event["key"] == key]
            if matches:
                if len(matches) != 1 or matches[0]["value"] != value:
                    raise ArmIsolationError(f"arm memory key {key!r} is immutable")
                return str(matches[0]["event_sha256"])
            unsigned = {
                "schema_version": SCHEMA_VERSION,
                "index": len(events),
                "arm": self.__arm,
                "key": key,
                "value": value,
                "previous_sha256": events[-1]["event_sha256"] if events else GENESIS_HASH,
            }
            event = {**unsigned, "event_sha256": stable_hash(unsigned)}
            encoded = canonical_json(event).encode("utf-8") + b"\n"
            descriptor = os.open(self.__path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                offset = 0
                while offset < len(encoded):
                    written = os.write(descriptor, encoded[offset:])
                    if written <= 0:
                        raise TrackAError("failed to append arm memory")
                    offset += written
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            return event["event_sha256"]

    def read(self, key: str) -> Any | None:
        _require_identifier(key, "memory key")
        matches = [event for event in self._events() if event["key"] == key]
        if len(matches) > 1:
            raise ResumeDriftError("arm memory contains a duplicate key")
        return None if not matches else matches[0]["value"]

    @property
    def root_hash(self) -> str:
        events = self._events()
        return events[-1]["event_sha256"] if events else GENESIS_HASH


@dataclasses.dataclass(frozen=True)
class TrackABlockSpec:
    task_spec: TaskSpec
    public_data_dir: Path
    output_root: Path
    agent_seed: int
    training_seed: int
    environment_sha256: str
    dependencies_sha256: str
    model_generator_sha256: str
    data_generator_sha256: str
    randomization_seed: int = 20260714

    def validate(self) -> None:
        self.task_spec.validate()
        if self.agent_seed not in (0, 1, 2):
            raise TrackAError("agent_seed must be one of 0, 1, or 2")
        if (
            isinstance(self.training_seed, bool)
            or not isinstance(self.training_seed, int)
            or self.training_seed < 0
        ):
            raise TrackAError("training_seed must be a nonnegative integer")
        if isinstance(self.randomization_seed, bool) or not isinstance(self.randomization_seed, int):
            raise TrackAError("randomization_seed must be an integer")
        for name in (
            "environment_sha256",
            "dependencies_sha256",
            "model_generator_sha256",
            "data_generator_sha256",
        ):
            _require_sha256(getattr(self, name), name)
        public = Path(os.path.abspath(os.fspath(self.public_data_dir)))
        output = Path(os.path.abspath(os.fspath(self.output_root)))
        _reject_existing_symlink_chain(output, "output_root")
        if public == output or public in output.parents or output in public.parents:
            raise TrackAError("public data and Track-A output trees must be disjoint")


@dataclasses.dataclass(frozen=True)
class ArmContext:
    task_id: str
    metric_name: str
    metric_direction: str
    arm: str
    system_definition: str
    agent_seed: int
    training_seed: int
    public_data_dir: Path
    output_dir: Path
    memory: ArmMemory
    model_generator_sha256: str
    data_generator_sha256: str


@dataclasses.dataclass(frozen=True)
class PublicExecutionResult:
    """Executor result containing public-validation evidence only."""

    algorithm_id: str
    data_state_id: str
    algorithm_origin: str
    data_origin: str
    status: str
    public_metric_value: float | None
    predictions_path: Path | None
    submission_path: Path | None
    costs: Mapping[str, float]
    sarvam_usage: Mapping[str, float]
    model_generator_sha256: str | None = None
    data_generator_sha256: str | None = None
    failure_class: str | None = None
    failure_message: str | None = None

    @classmethod
    def failure(
        cls,
        *,
        algorithm_id: str,
        data_state_id: str,
        algorithm_origin: str,
        data_origin: str,
        failure_class: str,
        failure_message: str,
        model_generator_sha256: str | None,
        data_generator_sha256: str | None,
        status: str = "failed",
    ) -> "PublicExecutionResult":
        return cls(
            algorithm_id=algorithm_id,
            data_state_id=data_state_id,
            algorithm_origin=algorithm_origin,
            data_origin=data_origin,
            status=status,
            public_metric_value=None,
            predictions_path=None,
            submission_path=None,
            costs={"process_cpu_s": 0.0, "wall_s": 0.0, "max_rss_mb": 0.0, "gpu_s": 0.0},
            sarvam_usage={"input_tokens": 0.0, "output_tokens": 0.0, "inr": 0.0},
            model_generator_sha256=model_generator_sha256,
            data_generator_sha256=data_generator_sha256,
            failure_class=failure_class,
            failure_message=failure_message,
        )


@dataclasses.dataclass(frozen=True)
class JointPlan:
    """Frozen lattice and priors.  This schema has no outcome field."""

    algorithms: tuple[str, ...]
    data_states: tuple[str, ...]
    algorithm_origins: Mapping[str, str]
    data_origins: Mapping[str, str]
    anchor_algorithm_id: str
    baseline_data_id: str
    expected_costs: Mapping[Cell, float]
    expected_gains: Mapping[Cell, float]
    prior_sha256: str
    model_generator_sha256: str
    data_generator_sha256: str
    budget_s: float
    max_steps: int

    def validate(self, spec: TrackABlockSpec) -> None:
        algorithms = tuple(self.algorithms)
        data_states = tuple(self.data_states)
        if len(algorithms) != 5 or len(set(algorithms)) != len(algorithms):
            raise TrackAError("JOINT requires exactly five unique A-open algorithm states")
        if len(data_states) != 2 or len(set(data_states)) != len(data_states):
            raise TrackAError("JOINT requires exactly two unique data states")
        for identifier in (*algorithms, *data_states):
            _require_public_identifier(identifier, "JOINT state ID")
        if self.anchor_algorithm_id not in algorithms or self.baseline_data_id not in data_states:
            raise TrackAError("JOINT anchor/baseline is outside the lattice")
        if set(self.algorithm_origins) != set(algorithms) or set(self.data_origins) != set(data_states):
            raise TrackAError("JOINT provenance maps must cover the exact lattice axes")
        if any(self.algorithm_origins[algorithm] != "a_open" for algorithm in algorithms):
            raise TrackAError("all five JOINT algorithms, including its anchor, must be A-open candidates")
        if self.data_origins[self.baseline_data_id] != "original":
            raise TrackAError("JOINT baseline must be original public data")
        if any(
            self.data_origins[data] != "released_datamaster"
            for data in data_states
            if data != self.baseline_data_id
        ):
            raise TrackAError("JOINT non-baseline data must come from released DataMaster")
        cells = {(algorithm, data) for algorithm in algorithms for data in data_states}
        if set(self.expected_costs) != cells or set(self.expected_gains) != cells:
            raise TrackAError("JOINT priors must cover the exact frozen lattice")
        for cell, cost in self.expected_costs.items():
            if not math.isfinite(float(cost)) or float(cost) <= 0.0:
                raise TrackAError(f"JOINT expected cost must be positive for {cell}")
        for gain in self.expected_gains.values():
            if not math.isfinite(float(gain)):
                raise TrackAError("JOINT expected gains must be finite")
        _require_sha256(self.prior_sha256, "prior_sha256")
        if self.model_generator_sha256 != spec.model_generator_sha256:
            raise TrackAError("JOINT model generator differs from the matched M/SEQ generator")
        if self.data_generator_sha256 != spec.data_generator_sha256:
            raise TrackAError("JOINT data generator differs from the matched D/SEQ generator")
        if not math.isfinite(float(self.budget_s)) or float(self.budget_s) <= 0.0:
            raise TrackAError("JOINT budget_s must be positive")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise TrackAError("JOINT max_steps must be a positive integer")


class ArmRunner(Protocol):
    def __call__(self, context: ArmContext) -> PublicExecutionResult: ...


class JointPlanBuilder(Protocol):
    def __call__(self, context: ArmContext) -> JointPlan: ...


class JointCellRunner(Protocol):
    def __call__(self, context: ArmContext, cell: Cell) -> PublicExecutionResult: ...


class SubmissionValidator(Protocol):
    def __call__(self, context: ArmContext, submission: Path) -> None: ...


@dataclasses.dataclass(frozen=True)
class TrackAExecutors:
    b0: ArmRunner
    model: ArmRunner
    data: ArmRunner
    sequential: ArmRunner
    joint_plan: JointPlanBuilder
    joint_cell: JointCellRunner
    validate_submission: SubmissionValidator
    scheduler_factory: Callable[[ArmContext], UnifiedPUCTScheduler] = (
        lambda _context: UnifiedPUCTScheduler(SchedulerConfig())
    )


@dataclasses.dataclass(frozen=True)
class TrackABlockResult:
    task_id: str
    agent_seed: int
    block_root: Path
    execution_order: tuple[str, ...]
    closed_runs: tuple[ClosedRun, ...]
    observations: tuple[CellObservation, ...]
    resumed_arms: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _SealedExecution:
    result: PublicExecutionResult
    predictions_sha256: str | None
    submission_sha256: str | None
    sealed_predictions: Path | None
    sealed_submission: Path | None


def randomized_arm_order(
    task_id: str, agent_seed: int, randomization_seed: int = 20260714
) -> tuple[str, ...]:
    """Return a reproducible score-blind permutation for one paired block."""

    _require_identifier(task_id, "task_id")
    if agent_seed not in (0, 1, 2):
        raise TrackAError("agent_seed must be one of 0, 1, or 2")
    if isinstance(randomization_seed, bool) or not isinstance(randomization_seed, int):
        raise TrackAError("randomization_seed must be an integer")
    ranked = sorted(
        ARMS,
        key=lambda arm: stable_hash(
            {
                "version": ARM_ORDER_SALT,
                "task_id": task_id,
                "agent_seed": agent_seed,
                "randomization_seed": randomization_seed,
                "arm": arm,
            }
        ),
    )
    return tuple(ranked)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _verify_public_boundary(spec: TrackABlockSpec) -> None:
    public = Path(os.path.abspath(os.fspath(spec.public_data_dir)))
    _reject_private_path(public, "public_data_dir")
    if (
        public.name != "public"
        or public.parent.name != "prepared"
        or public.parent.parent.name != spec.task_spec.task_id
    ):
        raise PrivateDataViolation(
            "Track A accepts only <data-root>/<task>/prepared/public"
        )
    # The execution host must contain no private sibling at all.  This metadata
    # check does not list or read that tree; it simply refuses to run if private
    # labels were accidentally transferred beside the public partition.
    if os.path.lexists(public.parent / "private"):
        raise PrivateDataViolation("prepared/private must not exist on the execution host")
    try:
        manifest = discover_public_task(public.parents[2], spec.task_spec.task_id)
    except TaskAdapterError as exc:
        raise PrivateDataViolation("prepared public task failed the leakage audit") from exc
    if manifest.public_tree_sha256 != spec.task_spec.public_split_sha256:
        raise ResumeDriftError("prepared public tree differs from the frozen TaskSpec")
    if manifest.rules_sha256 != spec.task_spec.rules_sha256:
        raise ResumeDriftError("prepared public rules differ from the frozen TaskSpec")
    if (
        manifest.metric_name != spec.task_spec.metric_name
        or manifest.metric_direction != spec.task_spec.metric_direction
    ):
        raise ResumeDriftError("prepared public metric differs from the frozen TaskSpec")


def _invocation_payload(spec: TrackABlockSpec) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "track_a_version": TRACK_A_VERSION,
        "task_spec_id": spec.task_spec.spec_id,
        "task_id": spec.task_spec.task_id,
        "agent_seed": spec.agent_seed,
        "training_seed": spec.training_seed,
        "environment_sha256": spec.environment_sha256,
        "dependencies_sha256": spec.dependencies_sha256,
        "model_generator_sha256": spec.model_generator_sha256,
        "data_generator_sha256": spec.data_generator_sha256,
        "randomization_seed": spec.randomization_seed,
        "public_split_sha256": spec.task_spec.public_split_sha256,
        "rules_sha256": spec.task_spec.rules_sha256,
    }


def _make_context(
    spec: TrackABlockSpec, *, arm: str, arm_dir: Path
) -> ArmContext:
    arm_dir.mkdir(parents=True, exist_ok=True)
    return ArmContext(
        task_id=spec.task_spec.task_id,
        metric_name=spec.task_spec.metric_name,
        metric_direction=spec.task_spec.metric_direction,
        arm=arm,
        system_definition=ARM_DEFINITIONS[arm],
        agent_seed=spec.agent_seed,
        training_seed=spec.training_seed,
        public_data_dir=Path(os.path.abspath(os.fspath(spec.public_data_dir))),
        output_dir=arm_dir,
        memory=ArmMemory(arm, arm_dir / "memory" / "events.jsonl"),
        model_generator_sha256=spec.model_generator_sha256,
        data_generator_sha256=spec.data_generator_sha256,
    )


def _validate_result(
    result: PublicExecutionResult,
    *,
    context: ArmContext,
    expected_cell: Cell | None = None,
    algorithm_origin: str | None = None,
    data_origin: str | None = None,
) -> None:
    if not isinstance(result, PublicExecutionResult):
        raise TrackAError("executor must return PublicExecutionResult")
    _require_public_identifier(result.algorithm_id, "algorithm_id")
    _require_public_identifier(result.data_state_id, "data_state_id")
    if expected_cell is not None and (result.algorithm_id, result.data_state_id) != expected_cell:
        raise TrackAError("executor returned a different cell than U3 committed")
    if result.algorithm_origin not in {"released_initial", "a_open"}:
        raise TrackAError("invalid algorithm origin")
    if result.data_origin not in {"original", "released_datamaster"}:
        raise TrackAError("invalid data origin")
    if algorithm_origin is not None and result.algorithm_origin != algorithm_origin:
        raise TrackAError("executor algorithm origin violates the arm definition")
    if data_origin is not None and result.data_origin != data_origin:
        raise TrackAError("executor data origin violates the arm definition")
    if result.status not in {"complete", "failed", "censored"}:
        raise TrackAError("executor status is invalid")
    _finite_nonnegative_mapping(result.costs, name="costs", required=_REQUIRED_COSTS)
    _finite_nonnegative_mapping(result.sarvam_usage, name="sarvam_usage", required=_REQUIRED_USAGE)

    required_model = context.arm in {"M", "SEQ", "JOINT"}
    required_data = context.arm in {"D", "SEQ", "JOINT"}
    if required_model:
        if result.model_generator_sha256 != context.model_generator_sha256:
            raise TrackAError("executor used a different model generator")
    elif result.model_generator_sha256 is not None:
        raise TrackAError("arm may not claim use of the model generator")
    if required_data:
        if result.data_generator_sha256 != context.data_generator_sha256:
            raise TrackAError("executor used a different data generator")
    elif result.data_generator_sha256 is not None:
        raise TrackAError("arm may not claim use of the data generator")

    if result.status == "complete":
        if (
            isinstance(result.public_metric_value, bool)
            or not isinstance(result.public_metric_value, (int, float))
            or not math.isfinite(float(result.public_metric_value))
        ):
            raise TrackAError("complete result requires a finite public metric")
        if result.predictions_path is None or result.submission_path is None:
            raise TrackAError("complete result requires predictions and a submission")
        if result.failure_class is not None or result.failure_message is not None:
            raise TrackAError("complete result cannot contain failure fields")
        _safe_file_within(result.predictions_path, context.output_dir, "predictions_path")
        _safe_file_within(result.submission_path, context.output_dir, "submission_path")
    else:
        if (
            result.public_metric_value is not None
            or result.predictions_path is not None
            or result.submission_path is not None
        ):
            raise TrackAError("failed/censored result cannot contain outcome artifacts")
        _require_identifier(result.failure_class, "failure_class")
        if not isinstance(result.failure_message, str) or not result.failure_message.strip():
            raise TrackAError("failed/censored result requires a failure message")
    _reject_private(
        {
            "algorithm_id": result.algorithm_id,
            "data_state_id": result.data_state_id,
            "status": result.status,
            "metric": result.public_metric_value,
            "predictions_path": result.predictions_path,
            "submission_path": result.submission_path,
            "costs": dict(result.costs),
            "sarvam_usage": dict(result.sarvam_usage),
            "failure_class": result.failure_class,
            "failure_message": result.failure_message,
        },
        "public_result",
    )


def _copy_immutable(source: Path, destination: Path) -> str:
    payload = source.read_bytes()
    if destination.exists():
        if destination.is_symlink() or destination.read_bytes() != payload:
            raise ResumeDriftError(f"sealed artifact drifted: {destination.name}")
    else:
        _atomic_write(destination, payload, mode=0o400)
    os.chmod(destination, 0o400)
    return hashlib.sha256(payload).hexdigest()


def _seal_result(
    result: PublicExecutionResult,
    *,
    context: ArmContext,
    arms_root: Path,
    validator: SubmissionValidator,
) -> _SealedExecution:
    if result.status != "complete":
        return _SealedExecution(result, None, None, None, None)
    assert result.predictions_path is not None and result.submission_path is not None
    cell_digest = stable_hash(
        {"algorithm_id": result.algorithm_id, "data_state_id": result.data_state_id}
    )
    cell_root = context.output_dir / "sealed_cells" / cell_digest
    prediction_source = _safe_file_within(
        result.predictions_path, context.output_dir, "predictions_path"
    )
    submission_source = _safe_file_within(
        result.submission_path, context.output_dir, "submission_path"
    )
    pred_suffix = prediction_source.suffix if prediction_source.suffix else ".bin"
    sub_suffix = submission_source.suffix if submission_source.suffix else ".bin"
    sealed_predictions = cell_root / f"predictions{pred_suffix}"
    sealed_submission = cell_root / f"submission{sub_suffix}"
    predictions_sha = _copy_immutable(prediction_source, sealed_predictions)
    submission_sha = _copy_immutable(submission_source, sealed_submission)
    _guard_arm_call(
        arms_root=arms_root,
        current_arm=context.arm,
        callback=validator,
        args=(context, sealed_submission),
    )
    return _SealedExecution(
        result=result,
        predictions_sha256=predictions_sha,
        submission_sha256=submission_sha,
        sealed_predictions=sealed_predictions,
        sealed_submission=sealed_submission,
    )


def _to_loss(metric_value: float, direction: str) -> float:
    return float(metric_value) if direction == "minimize" else -float(metric_value)


def _to_observation(
    sealed: _SealedExecution, *, context: ArmContext
) -> CellObservation:
    result = sealed.result
    return CellObservation.create(
        task_id=context.task_id,
        arm=context.arm,
        algorithm_id=result.algorithm_id,
        data_state_id=result.data_state_id,
        agent_seed=context.agent_seed,
        training_seed=context.training_seed,
        status=result.status,
        metric_name=context.metric_name,
        metric_direction=context.metric_direction,
        metric_value=(
            None if result.public_metric_value is None else float(result.public_metric_value)
        ),
        predictions_sha256=sealed.predictions_sha256,
        costs=dict(result.costs),
        sarvam_usage=dict(result.sarvam_usage),
        failure_class=result.failure_class,
        failure_message=result.failure_message,
    )


def _generic_failure(context: ArmContext, exc: Exception) -> PublicExecutionResult:
    algorithm_origin, data_origin = _EXPECTED_ORIGINS[context.arm]
    return PublicExecutionResult.failure(
        algorithm_id=f"failed_algorithm_{context.arm}",
        data_state_id=f"failed_data_{context.arm}",
        algorithm_origin=algorithm_origin,
        data_origin=data_origin,
        failure_class=type(exc).__name__[:200] or "executor_failure",
        # Do not persist exception text: it can contain a private path or a key.
        failure_message="The injected executor failed without a public result.",
        model_generator_sha256=(
            context.model_generator_sha256 if context.arm in {"M", "SEQ"} else None
        ),
        data_generator_sha256=(
            context.data_generator_sha256 if context.arm in {"D", "SEQ"} else None
        ),
    )


def _selection_ledger_root(arm_dir: Path, observation: CellObservation) -> str:
    unsigned = {
        "schema_version": SCHEMA_VERSION,
        "sequence": 0,
        "previous_event_sha256": GENESIS_HASH,
        "selection_scope": "public_validation_only",
        "selected_observation_id": observation.observation_id,
        "metric_name": observation.metric_name,
        "metric_direction": observation.metric_direction,
        "metric_value": observation.metric_value,
    }
    event = {**unsigned, "event_sha256": stable_hash(unsigned)}
    _write_once(
        arm_dir / "selection" / "decisions.jsonl",
        canonical_json(event).encode("utf-8") + b"\n",
    )
    return str(event["event_sha256"])


def _run_generic_arm(
    *,
    context: ArmContext,
    arms_root: Path,
    runner: ArmRunner,
    validator: SubmissionValidator,
) -> tuple[list[_SealedExecution], _SealedExecution, str]:
    try:
        result = _guard_arm_call(
            arms_root=arms_root,
            current_arm=context.arm,
            callback=runner,
            args=(context,),
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except TrackAError:
        raise
    except Exception as exc:
        result = _generic_failure(context, exc)
    origins = _EXPECTED_ORIGINS[context.arm]
    _validate_result(
        result,
        context=context,
        algorithm_origin=origins[0],
        data_origin=origins[1],
    )
    sealed = _seal_result(
        result, context=context, arms_root=arms_root, validator=validator
    )
    observation = _to_observation(sealed, context=context)
    decision_root = _selection_ledger_root(context.output_dir, observation)
    return [sealed], sealed, decision_root


def _joint_callback_failure(
    context: ArmContext,
    *,
    plan: JointPlan,
    cell: Cell,
    exc: Exception,
) -> PublicExecutionResult:
    return PublicExecutionResult.failure(
        algorithm_id=cell[0],
        data_state_id=cell[1],
        algorithm_origin=str(plan.algorithm_origins[cell[0]]),
        data_origin=str(plan.data_origins[cell[1]]),
        failure_class=type(exc).__name__[:200] or "executor_failure",
        failure_message="The injected JOINT cell executor failed without a public result.",
        model_generator_sha256=context.model_generator_sha256,
        data_generator_sha256=context.data_generator_sha256,
    )


def _run_joint_arm(
    *,
    spec: TrackABlockSpec,
    context: ArmContext,
    arms_root: Path,
    executors: TrackAExecutors,
) -> tuple[list[_SealedExecution], _SealedExecution, str]:
    try:
        plan = _guard_arm_call(
            arms_root=arms_root,
            current_arm=context.arm,
            callback=executors.joint_plan,
            args=(context,),
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except TrackAError:
        raise
    except Exception as exc:
        failure = PublicExecutionResult.failure(
            algorithm_id="failed_joint_anchor",
            data_state_id="failed_joint_original",
            algorithm_origin="released_initial",
            data_origin="original",
            failure_class=type(exc).__name__[:200] or "executor_failure",
            failure_message="The injected JOINT planner failed without a public plan.",
            model_generator_sha256=context.model_generator_sha256,
            data_generator_sha256=context.data_generator_sha256,
        )
        _validate_result(failure, context=context)
        sealed_failure = _seal_result(
            failure,
            context=context,
            arms_root=arms_root,
            validator=executors.validate_submission,
        )
        observation = _to_observation(sealed_failure, context=context)
        return (
            [sealed_failure],
            sealed_failure,
            _selection_ledger_root(context.output_dir, observation),
        )
    if not isinstance(plan, JointPlan):
        raise TrackAError("joint_plan must return JointPlan")
    plan.validate(spec)
    decision_ledger = DecisionLedger(context.output_dir / "u3_decisions")
    root_cell = (plan.anchor_algorithm_id, plan.baseline_data_id)
    sealed_by_cell: dict[Cell, _SealedExecution] = {}

    def execute(cell: Cell) -> _SealedExecution:
        try:
            result = _guard_arm_call(
                arms_root=arms_root,
                current_arm=context.arm,
                callback=executors.joint_cell,
                args=(context, cell),
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except TrackAError:
            raise
        except Exception as exc:
            result = _joint_callback_failure(context, plan=plan, cell=cell, exc=exc)
        _validate_result(
            result,
            context=context,
            expected_cell=cell,
            algorithm_origin=str(plan.algorithm_origins[cell[0]]),
            data_origin=str(plan.data_origins[cell[1]]),
        )
        sealed = _seal_result(
            result,
            context=context,
            arms_root=arms_root,
            validator=executors.validate_submission,
        )
        sealed_by_cell[cell] = sealed
        return sealed

    root = execute(root_cell)
    root_result = root.result
    if root_result.status != "complete":
        observation = _to_observation(root, context=context)
        return [root], root, _selection_ledger_root(context.output_dir, observation)

    assert root_result.public_metric_value is not None
    root_outcome = HiddenOutcome(
        loss=_to_loss(root_result.public_metric_value, context.metric_direction),
        actual_cost_s=float(root_result.costs["process_cpu_s"]),
    )
    actions = build_frozen_lattice_actions(
        algorithms=plan.algorithms,
        data_states=plan.data_states,
        anchor_algorithm_id=plan.anchor_algorithm_id,
        baseline_data_id=plan.baseline_data_id,
        expected_costs=plan.expected_costs,
        expected_gains=plan.expected_gains,
        prior_sha256=plan.prior_sha256,
    )

    def live_evaluate(cell: Cell) -> HiddenOutcome:
        sealed = execute(cell)
        result = sealed.result
        if result.status == "complete":
            assert result.public_metric_value is not None
            return HiddenOutcome(
                loss=_to_loss(result.public_metric_value, context.metric_direction),
                actual_cost_s=float(result.costs["process_cpu_s"]),
            )
        return HiddenOutcome(
            loss=None,
            actual_cost_s=float(result.costs["process_cpu_s"]),
            status=result.status,
            failure_kind=result.failure_class,
        )

    _decisions, online_observations = run_live_unified_trajectory(
        task_id=context.task_id,
        run_id=f"track-a-{context.task_id}-{context.agent_seed}-JOINT",
        algorithms=plan.algorithms,
        data_states=plan.data_states,
        anchor_algorithm_id=plan.anchor_algorithm_id,
        baseline_data_id=plan.baseline_data_id,
        actions=actions,
        root_outcome=root_outcome,
        evaluate=live_evaluate,
        scheduler=executors.scheduler_factory(context),
        budget_s=float(plan.budget_s),
        max_steps=plan.max_steps,
        ledger=decision_ledger,
    )
    ordered = [sealed_by_cell[observation.cell] for observation in online_observations]
    complete = [
        sealed
        for sealed in ordered
        if sealed.result.status == "complete"
        and sealed.result.public_metric_value is not None
    ]
    if not complete:  # root completion makes this unreachable, retained fail-closed.
        selected = root
    else:
        selected = min(
            complete,
            key=lambda sealed: (
                _to_loss(
                    float(sealed.result.public_metric_value), context.metric_direction
                ),
                sealed.result.algorithm_id,
                sealed.result.data_state_id,
            ),
        )
    return ordered, selected, str(decision_ledger.audit()["last_event_sha256"])


def _append_if_missing(ledger: AppendOnlyJSONL, record: Any) -> None:
    matches = [item for item in ledger.read() if item.record_id == record.record_id]
    if matches:
        if len(matches) != 1 or matches[0].to_dict() != record.to_dict():
            raise ResumeDriftError("append-only ledger contains a conflicting record")
        return
    ledger.append(record)


def _final_artifact(
    *,
    context: ArmContext,
    arms_root: Path,
    selected: _SealedExecution,
    observation: CellObservation,
    validator: SubmissionValidator,
) -> tuple[Path, str]:
    closed_root = context.output_dir / "closed"
    if selected.result.status == "complete":
        if selected.sealed_submission is None:
            raise TrackAError("selected complete cell has no sealed submission")
        suffix = selected.sealed_submission.suffix or ".bin"
        destination = closed_root / f"submission{suffix}"
        digest = _copy_immutable(selected.sealed_submission, destination)
        _guard_arm_call(
            arms_root=arms_root,
            current_arm=context.arm,
            callback=validator,
            args=(context, destination),
        )
    else:
        destination = closed_root / "failure.json"
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": context.task_id,
            "arm": context.arm,
            "agent_seed": context.agent_seed,
            "observation_id": observation.observation_id,
            "status": observation.status,
            "failure_class": observation.failure_class,
        }
        encoded = canonical_json(payload).encode("utf-8") + b"\n"
        _write_once(destination, encoded, mode=0o400)
        os.chmod(destination, 0o400)
        digest = hashlib.sha256(encoded).hexdigest()
    return destination, digest


def _persist_closure(
    *,
    spec: TrackABlockSpec,
    context: ArmContext,
    arms_root: Path,
    sealed_results: Sequence[_SealedExecution],
    selected: _SealedExecution,
    decision_ledger_root: str,
    validator: SubmissionValidator,
    observations_ledger: AppendOnlyJSONL,
    closed_ledger: AppendOnlyJSONL,
    clock: Callable[[], str],
) -> ClosedRun:
    observations = [_to_observation(item, context=context) for item in sealed_results]
    selected_matches = [
        observation
        for observation, sealed in zip(observations, sealed_results)
        if sealed is selected
    ]
    if len(selected_matches) != 1:
        raise TrackAError("selected cell does not appear exactly once")
    selected_observation = selected_matches[0]
    final_path, submission_sha = _final_artifact(
        context=context,
        arms_root=arms_root,
        selected=selected,
        observation=selected_observation,
        validator=validator,
    )
    closed = ClosedRun.create(
        task_id=context.task_id,
        arm=context.arm,
        agent_seed=context.agent_seed,
        selected_observation_id=selected_observation.observation_id,
        decision_ledger_root=_require_sha256(
            decision_ledger_root, "decision_ledger_root"
        ),
        submission_sha256=submission_sha,
        environment_sha256=spec.environment_sha256,
        dependencies_sha256=spec.dependencies_sha256,
        closed_at=clock(),
    )
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "track_a_version": TRACK_A_VERSION,
        "arm": context.arm,
        "artifact_relative": final_path.relative_to(context.output_dir).as_posix(),
        "artifact_sha256": submission_sha,
        "observations": [observation.to_dict() for observation in observations],
        "closed_run": closed.to_dict(),
    }
    _reject_private(receipt, "closure_receipt")
    _write_once(
        context.output_dir / "closure.json",
        canonical_json(receipt).encode("utf-8") + b"\n",
    )
    for observation in observations:
        _append_if_missing(observations_ledger, observation)
    _append_if_missing(closed_ledger, closed)
    return closed


def _recover_closure(
    *,
    arm_dir: Path,
    observations_ledger: AppendOnlyJSONL,
    closed_ledger: AppendOnlyJSONL,
) -> ClosedRun | None:
    path = arm_dir / "closure.json"
    if not path.exists():
        return None
    if path.is_symlink():
        raise ResumeDriftError("closure receipt may not be a symlink")
    raw = path.read_bytes()
    try:
        receipt = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResumeDriftError("closure receipt is invalid JSON") from exc
    if raw != canonical_json(receipt).encode("utf-8") + b"\n":
        raise ResumeDriftError("closure receipt is not canonical")
    if receipt.get("schema_version") != SCHEMA_VERSION:
        raise ResumeDriftError("closure receipt schema is unsupported")
    observations = [CellObservation.from_dict(value) for value in receipt["observations"]]
    closed = ClosedRun.from_dict(receipt["closed_run"])
    if receipt.get("arm") != closed.arm or arm_dir.name != closed.arm:
        raise ResumeDriftError("closure receipt arm is inconsistent")
    if closed.selected_observation_id not in {
        observation.observation_id for observation in observations
    }:
        raise ResumeDriftError("closure selects an absent observation")
    relative = Path(str(receipt["artifact_relative"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise ResumeDriftError("closure artifact path escapes its arm")
    artifact = _safe_file_within(arm_dir / relative, arm_dir, "closed artifact")
    digest = sha256_file(artifact)
    if digest != receipt.get("artifact_sha256") or digest != closed.submission_sha256:
        raise ResumeDriftError("closed submission/failure hash is invalid")
    for observation in observations:
        _append_if_missing(observations_ledger, observation)
    _append_if_missing(closed_ledger, closed)
    return closed


def _validate_existing_state(
    *,
    spec: TrackABlockSpec,
    arms_root: Path,
    observations_ledger: AppendOnlyJSONL,
    closed_ledger: AppendOnlyJSONL,
) -> dict[str, ClosedRun]:
    for arm in ARMS:
        _recover_closure(
            arm_dir=arms_root / arm,
            observations_ledger=observations_ledger,
            closed_ledger=closed_ledger,
        )
    observations = observations_ledger.read()
    closed_runs = closed_ledger.read()
    result: dict[str, ClosedRun] = {}
    for closed in closed_runs:
        if closed.task_id != spec.task_spec.task_id or closed.agent_seed != spec.agent_seed:
            raise ResumeDriftError("closed-run ledger contains another block")
        if closed.arm in result:
            raise ResumeDriftError("closed-run ledger contains duplicate arms")
        result[closed.arm] = closed
    observation_ids = {observation.observation_id for observation in observations}
    for closed in closed_runs:
        if closed.selected_observation_id not in observation_ids:
            raise ResumeDriftError("closed run selects an absent observation")
    dangling = {
        observation.arm for observation in observations if observation.arm not in result
    }
    if dangling:
        raise ResumeDriftError("observation ledger contains an unclosed arm")
    return result


def run_track_a_block(
    spec: TrackABlockSpec,
    executors: TrackAExecutors,
    *,
    clock: Callable[[], str] = _utc_now,
) -> TrackABlockResult:
    """Execute or resume all five causal arms for one task/agent-seed block."""

    spec.validate()
    _verify_public_boundary(spec)
    if not isinstance(executors, TrackAExecutors):
        raise TrackAError("executors must be TrackAExecutors")
    block_root = (
        Path(os.path.abspath(os.fspath(spec.output_root)))
        / spec.task_spec.task_id
        / f"agent-seed-{spec.agent_seed}"
    )
    arms_root = block_root / "arms"
    block_root.mkdir(parents=True, exist_ok=True)
    with _exclusive_lock(block_root / ".block.lock"):
        invocation = _invocation_payload(spec)
        _write_once(
            block_root / "invocation.json",
            canonical_json(invocation).encode("utf-8") + b"\n",
        )
        order = randomized_arm_order(
            spec.task_spec.task_id, spec.agent_seed, spec.randomization_seed
        )
        order_payload = {
            "schema_version": SCHEMA_VERSION,
            "randomization_scope": "within_task_agent_seed_block",
            "score_blind": True,
            "order": list(order),
            "order_sha256": stable_hash(list(order)),
        }
        _write_once(
            block_root / "execution_order.json",
            canonical_json(order_payload).encode("utf-8") + b"\n",
        )
        observations_ledger = AppendOnlyJSONL(
            block_root / "observations.jsonl", "cell_observation"
        )
        closed_ledger = AppendOnlyJSONL(
            block_root / "closed_runs.jsonl", "closed_run"
        )
        existing = _validate_existing_state(
            spec=spec,
            arms_root=arms_root,
            observations_ledger=observations_ledger,
            closed_ledger=closed_ledger,
        )
        resumed = tuple(arm for arm in order if arm in existing)

        runner_by_arm: dict[str, ArmRunner] = {
            "B0": executors.b0,
            "M": executors.model,
            "D": executors.data,
            "SEQ": executors.sequential,
        }
        for arm in order:
            if arm in existing:
                continue
            context = _make_context(spec, arm=arm, arm_dir=arms_root / arm)
            if arm == "JOINT":
                sealed, selected, decision_root = _run_joint_arm(
                    spec=spec,
                    context=context,
                    arms_root=arms_root,
                    executors=executors,
                )
            else:
                sealed, selected, decision_root = _run_generic_arm(
                    context=context,
                    arms_root=arms_root,
                    runner=runner_by_arm[arm],
                    validator=executors.validate_submission,
                )
            existing[arm] = _persist_closure(
                spec=spec,
                context=context,
                arms_root=arms_root,
                sealed_results=sealed,
                selected=selected,
                decision_ledger_root=decision_root,
                validator=executors.validate_submission,
                observations_ledger=observations_ledger,
                closed_ledger=closed_ledger,
                clock=clock,
            )

        if set(existing) != set(ARMS):
            raise TrackAError("Track-A block did not close all five arms")
        closed_runs = tuple(existing[arm] for arm in order)
        observations = tuple(observations_ledger.read())
        return TrackABlockResult(
            task_id=spec.task_spec.task_id,
            agent_seed=spec.agent_seed,
            block_root=block_root,
            execution_order=order,
            closed_runs=closed_runs,
            observations=observations,
            resumed_arms=resumed,
        )


__all__ = [
    "ARMS",
    "ARM_DEFINITIONS",
    "ARM_ORDER_SALT",
    "ArmContext",
    "ArmIsolationError",
    "ArmMemory",
    "JointPlan",
    "PrivateDataViolation",
    "PublicExecutionResult",
    "ResumeDriftError",
    "TrackABlockResult",
    "TrackABlockSpec",
    "TrackAError",
    "TrackAExecutors",
    "randomized_arm_order",
    "run_track_a_block",
]
