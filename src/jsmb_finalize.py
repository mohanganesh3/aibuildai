#!/usr/bin/env python3
"""Private-host closure, grading, analysis, and evidence finalization for JSMB-8.

This is the only executable seam that is allowed to turn closed public runs
into private scores.  It deliberately validates the complete 120-attempt Track-A
frame and the sealed 480-cell Track-B frame *before* the first one-shot grade.
Raw MLE-Bench receipts remain under a private work directory; only typed
``GradeRecord`` objects and aggregate analysis artifacts enter the publishable
evidence package.

The command never invents a score for a failed submission and never imputes a
missing analysis observation. Failed/censored attempts remain in the exact
denominator while paired inference uses only explicitly available pairs.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from benchmarks.jsmb_v1.jsmb import (
    AlgorithmManifest,
    AppendOnlyJSONL,
    CellObservation,
    ClosedRun,
    DataStateManifest,
    GradeRecord,
    JSMBError,
    canonical_json,
    sha256_file,
    stable_hash,
    verify_execution_snapshots,
    verify_package,
)
from benchmarks.jsmb_v1.jsmb.integrity import (
    EXPECTED_AGENT_SEEDS,
    EXPECTED_ARMS,
    EXPECTED_TASKS,
    verify_source_decision,
)
from src.jsmb_evidence_export import (
    PRIVATE_GRADER_ROLE,
    ClaimDecision,
    EvidenceExportResult,
    _load_track_a,
    _load_track_b,
    _validate_manifests,
    export_complete_evidence,
)
from src.jsmb_mlebench import grade_closed_submission, validate_reference
from src.jsmb_gates import (
    GATE_ORDER,
    GateEvaluationError,
    evaluate_preregistered_gates,
    load_warm_start_summaries,
    resolve_claim_decisions,
)
from src.jsmb_statistics import (
    AnalysisRecord,
    FrozenReferenceFrame,
    RunObservation,
    TaskReference,
    analyze_jsmb,
    normalized_gain,
)


FINALIZER_VERSION = "jsmb-private-finalizer-v1"
EXPECTED_TRACK_A_RUNS = 8 * 5 * 3
EXPECTED_TRACK_B_CELLS = 480
REGRET_DERIVATION = "predeclared_regret_adjusted_compute_v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GRADE_REPORT_FIELDS = frozenset(
    {
        "competition_id",
        "score",
        "gold_threshold",
        "silver_threshold",
        "bronze_threshold",
        "median_threshold",
        "any_medal",
        "gold_medal",
        "silver_medal",
        "bronze_medal",
        "above_median",
        "submission_exists",
        "valid_submission",
        "is_lower_better",
        "created_at",
        "submission_path",
    }
)


class FinalizationError(RuntimeError):
    """The private finalization contract was incomplete or inconsistent."""


@dataclasses.dataclass(frozen=True)
class FinalizationConfig:
    package_root: Path
    track_a_root: Path
    track_b_cells: Path
    reference_dir: Path
    private_data_dir: Path
    private_work_dir: Path
    algorithm_manifests: Path
    data_state_manifests: Path
    reference_frame: Path
    regret_compute: Path
    claim_decisions: Path
    host_role: str
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 20_260_713


@dataclasses.dataclass(frozen=True)
class ValidationReport:
    track_a_closed_runs: int
    track_b_terminal_cells: int
    complete_submissions: int
    failed_or_censored_runs: int
    existing_raw_grade_receipts: int
    existing_grade_records: int
    algorithm_manifests: int
    data_state_manifests: int
    reference_frame_sha256: str
    track_b_cells_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "dry_validation_passed",
            "finalizer_version": FINALIZER_VERSION,
            **dataclasses.asdict(self),
            "private_scores_read": bool(
                self.existing_raw_grade_receipts or self.existing_grade_records
            ),
            "grading_performed": False,
        }


@dataclasses.dataclass(frozen=True)
class FinalizationResult:
    track_a_closed_runs: int
    track_b_terminal_cells: int
    grade_records: int
    raw_grade_receipts: int
    analysis_sha256: str
    grade_ledger_root: str
    evidence_root: str
    export_receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "finalized",
            "finalizer_version": FINALIZER_VERSION,
            **dataclasses.asdict(self),
        }


@dataclasses.dataclass(frozen=True)
class _RunArtifact:
    block_root: Path
    closure_path: Path
    artifact_path: Path
    closed_run: ClosedRun
    selected: CellObservation


@dataclasses.dataclass(frozen=True)
class _ValidatedInputs:
    config: FinalizationConfig
    preregistration: Mapping[str, Any]
    task_config: Mapping[str, Mapping[str, Any]]
    block_roots: tuple[Path, ...]
    run_rows: tuple[Mapping[str, Any], ...]
    cost_rows: tuple[Mapping[str, Any], ...]
    closed_runs: tuple[ClosedRun, ...]
    observations: tuple[CellObservation, ...]
    cells: tuple[Mapping[str, Any], ...]
    run_artifacts: Mapping[str, _RunArtifact]
    algorithms: tuple[AlgorithmManifest, ...]
    data_states: tuple[DataStateManifest, ...]
    reference_frame: FrozenReferenceFrame
    regret_rows: Mapping[tuple[str, str, int], Mapping[str, Any]]
    claim_decisions: tuple[ClaimDecision, ...]
    grader_commit: str
    track_b_cells_sha256: str
    existing_raw_receipts: int
    existing_grade_records: int


def _finite(value: Any, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FinalizationError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        raise FinalizationError(
            f"{label} must be finite" + (" and nonnegative" if nonnegative else "")
        )
    return result


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise FinalizationError(f"{label} must be a lowercase SHA-256")
    return value


def _read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise FinalizationError(f"{label} is missing or not a regular file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FinalizationError(f"{label} is invalid JSON") from exc


def _read_canonical_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise FinalizationError(f"{label} is missing or not a regular file: {path}")
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise FinalizationError(f"{label} ends with a partial line")
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(raw.splitlines(), 1):
        if not line:
            raise FinalizationError(f"{label} contains a blank line")
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FinalizationError(f"{label} line {index} is invalid JSON") from exc
        if not isinstance(row, dict) or canonical_json(row).encode("utf-8") != line:
            raise FinalizationError(f"{label} line {index} is not canonical JSON")
        rows.append(row)
    return rows


def _write_once(path: Path, payload: bytes, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            raise FinalizationError(f"write-once finalization artifact drifted: {path}")
        return
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != payload:
                raise FinalizationError(f"write-once finalization artifact raced: {path}")
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _exclusive_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _is_within(path: Path, root: Path) -> bool:
    resolved = path.resolve()
    base = root.resolve()
    return resolved == base or base in resolved.parents


def _require_private_role(host_role: str) -> None:
    if host_role != PRIVATE_GRADER_ROLE:
        raise FinalizationError(
            "JSMB finalization is permitted only with host_role=private_grader"
        )


def _validate_private_host(config: FinalizationConfig, tasks: Sequence[str]) -> None:
    _require_private_role(config.host_role)
    data_root = config.private_data_dir.resolve()
    if config.private_data_dir.is_symlink() or not data_root.is_dir():
        raise FinalizationError("private data root is missing or is a symlink")
    for task_id in tasks:
        prepared = data_root / task_id / "prepared"
        public = prepared / "public"
        private = prepared / "private"
        if not public.is_dir() or not private.is_dir():
            raise FinalizationError(
                f"private grader host lacks prepared/public and prepared/private for {task_id}"
            )
        if public.is_symlink() or private.is_symlink():
            raise FinalizationError("prepared public/private roots may not be symlinks")
    work = config.private_work_dir.resolve()
    if not _is_within(work, data_root):
        raise FinalizationError("private work directory must stay beneath the private data root")
    if _is_within(work, config.package_root.resolve()):
        raise FinalizationError("raw grading work may not enter the publishable package")
    if config.private_work_dir.exists() and (
        config.private_work_dir.is_symlink() or not config.private_work_dir.is_dir()
    ):
        raise FinalizationError("private work path changed type")


def discover_track_a_blocks(track_a_root: Path) -> tuple[Path, ...]:
    root = track_a_root.resolve()
    if track_a_root.is_symlink() or not root.is_dir():
        raise FinalizationError("Track-A root is missing or is a symlink")
    blocks = tuple(
        sorted(
            (path.parent for path in root.glob("*/agent-seed-*/invocation.json")),
            key=lambda path: path.as_posix(),
        )
    )
    if len(blocks) != len(EXPECTED_TASKS) * len(EXPECTED_AGENT_SEEDS):
        raise FinalizationError(
            f"Track-A requires exactly 24 task/seed blocks, found {len(blocks)}"
        )
    if len(set(blocks)) != len(blocks):
        raise FinalizationError("Track-A block discovery produced duplicates")
    return blocks


def _record_values(path: Path, record_type: str, record_class: Any, filename: str) -> list[Any]:
    if path.is_symlink():
        raise FinalizationError(f"{record_type} input may not be a symlink")
    if path.is_dir():
        files = sorted(path.rglob(filename), key=lambda item: item.as_posix())
        if not files:
            raise FinalizationError(f"no {filename} files found beneath {path}")
        values = [_read_json(item, filename) for item in files]
    elif path.suffix.casefold() == ".jsonl":
        rows = _read_canonical_jsonl(path, f"{record_type} input")
        if rows and "record_type" in rows[0]:
            values = AppendOnlyJSONL(path, record_type).read()
            identifiers = [item.record_id for item in values]
            if len(set(identifiers)) != len(identifiers):
                raise FinalizationError(f"duplicate {record_type} record IDs")
            return values
        values = rows
    else:
        loaded = _read_json(path, f"{record_type} input")
        values = loaded if isinstance(loaded, list) else [loaded]
    records = []
    for value in values:
        try:
            record = value if isinstance(value, record_class) else record_class.from_dict(value)
            record.validate()
        except Exception as exc:
            raise FinalizationError(f"invalid {record_type} input") from exc
        records.append(record)
    identifiers = [item.record_id for item in records]
    if len(set(identifiers)) != len(identifiers):
        raise FinalizationError(f"duplicate {record_type} record IDs")
    return records


def _load_reference_frame(path: Path, expected_protocol_sha256: str) -> FrozenReferenceFrame:
    loaded = _read_json(path, "frozen reference frame")
    required = {
        "schema_version",
        "frozen_at",
        "protocol_sha256",
        "references",
        "frame_sha256",
    }
    if not isinstance(loaded, dict) or set(loaded) != required or loaded["schema_version"] != 1:
        raise FinalizationError("frozen reference frame fields changed")
    if loaded["protocol_sha256"] != expected_protocol_sha256:
        raise FinalizationError("reference frame is not bound to the frozen preregistration file")
    raw_references = loaded["references"]
    if not isinstance(raw_references, list):
        raise FinalizationError("reference frame references must be a list")
    references: list[TaskReference] = []
    for value in raw_references:
        if not isinstance(value, dict) or set(value) != {
            "task_id",
            "metric_name",
            "metric_direction",
            "median_score",
            "gold_score",
        }:
            raise FinalizationError("task reference fields changed")
        references.append(TaskReference.create(**value))
    frame = FrozenReferenceFrame.create(
        frozen_at=str(loaded["frozen_at"]),
        protocol_sha256=str(loaded["protocol_sha256"]),
        references=references,
    )
    if frame.frame_sha256 != loaded["frame_sha256"]:
        raise FinalizationError("reference frame hash changed")
    return frame


def _load_claim_decisions(path: Path, preregistration: Mapping[str, Any]) -> tuple[ClaimDecision, ...]:
    loaded = _read_json(path, "claim decisions")
    if isinstance(loaded, dict) and set(loaded) == {"claims"}:
        loaded = loaded["claims"]
    if not isinstance(loaded, list):
        raise FinalizationError("claim decisions must be a JSON list")
    required_fields = {field.name for field in dataclasses.fields(ClaimDecision)}
    decisions: list[ClaimDecision] = []
    by_gate: dict[str, ClaimDecision] = {}
    for raw in loaded:
        if not isinstance(raw, dict) or set(raw) != required_fields:
            raise FinalizationError("claim decision fields changed")
        if (
            not isinstance(raw["values"], dict)
            or not isinstance(raw["artifact_paths"], list)
            or not isinstance(raw["destinations"], list)
        ):
            raise FinalizationError("claim decision collections have invalid types")
        try:
            decision = ClaimDecision(
                gate=str(raw["gate"]),
                statement=str(raw["statement"]),
                claim_kind=str(raw["claim_kind"]),
                status=str(raw["status"]),
                values=dict(raw["values"]),
                artifact_paths=tuple(raw["artifact_paths"]),
                destinations=tuple(raw["destinations"]),
                created_at=str(raw["created_at"]),
            )
            decision.validate()
        except Exception as exc:
            raise FinalizationError("invalid claim decision") from exc
        if decision.gate in by_gate:
            raise FinalizationError(f"duplicate claim gate: {decision.gate}")
        for relative in decision.artifact_paths:
            candidate = Path(relative)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise FinalizationError(f"unsafe claim artifact path for {decision.gate}")
        by_gate[decision.gate] = decision
        decisions.append(decision)
    expected = set(preregistration.get("claim_gates", {}))
    if set(by_gate) != expected:
        raise FinalizationError(
            "claim decisions do not exactly resolve the preregistered gates"
        )
    return tuple(decisions)


def regret_input_commitment(
    run_row: Mapping[str, Any],
    cost_row: Mapping[str, Any],
    track_b_cells_sha256: str,
) -> str:
    """Bind one predeclared regret-cost value to measured immutable inputs."""

    return stable_hash(
        {
            "role": "jsmb_regret_adjusted_compute_input",
            "run": dict(run_row),
            "measured_cost": dict(cost_row),
            "track_b_cells_sha256": _sha(track_b_cells_sha256, "track_b_cells_sha256"),
        }
    )


def _load_regret_rows(
    path: Path,
    run_rows: Sequence[Mapping[str, Any]],
    cost_rows: Sequence[Mapping[str, Any]],
    track_b_cells_sha256: str,
) -> dict[tuple[str, str, int], Mapping[str, Any]]:
    rows = _read_canonical_jsonl(path, "regret-adjusted compute input")
    expected_fields = {
        "task_id",
        "arm",
        "agent_seed",
        "run_id",
        "regret_adjusted_compute",
        "derivation",
        "input_commitment_sha256",
    }
    run_by_key = {
        (str(row["task_id"]), str(row["arm"]), int(row["agent_seed"])): row
        for row in run_rows
    }
    cost_by_key = {
        (str(row["task_id"]), str(row["arm"]), int(row["agent_seed"])): row
        for row in cost_rows
    }
    indexed: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for row in rows:
        if set(row) != expected_fields:
            raise FinalizationError("regret-adjusted compute fields changed")
        seed = row["agent_seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise FinalizationError("regret-adjusted compute seed must be an integer")
        key = (str(row["task_id"]), str(row["arm"]), seed)
        if key in indexed:
            raise FinalizationError(f"duplicate regret-adjusted compute row: {key}")
        if key not in run_by_key or key not in cost_by_key:
            raise FinalizationError(f"regret-adjusted compute is outside Track A: {key}")
        if row["run_id"] != run_by_key[key]["run_id"]:
            raise FinalizationError(f"regret-adjusted compute run ID differs: {key}")
        if row["derivation"] != REGRET_DERIVATION:
            raise FinalizationError("regret-adjusted compute derivation is not frozen")
        _finite(row["regret_adjusted_compute"], "regret_adjusted_compute", nonnegative=True)
        expected_commitment = regret_input_commitment(
            run_by_key[key], cost_by_key[key], track_b_cells_sha256
        )
        if row["input_commitment_sha256"] != expected_commitment:
            raise FinalizationError(f"regret-adjusted compute input binding changed: {key}")
        indexed[key] = row
    if set(indexed) != set(run_by_key) or len(indexed) != EXPECTED_TRACK_A_RUNS:
        raise FinalizationError("regret-adjusted compute must exactly cover all 120 runs")
    return indexed


def _build_run_artifacts(
    block_roots: Sequence[Path],
    closed_runs: Sequence[ClosedRun],
    observations: Sequence[CellObservation],
) -> dict[str, _RunArtifact]:
    blocks: dict[tuple[str, int], Path] = {}
    for root in block_roots:
        invocation = _read_json(root / "invocation.json", "Track-A invocation")
        key = (str(invocation.get("task_id")), invocation.get("agent_seed"))
        if key in blocks:
            raise FinalizationError(f"duplicate Track-A block identity: {key}")
        blocks[key] = root.resolve()
    selected_by_id = {item.observation_id: item for item in observations}
    if len(selected_by_id) != len(observations):
        raise FinalizationError("duplicate Track-A observation IDs")
    result: dict[str, _RunArtifact] = {}
    for closed in closed_runs:
        if closed.run_id in result:
            raise FinalizationError(f"duplicate closed run ID: {closed.run_id}")
        selected = selected_by_id.get(closed.selected_observation_id)
        if selected is None:
            raise FinalizationError(f"closed run selects a missing observation: {closed.run_id}")
        block = blocks.get((closed.task_id, closed.agent_seed))
        if block is None:
            raise FinalizationError(f"closed run has no Track-A block: {closed.run_id}")
        arm_root = block / "arms" / closed.arm
        closure = arm_root / "closure.json"
        receipt = _read_json(closure, "Track-A closure receipt")
        relative = receipt.get("artifact_relative") if isinstance(receipt, dict) else None
        if not isinstance(relative, str):
            raise FinalizationError("closure receipt lacks an artifact path")
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise FinalizationError("closure artifact escapes its arm")
        artifact = (arm_root / candidate).resolve()
        if arm_root.resolve() not in artifact.parents or artifact.is_symlink() or not artifact.is_file():
            raise FinalizationError("closed artifact is missing, escaping, or a symlink")
        if sha256_file(artifact) != closed.submission_sha256:
            raise FinalizationError("closed artifact hash differs from ClosedRun")
        result[closed.run_id] = _RunArtifact(
            block_root=block,
            closure_path=closure,
            artifact_path=artifact,
            closed_run=closed,
            selected=selected,
        )
    return result


def _raw_ledger_path(config: FinalizationConfig) -> Path:
    return config.private_work_dir / "raw_mlebench_grades.jsonl"


def _typed_ledger_path(config: FinalizationConfig) -> Path:
    return config.private_work_dir / "grade_records.jsonl"


def _grade_manifest_path(config: FinalizationConfig, run_id: str) -> Path:
    return config.private_work_dir / "closed_grade_manifests" / f"{run_id}.json"


def _grade_manifest_payload(artifact: _RunArtifact) -> bytes:
    payload = {
        "schema_version": 1,
        "role": "jsmb_private_grade_closure",
        "status": "closed",
        "run_id": artifact.closed_run.run_id,
        "task_id": artifact.closed_run.task_id,
        "arm": artifact.closed_run.arm,
        "agent_seed": artifact.closed_run.agent_seed,
        "submission_sha256": artifact.closed_run.submission_sha256,
        "source_closure_sha256": sha256_file(artifact.closure_path),
    }
    return canonical_json(payload).encode("utf-8") + b"\n"


def _validate_grade_report(report: Any, artifact: _RunArtifact) -> Mapping[str, Any]:
    if not isinstance(report, Mapping) or set(report) != _GRADE_REPORT_FIELDS:
        raise FinalizationError("official MLE-Bench grade report fields changed")
    if report["competition_id"] != artifact.closed_run.task_id:
        raise FinalizationError("official grade report task differs from the closed run")
    for name in (
        "gold_threshold",
        "silver_threshold",
        "bronze_threshold",
        "median_threshold",
    ):
        _finite(report[name], f"grade report {name}")
    for name in (
        "any_medal",
        "gold_medal",
        "silver_medal",
        "bronze_medal",
        "above_median",
        "submission_exists",
        "valid_submission",
        "is_lower_better",
    ):
        if not isinstance(report[name], bool):
            raise FinalizationError(f"grade report {name} must be boolean")
    if report["score"] is not None:
        _finite(report["score"], "grade report score")
    if bool(report["valid_submission"]) != (report["score"] is not None):
        raise FinalizationError("grade report validity and score disagree")
    if bool(report["any_medal"]) != any(
        bool(report[f"{name}_medal"]) for name in ("gold", "silver", "bronze")
    ):
        raise FinalizationError("grade report any-medal flag disagrees with medal flags")
    try:
        report_submission = Path(str(report["submission_path"])).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise FinalizationError("grade report submission path is invalid") from exc
    if report_submission != artifact.artifact_path.resolve():
        raise FinalizationError("grade report points to another submission")
    return report


def _read_raw_grade_ledger(
    path: Path,
    artifacts: Mapping[str, _RunArtifact],
) -> dict[str, Mapping[str, Any]]:
    if not path.exists():
        return {}
    rows = _read_canonical_jsonl(path, "raw MLE-Bench grade ledger")
    indexed: dict[str, Mapping[str, Any]] = {}
    previous = "0" * 64
    for row in rows:
        required = {
            "schema_version",
            "role",
            "task_id",
            "run_id",
            "closed_manifest_sha256",
            "submission_sha256",
            "graded_at_unix",
            "report",
            "feedback_returned_to_agent",
            "previous_sha256",
            "record_sha256",
        }
        if set(row) != required or row.get("schema_version") != 1 or row.get("role") != "one_shot_private_grade":
            raise FinalizationError("raw grade receipt fields changed")
        run_id = row.get("run_id")
        if not isinstance(run_id, str) or run_id in indexed:
            raise FinalizationError(f"duplicate or invalid raw grade run ID: {run_id}")
        artifact = artifacts.get(run_id)
        if artifact is None or artifact.selected.status != "complete":
            raise FinalizationError("raw grade receipt is orphaned or grades a failed run")
        manifest_path = _grade_manifest_path_from_parent(path.parent, run_id)
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise FinalizationError("raw grade receipt has no immutable closed manifest")
        if (
            row["task_id"] != artifact.closed_run.task_id
            or row["submission_sha256"] != artifact.closed_run.submission_sha256
            or row["closed_manifest_sha256"] != sha256_file(manifest_path)
            or row["previous_sha256"] != previous
            or row["feedback_returned_to_agent"] is not False
        ):
            raise FinalizationError("raw grade receipt disagrees with its closed run")
        graded = row["graded_at_unix"]
        if isinstance(graded, bool) or not isinstance(graded, int) or graded < 0:
            raise FinalizationError("raw grade timestamp is invalid")
        unsigned = {key: value for key, value in row.items() if key != "record_sha256"}
        expected_hash = hashlib.sha256(canonical_json(unsigned).encode("utf-8")).hexdigest()
        if row["record_sha256"] != expected_hash:
            raise FinalizationError("raw grade receipt hash chain changed")
        _validate_grade_report(row["report"], artifact)
        indexed[run_id] = row
        previous = expected_hash
    return indexed


def _grade_manifest_path_from_parent(work_dir: Path, run_id: str) -> Path:
    return work_dir / "closed_grade_manifests" / f"{run_id}.json"


def _read_typed_grade_ledger(
    path: Path,
    artifacts: Mapping[str, _RunArtifact],
) -> dict[str, GradeRecord]:
    records = AppendOnlyJSONL(path, "grade_record").read() if path.exists() else []
    indexed: dict[str, GradeRecord] = {}
    for record in records:
        if record.run_id in indexed:
            raise FinalizationError(f"duplicate typed grade for run {record.run_id}")
        artifact = artifacts.get(record.run_id)
        if artifact is None or record.task_id != artifact.closed_run.task_id:
            raise FinalizationError("typed grade ledger contains an orphaned run")
        indexed[record.run_id] = record
    return indexed


def _assert_exact_coverage(inputs: _ValidatedInputs) -> None:
    if len(inputs.run_rows) != EXPECTED_TRACK_A_RUNS:
        raise FinalizationError(
            f"finalization requires exactly 120 Track-A runs, found {len(inputs.run_rows)}"
        )
    if len(inputs.closed_runs) != EXPECTED_TRACK_A_RUNS or len(inputs.run_artifacts) != EXPECTED_TRACK_A_RUNS:
        raise FinalizationError("Track-A closure/artifact denominator is not exactly 120")
    if len(inputs.cells) != EXPECTED_TRACK_B_CELLS:
        raise FinalizationError(
            f"finalization requires exactly 480 Track-B cells, found {len(inputs.cells)}"
        )
    run_keys = {
        (str(row["task_id"]), str(row["arm"]), int(row["agent_seed"]))
        for row in inputs.run_rows
    }
    expected_keys = {
        (task, arm, seed)
        for task in EXPECTED_TASKS
        for arm in EXPECTED_ARMS
        for seed in EXPECTED_AGENT_SEEDS
    }
    if run_keys != expected_keys:
        raise FinalizationError("Track-A finalization frame differs from 8 x 5 x 3")
    if set(inputs.regret_rows) != expected_keys:
        raise FinalizationError("analysis cost frame differs from the 120 closed runs")


def _validate_execution_snapshot_bindings(
    package_root: Path,
    closed_runs: Sequence[ClosedRun],
    preregistration: Mapping[str, Any],
) -> dict[str, str]:
    """Fail before one-shot grading if campaign runtime commitments drifted."""

    try:
        hashes = verify_execution_snapshots(
            package_root / "provenance/environment.json",
            package_root / "provenance/dependencies.json",
            preregistration,
        )
    except JSMBError as exc:
        raise FinalizationError(
            "canonical execution environment/dependency snapshots are required before grading"
        ) from exc
    if {item.environment_sha256 for item in closed_runs} != {
        hashes["environment_sha256"]
    }:
        raise FinalizationError(
            "closed runs do not bind the exported campaign environment snapshot"
        )
    if {item.dependencies_sha256 for item in closed_runs} != {
        hashes["dependencies_sha256"]
    }:
        raise FinalizationError(
            "closed runs do not bind the exported campaign dependencies snapshot"
        )
    return hashes


def _validate_and_load(config: FinalizationConfig) -> _ValidatedInputs:
    _require_private_role(config.host_role)
    if (
        isinstance(config.bootstrap_replicates, bool)
        or not isinstance(config.bootstrap_replicates, int)
        or config.bootstrap_replicates < 1
    ):
        raise FinalizationError("bootstrap_replicates must be a positive integer")
    if isinstance(config.bootstrap_seed, bool) or not isinstance(config.bootstrap_seed, int):
        raise FinalizationError("bootstrap_seed must be an integer")
    package = config.package_root.resolve()
    if config.package_root.is_symlink() or not package.is_dir():
        raise FinalizationError("JSMB package root is missing or is a symlink")
    tasks_path = package / "protocol" / "tasks.json"
    prereg_path = package / "protocol" / "preregistration.json"
    tasks_payload = _read_json(tasks_path, "task protocol")
    preregistration = _read_json(prereg_path, "preregistration")
    if not isinstance(tasks_payload, dict) or not isinstance(tasks_payload.get("tasks"), list):
        raise FinalizationError("task protocol has no task list")
    if not isinstance(preregistration, dict):
        raise FinalizationError("preregistration must be a mapping")
    if tuple(preregistration.get("claim_gates", {})) != GATE_ORDER:
        raise FinalizationError("preregistered claim gates differ from the locked eight-gate frame")
    task_rows = tasks_payload["tasks"]
    task_config = {str(row.get("task_id")): row for row in task_rows if isinstance(row, dict)}
    if tuple(task_config) != EXPECTED_TASKS or len(task_rows) != len(EXPECTED_TASKS):
        raise FinalizationError("task protocol differs from the frozen JSMB-8 frame")
    for task_id, row in task_config.items():
        _sha(row.get("rules_sha256"), f"{task_id}.rules_sha256")
        _sha(row.get("public_split_sha256"), f"{task_id}.public_split_sha256")
    _validate_private_host(config, EXPECTED_TASKS)
    reference_record = validate_reference(config.reference_dir)
    grader_commit = preregistration.get("official_pins", {}).get("mle_bench_commit")
    if reference_record.get("commit") != grader_commit:
        raise FinalizationError("private grader checkout differs from the preregistered commit")

    blocks = discover_track_a_blocks(config.track_a_root)
    run_rows, cost_rows, _failure_rows, closed_runs, observations = _load_track_a(blocks)
    _validate_execution_snapshot_bindings(package, closed_runs, preregistration)
    cells = _load_track_b(config.track_b_cells, preregistration)
    run_artifacts = _build_run_artifacts(blocks, closed_runs, observations)

    algorithms = _record_values(
        config.algorithm_manifests,
        "algorithm_manifest",
        AlgorithmManifest,
        "algorithm_manifest.json",
    )
    data_states = _record_values(
        config.data_state_manifests,
        "data_state_manifest",
        DataStateManifest,
        "data_state_manifest.json",
    )
    validated_algorithms, validated_data_states = _validate_manifests(
        run_rows, algorithms, data_states
    )

    protocol_sha = sha256_file(prereg_path)
    reference_frame = _load_reference_frame(config.reference_frame, protocol_sha)
    track_b_sha = sha256_file(config.track_b_cells)
    regret_rows = _load_regret_rows(
        config.regret_compute, run_rows, cost_rows, track_b_sha
    )
    claims = _load_claim_decisions(config.claim_decisions, preregistration)
    raw = _read_raw_grade_ledger(_raw_ledger_path(config), run_artifacts)
    typed = _read_typed_grade_ledger(_typed_ledger_path(config), run_artifacts)

    inputs = _ValidatedInputs(
        config=config,
        preregistration=preregistration,
        task_config=task_config,
        block_roots=blocks,
        run_rows=tuple(run_rows),
        cost_rows=tuple(cost_rows),
        closed_runs=tuple(closed_runs),
        observations=tuple(observations),
        cells=tuple(cells),
        run_artifacts=run_artifacts,
        algorithms=tuple(validated_algorithms),
        data_states=tuple(validated_data_states),
        reference_frame=reference_frame,
        regret_rows=regret_rows,
        claim_decisions=claims,
        grader_commit=str(grader_commit),
        track_b_cells_sha256=track_b_sha,
        existing_raw_receipts=len(raw),
        existing_grade_records=len(typed),
    )
    _assert_exact_coverage(inputs)
    return inputs


def validate_finalization(config: FinalizationConfig) -> ValidationReport:
    """Read-only preflight.  No grader is called and no file is created."""

    inputs = _validate_and_load(config)
    complete = sum(artifact.selected.status == "complete" for artifact in inputs.run_artifacts.values())
    return ValidationReport(
        track_a_closed_runs=len(inputs.closed_runs),
        track_b_terminal_cells=len(inputs.cells),
        complete_submissions=complete,
        failed_or_censored_runs=len(inputs.closed_runs) - complete,
        existing_raw_grade_receipts=inputs.existing_raw_receipts,
        existing_grade_records=inputs.existing_grade_records,
        algorithm_manifests=len(inputs.algorithms),
        data_state_manifests=len(inputs.data_states),
        reference_frame_sha256=inputs.reference_frame.frame_sha256,
        track_b_cells_sha256=inputs.track_b_cells_sha256,
    )


def _grade_complete_runs(
    inputs: _ValidatedInputs,
    grade_fn: Callable[..., Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    config = inputs.config
    raw_path = _raw_ledger_path(config)
    existing = _read_raw_grade_ledger(raw_path, inputs.run_artifacts)
    ordered = sorted(
        (
            artifact
            for artifact in inputs.run_artifacts.values()
            if artifact.selected.status == "complete"
        ),
        key=lambda item: (
            EXPECTED_TASKS.index(item.closed_run.task_id),
            EXPECTED_ARMS.index(item.closed_run.arm),
            item.closed_run.agent_seed,
        ),
    )
    for artifact in ordered:
        run_id = artifact.closed_run.run_id
        if run_id in existing:
            continue
        if artifact.artifact_path.suffix.casefold() != ".csv":
            raise FinalizationError(f"closed complete run is not a CSV submission: {run_id}")
        manifest = _grade_manifest_path(config, run_id)
        _write_once(manifest, _grade_manifest_payload(artifact))
        try:
            grade_fn(
                reference_dir=config.reference_dir.resolve(),
                data_dir=config.private_data_dir.resolve(),
                task_id=artifact.closed_run.task_id,
                run_id=run_id,
                closed_manifest=manifest.resolve(),
                submission=artifact.artifact_path.resolve(),
                ledger=raw_path.resolve(),
            )
        except Exception as exc:
            raise FinalizationError(f"one-shot private grade failed for {run_id}") from exc
        existing = _read_raw_grade_ledger(raw_path, inputs.run_artifacts)
        if run_id not in existing:
            raise FinalizationError("grader returned without appending its one-shot receipt")
    complete_ids = {item.closed_run.run_id for item in ordered}
    if set(existing) != complete_ids:
        raise FinalizationError("raw grade receipts do not exactly cover complete closed runs")
    return existing


def _medal(report: Mapping[str, Any]) -> str:
    flags = [
        name
        for name in ("gold", "silver", "bronze")
        if bool(report[f"{name}_medal"])
    ]
    if len(flags) > 1:
        raise FinalizationError("official grade report assigns multiple medal classes")
    return flags[0] if flags else "none"


def _graded_at(unix_seconds: int) -> str:
    return dt.datetime.fromtimestamp(unix_seconds, tz=dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _not_graded_receipt(inputs: _ValidatedInputs, artifact: _RunArtifact) -> str:
    payload = {
        "schema_version": 1,
        "role": "jsmb_not_graded_closed_run",
        "run_id": artifact.closed_run.run_id,
        "task_id": artifact.closed_run.task_id,
        "status": artifact.selected.status,
        "failure_class": artifact.selected.failure_class,
        "closed_run_sha256": stable_hash(artifact.closed_run.to_dict()),
        "closed_artifact_sha256": artifact.closed_run.submission_sha256,
    }
    path = (
        inputs.config.private_work_dir
        / "not_graded_receipts"
        / f"{artifact.closed_run.run_id}.json"
    )
    _write_once(path, canonical_json(payload).encode("utf-8") + b"\n")
    return sha256_file(path)


def _expected_grade_records(
    inputs: _ValidatedInputs,
    raw: Mapping[str, Mapping[str, Any]],
) -> list[GradeRecord]:
    references = inputs.reference_frame.by_task
    reports: dict[str, Mapping[str, Any]] = {}
    for run_id, receipt in raw.items():
        artifact = inputs.run_artifacts[run_id]
        report = _validate_grade_report(receipt["report"], artifact)
        reports[run_id] = report

    by_key = {
        (artifact.closed_run.task_id, artifact.closed_run.arm, artifact.closed_run.agent_seed): artifact
        for artifact in inputs.run_artifacts.values()
    }
    baselines: dict[tuple[str, int], float] = {}
    for task_id in EXPECTED_TASKS:
        for seed in EXPECTED_AGENT_SEEDS:
            baseline = by_key[(task_id, "B0", seed)]
            if baseline.selected.status != "complete":
                continue
            report = reports.get(baseline.closed_run.run_id)
            if report is None:
                raise FinalizationError("complete B0 run has no private grade receipt")
            if report["valid_submission"] is True and report["submission_exists"] is True:
                baselines[(task_id, seed)] = _finite(report["score"], "B0 private score")

    expected: list[GradeRecord] = []
    for task_id in EXPECTED_TASKS:
        task = inputs.task_config[task_id]
        reference = references[task_id]
        if (
            reference.metric_name != task["metric_name"]
            or reference.metric_direction != task["metric_direction"]
        ):
            raise FinalizationError("reference metric differs from the task protocol")
        for arm in EXPECTED_ARMS:
            for seed in EXPECTED_AGENT_SEEDS:
                artifact = by_key[(task_id, arm, seed)]
                closed = artifact.closed_run
                selected = artifact.selected
                if selected.status != "complete":
                    receipt_sha = _not_graded_receipt(inputs, artifact)
                    expected.append(
                        GradeRecord.create(
                            run_id=closed.run_id,
                            task_id=task_id,
                            grader_commit=inputs.grader_commit,
                            grader_receipt_sha256=receipt_sha,
                            graded_at=closed.closed_at,
                            metric_name=str(task["metric_name"]),
                            metric_direction=str(task["metric_direction"]),
                            private_score=None,
                            normalized_gain=None,
                            medal="not_graded",
                            valid_submission=False,
                            failure_class=selected.failure_class,
                        )
                    )
                    continue
                report = reports.get(closed.run_id)
                if report is None:
                    raise FinalizationError(f"complete run has no private grade: {closed.run_id}")
                expected_lower = task["metric_direction"] == "minimize"
                if report["is_lower_better"] is not expected_lower:
                    raise FinalizationError("official metric direction differs from the task protocol")
                if not math.isclose(
                    float(report["gold_threshold"]), reference.gold_score, rel_tol=0.0, abs_tol=1e-12
                ) or not math.isclose(
                    float(report["median_threshold"]), reference.median_score, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise FinalizationError("official thresholds differ from the frozen reference frame")
                if report["valid_submission"] is not True or report["submission_exists"] is not True:
                    expected.append(
                        GradeRecord.create(
                            run_id=closed.run_id,
                            task_id=task_id,
                            grader_commit=inputs.grader_commit,
                            grader_receipt_sha256=str(raw[closed.run_id]["record_sha256"]),
                            graded_at=_graded_at(int(raw[closed.run_id]["graded_at_unix"])),
                            metric_name=str(task["metric_name"]),
                            metric_direction=str(task["metric_direction"]),
                            private_score=None,
                            normalized_gain=None,
                            medal="not_graded",
                            valid_submission=False,
                            failure_class="official_grader_invalid_submission",
                        )
                    )
                    continue
                baseline_score = baselines.get((task_id, seed))
                score = _finite(report["score"], "private score")
                expected.append(
                    GradeRecord.create(
                        run_id=closed.run_id,
                        task_id=task_id,
                        grader_commit=inputs.grader_commit,
                        grader_receipt_sha256=str(raw[closed.run_id]["record_sha256"]),
                        graded_at=_graded_at(int(raw[closed.run_id]["graded_at_unix"])),
                        metric_name=str(task["metric_name"]),
                        metric_direction=str(task["metric_direction"]),
                        private_score=score,
                        normalized_gain=(
                            None
                            if baseline_score is None
                            else normalized_gain(
                                system_score=score,
                                baseline_score=baseline_score,
                                reference=reference,
                            )
                        ),
                        medal=_medal(report),
                        valid_submission=True,
                    )
                )
    if len(expected) != EXPECTED_TRACK_A_RUNS:
        raise FinalizationError("typed private grades do not cover all 120 closed runs")
    return expected


def _persist_grade_records(
    inputs: _ValidatedInputs, expected: Sequence[GradeRecord]
) -> tuple[list[GradeRecord], str]:
    ledger = AppendOnlyJSONL(_typed_ledger_path(inputs.config), "grade_record")
    existing = _read_typed_grade_ledger(ledger.path, inputs.run_artifacts)
    expected_by_run = {record.run_id: record for record in expected}
    if len(expected_by_run) != len(expected):
        raise FinalizationError("duplicate run IDs in expected typed grades")
    for run_id, record in existing.items():
        wanted = expected_by_run.get(run_id)
        if wanted is None or wanted.to_dict() != record.to_dict():
            raise FinalizationError(f"typed GradeRecord drifted for run {run_id}")
    ordered = sorted(
        expected,
        key=lambda record: (
            EXPECTED_TASKS.index(record.task_id),
            EXPECTED_ARMS.index(inputs.run_artifacts[record.run_id].closed_run.arm),
            inputs.run_artifacts[record.run_id].closed_run.agent_seed,
        ),
    )
    for record in ordered:
        if record.run_id not in existing:
            ledger.append(record)
    complete = _read_typed_grade_ledger(ledger.path, inputs.run_artifacts)
    if set(complete) != set(expected_by_run) or len(complete) != EXPECTED_TRACK_A_RUNS:
        raise FinalizationError("typed GradeRecord ledger is not the exact 120-run frame")
    return [complete[record.run_id] for record in ordered], ledger.root_hash


def _analysis_observations(
    inputs: _ValidatedInputs, grades: Sequence[GradeRecord]
) -> list[RunObservation]:
    grade_by_run = {grade.run_id: grade for grade in grades}
    closed_by_run = {closed.run_id: closed for closed in inputs.closed_runs}
    observations: list[RunObservation] = []
    for row in inputs.run_rows:
        run_id = str(row["run_id"])
        grade = grade_by_run.get(run_id)
        closed = closed_by_run.get(run_id)
        if grade is None or closed is None:
            raise FinalizationError("analysis join is missing a closed run or grade")
        valid = grade.valid_submission and grade.private_score is not None
        public = (
            _finite(row.get("public_metric_value"), "public metric")
            if valid
            else None
        )
        key = (str(row["task_id"]), str(row["arm"]), int(row["agent_seed"]))
        regret = inputs.regret_rows[key]
        source_sha = stable_hash(
            {
                "role": "jsmb_locked_analysis_source",
                "run": dict(row),
                "closed_run": closed.to_dict(),
                "grade": grade.to_dict(),
                "regret_adjusted_compute": dict(regret),
                "track_b_cells_sha256": inputs.track_b_cells_sha256,
            }
        )
        observations.append(
            RunObservation.create(
                task_id=key[0],
                seed=key[2],
                arm=key[1],
                public_score=public,
                private_score=(float(grade.private_score) if valid else None),
                regret_adjusted_compute=float(regret["regret_adjusted_compute"]),
                closed_at=closed.closed_at,
                source_artifact_sha256=source_sha,
                status=("complete" if valid else str(row["status"]) if row["status"] != "complete" else "failed"),
                failure_class=(None if valid else grade.failure_class or "invalid_submission"),
            )
        )
    if len(observations) != EXPECTED_TRACK_A_RUNS:
        raise FinalizationError("analysis input frame is not exactly 120 observations")
    return observations


def _persist_analysis(
    inputs: _ValidatedInputs,
    observations: Sequence[RunObservation],
    analysis: AnalysisRecord,
) -> None:
    rows = sorted(observations, key=lambda item: item.key)
    inputs_payload = b"".join(
        canonical_json(item.to_dict()).encode("utf-8") + b"\n" for item in rows
    )
    _write_once(inputs.config.package_root / "results" / "analysis_inputs.jsonl", inputs_payload)
    _write_once(
        inputs.config.package_root / "results" / "analysis.json",
        canonical_json(analysis.to_dict()).encode("utf-8") + b"\n",
    )


def _reproducibility_checks(inputs: _ValidatedInputs) -> dict[str, bool]:
    """Check preregistered presentation artifacts before the final package seal."""

    required = inputs.preregistration.get("reproducibility_artifacts")
    roles = ("report", "brief", "slides", "demo")
    checks = {role: False for role in roles}
    if isinstance(required, Mapping) and set(required) == set(roles):
        package = inputs.config.package_root.resolve()
        for role in roles:
            relative = Path(str(required[role]))
            if relative.is_absolute() or ".." in relative.parts:
                raise FinalizationError("unsafe preregistered reproducibility artifact path")
            candidate = package / relative
            resolved = candidate.resolve()
            checks[role] = (
                candidate.is_file()
                and not candidate.is_symlink()
                and candidate.stat().st_size > 0
                and package in resolved.parents
            )
    return {
        "evidence_package": True,
        "offline_verifier": (
            inputs.config.package_root / "scripts" / "verify.py"
        ).is_file(),
        **checks,
        # This predicted condition is accepted only if the post-export strict
        # verifier below confirms the single final evidence root.
        "single_evidence_root": True,
    }


def _source_decisions_verified(package_root: Path) -> bool:
    path = package_root / "provenance" / "source_decisions.jsonl"
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            return False
        for line in lines:
            value = json.loads(line)
            if not isinstance(value, Mapping) or canonical_json(value) != line:
                return False
            verify_source_decision(value)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, JSMBError):
        return False
    return True


def run_finalization(
    config: FinalizationConfig,
    *,
    grade_fn: Callable[..., Mapping[str, Any]] = grade_closed_submission,
    analyze_fn: Callable[..., AnalysisRecord] = analyze_jsmb,
    export_fn: Callable[..., EvidenceExportResult] = export_complete_evidence,
) -> FinalizationResult:
    """Grade, analyze, and export after both frozen denominators validate."""

    _require_private_role(config.host_role)
    inputs = _validate_and_load(config)
    _assert_exact_coverage(inputs)
    config.private_work_dir.mkdir(parents=True, exist_ok=True)
    with _exclusive_lock(config.private_work_dir / ".finalize.lock"):
        # Revalidate under the lock so a concurrent/stale caller cannot grade a
        # frame that changed between preflight and first write.
        inputs = _validate_and_load(config)
        _assert_exact_coverage(inputs)
        raw = _grade_complete_runs(inputs, grade_fn)
        expected_grades = _expected_grade_records(inputs, raw)
        grades, grade_root = _persist_grade_records(inputs, expected_grades)
        analysis_inputs = _analysis_observations(inputs, grades)
        try:
            analysis = analyze_fn(
                analysis_inputs,
                reference_frame=inputs.reference_frame,
                bootstrap_replicates=config.bootstrap_replicates,
                bootstrap_seed=config.bootstrap_seed,
            )
            analysis.validate()
        except Exception as exc:
            raise FinalizationError("locked JSMB statistical analysis failed") from exc
        _persist_analysis(inputs, analysis_inputs, analysis)
        if inputs.preregistration.get("claim_gates"):
            try:
                gate_evaluation = evaluate_preregistered_gates(
                    preregistration=inputs.preregistration,
                    run_rows=inputs.run_rows,
                    grades=grades,
                    algorithms=inputs.algorithms,
                    data_states=inputs.data_states,
                    analysis=analysis.to_dict(),
                    warm_start_summaries=load_warm_start_summaries(inputs.block_roots),
                    integrity_checks={
                        "exact_denominators": True,
                        "environment_bound": True,
                        "failure_preservation": True,
                        "hashes_complete": True,
                        "label_boundary_isolation": True,
                        "resume_consistent": True,
                        "secrets_absent": True,
                        "sources_approved": _source_decisions_verified(
                            config.package_root
                        ),
                        "costs_complete": True,
                    },
                    reproducibility_checks=_reproducibility_checks(inputs),
                )
                resolved_claims = resolve_claim_decisions(
                    inputs.claim_decisions,
                    evaluation=gate_evaluation,
                    preregistration=inputs.preregistration,
                )
            except GateEvaluationError as exc:
                raise FinalizationError(
                    "automatic preregistered gate evaluation rejected the claim template"
                ) from exc
            _write_once(
                config.package_root / "results" / "gate_evaluation.json",
                canonical_json(gate_evaluation.to_dict()).encode("utf-8") + b"\n",
            )
        else:  # isolated unit seam; _validate_and_load forbids this in production.
            resolved_claims = inputs.claim_decisions
        try:
            exported = export_fn(
                package_root=config.package_root,
                track_a_block_roots=inputs.block_roots,
                track_b_cells_path=config.track_b_cells,
                algorithm_manifests=inputs.algorithms,
                data_state_manifests=inputs.data_states,
                grade_records=grades,
                claim_decisions=resolved_claims,
                host_role=config.host_role,
            )
        except Exception as exc:
            raise FinalizationError("complete evidence export failed") from exc
        if export_fn is export_complete_evidence:
            verification = verify_package(config.package_root, require_complete=True)
            if not verification.ok or verification.evidence_root != exported.evidence_root:
                raise FinalizationError(
                    "post-export strict verifier rejected the professor evidence package: "
                    + "; ".join(verification.issues[:5])
                )
    return FinalizationResult(
        track_a_closed_runs=len(inputs.closed_runs),
        track_b_terminal_cells=len(inputs.cells),
        grade_records=len(grades),
        raw_grade_receipts=len(raw),
        analysis_sha256=analysis.analysis_sha256,
        grade_ledger_root=grade_root,
        evidence_root=exported.evidence_root,
        export_receipt_sha256=exported.export_receipt_sha256,
    )


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--track-a-root", type=Path, required=True)
    parser.add_argument("--track-b-cells", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--private-data-dir", type=Path, required=True)
    parser.add_argument("--private-work-dir", type=Path, required=True)
    parser.add_argument("--algorithm-manifests", type=Path, required=True)
    parser.add_argument("--data-state-manifests", type=Path, required=True)
    parser.add_argument("--reference-frame", type=Path, required=True)
    parser.add_argument("--regret-compute", type=Path, required=True)
    parser.add_argument("--claim-decisions", type=Path, required=True)
    parser.add_argument("--host-role", choices=(PRIVATE_GRADER_ROLE,), required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_713)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser(
        "validate", help="read-only exact-denominator and private-host preflight"
    )
    _add_common_arguments(validate_parser)
    finalize_parser = subparsers.add_parser(
        "finalize", help="one-shot grade, locked analysis, and evidence export"
    )
    _add_common_arguments(finalize_parser)
    return parser.parse_args(argv)


def _config_from_args(args: argparse.Namespace) -> FinalizationConfig:
    return FinalizationConfig(
        package_root=args.package_root,
        track_a_root=args.track_a_root,
        track_b_cells=args.track_b_cells,
        reference_dir=args.reference_dir,
        private_data_dir=args.private_data_dir,
        private_work_dir=args.private_work_dir,
        algorithm_manifests=args.algorithm_manifests,
        data_state_manifests=args.data_state_manifests,
        reference_frame=args.reference_frame,
        regret_compute=args.regret_compute,
        claim_decisions=args.claim_decisions,
        host_role=args.host_role,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = _config_from_args(args)
    try:
        result: ValidationReport | FinalizationResult
        result = (
            validate_finalization(config)
            if args.command == "validate"
            else run_finalization(config)
        )
    except FinalizationError as exc:
        print(
            canonical_json(
                {
                    "status": "failed_closed",
                    "finalizer_version": FINALIZER_VERSION,
                    "error": str(exc),
                }
            )
        )
        return 1
    print(canonical_json(result.to_dict()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXPECTED_TRACK_A_RUNS",
    "EXPECTED_TRACK_B_CELLS",
    "FINALIZER_VERSION",
    "FinalizationConfig",
    "FinalizationError",
    "FinalizationResult",
    "REGRET_DERIVATION",
    "ValidationReport",
    "discover_track_a_blocks",
    "main",
    "regret_input_commitment",
    "run_finalization",
    "validate_finalization",
]
