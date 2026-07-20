#!/usr/bin/env python3
"""Deterministic, fail-closed export of JSMB-8 scientific evidence.

The GPU orchestration trees are deliberately not presentation artifacts.  This
module verifies their immutable closure receipts, joins the selected public
observations to one-shot private ``GradeRecord`` objects on the private grader,
and emits the exact ledgers consumed by the offline package verifier.

No row is invented to complete a denominator.  Missing blocks, cells, grades,
manifests, costs, or claims abort the export.  Existing output is write-once:
an identical retry is accepted, while byte drift is rejected.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from benchmarks.jsmb_v1.jsmb import (
    AlgorithmManifest,
    AppendOnlyJSONL,
    CellObservation,
    ClaimRecord,
    ClosedRun,
    DataStateManifest,
    GradeRecord,
    JSMBError,
    build_evidence_manifest,
    canonical_json,
    compute_evidence_root,
    sha256_file,
    stable_hash,
    verify_execution_snapshots,
)
from benchmarks.jsmb_v1.jsmb.integrity import (
    EXPECTED_AGENT_SEEDS,
    EXPECTED_ARMS,
    EXPECTED_TASKS,
)


SCHEMA_VERSION = 1
EXPORT_VERSION = "jsmb-evidence-export-v1"
PRIVATE_GRADER_ROLE = "private_grader"
_COST_FIELDS = (
    "process_cpu_s",
    "gpu_s",
    "wall_s",
    "max_rss_mb",
)
_USAGE_FIELDS = ("input_tokens", "output_tokens", "inr")
_SECRET_RES = (
    re.compile(r"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}"),
)
_FORBIDDEN_KEYS = frozenset(
    {
        "api_key",
        "authorization",
        "credential",
        "ground_truth",
        "ground_truth_rows",
        "label_vector",
        "password",
        "private_data",
        "private_labels",
        "private_path",
        "private_predictions_with_labels",
        "secret",
        "test_labels",
        "y_private",
        "y_test",
    }
)


class EvidenceExportError(JSMBError):
    """An orchestration artifact cannot be exported without weakening v1."""


@dataclasses.dataclass(frozen=True)
class ClaimDecision:
    """A resolved preregistered gate whose artifact hashes are filled on export."""

    gate: str
    statement: str
    claim_kind: str
    status: str
    values: Mapping[str, Any]
    artifact_paths: tuple[str, ...]
    destinations: tuple[str, ...]
    created_at: str

    def validate(self) -> None:
        if not isinstance(self.gate, str) or not self.gate:
            raise EvidenceExportError("claim gate must be nonempty")
        if not isinstance(self.statement, str) or not self.statement.strip():
            raise EvidenceExportError("claim statement must be nonempty")
        if self.claim_kind not in {
            "result",
            "method",
            "limitation",
            "identity",
            "cost",
            "integrity",
        }:
            raise EvidenceExportError(f"invalid claim kind for gate {self.gate}")
        if self.status not in {"supported", "failed", "computed"}:
            raise EvidenceExportError(
                "claim status must be computed or an explicitly matching resolved status"
            )
        if not self.artifact_paths or len(set(self.artifact_paths)) != len(self.artifact_paths):
            raise EvidenceExportError(f"claim {self.gate} needs unique artifact paths")
        if not self.destinations:
            raise EvidenceExportError(f"claim {self.gate} needs at least one destination")
        if "gate" in self.values:
            raise EvidenceExportError("claim values may not override the preregistered gate")
        _reject_forbidden(self.values, f"claim[{self.gate}].values")


@dataclasses.dataclass(frozen=True)
class EvidenceExportResult:
    package_root: Path
    evidence_root: str
    export_receipt_sha256: str
    run_count: int
    track_b_cell_count: int
    resumed: bool


def _reject_forbidden(value: Any, path: str) -> None:
    if dataclasses.is_dataclass(value):
        _reject_forbidden(dataclasses.asdict(value), path)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if (
                normalized in _FORBIDDEN_KEYS
                or normalized.startswith("private_label")
                or normalized.startswith("test_label")
                or normalized.endswith(
                    ("_api_key", "_authorization", "_password", "_secret", "_access_token")
                )
            ):
                raise EvidenceExportError(f"secret/private-label field forbidden at {path}.{key}")
            _reject_forbidden(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_forbidden(item, f"{path}[{index}]")
        return
    if isinstance(value, str):
        if any(pattern.search(value) for pattern in _SECRET_RES):
            raise EvidenceExportError(f"credential-shaped value forbidden at {path}")
        if re.search(r"(?:^|[/\\])private(?:[/\\]|$)", value, re.IGNORECASE):
            raise EvidenceExportError(f"private-shaped path forbidden at {path}")
    elif value is not None and not isinstance(value, (bool, int, float)):
        raise EvidenceExportError(f"non-canonical value at {path}")


def _canonical_json_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8") + b"\n"


def _read_canonical_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise EvidenceExportError(f"{label} is missing or not a regular file")
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceExportError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict) or raw != _canonical_json_bytes(value):
        raise EvidenceExportError(f"{label} is not canonical JSON")
    _reject_forbidden(value, label)
    return value


def _read_canonical_jsonl(path: Path, label: str, *, allow_empty: bool = False) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise EvidenceExportError(f"{label} is missing or not a regular file")
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise EvidenceExportError(f"{label} ends with a partial line")
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(raw.splitlines(), 1):
        if not line:
            raise EvidenceExportError(f"{label} contains a blank line")
        try:
            value = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvidenceExportError(f"{label} line {index} is invalid JSON") from exc
        if not isinstance(value, dict) or canonical_json(value).encode("utf-8") != line:
            raise EvidenceExportError(f"{label} line {index} is not canonical JSON")
        _reject_forbidden(value, f"{label}[{index}]")
        rows.append(value)
    if not rows and not allow_empty:
        raise EvidenceExportError(f"{label} must not be empty")
    return rows


def _finite_nonnegative(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise EvidenceExportError(f"{label} must be finite and nonnegative")
    return float(value)


def _write_once(path: Path, payload: bytes) -> bool:
    """Write bytes once; return True when an identical artifact was resumed."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            raise EvidenceExportError(f"write-once evidence drifted: {path}")
        return True
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
                raise EvidenceExportError(f"write-once evidence raced with different bytes: {path}")
            return True
        return False
    finally:
        temporary.unlink(missing_ok=True)


def _ledger_bytes(record_type: str, records: Iterable[Any]) -> tuple[bytes, str]:
    with tempfile.TemporaryDirectory(prefix="jsmb-export-ledger-") as temporary:
        path = Path(temporary) / "ledger.jsonl"
        ledger = AppendOnlyJSONL(path, record_type)
        for record in records:
            ledger.append(record)
        return path.read_bytes() if path.exists() else b"", ledger.root_hash


def _expected_run_keys() -> set[tuple[str, str, int]]:
    return {
        (task, arm, seed)
        for task in EXPECTED_TASKS
        for arm in EXPECTED_ARMS
        for seed in EXPECTED_AGENT_SEEDS
    }


def _validate_closure_receipt(
    block_root: Path,
    closed: ClosedRun,
    observations: Sequence[CellObservation],
) -> None:
    closure_path = block_root / "arms" / closed.arm / "closure.json"
    receipt = _read_canonical_json(closure_path, f"closure {closed.task_id}/{closed.arm}/{closed.agent_seed}")
    if receipt.get("closed_run") != closed.to_dict():
        raise EvidenceExportError("closure receipt disagrees with the closed-run ledger")
    receipt_observations = receipt.get("observations")
    expected = [item.to_dict() for item in observations]
    if receipt_observations != expected:
        raise EvidenceExportError("closure receipt disagrees with the observation ledger")
    relative = receipt.get("artifact_relative")
    if not isinstance(relative, str):
        raise EvidenceExportError("closure receipt has no artifact path")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise EvidenceExportError("closure artifact escapes the arm directory")
    arm_root = block_root / "arms" / closed.arm
    artifact = arm_root / candidate
    if artifact.is_symlink() or not artifact.is_file():
        raise EvidenceExportError("closed submission/failure artifact is missing")
    digest = sha256_file(artifact)
    if digest != receipt.get("artifact_sha256") or digest != closed.submission_sha256:
        raise EvidenceExportError("closed submission/failure artifact hash changed")


def _load_track_a(
    block_roots: Sequence[str | Path],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[ClosedRun],
    list[CellObservation],
]:
    expected = _expected_run_keys()
    blocks: dict[tuple[str, int], Path] = {}
    all_closed: list[ClosedRun] = []
    all_observations: list[CellObservation] = []
    for raw_root in block_roots:
        root = Path(raw_root).resolve()
        invocation = _read_canonical_json(root / "invocation.json", f"Track-A invocation {root}")
        task_id = invocation.get("task_id")
        seed = invocation.get("agent_seed")
        key = (task_id, seed)
        if task_id not in EXPECTED_TASKS or seed not in EXPECTED_AGENT_SEEDS:
            raise EvidenceExportError(f"Track-A block is outside the frozen frame: {key}")
        if key in blocks:
            raise EvidenceExportError(f"duplicate Track-A block: {key}")
        blocks[key] = root
        observations = AppendOnlyJSONL(root / "observations.jsonl", "cell_observation").read()
        closed_runs = AppendOnlyJSONL(root / "closed_runs.jsonl", "closed_run").read()
        if {item.arm for item in closed_runs} != set(EXPECTED_ARMS) or len(closed_runs) != 5:
            raise EvidenceExportError(f"Track-A block {key} does not close all five arms")
        for closed in closed_runs:
            if (closed.task_id, closed.agent_seed) != key:
                raise EvidenceExportError("closed-run identity crosses its Track-A block")
            arm_observations = [
                item
                for item in observations
                if item.arm == closed.arm
                and item.task_id == closed.task_id
                and item.agent_seed == closed.agent_seed
            ]
            if not arm_observations:
                raise EvidenceExportError(f"closed run has no public observations: {closed.run_id}")
            selected = [
                item for item in arm_observations if item.observation_id == closed.selected_observation_id
            ]
            if len(selected) != 1:
                raise EvidenceExportError(f"closed run does not select exactly one observation: {closed.run_id}")
            _validate_closure_receipt(root, closed, arm_observations)
        known = {(item.task_id, item.arm, item.agent_seed) for item in closed_runs}
        if any((item.task_id, item.arm, item.agent_seed) not in known for item in observations):
            raise EvidenceExportError("Track-A block contains an observation without a closure")
        all_closed.extend(closed_runs)
        all_observations.extend(observations)

    expected_blocks = {(task, seed) for task in EXPECTED_TASKS for seed in EXPECTED_AGENT_SEEDS}
    if set(blocks) != expected_blocks:
        missing = sorted(expected_blocks - set(blocks))
        raise EvidenceExportError(f"Track-A block denominator is incomplete; missing={missing[:5]}")
    if len({item.run_id for item in all_closed}) != len(all_closed):
        raise EvidenceExportError("duplicate Track-A closed-run ID")
    if len({item.observation_id for item in all_observations}) != len(all_observations):
        raise EvidenceExportError("duplicate Track-A observation ID")
    closed_by_key = {
        (item.task_id, item.arm, item.agent_seed): item for item in all_closed
    }
    if set(closed_by_key) != expected or len(all_closed) != len(expected):
        raise EvidenceExportError("Track-A closure coverage is not exactly 8 x 5 x 3")

    run_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    for key in sorted(expected):
        closed = closed_by_key[key]
        observations = sorted(
            (
                item
                for item in all_observations
                if (item.task_id, item.arm, item.agent_seed) == key
            ),
            key=lambda item: item.observation_id,
        )
        selected = next(
            item for item in observations if item.observation_id == closed.selected_observation_id
        )
        aggregate = {name: 0.0 for name in _COST_FIELDS}
        peak_rss = 0.0
        usage = {name: 0.0 for name in _USAGE_FIELDS}
        attempt_failures: list[dict[str, Any]] = []
        for observation in observations:
            for name in _COST_FIELDS:
                if name not in observation.costs:
                    raise EvidenceExportError(
                        f"observation {observation.observation_id} is missing measured cost {name}"
                    )
            for name in _USAGE_FIELDS:
                if name not in observation.sarvam_usage:
                    raise EvidenceExportError(
                        f"observation {observation.observation_id} is missing Sarvam usage {name}"
                    )
            aggregate["process_cpu_s"] += _finite_nonnegative(
                observation.costs["process_cpu_s"], "process_cpu_s"
            )
            aggregate["gpu_s"] += _finite_nonnegative(observation.costs["gpu_s"], "gpu_s")
            aggregate["wall_s"] += _finite_nonnegative(observation.costs["wall_s"], "wall_s")
            peak_rss = max(
                peak_rss,
                _finite_nonnegative(observation.costs["max_rss_mb"], "max_rss_mb"),
            )
            for name in _USAGE_FIELDS:
                usage[name] += _finite_nonnegative(observation.sarvam_usage[name], name)
            if observation.status != "complete":
                attempt_failures.append(
                    {
                        "failure_class": observation.failure_class,
                        "failure_message": observation.failure_message,
                        "observation_id": observation.observation_id,
                        "status": observation.status,
                    }
                )
        aggregate["max_rss_mb"] = peak_rss
        run_rows.append(
            {
                "agent_seed": key[2],
                "algorithm_id": selected.algorithm_id,
                "arm": key[1],
                "attempt_failures": attempt_failures,
                "data_state_id": selected.data_state_id,
                "metric_direction": selected.metric_direction,
                "metric_name": selected.metric_name,
                "observation_count": len(observations),
                "public_metric_value": selected.metric_value,
                "run_id": closed.run_id,
                "selected_observation_id": selected.observation_id,
                "status": selected.status,
                "task_id": key[0],
                "training_seed": selected.training_seed,
            }
        )
        cost_rows.append(
            {
                "agent_seed": key[2],
                "arm": key[1],
                "gpu_s": aggregate["gpu_s"],
                "max_rss_mb": aggregate["max_rss_mb"],
                "observation_count": len(observations),
                "process_cpu_s": aggregate["process_cpu_s"],
                "run_id": closed.run_id,
                "sarvam_inr": usage["inr"],
                "sarvam_input_tokens": usage["input_tokens"],
                "sarvam_output_tokens": usage["output_tokens"],
                "task_id": key[0],
                "wall_s": aggregate["wall_s"],
            }
        )
        if selected.status != "complete":
            failure_rows.append(
                {
                    "agent_seed": key[2],
                    "arm": key[1],
                    "failure_class": selected.failure_class,
                    "failure_message": selected.failure_message,
                    "observation_id": selected.observation_id,
                    "run_id": closed.run_id,
                    "status": selected.status,
                    "task_id": key[0],
                }
            )
    return run_rows, cost_rows, failure_rows, all_closed, all_observations


def _load_track_b(path: str | Path, prereg: Mapping[str, Any]) -> list[dict[str, Any]]:
    source = Path(path).resolve()
    rows = _read_canonical_jsonl(source, "sealed Track-B cells")
    track_b = prereg["track_b"]
    expected_count = int(track_b["physical_fits"])
    if len(rows) != expected_count:
        raise EvidenceExportError(
            f"Track-B requires exactly {expected_count} terminal cells, found {len(rows)}"
        )
    expected = {
        (task, model, data, seed)
        for task in track_b["tasks"]
        for model in {row.get("model_state") for row in rows if row.get("task_id") == task}
        for data in track_b["data_states"]
        for seed in prereg["training_seeds"]
    }
    actual: set[tuple[str, str, str, int]] = set()
    cell_ids: set[str] = set()
    for row in rows:
        key = (
            row.get("task_id"),
            row.get("model_state"),
            row.get("data_state"),
            row.get("training_seed"),
        )
        if key in actual or not all(isinstance(item, (str, int)) for item in key):
            raise EvidenceExportError(f"duplicate or invalid Track-B cell identity: {key}")
        actual.add(key)  # type: ignore[arg-type]
        cell_id = row.get("cell_id")
        if not isinstance(cell_id, str) or not cell_id or cell_id in cell_ids:
            raise EvidenceExportError("Track-B cell IDs must be nonempty and unique")
        cell_ids.add(cell_id)
        if row.get("status") not in {"complete", "failed", "censored"}:
            raise EvidenceExportError(f"Track-B cell has invalid status: {cell_id}")
        costs = row.get("costs")
        if not isinstance(costs, Mapping):
            raise EvidenceExportError(f"Track-B cell has no measured costs: {cell_id}")
        for name in _COST_FIELDS:
            if name not in costs:
                raise EvidenceExportError(f"Track-B cell {cell_id} is missing cost {name}")
            _finite_nonnegative(costs[name], f"Track-B {cell_id}.{name}")
        if row["status"] != "complete" and (
            not row.get("failure_class") or not row.get("failure_message")
        ):
            raise EvidenceExportError(f"Track-B terminal failure lacks evidence: {cell_id}")
        record_sha = row.get("record_sha256")
        if record_sha is not None:
            expected_sha = stable_hash({key: item for key, item in row.items() if key != "record_sha256"})
            if record_sha != expected_sha:
                raise EvidenceExportError(f"Track-B record hash changed: {cell_id}")
    if actual != expected:
        raise EvidenceExportError("Track-B physical lattice coverage differs from the frozen frame")
    model_counts = {
        task: len({row["model_state"] for row in rows if row["task_id"] == task})
        for task in track_b["tasks"]
    }
    if any(count != int(track_b["model_states"]) for count in model_counts.values()):
        raise EvidenceExportError("Track-B does not contain exactly five model states per task")

    seal_path = source.parent / "matrix_seal.json"
    seal = _read_canonical_json(seal_path, "Track-B matrix seal")
    if (
        seal.get("terminal_cells") != expected_count
        or seal.get("cells_jsonl_sha256") != sha256_file(source)
        or seal.get("matrix_commitment_sha256") != stable_hash(rows)
    ):
        raise EvidenceExportError("Track-B matrix seal disagrees with cells.jsonl")
    return rows


def _validate_manifests(
    run_rows: Sequence[Mapping[str, Any]],
    algorithms: Sequence[AlgorithmManifest],
    data_states: Sequence[DataStateManifest],
) -> tuple[list[AlgorithmManifest], list[DataStateManifest]]:
    if any(not isinstance(item, AlgorithmManifest) for item in algorithms):
        raise EvidenceExportError("algorithm provenance accepts AlgorithmManifest objects only")
    if any(not isinstance(item, DataStateManifest) for item in data_states):
        raise EvidenceExportError("data provenance accepts DataStateManifest objects only")
    for item in (*algorithms, *data_states):
        item.validate()
        _reject_forbidden(item.to_dict(), item.RECORD_TYPE)
    algorithm_index = {item.algorithm_id: item for item in algorithms}
    data_index = {item.data_state_id: item for item in data_states}
    if len(algorithm_index) != len(algorithms) or len(data_index) != len(data_states):
        raise EvidenceExportError("provenance manifests contain duplicate content IDs")
    for run in run_rows:
        if run["status"] != "complete":
            continue
        key = (run["task_id"], run["arm"], run["agent_seed"])
        algorithm = algorithm_index.get(str(run["algorithm_id"]))
        data_state = data_index.get(str(run["data_state_id"]))
        if algorithm is None or data_state is None:
            raise EvidenceExportError(f"complete run lacks algorithm/data-state provenance: {key}")
        if algorithm.task_id != key[0] or algorithm.agent_seed != key[2]:
            raise EvidenceExportError(f"algorithm provenance identity mismatch: {key}")
        if data_state.task_id != key[0] or data_state.agent_seed != key[2]:
            raise EvidenceExportError(f"data-state provenance identity mismatch: {key}")
        expected_algorithm = "released_initial" if key[1] in {"B0", "D"} else "a_open"
        expected_data = "baseline" if key[1] in {"B0", "M"} else "released_datamaster"
        if algorithm.producer_identity != expected_algorithm:
            raise EvidenceExportError(f"algorithm producer does not match arm {key}")
        if data_state.producer_identity != expected_data:
            raise EvidenceExportError(f"data-state producer does not match arm {key}")
        if data_state.algorithm_code_sha256 != algorithm.code_sha256:
            raise EvidenceExportError(f"DataMaster algorithm binding hash differs for {key}")
    return (
        sorted(algorithms, key=lambda item: (item.task_id, item.agent_seed, item.algorithm_id)),
        sorted(data_states, key=lambda item: (item.task_id, item.agent_seed, item.data_state_id)),
    )


def _validate_grades(
    grades: Sequence[GradeRecord],
    run_rows: Sequence[Mapping[str, Any]],
    task_config: Mapping[str, Mapping[str, Any]],
    grader_commit: str,
) -> list[GradeRecord]:
    if any(not isinstance(item, GradeRecord) for item in grades):
        raise EvidenceExportError(
            "private scores must enter once as validated GradeRecord objects, never raw rows"
        )
    for grade in grades:
        grade.validate()
    run_by_id = {str(row["run_id"]): row for row in run_rows}
    by_run = {grade.run_id: grade for grade in grades}
    if len(by_run) != len(grades) or set(by_run) != set(run_by_id):
        raise EvidenceExportError("one-shot private grades do not exactly cover 120 closed runs")
    for run_id, grade in by_run.items():
        run = run_by_id[run_id]
        config = task_config[str(run["task_id"])]
        if (
            grade.task_id != run["task_id"]
            or grade.grader_commit != grader_commit
            or grade.metric_name != config["metric_name"]
            or grade.metric_direction != config["metric_direction"]
            or grade.metric_name != run["metric_name"]
            or grade.metric_direction != run["metric_direction"]
            or (grade.valid_submission and run["status"] != "complete")
        ):
            raise EvidenceExportError(f"private GradeRecord disagrees with closed run {run_id}")
    return sorted(grades, key=lambda grade: (
        run_by_id[grade.run_id]["task_id"],
        run_by_id[grade.run_id]["arm"],
        run_by_id[grade.run_id]["agent_seed"],
    ))


def _scorecard(
    run_rows: Sequence[Mapping[str, Any]],
    cost_rows: Sequence[Mapping[str, Any]],
    grades: Sequence[GradeRecord],
    cells: Sequence[Mapping[str, Any]],
    source_hashes: Mapping[str, str],
) -> dict[str, Any]:
    costs = {(row["task_id"], row["arm"], row["agent_seed"]): row for row in cost_rows}
    runs = {str(row["run_id"]): row for row in run_rows}
    grades_by_run = {grade.run_id: grade for grade in grades}
    summaries: list[dict[str, Any]] = []
    for task in EXPECTED_TASKS:
        for arm in EXPECTED_ARMS:
            arm_runs = [row for row in run_rows if row["task_id"] == task and row["arm"] == arm]
            arm_grades = [grades_by_run[str(row["run_id"])] for row in arm_runs]
            valid = [grade for grade in arm_grades if grade.valid_submission]
            normalized = [grade for grade in valid if grade.normalized_gain is not None]
            arm_costs = [costs[(task, arm, row["agent_seed"])] for row in arm_runs]
            summaries.append(
                {
                    "arm": arm,
                    "attempted": len(arm_runs),
                    "censored": sum(row["status"] == "censored" for row in arm_runs),
                    "failed": sum(row["status"] == "failed" for row in arm_runs),
                    "normalized_gain_mean": (
                        None
                        if not normalized
                        else sum(float(grade.normalized_gain) for grade in normalized) / len(normalized)
                    ),
                    "normalized_gain_available": len(normalized),
                    "private_score_mean": (
                        None
                        if not valid
                        else sum(float(grade.private_score) for grade in valid) / len(valid)  # type: ignore[arg-type]
                    ),
                    "resource_totals": {
                        "gpu_s": sum(float(row["gpu_s"]) for row in arm_costs),
                        "max_rss_mb_peak": max(float(row["max_rss_mb"]) for row in arm_costs),
                        "process_cpu_s": sum(float(row["process_cpu_s"]) for row in arm_costs),
                        "sarvam_inr": sum(float(row["sarvam_inr"]) for row in arm_costs),
                        "sarvam_input_tokens": sum(float(row["sarvam_input_tokens"]) for row in arm_costs),
                        "sarvam_output_tokens": sum(float(row["sarvam_output_tokens"]) for row in arm_costs),
                        "wall_s": sum(float(row["wall_s"]) for row in arm_costs),
                    },
                    "run_ids": sorted(str(row["run_id"]) for row in arm_runs),
                    "task_id": task,
                    "valid_submissions": len(valid),
                }
            )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "role": "deterministic_jsmb_scorecard_source",
        "denominators": {
            "track_a_attempts": len(run_rows),
            "track_a_censored": sum(row["status"] == "censored" for row in run_rows),
            "track_a_failed": sum(row["status"] == "failed" for row in run_rows),
            "track_a_valid": sum(grade.valid_submission for grade in grades),
            "track_b_cells": len(cells),
            "track_b_censored": sum(row["status"] == "censored" for row in cells),
            "track_b_failed": sum(row["status"] == "failed" for row in cells),
        },
        "source_hashes": dict(sorted(source_hashes.items())),
        "task_arm_summaries": summaries,
    }
    # Referencing runs here catches an accidental grade orphan before hashing.
    if set(grades_by_run) != set(runs):
        raise EvidenceExportError("scorecard grade/run join is incomplete")
    return payload | {"scorecard_sha256": stable_hash(payload)}


def _figure_source_manifest(source_hashes: Mapping[str, str], scorecard_hash: str) -> dict[str, Any]:
    sources = dict(source_hashes)
    sources["results/scorecard.json"] = scorecard_hash
    figures = (
        ("private_scorecard", ("results/scorecard.json", "results/private_scores.jsonl")),
        ("five_arm_paired_gain", ("results/run_records.jsonl", "results/private_scores.jsonl")),
        (
            "cost_and_validity",
            ("results/costs.jsonl",)
            + (("results/failures.jsonl",) if "results/failures.jsonl" in sources else ()),
        ),
        ("track_b_lattice", ("results/cells.jsonl",)),
        ("provenance_chain", ("provenance/algorithms.jsonl", "provenance/data_states.jsonl")),
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "role": "deterministic_figure_source_manifest",
        "figures": [
            {
                "figure_id": figure_id,
                "source_artifacts": [
                    {"path": path, "sha256": sources[path]} for path in paths
                ],
            }
            for figure_id, paths in figures
        ],
    }
    return payload | {"source_manifest_sha256": stable_hash(payload)}


def _claim_records(
    decisions: Sequence[ClaimDecision],
    prereg: Mapping[str, Any],
    package_root: Path,
) -> list[ClaimRecord]:
    required = tuple(prereg["claim_gates"])
    indexed: dict[str, ClaimDecision] = {}
    for decision in decisions:
        if not isinstance(decision, ClaimDecision):
            raise EvidenceExportError("claims must enter as resolved ClaimDecision objects")
        decision.validate()
        if decision.status == "computed":
            raise EvidenceExportError(
                f"claim {decision.gate} reached export without automatic resolution"
            )
        if decision.gate in indexed:
            raise EvidenceExportError(f"duplicate claim gate: {decision.gate}")
        indexed[decision.gate] = decision
    if set(indexed) != set(required):
        raise EvidenceExportError(
            f"claim decisions do not resolve every preregistered gate; missing={sorted(set(required) - set(indexed))}"
        )
    records: list[ClaimRecord] = []
    for gate in required:
        decision = indexed[gate]
        hashes: dict[str, str] = {}
        for relative in decision.artifact_paths:
            candidate = Path(relative)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise EvidenceExportError(f"claim {gate} has an unsafe artifact path")
            if relative in {"evidence/claims.jsonl", "evidence/manifest.json", "evidence/EVIDENCE_ROOT"}:
                raise EvidenceExportError(f"claim {gate} creates a cyclic evidence reference")
            artifact = package_root / candidate
            resolved = artifact.resolve()
            if (
                artifact.is_symlink()
                or not artifact.is_file()
                or (resolved != package_root and package_root not in resolved.parents)
            ):
                raise EvidenceExportError(f"claim {gate} cites missing artifact {relative}")
            if artifact.stat().st_size == 0:
                raise EvidenceExportError(
                    f"claim {gate} may not cite an intentionally empty artifact: {relative}"
                )
            hashes[relative] = sha256_file(artifact)
        records.append(
            ClaimRecord.create(
                statement=decision.statement,
                claim_kind=decision.claim_kind,
                status=decision.status,
                values={"gate": gate, **dict(decision.values)},
                artifact_hashes=hashes,
                destinations=decision.destinations,
                created_at=decision.created_at,
            )
        )
    return records


def _all_manifest_paths(root: Path) -> list[str]:
    return [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name not in {"manifest.json", "EVIDENCE_ROOT"}
        and not path.name.startswith(".")
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    ]


def export_complete_evidence(
    *,
    package_root: str | Path,
    track_a_block_roots: Sequence[str | Path],
    track_b_cells_path: str | Path,
    algorithm_manifests: Sequence[AlgorithmManifest],
    data_state_manifests: Sequence[DataStateManifest],
    grade_records: Sequence[GradeRecord],
    claim_decisions: Sequence[ClaimDecision],
    host_role: str,
) -> EvidenceExportResult:
    """Export the complete immutable package on the private grading host only.

    ``grade_records`` is intentionally an object-only, one-shot seam.  Raw
    labels, grader work directories, and dictionaries are never accepted.
    """

    if host_role != PRIVATE_GRADER_ROLE:
        raise EvidenceExportError(
            "complete export is forbidden on the GPU/public host; transfer only GradeRecord objects to the private grader"
        )
    root = Path(package_root).resolve()
    if not root.is_dir():
        raise EvidenceExportError("JSMB package root does not exist")
    for directory in ("results", "provenance", "submissions", "figures", "evidence"):
        candidate = root / directory
        if candidate.exists() and (candidate.is_symlink() or not candidate.is_dir()):
            raise EvidenceExportError(f"managed package directory changed type: {directory}")
    tasks_payload = json.loads((root / "protocol" / "tasks.json").read_text(encoding="utf-8"))
    prereg = json.loads((root / "protocol" / "preregistration.json").read_text(encoding="utf-8"))
    task_config = {item["task_id"]: item for item in tasks_payload["tasks"]}
    if tuple(task_config) != EXPECTED_TASKS:
        raise EvidenceExportError("package task frame differs from frozen JSMB-8")

    run_rows, cost_rows, failure_rows, closed_runs, observations = _load_track_a(
        track_a_block_roots
    )
    try:
        execution_hashes = verify_execution_snapshots(
            root / "provenance/environment.json",
            root / "provenance/dependencies.json",
            prereg,
        )
    except JSMBError as exc:
        raise EvidenceExportError(
            "canonical execution environment/dependency snapshots are required before export"
        ) from exc
    environment_hashes = {item.environment_sha256 for item in closed_runs}
    dependencies_hashes = {item.dependencies_sha256 for item in closed_runs}
    if environment_hashes != {execution_hashes["environment_sha256"]}:
        raise EvidenceExportError(
            "closed runs do not all bind the exported environment snapshot"
        )
    if dependencies_hashes != {execution_hashes["dependencies_sha256"]}:
        raise EvidenceExportError(
            "closed runs do not all bind the exported dependencies snapshot"
        )
    cells = _load_track_b(track_b_cells_path, prereg)
    algorithms, data_states = _validate_manifests(
        run_rows, algorithm_manifests, data_state_manifests
    )
    grader_commit = prereg.get("official_pins", {}).get("mle_bench_commit")
    if not isinstance(grader_commit, str):
        raise EvidenceExportError("pinned MLE-Bench grader commit is missing")
    grades = _validate_grades(
        grade_records, run_rows, task_config, grader_commit
    )

    plain_payloads = {
        "results/run_records.jsonl": b"".join(_canonical_json_bytes(row) for row in run_rows),
        "results/costs.jsonl": b"".join(_canonical_json_bytes(row) for row in cost_rows),
        "results/failures.jsonl": b"".join(_canonical_json_bytes(row) for row in failure_rows),
        "results/cells.jsonl": b"".join(_canonical_json_bytes(row) for row in cells),
    }
    ledger_specs = {
        "results/observations.jsonl": ("cell_observation", sorted(
            observations,
            key=lambda item: (item.task_id, item.arm, item.agent_seed, item.observation_id),
        )),
        "submissions/closed_runs.jsonl": ("closed_run", sorted(
            closed_runs,
            key=lambda item: (item.task_id, item.arm, item.agent_seed),
        )),
        "provenance/algorithms.jsonl": ("algorithm_manifest", algorithms),
        "provenance/data_states.jsonl": ("data_state_manifest", data_states),
        "results/private_scores.jsonl": ("grade_record", grades),
    }
    ledger_roots: dict[str, str] = {}
    for relative, (record_type, records) in ledger_specs.items():
        payload, ledger_root = _ledger_bytes(record_type, records)
        if not payload:
            raise EvidenceExportError(f"required append-only ledger is empty: {relative}")
        plain_payloads[relative] = payload
        ledger_roots[relative] = ledger_root

    resumed_flags = [
        _write_once(root / relative, payload) for relative, payload in sorted(plain_payloads.items())
    ]
    source_hashes = {
        relative: hashlib.sha256(payload).hexdigest()
        for relative, payload in sorted(plain_payloads.items())
        if relative != "results/observations.jsonl" and payload
    }
    scorecard = _scorecard(run_rows, cost_rows, grades, cells, source_hashes)
    scorecard_bytes = _canonical_json_bytes(scorecard)
    resumed_flags.append(_write_once(root / "results/scorecard.json", scorecard_bytes))
    figure_sources = _figure_source_manifest(
        source_hashes, hashlib.sha256(scorecard_bytes).hexdigest()
    )
    figure_bytes = _canonical_json_bytes(figure_sources)
    resumed_flags.append(_write_once(root / "figures/source_manifest.json", figure_bytes))

    claims = _claim_records(claim_decisions, prereg, root)
    claims_bytes, claims_root = _ledger_bytes("claim_record", claims)
    resumed_flags.append(_write_once(root / "evidence/claims.jsonl", claims_bytes))
    ledger_roots["evidence/claims.jsonl"] = claims_root

    generated_paths = sorted(
        set(plain_payloads)
        | {"results/scorecard.json", "figures/source_manifest.json", "evidence/claims.jsonl"}
    )
    generated = {
        relative: sha256_file(root / relative)
        for relative in generated_paths
        if (root / relative).stat().st_size > 0
    }
    empty_artifacts = [
        {
            "path": relative,
            "bytes": 0,
            # The verifier intentionally rejects the SHA-256 of empty bytes as
            # a placeholder.  Bind the legitimate zero-failure file through a
            # domain-separated commitment instead; the package manifest still
            # records its literal file digest and byte count.
            "empty_artifact_commitment_sha256": stable_hash(
                {"role": "intentional_empty_evidence", "path": relative, "bytes": 0}
            ),
        }
        for relative in generated_paths
        if (root / relative).stat().st_size == 0
    ]
    receipt_payload = {
        "schema_version": SCHEMA_VERSION,
        "export_version": EXPORT_VERSION,
        "artifact_hashes": generated,
        "empty_artifacts": empty_artifacts,
        "ledger_roots": dict(sorted(ledger_roots.items())),
        "run_count": len(run_rows),
        "track_b_cell_count": len(cells),
        "grade_count": len(grades),
        "claim_count": len(claims),
    }
    receipt = receipt_payload | {"export_receipt_sha256": stable_hash(receipt_payload)}
    receipt_bytes = _canonical_json_bytes(receipt)
    resumed_flags.append(_write_once(root / "evidence/export_receipt.json", receipt_bytes))

    manifest = build_evidence_manifest(root, _all_manifest_paths(root))
    evidence_root = compute_evidence_root(manifest)
    # The package-level manifest is the final mutable seal.  A retry may update
    # it only when additional non-export presentation artifacts were added; all
    # scientific files above remain byte-for-byte write-once.
    manifest_path = root / "evidence/manifest.json"
    root_path = root / "evidence/EVIDENCE_ROOT"
    manifest_path.write_bytes(_canonical_json_bytes(manifest))
    root_path.write_text(evidence_root + "\n", encoding="utf-8")
    os.chmod(manifest_path, 0o600)
    os.chmod(root_path, 0o600)
    return EvidenceExportResult(
        package_root=root,
        evidence_root=evidence_root,
        export_receipt_sha256=str(receipt["export_receipt_sha256"]),
        run_count=len(run_rows),
        track_b_cell_count=len(cells),
        resumed=all(resumed_flags),
    )


__all__ = [
    "ClaimDecision",
    "EvidenceExportError",
    "EvidenceExportResult",
    "PRIVATE_GRADER_ROLE",
    "export_complete_evidence",
]
