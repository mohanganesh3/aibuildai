"""Offline evidence, leakage, provenance, and denominator verification."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .common import JSMBError, canonical_json, sha256_file, stable_hash
from .ledger import AppendOnlyJSONL


EXPECTED_TASKS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    "spooky-author-identification",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)
EXPECTED_ARMS = ("B0", "M", "D", "SEQ", "JOINT")
EXPECTED_AGENT_SEEDS = (0, 1, 2)
MLE_BENCH_COMMIT = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"

_SECRET_RES = (
    re.compile(rb"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(rb"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(rb"(?i)(api[_-]?key|password|secret|access[_-]?token)\s*[=:]\s*[\"']?[^\s\"',]{12,}"),
    re.compile(rb"(?i)authorization\s*[=:]\s*[\"']?bearer\s+[A-Za-z0-9._~+/-]{16,}"),
)
_PRIVATE_FILE_RE = re.compile(
    r"(?i)(private[_-]?labels?|test[_-]?labels?|ground[_-]?truth|sample[_-]?solution|(^|/)solution\.(csv|json|parquet)$)"
)
_PRIVATE_KEYS = {
    "private_labels",
    "test_labels",
    "y_private",
    "y_test",
    "ground_truth_rows",
    "label_vector",
    "private_predictions_with_labels",
}
_MANAGED_DIRS = ("results", "provenance", "submissions", "figures")
_IMMUTABLE_DIRS = ("protocol", "jsmb", "scripts")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_PLACEHOLDER_TEXT = {"dummy", "not_available", "pending", "placeholder", "tbd", "todo", "unknown"}
_TRACK_A_COST_FIELDS = (
    "process_cpu_s",
    "gpu_s",
    "wall_s",
    "max_rss_mb",
    "sarvam_input_tokens",
    "sarvam_output_tokens",
    "sarvam_inr",
)
_CELL_COST_FIELDS = ("process_cpu_s", "gpu_s", "wall_s", "max_rss_mb")
_SNAPSHOT_VERSION = "jsmb-execution-snapshot-v1"


@dataclasses.dataclass(frozen=True)
class EvidenceReport:
    ok: bool
    evidence_root: str | None
    checked_files: int
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _safe_relative(path: str) -> bool:
    candidate = Path(path)
    return bool(path) and not candidate.is_absolute() and ".." not in candidate.parts and not path.startswith(".")


def build_evidence_manifest(root: str | Path, relative_paths: Iterable[str | Path]) -> dict[str, Any]:
    base = Path(root).resolve()
    files: list[dict[str, Any]] = []
    normalized = sorted({Path(path).as_posix() for path in relative_paths})
    for relative in normalized:
        if not _safe_relative(relative):
            raise JSMBError(f"unsafe evidence path: {relative}")
        path = (base / relative).resolve()
        if base not in path.parents or not path.is_file():
            raise JSMBError(f"missing or escaping evidence file: {relative}")
        files.append({"path": relative, "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return {"schema_version": 1, "hash_algorithm": "sha256", "files": files}


def compute_evidence_root(manifest: Mapping[str, Any]) -> str:
    return stable_hash(manifest)


def verify_evidence_manifest(root: str | Path) -> EvidenceReport:
    base = Path(root).resolve()
    manifest_path = base / "evidence" / "manifest.json"
    root_path = base / "evidence" / "EVIDENCE_ROOT"
    issues: list[str] = []
    checked = 0
    if not manifest_path.is_file() or not root_path.is_file():
        return EvidenceReport(False, None, 0, ("missing evidence/manifest.json or evidence/EVIDENCE_ROOT",))
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return EvidenceReport(False, None, 0, (f"invalid evidence manifest: {exc}",))
    if set(manifest) != {"schema_version", "hash_algorithm", "files"}:
        issues.append("evidence manifest has unexpected top-level fields")
    if manifest.get("schema_version") != 1 or manifest.get("hash_algorithm") != "sha256":
        issues.append("unsupported evidence manifest version or hash algorithm")
    seen: set[str] = set()
    entries = manifest.get("files")
    if not isinstance(entries, list):
        entries = []
        issues.append("evidence manifest files must be a list")
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "bytes"}:
            issues.append("malformed evidence file entry")
            continue
        relative = entry.get("path")
        if not isinstance(relative, str) or not _safe_relative(relative):
            issues.append(f"unsafe evidence path: {relative!r}")
            continue
        if relative in seen:
            issues.append(f"duplicate evidence path: {relative}")
            continue
        seen.add(relative)
        path = (base / relative).resolve()
        if base not in path.parents or not path.is_file():
            issues.append(f"missing evidence file: {relative}")
            continue
        checked += 1
        if path.stat().st_size != entry.get("bytes"):
            issues.append(f"size mismatch: {relative}")
        if sha256_file(path) != entry.get("sha256"):
            issues.append(f"hash mismatch: {relative}")
    expected_root = compute_evidence_root(manifest)
    recorded_root = root_path.read_text(encoding="utf-8").strip()
    if recorded_root != expected_root:
        issues.append("EVIDENCE_ROOT does not match canonical manifest")
    return EvidenceReport(not issues, expected_root, checked, tuple(issues))


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise JSMBError(f"invalid JSON at {path}: {exc}") from exc


def _walk_keys(value: Any, path: str = "$") -> Iterable[tuple[str, str]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}"
            yield str(key).casefold(), child
            yield from _walk_keys(item, child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_keys(item, f"{path}[{index}]")


def _scan_artifact(path: Path) -> list[str]:
    issues: list[str] = []
    relative = path.as_posix()
    if _PRIVATE_FILE_RE.search(relative):
        issues.append(f"private-label-shaped filename: {relative}")
    data = path.read_bytes()
    for pattern in _SECRET_RES:
        if pattern.search(data):
            issues.append(f"secret-shaped value detected: {relative}")
            break
    if path.suffix.casefold() == ".json":
        try:
            payloads = [json.loads(data.decode("utf-8"))]
        except (UnicodeDecodeError, json.JSONDecodeError):
            issues.append(f"invalid JSON artifact: {relative}")
            payloads = []
    elif path.suffix.casefold() == ".jsonl":
        payloads = []
        for index, line in enumerate(data.splitlines()):
            try:
                payloads.append(json.loads(line.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                issues.append(f"invalid JSONL artifact: {relative}:{index + 1}")
    elif path.suffix.casefold() == ".csv":
        try:
            text = data.decode("utf-8-sig")
            header = next(csv.reader(text.splitlines()), [])
            payloads = [{key: None for key in header}]
        except (UnicodeDecodeError, csv.Error):
            issues.append(f"invalid CSV artifact: {relative}")
            payloads = []
    else:
        payloads = []
    for payload in payloads:
        for key, key_path in _walk_keys(payload):
            if key in _PRIVATE_KEYS:
                issues.append(f"raw private-label field forbidden: {relative}:{key_path}")
    return issues


def _is_placeholder_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(_SHA256_RE.fullmatch(value))
        and (len(set(value)) == 1 or value == _EMPTY_SHA256)
    )


def _walk_values(value: Any, path: str = "$", key: str = "") -> Iterable[tuple[str, str, Any]]:
    if isinstance(value, Mapping):
        for child_key, item in value.items():
            child = f"{path}.{child_key}"
            yield from _walk_values(item, child, str(child_key).casefold())
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_values(item, f"{path}[{index}]", key)
    else:
        yield key, path, value


def _scan_placeholders(path: Path, *, allow_empty: bool = False) -> list[str]:
    """Reject sentinel text and fabricated/empty digests from final evidence."""

    issues: list[str] = []
    relative = path.as_posix()
    data = path.read_bytes()
    if not data and not allow_empty:
        issues.append(f"placeholder/empty final artifact: {relative}")
        return issues
    if re.search(r"(?i)(^|[._/-])(dummy|placeholder|todo|tbd)([._/-]|$)", path.name):
        issues.append(f"placeholder-shaped final filename: {relative}")
    payloads: list[Any] = []
    if path.suffix.casefold() == ".json" and data:
        try:
            payloads = [json.loads(data.decode("utf-8"))]
        except (UnicodeDecodeError, json.JSONDecodeError):
            return issues
    elif path.suffix.casefold() == ".jsonl" and data:
        for line in data.splitlines():
            try:
                payloads.append(json.loads(line.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
    for payload in payloads:
        for key, value_path, value in _walk_values(payload):
            if isinstance(value, str):
                normalized = value.strip().casefold().replace("-", "_").replace(" ", "_")
                if normalized in _PLACEHOLDER_TEXT or "example.invalid" in normalized:
                    issues.append(f"placeholder text in final artifact: {relative}:{value_path}")
                if key != "previous_sha256" and _is_placeholder_sha256(value):
                    issues.append(f"placeholder digest in final artifact: {relative}:{value_path}")
    return issues


def _read_canonical_jsonl(path: Path, label: str, *, allow_empty: bool = False) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise JSMBError(f"cannot read {label}: {exc}") from exc
    if not lines and not allow_empty:
        raise JSMBError(f"{label} must not be empty")
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(lines, 1):
        if not line:
            raise JSMBError(f"{label} contains blank line {index}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise JSMBError(f"{label} contains invalid JSON at line {index}") from exc
        if not isinstance(row, dict):
            raise JSMBError(f"{label} line {index} must be an object")
        if canonical_json(row) != line:
            raise JSMBError(f"{label} line {index} is not canonical JSON")
        rows.append(row)
    return rows


def _read_execution_snapshot(path: Path, *, role: str) -> dict[str, Any]:
    """Read one exact-byte execution snapshot without trusting runtime code."""

    if path.is_symlink() or not path.is_file():
        raise JSMBError(f"{role} snapshot is missing or not a regular file")
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JSMBError(f"{role} snapshot is invalid JSON") from exc
    if not isinstance(value, dict) or raw != (canonical_json(value) + "\n").encode("utf-8"):
        raise JSMBError(f"{role} snapshot is not canonical JSON")
    if (
        value.get("schema_version") != 1
        or value.get("snapshot_version") != _SNAPSHOT_VERSION
        or value.get("role") != role
    ):
        raise JSMBError(f"{role} snapshot schema or role changed")
    return value


def _verify_execution_snapshots(
    environment_path: Path,
    dependencies_path: Path,
    prereg: Mapping[str, Any],
) -> dict[str, str]:
    environment = _read_execution_snapshot(
        environment_path, role="jsmb_execution_environment"
    )
    dependencies = _read_execution_snapshot(
        dependencies_path, role="jsmb_execution_dependencies"
    )
    execution = environment.get("execution")
    if not isinstance(execution, Mapping):
        raise JSMBError("environment snapshot has no execution contract")
    threads = execution.get("threads_per_process")
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 8:
        raise JSMBError("environment snapshot exceeds the eight-thread worker limit")
    expected_limits = {
        name: str(threads)
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    if execution.get("thread_limits") != expected_limits:
        raise JSMBError("environment snapshot thread limits are inconsistent")
    if execution.get("kaggle_auth_material_present") is not False:
        raise JSMBError("execution snapshot does not prove Kaggle auth removal")
    if execution.get("private_data_present") is not False:
        raise JSMBError("execution snapshot does not prove private-data absence")
    mode = execution.get("mode")
    selected = execution.get("selected_gpu_index")
    if mode == "cpu":
        if selected is not None:
            raise JSMBError("CPU environment snapshot unexpectedly selects a GPU")
    elif mode == "gpu":
        if selected not in {1, 2, 3}:
            raise JSMBError("environment snapshot selects an unapproved GPU")
    else:
        raise JSMBError("environment snapshot execution mode is invalid")

    project = dependencies.get("project")
    distributions = dependencies.get("python_distributions")
    references = dependencies.get("official_references")
    if not isinstance(project, Mapping) or not isinstance(project.get("files"), list) or not project["files"]:
        raise JSMBError("dependencies snapshot has no executable project file manifest")
    if not isinstance(distributions, list) or not distributions:
        raise JSMBError("dependencies snapshot has no Python distribution manifest")
    if not isinstance(references, list):
        raise JSMBError("dependencies snapshot has no official reference manifest")
    indexed = {
        str(item.get("identity")): item
        for item in references
        if isinstance(item, Mapping)
    }
    pins = prereg.get("official_pins", {})
    expected_references = {
        "DataMaster": pins.get("datamaster_commit"),
        "MLE-Bench": pins.get("mle_bench_commit"),
    }
    for identity, commit in expected_references.items():
        item = indexed.get(identity)
        if (
            not isinstance(item, Mapping)
            or item.get("present") is not True
            or item.get("tracked_clean") is not True
            or item.get("commit") != commit
            or not isinstance(item.get("files"), list)
            or not item["files"]
        ):
            raise JSMBError(
                f"dependencies snapshot does not bind clean pinned {identity}"
            )
    for label, rows in (
        ("project", project["files"]),
        ("official reference", [row for item in indexed.values() for row in item.get("files", [])]),
    ):
        for row in rows:
            if (
                not isinstance(row, Mapping)
                or not isinstance(row.get("path"), str)
                or not _safe_relative(row["path"])
                or isinstance(row.get("bytes"), bool)
                or not isinstance(row.get("bytes"), int)
                or row["bytes"] < 0
                or not isinstance(row.get("sha256"), str)
                or _SHA256_RE.fullmatch(row["sha256"]) is None
                or _is_placeholder_sha256(row["sha256"])
            ):
                raise JSMBError(f"{label} dependency file commitment is invalid")
    return {
        "environment_sha256": sha256_file(environment_path),
        "dependencies_sha256": sha256_file(dependencies_path),
    }


def verify_execution_snapshots(
    environment_path: str | Path,
    dependencies_path: str | Path,
    preregistration: Mapping[str, Any],
) -> dict[str, str]:
    """Public fail-closed verifier for campaign runtime commitments."""

    return _verify_execution_snapshots(
        Path(environment_path), Path(dependencies_path), preregistration
    )


def _verify_released_b0_preflight(root: Path, prereg: Mapping[str, Any]) -> None:
    """Verify the eight score-blind released-program readiness receipts."""

    index_path = root / "index.json"
    if index_path.is_symlink() or not index_path.is_file():
        raise JSMBError("released B0 preflight index is missing")
    try:
        index_raw = index_path.read_bytes()
        index = json.loads(index_raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JSMBError("released B0 preflight index is invalid JSON") from exc
    if not isinstance(index, dict) or index_raw != (canonical_json(index) + "\n").encode("utf-8"):
        raise JSMBError("released B0 preflight index is not canonical JSON")
    unsigned_index = {key: value for key, value in index.items() if key != "index_sha256"}
    if (
        index.get("schema_version") != 1
        or index.get("version") != "jsmb-released-b0-preflight-v1"
        or index.get("index_sha256") != stable_hash(unsigned_index)
        or index.get("training_started") is not False
        or index.get("private_score_accessed") is not False
        or index.get("network_accessed") is not False
    ):
        raise JSMBError("released B0 preflight index commitment changed")
    rows = index.get("tasks")
    if not isinstance(rows, list) or tuple(row.get("task_id") for row in rows if isinstance(row, Mapping)) != EXPECTED_TASKS:
        raise JSMBError("released B0 preflight does not cover the ordered JSMB-8 frame")
    ready = 0
    censored = 0
    required_checks = {
        "source_pin",
        "public_boundary",
        "public_layout",
        "python_imports",
        "module_load",
        "offline_assets",
        "accelerator",
    }
    for summary in rows:
        if not isinstance(summary, Mapping):
            raise JSMBError("released B0 preflight task summary is malformed")
        task_id = str(summary.get("task_id"))
        report_path = root / f"{task_id}.json"
        if report_path.is_symlink() or not report_path.is_file():
            raise JSMBError(f"released B0 preflight report is missing for {task_id}")
        try:
            report_raw = report_path.read_bytes()
            report = json.loads(report_raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise JSMBError(f"released B0 preflight report is invalid for {task_id}") from exc
        if not isinstance(report, dict) or report_raw != (canonical_json(report) + "\n").encode("utf-8"):
            raise JSMBError(f"released B0 preflight report is not canonical for {task_id}")
        unsigned = {key: value for key, value in report.items() if key != "report_sha256"}
        report_hash = report.get("report_sha256")
        if (
            report.get("schema_version") != 1
            or report.get("version") != "jsmb-released-b0-preflight-v1"
            or report.get("task_id") != task_id
            or not isinstance(report_hash, str)
            or report_hash != stable_hash(unsigned)
            or summary.get("report_sha256") != report_hash
            or summary.get("status") != report.get("status")
            or report.get("datamaster_commit")
            != prereg.get("official_pins", {}).get("datamaster_commit")
            or report.get("training_started") is not False
            or report.get("private_score_accessed") is not False
            or report.get("network_accessed") is not False
        ):
            raise JSMBError(f"released B0 preflight report commitment changed for {task_id}")
        for name in ("public_manifest_sha256", "source_assembled_sha256"):
            value = report.get(name)
            if (
                not isinstance(value, str)
                or _SHA256_RE.fullmatch(value) is None
                or _is_placeholder_sha256(value)
            ):
                raise JSMBError(f"released B0 preflight lacks {name} for {task_id}")
        checks = report.get("checks")
        if not isinstance(checks, list):
            raise JSMBError(f"released B0 preflight checks are missing for {task_id}")
        check_index = {
            str(check.get("check_id")): check
            for check in checks
            if isinstance(check, Mapping)
        }
        if set(check_index) != required_checks or len(checks) != len(required_checks):
            raise JSMBError(f"released B0 preflight check coverage changed for {task_id}")
        for check_id in ("source_pin", "public_boundary", "public_layout"):
            if check_index[check_id].get("status") != "pass":
                raise JSMBError(
                    f"released B0 preflight identity/public boundary failed for {task_id}"
                )
        expected_status = (
            "censored"
            if any(check.get("status") == "censored" for check in check_index.values())
            else "ready"
        )
        if report.get("status") != expected_status:
            raise JSMBError(f"released B0 preflight status differs from checks for {task_id}")
        ready += expected_status == "ready"
        censored += expected_status == "censored"
    if index.get("ready") != ready or index.get("censored") != censored:
        raise JSMBError("released B0 preflight readiness totals changed")


def _run_key(record: Mapping[str, Any], label: str) -> tuple[str, str, int]:
    try:
        seed = record["agent_seed"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("non-integer seed")
        key = (str(record["task_id"]), str(record["arm"]), seed)
    except (KeyError, TypeError, ValueError) as exc:
        raise JSMBError(f"{label} record lacks task_id/arm/integer agent_seed") from exc
    return key


def _index_exact_coverage(
    records: Iterable[Mapping[str, Any]],
    expected: set[tuple[str, str, int]],
    label: str,
) -> dict[tuple[str, str, int], Mapping[str, Any]]:
    indexed: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for record in records:
        key = _run_key(record, label)
        if key in indexed:
            raise JSMBError(f"duplicate {label} record: {key}")
        indexed[key] = record
    if set(indexed) != expected:
        missing = sorted(expected - set(indexed))
        extra = sorted(set(indexed) - expected)
        raise JSMBError(f"{label} coverage mismatch; missing={missing[:5]} extra={extra[:5]}")
    return indexed


def _require_cost_fields(record: Mapping[str, Any], fields: Sequence[str], label: str) -> None:
    missing = set(fields) - set(record)
    if missing:
        raise JSMBError(f"{label} missing cost fields: {sorted(missing)}")
    for field in fields:
        value = record[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
            raise JSMBError(f"{label}.{field} must be finite and nonnegative")


def _verify_track_b_cells(rows: list[dict[str, Any]], prereg: Mapping[str, Any]) -> None:
    track_b = prereg.get("track_b", {})
    tasks = tuple(track_b.get("tasks", ()))
    data_states = tuple(track_b.get("data_states", ()))
    training_seeds = tuple(prereg.get("training_seeds", ()))
    expected_count = track_b.get("physical_fits")
    if len(rows) != expected_count:
        raise JSMBError(f"Track B cells require exactly {expected_count} physical fits, found {len(rows)}")
    seen_ids: set[str] = set()
    by_task: dict[str, list[dict[str, Any]]] = {task: [] for task in tasks}
    for row in rows:
        cell_id = row.get("cell_id")
        if not isinstance(cell_id, str) or not cell_id or cell_id in seen_ids:
            raise JSMBError("Track B cell_id must be nonempty and globally unique")
        seen_ids.add(cell_id)
        task = row.get("task_id")
        if task not in by_task:
            raise JSMBError(f"unexpected Track B task: {task}")
        if row.get("data_state") not in data_states or row.get("training_seed") not in training_seeds:
            raise JSMBError(f"Track B cell outside frozen data-state/training-seed frame: {cell_id}")
        if row.get("status") not in {"complete", "failed", "censored"}:
            raise JSMBError(f"invalid Track B cell status: {cell_id}")
        costs = row.get("costs")
        if not isinstance(costs, Mapping):
            raise JSMBError(f"Track B cell has no cost mapping: {cell_id}")
        _require_cost_fields(costs, _CELL_COST_FIELDS, f"Track B cell {cell_id}")
        if row.get("status") != "complete":
            if not row.get("failure_class") or not row.get("failure_message"):
                raise JSMBError(f"failed/censored Track B cell lacks failure evidence: {cell_id}")
        by_task[str(task)].append(row)
    for task, task_rows in by_task.items():
        model_states = {row.get("model_state") for row in task_rows}
        if None in model_states or len(model_states) != track_b.get("model_states"):
            raise JSMBError(f"Track B task {task} does not contain exactly five model states")
        expected = {
            (model_state, data_state, training_seed)
            for model_state in model_states
            for data_state in data_states
            for training_seed in training_seeds
        }
        actual = {(row["model_state"], row["data_state"], row["training_seed"]) for row in task_rows}
        if actual != expected or len(task_rows) != len(expected):
            raise JSMBError(f"Track B lattice coverage mismatch for task {task}")


def verify_source_decision(record: Mapping[str, Any]) -> None:
    required = {
        "source_id",
        "decision",
        "approved",
        "license_id",
        "overlap_audit_passed",
        "is_competition_rehost",
        "contains_test_labels",
    }
    missing = required - set(record)
    if missing:
        raise JSMBError(f"source decision missing fields: {sorted(missing)}")
    if record["decision"] not in {"discovered", "rejected", "failed", "admitted", "used", "abstained"}:
        raise JSMBError("invalid source decision")
    if record["decision"] in {"admitted", "used"}:
        if record["approved"] is not True:
            raise JSMBError("admitted/used source is not approved")
        if not isinstance(record["license_id"], str) or not record["license_id"].strip():
            raise JSMBError("admitted/used source has no licence")
        if record["overlap_audit_passed"] is not True:
            raise JSMBError("admitted/used source failed overlap audit")
        if record["is_competition_rehost"] is not False:
            raise JSMBError("competition rehosts are forbidden")
        if record["contains_test_labels"] is not False:
            raise JSMBError("sources containing test labels are forbidden")


def verify_failure_accounting(
    records: Iterable[Mapping[str, Any]],
    expected_keys: Iterable[tuple[str, str, int]],
) -> dict[str, int]:
    observed: dict[tuple[str, str, int], str] = {}
    counts = {"complete": 0, "failed": 0, "censored": 0}
    for record in records:
        try:
            raw_seed = record["agent_seed"]
            if isinstance(raw_seed, bool):
                raise ValueError("boolean seed")
            key = (str(record["task_id"]), str(record["arm"]), int(raw_seed))
            status = str(record["status"])
        except (KeyError, TypeError, ValueError) as exc:
            raise JSMBError("run accounting record lacks task_id/arm/agent_seed/status") from exc
        if status not in counts:
            raise JSMBError(f"invalid accounted status for {key}: {status}")
        if key in observed:
            raise JSMBError(f"duplicate denominator record: {key}")
        observed[key] = status
        counts[status] += 1
    expected = set(expected_keys)
    actual = set(observed)
    if expected != actual:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise JSMBError(f"denominator mismatch; missing={missing[:5]} extra={extra[:5]}")
    counts["total"] = len(observed)
    return counts


def _verify_protocol_hash_chain(base: Path) -> list[str]:
    """Verify protocol self-commitments and predecessor file references."""

    issues: list[str] = []
    protocol = base / "protocol"
    aliases = {
        "ledger_migration_receipt": protocol / "ledger_migration_v1.json",
    }
    for path in sorted(protocol.glob("*.json")):
        try:
            payload = _load_json(path)
        except JSMBError as exc:
            issues.append(str(exc))
            continue
        relative = path.relative_to(base).as_posix()
        for field in ("amendment_sha256", "receipt_sha256"):
            if field not in payload:
                continue
            expected = payload.get(field)
            committed = dict(payload)
            committed.pop(field, None)
            if (
                not isinstance(expected, str)
                or _SHA256_RE.fullmatch(expected) is None
                or stable_hash(committed) != expected
            ):
                issues.append(
                    f"protocol self-commitment mismatch: {relative}:{field}"
                )

        sources = payload.get("source_artifacts")
        if sources is None:
            continue
        if not isinstance(sources, Mapping):
            issues.append(f"protocol source_artifacts must be an object: {relative}")
            continue
        for key, expected in sources.items():
            if not isinstance(key, str) or not key.endswith("_file_sha256"):
                continue
            stem = key[: -len("_file_sha256")]
            candidate = aliases.get(stem)
            if candidate is None:
                exact = protocol / f"{stem}.json"
                candidates = [exact] if exact.is_file() else sorted(
                    protocol.glob(f"{stem}_*.json")
                )
                if len(candidates) != 1:
                    issues.append(
                        f"protocol source reference is unresolved: {relative}:{key}"
                    )
                    continue
                candidate = candidates[0]
            if (
                not isinstance(expected, str)
                or _SHA256_RE.fullmatch(expected) is None
                or not candidate.is_file()
                or sha256_file(candidate) != expected
            ):
                target = candidate.relative_to(base).as_posix()
                issues.append(
                    f"protocol source artifact hash mismatch: {relative}:{key}->{target}"
                )
    return issues


def _verify_protocol(base: Path) -> list[str]:
    issues: list[str] = []
    try:
        tasks = _load_json(base / "protocol" / "tasks.json")
        systems = _load_json(base / "protocol" / "systems.json")
        metrics = _load_json(base / "protocol" / "metrics.json")
        budgets = _load_json(base / "protocol" / "budgets.json")
        prereg = _load_json(base / "protocol" / "preregistration.json")
    except JSMBError as exc:
        return [str(exc)]
    task_ids = tuple(item.get("task_id") for item in tasks.get("tasks", []))
    if task_ids != EXPECTED_TASKS:
        issues.append("tasks.json does not contain the frozen ordered JSMB-8 frame")
    arms = tuple(item.get("arm") for item in systems.get("systems", []))
    if arms != EXPECTED_ARMS:
        issues.append("systems.json does not contain exactly B0/M/D/SEQ/JOINT")
    joint_rows = [row for row in systems.get("systems", []) if row.get("arm") == "JOINT"]
    if len(joint_rows) != 1 or any(
        joint_rows[0].get(key) != value
        for key, value in {
            "model_states": 5,
            "model_state_producer": "a_open",
            "anchor_candidate_id": "anchor",
            "data_states": 2,
            "released_b0_in_joint_lattice": False,
        }.items()
    ):
        issues.append("JOINT is not frozen as a five-A-open-by-two-data lattice")
    if tuple(prereg.get("agent_seeds", [])) != EXPECTED_AGENT_SEEDS:
        issues.append("preregistered agent seeds changed")
    if prereg.get("official_pins", {}).get("mle_bench_commit") != MLE_BENCH_COMMIT:
        issues.append("MLE-Bench grader commit is not pinned correctly")
    if prereg.get("track_a", {}).get("expected_closed_submissions") != 120:
        issues.append("Track A denominator is not frozen at 120")
    if metrics.get("primary", {}).get("co_primary_comparisons") != ["JOINT-M", "JOINT-SEQ"]:
        issues.append("co-primary comparisons changed")
    sarvam_budget = budgets.get("sarvam", {})
    if sarvam_budget.get("absolute_cap_inr") != 900:
        issues.append("Sarvam fail-closed cap changed")
    original_allocations = {
        "a_open": 240,
        "datamaster": 480,
        "priors_and_valuation": 120,
        "failure_reserve": 60,
    }
    current_allocations = {
        "a_open": 240,
        "datamaster": 497,
        "priors_and_valuation": 120,
        "failure_reserve": 43,
    }
    expected_draws = [
        {"amendment": "v1.3", "inr": 4},
        {"amendment": "v1.4", "inr": 4},
        {"amendment": "v1.5", "inr": 4},
        {"amendment": "v1.6", "inr": 5},
    ]
    if (
        sarvam_budget.get("original_allocations_inr") != original_allocations
        or sarvam_budget.get("allocations_inr") != current_allocations
        or sarvam_budget.get("failure_reserve_draws") != expected_draws
        or sum(current_allocations.values()) != 900
    ):
        issues.append("Sarvam amendment-aware allocation ledger changed")
    if budgets.get("workers", {}).get("maximum") != 3:
        issues.append("worker cap changed")
    dm_budget = budgets.get("datamaster_profile", {})
    if (
        dm_budget.get("maximum_sarvam_calls") != 16
        or dm_budget.get("paid_calls_per_completed_tree") != 4
        or dm_budget.get("mandatory_trees_from_D_and_SEQ") != 2
        or dm_budget.get("maximum_additional_joint_trees") != 2
        or dm_budget.get("successful_profile_paid_calls") != [8, 12, 16]
        or dm_budget.get("early_stopping_may_leave_budget_unspent") is not True
    ):
        issues.append("DataMaster budget is not frozen as an early-stopping maximum")
    issues.extend(_verify_protocol_hash_chain(base))
    return issues


def _manifest_paths(base: Path) -> set[str]:
    try:
        manifest = _load_json(base / "evidence" / "manifest.json")
    except JSMBError:
        return set()
    return {entry["path"] for entry in manifest.get("files", []) if isinstance(entry, dict) and isinstance(entry.get("path"), str)}


def _verify_complete_package(base: Path, artifact_files: Sequence[Path]) -> list[str]:
    """Validate the locked completion denominator and every required evidence class."""

    issues: list[str] = []
    try:
        tasks_payload = _load_json(base / "protocol" / "tasks.json")
        prereg = _load_json(base / "protocol" / "preregistration.json")
    except JSMBError as exc:
        return [f"complete protocol cannot be loaded: {exc}"]

    for task in tasks_payload.get("tasks", []):
        task_id = task.get("task_id", "<missing>")
        for field in ("rules_sha256", "public_split_sha256"):
            value = task.get(field)
            if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
                issues.append(f"complete task {task_id} has null or invalid {field}")
            elif _is_placeholder_sha256(value):
                issues.append(f"complete task {task_id} has placeholder {field}")

    required_paths = {
        "run_records": base / "results" / "run_records.jsonl",
        "private_scores": base / "results" / "private_scores.jsonl",
        "cells": base / "results" / "cells.jsonl",
        "costs": base / "results" / "costs.jsonl",
        "failures": base / "results" / "failures.jsonl",
        "closed_runs": base / "submissions" / "closed_runs.jsonl",
        "algorithms": base / "provenance" / "algorithms.jsonl",
        "data_states": base / "provenance" / "data_states.jsonl",
        "environment": base / "provenance" / "environment.json",
        "dependencies": base / "provenance" / "dependencies.json",
        "released_b0_preflight": base / "provenance" / "released_b0_preflight/index.json",
        "analysis": base / "results" / "analysis.json",
        "gate_evaluation": base / "results" / "gate_evaluation.json",
        "claims": base / "evidence" / "claims.jsonl",
    }
    for label, path in required_paths.items():
        if not path.is_file():
            issues.append(f"complete verification requires {path.relative_to(base).as_posix()} ({label})")

    expected = {
        (task, arm, seed)
        for task in EXPECTED_TASKS
        for arm in EXPECTED_ARMS
        for seed in EXPECTED_AGENT_SEEDS
    }
    run_index: dict[tuple[str, str, int], Mapping[str, Any]] | None = None
    run_ids: dict[str, tuple[str, str, int]] = {}
    execution_hashes: dict[str, str] | None = None
    if required_paths["environment"].is_file() and required_paths["dependencies"].is_file():
        try:
            execution_hashes = _verify_execution_snapshots(
                required_paths["environment"], required_paths["dependencies"], prereg
            )
        except JSMBError as exc:
            issues.append(f"invalid execution snapshot evidence: {exc}")
    if required_paths["released_b0_preflight"].is_file():
        try:
            _verify_released_b0_preflight(
                required_paths["released_b0_preflight"].parent, prereg
            )
        except JSMBError as exc:
            issues.append(f"invalid released B0 preflight evidence: {exc}")
    if required_paths["run_records"].is_file():
        try:
            rows = _read_canonical_jsonl(required_paths["run_records"], "Track A run records")
            verify_failure_accounting(rows, expected)
            run_index = _index_exact_coverage(rows, expected, "Track A run")
            for key, row in run_index.items():
                run_id = row.get("run_id")
                if not isinstance(run_id, str) or not run_id or run_id in run_ids:
                    raise JSMBError(f"Track A run_id must be nonempty and unique: {key}")
                run_ids[run_id] = key
            confirmatory = set(EXPECTED_TASKS) - {"spooky-author-identification"}
            successful_joint = sum(
                1
                for key, row in run_index.items()
                if key[0] in confirmatory and key[1] == "JOINT" and row["status"] == "complete"
            )
            if successful_joint < 20:
                raise JSMBError(f"JOINT autonomous-valid gate requires at least 20/21 runs, found {successful_joint}")
        except JSMBError as exc:
            issues.append(f"invalid Track A denominator: {exc}")

    if required_paths["closed_runs"].is_file() and run_index is not None:
        try:
            closed_runs = AppendOnlyJSONL(required_paths["closed_runs"], "closed_run").read()
            closed_index: dict[tuple[str, str, int], Any] = {}
            for closed in closed_runs:
                key = (closed.task_id, closed.arm, closed.agent_seed)
                if key in closed_index:
                    raise JSMBError(f"duplicate closed run: {key}")
                closed_index[key] = closed
            if set(closed_index) != expected:
                missing = sorted(expected - set(closed_index))
                extra = sorted(set(closed_index) - expected)
                raise JSMBError(f"closed-run coverage mismatch; missing={missing[:5]} extra={extra[:5]}")
            for key, closed in closed_index.items():
                if run_index[key].get("run_id") != closed.run_id:
                    raise JSMBError(f"closed-run ID disagrees with run record: {key}")
                if execution_hashes is not None and (
                    closed.environment_sha256 != execution_hashes["environment_sha256"]
                    or closed.dependencies_sha256 != execution_hashes["dependencies_sha256"]
                ):
                    raise JSMBError(
                        f"closed-run environment/dependency snapshot hash disagrees: {key}"
                    )
        except JSMBError as exc:
            issues.append(f"invalid closed-submission evidence: {exc}")

    algorithms: dict[str, Any] = {}
    data_states: dict[str, Any] = {}
    if required_paths["algorithms"].is_file():
        try:
            algorithm_records = AppendOnlyJSONL(required_paths["algorithms"], "algorithm_manifest").read()
            algorithms = {record.algorithm_id: record for record in algorithm_records}
            if len(algorithms) != len(algorithm_records):
                raise JSMBError("duplicate algorithm manifest IDs")
        except JSMBError as exc:
            issues.append(f"invalid generated-algorithm evidence: {exc}")
    if required_paths["data_states"].is_file():
        try:
            data_records = AppendOnlyJSONL(required_paths["data_states"], "data_state_manifest").read()
            data_states = {record.data_state_id: record for record in data_records}
            if len(data_states) != len(data_records):
                raise JSMBError("duplicate data-state manifest IDs")
        except JSMBError as exc:
            issues.append(f"invalid released-DataMaster evidence: {exc}")
    if run_index is not None and algorithms and data_states:
        try:
            for key, run in run_index.items():
                if key[1] != "JOINT" or run["status"] != "complete":
                    continue
                algorithm_id = run.get("algorithm_id")
                data_state_id = run.get("data_state_id")
                if algorithm_id not in algorithms or data_state_id not in data_states:
                    raise JSMBError(f"successful JOINT run lacks generated algorithm/DataMaster manifests: {key}")
                algorithm = algorithms[algorithm_id]
                data_state = data_states[data_state_id]
                if algorithm.task_id != key[0] or algorithm.agent_seed != key[2] or algorithm.producer_identity != "a_open":
                    raise JSMBError(f"JOINT algorithm identity mismatch: {key}")
                if (
                    data_state.task_id != key[0]
                    or data_state.agent_seed != key[2]
                    or data_state.producer_identity != "released_datamaster"
                    or data_state.algorithm_code_sha256 != algorithm.code_sha256
                ):
                    raise JSMBError(f"JOINT released-DataMaster identity/hash mismatch: {key}")
        except JSMBError as exc:
            issues.append(f"invalid JOINT integration evidence: {exc}")

    if required_paths["costs"].is_file():
        try:
            cost_rows = _read_canonical_jsonl(required_paths["costs"], "Track A cost ledger")
            cost_index = _index_exact_coverage(cost_rows, expected, "Track A cost")
            for key, row in cost_index.items():
                _require_cost_fields(row, _TRACK_A_COST_FIELDS, f"Track A cost {key}")
        except JSMBError as exc:
            issues.append(f"invalid Track A cost accounting: {exc}")

    if required_paths["failures"].is_file() and run_index is not None:
        try:
            failure_rows = _read_canonical_jsonl(
                required_paths["failures"],
                "Track A failure ledger",
                allow_empty=True,
            )
            failure_index: dict[tuple[str, str, int], Mapping[str, Any]] = {}
            for row in failure_rows:
                key = _run_key(row, "Track A failure")
                if key in failure_index:
                    raise JSMBError(f"duplicate Track A failure record: {key}")
                failure_index[key] = row
            expected_failures = {key for key, row in run_index.items() if row["status"] != "complete"}
            if set(failure_index) != expected_failures:
                missing = sorted(expected_failures - set(failure_index))
                extra = sorted(set(failure_index) - expected_failures)
                raise JSMBError(f"failure preservation mismatch; missing={missing[:5]} extra={extra[:5]}")
            for key, row in failure_index.items():
                if row.get("status") != run_index[key]["status"]:
                    raise JSMBError(f"failure status does not match run record: {key}")
                if not isinstance(row.get("failure_class"), str) or not row["failure_class"].strip():
                    raise JSMBError(f"failure class missing: {key}")
                if not isinstance(row.get("failure_message"), str) or not row["failure_message"].strip():
                    raise JSMBError(f"failure message missing: {key}")
        except JSMBError as exc:
            issues.append(f"invalid failure preservation: {exc}")

    if required_paths["cells"].is_file():
        try:
            cell_rows = _read_canonical_jsonl(required_paths["cells"], "Track B cell ledger")
            _verify_track_b_cells(cell_rows, prereg)
        except JSMBError as exc:
            issues.append(f"invalid Track B cell evidence: {exc}")

    if required_paths["private_scores"].is_file() and run_index is not None:
        try:
            grades = AppendOnlyJSONL(required_paths["private_scores"], "grade_record").read()
            if len(grades) != len(expected):
                raise JSMBError(f"private grade ledger requires 120 records, found {len(grades)}")
            grade_by_run = {grade.run_id: grade for grade in grades}
            if len(grade_by_run) != len(grades) or set(grade_by_run) != set(run_ids):
                raise JSMBError("private grade run IDs do not exactly cover the 120 Track A runs")
            for run_id, grade in grade_by_run.items():
                key = run_ids[run_id]
                run = run_index[key]
                if grade.task_id != key[0]:
                    raise JSMBError(f"private grade task mismatch for {run_id}")
                if grade.valid_submission and run["status"] != "complete":
                    raise JSMBError(f"private grade marks a failed/censored run valid: {run_id}")
        except JSMBError as exc:
            issues.append(f"invalid private-grade evidence: {exc}")

    gate_outcomes: dict[str, Mapping[str, Any]] | None = None
    gate_evaluation_sha256: str | None = None
    gate_evaluator_version: str | None = None
    if required_paths["gate_evaluation"].is_file():
        try:
            gate_payload = _load_json(required_paths["gate_evaluation"])
            if set(gate_payload) != {
                "schema_version",
                "gate_evaluator_version",
                "outcomes",
                "evaluation_sha256",
            } or gate_payload.get("schema_version") != 1:
                raise JSMBError("gate-evaluation fields changed")
            unsigned_gate_payload = {
                key: value
                for key, value in gate_payload.items()
                if key != "evaluation_sha256"
            }
            if stable_hash(unsigned_gate_payload) != gate_payload.get("evaluation_sha256"):
                raise JSMBError("gate-evaluation commitment changed")
            raw_outcomes = gate_payload.get("outcomes")
            if not isinstance(raw_outcomes, list):
                raise JSMBError("gate outcomes must be a list")
            gate_outcomes = {}
            for outcome in raw_outcomes:
                if not isinstance(outcome, Mapping) or set(outcome) != {
                    "gate",
                    "status",
                    "criterion",
                    "values",
                }:
                    raise JSMBError("gate outcome fields changed")
                gate = str(outcome["gate"])
                if gate in gate_outcomes or gate not in prereg.get("claim_gates", {}):
                    raise JSMBError(f"unknown or duplicate automatic gate outcome: {gate}")
                if outcome["status"] not in {"supported", "failed"}:
                    raise JSMBError(f"automatic gate is unresolved: {gate}")
                if outcome["criterion"] != prereg["claim_gates"][gate]:
                    raise JSMBError(f"automatic gate criterion changed: {gate}")
                if not isinstance(outcome["values"], Mapping):
                    raise JSMBError(f"automatic gate values are invalid: {gate}")
                gate_outcomes[gate] = outcome
            if set(gate_outcomes) != set(prereg.get("claim_gates", {})):
                raise JSMBError("automatic gate outcomes do not cover all preregistered gates")
            gate_evaluation_sha256 = str(gate_payload["evaluation_sha256"])
            gate_evaluator_version = str(gate_payload["gate_evaluator_version"])
        except JSMBError as exc:
            issues.append(f"invalid automatic gate evaluation: {exc}")

    if required_paths["claims"].is_file():
        try:
            claims = AppendOnlyJSONL(required_paths["claims"], "claim_record").read()
            required_gates = set(prereg.get("claim_gates", {}))
            resolved: dict[str, str] = {}
            for claim in claims:
                if claim.status == "pending":
                    raise JSMBError(f"pending claim remains at completion: {claim.claim_id}")
                gate = claim.values.get("gate")
                if gate is None:
                    continue
                if gate not in required_gates:
                    raise JSMBError(f"claim cites unknown gate: {gate}")
                if gate in resolved:
                    raise JSMBError(f"multiple claims resolve gate: {gate}")
                if claim.status not in {"supported", "failed"}:
                    raise JSMBError(f"gate claim is not resolved: {gate}")
                if gate_outcomes is None:
                    raise JSMBError("claim gates lack automatic gate evidence")
                automatic = gate_outcomes[str(gate)]
                if claim.status != automatic["status"]:
                    raise JSMBError(f"claim status contradicts automatic gate: {gate}")
                expected_values = {
                    "gate": gate,
                    **dict(automatic["values"]),
                    "gate_evaluator_version": gate_evaluator_version,
                    "gate_evaluation_sha256": gate_evaluation_sha256,
                }
                if dict(claim.values) != expected_values:
                    raise JSMBError(f"claim values contradict automatic gate: {gate}")
                expected_statement = (
                    f"{prereg['claim_gates'][gate]} — automatic verdict: {claim.status}"
                )
                if claim.statement != expected_statement:
                    raise JSMBError(f"claim statement contradicts automatic gate: {gate}")
                resolved[str(gate)] = claim.status
            if set(resolved) != required_gates:
                raise JSMBError(f"claim-gate coverage mismatch; missing={sorted(required_gates - set(resolved))}")
        except JSMBError as exc:
            issues.append(f"invalid completion claims: {exc}")

    placeholder_paths = list(artifact_files)
    if required_paths["claims"].is_file():
        placeholder_paths.append(required_paths["claims"])
    placeholder_paths.append(base / "protocol" / "tasks.json")
    for path in dict.fromkeys(placeholder_paths):
        if path.is_file():
            issues.extend(
                _scan_placeholders(
                    path,
                    allow_empty=path == required_paths["failures"],
                )
            )
    return issues


def verify_package(root: str | Path, *, require_complete: bool = False) -> EvidenceReport:
    base = Path(root).resolve()
    issues = _verify_protocol(base)
    evidence = verify_evidence_manifest(base)
    issues.extend(evidence.issues)
    declared = _manifest_paths(base)
    immutable_files = [base / "README.md", base / "__init__.py"]
    for directory in _IMMUTABLE_DIRS:
        current = base / directory
        if current.is_dir():
            immutable_files.extend(
                path
                for path in current.rglob("*")
                if path.is_file()
                and not path.name.startswith(".")
                and path.suffix != ".pyc"
                and "__pycache__" not in path.parts
            )
    for path in immutable_files:
        if path.is_file():
            relative = path.relative_to(base).as_posix()
            if relative not in declared:
                issues.append(f"immutable package file is absent from evidence manifest: {relative}")
    managed_files: list[Path] = []
    for directory in _MANAGED_DIRS:
        current = base / directory
        if current.is_dir():
            managed_files.extend(
                path for path in current.rglob("*") if path.is_file() and not path.name.startswith(".")
            )
    for path in managed_files:
        relative = path.relative_to(base).as_posix()
        issues.extend(_scan_artifact(path))
        if relative not in declared:
            issues.append(f"managed artifact is absent from evidence manifest: {relative}")
    evidence_dir = base / "evidence"
    if evidence_dir.is_dir():
        for path in evidence_dir.rglob("*"):
            if not path.is_file() or path.name.startswith(".") or path.name in {"manifest.json", "EVIDENCE_ROOT"}:
                continue
            issues.extend(_scan_artifact(path))
            relative = path.relative_to(base).as_posix()
            if relative not in declared:
                issues.append(f"evidence artifact is absent from evidence manifest: {relative}")

    source_path = base / "provenance" / "source_decisions.jsonl"
    if source_path.is_file():
        try:
            # Source decisions use canonical plain JSONL because they are catalog events,
            # not one of the seven content-addressed scientific record interfaces.
            for index, line in enumerate(source_path.read_text(encoding="utf-8").splitlines()):
                record = json.loads(line)
                if canonical_json(record) != line:
                    raise JSMBError(f"non-canonical source decision line {index + 1}")
                verify_source_decision(record)
        except (OSError, json.JSONDecodeError, JSMBError) as exc:
            issues.append(f"invalid source-decision ledger: {exc}")

    claims_path = base / "evidence" / "claims.jsonl"
    if claims_path.is_file():
        try:
            for claim in AppendOnlyJSONL(claims_path, "claim_record").read():
                for relative, digest in claim.artifact_hashes.items():
                    path = (base / relative).resolve()
                    if base not in path.parents or not path.is_file() or sha256_file(path) != digest:
                        raise JSMBError(f"claim {claim.claim_id} cites missing/mismatched artifact {relative}")
        except JSMBError as exc:
            issues.append(str(exc))

    if require_complete:
        issues.extend(_verify_complete_package(base, managed_files))
    return EvidenceReport(not issues, evidence.evidence_root, evidence.checked_files, tuple(dict.fromkeys(issues)))
