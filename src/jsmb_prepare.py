#!/usr/bin/env python3
"""Secret-safe, all-or-observable acquisition and preparation for JSMB-8.

This command is intentionally Mac-side.  It asks the Kaggle CLI for exactly
one competition archive per locked task, delegates split construction to the
pinned MLE-Bench boundary, exports only ``prepared/public``, and freezes the
public hashes into the JSMB evidence package.  Kaggle credentials are accepted
only through the subprocess environment and neither subprocess output nor
exception messages are copied into status records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from benchmarks.jsmb_v1.jsmb import TaskSpec

from .jsmb_mlebench import (
    JSMB_TASKS,
    PINNED_MLEBENCH_COMMIT,
    atomic_write_json,
    export_public_task,
    file_digest,
    prepare_from_archive,
)
from .jsmb_protocol import materialize_public_task


SCHEMA_VERSION = 1
SHA256_RE = re.compile(r"[0-9a-f]{64}")
RULE_ACCEPTANCE_MARKERS = (
    "must accept this competition",
    "must accept the competition",
    "accept this competition's rules",
    "accept the competition rules",
    "accept competition rules",
    "competition rules before",
)


class PreparationOrchestratorError(RuntimeError):
    """A local protocol or materialization invariant was violated."""


PrepareFn = Callable[..., Mapping[str, Any]]
ExportFn = Callable[..., Mapping[str, Any]]
MaterializeFn = Callable[..., Mapping[str, Any]]


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: Any, field: str) -> str:
    candidate = str(value)
    if not SHA256_RE.fullmatch(candidate):
        raise PreparationOrchestratorError(f"{field} is not a SHA-256 digest")
    return candidate


def classify_kaggle_failure(stdout: str, stderr: str) -> str:
    """Map untrusted Kaggle output to one static, non-sensitive error code."""

    normalized = f"{stdout}\n{stderr}".casefold()
    if any(marker in normalized for marker in RULE_ACCEPTANCE_MARKERS):
        return "blocked_rules_acceptance_required"
    return "download_failed"


def kaggle_credentials_present(environment: Mapping[str, str]) -> bool:
    """Require an environment token (or the legacy environment pair)."""

    token = str(environment.get("KAGGLE_API_TOKEN", "")).strip()
    legacy_user = str(environment.get("KAGGLE_USERNAME", "")).strip()
    legacy_key = str(environment.get("KAGGLE_KEY", "")).strip()
    return bool(token or (legacy_user and legacy_key))


def _kaggle_subprocess_environment(
    environment: Mapping[str, str],
) -> dict[str, str]:
    """Pass Kaggle credentials without forwarding unrelated API secrets."""

    approved_credentials = {"KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"}
    secret_name = re.compile(
        r"(?i)(api[_-]?key|token|secret|password|credential|authorization)"
    )
    sanitized: dict[str, str] = {}
    for raw_name, raw_value in environment.items():
        name, value = str(raw_name), str(raw_value)
        if name in approved_credentials or not secret_name.search(name):
            sanitized[name] = value
    return sanitized


def _task_protocol_row(package_root: Path, task_id: str) -> Mapping[str, Any]:
    path = Path(package_root) / "protocol" / "tasks.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreparationOrchestratorError("JSMB task protocol is unreadable") from exc
    rows = payload.get("tasks") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list):
        raise PreparationOrchestratorError("JSMB task protocol has no task list")
    matches = [row for row in rows if row.get("task_id") == task_id]
    if len(matches) != 1:
        raise PreparationOrchestratorError("locked task must occur exactly once")
    return matches[0]


def _task_budget(package_root: Path) -> Mapping[str, Any]:
    path = Path(package_root) / "protocol" / "budgets.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {
            "wall_seconds": payload["track_a"]["wall_seconds_per_system_task_seed"],
            "cpu_threads": payload["workers"]["cpu_threads_each"],
            "memory_gb": payload["workers"]["memory_gb_each"],
        }
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise PreparationOrchestratorError("JSMB resource budget is unreadable") from exc


def materialize_typed_task_spec(
    *,
    package_root: Path,
    task_id: str,
    public_split_sha256: str,
    rules_sha256: str,
) -> TaskSpec:
    """Persist the immutable Track-A TaskSpec after public hash freezing."""

    if task_id not in JSMB_TASKS:
        raise PreparationOrchestratorError(f"task is outside locked JSMB-8: {task_id}")
    row = _task_protocol_row(package_root, task_id)
    task = TaskSpec.create(
        task_id=task_id,
        competition=task_id,
        modality=str(row["modality"]),
        metric_name=str(row["metric_name"]),
        metric_direction=str(row["metric_direction"]),
        submission_schema=dict(row["submission_schema"]),
        public_split_sha256=_require_sha256(
            public_split_sha256, "public_split_sha256"
        ),
        rules_sha256=_require_sha256(rules_sha256, "rules_sha256"),
        resource_budget=_task_budget(package_root),
        grader_commit=PINNED_MLEBENCH_COMMIT,
        development_overlap=bool(row.get("development_overlap", False)),
    )
    destination = (
        Path(package_root)
        / "provenance"
        / "task_specs"
        / f"{task_id}.json"
    )
    payload = task.to_dict()
    if destination.is_symlink():
        raise PreparationOrchestratorError("typed TaskSpec destination is a symlink")
    if destination.exists():
        try:
            existing = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PreparationOrchestratorError("existing typed TaskSpec is corrupt") from exc
        if existing != payload:
            raise PreparationOrchestratorError("existing typed TaskSpec conflicts")
    else:
        atomic_write_json(destination, payload)
    return task


def _download_one_archive(
    *,
    task_id: str,
    destination: Path,
    kaggle_executable: str,
    environment: Mapping[str, str],
    timeout_seconds: int,
) -> tuple[Path | None, str | None, int]:
    command = [
        kaggle_executable,
        "competitions",
        "download",
        "-c",
        task_id,
        "-p",
        str(destination),
        "--force",
        "--quiet",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=_kaggle_subprocess_environment(environment),
            timeout=timeout_seconds,
        )
    except FileNotFoundError:
        return None, "kaggle_cli_missing", 0
    except subprocess.TimeoutExpired:
        return None, "download_timeout", 0
    except OSError:
        return None, "download_failed", 0
    if completed.returncode != 0:
        return (
            None,
            classify_kaggle_failure(completed.stdout, completed.stderr),
            0,
        )

    try:
        entries = list(destination.iterdir())
    except OSError:
        return None, "download_artifact_unreadable", 0
    archives = [
        path
        for path in entries
        if path.is_file() and not path.is_symlink() and path.suffix.casefold() == ".zip"
    ]
    if len(entries) != 1 or len(archives) != 1:
        return None, "archive_cardinality_violation", len(archives)
    return archives[0], None, 1


def _record(task_id: str, **fields: Any) -> dict[str, Any]:
    payload = {"task_id": task_id, **fields}
    payload["record_sha256"] = _stable_hash(payload)
    return payload


def _remove_raw_archive(path: Path) -> bool:
    """Best-effort cleanup whose result, not its exception text, is recorded."""

    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    return not path.exists()


def prepare_jsmb8(
    *,
    reference_dir: Path,
    private_data_dir: Path,
    public_export_root: Path,
    package_root: Path,
    raw_workspace: Path,
    status_path: Path | None = None,
    kaggle_executable: str = "kaggle",
    kaggle_environment: Mapping[str, str] | None = None,
    download_timeout_seconds: int = 900,
    prepare_fn: PrepareFn = prepare_from_archive,
    export_fn: ExportFn = export_public_task,
    materialize_fn: MaterializeFn = materialize_public_task,
    now: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Attempt every locked task once and retain a status row for every task."""

    if download_timeout_seconds <= 0:
        raise PreparationOrchestratorError("download timeout must be positive")
    if tuple(JSMB_TASKS) != (
        "aerial-cactus-identification",
        "denoising-dirty-documents",
        "jigsaw-toxic-comment-classification-challenge",
        "leaf-classification",
        "nomad2018-predict-transparent-conductors",
        "spooky-author-identification",
        "text-normalization-challenge-english-language",
        "text-normalization-challenge-russian-language",
    ):
        raise PreparationOrchestratorError("locked JSMB-8 frame drifted")

    environment = dict(os.environ if kaggle_environment is None else kaggle_environment)
    if status_path is not None:
        try:
            Path(status_path).resolve().relative_to(Path(package_root).resolve())
        except ValueError:
            pass
        else:
            raise PreparationOrchestratorError(
                "preparation status must be outside the evidence package until finalization"
            )
    raw_workspace = Path(raw_workspace)
    raw_workspace.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    started_at = int(now())

    if not kaggle_credentials_present(environment):
        records = [
            _record(
                task_id,
                status="blocked_missing_kaggle_credentials",
                failed_stage="download",
                download_request_count=0,
                observed_archive_count=0,
                raw_archive_deleted=True,
                private_score_accessed=False,
            )
            for task_id in JSMB_TASKS
        ]
    else:
        for task_id in JSMB_TASKS:
            with tempfile.TemporaryDirectory(
                prefix=f"{task_id}-", dir=raw_workspace
            ) as temporary:
                download_dir = Path(temporary)
                archive, download_error, archive_count = _download_one_archive(
                    task_id=task_id,
                    destination=download_dir,
                    kaggle_executable=kaggle_executable,
                    environment=environment,
                    timeout_seconds=download_timeout_seconds,
                )
                if download_error is not None or archive is None:
                    records.append(
                        _record(
                            task_id,
                            status=download_error,
                            failed_stage="download",
                            download_request_count=1,
                            observed_archive_count=archive_count,
                            raw_archive_deleted=True,
                            private_score_accessed=False,
                        )
                    )
                    continue

                archive_sha256 = file_digest(archive)
                try:
                    prepare_fn(
                        reference_dir=Path(reference_dir),
                        data_dir=Path(private_data_dir),
                        task_id=task_id,
                        archive=archive,
                    )
                except Exception:  # Deliberately do not serialize untrusted exception text.
                    raw_deleted = _remove_raw_archive(archive)
                    records.append(
                        _record(
                            task_id,
                            status="preparation_failed",
                            failed_stage="prepare",
                            download_request_count=1,
                            observed_archive_count=1,
                            archive_sha256=archive_sha256,
                            raw_archive_deleted=raw_deleted,
                            private_score_accessed=False,
                        )
                    )
                    continue

                if not _remove_raw_archive(archive):
                    records.append(
                        _record(
                            task_id,
                            status="archive_cleanup_failed",
                            failed_stage="cleanup",
                            download_request_count=1,
                            observed_archive_count=1,
                            archive_sha256=archive_sha256,
                            raw_archive_deleted=False,
                            private_score_accessed=False,
                        )
                    )
                    continue

                try:
                    exported = export_fn(
                        data_dir=Path(private_data_dir),
                        task_id=task_id,
                        export_root=Path(public_export_root),
                    )
                    if exported.get("contains_private_labels") is not False:
                        raise PreparationOrchestratorError(
                            "public export did not prove private-label exclusion"
                        )
                    first_materialization = materialize_fn(
                        package_root=Path(package_root),
                        data_root=Path(public_export_root),
                        task_id=task_id,
                    )
                    public_sha = _require_sha256(
                        first_materialization.get("public_split_sha256"),
                        "public_split_sha256",
                    )
                    rules_sha = _require_sha256(
                        first_materialization.get("rules_sha256"), "rules_sha256"
                    )
                    task_manifest_sha = _require_sha256(
                        first_materialization.get("task_manifest_sha256"),
                        "task_manifest_sha256",
                    )
                    task_spec = materialize_typed_task_spec(
                        package_root=Path(package_root),
                        task_id=task_id,
                        public_split_sha256=public_sha,
                        rules_sha256=rules_sha,
                    )
                    # Rebuild the package root after adding the typed TaskSpec.
                    final_materialization = materialize_fn(
                        package_root=Path(package_root),
                        data_root=Path(public_export_root),
                        task_id=task_id,
                    )
                    if (
                        final_materialization.get("public_split_sha256") != public_sha
                        or final_materialization.get("rules_sha256") != rules_sha
                    ):
                        raise PreparationOrchestratorError(
                            "public hashes changed during TaskSpec materialization"
                        )
                    evidence_root = _require_sha256(
                        final_materialization.get("evidence_root"), "evidence_root"
                    )
                    export_tree = _require_sha256(
                        exported.get("public_tree_sha256"),
                        "export_public_tree_sha256",
                    )
                except Exception:  # Keep status secret-safe and continue the locked frame.
                    records.append(
                        _record(
                            task_id,
                            status="public_materialization_failed",
                            failed_stage="public_materialization",
                            download_request_count=1,
                            observed_archive_count=1,
                            archive_sha256=archive_sha256,
                            raw_archive_deleted=True,
                            private_score_accessed=False,
                        )
                    )
                    continue

                records.append(
                    _record(
                        task_id,
                        status="prepared",
                        failed_stage=None,
                        download_request_count=1,
                        observed_archive_count=1,
                        archive_sha256=archive_sha256,
                        raw_archive_deleted=True,
                        public_export_only=True,
                        contains_private_labels=False,
                        export_public_tree_sha256=export_tree,
                        public_split_sha256=public_sha,
                        rules_sha256=rules_sha,
                        task_manifest_sha256=task_manifest_sha,
                        task_spec_id=task_spec.spec_id,
                        evidence_root=evidence_root,
                        private_score_accessed=False,
                    )
                )

    counts: dict[str, int] = {}
    for record in records:
        status = str(record["status"])
        counts[status] = counts.get(status, 0) + 1
    payload = {
        "schema_version": SCHEMA_VERSION,
        "role": "jsmb8_kaggle_preparation_status",
        "started_at_unix": started_at,
        "completed_at_unix": int(now()),
        "task_frame": list(JSMB_TASKS),
        "task_count": len(records),
        "counts": dict(sorted(counts.items())),
        "complete": len(records) == len(JSMB_TASKS)
        and all(record["status"] == "prepared" for record in records),
        "credential_transport": "subprocess_environment_only",
        "credential_values_recorded": False,
        "private_score_accessed": False,
        "tasks": records,
    }
    payload["status_sha256"] = _stable_hash(payload)
    if status_path is not None:
        atomic_write_json(Path(status_path), payload)
    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--private-data-dir", type=Path, required=True)
    parser.add_argument("--public-export-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, default=Path("benchmarks/jsmb_v1"))
    parser.add_argument("--raw-workspace", type=Path, required=True)
    parser.add_argument("--status-json", type=Path, required=True)
    parser.add_argument("--kaggle-executable", default="kaggle")
    parser.add_argument("--download-timeout-seconds", type=int, default=900)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    status = prepare_jsmb8(
        reference_dir=args.reference_dir,
        private_data_dir=args.private_data_dir,
        public_export_root=args.public_export_root,
        package_root=args.package_root,
        raw_workspace=args.raw_workspace,
        status_path=args.status_json,
        kaggle_executable=args.kaggle_executable,
        download_timeout_seconds=args.download_timeout_seconds,
    )
    print(json.dumps(status, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0 if status["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
