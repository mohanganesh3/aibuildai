#!/usr/bin/env python3
"""Acquire only the whitelisted public Kaggle train/test inputs after rule acceptance."""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.run_grid import atomic_write_bytes, atomic_write_json, sha256_bytes, sha256_file


TASKS: dict[str, dict[str, Any]] = {
    "spooky": {
        "competition": "spooky-author-identification",
        "target": Path("data/spooky"),
        "requests": {"train.zip": "train.csv", "test.zip": "test.csv"},
        "train_required": {"id", "text", "author"},
        "test_required": {"id", "text"},
        "train_not_null": {"id", "text", "author"},
        "test_not_null": {"id", "text"},
        "train_unique": {"id"},
        "test_unique": {"id"},
        "label_column": "author",
        "allowed_labels": {"EAP", "HPL", "MWS"},
        "cross_role_id_column": "id",
    },
    "insults": {
        "competition": "detecting-insults-in-social-commentary",
        "target": Path("data/insults"),
        "requests": {"train.csv": "train.csv", "test.csv": "test.csv"},
        "train_required": {"Insult", "Date", "Comment"},
        "test_required": {"Date", "Comment"},
        "train_not_null": {"Insult", "Comment"},
        "test_not_null": {"Comment"},
        "train_unique": set(),
        "test_unique": set(),
        "label_column": "Insult",
        "allowed_labels": {0, 1},
    },
}


class AcquisitionError(RuntimeError):
    pass


def sanitize_cli_error(value: str) -> str:
    """Remove credential-shaped strings before a subprocess error reaches logs."""
    value = re.sub(
        r"(?i)\b(?:KGAT|sk|hf)_[A-Za-z0-9_-]{8,}\b",
        "[REDACTED_TOKEN]",
        value,
    )
    value = re.sub(
        r"(?i)(?:api[-_ ]?(?:key|token)|authorization)\s*[:=]\s*\S+",
        "credential=[REDACTED]",
        value,
    )
    return value[:2000]


def safe_zip_member(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts


def read_requested_payload(download: Path, expected_csv: str) -> bytes:
    if not download.is_file():
        raise AcquisitionError(f"Kaggle did not produce expected file {download.name}")
    if not zipfile.is_zipfile(download):
        if download.name != expected_csv:
            raise AcquisitionError(f"unexpected raw download name {download.name}")
        return download.read_bytes()
    with zipfile.ZipFile(download) as archive:
        names = archive.namelist()
        if any(not safe_zip_member(name) for name in names):
            raise AcquisitionError("download archive contains an unsafe member path")
        matches = [name for name in names if PurePosixPath(name).name == expected_csv]
        if len(matches) != 1:
            raise AcquisitionError(
                f"archive must contain exactly one {expected_csv}, found {len(matches)}"
            )
        return archive.read(matches[0])


def validate_csv(
    payload: bytes,
    *,
    required_columns: set[str],
    role: str,
    not_null_columns: set[str] | None = None,
    unique_columns: set[str] | None = None,
    label_column: str | None = None,
    allowed_labels: set[Any] | None = None,
) -> dict[str, Any]:
    try:
        frame = pd.read_csv(io.BytesIO(payload))
    except Exception as exc:
        raise AcquisitionError(f"{role} source is not readable CSV") from exc
    missing = required_columns - set(frame.columns)
    if missing:
        raise AcquisitionError(f"{role} CSV missing columns: {sorted(missing)}")
    if frame.empty:
        raise AcquisitionError(f"{role} CSV is empty")
    not_null_columns = set(not_null_columns or set())
    unique_columns = set(unique_columns or set())
    for column in sorted(not_null_columns):
        if column not in frame or frame[column].isna().any():
            raise AcquisitionError(f"{role} CSV column {column!r} contains nulls")
    for column in sorted(unique_columns):
        if column not in frame or not frame[column].is_unique:
            raise AcquisitionError(f"{role} CSV column {column!r} is not unique")
    if label_column is not None and allowed_labels is not None:
        observed = set(frame[label_column].dropna().unique().tolist())
        if observed != set(allowed_labels):
            raise AcquisitionError(
                f"{role} CSV labels do not match frozen classes: "
                f"observed={sorted(map(str, observed))}"
            )
    return {
        "rows": int(len(frame)),
        "columns": list(map(str, frame.columns)),
        "null_counts": {
            str(column): int(frame[column].isna().sum()) for column in required_columns
        },
    }


def find_download(staging: Path, requested: str) -> Path:
    exact = staging / requested
    if exact.exists():
        return exact
    alternatives = sorted(staging.glob(f"{requested}*"))
    if len(alternatives) == 1:
        return alternatives[0]
    raise AcquisitionError(
        f"cannot identify download for {requested}; candidates={[path.name for path in alternatives]}"
    )


def acquire(task: str, kaggle: Path) -> dict[str, Any]:
    config = TASKS[task]
    target = config["target"]
    target.mkdir(parents=True, exist_ok=True)
    forbidden = {
        "test_with_solutions.csv",
        "imperium_verification_labels.csv",
        "imperium_verification_set.csv",
        "impermium_verification_labels.csv",
        "impermium_verification_set.csv",
    }
    if any((target / name).exists() for name in forbidden):
        raise AcquisitionError("forbidden solution/verification artifact exists in target")
    manifest_path = target / "source_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_identity = {
            "schema_version": 1,
            "task": task,
            "competition": config["competition"],
            "requested_files_only": list(config["requests"]),
            "explicitly_forbidden_files": sorted(forbidden),
        }
        if any(manifest.get(key) != value for key, value in expected_identity.items()):
            raise AcquisitionError("existing source manifest has incompatible acquisition identity")
        for role in ["train", "test"]:
            path = target / f"{role}.csv"
            expected = manifest.get("extracted", {}).get(role, {}).get("sha256")
            if not path.exists() or sha256_file(path) != expected:
                raise AcquisitionError("existing source manifest/files are inconsistent")
        print(f"[skip] {task}: existing train/test hashes match source_manifest.json")
        return manifest

    with tempfile.TemporaryDirectory(prefix=f".{task}-download-", dir=target) as temp:
        staging = Path(temp)
        downloads = {}
        extracted: dict[str, Any] = {}
        payloads: dict[str, bytes] = {}
        for requested, expected_csv in config["requests"].items():
            command = [
                str(kaggle),
                "competitions",
                "download",
                "-c",
                config["competition"],
                "-f",
                requested,
                "-p",
                str(staging),
                "--force",
            ]
            completed = subprocess.run(command, text=True, capture_output=True)
            if completed.returncode != 0:
                message = sanitize_cli_error(
                    (completed.stderr or completed.stdout).strip()
                )
                raise AcquisitionError(
                    f"Kaggle download failed for {config['competition']}/{requested}: {message}"
                )
            download = find_download(staging, requested)
            payload = read_requested_payload(download, expected_csv)
            role = "train" if expected_csv == "train.csv" else "test"
            required = config[f"{role}_required"]
            schema = validate_csv(
                payload,
                required_columns=required,
                role=role,
                not_null_columns=config.get(f"{role}_not_null"),
                unique_columns=config.get(f"{role}_unique"),
                label_column=config.get("label_column") if role == "train" else None,
                allowed_labels=config.get("allowed_labels") if role == "train" else None,
            )
            downloads[requested] = {
                "saved_name": download.name,
                "sha256": sha256_file(download),
                "bytes": download.stat().st_size,
            }
            extracted[role] = {
                "file": expected_csv,
                "sha256": sha256_bytes(payload),
                "bytes": len(payload),
                **schema,
            }
            payloads[role] = payload

        cross_role_id = config.get("cross_role_id_column")
        if cross_role_id:
            train_ids = set(
                pd.read_csv(io.BytesIO(payloads["train"]))[cross_role_id].astype(str)
            )
            test_ids = set(
                pd.read_csv(io.BytesIO(payloads["test"]))[cross_role_id].astype(str)
            )
            overlap = train_ids & test_ids
            if overlap:
                raise AcquisitionError(
                    f"train/test ID overlap detected ({len(overlap)} IDs)"
                )

        if any((target / name).exists() for name in forbidden):
            raise AcquisitionError("forbidden solution/verification artifact exists in target")
        # Publish canonical inputs only after every requested file and cross-file invariant passes.
        for role, payload in payloads.items():
            atomic_write_bytes(target / f"{role}.csv", payload)
        manifest = {
            "schema_version": 1,
            "task": task,
            "competition": config["competition"],
            "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "requested_files_only": list(config["requests"]),
            "explicitly_forbidden_files": sorted(forbidden),
            "downloads": downloads,
            "extracted": extracted,
        }
        atomic_write_json(manifest_path, manifest)
        print(
            f"[done] {task}: train={extracted['train']['rows']} rows, "
            f"test={extracted['test']['rows']} rows"
        )
        return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["spooky", "insults", "all"], default="all")
    parser.add_argument("--kaggle", type=Path, default=Path(".venv/bin/kaggle"))
    args = parser.parse_args()
    kaggle = args.kaggle.resolve(strict=True)
    selected = list(TASKS) if args.task == "all" else [args.task]
    for task in selected:
        acquire(task, kaggle)


if __name__ == "__main__":
    main()
