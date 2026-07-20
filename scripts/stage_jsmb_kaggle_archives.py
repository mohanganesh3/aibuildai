#!/usr/bin/env python3
"""Durably stage the locked JSMB-8 Kaggle archives without extracting them.

The official Kaggle CLI is always launched through ``run_with_private_env.py``.
CLI output is discarded; the event log contains only bounded status codes and
content hashes, never credentials or server error bodies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TASKS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    "spooky-author-identification",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)


def canonical(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_once(path: Path, value: Any) -> None:
    payload = canonical(value)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def replace(path: Path, value: Any) -> None:
    payload = canonical(value)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def append_event(path: Path, value: Any) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "ab") as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", required=True, type=Path)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--kaggle-python", required=True, type=Path)
    args = parser.parse_args()

    root = args.stage_root.absolute()
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    event_log = root / "status.jsonl"
    heartbeat = root / "heartbeat.json"
    started = utc_now()
    write_once(root / "pid.json", {"pid": os.getpid(), "started_at": started})
    records: list[dict[str, Any]] = []

    wrapper = args.project_root / "scripts" / "run_with_private_env.py"
    kaggle = args.kaggle_python.parent / "kaggle"
    prefix = [
        str(args.kaggle_python),
        str(wrapper),
        "--env-file",
        str(args.env_file),
        "--allow",
        "KAGGLE_API_TOKEN",
        "--require",
        "KAGGLE_API_TOKEN",
        "--",
        str(kaggle),
    ]

    for index, task_id in enumerate(TASKS, 1):
        replace(
            heartbeat,
            {
                "pid": os.getpid(),
                "task_id": task_id,
                "task_index": index,
                "task_count": len(TASKS),
                "state": "checking_rules",
                "updated_at": utc_now(),
            },
        )
        try:
            check = subprocess.run(
                prefix + ["competitions", "files", task_id, "--format", "json"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired:
            check = None
        if check is None or check.returncode != 0:
            row = {"task_id": task_id, "status": "rules_or_access_failed"}
            records.append(row)
            append_event(event_log, row)
            continue

        task_root = root / task_id
        task_root.mkdir(mode=0o700)
        replace(
            heartbeat,
            {
                "pid": os.getpid(),
                "task_id": task_id,
                "task_index": index,
                "task_count": len(TASKS),
                "state": "downloading_archive",
                "updated_at": utc_now(),
            },
        )
        try:
            download = subprocess.run(
                prefix
                + ["competitions", "download", task_id, "--path", str(task_root), "--quiet"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=7200,
                check=False,
            )
        except subprocess.TimeoutExpired:
            download = None

        files = sorted(path for path in task_root.iterdir() if path.is_file())
        if (
            download is None
            or download.returncode != 0
            or not files
            or any(path.suffix.casefold() != ".zip" for path in files)
        ):
            row = {"task_id": task_id, "status": "download_failed"}
        else:
            manifests = [
                {
                    "name": path.name,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in files
            ]
            for path in files:
                os.chmod(path, 0o400)
            row = {
                "task_id": task_id,
                "status": "downloaded_archive_only",
                "files": manifests,
            }
        records.append(row)
        append_event(event_log, row)

    success = all(row["status"] == "downloaded_archive_only" for row in records)
    exit_code = 0 if success else 2
    receipt = {
        "schema_version": 1,
        "role": "jsmb8_kaggle_archive_stage",
        "tasks": records,
        "task_count": len(TASKS),
        "downloaded_count": sum(
            row["status"] == "downloaded_archive_only" for row in records
        ),
        "extracted": False,
        "private_data_copied_to_gpu": False,
        "started_at": started,
        "finished_at": utc_now(),
        "event_log_sha256": sha256_file(event_log),
        "exit_code": exit_code,
    }
    write_once(root / "receipt.json", receipt)
    write_once(root / "exit.json", {"exit_code": exit_code, "finished_at": receipt["finished_at"]})
    replace(
        heartbeat,
        {
            "pid": os.getpid(),
            "state": "complete" if success else "complete_with_failures",
            "updated_at": receipt["finished_at"],
        },
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
