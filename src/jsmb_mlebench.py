#!/usr/bin/env python3
"""Mac-only preparation and one-shot grading for JSMB-8.

The private directory produced here must never be copied to the GPU host.  Raw
Kaggle archives are downloaded separately because the current Kaggle token
format requires a newer client than pinned MLE-Bench v1.  Preparation and
grading themselves use the pinned official MLE-Bench code unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml


PINNED_MLEBENCH_COMMIT = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"
JSMB_TASKS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    "spooky-author-identification",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)
FORBIDDEN_EXPORT_NAMES = {
    ".env",
    "answers.csv",
    "gold_submission.csv",
    "private",
    "solution.csv",
}


class MLEBenchIsolationError(RuntimeError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_hashes(root: Path) -> dict[str, str]:
    root = Path(root).resolve()
    return {
        path.relative_to(root).as_posix(): file_digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def stable_tree_root(hashes: Mapping[str, str]) -> str:
    payload = "".join(f"{path}\0{digest}\n" for path, digest in sorted(hashes.items()))
    return hashlib.sha256(payload.encode()).hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(canonical_json(dict(payload)) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_reference(reference_dir: Path) -> dict[str, str]:
    reference = Path(reference_dir).resolve()
    completed = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0:
        raise MLEBenchIsolationError("official MLE-Bench reference is not a Git checkout")
    commit = completed.stdout.strip()
    if commit != PINNED_MLEBENCH_COMMIT:
        raise MLEBenchIsolationError(
            f"MLE-Bench commit drift: expected={PINNED_MLEBENCH_COMMIT} actual={commit}"
        )
    required = [reference / "mlebench/data.py", reference / "mlebench/grade.py"]
    for path in required:
        if not path.is_file():
            raise MLEBenchIsolationError(f"missing official MLE-Bench file: {path}")
    return {
        "commit": commit,
        "data_py_sha256": file_digest(required[0]),
        "grade_py_sha256": file_digest(required[1]),
    }


def _load_official(reference_dir: Path, data_dir: Path):
    reference = Path(reference_dir).resolve()
    if str(reference) not in sys.path:
        sys.path.insert(0, str(reference))
    from mlebench.registry import registry  # type: ignore

    return registry.set_data_dir(Path(data_dir).resolve())


def _official_checksums(reference_dir: Path, task_id: str) -> dict[str, Any]:
    path = Path(reference_dir) / "mlebench/competitions" / task_id / "checksums.yaml"
    if not path.is_file():
        raise MLEBenchIsolationError(f"official checksums missing for {task_id}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise MLEBenchIsolationError("official checksum file is invalid")
    return loaded


def prepare_from_archive(
    *, reference_dir: Path, data_dir: Path, task_id: str, archive: Path
) -> dict[str, Any]:
    """Prepare one task on the Mac using the official preparer and checksums."""

    if task_id not in JSMB_TASKS:
        raise MLEBenchIsolationError(f"task is outside JSMB-8: {task_id}")
    reference_record = validate_reference(reference_dir)
    archive = Path(archive).resolve()
    if not archive.is_file() or archive.suffix.lower() != ".zip":
        raise MLEBenchIsolationError("a single Kaggle competition zip is required")
    expected = _official_checksums(reference_dir, task_id)
    actual_md5 = file_digest(archive, "md5")
    if actual_md5 != expected.get("zip"):
        raise MLEBenchIsolationError(
            f"raw archive checksum mismatch: expected={expected.get('zip')} actual={actual_md5}"
        )

    registry = _load_official(reference_dir, data_dir)
    competition = registry.get_competition(task_id)
    task_root = Path(data_dir).resolve() / task_id
    raw = competition.raw_dir
    prepared = task_root / "prepared"
    if prepared.exists():
        shutil.rmtree(prepared)
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    competition.public_dir.mkdir(parents=True)
    competition.private_dir.mkdir(parents=True)

    from mlebench.data import generate_checksums  # type: ignore
    from mlebench.utils import extract  # type: ignore

    extract(archive, raw, recursive=False)
    competition.prepare_fn(
        raw=raw,
        public=competition.public_dir,
        private=competition.private_dir,
    )
    (competition.public_dir / "description.md").write_text(
        competition.description, encoding="utf-8"
    )

    actual_public = generate_checksums(competition.public_dir)
    actual_private = generate_checksums(competition.private_dir)
    if actual_public != expected.get("public"):
        raise MLEBenchIsolationError(
            "official public prepared checksums do not match the pinned benchmark"
        )
    if actual_private != expected.get("private"):
        raise MLEBenchIsolationError(
            "official private prepared checksums do not match the pinned benchmark"
        )

    public_hashes = tree_hashes(competition.public_dir)
    private_hashes = tree_hashes(competition.private_dir)
    manifest = {
        "schema_version": 1,
        "role": "mac_private_split_manifest",
        "task_id": task_id,
        "reference": reference_record,
        "archive_md5": actual_md5,
        "archive_sha256": file_digest(archive),
        "public_file_count": len(public_hashes),
        "public_tree_sha256": stable_tree_root(public_hashes),
        "private_file_count": len(private_hashes),
        "private_tree_sha256": stable_tree_root(private_hashes),
        "private_host_only": True,
        "prepared_at_unix": int(time.time()),
    }
    manifest["manifest_sha256"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
    atomic_write_json(prepared / "split_manifest.private.json", manifest)
    shutil.rmtree(raw)
    archive.unlink()
    return manifest


def assert_public_export_safe(root: Path) -> None:
    root = Path(root).resolve()
    for path in root.rglob("*"):
        lowered = {part.casefold() for part in path.relative_to(root).parts}
        if lowered & FORBIDDEN_EXPORT_NAMES:
            raise MLEBenchIsolationError(f"forbidden private artifact in public export: {path}")
        if path.is_symlink():
            raise MLEBenchIsolationError(f"symlinks are forbidden in public export: {path}")


def export_public_task(
    *, data_dir: Path, task_id: str, export_root: Path
) -> dict[str, Any]:
    if task_id not in JSMB_TASKS:
        raise MLEBenchIsolationError(f"task is outside JSMB-8: {task_id}")
    source = Path(data_dir).resolve() / task_id / "prepared/public"
    private = Path(data_dir).resolve() / task_id / "prepared/private"
    if not source.is_dir() or not private.is_dir():
        raise MLEBenchIsolationError("both public and private prepared roots must exist on the Mac")
    destination = Path(export_root).resolve() / task_id / "prepared/public"
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, symlinks=False)
    assert_public_export_safe(destination.parent.parent)
    hashes = tree_hashes(destination)
    manifest = {
        "schema_version": 1,
        "role": "gpu_public_export_manifest",
        "task_id": task_id,
        "public_file_count": len(hashes),
        "public_tree_sha256": stable_tree_root(hashes),
        "files": hashes,
        "contains_private_labels": False,
    }
    manifest["manifest_sha256"] = hashlib.sha256(canonical_json(manifest).encode()).hexdigest()
    atomic_write_json(destination.parent / "public_export_manifest.json", manifest)
    return manifest


def append_hash_chained_record(path: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = "0" * 64
    if path.exists():
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            previous_record = json.loads(lines[-1])
            previous = str(previous_record["record_sha256"])
    payload = {**dict(record), "previous_sha256": previous}
    payload["record_sha256"] = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(payload) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return payload


def grade_closed_submission(
    *,
    reference_dir: Path,
    data_dir: Path,
    task_id: str,
    run_id: str,
    closed_manifest: Path,
    submission: Path,
    ledger: Path,
) -> dict[str, Any]:
    """Grade once after checking closure and reject duplicate run IDs."""

    validate_reference(reference_dir)
    if task_id not in JSMB_TASKS:
        raise MLEBenchIsolationError(f"task is outside JSMB-8: {task_id}")
    closed = json.loads(Path(closed_manifest).read_text(encoding="utf-8"))
    if closed.get("status") != "closed":
        raise MLEBenchIsolationError("submission manifest is not closed")
    actual_submission_sha = file_digest(submission)
    if closed.get("submission_sha256") != actual_submission_sha:
        raise MLEBenchIsolationError("closed submission hash mismatch")
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("run_id") == run_id:
                raise MLEBenchIsolationError(f"run was already graded: {run_id}")

    registry = _load_official(reference_dir, data_dir)
    competition = registry.get_competition(task_id)
    from mlebench.grade import grade_csv  # type: ignore

    report = grade_csv(Path(submission), competition).to_dict()
    record = {
        "schema_version": 1,
        "role": "one_shot_private_grade",
        "task_id": task_id,
        "run_id": run_id,
        "closed_manifest_sha256": file_digest(closed_manifest),
        "submission_sha256": actual_submission_sha,
        "graded_at_unix": int(time.time()),
        "report": report,
        "feedback_returned_to_agent": False,
    }
    return append_hash_chained_record(ledger, record)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-from-archive")
    prepare.add_argument("--reference-dir", type=Path, required=True)
    prepare.add_argument("--data-dir", type=Path, required=True)
    prepare.add_argument("--task-id", choices=JSMB_TASKS, required=True)
    prepare.add_argument("--archive", type=Path, required=True)
    export = sub.add_parser("export-public")
    export.add_argument("--data-dir", type=Path, required=True)
    export.add_argument("--task-id", choices=JSMB_TASKS, required=True)
    export.add_argument("--export-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.command == "prepare-from-archive":
        manifest = prepare_from_archive(
            reference_dir=args.reference_dir,
            data_dir=args.data_dir,
            task_id=args.task_id,
            archive=args.archive,
        )
    else:
        manifest = export_public_task(
            data_dir=args.data_dir, task_id=args.task_id, export_root=args.export_root
        )
    print(canonical_json(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
