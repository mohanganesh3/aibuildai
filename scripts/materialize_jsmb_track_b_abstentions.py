#!/usr/bin/env python3
"""Materialize the frozen Track-B external states as explicit abstentions.

Every candidate investigated for v1 failed at least one prespecified source
gate.  This builder writes canonical, write-once artifacts so the 480-cell
matrix can represent that negative discovery result without fabricating rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.jsmb_track_b import canonical_json, stable_hash
from src.jsmb_track_b_production import EXTERNAL_STATES, external_artifact_record
from src.jsmb_track_b_runner import LOCKED_TASKS


SCHEMA_VERSION = 1
MANIFEST_NAME = "abstention_manifest.json"
STATES = EXTERNAL_STATES
REJECTIONS: dict[str, tuple[str, str]] = {
    "jigsaw-toxic-comment-classification-challenge": (
        "Civil Comments was rejected as a competition rehost despite compatible CC0 labels.",
        "Wikipedia Toxicity Subtypes was rejected as a rehost containing released test labels.",
    ),
    "nomad2018-predict-transparent-conductors": (
        "JARVIS-DFT was rejected because its formation-energy definition differs from the frozen NOMAD target.",
        "The official NOMAD release was rejected as competition data containing released test labels.",
    ),
    "leaf-classification": (
        "The UCI parent data was rejected because its 99 in-schema classes overlap frozen competition rows.",
        "The only nonoverlapping UCI species was rejected because it is outside the frozen 99-class schema.",
    ),
    "text-normalization-challenge-russian-language": (
        "The compatible Russian normalization corpus was rejected because its noncommercial license is disallowed.",
        "No second allowed-license corpus supplied compatible Russian before-to-after token targets.",
    ),
}
SHORT = {
    "jigsaw-toxic-comment-classification-challenge": "jigsaw",
    "nomad2018-predict-transparent-conductors": "nomad",
    "leaf-classification": "leaf",
    "text-normalization-challenge-russian-language": "russian",
}


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _reject_symlink_chain(path: Path) -> None:
    absolute = Path(os.path.abspath(os.fspath(path)))
    for candidate in (absolute, *absolute.parents):
        if candidate.is_symlink():
            raise RuntimeError(f"Track-B abstention path traverses a symlink: {path}")


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_chain(path.parent)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            raise RuntimeError(f"immutable Track-B abstention changed: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # A hard link is an atomic create-without-replacement operation.
            # Unlike os.replace(), it cannot overwrite a file won by another
            # concurrent materializer between the existence check and commit.
            os.link(temporary, path)
            _fsync_directory(path.parent)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
                raise RuntimeError(f"immutable Track-B abstention changed: {path}")
    finally:
        if temporary.exists():
            temporary.unlink()


def _audit_tree(root: Path, expected_files: set[str]) -> None:
    actual_files: set[str] = set()
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise RuntimeError(f"Track-B abstention tree contains a symlink: {relative}")
        if path.is_file():
            actual_files.add(relative)
        elif not path.is_dir():
            raise RuntimeError(f"Track-B abstention tree contains a special file: {relative}")
    if actual_files != expected_files:
        missing = sorted(expected_files - actual_files)
        unexpected = sorted(actual_files - expected_files)
        raise RuntimeError(
            f"Track-B abstention tree differs from its closed manifest; "
            f"missing={missing}, unexpected={unexpected}"
        )


def materialize(output_root: Path) -> dict[str, Any]:
    root = Path(os.path.abspath(os.path.expanduser(os.fspath(output_root))))
    _reject_symlink_chain(root)
    if root.exists() and not root.is_dir():
        raise RuntimeError("Track-B external root must be a real directory")
    root.mkdir(parents=True, exist_ok=True)
    _reject_symlink_chain(root)
    if tuple(REJECTIONS) != LOCKED_TASKS or len(REJECTIONS) * len(STATES) != 8:
        raise RuntimeError("Track-B abstention frame drifted from the locked task/state frame")
    artifacts: list[dict[str, Any]] = []
    for task_id, reasons in REJECTIONS.items():
        for index, state in enumerate(STATES):
            record = external_artifact_record(
                task_id=task_id,
                data_state=state,
                decision="abstained",
                source_id=f"abstain.{SHORT[task_id]}.{state}",
                license_id=None,
                approved=False,
                overlap_audit_passed=False,
                is_competition_rehost=False,
                contains_test_labels=False,
                train_inputs=[],
                train_targets=[],
                reason=reasons[index],
            )
            payload = canonical_json(record) + b"\n"
            relative = Path(task_id) / f"{state}.json"
            _write_once(root / relative, payload)
            artifacts.append(
                {
                    "path": relative.as_posix(),
                    "task_id": task_id,
                    "data_state": state,
                    "decision": "abstained",
                    "content_sha256": record["content_sha256"],
                    "file_sha256": _sha256(payload),
                }
            )
    builder_sha256 = _sha256(Path(__file__).read_bytes())
    unsigned = {
        "schema_version": SCHEMA_VERSION,
        "role": "jsmb_track_b_external_abstention_manifest",
        "scientific_claim": "No investigated v1 source passed every frozen admission gate.",
        "private_labels_accessed": False,
        "used_source_count": 0,
        "abstention_count": len(artifacts),
        "builder_sha256": builder_sha256,
        "artifacts": artifacts,
    }
    receipt = unsigned | {"root_sha256": stable_hash(unsigned)}
    _write_once(root / MANIFEST_NAME, canonical_json(receipt) + b"\n")
    _audit_tree(
        root,
        {artifact["path"] for artifact in artifacts} | {MANIFEST_NAME},
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    print(canonical_json(materialize(args.output_root)).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
