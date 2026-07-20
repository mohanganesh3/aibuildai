#!/usr/bin/env python3
"""Score-blind materialization of prepared public tasks into JSMB protocol.

The command reads only a task's ``prepared/public`` tree through
``jsmb_tasks.discover_public_task``.  It freezes the resulting rules and public
tree hashes, writes a public provenance manifest, and rebuilds the package
evidence root.  Once any result exists, hash changes are refused.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from benchmarks.jsmb_v1.jsmb import build_evidence_manifest, compute_evidence_root

from .jsmb_tasks import JSMB_TASK_IDS, discover_public_task


class ProtocolMaterializationError(RuntimeError):
    """A prepared public task conflicts with the frozen protocol."""


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _pretty_json(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _result_files(package_root: Path) -> tuple[Path, ...]:
    results = package_root / "results"
    if not results.is_dir():
        return ()
    return tuple(
        path
        for path in results.rglob("*")
        if path.is_file() and not path.name.startswith(".")
    )


def _rebuild_evidence(package_root: Path) -> str:
    include = [
        path.relative_to(package_root).as_posix()
        for path in package_root.rglob("*")
        if path.is_file()
        and path.name not in {"manifest.json", "EVIDENCE_ROOT"}
        and not path.name.startswith(".")
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    ]
    manifest = build_evidence_manifest(package_root, include)
    evidence_root = compute_evidence_root(manifest)
    _atomic_write(package_root / "evidence" / "manifest.json", _pretty_json(manifest))
    _atomic_write(
        package_root / "evidence" / "EVIDENCE_ROOT",
        (evidence_root + "\n").encode("ascii"),
    )
    return evidence_root


def materialize_public_task(
    *, package_root: Path, data_root: Path, task_id: str
) -> dict[str, Any]:
    """Freeze one public task and return its content-addressed audit record."""

    if task_id not in JSMB_TASK_IDS:
        raise ProtocolMaterializationError(f"task is outside JSMB-8: {task_id}")
    package = Path(package_root).resolve()
    tasks_path = package / "protocol" / "tasks.json"
    if not tasks_path.is_file():
        raise ProtocolMaterializationError("JSMB tasks protocol is missing")
    try:
        tasks_payload = json.loads(tasks_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolMaterializationError("JSMB tasks protocol is unreadable") from exc
    records = tasks_payload.get("tasks")
    if not isinstance(records, list):
        raise ProtocolMaterializationError("JSMB tasks protocol has no task list")
    matches = [record for record in records if record.get("task_id") == task_id]
    if len(matches) != 1:
        raise ProtocolMaterializationError("JSMB task does not appear exactly once")

    public_manifest = discover_public_task(Path(data_root), task_id)
    target = matches[0]
    new_hashes = {
        "rules_sha256": public_manifest.rules_sha256,
        "public_split_sha256": public_manifest.public_tree_sha256,
    }
    changed = False
    for key, value in new_hashes.items():
        previous = target.get(key)
        if previous is not None and previous != value:
            if _result_files(package):
                raise ProtocolMaterializationError(
                    f"cannot change {key} after result materialization"
                )
            raise ProtocolMaterializationError(
                f"prepared public task conflicts with frozen {key}"
            )
        if previous is None:
            target[key] = value
            changed = True

    provenance_path = package / "provenance" / "task_manifests" / f"{task_id}.json"
    public_payload = public_manifest.to_dict()
    if provenance_path.exists():
        try:
            existing = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProtocolMaterializationError("existing public task manifest is corrupt") from exc
        if existing != public_payload:
            raise ProtocolMaterializationError("existing public task manifest conflicts")
    else:
        _atomic_write(provenance_path, _pretty_json(public_payload))
        changed = True

    if changed:
        _atomic_write(tasks_path, _pretty_json(tasks_payload))
    evidence_root = _rebuild_evidence(package)
    return {
        "schema_version": 1,
        "task_id": task_id,
        **new_hashes,
        "task_manifest_sha256": public_manifest.manifest_sha256,
        "evidence_root": evidence_root,
        "changed": changed,
        "private_score_accessed": False,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=Path("benchmarks/jsmb_v1"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--task-id", choices=JSMB_TASK_IDS, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    record = materialize_public_task(
        package_root=args.package_root,
        data_root=args.data_root,
        task_id=args.task_id,
    )
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
