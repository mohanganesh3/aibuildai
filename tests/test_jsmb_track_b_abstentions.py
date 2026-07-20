from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from scripts.materialize_jsmb_track_b_abstentions import (
    MANIFEST_NAME,
    REJECTIONS,
    STATES,
    materialize,
)
from src.jsmb_track_b import canonical_json, stable_hash
from src.jsmb_track_b_production import _validate_external_record


def test_materializes_eight_canonical_write_once_abstentions(tmp_path: Path):
    root = tmp_path / "external"
    receipt = materialize(root)
    assert receipt["abstention_count"] == 8
    assert receipt["used_source_count"] == 0
    assert receipt["private_labels_accessed"] is False
    assert materialize(root) == receipt
    manifest = root / MANIFEST_NAME
    assert manifest.read_bytes() == canonical_json(receipt) + b"\n"
    unsigned = {key: value for key, value in receipt.items() if key != "root_sha256"}
    assert receipt["root_sha256"] == stable_hash(unsigned)
    assert {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()} == {
        entry["path"] for entry in receipt["artifacts"]
    } | {MANIFEST_NAME}

    by_path = {entry["path"]: entry for entry in receipt["artifacts"]}
    for task_id in REJECTIONS:
        for state in STATES:
            path = root / task_id / f"{state}.json"
            raw = path.read_bytes()
            assert raw.endswith(b"\n")
            value = json.loads(raw)
            _validate_external_record(value, task_id, state)
            assert value["decision"] == "abstained"
            assert value["train_inputs"] == []
            assert value["train_targets"] == []
            relative = path.relative_to(root).as_posix()
            assert by_path[relative]["file_sha256"] == hashlib.sha256(raw).hexdigest()
            assert by_path[relative]["content_sha256"] == value["content_sha256"]


def test_refuses_to_overwrite_changed_abstention(tmp_path: Path):
    root = tmp_path / "external"
    materialize(root)
    target = root / next(iter(REJECTIONS)) / "external_source_1.json"
    target.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="immutable Track-B abstention changed"):
        materialize(root)


def test_refuses_unexpected_files_and_symlinked_task_directories(tmp_path: Path):
    root = tmp_path / "external"
    materialize(root)
    (root / "unexpected.txt").write_text("not evidence\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from its closed manifest"):
        materialize(root)

    other = tmp_path / "other"
    other.mkdir()
    symlink_root = tmp_path / "external-via-link"
    symlink_root.symlink_to(other, target_is_directory=True)
    with pytest.raises(RuntimeError, match="traverses a symlink"):
        materialize(symlink_root)
