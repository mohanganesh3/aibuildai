from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.jsmb_mlebench import (
    MLEBenchIsolationError,
    append_hash_chained_record,
    assert_public_export_safe,
    export_public_task,
    file_digest,
    stable_tree_root,
    tree_hashes,
)


def test_tree_root_is_deterministic(tmp_path: Path):
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    hashes = tree_hashes(tmp_path)
    assert list(hashes) == ["a.txt", "b.txt"]
    assert stable_tree_root(hashes) == stable_tree_root(dict(reversed(list(hashes.items()))))
    assert len(file_digest(tmp_path / "a.txt")) == 64


def test_public_export_contains_only_public_files(tmp_path: Path):
    data = tmp_path / "private-host"
    public = data / "spooky-author-identification/prepared/public"
    private = data / "spooky-author-identification/prepared/private"
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    (public / "train.csv").write_text("id,text\n1,x\n", encoding="utf-8")
    (private / "test.csv").write_text("id,label\n1,y\n", encoding="utf-8")
    export_root = tmp_path / "export"
    manifest = export_public_task(
        data_dir=data,
        task_id="spooky-author-identification",
        export_root=export_root,
    )
    assert manifest["contains_private_labels"] is False
    assert manifest["public_file_count"] == 1
    assert not list(export_root.rglob("private"))
    assert (export_root / "spooky-author-identification/prepared/public/train.csv").is_file()


def test_public_export_rejects_forbidden_names_and_symlinks(tmp_path: Path):
    root = tmp_path / "export"
    (root / "private").mkdir(parents=True)
    with pytest.raises(MLEBenchIsolationError, match="forbidden"):
        assert_public_export_safe(root)
    (root / "private").rmdir()
    (root / "real").write_text("x", encoding="utf-8")
    (root / "link").symlink_to(root / "real")
    with pytest.raises(MLEBenchIsolationError, match="symlinks"):
        assert_public_export_safe(root)


def test_hash_chained_ledger(tmp_path: Path):
    ledger = tmp_path / "grades.jsonl"
    first = append_hash_chained_record(ledger, {"run_id": "r1"})
    second = append_hash_chained_record(ledger, {"run_id": "r2"})
    assert first["previous_sha256"] == "0" * 64
    assert second["previous_sha256"] == first["record_sha256"]
    records = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [record["run_id"] for record in records] == ["r1", "r2"]
