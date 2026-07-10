from __future__ import annotations

import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts import acquire_kaggle_data as acquisition
from scripts.acquire_kaggle_data import (
    AcquisitionError,
    acquire,
    read_requested_payload,
    safe_zip_member,
    sanitize_cli_error,
    validate_csv,
)


def write_zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def test_zip_reader_accepts_one_safe_expected_csv(tmp_path: Path):
    archive = tmp_path / "train.zip"
    payload = b"id,text,author\n1,hello,EAP\n"
    write_zip(archive, {"nested/train.csv": payload})
    assert read_requested_payload(archive, "train.csv") == payload


def test_zip_reader_rejects_traversal_and_duplicate_basename(tmp_path: Path):
    traversal = tmp_path / "bad.zip"
    write_zip(traversal, {"../../train.csv": b"x"})
    with pytest.raises(AcquisitionError, match="unsafe"):
        read_requested_payload(traversal, "train.csv")

    duplicate = tmp_path / "duplicate.zip"
    write_zip(duplicate, {"a/train.csv": b"x", "b/train.csv": b"y"})
    with pytest.raises(AcquisitionError, match="exactly one"):
        read_requested_payload(duplicate, "train.csv")
    assert not safe_zip_member("../secret")


def test_csv_schema_is_strict():
    valid = b"id,text,author\n1,hello,EAP\n"
    report = validate_csv(
        valid, required_columns={"id", "text", "author"}, role="train"
    )
    assert report["rows"] == 1
    with pytest.raises(AcquisitionError, match="missing columns"):
        validate_csv(
            b"id,text\n1,hello\n",
            required_columns={"id", "text", "author"},
            role="train",
        )

    with pytest.raises(AcquisitionError, match="contains nulls"):
        validate_csv(
            b"id,text,author\n1,,EAP\n",
            required_columns={"id", "text", "author"},
            not_null_columns={"id", "text", "author"},
            role="train",
        )
    with pytest.raises(AcquisitionError, match="not unique"):
        validate_csv(
            b"id,text,author\n1,a,EAP\n1,b,HPL\n",
            required_columns={"id", "text", "author"},
            unique_columns={"id"},
            role="train",
        )
    with pytest.raises(AcquisitionError, match="frozen classes"):
        validate_csv(
            b"id,text,author\n1,a,EAP\n2,b,HPL\n",
            required_columns={"id", "text", "author"},
            label_column="author",
            allowed_labels={"EAP", "HPL", "MWS"},
            role="train",
        )


def unit_config(target: Path) -> dict:
    return {
        "competition": "unit-competition",
        "target": target,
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
    }


def fake_download(command: list[str], *_args, **_kwargs) -> subprocess.CompletedProcess:
    requested = command[command.index("-f") + 1]
    staging = Path(command[command.index("-p") + 1])
    staging.mkdir(parents=True, exist_ok=True)
    if requested == "train.zip":
        payload = (
            b"id,text,author\n"
            b"tr-1,poe sentence,EAP\n"
            b"tr-2,lovecraft sentence,HPL\n"
            b"tr-3,shelley sentence,MWS\n"
        )
        write_zip(staging / requested, {"train.csv": payload})
    elif requested == "test.zip":
        write_zip(staging / requested, {"test.csv": b"id,text\nte-1,unknown sentence\n"})
    else:  # pragma: no cover - proves the production whitelist is respected
        raise AssertionError(f"unexpected requested file: {requested}")
    return subprocess.CompletedProcess(command, 0, "", "")


def test_acquire_publishes_only_complete_whitelisted_sources(tmp_path: Path, monkeypatch):
    target = tmp_path / "data" / "unit"
    monkeypatch.setitem(acquisition.TASKS, "unit", unit_config(target))
    calls: list[str] = []

    def record(command, *args, **kwargs):
        calls.append(command[command.index("-f") + 1])
        return fake_download(command, *args, **kwargs)

    monkeypatch.setattr(acquisition.subprocess, "run", record)
    manifest = acquire("unit", Path("/safe/kaggle"))
    assert calls == ["train.zip", "test.zip"]
    assert (target / "train.csv").exists()
    assert (target / "test.csv").exists()
    assert json.loads((target / "source_manifest.json").read_text()) == manifest
    assert manifest["requested_files_only"] == ["train.zip", "test.zip"]
    assert "test_with_solutions.csv" in manifest["explicitly_forbidden_files"]

    monkeypatch.setattr(
        acquisition.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("matching manifest must skip network"),
    )
    assert acquire("unit", Path("/safe/kaggle")) == manifest


def test_acquire_failure_does_not_publish_partial_canonical_data(tmp_path: Path, monkeypatch):
    target = tmp_path / "data" / "unit"
    monkeypatch.setitem(acquisition.TASKS, "unit", unit_config(target))

    def fail_second(command, *args, **kwargs):
        requested = command[command.index("-f") + 1]
        if requested == "test.zip":
            return subprocess.CompletedProcess(
                command, 1, "", "Authorization: Bearer sk_example_secret"
            )
        return fake_download(command, *args, **kwargs)

    monkeypatch.setattr(acquisition.subprocess, "run", fail_second)
    with pytest.raises(AcquisitionError, match=r"\[REDACTED_TOKEN\]") as captured:
        acquire("unit", Path("/safe/kaggle"))
    assert "example_secret" not in str(captured.value)
    assert not (target / "train.csv").exists()
    assert not (target / "test.csv").exists()
    assert not (target / "source_manifest.json").exists()


def test_acquire_rejects_incompatible_existing_manifest(tmp_path: Path, monkeypatch):
    target = tmp_path / "data" / "unit"
    target.mkdir(parents=True)
    monkeypatch.setitem(acquisition.TASKS, "unit", unit_config(target))
    (target / "source_manifest.json").write_text(
        json.dumps({"schema_version": 1, "task": "different"})
    )
    with pytest.raises(AcquisitionError, match="incompatible acquisition identity"):
        acquire("unit", Path("/safe/kaggle"))


def test_cli_error_redaction_removes_token_shapes():
    value = sanitize_cli_error("failed KGAT_example123456 and api_key=secret-value")
    assert "example123456" not in value
    assert "secret-value" not in value
