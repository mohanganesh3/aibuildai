from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from benchmarks.jsmb_v1.jsmb import verify_package
from src.jsmb_protocol import ProtocolMaterializationError, materialize_public_task
from src.jsmb_tasks import discover_public_task
from tests.test_jsmb_tasks import make_task


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "jsmb_v1"


def reset_spooky_materialization_for_synthetic_fixture(package: Path) -> None:
    tasks_path = package / "protocol" / "tasks.json"
    payload = json.loads(tasks_path.read_text(encoding="utf-8"))
    task = next(
        row
        for row in payload["tasks"]
        if row["task_id"] == "spooky-author-identification"
    )
    task["rules_sha256"] = None
    task["public_split_sha256"] = None
    tasks_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    provenance = (
        package
        / "provenance"
        / "task_manifests"
        / "spooky-author-identification.json"
    )
    provenance.unlink(missing_ok=True)


def test_materialization_freezes_only_public_hashes_and_is_idempotent(tmp_path: Path):
    package = tmp_path / "package"
    shutil.copytree(PACKAGE_ROOT, package)
    reset_spooky_materialization_for_synthetic_fixture(package)
    data = tmp_path / "data"
    public, _ = make_task(data, "spooky-author-identification")
    private = public.parent / "private"
    private.mkdir()
    (private / "answers.csv").write_text("secret", encoding="utf-8")

    expected = discover_public_task(data, "spooky-author-identification")
    first = materialize_public_task(
        package_root=package,
        data_root=data,
        task_id="spooky-author-identification",
    )
    second = materialize_public_task(
        package_root=package,
        data_root=data,
        task_id="spooky-author-identification",
    )
    tasks = json.loads((package / "protocol" / "tasks.json").read_text(encoding="utf-8"))
    task = next(row for row in tasks["tasks"] if row["task_id"] == "spooky-author-identification")
    assert task["rules_sha256"] == expected.rules_sha256 == first["rules_sha256"]
    assert task["public_split_sha256"] == expected.public_tree_sha256
    assert first["private_score_accessed"] is False
    assert second["changed"] is False
    assert first["evidence_root"] == second["evidence_root"]
    assert verify_package(package).ok


def test_materialization_rejects_public_drift_and_post_result_change(tmp_path: Path):
    package = tmp_path / "package"
    shutil.copytree(PACKAGE_ROOT, package)
    reset_spooky_materialization_for_synthetic_fixture(package)
    data = tmp_path / "data"
    public, _ = make_task(data, "spooky-author-identification")
    materialize_public_task(
        package_root=package,
        data_root=data,
        task_id="spooky-author-identification",
    )
    (public / "description.md").write_text("changed rules", encoding="utf-8")
    with pytest.raises(ProtocolMaterializationError, match="conflicts with frozen"):
        materialize_public_task(
            package_root=package,
            data_root=data,
            task_id="spooky-author-identification",
        )

    # A result makes the stronger immutability reason observable.
    (package / "results").mkdir(exist_ok=True)
    (package / "results" / "run.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ProtocolMaterializationError, match="after result"):
        materialize_public_task(
            package_root=package,
            data_root=data,
            task_id="spooky-author-identification",
        )
