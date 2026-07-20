from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import src.jsmb_environment as jsmb_environment
from src.jsmb_environment import (
    SnapshotError,
    build_environment_snapshot,
    freeze_snapshot,
    validate_runtime_snapshot,
    validate_snapshot_pair,
)


DM_COMMIT = "bdecba346277bdad43c63e5003d4f9fe13689803"
MLE_COMMIT = "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"
AI_COMMIT = "7ec8b1df8523989b4bed682d34aa863e4c289ee5"


def _write(path: Path, payload: str = "# frozen\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def _fixture(tmp_path: Path):
    project = tmp_path / "project"
    required = (
        "src/jsmb_track_a_production.py",
        "src/jsmb_track_b_production.py",
        "src/jsmb_finalize.py",
        "src/unified_scheduler.py",
        "src/unified_state.py",
        "benchmarks/jsmb_v1/__init__.py",
        "benchmarks/jsmb_v1/jsmb/integrity.py",
        "configs/jsmb_sarvam_budget_profiles.json",
    )
    for relative in required:
        _write(project / relative, "{}\n" if relative.endswith(".json") else "# frozen\n")
    prereg = {
        "official_pins": {
            "datamaster_commit": DM_COMMIT,
            "mle_bench_commit": MLE_COMMIT,
            "aibuildai_reference_commit": AI_COMMIT,
        }
    }
    _write(
        project / "benchmarks/jsmb_v1/protocol/preregistration.json",
        json.dumps(prereg) + "\n",
    )

    datamaster = tmp_path / "DataMaster"
    for relative in (
        "run.py",
        "playground/data_master/core/playground.py",
        "playground/search_dataset_tools/operate_submission/base_dataloader.py",
        "playground/search_dataset_tools/operate_submission/for_datanode.py",
        "playground/search_dataset_tools/operate_submission/_submission_utils.py",
    ):
        _write(datamaster / relative)
    mlebench = tmp_path / "MLE-Bench"
    _write(mlebench / "mlebench/data.py")
    _write(mlebench / "mlebench/grade.py")
    aibuildai = tmp_path / "AI-Build-AI"
    _write(aibuildai / "README.md", "reference\n")

    commits = {
        str(datamaster.resolve()): DM_COMMIT,
        str(mlebench.resolve()): MLE_COMMIT,
        str(aibuildai.resolve()): AI_COMMIT,
    }

    def runner(command):
        args = list(command)
        if args[0] == "nvidia-smi":
            return subprocess.CompletedProcess(
                args,
                0,
                "0, Tesla K80, 470.256.02, 11441\n1, Tesla K80, 470.256.02, 11441\n",
                "",
            )
        if args[:2] == ["git", "-C"] and args[3:5] == ["rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(args, 0, commits[args[2]] + "\n", "")
        if args[:2] == ["git", "-C"] and args[3:5] == ["status", "--porcelain"]:
            return subprocess.CompletedProcess(args, 0, "", "")
        raise AssertionError(args)

    return project, datamaster, mlebench, aibuildai, runner


def test_environment_snapshot_freezes_thread_and_score_blind_gpu_selection(tmp_path: Path):
    _project, _dm, _mle, _ai, runner = _fixture(tmp_path)
    payload = build_environment_snapshot(threads=8, gpu_device=1, command_runner=runner)
    assert payload["execution"] == {
        "mode": "gpu",
        "selected_gpu_index": 1,
        "threads_per_process": 8,
        "thread_limits": {
            "OMP_NUM_THREADS": "8",
            "OPENBLAS_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
            "NUMEXPR_NUM_THREADS": "8",
        },
        "kaggle_auth_material_present": False,
        "private_data_present": False,
    }
    assert len(payload["hardware"]["gpu_inventory"]["devices"]) == 2
    with pytest.raises(SnapshotError, match="absent"):
        build_environment_snapshot(threads=8, gpu_device=3, command_runner=runner)


def test_dependency_manifest_covers_loaded_local_runtime_modules() -> None:
    """Keep the freeze closed over real imports, including parent packages."""

    project = Path(__file__).resolve().parents[1]
    script = r"""
import importlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
for name in (
    "src.jsmb_track_a_production",
    "src.jsmb_track_b_production",
    "src.jsmb_finalize",
    "src.jsmb_evidence_export",
    "src.jsmb_dispatch",
    "src.jsmb_released_baseline",
    "benchmarks.jsmb_v1.jsmb.integrity",
):
    importlib.import_module(name)
loaded = set()
for module in tuple(sys.modules.values()):
    value = getattr(module, "__file__", None)
    if not value:
        continue
    path = pathlib.Path(value).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError:
        continue
    if path.suffix == ".py" and relative.parts[0] in {
        "src", "gateway", "scripts", "benchmarks"
    }:
        loaded.add(relative.as_posix())
print(json.dumps(sorted(loaded)))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(project)],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = set(json.loads(completed.stdout))
    frozen = {
        path.relative_to(project).as_posix()
        for path in jsmb_environment._project_files(project)
    }
    assert loaded <= frozen, sorted(loaded - frozen)


def test_freeze_is_byte_stable_and_pair_validation_detects_drift(tmp_path: Path):
    project, datamaster, mlebench, aibuildai, runner = _fixture(tmp_path)
    output = tmp_path / "snapshot"
    first = freeze_snapshot(
        output_dir=output,
        project_root=project,
        datamaster_reference=datamaster,
        mlebench_reference=mlebench,
        aibuildai_reference=aibuildai,
        threads=8,
        gpu_device=1,
        command_runner=runner,
    )
    dependencies = json.loads(
        (output / "dependencies.json").read_text(encoding="utf-8")
    )
    frozen_paths = {
        row["path"] for row in dependencies["project"]["files"]
    }
    assert {
        "src/unified_scheduler.py",
        "src/unified_state.py",
        "benchmarks/jsmb_v1/__init__.py",
    } <= frozen_paths
    second = freeze_snapshot(
        output_dir=output,
        project_root=project,
        datamaster_reference=datamaster,
        mlebench_reference=mlebench,
        aibuildai_reference=aibuildai,
        threads=8,
        gpu_device=1,
        command_runner=runner,
    )
    assert first == second == validate_snapshot_pair(
        output / "environment.json", output / "dependencies.json"
    ) | {
        "schema_version": 1,
        "snapshot_version": "jsmb-execution-snapshot-v1",
        "role": "jsmb_execution_snapshot_receipt",
    }
    environment = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    environment["execution"]["threads_per_process"] = 7
    (output / "environment.json").write_text(
        json.dumps(environment, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SnapshotError, match="commitment"):
        validate_snapshot_pair(
            output / "environment.json",
            output / "dependencies.json",
            expected_environment_sha256=first["environment_sha256"],
        )


def test_dependency_freeze_rejects_tracked_reference_modification(tmp_path: Path):
    project, datamaster, mlebench, _aibuildai, base_runner = _fixture(tmp_path)

    def dirty_runner(command):
        args = list(command)
        if args[:2] == ["git", "-C"] and args[3:5] == ["status", "--porcelain"] and args[2] == str(datamaster.resolve()):
            return subprocess.CompletedProcess(args, 0, " M run.py\n", "")
        return base_runner(command)

    with pytest.raises(SnapshotError, match="tracked modifications"):
        freeze_snapshot(
            output_dir=tmp_path / "snapshot",
            project_root=project,
            datamaster_reference=datamaster,
            mlebench_reference=mlebench,
            threads=8,
            command_runner=dirty_runner,
        )


def test_runtime_gate_rebuilds_manifests_and_rejects_runtime_or_dependency_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, datamaster, mlebench, aibuildai, runner = _fixture(tmp_path)
    output = tmp_path / "snapshot"
    frozen = freeze_snapshot(
        output_dir=output,
        project_root=project,
        datamaster_reference=datamaster,
        mlebench_reference=mlebench,
        aibuildai_reference=aibuildai,
        threads=8,
        gpu_device=1,
        command_runner=runner,
    )
    binding = validate_runtime_snapshot(
        snapshot_dir=output,
        project_root=project,
        datamaster_reference=datamaster,
        mlebench_reference=mlebench,
        aibuildai_reference=aibuildai,
        threads=8,
        gpu_device=1,
        expected_environment_sha256=frozen["environment_sha256"],
        expected_dependencies_sha256=frozen["dependencies_sha256"],
        command_runner=runner,
    )
    assert binding["environment_sha256"] == frozen["environment_sha256"]
    assert binding["dependencies_sha256"] == frozen["dependencies_sha256"]
    assert len(binding["snapshot_receipt_sha256"]) == 64
    assert all("/" not in value for value in binding.values())

    with pytest.raises(SnapshotError, match="runtime/environment"):
        validate_runtime_snapshot(
            snapshot_dir=output,
            project_root=project,
            datamaster_reference=datamaster,
            mlebench_reference=mlebench,
            aibuildai_reference=aibuildai,
            threads=7,
            gpu_device=1,
            expected_environment_sha256=frozen["environment_sha256"],
            expected_dependencies_sha256=frozen["dependencies_sha256"],
            command_runner=runner,
        )

    distributions = jsmb_environment._distribution_manifest()
    monkeypatch.setattr(
        jsmb_environment,
        "_distribution_manifest",
        lambda: distributions
        + [
            {
                "name": "runtime-mismatch-sentinel",
                "version": "1",
                "metadata_sha256": None,
                "record_sha256": None,
            }
        ],
    )
    with pytest.raises(SnapshotError, match="interpreter/project dependencies"):
        validate_runtime_snapshot(
            snapshot_dir=output,
            project_root=project,
            datamaster_reference=datamaster,
            mlebench_reference=mlebench,
            aibuildai_reference=aibuildai,
            threads=8,
            gpu_device=1,
            expected_environment_sha256=frozen["environment_sha256"],
            expected_dependencies_sha256=frozen["dependencies_sha256"],
            command_runner=runner,
        )
