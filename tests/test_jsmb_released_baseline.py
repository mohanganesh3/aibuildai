from __future__ import annotations

import csv
import json
import os
import sys
import venv
import zipfile
from pathlib import Path

import pytest

import src.jsmb_released_baseline as released_baseline
from src.jsmb_datasets import load_prepared_public
from src.jsmb_production import ProductionResumeError, ProductionWiringError
from src.jsmb_released_baseline import (
    BASE_DATALOADER_SHA256,
    GPU_POLICY_CONTENDED_ENGINEERING,
    ProcessOutcome,
    RELEASED_INITIAL_HASHES,
    ReleasedBaselineCensored,
    ReleasedInitialBaselineExecutor,
    _stage_public_runtime,
    inspect_runtime_archives,
)
from src.jsmb_tasks import JSMB_TASK_IDS, sha256_file, validate_submission


TASK = "spooky-author-identification"
REFERENCE = Path(__file__).parents[1] / "references" / "DataMaster"


def _write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _write_zip(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def _records(public: Path) -> dict[str, dict[str, object]]:
    return {
        path.relative_to(public).as_posix(): {
            "path": path.relative_to(public).as_posix(),
            "sha256": sha256_file(path),
        }
        for path in sorted(public.rglob("*"))
        if path.is_file()
    }


def _spooky_public(data_root: Path) -> Path:
    public = data_root / TASK / "prepared" / "public"
    public.mkdir(parents=True)
    (public / "description.md").write_text(
        "# Spooky Author Identification\nPublic-only B0 fixture.\n",
        encoding="utf-8",
    )
    authors = ("EAP", "HPL", "MWS")
    words = {
        "EAP": "raven chamber midnight",
        "HPL": "eldritch ocean ancient",
        "MWS": "castle storm creature",
    }
    _write_csv(
        public / "train.csv",
        ("id", "text", "author"),
        [
            (
                f"tr{index}",
                f"{words[authors[index % 3]]} token{index}",
                authors[index % 3],
            )
            for index in range(18)
        ],
    )
    tests = (
        ("te0", "raven midnight"),
        ("te1", "ancient ocean"),
        ("te2", "castle storm"),
    )
    _write_csv(public / "test.csv", ("id", "text"), tests)
    _write_csv(
        public / "sample_submission.csv",
        ("id", *authors),
        [(identifier, 1 / 3, 1 / 3, 1 / 3) for identifier, _ in tests],
    )
    return public


class SpookyReleasedProcess:
    """Lightweight execution seam around the exact released source assembly."""

    def __init__(self) -> None:
        self.calls = 0
        self.requests = []

    def __call__(self, request):
        self.calls += 1
        self.requests.append(request)
        source = request.assembled_path.read_text(encoding="utf-8")
        assert source.index("class BaseDataLoader") < source.index("class MyDataLoader")
        assert source.index("class MyDataLoader") < source.index("def main()")
        assert request.cwd == request.assembled_path.parent
        assert (request.cwd / "input" / "train.csv").is_file()
        assert not (request.cwd / "input" / "private").exists()
        assert not any("SARVAM" in key or "KAGGLE" in key for key in request.env)
        assert request.env["OMP_NUM_THREADS"] == "2"
        assert request.env["CUDA_VISIBLE_DEVICES"] == ""
        with (request.cwd / "input" / "test.csv").open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            rows = tuple(csv.DictReader(handle))
        submission = request.cwd / "submission" / "submission.csv"
        _write_csv(
            submission,
            ("id", "EAP", "HPL", "MWS"),
            [(row["id"], 1 / 3, 1 / 3, 1 / 3) for row in rows],
        )
        return ProcessOutcome(
            returncode=0,
            stdout=b"Hold-out validation log loss: 1.098612\n",
            stderr=b"",
            wall_s=0.25,
            process_cpu_s=0.20,
            max_rss_mb=16.0,
        )


class TimedOutProcess:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, _request):
        self.calls += 1
        return ProcessOutcome(
            returncode=-9,
            stdout=b"",
            stderr=b"",
            wall_s=1.0,
            process_cpu_s=0.1,
            max_rss_mb=5.0,
            timed_out=True,
        )


def _provider(data_root: Path, runner) -> ReleasedInitialBaselineExecutor:
    return ReleasedInitialBaselineExecutor(
        task_id=TASK,
        reference_dir=REFERENCE,
        data_root=data_root,
        timeout_s=60,
        memory_gib=2,
        process_runner=runner,
        runner_identity=f"test-{type(runner).__name__}-v1",
    )


def test_all_eight_released_initial_pairs_match_frozen_commit_hashes():
    assert tuple(RELEASED_INITIAL_HASHES) == JSMB_TASK_IDS
    assert (
        sha256_file(
            REFERENCE
            / "playground"
            / "search_dataset_tools"
            / "operate_submission"
            / "base_dataloader.py"
        )
        == BASE_DATALOADER_SHA256
    )
    for task_id, expected in RELEASED_INITIAL_HASHES.items():
        root = REFERENCE / "initial_code" / "data_loader_format" / task_id
        assert sha256_file(root / "algo.py") == expected["algo_sha256"]
        assert sha256_file(root / "data_loader.py") == expected["data_loader_sha256"]


@pytest.mark.parametrize(
    ("task_id", "line", "expected"),
    (
        ("aerial-cactus-identification", "Best validation AUC: 0.912345", 0.912345),
        ("denoising-dirty-documents", "Final validation RMSE: 0.032100", 0.0321),
        (
            "jigsaw-toxic-comment-classification-challenge",
            "Mean CV AUC: 0.8765 ± 0.0010",
            0.8765,
        ),
        ("leaf-classification", "Final Validation Log Loss: 0.54321", 0.54321),
        (
            "nomad2018-predict-transparent-conductors",
            "Mean RMSLE:                   0.123456",
            0.123456,
        ),
        (
            "spooky-author-identification",
            "Hold-out validation log loss: 0.654321",
            0.654321,
        ),
        (
            "text-normalization-challenge-english-language",
            "Validation accuracy: 98.7500%",
            0.9875,
        ),
        (
            "text-normalization-challenge-russian-language",
            "Cross-validation results:\nAverage: 0.9345\n",
            0.9345,
        ),
    ),
)
def test_each_released_task_public_metric_contract(task_id, line, expected):
    assert ReleasedInitialBaselineExecutor._metric(
        task_id, line.encode()
    ) == pytest.approx(expected)


def test_real_spooky_release_assembly_closes_public_b0_and_resumes_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_root = tmp_path / "data"
    _spooky_public(data_root)
    prepared = load_prepared_public(data_root, TASK, fidelity="full")
    runner = SpookyReleasedProcess()
    monkeypatch.setenv("SARVAM_API_KEY", "must-not-cross-boundary")
    monkeypatch.setenv("KAGGLE_KEY", "must-not-cross-boundary")
    provider = _provider(data_root, runner)
    output = tmp_path / "b0"

    first = provider.run(
        prepared=prepared, output_dir=output, training_seed=701, threads=2
    )
    second = provider.run(
        prepared=prepared, output_dir=output, training_seed=701, threads=2
    )

    assert runner.calls == 1
    assert first == second
    assert (
        first.descriptor.algorithm_source_sha256
        == RELEASED_INITIAL_HASHES[TASK]["algo_sha256"]
    )
    assert first.public_metric_value == pytest.approx(1.098612)
    assert first.costs == {
        "process_cpu_s": 0.2,
        "wall_s": 0.25,
        "max_rss_mb": 16.0,
        "gpu_s": 0.0,
    }
    assert (
        validate_submission(first.submission_path, prepared.manifest).score_accessed
        is False
    )
    assert first.predictions_path.read_bytes() == first.submission_path.read_bytes()
    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["private_score_accessed"] is False
    assert receipt["a_open_substitution"] is False
    assert receipt["metric_source"] == "released_program_public_validation_stdout"
    assert receipt["invocation"]["runner_identity"].startswith("test-")
    assert receipt["invocation"]["network_model_downloads"] is False


def test_resume_detects_submission_tamper(tmp_path: Path):
    data_root = tmp_path / "data"
    _spooky_public(data_root)
    prepared = load_prepared_public(data_root, TASK)
    provider = _provider(data_root, SpookyReleasedProcess())
    output = tmp_path / "b0"
    provider.run(prepared=prepared, output_dir=output, training_seed=1, threads=2)
    (output / "submission.csv").write_text(
        "id,EAP,HPL,MWS\nte0,1,0,0\n", encoding="utf-8"
    )

    with pytest.raises(ProductionResumeError, match="artifact hashes changed"):
        provider.run(prepared=prepared, output_dir=output, training_seed=1, threads=2)


def test_frozen_source_hash_gate_detects_dirty_released_file_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    changed = {key: dict(value) for key, value in RELEASED_INITIAL_HASHES.items()}
    changed[TASK]["algo_sha256"] = "0" * 64
    monkeypatch.setattr(released_baseline, "RELEASED_INITIAL_HASHES", changed)
    with pytest.raises(
        released_baseline.ReleasedBaselineSourceDrift,
        match="algo.py hash drifted",
    ):
        ReleasedInitialBaselineExecutor(
            task_id=TASK,
            reference_dir=REFERENCE,
            data_root=tmp_path,
        )


def test_timeout_is_censored_accounted_and_resumed_without_rerun(tmp_path: Path):
    data_root = tmp_path / "data"
    _spooky_public(data_root)
    prepared = load_prepared_public(data_root, TASK)
    runner = TimedOutProcess()
    provider = _provider(data_root, runner)
    output = tmp_path / "b0"

    with pytest.raises(ReleasedBaselineCensored, match="wall timeout"):
        provider.run(prepared=prepared, output_dir=output, training_seed=1, threads=2)
    failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
    assert failure["status"] == "censored"
    assert failure["costs"]["wall_s"] == 1.0
    assert failure["a_open_substitution"] is False
    with pytest.raises(ReleasedBaselineCensored, match="resumed censored"):
        provider.run(prepared=prepared, output_dir=output, training_seed=1, threads=2)
    assert runner.calls == 1


def test_private_sibling_fails_before_process_execution(tmp_path: Path):
    data_root = tmp_path / "data"
    _spooky_public(data_root)
    prepared = load_prepared_public(data_root, TASK)
    runner = SpookyReleasedProcess()
    provider = _provider(data_root, runner)
    (data_root / TASK / "prepared" / "private").mkdir()

    with pytest.raises(ProductionWiringError, match="prepared/private is forbidden"):
        provider.run(
            prepared=prepared,
            output_dir=tmp_path / "b0",
            training_seed=1,
            threads=2,
        )
    assert runner.calls == 0


def test_unsupported_task_and_gpu_zero_fail_closed_by_default(tmp_path: Path):
    with pytest.raises(ProductionWiringError, match="outside locked JSMB-8"):
        ReleasedInitialBaselineExecutor(
            task_id="not-a-jsmb-task",
            reference_dir=REFERENCE,
            data_root=tmp_path,
        )
    with pytest.raises(ProductionWiringError, match="only GPU 1, 2, or 3"):
        ReleasedInitialBaselineExecutor(
            task_id=TASK,
            reference_dir=REFERENCE,
            data_root=tmp_path,
            gpu_device=0,
        )


def test_gpu_zero_requires_explicit_contended_engineering_policy(tmp_path: Path):
    provider = ReleasedInitialBaselineExecutor(
        task_id=TASK,
        reference_dir=REFERENCE,
        data_root=tmp_path,
        gpu_device=0,
        gpu_policy=GPU_POLICY_CONTENDED_ENGINEERING,
        process_runner=SpookyReleasedProcess(),
        runner_identity="test-contended-gpu-zero",
    )
    assert provider.gpu_device == 0
    assert provider.gpu_policy == GPU_POLICY_CONTENDED_ENGINEERING


def test_provider_identity_changes_for_injected_runner(tmp_path: Path):
    data_root = tmp_path / "data"
    _spooky_public(data_root)
    one = ReleasedInitialBaselineExecutor(
        task_id=TASK,
        reference_dir=REFERENCE,
        data_root=data_root,
        process_runner=SpookyReleasedProcess(),
        runner_identity="test-runner-one",
    )
    two = ReleasedInitialBaselineExecutor(
        task_id=TASK,
        reference_dir=REFERENCE,
        data_root=data_root,
        process_runner=SpookyReleasedProcess(),
        runner_identity="test-runner-two",
    )
    assert one.descriptor.algorithm_source == two.descriptor.algorithm_source
    assert one.descriptor.provider_sha256 != two.descriptor.provider_sha256


def test_runtime_staging_extracts_aerial_archives_and_binds_members(tmp_path: Path):
    public = tmp_path / "public"
    train_id = "0" * 32 + ".jpg"
    test_id = "1" * 32 + ".jpg"
    _write_csv(public / "train.csv", ("id", "has_cactus"), ((train_id, 1),))
    _write_csv(
        public / "sample_submission.csv",
        ("id", "has_cactus"),
        ((test_id, 0.5),),
    )
    _write_zip(public / "train.zip", {train_id: b"train-image"})
    _write_zip(public / "test.zip", {test_id: b"test-image"})

    destination = tmp_path / "runtime" / "input"
    manifest = _stage_public_runtime(
        task_id="aerial-cactus-identification",
        public=public,
        destination=destination,
        records=_records(public),
    )

    assert (destination / "train" / train_id).read_bytes() == b"train-image"
    assert (destination / "test" / test_id).read_bytes() == b"test-image"
    assert manifest["runtime_file_count"] == 6
    assert manifest["private_tree_opened"] is False
    assert not any(item["filename_alias"] for item in manifest["derived_files"])


def test_runtime_staging_records_exact_english_test_alias(tmp_path: Path):
    public = tmp_path / "public"
    _write_zip(public / "en_train.csv.zip", {"en_train.csv": b"train\n"})
    _write_zip(public / "en_test_2.csv.zip", {"en_test_2.csv": b"test\n"})
    _write_zip(
        public / "en_sample_submission_2.csv.zip",
        {"en_sample_submission_2.csv": b"sample\n"},
    )

    destination = tmp_path / "runtime" / "input"
    manifest = _stage_public_runtime(
        task_id="text-normalization-challenge-english-language",
        public=public,
        destination=destination,
        records=_records(public),
    )

    assert (destination / "en_test.csv").read_bytes() == b"test\n"
    alias = [item for item in manifest["derived_files"] if item["filename_alias"]]
    assert len(alias) == 1
    assert alias[0]["source_member"] == "en_test_2.csv"
    assert alias[0]["path"] == "en_test.csv"
    assert alias[0]["sha256"] == sha256_file(destination / "en_test.csv")


def test_runtime_archive_inspection_rejects_traversal_without_output(
    tmp_path: Path,
):
    public = tmp_path / "public"
    public.mkdir()
    _write_csv(public / "train.csv", ("id", "has_cactus"), (("x.jpg", 1),))
    _write_csv(public / "sample_submission.csv", ("id", "has_cactus"), (("y.jpg", 0),))
    _write_zip(public / "train.zip", {"../escape.jpg": b"bad"})
    _write_zip(public / "test.zip", {"y.jpg": b"test"})

    with pytest.raises(ProductionWiringError, match="unsafe public zip member"):
        inspect_runtime_archives(public, "aerial-cactus-identification")
    destination = tmp_path / "runtime" / "input"
    with pytest.raises(ProductionWiringError, match="unsafe public zip member"):
        _stage_public_runtime(
            task_id="aerial-cactus-identification",
            public=public,
            destination=destination,
            records=_records(public),
        )
    assert not destination.exists()
    assert not (tmp_path / "escape.jpg").exists()


def test_baseline_preserves_symlink_virtualenv_interpreter(tmp_path: Path):
    environment = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    interpreter = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    provider = ReleasedInitialBaselineExecutor(
        task_id=TASK,
        reference_dir=REFERENCE,
        data_root=tmp_path / "data",
        python_executable=interpreter,
        process_runner=SpookyReleasedProcess(),
        runner_identity="test-venv-symlink-v1",
    )

    assert provider.python_executable == Path(os.path.abspath(interpreter))
