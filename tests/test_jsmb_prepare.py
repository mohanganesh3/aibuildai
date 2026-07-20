from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from benchmarks.jsmb_v1.jsmb import TaskSpec
from src.jsmb_mlebench import JSMB_TASKS, export_public_task
from src.jsmb_prepare import (
    classify_kaggle_failure,
    kaggle_credentials_present,
    prepare_jsmb8,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "jsmb_v1"
SECRET = "KGAT_unit_test_secret_that_must_never_be_recorded"


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def make_package(tmp_path: Path) -> Path:
    package = tmp_path / "package"
    (package / "protocol").mkdir(parents=True)
    (package / "provenance").mkdir()
    (package / "evidence").mkdir()
    shutil.copy(PACKAGE_ROOT / "protocol" / "tasks.json", package / "protocol/tasks.json")
    shutil.copy(
        PACKAGE_ROOT / "protocol" / "budgets.json", package / "protocol/budgets.json"
    )
    return package


def make_fake_kaggle(tmp_path: Path) -> Path:
    executable = tmp_path / "fake-kaggle"
    executable.write_text(
        f"""#!{sys.executable}
import json
import os
import pathlib
import sys
import zipfile

args = sys.argv[1:]
task = args[args.index('-c') + 1]
destination = pathlib.Path(args[args.index('-p') + 1])
with open(os.environ['FAKE_KAGGLE_LOG'], 'a', encoding='utf-8') as handle:
    handle.write(json.dumps(args) + '\\n')
secret = os.environ.get('KAGGLE_API_TOKEN', '')
print('untrusted-cli-output token=' + secret, file=sys.stderr)
if 'SARVAM_API_KEY' in os.environ:
    print('unrelated secret was forwarded', file=sys.stderr)
    raise SystemExit(9)
if task == os.environ.get('FAKE_BLOCKED_TASK'):
    print("403 Forbidden: You must accept this competition's rules before download", file=sys.stderr)
    raise SystemExit(1)
count = 2 if task == os.environ.get('FAKE_MULTI_TASK') else 1
for index in range(count):
    archive = destination / (task + ('' if index == 0 else '-extra') + '.zip')
    with zipfile.ZipFile(archive, 'w') as handle:
        handle.writestr('marker.txt', task)
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable


class FakePreparationBoundary:
    def __init__(self, *, fail_task: str | None = None):
        self.fail_task = fail_task
        self.calls: list[str] = []
        self.archive_paths: list[Path] = []

    def __call__(
        self, *, reference_dir: Path, data_dir: Path, task_id: str, archive: Path
    ) -> dict[str, object]:
        assert task_id in JSMB_TASKS
        assert archive.is_file() and archive.suffix == ".zip"
        self.calls.append(task_id)
        self.archive_paths.append(archive)
        if task_id == self.fail_task:
            raise RuntimeError("preparer failure with secret=" + SECRET)
        public = data_dir / task_id / "prepared/public"
        private = data_dir / task_id / "prepared/private"
        public.mkdir(parents=True, exist_ok=True)
        private.mkdir(parents=True, exist_ok=True)
        (public / "description.md").write_text("Public rules.\n", encoding="utf-8")
        (public / "train.csv").write_text("id,value\n1,x\n", encoding="utf-8")
        (private / "labels.csv").write_text("id,label\n2,secret\n", encoding="utf-8")
        return {"task_id": task_id, "archive_sha256": digest(task_id)}


class FakeMaterializer:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(
        self, *, package_root: Path, data_root: Path, task_id: str
    ) -> dict[str, object]:
        assert package_root.is_dir()
        assert (data_root / task_id / "prepared/public").is_dir()
        assert not (data_root / task_id / "prepared/private").exists()
        self.calls.append(task_id)
        return {
            "task_id": task_id,
            "public_split_sha256": digest(task_id + ":public"),
            "rules_sha256": digest(task_id + ":rules"),
            "task_manifest_sha256": digest(task_id + ":manifest"),
            "evidence_root": digest("evidence:" + task_id),
            "private_score_accessed": False,
        }


def environment(tmp_path: Path, **overrides: str) -> dict[str, str]:
    result = dict(os.environ)
    result.update(
        {
            "KAGGLE_API_TOKEN": SECRET,
            "SARVAM_API_KEY": "sk_unrelated_secret_must_not_be_forwarded",
            "FAKE_KAGGLE_LOG": str(tmp_path / "kaggle-invocations.jsonl"),
            "FAKE_BLOCKED_TASK": "",
            "FAKE_MULTI_TASK": "",
        }
    )
    result.update(overrides)
    return result


def test_all_eight_are_observable_rules_blocking_continues_and_secrets_never_escape(
    tmp_path: Path,
    capsys,
):
    fake_kaggle = make_fake_kaggle(tmp_path)
    fake_prepare = FakePreparationBoundary()
    fake_materialize = FakeMaterializer()
    package = make_package(tmp_path)
    status_path = tmp_path / "status.json"
    blocked = "jigsaw-toxic-comment-classification-challenge"

    status = prepare_jsmb8(
        reference_dir=tmp_path / "reference",
        private_data_dir=tmp_path / "private-host",
        public_export_root=tmp_path / "public-export",
        package_root=package,
        raw_workspace=tmp_path / "raw",
        status_path=status_path,
        kaggle_executable=str(fake_kaggle),
        kaggle_environment=environment(tmp_path, FAKE_BLOCKED_TASK=blocked),
        prepare_fn=fake_prepare,
        export_fn=export_public_task,
        materialize_fn=fake_materialize,
        now=lambda: 1234,
    )

    assert status["task_frame"] == list(JSMB_TASKS)
    assert [row["task_id"] for row in status["tasks"]] == list(JSMB_TASKS)
    assert status["task_count"] == 8
    assert status["counts"] == {
        "blocked_rules_acceptance_required": 1,
        "prepared": 7,
    }
    assert status["complete"] is False
    by_task = {row["task_id"]: row for row in status["tasks"]}
    assert by_task[blocked]["status"] == "blocked_rules_acceptance_required"
    assert blocked not in fake_prepare.calls
    assert len(fake_prepare.calls) == 7
    assert fake_materialize.calls.count(blocked) == 0
    assert all(fake_materialize.calls.count(task_id) == 2 for task_id in fake_prepare.calls)

    serialized = json.dumps(status, sort_keys=True)
    assert SECRET not in serialized
    assert SECRET not in status_path.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert SECRET not in captured.out
    assert SECRET not in captured.err
    invocations = [
        json.loads(line)
        for line in (tmp_path / "kaggle-invocations.jsonl").read_text().splitlines()
    ]
    assert len(invocations) == 8
    assert SECRET not in json.dumps(invocations)
    assert all("--force" in command and "--quiet" in command for command in invocations)

    for task_id in fake_prepare.calls:
        row = by_task[task_id]
        assert row["status"] == "prepared"
        assert row["download_request_count"] == 1
        assert row["observed_archive_count"] == 1
        assert row["raw_archive_deleted"] is True
        assert row["contains_private_labels"] is False
        spec_path = package / "provenance/task_specs" / f"{task_id}.json"
        task_spec = TaskSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
        assert task_spec.spec_id == row["task_spec_id"]
        assert task_spec.public_split_sha256 == digest(task_id + ":public")
        assert not (tmp_path / "public-export" / task_id / "prepared/private").exists()
    assert all(not archive.exists() for archive in fake_prepare.archive_paths)


def test_archive_cardinality_and_preparer_failure_do_not_abort_later_tasks(tmp_path: Path):
    fake_kaggle = make_fake_kaggle(tmp_path)
    failed_prepare_task = "nomad2018-predict-transparent-conductors"
    multi_task = "leaf-classification"
    fake_prepare = FakePreparationBoundary(fail_task=failed_prepare_task)
    status = prepare_jsmb8(
        reference_dir=tmp_path / "reference",
        private_data_dir=tmp_path / "private-host",
        public_export_root=tmp_path / "public-export",
        package_root=make_package(tmp_path),
        raw_workspace=tmp_path / "raw",
        kaggle_executable=str(fake_kaggle),
        kaggle_environment=environment(tmp_path, FAKE_MULTI_TASK=multi_task),
        prepare_fn=fake_prepare,
        export_fn=export_public_task,
        materialize_fn=FakeMaterializer(),
        now=lambda: 100,
    )
    by_task = {row["task_id"]: row for row in status["tasks"]}
    assert by_task[multi_task]["status"] == "archive_cardinality_violation"
    assert by_task[multi_task]["observed_archive_count"] == 2
    assert multi_task not in fake_prepare.calls
    assert by_task[failed_prepare_task]["status"] == "preparation_failed"
    assert SECRET not in json.dumps(status, sort_keys=True)
    assert status["tasks"][-1]["status"] == "prepared"
    assert status["counts"] == {
        "archive_cardinality_violation": 1,
        "preparation_failed": 1,
        "prepared": 6,
    }


def test_missing_environment_credentials_emits_all_eight_without_invoking_cli(
    tmp_path: Path,
):
    status = prepare_jsmb8(
        reference_dir=tmp_path / "reference",
        private_data_dir=tmp_path / "private-host",
        public_export_root=tmp_path / "public-export",
        package_root=tmp_path / "unused-package",
        raw_workspace=tmp_path / "raw",
        kaggle_executable=str(tmp_path / "must-not-run"),
        kaggle_environment={"PATH": os.environ.get("PATH", "")},
        now=lambda: 9,
    )
    assert kaggle_credentials_present({}) is False
    assert status["task_count"] == 8
    assert status["counts"] == {"blocked_missing_kaggle_credentials": 8}
    assert all(row["download_request_count"] == 0 for row in status["tasks"])
    assert status["credential_values_recorded"] is False


def test_kaggle_failure_classifier_is_static_and_rule_specific():
    assert (
        classify_kaggle_failure(
            "", "403: You must accept this competition's rules before download " + SECRET
        )
        == "blocked_rules_acceptance_required"
    )
    assert classify_kaggle_failure("", "500 server error " + SECRET) == "download_failed"
