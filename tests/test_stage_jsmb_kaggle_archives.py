from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.stage_jsmb_kaggle_archives import TASKS, main


def test_archive_stager_records_all_tasks_without_cli_output(tmp_path: Path, monkeypatch):
    stage = tmp_path / "stage"
    project = tmp_path / "project"
    env_file = tmp_path / ".env"
    kaggle_python = tmp_path / "kaggle-venv/bin/python"

    def fake_run(command, **kwargs):
        assert kwargs["stdout"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.DEVNULL
        if "download" in command:
            task_id = command[command.index("download") + 1]
            destination = Path(command[command.index("--path") + 1])
            (destination / f"{task_id}.zip").write_bytes(task_id.encode("ascii"))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stage_jsmb_kaggle_archives.py",
            "--stage-root",
            str(stage),
            "--project-root",
            str(project),
            "--env-file",
            str(env_file),
            "--kaggle-python",
            str(kaggle_python),
        ],
    )

    assert main() == 0
    receipt = json.loads((stage / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["downloaded_count"] == len(TASKS) == 8
    assert receipt["extracted"] is False
    assert receipt["private_data_copied_to_gpu"] is False
    assert all(row["status"] == "downloaded_archive_only" for row in receipt["tasks"])
    for task_id in TASKS:
        archive = stage / task_id / f"{task_id}.zip"
        assert archive.is_file()
        assert archive.stat().st_mode & 0o777 == 0o400
