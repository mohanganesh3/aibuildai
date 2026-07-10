from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run_with_private_env import PrivateEnvError, parse_private_env


def write_private(path: Path, text: str, mode: int = 0o600) -> None:
    path.write_text(text)
    path.chmod(mode)


def test_parser_requires_owner_only_mode_and_returns_only_allowlist(tmp_path: Path):
    path = tmp_path / ".env"
    write_private(path, "KAGGLE_API_TOKEN=unit-kaggle\nSARVAM_API_KEY=unit-sarvam\n")
    assert parse_private_env(
        path, allowed={"KAGGLE_API_TOKEN"}, required={"KAGGLE_API_TOKEN"}
    ) == {"KAGGLE_API_TOKEN": "unit-kaggle"}

    path.chmod(0o640)
    with pytest.raises(PrivateEnvError, match="mode 0600"):
        parse_private_env(path, allowed={"KAGGLE_API_TOKEN"})


def test_parser_rejects_shell_syntax_unknown_duplicate_and_missing(tmp_path: Path):
    path = tmp_path / ".env"
    write_private(path, "export KAGGLE_API_TOKEN=value\n")
    with pytest.raises(PrivateEnvError, match="invalid assignment syntax"):
        parse_private_env(path, allowed={"KAGGLE_API_TOKEN"})

    write_private(path, "UNAPPROVED=value\n")
    with pytest.raises(PrivateEnvError, match="unapproved variable"):
        parse_private_env(path, allowed={"KAGGLE_API_TOKEN"})

    write_private(path, "KAGGLE_API_TOKEN=one\nKAGGLE_API_TOKEN=two\n")
    with pytest.raises(PrivateEnvError, match="duplicate"):
        parse_private_env(path, allowed={"KAGGLE_API_TOKEN"})

    write_private(path, "SARVAM_API_KEY=value\n")
    with pytest.raises(PrivateEnvError, match="lacks required"):
        parse_private_env(
            path, allowed={"KAGGLE_API_TOKEN"}, required={"KAGGLE_API_TOKEN"}
        )


def test_cli_injects_only_selected_secret(tmp_path: Path):
    path = tmp_path / ".env"
    write_private(path, "KAGGLE_API_TOKEN=unit-kaggle\nSARVAM_API_KEY=unit-sarvam\n")
    project = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        str(project / "scripts/run_with_private_env.py"),
        "--env-file",
        str(path),
        "--allow",
        "KAGGLE_API_TOKEN",
        "--require",
        "KAGGLE_API_TOKEN",
        "--",
        sys.executable,
        "-c",
        (
            "import os,sys; "
            "sys.exit(0 if os.getenv('KAGGLE_API_TOKEN') == 'unit-kaggle' "
            "and 'SARVAM_API_KEY' not in os.environ else 1)"
        ),
    ]
    environment = dict(os.environ)
    environment["SARVAM_API_KEY"] = "parent-secret-must-be-removed"
    completed = subprocess.run(command, env=environment, check=False)
    assert completed.returncode == 0
