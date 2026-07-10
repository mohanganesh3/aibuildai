from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run_fs_sandbox import SandboxError, landlock_abi


def landlock_available() -> bool:
    if platform.system() != "Linux":
        return False
    try:
        return landlock_abi() >= 1
    except (OSError, SandboxError):
        return False


@pytest.mark.skipif(not landlock_available(), reason="requires Linux Landlock")
def test_landlock_allows_declared_root_and_blocks_sibling(tmp_path: Path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    script = (
        "from pathlib import Path\n"
        f"Path({str(allowed / 'ok.txt')!r}).write_text('ok')\n"
        "try:\n"
        f"    Path({str(outside / 'blocked.txt')!r}).write_text('bad')\n"
        "except PermissionError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('outside write unexpectedly succeeded')\n"
        "Path('/dev/null').write_text('discarded')\n"
    )
    wrapper = Path(__file__).parents[1] / "scripts/run_fs_sandbox.py"
    subprocess.run(
        [
            sys.executable,
            str(wrapper),
            "--allow-write",
            str(allowed),
            "--allow-write-file",
            "/dev/null",
            "--",
            sys.executable,
            "-c",
            script,
        ],
        check=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert (allowed / "ok.txt").read_text() == "ok"
    assert not (outside / "blocked.txt").exists()
