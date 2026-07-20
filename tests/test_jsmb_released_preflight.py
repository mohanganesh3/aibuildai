from __future__ import annotations

import hashlib
import sys
import sysconfig
import venv
from pathlib import Path

from src.jsmb_released_preflight import probe_assets, probe_runtime


def test_offline_asset_preflight_records_exact_model_content_hash(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    asset = tmp_path / "torch/hub/checkpoints/resnet18-f37072fd.pth"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"frozen-model-weights")
    report = probe_assets("aerial-cactus-identification")
    assert report["all_present"] is True
    record = report["assets"][0]["files"][0]
    assert record["bytes"] == len(b"frozen-model-weights")
    assert record["sha256"] == hashlib.sha256(b"frozen-model-weights").hexdigest()


def test_runtime_preflight_audit_hook_denies_network_before_module_load():
    source = b"import socket\nsocket.create_connection(('example.com', 80), timeout=1)\n"
    report = probe_runtime(Path(sys.executable), (), source, None)
    module = report["module_load"]
    assert module["success"] is False
    assert module["network_denied"] is True
    assert module["network_attempts"]
    assert "JSMB score-blind preflight network denial" in module["error"]


def test_runtime_preflight_preserves_symlink_venv_identity(tmp_path: Path):
    environment = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    interpreter = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    purelib = Path(
        sysconfig.get_path(
            "purelib",
            vars={
                "base": str(environment),
                "platbase": str(environment),
            },
        )
    )
    purelib.mkdir(parents=True, exist_ok=True)
    (purelib / "jsmb_venv_only.py").write_text("VALUE = 1\n", encoding="utf-8")

    report = probe_runtime(
        interpreter,
        ("jsmb_venv_only",),
        b"import jsmb_venv_only\n",
        None,
    )

    assert report["availability"]["jsmb_venv_only"] is True
    assert report["module_load"]["success"] is True
