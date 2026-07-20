from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_jsmb_gateway_scripts_are_valid_shell_and_bind_frozen_allowlist():
    scripts = [
        ROOT / "scripts" / "start_aibuildai_gateway.sh",
        ROOT / "scripts" / "start_jsmb_gateway.sh",
    ]
    for script in scripts:
        completed = subprocess.run(
            ["bash", "-n", str(script)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr

    generic = scripts[0].read_text(encoding="utf-8")
    jsmb = scripts[1].read_text(encoding="utf-8")
    assert "SARVAM_BUDGET_CONFIG" in generic
    assert "configs/jsmb_sarvam_budget_profiles.json" in jsmb
    assert "load_budget_config" in jsmb and "profile_id" in jsmb
    assert "SARVAM_API_KEY" in jsmb
    assert "echo \"$SARVAM_API_KEY\"" not in jsmb
