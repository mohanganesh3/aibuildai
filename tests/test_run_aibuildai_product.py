from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.run_aibuildai_product import (
    ProductRunError,
    _workflow_marker_seen,
    audit_candidates,
    safe_ledger_summary,
    validate_transport_resume,
    wait_and_clean_group,
)


VALID_CANDIDATE = """\
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

def build_model(seed, threads):
    return make_pipeline(TfidfVectorizer(), LogisticRegression(random_state=seed))
"""


def test_safe_ledger_summary_excludes_request_identity_and_hashes():
    ledger = {
        "profile": {"profile_id": "mock"},
        "attempts_started": 1,
        "entries": [
            {
                "request_id": "must-not-copy",
                "body_sha256": "f" * 64,
                "status": "completed",
                "charged_inr": "0.1",
                "usage": {"prompt_tokens": 1},
                "policy_adjustments": {"max_tokens": {"requested": 10, "forwarded": 5}},
            }
        ],
    }
    summary = safe_ledger_summary(ledger)
    assert summary["attempts_started"] == 1
    assert "request_id" not in summary["entries"][0]
    assert "body_sha256" not in summary["entries"][0]


def test_transport_resume_requires_exact_zero_output_parent(tmp_path: Path):
    ledger = {
        "profile": {"profile_id": "profile"},
        "attempts_started": 1,
        "entries": [
            {
                "status": "upstream_error",
                "http_status": 400,
                "accounting": "worst_case_upper_bound",
            }
        ],
    }
    parent = {
        "state": "completed_without_single_accepted_candidate",
        "gateway_profile_id": "profile",
        "aibuildai_binary_sha256": "b" * 64,
        "instruction_sha256": "i" * 64,
        "source_train_sha256": "t" * 64,
        "source_test_sha256": "e" * 64,
        "accepted_candidates": [],
        "rejected_candidates": [],
        "gateway_ledger": safe_ledger_summary(ledger),
        "manager_state": {
            "manager_cost": {"input_tokens": 0, "output_tokens": 0, "turns": 1}
        },
    }
    path = tmp_path / "parent.json"
    path.write_text(json.dumps(parent))

    resume = validate_transport_resume(
        path,
        ledger,
        profile_id="profile",
        binary_sha256="b" * 64,
        instruction_sha256="i" * 64,
        train_sha256="t" * 64,
        test_sha256="e" * 64,
    )
    assert resume["prior_failed_attempts"] == 1
    assert len(resume["parent_manifest_sha256"]) == 64

    ledger["entries"][0]["usage"] = {"prompt_tokens": 1}
    parent["gateway_ledger"] = safe_ledger_summary(ledger)
    path.write_text(json.dumps(parent))
    with pytest.raises(ProductRunError, match="forbidden after any model output"):
        validate_transport_resume(
            path,
            ledger,
            profile_id="profile",
            binary_sha256="b" * 64,
            instruction_sha256="i" * 64,
            train_sha256="t" * 64,
            test_sha256="e" * 64,
        )


def test_candidate_audit_accepts_only_contract_file(tmp_path: Path):
    run = tmp_path / "run"
    good = run / "candidate_1" / "aibuildai_candidate.py"
    bad = run / "candidate_2" / "aibuildai_candidate.py"
    good.parent.mkdir(parents=True)
    bad.parent.mkdir(parents=True)
    good.write_text(VALID_CANDIDATE)
    bad.write_text("def build_model(seed, threads):\n    return open('data.csv')\n")
    accepted, rejected = audit_candidates(run)
    assert len(accepted) == 1
    assert accepted[0]["path"] == "candidate_1/aibuildai_candidate.py"
    assert len(rejected) == 1
    assert rejected[0]["path"] == "candidate_2/aibuildai_candidate.py"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_workflow_marker_stops_dashboard_process_group(tmp_path: Path):
    log_path = tmp_path / "product.log"
    script = (
        "import subprocess,sys,time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print('Workflow completed successfully', flush=True)\n"
        "time.sleep(60)\n"
    )
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        started = time.monotonic()
        _return_code, timed_out, completed, dashboard_stopped = wait_and_clean_group(
            process, 15, log_path
        )
    assert time.monotonic() - started < 10
    assert not timed_out
    assert completed
    assert dashboard_stopped
    assert _workflow_marker_seen(log_path)
