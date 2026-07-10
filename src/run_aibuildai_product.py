#!/usr/bin/env python3
"""Run the pinned AIBuildAI V1 product under frozen gateway and process limits."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from decimal import Decimal
from pathlib import Path
from typing import Any

try:
    from .integration_contract import ContractViolation, inspect_plugin, sha256_file
    from .run_grid import atomic_write_json
except ImportError:
    from integration_contract import ContractViolation, inspect_plugin, sha256_file
    from run_grid import atomic_write_json


DEFAULT_BINARY = Path(
    "/home/mohanganesh/aibuildai/tools/aibuildai-v1/"
    "aibuildai-linux-x86_64-v1.0.2/aibuildai"
)
EXPECTED_BINARY_SHA256 = "1b60d215e0800dbfaf17a8d974341b2e2c48d118eed4439b483e390b642515d0"
EXPECTED_ARCHIVE_SHA256 = "ea1c27e19dedeb85a65fe40749f3e51d5318ca0c45b2e4edcccf4429ad07bc79"
MODEL_ALIAS = "claude-sonnet-4-5-20250929"


class ProductRunError(RuntimeError):
    pass


def health(url: str) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            payload = json.load(response)
    except Exception as exc:
        raise ProductRunError(f"gateway health check failed for {url}") from exc
    if response.status != 200:
        raise ProductRunError(f"gateway is not healthy at {url}")
    return payload


def signal_group(process_group: int, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process_group, sig)


def _workflow_marker_seen(log_path: Path) -> bool:
    try:
        with log_path.open("rb") as handle:
            handle.seek(max(0, log_path.stat().st_size - 64 * 1024))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return False
    return "Workflow completed successfully" in tail or "WORKFLOW COMPLETED" in tail


def wait_and_clean_group(
    process: subprocess.Popen[Any], timeout_seconds: int, log_path: Path
) -> tuple[int, bool, bool, bool]:
    timed_out = False
    workflow_completed = False
    dashboard_stopped = False
    try:
        deadline = time.monotonic() + timeout_seconds
        while process.poll() is None:
            if _workflow_marker_seen(log_path):
                workflow_completed = True
                time.sleep(2)
                signal_group(process.pid, signal.SIGINT)
                dashboard_stopped = True
                break
            if time.monotonic() >= deadline:
                timed_out = True
                signal_group(process.pid, signal.SIGINT)
                break
            time.sleep(0.5)
        try:
            return_code = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            signal_group(process.pid, signal.SIGTERM)
            try:
                return_code = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                signal_group(process.pid, signal.SIGKILL)
                return_code = process.wait(timeout=5)
    finally:
        # The product dashboard has previously exited while leaving its bundled
        # Claude child alive. The child remains in this dedicated process group.
        signal_group(process.pid, signal.SIGTERM)
        time.sleep(0.2)
        signal_group(process.pid, signal.SIGKILL)
    workflow_completed = workflow_completed or _workflow_marker_seen(log_path)
    return return_code, timed_out, workflow_completed, dashboard_stopped


def safe_ledger_summary(ledger: dict[str, Any]) -> dict[str, Any]:
    return {
        "profile": ledger["profile"],
        "attempts_started": ledger["attempts_started"],
        "entries": [
            {
                "status": entry.get("status"),
                "http_status": entry.get("http_status"),
                "charged_inr": entry.get("charged_inr"),
                "accounting": entry.get("accounting"),
                "usage": entry.get("usage"),
                "policy_adjustments": entry.get("policy_adjustments"),
            }
            for entry in ledger.get("entries", [])
        ],
    }


def validate_transport_resume(
    manifest_path: Path,
    ledger: dict[str, Any],
    *,
    profile_id: str,
    binary_sha256: str,
    instruction_sha256: str,
    train_sha256: str,
    test_sha256: str,
) -> dict[str, Any]:
    """Authorize only a no-output rerun after an infrastructure rejection."""

    parent_path = manifest_path.resolve(strict=True)
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    expected = {
        "gateway_profile_id": profile_id,
        "aibuildai_binary_sha256": binary_sha256,
        "instruction_sha256": instruction_sha256,
        "source_train_sha256": train_sha256,
        "source_test_sha256": test_sha256,
    }
    if any(parent.get(key) != value for key, value in expected.items()):
        raise ProductRunError("transport-resume manifest does not match this frozen run")
    if (
        parent.get("state") != "completed_without_single_accepted_candidate"
        or parent.get("accepted_candidates")
        or parent.get("rejected_candidates")
    ):
        raise ProductRunError("transport resume requires a zero-candidate parent run")

    entries = ledger.get("entries")
    attempts = ledger.get("attempts_started")
    parent_ledger = parent.get("gateway_ledger") or {}
    if (
        not isinstance(entries, list)
        or not entries
        or attempts != len(entries)
        or parent_ledger.get("attempts_started") != attempts
        or parent_ledger != safe_ledger_summary(ledger)
    ):
        raise ProductRunError("transport-resume ledger is not the exact parent ledger")
    if any(
        entry.get("status") != "upstream_error"
        or entry.get("http_status") != 400
        or entry.get("accounting") != "worst_case_upper_bound"
        or entry.get("usage") is not None
        for entry in entries
    ):
        raise ProductRunError("transport resume is forbidden after any model output")

    manager = parent.get("manager_state") or {}
    manager_cost = manager.get("manager_cost") or {}
    if any(
        manager_cost.get(key, 0) != 0
        for key in (
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "input_tokens",
            "output_tokens",
        )
    ):
        raise ProductRunError("parent manager recorded model work; resume is forbidden")
    return {
        "reason": "provider_schema_transport_repair_after_zero_output_http_400",
        "parent_manifest": str(parent_path),
        "parent_manifest_sha256": sha256_file(parent_path),
        "prior_failed_attempts": attempts,
    }


def newest_run_directory(playground: Path, task_name: str, started_at: float) -> Path | None:
    root = playground / "code" / task_name
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir() and path.stat().st_mtime >= started_at - 5
    ] if root.exists() else []
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def audit_candidates(run_dir: Path | None) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if run_dir is None:
        return [], []
    accepted, rejected = [], []
    for path in sorted(run_dir.rglob("aibuildai_candidate.py")):
        try:
            report = inspect_plugin(
                path,
                artifact_kind="algorithm",
                required_function="build_model",
            )
        except (ContractViolation, OSError) as exc:
            rejected.append(
                {
                    "path": str(path.relative_to(run_dir)),
                    "reason": str(exc)[:1000],
                }
            )
        else:
            accepted.append(
                {
                    **report,
                    "path": str(path.relative_to(run_dir)),
                }
            )
    return accepted, rejected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--binary-sha256", default=EXPECTED_BINARY_SHA256)
    parser.add_argument("--task-name", default="spooky-aibuildai-sarvam-v1")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--playground-dir", required=True, type=Path)
    parser.add_argument(
        "--instruction",
        type=Path,
        default=Path("product/aibuildai_spooky_plugin_task.md"),
    )
    parser.add_argument("--profile-id", default="aibuildai-v1-spooky-candidate-v1")
    parser.add_argument("--expected-max-attempts", type=int, default=35)
    parser.add_argument("--expected-max-inr", default="21")
    parser.add_argument("--expected-max-completion-tokens", type=int, default=4096)
    parser.add_argument(
        "--ledger-dir",
        type=Path,
        default=Path("gateway/ledger"),
        help="budget-ledger directory (override only for an isolated mock replay)",
    )
    parser.add_argument(
        "--resume-after-transport-failure",
        type=Path,
        help="prior no-output manifest required to resume a used live profile",
    )
    parser.add_argument("--timeout-seconds", type=int, default=1300)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--filesystem-sandbox",
        type=Path,
        default=Path("scripts/run_fs_sandbox.py"),
    )
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.task_name):
        raise ProductRunError("task name contains unsafe characters")
    binary = args.binary.resolve(strict=True)
    instruction = args.instruction.resolve(strict=True)
    data_dir = args.data_dir.resolve(strict=True)
    train_path, test_path = data_dir / "train.csv", data_dir / "test.csv"
    if not train_path.is_file() or not test_path.is_file():
        raise ProductRunError("product data directory must contain train.csv and test.csv")
    if sha256_file(binary) != args.binary_sha256:
        raise ProductRunError("AIBuildAI binary hash mismatch")
    version = subprocess.run(
        [str(binary), "--version"], check=True, text=True, capture_output=True
    ).stdout.strip()
    if version != "aibuildai v1.0.2":
        raise ProductRunError(f"unexpected AIBuildAI version: {version}")

    anthropic_base = os.environ.get("ANTHROPIC_BASE_URL", "")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if anthropic_base.rstrip("/") != "http://127.0.0.1:18080" or not anthropic_key:
        raise ProductRunError("source the mode-600 AIBuildAI gateway runtime before launch")
    health("http://127.0.0.1:18080/health/liveliness")
    budget_health = health("http://127.0.0.1:18081/health")
    if not isinstance(budget_health, dict) or budget_health.get("profile_id") != args.profile_id:
        raise ProductRunError("running budget-forwarder profile does not match this product run")

    ledger_path = args.ledger_dir / f"{args.profile_id}.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    profile = ledger.get("profile", {})
    expected_nano = int(Decimal(args.expected_max_inr) * 1_000_000_000)
    checks = {
        "profile_id": args.profile_id,
        "max_attempts": args.expected_max_attempts,
        "max_nano_inr": expected_nano,
        "max_completion_tokens": args.expected_max_completion_tokens,
        "model": "sarvam-105b",
    }
    if any(profile.get(key) != value for key, value in checks.items()):
        raise ProductRunError("budget ledger does not match the frozen product profile")
    train_sha256 = sha256_file(train_path)
    test_sha256 = sha256_file(test_path)
    instruction_sha256 = sha256_file(instruction)
    resume_metadata = None
    if ledger.get("attempts_started") != 0:
        if args.resume_after_transport_failure is None:
            raise ProductRunError(
                "product profile is not fresh; never silently replay a generation run"
            )
        resume_metadata = validate_transport_resume(
            args.resume_after_transport_failure,
            ledger,
            profile_id=args.profile_id,
            binary_sha256=args.binary_sha256,
            instruction_sha256=instruction_sha256,
            train_sha256=train_sha256,
            test_sha256=test_sha256,
        )
        resume_metadata.update(
            {
                "gateway_code_sha256": sha256_file(Path("gateway/budget_forwarder.py")),
                "transport_contract_sha256": sha256_file(
                    Path("configs/sarvam_chat_transport_contract.json")
                ),
            }
        )
    elif args.resume_after_transport_failure is not None:
        raise ProductRunError("a fresh profile must not claim an infrastructure resume")

    sandbox_wrapper = args.filesystem_sandbox.resolve(strict=True)
    args.playground_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = Path("out/product_runs")
    evidence_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    log_path = args.log or evidence_dir / f"{args.task_name}-{run_id}.log"
    manifest_path = args.manifest or evidence_dir / f"{args.task_name}-{run_id}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(log_path.parent, 0o700)
    write_root = args.playground_dir.resolve() / "isolated" / run_id
    product_playground = write_root / "playground"
    sandbox_home = write_root / "home"
    sandbox_tmp = write_root / "tmp"
    sandbox_cache = write_root / "cache"
    for directory in (product_playground, sandbox_home, sandbox_tmp, sandbox_cache):
        directory.mkdir(parents=True, exist_ok=False)
    started_at = time.time()
    product_command = [
        str(binary),
        "--task-name",
        args.task_name,
        "--data-dir",
        str(data_dir),
        "--playground-dir",
        str(product_playground),
        "--instruction",
        f"@{instruction}",
        "--model",
        MODEL_ALIAS,
        "--num-candidates",
        "1",
        "--max-agent-calls",
        "3",
        "--run-budget-minutes",
        "8",
        "--pipeline-budget-minutes",
        "20",
        "--max-retries",
        "0",
        "--no-form",
    ]
    command = [
        str(Path(sys.executable).resolve()),
        str(sandbox_wrapper),
        "--allow-write",
        str(write_root),
        "--allow-write-file",
        "/dev/null",
        "--",
        *product_command,
    ]
    safe_command = [str(binary.name), *product_command[1:]]
    pre_manifest = {
        "schema_version": 1,
        "state": "running",
        "started_at_unix": started_at,
        "aibuildai_version": version,
        "aibuildai_binary_sha256": args.binary_sha256,
        "aibuildai_archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "instruction_sha256": instruction_sha256,
        "source_train_sha256": train_sha256,
        "source_test_sha256": test_sha256,
        "gateway_profile_id": args.profile_id,
        "gateway_ledger_path": str(ledger_path),
        "model_alias": MODEL_ALIAS,
        "command_without_credentials": safe_command,
        "log_path": str(log_path),
        "filesystem_sandbox": {
            "kind": "linux_landlock_write_allowlist",
            "wrapper_sha256": sha256_file(sandbox_wrapper),
            "write_root": str(write_root),
            "write_files": ["/dev/null"],
            "home": str(sandbox_home),
            "tmpdir": str(sandbox_tmp),
        },
    }
    if resume_metadata is not None:
        pre_manifest["infrastructure_resume"] = resume_metadata
    atomic_write_json(manifest_path, pre_manifest)
    environment = dict(os.environ)
    environment.update(
        {
            "CI": "1",
            "HOME": str(sandbox_home),
            "NO_COLOR": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INDEX": "1",
            "PIP_REQUIRE_VIRTUALENV": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TERM": "dumb",
            "TMPDIR": str(sandbox_tmp),
            "XDG_CACHE_HOME": str(sandbox_cache),
        }
    )
    with log_path.open("w", encoding="utf-8") as log_handle:
        os.chmod(log_path, 0o600)
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
            start_new_session=True,
        )
        return_code, timed_out, workflow_completed, dashboard_stopped = (
            wait_and_clean_group(process, args.timeout_seconds, log_path)
        )

    run_dir = newest_run_directory(product_playground, args.task_name, started_at)
    accepted, rejected = audit_candidates(run_dir)
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    manager_state = None
    if run_dir is not None:
        detailed = run_dir / "manager_state_detailed.json"
        if detailed.exists():
            raw = json.loads(detailed.read_text(encoding="utf-8"))
            manager_state = {
                "max_agent_calls": raw.get("max_agent_calls"),
                "num_candidates": raw.get("num_candidates"),
                "error_count": len(raw.get("errors") or []),
                "metrics": raw.get("metrics"),
                "manager_cost": raw.get("manager_cost"),
            }
    accepted_run = len(accepted) == 1 and not timed_out and (
        workflow_completed or return_code == 0
    )
    state = (
        "accepted_candidate"
        if accepted_run
        else "completed_without_single_accepted_candidate"
    )
    final_manifest = {
        **pre_manifest,
        "state": state,
        "finished_at_unix": time.time(),
        "wall_s": time.time() - started_at,
        "process_return_code": return_code,
        "timed_out": timed_out,
        "workflow_completed": workflow_completed,
        "dashboard_stopped": dashboard_stopped,
        "run_dir": str(run_dir) if run_dir else None,
        "accepted_candidates": accepted,
        "rejected_candidates": rejected,
        "manager_state": manager_state,
        "gateway_ledger": safe_ledger_summary(ledger),
    }
    atomic_write_json(manifest_path, final_manifest)
    print(
        f"state={state} return_code={return_code} attempts={ledger['attempts_started']} "
        f"accepted_candidates={len(accepted)} manifest={manifest_path}"
    )
    return 0 if state == "accepted_candidate" else 3


if __name__ == "__main__":
    raise SystemExit(main())
