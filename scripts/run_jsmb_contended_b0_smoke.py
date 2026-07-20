#!/usr/bin/env python3
"""Run one real released B0 task as contention-labeled engineering evidence.

This entry point deliberately cannot produce Track-A scientific evidence.  It
exists to exercise exact released DataMaster code on a shared GPU while other
users may be active, preserving the contention snapshot and marking the result
ineligible for final efficiency claims.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.jsmb_datasets import load_prepared_public
from src.jsmb_released_baseline import (
    GPU_POLICY_CONTENDED_ENGINEERING,
    ReleasedBaselineCensored,
    build_released_initial_baseline,
)
from src.jsmb_tasks import JSMB_TASK_IDS, sha256_file


ROLE = "contended_engineering_smoke_not_track_a"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def _write_once_json(path: Path, value: Any) -> None:
    payload = _canonical_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"immutable engineering artifact changed: {path.name}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _gpu_snapshot(index: int) -> dict[str, Any]:
    identity = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    if identity.returncode != 0 or not identity.stdout.strip():
        raise RuntimeError(f"physical GPU {index} is unavailable")
    fields = [part.strip() for part in identity.stdout.strip().split(",", 5)]
    if len(fields) != 6 or fields[0] != str(index):
        raise RuntimeError("nvidia-smi returned an unexpected physical GPU")
    processes = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
    )
    if processes.returncode != 0:
        raise RuntimeError(f"could not inspect processes on physical GPU {index}")
    process_rows: list[dict[str, Any]] = []
    for line in processes.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",", 2)]
        if len(parts) != 3:
            continue
        pid = int(parts[0])
        owner = subprocess.run(
            ["ps", "-o", "user=", "-p", str(pid)],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).stdout.strip()
        process_rows.append(
            {
                "pid": pid,
                "owner": owner or "unknown",
                "process_name": parts[1],
                "used_memory_mib": int(parts[2]),
            }
        )
    return {
        "captured_at": _utc_now(),
        "index": int(fields[0]),
        "uuid": fields[1],
        "name": fields[2],
        "memory_total_mib": int(fields[3]),
        "memory_used_mib": int(fields[4]),
        "utilization_percent": int(fields[5]),
        "compute_processes": process_rows,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True, choices=JSMB_TASK_IDS)
    parser.add_argument("--gpu-device", required=True, type=int, choices=range(4))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--python-executable", required=True, type=Path)
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=6, choices=range(1, 9))
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--memory-gib", type=int, default=24)
    return parser


def main() -> int:
    args = _parser().parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        finish_path = output / "engineering_result.json"
        if finish_path.exists():
            result = json.loads(finish_path.read_text(encoding="utf-8"))
            print(json.dumps(result, sort_keys=True))
            return 0 if result.get("status") == "completed" else 2

        prepared = load_prepared_public(args.data_root.resolve(), args.task_id)
        python_executable = Path(
            os.path.abspath(os.path.expanduser(os.fspath(args.python_executable)))
        )
        invocation = {
            "schema_version": 1,
            "scientific_role": ROLE,
            "eligible_for_track_a": False,
            "eligible_for_final_efficiency_claims": False,
            "contention_expected": True,
            "private_score_accessed": False,
            "sarvam_used": False,
            "task_id": args.task_id,
            "gpu_device": args.gpu_device,
            "data_root": str(args.data_root.resolve()),
            "reference_dir": str(args.reference_dir.resolve()),
            "output_dir": str(output),
            "python_executable": str(python_executable),
            "training_seed": args.training_seed,
            "threads": args.threads,
            "timeout_seconds": args.timeout_seconds,
            "memory_gib": args.memory_gib,
            "public_manifest_sha256": prepared.manifest.manifest_sha256,
            "public_tree_sha256": prepared.manifest.public_tree_sha256,
        }
        invocation["invocation_sha256"] = _sha256_json(invocation)
        _write_once_json(output / "engineering_invocation.json", invocation)
        gpu_before = output / "gpu_before.json"
        if not gpu_before.exists():
            _write_once_json(gpu_before, _gpu_snapshot(args.gpu_device))

        provider = build_released_initial_baseline(
            task_id=args.task_id,
            reference_dir=args.reference_dir.resolve(),
            data_root=args.data_root.resolve(),
            timeout_s=args.timeout_seconds,
            memory_gib=args.memory_gib,
            gpu_device=args.gpu_device,
            gpu_policy=GPU_POLICY_CONTENDED_ENGINEERING,
            python_executable=python_executable,
        )
        baseline_dir = output / "released_b0"
        try:
            run = provider.run(
                prepared=prepared,
                output_dir=baseline_dir,
                training_seed=args.training_seed,
                threads=args.threads,
            )
            status = "completed"
            detail = {
                "public_metric_value": run.public_metric_value,
                "costs": dict(run.costs),
                "submission_sha256": sha256_file(run.submission_path),
                "baseline_receipt_sha256": sha256_file(
                    baseline_dir / "receipt.json"
                ),
            }
        except ReleasedBaselineCensored as exc:
            status = "censored"
            detail = {
                "failure_class": type(exc).__name__,
                "failure_message": str(exc)[:500],
                "baseline_failure_sha256": sha256_file(
                    baseline_dir / "failure.json"
                ),
            }
        except Exception as exc:
            status = "failed"
            detail = {
                "failure_class": type(exc).__name__,
                "failure_message": str(exc)[:500],
            }

        result = {
            "schema_version": 1,
            "scientific_role": ROLE,
            "eligible_for_track_a": False,
            "eligible_for_final_efficiency_claims": False,
            "private_score_accessed": False,
            "status": status,
            "finished_at": _utc_now(),
            "invocation_sha256": invocation["invocation_sha256"],
            "gpu_after": _gpu_snapshot(args.gpu_device),
            **detail,
        }
        _write_once_json(finish_path, result)
        print(json.dumps(result, sort_keys=True))
        return 0 if status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
