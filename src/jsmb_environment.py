#!/usr/bin/env python3
"""Immutable execution-environment and dependency snapshots for JSMB-8.

The benchmark already stores ``environment_sha256`` and
``dependencies_sha256`` in every :class:`ClosedRun`.  This module makes those
hashes real: it creates two canonical, secret-free files before a campaign,
seals their exact bytes, and verifies the pair on the private grading host.

The snapshot deliberately omits hostnames, usernames, absolute interpreter
paths, environment variables, and command output other than a small allowlist
of hardware facts.  It never imports or reads a ``.env`` file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any


SNAPSHOT_VERSION = "jsmb-execution-snapshot-v1"
ENVIRONMENT_ROLE = "jsmb_execution_environment"
DEPENDENCIES_ROLE = "jsmb_execution_dependencies"
RECEIPT_ROLE = "jsmb_execution_snapshot_receipt"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_TEXT = re.compile(r"^[^\x00\r\n]{0,500}$")
_SECRET_RE = re.compile(
    r"(?i)(?:\bsk_[A-Za-z0-9_-]{16,}\b|\bKGAT_[A-Za-z0-9]{16,}\b|"
    r"bearer\s+[A-Za-z0-9._~+/-]{16,})"
)
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_PROJECT_PATTERNS = (
    # Bind the complete local runtime package, not only modules whose names
    # start with ``jsmb_``.  Track A imports the shared ``unified_*`` state and
    # scheduler modules.  A prefix-only manifest would therefore permit
    # unrecorded runtime drift in code that can change scientific decisions.
    "src/*.py",
    "benchmarks/jsmb_v1/__init__.py",
    "benchmarks/jsmb_v1/jsmb/*.py",
    "benchmarks/jsmb_v1/protocol/*.json",
    "configs/jsmb_sarvam_budget_profiles.json",
    "gateway/budget_forwarder.py",
    "gateway/jsmb_*.py",
    "gateway/litellm_config.yaml",
    "gateway/public_validator.py",
    "scripts/run_with_private_env.py",
    "scripts/start_aibuildai_gateway.sh",
    "scripts/start_jsmb_gateway.sh",
)


class SnapshotError(RuntimeError):
    """An execution snapshot is unsafe, incomplete, or changed after freeze."""


def _canonical_bytes(value: Any) -> bytes:
    try:
        return (
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SnapshotError("snapshot cannot be encoded as canonical JSON") from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
            raise SnapshotError(f"immutable execution snapshot drifted: {path.name}")
        return
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != payload:
                raise SnapshotError(f"execution snapshot raced with different bytes: {path.name}")
    finally:
        temporary.unlink(missing_ok=True)


def _reject_sensitive(value: Any, path: str = "snapshot") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if any(
                token in normalized
                for token in ("api_key", "authorization", "credential", "password", "secret", "token")
            ):
                raise SnapshotError(f"sensitive key is forbidden at {path}.{key}")
            _reject_sensitive(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_sensitive(item, f"{path}[{index}]")
        return
    if isinstance(value, str) and _SECRET_RE.search(value):
        raise SnapshotError(f"credential-shaped value is forbidden at {path}")


def _safe_text(value: Any, label: str) -> str:
    text = str(value).strip()
    if _SAFE_TEXT.fullmatch(text) is None:
        raise SnapshotError(f"{label} is not bounded single-line text")
    return text


def _memory_bytes() -> int | None:
    try:
        pages = int(os.sysconf("SC_PHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    total = pages * page_size
    return total if total > 0 else None


def _cpu_model() -> str | None:
    candidates: list[str] = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.casefold().startswith(("model name", "hardware")) and ":" in line:
                    candidates.append(line.split(":", 1)[1].strip())
                    break
        except OSError:
            pass
    if not candidates:
        processor = platform.processor().strip()
        if processor:
            candidates.append(processor)
    if not candidates:
        return None
    return _safe_text(candidates[0][:200], "CPU model")


CommandRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def _default_command_runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
        env={"PATH": os.environ.get("PATH", "")},
    )


def _gpu_inventory(command_runner: CommandRunner) -> dict[str, Any]:
    query = (
        "index,name,driver_version,memory.total"
    )
    try:
        completed = command_runner(
            (
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            )
        )
    except (OSError, subprocess.SubprocessError):
        return {"probe": "nvidia_smi", "available": False, "devices": []}
    if completed.returncode != 0:
        return {"probe": "nvidia_smi", "available": False, "devices": []}
    devices: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 4:
            raise SnapshotError("nvidia-smi returned an unexpected inventory schema")
        try:
            index = int(fields[0])
            memory_mib = int(fields[3])
        except ValueError as exc:
            raise SnapshotError("nvidia-smi returned a nonnumeric inventory field") from exc
        devices.append(
            {
                "index": index,
                "name": _safe_text(fields[1], "GPU name"),
                "driver_version": _safe_text(fields[2], "GPU driver"),
                "memory_mib": memory_mib,
            }
        )
    return {"probe": "nvidia_smi", "available": bool(devices), "devices": devices}


def build_environment_snapshot(
    *,
    threads: int = 8,
    gpu_device: int | None = None,
    command_runner: CommandRunner = _default_command_runner,
) -> dict[str, Any]:
    """Return a secret-free, deterministic snapshot of the execution host."""

    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 8:
        raise SnapshotError("threads must be an integer from one through eight")
    if gpu_device is not None and gpu_device not in {1, 2, 3}:
        raise SnapshotError("only score-blind-approved GPU 1, 2, or 3 may be frozen")
    inventory = _gpu_inventory(command_runner)
    if gpu_device is not None and not any(
        device["index"] == gpu_device for device in inventory["devices"]
    ):
        raise SnapshotError("selected GPU is absent from the score-blind hardware inventory")
    payload = {
        "schema_version": 1,
        "snapshot_version": SNAPSHOT_VERSION,
        "role": ENVIRONMENT_ROLE,
        "operating_system": {
            "system": _safe_text(platform.system(), "operating system"),
            "release": _safe_text(platform.release(), "kernel release"),
            "machine": _safe_text(platform.machine(), "machine architecture"),
        },
        "python": {
            "implementation": _safe_text(platform.python_implementation(), "Python implementation"),
            "version": _safe_text(platform.python_version(), "Python version"),
            "abi_flags": _safe_text(getattr(sys, "abiflags", ""), "Python ABI flags"),
            "byteorder": sys.byteorder,
        },
        "hardware": {
            "logical_cpu_count": os.cpu_count(),
            "physical_memory_bytes": _memory_bytes(),
            "cpu_model": _cpu_model(),
            "gpu_inventory": inventory,
        },
        "execution": {
            "mode": "cpu" if gpu_device is None else "gpu",
            "selected_gpu_index": gpu_device,
            "threads_per_process": threads,
            "thread_limits": {name: str(threads) for name in _THREAD_VARIABLES},
            "kaggle_auth_material_present": False,
            "private_data_present": False,
        },
    }
    _reject_sensitive(payload)
    return payload


def _project_files(project_root: Path) -> list[Path]:
    root = project_root.resolve()
    if project_root.is_symlink() or not root.is_dir():
        raise SnapshotError("project root is missing or is a symlink")
    found: dict[str, Path] = {}
    for pattern in _PROJECT_PATTERNS:
        for path in root.glob(pattern):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            found[relative] = path
    required = {
        "src/jsmb_track_a_production.py",
        "src/jsmb_track_b_production.py",
        "src/jsmb_finalize.py",
        "src/unified_scheduler.py",
        "src/unified_state.py",
        "benchmarks/jsmb_v1/__init__.py",
        "benchmarks/jsmb_v1/jsmb/integrity.py",
        "benchmarks/jsmb_v1/protocol/preregistration.json",
        "configs/jsmb_sarvam_budget_profiles.json",
    }
    missing = sorted(required - set(found))
    if missing:
        raise SnapshotError(f"dependency snapshot is missing required project files: {missing}")
    return [found[key] for key in sorted(found)]


def _file_manifest(root: Path, files: Sequence[Path]) -> list[dict[str, Any]]:
    resolved_root = root.resolve()
    rows: list[dict[str, Any]] = []
    for path in files:
        resolved = path.resolve()
        if path.is_symlink() or not resolved.is_file() or resolved_root not in resolved.parents:
            raise SnapshotError("dependency file escapes its immutable root")
        rows.append(
            {
                "path": resolved.relative_to(resolved_root).as_posix(),
                "bytes": resolved.stat().st_size,
                "sha256": _sha256_file(resolved),
            }
        )
    return rows


def _distribution_manifest() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for distribution in importlib.metadata.distributions():
        name = str(distribution.metadata.get("Name") or "").strip()
        version = str(distribution.version or "").strip()
        if not name or not version:
            continue
        identity = (name.casefold(), version)
        if identity in seen:
            continue
        seen.add(identity)
        metadata = distribution.read_text("METADATA")
        record = distribution.read_text("RECORD")
        rows.append(
            {
                "name": _safe_text(name[:200], "distribution name"),
                "version": _safe_text(version[:200], "distribution version"),
                "metadata_sha256": None if metadata is None else _sha256_bytes(metadata.encode("utf-8")),
                "record_sha256": None if record is None else _sha256_bytes(record.encode("utf-8")),
            }
        )
    return sorted(rows, key=lambda row: (str(row["name"]).casefold(), str(row["version"])))


def _git_reference(
    root: Path,
    *,
    identity: str,
    expected_commit: str,
    required_paths: Sequence[str],
    required: bool,
    command_runner: CommandRunner,
) -> dict[str, Any]:
    path = root.resolve()
    if root.is_symlink() or not path.is_dir():
        if required:
            raise SnapshotError(f"required {identity} reference checkout is missing")
        return {
            "identity": identity,
            "required": False,
            "present": False,
            "expected_commit": expected_commit,
        }
    try:
        head = command_runner(("git", "-C", str(path), "rev-parse", "HEAD"))
        dirty = command_runner(
            ("git", "-C", str(path), "status", "--porcelain", "--untracked-files=no")
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SnapshotError(f"{identity} Git identity could not be read") from exc
    commit = head.stdout.strip() if head.returncode == 0 else ""
    if commit != expected_commit:
        raise SnapshotError(
            f"{identity} commit drift: expected={expected_commit} actual={commit or 'unreadable'}"
        )
    if dirty.returncode != 0 or dirty.stdout.strip():
        raise SnapshotError(f"{identity} has tracked modifications")
    files = [path / relative for relative in required_paths]
    missing = [relative for relative, candidate in zip(required_paths, files) if not candidate.is_file()]
    if missing:
        raise SnapshotError(f"{identity} required files are missing: {missing}")
    return {
        "identity": identity,
        "required": required,
        "present": True,
        "commit": commit,
        "tracked_clean": True,
        "files": _file_manifest(path, files),
    }


def build_dependencies_snapshot(
    *,
    project_root: Path,
    datamaster_reference: Path,
    mlebench_reference: Path,
    aibuildai_reference: Path | None = None,
    command_runner: CommandRunner = _default_command_runner,
) -> dict[str, Any]:
    """Return exact code, package, and official-reference commitments."""

    prereg_path = project_root / "benchmarks/jsmb_v1/protocol/preregistration.json"
    try:
        prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
        pins = prereg["official_pins"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SnapshotError("frozen official dependency pins are unreadable") from exc
    project_files = _project_files(project_root)
    references = [
        _git_reference(
            datamaster_reference,
            identity="DataMaster",
            expected_commit=str(pins["datamaster_commit"]),
            required_paths=(
                "run.py",
                "playground/data_master/core/playground.py",
                "playground/search_dataset_tools/operate_submission/base_dataloader.py",
                "playground/search_dataset_tools/operate_submission/for_datanode.py",
                "playground/search_dataset_tools/operate_submission/_submission_utils.py",
            ),
            required=True,
            command_runner=command_runner,
        ),
        _git_reference(
            mlebench_reference,
            identity="MLE-Bench",
            expected_commit=str(pins["mle_bench_commit"]),
            required_paths=("mlebench/data.py", "mlebench/grade.py"),
            required=True,
            command_runner=command_runner,
        ),
    ]
    if aibuildai_reference is not None:
        references.append(
            _git_reference(
                aibuildai_reference,
                identity="AI-Build-AI-reference",
                expected_commit=str(pins["aibuildai_reference_commit"]),
                required_paths=("README.md",),
                required=False,
                command_runner=command_runner,
            )
        )
    payload = {
        "schema_version": 1,
        "snapshot_version": SNAPSHOT_VERSION,
        "role": DEPENDENCIES_ROLE,
        "python_runtime": {
            "implementation": _safe_text(platform.python_implementation(), "Python implementation"),
            "version": _safe_text(platform.python_version(), "Python version"),
            "executable_name": _safe_text(Path(sys.executable).name, "Python executable name"),
        },
        "project": {
            "manifest_rule": list(_PROJECT_PATTERNS),
            "files": _file_manifest(project_root, project_files),
        },
        "official_references": references,
        "python_distributions": _distribution_manifest(),
    }
    _reject_sensitive(payload)
    return payload


def _read_canonical(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        raise SnapshotError(f"{label} is missing or is not a regular file")
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict) or raw != _canonical_bytes(value):
        raise SnapshotError(f"{label} is not canonical JSON")
    _reject_sensitive(value, label)
    return value, raw


def validate_snapshot_pair(
    environment_path: Path,
    dependencies_path: Path,
    *,
    expected_environment_sha256: str | None = None,
    expected_dependencies_sha256: str | None = None,
) -> dict[str, str]:
    """Validate two canonical snapshot files and return their exact-byte hashes."""

    environment, environment_raw = _read_canonical(environment_path, "environment snapshot")
    dependencies, dependencies_raw = _read_canonical(dependencies_path, "dependencies snapshot")
    if (
        environment.get("schema_version") != 1
        or environment.get("snapshot_version") != SNAPSHOT_VERSION
        or environment.get("role") != ENVIRONMENT_ROLE
    ):
        raise SnapshotError("environment snapshot schema or role changed")
    if (
        dependencies.get("schema_version") != 1
        or dependencies.get("snapshot_version") != SNAPSHOT_VERSION
        or dependencies.get("role") != DEPENDENCIES_ROLE
    ):
        raise SnapshotError("dependencies snapshot schema or role changed")
    hashes = {
        "environment_sha256": _sha256_bytes(environment_raw),
        "dependencies_sha256": _sha256_bytes(dependencies_raw),
    }
    for name, expected in (
        ("environment_sha256", expected_environment_sha256),
        ("dependencies_sha256", expected_dependencies_sha256),
    ):
        if expected is not None:
            if _SHA256.fullmatch(expected) is None or hashes[name] != expected:
                raise SnapshotError(f"{name} differs from its closed-run commitment")
    return hashes


def validate_runtime_snapshot(
    *,
    snapshot_dir: Path,
    project_root: Path,
    datamaster_reference: Path,
    mlebench_reference: Path,
    aibuildai_reference: Path | None = None,
    threads: int = 8,
    gpu_device: int | None = None,
    expected_environment_sha256: str | None = None,
    expected_dependencies_sha256: str | None = None,
    command_runner: CommandRunner = _default_command_runner,
) -> dict[str, str]:
    """Prove that this process is the process frozen by ``snapshot_dir``.

    Pair validation alone proves only that two files still have the expected
    bytes.  It does not prove that the Python interpreter launching a campaign
    has the same packages (or even the same execution mode).  This stricter
    gate rebuilds both manifests with the *current* interpreter and compares
    their canonical bytes before returning a content-only binding for a
    scientific receipt.

    Paths are inputs to verification only.  They are deliberately absent from
    the returned mapping so campaign manifests do not make machine-local
    absolute-path claims.
    """

    root = snapshot_dir.resolve()
    if snapshot_dir.is_symlink() or not root.is_dir():
        raise SnapshotError("execution snapshot directory is missing or is a symlink")
    environment_path = root / "environment.json"
    dependencies_path = root / "dependencies.json"
    pair_hashes = validate_snapshot_pair(
        environment_path,
        dependencies_path,
        expected_environment_sha256=expected_environment_sha256,
        expected_dependencies_sha256=expected_dependencies_sha256,
    )
    _frozen_environment, environment_raw = _read_canonical(
        environment_path, "environment snapshot"
    )
    frozen_dependencies, dependencies_raw = _read_canonical(
        dependencies_path, "dependencies snapshot"
    )
    receipt, receipt_raw = _read_canonical(
        root / "snapshot.json", "execution snapshot receipt"
    )
    expected_receipt = {
        "schema_version": 1,
        "snapshot_version": SNAPSHOT_VERSION,
        "role": RECEIPT_ROLE,
        **pair_hashes,
    }
    if receipt != expected_receipt:
        raise SnapshotError("execution snapshot receipt does not bind the canonical pair")

    live_environment = build_environment_snapshot(
        threads=threads,
        gpu_device=gpu_device,
        command_runner=command_runner,
    )
    if _canonical_bytes(live_environment) != environment_raw:
        raise SnapshotError(
            "current runtime/environment differs from the frozen environment snapshot"
        )

    references = frozen_dependencies.get("official_references")
    if not isinstance(references, list):
        raise SnapshotError("dependency snapshot official references are invalid")
    identities = {
        item.get("identity") for item in references if isinstance(item, Mapping)
    }
    if not {"DataMaster", "MLE-Bench"}.issubset(identities):
        raise SnapshotError("dependency snapshot lacks the required official references")
    frozen_includes_aibuildai = "AI-Build-AI-reference" in identities
    if frozen_includes_aibuildai and aibuildai_reference is None:
        raise SnapshotError("frozen AI-Build-AI reference checkout is unavailable")
    live_dependencies = build_dependencies_snapshot(
        project_root=project_root,
        datamaster_reference=datamaster_reference,
        mlebench_reference=mlebench_reference,
        aibuildai_reference=(
            aibuildai_reference if frozen_includes_aibuildai else None
        ),
        command_runner=command_runner,
    )
    if _canonical_bytes(live_dependencies) != dependencies_raw:
        raise SnapshotError(
            "current interpreter/project dependencies differ from the frozen dependency snapshot"
        )
    # The pair hashes bind exact manifest bytes; the receipt hash additionally
    # proves which canonical pair receipt was presented at campaign launch.
    return {
        **pair_hashes,
        "snapshot_receipt_sha256": _sha256_bytes(receipt_raw),
    }


def freeze_snapshot(
    *,
    output_dir: Path,
    project_root: Path,
    datamaster_reference: Path,
    mlebench_reference: Path,
    aibuildai_reference: Path | None = None,
    threads: int = 8,
    gpu_device: int | None = None,
    command_runner: CommandRunner = _default_command_runner,
) -> dict[str, Any]:
    """Create or byte-identically resume the immutable execution snapshot."""

    environment = build_environment_snapshot(
        threads=threads, gpu_device=gpu_device, command_runner=command_runner
    )
    dependencies = build_dependencies_snapshot(
        project_root=project_root,
        datamaster_reference=datamaster_reference,
        mlebench_reference=mlebench_reference,
        aibuildai_reference=aibuildai_reference,
        command_runner=command_runner,
    )
    root = output_dir.resolve()
    environment_path = root / "environment.json"
    dependencies_path = root / "dependencies.json"
    environment_bytes = _canonical_bytes(environment)
    dependencies_bytes = _canonical_bytes(dependencies)
    _write_once(environment_path, environment_bytes)
    _write_once(dependencies_path, dependencies_bytes)
    hashes = validate_snapshot_pair(environment_path, dependencies_path)
    receipt = {
        "schema_version": 1,
        "snapshot_version": SNAPSHOT_VERSION,
        "role": RECEIPT_ROLE,
        **hashes,
    }
    _write_once(root / "snapshot.json", _canonical_bytes(receipt))
    return receipt


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--datamaster-reference", type=Path)
    parser.add_argument("--mlebench-reference", type=Path)
    parser.add_argument("--aibuildai-reference", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--gpu-device", type=int, choices=(1, 2, 3))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "freeze":
        if args.datamaster_reference is None or args.mlebench_reference is None:
            raise SnapshotError("freeze requires both official reference checkouts")
        result = freeze_snapshot(
            output_dir=args.output_dir,
            project_root=args.project_root,
            datamaster_reference=args.datamaster_reference,
            mlebench_reference=args.mlebench_reference,
            aibuildai_reference=args.aibuildai_reference,
            threads=args.threads,
            gpu_device=args.gpu_device,
        )
    else:
        result = validate_snapshot_pair(
            args.output_dir / "environment.json",
            args.output_dir / "dependencies.json",
        )
    sys.stdout.buffer.write(_canonical_bytes(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEPENDENCIES_ROLE",
    "ENVIRONMENT_ROLE",
    "SNAPSHOT_VERSION",
    "SnapshotError",
    "build_dependencies_snapshot",
    "build_environment_snapshot",
    "freeze_snapshot",
    "main",
    "validate_runtime_snapshot",
    "validate_snapshot_pair",
]
