#!/usr/bin/env python3
"""Outcome-blind, write-once Track-A to Track-B input materialization.

Track B consumes the *fixed* ``M`` A-open profile for its four preregistered
tasks and three agent seeds.  This module is the only bridge from a completed
Track-A campaign into that input tree.  It deliberately has no provider,
network, grading, or score-selection interface.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from benchmarks.jsmb_v1.jsmb.models import CellObservation, ClosedRun
from src.jsmb_aopen import compile_candidate, parse_designer_response
from src.jsmb_aopen_runner import _verify_bundle
from src.jsmb_track_a import ARMS
from src.jsmb_track_a_production import (
    CAMPAIGN_ID as TRACK_A_CAMPAIGN_ID,
    SCHEMA_VERSION as TRACK_A_SCHEMA_VERSION,
    _block_evidence_root,
)
from src.jsmb_track_b import canonical_json, stable_hash
from src.jsmb_track_b_production import _task_context
from src.jsmb_track_b_runner import (
    EXPECTED_TRACK_A_RUNS,
    LOCKED_MODEL_STATES,
    LOCKED_TASKS,
    LOCKED_TRACK_A_ARMS,
    LOCKED_TRACK_A_TASKS,
)


MATERIALIZER_VERSION = "jsmb-track-a-to-track-b-inputs-v1"
ROOT_MANIFEST_NAME = "materialization_manifest.json"
RUN_RECORDS_NAME = "track_a_run_records.jsonl"
EXPECTED_BLOCKS = 24
EXPECTED_BUNDLES = 12
MAX_BUNDLE_FILE_BYTES = 128 * 1024 * 1024
MAX_BUNDLE_BYTES = 512 * 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SECRET_RES = (
    re.compile(rb"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(rb"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(rb"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}"),
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "credential",
        "credentials",
        "ground_truth",
        "password",
        "private",
        "private_data",
        "private_label",
        "private_labels",
        "private_path",
        "private_score",
        "secret",
        "test_labels",
        "token",
        "y_private",
        "y_test",
    }
)
_SENSITIVE_PATH_PARTS = frozenset(
    {
        ".env",
        "credential",
        "credentials",
        "private",
        "private_labels",
        "secret",
        "secrets",
        "test_labels",
    }
)


class TrackBInputMaterializationError(RuntimeError):
    """Track-A closure or A-open input evidence is incomplete or changed."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_line(value: Any) -> bytes:
    return canonical_json(value) + b"\n"


def _absolute(path: str | Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _reject_symlink_chain(path: Path, *, allow_missing: bool = False) -> None:
    current = _absolute(path)
    first = True
    while True:
        if current.exists() or current.is_symlink():
            if current.is_symlink():
                raise TrackBInputMaterializationError(
                    f"materializer path may not traverse a symlink: {path}"
                )
        elif not allow_missing:
            raise TrackBInputMaterializationError(f"required path is missing: {path}")
        if current.parent == current:
            break
        first = False
        current = current.parent
        allow_missing = allow_missing and first


def _safe_directory(path: Path, label: str) -> Path:
    result = _absolute(path)
    _reject_symlink_chain(result)
    if not result.is_dir():
        raise TrackBInputMaterializationError(f"{label} must be a regular directory")
    return result


def _safe_file(path: Path, label: str, *, ceiling: int | None = None) -> Path:
    result = _absolute(path)
    _reject_symlink_chain(result)
    if not result.is_file():
        raise TrackBInputMaterializationError(f"{label} must be a regular file")
    if ceiling is not None and result.stat().st_size > ceiling:
        raise TrackBInputMaterializationError(f"{label} exceeds its byte ceiling")
    return result


def _read_canonical_object(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    source = _safe_file(path, label, ceiling=64 * 1024 * 1024)
    raw = source.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrackBInputMaterializationError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict) or raw != _canonical_line(value):
        raise TrackBInputMaterializationError(f"{label} must be a canonical JSON object")
    return value, raw


def _read_canonical_jsonl(path: Path, label: str) -> tuple[list[dict[str, Any]], bytes]:
    source = _safe_file(path, label, ceiling=256 * 1024 * 1024)
    raw = source.read_bytes()
    rows: list[dict[str, Any]] = []
    if not raw or not raw.endswith(b"\n"):
        raise TrackBInputMaterializationError(f"{label} must be nonempty canonical JSONL")
    for line in raw.splitlines(keepends=True):
        try:
            value = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TrackBInputMaterializationError(f"{label} contains invalid JSON") from exc
        if not isinstance(value, dict) or line != _canonical_line(value):
            raise TrackBInputMaterializationError(f"{label} is not canonical JSONL")
        rows.append(value)
    return rows, raw


def _reject_sensitive(value: Any, path: str = "value") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if normalized in _SENSITIVE_KEYS or normalized.startswith("private_"):
                raise TrackBInputMaterializationError(
                    f"private/secret-shaped field is forbidden at {path}.{key}"
                )
            _reject_sensitive(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_sensitive(item, f"{path}[{index}]")
    elif isinstance(value, str):
        encoded = value.encode("utf-8", errors="ignore")
        if any(pattern.search(encoded) for pattern in _SECRET_RES):
            raise TrackBInputMaterializationError(
                f"credential-shaped value is forbidden at {path}"
            )


def _assert_not_archive_root(root: Path) -> None:
    for part in root.parts:
        normalized = part.casefold()
        if normalized in {"archive", "archives", "archived"} or normalized.startswith(
            ("archive-", "archive_", "archived-", "archived_")
        ):
            raise TrackBInputMaterializationError(
                "Track-B inputs may not be materialized from an archive root"
            )


def _walk_regular_files(root: Path) -> tuple[Path, ...]:
    files: list[Path] = []
    for current, directories, names in os.walk(root, followlinks=False):
        base = Path(current)
        for name in tuple(directories) + tuple(names):
            path = base / name
            if path.is_symlink():
                raise TrackBInputMaterializationError(
                    f"input tree contains a symlink: {path.relative_to(root)}"
                )
        for name in names:
            path = base / name
            if not path.is_file():
                raise TrackBInputMaterializationError(
                    f"input tree contains a non-regular file: {path.relative_to(root)}"
                )
            files.append(path)
    return tuple(sorted(files, key=lambda item: item.relative_to(root).as_posix()))


def _terminal_receipt_paths(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in _walk_regular_files(root)
        if path.name == "campaign_receipt.json"
    }


def _verify_campaign_receipt(
    receipt: Mapping[str, Any], *, task_id: str, agent_seed: int, block_root: Path
) -> None:
    unsigned = dict(receipt)
    recorded = unsigned.pop("receipt_sha256", None)
    if not isinstance(recorded, str) or recorded != stable_hash(unsigned):
        raise TrackBInputMaterializationError("Track-A campaign receipt self-hash is invalid")
    success = receipt.get("successful_arms")
    failed = receipt.get("failed_arms")
    if (
        receipt.get("schema_version") != TRACK_A_SCHEMA_VERSION
        or receipt.get("campaign_id") != TRACK_A_CAMPAIGN_ID
        or receipt.get("task_id") != task_id
        or receipt.get("agent_seed") != agent_seed
        or receipt.get("status") not in {"complete", "failed"}
        or not isinstance(success, list)
        or not isinstance(failed, list)
        or len(success) != len(set(success))
        or len(failed) != len(set(failed))
        or set(success) & set(failed)
        or set(success) | set(failed) != set(LOCKED_TRACK_A_ARMS)
        or receipt.get("block_evidence_root") != _block_evidence_root(block_root)
    ):
        raise TrackBInputMaterializationError(
            "Track-A terminal block identity, arm partition, or evidence root changed"
        )
    if receipt.get("status") == "complete" and (
        set(success) != set(LOCKED_TRACK_A_ARMS) or failed
    ):
        raise TrackBInputMaterializationError("complete Track-A block has failed arms")


def _verify_closure(
    block_root: Path,
    *,
    task_id: str,
    agent_seed: int,
    arm: str,
    successful_arms: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = block_root / "arms" / arm / "closure.json"
    value, raw = _read_canonical_object(path, f"{task_id}/{agent_seed}/{arm} closure")
    try:
        closed = ClosedRun.from_dict(value["closed_run"])
        observations = tuple(CellObservation.from_dict(item) for item in value["observations"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TrackBInputMaterializationError("Track-A closure model is invalid") from exc
    if (
        value.get("arm") != arm
        or closed.task_id != task_id
        or closed.arm != arm
        or closed.agent_seed != agent_seed
        or not observations
    ):
        raise TrackBInputMaterializationError("Track-A closure identity changed")
    selected = [item for item in observations if item.observation_id == closed.selected_observation_id]
    if len(selected) != 1:
        raise TrackBInputMaterializationError("Track-A closure does not select exactly one observation")
    selected_observation = selected[0]
    expected_success = selected_observation.status == "complete"
    if expected_success != (arm in successful_arms):
        raise TrackBInputMaterializationError(
            "Track-A campaign arm partition differs from the selected observation status"
        )
    relative = Path(str(value.get("artifact_relative", "")))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise TrackBInputMaterializationError("Track-A closure artifact path is unsafe")
    artifact = _safe_file(block_root / "arms" / arm / relative, "closed Track-A artifact")
    artifact_sha = _sha256_bytes(artifact.read_bytes())
    if (
        artifact_sha != value.get("artifact_sha256")
        or artifact_sha != closed.submission_sha256
    ):
        raise TrackBInputMaterializationError("Track-A closed artifact hash changed")
    closure_record = {
        "arm": arm,
        "closure_relative_path": path.relative_to(block_root).as_posix(),
        "closure_file_sha256": _sha256_bytes(raw),
        "run_id": closed.run_id,
        "selected_status": selected_observation.status,
    }
    run_record = {
        **closed.to_dict(),
        "status": selected_observation.status,
        "failure_class": selected_observation.failure_class,
        "campaign_id": TRACK_A_CAMPAIGN_ID,
        "block_evidence_root": None,
        "campaign_receipt_file_sha256": None,
        "closure_file_sha256": _sha256_bytes(raw),
    }
    return closure_record, run_record


def _verify_profile_bundle(
    directory: Path, *, task_id: str, agent_seed: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    directory = _safe_directory(directory, "fixed arm-M manager_designer profile")
    files = _walk_regular_files(directory)
    total = 0
    copied: list[dict[str, Any]] = []
    for path in files:
        relative = path.relative_to(directory)
        if len(relative.parts) != 1:
            raise TrackBInputMaterializationError("A-open bundle must be a flat registered bundle")
        if relative.name.casefold() in _SENSITIVE_PATH_PARTS:
            raise TrackBInputMaterializationError("A-open bundle has a private/secret-shaped path")
        data = _safe_file(path, "A-open bundle artifact", ceiling=MAX_BUNDLE_FILE_BYTES).read_bytes()
        total += len(data)
        if total > MAX_BUNDLE_BYTES:
            raise TrackBInputMaterializationError("A-open bundle exceeds its aggregate byte ceiling")
        if any(pattern.search(data) for pattern in _SECRET_RES):
            raise TrackBInputMaterializationError("A-open bundle contains credential-shaped content")
        if path.suffix == ".json":
            try:
                value = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise TrackBInputMaterializationError("A-open bundle JSON is invalid") from exc
            if data != _canonical_line(value):
                raise TrackBInputMaterializationError("A-open bundle JSON is noncanonical")
            _reject_sensitive(value, f"bundle.{relative.name}")
        copied.append(
            {
                "source_name": relative.as_posix(),
                "sha256": _sha256_bytes(data),
                "bytes": len(data),
            }
        )
    config, _ = _read_canonical_object(directory / "config.json", "A-open config")
    invocation = config.get("invocation")
    context = _task_context(task_id)
    if (
        not isinstance(invocation, Mapping)
        or invocation.get("planner_mode") != "manager_designer"
        or invocation.get("agent_seed") != agent_seed
        or invocation.get("task") != context.to_dict()
    ):
        raise TrackBInputMaterializationError(
            "Track-B requires the exact fixed manager_designer task/seed profile"
        )
    try:
        verified = _verify_bundle(directory, invocation=dict(invocation))
        plan_value, _ = _read_canonical_object(directory / "plan.json", "A-open plan")
        plan = parse_designer_response(plan_value, expected_task=context)
    except Exception as exc:
        raise TrackBInputMaterializationError("A-open bundle failed hash/compiler verification") from exc
    if (
        verified.algorithm_manifest.task_id != task_id
        or verified.algorithm_manifest.agent_seed != agent_seed
        or tuple(item.candidate_id for item in plan.candidates) != LOCKED_MODEL_STATES
    ):
        raise TrackBInputMaterializationError("A-open bundle candidate coverage changed")
    tuning_path = _safe_file(
        directory / "tuning_history.json", "A-open tuning history", ceiling=16 * 1024 * 1024
    )
    try:
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrackBInputMaterializationError("A-open tuning history is invalid") from exc
    completed: dict[str, int] = {}
    for candidate in plan.candidates:
        count = 0
        for record in tuning if isinstance(tuning, list) else ():
            if not isinstance(record, Mapping) or record.get("candidate_id") != candidate.candidate_id:
                continue
            if record.get("status") != "complete":
                continue
            rung = record.get("tuning_rung")
            if isinstance(rung, bool) or not isinstance(rung, int) or record.get("preset") != candidate.preset:
                raise TrackBInputMaterializationError("A-open completed tuning rung is invalid")
            compiled = compile_candidate(plan, candidate.candidate_id, rung)
            if record.get("plugin_sha256") != compiled.artifact_hashes["plugin_py"]:
                raise TrackBInputMaterializationError("A-open completed rung is not compiler-bound")
            count += 1
        if count < 1:
            raise TrackBInputMaterializationError(
                f"A-open candidate {candidate.candidate_id} has no completed public rung"
            )
        completed[candidate.candidate_id] = count
    return copied, completed


def _copy_bytes_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(path, 0o400)


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in _walk_regular_files(root)
    }


def _commit_or_verify(output_root: Path, expected: Mapping[str, bytes]) -> None:
    parent = output_root.parent
    _reject_symlink_chain(parent, allow_missing=True)
    parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_chain(parent)
    if output_root.exists() or output_root.is_symlink():
        if output_root.is_symlink() or not output_root.is_dir():
            raise TrackBInputMaterializationError("existing Track-B input root is unsafe")
        actual = _tree_bytes(output_root)
        if actual != dict(expected):
            raise TrackBInputMaterializationError(
                "existing Track-B materialization is partial or byte-different"
            )
        return
    staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.staging.", dir=parent))
    try:
        for relative, data in sorted(expected.items()):
            _copy_bytes_once(staging / relative, data)
        try:
            os.rename(staging, output_root)
        except OSError as exc:
            raise TrackBInputMaterializationError(
                "Track-B input root appeared concurrently"
            ) from exc
        descriptor = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def materialize_track_b_inputs(
    track_a_root: str | Path, output_root: str | Path
) -> dict[str, Any]:
    """Materialize the fixed twelve arm-M bundles and exact Track-A closure frame."""

    source = _safe_directory(Path(track_a_root), "Track-A campaign root")
    destination = _absolute(output_root)
    _assert_not_archive_root(source)
    try:
        common = Path(os.path.commonpath((source, destination)))
    except ValueError as exc:
        raise TrackBInputMaterializationError("source/destination paths are incompatible") from exc
    if common in {source, destination}:
        raise TrackBInputMaterializationError("source and destination trees must be disjoint")

    campaign, campaign_raw = _read_canonical_object(source / "campaign.json", "Track-A campaign")
    if (
        campaign.get("schema_version") != TRACK_A_SCHEMA_VERSION
        or campaign.get("campaign_id") != TRACK_A_CAMPAIGN_ID
    ):
        raise TrackBInputMaterializationError("source is not the fresh frozen Track-A campaign")
    _reject_sensitive(campaign, "campaign")

    expected_receipts = {
        f"{task}/agent-seed-{seed}/campaign_receipt.json"
        for task in LOCKED_TRACK_A_TASKS
        for seed in (0, 1, 2)
    }
    actual_receipts = _terminal_receipt_paths(source)
    if len(actual_receipts) != EXPECTED_BLOCKS or actual_receipts != expected_receipts:
        raise TrackBInputMaterializationError(
            "Track-A campaign must contain exactly the canonical 24 terminal blocks"
        )

    blocks: list[dict[str, Any]] = []
    rows_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    source_roots_before: dict[tuple[str, int], str] = {}
    bundle_sources: dict[tuple[str, int], tuple[Path, list[dict[str, Any]], dict[str, int]]] = {}
    for task_id in LOCKED_TRACK_A_TASKS:
        for agent_seed in (0, 1, 2):
            block_root = _safe_directory(
                source / task_id / f"agent-seed-{agent_seed}", "Track-A block root"
            )
            receipt, receipt_raw = _read_canonical_object(
                block_root / "campaign_receipt.json", "Track-A campaign receipt"
            )
            _verify_campaign_receipt(
                receipt, task_id=task_id, agent_seed=agent_seed, block_root=block_root
            )
            block_evidence_root = str(receipt["block_evidence_root"])
            source_roots_before[(task_id, agent_seed)] = block_evidence_root
            successful = set(str(item) for item in receipt["successful_arms"])
            closures: list[dict[str, Any]] = []
            closed_ledger_rows, _ = _read_canonical_jsonl(
                block_root / "closed_runs.jsonl", "Track-A closed-run ledger"
            )
            try:
                closed_ledger = [ClosedRun.from_dict(item) for item in closed_ledger_rows]
            except Exception as exc:
                raise TrackBInputMaterializationError("Track-A closed-run ledger is invalid") from exc
            for arm in LOCKED_TRACK_A_ARMS:
                closure, row = _verify_closure(
                    block_root,
                    task_id=task_id,
                    agent_seed=agent_seed,
                    arm=arm,
                    successful_arms=successful,
                )
                if sum(item.run_id == row["run_id"] for item in closed_ledger) != 1:
                    raise TrackBInputMaterializationError(
                        "Track-A closure is absent or duplicated in its closed-run ledger"
                    )
                row["block_evidence_root"] = block_evidence_root
                row["campaign_receipt_file_sha256"] = _sha256_bytes(receipt_raw)
                key = (task_id, arm, agent_seed)
                if key in rows_by_key:
                    raise TrackBInputMaterializationError("Track-A run coverage is duplicated")
                rows_by_key[key] = row
                closures.append(closure)
            if len(closed_ledger) != len(LOCKED_TRACK_A_ARMS):
                raise TrackBInputMaterializationError("Track-A closed-run ledger is not five-arm exact")
            blocks.append(
                {
                    "task_id": task_id,
                    "agent_seed": agent_seed,
                    "status": receipt["status"],
                    "campaign_receipt_relative_path": (
                        block_root / "campaign_receipt.json"
                    ).relative_to(source).as_posix(),
                    "campaign_receipt_file_sha256": _sha256_bytes(receipt_raw),
                    "campaign_receipt_content_sha256": receipt["receipt_sha256"],
                    "block_evidence_root": block_evidence_root,
                    "closures": closures,
                }
            )
            if task_id in LOCKED_TASKS:
                profile = block_root / "arms" / "M" / "production" / "model" / "profile"
                files, completed = _verify_profile_bundle(
                    profile, task_id=task_id, agent_seed=agent_seed
                )
                bundle_sources[(task_id, agent_seed)] = (profile, files, completed)

    expected_run_keys = {
        (task, arm, seed)
        for task in LOCKED_TRACK_A_TASKS
        for arm in LOCKED_TRACK_A_ARMS
        for seed in (0, 1, 2)
    }
    if len(rows_by_key) != EXPECTED_TRACK_A_RUNS or set(rows_by_key) != expected_run_keys:
        raise TrackBInputMaterializationError("Track-A run records are not the exact 120-row frame")
    if len(bundle_sources) != EXPECTED_BUNDLES:
        raise TrackBInputMaterializationError("Track-B A-open inputs are not the fixed twelve bundles")

    expected_files: dict[str, bytes] = {}
    bundle_records: list[dict[str, Any]] = []
    for task_id in LOCKED_TASKS:
        for agent_seed in (0, 1, 2):
            profile, file_records, completed = bundle_sources[(task_id, agent_seed)]
            copied_files: list[dict[str, Any]] = []
            for record in file_records:
                source_name = str(record["source_name"])
                data = _safe_file(
                    profile / source_name,
                    "A-open source artifact",
                    ceiling=MAX_BUNDLE_FILE_BYTES,
                ).read_bytes()
                if _sha256_bytes(data) != record["sha256"] or len(data) != record["bytes"]:
                    raise TrackBInputMaterializationError("A-open source bundle changed while copying")
                relative = f"{task_id}/agent-seed-{agent_seed}/{source_name}"
                if relative in expected_files:
                    raise TrackBInputMaterializationError("Track-B copied bundle coverage is duplicated")
                expected_files[relative] = data
                copied_files.append(
                    {
                        "path": relative,
                        "sha256": record["sha256"],
                        "bytes": record["bytes"],
                    }
                )
            bundle_records.append(
                {
                    "task_id": task_id,
                    "agent_seed": agent_seed,
                    "fixed_source_arm": "M",
                    "source_profile_relative_path": (
                        profile.relative_to(source).as_posix()
                    ),
                    "completed_public_rungs_per_candidate": completed,
                    "files": copied_files,
                    "files_root_sha256": stable_hash(copied_files),
                }
            )

    ordered_rows = [
        rows_by_key[(task, arm, seed)]
        for task in LOCKED_TRACK_A_TASKS
        for arm in LOCKED_TRACK_A_ARMS
        for seed in (0, 1, 2)
    ]
    run_records_bytes = b"".join(_canonical_line(row) for row in ordered_rows)
    expected_files[RUN_RECORDS_NAME] = run_records_bytes
    payload = {
        "schema_version": 1,
        "materializer_version": MATERIALIZER_VERSION,
        "role": "outcome_blind_track_a_to_track_b_input_root",
        "source_campaign_id": TRACK_A_CAMPAIGN_ID,
        "source_campaign_file_sha256": _sha256_bytes(campaign_raw),
        "source_campaign_content_sha256": stable_hash(campaign),
        "selection_contract": {
            "task_selection": "four_preregistered_track_b_tasks_only",
            "arm_selection": "fixed_arm_M_only",
            "agent_seeds": [0, 1, 2],
            "archive_fallback": False,
            "alternate_arm_fallback": False,
            "outcome_or_grade_selection": False,
            "network_or_provider_calls": False,
        },
        "terminal_block_count": len(blocks),
        "closed_run_count": len(ordered_rows),
        "aopen_bundle_count": len(bundle_records),
        "track_a_run_records": {
            "path": RUN_RECORDS_NAME,
            "rows": len(ordered_rows),
            "sha256": _sha256_bytes(run_records_bytes),
            "coverage_sha256": stable_hash([list(key) for key in sorted(rows_by_key)]),
        },
        "source_blocks": blocks,
        "aopen_bundles": bundle_records,
        "copied_files_root_sha256": stable_hash(
            [
                {"path": path, "sha256": _sha256_bytes(data), "bytes": len(data)}
                for path, data in sorted(expected_files.items())
            ]
        ),
    }
    _reject_sensitive(payload, "materialization_manifest")
    manifest = payload | {"manifest_sha256": stable_hash(payload)}
    expected_files[ROOT_MANIFEST_NAME] = _canonical_line(manifest)

    # Close the source-side time-of-check/time-of-use window before commit.
    if _sha256_bytes((source / "campaign.json").read_bytes()) != _sha256_bytes(campaign_raw):
        raise TrackBInputMaterializationError("Track-A campaign changed during materialization")
    for key, evidence_root in source_roots_before.items():
        block_root = source / key[0] / f"agent-seed-{key[1]}"
        if _block_evidence_root(block_root) != evidence_root:
            raise TrackBInputMaterializationError("Track-A block changed during materialization")

    _commit_or_verify(destination, expected_files)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-a-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = materialize_track_b_inputs(args.track_a_root, args.output_root)
    print(
        json.dumps(
            {
                "status": "complete",
                "terminal_block_count": manifest["terminal_block_count"],
                "closed_run_count": manifest["closed_run_count"],
                "aopen_bundle_count": manifest["aopen_bundle_count"],
                "manifest_sha256": manifest["manifest_sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXPECTED_BLOCKS",
    "EXPECTED_BUNDLES",
    "MATERIALIZER_VERSION",
    "ROOT_MANIFEST_NAME",
    "RUN_RECORDS_NAME",
    "TrackBInputMaterializationError",
    "materialize_track_b_inputs",
]
