#!/usr/bin/env python3
"""Concrete, fail-closed B0 provider for the released DataMaster baselines.

The provider executes exactly the pinned ``algo.py`` with exactly the pinned
``data_loader.py`` and released ``BaseDataLoader``.  It stages only the audited
``prepared/public`` tree into a fresh workspace, never grades a submission, and
derives the public metric solely from the released program's validation log.

This module intentionally has no A-open fallback.  Missing dependencies,
offline model-cache misses, timeouts, malformed submissions, and source drift
are censored with immutable failure evidence.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from src.jsmb_datamaster import PINNED_DATAMASTER_COMMIT, validate_reference
from src.jsmb_datasets import PreparedPublicDataset
from src.jsmb_production import (
    ProductionResumeError,
    ProductionWiringError,
    ReleasedBaselineDescriptor,
    ReleasedBaselineRun,
)
from src.jsmb_tasks import (
    JSMB_TASK_IDS,
    TaskAdapterError,
    discover_public_task,
    sha256_file,
    validate_submission,
)


RELEASED_BASELINE_VERSION = "jsmb-released-initial-b0-v2"
RUNTIME_STAGING_VERSION = "jsmb-released-runtime-staging-v1"
GPU_POLICY_RESERVED = "reserved-track-a"
GPU_POLICY_CONTENDED_ENGINEERING = "contended-engineering"
_GPU_POLICY_DEVICES: Mapping[str, frozenset[int]] = {
    GPU_POLICY_RESERVED: frozenset({1, 2, 3}),
    GPU_POLICY_CONTENDED_ENGINEERING: frozenset({0, 1, 2, 3}),
}
BASE_DATALOADER_SHA256 = (
    "a629567ba6e0d118430d9fc7942c415c4ca380926dee8fc4ba47b767949a5a1d"
)

# Frozen at DataMaster bdecba346277bdad43c63e5003d4f9fe13689803.  Keeping
# these literals in the execution boundary makes a dirty checkout fail before
# a baseline can be mislabeled as released.
RELEASED_INITIAL_HASHES: Mapping[str, Mapping[str, str]] = {
    "aerial-cactus-identification": {
        "algo_sha256": "5fafbd22431400aacd4032769c6270d4fde5ca282181a5fd9a377edae42613d9",
        "data_loader_sha256": "227d41434824bd7cd917edb7149dabaf7320fc0e2206c30b420b9bfcad77ccc8",
    },
    "denoising-dirty-documents": {
        "algo_sha256": "3053a5328f9b963f003082fb5b8292764988e04c1726aa5b4e11783dddddbefd",
        "data_loader_sha256": "27ad973e90efa922686c954e4424b35634733ae99f3a2ef479c90d85bee6e2aa",
    },
    "jigsaw-toxic-comment-classification-challenge": {
        "algo_sha256": "226ea9fa7de1377e67b6a1b13a0dec9e45a3cfee5a1ca8eea0c9ad185e8532f0",
        "data_loader_sha256": "c103ffd16d091f97489e1301695a236c8e2d00488d853ac1db1b9670abc4db27",
    },
    "leaf-classification": {
        "algo_sha256": "0a2f4f42df43f7f7de26e01e08a7f75b33d7d88bd096953503fe4efe368a83ca",
        "data_loader_sha256": "840468f5e71ebd8d5c0d281d75c39de2f6f4bd8a3722d63ee038a2189ac5a64b",
    },
    "nomad2018-predict-transparent-conductors": {
        "algo_sha256": "56bfc39461ccc72504a9440e924c15171d193b48d4b09be9bb06e6d23b248d41",
        "data_loader_sha256": "5f3c08c5f3a5c2cf0bbad0ecc87b8727533e6d3158cc6d615c1140d479931102",
    },
    "spooky-author-identification": {
        "algo_sha256": "dc8bc5e594cbfcef4b7f62b3378096fa6c4cbf6483063adadf22c808d0f70d97",
        "data_loader_sha256": "7cbfee5de80ab3e0f5702705d84fbe3755f060aafcbe56b540fbb3465f0d6d5c",
    },
    "text-normalization-challenge-english-language": {
        "algo_sha256": "8316c3e612c5768aab31be6ad0eb5ea8309571a19892bf4e6f86d932f66ef94b",
        "data_loader_sha256": "68133b5fc965b01ff3b3de86bd582e03a4864ae62aa43f6cad2c3cce767f1f37",
    },
    "text-normalization-challenge-russian-language": {
        "algo_sha256": "fd81adeb2e371465d61b2053e6820d1bc0833667085525cc68d0133386c2e5c2",
        "data_loader_sha256": "062528f44b7bf6d4507c2df7c8bfd502c15f6eb83a3a47f153e2334a5be2fd8a",
    },
}

_METRIC_PATTERNS: Mapping[str, tuple[re.Pattern[str], float]] = {
    "aerial-cactus-identification": (
        re.compile(r"Best validation AUC:\s*([0-9]+(?:\.[0-9]+)?)"),
        1.0,
    ),
    "denoising-dirty-documents": (
        re.compile(r"Final validation RMSE:\s*([0-9]+(?:\.[0-9]+)?)"),
        1.0,
    ),
    "jigsaw-toxic-comment-classification-challenge": (
        re.compile(r"Mean CV AUC:\s*([0-9]+(?:\.[0-9]+)?)"),
        1.0,
    ),
    "leaf-classification": (
        re.compile(r"Final Validation Log Loss:\s*([0-9]+(?:\.[0-9]+)?)"),
        1.0,
    ),
    "nomad2018-predict-transparent-conductors": (
        re.compile(r"Mean RMSLE:\s*([0-9]+(?:\.[0-9]+)?)"),
        1.0,
    ),
    "spooky-author-identification": (
        re.compile(r"Hold-out validation log loss:\s*([0-9]+(?:\.[0-9]+)?)"),
        1.0,
    ),
    "text-normalization-challenge-english-language": (
        re.compile(r"Validation accuracy:\s*([0-9]+(?:\.[0-9]+)?)%"),
        0.01,
    ),
    "text-normalization-challenge-russian-language": (
        re.compile(r"^Average:\s*([0-9]+(?:\.[0-9]+)?)\s*$", re.MULTILINE),
        1.0,
    ),
}

_SENSITIVE_ENV = re.compile(
    r"(?i)(api[_-]?key|secret|token|password|credential|kaggle|sarvam|anthropic|openai)"
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

_ZIP_MEMBER_BYTES_CEILING = 1_000_000_000
_ZIP_TOTAL_BYTES_CEILING = 2_000_000_000


@dataclasses.dataclass(frozen=True)
class ArchiveStagingRule:
    """Frozen mapping from an official prepared archive to loader paths."""

    source: str
    mode: str
    target: str
    member: str | None = None
    suffixes: tuple[str, ...] = ()


# MLE-Bench intentionally keeps several competition payloads compressed in
# ``prepared/public``.  The released DataMaster loaders, however, hard-code
# unpacked runtime paths.  These mappings are mechanical compatibility only:
# they neither alter rows nor expose private data.  The English release expects
# ``en_test.csv`` while the official archive contains ``en_test_2.csv``; that
# single alias is therefore explicit, frozen, and recorded in staging evidence.
RUNTIME_ARCHIVE_RULES: Mapping[str, tuple[ArchiveStagingRule, ...]] = {
    "aerial-cactus-identification": (
        ArchiveStagingRule(
            source="train.zip",
            mode="flat_directory",
            target="train",
            suffixes=(".jpg", ".jpeg", ".png"),
        ),
        ArchiveStagingRule(
            source="test.zip",
            mode="flat_directory",
            target="test",
            suffixes=(".jpg", ".jpeg", ".png"),
        ),
    ),
    "text-normalization-challenge-english-language": (
        ArchiveStagingRule(
            source="en_train.csv.zip",
            mode="single_member",
            member="en_train.csv",
            target="en_train.csv",
        ),
        ArchiveStagingRule(
            source="en_test_2.csv.zip",
            mode="single_member",
            member="en_test_2.csv",
            target="en_test.csv",
        ),
        ArchiveStagingRule(
            source="en_sample_submission_2.csv.zip",
            mode="single_member",
            member="en_sample_submission_2.csv",
            target="en_sample_submission_2.csv",
        ),
    ),
    "text-normalization-challenge-russian-language": (
        ArchiveStagingRule(
            source="ru_train.csv.zip",
            mode="single_member",
            member="ru_train.csv",
            target="ru_train.csv",
        ),
        ArchiveStagingRule(
            source="ru_test_2.csv.zip",
            mode="single_member",
            member="ru_test_2.csv",
            target="ru_test_2.csv",
        ),
        ArchiveStagingRule(
            source="ru_sample_submission_2.csv.zip",
            mode="single_member",
            member="ru_sample_submission_2.csv",
            target="ru_sample_submission_2.csv",
        ),
    ),
}


class ReleasedBaselineCensored(ProductionWiringError):
    """The exact released baseline could not produce admissible public evidence."""


class ReleasedBaselineSourceDrift(ProductionWiringError):
    """Pinned DataMaster baseline source differs from the frozen release hashes."""


@dataclasses.dataclass(frozen=True)
class ProcessRequest:
    """Complete, score-blind request supplied to the process execution seam."""

    command: tuple[str, ...]
    cwd: Path
    env: Mapping[str, str]
    timeout_s: int
    memory_bytes: int
    cpu_threads: int
    assembled_path: Path


@dataclasses.dataclass(frozen=True)
class ProcessOutcome:
    returncode: int
    stdout: bytes
    stderr: bytes
    wall_s: float
    process_cpu_s: float
    max_rss_mb: float
    timed_out: bool = False

    def validate(self) -> None:
        if isinstance(self.returncode, bool) or not isinstance(self.returncode, int):
            raise ReleasedBaselineCensored(
                "process runner returned an invalid exit code"
            )
        if not isinstance(self.stdout, bytes) or not isinstance(self.stderr, bytes):
            raise ReleasedBaselineCensored("process runner logs must be bytes")
        for name in ("wall_s", "process_cpu_s", "max_rss_mb"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ReleasedBaselineCensored(f"process runner {name} is invalid")


ProcessRunner = Callable[[ProcessRequest], ProcessOutcome]


def _canonical(value: Any) -> bytes:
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
        raise ProductionWiringError(
            "released baseline evidence is not canonical JSON"
        ) from exc


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value).rstrip(b"\n")).hexdigest()


def _executable_path(value: Path) -> Path:
    """Keep a venv interpreter symlink intact while making its path absolute."""

    return Path(os.path.abspath(os.path.expanduser(os.fspath(value))))


def _write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise ProductionResumeError(
                f"immutable released-baseline artifact drifted: {path.name}"
            )
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _write_once_json(path: Path, value: Mapping[str, Any]) -> None:
    _write_once(path, _canonical(dict(value)))


def _read_canonical_json(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProductionResumeError(
            f"released baseline artifact is invalid JSON: {path.name}"
        ) from exc
    if not isinstance(value, dict) or raw != _canonical(value):
        raise ProductionResumeError(
            f"released baseline artifact is not canonical: {path.name}"
        )
    return value


def _safe_relative_path(value: str, *, label: str) -> Path:
    if (
        not value
        or "\x00" in value
        or "\\" in value
        or value.startswith("/")
        or re.match(r"^[A-Za-z]:", value)
    ):
        raise ProductionWiringError(f"unsafe {label}: {value!r}")
    relative = Path(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ProductionWiringError(f"unsafe {label}: {value!r}")
    return relative


def _archive_infos(
    source: Path, rule: ArchiveStagingRule
) -> tuple[tuple[zipfile.ZipInfo, ...], dict[str, Any]]:
    """Inspect one allowlisted public archive without extracting it."""

    try:
        with zipfile.ZipFile(source) as archive:
            infos = tuple(archive.infolist())
    except (OSError, zipfile.BadZipFile) as exc:
        raise ProductionWiringError(
            f"invalid prepared public archive: {rule.source}"
        ) from exc
    if not infos:
        raise ProductionWiringError(f"public archive is empty: {rule.source}")

    seen: set[str] = set()
    seen_casefold: set[str] = set()
    total_bytes = 0
    normalized: list[zipfile.ZipInfo] = []
    for info in infos:
        name = info.filename
        relative = _safe_relative_path(name, label="public zip member")
        canonical = relative.as_posix()
        mode = stat.S_IFMT(info.external_attr >> 16)
        if (
            info.is_dir()
            or info.flag_bits & 0x1
            or mode not in {0, stat.S_IFREG}
            or canonical in seen
            or canonical.casefold() in seen_casefold
            or info.file_size < 0
            or info.file_size > _ZIP_MEMBER_BYTES_CEILING
        ):
            raise ProductionWiringError(
                f"unsafe public zip member in {rule.source}: {name!r}"
            )
        seen.add(canonical)
        seen_casefold.add(canonical.casefold())
        total_bytes += int(info.file_size)
        if total_bytes > _ZIP_TOTAL_BYTES_CEILING:
            raise ProductionWiringError(
                f"public archive exceeds extraction ceiling: {rule.source}"
            )
        normalized.append(info)

    if rule.mode == "single_member":
        if rule.member is None or tuple(info.filename for info in normalized) != (
            rule.member,
        ):
            raise ProductionWiringError(
                f"public archive member contract changed: {rule.source}"
            )
    elif rule.mode == "flat_directory":
        if rule.member is not None or not rule.suffixes:
            raise ProductionWiringError("flat archive staging rule is invalid")
        for info in normalized:
            relative = Path(info.filename)
            if (
                len(relative.parts) != 1
                or relative.suffix.casefold() not in rule.suffixes
            ):
                raise ProductionWiringError(
                    f"unexpected flat archive member in {rule.source}: {info.filename!r}"
                )
    else:
        raise ProductionWiringError(f"unknown archive staging mode: {rule.mode}")

    central_records = [
        {
            "name": info.filename,
            "bytes": int(info.file_size),
            "compressed_bytes": int(info.compress_size),
            "crc32": f"{int(info.CRC):08x}",
        }
        for info in normalized
    ]
    return tuple(normalized), {
        "source": rule.source,
        "source_sha256": sha256_file(source),
        "mode": rule.mode,
        "target": rule.target,
        "member": rule.member,
        "member_count": len(normalized),
        "uncompressed_bytes": total_bytes,
        "central_directory_sha256": _stable_hash(central_records),
    }


def _csv_identifier_set(path: Path) -> set[str]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "id" not in reader.fieldnames:
                raise ProductionWiringError(
                    f"public ID contract changed: {path.name}"
                )
            values = [str(row["id"]) for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ProductionWiringError(f"cannot audit public IDs: {path.name}") from exc
    if not values or len(values) != len(set(values)) or any(not value for value in values):
        raise ProductionWiringError(f"public IDs are empty or duplicated: {path.name}")
    return set(values)


def inspect_runtime_archives(public: Path, task_id: str) -> dict[str, Any]:
    """Validate the frozen prepared-to-runtime contract, without extraction."""

    public = Path(public).resolve()
    rules = RUNTIME_ARCHIVE_RULES.get(task_id, ())
    details: list[dict[str, Any]] = []
    info_by_source: dict[str, tuple[zipfile.ZipInfo, ...]] = {}
    target_paths: set[str] = set()
    for rule in rules:
        _safe_relative_path(rule.source, label="archive source")
        _safe_relative_path(rule.target, label="runtime target")
        source = public / rule.source
        if source.is_symlink() or not source.is_file():
            raise ProductionWiringError(
                f"required prepared archive is missing: {rule.source}"
            )
        try:
            source.resolve().relative_to(public)
        except ValueError as exc:
            raise ProductionWiringError("prepared archive escapes public root") from exc
        infos, detail = _archive_infos(source, rule)
        info_by_source[rule.source] = infos
        details.append(detail)
        targets = (
            [rule.target]
            if rule.mode == "single_member"
            else [f"{rule.target}/{info.filename}" for info in infos]
        )
        for target in targets:
            key = target.casefold()
            if key in target_paths:
                raise ProductionWiringError(f"runtime staging target collides: {target}")
            target_paths.add(key)

    if task_id == "aerial-cactus-identification":
        train_members = {info.filename for info in info_by_source["train.zip"]}
        test_members = {info.filename for info in info_by_source["test.zip"]}
        image_pattern = re.compile(r"^[0-9a-f]{32}\.jpg$")
        if any(image_pattern.fullmatch(name) is None for name in train_members | test_members):
            raise ProductionWiringError("aerial archive image-name contract changed")
        train_ids = _csv_identifier_set(public / "train.csv")
        test_ids = _csv_identifier_set(public / "sample_submission.csv")
        if train_members != train_ids or test_members != test_ids or train_ids & test_ids:
            raise ProductionWiringError(
                "aerial archive members do not match audited CSV IDs"
            )

    contract = {
        "schema_version": 1,
        "version": RUNTIME_STAGING_VERSION,
        "task_id": task_id,
        "archives": details,
        "runtime_target_count": len(target_paths),
        "filename_aliases": [
            {
                "source": rule.source,
                "member": rule.member,
                "target": rule.target,
            }
            for rule in rules
            if rule.mode == "single_member" and rule.member != rule.target
        ],
    }
    return {**contract, "contract_sha256": _stable_hash(contract)}


def _extract_member(
    *, archive: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path
) -> dict[str, Any]:
    if os.path.lexists(target):
        raise ProductionWiringError(f"runtime staging target already exists: {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.part")
    digest = hashlib.sha256()
    written = 0
    try:
        with archive.open(info, "r") as source, temporary.open("xb") as output:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > int(info.file_size):
                    raise ProductionWiringError("archive member expanded beyond declared size")
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if written != int(info.file_size):
            raise ProductionWiringError("archive member size changed during extraction")
        # Hard-link publication is atomic and refuses to overwrite an existing
        # target.  Both paths are inside the same fresh workspace filesystem.
        os.link(temporary, target)
        temporary.unlink()
    except (OSError, RuntimeError, zipfile.BadZipFile) as exc:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise ProductionWiringError(
            f"failed to stage public archive member: {info.filename}"
        ) from exc
    return {
        "path": target.as_posix(),
        "bytes": written,
        "sha256": digest.hexdigest(),
    }


def _stage_public_runtime(
    *,
    task_id: str,
    public: Path,
    destination: Path,
    records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Copy audited sources and materialize only the frozen loader aliases."""

    public = Path(public).resolve()
    destination = Path(destination)
    if destination.exists():
        raise ProductionWiringError("runtime input destination already exists")
    archive_sources = {rule.source for rule in RUNTIME_ARCHIVE_RULES.get(task_id, ())}
    if not archive_sources.issubset(records):
        missing = sorted(archive_sources - set(records))
        raise ProductionWiringError(
            f"prepared manifest omits required archives: {', '.join(missing)}"
        )
    inspection = inspect_runtime_archives(public, task_id)
    destination.mkdir(parents=True)
    try:
        copied: list[dict[str, Any]] = []
        for relative, record in sorted(records.items()):
            rel = _safe_relative_path(relative, label="public manifest path")
            if record.get("path") != relative or not _SHA256.fullmatch(
                str(record.get("sha256", ""))
            ):
                raise ProductionWiringError(
                    f"invalid public manifest record: {relative}"
                )
            source = public / rel
            if source.is_symlink() or not source.is_file():
                raise ProductionWiringError(
                    f"public source changed before staging: {relative}"
                )
            try:
                source.resolve().relative_to(public)
            except ValueError as exc:
                raise ProductionWiringError(
                    "public source escapes prepared/public"
                ) from exc
            source_sha = sha256_file(source)
            if source_sha != record["sha256"]:
                raise ProductionWiringError(f"public source hash changed: {relative}")
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if sha256_file(target) != source_sha:
                raise ProductionWiringError(
                    f"staged public source hash changed: {relative}"
                )
            copied.append(
                {
                    "path": relative,
                    "bytes": target.stat().st_size,
                    "sha256": source_sha,
                }
            )

        derived: list[dict[str, Any]] = []
        for rule in RUNTIME_ARCHIVE_RULES.get(task_id, ()):
            source = public / rule.source
            infos, _ = _archive_infos(source, rule)
            with zipfile.ZipFile(source) as archive:
                for info in infos:
                    relative_target = (
                        Path(rule.target)
                        if rule.mode == "single_member"
                        else Path(rule.target) / info.filename
                    )
                    record = _extract_member(
                        archive=archive,
                        info=info,
                        target=destination / relative_target,
                    )
                    record["path"] = relative_target.as_posix()
                    record["source_archive"] = rule.source
                    record["source_member"] = info.filename
                    record["filename_alias"] = (
                        rule.mode == "single_member"
                        and info.filename != relative_target.as_posix()
                    )
                    derived.append(record)

        runtime_records = sorted(
            copied
            + [
                {key: row[key] for key in ("path", "bytes", "sha256")}
                for row in derived
            ],
            key=lambda row: str(row["path"]),
        )
        payload = {
            "schema_version": 1,
            "version": RUNTIME_STAGING_VERSION,
            "task_id": task_id,
            "source_files": copied,
            "derived_files": derived,
            "archive_inspection_sha256": inspection["contract_sha256"],
            "runtime_file_count": len(runtime_records),
            "runtime_tree_sha256": _stable_hash(runtime_records),
            "private_tree_opened": False,
            "score_accessed": False,
        }
        return {**payload, "staging_manifest_sha256": _stable_hash(payload)}
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def _rss_mb(raw: float) -> float:
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _child_preexec(memory_bytes: int, cpu_threads: int) -> Callable[[], None]:
    def configure() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        # Environment limits are advisory for code that hard-codes n_jobs=-1.
        # Linux affinity makes the eight-thread ceiling physical as well.
        if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
            available = sorted(os.sched_getaffinity(0))
            os.sched_setaffinity(0, set(available[:cpu_threads]))

    return configure


def run_isolated_subprocess(request: ProcessRequest) -> ProcessOutcome:
    """Execute one assembled released baseline with a hard process-group timeout."""

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    process = subprocess.Popen(
        list(request.command),
        cwd=request.cwd,
        env=dict(request.env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=_child_preexec(request.memory_bytes, request.cpu_threads),
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=request.timeout_s)
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        tail_out, tail_err = process.communicate()
        stdout = (exc.stdout or b"") + (tail_out or b"")
        stderr = (exc.stderr or b"") + (tail_err or b"")
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ProcessOutcome(
        returncode=int(process.returncode if process.returncode is not None else -9),
        stdout=stdout,
        stderr=stderr,
        wall_s=max(0.0, time.monotonic() - started),
        process_cpu_s=max(
            0.0,
            (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime),
        ),
        max_rss_mb=max(0.0, _rss_mb(after.ru_maxrss)),
        timed_out=timed_out,
    )


@dataclasses.dataclass(frozen=True)
class _ReleaseFiles:
    base: Path
    loader: Path
    algorithm: Path
    base_sha256: str
    loader_sha256: str
    algorithm_sha256: str


class ReleasedInitialBaselineExecutor:
    """Structural implementation of ``ReleasedInitialBaselineProvider``.

    ``process_runner`` exists to test the real assembly and evidence boundary
    without downloading a released model.  Any injected seam is bound into the
    provider hash and therefore cannot masquerade as the production subprocess.
    """

    def __init__(
        self,
        *,
        task_id: str,
        reference_dir: Path,
        data_root: Path,
        timeout_s: int = 5400,
        memory_gib: int = 32,
        gpu_device: int | None = None,
        gpu_policy: str = GPU_POLICY_RESERVED,
        python_executable: Path | None = None,
        process_runner: ProcessRunner = run_isolated_subprocess,
        runner_identity: str = "released-isolated-subprocess-v1",
    ) -> None:
        if task_id not in JSMB_TASK_IDS:
            raise ProductionWiringError(f"task is outside locked JSMB-8: {task_id}")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, int)
            or not 1 <= timeout_s <= 5400
        ):
            raise ProductionWiringError("baseline timeout must be 1..5400 seconds")
        if (
            isinstance(memory_gib, bool)
            or not isinstance(memory_gib, int)
            or not 1 <= memory_gib <= 32
        ):
            raise ProductionWiringError("baseline memory ceiling must be 1..32 GiB")
        if gpu_policy not in _GPU_POLICY_DEVICES:
            raise ProductionWiringError("released baseline GPU policy is invalid")
        if gpu_device is not None and gpu_device not in _GPU_POLICY_DEVICES[gpu_policy]:
            if gpu_policy == GPU_POLICY_RESERVED:
                raise ProductionWiringError(
                    "released baseline may use only GPU 1, 2, or 3 under the reserved Track-A policy"
                )
            raise ProductionWiringError(
                "contended engineering baseline may use only GPU 0, 1, 2, or 3"
            )
        if not callable(process_runner):
            raise ProductionWiringError("baseline process runner must be callable")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", runner_identity):
            raise ProductionWiringError("baseline runner identity is invalid")

        self.task_id = task_id
        self.reference_dir = Path(reference_dir).resolve()
        self.data_root = Path(data_root).resolve()
        self.timeout_s = timeout_s
        self.memory_gib = memory_gib
        self.gpu_device = gpu_device
        self.gpu_policy = gpu_policy
        # Resolving this symlink makes CPython miss the adjacent pyvenv.cfg and
        # silently execute in the base environment.
        self.python_executable = _executable_path(
            Path(python_executable or sys.executable)
        )
        self.process_runner = process_runner
        self.runner_identity = runner_identity
        if not self.python_executable.is_file():
            raise ProductionWiringError("baseline Python executable is missing")

        files = self._verify_release()
        source = files.algorithm.read_text(encoding="utf-8")
        provider_payload = {
            "version": RELEASED_BASELINE_VERSION,
            "commit": PINNED_DATAMASTER_COMMIT,
            "task_id": task_id,
            "base_sha256": files.base_sha256,
            "data_loader_sha256": files.loader_sha256,
            "algo_sha256": files.algorithm_sha256,
            "timeout_s": timeout_s,
            "memory_gib": memory_gib,
            "gpu_device": gpu_device,
            "gpu_policy": gpu_policy,
            "runner_identity": runner_identity,
        }
        self._descriptor = ReleasedBaselineDescriptor.create(
            algorithm_id=f"released_initial_{task_id.replace('-', '_')}_{files.algorithm_sha256[:12]}",
            algorithm_source=source,
            provider_sha256=_stable_hash(provider_payload),
        )

    @property
    def descriptor(self) -> ReleasedBaselineDescriptor:
        return self._descriptor

    def _verify_release(self) -> _ReleaseFiles:
        validate_reference(self.reference_dir)
        task_root = (
            self.reference_dir / "initial_code" / "data_loader_format" / self.task_id
        )
        paths = _ReleaseFiles(
            base=(
                self.reference_dir
                / "playground"
                / "search_dataset_tools"
                / "operate_submission"
                / "base_dataloader.py"
            ),
            loader=task_root / "data_loader.py",
            algorithm=task_root / "algo.py",
            base_sha256="",
            loader_sha256="",
            algorithm_sha256="",
        )
        for label, path in (
            ("base dataloader", paths.base),
            ("task dataloader", paths.loader),
            ("task algorithm", paths.algorithm),
        ):
            if path.is_symlink() or not path.is_file():
                raise ReleasedBaselineSourceDrift(
                    f"released {label} is not one regular file"
                )
            try:
                path.resolve().relative_to(self.reference_dir)
            except ValueError as exc:
                raise ReleasedBaselineSourceDrift(
                    f"released {label} escapes the pinned checkout"
                ) from exc
        actual = _ReleaseFiles(
            base=paths.base,
            loader=paths.loader,
            algorithm=paths.algorithm,
            base_sha256=sha256_file(paths.base),
            loader_sha256=sha256_file(paths.loader),
            algorithm_sha256=sha256_file(paths.algorithm),
        )
        expected = RELEASED_INITIAL_HASHES[self.task_id]
        if actual.base_sha256 != BASE_DATALOADER_SHA256:
            raise ReleasedBaselineSourceDrift("released BaseDataLoader hash drifted")
        if actual.loader_sha256 != expected["data_loader_sha256"]:
            raise ReleasedBaselineSourceDrift(
                "released task data_loader.py hash drifted"
            )
        if actual.algorithm_sha256 != expected["algo_sha256"]:
            raise ReleasedBaselineSourceDrift("released task algo.py hash drifted")
        return actual

    def _public_root(self, prepared: PreparedPublicDataset) -> Path:
        prepared.validate()
        if prepared.manifest.task_id != self.task_id:
            raise ProductionWiringError("baseline provider received another task")
        task_prepared = self.data_root / self.task_id / "prepared"
        public = task_prepared / "public"
        if not public.is_dir():
            raise ProductionWiringError(
                "prepared/public is missing for released baseline"
            )
        if (task_prepared / "private").exists():
            raise ProductionWiringError(
                "prepared/private is forbidden on the released-baseline host"
            )
        discovered = discover_public_task(self.data_root, self.task_id)
        if discovered != prepared.manifest:
            raise ProductionWiringError(
                "prepared/public manifest changed before baseline run"
            )
        return public

    def _environment(
        self, *, threads: int, training_seed: int, workspace: Path
    ) -> dict[str, str]:
        allowed = {
            key: value
            for key, value in os.environ.items()
            if key
            in {
                "HOME",
                "LANG",
                "LC_ALL",
                "PATH",
                "SSL_CERT_DIR",
                "SSL_CERT_FILE",
                "TMPDIR",
            }
            and not _SENSITIVE_ENV.search(key)
        }
        allowed.update(
            {
                "PYTHONHASHSEED": str(training_seed),
                "PYTHONDONTWRITEBYTECODE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": str(threads),
                "OPENBLAS_NUM_THREADS": str(threads),
                "MKL_NUM_THREADS": str(threads),
                "NUMEXPR_NUM_THREADS": str(threads),
                "VECLIB_MAXIMUM_THREADS": str(threads),
                "LIGHTGBM_NUM_THREADS": str(threads),
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "WANDB_DISABLED": "true",
                "CUDA_VISIBLE_DEVICES": (
                    "" if self.gpu_device is None else str(self.gpu_device)
                ),
                "JSMB_PUBLIC_ONLY": "1",
                "JSMB_WORKSPACE": str(workspace),
            }
        )
        return allowed

    def _stage_public(
        self, public: Path, workspace: Path, prepared: PreparedPublicDataset
    ) -> dict[str, Any]:
        destination = workspace / "input"
        records = {str(record["path"]): record for record in prepared.manifest.files}
        return _stage_public_runtime(
            task_id=self.task_id,
            public=public,
            destination=destination,
            records=records,
        )

    @staticmethod
    def _metric(task_id: str, stdout: bytes) -> float:
        text = stdout.decode("utf-8", errors="replace")
        pattern, multiplier = _METRIC_PATTERNS[task_id]
        matches = pattern.findall(text)
        if len(matches) != 1:
            raise ReleasedBaselineCensored(
                "released program did not emit exactly one frozen public metric"
            )
        metric = float(matches[0]) * multiplier
        if not math.isfinite(metric):
            raise ReleasedBaselineCensored("released public metric is not finite")
        if task_id in {
            "aerial-cactus-identification",
            "jigsaw-toxic-comment-classification-challenge",
            "text-normalization-challenge-english-language",
            "text-normalization-challenge-russian-language",
        }:
            if not 0.0 <= metric <= 1.0:
                raise ReleasedBaselineCensored(
                    "released bounded public metric is invalid"
                )
        elif metric < 0.0:
            raise ReleasedBaselineCensored("released loss metric is negative")
        return metric

    @staticmethod
    def _candidate(
        workspace: Path, prepared: PreparedPublicDataset
    ) -> tuple[Path, tuple[str, ...]]:
        candidates: list[tuple[Path, str]] = []
        input_root = workspace / "input"
        for path in sorted(workspace.rglob("*.csv")):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                path.resolve().relative_to(input_root.resolve())
                continue
            except ValueError:
                pass
            try:
                validate_submission(path, prepared.manifest)
            except TaskAdapterError:
                continue
            candidates.append((path, sha256_file(path)))
        if not candidates:
            raise ReleasedBaselineCensored(
                "released program emitted no public-contract-valid submission"
            )
        hashes = {digest for _, digest in candidates}
        if len(hashes) != 1:
            raise ReleasedBaselineCensored(
                "released program emitted conflicting valid submissions"
            )
        return candidates[0][0], tuple(
            path.relative_to(workspace).as_posix() for path, _ in candidates
        )

    def _source_manifest(
        self, files: _ReleaseFiles, assembled_sha256: str
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "role": "released_initial_baseline_source",
            "producer_identity": "released_datamaster_initial_code",
            "datamaster_commit": PINNED_DATAMASTER_COMMIT,
            "task_id": self.task_id,
            "assembly_order": ["BaseDataLoader", "MyDataLoader", "algo.py"],
            "source_paths": {
                "base_dataloader": "playground/search_dataset_tools/operate_submission/base_dataloader.py",
                "data_loader": (
                    f"initial_code/data_loader_format/{self.task_id}/data_loader.py"
                ),
                "algorithm": f"initial_code/data_loader_format/{self.task_id}/algo.py",
            },
            "base_dataloader_sha256": files.base_sha256,
            "data_loader_sha256": files.loader_sha256,
            "algo_sha256": files.algorithm_sha256,
            "assembled_sha256": assembled_sha256,
            "a_open_substitution": False,
        }

    def _invocation(
        self,
        *,
        prepared: PreparedPublicDataset,
        output_dir: Path,
        training_seed: int,
        threads: int,
        source_manifest_sha256: str,
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "version": RELEASED_BASELINE_VERSION,
            "task_id": self.task_id,
            "public_manifest_sha256": prepared.manifest.manifest_sha256,
            "public_tree_sha256": prepared.manifest.public_tree_sha256,
            "algorithm_id": self.descriptor.algorithm_id,
            "algorithm_source_sha256": self.descriptor.algorithm_source_sha256,
            "provider_sha256": self.descriptor.provider_sha256,
            "source_manifest_sha256": source_manifest_sha256,
            "runtime_staging_version": RUNTIME_STAGING_VERSION,
            "runtime_staging_rules_sha256": _stable_hash(
                {
                    "version": RUNTIME_STAGING_VERSION,
                    "rules": [
                        dataclasses.asdict(rule)
                        for rule in RUNTIME_ARCHIVE_RULES.get(self.task_id, ())
                    ],
                }
            ),
            "training_seed": training_seed,
            "seed_injection": "PYTHONHASHSEED_only_preserve_released_source",
            "threads": threads,
            "timeout_s": self.timeout_s,
            "memory_gib": self.memory_gib,
            "gpu_device": self.gpu_device,
            "gpu_policy": self.gpu_policy,
            "contended_engineering": (
                self.gpu_policy == GPU_POLICY_CONTENDED_ENGINEERING
            ),
            "eligible_for_final_efficiency_claims": (
                self.gpu_policy == GPU_POLICY_RESERVED
            ),
            "runner_identity": self.runner_identity,
            "python_executable": str(self.python_executable),
            "output_dir": str(output_dir),
            "private_grader_available": False,
            "network_model_downloads": False,
        }

    @staticmethod
    def _artifact_hashes(output_dir: Path, names: tuple[str, ...]) -> dict[str, str]:
        result: dict[str, str] = {}
        for name in names:
            path = output_dir / name
            if path.is_symlink() or not path.is_file():
                raise ProductionResumeError(
                    f"released baseline artifact disappeared: {name}"
                )
            result[name] = sha256_file(path)
        return result

    def _resume(
        self,
        *,
        output_dir: Path,
        prepared: PreparedPublicDataset,
        invocation: Mapping[str, Any],
    ) -> ReleasedBaselineRun | None:
        receipt_path = output_dir / "receipt.json"
        failure_path = output_dir / "failure.json"
        if not receipt_path.exists() and not failure_path.exists():
            return None
        if receipt_path.exists() and failure_path.exists():
            raise ProductionResumeError(
                "baseline has both success and failure receipts"
            )
        record = _read_canonical_json(
            receipt_path if receipt_path.exists() else failure_path
        )
        if record.get("invocation") != dict(invocation):
            raise ProductionResumeError(
                "released baseline invocation changed on resume"
            )
        hashes = record.get("artifact_sha256")
        expected_names = {
            "assembled.py",
            "invocation.json",
            "source_manifest.json",
            "staging_manifest.json",
            "stderr.log",
            "stdout.log",
        }
        if receipt_path.exists():
            expected_names |= {"predictions.csv", "submission.csv"}
        if (
            not isinstance(hashes, dict)
            or set(hashes) != expected_names
            or self._artifact_hashes(output_dir, tuple(sorted(expected_names)))
            != hashes
        ):
            raise ProductionResumeError("released baseline artifact hashes changed")
        if failure_path.exists():
            if (
                record.get("status") != "censored"
                or record.get("a_open_substitution") is not False
            ):
                raise ProductionResumeError("released baseline failure receipt changed")
            reason = str(record.get("failure_class", "released_baseline_failed"))
            raise ReleasedBaselineCensored(
                f"resumed censored released baseline: {reason}"
            )
        if record.get("descriptor") != dataclasses.asdict(self.descriptor):
            raise ProductionResumeError("released baseline descriptor receipt changed")
        submission = output_dir / "submission.csv"
        validation = validate_submission(submission, prepared.manifest)
        if (
            validation.validation_sha256 != record.get("validation_sha256")
            or validation.submission_sha256 != record.get("submission_sha256")
            or record.get("score_accessed") is not False
            or record.get("private_score_accessed") is not False
            or record.get("a_open_substitution") is not False
            or (output_dir / "predictions.csv").read_bytes() != submission.read_bytes()
        ):
            raise ProductionResumeError("released baseline validation receipt changed")
        metric = record.get("public_metric_value")
        if isinstance(metric, bool) or not isinstance(metric, (int, float)):
            raise ProductionResumeError("released baseline metric receipt is invalid")
        parsed_metric = self._metric(
            self.task_id, (output_dir / "stdout.log").read_bytes()
        )
        if not math.isclose(float(metric), parsed_metric, rel_tol=0.0, abs_tol=1e-12):
            raise ProductionResumeError(
                "released baseline metric differs from its public log"
            )
        costs = record.get("costs")
        if (
            not isinstance(costs, dict)
            or set(costs) != {"process_cpu_s", "wall_s", "max_rss_mb", "gpu_s"}
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
                for value in costs.values()
            )
        ):
            raise ProductionResumeError("released baseline cost receipt is invalid")
        return ReleasedBaselineRun(
            descriptor=self.descriptor,
            public_metric_value=float(metric),
            predictions_path=output_dir / "predictions.csv",
            submission_path=submission,
            costs={str(key): float(value) for key, value in costs.items()},
            sarvam_usage={"input_tokens": 0.0, "output_tokens": 0.0, "inr": 0.0},
        )

    def run(
        self,
        *,
        prepared: PreparedPublicDataset,
        output_dir: Path,
        training_seed: int,
        threads: int,
    ) -> ReleasedBaselineRun:
        if (
            isinstance(training_seed, bool)
            or not isinstance(training_seed, int)
            or training_seed < 0
        ):
            raise ProductionWiringError("released baseline training seed is invalid")
        if (
            isinstance(threads, bool)
            or not isinstance(threads, int)
            or not 1 <= threads <= 8
        ):
            raise ProductionWiringError("released baseline threads must be 1..8")
        public = self._public_root(prepared)
        files = self._verify_release()
        if (
            files.algorithm.read_text(encoding="utf-8")
            != self.descriptor.algorithm_source
        ):
            raise ReleasedBaselineSourceDrift("released algorithm source changed")

        output_dir = Path(output_dir).resolve()
        try:
            output_dir.relative_to(self.data_root)
        except ValueError:
            pass
        else:
            raise ProductionWiringError(
                "baseline output may not be inside the data root"
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        assembled = (
            files.base.read_bytes()
            + b"\n\n"
            + files.loader.read_bytes()
            + b"\n\n"
            + files.algorithm.read_bytes()
        )
        assembled_sha = hashlib.sha256(assembled).hexdigest()
        _write_once(output_dir / "assembled.py", assembled)
        source_manifest = self._source_manifest(files, assembled_sha)
        _write_once_json(output_dir / "source_manifest.json", source_manifest)
        invocation = self._invocation(
            prepared=prepared,
            output_dir=output_dir,
            training_seed=training_seed,
            threads=threads,
            source_manifest_sha256=sha256_file(output_dir / "source_manifest.json"),
        )
        _write_once_json(output_dir / "invocation.json", invocation)
        resumed = self._resume(
            output_dir=output_dir, prepared=prepared, invocation=invocation
        )
        if resumed is not None:
            return resumed

        workspace = output_dir / "workspace"
        if workspace.exists():
            shutil.rmtree(workspace)
        workspace.mkdir(parents=True)
        staging_manifest = self._stage_public(public, workspace, prepared)
        _write_once_json(output_dir / "staging_manifest.json", staging_manifest)
        runtime_assembled = workspace / "released_initial.py"
        runtime_assembled.write_bytes(assembled)
        if sha256_file(runtime_assembled) != assembled_sha:
            raise ProductionWiringError("runtime assembly hash changed")
        environment = self._environment(
            threads=threads, training_seed=training_seed, workspace=workspace
        )
        request = ProcessRequest(
            command=(str(self.python_executable), "-B", "-u", runtime_assembled.name),
            cwd=workspace,
            env=environment,
            timeout_s=self.timeout_s,
            memory_bytes=self.memory_gib * 1024**3,
            cpu_threads=threads,
            assembled_path=runtime_assembled,
        )
        outcome = self.process_runner(request)
        if not isinstance(outcome, ProcessOutcome):
            raise ReleasedBaselineCensored(
                "baseline process runner returned another type"
            )
        outcome.validate()
        _write_once(output_dir / "stdout.log", outcome.stdout)
        _write_once(output_dir / "stderr.log", outcome.stderr)
        costs = {
            "process_cpu_s": float(outcome.process_cpu_s),
            "wall_s": float(outcome.wall_s),
            "max_rss_mb": float(outcome.max_rss_mb),
            # In contended-engineering mode this is duration on a selected GPU,
            # not attributable utilization and never valid efficiency evidence.
            "gpu_s": float(outcome.wall_s if self.gpu_device is not None else 0.0),
        }
        common_artifacts = (
            "assembled.py",
            "invocation.json",
            "source_manifest.json",
            "staging_manifest.json",
            "stderr.log",
            "stdout.log",
        )

        try:
            if outcome.timed_out:
                raise ReleasedBaselineCensored(
                    "released baseline exceeded its wall timeout"
                )
            if outcome.returncode != 0:
                raise ReleasedBaselineCensored(
                    f"released baseline exited nonzero ({outcome.returncode})"
                )
            metric = self._metric(self.task_id, outcome.stdout)
            candidate, candidate_paths = self._candidate(workspace, prepared)
            submission_bytes = candidate.read_bytes()
            _write_once(output_dir / "submission.csv", submission_bytes)
            _write_once(output_dir / "predictions.csv", submission_bytes)
            validation = validate_submission(
                output_dir / "submission.csv", prepared.manifest
            )
        except (ReleasedBaselineCensored, TaskAdapterError) as exc:
            failure_class = type(exc).__name__
            artifact_hashes = self._artifact_hashes(output_dir, common_artifacts)
            _write_once_json(
                output_dir / "failure.json",
                {
                    "schema_version": 1,
                    "status": "censored",
                    "invocation": invocation,
                    "failure_class": failure_class,
                    "failure_message": str(exc)[:500],
                    "costs": costs,
                    "artifact_sha256": artifact_hashes,
                    "contended_engineering": (
                        self.gpu_policy == GPU_POLICY_CONTENDED_ENGINEERING
                    ),
                    "eligible_for_final_efficiency_claims": (
                        self.gpu_policy == GPU_POLICY_RESERVED
                    ),
                    "private_score_accessed": False,
                    "a_open_substitution": False,
                },
            )
            raise ReleasedBaselineCensored(str(exc)) from exc

        artifact_names = common_artifacts + ("predictions.csv", "submission.csv")
        artifact_hashes = self._artifact_hashes(output_dir, artifact_names)
        receipt = {
            "schema_version": 1,
            "status": "complete",
            "invocation": invocation,
            "descriptor": dataclasses.asdict(self.descriptor),
            "public_metric_name": prepared.manifest.metric_name,
            "public_metric_direction": prepared.manifest.metric_direction,
            "public_metric_value": metric,
            "metric_source": "released_program_public_validation_stdout",
            "submission_candidates": list(candidate_paths),
            "submission_sha256": validation.submission_sha256,
            "validation_sha256": validation.validation_sha256,
            "score_accessed": validation.score_accessed,
            "costs": costs,
            "resource_accounting": {
                "cpu": "RUSAGE_CHILDREN_delta",
                "rss": "RUSAGE_CHILDREN_maxrss",
                "gpu": (
                    "contended_gpu_wall_duration_not_attributable_utilization"
                    if self.gpu_policy == GPU_POLICY_CONTENDED_ENGINEERING
                    else "exclusive_slot_wall_time_if_selected"
                ),
            },
            "contended_engineering": (
                self.gpu_policy == GPU_POLICY_CONTENDED_ENGINEERING
            ),
            "eligible_for_final_efficiency_claims": (
                self.gpu_policy == GPU_POLICY_RESERVED
            ),
            "sarvam_usage": {"input_tokens": 0.0, "output_tokens": 0.0, "inr": 0.0},
            "artifact_sha256": artifact_hashes,
            "private_score_accessed": False,
            "a_open_substitution": False,
        }
        _write_once_json(output_dir / "receipt.json", receipt)
        return ReleasedBaselineRun(
            descriptor=self.descriptor,
            public_metric_value=metric,
            predictions_path=output_dir / "predictions.csv",
            submission_path=output_dir / "submission.csv",
            costs=costs,
            sarvam_usage={"input_tokens": 0.0, "output_tokens": 0.0, "inr": 0.0},
        )


def build_released_initial_baseline(
    *,
    task_id: str,
    reference_dir: Path,
    data_root: Path,
    timeout_s: int = 5400,
    memory_gib: int = 32,
    gpu_device: int | None = None,
    gpu_policy: str = GPU_POLICY_RESERVED,
    python_executable: Path | None = None,
) -> ReleasedInitialBaselineExecutor:
    """Build the production subprocess-backed B0 provider."""

    return ReleasedInitialBaselineExecutor(
        task_id=task_id,
        reference_dir=reference_dir,
        data_root=data_root,
        timeout_s=timeout_s,
        memory_gib=memory_gib,
        gpu_device=gpu_device,
        gpu_policy=gpu_policy,
        python_executable=python_executable,
    )


__all__ = [
    "ArchiveStagingRule",
    "BASE_DATALOADER_SHA256",
    "GPU_POLICY_CONTENDED_ENGINEERING",
    "GPU_POLICY_RESERVED",
    "ProcessOutcome",
    "ProcessRequest",
    "RELEASED_BASELINE_VERSION",
    "RELEASED_INITIAL_HASHES",
    "RUNTIME_ARCHIVE_RULES",
    "RUNTIME_STAGING_VERSION",
    "ReleasedBaselineCensored",
    "ReleasedBaselineSourceDrift",
    "ReleasedInitialBaselineExecutor",
    "build_released_initial_baseline",
    "inspect_runtime_archives",
    "run_isolated_subprocess",
]
