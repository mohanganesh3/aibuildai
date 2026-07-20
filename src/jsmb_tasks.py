#!/usr/bin/env python3
"""Score-blind public-task adapters and submission contracts for JSMB-8.

Only ``<data_root>/<task>/prepared/public`` is traversed.  The sibling private
tree is neither listed nor opened.  A public sample submission freezes the
submission columns, row count, ID set, and ID order; candidate submissions are
validated against that public contract without invoking a grader or reading a
score.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import math
import os
import re
import stat
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 1
SHA256_RE = re.compile(r"[0-9a-f]{64}")


class TaskAdapterError(RuntimeError):
    """Fail-closed task discovery or submission validation error."""


def canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TaskAdapterError("value is not canonical-JSON serializable") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stream_string_hash(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        payload = value.encode("utf-8")
        digest.update(str(len(payload)).encode("ascii"))
        digest.update(b":")
        digest.update(payload)
        digest.update(b"\n")
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class TaskSpec:
    task_id: str
    modality: str
    submission_family: str
    metric_name: str
    metric_direction: str
    sample_candidates: tuple[str, ...]
    id_column: str
    locked_target_columns: tuple[str, ...] | None
    training_label_columns: tuple[str, ...]

    def validate(self) -> None:
        if self.metric_direction not in {"minimize", "maximize"}:
            raise TaskAdapterError("metric direction is invalid")
        if self.submission_family not in {
            "binary",
            "multiclass",
            "multilabel",
            "regression",
            "image_to_image",
            "seq2seq",
        }:
            raise TaskAdapterError("submission family is invalid")
        if not self.sample_candidates or not self.id_column:
            raise TaskAdapterError("sample candidates and ID column are required")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "task_id": self.task_id,
            "modality": self.modality,
            "submission_family": self.submission_family,
            "metric_name": self.metric_name,
            "metric_direction": self.metric_direction,
            "sample_candidates": list(self.sample_candidates),
            "id_column": self.id_column,
            "locked_target_columns": (
                None
                if self.locked_target_columns is None
                else list(self.locked_target_columns)
            ),
            "training_label_columns": list(self.training_label_columns),
        }


# Ordered exactly as benchmarks/jsmb_v1/protocol/tasks.json.
JSMB_TASK_SPECS: tuple[TaskSpec, ...] = (
    TaskSpec(
        "aerial-cactus-identification",
        "image_classification",
        "binary",
        "roc_auc",
        "maximize",
        ("sample_submission.csv",),
        "id",
        ("has_cactus",),
        ("has_cactus",),
    ),
    TaskSpec(
        "denoising-dirty-documents",
        "image_to_image",
        "image_to_image",
        "rmse",
        "minimize",
        ("sampleSubmission.csv",),
        "id",
        ("value",),
        (),
    ),
    TaskSpec(
        "jigsaw-toxic-comment-classification-challenge",
        "text",
        "multilabel",
        "mean_columnwise_roc_auc",
        "maximize",
        ("sample_submission.csv",),
        "id",
        (
            "toxic",
            "severe_toxic",
            "obscene",
            "threat",
            "insult",
            "identity_hate",
        ),
        (
            "toxic",
            "severe_toxic",
            "obscene",
            "threat",
            "insult",
            "identity_hate",
        ),
    ),
    TaskSpec(
        "leaf-classification",
        "tabular",
        "multiclass",
        "multiclass_log_loss",
        "minimize",
        ("sample_submission.csv",),
        "id",
        None,
        ("species",),
    ),
    TaskSpec(
        "nomad2018-predict-transparent-conductors",
        "tabular",
        "regression",
        "mean_columnwise_rmsle",
        "minimize",
        ("sample_submission.csv",),
        "id",
        ("formation_energy_ev_natom", "bandgap_energy_ev"),
        ("formation_energy_ev_natom", "bandgap_energy_ev"),
    ),
    TaskSpec(
        "spooky-author-identification",
        "text",
        "multiclass",
        "multiclass_log_loss",
        "minimize",
        ("sample_submission.csv",),
        "id",
        ("EAP", "HPL", "MWS"),
        ("author",),
    ),
    TaskSpec(
        "text-normalization-challenge-english-language",
        "seq2seq",
        "seq2seq",
        "token_accuracy",
        "maximize",
        ("en_sample_submission_2.csv", "en_sample_submission_2.csv.zip"),
        "id",
        ("after",),
        ("after", "class"),
    ),
    TaskSpec(
        "text-normalization-challenge-russian-language",
        "seq2seq",
        "seq2seq",
        "token_accuracy",
        "maximize",
        ("ru_sample_submission_2.csv", "ru_sample_submission_2.csv.zip"),
        "id",
        ("after",),
        ("after", "class"),
    ),
)

JSMB_TASK_IDS = tuple(spec.task_id for spec in JSMB_TASK_SPECS)
_SPEC_BY_ID = {spec.task_id: spec for spec in JSMB_TASK_SPECS}


def get_task_spec(task_id: str) -> TaskSpec:
    try:
        return _SPEC_BY_ID[str(task_id)]
    except KeyError as exc:
        raise TaskAdapterError(f"task is outside locked JSMB-8: {task_id}") from exc


def locked_task_frame_sha256() -> str:
    return stable_hash([spec.to_dict() for spec in JSMB_TASK_SPECS])


_FORBIDDEN_NAMES = {
    ".env",
    "answers.csv",
    "answer.csv",
    "gold_submission.csv",
    "ground_truth.csv",
    "private",
    "private_labels.csv",
    "sample_solution.csv",
    "solution.csv",
    "test_labels.csv",
    "y_test.csv",
}
_FORBIDDEN_NAME_RE = re.compile(
    r"(?i)(^|[_-])(private[_-]?labels?|ground[_-]?truth|gold[_-]?labels?|test[_-]?labels?|answers?|solution)([_-]|\.|$)"
)
_GENERIC_LEAKAGE_HEADER_RE = re.compile(
    r"(?i)^(label|labels|target|targets|answer|answers|ground_truth|gold|class|author|species|y)$"
)
_RULE_NAMES = {"description.md", "rules.md", "competition_rules.md"}


def _absolute_lexical(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _assert_no_symlink_chain(path: Path) -> None:
    absolute = _absolute_lexical(path)
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError as exc:
            raise TaskAdapterError(f"required public path is missing: {current}") from exc
        if stat.S_ISLNK(mode):
            raise TaskAdapterError(f"symlink is forbidden in public path: {current}")


def public_root_for(data_root: Path, task_id: str) -> Path:
    spec = get_task_spec(task_id)
    root = _absolute_lexical(Path(data_root))
    public = root / spec.task_id / "prepared" / "public"
    _assert_no_symlink_chain(public)
    if not public.is_dir():
        raise TaskAdapterError(f"prepared/public directory is missing for {task_id}")
    return public


def _forbidden_relative(relative: Path) -> bool:
    for part in relative.parts:
        lowered = part.casefold()
        if lowered in _FORBIDDEN_NAMES or _FORBIDDEN_NAME_RE.search(lowered):
            return True
    return False


def _walk_public(public: Path) -> tuple[Path, ...]:
    files: list[Path] = []

    def visit(directory: Path) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda item: item.name)
        except OSError as exc:
            raise TaskAdapterError(f"cannot inventory public directory: {directory}") from exc
        for entry in entries:
            path = directory / entry.name
            relative = path.relative_to(public)
            if entry.is_symlink():
                raise TaskAdapterError(f"symlink is forbidden in public tree: {relative}")
            if _forbidden_relative(relative):
                raise TaskAdapterError(f"forbidden private-shaped public name: {relative}")
            if entry.is_dir(follow_symlinks=False):
                visit(path)
            elif entry.is_file(follow_symlinks=False):
                files.append(path)
            else:
                raise TaskAdapterError(f"special file is forbidden in public tree: {relative}")

    visit(public)
    return tuple(files)


def _stable_tree_root(records: Sequence[Mapping[str, Any]]) -> str:
    payload = "".join(
        f"{record['path']}\0{record['sha256']}\n"
        for record in sorted(records, key=lambda item: str(item["path"]))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _role_for(relative: Path, sample_relative: str | None = None) -> str:
    text = relative.as_posix().casefold()
    parts = tuple(part.casefold() for part in relative.parts)
    if sample_relative is not None and text == sample_relative.casefold():
        return "sample_submission"
    if relative.name.casefold() in _RULE_NAMES:
        return "rules"
    if any(
        part.startswith("train") or re.search(r"(^|_)train([_.-]|$)", part)
        for part in parts
    ):
        return "train"
    if any(
        part.startswith("test") or re.search(r"(^|_)test([_.-]|$)", part)
        for part in parts
    ):
        return "test"
    return "support"


def _zip_member_is_symlink(info: zipfile.ZipInfo) -> bool:
    return stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK


def _safe_zip_members(path: Path) -> tuple[zipfile.ZipInfo, ...]:
    try:
        with zipfile.ZipFile(path) as archive:
            members = tuple(archive.infolist())
    except (OSError, zipfile.BadZipFile) as exc:
        raise TaskAdapterError(f"invalid public zip archive: {path.name}") from exc
    for info in members:
        member = Path(info.filename)
        if (
            member.is_absolute()
            or ".." in member.parts
            or _zip_member_is_symlink(info)
            or info.flag_bits & 0x1
        ):
            raise TaskAdapterError(f"unsafe zip member in {path.name}: {info.filename}")
        if _forbidden_relative(member):
            raise TaskAdapterError(
                f"forbidden private-shaped zip member in {path.name}: {info.filename}"
            )
    return members


def _read_zip_member(path: Path, member_name: str) -> bytes:
    _safe_zip_members(path)
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(member_name)
            if info.file_size > 1_000_000_000:
                raise TaskAdapterError("public CSV member exceeds 1 GB safety ceiling")
            return archive.read(info)
    except KeyError as exc:
        raise TaskAdapterError(f"zip member disappeared: {member_name}") from exc


def _sample_source(
    public: Path, files: Sequence[Path], spec: TaskSpec
) -> tuple[Path, str | None, bytes]:
    names = {name.casefold() for name in spec.sample_candidates}
    direct = [path for path in files if path.name.casefold() in names]
    matches: list[tuple[Path, str | None, bytes]] = []
    for path in direct:
        if path.suffix.casefold() == ".zip":
            members = _safe_zip_members(path)
            csv_names = {
                candidate.casefold()
                for candidate in spec.sample_candidates
                if candidate.casefold().endswith(".csv")
            }
            candidates = [
                info
                for info in members
                if not info.is_dir() and Path(info.filename).name.casefold() in csv_names
            ]
            if len(candidates) != 1:
                raise TaskAdapterError(
                    f"sample archive must contain exactly one expected CSV: {path.name}"
                )
            matches.append(
                (
                    path,
                    candidates[0].filename,
                    _read_zip_member(path, candidates[0].filename),
                )
            )
        elif path.suffix.casefold() == ".csv":
            matches.append((path, None, path.read_bytes()))
    if len(matches) != 1:
        raise TaskAdapterError(
            f"expected exactly one public sample submission for {spec.task_id}; found {len(matches)}"
        )
    return matches[0]


def _decode_csv(data: bytes, source: str) -> io.StringIO:
    try:
        return io.StringIO(data.decode("utf-8-sig"), newline="")
    except UnicodeDecodeError as exc:
        raise TaskAdapterError(f"public CSV is not UTF-8: {source}") from exc


@dataclasses.dataclass(frozen=True)
class SampleContract:
    source_path: str
    archive_member: str | None
    columns: tuple[str, ...]
    id_column: str
    target_columns: tuple[str, ...]
    row_count: int
    id_order_sha256: str
    id_set_sha256: str
    csv_sha256: str

    def validate(self) -> None:
        if not self.columns or self.columns[0] != self.id_column:
            raise TaskAdapterError("sample ID column must be first")
        if self.columns != (self.id_column, *self.target_columns):
            raise TaskAdapterError("sample target columns are not exact")
        if self.row_count < 1:
            raise TaskAdapterError("sample submission must contain rows")
        for digest in (
            self.id_order_sha256,
            self.id_set_sha256,
            self.csv_sha256,
        ):
            if not SHA256_RE.fullmatch(digest):
                raise TaskAdapterError("sample contract hash is invalid")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return dataclasses.asdict(self) | {
            "columns": list(self.columns),
            "target_columns": list(self.target_columns),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SampleContract":
        result = cls(
            source_path=str(value["source_path"]),
            archive_member=(
                None
                if value.get("archive_member") is None
                else str(value["archive_member"])
            ),
            columns=tuple(map(str, value["columns"])),
            id_column=str(value["id_column"]),
            target_columns=tuple(map(str, value["target_columns"])),
            row_count=int(value["row_count"]),
            id_order_sha256=str(value["id_order_sha256"]),
            id_set_sha256=str(value["id_set_sha256"]),
            csv_sha256=str(value["csv_sha256"]),
        )
        result.validate()
        return result


def _parse_sample_contract(
    *,
    public: Path,
    path: Path,
    member: str | None,
    data: bytes,
    spec: TaskSpec,
) -> SampleContract:
    reader = csv.reader(_decode_csv(data, member or path.name), strict=True)
    try:
        columns = tuple(next(reader))
    except (StopIteration, csv.Error) as exc:
        raise TaskAdapterError("sample submission has no valid header") from exc
    if not columns or len(columns) != len(set(columns)):
        raise TaskAdapterError("sample submission columns are empty or duplicated")
    if columns[0] != spec.id_column:
        raise TaskAdapterError(
            f"sample submission must begin with ID column {spec.id_column!r}"
        )
    targets = columns[1:]
    if not targets:
        raise TaskAdapterError("sample submission has no target columns")
    if spec.locked_target_columns is not None and targets != spec.locked_target_columns:
        raise TaskAdapterError(
            f"sample target columns drifted for {spec.task_id}: {targets}"
        )
    ids: list[str] = []
    try:
        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(columns):
                raise TaskAdapterError(
                    f"sample row {row_number} has {len(row)} fields; expected {len(columns)}"
                )
            row_id = row[0]
            if not row_id or "\x00" in row_id:
                raise TaskAdapterError(f"sample row {row_number} has an invalid ID")
            ids.append(row_id)
    except csv.Error as exc:
        raise TaskAdapterError("sample submission CSV is malformed") from exc
    if len(ids) != len(set(ids)):
        raise TaskAdapterError("sample submission IDs are duplicated")
    contract = SampleContract(
        source_path=path.relative_to(public).as_posix(),
        archive_member=member,
        columns=columns,
        id_column=spec.id_column,
        target_columns=targets,
        row_count=len(ids),
        id_order_sha256=_stream_string_hash(ids),
        id_set_sha256=_stream_string_hash(sorted(ids)),
        csv_sha256=hashlib.sha256(data).hexdigest(),
    )
    contract.validate()
    return contract


def _csv_headers_from_file(path: Path) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if path.suffix.casefold() == ".csv":
        data_sources = ((path.name, path.read_bytes()),)
    elif path.suffix.casefold() == ".zip":
        members = _safe_zip_members(path)
        csv_members = [
            info.filename
            for info in members
            if not info.is_dir() and info.filename.casefold().endswith(".csv")
        ]
        data_sources = tuple(
            (member, _read_zip_member(path, member)) for member in csv_members
        )
    else:
        return ()
    results: list[tuple[str, tuple[str, ...]]] = []
    for source, data in data_sources:
        reader = csv.reader(_decode_csv(data, source), strict=True)
        try:
            header = tuple(next(reader))
        except (StopIteration, csv.Error) as exc:
            raise TaskAdapterError(f"test CSV has no valid header: {source}") from exc
        if not header or len(header) != len(set(header)):
            raise TaskAdapterError(f"test CSV header is empty or duplicated: {source}")
        results.append((source, header))
    return tuple(results)


def _audit_test_headers(
    *,
    public: Path,
    file_records: Sequence[Mapping[str, Any]],
    spec: TaskSpec,
    sample: SampleContract,
) -> tuple[dict[str, Any], ...]:
    forbidden = set(sample.target_columns) | set(spec.training_label_columns)
    results: list[dict[str, Any]] = []
    for record in file_records:
        if record["role"] != "test":
            continue
        path = public / str(record["path"])
        for source, header in _csv_headers_from_file(path):
            leaked = sorted(
                column
                for column in header
                if column in forbidden or _GENERIC_LEAKAGE_HEADER_RE.fullmatch(column)
            )
            if leaked:
                raise TaskAdapterError(
                    f"target leakage-like columns in public test source {source}: {leaked}"
                )
            results.append(
                {
                    "path": str(record["path"]),
                    "member": source if path.suffix.casefold() == ".zip" else None,
                    "columns": list(header),
                    "columns_sha256": stable_hash(list(header)),
                }
            )
    return tuple(results)


@dataclasses.dataclass(frozen=True)
class TaskManifest:
    task_id: str
    modality: str
    submission_family: str
    metric_name: str
    metric_direction: str
    task_frame_sha256: str
    task_spec_sha256: str
    public_root: str
    files: tuple[Mapping[str, Any], ...]
    train_inventory: tuple[str, ...]
    test_inventory: tuple[str, ...]
    test_csv_headers: tuple[Mapping[str, Any], ...]
    sample: SampleContract
    rules_files: tuple[str, ...]
    rules_sha256: str
    public_tree_sha256: str
    manifest_sha256: str

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "modality": self.modality,
            "submission_family": self.submission_family,
            "metric_name": self.metric_name,
            "metric_direction": self.metric_direction,
            "task_frame_sha256": self.task_frame_sha256,
            "task_spec_sha256": self.task_spec_sha256,
            "public_root": self.public_root,
            "files": [dict(item) for item in self.files],
            "train_inventory": list(self.train_inventory),
            "test_inventory": list(self.test_inventory),
            "test_csv_headers": [dict(item) for item in self.test_csv_headers],
            "sample": self.sample.to_dict(),
            "rules_files": list(self.rules_files),
            "rules_sha256": self.rules_sha256,
            "public_tree_sha256": self.public_tree_sha256,
        }

    def validate(self) -> None:
        spec = get_task_spec(self.task_id)
        if (
            self.modality,
            self.submission_family,
            self.metric_name,
            self.metric_direction,
        ) != (
            spec.modality,
            spec.submission_family,
            spec.metric_name,
            spec.metric_direction,
        ):
            raise TaskAdapterError("task manifest changed locked task semantics")
        if self.task_frame_sha256 != locked_task_frame_sha256():
            raise TaskAdapterError("task frame hash changed")
        if self.task_spec_sha256 != stable_hash(spec.to_dict()):
            raise TaskAdapterError("task spec hash changed")
        self.sample.validate()
        for digest in (
            self.rules_sha256,
            self.public_tree_sha256,
            self.manifest_sha256,
        ):
            if not SHA256_RE.fullmatch(digest):
                raise TaskAdapterError("task manifest hash is invalid")
        if stable_hash(self._payload()) != self.manifest_sha256:
            raise TaskAdapterError("task manifest content hash is invalid")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return self._payload() | {"manifest_sha256": self.manifest_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskManifest":
        if value.get("schema_version") != SCHEMA_VERSION:
            raise TaskAdapterError("task manifest schema version is unsupported")
        result = cls(
            task_id=str(value["task_id"]),
            modality=str(value["modality"]),
            submission_family=str(value["submission_family"]),
            metric_name=str(value["metric_name"]),
            metric_direction=str(value["metric_direction"]),
            task_frame_sha256=str(value["task_frame_sha256"]),
            task_spec_sha256=str(value["task_spec_sha256"]),
            public_root=str(value["public_root"]),
            files=tuple(dict(item) for item in value["files"]),
            train_inventory=tuple(map(str, value["train_inventory"])),
            test_inventory=tuple(map(str, value["test_inventory"])),
            test_csv_headers=tuple(
                dict(item) for item in value["test_csv_headers"]
            ),
            sample=SampleContract.from_dict(value["sample"]),
            rules_files=tuple(map(str, value["rules_files"])),
            rules_sha256=str(value["rules_sha256"]),
            public_tree_sha256=str(value["public_tree_sha256"]),
            manifest_sha256=str(value["manifest_sha256"]),
        )
        result.validate()
        return result


def discover_public_task(data_root: Path, task_id: str) -> TaskManifest:
    """Inventory one public task without listing or opening its sibling tree."""

    spec = get_task_spec(task_id)
    public = public_root_for(data_root, task_id)
    files = _walk_public(public)
    sample_path, member, sample_bytes = _sample_source(public, files, spec)
    sample = _parse_sample_contract(
        public=public,
        path=sample_path,
        member=member,
        data=sample_bytes,
        spec=spec,
    )
    file_records: list[dict[str, Any]] = []
    for path in files:
        relative = path.relative_to(public)
        file_records.append(
            {
                "path": relative.as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "role": _role_for(relative, sample.source_path),
            }
        )
        if path.suffix.casefold() == ".zip":
            _safe_zip_members(path)
    file_records.sort(key=lambda item: str(item["path"]))
    rules = tuple(
        str(record["path"])
        for record in file_records
        if record["role"] == "rules"
    )
    if not rules:
        raise TaskAdapterError("public task has no description/rules material")
    rule_records = [record for record in file_records if record["role"] == "rules"]
    rules_sha = _stable_tree_root(rule_records)
    public_tree = _stable_tree_root(file_records)
    test_headers = _audit_test_headers(
        public=public,
        file_records=file_records,
        spec=spec,
        sample=sample,
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "task_id": spec.task_id,
        "modality": spec.modality,
        "submission_family": spec.submission_family,
        "metric_name": spec.metric_name,
        "metric_direction": spec.metric_direction,
        "task_frame_sha256": locked_task_frame_sha256(),
        "task_spec_sha256": stable_hash(spec.to_dict()),
        # Keep the evidence identity portable across the Mac preparation host
        # and GPU execution host; no machine-specific absolute path is hashed.
        "public_root": f"{spec.task_id}/prepared/public",
        "files": file_records,
        "train_inventory": [
            str(record["path"]) for record in file_records if record["role"] == "train"
        ],
        "test_inventory": [
            str(record["path"]) for record in file_records if record["role"] == "test"
        ],
        "test_csv_headers": list(test_headers),
        "sample": sample.to_dict(),
        "rules_files": list(rules),
        "rules_sha256": rules_sha,
        "public_tree_sha256": public_tree,
    }
    manifest = TaskManifest(
        task_id=spec.task_id,
        modality=spec.modality,
        submission_family=spec.submission_family,
        metric_name=spec.metric_name,
        metric_direction=spec.metric_direction,
        task_frame_sha256=payload["task_frame_sha256"],
        task_spec_sha256=payload["task_spec_sha256"],
        public_root=payload["public_root"],
        files=tuple(file_records),
        train_inventory=tuple(payload["train_inventory"]),
        test_inventory=tuple(payload["test_inventory"]),
        test_csv_headers=test_headers,
        sample=sample,
        rules_files=rules,
        rules_sha256=rules_sha,
        public_tree_sha256=public_tree,
        manifest_sha256=stable_hash(payload),
    )
    manifest.validate()
    return manifest


def materialize_hash_record(data_root: Path, task_id: str) -> dict[str, Any]:
    """Return the protocol fields that replace null rule/public hashes."""

    manifest = discover_public_task(data_root, task_id)
    return {
        "task_id": task_id,
        "rules_sha256": manifest.rules_sha256,
        "public_split_sha256": manifest.public_tree_sha256,
        "sample_contract_sha256": stable_hash(manifest.sample.to_dict()),
        "manifest_sha256": manifest.manifest_sha256,
    }


def write_task_manifest(
    data_root: Path, task_id: str, destination: Path
) -> TaskManifest:
    manifest = discover_public_task(data_root, task_id)
    destination = Path(destination)
    if destination.exists() and destination.is_symlink():
        raise TaskAdapterError("manifest destination may not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_chain(destination.parent)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_bytes(canonical_json(manifest.to_dict()) + b"\n")
    os.replace(temporary, destination)
    return manifest


def load_task_manifest(path: Path) -> TaskManifest:
    candidate = _absolute_lexical(Path(path))
    _assert_no_symlink_chain(candidate)
    if not candidate.is_file():
        raise TaskAdapterError("task manifest file is missing")
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TaskAdapterError("task manifest JSON is invalid") from exc
    if not isinstance(value, Mapping):
        raise TaskAdapterError("task manifest must be a JSON object")
    return TaskManifest.from_dict(value)


@dataclasses.dataclass(frozen=True)
class SubmissionValidation:
    task_id: str
    path: str
    submission_sha256: str
    row_count: int
    columns: tuple[str, ...]
    id_order_sha256: str
    id_set_sha256: str
    finite_values: bool
    score_accessed: bool
    validation_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self) | {"columns": list(self.columns)}


def _parse_finite(value: str, *, row_number: int, column: str) -> float:
    if value == "":
        raise TaskAdapterError(f"row {row_number} column {column!r} is empty")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise TaskAdapterError(
            f"row {row_number} column {column!r} is not numeric"
        ) from exc
    if not math.isfinite(parsed):
        raise TaskAdapterError(
            f"row {row_number} column {column!r} is not finite"
        )
    return parsed


def _validate_target_row(
    family: str,
    row: Sequence[str],
    targets: Sequence[str],
    *,
    row_number: int,
) -> None:
    if family == "seq2seq":
        for column, value in zip(targets, row[1:]):
            if not value or "\x00" in value or any(ord(char) < 32 for char in value):
                raise TaskAdapterError(
                    f"row {row_number} column {column!r} is an invalid sequence"
                )
        return
    values = [
        _parse_finite(value, row_number=row_number, column=column)
        for column, value in zip(targets, row[1:])
    ]
    if family in {"binary", "multilabel"}:
        if any(value < 0.0 or value > 1.0 for value in values):
            raise TaskAdapterError("probabilities must be within [0, 1]")
    elif family == "multiclass":
        if any(value < 0.0 or value > 1.0 for value in values):
            raise TaskAdapterError("multiclass probabilities must be within [0, 1]")
        if not math.isclose(sum(values), 1.0, abs_tol=1e-6):
            raise TaskAdapterError(
                f"row {row_number} multiclass probabilities do not sum to one"
            )
    elif family == "regression":
        if any(value < 0.0 for value in values):
            raise TaskAdapterError("RMSLE regression predictions must be nonnegative")
    elif family == "image_to_image":
        if any(value < 0.0 or value > 1.0 for value in values):
            raise TaskAdapterError("image intensity predictions must be within [0, 1]")
    else:
        raise TaskAdapterError(f"unsupported submission family: {family}")


def validate_submission(
    submission: Path, manifest: TaskManifest
) -> SubmissionValidation:
    """Validate public structure only; no grader, private path, or score exists here."""

    manifest.validate()
    path = _absolute_lexical(Path(submission))
    _assert_no_symlink_chain(path)
    if not path.is_file() or path.suffix.casefold() != ".csv":
        raise TaskAdapterError("candidate submission must be one regular CSV file")
    if _forbidden_relative(Path(path.name)):
        raise TaskAdapterError("candidate submission has a forbidden private-shaped name")
    spec = get_task_spec(manifest.task_id)
    ids: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            columns = tuple(next(reader))
        except (StopIteration, csv.Error) as exc:
            raise TaskAdapterError("candidate submission has no valid header") from exc
        if len(columns) != len(set(columns)):
            raise TaskAdapterError("candidate submission has duplicate columns")
        if columns != manifest.sample.columns:
            raise TaskAdapterError(
                f"candidate columns/order differ from public sample: {columns}"
            )
        try:
            for row_number, row in enumerate(reader, start=2):
                if len(row) != len(columns):
                    raise TaskAdapterError(
                        f"row {row_number} has {len(row)} fields; expected {len(columns)}"
                    )
                row_id = row[0]
                if not row_id or "\x00" in row_id:
                    raise TaskAdapterError(f"row {row_number} has an invalid ID")
                ids.append(row_id)
                _validate_target_row(
                    spec.submission_family,
                    row,
                    manifest.sample.target_columns,
                    row_number=row_number,
                )
        except csv.Error as exc:
            message = (
                "candidate submission contains an invalid sequence control byte"
                if spec.submission_family == "seq2seq"
                else "candidate submission CSV is malformed"
            )
            raise TaskAdapterError(message) from exc
    if len(ids) != manifest.sample.row_count:
        raise TaskAdapterError(
            f"candidate row count {len(ids)} differs from public sample {manifest.sample.row_count}"
        )
    if len(ids) != len(set(ids)):
        raise TaskAdapterError("candidate submission IDs are duplicated")
    order_hash = _stream_string_hash(ids)
    set_hash = _stream_string_hash(sorted(ids))
    if set_hash != manifest.sample.id_set_sha256:
        raise TaskAdapterError("candidate has missing or extra public test IDs")
    if order_hash != manifest.sample.id_order_sha256:
        raise TaskAdapterError("candidate public test IDs are in the wrong order")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "task_id": manifest.task_id,
        "path": path.as_posix(),
        "submission_sha256": sha256_file(path),
        "row_count": len(ids),
        "columns": list(columns),
        "id_order_sha256": order_hash,
        "id_set_sha256": set_hash,
        "finite_values": True,
        "score_accessed": False,
        "manifest_sha256": manifest.manifest_sha256,
    }
    return SubmissionValidation(
        task_id=manifest.task_id,
        path=path.as_posix(),
        submission_sha256=payload["submission_sha256"],
        row_count=len(ids),
        columns=columns,
        id_order_sha256=order_hash,
        id_set_sha256=set_hash,
        finite_values=True,
        score_accessed=False,
        validation_sha256=stable_hash(payload),
    )


__all__ = [
    "JSMB_TASK_IDS",
    "JSMB_TASK_SPECS",
    "SampleContract",
    "SubmissionValidation",
    "TaskAdapterError",
    "TaskManifest",
    "TaskSpec",
    "discover_public_task",
    "get_task_spec",
    "locked_task_frame_sha256",
    "load_task_manifest",
    "materialize_hash_record",
    "public_root_for",
    "sha256_file",
    "stable_hash",
    "validate_submission",
    "write_task_manifest",
]
