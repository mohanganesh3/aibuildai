#!/usr/bin/env python3
"""Prepared-public JSMB-8 loaders and exact candidate-submission builders.

The only readable dataset root is ``<data_root>/<task>/prepared/public``.  The
loaders consume the already audited :mod:`src.jsmb_tasks` manifest, safely read
direct or zipped public CSV/image assets, materialize path-free in-memory inputs
for :mod:`src.jsmb_physical`, and freeze deterministic sampling/fold evidence.
No private grader, network client, live service, or private-tree adapter exists
in this module.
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
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.jsmb_physical import InMemoryPublicData, PhysicalTask, PublicFold
from src.jsmb_tasks import (
    SubmissionValidation,
    TaskAdapterError,
    TaskManifest,
    discover_public_task,
    get_task_spec,
    public_root_for,
    stable_hash,
    validate_submission,
)


SCHEMA_VERSION = 1
FOLD_COUNT = 3
SAMPLING_SEED = 20260713

# Frozen probe-size ceilings.  Test rows remain complete so every low-fidelity
# run can still emit an exact public-sample-compatible candidate submission.
LOW_FIDELITY_TRAIN_CAPS: Mapping[str, int] = {
    "aerial-cactus-identification": 48,
    "denoising-dirty-documents": 18,
    "jigsaw-toxic-comment-classification-challenge": 192,
    # Leaf has 99 frozen classes; four examples/class keeps every class in the
    # probe while leaving at least three examples/class in any training fold.
    "leaf-classification": 396,
    "nomad2018-predict-transparent-conductors": 96,
    "spooky-author-identification": 96,
    "text-normalization-challenge-english-language": 384,
    "text-normalization-challenge-russian-language": 384,
}

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
_FORBIDDEN_NAMES = frozenset(
    {
        ".env",
        "answer.csv",
        "answers.csv",
        "gold_submission.csv",
        "ground_truth.csv",
        "private",
        "private_labels.csv",
        "sample_solution.csv",
        "solution.csv",
        "test_labels.csv",
        "y_test.csv",
    }
)
_FORBIDDEN_NAME_RE = re.compile(
    r"(?i)(^|[_-])(private[_-]?labels?|ground[_-]?truth|gold[_-]?labels?|"
    r"test[_-]?labels?|answers?|solution)([_-]|\.|$)"
)
_LABEL_LIKE = re.compile(
    r"(?i)^(label|labels|target|targets|answer|answers|ground_truth|gold|"
    r"class|author|species|y)$"
)


class DatasetMaterializationError(RuntimeError):
    """A prepared-public source or generated submission violates the contract."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise DatasetMaterializationError("dataset evidence is not canonical JSON") from exc


def _hash_rank(*parts: Any) -> str:
    return hashlib.sha256(_canonical([SAMPLING_SEED, *map(str, parts)])).hexdigest()


def _value_sha256(value: Any) -> str:
    """Hash path-free in-memory values without JSON-expanding numeric arrays."""

    digest = hashlib.sha256()
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        digest.update(b"ndarray\0")
        digest.update(_canonical({"dtype": array.dtype.str, "shape": list(array.shape)}))
        if array.dtype.kind in {"O", "U", "S"}:
            digest.update(_canonical([str(item) for item in array.reshape(-1).tolist()]))
        else:
            digest.update(np.ascontiguousarray(array).tobytes(order="C"))
        return digest.hexdigest()
    if isinstance(value, (list, tuple)):
        digest.update(b"sequence\0")
        digest.update(_canonical([str(item) for item in value]))
        return digest.hexdigest()
    raise DatasetMaterializationError("unsupported in-memory value for content hashing")


def _forbidden_name(name: str) -> bool:
    normalized = name.replace("\\", "/")
    return any(
        part.casefold() in _FORBIDDEN_NAMES
        or _FORBIDDEN_NAME_RE.search(part.casefold())
        for part in normalized.split("/")
        if part
    )


def _safe_public_path(public: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or _forbidden_name(relative):
        raise DatasetMaterializationError(f"unsafe public relative path: {relative}")
    path = public
    try:
        for index, part in enumerate(rel.parts):
            path = path / part
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise DatasetMaterializationError(
                    f"symlink is forbidden in public source: {relative}"
                )
            if index < len(rel.parts) - 1 and not stat.S_ISDIR(mode):
                raise DatasetMaterializationError(
                    f"public source parent is not a directory: {relative}"
                )
        if not stat.S_ISREG(mode):
            raise DatasetMaterializationError(
                f"public source is not a regular file: {relative}"
            )
    except OSError as exc:
        raise DatasetMaterializationError(f"public source is missing: {relative}") from exc
    return path


def _safe_zip_infos(path: Path) -> tuple[zipfile.ZipInfo, ...]:
    try:
        with zipfile.ZipFile(path) as archive:
            infos = tuple(archive.infolist())
    except (OSError, zipfile.BadZipFile) as exc:
        raise DatasetMaterializationError(f"invalid public zip: {path.name}") from exc
    total = 0
    seen: set[str] = set()
    for info in infos:
        name = info.filename
        normalized = name.replace("\\", "/")
        raw_parts = normalized.split("/")
        parts = tuple(part for part in raw_parts if part not in {"", "."})
        canonical_name = "/".join(parts)
        is_link = stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK
        if (
            not name
            or "\x00" in name
            or "\\" in name
            or normalized.startswith("/")
            or re.match(r"^[A-Za-z]:", normalized)
            or ".." in parts
            or is_link
            or info.flag_bits & 0x1
            or _forbidden_name(normalized)
        ):
            raise DatasetMaterializationError(
                f"unsafe zip member in {path.name}: {name}"
            )
        if canonical_name in seen:
            raise DatasetMaterializationError(f"duplicate zip member in {path.name}: {name}")
        seen.add(canonical_name)
        total += int(info.file_size)
        if info.file_size > 1_000_000_000 or total > 2_000_000_000:
            raise DatasetMaterializationError("public zip exceeds extraction safety ceiling")
    return infos


def _read_bytes(path: Path, member: str | None = None, *, ceiling: int) -> bytes:
    if member is None:
        try:
            if path.stat().st_size > ceiling:
                raise DatasetMaterializationError("public source exceeds read ceiling")
            return path.read_bytes()
        except OSError as exc:
            raise DatasetMaterializationError(f"cannot read public source: {path.name}") from exc
    infos = _safe_zip_infos(path)
    matches = [info for info in infos if info.filename == member]
    if len(matches) != 1 or matches[0].is_dir() or matches[0].file_size > ceiling:
        raise DatasetMaterializationError(f"zip member is missing or oversized: {member}")
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.read(matches[0])
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise DatasetMaterializationError(f"cannot read public zip member: {member}") from exc


@dataclasses.dataclass(frozen=True)
class _CSVTable:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def dictionaries(self) -> tuple[dict[str, str], ...]:
        return tuple(dict(zip(self.columns, row)) for row in self.rows)


def _parse_csv(data: bytes, source: str) -> _CSVTable:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetMaterializationError(f"public CSV is not UTF-8: {source}") from exc
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        columns = tuple(next(reader))
    except (StopIteration, csv.Error) as exc:
        raise DatasetMaterializationError(f"public CSV has no header: {source}") from exc
    if not columns or len(columns) != len(set(columns)) or any(not value for value in columns):
        raise DatasetMaterializationError(f"public CSV header is invalid: {source}")
    rows: list[tuple[str, ...]] = []
    try:
        for number, raw in enumerate(reader, start=2):
            row = tuple(raw)
            if len(row) != len(columns):
                raise DatasetMaterializationError(
                    f"public CSV row {number} width differs in {source}"
                )
            if any("\x00" in value for value in row):
                raise DatasetMaterializationError(f"public CSV contains NUL: {source}")
            rows.append(row)
    except csv.Error as exc:
        raise DatasetMaterializationError(f"public CSV is malformed: {source}") from exc
    if not rows:
        raise DatasetMaterializationError(f"public CSV has no rows: {source}")
    return _CSVTable(columns, tuple(rows))


def _csv_sources(
    public: Path, manifest: TaskManifest, role: str
) -> tuple[tuple[Path, str | None], ...]:
    inventory = manifest.train_inventory if role == "train" else manifest.test_inventory
    sources: list[tuple[Path, str | None]] = []
    for relative in inventory:
        path = _safe_public_path(public, relative)
        suffix = path.suffix.casefold()
        if suffix == ".csv":
            sources.append((path, None))
        elif suffix == ".zip":
            for info in _safe_zip_infos(path):
                if not info.is_dir() and Path(info.filename).suffix.casefold() == ".csv":
                    sources.append((path, info.filename))
    return tuple(sources)


def _role_table(public: Path, manifest: TaskManifest, role: str) -> _CSVTable:
    sources = _csv_sources(public, manifest, role)
    if len(sources) != 1:
        raise DatasetMaterializationError(
            f"expected exactly one public {role} CSV; found {len(sources)}"
        )
    path, member = sources[0]
    return _parse_csv(
        _read_bytes(path, member, ceiling=1_000_000_000), member or path.name
    )


def _sample_table(public: Path, manifest: TaskManifest) -> _CSVTable:
    path = _safe_public_path(public, manifest.sample.source_path)
    table = _parse_csv(
        _read_bytes(path, manifest.sample.archive_member, ceiling=1_000_000_000),
        manifest.sample.archive_member or path.name,
    )
    if table.columns != manifest.sample.columns or len(table.rows) != manifest.sample.row_count:
        raise DatasetMaterializationError("sample submission changed after manifest discovery")
    return table


def _require_columns(table: _CSVTable, required: Sequence[str], source: str) -> None:
    missing = set(required) - set(table.columns)
    if missing:
        raise DatasetMaterializationError(f"{source} lacks required columns: {sorted(missing)}")


def _ids(rows: Sequence[Mapping[str, str]], column: str, source: str) -> tuple[str, ...]:
    values = tuple(str(row[column]) for row in rows)
    if any(not value or "\x00" in value for value in values):
        raise DatasetMaterializationError(f"{source} IDs are empty")
    if len(values) != len(set(values)):
        raise DatasetMaterializationError(f"{source} IDs are duplicated")
    return values


def _float(value: str, source: str, *, allow_empty: bool = False) -> float:
    if value == "" and allow_empty:
        return float("nan")
    try:
        result = float(value)
    except ValueError as exc:
        raise DatasetMaterializationError(f"{source} value is not numeric") from exc
    if not math.isfinite(result):
        raise DatasetMaterializationError(f"{source} value is nonfinite")
    return result


def _sample_ids(sample: _CSVTable, id_column: str) -> tuple[str, ...]:
    index = sample.columns.index(id_column)
    values = tuple(row[index] for row in sample.rows)
    if len(values) != len(set(values)):
        raise DatasetMaterializationError("sample IDs are duplicated")
    return values


@dataclasses.dataclass(frozen=True)
class _AssetRef:
    path: Path
    member: str | None
    logical_name: str


def _image_refs(
    public: Path,
    manifest: TaskManifest,
    role: str,
    *,
    cleaned: bool | None = None,
) -> tuple[_AssetRef, ...]:
    refs: list[_AssetRef] = []
    for record in manifest.files:
        if record["role"] != role:
            continue
        relative = str(record["path"])
        path = _safe_public_path(public, relative)
        suffix = path.suffix.casefold()
        if suffix in _IMAGE_SUFFIXES:
            logical = relative.replace("\\", "/")
            is_clean = "clean" in logical.casefold()
            if cleaned is None or cleaned == is_clean:
                refs.append(_AssetRef(path, None, logical))
        elif suffix == ".zip":
            for info in _safe_zip_infos(path):
                if info.is_dir() or Path(info.filename).suffix.casefold() not in _IMAGE_SUFFIXES:
                    continue
                logical = f"{relative}!{info.filename}".replace("\\", "/")
                is_clean = "clean" in logical.casefold()
                if cleaned is None or cleaned == is_clean:
                    refs.append(_AssetRef(path, info.filename, logical))
    if not refs:
        label = "cleaned " if cleaned else ""
        raise DatasetMaterializationError(f"no public {label}{role} images were found")
    return tuple(refs)


def _asset_keys(ref: _AssetRef) -> tuple[str, ...]:
    logical = ref.member or ref.path.name
    normalized = logical.replace("\\", "/")
    name = Path(normalized).name
    return tuple(dict.fromkeys((normalized, name, Path(name).stem)))


def _resolve_asset(refs: Sequence[_AssetRef], identifier: str) -> _AssetRef:
    return _resolve_assets(refs, (identifier,))[0]


def _resolve_assets(
    refs: Sequence[_AssetRef], identifiers: Sequence[str]
) -> tuple[_AssetRef, ...]:
    """Resolve many image IDs without rescanning the full inventory per row."""

    by_key: dict[str, dict[tuple[str, str | None], _AssetRef]] = defaultdict(dict)
    for ref in refs:
        identity = (str(ref.path), ref.member)
        for key in _asset_keys(ref):
            by_key[key][identity] = ref
    resolved: list[_AssetRef] = []
    for identifier in identifiers:
        wanted = str(identifier).replace("\\", "/")
        wanted_keys = tuple(
            dict.fromkeys((wanted, Path(wanted).name, Path(wanted).stem))
        )
        unique: dict[tuple[str, str | None], _AssetRef] = {}
        for key in wanted_keys:
            unique.update(by_key.get(key, {}))
        if len(unique) != 1:
            raise DatasetMaterializationError(
                f"image ID {identifier!r} resolves to {len(unique)} public assets"
            )
        resolved.append(next(iter(unique.values())))
    return tuple(resolved)


def _decode_image_bytes(
    data: bytes, ref: _AssetRef, *, grayscale: bool
) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise DatasetMaterializationError("animated public images are unsupported")
            if image.width * image.height > 100_000_000:
                raise DatasetMaterializationError("public image exceeds pixel ceiling")
            converted = image.convert("L" if grayscale else "RGB")
            array = np.asarray(converted, dtype=np.float64) / 255.0
    except DatasetMaterializationError:
        raise
    except Exception as exc:
        raise DatasetMaterializationError(
            f"cannot decode public image asset: {ref.logical_name}"
        ) from exc
    if array.ndim != (2 if grayscale else 3) or not np.isfinite(array).all():
        raise DatasetMaterializationError("decoded public image has invalid shape/values")
    return array


def _decode_image(ref: _AssetRef, *, grayscale: bool) -> np.ndarray:
    data = _read_bytes(ref.path, ref.member, ceiling=64 * 1024 * 1024)
    return _decode_image_bytes(data, ref, grayscale=grayscale)


def _decode_images(
    refs: Sequence[_AssetRef], *, grayscale: bool
) -> tuple[np.ndarray, ...]:
    """Decode an ordered asset set with one validated open per ZIP archive."""

    output: list[np.ndarray | None] = [None] * len(refs)
    archived: dict[Path, list[tuple[int, _AssetRef]]] = defaultdict(list)
    for index, ref in enumerate(refs):
        if ref.member is None:
            output[index] = _decode_image(ref, grayscale=grayscale)
        else:
            archived[ref.path].append((index, ref))
    for path, members in archived.items():
        infos = {info.filename: info for info in _safe_zip_infos(path)}
        try:
            with zipfile.ZipFile(path) as archive:
                for index, ref in members:
                    info = infos.get(str(ref.member))
                    if (
                        info is None
                        or info.is_dir()
                        or info.file_size > 64 * 1024 * 1024
                    ):
                        raise DatasetMaterializationError(
                            f"zip member is missing or oversized: {ref.member}"
                        )
                    output[index] = _decode_image_bytes(
                        archive.read(info), ref, grayscale=grayscale
                    )
        except DatasetMaterializationError:
            raise
        except (KeyError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
            raise DatasetMaterializationError(
                f"cannot read public zip member from: {path.name}"
            ) from exc
    if any(item is None for item in output):
        raise DatasetMaterializationError("public image decode set is incomplete")
    return tuple(item for item in output if item is not None)


def _stack_images(images: Sequence[np.ndarray], label: str) -> np.ndarray:
    if not images:
        raise DatasetMaterializationError(f"{label} image set is empty")
    shapes = {tuple(image.shape) for image in images}
    if len(shapes) != 1:
        raise DatasetMaterializationError(f"{label} images do not share one shape")
    return np.stack(images, axis=0).astype(np.float64)


def _pad_pages_to_canvas(
    images: Sequence[np.ndarray], canvas: tuple[int, int], label: str
) -> np.ndarray:
    """Anchor variable-size grayscale pages top-left on one shared white canvas.

    The hash-pinned denoising corpus ships two page heights (258 and 420 at
    width 540) across train, cleaned, and test alike.  Padding must stay on
    the bottom/right edges only, so every original pixel keeps the one-based
    (row, column) coordinate that submission IDs reference.
    """

    if not images:
        raise DatasetMaterializationError(f"{label} image set is empty")
    height, width = canvas
    padded = []
    for image in images:
        if image.ndim != 2:
            raise DatasetMaterializationError(f"{label} pages must be grayscale")
        if image.shape[0] > height or image.shape[1] > width:
            raise DatasetMaterializationError(f"{label} page exceeds the shared canvas")
        page = np.ones((height, width), dtype=np.float64)
        page[: image.shape[0], : image.shape[1]] = image
        padded.append(page)
    return np.stack(padded, axis=0)


def _select_indices(
    *,
    task_id: str,
    row_ids: Sequence[str],
    fidelity: str,
    strata: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
) -> tuple[int, ...]:
    count = len(row_ids)
    if fidelity == "full" or count <= LOW_FIDELITY_TRAIN_CAPS[task_id]:
        return tuple(range(count))
    cap = LOW_FIDELITY_TRAIN_CAPS[task_id]
    if groups is not None:
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, group in enumerate(groups):
            grouped[str(group)].append(index)
        ordered = sorted(grouped, key=lambda value: (_hash_rank(task_id, "sample-group", value), value))
        selected: list[int] = []
        for position, group in enumerate(ordered):
            members = grouped[group]
            # At least three complete groups are mandatory for isolated folds.
            if position < FOLD_COUNT and len(selected) + len(members) > cap:
                raise DatasetMaterializationError(
                    "low-fidelity row cap cannot retain three complete sentence groups"
                )
            if position < FOLD_COUNT or len(selected) + len(members) <= cap:
                selected.extend(members)
        return tuple(sorted(selected))
    if strata is not None:
        buckets: dict[str, list[int]] = defaultdict(list)
        for index, stratum in enumerate(strata):
            buckets[str(stratum)].append(index)
        for key in buckets:
            buckets[key].sort(key=lambda index: (_hash_rank(task_id, "sample", row_ids[index]), index))
        selected = []
        keys = sorted(buckets)
        while len(selected) < cap and any(buckets.values()):
            for key in keys:
                if buckets[key] and len(selected) < cap:
                    selected.append(buckets[key].pop(0))
        return tuple(sorted(selected))
    ranked = sorted(
        range(count), key=lambda index: (_hash_rank(task_id, "sample", row_ids[index]), index)
    )[:cap]
    return tuple(sorted(ranked))


def _select_multilabel_indices(
    *,
    task_id: str,
    row_ids: Sequence[str],
    targets: np.ndarray,
    fidelity: str,
) -> tuple[int, ...]:
    """Select a bounded probe without dropping a rare public training head.

    A plain hash sample is unsafe for Jigsaw's rare labels (notably ``threat``).
    We deterministically reserve three positives and three negatives per head,
    then fill the remaining frozen budget by hash rank.  The labels are public
    training labels; private/test outcomes are never consulted.
    """

    matrix = np.asarray(targets, dtype=np.int8)
    if matrix.ndim != 2 or matrix.shape[0] != len(row_ids):
        raise DatasetMaterializationError("multilabel sampling matrix is invalid")
    if not np.isin(matrix, [0, 1]).all():
        raise DatasetMaterializationError("multilabel sampling matrix must be binary")
    if fidelity == "full" or len(row_ids) <= LOW_FIDELITY_TRAIN_CAPS[task_id]:
        return tuple(range(len(row_ids)))
    cap = LOW_FIDELITY_TRAIN_CAPS[task_id]
    selected: set[int] = set()
    for column in range(matrix.shape[1]):
        for value in (1, 0):
            candidates = np.flatnonzero(matrix[:, column] == value).tolist()
            if len(candidates) < FOLD_COUNT:
                raise DatasetMaterializationError(
                    "multilabel low-fidelity sampling needs three examples of "
                    f"each class for head {column}"
                )
            ranked = sorted(
                candidates,
                key=lambda index: (
                    _hash_rank(task_id, "multilabel-mandatory", column, value, row_ids[index]),
                    index,
                ),
            )
            selected.update(ranked[:FOLD_COUNT])
    if len(selected) > cap:
        raise DatasetMaterializationError(
            "multilabel mandatory coverage exceeds the frozen row cap"
        )
    remainder = sorted(
        (index for index in range(len(row_ids)) if index not in selected),
        key=lambda index: (
            _hash_rank(task_id, "multilabel-fill", row_ids[index]),
            index,
        ),
    )
    selected.update(remainder[: cap - len(selected)])
    return tuple(sorted(selected))


def _multilabel_folds(
    *, task_id: str, row_ids: Sequence[str], targets: np.ndarray
) -> tuple[PublicFold, ...]:
    """Deterministic iterative stratification for public multilabel folds."""

    matrix = np.asarray(targets, dtype=np.int8)
    if matrix.ndim != 2 or matrix.shape[0] != len(row_ids):
        raise DatasetMaterializationError("multilabel fold matrix is invalid")
    if len(row_ids) < FOLD_COUNT or not np.isin(matrix, [0, 1]).all():
        raise DatasetMaterializationError("multilabel folds need finite binary rows")
    # Track both positive and negative label incidence so every validation fold
    # can score every ROC-AUC head and every complementary training partition
    # still contains both classes.
    incidence = np.concatenate([matrix, 1 - matrix], axis=1)
    counts = incidence.sum(axis=0)
    if np.any(counts < FOLD_COUNT):
        raise DatasetMaterializationError(
            "three multilabel folds require three positives and negatives per head"
        )
    fold_capacities = np.asarray(
        [len(row_ids) // FOLD_COUNT + (index < len(row_ids) % FOLD_COUNT) for index in range(FOLD_COUNT)],
        dtype=int,
    )
    desired = np.zeros((FOLD_COUNT, incidence.shape[1]), dtype=int)
    for column, count in enumerate(counts.tolist()):
        base, extra = divmod(int(count), FOLD_COUNT)
        ordering = sorted(
            range(FOLD_COUNT),
            key=lambda fold: (_hash_rank(task_id, "multilabel-quota", column, fold), fold),
        )
        desired[:, column] = base
        for fold in ordering[:extra]:
            desired[fold, column] += 1

    unassigned: set[int] = set(range(len(row_ids)))
    validation: list[list[int]] = [[] for _ in range(FOLD_COUNT)]
    remaining_capacity = fold_capacities.copy()
    while unassigned:
        remaining_counts = incidence[np.asarray(sorted(unassigned), dtype=int)].sum(axis=0)
        nonzero = np.flatnonzero(remaining_counts > 0)
        if len(nonzero) == 0:  # pragma: no cover - every binary row has incidence
            break
        rare_count = int(remaining_counts[nonzero].min())
        rare_columns = [int(column) for column in nonzero if remaining_counts[column] == rare_count]
        column = min(
            rare_columns,
            key=lambda item: (_hash_rank(task_id, "multilabel-rarest", item), item),
        )
        candidates = sorted(
            (index for index in unassigned if incidence[index, column]),
            key=lambda index: (_hash_rank(task_id, "multilabel-row", row_ids[index]), index),
        )
        for row_index in candidates:
            if row_index not in unassigned:
                continue
            active = np.flatnonzero(incidence[row_index]).tolist()
            available = [fold for fold in range(FOLD_COUNT) if remaining_capacity[fold] > 0]
            if not available:
                raise DatasetMaterializationError("multilabel fold capacities were exhausted")
            fold = max(
                available,
                key=lambda item: (
                    int(desired[item, column]),
                    int(sum(max(0, desired[item, active_column]) for active_column in active)),
                    int(remaining_capacity[item]),
                    -item,
                ),
            )
            validation[fold].append(row_index)
            remaining_capacity[fold] -= 1
            for active_column in active:
                desired[fold, active_column] -= 1
            unassigned.remove(row_index)

    if unassigned or any(not rows for rows in validation):
        raise DatasetMaterializationError("multilabel fold assignment is incomplete")
    for rows in validation:
        values = matrix[np.asarray(rows, dtype=int)]
        complement = matrix[
            np.asarray(sorted(set(range(len(row_ids))) - set(rows)), dtype=int)
        ]
        for column in range(matrix.shape[1]):
            if set(values[:, column].tolist()) != {0, 1} or set(
                complement[:, column].tolist()
            ) != {0, 1}:
                raise DatasetMaterializationError(
                    "multilabel iterative stratification lost a class in a fold"
                )
    universe = set(range(len(row_ids)))
    return tuple(
        PublicFold(
            fold_id=f"public-fold-{fold_index}",
            train_indices=tuple(sorted(universe - set(rows))),
            validation_indices=tuple(sorted(rows)),
        )
        for fold_index, rows in enumerate(validation)
    )


def _folds(
    *,
    task_id: str,
    row_ids: Sequence[str],
    strata: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
) -> tuple[PublicFold, ...]:
    n_rows = len(row_ids)
    if n_rows < FOLD_COUNT:
        raise DatasetMaterializationError("three public-validation folds require three rows")
    validation: list[list[int]] = [[] for _ in range(FOLD_COUNT)]
    if groups is not None:
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, group in enumerate(groups):
            grouped[str(group)].append(index)
        if len(grouped) < FOLD_COUNT:
            raise DatasetMaterializationError(
                "sentence-group isolation requires at least three training sentences"
            )
        ordered = sorted(grouped, key=lambda value: (_hash_rank(task_id, "fold-group", value), value))
        loads = [0] * FOLD_COUNT
        for group in ordered:
            fold = min(range(FOLD_COUNT), key=lambda index: (loads[index], index))
            validation[fold].extend(grouped[group])
            loads[fold] += len(grouped[group])
    elif strata is not None:
        buckets: dict[str, list[int]] = defaultdict(list)
        for index, stratum in enumerate(strata):
            buckets[str(stratum)].append(index)
        for bucket_index, key in enumerate(sorted(buckets)):
            ranked = sorted(
                buckets[key],
                key=lambda index: (_hash_rank(task_id, "fold", row_ids[index]), index),
            )
            for position, row_index in enumerate(ranked):
                validation[(bucket_index + position) % FOLD_COUNT].append(row_index)
    else:
        ranked = sorted(
            range(n_rows),
            key=lambda index: (_hash_rank(task_id, "fold", row_ids[index]), index),
        )
        for position, row_index in enumerate(ranked):
            validation[position % FOLD_COUNT].append(row_index)
    if any(not items for items in validation):
        raise DatasetMaterializationError("deterministic three-fold assignment produced an empty fold")
    universe = set(range(n_rows))
    return tuple(
        PublicFold(
            fold_id=f"public-fold-{fold_index}",
            train_indices=tuple(sorted(universe - set(valid))),
            validation_indices=tuple(sorted(valid)),
        )
        for fold_index, valid in enumerate(validation)
    )


def _tabular_matrix(
    train_rows: Sequence[Mapping[str, str]],
    test_rows: Sequence[Mapping[str, str]],
    feature_columns: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    train_columns: list[np.ndarray] = []
    test_columns: list[np.ndarray] = []
    for column in feature_columns:
        train_values = [row[column] for row in train_rows]
        test_values = [row[column] for row in test_rows]
        numeric = True
        parsed_train: list[float] = []
        for value in train_values:
            try:
                parsed_train.append(_float(value, f"train.{column}", allow_empty=True))
            except DatasetMaterializationError:
                numeric = False
                break
        if numeric:
            parsed_test = [
                _float(value, f"test.{column}", allow_empty=True) for value in test_values
            ]
        else:
            categories = sorted({value for value in train_values if value != ""})
            if not categories:
                raise DatasetMaterializationError(f"feature {column!r} is entirely empty")
            mapping = {value: float(index) for index, value in enumerate(categories)}
            parsed_train = [mapping.get(value, -1.0) for value in train_values]
            parsed_test = [mapping.get(value, -1.0) for value in test_values]
        train_columns.append(np.asarray(parsed_train, dtype=np.float64))
        test_columns.append(np.asarray(parsed_test, dtype=np.float64))
    if not train_columns:
        raise DatasetMaterializationError("tabular task has no usable feature columns")
    return np.column_stack(train_columns), np.column_stack(test_columns)


@dataclasses.dataclass(frozen=True)
class PreparedPublicDataset:
    manifest: TaskManifest
    task: PhysicalTask
    data: InMemoryPublicData
    fidelity: str
    train_row_ids: tuple[str, ...]
    submission_ids: tuple[str, ...]
    original_train_rows: int
    train_row_cap: int | None
    sampling_strategy: str
    sampling_sha256: str
    fold_sha256: str
    data_sha256: str
    loader_record_sha256: str

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "role": "prepared_public_physical_dataset",
            "task_id": self.manifest.task_id,
            "public_manifest_sha256": self.manifest.manifest_sha256,
            "fidelity": self.fidelity,
            "original_train_rows": self.original_train_rows,
            "selected_train_rows": len(self.train_row_ids),
            "public_test_model_rows": len(self.data.test_ids),
            "submission_rows": len(self.submission_ids),
            "train_row_cap": self.train_row_cap,
            "sampling_strategy": self.sampling_strategy,
            "sampling_sha256": self.sampling_sha256,
            "fold_sha256": self.fold_sha256,
            "data_sha256": self.data_sha256,
            "task": self.task.to_dict(),
        }

    def validate(self) -> None:
        self.manifest.validate()
        if self.fidelity not in {"full", "low"}:
            raise DatasetMaterializationError("prepared dataset fidelity is invalid")
        self.data.validate(self.task)
        if self.task.task_id != self.manifest.task_id:
            raise DatasetMaterializationError("physical task is not bound to public manifest")
        if len(self.train_row_ids) != len(set(self.train_row_ids)):
            raise DatasetMaterializationError("selected training IDs are duplicated")
        if len(self.train_row_ids) != len(self.data.train_targets):
            raise DatasetMaterializationError("selected training IDs do not match data rows")
        if len(self.submission_ids) != self.manifest.sample.row_count:
            raise DatasetMaterializationError("submission IDs do not match sample row count")
        if len(self.submission_ids) != len(set(self.submission_ids)):
            raise DatasetMaterializationError("submission IDs are duplicated")
        expected_cap = (
            LOW_FIDELITY_TRAIN_CAPS[self.manifest.task_id]
            if self.fidelity == "low"
            else None
        )
        if self.train_row_cap != expected_cap:
            raise DatasetMaterializationError("prepared training cap changed")
        if self.fidelity == "full" and len(self.train_row_ids) != self.original_train_rows:
            raise DatasetMaterializationError("full fidelity omitted public training rows")
        if self.train_row_cap is not None and len(self.train_row_ids) > self.train_row_cap:
            raise DatasetMaterializationError("low fidelity exceeded its frozen row cap")
        sampling_payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.manifest.task_id,
            "public_manifest_sha256": self.manifest.manifest_sha256,
            "sampling_seed": SAMPLING_SEED,
            "fidelity": self.fidelity,
            "strategy": self.sampling_strategy,
            "train_row_cap": self.train_row_cap,
            "original_train_rows": self.original_train_rows,
            "selected_train_ids": list(self.train_row_ids),
        }
        if stable_hash(sampling_payload) != self.sampling_sha256:
            raise DatasetMaterializationError("prepared sampling hash changed")
        if self.fold_sha256 != self.data.fold_sha256:
            raise DatasetMaterializationError("prepared fold hash changed")
        expected_data = stable_hash(
            {
                "train_inputs": _value_sha256(self.data.train_inputs),
                "train_targets": _value_sha256(self.data.train_targets),
                "test_inputs": _value_sha256(self.data.test_inputs),
                "test_ids": _value_sha256(self.data.test_ids),
            }
        )
        if expected_data != self.data_sha256:
            raise DatasetMaterializationError("prepared in-memory data hash changed")
        if stable_hash(self._payload()) != self.loader_record_sha256:
            raise DatasetMaterializationError("prepared loader record hash changed")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return self._payload() | {"loader_record_sha256": self.loader_record_sha256}


@dataclasses.dataclass(frozen=True)
class _LoadedParts:
    task: PhysicalTask
    train_inputs: Any
    train_targets: Any
    test_inputs: Any
    test_ids: tuple[str, ...]
    train_ids: tuple[str, ...]
    submission_ids: tuple[str, ...]
    folds: tuple[PublicFold, ...]
    original_train_rows: int
    sampling_strategy: str


def _load_aerial(
    public: Path, manifest: TaskManifest, sample: _CSVTable, fidelity: str
) -> _LoadedParts:
    train = _role_table(public, manifest, "train")
    _require_columns(train, ("id", "has_cactus"), "aerial train")
    rows = train.dictionaries()
    row_ids = _ids(rows, "id", "aerial train")
    labels = tuple(int(_float(row["has_cactus"], "has_cactus")) for row in rows)
    if any(label not in {0, 1} for label in labels) or set(labels) != {0, 1}:
        raise DatasetMaterializationError("aerial labels must contain binary classes 0 and 1")
    selected = _select_indices(
        task_id=manifest.task_id,
        row_ids=row_ids,
        fidelity=fidelity,
        strata=tuple(map(str, labels)),
    )
    selected_ids = tuple(row_ids[index] for index in selected)
    selected_labels = tuple(labels[index] for index in selected)
    train_refs = _image_refs(public, manifest, "train")
    test_refs = _image_refs(public, manifest, "test")
    sample_ids = _sample_ids(sample, "id")
    train_images = _stack_images(
        _decode_images(
            _resolve_assets(train_refs, selected_ids), grayscale=False
        ),
        "aerial train",
    )
    test_images = _stack_images(
        _decode_images(_resolve_assets(test_refs, sample_ids), grayscale=False),
        "aerial test",
    )
    if train_images.shape[1:] != test_images.shape[1:]:
        raise DatasetMaterializationError("aerial train/test image shapes differ")
    folds = _folds(
        task_id=manifest.task_id,
        row_ids=selected_ids,
        strata=tuple(map(str, selected_labels)),
    )
    return _LoadedParts(
        PhysicalTask(manifest.task_id, "binary", "roc_auc", "maximize", class_labels=(0, 1)),
        train_images,
        np.asarray(selected_labels, dtype=np.int64),
        test_images,
        sample_ids,
        selected_ids,
        sample_ids,
        folds,
        len(rows),
        "stratified_binary",
    )


def _load_text(
    public: Path, manifest: TaskManifest, sample: _CSVTable, fidelity: str
) -> _LoadedParts:
    train = _role_table(public, manifest, "train")
    test = _role_table(public, manifest, "test")
    sample_ids = _sample_ids(sample, "id")
    if manifest.submission_family == "multilabel":
        targets = manifest.sample.target_columns
        _require_columns(train, ("id", "comment_text", *targets), "jigsaw train")
        _require_columns(test, ("id", "comment_text"), "jigsaw test")
        train_rows, test_rows = train.dictionaries(), test.dictionaries()
        row_ids = _ids(train_rows, "id", "jigsaw train")
        test_ids = _ids(test_rows, "id", "jigsaw test")
        if test_ids != sample_ids:
            raise DatasetMaterializationError("jigsaw test IDs/order differ from sample")
        matrix = np.asarray(
            [[_float(row[column], f"jigsaw.{column}") for column in targets] for row in train_rows],
            dtype=np.float64,
        )
        if not np.isin(matrix, [0.0, 1.0]).all():
            raise DatasetMaterializationError("jigsaw labels must be binary")
        selected = _select_multilabel_indices(
            task_id=manifest.task_id,
            row_ids=row_ids,
            targets=matrix,
            fidelity=fidelity,
        )
        selected_ids = tuple(row_ids[index] for index in selected)
        selected_targets = matrix[np.asarray(selected, dtype=int)]
        for column in range(selected_targets.shape[1]):
            if len(set(selected_targets[:, column].tolist())) != 2:
                raise DatasetMaterializationError("sampled jigsaw head lost a target class")
        folds = _multilabel_folds(
            task_id=manifest.task_id,
            row_ids=selected_ids,
            targets=selected_targets,
        )
        return _LoadedParts(
            PhysicalTask(
                manifest.task_id,
                "multilabel",
                "mean_columnwise_roc_auc",
                "maximize",
                target_names=targets,
            ),
            [train_rows[index]["comment_text"] for index in selected],
            selected_targets,
            [row["comment_text"] for row in test_rows],
            test_ids,
            selected_ids,
            sample_ids,
            folds,
            len(train_rows),
            "multilabel_iterative_stratified",
        )

    _require_columns(train, ("id", "text", "author"), "spooky train")
    _require_columns(test, ("id", "text"), "spooky test")
    train_rows, test_rows = train.dictionaries(), test.dictionaries()
    row_ids = _ids(train_rows, "id", "spooky train")
    test_ids = _ids(test_rows, "id", "spooky test")
    if test_ids != sample_ids:
        raise DatasetMaterializationError("spooky test IDs/order differ from sample")
    class_labels = manifest.sample.target_columns
    authors = tuple(row["author"] for row in train_rows)
    if set(authors) != set(class_labels):
        raise DatasetMaterializationError("spooky training classes differ from sample columns")
    selected = _select_indices(
        task_id=manifest.task_id, row_ids=row_ids, fidelity=fidelity, strata=authors
    )
    selected_ids = tuple(row_ids[index] for index in selected)
    selected_authors = tuple(authors[index] for index in selected)
    folds = _folds(task_id=manifest.task_id, row_ids=selected_ids, strata=selected_authors)
    return _LoadedParts(
        PhysicalTask(
            manifest.task_id,
            "multiclass",
            "multiclass_log_loss",
            "minimize",
            class_labels=class_labels,
        ),
        [train_rows[index]["text"] for index in selected],
        np.asarray(selected_authors, dtype=object),
        [row["text"] for row in test_rows],
        test_ids,
        selected_ids,
        sample_ids,
        folds,
        len(train_rows),
        "stratified_multiclass",
    )


def _load_tabular(
    public: Path, manifest: TaskManifest, sample: _CSVTable, fidelity: str
) -> _LoadedParts:
    spec = get_task_spec(manifest.task_id)
    train = _role_table(public, manifest, "train")
    test = _role_table(public, manifest, "test")
    _require_columns(train, (spec.id_column, *spec.training_label_columns), "tabular train")
    _require_columns(test, (spec.id_column,), "tabular test")
    forbidden_test = set(spec.training_label_columns) | set(manifest.sample.target_columns)
    leaked = [
        column
        for column in test.columns
        if column in forbidden_test or _LABEL_LIKE.fullmatch(column)
    ]
    if leaked:
        raise DatasetMaterializationError(f"label-like columns found in test table: {leaked}")
    feature_columns = tuple(
        column
        for column in train.columns
        if column not in {spec.id_column, *spec.training_label_columns}
    )
    if tuple(column for column in test.columns if column != spec.id_column) != feature_columns:
        raise DatasetMaterializationError("tabular train/test feature columns or order differ")
    train_rows, test_rows = train.dictionaries(), test.dictionaries()
    row_ids = _ids(train_rows, spec.id_column, "tabular train")
    test_ids = _ids(test_rows, spec.id_column, "tabular test")
    sample_ids = _sample_ids(sample, spec.id_column)
    if test_ids != sample_ids:
        raise DatasetMaterializationError("tabular test IDs/order differ from sample")
    train_matrix, test_matrix = _tabular_matrix(train_rows, test_rows, feature_columns)

    if manifest.submission_family == "multiclass":
        label_column = spec.training_label_columns[0]
        labels = tuple(row[label_column] for row in train_rows)
        sample_columns = manifest.sample.target_columns
        if set(labels) == set(sample_columns):
            class_labels = sample_columns
        elif all(column.startswith("species_") for column in sample_columns) and set(labels) == {
            column[len("species_") :] for column in sample_columns
        }:
            class_labels = tuple(column[len("species_") :] for column in sample_columns)
        else:
            raise DatasetMaterializationError("leaf classes cannot be aligned to sample columns")
        selected = _select_indices(
            task_id=manifest.task_id, row_ids=row_ids, fidelity=fidelity, strata=labels
        )
        selected_ids = tuple(row_ids[index] for index in selected)
        selected_labels = tuple(labels[index] for index in selected)
        folds = _folds(
            task_id=manifest.task_id, row_ids=selected_ids, strata=selected_labels
        )
        return _LoadedParts(
            PhysicalTask(
                manifest.task_id,
                "multiclass",
                "multiclass_log_loss",
                "minimize",
                class_labels=class_labels,
            ),
            train_matrix[np.asarray(selected, dtype=int)],
            np.asarray(selected_labels, dtype=object),
            test_matrix,
            test_ids,
            selected_ids,
            sample_ids,
            folds,
            len(train_rows),
            "stratified_multiclass",
        )

    targets = spec.training_label_columns
    target_matrix = np.asarray(
        [[_float(row[column], f"nomad.{column}") for column in targets] for row in train_rows],
        dtype=np.float64,
    )
    if (target_matrix < 0).any():
        raise DatasetMaterializationError("NOMAD RMSLE targets must be nonnegative")
    selected = _select_indices(
        task_id=manifest.task_id, row_ids=row_ids, fidelity=fidelity
    )
    selected_ids = tuple(row_ids[index] for index in selected)
    folds = _folds(task_id=manifest.task_id, row_ids=selected_ids)
    return _LoadedParts(
        PhysicalTask(
            manifest.task_id,
            "regression",
            "mean_columnwise_rmsle",
            "minimize",
            target_names=targets,
        ),
        train_matrix[np.asarray(selected, dtype=int)],
        target_matrix[np.asarray(selected, dtype=int)],
        test_matrix,
        test_ids,
        selected_ids,
        sample_ids,
        folds,
        len(train_rows),
        "deterministic_hash_sample",
    )


def _pixel_id(value: str) -> tuple[str, int, int]:
    pieces = str(value).rsplit("_", 2)
    if len(pieces) != 3 or not pieces[0]:
        raise DatasetMaterializationError(f"invalid denoising pixel ID: {value}")
    try:
        row, column = int(pieces[1]), int(pieces[2])
    except ValueError as exc:
        raise DatasetMaterializationError(f"invalid denoising pixel coordinates: {value}") from exc
    if row < 1 or column < 1:
        raise DatasetMaterializationError("denoising pixel coordinates must be one-based")
    return pieces[0], row - 1, column - 1


def _ref_stem(ref: _AssetRef) -> str:
    return Path(ref.member or ref.path.name).stem


def _load_denoising(
    public: Path, manifest: TaskManifest, sample: _CSVTable, fidelity: str
) -> _LoadedParts:
    sample_ids = _sample_ids(sample, "id")
    pixel_rows = tuple(_pixel_id(value) for value in sample_ids)
    test_image_ids = tuple(dict.fromkeys(image_id for image_id, _, _ in pixel_rows))
    dirty_refs = _image_refs(public, manifest, "train", cleaned=False)
    clean_refs = _image_refs(public, manifest, "train", cleaned=True)
    dirty_ids = {_ref_stem(ref) for ref in dirty_refs}
    clean_ids = {_ref_stem(ref) for ref in clean_refs}
    if dirty_ids != clean_ids or len(dirty_ids) < FOLD_COUNT:
        raise DatasetMaterializationError("dirty/clean training image IDs are not exact pairs")
    row_ids = tuple(sorted(dirty_ids))
    selected = _select_indices(
        task_id=manifest.task_id, row_ids=row_ids, fidelity=fidelity
    )
    selected_ids = tuple(row_ids[index] for index in selected)
    # Decode every page first: the shared canvas is the elementwise maximum
    # over all train, cleaned, and test pages, so it cannot depend on which
    # subset a fidelity level selects.
    dirty_pages = dict(
        zip(row_ids, _decode_images(_resolve_assets(dirty_refs, row_ids), grayscale=True))
    )
    clean_pages = dict(
        zip(row_ids, _decode_images(_resolve_assets(clean_refs, row_ids), grayscale=True))
    )
    for image_id in row_ids:
        if dirty_pages[image_id].shape != clean_pages[image_id].shape:
            raise DatasetMaterializationError(
                "dirty/clean training pages are not shape-exact pairs"
            )
    test_refs = _image_refs(public, manifest, "test", cleaned=False)
    test_decoded = _decode_images(_resolve_assets(test_refs, test_image_ids), grayscale=True)
    every_page = [*dirty_pages.values(), *clean_pages.values(), *test_decoded]
    canvas = (
        max(page.shape[0] for page in every_page),
        max(page.shape[1] for page in every_page),
    )
    train_dirty = _pad_pages_to_canvas(
        [dirty_pages[image_id] for image_id in selected_ids], canvas, "dirty train"
    )
    train_clean = _pad_pages_to_canvas(
        [clean_pages[image_id] for image_id in selected_ids], canvas, "clean train"
    )
    if train_dirty.shape != train_clean.shape:
        raise DatasetMaterializationError("dirty and clean image tensor shapes differ")
    test_images = _pad_pages_to_canvas(list(test_decoded), canvas, "dirty test")
    if train_dirty.shape[1:] != test_images.shape[1:]:
        raise DatasetMaterializationError("denoising train/test image shapes differ")
    test_page_shapes = {
        image_id: page.shape for image_id, page in zip(test_image_ids, test_decoded)
    }
    for image_id, row, column in pixel_rows:
        shape = test_page_shapes.get(image_id)
        if shape is None or row >= shape[0] or column >= shape[1]:
            raise DatasetMaterializationError("sample pixel ID is outside a public test image")
    folds = _folds(task_id=manifest.task_id, row_ids=selected_ids)
    return _LoadedParts(
        PhysicalTask(manifest.task_id, "denoising", "rmse", "minimize"),
        train_dirty,
        train_clean,
        test_images,
        test_image_ids,
        selected_ids,
        sample_ids,
        folds,
        len(row_ids),
        "image_level_hash_sample",
    )


def _load_seq2seq(
    public: Path, manifest: TaskManifest, sample: _CSVTable, fidelity: str
) -> _LoadedParts:
    train = _role_table(public, manifest, "train")
    test = _role_table(public, manifest, "test")
    required_train = ("sentence_id", "token_id", "before", "after")
    required_test = ("sentence_id", "token_id", "before")
    _require_columns(train, required_train, "normalization train")
    _require_columns(test, required_test, "normalization test")
    train_rows, test_rows = train.dictionaries(), test.dictionaries()

    def token_id(row: Mapping[str, str]) -> str:
        sentence = str(row["sentence_id"])
        token = str(row["token_id"])
        if not sentence or not token:
            raise DatasetMaterializationError("normalization sentence/token IDs are empty")
        return f"{sentence}_{token}"

    row_ids = tuple(token_id(row) for row in train_rows)
    if len(row_ids) != len(set(row_ids)):
        raise DatasetMaterializationError("normalization training token IDs are duplicated")
    test_ids = tuple(token_id(row) for row in test_rows)
    if len(test_ids) != len(set(test_ids)):
        raise DatasetMaterializationError("normalization test token IDs are duplicated")
    sample_ids = _sample_ids(sample, "id")
    if test_ids != sample_ids:
        raise DatasetMaterializationError("normalization test IDs/order differ from sample")
    groups = tuple(str(row["sentence_id"]) for row in train_rows)
    selected = _select_indices(
        task_id=manifest.task_id,
        row_ids=row_ids,
        fidelity=fidelity,
        groups=groups,
    )
    selected_ids = tuple(row_ids[index] for index in selected)
    selected_groups = tuple(groups[index] for index in selected)
    folds = _folds(
        task_id=manifest.task_id,
        row_ids=selected_ids,
        groups=selected_groups,
    )
    return _LoadedParts(
        PhysicalTask(manifest.task_id, "token", "token_accuracy", "maximize"),
        [train_rows[index]["before"] for index in selected],
        np.asarray([train_rows[index]["after"] for index in selected], dtype=object),
        [row["before"] for row in test_rows],
        test_ids,
        selected_ids,
        sample_ids,
        folds,
        len(train_rows),
        "sentence_group_hash_sample",
    )


def load_prepared_public(
    data_root: Path, task_id: str, *, fidelity: str = "full"
) -> PreparedPublicDataset:
    """Load one audited JSMB task into deterministic path-free public memory."""

    if fidelity not in {"full", "low"}:
        raise DatasetMaterializationError("fidelity must be 'full' or 'low'")
    if task_id not in LOW_FIDELITY_TRAIN_CAPS:
        # ``discover_public_task`` also rejects this, but fail before touching disk.
        raise DatasetMaterializationError(f"task is outside JSMB-8: {task_id}")
    try:
        manifest = discover_public_task(Path(data_root), task_id)
        public = public_root_for(Path(data_root), task_id)
    except TaskAdapterError as exc:
        raise DatasetMaterializationError(str(exc)) from exc
    sample = _sample_table(public, manifest)
    if manifest.task_id == "aerial-cactus-identification":
        parts = _load_aerial(public, manifest, sample, fidelity)
    elif manifest.task_id == "denoising-dirty-documents":
        parts = _load_denoising(public, manifest, sample, fidelity)
    elif manifest.modality == "text":
        parts = _load_text(public, manifest, sample, fidelity)
    elif manifest.modality == "tabular":
        parts = _load_tabular(public, manifest, sample, fidelity)
    elif manifest.modality == "seq2seq":
        parts = _load_seq2seq(public, manifest, sample, fidelity)
    else:
        raise DatasetMaterializationError("locked task modality has no physical loader")
    data = InMemoryPublicData(
        train_inputs=parts.train_inputs,
        train_targets=parts.train_targets,
        test_inputs=parts.test_inputs,
        test_ids=parts.test_ids,
        folds=parts.folds,
    )
    data.validate(parts.task)
    cap = LOW_FIDELITY_TRAIN_CAPS[task_id] if fidelity == "low" else None
    sampling_payload = {
        "schema_version": SCHEMA_VERSION,
        "task_id": task_id,
        "public_manifest_sha256": manifest.manifest_sha256,
        "sampling_seed": SAMPLING_SEED,
        "fidelity": fidelity,
        "strategy": parts.sampling_strategy,
        "train_row_cap": cap,
        "original_train_rows": parts.original_train_rows,
        "selected_train_ids": list(parts.train_ids),
    }
    sampling_hash = stable_hash(sampling_payload)
    data_hash = stable_hash(
        {
            "train_inputs": _value_sha256(data.train_inputs),
            "train_targets": _value_sha256(data.train_targets),
            "test_inputs": _value_sha256(data.test_inputs),
            "test_ids": _value_sha256(data.test_ids),
        }
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "role": "prepared_public_physical_dataset",
        "task_id": manifest.task_id,
        "public_manifest_sha256": manifest.manifest_sha256,
        "fidelity": fidelity,
        "original_train_rows": parts.original_train_rows,
        "selected_train_rows": len(parts.train_ids),
        "public_test_model_rows": len(parts.test_ids),
        "submission_rows": len(parts.submission_ids),
        "train_row_cap": cap,
        "sampling_strategy": parts.sampling_strategy,
        "sampling_sha256": sampling_hash,
        "fold_sha256": data.fold_sha256,
        "data_sha256": data_hash,
        "task": parts.task.to_dict(),
    }
    result = PreparedPublicDataset(
        manifest=manifest,
        task=parts.task,
        data=data,
        fidelity=fidelity,
        train_row_ids=parts.train_ids,
        submission_ids=parts.submission_ids,
        original_train_rows=parts.original_train_rows,
        train_row_cap=cap,
        sampling_strategy=parts.sampling_strategy,
        sampling_sha256=sampling_hash,
        fold_sha256=data.fold_sha256,
        data_sha256=data_hash,
        loader_record_sha256=stable_hash(payload),
    )
    result.validate()
    return result


def _format_float(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DatasetMaterializationError("submission prediction is not numeric") from exc
    if not math.isfinite(number):
        raise DatasetMaterializationError("submission prediction is nonfinite")
    if number == 0.0:
        return "0"
    return format(number, ".17g")


def _submission_rows(
    prepared: PreparedPublicDataset, predictions: Any
) -> tuple[tuple[str, ...], ...]:
    family = prepared.manifest.submission_family
    ids = prepared.submission_ids
    target_count = len(prepared.manifest.sample.target_columns)
    if family == "seq2seq":
        values = np.asarray(predictions)
        if values.ndim != 1 or values.shape[0] != len(ids):
            raise DatasetMaterializationError("seq2seq prediction shape differs from sample")
        rows = []
        for identifier, value in zip(ids, values.tolist()):
            if not isinstance(value, str) or not value or "\x00" in value:
                raise DatasetMaterializationError("seq2seq prediction is invalid text")
            rows.append((identifier, value))
        return tuple(rows)
    if family == "image_to_image":
        values = np.asarray(predictions, dtype=np.float64)
        test_ids = tuple(map(str, prepared.data.test_ids))
        if values.ndim != 3 or values.shape[0] != len(test_ids) or not np.isfinite(values).all():
            raise DatasetMaterializationError("denoising prediction tensor shape/values are invalid")
        if ((values < 0.0) | (values > 1.0)).any():
            raise DatasetMaterializationError(
                "denoising predictions must stay in the public pixel range [0, 1]"
            )
        image_index = {identifier: index for index, identifier in enumerate(test_ids)}
        rows = []
        for identifier in ids:
            image_id, row, column = _pixel_id(identifier)
            if image_id not in image_index or row >= values.shape[1] or column >= values.shape[2]:
                raise DatasetMaterializationError("denoising pixel prediction is out of bounds")
            rows.append((identifier, _format_float(values[image_index[image_id], row, column])))
        return tuple(rows)

    values = np.asarray(predictions, dtype=np.float64)
    model_rows = len(prepared.data.test_ids)
    if family == "binary":
        if values.shape != (model_rows, 2) or len(ids) != model_rows or target_count != 1:
            raise DatasetMaterializationError("binary prediction shape differs from physical contract")
        if not np.isfinite(values).all():
            raise DatasetMaterializationError("binary physical probabilities are nonfinite")
        if ((values < 0.0) | (values > 1.0)).any() or not np.allclose(
            values.sum(axis=1), 1.0, rtol=0.0, atol=1e-6
        ):
            raise DatasetMaterializationError("binary physical probabilities are malformed")
        matrix = values[:, 1:2]
    else:
        if values.ndim != 2 or values.shape != (model_rows, target_count) or len(ids) != model_rows:
            raise DatasetMaterializationError("prediction matrix shape differs from sample contract")
        matrix = values
    if not np.isfinite(matrix).all():
        raise DatasetMaterializationError("submission predictions are nonfinite")
    if family in {"multiclass", "multilabel"} and (
        ((matrix < 0.0) | (matrix > 1.0)).any()
    ):
        raise DatasetMaterializationError(
            f"{family} probabilities must stay in [0, 1]"
        )
    if family == "multiclass" and not np.allclose(
        matrix.sum(axis=1), 1.0, rtol=0.0, atol=1e-6
    ):
        raise DatasetMaterializationError(
            "multiclass probabilities must sum to one per row"
        )
    if family == "regression" and "rmsle" in prepared.task.metric_name and (
        matrix < 0.0
    ).any():
        raise DatasetMaterializationError(
            "RMSLE submission predictions must be nonnegative"
        )
    return tuple(
        (identifier, *(_format_float(value) for value in matrix[index]))
        for index, identifier in enumerate(ids)
    )


def _assert_destination_safe(destination: Path) -> None:
    absolute = Path(os.path.abspath(os.fspath(destination)))
    if absolute.suffix.casefold() != ".csv" or _forbidden_name(absolute.name):
        raise DatasetMaterializationError("candidate destination must be a safe CSV name")
    absolute.parent.mkdir(parents=True, exist_ok=True)
    current = Path(absolute.anchor)
    for part in absolute.parent.parts[1:]:
        current = current / part
        if stat.S_ISLNK(current.lstat().st_mode):
            raise DatasetMaterializationError("candidate destination parent may not be a symlink")
    if absolute.exists() and stat.S_ISLNK(absolute.lstat().st_mode):
        raise DatasetMaterializationError("candidate destination may not be a symlink")


def build_candidate_submission(
    prepared: PreparedPublicDataset,
    predictions: Any,
    destination: Path,
) -> SubmissionValidation:
    """Write exact sample-ordered CSV bytes, then run score-blind validation."""

    prepared.validate()
    destination = Path(os.path.abspath(os.fspath(destination)))
    _assert_destination_safe(destination)
    rows = _submission_rows(prepared, predictions)
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(prepared.manifest.sample.columns)
    writer.writerows(rows)
    payload = text.getvalue().encode("utf-8")
    descriptor = -1
    temporary: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.jsmb-", suffix=".csv", dir=destination.parent
        )
        temporary = Path(temporary_name)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        # Validate the completed temporary bytes before replacing any prior
        # candidate. The final path is validated again because its lexical path
        # is part of SubmissionValidation's content-addressed evidence.
        validate_submission(temporary, prepared.manifest)
        os.replace(temporary, destination)
        temporary = None
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return validate_submission(destination, prepared.manifest)
    except TaskAdapterError as exc:
        raise DatasetMaterializationError(str(exc)) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary is not None:
            try:
                if not temporary.is_symlink():
                    temporary.unlink()
            except FileNotFoundError:
                pass


__all__ = [
    "DatasetMaterializationError",
    "FOLD_COUNT",
    "LOW_FIDELITY_TRAIN_CAPS",
    "PreparedPublicDataset",
    "SAMPLING_SEED",
    "build_candidate_submission",
    "load_prepared_public",
]
