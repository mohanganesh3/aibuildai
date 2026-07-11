#!/usr/bin/env python3
"""Acquire and normalize the official UCI YouTube Spam Collection deterministically."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


SOURCE_URL = (
    "https://archive.ics.uci.edu/static/public/380/"
    "youtube%2Bspam%2Bcollection.zip"
)
SOURCE_PAGE = (
    "https://archive.ics.uci.edu/dataset/380/"
    "youtube%2Bspam%2Bcollection"
)
SOURCE_DOI = "10.24432/C58885"
LICENSE = "CC BY 4.0"

# Counts are copied from the official dataset card and are validation constraints, not observed
# model outcomes. Keys are official member basenames.
EXPECTED = {
    "Youtube01-Psy.csv": {"group": "psy", "ham": 175, "spam": 175},
    "Youtube02-KatyPerry.csv": {"group": "katyperry", "ham": 175, "spam": 175},
    "Youtube03-LMFAO.csv": {"group": "lmfao", "ham": 202, "spam": 236},
    "Youtube04-Eminem.csv": {"group": "eminem", "ham": 203, "spam": 245},
    "Youtube05-Shakira.csv": {"group": "shakira", "ham": 196, "spam": 174},
}
EXPECTED_TOTAL = 1956
REQUIRED_COLUMNS = {"COMMENT_ID", "AUTHOR", "DATE", "CONTENT", "CLASS"}


class AcquisitionError(RuntimeError):
    pass


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_write(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _decode_member(raw: bytes, member: str) -> str:
    # UCI files are UTF-8 CSVs; utf-8-sig admits only the optional BOM and remains strict.
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AcquisitionError(f"{member} is not strict UTF-8") from exc


def _parse_member(raw: bytes, member: str, cfg: dict[str, Any]) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(_decode_member(raw, member), newline=""))
    fields = set(reader.fieldnames or [])
    if fields != REQUIRED_COLUMNS:
        raise AcquisitionError(
            f"{member} schema mismatch: expected {sorted(REQUIRED_COLUMNS)}, found {sorted(fields)}"
        )
    records: list[dict[str, str]] = []
    for position, row in enumerate(reader):
        if set(row) != REQUIRED_COLUMNS or any(row[name] is None for name in REQUIRED_COLUMNS):
            raise AcquisitionError(f"{member} has malformed CSV row {position}")
        comment_id = str(row["COMMENT_ID"]).strip()
        text = str(row["CONTENT"])
        class_value = str(row["CLASS"]).strip()
        if not comment_id or not text or class_value not in {"0", "1"}:
            raise AcquisitionError(f"{member} has invalid row {position}")
        label = "spam" if class_value == "1" else "ham"
        identity = sha256_bytes(comment_id.encode("utf-8"))[:16]
        records.append(
            {
                "id": f"{cfg['group']}:{position:04d}:{identity}",
                "text": text,
                "label": label,
                "video": str(cfg["group"]),
                "comment_id": comment_id,
            }
        )
    expected_counts = Counter(
        {"ham": int(cfg["ham"]), "spam": int(cfg["spam"])}
    )
    actual_counts = Counter(record["label"] for record in records)
    if actual_counts != expected_counts:
        raise AcquisitionError(
            f"{member} class-count mismatch: expected {dict(expected_counts)}, "
            f"found {dict(actual_counts)}"
        )
    return records


def parse_archive(archive: bytes) -> tuple[list[dict[str, str]], dict[str, Any]]:
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            by_basename: dict[str, str] = {}
            for name in bundle.namelist():
                basename = Path(name).name
                if basename in EXPECTED:
                    if basename in by_basename:
                        raise AcquisitionError(f"archive repeats expected member {basename}")
                    by_basename[basename] = name
            if set(by_basename) != set(EXPECTED):
                raise AcquisitionError(
                    "archive member mismatch: "
                    f"missing={sorted(set(EXPECTED) - set(by_basename))}, "
                    f"unexpected_expected_aliases={sorted(set(by_basename) - set(EXPECTED))}"
                )
            records: list[dict[str, str]] = []
            members: dict[str, Any] = {}
            for basename, cfg in EXPECTED.items():
                raw = bundle.read(by_basename[basename])
                parsed = _parse_member(raw, basename, cfg)
                records.extend(parsed)
                members[basename] = {
                    "archive_member": by_basename[basename],
                    "raw_sha256": sha256_bytes(raw),
                    "row_count": len(parsed),
                    "class_counts": dict(
                        sorted(Counter(record["label"] for record in parsed).items())
                    ),
                    "group": cfg["group"],
                    "duplicate_comment_id_groups": int(
                        sum(
                            count > 1
                            for count in Counter(
                                record["comment_id"] for record in parsed
                            ).values()
                        )
                    ),
                    "duplicate_comment_id_rows": int(
                        sum(
                            count - 1
                            for count in Counter(
                                record["comment_id"] for record in parsed
                            ).values()
                            if count > 1
                        )
                    ),
                    "duplicate_comment_id_text_disagreement_groups": int(
                        sum(
                            len({record["text"] for record in parsed if record["comment_id"] == key}) > 1
                            for key, count in Counter(
                                record["comment_id"] for record in parsed
                            ).items()
                            if count > 1
                        )
                    ),
                    "duplicate_comment_id_label_disagreement_groups": int(
                        sum(
                            len({record["label"] for record in parsed if record["comment_id"] == key}) > 1
                            for key, count in Counter(
                                record["comment_id"] for record in parsed
                            ).items()
                            if count > 1
                        )
                    ),
                }
    except zipfile.BadZipFile as exc:
        raise AcquisitionError("UCI response is not a valid ZIP archive") from exc

    if len(records) != EXPECTED_TOTAL:
        raise AcquisitionError(
            f"row-count mismatch: expected {EXPECTED_TOTAL}, found {len(records)}"
        )
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise AcquisitionError("normalized row IDs are not unique")

    normalized_labels: dict[str, set[str]] = {}
    normalized_groups: dict[str, set[str]] = {}
    normalized_counts: Counter[str] = Counter()
    for record in records:
        key = " ".join(record["text"].split()).casefold()
        normalized_labels.setdefault(key, set()).add(record["label"])
        normalized_groups.setdefault(key, set()).add(record["video"])
        normalized_counts[key] += 1
    conflicts = [key for key, values in normalized_labels.items() if len(values) > 1]
    if conflicts:
        raise AcquisitionError(
            f"normalized duplicate texts have conflicting labels: {len(conflicts)} groups"
        )
    return records, {
        "archive_sha256": sha256_bytes(archive),
        "row_count": len(records),
        "class_counts": dict(
            sorted(Counter(record["label"] for record in records).items())
        ),
        "video_counts": dict(
            sorted(Counter(record["video"] for record in records).items())
        ),
        "members": members,
        "normalized_duplicate_groups": sum(
            1 for count in normalized_counts.values() if count > 1
        ),
        "cross_video_duplicate_groups": sum(
            1 for values in normalized_groups.values() if len(values) > 1
        ),
        "conflicting_duplicate_groups": 0,
    }


def csv_bytes(records: list[dict[str, str]], fields: list[str]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue().encode("utf-8")


def acquire(destination: Path, archive: bytes) -> dict[str, Any]:
    records, audit = parse_archive(archive)
    # Exact normalized comments can otherwise leak across held-out videos. The rule is frozen before
    # acquisition: retain the first occurrence in official member/chronological order, after first
    # proving that duplicates do not disagree on the label.
    canonical_records: list[dict[str, str]] = []
    seen_normalized: set[str] = set()
    removed_by_video: Counter[str] = Counter()
    for record in records:
        normalized = " ".join(record["text"].split()).casefold()
        if normalized in seen_normalized:
            removed_by_video[record["video"]] += 1
            continue
        seen_normalized.add(normalized)
        canonical_records.append(record)
    fields = ["id", "text", "label", "video", "comment_id"]
    train = csv_bytes(canonical_records, fields)
    test = csv_bytes([], ["id", "text"])
    manifest = {
        "schema_version": 1,
        "source": {
            "name": "YouTube Spam Collection",
            "page": SOURCE_PAGE,
            "download_url": SOURCE_URL,
            "doi": SOURCE_DOI,
            "license": LICENSE,
            "citation": (
                "Alberto, T. & Lochter, J. (2015). YouTube Spam Collection. "
                "UCI Machine Learning Repository."
            ),
        },
        **audit,
        "raw_row_count": audit["row_count"],
        "canonical_row_count": len(canonical_records),
        "canonical_class_counts": dict(
            sorted(Counter(record["label"] for record in canonical_records).items())
        ),
        "canonical_video_counts": dict(
            sorted(Counter(record["video"] for record in canonical_records).items())
        ),
        "removed_normalized_duplicate_rows": len(records) - len(canonical_records),
        "removed_duplicate_rows_by_video": dict(sorted(removed_by_video.items())),
        "train_csv_sha256": sha256_bytes(train),
        "test_csv_sha256": sha256_bytes(test),
        "group_policy": "video slug stored before first ':' in canonical row ID",
        "identity_policy": (
            "video, official source position, and COMMENT_ID hash form canonical identity; "
            "COMMENT_ID alone is audited but is not assumed unique"
        ),
        "dedup_policy": (
            "retain first exact whitespace/casefold normalized text in official "
            "member and chronological order; conflicting labels abort before removal"
        ),
        "split_policy": "all official rows in grouped OOF development set; header-only test file",
    }
    atomic_write(destination / "source.zip", archive)
    atomic_write(destination / "train.csv", train)
    atomic_write(destination / "test.csv", test)
    encoded_manifest = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    atomic_write(destination / "manifest.json", encoded_manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination", type=Path, default=Path("data/youtube_external_validation")
    )
    parser.add_argument("--url", default=SOURCE_URL)
    args = parser.parse_args()
    request = urllib.request.Request(
        args.url,
        headers={"User-Agent": "AIBuildAI-DataMaster-research-pilot/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        archive = response.read()
    manifest = acquire(args.destination, archive)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
