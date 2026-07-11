#!/usr/bin/env python3
"""Acquire and normalize the official UCI SMS Spam Collection deterministically."""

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
    "https://archive.ics.uci.edu/static/public/228/"
    "sms%2Bspam%2Bcollection.zip"
)
SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/228/sms"
SOURCE_DOI = "10.24432/C5CC84"
LICENSE = "CC BY 4.0"
EXPECTED_ROWS = 5574
MEMBER_NAME = "SMSSpamCollection"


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


def parse_archive(archive: bytes) -> tuple[list[dict[str, str]], dict[str, Any]]:
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            names = bundle.namelist()
            candidates = [name for name in names if Path(name).name == MEMBER_NAME]
            if len(candidates) != 1:
                raise AcquisitionError(
                    f"expected exactly one {MEMBER_NAME!r} member, found {candidates}"
                )
            raw = bundle.read(candidates[0])
    except zipfile.BadZipFile as exc:
        raise AcquisitionError("UCI response is not a valid ZIP archive") from exc

    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AcquisitionError("official collection is not strict UTF-8") from exc

    records: list[dict[str, str]] = []
    for index, line in enumerate(decoded.splitlines()):
        if not line:
            raise AcquisitionError(f"empty line at source position {index}")
        if "\t" not in line:
            raise AcquisitionError(f"missing label separator at source position {index}")
        label, text = line.split("\t", 1)
        if label not in {"ham", "spam"} or not text:
            raise AcquisitionError(f"invalid record at source position {index}")
        records.append(
            {
                "id": f"uci_sms_{index:05d}",
                "text": text,
                "label": label,
            }
        )
    if len(records) != EXPECTED_ROWS:
        raise AcquisitionError(
            f"row-count mismatch: expected {EXPECTED_ROWS}, found {len(records)}"
        )

    normalized_labels: dict[str, set[str]] = {}
    normalized_counts: Counter[str] = Counter()
    for record in records:
        key = " ".join(record["text"].split()).casefold()
        normalized_labels.setdefault(key, set()).add(record["label"])
        normalized_counts[key] += 1
    conflicts = sorted(key for key, values in normalized_labels.items() if len(values) > 1)
    if conflicts:
        raise AcquisitionError(
            f"normalized duplicate texts have conflicting labels: {len(conflicts)} groups"
        )
    duplicate_groups = sum(1 for count in normalized_counts.values() if count > 1)
    return records, {
        "archive_sha256": sha256_bytes(archive),
        "member_sha256": sha256_bytes(raw),
        "row_count": len(records),
        "class_counts": dict(sorted(Counter(record["label"] for record in records).items())),
        "normalized_duplicate_groups": duplicate_groups,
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
    train = csv_bytes(records, ["id", "text", "label"])
    test = csv_bytes([], ["id", "text"])
    manifest = {
        "schema_version": 1,
        "source": {
            "name": "SMS Spam Collection",
            "page": SOURCE_PAGE,
            "download_url": SOURCE_URL,
            "doi": SOURCE_DOI,
            "license": LICENSE,
            "citation": (
                "Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection. "
                "UCI Machine Learning Repository."
            ),
        },
        **audit,
        "train_csv_sha256": sha256_bytes(train),
        "test_csv_sha256": sha256_bytes(test),
        "split_policy": "all official rows in OOF development set; header-only test file",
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
    parser.add_argument("--destination", type=Path, default=Path("data/sms_open_replication"))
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
