#!/usr/bin/env python3
"""Leakage-safe, resumable score-matrix runner.

The immutable evaluation universe is created from the original training rows before any
data-state operation. Row-changing operations receive training folds only. Every OOF array
uses canonical original-row order.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import os
import re
import resource
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline, make_union
from threadpoolctl import threadpool_limits

try:
    from .integration_contract import apply_loader_plugin, build_candidate_model
except ImportError:
    from integration_contract import apply_loader_plugin, build_candidate_model


TOKENIZER_VERSION = "nfkc-casefold-word-v1"
_TORCH_RUNTIME_THREADS: int | None = None
RESULT_FIELDS = [
    "row", "col", "seed", "cv_logloss", "cv_roc_auc", "wall_s", "cpu_s", "cpu_user_s",
    "cpu_system_s", "prep_wall_s", "prep_cpu_s", "model_wall_s", "model_cpu_s",
    "peak_rss_mb", "fold_hash", "spec_hash", "source_train_sha256",
]


def norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", text).strip()


def tokenize(value: Any) -> list[str]:
    return re.findall(r"\w+", norm_text(value).casefold(), flags=re.UNICODE)


def contiguous_ngrams(value: Any, n: int) -> set[tuple[str, ...]]:
    words = tokenize(value)
    return {tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_json_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_bytes(payload.encode("utf-8"))


def stable_seed(*parts: Any) -> int:
    return int(stable_json_hash(list(parts))[:8], 16)


def scientific_spec_hash(spec: dict[str, Any]) -> str:
    scientific = dict(spec)
    scientific.pop("external_data_confirmed_legal", None)
    return stable_json_hash(scientific)


def runner_implementation_hash() -> str:
    return sha256_file(Path(__file__).resolve())


@contextlib.contextmanager
def file_lock(path: Path, blocking: bool = True) -> Iterator[Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
    try:
        fcntl.flock(handle.fileno(), flags)
        yield handle
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
    )


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npy", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def load_spec(path: Path) -> tuple[dict[str, Any], str]:
    spec = yaml.safe_load(path.read_bytes())
    required = {"task", "data_dir", "n_folds", "seeds", "rows", "columns", "val_hash_file"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"spec missing keys: {sorted(missing)}")
    spec.setdefault("fold_seed", 42)
    spec.setdefault("data_seed", 20260710)
    spec.setdefault("text_column", "text")
    spec.setdefault("label_column", "author")
    spec.setdefault("id_column", "id")
    if spec.get("metric", "logloss") not in {"logloss", "binary_logloss_roc_auc"}:
        raise ValueError("metric must be logloss or binary_logloss_roc_auc")
    # The manual gate may change from false to true after approval; it is operational authority,
    # not a scientific treatment change, so it is excluded from the scientific spec hash.
    return spec, stable_json_hash(
        {
            "scientific_spec_sha256": scientific_spec_hash(spec),
            "runner_sha256": runner_implementation_hash(),
            "tokenizer_version": TOKENIZER_VERSION,
        }
    )


def load_sources(spec: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    data_dir = Path(spec["data_dir"])
    train_path, test_path = data_dir / "train.csv", data_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"expected {train_path} and {test_path}")
    train = pd.read_csv(train_path).rename(columns=str.lower)
    test = pd.read_csv(test_path).rename(columns=str.lower)
    text_col = spec["text_column"].lower()
    label_col = spec["label_column"].lower()
    id_col = spec["id_column"].lower()
    if text_col not in train or label_col not in train or text_col not in test:
        raise ValueError(
            f"source columns missing; need train[{text_col},{label_col}] and test[{text_col}]"
        )
    if train[text_col].isna().any() or train[label_col].isna().any():
        raise ValueError("training text/labels contain nulls")
    if test[text_col].isna().any():
        raise ValueError("test text contains nulls")
    if id_col in train:
        if train[id_col].isna().any():
            raise ValueError(f"source ID column {id_col!r} contains nulls")
        original_ids = train[id_col].astype(str)
    else:
        original_ids = pd.Series([f"row_{i}" for i in range(len(train))])
    if original_ids.duplicated().any():
        raise ValueError("canonical original IDs are not unique")
    canonical = pd.DataFrame(
        {
            "position": np.arange(len(train), dtype=int),
            "original_id": original_ids.values,
            "text": train[text_col].astype(str).values,
            "label": train[label_col].astype(str).values,
        }
    )
    canonical["text_sha256"] = canonical["text"].map(
        lambda value: sha256_bytes(value.encode("utf-8"))
    )
    test_out = pd.DataFrame({"text": test[text_col].astype(str).values})
    hashes = {
        "train": sha256_file(train_path),
        "test": sha256_file(test_path),
    }
    return canonical, test_out, hashes


def build_fold_manifest(
    canonical: pd.DataFrame,
    spec: dict[str, Any],
    source_train_sha256: str,
) -> tuple[pd.DataFrame, list[str], str]:
    classes = list(spec.get("class_order") or sorted(canonical["label"].unique()))
    if sorted(classes) != sorted(canonical["label"].unique()):
        raise ValueError("declared class_order does not match source labels")
    if spec.get("metric") == "binary_logloss_roc_auc" and len(classes) != 2:
        raise ValueError("binary_logloss_roc_auc requires exactly two classes")
    fold_ids = np.full(len(canonical), -1, dtype=int)
    grouping = str(spec.get("fold_grouping", "none"))
    groups: pd.Series | None = None
    if grouping == "normalized_text":
        groups = canonical["text"].map(
            lambda value: sha256_bytes(norm_text(value).casefold().encode("utf-8"))
        )
        label_counts = canonical.assign(_group=groups).groupby("_group")["label"].nunique()
        if (label_counts > 1).any():
            raise RuntimeError(
                "normalized duplicate text has conflicting labels; cannot create grouped folds"
            )
        splitter = StratifiedGroupKFold(
            n_splits=int(spec["n_folds"]),
            shuffle=True,
            random_state=int(spec["fold_seed"]),
        )
        splits = splitter.split(
            canonical["position"], canonical["label"], groups=groups
        )
    elif grouping == "original_id_prefix":
        delimiter = str(spec.get("fold_group_delimiter", ":"))
        if not delimiter:
            raise ValueError("fold_group_delimiter must be nonempty")
        original_ids = canonical["original_id"].astype(str)
        if any(delimiter not in value or not value.split(delimiter, 1)[0] for value in original_ids):
            raise RuntimeError(
                "every canonical ID must contain a nonempty group prefix before "
                f"{delimiter!r}"
            )
        groups = original_ids.map(lambda value: value.split(delimiter, 1)[0])
        group_count = int(groups.nunique())
        if group_count < int(spec["n_folds"]):
            raise RuntimeError(
                f"only {group_count} ID-prefix groups are available for {spec['n_folds']} folds"
            )
        if spec.get("require_one_group_per_fold", False) and group_count != int(
            spec["n_folds"]
        ):
            raise RuntimeError(
                "require_one_group_per_fold needs exactly n_folds unique ID-prefix groups"
            )
        splitter = StratifiedGroupKFold(
            n_splits=int(spec["n_folds"]),
            shuffle=True,
            random_state=int(spec["fold_seed"]),
        )
        splits = splitter.split(
            canonical["position"], canonical["label"], groups=groups
        )
    elif grouping == "none":
        splitter = StratifiedKFold(
            n_splits=int(spec["n_folds"]),
            shuffle=True,
            random_state=int(spec["fold_seed"]),
        )
        splits = splitter.split(canonical["position"], canonical["label"])
    else:
        raise ValueError(f"unsupported fold_grouping: {grouping!r}")
    for fold, (_, val_idx) in enumerate(splits):
        fold_ids[val_idx] = fold
    if (fold_ids < 0).any():
        raise RuntimeError("fold assignment incomplete")
    if grouping == "original_id_prefix" and spec.get(
        "require_one_group_per_fold", False
    ):
        assignment = pd.DataFrame({"group": groups, "fold_id": fold_ids})
        if (assignment.groupby("group")["fold_id"].nunique() != 1).any():
            raise RuntimeError("an ID-prefix group spans validation folds")
        groups_per_fold = assignment.groupby("fold_id")["group"].nunique()
        if set(groups_per_fold.index) != set(range(int(spec["n_folds"]))) or not (
            groups_per_fold == 1
        ).all():
            raise RuntimeError("leave-one-group-out fold assignment is incomplete")
    manifest = canonical[
        ["position", "original_id", "label", "text_sha256"]
    ].copy()
    manifest["fold_id"] = fold_ids
    csv_bytes = manifest.to_csv(index=False, lineterminator="\n").encode("utf-8")
    fold_hash = sha256_bytes(
        source_train_sha256.encode("ascii")
        + b"\n"
        + json.dumps(classes, separators=(",", ":")).encode("utf-8")
        + b"\n"
        + csv_bytes
    )
    hash_path = Path(spec["val_hash_file"])
    manifest_path = hash_path.with_name(hash_path.stem + "_manifest.csv")
    with file_lock(hash_path.with_suffix(hash_path.suffix + ".lock")):
        have_hash, have_manifest = hash_path.exists(), manifest_path.exists()
        if have_hash != have_manifest:
            raise RuntimeError("fold pin is incomplete; one of hash/manifest is missing")
        if have_hash:
            pinned = hash_path.read_text().strip()
            if pinned != fold_hash:
                raise RuntimeError(
                    f"VALIDATION HASH MISMATCH: pinned={pinned} computed={fold_hash}"
                )
            if manifest_path.read_bytes() != csv_bytes:
                raise RuntimeError("validation manifest bytes differ despite pinned hash")
        else:
            atomic_write_bytes(manifest_path, csv_bytes)
            atomic_write_text(hash_path, fold_hash + "\n")
    return manifest, classes, fold_hash


def audit_cross_fold_duplicates(
    canonical: pd.DataFrame, manifest: pd.DataFrame, spec: dict[str, Any]
) -> dict[str, Any]:
    audit = canonical[["position", "text"]].merge(
        manifest[["position", "fold_id"]], on="position", validate="one_to_one"
    )
    audit["normalized_hash"] = audit["text"].map(
        lambda value: sha256_bytes(norm_text(value).casefold().encode("utf-8"))
    )
    grouped = audit.groupby("normalized_hash")["fold_id"].nunique()
    cross = grouped[grouped > 1]
    report = {
        "normalized_duplicate_groups": int((audit["normalized_hash"].value_counts() > 1).sum()),
        "cross_fold_duplicate_groups": int(len(cross)),
        "cross_fold_hashes": list(cross.index[:100]),
    }
    path = Path(f"out/{spec['task']}_duplicate_audit.json")
    atomic_write_json(path, report)
    if report["cross_fold_duplicate_groups"] and not spec.get(
        "allow_cross_fold_duplicates", False
    ):
        raise RuntimeError(
            f"{report['cross_fold_duplicate_groups']} normalized duplicate groups span folds; "
            "record approval before setting allow_cross_fold_duplicates: true"
        )
    return report


def _base_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["original_id", "text", "label"]].copy()
    out["source"] = "original"
    out["parent_ids"] = out["original_id"]
    return out


def clean_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["text"] = out["text"].map(norm_text)
    conflicting = out.groupby("text", sort=False)["label"].nunique()
    if (conflicting > 1).any():
        raise RuntimeError(
            "normalized duplicate text has conflicting labels; refusing arbitrary deduplication"
        )
    return out.drop_duplicates(subset=["text"]).reset_index(drop=True)


def concat_training_rows(
    df: pd.DataFrame, pairs_frac: float, rng: np.random.Generator
) -> pd.DataFrame:
    parts = [df.copy()]
    for label, group in df.groupby("label", sort=True):
        idx = rng.permutation(len(group))
        pair_count = int(len(group) * float(pairs_frac) / 2)
        chosen = group.iloc[idx[: 2 * pair_count]].reset_index(drop=True)
        rows = []
        for i in range(0, len(chosen), 2):
            left, right = chosen.iloc[i], chosen.iloc[i + 1]
            parent_ids = f"{left.original_id}|{right.original_id}"
            text = f"{left.text} {right.text}"
            rows.append(
                {
                    "original_id": f"synthetic:{sha256_bytes(parent_ids.encode())[:20]}",
                    "text": text,
                    "label": label,
                    "source": "synthetic",
                    "parent_ids": parent_ids,
                }
            )
        if rows:
            parts.append(pd.DataFrame(rows))
    return pd.concat(parts, ignore_index=True)


def oversample_training_rows(
    df: pd.DataFrame,
    strength: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Move each class toward the largest class using training-only duplicates."""

    if not 0.0 <= strength <= 1.0:
        raise ValueError("oversample strength must be in [0, 1]")
    counts = df["label"].value_counts()
    target = int(counts.max())
    additions: list[pd.DataFrame] = []
    serial = 0
    for label in sorted(counts.index.astype(str)):
        group = df[df["label"].astype(str) == label]
        needed = int(round((target - len(group)) * strength))
        if needed <= 0:
            continue
        sampled = group.iloc[rng.choice(len(group), size=needed, replace=True)].copy()
        original_ids = sampled["original_id"].astype(str).tolist()
        sampled["source"] = "synthetic"
        sampled["parent_ids"] = original_ids
        generated_ids = []
        for parent in original_ids:
            identity = f"oversample|{label}|{parent}|{serial}"
            generated_ids.append(f"synthetic:{sha256_bytes(identity.encode())[:20]}")
            serial += 1
        sampled["original_id"] = generated_ids
        additions.append(sampled)
    if not additions:
        return df.reset_index(drop=True)
    return pd.concat([df, *additions], ignore_index=True)


def _external_op(col_cfg: dict[str, Any]) -> bool:
    return col_cfg.get("op") in {"gutenberg_external", "approved_external_csv"}


def require_external_approval(spec: dict[str, Any]) -> dict[str, Any]:
    if not spec.get("external_data_confirmed_legal", False):
        raise RuntimeError(
            "EXTERNAL RULES GATE CLOSED: Mohan must set the config flag after personal review"
        )
    approval_path = Path(
        spec.get(
            "external_approval_file",
            f"configs/external_approval_{spec['task']}.yaml",
        )
    )
    if not approval_path.exists():
        raise RuntimeError(f"external approval artifact missing: {approval_path}")
    approval = yaml.safe_load(approval_path.read_text()) or {}
    required = {"approved", "approver", "approved_at", "rules_url", "interpretation"}
    if not approval.get("approved") or required - set(approval):
        raise RuntimeError("external approval artifact is incomplete or not approved")
    return approval


def _strip_gutenberg(text: str) -> str:
    start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
    end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
    begin = start.end() if start else 0
    finish = end.start() if end and end.start() > begin else len(text)
    return text[begin:finish]


def _book_author_matches(query: str, authors: list[dict[str, Any]]) -> bool:
    names = " | ".join(str(item.get("name", "")) for item in authors).casefold()
    query_tokens = [token for token in tokenize(query) if len(token) > 2]
    return bool(query_tokens) and all(token in names for token in query_tokens)


def _reference_grams(
    canonical: pd.DataFrame, test: pd.DataFrame, ngram: int
) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for text in pd.concat([canonical["text"], test["text"]], ignore_index=True):
        grams.update(contiguous_ngrams(text, ngram))
    return grams


def _reference_texts(canonical: pd.DataFrame, test: pd.DataFrame) -> set[str]:
    return {
        norm_text(text).casefold()
        for text in pd.concat([canonical["text"], test["text"]], ignore_index=True)
        if norm_text(text)
    }


def _validate_external_rows(
    rows: list[dict[str, Any]],
    reference_grams: set[tuple[str, ...]],
    reference_texts: set[str],
    ngram: int,
) -> None:
    seen_texts: set[str] = set()
    for row in rows:
        required = {
            "external_id",
            "original_id",
            "text",
            "label",
            "source",
            "parent_ids",
            "book_id",
            "book_title",
            "download_url",
            "text_sha256",
        }
        if not isinstance(row, dict) or required - set(row):
            raise RuntimeError("external cache contains a malformed row")
        normalized = norm_text(row["text"]).casefold()
        if not normalized or normalized in reference_texts:
            raise RuntimeError(
                f"external exact-text contamination survived validation: {row['external_id']}"
            )
        if normalized in seen_texts:
            raise RuntimeError(f"external cache contains duplicate text: {row['external_id']}")
        seen_texts.add(normalized)
        if sha256_bytes(str(row["text"]).encode("utf-8")) != row["text_sha256"]:
            raise RuntimeError(f"external row hash mismatch: {row['external_id']}")
        grams = contiguous_ngrams(row["text"], ngram)
        if grams and not grams.isdisjoint(reference_grams):
            raise RuntimeError(
                f"external contamination survived cache validation: {row['external_id']}"
            )


def _load_gutenberg_external_pool(
    spec: dict[str, Any],
    canonical: pd.DataFrame,
    test: pd.DataFrame,
    source_hashes: dict[str, str],
) -> pd.DataFrame:
    require_external_approval(spec)  # must precede requests import or network access
    import requests

    cfg = spec["external"]
    ngram = int(cfg["dedup_ngram"])
    reference_grams = _reference_grams(canonical, test, ngram)
    reference_texts = _reference_texts(canonical, test)
    short_reference_texts = {
        text for text in reference_texts if len(tokenize(text)) < ngram
    }
    cache_dir = Path(f"out/{spec['task']}_cache")
    cache_path = cache_dir / "gutenberg_pool.json"
    meta_path = cache_dir / "gutenberg_pool.meta.json"
    config_hash = stable_json_hash(cfg)
    expected_meta = {
        "train_sha256": source_hashes["train"],
        "test_sha256": source_hashes["test"],
        "external_config_hash": config_hash,
        "tokenizer_version": TOKENIZER_VERSION,
    }
    with file_lock(cache_dir / "gutenberg_pool.lock"):
        if cache_path.exists() or meta_path.exists():
            if not (cache_path.exists() and meta_path.exists()):
                raise RuntimeError("external cache is incomplete")
            meta = json.loads(meta_path.read_text())
            for key, value in expected_meta.items():
                if meta.get(key) != value:
                    raise RuntimeError(f"external cache invalid for {key}")
            rows = json.loads(cache_path.read_text())
            if meta.get("pool_sha256") != stable_json_hash(rows):
                raise RuntimeError("external cache content hash mismatch")
            if meta.get("row_count") != len(rows):
                raise RuntimeError("external cache row count mismatch")
            _validate_external_rows(rows, reference_grams, reference_texts, ngram)
            if not rows:
                raise RuntimeError("external cache contains no usable sentences")
            return pd.DataFrame(rows)

        rows: list[dict[str, Any]] = []
        audit: dict[str, Any] = {"authors": {}, "retrieved_at": time.time()}
        for label, query in cfg["authors"].items():
            response = requests.get(
                "https://gutendex.com/books",
                params={"search": query},
                timeout=30,
            )
            response.raise_for_status()
            accepted_books = 0
            author_audit = {"query": query, "accepted": [], "rejected": []}
            for book in response.json().get("results", []):
                if accepted_books >= int(cfg["max_books_per_author"]):
                    break
                reason = None
                if not _book_author_matches(query, book.get("authors", [])):
                    reason = "ambiguous_authorship"
                elif book.get("languages") != ["en"]:
                    reason = "non_english"
                elif book.get("copyright") is True:
                    reason = "copyright_flag"
                formats = book.get("formats", {})
                url = next(
                    (
                        url
                        for mime, url in formats.items()
                        if mime.startswith("text/plain") and url
                    ),
                    None,
                )
                if not url:
                    reason = reason or "no_plain_text"
                if reason:
                    author_audit["rejected"].append({"book_id": book.get("id"), "reason": reason})
                    continue
                text_response = requests.get(url, timeout=90)
                text_response.raise_for_status()
                raw = text_response.content
                body = _strip_gutenberg(raw.decode("utf-8", errors="replace"))
                normalized_body = norm_text(body).casefold()
                book_grams = contiguous_ngrams(body, ngram)
                exact_source_overlap = any(
                    reference in normalized_body for reference in short_reference_texts
                )
                if exact_source_overlap or (
                    book_grams and not book_grams.isdisjoint(reference_grams)
                ):
                    author_audit["rejected"].append(
                        {"book_id": book.get("id"), "reason": "source_book_overlap"}
                    )
                    continue
                sentence_count = 0
                for sentence in re.split(r"(?<=[.!?])\s+", body):
                    sentence = norm_text(sentence)
                    if not (
                        int(cfg["sent_min_chars"])
                        <= len(sentence)
                        <= int(cfg["sent_max_chars"])
                    ):
                        continue
                    normalized_sentence = sentence.casefold()
                    grams = contiguous_ngrams(sentence, ngram)
                    if normalized_sentence in reference_texts or (
                        grams and not grams.isdisjoint(reference_grams)
                    ):
                        continue
                    external_id = (
                        f"gutenberg:{book['id']}:{sha256_bytes(sentence.encode())[:20]}"
                    )
                    rows.append(
                        {
                            "external_id": external_id,
                            "original_id": external_id,
                            "text": sentence,
                            "label": str(label),
                            "source": "external",
                            "parent_ids": external_id,
                            "book_id": int(book["id"]),
                            "book_title": book.get("title", ""),
                            "download_url": url,
                            "text_sha256": sha256_bytes(sentence.encode("utf-8")),
                        }
                    )
                    sentence_count += 1
                accepted_books += 1
                author_audit["accepted"].append(
                    {
                        "book_id": int(book["id"]),
                        "title": book.get("title", ""),
                        "url": url,
                        "raw_sha256": sha256_bytes(raw),
                        "authors": book.get("authors", []),
                        "languages": book.get("languages", []),
                        "copyright": book.get("copyright"),
                        "retrieved_at": time.time(),
                        "sentence_count": sentence_count,
                    }
                )
            audit["authors"][label] = author_audit
        # The same normalized sentence can occur in multiple accepted books. Keep the first
        # provenance-bearing occurrence deterministically and reject all later duplicates.
        unique_rows: list[dict[str, Any]] = []
        seen_normalized: set[str] = set()
        for row in rows:
            normalized = norm_text(row["text"]).casefold()
            if normalized in seen_normalized:
                continue
            seen_normalized.add(normalized)
            unique_rows.append(row)
        rows = unique_rows
        _validate_external_rows(rows, reference_grams, reference_texts, ngram)
        if not rows:
            raise RuntimeError("no external sentences survived authorship/copyright/overlap gates")
        meta = {
            **expected_meta,
            **audit,
            "row_count": len(rows),
            "pool_sha256": stable_json_hash(rows),
        }
        atomic_write_json(cache_path, rows)
        atomic_write_json(meta_path, meta)
        return pd.DataFrame(rows)


def _validate_approved_external_pool(
    rows: list[dict[str, Any]],
    *,
    reference_grams: set[tuple[str, ...]],
    reference_texts: set[str],
    ngram: int,
    classes: set[str],
) -> None:
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    observed_classes: set[str] = set()
    required = {
        "external_id",
        "original_id",
        "text",
        "label",
        "source",
        "parent_ids",
        "source_dataset_id",
        "source_row_id",
        "text_sha256",
    }
    for row in rows:
        if not isinstance(row, dict) or required - set(row):
            raise RuntimeError("approved external cache contains a malformed row")
        external_id = str(row["external_id"])
        normalized = norm_text(row["text"]).casefold()
        label = str(row["label"])
        if not external_id or external_id in seen_ids:
            raise RuntimeError("approved external cache contains duplicate row identity")
        if not normalized or normalized in seen_texts:
            raise RuntimeError("approved external cache contains duplicate/empty normalized text")
        if normalized in reference_texts:
            raise RuntimeError("approved external exact-text contamination survived validation")
        grams = contiguous_ngrams(row["text"], ngram)
        if grams and not grams.isdisjoint(reference_grams):
            raise RuntimeError("approved external n-gram contamination survived validation")
        if label not in classes:
            raise RuntimeError(f"approved external cache contains unknown label {label!r}")
        if row.get("source") != "external" or row.get("parent_ids") != external_id:
            raise RuntimeError("approved external cache has invalid ancestry metadata")
        if row.get("original_id") != external_id:
            raise RuntimeError("approved external cache identity fields disagree")
        if sha256_bytes(str(row["text"]).encode("utf-8")) != row["text_sha256"]:
            raise RuntimeError("approved external row hash mismatch")
        seen_ids.add(external_id)
        seen_texts.add(normalized)
        observed_classes.add(label)
    if not rows or observed_classes != classes:
        raise RuntimeError(
            "approved external pool is empty or lacks one or more target classes"
        )


def _load_approved_external_csv_pool(
    spec: dict[str, Any],
    canonical: pd.DataFrame,
    test: pd.DataFrame,
    source_hashes: dict[str, str],
) -> pd.DataFrame:
    """Load one red-node-selected, hash-pinned auxiliary CSV without network access."""

    approval = require_external_approval(spec)
    cfg = spec.get("external")
    if not isinstance(cfg, dict):
        raise RuntimeError("approved external CSV configuration is missing")
    required_cfg = {
        "source_id",
        "source_train_csv",
        "source_train_sha256",
        "source_manifest",
        "source_manifest_sha256",
        "selection_manifest",
        "selection_manifest_sha256",
        "expected_selection",
        "text_column",
        "label_column",
        "id_column",
        "label_map",
        "dedup_ngram",
    }
    if required_cfg - set(cfg):
        raise RuntimeError(
            f"approved external configuration missing {sorted(required_cfg - set(cfg))}"
        )
    selection_path = Path(str(cfg["selection_manifest"]))
    source_manifest_path = Path(str(cfg["source_manifest"]))
    source_path = Path(str(cfg["source_train_csv"]))
    for path, expected, role in (
        (selection_path, str(cfg["selection_manifest_sha256"]), "red selection"),
        (source_manifest_path, str(cfg["source_manifest_sha256"]), "source manifest"),
        (source_path, str(cfg["source_train_sha256"]), "source CSV"),
    ):
        if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
            raise RuntimeError(f"{role} has an invalid configured SHA-256")
        if not path.exists() or sha256_file(path) != expected:
            raise RuntimeError(f"{role} is absent or does not match its frozen SHA-256: {path}")

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_id = selection.get("selected_candidate_id")
    if selected_id is None and isinstance(selection.get("selection"), dict):
        selected_id = selection["selection"].get("candidate_id")
    if (
        selection.get("state") != "complete"
        or selection.get("decision") not in {None, "select"}
        or selected_id != cfg["expected_selection"]
    ):
        raise RuntimeError("red selection manifest does not admit the expected source")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("train_csv_sha256") != cfg["source_train_sha256"]:
        raise RuntimeError("source manifest does not bind the configured auxiliary CSV")

    ngram = int(cfg["dedup_ngram"])
    if ngram < 2:
        raise ValueError("approved external dedup_ngram must be at least 2")
    reference_grams = _reference_grams(canonical, test, ngram)
    reference_texts = _reference_texts(canonical, test)
    classes = set(canonical["label"].astype(str).unique())
    label_map = cfg["label_map"]
    if not isinstance(label_map, dict) or set(map(str, label_map.values())) != classes:
        raise RuntimeError("external label map must cover exactly the target class set")

    cache_dir = Path(f"out/{spec['task']}_cache")
    cache_path = cache_dir / "approved_external_pool.json"
    meta_path = cache_dir / "approved_external_pool.meta.json"
    expected_meta = {
        "schema_version": 1,
        "target_train_sha256": source_hashes["train"],
        "target_test_sha256": source_hashes["test"],
        "source_train_sha256": str(cfg["source_train_sha256"]),
        "source_manifest_sha256": str(cfg["source_manifest_sha256"]),
        "selection_manifest_sha256": str(cfg["selection_manifest_sha256"]),
        "approval_sha256": sha256_file(
            Path(
                spec.get(
                    "external_approval_file",
                    f"configs/external_approval_{spec['task']}.yaml",
                )
            )
        ),
        "approval_interpretation_sha256": stable_json_hash(approval),
        "external_config_sha256": stable_json_hash(cfg),
        "tokenizer_version": TOKENIZER_VERSION,
    }
    with file_lock(cache_dir / "approved_external_pool.lock"):
        if cache_path.exists() or meta_path.exists():
            if not (cache_path.exists() and meta_path.exists()):
                raise RuntimeError("approved external cache is incomplete")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key, value in expected_meta.items():
                if meta.get(key) != value:
                    raise RuntimeError(f"approved external cache invalid for {key}")
            rows = json.loads(cache_path.read_text(encoding="utf-8"))
            if meta.get("pool_sha256") != stable_json_hash(rows):
                raise RuntimeError("approved external cache content hash mismatch")
            if meta.get("accepted_rows") != len(rows):
                raise RuntimeError("approved external cache row count mismatch")
            _validate_approved_external_pool(
                rows,
                reference_grams=reference_grams,
                reference_texts=reference_texts,
                ngram=ngram,
                classes=classes,
            )
            return pd.DataFrame(rows)

        source = pd.read_csv(source_path).rename(columns=str.lower)
        text_col = str(cfg["text_column"]).lower()
        label_col = str(cfg["label_column"]).lower()
        id_col = str(cfg["id_column"]).lower()
        if {text_col, label_col, id_col} - set(source.columns):
            raise RuntimeError("approved auxiliary CSV lacks its declared ID/text/label schema")
        if source[[text_col, label_col, id_col]].isna().any().any():
            raise RuntimeError("approved auxiliary CSV contains null ID/text/label values")
        if source[id_col].astype(str).duplicated().any():
            raise RuntimeError("approved auxiliary CSV contains duplicate source IDs")

        rows: list[dict[str, Any]] = []
        normalized_labels: dict[str, str] = {}
        rejected = Counter()
        for record in source[[id_col, text_col, label_col]].itertuples(index=False, name=None):
            source_row_id, raw_text, raw_label = map(str, record)
            if raw_label not in label_map:
                raise RuntimeError(f"auxiliary label {raw_label!r} is absent from label_map")
            label = str(label_map[raw_label])
            text = norm_text(raw_text)
            normalized = text.casefold()
            if not text:
                rejected["empty"] += 1
                continue
            previous_label = normalized_labels.get(normalized)
            if previous_label is not None:
                if previous_label != label:
                    raise RuntimeError("auxiliary normalized duplicate has conflicting labels")
                rejected["source_normalized_duplicate"] += 1
                continue
            normalized_labels[normalized] = label
            if normalized in reference_texts:
                rejected["target_exact_overlap"] += 1
                continue
            grams = contiguous_ngrams(text, ngram)
            if grams and not grams.isdisjoint(reference_grams):
                rejected["target_ngram_overlap"] += 1
                continue
            external_id = f"external:{cfg['source_id']}:{source_row_id}"
            rows.append(
                {
                    "external_id": external_id,
                    "original_id": external_id,
                    "text": text,
                    "label": label,
                    "source": "external",
                    "parent_ids": external_id,
                    "source_dataset_id": str(cfg["source_id"]),
                    "source_row_id": source_row_id,
                    "text_sha256": sha256_bytes(text.encode("utf-8")),
                }
            )
        _validate_approved_external_pool(
            rows,
            reference_grams=reference_grams,
            reference_texts=reference_texts,
            ngram=ngram,
            classes=classes,
        )
        meta = {
            **expected_meta,
            "source_rows": int(len(source)),
            "accepted_rows": len(rows),
            "accepted_class_counts": dict(
                sorted(Counter(str(row["label"]) for row in rows).items())
            ),
            "rejected_counts": dict(sorted(rejected.items())),
            "pool_sha256": stable_json_hash(rows),
        }
        atomic_write_json(cache_path, rows)
        atomic_write_json(meta_path, meta)
        return pd.DataFrame(rows)


def load_external_pool(
    spec: dict[str, Any],
    canonical: pd.DataFrame,
    test: pd.DataFrame,
    source_hashes: dict[str, str],
) -> pd.DataFrame:
    operations = {
        str(config.get("op"))
        for config in spec["columns"].values()
        if _external_op(config)
    }
    if operations == {"gutenberg_external"}:
        return _load_gutenberg_external_pool(spec, canonical, test, source_hashes)
    if operations == {"approved_external_csv"}:
        return _load_approved_external_csv_pool(spec, canonical, test, source_hashes)
    raise RuntimeError(
        "one grid may use exactly one supported external-pool implementation; "
        f"found {sorted(operations)}"
    )


def build_training_state(
    train_fold: pd.DataFrame,
    col_name: str,
    col_cfg: dict[str, Any],
    spec: dict[str, Any],
    fold: int,
    external_pool: pd.DataFrame | None,
) -> tuple[pd.DataFrame, str]:
    data_seed = stable_seed(
        spec["data_seed"],
        spec.get("data_seed_namespace", spec["task"]),
        col_name,
        fold,
    )
    rng = np.random.default_rng(data_seed)
    df = _base_training_rows(train_fold)
    op = col_cfg["op"]
    if op == "none":
        pass
    elif op == "clean_dedup":
        df = clean_training_rows(df)
    elif op == "length_filter":
        length = df["text"].str.len()
        df = df[
            (length >= int(col_cfg["min_chars"]))
            & (length <= int(col_cfg["max_chars"]))
        ].reset_index(drop=True)
    elif op == "within_author_concat":
        df = concat_training_rows(df, float(col_cfg["pairs_frac"]), rng)
    elif op == "oversample_minority":
        df = oversample_training_rows(df, float(col_cfg.get("strength", 1.0)), rng)
    elif op == "row_reorder_placebo":
        df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    elif op == "datamaster_loader_plugin":
        df = apply_loader_plugin(
            df,
            Path(col_cfg["path"]),
            str(col_cfg["sha256"]),
            data_seed=data_seed,
            max_output_multiplier=float(col_cfg.get("max_output_multiplier", 3.0)),
        )
    elif op in {"gutenberg_external", "approved_external_csv"}:
        if external_pool is None:
            raise RuntimeError("external pool required for external column")
        additions = []
        for label, group in df.groupby("label", sort=True):
            pool = external_pool[external_pool["label"] == str(label)]
            take = min(int(len(group) * float(col_cfg["ratio"])), len(pool))
            if take:
                chosen = pool.iloc[rng.choice(len(pool), size=take, replace=False)]
                additions.append(
                    chosen[
                        ["original_id", "text", "label", "source", "parent_ids"]
                    ].copy()
                )
        if additions:
            df = pd.concat([df, *additions], ignore_index=True)
        if col_cfg.get("then") == "clean_dedup":
            df = clean_training_rows(df)
    else:
        raise ValueError(f"unsupported column op: {op}")
    if df.empty:
        raise RuntimeError(f"{col_name} produced an empty training fold")
    records = [
        {
            "id": str(row.original_id),
            "text_sha256": sha256_bytes(str(row.text).encode("utf-8")),
            "label": str(row.label),
            "source": str(row.source),
            "parents": str(row.parent_ids),
        }
        for row in df.itertuples(index=False)
    ]
    state_hash = stable_json_hash(records)
    state_path = Path(
        f"out/{spec['task']}_data_states/{col_name}__fold{fold}.json"
    )
    manifest_path = state_path.with_suffix(".jsonl.gz")
    manifest_bytes = "".join(
        json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        for record in records
    ).encode("utf-8")
    payload = {
        "task": spec["task"],
        "column": col_name,
        "fold": fold,
        "data_seed": data_seed,
        "column_config_hash": stable_json_hash(col_cfg),
        "state_hash": state_hash,
        "row_count": len(df),
        "source_counts": df["source"].value_counts().sort_index().to_dict(),
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "manifest_file": str(manifest_path),
    }
    with file_lock(state_path.with_suffix(".lock")):
        if state_path.exists() or manifest_path.exists():
            if not (state_path.exists() and manifest_path.exists()):
                raise RuntimeError(f"incomplete data-state artifacts for {col_name} fold {fold}")
            previous = json.loads(state_path.read_text())
            if previous != payload:
                raise RuntimeError(
                    f"data-state mismatch for {col_name} fold {fold}: "
                    f"{previous.get('state_hash')} != {state_hash}"
                )
            if gzip.decompress(manifest_path.read_bytes()) != manifest_bytes:
                raise RuntimeError(f"data-state manifest mismatch for {col_name} fold {fold}")
        else:
            atomic_write_bytes(manifest_path, gzip.compress(manifest_bytes, mtime=0))
            atomic_write_json(state_path, payload)
    return df, state_hash


def validate_training_ancestry(
    state: pd.DataFrame,
    train_ids: set[str],
    validation_ids: set[str],
) -> None:
    """Prove that no validation original can reach a fold's transformed training state."""

    if train_ids & validation_ids:
        raise RuntimeError("fold train and validation IDs overlap")
    for record in state.itertuples(index=False):
        source = str(record.source)
        record_id = str(record.original_id)
        parents = set(str(record.parent_ids).split("|"))
        if record_id in validation_ids or parents & validation_ids:
            raise RuntimeError(f"validation ancestry entered training state: {record_id}")
        if source == "original" and record_id not in train_ids:
            raise RuntimeError(f"unknown original entered training state: {record_id}")
        if source == "synthetic" and not parents <= train_ids:
            raise RuntimeError(f"synthetic row has non-training parent: {record_id}")
        if source not in {"original", "synthetic", "external"}:
            raise RuntimeError(f"unknown training source {source!r}")


def build_model(kind: str, params: dict[str, Any], seed: int, threads: int):
    if kind in {"aibuildai_plugin", "algorithm_plugin"}:
        return build_candidate_model(
            Path(params["path"]),
            str(params["sha256"]),
            seed=seed,
            threads=threads,
            factory=str(params.get("factory", "build_model")),
        )
    if kind == "logreg_hash":
        return make_pipeline(
            HashingVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 3),
                n_features=int(params["n_features"]),
                alternate_sign=False,
            ),
            LogisticRegression(
                C=float(params["C"]), max_iter=1000, random_state=seed
            ),
        )
    if kind == "logreg_tfidf":
        features = make_union(
            TfidfVectorizer(
                ngram_range=tuple(params["word_ngrams"]),
                max_features=int(params["max_feat_word"]),
                sublinear_tf=True,
            ),
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=tuple(params["char_ngrams"]),
                max_features=int(params["max_feat_char"]),
                sublinear_tf=True,
            ),
        )
        return make_pipeline(
            features,
            LogisticRegression(
                C=float(params["C"]), max_iter=2000, random_state=seed
            ),
        )
    if kind == "complement_nb":
        return make_pipeline(
            TfidfVectorizer(
                ngram_range=tuple(params["word_ngrams"]),
                max_features=int(params["max_feat_word"]),
            ),
            ComplementNB(alpha=float(params["alpha"])),
        )
    if kind == "lgbm_svd":
        from lightgbm import LGBMClassifier

        return make_pipeline(
            TfidfVectorizer(max_features=40000, sublinear_tf=True),
            TruncatedSVD(int(params["svd_dim"]), random_state=seed),
            LGBMClassifier(
                n_estimators=int(params["n_estimators"]),
                learning_rate=float(params["learning_rate"]),
                num_leaves=int(params["num_leaves"]),
                random_state=seed,
                deterministic=True,
                force_col_wise=True,
                feature_fraction_seed=seed,
                bagging_seed=seed,
                data_random_seed=seed,
                n_jobs=threads,
                verbose=-1,
            ),
        )
    if kind == "mlp_svd":
        return None
    raise ValueError(f"unsupported row kind: {kind}")


def fit_predict_mlp(
    train_text: list[str],
    y_train: np.ndarray,
    val_text: list[str],
    params: dict[str, Any],
    seed: int,
    n_classes: int,
    threads: int,
    device_policy: str,
) -> np.ndarray:
    import torch
    import torch.nn as nn

    global _TORCH_RUNTIME_THREADS
    if _TORCH_RUNTIME_THREADS is None:
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        _TORCH_RUNTIME_THREADS = threads
    elif _TORCH_RUNTIME_THREADS != threads:
        raise RuntimeError(
            "Torch thread count cannot change inside one worker process: "
            f"configured={_TORCH_RUNTIME_THREADS}, requested={threads}"
        )
    np.random.seed(seed)
    torch.manual_seed(seed)
    vectorizer = TfidfVectorizer(max_features=40000, sublinear_tf=True)
    x_train_sparse = vectorizer.fit_transform(train_text)
    x_val_sparse = vectorizer.transform(val_text)
    max_dim = min(x_train_sparse.shape[0] - 1, x_train_sparse.shape[1] - 1)
    if max_dim < 1:
        raise RuntimeError("MLP/SVD training fold has insufficient rows or features")
    dim = min(int(params["svd_dim"]), max_dim)
    svd = TruncatedSVD(dim, random_state=seed)
    x_train = svd.fit_transform(x_train_sparse).astype("float32")
    x_val = svd.transform(x_val_sparse).astype("float32")
    if device_policy not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported torch_device: {device_policy}")
    if device_policy == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("torch_device=cuda requested but CUDA is unavailable")
    device = device_policy
    net = nn.Sequential(
        nn.Linear(dim, int(params["hidden"])),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(int(params["hidden"]), n_classes),
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=float(params["lr"]))
    criterion = nn.CrossEntropyLoss()
    xt = torch.from_numpy(x_train).to(device)
    yt = torch.from_numpy(y_train.astype("int64")).to(device)
    net.train()
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    for _ in range(int(params["epochs"])):
        order = torch.randperm(len(yt), generator=generator, device=device)
        for start in range(0, len(yt), int(params["batch"])):
            batch = order[start : start + int(params["batch"])]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(xt[batch]), yt[batch])
            loss.backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(x_val).to(device))
        return torch.softmax(logits, dim=1).cpu().numpy()


def _rusage() -> tuple[float, float, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    divisor = 1024.0 if sys.platform.startswith("linux") else 1024.0**2
    peak_mb = float(usage.ru_maxrss) / divisor
    return float(usage.ru_utime), float(usage.ru_stime), peak_mb


def validate_oof(oof: np.ndarray, n_rows: int, n_classes: int) -> None:
    if oof.shape != (n_rows, n_classes):
        raise RuntimeError(f"OOF shape {oof.shape}, expected {(n_rows, n_classes)}")
    if not np.isfinite(oof).all():
        raise RuntimeError("OOF contains NaN/Inf")
    if (oof < -1e-7).any() or (oof > 1 + 1e-7).any():
        raise RuntimeError("OOF probabilities out of range")
    if not np.allclose(oof.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise RuntimeError("OOF probability rows do not sum to one")


def normalize_probabilities(prediction: np.ndarray, n_classes: int) -> np.ndarray:
    values = np.asarray(prediction, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != n_classes:
        raise RuntimeError(
            f"prediction shape {values.shape} is incompatible with {n_classes} classes"
        )
    if not np.isfinite(values).all() or (values < -1e-12).any():
        raise RuntimeError("model emitted invalid probability values")
    values = np.clip(values, 0.0, None)
    totals = values.sum(axis=1, keepdims=True)
    if (totals <= 0.0).any():
        raise RuntimeError("model emitted a zero-mass probability row")
    values /= totals
    # Remove float32-to-float64 row-sum drift that otherwise triggers strict
    # scikit-learn warnings after assignment into the canonical OOF array.
    residual = 1.0 - values.sum(axis=1)
    maximum = values.argmax(axis=1)
    values[np.arange(len(values)), maximum] += residual
    return values


def cell_paths(task: str, row: str, col: str, seed: int) -> dict[str, Path]:
    key = f"{row}__{col}__{seed}"
    return {
        "key": Path(key),
        "lock": Path(f"out/{task}_claims/{key}.lock"),
        "result": Path(f"out/{task}_cells/{key}.json"),
        "oof": Path(f"out/{task}_oof/{key}.npy"),
        "meta": Path(f"out/{task}_oof/{key}.meta.json"),
    }


def cell_complete(paths: dict[str, Path]) -> bool:
    return paths["result"].exists() and paths["oof"].exists() and paths["meta"].exists()


def validate_saved_cell(
    paths: dict[str, Path],
    n_rows: int,
    classes: list[str],
    ids_hash: str,
    fold_hash: str,
    spec_hash: str,
    y: np.ndarray | None = None,
) -> None:
    if not cell_complete(paths):
        raise RuntimeError(f"incomplete cell artifacts for {paths['key']}")
    meta = json.loads(paths["meta"].read_text())
    result = json.loads(paths["result"].read_text())
    oof = np.load(paths["oof"], allow_pickle=False)
    validate_oof(oof, n_rows, len(classes))
    checks = {
        "ids_hash": ids_hash,
        "fold_hash": fold_hash,
        "spec_hash": spec_hash,
    }
    for field, expected in checks.items():
        if meta.get(field) != expected or result.get(field) != expected:
            raise RuntimeError(
                f"saved cell {paths['key']} has incompatible {field}: "
                f"meta={meta.get(field)} result={result.get(field)} expected={expected}"
            )
    if meta.get("class_order") != classes:
        raise RuntimeError(f"saved cell {paths['key']} class order mismatch")
    identity = (meta.get("row"), meta.get("col"), meta.get("seed"))
    result_identity = (result.get("row"), result.get("col"), result.get("seed"))
    if identity != result_identity:
        raise RuntimeError(f"saved cell {paths['key']} identity mismatch")
    if meta.get("shape") != list(oof.shape) or meta.get("dtype") != str(oof.dtype):
        raise RuntimeError(f"saved cell {paths['key']} OOF metadata mismatch")
    if meta.get("oof_sha256") != sha256_file(paths["oof"]):
        raise RuntimeError(f"saved cell {paths['key']} OOF content hash mismatch")
    fold_state_hashes = meta.get("fold_state_hashes")
    if not isinstance(fold_state_hashes, list) or result.get(
        "data_state_hash"
    ) != stable_json_hash(fold_state_hashes):
        raise RuntimeError(f"saved cell {paths['key']} data-state hash mismatch")
    if meta.get("component_hashes", {}) != result.get("component_hashes", {}):
        raise RuntimeError(f"saved cell {paths['key']} component hash mismatch")
    measured = result.get("cv_logloss")
    if isinstance(measured, bool) or not isinstance(measured, (int, float)) or not np.isfinite(measured):
        raise RuntimeError(f"saved cell {paths['key']} has invalid score")
    if y is not None:
        recomputed = float(log_loss(y, oof, labels=list(range(len(classes)))))
        if not np.isclose(float(measured), recomputed, rtol=0.0, atol=1e-12):
            raise RuntimeError(
                f"saved cell {paths['key']} score/OOF mismatch: {measured} != {recomputed}"
            )
        if len(classes) == 2 and "cv_roc_auc" in result:
            recomputed_auc = float(roc_auc_score(y, oof[:, 1]))
            if not np.isclose(
                float(result["cv_roc_auc"]), recomputed_auc, rtol=0.0, atol=1e-12
            ):
                raise RuntimeError(
                    f"saved cell {paths['key']} ROC AUC/OOF mismatch: "
                    f"{result['cv_roc_auc']} != {recomputed_auc}"
                )


def cell_component_hashes(
    row_cfg: dict[str, Any], col_cfg: dict[str, Any]
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    row_kind = row_cfg.get("kind")
    if row_kind in {"aibuildai_plugin", "algorithm_plugin"}:
        role = (
            "aibuildai_algorithm"
            if row_kind == "aibuildai_plugin"
            else "controlled_bridge_algorithm"
        )
        hashes[role] = str(row_cfg["params"]["sha256"])
    if col_cfg.get("op") == "datamaster_loader_plugin":
        hashes["datamaster_loader"] = str(col_cfg["sha256"])
    if col_cfg.get("op") == "approved_external_csv":
        hashes["external_dataset_manifest"] = str(
            col_cfg["source_manifest_sha256"]
        )
    return hashes


def aggregate_results(spec: dict[str, Any], spec_hash: str) -> pd.DataFrame:
    task = str(spec["task"])
    cells_dir = Path(f"out/{task}_cells")
    allowed = {
        (str(row), str(col), int(seed))
        for row in spec["rows"]
        for col in spec["columns"]
        for seed in spec["seeds"]
    }
    output = Path(f"out/{task}_results.csv")
    with file_lock(output.with_suffix(".lock")):
        records = [
            record
            for path in sorted(cells_dir.glob("*.json"))
            for record in [json.loads(path.read_text())]
            if record.get("spec_hash") == spec_hash
            and (str(record.get("row")), str(record.get("col")), int(record.get("seed")))
            in allowed
        ]
        frame = pd.DataFrame(records)
        if not frame.empty:
            if frame.duplicated(["row", "col", "seed"]).any():
                raise RuntimeError("duplicate completed cell keys")
            frame = frame.sort_values(["row", "col", "seed"]).reset_index(drop=True)
            ordered = [field for field in RESULT_FIELDS if field in frame] + [
                field for field in frame.columns if field not in RESULT_FIELDS
            ]
            frame = frame[ordered]
        atomic_write_text(output, frame.to_csv(index=False, lineterminator="\n"))
    return frame


def run_cell(
    canonical: pd.DataFrame,
    manifest: pd.DataFrame,
    classes: list[str],
    fold_hash: str,
    source_hashes: dict[str, str],
    spec: dict[str, Any],
    spec_hash: str,
    row: str,
    col: str,
    seed: int,
    threads: int,
    external_pool: pd.DataFrame | None,
) -> dict[str, Any]:
    class_to_int = {label: idx for idx, label in enumerate(classes)}
    y_all = canonical["label"].map(class_to_int).to_numpy(dtype=int)
    oof = np.full((len(canonical), len(classes)), np.nan, dtype=np.float64)
    fold_state_hashes: list[str] = []
    prep_wall_s = prep_cpu_s = model_wall_s = model_cpu_s = 0.0
    wall_start = time.perf_counter()
    user_start, system_start, _ = _rusage()
    row_cfg = spec["rows"][row]
    col_cfg = spec["columns"][col]
    component_hashes = cell_component_hashes(row_cfg, col_cfg)

    for fold in range(int(spec["n_folds"])):
        val_pos = manifest.loc[manifest["fold_id"] == fold, "position"].to_numpy(dtype=int)
        train_pos = manifest.loc[manifest["fold_id"] != fold, "position"].to_numpy(dtype=int)
        train_fold = canonical.iloc[train_pos]
        val_fold = canonical.iloc[val_pos]

        prep_wall_start = time.perf_counter()
        prep_user_start, prep_system_start, _ = _rusage()
        state, state_hash = build_training_state(
            train_fold, col, col_cfg, spec, fold, external_pool
        )
        validate_training_ancestry(
            state,
            set(train_fold["original_id"].astype(str)),
            set(val_fold["original_id"].astype(str)),
        )
        prep_user_end, prep_system_end, _ = _rusage()
        prep_wall_s += time.perf_counter() - prep_wall_start
        prep_cpu_s += (prep_user_end - prep_user_start) + (
            prep_system_end - prep_system_start
        )
        fold_state_hashes.append(state_hash)
        y_train = state["label"].map(class_to_int)
        if y_train.isna().any() or set(y_train.unique()) != set(range(len(classes))):
            raise RuntimeError(f"{row}/{col}/fold{fold} lost one or more classes")

        fold_seed = stable_seed("model", seed, fold, row)
        model_wall_start = time.perf_counter()
        model_user_start, model_system_start, _ = _rusage()
        if row_cfg["kind"] == "mlp_svd":
            pred = fit_predict_mlp(
                state["text"].astype(str).tolist(),
                y_train.to_numpy(dtype=int),
                val_fold["text"].astype(str).tolist(),
                row_cfg["params"],
                fold_seed,
                len(classes),
                threads,
                str(spec.get("torch_device", "cpu")),
            )
        else:
            model = build_model(row_cfg["kind"], row_cfg["params"], fold_seed, threads)
            model.fit(state["text"].astype(str), y_train.to_numpy(dtype=int))
            pred = model.predict_proba(val_fold["text"].astype(str))
            model_classes = list(getattr(model, "classes_", range(len(classes))))
            if model_classes != list(range(len(classes))):
                remapped = np.zeros((len(pred), len(classes)), dtype=float)
                for idx, label_idx in enumerate(model_classes):
                    remapped[:, int(label_idx)] = pred[:, idx]
                pred = remapped
        pred = normalize_probabilities(pred, len(classes))
        model_user_end, model_system_end, _ = _rusage()
        model_wall_s += time.perf_counter() - model_wall_start
        model_cpu_s += (model_user_end - model_user_start) + (
            model_system_end - model_system_start
        )
        oof[val_pos] = pred

    validate_oof(oof, len(canonical), len(classes))
    score = float(log_loss(y_all, oof, labels=list(range(len(classes)))))
    roc_auc = float(roc_auc_score(y_all, oof[:, 1])) if len(classes) == 2 else None
    user_end, system_end, peak_mb = _rusage()
    wall_s = time.perf_counter() - wall_start
    cpu_user_s = user_end - user_start
    cpu_system_s = system_end - system_start
    cpu_s = cpu_user_s + cpu_system_s
    ids_hash = stable_json_hash(canonical["original_id"].astype(str).tolist())
    meta = {
        "row": row,
        "col": col,
        "seed": seed,
        "shape": list(oof.shape),
        "dtype": str(oof.dtype),
        "ids_hash": ids_hash,
        "class_order": classes,
        "fold_hash": fold_hash,
        "spec_hash": spec_hash,
        "source_train_sha256": source_hashes["train"],
        "fold_state_hashes": fold_state_hashes,
        "component_hashes": component_hashes,
    }
    result = {
        "row": row,
        "col": col,
        "seed": int(seed),
        "cv_logloss": score,
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "cpu_user_s": cpu_user_s,
        "cpu_system_s": cpu_system_s,
        "prep_wall_s": prep_wall_s,
        "prep_cpu_s": prep_cpu_s,
        "model_wall_s": model_wall_s,
        "model_cpu_s": model_cpu_s,
        "peak_rss_mb": peak_mb,
        "fold_hash": fold_hash,
        "spec_hash": spec_hash,
        "source_train_sha256": source_hashes["train"],
        "source_test_sha256": source_hashes["test"],
        "ids_hash": ids_hash,
        "data_state_hash": stable_json_hash(fold_state_hashes),
        "threads": threads,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
        "component_hashes": component_hashes,
    }
    if roc_auc is not None:
        result["cv_roc_auc"] = roc_auc
    paths = cell_paths(spec["task"], row, col, seed)
    atomic_save_npy(paths["oof"], oof)
    meta["oof_sha256"] = sha256_file(paths["oof"])
    atomic_write_json(paths["meta"], meta)
    atomic_write_json(paths["result"], result)
    return result


def select_cells(
    spec: dict[str, Any],
    shard: str,
    only_row: str | None,
    only_col: str | None,
    only_seed: int | None,
    column_scope: str,
) -> list[tuple[str, str, int]]:
    sid, total = map(int, shard.split("/"))
    if total <= 0 or sid < 0 or sid >= total:
        raise ValueError(f"invalid shard {shard}")
    all_cells = [
        (row, col, int(seed))
        for row in spec["rows"]
        for col in spec["columns"]
        for seed in spec["seeds"]
    ]
    filtered = []
    for index, cell in enumerate(all_cells):
        row, col, seed = cell
        is_external = _external_op(spec["columns"][col])
        if index % total != sid:
            continue
        if only_row is not None and row != only_row:
            continue
        if only_col is not None and col != only_col:
            continue
        if only_seed is not None and seed != only_seed:
            continue
        if column_scope == "primary" and is_external:
            continue
        if column_scope == "external" and not is_external:
            continue
        filtered.append(cell)
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("PILOT_THREADS", "8")))
    parser.add_argument("--only-row")
    parser.add_argument("--only-col")
    parser.add_argument("--only-seed", type=int)
    parser.add_argument(
        "--column-scope", choices=["all", "primary", "external"], default="primary"
    )
    parser.add_argument("--list-cells", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be positive")

    spec, spec_hash = load_spec(args.spec)
    canonical, test, source_hashes = load_sources(spec)
    manifest, classes, fold_hash = build_fold_manifest(
        canonical, spec, source_hashes["train"]
    )
    audit_cross_fold_duplicates(canonical, manifest, spec)
    ids_hash = stable_json_hash(canonical["original_id"].astype(str).tolist())
    y_all = canonical["label"].map({label: idx for idx, label in enumerate(classes)}).to_numpy()
    cells = select_cells(
        spec,
        args.shard,
        args.only_row,
        args.only_col,
        args.only_seed,
        args.column_scope,
    )
    if args.list_cells:
        for row, col, seed in cells:
            print(f"{row}\t{col}\t{seed}")
        return

    needs_external = any(_external_op(spec["columns"][col]) for _, col, _ in cells)
    external_pool = (
        load_external_pool(spec, canonical, test, source_hashes)
        if needs_external
        else None
    )
    print(f"shard {args.shard}: {len(cells)} selected cells", flush=True)
    for row, col, seed in cells:
        paths = cell_paths(spec["task"], row, col, seed)
        if cell_complete(paths):
            validate_saved_cell(
                paths, len(canonical), classes, ids_hash, fold_hash, spec_hash, y_all
            )
            print(f"[skip] {row} x {col} seed={seed}", flush=True)
            continue
        try:
            lock_context = file_lock(paths["lock"], blocking=False)
            with lock_context:
                if cell_complete(paths):
                    validate_saved_cell(
                        paths, len(canonical), classes, ids_hash, fold_hash, spec_hash, y_all
                    )
                    continue
                with threadpool_limits(limits=args.threads):
                    result = run_cell(
                        canonical,
                        manifest,
                        classes,
                        fold_hash,
                        source_hashes,
                        spec,
                        spec_hash,
                        row,
                        col,
                        seed,
                        args.threads,
                        external_pool,
                    )
                aggregate_results(spec, spec_hash)
                print(
                    f"[done] {row} x {col} seed={seed} "
                    f"logloss={result['cv_logloss']:.6f} "
                    + (
                        f"roc_auc={result['cv_roc_auc']:.6f} "
                        if "cv_roc_auc" in result
                        else ""
                    )
                    + f"cpu={result['cpu_s']:.1f}s wall={result['wall_s']:.1f}s",
                    flush=True,
                )
        except BlockingIOError:
            print(f"[claimed] {row} x {col} seed={seed}", flush=True)


if __name__ == "__main__":
    main()
