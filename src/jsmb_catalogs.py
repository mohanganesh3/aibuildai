#!/usr/bin/env python3
"""Bounded, read-only public catalog metadata discovery for JSMB-8.

There is deliberately no concrete HTTP implementation in this module. A caller
must inject a ``get`` callable. The client builds every URL, disables redirects,
never sends auth/cookies, and never downloads dataset content.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .jsmb_sources import (
    PUBLIC_CATALOG_ENDPOINTS,
    SourceAdmissionGate,
    SourceCandidate,
    SourceEvent,
    SourceEventLedger,
    TaskCard,
    canonical_json,
    stable_hash,
)


SCHEMA_VERSION = 1
CATALOG_ORDER = ("uci", "huggingface", "openml", "zenodo")
USER_AGENT = "JSMB-metadata-discovery/1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_RESPONSE_KEYS = {
    "ground_truth",
    "leaderboard_score",
    "metric_value",
    "private_labels",
    "private_score",
    "score",
    "submission_score",
    "test_labels",
    "y_private",
    "y_test",
}
_SECRET_VALUE_RES = (
    re.compile(r"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}"),
    re.compile(
        r"(?i)(api[_-]?key|access[_-]?token|secret|password)[=:][^\s&]{8,}"
    ),
)
_CATALOG_QUERY_KEYS = {
    "uci": frozenset({"page", "search", "size"}),
    "huggingface": frozenset({"full", "limit", "offset", "search"}),
    "openml": frozenset({"data_name", "limit", "offset"}),
    "zenodo": frozenset({"page", "q", "size"}),
}
_DEFAULT_ORIGIN = {
    "uci": "official_dataset",
    "huggingface": "community_dataset",
    "openml": "community_dataset",
    "zenodo": "research_repository",
}


class CatalogDiscoveryError(RuntimeError):
    pass


class CatalogSecurityError(CatalogDiscoveryError):
    pass


class CatalogResponseSecurityError(CatalogSecurityError):
    """One untrusted catalog response violated the live transport boundary.

    This is intentionally narrower than :class:`CatalogSecurityError`.
    Caller-controlled task-card, query, catalog-selection, and request-URL
    violations remain fatal to the entire discovery request.  A server that
    attempts to set a cookie is instead failed closed as one catalog so later
    allowlisted catalogs can still be queried without accepting or caching the
    offending response.
    """


class CatalogLimitError(CatalogDiscoveryError):
    pass


class CatalogPayloadError(CatalogDiscoveryError):
    pass


class CatalogCacheError(CatalogDiscoveryError):
    pass


@dataclasses.dataclass(frozen=True)
class DiscoveryLimits:
    max_pages_per_catalog: int = 2
    page_size: int = 10
    max_results_per_catalog: int = 20
    max_calls: int = 8
    max_response_bytes: int = 1_000_000
    max_total_bytes: int = 4_000_000
    request_timeout_seconds: float = 10.0
    max_elapsed_seconds: float = 30.0

    def validate(self) -> None:
        bounded = {
            "max_pages_per_catalog": (self.max_pages_per_catalog, 1, 10),
            "page_size": (self.page_size, 1, 100),
            "max_results_per_catalog": (self.max_results_per_catalog, 1, 500),
            "max_calls": (self.max_calls, 1, 40),
            "max_response_bytes": (self.max_response_bytes, 1, 16_000_000),
            "max_total_bytes": (self.max_total_bytes, 1, 64_000_000),
        }
        for name, (value, minimum, maximum) in bounded.items():
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise CatalogLimitError(f"{name} must be an integer in [{minimum}, {maximum}]")
        for name, value, maximum in (
            ("request_timeout_seconds", self.request_timeout_seconds, 60.0),
            ("max_elapsed_seconds", self.max_elapsed_seconds, 300.0),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 < float(value) <= maximum:
                raise CatalogLimitError(f"{name} must be finite in (0, {maximum}]")
        if self.page_size > self.max_results_per_catalog:
            raise CatalogLimitError("page_size cannot exceed max_results_per_catalog")
        if self.max_response_bytes > self.max_total_bytes:
            raise CatalogLimitError("per-response byte ceiling cannot exceed total byte ceiling")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class CatalogDiscoveryResult:
    task_card_id: str
    query: str
    catalogs: tuple[str, ...]
    candidates: tuple[SourceCandidate, ...]
    response_hashes: tuple[tuple[str, str, str], ...]
    failed_catalogs: tuple[str, ...]
    calls_made: int
    response_bytes: int
    cache_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_card_id": self.task_card_id,
            "query": self.query,
            "catalogs": list(self.catalogs),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "response_hashes": [list(item) for item in self.response_hashes],
            "failed_catalogs": list(self.failed_catalogs),
            "calls_made": self.calls_made,
            "response_bytes": self.response_bytes,
            "cache_sha256": self.cache_sha256,
        }

    @property
    def result_sha256(self) -> str:
        return stable_hash(self.to_dict())


def _validate_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip() or len(query) > 120 or any(ord(character) < 32 for character in query):
        raise CatalogSecurityError("catalog query must be nonempty bounded text without controls")
    normalized = " ".join(query.split())
    if any(pattern.search(normalized) for pattern in _SECRET_VALUE_RES):
        raise CatalogSecurityError("credential-shaped catalog query is forbidden")
    if re.search(
        r"(?i)\b(private[_ -]?labels?|test[_ -]?labels?|private[_ -]?score|"
        r"submission[_ -]?score|ground[_ -]?truth|y[_ -]?test)\b",
        normalized,
    ):
        raise CatalogSecurityError("outcome/private-label catalog query is forbidden")
    return normalized


def _reject_outcomes(value: Any, path: str = "response") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            if normalized in _FORBIDDEN_RESPONSE_KEYS or normalized.startswith(("private_label", "test_label")):
                raise CatalogSecurityError(f"catalog metadata contains forbidden outcome/private field: {path}.{key}")
            _reject_outcomes(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_outcomes(item, f"{path}[{index}]")
    elif value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise CatalogPayloadError(f"non-finite catalog value at {path}")
        if isinstance(value, str) and any(
            pattern.search(value) for pattern in _SECRET_VALUE_RES
        ):
            raise CatalogSecurityError(
                f"credential-shaped catalog metadata is forbidden at {path}"
            )
    else:
        raise CatalogPayloadError(f"unsupported catalog value at {path}")


def _catalog_base(catalog: str) -> str:
    try:
        return PUBLIC_CATALOG_ENDPOINTS[catalog]
    except KeyError as exc:
        raise CatalogSecurityError(f"catalog is not allowlisted: {catalog}") from exc


def _build_url(catalog: str, query: str, page: int, limits: DiscoveryLimits) -> str:
    base = _catalog_base(catalog)
    offset = (page - 1) * limits.page_size
    if catalog == "uci":
        params = {"search": query, "page": page, "size": limits.page_size}
    elif catalog == "huggingface":
        params = {"search": query, "limit": limits.page_size, "offset": offset, "full": "true"}
    elif catalog == "openml":
        params = {"data_name": query, "limit": limits.page_size, "offset": offset}
    elif catalog == "zenodo":
        params = {"q": query, "page": page, "size": limits.page_size}
    else:  # pragma: no cover - protected by _catalog_base
        raise CatalogSecurityError(f"unsupported catalog: {catalog}")
    return f"{base}?{urlencode(params)}"


def _validate_catalog_url(catalog: str, url: str) -> None:
    expected = urlparse(_catalog_base(catalog))
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != expected.hostname
        or parsed.port not in {None, 443}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path != expected.path
        or parsed.fragment
    ):
        raise CatalogSecurityError(f"catalog URL escaped frozen HTTPS host/route: {url}")
    keys = {key for key, _value in parse_qsl(parsed.query, keep_blank_values=True)}
    if keys != _CATALOG_QUERY_KEYS[catalog]:
        raise CatalogSecurityError(f"catalog URL query schema drifted: {url}")


def _header_map(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise CatalogPayloadError("HTTP response headers must be a mapping")
    return {str(key).casefold(): str(item) for key, item in value.items()}


def _response_bytes(response: Any) -> bytes:
    content = getattr(response, "content", None)
    if not isinstance(content, (bytes, bytearray)):
        raise CatalogPayloadError("HTTP response content must be bytes")
    return bytes(content)


def _cache_root(payload: Mapping[str, Any]) -> str:
    return stable_hash(payload)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary_name)


class _MetadataCache:
    def __init__(self, path: Path, request_sha256: str):
        self.path = path
        self.request_sha256 = request_sha256
        self.pages: dict[tuple[str, str], dict[str, Any]] = {}
        if path.is_symlink():
            raise CatalogCacheError("catalog cache path may not be a symlink")
        if path.exists():
            self._load()

    def _load(self) -> None:
        try:
            root = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CatalogCacheError("catalog cache is unreadable or invalid JSON") from exc
        if not isinstance(root, dict) or set(root) != {"schema_version", "request_sha256", "pages", "cache_root_sha256"}:
            raise CatalogCacheError("catalog cache root schema is invalid")
        unsigned = {key: value for key, value in root.items() if key != "cache_root_sha256"}
        if root["schema_version"] != SCHEMA_VERSION or root["request_sha256"] != self.request_sha256:
            raise CatalogCacheError("catalog cache belongs to a different frozen request")
        if root["cache_root_sha256"] != _cache_root(unsigned):
            raise CatalogCacheError("catalog cache root hash is invalid")
        if not isinstance(root["pages"], list):
            raise CatalogCacheError("catalog cache pages must be a list")
        for page in root["pages"]:
            required = {"catalog", "url", "final_url", "content_type", "content_base64", "response_sha256", "response_bytes"}
            if not isinstance(page, dict) or set(page) != required:
                raise CatalogCacheError("catalog cache page schema is invalid")
            catalog = page["catalog"]
            url = page["url"]
            if not isinstance(catalog, str) or not isinstance(url, str):
                raise CatalogCacheError("catalog cache page identity is invalid")
            _validate_catalog_url(catalog, url)
            if page["final_url"] != url or page["content_type"] != "application/json":
                raise CatalogCacheError("catalog cache page transport metadata is invalid")
            try:
                content = base64.b64decode(page["content_base64"], validate=True)
            except (TypeError, ValueError) as exc:
                raise CatalogCacheError("catalog cache page body is not valid base64") from exc
            if len(content) != page["response_bytes"] or hashlib.sha256(content).hexdigest() != page["response_sha256"]:
                raise CatalogCacheError("catalog cache page body hash/size is invalid")
            key = (catalog, url)
            if key in self.pages:
                raise CatalogCacheError("catalog cache contains a duplicate page")
            self.pages[key] = page

    def get(self, catalog: str, url: str) -> tuple[bytes, str] | None:
        page = self.pages.get((catalog, url))
        if page is None:
            return None
        content = base64.b64decode(page["content_base64"], validate=True)
        return content, page["response_sha256"]

    def put(self, catalog: str, url: str, content: bytes) -> None:
        digest = hashlib.sha256(content).hexdigest()
        self.pages[(catalog, url)] = {
            "catalog": catalog,
            "url": url,
            "final_url": url,
            "content_type": "application/json",
            "content_base64": base64.b64encode(content).decode("ascii"),
            "response_sha256": digest,
            "response_bytes": len(content),
        }
        pages = [self.pages[key] for key in sorted(self.pages)]
        unsigned = {"schema_version": SCHEMA_VERSION, "request_sha256": self.request_sha256, "pages": pages}
        root = {**unsigned, "cache_root_sha256": _cache_root(unsigned)}
        _atomic_write(self.path, canonical_json(root).encode("utf-8") + b"\n")

    @property
    def sha256(self) -> str:
        if not self.path.exists():
            return stable_hash({"request_sha256": self.request_sha256, "pages": []})
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


def _records_for(catalog: str, payload: Any) -> tuple[list[dict[str, Any]], int | None]:
    if catalog == "uci":
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise CatalogPayloadError("UCI response must contain a data list")
        records = payload["data"]
        total = payload.get("total")
    elif catalog == "huggingface":
        if isinstance(payload, list):
            records, total = payload, None
        elif isinstance(payload, dict) and isinstance(payload.get("datasets"), list):
            records, total = payload["datasets"], payload.get("total")
        else:
            raise CatalogPayloadError("Hugging Face response must be a list or datasets object")
    elif catalog == "openml":
        try:
            records = payload["data"]["dataset"]
        except (KeyError, TypeError) as exc:
            raise CatalogPayloadError("OpenML response must contain data.dataset") from exc
        if not isinstance(records, list):
            raise CatalogPayloadError("OpenML data.dataset must be a list")
        total = payload.get("data", {}).get("total")
    elif catalog == "zenodo":
        try:
            hits = payload["hits"]
            records = hits["hits"]
            total = hits.get("total")
        except (KeyError, TypeError) as exc:
            raise CatalogPayloadError("Zenodo response must contain hits.hits") from exc
        if isinstance(total, dict):
            total = total.get("value")
        if not isinstance(records, list):
            raise CatalogPayloadError("Zenodo hits.hits must be a list")
    else:  # pragma: no cover
        raise CatalogPayloadError("unknown catalog parser")
    if total is not None and (isinstance(total, bool) or not isinstance(total, int) or total < 0):
        raise CatalogPayloadError(f"{catalog} total result count is invalid")
    if any(not isinstance(record, dict) for record in records):
        raise CatalogPayloadError(f"{catalog} records must be objects")
    return list(records), total


def _nested(record: Mapping[str, Any], *paths: tuple[str, ...]) -> Any:
    for path in paths:
        value: Any = record
        try:
            for key in path:
                value = value[key]
        except (KeyError, TypeError):
            continue
        if value is not None:
            return value
    return None


def _string_list(value: Any, label: str, *, required: bool = False) -> tuple[str, ...]:
    if value is None and not required:
        return ()
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise CatalogPayloadError(f"catalog record {label} must be a string list")
    result = tuple(sorted(set(item.strip() for item in value)))
    if required and not result:
        raise CatalogPayloadError(f"catalog record {label} must not be empty")
    return result


def _tag_values(record: Mapping[str, Any], prefix: str) -> tuple[str, ...]:
    tags = record.get("tags") or []
    if not isinstance(tags, list):
        raise CatalogPayloadError("catalog tags must be a list")
    return tuple(sorted({str(tag).split(":", 1)[1] for tag in tags if isinstance(tag, str) and tag.startswith(prefix + ":")}))


def _files(record: Mapping[str, Any]) -> tuple[tuple[str, ...], int, str | None]:
    raw_files = record.get("files")
    if raw_files is None:
        raw_files = record.get("file_names")
    names: list[str] = []
    sizes: list[int] = []
    checksums: list[str] = []
    if raw_files is not None:
        if not isinstance(raw_files, list):
            raise CatalogPayloadError("catalog files must be a list")
        for item in raw_files:
            if isinstance(item, str):
                names.append(item)
                continue
            if not isinstance(item, dict):
                raise CatalogPayloadError("catalog file entry must be a string or object")
            name = item.get("name") or item.get("key") or item.get("filename")
            if not isinstance(name, str) or not name:
                raise CatalogPayloadError("catalog file entry lacks a name")
            names.append(name)
            size = item.get("size") or item.get("size_bytes")
            if size is not None:
                if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                    raise CatalogPayloadError("catalog file size is invalid")
                sizes.append(size)
            checksum = item.get("sha256") or item.get("checksum")
            if isinstance(checksum, str):
                checksums.append(checksum.removeprefix("sha256:"))
    explicit_size = record.get("size_bytes")
    if explicit_size is None:
        explicit_size = record.get("bytes")
    if explicit_size is not None:
        if isinstance(explicit_size, bool) or not isinstance(explicit_size, int) or explicit_size <= 0:
            raise CatalogPayloadError("catalog record size_bytes must be positive")
        size_bytes = explicit_size
    elif sizes and sum(sizes) > 0:
        size_bytes = sum(sizes)
    else:
        raise CatalogPayloadError("catalog record lacks a positive metadata-only size")
    content_sha = record.get("content_sha256") or record.get("sha256")
    if content_sha is None and len(names) == 1 and len(checksums) == 1:
        content_sha = checksums[0]
    if content_sha is not None and (not isinstance(content_sha, str) or not _SHA256_RE.fullmatch(content_sha)):
        raise CatalogPayloadError("catalog content SHA-256 is invalid")
    return tuple(sorted(set(names))), size_bytes, content_sha


def _landing_uri(catalog: str, record_id: str, record: Mapping[str, Any]) -> str:
    supplied = record.get("url")
    if supplied is None:
        if catalog == "uci":
            supplied = f"https://archive.ics.uci.edu/dataset/{record_id}"
        elif catalog == "huggingface":
            supplied = f"https://huggingface.co/datasets/{record_id}"
        elif catalog == "openml":
            supplied = f"https://www.openml.org/d/{record_id}"
        else:
            supplied = f"https://zenodo.org/records/{record_id}"
    if not isinstance(supplied, str):
        raise CatalogPayloadError("catalog record URL must be text")
    parsed = urlparse(supplied)
    expected_host = urlparse(_catalog_base(catalog)).hostname
    if (
        parsed.scheme != "https"
        or parsed.hostname != expected_host
        or parsed.port not in {None, 443}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise CatalogSecurityError("catalog record landing URL escaped the allowlisted host")
    return urlunparse(("https", parsed.netloc, parsed.path.rstrip("/") or "/", "", "", ""))


def _normalize_record(
    catalog: str,
    record: Mapping[str, Any],
    *,
    page_url: str,
    response_sha256: str,
    task_card: TaskCard,
) -> tuple[str, SourceCandidate]:
    if catalog == "zenodo":
        record_id = _nested(record, ("id",))
        name = _nested(record, ("metadata", "title"), ("title",))
        license_id = _nested(record, ("metadata", "license", "id"), ("license",))
    elif catalog == "openml":
        record_id = _nested(record, ("did",), ("id",))
        name = _nested(record, ("name",))
        license_id = _nested(record, ("licence",), ("license",))
    elif catalog == "uci":
        record_id = _nested(record, ("id",), ("ID",))
        name = _nested(record, ("name",), ("Name",))
        license_id = _nested(record, ("license",))
    else:
        record_id = _nested(record, ("id",))
        name = _nested(record, ("name",), ("id",))
        license_id = _nested(record, ("cardData", "license"), ("license",))
        if license_id is None:
            tagged = _tag_values(record, "license")
            license_id = tagged[0] if len(tagged) == 1 else None
    if isinstance(record_id, bool) or not isinstance(record_id, (str, int)):
        raise CatalogPayloadError("catalog record lacks a stable ID")
    record_id = str(record_id)
    if not isinstance(name, str) or not name.strip():
        raise CatalogPayloadError("catalog record lacks a name")
    modality = record.get("modality")
    if modality is None:
        tagged_modality = _tag_values(record, "modality")
        modality = tagged_modality[0] if len(tagged_modality) == 1 else None
    if not isinstance(modality, str):
        raise CatalogPayloadError("catalog record lacks explicit modality metadata")
    labels = _string_list(record.get("label_schema") or record.get("labels"), "label_schema", required=True)
    languages_value = record.get("languages")
    if languages_value is None:
        languages_value = list(_tag_values(record, "language"))
    languages = _string_list(languages_value, "languages")
    if license_id is not None:
        if not isinstance(license_id, str) or not license_id.strip():
            raise CatalogPayloadError("catalog licence metadata is invalid")
        license_id = license_id.strip().casefold().replace("_", "-")
    names, size_bytes, content_sha = _files(record)
    source_uri = _landing_uri(catalog, record_id, record)
    origin_kind = record.get("origin_kind", _DEFAULT_ORIGIN[catalog])
    flags = {}
    for name_key in ("is_competition_rehost", "contains_solution_files", "contains_test_label_files"):
        item = record.get(name_key, False)
        if not isinstance(item, bool):
            raise CatalogPayloadError(f"catalog record {name_key} must be boolean")
        flags[name_key] = item
    doi = record.get("doi") or _nested(record, ("metadata", "doi"))
    dedup_key = f"doi:{str(doi).strip().casefold()}" if isinstance(doi, str) and doi.strip() else f"uri:{source_uri.casefold()}"
    provenance_sha = stable_hash(
        {"catalog": catalog, "page_url": page_url, "response_sha256": response_sha256, "record": record}
    )
    manifest_sha = stable_hash({"catalog": catalog, "record_id": record_id, "record": record})
    candidate = SourceCandidate.create(
        catalog_id=catalog,
        catalog_record_id=f"{catalog}:{record_id}",
        catalog_endpoint=_catalog_base(catalog),
        source_uri=source_uri,
        source_name=name.strip(),
        origin_kind=origin_kind,
        modality=modality,
        label_schema=labels,
        languages=languages,
        license_id=license_id,
        estimated_bytes=size_bytes,
        file_names=names,
        is_competition_rehost=flags["is_competition_rehost"],
        contains_solution_files=flags["contains_solution_files"],
        contains_test_label_files=flags["contains_test_label_files"],
        exact_overlap_count=0,
        near_duplicate_count=0,
        near_duplicate_threshold=task_card.near_duplicate_threshold,
        content_sha256=content_sha,
        provenance_sha256=provenance_sha,
        license_text_sha256=None,
        manifest_sha256=manifest_sha,
        overlap_audit_sha256=None,
    )
    return dedup_key, candidate


class CatalogDiscoveryClient:
    """Strict metadata-only discovery using an injected HTTP GET callable."""

    def __init__(
        self,
        *,
        http_get: Callable[..., Any],
        cache_path: str | Path,
        limits: DiscoveryLimits | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not callable(http_get) or not callable(clock):
            raise TypeError("http_get and clock must be callable")
        self.http_get = http_get
        self.cache_path = Path(cache_path)
        self.limits = limits or DiscoveryLimits()
        self.limits.validate()
        self.clock = clock

    def _fetch(
        self,
        catalog: str,
        url: str,
        *,
        cache: _MetadataCache,
        start: float,
        counters: dict[str, int],
    ) -> tuple[Any, bytes, str]:
        _validate_catalog_url(catalog, url)
        cached = cache.get(catalog, url)
        if cached is not None:
            content, digest = cached
        else:
            elapsed = self.clock() - start
            if elapsed < 0 or elapsed >= self.limits.max_elapsed_seconds:
                raise CatalogLimitError("catalog discovery elapsed-time ceiling reached")
            if counters["calls"] >= self.limits.max_calls:
                raise CatalogLimitError("catalog discovery HTTP-call ceiling reached")
            remaining = self.limits.max_elapsed_seconds - elapsed
            timeout = min(float(self.limits.request_timeout_seconds), remaining)
            counters["calls"] += 1
            try:
                response = self.http_get(
                    url,
                    headers={"Accept": "application/json", "User-Agent": USER_AGENT},
                    timeout=timeout,
                    allow_redirects=False,
                )
            except Exception as exc:
                raise CatalogDiscoveryError(
                    f"catalog request failed: {type(exc).__name__}"
                ) from exc
            if self.clock() - start > self.limits.max_elapsed_seconds:
                raise CatalogLimitError("catalog discovery elapsed-time ceiling exceeded")
            status = getattr(response, "status_code", None)
            if isinstance(status, bool) or not isinstance(status, int):
                raise CatalogPayloadError("HTTP response lacks an integer status")
            headers = _header_map(getattr(response, "headers", {}))
            if 300 <= status < 400 or "location" in headers or getattr(response, "history", None):
                raise CatalogSecurityError("catalog redirects are forbidden")
            final_url = getattr(response, "url", None)
            if final_url != url:
                raise CatalogSecurityError("catalog final URL changed host/route or query")
            if "set-cookie" in headers:
                raise CatalogResponseSecurityError(
                    "catalog response attempted to set a cookie"
                )
            content_length = headers.get("content-length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError as exc:
                    raise CatalogPayloadError("catalog Content-Length is invalid") from exc
                if declared < 0 or declared > self.limits.max_response_bytes:
                    raise CatalogLimitError("catalog response exceeds per-response byte ceiling")
            content = _response_bytes(response)
            if len(content) > self.limits.max_response_bytes:
                raise CatalogLimitError("catalog response exceeds per-response byte ceiling")
            if counters["bytes"] + len(content) > self.limits.max_total_bytes:
                raise CatalogLimitError("catalog discovery total-byte ceiling reached")
            counters["bytes"] += len(content)
            if status != 200:
                raise CatalogDiscoveryError(f"catalog returned HTTP {status}")
            content_type = headers.get("content-type", "").split(";", 1)[0].strip().casefold()
            if content_type != "application/json":
                raise CatalogPayloadError("catalog response must be application/json")
            digest = hashlib.sha256(content).hexdigest()
            try:
                payload = json.loads(content.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CatalogPayloadError("catalog response is not valid UTF-8 JSON") from exc
            _reject_outcomes(payload)
            cache.put(catalog, url, content)
            return payload, content, digest
        if counters["bytes"] + len(content) > self.limits.max_total_bytes:
            raise CatalogLimitError("cached catalog metadata exceeds total-byte ceiling")
        counters["bytes"] += len(content)
        try:
            payload = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:  # cache loader checked bytes, not JSON
            raise CatalogCacheError("cached catalog response is not valid UTF-8 JSON") from exc
        _reject_outcomes(payload)
        return payload, content, digest

    def discover(
        self,
        *,
        task_card: TaskCard,
        ledger: SourceEventLedger,
        query: str,
        catalogs: Iterable[str] | None = None,
    ) -> CatalogDiscoveryResult:
        task_card.validate()
        if ledger.task_card.card_id != task_card.card_id:
            raise CatalogSecurityError("catalog client and source ledger use different task cards")
        normalized_query = _validate_query(query)
        requested = tuple(
            task_card.allowed_catalogs if catalogs is None else catalogs
        )
        requested_set = set(requested)
        selected = tuple(
            catalog for catalog in CATALOG_ORDER if catalog in requested_set
        )
        if (
            not requested_set
            or len(requested) != len(requested_set)
            or requested_set != set(selected)
            or requested_set - set(task_card.allowed_catalogs)
        ):
            raise CatalogSecurityError("requested catalogs must be an exact nonempty subset of the task-card allowlist")
        request = {
            "schema_version": SCHEMA_VERSION,
            "task_card_id": task_card.card_id,
            "query": normalized_query,
            "catalogs": list(selected),
            "limits": self.limits.to_dict(),
        }
        request_sha = stable_hash(request)
        cache = _MetadataCache(self.cache_path, request_sha)
        start = self.clock()
        counters = {"calls": 0, "bytes": 0}
        raw_candidates: list[tuple[str, str, SourceCandidate]] = []
        response_hashes: list[tuple[str, str, str]] = []
        failed: list[str] = []
        gate = SourceAdmissionGate(task_card)

        for catalog in selected:
            catalog_errors: list[dict[str, str]] = []
            result_count = 0
            for page in range(1, self.limits.max_pages_per_catalog + 1):
                url = _build_url(catalog, normalized_query, page, self.limits)
                try:
                    payload, _content, response_sha = self._fetch(
                        catalog,
                        url,
                        cache=cache,
                        start=start,
                        counters=counters,
                    )
                    records, total = _records_for(catalog, payload)
                except CatalogResponseSecurityError as exc:
                    # The response is rejected before its body is read, parsed,
                    # or cached.  Scope the failure to this untrusted catalog;
                    # request/task-card integrity errors still use the broader
                    # CatalogSecurityError path below and remain fatal.
                    catalog_errors.append(
                        {
                            "code": "catalog_fetch_failed",
                            "url": url,
                            "reason": str(exc),
                        }
                    )
                    break
                except CatalogSecurityError:
                    raise
                except CatalogLimitError as exc:
                    catalog_errors.append({"code": "catalog_fetch_failed", "url": url, "reason": str(exc)})
                    break
                except CatalogPayloadError as exc:
                    catalog_errors.append({"code": "catalog_parse_failed", "url": url, "reason": str(exc)})
                    break
                except CatalogDiscoveryError as exc:
                    catalog_errors.append({"code": "catalog_fetch_failed", "url": url, "reason": str(exc)})
                    break
                response_hashes.append((catalog, url, response_sha))
                remaining = self.limits.max_results_per_catalog - result_count
                for record in records[:remaining]:
                    try:
                        dedup_key, normalized = _normalize_record(
                            catalog,
                            record,
                            page_url=url,
                            response_sha256=response_sha,
                            task_card=task_card,
                        )
                    except (CatalogPayloadError, CatalogSecurityError) as exc:
                        catalog_errors.append(
                            {"code": "schema_inspection_failed", "url": url, "reason": str(exc)}
                        )
                        continue
                    raw_candidates.append((dedup_key, catalog, normalized))
                    result_count += 1
                    if result_count >= self.limits.max_results_per_catalog:
                        break
                if result_count >= self.limits.max_results_per_catalog:
                    break
                if total is not None and page * self.limits.page_size >= total:
                    break
                if len(records) < self.limits.page_size:
                    break

            if catalog_errors:
                failed.append(catalog)
                priority = {"catalog_fetch_failed": 0, "catalog_parse_failed": 1, "schema_inspection_failed": 2}
                failure_code = sorted(
                    (error["code"] for error in catalog_errors),
                    key=lambda code: priority[code],
                )[0]
                # Always propose the immutable failure event. Exact replay is
                # idempotent in SourceEventLedger; changed evidence is rejected
                # by its transition rules instead of being silently hidden.
                gate.record_failure(
                    ledger,
                    catalog_id=catalog,
                    failure_code=failure_code,
                    detail=f"Bounded {catalog} metadata discovery recorded one or more deterministic failures.",
                    failure_evidence_sha256=stable_hash(
                        {"catalog": catalog, "request_sha256": request_sha, "errors": catalog_errors}
                    ),
                )

        chosen: dict[str, tuple[int, str, SourceCandidate]] = {}
        priority = {catalog: index for index, catalog in enumerate(CATALOG_ORDER)}
        for dedup_key, catalog, candidate in raw_candidates:
            choice = (priority[catalog], candidate.candidate_id, candidate)
            current = chosen.get(dedup_key)
            if current is None or choice[:2] < current[:2]:
                chosen[dedup_key] = choice
        candidates = tuple(
            value[2]
            for _key, value in sorted(
                chosen.items(),
                key=lambda item: (item[1][0], item[0], item[1][1]),
            )
        )
        for candidate in candidates:
            evidence = {"candidate_sha256": candidate.candidate_id.split("_", 1)[1]}
            for output_name, value in (
                ("content_sha256", candidate.content_sha256),
                ("provenance_sha256", candidate.provenance_sha256),
                ("manifest_sha256", candidate.manifest_sha256),
            ):
                if value is not None:
                    evidence[output_name] = value
            ledger.append(
                SourceEvent.create(
                    task_card_id=task_card.card_id,
                    candidate_id=candidate.candidate_id,
                    decision="discovered",
                    reason_codes=("catalog_recorded",),
                    evidence=evidence,
                    source_bytes=candidate.estimated_bytes,
                    detail="Public catalog metadata was recorded without outcome access.",
                )
            )
        return CatalogDiscoveryResult(
            task_card_id=task_card.card_id,
            query=normalized_query,
            catalogs=selected,
            candidates=candidates,
            response_hashes=tuple(sorted(set(response_hashes))),
            failed_catalogs=tuple(sorted(set(failed), key=CATALOG_ORDER.index)),
            calls_made=counters["calls"],
            response_bytes=counters["bytes"],
            cache_sha256=cache.sha256,
        )
