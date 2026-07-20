from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import pytest

from src.jsmb_catalogs import (
    CatalogCacheError,
    CatalogDiscoveryClient,
    CatalogSecurityError,
    DiscoveryLimits,
)
from src.jsmb_sources import SourceEventLedger, SourceGateError, TaskCard, stable_hash


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _task_card() -> TaskCard:
    return TaskCard.create(
        task_id="spooky-author-identification",
        competition_slug="spooky-author-identification",
        modality="text",
        label_schema=("author",),
        languages=("en",),
        allowed_catalogs=("uci", "huggingface", "openml", "zenodo"),
        max_source_bytes=1_000_000,
        total_external_bytes_budget=2_000_000,
        max_admitted_sources=2,
        near_duplicate_threshold=0.9,
        rules_sha256=_digest("rules"),
        public_train_features_sha256=_digest("public-train"),
        public_test_features_sha256=_digest("public-test"),
    )


def _record(identity: str) -> dict:
    return {
        "id": identity,
        "name": f"public-{identity}",
        "modality": "text",
        "label_schema": ["author"],
        "languages": ["en"],
        "license": "cc-by-4.0",
        "size_bytes": 1234,
        "files": ["data.csv"],
        "content_sha256": _digest(f"content-{identity}"),
    }


def _payload_for(host: str) -> object:
    if host == "archive.ics.uci.edu":
        return {"data": [_record("uci-1")], "total": 1}
    if host == "huggingface.co":
        return [_record("hf-owner/hf-data")]
    if host == "www.openml.org":
        record = _record("openml-1")
        record["did"] = record.pop("id")
        record["licence"] = record.pop("license")
        return {"data": {"dataset": [record], "total": 1}}
    if host == "zenodo.org":
        record = _record("zenodo-1")
        record["metadata"] = {
            "title": record.pop("name"),
            "license": {"id": record.pop("license")},
        }
        return {"hits": {"hits": [record], "total": {"value": 1}}}
    raise AssertionError(host)


class _Response:
    def __init__(
        self,
        url: str,
        payload: object,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ):
        self.url = url
        self.status_code = status
        self.content = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        self.headers = headers or {"content-type": "application/json"}
        self.history = []


class _MetadataGet:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        return _Response(url, _payload_for(urlparse(url).hostname or ""))


def test_all_four_catalogs_are_metadata_only_deterministic_and_cache_hash_bound(
    tmp_path: Path,
):
    card = _task_card()
    cache = tmp_path / "metadata-cache.json"
    getter = _MetadataGet()
    first_ledger = SourceEventLedger(tmp_path / "first.jsonl", card)
    first = CatalogDiscoveryClient(http_get=getter, cache_path=cache).discover(
        task_card=card,
        ledger=first_ledger,
        query="public authorship text",
    )
    assert len(first.candidates) == 4
    assert first.failed_catalogs == ()
    assert first.calls_made == 4
    assert len(first.response_hashes) == 4
    assert all(event.decision == "discovered" for event in first_ledger.events())
    for _url, kwargs in getter.calls:
        assert kwargs["allow_redirects"] is False
        assert set(kwargs["headers"]) == {"Accept", "User-Agent"}
        assert not any(
            token in key.casefold()
            for key in kwargs["headers"]
            for token in ("authorization", "cookie", "key", "token")
        )

    second_getter = _MetadataGet()
    second = CatalogDiscoveryClient(
        http_get=second_getter, cache_path=cache
    ).discover(
        task_card=card,
        ledger=SourceEventLedger(tmp_path / "second.jsonl", card),
        query="  public   authorship text  ",
        catalogs=(name for name in ("zenodo", "uci", "openml", "huggingface")),
    )
    assert second_getter.calls == []
    assert second.calls_made == 0
    assert first.to_dict() == second.to_dict() | {"calls_made": 4}
    assert first.result_sha256 == stable_hash(first.to_dict())
    assert len(first.result_sha256) == 64
    assert first.cache_sha256 == _digest(cache.read_text(encoding="utf-8"))


def test_private_outcome_secret_redirect_and_credential_landing_urls_fail_closed(
    tmp_path: Path,
):
    card = _task_card()

    def secret_get(url: str, **_kwargs):
        payload = {"data": [{**_record("bad"), "notes": "api_key=abcdefghijklmnopqrstuvwxyz"}], "total": 1}
        return _Response(url, payload)

    with pytest.raises(CatalogSecurityError, match="credential-shaped"):
        CatalogDiscoveryClient(
            http_get=secret_get, cache_path=tmp_path / "secret-cache.json"
        ).discover(
            task_card=card,
            ledger=SourceEventLedger(tmp_path / "secret.jsonl", card),
            query="authors",
            catalogs=("uci",),
        )
    assert not (tmp_path / "secret-cache.json").exists()

    def outcome_get(url: str, **_kwargs):
        return _Response(url, {"data": [{**_record("bad"), "private_score": 1.0}], "total": 1})

    with pytest.raises(CatalogSecurityError, match="forbidden outcome"):
        CatalogDiscoveryClient(
            http_get=outcome_get, cache_path=tmp_path / "outcome-cache.json"
        ).discover(
            task_card=card,
            ledger=SourceEventLedger(tmp_path / "outcome.jsonl", card),
            query="authors",
            catalogs=("uci",),
        )

    def redirect_get(url: str, **_kwargs):
        return _Response(url, {}, status=302, headers={"location": "https://example.test"})

    with pytest.raises(CatalogSecurityError, match="redirect"):
        CatalogDiscoveryClient(
            http_get=redirect_get, cache_path=tmp_path / "redirect-cache.json"
        ).discover(
            task_card=card,
            ledger=SourceEventLedger(tmp_path / "redirect.jsonl", card),
            query="authors",
            catalogs=("uci",),
        )

    def credential_url_get(url: str, **_kwargs):
        record = _record("bad-port")
        record["url"] = "https://archive.ics.uci.edu:444/dataset/bad-port"
        return _Response(url, {"data": [record], "total": 1})

    result = CatalogDiscoveryClient(
        http_get=credential_url_get, cache_path=tmp_path / "bad-url-cache.json"
    ).discover(
        task_card=card,
        ledger=SourceEventLedger(tmp_path / "bad-url.jsonl", card),
        query="authors",
        catalogs=("uci",),
    )
    assert result.candidates == ()
    assert result.failed_catalogs == ("uci",)


def test_failed_requests_are_bounded_counted_and_recorded_without_exception_text(
    tmp_path: Path,
):
    card = _task_card()
    body = {"error": "x" * 20}

    def failed_get(url: str, **_kwargs):
        return _Response(url, body, status=500)

    ledger = SourceEventLedger(tmp_path / "failures.jsonl", card)
    result = CatalogDiscoveryClient(
        http_get=failed_get,
        cache_path=tmp_path / "failure-cache.json",
        limits=DiscoveryLimits(
            max_pages_per_catalog=1,
            page_size=1,
            max_results_per_catalog=1,
            max_calls=1,
            max_response_bytes=100,
            max_total_bytes=100,
        ),
    ).discover(
        task_card=card,
        ledger=ledger,
        query="authors",
        catalogs=("uci",),
    )
    expected_bytes = len(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    assert result.calls_made == 1
    assert result.response_bytes == expected_bytes
    assert result.failed_catalogs == ("uci",)
    assert [event.decision for event in ledger.events()] == ["failed"]
    assert "500" not in ledger.events()[0].detail

    # Identical failure replay is byte-idempotent, while changed failure
    # evidence cannot be silently substituted into the immutable ledger.
    before = (tmp_path / "failures.jsonl").read_bytes()
    CatalogDiscoveryClient(
        http_get=failed_get,
        cache_path=tmp_path / "failure-cache.json",
        limits=DiscoveryLimits(
            max_pages_per_catalog=1,
            page_size=1,
            max_results_per_catalog=1,
            max_calls=1,
            max_response_bytes=100,
            max_total_bytes=100,
        ),
    ).discover(
        task_card=card,
        ledger=ledger,
        query="authors",
        catalogs=("uci",),
    )
    assert (tmp_path / "failures.jsonl").read_bytes() == before

    def changed_failure(url: str, **_kwargs):
        return _Response(url, {"error": "different"}, status=503)

    with pytest.raises(SourceGateError, match="failed transition"):
        CatalogDiscoveryClient(
            http_get=changed_failure,
            cache_path=tmp_path / "failure-cache.json",
            limits=DiscoveryLimits(
                max_pages_per_catalog=1,
                page_size=1,
                max_results_per_catalog=1,
                max_calls=1,
                max_response_bytes=100,
                max_total_bytes=100,
            ),
        ).discover(
            task_card=card,
            ledger=ledger,
            query="authors",
            catalogs=("uci",),
        )


def test_set_cookie_response_fails_one_catalog_and_continues_without_caching_it(
    tmp_path: Path,
):
    card = _task_card()
    calls: list[str] = []

    def cookie_then_valid_get(url: str, **_kwargs):
        calls.append(url)
        host = urlparse(url).hostname or ""
        if host == "www.openml.org":
            return _Response(
                url,
                _payload_for(host),
                headers={
                    "Content-Type": "application/json",
                    "Set-Cookie": "openml_session=server-controlled; Secure; HttpOnly",
                },
            )
        return _Response(url, _payload_for(host))

    cache = tmp_path / "cookie-cache.json"
    ledger = SourceEventLedger(tmp_path / "cookie-events.jsonl", card)
    result = CatalogDiscoveryClient(
        http_get=cookie_then_valid_get,
        cache_path=cache,
        limits=DiscoveryLimits(
            max_pages_per_catalog=1,
            page_size=1,
            max_results_per_catalog=1,
            max_calls=2,
        ),
    ).discover(
        task_card=card,
        ledger=ledger,
        query="authors",
        catalogs=("openml", "zenodo"),
    )

    assert [urlparse(url).hostname for url in calls] == ["www.openml.org", "zenodo.org"]
    assert result.calls_made == 2
    assert result.failed_catalogs == ("openml",)
    assert [candidate.catalog_id for candidate in result.candidates] == ["zenodo"]
    events = ledger.events()
    assert [event.decision for event in events] == ["failed", "discovered"]
    assert events[0].reason_codes == ("catalog_fetch_failed",)
    cached = json.loads(cache.read_text(encoding="utf-8"))
    assert [page["catalog"] for page in cached["pages"]] == ["zenodo"]
    assert "openml_session" not in cache.read_text(encoding="utf-8")


def test_duplicate_or_nonallowlisted_catalog_requests_are_rejected_before_io(
    tmp_path: Path,
):
    card = _task_card()
    getter = _MetadataGet()
    client = CatalogDiscoveryClient(
        http_get=getter, cache_path=tmp_path / "never.json"
    )
    for catalogs in (("uci", "uci"), ("uci", "kaggle"), ()):
        with pytest.raises(CatalogSecurityError, match="exact nonempty subset"):
            client.discover(
                task_card=card,
                ledger=SourceEventLedger(tmp_path / f"{len(getter.calls)}.jsonl", card),
                query="authors",
                catalogs=catalogs,
            )
    assert getter.calls == []


def test_secret_or_outcome_queries_and_symlink_caches_are_rejected_before_io(
    tmp_path: Path,
):
    card = _task_card()
    getter = _MetadataGet()
    client = CatalogDiscoveryClient(
        http_get=getter, cache_path=tmp_path / "never.json"
    )
    for query in (
        "api_key=abcdefghijklmnopqrstuvwxyz",
        "find private labels for this task",
        "search y_test records",
    ):
        with pytest.raises(CatalogSecurityError, match="query"):
            client.discover(
                task_card=card,
                ledger=SourceEventLedger(tmp_path / f"query-{len(query)}.jsonl", card),
                query=query,
                catalogs=("uci",),
            )
    assert getter.calls == []

    target = tmp_path / "cache-target.json"
    target.write_text("do not read", encoding="utf-8")
    linked = tmp_path / "linked-cache.json"
    linked.symlink_to(target)
    with pytest.raises(CatalogCacheError, match="symlink"):
        CatalogDiscoveryClient(http_get=getter, cache_path=linked).discover(
            task_card=card,
            ledger=SourceEventLedger(tmp_path / "linked.jsonl", card),
            query="authors",
            catalogs=("uci",),
        )
    assert target.read_text(encoding="utf-8") == "do not read"
    assert getter.calls == []
