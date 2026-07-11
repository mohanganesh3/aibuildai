from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.datamaster_open_red_bridge import (
    HF_SEARCH_URL,
    UCI_SEARCH_URL,
    UCI_SMS_PAGE,
    collect_open_red_selection,
    parse_uci_search_html,
)
from src.integration_contract import sha256_file


class Response:
    def __init__(
        self,
        *,
        content: bytes = b"",
        payload: dict[str, Any] | None = None,
        status_code: int = 200,
    ) -> None:
        self.content = content
        self.payload = payload
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        if self.payload is None:
            return json.loads(self.content)
        return self.payload


def uci_html() -> bytes:
    datasets = [
        {
            "ID": 228,
            "Name": "SMS Spam Collection",
            "Types": "Multivariate, Text, Domain-Theory",
            "DOI": "10.24432/C5CC84",
            "NumInstances": 5574,
            "Task": "Classification, Clustering",
            "FeatureTypes": "Real",
        },
        {
            "ID": 94,
            "Name": "Spambase",
            "Types": "Multivariate",
            "DOI": "10.24432/C53G6X",
            "NumInstances": 4601,
            "Task": "Classification",
            "FeatureTypes": "Integer, Real",
        },
    ]
    body = json.dumps([{"result": {"data": {"json": {"datasets": datasets}}}}])
    fetched = json.dumps({"body": body})
    return (
        '<html><script type="application/json" data-sveltekit-fetched '
        'data-url="/api/trpc/donated_datasets.search?batch=1">'
        + fetched
        + "</script></html>"
    ).encode()


def reference_root() -> Path:
    return Path(__file__).parents[1] / "references/DataMaster"


def test_uci_search_payload_parser_is_strict():
    parsed = parse_uci_search_html(uci_html())
    assert [value["ID"] for value in parsed] == [228, 94]
    with pytest.raises(Exception, match="exactly one"):
        parse_uci_search_html(b"<html></html>")


@pytest.mark.skipif(not reference_root().exists(), reason="pinned DataMaster clone absent")
def test_open_red_node_searches_two_catalogs_and_freezes_selection(tmp_path: Path):
    source = tmp_path / "sms.csv"
    source.write_text("id,text,label\n1,hello,ham\n2,buy now,spam\n", encoding="utf-8")
    source_manifest = tmp_path / "sms.manifest.json"
    source_manifest.write_text(
        json.dumps({"train_csv_sha256": sha256_file(source)}) + "\n",
        encoding="utf-8",
    )
    calls: list[str] = []

    def get(url: str, **_kwargs: Any) -> Response:
        calls.append(url)
        if url == UCI_SEARCH_URL:
            return Response(content=uci_html())
        if url == UCI_SMS_PAGE:
            return Response(content=b"official CC BY 4.0 dataset page")
        if url == HF_SEARCH_URL:
            return Response(
                content=json.dumps(
                    [
                        {
                            "id": "alt-gnome/telegram-spam",
                            "private": False,
                            "gated": False,
                            "downloads": 1,
                            "likes": 1,
                            "tags": [
                                "modality:text",
                                "task_categories:text-classification",
                                "license:cc0-1.0",
                                "language:ru",
                            ],
                        }
                    ]
                ).encode()
            )
        if url.endswith("/health"):
            return Response(
                payload={
                    "profile_id": "open-red-test",
                    "pilot_budget": {"config_sha256": "f" * 64},
                }
            )
        raise AssertionError(f"unexpected URL {url}")

    def post(_url: str, **kwargs: Any) -> Response:
        body = kwargs["json"]
        assert body["response_format"]["json_schema"]["name"] == (
            "datamaster_open_red_selection"
        )
        return Response(
            payload={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "decision": "select",
                                    "candidate_id": "uci:228",
                                    "expected_gain_pct": 1.0,
                                    "expected_cost_s": 2.0,
                                    "rationale": "Official compatible corpus in the Data Pool.",
                                    "primary_risk": "SMS and comments differ in domain.",
                                }
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 40,
                    "total_tokens": 140,
                },
            }
        )

    cache_path = tmp_path / "red.cache.json"
    catalog_path = tmp_path / "catalog.json"
    manifest_path = tmp_path / "selection.json"
    result = collect_open_red_selection(
        reference_dir=reference_root(),
        spec_path=(
            Path(__file__).parents[1]
            / "configs/grid_spec_youtube_external_validation.template.yaml"
        ),
        pool_manifest_path=source_manifest,
        pool_train_path=source,
        algorithm_sha256=(
            "928b74e3d0a2c540171ca6b08d9fba9f18664958ecb92145456628dd91d69591"
        ),
        profile_id="open-red-test",
        cache_path=cache_path,
        catalog_path=catalog_path,
        manifest_path=manifest_path,
        environ={
            "DATA_AGENT_BASE_URL": "http://127.0.0.1:18081/v1",
            "DATA_AGENT_API_KEY": "local",
            "DATA_AGENT_BUDGET_PROFILE_ID": "open-red-test",
        },
        post=post,
        get=get,
    )
    assert result["state"] == "complete"
    assert result["selected_candidate_id"] == "uci:228"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["artifact_role"] == "datamaster_released_red_external_selection"
    assert manifest["admitted_to_runner"] is True
    assert manifest["bounded_stage_count"] == 1
    catalog = json.loads(catalog_path.read_text())
    assert catalog["eligible_candidate_ids"] == ["uci:228"]
    assert {UCI_SEARCH_URL, UCI_SMS_PAGE, HF_SEARCH_URL}.issubset(calls)

    # A content-addressed replay reads the frozen catalog rather than touching either public catalog.
    public_count = sum(
        url in {UCI_SEARCH_URL, UCI_SMS_PAGE, HF_SEARCH_URL} for url in calls
    )
    second = collect_open_red_selection(
        reference_dir=reference_root(),
        spec_path=(
            Path(__file__).parents[1]
            / "configs/grid_spec_youtube_external_validation.template.yaml"
        ),
        pool_manifest_path=source_manifest,
        pool_train_path=source,
        algorithm_sha256=(
            "928b74e3d0a2c540171ca6b08d9fba9f18664958ecb92145456628dd91d69591"
        ),
        profile_id="open-red-test",
        cache_path=cache_path,
        catalog_path=catalog_path,
        manifest_path=manifest_path,
        environ={
            "DATA_AGENT_BASE_URL": "http://127.0.0.1:18081/v1",
            "DATA_AGENT_API_KEY": "local",
            "DATA_AGENT_BUDGET_PROFILE_ID": "open-red-test",
        },
        post=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("paid replay")),
        get=get,
    )
    assert second == result
    assert sum(
        url in {UCI_SEARCH_URL, UCI_SMS_PAGE, HF_SEARCH_URL} for url in calls
    ) == public_count
