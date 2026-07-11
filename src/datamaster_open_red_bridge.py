#!/usr/bin/env python3
"""Run one bounded released-DataMaster red node over live public dataset catalogs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
import os
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Mapping

import requests
import yaml

try:
    from .data_agent_sarvam import _budget_health, _endpoint, _safe_usage, sha256_json
    from .datamaster_tree_bridge import audit_released_tree, build_released_tree
    from .integration_contract import sha256_file
    from .run_grid import atomic_write_json, file_lock, scientific_spec_hash
except ImportError:
    from data_agent_sarvam import _budget_health, _endpoint, _safe_usage, sha256_json
    from datamaster_tree_bridge import audit_released_tree, build_released_tree
    from integration_contract import sha256_file
    from run_grid import atomic_write_json, file_lock, scientific_spec_hash


MODEL = "sarvam-105b"
MAX_TOKENS = 700
PROTOCOL_VERSION = 1
UCI_SEARCH_URL = "https://archive.ics.uci.edu/datasets?search=spam"
UCI_SMS_PAGE = "https://archive.ics.uci.edu/dataset/228/sms+spam+collection"
HF_SEARCH_URL = "https://huggingface.co/api/datasets?search=spam&limit=20&full=true"
TARGET_DATASET_ID = "uci:380"
ALLOWED_LICENSES = {
    "cc-by-4.0",
    "cc0-1.0",
    "apache-2.0",
    "mit",
}


class OpenRedError(RuntimeError):
    pass


class _FetchedScriptParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.capture = False
        self.current: list[str] = []
        self.matches: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        self.capture = (
            tag == "script"
            and values.get("type") == "application/json"
            and "donated_datasets.search" in html.unescape(values.get("data-url") or "")
        )
        if self.capture:
            self.current = []

    def handle_data(self, data: str) -> None:
        if self.capture:
            self.current.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self.capture:
            self.matches.append("".join(self.current))
            self.capture = False


def parse_uci_search_html(raw: bytes) -> list[dict[str, Any]]:
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OpenRedError("UCI catalog response is not UTF-8") from exc
    parser = _FetchedScriptParser()
    parser.feed(decoded)
    if len(parser.matches) != 1:
        raise OpenRedError("UCI catalog did not expose exactly one search payload")
    try:
        fetched = json.loads(parser.matches[0])
        body = json.loads(fetched["body"])
        datasets = body[0]["result"]["data"]["json"]["datasets"]
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise OpenRedError("UCI catalog search payload has an unexpected schema") from exc
    if not isinstance(datasets, list) or not datasets:
        raise OpenRedError("UCI catalog search returned no candidates")
    return [value for value in datasets if isinstance(value, dict)]


def _response_bytes(response: Any, role: str) -> bytes:
    status = int(getattr(response, "status_code", 0))
    if status != 200:
        raise OpenRedError(f"{role} returned HTTP {status}")
    content = getattr(response, "content", None)
    if not isinstance(content, (bytes, bytearray)):
        raise OpenRedError(f"{role} did not return byte content")
    return bytes(content)


def _uci_candidates(
    datasets: list[dict[str, Any]],
    sms_detail: bytes,
    *,
    pool_manifest_sha256: str,
    pool_train_sha256: str,
) -> list[dict[str, Any]]:
    detail_text = sms_detail.decode("utf-8", errors="strict").casefold()
    license_confirmed = "cc by 4.0" in detail_text or (
        "creative commons attribution 4.0" in detail_text
    )
    output: list[dict[str, Any]] = []
    for dataset in datasets:
        identifier = dataset.get("ID")
        name = str(dataset.get("Name") or "")
        types = str(dataset.get("Types") or "")
        doi = str(dataset.get("DOI") or "")
        candidate_id = f"uci:{identifier}"
        reasons: list[str] = []
        if candidate_id == TARGET_DATASET_ID:
            reasons.append("same_as_target")
        if "spam" not in name.casefold():
            reasons.append("query_false_positive")
        if "text" not in types.casefold():
            reasons.append("no_raw_text_modality")
        if identifier != 228:
            reasons.append("label_schema_or_language_not_verified")
        if identifier == 228 and not license_confirmed:
            reasons.append("official_license_not_verified")
        eligible = not reasons and identifier == 228
        output.append(
            {
                "candidate_id": candidate_id,
                "catalog": "uci",
                "name": name,
                "url": f"https://archive.ics.uci.edu/dataset/{identifier}",
                "doi": doi,
                "instances": dataset.get("NumInstances"),
                "task": dataset.get("Task"),
                "types": types,
                "feature_types": dataset.get("FeatureTypes"),
                "license": "cc-by-4.0" if identifier == 228 and license_confirmed else None,
                "language": "en" if identifier == 228 else None,
                "label_semantics": "ham/spam" if identifier == 228 else None,
                "eligible": eligible,
                "rejection_reasons": reasons,
                "data_pool": (
                    {
                        "status": "available_reusable",
                        "manifest_sha256": pool_manifest_sha256,
                        "train_csv_sha256": pool_train_sha256,
                    }
                    if identifier == 228
                    else None
                ),
            }
        )
    return output


def _hf_candidates(datasets: Any) -> list[dict[str, Any]]:
    if not isinstance(datasets, list):
        raise OpenRedError("Hugging Face catalog response must be a list")
    output: list[dict[str, Any]] = []
    for dataset in datasets:
        if not isinstance(dataset, dict) or not isinstance(dataset.get("id"), str):
            continue
        tags = {str(value) for value in (dataset.get("tags") or [])}
        card = dataset.get("cardData") if isinstance(dataset.get("cardData"), dict) else {}
        license_tag = next(
            (value.split(":", 1)[1] for value in tags if value.startswith("license:")),
            str(card.get("license") or "").lower() or None,
        )
        languages = {
            value.split(":", 1)[1] for value in tags if value.startswith("language:")
        }
        reasons: list[str] = []
        if dataset.get("private") or dataset.get("gated") not in {False, None}:
            reasons.append("private_or_gated")
        if "modality:text" not in tags:
            reasons.append("no_verified_text_modality")
        if license_tag not in ALLOWED_LICENSES:
            reasons.append("license_missing_or_not_allowlisted")
        if languages != {"en"}:
            reasons.append("english_language_not_verified")
        if "task_categories:text-classification" not in tags:
            reasons.append("text_classification_schema_not_verified")
        # A Hub repository license alone does not prove upstream corpus provenance. This bounded
        # pilot admits only an official upstream manifest/DOI already present in the Data Pool.
        reasons.append("official_upstream_provenance_not_pinned")
        output.append(
            {
                "candidate_id": f"hf:{dataset['id']}",
                "catalog": "huggingface",
                "name": dataset["id"],
                "url": f"https://huggingface.co/datasets/{dataset['id']}",
                "downloads": dataset.get("downloads"),
                "likes": dataset.get("likes"),
                "license": license_tag,
                "languages": sorted(languages),
                "eligible": False,
                "rejection_reasons": sorted(set(reasons)),
            }
        )
    return output


def discover_catalog(
    *,
    pool_manifest_path: Path,
    pool_train_path: Path,
    get: Callable[..., Any],
) -> dict[str, Any]:
    if not pool_manifest_path.exists() or not pool_train_path.exists():
        raise OpenRedError("candidate Data Pool artifact is missing")
    pool_manifest_sha = sha256_file(pool_manifest_path)
    pool_train_sha = sha256_file(pool_train_path)
    pool_manifest = json.loads(pool_manifest_path.read_text(encoding="utf-8"))
    if pool_manifest.get("train_csv_sha256") != pool_train_sha:
        raise OpenRedError("candidate Data Pool manifest/train hash mismatch")

    try:
        uci_response = get(UCI_SEARCH_URL, timeout=30)
        detail_response = get(UCI_SMS_PAGE, timeout=30)
        hf_response = get(HF_SEARCH_URL, timeout=30)
    except requests.RequestException as exc:
        raise OpenRedError("public catalog retrieval failed") from exc
    uci_raw = _response_bytes(uci_response, "UCI search")
    detail_raw = _response_bytes(detail_response, "UCI SMS detail")
    hf_raw = _response_bytes(hf_response, "Hugging Face search")
    try:
        hf_json = json.loads(hf_raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OpenRedError("Hugging Face catalog response is invalid JSON") from exc
    candidates = _uci_candidates(
        parse_uci_search_html(uci_raw),
        detail_raw,
        pool_manifest_sha256=pool_manifest_sha,
        pool_train_sha256=pool_train_sha,
    ) + _hf_candidates(hf_json)
    eligible = [value["candidate_id"] for value in candidates if value["eligible"]]
    if len(eligible) != 1:
        raise OpenRedError(
            f"bounded trusted catalog expected one eligible candidate, found {eligible}"
        )
    return {
        "schema_version": 1,
        "query": "spam",
        "target_dataset_id": TARGET_DATASET_ID,
        "sources": {
            "uci": {
                "url": UCI_SEARCH_URL,
                "raw_sha256": hashlib.sha256(uci_raw).hexdigest(),
                "detail_url": UCI_SMS_PAGE,
                "detail_raw_sha256": hashlib.sha256(detail_raw).hexdigest(),
            },
            "huggingface": {
                "url": HF_SEARCH_URL,
                "raw_sha256": hashlib.sha256(hf_raw).hexdigest(),
            },
        },
        "candidate_count": len(candidates),
        "eligible_candidate_ids": eligible,
        "candidates": candidates,
        "pool_manifest_sha256": pool_manifest_sha,
        "pool_train_sha256": pool_train_sha,
    }


def _response_format(candidate_ids: list[str]) -> dict[str, Any]:
    schema = {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["select", "abstain"]},
            "candidate_id": {"type": "string", "enum": [*candidate_ids, "none"]},
            "expected_gain_pct": {"type": "number", "minimum": -100, "maximum": 100},
            "expected_cost_s": {"type": "number", "minimum": 0, "maximum": 1000000000},
            "rationale": {"type": "string", "minLength": 1, "maxLength": 600},
            "primary_risk": {"type": "string", "minLength": 1, "maxLength": 400},
        },
        "required": [
            "decision",
            "candidate_id",
            "expected_gain_pct",
            "expected_cost_s",
            "rationale",
            "primary_risk",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "datamaster_open_red_selection",
            "description": "One bounded licensed external-data selection or abstention.",
            "strict": True,
            "schema": schema,
        },
    }


def _request_body(system_prompt: str, catalog: Mapping[str, Any]) -> dict[str, Any]:
    compact = [
        {
            "candidate_id": value["candidate_id"],
            "catalog": value["catalog"],
            "name": value["name"],
            "eligible": value["eligible"],
            "rejection_reasons": value["rejection_reasons"],
            "license": value.get("license"),
            "language": value.get("language", value.get("languages")),
            "label_semantics": value.get("label_semantics"),
            "data_pool": value.get("data_pool"),
        }
        for value in catalog["candidates"]
    ]
    user = (
        "Bounded prospective red-node task: choose one eligible public auxiliary corpus for an "
        "English ham/spam text classifier, or abstain. The target is UCI dataset 380 and must never "
        "be selected as auxiliary data. Deterministic gates have already marked candidates; never "
        "select an ineligible item. Prefer a reusable, official, license-pinned Data Pool artifact. "
        "No target row, target label, validation outcome, test outcome, or model score is available. "
        "External data will be contamination-filtered and appended inside training folds only.\n\n"
        "Catalog JSON:\n"
        + json.dumps(compact, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    )
    candidate_ids = list(catalog["eligible_candidate_ids"])
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "reasoning_effort": None,
        "max_tokens": MAX_TOKENS,
        "n": 1,
        "stream": False,
        "response_format": _response_format(candidate_ids),
    }


def validate_selection(value: Any, eligible: set[str]) -> dict[str, Any]:
    fields = {
        "decision",
        "candidate_id",
        "expected_gain_pct",
        "expected_cost_s",
        "rationale",
        "primary_risk",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise OpenRedError("red selection has the wrong fields")
    decision = value.get("decision")
    candidate_id = value.get("candidate_id")
    if decision == "select" and candidate_id not in eligible:
        raise OpenRedError("red node selected an ineligible candidate")
    if decision == "abstain" and candidate_id != "none":
        raise OpenRedError("red-node abstention must use candidate_id=none")
    if decision not in {"select", "abstain"}:
        raise OpenRedError("red-node decision is invalid")
    numbers: dict[str, float] = {}
    for name, low, high in (
        ("expected_gain_pct", -100.0, 100.0),
        ("expected_cost_s", 0.0, 1_000_000_000.0),
    ):
        item = value.get(name)
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise OpenRedError(f"red-node {name} is invalid")
        item = float(item)
        if not math.isfinite(item) or not low <= item <= high:
            raise OpenRedError(f"red-node {name} is out of range")
        numbers[name] = item
    text: dict[str, str] = {}
    for name, maximum in (("rationale", 600), ("primary_risk", 400)):
        item = value.get(name)
        if not isinstance(item, str) or not 1 <= len(item.strip()) <= maximum:
            raise OpenRedError(f"red-node {name} is invalid")
        text[name] = item.strip()
    return {
        "decision": decision,
        "candidate_id": candidate_id,
        **numbers,
        **text,
    }


def collect_open_red_selection(
    *,
    reference_dir: Path,
    spec_path: Path,
    pool_manifest_path: Path,
    pool_train_path: Path,
    algorithm_sha256: str,
    profile_id: str,
    cache_path: Path,
    catalog_path: Path,
    manifest_path: Path,
    environ: Mapping[str, str] | None = None,
    post: Callable[..., Any] | None = None,
    get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if len(algorithm_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in algorithm_sha256
    ):
        raise OpenRedError("algorithm SHA-256 must be lowercase hexadecimal")
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("external_data_confirmed_legal") is not True:
        raise OpenRedError("open red bridge requires a frozen open external-data gate")
    audit = audit_released_tree(reference_dir)
    _manager, tree = build_released_tree(reference_dir, algorithm_sha256)
    if not tree["uct_selection_order"] or tree["uct_selection_order"][0] != "red":
        raise OpenRedError("pinned released UCT does not select the red proposal first")
    environ = os.environ if environ is None else environ
    post = requests.post if post is None else post
    get = requests.get if get is None else get
    # A completed content-addressed catalog is the replay input; only the first reserved attempt may
    # touch public catalogs. The later cache audit below verifies its file hash.
    if cache_path.exists() and catalog_path.exists():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    else:
        catalog = discover_catalog(
            pool_manifest_path=pool_manifest_path,
            pool_train_path=pool_train_path,
            get=get,
        )
    catalog_sha = sha256_json(catalog)
    root = reference_dir.resolve(strict=True)
    system_prompt = (root / audit["paths"]["red_system_prompt"]).read_text(
        encoding="utf-8"
    )
    body = _request_body(system_prompt, catalog)
    expected = {
        "schema_version": 1,
        "protocol_version": PROTOCOL_VERSION,
        "profile_id": profile_id,
        "model": MODEL,
        "algorithm_sha256": algorithm_sha256,
        "scientific_spec_sha256": scientific_spec_hash(spec),
        "reference_audit": audit,
        "tree": tree,
        "executed_stage": "red",
        "catalog_sha256": catalog_sha,
        "request_sha256": sha256_json(body),
    }
    base_url = environ.get("DATA_AGENT_BASE_URL", "")
    local_key = environ.get("DATA_AGENT_API_KEY", "")
    if environ.get("DATA_AGENT_BUDGET_PROFILE_ID") != profile_id or not local_key:
        raise OpenRedError("matching localhost open-red budget profile is required")
    try:
        endpoint = _endpoint(base_url)
        expected["pilot_budget_config_sha256"] = _budget_health(
            base_url, profile_id, get
        )
    except Exception as exc:
        raise OpenRedError("open-red budget gateway validation failed") from exc

    with file_lock(cache_path.with_suffix(cache_path.suffix + ".lock")):
        if cache_path.exists():
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if any(cache.get(key) != value for key, value in expected.items()):
                raise OpenRedError("existing open-red cache is incompatible")
            if cache.get("state") != "complete":
                raise OpenRedError("previous open-red attempt is not complete")
            if (
                not catalog_path.exists()
                or not manifest_path.exists()
                or sha256_file(catalog_path) != cache.get("catalog_file_sha256")
                or sha256_file(manifest_path) != cache.get("manifest_sha256")
            ):
                raise OpenRedError("completed open-red cache lost its frozen artifacts")
            return cache

        reservation = {**expected, "state": "reserved", "attempted": True}
        atomic_write_json(cache_path, reservation)
        atomic_write_json(catalog_path, catalog)
        try:
            response = post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {local_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=300,
            )
            status = int(getattr(response, "status_code", 0))
            if status != 200:
                raise OpenRedError(f"open-red gateway returned HTTP {status}")
            payload = response.json()
            raw = json.loads(payload["choices"][0]["message"]["content"])
            selection = validate_selection(
                raw, set(catalog["eligible_candidate_ids"])
            )
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError,
                json.JSONDecodeError, OpenRedError) as exc:
            atomic_write_json(
                cache_path,
                {
                    **reservation,
                    "state": "failed",
                    "failure_type": type(exc).__name__,
                    "usage": _safe_usage(locals().get("payload")),
                },
            )
            raise OpenRedError("DataMaster open red node failed") from exc

        selected_id = (
            str(selection["candidate_id"])
            if selection["decision"] == "select"
            else None
        )
        selected = next(
            (
                value
                for value in catalog["candidates"]
                if value["candidate_id"] == selected_id
            ),
            None,
        )
        manifest = {
            "schema_version": 1,
            "artifact_role": "datamaster_released_red_external_selection",
            "state": "complete",
            "decision": selection["decision"],
            "selected_candidate_id": selected_id,
            "admitted_to_runner": selection["decision"] == "select",
            "selection": selection,
            "selection_sha256": sha256_json(selection),
            "selected_candidate": selected,
            "catalog_file": str(catalog_path),
            "catalog_file_sha256": sha256_file(catalog_path),
            "catalog_sha256": catalog_sha,
            "profile_id": profile_id,
            "model": MODEL,
            "algorithm_sha256": algorithm_sha256,
            "scientific_spec_sha256": expected["scientific_spec_sha256"],
            "reference_audit": audit,
            "tree": tree,
            "executed_stage": "red",
            "bounded_stage_count": 1,
            "request_sha256": expected["request_sha256"],
            "pilot_budget_config_sha256": expected["pilot_budget_config_sha256"],
            "usage": _safe_usage(payload),
        }
        atomic_write_json(manifest_path, manifest)
        cache = {
            **expected,
            "state": "complete",
            "decision": selection["decision"],
            "selected_candidate_id": selected_id,
            "usage": _safe_usage(payload),
            "catalog_file_sha256": sha256_file(catalog_path),
            "manifest_sha256": sha256_file(manifest_path),
        }
        atomic_write_json(cache_path, cache)
        return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--pool-manifest", required=True, type=Path)
    parser.add_argument("--pool-train", required=True, type=Path)
    parser.add_argument("--algorithm-sha256", required=True)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--catalog-out", required=True, type=Path)
    parser.add_argument("--manifest-out", required=True, type=Path)
    args = parser.parse_args()
    result = collect_open_red_selection(
        reference_dir=args.reference_dir,
        spec_path=args.spec,
        pool_manifest_path=args.pool_manifest,
        pool_train_path=args.pool_train,
        algorithm_sha256=args.algorithm_sha256,
        profile_id=args.profile_id,
        cache_path=args.cache,
        catalog_path=args.catalog_out,
        manifest_path=args.manifest_out,
    )
    print(
        f"state={result['state']} decision={result['decision']} "
        f"candidate={result['selected_candidate_id']}"
    )


if __name__ == "__main__":
    main()
