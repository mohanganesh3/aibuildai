from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

import pytest

from src.jsmb_catalog_seed import (
    CatalogSeedError,
    DEFAULT_LIMITS,
    PRODUCER_IDENTITY,
    build_outcome_blind_task_card,
    finalize_catalog_usage,
    frozen_catalog_query,
    run_catalog_seed,
)
from src.jsmb_datamaster_loader_compiler import (
    SOURCE_USAGE_MARKER_DIRECTORY,
    SOURCE_USAGE_MARKER_PRODUCER,
    SPOOKY_APPROVED_SOURCE_VARIANT,
)
from src.jsmb_catalogs import CatalogDiscoveryClient
from src.jsmb_sources import SourceCandidate, SourceEventLedger, canonical_json, stable_hash
from src.jsmb_datamaster import sha256_file


ROOT = Path(__file__).resolve().parents[1]
TASK = "spooky-author-identification"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _public_task(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    public = data_root / TASK / "prepared" / "public"
    public.mkdir(parents=True)
    (public / "description.md").write_text("Public rules only.\n", encoding="utf-8")
    (public / "train.csv").write_text(
        "id,text,author\n1,alpha,EAP\n2,beta,HPL\n3,gamma,MWS\n",
        encoding="utf-8",
    )
    (public / "test.csv").write_text("id,text\n4,delta\n", encoding="utf-8")
    (public / "sample_submission.csv").write_text(
        "id,EAP,HPL,MWS\n4,0.333333,0.333333,0.333334\n",
        encoding="utf-8",
    )
    # The adapter must not list or read this sibling.
    private = data_root / TASK / "prepared" / "private"
    private.mkdir()
    (private / "never-read.txt").write_text("private sentinel", encoding="utf-8")
    return data_root


def _record(identity: str) -> dict:
    return {
        "id": identity,
        "name": f"public-literary-{identity}",
        "modality": "text",
        "label_schema": ["EAP", "HPL", "MWS"],
        "languages": ["en"],
        "license": "cc-by-4.0",
        "size_bytes": 12,
        "files": ["data.csv"],
        "content_sha256": _sha(f"catalog-{identity}".encode()),
    }


def _payload(host: str):
    if host == "archive.ics.uci.edu":
        return {"data": [_record("uci-1")], "total": 1}
    if host == "huggingface.co":
        return [_record("owner/hf-1")]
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
    def __init__(self, url: str, payload, *, headers: dict[str, str] | None = None):
        self.url = url
        self.status_code = 200
        self.content = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        self.headers = headers or {"content-type": "application/json"}
        self.history = []


class _Get:
    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, url: str, **_kwargs):
        self.calls.append(url)
        return _Response(url, _payload(urlparse(url).hostname or ""))


def test_metadata_only_candidates_are_rejected_then_legitimately_abstained_and_seeded(
    tmp_path: Path,
):
    data_root = _public_task(tmp_path)
    getter = _Get()
    run_dir = tmp_path / "run"
    receipt = run_catalog_seed(
        data_root=data_root,
        task_id=TASK,
        agent_seed=0,
        run_dir=run_dir,
        reference_dir=ROOT / "references" / "DataMaster",
        http_get=getter,
    )
    assert len(getter.calls) == 4
    assert receipt["producer_identity"] == PRODUCER_IDENTITY
    assert receipt["dataset_content_downloaded_by_seed"] is False
    assert receipt["private_labels_present"] is False
    assert receipt["used_source_ids"] == []
    assert receipt["source_abstention"]["reason_codes"] == ["all_candidates_rejected"]
    decisions = [event["decision"] for event in receipt["source_events"]]
    assert decisions.count("discovered") == 4
    assert decisions.count("rejected") == 4
    assert decisions[-1] == "abstained"
    memory = receipt["memory"]
    global_text = Path(memory["global_memory_path"]).read_text(encoding="utf-8")
    assert f"JSMB-CATALOG-SEED:{receipt['seed_sha256']}" in global_text
    assert json.loads(Path(memory["data_link_path"]).read_text(encoding="utf-8")) == {}
    assert "private sentinel" not in global_text

    # A completed receipt is byte-exact resumable and performs no second I/O.
    before = (run_dir / "catalog_seed/catalog_seed_receipt.json").read_bytes()
    no_io = _Get()
    resumed = run_catalog_seed(
        data_root=data_root,
        task_id=TASK,
        agent_seed=0,
        run_dir=run_dir,
        reference_dir=ROOT / "references" / "DataMaster",
        http_get=no_io,
    )
    assert resumed == receipt
    assert no_io.calls == []
    assert (run_dir / "catalog_seed/catalog_seed_receipt.json").read_bytes() == before


def test_openml_set_cookie_is_recorded_and_seed_continues_to_honest_abstention(
    tmp_path: Path,
):
    data_root = _public_task(tmp_path)

    class CookieGet(_Get):
        def __call__(self, url: str, **_kwargs):
            self.calls.append(url)
            host = urlparse(url).hostname or ""
            if host == "www.openml.org":
                return _Response(
                    url,
                    _payload(host),
                    headers={
                        "Content-Type": "application/json",
                        "Set-Cookie": "openml_session=server-controlled; Secure; HttpOnly",
                    },
                )
            return _Response(url, _payload(host))

    getter = CookieGet()
    receipt = run_catalog_seed(
        data_root=data_root,
        task_id=TASK,
        agent_seed=1,
        run_dir=tmp_path / "run-cookie",
        reference_dir=ROOT / "references" / "DataMaster",
        http_get=getter,
    )

    assert [urlparse(url).hostname for url in getter.calls] == [
        "archive.ics.uci.edu",
        "huggingface.co",
        "www.openml.org",
        "zenodo.org",
    ]
    assert receipt["failed_catalogs"] == ["openml"]
    assert receipt["source_abstention"]["reason_codes"] == [
        "all_candidates_rejected"
    ]
    decisions = [event["decision"] for event in receipt["source_events"]]
    assert decisions.count("failed") == 1
    assert decisions.count("discovered") == 3
    assert decisions.count("rejected") == 3
    assert decisions[-1] == "abstained"
    openml_failure = next(
        event
        for event in receipt["source_events"]
        if event["decision"] == "failed" and event["candidate_id"] == "catalog:openml"
    )
    assert openml_failure["reason_codes"] == ["catalog_fetch_failed"]
    assert "openml_session" not in json.dumps(receipt, sort_keys=True)


def _approved_root(data_root: Path, tmp_path: Path, getter: _Get) -> Path:
    card, _manifest = build_outcome_blind_task_card(data_root, TASK)
    discovery = CatalogDiscoveryClient(
        http_get=getter,
        cache_path=tmp_path / "approval-discovery-cache.json",
        limits=DEFAULT_LIMITS,
    ).discover(
        task_card=card,
        ledger=SourceEventLedger(tmp_path / "approval-discovery.jsonl", card),
        query=frozen_catalog_query(TASK),
    )
    metadata = next(item for item in discovery.candidates if item.catalog_id == "uci")
    root = tmp_path / "approved"
    materialized = root / "verified-source"
    materialized.mkdir(parents=True)
    content = b"alpha,EAP\n"
    data_path = materialized / "data.csv"
    data_path.write_bytes(content)
    content_sha = stable_hash(
        [{"path": "data.csv", "bytes": len(content), "sha256": _sha(content)}]
    )
    license_path = root / "evidence" / "LICENSE.txt"
    license_path.parent.mkdir(parents=True)
    license_path.write_text("CC BY 4.0 public licence\n", encoding="utf-8")
    source_manifest_path = root / "evidence" / "source_manifest.json"
    source_manifest_path.write_text(
        canonical_json(
            {
                "schema_version": 1,
                "catalog_record_id": metadata.catalog_record_id,
                "content_sha256": content_sha,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    overlap_path = root / "evidence" / "overlap_audit.json"
    overlap = {
        "schema_version": 1,
        "role": "outcome_blind_source_overlap_audit",
        "task_card_id": card.card_id,
        "candidate_content_sha256": content_sha,
        "public_train_features_sha256": card.public_train_features_sha256,
        "public_test_features_sha256": card.public_test_features_sha256,
        "near_duplicate_threshold": card.near_duplicate_threshold,
        "exact_overlap_count": 0,
        "near_duplicate_count": 0,
        "passed": True,
    }
    overlap_path.write_text(canonical_json(overlap) + "\n", encoding="utf-8")
    values = metadata.to_dict()
    values.pop("candidate_id")
    values.pop("schema_version")
    values.update(
        {
            "estimated_bytes": len(content),
            "content_sha256": content_sha,
            "license_text_sha256": _sha(license_path.read_bytes()),
            "manifest_sha256": _sha(source_manifest_path.read_bytes()),
            "overlap_audit_sha256": _sha(overlap_path.read_bytes()),
        }
    )
    candidate = SourceCandidate.create(**values)
    unsigned_artifact = {
        "candidate": candidate.to_dict(),
        "materialized_path": "verified-source",
        "license_path": "evidence/LICENSE.txt",
        "source_manifest_path": "evidence/source_manifest.json",
        "overlap_audit_path": "evidence/overlap_audit.json",
    }
    artifact = {**unsigned_artifact, "approval_sha256": stable_hash(unsigned_artifact)}
    unsigned_root = {
        "schema_version": 1,
        "task_card_id": card.card_id,
        "artifacts": [artifact],
    }
    (root / "approved_sources.json").write_text(
        canonical_json({**unsigned_root, "root_sha256": stable_hash(unsigned_root)}) + "\n",
        encoding="utf-8",
    )
    return root


def test_only_hash_verified_licensed_overlap_audited_local_source_enters_data_pool(
    tmp_path: Path,
):
    data_root = _public_task(tmp_path)
    approval_getter = _Get()
    approved = _approved_root(data_root, tmp_path, approval_getter)
    getter = _Get()
    receipt = run_catalog_seed(
        data_root=data_root,
        task_id=TASK,
        agent_seed=2,
        run_dir=tmp_path / "run-approved",
        reference_dir=ROOT / "references" / "DataMaster",
        approved_sources_root=approved,
        http_get=getter,
    )
    assert len(receipt["admitted_source_ids"]) == 1
    assert receipt["used_source_ids"] == []
    assert receipt["source_abstention"] is None
    accepted = [row for row in receipt["source_decisions"] if row["decision"] == "accepted"]
    assert accepted == [
        {
            "source_id": receipt["admitted_source_ids"][0],
            "decision": "accepted",
            "license": "cc-by-4.0",
            "overlap_audit_passed": True,
        }
    ]
    data_link = json.loads(Path(receipt["memory"]["data_link_path"]).read_text(encoding="utf-8"))
    assert list(data_link) == ["verified-source"]
    assert Path(data_link["verified-source"]["path"]).resolve() == (
        approved / "verified-source"
    ).resolve()
    assert PRODUCER_IDENTITY in data_link["verified-source"]["init_description"]


def test_catalog_receipt_upgrades_use_only_from_selected_node_marker(tmp_path: Path):
    data_root = _public_task(tmp_path)
    approved = _approved_root(data_root, tmp_path, _Get())
    run_dir = tmp_path / "released-run"
    receipt = run_catalog_seed(
        data_root=data_root,
        task_id=TASK,
        agent_seed=1,
        run_dir=run_dir,
        reference_dir=ROOT / "references" / "DataMaster",
        approved_sources_root=approved,
        http_get=_Get(),
    )
    workspace = run_dir / "workspaces" / TASK
    selected_node_id = "noderedsource1"
    loader = workspace / f"code_{selected_node_id}_dataloader.py"
    loader.write_text(
        "# reviewed typed adapter; deliberately contains no materialization path\n",
        encoding="utf-8",
    )
    approval_manifest = json.loads(
        (approved / "approved_sources.json").read_text(encoding="utf-8")
    )
    approval = approval_manifest["artifacts"][0]
    candidate = approval["candidate"]
    source = (approved / approval["materialized_path"]).resolve()
    csv_path = source / "data.csv"
    marker = {
        "schema_version": 1,
        "producer_identity": SOURCE_USAGE_MARKER_PRODUCER,
        "variant_id": SPOOKY_APPROVED_SOURCE_VARIANT,
        "task_id": TASK,
        "node_id": selected_node_id,
        "selected_loader_sha256": sha256_file(loader),
        "data_link_sha256": receipt["memory"]["data_link_sha256"],
        "status": "applied",
        "rows_added": 1,
        "candidate_id": candidate["candidate_id"],
        "approval_sha256": approval["approval_sha256"],
        "source_content_sha256": candidate["content_sha256"],
        "source_path_sha256": stable_hash(
            {"absolute_materialization_path": str(source)}
        ),
        "source_csv_sha256": sha256_file(csv_path),
        "source_csv_path_sha256": stable_hash(
            {"absolute_source_csv_path": str(csv_path)}
        ),
        "seed_sha256": receipt["seed_sha256"],
        "validation_mutated": False,
        "holdout_mutated": False,
        "test_mutated": False,
        "private_labels_present": False,
    }
    marker["marker_sha256"] = stable_hash(marker)
    marker_root = workspace / SOURCE_USAGE_MARKER_DIRECTORY
    marker_root.mkdir()
    (marker_root / f"{selected_node_id}.json").write_text(
        canonical_json(marker) + "\n", encoding="utf-8"
    )

    # Production redacts raw DataMaster memory before the post-tree audit.  The
    # content-free marker deliberately survives outside memory_tree.
    shutil.rmtree(workspace / "memory_tree")
    usage = finalize_catalog_usage(
        data_root=data_root,
        task_id=TASK,
        agent_seed=1,
        run_dir=run_dir,
        selected_node_id=selected_node_id,
        selected_loader_path=loader,
        approved_sources_root=approved,
    )
    assert usage["used_source_ids"] == receipt["admitted_source_ids"]
    assert usage["usage_marker_present"] is True
    assert usage["usage_marker_rows_added"] == 1
    assert str(source) not in loader.read_text(encoding="utf-8")
    resumed = finalize_catalog_usage(
        data_root=data_root,
        task_id=TASK,
        agent_seed=1,
        run_dir=run_dir,
        selected_node_id=selected_node_id,
        selected_loader_path=loader,
        approved_sources_root=approved,
    )
    assert resumed == usage
    marker["rows_added"] = 2
    (marker_root / f"{selected_node_id}.json").write_text(
        canonical_json(marker) + "\n", encoding="utf-8"
    )
    with pytest.raises(CatalogSeedError, match="marker identity/hash is invalid"):
        finalize_catalog_usage(
            data_root=data_root,
            task_id=TASK,
            agent_seed=1,
            run_dir=run_dir,
            selected_node_id=selected_node_id,
            selected_loader_path=loader,
            approved_sources_root=approved,
        )


def test_literal_approved_path_without_runtime_marker_is_not_source_use(tmp_path: Path):
    data_root = _public_task(tmp_path)
    approved = _approved_root(data_root, tmp_path, _Get())
    run_dir = tmp_path / "released-no-marker"
    receipt = run_catalog_seed(
        data_root=data_root,
        task_id=TASK,
        agent_seed=0,
        run_dir=run_dir,
        reference_dir=ROOT / "references" / "DataMaster",
        approved_sources_root=approved,
        http_get=_Get(),
    )
    workspace = run_dir / "workspaces" / TASK
    selected_node_id = "noderedliteral1"
    loader = workspace / f"code_{selected_node_id}_dataloader.py"
    loader.write_text(
        f"SOURCE_PATH = {str((approved / 'verified-source').resolve())!r}\n",
        encoding="utf-8",
    )
    shutil.rmtree(workspace / "memory_tree")
    usage = finalize_catalog_usage(
        data_root=data_root,
        task_id=TASK,
        agent_seed=0,
        run_dir=run_dir,
        selected_node_id=selected_node_id,
        selected_loader_path=loader,
        approved_sources_root=approved,
    )
    assert receipt["admitted_source_ids"]
    assert usage["used_source_ids"] == []
    assert usage["usage_marker_present"] is False
    assert usage["traces"][0]["detection"] == (
        "verified_self_hashed_selected_node_usage_marker"
    )
