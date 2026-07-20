from __future__ import annotations

import dataclasses
import json
import stat
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.jsmb_sources import (  # noqa: E402
    PUBLIC_CATALOG_ENDPOINTS,
    SourceAdmissionGate,
    SourceCandidate,
    SourceEvent,
    SourceEventLedger,
    SourceGateError,
    TaskCard,
    canonical_json,
    stable_hash,
)


def hashed(name: str) -> str:
    return stable_hash({"fixture": name})


def task_card(**overrides) -> TaskCard:
    values = {
        "task_id": "youtube-spam",
        "competition_slug": "youtube-spam-competition",
        "modality": "text",
        "label_schema": ("ham", "spam"),
        "languages": ("en",),
        "allowed_catalogs": ("uci", "huggingface"),
        "max_source_bytes": 2_000,
        "total_external_bytes_budget": 3_000,
        "max_admitted_sources": 2,
        "near_duplicate_threshold": 0.85,
        "rules_sha256": hashed("rules"),
        "public_train_features_sha256": hashed("public-train-features"),
        "public_test_features_sha256": hashed("public-test-features"),
    }
    values.update(overrides)
    return TaskCard.create(**values)


def candidate(**overrides) -> SourceCandidate:
    values = {
        "catalog_id": "uci",
        "catalog_record_id": "uci:228",
        "catalog_endpoint": PUBLIC_CATALOG_ENDPOINTS["uci"],
        "source_uri": "https://archive.ics.uci.edu/dataset/228/sms-spam-collection",
        "source_name": "Public SMS message collection",
        "origin_kind": "official_dataset",
        "modality": "text",
        "label_schema": ("ham", "spam"),
        "languages": ("en",),
        "license_id": "cc-by-4.0",
        "estimated_bytes": 1_000,
        "file_names": ("data/train.csv", "metadata.json"),
        "is_competition_rehost": False,
        "contains_solution_files": False,
        "contains_test_label_files": False,
        "exact_overlap_count": 0,
        "near_duplicate_count": 0,
        "near_duplicate_threshold": 0.85,
        "content_sha256": hashed("content"),
        "provenance_sha256": hashed("provenance"),
        "license_text_sha256": hashed("license"),
        "manifest_sha256": hashed("manifest"),
        "overlap_audit_sha256": hashed("overlap-audit"),
    }
    values.update(overrides)
    return SourceCandidate.create(**values)


def test_task_card_is_outcome_blind_content_addressed_and_deeply_immutable():
    card = task_card()
    assert TaskCard.from_dict(card.to_dict()) == card
    assert not {"score", "metric_value", "private_score", "private_labels", "test_labels"} & set(card.to_dict())
    with pytest.raises(dataclasses.FrozenInstanceError):
        card.task_id = "drift"
    with pytest.raises(TypeError):
        card.allowed_catalogs[0] = "zenodo"

    for forbidden in ("private_score", "private_labels", "test_labels", "metric_value"):
        malicious = card.to_dict()
        malicious[forbidden] = [1, 0]
        with pytest.raises(SourceGateError, match="outcome/private-label"):
            TaskCard.from_dict(malicious)
    with pytest.raises(SourceGateError, match="non-allowlisted"):
        task_card(allowed_catalogs=("untrusted-web-search",))


def test_admitted_used_chain_is_hash_complete_tamper_evident_and_idempotent(tmp_path: Path):
    card = task_card()
    source = candidate()
    ledger_path = tmp_path / "source-events.jsonl"
    ledger = SourceEventLedger(ledger_path, card)
    gate = SourceAdmissionGate(card)
    admitted = gate.evaluate(source, ledger)
    assert admitted.decision == "admitted"
    assert [event.decision for event in ledger.events()] == ["discovered", "admitted"]
    assert dict(admitted.evidence) == {
        "candidate_sha256": source.candidate_id.split("_", 1)[1],
        "content_sha256": source.content_sha256,
        "license_sha256": source.license_text_sha256,
        "manifest_sha256": source.manifest_sha256,
        "overlap_audit_sha256": source.overlap_audit_sha256,
        "provenance_sha256": source.provenance_sha256,
    }
    used = gate.mark_used(source, ledger, materialization_sha256=hashed("materialization"))
    assert used.decision == "used"
    assert [event.decision for event in ledger.events()] == ["discovered", "admitted", "used"]
    assert stat.S_IMODE(ledger_path.stat().st_mode) == 0o600

    before = ledger_path.read_bytes()
    root = ledger.root_hash
    resumed = SourceEventLedger(ledger_path, card)
    assert resumed.root_hash == root
    assert gate.evaluate(source, resumed) == used
    assert gate.mark_used(source, resumed, materialization_sha256=hashed("materialization")) == used
    assert ledger_path.read_bytes() == before
    with pytest.raises(SourceGateError, match="used decision drifted"):
        gate.mark_used(source, resumed, materialization_sha256=hashed("changed-materialization"))


def test_resume_after_discovery_only_completes_without_duplicate_event(tmp_path: Path):
    card = task_card()
    source = candidate()
    ledger = SourceEventLedger(tmp_path / "discovery-crash.jsonl", card)
    evidence = {
        "candidate_sha256": source.candidate_id.split("_", 1)[1],
        "content_sha256": source.content_sha256,
        "provenance_sha256": source.provenance_sha256,
        "license_sha256": source.license_text_sha256,
        "manifest_sha256": source.manifest_sha256,
        "overlap_audit_sha256": source.overlap_audit_sha256,
    }
    ledger.append(
        SourceEvent.create(
            task_card_id=card.card_id,
            candidate_id=source.candidate_id,
            decision="discovered",
            reason_codes=("catalog_recorded",),
            evidence=evidence,
            source_bytes=source.estimated_bytes,
            detail="Public catalog metadata was recorded without outcome access.",
        )
    )
    before_lines = len(ledger.events())
    assert before_lines == 1
    assert SourceAdmissionGate(card).evaluate(source, ledger).decision == "admitted"
    assert [event.decision for event in ledger.events()] == ["discovered", "admitted"]


@pytest.mark.parametrize(
    ("overrides", "expected_reason"),
    [
        ({"is_competition_rehost": True}, "competition_rehost"),
        ({"origin_kind": "competition_rehost"}, "competition_rehost"),
        ({"source_name": "youtube-spam-competition mirrored data"}, "competition_rehost"),
        ({"source_name": "Unofficial Kaggle mirror"}, "competition_rehost"),
        ({"file_names": ("data.csv", "private_labels.csv")}, "solution_or_test_labels"),
        ({"contains_solution_files": True}, "solution_or_test_labels"),
        ({"contains_test_label_files": True}, "solution_or_test_labels"),
        ({"modality": "tabular"}, "modality_incompatible"),
        ({"label_schema": ("negative", "positive")}, "label_schema_incompatible"),
        ({"languages": ("ru",)}, "language_incompatible"),
        ({"license_id": None}, "license_unclear"),
        ({"license_id": "cc-by-nc-4.0"}, "license_disallowed"),
        ({"content_sha256": None}, "content_hash_missing"),
        ({"provenance_sha256": None}, "provenance_hash_missing"),
        ({"license_text_sha256": None}, "license_hash_missing"),
        ({"manifest_sha256": None}, "manifest_hash_missing"),
        ({"overlap_audit_sha256": None}, "overlap_audit_missing"),
        ({"near_duplicate_threshold": 0.9}, "overlap_threshold_mismatch"),
        ({"exact_overlap_count": 1}, "exact_overlap"),
        ({"near_duplicate_count": 1}, "near_duplicate_overlap"),
        ({"estimated_bytes": 2_001}, "source_size_exceeded"),
        (
            {
                "catalog_endpoint": "https://evil.example/api/datasets",
                "source_uri": "https://evil.example/dataset/228",
            },
            "catalog_endpoint_mismatch",
        ),
        (
            {
                "catalog_id": "zenodo",
                "catalog_endpoint": PUBLIC_CATALOG_ENDPOINTS["zenodo"],
                "source_uri": "https://zenodo.org/records/123",
            },
            "catalog_not_allowed",
        ),
    ],
)
def test_every_frozen_rejection_gate_emits_discovered_then_rejected(
    tmp_path: Path,
    overrides,
    expected_reason: str,
):
    card = task_card()
    source = candidate(**overrides)
    ledger = SourceEventLedger(tmp_path / f"{expected_reason}-{source.candidate_id}.jsonl", card)
    event = SourceAdmissionGate(card).evaluate(source, ledger)
    assert event.decision == "rejected"
    assert expected_reason in event.reason_codes
    assert [item.decision for item in ledger.events()] == ["discovered", "rejected"]


def test_source_count_and_total_byte_budget_are_recovered_from_admitted_events(tmp_path: Path):
    card = task_card(max_source_bytes=1_000, total_external_bytes_budget=1_500, max_admitted_sources=1)
    gate = SourceAdmissionGate(card)
    ledger = SourceEventLedger(tmp_path / "budget.jsonl", card)
    first = candidate(estimated_bytes=1_000)
    assert gate.evaluate(first, ledger).decision == "admitted"
    second = candidate(
        catalog_record_id="uci:228-revision-2",
        estimated_bytes=700,
        content_sha256=hashed("content-2"),
        manifest_sha256=hashed("manifest-2"),
    )
    rejected = gate.evaluate(second, ledger)
    assert rejected.decision == "rejected"
    assert {"source_count_exceeded", "external_budget_exceeded"}.issubset(rejected.reason_codes)

    resumed = SourceEventLedger(tmp_path / "budget.jsonl", card)
    third = candidate(
        catalog_record_id="uci:228-revision-3",
        estimated_bytes=500,
        content_sha256=hashed("content-3"),
        manifest_sha256=hashed("manifest-3"),
    )
    assert "source_count_exceeded" in gate.evaluate(third, resumed).reason_codes


def test_ledger_rechecks_admission_budget_inside_exclusive_append(tmp_path: Path):
    card = task_card(max_source_bytes=1_000, total_external_bytes_budget=1_500, max_admitted_sources=1)
    gate = SourceAdmissionGate(card)
    ledger = SourceEventLedger(tmp_path / "atomic-budget.jsonl", card)
    assert gate.evaluate(candidate(estimated_bytes=1_000), ledger).decision == "admitted"
    second = candidate(
        catalog_record_id="uci:atomic-race",
        estimated_bytes=500,
        content_sha256=hashed("atomic-content"),
        manifest_sha256=hashed("atomic-manifest"),
    )
    evidence = {
        "candidate_sha256": second.candidate_id.split("_", 1)[1],
        "content_sha256": second.content_sha256,
        "provenance_sha256": second.provenance_sha256,
        "license_sha256": second.license_text_sha256,
        "manifest_sha256": second.manifest_sha256,
        "overlap_audit_sha256": second.overlap_audit_sha256,
    }
    ledger.append(
        SourceEvent.create(
            task_card_id=card.card_id,
            candidate_id=second.candidate_id,
            decision="discovered",
            reason_codes=("catalog_recorded",),
            evidence=evidence,
            source_bytes=second.estimated_bytes,
            detail="Public catalog metadata was recorded without outcome access.",
        )
    )
    with pytest.raises(SourceGateError, match="source-count budget"):
        ledger.append(
            SourceEvent.create(
                task_card_id=card.card_id,
                candidate_id=second.candidate_id,
                decision="admitted",
                reason_codes=("all_gates_passed",),
                evidence=evidence,
                source_bytes=second.estimated_bytes,
                detail="Candidate passed all frozen legal, compatibility, overlap, and resource gates.",
            )
        )
    assert ledger.state_for(second.candidate_id) == "discovered"


def test_catalog_failure_rejection_and_explicit_abstention_are_immutable(tmp_path: Path):
    card = task_card()
    gate = SourceAdmissionGate(card)
    ledger = SourceEventLedger(tmp_path / "abstain.jsonl", card)
    failed = gate.record_failure(
        ledger,
        catalog_id="huggingface",
        failure_code="catalog_parse_failed",
        detail="Catalog response did not match its pinned public schema.",
        failure_evidence_sha256=hashed("catalog-failure"),
    )
    assert failed.decision == "failed"
    assert gate.record_failure(
        ledger,
        catalog_id="huggingface",
        failure_code="catalog_parse_failed",
        detail="Catalog response did not match its pinned public schema.",
        failure_evidence_sha256=hashed("catalog-failure"),
    ) == failed

    rejected_source = candidate(license_id=None)
    assert gate.evaluate(rejected_source, ledger).decision == "rejected"
    abstained = gate.abstain(
        ledger,
        reason_code="all_candidates_rejected",
        detail="No candidate survived every frozen source gate.",
    )
    assert abstained.decision == "abstained"
    assert gate.abstain(
        ledger,
        reason_code="all_candidates_rejected",
        detail="No candidate survived every frozen source gate.",
    ) == abstained
    assert [event.decision for event in ledger.events()] == ["failed", "discovered", "rejected", "abstained"]
    with pytest.raises(SourceGateError, match="terminal abstention"):
        gate.evaluate(candidate(catalog_record_id="uci:new", content_sha256=hashed("new")), ledger)

    admitted_ledger = SourceEventLedger(tmp_path / "admitted.jsonl", card)
    assert gate.evaluate(candidate(), admitted_ledger).decision == "admitted"
    with pytest.raises(SourceGateError, match="cannot abstain"):
        gate.abstain(admitted_ledger, reason_code="no_eligible_sources", detail="No source selected.")


def test_malicious_outcome_private_label_secret_and_url_fixtures_never_enter_ledger(tmp_path: Path):
    card = task_card()
    source = candidate()
    for forbidden, payload in (
        ("private_score", 0.99),
        ("score", 1.0),
        ("private_labels", [0, 1]),
        ("test_labels", [1, 0]),
        ("ground_truth", [0, 1]),
    ):
        malicious = source.to_dict()
        malicious[forbidden] = payload
        with pytest.raises(SourceGateError, match="outcome/private-label"):
            SourceCandidate.from_dict(malicious)

    ledger_path = tmp_path / "malicious.jsonl"
    ledger = SourceEventLedger(ledger_path, card)
    gate = SourceAdmissionGate(card)
    with pytest.raises(SourceGateError, match="outcome/private-label"):
        gate.record_failure(
            ledger,
            catalog_id="uci",
            failure_code="catalog_parse_failed",
            detail="private_score=0.99",
            failure_evidence_sha256=hashed("malicious-detail"),
        )
    with pytest.raises(SourceGateError, match="credential-shaped"):
        gate.abstain(
            ledger,
            reason_code="legal_uncertainty",
            detail="credential sk_" + "x" * 24,
        )
    with pytest.raises(SourceGateError, match="credentials"):
        candidate(
            catalog_endpoint="https://user:password@archive.ics.uci.edu/api/datasets",
            source_uri="https://archive.ics.uci.edu/dataset/228",
        )
    with pytest.raises(SourceGateError, match="credential"):
        candidate(
            source_uri="https://archive.ics.uci.edu/dataset/228?access_token=not-public-credential",
        )
    assert not ledger_path.exists()

    rejected = candidate(file_names=("data.csv", "sample_submission.csv", "test_labels.parquet"))
    event = gate.evaluate(rejected, ledger)
    assert event.decision == "rejected"
    raw = ledger_path.read_text(encoding="utf-8")
    assert "private_score" not in raw
    assert "private_labels" not in raw
    assert "test_labels.parquet" not in raw

    malicious_event = event.to_dict()
    malicious_event["score"] = 1.0
    with pytest.raises(SourceGateError, match="outcome/private-label"):
        SourceEvent.from_dict(malicious_event)


def test_illegal_transition_and_prior_byte_tampering_are_rejected(tmp_path: Path):
    card = task_card()
    source = candidate()
    gate = SourceAdmissionGate(card)
    path = tmp_path / "tamper.jsonl"
    ledger = SourceEventLedger(path, card)
    with pytest.raises(SourceGateError, match="only after admission"):
        gate.mark_used(source, ledger, materialization_sha256=hashed("not-admitted"))
    gate.evaluate(source, ledger)

    first_line, *rest = path.read_text(encoding="utf-8").splitlines()
    envelope = json.loads(first_line)
    envelope["event"]["detail"] = "Catalog metadata was maliciously altered."
    path.write_text(canonical_json(envelope) + "\n" + "\n".join(rest) + "\n", encoding="utf-8")
    with pytest.raises(SourceGateError, match="invalid source-event hash"):
        SourceEventLedger(path, card)

    partial = tmp_path / "partial.jsonl"
    partial.write_text("{}", encoding="utf-8")
    with pytest.raises(SourceGateError, match="partial line"):
        SourceEventLedger(partial, card)
