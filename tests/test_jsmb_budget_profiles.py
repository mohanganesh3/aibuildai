from __future__ import annotations

import copy
import hashlib
import json
import stat
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from gateway.budget_forwarder import (  # noqa: E402
    BudgetLedger,
    LedgerError,
    PilotBudgetGuard,
)
from src.jsmb_budget_profiles import (  # noqa: E402
    AGENT_SEEDS,
    CONTEXT_WINDOW_TOKENS,
    DATAMASTER_CONTROL_SMOKE_PROFILE_ID,
    FAMILIES,
    FROZEN_CONFIG_SHA256,
    GLOBAL_MAX_INR,
    MAX_COMPLETION_TOKENS,
    NOMAD_RETRY_AGENT_SEED,
    NOMAD_RETRY_TASK_ID,
    NOMAD_SEED1_DATAMASTER_FAILED_RETRY_PROFILE_ID,
    NOMAD_SEED1_DATAMASTER_FAILED_RUNTIME_PROFILE_ID,
    NOMAD_SEED1_DATAMASTER_INTERRUPTED_PREFLIGHT_PROFILE_ID,
    NOMAD_SEED1_DATAMASTER_LEGACY_PROFILE_ID,
    NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID,
    PILOT_ID,
    SARVAM_MODEL,
    TASK_IDS,
    BudgetProfileConfigError,
    budget_config_sha256,
    budget_profiles,
    build_budget_config,
    canonical_config_bytes,
    legacy_profile_id,
    load_budget_config,
    profile_id,
    validate_budget_config,
    write_budget_config_atomic,
)


def test_exact_frozen_profile_frame_ids_caps_attempts_and_model():
    config = build_budget_config()
    profiles = config["profiles"]
    assert len(profiles) == 8 * 3 * 3 + 4 + 1 == 77
    assert TASK_IDS == (
        "aerial-cactus-identification",
        "denoising-dirty-documents",
        "jigsaw-toxic-comment-classification-challenge",
        "leaf-classification",
        "nomad2018-predict-transparent-conductors",
        "spooky-author-identification",
        "text-normalization-challenge-english-language",
        "text-normalization-challenge-russian-language",
    )
    assert AGENT_SEEDS == (0, 1, 2)
    assert config["pilot_id"] == PILOT_ID
    assert config["global_max_inr"] == "890"
    assert config["unallocated_contingency_inr"] == "30"
    assert config["groups"] == {
        "a_open": {"max_inr": "240"},
        "datamaster": {"max_inr": "500"},
        "priors_valuation": {"max_inr": "120"},
    }

    group_counts = Counter(record["group"] for record in profiles.values())
    assert group_counts == {"a_open": 24, "datamaster": 29, "priors_valuation": 24}
    group_allocations = {
        group: sum(
            (Decimal(record["max_inr"]) for record in profiles.values() if record["group"] == group),
            Decimal("0"),
        )
        for group in group_counts
    }
    assert group_allocations == {
        "a_open": Decimal("240"),
        "datamaster": Decimal("500"),
        "priors_valuation": Decimal("120"),
    }
    assert sum(group_allocations.values(), Decimal("0")) + Decimal(
        config["unallocated_contingency_inr"]
    ) == Decimal(config["global_max_inr"]) == Decimal("890")

    for task_id in TASK_IDS:
        for seed in AGENT_SEEDS:
            expected = {
                "aopen": ("jsmb-aopen-", "a_open", "10", 2),
                "datamaster": ("jsmb-datamaster-", "datamaster", "20", 16),
                "valuation": ("jsmb-valuation-", "priors_valuation", "5", 4),
            }
            for family, (prefix, group, max_inr, attempts) in expected.items():
                legacy_identifier = legacy_profile_id(family, task_id, seed)
                assert legacy_identifier == f"{prefix}{task_id}-seed-{seed}-v1"
                assert profiles[legacy_identifier] == {
                    "group": group,
                    "max_attempts": attempts,
                    "max_inr": max_inr,
                    "max_completion_tokens": 4000,
                    "context_window_tokens": 32000,
                }
                active_identifier = profile_id(family, task_id, seed)
                if (
                    family == "datamaster"
                    and task_id == NOMAD_RETRY_TASK_ID
                    and seed == NOMAD_RETRY_AGENT_SEED
                ):
                    assert legacy_identifier == NOMAD_SEED1_DATAMASTER_LEGACY_PROFILE_ID
                    assert active_identifier == NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID
                else:
                    assert active_identifier == legacy_identifier

    for retry_identifier in (
        NOMAD_SEED1_DATAMASTER_FAILED_RETRY_PROFILE_ID,
        NOMAD_SEED1_DATAMASTER_INTERRUPTED_PREFLIGHT_PROFILE_ID,
        NOMAD_SEED1_DATAMASTER_FAILED_RUNTIME_PROFILE_ID,
        NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID,
    ):
        assert profiles[retry_identifier] == {
            "group": "datamaster",
            "max_attempts": 16,
            "max_inr": "4",
            "max_completion_tokens": 4000,
            "context_window_tokens": 32000,
        }
    assert profiles[DATAMASTER_CONTROL_SMOKE_PROFILE_ID] == {
        "group": "datamaster",
        "max_attempts": 4,
        "max_inr": "4",
        "max_completion_tokens": 4000,
        "context_window_tokens": 32000,
    }

    materialized = budget_profiles(config)
    assert len(materialized) == 77
    assert all(item.model == SARVAM_MODEL for item in materialized)
    assert all(item.context_window_tokens == CONTEXT_WINDOW_TOKENS for item in materialized)
    assert all(item.max_completion_tokens == MAX_COMPLETION_TOKENS for item in materialized)
    assert all(item.max_attempts * item.reservation_nano_inr <= item.max_nano_inr for item in materialized)


def test_canonical_json_and_hash_are_reproducible_and_sensitive_to_drift():
    first = build_budget_config()
    second = build_budget_config()
    assert first == second and first is not second
    encoded = canonical_config_bytes(first)
    assert encoded.endswith(b"\n")
    assert b" " not in encoded
    assert json.loads(encoded) == first
    assert budget_config_sha256(first) == hashlib.sha256(encoded).hexdigest()
    assert budget_config_sha256(first) == FROZEN_CONFIG_SHA256
    assert budget_config_sha256(first) == budget_config_sha256(second)

    changed = copy.deepcopy(first)
    identifier = next(iter(changed["profiles"]))
    changed["profiles"][identifier]["max_attempts"] += 1
    with pytest.raises(BudgetProfileConfigError, match="profile drift"):
        budget_config_sha256(changed)


def test_atomic_writer_round_trips_canonical_bytes_and_does_not_publish_invalid_config(tmp_path: Path):
    destination = tmp_path / "policy" / "jsmb-sarvam.json"
    destination.parent.mkdir()
    destination.write_text("old-bytes", encoding="utf-8")
    digest = write_budget_config_atomic(destination)
    assert destination.read_bytes() == canonical_config_bytes()
    assert digest == hashlib.sha256(destination.read_bytes()).hexdigest()
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert load_budget_config(destination) == build_budget_config()
    assert not list(destination.parent.glob(f".{destination.name}.*"))

    invalid = build_budget_config()
    invalid["global_max_inr"] = "899"
    before = destination.read_bytes()
    with pytest.raises(BudgetProfileConfigError):
        write_budget_config_atomic(destination, invalid)
    assert destination.read_bytes() == before


def test_every_generated_profile_is_accepted_by_pilot_guard_and_temp_ledgers(tmp_path: Path):
    config_path = tmp_path / "jsmb-budget.json"
    expected_hash = write_budget_config_atomic(config_path)
    ledger_dir = tmp_path / "ledgers"
    all_profiles = budget_profiles()
    ledgers = {}
    for frozen in all_profiles:
        ledger = BudgetLedger(ledger_dir / f"{frozen.profile_id}.json", frozen)
        guard = PilotBudgetGuard(config_path, ledger_dir, frozen)
        assert guard.profile.frozen_dict() == frozen.frozen_dict()
        assert guard.config_sha256 == expected_hash
        ledgers[frozen.profile_id] = ledger

    selected = {}
    for family, (prefix, group, _max_inr, _attempts, _group_cap) in FAMILIES.items():
        frozen = next(item for item in all_profiles if item.profile_id.startswith(prefix + "-"))
        guard = PilotBudgetGuard(config_path, ledger_dir, frozen)
        guard.reserve(ledgers[frozen.profile_id], hashlib.sha256(family.encode()).hexdigest())
        selected[group] = guard
    summary = selected["priors_valuation"].summary()
    assert summary["global_max_inr"] == "890.000000000"
    assert summary["unallocated_contingency_inr"] == "30.000000000"
    assert summary["committed_inr"] == "0.576000000"
    assert summary["groups"]["a_open"] == {"committed_inr": "0.192000000", "max_inr": "240.000000000"}
    assert summary["groups"]["datamaster"] == {"committed_inr": "0.192000000", "max_inr": "500.000000000"}
    assert summary["groups"]["priors_valuation"] == {"committed_inr": "0.192000000", "max_inr": "120.000000000"}


def test_nomad_retry_counts_all_interrupted_profiles_without_resetting_ledgers(tmp_path: Path):
    config_path = tmp_path / "jsmb-budget.json"
    write_budget_config_atomic(config_path)
    ledger_dir = tmp_path / "ledgers"
    by_id = {item.profile_id: item for item in budget_profiles()}
    legacy_profile = by_id[NOMAD_SEED1_DATAMASTER_LEGACY_PROFILE_ID]
    failed_retry_profile = by_id[NOMAD_SEED1_DATAMASTER_FAILED_RETRY_PROFILE_ID]
    interrupted_preflight_profile = by_id[
        NOMAD_SEED1_DATAMASTER_INTERRUPTED_PREFLIGHT_PROFILE_ID
    ]
    failed_runtime_profile = by_id[NOMAD_SEED1_DATAMASTER_FAILED_RUNTIME_PROFILE_ID]
    retry_profile = by_id[NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID]

    assert (
        legacy_profile.max_attempts
        == failed_retry_profile.max_attempts
        == interrupted_preflight_profile.max_attempts
        == failed_runtime_profile.max_attempts
        == retry_profile.max_attempts
        == 16
    )
    assert legacy_profile.max_nano_inr == 20_000_000_000
    assert failed_retry_profile.max_nano_inr == 4_000_000_000
    assert interrupted_preflight_profile.max_nano_inr == 4_000_000_000
    assert failed_runtime_profile.max_nano_inr == 4_000_000_000
    assert retry_profile.max_nano_inr == 4_000_000_000
    assert profile_id(
        "datamaster", NOMAD_RETRY_TASK_ID, NOMAD_RETRY_AGENT_SEED
    ) == NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID

    legacy_path = ledger_dir / f"{legacy_profile.profile_id}.json"
    legacy_ledger = BudgetLedger(legacy_path, legacy_profile)
    legacy_guard = PilotBudgetGuard(config_path, ledger_dir, legacy_profile)
    legacy_guard.reserve(legacy_ledger, hashlib.sha256(b"irrevocable-v1-attempt").hexdigest())
    legacy_bytes_after_reservation = legacy_path.read_bytes()

    failed_retry_path = ledger_dir / f"{failed_retry_profile.profile_id}.json"
    failed_retry_ledger = BudgetLedger(failed_retry_path, failed_retry_profile)
    failed_retry_guard = PilotBudgetGuard(config_path, ledger_dir, failed_retry_profile)
    failed_retry_guard.reserve(
        failed_retry_ledger, hashlib.sha256(b"irrevocable-v2-attempt").hexdigest()
    )
    failed_retry_bytes_after_reservation = failed_retry_path.read_bytes()

    interrupted_preflight_path = (
        ledger_dir / f"{interrupted_preflight_profile.profile_id}.json"
    )
    interrupted_preflight_ledger = BudgetLedger(
        interrupted_preflight_path, interrupted_preflight_profile
    )
    interrupted_preflight_guard = PilotBudgetGuard(
        config_path, ledger_dir, interrupted_preflight_profile
    )
    interrupted_preflight_guard.reserve(
        interrupted_preflight_ledger,
        hashlib.sha256(b"irrevocable-v3-attempt").hexdigest(),
    )
    interrupted_preflight_bytes_after_reservation = (
        interrupted_preflight_path.read_bytes()
    )

    failed_runtime_path = ledger_dir / f"{failed_runtime_profile.profile_id}.json"
    failed_runtime_ledger = BudgetLedger(failed_runtime_path, failed_runtime_profile)
    failed_runtime_guard = PilotBudgetGuard(
        config_path, ledger_dir, failed_runtime_profile
    )
    failed_runtime_guard.reserve(
        failed_runtime_ledger,
        hashlib.sha256(b"irrevocable-v4-attempt").hexdigest(),
    )
    failed_runtime_bytes_after_reservation = failed_runtime_path.read_bytes()

    retry_path = ledger_dir / f"{retry_profile.profile_id}.json"
    retry_ledger = BudgetLedger(retry_path, retry_profile)
    retry_guard = PilotBudgetGuard(config_path, ledger_dir, retry_profile)
    assert legacy_guard.profile.profile_id == NOMAD_SEED1_DATAMASTER_LEGACY_PROFILE_ID
    assert (
        failed_retry_guard.profile.profile_id
        == NOMAD_SEED1_DATAMASTER_FAILED_RETRY_PROFILE_ID
    )
    assert retry_guard.profile.profile_id == NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID
    assert legacy_path.read_bytes() == legacy_bytes_after_reservation

    before_retry = retry_guard.summary()
    assert before_retry["committed_inr"] == "0.768000000"
    assert before_retry["groups"]["datamaster"]["committed_inr"] == "0.768000000"
    assert before_retry["profiles"][legacy_profile.profile_id] == "0.192000000"
    assert before_retry["profiles"][failed_retry_profile.profile_id] == "0.192000000"
    assert (
        before_retry["profiles"][interrupted_preflight_profile.profile_id]
        == "0.192000000"
    )
    assert before_retry["profiles"][failed_runtime_profile.profile_id] == "0.192000000"
    assert before_retry["profiles"][retry_profile.profile_id] == "0.000000000"

    retry_guard.reserve(retry_ledger, hashlib.sha256(b"v5-retry-attempt").hexdigest())
    after_retry = retry_guard.summary()
    assert after_retry["committed_inr"] == "0.960000000"
    assert after_retry["groups"]["datamaster"] == {
        "committed_inr": "0.960000000",
        "max_inr": "500.000000000",
    }
    assert after_retry["profiles"][legacy_profile.profile_id] == "0.192000000"
    assert after_retry["profiles"][failed_retry_profile.profile_id] == "0.192000000"
    assert (
        after_retry["profiles"][interrupted_preflight_profile.profile_id]
        == "0.192000000"
    )
    assert after_retry["profiles"][failed_runtime_profile.profile_id] == "0.192000000"
    assert after_retry["profiles"][retry_profile.profile_id] == "0.192000000"
    assert legacy_path.read_bytes() == legacy_bytes_after_reservation
    assert failed_retry_path.read_bytes() == failed_retry_bytes_after_reservation
    assert (
        interrupted_preflight_path.read_bytes()
        == interrupted_preflight_bytes_after_reservation
    )
    assert failed_runtime_path.read_bytes() == failed_runtime_bytes_after_reservation
    assert json.loads(legacy_path.read_text(encoding="utf-8"))["attempts_started"] == 1
    assert (
        json.loads(failed_retry_path.read_text(encoding="utf-8"))["attempts_started"]
        == 1
    )
    assert json.loads(retry_path.read_text(encoding="utf-8"))["attempts_started"] == 1
    assert (
        json.loads(failed_runtime_path.read_text(encoding="utf-8"))["attempts_started"]
        == 1
    )
    assert (
        json.loads(interrupted_preflight_path.read_text(encoding="utf-8"))[
            "attempts_started"
        ]
        == 1
    )


def test_wrong_group_global_sums_and_profile_set_are_rejected_fail_closed():
    wrong_group = build_budget_config()
    wrong_group["groups"]["a_open"]["max_inr"] = "239"
    with pytest.raises(BudgetProfileConfigError, match="allocation mismatch"):
        validate_budget_config(wrong_group)

    wrong_global = build_budget_config()
    wrong_global["global_max_inr"] = "899"
    with pytest.raises(BudgetProfileConfigError, match="hard global cap"):
        validate_budget_config(wrong_global)

    noncanonical_global = build_budget_config()
    noncanonical_global["global_max_inr"] = 890
    with pytest.raises(BudgetProfileConfigError, match="wire values"):
        validate_budget_config(noncanonical_global)

    missing = build_budget_config()
    missing["profiles"].pop(next(iter(missing["profiles"])))
    with pytest.raises(
        BudgetProfileConfigError,
        match="72 original profiles, four immutable Nomad seed-1 retries, and one score-blind control smoke",
    ):
        validate_budget_config(missing)


def test_profile_attempt_token_cap_and_identifier_drift_are_rejected_by_generator_and_guard(tmp_path: Path):
    config = build_budget_config()
    identifier = profile_id("aopen", TASK_IDS[0], 0)
    drifted = copy.deepcopy(config)
    drifted["profiles"][identifier]["max_attempts"] = 3
    with pytest.raises(BudgetProfileConfigError, match="profile drift"):
        validate_budget_config(drifted)

    token_drift = copy.deepcopy(config)
    token_drift["profiles"][identifier]["max_completion_tokens"] = 4001
    with pytest.raises(BudgetProfileConfigError, match="profile drift"):
        validate_budget_config(token_drift)

    with pytest.raises(BudgetProfileConfigError, match="agent_seed"):
        profile_id("aopen", TASK_IDS[0], 3)
    with pytest.raises(BudgetProfileConfigError, match="unknown JSMB task"):
        profile_id("aopen", "replacement-task", 0)
    with pytest.raises(TypeError):
        FAMILIES["aopen"] = FAMILIES["aopen"]

    # Bypass the frozen writer to prove the existing runtime guard independently
    # rejects a mutated allowlist/live-profile pair.
    config_path = tmp_path / "drifted.json"
    config_path.write_text(json.dumps(drifted), encoding="utf-8")
    original_profile = next(item for item in budget_profiles(config) if item.profile_id == identifier)
    with pytest.raises(LedgerError, match="differs"):
        PilotBudgetGuard(config_path, tmp_path / "ledgers", original_profile)
