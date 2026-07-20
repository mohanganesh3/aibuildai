from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import stat
from pathlib import Path

import pytest

from src.jsmb_aopen import (
    TaskContext,
    build_designer_request,
    build_manager_request,
    deterministic_designer_payload,
    deterministic_manager_payload,
    parse_manager_response,
    sha256_json,
)
from src.jsmb_budget_profiles import (
    DATAMASTER_CONTROL_SMOKE_PROFILE_ID,
    NOMAD_SEED1_DATAMASTER_FAILED_RETRY_PROFILE_ID,
    NOMAD_SEED1_DATAMASTER_FAILED_RUNTIME_PROFILE_ID,
    NOMAD_SEED1_DATAMASTER_INTERRUPTED_PREFLIGHT_PROFILE_ID,
    NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID,
    build_budget_config,
    profile_id,
)
from src.jsmb_planner_cache_migration import (
    MIGRATION_VERSION,
    MigrationSpec,
    PlannerCacheMigrationError,
    migrate_planner_cache,
)
from src.jsmb_track_a import ARMS
from src.jsmb_track_a_production import (
    MemoizingPlannerTransport,
    _block_evidence_root,
)


TASK = "spooky-author-identification"
SEED = 0
SOURCE_ID = "jsmb-test-source-v1"
DESTINATION_ID = "jsmb-test-destination-v2"
HASH_B = "b" * 64
HASH_C = "c" * 64


def _canonical(value) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value))
    path.chmod(0o600)


class _Delegate:
    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls = 0

    def complete(self, _request):
        response = self.responses[self.calls]
        self.calls += 1
        return response

    def usage_summary(self):
        return {"input_tokens": 1.0, "output_tokens": 1.0, "inr": 0.01}


def _context() -> TaskContext:
    return TaskContext(
        task_id=TASK,
        modality_family="text_classification",
        target_kind="classification",
        metric="multiclass_log_loss",
        metric_direction="minimize",
        max_threads=8,
    )


def _campaign(campaign_id: str, budget_config_sha256: str) -> dict:
    return {
        "schema_version": 1,
        "campaign_id": campaign_id,
        "planner_mode": "manager_designer",
        "private_data_on_gpu": False,
        "tasks": [TASK],
        "agent_seeds": [SEED],
        "producer_identity": {
            "implementation": "A-open",
            "official_product": False,
        },
        "budget_config_sha256": budget_config_sha256,
        "task_hashes": {
            TASK: {
                "public_split_sha256": HASH_B,
                "rules_sha256": HASH_C,
            }
        },
        "threads_per_process": 8,
    }


def _block() -> dict:
    return {
        "schema_version": 1,
        "campaign_id": SOURCE_ID,
        "task_id": TASK,
        "agent_seed": SEED,
        "aopen_profile_id": profile_id("aopen", TASK, SEED),
        "planner_paid_call_ceiling": 2,
        "private_data_on_gpu": False,
        "threads": 8,
        "task_hashes": {
            "public_split_sha256": HASH_B,
            "rules_sha256": HASH_C,
        },
    }


def _write_failed_evidence(block_root: Path, block: dict, *, failed: bool) -> dict:
    _write(block_root / "campaign_block.json", block)
    for name in (
        "invocation.json",
        "execution_order.json",
        "observations.jsonl",
        "closed_runs.jsonl",
    ):
        _write(block_root / name, {})
    for arm in ARMS:
        arm_root = block_root / "arms" / arm
        artifact = arm_root / "closed" / "submission.csv"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"id,value\nte0,1\n")
        artifact_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
        _write(
            arm_root / "closure.json",
            {
                "artifact_relative": "closed/submission.csv",
                "artifact_sha256": artifact_hash,
            },
        )
    evidence_root = _block_evidence_root(block_root)
    receipt = {
        **block,
        "status": "failed" if failed else "complete",
        "successful_arms": ["B0"],
        "failed_arms": [arm for arm in ARMS if arm != "B0"],
        "block_evidence_root": evidence_root,
    }
    receipt["receipt_sha256"] = sha256_json(receipt)
    _write(block_root / "campaign_receipt.json", receipt)
    return receipt


def _write_cache(source: Path, *, include_designer: bool) -> None:
    context = _context()
    manager_response = deterministic_manager_payload(context, SEED)
    manager = parse_manager_response(
        manager_response, expected_task=context, expected_seed=SEED
    )
    designer_response = deterministic_designer_payload(context, manager)
    delegate = _Delegate((manager_response, designer_response))
    transport = MemoizingPlannerTransport(
        delegate,
        cache_dir=source / "planning_cache" / TASK / f"agent-seed-{SEED}",
        task_id=TASK,
        agent_seed=SEED,
        frozen_profile_id=profile_id("aopen", TASK, SEED),
    )
    transport.complete(build_manager_request(context, SEED))
    if include_designer:
        transport.complete(build_designer_request(context, manager, SEED))
    cache_root = source / "planning_cache" / TASK / f"agent-seed-{SEED}"
    cache_root.chmod(0o700)
    for stage in ("manager", "designer"):
        stage_root = cache_root / stage
        if stage_root.exists():
            stage_root.chmod(0o700)


def _fixture(
    tmp_path: Path,
    *,
    include_designer: bool = True,
    failed: bool = True,
    source_budget_config: dict | None = None,
    destination_budget_config: dict | None = None,
) -> tuple[MigrationSpec, Path, Path, dict]:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir(parents=True)
    destination.mkdir(parents=True)
    if source_budget_config is None:
        source_budget_config = build_budget_config()
    if destination_budget_config is None:
        destination_budget_config = copy.deepcopy(source_budget_config)
    source_budget_path = source / "budget_config.json"
    destination_budget_path = destination / "budget_config.json"
    _write(source_budget_path, source_budget_config)
    _write(destination_budget_path, destination_budget_config)
    source_budget_sha = hashlib.sha256(source_budget_path.read_bytes()).hexdigest()
    destination_budget_sha = hashlib.sha256(
        destination_budget_path.read_bytes()
    ).hexdigest()
    source_campaign = _campaign(SOURCE_ID, source_budget_sha)
    destination_campaign = _campaign(DESTINATION_ID, destination_budget_sha)
    _write(source / "campaign.json", source_campaign)
    _write(destination / "campaign.json", destination_campaign)
    block = _block()
    block_root = source / TASK / f"agent-seed-{SEED}"
    receipt = _write_failed_evidence(block_root, block, failed=failed)
    _write_cache(source, include_designer=include_designer)
    spec = MigrationSpec(
        source_campaign_root=source,
        destination_campaign_root=destination,
        source_budget_config_path=source_budget_path,
        destination_budget_config_path=destination_budget_path,
        task_id=TASK,
        agent_seed=SEED,
        destination_campaign_id=DESTINATION_ID,
        expected_source_campaign_sha256=sha256_json(source_campaign),
        expected_source_block_sha256=sha256_json(block),
        expected_source_receipt_sha256=receipt["receipt_sha256"],
        expected_source_evidence_root=receipt["block_evidence_root"],
        expected_destination_campaign_sha256=sha256_json(destination_campaign),
        expected_source_budget_config_file_sha256=source_budget_sha,
        expected_destination_budget_config_file_sha256=destination_budget_sha,
    )
    return spec, source, destination, receipt


def _pre_and_post_retry_budget_configs() -> tuple[dict, dict]:
    destination = build_budget_config()
    source = copy.deepcopy(destination)
    source["pilot_id"] = "jsmb-8-sarvam-v1"
    source["profiles"].pop(NOMAD_SEED1_DATAMASTER_FAILED_RETRY_PROFILE_ID)
    source["profiles"].pop(NOMAD_SEED1_DATAMASTER_INTERRUPTED_PREFLIGHT_PROFILE_ID)
    source["profiles"].pop(NOMAD_SEED1_DATAMASTER_FAILED_RUNTIME_PROFILE_ID)
    source["profiles"].pop(NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID)
    source["profiles"].pop(DATAMASTER_CONTROL_SMOKE_PROFILE_ID)
    source["groups"]["datamaster"]["max_inr"] = "480"
    source["unallocated_contingency_inr"] = "50"
    return source, destination


def _seed_root(root: Path) -> Path:
    return root / "planning_cache" / TASK / f"agent-seed-{SEED}"


def test_migration_is_byte_exact_exclusive_and_receipt_is_outcome_free(
    tmp_path: Path,
) -> None:
    spec, source, destination, _ = _fixture(tmp_path)
    result = migrate_planner_cache(spec)
    assert result.copied_stages == ("manager", "designer")
    assert result.receipt_path == _seed_root(destination) / "migration_receipt.json"

    for stage in result.copied_stages:
        source_file = next((_seed_root(source) / stage).glob("*.json"))
        destination_file = next((_seed_root(destination) / stage).glob("*.json"))
        assert destination_file.read_bytes() == source_file.read_bytes()
        assert stat.S_IMODE(destination_file.stat().st_mode) == 0o400

    migration_receipt = json.loads(result.receipt_path.read_text(encoding="utf-8"))
    assert migration_receipt["migration_version"] == MIGRATION_VERSION
    assert migration_receipt["budget_config_compatibility"] == (
        "identical_budget_config"
    )
    assert migration_receipt["source_budget_config_file_sha256"] == (
        spec.expected_source_budget_config_file_sha256
    )
    assert migration_receipt["destination_budget_config_file_sha256"] == (
        spec.expected_destination_budget_config_file_sha256
    )
    expected_profile_hash = hashlib.sha256(
        _canonical(build_budget_config()["profiles"][profile_id("aopen", TASK, SEED)])
    ).hexdigest()
    assert migration_receipt["source_aopen_profile_record_sha256"] == (
        expected_profile_hash
    )
    assert migration_receipt["destination_aopen_profile_record_sha256"] == (
        expected_profile_hash
    )
    assert migration_receipt["source_campaign_content_sha256"] == (
        spec.expected_source_campaign_sha256
    )
    assert migration_receipt["source_block_content_sha256"] == (
        spec.expected_source_block_sha256
    )
    assert migration_receipt["source_failed_receipt_content_sha256"] == (
        spec.expected_source_receipt_sha256
    )
    assert migration_receipt["source_block_evidence_root"] == (
        spec.expected_source_evidence_root
    )
    assert migration_receipt["destination_campaign_id"] == DESTINATION_ID
    assert migration_receipt["copied_files_root_sha256"] == (
        result.copied_files_root_sha256
    )
    forbidden = {
        "status",
        "successful_arms",
        "failed_arms",
        "metric",
        "metric_value",
        "score",
        "public_score",
        "private_score",
        "outcome",
    }

    def keys(value):
        if isinstance(value, dict):
            for key, child in value.items():
                yield key
                yield from keys(child)
        elif isinstance(value, list):
            for child in value:
                yield from keys(child)

    assert forbidden.isdisjoint(set(keys(migration_receipt)))
    assert not (destination / TASK).exists(), "source block evidence was copied"

    before = {
        path.relative_to(destination): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    with pytest.raises(PlannerCacheMigrationError, match="already contains"):
        migrate_planner_cache(spec)
    after = {
        path.relative_to(destination): path.read_bytes()
        for path in destination.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_unrelated_datamaster_budget_amendment_preserves_aopen_cache_eligibility(
    tmp_path: Path,
) -> None:
    source_budget, destination_budget = _pre_and_post_retry_budget_configs()
    spec, _, destination, _ = _fixture(
        tmp_path,
        source_budget_config=source_budget,
        destination_budget_config=destination_budget,
    )
    assert spec.expected_source_budget_config_file_sha256 != (
        spec.expected_destination_budget_config_file_sha256
    )

    result = migrate_planner_cache(spec)

    receipt = json.loads(result.receipt_path.read_text(encoding="utf-8"))
    assert receipt["budget_config_compatibility"] == "identical_aopen_profile"
    assert receipt["source_budget_pilot_id"] == "jsmb-8-sarvam-v1"
    assert receipt["destination_budget_pilot_id"] == "jsmb-8-sarvam-v7"
    assert receipt["source_aopen_profile_record_sha256"] == (
        receipt["destination_aopen_profile_record_sha256"]
    )
    assert (_seed_root(destination) / "manager").is_dir()


def test_aopen_budget_profile_drift_is_rejected(tmp_path: Path) -> None:
    source_budget = build_budget_config()
    destination_budget = copy.deepcopy(source_budget)
    active_profile = profile_id("aopen", TASK, SEED)
    destination_budget["profiles"][active_profile]["max_attempts"] = 3
    spec, _, destination, _ = _fixture(
        tmp_path,
        source_budget_config=source_budget,
        destination_budget_config=destination_budget,
    )

    with pytest.raises(PlannerCacheMigrationError, match="A-open profile drifted"):
        migrate_planner_cache(spec)
    assert not _seed_root(destination).exists()


def test_manager_only_failed_call_is_valid_but_designer_is_never_invented(
    tmp_path: Path,
) -> None:
    spec, source, destination, _ = _fixture(tmp_path, include_designer=False)
    result = migrate_planner_cache(spec)
    assert result.copied_stages == ("manager",)
    assert (_seed_root(destination) / "manager").is_dir()
    assert not (_seed_root(destination) / "designer").exists()
    source_file = next((_seed_root(source) / "manager").glob("*.json"))
    destination_file = next((_seed_root(destination) / "manager").glob("*.json"))
    assert source_file.read_bytes() == destination_file.read_bytes()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("profile_id", "not-the-frozen-profile", "identity/content"),
        ("task_id", "leaf-classification", "identity/content"),
        ("response_sha256", "0" * 64, "identity/content"),
    ),
)
def test_tampered_cache_identity_or_content_fails_before_destination_write(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    spec, source, destination, _ = _fixture(tmp_path)
    manager_path = next((_seed_root(source) / "manager").glob("*.json"))
    record = json.loads(manager_path.read_text(encoding="utf-8"))
    record[field] = value
    unsigned = dict(record)
    unsigned.pop("record_sha256")
    record["record_sha256"] = sha256_json(unsigned)
    manager_path.chmod(0o600)
    _write(manager_path, record)
    with pytest.raises(PlannerCacheMigrationError, match=message):
        migrate_planner_cache(spec)
    assert not _seed_root(destination).exists()


def test_source_evidence_drift_and_nonfailed_source_are_rejected(
    tmp_path: Path,
) -> None:
    spec, source, destination, _ = _fixture(tmp_path / "drift")
    artifact = (
        source
        / TASK
        / f"agent-seed-{SEED}"
        / "arms"
        / "B0"
        / "closed"
        / "submission.csv"
    )
    artifact.write_bytes(b"id,value\nte0,0\n")
    with pytest.raises(PlannerCacheMigrationError, match="evidence"):
        migrate_planner_cache(spec)
    assert not _seed_root(destination).exists()

    complete_spec, _, complete_destination, _ = _fixture(
        tmp_path / "complete", failed=False
    )
    with pytest.raises(PlannerCacheMigrationError, match="not a terminal failed"):
        migrate_planner_cache(complete_spec)
    assert not _seed_root(complete_destination).exists()


def test_cache_with_public_or_private_outcome_field_is_never_migrated(
    tmp_path: Path,
) -> None:
    spec, source, destination, _ = _fixture(tmp_path)
    manager_path = next((_seed_root(source) / "manager").glob("*.json"))
    record = json.loads(manager_path.read_text(encoding="utf-8"))
    record["response"]["public_score"] = 0.99
    record["response_sha256"] = sha256_json(record["response"])
    unsigned = dict(record)
    unsigned.pop("record_sha256")
    record["record_sha256"] = sha256_json(unsigned)
    manager_path.chmod(0o600)
    _write(manager_path, record)
    with pytest.raises(PlannerCacheMigrationError, match="forbidden content"):
        migrate_planner_cache(spec)
    assert not _seed_root(destination).exists()


def test_hash_pins_destination_freshness_and_symlinks_fail_closed(
    tmp_path: Path,
) -> None:
    spec, source, destination, _ = _fixture(tmp_path / "pins")
    wrong = dataclasses.replace(spec, expected_source_campaign_sha256="0" * 64)
    with pytest.raises(PlannerCacheMigrationError, match="source campaign content"):
        migrate_planner_cache(wrong)
    assert not _seed_root(destination).exists()

    collision_spec, _, collision_destination, _ = _fixture(tmp_path / "collision")
    collision = _seed_root(collision_destination)
    collision.mkdir(parents=True)
    (collision / "do-not-overwrite").write_text("owned", encoding="utf-8")
    with pytest.raises(PlannerCacheMigrationError, match="already contains"):
        migrate_planner_cache(collision_spec)
    assert (collision / "do-not-overwrite").read_text(encoding="utf-8") == "owned"

    symlink_spec, symlink_source, symlink_destination, _ = _fixture(
        tmp_path / "symlink"
    )
    manager_root = _seed_root(symlink_source) / "manager"
    target = tmp_path / "external-manager"
    manager_root.rename(target)
    manager_root.symlink_to(target, target_is_directory=True)
    with pytest.raises(PlannerCacheMigrationError, match="real directory|symlink|unsafe"):
        migrate_planner_cache(symlink_spec)
    assert not _seed_root(symlink_destination).exists()


def test_budget_configs_must_be_present_canonical_real_and_explicitly_pinned(
    tmp_path: Path,
) -> None:
    missing_spec, _, missing_destination, _ = _fixture(tmp_path / "missing")
    missing_spec = dataclasses.replace(
        missing_spec,
        source_budget_config_path=tmp_path / "does-not-exist.json",
    )
    with pytest.raises(PlannerCacheMigrationError, match="missing or unsafe"):
        migrate_planner_cache(missing_spec)
    assert not _seed_root(missing_destination).exists()

    pin_spec, _, pin_destination, _ = _fixture(tmp_path / "unpinned")
    pin_spec = dataclasses.replace(
        pin_spec,
        expected_source_budget_config_file_sha256="0" * 64,
    )
    with pytest.raises(PlannerCacheMigrationError, match="differs from its file pin"):
        migrate_planner_cache(pin_spec)
    assert not _seed_root(pin_destination).exists()

    binding_spec, binding_source, binding_destination, _ = _fixture(
        tmp_path / "campaign-binding"
    )
    campaign_path = binding_source / "campaign.json"
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    campaign["budget_config_sha256"] = "0" * 64
    _write(campaign_path, campaign)
    binding_spec = dataclasses.replace(
        binding_spec,
        expected_source_campaign_sha256=sha256_json(campaign),
    )
    with pytest.raises(PlannerCacheMigrationError, match="campaign binding"):
        migrate_planner_cache(binding_spec)
    assert not _seed_root(binding_destination).exists()

    canonical_spec, _, canonical_destination, _ = _fixture(
        tmp_path / "noncanonical"
    )
    config = json.loads(
        canonical_spec.source_budget_config_path.read_text(encoding="utf-8")
    )
    canonical_spec.source_budget_config_path.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    canonical_spec.source_budget_config_path.chmod(0o600)
    with pytest.raises(PlannerCacheMigrationError, match="not canonical JSON"):
        migrate_planner_cache(canonical_spec)
    assert not _seed_root(canonical_destination).exists()

    symlink_spec, _, symlink_destination, _ = _fixture(tmp_path / "config-symlink")
    source_config = symlink_spec.source_budget_config_path
    target = tmp_path / "external-budget-config.json"
    source_config.rename(target)
    source_config.symlink_to(target)
    with pytest.raises(PlannerCacheMigrationError, match="unsafe|symlink"):
        migrate_planner_cache(symlink_spec)
    assert not _seed_root(symlink_destination).exists()
