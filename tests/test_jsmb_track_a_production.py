from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

import src.jsmb_track_a_production as track_a_production
from src.jsmb_aopen import (
    TaskContext,
    build_designer_request,
    build_manager_request,
    deterministic_designer_payload,
    deterministic_manager_payload,
    parse_manager_response,
)
from src.jsmb_budget_profiles import AGENT_SEEDS, TASK_IDS, profile_id
from src.jsmb_datamaster import DataMasterRunSpec
from src.jsmb_physical import OUTPUT_DOMAIN_ADAPTER_ID
from src.jsmb_track_a import ARM_ORDER_SALT, ARMS, TrackABlockResult
from src.jsmb_track_a_production import (
    BlockStatus,
    CampaignConfig,
    CampaignError,
    CampaignResumeError,
    DataMasterProtocolControlError,
    GatewayLeaseError,
    MemoizingPlannerTransport,
    MeteredDataMasterRunner,
    PlannerCacheError,
    bind_cli_runtime_snapshot,
    campaign_blocks,
    campaign_status,
    deterministic_randomization_seed,
    deterministic_training_seed,
    run_production_block,
    run_worker,
    task_output_domain_adapter,
    validate_gateway_lease,
    worker_blocks,
)


ROOT = Path(__file__).parents[1]
TASK = "spooky-author-identification"


def _write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _spooky_public(data_root: Path) -> None:
    public = data_root / TASK / "prepared" / "public"
    public.mkdir(parents=True, exist_ok=True)
    (public / "description.md").write_text("# public fixture\n", encoding="utf-8")
    _write_csv(
        public / "train.csv",
        ("id", "text", "author"),
        (
            ("tr0", "raven chamber", "EAP"),
            ("tr1", "eldritch sea", "HPL"),
            ("tr2", "castle storm", "MWS"),
            ("tr3", "midnight raven", "EAP"),
            ("tr4", "ancient ocean", "HPL"),
            ("tr5", "creature castle", "MWS"),
        ),
    )
    _write_csv(public / "test.csv", ("id", "text"), (("te0", "raven"),))
    _write_csv(
        public / "sample_submission.csv",
        ("id", "EAP", "HPL", "MWS"),
        (("te0", 1 / 3, 1 / 3, 1 / 3),),
    )


def _config(tmp_path: Path, **overrides) -> CampaignConfig:
    data = tmp_path / "data"
    _spooky_public(data)
    values = {
        "project_root": ROOT,
        "data_root": data,
        "output_root": tmp_path / "out",
        "reference_dir": ROOT / "references" / "DataMaster",
        "environment_sha256": "a" * 64,
        "dependencies_sha256": "b" * 64,
        "budget_config": ROOT / "configs" / "jsmb_sarvam_budget_profiles.json",
        "ledger_dir": tmp_path / "ledgers",
        "threads": 1,
        "max_processes": 1,
    }
    values.update(overrides)
    return CampaignConfig(**values)


def _canonical_write(path: Path, value: dict, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.chmod(0o600)
    path.write_bytes(track_a_production._canonical_bytes(value))
    path.chmod(mode)


def _with_planner_migration_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> CampaignConfig:
    monkeypatch.setattr(
        track_a_production, "REPAIRED_PLANNER_BLOCK", (TASK, 0)
    )
    config = _config(tmp_path)
    active_task_hashes = track_a_production._block_task_hashes(config, TASK)
    campaign_task_hashes = {
        task: {"public_split_sha256": "d" * 64, "rules_sha256": "e" * 64}
        for task in TASK_IDS
    }
    campaign_task_hashes[TASK] = active_task_hashes
    campaign = config.to_payload(campaign_task_hashes)
    campaign["repaired_planner_block"] = {
        "task_id": TASK,
        "agent_seed": 0,
    }
    campaign_path = config.output_root / "campaign.json"
    _canonical_write(campaign_path, campaign)

    cache_root = (
        config.output_root / "planning_cache" / TASK / "agent-seed-0"
    )
    copied_files = []
    for stage in ("manager", "designer"):
        request_sha = hashlib.sha256(f"{stage}-request".encode()).hexdigest()
        response = {"stage": stage, "result": "outcome-blind"}
        record = {
            "schema_version": track_a_production.SCHEMA_VERSION,
            "cache_version": track_a_production.PLANNER_CACHE_VERSION,
            "task_id": TASK,
            "agent_seed": 0,
            "stage": stage,
            "profile_id": profile_id("aopen", TASK, 0),
            "request_sha256": request_sha,
            "response_sha256": track_a_production._sha256(response),
            "response": response,
        }
        record["record_sha256"] = track_a_production._sha256(record)
        relative_path = f"{stage}/{request_sha}.json"
        cache_path = cache_root / relative_path
        _canonical_write(cache_path, record, mode=0o400)
        file_sha = hashlib.sha256(cache_path.read_bytes()).hexdigest()
        copied_files.append(
            {
                "stage": stage,
                "relative_path": relative_path,
                "request_sha256": request_sha,
                "response_sha256": record["response_sha256"],
                "record_sha256": record["record_sha256"],
                "source_file_sha256": file_sha,
                "destination_file_sha256": file_sha,
            }
        )

    budget_path = config.budget_config
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    budget_file_sha = hashlib.sha256(budget_path.read_bytes()).hexdigest()
    active_profile = budget["profiles"][profile_id("aopen", TASK, 0)]
    profile_sha = hashlib.sha256(
        track_a_production._canonical_bytes(active_profile)
    ).hexdigest()
    empty_sha = hashlib.sha256(b"").hexdigest()
    prior_migration = {
        "kind": "prior_migration_receipt",
        "relative_path": "migration_receipt.json",
        "file_sha256": "8" * 64,
        "receipt_content_sha256": "9" * 64,
        "migration_version": "jsmb-aopen-planner-cache-migration-v2",
        "migration_scope": track_a_production.PLANNER_CACHE_MIGRATION_SCOPE,
        "source_campaign_id": "jsmb-8-track-a-v1.1-source",
        "destination_campaign_id": "jsmb-8-track-a-v1.5-source",
        "destination_campaign_content_sha256": "1" * 64,
        "size_bytes": 3216,
        "mode": "0400",
    }
    operational_artifacts = [
        {
            "kind": "stage_lock",
            "relative_path": f"{stage}/.lock",
            "file_sha256": empty_sha,
            "size_bytes": 0,
            "mode": "0600",
        }
        for stage in ("designer", "manager")
    ] + [prior_migration]
    receipt = {
        "schema_version": track_a_production.SCHEMA_VERSION,
        "migration_version": (
            track_a_production.PLANNER_CACHE_MIGRATION_VERSION
        ),
        "migration_scope": track_a_production.PLANNER_CACHE_MIGRATION_SCOPE,
        "task_id": TASK,
        "agent_seed": 0,
        "profile_id": profile_id("aopen", TASK, 0),
        "budget_config_compatibility": "identical_budget_config",
        "source_budget_config_file_sha256": budget_file_sha,
        "destination_budget_config_file_sha256": budget_file_sha,
        "source_budget_pilot_id": budget["pilot_id"],
        "destination_budget_pilot_id": budget["pilot_id"],
        "source_aopen_profile_record_sha256": profile_sha,
        "destination_aopen_profile_record_sha256": profile_sha,
        "source_campaign_id": "jsmb-8-track-a-v1.5-source",
        "source_campaign_content_sha256": "1" * 64,
        "source_campaign_file_sha256": "2" * 64,
        "source_block_content_sha256": "3" * 64,
        "source_block_file_sha256": "4" * 64,
        "source_failed_receipt_content_sha256": "5" * 64,
        "source_failed_receipt_file_sha256": "6" * 64,
        "source_block_evidence_root": "7" * 64,
        "destination_campaign_id": track_a_production.CAMPAIGN_ID,
        "destination_campaign_content_sha256": (
            track_a_production._sha256(campaign)
        ),
        "destination_campaign_file_sha256": hashlib.sha256(
            campaign_path.read_bytes()
        ).hexdigest(),
        "copied_stages": ["manager", "designer"],
        "files": copied_files,
        "copied_files_root_sha256": track_a_production._sha256(copied_files),
        "source_operational_artifacts": operational_artifacts,
        "source_operational_artifacts_root_sha256": (
            track_a_production._sha256(operational_artifacts)
        ),
    }
    receipt["receipt_sha256"] = track_a_production._sha256(receipt)
    monkeypatch.setattr(
        track_a_production,
        "FROZEN_V1_5_PLANNER_SOURCE",
        MappingProxyType(
            {
                key: receipt[key]
                for key in track_a_production.FROZEN_V1_5_PLANNER_SOURCE
            }
        ),
    )
    monkeypatch.setattr(
        track_a_production,
        "FROZEN_V1_5_PRIOR_MIGRATION",
        MappingProxyType(prior_migration),
    )
    receipt_path = cache_root / "migration_receipt.json"
    _canonical_write(receipt_path, receipt, mode=0o400)
    return dataclasses.replace(
        config,
        expected_planner_migration_receipt_file_sha256=hashlib.sha256(
            receipt_path.read_bytes()
        ).hexdigest(),
    )


def _with_control_smoke_binding(config: CampaignConfig, tmp_path: Path) -> CampaignConfig:
    smoke = {
        "schema_version": track_a_production.SCHEMA_VERSION,
        "smoke_id": track_a_production.DATAMASTER_CONTROL_SMOKE_ID,
        "status": "passed",
        "failure_class": None,
        "task_id": track_a_production.DATAMASTER_CONTROL_SMOKE_BLOCK[0],
        "agent_seed": track_a_production.DATAMASTER_CONTROL_SMOKE_BLOCK[1],
        "profile_id": track_a_production.DATAMASTER_CONTROL_SMOKE_PROFILE_ID,
        "attempts_before": 0,
        "attempts_after": 4,
        "attempts_delta": 4,
        "committed_inr_before": "0.000000000",
        "committed_inr_after": "0.010000000",
        "control_adapter_id": track_a_production.CONTROL_ADAPTER_ID,
        "paid_request_transform_id": (
            track_a_production.PAID_REQUEST_TRANSFORM_ID
        ),
        "compiler_grammar_id": track_a_production.COMPILER_GRAMMAR_ID,
        "proposal_schema_id": track_a_production.PROPOSAL_SCHEMA_ID,
        "reference_commit": track_a_production.PINNED_DATAMASTER_COMMIT,
        "released_algorithm_sha256": hashlib.sha256(
            (
                config.reference_dir
                / track_a_production.DATAMASTER_SMOKE_ALGORITHM_SOURCE
            ).read_bytes()
        ).hexdigest(),
        "writer_source_sha256": hashlib.sha256(
            (
                config.reference_dir
                / track_a_production.DATAMASTER_WRITER_SOURCE
            ).read_bytes()
        ).hexdigest(),
        "compiler_source_sha256": hashlib.sha256(
            (
                config.project_root
                / track_a_production.DATAMASTER_COMPILER_SOURCE
            ).read_bytes()
        ).hexdigest(),
        "run_status": "completed",
        "released_path_executed": True,
        "algorithm_preserved": True,
        "search_contract_passed": True,
        "protocol_control_passed": True,
        "depth_gate_passed": True,
        "stage_counts": {"initial": 1, "red": 2, "black": 2},
        "physical_node_count": 5,
        "submission_count": 5,
        "paid_proposal_count": 4,
        "paid_stage_counts": {"red": 2, "black": 2},
        "valid_typed_proposal_count": 3,
        "generation_failure_abstention_count": 1,
        "compiler_receipt_count": 4,
        "compiler_receipt_sha256": [str(index) * 64 for index in range(1, 5)],
        "protocol_errors": [],
        "paid_response_shapes": [
            {
                "http_status": 200,
                "choice_count": 1,
                "finish_reason": "tool_calls",
                "tool_call_count": 1,
                "content_present": False,
                "reasoning_content_present": False,
                "prompt_tokens": 425,
                "completion_tokens": 34,
                "total_tokens": 459,
            }
        ]
        * 4,
        "provider_code_accepted": False,
        "task_rows_forwarded": False,
        "outcome_fields_forwarded": False,
        "request_or_response_content_persisted": False,
        "private_labels_present": False,
        "protocol_evidence_sha256": "1" * 64,
        "audit_sha256": "5" * 64,
        "public_task_data_present": True,
        "public_metric_read_by_wrapper": False,
        "private_labels_used": False,
        "provider_content_or_code_persisted_in_receipt": False,
    }
    smoke["receipt_sha256"] = track_a_production._sha256(smoke)
    path = tmp_path / "control-smoke" / "score_blind_smoke_receipt.json"
    _canonical_write(path, smoke)
    return dataclasses.replace(
        config,
        datamaster_control_smoke_receipt_path=path,
        expected_datamaster_control_smoke_receipt_file_sha256=hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
    )


def test_locked_frame_and_seeds_are_deterministic_and_complete() -> None:
    blocks = campaign_blocks()
    assert len(blocks) == 24
    assert blocks == tuple((task, seed) for task in TASK_IDS for seed in AGENT_SEEDS)
    training = {block: deterministic_training_seed(*block) for block in blocks}
    randomization = {
        block: deterministic_randomization_seed(*block) for block in blocks
    }
    assert len(set(training.values())) == 24
    assert len(set(randomization.values())) == 24
    assert training == {block: deterministic_training_seed(*block) for block in blocks}


def test_worker_shards_are_disjoint_stable_and_cover_exact_campaign() -> None:
    first = tuple(worker_blocks(worker_id) for worker_id in range(3))
    second = tuple(worker_blocks(worker_id) for worker_id in range(3))
    assert first == second
    assert tuple(len(shard) for shard in first) == (8, 8, 8)
    assert all(
        set(first[left]).isdisjoint(first[right])
        for left in range(3)
        for right in range(left + 1, 3)
    )
    assert set().union(*(set(shard) for shard in first)) == set(campaign_blocks())
    for worker_id, shard in enumerate(first):
        assert shard == tuple(
            block
            for index, block in enumerate(campaign_blocks())
            if index % 3 == worker_id
        )
    with pytest.raises(CampaignError, match="worker_id"):
        worker_blocks(True)
    with pytest.raises(CampaignError, match="worker_id"):
        worker_blocks(3)


def test_run_worker_resumes_sequentially_without_replaying_terminal_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _with_control_smoke_binding(
        _config(tmp_path, max_processes=1), tmp_path
    )
    assigned = worker_blocks(1)
    states = {block: "pending" for block in assigned}
    states[assigned[0]] = "complete"
    states[assigned[1]] = "failed"
    launched: list[tuple[str, int]] = []
    preparations: list[CampaignConfig] = []

    def fake_prepare(candidate: CampaignConfig) -> dict:
        preparations.append(candidate)
        return {"campaign_id": track_a_production.CAMPAIGN_ID}

    def fake_status(_output_root: Path, worker_id: int):
        assert worker_id == 1
        blocks = tuple(
            BlockStatus(
                task,
                seed,
                states[(task, seed)],
                tuple(ARMS) if states[(task, seed)] == "complete" else (),
                tuple(ARMS) if states[(task, seed)] == "failed" else (),
            )
            for task, seed in assigned
        )
        return track_a_production.WorkerStatus(1, blocks)

    def fake_run(_config: CampaignConfig, task: str, seed: int):
        launched.append((task, seed))
        states[(task, seed)] = "complete"
        return SimpleNamespace(status="complete")

    monkeypatch.setattr(track_a_production, "prepare_campaign", fake_prepare)
    monkeypatch.setattr(track_a_production, "worker_status", fake_status)
    monkeypatch.setattr(track_a_production, "run_production_block", fake_run)

    result = run_worker(config, 1)
    assert launched == list(assigned[2:])
    assert result.complete == 7
    assert result.failed == 1
    assert result.pending == 0
    assert result.succeeded is False

    # A durable operational resume revalidates the shared campaign, but every
    # terminal scientific block remains untouched and no paid work is cloned.
    resumed = run_worker(config, 1)
    assert launched == list(assigned[2:])
    assert resumed.failed == 1
    assert len(preparations) == 2


def test_run_worker_requires_one_process_and_full_launch_bindings(
    tmp_path: Path,
) -> None:
    with pytest.raises(CampaignError, match="max_processes=1"):
        run_worker(
            _with_control_smoke_binding(
                _config(tmp_path / "wide", max_processes=3), tmp_path / "wide"
            ),
            0,
        )
    with pytest.raises(CampaignError, match="production-context"):
        run_worker(_config(tmp_path / "unbound", max_processes=1), 0)


def test_worker_runtime_lease_rejects_duplicate_but_not_another_shard(
    tmp_path: Path,
) -> None:
    with track_a_production._worker_runtime_lease(tmp_path, 0):
        with pytest.raises(CampaignError, match="already active"):
            with track_a_production._worker_runtime_lease(tmp_path, 0):
                pytest.fail("duplicate worker unexpectedly acquired its shard")
        with track_a_production._worker_runtime_lease(tmp_path, 1):
            pass
    with track_a_production._worker_runtime_lease(tmp_path, 0):
        pass


def test_run_worker_cli_validates_worker_id_and_single_process(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    base = [
        "--data-root",
        str(tmp_path / "data"),
        "--output-root",
        str(tmp_path / "out"),
        "--datamaster-control-smoke-receipt",
        str(tmp_path / "smoke.json"),
        "--expected-datamaster-control-smoke-receipt-file-sha256",
        "a" * 64,
    ]
    with pytest.raises(SystemExit):
        track_a_production._parser().parse_args(
            ["run-worker", *base, "--worker-id", "3"]
        )
    with pytest.raises(SystemExit):
        track_a_production.main(["run-worker", *base, "--max-processes", "1"])
    with pytest.raises(SystemExit):
        track_a_production.main(["run-worker", *base, "--worker-id", "0"])
    with pytest.raises(SystemExit):
        track_a_production.main(
            [
                "run-worker",
                *base,
                "--worker-id",
                "0",
                "--max-processes",
                "1",
            ]
        )
    assert "require --snapshot-dir" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        track_a_production.main(
            [
                "validate",
                "--data-root",
                str(tmp_path / "data"),
                "--output-root",
                str(tmp_path / "out"),
                "--worker-id",
                "0",
            ]
        )


def test_campaign_blocks_commit_arm_salt_and_metric_domain_adapter(
    tmp_path: Path,
) -> None:
    task_hashes = {
        task: {"public_split_sha256": "d" * 64, "rules_sha256": "e" * 64}
        for task in TASK_IDS
    }
    payload = _config(tmp_path).to_payload(task_hashes)
    blocks = payload["blocks"]
    assert len(blocks) == 24

    adapters_by_task: dict[str, set[str]] = {task: set() for task in TASK_IDS}
    for block in blocks:
        expected = task_output_domain_adapter(block["task_id"])
        assert block["arm_order_salt"] == ARM_ORDER_SALT
        assert block["output_domain_adapter_id"] == OUTPUT_DOMAIN_ADAPTER_ID
        assert block["output_domain_adapter"] == expected
        assert expected["adapter_id"] == block["output_domain_adapter_id"]
        assert "task_id" not in json.dumps(expected, sort_keys=True)
        adapters_by_task[block["task_id"]].add(
            json.dumps(expected, sort_keys=True, separators=(",", ":"))
        )

    # Seed cannot alter the adapter.  The only lower-bounded locked task is the
    # one whose metric semantics are mean-columnwise RMSLE; every other locked
    # metric retains the identity transform.
    assert all(len(records) == 1 for records in adapters_by_task.values())
    clipped = {
        task
        for task in TASK_IDS
        if task_output_domain_adapter(task)["transform"] == "clip_lower_bound"
    }
    assert clipped == {"nomad2018-predict-transparent-conductors"}
    assert task_output_domain_adapter(next(iter(clipped)))["selection"][
        "metric_name"
    ] == "mean_columnwise_rmsle"
    assert all(
        task_output_domain_adapter(task)["transform"] == "identity"
        for task in TASK_IDS
        if task not in clipped
    )


def test_production_rejects_mock_and_process_or_thread_oversubscription(
    tmp_path: Path,
) -> None:
    with pytest.raises(CampaignError, match="deterministic_mock"):
        _config(tmp_path, planner_mode="deterministic_mock").validate()
    with pytest.raises(CampaignError, match="max_processes"):
        _config(tmp_path, max_processes=4).validate()
    with pytest.raises(CampaignError, match="threads"):
        _config(tmp_path, max_processes=3, threads=9).validate()


def test_v17_launch_bindings_require_smoke_and_forbid_migration(
    tmp_path: Path,
) -> None:
    unbound = _config(tmp_path / "unbound")
    with pytest.raises(CampaignError, match="production-context"):
        track_a_production._require_launch_bindings(unbound, TASK, 0)

    smoke_bound = _with_control_smoke_binding(unbound, tmp_path / "smoke")
    track_a_production._require_launch_bindings(smoke_bound, TASK, 0)
    track_a_production._require_launch_bindings(
        smoke_bound, *track_a_production.DATAMASTER_CONTROL_SMOKE_BLOCK
    )

    wrong_block = dataclasses.replace(
        smoke_bound,
        expected_planner_migration_receipt_file_sha256="a" * 64,
    )
    with pytest.raises(PlannerCacheError, match="forbids planner-cache migration"):
        track_a_production._require_launch_bindings(wrong_block, TASK, 0)


def test_cli_requires_and_content_binds_a_verified_runtime_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = track_a_production._parser()
    status_args = parser.parse_args(
        [
            "status",
            "--data-root",
            str(tmp_path / "data"),
            "--output-root",
            str(tmp_path / "out"),
        ]
    )
    assert status_args.snapshot_dir is None
    with pytest.raises(SystemExit):
        track_a_production.main(
            [
                "validate",
                "--data-root",
                str(tmp_path / "data"),
                "--output-root",
                str(tmp_path / "out"),
            ]
        )

    config = _config(tmp_path)
    snapshot_dir = tmp_path / "machine-local" / "snapshot"
    receipt_sha256 = "c" * 64
    seen = {}

    def validate_runtime(**kwargs):
        seen.update(kwargs)
        return {
            "environment_sha256": config.environment_sha256,
            "dependencies_sha256": config.dependencies_sha256,
            "snapshot_receipt_sha256": receipt_sha256,
        }

    monkeypatch.setattr(
        track_a_production,
        "validate_execution_runtime_snapshot",
        validate_runtime,
    )
    datamaster_module = track_a_production.importlib.import_module(
        "src.jsmb_datamaster"
    )

    def control_preflight(reference_dir):
        seen["control_preflight_reference"] = reference_dir
        record = {"status": "ready"}
        record["record_sha256"] = track_a_production._sha256(record)
        seen["control_preflight_sha256"] = record["record_sha256"]
        return record

    monkeypatch.setattr(
        datamaster_module,
        "preflight_datamaster_control_plane",
        control_preflight,
        raising=False,
    )
    bound = bind_cli_runtime_snapshot(config, snapshot_dir)
    assert bound.snapshot_receipt_sha256 == receipt_sha256
    assert bound.datamaster_control_preflight_sha256 == seen.get(
        "control_preflight_sha256"
    )
    assert seen["expected_environment_sha256"] == config.environment_sha256
    assert seen["expected_dependencies_sha256"] == config.dependencies_sha256
    assert seen["control_preflight_reference"] == config.reference_dir.resolve()
    task_hashes = {
        task: {"public_split_sha256": "d" * 64, "rules_sha256": "e" * 64}
        for task in TASK_IDS
    }
    payload = bound.to_payload(task_hashes)
    assert payload["snapshot_receipt_sha256"] == receipt_sha256
    assert payload["datamaster_control_preflight_sha256"] == (
        bound.datamaster_control_preflight_sha256
    )
    assert str(snapshot_dir) not in json.dumps(payload, sort_keys=True)


class PlannerDelegate:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def complete(self, _request):
        value = self.responses[self.calls]
        self.calls += 1
        return value

    def usage_summary(self):
        return {
            "input_tokens": float(self.calls * 10),
            "output_tokens": float(self.calls * 2),
            "inr": float(self.calls) / 100,
        }


def _planning_requests():
    context = TaskContext(
        task_id=TASK,
        modality_family="text_classification",
        target_kind="classification",
        metric="log_loss",
        metric_direction="minimize",
        max_threads=8,
    )
    manager_payload = deterministic_manager_payload(context, 0)
    manager = parse_manager_response(
        manager_payload, expected_task=context, expected_seed=0
    )
    return (
        build_manager_request(context, 0),
        build_designer_request(context, manager, 0),
        manager_payload,
        deterministic_designer_payload(context, manager),
    )


def test_outcome_free_planner_cache_pays_exactly_twice_and_resumes(
    tmp_path: Path,
) -> None:
    manager_request, designer_request, manager_response, designer_response = (
        _planning_requests()
    )
    delegate = PlannerDelegate((manager_response, designer_response))
    kwargs = {
        "cache_dir": tmp_path / "cache",
        "task_id": TASK,
        "agent_seed": 0,
        "frozen_profile_id": profile_id("aopen", TASK, 0),
    }
    transport = MemoizingPlannerTransport(delegate, **kwargs)
    for _arm in ("M", "SEQ", "JOINT"):
        assert transport.complete(manager_request) == manager_response
        assert transport.complete(designer_request) == designer_response
    assert delegate.calls == 2
    assert transport.paid_calls == 2

    resumed_delegate = PlannerDelegate(())
    resumed = MemoizingPlannerTransport(resumed_delegate, **kwargs)
    assert resumed.complete(manager_request) == manager_response
    assert resumed.complete(designer_request) == designer_response
    assert resumed_delegate.calls == 0
    assert resumed.paid_calls == 0

    changed = json.loads(json.dumps(manager_request))
    changed["messages"][1]["content"] += " drift"
    with pytest.raises(CampaignResumeError, match="request changed"):
        resumed.complete(changed)


def test_planner_cache_rejects_secret_before_persistence(tmp_path: Path) -> None:
    manager_request, _, _, _ = _planning_requests()
    delegate = PlannerDelegate(({"api_key": "sk_secret-material-123456789"},))
    transport = MemoizingPlannerTransport(
        delegate,
        cache_dir=tmp_path / "cache",
        task_id=TASK,
        agent_seed=0,
        frozen_profile_id=profile_id("aopen", TASK, 0),
    )
    with pytest.raises(PlannerCacheError, match="secret|credential"):
        transport.complete(manager_request)
    assert not tuple((tmp_path / "cache").rglob("*.json"))


class FakeGateway:
    def __init__(self, family: str, task: str, seed: int, attempts: int = 0):
        self.family = family
        self.profile_id = profile_id(family, task, seed)
        self.attempts = attempts
        self.started = 0
        self.stopped = 0
        self.completions = 0
        self.request_hashes_override = None

    @property
    def committed_inr(self):
        return f"{self.attempts / 100:.9f}"

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def health(self):
        limit = 2 if self.family == "aopen" else 16
        cap = "10" if self.family == "aopen" else "20"
        return {
            "status": "ok",
            "profile_id": self.profile_id,
            "attempts_started": self.attempts,
            "max_attempts": limit,
            "committed_inr": self.committed_inr,
            "max_inr": cap,
        }

    def environment(self):
        return {
            "LLM_BASE_URL": "http://127.0.0.1:1/v1",
            "LLM_API_KEY": "local-only",
            "LLM_MODEL": "sarvam-105b",
            "LLM_BUDGET_PROFILE_ID": self.profile_id,
            "DATA_AGENT_BASE_URL": "http://127.0.0.1:1/v1",
            "DATA_AGENT_API_KEY": "local-only",
            "DATA_AGENT_BUDGET_PROFILE_ID": self.profile_id,
        }

    def usage_snapshot(self):
        return {
            "input_tokens": 10.0,
            "output_tokens": 2.0,
            "inr": float(self.committed_inr),
        }

    def accounting_snapshot(self):
        request_hashes = (
            list(self.request_hashes_override)
            if self.request_hashes_override is not None
            else [
                hashlib.sha256(f"{self.family}:{index}".encode()).hexdigest()
                for index in range(self.attempts)
            ]
        )
        return {
            "profile_id": self.profile_id,
            "attempts_started": self.attempts,
            "max_attempts": 2 if self.family == "aopen" else 16,
            "committed_inr": self.committed_inr,
            "max_inr": "10" if self.family == "aopen" else "20",
            "request_sha256": request_hashes,
            "request_or_response_content_persisted": False,
        }

    def complete(self, body):
        self.completions += 1
        return {"model": "sarvam-105b", "body_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def test_gateway_profile_and_exhaustion_checks_are_fail_closed(tmp_path: Path) -> None:
    config_path = ROOT / "configs" / "jsmb_sarvam_budget_profiles.json"
    lease = FakeGateway("aopen", TASK, 0, attempts=2)
    health = validate_gateway_lease(
        lease,
        family="aopen",
        task_id=TASK,
        agent_seed=0,
        budget_config=config_path,
    )
    assert health["attempts_started"] == 2
    lease.attempts = 3
    with pytest.raises(GatewayLeaseError, match="attempt"):
        validate_gateway_lease(
            lease,
            family="aopen",
            task_id=TASK,
            agent_seed=0,
            budget_config=config_path,
        )


def test_datamaster_runner_rebinds_frozen_profile_and_hides_gpu_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lease = FakeGateway("datamaster", TASK, 0)
    seen = {}

    def delegate(spec):
        seen["profile"] = spec.profile_id
        seen["kaggle"] = os.environ.get("KAGGLE_API_TOKEN")
        seen["sarvam"] = os.environ.get("SARVAM_API_KEY")
        seen["local_profile"] = os.environ.get("LLM_BUDGET_PROFILE_ID")
        lease.attempts += 4
        return {
            "status": "completed",
            "audit": {
                "protocol_control_passed": True,
                "protocol_router": {
                    "role": track_a_production.CONTROL_ADAPTER_ID,
                    "paid_proposal_count": 4,
                    "paid_request_sha256": ["a" * 64] * 4,
                },
            },
        }

    monkeypatch.setenv("KAGGLE_API_TOKEN", "private-kaggle")
    monkeypatch.setenv("SARVAM_API_KEY", "private-upstream")
    (tmp_path / TASK / "prepared" / "public").mkdir(parents=True)
    algorithm = tmp_path / "algorithm.py"
    algorithm.write_text("print('public')\n", encoding="utf-8")
    spec = DataMasterRunSpec(
        task_id=TASK,
        agent_seed=0,
        reference_dir=ROOT / "references" / "DataMaster",
        data_root=tmp_path,
        algorithm_path=algorithm,
        expected_algorithm_sha256=hashlib.sha256(algorithm.read_bytes()).hexdigest(),
        config_out=tmp_path / "bounded.yaml",
        run_dir=tmp_path / "run",
        result_out=tmp_path / "result.json",
        profile_id="nonfrozen-production-label",
    )
    runner = MeteredDataMasterRunner(
        lease,
        task_id=TASK,
        agent_seed=0,
        budget_config=ROOT / "configs" / "jsmb_sarvam_budget_profiles.json",
        delegate=delegate,
    )
    assert runner(spec)["status"] == "completed"
    assert seen == {
        "profile": profile_id("datamaster", TASK, 0),
        "kaggle": None,
        "sarvam": None,
        "local_profile": profile_id("datamaster", TASK, 0),
    }
    assert os.environ["KAGGLE_API_TOKEN"] == "private-kaggle"
    assert os.environ["SARVAM_API_KEY"] == "private-upstream"
    lease.attempts = 13
    with pytest.raises(GatewayLeaseError, match="four attempts"):
        runner(spec)


def test_datamaster_protocol_failure_is_not_mislabeled_as_gateway_failure(
    tmp_path: Path,
) -> None:
    lease = FakeGateway("datamaster", TASK, 0)

    def delegate(_spec):
        lease.attempts += 4
        return {
            "status": "completed",
            "audit": {
                "protocol_control_passed": False,
                "protocol_router": {
                    "role": track_a_production.CONTROL_ADAPTER_ID,
                    "paid_proposal_count": 4,
                    "paid_request_sha256": ["a" * 64] * 4,
                },
            },
        }

    (tmp_path / TASK / "prepared" / "public").mkdir(parents=True)
    algorithm = tmp_path / "algorithm.py"
    algorithm.write_text("print('public')\n", encoding="utf-8")
    spec = DataMasterRunSpec(
        task_id=TASK,
        agent_seed=0,
        reference_dir=ROOT / "references" / "DataMaster",
        data_root=tmp_path,
        algorithm_path=algorithm,
        expected_algorithm_sha256=hashlib.sha256(algorithm.read_bytes()).hexdigest(),
        config_out=tmp_path / "bounded.yaml",
        run_dir=tmp_path / "run",
        result_out=tmp_path / "result.json",
        profile_id="nonfrozen-production-label",
    )
    runner = MeteredDataMasterRunner(
        lease,
        task_id=TASK,
        agent_seed=0,
        budget_config=ROOT / "configs" / "jsmb_sarvam_budget_profiles.json",
        delegate=delegate,
    )
    with pytest.raises(DataMasterProtocolControlError):
        runner(spec)


@dataclasses.dataclass(frozen=True)
class FakeBlockSpec:
    randomization_seed: int = 0


@dataclasses.dataclass(frozen=True)
class FakeObservation:
    observation_id: str
    status: str


@dataclasses.dataclass(frozen=True)
class FakeClosed:
    arm: str
    selected_observation_id: str


def _fake_successful_track_a_result(
    config: CampaignConfig, *, resumed: bool = False
) -> TrackABlockResult:
    observations = tuple(FakeObservation(f"obs-{arm}", "complete") for arm in ARMS)
    closed = tuple(FakeClosed(arm, f"obs-{arm}") for arm in ARMS)
    root = config.output_root / TASK / "agent-seed-0"
    for name in (
        "invocation.json",
        "execution_order.json",
        "observations.jsonl",
        "closed_runs.jsonl",
    ):
        (root / name).write_text("{}\n", encoding="utf-8")
    for arm in ARMS:
        arm_root = root / "arms" / arm
        artifact = arm_root / "closed" / "submission.csv"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("id,value\nte0,1\n", encoding="utf-8")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        (arm_root / "closure.json").write_text(
            json.dumps(
                {
                    "artifact_relative": "closed/submission.csv",
                    "artifact_sha256": digest,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
    return TrackABlockResult(
        task_id=TASK,
        agent_seed=0,
        block_root=root,
        execution_order=tuple(ARMS),
        closed_runs=closed,
        observations=observations,
        resumed_arms=tuple(ARMS) if resumed else (),
    )


def test_control_smoke_and_protocol_receipts_bind_block_and_terminal_receipt(
    tmp_path: Path,
) -> None:
    config = _with_control_smoke_binding(_config(tmp_path), tmp_path)
    leases = []
    datamaster_lease = None

    def factory(family, task, seed, _port):
        nonlocal datamaster_lease
        lease = FakeGateway(
            family, task, seed, attempts=2 if family == "aopen" else 0
        )
        if family == "datamaster":
            datamaster_lease = lease
        leases.append(lease)
        return lease

    def bundle_builder(_production, **_kwargs):
        return SimpleNamespace(block_spec=FakeBlockSpec(), executors="fake")

    def block_runner(_spec, _executors):
        assert datamaster_lease is not None
        datamaster_lease.attempts = 8
        return _fake_successful_track_a_result(config)

    outcome = run_production_block(
        config,
        TASK,
        0,
        gateway_factory=factory,
        baseline_provider=object(),
        bundle_builder=bundle_builder,
        block_runner=block_runner,
    )
    assert outcome.complete
    block = json.loads(
        (outcome.block_root / "campaign_block.json").read_text(encoding="utf-8")
    )
    terminal = json.loads(
        (outcome.block_root / "campaign_receipt.json").read_text(encoding="utf-8")
    )
    for payload in (block, terminal):
        assert "planner_migration_receipt_file_sha256" not in payload
        assert payload["protocol_amendment_file_sha256"] == (
            track_a_production.PROTOCOL_AMENDMENT_FILE_SHA256
        )
        assert payload["invalidated_campaign_file_sha256"] == (
            track_a_production.INVALIDATED_CAMPAIGN_FILE_SHA256
        )
        assert payload["datamaster_control_smoke_receipt_file_sha256"] == (
            config.expected_datamaster_control_smoke_receipt_file_sha256
        )
        assert payload["datamaster_control_smoke_receipt"]["status"] == "passed"
    assert all(lease.started == lease.stopped == 1 for lease in leases)


def test_planner_migration_tampering_fails_before_gateway_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _with_planner_migration_binding(tmp_path, monkeypatch)
    receipt_path = (
        config.output_root
        / "planning_cache"
        / TASK
        / "agent-seed-0"
        / "migration_receipt.json"
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["migration_scope"] = "broadened_scope"
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256")
    receipt["receipt_sha256"] = track_a_production._sha256(unsigned)
    _canonical_write(receipt_path, receipt, mode=0o400)
    config = dataclasses.replace(
        config,
        expected_planner_migration_receipt_file_sha256=hashlib.sha256(
            receipt_path.read_bytes()
        ).hexdigest(),
    )
    config = _with_control_smoke_binding(config, tmp_path)
    factory_called = False

    def factory(*_args):
        nonlocal factory_called
        factory_called = True
        raise AssertionError("gateway must not be created")

    with pytest.raises(PlannerCacheError, match="forbids planner-cache migration"):
        run_production_block(config, TASK, 0, gateway_factory=factory)
    assert factory_called is False


def test_planner_migration_self_hash_file_pin_and_copied_file_are_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    self_hash_config = _with_planner_migration_binding(
        tmp_path / "self-hash", monkeypatch
    )
    receipt_path = (
        self_hash_config.output_root
        / "planning_cache"
        / TASK
        / "agent-seed-0"
        / "migration_receipt.json"
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["migration_scope"] = "tampered-without-self-hash"
    _canonical_write(receipt_path, receipt, mode=0o400)
    self_hash_config = dataclasses.replace(
        self_hash_config,
        expected_planner_migration_receipt_file_sha256=hashlib.sha256(
            receipt_path.read_bytes()
        ).hexdigest(),
    )
    with pytest.raises(PlannerCacheError, match="self-hash"):
        track_a_production._validate_planner_migration_receipt(
            self_hash_config,
            task_id=TASK,
            agent_seed=0,
            task_hashes=track_a_production._block_task_hashes(
                self_hash_config, TASK
            ),
        )

    pin_config = _with_planner_migration_binding(
        tmp_path / "file-pin", monkeypatch
    )
    with pytest.raises(PlannerCacheError, match="file SHA pin"):
        track_a_production._validate_planner_migration_receipt(
            dataclasses.replace(
                pin_config,
                expected_planner_migration_receipt_file_sha256="0" * 64,
            ),
            task_id=TASK,
            agent_seed=0,
            task_hashes=track_a_production._block_task_hashes(pin_config, TASK),
        )

    copied_config = _with_planner_migration_binding(
        tmp_path / "copied-file", monkeypatch
    )
    manager_path = next(
        (
            copied_config.output_root
            / "planning_cache"
            / TASK
            / "agent-seed-0"
            / "manager"
        ).glob("*.json")
    )
    manager = json.loads(manager_path.read_text(encoding="utf-8"))
    manager["response"]["result"] = "changed"
    _canonical_write(manager_path, manager, mode=0o400)
    with pytest.raises(PlannerCacheError, match="copied-file hash"):
        track_a_production._validate_planner_migration_receipt(
            copied_config,
            task_id=TASK,
            agent_seed=0,
            task_hashes=track_a_production._block_task_hashes(copied_config, TASK),
        )


def test_planner_migration_rejects_another_self_consistent_source_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _with_planner_migration_binding(tmp_path, monkeypatch)
    receipt_path = (
        config.output_root
        / "planning_cache"
        / TASK
        / "agent-seed-0"
        / "migration_receipt.json"
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["source_campaign_id"] = "jsmb-8-track-a-another-failed-campaign"
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256")
    receipt["receipt_sha256"] = track_a_production._sha256(unsigned)
    _canonical_write(receipt_path, receipt, mode=0o400)
    config = dataclasses.replace(
        config,
        expected_planner_migration_receipt_file_sha256=hashlib.sha256(
            receipt_path.read_bytes()
        ).hexdigest(),
    )
    with pytest.raises(PlannerCacheError, match="frozen v1.5"):
        track_a_production._validate_planner_migration_receipt(
            config,
            task_id=TASK,
            agent_seed=0,
            task_hashes=track_a_production._block_task_hashes(config, TASK),
        )


def test_control_smoke_gate_rejects_non_score_blind_receipt_and_incomplete_config(
    tmp_path: Path,
) -> None:
    base = _config(tmp_path / "base")
    with pytest.raises(CampaignError, match="supplied together"):
        dataclasses.replace(
            base,
            datamaster_control_smoke_receipt_path=tmp_path / "receipt.json",
        ).validate()

    config = _with_control_smoke_binding(base, tmp_path)
    binding = track_a_production._validate_datamaster_control_smoke_receipt(config)
    assert binding is not None
    receipt_path = config.datamaster_control_smoke_receipt_path
    assert receipt_path is not None
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["task_rows_forwarded"] = True
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256")
    receipt["receipt_sha256"] = track_a_production._sha256(unsigned)
    _canonical_write(receipt_path, receipt)
    tampered = dataclasses.replace(
        config,
        expected_datamaster_control_smoke_receipt_file_sha256=hashlib.sha256(
            receipt_path.read_bytes()
        ).hexdigest(),
    )
    with pytest.raises(CampaignError, match="frozen gate"):
        track_a_production._validate_datamaster_control_smoke_receipt(tampered)

    for name, updates in (
        ("commit", {"reference_commit": "0" * 40}),
        (
            "attempts",
            {"attempts_before": 1, "attempts_after": 2},
        ),
        ("writer", {"writer_source_sha256": "0" * 64}),
    ):
        candidate = _with_control_smoke_binding(
            _config(tmp_path / name), tmp_path / name
        )
        candidate_path = candidate.datamaster_control_smoke_receipt_path
        assert candidate_path is not None
        candidate_receipt = json.loads(candidate_path.read_text(encoding="utf-8"))
        candidate_receipt.update(updates)
        candidate_unsigned = dict(candidate_receipt)
        candidate_unsigned.pop("receipt_sha256")
        candidate_receipt["receipt_sha256"] = track_a_production._sha256(
            candidate_unsigned
        )
        _canonical_write(candidate_path, candidate_receipt)
        candidate = dataclasses.replace(
            candidate,
            expected_datamaster_control_smoke_receipt_file_sha256=(
                hashlib.sha256(candidate_path.read_bytes()).hexdigest()
            ),
        )
        with pytest.raises(CampaignError, match="frozen gate"):
            track_a_production._validate_datamaster_control_smoke_receipt(
                candidate
            )


def test_planner_migration_cli_flag_is_block_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = track_a_production._parser()
    args = parser.parse_args(
        [
            "run-block",
            "--data-root",
            str(tmp_path / "data"),
            "--output-root",
            str(tmp_path / "out"),
            "--expected-planner-migration-receipt-file-sha256",
            "a" * 64,
            "--datamaster-control-smoke-receipt",
            str(tmp_path / "smoke.json"),
            "--expected-datamaster-control-smoke-receipt-file-sha256",
            "b" * 64,
        ]
    )
    assert args.expected_planner_migration_receipt_file_sha256 == "a" * 64
    assert args.datamaster_control_smoke_receipt == tmp_path / "smoke.json"
    config = _with_planner_migration_binding(
        tmp_path / "run-all", monkeypatch
    )
    with pytest.raises(CampaignError, match="block-scoped"):
        track_a_production.run_all(config)


@pytest.mark.parametrize(
    ("dm_prior_attempts", "dm_attempt_delta", "joint_tree_ceiling"),
    (
        (0, 8, 2),
        (0, 12, 2),
        (0, 16, 2),
        (1, 12, 1),
    ),
    ids=(
        "zero-prior-mandatory",
        "zero-prior-one-joint-tree",
        "zero-prior-two-joint-trees",
        "historical-reserved-attempt",
    ),
)
def test_block_orchestrator_starts_stops_leases_and_uses_immutable_resume(
    tmp_path: Path,
    dm_prior_attempts: int,
    dm_attempt_delta: int,
    joint_tree_ceiling: int,
) -> None:
    config = _with_control_smoke_binding(_config(tmp_path), tmp_path)
    leases = []
    datamaster_lease = None

    def factory(family, task, seed, _port):
        nonlocal datamaster_lease
        lease = FakeGateway(
            family,
            task,
            seed,
            attempts=2 if family == "aopen" else dm_prior_attempts,
        )
        if family == "datamaster":
            datamaster_lease = lease
        leases.append(lease)
        return lease

    def bundle_builder(production, **kwargs):
        assert production.planner_mode == "manager_designer"
        assert production.threads == 1
        assert production.joint_datamaster_tree_ceiling == joint_tree_ceiling
        assert kwargs == {
            "environment_sha256": "a" * 64,
            "dependencies_sha256": "b" * 64,
        }
        return SimpleNamespace(block_spec=FakeBlockSpec(), executors="fake")

    calls = 0

    def block_runner(spec, executors):
        nonlocal calls
        calls += 1
        assert executors == "fake"
        assert spec.randomization_seed == deterministic_randomization_seed(TASK, 0)
        assert datamaster_lease is not None
        datamaster_lease.attempts = dm_prior_attempts + dm_attempt_delta
        return _fake_successful_track_a_result(
            config, resumed=calls > 1
        )

    outcome = run_production_block(
        config,
        TASK,
        0,
        gateway_factory=factory,
        baseline_provider=object(),
        bundle_builder=bundle_builder,
        block_runner=block_runner,
    )
    assert outcome.complete
    assert all(lease.started == lease.stopped == 1 for lease in leases)
    campaign_block = json.loads(
        (outcome.block_root / "campaign_block.json").read_text(encoding="utf-8")
    )
    assert campaign_block["arm_order_salt"] == ARM_ORDER_SALT
    assert campaign_block["output_domain_adapter_id"] == OUTPUT_DOMAIN_ADAPTER_ID
    assert campaign_block["output_domain_adapter"] == task_output_domain_adapter(TASK)
    receipt = json.loads(
        (outcome.block_root / "campaign_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["arm_order_salt"] == ARM_ORDER_SALT
    assert receipt["output_domain_adapter_id"] == OUTPUT_DOMAIN_ADAPTER_ID
    assert receipt["output_domain_adapter"] == campaign_block[
        "output_domain_adapter"
    ]
    assert receipt["aopen_accounting"]["attempts_started"] == 2
    assert receipt["datamaster_accounting_before"]["attempts_started"] == (
        dm_prior_attempts
    )
    assert receipt["datamaster_accounting_after"]["attempts_started"] == (
        dm_prior_attempts + dm_attempt_delta
    )
    assert receipt["datamaster_accounting"] == receipt[
        "datamaster_accounting_after"
    ]
    assert receipt["datamaster_accounting_delta"]["attempts_started"] == (
        dm_attempt_delta
    )
    assert receipt["datamaster_accounting_delta"]["committed_inr"] == (
        f"{dm_attempt_delta / 100:.9f}"
    )
    assert len(
        receipt["datamaster_accounting_delta"]["request_sha256_suffix"]
    ) == dm_attempt_delta
    assert receipt["datamaster_optional_joint_tree_ceiling"] == (
        joint_tree_ceiling
    )
    assert receipt["datamaster_effective_paid_call_ceiling"] == (
        8 + 4 * joint_tree_ceiling
    )
    assert receipt["datamaster_mandatory_tree_minimum"] == 2
    assert receipt["datamaster_tree_count_ceiling"] == 4
    assert receipt["datamaster_paid_call_ceiling"] == 16
    assert "api_key" not in json.dumps(receipt).casefold()

    # Same scientific invocation is byte-identical and may safely resume.
    resumed = run_production_block(
        config,
        TASK,
        0,
        gateway_factory=factory,
        baseline_provider=object(),
        bundle_builder=bundle_builder,
        block_runner=block_runner,
    )
    assert resumed.complete and set(resumed.resumed_arms) == set(ARMS)
    artifact = outcome.block_root / "arms" / "JOINT" / "closed" / "submission.csv"
    artifact.write_text("id,value\nte0,0\n", encoding="utf-8")
    with pytest.raises(CampaignResumeError, match="evidence root|closed artifact"):
        run_production_block(
            config,
            TASK,
            0,
            gateway_factory=factory,
            baseline_provider=object(),
            bundle_builder=bundle_builder,
            block_runner=block_runner,
        )


def test_block_rejects_mutation_of_historical_datamaster_request_prefix(
    tmp_path: Path,
) -> None:
    config = _with_control_smoke_binding(_config(tmp_path), tmp_path)
    datamaster_lease = None

    def factory(family, task, seed, _port):
        nonlocal datamaster_lease
        lease = FakeGateway(
            family, task, seed, attempts=2 if family == "aopen" else 1
        )
        if family == "datamaster":
            datamaster_lease = lease
        return lease

    def bundle_builder(production, **_kwargs):
        assert production.joint_datamaster_tree_ceiling == 1
        return SimpleNamespace(block_spec=FakeBlockSpec(), executors="fake")

    def block_runner(_spec, _executors):
        assert datamaster_lease is not None
        datamaster_lease.attempts = 9
        datamaster_lease.request_hashes_override = [
            "f" * 64,
            *[
                hashlib.sha256(f"datamaster:{index}".encode()).hexdigest()
                for index in range(1, 9)
            ],
        ]
        return _fake_successful_track_a_result(config)

    with pytest.raises(GatewayLeaseError, match="historical request-hash prefix"):
        run_production_block(
            config,
            TASK,
            0,
            gateway_factory=factory,
            baseline_provider=object(),
            bundle_builder=bundle_builder,
            block_runner=block_runner,
        )
    assert not (
        config.output_root / TASK / "agent-seed-0" / "campaign_receipt.json"
    ).exists()


def test_campaign_status_never_counts_failed_closure_as_complete(tmp_path: Path) -> None:
    root = tmp_path / TASK / "agent-seed-0"
    root.mkdir(parents=True)
    (root / "campaign_receipt.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "successful_arms": ["B0", "M", "D", "SEQ"],
                "failed_arms": ["JOINT"],
            }
        ),
        encoding="utf-8",
    )
    status = campaign_status(tmp_path)
    first = next(
        item for item in status.blocks if item.task_id == TASK and item.agent_seed == 0
    )
    assert first.state == "failed"
    assert status.complete == 0
    assert status.failed == 1
    assert status.pending == 23


def test_run_all_gate_rejects_status_synthesized_from_invalid_repaired_receipt(
    tmp_path: Path,
) -> None:
    config = _with_control_smoke_binding(_config(tmp_path), tmp_path)
    task_id, agent_seed = track_a_production.REPAIRED_PLANNER_BLOCK
    receipt_path = (
        config.output_root
        / task_id
        / f"agent-seed-{agent_seed}"
        / "campaign_receipt.json"
    )
    _canonical_write(
        receipt_path,
        {
            "schema_version": track_a_production.SCHEMA_VERSION,
            "campaign_id": track_a_production.CAMPAIGN_ID,
            "task_id": task_id,
            "agent_seed": agent_seed,
            "status": "failed",
            "successful_arms": [],
            "failed_arms": list(ARMS),
            "receipt_sha256": "0" * 64,
        },
    )
    synthesized = campaign_status(config.output_root)
    repaired = next(
        item
        for item in synthesized.blocks
        if (item.task_id, item.agent_seed)
        == track_a_production.REPAIRED_PLANNER_BLOCK
    )
    assert repaired.state == "failed"
    with pytest.raises(CampaignResumeError, match="receipt hash"):
        track_a_production._verify_repaired_terminal_before_run_all(config)


def test_campaign_status_reports_the_manifest_identity_not_current_code_constant(
    tmp_path: Path,
) -> None:
    historical_id = "jsmb-8-track-a-historical-v1"
    (tmp_path / "campaign.json").write_text(
        json.dumps(
            {"schema_version": 1, "campaign_id": historical_id},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    status = campaign_status(tmp_path)
    assert status.campaign_id == historical_id
    assert status.to_dict()["campaign_id"] == historical_id
