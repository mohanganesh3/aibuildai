from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import pytest

from src.jsmb_aopen import build_mock_transport
from src.jsmb_aopen_physical_bridge import AOpenPhysicalBridge
from src.jsmb_catalog_seed import build_outcome_blind_task_card
from src.jsmb_datamaster import (
    CONTROL_ADAPTER_ID,
    PAID_REQUEST_TRANSFORM_ID,
    audit_released_run,
)
from src.jsmb_datamaster_loader_compiler import (
    COMPILER_GRAMMAR_ID,
    PROPOSAL_SCHEMA_ID,
    ProposalContext,
    compile_loader,
    sha256_text as compiler_sha256_text,
    variant_catalog,
)
from src.jsmb_production import (
    ProductionConfig,
    ProductionTrackA,
    ProductionResumeError,
    ProductionWiringError,
    ReleasedBaselineDescriptor,
    ReleasedBaselineRun,
    build_production_bundle,
)
from src.jsmb_sources import SourceCandidate, canonical_json, stable_hash
from src.jsmb_tasks import validate_submission
from src.jsmb_track_a import (
    ArmContext,
    ArmMemory,
    PublicExecutionResult,
    TrackAExecutors,
    run_track_a_block,
)


TASK = "spooky-author-identification"
ENVIRONMENT = "a" * 64
DEPENDENCIES = "b" * 64


def _write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _spooky_public(data_root: Path) -> Path:
    public = data_root / TASK / "prepared" / "public"
    public.mkdir(parents=True)
    (public / "description.md").write_text(
        "# Spooky Author Identification\nPublic-only synthetic fixture.\n",
        encoding="utf-8",
    )
    authors = ("EAP", "HPL", "MWS")
    lexicon = {
        "EAP": "raven midnight chamber",
        "HPL": "eldritch ocean ancient",
        "MWS": "castle creature storm",
    }
    rows = [
        [
            f"tr{index}",
            f"{lexicon[authors[index % 3]]} token{index}",
            authors[index % 3],
        ]
        for index in range(18)
    ]
    tests = [
        ["te0", "raven midnight"],
        ["te1", "ancient ocean"],
        ["te2", "castle storm"],
    ]
    _write_csv(public / "train.csv", ("id", "text", "author"), rows)
    _write_csv(public / "test.csv", ("id", "text"), tests)
    _write_csv(
        public / "sample_submission.csv",
        ("id", *authors),
        [[row[0], 1 / 3, 1 / 3, 1 / 3] for row in tests],
    )
    return public


class ReleasedInitialFixtureProvider:
    """A bounded test release: descriptor and execution are the same frozen fixture."""

    SOURCE = """
import numpy as np

def main():
    train_data, test_data = MyDataLoader().get_data()
    labels = 3
    rows = len(test_data['test_ids'])
    return np.full((rows, labels), 1.0 / labels)
""".lstrip()

    def __init__(self):
        self.calls = 0
        self._descriptor = ReleasedBaselineDescriptor.create(
            algorithm_id="released_fixture_initial",
            algorithm_source=self.SOURCE,
            provider_sha256=hashlib.sha256(b"released-fixture-provider-v1").hexdigest(),
        )

    @property
    def descriptor(self):
        return self._descriptor

    def run(self, *, prepared, output_dir, training_seed, threads):
        assert training_seed >= 0 and 1 <= threads <= 8
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        predictions = output_dir / "predictions.json"
        predictions.write_text(
            json.dumps(
                {
                    "algorithm_source_sha256": self.descriptor.algorithm_source_sha256,
                    "rows": prepared.manifest.sample.row_count,
                    "probability": 1 / 3,
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        submission = output_dir / "submission.csv"
        _write_csv(
            submission,
            prepared.manifest.sample.columns,
            [
                [identifier, 1 / 3, 1 / 3, 1 / 3]
                for identifier in prepared.submission_ids
            ],
        )
        return ReleasedBaselineRun(
            descriptor=self.descriptor,
            public_metric_value=math.log(3.0),
            predictions_path=predictions,
            submission_path=submission,
            costs={
                "process_cpu_s": 0.01,
                "wall_s": 0.01,
                "max_rss_mb": 1.0,
                "gpu_s": 0.0,
            },
            sarvam_usage={"input_tokens": 0.0, "output_tokens": 0.0, "inr": 0.0},
        )


class ReleasedTreeContractHarness:
    """Materializes the exact released-tree evidence contract around received source."""

    def __init__(self):
        self.algorithm_sources: list[str] = []
        self.calls = 0

    def __call__(self, spec):
        spec.validate()
        source = spec.algorithm_path.read_text(encoding="utf-8")
        assert "MyDataLoader" in source and "get_data()" in source
        self.algorithm_sources.append(source)
        self.calls += 1

        workspace = spec.run_dir / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        reference = Path(spec.reference_dir).resolve()
        base_loader_source = (
            reference
            / "initial_code"
            / "data_loader_format"
            / spec.task_id
            / "data_loader.py"
        ).read_text(encoding="utf-8")
        base_loader_sha256 = compiler_sha256_text(base_loader_source)
        workspace_sha256 = hashlib.sha256(
            str(workspace.resolve()).encode("utf-8")
        ).hexdigest()
        nodes = spec.run_dir / "logs" / "uct_nodes"
        nodes.mkdir(parents=True, exist_ok=True)
        submission_dir = spec.run_dir / "submission"
        submission_dir.mkdir(parents=True, exist_ok=True)
        sample = (
            spec.data_root
            / spec.task_id
            / "prepared"
            / "public"
            / "sample_submission.csv"
        )
        stages = ("initial", "red", "red", "black", "black")
        paid_records = []
        paid_slots = {"red": 0, "black": 0}
        previous = None
        for index, stage in enumerate(stages):
            node_id = f"node-{index}"
            if stage == "initial":
                loader_source = base_loader_source
                (workspace / f"code_{node_id}_template.py").write_text(
                    source, encoding="utf-8"
                )
            else:
                slot = paid_slots[stage]
                paid_slots[stage] += 1
                context = ProposalContext(
                    task_id=spec.task_id,
                    stage=stage,
                    slot=slot,
                    agent_seed=spec.agent_seed,
                )
                variant_id = variant_catalog(context)[0].variant_id
                compiled = compile_loader(
                    reference_dir=reference,
                    context=context,
                    payload={
                        "proposal": {
                            "variant_id": variant_id,
                            "expected_gain_band": "neutral",
                            "expected_cost_band": "low",
                            "risk_code": "none",
                        }
                    },
                    algorithm_source=source,
                    expected_base_loader_sha256=base_loader_sha256,
                )
                loader_source = compiled.source
                ordinal = len(paid_records) + 1
                paid_records.append(
                    {
                        "assembly_sha256": compiled.receipt["assembly_sha256"],
                        "authoritative_binding_injected": True,
                        "compiled_loader_sha256": compiled.source_sha256,
                        "compiler_grammar_id": COMPILER_GRAMMAR_ID,
                        "compiler_receipt": dict(compiled.receipt),
                        "generation_failure_abstention": False,
                        "http_status": 200,
                        "mixed_content_removed": False,
                        "node_id_sha256": hashlib.sha256(
                            node_id.encode("utf-8")
                        ).hexdigest(),
                        "normalized_response_sha256": hashlib.sha256(
                            f"fixture-normalized:{self.calls}:{ordinal}".encode(
                                "utf-8"
                            )
                        ).hexdigest(),
                        "ordinal": ordinal,
                        "outcome_fields_forwarded": False,
                        "planner_status": compiled.receipt["planner_status"],
                        "proposal_schema_id": PROPOSAL_SCHEMA_ID,
                        "provider_code_accepted": False,
                        "provider_failure_code": None,
                        "request_sha256": hashlib.sha256(
                            (
                                f"fixture-request:{self.calls}:{ordinal}:"
                                f"{stage}:{slot}"
                            ).encode("utf-8")
                        ).hexdigest(),
                        "request_transform_identity": PAID_REQUEST_TRANSFORM_ID,
                        "response_sha256": hashlib.sha256(
                            f"fixture-response:{self.calls}:{ordinal}".encode(
                                "utf-8"
                            )
                        ).hexdigest(),
                        "response_shape": {
                            "choice_count": 1,
                            "completion_tokens": 32,
                            "content_present": False,
                            "finish_reason": "tool_calls",
                            "prompt_tokens": 64,
                            "reasoning_content_present": False,
                            "tool_call_count": 1,
                            "total_tokens": 96,
                        },
                        "slot": slot,
                        "stage": stage,
                        "task_rows_forwarded": False,
                        "typed_plan_valid": True,
                        "variant_id": variant_id,
                        "workspace_sha256": workspace_sha256,
                        "write_authenticated": True,
                        "artifact_sha256_verified": True,
                    }
                )
            (workspace / f"code_{node_id}_dataloader.py").write_text(
                loader_source, encoding="utf-8"
            )
            submission = submission_dir / f"node-{index}.csv"
            shutil.copyfile(sample, submission)
            node = {
                "snapshot_event": "completed",
                "id": node_id,
                "stage": stage,
                "parent": previous,
                "metric": 1.05 - 0.02 * index,
                "maximize": False,
                "is_buggy": False,
                "data_ok": True,
                "data_context": {"fixture_transform": stage, "outcome_blind": True},
                "has_submission": True,
                "submission_file": str(submission.resolve()),
                "code": source,
            }
            (nodes / f"node-{index}.json").write_text(
                json.dumps(node, sort_keys=True), encoding="utf-8"
            )
            previous = node["id"]
        (nodes / "node.json").write_text("{}\n", encoding="utf-8")
        initial_write_record = {
            "artifact_sha256_verified": True,
            "expected_tool_result_count": 2,
            "loader_sha256": base_loader_sha256,
            "node_id_sha256": hashlib.sha256(b"node-0").hexdigest(),
            "template_sha256": spec.expected_algorithm_sha256,
            "workspace_sha256": workspace_sha256,
            "write_authenticated": True,
        }
        initial_write_record["initial_write_record_sha256"] = hashlib.sha256(
            canonical_json(initial_write_record).encode("utf-8")
        ).hexdigest()
        protocol_evidence = {
            "schema_version": 2,
            "role": CONTROL_ADAPTER_ID,
            "identity_label": (
                "DataMaster-compatible outcome-blind typed-plan compiler adapter; "
                "offline released-tree contract fixture"
            ),
            "paid_request_transform_identity": PAID_REQUEST_TRANSFORM_ID,
            "compiler_grammar_id": COMPILER_GRAMMAR_ID,
            "proposal_schema_id": PROPOSAL_SCHEMA_ID,
            "task_id": spec.task_id,
            "agent_seed": spec.agent_seed,
            "algorithm_sha256": spec.expected_algorithm_sha256,
            "released_loader_sha256": base_loader_sha256,
            "workspace_root_sha256": hashlib.sha256(
                str(Path(spec.run_dir).resolve()).encode("utf-8")
            ).hexdigest(),
            "inbound_request_count": 15,
            "inbound_request_sha256": [
                hashlib.sha256(
                    f"fixture-inbound:{self.calls}:{index}".encode("utf-8")
                ).hexdigest()
                for index in range(15)
            ],
            "deterministic_counts": {"initial": 1, "finish": 5, "metric": 5},
            "paid_proposal_count": 4,
            "paid_stage_counts": {"red": 2, "black": 2},
            "paid_request_sha256": [
                record["request_sha256"] for record in paid_records
            ],
            "paid_records": paid_records,
            "initial_write_record": initial_write_record,
            "valid_typed_proposal_count": 4,
            "generation_failure_abstention_count": 0,
            "provider_code_accepted": False,
            "task_rows_forwarded": False,
            "outcome_fields_forwarded": False,
            "unique_node_count": 5,
            "finished_node_count": 5,
            "pending_finish_count": 0,
            "protocol_errors": [],
            "router_request_or_response_content_persisted": False,
        }
        protocol_evidence["evidence_sha256"] = hashlib.sha256(
            canonical_json(protocol_evidence).encode("utf-8")
        ).hexdigest()
        released = {
            "status": "completed",
            "jsmb_playground_class": "DataTreePlayground",
            "jsmb_search_limits": {
                "role": "bounded_released_uct_per_parent_breadth",
                "bounded_red_children_per_parent": 2,
                "bounded_black_children_per_parent": 2,
                "max_completed_nodes": 5,
                "raw_protocol_attempt_upper_bound": 15,
                "paid_sarvam_proposal_upper_bound": 4,
                "control_adapter_identity": CONTROL_ADAPTER_ID,
                "global_stage_count_frame_identity": (
                    "datamaster_compatible_exact_global_counts_1_initial_2_red_2_black_v2"
                ),
                "exact_global_stage_counts_enforced": True,
                "cross_stage_execution_order_claimed": False,
                "descendant_expansion_after_exact_batch": "disabled",
            },
            "jsmb_protocol_router": protocol_evidence,
        }
        audit = audit_released_run(spec, released)
        return {
            "status": "completed",
            "released_result": released,
            "audit": audit,
            "source_decisions": [],
            "costs": {
                "process_cpu_s": 0.02,
                "wall_s": 0.02,
                "max_rss_mb": 2.0,
                "gpu_s": 0.0,
            },
            "sarvam_usage": {"input_tokens": 0.0, "output_tokens": 0.0, "inr": 0.0},
        }


def _config(
    tmp_path: Path, *, planner_mode="deterministic_mock", planner_transport=None
):
    data_root = tmp_path / "data"
    _spooky_public(data_root)
    baseline = ReleasedInitialFixtureProvider()
    datamaster = ReleasedTreeContractHarness()
    reference = Path(__file__).parents[1] / "references" / "DataMaster"
    config = ProductionConfig(
        task_id=TASK,
        agent_seed=0,
        training_seed=701,
        data_root=data_root,
        output_root=tmp_path / "track-a",
        reference_dir=reference,
        planner_mode=planner_mode,
        planner_transport=planner_transport,
        baseline_provider=baseline,
        datamaster_runner=datamaster,
        allow_unmetered_mock=True,
        fidelity="full",
        threads=1,
        joint_budget_s=10000.0,
        # Five model-cross cells, one anchor-data cell, then one direct interaction.
        joint_max_steps=7,
        expected_cell_cost_s=1.0,
    )
    return config, baseline, datamaster


def _approved_source_root(data_root: Path, root: Path) -> Path:
    card, _manifest = build_outcome_blind_task_card(data_root, TASK)
    materialized = root / "verified-source"
    materialized.mkdir(parents=True)
    content = b"public literary sentence,cc-by source\n"
    data_path = materialized / "data.csv"
    data_path.write_bytes(content)
    content_sha = stable_hash(
        [{"path": "data.csv", "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}]
    )
    evidence = root / "evidence"
    evidence.mkdir()
    license_path = evidence / "LICENSE.txt"
    license_path.write_text("CC BY 4.0 public licence\n", encoding="utf-8")
    source_manifest_path = evidence / "source_manifest.json"
    source_manifest_path.write_text(
        canonical_json(
            {
                "schema_version": 1,
                "catalog_record_id": "fixture-public-literary",
                "content_sha256": content_sha,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    overlap_path = evidence / "overlap_audit.json"
    overlap_path.write_text(
        canonical_json(
            {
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
        )
        + "\n",
        encoding="utf-8",
    )
    candidate = SourceCandidate.create(
        catalog_id="uci",
        catalog_record_id="fixture-public-literary",
        catalog_endpoint="https://archive.ics.uci.edu/api/datasets",
        source_uri="https://archive.ics.uci.edu/dataset/fixture-public-literary",
        source_name="public literary fixture",
        origin_kind="official_dataset",
        modality="text",
        label_schema=("EAP", "HPL", "MWS"),
        languages=("en",),
        license_id="cc-by-4.0",
        estimated_bytes=len(content),
        file_names=("data.csv",),
        is_competition_rehost=False,
        contains_solution_files=False,
        contains_test_label_files=False,
        exact_overlap_count=0,
        near_duplicate_count=0,
        near_duplicate_threshold=card.near_duplicate_threshold,
        content_sha256=content_sha,
        provenance_sha256=hashlib.sha256(b"fixture-provenance").hexdigest(),
        license_text_sha256=hashlib.sha256(license_path.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(source_manifest_path.read_bytes()).hexdigest(),
        overlap_audit_sha256=hashlib.sha256(overlap_path.read_bytes()).hexdigest(),
    )
    unsigned_artifact = {
        "candidate": candidate.to_dict(),
        "materialized_path": "verified-source",
        "license_path": "evidence/LICENSE.txt",
        "source_manifest_path": "evidence/source_manifest.json",
        "overlap_audit_path": "evidence/overlap_audit.json",
    }
    artifact = {
        **unsigned_artifact,
        "approval_sha256": stable_hash(unsigned_artifact),
    }
    unsigned_root = {
        "schema_version": 1,
        "task_card_id": card.card_id,
        "artifacts": [artifact],
    }
    (root / "approved_sources.json").write_text(
        canonical_json({**unsigned_root, "root_sha256": stable_hash(unsigned_root)})
        + "\n",
        encoding="utf-8",
    )
    return root


def _joint_context(config: ProductionConfig, bundle, root: Path) -> ArmContext:
    return ArmContext(
        task_id=TASK,
        metric_name=bundle.prepared.task.metric_name,
        metric_direction=bundle.prepared.task.metric_direction,
        arm="JOINT",
        system_definition="test joint public OOF mechanism",
        agent_seed=config.agent_seed,
        training_seed=config.training_seed,
        public_data_dir=bundle.block_spec.public_data_dir,
        output_dir=root,
        memory=ArmMemory("JOINT", root / "memory/events.jsonl"),
        model_generator_sha256=config.model_generator_sha256,
        data_generator_sha256=config.data_generator_sha256,
    )


def test_spooky_production_pipeline_closes_all_arms_and_binds_real_manifests(
    tmp_path: Path,
):
    config, baseline, datamaster = _config(tmp_path)
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    result = run_track_a_block(bundle.block_spec, bundle.executors)

    assert {closed.arm for closed in result.closed_runs} == {
        "B0",
        "M",
        "D",
        "SEQ",
        "JOINT",
    }
    assert all(closed.submission_sha256 for closed in result.closed_runs)
    joint_observations = [row for row in result.observations if row.arm == "JOINT"]
    # The root is always measured and U3 may confidence-stop before the hard cap.
    assert 2 <= len(joint_observations) <= config.joint_max_steps + 1
    decisions = result.block_root / "arms/JOINT/u3_decisions/decisions.jsonl"
    assert decisions.is_file()
    assert decisions.read_text(encoding="utf-8").strip()
    assert baseline.calls == 2  # Released B0 is confined to the B0 and D arms.
    # D + SEQ + at most two JOINT trees.  The deterministic control adapter
    # leaves four paid red/black proposals per real released traversal, so the
    # entire block stays within the shared 16-call task/seed profile.
    assert 3 <= datamaster.calls <= 4
    assert datamaster.calls * 4 <= 16
    assert any(
        "JSMB_PLUGIN_SHA256" in source for source in datamaster.algorithm_sources
    )
    prior_files = list(
        (result.block_root / "mechanisms" / "profiles").glob(
            "*/scheduler-priors.json"
        )
    )
    assert len(prior_files) == 1
    prior = json.loads(prior_files[0].read_text(encoding="utf-8"))
    assert prior["artifact_type"] == "scheduler_prior_bundle"
    assert any(
        row["prior_basis"].startswith("explicit_valuation_abstention:")
        for row in prior["cells"]
    )
    checkpoint_binding = json.loads(
        (
            result.block_root
            / "arms/SEQ/production/sequential/checkpoint_decision_binding.json"
        ).read_text(encoding="utf-8")
    )
    assert checkpoint_binding["action"] == "retrain_from_scratch"
    assert checkpoint_binding["checkpoint_inheritance_used"] is False

    data_manifests = list(result.block_root.glob("arms/**/data_state_manifest.json"))
    algorithm_manifests = list(
        result.block_root.glob("arms/**/algorithm_manifest.json")
    )
    bindings = list(result.block_root.glob("arms/**/logical_state_binding.json"))
    assert len(data_manifests) >= 3
    assert len(algorithm_manifests) >= 1
    assert len(bindings) >= 3
    producer_identities = {
        json.loads(path.read_text(encoding="utf-8"))["producer_identity"]
        for path in data_manifests
    }
    assert "datamaster_compatible" in producer_identities
    assert "released_datamaster" not in producer_identities
    for closed in result.closed_runs:
        artifact = result.block_root / "arms" / closed.arm / "closed" / "submission.csv"
        validation = validate_submission(artifact, bundle.prepared.manifest)
        assert validation.submission_sha256 == closed.submission_sha256
        assert validation.score_accessed is False

    calls_before_resume = datamaster.calls
    resumed = run_track_a_block(bundle.block_spec, bundle.executors)
    assert set(resumed.resumed_arms) == {"B0", "M", "D", "SEQ", "JOINT"}
    assert datamaster.calls == calls_before_resume


def test_paid_datamaster_protocol_failure_is_metered_in_closed_observation(
    tmp_path: Path,
) -> None:
    class PaidProtocolFailure(RuntimeError):
        pass

    meter = {
        "calls": 0,
        "input_tokens": 0.0,
        "output_tokens": 0.0,
        "inr": 0.0,
    }

    def usage_snapshot():
        return {
            "input_tokens": meter["input_tokens"],
            "output_tokens": meter["output_tokens"],
            "inr": meter["inr"],
        }

    def failing_released_tree(spec):
        meter["calls"] += 1
        meter["input_tokens"] += 400.0
        meter["output_tokens"] += 40.0
        meter["inr"] += 0.4
        spec.result_out.parent.mkdir(parents=True, exist_ok=True)
        spec.result_out.write_text('{"status":"completed"}\n', encoding="utf-8")
        raise PaidProtocolFailure("PROVIDER_BODY_SENTINEL_MUST_NOT_PERSIST")

    config, _baseline, _datamaster = _config(tmp_path)
    config = dataclasses_replace(
        config,
        datamaster_runner=failing_released_tree,
        datamaster_usage_snapshot=usage_snapshot,
        allow_unmetered_mock=False,
    )
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    production = ProductionTrackA(config, bundle.prepared)

    def unrelated_arm_failure(context: ArmContext) -> PublicExecutionResult:
        origins = {
            "B0": ("released_initial", "original"),
            "M": ("a_open", "original"),
            "SEQ": ("a_open", "released_datamaster"),
        }
        algorithm_origin, data_origin = origins[context.arm]
        return PublicExecutionResult.failure(
            algorithm_id=f"fixture_failed_algorithm_{context.arm}",
            data_state_id=f"fixture_failed_data_{context.arm}",
            algorithm_origin=algorithm_origin,
            data_origin=data_origin,
            failure_class="FixtureFailure",
            failure_message="Fixture arm intentionally closed as a failure.",
            model_generator_sha256=(
                context.model_generator_sha256
                if context.arm in {"M", "SEQ"}
                else None
            ),
            data_generator_sha256=(
                context.data_generator_sha256 if context.arm == "SEQ" else None
            ),
        )

    def failed_joint_plan(_context):
        raise RuntimeError("fixture joint plan is intentionally unavailable")

    executors = TrackAExecutors(
        b0=unrelated_arm_failure,
        model=unrelated_arm_failure,
        data=production.data,
        sequential=unrelated_arm_failure,
        joint_plan=failed_joint_plan,
        joint_cell=lambda _context, _cell: None,
        validate_submission=lambda _context, _submission: None,
    )
    result = run_track_a_block(bundle.block_spec, executors)
    observation = next(row for row in result.observations if row.arm == "D")
    assert observation.status == "failed"
    assert observation.failure_class == "PaidProtocolFailure"
    assert observation.sarvam_usage == {
        "input_tokens": 400.0,
        "output_tokens": 40.0,
        "inr": 0.4,
    }
    assert observation.costs["process_cpu_s"] >= 0.01
    assert observation.costs["wall_s"] >= 0.01

    failure_receipt_path = (
        result.block_root
        / "arms/D/production/data/datamaster/production_failure_receipt.json"
    )
    baseline_receipt_path = (
        result.block_root
        / "arms/D/production/data/datamaster/production_metering_baseline.json"
    )
    failure_receipt = json.loads(failure_receipt_path.read_text(encoding="utf-8"))
    baseline_receipt = json.loads(
        baseline_receipt_path.read_text(encoding="utf-8")
    )
    assert failure_receipt["schema_version"] == 2
    assert failure_receipt["receipt_role"] == (
        "content_free_failed_datamaster_metering"
    )
    assert failure_receipt["usage_source"] == (
        "budget_forwarder_cumulative_ledger_delta"
    )
    assert failure_receipt["request_or_response_content_persisted"] is False
    assert failure_receipt["sarvam_usage"] == observation.sarvam_usage
    assert failure_receipt["metering_baseline_sha256"] == hashlib.sha256(
        baseline_receipt_path.read_bytes()
    ).hexdigest()
    assert baseline_receipt["receipt_role"] == (
        "content_free_datamaster_metering_baseline"
    )
    assert baseline_receipt["sarvam_usage_before"] == {
        "input_tokens": 0.0,
        "output_tokens": 0.0,
        "inr": 0.0,
    }
    assert baseline_receipt["request_or_response_content_persisted"] is False
    assert "PROVIDER_BODY_SENTINEL" not in failure_receipt_path.read_text(
        encoding="utf-8"
    )
    assert all(
        "PROVIDER_BODY_SENTINEL" not in path.read_text(encoding="utf-8")
        for path in result.block_root.rglob("*.json*")
        if path.is_file()
    )

    calls_before_resume = meter["calls"]
    replay_root = result.block_root / "arms/D"
    replay_context = ArmContext(
        task_id=TASK,
        metric_name=bundle.prepared.task.metric_name,
        metric_direction=bundle.prepared.task.metric_direction,
        arm="D",
        system_definition="released initial plus released DataMaster",
        agent_seed=config.agent_seed,
        training_seed=config.training_seed,
        public_data_dir=bundle.block_spec.public_data_dir,
        output_dir=replay_root,
        memory=ArmMemory("D", replay_root / "memory/events.jsonl"),
        model_generator_sha256=config.model_generator_sha256,
        data_generator_sha256=config.data_generator_sha256,
    )
    replayed = production.data(replay_context)
    assert replayed.sarvam_usage == observation.sarvam_usage
    assert meter["calls"] == calls_before_resume

    resumed = run_track_a_block(bundle.block_spec, executors)
    assert "D" in resumed.resumed_arms
    assert meter["calls"] == calls_before_resume

    tampered = json.loads(failure_receipt_path.read_text(encoding="utf-8"))
    tampered["sarvam_usage"]["inr"] = 0.0
    failure_receipt_path.write_text(
        json.dumps(tampered, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ProductionResumeError, match="metering receipt changed"):
        production.data(replay_context)
    assert meter["calls"] == calls_before_resume


def test_interrupted_datamaster_recovers_ledger_delta_without_paid_retry(
    tmp_path: Path,
) -> None:
    meter = {
        "calls": 0,
        "input_tokens": 0.0,
        "output_tokens": 0.0,
        "inr": 0.0,
    }

    def usage_snapshot():
        return {
            "input_tokens": meter["input_tokens"],
            "output_tokens": meter["output_tokens"],
            "inr": meter["inr"],
        }

    def interrupted_released_tree(spec):
        meter["calls"] += 1
        meter["input_tokens"] += 321.0
        meter["output_tokens"] += 23.0
        meter["inr"] += 0.25
        raise KeyboardInterrupt("PROVIDER_INTERRUPT_SENTINEL_MUST_NOT_PERSIST")

    config, _baseline, _datamaster = _config(tmp_path)
    config = dataclasses_replace(
        config,
        datamaster_runner=interrupted_released_tree,
        datamaster_usage_snapshot=usage_snapshot,
        allow_unmetered_mock=False,
    )
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    production = ProductionTrackA(config, bundle.prepared)
    arm_root = tmp_path / "interrupted-datamaster-arm"
    context = ArmContext(
        task_id=TASK,
        metric_name=bundle.prepared.task.metric_name,
        metric_direction=bundle.prepared.task.metric_direction,
        arm="D",
        system_definition="released initial plus released DataMaster",
        agent_seed=config.agent_seed,
        training_seed=config.training_seed,
        public_data_dir=bundle.block_spec.public_data_dir,
        output_dir=arm_root,
        memory=ArmMemory("D", arm_root / "memory/events.jsonl"),
        model_generator_sha256=config.model_generator_sha256,
        data_generator_sha256=config.data_generator_sha256,
    )

    with pytest.raises(KeyboardInterrupt):
        production.data(context)
    assert meter["calls"] == 1
    metering_root = arm_root / "production/data/datamaster"
    baseline_path = metering_root / "production_metering_baseline.json"
    failure_path = metering_root / "production_failure_receipt.json"
    assert baseline_path.is_file()
    assert not failure_path.exists()

    recovered = production.data(context)
    assert recovered.status == "failed"
    assert recovered.failure_class == "InterruptedDataMasterAttempt"
    assert recovered.sarvam_usage == {
        "input_tokens": 321.0,
        "output_tokens": 23.0,
        "inr": 0.25,
    }
    assert meter["calls"] == 1
    assert failure_path.is_file()
    assert "PROVIDER_INTERRUPT_SENTINEL" not in failure_path.read_text(
        encoding="utf-8"
    )

    replayed = production.data(context)
    assert replayed.sarvam_usage == recovered.sarvam_usage
    assert meter["calls"] == 1

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline["sarvam_usage_before"]["inr"] = 0.01
    baseline_path.write_text(
        json.dumps(baseline, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ProductionResumeError, match="baseline changed"):
        production.data(context)
    assert meter["calls"] == 1


def test_completed_datamaster_trees_use_disjoint_cumulative_ledger_deltas(
    tmp_path: Path,
) -> None:
    config, baseline, released_tree = _config(tmp_path)
    meter = {
        "calls": 0,
        "input_tokens": 0.0,
        "output_tokens": 0.0,
        "inr": 0.0,
    }

    def usage_snapshot():
        return {
            "input_tokens": meter["input_tokens"],
            "output_tokens": meter["output_tokens"],
            "inr": meter["inr"],
        }

    def metered_released_tree(spec):
        meter["calls"] += 1
        meter["input_tokens"] += 100.0
        meter["output_tokens"] += 10.0
        meter["inr"] += 0.125
        payload = dict(released_tree(spec))
        payload.pop("sarvam_usage")
        return payload

    config = dataclasses_replace(
        config,
        baseline_provider=baseline,
        datamaster_runner=metered_released_tree,
        datamaster_usage_snapshot=usage_snapshot,
    )
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    production = ProductionTrackA(config, bundle.prepared)
    result = run_track_a_block(bundle.block_spec, production.bundle)
    datamaster_observations = [
        observation
        for observation in result.observations
        if observation.data_state_id == production.datamaster_state_id
        and observation.status == "complete"
    ]
    assert len(datamaster_observations) == meter["calls"]
    assert meter["calls"] == released_tree.calls
    assert all(
        observation.sarvam_usage
        == {"input_tokens": 100.0, "output_tokens": 10.0, "inr": 0.125}
        for observation in datamaster_observations
    )
    assert sum(
        observation.sarvam_usage["input_tokens"]
        for observation in datamaster_observations
    ) == meter["input_tokens"]
    assert sum(
        observation.sarvam_usage["output_tokens"]
        for observation in datamaster_observations
    ) == meter["output_tokens"]
    assert sum(
        observation.sarvam_usage["inr"]
        for observation in datamaster_observations
    ) == meter["inr"]

    baselines = sorted(
        json.loads(path.read_text(encoding="utf-8"))["sarvam_usage_before"]["inr"]
        for path in result.block_root.glob(
            "arms/**/datamaster/production_metering_baseline.json"
        )
    )
    assert baselines == [0.125 * index for index in range(meter["calls"])]

    calls_before_resume = meter["calls"]
    resumed = run_track_a_block(bundle.block_spec, production.bundle)
    assert set(resumed.resumed_arms) == {"B0", "M", "D", "SEQ", "JOINT"}
    assert meter["calls"] == calls_before_resume

    d_root = result.block_root / "arms/D"
    d_context = ArmContext(
        task_id=TASK,
        metric_name=bundle.prepared.task.metric_name,
        metric_direction=bundle.prepared.task.metric_direction,
        arm="D",
        system_definition="released initial plus released DataMaster",
        agent_seed=config.agent_seed,
        training_seed=config.training_seed,
        public_data_dir=bundle.block_spec.public_data_dir,
        output_dir=d_root,
        memory=ArmMemory("D", d_root / "memory/events.jsonl"),
        model_generator_sha256=config.model_generator_sha256,
        data_generator_sha256=config.data_generator_sha256,
    )
    replayed_d = production.data(d_context)
    assert replayed_d.status == "complete"
    assert replayed_d.sarvam_usage["inr"] == 0.125
    assert meter["calls"] == calls_before_resume

    d_baseline_path = (
        d_root / "production/data/datamaster/production_metering_baseline.json"
    )
    d_baseline = json.loads(d_baseline_path.read_text(encoding="utf-8"))
    d_baseline["sarvam_usage_before"]["inr"] += 0.001
    unsigned = dict(d_baseline)
    unsigned.pop("receipt_sha256")
    canonical_unsigned = json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    d_baseline["receipt_sha256"] = hashlib.sha256(
        canonical_unsigned.encode("utf-8")
    ).hexdigest()
    d_baseline_path.write_text(
        json.dumps(
            d_baseline,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ProductionResumeError, match="lost its metering baseline"):
        production.data(d_context)
    assert meter["calls"] == calls_before_resume


def test_manager_designer_transport_is_injected_without_changing_producer_identity(
    tmp_path: Path,
):
    base_config, baseline, datamaster = _config(tmp_path)
    preliminary = build_production_bundle(
        base_config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    transport = build_mock_transport(
        ProductionTrackA(base_config, preliminary.prepared).task_context,
        base_config.agent_seed,
    )
    config = dataclasses_replace(
        base_config,
        planner_mode="manager_designer",
        planner_transport=transport,
        baseline_provider=baseline,
        datamaster_runner=datamaster,
        output_root=tmp_path / "live-planner-track-a",
    )
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    production = ProductionTrackA(config, bundle.prepared)
    arm_dir = tmp_path / "joint-plan-arm"
    context = ArmContext(
        task_id=TASK,
        metric_name=bundle.prepared.task.metric_name,
        metric_direction=bundle.prepared.task.metric_direction,
        arm="JOINT",
        system_definition="test joint planner injection",
        agent_seed=0,
        training_seed=701,
        public_data_dir=bundle.block_spec.public_data_dir,
        output_dir=arm_dir,
        memory=ArmMemory("JOINT", arm_dir / "memory/events.jsonl"),
        model_generator_sha256=config.model_generator_sha256,
        data_generator_sha256=config.data_generator_sha256,
    )
    plan = production.joint_plan(context)
    assert len(plan.algorithms) == 5
    assert plan.anchor_algorithm_id in plan.algorithms
    assert production._joint_compiled[plan.anchor_algorithm_id].candidate_id == "anchor"
    assert set(plan.algorithm_origins.values()) == {"a_open"}
    assert baseline.calls == 0
    assert len(transport.calls) == 2
    assert (
        "official_aibuildai"
        not in (arm_dir / "production/joint_plan/lattice.json").read_text()
    )


def test_joint_anchor_oof_is_measured_once_before_prior_and_honestly_abstains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config, baseline, _datamaster = _config(tmp_path)
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    production = ProductionTrackA(config, bundle.prepared)
    context = _joint_context(config, bundle, tmp_path / "joint-oof-arm")
    calls = 0
    original = AOpenPhysicalBridge.evaluate

    def counted(self, request):
        nonlocal calls
        calls += 1
        return original(self, request)

    monkeypatch.setattr(AOpenPhysicalBridge, "evaluate", counted)
    plan = production.joint_plan(context)
    assert calls == 1
    root = production.joint_cell(
        context, (plan.anchor_algorithm_id, plan.baseline_data_id)
    )
    assert root.status == "complete"
    assert production.joint_cell(
        context, (plan.anchor_algorithm_id, plan.baseline_data_id)
    ) == root
    assert calls == 1
    assert baseline.calls == 0

    prior = production._joint_prior_receipt
    assert prior is not None
    data_rows = [
        row
        for row in prior.bundle.cells
        if row.data_state_id != plan.baseline_data_id
    ]
    assert data_rows
    assert all(
        row.prior_basis
        == "explicit_valuation_abstention:no_eligible_external_source"
        for row in data_rows
    )
    receipt_path = (
        context.output_dir
        / "production/joint_plan/mechanism_provider_receipt.json"
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["anchor_public_evaluation_sha256"] == (
        production._joint_anchor_evidence.public_evaluation_sha256
    )
    assert receipt["source_or_public_row_content_persisted"] is False
    assert "no_eligible_external_source" in receipt_path.read_text(encoding="utf-8")


def test_approved_source_receipts_drive_only_anchor_oof_coverage_prior(tmp_path: Path):
    config, _baseline, _datamaster = _config(tmp_path)
    approved = _approved_source_root(config.data_root, tmp_path / "approved")
    config = dataclasses_replace(
        config,
        approved_sources_root=approved,
        output_root=tmp_path / "approved-track-a",
    )
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    production = ProductionTrackA(config, bundle.prepared)
    context = _joint_context(config, bundle, tmp_path / "approved-joint-arm")
    plan = production.joint_plan(context)
    prior = production._joint_prior_receipt
    assert prior is not None
    anchor_data = next(
        row
        for row in prior.bundle.cells
        if row.algorithm_id == plan.anchor_algorithm_id
        and row.data_state_id != plan.baseline_data_id
    )
    assert anchor_data.prior_basis == (
        "training_free_oof_source_coverage_then_public_reward_correction"
    )
    assert anchor_data.coverage_valuation is not None
    nonanchor_data = [
        row
        for row in prior.bundle.cells
        if row.algorithm_id != plan.anchor_algorithm_id
        and row.data_state_id != plan.baseline_data_id
    ]
    assert nonanchor_data
    assert all(
        row.prior_basis
        == "explicit_valuation_abstention:anchor_transfer_uncalibrated"
        for row in nonanchor_data
    )
    context_payload = prior.bundle.public_context
    assert context_payload["eligible_source_count"] == 1
    assert context_payload["source_labels_parsed"] is False
    source_receipt = context_payload["approved_source_receipts"][0]
    assert source_receipt["license_id"] == "cc-by-4.0"
    assert source_receipt["overlap_audit_sha256"]
    mechanism_path = (
        context.output_dir
        / "production/joint_plan/mechanism_provider_receipt.json"
    )
    mechanism_text = mechanism_path.read_text(encoding="utf-8")
    assert str(approved) not in mechanism_text
    assert "public literary sentence" not in mechanism_text


def test_approved_source_mutation_after_freeze_fails_closed(tmp_path: Path):
    config, _baseline, _datamaster = _config(tmp_path)
    approved = _approved_source_root(config.data_root, tmp_path / "approved-tamper")
    config = dataclasses_replace(
        config,
        approved_sources_root=approved,
        output_root=tmp_path / "tamper-track-a",
    )
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    production = ProductionTrackA(config, bundle.prepared)
    context = _joint_context(config, bundle, tmp_path / "tamper-joint-arm")
    (approved / "verified-source/data.csv").write_bytes(b"changed after approval\n")
    with pytest.raises(ProductionResumeError, match="failed re-verification"):
        production.joint_plan(context)


def dataclasses_replace(value, **changes):
    import dataclasses

    return dataclasses.replace(value, **changes)


def test_missing_released_baseline_fails_closed_instead_of_using_aopen(tmp_path: Path):
    config, _baseline, datamaster = _config(tmp_path)
    config = dataclasses_replace(config, baseline_provider=None)
    bundle = build_production_bundle(
        config,
        environment_sha256=ENVIRONMENT,
        dependencies_sha256=DEPENDENCIES,
    )
    production = ProductionTrackA(config, bundle.prepared)
    arm_dir = tmp_path / "missing-baseline-arm"
    context = ArmContext(
        task_id=TASK,
        metric_name=bundle.prepared.task.metric_name,
        metric_direction=bundle.prepared.task.metric_direction,
        arm="B0",
        system_definition="released initial only",
        agent_seed=0,
        training_seed=701,
        public_data_dir=bundle.block_spec.public_data_dir,
        output_dir=arm_dir,
        memory=ArmMemory("B0", arm_dir / "memory/events.jsonl"),
        model_generator_sha256=config.model_generator_sha256,
        data_generator_sha256=config.data_generator_sha256,
    )
    with pytest.raises(ProductionWiringError, match="refusing an A-open substitute"):
        production.b0(context)
