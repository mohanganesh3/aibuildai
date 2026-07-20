from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import subprocess
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml

from src.jsmb_datamaster import (
    BoundedLimits,
    DataMasterLaunchError,
    DataMasterRunSpec,
    audit_released_run,
    build_child_environment,
    preflight_datamaster_control_plane,
    render_bounded_config,
    resolve_task_config,
    sha256_file,
    validate_reference,
)
from src import jsmb_datamaster


def _fake_reference(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "DataMaster"
    required = [
        "run.py",
        "playground/data_master/core/playground.py",
        "playground/search_dataset_tools/operate_submission.py",
        "playground/search_dataset_tools/operate_submission/for_datanode.py",
        "playground/search_dataset_tools/operate_submission/_submission_utils.py",
        "configs/data_master/json_configs/spooky-author-identification/node.json",
        "playground/data_master/prompts/initial/system_prompt.md",
        "playground/data_master/prompts/initial/user_prompt.md",
    ]
    for relative in required:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "fixture": {
                                "command": "python",
                                "args": [
                                    "playground/search_dataset_tools/operate_submission/for_datanode.py"
                                ],
                                "env": {
                                    "ML_MASTER_DATA_ROOT": "${DATA_ROOT}",
                                    "ML_MASTER_GRADING_SERVERS": "http://127.0.0.1:1",
                                    "KAGGLE_TOKEN": "must-not-survive",
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
        else:
            path.write_text(f"# {relative}\n", encoding="utf-8")
    (
        root
        / "playground/search_dataset_tools/operate_submission/_submission_utils.py"
    ).write_text("MARKER = 1\n", encoding="utf-8")
    config = {
        "exp_id": "spooky-author-identification",
        "data_root": "${DATA_ROOT}",
        "llm": {
            "local_sglang": {
                "provider": "openai",
                "model": "other",
                "api_key": "${LLM_API_KEY}",
                "base_url": "${LLM_BASE_URL}",
                "max_tokens": 9999,
                "max_retries": 3,
            },
            "default": "local_sglang",
        },
        "agents": {
            "initial": {
                "max_turns": 20,
                "tools": {
                    "mcp": "../../json_configs/spooky-author-identification/node.json"
                },
                "system_prompt_file": "../../prompts/initial/system_prompt.md",
                "user_prompt_file": "../../prompts/initial/user_prompt.md",
            },
            "red": {"max_turns": 50},
            "black": {"max_turns": 50},
            "metric": {"max_turns": 4},
        },
        "session": {
            "type": "local",
            "local": {"timeout": 2000, "parallel": {"enabled": True, "max_parallel": 4}},
        },
        "llm_output": {},
        "logging": {},
        "grading_servers": ["http://127.0.0.1:1"],
        "max_steps": 150,
        "mcp": {
            "config_file": "../../json_configs/spooky-author-identification/node.json"
        },
    }
    config_path = (
        root
        / "configs/data_master/yaml_configs/spooky-author-identification"
        / "config_spooky-author-identification.yaml"
    )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "fixture"], check=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return root, head


def _spec(tmp_path: Path, reference: Path) -> DataMasterRunSpec:
    data_root = tmp_path / "data"
    description = data_root / "spooky-author-identification/prepared/public/description.md"
    description.parent.mkdir(parents=True)
    description.write_text("fixture", encoding="utf-8")
    algorithm = tmp_path / "algorithm.py"
    algorithm.write_text("def main():\n    return 1\n", encoding="utf-8")
    return DataMasterRunSpec(
        task_id="spooky-author-identification",
        agent_seed=1,
        reference_dir=reference,
        data_root=data_root,
        algorithm_path=algorithm,
        expected_algorithm_sha256=sha256_file(algorithm),
        config_out=tmp_path / "bounded.yaml",
        run_dir=tmp_path / "run",
        result_out=tmp_path / "result.json",
        profile_id="jsmb-datamaster-spooky-seed1",
        gpu_device=2,
    )


def test_limits_and_spec_fail_closed(tmp_path: Path):
    with pytest.raises(DataMasterLaunchError):
        BoundedLimits(max_steps=9).validate()
    with pytest.raises(DataMasterLaunchError, match="shared task/seed profile cap"):
        BoundedLimits(max_llm_calls=14).validate()
    with pytest.raises(DataMasterLaunchError, match="exactly two"):
        BoundedLimits(min_red_nodes=1).validate()
    reference, _ = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)
    bad = dataclasses_replace(spec, expected_algorithm_sha256="0" * 64)
    with pytest.raises(DataMasterLaunchError, match="hash mismatch"):
        bad.validate()


def test_released_breadth_fields_are_recorded_as_per_parent_not_global(
    tmp_path: Path, monkeypatch
):
    reference, _ = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)

    class ReleasedConfig:
        def __init__(self):
            self.num_red = 1
            self.num_black = 5

    class ReleasedPlayground:
        def _select_stages_batch(self, _target, _config):
            return [("released", "", "", "")]

        def _expand_after_node_completion(self, *_args, **_kwargs):
            return "released-expansion"

    released_constructor = ReleasedConfig
    module = types.SimpleNamespace(
        UCTSearchConfig=released_constructor,
        DataTreePlayground=ReleasedPlayground,
    )
    monkeypatch.setattr(
        jsmb_datamaster.importlib,
        "import_module",
        lambda name: module
        if name == "playground.data_master.core.playground"
        else None,
    )
    with jsmb_datamaster._bounded_released_search_config(spec) as record:
        bounded = module.UCTSearchConfig()
        assert (bounded.num_red, bounded.num_black) == (2, 2)
        assert record["role"] == "bounded_released_uct_per_parent_breadth"
        assert record["semantics"].endswith("not_global_counts")
        assert record["released_default_red_children_per_parent"] == 1
        assert record["released_default_black_children_per_parent"] == 5
        assert record["global_minimum_completed_nodes"] == {
            "initial": 1,
            "red": 2,
            "black": 2,
        }
        assert record["max_completed_nodes"] == 5
        assert record["raw_protocol_attempt_upper_bound"] == 15
        assert record["paid_sarvam_proposal_upper_bound"] == 4
        assert record["exact_global_stage_counts_enforced"] is True
        assert record["cross_stage_execution_order_claimed"] is False
        playground = ReleasedPlayground()
        target = types.SimpleNamespace(stage="initial", code="source", stdout="output")
        assert [row[0] for row in playground._select_stages_batch(target, bounded)] == [
            "red",
            "red",
            "black",
            "black",
        ]
        assert playground._expand_after_node_completion() is None
    assert module.UCTSearchConfig is released_constructor
    restored = ReleasedPlayground()
    assert restored._select_stages_batch(None, None)[0][0] == "released"
    assert restored._expand_after_node_completion() == "released-expansion"


def dataclasses_replace(value, **changes):
    import dataclasses

    return dataclasses.replace(value, **changes)


def test_reference_pin_and_task_resolution(tmp_path: Path):
    reference, head = _fake_reference(tmp_path)
    contract = validate_reference(reference, expected_commit=head)
    assert contract["commit"] == head
    assert resolve_task_config(reference, "spooky-author-identification").is_file()
    with pytest.raises(DataMasterLaunchError, match="commit drift"):
        validate_reference(reference, expected_commit="0" * 40)


def test_render_bounded_config(tmp_path: Path, monkeypatch):
    reference, head = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)
    monkeypatch.setattr("src.jsmb_datamaster.PINNED_DATAMASTER_COMMIT", head)
    # render_bounded_config's default argument was bound at definition time; patch validator instead.
    monkeypatch.setattr(
        "src.jsmb_datamaster.validate_reference",
        lambda root: validate_reference(root, expected_commit=head),
    )
    record = render_bounded_config(spec)
    payload = yaml.safe_load(spec.config_out.read_text(encoding="utf-8"))
    assert record["config_sha256"] == sha256_file(spec.config_out)
    assert payload["max_steps"] == 5
    assert payload["session"]["local"]["parallel"]["enabled"] is False
    expected_public = (
        spec.data_root.resolve()
        / "spooky-author-identification"
        / "prepared"
        / "public"
    )
    assert payload["session"]["local"]["symlinks"] == {
        str(expected_public): "input"
    }
    assert payload["session"]["local"]["gpu_devices"] == ["2"]
    assert payload["llm"]["local_sglang"]["model"] == "sarvam-105b"
    assert payload["llm"]["local_sglang"]["max_retries"] == 1
    assert payload["llm"]["local_sglang"]["max_tokens"] == 4096
    assert payload["agents"]["initial"]["max_turns"] == 2
    assert payload["agents"]["red"]["max_turns"] == 2
    assert payload["agents"]["black"]["max_turns"] == 2
    assert payload["agents"]["metric"]["max_turns"] == 1
    accounting = payload["jsmb_contract"]["llm_proposal_accounting"]
    assert accounting == {
        "node_agent_max_turns": 2,
        "metric_agent_max_turns": 1,
        "raw_protocol_attempts_per_completed_node_upper_bound": 3,
        "completed_node_cap": 5,
        "raw_protocol_attempt_upper_bound": 15,
        "paid_sarvam_proposal_upper_bound_per_tree": 4,
        "maximum_released_trees_per_shared_profile": 4,
        "shared_forwarder_paid_call_cap": 16,
        "initial_generation_mode": "deterministic_supplied_algorithm_and_pinned_loader",
        "tool_followup_mode": "deterministic_local_finish",
        "metric_parse_mode": "deterministic_local_public_marker",
        "control_adapter_identity": jsmb_datamaster.CONTROL_ADAPTER_ID,
        "http_attempts_per_turn": 1,
    }
    assert payload["jsmb_contract"]["released_tree_semantics"] == {
        "num_red_and_num_black_scope": "per_parent_child_ceiling",
        "global_stage_count_frame_identity": (
            "datamaster_compatible_exact_global_counts_1_initial_2_red_2_black_v2"
        ),
        "cross_stage_execution_order_claimed": False,
        "descendant_expansion_after_exact_batch": "disabled",
        "global_completion_gate": {"initial": 1, "red": 2, "black": 2},
        "smallest_legitimate_completed_tree_nodes": 5,
    }
    expected_mcp = (
        reference
        / "configs/data_master/json_configs/spooky-author-identification/node.json"
    ).resolve()
    bounded_mcp = Path(payload["mcp"]["config_file"])
    assert bounded_mcp.is_file()
    assert payload["agents"]["initial"]["tools"]["mcp"] == str(bounded_mcp)
    bounded_payload = json.loads(bounded_mcp.read_text(encoding="utf-8"))
    server = bounded_payload["mcpServers"]["fixture"]
    assert server["command"] == str(Path(sys.executable).absolute())
    assert server["args"] == [
        str(
            (
                reference
                / "playground/search_dataset_tools/operate_submission/for_datanode.py"
            ).resolve()
        )
    ]
    python_paths = server["env"]["PYTHONPATH"].split(os.pathsep)
    assert str(reference.resolve()) in python_paths
    assert Path(python_paths[0], "playground/search_dataset_tools/operate_submission/__init__.py").is_file()
    assert server["env"]["ML_MASTER_DATA_ROOT"] == str(spec.data_root.resolve())
    assert server["env"]["KAGGLE_TOKEN"] == ""
    assert str(expected_mcp) in payload["jsmb_contract"]["bounded_mcp_hashes"]
    imported = subprocess.run(
        [
            server["command"],
            "-c",
            (
                "from playground.search_dataset_tools.operate_submission "
                "import _submission_utils; print(_submission_utils.MARKER)"
            ),
        ],
        env=server["env"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert imported.stdout.strip() == "1"
    assert Path(payload["agents"]["initial"]["system_prompt_file"]).is_file()
    assert Path(payload["agents"]["initial"]["user_prompt_file"]).is_file()
    assert payload["jsmb_contract"]["private_labels_present"] is False
    assert "secret" not in spec.config_out.read_text(encoding="utf-8").lower()


def test_child_environment_requires_local_forwarder_and_scrubs_secrets():
    parent = {
        "PATH": "/bin",
        "HOME": "/tmp",
        "LLM_API_KEY": "proxy-only",
        "LLM_BASE_URL": "http://127.0.0.1:8123/v1",
        "SARVAM_API_KEY": "must-not-pass",
        "KAGGLE_API_TOKEN": "must-not-pass",
    }
    child = build_child_environment(
        parent, gpu_device=3, cpu_threads=8, reference_dir=Path("/tmp/reference")
    )
    assert child["LLM_API_KEY"] == "proxy-only"
    assert child["CUDA_VISIBLE_DEVICES"] == "3"
    assert Path(child["PATH"].split(os.pathsep)[0]) == Path(sys.prefix) / "bin"
    assert Path(child["VIRTUAL_ENV"]) == Path(sys.prefix)
    assert child["PYTHONPATH"].split(os.pathsep)[0] == str(Path("/tmp/reference").resolve())
    assert "SARVAM_API_KEY" not in child
    assert "KAGGLE_API_TOKEN" not in child
    with pytest.raises(DataMasterLaunchError, match="localhost"):
        build_child_environment(
            {**parent, "LLM_BASE_URL": "https://api.example.com/v1"},
            gpu_device=None,
            cpu_threads=8,
        )


def test_main_returns_nonzero_for_failed_released_run(monkeypatch, tmp_path: Path):
    reference, _ = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)
    monkeypatch.setattr(
        jsmb_datamaster,
        "_parse_args",
        lambda: types.SimpleNamespace(
            task_id=spec.task_id,
            agent_seed=spec.agent_seed,
            reference_dir=spec.reference_dir,
            data_root=spec.data_root,
            algorithm=spec.algorithm_path,
            algorithm_sha256=spec.expected_algorithm_sha256,
            config_out=spec.config_out,
            run_dir=spec.run_dir,
            result_out=spec.result_out,
            profile_id=spec.profile_id,
            gpu_device=spec.gpu_device,
            prepare_only=False,
        ),
    )
    monkeypatch.setattr(jsmb_datamaster, "execute", lambda *_args, **_kwargs: {"status": "failed"})
    assert jsmb_datamaster.main() == 1


def test_spec_rejects_private_tree_on_gpu_host(tmp_path: Path):
    reference, _ = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)
    private = (
        spec.data_root
        / "spooky-author-identification"
        / "prepared"
        / "private"
    )
    private.mkdir(parents=True)
    (private / "answers.csv").write_text("forbidden", encoding="utf-8")
    with pytest.raises(DataMasterLaunchError, match="prepared/private"):
        spec.validate()


def test_audit_rejects_aggregate_only_router_claim_even_with_depth(
    tmp_path: Path, monkeypatch
):
    reference, head = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)
    template = spec.run_dir / "workspace/code_node_template.py"
    template.parent.mkdir(parents=True)
    template.write_bytes(spec.algorithm_path.read_bytes())
    nodes = spec.run_dir / "logs/uct_nodes"
    nodes.mkdir(parents=True)
    stages = ["initial", "red", "red", "black", "black"]
    for index, stage in enumerate(stages):
        event = "updated" if index in {0, 3} else "completed"
        (nodes / f"n{index}.json").write_text(
            json.dumps(
                {
                    "id": f"n{index}",
                    "stage": stage,
                    "snapshot_event": event,
                    "visits": 1,
                    "metric": 0.5 + index,
                    "maximize": False,
                    "has_submission": True,
                    "parent": None if index == 0 else "n0",
                }
            ),
            encoding="utf-8",
        )
    (spec.run_dir / "workspace/code_n0_dataloader.py").write_text(
        "class MyDataLoader: pass\n", encoding="utf-8"
    )
    (nodes / "node.json").write_text(json.dumps({"root": {}}), encoding="utf-8")
    monkeypatch.setattr("src.jsmb_datamaster._git_head", lambda _: head)
    search_limits = {
        "role": "bounded_released_uct_per_parent_breadth",
        "bounded_red_children_per_parent": 2,
        "bounded_black_children_per_parent": 2,
        "max_completed_nodes": 5,
        "raw_protocol_attempt_upper_bound": 15,
        "paid_sarvam_proposal_upper_bound": 4,
        "control_adapter_identity": jsmb_datamaster.CONTROL_ADAPTER_ID,
        "global_stage_count_frame_identity": (
            "datamaster_compatible_exact_global_counts_1_initial_2_red_2_black_v2"
        ),
        "exact_global_stage_counts_enforced": True,
        "cross_stage_execution_order_claimed": False,
        "descendant_expansion_after_exact_batch": "disabled",
    }
    protocol_router = {
        "role": jsmb_datamaster.CONTROL_ADAPTER_ID,
        "paid_request_transform_identity": jsmb_datamaster.PAID_REQUEST_TRANSFORM_ID,
        "compiler_grammar_id": jsmb_datamaster.COMPILER_GRAMMAR_ID,
        "proposal_schema_id": jsmb_datamaster.PROPOSAL_SCHEMA_ID,
        "algorithm_sha256": spec.expected_algorithm_sha256,
        "paid_proposal_count": 4,
        "paid_stage_counts": {"red": 2, "black": 2},
        "paid_request_sha256": [hashlib.sha256(str(index).encode()).hexdigest() for index in range(4)],
        "unique_node_count": 5,
        "finished_node_count": 5,
        "pending_finish_count": 0,
        "deterministic_counts": {"initial": 1, "finish": 5, "metric": 5},
        "protocol_errors": [],
        "valid_typed_proposal_count": 4,
        "generation_failure_abstention_count": 0,
        "provider_code_accepted": False,
        "task_rows_forwarded": False,
        "outcome_fields_forwarded": False,
        "request_or_response_content_persisted": False,
    }
    audit = audit_released_run(
        spec,
        {
            "status": "completed",
            "jsmb_search_limits": search_limits,
            "jsmb_protocol_router": protocol_router,
        },
    )
    assert audit["algorithm_preserved"] is True
    assert audit["protocol_control_passed"] is False
    assert audit["protocol_evidence_verification"]["failure_codes"] == [
        "evidence_schema_invalid"
    ]
    assert audit["depth_gate_passed"] is False
    assert audit["stage_counts"] == {"initial": 1, "red": 2, "black": 2}
    assert audit["completed_node_count"] == 5
    assert audit["minimum_completed_node_count"] == 5
    assert audit["completed_node_cap_passed"] is True
    assert audit["search_contract_passed"] is True
    assert audit["raw_protocol_attempt_upper_bound"] == 15
    assert audit["paid_sarvam_proposal_upper_bound"] == 4
    assert audit["maximum_released_trees_per_shared_profile"] == 4
    assert audit["data_state_manifest"] is None
    assert audit["data_state_selection"] is None
    assert len(audit["audit_sha256"]) == 64

    mismatched_router = dict(protocol_router)
    mismatched_router["paid_request_transform_identity"] = (
        "jsmb_sarvam_forced_loader_write_v1"
    )
    rejected = audit_released_run(
        spec,
        {
            "status": "completed",
            "jsmb_search_limits": search_limits,
            "jsmb_protocol_router": mismatched_router,
        },
    )
    assert rejected["protocol_control_passed"] is False
    assert rejected["depth_gate_passed"] is False


def test_audit_detects_algorithm_drift(tmp_path: Path, monkeypatch):
    reference, head = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)
    template = spec.run_dir / "workspace/code_node_template.py"
    template.parent.mkdir(parents=True)
    template.write_text("changed\n", encoding="utf-8")
    monkeypatch.setattr("src.jsmb_datamaster._git_head", lambda _: head)
    audit = audit_released_run(spec, {"status": "completed"})
    assert audit["algorithm_preserved"] is False
    assert audit["depth_gate_passed"] is False


def test_released_runner_resolves_paths_before_chdir_and_restores_cwd(
    tmp_path: Path, monkeypatch
):
    reference, _ = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)
    spec.config_out.write_text("config\n", encoding="utf-8")
    (spec.config_out.parent / "runtime_overlay").mkdir()
    (spec.reference_dir / "mle-bench").mkdir()
    captured = {}

    def fake_run(agent, config, run_dir, task_id, description, **kwargs):
        captured.update(
            {
                "agent": agent,
                "config": config,
                "run_dir": run_dir,
                "task_id": task_id,
                "description": description,
                "sys_path": tuple(sys.path),
                "pythonpath": os.environ.get("PYTHONPATH", ""),
                **kwargs,
            }
        )
        return {"status": "completed"}

    monkeypatch.setitem(
        sys.modules,
        "run",
        types.SimpleNamespace(run_single_task=fake_run),
    )
    monkeypatch.setattr(
        jsmb_datamaster, "_ensure_datamaster_registered", lambda: "DataTreePlayground"
    )
    monkeypatch.setattr(
        jsmb_datamaster,
        "_released_public_validation_server",
        lambda _spec, **_kwargs: nullcontext(
            {
                "role": "datamaster_compatible_public_submission_validator",
                "private_labels_present": False,
            }
        ),
    )
    monkeypatch.setattr(
        jsmb_datamaster,
        "_bounded_released_search_config",
        lambda _spec: nullcontext(
            {
                "role": "bounded_released_uct_per_parent_breadth",
                "bounded_red_children_per_parent": 2,
                "bounded_black_children_per_parent": 2,
            }
        ),
    )
    original = Path.cwd()
    original_sys_path = list(sys.path)
    result = jsmb_datamaster._run_released_playground(spec)
    assert Path.cwd() == original
    assert result == {
        "status": "completed",
        "jsmb_playground_class": "DataTreePlayground",
        "jsmb_validation_server": {
            "role": "datamaster_compatible_public_submission_validator",
            "private_labels_present": False,
        },
        "jsmb_search_limits": {
            "role": "bounded_released_uct_per_parent_breadth",
            "bounded_red_children_per_parent": 2,
            "bounded_black_children_per_parent": 2,
        },
    }
    assert captured["config"] == spec.config_out.resolve()
    assert captured["run_dir"] == spec.run_dir.resolve()
    assert captured["initial_code"] == spec.algorithm_path.read_text(encoding="utf-8")
    assert captured["description"] == "fixture"
    assert captured["sys_path"][0] == str(
        spec.config_out.parent / "runtime_overlay"
    )
    assert captured["pythonpath"].split(os.pathsep)[:3] == [
        str(spec.config_out.parent / "runtime_overlay"),
        str(spec.reference_dir.resolve()),
        str((spec.reference_dir / "mle-bench").resolve()),
    ]
    assert tuple(sys.path) == tuple(original_sys_path)


def test_released_runner_removes_its_root_file_handler_between_runs(
    tmp_path: Path, monkeypatch
):
    reference, _ = _fake_reference(tmp_path)
    first = _spec(tmp_path, reference)
    first.config_out.write_text("config\n", encoding="utf-8")
    (first.config_out.parent / "runtime_overlay").mkdir()
    (first.reference_dir / "mle-bench").mkdir()
    second = dataclasses.replace(first, run_dir=tmp_path / "run-second")

    def fake_run(_agent, _config, run_dir, _task_id, _description, **_kwargs):
        log_path = Path(run_dir) / "logs" / "released.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        root = logging.getLogger()
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        logging.getLogger("jsmb.sequential-datamaster-test").info(
            "owned-by-%s", Path(run_dir).name
        )
        return {"status": "completed"}

    monkeypatch.setitem(sys.modules, "run", types.SimpleNamespace(run_single_task=fake_run))
    monkeypatch.setattr(
        jsmb_datamaster, "_ensure_datamaster_registered", lambda: "DataTreePlayground"
    )
    monkeypatch.setattr(
        jsmb_datamaster,
        "_released_public_validation_server",
        lambda _spec, **_kwargs: nullcontext({"role": "public-validator"}),
    )
    monkeypatch.setattr(
        jsmb_datamaster,
        "_bounded_released_search_config",
        lambda _spec: nullcontext({"role": "bounded-search"}),
    )
    root = logging.getLogger()
    original_handler_ids = tuple(id(handler) for handler in root.handlers)
    original_level = root.level

    jsmb_datamaster._run_released_playground(first)
    first_log = first.run_dir / "logs" / "released.log"
    first_bytes = first_log.read_bytes()
    assert tuple(id(handler) for handler in root.handlers) == original_handler_ids
    assert root.level == original_level

    jsmb_datamaster._run_released_playground(second)
    assert first_log.read_bytes() == first_bytes
    assert tuple(id(handler) for handler in root.handlers) == original_handler_ids
    assert root.level == original_level


def test_temporary_process_environment_restores_exactly_after_failure(monkeypatch):
    monkeypatch.setenv("JSMB_ENV_RESTORE_SENTINEL", "caller")
    before = dict(os.environ)
    with pytest.raises(RuntimeError, match="expected"):
        with jsmb_datamaster._temporary_process_environment(
            {"ONLY_INSIDE": "value", "PATH": before.get("PATH", "")}
        ):
            assert os.environ.get("ONLY_INSIDE") == "value"
            assert "JSMB_ENV_RESTORE_SENTINEL" not in os.environ
            raise RuntimeError("expected")
    assert dict(os.environ) == before


def test_registration_gate_rejects_generic_fallback(monkeypatch):
    monkeypatch.setattr(jsmb_datamaster.importlib, "import_module", lambda _name: object())
    fake_core = types.SimpleNamespace(get_registry_info=lambda: {})
    monkeypatch.setitem(sys.modules, "evomaster.core", fake_core)
    with pytest.raises(DataMasterLaunchError, match="BasePlayground fallback"):
        jsmb_datamaster._ensure_datamaster_registered()


def _control_plane_fixture(reference: Path, source: str) -> dict[str, str]:
    playground = reference / "playground/data_master/core/playground.py"
    playground.write_text(source, encoding="utf-8")
    # Keep the released namespace conventional; the returned path-order hash
    # and the child module-source hash prove which roots were used.
    (reference / "playground/__init__.py").write_text(
        "",
        encoding="utf-8",
    )
    evomaster = reference / "evomaster"
    evomaster.mkdir(parents=True, exist_ok=True)
    (evomaster / "__init__.py").write_text("", encoding="utf-8")
    (evomaster / "core.py").write_text(
        "def get_registry_info():\n"
        "    return {'data_master': 'DataTreePlayground'}\n",
        encoding="utf-8",
    )
    return {
        "commit": jsmb_datamaster.PINNED_DATAMASTER_COMMIT,
        "playground_sha256": sha256_file(playground),
    }


def test_control_plane_preflight_imports_actual_module_with_runtime_overlay(
    tmp_path: Path, monkeypatch
):
    reference, _ = _fake_reference(tmp_path)
    contract = _control_plane_fixture(
        reference,
        "from evomaster.core import get_registry_info\n",
    )
    monkeypatch.setattr(
        jsmb_datamaster, "validate_reference", lambda _reference: contract
    )

    record = preflight_datamaster_control_plane(reference)

    assert record["status"] == "ready"
    assert record["registered_playground_class"] == "DataTreePlayground"
    assert record["network_accessed"] is False
    assert record["path_order"] == list(jsmb_datamaster.CONTROL_PLANE_PATH_ORDER)
    facts = {fact["module"]: fact for fact in record["module_facts"]}
    assert facts["playground.data_master.core.playground"]["source_sha256"] == (
        contract["playground_sha256"]
    )
    expected = dict(record)
    digest = expected.pop("record_sha256")
    assert digest == jsmb_datamaster.sha256_bytes(
        jsmb_datamaster.canonical_json(expected).encode("utf-8")
    )


def test_control_plane_preflight_hides_import_exception_and_secrets(
    tmp_path: Path, monkeypatch
):
    reference, _ = _fake_reference(tmp_path)
    contract = _control_plane_fixture(
        reference,
        "import jsmb_intentionally_missing_dependency\n",
    )
    monkeypatch.setattr(
        jsmb_datamaster, "validate_reference", lambda _reference: contract
    )
    monkeypatch.setenv("SARVAM_API_KEY", "must-never-appear")

    with pytest.raises(DataMasterLaunchError) as captured:
        preflight_datamaster_control_plane(reference)

    assert str(captured.value) == (
        "released DataMaster control-plane runtime preflight failed"
    )
    assert "missing_dependency" not in str(captured.value)
    assert "must-never-appear" not in str(captured.value)


def _metricless_tree(tmp_path: Path, monkeypatch, *, metric_values=None):
    """Build a five-node snapshot tree; metric_values=None leaves every node unscored."""

    reference, head = _fake_reference(tmp_path)
    spec = _spec(tmp_path, reference)
    template = spec.run_dir / "workspace/code_node_template.py"
    template.parent.mkdir(parents=True)
    template.write_bytes(spec.algorithm_path.read_bytes())
    nodes = spec.run_dir / "logs/uct_nodes"
    nodes.mkdir(parents=True)
    submission_dir = spec.run_dir / "workspace/submission"
    submission_dir.mkdir(parents=True)
    stages = ["initial", "red", "red", "black", "black"]
    for index, stage in enumerate(stages):
        record = {
            "id": f"n{index}",
            "stage": stage,
            "snapshot_event": "completed",
            "visits": 1,
            "metric": None if metric_values is None else metric_values[index],
            "maximize": False,
            "has_submission": True,
            "parent": None if index == 0 else "n0",
        }
        (nodes / f"n{index}.json").write_text(json.dumps(record), encoding="utf-8")
        (submission_dir / f"submission_n{index}.csv").write_text(
            "id,value\n1,0\n", encoding="utf-8"
        )
    (nodes / "node.json").write_text(json.dumps({"root": {}}), encoding="utf-8")
    (spec.run_dir / "workspace/code_n0_dataloader.py").write_text(
        "class MyDataLoader: pass\n", encoding="utf-8"
    )
    # Released-run leftovers that must never inflate the node census.
    working = spec.run_dir / "workspace/working"
    working.mkdir(parents=True)
    (working / "submission.csv").write_text("id,value\n1,0\n", encoding="utf-8")
    inputs = spec.run_dir / "workspace/input"
    inputs.mkdir(parents=True)
    (inputs / "sample_submission.csv").write_text("id,value\n1,0\n", encoding="utf-8")
    best = spec.run_dir / "workspace/best_submission"
    best.mkdir(parents=True)
    (best / "submission_n4.csv").write_text("id,value\n1,0\n", encoding="utf-8")
    monkeypatch.setattr("src.jsmb_datamaster._git_head", lambda _: head)
    return spec


def test_public_metric_records_filters_unscored_nodes():
    records = [
        {"id": "a", "stage": "initial", "metric": None, "has_submission": True},
        {"id": "b", "stage": "red", "metric": True, "has_submission": True},
        {"id": "c", "stage": "black", "metric": float("nan"), "has_submission": True},
        {"id": "d", "stage": "black", "metric": 0.25, "has_submission": False},
        {"id": "e", "stage": "root", "metric": 0.25, "has_submission": True},
        {"id": "f", "stage": "black", "metric": 0.25, "has_submission": True},
    ]
    eligible = jsmb_datamaster._public_metric_records(records)
    assert [record["id"] for record in eligible] == ["f"]


def test_audit_metricless_tree_records_absent_data_state(tmp_path: Path, monkeypatch):
    spec = _metricless_tree(tmp_path, monkeypatch)
    audit = audit_released_run(spec, {"status": "completed"})
    assert audit["stage_counts"] == {"initial": 1, "red": 2, "black": 2}
    assert audit["data_state_manifest"] is None
    assert audit["data_state_selection"] is None
    assert len(audit["audit_sha256"]) == 64


def test_audit_submission_census_counts_each_node_once(tmp_path: Path, monkeypatch):
    spec = _metricless_tree(tmp_path, monkeypatch)
    audit = audit_released_run(spec, {"status": "completed"})
    assert audit["submission_count"] == 5
    hashed_names = {Path(item).name for item in audit["submission_hashes"]}
    assert hashed_names == {f"submission_n{index}.csv" for index in range(5)}
    assert not any(
        Path(item).name in {"submission.csv", "sample_submission.csv"}
        for item in audit["submission_hashes"]
    )
