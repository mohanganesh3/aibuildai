from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import yaml
import pytest

from src import jsmb_datamaster


SENTINEL = "sk_test_fixture_prompt_must_never_persist_7f32"


def _all_file_bytes(root: Path) -> bytes:
    return b"\n".join(
        path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    )


def test_raw_released_transcripts_are_hash_receipted_and_removed(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "bounded" / "run"
    config_dir = tmp_path / "bounded"
    trajectory = run_dir / "workspace/memory_tree/node/storage/trajectory.json"
    transcript = run_dir / "trajectories/node/messages.jsonl"
    released_log = run_dir / "logs/released.log"
    validation_log = config_dir / "validation-server.log"
    for path in (trajectory, transcript, released_log, validation_log):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"raw prompt: {SENTINEL}\n", encoding="utf-8")

    # Runtime memory is hash-retained but its raw content is removed.  The
    # remaining deterministic evidence must survive redaction.
    memory_stdout = run_dir / "workspace/memory_tree/node/storage/stdout.txt"
    memory_stdout.parent.mkdir(parents=True, exist_ok=True)
    memory_stdout.write_text(f"memory output: {SENTINEL}\n", encoding="utf-8")
    retained = (
        run_dir / "logs/uct_nodes/node.json",
        run_dir / "workspace/code_node_dataloader.py",
        run_dir / "workspace/submission/submission.csv",
    )
    for index, path in enumerate(retained):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"evidence-{index}\n", encoding="utf-8")

    expected_hashes = {
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            trajectory,
            transcript,
            released_log,
            validation_log,
            memory_stdout,
        )
    }
    receipt = jsmb_datamaster._redact_released_artifacts(
        run_dir=run_dir,
        config_dir=config_dir,
    )

    assert receipt["removed_artifact_count"] == 5
    assert {item["sha256"] for item in receipt["removed_artifacts"]} == expected_hashes
    unsigned = dict(receipt)
    receipt_sha = unsigned.pop("receipt_sha256")
    assert receipt_sha == jsmb_datamaster.sha256_bytes(
        jsmb_datamaster.canonical_json(unsigned).encode("utf-8")
    )
    assert not any(
        path.exists()
        for path in (
            trajectory,
            transcript,
            released_log,
            validation_log,
            memory_stdout,
        )
    )
    assert all(path.is_file() for path in retained)
    assert SENTINEL.encode() not in _all_file_bytes(tmp_path)


def test_bounded_config_disables_supported_released_logging_sinks(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "llm": {
                    "default": "provider",
                    "provider": {"timeout": 300},
                },
                "agents": {
                    "initial": {},
                    "red": {},
                    "black": {},
                    "metric": {},
                },
                "session": {"local": {"parallel": {}}},
                "llm_output": {"log_to_file": True},
                "logging": {
                    "file": "unsafe.log",
                    "console": True,
                    "log_path": "unsafe.log",
                },
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "bounded.yaml"
    limits = jsmb_datamaster.BoundedLimits()
    spec = SimpleNamespace(
        validate=lambda: None,
        reference_dir=tmp_path,
        task_id="spooky-author-identification",
        data_root=tmp_path / "data",
        run_dir=tmp_path / "run",
        config_out=output,
        limits=limits,
        llm_model="sarvam-105b",
        gpu_device=None,
        expected_algorithm_sha256="0" * 64,
        profile_id="jsmb-datamaster-fixture",
        agent_seed=0,
        catalog_discovery_enabled=False,
    )
    monkeypatch.setattr(jsmb_datamaster, "validate_reference", lambda _root: {})
    monkeypatch.setattr(jsmb_datamaster, "resolve_task_config", lambda *_args: source)
    monkeypatch.setattr(jsmb_datamaster, "_resolve_released_config_paths", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(jsmb_datamaster, "_render_bounded_mcp_configs", lambda *_args, **_kwargs: {})

    jsmb_datamaster.render_bounded_config(spec)
    rendered = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert rendered["llm_output"] == {
        "log_to_file": False,
        "show_in_console": False,
    }
    assert rendered["logging"]["file"] is None
    assert rendered["logging"]["console"] is False
    assert rendered["logging"]["log_path"] is None


def test_execute_persists_only_sanitized_result_and_content_free_receipt(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "bounded"
    run_dir = root / "run"
    result_out = root / "released_result.json"
    spec = SimpleNamespace(
        validate=lambda: None,
        config_out=root / "bounded.yaml",
        run_dir=run_dir,
        result_out=result_out,
        gpu_device=None,
        limits=SimpleNamespace(cpu_threads=1),
        reference_dir=tmp_path / "reference",
    )
    monkeypatch.setattr(
        jsmb_datamaster,
        "render_bounded_config",
        lambda _spec: {"config_sha256": "1" * 64},
    )
    monkeypatch.setattr(
        jsmb_datamaster,
        "build_child_environment",
        lambda *_args, **_kwargs: {
            "PATH": "/usr/bin",
            "LLM_BASE_URL": "http://127.0.0.1:1/v1",
            "LLM_API_KEY": "local-placeholder",
        },
    )

    class State:
        @staticmethod
        def evidence():
            return {"request_or_response_content_persisted": False}

    router = {
        "base_url": "http://127.0.0.1:2/v1",
        "api_key": "router-placeholder",
        "state": State(),
        "released_loader_path": "/bounded/released-loader.py",
        "released_loader_sha256": "2" * 64,
    }
    monkeypatch.setattr(
        jsmb_datamaster,
        "_datamaster_protocol_router",
        lambda *_args, **_kwargs: contextlib.nullcontext(router),
    )

    def fake_released_run(_spec):
        trajectory = run_dir / "workspace/memory_tree/node/storage/trajectory.json"
        transcript = run_dir / "trajectories/agent.jsonl"
        log = run_dir / "logs/released.log"
        for path in (trajectory, transcript, log):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(SENTINEL, encoding="utf-8")
        node = run_dir / "logs/uct_nodes/node.json"
        node.parent.mkdir(parents=True, exist_ok=True)
        node.write_text('{"root":{}}\n', encoding="utf-8")
        return {
            "status": "completed",
            "task_id": "raw-task-id",
            "error": SENTINEL,
            "initial": [{"prompt": SENTINEL}],
            "trajectory": {"messages": [SENTINEL]},
            "jsmb_search_limits": {"bounded": True},
        }

    monkeypatch.setattr(jsmb_datamaster, "_run_released_playground", fake_released_run)
    monkeypatch.setattr(
        jsmb_datamaster,
        "audit_released_run",
        lambda _spec, _result: {
            "source_decisions": [],
            "source_abstention": None,
        },
    )

    payload = jsmb_datamaster.execute(spec)
    persisted = json.loads(result_out.read_text(encoding="utf-8"))
    released = persisted["released_result"]

    assert payload == persisted
    assert set(released) == {
        "status",
        "jsmb_search_limits",
        "jsmb_protocol_router",
        "jsmb_released_loader",
        "jsmb_released_artifact_redaction",
    }
    assert released["jsmb_protocol_router"][
        "request_or_response_content_persistence_scope"
    ] == jsmb_datamaster._ROUTER_PERSISTENCE_CLAIM_SCOPE
    assert released["jsmb_protocol_router"][
        "router_request_or_response_content_persisted"
    ] is False
    assert released["jsmb_released_artifact_redaction"]["content_persisted"] is False
    assert SENTINEL.encode() not in _all_file_bytes(tmp_path)


def test_modern_router_evidence_self_hash_is_preserved_byte_for_byte() -> None:
    evidence = {
        "schema_version": 2,
        "router_request_or_response_content_persisted": False,
    }
    evidence["evidence_sha256"] = jsmb_datamaster.sha256_bytes(
        jsmb_datamaster.canonical_json(evidence).encode("utf-8")
    )
    assert jsmb_datamaster._scope_router_persistence_claim(evidence) == evidence


def test_remaining_artifact_with_runtime_credential_is_quarantined(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    artifact = run_dir / "logs" / "uct_nodes" / "node.json"
    artifact.parent.mkdir(parents=True)
    credential = "local_router_fixture_credential_123456789"
    artifact.write_text(json.dumps({"accidental": credential}), encoding="utf-8")
    with pytest.raises(
        jsmb_datamaster.DataMasterLaunchError,
        match="secret scan quarantined",
    ):
        jsmb_datamaster._redact_released_artifacts(
            run_dir=run_dir,
            config_dir=tmp_path,
            forbidden_values=(credential,),
        )
    assert not artifact.exists()
