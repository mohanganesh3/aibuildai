#!/usr/bin/env python3
"""Fail-closed control adapter for bounded released-DataMaster runs.

The pinned DataMaster tree, UCT policy, agents, MCP tools, loader boundary, and
physical node executions remain upstream of this adapter.  The adapter removes
three protocol-only LLM calls per node that do not require model judgement:

* the supplied initial algorithm and pinned released loader are written
  deterministically;
* a successful write-tool result is acknowledged with ``finish`` locally; and
* the JSMB public-validation marker is parsed deterministically.

Exactly the first red/black proposal for a node may reach the paid Sarvam
budget forwarder.  The released prompt is deliberately not forwarded because
it contains task rows, parent code, execution output, and public outcomes.
Sarvam instead receives only frozen identities and a closed enum-only proposal
schema.  A reviewed deterministic compiler converts the selected variant into
complete loader source and the adapter supplies the authoritative
node/workspace binding before the response reaches the released agent.
Malformed provider output becomes one explicit no-op generation-failure
abstention; it is never retried or semantically repaired.  Internal compiler,
binding, and control errors still fail closed.  Only counters, bounded enums,
response-shape metadata, and SHA-256 digests are retained; prompts, generated
code, credentials, and provider response bodies are never written to evidence.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import re
import secrets
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.jsmb_datamaster_loader_compiler import (
    COMPILER_GRAMMAR_ID,
    PROPOSAL_SCHEMA_ID,
    LoaderCompilerError,
    ProposalContext,
    approved_source_availability,
    compile_loader,
    compile_provider_failure_abstention,
    proposal_schema,
    validate_proposal,
    variant_catalog,
)


CONTROL_ADAPTER_ID = "datamaster_compatible_typed_plan_control_adapter_v8"
PAID_REQUEST_TRANSFORM_ID = "jsmb_sarvam_outcome_blind_typed_loader_plan_v7"
# JSON Schema ``maxLength`` counts Unicode code points, not encoded bytes. Keep
# the provider contract and local semantic guard identical, then apply the
# maximum possible UTF-8 expansion as a separate transport-safety ceiling.
MAX_GENERATED_LOADER_CHARS = 8_000
MAX_GENERATED_LOADER_UTF8_BYTES = 4 * MAX_GENERATED_LOADER_CHARS
MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_TYPED_PLAN_COMPLETION_TOKENS = 512
PROVIDER_PLAN_TOOL = "jsmb_select_data_plan"


class ProtocolRouterError(RuntimeError):
    """A request would weaken the frozen one-proposal-per-node protocol."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _message_text(body: Mapping[str, Any]) -> str:
    parts: list[str] = []
    messages = body.get("messages")
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        raise ProtocolRouterError("messages_not_sequence")
    for message in messages:
        if not isinstance(message, Mapping):
            raise ProtocolRouterError("message_not_object")
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for block in content:
                if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                    parts.append(str(block["text"]))
    return "\n".join(parts)


def _system_text(body: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for message in body.get("messages") or []:
        if not isinstance(message, Mapping) or message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def _tool_names(body: Mapping[str, Any]) -> tuple[str, ...]:
    output: list[str] = []
    tools = body.get("tools") or []
    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
        raise ProtocolRouterError("tools_not_sequence")
    for tool in tools:
        if not isinstance(tool, Mapping):
            raise ProtocolRouterError("tool_not_object")
        function = tool.get("function")
        if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
            raise ProtocolRouterError("tool_function_invalid")
        output.append(str(function["name"]))
    if len(output) != len(set(output)):
        raise ProtocolRouterError("duplicate_tool_name")
    return tuple(output)


def _find_tool(names: Sequence[str], suffix: str) -> str:
    matches = [name for name in names if name == suffix or name.endswith("_" + suffix)]
    if len(matches) != 1:
        raise ProtocolRouterError(f"ambiguous_{suffix}_tool")
    return matches[0]


def _find_initial_write(names: Sequence[str]) -> str:
    preferred = [
        name
        for name in names
        if name == "operate_submission_for_initial_write_code"
        or name.endswith("_operate_submission_for_initial_write_code")
    ]
    if len(preferred) != 1:
        raise ProtocolRouterError("ambiguous_initial_write_tool")
    return preferred[0]


def _find_data_write(names: Sequence[str]) -> str:
    preferred = [
        name
        for name in names
        if name == "operate_submission_write_code"
        or name.endswith("_operate_submission_write_code")
    ]
    if len(preferred) != 1:
        raise ProtocolRouterError("ambiguous_data_write_tool")
    return preferred[0]


def _node_and_workspace(text: str, *, workspace_root: str) -> tuple[str, str]:
    # Released prompts repeat the authoritative ``Your ...`` bindings but also
    # contain tool-manual examples such as ``node_id: abc123`` and phrases like
    # ``current working directory `input` ``.  Only the explicitly addressed
    # bindings are authoritative; accepting generic examples would be both
    # ambiguous and unsafe.
    nodes = {
        match.group(1).strip()
        for match in re.finditer(
            r"Your\s+node_id(?:\*\*)?[\"']?\s*[:：=]\s*[`\"']?([A-Za-z0-9_-]{4,})",
            text,
            re.IGNORECASE,
        )
    }
    workspaces = {
        match.group(1).strip()
        for match in re.finditer(
            r"Your\s+workspace(?:\*\*)?[\"']?\s*[:：=]\s*[`\"']?((?:/|~)[^`\"'\n,}]*)",
            text,
            re.IGNORECASE,
        )
    }
    if not nodes:
        nodes = {
            match.group(1).strip()
            for match in re.finditer(
                r'[\"\']node_id[\"\']\s*:\s*[\"\']([A-Za-z0-9_-]{4,})[\"\']',
                text,
                re.IGNORECASE,
            )
        }
    if not workspaces:
        workspaces = {
            match.group(1).strip()
            for match in re.finditer(
                r'[\"\']workspace[\"\']\s*:\s*[\"\']((?:/|~)[^\"\'\n]+)[\"\']',
                text,
                re.IGNORECASE,
            )
        }
    if len(nodes) != 1 or len(workspaces) != 1:
        raise ProtocolRouterError("ambiguous_node_or_workspace")
    node_id = next(iter(nodes))
    raw_workspace = next(iter(workspaces))
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,128}", node_id):
        raise ProtocolRouterError("node_binding_invalid")
    workspace_path = Path(raw_workspace).expanduser()
    root_path = Path(workspace_root).expanduser().resolve()
    if not workspace_path.is_absolute() or workspace_path.is_symlink():
        raise ProtocolRouterError("workspace_binding_invalid")
    try:
        resolved_workspace = workspace_path.resolve()
        resolved_workspace.relative_to(root_path)
    except (OSError, ValueError) as exc:
        raise ProtocolRouterError("workspace_outside_run_root") from exc
    return node_id, str(resolved_workspace)


def _is_metric_request(text: str) -> bool:
    lowered = text.casefold()
    return (
        "output only pure json" in lowered
        and all(
            key in lowered
            for key in ("metric", "lower_is_better", "is_bug", "has_submission")
        )
    )


def _stage(body: Mapping[str, Any]) -> str:
    system = _system_text(body).casefold()
    markers = {
        "initial": "# initial node:" in _message_text(body).casefold(),
        "red": (
            "this is a **red node** operation" in system
            or "external data sourcing and integration" in system
        ),
        "black": (
            "# black node:" in system
            or "# black node: skilled data cleaner" in system
        ),
    }
    selected = [name for name, present in markers.items() if present]
    if len(selected) != 1:
        raise ProtocolRouterError("ambiguous_node_stage")
    return selected[0]


def _tool_results(body: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    messages = body.get("messages") or []
    tool_results: dict[str, Mapping[str, Any]] = {}
    for message in messages:
        if not (
            isinstance(message, Mapping)
            and message.get("role") == "tool"
            and isinstance(message.get("tool_call_id"), str)
        ):
            continue
        identifier = str(message["tool_call_id"])
        if identifier in tool_results:
            raise ProtocolRouterError("duplicate_tool_result")
        tool_results[identifier] = message
    tool_ids = set(tool_results)
    assistant_ids: set[str] = set()
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if not isinstance(calls, Sequence) or isinstance(calls, (str, bytes)):
            raise ProtocolRouterError("assistant_tool_calls_invalid")
        for call in calls:
            if isinstance(call, Mapping) and isinstance(call.get("id"), str):
                assistant_ids.add(str(call["id"]))
    if not tool_ids:
        return {}
    if not tool_ids.issubset(assistant_ids):
        raise ProtocolRouterError("orphan_tool_result")
    return tool_results


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_written_artifacts(
    *,
    tool_results: Mapping[str, Mapping[str, Any]],
    expectation: Mapping[str, Any],
) -> None:
    calls = expectation.get("calls")
    if not isinstance(calls, Mapping) or not calls:
        raise ProtocolRouterError("write_expectation_invalid")
    if set(tool_results) != set(calls):
        raise ProtocolRouterError("incomplete_or_extra_tool_results")
    workspace = Path(str(expectation.get("workspace"))).resolve()
    for identifier, raw_expected in calls.items():
        if not isinstance(raw_expected, Mapping):
            raise ProtocolRouterError("write_expectation_invalid")
        result = tool_results[identifier]
        if result.get("name") != raw_expected.get("tool_name"):
            raise ProtocolRouterError("tool_result_name_mismatch")
        content = result.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProtocolRouterError("tool_result_content_invalid")
        artifact = Path(str(raw_expected.get("path")))
        try:
            artifact.resolve().relative_to(workspace)
        except (OSError, ValueError) as exc:
            raise ProtocolRouterError("written_artifact_outside_workspace") from exc
        if artifact.is_symlink() or not artifact.is_file():
            raise ProtocolRouterError("written_artifact_missing")
        try:
            actual_sha256 = _sha256_file(artifact)
        except OSError as exc:
            raise ProtocolRouterError("written_artifact_unreadable") from exc
        if actual_sha256 != raw_expected.get("sha256"):
            raise ProtocolRouterError("written_artifact_hash_mismatch")


def _tool_call(identifier: str, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": identifier,
        "type": "function",
        "function": {
            "name": name,
            "arguments": canonical_json(dict(arguments)),
        },
    }


def _completion(
    body: Mapping[str, Any],
    *,
    message: Mapping[str, Any],
    finish_reason: str,
    completion_tokens: int = 32,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-jsmb-control-" + secrets.token_hex(8),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": str(body.get("model") or "sarvam-105b"),
        "choices": [
            {"index": 0, "message": dict(message), "finish_reason": finish_reason}
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": completion_tokens,
            "total_tokens": completion_tokens,
        },
    }


def _forced_paid_request(
    body: Mapping[str, Any],
    *,
    context: ProposalContext,
    algorithm_sha256: str,
    loader_sha256: str,
    approved_source_count: int,
) -> dict[str, Any]:
    """Build a fresh outcome-blind request with one enum-only capability."""

    context.validate()
    if type(approved_source_count) is not int or not 0 <= approved_source_count <= 2:
        raise ProtocolRouterError("approved_source_count_invalid")
    schema = proposal_schema(context)
    provider_tool = {
        "type": "function",
        "function": {
            "name": PROVIDER_PLAN_TOOL,
            "description": (
                "Select one closed, reviewed JSMB data-plan variant. The control "
                "adapter owns all executable code and bindings."
            ),
            "parameters": schema,
        },
    }
    catalog = [item.as_dict() for item in variant_catalog(context)]
    metadata = {
        "agent_seed": context.agent_seed,
        "algorithm_sha256": algorithm_sha256,
        "approved_source_available": approved_source_count > 0,
        "approved_source_count": approved_source_count,
        "allowed_variants": catalog,
        "loader_sha256": loader_sha256,
        "slot": context.slot,
        "stage": context.stage,
        "task_id": context.task_id,
    }
    transformed = {
        "model": "sarvam-105b",
        "messages": [
        {
            "role": "system",
            "content": (
                "You are an outcome-blind data-plan selector in a preregistered ML "
                "benchmark. Select exactly one allowlisted variant from the supplied "
                "enum-only schema. You receive no task rows, labels, code, paths, "
                "execution output, measured metrics, or private outcomes. Never emit "
                "Python, prose, paths, parameters, bindings, or another tool call."
            ),
        },
        {
            "role": "user",
            "content": (
                "Frozen proposal context (identities only): "
                + canonical_json(metadata)
                + ". Return exactly one forced tool call conforming to its schema."
            ),
        },
        ],
        "tools": [provider_tool],
        "tool_choice": {
            "type": "function",
            "function": {"name": PROVIDER_PLAN_TOOL},
        },
        "temperature": 0,
        "max_tokens": MAX_TYPED_PLAN_COMPLETION_TOKENS,
        "n": 1,
        "stream": False,
        "reasoning_effort": None,
    }
    return transformed


def _paid_response_shape(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return bounded, content-free provider diagnostics for audit evidence."""

    choices = payload.get("choices")
    choice_count = (
        len(choices)
        if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes))
        else None
    )
    choice = choices[0] if choice_count == 1 and isinstance(choices[0], Mapping) else None
    message = choice.get("message") if isinstance(choice, Mapping) else None
    calls = message.get("tool_calls") if isinstance(message, Mapping) else None
    tool_call_count = (
        len(calls)
        if isinstance(calls, Sequence) and not isinstance(calls, (str, bytes))
        else None
    )
    raw_finish = choice.get("finish_reason") if isinstance(choice, Mapping) else None
    finish_reason = (
        raw_finish
        if raw_finish in {None, "tool_calls", "stop", "length", "content_filter"}
        else "other"
    )
    content = message.get("content") if isinstance(message, Mapping) else None
    reasoning = message.get("reasoning_content") if isinstance(message, Mapping) else None
    usage = payload.get("usage")

    def bounded_token_count(field: str) -> int | None:
        value = usage.get(field) if isinstance(usage, Mapping) else None
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 10**9:
            return None
        return value

    return {
        "choice_count": choice_count,
        "finish_reason": finish_reason,
        "tool_call_count": tool_call_count,
        "content_present": isinstance(content, str) and bool(content),
        "reasoning_content_present": isinstance(reasoning, str) and bool(reasoning),
        "prompt_tokens": bounded_token_count("prompt_tokens"),
        "completion_tokens": bounded_token_count("completion_tokens"),
        "total_tokens": bounded_token_count("total_tokens"),
    }


def _metric_completion(body: Mapping[str, Any], text: str) -> dict[str, Any]:
    metric_matches = re.findall(
        r'[\"\']metric_value[\"\']\s*:\s*(-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)',
        text,
    )
    directions = {
        match.casefold()
        for match in re.findall(
            r'[\"\']metric_direction[\"\']\s*:\s*[\"\'](minimize|maximize)[\"\']',
            text,
            re.IGNORECASE,
        )
    }
    metric = float(metric_matches[-1]) if metric_matches else None
    direction = next(iter(directions)) if len(directions) == 1 else None
    has_submission = (
        "JSMB_PUBLIC_VALIDATION=" in text
        and (
            "submission/submission.csv" in text
            or '"private_score_accessed":false' in text.replace(" ", "").casefold()
        )
    )
    valid = metric is not None and direction is not None and has_submission
    payload = {
        "metric": metric,
        "lower_is_better": None if direction is None else direction == "minimize",
        "is_bug": not valid,
        "has_submission": has_submission,
        "summary": (
            "Deterministic JSMB control parsed the public-validation marker."
            if valid
            else "Deterministic JSMB control rejected an incomplete public-validation marker."
        ),
    }
    return _completion(
        body,
        message={"role": "assistant", "content": canonical_json(payload)},
        finish_reason="stop",
        completion_tokens=48,
    )


def _compile_paid_response(
    payload: Mapping[str, Any],
    *,
    allowed_write_tool: str,
    node_id: str,
    workspace: str,
    context: ProposalContext,
    reference_dir: str,
    algorithm_source: str,
    expected_base_loader_sha256: str,
    forced_failure_code: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile one typed response or an explicit provider-failure abstention."""

    provider_failure_code: str | None = forced_failure_code
    typed_payload: Mapping[str, Any] | None = None
    mixed_content_removed = False
    if provider_failure_code is None:
        choices = payload.get("choices")
        if (
            not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes))
            or len(choices) != 1
            or not isinstance(choices[0], Mapping)
        ):
            provider_failure_code = "wrong_shape"
        else:
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                provider_failure_code = "truncated"
            elif finish_reason not in (None, "stop", "tool_calls"):
                provider_failure_code = "wrong_shape"
            message = choice.get("message")
            if provider_failure_code is None and not isinstance(message, Mapping):
                provider_failure_code = "wrong_shape"
            if isinstance(message, Mapping):
                content = message.get("content")
                if content is not None and not isinstance(content, str):
                    provider_failure_code = provider_failure_code or "wrong_shape"
                else:
                    mixed_content_removed = bool(content)
                calls = message.get("tool_calls")
                if provider_failure_code is None and (
                    not isinstance(calls, Sequence)
                    or isinstance(calls, (str, bytes))
                    or len(calls) != 1
                    or not isinstance(calls[0], Mapping)
                ):
                    provider_failure_code = "wrong_shape"
                if (
                    provider_failure_code is None
                    and isinstance(calls, Sequence)
                    and not isinstance(calls, (str, bytes))
                ):
                    function = calls[0].get("function")
                    if (
                        not isinstance(function, Mapping)
                        or function.get("name") != PROVIDER_PLAN_TOOL
                    ):
                        provider_failure_code = "wrong_tool"
                    else:
                        raw_arguments = function.get("arguments")
                        if not isinstance(raw_arguments, str):
                            provider_failure_code = "invalid_arguments"
                        else:
                            try:
                                arguments = json.loads(raw_arguments)
                            except json.JSONDecodeError:
                                provider_failure_code = "invalid_arguments"
                            else:
                                if not isinstance(arguments, Mapping):
                                    provider_failure_code = "invalid_arguments"
                                else:
                                    try:
                                        validate_proposal(arguments, context)
                                    except LoaderCompilerError:
                                        provider_failure_code = "schema_invalid"
                                    else:
                                        typed_payload = arguments

    try:
        if typed_payload is None:
            compiled = compile_provider_failure_abstention(
                reference_dir=reference_dir,
                context=context,
                provider_failure_code=provider_failure_code or "wrong_shape",
                algorithm_source=algorithm_source,
                expected_base_loader_sha256=expected_base_loader_sha256,
            )
        else:
            compiled = compile_loader(
                reference_dir=reference_dir,
                context=context,
                payload=typed_payload,
                algorithm_source=algorithm_source,
                expected_base_loader_sha256=expected_base_loader_sha256,
            )
    except (LoaderCompilerError, OSError, UnicodeError, RuntimeError) as exc:
        raise ProtocolRouterError("typed_loader_compiler_internal_error") from exc

    normalized = _completion(
        {"model": "sarvam-105b"},
        message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "call_jsmb_paid_"
                    + hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:12],
                    allowed_write_tool,
                    {
                        "code": compiled.source,
                        "node_id": node_id,
                        "workspace": workspace,
                        "override": True,
                    },
                )
            ],
        },
        finish_reason="tool_calls",
        completion_tokens=64,
    )
    receipt = dict(compiled.receipt)
    return normalized, {
        "compiler_receipt": receipt,
        "compiler_grammar_id": COMPILER_GRAMMAR_ID,
        "proposal_schema_id": PROPOSAL_SCHEMA_ID,
        "typed_plan_valid": typed_payload is not None,
        "generation_failure_abstention": typed_payload is None,
        "provider_failure_code": provider_failure_code,
        "planner_status": receipt["planner_status"],
        "variant_id": receipt["variant_id"],
        "compiled_loader_sha256": receipt["compiled_loader_sha256"],
        "assembly_sha256": receipt["assembly_sha256"],
        "mixed_content_removed": mixed_content_removed,
        "authoritative_binding_injected": True,
        "task_rows_forwarded": False,
        "outcome_fields_forwarded": False,
        "provider_code_accepted": False,
    }


class ProtocolRouterState:
    """Thread-safe, content-free evidence state for one released tree."""

    def __init__(
        self,
        *,
        algorithm_source: str,
        loader_source: str,
        task_id: str,
        agent_seed: int,
        reference_dir: str,
        workspace_root: str,
    ):
        if not algorithm_source.strip() or not loader_source.strip():
            raise ProtocolRouterError("initial_sources_missing")
        try:
            ProposalContext(
                task_id=task_id,
                stage="red",
                slot=0,
                agent_seed=agent_seed,
            ).validate()
        except LoaderCompilerError as exc:
            raise ProtocolRouterError("typed_loader_context_invalid") from exc
        if not isinstance(reference_dir, str) or not reference_dir.strip():
            raise ProtocolRouterError("typed_loader_reference_missing")
        if not isinstance(workspace_root, str) or not Path(workspace_root).is_absolute():
            raise ProtocolRouterError("workspace_root_invalid")
        self.algorithm_source = algorithm_source
        self.loader_source = loader_source
        self.task_id = task_id
        self.agent_seed = agent_seed
        self.reference_dir = reference_dir
        self.workspace_root = str(Path(workspace_root).resolve())
        self.algorithm_sha256 = hashlib.sha256(algorithm_source.encode("utf-8")).hexdigest()
        self.loader_sha256 = hashlib.sha256(loader_source.encode("utf-8")).hexdigest()
        self.lock = threading.RLock()
        self.inbound_request_sha256: list[str] = []
        self.paid_records: list[dict[str, Any]] = []
        self.deterministic_counts = {"initial": 0, "finish": 0, "metric": 0}
        self.seen_nodes: dict[str, str] = {}
        self.awaiting_finish: dict[str, dict[str, Any]] = {}
        self.initial_write_record: dict[str, Any] | None = None
        self.finished_nodes: set[str] = set()
        self.protocol_errors: list[str] = []

    def _record_error(self, code: str) -> None:
        self.protocol_errors.append(code)

    def handle(
        self,
        body: Mapping[str, Any],
        *,
        forward: Callable[[bytes], tuple[int, bytes, str]],
    ) -> tuple[int, bytes, str]:
        request_hash = sha256_json(body)
        with self.lock:
            self.inbound_request_sha256.append(request_hash)
            try:
                text = _message_text(body)
                if _is_metric_request(text):
                    self.deterministic_counts["metric"] += 1
                    encoded = canonical_json(_metric_completion(body, text)).encode("utf-8")
                    return 200, encoded, "application/json"

                names = _tool_names(body)
                node_id, workspace = _node_and_workspace(
                    text, workspace_root=self.workspace_root
                )
                stage = _stage(body)
                node_hash = hashlib.sha256(node_id.encode("utf-8")).hexdigest()

                tool_results = _tool_results(body)
                if tool_results:
                    expectation = self.awaiting_finish.get(node_id)
                    if not isinstance(expectation, Mapping) or expectation.get("stage") != stage:
                        raise ProtocolRouterError("unexpected_or_duplicate_tool_followup")
                    _verify_written_artifacts(
                        tool_results=tool_results,
                        expectation=expectation,
                    )
                    finish = _find_tool(names, "finish")
                    self.awaiting_finish.pop(node_id)
                    if stage == "initial":
                        if self.initial_write_record is None:
                            raise ProtocolRouterError("initial_write_record_missing")
                        self.initial_write_record.update(
                            {
                                "write_authenticated": True,
                                "artifact_sha256_verified": True,
                            }
                        )
                        initial_for_hash = dict(self.initial_write_record)
                        initial_for_hash.pop("initial_write_record_sha256", None)
                        self.initial_write_record["initial_write_record_sha256"] = (
                            sha256_json(initial_for_hash)
                        )
                    else:
                        record_index = expectation.get("paid_record_index")
                        if (
                            isinstance(record_index, bool)
                            or not isinstance(record_index, int)
                            or not 0 <= record_index < len(self.paid_records)
                        ):
                            raise ProtocolRouterError("paid_write_record_binding_invalid")
                        self.paid_records[record_index].update(
                            {
                                "write_authenticated": True,
                                "artifact_sha256_verified": True,
                            }
                        )
                    self.finished_nodes.add(node_id)
                    self.deterministic_counts["finish"] += 1
                    payload = _completion(
                        body,
                        message={
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                _tool_call(
                                    "call_jsmb_finish_" + node_hash[:12],
                                    finish,
                                    {
                                        "message": "JSMB bounded node proposal was written.",
                                        "task_completed": True,
                                    },
                                )
                            ],
                        },
                        finish_reason="tool_calls",
                    )
                    return 200, canonical_json(payload).encode("utf-8"), "application/json"

                if node_id in self.seen_nodes:
                    raise ProtocolRouterError("duplicate_or_retried_node_proposal")
                self.seen_nodes[node_id] = stage

                if stage == "initial":
                    if self.initial_write_record is not None:
                        raise ProtocolRouterError("duplicate_initial_node")
                    write = _find_initial_write(names)
                    template_call_id = "call_jsmb_template_" + node_hash[:12]
                    loader_call_id = "call_jsmb_loader_" + node_hash[:12]
                    calls = [
                        _tool_call(
                            template_call_id,
                            write,
                            {
                                "code": self.algorithm_source,
                                "node_id": node_id,
                                "workspace": workspace,
                                "file_type": "template",
                                "override": True,
                            },
                        ),
                        _tool_call(
                            loader_call_id,
                            write,
                            {
                                "code": self.loader_source,
                                "node_id": node_id,
                                "workspace": workspace,
                                "file_type": "dataloader",
                                "override": True,
                            },
                        ),
                    ]
                    workspace_hash = hashlib.sha256(workspace.encode("utf-8")).hexdigest()
                    self.initial_write_record = {
                        "node_id_sha256": node_hash,
                        "workspace_sha256": workspace_hash,
                        "template_sha256": self.algorithm_sha256,
                        "loader_sha256": self.loader_sha256,
                        "expected_tool_result_count": 2,
                        "write_authenticated": False,
                        "artifact_sha256_verified": False,
                    }
                    self.awaiting_finish[node_id] = {
                        "stage": stage,
                        "workspace": workspace,
                        "calls": {
                            template_call_id: {
                                "tool_name": write,
                                "path": str(Path(workspace) / f"code_{node_id}_template.py"),
                                "sha256": self.algorithm_sha256,
                            },
                            loader_call_id: {
                                "tool_name": write,
                                "path": str(Path(workspace) / f"code_{node_id}_dataloader.py"),
                                "sha256": self.loader_sha256,
                            },
                        },
                    }
                    self.deterministic_counts["initial"] += 1
                    payload = _completion(
                        body,
                        message={"role": "assistant", "content": None, "tool_calls": calls},
                        finish_reason="tool_calls",
                        completion_tokens=64,
                    )
                    return 200, canonical_json(payload).encode("utf-8"), "application/json"

                if stage not in {"red", "black"}:
                    raise ProtocolRouterError("unsupported_paid_stage")
                allowed_write = _find_data_write(names)
                stage_slot = sum(
                    record.get("stage") == stage for record in self.paid_records
                )
                if stage_slot not in {0, 1}:
                    raise ProtocolRouterError("paid_stage_slot_exhausted")
                context = ProposalContext(
                    task_id=self.task_id,
                    stage=stage,
                    slot=stage_slot,
                    agent_seed=self.agent_seed,
                )
                try:
                    source_count = approved_source_availability(
                        workspace, self.task_id
                    )
                except (LoaderCompilerError, OSError, UnicodeError) as exc:
                    raise ProtocolRouterError(
                        "approved_source_availability_invalid"
                    ) from exc
                paid_request = _forced_paid_request(
                    body,
                    context=context,
                    algorithm_sha256=self.algorithm_sha256,
                    loader_sha256=self.loader_sha256,
                    approved_source_count=source_count,
                )
                forwarded = canonical_json(paid_request).encode("utf-8")
                provider_failure_code: str | None = None
                try:
                    status, response, content_type = forward(forwarded)
                except ProtocolRouterError as exc:
                    if str(exc) not in {"paid_transport_error", "paid_response_too_large"}:
                        raise
                    status, response, content_type = 0, b"", "application/json"
                    provider_failure_code = "transport_error"
                except (OSError, TimeoutError):
                    status, response, content_type = 0, b"", "application/json"
                    provider_failure_code = "transport_error"
                record = {
                    "ordinal": len(self.paid_records) + 1,
                    "stage": stage,
                    "slot": stage_slot,
                    "node_id_sha256": node_hash,
                    "workspace_sha256": hashlib.sha256(
                        workspace.encode("utf-8")
                    ).hexdigest(),
                    "request_sha256": hashlib.sha256(forwarded).hexdigest(),
                    "http_status": int(status),
                    "response_sha256": hashlib.sha256(response).hexdigest(),
                }
                self.paid_records.append(record)
                if provider_failure_code is None and not 200 <= status < 300:
                    provider_failure_code = "http_error"
                response_payload: Mapping[str, Any] = {}
                if provider_failure_code is None:
                    try:
                        decoded = json.loads(response)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        provider_failure_code = "not_json"
                    else:
                        if not isinstance(decoded, Mapping):
                            provider_failure_code = "not_json"
                        else:
                            response_payload = decoded
                record["response_shape"] = _paid_response_shape(response_payload)
                try:
                    normalized_response, normalization = _compile_paid_response(
                        response_payload,
                        allowed_write_tool=allowed_write,
                        node_id=node_id,
                        workspace=workspace,
                        context=context,
                        reference_dir=self.reference_dir,
                        algorithm_source=self.algorithm_source,
                        expected_base_loader_sha256=self.loader_sha256,
                        forced_failure_code=provider_failure_code,
                    )
                except ProtocolRouterError:
                    record["internal_failure_code"] = (
                        "typed_loader_compiler_internal_error"
                    )
                    raise
                encoded_response = canonical_json(normalized_response).encode("utf-8")
                record.update(
                    {
                        "request_transform_identity": PAID_REQUEST_TRANSFORM_ID,
                        "normalized_response_sha256": hashlib.sha256(
                            encoded_response
                        ).hexdigest(),
                        **normalization,
                        "write_authenticated": False,
                        "artifact_sha256_verified": False,
                    }
                )
                call_id = normalized_response["choices"][0]["message"]["tool_calls"][0]["id"]
                self.awaiting_finish[node_id] = {
                    "stage": stage,
                    "workspace": workspace,
                    "paid_record_index": len(self.paid_records) - 1,
                    "calls": {
                        call_id: {
                            "tool_name": allowed_write,
                            "path": str(Path(workspace) / f"code_{node_id}_dataloader.py"),
                            "sha256": normalization["compiled_loader_sha256"],
                        }
                    },
                }
                return 200, encoded_response, "application/json"
            except ProtocolRouterError as exc:
                self._record_error(str(exc))
                raise

    def evidence(self) -> dict[str, Any]:
        with self.lock:
            paid_hashes = [str(record["request_sha256"]) for record in self.paid_records]
            paid_stages = {
                stage: sum(record["stage"] == stage for record in self.paid_records)
                for stage in ("red", "black")
            }
            valid_typed = sum(
                record.get("typed_plan_valid") is True
                for record in self.paid_records
            )
            generation_abstentions = sum(
                record.get("generation_failure_abstention") is True
                for record in self.paid_records
            )
            payload = {
                "schema_version": 2,
                "role": CONTROL_ADAPTER_ID,
                "identity_label": (
                    "DataMaster-compatible outcome-blind typed-plan compiler adapter; "
                    "released DataTreePlayground/UCT/MCP/write/loader execution retained"
                ),
                "paid_request_transform_identity": PAID_REQUEST_TRANSFORM_ID,
                "compiler_grammar_id": COMPILER_GRAMMAR_ID,
                "proposal_schema_id": PROPOSAL_SCHEMA_ID,
                "task_id": self.task_id,
                "agent_seed": self.agent_seed,
                "algorithm_sha256": self.algorithm_sha256,
                "released_loader_sha256": self.loader_sha256,
                "workspace_root_sha256": hashlib.sha256(
                    self.workspace_root.encode("utf-8")
                ).hexdigest(),
                "inbound_request_count": len(self.inbound_request_sha256),
                "inbound_request_sha256": list(self.inbound_request_sha256),
                "deterministic_counts": dict(self.deterministic_counts),
                "paid_proposal_count": len(self.paid_records),
                "paid_stage_counts": paid_stages,
                "paid_request_sha256": paid_hashes,
                "paid_records": [dict(record) for record in self.paid_records],
                "initial_write_record": (
                    None
                    if self.initial_write_record is None
                    else dict(self.initial_write_record)
                ),
                "valid_typed_proposal_count": valid_typed,
                "generation_failure_abstention_count": generation_abstentions,
                "provider_code_accepted": False,
                "task_rows_forwarded": False,
                "outcome_fields_forwarded": False,
                "unique_node_count": len(self.seen_nodes),
                "finished_node_count": len(self.finished_nodes),
                "pending_finish_count": len(self.awaiting_finish),
                "protocol_errors": list(self.protocol_errors),
                "router_request_or_response_content_persisted": False,
            }
            payload["evidence_sha256"] = sha256_json(payload)
            return payload


class ProtocolRouterServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        state: ProtocolRouterState,
        upstream_base: str,
        upstream_api_key: str,
        local_api_key: str,
        timeout_s: float = 300.0,
    ):
        super().__init__(server_address, ProtocolRouterHandler)
        parsed = urlparse(upstream_base.rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ProtocolRouterError("upstream_base_invalid")
        if not upstream_api_key or not local_api_key:
            raise ProtocolRouterError("router_credentials_missing")
        self.state = state
        self.upstream = parsed
        self.upstream_api_key = upstream_api_key
        self.local_api_key = local_api_key
        self.timeout_s = float(timeout_s)

    def forward(self, payload: bytes) -> tuple[int, bytes, str]:
        parsed = self.upstream
        connection_type = (
            http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        )
        connection = connection_type(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            timeout=self.timeout_s,
        )
        prefix = parsed.path.rstrip("/")
        path = f"{prefix}/chat/completions" if prefix.endswith("/v1") else f"{prefix}/v1/chat/completions"
        try:
            connection.request(
                "POST",
                path,
                body=payload,
                headers={
                    "authorization": f"Bearer {self.upstream_api_key}",
                    "content-type": "application/json",
                    "accept": "application/json",
                },
            )
            response = connection.getresponse()
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise ProtocolRouterError("paid_response_too_large")
            return response.status, body, response.getheader("content-type") or "application/json"
        except (OSError, http.client.HTTPException) as exc:
            raise ProtocolRouterError("paid_transport_error") from exc
        finally:
            connection.close()


class ProtocolRouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "JSMBDataMasterControl/1"
    server: ProtocolRouterServer

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _send(self, status: int, payload: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(payload)))
        self.send_header("connection", "close")
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(payload)
        self.close_connection = True

    def _error(self, status: int, code: str) -> None:
        payload = canonical_json(
            {"error": {"code": code, "message": "JSMB DataMaster control rejected the request"}}
        ).encode("utf-8")
        self._send(status, payload)

    def _authorized(self) -> bool:
        supplied = self.headers.get("authorization", "")
        return secrets.compare_digest(supplied, f"Bearer {self.server.local_api_key}")

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            evidence = self.server.state.evidence()
            payload = canonical_json(
                {
                    "status": "ok",
                    "role": evidence["role"],
                    "paid_proposal_count": evidence["paid_proposal_count"],
                    "protocol_error_count": len(evidence["protocol_errors"]),
                }
            ).encode("utf-8")
            self._send(200, payload)
            return
        self._error(404, "not_found")

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0].rstrip("/") != "/v1/chat/completions":
            self._error(404, "not_found")
            return
        if not self._authorized():
            self._error(401, "unauthorized")
            return
        try:
            length = int(self.headers.get("content-length", ""))
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY_BYTES:
            self._error(413, "invalid_body_size")
            return
        try:
            body = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._error(400, "invalid_json")
            return
        if not isinstance(body, Mapping):
            self._error(400, "invalid_request")
            return
        if body.get("stream") not in (None, False):
            self._error(422, "stream_forbidden")
            return
        try:
            status, response, content_type = self.server.state.handle(
                body, forward=self.server.forward
            )
        except ProtocolRouterError as exc:
            self._error(422, str(exc))
            return
        self._send(status, response, content_type)


def build_server(
    host: str,
    port: int,
    *,
    algorithm_source: str,
    loader_source: str,
    task_id: str,
    agent_seed: int,
    reference_dir: str,
    workspace_root: str,
    upstream_base: str,
    upstream_api_key: str,
    local_api_key: str,
    timeout_s: float = 300.0,
) -> ProtocolRouterServer:
    state = ProtocolRouterState(
        algorithm_source=algorithm_source,
        loader_source=loader_source,
        task_id=task_id,
        agent_seed=agent_seed,
        reference_dir=reference_dir,
        workspace_root=workspace_root,
    )
    return ProtocolRouterServer(
        (host, port),
        state=state,
        upstream_base=upstream_base,
        upstream_api_key=upstream_api_key,
        local_api_key=local_api_key,
        timeout_s=timeout_s,
    )


__all__ = [
    "CONTROL_ADAPTER_ID",
    "MAX_GENERATED_LOADER_CHARS",
    "MAX_GENERATED_LOADER_UTF8_BYTES",
    "MAX_TYPED_PLAN_COMPLETION_TOKENS",
    "PAID_REQUEST_TRANSFORM_ID",
    "PROVIDER_PLAN_TOOL",
    "ProtocolRouterError",
    "ProtocolRouterServer",
    "ProtocolRouterState",
    "build_server",
]
