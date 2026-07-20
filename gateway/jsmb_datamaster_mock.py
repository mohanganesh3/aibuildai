#!/usr/bin/env python3
"""Deterministic OpenAI-format responder for released-DataMaster smoke tests.

This server is never a benchmark arm and never emits a score claim.  It copies
the caller-supplied A-open template and pinned released loader through the real
DataMaster tool interface, returns a parsed *public* metric, and lets the
released UCT initial/red/black path execute without paid traffic.  Request
content is used in memory only and is never logged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence


class SmokeMockError(RuntimeError):
    pass


def _message_text(body: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for message in body.get("messages") or []:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, Sequence):
            for block in content:
                if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                    parts.append(str(block["text"]))
    return "\n".join(parts)


def _tool_names(body: Mapping[str, Any]) -> tuple[str, ...]:
    output = []
    for tool in body.get("tools") or []:
        if not isinstance(tool, Mapping):
            continue
        function = tool.get("function")
        if isinstance(function, Mapping) and isinstance(function.get("name"), str):
            output.append(str(function["name"]))
    return tuple(output)


def _find_tool(names: Sequence[str], suffix: str) -> str:
    matches = [name for name in names if name == suffix or name.endswith("_" + suffix)]
    if len(matches) != 1:
        raise SmokeMockError(f"expected one {suffix} tool, found {matches}")
    return matches[0]


def _find_stage_write(names: Sequence[str], *, initial: bool) -> str:
    preferred = (
        "operate_submission_for_initial_write_code"
        if initial
        else "operate_submission_write_code"
    )
    preferred_matches = [
        name for name in names if name == preferred or name.endswith("_" + preferred)
    ]
    if len(preferred_matches) == 1:
        return preferred_matches[0]
    return _find_tool(names, "write_code")


def _node_and_workspace(text: str) -> tuple[str, str]:
    node_patterns = (
        r"(?:node_id|node id)(?:\*\*)?[\"']?\s*[:：=]\s*[`\"']?([A-Za-z0-9_-]{4,})",
        r"unique node identifier[^\n]*?`([A-Za-z0-9_-]{8,})`",
    )
    workspace_patterns = (
        r"(?:Your workspace|workspace)(?:\*\*)?[\"']?\s*[:：=]\s*[`\"']?((?:/|~)[^`\"'\n,}]*)",
        r"current working directory[^\n]*?`([^`\n]+)`",
    )
    node = next(
        (match.group(1).strip() for pattern in node_patterns if (match := re.search(pattern, text, re.I))),
        None,
    )
    workspace = next(
        (match.group(1).strip() for pattern in workspace_patterns if (match := re.search(pattern, text, re.I))),
        None,
    )
    if not node or not workspace:
        lowered = text.casefold()
        def context(token: str) -> str | None:
            index = lowered.find(token)
            if index < 0:
                return None
            snippet = text[max(0, index - 40) : index + len(token) + 120]
            snippet = re.sub(r"/[A-Za-z0-9_.@/+:-]+", "<PATH>", snippet)
            snippet = re.sub(
                r"\b(?:[0-9a-fA-F]{8,}|[A-Za-z0-9_-]{24,})\b",
                "<ID>",
                snippet,
            )
            return snippet.replace("\n", "\\n")
        signals = {
            "chars": len(text),
            "has_workspace_token": "workspace" in lowered,
            "has_node_id_token": "node_id" in lowered,
            "has_node_space_token": "node id" in lowered,
            "has_initial_token": "initial" in lowered,
            "workspace_context": context("workspace"),
            "node_id_context": context("node_id"),
        }
        raise SmokeMockError(
            "could not recover DataMaster node/workspace from prompt; signals="
            + json.dumps(signals, sort_keys=True, separators=(",", ":"))
        )
    return node, workspace


def _tool_call(identifier: str, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": identifier,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(dict(arguments), sort_keys=True),
        },
    }


def _metric_payload(text: str) -> str:
    matches = re.findall(r'"metric_value"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)', text)
    metric = float(matches[-1]) if matches else None
    has_submission = "submission/submission.csv" in text or "JSMB_PUBLIC_VALIDATION" in text
    payload = {
        "metric": metric,
        "lower_is_better": True,
        "is_bug": metric is None or not has_submission,
        "has_submission": has_submission,
        "summary": (
            "Deterministic smoke parsed the public-validation metric and submission marker."
            if metric is not None and has_submission
            else "Deterministic smoke could not verify a public metric and submission marker."
        ),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _is_metric_request(text: str) -> bool:
    lowered = text.casefold()
    return (
        "output only pure json" in lowered
        and all(
            key in lowered
            for key in ("metric", "lower_is_better", "is_bug", "has_submission")
        )
    )


def response_payload(
    body: Mapping[str, Any],
    *,
    algorithm_source: str,
    loader_source: str,
) -> dict[str, Any]:
    text = _message_text(body)
    names = _tool_names(body)
    prior_tool_messages = sum(
        isinstance(message, Mapping) and message.get("role") == "tool"
        for message in body.get("messages") or []
    )
    if not names or _is_metric_request(text):
        content = _metric_payload(text)
        message: dict[str, Any] = {"role": "assistant", "content": content}
        finish_reason = "stop"
    elif prior_tool_messages:
        finish = _find_tool(names, "finish")
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "call_jsmb_finish",
                    finish,
                    {"message": "JSMB deterministic smoke files are ready.", "task_completed": True},
                )
            ],
        }
        finish_reason = "tool_calls"
    else:
        node_id, workspace = _node_and_workspace(text)
        initial = "Initial Node" in text or "initial_code_content" in text or "Reference Code" in text
        write = _find_stage_write(names, initial=initial)
        calls = []
        if initial:
            calls.append(
                _tool_call(
                    "call_jsmb_template",
                    write,
                    {
                        "code": algorithm_source,
                        "node_id": node_id,
                        "workspace": workspace,
                        "file_type": "template",
                        "override": True,
                    },
                )
            )
        loader_arguments = {
            "code": loader_source,
            "node_id": node_id,
            "workspace": workspace,
            "override": True,
        }
        if initial:
            loader_arguments["file_type"] = "dataloader"
        calls.append(_tool_call("call_jsmb_loader", write, loader_arguments))
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        finish_reason = "tool_calls"

    completion_tokens = 64
    return {
        "id": "chatcmpl-jsmb-datamaster-smoke",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "sarvam-105b",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": completion_tokens,
            "total_tokens": 100 + completion_tokens,
        },
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "JSMBDataMasterSmokeMock/1"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            with self.server.lock:
                payload = {
                    "status": "ok",
                    "request_count": self.server.request_count,
                    "max_requests": self.server.max_requests,
                    "request_sha256": list(self.server.request_sha256),
                    "request_or_response_content_persisted": False,
                }
            encoded = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
            if not isinstance(body, Mapping):
                raise ValueError
            with self.server.lock:
                if self.server.request_count >= self.server.max_requests:
                    self.send_error(429)
                    return
                self.server.request_count += 1
                self.server.request_sha256.append(hashlib.sha256(raw).hexdigest())
            payload = response_payload(
                body,
                algorithm_source=self.server.algorithm_source,
                loader_source=self.server.loader_source,
            )
            encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        except Exception as exc:
            detail = type(exc).__name__
            if isinstance(exc, SmokeMockError):
                # SmokeMockError messages contain only parser/tool invariants,
                # never the request prompt or model content.
                detail += ": " + str(exc)[:1000]
            encoded = json.dumps(
                {"error": {"message": f"deterministic smoke protocol error: {detail}"}}
            ).encode("utf-8")
            self.send_response(400)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def build_server(
    host: str,
    port: int,
    *,
    algorithm_source: str,
    loader_source: str,
    max_requests: int = 128,
) -> ThreadingHTTPServer:
    if not algorithm_source.strip() or not loader_source.strip():
        raise SmokeMockError("algorithm and loader source are required")
    if max_requests < 1:
        raise SmokeMockError("max_requests must be positive")
    server = ThreadingHTTPServer((host, port), Handler)
    server.algorithm_source = algorithm_source
    server.loader_source = loader_source
    server.max_requests = max_requests
    server.request_count = 0
    server.request_sha256 = []
    server.lock = threading.Lock()
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--algorithm", type=Path, required=True)
    parser.add_argument("--loader", type=Path, required=True)
    parser.add_argument("--max-requests", type=int, default=128)
    args = parser.parse_args()
    server = build_server(
        args.host,
        args.port,
        algorithm_source=args.algorithm.read_text(encoding="utf-8"),
        loader_source=args.loader.read_text(encoding="utf-8"),
        max_requests=args.max_requests,
    )
    print(f"JSMB DataMaster smoke mock ready on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
