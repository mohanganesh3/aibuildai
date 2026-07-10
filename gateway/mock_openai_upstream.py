#!/usr/bin/env python3
"""Local OpenAI-format mock used to verify Anthropic gateway translation without API spend."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


DATA_AGENT_PLAN = json.dumps(
    {
        "operation": "oversample_minority",
        "min_chars": 10,
        "max_chars": 800,
        "strength": 0.75,
        "pairs_frac": 0.25,
        "expected_gain_pct": 1.0,
        "expected_cost_s": 5.0,
        "rationale": "Mock structured data-edge plan for contract testing.",
        "primary_risk": "Mock rebalancing may overfit duplicated rows.",
    },
    sort_keys=True,
)

PRIOR_PLAN = json.dumps(
    {
        "expected_gain_pct": 1.0,
        "expected_cost_s": 5.0,
        "rationale": "Mock pre-outcome score-matrix prior.",
    },
    sort_keys=True,
)


def response_payload(
    body: dict[str, Any],
    force_text: bool = False,
    response_text: str | None = None,
) -> dict[str, Any]:
    tools = [] if force_text else (body.get("tools") or [])
    if tools:
        function = tools[0].get("function", {})
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_mock_001",
                    "type": "function",
                    "function": {
                        "name": function.get("name", "mock_tool"),
                        "arguments": json.dumps({"path": "README.md"}),
                    },
                }
            ],
        }
        finish_reason = "tool_calls"
        completion_tokens = 12
    else:
        message = {
            "role": "assistant",
            "content": response_text if response_text is not None else "mock gateway response",
        }
        finish_reason = "stop"
        completion_tokens = 4
    return {
        "id": "chatcmpl-mock-001",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "sarvam-105b",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": completion_tokens,
            "total_tokens": 20 + completion_tokens,
        },
    }


def request_shape(body: dict[str, Any]) -> dict[str, Any]:
    """Return a content-free summary for compatibility diagnostics.

    Product prompts can contain dataset excerpts and local paths.  The mock log
    therefore records only field names, primitive option values, and structural
    types needed to diagnose provider-schema mismatches.
    """

    messages = body.get("messages") or []
    tools = body.get("tools") or []
    return {
        "top_level_keys": sorted(body),
        "primitive_options": {
            key: body.get(key)
            for key in (
                "frequency_penalty",
                "max_tokens",
                "n",
                "parallel_tool_calls",
                "presence_penalty",
                "reasoning_effort",
                "seed",
                "stream",
                "temperature",
                "tool_choice",
                "top_p",
            )
            if key in body and isinstance(body.get(key), (bool, int, float, str, type(None)))
        },
        "message_count": len(messages),
        "message_roles": [
            message.get("role") if isinstance(message, dict) else type(message).__name__
            for message in messages
        ],
        "message_content_types": [
            type(message.get("content")).__name__
            if isinstance(message, dict)
            else type(message).__name__
            for message in messages
        ],
        "tool_count": len(tools),
        "tool_top_level_keys": sorted(
            {
                key
                for tool in tools
                if isinstance(tool, dict)
                for key in tool
            }
        ),
        "function_keys": sorted(
            {
                key
                for tool in tools
                if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
                for key in tool["function"]
            }
        ),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "PilotMockOpenAI/1"

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            payload = b'{"status":"ok"}\n'
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length) or b"{}"
        body = json.loads(raw)
        with self.server.counter_lock:
            self.server.request_count += 1
            request_number = self.server.request_count
            self.server.last_request_metadata = {
                "max_tokens": body.get("max_tokens"),
                "reasoning_effort": body.get("reasoning_effort"),
                "model": body.get("model"),
            }
        print(
            json.dumps(
                {
                    "event": "mock_chat_completion",
                    "request_number": request_number,
                    "body_sha256": hashlib.sha256(raw).hexdigest(),
                    "body_bytes": len(raw),
                    "stream": bool(body.get("stream")),
                    "tool_count": len(body.get("tools") or []),
                    "tool_names": [
                        str(tool.get("function", {}).get("name", ""))[:100]
                        for tool in (body.get("tools") or [])[:100]
                    ],
                    "request_shape": request_shape(body),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        payload = response_payload(
            body,
            force_text=bool(self.server.force_text),
            response_text=self.server.response_text,
        )
        if self.server.omit_usage:
            payload.pop("usage", None)
        if self.server.status_code != 200:
            encoded = b'{"error":{"message":"mock upstream error SENTINEL_ECHO"}}'
            self.send_response(self.server.status_code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        if body.get("stream"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.end_headers()
            message = payload["choices"][0]["message"]
            if message.get("tool_calls"):
                chunks = [
                    {
                        "id": payload["id"],
                        "object": "chat.completion.chunk",
                        "created": payload["created"],
                        "model": payload["model"],
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_mock_001",
                                            "type": "function",
                                            "function": {
                                                "name": message["tool_calls"][0]["function"]["name"],
                                                "arguments": message["tool_calls"][0]["function"]["arguments"],
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": payload["id"],
                        "object": "chat.completion.chunk",
                        "created": payload["created"],
                        "model": payload["model"],
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    },
                ]
            else:
                chunks = [
                    {
                        "id": payload["id"],
                        "object": "chat.completion.chunk",
                        "created": payload["created"],
                        "model": payload["model"],
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": message["content"]},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": payload["id"],
                        "object": "chat.completion.chunk",
                        "created": payload["created"],
                        "model": payload["model"],
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    },
                ]
            if "usage" in payload:
                chunks.append(
                    {
                        "id": payload["id"],
                        "object": "chat.completion.chunk",
                        "created": payload["created"],
                        "model": payload["model"],
                        "choices": [],
                        "usage": payload["usage"],
                    }
                )
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        encoded = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def build_server(
    host: str,
    port: int,
    *,
    force_text: bool = False,
    omit_usage: bool = False,
    status_code: int = 200,
    response_text: str | None = None,
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.force_text = force_text
    server.omit_usage = omit_usage
    server.status_code = status_code
    server.response_text = response_text
    server.request_count = 0
    server.last_request_metadata = None
    server.counter_lock = threading.Lock()
    return server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument(
        "--force-text",
        action="store_true",
        help="ignore supplied tools so product wire tests cannot invoke an action",
    )
    parser.add_argument("--omit-usage", action="store_true")
    parser.add_argument("--status-code", type=int, default=200)
    parser.add_argument(
        "--data-agent-plan",
        action="store_true",
        help="return a fixed valid structured data-agent plan",
    )
    parser.add_argument(
        "--prior-plan",
        action="store_true",
        help="return a fixed valid structured score-matrix prior",
    )
    args = parser.parse_args()
    server = build_server(
        args.host,
        args.port,
        force_text=args.force_text,
        omit_usage=args.omit_usage,
        status_code=args.status_code,
        response_text=(
            DATA_AGENT_PLAN
            if args.data_agent_plan
            else PRIOR_PLAN if args.prior_plan else None
        ),
    )
    print(f"mock OpenAI upstream listening on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
