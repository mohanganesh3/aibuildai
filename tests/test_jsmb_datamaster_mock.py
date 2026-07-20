from __future__ import annotations

import json
import threading
import urllib.request

from gateway.jsmb_datamaster_mock import build_server, response_payload


ALGORITHM = "def main():\n    return 1\n"
LOADER = "class MyDataLoader:\n    pass\n"


def tool(name):
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def test_health_reports_content_free_request_accounting():
    server = build_server(
        "127.0.0.1",
        0,
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
        max_requests=7,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=2
        ) as response:
            assert json.loads(response.read()) == {
                "status": "ok",
                "request_count": 0,
                "max_requests": 7,
                "request_sha256": [],
                "request_or_response_content_persisted": False,
            }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def prompt(stage="Initial Node"):
    value = (
        f"{stage}\nYour workspace: /tmp/workspace\n"
        "Your node_id: 12345678abcdef\n"
    )
    return value + ("Reference Code" if stage == "Initial Node" else "")


def markdown_prompt(stage="Initial Node"):
    return (
        f"{stage}\n* **Your workspace**: `/tmp/workspace`\n"
        "* **Your node_id**: `12345678abcdef`\n"
        "Reference Code"
    )


def json_prompt(stage="Initial Node"):
    return (
        f'{stage}\n{{"workspace": "/tmp/workspace", '
        '"node_id": "12345678abcdef"}}\nReference Code'
    )


def test_initial_response_writes_exact_template_and_loader():
    payload = response_payload(
        {
            "messages": [{"role": "user", "content": prompt()}],
            "tools": [tool("write_code"), tool("finish")],
        },
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    calls = payload["choices"][0]["message"]["tool_calls"]
    assert len(calls) == 2
    template = json.loads(calls[0]["function"]["arguments"])
    loader = json.loads(calls[1]["function"]["arguments"])
    assert template["code"] == ALGORITHM and template["file_type"] == "template"
    assert loader["code"] == LOADER and loader["file_type"] == "dataloader"
    assert template["node_id"] == loader["node_id"] == "12345678abcdef"


def test_initial_response_parses_released_markdown_prompt():
    payload = response_payload(
        {
            "messages": [{"role": "user", "content": markdown_prompt()}],
            "tools": [tool("operate_submission_for_initial_write_code"), tool("finish")],
        },
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    calls = payload["choices"][0]["message"]["tool_calls"]
    arguments = json.loads(calls[0]["function"]["arguments"])
    assert arguments["workspace"] == "/tmp/workspace"
    assert arguments["node_id"] == "12345678abcdef"


def test_initial_response_parses_json_shaped_context():
    payload = response_payload(
        {
            "messages": [{"role": "user", "content": json_prompt()}],
            "tools": [tool("operate_submission_for_initial_write_code"), tool("finish")],
        },
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    arguments = json.loads(
        payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    )
    assert arguments["workspace"] == "/tmp/workspace"
    assert arguments["node_id"] == "12345678abcdef"


def test_released_aggregate_tools_select_stage_owned_writer():
    tools = [
        tool("operate_submission_write_code"),
        tool("operate_submission_for_initial_write_code"),
        tool("finish"),
    ]
    initial = response_payload(
        {"messages": [{"role": "user", "content": markdown_prompt()}], "tools": tools},
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    assert (
        initial["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        == "operate_submission_for_initial_write_code"
    )
    data = response_payload(
        {"messages": [{"role": "user", "content": prompt("Black Node")}], "tools": tools},
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    assert (
        data["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        == "operate_submission_write_code"
    )


def test_data_node_response_changes_only_loader_then_finishes():
    first = response_payload(
        {
            "messages": [{"role": "user", "content": prompt("Black Node")}],
            "tools": [tool("operate_write_code"), tool("finish")],
        },
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    calls = first["choices"][0]["message"]["tool_calls"]
    assert len(calls) == 1
    arguments = json.loads(calls[0]["function"]["arguments"])
    assert arguments["code"] == LOADER
    assert "file_type" not in arguments

    second = response_payload(
        {
            "messages": [
                {"role": "user", "content": prompt("Black Node")},
                {"role": "tool", "content": "ok"},
            ],
            "tools": [tool("operate_write_code"), tool("finish")],
        },
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    assert second["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "finish"


def test_metric_response_reads_only_public_marker():
    payload = response_payload(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        'JSMB_PUBLIC_VALIDATION={"metric_value":0.321}\n'
                        "submission/submission.csv"
                    ),
                }
            ]
        },
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    record = json.loads(payload["choices"][0]["message"]["content"])
    assert record == {
        "has_submission": True,
        "is_bug": False,
        "lower_is_better": True,
        "metric": 0.321,
        "summary": "Deterministic smoke parsed the public-validation metric and submission marker.",
    }


def test_metric_response_ignores_incidental_finish_tool():
    payload = response_payload(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Output only pure JSON with metric, lower_is_better, is_bug, "
                        "has_submission.\n"
                        'JSMB_PUBLIC_VALIDATION={"metric_value":0.25}\n'
                        "submission/submission.csv"
                    ),
                }
            ],
            "tools": [tool("finish")],
        },
        algorithm_source=ALGORITHM,
        loader_source=LOADER,
    )
    message = payload["choices"][0]["message"]
    assert "tool_calls" not in message
    assert json.loads(message["content"])["metric"] == 0.25
