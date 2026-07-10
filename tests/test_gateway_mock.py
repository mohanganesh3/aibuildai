from __future__ import annotations

import json

from gateway.mock_openai_upstream import (
    DATA_AGENT_PLAN,
    PRIOR_PLAN,
    request_shape,
    response_payload,
)


def test_mock_upstream_text_and_tool_shapes():
    text = response_payload({"messages": [{"role": "user", "content": "hello"}]})
    assert text["choices"][0]["message"]["content"] == "mock gateway response"
    assert text["choices"][0]["finish_reason"] == "stop"

    tool = response_payload(
        {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "parameters": {"type": "object"},
                    },
                }
            ]
        }
    )
    call = tool["choices"][0]["message"]["tool_calls"][0]
    assert tool["choices"][0]["finish_reason"] == "tool_calls"
    assert call["function"]["name"] == "read_file"

    forced = response_payload({"tools": [{"type": "function"}]}, force_text=True)
    assert forced["choices"][0]["finish_reason"] == "stop"

    planned = response_payload({}, response_text=DATA_AGENT_PLAN)
    assert json.loads(planned["choices"][0]["message"]["content"])["operation"] == (
        "oversample_minority"
    )
    prior = response_payload({}, response_text=PRIOR_PLAN)
    assert json.loads(prior["choices"][0]["message"]["content"])[
        "expected_cost_s"
    ] == 5.0


def test_request_shape_diagnostic_excludes_prompt_content():
    shape = request_shape(
        {
            "model": "sarvam-105b",
            "messages": [{"role": "user", "content": "DO-NOT-LOG"}],
            "max_tokens": 99,
            "stream": True,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "DO-NOT-LOG",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        }
    )

    assert shape["top_level_keys"] == [
        "max_tokens",
        "messages",
        "model",
        "stream",
        "tools",
    ]
    assert shape["primitive_options"] == {"max_tokens": 99, "stream": True}
    assert shape["message_roles"] == ["user"]
    assert shape["message_content_types"] == ["str"]
    assert shape["function_keys"] == ["description", "name", "parameters"]
    assert "DO-NOT-LOG" not in json.dumps(shape)
