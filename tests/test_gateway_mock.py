from __future__ import annotations

from gateway.mock_openai_upstream import response_payload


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
