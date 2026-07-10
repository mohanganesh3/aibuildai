from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Iterator
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from gateway.budget_forwarder import (
    NANO_RUPEES_PER_RUPEE,
    BudgetError,
    BudgetLedger,
    BudgetProfile,
    LedgerError,
    PilotBudgetGuard,
    SARVAM_MESSAGE_FIELDS,
    SARVAM_REQUEST_FIELDS,
    build_server as build_budget_server,
    sanitize_request,
    usage_cost_nano,
)
from gateway.mock_openai_upstream import build_server as build_mock_server


LOCAL_KEY = "local-only-test-key"
UPSTREAM_KEY = "upstream-mock-test-key"


def profile(**changes: object) -> BudgetProfile:
    values: dict[str, object] = {
        "profile_id": "unit-test",
        "max_attempts": 4,
        "max_nano_inr": 3 * NANO_RUPEES_PER_RUPEE,
        "max_completion_tokens": 128,
    }
    values.update(changes)
    return BudgetProfile(**values)  # type: ignore[arg-type]


@contextmanager
def running_stack(
    tmp_path: Path,
    frozen: BudgetProfile,
    **mock_options: object,
) -> Iterator[tuple[str, BudgetLedger, object]]:
    mock = build_mock_server("127.0.0.1", 0, **mock_options)
    mock_thread = threading.Thread(target=mock.serve_forever, daemon=True)
    mock_thread.start()

    ledger = BudgetLedger(tmp_path / "ledger.json", frozen)
    upstream = f"http://127.0.0.1:{mock.server_address[1]}/v1"
    proxy = build_budget_server(
        "127.0.0.1",
        0,
        ledger=ledger,
        upstream_base=upstream,
        upstream_api_key=UPSTREAM_KEY,
        local_api_key=LOCAL_KEY,
        timeout_seconds=3,
    )
    proxy_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    proxy_thread.start()
    try:
        yield f"http://127.0.0.1:{proxy.server_address[1]}", ledger, mock
    finally:
        proxy.shutdown()
        mock.shutdown()
        proxy.server_close()
        mock.server_close()
        proxy_thread.join(timeout=3)
        mock_thread.join(timeout=3)


def post(base: str, body: dict[str, object], *, path: str = "/v1/chat/completions", auth: bool = True):
    headers = {"content-type": "application/json"}
    if auth:
        headers["authorization"] = f"Bearer {LOCAL_KEY}"
    request = Request(
        base + path,
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    return urlopen(request, timeout=5)


def read_state(tmp_path: Path) -> dict[str, object]:
    return json.loads((tmp_path / "ledger.json").read_text())


def test_reported_usage_cost_uses_cached_discount():
    frozen = profile()
    charged, normalized = usage_cost_nano(
        {
            "prompt_tokens": 20,
            "completion_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 5},
        },
        frozen,
    )
    assert charged == 15 * 4_000 + 5 * 2_500 + 4 * 16_000
    assert normalized["cached_prompt_tokens"] == 5


def test_reported_usage_cannot_exceed_reserved_token_bounds():
    frozen = profile(context_window_tokens=20, max_completion_tokens=8)
    with pytest.raises(LedgerError, match="prompt tokens exceed"):
        usage_cost_nano(
            {"prompt_tokens": 21, "completion_tokens": 1},
            frozen,
        )
    with pytest.raises(LedgerError, match="completion tokens exceed"):
        usage_cost_nano(
            {"prompt_tokens": 20, "completion_tokens": 9},
            frozen,
        )


def test_frozen_sarvam_transport_contract_matches_runtime_allowlist():
    contract = json.loads(
        (Path(__file__).parents[1] / "configs/sarvam_chat_transport_contract.json").read_text()
    )
    assert set(contract["provider_request_fields"]) == SARVAM_REQUEST_FIELDS
    assert {
        role: set(fields) for role, fields in contract["message_fields"].items()
    } == SARVAM_MESSAGE_FIELDS


def test_sarvam_transport_normalizes_anthropic_text_blocks_and_stream_options():
    sanitized, adjustments = sanitize_request(
        {
            "model": "sarvam-105b",
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "system"}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first"},
                        {"type": "text", "text": "second"},
                    ],
                },
            ],
            "max_tokens": 32,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        profile(),
    )

    assert sanitized["messages"][0]["content"] == "system"
    assert sanitized["messages"][1]["content"] == "first\n\nsecond"
    assert "stream_options" not in sanitized
    assert adjustments["stream_options"]["action"] == "removed"
    assert adjustments["message_content"]["flattened_text_block_lists"] == 2


def test_sarvam_transport_rejects_unsupported_content_without_reservation():
    with pytest.raises(BudgetError, match="non-text content block"):
        sanitize_request(
            {
                "model": "sarvam-105b",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": "private"}],
                    }
                ],
                "max_tokens": 32,
            },
            profile(),
        )


def test_nonstream_is_metered_and_ledger_redacts_payload(tmp_path: Path):
    sentinel = "PROMPT_MUST_NEVER_ENTER_LEDGER_9d6d"
    with running_stack(tmp_path, profile()) as (base, ledger, mock):
        response = post(
            base,
            {
                "model": "sarvam-105b",
                "messages": [{"role": "user", "content": sentinel}],
                "max_tokens": 32,
            },
        )
        payload = json.loads(response.read())
        assert payload["choices"][0]["message"]["content"] == "mock gateway response"
        assert mock.request_count == 1
        assert ledger.summary()["attempts_started"] == 1

    state = read_state(tmp_path)
    entry = state["entries"][0]
    assert entry["status"] == "completed"
    assert entry["accounting"] == "provider_reported_usage"
    assert entry["usage"] == {
        "cached_prompt_tokens": 0,
        "completion_tokens": 4,
        "prompt_tokens": 20,
        "total_tokens": 24,
    }
    assert sentinel not in (tmp_path / "ledger.json").read_text()
    assert UPSTREAM_KEY not in (tmp_path / "ledger.json").read_text()


def test_stream_final_usage_is_metered(tmp_path: Path):
    with running_stack(tmp_path, profile()) as (base, _ledger, mock):
        response = post(
            base,
            {
                "model": "sarvam-105b",
                "messages": [{"role": "user", "content": "stream"}],
                "stream": True,
                "max_tokens": 32,
            },
        )
        stream = response.read().decode()
        assert "data: [DONE]" in stream
        assert '"usage": {"prompt_tokens": 20' in stream
        assert mock.request_count == 1

    entry = read_state(tmp_path)["entries"][0]
    assert entry["status"] == "completed"
    assert entry["usage"]["completion_tokens"] == 4


def test_missing_usage_keeps_worst_case_charge(tmp_path: Path):
    frozen = profile()
    with running_stack(tmp_path, frozen, omit_usage=True) as (base, _ledger, _mock):
        post(
            base,
            {
                "model": "sarvam-105b",
                "messages": [{"role": "user", "content": "no usage"}],
                "max_tokens": 16,
            },
        ).read()
    entry = read_state(tmp_path)["entries"][0]
    assert entry["status"] == "success_missing_usage"
    assert entry["accounting"] == "worst_case_upper_bound"
    assert entry["charged_nano_inr"] == frozen.reservation_nano_inr


def test_upstream_error_is_sanitized_and_keeps_worst_case_charge(tmp_path: Path):
    frozen = profile()
    with running_stack(tmp_path, frozen, status_code=400) as (base, _ledger, mock):
        with pytest.raises(HTTPError) as error:
            post(
                base,
                {
                    "model": "sarvam-105b",
                    "messages": [{"role": "user", "content": "could be echoed"}],
                    "max_tokens": 16,
                },
            )
        assert error.value.code == 400
        assert b"SENTINEL_ECHO" not in error.value.read()
        assert mock.request_count == 1
    entry = read_state(tmp_path)["entries"][0]
    assert entry["status"] == "upstream_error"
    assert entry["accounting"] == "worst_case_upper_bound"
    assert entry["charged_nano_inr"] == frozen.reservation_nano_inr


def test_attempt_ceiling_blocks_without_reaching_upstream(tmp_path: Path):
    with running_stack(tmp_path, profile(max_attempts=1)) as (base, ledger, mock):
        body = {
            "model": "sarvam-105b",
            "messages": [{"role": "user", "content": "one"}],
            "max_tokens": 16,
        }
        post(base, body).read()
        with pytest.raises(HTTPError) as error:
            post(base, body)
        assert error.value.code == 429
        assert mock.request_count == 1
        assert ledger.summary()["attempts_started"] == 1


def test_inr_ceiling_admits_only_worst_case_reservations(tmp_path: Path):
    frozen = profile(max_nano_inr=100_000_000)
    with running_stack(tmp_path, frozen) as (base, ledger, mock):
        with pytest.raises(HTTPError) as error:
            post(
                base,
                {
                    "model": "sarvam-105b",
                    "messages": [{"role": "user", "content": "blocked"}],
                    "max_tokens": 16,
                },
            )
        assert error.value.code == 429
        assert ledger.summary()["attempts_started"] == 0
        assert mock.request_count == 0


def test_policy_rejections_and_count_probe_are_free(tmp_path: Path):
    with running_stack(tmp_path, profile()) as (base, ledger, mock):
        with pytest.raises(HTTPError) as unauthenticated:
            post(
                base,
                {"messages": [{"role": "user", "content": "x"}]},
                auth=False,
            )
        assert unauthenticated.value.code == 401

        with pytest.raises(HTTPError) as multiple_completions:
            post(
                base,
                {
                    "model": "sarvam-105b",
                    "messages": [{"role": "user", "content": "x"}],
                    "max_tokens": 16,
                    "n": 2,
                },
            )
        assert multiple_completions.value.code == 422

        with pytest.raises(HTTPError) as count_probe:
            post(
                base,
                {"model": "sarvam-105b", "input": "x"},
                path="/v1/responses/input_tokens",
            )
        assert count_probe.value.code == 404
        assert ledger.summary()["attempts_started"] == 0
        assert mock.request_count == 0


def test_completion_ceiling_is_clamped_and_audited(tmp_path: Path):
    with running_stack(tmp_path, profile()) as (base, ledger, mock):
        post(
            base,
            {
                "model": "sarvam-105b",
                "messages": [{"role": "user", "content": "bounded"}],
                "max_tokens": 4096,
            },
        ).read()
        assert mock.request_count == 1
        assert mock.last_request_metadata["max_tokens"] == 128
        assert mock.last_request_metadata["reasoning_effort"] is None
        assert ledger.summary()["attempts_started"] == 1
    entry = read_state(tmp_path)["entries"][0]
    assert entry["policy_adjustments"]["max_tokens"] == {
        "requested": 4096,
        "forwarded": 128,
        "reason": "frozen_profile_ceiling",
    }


def test_existing_ledger_refuses_profile_mutation(tmp_path: Path):
    path = tmp_path / "ledger.json"
    BudgetLedger(path, profile())
    with pytest.raises(LedgerError, match="frozen budget profile"):
        BudgetLedger(path, profile(max_attempts=5))


def write_pilot_policy(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pilot_id": "unit-pilot",
                "global_max_inr": "0.0005",
                "unallocated_contingency_inr": "0.0001",
                "groups": {"group": {"max_inr": "0.0004"}},
                "profiles": {
                    "p1": {
                        "group": "group",
                        "max_attempts": 1,
                        "max_inr": "0.0002",
                        "max_completion_tokens": 10,
                        "context_window_tokens": 10,
                    },
                    "p2": {
                        "group": "group",
                        "max_attempts": 1,
                        "max_inr": "0.0002",
                        "max_completion_tokens": 10,
                        "context_window_tokens": 10,
                    },
                },
            }
        )
    )


def tiny_profile(profile_id: str, **changes: object) -> BudgetProfile:
    values: dict[str, object] = {
        "profile_id": profile_id,
        "max_attempts": 1,
        "max_nano_inr": 200_000,
        "max_completion_tokens": 10,
        "context_window_tokens": 10,
    }
    values.update(changes)
    return BudgetProfile(**values)  # type: ignore[arg-type]


def test_pilot_guard_aggregates_exact_allowed_profiles_under_one_lock(tmp_path: Path):
    config = tmp_path / "policy.json"
    ledgers = tmp_path / "ledgers"
    write_pilot_policy(config)
    first_profile = tiny_profile("p1")
    second_profile = tiny_profile("p2")
    first_ledger = BudgetLedger(ledgers / "p1.json", first_profile)
    second_ledger = BudgetLedger(ledgers / "p2.json", second_profile)
    first_guard = PilotBudgetGuard(config, ledgers, first_profile)
    second_guard = PilotBudgetGuard(config, ledgers, second_profile)

    first_guard.reserve(first_ledger, "a" * 64)
    first_summary = first_guard.summary()
    assert first_summary["committed_inr"] == "0.000200000"
    assert first_summary["global_max_inr"] == "0.000500000"
    assert first_summary["groups"]["group"]["committed_inr"] == "0.000200000"
    second_guard.reserve(second_ledger, "b" * 64)
    second_summary = second_guard.summary()
    assert second_summary["committed_inr"] == "0.000400000"
    assert second_summary["profiles"] == {
        "p1": "0.000200000",
        "p2": "0.000200000",
    }
    with pytest.raises(BudgetError, match="pilot-wide"):
        first_guard.reserve(first_ledger, "c" * 64)


def test_pilot_guard_refuses_unknown_or_mutated_live_profiles(tmp_path: Path):
    config = tmp_path / "policy.json"
    ledgers = tmp_path / "ledgers"
    write_pilot_policy(config)
    with pytest.raises(LedgerError, match="not present"):
        PilotBudgetGuard(config, ledgers, tiny_profile("unknown"))
    with pytest.raises(LedgerError, match="differs"):
        PilotBudgetGuard(
            config,
            ledgers,
            tiny_profile("p1", max_completion_tokens=9),
        )


def test_committed_real_policy_has_exact_100_inr_global_ceiling(tmp_path: Path):
    project = Path(__file__).resolve().parents[1]
    config = project / "configs" / "sarvam_budget_profiles.json"
    frozen = BudgetProfile(
        profile_id="aibuildai-v1-spooky-candidate-v1",
        max_attempts=35,
        max_nano_inr=21 * NANO_RUPEES_PER_RUPEE,
        max_completion_tokens=4096,
    )
    guard = PilotBudgetGuard(config, tmp_path / "ledgers", frozen)
    summary = guard.summary()
    assert summary["global_max_inr"] == "100.000000000"
    assert summary["unallocated_contingency_inr"] == "0.200000000"
    assert summary["groups"]["aibuildai_candidate"]["max_inr"] == "25.800000000"
    assert summary["committed_inr"] == "0.000000000"

    rescue = BudgetProfile(
        profile_id="aibuildai-v1-spooky-candidate-rescue-v1",
        max_attempts=8,
        max_nano_inr=int(Decimal("4.8") * NANO_RUPEES_PER_RUPEE),
        max_completion_tokens=4096,
    )
    rescue_guard = PilotBudgetGuard(config, tmp_path / "ledgers", rescue)
    assert rescue_guard.summary()["global_max_inr"] == "100.000000000"
