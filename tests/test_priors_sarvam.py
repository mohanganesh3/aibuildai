import json
import stat
from pathlib import Path

import pytest
import yaml

from src import priors_sarvam as priors


LOCAL_BASE = "http://127.0.0.1:18081/v1"


def budget_environ(local_key: str) -> dict[str, str]:
    return {
        "LLM_BASE_URL": LOCAL_BASE,
        "LLM_API_KEY": local_key,
        "LLM_BUDGET_PROFILE_ID": priors.BUDGET_PROFILE_ID,
    }


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else (
            json.dumps(payload) if payload is not None else ""
        )

    def json(self):
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload


class FakeHealthResponse:
    status_code = 200

    def json(self):
        return {
            "status": "ok",
            "profile_id": priors.BUDGET_PROFILE_ID,
            "pilot_budget": {"config_sha256": "d" * 64},
        }


def health_get(_url, **_kwargs):
    return FakeHealthResponse()


def write_spec(tmp_path: Path) -> Path:
    spec = {
        "task": "generic_text_task",
        "metric": "logloss",
        "n_folds": 5,
        "rows": {
            f"row_{index}": {"kind": "estimator", "params": {"size": index + 1}}
            for index in range(5)
        },
        "columns": {
            "D0_baseline": {"op": "none"},
            **{
                f"D{index}_transform": {"op": "transform", "strength": index}
                for index in range(1, 7)
            },
        },
    }
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def success_response(rationale="Configuration-only estimate.", usage=None):
    parsed = {
        "expected_gain_pct": 1.25,
        "expected_cost_s": 12.5,
        "rationale": rationale,
    }
    return FakeResponse(
        payload={
            "model": priors.MODEL,
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(parsed)},
                }
            ],
            "usage": usage
            or {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }
    )


def test_d0_is_local_and_all_30_requests_use_strict_schema(tmp_path):
    spec_path = write_spec(tmp_path)
    cache_path = tmp_path / "priors.json"
    secret = "sk_FAKE_SCHEMA_12345678"
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return success_response()

    cache = priors.collect_priors(
        spec_path,
        cache_path,
        post=post,
        sleep=lambda _: None,
        environ=budget_environ(secret),
        get=health_get,
    )

    assert len(calls) == 30
    assert cache["_meta"]["http_attempts"] == 30
    assert cache["_meta"]["completed_nonbaseline"] == 30
    assert cache["_meta"]["failed_nonbaseline"] == 0
    assert cache["_meta"]["model"] == "sarvam-105b"
    assert cache["_meta"]["endpoint"] == LOCAL_BASE + "/chat/completions"
    assert cache["_meta"]["upstream_endpoint"] == priors.UPSTREAM_ENDPOINT
    assert cache["_meta"]["budget_profile_id"] == priors.BUDGET_PROFILE_ID
    assert cache["_meta"]["pilot_budget_config_sha256"] == "d" * 64
    assert cache["_meta"]["prompt_template_sha256"] == priors.PROMPT_TEMPLATE_SHA256
    assert len(priors.PROMPT_TEMPLATE_SHA256) == 64

    for row_index in range(5):
        baseline = cache[f"row_{row_index}__D0_baseline"]
        assert baseline["expected_gain_pct"] == 0.0
        assert baseline["expected_cost_s"] == 0.0
        assert baseline["status"]["state"] == "deterministic_baseline"
        assert baseline["status"]["attempts"] == 0
        assert baseline["attempt_history"] == []

    for url, kwargs in calls:
        assert url == LOCAL_BASE + "/chat/completions"
        assert kwargs["headers"] == {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }
        body = kwargs["json"]
        assert body["model"] == "sarvam-105b"
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == {
            "expected_gain_pct",
            "expected_cost_s",
            "rationale",
        }
        system_prompt = body["messages"][0]["content"].lower()
        assert "spooky" not in system_prompt
        assert "poe" not in system_prompt

    first = cache["row_0__D1_transform"]
    assert set(("response", "parsed", "status", "latency_s", "usage")) <= set(first)
    assert stat.S_IMODE(cache_path.stat().st_mode) == 0o600


def test_global_attempt_ceiling_includes_five_retries(tmp_path):
    spec_path = write_spec(tmp_path)
    cache_path = tmp_path / "priors.json"
    calls = 0

    def post(_url, **_kwargs):
        nonlocal calls
        calls += 1
        if calls <= 10 and calls % 2 == 1:
            return FakeResponse(
                payload={
                    "model": priors.MODEL,
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "not-json"},
                        }
                    ],
                    "usage": {"total_tokens": 2},
                }
            )
        if calls > priors.MAX_HTTP_ATTEMPTS:
            pytest.fail("collector made a 36th HTTP attempt")
        return success_response()

    cache = priors.collect_priors(
        spec_path,
        cache_path,
        post=post,
        sleep=lambda _: None,
        environ=budget_environ("sk_FAKE_CEILING_12345678"),
        get=health_get,
    )

    assert calls == 35
    assert cache["_meta"]["http_attempts"] == 35
    assert cache["_meta"]["successful_nonbaseline"] == 30
    assert cache["_meta"]["failed_nonbaseline"] == 0


def test_atomic_cache_resumes_after_interrupted_reserved_attempt(tmp_path):
    spec_path = write_spec(tmp_path)
    cache_path = tmp_path / "priors.json"
    first_run_calls = 0

    def interrupted_post(_url, **_kwargs):
        nonlocal first_run_calls
        first_run_calls += 1
        if first_run_calls == 3:
            raise KeyboardInterrupt
        return success_response()

    with pytest.raises(KeyboardInterrupt):
        priors.collect_priors(
            spec_path,
            cache_path,
            post=interrupted_post,
            sleep=lambda _: None,
            environ=budget_environ("sk_FAKE_RESUME_12345678"),
            get=health_get,
        )

    partial = json.loads(cache_path.read_text(encoding="utf-8"))
    assert partial["_meta"]["http_attempts"] == 3
    assert partial["_meta"]["successful_nonbaseline"] == 2
    pending = [
        entry
        for key, entry in partial.items()
        if key != "_meta" and entry["status"]["state"] == "pending"
    ]
    assert len(pending) == 1
    assert pending[0]["attempt_history"][-1]["status"]["state"] == "reserved"

    resume_calls = 0

    def resume_post(_url, **_kwargs):
        nonlocal resume_calls
        resume_calls += 1
        return success_response()

    completed = priors.collect_priors(
        spec_path,
        cache_path,
        post=resume_post,
        sleep=lambda _: None,
        environ=budget_environ("sk_FAKE_RESUME_12345678"),
        get=health_get,
    )
    assert resume_calls == 28
    assert completed["_meta"]["http_attempts"] == 31
    assert completed["_meta"]["successful_nonbaseline"] == 30

    def forbidden_post(*_args, **_kwargs):
        pytest.fail("a complete cache must not make another request")

    cached = priors.collect_priors(
        spec_path,
        cache_path,
        post=forbidden_post,
        sleep=lambda _: None,
        environ={},
    )
    assert cached["_meta"]["http_attempts"] == 31


def test_response_and_usage_are_redacted_before_cache_or_progress(tmp_path, capsys):
    spec_path = write_spec(tmp_path)
    cache_path = tmp_path / "priors.json"
    secret = "sk_FAKE_REDACTION_12345678"
    calls = 0

    def post(_url, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return FakeResponse(
                status_code=500,
                payload={
                    "error": {
                        "code": "server_error",
                        "message": f"echo {secret} and Bearer {secret}",
                        "request_id": secret,
                    }
                },
            )
        return success_response(
            rationale=f"do not retain {secret}",
            usage={"prompt_tokens": 4, "total_tokens": 7, "debug": secret},
        )

    cache = priors.collect_priors(
        spec_path,
        cache_path,
        post=post,
        sleep=lambda _: None,
        environ=budget_environ(secret),
        progress=print,
        get=health_get,
    )

    serialized = cache_path.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert secret not in serialized
    assert secret not in captured.out
    assert secret not in captured.err
    assert "Bearer" not in serialized
    assert "[REDACTED]" in serialized

    first = cache["row_0__D1_transform"]
    assert first["attempt_history"][0]["status"]["state"] == "http_error"
    assert "[REDACTED]" in json.dumps(first["attempt_history"][0]["response"])
    assert first["parsed"]["rationale"] == "do not retain [REDACTED]"
    assert first["attempt_history"][1]["usage"]["debug"] == "[REDACTED]"


def test_invalid_schema_is_cached_safely_then_retried(tmp_path):
    spec_path = write_spec(tmp_path)
    cache_path = tmp_path / "priors.json"
    calls = 0

    def post(_url, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            invalid = {
                "expected_gain_pct": 1.0,
                "expected_cost_s": 2.0,
                "rationale": "Has an extra field.",
                "unexpected": True,
            }
            return FakeResponse(
                payload={
                    "model": priors.MODEL,
                    "choices": [{"message": {"content": json.dumps(invalid)}}],
                    "usage": {"total_tokens": 5},
                }
            )
        return success_response()

    cache = priors.collect_priors(
        spec_path,
        cache_path,
        post=post,
        sleep=lambda _: None,
        environ=budget_environ("sk_FAKE_VALIDATION_12345678"),
        get=health_get,
    )

    assert calls == 31
    first = cache["row_0__D1_transform"]
    assert len(first["attempt_history"]) == 2
    assert first["attempt_history"][0]["status"]["state"] == "invalid_response"
    assert first["attempt_history"][1]["status"]["state"] == "ok"
    assert first["status"]["state"] == "ok"


def test_stops_immediately_after_fourth_final_failure(tmp_path):
    spec_path = write_spec(tmp_path)
    cache_path = tmp_path / "priors.json"
    calls = 0

    def post(_url, **_kwargs):
        nonlocal calls
        calls += 1
        return FakeResponse(
            status_code=400,
            payload={
                "error": {
                    "code": "invalid_request_error",
                    "message": "bad request",
                }
            },
        )

    with pytest.raises(priors.TooManyPriorFailures, match="exceed 10%"):
        priors.collect_priors(
            spec_path,
            cache_path,
            post=post,
            sleep=lambda _: None,
            environ=budget_environ("sk_FAKE_FAILURE_12345678"),
            get=health_get,
        )

    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert calls == 4
    assert cache["_meta"]["http_attempts"] == 4
    assert cache["_meta"]["failed_nonbaseline"] == 4
    assert cache["_meta"]["completed_nonbaseline"] == 4


def test_manual_external_gate_change_does_not_invalidate_paid_cache(tmp_path):
    spec_path = write_spec(tmp_path)
    spec = yaml.safe_load(spec_path.read_text())
    spec["external_data_confirmed_legal"] = False
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    cache_path = tmp_path / "priors.json"
    calls = 0

    def post(_url, **_kwargs):
        nonlocal calls
        calls += 1
        return success_response()

    first = priors.collect_priors(
        spec_path,
        cache_path,
        post=post,
        sleep=lambda _: None,
        environ=budget_environ("sk_FAKE_GATE_12345678"),
        get=health_get,
    )
    spec["external_data_confirmed_legal"] = True
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    second = priors.collect_priors(
        spec_path,
        cache_path,
        post=lambda *_args, **_kwargs: pytest.fail("cache should be reused"),
        environ={},
    )
    assert calls == 30
    assert second["_meta"]["spec_sha256"] == first["_meta"]["spec_sha256"]


def test_prior_collector_refuses_nonlocal_or_wrong_profile_transport(tmp_path: Path):
    spec_path = write_spec(tmp_path)
    with pytest.raises(priors.SarvamAuthenticationError, match="localhost"):
        priors.collect_priors(
            spec_path,
            tmp_path / "external.json",
            post=lambda *_args, **_kwargs: pytest.fail("must stop before request"),
            environ={
                "LLM_BASE_URL": "https://api.sarvam.ai/v1",
                "LLM_API_KEY": "local-only",
                "LLM_BUDGET_PROFILE_ID": priors.BUDGET_PROFILE_ID,
            },
        )
    with pytest.raises(priors.SarvamAuthenticationError, match="matching"):
        priors.collect_priors(
            spec_path,
            tmp_path / "wrong-profile.json",
            post=lambda *_args, **_kwargs: pytest.fail("must stop before request"),
            environ={
                "LLM_BASE_URL": LOCAL_BASE,
                "LLM_API_KEY": "local-only",
                "LLM_BUDGET_PROFILE_ID": "different-profile",
            },
        )
