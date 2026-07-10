#!/usr/bin/env python3
"""Fail-closed, localhost-only Sarvam chat-completion budget forwarder.

The proxy deliberately stores only request hashes and token/cost metadata. Prompt,
response, authorization, and tool payloads are never written to its ledger.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import secrets
import signal
import ssl
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse


NANO_RUPEES_PER_RUPEE = 1_000_000_000
INPUT_NANO_RUPEES_PER_TOKEN = 4_000
CACHED_INPUT_NANO_RUPEES_PER_TOKEN = 2_500
OUTPUT_NANO_RUPEES_PER_TOKEN = 16_000
PRICING_CHECKED_ON = "2026-07-10"
MODEL = "sarvam-105b"
CHAT_PATH = "/v1/chat/completions"
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
SARVAM_REQUEST_FIELDS = {
    "frequency_penalty",
    "max_tokens",
    "messages",
    "model",
    "n",
    "presence_penalty",
    "reasoning_effort",
    "response_format",
    "seed",
    "stop",
    "stream",
    "temperature",
    "tool_choice",
    "tools",
    "top_p",
    "wiki_grounding",
}
SARVAM_MESSAGE_FIELDS = {
    "assistant": {"role", "content", "tool_calls"},
    "system": {"role", "content"},
    "tool": {"role", "content", "tool_call_id"},
    "user": {"role", "content"},
}


class BudgetError(RuntimeError):
    """A request cannot be admitted by the frozen budget profile."""


class LedgerError(RuntimeError):
    """The durable ledger is absent, incompatible, or corrupt."""


def decimal_rupees_to_nano(value: Any, label: str) -> int:
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise LedgerError(f"{label} must be a decimal INR amount") from exc
    nano = amount * NANO_RUPEES_PER_RUPEE
    if not amount.is_finite() or amount <= 0 or nano != nano.to_integral_value():
        raise LedgerError(f"{label} must be positive to nano-rupee precision")
    return int(nano)


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_rupees(value: str) -> int:
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("max INR must be a decimal number") from exc
    nano = amount * NANO_RUPEES_PER_RUPEE
    if amount <= 0 or nano != nano.to_integral_value():
        raise argparse.ArgumentTypeError("max INR must be positive to nano-rupee precision")
    return int(nano)


def rupees(nano_rupees: int) -> str:
    return format(Decimal(nano_rupees) / NANO_RUPEES_PER_RUPEE, ".9f")


@dataclass(frozen=True)
class BudgetProfile:
    profile_id: str
    max_attempts: int
    max_nano_inr: int
    max_completion_tokens: int
    context_window_tokens: int = 131_072
    model: str = MODEL
    pricing_checked_on: str = PRICING_CHECKED_ON
    input_nano_rupees_per_token: int = INPUT_NANO_RUPEES_PER_TOKEN
    cached_input_nano_rupees_per_token: int = CACHED_INPUT_NANO_RUPEES_PER_TOKEN
    output_nano_rupees_per_token: int = OUTPUT_NANO_RUPEES_PER_TOKEN

    def __post_init__(self) -> None:
        if not self.profile_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in self.profile_id):
            raise ValueError("profile_id must contain only letters, numbers, dash, underscore, or dot")
        if self.max_attempts <= 0 or self.max_completion_tokens <= 0:
            raise ValueError("attempt and completion-token ceilings must be positive")
        if self.context_window_tokens <= 0 or self.max_nano_inr <= 0:
            raise ValueError("context and INR ceilings must be positive")

    @property
    def reservation_nano_inr(self) -> int:
        # Reserve the entire 128K context on every call. This is intentionally much
        # more conservative than estimating tokens from bytes and makes admission
        # independent of an unofficial tokenizer.
        return (
            self.context_window_tokens * self.input_nano_rupees_per_token
            + self.max_completion_tokens * self.output_nano_rupees_per_token
        )

    def frozen_dict(self) -> dict[str, Any]:
        return asdict(self)


def usage_cost_nano(usage: dict[str, Any], profile: BudgetProfile) -> tuple[int, dict[str, int]]:
    def token_int(name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise LedgerError(f"invalid {name} in provider usage")
        return value

    prompt = token_int("prompt_tokens", usage.get("prompt_tokens"))
    completion = token_int("completion_tokens", usage.get("completion_tokens"))
    if prompt > profile.context_window_tokens:
        raise LedgerError("reported prompt tokens exceed the frozen context ceiling")
    if completion > profile.max_completion_tokens:
        raise LedgerError("reported completion tokens exceed the frozen completion ceiling")
    details = usage.get("prompt_tokens_details") or {}
    if not isinstance(details, dict):
        raise LedgerError("invalid prompt_tokens_details in provider usage")
    cached = token_int("cached_tokens", details.get("cached_tokens", 0))
    if cached > prompt:
        raise LedgerError("cached tokens exceed prompt tokens")
    uncached = prompt - cached
    charged = (
        uncached * profile.input_nano_rupees_per_token
        + cached * profile.cached_input_nano_rupees_per_token
        + completion * profile.output_nano_rupees_per_token
    )
    return charged, {
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


class BudgetLedger:
    """Atomic JSON ledger serialized by a separate, stable flock file."""

    def __init__(self, path: Path, profile: BudgetProfile):
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.profile = profile
        self.path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.path.parent, 0o700)
        with self._locked():
            if self.path.exists():
                state = self._read_unlocked()
                self._validate_state(state)
            else:
                now = utc_timestamp()
                self._write_unlocked(
                    {
                        "schema_version": 1,
                        "created_at": now,
                        "updated_at": now,
                        "profile": profile.frozen_dict(),
                        "attempts_started": 0,
                        "entries": [],
                    }
                )

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read_unlocked(self) -> dict[str, Any]:
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LedgerError("budget ledger is unreadable or invalid JSON") from exc
        if not isinstance(state, dict):
            raise LedgerError("budget ledger root must be an object")
        return state

    def _validate_state(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != 1:
            raise LedgerError("unsupported budget ledger schema")
        if state.get("profile") != self.profile.frozen_dict():
            raise LedgerError("existing ledger does not match the frozen budget profile")
        if not isinstance(state.get("entries"), list):
            raise LedgerError("budget ledger entries must be a list")
        if state.get("attempts_started") != len(state["entries"]):
            raise LedgerError("budget ledger attempt counter does not match entries")

    def _write_unlocked(self, state: dict[str, Any]) -> None:
        state["updated_at"] = utc_timestamp()
        encoded = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode()
        fd, temp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=self.path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
            dir_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temp_name)

    @staticmethod
    def _committed_nano(state: dict[str, Any]) -> int:
        total = 0
        for entry in state["entries"]:
            if entry.get("status") == "reserved":
                total += int(entry["reserved_nano_inr"])
            else:
                total += int(entry["charged_nano_inr"])
        return total

    def reserve(
        self,
        body_sha256: str,
        policy_adjustments: dict[str, Any] | None = None,
    ) -> str:
        with self._locked():
            state = self._read_unlocked()
            self._validate_state(state)
            if state["attempts_started"] >= self.profile.max_attempts:
                raise BudgetError("attempt ceiling reached")
            committed = self._committed_nano(state)
            reservation = self.profile.reservation_nano_inr
            if committed + reservation > self.profile.max_nano_inr:
                raise BudgetError("INR ceiling cannot admit another worst-case request")
            request_id = secrets.token_hex(16)
            state["attempts_started"] += 1
            entry = {
                "request_id": request_id,
                "started_at": utc_timestamp(),
                "body_sha256": body_sha256,
                "status": "reserved",
                "reserved_nano_inr": reservation,
                "reserved_inr": rupees(reservation),
            }
            if policy_adjustments:
                entry["policy_adjustments"] = policy_adjustments
            state["entries"].append(entry)
            self._write_unlocked(state)
            return request_id

    def finalize(
        self,
        request_id: str,
        *,
        http_status: int | None,
        usage: dict[str, Any] | None,
        outcome: str,
    ) -> None:
        with self._locked():
            state = self._read_unlocked()
            self._validate_state(state)
            matches = [entry for entry in state["entries"] if entry.get("request_id") == request_id]
            if len(matches) != 1:
                raise LedgerError("reservation not found exactly once")
            entry = matches[0]
            if entry.get("status") != "reserved":
                raise LedgerError("reservation was already finalized")

            charged = int(entry["reserved_nano_inr"])
            normalized_usage: dict[str, int] | None = None
            accounting = "worst_case_upper_bound"
            if 200 <= (http_status or 0) < 300 and usage is not None:
                try:
                    actual, normalized_usage = usage_cost_nano(usage, self.profile)
                except LedgerError:
                    outcome = "success_invalid_usage"
                else:
                    if actual > charged:
                        # Preserve the actual amount and make the invariant failure visible.
                        charged = actual
                        outcome = "accounting_bound_exceeded"
                        accounting = "reported_usage_exceeded_reservation"
                    else:
                        charged = actual
                        accounting = "provider_reported_usage"

            entry.update(
                {
                    "finished_at": utc_timestamp(),
                    "status": outcome,
                    "http_status": http_status,
                    "charged_nano_inr": charged,
                    "charged_inr": rupees(charged),
                    "accounting": accounting,
                }
            )
            if normalized_usage is not None:
                entry["usage"] = normalized_usage
            self._write_unlocked(state)

    def summary(self) -> dict[str, Any]:
        with self._locked():
            state = self._read_unlocked()
            self._validate_state(state)
            committed = self._committed_nano(state)
            return {
                "profile_id": self.profile.profile_id,
                "attempts_started": state["attempts_started"],
                "max_attempts": self.profile.max_attempts,
                "committed_inr": rupees(committed),
                "max_inr": rupees(self.profile.max_nano_inr),
                "reservation_per_attempt_inr": rupees(self.profile.reservation_nano_inr),
            }


class PilotBudgetGuard:
    """Pilot-wide cap and exact live-profile allowlist.

    Every live forwarder shares one lock. Under that lock the guard scans all
    configured per-profile ledgers, then performs the normal profile reserve.
    A crash after reserve is conservative because the durable profile entry is
    included in every later scan.
    """

    ROOT_KEYS = {
        "schema_version",
        "pilot_id",
        "global_max_inr",
        "unallocated_contingency_inr",
        "groups",
        "profiles",
    }
    PROFILE_KEYS = {
        "group",
        "max_attempts",
        "max_inr",
        "max_completion_tokens",
        "context_window_tokens",
    }

    def __init__(
        self,
        config_path: Path,
        ledger_dir: Path,
        profile: BudgetProfile,
    ):
        self.config_path = Path(config_path).resolve(strict=True)
        self.ledger_dir = Path(ledger_dir).resolve()
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.ledger_dir, 0o700)
        self.lock_path = self.ledger_dir / ".pilot-budget.lock"
        try:
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LedgerError("pilot budget config is unreadable or invalid JSON") from exc
        if not isinstance(config, dict) or set(config) != self.ROOT_KEYS:
            raise LedgerError("pilot budget config has an invalid root schema")
        if config.get("schema_version") != 1:
            raise LedgerError("unsupported pilot budget config schema")
        if not isinstance(config.get("pilot_id"), str) or not config["pilot_id"]:
            raise LedgerError("pilot budget config lacks a pilot ID")
        groups = config.get("groups")
        profiles = config.get("profiles")
        if not isinstance(groups, dict) or not groups:
            raise LedgerError("pilot budget groups must be a nonempty mapping")
        if not isinstance(profiles, dict) or not profiles:
            raise LedgerError("pilot budget profiles must be a nonempty mapping")
        self.global_max_nano = decimal_rupees_to_nano(
            config["global_max_inr"], "global_max_inr"
        )
        self.contingency_nano = decimal_rupees_to_nano(
            config["unallocated_contingency_inr"],
            "unallocated_contingency_inr",
        )
        self.group_max_nano: dict[str, int] = {}
        for group_id, value in groups.items():
            if (
                not isinstance(group_id, str)
                or not group_id
                or not isinstance(value, dict)
                or set(value) != {"max_inr"}
            ):
                raise LedgerError("pilot budget group has an invalid schema")
            self.group_max_nano[group_id] = decimal_rupees_to_nano(
                value["max_inr"], f"group {group_id} max_inr"
            )
        if sum(self.group_max_nano.values()) + self.contingency_nano != self.global_max_nano:
            raise LedgerError(
                "pilot group caps plus unallocated contingency must equal the global cap"
            )

        self.allowed_profiles: dict[str, tuple[str, BudgetProfile]] = {}
        allocated_by_group = {group_id: 0 for group_id in self.group_max_nano}
        for profile_id, value in profiles.items():
            if (
                not isinstance(profile_id, str)
                or not profile_id
                or not isinstance(value, dict)
                or set(value) != self.PROFILE_KEYS
            ):
                raise LedgerError("pilot budget profile has an invalid schema")
            group_id = value["group"]
            if group_id not in self.group_max_nano:
                raise LedgerError(f"pilot profile {profile_id} names an unknown group")
            for name in ("max_attempts", "max_completion_tokens", "context_window_tokens"):
                item = value[name]
                if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                    raise LedgerError(f"pilot profile {profile_id} has invalid {name}")
            max_nano = decimal_rupees_to_nano(
                value["max_inr"], f"profile {profile_id} max_inr"
            )
            frozen = BudgetProfile(
                profile_id=profile_id,
                max_attempts=value["max_attempts"],
                max_nano_inr=max_nano,
                max_completion_tokens=value["max_completion_tokens"],
                context_window_tokens=value["context_window_tokens"],
            )
            if frozen.max_attempts * frozen.reservation_nano_inr > frozen.max_nano_inr:
                raise LedgerError(
                    f"pilot profile {profile_id} cannot reserve all declared attempts"
                )
            allocated_by_group[group_id] += max_nano
            self.allowed_profiles[profile_id] = (group_id, frozen)
        for group_id, allocated in allocated_by_group.items():
            if allocated > self.group_max_nano[group_id]:
                raise LedgerError(f"pilot profiles over-allocate group {group_id}")

        if profile.profile_id not in self.allowed_profiles:
            raise LedgerError("live profile is not present in the pilot budget allowlist")
        self.group_id, expected_profile = self.allowed_profiles[profile.profile_id]
        if profile.frozen_dict() != expected_profile.frozen_dict():
            raise LedgerError("live profile differs from the exact pilot budget allowlist")
        self.profile = profile
        self.pilot_id = config["pilot_id"]
        self.config_sha256 = hashlib.sha256(self.config_path.read_bytes()).hexdigest()

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        descriptor = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            os.fchmod(descriptor, 0o600)
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _scan_unlocked(self) -> tuple[int, dict[str, int], dict[str, int]]:
        total = 0
        groups = {group_id: 0 for group_id in self.group_max_nano}
        profiles = {profile_id: 0 for profile_id in self.allowed_profiles}
        for profile_id, (group_id, expected_profile) in self.allowed_profiles.items():
            path = self.ledger_dir / f"{profile_id}.json"
            if not path.exists():
                continue
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise LedgerError(
                    f"configured pilot ledger {profile_id} is unreadable or corrupt"
                ) from exc
            if (
                not isinstance(state, dict)
                or state.get("schema_version") != 1
                or state.get("profile") != expected_profile.frozen_dict()
                or not isinstance(state.get("entries"), list)
                or state.get("attempts_started") != len(state["entries"])
                or state["attempts_started"] > expected_profile.max_attempts
            ):
                raise LedgerError(f"configured pilot ledger {profile_id} is incompatible")
            try:
                committed = BudgetLedger._committed_nano(state)
            except (KeyError, TypeError, ValueError) as exc:
                raise LedgerError(
                    f"configured pilot ledger {profile_id} has invalid entries"
                ) from exc
            if committed < 0 or committed > expected_profile.max_nano_inr:
                raise LedgerError(f"configured pilot ledger {profile_id} exceeds its cap")
            profiles[profile_id] = committed
            groups[group_id] += committed
            total += committed
        if total > self.global_max_nano:
            raise LedgerError("existing pilot ledgers exceed the global cap")
        for group_id, committed in groups.items():
            if committed > self.group_max_nano[group_id]:
                raise LedgerError(f"existing pilot ledgers exceed group {group_id}")
        return total, groups, profiles

    def reserve(
        self,
        ledger: BudgetLedger,
        body_sha256: str,
        policy_adjustments: dict[str, Any] | None = None,
    ) -> str:
        if ledger.profile.frozen_dict() != self.profile.frozen_dict():
            raise LedgerError("pilot guard was paired with a different profile ledger")
        with self._locked():
            total, groups, _profiles = self._scan_unlocked()
            reservation = self.profile.reservation_nano_inr
            if total + reservation > self.global_max_nano:
                raise BudgetError("pilot-wide INR ceiling cannot admit another request")
            if groups[self.group_id] + reservation > self.group_max_nano[self.group_id]:
                raise BudgetError(
                    f"pilot group {self.group_id} cannot admit another request"
                )
            return ledger.reserve(body_sha256, policy_adjustments)

    def summary(self) -> dict[str, Any]:
        with self._locked():
            total, groups, profiles = self._scan_unlocked()
        return {
            "pilot_id": self.pilot_id,
            "config_sha256": self.config_sha256,
            "committed_inr": rupees(total),
            "global_max_inr": rupees(self.global_max_nano),
            "unallocated_contingency_inr": rupees(self.contingency_nano),
            "groups": {
                group_id: {
                    "committed_inr": rupees(groups[group_id]),
                    "max_inr": rupees(self.group_max_nano[group_id]),
                }
                for group_id in sorted(groups)
            },
            "profiles": {
                profile_id: rupees(profiles[profile_id])
                for profile_id in sorted(profiles)
            },
        }


def _flatten_text_content(content: Any, role: str) -> tuple[str | None, bool]:
    if isinstance(content, str):
        return content, False
    if content is None and role == "assistant":
        return None, False
    if not isinstance(content, list):
        raise BudgetError(f"{role} message content is not supported by Sarvam")

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ):
            parts.append(block["text"])
        else:
            raise BudgetError(
                f"{role} message contains a non-text content block unsupported by Sarvam"
            )
    flattened = "\n\n".join(parts)
    if role != "assistant" and not flattened:
        raise BudgetError(f"{role} message content cannot be empty")
    return flattened, True


def _normalize_messages(messages: list[Any]) -> tuple[list[dict[str, Any]], int]:
    normalized: list[dict[str, Any]] = []
    flattened_count = 0
    for position, raw in enumerate(messages):
        if not isinstance(raw, dict):
            raise BudgetError(f"message {position} must be an object")
        role = raw.get("role")
        if role not in SARVAM_MESSAGE_FIELDS:
            raise BudgetError(f"message {position} has an unsupported role")
        unknown = set(raw) - SARVAM_MESSAGE_FIELDS[role]
        if unknown:
            raise BudgetError(
                f"{role} message has fields outside the frozen Sarvam schema: "
                + ", ".join(sorted(unknown))
            )
        message = dict(raw)
        content, flattened = _flatten_text_content(message.get("content"), role)
        message["content"] = content
        flattened_count += int(flattened)
        if role == "tool" and not isinstance(message.get("tool_call_id"), str):
            raise BudgetError("tool message requires a string tool_call_id")
        if role == "assistant" and content is None and not isinstance(
            message.get("tool_calls"), list
        ):
            raise BudgetError("assistant message requires content or tool_calls")
        normalized.append(message)
    return normalized, flattened_count


def sanitize_request(
    body: dict[str, Any], profile: BudgetProfile
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        raise BudgetError("messages must be a non-empty list")

    adjustments: dict[str, Any] = {}
    if "stream_options" in body:
        body.pop("stream_options")
        adjustments["stream_options"] = {
            "action": "removed",
            "reason": "outside_frozen_sarvam_schema",
        }
    body["messages"], flattened_count = _normalize_messages(body["messages"])
    if flattened_count:
        adjustments["message_content"] = {
            "flattened_text_block_lists": flattened_count,
            "reason": "Sarvam_requires_string_message_content",
        }

    model = body.get("model", MODEL)
    if model != MODEL:
        raise BudgetError("only the frozen Sarvam model is permitted")
    body["model"] = MODEL

    if body.get("n", 1) != 1:
        raise BudgetError("only one completion per request is permitted")
    body["n"] = 1

    requested_max = body.get("max_tokens", body.get("max_completion_tokens"))
    if requested_max is None:
        requested_max = profile.max_completion_tokens
    if isinstance(requested_max, bool) or not isinstance(requested_max, int) or requested_max <= 0:
        raise BudgetError("max_tokens must be a positive integer")
    forwarded_max = min(requested_max, profile.max_completion_tokens)
    if forwarded_max != requested_max:
        adjustments["max_tokens"] = {
            "requested": requested_max,
            "forwarded": forwarded_max,
            "reason": "frozen_profile_ceiling",
        }
    body["max_tokens"] = forwarded_max
    body.pop("max_completion_tokens", None)

    unknown_request_fields = set(body) - SARVAM_REQUEST_FIELDS
    if unknown_request_fields:
        raise BudgetError(
            "request fields outside the frozen Sarvam schema: "
            + ", ".join(sorted(unknown_request_fields))
        )

    # Sarvam enables billable reasoning by default. The experiment freezes it off.
    body["reasoning_effort"] = None
    return body, adjustments


def extract_usage(payload: bytes) -> dict[str, Any] | None:
    try:
        decoded = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    usage = decoded.get("usage") if isinstance(decoded, dict) else None
    return usage if isinstance(usage, dict) else None


class BudgetProxyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        ledger: BudgetLedger,
        upstream_base: str,
        upstream_api_key: str,
        local_api_key: str,
        timeout_seconds: float,
        max_body_bytes: int,
        pilot_guard: PilotBudgetGuard | None = None,
    ):
        super().__init__(server_address, BudgetProxyHandler)
        parsed = urlparse(upstream_base.rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("upstream base must be an absolute HTTP(S) URL")
        self.ledger = ledger
        self.upstream = parsed
        self.upstream_api_key = upstream_api_key
        self.local_api_key = local_api_key
        self.timeout_seconds = timeout_seconds
        self.max_body_bytes = max_body_bytes
        self.pilot_guard = pilot_guard


class BudgetProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "PilotBudgetForwarder/1"
    server: BudgetProxyServer

    def log_message(self, _format: str, *_args: Any) -> None:
        # BaseHTTPRequestHandler includes request paths and client-supplied data in
        # some messages. Operational metadata belongs only in the redacted ledger.
        return

    def _json_response(self, status: int, code: str, message: str) -> None:
        encoded = json.dumps({"error": {"code": code, "message": message}}).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        self.send_header("connection", "close")
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(encoded)
        self.close_connection = True

    def _authorized(self) -> bool:
        supplied = self.headers.get("authorization", "")
        expected = f"Bearer {self.server.local_api_key}"
        return secrets.compare_digest(supplied, expected)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            payload = {"status": "ok", **self.server.ledger.summary()}
            if self.server.pilot_guard is not None:
                payload["pilot_budget"] = self.server.pilot_guard.summary()
            encoded = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return
        self._json_response(404, "not_found", "endpoint is not available")

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0].rstrip("/") != CHAT_PATH:
            # In particular, LiteLLM provider token-count probes are not forwarded
            # to Sarvam and therefore cannot consume a paid attempt.
            self._json_response(404, "not_found", "only chat completions are forwarded")
            return
        if not self._authorized():
            self._json_response(401, "unauthorized", "invalid local gateway credential")
            return

        try:
            content_length = int(self.headers.get("content-length", ""))
        except ValueError:
            content_length = -1
        if content_length <= 0 or content_length > self.server.max_body_bytes:
            self._json_response(413, "invalid_body_size", "request body size is not permitted")
            return
        raw = self.rfile.read(content_length)
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json_response(400, "invalid_json", "request must be valid JSON")
            return
        if not isinstance(body, dict):
            self._json_response(400, "invalid_request", "request root must be an object")
            return
        try:
            sanitized, adjustments = sanitize_request(body, self.server.ledger.profile)
        except BudgetError as exc:
            self._json_response(422, "budget_policy", str(exc))
            return
        forwarded = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":")).encode()
        body_hash = hashlib.sha256(forwarded).hexdigest()
        try:
            request_id = (
                self.server.pilot_guard.reserve(
                    self.server.ledger, body_hash, adjustments
                )
                if self.server.pilot_guard is not None
                else self.server.ledger.reserve(body_hash, adjustments)
            )
        except BudgetError as exc:
            self._json_response(429, "budget_exhausted", str(exc))
            return

        self._forward(request_id, forwarded, stream=bool(sanitized.get("stream")))

    def _connection(self) -> tuple[http.client.HTTPConnection, str]:
        parsed = self.server.upstream
        if parsed.scheme == "https":
            connection: http.client.HTTPConnection = http.client.HTTPSConnection(
                parsed.hostname,
                parsed.port or 443,
                timeout=self.server.timeout_seconds,
                context=ssl.create_default_context(),
            )
        else:
            connection = http.client.HTTPConnection(
                parsed.hostname,
                parsed.port or 80,
                timeout=self.server.timeout_seconds,
            )
        prefix = parsed.path.rstrip("/")
        path = f"{prefix}/chat/completions" if prefix.endswith("/v1") else f"{prefix}{CHAT_PATH}"
        return connection, path or CHAT_PATH

    def _forward(self, request_id: str, payload: bytes, *, stream: bool) -> None:
        status: int | None = None
        usage: dict[str, Any] | None = None
        outcome = "transport_error"
        connection: http.client.HTTPConnection | None = None
        try:
            connection, path = self._connection()
            connection.request(
                "POST",
                path,
                body=payload,
                headers={
                    "content-type": "application/json",
                    "accept": "text/event-stream" if stream else "application/json",
                    "api-subscription-key": self.server.upstream_api_key,
                },
            )
            response = connection.getresponse()
            status = response.status
            if stream and 200 <= status < 300:
                usage = self._relay_stream(response)
                outcome = "completed" if usage is not None else "success_missing_usage"
            else:
                raw_response = response.read(MAX_RESPONSE_BYTES + 1)
                if len(raw_response) > MAX_RESPONSE_BYTES:
                    outcome = "response_too_large"
                    self._json_response(502, "upstream_response_too_large", "upstream response exceeded limit")
                else:
                    if 200 <= status < 300:
                        usage = extract_usage(raw_response)
                        outcome = "completed" if usage is not None else "success_missing_usage"
                        self._relay_buffered(status, response.getheader("content-type"), raw_response)
                    else:
                        outcome = "upstream_error"
                        # Do not pass an upstream error body into LiteLLM logs: some
                        # providers echo request fragments in validation errors.
                        safe_status = status if 400 <= status <= 599 else 502
                        self._json_response(safe_status, "upstream_error", "upstream rejected the request")
        except (OSError, http.client.HTTPException, ssl.SSLError):
            outcome = "transport_error"
            self._json_response(502, "upstream_transport_error", "upstream request failed")
        finally:
            if connection is not None:
                connection.close()
            self.server.ledger.finalize(
                request_id,
                http_status=status,
                usage=usage,
                outcome=outcome,
            )

    def _relay_buffered(self, status: int, content_type: str | None, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("content-type", content_type or "application/json")
        self.send_header("content-length", str(len(payload)))
        self.send_header("connection", "close")
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(payload)
        self.close_connection = True

    def _relay_stream(self, response: http.client.HTTPResponse) -> dict[str, Any] | None:
        self.send_response(response.status)
        self.send_header("content-type", response.getheader("content-type") or "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()
        self.close_connection = True

        usage: dict[str, Any] | None = None
        downstream_alive = True
        received = 0
        while True:
            line = response.readline()
            if not line:
                break
            received += len(line)
            if received > MAX_RESPONSE_BYTES:
                return None
            if downstream_alive:
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    # Keep draining so the final usage record can still be charged.
                    downstream_alive = False
            stripped = line.strip()
            if stripped.startswith(b"data:"):
                data = stripped[5:].strip()
                if data and data != b"[DONE]":
                    with contextlib.suppress(UnicodeDecodeError, json.JSONDecodeError):
                        chunk = json.loads(data)
                        if isinstance(chunk, dict) and isinstance(chunk.get("usage"), dict):
                            usage = chunk["usage"]
        return usage


def build_server(
    host: str,
    port: int,
    *,
    ledger: BudgetLedger,
    upstream_base: str,
    upstream_api_key: str,
    local_api_key: str,
    timeout_seconds: float = 300,
    max_body_bytes: int = 16 * 1024 * 1024,
    pilot_guard: PilotBudgetGuard | None = None,
) -> BudgetProxyServer:
    return BudgetProxyServer(
        (host, port),
        ledger=ledger,
        upstream_base=upstream_base,
        upstream_api_key=upstream_api_key,
        local_api_key=local_api_key,
        timeout_seconds=timeout_seconds,
        max_body_bytes=max_body_bytes,
        pilot_guard=pilot_guard,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--max-attempts", type=int, required=True)
    parser.add_argument("--max-inr", type=parse_rupees, required=True, dest="max_nano_inr")
    parser.add_argument("--max-completion-tokens", type=int, required=True)
    parser.add_argument("--context-window-tokens", type=int, default=131_072)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--upstream-base", default="https://api.sarvam.ai/v1")
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--max-body-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--pilot-budget-config", type=Path)
    parser.add_argument("--pilot-ledger-dir", type=Path)
    args = parser.parse_args()

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("the budget forwarder may bind only to localhost")
    upstream_key = os.environ.get("SARVAM_API_KEY")
    local_key = os.environ.get("BUDGET_PROXY_LOCAL_KEY")
    if not upstream_key or not local_key:
        parser.error("SARVAM_API_KEY and BUDGET_PROXY_LOCAL_KEY must be set in process environment")
    if secrets.compare_digest(upstream_key, local_key):
        parser.error("local and upstream credentials must differ")

    profile = BudgetProfile(
        profile_id=args.profile_id,
        max_attempts=args.max_attempts,
        max_nano_inr=args.max_nano_inr,
        max_completion_tokens=args.max_completion_tokens,
        context_window_tokens=args.context_window_tokens,
    )
    upstream = urlparse(args.upstream_base.rstrip("/"))
    official_sarvam = (
        upstream.scheme == "https"
        and upstream.hostname == "api.sarvam.ai"
        and upstream.path.rstrip("/") == "/v1"
    )
    if official_sarvam and args.pilot_budget_config is None:
        parser.error("official Sarvam traffic requires the pilot-wide budget config")
    pilot_guard = None
    if args.pilot_budget_config is not None:
        ledger_dir = (args.pilot_ledger_dir or args.ledger.parent).resolve()
        expected_ledger = ledger_dir / f"{profile.profile_id}.json"
        if args.ledger.resolve() != expected_ledger:
            parser.error("live profile ledger path must match the pilot ledger directory")
        try:
            pilot_guard = PilotBudgetGuard(
                args.pilot_budget_config,
                ledger_dir,
                profile,
            )
        except LedgerError as exc:
            parser.error(str(exc))
    ledger = BudgetLedger(args.ledger, profile)
    server = build_server(
        args.host,
        args.port,
        ledger=ledger,
        upstream_base=args.upstream_base,
        upstream_api_key=upstream_key,
        local_api_key=local_key,
        timeout_seconds=args.timeout_seconds,
        max_body_bytes=args.max_body_bytes,
        pilot_guard=pilot_guard,
    )
    stop = threading.Event()

    def request_stop(_signum: int, _frame: Any) -> None:
        if not stop.is_set():
            stop.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    print(
        json.dumps(
            {
                "event": "budget_forwarder_started",
                "host": args.host,
                "port": args.port,
                **ledger.summary(),
                "pilot_budget": pilot_guard.summary() if pilot_guard else None,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
