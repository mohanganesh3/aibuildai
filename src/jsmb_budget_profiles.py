#!/usr/bin/env python3
"""Generate the frozen fail-closed Sarvam budget allowlist for JSMB-8.

The emitted JSON intentionally matches ``PilotBudgetGuard.ROOT_KEYS`` exactly.
Model and pricing locks live in ``BudgetProfile`` and are checked here before a
profile object is exposed; adding them to the JSON would make the gateway reject
the configuration as an unknown schema.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from gateway.budget_forwarder import (
    CACHED_INPUT_NANO_RUPEES_PER_TOKEN,
    INPUT_NANO_RUPEES_PER_TOKEN,
    MODEL as GATEWAY_MODEL,
    NANO_RUPEES_PER_RUPEE,
    OUTPUT_NANO_RUPEES_PER_TOKEN,
    PRICING_CHECKED_ON,
    BudgetProfile,
)


SCHEMA_VERSION = 1
PILOT_ID = "jsmb-8-sarvam-v7"
SARVAM_MODEL = "sarvam-105b"
CONTEXT_WINDOW_TOKENS = 32_000
MAX_COMPLETION_TOKENS = 4_000
GLOBAL_MAX_INR = Decimal("890")
CONTINGENCY_INR = Decimal("30")
FROZEN_CONFIG_SHA256 = "7177d99f887f7605af092a5c6696fc99ddb7d11a777cbad585e04e4513f1f824"
AGENT_SEEDS = (0, 1, 2)
TASK_IDS = (
    "aerial-cactus-identification",
    "denoising-dirty-documents",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "nomad2018-predict-transparent-conductors",
    "spooky-author-identification",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
)

# family: (profile prefix, pilot group, max INR/profile, attempts/profile, group cap)
FAMILIES: Mapping[str, tuple[str, str, Decimal, int, Decimal]] = MappingProxyType({
    "aopen": ("jsmb-aopen", "a_open", Decimal("10"), 2, Decimal("240")),
    "datamaster": ("jsmb-datamaster", "datamaster", Decimal("20"), 16, Decimal("500")),
    "valuation": ("jsmb-valuation", "priors_valuation", Decimal("5"), 4, Decimal("120")),
})

NOMAD_RETRY_TASK_ID = "nomad2018-predict-transparent-conductors"
NOMAD_RETRY_AGENT_SEED = 1
NOMAD_SEED1_DATAMASTER_LEGACY_PROFILE_ID = (
    "jsmb-datamaster-nomad2018-predict-transparent-conductors-seed-1-v1"
)
NOMAD_SEED1_DATAMASTER_FAILED_RETRY_PROFILE_ID = (
    "jsmb-datamaster-nomad2018-predict-transparent-conductors-seed-1-v2"
)
NOMAD_SEED1_DATAMASTER_INTERRUPTED_PREFLIGHT_PROFILE_ID = (
    "jsmb-datamaster-nomad2018-predict-transparent-conductors-seed-1-v3"
)
NOMAD_SEED1_DATAMASTER_FAILED_RUNTIME_PROFILE_ID = (
    "jsmb-datamaster-nomad2018-predict-transparent-conductors-seed-1-v4"
)
NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID = (
    "jsmb-datamaster-nomad2018-predict-transparent-conductors-seed-1-v5"
)
NOMAD_RETRY_MAX_INR = Decimal("4")
NOMAD_RETRY_MAX_ATTEMPTS = 16
DATAMASTER_CONTROL_SMOKE_PROFILE_ID = "jsmb-datamaster-control-shape-smoke-v1"


class BudgetProfileConfigError(ValueError):
    """The JSMB budget frame is inconsistent or has drifted from its freeze."""


def _inr_text(value: Decimal) -> str:
    if value != value.to_integral_value():
        raise BudgetProfileConfigError("JSMB INR caps must be whole rupees")
    return str(int(value))


def _decimal_inr(value: Any, label: str) -> Decimal:
    if isinstance(value, bool):
        raise BudgetProfileConfigError(f"{label} must be a decimal INR value")
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise BudgetProfileConfigError(f"{label} must be a decimal INR value") from exc
    if not amount.is_finite() or amount <= 0:
        raise BudgetProfileConfigError(f"{label} must be positive and finite")
    nano = amount * NANO_RUPEES_PER_RUPEE
    if nano != nano.to_integral_value():
        raise BudgetProfileConfigError(f"{label} is not exact to nano-rupee precision")
    return amount


def legacy_profile_id(family: str, task_id: str, agent_seed: int) -> str:
    """Return the original v1 profile ID retained for durable-ledger accounting."""

    if not isinstance(family, str) or family not in FAMILIES:
        raise BudgetProfileConfigError(f"unknown JSMB budget family: {family}")
    if not isinstance(task_id, str) or task_id not in TASK_IDS:
        raise BudgetProfileConfigError(f"unknown JSMB task: {task_id}")
    if isinstance(agent_seed, bool) or not isinstance(agent_seed, int) or agent_seed not in AGENT_SEEDS:
        raise BudgetProfileConfigError("agent_seed must be one of 0, 1, or 2")
    prefix = FAMILIES[family][0]
    return f"{prefix}-{task_id}-seed-{agent_seed}-v1"


def profile_id(family: str, task_id: str, agent_seed: int) -> str:
    """Return the active deterministic JSMB profile identifier."""

    identifier = legacy_profile_id(family, task_id, agent_seed)
    if (
        family == "datamaster"
        and task_id == NOMAD_RETRY_TASK_ID
        and agent_seed == NOMAD_RETRY_AGENT_SEED
    ):
        return NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID
    return identifier


def _expected_profiles() -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for family, (_prefix, group, max_inr, attempts, _group_cap) in FAMILIES.items():
        for task_id in TASK_IDS:
            for seed in AGENT_SEEDS:
                identifier = legacy_profile_id(family, task_id, seed)
                profiles[identifier] = {
                    "group": group,
                    "max_attempts": attempts,
                    "max_inr": _inr_text(max_inr),
                    "max_completion_tokens": MAX_COMPLETION_TOKENS,
                    "context_window_tokens": CONTEXT_WINDOW_TOKENS,
                }
    for identifier in (
        NOMAD_SEED1_DATAMASTER_FAILED_RETRY_PROFILE_ID,
        NOMAD_SEED1_DATAMASTER_INTERRUPTED_PREFLIGHT_PROFILE_ID,
        NOMAD_SEED1_DATAMASTER_FAILED_RUNTIME_PROFILE_ID,
        NOMAD_SEED1_DATAMASTER_RETRY_PROFILE_ID,
    ):
        profiles[identifier] = {
            "group": FAMILIES["datamaster"][1],
            "max_attempts": NOMAD_RETRY_MAX_ATTEMPTS,
            "max_inr": _inr_text(NOMAD_RETRY_MAX_INR),
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "context_window_tokens": CONTEXT_WINDOW_TOKENS,
        }
    profiles[DATAMASTER_CONTROL_SMOKE_PROFILE_ID] = {
        "group": FAMILIES["datamaster"][1],
        "max_attempts": 4,
        "max_inr": "4",
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "context_window_tokens": CONTEXT_WINDOW_TOKENS,
    }
    return profiles


def _expected_config() -> dict[str, Any]:
    groups = {
        group: {"max_inr": _inr_text(group_cap)}
        for _family, (_prefix, group, _max_inr, _attempts, group_cap) in FAMILIES.items()
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "pilot_id": PILOT_ID,
        "global_max_inr": _inr_text(GLOBAL_MAX_INR),
        "unallocated_contingency_inr": _inr_text(CONTINGENCY_INR),
        "groups": groups,
        "profiles": _expected_profiles(),
    }


def validate_budget_config(config: Mapping[str, Any]) -> None:
    """Fail closed unless *config* is exactly the frozen 77-profile frame."""

    expected = _expected_config()
    root_keys = {
        "schema_version",
        "pilot_id",
        "global_max_inr",
        "unallocated_contingency_inr",
        "groups",
        "profiles",
    }
    if not isinstance(config, Mapping) or set(config) != root_keys:
        raise BudgetProfileConfigError("budget config must have the exact PilotBudgetGuard root schema")
    if (
        isinstance(config.get("schema_version"), bool)
        or not isinstance(config.get("schema_version"), int)
        or config.get("schema_version") != SCHEMA_VERSION
        or config.get("pilot_id") != PILOT_ID
    ):
        raise BudgetProfileConfigError("budget config schema or pilot ID drifted")
    if GATEWAY_MODEL != SARVAM_MODEL:
        raise BudgetProfileConfigError("gateway model default drifted from frozen sarvam-105b")
    if (
        INPUT_NANO_RUPEES_PER_TOKEN,
        CACHED_INPUT_NANO_RUPEES_PER_TOKEN,
        OUTPUT_NANO_RUPEES_PER_TOKEN,
        PRICING_CHECKED_ON,
    ) != (4_000, 2_500, 16_000, "2026-07-10"):
        raise BudgetProfileConfigError("gateway pricing constants drifted from the frozen profile")

    groups = config.get("groups")
    profiles = config.get("profiles")
    if not isinstance(groups, Mapping) or set(groups) != set(expected["groups"]):
        raise BudgetProfileConfigError("budget group set drifted from a_open/datamaster/priors_valuation")
    if not isinstance(profiles, Mapping) or len(profiles) != 77 or set(profiles) != set(expected["profiles"]):
        raise BudgetProfileConfigError(
            "budget profile set must contain 72 original profiles, four immutable Nomad seed-1 retries, and one score-blind control smoke"
        )

    group_caps: dict[str, Decimal] = {}
    for group, value in groups.items():
        if not isinstance(value, Mapping) or set(value) != {"max_inr"}:
            raise BudgetProfileConfigError(f"group {group} has an invalid schema")
        group_caps[str(group)] = _decimal_inr(value["max_inr"], f"group {group} max_inr")

    allocated: defaultdict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    exact_profile_keys = {
        "group",
        "max_attempts",
        "max_inr",
        "max_completion_tokens",
        "context_window_tokens",
    }
    for identifier, value in profiles.items():
        if not isinstance(identifier, str) or not isinstance(value, Mapping) or set(value) != exact_profile_keys:
            raise BudgetProfileConfigError(f"profile {identifier!r} has an invalid schema")
        if value["group"] not in group_caps:
            raise BudgetProfileConfigError(f"profile {identifier} names an unknown group")
        for field in ("max_attempts", "max_completion_tokens", "context_window_tokens"):
            item = value[field]
            if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                raise BudgetProfileConfigError(f"profile {identifier} has invalid {field}")
        max_inr = _decimal_inr(value["max_inr"], f"profile {identifier} max_inr")
        allocated[str(value["group"])] += max_inr
        frozen = BudgetProfile(
            profile_id=identifier,
            max_attempts=value["max_attempts"],
            max_nano_inr=int(max_inr * NANO_RUPEES_PER_RUPEE),
            max_completion_tokens=value["max_completion_tokens"],
            context_window_tokens=value["context_window_tokens"],
            model=SARVAM_MODEL,
        )
        if frozen.max_attempts * frozen.reservation_nano_inr > frozen.max_nano_inr:
            raise BudgetProfileConfigError(f"profile {identifier} cannot reserve all declared attempts")

    for group, cap in group_caps.items():
        if allocated[group] != cap:
            raise BudgetProfileConfigError(
                f"group {group} allocation mismatch: profiles={allocated[group]} cap={cap}"
            )
    global_cap = _decimal_inr(config["global_max_inr"], "global_max_inr")
    contingency = _decimal_inr(
        config["unallocated_contingency_inr"],
        "unallocated_contingency_inr",
    )
    if sum(group_caps.values(), Decimal("0")) + contingency != global_cap:
        raise BudgetProfileConfigError("group caps plus contingency must equal the hard global cap")
    if global_cap != GLOBAL_MAX_INR or contingency != CONTINGENCY_INR:
        raise BudgetProfileConfigError("global cap or contingency drifted from INR 890/30")
    if (
        config["global_max_inr"] != expected["global_max_inr"]
        or config["unallocated_contingency_inr"] != expected["unallocated_contingency_inr"]
    ):
        raise BudgetProfileConfigError("global cap/contingency wire values drifted from canonical strings")
    if dict(groups) != expected["groups"]:
        raise BudgetProfileConfigError("group cap drifted from the frozen 240/500/120 allocation")
    for identifier, expected_value in expected["profiles"].items():
        if dict(profiles[identifier]) != expected_value:
            raise BudgetProfileConfigError(f"profile drift detected: {identifier}")
    if hashlib.sha256(_canonical_bytes_unchecked(config)).hexdigest() != FROZEN_CONFIG_SHA256:
        raise BudgetProfileConfigError("canonical JSMB budget config hash drifted")


def build_budget_config() -> dict[str, Any]:
    """Build a fresh JSON-compatible copy of the frozen configuration."""

    config = _expected_config()
    validate_budget_config(config)
    return json.loads(json.dumps(config))


def _canonical_bytes_unchecked(value: Mapping[str, Any]) -> bytes:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise BudgetProfileConfigError("budget config is not canonical JSON") from exc
    return encoded.encode("utf-8") + b"\n"


def canonical_config_bytes(config: Mapping[str, Any] | None = None) -> bytes:
    """Return the exact bytes written and hashed by this module."""

    value = build_budget_config() if config is None else config
    validate_budget_config(value)
    return _canonical_bytes_unchecked(value)


def budget_config_sha256(config: Mapping[str, Any] | None = None) -> str:
    return hashlib.sha256(canonical_config_bytes(config)).hexdigest()


def budget_profiles(config: Mapping[str, Any] | None = None) -> tuple[BudgetProfile, ...]:
    """Materialize exact live profiles accepted by ``PilotBudgetGuard``."""

    value = build_budget_config() if config is None else config
    validate_budget_config(value)
    profiles = value["profiles"]
    result: list[BudgetProfile] = []
    for identifier in sorted(profiles):
        record = profiles[identifier]
        max_inr = _decimal_inr(record["max_inr"], f"profile {identifier} max_inr")
        result.append(
            BudgetProfile(
                profile_id=identifier,
                max_attempts=record["max_attempts"],
                max_nano_inr=int(max_inr * NANO_RUPEES_PER_RUPEE),
                max_completion_tokens=record["max_completion_tokens"],
                context_window_tokens=record["context_window_tokens"],
                model=SARVAM_MODEL,
            )
        )
    return tuple(result)


def write_budget_config_atomic(
    path: str | Path,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Validate and atomically write the canonical file; return its SHA-256."""

    destination = Path(path)
    encoded = canonical_config_bytes(config)
    digest = hashlib.sha256(encoded).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        dir=destination.parent,
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary_name)
    return digest


def load_budget_config(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BudgetProfileConfigError("budget config is unreadable or invalid JSON") from exc
    if not isinstance(value, dict):
        raise BudgetProfileConfigError("budget config root must be an object")
    validate_budget_config(value)
    return value


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the frozen JSMB-8 Sarvam budget profiles")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    digest = write_budget_config_atomic(args.output)
    print(json.dumps({"output": str(args.output), "profiles": 77, "sha256": digest}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
