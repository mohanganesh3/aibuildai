"""Canonical encoding, hashing, and fail-closed validation primitives."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


SCHEMA_VERSION = 1
GENESIS_HASH = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")
_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SENSITIVE_KEY_RE = re.compile(
    r"(^|_)(api_?key|authorization|credential|passwd|password|private_?key|secret|token)($|_)",
    re.IGNORECASE,
)
_CREDENTIAL_VALUE_RES = (
    re.compile(r"\bsk_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]{16,}"),
)


class JSMBError(ValueError):
    """Raised when an immutable benchmark invariant is violated."""


def to_primitive(value: Any) -> Any:
    """Convert supported immutable values into canonical JSON primitives."""

    if dataclasses.is_dataclass(value):
        return {field.name: to_primitive(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): to_primitive(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_primitive(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JSMBError("non-finite numbers are forbidden")
        return value
    raise JSMBError(f"unsupported canonical value type: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return the sole byte representation used for all JSMB hashes."""

    try:
        return json.dumps(
            to_primitive(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        if isinstance(exc, JSMBError):
            raise
        raise JSMBError("value cannot be encoded as canonical JSON") from exc


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(value: Any) -> Any:
    """Deep-freeze a canonical value; mappings cannot be mutated after creation."""

    primitive = to_primitive(value)
    if isinstance(primitive, dict):
        return MappingProxyType({key: freeze(item) for key, item in sorted(primitive.items())})
    if isinstance(primitive, list):
        return tuple(freeze(item) for item in primitive)
    return primitive


def require_sha256(value: str | None, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise JSMBError(f"{name} must be a lowercase SHA-256")


def require_git_commit(value: str, name: str) -> None:
    if not isinstance(value, str) or not _GIT_COMMIT_RE.fullmatch(value):
        raise JSMBError(f"{name} must be a full lowercase 40- or 64-hex commit")


def require_identifier(value: str | None, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise JSMBError(f"{name} must be a bounded safe identifier")


def require_text(value: str | None, name: str, *, optional: bool = False, limit: int = 4096) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > limit or "\x00" in value:
        raise JSMBError(f"{name} must be nonempty bounded text")


def require_utc(value: str, name: str) -> None:
    if not isinstance(value, str) or not _UTC_RE.fullmatch(value):
        raise JSMBError(f"{name} must be a whole-second UTC timestamp ending in Z")


def reject_sensitive(value: Any, path: str = "record") -> None:
    """Reject secret-shaped keys and credential-shaped string values recursively."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key).replace("-", "_")
            if _SENSITIVE_KEY_RE.search(key_text):
                raise JSMBError(f"sensitive field is forbidden: {path}.{key}")
            reject_sensitive(item, f"{path}.{key}")
        return
    if isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            reject_sensitive(item, f"{path}[{index}]")
        return
    if isinstance(value, str):
        for pattern in _CREDENTIAL_VALUE_RES:
            if pattern.search(value):
                raise JSMBError(f"credential-shaped value is forbidden: {path}")
    else:
        to_primitive(value)


def require_nonnegative_mapping(value: Mapping[str, Any], name: str, required: tuple[str, ...] = ()) -> None:
    if not isinstance(value, Mapping):
        raise JSMBError(f"{name} must be a mapping")
    missing = set(required) - set(value)
    if missing:
        raise JSMBError(f"{name} is missing required keys: {sorted(missing)}")
    for key, item in value.items():
        require_identifier(str(key), f"{name} key")
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)) or item < 0:
            raise JSMBError(f"{name}.{key} must be finite and nonnegative")


def content_id(prefix: str, payload: Mapping[str, Any]) -> str:
    return f"{prefix}_{stable_hash(payload)}"
