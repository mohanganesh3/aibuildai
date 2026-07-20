"""Tamper-evident append-only JSONL storage for immutable JSMB records."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from .common import GENESIS_HASH, JSMBError, canonical_json, reject_sensitive, stable_hash
from .models import RECORD_TYPES, record_from_dict


class AppendOnlyJSONL:
    """A locked, hash-chained ledger containing one homogeneous record type."""

    def __init__(self, path: str | Path, record_type: str):
        if record_type not in RECORD_TYPES:
            raise JSMBError(f"unknown record type: {record_type}")
        self.path = Path(path)
        self.record_type = record_type

    @staticmethod
    def _decode(raw: bytes, *, expected_type: str) -> list[dict[str, Any]]:
        import json

        events: list[dict[str, Any]] = []
        previous = GENESIS_HASH
        seen: set[str] = set()
        if raw and not raw.endswith(b"\n"):
            raise JSMBError("ledger ends with a partial line")
        for index, line in enumerate(raw.splitlines()):
            if not line:
                raise JSMBError(f"blank ledger line at index {index}")
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise JSMBError(f"invalid ledger JSON at index {index}") from exc
            if canonical_json(event).encode("utf-8") != line:
                raise JSMBError(f"non-canonical ledger bytes at index {index}")
            required = {
                "schema_version",
                "index",
                "record_type",
                "record_id",
                "payload",
                "previous_sha256",
                "event_sha256",
            }
            if set(event) != required:
                raise JSMBError(f"unexpected ledger envelope fields at index {index}")
            if event["schema_version"] != 1 or event["index"] != index:
                raise JSMBError(f"invalid ledger sequence at index {index}")
            if event["record_type"] != expected_type:
                raise JSMBError(f"wrong record type at index {index}")
            if event["previous_sha256"] != previous:
                raise JSMBError(f"broken previous hash at index {index}")
            unsigned = {key: value for key, value in event.items() if key != "event_sha256"}
            expected_hash = stable_hash(unsigned)
            if event["event_sha256"] != expected_hash:
                raise JSMBError(f"invalid event hash at index {index}")
            record = record_from_dict(expected_type, event["payload"])
            if record.record_id != event["record_id"]:
                raise JSMBError(f"record ID mismatch at index {index}")
            if record.record_id in seen:
                raise JSMBError(f"duplicate record ID at index {index}")
            seen.add(record.record_id)
            previous = expected_hash
            events.append(event)
        return events

    def read_envelopes(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            try:
                return self._decode(handle.read(), expected_type=self.record_type)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def read(self) -> list[Any]:
        return [record_from_dict(self.record_type, event["payload"]) for event in self.read_envelopes()]

    @property
    def root_hash(self) -> str:
        events = self.read_envelopes()
        return events[-1]["event_sha256"] if events else GENESIS_HASH

    def append(self, record: Any) -> str:
        expected_class = RECORD_TYPES[self.record_type]
        if isinstance(record, Mapping):
            record = record_from_dict(self.record_type, record)
        if not isinstance(record, expected_class):
            raise JSMBError(f"ledger expects {expected_class.__name__}")
        record.validate()
        payload = record.to_dict()
        reject_sensitive(payload, self.record_type)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as handle:
            os.chmod(self.path, 0o600)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                events = self._decode(handle.read(), expected_type=self.record_type)
                if any(event["record_id"] == record.record_id for event in events):
                    raise JSMBError(f"duplicate append forbidden: {record.record_id}")
                previous = events[-1]["event_sha256"] if events else GENESIS_HASH
                unsigned = {
                    "schema_version": 1,
                    "index": len(events),
                    "record_type": self.record_type,
                    "record_id": record.record_id,
                    "payload": payload,
                    "previous_sha256": previous,
                }
                event = {**unsigned, "event_sha256": stable_hash(unsigned)}
                encoded = canonical_json(event).encode("utf-8") + b"\n"
                handle.seek(0, os.SEEK_END)
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
                return event["event_sha256"]
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def extend(self, records: Iterable[Any]) -> str:
        root = self.root_hash
        for record in records:
            root = self.append(record)
        return root

