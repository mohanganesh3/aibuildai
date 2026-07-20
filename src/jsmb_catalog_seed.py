#!/usr/bin/env python3
"""Outcome-blind catalog gate and released-DataMaster memory seed for JSMB-8.

This is deliberately a small compatibility seam, not a replacement for
DataMaster's released red/black search.  It gives the released tree a frozen
task card, bounded public-catalog metadata, and (only when every receipt can be
verified locally) a Data Pool entry.  It never reads a private split, sends a
credential, downloads dataset content, or admits an unaudited source.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .jsmb_catalogs import CatalogDiscoveryClient, DiscoveryLimits
from .jsmb_datamaster_loader_compiler import (
    SOURCE_USAGE_MARKER_DIRECTORY,
    SOURCE_USAGE_MARKER_PRODUCER,
    SPOOKY_APPROVED_SOURCE_VARIANT,
)
from .jsmb_sources import (
    SourceAdmissionGate,
    SourceCandidate,
    SourceEventLedger,
    SourceGateError,
    TaskCard,
    canonical_json,
    stable_hash,
)
from .jsmb_tasks import TaskManifest, discover_public_task


SCHEMA_VERSION = 1
PRODUCER_IDENTITY = "datamaster_compatible_catalog_seed"
CATALOGS = ("uci", "huggingface", "openml", "zenodo")
DEFAULT_LIMITS = DiscoveryLimits(
    max_pages_per_catalog=1,
    page_size=5,
    max_results_per_catalog=5,
    max_calls=4,
    max_response_bytes=1_000_000,
    max_total_bytes=4_000_000,
    request_timeout_seconds=10.0,
    max_elapsed_seconds=30.0,
)
_LANGUAGES: Mapping[str, tuple[str, ...]] = {
    "jigsaw-toxic-comment-classification-challenge": ("en",),
    "spooky-author-identification": ("en",),
    "text-normalization-challenge-english-language": ("en",),
    "text-normalization-challenge-russian-language": ("ru",),
}
_QUERIES: Mapping[str, str] = {
    "aerial-cactus-identification": "cactus plant image classification",
    "denoising-dirty-documents": "scanned document image denoising",
    "jigsaw-toxic-comment-classification-challenge": "English toxic comment multilabel classification",
    "leaf-classification": "leaf morphology species classification",
    "nomad2018-predict-transparent-conductors": "transparent conductor materials properties",
    "spooky-author-identification": "English literary authorship classification",
    "text-normalization-challenge-english-language": "English written spoken text normalization",
    "text-normalization-challenge-russian-language": "Russian written spoken text normalization",
}
_FORBIDDEN_FILE_RE = re.compile(
    r"(?i)(^|[._/-])(?:\.env|answers?|ground[_-]?truth|private[_-]?labels?|"
    r"test[_-]?labels?|solutions?|y[_-]?test)(?:[._/-]|$)"
)
_FORBIDDEN_KEY_RE = re.compile(
    r"(?i)(?:private[_-]?labels?|test[_-]?labels?|private[_-]?score|"
    r"submission[_-]?score|ground[_-]?truth|y[_-]?test)"
)
_SECRET_RE = re.compile(
    r"(?i)(?:\bsk_[A-Za-z0-9_-]{16,}\b|\bKGAT_[A-Za-z0-9]{16,}\b|"
    r"bearer\s+[A-Za-z0-9._~+/-]{16,}|"
    r"(?:api[_-]?key|access[_-]?token|secret|password)[=:][^\s&]{8,})"
)


class CatalogSeedError(RuntimeError):
    """The outcome-blind catalog/memory contract was violated."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_once_json(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = (canonical_json(dict(payload)) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != encoded:
            raise CatalogSeedError(f"immutable catalog artifact changed: {path.name}")
        return
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _role_hash(manifest: TaskManifest, role: str) -> str:
    rows = [
        {
            "path": str(record["path"]),
            "bytes": int(record["bytes"]),
            "sha256": str(record["sha256"]),
        }
        for record in manifest.files
        if record.get("role") == role
    ]
    if not rows:
        raise CatalogSeedError(f"prepared/public has no {role} inventory")
    return stable_hash(sorted(rows, key=lambda row: row["path"]))


def build_outcome_blind_task_card(data_root: Path, task_id: str) -> tuple[TaskCard, TaskManifest]:
    """Derive the source-search card from the audited public tree only."""

    manifest = discover_public_task(Path(data_root), task_id)
    card = TaskCard.create(
        task_id=task_id,
        competition_slug=task_id,
        modality=manifest.modality,
        label_schema=manifest.sample.target_columns,
        languages=_LANGUAGES.get(task_id, ()),
        allowed_catalogs=CATALOGS,
        max_source_bytes=100_000_000,
        total_external_bytes_budget=200_000_000,
        max_admitted_sources=2,
        near_duplicate_threshold=0.90,
        rules_sha256=manifest.rules_sha256,
        public_train_features_sha256=_role_hash(manifest, "train"),
        public_test_features_sha256=_role_hash(manifest, "test"),
    )
    return card, manifest


def frozen_catalog_query(task_id: str) -> str:
    try:
        return _QUERIES[task_id]
    except KeyError as exc:  # pragma: no cover - TaskCard rejects non-JSMB tasks first
        raise CatalogSeedError("task has no frozen outcome-blind query") from exc


def _reject_sensitive_json(value: Any, path: str = "artifact") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) in {"contains_solution_files", "contains_test_label_files"}:
                if not isinstance(item, bool):
                    raise CatalogSeedError(f"source safety flag is not boolean in {path}")
                continue
            if _FORBIDDEN_KEY_RE.search(str(key)):
                raise CatalogSeedError(f"private/outcome field in {path}")
            _reject_sensitive_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_sensitive_json(item, f"{path}[{index}]")
    elif isinstance(value, str) and _SECRET_RE.search(value):
        raise CatalogSeedError(f"credential-shaped value in {path}")


def _inside_regular(root: Path, relative: str, label: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise CatalogSeedError(f"unsafe {label} path")
    root = root.resolve()
    path = root
    for part in rel.parts:
        path = path / part
        try:
            mode = path.lstat().st_mode
        except OSError as exc:
            raise CatalogSeedError(f"missing {label} path") from exc
        if stat.S_ISLNK(mode):
            raise CatalogSeedError(f"symlink forbidden in {label} path")
    resolved = path.resolve()
    if resolved != root and root not in resolved.parents:
        raise CatalogSeedError(f"{label} escaped approved root")
    return resolved


def _materialization_tree(path: Path) -> tuple[str, int, tuple[str, ...]]:
    if path.is_file():
        if _FORBIDDEN_FILE_RE.search(path.name):
            raise CatalogSeedError("forbidden materialization file name")
        return _sha256_file(path), path.stat().st_size, (path.name,)
    if not path.is_dir():
        raise CatalogSeedError("source materialization must be a file or directory")
    records: list[dict[str, Any]] = []
    for current, directories, files in os.walk(path, followlinks=False):
        directories.sort()
        base = Path(current)
        for name in sorted((*directories, *files)):
            entry = base / name
            if entry.is_symlink():
                raise CatalogSeedError("symlink forbidden in source materialization")
        for name in sorted(files):
            entry = base / name
            relative = entry.relative_to(path).as_posix()
            if _FORBIDDEN_FILE_RE.search(relative) or not entry.is_file():
                raise CatalogSeedError("forbidden source materialization entry")
            records.append(
                {"path": relative, "bytes": entry.stat().st_size, "sha256": _sha256_file(entry)}
            )
    if not records:
        raise CatalogSeedError("source materialization is empty")
    return (
        stable_hash(records),
        sum(int(record["bytes"]) for record in records),
        tuple(str(record["path"]) for record in records),
    )


@dataclasses.dataclass(frozen=True)
class ApprovedSource:
    candidate: SourceCandidate
    materialized_path: Path
    approval_sha256: str


def _read_json_evidence(path: Path, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogSeedError(f"invalid {label} evidence") from exc
    if not isinstance(value, Mapping):
        raise CatalogSeedError(f"{label} evidence must be an object")
    _reject_sensitive_json(value, label)
    return value


def _load_approved_sources(root: Path, card: TaskCard) -> tuple[ApprovedSource, ...]:
    root = Path(root)
    manifest_path = root / "approved_sources.json"
    if not manifest_path.exists():
        return ()
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise CatalogSeedError("approved-source manifest must be a regular file")
    payload = _read_json_evidence(manifest_path, "approved-source manifest")
    if set(payload) != {"schema_version", "task_card_id", "artifacts", "root_sha256"}:
        raise CatalogSeedError("approved-source manifest schema is invalid")
    unsigned = {key: payload[key] for key in ("schema_version", "task_card_id", "artifacts")}
    if (
        payload["schema_version"] != SCHEMA_VERSION
        or payload["task_card_id"] != card.card_id
        or payload["root_sha256"] != stable_hash(unsigned)
        or not isinstance(payload["artifacts"], list)
    ):
        raise CatalogSeedError("approved-source manifest identity/hash is invalid")

    approved: list[ApprovedSource] = []
    for raw in payload["artifacts"]:
        fields = {
            "candidate",
            "materialized_path",
            "license_path",
            "source_manifest_path",
            "overlap_audit_path",
            "approval_sha256",
        }
        if not isinstance(raw, Mapping) or set(raw) != fields:
            raise CatalogSeedError("approved-source artifact schema is invalid")
        item_unsigned = {key: raw[key] for key in sorted(fields - {"approval_sha256"})}
        if raw["approval_sha256"] != stable_hash(item_unsigned):
            raise CatalogSeedError("approved-source artifact hash is invalid")
        try:
            candidate = SourceCandidate.from_dict(raw["candidate"])
        except (TypeError, SourceGateError) as exc:
            raise CatalogSeedError("approved source candidate is invalid") from exc
        materialized = _inside_regular(root, str(raw["materialized_path"]), "materialization")
        license_path = _inside_regular(root, str(raw["license_path"]), "license")
        source_manifest_path = _inside_regular(root, str(raw["source_manifest_path"]), "source manifest")
        overlap_path = _inside_regular(root, str(raw["overlap_audit_path"]), "overlap audit")
        if not all(path.is_file() for path in (license_path, source_manifest_path, overlap_path)):
            raise CatalogSeedError("approved evidence paths must be regular files")
        digest, size, names = _materialization_tree(materialized)
        if (
            candidate.content_sha256 != digest
            or candidate.estimated_bytes != size
            or candidate.file_names != names
            or candidate.license_text_sha256 != _sha256_file(license_path)
            or candidate.manifest_sha256 != _sha256_file(source_manifest_path)
            or candidate.overlap_audit_sha256 != _sha256_file(overlap_path)
        ):
            raise CatalogSeedError("approved source content/evidence hash changed")
        _read_json_evidence(source_manifest_path, "source manifest")
        overlap = _read_json_evidence(overlap_path, "overlap audit")
        required_overlap = {
            "schema_version",
            "role",
            "task_card_id",
            "candidate_content_sha256",
            "public_train_features_sha256",
            "public_test_features_sha256",
            "near_duplicate_threshold",
            "exact_overlap_count",
            "near_duplicate_count",
            "passed",
        }
        if set(overlap) != required_overlap or (
            overlap["schema_version"] != SCHEMA_VERSION
            or overlap["role"] != "outcome_blind_source_overlap_audit"
            or overlap["task_card_id"] != card.card_id
            or overlap["candidate_content_sha256"] != candidate.content_sha256
            or overlap["public_train_features_sha256"] != card.public_train_features_sha256
            or overlap["public_test_features_sha256"] != card.public_test_features_sha256
            or float(overlap["near_duplicate_threshold"]) != float(card.near_duplicate_threshold)
            or overlap["exact_overlap_count"] != candidate.exact_overlap_count
            or overlap["near_duplicate_count"] != candidate.near_duplicate_count
            or overlap["passed"] is not True
            or candidate.exact_overlap_count != 0
            or candidate.near_duplicate_count != 0
        ):
            raise CatalogSeedError("approved source overlap receipt is invalid")
        approved.append(
            ApprovedSource(candidate, materialized, str(raw["approval_sha256"]))
        )
    if len({item.candidate.candidate_id for item in approved}) != len(approved):
        raise CatalogSeedError("approved-source manifest contains duplicates")
    return tuple(sorted(approved, key=lambda item: item.candidate.candidate_id))


def load_approved_sources(root: Path, card: TaskCard) -> tuple[ApprovedSource, ...]:
    """Return only locally materialized sources whose full approval chain verifies.

    This is the public, read-only boundary shared by the released-DataMaster seed
    and the training-free scheduler prior.  Keeping both consumers on this one
    verifier prevents the scheduler from silently accepting a weaker licence or
    overlap contract than the data-search tree.
    """

    card.validate()
    return _load_approved_sources(Path(root), card)


def _default_http_get(url: str, **kwargs: Any):
    """Credential-free transport; the catalog client still audits the response."""

    try:
        import requests
    except ImportError as exc:  # pragma: no cover - production dependency
        raise CatalogSeedError("requests is required for public metadata discovery") from exc
    with requests.Session() as session:
        session.trust_env = False
        session.auth = None
        session.headers.clear()
        return session.get(url, **kwargs)


def _released_memory_module(reference_dir: Path):
    path = (
        Path(reference_dir).resolve()
        / "playground"
        / "search_dataset_tools"
        / "memory_tree.py"
    )
    if not path.is_file():
        raise CatalogSeedError("released DataMaster memory_tree.py is missing")
    name = f"_jsmb_released_memory_{_sha256_file(path)[:16]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CatalogSeedError("released DataMaster memory module cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def _seed_released_memory(
    *,
    reference_dir: Path,
    workspace: Path,
    summary: Mapping[str, Any],
    admitted: Iterable[ApprovedSource],
) -> dict[str, Any]:
    module, source_path = _released_memory_module(reference_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    marker = f"JSMB-CATALOG-SEED:{summary['seed_sha256']}"
    current = module.read_global_memory(workspace)
    if marker not in current:
        result = module.add_global_memory(
            workspace,
            marker,
            "Deterministic outcome-blind compatibility seed (not released DataMaster search logic).\n"
            + canonical_json(summary),
        )
        if not str(result).startswith("Successfully"):
            raise CatalogSeedError("released global-memory helper rejected seed")
    data = module.read_data_link(workspace)
    for approved in admitted:
        name = approved.materialized_path.name
        description = canonical_json(
            {
                "approval_sha256": approved.approval_sha256,
                "producer_identity": PRODUCER_IDENTITY,
                "candidate_id": approved.candidate.candidate_id,
                "content_sha256": approved.candidate.content_sha256,
                "license": approved.candidate.license_id,
                "materialized_path_sha256": stable_hash(
                    {
                        "absolute_materialization_path": str(
                            approved.materialized_path.resolve()
                        )
                    }
                ),
                "overlap_audit_passed": True,
                "seed_sha256": summary["seed_sha256"],
                "task_id": summary["task_id"],
            }
        )
        if name in data:
            if data[name].get("path") != str(approved.materialized_path.resolve()) or data[name].get("init_description") != description:
                raise CatalogSeedError("released Data Pool entry conflicts on resume")
            continue
        result = module.add_new_data(workspace, str(approved.materialized_path.resolve()), description)
        if not str(result).startswith("Successfully"):
            raise CatalogSeedError("released Data Pool helper rejected approved source")
        data = module.read_data_link(workspace)
    global_path = workspace / "memory_tree" / "global_memory.md"
    data_link_path = workspace / "memory_tree" / "data_link.json"
    if marker not in module.read_global_memory(workspace):
        raise CatalogSeedError("released global-memory seed did not persist")
    return {
        "released_memory_api_path": str(source_path),
        "released_memory_api_sha256": _sha256_file(source_path),
        "global_memory_path": str(global_path.resolve()),
        "global_memory_sha256": _sha256_file(global_path),
        "data_link_path": str(data_link_path.resolve()),
        "data_link_sha256": _sha256_file(data_link_path),
        "data_pool_entries": len(module.read_data_link(workspace)),
    }


def run_catalog_seed(
    *,
    data_root: Path,
    task_id: str,
    agent_seed: int,
    run_dir: Path,
    reference_dir: Path,
    http_get: Callable[..., Any] | None = None,
    approved_sources_root: Path | None = None,
    limits: DiscoveryLimits = DEFAULT_LIMITS,
) -> dict[str, Any]:
    """Run discovery/gating and seed the exact released memory file format."""

    if agent_seed not in {0, 1, 2}:
        raise CatalogSeedError("agent_seed must be frozen to 0, 1, or 2")
    card, public_manifest = build_outcome_blind_task_card(data_root, task_id)
    root = Path(run_dir).resolve() / "catalog_seed"
    completed_receipt = root / "catalog_seed_receipt.json"
    if completed_receipt.exists():
        try:
            prior = json.loads(completed_receipt.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CatalogSeedError("completed catalog-seed receipt is corrupt") from exc
        if not isinstance(prior, Mapping):
            raise CatalogSeedError("completed catalog-seed receipt is malformed")
        unsigned_prior = dict(prior)
        claimed_receipt = unsigned_prior.pop("receipt_sha256", None)
        memory = prior.get("memory")
        if (
            claimed_receipt != stable_hash(unsigned_prior)
            or prior.get("task_id") != task_id
            or prior.get("agent_seed") != agent_seed
            or prior.get("task_card_id") != card.card_id
            or prior.get("public_manifest_sha256") != public_manifest.manifest_sha256
            or not isinstance(memory, Mapping)
        ):
            raise CatalogSeedError("completed catalog-seed receipt identity/hash changed")
        for field in ("global_memory", "data_link"):
            raw_path = memory.get(f"{field}_path")
            raw_hash = memory.get(f"{field}_sha256")
            if not isinstance(raw_path, str) or not isinstance(raw_hash, str):
                raise CatalogSeedError("completed catalog memory evidence is absent")
            path = Path(raw_path)
            if not path.is_file() or path.is_symlink() or _sha256_file(path) != raw_hash:
                raise CatalogSeedError("completed catalog memory evidence changed")
        return dict(prior)
    ledger = SourceEventLedger(root / "source_events.jsonl", card)
    cache = (
        Path(data_root).resolve()
        / ".jsmb_catalog_cache"
        / task_id
        / f"{card.card_id}.json"
    )
    discovery = CatalogDiscoveryClient(
        http_get=http_get or _default_http_get,
        cache_path=cache,
        limits=limits,
    ).discover(
        task_card=card,
        ledger=ledger,
        query=frozen_catalog_query(task_id),
    )
    approved_root = (
        Path(approved_sources_root)
        if approved_sources_root is not None
        else Path(data_root).resolve() / ".jsmb_approved_sources" / task_id
    )
    approved = _load_approved_sources(approved_root, card)
    discovered_by_identity = {
        (item.catalog_id, item.catalog_record_id, item.source_uri): item
        for item in discovery.candidates
    }
    approved_by_identity: dict[tuple[str, str, str], ApprovedSource] = {}
    for item in approved:
        identity = (
            item.candidate.catalog_id,
            item.candidate.catalog_record_id,
            item.candidate.source_uri,
        )
        discovered = discovered_by_identity.get(identity)
        if discovered is None or discovered.provenance_sha256 != item.candidate.provenance_sha256:
            raise CatalogSeedError("approved source was not found in this frozen discovery")
        if identity in approved_by_identity:
            raise CatalogSeedError("multiple approvals match one catalog record")
        approved_by_identity[identity] = item

    gate = SourceAdmissionGate(card)
    admitted: list[ApprovedSource] = []
    candidates_by_id = {candidate.candidate_id: candidate for candidate in discovery.candidates}
    for candidate in discovery.candidates:
        identity = (candidate.catalog_id, candidate.catalog_record_id, candidate.source_uri)
        approved_item = approved_by_identity.get(identity)
        if approved_item is None:
            decision = gate.evaluate(candidate, ledger)
            if decision.decision == "admitted":
                raise CatalogSeedError("catalog metadata passed without a local approved artifact")
            continue
        vetted = approved_item.candidate
        candidates_by_id[vetted.candidate_id] = vetted
        decision = gate.evaluate(vetted, ledger)
        if decision.decision != "admitted":
            raise CatalogSeedError("locally approved source failed the frozen admission gate")
        # Admission permits the exact local artifact to enter DataMaster's Data
        # Pool.  It is not called "used" until a later loader trace proves the
        # selected state actually consumed it; availability alone is not causal
        # evidence.
        admitted.append(approved_item)

    if not admitted:
        events = ledger.events()
        rejected = any(event.decision == "rejected" for event in events)
        if rejected:
            reason = "all_candidates_rejected"
        elif discovery.failed_catalogs:
            reason = "catalog_failures_only"
        else:
            reason = "no_eligible_sources"
        gate.abstain(
            ledger,
            reason_code=reason,
            detail="No catalog source survived every frozen legal, content, compatibility, and overlap gate.",
        )

    events = ledger.events()
    final_by_candidate: dict[str, str] = {}
    for event in events:
        if event.candidate_id and event.candidate_id.startswith("source_"):
            final_by_candidate[event.candidate_id] = event.decision
    decisions: list[dict[str, Any]] = []
    for candidate_id, state in sorted(final_by_candidate.items()):
        if state not in {"rejected", "admitted", "used"}:
            continue
        candidate = candidates_by_id[candidate_id]
        decisions.append(
            {
                "source_id": candidate_id,
                "decision": "accepted" if state in {"admitted", "used"} else "rejected",
                "license": candidate.license_id,
                "overlap_audit_passed": state in {"admitted", "used"},
            }
        )
    source_abstention = next(
        (event.to_dict() for event in events if event.decision == "abstained"),
        None,
    )
    unsigned_seed = {
        "schema_version": SCHEMA_VERSION,
        "producer_identity": PRODUCER_IDENTITY,
        "claim_boundary": (
            "deterministic outcome-blind catalog/admission pre-seed; released DataMaster "
            "tree, UCT, agents, and loader execution remain separate released logic"
        ),
        "task_id": task_id,
        "agent_seed": agent_seed,
        "task_card_id": card.card_id,
        "task_card_sha256": card.card_id.split("_", 1)[1],
        "public_manifest_sha256": public_manifest.manifest_sha256,
        "query": discovery.query,
        "query_sha256": stable_hash({"task_id": task_id, "query": discovery.query}),
        "discovery_result_sha256": discovery.result_sha256,
        "discovery_calls_made": discovery.calls_made,
        "discovery_response_bytes": discovery.response_bytes,
        "failed_catalogs": list(discovery.failed_catalogs),
        "source_event_root_sha256": ledger.root_hash,
        "source_event_count": len(events),
        "source_decisions": decisions,
        "admitted_source_ids": sorted(item.candidate.candidate_id for item in admitted),
        "used_source_ids": sorted(
            candidate_id
            for candidate_id, state in final_by_candidate.items()
            if state == "used"
        ),
        "source_usage_scope": (
            "Data Pool availability is recorded as admitted; selected-loader consumption "
            "is not inferred and therefore remains absent unless separately traced"
        ),
        "source_abstention": source_abstention,
        "private_labels_present": False,
        "dataset_content_downloaded_by_seed": False,
    }
    seed = {**unsigned_seed, "seed_sha256": stable_hash(unsigned_seed)}
    _write_once_json(root / "task_card.json", card.to_dict())
    _write_once_json(root / "discovery_result.json", discovery.to_dict())
    _write_once_json(root / "seed_receipt.json", seed)
    workspace = Path(run_dir).resolve() / "workspaces" / task_id
    memory = _seed_released_memory(
        reference_dir=reference_dir,
        workspace=workspace,
        summary=seed,
        admitted=admitted,
    )
    receipt = {
        **seed,
        "memory": memory,
        "task_card": card.to_dict(),
        "source_events": [event.to_dict() for event in events],
    }
    # Return the same primitive representation that is persisted so resume is
    # object-equal as well as byte-equal (dataclass tuples become JSON arrays).
    receipt = json.loads(canonical_json(receipt))
    receipt["receipt_sha256"] = stable_hash(receipt)
    _write_once_json(root / "catalog_seed_receipt.json", receipt)
    return receipt


def finalize_catalog_usage(
    *,
    data_root: Path,
    task_id: str,
    agent_seed: int,
    run_dir: Path,
    selected_node_id: str,
    selected_loader_path: Path,
    approved_sources_root: Path | None = None,
) -> dict[str, Any]:
    """Record source use only from a verified selected-node runtime marker.

    Data Pool availability remains admission, not use.  The reviewed loader
    adapter writes one content-free, self-addressed marker after it actually
    appends compatible training rows.  This finalizer binds that marker to the
    selected node, selected loader, immutable catalog seed, exact approved
    candidate/materialization, and the consumed CSV before upgrading the event
    to ``used``.  A loader literal or a score change is never treated as proof.
    """

    card, public_manifest = build_outcome_blind_task_card(data_root, task_id)
    root = Path(run_dir).resolve() / "catalog_seed"
    seed_path = root / "catalog_seed_receipt.json"
    try:
        seed = json.loads(seed_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogSeedError("catalog usage requires a completed seed receipt") from exc
    if not isinstance(seed, Mapping):
        raise CatalogSeedError("catalog seed receipt is malformed")
    unsigned_seed = dict(seed)
    seed_receipt_sha = unsigned_seed.pop("receipt_sha256", None)
    if (
        seed_receipt_sha != stable_hash(unsigned_seed)
        or seed.get("task_id") != task_id
        or seed.get("agent_seed") != agent_seed
        or seed.get("task_card_id") != card.card_id
        or seed.get("public_manifest_sha256") != public_manifest.manifest_sha256
    ):
        raise CatalogSeedError("catalog seed changed before usage finalization")
    loader = Path(selected_loader_path).resolve()
    run_root = Path(run_dir).resolve()
    if (loader != run_root and run_root not in loader.parents) or not loader.is_file() or loader.is_symlink():
        raise CatalogSeedError("selected loader is outside the released run")
    if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", selected_node_id) is None:
        raise CatalogSeedError("selected node identity is invalid")
    selected_loader_sha256 = _sha256_file(loader)

    marker_path = (
        loader.parent
        / SOURCE_USAGE_MARKER_DIRECTORY
        / f"{selected_node_id}.json"
    )
    marker: Mapping[str, Any] | None = None
    if marker_path.exists():
        if marker_path.is_symlink() or not marker_path.is_file() or marker_path.stat().st_size > 16_384:
            raise CatalogSeedError("selected-node usage marker is invalid")
        try:
            marker_value = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CatalogSeedError("selected-node usage marker is malformed") from exc
        if not isinstance(marker_value, Mapping):
            raise CatalogSeedError("selected-node usage marker must be an object")
        marker = marker_value
        marker_fields = {
            "schema_version",
            "producer_identity",
            "variant_id",
            "task_id",
            "node_id",
            "selected_loader_sha256",
            "data_link_sha256",
            "status",
            "rows_added",
            "candidate_id",
            "approval_sha256",
            "source_content_sha256",
            "source_path_sha256",
            "source_csv_sha256",
            "source_csv_path_sha256",
            "seed_sha256",
            "validation_mutated",
            "holdout_mutated",
            "test_mutated",
            "private_labels_present",
            "marker_sha256",
        }
        if set(marker) != marker_fields:
            raise CatalogSeedError("selected-node usage marker schema is invalid")
        unsigned_marker = dict(marker)
        claimed_marker_sha256 = unsigned_marker.pop("marker_sha256", None)
        rows_added = marker.get("rows_added")
        if (
            marker.get("schema_version") != SCHEMA_VERSION
            or marker.get("producer_identity") != SOURCE_USAGE_MARKER_PRODUCER
            or marker.get("variant_id") != SPOOKY_APPROVED_SOURCE_VARIANT
            or marker.get("task_id") != task_id
            or marker.get("node_id") != selected_node_id
            or marker.get("selected_loader_sha256") != selected_loader_sha256
            or claimed_marker_sha256 != stable_hash(unsigned_marker)
            or type(rows_added) is not int
            or not 0 <= rows_added <= 1_000_000
            or marker.get("status") not in {"applied", "incompatible", "no_source"}
            or marker.get("validation_mutated") is not False
            or marker.get("holdout_mutated") is not False
            or marker.get("test_mutated") is not False
            or marker.get("private_labels_present") is not False
        ):
            raise CatalogSeedError("selected-node usage marker identity/hash is invalid")
        source_fields = (
            "candidate_id",
            "approval_sha256",
            "source_content_sha256",
            "source_path_sha256",
            "seed_sha256",
        )
        csv_fields = ("source_csv_sha256", "source_csv_path_sha256")
        if marker["status"] == "no_source":
            if rows_added != 0 or any(marker.get(field) is not None for field in (*source_fields, *csv_fields)):
                raise CatalogSeedError("no-source marker contains source authority")
        elif any(
            type(marker.get(field)) is not str
            or re.fullmatch(r"[0-9a-f]{64}", str(marker.get(field))) is None
            for field in source_fields[1:]
        ) or type(marker.get("candidate_id")) is not str:
            raise CatalogSeedError("usage marker source binding is invalid")
        if marker["status"] == "applied":
            if rows_added <= 0 or any(
                type(marker.get(field)) is not str
                or re.fullmatch(r"[0-9a-f]{64}", str(marker.get(field))) is None
                for field in csv_fields
            ):
                raise CatalogSeedError("applied marker lacks a consumed CSV binding")
        elif rows_added != 0 or any(marker.get(field) is not None for field in csv_fields):
            raise CatalogSeedError("non-applied marker claims consumed rows or CSV")

    usage_path = root / "catalog_usage_receipt.json"
    if usage_path.exists():
        try:
            prior = json.loads(usage_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CatalogSeedError("catalog usage receipt is corrupt") from exc
        if not isinstance(prior, Mapping):
            raise CatalogSeedError("catalog usage receipt is malformed")
        unsigned_prior = dict(prior)
        claimed_usage = unsigned_prior.pop("usage_receipt_sha256", None)
        ledger = SourceEventLedger(root / "source_events.jsonl", card)
        if (
            claimed_usage != stable_hash(unsigned_prior)
            or prior.get("task_id") != task_id
            or prior.get("agent_seed") != agent_seed
            or prior.get("task_card_id") != card.card_id
            or prior.get("seed_receipt_sha256") != seed_receipt_sha
            or prior.get("selected_node_id") != selected_node_id
            or prior.get("selected_loader_sha256") != selected_loader_sha256
            or prior.get("source_event_root_after_sha256") != ledger.root_hash
            or prior.get("usage_marker_sha256")
            != (None if marker is None else marker.get("marker_sha256"))
        ):
            raise CatalogSeedError("catalog usage receipt changed on resume")
        return dict(prior)

    approved_root = (
        Path(approved_sources_root)
        if approved_sources_root is not None
        else Path(data_root).resolve() / ".jsmb_approved_sources" / task_id
    )
    approved = {
        item.candidate.candidate_id: item
        for item in _load_approved_sources(approved_root, card)
    }
    admitted_ids = seed.get("admitted_source_ids")
    if not isinstance(admitted_ids, list) or set(map(str, admitted_ids)) - set(approved):
        raise CatalogSeedError("seed admissions differ from approved local sources")
    admitted_ids = sorted(map(str, admitted_ids))
    seed_memory = seed.get("memory")
    if not isinstance(seed_memory, Mapping):
        raise CatalogSeedError("catalog seed memory binding is absent")
    seeded_data_link_sha256 = seed_memory.get("data_link_sha256")
    if (
        type(seeded_data_link_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", seeded_data_link_sha256) is None
    ):
        raise CatalogSeedError("catalog seed data-link hash is absent")

    marker_candidate_id: str | None = None
    marker_rows_added = 0
    if marker is not None:
        if marker.get("data_link_sha256") != seeded_data_link_sha256:
            raise CatalogSeedError("usage marker data-link binding changed")
        marker_candidate = marker.get("candidate_id")
        if marker.get("status") == "no_source" and admitted_ids:
            raise CatalogSeedError("no-source marker contradicts admitted Data Pool")
        if marker_candidate is not None:
            marker_candidate_id = str(marker_candidate)
            item = approved.get(marker_candidate_id)
            if item is None or marker_candidate_id not in admitted_ids:
                raise CatalogSeedError("usage marker names an unadmitted source")
            expected_path_sha256 = stable_hash(
                {"absolute_materialization_path": str(item.materialized_path.resolve())}
            )
            if (
                marker.get("approval_sha256") != item.approval_sha256
                or marker.get("source_content_sha256") != item.candidate.content_sha256
                or marker.get("source_path_sha256") != expected_path_sha256
                or marker.get("seed_sha256") != seed.get("seed_sha256")
            ):
                raise CatalogSeedError("usage marker approved-source binding changed")
            if marker.get("status") == "applied":
                csv_candidates: list[Path]
                source = item.materialized_path.resolve()
                if source.is_file():
                    csv_candidates = [source] if source.suffix.casefold() == ".csv" else []
                else:
                    csv_candidates = sorted(
                        (
                            path.resolve()
                            for path in source.rglob("*")
                            if path.is_file() and not path.is_symlink() and path.suffix.casefold() == ".csv"
                        ),
                        key=str,
                    )
                matches = [
                    path
                    for path in csv_candidates
                    if _sha256_file(path) == marker.get("source_csv_sha256")
                    and stable_hash({"absolute_source_csv_path": str(path)})
                    == marker.get("source_csv_path_sha256")
                ]
                if len(matches) != 1:
                    raise CatalogSeedError("usage marker consumed-CSV binding changed")
                marker_rows_added = int(marker["rows_added"])
        elif marker.get("status") != "no_source":
            raise CatalogSeedError("usage marker omits its selected source")
    ledger = SourceEventLedger(root / "source_events.jsonl", card)
    root_before = ledger.root_hash
    traces: list[dict[str, Any]] = []
    gate = SourceAdmissionGate(card)
    for candidate_id in admitted_ids:
        item = approved[candidate_id]
        used = candidate_id == marker_candidate_id and marker_rows_added > 0
        if used:
            gate.mark_used(
                item.candidate,
                ledger,
                materialization_sha256=item.candidate.content_sha256 or "",
            )
        traces.append(
            {
                "source_id": candidate_id,
                "used": used,
                "detection": "verified_self_hashed_selected_node_usage_marker",
                "marker_present": marker is not None,
                "marker_sha256": None if marker is None else marker.get("marker_sha256"),
                "rows_added": marker_rows_added if candidate_id == marker_candidate_id else 0,
            }
        )
    used_ids = sorted(row["source_id"] for row in traces if row["used"])
    unsigned = {
        "schema_version": SCHEMA_VERSION,
        "producer_identity": PRODUCER_IDENTITY,
        "task_id": task_id,
        "agent_seed": agent_seed,
        "task_card_id": card.card_id,
        "seed_receipt_sha256": seed_receipt_sha,
        "selected_node_id": selected_node_id,
        "selected_loader_sha256": selected_loader_sha256,
        "admitted_source_ids": admitted_ids,
        "used_source_ids": used_ids,
        "usage_marker_present": marker is not None,
        "usage_marker_sha256": None if marker is None else marker.get("marker_sha256"),
        "usage_marker_status": None if marker is None else marker.get("status"),
        "usage_marker_rows_added": marker_rows_added,
        "traces": traces,
        "source_event_root_before_sha256": root_before,
        "source_event_root_after_sha256": ledger.root_hash,
        "private_labels_present": False,
        "claim_boundary": (
            "use requires a self-hashed selected-node runtime marker proving positive "
            "training rows and exact approved candidate/path/content/CSV bindings; "
            "availability, loader literals, and score changes are not use"
        ),
    }
    receipt = {**unsigned, "usage_receipt_sha256": stable_hash(unsigned)}
    _write_once_json(root / "catalog_usage_receipt.json", receipt)
    return json.loads(canonical_json(receipt))
