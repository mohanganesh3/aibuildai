"""Immutable records and offline verification for JSMB-8."""

from .common import JSMBError, canonical_json, sha256_file, stable_hash
from .integrity import (
    EvidenceReport,
    build_evidence_manifest,
    compute_evidence_root,
    verify_evidence_manifest,
    verify_execution_snapshots,
    verify_failure_accounting,
    verify_package,
    verify_source_decision,
)
from .ledger import AppendOnlyJSONL
from .models import (
    AlgorithmManifest,
    CellObservation,
    ClaimRecord,
    ClosedRun,
    DataStateManifest,
    GradeRecord,
    TaskSpec,
    record_from_dict,
)

__all__ = [
    "AlgorithmManifest",
    "AppendOnlyJSONL",
    "CellObservation",
    "ClaimRecord",
    "ClosedRun",
    "DataStateManifest",
    "EvidenceReport",
    "GradeRecord",
    "JSMBError",
    "TaskSpec",
    "build_evidence_manifest",
    "canonical_json",
    "compute_evidence_root",
    "record_from_dict",
    "sha256_file",
    "stable_hash",
    "verify_evidence_manifest",
    "verify_execution_snapshots",
    "verify_failure_accounting",
    "verify_package",
    "verify_source_decision",
]
